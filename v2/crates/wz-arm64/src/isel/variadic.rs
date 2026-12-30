//! ARM64 C-variadic lowering (`lower_entry`, `VaStart`).

use wz_ir::{Inst, ValueId};
use wz_regalloc::VReg;
use wz_target::Os;

use super::{Lower, int_bits};
use crate::CodegenError;
use crate::abi::{self, Part, type_parts};
use crate::enc::{A64Inst, ElemSize, FpSize, Size};
use crate::regs::is_vec;
use crate::vcode::{MKind, OpList, VariadicInfo, def_fixed};

impl Lower<'_> {
    /// Entry: incoming arguments + variadic prologue setup (`LinuxAapcs64`, `DarwinAapcs64`, `WindowsArm64`).
    pub(super) fn lower_entry(&mut self) -> Result<(), CodegenError> {
        if self.is_seh_funclet() {
            self.lower_seh_entry_hook();
            return Ok(());
        }
        if self.f.meta.calling_conv == wz_target::CallingConv::Naked
            || self.f.sig.calling_conv == wz_target::CallingConv::Naked
        {
            return Ok(());
        }
        let f = self.f;
        let os = self.mi.m.target.os;
        let n = f.sig.params.len();
        let plan = abi::plan_args_for_os(os, &f.sig, &f.sig.params, n)?;

        if f.sig.variadic {
            self.vc.variadic = Some(match os {
                Os::MacOs => VariadicInfo::DarwinAapcs64 {
                    fixed_stack_off: plan.raw_stack_off,
                },
                Os::Windows if f.sig.calling_conv != wz_target::CallingConv::EfiApi => {
                    VariadicInfo::WindowsArm64 {
                        fixed_ngrn: plan.ngrn,
                        fixed_stack_off: plan.raw_stack_off,
                    }
                }
                _ => {
                    let gr_bytes = (u32::from(8 - plan.ngrn) * 8).next_multiple_of(16);
                    let vr_bytes = u32::from(8 - plan.nsrn) * 16;
                    let total = (vr_bytes + gr_bytes).max(16);
                    let save_obj = self.new_frame_obj(total, 16);
                    VariadicInfo::LinuxAapcs64 {
                        fixed_ngrn: plan.ngrn,
                        fixed_nsrn: plan.nsrn,
                        fixed_stack_off: plan.raw_stack_off,
                        save_obj,
                        vr_bytes,
                        gr_bytes,
                    }
                }
            });
        }

        let mut o = OpList::default();
        let mut pending: Vec<(usize, Vec<VReg>)> = Vec::new();
        let mut stack_loads: Vec<(VReg, u32, u32, Part)> = Vec::new();
        let mut gpr_to_fp: Vec<(VReg, VReg, FpSize)> = Vec::new();
        let mut gpr_pair_to_vec: Vec<(VReg, VReg, VReg)> = Vec::new();

        for (i, locs) in plan.args.iter().enumerate() {
            let parts = type_parts(f.sig.params[i])?;
            let mut regs = Vec::new();
            // Windows ARM64 variadic 128-bit vector/f128 param arrives in 2 GPRs/stack slots.
            if os == Os::Windows && f.sig.variadic && parts == [Part::Vec] && locs.len() == 2 {
                let v = self.new_f();
                let lo = self.new_g();
                let hi = self.new_g();
                for (&loc, g) in locs.iter().zip([lo, hi]) {
                    match loc {
                        abi::ArgLoc::Reg(r) => {
                            o.push_unbounded(def_fixed(g, r));
                        }
                        abi::ArgLoc::Stack { off, size } => stack_loads.push((g, off, size, Part::Gpr)),
                    }
                }
                gpr_pair_to_vec.push((v, lo, hi));
                regs.push(v);
                pending.push((i, regs));
                continue;
            }
            for (loc, p) in locs.iter().zip(&parts) {
                let v = self.new_part(*p);
                match (*loc, *p) {
                    (abi::ArgLoc::Reg(r), Part::Fp(sz)) if !is_vec(r) => {
                        let g = self.new_g();
                        o.push_unbounded(def_fixed(g, r));
                        gpr_to_fp.push((v, g, sz));
                    }
                    (abi::ArgLoc::Reg(r), _) => {
                        o.push_unbounded(def_fixed(v, r));
                    }
                    (abi::ArgLoc::Stack { off, size }, _) => stack_loads.push((v, off, size, *p)),
                }
                regs.push(v);
            }
            pending.push((i, regs));
        }
        self.emit(MKind::Args, o);
        for (v, off, size, p) in stack_loads {
            self.load_in_arg(v, off, size, p);
        }
        for (dst, g, sz) in gpr_to_fp {
            let (fp_sz, int_sz) = match sz {
                FpSize::H | FpSize::S => (FpSize::S, Size::W),
                FpSize::D => (FpSize::D, Size::X),
            };
            self.real(|o| A64Inst::FmovFromGpr {
                size: fp_sz,
                int_size: int_sz,
                rd: o.dv(dst),
                rn: o.ug(g),
            });
        }
        for (dst, lo, hi) in gpr_pair_to_vec {
            let tmp = self.new_f();
            self.real(|o| A64Inst::FmovFromGpr {
                size: FpSize::D,
                int_size: Size::X,
                rd: o.dv(tmp),
                rn: o.ug(lo),
            });
            let mut op = OpList::default();
            let rd = crate::enc::VReg::new(
                op.raw(wz_regalloc::Operand::Def(dst, wz_regalloc::Constraint::Tied(1))),
            );
            let _src = op.uv(tmp);
            let rn = op.ug(hi);
            self.emit(
                MKind::Real(A64Inst::VecInsGpr {
                    elem: ElemSize::D,
                    rd,
                    index: 1,
                    rn,
                }),
                op,
            );
        }
        for (i, regs) in pending {
            let pv = f.params[i];
            let ty = f.sig.params[i];
            let skip_zext = f.sig.param_attr(i).ext == wz_ir::AbiExt::Zext;
            let regs = match int_bits(ty) {
                Some(32) if self.is_low_bits_only(pv) => regs,
                Some(b) if b < 32 && skip_zext => {
                    let cleared = self.zext_from(regs[0], 32);
                    self.narrow_args.push(cleared);
                    vec![cleared]
                }
                Some(b) if b < 64 => vec![self.zext_from(regs[0], b)],
                _ => regs,
            };
            self.set(pv, regs);
        }
        self.lower_seh_entry_hook();
        Ok(())
    }

    /// Lowers `Opcode::VaStart(va_list_ptr)` to `MKind::VaStart`.
    pub(super) fn lower_va_start(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        if self.vc.variadic.is_none() {
            return Err(CodegenError::new(
                "wz-arm64: VaStart used inside non-variadic function".into(),
            ));
        }
        let ptr_v = ValueId::new(self.f.inst_raw_operands(inst)[0]);
        let ptr = self.reg(ptr_v)?;
        let mut o = OpList::default();
        o.ug(ptr);
        self.emit(MKind::VaStart, o);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, DataSection, ModuleBuilder, TypeId};
    use wz_obj::RelocKind as ObjRelocKind;
    use wz_target::{ObjectFormat, TargetSpec};

    use crate::ModuleCtx;
    use crate::enc::SymRef;
    use crate::frame::FrameLayout;
    use crate::isel::{ModuleInfo, lower_function};

    #[test]
    fn elf64_tlsdesc_end_to_end_lowering_and_relocs() {
        let linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(linux);
        let did = mb.add_data("tls_sym", 8, DataSection::Tls, vec![0; 8]);
        let fid = mb.declare_function("get_tls_desc", vec![], vec![TypeId::PTR], CallingConv::C);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let p = fb.addr_of_data(did);
            fb.ret(&[p]);
        }
        let m = mb.finish();
        let func_syms = [SymRef(0)];
        let data_syms = [SymRef(1)];
        let extern_data = [false];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &extern_data,
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx).with_tls_model(crate::isel::ElfTlsModel::GeneralDynamic);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower TLSDESC");
        assert!(lowered.has_calls, "TLSDESC blr x1 must mark has_calls");
        let env = crate::regs::env_for_os(linux.os);
        let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc");
        let frame = FrameLayout::compute(&lowered, &alloc, linux.os);
        let emitted =
            crate::emit::emit_function(&mi, &lowered, &alloc, &frame, false, 0)
                .expect("emit TLSDESC");
        let obj_relocs: Vec<wz_obj::Relocation> = emitted
            .asm
            .relocs
            .iter()
            .map(|r| r.to_obj_for(ObjectFormat::Elf))
            .collect();
        let kinds: Vec<ObjRelocKind> = obj_relocs.iter().map(|r| r.kind).collect();
        assert!(kinds.contains(&ObjRelocKind::Arm64TlsGdPage21), "{kinds:?}");
        assert!(kinds.contains(&ObjRelocKind::Arm64TlsGdPageOff12), "{kinds:?}");
        assert!(kinds.contains(&ObjRelocKind::Arm64TlsGdAddLo12), "{kinds:?}");
        let call_r = obj_relocs
            .iter()
            .find(|r| r.kind == ObjRelocKind::Arm64TlsGdCall)
            .expect("missing Arm64TlsGdCall");
        assert_eq!(call_r.addend, 0, "Arm64TlsGdCall MUST have addend == 0");
    }
}
