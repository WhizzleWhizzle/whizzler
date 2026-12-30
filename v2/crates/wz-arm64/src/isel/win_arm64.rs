//! Windows ARM64 lowering helpers: `dllimport` IAT symbol resolution, GCC SEH
//! Itanium landing-pad support, variadic FP/SIMD-to-GPR bit transfers, and MSVC
//! `__CxxFrameHandler3` SEH parent/funclet lowering hooks.

use wz_ir::{
    AbiExt, BlockId, DataId, DataSection, EhAux, EhClause, FuncEntry, FuncId, Function, GlobalRef,
    Inst, Opcode, Signature, TypeId, ValueId,
};
use wz_regalloc::{Constraint, Operand, PReg, PRegSet, VReg};
use wz_target::{ObjectFormat, OptLevel};

use super::mem::Addr;
use super::{EntryAction, Lower, LowerScratch, Lowered, ModuleInfo};
use crate::CodegenError;
use crate::FxHashMap;
use crate::cfg::MachCfg;
use crate::enc::{A64Inst, AddSubOp, ElemSize, FpSize, LdStOp, Size, SymRef};
use crate::regs::px;
use crate::unwind::{ItaniumLpClause, ItaniumLpDesc};
use crate::vcode::{CallTgt, MBase, MKind, MemOp, OpList, def_fixed, use_fixed};

/// Windows ARM64 MSVC `__CxxFrameHandler3` SEH lowering mode.
#[derive(Clone, Debug)]
pub(crate) enum SehLowerMode {
    Parent {
        /// `IR BlockId -> EH state` for `Invoke` terminators in the root parent scope.
        invoke_states: FxHashMap<BlockId, i32>,
        /// Dedicated 8-byte frame object for `UnwindHelp` (initialized to `-2i64` on entry).
        unwind_help_obj: u32,
        /// IR blocks that are `CatchRet` continuation targets (never block-forwarded).
        catch_ret_targets: Vec<BlockId>,
    },
    Funclet {
        /// Active `CleanupPad` or `CatchPad` SSA token value for this funclet.
        pad_val: ValueId,
        /// Enclosing function's object symbol (parent or enclosing funclet) for `CatchRet`.
        enclosing_sym: SymRef,
        /// Byte offsets of `CatchRet` target IR blocks inside the enclosing function.
        enclosing_block_offsets: FxHashMap<BlockId, u32>,
        /// Parent `x29`-relative byte offsets for every parent IR `SlotId`.
        parent_slot_fp_offs: Vec<i64>,
        /// Virtual register holding parent establisher frame pointer (`x1` at funclet entry).
        parent_fp_vreg: Option<VReg>,
        /// Dedicated 8-byte frame object where `x1` is saved (`MsvcHandlerType::disp_frame`).
        est_frame_obj: u32,
        /// `IR BlockId -> EH state` for `Invoke` terminators inside this funclet.
        invoke_states: FxHashMap<BlockId, i32>,
        /// IR blocks inside this funclet that are `CatchRet` targets of nested catch funclets.
        catch_ret_targets: Vec<BlockId>,
    },
}

/// Lowers a Windows ARM64 MSVC SEH parent or funclet subgraph using a prebuilt [`MachCfg`].
pub(crate) fn lower_function_with_seh_and_cfg(
    mi: &ModuleInfo<'_>,
    f: &Function,
    opt_level: OptLevel,
    cfg: MachCfg,
    seh: SehLowerMode,
) -> Result<Lowered, CodegenError> {
    let mut scratch = LowerScratch::default();
    super::lower_function_core(mi, f, opt_level, &mut scratch, Some(cfg), Some(seh))
}

impl ModuleInfo<'_> {
    /// Returns the COFF `__imp_<fn>` IAT symbol if `fid` is a Windows `dllimport` function.
    #[inline]
    pub fn dllimport_func_sym(&self, fid: FuncId) -> Option<SymRef> {
        self.dllimport_func_syms.get(&fid).copied()
    }

    /// Returns the COFF `__imp_<data>` IAT symbol if `did` is a Windows `dllimport` global.
    #[inline]
    pub fn dllimport_data_sym(&self, did: DataId) -> Option<SymRef> {
        self.dllimport_data_syms.get(&did).copied()
    }

    /// Resolves a non-TLS global (`FuncId` or `DataId`) to `(SymRef, load_indirect)`.
    ///
    /// On ELF/Mach-O, `load_indirect == true` selects GOT indirection. On Windows COFF,
    /// `load_indirect == true` is set exclusively for `dllimport` symbols, instructing
    /// emission to load the pointer from the `__imp_<sym>` IAT slot.
    pub(crate) fn resolve_non_tls_global_info(
        &self,
        is_func: bool,
        raw: u32,
    ) -> Result<Option<(SymRef, bool)>, CodegenError> {
        let m = self.m;
        let fmt = m.target.object_format();
        let elf_pic = fmt == ObjectFormat::Elf && self.pic;
        let is_interp = |l: wz_ir::Linkage, v: wz_ir::Visibility| {
            !matches!(l, wz_ir::Linkage::Internal | wz_ir::Linkage::Private)
                && matches!(v, wz_ir::Visibility::Default)
        };
        if is_func {
            let fid = FuncId::new(raw);
            if fmt == ObjectFormat::Coff
                && let Some(imp) = self.dllimport_func_sym(fid)
            {
                return Ok(Some((imp, true)));
            }
            let sym = *self
                .func_syms
                .get(fid.index())
                .ok_or_else(|| CodegenError::new("wz-arm64: bad function id".into()))?;
            let got = match m.func_index.get(fid.index()) {
                Some(FuncEntry::Defined(fi)) => {
                    elf_pic
                        && m.functions
                            .get(*fi as usize)
                            .is_none_or(|f| is_interp(f.meta.linkage, f.meta.visibility))
                }
                _ => fmt != ObjectFormat::Coff,
            };
            Ok(Some((sym, got)))
        } else {
            let idx = raw as usize;
            let d = m
                .data_objects
                .get(idx)
                .ok_or_else(|| CodegenError::new("wz-arm64: bad data id".into()))?;
            if d.section == DataSection::Tls {
                return Ok(None);
            }
            if fmt == ObjectFormat::Coff
                && let Some(imp) = self.dllimport_data_sym(DataId::new(raw))
            {
                return Ok(Some((imp, true)));
            }
            let got = fmt != ObjectFormat::Coff
                && (self.data_is_extern(idx) || (elf_pic && is_interp(d.linkage, d.visibility)));
            Ok(Some((self.data_syms[idx], got)))
        }
    }
}

impl Lower<'_> {
    /// Returns `true` when lowering an outlined Windows ARM64 MSVC SEH funclet.
    #[inline]
    pub(crate) fn is_seh_funclet(&self) -> bool {
        matches!(self.seh, Some(SehLowerMode::Funclet { .. }))
    }

    /// If lowering a Windows ARM64 SEH funclet, returns `(parent_fp_vreg, parent_x29_rel_off)`
    /// for parent IR stack slot `slot`.
    #[inline]
    pub(crate) fn seh_parent_slot_addr(&self, slot: u32) -> Option<(VReg, i64)> {
        if let Some(SehLowerMode::Funclet {
            parent_fp_vreg: Some(pfp),
            parent_slot_fp_offs,
            ..
        }) = &self.seh
        {
            parent_slot_fp_offs.get(slot as usize).map(|&off| (*pfp, off))
        } else {
            None
        }
    }

    /// Materializes the address of a parent IR stack slot inside an SEH funclet.
    pub(crate) fn lower_seh_parent_slot_vreg(&mut self, slot: u32) -> VReg {
        let (pfp, fp_off) = self
            .seh_parent_slot_addr(slot)
            .expect("lower_seh_parent_slot_vreg called outside SEH funclet");
        if fp_off == 0 {
            return pfp;
        }
        let d = self.new_g();
        if let Some(abs) = fp_off.checked_abs()
            && abs < 4096
        {
            let op = if fp_off < 0 {
                AddSubOp::Sub
            } else {
                AddSubOp::Add
            };
            self.real(|o| A64Inst::add_imm(op, Size::X, o.dg(d), o.ug(pfp), abs as u16));
        } else {
            let off_v = self.iconst(fp_off as u64);
            self.real(|o| {
                A64Inst::add_reg(AddSubOp::Add, Size::X, o.dg(d), o.ug(pfp), o.ug(off_v))
            });
        }
        d
    }

    /// Emits entry setup for Windows ARM64 MSVC SEH parents (`UnwindHelp = -2i64`) and
    /// funclets (captures parent establisher frame `x1` into `parent_fp_vreg` and saves it to
    /// the funclet's `est_frame_obj` slot).
    pub(crate) fn lower_seh_entry_hook(&mut self) {
        match &mut self.seh {
            None => {}
            Some(SehLowerMode::Parent { unwind_help_obj, .. }) => {
                let obj = *unwind_help_obj;
                let neg2 = self.iconst((-2i64) as u64);
                let addr = Addr {
                    base: MBase::Frame(obj),
                    reg: None,
                    off: 0,
                };
                self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), neg2, &addr, 0, true);
            }
            Some(SehLowerMode::Funclet { est_frame_obj, .. }) => {
                let obj = *est_frame_obj;
                let pfp = self.new_g();
                let mut o = OpList::default();
                o.raw(def_fixed(pfp, px(1)));
                self.emit(MKind::Args, o);
                let addr = Addr {
                    base: MBase::Frame(obj),
                    reg: None,
                    off: 0,
                };
                self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), pfp, &addr, 0, true);
                if let Some(SehLowerMode::Funclet { parent_fp_vreg, .. }) = &mut self.seh {
                    *parent_fp_vreg = Some(pfp);
                }
            }
        }
    }

    /// Validates a `CallData::funclet` token against the active [`SehLowerMode`].
    pub(crate) fn check_seh_funclet_token(&self, funclet: Option<ValueId>) -> Result<(), CodegenError> {
        match (&self.seh, funclet) {
            (None, None) | (Some(SehLowerMode::Parent { .. }), None) => Ok(()),
            (Some(SehLowerMode::Funclet { pad_val, .. }), Some(tok)) if *pad_val == tok => Ok(()),
            (Some(SehLowerMode::Funclet { .. }), None) => Ok(()),
            _ => Err(CodegenError::unsupported("mismatched SEH funclet token")),
        }
    }

    /// Lowers Windows MSVC SEH pad/ret instructions (`CatchSwitch`, `CatchPad`, `CleanupPad`,
    /// `CatchRet`, `CleanupRet`).
    pub(crate) fn lower_seh_inst(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        match inst.op {
            Opcode::CatchSwitch | Opcode::CatchPad | Opcode::CleanupPad => {
                if self.seh.is_none() {
                    return Err(CodegenError::unsupported(inst.op.as_str()));
                }
                Ok(())
            }
            Opcode::CleanupRet => {
                let ops = self.f.inst_raw_operands(inst);
                let tok = ops.first().map(|&w| ValueId::new(w));
                match (&self.seh, tok) {
                    (Some(SehLowerMode::Funclet { pad_val, .. }), Some(t)) if *pad_val == t => {
                        self.emit(MKind::Ret, OpList::default());
                        Ok(())
                    }
                    _ => Err(CodegenError::unsupported("cleanupret outside matching CleanupPad")),
                }
            }
            Opcode::CatchRet => {
                let ops = self.f.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Err(CodegenError::new("wz-arm64: malformed catchret".into()));
                }
                let tok = ValueId::new(ops[0]);
                let target_bb = BlockId::new(ops[1]);
                let (enclosing_sym, target_off) = match &self.seh {
                    Some(SehLowerMode::Funclet {
                        pad_val,
                        enclosing_sym,
                        enclosing_block_offsets,
                        ..
                    }) if *pad_val == tok => {
                        let &off = enclosing_block_offsets.get(&target_bb).ok_or_else(|| {
                            CodegenError::new(format!(
                                "wz-arm64: catchret target {target_bb:?} missing from enclosing offsets"
                            ))
                        })?;
                        (*enclosing_sym, off)
                    }
                    _ => {
                        return Err(CodegenError::unsupported(
                            "catchret outside matching CatchPad funclet",
                        ));
                    }
                };
                // On Windows ARM64, a catch funclet returns the continuation PC in `x0`.
                let addr = self.sym_addr(enclosing_sym, i64::from(target_off), false);
                let mut o = OpList::default();
                o.push_unbounded(use_fixed(addr, px(0)));
                self.emit(MKind::Ret, o);
                Ok(())
            }
            other => Err(CodegenError::unsupported(other.as_str())),
        }
    }

    /// Lowers an `Opcode::Invoke` terminator inside a Windows ARM64 MSVC SEH parent or funclet.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_seh_invoke(
        &mut self,
        inst: &Inst,
        call_tgt: CallTgt,
        callee_vreg: Option<VReg>,
        reg_uses: Vec<(VReg, PReg)>,
        clobbers: PRegSet,
        sig: &Signature,
        rets: Vec<Vec<PReg>>,
    ) -> Result<(), CodegenError> {
        let raw = self.f.inst_raw_operands(inst);
        let normal_ir = BlockId::new(raw[0]);
        let unwind_ir = BlockId::new(raw[1]);
        let normal_m = self.edge(normal_ir);
        let eh_state = match &self.seh {
            Some(SehLowerMode::Parent { invoke_states, .. })
            | Some(SehLowerMode::Funclet { invoke_states, .. }) => {
                invoke_states.get(&self.cur_ir()).copied()
            }
            None => None,
        };
        let succs = self.cfg.blocks[self.cur as usize].succs.clone();
        if succs.len() <= 1 {
            let mut o = OpList::default();
            if let Some(callee) = callee_vreg {
                o.push_unbounded(Operand::Use(callee, Constraint::AnyReg));
            }
            for (v, p) in reg_uses {
                o.push_unbounded(use_fixed(v, p));
            }
            let mut results = Vec::new();
            for regs in &rets {
                for &p in regs {
                    let v = if crate::regs::is_vec(p) {
                        self.new_f()
                    } else {
                        self.new_g()
                    };
                    o.push_unbounded(def_fixed(v, p));
                    results.push(v);
                }
            }
            o.clobbers = Some(clobbers);
            let vinst_idx = self.vc.insts.len() as u32;
            self.emit(MKind::Call { tgt: call_tgt }, o);
            if let Some(st) = eh_state {
                self.vc.seh_invoke_states.push((vinst_idx, st));
            }
            let ret_exts: Vec<AbiExt> = (0..sig.returns.len())
                .map(|k| sig.ret_attr(k).ext)
                .collect();
            let canon = self.canon_call_results(&results, &sig.returns, &ret_exts)?;
            if inst.result.is_valid() && !sig.returns.is_empty() {
                self.set(inst.result, canon);
            }
            self.emit_jump(normal_m, None)?;
        } else {
            let unwind_m = succs[1];
            let mut o = OpList::default();
            if let Some(callee) = callee_vreg {
                o.push_unbounded(Operand::Use(callee, Constraint::AnyReg));
            }
            for (v, p) in reg_uses {
                o.push_unbounded(use_fixed(v, p));
            }
            o.clobbers = Some(clobbers);
            let vinst_idx = self.vc.insts.len() as u32;
            self.emit(
                MKind::Invoke {
                    tgt: call_tgt,
                    normal: normal_m,
                    unwind: unwind_m,
                    unwind_ir,
                },
                o,
            );
            if let Some(st) = eh_state {
                self.vc.seh_invoke_states.push((vinst_idx, st));
            }
            let result = (inst.result.is_valid() && !sig.returns.is_empty()).then_some(inst.result);
            self.add_entry_action(
                normal_m,
                EntryAction::CallResults {
                    rets,
                    ret_tys: sig.returns.clone(),
                    ret_exts: (0..sig.returns.len())
                        .map(|k| sig.ret_attr(k).ext)
                        .collect(),
                    result,
                },
            );
        }
        Ok(())
    }

    /// Transfers the raw bit pattern of a scalar FP register into a 64-bit GPR
    /// (zero-extended for `f16`/`f32`) for Windows ARM64 variadic calls.
    pub(crate) fn fp_to_gpr_bits(&mut self, sz: FpSize, src: VReg) -> VReg {
        let g = self.new_g();
        match sz {
            FpSize::D => self.real(|o| A64Inst::FmovToGpr {
                size: FpSize::D,
                int_size: Size::X,
                rd: o.dg(g),
                rn: o.uv(src),
            }),
            FpSize::S => self.real(|o| A64Inst::FmovToGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dg(g),
                rn: o.uv(src),
            }),
            FpSize::H => self.real(|o| A64Inst::VecUmov {
                elem: ElemSize::H,
                rd: o.dg(g),
                rn: o.uv(src),
                index: 0,
            }),
        }
        g
    }

    /// Splits a 128-bit vector register into `(lo64, hi64)` 64-bit GPRs for Windows
    /// ARM64 variadic calls.
    pub(crate) fn vec128_to_gpr_pair(&mut self, src: VReg) -> (VReg, VReg) {
        let lo = self.new_g();
        let hi = self.new_g();
        self.real(|o| A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dg(lo),
            rn: o.uv(src),
        });
        self.real(|o| A64Inst::FmovToGprHigh {
            rd: o.dg(hi),
            rn: o.uv(src),
        });
        (lo, hi)
    }

    /// Lowers `Opcode::LandingPad` for ELF, Mach-O, and Windows GNU (`uses_gcc_seh`).
    pub(crate) fn lower_landing_pad_impl(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        if self.mi.m.target.uses_msvc_seh() {
            return Err(CodegenError::unsupported(
                "Itanium landingpad on Windows MSVC COFF",
            ));
        }
        let Some(EhAux::LandingPad {
            personality,
            is_cleanup,
            clauses,
        }) = self.f.aux_eh.get(inst.aux as usize).cloned()
        else {
            return Err(CodegenError::new(
                "wz-arm64: invalid LandingPad EhAux index".into(),
            ));
        };
        let pers_sym = *self
            .mi
            .func_syms
            .get(personality.index())
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid personality FuncId".into()))?;
        if let Some(prev) = self.itanium_personality
            && prev != pers_sym
        {
            return Err(CodegenError::new(
                "wz-arm64: conflicting personality symbols in function".into(),
            ));
        }
        self.itanium_personality = Some(pers_sym);

        let mut resolved_clauses = Vec::with_capacity(clauses.len());
        for cl in &clauses {
            match cl {
                EhClause::CatchAll => resolved_clauses.push(ItaniumLpClause::Catch(None)),
                EhClause::Catch(GlobalRef::Data(did)) => {
                    let sym = *self
                        .mi
                        .data_syms
                        .get(did.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: invalid catch DataId".into()))?;
                    resolved_clauses.push(ItaniumLpClause::Catch(Some(sym)));
                }
                EhClause::Catch(GlobalRef::Func(fid)) => {
                    let sym = *self
                        .mi
                        .func_syms
                        .get(fid.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: invalid catch FuncId".into()))?;
                    resolved_clauses.push(ItaniumLpClause::Catch(Some(sym)));
                }
                EhClause::Filter(grefs) => {
                    let mut syms = Vec::with_capacity(grefs.len());
                    for gref in grefs {
                        match gref {
                            GlobalRef::Data(did) => {
                                let sym = *self.mi.data_syms.get(did.index()).ok_or_else(|| {
                                    CodegenError::new("wz-arm64: invalid filter DataId".into())
                                })?;
                                syms.push(sym);
                            }
                            GlobalRef::Func(fid) => {
                                let sym = *self.mi.func_syms.get(fid.index()).ok_or_else(|| {
                                    CodegenError::new("wz-arm64: invalid filter FuncId".into())
                                })?;
                                syms.push(sym);
                            }
                        }
                    }
                    resolved_clauses.push(ItaniumLpClause::Filter(syms));
                }
            }
        }

        let pad = self.cur_ir();
        self.itanium_landing_pads.push((
            pad,
            ItaniumLpDesc {
                is_cleanup,
                clauses: resolved_clauses,
            },
        ));

        let Some(&(exn, sel)) = self.lp_regs.get(&pad.raw()) else {
            return Err(CodegenError::new(format!(
                "wz-arm64: landing pad {pad:?} is not the unwind destination of any invoke"
            )));
        };
        let res = inst.result;
        if res.is_valid() {
            let ty = self.ty(res);
            if ty.pair_elements() != Some((TypeId::PTR, TypeId::I32)) {
                return Err(CodegenError::unsupported(&format!("landing pad of type {ty}")));
            }
            let s32 = self.zext_from(sel, 32);
            self.set(res, vec![exn, s32]);
        }
        Ok(())
    }
}
