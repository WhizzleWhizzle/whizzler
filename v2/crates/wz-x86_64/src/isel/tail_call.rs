//! Shared call-argument lowering (including `ParamKind::ByVal`) and `Opcode::TailCall`
//! legality + lowering for `wz-x86_64`.

use wz_ir::{CallData, CallTarget, Inst, ParamKind, Signature, TypeId, ValueId};
use wz_regalloc::{Operand, PReg, RegClass, VReg};
use wz_target::CallingConv;

use crate::CodegenError;
use crate::abi::{AbiKind, ArgLoc, CallAbiLayout, RetLoc, plan_call_abi};
use crate::enc::regs::{Gpr, GprSize, SymRef, VecWidth};
use crate::regs::{callee_saved_reg_set, preg_class, preg_gpr, vec_reg_of};
use crate::vcode::{MKind, ScalarCvtKind, VAddr, def_any, def_fixed, use_any, use_fixed};

use super::{LowerCtx, ValRep};

pub(super) type ResolvedCallTarget =
    (Option<VReg>, Vec<ValueId>, Signature, Option<SymRef>, bool);

/// Resolves a `Call`/`Invoke`/`TailCall` target into `(callee_vreg, arg_vals, sig, direct_sym, is_extern)`.
///
/// On PE/COFF targets, direct calls to `dllimport` functions load the runtime function pointer
/// from `[rip + __imp_<name>]` (`RelocKind::CoffRel32`) and lower as an indirect call/tail-jump.
pub(super) fn resolve_call_target(
    ctx: &mut LowerCtx<'_>,
    target: &CallTarget,
    raw_ops: &[u32],
    kind_label: &str,
) -> Result<ResolvedCallTarget, CodegenError> {
    match target {
        CallTarget::Direct(fid) => {
            let sig = ctx
                .mi
                .module
                .func_signature(*fid)
                .cloned()
                .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown callee {fid}")))?;
            let args: Vec<ValueId> = raw_ops.iter().map(|&w| ValueId::new(w)).collect();
            if let Some(imp_sym) = ctx.mi.dllimport_func_sym(*fid) {
                let ptr = super::tls::emit_load_dllimport_ptr(ctx, imp_sym);
                return Ok((Some(ptr), args, sig, None, true));
            }
            let sym = ctx.mi.func_sym(*fid)?;
            let is_ext = ctx.mi.module.extern_func(*fid).is_some();
            Ok((None, args, sig, Some(sym), is_ext))
        }
        CallTarget::Indirect(sig) => {
            if raw_ops.is_empty() {
                return Err(CodegenError::new(format!(
                    "wz-x86_64: indirect {kind_label} missing callee pointer"
                )));
            }
            let ptr = ctx.val_reg(ValueId::new(raw_ops[0]))?;
            let args: Vec<ValueId> = raw_ops[1..].iter().map(|&w| ValueId::new(w)).collect();
            Ok((Some(ptr), args, sig.clone(), None, true))
        }
    }
}

/// Copies `size` bytes from `[src_ptr + 0..size)` into the outgoing stack argument area
/// starting at `[rsp + out_disp]`.
fn emit_copy_ptr_to_out_arg(
    ctx: &mut LowerCtx<'_>,
    src_ptr: VReg,
    out_disp: i32,
    size: u32,
) -> Result<(), CodegenError> {
    let mut off: i32 = 0;
    let total = size as i32;
    while off < total {
        let rem = total - off;
        let (chunk, ty) = if rem >= 8 {
            (8, TypeId::I64)
        } else if rem >= 4 {
            (4, TypeId::I32)
        } else if rem >= 2 {
            (2, TypeId::I16)
        } else {
            (1, TypeId::I8)
        };
        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.emit_load_typed(
            tmp,
            ty,
            VAddr::BaseDisp {
                base_op: 0,
                disp: off,
                seg: None,
            },
            &[use_any(src_ptr)],
        )?;
        ctx.emit_store_typed(tmp, ty, VAddr::OutArg { disp: out_disp + off }, &[])?;
        off += chunk;
    }
    Ok(())
}

/// Lowers all arguments for a `Call`, `Invoke`, or fallback `TailCall` into `call_ops` and
/// outgoing stack stores, including `ParamKind::ByVal` (both Win64 and SysV64), Win64
/// variadic FP mirroring, and SysV64 variadic `al` vector-argument count.
///
/// Updates `ctx.max_out_stack` and returns `(touches_wide_avx, implicit_f128_sret_off)`.
pub(super) fn lower_call_args(
    ctx: &mut LowerCtx<'_>,
    layout: &CallAbiLayout,
    args: &[ValueId],
    arg_tys: &[TypeId],
    call_ops: &mut Vec<Operand>,
) -> Result<(bool, Option<i32>), CodegenError> {
    let mut out_cursor = layout.outgoing_arg_bytes;
    let mut implicit_f128_sret_off: Option<i32> = None;
    if let RetLoc::Indirect {
        sret_param_index: usize::MAX,
        sret_in_reg,
        ..
    } = layout.ret
    {
        let off = out_cursor.next_multiple_of(16);
        out_cursor = off + 16;
        let ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::OutArg { disp: off as i32 },
            },
            &[def_any(ptr)],
        );
        call_ops.push(use_fixed(ptr, sret_in_reg));
        implicit_f128_sret_off = Some(off as i32);
    }
    let mut touches_wide_avx = false;

    for (i, slot) in layout.args.iter().enumerate() {
        let v = args[i];
        let ty = arg_tys[i];
        if let ParamKind::ByVal { size, align } = slot.kind {
            let src_ptr = ctx.val_reg(v)?;
            let Some(&loc) = slot.locs.first() else {
                continue;
            };
            match loc {
                ArgLoc::Indirect(p) => {
                    let a = align.max(8);
                    let copy_off = out_cursor.next_multiple_of(a);
                    out_cursor = copy_off + size.next_multiple_of(8);
                    emit_copy_ptr_to_out_arg(ctx, src_ptr, copy_off as i32, size)?;
                    let copy_ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
                    ctx.vcode.push_inst(
                        MKind::LeaMem {
                            addr: VAddr::OutArg {
                                disp: copy_off as i32,
                            },
                        },
                        &[def_any(copy_ptr)],
                    );
                    call_ops.push(use_fixed(copy_ptr, p));
                }
                ArgLoc::IndirectStack(disp) => {
                    let a = align.max(8);
                    let copy_off = out_cursor.next_multiple_of(a);
                    out_cursor = copy_off + size.next_multiple_of(8);
                    emit_copy_ptr_to_out_arg(ctx, src_ptr, copy_off as i32, size)?;
                    let copy_ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
                    ctx.vcode.push_inst(
                        MKind::LeaMem {
                            addr: VAddr::OutArg {
                                disp: copy_off as i32,
                            },
                        },
                        &[def_any(copy_ptr)],
                    );
                    ctx.emit_store_typed(copy_ptr, TypeId::PTR, VAddr::OutArg { disp }, &[])?;
                }
                ArgLoc::Reg(p) => {
                    let load_ty = match size {
                        1 => TypeId::I8,
                        2 => TypeId::I16,
                        4 => TypeId::I32,
                        _ => TypeId::I64,
                    };
                    let val_r = ctx.vcode.new_vreg(RegClass::Gpr64);
                    ctx.emit_load_typed(
                        val_r,
                        load_ty,
                        VAddr::BaseDisp {
                            base_op: 0,
                            disp: 0,
                            seg: None,
                        },
                        &[use_any(src_ptr)],
                    )?;
                    call_ops.push(use_fixed(val_r, p));
                }
                ArgLoc::Stack(disp) => {
                    if layout.abi == AbiKind::Win64 && matches!(size, 1 | 2 | 4 | 8) {
                        let load_ty = match size {
                            1 => TypeId::I8,
                            2 => TypeId::I16,
                            4 => TypeId::I32,
                            _ => TypeId::I64,
                        };
                        let val_r = ctx.vcode.new_vreg(RegClass::Gpr64);
                        ctx.emit_load_typed(
                            val_r,
                            load_ty,
                            VAddr::BaseDisp {
                                base_op: 0,
                                disp: 0,
                                seg: None,
                            },
                            &[use_any(src_ptr)],
                        )?;
                        ctx.emit_store_typed(val_r, load_ty, VAddr::OutArg { disp }, &[])?;
                    } else {
                        emit_copy_ptr_to_out_arg(ctx, src_ptr, disp, size)?;
                    }
                }
            }
            continue;
        }

        let parts: Vec<(VReg, TypeId)> = match ctx.val_reps[v.index()] {
            ValRep::None => Vec::new(),
            ValRep::Single(_) => {
                let r = ctx.val_reg(v)?;
                let r = ctx.apply_abi_ext(r, ty, slot.ext);
                vec![(r, ty)]
            }
            ValRep::Pair(_, _) => {
                let (a, b) = ctx.val_pair(v)?;
                if ty == TypeId::I128 {
                    vec![(a, TypeId::I64), (b, TypeId::I64)]
                } else if let Some((t0, t1)) = ty.pair_elements() {
                    vec![(a, t0), (b, t1)]
                } else {
                    vec![(a, TypeId::I64), (b, TypeId::I64)]
                }
            }
            ValRep::Triple(_, _, _) => {
                let (a, b, c) = ctx.val_triple(v)?;
                if let Some((elem, _)) = ty.multi_elements() {
                    vec![(a, elem), (b, elem), (c, elem)]
                } else {
                    let t1 = ty.pair_elements().map_or(TypeId::I64, |(_, y)| y);
                    vec![(a, TypeId::I64), (b, TypeId::I64), (c, t1)]
                }
            }
        };

        for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
            match loc {
                ArgLoc::Indirect(p) if pty == TypeId::F128 => {
                    let ptr = super::f128::spill_f128_to_out_slot(ctx, vr, &mut out_cursor)?;
                    call_ops.push(use_fixed(ptr, p));
                }
                ArgLoc::IndirectStack(disp) if pty == TypeId::F128 => {
                    let ptr = super::f128::spill_f128_to_out_slot(ctx, vr, &mut out_cursor)?;
                    ctx.emit_store_typed(ptr, TypeId::PTR, VAddr::OutArg { disp }, &[])?;
                }
                ArgLoc::Reg(p) | ArgLoc::Indirect(p) => {
                    if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                        touches_wide_avx = true;
                    }
                    call_ops.push(use_fixed(vr, p));
                    // Win64 variadic FP mirroring: duplicate xmm{i} bits into matching GPR.
                    if let Some(mirror) = slot.mirror_gpr {
                        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                        let kind = if pty == TypeId::F32 {
                            ScalarCvtKind::XmmToGpr32
                        } else {
                            ScalarCvtKind::XmmToGpr64
                        };
                        ctx.vcode
                            .push_inst(MKind::ScalarCvt { kind }, &[use_any(vr), def_any(tmp)]);
                        call_ops.push(use_fixed(tmp, preg_gpr(mirror)));
                    }
                }
                ArgLoc::Stack(disp) | ArgLoc::IndirectStack(disp) => {
                    ctx.emit_store_typed(vr, pty, VAddr::OutArg { disp }, &[])?;
                }
            }
        }
    }

    ctx.max_out_stack = ctx.max_out_stack.max(out_cursor);

    // SysV64 variadic calls set `al` to the number of XMM argument registers (`0..=8`).
    if let Some(nxmm) = layout.al_xmm_count {
        let v_al = ctx.materialize_const(GprSize::B32, u64::from(nxmm));
        call_ops.push(use_fixed(v_al, preg_gpr(Gpr::Rax)));
    }

    Ok((touches_wide_avx, implicit_f128_sret_off))
}

/// Returns `true` iff a `TailCall` to `(sig, layout)` may legally be lowered as a direct
/// epilogue-teardown + `jmp` sibling tail call; otherwise it must fall back to `call` + `ret`.
pub(super) fn can_direct_tail_call(
    ctx: &LowerCtx<'_>,
    sig: &Signature,
    layout: &CallAbiLayout,
    args: &[ValueId],
) -> bool {
    let caller_cc = ctx.func_abi.calling_conv;
    let callee_cc = layout.calling_conv;

    // 1. Disallow Naked functions, active SEH frames/funclets, and dynamic stack allocations.
    if caller_cc == CallingConv::Naked
        || ctx.func.meta.calling_conv == CallingConv::Naked
        || callee_cc == CallingConv::Naked
        || ctx.seh.is_some()
        || ctx.has_dynamic_alloca
    {
        return false;
    }

    // 2. Caller and callee must share the exact same ABI family, callee-saved register set,
    //    and Vectorcall vs standard Win64 argument/shadow-space discipline.
    if ctx.abi != layout.abi
        || callee_saved_reg_set(ctx.abi, caller_cc)
            != callee_saved_reg_set(layout.abi, callee_cc)
        || (caller_cc == CallingConv::Vectorcall) != (callee_cc == CallingConv::Vectorcall)
    {
        return false;
    }

    // 3. Neither caller nor callee may use hidden `sret` indirect return.
    let caller_uses_sret = ctx.sret_vreg.is_some()
        || matches!(ctx.func_abi.ret, RetLoc::Indirect { .. })
        || ctx.func_abi.params.iter().any(|p| p.kind == ParamKind::SRet);
    let callee_uses_sret = matches!(layout.ret, RetLoc::Indirect { .. })
        || layout.args.iter().any(|a| a.kind == ParamKind::SRet);
    if caller_uses_sret || callee_uses_sret {
        return false;
    }

    // 4. Caller and callee return ABI/layout, types, and extension attributes must match.
    let ret_ext_match = ctx.func.sig.returns.len() == sig.returns.len()
        && (0..sig.returns.len()).all(|k| ctx.func.sig.ret_attr(k).ext == sig.ret_attr(k).ext);
    if ctx.func_abi.ret != layout.ret || ctx.func.sig.returns != sig.returns || !ret_ext_match {
        return false;
    }

    // 5. No `byval` arguments, SysV64 variadic `al` count, or outgoing arg area exceeding the
    //    caller's incoming argument/home area. Stack arguments (`ArgLoc::Stack`) are permitted
    //    when passed through untouched from the identical incoming caller parameter slot.
    let stack_args_ok = layout.args.iter().enumerate().all(|(i, a)| {
        if matches!(a.kind, ParamKind::ByVal { .. }) {
            return false;
        }
        if a.locs.iter().any(|l| matches!(l, ArgLoc::IndirectStack(_))) {
            return false;
        }
        if a.locs.iter().any(|l| matches!(l, ArgLoc::Stack(_))) {
            return !ctx.func.sig.variadic
                && !sig.variadic
                && args.get(i).copied() == ctx.func.params.get(i).copied()
                && ctx.func.sig.params.get(i) == sig.params.get(i)
                && ctx.func_abi.params.get(i).is_some_and(|cp| {
                    cp.locs == a.locs && cp.kind == a.kind && cp.ext == a.ext
                });
        }
        true
    });
    let caller_arg_area = ctx.func_abi.shadow_space_bytes + ctx.func_abi.incoming_stack_bytes;
    stack_args_ok
        && layout.al_xmm_count.is_none()
        && layout.outgoing_arg_bytes <= caller_arg_area
}

impl LowerCtx<'_> {
    /// Lowers a guaranteed `Opcode::TailCall` terminator (register-args direct tail jump
    /// when [`can_direct_tail_call`] holds, with safe `Call` + `Ret` fallback otherwise).
    pub(super) fn lower_tail_call(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let cd: CallData = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid TailCall CallData".to_owned()))?;
        let func = self.func;
        let raw_ops = func.inst_raw_operands(&inst);
        let (callee_vreg, args, sig, direct_sym, is_extern) =
            resolve_call_target(self, &cd.target, raw_ops, "tail call")?;
        let arg_tys: Vec<TypeId> = args.iter().map(|&v| self.val_ty(v)).collect();
        let layout = plan_call_abi(
            &self.mi.module.target,
            &sig,
            &arg_tys,
            cd.fixed_arg_count.map(usize::from),
            self.features,
        )?;

        if can_direct_tail_call(self, &sig, &layout, &args) {
            let mut fixed_uses = Vec::new();
            if let Some(r) = callee_vreg {
                fixed_uses.push(use_fixed(r, preg_gpr(Gpr::Rax)));
            }
            let mut passes_wide_avx = false;
            for (i, slot) in layout.args.iter().enumerate() {
                if !slot
                    .locs
                    .iter()
                    .any(|l| matches!(l, ArgLoc::Reg(_) | ArgLoc::Indirect(_)))
                {
                    continue;
                }
                let v = args[i];
                let ty = arg_tys[i];
                let parts: Vec<(VReg, TypeId)> = match self.val_reps[v.index()] {
                    ValRep::None => Vec::new(),
                    ValRep::Single(_) => {
                        let r = self.val_reg(v)?;
                        vec![(self.apply_abi_ext(r, ty, slot.ext), ty)]
                    }
                    ValRep::Pair(_, _) => {
                        let (a, b) = self.val_pair(v)?;
                        if ty == TypeId::I128 {
                            vec![(a, TypeId::I64), (b, TypeId::I64)]
                        } else if let Some((t0, t1)) = ty.pair_elements() {
                            vec![(a, t0), (b, t1)]
                        } else {
                            vec![(a, TypeId::I64), (b, TypeId::I64)]
                        }
                    }
                    ValRep::Triple(_, _, _) => {
                        let (a, b, c) = self.val_triple(v)?;
                        if let Some((elem, _)) = ty.multi_elements() {
                            vec![(a, elem), (b, elem), (c, elem)]
                        } else {
                            let t1 = ty.pair_elements().map_or(TypeId::I64, |(_, y)| y);
                            vec![(a, TypeId::I64), (b, TypeId::I64), (c, t1)]
                        }
                    }
                };
                for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
                    if let ArgLoc::Reg(p) | ArgLoc::Indirect(p) = loc {
                        if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                            passes_wide_avx = true;
                        }
                        fixed_uses.push(use_fixed(vr, p));
                        if let Some(mirror) = slot.mirror_gpr {
                            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                            let kind = if pty == TypeId::F32 {
                                ScalarCvtKind::XmmToGpr32
                            } else {
                                ScalarCvtKind::XmmToGpr64
                            };
                            self.vcode
                                .push_inst(MKind::ScalarCvt { kind }, &[use_any(vr), def_any(tmp)]);
                            fixed_uses.push(use_fixed(tmp, preg_gpr(mirror)));
                        }
                    }
                }
            }
            if !fixed_uses.is_empty() {
                self.vcode.push_inst(MKind::FixedUses, &fixed_uses);
            }
            let cc = sig.calling_conv;
            if let Some(sym) = direct_sym {
                self.vcode.push_inst(
                    MKind::TailCallDirect {
                        sym,
                        cc,
                        passes_wide_avx,
                    },
                    &[],
                );
            } else {
                self.vcode.push_inst(
                    MKind::TailCallIndirect {
                        cc,
                        target_reg: Gpr::Rax,
                        passes_wide_avx,
                    },
                    &[],
                );
            }
            return Ok(());
        }

        // Safe fallback: emit normal `Call` (handling stack args, `ByVal`, cross-ABI, `sret`,
        // incompatible CCs, etc.) followed by `Ret`.
        self.has_calls = true;
        let mut call_ops = Vec::new();
        if let Some(r) = callee_vreg {
            call_ops.push(use_any(r));
        }
        let (mut touches_wide_avx, implicit_f128_sret_off) =
            lower_call_args(self, &layout, &args, &arg_tys, &mut call_ops)?;

        let mut ret_vregs: Vec<(VReg, PReg)> = Vec::new();
        if let RetLoc::Regs(regs) = &layout.ret {
            for &p in regs {
                if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                    touches_wide_avx = true;
                }
                let class = preg_class(p).unwrap_or(RegClass::Gpr64);
                let tmp = self.vcode.new_vreg(class);
                call_ops.push(def_fixed(tmp, p));
                ret_vregs.push((tmp, p));
            }
        }
        call_ops.push(Operand::CallClobberSet(layout.clobbers));
        if self.vcode.uses_wide_avx && is_extern && !touches_wide_avx {
            self.vcode.push_inst(MKind::Vzeroupper, &[]);
        }
        let cc = sig.calling_conv;
        if let Some(sym) = direct_sym {
            self.vcode
                .push_inst(MKind::CallDirect { sym, cc }, &call_ops);
        } else {
            self.vcode.push_inst(MKind::CallIndirect { cc }, &call_ops);
        }

        if let Some(off) = implicit_f128_sret_off {
            let tmp = self.vcode.new_vreg(RegClass::Vec128);
            self.emit_load_typed(tmp, TypeId::F128, VAddr::OutArg { disp: off }, &[])?;
            match &self.func_abi.ret {
                RetLoc::Indirect { .. } => {
                    if let Some(sv) = self.sret_vreg {
                        self.emit_store_typed(
                            tmp,
                            TypeId::F128,
                            VAddr::BaseDisp {
                                base_op: 0,
                                disp: 0,
                                seg: None,
                            },
                            &[use_any(sv)],
                        )?;
                        self.vcode
                            .push_inst(MKind::FixedUses, &[use_fixed(sv, preg_gpr(Gpr::Rax))]);
                    }
                }
                RetLoc::Regs(caller_regs) if caller_regs.len() == 1 => {
                    self.vcode
                        .push_inst(MKind::FixedUses, &[use_fixed(tmp, caller_regs[0])]);
                }
                _ => {}
            }
        } else {
            match &self.func_abi.ret {
                RetLoc::Regs(caller_regs) if caller_regs.len() == ret_vregs.len() => {
                    let uses: Vec<Operand> = ret_vregs
                        .iter()
                        .zip(caller_regs.iter())
                        .filter(|&(&(_, cp), &caller_p)| preg_class(cp) == preg_class(caller_p))
                        .map(|(&(v, _), &caller_p)| use_fixed(v, caller_p))
                        .collect();
                    if !uses.is_empty() {
                        self.vcode.push_inst(MKind::FixedUses, &uses);
                    }
                }
                RetLoc::Indirect { .. } => {
                    if let Some(sv) = self.sret_vreg {
                        self.vcode
                            .push_inst(MKind::FixedUses, &[use_fixed(sv, preg_gpr(Gpr::Rax))]);
                    }
                }
                _ => {}
            }
        }
        self.vcode.push_inst(MKind::Ret, &[]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isel::{LoweredFunc, ModuleInfo, lower_function};
    use crate::{ModuleCtx, compile_module};
    use wz_ir::{Module, ModuleBuilder, ParamAttrs, verify_module};
    use wz_target::TargetSpec;

    fn compile_and_lower(m: &Module, verify: bool) -> LoweredFunc {
        if verify {
            verify_module(m).expect("test IR must verify");
        }
        let n_funcs = m.func_index.len();
        let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: n_funcs as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let mi = ModuleInfo::new(m, func_syms.clone(), Vec::new(), Vec::new(), ctx.first_free_sym)
            .with_pic(true);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
        let _compiled = compile_module(m, &ctx).expect("compile_module");
        lowered
    }

    fn has_direct_tail(lowered: &LoweredFunc) -> bool {
        lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::TailCallDirect { .. } | MKind::TailCallIndirect { .. }))
    }

    fn has_call_and_ret(lowered: &LoweredFunc) -> bool {
        let has_call = lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::CallDirect { .. } | MKind::CallIndirect { .. }));
        let has_ret = lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::Ret));
        has_call && has_ret
    }

    #[test]
    fn cross_abi_tail_call_falls_back_to_call_and_ret() {
        for (triple, caller_cc, callee_cc) in [
            ("x86_64-unknown-linux-gnu", CallingConv::SysV64, CallingConv::Win64),
            ("x86_64-pc-windows-msvc", CallingConv::Win64, CallingConv::SysV64),
            ("x86_64-pc-windows-msvc", CallingConv::Win64, CallingConv::Vectorcall),
            ("x86_64-pc-windows-msvc", CallingConv::Vectorcall, CallingConv::Win64),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let callee = mb.declare_extern(
                "ext_callee",
                Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], callee_cc),
            );
            let caller = mb.declare_function(
                "cross_abi_caller",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                caller_cc,
            );
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                let b = fb.param(1);
                fb.tail_call(callee, &[a, b], None);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_and_lower(&m, true);
            assert!(
                !has_direct_tail(&lowered),
                "{triple}: cross-ABI tail call ({caller_cc:?} -> {callee_cc:?}) must not emit direct tail jump"
            );
            assert!(
                has_call_and_ret(&lowered),
                "{triple}: cross-ABI tail call must fall back to Call + Ret"
            );
        }
    }

    #[test]
    fn incompatible_calling_conv_tail_call_falls_back_to_call_and_ret() {
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            for caller_cc in [
                CallingConv::PreserveAll,
                CallingConv::PreserveMost,
                CallingConv::Cold,
            ] {
                let target = TargetSpec::parse(triple).unwrap();
                let mut mb = ModuleBuilder::new(target);
                let callee = mb.declare_extern(
                    "c_callee",
                    Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
                );
                let caller = mb.declare_function(
                    "compat_caller",
                    vec![TypeId::I64],
                    vec![TypeId::I64],
                    caller_cc,
                );
                {
                    let mut fb = mb.build_function(caller);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    let a = fb.param(0);
                    fb.tail_call(callee, &[a], None);
                    fb.finish();
                }
                let m = mb.finish();
                let lowered = compile_and_lower(&m, true);
                assert!(
                    !has_direct_tail(&lowered),
                    "{triple}: {caller_cc:?} -> C tail call must not direct-jump"
                );
                assert!(
                    has_call_and_ret(&lowered),
                    "{triple}: {caller_cc:?} -> C tail call must fall back to Call + Ret"
                );
            }
        }
    }

    #[test]
    fn return_abi_mismatch_and_sret_tail_calls_fall_back() {
        // Return ABI mismatch: caller returns i64, callee returns f64 (checked directly in isel).
        {
            let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let callee = mb.declare_extern(
                "ret_f64",
                Signature::new(vec![TypeId::I64], vec![TypeId::F64], CallingConv::SysV64),
            );
            let caller = mb.declare_function(
                "ret_i64_caller",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                fb.tail_call(callee, &[a], None);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_and_lower(&m, false);
            assert!(
                !has_direct_tail(&lowered),
                "mismatched return ABI (i64 vs f64) must not emit direct tail jump"
            );
            assert!(has_call_and_ret(&lowered));
        }

        // `sret` caller -> `sret` callee must fall back to Call + Ret.
        {
            let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Win64)
                .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("sret_callee", sret_sig.clone());
            let caller = mb.declare_function_sig("sret_caller", sret_sig);
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let out_p = fb.param(0);
                let v = fb.param(1);
                fb.tail_call(callee, &[out_p, v], None);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_and_lower(&m, true);
            assert!(
                !has_direct_tail(&lowered),
                "sret tail call must not emit direct tail jump"
            );
            assert!(has_call_and_ret(&lowered));
        }
    }

    #[test]
    fn byval_tail_call_lowers_cleanly_on_sysv64_and_win64() {
        for (triple, cc, byval_size) in [
            ("x86_64-unknown-linux-gnu", CallingConv::SysV64, 24u32),
            ("x86_64-pc-windows-msvc", CallingConv::Win64, 8u32),
            ("x86_64-pc-windows-msvc", CallingConv::Win64, 24u32),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let callee_sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], cc)
                .with_param_attrs(vec![ParamAttrs::byval(byval_size, 8)]);
            let callee = mb.declare_extern("byval_callee", callee_sig);
            let caller = mb.declare_function(
                "byval_tail_caller",
                vec![TypeId::I64],
                vec![TypeId::I64],
                cc,
            );
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                let slot = fb.create_slot(byval_size, 8);
                fb.switch_to_block(bb);
                let x = fb.param(0);
                let sp = fb.addr_of_slot(slot);
                fb.store(sp, x, 8);
                fb.tail_call(callee, &[sp], None);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_and_lower(&m, true);
            assert!(
                !has_direct_tail(&lowered),
                "{triple} byval({byval_size}) tail call must use Call + Ret fallback"
            );
            assert!(
                has_call_and_ret(&lowered),
                "{triple} byval({byval_size}) tail call must emit Call + Ret"
            );
        }
    }

    #[test]
    fn legal_direct_tail_call_still_emits_direct_jmp() {
        for (triple, cc) in [
            ("x86_64-unknown-linux-gnu", CallingConv::SysV64),
            ("x86_64-pc-windows-msvc", CallingConv::Win64),
            ("x86_64-unknown-linux-gnu", CallingConv::PreserveAll),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let callee = mb.declare_extern(
                "tail_target",
                Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc),
            );
            let caller = mb.declare_function(
                "tail_caller",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                cc,
            );
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                let b = fb.param(1);
                let sum = fb.add(a, b);
                fb.tail_call(callee, &[sum, b], None);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_and_lower(&m, true);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::TailCallDirect { .. })),
                "{triple} ({cc:?}): valid tail call must still emit MKind::TailCallDirect"
            );
        }
    }
}
