//! Shared call-argument lowering (including `ParamKind::ByVal`) and `Opcode::TailCall`
//! legality + lowering for `wz-x86_64`.

use wz_ir::{AbiExt, CallData, CallTarget, Inst, ParamKind, Signature, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass, VReg};
use wz_target::{CallingConv, Os};

use crate::CodegenError;
use crate::abi::{AbiKind, ArgLoc, ArgSlot, CallAbiLayout, RetLoc, plan_call_abi};
use crate::emit::call_args::late_arg_count;
use crate::enc::regs::{Gpr, GprSize, SymRef, VecWidth};
use crate::regs::{
    arg_vreg_home, call_clobbers_for_target, callee_saved_reg_set, preg_class, preg_gpr, vec_reg_of,
};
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

/// The largest integer that fits in `rem` bytes, and its size.
fn copy_chunk(rem: i32) -> (i32, TypeId) {
    match rem {
        8.. => (8, TypeId::I64),
        4.. => (4, TypeId::I32),
        2.. => (2, TypeId::I16),
        _ => (1, TypeId::I8),
    }
}

/// Loads the `ty` at `[src_ptr + disp]`.
fn load_chunk(
    ctx: &mut LowerCtx<'_>,
    src_ptr: VReg,
    disp: i32,
    ty: TypeId,
) -> Result<VReg, CodegenError> {
    let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
    let addr = VAddr::BaseDisp { base_op: 0, disp, seg: None };
    ctx.emit_load_typed(tmp, ty, addr, &[use_any(src_ptr)])?;
    Ok(tmp)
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
        let (chunk, ty) = copy_chunk(total - off);
        let tmp = load_chunk(ctx, src_ptr, off, ty)?;
        ctx.emit_store_typed(tmp, ty, VAddr::OutArg { disp: out_disp + off }, &[])?;
        off += chunk;
    }
    Ok(())
}

/// Returns the registers that hold argument `v`, extended as its slot demands, with their types.
fn arg_parts(
    ctx: &mut LowerCtx<'_>,
    v: ValueId,
    ty: TypeId,
    ext: AbiExt,
) -> Result<Vec<(VReg, TypeId)>, CodegenError> {
    Ok(match ctx.val_reps[v.index()] {
        ValRep::None => Vec::new(),
        ValRep::Single(_) => {
            let r = ctx.val_reg(v)?;
            vec![(ctx.apply_abi_ext(r, ty, ext), ty)]
        }
        ValRep::Pair(_, _) => {
            let (a, b) = ctx.val_pair(v)?;
            let (t0, t1) = ty.pair_elements().unwrap_or((TypeId::I64, TypeId::I64));
            vec![(a, t0), (b, t1)]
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
    })
}

/// Returns what a call clobbers. libgcc's unwinder restores only the registers the C convention
/// preserves before it enters a landing pad, so on Linux an `invoke` can't rely on more.
pub(super) fn call_site_clobbers(
    ctx: &LowerCtx<'_>,
    layout: &CallAbiLayout,
    is_invoke: bool,
) -> PRegSet {
    let target = &ctx.mi.module.target;
    if !is_invoke || target.os != Os::Linux {
        return layout.clobbers;
    }
    let c = call_clobbers_for_target(target, CallingConv::C, ctx.features);
    layout.clobbers.union(c)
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
        let on_stack = slot.locs.iter().any(|l| matches!(l, ArgLoc::Stack(_)));
        if let ParamKind::ByVal { align, .. } = slot.kind {
            ctx.vcode.out_arg_align = ctx.vcode.out_arg_align.max(align);
        } else if on_stack {
            ctx.vcode.out_arg_align = ctx.vcode.out_arg_align.max(slot.align);
        }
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

        let parts = arg_parts(ctx, v, ty, slot.ext)?;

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
                    call_ops.push(use_fixed(vr, arg_vreg_home(layout.calling_conv, p)));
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

/// Returns `true` iff a `TailCall` to `(sig, layout)` with `args` may legally be lowered as a direct
/// epilogue-teardown + `jmp` sibling tail call; otherwise it must fall back to `call` + `ret`.
pub(super) fn can_direct_tail_call(
    ctx: &LowerCtx<'_>,
    sig: &Signature,
    layout: &CallAbiLayout,
    args: &[ValueId],
    must_tail: bool,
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

    // 5. The caller's `ret` and the callee's must release the same argument bytes.
    if ctx.func_abi.callee_pop_bytes != layout.callee_pop_bytes {
        return false;
    }

    // 6. The teardown restores the registers the caller preserves, which must not undo what the
    //    callee gets in one. A parameter that stays where it came in is already right.
    let preserved = callee_saved_reg_set(ctx.abi, caller_cc);
    let clobbers_arg = layout.args.iter().zip(args).any(|(slot, &v)| {
        slot.locs.iter().any(|l| match l {
            ArgLoc::Reg(p) | ArgLoc::Indirect(p) => preserved.contains(*p),
            ArgLoc::Stack(_) | ArgLoc::IndirectStack(_) => false,
        }) && !stays_in_place(ctx, v, slot)
    });

    // 7. No SysV64 variadic `al` count, no pointers to copies in the caller's frame, and all
    //    stack arguments and shadow space inside the caller's own incoming area.
    let has_indirect_copy = layout.args.iter().any(|a| {
        a.locs.iter().any(|l| matches!(l, ArgLoc::IndirectStack(_)))
            || (matches!(a.kind, ParamKind::ByVal { .. })
                && !a.locs.iter().all(|l| matches!(l, ArgLoc::Stack(_))))
    });
    !clobbers_arg
        && !has_indirect_copy
        && layout.al_xmm_count.is_none()
        && stack_args_fit(ctx, layout, must_tail)
}

/// Returns `true` if `v` is the caller's parameter that arrived just as `slot` passes it on.
fn stays_in_place(ctx: &LowerCtx<'_>, v: ValueId, slot: &ArgSlot) -> bool {
    let param = ctx.func.params.iter().position(|&p| p == v);
    param.is_some_and(|i| {
        let own = &ctx.func_abi.params[i];
        own.locs == slot.locs && own.ext == slot.ext && own.kind == ParamKind::Plain
    })
}

/// Returns `true` if a jump can leave the callee's stack arguments where the caller's came in.
/// Other than for a guaranteed tail call it is only worth it where the callee pops them.
fn stack_args_fit(ctx: &LowerCtx<'_>, layout: &CallAbiLayout, must_tail: bool) -> bool {
    let on_stack = |a: &&ArgSlot| a.locs.iter().any(|l| matches!(l, ArgLoc::Stack(_)));
    let caller = &ctx.func_abi;
    let area = caller.shadow_space_bytes + caller.incoming_stack_bytes;
    if !layout.args.iter().any(|a| on_stack(&a)) {
        return layout.outgoing_arg_bytes <= area;
    }
    let align = |args: &[ArgSlot]| args.iter().filter(on_stack).map(|a| a.align).max();
    (must_tail || layout.calling_conv == CallingConv::Tail)
        && layout.outgoing_arg_bytes <= area
        && align(&layout.args) <= align(&caller.params).max(Some(16))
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

        // The jump target sits in `rax`, which a teardown that restores `rax` would overwrite.
        let target_survives = callee_vreg.is_none()
            || !callee_saved_reg_set(self.abi, self.func_abi.calling_conv).contains(preg_gpr(Gpr::Rax));
        let must_tail = inst.flags.contains(wz_ir::InstFlags::MUST_TAIL);
        if target_survives && can_direct_tail_call(self, &sig, &layout, &args, must_tail) {
            return self.lower_direct_tail_call(callee_vreg, direct_sym, &layout, &args, &arg_tys);
        }

        if must_tail {
            return Err(CodegenError::new(
                "wz-x86_64: unsupported `become` that can't be a jump".to_owned(),
            ));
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
        let pop = layout.callee_pop_bytes;
        if let Some(sym) = direct_sym {
            self.vcode
                .push_inst(MKind::CallDirect { sym, cc, pop }, &call_ops);
        } else {
            self.vcode.push_inst(MKind::CallIndirect { cc, pop }, &call_ops);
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

    /// Emits a tail call that [`can_direct_tail_call`] allows as teardown and jump, with stack
    /// arguments written over the caller's own.
    fn lower_direct_tail_call(
        &mut self,
        callee_vreg: Option<VReg>,
        direct_sym: Option<SymRef>,
        layout: &CallAbiLayout,
        args: &[ValueId],
        arg_tys: &[TypeId],
    ) -> Result<(), CodegenError> {
        let cc = layout.calling_conv;
        let mut fixed_uses = Vec::new();
        if let Some(r) = callee_vreg {
            fixed_uses.push(use_fixed(r, preg_gpr(Gpr::Rax)));
        }
        let mut passes_wide_avx = false;
        // Written only once every argument is read, as reads can be from the same memory.
        let mut stack_stores: Vec<(VReg, TypeId, i32)> = Vec::new();
        for (i, slot) in layout.args.iter().enumerate() {
            if let (ParamKind::ByVal { size, .. }, Some(&ArgLoc::Stack(disp))) =
                (slot.kind, slot.locs.first())
            {
                let src_ptr = self.val_reg(args[i])?;
                let mut off = 0;
                while off < size as i32 {
                    let (chunk, ty) = copy_chunk(size as i32 - off);
                    stack_stores.push((load_chunk(self, src_ptr, off, ty)?, ty, disp + off));
                    off += chunk;
                }
                continue;
            }
            if slot.locs.iter().all(|l| matches!(l, ArgLoc::Stack(_)))
                && stays_in_place(self, args[i], slot)
            {
                continue;
            }
            let parts = arg_parts(self, args[i], arg_tys[i], slot.ext)?;
            for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
                let p = match loc {
                    ArgLoc::Reg(p) | ArgLoc::Indirect(p) => p,
                    ArgLoc::Stack(disp) | ArgLoc::IndirectStack(disp) => {
                        stack_stores.push((vr, pty, disp));
                        continue;
                    }
                };
                if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                    passes_wide_avx = true;
                }
                fixed_uses.push(use_fixed(vr, arg_vreg_home(cc, p)));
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
        for (vr, ty, disp) in stack_stores {
            self.emit_store_typed(vr, ty, VAddr::InArg { disp }, &[])?;
        }
        if !fixed_uses.is_empty() {
            self.vcode.push_inst(MKind::FixedUses, &fixed_uses);
        }

        let homes = fixed_uses.iter().filter_map(|op| match *op {
            Operand::Use(_, Constraint::Fixed(p)) => Some(p),
            _ => None,
        });
        let count = late_arg_count(cc, homes);
        let callee = callee_vreg.map(|_| Gpr::Rax);
        if count > 0 {
            self.vcode.push_inst(MKind::PlaceLateArgs { count, callee }, &[]);
        }
        let kind = match direct_sym {
            Some(sym) => MKind::TailCallDirect { sym, cc, passes_wide_avx },
            None => MKind::TailCallIndirect {
                cc,
                target_reg: if count > 1 { Gpr::R10 } else { Gpr::Rax },
                passes_wide_avx,
            },
        };
        self.vcode.push_inst(kind, &[]);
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

    /// What an `invoke` of a function in `cc` clobbers, in a function with a landing pad.
    fn invoke_clobbers(triple: &str, cc: CallingConv) -> PRegSet {
        let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
        let callee = mb.declare_extern("may_throw", Signature::new(vec![TypeId::I64], vec![], cc));
        let personality = Signature::new(vec![], vec![TypeId::I32], CallingConv::C);
        let personality = mb.declare_extern("personality", personality);
        let caller = mb.declare_function("caller", vec![TypeId::I64], vec![], CallingConv::C);
        {
            let mut fb = mb.build_function(caller);
            let [entry, normal, unwind] = [(); 3].map(|()| fb.create_block());
            fb.switch_to_block(entry);
            let x = fb.param(0);
            fb.invoke(callee, &[x], TypeId::VOID, normal, unwind, None, None);
            fb.switch_to_block(normal);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, pad) = fb.landingpad(ty, personality, true, vec![]);
            fb.resume(pad);
            fb.finish();
        }
        let vcode = compile_and_lower(&mb.finish(), true).vcode;
        let is_invoke = |i: &crate::vcode::MInst| matches!(i.kind, MKind::InvokeDirect { .. });
        let invoke = vcode.insts.iter().position(is_invoke).unwrap() as u32;
        let ops = vcode.inst_ops(wz_regalloc::Inst(invoke));
        ops.iter()
            .find_map(|op| if let Operand::CallClobberSet(set) = op { Some(*set) } else { None })
            .unwrap()
    }

    #[test]
    fn linux_landing_pads_keep_only_what_the_unwinder_restores() {
        for (triple, survive) in [("x86_64-unknown-linux-gnu", false), ("x86_64-apple-darwin", true)] {
            for cc in [CallingConv::PreserveMost, CallingConv::PreserveAll] {
                let clobbers = invoke_clobbers(triple, cc);
                for g in [Gpr::Rcx, Gpr::Rsi, Gpr::R8, Gpr::R10] {
                    assert_eq!(clobbers.contains(preg_gpr(g)), !survive, "{triple} {cc} {g}");
                }
                assert!(!clobbers.contains(preg_gpr(Gpr::Rbx)), "{triple} {cc}");
            }
        }
    }
}
