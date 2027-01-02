//! Atomic, control-flow, EH, and Wave 3A magic division/remainder scalar lowering helpers.

use super::*;
use crate::abi::{ArgLoc, plan_call_abi};
use rustc_hash::FxHashMap;
use wz_ir::{InstId, Signature};
use wz_target::Os;

/// Returns `true` when 128-bit atomics must lower to GCC/LLVM `__atomic_*_16` libcalls
/// (baseline Linux x86-64 without `+cx16`).
#[inline]
fn use_atomic128_libcall(ctx: &LowerCtx<'_>) -> bool {
    ctx.mi.module.target.os == Os::Linux && !ctx.features.cx16
}

/// Maps `wz_ir::AtomicOrder` to GCC/C11 `__ATOMIC_*` memory-order integers for libatomic.
#[inline]
const fn gcc_atomic_order(order: AtomicOrder) -> u64 {
    match order {
        AtomicOrder::Relaxed => 0,
        AtomicOrder::Acquire => 2,
        AtomicOrder::Release => 3,
        AtomicOrder::AcqRel => 4,
        AtomicOrder::SeqCst => 5,
    }
}

/// Emits a SysV64 libatomic `__atomic_*_16` call taking flattened GPR arguments (supporting
/// 128-bit `(lo, hi)` pairs) and returning 0, 1, or 2 GPRs.
fn emit_atomic128_libcall(
    ctx: &mut LowerCtx<'_>,
    helper_name: &'static str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
    arg_vregs: &[VReg],
    ret_vregs: &[VReg],
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let cc = ctx.mi.module.target.default_c_call_conv();
    let sig = Signature::new(params.clone(), returns, cc);
    let layout = plan_call_abi(&ctx.mi.module.target, &sig, &params, None, ctx.features)?;
    ctx.has_calls = true;
    ctx.max_out_stack = ctx.max_out_stack.max(layout.outgoing_arg_bytes);

    let mut call_ops = Vec::new();
    let mut arg_idx = 0usize;
    for slot in &layout.args {
        for &loc in &slot.locs {
            let ArgLoc::Reg(p) = loc else {
                return Err(CodegenError::unsupported(
                    "stack argument in 128-bit atomic libcall",
                ));
            };
            let src = arg_vregs[arg_idx];
            arg_idx += 1;
            // Copy into a distinct VReg so aliased SSA operands (e.g. `vlo == vhi`)
            // never attach conflicting Fixed constraints to the same VReg.
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(tmp)]);
            call_ops.push(use_fixed(tmp, p));
        }
    }
    if !ret_vregs.is_empty()
        && let RetLoc::Regs(regs) = &layout.ret
    {
        for (&dst, &p) in ret_vregs.iter().zip(regs.iter()) {
            call_ops.push(def_fixed(dst, p));
        }
    }
    call_ops.push(Operand::CallClobberSet(layout.clobbers));
    let sym = ctx.mi.helper_sym(helper_name);
    ctx.vcode
        .push_inst(MKind::CallDirect { sym, cc }, &call_ops);
    Ok(())
}

/// Ensures `CMPXCHG16B` is available for inline 128-bit atomics.
///
/// Windows x64 and Intel macOS architecturally require `cmpxchg16b` on all supported CPUs
/// (matching LLVM/rustc on `x86_64-pc-windows-msvc` and `x86_64-apple-darwin`), while Linux
/// baseline (`x86-64-v1`) without `+cx16` lowers to `__atomic_*_16` libcalls.
fn require_cx16(ctx: &LowerCtx<'_>) -> Result<(), CodegenError> {
    if ctx.features.cx16 || matches!(ctx.mi.module.target.os, Os::Windows | Os::MacOs) {
        Ok(())
    } else {
        Err(CodegenError::unsupported(
            "128-bit atomic requires x86-64 +cmpxchg16b (cx16)",
        ))
    }
}

pub(super) fn lower_atomic_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ptr = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        if use_atomic128_libcall(ctx) {
            let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
            let base = ctx.val_reg(ptr)?;
            let model = ctx.materialize_const(GprSize::B32, gcc_atomic_order(order));
            let (dlo, dhi) = ctx.val_pair(inst.result)?;
            return emit_atomic128_libcall(
                ctx,
                "__atomic_load_16",
                vec![TypeId::PTR, TypeId::I32],
                vec![TypeId::I128],
                &[base, model],
                &[dlo, dhi],
            );
        }
        require_cx16(ctx)?;
        ctx.flush_carry_before_clobber();
        let base = ctx.val_reg(ptr)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        // Atomic 128-bit load via `lock cmpxchg16b [mem]` with `rdx:rax = rcx:rbx = 0`:
        // returns `[mem]` atomically in `rdx:rax` (writing 0 only if already 0).
        let z0 = ctx.materialize_const(GprSize::B64, 0);
        let z1 = ctx.materialize_const(GprSize::B64, 0);
        let z2 = ctx.materialize_const(GprSize::B64, 0);
        let z3 = ctx.materialize_const(GprSize::B64, 0);
        let addr = VAddr::BaseDisp {
            base_op: 0,
            disp: 0,
            seg: None,
        };
        ctx.vcode.push_inst(
            MKind::LockCmpXchg16B { addr },
            &[
                use_any(base),
                use_fixed(z0, preg_gpr(Gpr::Rax)),
                use_fixed(z1, preg_gpr(Gpr::Rdx)),
                use_fixed(z2, preg_gpr(Gpr::Rbx)),
                use_fixed(z3, preg_gpr(Gpr::Rcx)),
                def_fixed(dlo, preg_gpr(Gpr::Rax)),
                def_fixed(dhi, preg_gpr(Gpr::Rdx)),
            ],
        );
        return Ok(());
    }
    let size = int_gpr_size(ty)?;
    let (addr, mut ops) = ctx.lower_addr(ptr)?;
    let dst = ctx.val_reg(inst.result)?;
    ops.push(def_any(dst));
    ctx.vcode.push_inst(
        MKind::Load {
            size,
            signed: false,
            addr,
        },
        &ops,
    );
    Ok(())
}

pub(super) fn lower_atomic_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(val_v);
    if ty == TypeId::I128 {
        if use_atomic128_libcall(ctx) {
            let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
            let base = ctx.val_reg(ptr)?;
            let (vlo, vhi) = ctx.val_pair(val_v)?;
            let model = ctx.materialize_const(GprSize::B32, gcc_atomic_order(order));
            return emit_atomic128_libcall(
                ctx,
                "__atomic_store_16",
                vec![TypeId::PTR, TypeId::I128, TypeId::I32],
                Vec::new(),
                &[base, vlo, vhi, model],
                &[],
            );
        }
        require_cx16(ctx)?;
        ctx.flush_carry_before_clobber();
        let base = ctx.val_reg(ptr)?;
        let (vlo, vhi) = ctx.val_pair(val_v)?;
        let b_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        let c_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(vlo), def_any(b_v)]);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(vhi), def_any(c_v)]);
        let tmp_ax = ctx.vcode.new_vreg(RegClass::Gpr64);
        let tmp_dx = ctx.vcode.new_vreg(RegClass::Gpr64);
        let addr = VAddr::BaseDisp {
            base_op: 0,
            disp: 0,
            seg: None,
        };
        ctx.vcode.push_inst(
            MKind::LockStore16B { addr },
            &[
                use_any(base),
                use_fixed(b_v, preg_gpr(Gpr::Rbx)),
                use_fixed(c_v, preg_gpr(Gpr::Rcx)),
                Operand::EarlyClobber(tmp_ax, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                Operand::EarlyClobber(tmp_dx, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
            ],
        );
        return Ok(());
    }
    let order = AtomicOrder::from_u8(inst.aux as u8)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid AtomicOrder".to_owned()))?;
    let size = int_gpr_size(ty)?;
    let (addr, mut mops) = ctx.lower_addr(ptr)?;
    let val = ctx.val_reg(val_v)?;
    mops.push(use_any(val));
    ctx.vcode.push_inst(MKind::Store { size, addr }, &mops);
    if order == AtomicOrder::SeqCst {
        ctx.vcode
            .push_inst(MKind::Fence { order: AtomicOrder::SeqCst }, &[]);
    }
    Ok(())
}

pub(super) fn lower_atomic_rmw(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.result_ty(inst);
    if ty.is_float() {
        return Err(CodegenError::unsupported(&format!("atomic_rmw on {ty}")));
    }
    let rmw_op = AtomicRmwOp::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid AtomicRmwOp".to_owned()))?;
    if rmw_op == AtomicRmwOp::FAdd {
        return Err(CodegenError::unsupported("atomic_rmw fadd"));
    }
    if ty == TypeId::I128 {
        if use_atomic128_libcall(ctx) {
            let order = inst.flags.atomic_order().unwrap_or(AtomicOrder::SeqCst);
            let base = ctx.val_reg(ptr)?;
            let (vlo, vhi) = ctx.val_pair(val_v)?;
            let (old_lo, old_hi) = ctx.val_pair(inst.result)?;
            let direct_helper = match rmw_op {
                AtomicRmwOp::Xchg => Some("__atomic_exchange_16"),
                AtomicRmwOp::Add => Some("__atomic_fetch_add_16"),
                AtomicRmwOp::Sub => Some("__atomic_fetch_sub_16"),
                AtomicRmwOp::And => Some("__atomic_fetch_and_16"),
                AtomicRmwOp::Or => Some("__atomic_fetch_or_16"),
                AtomicRmwOp::Xor => Some("__atomic_fetch_xor_16"),
                AtomicRmwOp::Nand => Some("__atomic_fetch_nand_16"),
                AtomicRmwOp::Min | AtomicRmwOp::Max | AtomicRmwOp::UMin | AtomicRmwOp::UMax => None,
                AtomicRmwOp::FAdd => unreachable!(),
            };
            if let Some(helper) = direct_helper {
                let model = ctx.materialize_const(GprSize::B32, gcc_atomic_order(order));
                return emit_atomic128_libcall(
                    ctx,
                    helper,
                    vec![TypeId::PTR, TypeId::I128, TypeId::I32],
                    vec![TypeId::I128],
                    &[base, vlo, vhi, model],
                    &[old_lo, old_hi],
                );
            }
            // Min/Max/UMin/UMax via `__atomic_load_16` + `__atomic_compare_exchange_16` CAS loop.
            let cc = ctx.mi.module.target.default_c_call_conv();
            let clobbers = crate::regs::call_clobbers_for_target(
                &ctx.mi.module.target,
                cc,
                ctx.features,
            );
            ctx.has_calls = true;
            ctx.max_out_stack = ctx.max_out_stack.max(48);
            let b_v = ctx.vcode.new_vreg(RegClass::Gpr64);
            let lo_v = ctx.vcode.new_vreg(RegClass::Gpr64);
            let hi_v = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(base), def_any(b_v)]);
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(vlo), def_any(lo_v)]);
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(vhi), def_any(hi_v)]);
            let load_sym = ctx.mi.helper_sym("__atomic_load_16");
            let cas_sym = ctx.mi.helper_sym("__atomic_compare_exchange_16");
            ctx.vcode.push_inst(
                MKind::Atomic128MinMaxLibcall {
                    op: rmw_op,
                    order,
                    load_sym,
                    cas_sym,
                },
                &[
                    use_fixed(b_v, preg_gpr(Gpr::Rdi)),
                    use_fixed(lo_v, preg_gpr(Gpr::Rsi)),
                    use_fixed(hi_v, preg_gpr(Gpr::Rdx)),
                    def_fixed(old_lo, preg_gpr(Gpr::Rax)),
                    def_fixed(old_hi, preg_gpr(Gpr::Rdx)),
                    Operand::CallClobberSet(clobbers),
                ],
            );
            return Ok(());
        }
        require_cx16(ctx)?;
        let base = ctx.val_reg(ptr)?;
        let (vlo, vhi) = ctx.val_pair(val_v)?;
        let (old_lo, old_hi) = ctx.val_pair(inst.result)?;
        let tmp_bx = ctx.vcode.new_vreg(RegClass::Gpr64);
        let tmp_cx = ctx.vcode.new_vreg(RegClass::Gpr64);
        let addr = VAddr::BaseDisp {
            base_op: 0,
            disp: 0,
            seg: None,
        };
        // `lock cmpxchg16b [mem]` uses `rdx:rax` for expected/old and `rcx:rbx` for desired.
        // Marking all four as `EarlyClobber` fixed defs guarantees `base`, `vlo`, and `vhi` are
        // allocated outside `{rax, rdx, rbx, rcx}` while permitting `vlo == vhi` or
        // `base == vlo` aliasing (inputs are read-only across CAS retries).
        ctx.vcode.push_inst(
            MKind::LockRmw128 { op: rmw_op, addr },
            &[
                use_any(base),
                use_any(vlo),
                use_any(vhi),
                Operand::EarlyClobber(old_lo, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                Operand::EarlyClobber(old_hi, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
                Operand::EarlyClobber(tmp_bx, Constraint::Fixed(preg_gpr(Gpr::Rbx))),
                Operand::EarlyClobber(tmp_cx, Constraint::Fixed(preg_gpr(Gpr::Rcx))),
            ],
        );
        return Ok(());
    }
    let order = inst
        .flags
        .atomic_order()
        .unwrap_or(AtomicOrder::SeqCst);
    let size = int_gpr_size(ty)?;
    let (addr, mut addr_ops) = ctx.lower_addr(ptr)?;
    let result_dead = ctx.total_uses.get(inst.result.index()).copied().unwrap_or(1) == 0;
    if result_dead
        && let Some(alu_op) = match rmw_op {
            AtomicRmwOp::Add => Some(AluOp::Add),
            AtomicRmwOp::Sub => Some(AluOp::Sub),
            AtomicRmwOp::And => Some(AluOp::And),
            AtomicRmwOp::Or => Some(AluOp::Or),
            AtomicRmwOp::Xor => Some(AluOp::Xor),
            _ => None,
        }
    {
        if let Some(imm) = ctx.const_imm32(val_v, ty) {
            ctx.vcode.push_inst(
                MKind::AluMem {
                    op: alu_op,
                    size,
                    addr,
                    imm: Some(imm),
                    lock: true,
                },
                &addr_ops,
            );
        } else {
            let val = ctx.val_reg(val_v)?;
            addr_ops.push(use_any(val));
            ctx.vcode.push_inst(
                MKind::AluMem {
                    op: alu_op,
                    size,
                    addr,
                    imm: None,
                    lock: true,
                },
                &addr_ops,
            );
        }
        return Ok(());
    }

    let val = ctx.val_reg(val_v)?;
    let dst = ctx.val_reg(inst.result)?;

    match rmw_op {
        AtomicRmwOp::Xchg | AtomicRmwOp::Add => {
            let val_idx = addr_ops.len();
            addr_ops.push(use_any(val));
            addr_ops.push(def_tied(dst, val_idx));
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: rmw_op,
                    size,
                    order,
                    addr,
                },
                &addr_ops,
            );
        }
        AtomicRmwOp::Sub => {
            let neg_val = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Neg,
                    size,
                },
                &[use_any(val), def_tied(neg_val, 0)],
            );
            let val_idx = addr_ops.len();
            addr_ops.push(use_any(neg_val));
            addr_ops.push(def_tied(dst, val_idx));
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: AtomicRmwOp::Add,
                    size,
                    order,
                    addr,
                },
                &addr_ops,
            );
        }
        _ => {
            // `lock cmpxchg` CAS loop clobbers `rax` and returns old value in `rax`.
            addr_ops.push(use_any(val));
            addr_ops.push(Operand::EarlyClobber(dst, Constraint::Fixed(preg_gpr(Gpr::Rax))));
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: rmw_op,
                    size,
                    order,
                    addr,
                },
                &addr_ops,
            );
        }
    }
    Ok(())
}

pub(super) fn lower_atomic_cmpxchg(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    ctx.live_select_flags = None; ctx.live_overflow_flags = None;
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let expected_v = ValueId::new(ops[1]);
    let desired_v = ValueId::new(ops[2]);
    let ty = ctx.val_ty(expected_v);
    if ty == TypeId::I128 {
        if use_atomic128_libcall(ctx) {
            let success = AtomicOrder::from_u8((inst.aux & 0xFF) as u8).unwrap_or(AtomicOrder::SeqCst);
            let failure = AtomicOrder::from_u8((inst.aux >> 8) as u8).unwrap_or(AtomicOrder::Acquire);
            let base = ctx.val_reg(ptr)?;
            let (exp_lo, exp_hi) = ctx.val_pair(expected_v)?;
            let (des_lo, des_hi) = ctx.val_pair(desired_v)?;
            let (old_lo, old_hi, ok_dst) = ctx.val_triple(inst.result)?;
            ctx.max_out_stack = ctx.max_out_stack.max(16);
            ctx.emit_store_typed(exp_lo, TypeId::I64, VAddr::OutArg { disp: 0 }, &[])?;
            ctx.emit_store_typed(exp_hi, TypeId::I64, VAddr::OutArg { disp: 8 }, &[])?;
            let exp_ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::LeaMem {
                    addr: VAddr::OutArg { disp: 0 },
                },
                &[def_any(exp_ptr)],
            );
            let succ_v = ctx.materialize_const(GprSize::B32, gcc_atomic_order(success));
            let fail_v = ctx.materialize_const(GprSize::B32, gcc_atomic_order(failure));
            let raw_ok = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_atomic128_libcall(
                ctx,
                "__atomic_compare_exchange_16",
                vec![
                    TypeId::PTR,
                    TypeId::PTR,
                    TypeId::I128,
                    TypeId::I32,
                    TypeId::I32,
                ],
                vec![TypeId::I8],
                &[base, exp_ptr, des_lo, des_hi, succ_v, fail_v],
                &[raw_ok],
            )?;
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B8,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(raw_ok), def_any(ok_dst)],
            );
            ctx.emit_load_typed(old_lo, TypeId::I64, VAddr::OutArg { disp: 0 }, &[])?;
            ctx.emit_load_typed(old_hi, TypeId::I64, VAddr::OutArg { disp: 8 }, &[])?;
            return Ok(());
        }
        require_cx16(ctx)?;
        let (addr, mut mops) = ctx.lower_addr(ptr)?;
        let (exp_lo, exp_hi) = ctx.val_pair(expected_v)?;
        let (des_lo, des_hi) = ctx.val_pair(desired_v)?;
        let (old_lo, old_hi, ok_dst) = ctx.val_triple(inst.result)?;
        // Copy inputs into distinct VRegs so aliasing SSA operands (e.g. `expected == desired`)
        // never attach conflicting Fixed constraints to the same VReg.
        let a_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        let d_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        let b_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        let c_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(exp_lo), def_any(a_v)]);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(exp_hi), def_any(d_v)]);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(des_lo), def_any(b_v)]);
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(des_hi), def_any(c_v)]);
        mops.extend_from_slice(&[
            use_fixed(a_v, preg_gpr(Gpr::Rax)),
            use_fixed(d_v, preg_gpr(Gpr::Rdx)),
            use_fixed(b_v, preg_gpr(Gpr::Rbx)),
            use_fixed(c_v, preg_gpr(Gpr::Rcx)),
            def_fixed(old_lo, preg_gpr(Gpr::Rax)),
            def_fixed(old_hi, preg_gpr(Gpr::Rdx)),
        ]);
        ctx.vcode.push_inst(MKind::LockCmpXchg16B { addr }, &mops);
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::E }, &[def_any(ok_dst)]);
        ctx.live_overflow_flags = Some((inst.result, Cc::E));
        return Ok(());
    }
    let success = AtomicOrder::from_u8((inst.aux & 0xFF) as u8).unwrap_or(AtomicOrder::SeqCst);
    let failure = AtomicOrder::from_u8((inst.aux >> 8) as u8).unwrap_or(AtomicOrder::Acquire);
    let weak = inst.flags.contains(InstFlags::WEAK);
    let size = int_gpr_size(ty)?;

    let (addr, mut mops) = ctx.lower_addr(ptr)?;
    let expected = ctx.val_reg(expected_v)?;
    let desired = ctx.val_reg(desired_v)?;
    let (old_dst, ok_dst) = ctx.val_pair(inst.result)?;
    mops.extend_from_slice(&[
        use_fixed(expected, preg_gpr(Gpr::Rax)),
        use_any(desired),
        def_fixed(old_dst, preg_gpr(Gpr::Rax)),
    ]);

    ctx.vcode.push_inst(
        MKind::LockCmpXchg {
            size,
            success,
            failure,
            weak,
            addr,
        },
        &mops,
    );
    ctx.vcode
        .push_inst(MKind::SetCc { cc: Cc::E }, &[def_any(ok_dst)]);
    ctx.live_overflow_flags = Some((inst.result, Cc::E));
    Ok(())
}

pub(super) fn lower_fence(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if inst.flags.contains(InstFlags::SINGLE_THREAD) {
        return Ok(());
    }
    let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
    ctx.vcode.push_inst(MKind::Fence { order }, &[]);
    Ok(())
}

pub(super) fn lower_prefetch(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ptr = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    ctx.vcode.push_inst(
        MKind::Prefetch {
            rw_loc: (inst.aux & 7) as u8,
        },
        &[use_any(ptr)],
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Terminators
// ---------------------------------------------------------------------------

pub(super) fn lower_jump(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let target_ir = BlockId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let target = ctx.edge_target(target_ir)?;
    ctx.vcode.push_inst(MKind::Jmp { target }, &[]);
    Ok(())
}

pub(super) fn lower_branch(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let cond_v = ValueId::new(ops[0]);
    let then_ir = BlockId::new(ops[1]);
    let else_ir = BlockId::new(ops[2]);
    let taken = ctx.edge_target(then_ir)?;
    let not_taken = ctx.edge_target(else_ir)?;

    if taken == not_taken {
        ctx.flush_carry_before_clobber();
        ctx.vcode.push_inst(MKind::Jmp { target: taken }, &[]);
        return Ok(());
    }

    if let Some((cc1, cc2, is_and)) = ctx.fused_branch_cc_pair.take() {
        ctx.vcode.push_inst(MKind::JccPair { cc1, cc2, is_and, taken, not_taken }, &[]);
        return Ok(());
    }
    if let Some(cc) = ctx.fused_branch_cc.take() {
        ctx.vcode.push_inst(MKind::Jcc { cc, taken, not_taken }, &[]);
        return Ok(());
    }
    if let Some((live_cond, live_cc)) = ctx.live_select_flags && live_cond == cond_v {
        ctx.vcode.push_inst(MKind::Jcc { cc: live_cc, taken, not_taken }, &[]);
        return Ok(());
    }
    if ctx.fused_select_conds.contains(&cond_v) {
        let cc = emit_select_cond_flags(ctx, cond_v)?;
        ctx.vcode.push_inst(MKind::Jcc { cc, taken, not_taken }, &[]);
        return Ok(());
    }

    ctx.flush_carry_before_clobber();
    let cond = ctx.val_reg(cond_v)?;
    ctx.vcode.push_inst(
        MKind::Test {
            size: GprSize::B8,
            imm: Some(1),
        },
        &[use_any(cond)],
    );
    ctx.vcode.push_inst(
        MKind::Jcc {
            cc: Cc::Ne,
            taken,
            not_taken,
        },
        &[],
    );
    Ok(())
}

pub(super) fn lower_return(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let mut fixed_uses = Vec::new();

    match ctx.func_abi.ret.clone() {
        RetLoc::Void => {}
        RetLoc::Indirect { sret_out_reg, .. } => {
            if let Some(sv) = ctx.sret_vreg {
                fixed_uses.push(use_fixed(sv, sret_out_reg));
            }
        }
        RetLoc::Regs(regs) => {
            let mut flat_vregs = Vec::with_capacity(regs.len());
            for (i, &w) in ops.iter().enumerate() {
                let v = ValueId::new(w);
                let ty = ctx.val_ty(v);
                let ext = ctx.func.sig.ret_attr(i).ext;
                match ctx.val_reps[v.index()] {
                    ValRep::None => {}
                    ValRep::Single(_) => {
                        let r = ctx.val_reg(v)?;
                        flat_vregs.push(ctx.apply_abi_ext(r, ty, ext));
                    }
                    ValRep::Pair(_, _) => {
                        let (a, b) = ctx.val_pair(v)?;
                        flat_vregs.push(a);
                        flat_vregs.push(b);
                    }
                    ValRep::Triple(_, _, _) => {
                        let (a, b, c) = ctx.val_triple(v)?;
                        flat_vregs.push(a);
                        flat_vregs.push(b);
                        flat_vregs.push(c);
                    }
                }
            }
            for (v, p) in flat_vregs.into_iter().zip(regs) {
                fixed_uses.push(use_fixed(v, p));
            }
        }
    }

    if !fixed_uses.is_empty() {
        ctx.vcode.push_inst(MKind::FixedUses, &fixed_uses);
    }
    ctx.vcode.push_inst(MKind::Ret, &[]);
    Ok(())
}

pub(super) fn lower_trap(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let code = TrapCode::from_u16(inst.aux).unwrap_or(TrapCode::Abort);
    ctx.vcode.push_inst(MKind::Trap { code }, &[]);
    Ok(())
}

// ---------------------------------------------------------------------------
// Itanium EH (`LandingPad` / `Resume`) for SysV64 ELF64, Intel macOS Mach-O,
// and Windows GNU / `gnullvm` GCC SEH (`__gcc_personality_seh0`)
// ---------------------------------------------------------------------------

pub(super) fn lower_landing_pad(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if !ctx.mi.module.target.uses_eh_frame() && !ctx.mi.module.target.uses_gcc_seh() {
        return Err(CodegenError::unsupported("landingpad"));
    }
    let Some(EhAux::LandingPad {
        personality,
        is_cleanup,
        clauses,
    }) = ctx.func.aux_eh.get(inst.aux as usize).cloned()
    else {
        return Err(CodegenError::new(
            "wz-x86_64: invalid LandingPad EhAux index".to_owned(),
        ));
    };

    let pers_sym = ctx.mi.func_sym(personality)?;
    if let Some(prev) = ctx.vcode.itanium_personality
        && prev != pers_sym
    {
        return Err(CodegenError::new(
            "wz-x86_64: conflicting personality symbols in function".to_owned(),
        ));
    }
    ctx.vcode.itanium_personality = Some(pers_sym);

    let mut resolved_clauses = Vec::with_capacity(clauses.len());
    for clause in &clauses {
        match clause {
            EhClause::CatchAll => resolved_clauses.push(crate::vcode::ItaniumLpClause::Catch(None)),
            EhClause::Catch(GlobalRef::Data(did)) => {
                let (sym, _) = ctx.mi.data_sym(*did)?;
                resolved_clauses.push(crate::vcode::ItaniumLpClause::Catch(Some(sym)));
            }
            EhClause::Catch(GlobalRef::Func(fid)) => {
                let sym = ctx.mi.func_sym(*fid)?;
                resolved_clauses.push(crate::vcode::ItaniumLpClause::Catch(Some(sym)));
            }
            EhClause::Filter(grefs) => {
                let mut syms = Vec::with_capacity(grefs.len());
                for gref in grefs {
                    match gref {
                        GlobalRef::Data(did) => {
                            let (sym, _) = ctx.mi.data_sym(*did)?;
                            syms.push(sym);
                        }
                        GlobalRef::Func(fid) => {
                            let sym = ctx.mi.func_sym(*fid)?;
                            syms.push(sym);
                        }
                    }
                }
                resolved_clauses.push(crate::vcode::ItaniumLpClause::Filter(syms));
            }
        }
    }

    ctx.vcode.itanium_landing_pads.push((
        ctx.cur_ir_bb,
        ItaniumLpDesc {
            is_cleanup,
            clauses: resolved_clauses,
        },
    ));

    if !ctx.split_lpad_phis.contains_key(&ctx.cur_mblock) {
        let (exn_v, sel_v) = ctx.val_pair(inst.result)?;
        ctx.vcode.push_inst(
            MKind::FixedDefs,
            &[
                Operand::EarlyClobber(exn_v, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                Operand::EarlyClobber(sel_v, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
            ],
        );
    }
    Ok(())
}

pub(super) fn lower_resume(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if !ctx.mi.module.target.uses_eh_frame() && !ctx.mi.module.target.uses_gcc_seh() {
        return Err(CodegenError::unsupported("resume"));
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.is_empty() {
        return Err(CodegenError::new(
            "wz-x86_64: resume missing exception operand".to_owned(),
        ));
    }
    let exn_val = ValueId::new(ops[0]);
    let exn_v = match ctx.val_reps[exn_val.index()] {
        ValRep::Single(v) => v,
        ValRep::Pair(v0, _) => v0,
        _ => {
            return Err(CodegenError::new(
                "wz-x86_64: resume operand must be ptr or (ptr, i32)".to_owned(),
            ));
        }
    };
    ctx.emit_helper_call(
        "_Unwind_Resume",
        vec![TypeId::PTR],
        vec![],
        &[(exn_v, TypeId::PTR)],
        None,
    )?;
    ctx.vcode.push_inst(MKind::Ud2, &[]);
    Ok(())
}

/// Returns `true` if `sel_inst` is a scalar (or scalar-pair) `Select` whose condition
/// can be lowered via `emit_select_cond_flags` + `CmovCc` / `SetCc` without clobbering EFLAGS.
fn is_fusable_select(ctx: &LowerCtx<'_>, sel_inst: Inst) -> Option<ValueId> {
    if sel_inst.op != Opcode::Select {
        return None;
    }
    let sel_ty = ctx.result_ty(sel_inst);
    let pair_ok = sel_ty.pair_elements().is_some_and(|(a, b)| {
        !a.is_vec() && a != TypeId::F128 && !b.is_vec() && b != TypeId::F128
    });
    if !((!sel_ty.is_vec() && sel_ty != TypeId::F128 && sel_ty.pair_elements().is_none())
        || pair_ok)
    {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&sel_inst);
    if ops.len() < 3 {
        return None;
    }
    let cond_v = ValueId::new(ops[0]);
    if ValueId::new(ops[1]) == cond_v || ValueId::new(ops[2]) == cond_v {
        return None;
    }
    Some(cond_v)
}

/// Checks whether `cond_v` is a same-block scalar `ICmp` or single-`Cc` `FCmp`
/// eligible to fuse directly into `Select`'s `CmovCc` without materializing a boolean GPR.
fn is_fusable_select_cmp_def(ctx: &LowerCtx<'_>, cond_v: ValueId) -> bool {
    let Some(def) = ctx.same_block_def(cond_v) else {
        return false;
    };
    let dops = ctx.func.inst_raw_operands(&def);
    if dops.len() < 2 {
        return false;
    }
    let lhs_ty = ctx.val_ty(ValueId::new(dops[0]));
    match def.op {
        Opcode::ICmp => !lhs_ty.is_vec() && lhs_ty != TypeId::I128,
        Opcode::FCmp if matches!(lhs_ty, TypeId::F16 | TypeId::F32 | TypeId::F64) => {
            matches!(
                FCmpPred::from_u16(def.aux),
                Some(
                    FCmpPred::Ogt
                        | FCmpPred::Oge
                        | FCmpPred::Olt
                        | FCmpPred::Ole
                        | FCmpPred::Ult
                        | FCmpPred::Ule
                        | FCmpPred::Ugt
                        | FCmpPred::Uge
                        | FCmpPred::Ord
                        | FCmpPred::Uno
                )
            )
        }
        _ => false,
    }
}

/// Returns `true` if `cond_v` is a same-block `f32`/`f64` `FCmp` with a single-`cmpss`/`cmpsd`
/// predicate that can produce an XMM mask wide enough for `sel_ty` without ever touching EFLAGS.
fn is_fp_mask_compatible_fcmp(ctx: &LowerCtx<'_>, cond_v: ValueId, all_f32_only: bool) -> bool {
    let Some(def) = ctx.same_block_def(cond_v) else {
        return false;
    };
    if def.op != Opcode::FCmp {
        return false;
    }
    let dops = ctx.func.inst_raw_operands(&def);
    if dops.len() < 2 {
        return false;
    }
    let lhs_ty = ctx.val_ty(ValueId::new(dops[0]));
    let width_ok = lhs_ty == TypeId::F64 || (lhs_ty == TypeId::F32 && all_f32_only);
    width_ok
        && FCmpPred::from_u16(def.aux)
            .and_then(super::fp_select::fcmp_pred_to_cmps_imm)
            .is_some()
}

/// Returns `Some(is_f32_only)` when every lane of `sel_ty` is `f32` or `f64` (never `i*`/`f16`).
fn is_pure_f32_f64_select_ty(sel_ty: TypeId) -> Option<bool> {
    match sel_ty {
        TypeId::F32 => Some(true),
        TypeId::F64 => Some(false),
        _ => sel_ty.pair_elements().and_then(|(a, b)| {
            if matches!(a, TypeId::F32 | TypeId::F64) && matches!(b, TypeId::F32 | TypeId::F64) {
                Some(a == TypeId::F32 && b == TypeId::F32)
            } else {
                None
            }
        }),
    }
}

/// Marks same-block scalar `ICmp`/`FCmp` results whose uses are all eligible `Select`s
/// in the current block (including multi-select argmin/argmax chains sharing one comparison
/// across a flag-preserving span, and pure-XMM `f32`/`f64` `FCmp` mask selects) so they fuse
/// directly into `cmp`/`ucomi` + `cmovcc` or `cmpss`/`cmpsd` + `blend` / `min`/`max`.
pub(in super::super) fn mark_fused_select_conds(ctx: &mut LowerCtx<'_>, inst_ids: &[InstId]) {
    // `(uses, first_pos, last_pos, all_pure_fp, all_f32_only, all_gpr_cmov)`
    let mut cond_uses: FxHashMap<ValueId, (u32, usize, usize, bool, bool, bool)> = FxHashMap::default();
    let term_br_cond = inst_ids.last().and_then(|&tid| {
        let t = ctx.func.insts[tid.index()];
        let tops = ctx.func.inst_raw_operands(&t);
        (t.op == Opcode::Branch && tops.len() >= 3 && tops[1] != tops[2]).then(|| ValueId::new(tops[0]))
    });
    for (pos, &iid) in inst_ids.iter().enumerate() {
        let inst = ctx.func.insts[iid.index()];
        if let Some(cond_v) = is_fusable_select(ctx, inst) {
            let sel_ty = ctx.result_ty(inst);
            let fp_kind = is_pure_f32_f64_select_ty(sel_ty);
            let (is_fp, is_f32, is_gpr) = (fp_kind.is_some(), fp_kind == Some(true), scalar_i1::is_gpr_cmov_select_ty(sel_ty));
            cond_uses
                .entry(cond_v)
                .and_modify(|e| { e.0 += 1; e.2 = pos; e.3 &= is_fp; e.4 &= is_f32; e.5 &= is_gpr; })
                .or_insert((1, pos, pos, is_fp, is_f32, is_gpr));
        }
    }
    for (cond_v, (uses, first_pos, last_pos, all_pure_fp, all_f32_only, all_gpr_cmov)) in cond_uses {
        let total = ctx.total_uses.get(cond_v.index()).copied().unwrap_or(0);
        let br_uses = u32::from(term_br_cond == Some(cond_v));
        if uses == 0 || uses + br_uses != total {
            continue;
        }
        // Pure-XMM `f32`/`f64` selects fed by a single-`cmpss`/`cmpsd` `FCmp` (including `Oeq`/`Une`)
        // or a `(x & 1) == 1` / `!= 0` bit test never read EFLAGS and cache the XMM mask across ops.
        if br_uses == 0 && all_pure_fp
            && (is_fp_mask_compatible_fcmp(ctx, cond_v, all_f32_only)
                || fp_select::match_fp_mask_zero_one_bit_icmp(ctx, cond_v).is_some())
        {
            ctx.fused_select_conds.insert(cond_v);
            continue;
        }
        if !is_fusable_select_cmp_def(ctx, cond_v) {
            continue;
        }
        if uses == 1 && br_uses == 0 {
            ctx.fused_select_conds.insert(cond_v);
            continue;
        }
        if br_uses != 0 {
            if all_gpr_cmov
                && scalar_i1::span_preserves_eflags_for_branch(ctx, &inst_ids[first_pos..inst_ids.len() - 1], cond_v, is_fusable_select)
            {
                ctx.fused_select_conds.insert(cond_v);
            }
            continue;
        }
        // For multi-select conditions (e.g. argmin updating both `best_val` and `best_idx`),
        // fuse when all instructions between the first and last `Select` preserve EFLAGS so
        // the comparison is emitted once and reused by every `CmovCc`.
        let clean_span = inst_ids[first_pos..=last_pos].iter().all(|&mid_id| {
            let mid = ctx.func.insts[mid_id.index()];
            match mid.op {
                Opcode::Select => is_fusable_select(ctx, mid) == Some(cond_v),
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal => true,
                Opcode::Load => {
                    !mid.flags.contains(InstFlags::VOLATILE) && !ctx.result_ty(mid).is_vec()
                }
                _ => false,
            }
        });
        if clean_span {
            ctx.fused_select_conds.insert(cond_v);
        }
    }
}

/// Emits (or reuses cached live EFLAGS from) the comparison feeding a `Select` instruction.
pub(super) fn emit_select_cond_flags(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
) -> Result<Cc, CodegenError> {
    if let Some((live_cond, live_cc)) = ctx.live_select_flags
        && live_cond == cond_v
    {
        return Ok(live_cc);
    }
    let cc = if ctx.fused_select_conds.contains(&cond_v) {
        let cond_def = ctx
            .same_block_def(cond_v)
            .expect("fused select condition must be defined in the same block");
        match cond_def.op {
            Opcode::ICmp => emit_scalar_icmp_flags(ctx, cond_def)?,
            Opcode::FCmp => try_emit_scalar_fcmp_single_cc_flags(ctx, cond_def)?.ok_or_else(|| {
                    CodegenError::new("wz-x86_64: fused select FCmp is not single-cc".to_owned())
                })?,
            _ => unreachable!("only ICmp/FCmp can be fused into Select"),
        }
    } else {
        let cond = ctx.val_reg(cond_v)?;
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B8,
                imm: Some(1),
            },
            &[use_any(cond)],
        );
        Cc::Ne
    };
    ctx.live_select_flags = Some((cond_v, cc));
    Ok(cc)
}

/// Returns `true` if `op` is a pure register-only ALU/cast/address instruction that
/// never reads or writes memory, never traps, and never calls.
pub(in super::super) fn is_pure_non_mem_mid_op(ctx: &LowerCtx<'_>, inst: Inst) -> bool {
    match inst.op {
        Opcode::AddrOfGlobal => !super::super::tls::is_tls_addr_of_global(ctx, inst),
        Opcode::AddrOfSlot
        | Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Neg
        | Opcode::Not
        | Opcode::PtrOffset
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::IntToPtr
        | Opcode::PtrToInt => true,
        _ => false,
    }
}

/// Finds a same-block single-use scalar `ICmp`/`FCmp` that feeds `Branch` at `term_idx`
/// with only pure, non-memory, non-trapping instructions between it and the `Branch`
/// (since `isel` sinks the comparison directly to `term_idx` right before `Branch`).
pub(in super::super) fn find_fusible_branch_cmp(
    ctx: &LowerCtx<'_>,
    inst_ids: &[InstId],
    term_idx: usize,
) -> Option<usize> {
    let term = ctx.func.insts[inst_ids.get(term_idx)?.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let t_ops = ctx.func.inst_raw_operands(&term);
    if t_ops.len() < 3 || t_ops[1] == t_ops[2] {
        return None;
    }
    let cond_v = ValueId::new(t_ops[0]);
    if ctx.total_uses.get(cond_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let cond_pos = inst_ids[..term_idx]
        .iter()
        .rposition(|&iid| ctx.func.insts[iid.index()].result == cond_v)?;
    let c_inst = ctx.func.insts[inst_ids[cond_pos].index()];
    let cops = ctx.func.inst_raw_operands(&c_inst);
    let fusible = if c_inst.op == Opcode::Trunc {
        !cops.is_empty() && ctx.result_ty(c_inst) == TypeId::I1
            && matches!(ctx.val_ty(ValueId::new(cops[0])), TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
    } else if cops.len() < 2 {
        false
    } else {
        let lhs_ty = ctx.val_ty(ValueId::new(cops[0]));
        match c_inst.op {
            Opcode::ICmp => !lhs_ty.is_vec() && lhs_ty != TypeId::I128,
            Opcode::FCmp => {
                matches!(lhs_ty, TypeId::F16 | TypeId::F32 | TypeId::F64)
                    && FCmpPred::from_u16(c_inst.aux).is_some_and(|pred| {
                        matches!(
                            pred,
                            FCmpPred::Ogt | FCmpPred::Oge | FCmpPred::Olt | FCmpPred::Ole
                                | FCmpPred::Ult | FCmpPred::Ule | FCmpPred::Ugt | FCmpPred::Uge
                                | FCmpPred::Ord | FCmpPred::Uno
                        ) || (matches!(lhs_ty, TypeId::F32 | TypeId::F64)
                            && matches!(pred, FCmpPred::Oeq | FCmpPred::One | FCmpPred::Ueq | FCmpPred::Une))
                    })
            }
            Opcode::Or | Opcode::And | Opcode::Xor => {
                lhs_ty == TypeId::I1
                    && scalar_i1::is_canonical_i1_byte(ctx, ValueId::new(cops[0]), 3)
                    && scalar_i1::is_canonical_i1_byte(ctx, ValueId::new(cops[1]), 3)
            }
            _ => false,
        }
    };
    if !fusible {
        return None;
    }
    let mut non_const_mids = 0usize;
    for &mid_id in &inst_ids[cond_pos + 1..term_idx] {
        let mid = ctx.func.insts[mid_id.index()];
        if !(is_pure_non_mem_mid_op(ctx, mid) || (mid.op == Opcode::ICmp && !ctx.fused_select_conds.contains(&mid.result))) {
            return None;
        }
        if !matches!(
            mid.op,
            Opcode::AddrOfGlobal
                | Opcode::AddrOfSlot
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
        ) {
            non_const_mids += 1;
            if non_const_mids > 4 {
                return None;
            }
        }
    }
    Some(cond_pos)
}

/// Collects pure `Add`/`Sub(src, imm32)` instructions that can be sunk to the end of the block
/// (right before a `Jump` or a fused-`ICmp` `Branch`) so `src` dies before the increment and
/// `wz-regalloc` coalesces the incremented loop IV directly into `src`'s register.
pub(in super::super) fn collect_deferred_pure_incs(
    ctx: &LowerCtx<'_>,
    inst_ids: &[InstId],
    term_idx: usize,
    fused_branch_cond_pos: Option<usize>,
) -> Vec<usize> {
    let mut deferred = Vec::new();
    if inst_ids.is_empty() {
        return deferred;
    }
    let term_op = ctx.func.insts[inst_ids[term_idx].index()].op;
    let allowed = match term_op {
        Opcode::Jump => fused_branch_cond_pos.is_none(),
        Opcode::Branch => fused_branch_cond_pos
            .is_some_and(|cpos| ctx.func.insts[inst_ids[cpos].index()].op == Opcode::ICmp),
        _ => false,
    };
    if !allowed {
        return deferred;
    }

    let mut last_use_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut cmp_uses: [ValueId; 2] = [ValueId::INVALID; 2];
    if let Some(cpos) = fused_branch_cond_pos {
        let cops = ctx.func.inst_raw_operands(&ctx.func.insts[inst_ids[cpos].index()]);
        if cops.len() >= 2 {
            cmp_uses = [ValueId::new(cops[0]), ValueId::new(cops[1])];
        }
    }
    for (pos, &iid) in inst_ids.iter().enumerate().take(term_idx) {
        if Some(pos) == fused_branch_cond_pos {
            continue;
        }
        let inst = ctx.func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            continue;
        }
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Fence
            | Opcode::LandingPad
            | Opcode::CatchSwitch
            | Opcode::CatchPad
            | Opcode::CleanupPad => {}
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = ctx.func.aux_asm.get(inst.aux as usize) {
                    for op in &asm.operands {
                        match op {
                            wz_ir::AsmOperandKind::In { value, .. } => {
                                last_use_pos.insert(*value, pos);
                            }
                            wz_ir::AsmOperandKind::InOut { in_value, .. }
                            | wz_ir::AsmOperandKind::InLateOut { in_value, .. } => {
                                last_use_pos.insert(*in_value, pos);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                let raw_ops = ctx.func.inst_raw_operands(&inst);
                for &w in raw_ops {
                    last_use_pos.insert(ValueId::new(w), pos);
                }
                // Addressing-mode folding re-reads base/index values inside `PtrOffset`/`Shl`/
                // `Add`/`Sub` chains directly at memory ops, extending their live ranges to `pos`.
                if matches!(
                    inst.op,
                    Opcode::Load
                        | Opcode::Store
                        | Opcode::AtomicLoad
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                ) && let Some(&ptr_w) = raw_ops.first()
                {
                    let bb = ctx.func.inst_links[iid.index()].block;
                    let mut stack = [(ValueId::new(ptr_w), 0u8); 8];
                    let mut sp = 1usize;
                    while sp > 0 {
                        sp -= 1;
                        let (cur_v, depth) = stack[sp];
                        if depth >= 3 {
                            continue;
                        }
                        let Some(def_idx) = ctx.func.values.get(cur_v.index()).map(|m| m.def)
                        else {
                            continue;
                        };
                        if def_idx == u32::MAX || ctx.func.inst_links[def_idx as usize].block != bb
                        {
                            continue;
                        }
                        let d_inst = ctx.func.insts[def_idx as usize];
                        if matches!(
                            d_inst.op,
                            Opcode::PtrOffset | Opcode::Shl | Opcode::Add | Opcode::Sub
                        ) {
                            for &dw in ctx.func.inst_raw_operands(&d_inst) {
                                let dv = ValueId::new(dw);
                                last_use_pos.insert(dv, pos);
                                if sp < stack.len() {
                                    stack[sp] = (dv, depth + 1);
                                    sp += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (pos, &iid) in inst_ids.iter().enumerate().take(term_idx) {
        if Some(pos) == fused_branch_cond_pos {
            continue;
        }
        let inst = ctx.func.insts[iid.index()];
        if matches!(inst.op, Opcode::Add | Opcode::Sub)
            && inst.result.is_valid()
            && ctx.result_ty(inst) == TypeId::I64
            && !last_use_pos.contains_key(&inst.result)
        {
            let ops = ctx.func.inst_raw_operands(&inst);
            if ops.len() >= 2 {
                let lhs = ValueId::new(ops[0]);
                let rhs = ValueId::new(ops[1]);
                let is_imm = ctx.const_imm32(rhs, TypeId::I64).is_some()
                    || (inst.op == Opcode::Add && ctx.const_imm32(lhs, TypeId::I64).is_some());
                let src = if ctx.const_imm32(rhs, TypeId::I64).is_some() {
                    lhs
                } else {
                    rhs
                };
                if is_imm
                    && last_use_pos.get(&src).copied().unwrap_or(0) > pos
                    && cmp_uses[0] != src
                    && cmp_uses[1] != src
                {
                    deferred.push(pos);
                }
            }
        }
    }
    deferred
}

/// Peels a same-block `Add(idx, imm)` / `Sub(idx, imm)` inside a scaled index expression
/// `(idx ± c) * scale` into `(idx, scale, ±c * scale_bytes)` when the scaled byte
/// displacement fits in signed `disp32` (exact modulo `2^64` for `i64` arithmetic).
pub(in super::super) fn peel_scaled_index_disp(
    ctx: &LowerCtx<'_>,
    idx_v: ValueId,
    scale: Scale,
    bb: BlockId,
) -> (ValueId, i32) {
    let Some(def_idx) = ctx.func.values.get(idx_v.index()).map(|m| m.def) else {
        return (idx_v, 0);
    };
    if def_idx == u32::MAX || ctx.func.inst_links[def_idx as usize].block != bb {
        return (idx_v, 0);
    }
    let def = ctx.func.insts[def_idx as usize];
    if ctx.result_ty(def) != TypeId::I64 {
        return (idx_v, 0);
    }
    let ops = ctx.func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return (idx_v, 0);
    }
    let scale_bytes = match scale {
        Scale::S1 => 1i64,
        Scale::S2 => 2,
        Scale::S4 => 4,
        Scale::S8 => 8,
    };
    let (base_i, signed_off) = match def.op {
        Opcode::Add => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some(c) = ctx.const_int_val(b) {
                (a, c as i64)
            } else if let Some(c) = ctx.const_int_val(a) {
                (b, c as i64)
            } else {
                return (idx_v, 0);
            }
        }
        Opcode::Sub => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let Some(c) = ctx.const_int_val(b) else {
                return (idx_v, 0);
            };
            let Some(neg) = (c as i64).checked_neg() else {
                return (idx_v, 0);
            };
            (a, neg)
        }
        _ => return (idx_v, 0),
    };
    if let Some(disp) = signed_off
        .checked_mul(scale_bytes)
        .and_then(|d| i32::try_from(d).ok())
    {
        (base_i, disp)
    } else {
        (idx_v, 0)
    }
}

/// Strength-reduces constant power-of-two (and `+/-1`) `i32`/`i64` div/rem without `div`/`idiv`.
///
/// For signed `d = +/-2^k` (`1 <= k <= bits - 2`), caches the rounding-adjusted dividend
/// `adj = (lhs >= 0) ? lhs : (lhs + 2^k - 1)` per `(lhs, size, k)` within the current block so
/// paired `x / 2^k` and `x % 2^k` share the `lea + test + cmovns` bias adjustment.
#[allow(clippy::too_many_arguments)]
fn try_lower_pow2_div_rem(
    ctx: &mut LowerCtx<'_>,
    size: GprSize,
    bits: u32,
    signed: bool,
    want_rem: bool,
    lhs_v: ValueId,
    raw_d: u64,
    result_v: ValueId,
) -> Result<bool, CodegenError> {
    if !signed {
        let d = if bits == 32 {
            u64::from(raw_d as u32)
        } else {
            raw_d
        };
        if d == 0 || !d.is_power_of_two() {
            return Ok(false);
        }
        let lhs = ctx.val_reg(lhs_v)?;
        let dst = ctx.val_reg(result_v)?;
        if d == 1 {
            if want_rem {
                ctx.vcode
                    .push_inst(MKind::MovImm { size, imm: 0 }, &[def_any(dst)]);
            } else {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lhs), def_any(dst)]);
            }
            return Ok(true);
        }
        let k = d.trailing_zeros();
        if !want_rem {
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Shr,
                    size,
                    imm: k as i32,
                },
                &[use_any(lhs), def_tied(dst, 0)],
            );
        } else {
            let mask = d - 1;
            if size == GprSize::B32 || i32::try_from(mask as i64).is_ok() {
                ctx.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::And,
                        size,
                        imm: mask as i32,
                    },
                    &[use_any(lhs), def_tied(dst, 0)],
                );
            } else {
                let km = ctx.materialize_const(GprSize::B64, mask);
                ctx.vcode.push_inst(
                    MKind::AluRR {
                        op: AluOp::And,
                        size: GprSize::B64,
                    },
                    &[use_any(lhs), use_any(km), def_tied(dst, 0)],
                );
            }
        }
        return Ok(true);
    }

    let (d_signed, ad): (i64, u64) = if bits == 32 {
        let d = raw_d as i32;
        (i64::from(d), u64::from(d.unsigned_abs()))
    } else {
        let d = raw_d as i64;
        (d, d.unsigned_abs())
    };
    if ad == 0 || !ad.is_power_of_two() {
        return Ok(false);
    }
    let k = ad.trailing_zeros();
    if k >= bits - 1 {
        // `d == i32::MIN` or `i64::MIN`: defer rare edge case to `idiv`.
        return Ok(false);
    }

    let lhs = ctx.val_reg(lhs_v)?;
    let dst = ctx.val_reg(result_v)?;
    if d_signed == 1 {
        if want_rem {
            ctx.vcode
                .push_inst(MKind::MovImm { size, imm: 0 }, &[def_any(dst)]);
        } else {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(lhs), def_any(dst)]);
        }
        return Ok(true);
    }
    if d_signed == -1 {
        if want_rem {
            ctx.vcode
                .push_inst(MKind::MovImm { size, imm: 0 }, &[def_any(dst)]);
        } else {
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Neg,
                    size,
                },
                &[use_any(lhs), def_tied(dst, 0)],
            );
        }
        return Ok(true);
    }

    let adj = if let Some(&cached) = ctx.sdiv_pow2_adj_cache.get(&(lhs_v, size, k)) {
        cached
    } else {
        let computed = if k == 1 {
            let sign = emit_alu_ri(ctx, AluOp::Shr, size, lhs, (bits - 1) as i32);
            let sum = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Add,
                    size,
                },
                &[use_any(lhs), use_any(sign), def_tied(sum, 0)],
            );
            sum
        } else if k <= 31 {
            let biased = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::LeaMem {
                    addr: VAddr::BaseDisp {
                        base_op: 0,
                        disp: (ad - 1) as i32,
                        seg: None,
                    },
                },
                &[use_any(lhs), def_any(biased)],
            );
            ctx.vcode.push_inst(
                MKind::Test { size, imm: None },
                &[use_any(lhs), use_any(lhs)],
            );
            let sel = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::CmovCc { cc: Cc::Ns, size },
                &[use_any(biased), use_any(lhs), def_tied(sel, 0)],
            );
            sel
        } else {
            let sign = emit_alu_ri(ctx, AluOp::Sar, size, lhs, (bits - 1) as i32);
            let bias = emit_alu_ri(ctx, AluOp::Shr, size, sign, (bits - k) as i32);
            let sum = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Add,
                    size,
                },
                &[use_any(lhs), use_any(bias), def_tied(sum, 0)],
            );
            sum
        };
        ctx.sdiv_pow2_adj_cache.insert((lhs_v, size, k), computed);
        computed
    };

    if !want_rem {
        let q = emit_alu_ri(ctx, AluOp::Sar, size, adj, k as i32);
        if d_signed < 0 {
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Neg,
                    size,
                },
                &[use_any(q), def_tied(dst, 0)],
            );
        } else {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(q), def_any(dst)]);
        }
    } else {
        let aligned = if k <= 31 {
            let neg_d = (-(ad as i64)) as i32;
            emit_alu_ri(ctx, AluOp::And, size, adj, neg_d)
        } else {
            let q = emit_alu_ri(ctx, AluOp::Sar, size, adj, k as i32);
            emit_alu_ri(ctx, AluOp::Shl, size, q, k as i32)
        };
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Sub,
                size,
            },
            &[use_any(lhs), use_any(aligned), def_tied(dst, 0)],
        );
    }
    Ok(true)
}

/// Strength-reduces constant `i32`/`i64` div/rem (both powers of two and non-powers of two)
/// using shift/mask/cmov or Granlund–Montgomery magic multipliers, avoiding slow `div`/`idiv`.
pub(super) fn try_lower_magic_div_rem(
    ctx: &mut LowerCtx<'_>,
    ty: TypeId,
    signed: bool,
    want_rem: bool,
    lhs_v: ValueId,
    raw_d: u64,
    result_v: ValueId,
) -> Result<bool, CodegenError> {
    let (size, bits) = match ty {
        TypeId::I32 => (GprSize::B32, 32u32),
        TypeId::I64 => (GprSize::B64, 64u32),
        _ => return Ok(false),
    };

    // Fast path for power-of-two (and +/-1) constant divisors (signed and unsigned).
    if try_lower_pow2_div_rem(ctx, size, bits, signed, want_rem, lhs_v, raw_d, result_v)? {
        return Ok(true);
    }

    let emit_mul_d = |ctx: &mut LowerCtx<'_>, q: VReg, d_imm: u64| -> VReg {
        if size == GprSize::B64 && d_imm > 1 {
            let prod = ctx.vcode.new_vreg(RegClass::Gpr64);
            if super::scalar_i1::try_lower_const_mul64(ctx, None, q, u128::from(d_imm), prod) {
                return prod;
            }
        }
        if size == GprSize::B32 {
            emit_alu_ri(ctx, AluOp::Imul, GprSize::B32, q, d_imm as i32)
        } else if let Ok(imm32) = i32::try_from(d_imm as i64) {
            emit_alu_ri(ctx, AluOp::Imul, GprSize::B64, q, imm32)
        } else {
            let prod = ctx.vcode.new_vreg(RegClass::Gpr64);
            let kd = ctx.materialize_const(GprSize::B64, d_imm);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Imul,
                    size: GprSize::B64,
                },
                &[use_any(q), use_any(kd), def_tied(prod, 0)],
            );
            prod
        }
    };

    if !signed {
        let (m_u64, s, add, d_imm) = if bits == 32 {
            let d = raw_d as u32;
            if d < 3 || d.is_power_of_two() {
                return Ok(false);
            }
            let (m, s, add) = x86_magic_u32(d);
            (u64::from(m), s, add, u64::from(d))
        } else {
            let d = raw_d;
            if d < 3 || d.is_power_of_two() {
                return Ok(false);
            }
            let (m, s, add) = x86_magic_u64(d);
            (m, s, add, d)
        };

        let lhs = ctx.val_reg(lhs_v)?;
        let km = ctx.materialize_const(size, m_u64);
        let lo = ctx.vcode.new_vreg(RegClass::Gpr64);
        let t = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::ImulWide {
                signed: false,
                size,
            },
            &[
                use_fixed(lhs, preg_gpr(Gpr::Rax)),
                use_any(km),
                def_fixed(lo, preg_gpr(Gpr::Rax)),
                def_fixed(t, preg_gpr(Gpr::Rdx)),
            ],
        );

        let q = if !add {
            if s == 0 {
                t
            } else {
                emit_alu_ri(ctx, AluOp::Shr, size, t, s as i32)
            }
        } else {
            let diff = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Sub,
                    size,
                },
                &[use_any(lhs), use_any(t), def_tied(diff, 0)],
            );
            let half = emit_alu_ri(ctx, AluOp::Shr, size, diff, 1);
            let sum = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Add,
                    size,
                },
                &[use_any(half), use_any(t), def_tied(sum, 0)],
            );
            if s <= 1 {
                sum
            } else {
                emit_alu_ri(ctx, AluOp::Shr, size, sum, (s - 1) as i32)
            }
        };

        let dst = ctx.val_reg(result_v)?;
        if want_rem {
            let prod = emit_mul_d(ctx, q, d_imm);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Sub,
                    size,
                },
                &[use_any(lhs), use_any(prod), def_tied(dst, 0)],
            );
        } else {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(q), def_any(dst)]);
        }
        return Ok(true);
    }

    // Signed division/remainder.
    let (m_u64, s, adj, d_imm) = if bits == 32 {
        let d = raw_d as i32;
        let ad = d.unsigned_abs();
        if ad < 3 || ad.is_power_of_two() {
            return Ok(false);
        }
        let (m, s, adj) = x86_magic_i32(d);
        (u64::from(m as u32), s, adj, u64::from(d as u32))
    } else {
        let d = raw_d as i64;
        let ad = d.unsigned_abs();
        if ad < 3 || ad.is_power_of_two() {
            return Ok(false);
        }
        let (m, s, adj) = x86_magic_i64(d);
        (m as u64, s, adj, d as u64)
    };

    let lhs = ctx.val_reg(lhs_v)?;
    let km = ctx.materialize_const(size, m_u64);
    let lo = ctx.vcode.new_vreg(RegClass::Gpr64);
    let mut t = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ImulWide { signed: true, size },
        &[
            use_fixed(lhs, preg_gpr(Gpr::Rax)),
            use_any(km),
            def_fixed(lo, preg_gpr(Gpr::Rax)),
            def_fixed(t, preg_gpr(Gpr::Rdx)),
        ],
    );
    if adj > 0 {
        let next = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size,
            },
            &[use_any(t), use_any(lhs), def_tied(next, 0)],
        );
        t = next;
    } else if adj < 0 {
        let next = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Sub,
                size,
            },
            &[use_any(t), use_any(lhs), def_tied(next, 0)],
        );
        t = next;
    }
    // Extract the sign bit before `sar` so `shr` and `sar` execute in parallel (preserving
    // exact sign-bit parity since arithmetic right shift leaves bit `bits - 1` unchanged).
    let sign = emit_alu_ri(ctx, AluOp::Shr, size, t, (bits - 1) as i32);
    if s > 0 {
        t = emit_alu_ri(ctx, AluOp::Sar, size, t, s as i32);
    }
    let q = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::AluRR {
            op: AluOp::Add,
            size,
        },
        &[use_any(t), use_any(sign), def_tied(q, 0)],
    );

    let dst = ctx.val_reg(result_v)?;
    if want_rem {
        let prod = emit_mul_d(ctx, q, d_imm);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Sub,
                size,
            },
            &[use_any(lhs), use_any(prod), def_tied(dst, 0)],
        );
    } else {
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(q), def_any(dst)]);
    }
    Ok(true)
}

fn x86_magic_u32(d: u32) -> (u32, u32, bool) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two31 = 1u32 << 31;
    let nc = u32::MAX - (0u32.wrapping_sub(d) % d);
    let mut p: u32 = 31;
    let mut q1 = two31 / nc;
    let mut r1 = two31 - q1 * nc;
    let mut q2 = (two31 - 1) / d;
    let mut r2 = (two31 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two31 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two31 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 64 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    (q2.wrapping_add(1), p - 32, add)
}

fn x86_magic_u64(d: u64) -> (u64, u32, bool) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two63 = 1u64 << 63;
    let nc = u64::MAX - (0u64.wrapping_sub(d) % d);
    let mut p: u32 = 63;
    let mut q1 = two63 / nc;
    let mut r1 = two63 - q1 * nc;
    let mut q2 = (two63 - 1) / d;
    let mut r2 = (two63 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two63 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two63 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 128 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    (q2.wrapping_add(1), p - 64, add)
}

fn x86_magic_i32(d: i32) -> (i32, u32, i8) {
    let ad = d.unsigned_abs();
    debug_assert!(ad >= 3 && !ad.is_power_of_two());
    let two31 = 1u32 << 31;
    let t = two31 + ((d as u32) >> 31);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) as i32;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let adj = if d > 0 && m < 0 {
        1
    } else if d < 0 && m > 0 {
        -1
    } else {
        0
    };
    (m, p - 32, adj)
}

fn x86_magic_i64(d: i64) -> (i64, u32, i8) {
    let ad = d.unsigned_abs();
    debug_assert!(ad >= 3 && !ad.is_power_of_two());
    let two63 = 1u64 << 63;
    let t = two63 + ((d as u64) >> 63);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 63;
    let mut q1 = two63 / anc;
    let mut r1 = two63 - q1 * anc;
    let mut q2 = two63 / ad;
    let mut r2 = two63 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) as i64;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let adj = if d > 0 && m < 0 {
        1
    } else if d < 0 && m > 0 {
        -1
    } else {
        0
    };
    (m, p - 64, adj)
}

#[cfg(test)]
mod x86_magic_div_tests {
    use super::{x86_magic_i32, x86_magic_i64, x86_magic_u32, x86_magic_u64};

    #[test]
    fn x86_magic_div_rem_exact_all_edge_cases() {
        for &d in &[3u32, 5, 7, 10, 100, 10000, u32::MAX - 1, u32::MAX] {
            let (m, s, add) = x86_magic_u32(d);
            for &n in &[0u32, 1, 6, 7, 9, 10, 99, 100, 0x8000_0000, u32::MAX - 1, u32::MAX] {
                let t = ((u64::from(n) * u64::from(m)) >> 32) as u32;
                let q = if !add {
                    if s == 0 { t } else { t >> s }
                } else {
                    let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
                    if s <= 1 { sum } else { sum >> (s - 1) }
                };
                assert_eq!((q, n.wrapping_sub(q.wrapping_mul(d))), (n / d, n % d));
            }
        }
        for &d in &[3u64, 5, 7, 10, 100, 10000, u64::MAX - 1, u64::MAX] {
            let (m, s, add) = x86_magic_u64(d);
            for &n in &[0u64, 1, 6, 7, 9, 10, 99, 100, 1u64 << 63, u64::MAX - 1, u64::MAX] {
                let t = ((u128::from(n) * u128::from(m)) >> 64) as u64;
                let q = if !add {
                    if s == 0 { t } else { t >> s }
                } else {
                    let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
                    if s <= 1 { sum } else { sum >> (s - 1) }
                };
                assert_eq!((q, n.wrapping_sub(q.wrapping_mul(d))), (n / d, n % d));
            }
        }
        for &d in &[3i32, -3, 5, -5, 7, -7, 10, -10, 100, -100, 10000, -10000, i32::MAX] {
            let (m, s, adj) = x86_magic_i32(d);
            for &n in &[i32::MIN, i32::MIN + 1, -100, -10, -7, -1, 0, 1, 7, 10, 100, i32::MAX] {
                let mut t = ((i64::from(n) * i64::from(m)) >> 32) as i32;
                if adj > 0 { t = t.wrapping_add(n); } else if adj < 0 { t = t.wrapping_sub(n); }
                if s > 0 { t >>= s; }
                let q = t.wrapping_add(((t as u32) >> 31) as i32);
                assert_eq!((q, n.wrapping_sub(q.wrapping_mul(d))), (n / d, n % d));
            }
        }
        for &d in &[3i64, -3, 5, -5, 7, -7, 10, -10, 100, -100, 10000, -10000, i64::MAX] {
            let (m, s, adj) = x86_magic_i64(d);
            for &n in &[i64::MIN, i64::MIN + 1, -100, -10, -7, -1, 0, 1, 7, 10, 100, i64::MAX] {
                let mut t = ((i128::from(n) * i128::from(m)) >> 64) as i64;
                if adj > 0 { t = t.wrapping_add(n); } else if adj < 0 { t = t.wrapping_sub(n); }
                if s > 0 { t >>= s; }
                let q = t.wrapping_add(((t as u64) >> 63) as i64);
                assert_eq!((q, n.wrapping_sub(q.wrapping_mul(d))), (n / d, n % d));
            }
        }
    }
}
