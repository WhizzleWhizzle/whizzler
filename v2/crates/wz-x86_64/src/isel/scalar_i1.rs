//! Exact 1-bit (`TypeId::I1`) integer lowering helpers for x86-64.
//!
//! `wz-ir` defines `TypeId::I1` as a true 1-bit integer (unsigned values `0`/`1`,
//! signed two's-complement values `0`/`-1`), whereas x86-64's narrowest GPR operand
//! is 8-bit (`GprSize::B8`). Keeping all `TypeId::I1` producers canonical (`0` or `1`
//! in bits `0..7`) prevents `not al` (`0x00 -> 0xFF`, `0x01 -> 0xFE`), `neg al`,
//! `add`/`sub`, and signed `cmp` from corrupting boolean comparisons or stores.

use wz_ir::{FCmpPred, ICmpPred, Inst, InstFlags, Opcode, TypeId, ValueFlags, ValueId};
use wz_regalloc::{RegClass, VReg};

use crate::CodegenError;
use crate::enc::regs::{Cc, Gpr, GprSize};
use crate::regs::preg_gpr;
use crate::vcode::{
    AluOp, Bmi2Op, MKind, UnaryOp, VAddr, def_any, def_fixed, def_tied, use_any, use_fixed,
};

use super::super::LowerCtx;
use super::int_gpr_size;

/// Reuses the free `rdx` remainder from a same-block hardware `MKind::DivRem` when lowering
/// `Sub(x, Mul(UDiv/SDiv(x, d), d))` (as rewritten by `gvn_overflow` for div+rem sharing),
/// letting backend DCE delete the dead `imul`.
pub(super) fn try_lower_sub_div_rem(
    ctx: &mut LowerCtx<'_>,
    ty: TypeId,
    lhs_v: ValueId,
    rhs_v: ValueId,
    dst: VReg,
) -> Result<bool, CodegenError> {
    if ctx.div_rem_cache.is_empty() {
        return Ok(false);
    }
    let Some(mul_inst) = ctx.same_block_def(rhs_v) else {
        return Ok(false);
    };
    if mul_inst.op != Opcode::Mul {
        return Ok(false);
    }
    let mops = ctx.func.inst_raw_operands(&mul_inst);
    if mops.len() < 2 {
        return Ok(false);
    }
    let (a, b) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
    let rem_vreg = ctx
        .div_rem_cache
        .get(&a)
        .filter(|&&(qty, qlhs, qrhs, _)| qty == ty && qlhs == lhs_v && qrhs == b)
        .or_else(|| {
            ctx.div_rem_cache
                .get(&b)
                .filter(|&&(qty, qlhs, qrhs, _)| qty == ty && qlhs == lhs_v && qrhs == a)
        })
        .map(|&(_, _, _, r)| r);
    let Some(rem) = rem_vreg else {
        return Ok(false);
    };
    ctx.vcode
        .push_inst(MKind::Copy, &[use_any(rem), def_any(dst)]);
    Ok(true)
}

fn ensure_scalar_accessed_slots<'a>(ctx: &'a mut LowerCtx<'_>) -> &'a [bool] {
    if ctx.scalar_accessed_slots.is_none() {
        let mut accessed = vec![false; ctx.func.slots.len()];
        if !accessed.is_empty() {
            for blk in &ctx.cfg.blocks {
                let Some(ir_bb) = blk.ir else { continue };
                for iid in ctx.func.block_insts(ir_bb) {
                    let inst = ctx.func.insts[iid.index()];
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        continue;
                    }
                    let (ptr_v, ty) = match inst.op {
                        Opcode::Load => {
                            let ops = ctx.func.inst_raw_operands(&inst);
                            if ops.is_empty() || !inst.result.is_valid() {
                                continue;
                            }
                            (ValueId::new(ops[0]), ctx.result_ty(inst))
                        }
                        Opcode::Store => {
                            let ops = ctx.func.inst_raw_operands(&inst);
                            if ops.len() < 2 {
                                continue;
                            }
                            (ValueId::new(ops[0]), ctx.val_ty(ValueId::new(ops[1])))
                        }
                        _ => continue,
                    };
                    if !matches!(ty.byte_size(8), Some(1 | 2 | 4 | 8)) || ty.is_vec() {
                        continue;
                    }
                    if let Some((slot, _)) = super::scalar_peep::resolve_slot_offset(ctx, ptr_v)
                        && (slot as usize) < accessed.len()
                    {
                        accessed[slot as usize] = true;
                    }
                }
            }
        }
        ctx.scalar_accessed_slots = Some(accessed);
    }
    ctx.scalar_accessed_slots.as_deref().unwrap()
}

/// Lowers 16/24/32-byte non-volatile `Opcode::Memcpy` via 64-bit GPR load/store pairs
/// whenever either endpoint points into a local `StackSlot` that has `<= 8`-byte scalar
/// accesses in the function, avoiding 15-cycle Intel/AMD store-to-load forwarding (STLF)
/// stalls from mismatched 16-byte `movdqu` vs 8-byte scalar `mov` traffic.
pub(super) fn try_lower_gpr_inline_copy(
    ctx: &mut LowerCtx<'_>,
    dst_v: ValueId,
    src_v: ValueId,
    len: u128,
) -> Result<bool, CodegenError> {
    if !matches!(len, 16 | 24 | 32) || ctx.func.slots.is_empty() {
        return Ok(false);
    }
    let dst_slot = super::scalar_peep::resolve_slot_offset(ctx, dst_v);
    let src_slot = super::scalar_peep::resolve_slot_offset(ctx, src_v);
    if dst_slot.is_none() && src_slot.is_none() {
        return Ok(false);
    }
    let accessed = ensure_scalar_accessed_slots(ctx);
    let hits_scalar_slot = dst_slot
        .is_some_and(|(s, _)| accessed.get(s as usize).copied().unwrap_or(false))
        || src_slot.is_some_and(|(s, _)| accessed.get(s as usize).copied().unwrap_or(false));
    if !hits_scalar_slot {
        return Ok(false);
    }

    const MAX_SLOT_DISP: i32 = 16 * 1024 * 1024;
    let max_off = (len as i32) - 8;
    let dst_frame = dst_slot.and_then(|(s, d)| {
        let end = d.checked_add(max_off)?;
        ((-MAX_SLOT_DISP..=MAX_SLOT_DISP).contains(&end)).then_some((s, d))
    });
    let src_frame = src_slot.and_then(|(s, d)| {
        let end = d.checked_add(max_off)?;
        ((-MAX_SLOT_DISP..=MAX_SLOT_DISP).contains(&end)).then_some((s, d))
    });
    let dst_reg = if dst_frame.is_none() { Some(ctx.val_reg(dst_v)?) } else { None };
    let src_reg = if src_frame.is_none() { Some(ctx.val_reg(src_v)?) } else { None };

    let chunks = (len / 8) as usize;
    // Emit in 2-word batches (or 1 remaining) for dual-load ILP with low register pressure.
    let mut i = 0usize;
    while i < chunks {
        let batch = (chunks - i).min(2);
        let mut tmps = [VReg(0); 2];
        for (k, slot_tmp) in tmps.iter_mut().enumerate().take(batch) {
            let off = ((i + k) * 8) as i32;
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            *slot_tmp = tmp;
            if let Some((slot, base_disp)) = src_frame {
                ctx.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B64,
                        signed: false,
                        addr: VAddr::FrameSlot {
                            slot,
                            disp: base_disp + off,
                        },
                    },
                    &[def_any(tmp)],
                );
            } else {
                ctx.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B64,
                        signed: false,
                        addr: VAddr::BaseDisp {
                            base_op: 0,
                            disp: off,
                            seg: None,
                        },
                    },
                    &[use_any(src_reg.unwrap()), def_any(tmp)],
                );
            }
        }
        for (k, &tmp) in tmps.iter().enumerate().take(batch) {
            let off = ((i + k) * 8) as i32;
            if let Some((slot, base_disp)) = dst_frame {
                ctx.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B64,
                        addr: VAddr::FrameSlot {
                            slot,
                            disp: base_disp + off,
                        },
                    },
                    &[use_any(tmp)],
                );
            } else {
                ctx.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B64,
                        addr: VAddr::BaseDisp {
                            base_op: 0,
                            disp: off,
                            seg: None,
                        },
                    },
                    &[use_any(dst_reg.unwrap()), use_any(tmp)],
                );
            }
        }
        i += batch;
    }
    Ok(true)
}

/// Lowers `TypeId::I128` `ICmp`, short-circuiting `Eq`/`Ne` against zero (`or lo, hi`)
/// and half-zero constants (`c_hi == 0` or `c_lo == 0`) to avoid redundant `xor r, 0`.
pub(super) fn lower_i128_icmp(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    lhs_v: ValueId,
    rhs_v: ValueId,
    pred: ICmpPred,
    dst: VReg,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        let cc = if pred == ICmpPred::Eq { Cc::E } else { Cc::Ne };
        let const_pair = if let Some(c) = ctx.const_int_val(rhs_v) {
            Some((lhs_v, c))
        } else {
            ctx.const_int_val(lhs_v).map(|c| (rhs_v, c))
        };
        if let Some((var_v, c)) = const_pair {
            let (lo, hi) = ctx.val_pair(var_v)?;
            let c_lo = c as u64;
            let c_hi = (c >> 64) as u64;
            let xor_half = |ctx: &mut LowerCtx<'_>, half: VReg, k: u64| -> VReg {
                if let Ok(imm) = i32::try_from(k as i64) {
                    let out = ctx.vcode.new_vreg(RegClass::Gpr64);
                    ctx.vcode.push_inst(
                        MKind::AluRI {
                            op: AluOp::Xor,
                            size: GprSize::B64,
                            imm,
                        },
                        &[use_any(half), def_tied(out, 0)],
                    );
                    out
                } else {
                    let kv = ctx.materialize_const(GprSize::B64, k);
                    super::emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, half, kv)
                }
            };
            if c_lo == 0 && c_hi == 0 {
                let _ = super::emit_alu_rr(ctx, AluOp::Or, GprSize::B64, lo, hi);
                ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
                ctx.live_select_flags = Some((inst.result, cc));
                return Ok(());
            }
            if c_hi == 0 {
                let x0 = xor_half(ctx, lo, c_lo);
                let _ = super::emit_alu_rr(ctx, AluOp::Or, GprSize::B64, x0, hi);
                ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
                ctx.live_select_flags = Some((inst.result, cc));
                return Ok(());
            }
            if c_lo == 0 {
                let x1 = xor_half(ctx, hi, c_hi);
                let _ = super::emit_alu_rr(ctx, AluOp::Or, GprSize::B64, lo, x1);
                ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
                ctx.live_select_flags = Some((inst.result, cc));
                return Ok(());
            }
        }
    }
    let (alo, ahi) = ctx.val_pair(lhs_v)?;
    let (blo, bhi) = ctx.val_pair(rhs_v)?;
    match pred {
        ICmpPred::Eq | ICmpPred::Ne => {
            let x0 = super::emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, alo, blo);
            let x1 = super::emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, ahi, bhi);
            let _ = super::emit_alu_rr(ctx, AluOp::Or, GprSize::B64, x0, x1);
            let cc = if pred == ICmpPred::Eq { Cc::E } else { Cc::Ne };
            ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
            ctx.live_select_flags = Some((inst.result, cc));
        }
        _ => {
            let (l_lo, l_hi, r_lo, r_hi, cc) = match pred {
                ICmpPred::Slt => (alo, ahi, blo, bhi, Cc::L),
                ICmpPred::Sge => (alo, ahi, blo, bhi, Cc::Ge),
                ICmpPred::Sgt => (blo, bhi, alo, ahi, Cc::L),
                ICmpPred::Sle => (blo, bhi, alo, ahi, Cc::Ge),
                ICmpPred::Ult => (alo, ahi, blo, bhi, Cc::B),
                ICmpPred::Uge => (alo, ahi, blo, bhi, Cc::Ae),
                ICmpPred::Ugt => (blo, bhi, alo, ahi, Cc::B),
                ICmpPred::Ule => (blo, bhi, alo, ahi, Cc::Ae),
                ICmpPred::Eq | ICmpPred::Ne => unreachable!(),
            };
            let tok = ctx.vcode.new_flag_token();
            let d0 = ctx.vcode.new_vreg(RegClass::Gpr64);
            let d1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: None,
                    borrow_out: Some(tok),
                },
                &[use_any(l_lo), use_any(r_lo), def_tied(d0, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(tok),
                    borrow_out: None,
                },
                &[use_any(l_hi), use_any(r_hi), def_tied(d1, 0)],
            );
            ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
            ctx.live_select_flags = Some((inst.result, cc));
        }
    }
    Ok(())
}

/// Lowers scalar `Opcode::Neg` and `Opcode::Not`, handling `TypeId::I128` and
/// exact 1-bit `TypeId::I1` semantics (`(!x) & 1`, `(-x) & 1 = x & 1`).
pub(super) fn lower_int_unop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        if inst.op == Opcode::Not {
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(hi), def_tied(dhi, 0)],
            );
        } else {
            let z0 = ctx.materialize_const(GprSize::B64, 0);
            let z1 = ctx.materialize_const(GprSize::B64, 0);
            let tok = ctx.vcode.new_flag_token();
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: None,
                    borrow_out: Some(tok),
                },
                &[use_any(z0), use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(tok),
                    borrow_out: None,
                },
                &[use_any(z1), use_any(hi), def_tied(dhi, 0)],
            );
        }
        return Ok(());
    }
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    if ty == TypeId::I1 {
        if inst.op == Opcode::Not {
            if is_canonical_i1_byte(ctx, src_v, 4)
                && super::scalar_peep::all_uses_byte_only_in_block(ctx, inst.result)
            {
                ctx.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::Xor,
                        size: GprSize::B8,
                        imm: 1,
                    },
                    &[use_any(src), def_tied(dst, 0)],
                );
                return Ok(());
            }
            let inv = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B32,
                },
                &[use_any(src), def_tied(inv, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(inv), def_tied(dst, 0)],
            );
        } else {
            // 1-bit two's-complement negation: `(-0) & 1 == 0`, `(-1) & 1 == 1`.
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        return Ok(());
    }
    let size = int_gpr_size(ty)?;
    let op = if inst.op == Opcode::Neg {
        UnaryOp::Neg
    } else {
        UnaryOp::Not
    };
    ctx.vcode
        .push_inst(MKind::UnaryR { op, size }, &[use_any(src), def_tied(dst, 0)]);
    Ok(())
}

/// Returns `true` when `ty` lowers `Opcode::Select` purely via GPR `CmovCc` instructions
/// (always setting `ctx.live_select_flags` and preserving EFLAGS for a trailing `Branch`).
pub(super) fn is_gpr_cmov_select_ty(ty: TypeId) -> bool {
    let scalar = |t: TypeId| {
        matches!(
            t,
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::I128 | TypeId::PTR
        )
    };
    scalar(ty) || ty.pair_elements().is_some_and(|(a, b)| scalar(a) && scalar(b))
}

/// Verifies every instruction in `span` is guaranteed to preserve EFLAGS at x86-64 lowering
/// time so a fused `Select` comparison remains live through a trailing `Branch(cond_v)`.
pub(super) fn span_preserves_eflags_for_branch(
    ctx: &LowerCtx<'_>,
    span: &[wz_ir::InstId],
    cond_v: ValueId,
    is_fusable_sel: impl Fn(&LowerCtx<'_>, Inst) -> Option<ValueId>,
) -> bool {
    span.iter().all(|&mid_id| {
        let mid = ctx.func.insts[mid_id.index()];
        match mid.op {
            Opcode::Select => is_fusable_sel(ctx, mid) == Some(cond_v) && is_gpr_cmov_select_ty(ctx.result_ty(mid)),
            Opcode::ConstInt | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::AddrOfSlot => true,
            Opcode::ConstZero => is_gpr_cmov_select_ty(ctx.result_ty(mid)),
            Opcode::AddrOfGlobal => !super::super::tls::is_tls_addr_of_global(ctx, mid),
            _ => false,
        }
    })
}

/// Maps binary arithmetic/bitwise opcodes to exact 1-bit (`GF(2)`) `AluOp`s.
pub(super) fn i1_binop_alu(op: Opcode) -> AluOp {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Xor => AluOp::Xor,
        Opcode::Mul | Opcode::And => AluOp::And,
        Opcode::Or => AluOp::Or,
        _ => unreachable!("non-binop opcode passed to i1_binop_alu"),
    }
}

/// Canonicalizes `ICmpPred` for `TypeId::I1`: in 1-bit two's complement, `0` is `0`
/// and `1` is `-1`, so signed ordering is the reverse of unsigned ordering on `{0, 1}`.
pub(super) fn canonicalize_icmp_pred(ty: TypeId, pred: ICmpPred) -> ICmpPred {
    if ty != TypeId::I1 {
        return pred;
    }
    match pred {
        ICmpPred::Slt => ICmpPred::Ugt,
        ICmpPred::Sle => ICmpPred::Uge,
        ICmpPred::Sgt => ICmpPred::Ult,
        ICmpPred::Sge => ICmpPred::Ule,
        other => other,
    }
}

/// Lowers 1-bit shifts/rotates (the only non-poison count is 0, so result is `lhs & 1`).
pub(super) fn lower_i1_shift_rotate(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let lhs = ctx.val_reg(lhs_v)?;
    let dst = ctx.val_reg(res_v)?;
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(lhs), def_tied(dst, 0)],
    );
    Ok(())
}

/// Masks a raw integer conversion result into canonical `{0, 1}` for `TypeId::I1`.
pub(super) fn mask_i1_result(ctx: &mut LowerCtx<'_>, raw: wz_regalloc::VReg, dst: wz_regalloc::VReg) {
    ctx.flush_carry_before_clobber();
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(raw), def_tied(dst, 0)],
    );
}

/// Returns `true` when `v` (of `TypeId::I1`) is guaranteed to hold canonical `0x00` or `0x01`
/// in its low 8 bits (bits `1..7` provably zero), so 8-bit `or`/`test`/`cmp` sets `ZF`
/// identically to `(v & 1) == 0`.
pub(super) fn is_canonical_i1_byte(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    if depth == 0 || ctx.val_ty(v) != TypeId::I1 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ICmp | Opcode::FCmp | Opcode::ConstZero | Opcode::Not => true,
        Opcode::ConstInt => ctx.const_int_val(v).is_some_and(|c| c <= 1),
        Opcode::Or | Opcode::And | Opcode::Xor => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 2
                && is_canonical_i1_byte(ctx, ValueId::new(ops[0]), depth - 1)
                && is_canonical_i1_byte(ctx, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::Select => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 3
                && is_canonical_i1_byte(ctx, ValueId::new(ops[1]), depth - 1)
                && is_canonical_i1_byte(ctx, ValueId::new(ops[2]), depth - 1)
        }
        _ => false,
    }
}

/// Emits `SetCc8` (omitting redundant `movzx r32, r8`) when all uses of `inst` are in the
/// current block and only inspect the low byte / bit 0; otherwise emits zero-extending `SetCc`.
pub(super) fn emit_icmp_setcc(ctx: &mut LowerCtx<'_>, inst: Inst, cc: Cc, dst: VReg) {
    let byte_only = super::scalar_peep::all_uses_byte_only_in_block(ctx, inst.result);
    let kind = if byte_only {
        MKind::SetCc8 { cc }
    } else {
        MKind::SetCc { cc }
    };
    ctx.vcode.push_inst(kind, &[def_any(dst)]);
}

/// Fuses `Branch(Or | And | Xor (canonical_i1, canonical_i1))` or `Branch(Trunc(LShr(x, k), I1))`
/// directly onto `EFLAGS` (`ZF`), eliminating redundant `shr` / `test r8, 1` before `jcc`.
pub(in super::super) fn try_emit_fused_i1_binop_branch_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<Cc>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if inst.op == Opcode::Trunc {
        if ops.is_empty() || ctx.result_ty(inst) != TypeId::I1 {
            return Ok(None);
        }
        let src_v = ValueId::new(ops[0]);
        let src_ty = ctx.val_ty(src_v);
        if !matches!(src_ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
            return Ok(None);
        }
        let bits = src_ty.int_bits().unwrap_or(0) as u32;
        if let Some(sdef) = ctx.same_block_def(src_v)
            && sdef.op == Opcode::LShr
        {
            let sops = ctx.func.inst_raw_operands(&sdef);
            if sops.len() >= 2
                && let Some(k) = ctx.const_int_val(ValueId::new(sops[1]))
                && k > 0
                && k < u128::from(bits)
                && k < 31
            {
                ctx.flush_carry_before_clobber();
                let base_r = ctx.val_reg(ValueId::new(sops[0]))?;
                let tsize = if src_ty == TypeId::I64 {
                    GprSize::B32
                } else {
                    int_gpr_size(src_ty)?
                };
                ctx.vcode.push_inst(
                    MKind::Test {
                        size: tsize,
                        imm: Some(1i32 << (k as u32)),
                    },
                    &[use_any(base_r)],
                );
                return Ok(Some(Cc::Ne));
            }
        }
        ctx.flush_carry_before_clobber();
        let src_r = ctx.val_reg(src_v)?;
        ctx.vcode.push_inst(
            MKind::Test { size: GprSize::B8, imm: Some(1) },
            &[use_any(src_r)],
        );
        return Ok(Some(Cc::Ne));
    }
    if ops.len() < 2 {
        return Ok(None);
    }
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    if !is_canonical_i1_byte(ctx, lhs_v, 3) || !is_canonical_i1_byte(ctx, rhs_v, 3) {
        return Ok(None);
    }
    ctx.flush_carry_before_clobber();
    let lhs = ctx.val_reg(lhs_v)?;
    let rhs = ctx.val_reg(rhs_v)?;
    match inst.op {
        Opcode::And => {
            ctx.vcode.push_inst(
                MKind::Test { size: GprSize::B8, imm: None },
                &[use_any(lhs), use_any(rhs)],
            );
            Ok(Some(Cc::Ne))
        }
        Opcode::Xor => {
            ctx.vcode.push_inst(
                MKind::Cmp { size: GprSize::B8, imm: None },
                &[use_any(lhs), use_any(rhs)],
            );
            Ok(Some(Cc::Ne))
        }
        Opcode::Or => {
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Or, size: GprSize::B8 },
                &[use_any(lhs), use_any(rhs), def_tied(tmp, 0)],
            );
            Ok(Some(Cc::Ne))
        }
        _ => Ok(None),
    }
}

/// Lowers exact two's-complement integer absolute value `Select(x <s 0 | x <=s 0, -x, x)` (and
/// mirrored `>s 0 | >=s 0`) on `I32`/`I64` to 3 instructions (`mov + neg + cmovs`), using `neg`'s
/// own sign flag (`SF = 1` iff `x > 0` or `x == INT_MIN`, which is bit-exact for all `2^N` values
/// including `0` and `INT_MIN`) with no separate `test`/`cmp`.
pub(super) fn try_lower_int_abs_select(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    t_val: ValueId,
    f_val: ValueId,
    dst_v: ValueId,
    ty: TypeId,
) -> Result<bool, CodegenError> {
    let size = match ty {
        TypeId::I32 => GprSize::B32,
        TypeId::I64 => GprSize::B64,
        _ => return Ok(false),
    };
    let is_neg_of = |cand: ValueId, x: ValueId| -> bool {
        let Some(def) = ctx.same_block_def(cand) else {
            return false;
        };
        let ops = ctx.func.inst_raw_operands(&def);
        match def.op {
            Opcode::Neg => ops.first().copied() == Some(x.raw()),
            Opcode::Sub if ops.len() >= 2 => {
                ValueId::new(ops[1]) == x && ctx.const_int_val(ValueId::new(ops[0])) == Some(0)
            }
            _ => false,
        }
    };
    let (x, neg_on_true) = if is_neg_of(t_val, f_val) {
        (f_val, true)
    } else if is_neg_of(f_val, t_val) {
        (t_val, false)
    } else {
        return Ok(false);
    };
    let Some(cdef) = ctx.same_block_def(cond_v) else {
        return Ok(false);
    };
    if cdef.op != Opcode::ICmp {
        return Ok(false);
    }
    let Some(pred) = ICmpPred::from_u16(cdef.aux) else {
        return Ok(false);
    };
    let cops = ctx.func.inst_raw_operands(&cdef);
    if cops.len() < 2 {
        return Ok(false);
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let norm = if cl == x && ctx.const_int_val(cr) == Some(0) {
        pred
    } else if cr == x && ctx.const_int_val(cl) == Some(0) {
        match pred {
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            other => other,
        }
    } else {
        return Ok(false);
    };
    let matches_abs = if neg_on_true {
        matches!(norm, ICmpPred::Slt | ICmpPred::Sle)
    } else {
        matches!(norm, ICmpPred::Sgt | ICmpPred::Sge)
    };
    if !matches_abs {
        return Ok(false);
    }
    ctx.live_select_flags = None;
    let xr = ctx.val_reg(x)?;
    let dst = ctx.val_reg(dst_v)?;
    ctx.live_select_flags = None;
    let neg_r = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::UnaryR {
            op: UnaryOp::Neg,
            size,
        },
        &[use_any(xr), def_tied(neg_r, 0)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc { cc: Cc::S, size },
        &[use_any(neg_r), use_any(xr), def_tied(dst, 0)],
    );
    Ok(true)
}

/// Fuses `Branch(FCmp(Oeq | One | Ueq | Une))` on `F32`/`F64` into `ucomi` + `MKind::JccPair`
/// (2 `jcc` instructions, zero GPRs, zero `setcc`).
pub(in super::super) fn try_emit_scalar_fcmp_two_cc_branch_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<(Cc, Cc, bool)>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return Ok(None);
    }
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let double = match ctx.val_ty(lhs_v) {
        TypeId::F32 => false,
        TypeId::F64 => true,
        _ => return Ok(None),
    };
    let Some(pred) = FCmpPred::from_u16(inst.aux) else {
        return Ok(None);
    };
    let pair = match pred {
        FCmpPred::Oeq => (Cc::E, Cc::Np, true),
        FCmpPred::One => (Cc::Ne, Cc::Np, true),
        FCmpPred::Ueq => (Cc::E, Cc::P, false),
        FCmpPred::Une => (Cc::Ne, Cc::P, false),
        _ => return Ok(None),
    };
    ctx.flush_carry_before_clobber();
    let (first_v, second_v) = if super::fp_select::nonzero_fp_const_bits(ctx, rhs_v, double).is_none()
        && super::fp_select::nonzero_fp_const_bits(ctx, lhs_v, double).is_some()
    {
        (rhs_v, lhs_v)
    } else {
        (lhs_v, rhs_v)
    };
    super::fp_select::emit_ucomi_vals(ctx, double, first_v, second_v)?;
    Ok(Some(pair))
}

/// Returns `true` when `t_val` is a `Phi` defined in `ctx.cur_ir_bb` while `f_val` is not,
/// signaling `CmovCc` to invert `cc` and tie `dst` to `t_val` for zero-copy loop Phi updates.
pub(super) fn should_tie_select_to_true_phi(
    ctx: &LowerCtx<'_>,
    t_val: ValueId,
    f_val: ValueId,
) -> bool {
    let is_cur_phi = |v: ValueId| -> bool {
        ctx.func.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && ctx.func.inst_links[m.def as usize].block == ctx.cur_ir_bb
                && ctx.func.insts[m.def as usize].op == Opcode::Phi
        })
    };
    is_cur_phi(t_val) && !is_cur_phi(f_val)
}

/// Returns `true` when the upper 64 bits of an `I128` SSA value are provably zero
/// (e.g. zero-extended from `<= 64` bits, small `ConstInt`, `ConstZero`, `LShr >= 64`,
/// or `And` with a value whose upper 64 bits are zero).
fn is_i128_hi_zero(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstInt => ctx.const_int_val(v).is_some_and(|c| (c >> 64) == 0),
        Opcode::ZExt => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.first().is_some_and(|&s| {
                matches!(
                    ctx.val_ty(ValueId::new(s)),
                    TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64
                )
            })
        }
        Opcode::LShr => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.get(1)
                .and_then(|&s| ctx.const_int_val(ValueId::new(s)))
                .is_some_and(|sh| sh >= 64)
        }
        Opcode::And => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 2
                && (is_i128_hi_zero(ctx, ValueId::new(ops[0]), depth - 1)
                    || is_i128_hi_zero(ctx, ValueId::new(ops[1]), depth - 1))
        }
        _ => false,
    }
}

/// Lowers 128-bit `Opcode::Mul`, omitting dead cross-term `imulq`/`addq` work whenever
/// either operand's high 64-bit half is provably zero (common in widening `(a as u128) * (b as u128)`).
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_i128_mul(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    alo: VReg,
    ahi: VReg,
    blo: VReg,
    bhi: VReg,
    dlo: VReg,
    dhi: VReg,
) {
    let a_hi_zero = is_i128_hi_zero(ctx, lhs_v, 3);
    let b_hi_zero = is_i128_hi_zero(ctx, rhs_v, 3);
    let wide_hi = if a_hi_zero && b_hi_zero {
        dhi
    } else {
        ctx.vcode.new_vreg(RegClass::Gpr64)
    };
    if ctx.features.bmi2 {
        ctx.vcode.push_inst(
            MKind::Bmi2 { op: Bmi2Op::Mulx, size: GprSize::B64 },
            &[
                use_fixed(alo, preg_gpr(Gpr::Rdx)),
                use_any(blo),
                def_any(wide_hi),
                def_any(dlo),
            ],
        );
    } else {
        let lo_tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        let hi_tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::ImulWide { signed: false, size: GprSize::B64 },
            &[
                use_fixed(alo, preg_gpr(Gpr::Rax)),
                use_any(blo),
                def_fixed(lo_tmp, preg_gpr(Gpr::Rax)),
                def_fixed(hi_tmp, preg_gpr(Gpr::Rdx)),
            ],
        );
        ctx.vcode.push_inst(MKind::Copy, &[use_any(lo_tmp), def_any(dlo)]);
        ctx.vcode.push_inst(MKind::Copy, &[use_any(hi_tmp), def_any(wide_hi)]);
    }
    match (a_hi_zero, b_hi_zero) {
        (true, true) => {}
        (true, false) => {
            let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(alo), use_any(bhi), def_tied(c1, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c1), def_tied(dhi, 0)],
            );
        }
        (false, true) => {
            let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(ahi), use_any(blo), def_tied(c2, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c2), def_tied(dhi, 0)],
            );
        }
        (false, false) => {
            let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(alo), use_any(bhi), def_tied(c1, 0)],
            );
            let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(ahi), use_any(blo), def_tied(c2, 0)],
            );
            let sum1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c1), def_tied(sum1, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(sum1), use_any(c2), def_tied(dhi, 0)],
            );
        }
    }
}

/// Strength-reduces 64-bit constant integer multiplies into `lea` or `shl`+`add`/`sub`:
/// - `odd in {3, 5, 9}` (with optional power-of-two scale `2^k`): `lea` (+ `shl`).
/// - `2^m + 1` (`m in 4..=62`, e.g. `65537`) -> `(x << m) + x` (2 cycles, off port-1 imul).
/// - `2^m - 1` (`m in 3..=62`, e.g. `0x7fffffff`) -> `(x << m) - x` (2 cycles, off port-1 imul).
pub(super) fn try_lower_const_mul64(
    ctx: &mut LowerCtx<'_>,
    lhs_v: Option<ValueId>,
    lhs: VReg,
    c: u128,
    dst: VReg,
) -> bool {
    use crate::enc::regs::Scale;
    use crate::vcode::VAddr;
    let c64 = c as u64;
    let k = c64.trailing_zeros();
    let odd = c64 >> k;
    if let Some(scale) = match odd {
        3 => Some(Scale::S2),
        5 => Some(Scale::S4),
        9 => Some(Scale::S8),
        _ => None,
    } && k <= 60
    {
        if k == 0 {
            if let Some(lv) = lhs_v
                && let Ok(cached) = super::scalar_peep::get_or_emit_scaled_mul(ctx, lv, odd as u8, scale)
            {
                ctx.vcode.push_inst(MKind::Copy, &[use_any(cached), def_any(dst)]);
            } else {
                ctx.vcode.push_inst(
                    MKind::LeaMem {
                        addr: VAddr::BaseIndexDisp {
                            base_op: 0,
                            index_op: 1,
                            scale,
                            disp: 0,
                            seg: None,
                        },
                    },
                    &[use_any(lhs), use_any(lhs), def_any(dst)],
                );
            }
            ctx.vcode.set_lea_remat(
                dst,
                crate::vcode::LeaRematDesc {
                    base: Some(lhs),
                    index: lhs,
                    scale,
                    disp: 0,
                },
            );
            return true;
        }
        let tmp = if let Some(lv) = lhs_v
            && let Ok(cached) = super::scalar_peep::get_or_emit_scaled_mul(ctx, lv, odd as u8, scale)
        {
            cached
        } else {
            let t = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::LeaMem {
                    addr: VAddr::BaseIndexDisp {
                        base_op: 0,
                        index_op: 1,
                        scale,
                        disp: 0,
                        seg: None,
                    },
                },
                &[use_any(lhs), use_any(lhs), def_any(t)],
            );
            t
        };
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Shl,
                size: GprSize::B64,
                imm: k as i32,
            },
            &[use_any(tmp), def_tied(dst, 0)],
        );
        return true;
    }
    // Two-`lea` exact multipliers (2 cycles, off port-1 `imul`, no EFLAGS clobber):
    // `odd = a * b` or `odd = 1 + a * s` for `a in {3, 5, 9}` and `s in {2, 4, 8}`.
    if k == 0
        && let Some((s1, second_base_lhs, s2)) = match odd {
            11 => Some((Scale::S4, true, Scale::S2)),  // x + (5x)*2
            13 => Some((Scale::S2, true, Scale::S4)),  // x + (3x)*4
            15 => Some((Scale::S2, false, Scale::S4)), // (3x) + (3x)*4
            19 => Some((Scale::S8, true, Scale::S2)),  // x + (9x)*2
            21 => Some((Scale::S4, true, Scale::S4)),  // x + (5x)*4
            25 => Some((Scale::S4, false, Scale::S4)), // (5x) + (5x)*4
            27 => Some((Scale::S2, false, Scale::S8)), // (3x) + (3x)*8
            37 => Some((Scale::S8, true, Scale::S4)),  // x + (9x)*4
            41 => Some((Scale::S4, true, Scale::S8)),  // x + (5x)*8
            45 => Some((Scale::S4, false, Scale::S8)), // (5x) + (5x)*8
            73 => Some((Scale::S8, true, Scale::S8)),  // x + (9x)*8
            81 => Some((Scale::S8, false, Scale::S8)), // (9x) + (9x)*8
            _ => None,
        }
    {
        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::BaseIndexDisp {
                    base_op: 0,
                    index_op: 1,
                    scale: s1,
                    disp: 0,
                    seg: None,
                },
            },
            &[use_any(lhs), use_any(lhs), def_any(tmp)],
        );
        let base2 = if second_base_lhs { lhs } else { tmp };
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::BaseIndexDisp {
                    base_op: 0,
                    index_op: 1,
                    scale: s2,
                    disp: 0,
                    seg: None,
                },
            },
            &[use_any(base2), use_any(tmp), def_any(dst)],
        );
        return true;
    }
    // `x * (2^m + 1) == (x << m) + x`, `x * (2^m - 1) == (x << m) - x` (exact mod 2^64).
    if k == 0 && c64 >= 7 {
        let (op, pow) = if (c64 - 1).is_power_of_two() {
            (AluOp::Add, c64 - 1)
        } else if c64.checked_add(1).is_some_and(u64::is_power_of_two) {
            (AluOp::Sub, c64 + 1)
        } else {
            return false;
        };
        let m = pow.trailing_zeros();
        if (3..=62).contains(&m) {
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Shl,
                    size: GprSize::B64,
                    imm: m as i32,
                },
                &[use_any(lhs), def_tied(tmp, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op,
                    size: GprSize::B64,
                },
                &[use_any(tmp), use_any(lhs), def_tied(dst, 0)],
            );
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::SymRef;
    use crate::enc::regs::{Cc, GprSize};
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{AluOp, MKind, UnaryOp};

    fn lower_single_func(
        build: impl FnOnce(&mut wz_ir::FunctionBuilder<'_>, &[wz_ir::ValueId]),
        params: Vec<TypeId>,
        rets: Vec<TypeId>,
    ) -> crate::vcode::VCode {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let n_params = params.len();
        let fid = mb.declare_function("test_i1", params, rets, CallingConv::Win64);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let ps: Vec<_> = (0..n_params).map(|i| fb.param(i)).collect();
            build(&mut fb, &ps);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let func = &module.functions[0];
        lower_function(&mi, func).expect("lower_function").vcode
    }

    #[test]
    fn i1_not_masks_to_single_bit() {
        let vc = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Not, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B8
                }
            )),
            "Opcode::Not on TypeId::I1 must never emit raw 8-bit `not`"
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1
                }
            )),
            "Opcode::Not on TypeId::I1 must mask result to 1 bit"
        );
    }

    #[test]
    fn i1_neg_and_binops_stay_canonical() {
        let vc_neg = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Neg, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc_neg
                .insts
                .iter()
                .any(|i| matches!(i.kind, MKind::UnaryR { op: UnaryOp::Neg, .. })),
            "Opcode::Neg on TypeId::I1 must not emit raw `neg`"
        );

        let vc_add = lower_single_func(
            |fb, ps| {
                let s = fb.binop(Opcode::Add, InstFlags::NONE, ps[0], ps[1]);
                fb.ret(&[s]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(vc_add.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRR {
                op: AluOp::Xor,
                size: GprSize::B8
            }
        )));
    }

    #[test]
    fn i1_signed_icmp_inverts_unsigned_ordering() {
        let vc = lower_single_func(
            |fb, ps| {
                let c = fb.icmp(ICmpPred::Slt, ps[0], ps[1]);
                fb.ret(&[c]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::SetCc { cc: Cc::A })),
            "i1 Slt (-1 < 0 iff 1 > 0) must emit SetCc(Cc::A)"
        );
    }

    #[test]
    fn i128_widening_mul_elides_zero_high_half_imuls() {
        let vc = lower_single_func(
            |fb, ps| {
                let a = fb.cast(Opcode::ZExt, ps[0], TypeId::I128);
                let b = fb.cast(Opcode::ZExt, ps[1], TypeId::I128);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);
                fb.ret(&[prod]);
            },
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I128],
        );
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::AluRR { op: AluOp::Imul, .. })),
            "widening u64->u128 multiply must not emit dead cross-term imulq"
        );
    }

    #[test]
    fn i1_or_branch_fuses_flags_and_uses_byte_only_setcc() {
        let vc = lower_single_func(
            |fb, ps| {
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let c4 = fb.const_int(TypeId::I64, 4);
                let a = fb.icmp(ICmpPred::Ugt, ps[0], c4);
                let b = fb.icmp(ICmpPred::Ugt, ps[1], c4);
                let oob = fb.binop(Opcode::Or, InstFlags::NONE, a, b);
                fb.branch(oob, then_bb, else_bb);
                fb.switch_to_block(then_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
                fb.switch_to_block(else_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
            },
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
        );
        let setcc8_cnt = vc
            .insts
            .iter()
            .filter(|i| matches!(i.kind, MKind::SetCc8 { .. }))
            .count();
        assert_eq!(setcc8_cnt, 2, "expected 2 byte-only SetCc8 ops without movzx");
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::Test { size: GprSize::B8, imm: Some(1) })),
            "Branch(Or(i1, i1)) should branch directly on ZF without `test r8, 1`"
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::AluRR { op: AluOp::Or, size: GprSize::B8 })),
            "expected 8-bit `or` feeding Jcc directly"
        );
    }

    #[test]
    fn fcmp_oeq_branch_fuses_with_jcc_pair() {
        let vc = lower_single_func(
            |fb, ps| {
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let eq = fb.fcmp(wz_ir::FCmpPred::Oeq, ps[0], ps[1]);
                fb.branch(eq, then_bb, else_bb);
                fb.switch_to_block(then_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
                fb.switch_to_block(else_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
            },
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::I64],
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::JccPair { cc1: Cc::E, cc2: Cc::Np, is_and: true, .. }
            )),
            "expected MKind::JccPair for fused FCmp(Oeq) branch"
        );
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::SetCc { .. } | MKind::SetCc8 { .. } | MKind::Test { .. })),
            "fused FCmp(Oeq) branch must emit JccPair with zero SetCc/Test ops"
        );
    }

    #[test]
    fn bit_test_folds_lshr_and_single_bit_eq_and_int_abs_uses_neg_cmovs() {
        let vc = lower_single_func(
            |fb, ps| {
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let c2 = fb.const_int(TypeId::I64, 2);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c0 = fb.const_int(TypeId::I64, 0);
                let sh = fb.binop(Opcode::LShr, wz_ir::InstFlags::NONE, ps[0], c2);
                let bit = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, sh, c1);
                let eq = fb.icmp(ICmpPred::Eq, bit, c1);
                fb.branch(eq, then_bb, else_bb);
                fb.switch_to_block(then_bb);
                let neg = fb.sub(c0, ps[1]);
                let lt0 = fb.icmp(ICmpPred::Slt, ps[1], c0);
                let abs = fb.select(lt0, neg, ps[1]);
                fb.ret(&[abs]);
                fb.switch_to_block(else_bb);
                fb.ret(&[c0]);
            },
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::Test { imm: Some(4), .. })),
            "((x >> 2) & 1) == 1 must fold to Test(x, 4)"
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::CmovCc { cc: Cc::S, size: GprSize::B64 })),
            "abs(i64) select must lower to neg + cmovs"
        );
    }

    #[test]
    fn const_mul64_strength_reduces_mersenne_and_fermat_constants() {
        let vc = lower_single_func(
            |fb, ps| {
                let c_fermat = fb.const_int(TypeId::I64, 65537);
                let c_mersenne = fb.const_int(TypeId::I64, 0x7fff_ffff);
                let a = fb.mul(ps[0], c_fermat);
                let b = fb.mul(a, c_mersenne);
                fb.ret(&[b]);
            },
            vec![TypeId::I64],
            vec![TypeId::I64],
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI { op: AluOp::Shl, size: GprSize::B64, imm: 16 }
            )),
            "x * 65537 must lower to (x << 16) + x"
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI { op: AluOp::Shl, size: GprSize::B64, imm: 31 }
            )),
            "x * 0x7fffffff must lower to (x << 31) - x"
        );
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::AluRI { op: AluOp::Imul, .. } | MKind::AluRR { op: AluOp::Imul, .. })),
            "2^k ± 1 multiplies must avoid imul"
        );
    }

    #[test]
    fn const_mul64_strength_reduces_two_lea_multipliers() {
        for c in [11u128, 13, 15, 19, 21, 25, 27, 37, 41, 45, 73, 81] {
            let vc = lower_single_func(
                |fb, ps| {
                    let k = fb.const_int(TypeId::I64, c);
                    let r = fb.mul(ps[0], k);
                    fb.ret(&[r]);
                },
                vec![TypeId::I64],
                vec![TypeId::I64],
            );
            let lea_cnt = vc
                .insts
                .iter()
                .filter(|i| matches!(i.kind, MKind::LeaMem { .. }))
                .count();
            assert_eq!(lea_cnt, 2, "x * {c} should lower to 2 LEAs");
            assert!(
                !vc.insts.iter().any(|i| matches!(
                    i.kind,
                    MKind::AluRI { op: AluOp::Imul, .. } | MKind::AluRR { op: AluOp::Imul, .. }
                )),
                "x * {c} must avoid imul"
            );
        }
    }

    #[test]
    fn i128_zero_compare_emits_single_or_without_xor() {
        for pred in [ICmpPred::Eq, ICmpPred::Ne] {
            let vc = lower_single_func(
                |fb, ps| {
                    let z = fb.const_int(TypeId::I128, 0);
                    let cmp = fb.icmp(pred, ps[0], z);
                    fb.ret(&[cmp]);
                },
                vec![TypeId::I128],
                vec![TypeId::I1],
            );
            assert!(
                vc.insts.iter().any(|i| matches!(
                    i.kind,
                    MKind::AluRR { op: AluOp::Or, size: GprSize::B64 }
                )),
                "i128 {pred:?} 0 must emit 64-bit Or"
            );
            assert!(
                !vc.insts.iter().any(|i| matches!(
                    i.kind,
                    MKind::AluRR { op: AluOp::Xor, .. } | MKind::AluRI { op: AluOp::Xor, .. }
                )),
                "i128 {pred:?} 0 must not emit redundant Xor against 0"
            );
        }
    }

    #[test]
    fn sub_of_mul_div_reuses_hardware_divrem_remainder() {
        for (div_op, ty) in [
            (Opcode::UDiv, TypeId::I32),
            (Opcode::SDiv, TypeId::I64),
        ] {
            let vc = lower_single_func(
                |fb, ps| {
                    let q = fb.binop(div_op, wz_ir::InstFlags::NONE, ps[0], ps[1]);
                    let p = fb.mul(q, ps[1]);
                    let r = fb.sub(ps[0], p);
                    let sum = fb.add(q, r);
                    fb.ret(&[sum]);
                },
                vec![ty, ty],
                vec![ty],
            );
            assert!(
                vc.insts
                    .iter()
                    .any(|i| matches!(i.kind, MKind::DivRem { .. })),
                "expected hardware DivRem"
            );
            assert!(
                !vc.insts.iter().any(|i| matches!(
                    i.kind,
                    MKind::AluRR { op: AluOp::Imul | AluOp::Sub, .. }
                        | MKind::AluRI { op: AluOp::Imul | AluOp::Sub, .. }
                )),
                "Sub(x, Mul(Div(x, d), d)) must reuse DivRem remainder without imul/sub"
            );
        }
    }

    #[test]
    fn memcpy_on_scalar_accessed_local_slot_uses_gpr_loads_and_stores() {
        for len in [16u128, 24, 32] {
            let vc = lower_single_func(
                |fb, ps| {
                    let slot = fb.create_slot(32, 8);
                    let sp = fb.addr_of_slot(slot);
                    let n = fb.const_int(TypeId::I64, len);
                    fb.memcpy(sp, ps[0], n, 8, false);
                    let off8 = fb.const_int(TypeId::I64, 8);
                    let p8 = fb.ptr_offset(sp, off8);
                    let v = fb.load(p8, TypeId::I64, 8);
                    fb.ret(&[v]);
                },
                vec![TypeId::PTR],
                vec![TypeId::I64],
            );
            assert!(
                !vc.insts
                    .iter()
                    .any(|i| matches!(i.kind, MKind::InlineCopy { .. })),
                "{len}B memcpy into scalar-accessed stack slot must avoid Vec128 InlineCopy"
            );
            let stores = vc
                .insts
                .iter()
                .filter(|i| matches!(i.kind, MKind::Store { size: GprSize::B64, .. }))
                .count();
            assert_eq!(stores, (len / 8) as usize);
        }
    }
}
