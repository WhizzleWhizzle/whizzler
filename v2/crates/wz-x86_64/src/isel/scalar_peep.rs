//! Mined x86-64 scalar instruction-selection peepholes (Batch S6).
//!
//! Keeps `isel/scalar.rs` and `isel/mod.rs` under the line cap while providing:
//! - Dominator-scoped `idx * {3, 5, 9}` `lea` sharing across `lower_addr`,
//!   `lower_ptr_offset`, and `try_lower_const_mul64`.
//! - Dominating unique-predecessor branch non-zero proof for `ctz`/`clz` zero-guard
//!   elision (`bsf` without `mov 64; cmove` and `u16::trailing_zeros` without `or 0x10000`).
//! - `x & !(1 << ctz(x))` -> `blsr` (BMI1) or `lea [x - 1]; and` (breaking the `bsf` chain).
//! - Subword `And(x: i8|i16, imm)` zero-extending at 32-bit (eliminating `and r8, 0x3f; movzx`).
//! - Non-destructive `Sub(x: i64, imm32)` -> `lea [x - imm]` when flags aren't immediately reused.
//! - Redundant `Trunc` (`I8`/`I16`/`I32`) -> `Copy` elision (`shr r32, 24; movzx`, `mov r32, r32`).
//! - Byte-only same-block `SetCc8` analysis and slot-aware EFLAGS preservation checking.

use wz_ir::{Function, ICmpPred, Inst, InstFlags, Opcode, StackSlot, TypeId, ValueFlags, ValueId};
use wz_regalloc::{Operand, RegClass, VReg};

use crate::CodegenError;
use crate::enc::regs::{Cc, GprSize, Scale};
use crate::vcode::{AluOp, Bmi1Op, MInst, MKind, VAddr, def_any, def_tied, use_any};

use super::super::LowerCtx;

/// Returns a dominator-scoped cached `VReg` holding `idx_v * factor` (`factor` in `{3, 5, 9}`),
/// or emits `lea tmp, [idx + idx * odd_scale]` and records it in `ctx.scaled_mul_cache`.
pub(in super::super) fn get_or_emit_scaled_mul(
    ctx: &mut LowerCtx<'_>,
    idx_v: ValueId,
    factor: u8,
    odd_scale: Scale,
) -> Result<VReg, CodegenError> {
    if let Some(&(def_mb, cached)) = ctx.scaled_mul_cache.get(&(idx_v, factor))
        && ctx.dominates(def_mb, ctx.cur_mblock)
    {
        return Ok(cached);
    }
    let idx_r = ctx.val_reg(idx_v)?;
    let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::LeaMem {
            addr: VAddr::BaseIndexDisp {
                base_op: 0,
                index_op: 1,
                scale: odd_scale,
                disp: 0,
                seg: None,
            },
        },
        &[use_any(idx_r), use_any(idx_r), def_any(tmp)],
    );
    ctx.vcode.set_lea_remat(
        tmp,
        crate::vcode::LeaRematDesc {
            base: Some(idx_r),
            index: idx_r,
            scale: odd_scale,
            disp: 0,
        },
    );
    ctx.scaled_mul_cache
        .insert((idx_v, factor), (ctx.cur_mblock, tmp));
    Ok(tmp)
}

/// Returns `true` if every emitted machine instruction in `insts` preserves x86-64 EFLAGS,
/// accounting for over-aligned `LeaSlot` (`align > 16`) which emits `and` to align the address.
pub(in super::super) fn all_preserve_eflags_with_slots(
    insts: &[MInst],
    slots: &[StackSlot],
) -> bool {
    insts.iter().all(|mi| match mi.kind {
        MKind::LeaSlot { slot, .. } => slots.get(slot as usize).is_none_or(|s| s.align <= 16),
        MKind::Nop
        | MKind::Copy
        | MKind::MovImm { .. }
        | MKind::MovExtend { .. }
        | MKind::Load { .. }
        | MKind::Store { .. }
        | MKind::StoreImm { .. }
        | MKind::LeaMem { .. }
        | MKind::LeaSym { .. }
        | MKind::LeaRip { .. }
        | MKind::CmovCc { .. }
        | MKind::SetCc { .. }
        | MKind::SetCc8 { .. }
        | MKind::ScalarFpCmpMask { .. }
        | MKind::ScalarFpBlend { .. }
        | MKind::ScalarFp {
            op: crate::vcode::ScalarFpOp::HwMin | crate::vcode::ScalarFpOp::HwMax,
            ..
        } => true,
        _ => false,
    })
}

/// Returns `true` when `val` (an `i1` result in the current block) has all of its function-wide
/// uses inside the current block and every use reads only its low byte / bit 0 (so `SetCc8`
/// without `movzx r32, r8` is sound; `ZExt`/`SExt`/`Phi`/`Call`/`Return` are excluded).
pub(super) fn all_uses_byte_only_in_block(ctx: &LowerCtx<'_>, val: ValueId) -> bool {
    if !val.is_valid() {
        return false;
    }
    let total = ctx.total_uses.get(val.index()).copied().unwrap_or(0);
    if total == 0 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(val) else {
        return false;
    };
    if meta.def == u32::MAX {
        return false;
    }
    let raw = val.raw();
    let mut seen = 0u32;
    let mut cur = ctx.func.inst_links[meta.def as usize].next;
    for _ in 0..64 {
        if cur.is_invalid() {
            break;
        }
        let u = ctx.func.insts[cur.index()];
        let uops = ctx.func.inst_raw_operands(&u);
        let occ = uops.iter().filter(|&&w| w == raw).count() as u32;
        if occ > 0 {
            let safe = match u.op {
                Opcode::Branch => uops.first() == Some(&raw) && occ == 1,
                Opcode::Select => uops.first() == Some(&raw) && occ == 1,
                Opcode::Or | Opcode::And | Opcode::Xor | Opcode::Not | Opcode::Neg => {
                    u.result.is_valid() && ctx.val_ty(u.result) == TypeId::I1
                }
                Opcode::ICmp => {
                    uops.len() >= 2 && ctx.val_ty(ValueId::new(uops[0])) == TypeId::I1
                }
                Opcode::Store => {
                    uops.len() >= 2
                        && uops[1] == raw
                        && uops[0] != raw
                        && ctx.val_ty(val) == TypeId::I1
                }
                _ => false,
            };
            if !safe {
                return false;
            }
            seen += occ;
            if seen == total {
                return true;
            }
        }
        cur = ctx.func.inst_links[cur.index()].next;
    }
    false
}

fn def_inst_of(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn const_int_raw(ctx: &LowerCtx<'_>, v: ValueId) -> Option<(u128, u8)> {
    let bits = ctx.val_ty(v).int_bits()?;
    ctx.const_int_val(v).map(|c| (c, bits))
}

fn mask_for_bits(bits: u8) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn sext_bits(val: u128, bits: u8) -> i128 {
    if bits == 0 || bits >= 128 {
        val as i128
    } else {
        let sh = 128 - u32::from(bits);
        ((val << sh) as i128) >> sh
    }
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

/// Returns `true` if `op_val != 0` logically implies `target != 0`.
fn nonzero_implies_target(func: &Function, op_val: ValueId, target: ValueId) -> bool {
    if op_val == target {
        return true;
    }
    let Some(def) = def_inst_of(func, op_val) else {
        return false;
    };
    if matches!(def.op, Opcode::ZExt | Opcode::SExt | Opcode::Trunc)
        && let Some(&inner) = func.inst_raw_operands(&def).first()
    {
        return ValueId::new(inner) == target;
    }
    false
}

/// Returns `true` if taking branch edge `taken_true` on `cond` proves `target != 0`.
fn cond_proves_nonzero(
    ctx: &LowerCtx<'_>,
    mut cond: ValueId,
    mut taken_true: bool,
    target: ValueId,
) -> bool {
    let func = ctx.func;
    for _ in 0..4 {
        let Some(cdef) = def_inst_of(func, cond) else {
            return false;
        };
        if cdef.op == Opcode::Not {
            let Some(&inner) = func.inst_raw_operands(&cdef).first() else {
                return false;
            };
            cond = ValueId::new(inner);
            taken_true = !taken_true;
            continue;
        }
        if cdef.op == Opcode::Trunc {
            return taken_true
                && func
                    .inst_raw_operands(&cdef)
                    .first()
                    .is_some_and(|&s| nonzero_implies_target(func, ValueId::new(s), target));
        }
        if cdef.op != Opcode::ICmp {
            return false;
        }
        let Some(raw_pred) = ICmpPred::from_u16(cdef.aux) else {
            return false;
        };
        let cops = func.inst_raw_operands(&cdef);
        if cops.len() < 2 {
            return false;
        }
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (pred, rhs) = if nonzero_implies_target(func, cl, target) {
            (raw_pred, cr)
        } else if nonzero_implies_target(func, cr, target) {
            (swap_pred(raw_pred), cl)
        } else {
            return false;
        };
        let Some((c_raw, c_bits)) = const_int_raw(ctx, rhs) else {
            return false;
        };
        let c_u = c_raw & mask_for_bits(c_bits);
        let eff_pred = if taken_true { pred } else { invert_pred(pred) };
        return match eff_pred {
            ICmpPred::Ne => c_u == 0,
            ICmpPred::Ugt => true,
            ICmpPred::Uge => c_u >= 1,
            ICmpPred::Sgt => sext_bits(c_u, c_bits) >= 0,
            ICmpPred::Sge => sext_bits(c_u, c_bits) >= 1,
            ICmpPred::Slt => sext_bits(c_u, c_bits) <= 0,
            ICmpPred::Sle => sext_bits(c_u, c_bits) < 0,
            _ => false,
        };
    }
    false
}

/// Returns `true` if `v` is statically guaranteed non-zero at `ctx.cur_mblock`, allowing
/// baseline `bsr`/`bsf` to skip the `cmove` zero fallback and `u8`/`u16` `ctz` to skip `or 0x10000`.
pub(super) fn is_known_nonzero(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let ty = ctx.val_ty(v);
    let mask = match ty {
        TypeId::I8 => 0xFFu64,
        TypeId::I16 => 0xFFFFu64,
        TypeId::I32 => 0xFFFF_FFFFu64,
        TypeId::I64 => u64::MAX,
        _ => return false,
    };
    if let Some(c) = ctx.const_int_val(v) {
        return ((c as u64) & mask) != 0;
    }
    if let Some((_, range)) = ctx.func.value_ranges.iter().find(|&&(rv, _)| rv == v)
        && range.lo > 0
    {
        return true;
    }
    // Check dominating unique-predecessor branch guards (`if v != 0 { ctz(v) }`).
    let mut cur = ctx.cur_mblock;
    for _ in 0..8 {
        if cur == 0 {
            break;
        }
        let preds = &ctx.cfg.blocks[cur as usize].preds;
        if preds.len() == 1 {
            let pred_mb = preds[0];
            if let (Some(cur_ir), Some(pred_ir)) = (
                ctx.cfg.blocks[cur as usize].ir,
                ctx.cfg.blocks[pred_mb as usize].ir,
            ) {
                let term = ctx.func.blocks[pred_ir.index()].last_inst;
                if term.is_valid() && ctx.func.insts[term.index()].op == Opcode::Branch {
                    let bops = ctx.func.inst_raw_operands(&ctx.func.insts[term.index()]);
                    if bops.len() >= 3 {
                        let t_bb = wz_ir::BlockId::new(bops[1]);
                        let f_bb = wz_ir::BlockId::new(bops[2]);
                        if t_bb != f_bb && (cur_ir == t_bb || cur_ir == f_bb) {
                            let taken_true = cur_ir == t_bb;
                            if cond_proves_nonzero(
                                ctx,
                                ValueId::new(bops[0]),
                                taken_true,
                                v,
                            ) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if ctx.idom.is_empty() {
            break;
        }
        let next = ctx.idom[cur as usize];
        if next == cur || next == u32::MAX {
            break;
        }
        cur = next;
    }
    let meta = &ctx.func.values[v.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return false;
    }
    let def = ctx.func.insts[meta.def as usize];
    match def.op {
        Opcode::Or => {
            let ops = ctx.func.inst_raw_operands(&def);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            ctx.const_int_val(a).is_some_and(|c| ((c as u64) & mask) != 0)
                || ctx.const_int_val(b).is_some_and(|c| ((c as u64) & mask) != 0)
        }
        Opcode::Add if def.flags.contains(InstFlags::NUW) => {
            let ops = ctx.func.inst_raw_operands(&def);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            ctx.const_int_val(a).is_some_and(|c| ((c as u64) & mask) != 0)
                || ctx.const_int_val(b).is_some_and(|c| ((c as u64) & mask) != 0)
        }
        Opcode::ZExt | Opcode::SExt => {
            let ops = ctx.func.inst_raw_operands(&def);
            is_known_nonzero(ctx, ValueId::new(ops[0]))
        }
        _ => false,
    }
}

/// Checks whether `cnt` computes `Ctz(x)` (peeling `ZExt`/`Trunc` with intermediate width >= 8 bits).
fn match_ctz_of(ctx: &LowerCtx<'_>, mut cnt: ValueId, x: ValueId) -> bool {
    for _ in 0..3 {
        let Some(def) = ctx.same_block_def(cnt) else {
            return false;
        };
        let ops = ctx.func.inst_raw_operands(&def);
        match def.op {
            Opcode::Ctz if !ops.is_empty() => return ValueId::new(ops[0]) == x,
            Opcode::ZExt | Opcode::Trunc if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if ctx.val_ty(src).int_bits().unwrap_or(0) < 8
                    || ctx.val_ty(cnt).int_bits().unwrap_or(0) < 8
                {
                    return false;
                }
                cnt = src;
            }
            _ => return false,
        }
    }
    false
}

/// Lowers `x & !(1 << ctz(x))` (exact for all `x`, including `x == 0`) to `blsr dst, x` on BMI1
/// or `lea tmp, [x - 1]; and dst, tmp` on baseline x86-64, breaking the serial `bsf` dependency.
pub(super) fn try_lower_clear_lsb_ctz(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    size: GprSize,
    dst: VReg,
) -> Result<bool, CodegenError> {
    let check_pair = |x: ValueId, mask_v: ValueId| -> bool {
        let Some(not_def) = ctx.same_block_def(mask_v) else {
            return false;
        };
        if not_def.op != Opcode::Not {
            return false;
        }
        let shl_v = ValueId::new(ctx.func.inst_raw_operands(&not_def)[0]);
        let Some(shl_def) = ctx.same_block_def(shl_v) else {
            return false;
        };
        if shl_def.op != Opcode::Shl {
            return false;
        }
        let sops = ctx.func.inst_raw_operands(&shl_def);
        sops.len() >= 2
            && ctx.const_int_val(ValueId::new(sops[0])) == Some(1)
            && match_ctz_of(ctx, ValueId::new(sops[1]), x)
    };
    let x = if check_pair(lhs_v, rhs_v) {
        lhs_v
    } else if check_pair(rhs_v, lhs_v) {
        rhs_v
    } else {
        return Ok(false);
    };
    let xr = ctx.val_reg(x)?;
    if ctx.features.bmi1 {
        ctx.vcode.push_inst(
            MKind::Bmi1 {
                op: Bmi1Op::Blsr,
                size,
            },
            &[use_any(xr), def_any(dst)],
        );
    } else {
        let dec = ctx.vcode.new_vreg(RegClass::Gpr64);
        if size == GprSize::B64 {
            ctx.vcode.push_inst(
                MKind::LeaMem {
                    addr: VAddr::BaseDisp {
                        base_op: 0,
                        disp: -1,
                        seg: None,
                    },
                },
                &[use_any(xr), def_any(dec)],
            );
        } else {
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Sub,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(xr), def_tied(dec, 0)],
            );
        }
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::And,
                size,
            },
            &[use_any(xr), use_any(dec), def_tied(dst, 0)],
        );
    }
    Ok(true)
}

/// Returns `true` when `def` is an `I8`/`I16` `Opcode::And` with a constant operand,
/// which `try_lower_subword_bitwise_imm` always lowers as a 32-bit zero-extending instruction.
pub(super) fn is_subword_and_const(ctx: &LowerCtx<'_>, def: Inst) -> bool {
    if def.op != Opcode::And {
        return false;
    }
    let ops = ctx.func.inst_raw_operands(&def);
    ops.len() >= 2
        && (ctx.const_int_val(ValueId::new(ops[0])).is_some()
            || ctx.const_int_val(ValueId::new(ops[1])).is_some())
}

/// Lowers `And`/`Or`/`Xor` on `I8`/`I16` with a constant operand at 32-bit width (`and`/`or`/`xor r32, imm`)
/// using a zero-masked immediate so bits `8..63`/`16..63` stay zeroed (eliminating partial-reg stalls and
/// trailing `movzx` in UTF-8/URL/HTTP ASCII-folding loops). For `Or`/`Xor`, requires the non-constant operand
/// to already be zero-extended.
pub(super) fn try_lower_subword_bitwise_imm(
    ctx: &mut LowerCtx<'_>,
    op: Opcode,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
    dst: VReg,
) -> Result<bool, CodegenError> {
    let (mask, src_size) = match ty {
        TypeId::I8 => (0xFFu64, GprSize::B8),
        TypeId::I16 => (0xFFFFu64, GprSize::B16),
        _ => return Ok(false),
    };
    let Some((src_v, raw_c)) = ctx
        .const_int_val(rhs_v)
        .map(|c| (lhs_v, c))
        .or_else(|| ctx.const_int_val(lhs_v).map(|c| (rhs_v, c)))
    else {
        return Ok(false);
    };
    let imm_u = (raw_c as u64) & mask;
    match op {
        Opcode::And => {
            let sr = ctx.val_reg(src_v)?;
            if imm_u == 0 {
                ctx.materialize_const_into(dst, GprSize::B32, 0);
            } else if imm_u == mask {
                ctx.vcode.push_inst(
                    MKind::MovExtend {
                        src_size,
                        dst_size: GprSize::B32,
                        signed: false,
                    },
                    &[use_any(sr), def_any(dst)],
                );
            } else {
                ctx.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::And,
                        size: GprSize::B32,
                        imm: imm_u as i32,
                    },
                    &[use_any(sr), def_tied(dst, 0)],
                );
            }
            Ok(true)
        }
        Opcode::Or | Opcode::Xor => {
            if !is_subword_zero_extended(ctx, src_v, ty, 3) {
                return Ok(false);
            }
            let sr = ctx.val_reg(src_v)?;
            if imm_u == 0 {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(sr), def_any(dst)]);
            } else {
                let alu = if op == Opcode::Or {
                    AluOp::Or
                } else {
                    AluOp::Xor
                };
                ctx.vcode.push_inst(
                    MKind::AluRI {
                        op: alu,
                        size: GprSize::B32,
                        imm: imm_u as i32,
                    },
                    &[use_any(sr), def_tied(dst, 0)],
                );
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Returns `true` if the next non-constant instruction in the current block is an `ICmp`
/// comparing `inst.result` against `0` (which can reuse EFLAGS directly from `Sub`).
fn immediately_feeds_zero_icmp(ctx: &LowerCtx<'_>, inst: Inst) -> bool {
    let Some(meta) = ctx.func.value_meta(inst.result) else {
        return false;
    };
    if meta.def == u32::MAX {
        return false;
    }
    let mut cur = ctx.func.inst_links[meta.def as usize].next;
    while cur.is_valid() {
        let next = ctx.func.insts[cur.index()];
        if matches!(
            next.op,
            Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison
        ) {
            cur = ctx.func.inst_links[cur.index()].next;
            continue;
        }
        if next.op == Opcode::ICmp {
            let nops = ctx.func.inst_raw_operands(&next);
            if nops.len() >= 2 {
                let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
                if (a == inst.result && ctx.const_int_val(b) == Some(0))
                    || (b == inst.result && ctx.const_int_val(a) == Some(0))
                {
                    return true;
                }
            }
        }
        break;
    }
    false
}

/// Lowers 64-bit `Sub(lhs, imm32)` (with `imm != i32::MIN`) to non-destructive 3-operand
/// `lea dst, [lhs - imm]` when `Sub` does not immediately feed a compare-against-zero.
pub(super) fn try_lower_sub_imm_lea(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    lhs: VReg,
    rhs_v: ValueId,
    ty: TypeId,
    size: GprSize,
    dst: VReg,
) -> bool {
    if size != GprSize::B64 {
        return false;
    }
    let Some(imm) = ctx.const_imm32(rhs_v, ty) else {
        return false;
    };
    if imm == 0 {
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(lhs), def_any(dst)]);
        return true;
    }
    let Some(neg_imm) = imm.checked_neg() else {
        return false;
    };
    if immediately_feeds_zero_icmp(ctx, inst) {
        return false;
    }
    ctx.vcode.push_inst(
        MKind::LeaMem {
            addr: VAddr::BaseDisp {
                base_op: 0,
                disp: neg_imm,
                seg: None,
            },
        },
        &[use_any(lhs), def_any(dst)],
    );
    true
}

/// Returns `true` if `src_v` is already zero-extended and guaranteed to fit in `dst_ty`.
fn src_already_fits_zero_extended(ctx: &LowerCtx<'_>, src_v: ValueId, dst_ty: TypeId) -> bool {
    let Some(dst_bits) = dst_ty.int_bits() else {
        return false;
    };
    let dst_mask = if dst_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << dst_bits) - 1
    };
    let Some(def) = def_inst_of(ctx.func, src_v) else {
        return false;
    };
    let src_ty = ctx.val_ty(src_v);
    let Some(src_bits) = src_ty.int_bits() else {
        return false;
    };
    let ops = ctx.func.inst_raw_operands(&def);
    match def.op {
        Opcode::LShr if ops.len() >= 2 && matches!(src_ty, TypeId::I32 | TypeId::I64) => {
            ctx.const_int_val(ValueId::new(ops[1]))
                .is_some_and(|k| (k as u64) >= u64::from(src_bits.saturating_sub(dst_bits)))
        }
        Opcode::And if ops.len() >= 2 && matches!(src_ty, TypeId::I32 | TypeId::I64) => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            ctx.const_int_val(a)
                .or_else(|| ctx.const_int_val(b))
                .is_some_and(|c| (c as u64) <= dst_mask)
        }
        Opcode::ZExt if !ops.is_empty() => {
            ctx.val_ty(ValueId::new(ops[0]))
                .int_bits()
                .is_some_and(|in_bits| in_bits <= dst_bits)
        }
        Opcode::Ctz | Opcode::Clz | Opcode::Popcnt if src_bits <= 64 => dst_bits >= 8,
        _ => false,
    }
}

/// Returns `true` when `Trunc(src_v, dst_ty)` (`I8`/`I16`/`I32`) can lower to `MKind::Copy`
/// instead of `MovExtend`, eliminating redundant `movzx` after `shr r32, 24` and `mov r32, r32`.
pub(super) fn can_elide_trunc_to_copy(
    ctx: &LowerCtx<'_>,
    inst: Inst,
    src_v: ValueId,
    dst_ty: TypeId,
) -> bool {
    if src_already_fits_zero_extended(ctx, src_v, dst_ty) {
        return true;
    }
    if dst_ty != TypeId::I32 {
        return false;
    }
    let val = inst.result;
    let total = ctx.total_uses.get(val.index()).copied().unwrap_or(0);
    if total == 0 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(val) else {
        return false;
    };
    if meta.def == u32::MAX {
        return false;
    }
    let raw = val.raw();
    let mut seen = 0u32;
    let mut cur = ctx.func.inst_links[meta.def as usize].next;
    for _ in 0..64 {
        if cur.is_invalid() {
            break;
        }
        let u = ctx.func.insts[cur.index()];
        let uops = ctx.func.inst_raw_operands(&u);
        let occ = uops.iter().filter(|&&w| w == raw).count() as u32;
        if occ > 0 {
            let safe = match u.op {
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::Rotl
                | Opcode::Rotr
                | Opcode::Neg
                | Opcode::Not
                | Opcode::Bswap => u.result.is_valid() && ctx.val_ty(u.result) == TypeId::I32,
                Opcode::ICmp => {
                    uops.len() >= 2 && ctx.val_ty(ValueId::new(uops[0])) == TypeId::I32
                }
                Opcode::Store => uops.len() >= 2 && uops[1] == raw && uops[0] != raw,
                Opcode::Trunc => true,
                _ => false,
            };
            if !safe {
                return false;
            }
            seen += occ;
            if seen == total {
                return true;
            }
        }
        cur = ctx.func.inst_links[cur.index()].next;
    }
    false
}

/// Resolves a cross-block `AddrOfSlot` (with up to 4 chained constant `PtrOffset` displacements)
/// into `(slot, disp)` when the slot has `align <= 16`, the function has no dynamic allocas,
/// and the accumulated byte offset stays within `±16 MiB` so frame-offset addition cannot overflow.
pub(in super::super) fn resolve_slot_offset(ctx: &LowerCtx<'_>, mut ptr: ValueId) -> Option<(u32, i32)> {
    if ctx.has_dynamic_alloca {
        return None;
    }
    const MAX_FOLDED_SLOT_DISP: i32 = 16 * 1024 * 1024;
    let mut total_disp: i32 = 0;
    for _ in 0..5 {
        let def = def_inst_of(ctx.func, ptr)?;
        match def.op {
            Opcode::AddrOfSlot => {
                let slot = ctx.func.inst_raw_operands(&def)[0];
                if ctx
                    .func
                    .slots
                    .get(slot as usize)
                    .is_none_or(|s| s.align <= 16)
                {
                    return Some((slot, total_disp));
                }
                return None;
            }
            Opcode::PtrOffset => {
                let ops = ctx.func.inst_raw_operands(&def);
                let off_v = ValueId::new(ops[1]);
                let disp = ctx.const_imm32(off_v, ctx.val_ty(off_v))?;
                total_disp = total_disp.checked_add(disp)?;
                if !(-MAX_FOLDED_SLOT_DISP..=MAX_FOLDED_SLOT_DISP).contains(&total_disp) {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Resolves a direct RIP-relative non-TLS data global (plus optional constant `PtrOffset` chain)
/// into `(SymRef, SymReloc::PcRel, addend)` for `VAddr::RipSym` folding across blocks.
pub(in super::super) fn resolve_rip_sym_offset(
    ctx: &LowerCtx<'_>,
    mut ptr: ValueId,
) -> Option<(crate::enc::regs::SymRef, crate::enc::regs::SymReloc, i64)> {
    const MAX_RIP_ADDEND: i64 = 1 << 30;
    let mut total: i64 = 0;
    for _ in 0..4 {
        let def = def_inst_of(ctx.func, ptr)?;
        match def.op {
            Opcode::AddrOfGlobal => {
                if def.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                    || super::super::tls::is_tls_addr_of_global(ctx, def)
                {
                    return None;
                }
                let raw_id = *ctx.func.inst_raw_operands(&def).first()?;
                let (sym, reloc) =
                    super::super::tls::global_sym_and_reloc(ctx.mi, raw_id, false).ok()?;
                if reloc != crate::enc::regs::SymReloc::PcRel {
                    return None;
                }
                return Some((sym, reloc, total));
            }
            Opcode::PtrOffset => {
                let ops = ctx.func.inst_raw_operands(&def);
                let off_v = ValueId::new(ops[1]);
                let disp = i64::from(ctx.const_imm32(off_v, ctx.val_ty(off_v))?);
                total = total.checked_add(disp)?;
                if !(-MAX_RIP_ADDEND..=MAX_RIP_ADDEND).contains(&total) {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` when every function-wide use of `base` (`PtrOffset(inner_base, inner_off)`)
/// is a foldable memory or constant-offset `PtrOffset` address in the current block, so folding
/// `PtrOffset(base, disp)` into `[inner_base + inner_off + disp]` lets VCode DCE delete `base`.
fn all_uses_foldable_addr_in_block(ctx: &LowerCtx<'_>, base: ValueId) -> bool {
    let total = ctx.total_uses.get(base.index()).copied().unwrap_or(0);
    if total == 0 || total > 16 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(base) else {
        return false;
    };
    if meta.def == u32::MAX {
        return false;
    }
    let raw = base.raw();
    let mut seen = 0u32;
    let mut cur = ctx.func.inst_links[meta.def as usize].next;
    for _ in 0..96 {
        if cur.is_invalid() {
            break;
        }
        let u = ctx.func.insts[cur.index()];
        let uops = ctx.func.inst_raw_operands(&u);
        let occ = uops.iter().filter(|&&w| w == raw).count() as u32;
        if occ > 0 {
            let foldable = match u.op {
                Opcode::Load | Opcode::AtomicLoad => occ == 1 && uops.first() == Some(&raw),
                Opcode::Store | Opcode::AtomicStore => occ == 1 && uops.first() == Some(&raw),
                Opcode::PtrOffset => {
                    occ == 1
                        && uops.len() >= 2
                        && uops[0] == raw
                        && ctx
                            .const_imm32(ValueId::new(uops[1]), ctx.val_ty(ValueId::new(uops[1])))
                            .is_some()
                }
                _ => false,
            };
            if !foldable {
                return false;
            }
            seen += occ;
            if seen == total {
                return true;
            }
        }
        cur = ctx.func.inst_links[cur.index()].next;
    }
    seen == total
}

/// Folds `PtrOffset(PtrOffset(inner_base, inner_off: I64), disp)` into `VAddr::BaseIndexDisp`
/// (scaled power-of-2 index, odd-factor `{3,5,9}*2^k` index, or unscaled `Scale::S1` index
/// when `base`'s uses are all foldable addresses in the current block).
pub(in super::super) fn try_fold_inner_ptr_offset_addr(
    ctx: &mut LowerCtx<'_>,
    base: ValueId,
    inner_base: ValueId,
    inner_off: ValueId,
    disp: i32,
    def_bb: wz_ir::BlockId,
) -> Result<Option<(VAddr, Vec<Operand>)>, CodegenError> {
    if ctx.val_ty(inner_off) != TypeId::I64 {
        return Ok(None);
    }
    if let Some((raw_idx, scale)) = ctx.match_scaled_index_in_block(inner_off, def_bb) {
        let (idx_v, extra) =
            super::scalar_w3a::peel_scaled_index_disp(ctx, raw_idx, scale, def_bb);
        let (idx_v, total_disp) = match disp.checked_add(extra) {
            Some(td) => (idx_v, td),
            None => (raw_idx, disp),
        };
        let base_r = ctx.val_reg(inner_base)?;
        let idx_r = ctx.val_reg(idx_v)?;
        return Ok(Some((
            VAddr::BaseIndexDisp {
                base_op: 0,
                index_op: 1,
                scale,
                disp: total_disp,
                seg: None,
            },
            vec![use_any(base_r), use_any(idx_r)],
        )));
    }
    if let Some(mdef) = ctx.same_block_def(inner_off)
        && mdef.op == Opcode::Mul
    {
        let mops = ctx.func.inst_raw_operands(&mdef);
        let mlhs = ValueId::new(mops[0]);
        let mrhs = ValueId::new(mops[1]);
        let pair = ctx
            .const_int_val(mrhs)
            .map(|c| (mlhs, c))
            .or_else(|| ctx.const_int_val(mlhs).map(|c| (mrhs, c)));
        if let Some((idx_v, k)) = pair
            && k > 0
        {
            let tz = k.trailing_zeros();
            let factor = k >> tz;
            if matches!(tz, 1..=3)
                && let Some((f_u8, f_scale)) = match factor {
                    3 => Some((3u8, Scale::S2)),
                    5 => Some((5u8, Scale::S4)),
                    9 => Some((9u8, Scale::S8)),
                    _ => None,
                }
            {
                let sib_scale = match tz {
                    1 => Scale::S2,
                    2 => Scale::S4,
                    _ => Scale::S8,
                };
                let scaled_r = get_or_emit_scaled_mul(ctx, idx_v, f_u8, f_scale)?;
                let base_r = ctx.val_reg(inner_base)?;
                return Ok(Some((
                    VAddr::BaseIndexDisp {
                        base_op: 0,
                        index_op: 1,
                        scale: sib_scale,
                        disp,
                        seg: None,
                    },
                    vec![use_any(base_r), use_any(scaled_r)],
                )));
            }
        }
    }
    if all_uses_foldable_addr_in_block(ctx, base) {
        let (idx_v, extra) =
            super::scalar_w3a::peel_scaled_index_disp(ctx, inner_off, Scale::S1, def_bb);
        let (idx_v, total_disp) = match disp.checked_add(extra) {
            Some(td) => (idx_v, td),
            None => (inner_off, disp),
        };
        let base_r = ctx.val_reg(inner_base)?;
        let idx_r = ctx.val_reg(idx_v)?;
        return Ok(Some((
            VAddr::BaseIndexDisp {
                base_op: 0,
                index_op: 1,
                scale: Scale::S1,
                disp: total_disp,
                seg: None,
            },
            vec![use_any(base_r), use_any(idx_r)],
        )));
    }
    Ok(None)
}

/// Folds `Not(a) & 1` -> `Xor(a, 1)` when `a` is provably `0` or `1` (eliminating `not; and 1`).
pub(super) fn try_lower_not_and_one(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    size: GprSize,
    dst: VReg,
) -> Result<bool, CodegenError> {
    let not_operand = if ctx.const_int_val(rhs_v) == Some(1) {
        Some(lhs_v)
    } else if ctx.const_int_val(lhs_v) == Some(1) {
        Some(rhs_v)
    } else {
        None
    };
    let Some(nv) = not_operand else {
        return Ok(false);
    };
    let Some(ndef) = def_inst_of(ctx.func, nv) else {
        return Ok(false);
    };
    if ndef.op != Opcode::Not {
        return Ok(false);
    }
    let a = ValueId::new(ctx.func.inst_raw_operands(&ndef)[0]);
    let is_bool_01 = ctx.val_ty(a) == TypeId::I1
        || def_inst_of(ctx.func, a).is_some_and(|ad| match ad.op {
            Opcode::ICmp | Opcode::FCmp => true,
            Opcode::ZExt => {
                let zops = ctx.func.inst_raw_operands(&ad);
                !zops.is_empty() && ctx.val_ty(ValueId::new(zops[0])) == TypeId::I1
            }
            Opcode::And => {
                let aops = ctx.func.inst_raw_operands(&ad);
                aops.len() >= 2
                    && (ctx.const_int_val(ValueId::new(aops[0])) == Some(1)
                        || ctx.const_int_val(ValueId::new(aops[1])) == Some(1))
            }
            _ => false,
        });
    if !is_bool_01 {
        return Ok(false);
    }
    let ar = ctx.val_reg(a)?;
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::Xor,
            size,
            imm: 1,
        },
        &[use_any(ar), def_tied(dst, 0)],
    );
    Ok(true)
}

/// Lowers `MulOverflow(x, const)` for constants `0`, `1`, `2` (signed & unsigned), and unsigned
/// powers of two `2^k` (`k >= 2`) without `mul`/`imul` or fixed `rax`/`rdx` register clobbers.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_lower_pow2_mul_overflow(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    size: GprSize,
    signed: bool,
    res_val: VReg,
    ovf_val: VReg,
    result_val: ValueId,
) -> Result<bool, CodegenError> {
    let bits = match size {
        GprSize::B32 => 32u32,
        GprSize::B64 => 64u32,
        _ => return Ok(false),
    };
    let Some((x_v, raw_c)) = ctx
        .const_int_val(rhs_v)
        .map(|c| (lhs_v, c))
        .or_else(|| ctx.const_int_val(lhs_v).map(|c| (rhs_v, c)))
    else {
        return Ok(false);
    };
    let mask = if bits == 64 { u64::MAX } else { u64::from(u32::MAX) };
    let c = (raw_c as u64) & mask;
    if c == 0 {
        ctx.materialize_const_into(res_val, GprSize::B32, 0);
        ctx.materialize_const_into(ovf_val, GprSize::B32, 0);
        return Ok(true);
    }
    if c == 1 {
        let xr = ctx.val_reg(x_v)?;
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(xr), def_any(res_val)]);
        ctx.materialize_const_into(ovf_val, GprSize::B32, 0);
        return Ok(true);
    }
    if c == 2 {
        let xr = ctx.val_reg(x_v)?;
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size,
            },
            &[use_any(xr), use_any(xr), def_tied(res_val, 0)],
        );
        let cc = if signed { Cc::O } else { Cc::B };
        ctx.vcode
            .push_inst(MKind::SetCc { cc }, &[def_any(ovf_val)]);
        ctx.live_overflow_flags = Some((result_val, cc));
        return Ok(true);
    }
    if signed || !c.is_power_of_two() {
        return Ok(false);
    }
    let k = c.trailing_zeros();
    if k >= bits {
        return Ok(false);
    }
    let xr = ctx.val_reg(x_v)?;
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::Shl,
            size,
            imm: k as i32,
        },
        &[use_any(xr), def_tied(res_val, 0)],
    );
    let rem = bits - k;
    let cc = if rem <= 31 {
        let max_ok = ((1u64 << rem) - 1) as i32;
        ctx.vcode.push_inst(
            MKind::Cmp {
                size,
                imm: Some(max_ok),
            },
            &[use_any(xr)],
        );
        Cc::A
    } else {
        let hi = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Shr,
                size: GprSize::B64,
                imm: rem as i32,
            },
            &[use_any(xr), def_tied(hi, 0)],
        );
        Cc::Ne
    };
    ctx.vcode
        .push_inst(MKind::SetCc { cc }, &[def_any(ovf_val)]);
    ctx.live_overflow_flags = Some((result_val, cc));
    Ok(true)
}

/// Folds cross-block constant displacement chains `PtrOffset(PtrOffset(inner_base, d1), d2)`
/// into `[inner_base + (d1 + d2)]` when the sum fits in `disp32` without bloating multi-use disp8.
pub(in super::super) fn try_fold_cross_block_ptr_offset_disp(
    ctx: &mut LowerCtx<'_>,
    base: ValueId,
    disp: i32,
) -> Result<Option<(VAddr, Vec<Operand>)>, CodegenError> {
    let Some(bdef) = def_inst_of(ctx.func, base) else {
        return Ok(None);
    };
    if bdef.op != Opcode::PtrOffset {
        return Ok(None);
    }
    let bops = ctx.func.inst_raw_operands(&bdef);
    let inner_base = ValueId::new(bops[0]);
    let inner_off = ValueId::new(bops[1]);
    let Some(d1) = ctx.const_imm32(inner_off, ctx.val_ty(inner_off)) else {
        return Ok(None);
    };
    let Some(total_disp) = d1.checked_add(disp) else {
        return Ok(None);
    };
    // Never fold across blocks past a `Phi` induction-variable update (`base = PtrOffset(phi, step)`)
    // or reach into a deeper loop from an outer/exit block: doing so extends `inner_base`'s live range
    // past `base`, destroying backedge Phi coalescing and injecting extra copies inside the hot loop.
    if let Some(bm) = ctx.func.value_meta(base)
        && !bm.flags.contains(ValueFlags::IS_PARAM)
        && let Some(link) = ctx.func.inst_links.get(bm.def as usize)
        && link.block != ctx.cur_ir_bb
    {
        if def_inst_of(ctx.func, inner_base).is_some_and(|d| d.op == Opcode::Phi) {
            return Ok(None);
        }
        let b_depth = ctx
            .cfg
            .map_block(link.block)
            .and_then(|mb| ctx.cfg.blocks.get(mb as usize))
            .map_or(0, |b| b.loop_depth);
        let cur_depth = ctx
            .cfg
            .blocks
            .get(ctx.cur_mblock as usize)
            .map_or(0, |b| b.loop_depth);
        if b_depth > cur_depth {
            return Ok(None);
        }
    }
    // Avoid widening multiple compact `disp8` accesses off a shared base into `disp32` encodings.
    if !(-128..=127).contains(&total_disp)
        && (-128..=127).contains(&disp)
        && ctx.total_uses.get(base.index()).copied().unwrap_or(0) > 2
    {
        return Ok(None);
    }
    let base_r = ctx.val_reg(inner_base)?;
    Ok(Some((
        VAddr::BaseDisp {
            base_op: 0,
            disp: total_disp,
            seg: None,
        },
        vec![use_any(base_r)],
    )))
}

/// Swaps `ICmp(pred, imm32, rhs)` -> `ICmp(swapped, rhs, imm32)` when profitable.
/// Skips the swap when `inst` feeds a fused same-block `Select` that also uses `lhs_v` as an
/// arm (e.g. `max(0, x)` = `Select(ICmp(Sgt, 0, x), 0, x)`): `cmov` requires `lhs_v` in a
/// register anyway, so keeping `cmp reg(0), x; cmovg x, reg(0)` preserves 2 loop uses
/// (preventing regalloc eviction) and lets `0` use 3-byte `xor` before `cmp` instead of
/// 6-byte `mov reg, 0` under live flags.
pub(super) fn maybe_swap_icmp_const_lhs(
    ctx: &LowerCtx<'_>,
    inst: Inst,
    ty: TypeId,
    lhs_v: &mut ValueId,
    rhs_v: &mut ValueId,
    pred: &mut ICmpPred,
) {
    if ctx.const_imm32(*rhs_v, ty).is_some() || ctx.const_imm32(*lhs_v, ty).is_none() {
        return;
    }
    if ctx.fused_select_conds.contains(&inst.result) {
        for iid in ctx.func.block_insts(ctx.cur_ir_bb) {
            let si = ctx.func.insts[iid.index()];
            if si.op == Opcode::Select {
                let sops = ctx.func.inst_raw_operands(&si);
                if sops.len() >= 3
                    && ValueId::new(sops[0]) == inst.result
                    && (ValueId::new(sops[1]) == *lhs_v || ValueId::new(sops[2]) == *lhs_v)
                {
                    return;
                }
            }
        }
    }
    std::mem::swap(lhs_v, rhs_v);
    *pred = match *pred {
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        other => other,
    };
}

/// Returns `true` when `v` (`I32`) is guaranteed already zero-extended in bits `32..63`,
/// recursing up to `depth` through `Phi` (ignoring self-backedges) and `Select`.
pub(super) fn producer_i32_zero_extended(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    let Some(def) = def_inst_of(ctx.func, v) else {
        return false;
    };
    if matches!(
        def.op,
        Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::VecExtractLane
            | Opcode::VecMovemask
            | Opcode::Popcnt
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ZExt
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::UDiv
            | Opcode::SDiv
            | Opcode::URem
            | Opcode::SRem
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Rotl
            | Opcode::Rotr
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Bswap
            | Opcode::BitRev
    ) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match def.op {
        Opcode::Phi => {
            let incs = ctx.func.phi_incomings(&def);
            !incs.is_empty()
                && incs
                    .iter()
                    .all(|&(_, in_v)| in_v == v || producer_i32_zero_extended(ctx, in_v, depth - 1))
        }
        Opcode::Select => {
            let ops = ctx.func.inst_raw_operands(&def);
            ops.len() >= 3
                && producer_i32_zero_extended(ctx, ValueId::new(ops[1]), depth - 1)
                && producer_i32_zero_extended(ctx, ValueId::new(ops[2]), depth - 1)
        }
        _ => false,
    }
}

/// Lowers `Store(addr, const_int)` directly to `MKind::StoreImm` (`mov [mem], imm`) when the
/// immediate fits in a sign-extended `imm32` and won't bloat repeated zero-init chains.
pub(super) fn try_lower_store_imm(
    ctx: &mut LowerCtx<'_>,
    val_v: ValueId,
    ty: TypeId,
    addr: VAddr,
    addr_ops: &[Operand],
) -> bool {
    let size = match ty {
        TypeId::I1 | TypeId::I8 => GprSize::B8,
        TypeId::I16 => GprSize::B16,
        TypeId::I32 => GprSize::B32,
        TypeId::I64 | TypeId::PTR => GprSize::B64,
        _ => return false,
    };
    let Some(imm) = ctx.const_imm32(val_v, ty) else {
        return false;
    };
    let uses = ctx.total_uses.get(val_v.index()).copied().unwrap_or(0);
    // Byte immediate stores (`mov byte [m], imm`, 3-4B) always beat `xor/mov reg + store`.
    // For wider zero stores, avoid bloating adjacent memset-like store chains (3+ stores of the
    // same constant within a bounded window in the current block share one `xor r, r` register).
    if size != GprSize::B8 && uses > 2 {
        let raw = val_v.raw();
        let mut nearby_stores = 0u32;
        let mut cur = ctx.func.blocks[ctx.cur_ir_bb.index()].first_inst;
        for _ in 0..48 {
            if cur.is_invalid() {
                break;
            }
            let u = ctx.func.insts[cur.index()];
            if u.op == Opcode::Store {
                let uops = ctx.func.inst_raw_operands(&u);
                if uops.len() >= 2 && uops[1] == raw {
                    nearby_stores += 1;
                    if (imm == 0 && nearby_stores >= 3) || (imm != 0 && nearby_stores >= 4) {
                        return false;
                    }
                }
            }
            cur = ctx.func.inst_links[cur.index()].next;
        }
    }
    ctx.vcode
        .push_inst(MKind::StoreImm { size, addr, imm }, addr_ops);
    true
}

/// Returns `true` if `v` (`I8` or `I16`) is already zero-extended in its 32/64-bit register
/// (recursing up to `depth` through reg-reg `And`/`Or`/`Xor` that we promote to 32-bit).
pub(super) fn is_subword_zero_extended(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    ty: TypeId,
    depth: u8,
) -> bool {
    if !matches!(ty, TypeId::I8 | TypeId::I16) {
        return false;
    }
    let Some(def) = def_inst_of(ctx.func, v) else {
        return false;
    };
    if matches!(
        def.op,
        Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::VecExtractLane
            | Opcode::VecMovemask
            | Opcode::Popcnt
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::ConstInt
            | Opcode::ConstZero
    ) || is_subword_and_const(ctx, def)
    {
        return true;
    }
    if depth > 0 {
        match def.op {
            Opcode::And | Opcode::Or | Opcode::Xor => {
                let ops = ctx.func.inst_raw_operands(&def);
                if ops.len() >= 2 {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    let a_const = ctx.const_int_val(a).is_some();
                    let b_const = ctx.const_int_val(b).is_some();
                    if !a_const && !b_const {
                        if is_subword_zero_extended(ctx, a, ty, depth - 1)
                            && is_subword_zero_extended(ctx, b, ty, depth - 1)
                        {
                            return true;
                        }
                    } else if matches!(def.op, Opcode::Or | Opcode::Xor) && (a_const ^ b_const) {
                        let src = if a_const { b } else { a };
                        if is_subword_zero_extended(ctx, src, ty, depth - 1) {
                            return true;
                        }
                    }
                }
            }
            Opcode::Phi => {
                let incs = ctx.func.phi_incomings(&def);
                if !incs.is_empty()
                    && incs
                        .iter()
                        .all(|&(_, in_v)| in_v == v || is_subword_zero_extended(ctx, in_v, ty, depth - 1))
                {
                    return true;
                }
            }
            Opcode::Select => {
                let ops = ctx.func.inst_raw_operands(&def);
                if ops.len() >= 3
                    && is_subword_zero_extended(ctx, ValueId::new(ops[1]), ty, depth - 1)
                    && is_subword_zero_extended(ctx, ValueId::new(ops[2]), ty, depth - 1)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` when reg-reg `And`/`Or`/`Xor` on `I8`/`I16` has both operands already
/// zero-extended, so emitting 32-bit `and`/`or`/`xor r32, r32` drops the `0x66`/byte prefix,
/// avoids partial-register stalls, and preserves zero-extension in bits 8..63 / 16..63.
pub(super) fn is_zext_subword_bitwise(
    ctx: &LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
) -> bool {
    matches!(ty, TypeId::I8 | TypeId::I16)
        && ctx.const_int_val(lhs_v).is_none()
        && ctx.const_int_val(rhs_v).is_none()
        && is_subword_zero_extended(ctx, lhs_v, ty, 3)
        && is_subword_zero_extended(ctx, rhs_v, ty, 3)
}

#[cfg(test)]
mod tests {
    use wz_ir::{FunctionBuilder, ICmpPred, InstFlags, Module, Opcode, Signature, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::enc::regs::{Cc, GprSize};
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{AluOp, MKind, UnaryOp};

    fn compile_vcode(m: &Module) -> crate::vcode::VCode {
        let mi = ModuleInfo::new(m, vec![crate::SymRef(0)], vec![], vec![], 1);
        let f = m.defined_func(wz_ir::FuncId::new(0)).unwrap();
        lower_function(&mi, f).expect("lower_function").vcode
    }

    #[test]
    fn add_overflow_branch_elides_setcc_and_test() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        let fid = m.define_function("checked_add", sig, Some(wz_ir::FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let (a, b_v) = (f.params[0], f.params[1]);
        let entry = f.create_block();
        let ok = f.create_block();
        let ovf_bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let pair = b.int_overflow(Opcode::AddOverflow, false, a, b_v);
        let sum = b.extract_result(pair, 0);
        let ovf = b.extract_result(pair, 1);
        b.branch(ovf, ovf_bb, ok);
        b.switch_to_block(ok);
        b.ret(&[sum]);
        b.switch_to_block(ovf_bb);
        let z = b.const_int(TypeId::I64, 0);
        b.ret(&[z]);

        let vc = compile_vcode(&m);
        assert!(
            !vc.insts.iter().any(|i| matches!(i.kind, MKind::SetCc { .. } | MKind::SetCc8 { .. } | MKind::Test { .. })),
            "AddOverflow -> Branch must reuse CF directly without SetCc/Test: {:?}",
            vc.insts
        );
        assert!(
            vc.insts.iter().any(|i| matches!(i.kind, MKind::Jcc { cc: Cc::B, .. })),
            "expected direct Jcc(Cc::B): {:?}",
            vc.insts
        );
    }

    #[test]
    fn dominating_nonzero_guard_elides_ctz_cmov_and_u16_or_0x10000() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let fid = m.define_function("guarded_ctz", sig, Some(wz_ir::FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let x = f.params[0];
        let entry = f.create_block();
        let nz = f.create_block();
        let zero_bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let z = b.const_int(TypeId::I64, 0);
        let cond = b.icmp(ICmpPred::Ne, x, z);
        b.branch(cond, nz, zero_bb);
        b.switch_to_block(nz);
        let tz = b.unop(Opcode::Ctz, InstFlags::NONE, x);
        b.ret(&[tz]);
        b.switch_to_block(zero_bb);
        b.ret(&[z]);

        let vc = compile_vcode(&m);
        assert!(
            vc.insts.iter().any(|i| matches!(i.kind, MKind::UnaryR { op: UnaryOp::Bsf, .. })),
            "expected baseline bsf: {:?}",
            vc.insts
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(i.kind, MKind::CmovCc { .. })),
            "dominating nonzero branch must elide bsf cmove fallback: {:?}",
            vc.insts
        );
    }

    #[test]
    fn clear_lsb_ctz_lowers_without_shift_not() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let fid = m.define_function("clear_lsb", sig, Some(wz_ir::FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let x = f.params[0];
        let bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let ctz = b.unop(Opcode::Ctz, InstFlags::NONE, x);
        let one = b.const_int(TypeId::I64, 1);
        let sh = b.binop(Opcode::Shl, InstFlags::NONE, one, ctz);
        let inv = b.unop(Opcode::Not, InstFlags::NONE, sh);
        let res = b.binop(Opcode::And, InstFlags::NONE, x, inv);
        b.ret(&[res]);

        let vc = compile_vcode(&m);
        assert!(
            !vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRR { op: AluOp::Shl, .. } | MKind::UnaryR { op: UnaryOp::Not, .. }
            )),
            "x & !(1 << ctz(x)) must not emit shl/not: {:?}",
            vc.insts
        );
    }

    #[test]
    fn subword_and_const_zero_extends_without_movzx() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I32], CallingConv::Win64);
        let fid = m.define_function("utf8_cont", sig, Some(wz_ir::FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let x = f.params[0];
        let bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let m3f = b.const_int(TypeId::I8, 0x3f);
        let masked = b.binop(Opcode::And, InstFlags::NONE, x, m3f);
        let ext = b.cast(Opcode::ZExt, masked, TypeId::I32);
        b.ret(&[ext]);

        let vc = compile_vcode(&m);
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI { op: AluOp::And, size: GprSize::B32, imm: 0x3f }
            )),
            "expected 32-bit and r32, 0x3f: {:?}",
            vc.insts
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(i.kind, MKind::MovExtend { .. })),
            "ZExt(And(i8, 0x3f)) must not emit MovExtend: {:?}",
            vc.insts
        );
    }
}
