//! x86-64 `VecMovemask` MSB-peeling, scalar-XOR mask inversion, and hardware
//! `ptest`/`vptest` (`MKind::VecTestZero`) instruction selection.
//!
//! 1. **MSB peel (`VecMovemask(ICmp(Slt, x, 0))` / `ICmp(Sgt, 0, x)`):**
//!    Hardware `(v)pmovmskb` / `(v)movmskps` / `(v)movmskpd` (`lane != I16`) read only
//!    each lane's sign bit, so a preceding signed `< 0` compare against zero is redundant.
//! 2. **Scalar-XOR inversion (`VecMovemask(Not(v))` / `VecMovemask(ICmp(Ne, a, b))`):**
//!    Replaces vector `pcmpeqd xmm15 + pxor xmm15` (which also forces a Win64 callee-save
//!    of `xmm15`) with `VecMovemask(v/Eq)` followed by 32-bit `xorl $ALL_LANES` / `notl`
//!    (preserving 64-bit zero-extension).
//! 3. **Hardware `ptest`/`vptest` (`MKind::VecTestZero`):**
//!    - Case A: `VecMovemask(ICmp(Eq, x, 0)) == ALL_LANES` or `VecMovemask(ICmp(Ne, x, 0)) == 0`
//!      (peeling single-use `And(a, b)` into `(v)ptest a, b`, else `(v)ptest x, x`).
//!    - Case B: `VecMovemask(And(m1, m2)) == 0` where `m1, m2` are provably all-bits lane masks
//!      and `And` is single-use -> `(v)ptest m1, m2`.

use wz_ir::{ICmpPred, Inst, InstId, LaneType, Opcode, TypeId, ValueId};
use wz_regalloc::RegClass;

use crate::CodegenError;
use crate::enc::regs::{Cc, GprSize, VecWidth};
use crate::vcode::{AluOp, MKind, UnaryOp, VecCmpPred, def_any, def_tied, use_any};

use super::super::LowerCtx;
use super::super::simd_zext::{def_inst_any_block, uniform_const_vec_lane};
use super::{vec_binop_def, vec_type_info};

#[inline]
fn single_use_same_block(ctx: &LowerCtx<'_>, v: ValueId) -> Option<Inst> {
    if ctx.total_uses.get(v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    ctx.same_block_def(v)
}

#[inline]
fn lane_all_ones_mask(lane: LaneType) -> Option<u64> {
    match lane {
        LaneType::I8 => Some(0xFF),
        LaneType::I16 => Some(0xFFFF),
        LaneType::I32 => Some(0xFFFF_FFFF),
        LaneType::I64 => Some(u64::MAX),
        _ => None,
    }
}

#[inline]
fn is_vec_zero(ctx: &LowerCtx<'_>, v: ValueId, lane: LaneType) -> bool {
    uniform_const_vec_lane(ctx, v, lane) == Some(0)
}

#[inline]
fn is_vec_all_ones(ctx: &LowerCtx<'_>, v: ValueId, lane: LaneType) -> bool {
    lane_all_ones_mask(lane).is_some_and(|m| uniform_const_vec_lane(ctx, v, lane) == Some(m))
}

#[inline]
fn vec_all_lanes_bitmask(width: VecWidth, lane: LaneType) -> Option<(u32, u64)> {
    if width == VecWidth::V512 || lane == LaneType::I16 || lane == LaneType::F16 {
        return None;
    }
    let n_lanes = width.bytes() / lane.bytes();
    if n_lanes == 0 || n_lanes > 32 {
        return None;
    }
    let mask = if n_lanes == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << n_lanes) - 1
    };
    Some((n_lanes, mask))
}

/// Peels `ICmp(Slt, x, 0)` or `ICmp(Sgt, 0, x)` for any integer vector `x` whose lane MSB
/// directly determines the compare result. Returns `(inner_x, optional_zero_operand)`.
fn peel_signed_lt_zero(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    expected_ty: TypeId,
    lane: LaneType,
) -> Option<(ValueId, ValueId)> {
    if !lane.is_int() || lane == LaneType::I16 {
        return None;
    }
    let def = def_inst_any_block(ctx, v)?;
    if def.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(def.aux)?;
    let ops = ctx.func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if ctx.val_ty(a) != expected_ty || ctx.val_ty(b) != expected_ty {
        return None;
    }
    match pred {
        ICmpPred::Slt if is_vec_zero(ctx, b, lane) && !ctx.fused_select_conds.contains(&a) => {
            Some((a, b))
        }
        ICmpPred::Sgt if is_vec_zero(ctx, a, lane) && !ctx.fused_select_conds.contains(&b) => {
            Some((b, a))
        }
        _ => None,
    }
}

/// Returns `true` iff every lane of `v` is provably all-0s or all-1s (`0x00..` / `0xFF..`).
fn is_all_bits_vec_mask(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    expected_ty: TypeId,
    lane: LaneType,
    depth: u8,
) -> bool {
    if depth > 6 || ctx.val_ty(v) != expected_ty {
        return false;
    }
    let Some(def) = def_inst_any_block(ctx, v) else {
        return false;
    };
    let ops = ctx.func.inst_raw_operands(&def);
    match def.op {
        Opcode::ICmp | Opcode::FCmp | Opcode::ConstZero => true,
        Opcode::ConstVec | Opcode::VecSplat => {
            is_vec_zero(ctx, v, lane) || is_vec_all_ones(ctx, v, lane)
        }
        Opcode::Not if !ops.is_empty() => {
            is_all_bits_vec_mask(ctx, ValueId::new(ops[0]), expected_ty, lane, depth + 1)
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            is_all_bits_vec_mask(ctx, ValueId::new(ops[0]), expected_ty, lane, depth + 1)
                && is_all_bits_vec_mask(ctx, ValueId::new(ops[1]), expected_ty, lane, depth + 1)
        }
        Opcode::VecSelect if ops.len() >= 3 => {
            is_all_bits_vec_mask(ctx, ValueId::new(ops[1]), expected_ty, lane, depth + 1)
                && is_all_bits_vec_mask(ctx, ValueId::new(ops[2]), expected_ty, lane, depth + 1)
        }
        _ => false,
    }
}

/// Matched `VecTestZero` lowering for a scalar `ICmp(Eq | Ne, mm, imm)`.
pub(super) struct VecTestZeroMatch {
    pub width: VecWidth,
    pub a: ValueId,
    pub b: ValueId,
    /// `Cc::E` when `ZF == 1` (`(a & b) == 0`) means the IR `ICmp` is true; else `Cc::Ne`.
    pub cc: Cc,
    /// Single-use same-block intermediate values made dead by fusing into `(v)ptest`.
    pub fused: [ValueId; 8],
    pub fused_len: usize,
}

#[inline]
fn peel_same_width_vec_bitcast(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    width: VecWidth,
) -> Option<(ValueId, bool)> {
    let def = def_inst_any_block(ctx, v)?;
    if def.op != Opcode::Bitcast {
        return None;
    }
    let src = ValueId::new(*ctx.func.inst_raw_operands(&def).first()?);
    let same_w = ctx
        .val_ty(src)
        .vec_info()
        .is_some_and(|(w, _, _)| w.bytes() == width.bytes());
    if !same_w || ctx.fused_select_conds.contains(&src) {
        return None;
    }
    Some((src, single_use_same_block(ctx, v).is_some()))
}

impl VecTestZeroMatch {
    fn push_fused(&mut self, v: ValueId) {
        if self.fused_len < self.fused.len() && !self.fused[..self.fused_len].contains(&v) {
            self.fused[self.fused_len] = v;
            self.fused_len += 1;
        }
    }
}

/// Attempts to match a scalar `ICmp(Eq | Ne, lhs, rhs)` on a single-use same-block
/// `VecMovemask` into a single hardware `(v)ptest a, b` (`MKind::VecTestZero`).
pub(super) fn match_vec_test_zero(
    ctx: &LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
    pred: ICmpPred,
) -> Option<VecTestZeroMatch> {
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let bits = ty.int_bits()?;
    if bits > 64 {
        return None;
    }
    let ty_mask: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };

    let (val_v, imm_raw) = if let Some(c) = ctx.const_int_val(rhs_v) {
        (lhs_v, c & ty_mask)
    } else {
        let c = ctx.const_int_val(lhs_v)?;
        (rhs_v, c & ty_mask)
    };

    // Optionally peel a single-use same-block `ZExt(mm, ty)`.
    let mut zext_v = None;
    let mm_v = if let Some(zdef) = single_use_same_block(ctx, val_v)
        && zdef.op == Opcode::ZExt
        && let Some(&src_raw) = ctx.func.inst_raw_operands(&zdef).first()
    {
        zext_v = Some(val_v);
        ValueId::new(src_raw)
    } else {
        val_v
    };

    let mm_def = single_use_same_block(ctx, mm_v)?;
    if mm_def.op != Opcode::VecMovemask {
        return None;
    }
    let src_v = ValueId::new(*ctx.func.inst_raw_operands(&mm_def).first()?);
    let vec_ty = ctx.val_ty(src_v);
    let (width, lane, _) = vec_type_info(vec_ty, ctx.features, true).ok()?;
    let supported = match width {
        VecWidth::V128 => ctx.features.sse41 || ctx.features.supports_avx(),
        VecWidth::V256 => ctx.features.supports_avx(),
        VecWidth::V512 => false,
    };
    if !supported {
        return None;
    }
    let (_, all_lanes_mask) = vec_all_lanes_bitmask(width, lane)?;

    // Peel optional `ICmp(Slt, inner, 0)` / `ICmp(Sgt, 0, inner)` inside `VecMovemask`.
    let mut peeled_slt: Option<(ValueId, ValueId)> = None;
    let core_v = if let Some((inner, z_op)) = peel_signed_lt_zero(ctx, src_v, vec_ty, lane) {
        if single_use_same_block(ctx, src_v).is_some() {
            peeled_slt = Some((src_v, z_op));
        }
        inner
    } else {
        src_v
    };

    let core_def = single_use_same_block(ctx, core_v)?;
    let cops = ctx.func.inst_raw_operands(&core_def);
    if cops.len() < 2 {
        return None;
    }
    let (c0, c1) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    type MatchedZero = (ValueId, ValueId, bool, Option<ValueId>, Option<ValueId>);
    let mut out: Option<MatchedZero> = None;
    let mut extra_dead: [ValueId; 2] = [ValueId::INVALID; 2];
    let mut extra_dead_len = 0usize;

    // Case A: `VecMovemask(ICmp(Eq, x, 0)) == all_lanes` or `VecMovemask(ICmp(Ne, x, 0)) == 0`.
    if core_def.op == Opcode::ICmp && ctx.val_ty(c0) == vec_ty && ctx.val_ty(c1) == vec_ty {
        let cpred = ICmpPred::from_u16(core_def.aux)?;
        let zero_pair = if is_vec_zero(ctx, c1, lane) {
            Some((c0, c1))
        } else if is_vec_zero(ctx, c0, lane) {
            Some((c1, c0))
        } else {
            None
        };
        if let Some((raw_x, z_op)) = zero_pair {
            let zf_means_eq = match cpred {
                ICmpPred::Eq if imm_raw == u128::from(all_lanes_mask) => Some(true),
                ICmpPred::Ne if imm_raw == 0 => Some(true),
                _ => None,
            };
            if let Some(zf_is_eq) = zf_means_eq {
                // `(v)ptest` operates on raw 128/256 bits, so peel same-width vector `Bitcast`
                // (e.g. `__m256i` `V256_I64 -> V256_I8`) to avoid an extra `vmovdqa` copy.
                let x = if let Some((inner, dead)) = peel_same_width_vec_bitcast(ctx, raw_x, width)
                {
                    if dead {
                        extra_dead[extra_dead_len] = raw_x;
                        extra_dead_len += 1;
                    }
                    inner
                } else {
                    raw_x
                };
                // Peel single-use same-block `And(a, b)` into `(v)ptest a, b`, unless its inputs
                // were already fused into `x` (e.g., `VecLoadZext`).
                if let Some(and_def) = single_use_same_block(ctx, x)
                    && and_def.op == Opcode::And
                    && let aops = ctx.func.inst_raw_operands(&and_def)
                    && aops.len() >= 2
                {
                    let (a, b) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                    let a_ok = ctx.val_ty(a).vec_info().is_some_and(|(w, ..)| w.bytes() == width.bytes());
                    let b_ok = ctx.val_ty(b).vec_info().is_some_and(|(w, ..)| w.bytes() == width.bytes());
                    if a_ok
                        && b_ok
                        && !ctx.fused_select_conds.contains(&a)
                        && !ctx.fused_select_conds.contains(&b)
                    {
                        out = Some((a, b, zf_is_eq, Some(x), Some(z_op)));
                    }
                }
                if out.is_none() && !ctx.fused_select_conds.contains(&x) {
                    out = Some((x, x, zf_is_eq, None, Some(z_op)));
                }
            }
        }
    }

    // Case B: `VecMovemask(And(m1, m2)) == 0` where `m1, m2` are provably all-bits lane masks.
    if out.is_none()
        && core_def.op == Opcode::And
        && imm_raw == 0
        && !ctx.fused_select_conds.contains(&c0)
        && !ctx.fused_select_conds.contains(&c1)
        && is_all_bits_vec_mask(ctx, c0, vec_ty, lane, 0)
        && is_all_bits_vec_mask(ctx, c1, vec_ty, lane, 0)
    {
        out = Some((c0, c1, true, None, None));
    }

    let (a, b, zf_is_eq, fused_and, core_zero) = out?;
    let want_zf_one = if pred == ICmpPred::Eq { zf_is_eq } else { !zf_is_eq };
    let cc = if want_zf_one { Cc::E } else { Cc::Ne };

    let mut m = VecTestZeroMatch {
        width,
        a,
        b,
        cc,
        fused: [ValueId::INVALID; 8],
        fused_len: 0,
    };
    if let Some(zv) = zext_v {
        m.push_fused(zv);
    }
    m.push_fused(mm_v);
    if let Some((slt_v, _)) = peeled_slt {
        m.push_fused(slt_v);
    }
    m.push_fused(core_v);
    for &ed in &extra_dead[..extra_dead_len] {
        m.push_fused(ed);
    }
    if let Some(and_v) = fused_and {
        m.push_fused(and_v);
    }
    // Also mark dead same-block zero constant if all its uses were in the fused compares.
    let slt_zero = peeled_slt.map(|(_, z)| z);
    match (slt_zero, core_zero) {
        (Some(z1), Some(z2)) if z1 == z2 => {
            if ctx.total_uses.get(z1.index()).copied().unwrap_or(0) == 2
                && ctx.same_block_def(z1).is_some()
            {
                m.push_fused(z1);
            }
        }
        (z1, z2) => {
            for z in [z1, z2].into_iter().flatten() {
                if single_use_same_block(ctx, z).is_some() {
                    m.push_fused(z);
                }
            }
        }
    }
    Some(m)
}

/// Emits `MKind::VecTestZero { width }` for a matched `VecMovemask` zero/all-lanes test.
pub(in super::super) fn try_emit_vec_test_zero_flags(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
    pred: ICmpPred,
) -> Result<Option<Cc>, CodegenError> {
    let Some(m) = match_vec_test_zero(ctx, lhs_v, rhs_v, ty, pred) else {
        return Ok(None);
    };
    let va = ctx.val_reg(m.a)?;
    let vb = ctx.val_reg(m.b)?;
    ctx.vcode
        .push_inst(MKind::VecTestZero { width: m.width }, &[use_any(va), use_any(vb)]);
    Ok(Some(m.cc))
}

enum MovemaskPlan {
    Direct {
        src: ValueId,
        width: VecWidth,
        lane: LaneType,
    },
    Invert {
        src: ValueId,
        width: VecWidth,
        lane: LaneType,
        n_lanes: u32,
        all_lanes_mask: u64,
    },
    CmpEqInvert {
        lhs: ValueId,
        rhs: ValueId,
        width: VecWidth,
        lane: LaneType,
        n_lanes: u32,
        all_lanes_mask: u64,
    },
}

fn plan_vec_movemask(
    ctx: &LowerCtx<'_>,
    inst: Inst,
) -> Result<(MovemaskPlan, [ValueId; 4], usize), CodegenError> {
    let orig_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let vec_ty = ctx.val_ty(orig_v);
    let (width, lane, _) = vec_type_info(vec_ty, ctx.features, true)?;
    let mut dead = [ValueId::INVALID; 4];
    let mut dead_len = 0usize;
    let mut push_dead = |v: ValueId| {
        if dead_len < dead.len() && !dead[..dead_len].contains(&v) {
            dead[dead_len] = v;
            dead_len += 1;
        }
    };

    // 1. Peel `ICmp(Slt, x, 0)` / `ICmp(Sgt, 0, x)` for non-I16 lanes.
    let v = if let Some((inner, z_op)) = peel_signed_lt_zero(ctx, orig_v, vec_ty, lane) {
        if single_use_same_block(ctx, orig_v).is_some() {
            push_dead(orig_v);
            if single_use_same_block(ctx, z_op).is_some() {
                push_dead(z_op);
            }
        }
        inner
    } else {
        orig_v
    };

    // 2. Lower `Not(x)` / `Xor(x, all_ones)` / `ICmp(Ne, a, b)` via scalar XOR on the bitmask,
    //    avoiding vector `pcmpeqd xmm15 + pxor xmm15` (and Win64 `xmm15` callee-saves).
    if let Some((n_lanes, all_lanes_mask)) = vec_all_lanes_bitmask(width, lane)
        && let Some(def) = single_use_same_block(ctx, v)
    {
        let ops = ctx.func.inst_raw_operands(&def);
        if def.op == Opcode::Not && !ops.is_empty() {
            let inner = ValueId::new(ops[0]);
            if ctx.val_ty(inner) == vec_ty && !ctx.fused_select_conds.contains(&inner) {
                push_dead(v);
                // Peel nested `ICmp(Slt, x, 0)` inside `Not(...)` too.
                let final_src = if let Some((x, z_op)) = peel_signed_lt_zero(ctx, inner, vec_ty, lane) {
                    if single_use_same_block(ctx, inner).is_some() {
                        push_dead(inner);
                        if single_use_same_block(ctx, z_op).is_some() {
                            push_dead(z_op);
                        }
                    }
                    x
                } else {
                    inner
                };
                return Ok((
                    MovemaskPlan::Invert {
                        src: final_src,
                        width,
                        lane,
                        n_lanes,
                        all_lanes_mask,
                    },
                    dead,
                    dead_len,
                ));
            }
        }
        if def.op == Opcode::Xor && ops.len() >= 2 {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let inverted = if is_vec_all_ones(ctx, b, lane) {
                Some((a, b))
            } else if is_vec_all_ones(ctx, a, lane) {
                Some((b, a))
            } else {
                None
            };
            if let Some((inner, ones_v)) = inverted
                && ctx.val_ty(inner) == vec_ty
                && !ctx.fused_select_conds.contains(&inner)
            {
                push_dead(v);
                if single_use_same_block(ctx, ones_v).is_some() {
                    push_dead(ones_v);
                }
                return Ok((
                    MovemaskPlan::Invert {
                        src: inner,
                        width,
                        lane,
                        n_lanes,
                        all_lanes_mask,
                    },
                    dead,
                    dead_len,
                ));
            }
        }
        if def.op == Opcode::ICmp
            && ICmpPred::from_u16(def.aux) == Some(ICmpPred::Ne)
            && lane.is_int()
            && (lane != LaneType::I64 || ctx.features.sse41 || ctx.features.supports_avx())
            && ops.len() >= 2
        {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if ctx.val_ty(a) == vec_ty
                && ctx.val_ty(b) == vec_ty
                && !ctx.fused_select_conds.contains(&a)
                && !ctx.fused_select_conds.contains(&b)
            {
                push_dead(v);
                return Ok((
                    MovemaskPlan::CmpEqInvert {
                        lhs: a,
                        rhs: b,
                        width,
                        lane,
                        n_lanes,
                        all_lanes_mask,
                    },
                    dead,
                    dead_len,
                ));
            }
        }
    }

    Ok((MovemaskPlan::Direct { src: v, width, lane }, dead, dead_len))
}

/// Marks dead single-use same-block SIMD instructions fused into `VecTestZero` or
/// `VecMovemask` peeling/inversion so they are skipped during instruction selection.
pub(in super::super) fn mark_fused_movemask_and_ptest(ctx: &mut LowerCtx<'_>, inst_ids: &[InstId]) {
    // Pass 1: mark `VecTestZero` chains (`ICmp` comparing `VecMovemask` against 0 / all_lanes).
    for &iid in inst_ids {
        let inst = ctx.func.insts[iid.index()];
        if inst.op != Opcode::ICmp {
            continue;
        }
        let ops = ctx.func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let (lhs_v, rhs_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let ty = ctx.val_ty(lhs_v);
        if !ty.is_int() || ty == TypeId::I128 {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(inst.aux) else {
            continue;
        };
        if let Some(m) = match_vec_test_zero(ctx, lhs_v, rhs_v, ty, pred) {
            for &v in &m.fused[..m.fused_len] {
                ctx.fused_select_conds.insert(v);
            }
        }
    }

    // Pass 2: mark peeled `ICmp(Slt, x, 0)` / `Not` / `ICmp(Ne)` for surviving `VecMovemask`s.
    for &iid in inst_ids {
        let inst = ctx.func.insts[iid.index()];
        if inst.op != Opcode::VecMovemask || ctx.fused_select_conds.contains(&inst.result) {
            continue;
        }
        if let Ok((_, dead, dead_len)) = plan_vec_movemask(ctx, inst) {
            for &v in &dead[..dead_len] {
                ctx.fused_select_conds.insert(v);
            }
        }
    }
}

/// Lowers `Opcode::VecMovemask` with MSB-peeling and scalar-XOR inversion.
pub(super) fn lower_vec_movemask_opt(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let dst = ctx.val_reg(inst.result)?;
    let (plan, _, _) = plan_vec_movemask(ctx, inst)?;
    match plan {
        MovemaskPlan::Direct { src, width, lane } => {
            let vec = ctx.val_reg(src)?;
            ctx.vcode
                .push_inst(MKind::VecMovemask { width, lane }, &[use_any(vec), def_any(dst)]);
        }
        MovemaskPlan::Invert {
            src,
            width,
            lane,
            n_lanes,
            all_lanes_mask,
        } => {
            let vec = ctx.val_reg(src)?;
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode
                .push_inst(MKind::VecMovemask { width, lane }, &[use_any(vec), def_any(tmp)]);
            emit_invert_movemask_gpr(ctx, tmp, dst, n_lanes, all_lanes_mask);
        }
        MovemaskPlan::CmpEqInvert {
            lhs,
            rhs,
            width,
            lane,
            n_lanes,
            all_lanes_mask,
        } => {
            let a = ctx.val_reg(lhs)?;
            let b = ctx.val_reg(rhs)?;
            let vclass = match width {
                VecWidth::V128 => RegClass::Vec128,
                VecWidth::V256 => RegClass::Vec256,
                VecWidth::V512 => RegClass::Vec512,
            };
            let eq_v = ctx.vcode.new_vreg(vclass);
            let d = vec_binop_def(ctx, eq_v);
            ctx.vcode.push_inst(
                MKind::VecCmp {
                    width,
                    lane,
                    pred: VecCmpPred::Int(ICmpPred::Eq),
                },
                &[use_any(a), use_any(b), d],
            );
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode
                .push_inst(MKind::VecMovemask { width, lane }, &[use_any(eq_v), def_any(tmp)]);
            emit_invert_movemask_gpr(ctx, tmp, dst, n_lanes, all_lanes_mask);
        }
    }
    Ok(())
}

#[inline]
fn emit_invert_movemask_gpr(
    ctx: &mut LowerCtx<'_>,
    tmp: wz_regalloc::VReg,
    dst: wz_regalloc::VReg,
    n_lanes: u32,
    all_lanes_mask: u64,
) {
    // 32-bit `notl` / `xorl` automatically zero-extends the 32-bit mask to 64 bits.
    if n_lanes == 32 {
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Not,
                size: GprSize::B32,
            },
            &[use_any(tmp), def_tied(dst, 0)],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Xor,
                size: GprSize::B32,
                imm: all_lanes_mask as i32,
            },
            &[use_any(tmp), def_tied(dst, 0)],
        );
    }
}
