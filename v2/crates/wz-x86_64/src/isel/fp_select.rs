//! Pure-XMM `f32`/`f64` `Select` lowering (`HwMin`/`HwMax`, `ScalarFpCmpMask` + `ScalarFpBlend`)
//! and zero-extending `And` mask lowering (`movl`/`movzbl`/`movzwl`).

use rustc_hash::FxHashSet;
use wz_ir::{ConstData, FCmpPred, ICmpPred, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};
use wz_regalloc::{RegClass, VReg};

use crate::CodegenError;
use crate::enc::regs::{Cc, GprSize};
use crate::vcode::{
    AluOp, MKind, ScalarCvtKind, ScalarFpOp, UnaryOp, VecArithOp, def_any, def_tied, use_any,
};
use crate::enc::regs::VecWidth;
use wz_ir::LaneType;

use super::super::{LowerCtx, ValRep};
use super::{icmp_to_cc, scalar_w3a};

/// Maps an IEEE-754 `FCmpPred` to SSE2/AVX `cmpss`/`cmpsd` `(imm8, swap_operands)` when
/// representable in a single comparison instruction.
pub(super) const fn fcmp_pred_to_cmps_imm(pred: FCmpPred) -> Option<(u8, bool)> {
    match pred {
        FCmpPred::Oeq => Some((0, false)),
        FCmpPred::Olt => Some((1, false)),
        FCmpPred::Ole => Some((2, false)),
        FCmpPred::Uno => Some((3, false)),
        FCmpPred::Une => Some((4, false)),
        FCmpPred::Uge => Some((5, false)),
        FCmpPred::Ugt => Some((6, false)),
        FCmpPred::Ord => Some((7, false)),
        FCmpPred::Ogt => Some((1, true)),
        FCmpPred::Oge => Some((2, true)),
        FCmpPred::Ule => Some((5, true)),
        FCmpPred::Ult => Some((6, true)),
        FCmpPred::One | FCmpPred::Ueq => None,
    }
}

/// Returns `Some(bits)` if `v` is a non-zero scalar `f32`/`f64` `ConstFloat` eligible for
/// RIP-relative memory-operand folding (`!avx512`, keeping XMM encodings `< 16`).
pub(super) fn nonzero_fp_const_bits(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    double: bool,
) -> Option<u64> {
    if ctx.features.supports_avx512() {
        return None;
    }
    let vm = ctx.func.value_meta(v)?;
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = ctx.func.insts.get(vm.def as usize)?;
    if inst.op != Opcode::ConstFloat {
        return None;
    }
    let ConstData::Float(raw) = ctx.func.aux_consts.get(inst.ops_start as usize).copied()? else {
        return None;
    };
    let bits = if double { raw as u64 } else { u64::from(raw as u32) };
    (bits != 0).then_some(bits)
}

/// Marks single-use same-block non-volatile `f32`/`f64` `Load`s eligible to fold directly
/// into a subsequent `FAdd`/`FSub`/`FMul`/`FDiv`/`FCmp` as `ScalarFpMem` / `UcomiMem`.
pub(in super::super) fn mark_folded_fp_loads(
    ctx: &mut LowerCtx<'_>,
    inst_ids: &[InstId],
    fused_branch_cond_pos: Option<usize>,
) {
    if ctx.features.supports_avx512() || !ctx.func.meta.opt_level.is_optimized() {
        return;
    }
    let term_idx = inst_ids.len().saturating_sub(1);
    let mut used_consumers: FxHashSet<ValueId> = FxHashSet::default();
    let is_safe_mid = |inst: wz_ir::Inst| -> bool {
        matches!(
            inst.op,
            Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::PtrOffset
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
                | Opcode::ICmp
                | Opcode::FCmp
                | Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FSqrt
                | Opcode::Select
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Bitcast
                | Opcode::SIToFP
                | Opcode::UIToFP
                | Opcode::FPTrunc
                | Opcode::FPExt
                | Opcode::PtrToInt
                | Opcode::IntToPtr
                | Opcode::VecSplat
                | Opcode::VecShuffle
                | Opcode::VecExtractLane
                | Opcode::VecInsertLane
        ) || (inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE))
    };

    // Walk backwards so `FMul(load1, load2)` folds `load2` (closest to the consumer).
    for pos in (0..inst_ids.len()).rev() {
        let inst = ctx.func.insts[inst_ids[pos].index()];
        if inst.op != Opcode::Load
            || inst.flags.contains(InstFlags::VOLATILE)
            || !inst.result.is_valid()
            || ctx.total_uses.get(inst.result.index()).copied().unwrap_or(2) != 1
        {
            continue;
        }
        let ty = ctx.result_ty(inst);
        let is_vec_fp = ctx.features.supports_avx()
            && matches!(
                ty,
                TypeId::V128_F32 | TypeId::V128_F64 | TypeId::V256_F32 | TypeId::V256_F64
            );
        let double = match ty {
            TypeId::F64 => true,
            TypeId::F32 => false,
            _ if is_vec_fp => matches!(ty, TypeId::V128_F64 | TypeId::V256_F64),
            _ => continue,
        };
        let lv = inst.result;
        let end_k = (pos + 9).min(inst_ids.len());
        for k in (pos + 1)..end_k {
            let u = ctx.func.insts[inst_ids[k].index()];
            let uops = ctx.func.inst_raw_operands(&u);
            let uses_lv = uops.iter().any(|&w| w == lv.raw());
            if !uses_lv {
                if !is_safe_mid(u) {
                    break;
                }
                continue;
            }
            if !u.result.is_valid() || used_consumers.contains(&u.result) || uops.len() < 2 {
                break;
            }
            let (a, b) = (ValueId::new(uops[0]), ValueId::new(uops[1]));
            if a == b {
                break;
            }
            let ok = if is_vec_fp {
                matches!(u.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv)
                    && u.flags == InstFlags::NONE
                    && ctx.result_ty(u) == ty
                    && b == lv
            } else {
                match u.op {
                    Opcode::FAdd | Opcode::FMul => {
                        let other = if b == lv { a } else { b };
                        nonzero_fp_const_bits(ctx, other, double).is_none()
                    }
                    Opcode::FSub | Opcode::FDiv => b == lv,
                    Opcode::FCmp if !ctx.fused_select_conds.contains(&u.result) => {
                        let used_by_select = ((k + 1)..inst_ids.len()).any(|m| {
                            let mi = ctx.func.insts[inst_ids[m].index()];
                            mi.op == Opcode::Select
                                && ctx
                                    .func
                                    .inst_raw_operands(&mi)
                                    .first()
                                    .copied()
                                    == Some(u.result.raw())
                        });
                        let safe_branch = Some(k) != fused_branch_cond_pos
                            || ((k + 1)..term_idx)
                                .all(|m| is_safe_mid(ctx.func.insts[inst_ids[m].index()]));
                        !used_by_select
                            && safe_branch
                            && FCmpPred::from_u16(u.aux).is_some_and(|pred| match pred {
                                FCmpPred::Olt | FCmpPred::Ole | FCmpPred::Ugt | FCmpPred::Uge => {
                                    a == lv && nonzero_fp_const_bits(ctx, b, double).is_none()
                                }
                                FCmpPred::Ogt
                                | FCmpPred::Oge
                                | FCmpPred::Ult
                                | FCmpPred::Ule
                                | FCmpPred::Ord
                                | FCmpPred::Uno => b == lv,
                                FCmpPred::Oeq | FCmpPred::One | FCmpPred::Ueq | FCmpPred::Une => {
                                    b == lv && nonzero_fp_const_bits(ctx, a, double).is_none()
                                }
                            })
                    }
                    _ => false,
                }
            };
            if ok {
                ctx.folded_fp_loads.insert(lv);
                used_consumers.insert(u.result);
            }
            break;
        }
    }
}

/// Checks whether a single-use integer `Load` immediately preceding `ICmp` (across pure constants)
/// can fold into `CmpMemImm` (`cmp [mem], imm32`) or `CmpMemReg` (`cmp reg, [mem]` / `[mem], reg`).
pub(in super::super) fn try_mark_folded_cmp_load(
    ctx: &mut LowerCtx<'_>,
    inst_ids: &[InstId],
    next_pos: usize,
    term_idx: usize,
    fused_branch_cond_pos: Option<usize>,
    load_res: ValueId,
    ty: TypeId,
) {
    let next_inst = ctx.func.insts[inst_ids[next_pos].index()];
    if next_inst.op != Opcode::ICmp || ctx.fused_select_conds.contains(&next_inst.result) {
        return;
    }
    if !matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR) {
        return;
    }
    let safe_defer = Some(next_pos) != fused_branch_cond_pos
        || ((next_pos + 1)..term_idx).all(|k| {
            scalar_w3a::is_pure_non_mem_mid_op(ctx, ctx.func.insts[inst_ids[k].index()])
        });
    if !safe_defer {
        return;
    }
    let cops = ctx.func.inst_raw_operands(&next_inst);
    if cops.len() < 2 {
        return;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    if a == b {
        return;
    }
    let can_fold_imm = a == load_res && ctx.const_imm32(b, ty).is_some();
    let can_fold_reg = ctx.func.meta.opt_level.is_optimized()
        && ((a == load_res && !ctx.folded_cmp_loads.contains(&b))
            || (b == load_res && !ctx.folded_cmp_loads.contains(&a)));
    if can_fold_imm || can_fold_reg {
        ctx.folded_cmp_loads.insert(load_res);
    }
}

/// Emits `CmpMemImm` or `CmpMemReg` when either operand of `ICmp` is a marked folded load.
pub(super) fn try_emit_folded_cmp_flags(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
    size: GprSize,
    pred: ICmpPred,
) -> Result<Option<Cc>, CodegenError> {
    if ctx.folded_cmp_loads.contains(&lhs_v)
        && let Some(load_def) = ctx.same_block_def(lhs_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, mut mops) = ctx.lower_addr(ptr)?;
        if let Some(imm) = ctx.const_imm32(rhs_v, ty) {
            ctx.vcode.push_inst(MKind::CmpMemImm { size, addr, imm }, &mops);
        } else {
            let r = ctx.val_reg(rhs_v)?;
            mops.push(use_any(r));
            ctx.vcode.push_inst(MKind::CmpMemReg { size, addr, reg_lhs: false }, &mops);
        }
        return Ok(Some(icmp_to_cc(pred)));
    }
    if ctx.folded_cmp_loads.contains(&rhs_v)
        && let Some(load_def) = ctx.same_block_def(rhs_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, mut mops) = ctx.lower_addr(ptr)?;
        let r = ctx.val_reg(lhs_v)?;
        mops.push(use_any(r));
        ctx.vcode.push_inst(MKind::CmpMemReg { size, addr, reg_lhs: true }, &mops);
        return Ok(Some(icmp_to_cc(pred)));
    }
    Ok(None)
}

/// Folds a binary scalar FP op (`Add`/`Sub`/`Mul`/`Div`/`HwMin`/`HwMax`) with a folded
/// single-use `Load` (`ScalarFpMem`) or non-zero `ConstFloat` (`ScalarFpImm`).
pub(super) fn try_lower_scalar_fp_imm(
    ctx: &mut LowerCtx<'_>,
    fp_op: ScalarFpOp,
    double: bool,
    lhs_v: ValueId,
    rhs_v: ValueId,
    dst: VReg,
) -> Result<bool, CodegenError> {
    if !matches!(
        fp_op,
        ScalarFpOp::Add
            | ScalarFpOp::Sub
            | ScalarFpOp::Mul
            | ScalarFpOp::Div
            | ScalarFpOp::HwMin
            | ScalarFpOp::HwMax
    ) {
        return Ok(false);
    }
    let mem_folded = if ctx.folded_fp_loads.contains(&rhs_v) {
        Some((lhs_v, rhs_v))
    } else if matches!(fp_op, ScalarFpOp::Add | ScalarFpOp::Mul)
        && ctx.folded_fp_loads.contains(&lhs_v)
    {
        Some((rhs_v, lhs_v))
    } else {
        None
    };
    if let Some((reg_v, load_v)) = mem_folded
        && let Some(load_def) = ctx.same_block_def(load_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, mut ops) = ctx.lower_addr(ptr)?;
        let a = ctx.val_reg(reg_v)?;
        let reg_idx = ops.len();
        ops.push(use_any(a));
        ops.push(if ctx.features.supports_avx() {
            def_any(dst)
        } else {
            def_tied(dst, reg_idx)
        });
        ctx.vcode
            .push_inst(MKind::ScalarFpMem { op: fp_op, double, addr }, &ops);
        return Ok(true);
    }
    let folded = if let Some(bits) = nonzero_fp_const_bits(ctx, rhs_v, double) {
        Some((lhs_v, bits))
    } else if matches!(fp_op, ScalarFpOp::Add | ScalarFpOp::Mul)
        && let Some(bits) = nonzero_fp_const_bits(ctx, lhs_v, double)
        && if double {
            !f64::from_bits(bits).is_nan()
        } else {
            !f32::from_bits(bits as u32).is_nan()
        }
    {
        // Commutative `FAdd`/`FMul` with a non-NaN constant is bit-exact IEEE-754.
        Some((rhs_v, bits))
    } else {
        None
    };
    let Some((reg_v, bits)) = folded else {
        return Ok(false);
    };
    let a = ctx.val_reg(reg_v)?;
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    };
    // Exact IEEE-754 identity for all `f32`/`f64` bit patterns (including `±0.0`, subnormals,
    // overflow, `±Inf`, and NaNs): `x * 2.0 == x + x`, saving 1 cycle + 1 constant-pool load.
    let two_bits = if double {
        2.0f64.to_bits()
    } else {
        u64::from(2.0f32.to_bits())
    };
    if fp_op == ScalarFpOp::Mul && bits == two_bits {
        ctx.vcode.push_inst(
            MKind::ScalarFp {
                op: ScalarFpOp::Add,
                double,
            },
            &[use_any(a), use_any(a), d],
        );
        return Ok(true);
    }
    ctx.vcode
        .push_inst(MKind::ScalarFpImm { op: fp_op, double, bits }, &[use_any(a), d]);
    Ok(true)
}

/// Emits `(v)ucomi{ss,sd}` folding a single-use `Load` (`UcomiMem`) or non-zero `ConstFloat` (`UcomiImm`).
pub(super) fn emit_ucomi_vals(
    ctx: &mut LowerCtx<'_>,
    double: bool,
    first_v: ValueId,
    second_v: ValueId,
) -> Result<(), CodegenError> {
    if ctx.folded_fp_loads.contains(&second_v)
        && let Some(load_def) = ctx.same_block_def(second_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, mut ops) = ctx.lower_addr(ptr)?;
        let a = ctx.val_reg(first_v)?;
        ops.push(use_any(a));
        ctx.vcode.push_inst(MKind::UcomiMem { double, addr }, &ops);
        return Ok(());
    }
    let a = ctx.val_reg(first_v)?;
    if let Some(bits) = nonzero_fp_const_bits(ctx, second_v, double) {
        ctx.vcode
            .push_inst(MKind::UcomiImm { double, bits }, &[use_any(a)]);
    } else {
        let b = ctx.val_reg(second_v)?;
        ctx.vcode
            .push_inst(MKind::Ucomi { double }, &[use_any(a), use_any(b)]);
    }
    Ok(())
}

/// Returns `true` iff `v` is an exact IEEE-754 `+0.0` (all zero bits, never `-0.0`).
fn is_pos_zero_fp(ctx: &LowerCtx<'_>, v: ValueId, double: bool) -> bool {
    let Some(vm) = ctx.func.value_meta(v) else {
        return false;
    };
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(vm.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstFloat => match ctx.func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(bits)) => {
                if double {
                    *bits == 0
                } else {
                    (*bits as u32) == 0
                }
            }
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` iff `v` is IEEE-754 `+0.0` or `-0.0` (both compare identically under `<`/`>`/`<=`/`>=`).
fn is_any_zero_fp(ctx: &LowerCtx<'_>, v: ValueId, double: bool) -> bool {
    let Some(vm) = ctx.func.value_meta(v) else {
        return false;
    };
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(vm.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstFloat => match ctx.func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(bits)) => {
                if double {
                    (*bits as u64 & 0x7FFF_FFFF_FFFF_FFFF) == 0
                } else {
                    (*bits as u32 & 0x7FFF_FFFF) == 0
                }
            }
            _ => false,
        },
        _ => false,
    }
}

/// Returns `Some(x)` if `v` is defined by `Opcode::FNeg(x)` (any dominating block).
fn fneg_src(ctx: &LowerCtx<'_>, v: ValueId) -> Option<ValueId> {
    let vm = ctx.func.value_meta(v)?;
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = ctx.func.insts.get(vm.def as usize)?;
    (inst.op == Opcode::FNeg)
        .then(|| ctx.func.inst_raw_operands(inst).first().copied().map(ValueId::new))
        .flatten()
}

/// Matches a bit-exact hardware `minss`/`minsd` or `maxss`/`maxsd` from `select(fcmp, t, f)`.
///
/// Hardware `minsd(lhs, rhs)` returns `lhs` iff `lhs < rhs` (ordered), otherwise `rhs` (on
/// `lhs >= rhs`, `±0.0`, or any `NaN`). Hardware `maxsd(lhs, rhs)` returns `lhs` iff `lhs > rhs`,
/// otherwise `rhs`. Also matches bit-exact `if x < ±0.0 { -x } else { x } -> maxsd(-x, x)` and
/// `if x > ±0.0 { -x } else { x } -> minsd(-x, x)`: for `x = -0.0`, `+0.0 > -0.0` is false so
/// `maxsd(-x, x)` returns `x = -0.0`, and for any `NaN` it returns `x` unchanged.
fn match_hw_min_max(
    ctx: &LowerCtx<'_>,
    double: bool,
    pred: FCmpPred,
    cmp_a: ValueId,
    cmp_b: ValueId,
    t_val: ValueId,
    f_val: ValueId,
) -> Option<(ScalarFpOp, ValueId, ValueId)> {
    let direct = match pred {
        FCmpPred::Olt if cmp_a == t_val && cmp_b == f_val => {
            Some((ScalarFpOp::HwMin, t_val, f_val))
        }
        FCmpPred::Ogt if cmp_a == f_val && cmp_b == t_val => {
            Some((ScalarFpOp::HwMin, t_val, f_val))
        }
        FCmpPred::Uge if cmp_a == f_val && cmp_b == t_val => {
            Some((ScalarFpOp::HwMin, f_val, t_val))
        }
        FCmpPred::Ule if cmp_a == t_val && cmp_b == f_val => {
            Some((ScalarFpOp::HwMin, f_val, t_val))
        }
        FCmpPred::Ogt if cmp_a == t_val && cmp_b == f_val => {
            Some((ScalarFpOp::HwMax, t_val, f_val))
        }
        FCmpPred::Olt if cmp_a == f_val && cmp_b == t_val => {
            Some((ScalarFpOp::HwMax, t_val, f_val))
        }
        FCmpPred::Ule if cmp_a == f_val && cmp_b == t_val => {
            Some((ScalarFpOp::HwMax, f_val, t_val))
        }
        FCmpPred::Uge if cmp_a == t_val && cmp_b == f_val => {
            Some((ScalarFpOp::HwMax, f_val, t_val))
        }
        _ => None,
    };
    if direct.is_some() {
        return direct;
    }
    // Bit-exact zero-threshold sign-flip select (`if x < 0.0 { -x } else { x }` -> `HwMax(-x, x)`
    // and `if x > 0.0 { -x } else { x }` -> `HwMin(-x, x)`).
    if fneg_src(ctx, t_val) == Some(f_val) {
        return match pred {
            FCmpPred::Olt if cmp_a == f_val && is_any_zero_fp(ctx, cmp_b, double) => {
                Some((ScalarFpOp::HwMax, t_val, f_val))
            }
            FCmpPred::Ogt if is_any_zero_fp(ctx, cmp_a, double) && cmp_b == f_val => {
                Some((ScalarFpOp::HwMax, t_val, f_val))
            }
            FCmpPred::Ogt if cmp_a == f_val && is_any_zero_fp(ctx, cmp_b, double) => {
                Some((ScalarFpOp::HwMin, t_val, f_val))
            }
            FCmpPred::Olt if is_any_zero_fp(ctx, cmp_a, double) && cmp_b == f_val => {
                Some((ScalarFpOp::HwMin, t_val, f_val))
            }
            _ => None,
        };
    }
    if fneg_src(ctx, f_val) == Some(t_val) {
        return match pred {
            FCmpPred::Uge if cmp_a == t_val && is_any_zero_fp(ctx, cmp_b, double) => {
                Some((ScalarFpOp::HwMax, f_val, t_val))
            }
            FCmpPred::Ule if is_any_zero_fp(ctx, cmp_a, double) && cmp_b == t_val => {
                Some((ScalarFpOp::HwMax, f_val, t_val))
            }
            FCmpPred::Ule if cmp_a == t_val && is_any_zero_fp(ctx, cmp_b, double) => {
                Some((ScalarFpOp::HwMin, f_val, t_val))
            }
            FCmpPred::Uge if is_any_zero_fp(ctx, cmp_a, double) && cmp_b == t_val => {
                Some((ScalarFpOp::HwMin, f_val, t_val))
            }
            _ => None,
        };
    }
    None
}

/// Computes (or fetches from the same-block cache) an XMM bitmask (all-1s if true, all-0s if
/// false) in the low 32 bits (when `!need_64bit`) or low 64 bits (when `need_64bit`) for `cond_v`.
fn get_or_emit_fp_mask(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    need_64bit: bool,
) -> Result<VReg, CodegenError> {
    if let Some(&mask) = ctx.fp_cmp_mask_cache.get(&(cond_v, need_64bit)) {
        return Ok(mask);
    }
    if !need_64bit
        && let Some(&mask) = ctx.fp_cmp_mask_cache.get(&(cond_v, true))
    {
        return Ok(mask);
    }

    // Fast path: same-block `f32`/`f64` `FCmp` with a single-`cmpss`/`cmpsd` predicate.
    // Note `cmpsd` writes all 64 low bits (valid for both `f64` and `f32` selects), while
    // `cmpss` only writes bits `[31:0]` (valid only for `f32` selects).
    if let Some(def) = ctx.same_block_def(cond_v)
        && def.op == Opcode::FCmp
    {
        let dops = ctx.func.inst_raw_operands(&def);
        if dops.len() >= 2 {
            let cmp_a = ValueId::new(dops[0]);
            let cmp_b = ValueId::new(dops[1]);
            let cmp_ty = ctx.val_ty(cmp_a);
            let cmp_double = cmp_ty == TypeId::F64;
            let width_ok = cmp_double || (cmp_ty == TypeId::F32 && !need_64bit);
            if width_ok
                && let Some(pred) = FCmpPred::from_u16(def.aux)
                && let Some((imm, swap)) = fcmp_pred_to_cmps_imm(pred)
            {
                let (lhs_v, rhs_v) = if swap { (cmp_b, cmp_a) } else { (cmp_a, cmp_b) };
                let lhs = ctx.val_reg(lhs_v)?;
                let mask = ctx.vcode.new_vreg(RegClass::Vec128);
                if let Some(bits) = nonzero_fp_const_bits(ctx, rhs_v, cmp_double) {
                    ctx.vcode.push_inst(
                        MKind::ScalarFpCmpMask {
                            imm,
                            double: cmp_double,
                            rhs_bits: Some(bits),
                        },
                        &[use_any(lhs), def_any(mask)],
                    );
                } else {
                    let rhs = ctx.val_reg(rhs_v)?;
                    ctx.vcode.push_inst(
                        MKind::ScalarFpCmpMask {
                            imm,
                            double: cmp_double,
                            rhs_bits: None,
                        },
                        &[use_any(lhs), use_any(rhs), def_any(mask)],
                    );
                }
                ctx.fp_cmp_mask_cache.insert((cond_v, cmp_double), mask);
                return Ok(mask);
            }
        }
    }

    // Fast path: `(x & 1) == 1` or `(x & 1) != 0` on an `i64` already holds `0` or `1` in a GPR,
    // so negating it directly produces the full 64-bit `0`/`-1` mask without `cmp + sete + movzbl`.
    let already_01_icmp = !ctx.fused_select_conds.contains(&cond_v)
        && ctx.val_ty(cond_v) == TypeId::I1
        && ctx.func.value_meta(cond_v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && matches!(
                    ctx.func.insts[m.def as usize].op,
                    Opcode::ICmp | Opcode::FCmp | Opcode::Trunc | Opcode::Not
                )
        });
    let bit = if let Some(a_v) = match_fp_mask_zero_one_bit_icmp(ctx, cond_v) {
        ctx.val_reg(a_v)?
    } else if already_01_icmp {
        // Materialized `ICmp`/`FCmp` already zero-extends `0`/`1` into a full 64-bit GPR via `SetCc`.
        ctx.val_reg(cond_v)?
    } else {
        // General path (`ICmp`, cross-block `i1`, `f16` `FCmp`, `f32` `FCmp` -> `f64` select,
        // or `One`/`Ueq` `FCmp`): produce full 64-bit `0` / `-1` in a GPR and transfer once to XMM.
        let cc = scalar_w3a::emit_select_cond_flags(ctx, cond_v)?;
        let b = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(b)]);
        b
    };
    let mask_gpr = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::UnaryR {
            op: UnaryOp::Neg,
            size: GprSize::B64,
        },
        &[use_any(bit), def_tied(mask_gpr, 0)],
    );
    // `neg` clobbers EFLAGS; clear live flags immediately so pair selects cannot reuse stale flags.
    ctx.live_select_flags = None;
    let mask = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm64,
        },
        &[use_any(mask_gpr), def_any(mask)],
    );
    ctx.fp_cmp_mask_cache.insert((cond_v, true), mask);
    Ok(mask)
}

/// Returns `true` when every lane of `v` is provably either all-1s or all-0s, so bitwise
/// `VecSelect` is bit-exact with 1-instruction AVX `vblendvpd`/`vblendvps`.
pub(in super::super) fn is_all_bits_lane_mask(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(m) = ctx.func.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(i) = ctx.func.insts.get(m.def as usize) else {
        return false;
    };
    let ops = ctx.func.inst_raw_operands(i);
    match i.op {
        Opcode::FCmp | Opcode::ICmp => true,
        Opcode::Not if !ops.is_empty() => {
            is_all_bits_lane_mask(ctx, ValueId::new(ops[0]), depth - 1)
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            is_all_bits_lane_mask(ctx, ValueId::new(ops[0]), depth - 1)
                && is_all_bits_lane_mask(ctx, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::VecSplat if !ops.is_empty() => is_scalar_all_bits_mask(ctx, ValueId::new(ops[0])),
        _ => false,
    }
}

fn is_scalar_all_bits_mask(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let Some(m) = ctx.func.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(i) = ctx.func.insts.get(m.def as usize) else {
        return false;
    };
    let ops = ctx.func.inst_raw_operands(i);
    let is_01 = |x: ValueId| -> bool {
        ctx.func.value_meta(x).is_some_and(|xm| {
            !xm.flags.contains(ValueFlags::IS_PARAM)
                && ctx.func.insts.get(xm.def as usize).is_some_and(|xi| {
                    let xops = ctx.func.inst_raw_operands(xi);
                    (xi.op == Opcode::ZExt
                        && xops
                            .first()
                            .is_some_and(|&w| ctx.val_ty(ValueId::new(w)) == TypeId::I1))
                        || (xi.op == Opcode::And
                            && xops.len() >= 2
                            && (ctx.const_int_val(ValueId::new(xops[1])) == Some(1)
                                || ctx.const_int_val(ValueId::new(xops[0])) == Some(1)))
                })
        })
    };
    match i.op {
        Opcode::SExt => ops
            .first()
            .is_some_and(|&w| ctx.val_ty(ValueId::new(w)) == TypeId::I1),
        Opcode::Neg => ops.first().is_some_and(|&w| is_01(ValueId::new(w))),
        Opcode::Sub if ops.len() >= 2 => {
            ctx.const_int_val(ValueId::new(ops[0])) == Some(0) && is_01(ValueId::new(ops[1]))
        }
        _ => false,
    }
}

/// Returns `Some(a_v)` when `cond_v` is a same-block `ICmp` testing `(a_v) == 1` or `(a_v) != 0`
/// where `a_v` is a same-block `i64` `And(_, 1)` (already `0` or `1`, so `get_or_emit_fp_mask`
/// negates `a_v` directly without evaluating the `ICmp`).
pub(super) fn match_fp_mask_zero_one_bit_icmp(
    ctx: &LowerCtx<'_>,
    cond_v: ValueId,
) -> Option<ValueId> {
    let def = ctx.same_block_def(cond_v)?;
    if def.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(def.aux)?;
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let dops = ctx.func.inst_raw_operands(&def);
    if dops.len() < 2 {
        return None;
    }
    let (a_v, b_v) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
    if ctx.val_ty(a_v) != TypeId::I64 {
        return None;
    }
    let want_rhs = if pred == ICmpPred::Eq { 1u128 } else { 0u128 };
    if ctx.const_int_val(b_v) != Some(want_rhs) {
        return None;
    }
    let and_def = ctx.same_block_def(a_v)?;
    if and_def.op != Opcode::And {
        return None;
    }
    let aops = ctx.func.inst_raw_operands(&and_def);
    (aops.len() >= 2 && ctx.const_int_val(ValueId::new(aops[1])) == Some(1)).then_some(a_v)
}

/// Matches `ICmp(Eq|Ne, And(h, 1<<k), 0 | 1<<k)` where `0 <= k <= 30`, returning
/// `(and_val, bit_pos, is_true_when_bit_set)` so sign-flip `Select(cond, x, -x)` can shift
/// `and_val` directly into the IEEE-754 sign bit without `cmp`/`setcc`.
fn match_single_bit_icmp(ctx: &LowerCtx<'_>, cond_v: ValueId) -> Option<(ValueId, u8, bool)> {
    let def = ctx.same_block_def(cond_v)?;
    if def.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(def.aux)?;
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let dops = ctx.func.inst_raw_operands(&def);
    if dops.len() < 2 {
        return None;
    }
    let (lhs_v, rhs_v) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
    let (and_v, rhs_c) = if let Some(c) = ctx.const_int_val(rhs_v) {
        (lhs_v, c)
    } else {
        let c = ctx.const_int_val(lhs_v)?;
        (rhs_v, c)
    };
    if !matches!(ctx.val_ty(and_v), TypeId::I32 | TypeId::I64) {
        return None;
    }
    let and_def = ctx.same_block_def(and_v)?;
    if and_def.op != Opcode::And {
        return None;
    }
    let aops = ctx.func.inst_raw_operands(&and_def);
    if aops.len() < 2 {
        return None;
    }
    let mask = ctx
        .const_int_val(ValueId::new(aops[1]))
        .or_else(|| ctx.const_int_val(ValueId::new(aops[0])))?;
    if !mask.is_power_of_two() || mask > (1u128 << 30) {
        return None;
    }
    let bit_pos = mask.trailing_zeros() as u8;
    let is_true_when_bit_set = if rhs_c == 0 {
        pred == ICmpPred::Ne
    } else if rhs_c == mask {
        pred == ICmpPred::Eq
    } else {
        return None;
    };
    Some((and_v, bit_pos, is_true_when_bit_set))
}

/// Lowers bit-exact IEEE-754 sign-flip `Select(cond, x, FNeg(x))` or `Select(cond, FNeg(x), x)`
/// (when `cond` is a non-`FCmp` integer condition) via `(neg_bit << (63|31)) -> GprToXmm -> Xor`,
/// avoiding both materializing `FNeg(x)` (constant-pool sign load) and `vblendvp*`.
fn try_lower_sign_flip_select(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    t_val: ValueId,
    f_val: ValueId,
    dst_val: ValueId,
    double: bool,
) -> Result<bool, CodegenError> {
    let (x_v, neg_on_true) = if fneg_src(ctx, f_val) == Some(t_val) {
        (t_val, false)
    } else if fneg_src(ctx, t_val) == Some(f_val) {
        (f_val, true)
    } else {
        return Ok(false);
    };
    // Same-block `FCmp` masks are already pure-XMM without GPR->XMM crossings.
    if let Some(def) = ctx.same_block_def(cond_v)
        && def.op == Opcode::FCmp
    {
        return Ok(false);
    }
    let sign_bit: u8 = if double { 63 } else { 31 };
    let shift_size = if double { GprSize::B64 } else { GprSize::B32 };
    let (src_gpr, shift_amt) = if let Some((and_v, bit_pos, true_when_set)) =
        match_single_bit_icmp(ctx, cond_v)
        && true_when_set == neg_on_true
    {
        // `and_v` holds `0` or `1 << bit_pos`; shifting left by `sign_bit - bit_pos` places
        // the exact sign bit without `cmp`/`setcc`!
        (ctx.val_reg(and_v)?, sign_bit - bit_pos)
    } else {
        let already_01_icmp = !ctx.fused_select_conds.contains(&cond_v)
            && ctx.val_ty(cond_v) == TypeId::I1
            && ctx.func.value_meta(cond_v).is_some_and(|m| {
                !m.flags.contains(ValueFlags::IS_PARAM)
                    && matches!(
                        ctx.func.insts[m.def as usize].op,
                        Opcode::ICmp | Opcode::FCmp | Opcode::Trunc | Opcode::Not
                    )
            });
        let bit = if neg_on_true && let Some(a_v) = match_fp_mask_zero_one_bit_icmp(ctx, cond_v) {
            ctx.val_reg(a_v)?
        } else if neg_on_true && already_01_icmp {
            ctx.val_reg(cond_v)?
        } else {
            let cc = scalar_w3a::emit_select_cond_flags(ctx, cond_v)?;
            let neg_cc = if neg_on_true { cc } else { cc.invert() };
            let b = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(MKind::SetCc { cc: neg_cc }, &[def_any(b)]);
            b
        };
        (bit, sign_bit)
    };
    let sign_gpr = if shift_amt == 0 {
        src_gpr
    } else {
        let shifted = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Shl,
                size: shift_size,
                imm: i32::from(shift_amt),
            },
            &[use_any(src_gpr), def_tied(shifted, 0)],
        );
        ctx.live_select_flags = None;
        shifted
    };
    let mask_xmm = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: if double {
                ScalarCvtKind::GprToXmm64
            } else {
                ScalarCvtKind::GprToXmm32
            },
        },
        &[use_any(sign_gpr), def_any(mask_xmm)],
    );
    let xv = ctx.val_reg(x_v)?;
    let dst = ctx.val_reg(dst_val)?;
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    };
    ctx.vcode.push_inst(
        MKind::VecArith {
            op: VecArithOp::Xor,
            width: VecWidth::V128,
            lane: if double { LaneType::F64 } else { LaneType::F32 },
        },
        &[use_any(xv), use_any(mask_xmm), d],
    );
    Ok(true)
}

/// Lowers a scalar `f32`/`f64` `Select` entirely in XMM registers:
/// 1. 1-instruction hardware `(v)minss/sd` or `(v)maxss/sd` for exact IEEE-754 min/max patterns.
/// 2. Bit-exact `shl (63|31) + movq/movd + (v)xorps/pxor` for `select(icond, x, -x)`.
/// 3. 1-instruction `(v)andp*` / `(v)andnp*` when either arm is exact `+0.0`.
/// 4. Cached `(v)cmps*` + `(v)blendvp*` / SSE2 FP-domain blend otherwise.
pub(super) fn try_lower_fp_select(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    t_val: ValueId,
    f_val: ValueId,
    dst_val: ValueId,
    double: bool,
) -> Result<bool, CodegenError> {
    if let Some(def) = ctx.same_block_def(cond_v)
        && def.op == Opcode::FCmp
    {
        let dops = ctx.func.inst_raw_operands(&def);
        if dops.len() >= 2 {
            let cmp_a = ValueId::new(dops[0]);
            let cmp_b = ValueId::new(dops[1]);
            if let Some(pred) = FCmpPred::from_u16(def.aux)
                && let Some((op, lhs_v, rhs_v)) =
                    match_hw_min_max(ctx, double, pred, cmp_a, cmp_b, t_val, f_val)
            {
                let dst = ctx.val_reg(dst_val)?;
                if try_lower_scalar_fp_imm(ctx, op, double, lhs_v, rhs_v, dst)? {
                    return Ok(true);
                }
                let lhs = ctx.val_reg(lhs_v)?;
                let rhs = ctx.val_reg(rhs_v)?;
                ctx.vcode.push_inst(
                    MKind::ScalarFp { op, double },
                    &[use_any(lhs), use_any(rhs), def_any(dst)],
                );
                return Ok(true);
            }
        }
    }
    if try_lower_sign_flip_select(ctx, cond_v, t_val, f_val, dst_val, double)? {
        return Ok(true);
    }

    let mask = get_or_emit_fp_mask(ctx, cond_v, double)?;
    let dst = ctx.val_reg(dst_val)?;
    if is_pos_zero_fp(ctx, f_val, double) {
        let tv = ctx.val_reg(t_val)?;
        ctx.vcode.push_inst(
            MKind::ScalarFpBlend {
                double,
                zero_arm: 1,
            },
            &[use_any(mask), use_any(tv), def_any(dst)],
        );
        return Ok(true);
    }
    if is_pos_zero_fp(ctx, t_val, double) {
        let fv = ctx.val_reg(f_val)?;
        ctx.vcode.push_inst(
            MKind::ScalarFpBlend {
                double,
                zero_arm: 2,
            },
            &[use_any(mask), use_any(fv), def_any(dst)],
        );
        return Ok(true);
    }
    let tv = ctx.val_reg(t_val)?;
    let fv = ctx.val_reg(f_val)?;
    ctx.vcode.push_inst(
        MKind::ScalarFpBlend {
            double,
            zero_arm: 0,
        },
        &[use_any(mask), use_any(tv), use_any(fv), def_any(dst)],
    );
    Ok(true)
}

/// Lowers one `f32`/`f64` lane of a pair `Select` in XMM registers.
pub(super) fn emit_fp_select_single(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    tv: VReg,
    fv: VReg,
    dst: VReg,
    double: bool,
) -> Result<(), CodegenError> {
    let mask = get_or_emit_fp_mask(ctx, cond_v, double)?;
    ctx.vcode.push_inst(
        MKind::ScalarFpBlend {
            double,
            zero_arm: 0,
        },
        &[use_any(mask), use_any(tv), use_any(fv), def_any(dst)],
    );
    Ok(())
}

/// Lowers common zero-extending `And` bitmasks without materializing large immediates or
/// forcing destructive 2-address moves:
/// - `x & 0xFFFF_FFFF` (`i64`) -> `movl dst32, src32` (2B, 0-cycle move-eliminated, preserves flags)
/// - `x & 0xFF` (`i32`/`i64`) -> `movzbl dst32, src8` (3B, non-destructive, preserves flags)
/// - `x & 0xFFFF` (`i32`/`i64`) -> `movzwl dst32, src16` (3B, non-destructive, preserves flags)
/// - Single-use `x & 0x0000_FFFF_FFFF_FFFF` (`i64`, without BMI2) -> `shl 16; shr 16`.
pub(super) fn try_lower_and_zext_mask(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    size: GprSize,
    dst: VReg,
) -> Result<bool, CodegenError> {
    let Some((src_v, mask)) = ctx
        .const_int_val(rhs_v)
        .map(|m| (lhs_v, m))
        .or_else(|| ctx.const_int_val(lhs_v).map(|m| (rhs_v, m)))
    else {
        return Ok(false);
    };
    let zext_src = match (size, mask) {
        (GprSize::B64, 0xFFFF_FFFF) => Some(GprSize::B32),
        (GprSize::B32 | GprSize::B64, 0xFFFF) => Some(GprSize::B16),
        (GprSize::B32 | GprSize::B64, 0xFF) => Some(GprSize::B8),
        _ => None,
    };
    if let Some(src_size) = zext_src {
        let xr = ctx.val_reg(src_v)?;
        ctx.vcode.push_inst(
            MKind::MovExtend {
                src_size,
                dst_size: size,
                signed: false,
            },
            &[use_any(xr), def_any(dst)],
        );
        return Ok(true);
    }
    if size == GprSize::B64
        && !ctx.features.bmi2
        && mask == 0x0000_FFFF_FFFF_FFFF
        && ctx.total_uses.get(src_v.index()).copied().unwrap_or(2) <= 1
    {
        let xr = ctx.val_reg(src_v)?;
        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Shl,
                size: GprSize::B64,
                imm: 16,
            },
            &[use_any(xr), def_tied(tmp, 0)],
        );
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Shr,
                size: GprSize::B64,
                imm: 16,
            },
            &[use_any(tmp), def_tied(dst, 0)],
        );
        return Ok(true);
    }
    Ok(false)
}

/// Peels redundant shift-count masking (`& 31` for 32-bit, `& 63` for 64-bit) and width casts
/// (`Trunc`/`ZExt`/`SExt` from `>= 8`-bit single-GPR integers) on x86-64, where 32/64-bit
/// variable shifts/rotates (`shl`/`shr`/`sar`/`rol`/`ror`/`shlx`/`shrx`/`sarx`) already mask
/// the shift count in hardware (`& 31` for `B32`, `& 63` for `B64`).
pub(super) fn peel_shift_count(ctx: &LowerCtx<'_>, mut rhs_v: ValueId, size: GprSize) -> ValueId {
    let mask: u64 = match size {
        GprSize::B32 => 31,
        GprSize::B64 => 63,
        GprSize::B8 | GprSize::B16 => return rhs_v,
    };
    for _ in 0..4 {
        let Some(vm) = ctx.func.value_meta(rhs_v) else {
            break;
        };
        if vm.flags.contains(ValueFlags::IS_PARAM) || vm.def == u32::MAX {
            break;
        }
        let def = ctx.func.insts[vm.def as usize];
        let ops = ctx.func.inst_raw_operands(&def);
        let next = match def.op {
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if let Some(c) = ctx.const_int_val(b)
                    && ((c as u64) & mask) == mask
                {
                    Some(a)
                } else if let Some(c) = ctx.const_int_val(a)
                    && ((c as u64) & mask) == mask
                {
                    Some(b)
                } else {
                    None
                }
            }
            Opcode::Trunc | Opcode::ZExt | Opcode::SExt if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if matches!(
                    ctx.val_ty(src),
                    TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR
                ) {
                    Some(src)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(cand) = next
            && matches!(ctx.val_reps.get(cand.index()), Some(ValRep::Single(_)))
        {
            rhs_v = cand;
        } else {
            break;
        }
    }
    rhs_v
}

/// If `src_v` is a same-block `LShr(base_v, k)` where `(raw_mask << k)` fits in a positive
/// 31-bit immediate (`1..=0x7fff_ffff`) without shifting any set bit off the top, returns
/// `(base_v, (raw_mask << k) as i32)` so `((base >> k) & mask) ==/!= 0` folds to `test base, mask<<k`.
fn peel_lshr_const_test(
    ctx: &LowerCtx<'_>,
    src_v: ValueId,
    raw_mask: u128,
    ty: TypeId,
) -> Option<(ValueId, i32)> {
    let bits = ty.int_bits()? as u32;
    if raw_mask == 0 || raw_mask > 0x7fff_ffff {
        return None;
    }
    let def = ctx.same_block_def(src_v)?;
    if def.op != Opcode::LShr {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let (base_v, sh_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let k = ctx.const_int_val(sh_v)?;
    if k == 0 || k >= u128::from(bits) || k >= 31 {
        return None;
    }
    let k32 = k as u32;
    let shifted = raw_mask.checked_shl(k32)?;
    if shifted <= 0x7fff_ffff && (shifted >> k32) == raw_mask && shifted < (1u128 << bits) {
        Some((base_v, shifted as i32))
    } else {
        None
    }
}

/// Fuses `ICmp(Eq | Ne, And(x, imm32 | y), 0)`, `ICmp(Eq | Ne, And(x, 1<<k), 1<<k)`, and
/// `ICmp(Eq | Ne, And(LShr(x, k), mask), 0)` directly into `MKind::Test` (letting VCode DCE
/// delete the dead `And`/`LShr`), and reuses flags from an immediately preceding flag-setting
/// `And`/`Or`/`Xor` (all signed/eq preds, since `OF=0`) or `Add`/`Sub` (`Eq`/`Ne`) on `Cmp(_, 0)`.
pub(super) fn try_emit_icmp_zero_flags(
    ctx: &mut LowerCtx<'_>,
    icmp_res: ValueId,
    lhs_v: ValueId,
    rhs_v: ValueId,
    ty: TypeId,
    size: GprSize,
    pred: ICmpPred,
) -> Result<Option<Cc>, CodegenError> {
    if let Some(cc) =
        super::scalar_peep::try_emit_fused_atomic_branch_flags(ctx, lhs_v, rhs_v, ty, size, pred)?
    {
        return Ok(Some(cc));
    }
    if let Some(cc) =
        super::super::simd::simd_ptest::try_emit_vec_test_zero_flags(ctx, lhs_v, rhs_v, ty, pred)?
    {
        return Ok(Some(cc));
    }
    // Reuse `ZF` directly from an immediately preceding same-block `Xor(lhs, rhs)`
    // (`(a ^ b) == 0` iff `a == b`, allowing at most one intervening `MovExtend`), eliminating
    // a redundant `cmp a, b` after `InstCombine` canonicalized `(a ^ b) == 0 -> a == b`
    // without disturbing `Sub`+`MovImm(0)` xor-zeroing or `cmp+jcc` macro-fusion elsewhere.
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        let blk_start = ctx.vcode.blocks[ctx.cur_mblock as usize].start as usize;
        if ctx.vcode.insts.len() > blk_start
            && ctx.const_int_val(lhs_v).is_none()
            && ctx.const_int_val(rhs_v).is_none()
            && let (Ok(lr), Ok(rr)) = (ctx.val_reg(lhs_v), ctx.val_reg(rhs_v))
        {
            let mut scan = ctx.vcode.insts.len() - 1;
            for _ in 0..=1 {
                let kind = &ctx.vcode.insts[scan].kind;
                if matches!(kind, MKind::AluRR { op: AluOp::Xor, size: s } if *s == size) {
                    let ops = ctx.vcode.inst_ops(wz_regalloc::Inst(scan as u32));
                    if ops.len() >= 2 {
                        let (u0, u1) = (ops[0].vreg(), ops[1].vreg());
                        if (u0 == Some(lr) && u1 == Some(rr)) || (u0 == Some(rr) && u1 == Some(lr)) {
                            return Ok(Some(icmp_to_cc(pred)));
                        }
                    }
                    break;
                }
                if scan == blk_start || !matches!(kind, MKind::MovExtend { .. }) {
                    break;
                }
                scan -= 1;
            }
        }
    }
    // 0. Fold `(x & single_bit) == single_bit` / `!= single_bit` into `test x, single_bit`
    //    (with inverted Eq/Ne sense), also peeling `LShr(base, k)`.
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
        && let Some(rhs_c) = ctx.const_int_val(rhs_v)
        && rhs_c.is_power_of_two()
        && rhs_c <= 0x7fff_ffff
        && let Some(def) = ctx.same_block_def(lhs_v)
        && def.op == Opcode::And
    {
        let ops = ctx.func.inst_raw_operands(&def);
        if ops.len() >= 2 {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let matched = if ctx.const_int_val(b) == Some(rhs_c) {
                Some(a)
            } else if ctx.const_int_val(a) == Some(rhs_c) {
                Some(b)
            } else {
                None
            };
            if let Some(src_v) = matched {
                let inv_pred = if pred == ICmpPred::Eq {
                    ICmpPred::Ne
                } else {
                    ICmpPred::Eq
                };
                let (test_v, test_imm) =
                    peel_lshr_const_test(ctx, src_v, rhs_c, ty).unwrap_or((src_v, rhs_c as i32));
                let test_size = if size == GprSize::B64 { GprSize::B32 } else { size };
                let sr = ctx.val_reg(test_v)?;
                ctx.vcode.push_inst(
                    MKind::Test {
                        size: test_size,
                        imm: Some(test_imm),
                    },
                    &[use_any(sr)],
                );
                return Ok(Some(icmp_to_cc(inv_pred)));
            }
        }
    }
    // Fold unsigned sign-bit threshold comparisons against `i32::MAX`/`i64::MAX` or
    // `0x8000_0000`/`0x8000_0000_0000_0000` into `test x, x; js/jns` (avoids 10-byte `movabs`
    // in `clone_waker`/`Arc::clone` refcount overflow guards).
    if matches!(size, GprSize::B32 | GprSize::B64) {
        let (smax, smin) = if size == GprSize::B64 {
            (i64::MAX as u128, (1u64 << 63) as u128)
        } else {
            (i32::MAX as u128, (1u32 << 31) as u128)
        };
        let sign_cc = if let Some(rc) = ctx.const_int_val(rhs_v) {
            match pred {
                ICmpPred::Ugt if rc == smax => Some((lhs_v, Cc::S)),
                ICmpPred::Uge if rc == smin => Some((lhs_v, Cc::S)),
                ICmpPred::Ule if rc == smax => Some((lhs_v, Cc::Ns)),
                ICmpPred::Ult if rc == smin => Some((lhs_v, Cc::Ns)),
                _ => None,
            }
        } else if let Some(lc) = ctx.const_int_val(lhs_v) {
            match pred {
                ICmpPred::Ult if lc == smax => Some((rhs_v, Cc::S)),
                ICmpPred::Ule if lc == smin => Some((rhs_v, Cc::S)),
                ICmpPred::Uge if lc == smax => Some((rhs_v, Cc::Ns)),
                ICmpPred::Ugt if lc == smin => Some((rhs_v, Cc::Ns)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((v, cc)) = sign_cc {
            let r = ctx.val_reg(v)?;
            ctx.vcode
                .push_inst(MKind::Test { size, imm: None }, &[use_any(r), use_any(r)]);
            return Ok(Some(cc));
        }
    }
    if ctx.const_imm32(rhs_v, ty) != Some(0) {
        return Ok(None);
    }
    // 1. Fuse `(x & mask) == 0` / `(x & mask) != 0` into `test` (peeling `LShr(base, k)`).
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
        && let Some(def) = ctx.same_block_def(lhs_v)
        && def.op == Opcode::And
    {
        let ops = ctx.func.inst_raw_operands(&def);
        if ops.len() >= 2 {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some((src_v, raw_mask)) = ctx
                .const_int_val(b)
                .map(|m| (a, m))
                .or_else(|| ctx.const_int_val(a).map(|m| (b, m)))
            {
                if let Some((base_v, shifted_imm)) = peel_lshr_const_test(ctx, src_v, raw_mask, ty)
                {
                    let test_size = if size == GprSize::B64 { GprSize::B32 } else { size };
                    let sr = ctx.val_reg(base_v)?;
                    ctx.vcode.push_inst(
                        MKind::Test {
                            size: test_size,
                            imm: Some(shifted_imm),
                        },
                        &[use_any(sr)],
                    );
                    return Ok(Some(icmp_to_cc(pred)));
                }
                // `((x >> shift) & 1) ==/!= 0` -> `bt x, shift` (`B32`/`B64`),
                // `((x >> (bits - 1)) & 1) ==/!= 0` -> `test x, x; jns/js`,
                // `((x >> k) & 1) ==/!= 0` (`31..=62` on `B64`) -> `bt x, k`.
                if raw_mask == 1
                    && matches!(size, GprSize::B32 | GprSize::B64)
                    && let Some(sdef) = ctx.same_block_def(src_v)
                    && sdef.op == Opcode::LShr
                {
                    let sops = ctx.func.inst_raw_operands(&sdef);
                    if sops.len() >= 2 {
                        let (base_v, sh_v) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        let width_bits = if size == GprSize::B64 { 64u128 } else { 32u128 };
                        if let Some(k) = ctx.const_int_val(sh_v) {
                            if k == width_bits - 1 {
                                let br = ctx.val_reg(base_v)?;
                                ctx.vcode.push_inst(
                                    MKind::Test { size, imm: None },
                                    &[use_any(br), use_any(br)],
                                );
                                return Ok(Some(if pred == ICmpPred::Eq { Cc::Ns } else { Cc::S }));
                            }
                            if size == GprSize::B64 && (31..=62).contains(&k) {
                                let br = ctx.val_reg(base_v)?;
                                ctx.vcode.push_inst(
                                    MKind::Bt { size: GprSize::B64, imm: Some(k as u8) },
                                    &[use_any(br)],
                                );
                                return Ok(Some(if pred == ICmpPred::Eq { Cc::Ae } else { Cc::B }));
                            }
                        } else {
                            // Peel `Select(in_rng, x, _)` inside `bt mask, shift` when `icmp_res`
                            // (`pred == Ne`) is solely consumed by `And(in_rng, icmp_res)` where
                            // `in_rng` proves `x < width_bits`: x86-64 `bt r32/r64, r` masks `x`
                            // mod 32/64 in hardware (never faults), and out-of-range bits are
                            // masked out by `And(in_rng, _)`, letting VCode DCE delete `cmov` + `0`.
                            let mut bt_sh_v = sh_v;
                            if pred == ICmpPred::Ne
                                && icmp_res.is_valid()
                                && ctx.total_uses.get(icmp_res.index()).copied().unwrap_or(2) == 1
                                && let Some(sel) = ctx.same_block_def(sh_v)
                                && sel.op == Opcode::Select
                            {
                                let sel_ops = ctx.func.inst_raw_operands(&sel);
                                if sel_ops.len() >= 3 {
                                    let (in_rng, x_v) =
                                        (ValueId::new(sel_ops[0]), ValueId::new(sel_ops[1]));
                                    let rng_ok = ctx.same_block_def(in_rng).is_some_and(|rc| {
                                        if rc.op != Opcode::ICmp {
                                            return false;
                                        }
                                        let Some(rp) = ICmpPred::from_u16(rc.aux) else {
                                            return false;
                                        };
                                        let rops = ctx.func.inst_raw_operands(&rc);
                                        rops.len() >= 2
                                            && ValueId::new(rops[0]) == x_v
                                            && ctx.const_int_val(ValueId::new(rops[1])).is_some_and(
                                                |lim| match rp {
                                                    ICmpPred::Ult => lim <= width_bits,
                                                    ICmpPred::Ule => lim < width_bits,
                                                    _ => false,
                                                },
                                            )
                                    });
                                    let guarded_by_and = rng_ok
                                        && ctx.func.block_insts(ctx.cur_ir_bb).any(|iid| {
                                            let u = &ctx.func.insts[iid.index()];
                                            if u.op != Opcode::And {
                                                return false;
                                            }
                                            let uops = ctx.func.inst_raw_operands(u);
                                            uops.len() >= 2
                                                && ((uops[0] == in_rng.raw()
                                                    && uops[1] == icmp_res.raw())
                                                    || (uops[0] == icmp_res.raw()
                                                        && uops[1] == in_rng.raw()))
                                        });
                                    if guarded_by_and {
                                        bt_sh_v = x_v;
                                    }
                                }
                            }
                            // x86-64 register-register `bt r32/r64, r` masks the bit-index operand
                            // mod 32/64 in hardware, so an explicit `And(x, 31|63)` is redundant.
                            if let Some(and_def) = ctx.same_block_def(bt_sh_v)
                                && and_def.op == Opcode::And
                            {
                                let aops = ctx.func.inst_raw_operands(&and_def);
                                if aops.len() >= 2 {
                                    let (a0, a1) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                                    let mod_mask = width_bits - 1;
                                    if ctx.const_int_val(a1) == Some(mod_mask) {
                                        bt_sh_v = a0;
                                    } else if ctx.const_int_val(a0) == Some(mod_mask) {
                                        bt_sh_v = a1;
                                    }
                                }
                            }
                            let br = ctx.val_reg(base_v)?;
                            let sr = ctx.val_reg(bt_sh_v)?;
                            ctx.vcode.push_inst(
                                MKind::Bt { size, imm: None },
                                &[use_any(br), use_any(sr)],
                            );
                            return Ok(Some(if pred == ICmpPred::Eq { Cc::Ae } else { Cc::B }));
                        }
                    }
                }
                let narrow = match (size, raw_mask) {
                    (GprSize::B64, 0xFFFF_FFFF) => Some(GprSize::B32),
                    (GprSize::B32 | GprSize::B64, 0xFFFF) => Some(GprSize::B16),
                    (GprSize::B16 | GprSize::B32 | GprSize::B64, 0xFF) => Some(GprSize::B8),
                    _ => None,
                };
                if let Some(tsize) = narrow {
                    let sr = ctx.val_reg(src_v)?;
                    ctx.vcode.push_inst(
                        MKind::Test {
                            size: tsize,
                            imm: None,
                        },
                        &[use_any(sr), use_any(sr)],
                    );
                    return Ok(Some(icmp_to_cc(pred)));
                }
                if let Some(mask_imm) = ctx.const_imm32(if src_v == a { b } else { a }, ty) {
                    let sr = ctx.val_reg(src_v)?;
                    ctx.vcode.push_inst(
                        MKind::Test {
                            size,
                            imm: Some(mask_imm),
                        },
                        &[use_any(sr)],
                    );
                    return Ok(Some(icmp_to_cc(pred)));
                }
                // High-bit 64-bit masks that don't fit in `imm32` (e.g. `GLOBAL_PANIC_COUNT &
                // 0x7FFF_FFFF_FFFF_FFFF != 0` in `Mutex::lock/unlock`): avoid 10-byte `movabs`!
                if size == GprSize::B64
                    && ctx.total_uses.get(lhs_v.index()).copied().unwrap_or(2) == 1
                {
                    let mask64 = raw_mask as u64;
                    if mask64 == (1u64 << 63) {
                        let sr = ctx.val_reg(src_v)?;
                        ctx.vcode.push_inst(
                            MKind::Test {
                                size: GprSize::B64,
                                imm: None,
                            },
                            &[use_any(sr), use_any(sr)],
                        );
                        return Ok(Some(if pred == ICmpPred::Eq { Cc::Ns } else { Cc::S }));
                    }
                    if mask64.is_power_of_two() && (31..=62).contains(&mask64.trailing_zeros()) {
                        let sr = ctx.val_reg(src_v)?;
                        ctx.vcode.push_inst(
                            MKind::Bt {
                                size: GprSize::B64,
                                imm: Some(mask64.trailing_zeros() as u8),
                            },
                            &[use_any(sr)],
                        );
                        return Ok(Some(if pred == ICmpPred::Eq { Cc::Ae } else { Cc::B }));
                    }
                    if mask64 == u64::MAX >> 1 {
                        let sr = ctx.val_reg(src_v)?;
                        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                        ctx.vcode.push_inst(
                            MKind::AluRR {
                                op: AluOp::Add,
                                size: GprSize::B64,
                            },
                            &[use_any(sr), use_any(sr), def_tied(tmp, 0)],
                        );
                        return Ok(Some(icmp_to_cc(pred)));
                    }
                    if let Some(p1) = mask64.checked_add(1)
                        && p1.is_power_of_two()
                    {
                        let k = p1.trailing_zeros();
                        if (33..=62).contains(&k) {
                            let sr = ctx.val_reg(src_v)?;
                            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                            ctx.vcode.push_inst(
                                MKind::AluRI {
                                    op: AluOp::Shl,
                                    size: GprSize::B64,
                                    imm: (64 - k) as i32,
                                },
                                &[use_any(sr), def_tied(tmp, 0)],
                            );
                            return Ok(Some(icmp_to_cc(pred)));
                        }
                    }
                    if let Some(np1) = (!mask64).checked_add(1)
                        && np1.is_power_of_two()
                    {
                        let k = np1.trailing_zeros();
                        if (32..=62).contains(&k) {
                            let sr = ctx.val_reg(src_v)?;
                            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                            ctx.vcode.push_inst(
                                MKind::AluRI {
                                    op: AluOp::Shr,
                                    size: GprSize::B64,
                                    imm: k as i32,
                                },
                                &[use_any(sr), def_tied(tmp, 0)],
                            );
                            return Ok(Some(icmp_to_cc(pred)));
                        }
                    }
                }
            } else if ctx.total_uses.get(lhs_v.index()).copied().unwrap_or(2) == 1 {
                let ar = ctx.val_reg(a)?;
                let br = ctx.val_reg(b)?;
                ctx.vcode.push_inst(
                    MKind::Test { size, imm: None },
                    &[use_any(ar), use_any(br)],
                );
                return Ok(Some(icmp_to_cc(pred)));
            }
        }
    }
    // 1b. `(x >> (bits - 1)) ==/!= 0` (sign-bit extraction) -> `test x, x; jns/js`.
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
        && matches!(size, GprSize::B32 | GprSize::B64)
        && let Some(def) = ctx.same_block_def(lhs_v)
        && def.op == Opcode::LShr
    {
        let ops = ctx.func.inst_raw_operands(&def);
        let top = if size == GprSize::B64 { 63u128 } else { 31u128 };
        if ops.len() >= 2 && ctx.const_int_val(ValueId::new(ops[1])) == Some(top) {
            let br = ctx.val_reg(ValueId::new(ops[0]))?;
            ctx.vcode.push_inst(MKind::Test { size, imm: None }, &[use_any(br), use_any(br)]);
            return Ok(Some(if pred == ICmpPred::Eq { Cc::Ns } else { Cc::S }));
        }
    }
    // 2. Reuse flags from an immediately preceding `And`/`Or`/`Xor` (ZF/SF/OF=0 exact for
    //    Eq/Ne/Slt/Sge/Sle/Sgt), `Add`/`Sub`, or non-zero-count immediate `Shl`/`Shr`/`Sar`
    //    (ZF/SF exact for Eq/Ne/Slt/Sge) defining `lhs`.
    let blk_start = ctx.vcode.blocks[ctx.cur_mblock as usize].start as usize;
    if ctx.vcode.insts.len() > blk_start {
        // Scan backward past up to 8 EFLAGS-preserving instructions (e.g. a `MovImm(0)` for
        // the `ICmp`'s own zero operand, `LeaMem`, `Copy`, `Load`/`Store`, `MovExtend`) to find
        // the most recent flag-defining instruction in this block, following coalescible `Copy`s
        // back through bit-preserving casts (`ZExt` / `Bitcast` / `PtrToInt` / `IntToPtr`) or
        // `Trunc` (sound for `Eq`/`Ne` against `0` when the defining `And` mask fits in `size`).
        let mut target_vreg = ctx.val_reg(lhs_v)?;
        let mut eff_val = lhs_v;
        let mut truncated_from_wider = false;
        let mut scan_idx = ctx.vcode.insts.len() - 1;
        let mut steps = 0usize;
        while scan_idx > blk_start && steps < 8 {
            let kind = &ctx.vcode.insts[scan_idx].kind;
            if matches!(kind, MKind::Copy) {
                let mops = ctx.vcode.inst_ops(wz_regalloc::Inst(scan_idx as u32));
                if mops.len() >= 2 && mops[1].is_def() && mops[1].vreg() == Some(target_vreg) {
                    let Some(src_vreg) = mops[0].vreg() else { break };
                    let Some(def) = ctx.same_block_def(eff_val) else { break };
                    let dops = ctx.func.inst_raw_operands(&def);
                    if dops.is_empty() {
                        break;
                    }
                    match def.op {
                        Opcode::ZExt | Opcode::Bitcast | Opcode::PtrToInt | Opcode::IntToPtr => {
                            target_vreg = src_vreg;
                            eff_val = ValueId::new(dops[0]);
                        }
                        Opcode::Trunc if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) => {
                            truncated_from_wider = true;
                            target_vreg = src_vreg;
                            eff_val = ValueId::new(dops[0]);
                        }
                        _ => break,
                    }
                }
                scan_idx -= 1;
                steps += 1;
                continue;
            }
            let preserves_eflags = matches!(
                kind,
                MKind::MovImm { .. }
                    | MKind::LeaMem { .. }
                    | MKind::Load { .. }
                    | MKind::Store { .. }
                    | MKind::StoreImm { .. }
                    | MKind::MovExtend { .. }
                    | MKind::VecLoad { .. }
                    | MKind::VecStore { .. }
                    | MKind::VecConst { .. }
            );
            if !preserves_eflags {
                break;
            }
            scan_idx -= 1;
            steps += 1;
        }
        let last_idx = scan_idx;
        let max_u_for_size: Option<u64> = match size {
            GprSize::B8 => Some(0xFF),
            GprSize::B16 => Some(0xFFFF),
            GprSize::B32 => Some(0xFFFF_FFFF),
            GprSize::B64 => None,
        };
        // Also reuse `ZF` from a wider promoted `And`/`Or`/`Xor` immediate when the upper bits
        // above `size` are guaranteed zero (e.g. `vpmovmskb` + `xor r10d, 0xFFFF`, or
        // `and rbx, 0x3FF` + `trunc -> i32`).
        let narrow_zext_flag_ok = |op: AluOp, s: GprSize, imm: i32| -> bool {
            if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                return false;
            }
            let Some(max_u) = max_u_for_size else {
                return false;
            };
            if truncated_from_wider {
                return op == AluOp::And
                    && matches!(s, GprSize::B32 | GprSize::B64)
                    && imm >= 0
                    && (imm as u64) <= max_u;
            }
            if s != GprSize::B32 || !matches!(size, GprSize::B8 | GprSize::B16) {
                return false;
            }
            if (imm as u32) as u64 > max_u {
                return false;
            }
            if op == AluOp::And {
                return true;
            }
            if !matches!(op, AluOp::Or | AluOp::Xor) {
                return false;
            }
            let Some(def) = ctx.same_block_def(eff_val) else { return false };
            if def.op == Opcode::VecMovemask {
                return op == AluOp::Xor;
            }
            let ops = ctx.func.inst_raw_operands(&def);
            if ops.len() < 2 { return false; }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let src = if ctx.const_int_val(b).is_some() { a } else if ctx.const_int_val(a).is_some() { b } else { return false };
            ctx.same_block_def(src).is_some_and(|sdef| match sdef.op {
                Opcode::VecMovemask => size == GprSize::B16,
                Opcode::Load | Opcode::AtomicLoad | Opcode::ZExt => true,
                Opcode::And => {
                    let sops = ctx.func.inst_raw_operands(&sdef);
                    sops.len() >= 2
                        && (ctx.const_int_val(ValueId::new(sops[0])).is_some_and(|c| c <= u128::from(max_u))
                            || ctx.const_int_val(ValueId::new(sops[1])).is_some_and(|c| c <= u128::from(max_u)))
                }
                _ => false,
            })
        };
        let last_op = match ctx.vcode.insts[last_idx].kind {
            MKind::AluRR { op, size: s } if !truncated_from_wider && s == size => Some(op),
            MKind::AluRI { op, size: s, imm } if !truncated_from_wider && s == size => {
                if matches!(op, AluOp::Shl | AluOp::Shr | AluOp::Sar) {
                    let mask = if s == GprSize::B64 { 63u32 } else { 31u32 };
                    ((imm as u32) & mask != 0).then_some(op)
                } else {
                    Some(op)
                }
            }
            MKind::AluRI { op, size: s, imm } if narrow_zext_flag_ok(op, s, imm) => Some(op),
            _ => None,
        };
        let reused_cc = match last_op {
            Some(AluOp::And | AluOp::Or | AluOp::Xor) if matches!(
                pred,
                ICmpPred::Eq
                    | ICmpPred::Ne
                    | ICmpPred::Slt
                    | ICmpPred::Sge
                    | ICmpPred::Sle
                    | ICmpPred::Sgt
            ) => Some(icmp_to_cc(pred)),
            Some(AluOp::Add | AluOp::Sub | AluOp::Shl | AluOp::Shr | AluOp::Sar) => match pred {
                ICmpPred::Eq => Some(Cc::E),
                ICmpPred::Ne => Some(Cc::Ne),
                // `Add`/`Sub` and non-zero immediate shifts set `SF = sign_bit(res)` independently
                // of `OF`, so `res < 0` and `res >= 0` map to `Cc::S` and `Cc::Ns` without `test`.
                ICmpPred::Slt => Some(Cc::S),
                ICmpPred::Sge => Some(Cc::Ns),
                _ => None,
            },
            _ => None,
        };
        if let Some(cc) = reused_cc {
            let defines_lhs = ctx
                .vcode
                .inst_ops(wz_regalloc::Inst(last_idx as u32))
                .iter()
                .any(|o| o.is_def() && o.vreg() == Some(target_vreg));
            if defines_lhs {
                return Ok(Some(cc));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use wz_ir::{InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::SymRef;
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{MKind, ScalarFpOp};

    #[test]
    fn fmul_by_two_lowers_to_fadd_self_for_f32_and_f64() {
        for (ty, double, two_bits) in [
            (TypeId::F32, false, u128::from(2.0f32.to_bits())),
            (TypeId::F64, true, u128::from(2.0f64.to_bits())),
        ] {
            for const_lhs in [false, true] {
                let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
                let mut mb = ModuleBuilder::new(target);
                let fid = mb.declare_function("dbl", vec![ty], vec![ty], CallingConv::Win64);
                {
                    let mut fb = mb.build_function(fid);
                    let entry = fb.create_block();
                    fb.switch_to_block(entry);
                    let x = fb.param(0);
                    let two = fb.const_float_bits(ty, two_bits);
                    let res = if const_lhs {
                        fb.binop(Opcode::FMul, InstFlags::NONE, two, x)
                    } else {
                        fb.binop(Opcode::FMul, InstFlags::NONE, x, two)
                    };
                    fb.ret(&[res]);
                    fb.finish();
                }
                let module = mb.finish();
                let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1)
                    .with_pic(true);
                let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
                assert!(
                    vc.insts.iter().any(|i| matches!(
                        i.kind,
                        MKind::ScalarFp { op: ScalarFpOp::Add, double: d } if d == double
                    )),
                    "FMul by 2.0 must lower to ScalarFp::Add"
                );
                assert!(
                    !vc.insts
                        .iter()
                        .any(|i| matches!(i.kind, MKind::ScalarFpImm { op: ScalarFpOp::Mul, .. })),
                    "FMul by 2.0 must not emit constant-pool multiply"
                );
            }
        }
    }

    #[test]
    fn abs_branchless_select_lowers_to_hw_max_without_blend() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("absf", vec![TypeId::F64], vec![TypeId::F64], CallingConv::Win64);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let z = fb.const_zero(TypeId::F64);
            let nx = fb.unop(Opcode::FNeg, InstFlags::NONE, x);
            let lt = fb.fcmp(wz_ir::FCmpPred::Olt, x, z);
            let res = fb.select(lt, nx, x);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::ScalarFp { op: ScalarFpOp::HwMax, double: true }
            )),
            "expected select(x < 0.0, -x, x) to lower to HwMax(-x, x)"
        );
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::ScalarFpBlend { .. })),
            "select(x < 0.0, -x, x) must not emit ScalarFpBlend"
        );
    }

    #[test]
    fn bit_test_sign_flip_select_lowers_to_shl_and_xor() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "flip_bit",
            vec![TypeId::I64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let h = fb.param(0);
            let x = fb.param(1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c0 = fb.const_int(TypeId::I64, 0);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, h, c2);
            let is_zero = fb.icmp(wz_ir::ICmpPred::Eq, masked, c0);
            let nx = fb.unop(Opcode::FNeg, InstFlags::NONE, x);
            let res = fb.select(is_zero, x, nx);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI { op: super::AluOp::Shl, size: super::GprSize::B64, imm: 62 }
            )),
            "expected direct shl 62 for (h & 2) == 0 ? x : -x: {:?}",
            vc.insts.iter().map(|i| &i.kind).collect::<Vec<_>>()
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::VecArith {
                    op: super::VecArithOp::Xor,
                    width: super::VecWidth::V128,
                    lane: wz_ir::LaneType::F64
                }
            )),
            "expected V128 Xor sign-flip"
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(i.kind, MKind::ScalarFpBlend { .. })),
            "sign-flip select must not emit ScalarFpBlend"
        );
    }

    #[test]
    fn bt_peels_redundant_mod64_and_mask() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bt_mod64",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (word, idx) = (fb.param(0), fb.param(1));
            let k63 = fb.const_int(TypeId::I64, 63);
            let k1 = fb.const_int(TypeId::I64, 1);
            let k0 = fb.const_int(TypeId::I64, 0);
            let sh = fb.binop(Opcode::And, InstFlags::NONE, idx, k63);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, word, sh);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, k1);
            let res = fb.icmp(wz_ir::ICmpPred::Ne, bit, k0);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::Bt { size: super::GprSize::B64, imm: None })),
            "expected register-register Bt"
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI { op: super::AluOp::And, imm: 63, .. }
            )),
            "redundant `and idx, 63` must be peeled before `bt` and DCEd"
        );
    }
}
