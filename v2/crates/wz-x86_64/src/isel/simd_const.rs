//! Constant-RHS vector arithmetic folding (`MKind::VecArithConst`) and `V256 <-> V128`
//! half-extract / concat recognition for `wz-x86_64`.

use wz_ir::{ConstData, Inst, LaneType, Opcode, TypeId, ValueFlags, ValueId};
use wz_regalloc::RegClass;

use crate::CodegenError;
use crate::enc::regs::VecWidth;
use crate::vcode::{MKind, VecArithOp, def_any, def_tied, use_any};

use super::LowerCtx;

/// Extracts a 64-byte constant vector payload if `v` is defined in any dominating block as a
/// `ConstVec` or as `VecSplat(ConstFloat | ConstInt | ConstZero)`.
fn const_vec_bytes(
    ctx: &LowerCtx<'_>,
    v: ValueId,
    width: VecWidth,
    lane: LaneType,
) -> Option<[u8; 64]> {
    let m = ctx.func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def = *ctx.func.insts.get(m.def as usize)?;
    let nbytes = width.bytes() as usize;
    match def.op {
        Opcode::ConstVec => {
            let ConstData::Vec { bytes, len } = *ctx.func.aux_consts.get(def.ops_start as usize)?
            else {
                return None;
            };
            if usize::from(len) < nbytes {
                return None;
            }
            Some(bytes)
        }
        Opcode::VecSplat => {
            let scalar_v = ValueId::new(*ctx.func.inst_raw_operands(&def).first()?);
            let m = ctx.func.value_meta(scalar_v)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let sdef = ctx.func.insts[m.def as usize];
            let lane_bytes: [u8; 8] = match sdef.op {
                Opcode::ConstZero => [0u8; 8],
                Opcode::ConstInt => (ctx.const_int_val(scalar_v)? as u64).to_le_bytes(),
                Opcode::ConstFloat => match *ctx.func.aux_consts.get(sdef.ops_start as usize)? {
                    ConstData::Float(bits) => (bits as u64).to_le_bytes(),
                    _ => return None,
                },
                _ => return None,
            };
            let lsz = lane.bytes() as usize;
            let lanes = nbytes / lsz;
            let mut out = [0u8; 64];
            for k in 0..lanes {
                out[k * lsz..(k + 1) * lsz].copy_from_slice(&lane_bytes[..lsz]);
            }
            Some(out)
        }
        _ => None,
    }
}

fn fp_const_has_nan(bytes: &[u8; 64], width: VecWidth, lane: LaneType) -> bool {
    let n = width.bytes() as usize;
    match lane {
        LaneType::F32 => bytes[..n]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|&c| f32::from_bits(u32::from_le_bytes(c)).is_nan()),
        LaneType::F64 => bytes[..n]
            .as_chunks::<8>()
            .0
            .iter()
            .any(|&c| f64::from_bits(u64::from_le_bytes(c)).is_nan()),
        _ => false,
    }
}

fn supports_const_mem_op(
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    f: wz_target::X86_64Features,
) -> bool {
    if !matches!(width, VecWidth::V128 | VecWidth::V256) {
        return false;
    }
    let use_vex = f.supports_avx() && (width == VecWidth::V256 || !lane.is_int() || f.supports_avx2());
    if width == VecWidth::V256 && !use_vex {
        return false;
    }
    match (op, lane) {
        (VecArithOp::Add | VecArithOp::Sub | VecArithOp::Mul | VecArithOp::Div, LaneType::F32 | LaneType::F64) => true,
        (VecArithOp::Add | VecArithOp::Sub, LaneType::I8 | LaneType::I16 | LaneType::I32 | LaneType::I64) => {
            !lane.is_int() || width == VecWidth::V128 || f.supports_avx2()
        }
        (VecArithOp::Mul, LaneType::I16) => width == VecWidth::V128 || f.supports_avx2(),
        (VecArithOp::Mul, LaneType::I32) => {
            if width == VecWidth::V256 {
                f.supports_avx2()
            } else {
                use_vex || f.sse41
            }
        }
        (VecArithOp::And | VecArithOp::Or | VecArithOp::Xor, _) => true,
        _ => false,
    }
}

/// Folds a VEX binary vector FP op whose single-use RHS is a folded `Load` (`MKind::VecArithMem`),
/// or whose constant RHS (or commutative non-NaN LHS) is a `.rodata` constant (`MKind::VecArithConst`).
pub(super) fn try_lower_vec_arith_const(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
) -> Result<bool, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return Ok(false);
    }
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    // 1. Fold single-use same-block RHS `Load` into `VecArithMem` (must run before `VecArithConst`
    // because the `Load` was skipped during block lowering whenever marked in `folded_fp_loads`).
    if ctx.folded_fp_loads.contains(&rhs_v)
        && ctx.features.supports_avx()
        && matches!(width, VecWidth::V128 | VecWidth::V256)
        && matches!(lane, LaneType::F32 | LaneType::F64)
        && matches!(
            op,
            VecArithOp::Add | VecArithOp::Sub | VecArithOp::Mul | VecArithOp::Div
        )
        && let Some(load_def) = ctx.same_block_def(rhs_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, mut mops) = ctx.lower_addr(ptr)?;
        let a = ctx.val_reg(lhs_v)?;
        let dst = ctx.val_reg(inst.result)?;
        mops.push(use_any(a));
        mops.push(def_any(dst));
        ctx.vcode.push_inst(
            MKind::VecArithMem {
                op,
                width,
                lane,
                addr,
            },
            &mops,
        );
        return Ok(true);
    }
    if !supports_const_mem_op(op, width, lane, ctx.features) {
        return Ok(false);
    }
    let is_comm = matches!(
        op,
        VecArithOp::Add | VecArithOp::Mul | VecArithOp::And | VecArithOp::Or | VecArithOp::Xor
    );
    let chosen = if let Some(bytes) = const_vec_bytes(ctx, rhs_v, width, lane) {
        Some((lhs_v, bytes))
    } else if is_comm
        && let Some(bytes) = const_vec_bytes(ctx, lhs_v, width, lane)
        && (!lane.is_float() || !fp_const_has_nan(&bytes, width, lane))
    {
        Some((rhs_v, bytes))
    } else {
        None
    };
    let Some((reg_v, bytes)) = chosen else {
        return Ok(false);
    };
    let n = width.bytes() as usize;
    // All-zero constants materialize via 0-latency `vxorps`/`vpxor` in a register; avoid
    // turning `x ^ 0` / `x + 0` into a constant-pool memory load.
    if bytes[..n].iter().all(|&b| b == 0) {
        return Ok(false);
    }
    let a = ctx.val_reg(reg_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    };
    ctx.vcode.push_inst(
        MKind::VecArithConst {
            op,
            width,
            lane,
            bytes: Box::new(bytes),
        },
        &[use_any(a), d],
    );
    Ok(true)
}

/// Fuses `VecInsertLane(VecSplat(VecExtractLane(v256, 0/2)), 1, VecExtractLane(v256, 1/3))`
/// or `VecInsertLane(VecInsertLane(_, 0, VecExtractLane(v256, 0/2)), 1, VecExtractLane(v256, 1/3))`
/// (and symmetric lane order `1` then `0`) on `V128_F64`/`V128_I64` into a single `ExtractLo128`
/// (free / 1 move) or `ExtractHi128` (`vextractf128` / `vextracti128`) instruction.
pub(super) fn try_lower_extract_v256_half(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
) -> Result<bool, CodegenError> {
    if width != VecWidth::V128
        || !matches!(lane, LaneType::F64 | LaneType::I64)
        || inst.aux > 1
        || !ctx.features.supports_avx()
    {
        return Ok(false);
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return Ok(false);
    }
    let Some(prev) = ctx.same_block_def(ValueId::new(ops[0])) else {
        return Ok(false);
    };
    let (lo_v, hi_v) = if inst.aux == 1 {
        let prev_lo = match prev.op {
            Opcode::VecSplat => ctx.func.inst_raw_operands(&prev).first().copied(),
            Opcode::VecInsertLane if prev.aux == 0 => {
                ctx.func.inst_raw_operands(&prev).get(1).copied()
            }
            _ => None,
        };
        let Some(lo_raw) = prev_lo else {
            return Ok(false);
        };
        (ValueId::new(lo_raw), ValueId::new(ops[1]))
    } else if prev.op == Opcode::VecInsertLane && prev.aux == 1 {
        let Some(&hi_raw) = ctx.func.inst_raw_operands(&prev).get(1) else {
            return Ok(false);
        };
        (ValueId::new(ops[1]), ValueId::new(hi_raw))
    } else {
        return Ok(false);
    };
    let Some(ex0) = ctx.same_block_def(lo_v) else {
        return Ok(false);
    };
    let Some(ex1) = ctx.same_block_def(hi_v) else {
        return Ok(false);
    };
    if ex0.op != Opcode::VecExtractLane || ex1.op != Opcode::VecExtractLane {
        return Ok(false);
    }
    let (Some(&s0), Some(&s1)) = (
        ctx.func.inst_raw_operands(&ex0).first(),
        ctx.func.inst_raw_operands(&ex1).first(),
    ) else {
        return Ok(false);
    };
    if s0 != s1 {
        return Ok(false);
    }
    let src_v = ValueId::new(s0);
    let expected_ty = if lane == LaneType::F64 {
        TypeId::V256_F64
    } else {
        TypeId::V256_I64
    };
    if ctx.val_ty(src_v) != expected_ty {
        return Ok(false);
    }
    let op = match (ex0.aux, ex1.aux) {
        (0, 1) => VecArithOp::ExtractLo128,
        (2, 3) => VecArithOp::ExtractHi128,
        _ => return Ok(false),
    };
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let _ = RegClass::Vec128;
    ctx.vcode.push_inst(
        MKind::VecArith {
            op,
            width: VecWidth::V128,
            lane,
        },
        &[use_any(src), def_any(dst)],
    );
    Ok(true)
}
