//! Wide-SIMD (`V128` / `V256` / `V512`) instruction selection for `wz-x86_64`
//! (`07-wz-x86_64.md` §2, Gate G2).

use wz_ir::{
    ConstData, FCmpPred, ICmpPred, Inst, InstFlags, LaneType, Opcode, TypeId, ValueId,
    VecWidth as IrVecWidth,
};
use wz_regalloc::{Constraint, Operand, RegClass};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::regs::VecWidth;
use crate::simd::{FallbackStrategy, ShuffleOp, plan_shuffle, plan_touches_eflags};
use crate::vcode::{
    MKind, ScalarFpOp, VecArithOp, VecCmpPred, VecReduceOp, def_any, def_tied, early_clobber_any,
    use_any,
};

#[path = "simd_const.rs"]
mod simd_const;

use super::LowerCtx;

/// Translates an IR [`IrVecWidth`] to a machine [`VecWidth`], enforcing compile-time
/// `AVX` / `AVX-512F` feature legality (`07-wz-x86_64.md` §2.2).
pub(super) fn ir_vec_width(
    w: IrVecWidth,
    features: X86_64Features,
) -> Result<VecWidth, CodegenError> {
    match w {
        IrVecWidth::V128 => Ok(VecWidth::V128),
        IrVecWidth::V256 => {
            if features.supports_avx() {
                Ok(VecWidth::V256)
            } else {
                Err(CodegenError::unsupported("V256 SIMD without AVX"))
            }
        }
        IrVecWidth::V512 => {
            if features.supports_avx512() {
                Ok(VecWidth::V512)
            } else {
                Err(CodegenError::unsupported("V512 SIMD without AVX-512F"))
            }
        }
    }
}

fn vec_type_info(
    ty: TypeId,
    features: X86_64Features,
    require_int_avx2: bool,
) -> Result<(VecWidth, LaneType, u8), CodegenError> {
    let (ir_w, lane, lanes) = ty
        .vec_info()
        .ok_or_else(|| CodegenError::new(format!("wz-x86_64: expected vector type, got {ty}")))?;
    if lane == LaneType::F16 {
        return Err(CodegenError::unsupported("f16 SIMD lane"));
    }
    let width = ir_vec_width(ir_w, features)?;
    if require_int_avx2 && width == VecWidth::V256 && lane.is_int() && !features.supports_avx2() {
        return Err(CodegenError::unsupported(
            "256-bit integer SIMD without AVX2",
        ));
    }
    Ok((width, lane, lanes))
}

fn vec_reg_class(width: VecWidth) -> RegClass {
    match width {
        VecWidth::V128 => RegClass::Vec128,
        VecWidth::V256 => RegClass::Vec256,
        VecWidth::V512 => RegClass::Vec512,
    }
}

/// Returns `true` if `features` supports native hardware vector FMA at `width`.
pub(crate) fn has_hw_vec_fma(width: VecWidth, f: X86_64Features) -> bool {
    match width {
        VecWidth::V512 => f.supports_avx512(),
        VecWidth::V128 | VecWidth::V256 => {
            (f.fma && f.supports_avx()) || (f.supports_avx512() && f.avx512vl)
        }
    }
}

fn has_hw_vec_round(width: VecWidth, f: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => f.sse41 || f.supports_avx() || f.supports_avx512(),
        VecWidth::V256 => f.supports_avx() || f.supports_avx512(),
        VecWidth::V512 => f.supports_avx512(),
    }
}

fn vec_binop_def(ctx: &LowerCtx<'_>, dst: wz_regalloc::VReg) -> Operand {
    if ctx.features.supports_avx() {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    }
}

pub(super) fn lower_simd_inst(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    match inst.op {
        Opcode::ConstVec => lower_const_vec(ctx, inst),
        Opcode::VecSplat => lower_vec_splat(ctx, inst),
        Opcode::VecExtractLane => lower_vec_extract_lane(ctx, inst),
        Opcode::VecInsertLane => lower_vec_insert_lane(ctx, inst),
        Opcode::VecShuffle => lower_vec_shuffle(ctx, inst),
        Opcode::VecMovemask => lower_vec_movemask(ctx, inst),
        Opcode::VecSelect => lower_vec_select(ctx, inst),
        Opcode::VecPopcnt => lower_vec_popcnt(ctx, inst),
        Opcode::VecSDot | Opcode::VecUDot => lower_vec_dot(ctx, inst),
        Opcode::VecSadZero => lower_vec_sad_zero(ctx, inst),
        Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => lower_vec_reduce(ctx, inst),
        Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FMin
        | Opcode::FMax => lower_vec_binop(ctx, inst),
        Opcode::Neg | Opcode::FNeg | Opcode::FAbs | Opcode::FSqrt => lower_vec_unop(ctx, inst),
        Opcode::Not => lower_vec_not(ctx, inst),
        Opcode::Clz => lower_vec_clz(ctx, inst),
        Opcode::Fma => lower_vec_fma(ctx, inst),
        Opcode::ICmp => lower_vec_icmp(ctx, inst),
        Opcode::FCmp => lower_vec_fcmp(ctx, inst),
        Opcode::Load => lower_vec_load(ctx, inst),
        Opcode::Store => lower_vec_store(ctx, inst),
        Opcode::VecMaskedLoad => lower_vec_masked_load(ctx, inst),
        Opcode::VecMaskedStore => lower_vec_masked_store(ctx, inst),
        Opcode::VecSwizzle => lower_vec_swizzle(ctx, inst),
        other => Err(CodegenError::unsupported(other.as_str())),
    }
}

fn lower_const_vec(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(ty, ctx.features, false)?;
    let ConstData::Vec { bytes, .. } = ctx
        .func
        .aux_consts
        .get(inst.ops_start as usize)
        .copied()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ConstVec index".to_owned()))?
    else {
        return Err(CodegenError::new(
            "wz-x86_64: ConstVec aux mismatch".to_owned(),
        ));
    };
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecConst {
            width,
            fp: lane.is_float(),
            bytes: Box::new(bytes),
        },
        &[def_any(dst)],
    );
    Ok(())
}

fn lower_vec_splat(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, lanes) = vec_type_info(ty, ctx.features, true)?;
    let scalar_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let dst = ctx.val_reg(inst.result)?;
    // Fold `VecSplat(ConstFloat / ConstInt / ConstZero)` directly into a rematerializable
    // `MKind::VecConst` so constant broadcasts load directly from an aligned vector pool entry
    // (or zero via `vxorps`) instead of emitting scalar load + `vmovddup`/`vbroadcast*`.
    if let Some(m) = ctx.func.value_meta(scalar_v)
        && !m.flags.contains(wz_ir::ValueFlags::IS_PARAM)
    {
        let def = ctx.func.insts[m.def as usize];
        let lane_bytes: Option<[u8; 8]> = match def.op {
            Opcode::ConstZero => Some([0u8; 8]),
            Opcode::ConstInt => ctx
                .const_int_val(scalar_v)
                .map(|v| (v as u64).to_le_bytes()),
            Opcode::ConstFloat => ctx.func.aux_consts.get(def.ops_start as usize).and_then(|c| {
                match *c {
                    ConstData::Float(bits) => Some((bits as u64).to_le_bytes()),
                    _ => None,
                }
            }),
            _ => None,
        };
        if let Some(lb) = lane_bytes {
            let lsz = lane.bytes() as usize;
            let mut bytes = [0u8; 64];
            for k in 0..(lanes as usize) {
                bytes[k * lsz..(k + 1) * lsz].copy_from_slice(&lb[..lsz]);
            }
            ctx.vcode.push_inst(
                MKind::VecConst {
                    width,
                    fp: lane.is_float(),
                    bytes: Box::new(bytes),
                },
                &[def_any(dst)],
            );
            return Ok(());
        }
    }
    let scalar = ctx.val_reg(scalar_v)?;
    ctx.vcode.push_inst(
        MKind::VecSplat { width, lane },
        &[use_any(scalar), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_extract_lane(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let vec_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let (width, lane, lanes) = vec_type_info(ctx.val_ty(vec_v), ctx.features, false)?;
    if lane == LaneType::I8 && !ctx.features.sse41 {
        // Baseline SSE2 i8 extract uses `shr`/`and`, which clobber EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    let index = inst.aux as u8;
    if index >= lanes {
        return Err(CodegenError::new(format!(
            "wz-x86_64: VecExtractLane index {index} out of range (lanes={lanes})"
        )));
    }
    let vec = ctx.val_reg(vec_v)?;
    let dst = ctx.val_reg(inst.result)?;
    // Scalar `f32`/`f64` values live in lane 0 of `Vec128`, so lane-0 extract is a coalescible copy.
    if width == VecWidth::V128 && matches!(lane, LaneType::F32 | LaneType::F64) && index == 0 {
        ctx.vcode.push_inst(MKind::Copy, &[use_any(vec), def_any(dst)]);
        return Ok(());
    }
    ctx.vcode.push_inst(
        MKind::VecExtractLane { width, lane, index },
        &[use_any(vec), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_insert_lane(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let mut vec_v = ValueId::new(ops[0]);
    let scalar_v = ValueId::new(ops[1]);
    let (width, lane, lanes) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    let index = inst.aux as u8;
    if index >= lanes {
        return Err(CodegenError::new(format!(
            "wz-x86_64: VecInsertLane index {index} out of range (lanes={lanes})"
        )));
    }
    let direct_xmm_fp = width == VecWidth::V128
        && !ctx.features.supports_avx512()
        && (lane == LaneType::F64
            || (lane == LaneType::F32 && index == 0 && !ctx.features.supports_avx()));
    if !ctx.features.sse41 && lane != LaneType::I16 && !direct_xmm_fp {
        // Baseline SSE2 insert fallbacks use GPR shift/mask/rotate ops that clobber EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    if simd_const::try_lower_extract_v256_half(ctx, inst, width, lane)? {
        return Ok(());
    }
    if let Some((lo_v, hi_v)) = match_vec_concat_halves(ctx, inst, width, lane, lanes) {
        let lo = ctx.val_reg(lo_v)?;
        let hi = ctx.val_reg(hi_v)?;
        let dst = ctx.val_reg(inst.result)?;
        ctx.vcode.push_inst(
            MKind::VecArith {
                op: VecArithOp::ConcatHalves,
                width,
                lane,
            },
            &[use_any(lo), use_any(hi), def_any(dst)],
        );
        return Ok(());
    }
    // `VecInsertLane(VecSplat(lo_f64), 1, hi_f64)` only needs `lo_f64`'s lane 0 for
    // `(v)punpcklqdq`, letting VCode DCE eliminate the redundant `pshufd` splat.
    // Furthermore, if `lo_f64 == VecExtractLane(v, 0)` and `hi_f64 == VecExtractLane(v, 1)`
    // from the same `V128_F64` vector `v`, the whole repack is an identity `Copy(v)`.
    if width == VecWidth::V128
        && lane == LaneType::F64
        && index == 1
        && !ctx.features.supports_avx512()
        && let Some(splat) = ctx.same_block_def(vec_v)
        && splat.op == Opcode::VecSplat
        && let Some(&lo_raw) = ctx.func.inst_raw_operands(&splat).first()
        && ctx.val_ty(ValueId::new(lo_raw)) == TypeId::F64
    {
        let lo_v = ValueId::new(lo_raw);
        if let Some(ex0) = ctx.same_block_def(lo_v)
            && ex0.op == Opcode::VecExtractLane
            && ex0.aux == 0
            && let Some(ex1) = ctx.same_block_def(scalar_v)
            && ex1.op == Opcode::VecExtractLane
            && ex1.aux == 1
            && let (Some(&s0), Some(&s1)) = (
                ctx.func.inst_raw_operands(&ex0).first(),
                ctx.func.inst_raw_operands(&ex1).first(),
            )
            && s0 == s1
            && ctx.val_ty(ValueId::new(s0)) == TypeId::V128_F64
        {
            let src = ctx.val_reg(ValueId::new(s0))?;
            let dst = ctx.val_reg(inst.result)?;
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
            return Ok(());
        }
        vec_v = lo_v;
    }
    let vec = ctx.val_reg(vec_v)?;
    let scalar = ctx.val_reg(scalar_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let dst_op = if ctx.features.supports_avx()
        && !ctx.features.supports_avx512()
        && width == VecWidth::V128
        && lane == LaneType::F64
    {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    };
    ctx.vcode.push_inst(
        MKind::VecInsertLane { width, lane, index },
        &[use_any(vec), use_any(scalar), dst_op],
    );
    Ok(())
}

fn lower_vec_shuffle(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if super::simd_zext::try_lower_vec_load_zext(
        ctx,
        inst,
        super::simd_zext::match_v128_byte_zext_load(ctx, inst),
    )? {
        return Ok(());
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let a_v = ValueId::new(ops[0]);
    let b_v = ValueId::new(ops[1]);
    let (width, lane, lanes) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    let sm = ctx
        .func
        .aux_shuffles
        .get(inst.aux as usize)
        .copied()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ShuffleMask index".to_owned()))?;
    if sm.as_slice().len() != usize::from(lanes) {
        return Err(CodegenError::new(format!(
            "wz-x86_64: VecShuffle mask len {} != lanes {lanes}",
            sm.as_slice().len()
        )));
    }
    let limit = 2u16 * u16::from(lanes);
    let is_zero_v = |v: ValueId| -> bool {
        let mut cur = v;
        for _ in 0..4 {
            let Some(m) = ctx.func.value_meta(cur) else {
                return false;
            };
            if m.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return false;
            }
            let Some(di) = ctx.func.insts.get(m.def as usize) else {
                return false;
            };
            match di.op {
                Opcode::ConstZero => return true,
                Opcode::Bitcast => {
                    let dops = ctx.func.inst_raw_operands(di);
                    if dops.is_empty() {
                        return false;
                    }
                    cur = ValueId::new(dops[0]);
                }
                _ => return false,
            }
        }
        false
    };
    let fold_zero_v256_i16 = width == VecWidth::V256
        && ctx.features.supports_avx2()
        && lane == LaneType::I16;
    let a_zero = fold_zero_v256_i16 && is_zero_v(a_v);
    let b_zero = fold_zero_v256_i16 && is_zero_v(b_v);
    let mask_i16: Vec<i16> = sm
        .as_slice()
        .iter()
        .map(|&m| {
            let mu = u16::from(m);
            if mu >= limit || (a_zero && mu < u16::from(lanes)) || (b_zero && mu >= u16::from(lanes))
            {
                -1
            } else {
                i16::from(m)
            }
        })
        .collect();
    let plan = plan_shuffle(width, lane.bytes() as u8, &mask_i16, ctx.features);
    if plan_touches_eflags(&plan) {
        // Only the `Sse2ScalarPack` fallback emits GPR shifts/masks that clobber EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    let needs_early_clobber = plan.ops.iter().any(|op| {
        matches!(
            op,
            ShuffleOp::CrossLaneFallback {
                strategy: FallbackStrategy::Sse2ScalarPack
                    | FallbackStrategy::Avx2Perm2i128PshufbOr
                    | FallbackStrategy::Avx512MaskZeroPerm,
                ..
            }
        )
    });
    let a = ctx.val_reg(a_v)?;
    let b = ctx.val_reg(b_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let d = if needs_early_clobber {
        early_clobber_any(dst)
    } else {
        def_any(dst)
    };
    ctx.vcode.push_inst(
        MKind::VecShuffle {
            width,
            plan: Box::new(plan),
        },
        &[use_any(a), use_any(b), d],
    );
    Ok(())
}

fn lower_vec_movemask(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let vec_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let (width, lane, _) = vec_type_info(ctx.val_ty(vec_v), ctx.features, true)?;
    let vec = ctx.val_reg(vec_v)?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecMovemask { width, lane },
        &[use_any(vec), def_any(dst)],
    );
    Ok(())
}

/// Matches `VecSelect(ICmp(pred, a, b), a, b)` (or `(b, a)`) when the target
/// supports a single packed integer min/max instruction (`pminub`/`pmaxub`/`pminsw`/`pmaxsw`
/// on baseline SSE2; all `I8`/`I16`/`I32` signed & unsigned on SSE4.1+/AVX2+).
pub(super) fn match_vec_minmax(
    ctx: &LowerCtx<'_>,
    inst: Inst,
) -> Option<(ValueId, VecArithOp, VecWidth, LaneType, ValueId, ValueId)> {
    if inst.op != Opcode::VecSelect || inst.flags.contains(InstFlags::MSB_SELECT) {
        return None;
    }
    let res_ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(res_ty, ctx.features, true).ok()?;
    if !lane.is_int() || lane == LaneType::I64 {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 3 {
        return None;
    }
    let mask = ValueId::new(ops[0]);
    if ctx.total_uses.get(mask.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let cmp_inst = ctx.same_block_def(mask)?;
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let cops = ctx.func.inst_raw_operands(&cmp_inst);
    if cops.len() < 2 {
        return None;
    }
    let a = ValueId::new(cops[0]);
    let b = ValueId::new(cops[1]);
    if ctx.val_ty(a) != res_ty || ctx.val_ty(b) != res_ty {
        return None;
    }
    let t = ValueId::new(ops[1]);
    let f = ValueId::new(ops[2]);
    let op = if t == a && f == b {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => VecArithOp::Min,
            ICmpPred::Sgt | ICmpPred::Sge => VecArithOp::Max,
            ICmpPred::Ult | ICmpPred::Ule => VecArithOp::UMin,
            ICmpPred::Ugt | ICmpPred::Uge => VecArithOp::UMax,
            _ => return None,
        }
    } else if t == b && f == a {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => VecArithOp::Max,
            ICmpPred::Sgt | ICmpPred::Sge => VecArithOp::Min,
            ICmpPred::Ult | ICmpPred::Ule => VecArithOp::UMax,
            ICmpPred::Ugt | ICmpPred::Uge => VecArithOp::UMin,
            _ => return None,
        }
    } else {
        return None;
    };
    let supported = match width {
        VecWidth::V512 => match lane {
            LaneType::I32 => ctx.features.supports_avx512(),
            LaneType::I8 | LaneType::I16 => ctx.features.supports_avx512() && ctx.features.avx512bw,
            _ => false,
        },
        VecWidth::V256 => ctx.features.supports_avx2(),
        VecWidth::V128 => {
            if ctx.features.sse41 || ctx.features.supports_avx2() {
                true
            } else {
                matches!(
                    (op, lane),
                    (VecArithOp::UMin | VecArithOp::UMax, LaneType::I8)
                        | (VecArithOp::Min | VecArithOp::Max, LaneType::I16)
                )
            }
        }
    };
    if !supported {
        return None;
    }
    Some((mask, op, width, lane, a, b))
}

fn lower_vec_select(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if let Some((mask_v, op, width, lane, a_v, b_v)) = match_vec_minmax(ctx, inst)
        && ctx.fused_select_conds.contains(&mask_v)
    {
        let a = ctx.val_reg(a_v)?;
        let b = ctx.val_reg(b_v)?;
        let dst = ctx.val_reg(inst.result)?;
        let d = vec_binop_def(ctx, dst);
        ctx.vcode.push_inst(
            MKind::VecArith { op, width, lane },
            &[use_any(a), use_any(b), d],
        );
        return Ok(());
    }
    if let Some((round_op, width, lane, src_v)) = match_vec_round(ctx, inst) {
        let src = ctx.val_reg(src_v)?;
        let dst = ctx.val_reg(inst.result)?;
        let d = if round_op == VecArithOp::Round {
            early_clobber_any(dst)
        } else {
            def_any(dst)
        };
        ctx.vcode.push_inst(
            MKind::VecArith {
                op: round_op,
                width,
                lane,
            },
            &[use_any(src), d],
        );
        return Ok(());
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    let mask_v = ValueId::new(ops[0]);
    let mut msb_select = inst.flags.contains(InstFlags::MSB_SELECT);
    let can_vblendv = ctx.features.supports_avx()
        && matches!(width, VecWidth::V128 | VecWidth::V256)
        && matches!(lane, LaneType::F64 | LaneType::I64 | LaneType::F32 | LaneType::I32);
    if !msb_select && can_vblendv && super::scalar::fp_select::is_all_bits_lane_mask(ctx, mask_v, 3) {
        msb_select = true;
    }
    if msb_select && width == VecWidth::V256 && !can_vblendv && !ctx.features.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSelect without AVX2"));
    }
    let mask = ctx.val_reg(mask_v)?;
    let true_v = ctx.val_reg(ValueId::new(ops[1]))?;
    let false_v = ctx.val_reg(ValueId::new(ops[2]))?;
    let dst = ctx.val_reg(inst.result)?;
    if msb_select && !can_vblendv {
        let rc = match width {
            VecWidth::V128 => RegClass::Vec128,
            VecWidth::V256 => RegClass::Vec256,
            VecWidth::V512 => RegClass::Vec512,
        };
        let scratch = ctx.vcode.new_vreg(rc);
        ctx.vcode.push_inst(
            MKind::VecSelect { width, lane, msb_select: true },
            &[
                use_any(mask),
                use_any(true_v),
                use_any(false_v),
                def_any(dst),
                Operand::EarlyClobber(scratch, Constraint::AnyReg),
            ],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::VecSelect { width, lane, msb_select },
            &[use_any(mask), use_any(true_v), use_any(false_v), def_any(dst)],
        );
    }
    Ok(())
}

fn lower_vec_popcnt(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    if !lane.is_int() {
        return Err(CodegenError::unsupported("VecPopcnt on non-integer lane"));
    }
    if width == VecWidth::V512
        && matches!(lane, LaneType::I8 | LaneType::I16)
        && !ctx.features.avx512bw
    {
        return Err(CodegenError::unsupported(
            "V512 I8/I16 VecPopcnt requires AVX-512BW",
        ));
    }
    let vec = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    let hw_vpopcnt = ctx.features.supports_avx512()
        && ctx.features.avx512vpopcntdq
        && (width == VecWidth::V512 || ctx.features.avx512vl)
        && matches!(lane, LaneType::I32 | LaneType::I64);
    let needs_scratch = !hw_vpopcnt
        && ((width == VecWidth::V512 && ctx.features.avx512bw)
            || (matches!(width, VecWidth::V128 | VecWidth::V256) && ctx.features.ssse3));
    if needs_scratch {
        let t1 = ctx.vcode.new_vreg(vec_reg_class(width));
        ctx.vcode.push_inst(
            MKind::VecPopcnt { width, lane },
            &[
                use_any(vec),
                def_any(dst),
                Operand::EarlyClobber(t1, Constraint::AnyReg),
            ],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::VecPopcnt { width, lane },
            &[use_any(vec), def_any(dst)],
        );
    }
    Ok(())
}

/// Matches an unsigned byte absolute-difference pattern `|a - b|` in the same block:
/// `Or(VecSubSatU(a, b), VecSubSatU(b, a))` or `Xor(VecSubSatU(a, b), VecSubSatU(b, a))`.
fn match_vec_abs_diff_u8(ctx: &LowerCtx<'_>, x_val: ValueId) -> Option<(ValueId, ValueId)> {
    let def = ctx.same_block_def(x_val)?;
    if !matches!(def.op, Opcode::Or | Opcode::Xor | Opcode::Add) {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let d0 = ctx.same_block_def(ValueId::new(ops[0]))?;
    let d1 = ctx.same_block_def(ValueId::new(ops[1]))?;
    if d0.op != Opcode::VecSubSatU || d1.op != Opcode::VecSubSatU {
        return None;
    }
    let o0 = ctx.func.inst_raw_operands(&d0);
    let o1 = ctx.func.inst_raw_operands(&d1);
    if o0.len() < 2 || o1.len() < 2 {
        return None;
    }
    let (a0, b0) = (ValueId::new(o0[0]), ValueId::new(o0[1]));
    let (a1, b1) = (ValueId::new(o1[0]), ValueId::new(o1[1]));
    if a0 == b1 && b0 == a1 {
        Some((a0, b0))
    } else {
        None
    }
}

fn lower_vec_sad_zero(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, _, _) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    if width == VecWidth::V512 && !(ctx.features.supports_avx512() && ctx.features.avx512bw) {
        return Err(CodegenError::unsupported("V512 VecSadZero without AVX-512BW"));
    }
    let dst = ctx.val_reg(inst.result)?;
    let use_vex = width == VecWidth::V512
        || ctx.features.supports_avx2()
        || (width == VecWidth::V128 && ctx.features.supports_avx());
    let x_val = ValueId::new(if ops.len() == 2 { ops[1] } else { ops[0] });
    if let Some((a_val, b_val)) = match_vec_abs_diff_u8(ctx, x_val) {
        let a = ctx.val_reg(a_val)?;
        let b = ctx.val_reg(b_val)?;
        let d = if use_vex {
            def_any(dst)
        } else {
            def_tied(dst, 0)
        };
        if ops.len() == 2 {
            let acc = ctx.val_reg(ValueId::new(ops[0]))?;
            let rc = match width {
                VecWidth::V128 => RegClass::Vec128,
                VecWidth::V256 => RegClass::Vec256,
                VecWidth::V512 => RegClass::Vec512,
            };
            let t1 = ctx.vcode.new_vreg(rc);
            ctx.vcode.push_inst(
                MKind::VecSadAbsDiff {
                    width,
                    accumulate: true,
                },
                &[use_any(acc), use_any(a), use_any(b), d, early_clobber_any(t1)],
            );
        } else {
            ctx.vcode.push_inst(
                MKind::VecSadAbsDiff {
                    width,
                    accumulate: false,
                },
                &[use_any(a), use_any(b), d],
            );
        }
        return Ok(());
    }
    if ops.len() == 2 {
        let acc = ctx.val_reg(ValueId::new(ops[0]))?;
        let x = ctx.val_reg(x_val)?;
        let rc = match width {
            VecWidth::V128 => RegClass::Vec128,
            VecWidth::V256 => RegClass::Vec256,
            VecWidth::V512 => RegClass::Vec512,
        };
        let t1 = ctx.vcode.new_vreg(rc);
        let d = if use_vex {
            def_any(dst)
        } else {
            def_tied(dst, 0)
        };
        ctx.vcode.push_inst(
            MKind::VecSadZero {
                width,
                accumulate: true,
            },
            &[
                use_any(acc),
                use_any(x),
                d,
                Operand::EarlyClobber(t1, Constraint::AnyReg),
            ],
        );
    } else {
        let x = ctx.val_reg(x_val)?;
        let d = if use_vex {
            def_any(dst)
        } else {
            def_tied(dst, 0)
        };
        ctx.vcode.push_inst(
            MKind::VecSadZero {
                width,
                accumulate: false,
            },
            &[use_any(x), d],
        );
    }
    Ok(())
}

fn lower_vec_dot(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, _, _) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    let dst = ctx.val_reg(inst.result)?;
    let is_signed = inst.op == Opcode::VecSDot;
    let a_val = ValueId::new(if ops.len() == 3 { ops[1] } else { ops[0] });
    if is_signed && matches!(ctx.val_ty(a_val).vec_info(), Some((_, LaneType::I16, _))) {
        if width == VecWidth::V512 && !(ctx.features.supports_avx512() && ctx.features.avx512bw) {
            return Err(CodegenError::unsupported("V512 VecMaddWD without AVX-512BW"));
        }
        let use_vex = width == VecWidth::V512
            || ctx.features.supports_avx2()
            || (width == VecWidth::V128 && ctx.features.supports_avx());
        if ops.len() == 3 {
            let acc = ctx.val_reg(ValueId::new(ops[0]))?;
            let a = ctx.val_reg(ValueId::new(ops[1]))?;
            let b = ctx.val_reg(ValueId::new(ops[2]))?;
            let d = if use_vex {
                def_any(dst)
            } else {
                def_tied(dst, 0)
            };
            ctx.vcode.push_inst(
                MKind::VecMaddWD {
                    width,
                    accumulate: true,
                },
                &[use_any(acc), use_any(a), use_any(b), d],
            );
        } else {
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let d = if use_vex {
                def_any(dst)
            } else {
                def_tied(dst, 0)
            };
            ctx.vcode.push_inst(
                MKind::VecMaddWD {
                    width,
                    accumulate: false,
                },
                &[use_any(a), use_any(b), d],
            );
        }
        return Ok(());
    }
    if width == VecWidth::V512
        && !(ctx.features.supports_avx512_vnni()
            || (ctx.features.supports_avx512() && ctx.features.avx512bw))
    {
        return Err(CodegenError::unsupported(
            "V512 VecUDot/VecSDot requires AVX-512 VNNI or AVX-512BW",
        ));
    }
    let rc = match width {
        VecWidth::V128 => RegClass::Vec128,
        VecWidth::V256 => RegClass::Vec256,
        VecWidth::V512 => RegClass::Vec512,
    };
    let t1 = ctx.vcode.new_vreg(rc);
    let t2 = ctx.vcode.new_vreg(rc);
    if ops.len() == 3 {
        let acc = ctx.val_reg(ValueId::new(ops[0]))?;
        let a = ctx.val_reg(ValueId::new(ops[1]))?;
        let b = ctx.val_reg(ValueId::new(ops[2]))?;
        let kind = if is_signed {
            MKind::VecSDot {
                width,
                accumulate: true,
            }
        } else {
            MKind::VecUDot {
                width,
                accumulate: true,
            }
        };
        ctx.vcode.push_inst(
            kind,
            &[
                use_any(acc),
                use_any(a),
                use_any(b),
                def_tied(dst, 0),
                Operand::EarlyClobber(t1, Constraint::AnyReg),
                Operand::EarlyClobber(t2, Constraint::AnyReg),
            ],
        );
    } else {
        let a = ctx.val_reg(ValueId::new(ops[0]))?;
        let b = ctx.val_reg(ValueId::new(ops[1]))?;
        let kind = if is_signed {
            MKind::VecSDot {
                width,
                accumulate: false,
            }
        } else {
            MKind::VecUDot {
                width,
                accumulate: false,
            }
        };
        ctx.vcode.push_inst(
            kind,
            &[
                use_any(a),
                use_any(b),
                def_any(dst),
                Operand::EarlyClobber(t1, Constraint::AnyReg),
                Operand::EarlyClobber(t2, Constraint::AnyReg),
            ],
        );
    }
    Ok(())
}

fn lower_vec_reduce(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let vec_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let (width, lane, lanes) = vec_type_info(ctx.val_ty(vec_v), ctx.features, true)?;
    let op = match inst.op {
        Opcode::VecReduceAdd => VecReduceOp::Add,
        Opcode::VecReduceMin => VecReduceOp::Min,
        Opcode::VecReduceMax => VecReduceOp::Max,
        Opcode::VecReduceUMin => VecReduceOp::UMin,
        Opcode::VecReduceUMax => VecReduceOp::UMax,
        Opcode::VecReduceAnd => VecReduceOp::And,
        Opcode::VecReduceOr => VecReduceOp::Or,
        Opcode::VecReduceXor => VecReduceOp::Xor,
        _ => unreachable!(),
    };
    let vec = ctx.val_reg(vec_v)?;
    let dst = ctx.val_reg(inst.result)?;

    // Exact IEEE-754 `minNum`/`maxNum` reduction for floating-point vectors across all widths.
    if lane.is_float() && matches!(op, VecReduceOp::Min | VecReduceOp::Max) {
        let double = lane == LaneType::F64;
        let fp_op = if op == VecReduceOp::Min {
            ScalarFpOp::Min
        } else {
            ScalarFpOp::Max
        };
        let mut acc = ctx.vcode.new_vreg(RegClass::Vec128);
        ctx.vcode.push_inst(
            MKind::VecExtractLane {
                width,
                lane,
                index: 0,
            },
            &[use_any(vec), def_any(acc)],
        );
        for idx in 1..lanes {
            let elem = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::VecExtractLane {
                    width,
                    lane,
                    index: idx,
                },
                &[use_any(vec), def_any(elem)],
            );
            let next = if idx + 1 == lanes {
                dst
            } else {
                ctx.vcode.new_vreg(RegClass::Vec128)
            };
            let t1 = ctx.vcode.new_vreg(RegClass::Vec128);
            let t2 = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::ScalarFp { op: fp_op, double },
                &[
                    use_any(acc),
                    use_any(elem),
                    early_clobber_any(next),
                    early_clobber_any(t1),
                    early_clobber_any(t2),
                ],
            );
            acc = next;
        }
        return Ok(());
    }

    let t1 = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::VecReduce { op, width, lane },
        &[use_any(vec), def_any(dst), early_clobber_any(t1)],
    );
    Ok(())
}

/// Returns how many `EarlyClobber` scratch vector registers `emit_vec_arith` requires
/// for a binary `VecArith` instruction (`0`, `1`, or `2`).
fn vec_arith_scratch_count(
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> usize {
    if lane.is_float() && matches!(op, VecArithOp::Min | VecArithOp::Max) {
        return 2;
    }
    if width == VecWidth::V512 {
        return match (op, lane) {
            (VecArithOp::Mul, LaneType::I64) if !f.avx512dq => 2,
            (VecArithOp::Mul, LaneType::I8) if f.avx512bw => 2,
            (VecArithOp::Shl | VecArithOp::LShr | VecArithOp::AShr, LaneType::I8) if f.avx512bw => {
                2
            }
            (VecArithOp::AddSatS | VecArithOp::SubSatS, LaneType::I32 | LaneType::I64) => 2,
            _ => 0,
        };
    }
    if !lane.is_int() {
        return 0;
    }
    let use_vex = f.supports_avx() && (width == VecWidth::V256 || f.supports_avx2());
    match op {
        VecArithOp::Shl | VecArithOp::LShr => {
            if use_vex && f.supports_avx2() && matches!(lane, LaneType::I32 | LaneType::I64) {
                0
            } else {
                2
            }
        }
        VecArithOp::AShr => {
            if use_vex && f.supports_avx2() {
                match lane {
                    LaneType::I32 => 0,
                    LaneType::I64 => 1,
                    _ => 2,
                }
            } else {
                2
            }
        }
        VecArithOp::Mul => match lane {
            LaneType::I8 | LaneType::I64 => 2,
            LaneType::I32 if !use_vex && !f.sse41 => 2,
            _ => 0,
        },
        VecArithOp::AddSatU | VecArithOp::SubSatU => match lane {
            LaneType::I32 if !use_vex && !f.sse41 => 1,
            LaneType::I64 => 2,
            _ => 0,
        },
        VecArithOp::AddSatS | VecArithOp::SubSatS => match lane {
            LaneType::I32 | LaneType::I64 => 2,
            _ => 0,
        },
        _ => 0,
    }
}

/// Checks if `v` is a vector splat or `ConstVec` where every lane equals `expected` (`I8`/`I16`).
fn is_vec_const_lane_val(ctx: &LowerCtx<'_>, v: ValueId, lane: LaneType, expected: u16) -> bool {
    let Some(def) = ctx.same_block_def(v) else {
        return false;
    };
    match def.op {
        Opcode::VecSplat => {
            let s = ValueId::new(ctx.func.inst_raw_operands(&def)[0]);
            ctx.const_int_val(s) == Some(u128::from(expected))
        }
        Opcode::ConstVec => {
            if let Some(ConstData::Vec { bytes, .. }) =
                ctx.func.aux_consts.get(def.ops_start as usize)
            {
                let ty = ctx.val_ty(v);
                let Some((ir_w, l, _)) = ty.vec_info() else {
                    return false;
                };
                if l != lane {
                    return false;
                }
                let n = ir_w.bytes() as usize;
                match lane {
                    LaneType::I8 => bytes[..n].iter().all(|&b| u16::from(b) == expected),
                    LaneType::I16 => bytes[..n]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|&c| u16::from_le_bytes(c) == expected),
                    _ => false,
                }
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Matches the overflow-free SWAR unsigned rounding average `(a | b) - ((a ^ b) >> 1)`
/// on `V*_I8` / `V*_I16` so it lowers to a single `pavgb`/`pavgw`/`vpavgb`/`vpavgw`.
fn match_vec_pavg(
    ctx: &LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
) -> Option<(ValueId, ValueId)> {
    if inst.op != Opcode::Sub || !matches!(lane, LaneType::I8 | LaneType::I16) {
        return None;
    }
    if width == VecWidth::V512 && !(ctx.features.supports_avx512() && ctx.features.avx512bw) {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let or_def = ctx.same_block_def(ValueId::new(ops[0]))?;
    let shr_def = ctx.same_block_def(ValueId::new(ops[1]))?;
    if or_def.op != Opcode::Or || shr_def.op != Opcode::LShr {
        return None;
    }
    let shr_ops = ctx.func.inst_raw_operands(&shr_def);
    if !is_vec_const_lane_val(ctx, ValueId::new(shr_ops[1]), lane, 1) {
        return None;
    }
    let xor_def = ctx.same_block_def(ValueId::new(shr_ops[0]))?;
    if xor_def.op != Opcode::Xor {
        return None;
    }
    let or_ops = ctx.func.inst_raw_operands(&or_def);
    let xor_ops = ctx.func.inst_raw_operands(&xor_def);
    let (a, b) = (ValueId::new(or_ops[0]), ValueId::new(or_ops[1]));
    let (x, y) = (ValueId::new(xor_ops[0]), ValueId::new(xor_ops[1]));
    if (a == x && b == y) || (a == y && b == x) {
        Some((a, b))
    } else {
        None
    }
}

fn lower_vec_binop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if super::simd_zext::try_lower_vec_load_zext(
        ctx,
        inst,
        super::simd_zext::match_v256_byte_zext_load(ctx, inst),
    )? {
        return Ok(());
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let ty = ctx.result_ty(inst);
    let is_bitwise = matches!(inst.op, Opcode::And | Opcode::Or | Opcode::Xor);
    let (width, lane, _) = vec_type_info(ty, ctx.features, !is_bitwise)?;
    if let Some((pa, pb)) = match_vec_pavg(ctx, inst, width, lane) {
        let a = ctx.val_reg(pa)?;
        let b = ctx.val_reg(pb)?;
        let dst = ctx.val_reg(inst.result)?;
        let d = vec_binop_def(ctx, dst);
        ctx.vcode.push_inst(
            MKind::VecAvg { width, lane },
            &[use_any(a), use_any(b), d],
        );
        return Ok(());
    }
    if super::simd_zext::try_lower_vec_shift_imm(ctx, inst, width, lane)?
        || super::simd_zext::try_lower_vec_mul_u32_to_u64(ctx, inst, width, lane)?
    {
        return Ok(());
    }
    let op = match inst.op {
        Opcode::Add | Opcode::FAdd => VecArithOp::Add,
        Opcode::Sub | Opcode::FSub => VecArithOp::Sub,
        Opcode::Mul | Opcode::FMul => VecArithOp::Mul,
        Opcode::FDiv => VecArithOp::Div,
        Opcode::FMin => VecArithOp::Min,
        Opcode::FMax => VecArithOp::Max,
        Opcode::VecAddSatS => VecArithOp::AddSatS,
        Opcode::VecAddSatU => VecArithOp::AddSatU,
        Opcode::VecSubSatS => VecArithOp::SubSatS,
        Opcode::VecSubSatU => VecArithOp::SubSatU,
        Opcode::And => VecArithOp::And,
        Opcode::Or => VecArithOp::Or,
        Opcode::Xor => VecArithOp::Xor,
        Opcode::Shl => VecArithOp::Shl,
        Opcode::LShr => VecArithOp::LShr,
        Opcode::AShr => VecArithOp::AShr,
        _ => unreachable!(),
    };
    if simd_const::try_lower_vec_arith_const(ctx, inst, op, width, lane)? {
        return Ok(());
    }
    let a = ctx.val_reg(ValueId::new(ops[0]))?;
    let b = ctx.val_reg(ValueId::new(ops[1]))?;
    let dst = ctx.val_reg(inst.result)?;
    let d = if lane.is_float() && matches!(op, VecArithOp::Min | VecArithOp::Max) {
        early_clobber_any(dst)
    } else {
        vec_binop_def(ctx, dst)
    };
    let scratches = vec_arith_scratch_count(op, width, lane, ctx.features);
    if scratches == 0 {
        ctx.vcode.push_inst(
            MKind::VecArith { op, width, lane },
            &[use_any(a), use_any(b), d],
        );
    } else {
        let rc = match width {
            VecWidth::V128 => RegClass::Vec128,
            VecWidth::V256 => RegClass::Vec256,
            VecWidth::V512 => RegClass::Vec512,
        };
        let mut mops = Vec::with_capacity(3 + scratches);
        mops.push(use_any(a));
        mops.push(use_any(b));
        mops.push(d);
        for _ in 0..scratches {
            let t = ctx.vcode.new_vreg(rc);
            mops.push(Operand::EarlyClobber(t, Constraint::AnyReg));
        }
        ctx.vcode
            .push_inst(MKind::VecArith { op, width, lane }, &mops);
    }
    Ok(())
}

fn lower_vec_clz(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(ty, ctx.features, true)?;
    if !lane.is_int() {
        return Err(CodegenError::unsupported("vector clz on non-integer lane"));
    }
    if width == VecWidth::V512
        && matches!(lane, LaneType::I8 | LaneType::I16)
        && !ctx.features.avx512bw
    {
        return Err(CodegenError::unsupported(
            "V512 I8/I16 vector clz requires AVX-512BW",
        ));
    }
    let a = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    let hw_vplzcnt = ctx.features.supports_avx512()
        && ctx.features.avx512bw
        && ctx.features.avx512dq
        && (width == VecWidth::V512 || ctx.features.avx512vl)
        && matches!(lane, LaneType::I32 | LaneType::I64);
    if hw_vplzcnt {
        ctx.vcode.push_inst(
            MKind::VecLzcnt { width, lane },
            &[use_any(a), def_any(dst)],
        );
    } else {
        let rc = vec_reg_class(width);
        let t1 = ctx.vcode.new_vreg(rc);
        let t2 = ctx.vcode.new_vreg(rc);
        ctx.vcode.push_inst(
            MKind::VecLzcnt { width, lane },
            &[
                use_any(a),
                early_clobber_any(dst),
                early_clobber_any(t1),
                early_clobber_any(t2),
            ],
        );
    }
    Ok(())
}

fn lower_vec_unop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(ty, ctx.features, true)?;
    let op = match inst.op {
        Opcode::Neg | Opcode::FNeg => VecArithOp::Neg,
        Opcode::FAbs => VecArithOp::Abs,
        Opcode::FSqrt => VecArithOp::Sqrt,
        _ => unreachable!(),
    };
    let a = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecArith { op, width, lane },
        &[use_any(a), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_not(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(ty, ctx.features, false)?;
    let a = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecArith {
            op: VecArithOp::Not,
            width,
            lane,
        },
        &[use_any(a), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_fma(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    if !has_hw_vec_fma(width, ctx.features) {
        return Err(CodegenError::unsupported(
            "vector fma without FMA3/AVX-512 feature",
        ));
    }
    let a = ctx.val_reg(ValueId::new(ops[0]))?;
    let b = ctx.val_reg(ValueId::new(ops[1]))?;
    let c = ctx.val_reg(ValueId::new(ops[2]))?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecArith {
            op: VecArithOp::Fma,
            width,
            lane,
        },
        &[use_any(a), use_any(b), use_any(c), def_tied(dst, 0)],
    );
    Ok(())
}

fn lower_vec_icmp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let (width, lane, _) = vec_type_info(ctx.val_ty(lhs_v), ctx.features, true)?;
    let pred = ICmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid vector ICmpPred".to_owned()))?;
    if super::simd_zext::try_lower_vec_icmp_const_unsigned(ctx, inst, width, lane, pred)? {
        return Ok(());
    }
    let a = ctx.val_reg(lhs_v)?;
    let b = ctx.val_reg(rhs_v)?;
    let dst = ctx.val_reg(inst.result)?;
    // On non-AVX 2-address SSE, `Slt`/`Sge`/`Ult` (and `Uge` without `pminu`) evaluate
    // `rhs > lhs` so tying `dst` to `rhs` avoids register-swap copies in `emit_vec_icmp`.
    let has_minmax_u = lane == LaneType::I8 || (ctx.features.sse41 && matches!(lane, LaneType::I16 | LaneType::I32));
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else if matches!(pred, ICmpPred::Slt | ICmpPred::Sge | ICmpPred::Ult)
        || (pred == ICmpPred::Uge && !has_minmax_u)
    {
        def_tied(dst, 1)
    } else {
        def_tied(dst, 0)
    };
    let needs_sse2_i64_gt_scratches = width == VecWidth::V128
        && lane == LaneType::I64
        && !ctx.features.sse42
        && !ctx.features.supports_avx()
        && !matches!(pred, ICmpPred::Eq | ICmpPred::Ne);
    if needs_sse2_i64_gt_scratches {
        let t1 = ctx.vcode.new_vreg(RegClass::Vec128);
        let t2 = ctx.vcode.new_vreg(RegClass::Vec128);
        ctx.vcode.push_inst(
            MKind::VecCmp {
                width,
                lane,
                pred: VecCmpPred::Int(pred),
            },
            &[
                use_any(a),
                use_any(b),
                d,
                early_clobber_any(t1),
                early_clobber_any(t2),
            ],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::VecCmp {
                width,
                lane,
                pred: VecCmpPred::Int(pred),
            },
            &[use_any(a), use_any(b), d],
        );
    }
    Ok(())
}

fn lower_vec_fcmp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let (width, lane, _) = vec_type_info(ctx.val_ty(lhs_v), ctx.features, false)?;
    let pred = FCmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid vector FCmpPred".to_owned()))?;
    let a = ctx.val_reg(lhs_v)?;
    let b = ctx.val_reg(rhs_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let d = vec_binop_def(ctx, dst);
    ctx.vcode.push_inst(
        MKind::VecCmp {
            width,
            lane,
            pred: VecCmpPred::Float(pred),
        },
        &[use_any(a), use_any(b), d],
    );
    Ok(())
}

fn lower_vec_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let align = ops.get(1).copied().unwrap_or(1);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    let (addr, mut mops) = ctx.lower_addr(ptr)?;
    let dst = ctx.val_reg(inst.result)?;
    mops.push(def_any(dst));
    // Stack frames are guaranteed 16-byte aligned (never 32B/64B aligned without dynamic
    // stack realignment), so never emit aligned 32B/64B or `FrameSlot` vector loads/stores.
    let aligned = !matches!(addr, crate::vcode::VAddr::FrameSlot { .. })
        && width.bytes() <= 16
        && align >= width.bytes();
    ctx.vcode.push_inst(
        MKind::VecLoad {
            width,
            aligned,
            fp: lane.is_float(),
            addr,
        },
        &mops,
    );
    Ok(())
}

fn lower_vec_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let align = ops.get(2).copied().unwrap_or(1);
    let (width, lane, _) = vec_type_info(ctx.val_ty(val_v), ctx.features, false)?;
    let (addr, mut mops) = ctx.lower_addr(ptr)?;
    let val = ctx.val_reg(val_v)?;
    mops.push(use_any(val));
    let aligned = !matches!(addr, crate::vcode::VAddr::FrameSlot { .. })
        && width.bytes() <= 16
        && align >= width.bytes();
    ctx.vcode.push_inst(
        MKind::VecStore {
            width,
            aligned,
            fp: lane.is_float(),
            addr,
        },
        &mops,
    );
    Ok(())
}

fn lower_vec_masked_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    if matches!(width, VecWidth::V256 | VecWidth::V512) {
        ctx.vcode.uses_wide_avx = true;
    }
    let ptr = ctx.val_reg(ValueId::new(ops[0]))?;
    let mask = ctx.val_reg(ValueId::new(ops[1]))?;
    let passthru = ctx.val_reg(ValueId::new(ops[2]))?;
    let dst = ctx.val_reg(inst.result)?;
    if crate::emit::simd::simd_masked::needs_scalar_masked_tmp(width, lane, ctx.features) {
        let t1 = ctx.vcode.new_vreg(RegClass::Gpr64);
        let t2 = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::VecMaskedLoad { width, lane },
            &[use_any(ptr), use_any(mask), use_any(passthru), def_any(dst), early_clobber_any(t1), early_clobber_any(t2)],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::VecMaskedLoad { width, lane },
            &[use_any(ptr), use_any(mask), use_any(passthru), def_any(dst)],
        );
    }
    Ok(())
}

fn lower_vec_masked_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let val_v = ValueId::new(ops[2]);
    let (width, lane, _) = vec_type_info(ctx.val_ty(val_v), ctx.features, false)?;
    if matches!(width, VecWidth::V256 | VecWidth::V512) {
        ctx.vcode.uses_wide_avx = true;
    }
    let ptr = ctx.val_reg(ValueId::new(ops[0]))?;
    let mask = ctx.val_reg(ValueId::new(ops[1]))?;
    let val = ctx.val_reg(val_v)?;
    if crate::emit::simd::simd_masked::needs_scalar_masked_tmp(width, lane, ctx.features) {
        let t1 = ctx.vcode.new_vreg(RegClass::Gpr64);
        let t2 = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::VecMaskedStore { width, lane },
            &[use_any(ptr), use_any(mask), use_any(val), early_clobber_any(t1), early_clobber_any(t2)],
        );
    } else {
        ctx.vcode.push_inst(
            MKind::VecMaskedStore { width, lane },
            &[use_any(ptr), use_any(mask), use_any(val)],
        );
    }
    Ok(())
}

// =============================================================================
// Dynamic VecSwizzle & Legalized-Tree Hardware Fusers (ConcatHalves, Round)
// =============================================================================

fn is_repeated_16b_const_vec(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let Some(def) = super::simd_zext::def_inst_any_block(ctx, v) else {
        return false;
    };
    if def.op != Opcode::ConstVec {
        return false;
    }
    let Some(ConstData::Vec { bytes, len }) = ctx.func.aux_consts.get(def.ops_start as usize)
    else {
        return false;
    };
    let n = usize::from(*len);
    if n < 16 || !n.is_multiple_of(16) {
        return false;
    }
    let first = &bytes[..16];
    bytes[..n].as_chunks::<16>().0.iter().all(|c| c == first)
}

fn is_all_bytes_le_15(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let Some(def) = super::simd_zext::def_inst_any_block(ctx, v) else {
        return false;
    };
    match def.op {
        Opcode::ConstVec => {
            if let Some(ConstData::Vec { bytes, len }) =
                ctx.func.aux_consts.get(def.ops_start as usize)
            {
                let n = usize::from(*len);
                n > 0 && bytes[..n].iter().all(|&b| b <= 0x0F)
            } else {
                false
            }
        }
        Opcode::VecSplat => {
            let s = ValueId::new(ctx.func.inst_raw_operands(&def)[0]);
            ctx.const_int_val(s).is_some_and(|val| (val & 0xFF) <= 0x0F)
        }
        _ => false,
    }
}

fn is_masked_lt16_i8(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let Some(def) = super::simd_zext::def_inst_any_block(ctx, v) else {
        return false;
    };
    if def.op == Opcode::And {
        let ops = ctx.func.inst_raw_operands(&def);
        return ops.len() >= 2
            && (is_all_bytes_le_15(ctx, ValueId::new(ops[0]))
                || is_all_bytes_le_15(ctx, ValueId::new(ops[1])));
    }
    if def.op == Opcode::LShr {
        let ops = ctx.func.inst_raw_operands(&def);
        return ops.len() >= 2
            && super::simd_zext::uniform_const_vec_lane(ctx, ValueId::new(ops[1]), LaneType::I8)
                .is_some_and(|c| (c & 7) >= 4);
    }
    is_all_bytes_le_15(ctx, v)
}

fn lower_vec_swizzle(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let table_v = ValueId::new(ops[0]);
    let idx_v = ValueId::new(ops[1]);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    if width == VecWidth::V256 && !ctx.features.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSwizzle requires AVX2"));
    }
    if width == VecWidth::V512
        && matches!(lane, LaneType::I8 | LaneType::I16)
        && !ctx.features.avx512bw
    {
        return Err(CodegenError::unsupported(
            "V512 I8/I16 VecSwizzle requires AVX-512BW",
        ));
    }
    let table = ctx.val_reg(table_v)?;
    let idx = ctx.val_reg(idx_v)?;
    let dst = ctx.val_reg(inst.result)?;

    // Fast path: 1-instruction in-lane `(v)pshufb` for 16B-repeated LUTs with provably `< 16` indices.
    let can_in_lane16 = lane == LaneType::I8
        && ((width == VecWidth::V512 && ctx.features.avx512bw)
            || (matches!(width, VecWidth::V128 | VecWidth::V256) && ctx.features.ssse3));
    if can_in_lane16
        && is_repeated_16b_const_vec(ctx, table_v)
        && is_masked_lt16_i8(ctx, idx_v)
    {
        ctx.vcode.push_inst(
            MKind::VecArith {
                op: VecArithOp::SwizzleInLane16,
                width,
                lane,
            },
            &[use_any(table), use_any(idx), early_clobber_any(dst)],
        );
        return Ok(());
    }

    // Fast path: 1-instruction `vpermd` for AVX2 `V256_I32`/`F32` when `idx_v` is a constant
    // index vector with all 8 dword lanes strictly `< 8` (keeps index hoisted in a YMM reg!).
    if width == VecWidth::V256
        && matches!(lane, LaneType::I32 | LaneType::F32)
        && ctx.features.supports_avx2()
        && let Some(imeta) = ctx.func.value_meta(idx_v)
        && !imeta.flags.contains(wz_ir::ValueFlags::IS_PARAM)
        && let Some(iinst) = ctx.func.insts.get(imeta.def as usize)
        && iinst.op == Opcode::ConstVec
        && let Some(ConstData::Vec { bytes, len }) = ctx.func.aux_consts.get(iinst.ops_start as usize)
        && *len == 32
        && bytes[..32]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&c| u32::from_le_bytes(c) < 8)
    {
        ctx.vcode.push_inst(
            MKind::VecArith {
                op: VecArithOp::SwizzleVpermd,
                width,
                lane,
            },
            &[use_any(table), use_any(idx), def_any(dst)],
        );
        return Ok(());
    }

    let scratches = match (width, lane) {
        (VecWidth::V128, LaneType::I8) => usize::from(!ctx.features.ssse3) * 3,
        (VecWidth::V128, LaneType::I16 | LaneType::I32 | LaneType::F32) => {
            if ctx.features.ssse3 { 1 } else { 2 }
        }
        (VecWidth::V128, LaneType::I64 | LaneType::F64) => 1,
        (VecWidth::V256, LaneType::I8) => 2,
        (VecWidth::V256, LaneType::I16) => 3,
        (VecWidth::V256, LaneType::I32 | LaneType::F32 | LaneType::I64 | LaneType::F64) => 1,
        (VecWidth::V512, LaneType::I8) => {
            if ctx.features.avx512vbmi && ctx.features.avx512bw {
                0
            } else {
                2
            }
        }
        (VecWidth::V512, _) => 0,
        _ => 0,
    };
    let rc = vec_reg_class(width);
    let mut mops = Vec::with_capacity(3 + scratches);
    mops.push(use_any(table));
    mops.push(use_any(idx));
    mops.push(early_clobber_any(dst));
    for _ in 0..scratches {
        let t = ctx.vcode.new_vreg(rc);
        mops.push(early_clobber_any(t));
    }
    ctx.vcode.push_inst(
        MKind::VecArith {
            op: VecArithOp::Swizzle,
            width,
            lane,
        },
        &mops,
    );
    Ok(())
}

/// Fuses a complete `I64` lane-insert chain assembling `(lo_half, hi_half)` into a
/// single `vinserti128` (`V256`) or `vinserti64x4` (`V512`) instruction.
fn match_vec_concat_halves(
    ctx: &LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
    lanes: u8,
) -> Option<(ValueId, ValueId)> {
    if !matches!(lane, LaneType::I64 | LaneType::F64) || (inst.aux as u8) != lanes.saturating_sub(1) {
        return None;
    }
    let half_ty = match (width, lane) {
        (VecWidth::V256, LaneType::I64) if ctx.features.supports_avx() => TypeId::V128_I64,
        (VecWidth::V256, LaneType::F64) if ctx.features.supports_avx() => TypeId::V128_F64,
        (VecWidth::V512, LaneType::I64) if ctx.features.supports_avx512() => TypeId::V256_I64,
        (VecWidth::V512, LaneType::F64) if ctx.features.supports_avx512() => TypeId::V256_F64,
        _ => return None,
    };
    let half_lanes = lanes / 2;
    let mut lo_vec: Option<ValueId> = None;
    let mut hi_vec: Option<ValueId> = None;
    let mut cur = inst;
    for expected in (0..lanes).rev() {
        if cur.op != Opcode::VecInsertLane || (cur.aux as u8) != expected {
            return None;
        }
        let cops = ctx.func.inst_raw_operands(&cur);
        if cops.len() < 2 {
            return None;
        }
        let ext = ctx.same_block_def(ValueId::new(cops[1]))?;
        if ext.op != Opcode::VecExtractLane {
            return None;
        }
        let src_vec = ValueId::new(ctx.func.inst_raw_operands(&ext)[0]);
        if ctx.val_ty(src_vec) != half_ty {
            return None;
        }
        let ext_idx = ext.aux as u8;
        if expected >= half_lanes {
            if ext_idx != expected - half_lanes {
                return None;
            }
            if let Some(prev) = hi_vec {
                if prev != src_vec {
                    return None;
                }
            } else {
                hi_vec = Some(src_vec);
            }
        } else {
            if ext_idx != expected {
                return None;
            }
            if let Some(prev) = lo_vec {
                if prev != src_vec {
                    return None;
                }
            } else {
                lo_vec = Some(src_vec);
            }
        }
        if expected > 0 {
            cur = ctx.same_block_def(ValueId::new(cops[0]))?;
        }
    }
    Some((lo_vec?, hi_vec?))
}

fn is_splat_const_u64(ctx: &LowerCtx<'_>, v: ValueId, lane_bytes: usize, expected: u64) -> bool {
    let Some(def) = ctx.same_block_def(v) else {
        return false;
    };
    if def.op != Opcode::ConstVec {
        return false;
    }
    let Some(ConstData::Vec { bytes, len }) = ctx.func.aux_consts.get(def.ops_start as usize)
    else {
        return false;
    };
    let n = usize::from(*len);
    if n == 0 || !n.is_multiple_of(lane_bytes) {
        return false;
    }
    match lane_bytes {
        4 => {
            let exp = (expected as u32).to_le_bytes();
            bytes[..n].as_chunks::<4>().0.iter().all(|c| c == &exp)
        }
        8 => {
            let exp = expected.to_le_bytes();
            bytes[..n].as_chunks::<8>().0.iter().all(|c| c == &exp)
        }
        _ => false,
    }
}

/// Pattern-matches the exact branchless IEEE-754 vector rounding IR emitted by
/// `vec_legalize_ext` for `FFloor`/`FCeil`/`FTrunc`/`FRound` and lowers it to
/// hardware `roundps`/`roundpd`, `vroundps`/`vroundpd`, or `vrndscaleps`/`vrndscalepd`.
fn match_vec_round(
    ctx: &LowerCtx<'_>,
    inst: Inst,
) -> Option<(VecArithOp, VecWidth, LaneType, ValueId)> {
    if inst.op != Opcode::VecSelect || inst.flags.contains(InstFlags::MSB_SELECT) {
        return None;
    }
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false).ok()?;
    if !matches!(lane, LaneType::F32 | LaneType::F64) || !has_hw_vec_round(width, ctx.features) {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 3 {
        return None;
    }
    let mask_v = ValueId::new(ops[0]);
    let t_v = ValueId::new(ops[1]);
    let x = ValueId::new(ops[2]);

    let (lane_bytes, abs_bits, sign_bits, magic_bits, one_bits, half_m1_bits) =
        if lane == LaneType::F64 {
            (
                8usize,
                0x7FFF_FFFF_FFFF_FFFFu64,
                0x8000_0000_0000_0000u64,
                0x4330_0000_0000_0000u64,
                0x3FF0_0000_0000_0000u64,
                0x3FDF_FFFF_FFFF_FFFFu64,
            )
        } else {
            (
                4usize,
                0x7FFF_FFFFu64,
                0x8000_0000u64,
                0x4B00_0000u64,
                0x3F80_0000u64,
                0x3EFF_FFFFu64,
            )
        };

    // Match `is_small = ICmp(Ult, ax_i, magic_i)` where `ax_i = And(Bitcast(x), abs_bits)`.
    let cmp_def = ctx.same_block_def(mask_v)?;
    if cmp_def.op != Opcode::ICmp || ICmpPred::from_u16(cmp_def.aux) != Some(ICmpPred::Ult) {
        return None;
    }
    let cmp_ops = ctx.func.inst_raw_operands(&cmp_def);
    let ax_i = ValueId::new(cmp_ops[0]);
    if !is_splat_const_u64(ctx, ValueId::new(cmp_ops[1]), lane_bytes, magic_bits) {
        return None;
    }
    let ax_i_def = ctx.same_block_def(ax_i)?;
    if ax_i_def.op != Opcode::And {
        return None;
    }
    let ax_i_ops = ctx.func.inst_raw_operands(&ax_i_def);
    let xb = ValueId::new(ax_i_ops[0]);
    if !is_splat_const_u64(ctx, ValueId::new(ax_i_ops[1]), lane_bytes, abs_bits) {
        return None;
    }
    let xb_def = ctx.same_block_def(xb)?;
    if xb_def.op != Opcode::Bitcast || ValueId::new(ctx.func.inst_raw_operands(&xb_def)[0]) != x {
        return None;
    }

    let is_sign_of_xb = |v: ValueId| -> bool {
        let Some(d) = ctx.same_block_def(v) else {
            return false;
        };
        if d.op != Opcode::And {
            return false;
        }
        let o = ctx.func.inst_raw_operands(&d);
        ValueId::new(o[0]) == xb && is_splat_const_u64(ctx, ValueId::new(o[1]), lane_bytes, sign_bits)
    };
    let is_ax = |v: ValueId| -> bool {
        ctx.same_block_def(v).is_some_and(|d| {
            d.op == Opcode::Bitcast && ValueId::new(ctx.func.inst_raw_operands(&d)[0]) == ax_i
        })
    };
    let unwrap_or_sign = |v: ValueId| -> Option<ValueId> {
        let bc_out = ctx.same_block_def(v)?;
        if bc_out.op != Opcode::Bitcast {
            return None;
        }
        let or_def = ctx.same_block_def(ValueId::new(ctx.func.inst_raw_operands(&bc_out)[0]))?;
        if or_def.op != Opcode::Or {
            return None;
        }
        let oo = ctx.func.inst_raw_operands(&or_def);
        if !is_sign_of_xb(ValueId::new(oo[1])) {
            return None;
        }
        let bc_in = ctx.same_block_def(ValueId::new(oo[0]))?;
        if bc_in.op != Opcode::Bitcast {
            return None;
        }
        Some(ValueId::new(ctx.func.inst_raw_operands(&bc_in)[0]))
    };
    let is_ne_of = |v: ValueId, base: ValueId| -> bool {
        let Some(sub_d) = ctx.same_block_def(v) else {
            return false;
        };
        if sub_d.op != Opcode::FSub {
            return false;
        }
        let so = ctx.func.inst_raw_operands(&sub_d);
        if !is_splat_const_u64(ctx, ValueId::new(so[1]), lane_bytes, magic_bits) {
            return false;
        }
        let Some(add_d) = ctx.same_block_def(ValueId::new(so[0])) else {
            return false;
        };
        if add_d.op != Opcode::FAdd {
            return false;
        }
        let ao = ctx.func.inst_raw_operands(&add_d);
        ValueId::new(ao[0]) == base
            && is_splat_const_u64(ctx, ValueId::new(ao[1]), lane_bytes, magic_bits)
    };
    let is_one_adj = |v: ValueId, pred: FCmpPred, lhs: ValueId, rhs: ValueId| -> bool {
        let Some(bc) = ctx.same_block_def(v) else {
            return false;
        };
        if bc.op != Opcode::Bitcast {
            return false;
        }
        let Some(and_d) = ctx.same_block_def(ValueId::new(ctx.func.inst_raw_operands(&bc)[0]))
        else {
            return false;
        };
        if and_d.op != Opcode::And {
            return false;
        }
        let ao = ctx.func.inst_raw_operands(&and_d);
        if !is_splat_const_u64(ctx, ValueId::new(ao[1]), lane_bytes, one_bits) {
            return false;
        }
        let Some(fc) = ctx.same_block_def(ValueId::new(ao[0])) else {
            return false;
        };
        if fc.op != Opcode::FCmp || FCmpPred::from_u16(fc.aux) != Some(pred) {
            return false;
        }
        let fo = ctx.func.inst_raw_operands(&fc);
        ValueId::new(fo[0]) == lhs && ValueId::new(fo[1]) == rhs
    };

    // Case 1: Floor (`FSub(signed_ne, adj)`).
    let t_def = ctx.same_block_def(t_v)?;
    if t_def.op == Opcode::FSub {
        let to = ctx.func.inst_raw_operands(&t_def);
        let sne = ValueId::new(to[0]);
        let adj = ValueId::new(to[1]);
        if let Some(ne) = unwrap_or_sign(sne)
            && is_one_adj(adj, FCmpPred::Ogt, sne, x)
        {
            let sub_d = ctx.same_block_def(ne)?;
            let add_d = ctx.same_block_def(ValueId::new(ctx.func.inst_raw_operands(&sub_d)[0]))?;
            let base = ValueId::new(ctx.func.inst_raw_operands(&add_d)[0]);
            if is_ax(base) && is_ne_of(ne, base) {
                return Some((VecArithOp::Floor, width, lane, x));
            }
        }
        return None;
    }

    // Case 2: Ceil / Trunc / Round (`Bitcast(Or(Bitcast(inner), sign))`).
    let inner = unwrap_or_sign(t_v)?;
    let inner_def = ctx.same_block_def(inner)?;
    if inner_def.op == Opcode::FAdd {
        let io = ctx.func.inst_raw_operands(&inner_def);
        let sne = ValueId::new(io[0]);
        let adj = ValueId::new(io[1]);
        if let Some(ne) = unwrap_or_sign(sne)
            && is_one_adj(adj, FCmpPred::Olt, sne, x)
        {
            let sub_d = ctx.same_block_def(ne)?;
            let add_d = ctx.same_block_def(ValueId::new(ctx.func.inst_raw_operands(&sub_d)[0]))?;
            let base = ValueId::new(ctx.func.inst_raw_operands(&add_d)[0]);
            if is_ax(base) && is_ne_of(ne, base) {
                return Some((VecArithOp::Ceil, width, lane, x));
            }
        }
        return None;
    }
    if inner_def.op == Opcode::FSub {
        let io = ctx.func.inst_raw_operands(&inner_def);
        let ne = ValueId::new(io[0]);
        let adj = ValueId::new(io[1]);
        let sub_d = ctx.same_block_def(ne)?;
        if sub_d.op != Opcode::FSub {
            return None;
        }
        let add_d = ctx.same_block_def(ValueId::new(ctx.func.inst_raw_operands(&sub_d)[0]))?;
        if add_d.op != Opcode::FAdd {
            return None;
        }
        let base = ValueId::new(ctx.func.inst_raw_operands(&add_d)[0]);
        if !is_ne_of(ne, base) || !is_one_adj(adj, FCmpPred::Ogt, ne, base) {
            return None;
        }
        if is_ax(base) {
            return Some((VecArithOp::Trunc, width, lane, x));
        }
        let base_def = ctx.same_block_def(base)?;
        if base_def.op == Opcode::FAdd {
            let bo = ctx.func.inst_raw_operands(&base_def);
            if is_ax(ValueId::new(bo[0]))
                && is_splat_const_u64(ctx, ValueId::new(bo[1]), lane_bytes, half_m1_bits)
            {
                return Some((VecArithOp::Round, width, lane, x));
            }
        }
    }
    None
}
