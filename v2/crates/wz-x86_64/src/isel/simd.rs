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
use crate::simd::{plan_shuffle, plan_touches_eflags};
use crate::vcode::{
    MKind, ScalarFpOp, VecArithOp, VecCmpPred, VecReduceOp, def_any, def_tied, early_clobber_any,
    use_any,
};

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
        Opcode::VecSwizzle => Err(CodegenError::unsupported(inst.op.as_str())),
        other => Err(CodegenError::unsupported(other.as_str())),
    }
}

fn lower_const_vec(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, _, _) = vec_type_info(ty, ctx.features, false)?;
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
            bytes: Box::new(bytes),
        },
        &[def_any(dst)],
    );
    Ok(())
}

fn lower_vec_splat(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let (width, lane, _) = vec_type_info(ty, ctx.features, true)?;
    let scalar = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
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
    ctx.vcode.push_inst(
        MKind::VecExtractLane { width, lane, index },
        &[use_any(vec), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_insert_lane(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let vec_v = ValueId::new(ops[0]);
    let scalar_v = ValueId::new(ops[1]);
    let (width, lane, lanes) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    if !ctx.features.sse41 && lane != LaneType::I16 {
        // Baseline SSE2 insert fallbacks use GPR shift/mask/rotate ops that clobber EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    let index = inst.aux as u8;
    if index >= lanes {
        return Err(CodegenError::new(format!(
            "wz-x86_64: VecInsertLane index {index} out of range (lanes={lanes})"
        )));
    }
    let vec = ctx.val_reg(vec_v)?;
    let scalar = ctx.val_reg(scalar_v)?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecInsertLane { width, lane, index },
        &[use_any(vec), use_any(scalar), def_tied(dst, 0)],
    );
    Ok(())
}

fn lower_vec_shuffle(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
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
    let mask_i16: Vec<i16> = sm
        .as_slice()
        .iter()
        .map(|&m| if u16::from(m) < limit { i16::from(m) } else { -1 })
        .collect();
    let plan = plan_shuffle(width, lane.bytes() as u8, &mask_i16, ctx.features);
    if plan_touches_eflags(&plan) {
        // Only the `Sse2ScalarPack` fallback emits GPR shifts/masks that clobber EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    let a = ctx.val_reg(a_v)?;
    let b = ctx.val_reg(b_v)?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecShuffle {
            width,
            plan: Box::new(plan),
        },
        &[use_any(a), use_any(b), def_any(dst)],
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
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    if width == VecWidth::V256 && !ctx.features.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSelect without AVX2"));
    }
    let mask = ctx.val_reg(ValueId::new(ops[0]))?;
    let true_v = ctx.val_reg(ValueId::new(ops[1]))?;
    let false_v = ctx.val_reg(ValueId::new(ops[2]))?;
    let dst = ctx.val_reg(inst.result)?;
    let msb_select = inst.flags.contains(InstFlags::MSB_SELECT);
    if msb_select {
        let rc = match width {
            VecWidth::V128 => RegClass::Vec128,
            VecWidth::V256 => RegClass::Vec256,
            VecWidth::V512 => RegClass::Vec512,
        };
        let scratch = ctx.vcode.new_vreg(rc);
        ctx.vcode.push_inst(
            MKind::VecSelect {
                width,
                lane,
                msb_select: true,
            },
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
            MKind::VecSelect {
                width,
                lane,
                msb_select: false,
            },
            &[use_any(mask), use_any(true_v), use_any(false_v), def_any(dst)],
        );
    }
    Ok(())
}

fn lower_vec_popcnt(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, true)?;
    let vec = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    let needs_scratch = ctx.features.ssse3
        && lane == LaneType::I8
        && matches!(width, VecWidth::V128 | VecWidth::V256);
    if needs_scratch {
        let rc = match width {
            VecWidth::V128 => RegClass::Vec128,
            VecWidth::V256 => RegClass::Vec256,
            VecWidth::V512 => RegClass::Vec512,
        };
        let t1 = ctx.vcode.new_vreg(rc);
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
    if !(ctx.features.supports_avx512()
        && ctx.features.avx512bw
        && ctx.features.avx512dq
        && ctx.features.avx512vl
        && matches!(lane, LaneType::I32 | LaneType::I64))
    {
        return Err(CodegenError::unsupported("vector clz without x86-64-v4 AVX-512CD"));
    }
    let a = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecLzcnt { width, lane },
        &[use_any(a), def_any(dst)],
    );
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
    if !ctx.features.fma && !ctx.features.supports_avx512() {
        return Err(CodegenError::unsupported("vector fma without FMA feature"));
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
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
    let a = ctx.val_reg(lhs_v)?;
    let b = ctx.val_reg(rhs_v)?;
    let dst = ctx.val_reg(inst.result)?;
    // On non-AVX 2-address SSE, `Slt`/`Sge`/`Ult`/`Uge` evaluate `rhs > lhs` so tying
    // `dst` to `rhs` (operand 1) avoids 2 `movdqa` register-swap copies in `emit_vec_icmp`.
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else if matches!(
        pred,
        ICmpPred::Slt | ICmpPred::Sge | ICmpPred::Ult | ICmpPred::Uge
    ) {
        def_tied(dst, 1)
    } else {
        def_tied(dst, 0)
    };
    ctx.vcode.push_inst(
        MKind::VecCmp {
            width,
            lane,
            pred: VecCmpPred::Int(pred),
        },
        &[use_any(a), use_any(b), d],
    );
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
    let (width, _, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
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
    let (width, _, _) = vec_type_info(ctx.val_ty(val_v), ctx.features, false)?;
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
            addr,
        },
        &mops,
    );
    Ok(())
}

fn supports_evex_masked_mem(width: VecWidth, lane: LaneType, f: X86_64Features) -> bool {
    f.supports_avx512()
        && (width == VecWidth::V512 || f.avx512vl)
        && (lane.bytes() >= 4 || f.avx512bw)
}

fn lower_vec_masked_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let (width, lane, _) = vec_type_info(ctx.result_ty(inst), ctx.features, false)?;
    if !supports_evex_masked_mem(width, lane, ctx.features) {
        return Err(CodegenError::unsupported("vec_masked_load"));
    }
    if matches!(width, VecWidth::V256 | VecWidth::V512) {
        ctx.vcode.uses_wide_avx = true;
    }
    let ptr = ctx.val_reg(ValueId::new(ops[0]))?;
    let mask = ctx.val_reg(ValueId::new(ops[1]))?;
    let passthru = ctx.val_reg(ValueId::new(ops[2]))?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::VecMaskedLoad { width, lane },
        &[use_any(ptr), use_any(mask), use_any(passthru), def_any(dst)],
    );
    Ok(())
}

fn lower_vec_masked_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let val_v = ValueId::new(ops[2]);
    let (width, lane, _) = vec_type_info(ctx.val_ty(val_v), ctx.features, false)?;
    if !supports_evex_masked_mem(width, lane, ctx.features) {
        return Err(CodegenError::unsupported("vec_masked_store"));
    }
    if matches!(width, VecWidth::V256 | VecWidth::V512) {
        ctx.vcode.uses_wide_avx = true;
    }
    let ptr = ctx.val_reg(ValueId::new(ops[0]))?;
    let mask = ctx.val_reg(ValueId::new(ops[1]))?;
    let val = ctx.val_reg(val_v)?;
    ctx.vcode.push_inst(
        MKind::VecMaskedStore { width, lane },
        &[use_any(ptr), use_any(mask), use_any(val)],
    );
    Ok(())
}
