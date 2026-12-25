//! Scalar integer, BMI1/BMI2/LZCNT/POPCNT, `FlagToken` carry chains, IEEE-754
//! floating-point, memory, atomic, and terminator instruction selection
//! (`07-wz-x86_64.md` §3).

use wz_ir::{
    AtomicOrder, AtomicRmwOp, BlockId, ConstData, DataId, DataSection, EhAux, EhClause, FCmpPred,
    GlobalRef, ICmpPred, Inst, InstFlags, LaneType, Opcode, TrapCode, TypeId, ValueId,
};
use wz_regalloc::{Constraint, Operand, PRegSet, RegClass, RematKind, VReg};
use wz_target::{CallingConv, ObjectFormat};

use crate::CodegenError;
use crate::abi::RetLoc;
use crate::enc::regs::{Cc, Gpr, GprSize, Scale, VecWidth};
use crate::regs::{call_clobbers, preg_gpr};
use crate::vcode::{
    AluOp, Bmi1Op, Bmi2Op, ItaniumLpDesc, MKind, ScalarCvtKind, ScalarFpOp, TlsModel, UnaryOp,
    VAddr, def_any, def_fixed, def_tied, use_any, use_fixed,
};

use super::{LowerCtx, PendingCarry, SehLowerMode, ValRep};

pub(super) fn lower_scalar_inst(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    match inst.op {
        // --- Constants & SSA ---
        Opcode::ConstInt => lower_const_int(ctx, inst),
        Opcode::ConstFloat => lower_const_float(ctx, inst),
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => lower_const_zero(ctx, inst),
        Opcode::ExtractResult => lower_extract_result(ctx, inst),
        Opcode::Phi => Ok(()),

        // --- Integer Arithmetic ---
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor => {
            lower_int_binop(ctx, inst)
        }
        Opcode::Neg | Opcode::Not => lower_int_unop(ctx, inst),
        Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem => lower_div_rem(ctx, inst),
        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
            lower_int_overflow(ctx, inst)
        }
        Opcode::AddCarry | Opcode::SubBorrow => lower_carry_borrow(ctx, inst),

        // --- Shifts, Rotates & Bit Manipulation ---
        Opcode::Shl | Opcode::LShr | Opcode::AShr | Opcode::Rotl | Opcode::Rotr => {
            lower_shift_rotate(ctx, inst)
        }
        Opcode::Clz => lower_clz(ctx, inst),
        Opcode::Ctz => lower_ctz(ctx, inst),
        Opcode::Popcnt => lower_popcnt(ctx, inst),
        Opcode::Bswap => lower_bswap(ctx, inst),
        Opcode::BitRev => lower_bitrev(ctx, inst),

        // --- Comparisons, Select & Casts ---
        Opcode::ICmp => lower_icmp(ctx, inst),
        Opcode::Select => lower_select(ctx, inst),
        Opcode::Trunc => lower_trunc(ctx, inst),
        Opcode::ZExt => lower_zext(ctx, inst),
        Opcode::SExt => lower_sext(ctx, inst),
        Opcode::PtrToInt | Opcode::IntToPtr => lower_ptr_int_cast(ctx, inst),
        Opcode::Bitcast => lower_bitcast(ctx, inst),

        // --- IEEE-754 Scalar Floating-Point ---
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FSqrt
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::Fma => lower_scalar_fp(ctx, inst),
        Opcode::FRem => lower_frem(ctx, inst),
        Opcode::FCopySign => lower_fcopysign(ctx, inst),
        Opcode::FCmp => lower_fcmp(ctx, inst),
        Opcode::FPTrunc | Opcode::FPExt => lower_fp_width_cast(ctx, inst),
        Opcode::SIToFP | Opcode::UIToFP => lower_int_to_fp(ctx, inst),
        Opcode::FPToSI | Opcode::FPToUI => lower_fp_to_int(ctx, inst),
        Opcode::FPToSISat | Opcode::FPToUISat => lower_fp_to_int_sat(ctx, inst),

        // --- Memory, Globals & Atomics ---
        Opcode::AddrOfSlot => lower_addr_of_slot(ctx, inst),
        Opcode::AddrOfGlobal => lower_addr_of_global(ctx, inst),
        Opcode::PtrOffset => lower_ptr_offset(ctx, inst),
        Opcode::Load => lower_load(ctx, inst),
        Opcode::Store => lower_store(ctx, inst),
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => lower_mem_intrinsic(ctx, inst),
        Opcode::LifetimeStart | Opcode::LifetimeEnd => Ok(()),
        Opcode::AtomicLoad => lower_atomic_load(ctx, inst),
        Opcode::AtomicStore => lower_atomic_store(ctx, inst),
        Opcode::AtomicRmw => lower_atomic_rmw(ctx, inst),
        Opcode::AtomicCmpXchg => lower_atomic_cmpxchg(ctx, inst),
        Opcode::Fence => lower_fence(ctx, inst),

        // --- Calls & Terminators ---
        Opcode::Call | Opcode::IndirectCall => ctx.lower_call(inst),
        Opcode::TailCall => ctx.lower_tail_call(inst),
        Opcode::Jump => lower_jump(ctx, inst),
        Opcode::Branch => lower_branch(ctx, inst),
        Opcode::Switch => ctx.lower_switch(inst),
        Opcode::Return => lower_return(ctx, inst),
        Opcode::Trap => lower_trap(ctx, inst),
        Opcode::Unreachable => {
            ctx.vcode.push_inst(MKind::Ud2, &[]);
            Ok(())
        }

        // --- Win64 MSVC SEH & Invokes ---
        Opcode::Invoke => ctx.lower_invoke(inst),
        Opcode::CleanupPad | Opcode::CatchPad => {
            if matches!(ctx.seh, Some(SehLowerMode::Funclet { .. })) {
                Ok(())
            } else {
                Err(CodegenError::unsupported(inst.op.as_str()))
            }
        }
        Opcode::CleanupRet => {
            if matches!(ctx.seh, Some(SehLowerMode::Funclet { .. })) {
                ctx.vcode.push_inst(MKind::Ret, &[]);
                Ok(())
            } else {
                Err(CodegenError::unsupported(inst.op.as_str()))
            }
        }
        Opcode::CatchRet => {
            let Some(SehLowerMode::Funclet {
                parent_sym,
                parent_block_offsets,
                ..
            }) = &ctx.seh
            else {
                return Err(CodegenError::unsupported(inst.op.as_str()));
            };
            let ops = ctx.func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return Err(CodegenError::new(
                    "wz-x86_64: catchret missing target block".to_owned(),
                ));
            }
            let target_ir = BlockId::new(ops[1]);
            let &target_off = parent_block_offsets.get(&target_ir).ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-x86_64: catchret target {target_ir} missing in parent block offsets"
                ))
            })?;
            let parent_sym = *parent_sym;
            ctx.vcode.push_inst(
                MKind::SehCatchRet {
                    parent_sym,
                    target_offset: i64::from(target_off),
                },
                &[],
            );
            Ok(())
        }

        // --- Itanium EH (SysV64 ELF64 / Intel macOS Mach-O) ---
        Opcode::LandingPad => lower_landing_pad(ctx, inst),
        Opcode::Resume => lower_resume(ctx, inst),

        // --- Inline Assembly ---
        Opcode::InlineAsm => super::asm::lower_inline_asm(ctx, inst),

        // --- Fail-closed unsupported (CatchSwitch outside SEH outlining) ---
        Opcode::CatchSwitch => Err(CodegenError::unsupported(inst.op.as_str())),
        other => Err(CodegenError::unsupported(other.as_str())),
    }
}

pub(super) fn int_gpr_size(ty: TypeId) -> Result<GprSize, CodegenError> {
    match ty {
        TypeId::I1 | TypeId::I8 => Ok(GprSize::B8),
        TypeId::I16 => Ok(GprSize::B16),
        TypeId::I32 => Ok(GprSize::B32),
        TypeId::I64 | TypeId::PTR => Ok(GprSize::B64),
        other => Err(CodegenError::unsupported(&format!(
            "scalar GPR size for {other}"
        ))),
    }
}

fn icmp_to_cc(pred: ICmpPred) -> Cc {
    match pred {
        ICmpPred::Eq => Cc::E,
        ICmpPred::Ne => Cc::Ne,
        ICmpPred::Slt => Cc::L,
        ICmpPred::Sle => Cc::Le,
        ICmpPred::Sgt => Cc::G,
        ICmpPred::Sge => Cc::Ge,
        ICmpPred::Ult => Cc::B,
        ICmpPred::Ule => Cc::Be,
        ICmpPred::Ugt => Cc::A,
        ICmpPred::Uge => Cc::Ae,
    }
}

fn offset_vaddr(addr: VAddr, delta: i32) -> VAddr {
    match addr {
        VAddr::BaseDisp { base_op, disp, seg } => VAddr::BaseDisp {
            base_op,
            disp: disp.wrapping_add(delta),
            seg,
        },
        VAddr::BaseIndexDisp {
            base_op,
            index_op,
            scale,
            disp,
            seg,
        } => VAddr::BaseIndexDisp {
            base_op,
            index_op,
            scale,
            disp: disp.wrapping_add(delta),
            seg,
        },
        VAddr::FrameSlot { slot, disp } => VAddr::FrameSlot {
            slot,
            disp: disp.wrapping_add(delta),
        },
        VAddr::OutArg { disp } => VAddr::OutArg {
            disp: disp.wrapping_add(delta),
        },
        VAddr::InArg { disp } => VAddr::InArg {
            disp: disp.wrapping_add(delta),
        },
        VAddr::RipLabel { label, addend } => VAddr::RipLabel {
            label,
            addend: addend.wrapping_add(delta),
        },
        VAddr::RipSym { sym, reloc, addend } => VAddr::RipSym {
            sym,
            reloc,
            addend: addend.wrapping_add(i64::from(delta)),
        },
    }
}

// ---------------------------------------------------------------------------
// Constants & ExtractResult
// ---------------------------------------------------------------------------

fn lower_const_int(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let ConstData::Int(bits) = ctx
        .func
        .aux_consts
        .get(inst.ops_start as usize)
        .copied()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ConstInt index".to_owned()))?
    else {
        return Err(CodegenError::new(
            "wz-x86_64: ConstInt aux mismatch".to_owned(),
        ));
    };
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(inst.result)?;
        ctx.materialize_const_into(lo, GprSize::B64, bits as u64);
        ctx.materialize_const_into(hi, GprSize::B64, (bits >> 64) as u64);
    } else {
        let dst = ctx.val_reg(inst.result)?;
        let size = match ty {
            TypeId::I64 | TypeId::PTR => GprSize::B64,
            _ => GprSize::B32,
        };
        let masked = match ty {
            TypeId::I1 => (bits as u64) & 1,
            TypeId::I8 => (bits as u64) & 0xFF,
            TypeId::I16 => (bits as u64) & 0xFFFF,
            TypeId::I32 => (bits as u64) & 0xFFFF_FFFF,
            _ => bits as u64,
        };
        ctx.materialize_const_into(dst, size, masked);
    }
    Ok(())
}

fn lower_const_float(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let ConstData::Float(bits) = ctx
        .func
        .aux_consts
        .get(inst.ops_start as usize)
        .copied()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ConstFloat index".to_owned()))?
    else {
        return Err(CodegenError::new(
            "wz-x86_64: ConstFloat aux mismatch".to_owned(),
        ));
    };
    let dst = ctx.val_reg(inst.result)?;
    match ty {
        TypeId::F32 => {
            let raw = bits as u32;
            if raw == 0 {
                ctx.vcode.push_inst(
                    MKind::VecConst {
                        width: VecWidth::V128,
                        bytes: Box::new([0u8; 64]),
                    },
                    &[def_any(dst)],
                );
            } else {
                let tmp = ctx.materialize_const(GprSize::B32, u64::from(raw));
                ctx.vcode.push_inst(
                    MKind::ScalarCvt {
                        kind: ScalarCvtKind::GprToXmm32,
                    },
                    &[use_any(tmp), def_any(dst)],
                );
            }
            ctx.vcode.set_remat(dst, RematKind::ConstF32(raw));
        }
        TypeId::F64 => {
            let raw = bits as u64;
            if raw == 0 {
                ctx.vcode.push_inst(
                    MKind::VecConst {
                        width: VecWidth::V128,
                        bytes: Box::new([0u8; 64]),
                    },
                    &[def_any(dst)],
                );
            } else {
                let tmp = ctx.materialize_const(GprSize::B64, raw);
                ctx.vcode.push_inst(
                    MKind::ScalarCvt {
                        kind: ScalarCvtKind::GprToXmm64,
                    },
                    &[use_any(tmp), def_any(dst)],
                );
            }
            ctx.vcode.set_remat(dst, RematKind::ConstF64(raw));
        }
        other => return Err(CodegenError::unsupported(&format!("ConstFloat {other}"))),
    }
    Ok(())
}

fn lower_const_zero(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    match ctx.val_reps[inst.result.index()] {
        ValRep::None => Ok(()),
        ValRep::Single(v) => {
            if ty.is_float() {
                ctx.vcode.push_inst(
                    MKind::VecConst {
                        width: VecWidth::V128,
                        bytes: Box::new([0u8; 64]),
                    },
                    &[def_any(v)],
                );
                if ty == TypeId::F32 {
                    ctx.vcode.set_remat(v, RematKind::ConstF32(0));
                } else if ty == TypeId::F64 {
                    ctx.vcode.set_remat(v, RematKind::ConstF64(0));
                }
            } else if let Some((w, _, _)) = ty.vec_info() {
                let vw = super::simd::ir_vec_width(w, ctx.features)?;
                ctx.vcode.push_inst(
                    MKind::VecConst {
                        width: vw,
                        bytes: Box::new([0u8; 64]),
                    },
                    &[def_any(v)],
                );
            } else {
                ctx.materialize_const_into(v, GprSize::B32, 0);
            }
            Ok(())
        }
        ValRep::Pair(a, b) => {
            zero_one_vreg(ctx, a);
            zero_one_vreg(ctx, b);
            Ok(())
        }
        ValRep::Triple(a, b, c) => {
            zero_one_vreg(ctx, a);
            zero_one_vreg(ctx, b);
            zero_one_vreg(ctx, c);
            Ok(())
        }
    }
}

fn zero_one_vreg(ctx: &mut LowerCtx<'_>, v: VReg) {
    match ctx.vcode.classes[v.index()] {
        RegClass::Gpr64 => ctx.materialize_const_into(v, GprSize::B32, 0),
        RegClass::Vec128 => {
            ctx.vcode.push_inst(
                MKind::VecConst {
                    width: VecWidth::V128,
                    bytes: Box::new([0u8; 64]),
                },
                &[def_any(v)],
            );
        }
        RegClass::Vec256 => {
            ctx.vcode.push_inst(
                MKind::VecConst {
                    width: VecWidth::V256,
                    bytes: Box::new([0u8; 64]),
                },
                &[def_any(v)],
            );
        }
        RegClass::Vec512 => {
            ctx.vcode.push_inst(
                MKind::VecConst {
                    width: VecWidth::V512,
                    bytes: Box::new([0u8; 64]),
                },
                &[def_any(v)],
            );
        }
        RegClass::Predicate => {
            ctx.vcode.push_inst(
                MKind::MovImm {
                    size: GprSize::B32,
                    imm: 0,
                },
                &[def_any(v)],
            );
        }
    }
}

fn lower_extract_result(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let pair_val = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let idx = inst.aux;
    // Multi-output `TypeId::TOKEN` producer (e.g. `InlineAsm` with `>= 2` outputs).
    if let Some(multi) = ctx.multi_results.get(&pair_val).cloned() {
        let &(src_v, src_ty) = multi.get(idx as usize).ok_or_else(|| {
            CodegenError::new(format!(
                "wz-x86_64: ExtractResult index {idx} out of range for multi-output token (len {})",
                multi.len()
            ))
        })?;
        let dst = ctx.val_reg(inst.result)?;
        let dst_ty = ctx.result_ty(inst);
        if dst_ty == src_ty || !dst_ty.is_int() || !src_ty.is_int() {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src_v), def_any(dst)]);
        } else {
            let dst_bits = dst_ty.int_bits().unwrap_or(64);
            let src_bits = src_ty.int_bits().unwrap_or(64);
            if dst_bits < src_bits {
                match dst_ty {
                    TypeId::I1 => {
                        ctx.flush_carry_before_clobber();
                        ctx.vcode.push_inst(
                            MKind::AluRI {
                                op: AluOp::And,
                                size: GprSize::B32,
                                imm: 1,
                            },
                            &[use_any(src_v), def_tied(dst, 0)],
                        );
                    }
                    TypeId::I8 | TypeId::I16 => {
                        ctx.vcode.push_inst(
                            MKind::MovExtend {
                                src_size: if dst_ty == TypeId::I8 {
                                    GprSize::B8
                                } else {
                                    GprSize::B16
                                },
                                dst_size: GprSize::B32,
                                signed: false,
                            },
                            &[use_any(src_v), def_any(dst)],
                        );
                    }
                    TypeId::I32 => {
                        ctx.vcode.push_inst(
                            MKind::MovExtend {
                                src_size: GprSize::B32,
                                dst_size: GprSize::B64,
                                signed: false,
                            },
                            &[use_any(src_v), def_any(dst)],
                        );
                    }
                    _ => {
                        ctx.vcode
                            .push_inst(MKind::Copy, &[use_any(src_v), def_any(dst)]);
                    }
                }
            } else {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(src_v), def_any(dst)]);
            }
        }
        return Ok(());
    }
    // Fast path: preserve live `FlagToken` carry chains without forcing `setc`!
    if let Some(mut pc) = ctx.pending_carry
        && pc.pair_val == pair_val
    {
        if idx == 1 {
            let dst = match ctx.val_reps[inst.result.index()] {
                ValRep::Single(v) => v,
                _ => {
                    return Err(CodegenError::new(
                        "wz-x86_64: carry ExtractResult must be single VReg".to_owned(),
                    ));
                }
            };
            if pc.materialized {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(pc.cf_vreg), def_any(dst)]);
                ctx.carry_vreg_ready.insert(inst.result, dst);
            } else if pc.extracted_cf.is_some() {
                // Duplicate `ExtractResult(%p, 1)` before materialization: materialize the
                // pending carry now so the earlier extraction's VReg is defined, then copy.
                ctx.materialize_pending_carry();
                let pc_now = ctx.pending_carry.unwrap();
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(pc_now.cf_vreg), def_any(dst)]);
                ctx.carry_vreg_ready.insert(inst.result, dst);
            } else {
                pc.extracted_cf = Some(inst.result);
                pc.extracted_vreg = Some(dst);
                ctx.pending_carry = Some(pc);
            }
            return Ok(());
        }
        // Extracting sum (`idx == 0`) is flag-preserving (`Copy`) and MUST NOT materialize carry.
        match (ctx.val_reps[pair_val.index()], ctx.val_reps[inst.result.index()]) {
            (ValRep::Pair(s, _), ValRep::Single(dst)) => {
                ctx.vcode.push_inst(MKind::Copy, &[use_any(s), def_any(dst)]);
                return Ok(());
            }
            (ValRep::Triple(lo, hi, _), ValRep::Pair(dlo, dhi)) => {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lo), def_any(dlo)]);
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(hi), def_any(dhi)]);
                return Ok(());
            }
            _ => {}
        }
    }

    match ctx.val_reps[pair_val.index()] {
        ValRep::Pair(a, b) => {
            let src = if idx == 0 { a } else { b };
            let dst = ctx.val_reg(inst.result)?;
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        }
        ValRep::Triple(lo, hi, flag) => {
            if idx == 0 {
                let (dlo, dhi) = ctx.val_pair(inst.result)?;
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lo), def_any(dlo)]);
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(hi), def_any(dhi)]);
            } else {
                let dst = ctx.val_reg(inst.result)?;
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(flag), def_any(dst)]);
            }
        }
        other => {
            return Err(CodegenError::new(format!(
                "wz-x86_64: ExtractResult on non-pair {other:?}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scalar Integer ALU, BMI1/BMI2 & i128
// ---------------------------------------------------------------------------

fn lower_int_binop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let ty = ctx.result_ty(inst);

    if ty == TypeId::I128 {
        return lower_i128_binop(ctx, inst.op, lhs_v, rhs_v, inst.result);
    }

    let size = int_gpr_size(ty)?;
    let dst = ctx.val_reg(inst.result)?;

    // BMI1 / BMI2 pattern matching on 32/64-bit ops (`07-wz-x86_64.md` §3.1).
    if matches!(size, GprSize::B32 | GprSize::B64) {
        if inst.op == Opcode::And && ctx.features.bmi1 {
            if let Some(a) = match_not(ctx, lhs_v) {
                let ar = ctx.val_reg(a)?;
                let br = ctx.val_reg(rhs_v)?;
                ctx.vcode.push_inst(
                    MKind::Bmi1 {
                        op: Bmi1Op::Andn,
                        size,
                    },
                    &[use_any(ar), use_any(br), def_any(dst)],
                );
                return Ok(());
            }
            if let Some(a) = match_not(ctx, rhs_v) {
                let ar = ctx.val_reg(a)?;
                let br = ctx.val_reg(lhs_v)?;
                ctx.vcode.push_inst(
                    MKind::Bmi1 {
                        op: Bmi1Op::Andn,
                        size,
                    },
                    &[use_any(ar), use_any(br), def_any(dst)],
                );
                return Ok(());
            }
            if let Some(x) = match_neg_of(ctx, lhs_v, rhs_v).or_else(|| match_neg_of(ctx, rhs_v, lhs_v)) {
                let xr = ctx.val_reg(x)?;
                ctx.vcode.push_inst(
                    MKind::Bmi1 {
                        op: Bmi1Op::Blsi,
                        size,
                    },
                    &[use_any(xr), def_any(dst)],
                );
                return Ok(());
            }
            if let Some(x) = match_dec_of(ctx, lhs_v, rhs_v).or_else(|| match_dec_of(ctx, rhs_v, lhs_v)) {
                let xr = ctx.val_reg(x)?;
                ctx.vcode.push_inst(
                    MKind::Bmi1 {
                        op: Bmi1Op::Blsr,
                        size,
                    },
                    &[use_any(xr), def_any(dst)],
                );
                return Ok(());
            }
        }
        if inst.op == Opcode::Xor
            && ctx.features.bmi1
            && let Some(x) =
                match_dec_of(ctx, lhs_v, rhs_v).or_else(|| match_dec_of(ctx, rhs_v, lhs_v))
        {
            let xr = ctx.val_reg(x)?;
            ctx.vcode.push_inst(
                MKind::Bmi1 {
                    op: Bmi1Op::Blsmsk,
                    size,
                },
                &[use_any(xr), def_any(dst)],
            );
            return Ok(());
        }
        if inst.op == Opcode::And && ctx.features.bmi2 {
            if let Some(n) = match_low_bitmask(ctx, rhs_v) {
                let xr = ctx.val_reg(lhs_v)?;
                let nr = ctx.val_reg(n)?;
                ctx.vcode.push_inst(
                    MKind::Bmi2 {
                        op: Bmi2Op::Bzhi,
                        size,
                    },
                    &[use_any(xr), use_any(nr), def_any(dst)],
                );
                return Ok(());
            }
            if let Some(n) = match_low_bitmask(ctx, lhs_v) {
                let xr = ctx.val_reg(rhs_v)?;
                let nr = ctx.val_reg(n)?;
                ctx.vcode.push_inst(
                    MKind::Bmi2 {
                        op: Bmi2Op::Bzhi,
                        size,
                    },
                    &[use_any(xr), use_any(nr), def_any(dst)],
                );
                return Ok(());
            }
        }
    }

    let op = match inst.op {
        Opcode::Add => AluOp::Add,
        Opcode::Sub => AluOp::Sub,
        Opcode::Mul => AluOp::Imul,
        Opcode::And => AluOp::And,
        Opcode::Or => AluOp::Or,
        Opcode::Xor => AluOp::Xor,
        _ => unreachable!(),
    };
    let alu_size = if size == GprSize::B8 && op == AluOp::Imul {
        GprSize::B32
    } else {
        size
    };

    let lhs = ctx.val_reg(lhs_v)?;
    if inst.op == Opcode::Add && size == GprSize::B64 {
        if let Some(imm) = ctx.const_imm32(rhs_v, ty) {
            if imm == 0 {
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lhs), def_any(dst)]);
            } else {
                ctx.vcode.push_inst(
                    MKind::LeaMem {
                        addr: VAddr::BaseDisp {
                            base_op: 0,
                            disp: imm,
                            seg: None,
                        },
                    },
                    &[use_any(lhs), def_any(dst)],
                );
            }
            return Ok(());
        }
        let rhs = ctx.val_reg(rhs_v)?;
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::BaseIndexDisp {
                    base_op: 0,
                    index_op: 1,
                    scale: Scale::S1,
                    disp: 0,
                    seg: None,
                },
            },
            &[use_any(lhs), use_any(rhs), def_any(dst)],
        );
        return Ok(());
    }
    if inst.op == Opcode::Mul
        && size == GprSize::B64
        && let Some(c) = ctx.const_int_val(rhs_v)
        && c > 1
    {
        let k = c.trailing_zeros();
        let odd = c >> k;
        if let Some(scale) = match odd {
            3 => Some(Scale::S2),
            5 => Some(Scale::S4),
            9 => Some(Scale::S8),
            _ => None,
        } && k <= 60
        {
            if k == 0 {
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
            } else {
                let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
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
                    &[use_any(lhs), use_any(lhs), def_any(tmp)],
                );
                ctx.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::Shl,
                        size: GprSize::B64,
                        imm: k as i32,
                    },
                    &[use_any(tmp), def_tied(dst, 0)],
                );
            }
            return Ok(());
        }
    }
    if let Some(imm) = ctx.const_imm32(rhs_v, ty) {
        ctx.vcode.push_inst(
            MKind::AluRI {
                op,
                size: alu_size,
                imm,
            },
            &[use_any(lhs), def_tied(dst, 0)],
        );
    } else {
        let rhs = ctx.val_reg(rhs_v)?;
        ctx.vcode.push_inst(
            MKind::AluRR { op, size: alu_size },
            &[use_any(lhs), use_any(rhs), def_tied(dst, 0)],
        );
    }
    Ok(())
}

fn match_not(ctx: &LowerCtx<'_>, v: ValueId) -> Option<ValueId> {
    let def = ctx.same_block_def(v)?;
    if def.op == Opcode::Not {
        Some(ValueId::new(ctx.func.inst_raw_operands(&def)[0]))
    } else {
        None
    }
}

fn match_neg_of(ctx: &LowerCtx<'_>, x: ValueId, maybe_neg: ValueId) -> Option<ValueId> {
    let def = ctx.same_block_def(maybe_neg)?;
    if def.op == Opcode::Neg && ValueId::new(ctx.func.inst_raw_operands(&def)[0]) == x {
        Some(x)
    } else {
        None
    }
}

fn match_dec_of(ctx: &LowerCtx<'_>, x: ValueId, maybe_dec: ValueId) -> Option<ValueId> {
    let def = ctx.same_block_def(maybe_dec)?;
    let ops = ctx.func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    let ty = ctx.val_ty(x);
    if def.op == Opcode::Sub && a == x && ctx.const_imm32(b, ty) == Some(1) {
        return Some(x);
    }
    if def.op == Opcode::Add && a == x && ctx.const_imm32(b, ty) == Some(-1) {
        return Some(x);
    }
    None
}

/// Matches `(1 << n) - 1` for BMI2 `bzhi`.
fn match_low_bitmask(ctx: &LowerCtx<'_>, v: ValueId) -> Option<ValueId> {
    let sub = ctx.same_block_def(v)?;
    if sub.op != Opcode::Sub {
        return None;
    }
    let s_ops = ctx.func.inst_raw_operands(&sub);
    let shl_v = ValueId::new(s_ops[0]);
    let one_v = ValueId::new(s_ops[1]);
    if ctx.const_int_val(one_v) != Some(1) {
        return None;
    }
    let shl = ctx.same_block_def(shl_v)?;
    if shl.op != Opcode::Shl {
        return None;
    }
    let sh_ops = ctx.func.inst_raw_operands(&shl);
    if ctx.const_int_val(ValueId::new(sh_ops[0])) == Some(1) {
        Some(ValueId::new(sh_ops[1]))
    } else {
        None
    }
}

fn lower_i128_binop(
    ctx: &mut LowerCtx<'_>,
    op: Opcode,
    lhs_v: ValueId,
    rhs_v: ValueId,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    let (alo, ahi) = ctx.val_pair(lhs_v)?;
    let (blo, bhi) = ctx.val_pair(rhs_v)?;
    let (dlo, dhi) = ctx.val_pair(res_v)?;
    match op {
        Opcode::Add => {
            let tok = ctx.vcode.new_flag_token();
            ctx.vcode.push_inst(
                MKind::AddCarry {
                    size: GprSize::B64,
                    carry_in: None,
                    carry_out: Some(tok),
                },
                &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AddCarry {
                    size: GprSize::B64,
                    carry_in: Some(tok),
                    carry_out: None,
                },
                &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
            );
        }
        Opcode::Sub => {
            let tok = ctx.vcode.new_flag_token();
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: None,
                    borrow_out: Some(tok),
                },
                &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(tok),
                    borrow_out: None,
                },
                &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
            );
        }
        Opcode::Mul => {
            let wide_hi = ctx.vcode.new_vreg(RegClass::Gpr64);
            if ctx.features.bmi2 {
                ctx.vcode.push_inst(
                    MKind::Bmi2 {
                        op: Bmi2Op::Mulx,
                        size: GprSize::B64,
                    },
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
                    MKind::ImulWide {
                        signed: false,
                        size: GprSize::B64,
                    },
                    &[
                        use_fixed(alo, preg_gpr(Gpr::Rax)),
                        use_any(blo),
                        def_fixed(lo_tmp, preg_gpr(Gpr::Rax)),
                        def_fixed(hi_tmp, preg_gpr(Gpr::Rdx)),
                    ],
                );
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lo_tmp), def_any(dlo)]);
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(hi_tmp), def_any(wide_hi)]);
            }
            let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Imul,
                    size: GprSize::B64,
                },
                &[use_any(alo), use_any(bhi), def_tied(c1, 0)],
            );
            let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Imul,
                    size: GprSize::B64,
                },
                &[use_any(ahi), use_any(blo), def_tied(c2, 0)],
            );
            let sum1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Add,
                    size: GprSize::B64,
                },
                &[use_any(wide_hi), use_any(c1), def_tied(sum1, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: AluOp::Add,
                    size: GprSize::B64,
                },
                &[use_any(sum1), use_any(c2), def_tied(dhi, 0)],
            );
        }
        Opcode::And | Opcode::Or | Opcode::Xor => {
            let alu = match op {
                Opcode::And => AluOp::And,
                Opcode::Or => AluOp::Or,
                _ => AluOp::Xor,
            };
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: alu,
                    size: GprSize::B64,
                },
                &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR {
                    op: alu,
                    size: GprSize::B64,
                },
                &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
            );
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn lower_int_unop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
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
    let size = int_gpr_size(ty)?;
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let op = if inst.op == Opcode::Neg {
        UnaryOp::Neg
    } else {
        UnaryOp::Not
    };
    ctx.vcode
        .push_inst(MKind::UnaryR { op, size }, &[use_any(src), def_tied(dst, 0)]);
    Ok(())
}

fn lower_div_rem(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let ty = ctx.result_ty(inst);
    let signed = matches!(inst.op, Opcode::SDiv | Opcode::SRem);
    let want_rem = matches!(inst.op, Opcode::SRem | Opcode::URem);

    // Strength-reduce constant non-power-of-two `i32`/`i64` div/rem using exact
    // Granlund–Montgomery / Hacker's Delight magic multipliers (avoids slow `div`/`idiv`).
    if matches!(ty, TypeId::I32 | TypeId::I64)
        && let Some(raw_d) = ctx.const_int_val(rhs_v)
        && try_lower_magic_div_rem(ctx, ty, signed, want_rem, lhs_v, raw_d as u64, inst.result)?
    {
        return Ok(());
    }

    if ty == TypeId::I128 {
        let (n_lo, n_hi) = ctx.val_pair(lhs_v)?;
        let (d_lo, d_hi) = ctx.val_pair(rhs_v)?;
        let (out_lo, out_hi) = ctx.val_pair(inst.result)?;
        let clobbers = PRegSet::empty()
            .with(preg_gpr(Gpr::Rax))
            .with(preg_gpr(Gpr::Rdx))
            .with(preg_gpr(Gpr::Rcx))
            .with(preg_gpr(Gpr::R8))
            .with(preg_gpr(Gpr::R9))
            .with(preg_gpr(Gpr::R10));
        ctx.vcode.push_inst(
            MKind::DivRem128 { signed, want_rem },
            &[
                use_fixed(n_lo, preg_gpr(Gpr::Rax)),
                use_fixed(n_hi, preg_gpr(Gpr::Rdx)),
                use_fixed(d_lo, preg_gpr(Gpr::R8)),
                use_fixed(d_hi, preg_gpr(Gpr::R9)),
                def_fixed(out_lo, preg_gpr(Gpr::Rax)),
                def_fixed(out_hi, preg_gpr(Gpr::Rdx)),
                Operand::CallClobberSet(clobbers),
            ],
        );
        return Ok(());
    }

    let (lhs, rhs, div_size) = match ty {
        TypeId::I8 | TypeId::I16 => {
            let src_size = if ty == TypeId::I8 {
                GprSize::B8
            } else {
                GprSize::B16
            };
            let l_raw = ctx.val_reg(lhs_v)?;
            let r_raw = ctx.val_reg(rhs_v)?;
            let l32 = ctx.vcode.new_vreg(RegClass::Gpr64);
            let r32 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size,
                    dst_size: GprSize::B32,
                    signed,
                },
                &[use_any(l_raw), def_any(l32)],
            );
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size,
                    dst_size: GprSize::B32,
                    signed,
                },
                &[use_any(r_raw), def_any(r32)],
            );
            (l32, r32, GprSize::B32)
        }
        TypeId::I32 => (ctx.val_reg(lhs_v)?, ctx.val_reg(rhs_v)?, GprSize::B32),
        TypeId::I64 => (ctx.val_reg(lhs_v)?, ctx.val_reg(rhs_v)?, GprSize::B64),
        other => return Err(CodegenError::unsupported(&format!("div/rem on {other}"))),
    };

    let quot = ctx.vcode.new_vreg(RegClass::Gpr64);
    let rem = ctx.vcode.new_vreg(RegClass::Gpr64);
    // `EarlyClobber(rem, Fixed(rdx))` guarantees `rhs` is never allocated to `rdx`,
    // protecting `rhs` when `cqo`/`cdq`/`xor edx, edx` prepares `rdx:rax`.
    ctx.vcode.push_inst(
        MKind::DivRem {
            signed,
            size: div_size,
        },
        &[
            use_fixed(lhs, preg_gpr(Gpr::Rax)),
            use_any(rhs),
            def_fixed(quot, preg_gpr(Gpr::Rax)),
            Operand::EarlyClobber(rem, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
        ],
    );
    let dst = ctx.val_reg(inst.result)?;
    let chosen = if want_rem { rem } else { quot };
    ctx.vcode
        .push_inst(MKind::Copy, &[use_any(chosen), def_any(dst)]);
    Ok(())
}

fn lower_int_overflow(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let op_ty = ctx.val_ty(lhs_v);
    let signed = inst.flags.contains(InstFlags::SIGNED);

    if op_ty == TypeId::I128 {
        let (alo, ahi) = ctx.val_pair(lhs_v)?;
        let (blo, bhi) = ctx.val_pair(rhs_v)?;
        let (dlo, dhi, ovf) = ctx.val_triple(inst.result)?;
        let tok = ctx.vcode.new_flag_token();
        match inst.op {
            Opcode::AddOverflow => {
                ctx.vcode.push_inst(
                    MKind::AddCarry {
                        size: GprSize::B64,
                        carry_in: None,
                        carry_out: Some(tok),
                    },
                    &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
                );
                ctx.vcode.push_inst(
                    MKind::AddCarry {
                        size: GprSize::B64,
                        carry_in: Some(tok),
                        carry_out: None,
                    },
                    &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
                );
                ctx.vcode.push_inst(
                    MKind::SetCc {
                        cc: if signed { Cc::O } else { Cc::B },
                    },
                    &[def_any(ovf)],
                );
                return Ok(());
            }
            Opcode::SubOverflow => {
                ctx.vcode.push_inst(
                    MKind::SubBorrow {
                        size: GprSize::B64,
                        borrow_in: None,
                        borrow_out: Some(tok),
                    },
                    &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
                );
                ctx.vcode.push_inst(
                    MKind::SubBorrow {
                        size: GprSize::B64,
                        borrow_in: Some(tok),
                        borrow_out: None,
                    },
                    &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
                );
                ctx.vcode.push_inst(
                    MKind::SetCc {
                        cc: if signed { Cc::O } else { Cc::B },
                    },
                    &[def_any(ovf)],
                );
                return Ok(());
            }
            Opcode::MulOverflow => {
                lower_i128_mul_overflow(ctx, alo, ahi, blo, bhi, dlo, dhi, ovf, signed);
                return Ok(());
            }
            _ => unreachable!(),
        }
    }

    let size = int_gpr_size(op_ty)?;
    let lhs = ctx.val_reg(lhs_v)?;
    let rhs = ctx.val_reg(rhs_v)?;
    let (res_val, ovf_val) = ctx.val_pair(inst.result)?;

    match inst.op {
        Opcode::AddOverflow | Opcode::SubOverflow => {
            let alu = if inst.op == Opcode::AddOverflow {
                AluOp::Add
            } else {
                AluOp::Sub
            };
            ctx.vcode.push_inst(
                MKind::AluRR { op: alu, size },
                &[use_any(lhs), use_any(rhs), def_tied(res_val, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SetCc {
                    cc: if signed { Cc::O } else { Cc::B },
                },
                &[def_any(ovf_val)],
            );
        }
        Opcode::MulOverflow => match size {
            GprSize::B32 | GprSize::B64 => {
                let lo = ctx.vcode.new_vreg(RegClass::Gpr64);
                let hi = ctx.vcode.new_vreg(RegClass::Gpr64);
                ctx.vcode.push_inst(
                    MKind::ImulWide { signed, size },
                    &[
                        use_fixed(lhs, preg_gpr(Gpr::Rax)),
                        use_any(rhs),
                        def_fixed(lo, preg_gpr(Gpr::Rax)),
                        def_fixed(hi, preg_gpr(Gpr::Rdx)),
                    ],
                );
                ctx.vcode
                    .push_inst(MKind::SetCc { cc: Cc::O }, &[def_any(ovf_val)]);
                ctx.vcode
                    .push_inst(MKind::Copy, &[use_any(lo), def_any(res_val)]);
            }
            GprSize::B8 | GprSize::B16 => {
                let l32 = ctx.vcode.new_vreg(RegClass::Gpr64);
                let r32 = ctx.vcode.new_vreg(RegClass::Gpr64);
                ctx.vcode.push_inst(
                    MKind::MovExtend {
                        src_size: size,
                        dst_size: GprSize::B32,
                        signed,
                    },
                    &[use_any(lhs), def_any(l32)],
                );
                ctx.vcode.push_inst(
                    MKind::MovExtend {
                        src_size: size,
                        dst_size: GprSize::B32,
                        signed,
                    },
                    &[use_any(rhs), def_any(r32)],
                );
                ctx.vcode.push_inst(
                    MKind::AluRR {
                        op: AluOp::Imul,
                        size: GprSize::B32,
                    },
                    &[use_any(l32), use_any(r32), def_tied(res_val, 0)],
                );
                let re_ext = ctx.vcode.new_vreg(RegClass::Gpr64);
                ctx.vcode.push_inst(
                    MKind::MovExtend {
                        src_size: size,
                        dst_size: GprSize::B32,
                        signed,
                    },
                    &[use_any(res_val), def_any(re_ext)],
                );
                ctx.vcode.push_inst(
                    MKind::Cmp {
                        size: GprSize::B32,
                        imm: None,
                    },
                    &[use_any(res_val), use_any(re_ext)],
                );
                ctx.vcode
                    .push_inst(MKind::SetCc { cc: Cc::Ne }, &[def_any(ovf_val)]);
            }
        },
        _ => unreachable!(),
    }
    Ok(())
}

fn emit_mul64_wide_u(ctx: &mut LowerCtx<'_>, x: VReg, y: VReg) -> (VReg, VReg) {
    let lo = ctx.vcode.new_vreg(RegClass::Gpr64);
    let hi = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ImulWide {
            signed: false,
            size: GprSize::B64,
        },
        &[
            use_fixed(x, preg_gpr(Gpr::Rax)),
            use_any(y),
            def_fixed(lo, preg_gpr(Gpr::Rax)),
            def_fixed(hi, preg_gpr(Gpr::Rdx)),
        ],
    );
    (lo, hi)
}

#[allow(clippy::too_many_arguments)]
fn lower_i128_mul_overflow(
    ctx: &mut LowerCtx<'_>,
    alo: VReg,
    ahi: VReg,
    blo: VReg,
    bhi: VReg,
    dlo: VReg,
    dhi: VReg,
    ovf: VReg,
    signed: bool,
) {
    if !signed {
        // Unsigned 128x128 -> (lo128, overflow):
        //   (p0_lo, p0_hi) = mul_u64(alo, blo)
        //   (p1_lo, p1_hi) = mul_u64(alo, bhi)
        //   (p2_lo, p2_hi) = mul_u64(ahi, blo)
        //   (s1, c1) = add_carry(p0_hi, p1_lo)
        //   (dhi, c2) = add_carry(s1, p2_lo)
        //   ovf = (ahi != 0 && bhi != 0) | ((p1_hi | p2_hi) != 0) | c1 | c2
        let (p0_lo, p0_hi) = emit_mul64_wide_u(ctx, alo, blo);
        let (p1_lo, p1_hi) = emit_mul64_wide_u(ctx, alo, bhi);
        let (p2_lo, p2_hi) = emit_mul64_wide_u(ctx, ahi, blo);

        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(p0_lo), def_any(dlo)]);

        let s1 = ctx.vcode.new_vreg(RegClass::Gpr64);
        let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size: GprSize::B64,
            },
            &[use_any(p0_hi), use_any(p1_lo), def_tied(s1, 0)],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::B }, &[def_any(c1)]);

        let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size: GprSize::B64,
            },
            &[use_any(s1), use_any(p2_lo), def_tied(dhi, 0)],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::B }, &[def_any(c2)]);

        let a_nz = ctx.vcode.new_vreg(RegClass::Gpr64);
        let b_nz = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(ahi), use_any(ahi)],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::Ne }, &[def_any(a_nz)]);
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(bhi), use_any(bhi)],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::Ne }, &[def_any(b_nz)]);
        let both_hi = emit_alu_rr(ctx, AluOp::And, GprSize::B32, a_nz, b_nz);

        let hi_or = emit_alu_rr(ctx, AluOp::Or, GprSize::B64, p1_hi, p2_hi);
        let hi_nz = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(hi_or), use_any(hi_or)],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::Ne }, &[def_any(hi_nz)]);

        let o1 = emit_alu_rr(ctx, AluOp::Or, GprSize::B32, both_hi, hi_nz);
        let o2 = emit_alu_rr(ctx, AluOp::Or, GprSize::B32, c1, c2);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Or,
                size: GprSize::B32,
            },
            &[use_any(o1), use_any(o2), def_tied(ovf, 0)],
        );
        return;
    }

    // Signed 128x128 -> exact 256-bit two's-complement product `(dlo, dhi, r2, r3)`:
    //   Compute unsigned 128x128 -> 256 `(dlo, dhi, u2, u3)`, then subtract `b` from
    //   `(u2, u3)` if `a < 0` and subtract `a` from `(u2, u3)` if `b < 0`.
    //   Overflow iff `(r2, r3) != (sign, sign)` where `sign = dhi >>s 63`.
    let (p00_lo, p00_hi) = emit_mul64_wide_u(ctx, alo, blo);
    let (p01_lo, p01_hi) = emit_mul64_wide_u(ctx, alo, bhi);
    let (p10_lo, p10_hi) = emit_mul64_wide_u(ctx, ahi, blo);
    let (p11_lo, p11_hi) = emit_mul64_wide_u(ctx, ahi, bhi);

    ctx.vcode
        .push_inst(MKind::Copy, &[use_any(p00_lo), def_any(dlo)]);

    let zero = ctx.materialize_const(GprSize::B64, 0);

    // (c1a, c2a, c3a) = (p00_hi, p11_lo, p11_hi) + (p01_lo, p01_hi, 0)
    let t1 = ctx.vcode.new_flag_token();
    let t2 = ctx.vcode.new_flag_token();
    let c1a = ctx.vcode.new_vreg(RegClass::Gpr64);
    let c2a = ctx.vcode.new_vreg(RegClass::Gpr64);
    let c3a = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: None,
            carry_out: Some(t1),
        },
        &[use_any(p00_hi), use_any(p01_lo), def_tied(c1a, 0)],
    );
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: Some(t1),
            carry_out: Some(t2),
        },
        &[use_any(p11_lo), use_any(p01_hi), def_tied(c2a, 0)],
    );
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: Some(t2),
            carry_out: None,
        },
        &[use_any(p11_hi), use_any(zero), def_tied(c3a, 0)],
    );

    // (dhi, u2, u3) = (c1a, c2a, c3a) + (p10_lo, p10_hi, 0)
    let t3 = ctx.vcode.new_flag_token();
    let t4 = ctx.vcode.new_flag_token();
    let u2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let u3 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: None,
            carry_out: Some(t3),
        },
        &[use_any(c1a), use_any(p10_lo), def_tied(dhi, 0)],
    );
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: Some(t3),
            carry_out: Some(t4),
        },
        &[use_any(c2a), use_any(p10_hi), def_tied(u2, 0)],
    );
    ctx.vcode.push_inst(
        MKind::AddCarry {
            size: GprSize::B64,
            carry_in: Some(t4),
            carry_out: None,
        },
        &[use_any(c3a), use_any(zero), def_tied(u3, 0)],
    );

    // Signed upper-half adjustment: subtract (blo, bhi) if a < 0, subtract (alo, ahi) if b < 0.
    let a_mask = emit_alu_ri(ctx, AluOp::Sar, GprSize::B64, ahi, 63);
    let sub_b_lo = emit_alu_rr(ctx, AluOp::And, GprSize::B64, blo, a_mask);
    let sub_b_hi = emit_alu_rr(ctx, AluOp::And, GprSize::B64, bhi, a_mask);
    let t5 = ctx.vcode.new_flag_token();
    let v2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let v3 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::SubBorrow {
            size: GprSize::B64,
            borrow_in: None,
            borrow_out: Some(t5),
        },
        &[use_any(u2), use_any(sub_b_lo), def_tied(v2, 0)],
    );
    ctx.vcode.push_inst(
        MKind::SubBorrow {
            size: GprSize::B64,
            borrow_in: Some(t5),
            borrow_out: None,
        },
        &[use_any(u3), use_any(sub_b_hi), def_tied(v3, 0)],
    );

    let b_mask = emit_alu_ri(ctx, AluOp::Sar, GprSize::B64, bhi, 63);
    let sub_a_lo = emit_alu_rr(ctx, AluOp::And, GprSize::B64, alo, b_mask);
    let sub_a_hi = emit_alu_rr(ctx, AluOp::And, GprSize::B64, ahi, b_mask);
    let t6 = ctx.vcode.new_flag_token();
    let r2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let r3 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::SubBorrow {
            size: GprSize::B64,
            borrow_in: None,
            borrow_out: Some(t6),
        },
        &[use_any(v2), use_any(sub_a_lo), def_tied(r2, 0)],
    );
    ctx.vcode.push_inst(
        MKind::SubBorrow {
            size: GprSize::B64,
            borrow_in: Some(t6),
            borrow_out: None,
        },
        &[use_any(v3), use_any(sub_a_hi), def_tied(r3, 0)],
    );

    // Overflow iff `(r2, r3) != sign_extend(dhi[63])`.
    let sign = emit_alu_ri(ctx, AluOp::Sar, GprSize::B64, dhi, 63);
    let x2 = emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, r2, sign);
    let x3 = emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, r3, sign);
    let diff = emit_alu_rr(ctx, AluOp::Or, GprSize::B64, x2, x3);
    ctx.vcode.push_inst(
        MKind::Test {
            size: GprSize::B64,
            imm: None,
        },
        &[use_any(diff), use_any(diff)],
    );
    ctx.vcode
        .push_inst(MKind::SetCc { cc: Cc::Ne }, &[def_any(ovf)]);
}

/// Lowers `AddCarry` / `SubBorrow` with first-class `FlagToken` chaining (`07-wz-x86_64.md` §3.3).
fn lower_carry_borrow(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let carry_in_v = ValueId::new(ops[2]);
    let op_ty = ctx.val_ty(lhs_v);
    let is_add = inst.op == Opcode::AddCarry;

    // Resolve `carry_in` BEFORE touching `pending_carry`.
    let carry_in_tok = if ctx.const_int_val(carry_in_v) == Some(0) {
        // Constant 0 carry-in: plain `add`/`sub` starts a fresh carry chain.
        ctx.flush_carry_before_clobber();
        None
    } else if let Some(pc) = ctx.pending_carry
        && pc.flags_live
        && (pc.extracted_cf == Some(carry_in_v) || pc.pair_val == carry_in_v)
    {
        // Fast path: `EFLAGS.CF` ALREADY holds `carry_in`!
        // Only materialize via `setc` if another consumer ALSO needs `carry_in` as a GPR.
        let uses = ctx.total_uses.get(carry_in_v.index()).copied().unwrap_or(0);
        if uses > 1 && !pc.materialized {
            ctx.materialize_pending_carry();
        }
        Some(pc.token)
    } else {
        // Fallback: carry came from GPR or was interrupted by a flag-clobbering op.
        ctx.flush_carry_before_clobber();
        let c_reg = ctx.val_reg(carry_in_v)?;
        let restore_tok = ctx.vcode.new_flag_token();
        ctx.vcode.push_inst(
            MKind::RestoreCarry { token: restore_tok },
            &[use_any(c_reg)],
        );
        Some(restore_tok)
    };

    let out_tok = ctx.vcode.new_flag_token();
    if op_ty == TypeId::I128 {
        let (alo, ahi) = ctx.val_pair(lhs_v)?;
        let (blo, bhi) = ctx.val_pair(rhs_v)?;
        let (dlo, dhi, v_cf) = match ctx.val_reps[inst.result.index()] {
            ValRep::Triple(a, b, c) => (a, b, c),
            _ => {
                return Err(CodegenError::new(
                    "wz-x86_64: i128 AddCarry/SubBorrow requires Triple rep".to_owned(),
                ));
            }
        };
        let mid_tok = ctx.vcode.new_flag_token();
        if is_add {
            ctx.vcode.push_inst(
                MKind::AddCarry {
                    size: GprSize::B64,
                    carry_in: carry_in_tok,
                    carry_out: Some(mid_tok),
                },
                &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AddCarry {
                    size: GprSize::B64,
                    carry_in: Some(mid_tok),
                    carry_out: Some(out_tok),
                },
                &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
            );
        } else {
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: carry_in_tok,
                    borrow_out: Some(mid_tok),
                },
                &[use_any(alo), use_any(blo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(mid_tok),
                    borrow_out: Some(out_tok),
                },
                &[use_any(ahi), use_any(bhi), def_tied(dhi, 0)],
            );
        }
        ctx.pending_carry = Some(PendingCarry {
            pair_val: inst.result,
            extracted_cf: None,
            cf_vreg: v_cf,
            extracted_vreg: None,
            token: out_tok,
            materialized: false,
            flags_live: true,
        });
        return Ok(());
    }

    let size = int_gpr_size(op_ty)?;
    let lhs = ctx.val_reg(lhs_v)?;
    let rhs = ctx.val_reg(rhs_v)?;
    let (v_sum, v_cf) = match ctx.val_reps[inst.result.index()] {
        ValRep::Pair(s, c) => (s, c),
        _ => {
            return Err(CodegenError::new(
                "wz-x86_64: AddCarry/SubBorrow requires Pair rep".to_owned(),
            ));
        }
    };
    let kind = if is_add {
        MKind::AddCarry {
            size,
            carry_in: carry_in_tok,
            carry_out: Some(out_tok),
        }
    } else {
        MKind::SubBorrow {
            size,
            borrow_in: carry_in_tok,
            borrow_out: Some(out_tok),
        }
    };
    ctx.vcode
        .push_inst(kind, &[use_any(lhs), use_any(rhs), def_tied(v_sum, 0)]);
    ctx.pending_carry = Some(PendingCarry {
        pair_val: inst.result,
        extracted_cf: None,
        cf_vreg: v_cf,
        extracted_vreg: None,
        token: out_tok,
        materialized: false,
        flags_live: true,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Shifts, Rotates & Bit Manipulation (BMI1 / BMI2 / LZCNT / POPCNT)
// ---------------------------------------------------------------------------

fn lower_shift_rotate(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        ctx.flush_carry_before_clobber();
        return lower_i128_shift(ctx, inst.op, lhs_v, rhs_v, inst.result);
    }

    let size = int_gpr_size(ty)?;
    let mask: u64 = match size {
        GprSize::B8 => 7,
        GprSize::B16 => 15,
        GprSize::B32 => 31,
        GprSize::B64 => 63,
    };

    // BMI2 flag-preserving variable shifts (`shlx`/`shrx`/`sarx`) do NOT clobber EFLAGS or need `rcx`!
    let bmi2_op = match inst.op {
        Opcode::Shl => Some(Bmi2Op::Shlx),
        Opcode::LShr => Some(Bmi2Op::Shrx),
        Opcode::AShr => Some(Bmi2Op::Sarx),
        _ => None,
    };
    if let Some(bop) = bmi2_op
        && ctx.features.bmi2
        && matches!(size, GprSize::B32 | GprSize::B64)
        && ctx.const_int_val(rhs_v).is_none()
    {
        let lhs = ctx.val_reg(lhs_v)?;
        let rhs = ctx.val_reg(rhs_v)?;
        let dst = ctx.val_reg(inst.result)?;
        ctx.vcode.push_inst(
            MKind::Bmi2 { op: bop, size },
            &[use_any(lhs), use_any(rhs), def_any(dst)],
        );
        return Ok(());
    }

    ctx.flush_carry_before_clobber();
    let alu = match inst.op {
        Opcode::Shl => AluOp::Shl,
        Opcode::LShr => AluOp::Shr,
        Opcode::AShr => AluOp::Sar,
        Opcode::Rotl => AluOp::Rol,
        Opcode::Rotr => AluOp::Ror,
        _ => unreachable!(),
    };
    let lhs = ctx.val_reg(lhs_v)?;
    let dst = ctx.val_reg(inst.result)?;
    if let Some(c) = ctx.const_int_val(rhs_v) {
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: alu,
                size,
                imm: ((c as u64) & mask) as i32,
            },
            &[use_any(lhs), def_tied(dst, 0)],
        );
    } else {
        let rhs = ctx.val_reg(rhs_v)?;
        ctx.vcode.push_inst(
            MKind::AluRR { op: alu, size },
            &[use_any(lhs), use_fixed(rhs, preg_gpr(Gpr::Rcx)), def_tied(dst, 0)],
        );
    }
    Ok(())
}

fn lower_i128_shift(
    ctx: &mut LowerCtx<'_>,
    op: Opcode,
    lhs_v: ValueId,
    rhs_v: ValueId,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    let (alo, ahi) = ctx.val_pair(lhs_v)?;
    let (dlo, dhi) = ctx.val_pair(res_v)?;

    if let Some(c_raw) = ctx.const_int_val(rhs_v) {
        let shift = (c_raw as u32) & 127;
        if shift == 0 {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(alo), def_any(dlo)]);
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(ahi), def_any(dhi)]);
            return Ok(());
        }
        match op {
            Opcode::Shl => {
                if shift >= 64 {
                    ctx.materialize_const_into(dlo, GprSize::B64, 0);
                    if shift == 64 {
                        ctx.vcode
                            .push_inst(MKind::Copy, &[use_any(alo), def_any(dhi)]);
                    } else {
                        ctx.vcode.push_inst(
                            MKind::AluRI {
                                op: AluOp::Shl,
                                size: GprSize::B64,
                                imm: (shift - 64) as i32,
                            },
                            &[use_any(alo), def_tied(dhi, 0)],
                        );
                    }
                } else {
                    ctx.vcode.push_inst(
                        MKind::AluRI {
                            op: AluOp::Shl,
                            size: GprSize::B64,
                            imm: shift as i32,
                        },
                        &[use_any(alo), def_tied(dlo, 0)],
                    );
                    let hi_sh = emit_alu_ri(ctx, AluOp::Shl, GprSize::B64, ahi, shift as i32);
                    let lo_carry =
                        emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, alo, (64 - shift) as i32);
                    ctx.vcode.push_inst(
                        MKind::AluRR {
                            op: AluOp::Or,
                            size: GprSize::B64,
                        },
                        &[use_any(hi_sh), use_any(lo_carry), def_tied(dhi, 0)],
                    );
                }
            }
            Opcode::LShr | Opcode::AShr => {
                let hi_op = if op == Opcode::AShr {
                    AluOp::Sar
                } else {
                    AluOp::Shr
                };
                if shift >= 64 {
                    if op == Opcode::AShr {
                        ctx.vcode.push_inst(
                            MKind::AluRI {
                                op: AluOp::Sar,
                                size: GprSize::B64,
                                imm: 63,
                            },
                            &[use_any(ahi), def_tied(dhi, 0)],
                        );
                    } else {
                        ctx.materialize_const_into(dhi, GprSize::B64, 0);
                    }
                    if shift == 64 {
                        ctx.vcode
                            .push_inst(MKind::Copy, &[use_any(ahi), def_any(dlo)]);
                    } else {
                        ctx.vcode.push_inst(
                            MKind::AluRI {
                                op: hi_op,
                                size: GprSize::B64,
                                imm: (shift - 64) as i32,
                            },
                            &[use_any(ahi), def_tied(dlo, 0)],
                        );
                    }
                } else {
                    ctx.vcode.push_inst(
                        MKind::AluRI {
                            op: hi_op,
                            size: GprSize::B64,
                            imm: shift as i32,
                        },
                        &[use_any(ahi), def_tied(dhi, 0)],
                    );
                    let lo_sh = emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, alo, shift as i32);
                    let hi_carry =
                        emit_alu_ri(ctx, AluOp::Shl, GprSize::B64, ahi, (64 - shift) as i32);
                    ctx.vcode.push_inst(
                        MKind::AluRR {
                            op: AluOp::Or,
                            size: GprSize::B64,
                        },
                        &[use_any(lo_sh), use_any(hi_carry), def_tied(dlo, 0)],
                    );
                }
            }
            Opcode::Rotl | Opcode::Rotr => {
                let rotl_amt = if op == Opcode::Rotl {
                    shift
                } else {
                    (128 - shift) & 127
                };
                if rotl_amt == 64 {
                    ctx.vcode
                        .push_inst(MKind::Copy, &[use_any(ahi), def_any(dlo)]);
                    ctx.vcode
                        .push_inst(MKind::Copy, &[use_any(alo), def_any(dhi)]);
                } else {
                    let (base_lo, base_hi, k) = if rotl_amt < 64 {
                        (alo, ahi, rotl_amt)
                    } else {
                        (ahi, alo, rotl_amt - 64)
                    };
                    let hi_l = emit_alu_ri(ctx, AluOp::Shl, GprSize::B64, base_hi, k as i32);
                    let lo_r = emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, base_lo, (64 - k) as i32);
                    ctx.vcode.push_inst(
                        MKind::AluRR {
                            op: AluOp::Or,
                            size: GprSize::B64,
                        },
                        &[use_any(hi_l), use_any(lo_r), def_tied(dhi, 0)],
                    );
                    let lo_l = emit_alu_ri(ctx, AluOp::Shl, GprSize::B64, base_lo, k as i32);
                    let hi_r = emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, base_hi, (64 - k) as i32);
                    ctx.vcode.push_inst(
                        MKind::AluRR {
                            op: AluOp::Or,
                            size: GprSize::B64,
                        },
                        &[use_any(lo_l), use_any(hi_r), def_tied(dlo, 0)],
                    );
                }
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    // Variable 128-bit shift/rotate: exact branchless `shld`/`shrd` + `shl`/`shr`/`sar`
    // + `test cnt, 64` + `cmovne` covering all `count & 127` in `0..=127`.
    let cnt = if ctx.val_ty(rhs_v) == TypeId::I128 {
        ctx.val_pair(rhs_v)?.0
    } else {
        ctx.val_reg(rhs_v)?
    };
    let emit_double_shift =
        |ctx: &mut LowerCtx<'_>, left: bool, target: VReg, fill: VReg, cnt: VReg| -> VReg {
            let out = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::DoubleShiftCl {
                    left,
                    size: GprSize::B64,
                },
                &[
                    use_any(target),
                    use_any(fill),
                    use_fixed(cnt, preg_gpr(Gpr::Rcx)),
                    def_tied(out, 0),
                ],
            );
            out
        };
    let emit_shift_cl = |ctx: &mut LowerCtx<'_>, alu: AluOp, val: VReg, cnt: VReg| -> VReg {
        let out = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: alu,
                size: GprSize::B64,
            },
            &[
                use_any(val),
                use_fixed(cnt, preg_gpr(Gpr::Rcx)),
                def_tied(out, 0),
            ],
        );
        out
    };

    match op {
        Opcode::Shl => {
            let hi_lt = emit_double_shift(ctx, true, ahi, alo, cnt);
            let lo_lt = emit_shift_cl(ctx, AluOp::Shl, alo, cnt);
            let zero = ctx.materialize_const(GprSize::B64, 0);
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B8,
                    imm: Some(64),
                },
                &[use_any(cnt)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(hi_lt), use_any(lo_lt), def_tied(dhi, 0)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(lo_lt), use_any(zero), def_tied(dlo, 0)],
            );
        }
        Opcode::LShr => {
            let lo_lt = emit_double_shift(ctx, false, alo, ahi, cnt);
            let hi_lt = emit_shift_cl(ctx, AluOp::Shr, ahi, cnt);
            let zero = ctx.materialize_const(GprSize::B64, 0);
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B8,
                    imm: Some(64),
                },
                &[use_any(cnt)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(lo_lt), use_any(hi_lt), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(hi_lt), use_any(zero), def_tied(dhi, 0)],
            );
        }
        Opcode::AShr => {
            let lo_lt = emit_double_shift(ctx, false, alo, ahi, cnt);
            let hi_lt = emit_shift_cl(ctx, AluOp::Sar, ahi, cnt);
            let sign = emit_alu_ri(ctx, AluOp::Sar, GprSize::B64, ahi, 63);
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B8,
                    imm: Some(64),
                },
                &[use_any(cnt)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(lo_lt), use_any(hi_lt), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(hi_lt), use_any(sign), def_tied(dhi, 0)],
            );
        }
        Opcode::Rotl => {
            let hi_lt = emit_double_shift(ctx, true, ahi, alo, cnt);
            let lo_lt = emit_double_shift(ctx, true, alo, ahi, cnt);
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B8,
                    imm: Some(64),
                },
                &[use_any(cnt)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(hi_lt), use_any(lo_lt), def_tied(dhi, 0)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(lo_lt), use_any(hi_lt), def_tied(dlo, 0)],
            );
        }
        Opcode::Rotr => {
            let lo_lt = emit_double_shift(ctx, false, alo, ahi, cnt);
            let hi_lt = emit_double_shift(ctx, false, ahi, alo, cnt);
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B8,
                    imm: Some(64),
                },
                &[use_any(cnt)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(lo_lt), use_any(hi_lt), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ne,
                    size: GprSize::B64,
                },
                &[use_any(hi_lt), use_any(lo_lt), def_tied(dhi, 0)],
            );
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn emit_clz_gpr(ctx: &mut LowerCtx<'_>, src: VReg, op_size: GprSize, bits: i32, dst: VReg) {
    if ctx.features.lzcnt {
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Lzcnt,
                size: op_size,
            },
            &[use_any(src), def_any(dst)],
        );
    } else {
        // Baseline fallback: `bsr tmp, src; cmovz tmp, (2*bits - 1); xor tmp, (bits - 1)`.
        let zero_sentinel = ctx.materialize_const(op_size, (2 * bits - 1) as u64);
        let bsr_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        let sel_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Bsr,
                size: op_size,
            },
            &[use_any(src), def_any(bsr_v)],
        );
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc: Cc::E,
                size: op_size,
            },
            &[use_any(bsr_v), use_any(zero_sentinel), def_tied(sel_v, 0)],
        );
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Xor,
                size: op_size,
                imm: bits - 1,
            },
            &[use_any(sel_v), def_tied(dst, 0)],
        );
    }
}

fn emit_ctz_gpr(ctx: &mut LowerCtx<'_>, src: VReg, op_size: GprSize, bits: u64, dst: VReg) {
    if ctx.features.bmi1 {
        ctx.vcode.push_inst(
            MKind::Bmi1 {
                op: Bmi1Op::Tzcnt,
                size: op_size,
            },
            &[use_any(src), def_any(dst)],
        );
    } else {
        let zero_val = ctx.materialize_const(op_size, bits);
        let bsf_v = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Bsf,
                size: op_size,
            },
            &[use_any(src), def_any(bsf_v)],
        );
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc: Cc::E,
                size: op_size,
            },
            &[use_any(bsf_v), use_any(zero_val), def_tied(dst, 0)],
        );
    }
}

fn emit_popcnt_gpr(ctx: &mut LowerCtx<'_>, src: VReg, op_size: GprSize, dst: VReg) {
    if ctx.features.popcnt {
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Popcnt,
                size: op_size,
            },
            &[use_any(src), def_any(dst)],
        );
        return;
    }

    // Baseline SWAR popcnt fallback (branchless, exact for 32- and 64-bit).
    let (m1, m2, m4, h01, shift) = if op_size == GprSize::B64 {
        (
            0x5555_5555_5555_5555u64,
            0x3333_3333_3333_3333u64,
            0x0F0F_0F0F_0F0F_0F0Fu64,
            0x0101_0101_0101_0101u64,
            56i32,
        )
    } else {
        (
            0x5555_5555u64,
            0x3333_3333u64,
            0x0F0F_0F0Fu64,
            0x0101_0101u64,
            24i32,
        )
    };
    let c_m1 = ctx.materialize_const(op_size, m1);
    let c_m2 = ctx.materialize_const(op_size, m2);
    let c_m4 = ctx.materialize_const(op_size, m4);
    let c_h01 = ctx.materialize_const(op_size, h01);

    let shr1 = emit_alu_ri(ctx, AluOp::Shr, op_size, src, 1);
    let t1 = emit_alu_rr(ctx, AluOp::And, op_size, shr1, c_m1);
    let x1 = emit_alu_rr(ctx, AluOp::Sub, op_size, src, t1);

    let x1_lo = emit_alu_rr(ctx, AluOp::And, op_size, x1, c_m2);
    let x1_shr2 = emit_alu_ri(ctx, AluOp::Shr, op_size, x1, 2);
    let x1_hi = emit_alu_rr(ctx, AluOp::And, op_size, x1_shr2, c_m2);
    let x2 = emit_alu_rr(ctx, AluOp::Add, op_size, x1_lo, x1_hi);

    let x2_shr4 = emit_alu_ri(ctx, AluOp::Shr, op_size, x2, 4);
    let x3 = emit_alu_rr(ctx, AluOp::Add, op_size, x2, x2_shr4);
    let x4 = emit_alu_rr(ctx, AluOp::And, op_size, x3, c_m4);
    let prod = emit_alu_rr(ctx, AluOp::Imul, op_size, x4, c_h01);
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::Shr,
            size: op_size,
            imm: shift,
        },
        &[use_any(prod), def_tied(dst, 0)],
    );
}

fn lower_clz(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let clz_hi = ctx.vcode.new_vreg(RegClass::Gpr64);
        let clz_lo = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_clz_gpr(ctx, hi, GprSize::B64, 64, clz_hi);
        emit_clz_gpr(ctx, lo, GprSize::B64, 64, clz_lo);
        let clz_lo_64 = emit_alu_ri(ctx, AluOp::Add, GprSize::B64, clz_lo, 64);
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(hi), use_any(hi)],
        );
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc: Cc::E,
                size: GprSize::B64,
            },
            &[use_any(clz_hi), use_any(clz_lo_64), def_tied(dlo, 0)],
        );
        ctx.materialize_const_into(dhi, GprSize::B64, 0);
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    let (src, op_size, bits, sub_bias) = match ty {
        TypeId::I8 => {
            let s = ctx.val_reg(src_v)?;
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B8,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(s), def_any(ext)],
            );
            (ext, GprSize::B32, 32i32, 24i32)
        }
        TypeId::I16 => {
            let s = ctx.val_reg(src_v)?;
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B16,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(s), def_any(ext)],
            );
            (ext, GprSize::B32, 32i32, 16i32)
        }
        TypeId::I32 => (ctx.val_reg(src_v)?, GprSize::B32, 32i32, 0i32),
        TypeId::I64 => (ctx.val_reg(src_v)?, GprSize::B64, 64i32, 0i32),
        other => return Err(CodegenError::unsupported(&format!("clz on {other}"))),
    };

    let raw_dst = if sub_bias == 0 {
        dst
    } else {
        ctx.vcode.new_vreg(RegClass::Gpr64)
    };
    emit_clz_gpr(ctx, src, op_size, bits, raw_dst);
    if sub_bias != 0 {
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Sub,
                size: GprSize::B32,
                imm: sub_bias,
            },
            &[use_any(raw_dst), def_tied(dst, 0)],
        );
    }
    Ok(())
}

fn lower_ctz(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let ctz_lo = ctx.vcode.new_vreg(RegClass::Gpr64);
        let ctz_hi = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_ctz_gpr(ctx, lo, GprSize::B64, 64, ctz_lo);
        emit_ctz_gpr(ctx, hi, GprSize::B64, 64, ctz_hi);
        let ctz_hi_64 = emit_alu_ri(ctx, AluOp::Add, GprSize::B64, ctz_hi, 64);
        ctx.vcode.push_inst(
            MKind::Test {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(lo), use_any(lo)],
        );
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc: Cc::E,
                size: GprSize::B64,
            },
            &[use_any(ctz_lo), use_any(ctz_hi_64), def_tied(dlo, 0)],
        );
        ctx.materialize_const_into(dhi, GprSize::B64, 0);
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    let (src, op_size, bits) = match ty {
        TypeId::I8 => {
            let s = ctx.val_reg(src_v)?;
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            let marked = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B8,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(s), def_any(ext)],
            );
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Or,
                    size: GprSize::B32,
                    imm: 0x100,
                },
                &[use_any(ext), def_tied(marked, 0)],
            );
            (marked, GprSize::B32, 8u64)
        }
        TypeId::I16 => {
            let s = ctx.val_reg(src_v)?;
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            let marked = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B16,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(s), def_any(ext)],
            );
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Or,
                    size: GprSize::B32,
                    imm: 0x1_0000,
                },
                &[use_any(ext), def_tied(marked, 0)],
            );
            (marked, GprSize::B32, 16u64)
        }
        TypeId::I32 => (ctx.val_reg(src_v)?, GprSize::B32, 32u64),
        TypeId::I64 => (ctx.val_reg(src_v)?, GprSize::B64, 64u64),
        other => return Err(CodegenError::unsupported(&format!("ctz on {other}"))),
    };

    emit_ctz_gpr(ctx, src, op_size, bits, dst);
    Ok(())
}

fn lower_popcnt(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let p_lo = ctx.vcode.new_vreg(RegClass::Gpr64);
        let p_hi = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_popcnt_gpr(ctx, lo, GprSize::B64, p_lo);
        emit_popcnt_gpr(ctx, hi, GprSize::B64, p_hi);
        ctx.vcode.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size: GprSize::B64,
            },
            &[use_any(p_lo), use_any(p_hi), def_tied(dlo, 0)],
        );
        ctx.materialize_const_into(dhi, GprSize::B64, 0);
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    let (src, op_size) = match ty {
        TypeId::I8 | TypeId::I16 => {
            let s = ctx.val_reg(src_v)?;
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: if ty == TypeId::I8 {
                        GprSize::B8
                    } else {
                        GprSize::B16
                    },
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(s), def_any(ext)],
            );
            (ext, GprSize::B32)
        }
        TypeId::I32 => (ctx.val_reg(src_v)?, GprSize::B32),
        TypeId::I64 => (ctx.val_reg(src_v)?, GprSize::B64),
        other => return Err(CodegenError::unsupported(&format!("popcnt on {other}"))),
    };

    emit_popcnt_gpr(ctx, src, op_size, dst);
    Ok(())
}

fn lower_bswap(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    match ty {
        TypeId::I16 => {
            ctx.flush_carry_before_clobber();
            let src = ctx.val_reg(src_v)?;
            let dst = ctx.val_reg(inst.result)?;
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Rol,
                    size: GprSize::B16,
                    imm: 8,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        TypeId::I32 | TypeId::I64 => {
            let size = if ty == TypeId::I32 {
                GprSize::B32
            } else {
                GprSize::B64
            };
            let src = ctx.val_reg(src_v)?;
            let dst = ctx.val_reg(inst.result)?;
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Bswap,
                    size,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        TypeId::I128 => {
            let (lo, hi) = ctx.val_pair(src_v)?;
            let (dlo, dhi) = ctx.val_pair(inst.result)?;
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Bswap,
                    size: GprSize::B64,
                },
                &[use_any(hi), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Bswap,
                    size: GprSize::B64,
                },
                &[use_any(lo), def_tied(dhi, 0)],
            );
        }
        other => return Err(CodegenError::unsupported(&format!("bswap on {other}"))),
    }
    Ok(())
}

fn lower_bitrev(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        emit_bitrev_bits(ctx, hi, dlo, GprSize::B64);
        emit_bitrev_bits(ctx, lo, dhi, GprSize::B64);
        return Ok(());
    }
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    match ty {
        TypeId::I8 => {
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B8,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(src), def_any(ext)],
            );
            let rev32 = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_bitrev_bits(ctx, ext, rev32, GprSize::B32);
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Shr,
                    size: GprSize::B32,
                    imm: 24,
                },
                &[use_any(rev32), def_tied(dst, 0)],
            );
        }
        TypeId::I16 => {
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B16,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(src), def_any(ext)],
            );
            let rev32 = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_bitrev_bits(ctx, ext, rev32, GprSize::B32);
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::Shr,
                    size: GprSize::B32,
                    imm: 16,
                },
                &[use_any(rev32), def_tied(dst, 0)],
            );
        }
        TypeId::I32 => emit_bitrev_bits(ctx, src, dst, GprSize::B32),
        TypeId::I64 => emit_bitrev_bits(ctx, src, dst, GprSize::B64),
        other => return Err(CodegenError::unsupported(&format!("bitrev on {other}"))),
    }
    Ok(())
}

fn emit_bitrev_bits(ctx: &mut LowerCtx<'_>, src: VReg, dst: VReg, size: GprSize) {
    let (m1, m2, m4) = if size == GprSize::B64 {
        (
            0x5555_5555_5555_5555u64,
            0x3333_3333_3333_3333u64,
            0x0F0F_0F0F_0F0F_0F0Fu64,
        )
    } else {
        (0x5555_5555u64, 0x3333_3333u64, 0x0F0F_0F0Fu64)
    };
    let mut x = src;
    for (mask, shift) in [(m1, 1i32), (m2, 2), (m4, 4)] {
        let cm = ctx.materialize_const(size, mask);
        let lo = emit_alu_rr(ctx, AluOp::And, size, x, cm);
        let lo_sh = emit_alu_ri(ctx, AluOp::Shl, size, lo, shift);
        let hi_sh = emit_alu_ri(ctx, AluOp::Shr, size, x, shift);
        let hi = emit_alu_rr(ctx, AluOp::And, size, hi_sh, cm);
        x = emit_alu_rr(ctx, AluOp::Or, size, lo_sh, hi);
    }
    ctx.vcode.push_inst(
        MKind::UnaryR {
            op: UnaryOp::Bswap,
            size,
        },
        &[use_any(x), def_tied(dst, 0)],
    );
}

fn emit_alu_rr(ctx: &mut LowerCtx<'_>, op: AluOp, size: GprSize, a: VReg, b: VReg) -> VReg {
    let dst = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::AluRR { op, size },
        &[use_any(a), use_any(b), def_tied(dst, 0)],
    );
    dst
}

fn emit_alu_ri(ctx: &mut LowerCtx<'_>, op: AluOp, size: GprSize, a: VReg, imm: i32) -> VReg {
    let dst = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::AluRI { op, size, imm }, &[use_any(a), def_tied(dst, 0)]);
    dst
}

// ---------------------------------------------------------------------------
// Comparisons, Select & Integer Conversions
// ---------------------------------------------------------------------------

pub(super) fn emit_scalar_icmp_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Cc, CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(lhs_v);
    let pred = ICmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ICmpPred".to_owned()))?;
    let size = int_gpr_size(ty)?;
    if ctx.folded_cmp_loads.contains(&lhs_v)
        && let Some(imm) = ctx.const_imm32(rhs_v, ty)
        && let Some(load_def) = ctx.same_block_def(lhs_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, addr_ops) = ctx.lower_addr(ptr)?;
        ctx.vcode
            .push_inst(MKind::CmpMemImm { size, addr, imm }, &addr_ops);
        return Ok(icmp_to_cc(pred));
    }
    let lhs = ctx.val_reg(lhs_v)?;
    if let Some(imm) = ctx.const_imm32(rhs_v, ty) {
        // Reuse flags from an immediately preceding `sub lhs, imm` in the same block.
        let blk_start = ctx.vcode.blocks[ctx.cur_mblock as usize].start as usize;
        let reuse_sub = ctx.vcode.insts.len() > blk_start && {
            let last_idx = ctx.vcode.insts.len() - 1;
            ctx.vcode.insts[last_idx].kind
                == MKind::AluRI {
                    op: AluOp::Sub,
                    size,
                    imm,
                }
                && ctx
                    .vcode
                    .inst_ops(wz_regalloc::Inst(last_idx as u32))
                    .first()
                    .is_some_and(|op| op.vreg() == Some(lhs))
        };
        if !reuse_sub {
            ctx.vcode
                .push_inst(MKind::Cmp { size, imm: Some(imm) }, &[use_any(lhs)]);
        }
    } else {
        let rhs = ctx.val_reg(rhs_v)?;
        // Reuse flags from an immediately preceding `sub lhs, rhs` in the same block
        // (e.g. `if idx >= cap { idx - cap } else { idx }`), since `sub` sets identical
        // `EFLAGS` to `cmp` on x86-64.
        let blk_start = ctx.vcode.blocks[ctx.cur_mblock as usize].start as usize;
        let reuse_sub = ctx.vcode.insts.len() > blk_start && {
            let last_idx = ctx.vcode.insts.len() - 1;
            let is_sub = ctx.vcode.insts[last_idx].kind
                == MKind::AluRR {
                    op: AluOp::Sub,
                    size,
                };
            if is_sub {
                let lops = ctx.vcode.inst_ops(wz_regalloc::Inst(last_idx as u32));
                lops.len() >= 2 && lops[0].vreg() == Some(lhs) && lops[1].vreg() == Some(rhs)
            } else {
                false
            }
        };
        if !reuse_sub {
            ctx.vcode
                .push_inst(MKind::Cmp { size, imm: None }, &[use_any(lhs), use_any(rhs)]);
        }
    }
    Ok(icmp_to_cc(pred))
}

fn lower_icmp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(lhs_v);
    let pred = ICmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid ICmpPred".to_owned()))?;
    let dst = ctx.val_reg(inst.result)?;

    if ty == TypeId::I128 {
        ctx.flush_carry_before_clobber();
        let (alo, ahi) = ctx.val_pair(lhs_v)?;
        let (blo, bhi) = ctx.val_pair(rhs_v)?;
        match pred {
            ICmpPred::Eq | ICmpPred::Ne => {
                let x0 = emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, alo, blo);
                let x1 = emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, ahi, bhi);
                let combined = emit_alu_rr(ctx, AluOp::Or, GprSize::B64, x0, x1);
                ctx.vcode.push_inst(
                    MKind::Test {
                        size: GprSize::B64,
                        imm: None,
                    },
                    &[use_any(combined), use_any(combined)],
                );
                let cc = if pred == ICmpPred::Eq { Cc::E } else { Cc::Ne };
                ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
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
            }
        }
        return Ok(());
    }

    let cc = emit_scalar_icmp_flags(ctx, inst)?;
    ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
    Ok(())
}

fn emit_select_cond_flags(ctx: &mut LowerCtx<'_>, cond_v: ValueId) -> Result<Cc, CodegenError> {
    if ctx.fused_select_conds.contains(&cond_v) {
        let cond_def = ctx
            .same_block_def(cond_v)
            .expect("fused select condition must be defined in the same block");
        return match cond_def.op {
            Opcode::ICmp => emit_scalar_icmp_flags(ctx, cond_def),
            Opcode::FCmp => try_emit_scalar_fcmp_single_cc_flags(ctx, cond_def)?.ok_or_else(|| {
                CodegenError::new("wz-x86_64: fused select FCmp is not single-cc".to_owned())
            }),
            _ => unreachable!("only ICmp/FCmp can be fused into Select"),
        };
    }
    let cond = ctx.val_reg(cond_v)?;
    ctx.vcode.push_inst(
        MKind::Test {
            size: GprSize::B8,
            imm: Some(1),
        },
        &[use_any(cond)],
    );
    Ok(Cc::Ne)
}

fn emit_select_single(
    ctx: &mut LowerCtx<'_>,
    cond_v: ValueId,
    tv: VReg,
    fv: VReg,
    dst: VReg,
    ty: TypeId,
) -> Result<(), CodegenError> {
    if ty == TypeId::F32 || ty == TypeId::F64 {
        let is_f64 = ty == TypeId::F64;
        let tg = ctx.vcode.new_vreg(RegClass::Gpr64);
        let fg = ctx.vcode.new_vreg(RegClass::Gpr64);
        let sel = ctx.vcode.new_vreg(RegClass::Gpr64);
        let to_gpr = if is_f64 {
            ScalarCvtKind::XmmToGpr64
        } else {
            ScalarCvtKind::XmmToGpr32
        };
        let to_xmm = if is_f64 {
            ScalarCvtKind::GprToXmm64
        } else {
            ScalarCvtKind::GprToXmm32
        };
        ctx.vcode
            .push_inst(MKind::ScalarCvt { kind: to_gpr }, &[use_any(tv), def_any(tg)]);
        ctx.vcode
            .push_inst(MKind::ScalarCvt { kind: to_gpr }, &[use_any(fv), def_any(fg)]);
        let cc = emit_select_cond_flags(ctx, cond_v)?;
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc,
                size: if is_f64 { GprSize::B64 } else { GprSize::B32 },
            },
            &[use_any(fg), use_any(tg), def_tied(sel, 0)],
        );
        ctx.vcode.push_inst(
            MKind::ScalarCvt { kind: to_xmm },
            &[use_any(sel), def_any(dst)],
        );
        return Ok(());
    }

    if let Some((w, _, _)) = ty.vec_info() {
        let vw = super::simd::ir_vec_width(w, ctx.features)?;
        let cond = ctx.val_reg(cond_v)?;
        let bit = emit_alu_ri(ctx, AluOp::And, GprSize::B64, cond, 1);
        let mask_gpr = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::UnaryR {
                op: UnaryOp::Neg,
                size: GprSize::B64,
            },
            &[use_any(bit), def_tied(mask_gpr, 0)],
        );
        let mask_vec = ctx.vcode.new_vreg(ctx.vcode.classes[dst.index()]);
        ctx.vcode.push_inst(
            MKind::VecSplat {
                width: vw,
                lane: LaneType::I64,
            },
            &[use_any(mask_gpr), def_any(mask_vec)],
        );
        ctx.vcode.push_inst(
            MKind::VecSelect {
                width: vw,
                lane: LaneType::I64,
                msb_select: false,
            },
            &[use_any(mask_vec), use_any(tv), use_any(fv), def_any(dst)],
        );
        return Ok(());
    }

    let cc = emit_select_cond_flags(ctx, cond_v)?;
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc,
            size: GprSize::B64,
        },
        &[use_any(fv), use_any(tv), def_tied(dst, 0)],
    );
    Ok(())
}

fn lower_select(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let cond_v = ValueId::new(ops[0]);
    let t_val = ValueId::new(ops[1]);
    let f_val = ValueId::new(ops[2]);
    let ty = ctx.result_ty(inst);

    if ty == TypeId::I128 {
        let (tlo, thi) = ctx.val_pair(t_val)?;
        let (flo, fhi) = ctx.val_pair(f_val)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let cc = emit_select_cond_flags(ctx, cond_v)?;
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc,
                size: GprSize::B64,
            },
            &[use_any(flo), use_any(tlo), def_tied(dlo, 0)],
        );
        ctx.vcode.push_inst(
            MKind::CmovCc {
                cc,
                size: GprSize::B64,
            },
            &[use_any(fhi), use_any(thi), def_tied(dhi, 0)],
        );
        return Ok(());
    }

    if let Some((a, b)) = ty.pair_elements() {
        if a == TypeId::I128 {
            let (t0, t1, t2) = ctx.val_triple(t_val)?;
            let (f0, f1, f2) = ctx.val_triple(f_val)?;
            let (d0, d1, d2) = ctx.val_triple(inst.result)?;
            emit_select_single(ctx, cond_v, t0, f0, d0, TypeId::I64)?;
            emit_select_single(ctx, cond_v, t1, f1, d1, TypeId::I64)?;
            emit_select_single(ctx, cond_v, t2, f2, d2, b)?;
        } else {
            let (t0, t1) = ctx.val_pair(t_val)?;
            let (f0, f1) = ctx.val_pair(f_val)?;
            let (d0, d1) = ctx.val_pair(inst.result)?;
            emit_select_single(ctx, cond_v, t0, f0, d0, a)?;
            emit_select_single(ctx, cond_v, t1, f1, d1, b)?;
        }
        return Ok(());
    }

    let tv = ctx.val_reg(t_val)?;
    let fv = ctx.val_reg(f_val)?;
    let dst = ctx.val_reg(inst.result)?;
    emit_select_single(ctx, cond_v, tv, fv, dst, ty)
}

fn lower_trunc(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let dst = ctx.val_reg(inst.result)?;
    let src = if src_ty == TypeId::I128 {
        ctx.val_pair(src_v)?.0
    } else {
        ctx.val_reg(src_v)?
    };
    match dst_ty {
        TypeId::I1 => {
            ctx.flush_carry_before_clobber();
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        TypeId::I8 | TypeId::I16 => {
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: if dst_ty == TypeId::I8 {
                        GprSize::B8
                    } else {
                        GprSize::B16
                    },
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(src), def_any(dst)],
            );
        }
        TypeId::I32 => {
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B32,
                    dst_size: GprSize::B64,
                    signed: false,
                },
                &[use_any(src), def_any(dst)],
            );
        }
        TypeId::I64 => {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        }
        other => return Err(CodegenError::unsupported(&format!("trunc to {other}"))),
    }
    Ok(())
}

fn lower_zext(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let src = ctx.val_reg(src_v)?;
    if dst_ty == TypeId::I128 {
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        emit_zext_to_gpr64(ctx, src, src_ty, dlo)?;
        ctx.materialize_const_into(dhi, GprSize::B64, 0);
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    emit_zext_to_gpr64(ctx, src, src_ty, dst)
}

fn emit_zext_to_gpr64(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    src_ty: TypeId,
    dst: VReg,
) -> Result<(), CodegenError> {
    match src_ty {
        TypeId::I1 => {
            ctx.flush_carry_before_clobber();
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            let src_size = int_gpr_size(src_ty)?;
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size,
                    dst_size: GprSize::B64,
                    signed: false,
                },
                &[use_any(src), def_any(dst)],
            );
        }
        TypeId::I64 => {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        }
        other => return Err(CodegenError::unsupported(&format!("zext from {other}"))),
    }
    Ok(())
}

fn lower_sext(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    if dst_ty == TypeId::I64
        && ctx.folded_sext_loads.contains(&src_v)
        && let Some(load_def) = ctx.same_block_def(src_v)
        && load_def.op == Opcode::Load
    {
        let ptr = ValueId::new(ctx.func.inst_raw_operands(&load_def)[0]);
        let (addr, addr_ops) = ctx.lower_addr(ptr)?;
        let dst = ctx.val_reg(inst.result)?;
        let size = int_gpr_size(src_ty)?;
        let mut ops = addr_ops;
        ops.push(def_any(dst));
        ctx.vcode
            .push_inst(MKind::Load { size, signed: true, addr }, &ops);
        return Ok(());
    }
    let src = ctx.val_reg(src_v)?;
    if dst_ty == TypeId::I128 {
        ctx.flush_carry_before_clobber();
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        emit_sext_to_gpr64(ctx, src, src_ty, dlo)?;
        ctx.vcode.push_inst(
            MKind::AluRI {
                op: AluOp::Sar,
                size: GprSize::B64,
                imm: 63,
            },
            &[use_any(dlo), def_tied(dhi, 0)],
        );
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    emit_sext_to_gpr64(ctx, src, src_ty, dst)
}

fn emit_sext_to_gpr64(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    src_ty: TypeId,
    dst: VReg,
) -> Result<(), CodegenError> {
    match src_ty {
        TypeId::I1 => {
            ctx.flush_carry_before_clobber();
            let bit = emit_alu_ri(ctx, AluOp::And, GprSize::B64, src, 1);
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Neg,
                    size: GprSize::B64,
                },
                &[use_any(bit), def_tied(dst, 0)],
            );
        }
        TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            let src_size = int_gpr_size(src_ty)?;
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size,
                    dst_size: GprSize::B64,
                    signed: true,
                },
                &[use_any(src), def_any(dst)],
            );
        }
        TypeId::I64 => {
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        }
        other => return Err(CodegenError::unsupported(&format!("sext from {other}"))),
    }
    Ok(())
}

fn lower_ptr_int_cast(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    if src_ty == dst_ty || matches!((src_ty, dst_ty), (TypeId::PTR, TypeId::I64) | (TypeId::I64, TypeId::PTR)) {
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        return Ok(());
    }
    if inst.op == Opcode::IntToPtr {
        emit_zext_to_gpr64(ctx, src, src_ty, dst)
    } else {
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        Ok(())
    }
}

fn lower_bitcast(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);

    if src_ty == TypeId::I128 && dst_ty.is_vec() {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let dst = ctx.val_reg(inst.result)?;
        let z = ctx.vcode.new_vreg(RegClass::Vec128);
        let t = ctx.vcode.new_vreg(RegClass::Vec128);
        ctx.vcode.push_inst(
            MKind::VecConst {
                width: VecWidth::V128,
                bytes: Box::new([0u8; 64]),
            },
            &[def_any(z)],
        );
        let d0 = if ctx.features.supports_avx() {
            def_any(t)
        } else {
            def_tied(t, 0)
        };
        ctx.vcode.push_inst(
            MKind::VecInsertLane {
                width: VecWidth::V128,
                lane: LaneType::I64,
                index: 0,
            },
            &[use_any(z), use_any(lo), d0],
        );
        let d1 = if ctx.features.supports_avx() {
            def_any(dst)
        } else {
            def_tied(dst, 0)
        };
        ctx.vcode.push_inst(
            MKind::VecInsertLane {
                width: VecWidth::V128,
                lane: LaneType::I64,
                index: 1,
            },
            &[use_any(t), use_any(hi), d1],
        );
        return Ok(());
    }
    if src_ty.is_vec() && dst_ty == TypeId::I128 {
        let src = ctx.val_reg(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        ctx.vcode.push_inst(
            MKind::VecExtractLane {
                width: VecWidth::V128,
                lane: LaneType::I64,
                index: 0,
            },
            &[use_any(src), def_any(dlo)],
        );
        ctx.vcode.push_inst(
            MKind::VecExtractLane {
                width: VecWidth::V128,
                lane: LaneType::I64,
                index: 1,
            },
            &[use_any(src), def_any(dhi)],
        );
        return Ok(());
    }

    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let sc = ctx.vcode.classes[src.index()];
    let dc = ctx.vcode.classes[dst.index()];
    if sc == dc {
        ctx.vcode
            .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
        return Ok(());
    }
    let kind = match (src_ty, dst_ty) {
        (TypeId::I32, TypeId::F32) => ScalarCvtKind::GprToXmm32,
        (TypeId::I64 | TypeId::PTR, TypeId::F64) => ScalarCvtKind::GprToXmm64,
        (TypeId::F32, TypeId::I32) => ScalarCvtKind::XmmToGpr32,
        (TypeId::F64, TypeId::I64 | TypeId::PTR) => ScalarCvtKind::XmmToGpr64,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "bitcast {src_ty} -> {dst_ty}"
            )));
        }
    };
    ctx.vcode
        .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
    Ok(())
}

// ---------------------------------------------------------------------------
// IEEE-754 Scalar Floating-Point & Bias-Free FCmp (§3.5)
// ---------------------------------------------------------------------------

fn fp_is_double(ty: TypeId) -> Result<bool, CodegenError> {
    match ty {
        TypeId::F32 => Ok(false),
        TypeId::F64 => Ok(true),
        other => Err(CodegenError::unsupported(&format!("scalar float {other}"))),
    }
}

fn lower_scalar_fp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let double = fp_is_double(ty)?;
    let ops = ctx.func.inst_raw_operands(&inst);
    let dst = ctx.val_reg(inst.result)?;

    let fp_op = match inst.op {
        Opcode::FAdd => ScalarFpOp::Add,
        Opcode::FSub => ScalarFpOp::Sub,
        Opcode::FMul => ScalarFpOp::Mul,
        Opcode::FDiv => ScalarFpOp::Div,
        Opcode::FMin => {
            ctx.flush_carry_before_clobber();
            ScalarFpOp::Min
        }
        Opcode::FMax => {
            ctx.flush_carry_before_clobber();
            ScalarFpOp::Max
        }
        Opcode::FSqrt => ScalarFpOp::Sqrt,
        Opcode::FNeg => ScalarFpOp::Neg,
        Opcode::FAbs => ScalarFpOp::Abs,
        Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc => {
            if !ctx.features.sse41 {
                let a = ctx.val_reg(ValueId::new(ops[0]))?;
                let helper = match (inst.op, double) {
                    (Opcode::FCeil, false) => "ceilf",
                    (Opcode::FCeil, true) => "ceil",
                    (Opcode::FFloor, false) => "floorf",
                    (Opcode::FFloor, true) => "floor",
                    (Opcode::FTrunc, false) => "truncf",
                    (Opcode::FTrunc, true) => "trunc",
                    _ => unreachable!(),
                };
                return ctx.emit_helper_call(helper, vec![ty], vec![ty], &[(a, ty)], Some(dst));
            }
            match inst.op {
                Opcode::FCeil => ScalarFpOp::Ceil,
                Opcode::FFloor => ScalarFpOp::Floor,
                Opcode::FTrunc => ScalarFpOp::Trunc,
                _ => unreachable!(),
            }
        }
        Opcode::FRound => {
            // `wz-ir::Opcode::FRound` rounds ties away from zero (`f32::round`/`f64::round`),
            // whereas SSE4.1 `roundss`/`roundsd` imm=0x08 rounds ties to even. Delegate to
            // C99/UCRT `round`/`roundf` for exact IEEE-754 ties-away-from-zero semantics.
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let helper = if double { "round" } else { "roundf" };
            return ctx.emit_helper_call(helper, vec![ty], vec![ty], &[(a, ty)], Some(dst));
        }
        Opcode::Fma => {
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let c = ctx.val_reg(ValueId::new(ops[2]))?;
            if !ctx.features.fma || !ctx.features.supports_avx() {
                let helper = if double { "fma" } else { "fmaf" };
                return ctx.emit_helper_call(
                    helper,
                    vec![ty, ty, ty],
                    vec![ty],
                    &[(a, ty), (b, ty), (c, ty)],
                    Some(dst),
                );
            }
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Fma,
                    double,
                },
                &[use_any(a), use_any(b), use_any(c), def_tied(dst, 0)],
            );
            return Ok(());
        }
        _ => unreachable!(),
    };

    if ops.len() == 1 {
        let a = ctx.val_reg(ValueId::new(ops[0]))?;
        let d = if !ctx.features.supports_avx() && matches!(fp_op, ScalarFpOp::Neg | ScalarFpOp::Abs)
        {
            def_tied(dst, 0)
        } else {
            def_any(dst)
        };
        ctx.vcode
            .push_inst(MKind::ScalarFp { op: fp_op, double }, &[use_any(a), d]);
    } else {
        let a = ctx.val_reg(ValueId::new(ops[0]))?;
        let b = ctx.val_reg(ValueId::new(ops[1]))?;
        let d = if ctx.features.supports_avx() {
            def_any(dst)
        } else {
            def_tied(dst, 0)
        };
        ctx.vcode.push_inst(
            MKind::ScalarFp { op: fp_op, double },
            &[use_any(a), use_any(b), d],
        );
    }
    Ok(())
}

fn lower_frem(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ty = ctx.result_ty(inst);
    let double = fp_is_double(ty)?;
    let ops = ctx.func.inst_raw_operands(&inst);
    let a = ctx.val_reg(ValueId::new(ops[0]))?;
    let b = ctx.val_reg(ValueId::new(ops[1]))?;
    let dst = ctx.val_reg(inst.result)?;
    let helper = if double { "fmod" } else { "fmodf" };
    ctx.emit_helper_call(helper, vec![ty, ty], vec![ty], &[(a, ty), (b, ty)], Some(dst))
}

fn lower_fcopysign(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ty = ctx.result_ty(inst);
    let double = fp_is_double(ty)?;
    let ops = ctx.func.inst_raw_operands(&inst);
    let mag = ctx.val_reg(ValueId::new(ops[0]))?;
    let sign = ctx.val_reg(ValueId::new(ops[1]))?;
    let dst = ctx.val_reg(inst.result)?;

    let (sz, to_gpr, to_xmm, sign_mask, mag_mask) = if double {
        (
            GprSize::B64,
            ScalarCvtKind::XmmToGpr64,
            ScalarCvtKind::GprToXmm64,
            0x8000_0000_0000_0000u64,
            0x7FFF_FFFF_FFFF_FFFFu64,
        )
    } else {
        (
            GprSize::B32,
            ScalarCvtKind::XmmToGpr32,
            ScalarCvtKind::GprToXmm32,
            0x8000_0000u64,
            0x7FFF_FFFFu64,
        )
    };
    let mg = ctx.vcode.new_vreg(RegClass::Gpr64);
    let sg = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::ScalarCvt { kind: to_gpr }, &[use_any(mag), def_any(mg)]);
    ctx.vcode.push_inst(
        MKind::ScalarCvt { kind: to_gpr },
        &[use_any(sign), def_any(sg)],
    );
    let c_mag = ctx.materialize_const(sz, mag_mask);
    let c_sgn = ctx.materialize_const(sz, sign_mask);
    let m_clean = emit_alu_rr(ctx, AluOp::And, sz, mg, c_mag);
    let s_bit = emit_alu_rr(ctx, AluOp::And, sz, sg, c_sgn);
    let merged = emit_alu_rr(ctx, AluOp::Or, sz, m_clean, s_bit);
    ctx.vcode.push_inst(
        MKind::ScalarCvt { kind: to_xmm },
        &[use_any(merged), def_any(dst)],
    );
    Ok(())
}

/// Bias-free `ucomiss`/`ucomisd` lowering for all 8 relational predicates + `Ord`/`Uno`
/// (`07-wz-x86_64.md` §3.5): returns `Some(cc)` with ZERO `jp`/`setp` instructions!
pub(super) fn try_emit_scalar_fcmp_single_cc_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<Cc>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let double = fp_is_double(ctx.val_ty(lhs_v))?;
    let pred = FCmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid FCmpPred".to_owned()))?;
    let (swap, cc) = match pred {
        FCmpPred::Ogt => (false, Cc::A),
        FCmpPred::Oge => (false, Cc::Ae),
        FCmpPred::Olt => (true, Cc::A),
        FCmpPred::Ole => (true, Cc::Ae),
        FCmpPred::Ult => (false, Cc::B),
        FCmpPred::Ule => (false, Cc::Be),
        FCmpPred::Ugt => (true, Cc::B),
        FCmpPred::Uge => (true, Cc::Be),
        FCmpPred::Ord => (false, Cc::Np),
        FCmpPred::Uno => (false, Cc::P),
        FCmpPred::Oeq | FCmpPred::One | FCmpPred::Ueq | FCmpPred::Une => return Ok(None),
    };
    ctx.flush_carry_before_clobber();
    let a = ctx.val_reg(lhs_v)?;
    let b = ctx.val_reg(rhs_v)?;
    if swap {
        ctx.vcode
            .push_inst(MKind::Ucomi { double }, &[use_any(b), use_any(a)]);
    } else {
        ctx.vcode
            .push_inst(MKind::Ucomi { double }, &[use_any(a), use_any(b)]);
    }
    Ok(Some(cc))
}

fn lower_fcmp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let dst = ctx.val_reg(inst.result)?;
    if let Some(cc) = try_emit_scalar_fcmp_single_cc_flags(ctx, inst)? {
        ctx.vcode.push_inst(MKind::SetCc { cc }, &[def_any(dst)]);
        return Ok(());
    }
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let double = fp_is_double(ctx.val_ty(lhs_v))?;
    let pred = FCmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid FCmpPred".to_owned()))?;
    let a = ctx.val_reg(lhs_v)?;
    let b = ctx.val_reg(rhs_v)?;
    ctx.vcode
        .push_inst(MKind::Ucomi { double }, &[use_any(a), use_any(b)]);
    let (cc1, cc2, combine) = match pred {
        FCmpPred::Oeq => (Cc::E, Cc::Np, AluOp::And),
        FCmpPred::One => (Cc::Ne, Cc::Np, AluOp::And),
        FCmpPred::Ueq => (Cc::E, Cc::P, AluOp::Or),
        FCmpPred::Une => (Cc::Ne, Cc::P, AluOp::Or),
        _ => unreachable!(),
    };
    let t1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let t2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc1 }, &[def_any(t1)]);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc2 }, &[def_any(t2)]);
    ctx.vcode.push_inst(
        MKind::AluRR {
            op: combine,
            size: GprSize::B8,
        },
        &[use_any(t1), use_any(t2), def_tied(dst, 0)],
    );
    Ok(())
}

fn lower_fp_width_cast(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let kind = match (src_ty, dst_ty) {
        (TypeId::F64, TypeId::F32) => ScalarCvtKind::F64ToF32,
        (TypeId::F32, TypeId::F64) => ScalarCvtKind::F32ToF64,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "fp cast {src_ty} -> {dst_ty}"
            )));
        }
    };
    ctx.vcode
        .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
    Ok(())
}

fn lower_int_to_fp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let double = fp_is_double(dst_ty)?;
    let signed = inst.op == Opcode::SIToFP;
    let dst = ctx.val_reg(inst.result)?;

    if src_ty == TypeId::I128 {
        ctx.flush_carry_before_clobber();
        let (lo, hi) = ctx.val_pair(src_v)?;
        let out_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
        let clobbers = PRegSet::empty()
            .with(preg_gpr(Gpr::Rax))
            .with(preg_gpr(Gpr::Rdx))
            .with(preg_gpr(Gpr::Rcx))
            .with(preg_gpr(Gpr::R8))
            .with(preg_gpr(Gpr::R9))
            .with(preg_gpr(Gpr::R10));
        ctx.vcode.push_inst(
            MKind::Int128ToFp { double, signed },
            &[
                use_fixed(lo, preg_gpr(Gpr::Rax)),
                use_fixed(hi, preg_gpr(Gpr::Rdx)),
                def_fixed(out_bits, preg_gpr(Gpr::Rax)),
                Operand::CallClobberSet(clobbers),
            ],
        );
        ctx.vcode.push_inst(
            MKind::ScalarCvt {
                kind: if double {
                    ScalarCvtKind::GprToXmm64
                } else {
                    ScalarCvtKind::GprToXmm32
                },
            },
            &[use_any(out_bits), def_any(dst)],
        );
        return Ok(());
    }

    let src = ctx.val_reg(src_v)?;

    if signed {
        match src_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
                emit_sext_to_gpr64(ctx, src, src_ty, ext)?;
                let kind = if double {
                    ScalarCvtKind::I32ToF64
                } else {
                    ScalarCvtKind::I32ToF32
                };
                ctx.vcode
                    .push_inst(MKind::ScalarCvt { kind }, &[use_any(ext), def_any(dst)]);
            }
            TypeId::I32 => {
                let kind = if double {
                    ScalarCvtKind::I32ToF64
                } else {
                    ScalarCvtKind::I32ToF32
                };
                ctx.vcode
                    .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
            }
            TypeId::I64 => {
                let kind = if double {
                    ScalarCvtKind::I64ToF64
                } else {
                    ScalarCvtKind::I64ToF32
                };
                ctx.vcode
                    .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
            }
            other => return Err(CodegenError::unsupported(&format!("sitofp from {other}"))),
        }
        return Ok(());
    }

    // Unsigned integer -> float.
    match src_ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_zext_to_gpr64(ctx, src, src_ty, ext)?;
            let kind = if double {
                ScalarCvtKind::I64ToF64
            } else {
                ScalarCvtKind::I64ToF32
            };
            ctx.vcode
                .push_inst(MKind::ScalarCvt { kind }, &[use_any(ext), def_any(dst)]);
        }
        TypeId::I64 => {
            ctx.flush_carry_before_clobber();
            // Branchless exact IEEE-754 u64 -> f32/f64:
            // small (< 2^63): cvt(x); large (>= 2^63): cvt((x >> 1) | (x & 1)) * 2.0.
            let cvt_kind = if double {
                ScalarCvtKind::I64ToF64
            } else {
                ScalarCvtKind::I64ToF32
            };
            let to_gpr = if double {
                ScalarCvtKind::XmmToGpr64
            } else {
                ScalarCvtKind::XmmToGpr32
            };
            let to_xmm = if double {
                ScalarCvtKind::GprToXmm64
            } else {
                ScalarCvtKind::GprToXmm32
            };
            let gpr_sz = if double { GprSize::B64 } else { GprSize::B32 };

            let small_f = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: cvt_kind },
                &[use_any(src), def_any(small_f)],
            );

            let shr1 = emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, src, 1);
            let lsb = emit_alu_ri(ctx, AluOp::And, GprSize::B64, src, 1);
            let half = emit_alu_rr(ctx, AluOp::Or, GprSize::B64, shr1, lsb);
            let half_f = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: cvt_kind },
                &[use_any(half), def_any(half_f)],
            );
            let large_f = ctx.vcode.new_vreg(RegClass::Vec128);
            let d = if ctx.features.supports_avx() {
                def_any(large_f)
            } else {
                def_tied(large_f, 0)
            };
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Add,
                    double,
                },
                &[use_any(half_f), use_any(half_f), d],
            );

            let sg = ctx.vcode.new_vreg(RegClass::Gpr64);
            let lg = ctx.vcode.new_vreg(RegClass::Gpr64);
            let sel = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: to_gpr },
                &[use_any(small_f), def_any(sg)],
            );
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: to_gpr },
                &[use_any(large_f), def_any(lg)],
            );
            ctx.vcode.push_inst(
                MKind::Test {
                    size: GprSize::B64,
                    imm: None,
                },
                &[use_any(src), use_any(src)],
            );
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::S,
                    size: gpr_sz,
                },
                &[use_any(sg), use_any(lg), def_tied(sel, 0)],
            );
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: to_xmm },
                &[use_any(sel), def_any(dst)],
            );
        }
        other => return Err(CodegenError::unsupported(&format!("uitofp from {other}"))),
    }
    Ok(())
}

fn lower_fp_to_int(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let double = fp_is_double(src_ty)?;
    let signed = inst.op == Opcode::FPToSI;
    let src = ctx.val_reg(src_v)?;
    if dst_ty == TypeId::I128 {
        return lower_fp_to_int128(ctx, src, double, signed, inst.result);
    }
    let dst = ctx.val_reg(inst.result)?;
    emit_fp_to_int_core(ctx, src, double, dst_ty, signed, dst)
}

fn lower_fp_to_int128(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    double: bool,
    signed: bool,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let (out_lo, out_hi) = ctx.val_pair(res_v)?;
    let raw_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: if double {
                ScalarCvtKind::XmmToGpr64
            } else {
                ScalarCvtKind::XmmToGpr32
            },
        },
        &[use_any(src), def_any(raw_bits)],
    );
    let clobbers = PRegSet::empty()
        .with(preg_gpr(Gpr::Rax))
        .with(preg_gpr(Gpr::Rdx))
        .with(preg_gpr(Gpr::Rcx))
        .with(preg_gpr(Gpr::R8))
        .with(preg_gpr(Gpr::R9))
        .with(preg_gpr(Gpr::R10));
    ctx.vcode.push_inst(
        MKind::FpToInt128 { double, signed },
        &[
            use_fixed(raw_bits, preg_gpr(Gpr::R8)),
            def_fixed(out_lo, preg_gpr(Gpr::Rax)),
            def_fixed(out_hi, preg_gpr(Gpr::Rdx)),
            Operand::CallClobberSet(clobbers),
        ],
    );
    Ok(())
}

fn emit_fp_to_int_core(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    double: bool,
    dst_ty: TypeId,
    signed: bool,
    dst: VReg,
) -> Result<(), CodegenError> {
    if signed {
        let kind = match (double, dst_ty) {
            (false, TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32) => {
                ScalarCvtKind::F32ToI32
            }
            (false, TypeId::I64) => ScalarCvtKind::F32ToI64,
            (true, TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32) => ScalarCvtKind::F64ToI32,
            (true, TypeId::I64) => ScalarCvtKind::F64ToI64,
            _ => return Err(CodegenError::unsupported(&format!("fptosi to {dst_ty}"))),
        };
        ctx.vcode
            .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
        return Ok(());
    }

    match dst_ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            let kind = if double {
                ScalarCvtKind::F64ToI64
            } else {
                ScalarCvtKind::F32ToI64
            };
            ctx.vcode
                .push_inst(MKind::ScalarCvt { kind }, &[use_any(src), def_any(dst)]);
        }
        TypeId::I64 => {
            ctx.flush_carry_before_clobber();
            let cvt_kind = if double {
                ScalarCvtKind::F64ToI64
            } else {
                ScalarCvtKind::F32ToI64
            };
            let thresh = materialize_fp_const(
                ctx,
                double,
                if double {
                    0x43E0_0000_0000_0000u64 // 2^63 f64
                } else {
                    0x5F00_0000u64 // 2^63 f32
                },
            );
            let lo_i = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: cvt_kind },
                &[use_any(src), def_any(lo_i)],
            );
            let adj_f = ctx.vcode.new_vreg(RegClass::Vec128);
            let d = if ctx.features.supports_avx() {
                def_any(adj_f)
            } else {
                def_tied(adj_f, 0)
            };
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Sub,
                    double,
                },
                &[use_any(src), use_any(thresh), d],
            );
            let hi_raw = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::ScalarCvt { kind: cvt_kind },
                &[use_any(adj_f), def_any(hi_raw)],
            );
            let msb = ctx.materialize_const(GprSize::B64, 0x8000_0000_0000_0000u64);
            let hi_i = emit_alu_rr(ctx, AluOp::Xor, GprSize::B64, hi_raw, msb);
            ctx.vcode
                .push_inst(MKind::Ucomi { double }, &[use_any(src), use_any(thresh)]);
            ctx.vcode.push_inst(
                MKind::CmovCc {
                    cc: Cc::Ae,
                    size: GprSize::B64,
                },
                &[use_any(lo_i), use_any(hi_i), def_tied(dst, 0)],
            );
        }
        other => return Err(CodegenError::unsupported(&format!("fptoui to {other}"))),
    }
    Ok(())
}

fn materialize_fp_const(ctx: &mut LowerCtx<'_>, double: bool, bits: u64) -> VReg {
    let dst = ctx.vcode.new_vreg(RegClass::Vec128);
    if bits == 0 {
        ctx.vcode.push_inst(
            MKind::VecConst {
                width: VecWidth::V128,
                bytes: Box::new([0u8; 64]),
            },
            &[def_any(dst)],
        );
    } else {
        let g = ctx.materialize_const(if double { GprSize::B64 } else { GprSize::B32 }, bits);
        ctx.vcode.push_inst(
            MKind::ScalarCvt {
                kind: if double {
                    ScalarCvtKind::GprToXmm64
                } else {
                    ScalarCvtKind::GprToXmm32
                },
            },
            &[use_any(g), def_any(dst)],
        );
    }
    dst
}

fn lower_fp_to_int_sat(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst_ty = ctx.result_ty(inst);
    let double = fp_is_double(src_ty)?;
    let signed = inst.op == Opcode::FPToSISat;
    let src = ctx.val_reg(src_v)?;
    if dst_ty == TypeId::I128 {
        return lower_fp_to_int128(ctx, src, double, signed, inst.result);
    }
    let dst = ctx.val_reg(inst.result)?;

    let (min_f_bits, max_f_bits, min_i, max_i): (u64, u64, u64, u64) = match (double, dst_ty, signed)
    {
        (false, TypeId::I8, true) => (
            (-128.0f32).to_bits() as u64,
            127.0f32.to_bits() as u64,
            (-128i64) as u64,
            127u64,
        ),
        (false, TypeId::I8, false) => (0, 255.0f32.to_bits() as u64, 0, 255),
        (false, TypeId::I16, true) => (
            (-32768.0f32).to_bits() as u64,
            32767.0f32.to_bits() as u64,
            (-32768i64) as u64,
            32767u64,
        ),
        (false, TypeId::I16, false) => (0, 65535.0f32.to_bits() as u64, 0, 65535),
        (false, TypeId::I32, true) => (
            0xCF00_0000u64, // -2^31 f32
            0x4F00_0000u64, //  2^31 f32
            i64::from(i32::MIN) as u64,
            i32::MAX as u64,
        ),
        (false, TypeId::I32, false) => (0, 0x4F80_0000u64, 0, u64::from(u32::MAX)),
        (false, TypeId::I64, true) => (
            0xDF00_0000u64, // -2^63 f32
            0x5F00_0000u64, //  2^63 f32
            i64::MIN as u64,
            i64::MAX as u64,
        ),
        (false, TypeId::I64, false) => (0, 0x5F80_0000u64, 0, u64::MAX),
        (true, TypeId::I8, true) => (
            (-128.0f64).to_bits(),
            127.0f64.to_bits(),
            (-128i64) as u64,
            127u64,
        ),
        (true, TypeId::I8, false) => (0, 255.0f64.to_bits(), 0, 255),
        (true, TypeId::I16, true) => (
            (-32768.0f64).to_bits(),
            32767.0f64.to_bits(),
            (-32768i64) as u64,
            32767u64,
        ),
        (true, TypeId::I16, false) => (0, 65535.0f64.to_bits(), 0, 65535),
        (true, TypeId::I32, true) => (
            0xC1E0_0000_0000_0000u64, // -2^31 f64
            2_147_483_647.0f64.to_bits(),
            i64::from(i32::MIN) as u64,
            i32::MAX as u64,
        ),
        (true, TypeId::I32, false) => (0, 4_294_967_295.0f64.to_bits(), 0, u64::from(u32::MAX)),
        (true, TypeId::I64, true) => (
            0xC3E0_0000_0000_0000u64, // -2^63 f64
            0x43E0_0000_0000_0000u64, //  2^63 f64
            i64::MIN as u64,
            i64::MAX as u64,
        ),
        (true, TypeId::I64, false) => (0, 0x43F0_0000_0000_0000u64, 0, u64::MAX),
        _ => return Err(CodegenError::unsupported(&format!("fptoint_sat to {dst_ty}"))),
    };

    let raw = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_fp_to_int_core(ctx, src, double, dst_ty, signed, raw)?;

    let min_f = materialize_fp_const(ctx, double, min_f_bits);
    let max_f = materialize_fp_const(ctx, double, max_f_bits);
    let c_min = ctx.materialize_const(GprSize::B64, min_i);
    let c_max = ctx.materialize_const(GprSize::B64, max_i);
    let c_zero = ctx.materialize_const(GprSize::B64, 0);

    // Clamp <= min -> min_i (swap: ucomi min_f, src; ae -> min_f >= src && ordered).
    let s1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::Ucomi { double }, &[use_any(min_f), use_any(src)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ae,
            size: GprSize::B64,
        },
        &[use_any(raw), use_any(c_min), def_tied(s1, 0)],
    );
    // Clamp >= max -> max_i (`ucomi src, max_f; ae -> src >= max_f && ordered`).
    let s2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::Ucomi { double }, &[use_any(src), use_any(max_f)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ae,
            size: GprSize::B64,
        },
        &[use_any(s1), use_any(c_max), def_tied(s2, 0)],
    );
    // Clamp NaN -> 0 (`ucomi src, src; p -> unordered`).
    ctx.vcode
        .push_inst(MKind::Ucomi { double }, &[use_any(src), use_any(src)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::P,
            size: GprSize::B64,
        },
        &[use_any(s2), use_any(c_zero), def_tied(dst, 0)],
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Memory, Globals & Atomics
// ---------------------------------------------------------------------------

fn lower_addr_of_slot(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let slot = ctx.func.inst_raw_operands(&inst)[0];
    let dst = ctx.val_reg(inst.result)?;
    let over_aligned = ctx
        .func
        .slots
        .get(slot as usize)
        .is_some_and(|s| s.align > 16);
    if over_aligned {
        // Dynamic alignment uses `and dst, -align`, which clobbers EFLAGS.
        ctx.flush_carry_before_clobber();
    }
    ctx.vcode
        .push_inst(MKind::LeaSlot { slot, addend: 0 }, &[def_any(dst)]);
    if !over_aligned {
        let remat_idx = ctx.vcode.remat_tables.slots.len() as u32;
        ctx.vcode.remat_tables.slots.push((slot, 0));
        ctx.vcode
            .set_remat(dst, RematKind::StackSlotAddr(remat_idx));
    }
    Ok(())
}

fn lower_addr_of_global(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let raw_id = ctx.func.inst_raw_operands(&inst)[0];
    let is_func = inst.flags.contains(InstFlags::GLOBAL_IS_FUNC);
    if !is_func {
        let did = DataId::new(raw_id);
        if let Some(dobj) = ctx.mi.module.data_objects.get(did.index())
            && dobj.section == DataSection::Tls
        {
            let (sym, is_ext) = ctx.mi.data_sym(did)?;
            let dst = ctx.val_reg(inst.result)?;
            match ctx.mi.module.target.object_format() {
                ObjectFormat::Elf => {
                    if !ctx.mi.pic && !is_ext {
                        ctx.vcode.push_inst(
                            MKind::TlsAddr {
                                sym,
                                model: TlsModel::ElfLe,
                            },
                            &[def_any(dst)],
                        );
                    } else {
                        ctx.flush_carry_before_clobber();
                        ctx.vcode.push_inst(
                            MKind::TlsAddr {
                                sym,
                                model: TlsModel::ElfIe,
                            },
                            &[def_any(dst)],
                        );
                    }
                    return Ok(());
                }
                ObjectFormat::MachO => {
                    ctx.flush_carry_before_clobber();
                    ctx.has_calls = true;
                    if ctx.vcode.uses_wide_avx {
                        ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
                    }
                    let clobbers = call_clobbers(CallingConv::SysV64, ctx.features);
                    ctx.vcode.push_inst(
                        MKind::TlsAddr {
                            sym,
                            model: TlsModel::MachoTlv,
                        },
                        &[
                            def_fixed(dst, preg_gpr(Gpr::Rax)),
                            Operand::CallClobberSet(clobbers),
                        ],
                    );
                    return Ok(());
                }
                ObjectFormat::Coff => {
                    let tls_index = ctx.mi.tls_index_sym();
                    ctx.vcode.push_inst(
                        MKind::TlsAddr {
                            sym,
                            model: TlsModel::CoffWin64 { tls_index },
                        },
                        &[def_any(dst)],
                    );
                    return Ok(());
                }
            }
        }
    }
    let (sym, reloc) = ctx.global_sym_and_reloc(raw_id, is_func)?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::LeaSym {
            sym,
            reloc,
            addend: 0,
        },
        &[def_any(dst)],
    );
    let remat_idx = ctx.vcode.remat_tables.syms.len() as u32;
    ctx.vcode.remat_tables.syms.push((sym, reloc, 0));
    ctx.vcode.set_remat(dst, RematKind::GlobalAddr(remat_idx));
    Ok(())
}

fn lower_ptr_offset(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    // Uses `lea` (flag-preserving!) so pointer increments inside carry chains keep EFLAGS.CF live!
    let ops = ctx.func.inst_raw_operands(&inst);
    let base_v = ValueId::new(ops[0]);
    let off_v = ValueId::new(ops[1]);
    let off_ty = ctx.val_ty(off_v);
    let dst = ctx.val_reg(inst.result)?;

    if let Some(disp) = ctx.const_imm32(off_v, off_ty) {
        if let Some(bdef) = ctx.same_block_def(base_v)
            && bdef.op == Opcode::AddrOfSlot
        {
            let slot = ctx.func.inst_raw_operands(&bdef)[0];
            if ctx
                .func
                .slots
                .get(slot as usize)
                .is_none_or(|s| s.align <= 16)
            {
                ctx.vcode
                    .push_inst(MKind::LeaSlot { slot, addend: disp }, &[def_any(dst)]);
                let remat_idx = ctx.vcode.remat_tables.slots.len() as u32;
                ctx.vcode.remat_tables.slots.push((slot, disp));
                ctx.vcode
                    .set_remat(dst, RematKind::StackSlotAddr(remat_idx));
                return Ok(());
            }
        }
        let base = ctx.val_reg(base_v)?;
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::BaseDisp {
                    base_op: 0,
                    disp,
                    seg: None,
                },
            },
            &[use_any(base), def_any(dst)],
        );
        return Ok(());
    }

    let base = ctx.val_reg(base_v)?;
    if off_ty == TypeId::I64
        && let Some((idx_v, scale)) = ctx.match_scaled_index(off_v)
    {
        let idx = ctx.val_reg(idx_v)?;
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
            &[use_any(base), use_any(idx), def_any(dst)],
        );
        return Ok(());
    }
    if off_ty == TypeId::I64
        && let Some(odev) = ctx.same_block_def(off_v)
        && odev.op == Opcode::Mul
    {
        let oops = ctx.func.inst_raw_operands(&odev);
        let a = ValueId::new(oops[0]);
        let b = ValueId::new(oops[1]);
        let pair = if let Some(c) = ctx.const_int_val(b) {
            Some((a, c))
        } else {
            ctx.const_int_val(a).map(|c| (b, c))
        };
        if let Some((idx_v, c)) = pair
            && c > 1
        {
            let k = c.trailing_zeros();
            let odd = c >> k;
            if let (Some(odd_scale), Some(shift_scale)) = (
                match odd {
                    3 => Some(Scale::S2),
                    5 => Some(Scale::S4),
                    9 => Some(Scale::S8),
                    _ => None,
                },
                match k {
                    1 => Some(Scale::S2),
                    2 => Some(Scale::S4),
                    3 => Some(Scale::S8),
                    _ => None,
                },
            ) {
                let idx = ctx.val_reg(idx_v)?;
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
                    &[use_any(idx), use_any(idx), def_any(tmp)],
                );
                ctx.vcode.push_inst(
                    MKind::LeaMem {
                        addr: VAddr::BaseIndexDisp {
                            base_op: 0,
                            index_op: 1,
                            scale: shift_scale,
                            disp: 0,
                            seg: None,
                        },
                    },
                    &[use_any(base), use_any(tmp), def_any(dst)],
                );
                return Ok(());
            }
        }
    }
    let idx = if off_ty == TypeId::I32 {
        let raw = ctx.val_reg(off_v)?;
        let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::MovExtend {
                src_size: GprSize::B32,
                dst_size: GprSize::B64,
                signed: true,
            },
            &[use_any(raw), def_any(ext)],
        );
        ext
    } else {
        ctx.val_reg(off_v)?
    };
    ctx.vcode.push_inst(
        MKind::LeaMem {
            addr: VAddr::BaseIndexDisp {
                base_op: 0,
                index_op: 1,
                scale: Scale::S1,
                disp: 0,
                seg: None,
            },
        },
        &[use_any(base), use_any(idx), def_any(dst)],
    );
    Ok(())
}

fn lower_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ptr = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    let (addr, addr_ops) = ctx.lower_addr(ptr)?;
    if ty == TypeId::I128 {
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        ctx.emit_load_typed(dlo, TypeId::I64, addr, &addr_ops)?;
        ctx.emit_load_typed(dhi, TypeId::I64, offset_vaddr(addr, 8), &addr_ops)?;
        return Ok(());
    }
    let dst = ctx.val_reg(inst.result)?;
    ctx.emit_load_typed(dst, ty, addr, &addr_ops)
}

fn lower_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(val_v);
    let (addr, addr_ops) = ctx.lower_addr(ptr)?;
    if ty == TypeId::I128 {
        let (vlo, vhi) = ctx.val_pair(val_v)?;
        ctx.emit_store_typed(vlo, TypeId::I64, addr, &addr_ops)?;
        ctx.emit_store_typed(vhi, TypeId::I64, offset_vaddr(addr, 8), &addr_ops)?;
        return Ok(());
    }
    if ctx.folded_increments.contains(&val_v) {
        let size = int_gpr_size(ty)?;
        ctx.vcode.push_inst(MKind::IncMem { size, addr }, &addr_ops);
        return Ok(());
    }
    if ctx.folded_trunc_stores.contains(&val_v)
        && let Some(trunc_def) = ctx.same_block_def(val_v)
        && trunc_def.op == Opcode::Trunc
    {
        let orig_v = ValueId::new(ctx.func.inst_raw_operands(&trunc_def)[0]);
        let val = ctx.val_reg(orig_v)?;
        return ctx.emit_store_typed(val, ty, addr, &addr_ops);
    }
    let val = ctx.val_reg(val_v)?;
    ctx.emit_store_typed(val, ty, addr, &addr_ops)
}

fn lower_mem_intrinsic(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let dst = ctx.val_reg(ValueId::new(ops[0]))?;
    let arg1 = ctx.val_reg(ValueId::new(ops[1]))?;
    let len = ctx.val_reg(ValueId::new(ops[2]))?;
    match inst.op {
        Opcode::Memcpy | Opcode::Memmove => {
            let is_memmove = inst.op == Opcode::Memmove;
            let len_v = ValueId::new(ops[2]);
            let is_volatile = inst.flags.contains(InstFlags::VOLATILE);
            let is_opt = matches!(
                ctx.func.meta.opt_level,
                wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive
            );
            if !is_volatile
                && let Some(n) = ctx.const_int_val(len_v)
            {
                let max_inline = if is_memmove {
                    if is_opt { 64 } else { 32 }
                } else if is_opt {
                    128
                } else {
                    32
                };
                if n == 0 {
                    return Ok(());
                }
                if n <= max_inline {
                    let len = n as u32;
                    let mut mops = vec![use_any(dst), use_any(arg1)];
                    if matches!(len, 3 | 5..=7 | 9..=15) {
                        let gtmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                        mops.push(Operand::EarlyClobber(gtmp, Constraint::AnyReg));
                    } else if len >= 16 {
                        let num_vecs = if is_memmove {
                            len.div_ceil(16).min(4)
                        } else if len == 16 {
                            1
                        } else {
                            2
                        };
                        for _ in 0..num_vecs {
                            let vtmp = ctx.vcode.new_vreg(RegClass::Vec128);
                            mops.push(Operand::EarlyClobber(vtmp, Constraint::AnyReg));
                        }
                    }
                    ctx.vcode.push_inst(
                        MKind::InlineCopy {
                            len,
                            overlap_safe: is_memmove,
                        },
                        &mops,
                    );
                    return Ok(());
                }
            }
            if !is_volatile && !is_memmove && is_opt {
                ctx.flush_carry_before_clobber();
                let (arg0, arg1_r, arg2_r, out_bytes) = match ctx.abi {
                    crate::abi::AbiKind::Win64 => (
                        Gpr::Rcx,
                        Gpr::Rdx,
                        Gpr::R8,
                        crate::abi::WIN64_SHADOW_SPACE,
                    ),
                    crate::abi::AbiKind::SysV64 => (Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, 0),
                };
                ctx.has_calls = true;
                ctx.max_out_stack = ctx.max_out_stack.max(out_bytes);
                let sym = ctx.mi.helper_sym("memcpy");
                let cc = match ctx.abi {
                    crate::abi::AbiKind::Win64 => CallingConv::Win64,
                    crate::abi::AbiKind::SysV64 => CallingConv::SysV64,
                };
                let clobbers = call_clobbers(cc, ctx.features);
                ctx.vcode.push_inst(
                    MKind::InlineCopyDyn { sym },
                    &[
                        use_fixed(dst, preg_gpr(arg0)),
                        use_fixed(arg1, preg_gpr(arg1_r)),
                        use_fixed(len, preg_gpr(arg2_r)),
                        Operand::CallClobberSet(clobbers),
                    ],
                );
                return Ok(());
            }
            let helper = if is_memmove { "memmove" } else { "memcpy" };
            ctx.emit_helper_call(
                helper,
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::PTR],
                &[(dst, TypeId::PTR), (arg1, TypeId::PTR), (len, TypeId::I64)],
                None,
            )
        }
        Opcode::Memset => {
            let byte_v = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            let const_byte = ctx.const_int_val(byte_v).map(|c| c as u8);
            if let Some(n) = ctx.const_int_val(len_v)
                && n <= 64
            {
                if n == 0 {
                    return Ok(());
                }
                ctx.flush_carry_before_clobber();
                let mut mops = vec![use_any(dst)];
                if const_byte.is_none() {
                    mops.push(use_any(arg1));
                }
                if n >= 16 || const_byte.is_none() {
                    let vec_tmp = ctx.vcode.new_vreg(RegClass::Vec128);
                    mops.push(Operand::EarlyClobber(vec_tmp, Constraint::AnyReg));
                }
                ctx.vcode.push_inst(
                    MKind::InlineFill {
                        len: n as u32,
                        byte: const_byte,
                    },
                    &mops,
                );
                return Ok(());
            }
            if matches!(
                ctx.func.meta.opt_level,
                wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive
            ) {
                ctx.flush_carry_before_clobber();
                let cur = ctx.vcode.new_vreg(RegClass::Gpr64);
                let rem = ctx.vcode.new_vreg(RegClass::Gpr64);
                let vec_tmp = ctx.vcode.new_vreg(RegClass::Vec128);
                let mut mops = vec![
                    use_any(dst),
                    use_any(len),
                    Operand::EarlyClobber(cur, Constraint::AnyReg),
                    Operand::EarlyClobber(rem, Constraint::AnyReg),
                    Operand::EarlyClobber(vec_tmp, Constraint::AnyReg),
                ];
                if const_byte.is_none() {
                    mops.push(use_any(arg1));
                }
                ctx.vcode.push_inst(
                    MKind::InlineFillDyn { byte: const_byte },
                    &mops,
                );
                return Ok(());
            }
            let byte32 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: GprSize::B8,
                    dst_size: GprSize::B32,
                    signed: false,
                },
                &[use_any(arg1), def_any(byte32)],
            );
            ctx.emit_helper_call(
                "memset",
                vec![TypeId::PTR, TypeId::I32, TypeId::I64],
                vec![TypeId::PTR],
                &[(dst, TypeId::PTR), (byte32, TypeId::I32), (len, TypeId::I64)],
                None,
            )
        }
        _ => unreachable!(),
    }
}

fn lower_atomic_load(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ptr = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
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

fn lower_atomic_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(val_v);
    if ty == TypeId::I128 {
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

fn lower_atomic_rmw(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 || ty.is_float() {
        return Err(CodegenError::unsupported(&format!("atomic_rmw on {ty}")));
    }
    let rmw_op = AtomicRmwOp::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid AtomicRmwOp".to_owned()))?;
    if rmw_op == AtomicRmwOp::FAdd {
        return Err(CodegenError::unsupported("atomic_rmw fadd"));
    }
    let order = inst
        .flags
        .atomic_order()
        .unwrap_or(AtomicOrder::SeqCst);
    let size = int_gpr_size(ty)?;
    let base = ctx.val_reg(ptr)?;
    let val = ctx.val_reg(val_v)?;
    let dst = ctx.val_reg(inst.result)?;
    let addr = VAddr::BaseDisp {
        base_op: 0,
        disp: 0,
        seg: None,
    };

    match rmw_op {
        AtomicRmwOp::Xchg | AtomicRmwOp::Add => {
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: rmw_op,
                    size,
                    order,
                    addr,
                },
                &[use_any(base), use_any(val), def_tied(dst, 1)],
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
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: AtomicRmwOp::Add,
                    size,
                    order,
                    addr,
                },
                &[use_any(base), use_any(neg_val), def_tied(dst, 1)],
            );
        }
        _ => {
            // `lock cmpxchg` CAS loop clobbers `rax` and returns old value in `rax`.
            ctx.vcode.push_inst(
                MKind::LockRmw {
                    op: rmw_op,
                    size,
                    order,
                    addr,
                },
                &[
                    use_any(base),
                    use_any(val),
                    Operand::EarlyClobber(dst, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                ],
            );
        }
    }
    Ok(())
}

fn lower_atomic_cmpxchg(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let expected_v = ValueId::new(ops[1]);
    let desired_v = ValueId::new(ops[2]);
    let ty = ctx.val_ty(expected_v);
    if ty == TypeId::I128 {
        let base = ctx.val_reg(ptr)?;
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
        let addr = VAddr::BaseDisp {
            base_op: 0,
            disp: 0,
            seg: None,
        };
        ctx.vcode.push_inst(
            MKind::LockCmpXchg16B { addr },
            &[
                use_any(base),
                use_fixed(a_v, preg_gpr(Gpr::Rax)),
                use_fixed(d_v, preg_gpr(Gpr::Rdx)),
                use_fixed(b_v, preg_gpr(Gpr::Rbx)),
                use_fixed(c_v, preg_gpr(Gpr::Rcx)),
                def_fixed(old_lo, preg_gpr(Gpr::Rax)),
                def_fixed(old_hi, preg_gpr(Gpr::Rdx)),
            ],
        );
        ctx.vcode
            .push_inst(MKind::SetCc { cc: Cc::E }, &[def_any(ok_dst)]);
        return Ok(());
    }
    let success = AtomicOrder::from_u8((inst.aux & 0xFF) as u8).unwrap_or(AtomicOrder::SeqCst);
    let failure = AtomicOrder::from_u8((inst.aux >> 8) as u8).unwrap_or(AtomicOrder::Acquire);
    let weak = inst.flags.contains(InstFlags::WEAK);
    let size = int_gpr_size(ty)?;

    let base = ctx.val_reg(ptr)?;
    let expected = ctx.val_reg(expected_v)?;
    let desired = ctx.val_reg(desired_v)?;
    let (old_dst, ok_dst) = ctx.val_pair(inst.result)?;
    let addr = VAddr::BaseDisp {
        base_op: 0,
        disp: 0,
        seg: None,
    };

    ctx.vcode.push_inst(
        MKind::LockCmpXchg {
            size,
            success,
            failure,
            weak,
            addr,
        },
        &[
            use_any(base),
            use_fixed(expected, preg_gpr(Gpr::Rax)),
            use_any(desired),
            def_fixed(old_dst, preg_gpr(Gpr::Rax)),
        ],
    );
    ctx.vcode
        .push_inst(MKind::SetCc { cc: Cc::E }, &[def_any(ok_dst)]);
    Ok(())
}

fn lower_fence(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if inst.flags.contains(InstFlags::SINGLE_THREAD) {
        return Ok(());
    }
    let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
    ctx.vcode.push_inst(MKind::Fence { order }, &[]);
    Ok(())
}

// ---------------------------------------------------------------------------
// Terminators
// ---------------------------------------------------------------------------

fn lower_jump(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let target_ir = BlockId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let target = ctx.edge_target(target_ir)?;
    ctx.vcode.push_inst(MKind::Jmp { target }, &[]);
    Ok(())
}

fn lower_branch(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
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

    if let Some(cc) = ctx.fused_branch_cc.take() {
        ctx.vcode.push_inst(
            MKind::Jcc {
                cc,
                taken,
                not_taken,
            },
            &[],
        );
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

fn lower_return(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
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

    if ctx.vcode.uses_wide_avx && !ctx.returns_wide_avx {
        ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
    }
    if !fixed_uses.is_empty() {
        ctx.vcode.push_inst(MKind::FixedUses, &fixed_uses);
    }
    ctx.vcode.push_inst(MKind::Ret, &[]);
    Ok(())
}

fn lower_trap(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let code = TrapCode::from_u16(inst.aux).unwrap_or(TrapCode::Abort);
    ctx.vcode.push_inst(MKind::Trap { code }, &[]);
    Ok(())
}

// ---------------------------------------------------------------------------
// Itanium EH (`LandingPad` / `Resume`) for SysV64 ELF64 & Intel macOS Mach-O
// ---------------------------------------------------------------------------

fn lower_landing_pad(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if !matches!(
        ctx.mi.module.target.object_format(),
        ObjectFormat::Elf | ObjectFormat::MachO
    ) {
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

fn lower_resume(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if !matches!(
        ctx.mi.module.target.object_format(),
        ObjectFormat::Elf | ObjectFormat::MachO
    ) {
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

/// Strength-reduces constant non-power-of-two `i32`/`i64` div/rem using exact
/// Granlund–Montgomery / Hacker's Delight magic multipliers, avoiding `div`/`idiv`.
fn try_lower_magic_div_rem(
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

    let emit_mul_d = |ctx: &mut LowerCtx<'_>, q: VReg, d_imm: u64| -> VReg {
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
    if s > 0 {
        t = emit_alu_ri(ctx, AluOp::Sar, size, t, s as i32);
    }
    let sign = emit_alu_ri(ctx, AluOp::Shr, size, t, (bits - 1) as i32);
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
