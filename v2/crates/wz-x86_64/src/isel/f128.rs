//! IEEE-754 binary128 (`f128`) soft-float instruction selection for `wz-x86_64`.
//!
//! Maps `TypeId::F128` to 128-bit `Vec128` registers (`xmm` with unaligned 16B
//! loads/stores), handles sign-bit operations (`FNeg`, `FAbs`, `FCopySign`) and
//! `Bitcast(I128 <-> F128)` inline, and lowers arithmetic, comparisons, and
//! conversions to compiler-rt / libgcc TF runtime helpers (`__addtf3`..`__trunctfdf2`),
//! honoring both SysV64 (`xmm0`/`xmm1` -> `xmm0`) and Win64 (indirect pointer args
//! in `rcx`/`rdx`/`r8` + implicit `sret` pointer in `rcx` returned in `rax`).

use wz_ir::{ConstData, FCmpPred, Inst, LaneType, Opcode, TypeId, ValueId};
use wz_regalloc::{Operand, RegClass, VReg};
use wz_target::CallingConv;

use crate::CodegenError;
use crate::abi::{AbiKind, win64_implicit_f128_sret};
use crate::enc::regs::{Cc, Gpr, GprSize, VecWidth};
use crate::regs::{WIN64_ARG_GPRS, call_clobbers, preg_gpr, preg_xmm};
use crate::vcode::{
    MKind, ScalarCvtKind, VAddr, VecArithOp, def_any, def_fixed, def_tied, use_any, use_fixed,
};

use super::LowerCtx;

/// Returns `true` if `inst` is a scalar `F128` operation handled by this module.
pub(super) fn is_f128_inst(ctx: &LowerCtx<'_>, inst: Inst) -> bool {
    let res_f128 = inst.result.is_valid() && ctx.result_ty(inst) == TypeId::F128;
    let ops = ctx.func.inst_raw_operands(&inst);
    let op0_f128 = !ops.is_empty()
        && matches!(
            inst.op,
            Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FRem
                | Opcode::FMin
                | Opcode::FMax
                | Opcode::FSqrt
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FCeil
                | Opcode::FFloor
                | Opcode::FTrunc
                | Opcode::FRound
                | Opcode::Fma
                | Opcode::FCopySign
                | Opcode::FCmp
                | Opcode::FPExt
                | Opcode::FPTrunc
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::FPToSISat
                | Opcode::FPToUISat
                | Opcode::Bitcast
        )
        && ctx.val_ty(ValueId::new(ops[0])) == TypeId::F128;

    match inst.op {
        Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::SIToFP
        | Opcode::UIToFP => res_f128,
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FSqrt
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::Fma
        | Opcode::FCopySign
        | Opcode::FCmp
        | Opcode::FPExt
        | Opcode::FPTrunc
        | Opcode::FPToSI
        | Opcode::FPToUI
        | Opcode::FPToSISat
        | Opcode::FPToUISat
        | Opcode::Bitcast => res_f128 || op0_f128,
        _ => false,
    }
}

/// Returns `true` when `inst` is a `Return` inside a Win64 function with implicit `f128` `sret`.
pub(super) fn is_win64_f128_return(ctx: &LowerCtx<'_>, inst: Inst) -> bool {
    inst.op == Opcode::Return
        && ctx.abi == AbiKind::Win64
        && win64_implicit_f128_sret(&ctx.func.sig)
}

/// Lowers `Return(f128)` on Win64 by storing the 16-byte result into `[sret_vreg]`
/// and returning `sret_vreg` in `rax`.
pub(super) fn lower_win64_f128_return(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if let (Some(&ret_raw), Some(sret_ptr)) = (ops.first(), ctx.sret_vreg) {
        let rv = ctx.val_reg(ValueId::new(ret_raw))?;
        ctx.emit_store_typed(
            rv,
            TypeId::F128,
            VAddr::BaseDisp {
                base_op: 0,
                disp: 0,
                seg: None,
            },
            &[use_any(sret_ptr)],
        )?;
        if ctx.vcode.uses_wide_avx && !ctx.returns_wide_avx {
            ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
        }
        ctx.vcode
            .push_inst(MKind::FixedUses, &[use_fixed(sret_ptr, preg_gpr(Gpr::Rax))]);
    } else if ctx.vcode.uses_wide_avx && !ctx.returns_wide_avx {
        ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
    }
    ctx.vcode.push_inst(MKind::Ret, &[]);
    Ok(())
}

/// Allocates a 16B-aligned outgoing stack temporary for a Win64 indirect `f128` value,
/// stores `val` into it, and returns its address in a fresh GPR64 vreg.
pub(super) fn spill_f128_to_out_slot(
    ctx: &mut LowerCtx<'_>,
    val: VReg,
    out_cursor: &mut u32,
) -> Result<VReg, CodegenError> {
    let off = out_cursor.next_multiple_of(16);
    *out_cursor = off + 16;
    let addr = VAddr::OutArg { disp: off as i32 };
    ctx.emit_store_typed(val, TypeId::F128, addr, &[])?;
    let ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(MKind::LeaMem { addr }, &[def_any(ptr)]);
    Ok(ptr)
}

#[derive(Copy, Clone)]
enum HelperArg {
    F128(VReg),
    F64(VReg),
    F32(VReg),
    F16(VReg),
    Gpr(VReg),
    I128(VReg, VReg),
}

#[derive(Copy, Clone)]
enum HelperRet {
    F128(VReg),
    F64(VReg),
    F32(VReg),
    F16(VReg),
    Gpr32(VReg),
    Gpr64(VReg),
    I128(VReg, VReg),
}

/// Emits a call to soft-float helper `sym_name` respecting SysV64 vs Win64 `f128` ABI.
fn emit_tf_call(
    ctx: &mut LowerCtx<'_>,
    sym_name: &'static str,
    args: &[HelperArg],
    ret: HelperRet,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    ctx.has_calls = true;
    let sym = ctx.mi.helper_sym(sym_name);
    let cc = match ctx.abi {
        AbiKind::SysV64 => CallingConv::SysV64,
        AbiKind::Win64 => CallingConv::Win64,
    };
    let clobbers = call_clobbers(cc, ctx.features);
    let mut call_ops = Vec::with_capacity(8);

    if ctx.abi == AbiKind::SysV64 {
        let gpr_regs = crate::regs::SYSV64_ARG_GPRS;
        let mut ngpr = 0usize;
        let mut nxmm = 0usize;
        for &arg in args {
            match arg {
                HelperArg::F128(v) | HelperArg::F64(v) | HelperArg::F32(v) | HelperArg::F16(v) => {
                    call_ops.push(use_fixed(v, preg_xmm(nxmm as u8)));
                    nxmm += 1;
                }
                HelperArg::Gpr(v) => {
                    call_ops.push(use_fixed(v, preg_gpr(gpr_regs[ngpr])));
                    ngpr += 1;
                }
                HelperArg::I128(lo, hi) => {
                    call_ops.push(use_fixed(lo, preg_gpr(gpr_regs[ngpr])));
                    call_ops.push(use_fixed(hi, preg_gpr(gpr_regs[ngpr + 1])));
                    ngpr += 2;
                }
            }
        }
        match ret {
            HelperRet::F128(d) | HelperRet::F64(d) | HelperRet::F32(d) | HelperRet::F16(d) => {
                call_ops.push(def_fixed(d, preg_xmm(0)));
            }
            HelperRet::Gpr32(d) | HelperRet::Gpr64(d) => {
                call_ops.push(def_fixed(d, preg_gpr(Gpr::Rax)));
            }
            HelperRet::I128(lo, hi) => {
                call_ops.push(def_fixed(lo, preg_gpr(Gpr::Rax)));
                call_ops.push(def_fixed(hi, preg_gpr(Gpr::Rdx)));
            }
        }
        call_ops.push(Operand::CallClobberSet(clobbers));
        ctx.vcode
            .push_inst(MKind::CallDirect { sym, cc, pop: 0 }, &call_ops);
        return Ok(());
    }

    // Win64 ABI: `f128` arguments pass indirectly via pointer in positional slot (`rcx..r9` / stack);
    // `f128` return passes via implicit `sret` pointer in `rcx` (returned in `rax`).
    let mut out_cursor: u32 = crate::abi::WIN64_SHADOW_SPACE;
    let mut slot: usize = 0;
    let mut sret_slot_off: Option<i32> = None;

    if let HelperRet::F128(_) = ret {
        let off = out_cursor.next_multiple_of(16);
        out_cursor = off + 16;
        let sret_ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::LeaMem {
                addr: VAddr::OutArg { disp: off as i32 },
            },
            &[def_any(sret_ptr)],
        );
        call_ops.push(use_fixed(sret_ptr, preg_gpr(WIN64_ARG_GPRS[0])));
        slot = 1;
        sret_slot_off = Some(off as i32);
    }

    for &arg in args {
        match arg {
            HelperArg::F128(v) => {
                let ptr = spill_f128_to_out_slot(ctx, v, &mut out_cursor)?;
                if slot < 4 {
                    call_ops.push(use_fixed(ptr, preg_gpr(WIN64_ARG_GPRS[slot])));
                    slot += 1;
                } else {
                    let disp = out_cursor as i32;
                    out_cursor += 8;
                    ctx.emit_store_typed(ptr, TypeId::PTR, VAddr::OutArg { disp }, &[])?;
                }
            }
            HelperArg::F64(v) | HelperArg::F32(v) | HelperArg::F16(v) => {
                if slot < 4 {
                    call_ops.push(use_fixed(v, preg_xmm(slot as u8)));
                    slot += 1;
                } else {
                    let disp = out_cursor as i32;
                    out_cursor += 8;
                    let ty = match arg {
                        HelperArg::F64(_) => TypeId::F64,
                        HelperArg::F32(_) => TypeId::F32,
                        _ => TypeId::F16,
                    };
                    ctx.emit_store_typed(v, ty, VAddr::OutArg { disp }, &[])?;
                }
            }
            HelperArg::Gpr(v) => {
                if slot < 4 {
                    call_ops.push(use_fixed(v, preg_gpr(WIN64_ARG_GPRS[slot])));
                    slot += 1;
                } else {
                    let disp = out_cursor as i32;
                    out_cursor += 8;
                    ctx.emit_store_typed(v, TypeId::I64, VAddr::OutArg { disp }, &[])?;
                }
            }
            HelperArg::I128(lo, hi) => {
                if slot + 2 <= 4 {
                    call_ops.push(use_fixed(lo, preg_gpr(WIN64_ARG_GPRS[slot])));
                    call_ops.push(use_fixed(hi, preg_gpr(WIN64_ARG_GPRS[slot + 1])));
                    slot += 2;
                } else {
                    slot = 4;
                    let off = out_cursor.next_multiple_of(16);
                    out_cursor = off + 16;
                    ctx.emit_store_typed(lo, TypeId::I64, VAddr::OutArg { disp: off as i32 }, &[])?;
                    ctx.emit_store_typed(
                        hi,
                        TypeId::I64,
                        VAddr::OutArg {
                            disp: off as i32 + 8,
                        },
                        &[],
                    )?;
                }
            }
        }
    }

    ctx.max_out_stack = ctx.max_out_stack.max(out_cursor.next_multiple_of(16));

    match ret {
        HelperRet::F128(_) => {}
        HelperRet::F64(d) | HelperRet::F32(d) | HelperRet::F16(d) => {
            call_ops.push(def_fixed(d, preg_xmm(0)));
        }
        HelperRet::Gpr32(d) | HelperRet::Gpr64(d) => {
            call_ops.push(def_fixed(d, preg_gpr(Gpr::Rax)));
        }
        HelperRet::I128(lo, hi) => {
            call_ops.push(def_fixed(lo, preg_gpr(Gpr::Rax)));
            call_ops.push(def_fixed(hi, preg_gpr(Gpr::Rdx)));
        }
    }
    call_ops.push(Operand::CallClobberSet(clobbers));
    ctx.vcode
        .push_inst(MKind::CallDirect { sym, cc, pop: 0 }, &call_ops);

    if let (HelperRet::F128(dst), Some(off)) = (ret, sret_slot_off) {
        ctx.emit_load_typed(dst, TypeId::F128, VAddr::OutArg { disp: off }, &[])?;
    }
    Ok(())
}

fn emit_f128_const_bits(ctx: &mut LowerCtx<'_>, bits: u128, dst: VReg) {
    let mut buf = [0u8; 64];
    buf[..16].copy_from_slice(&bits.to_le_bytes());
    ctx.vcode.push_inst(
        MKind::VecConst {
            width: VecWidth::V128,
            fp: false,
            bytes: Box::new(buf),
        },
        &[def_any(dst)],
    );
}

fn emit_vec_bitop_v128(ctx: &mut LowerCtx<'_>, op: VecArithOp, a: VReg, b: VReg, dst: VReg) {
    let d = if ctx.features.supports_avx() {
        def_any(dst)
    } else {
        def_tied(dst, 0)
    };
    ctx.vcode.push_inst(
        MKind::VecArith {
            op,
            width: VecWidth::V128,
            lane: LaneType::I64,
        },
        &[use_any(a), use_any(b), d],
    );
}

/// Lowers any scalar `TypeId::F128` instruction.
pub(super) fn lower_f128_inst(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ConstFloat => {
            let ConstData::Float(bits) = ctx
                .func
                .aux_consts
                .get(inst.ops_start as usize)
                .copied()
                .ok_or_else(|| CodegenError::new("wz-x86_64: bad f128 ConstFloat".to_owned()))?
            else {
                return Err(CodegenError::new(
                    "wz-x86_64: f128 ConstFloat aux mismatch".to_owned(),
                ));
            };
            let dst = ctx.val_reg(inst.result)?;
            emit_f128_const_bits(ctx, bits, dst);
            Ok(())
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
            let dst = ctx.val_reg(inst.result)?;
            emit_f128_const_bits(ctx, 0, dst);
            Ok(())
        }
        Opcode::FNeg => {
            let src = ctx.val_reg(ValueId::new(ops[0]))?;
            let dst = ctx.val_reg(inst.result)?;
            let mask = ctx.vcode.new_vreg(RegClass::Vec128);
            emit_f128_const_bits(ctx, 1u128 << 127, mask);
            emit_vec_bitop_v128(ctx, VecArithOp::Xor, src, mask, dst);
            Ok(())
        }
        Opcode::FAbs => {
            let src = ctx.val_reg(ValueId::new(ops[0]))?;
            let dst = ctx.val_reg(inst.result)?;
            let mask = ctx.vcode.new_vreg(RegClass::Vec128);
            emit_f128_const_bits(ctx, !(1u128 << 127), mask);
            emit_vec_bitop_v128(ctx, VecArithOp::And, src, mask, dst);
            Ok(())
        }
        Opcode::FCopySign => {
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let dst = ctx.val_reg(inst.result)?;
            let m_mag = ctx.vcode.new_vreg(RegClass::Vec128);
            let m_sgn = ctx.vcode.new_vreg(RegClass::Vec128);
            emit_f128_const_bits(ctx, !(1u128 << 127), m_mag);
            emit_f128_const_bits(ctx, 1u128 << 127, m_sgn);
            let mag = ctx.vcode.new_vreg(RegClass::Vec128);
            let sgn = ctx.vcode.new_vreg(RegClass::Vec128);
            emit_vec_bitop_v128(ctx, VecArithOp::And, a, m_mag, mag);
            emit_vec_bitop_v128(ctx, VecArithOp::And, b, m_sgn, sgn);
            emit_vec_bitop_v128(ctx, VecArithOp::Or, mag, sgn, dst);
            Ok(())
        }
        Opcode::Bitcast => {
            let src_v = ValueId::new(ops[0]);
            let src_ty = ctx.val_ty(src_v);
            let dst_ty = ctx.result_ty(inst);
            if src_ty == TypeId::I128 && dst_ty == TypeId::F128 {
                let (lo, hi) = ctx.val_pair(src_v)?;
                let dst = ctx.val_reg(inst.result)?;
                let z = ctx.vcode.new_vreg(RegClass::Vec128);
                let t = ctx.vcode.new_vreg(RegClass::Vec128);
                emit_f128_const_bits(ctx, 0, z);
                let d0 = if ctx.features.supports_avx() { def_any(t) } else { def_tied(t, 0) };
                ctx.vcode.push_inst(
                    MKind::VecInsertLane {
                        width: VecWidth::V128,
                        lane: LaneType::I64,
                        index: 0,
                    },
                    &[use_any(z), use_any(lo), d0],
                );
                let d1 = if ctx.features.supports_avx() { def_any(dst) } else { def_tied(dst, 0) };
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
            if src_ty == TypeId::F128 && dst_ty == TypeId::I128 {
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
            ctx.vcode
                .push_inst(MKind::Copy, &[use_any(src), def_any(dst)]);
            Ok(())
        }
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FRem => {
            let helper = match inst.op {
                Opcode::FAdd => "__addtf3",
                Opcode::FSub => "__subtf3",
                Opcode::FMul => "__multf3",
                Opcode::FDiv => "__divtf3",
                Opcode::FRem => "fmodf128",
                _ => unreachable!(),
            };
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let dst = ctx.val_reg(inst.result)?;
            emit_tf_call(
                ctx,
                helper,
                &[HelperArg::F128(a), HelperArg::F128(b)],
                HelperRet::F128(dst),
            )
        }
        Opcode::FMin | Opcode::FMax => {
            let helper = if inst.op == Opcode::FMin { "fminf128" } else { "fmaxf128" };
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let dst = ctx.val_reg(inst.result)?;
            emit_tf_call(
                ctx,
                helper,
                &[HelperArg::F128(a), HelperArg::F128(b)],
                HelperRet::F128(dst),
            )
        }
        Opcode::FSqrt | Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc | Opcode::FRound => {
            let helper = match inst.op {
                Opcode::FSqrt => "sqrtf128",
                Opcode::FCeil => "ceilf128",
                Opcode::FFloor => "floorf128",
                Opcode::FTrunc => "truncf128",
                Opcode::FRound => "roundf128",
                _ => unreachable!(),
            };
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let dst = ctx.val_reg(inst.result)?;
            emit_tf_call(ctx, helper, &[HelperArg::F128(a)], HelperRet::F128(dst))
        }
        Opcode::Fma => {
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let b = ctx.val_reg(ValueId::new(ops[1]))?;
            let c = ctx.val_reg(ValueId::new(ops[2]))?;
            let dst = ctx.val_reg(inst.result)?;
            emit_tf_call(
                ctx,
                "fmaf128",
                &[HelperArg::F128(a), HelperArg::F128(b), HelperArg::F128(c)],
                HelperRet::F128(dst),
            )
        }
        Opcode::FCmp => lower_f128_fcmp(ctx, inst),
        Opcode::FPExt => {
            let src_v = ValueId::new(ops[0]);
            let src = ctx.val_reg(src_v)?;
            let dst = ctx.val_reg(inst.result)?;
            let (helper, arg) = match ctx.val_ty(src_v) {
                TypeId::F16 => ("__extendhftf2", HelperArg::F16(src)),
                TypeId::F32 => ("__extendsftf2", HelperArg::F32(src)),
                TypeId::F64 => ("__extenddftf2", HelperArg::F64(src)),
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "fpext {other} -> f128"
                    )));
                }
            };
            emit_tf_call(ctx, helper, &[arg], HelperRet::F128(dst))
        }
        Opcode::FPTrunc => {
            let src = ctx.val_reg(ValueId::new(ops[0]))?;
            let dst = ctx.val_reg(inst.result)?;
            let (helper, ret) = match ctx.result_ty(inst) {
                TypeId::F16 => ("__trunctfhf2", HelperRet::F16(dst)),
                TypeId::F32 => ("__trunctfsf2", HelperRet::F32(dst)),
                TypeId::F64 => ("__trunctfdf2", HelperRet::F64(dst)),
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "fptrunc f128 -> {other}"
                    )));
                }
            };
            emit_tf_call(ctx, helper, &[HelperArg::F128(src)], ret)
        }
        Opcode::SIToFP | Opcode::UIToFP => lower_int_to_f128(ctx, inst),
        Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
            lower_f128_to_int(ctx, inst)
        }
        other => Err(CodegenError::unsupported(&format!("f128 {}", other.as_str()))),
    }
}

fn lower_f128_fcmp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let a = ctx.val_reg(ValueId::new(ops[0]))?;
    let b = ctx.val_reg(ValueId::new(ops[1]))?;
    let dst = ctx.val_reg(inst.result)?;
    let pred = FCmpPred::from_u16(inst.aux).unwrap_or(FCmpPred::Oeq);

    // libgcc / compiler-rt TF compare contracts:
    //   __eqtf2: 0 iff a == b (ordered)
    //   __netf2: != 0 iff a != b (unordered or unequal) -> Une
    //   __lttf2: < 0 iff a < b (ordered) -> Olt
    //   __letf2: <= 0 iff a <= b (ordered) -> Ole
    //   __gttf2: > 0 iff a > b (ordered) -> Ogt
    //   __getf2: >= 0 iff a >= b (ordered) -> Oge
    //   __unordtf2: != 0 iff unordered (either NaN) -> Uno; == 0 -> Ord
    let (single_helper, single_cc) = match pred {
        FCmpPred::Oeq => (Some("__eqtf2"), Cc::E),
        FCmpPred::Une => (Some("__netf2"), Cc::Ne),
        FCmpPred::Olt => (Some("__lttf2"), Cc::L),
        FCmpPred::Ole => (Some("__letf2"), Cc::Le),
        FCmpPred::Ogt => (Some("__gttf2"), Cc::G),
        FCmpPred::Oge => (Some("__getf2"), Cc::Ge),
        FCmpPred::Ord => (Some("__unordtf2"), Cc::E),
        FCmpPred::Uno => (Some("__unordtf2"), Cc::Ne),
        // Negated complements (`!Oge == Ult`, `!Ogt == Ule`, `!Ole == Ugt`, `!Olt == Uge`)
        FCmpPred::Ult => (Some("__getf2"), Cc::L),
        FCmpPred::Ule => (Some("__gttf2"), Cc::Le),
        FCmpPred::Ugt => (Some("__letf2"), Cc::G),
        FCmpPred::Uge => (Some("__lttf2"), Cc::Ge),
        FCmpPred::One | FCmpPred::Ueq => (None, Cc::E),
    };

    if let Some(helper) = single_helper {
        let cmp_res = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_tf_call(
            ctx,
            helper,
            &[HelperArg::F128(a), HelperArg::F128(b)],
            HelperRet::Gpr32(cmp_res),
        )?;
        ctx.vcode
            .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(cmp_res)]);
        ctx.vcode
            .push_inst(MKind::SetCc { cc: single_cc }, &[def_any(dst)]);
        return Ok(());
    }

    // `One` = `Ord && (__eqtf2 != 0)`; `Ueq` = `Uno || (__eqtf2 == 0)`.
    let unord_res = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_tf_call(
        ctx,
        "__unordtf2",
        &[HelperArg::F128(a), HelperArg::F128(b)],
        HelperRet::Gpr32(unord_res),
    )?;
    let eq_res = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_tf_call(
        ctx,
        "__eqtf2",
        &[HelperArg::F128(a), HelperArg::F128(b)],
        HelperRet::Gpr32(eq_res),
    )?;
    let b1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let b2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let (cc1, cc2, op) = if pred == FCmpPred::One {
        (Cc::E, Cc::Ne, crate::vcode::AluOp::And)
    } else {
        (Cc::Ne, Cc::E, crate::vcode::AluOp::Or)
    };
    ctx.vcode
        .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(unord_res)]);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc1 }, &[def_any(b1)]);
    ctx.vcode
        .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(eq_res)]);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc2 }, &[def_any(b2)]);
    ctx.vcode.push_inst(
        MKind::AluRR {
            op,
            size: GprSize::B32,
        },
        &[use_any(b1), use_any(b2), def_tied(dst, 0)],
    );
    Ok(())
}

fn lower_int_to_f128(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let src_ty = ctx.val_ty(src_v);
    let dst = ctx.val_reg(inst.result)?;
    let signed = inst.op == Opcode::SIToFP;

    if src_ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let helper = if signed { "__floattitf" } else { "__floatuntitf" };
        return emit_tf_call(ctx, helper, &[HelperArg::I128(lo, hi)], HelperRet::F128(dst));
    }

    let raw = ctx.val_reg(src_v)?;
    let (helper, arg_v) = match src_ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 => {
            let ext = ctx.vcode.new_vreg(RegClass::Gpr64);
            let from_size = match src_ty {
                TypeId::I1 | TypeId::I8 => GprSize::B8,
                _ => GprSize::B16,
            };
            ctx.vcode.push_inst(
                MKind::MovExtend {
                    src_size: from_size,
                    dst_size: GprSize::B32,
                    signed,
                },
                &[use_any(raw), def_any(ext)],
            );
            (if signed { "__floatsitf" } else { "__floatunsitf" }, ext)
        }
        TypeId::I32 => (if signed { "__floatsitf" } else { "__floatunsitf" }, raw),
        TypeId::I64 => (if signed { "__floatditf" } else { "__floatunditf" }, raw),
        other => return Err(CodegenError::unsupported(&format!("int_to_f128 from {other}"))),
    };
    emit_tf_call(ctx, helper, &[HelperArg::Gpr(arg_v)], HelperRet::F128(dst))
}

/// Returns the exact IEEE-754 binary128 bit pattern for `(-1)^neg * 2^exp`.
const fn f128_pow2_bits(neg: bool, exp: u32) -> u128 {
    let sign = if neg { 1u128 << 127 } else { 0 };
    sign | (((16383u32 + exp) as u128) << 112)
}

/// Returns the exact IEEE-754 binary128 bit pattern for `2^n - 1` (`1 <= n <= 113`).
const fn f128_pow2_minus_one_bits(n: u32) -> u128 {
    let lead = n - 1;
    let frac = if lead == 0 {
        0
    } else {
        ((1u128 << lead) - 1) << (112 - lead)
    };
    (((16383u32 + lead) as u128) << 112) | frac
}

#[derive(Copy, Clone)]
struct SatCmpFlags {
    le: VReg,
    ge: VReg,
    unord: VReg,
}

fn emit_f128_sat_clamp_gpr(
    ctx: &mut LowerCtx<'_>,
    raw: VReg,
    flags: SatCmpFlags,
    c_min: VReg,
    c_max: VReg,
    c_zero: VReg,
    dst: VReg,
) {
    let s1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(flags.le)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Le,
            size: GprSize::B64,
        },
        &[use_any(raw), use_any(c_min), def_tied(s1, 0)],
    );
    let s2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode
        .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(flags.ge)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ge,
            size: GprSize::B64,
        },
        &[use_any(s1), use_any(c_max), def_tied(s2, 0)],
    );
    ctx.vcode
        .push_inst(MKind::Cmp { size: GprSize::B32, imm: Some(0) }, &[use_any(flags.unord)]);
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ne,
            size: GprSize::B64,
        },
        &[use_any(s2), use_any(c_zero), def_tied(dst, 0)],
    );
}

fn lower_f128_to_int_sat(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    src: VReg,
    dst_ty: TypeId,
    signed: bool,
) -> Result<(), CodegenError> {
    let (min_f_bits, max_f_bits, min_i, max_i): (u128, u128, u128, u128) = match (dst_ty, signed) {
        (TypeId::I1, true) => (
            f128_pow2_bits(true, 0),  // -1.0
            0,                        //  0.0
            (-1i64) as u64 as u128,
            0,
        ),
        (TypeId::I1, false) => (0, f128_pow2_bits(false, 0), 0, 1),
        (TypeId::I8, true) => (
            f128_pow2_bits(true, 7),         // -128.0
            f128_pow2_minus_one_bits(7),     //  127.0
            (-128i64) as u64 as u128,
            127,
        ),
        (TypeId::I8, false) => (0, f128_pow2_minus_one_bits(8), 0, 255),
        (TypeId::I16, true) => (
            f128_pow2_bits(true, 15),        // -32768.0
            f128_pow2_minus_one_bits(15),    //  32767.0
            (-32768i64) as u64 as u128,
            32767,
        ),
        (TypeId::I16, false) => (0, f128_pow2_minus_one_bits(16), 0, 65535),
        (TypeId::I32, true) => (
            f128_pow2_bits(true, 31),        // -2^31
            f128_pow2_bits(false, 31),       //  2^31
            i64::from(i32::MIN) as u64 as u128,
            i32::MAX as u64 as u128,
        ),
        (TypeId::I32, false) => (0, f128_pow2_bits(false, 32), 0, u64::from(u32::MAX) as u128),
        (TypeId::I64, true) => (
            f128_pow2_bits(true, 63),        // -2^63
            f128_pow2_bits(false, 63),       //  2^63
            i64::MIN as u64 as u128,
            i64::MAX as u64 as u128,
        ),
        (TypeId::I64, false) => (0, f128_pow2_bits(false, 64), 0, u64::MAX as u128),
        (TypeId::I128, true) => (
            f128_pow2_bits(true, 127),       // -2^127
            f128_pow2_bits(false, 127),      //  2^127
            i128::MIN as u128,
            i128::MAX as u128,
        ),
        (TypeId::I128, false) => (0, f128_pow2_bits(false, 128), 0, u128::MAX),
        _ => return Err(CodegenError::unsupported(&format!("f128_to_int_sat to {dst_ty}"))),
    };

    let min_f = ctx.vcode.new_vreg(RegClass::Vec128);
    let max_f = ctx.vcode.new_vreg(RegClass::Vec128);
    emit_f128_const_bits(ctx, min_f_bits, min_f);
    emit_f128_const_bits(ctx, max_f_bits, max_f);

    if dst_ty == TypeId::I128 {
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let raw_lo = ctx.vcode.new_vreg(RegClass::Gpr64);
        let raw_hi = ctx.vcode.new_vreg(RegClass::Gpr64);
        let helper = if signed { "__fixtfti" } else { "__fixunstfti" };
        emit_tf_call(ctx, helper, &[HelperArg::F128(src)], HelperRet::I128(raw_lo, raw_hi))?;
        let le_res = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_tf_call(
            ctx,
            "__letf2",
            &[HelperArg::F128(src), HelperArg::F128(min_f)],
            HelperRet::Gpr32(le_res),
        )?;
        let ge_res = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_tf_call(
            ctx,
            "__getf2",
            &[HelperArg::F128(src), HelperArg::F128(max_f)],
            HelperRet::Gpr32(ge_res),
        )?;
        let unord_res = ctx.vcode.new_vreg(RegClass::Gpr64);
        emit_tf_call(
            ctx,
            "__unordtf2",
            &[HelperArg::F128(src), HelperArg::F128(src)],
            HelperRet::Gpr32(unord_res),
        )?;
        // Materialize all clamp constants before `Cmp`+`CmovCc` since `MovImm(0)` clobbers flags.
        let c_min_lo = ctx.materialize_const(GprSize::B64, min_i as u64);
        let c_min_hi = ctx.materialize_const(GprSize::B64, (min_i >> 64) as u64);
        let c_max_lo = ctx.materialize_const(GprSize::B64, max_i as u64);
        let c_max_hi = ctx.materialize_const(GprSize::B64, (max_i >> 64) as u64);
        let c_zero = ctx.materialize_const(GprSize::B64, 0);
        let flags = SatCmpFlags { le: le_res, ge: ge_res, unord: unord_res };
        emit_f128_sat_clamp_gpr(ctx, raw_lo, flags, c_min_lo, c_max_lo, c_zero, dlo);
        emit_f128_sat_clamp_gpr(ctx, raw_hi, flags, c_min_hi, c_max_hi, c_zero, dhi);
        return Ok(());
    }

    let dst = ctx.val_reg(inst.result)?;
    let raw = ctx.vcode.new_vreg(RegClass::Gpr64);
    let (helper, ret) = match dst_ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => (
            if signed { "__fixtfsi" } else { "__fixunstfsi" },
            HelperRet::Gpr32(raw),
        ),
        TypeId::I64 => (
            if signed { "__fixtfdi" } else { "__fixunstfdi" },
            HelperRet::Gpr64(raw),
        ),
        _ => unreachable!(),
    };
    emit_tf_call(ctx, helper, &[HelperArg::F128(src)], ret)?;
    let le_res = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_tf_call(
        ctx,
        "__letf2",
        &[HelperArg::F128(src), HelperArg::F128(min_f)],
        HelperRet::Gpr32(le_res),
    )?;
    let ge_res = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_tf_call(
        ctx,
        "__getf2",
        &[HelperArg::F128(src), HelperArg::F128(max_f)],
        HelperRet::Gpr32(ge_res),
    )?;
    let unord_res = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_tf_call(
        ctx,
        "__unordtf2",
        &[HelperArg::F128(src), HelperArg::F128(src)],
        HelperRet::Gpr32(unord_res),
    )?;
    let c_min = ctx.materialize_const(GprSize::B64, min_i as u64);
    let c_max = ctx.materialize_const(GprSize::B64, max_i as u64);
    let c_zero = ctx.materialize_const(GprSize::B64, 0);
    let flags = SatCmpFlags { le: le_res, ge: ge_res, unord: unord_res };
    emit_f128_sat_clamp_gpr(ctx, raw, flags, c_min, c_max, c_zero, dst);
    Ok(())
}

fn lower_f128_to_int(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src = ctx.val_reg(ValueId::new(ctx.func.inst_raw_operands(&inst)[0]))?;
    let dst_ty = ctx.result_ty(inst);
    let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
    if matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat) {
        return lower_f128_to_int_sat(ctx, inst, src, dst_ty, signed);
    }

    if dst_ty == TypeId::I128 {
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        let helper = if signed { "__fixtfti" } else { "__fixunstfti" };
        return emit_tf_call(ctx, helper, &[HelperArg::F128(src)], HelperRet::I128(dlo, dhi));
    }

    let dst = ctx.val_reg(inst.result)?;
    let (helper, ret) = match dst_ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => (
            if signed { "__fixtfsi" } else { "__fixunstfsi" },
            HelperRet::Gpr32(dst),
        ),
        TypeId::I64 => (
            if signed { "__fixtfdi" } else { "__fixunstfdi" },
            HelperRet::Gpr64(dst),
        ),
        other => return Err(CodegenError::unsupported(&format!("f128_to_int to {other}"))),
    };
    emit_tf_call(ctx, helper, &[HelperArg::F128(src)], ret)
}

/// Helper used by `isel/scalar.rs` to lower `ScalarCvtKind::F16` load/store conversions if needed.
#[allow(dead_code)]
pub(super) fn _keep_scalar_cvt_import() -> ScalarCvtKind {
    ScalarCvtKind::XmmToGpr32
}
