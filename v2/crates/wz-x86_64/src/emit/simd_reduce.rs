//! Horizontal vector reduction emission and AVX2/VEX SIMD emission tests.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_reduce(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecReduceOp,
    width: VecWidth,
    lane: LaneType,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (t1, _) = vec_op(alloc, inst_id, 2)?;
    let is_minmax = matches!(
        op,
        VecReduceOp::Min | VecReduceOp::Max | VecReduceOp::UMin | VecReduceOp::UMax
    );

    // Pure-FP horizontal sum for `V128_F64` and `V256_F64` (`vshufpd + vaddsd` / `shufpd + addsd`),
    // avoiding INT<->FP domain-crossing penalties from `vmovdqa`/`vpshufd 0xEE` + `vaddpd` + `vmovdqa`.
    if op == VecReduceOp::Add
        && lane == LaneType::F64
        && matches!(width, VecWidth::V128 | VecWidth::V256)
        && src.enc() < 16
    {
        let (dst, _) = vec_op(alloc, inst_id, 1)?;
        if dst.enc() < 16 {
            match width {
                VecWidth::V128 => {
                    if f.supports_avx() {
                        asm.vshufpd(VecWidth::V128, VEC_SCRATCH, src, VecRm::Reg(src), 1)?;
                        asm.vaddsd(dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else {
                        asm.movaps_rm(VEC_SCRATCH, VecRm::Reg(src))?;
                        asm.shufpd(VEC_SCRATCH, VecRm::Reg(src), 1)?;
                        if dst != src {
                            asm.movaps_rm(dst, VecRm::Reg(src))?;
                        }
                        asm.addsd(dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    return Ok(());
                }
                VecWidth::V256 => {
                    asm.vextractf128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                    asm.vaddpd(VecWidth::V128, t1, src, VecRm::Reg(VEC_SCRATCH))?;
                    asm.vshufpd(VecWidth::V128, VEC_SCRATCH, t1, VecRm::Reg(t1), 1)?;
                    asm.vaddsd(dst, t1, VecRm::Reg(VEC_SCRATCH))?;
                    return Ok(());
                }
                VecWidth::V512 => {}
            }
        }
    }

    // Universal GPR-fold path for `I64` min/max (all widths) and baseline SSE2 `I32` min/max (`!sse41`).
    if is_minmax && (lane == LaneType::I64 || (lane == LaneType::I32 && !f.sse41)) {
        let dst = gpr_op(alloc, inst_id, 1)?;
        let n_quarters: u8 = match width {
            VecWidth::V128 => 1,
            VecWidth::V256 => 2,
            VecWidth::V512 => 4,
        };
        let lanes_per_q: u8 = if lane == LaneType::I64 { 2 } else { 4 };
        let cmp_sz = if lane == LaneType::I64 {
            GprSize::B64
        } else {
            GprSize::B32
        };
        let cmov_cc = match op {
            VecReduceOp::Min => Cc::G,
            VecReduceOp::Max => Cc::L,
            VecReduceOp::UMin => Cc::A,
            VecReduceOp::UMax => Cc::B,
            _ => unreachable!(),
        };
        for q in 0..n_quarters {
            let q_reg = match width {
                VecWidth::V128 => {
                    if src.enc() >= 16 {
                        emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
                        VEC_SCRATCH
                    } else {
                        src
                    }
                }
                VecWidth::V256 => {
                    if src.enc() >= 16 {
                        asm.evex_vextracti32x4(
                            EvexConfig::new(VecWidth::V256),
                            VecRm::Reg(VEC_SCRATCH),
                            src,
                            q,
                        )?;
                        VEC_SCRATCH
                    } else if q == 0 {
                        src
                    } else if f.supports_avx2() {
                        asm.vextracti128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                        VEC_SCRATCH
                    } else {
                        asm.vextractf128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                        VEC_SCRATCH
                    }
                }
                VecWidth::V512 => {
                    asm.evex_vextracti32x4(
                        EvexConfig::new(VecWidth::V512),
                        VecRm::Reg(VEC_SCRATCH),
                        src,
                        q,
                    )?;
                    VEC_SCRATCH
                }
            };
            for sub in 0..lanes_per_q {
                let target = if q == 0 && sub == 0 {
                    dst
                } else {
                    SCRATCH_GPR_EMIT
                };
                if lane == LaneType::I64 {
                    if sub == 0 {
                        asm.movq_from_xmm_vex(GprRm::Reg(target), q_reg, f.supports_avx())?;
                    } else if f.sse41 {
                        asm.pextrq_vex(GprRm::Reg(target), q_reg, 1, f.supports_avx())?;
                    } else {
                        asm.pshufd_vex(t1, VecRm::Reg(q_reg), 0xEE, f.supports_avx())?;
                        asm.movq_from_xmm_vex(GprRm::Reg(target), t1, f.supports_avx())?;
                    }
                } else if sub == 0 {
                    asm.movd_from_xmm_vex(GprRm::Reg(target), q_reg, f.supports_avx())?;
                } else if f.sse41 {
                    asm.pextrd_vex(GprRm::Reg(target), q_reg, sub, f.supports_avx())?;
                } else {
                    asm.pshufd_vex(t1, VecRm::Reg(q_reg), sub, f.supports_avx())?;
                    asm.movd_from_xmm_vex(GprRm::Reg(target), t1, f.supports_avx())?;
                }
                if !(q == 0 && sub == 0) {
                    asm.alu_rr(EncAluOp::Cmp, cmp_sz, dst, SCRATCH_GPR_EMIT)?;
                    asm.cmovcc(cmov_cc, cmp_sz, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
                }
            }
        }
        return Ok(());
    }

    // Baseline SSE2 sign-bias trick: signed `i8` min/max via `pminub`/`pmaxub`,
    // unsigned `i16` min/max via `pminsw`/`pmaxsw`.
    let sse2_bias: Option<u64> = if !f.sse41 {
        match (op, lane) {
            (VecReduceOp::Min | VecReduceOp::Max, LaneType::I8) => Some(0x80),
            (VecReduceOp::UMin | VecReduceOp::UMax, LaneType::I16) => Some(0x8000),
            _ => None,
        }
    } else {
        None
    };

    let use_vex = f.supports_avx() && (!is_minmax || f.sse41);
    let apply_pair =
        |asm: &mut Assembler, dst_r: VecReg, rhs_r: VecReg| -> Result<(), CodegenError> {
            let rm = VecRm::Reg(rhs_r);
            if use_vex {
                match (op, lane) {
                    (VecReduceOp::Add, LaneType::I8) => asm.vpaddb(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I16) => asm.vpaddw(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I32) => asm.vpaddd(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I64) => asm.vpaddq(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::F32) => asm.vaddps(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::F64) => asm.vaddpd(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::And, _) => asm.vpand(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Or, _) => asm.vpor(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Xor, _) => asm.vpxor(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I8) => asm.vpminsb(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I16) => asm.vpminsw(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I32) => asm.vpminsd(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I8) => asm.vpmaxsb(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I16) => asm.vpmaxsw(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I32) => asm.vpmaxsd(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I8) => asm.vpminub(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I16) => asm.vpminuw(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I32) => asm.vpminud(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I8) => asm.vpmaxub(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I16) => asm.vpmaxuw(VecWidth::V128, dst_r, dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I32) => asm.vpmaxud(VecWidth::V128, dst_r, dst_r, rm)?,
                    _ => return Err(CodegenError::unsupported("VecReduce op/lane")),
                }
            } else {
                match (op, lane) {
                    (VecReduceOp::Add, LaneType::I8) => asm.paddb(dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I16) => asm.paddw(dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I32) => asm.paddd(dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::I64) => asm.paddq(dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::F32) => asm.addps(dst_r, rm)?,
                    (VecReduceOp::Add, LaneType::F64) => asm.addpd(dst_r, rm)?,
                    (VecReduceOp::And, _) => asm.pand(dst_r, rm)?,
                    (VecReduceOp::Or, _) => asm.por(dst_r, rm)?,
                    (VecReduceOp::Xor, _) => asm.pxor(dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I8) if f.sse41 => asm.pminsb(dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I8) => asm.pminub(dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I16) => asm.pminsw(dst_r, rm)?,
                    (VecReduceOp::Min, LaneType::I32) if f.sse41 => asm.pminsd(dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I8) if f.sse41 => asm.pmaxsb(dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I8) => asm.pmaxub(dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I16) => asm.pmaxsw(dst_r, rm)?,
                    (VecReduceOp::Max, LaneType::I32) if f.sse41 => asm.pmaxsd(dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I8) => asm.pminub(dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I16) if f.sse41 => asm.pminuw(dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I16) => asm.pminsw(dst_r, rm)?,
                    (VecReduceOp::UMin, LaneType::I32) if f.sse41 => asm.pminud(dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I8) => asm.pmaxub(dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I16) if f.sse41 => asm.pmaxuw(dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I16) => asm.pmaxsw(dst_r, rm)?,
                    (VecReduceOp::UMax, LaneType::I32) if f.sse41 => asm.pmaxud(dst_r, rm)?,
                    _ => return Err(CodegenError::unsupported("VecReduce op/lane")),
                }
            }
            Ok(())
        };

    // Step 1: Collapse `V512` / `V256` / `V128` into `t1` (`xmm0..14`).
    match width {
        VecWidth::V128 => {
            emit_vec_mov(asm, VecWidth::V128, t1, src, f)?;
        }
        VecWidth::V256 => {
            if src.enc() >= 16 {
                let evex = EvexConfig::new(VecWidth::V256);
                asm.evex_vextracti32x4(evex, VecRm::Reg(t1), src, 0)?;
                asm.evex_vextracti32x4(evex, VecRm::Reg(VEC_SCRATCH), src, 1)?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, t1, src, f)?;
                if lane.is_float() || !f.supports_avx2() {
                    asm.vextractf128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                } else {
                    asm.vextracti128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                }
            }
            apply_pair(asm, t1, VEC_SCRATCH)?;
        }
        VecWidth::V512 => {
            let evex = EvexConfig::new(VecWidth::V512);
            asm.evex_vextracti32x4(evex, VecRm::Reg(t1), src, 0)?;
            for q in 1..4u8 {
                asm.evex_vextracti32x4(evex, VecRm::Reg(VEC_SCRATCH), src, q)?;
                apply_pair(asm, t1, VEC_SCRATCH)?;
            }
        }
    }

    if let Some(bias_val) = sse2_bias {
        let lbl = asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, lane, bias_val));
        asm.pxor(t1, VecRm::Mem(Mem::rip_label(lbl)))?;
    }

    // SSE4.1 `phminposuw` computes the unsigned minimum of all 8×u16 lanes in one instruction.
    if op == VecReduceOp::UMin && lane == LaneType::I16 && f.sse41 {
        asm.phminposuw_vex(t1, VecRm::Reg(t1), f.supports_avx())?;
        let dst = gpr_op(alloc, inst_id, 1)?;
        asm.pextrw_vex(GprRm::Reg(dst), t1, 0, f.supports_avx())?;
        return Ok(());
    }

    // Step 2: 128-bit horizontal tree reduction inside `t1` (using `VEC_SCRATCH` as shift temp).
    // 16B -> 8B
    if use_vex {
        asm.vpshufd(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(t1), 0xEE)?;
    } else {
        asm.pshufd(VEC_SCRATCH, VecRm::Reg(t1), 0xEE)?;
    }
    apply_pair(asm, t1, VEC_SCRATCH)?;

    match lane {
        LaneType::I64 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            asm.movq_from_xmm_vex(GprRm::Reg(dst), t1, f.supports_avx())?;
            return Ok(());
        }
        LaneType::F64 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            emit_vec_mov(asm, VecWidth::V128, dst, t1, f)?;
            return Ok(());
        }
        _ => {}
    }

    // 8B -> 4B
    if use_vex {
        asm.vpshufd(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(t1), 0x01)?;
    } else {
        asm.pshufd(VEC_SCRATCH, VecRm::Reg(t1), 0x01)?;
    }
    apply_pair(asm, t1, VEC_SCRATCH)?;

    match lane {
        LaneType::I32 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            asm.movd_from_xmm_vex(GprRm::Reg(dst), t1, f.supports_avx())?;
            return Ok(());
        }
        LaneType::F32 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            emit_vec_mov(asm, VecWidth::V128, dst, t1, f)?;
            return Ok(());
        }
        _ => {}
    }

    // 4B -> 2B
    if use_vex {
        asm.vpshuflw(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(t1), 0x01)?;
    } else {
        asm.pshuflw(VEC_SCRATCH, VecRm::Reg(t1), 0x01)?;
    }
    apply_pair(asm, t1, VEC_SCRATCH)?;

    if lane == LaneType::I16 {
        let dst = gpr_op(alloc, inst_id, 1)?;
        asm.pextrw_vex(GprRm::Reg(dst), t1, 0, f.supports_avx())?;
        if sse2_bias.is_some() {
            asm.alu_ri(EncAluOp::Xor, GprSize::B32, GprRm::Reg(dst), 0x8000)?;
        }
        return Ok(());
    }

    if lane == LaneType::I8 {
        // 2B -> 1B in GPR (`dst = byte0`, `SCRATCH_GPR_EMIT = byte1`).
        let dst = gpr_op(alloc, inst_id, 1)?;
        asm.pextrw_vex(GprRm::Reg(dst), t1, 0, f.supports_avx())?;
        asm.mov_rr(GprSize::B32, SCRATCH_GPR_EMIT, dst)?;
        asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 8)?;
        match op {
            VecReduceOp::Add => {
                asm.alu_rr(EncAluOp::Add, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
            }
            VecReduceOp::And => {
                asm.alu_rr(EncAluOp::And, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
            }
            VecReduceOp::Or => {
                asm.alu_rr(EncAluOp::Or, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
            }
            VecReduceOp::Xor => {
                asm.alu_rr(EncAluOp::Xor, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
            }
            VecReduceOp::UMin | VecReduceOp::UMax => {
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
                asm.alu_rr(EncAluOp::Cmp, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                let cc = if op == VecReduceOp::UMin { Cc::A } else { Cc::B };
                asm.cmovcc(cc, GprSize::B32, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
            }
            VecReduceOp::Min | VecReduceOp::Max => {
                if sse2_bias.is_some() {
                    asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
                    asm.alu_rr(EncAluOp::Cmp, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                    let cc = if op == VecReduceOp::Min { Cc::A } else { Cc::B };
                    asm.cmovcc(cc, GprSize::B32, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
                    asm.alu_ri(EncAluOp::Xor, GprSize::B32, GprRm::Reg(dst), 0x80)?;
                } else {
                    asm.movsx(GprSize::B32, dst, GprSize::B8, GprRm::Reg(dst))?;
                    asm.movsx(
                        GprSize::B32,
                        SCRATCH_GPR_EMIT,
                        GprSize::B8,
                        GprRm::Reg(SCRATCH_GPR_EMIT),
                    )?;
                    asm.alu_rr(EncAluOp::Cmp, GprSize::B32, dst, SCRATCH_GPR_EMIT)?;
                    let cc = if op == VecReduceOp::Min { Cc::G } else { Cc::L };
                    asm.cmovcc(cc, GprSize::B32, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
                    asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
                }
            }
        }
        return Ok(());
    }

    Err(CodegenError::unsupported("VecReduce lane"))
}

#[cfg(test)]
mod vec_maddwd_tests {
    use wz_ir::{
        FunctionMeta, ICmpPred, Module, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
    };
    use wz_regalloc::{AllocOutput, RegallocOptions};
    use wz_target::{CallingConv, CpuFeatures, TargetSpec, X86_64Features};

    use crate::abi::AbiKind;
    use crate::enc::regs::SymRef;
    use crate::frame::FrameLayout;
    use crate::isel::lower_function;
    use crate::vec_legalize;
    use crate::{ModuleCtx, ModuleInfo, compile_module};

    use super::super::super::{EmitConfig, emit_function};

    /// Counts occurrences of a VEX-encoded instruction matching `(map, pp, l_bit, opcode)`
    /// in a raw x86-64 machine-code buffer.
    ///
    /// - 2-byte VEX (`C5`, implied `map=1 (0F)`): byte1 = `[~R | ~vvvv(4) | L | pp(2)]`, byte2 = `opcode`.
    /// - 3-byte VEX (`C4`): byte1 = `[~R | ~X | ~B | map(5)]`, byte2 = `[W | ~vvvv(4) | L | pp(2)]`, byte3 = `opcode`.
    fn count_vex_opcode(bytes: &[u8], map: u8, pp: u8, l_bit: u8, opcode: u8) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if map == 1 && bytes[i] == 0xC5 && i + 2 < bytes.len() {
                let b1 = bytes[i + 1];
                let l = (b1 >> 2) & 1;
                let p = b1 & 3;
                if l == l_bit && p == pp && bytes[i + 2] == opcode {
                    count += 1;
                }
            } else if bytes[i] == 0xC4 && i + 3 < bytes.len() {
                let m = bytes[i + 1] & 0x1F;
                let b2 = bytes[i + 2];
                let l = (b2 >> 2) & 1;
                let p = b2 & 3;
                if m == map && l == l_bit && p == pp && bytes[i + 3] == opcode {
                    count += 1;
                }
            }
            i += 1;
        }
        count
    }

    /// Counts occurrences of an SSE2 `66 0F <op>` (with optional REX byte between `66` and `0F`).
    fn count_sse2_66_0f(bytes: &[u8], opcode: u8) -> usize {
        let mut count = 0usize;
        for i in 0..bytes.len() {
            if bytes[i] != 0x66 {
                continue;
            }
            if (i + 2 < bytes.len() && bytes[i + 1] == 0x0F && bytes[i + 2] == opcode)
                || (i + 3 < bytes.len()
                    && (bytes[i + 1] & 0xF0) == 0x40
                    && bytes[i + 2] == 0x0F
                    && bytes[i + 3] == opcode)
            {
                count += 1;
            }
        }
        count
    }

    fn compile_and_inspect(module: &Module, func_idx: usize) -> (Vec<u8>, usize) {
        let func_syms: Vec<SymRef> = (0..module.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let first_free = func_syms.len() as u32;
        let mi = ModuleInfo::new(module, func_syms, Vec::new(), Vec::new(), first_free);
        let f = &module.functions[func_idx];
        let mut owned = None;
        if let CpuFeatures::X86_64(feats) = f.meta.target_features
            && vec_legalize::needs_legalization(f, feats)
        {
            let mut cloned = f.clone();
            vec_legalize::legalize_wide_vectors(&mut cloned, feats)
                .expect("vec_legalize must succeed");
            owned = Some(cloned);
        }
        let eff_f = owned.as_ref().unwrap_or(f);
        let lowered = lower_function(&mi, eff_f).expect("lower_function must succeed");
        let env = match lowered.abi {
            AbiKind::Win64 => crate::regs::win64_env(lowered.features, lowered.force_fp),
            AbiKind::SysV64 => crate::regs::sysv64_env(lowered.features, lowered.force_fp),
        };
        let ra_opts = RegallocOptions {
            verify: true,
            ..RegallocOptions::default()
        };
        let mut alloc = AllocOutput::default();
        wz_regalloc::allocate_into(&lowered.vcode, &env, &ra_opts, &mut alloc)
            .expect("regalloc must succeed");
        let spill_slots = alloc.spill_slots.slots.len();
        let frame = FrameLayout::compute(
            lowered.abi,
            &eff_f.slots,
            &alloc.spill_slots,
            alloc.clobbered_callee_saved,
            lowered.has_calls,
            lowered.max_out_stack,
            lowered.force_fp,
            true,
        );
        let format = module.target.object_format();
        let chkstk_sym = if format == wz_target::ObjectFormat::Coff && frame.needs_chkstk {
            Some(mi.chkstk_sym())
        } else {
            None
        };
        let emit_cfg = EmitConfig {
            format,
            pic: true,
            features: lowered.features,
            patchable_min_prefix: 0,
            chkstk_sym,
            returns_wide_avx: lowered.returns_wide_avx,
            emit_debug: false,
            opt_size: false,
            external_const_pool: false,
        };
        let emitted =
            emit_function(&lowered.vcode, &alloc, &frame, &emit_cfg).expect("emit must succeed");
        (emitted.bytes, spill_slots)
    }

    #[test]
    fn vec_maddwd_sse2_v128_2op_and_3op() {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::baseline());
        let mut mb = ModuleBuilder::new(target);

        let f_2op = mb.declare_function_with_meta(
            "sdot_i16_v128_2op",
            Signature::new(
                vec![TypeId::V128_I16, TypeId::V128_I16],
                vec![TypeId::V128_I32],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_2op);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let d = fb.vec_sdot(None, a, b);
            fb.ret(&[d]);
            fb.finish();
        }

        let f_3op = mb.declare_function_with_meta(
            "sdot_i16_v128_3op",
            Signature::new(
                vec![TypeId::V128_I32, TypeId::V128_I16, TypeId::V128_I16],
                vec![TypeId::V128_I32],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_3op);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let acc = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let d = fb.vec_sdot(Some(acc), a, b);
            fb.ret(&[d]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("IR must verify");

        let (bytes_2op, spills_2op) = compile_and_inspect(&module, f_2op.index());
        assert_eq!(spills_2op, 0, "SSE2 2-op VecMaddWD must have zero spills");
        assert!(
            count_sse2_66_0f(&bytes_2op, 0xF5) >= 1,
            "SSE2 2-op VecMaddWD must emit `66 0F F5` (pmaddwd), got {bytes_2op:02X?}"
        );

        let (bytes_3op, spills_3op) = compile_and_inspect(&module, f_3op.index());
        assert_eq!(spills_3op, 0, "SSE2 3-op VecMaddWD must have zero spills");
        assert!(
            count_sse2_66_0f(&bytes_3op, 0xF5) >= 1,
            "SSE2 3-op VecMaddWD must emit `66 0F F5` (pmaddwd), got {bytes_3op:02X?}"
        );
        assert!(
            count_sse2_66_0f(&bytes_3op, 0xFE) >= 1,
            "SSE2 3-op VecMaddWD must emit `66 0F FE` (paddd), got {bytes_3op:02X?}"
        );
    }

    #[test]
    fn vec_maddwd_avx2_v256_2op_3op_and_fused_loop() {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let mut mb = ModuleBuilder::new(target);

        // 1. 2-op V256 VecSDot(I16 -> I32)
        let f_2op = mb.declare_function_with_meta(
            "sdot_i16_v256_2op",
            Signature::new(
                vec![TypeId::V256_I16, TypeId::V256_I16],
                vec![TypeId::V256_I32],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_2op);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let d = fb.vec_sdot(None, a, b);
            fb.ret(&[d]);
            fb.finish();
        }

        // 2. 3-op V256 VecSDot(I16 -> I32)
        let f_3op = mb.declare_function_with_meta(
            "sdot_i16_v256_3op",
            Signature::new(
                vec![TypeId::V256_I32, TypeId::V256_I16, TypeId::V256_I16],
                vec![TypeId::V256_I32],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_3op);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let acc = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let d = fb.vec_sdot(Some(acc), a, b);
            fb.ret(&[d]);
            fb.finish();
        }

        // 3. Full mini fused V256(I16) loop:
        //    vmovdqu load -> vpaddw -> vmovdqu store -> clamp(vpmaxsw/vpminsw) ->
        //    vpmullw -> vpmaddwd + vpaddd (3-op VecSDot) -> VecReduceAdd(V256(I32)).
        let f_loop = mb.declare_function_with_meta(
            "fused_v256_i16_loop",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_loop);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let p_a = fb.param(0);
            let p_b = fb.param(1);
            let p_w = fb.param(2);
            let n = fb.param(3);
            let zero_i64 = fb.const_int(TypeId::I64, 0);
            let step_bytes = fb.const_int(TypeId::I64, 32);
            let zero_i16 = fb.const_int(TypeId::I16, 0);
            let max_i16 = fb.const_int(TypeId::I16, 255);
            let lo_vec = fb.vec_splat(zero_i16, TypeId::V256_I16);
            let hi_vec = fb.vec_splat(max_i16, TypeId::V256_I16);
            let init_acc = fb.const_zero(TypeId::V256_I32);
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (phi_off_id, off) = fb.phi(TypeId::I64, &[(entry, zero_i64)]);
            let (phi_acc_id, acc) = fb.phi(TypeId::V256_I32, &[(entry, init_acc)]);

            let pa_i = fb.ptr_offset(p_a, off);
            let pb_i = fb.ptr_offset(p_b, off);
            let pw_i = fb.ptr_offset(p_w, off);
            let va = fb.load(pa_i, TypeId::V256_I16, 2);
            let vb = fb.load(pb_i, TypeId::V256_I16, 2);
            let vw = fb.load(pw_i, TypeId::V256_I16, 2);

            let sum = fb.add(va, vb);
            fb.store(pa_i, sum, 2);

            let gt_lo = fb.icmp(ICmpPred::Sgt, sum, lo_vec);
            let c_lo = fb.vec_select(gt_lo, sum, lo_vec, false);
            let lt_hi = fb.icmp(ICmpPred::Slt, c_lo, hi_vec);
            let clamped = fb.vec_select(lt_hi, c_lo, hi_vec, false);

            let sq = fb.mul(clamped, clamped);
            let next_acc = fb.vec_sdot(Some(acc), sq, vw);

            let next_off = fb.add(off, step_bytes);
            fb.add_phi_incoming(phi_off_id, loop_bb, next_off);
            fb.add_phi_incoming(phi_acc_id, loop_bb, next_acc);
            let cond = fb.icmp(ICmpPred::Ult, next_off, n);
            fb.branch(cond, loop_bb, exit_bb);

            fb.switch_to_block(exit_bb);
            let red = fb.vec_reduce(Opcode::VecReduceAdd, next_acc);
            fb.ret(&[red]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("IR must verify");

        // Must NOT trigger vec_legalize on AVX2.
        for fid in [f_2op, f_3op, f_loop] {
            assert!(
                !vec_legalize::needs_legalization(
                    &module.functions[fid.index()],
                    X86_64Features::x86_64_v3()
                ),
                "AVX2 V256 I16 VecSDot must not split in vec_legalize"
            );
        }

        let (bytes_2op, spills_2op) = compile_and_inspect(&module, f_2op.index());
        assert_eq!(spills_2op, 0, "AVX2 2-op VecMaddWD must have zero spills");
        assert!(
            count_vex_opcode(&bytes_2op, 1, 1, 1, 0xF5) >= 1,
            "AVX2 2-op must emit VEX.256.66.0F F5 (vpmaddwd), got {bytes_2op:02X?}"
        );

        let (bytes_3op, spills_3op) = compile_and_inspect(&module, f_3op.index());
        assert_eq!(spills_3op, 0, "AVX2 3-op VecMaddWD must have zero spills");
        assert!(
            count_vex_opcode(&bytes_3op, 1, 1, 1, 0xF5) >= 1,
            "AVX2 3-op must emit VEX.256.66.0F F5 (vpmaddwd), got {bytes_3op:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_3op, 1, 1, 1, 0xFE) >= 1,
            "AVX2 3-op must emit VEX.256.66.0F FE (vpaddd), got {bytes_3op:02X?}"
        );

        let (bytes_loop, spills_loop) = compile_and_inspect(&module, f_loop.index());
        assert_eq!(
            spills_loop, 0,
            "AVX2 fused V256(I16) loop must compile with ZERO register spills"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 2, 1, 0x6F) >= 1,
            "fused loop must emit vmovdqu load (VEX.256.F3.0F 6F), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 2, 1, 0x7F) >= 1,
            "fused loop must emit vmovdqu store (VEX.256.F3.0F 7F), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xFD) >= 1,
            "fused loop must emit vpaddw (VEX.256.66.0F FD), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xEE) >= 1,
            "fused loop must emit vpmaxsw (VEX.256.66.0F EE), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xEA) >= 1,
            "fused loop must emit vpminsw (VEX.256.66.0F EA), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xD5) >= 1,
            "fused loop must emit vpmullw (VEX.256.66.0F D5), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xF5) >= 1,
            "fused loop must emit vpmaddwd (VEX.256.66.0F F5), got {bytes_loop:02X?}"
        );
        assert!(
            count_vex_opcode(&bytes_loop, 1, 1, 1, 0xFE) >= 1,
            "fused loop must emit vpaddd (VEX.256.66.0F FE), got {bytes_loop:02X?}"
        );
    }

    #[test]
    fn vec_maddwd_v256_legalizes_cleanly_on_sse2_baseline() {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::baseline());
        let mut mb = ModuleBuilder::new(target);

        let f_leg = mb.declare_function_with_meta(
            "sdot_i16_v256_on_sse2",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(f_leg);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p_acc = fb.param(0);
            let p_a = fb.param(1);
            let p_b = fb.param(2);
            let p_out = fb.param(3);
            let acc = fb.load(p_acc, TypeId::V256_I32, 1);
            let a = fb.load(p_a, TypeId::V256_I16, 1);
            let b = fb.load(p_b, TypeId::V256_I16, 1);
            let d = fb.vec_sdot(Some(acc), a, b);
            fb.store(p_out, d, 1);
            fb.ret(&[]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("IR must verify");

        assert!(
            vec_legalize::needs_legalization(
                &module.functions[f_leg.index()],
                X86_64Features::baseline()
            ),
            "V256 VecSDot(I16) must trigger vec_legalize on baseline SSE2"
        );

        let func_syms: Vec<SymRef> = (0..module.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&module, &ctx)
            .expect("V256 VecSDot(I16) must legalize and compile cleanly on baseline SSE2");
        let bytes = &compiled.functions[f_leg.index()].bytes;
        assert!(
            count_sse2_66_0f(bytes, 0xF5) >= 2,
            "Legalized V256 VecSDot(I16) on SSE2 must emit two `66 0F F5` (pmaddwd), got {bytes:02X?}"
        );
        assert!(
            count_sse2_66_0f(bytes, 0xFE) >= 2,
            "Legalized V256 3-op VecSDot(I16) on SSE2 must emit two `66 0F FE` (paddd), got {bytes:02X?}"
        );
    }

    #[test]
    fn v128_f64_load_and_reduce_add_stay_in_fp_domain_on_avx2() {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function_with_meta(
            "f64_pair_sum",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::F64], CallingConv::Win64),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), TypeId::V128_F64, 8);
            let s = fb.vec_reduce(wz_ir::Opcode::VecReduceAdd, v);
            fb.ret(&[s]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("IR must verify");
        let func_syms: Vec<SymRef> = (0..module.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&module, &ctx).expect("compile_module");
        let bytes = &compiled.functions[fid.index()].bytes;
        // AVX `vmovups` uses VEX2 `C5 xx 10` (pp=00), `vshufpd` uses `C5/C4 ... C6 ... 01`,
        // `vaddsd` uses `C5/C4 ... 58`; must NOT contain `vmovdqu` (`F3 0F 6F` / `C5 FA 6F`)
        // or `vpshufd` (`C5 F9 70`).
        assert!(
            !bytes.windows(3).any(|w| w[0] == 0xC5 && (w[1] & 0x03) == 0x02 && w[2] == 0x6F),
            "V128_F64 load must emit vmovups, not vmovdqu: {bytes:02X?}"
        );
        assert!(
            !bytes.windows(3).any(|w| w[0] == 0xC5 && (w[1] & 0x03) == 0x01 && w[2] == 0x70),
            "V128_F64 VecReduceAdd must emit vshufpd + vaddsd, not vpshufd: {bytes:02X?}"
        );
    }
}
