//! Extended wide-SIMD (`V128` / `V256` / `V512`) machine-code emitters for `wz-x86_64`:
//! - Dynamic `VecSwizzle` (OOB -> 0) and fast in-lane nibble-LUT `SwizzleInLane16`
//! - Hardware IEEE-754 vector rounding (`Floor`/`Ceil`/`Trunc`/`Round`) via
//!   `roundps`/`roundpd`, `vroundps`/`vroundpd`, and `vrndscaleps`/`vrndscalepd`
//! - `ConcatHalves` (`vinserti128` / `vinsertf128` / `evex_vinserti64x4`)
//! - Full-matrix `VecPopcnt` and `VecLzcnt` across `I8`/`I16`/`I32`/`I64`,
//!   `V128`/`V256`/`V512`, and all x86-64 tiers (SSE2 baseline -> AVX-512)
//! - `I16` `VecMovemask`, `V512` `MSB_SELECT` `VecSelect`, SSE2 `I64` `VecCmp`,
//!   and `V512` `I8` variable shifts.

use wz_ir::LaneType;
use wz_regalloc::{AllocOutput, Inst};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp as EncAluOp, EvexConfig};
use crate::enc::regs::{EvexMask, Gpr, GprRm, GprSize, Mem, VecReg, VecRm, VecWidth};
use crate::frame::FrameLayout;
use crate::regs::SCRATCH_KREG;
use crate::vcode::{ScalarFpOp, VAddr, VecArithOp};

use super::shuffle::{
    emit_evex_rr, emit_evex_vpshufb_rr, emit_evex_vshufi32x4, emit_vec_mov, emit_vec_zero,
};
use super::{VEC_SCRATCH, addr_op_count, resolve_vaddr, splat_lane_bytes, vec_op};

// =============================================================================
// Raw SSE4.1 / VEX3 / EVEX reg-reg rounding helpers
// =============================================================================

/// Emits hardware packed FP rounding (`Floor`=0x09, `Ceil`=0x0A, `Trunc`=0x0B, `Nearest`=0x08)
/// across SSE4.1 (`roundps`/`roundpd`), AVX (`vroundps`/`vroundpd`), and AVX-512 (`vrndscaleps`/`pd`).
fn emit_hw_round_rr(
    asm: &mut Assembler,
    width: VecWidth,
    is_f64: bool,
    dst: VecReg,
    src: VecReg,
    imm: u8,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || dst.enc() >= 16 || src.enc() >= 16 {
        if !f.supports_avx512() || (width != VecWidth::V512 && !f.avx512vl) {
            return Err(CodegenError::unsupported("EVEX vrndscale without AVX-512"));
        }
        // EVEX.66.0F3A.W0 08 (`vrndscaleps`) / W1 09 (`vrndscalepd`)
        let op = if is_f64 { 0x09u8 } else { 0x08u8 };
        emit_evex_rr(
            asm,
            3,
            1,
            is_f64,
            op,
            EvexConfig::new(width),
            dst,
            VecReg(0),
            src,
            Some(imm),
        );
        return Ok(());
    }
    if f.supports_avx() {
        // VEX.128/256.66.0F3A.WIG 08 (`vroundps`) / 09 (`vroundpd`)
        let p0 = (u8::from(!dst.bit3()) << 7) | (1 << 6) | (u8::from(!src.bit3()) << 5) | 0x03;
        let p1 = (0x0Fu8 << 3) | (u8::from(width == VecWidth::V256) << 2) | 0x01;
        let op = if is_f64 { 0x09u8 } else { 0x08u8 };
        let modrm = 0xC0 | (dst.low3() << 3) | src.low3();
        asm.encoder_mut()
            .emit_raw(&[0xC4, p0, p1, op, modrm, imm]);
        return Ok(());
    }
    if f.sse41 && width == VecWidth::V128 {
        // 66 [REX.R/B] 0F 3A 08 (`roundps`) / 09 (`roundpd`) /r ib
        let op = if is_f64 { 0x09u8 } else { 0x08u8 };
        let modrm = 0xC0 | (dst.low3() << 3) | src.low3();
        let mut buf = [0u8; 7];
        let mut n = 0usize;
        buf[n] = 0x66;
        n += 1;
        if dst.bit3() || src.bit3() {
            buf[n] = 0x40 | (u8::from(dst.bit3()) << 2) | u8::from(src.bit3());
            n += 1;
        }
        buf[n] = 0x0F;
        buf[n + 1] = 0x3A;
        buf[n + 2] = op;
        buf[n + 3] = modrm;
        buf[n + 4] = imm;
        n += 5;
        asm.encoder_mut().emit_raw(&buf[..n]);
        return Ok(());
    }
    Err(CodegenError::unsupported(
        "hardware vector round requires SSE4.1/AVX/AVX-512",
    ))
}

/// Emits packed IEEE-754 `Floor`, `Ceil`, `Trunc`, or `Round` (ties away from zero).
pub(super) fn emit_vec_round(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let is_f64 = match lane {
        LaneType::F32 => false,
        LaneType::F64 => true,
        _ => return Err(CodegenError::unsupported("vector round on non-FP lane")),
    };
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    match op {
        VecArithOp::Floor => emit_hw_round_rr(asm, width, is_f64, dst, src, 0x09, f),
        VecArithOp::Ceil => emit_hw_round_rr(asm, width, is_f64, dst, src, 0x0A, f),
        VecArithOp::Trunc => emit_hw_round_rr(asm, width, is_f64, dst, src, 0x0B, f),
        VecArithOp::Round => {
            // Exact IEEE-754 ties-away-from-zero: `trunc(src + copysign(prev_down(0.5), src))`.
            let (sign_val, half_m1_val) = if is_f64 {
                (0x8000_0000_0000_0000u64, 0x3FDF_FFFF_FFFF_FFFFu64)
            } else {
                (0x8000_0000u64, 0x3EFF_FFFFu64)
            };
            let int_lane = if is_f64 { LaneType::I64 } else { LaneType::I32 };
            let sign_lbl =
                asm.add_const_pool(width.bytes(), splat_lane_bytes(width, int_lane, sign_val));
            let half_lbl =
                asm.add_const_pool(width.bytes(), splat_lane_bytes(width, int_lane, half_m1_val));
            let sign_mem = VecRm::Mem(Mem::rip_label(sign_lbl));
            let half_mem = VecRm::Mem(Mem::rip_label(half_lbl));
            if width == VecWidth::V512 || dst.enc() >= 16 || src.enc() >= 16 {
                let evex = EvexConfig::new(width);
                asm.evex_vpandd(evex, VEC_SCRATCH, src, sign_mem)?;
                asm.evex_vpord(evex, dst, VEC_SCRATCH, half_mem)?;
                if is_f64 {
                    asm.evex_vaddpd(evex, dst, dst, VecRm::Reg(src))?;
                } else {
                    asm.evex_vaddps(evex, dst, dst, VecRm::Reg(src))?;
                }
            } else if f.supports_avx() {
                asm.vandps(width, VEC_SCRATCH, src, sign_mem)?;
                asm.vorps(width, dst, VEC_SCRATCH, half_mem)?;
                if is_f64 {
                    asm.vaddpd(width, dst, dst, VecRm::Reg(src))?;
                } else {
                    asm.vaddps(width, dst, dst, VecRm::Reg(src))?;
                }
            } else {
                emit_vec_mov(asm, width, VEC_SCRATCH, src, f)?;
                asm.andps(VEC_SCRATCH, sign_mem)?;
                asm.orps(VEC_SCRATCH, half_mem)?;
                emit_vec_mov(asm, width, dst, src, f)?;
                if is_f64 {
                    asm.addpd(dst, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    asm.addps(dst, VecRm::Reg(VEC_SCRATCH))?;
                }
            }
            emit_hw_round_rr(asm, width, is_f64, dst, dst, 0x0B, f)
        }
        _ => Err(CodegenError::unsupported("unexpected op in emit_vec_round")),
    }
}

/// Emits `ConcatHalves`: combines two half-width vectors `(lo, hi)` into one full-width vector.
pub(super) fn emit_vec_concat_halves(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lo, _) = vec_op(alloc, inst_id, 0)?;
    let (hi, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    match width {
        VecWidth::V256 if f.supports_avx2() => {
            asm.vinserti128(dst, lo, VecRm::Reg(hi), 1)?;
            Ok(())
        }
        VecWidth::V256 if f.supports_avx() => {
            asm.vinsertf128(dst, lo, VecRm::Reg(hi), 1)?;
            Ok(())
        }
        VecWidth::V512 if f.supports_avx512() => {
            // EVEX.512.66.0F3A.W1 3A /r ib (`vinserti64x4 zmm, zmm, ymm, 1`, AVX-512F)
            emit_evex_rr(
                asm,
                3,
                1,
                true,
                0x3A,
                EvexConfig::new(VecWidth::V512),
                dst,
                lo,
                hi,
                Some(1),
            );
            Ok(())
        }
        _ => Err(CodegenError::unsupported("ConcatHalves width/ISA")),
    }
}

// =============================================================================
// Dynamic VecSwizzle (OOB -> 0) & Fast In-Lane 16B Swizzle
// =============================================================================

/// Fast 1-instruction `pshufb`/`vpshufb`/`evex_vpshufb` for provably `< 16` byte indices
/// and 16-byte-repeated lookup tables (used by `BitRev` nibble-LUT).
pub(super) fn emit_vec_swizzle_in_lane16(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (table, _) = vec_op(alloc, inst_id, 0)?;
    let (indices, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    if width == VecWidth::V512 {
        if !f.avx512bw {
            return Err(CodegenError::unsupported("V512 SwizzleInLane16 without AVX-512BW"));
        }
        emit_evex_vpshufb_rr(asm, EvexConfig::new(VecWidth::V512), dst, table, indices);
    } else if f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx()) {
        asm.vpshufb(width, dst, table, VecRm::Reg(indices))?;
    } else if width == VecWidth::V128 && f.ssse3 {
        emit_vec_mov(asm, VecWidth::V128, dst, table, f)?;
        asm.pshufb(dst, VecRm::Reg(indices))?;
    } else {
        return Err(CodegenError::unsupported("SwizzleInLane16 requires SSSE3/AVX2/AVX-512BW"));
    }
    Ok(())
}

/// Emits dynamic `VecSwizzle(table, indices)` where out-of-range unsigned lane indices (`>= N`)
/// yield `0`, across all widths (`V128`/`V256`/`V512`), lane types (`I8`/`I16`/`I32`/`I64`/`F32`/`F64`),
/// and x86-64 ISA tiers (SSE2 baseline -> AVX-512VBMI).
pub(super) fn emit_vec_swizzle(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (table, _) = vec_op(alloc, inst_id, 0)?;
    let (indices, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    match width {
        VecWidth::V128 => emit_vec_swizzle_v128(asm, inst_id, alloc, lane, table, indices, dst, f),
        VecWidth::V256 => emit_vec_swizzle_v256(asm, inst_id, alloc, lane, table, indices, dst, f),
        VecWidth::V512 => emit_vec_swizzle_v512(asm, inst_id, alloc, lane, table, indices, dst, f),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_swizzle_v128(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    lane: LaneType,
    table: VecReg,
    indices: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let use_vex = f.supports_avx();
    match lane {
        LaneType::I8 if f.ssse3 => {
            let c16_lbl = asm.add_const_pool(16, vec![16u8; 16]);
            let c16_mem = VecRm::Mem(Mem::rip_label(c16_lbl));
            if use_vex {
                asm.vpminub(VecWidth::V128, VEC_SCRATCH, indices, c16_mem)?;
                asm.vpcmpeqb(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, c16_mem)?;
                asm.vpor(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(indices))?;
                asm.vpshufb(VecWidth::V128, dst, table, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, indices, f)?;
                asm.pminub(VEC_SCRATCH, c16_mem)?;
                asm.pcmpeqb(VEC_SCRATCH, c16_mem)?;
                asm.por(VEC_SCRATCH, VecRm::Reg(indices))?;
                emit_vec_mov(asm, VecWidth::V128, dst, table, f)?;
                asm.pshufb(dst, VecRm::Reg(VEC_SCRATCH))?;
            }
            Ok(())
        }
        LaneType::I8 => {
            // Pure baseline SSE2 16-byte dynamic swizzle (zero stack, zero branches, zero EFLAGS).
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let (t3, _) = vec_op(alloc, inst_id, 5)?;
            let ones_lbl = asm.add_const_pool(16, vec![1u8; 16]);
            let ones_mem = VecRm::Mem(Mem::rip_label(ones_lbl));
            emit_vec_zero(asm, VecWidth::V128, dst, f)?;
            emit_vec_zero(asm, VecWidth::V128, t2, f)?;
            for half in 0..2usize {
                emit_vec_mov(asm, VecWidth::V128, t1, table, f)?;
                if half == 0 {
                    asm.punpcklbw(t1, VecRm::Reg(t1))?;
                } else {
                    asm.punpckhbw(t1, VecRm::Reg(t1))?;
                }
                for j in 0..8u8 {
                    if j < 4 {
                        asm.pshuflw(VEC_SCRATCH, VecRm::Reg(t1), j * 0x55)?;
                        asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0x00)?;
                    } else {
                        asm.pshufhw(VEC_SCRATCH, VecRm::Reg(t1), (j - 4) * 0x55)?;
                        asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xAA)?;
                    }
                    emit_vec_mov(asm, VecWidth::V128, t3, t2, f)?;
                    asm.pcmpeqb(t3, VecRm::Reg(indices))?;
                    asm.pand(VEC_SCRATCH, VecRm::Reg(t3))?;
                    asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
                    if !(half == 1 && j == 7) {
                        asm.paddb(t2, ones_mem)?;
                    }
                }
            }
            Ok(())
        }
        LaneType::I16 if f.ssse3 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let hi_mask_lbl =
                asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, LaneType::I16, !7u64));
            let add01_lbl = asm.add_const_pool(16, [0u8, 1].repeat(8));
            let hi_mem = VecRm::Mem(Mem::rip_label(hi_mask_lbl));
            let add_mem = VecRm::Mem(Mem::rip_label(add01_lbl));
            if use_vex {
                emit_vec_zero(asm, VecWidth::V128, t1, f)?;
                asm.vpand(VecWidth::V128, VEC_SCRATCH, indices, hi_mem)?;
                asm.vpcmpeqw(VecWidth::V128, t1, VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.vpsllw_imm(VecWidth::V128, VEC_SCRATCH, indices, 1)?;
                asm.vpsllw_imm(VecWidth::V128, dst, VEC_SCRATCH, 8)?;
                asm.vpor(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(dst))?;
                asm.vpaddb(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, add_mem)?;
                asm.vpshufb(VecWidth::V128, dst, table, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpand(VecWidth::V128, dst, dst, VecRm::Reg(t1))?;
            } else {
                emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, f)?;
                emit_vec_mov(asm, VecWidth::V128, t1, indices, f)?;
                asm.pand(t1, hi_mem)?;
                asm.pcmpeqw(t1, VecRm::Reg(VEC_SCRATCH))?;
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, indices, f)?;
                asm.psllw_imm(VEC_SCRATCH, 1)?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
                asm.psllw_imm(dst, 8)?;
                asm.por(VEC_SCRATCH, VecRm::Reg(dst))?;
                asm.paddb(VEC_SCRATCH, add_mem)?;
                emit_vec_mov(asm, VecWidth::V128, dst, table, f)?;
                asm.pshufb(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.pand(dst, VecRm::Reg(t1))?;
            }
            Ok(())
        }
        LaneType::I16 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let ones_lbl =
                asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, LaneType::I16, 1));
            let ones_mem = VecRm::Mem(Mem::rip_label(ones_lbl));
            emit_vec_zero(asm, VecWidth::V128, dst, f)?;
            emit_vec_zero(asm, VecWidth::V128, t1, f)?;
            for k in 0..8u8 {
                if k < 4 {
                    asm.pshuflw(VEC_SCRATCH, VecRm::Reg(table), k * 0x55)?;
                    asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0x00)?;
                } else {
                    asm.pshufhw(VEC_SCRATCH, VecRm::Reg(table), (k - 4) * 0x55)?;
                    asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xAA)?;
                }
                emit_vec_mov(asm, VecWidth::V128, t2, t1, f)?;
                asm.pcmpeqw(t2, VecRm::Reg(indices))?;
                asm.pand(VEC_SCRATCH, VecRm::Reg(t2))?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
                if k < 7 {
                    asm.paddw(t1, ones_mem)?;
                }
            }
            Ok(())
        }
        LaneType::I32 | LaneType::F32 if f.ssse3 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let hi_mask_lbl =
                asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, LaneType::I32, !3u64));
            let rep_lbl = asm.add_const_pool(
                16,
                vec![0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12],
            );
            let add_lbl = asm.add_const_pool(16, [0u8, 1, 2, 3].repeat(4));
            let hi_mem = VecRm::Mem(Mem::rip_label(hi_mask_lbl));
            let rep_mem = VecRm::Mem(Mem::rip_label(rep_lbl));
            let add_mem = VecRm::Mem(Mem::rip_label(add_lbl));
            if use_vex {
                emit_vec_zero(asm, VecWidth::V128, t1, f)?;
                asm.vpand(VecWidth::V128, VEC_SCRATCH, indices, hi_mem)?;
                asm.vpcmpeqd(VecWidth::V128, t1, VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.vpslld_imm(VecWidth::V128, VEC_SCRATCH, indices, 2)?;
                asm.vpshufb(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, rep_mem)?;
                asm.vpaddb(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, add_mem)?;
                asm.vpshufb(VecWidth::V128, dst, table, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpand(VecWidth::V128, dst, dst, VecRm::Reg(t1))?;
            } else {
                emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, f)?;
                emit_vec_mov(asm, VecWidth::V128, t1, indices, f)?;
                asm.pand(t1, hi_mem)?;
                asm.pcmpeqd(t1, VecRm::Reg(VEC_SCRATCH))?;
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, indices, f)?;
                asm.pslld_imm(VEC_SCRATCH, 2)?;
                asm.pshufb(VEC_SCRATCH, rep_mem)?;
                asm.paddb(VEC_SCRATCH, add_mem)?;
                emit_vec_mov(asm, VecWidth::V128, dst, table, f)?;
                asm.pshufb(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.pand(dst, VecRm::Reg(t1))?;
            }
            Ok(())
        }
        LaneType::I32 | LaneType::F32 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let ones_lbl =
                asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, LaneType::I32, 1));
            let ones_mem = VecRm::Mem(Mem::rip_label(ones_lbl));
            emit_vec_zero(asm, VecWidth::V128, dst, f)?;
            emit_vec_zero(asm, VecWidth::V128, t1, f)?;
            for k in 0..4u8 {
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(table), k * 0x55)?;
                emit_vec_mov(asm, VecWidth::V128, t2, t1, f)?;
                asm.pcmpeqd(t2, VecRm::Reg(indices))?;
                asm.pand(VEC_SCRATCH, VecRm::Reg(t2))?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
                if k < 3 {
                    asm.paddd(t1, ones_mem)?;
                }
            }
            Ok(())
        }
        LaneType::I64 | LaneType::F64 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let ones_lbl =
                asm.add_const_pool(16, splat_lane_bytes(VecWidth::V128, LaneType::I64, 1));
            let ones_mem = VecRm::Mem(Mem::rip_label(ones_lbl));
            if use_vex {
                emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, f)?;
                asm.vpcmpeqq(VecWidth::V128, t1, indices, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(table), 0x44)?;
                asm.vpand(VecWidth::V128, dst, dst, VecRm::Reg(t1))?;
                asm.vpcmpeqq(VecWidth::V128, t1, indices, ones_mem)?;
                asm.vpshufd(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(table), 0xEE)?;
                asm.vpand(VecWidth::V128, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.vpor(VecWidth::V128, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                // `t1 = (indices == 0)` (64-bit exact even on baseline SSE2 without `pcmpeqq`).
                emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, f)?;
                emit_vec_mov(asm, VecWidth::V128, t1, indices, f)?;
                if f.sse41 {
                    asm.pcmpeqq(t1, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    asm.pcmpeqd(t1, VecRm::Reg(VEC_SCRATCH))?;
                    asm.pshufd(VEC_SCRATCH, VecRm::Reg(t1), 0xB1)?;
                    asm.pand(t1, VecRm::Reg(VEC_SCRATCH))?;
                }
                asm.pshufd(dst, VecRm::Reg(table), 0x44)?;
                asm.pand(dst, VecRm::Reg(t1))?;
                // `t1 = (indices == 1)`
                emit_vec_mov(asm, VecWidth::V128, t1, indices, f)?;
                if f.sse41 {
                    asm.pcmpeqq(t1, ones_mem)?;
                } else {
                    asm.pcmpeqd(t1, ones_mem)?;
                    asm.pshufd(VEC_SCRATCH, VecRm::Reg(t1), 0xB1)?;
                    asm.pand(t1, VecRm::Reg(VEC_SCRATCH))?;
                }
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(table), 0xEE)?;
                asm.pand(VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
            }
            Ok(())
        }
        LaneType::F16 => Err(CodegenError::unsupported("f16 VecSwizzle")),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_swizzle_v256(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    lane: LaneType,
    table: VecReg,
    indices: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSwizzle requires AVX2"));
    }
    match lane {
        LaneType::I8 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let c16_lbl = asm.add_const_pool(32, vec![16u8; 32]);
            let c16_mem = VecRm::Mem(Mem::rip_label(c16_lbl));
            // Lo 16 bytes of table (`idx in 0..16`).
            asm.vperm2i128(t1, table, VecRm::Reg(table), 0x00)?;
            asm.vpminub(VecWidth::V256, VEC_SCRATCH, indices, c16_mem)?;
            asm.vpcmpeqb(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, c16_mem)?;
            asm.vpor(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(indices))?;
            asm.vpshufb(VecWidth::V256, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
            // Hi 16 bytes of table (`idx in 16..32`; OOB `>= 32` and `< 16` both wrap to `>= 16`).
            asm.vperm2i128(t1, table, VecRm::Reg(table), 0x11)?;
            asm.vpsubb(VecWidth::V256, t2, indices, c16_mem)?;
            asm.vpminub(VecWidth::V256, VEC_SCRATCH, t2, c16_mem)?;
            asm.vpcmpeqb(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, c16_mem)?;
            asm.vpor(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.vpshufb(VecWidth::V256, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpor(VecWidth::V256, dst, dst, VecRm::Reg(t1))?;
            Ok(())
        }
        LaneType::I16 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let (t3, _) = vec_op(alloc, inst_id, 5)?;
            let hi_lbl =
                asm.add_const_pool(32, splat_lane_bytes(VecWidth::V256, LaneType::I16, !15u64));
            let add01_lbl = asm.add_const_pool(32, [0u8, 1].repeat(16));
            let c16_lbl = asm.add_const_pool(32, vec![16u8; 32]);
            let hi_mem = VecRm::Mem(Mem::rip_label(hi_lbl));
            let add_mem = VecRm::Mem(Mem::rip_label(add01_lbl));
            let c16_mem = VecRm::Mem(Mem::rip_label(c16_lbl));
            // `t1 = (indices < 16)` full 16-bit mask.
            emit_vec_zero(asm, VecWidth::V256, t1, f)?;
            asm.vpand(VecWidth::V256, VEC_SCRATCH, indices, hi_mem)?;
            asm.vpcmpeqw(VecWidth::V256, t1, VEC_SCRATCH, VecRm::Reg(t1))?;
            // Convert in-bounds word indices to byte index pairs `[2*idx, 2*idx+1]` in `t2`.
            asm.vpsllw_imm(VecWidth::V256, t2, indices, 1)?;
            asm.vpsllw_imm(VecWidth::V256, VEC_SCRATCH, t2, 8)?;
            asm.vpor(VecWidth::V256, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpaddb(VecWidth::V256, t2, t2, add_mem)?;
            // Lo 16 bytes of table.
            asm.vperm2i128(t3, table, VecRm::Reg(table), 0x00)?;
            asm.vpminub(VecWidth::V256, VEC_SCRATCH, t2, c16_mem)?;
            asm.vpcmpeqb(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, c16_mem)?;
            asm.vpor(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.vpshufb(VecWidth::V256, dst, t3, VecRm::Reg(VEC_SCRATCH))?;
            // Hi 16 bytes of table.
            asm.vperm2i128(t3, table, VecRm::Reg(table), 0x11)?;
            asm.vpsubb(VecWidth::V256, t2, t2, c16_mem)?;
            asm.vpminub(VecWidth::V256, VEC_SCRATCH, t2, c16_mem)?;
            asm.vpcmpeqb(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, c16_mem)?;
            asm.vpor(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.vpshufb(VecWidth::V256, t3, t3, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpor(VecWidth::V256, dst, dst, VecRm::Reg(t3))?;
            // Zero OOB lanes (`idx >= 16`).
            asm.vpand(VecWidth::V256, dst, dst, VecRm::Reg(t1))?;
            Ok(())
        }
        LaneType::I32 | LaneType::F32 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let hi_lbl =
                asm.add_const_pool(32, splat_lane_bytes(VecWidth::V256, LaneType::I32, !7u64));
            asm.vpermd(dst, indices, VecRm::Reg(table))?;
            asm.vpand(VecWidth::V256, VEC_SCRATCH, indices, VecRm::Mem(Mem::rip_label(hi_lbl)))?;
            emit_vec_zero(asm, VecWidth::V256, t1, f)?;
            asm.vpcmpeqd(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t1))?;
            asm.vpand(VecWidth::V256, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            Ok(())
        }
        LaneType::I64 | LaneType::F64 => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let hi_lbl =
                asm.add_const_pool(32, splat_lane_bytes(VecWidth::V256, LaneType::I64, !3u64));
            let mut add01 = Vec::with_capacity(32);
            for d in [0u32, 1, 0, 1, 0, 1, 0, 1] {
                add01.extend_from_slice(&d.to_le_bytes());
            }
            let add_lbl = asm.add_const_pool(32, add01);
            emit_vec_zero(asm, VecWidth::V256, t1, f)?;
            asm.vpand(VecWidth::V256, VEC_SCRATCH, indices, VecRm::Mem(Mem::rip_label(hi_lbl)))?;
            asm.vpcmpeqq(VecWidth::V256, t1, VEC_SCRATCH, VecRm::Reg(t1))?;
            asm.vpsllq_imm(VecWidth::V256, VEC_SCRATCH, indices, 1)?;
            asm.vpshufd(VecWidth::V256, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xA0)?;
            asm.vpaddd(VecWidth::V256, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(add_lbl)))?;
            asm.vpermd(dst, VEC_SCRATCH, VecRm::Reg(table))?;
            asm.vpand(VecWidth::V256, dst, dst, VecRm::Reg(t1))?;
            Ok(())
        }
        LaneType::F16 => Err(CodegenError::unsupported("f16 VecSwizzle")),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_swizzle_v512(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    lane: LaneType,
    table: VecReg,
    indices: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !f.supports_avx512() {
        return Err(CodegenError::unsupported("V512 VecSwizzle requires AVX-512F"));
    }
    let evex = EvexConfig::new(VecWidth::V512);
    let mask_cfg = evex.with_mask(EvexMask::zero(SCRATCH_KREG));
    match lane {
        LaneType::I32 | LaneType::F32 => {
            let c16_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I32, 16));
            asm.evex_vpcmpud(
                evex,
                SCRATCH_KREG,
                indices,
                VecRm::Mem(Mem::rip_label(c16_lbl)),
                1,
            )?;
            asm.evex_vpermd(mask_cfg, dst, indices, VecRm::Reg(table))?;
            Ok(())
        }
        LaneType::I64 | LaneType::F64 => {
            let c8_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I64, 8));
            asm.evex_vpcmpuq(
                evex,
                SCRATCH_KREG,
                indices,
                VecRm::Mem(Mem::rip_label(c8_lbl)),
                1,
            )?;
            asm.evex_vpermq(mask_cfg, dst, indices, VecRm::Reg(table))?;
            Ok(())
        }
        LaneType::I16 if f.avx512bw => {
            let c32_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I16, 32));
            asm.evex_vpcmpuw(
                evex,
                SCRATCH_KREG,
                indices,
                VecRm::Mem(Mem::rip_label(c32_lbl)),
                1,
            )?;
            asm.evex_vpermw(mask_cfg, dst, indices, VecRm::Reg(table))?;
            Ok(())
        }
        LaneType::I8 if f.avx512vbmi && f.avx512bw => {
            let c64_lbl = asm.add_const_pool(64, vec![64u8; 64]);
            asm.evex_vpcmpub(
                evex,
                SCRATCH_KREG,
                indices,
                VecRm::Mem(Mem::rip_label(c64_lbl)),
                1,
            )?;
            asm.evex_vpermb(mask_cfg, dst, indices, VecRm::Reg(table))?;
            Ok(())
        }
        LaneType::I8 if f.avx512bw => {
            // 4-quarter `vshufi32x4` + zero-masked `vpshufb` + `vpord` (standard `x86-64-v4`).
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let c16_lbl = asm.add_const_pool(64, vec![16u8; 64]);
            let c16_mem = VecRm::Mem(Mem::rip_label(c16_lbl));
            for q in 0..4u8 {
                emit_evex_vshufi32x4(asm, evex, t1, table, table, q * 0x55);
                let cur_idx = if q == 0 {
                    indices
                } else {
                    let q_lbl = asm.add_const_pool(64, vec![q * 16; 64]);
                    asm.evex_vpsubb(evex, t2, indices, VecRm::Mem(Mem::rip_label(q_lbl)))?;
                    t2
                };
                asm.evex_vpcmpub(evex, SCRATCH_KREG, cur_idx, c16_mem, 1)?;
                if q == 0 {
                    emit_evex_vpshufb_rr(asm, mask_cfg, dst, t1, cur_idx);
                } else {
                    emit_evex_vpshufb_rr(asm, mask_cfg, VEC_SCRATCH, t1, cur_idx);
                    asm.evex_vpord(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                }
            }
            Ok(())
        }
        _ => Err(CodegenError::unsupported(
            "V512 VecSwizzle byte/word requires AVX-512BW",
        )),
    }
}

// =============================================================================
// Full-Matrix VecPopcnt & VecLzcnt (I8/I16/I32/I64, V128/V256/V512, SSE2..AVX-512)
// =============================================================================

/// Emits packed vector popcount across all integer lanes, widths, and ISA tiers.
pub(super) fn emit_vec_popcnt(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    if f.supports_avx512()
        && f.avx512vpopcntdq
        && (width == VecWidth::V512 || f.avx512vl)
        && matches!(lane, LaneType::I32 | LaneType::I64)
    {
        let evex = EvexConfig::new(width);
        match lane {
            LaneType::I32 => asm.evex_vpopcntd(evex, dst, VecRm::Reg(src))?,
            LaneType::I64 => asm.evex_vpopcntq(evex, dst, VecRm::Reg(src))?,
            _ => unreachable!(),
        }
        return Ok(());
    }
    let t1 = if alloc.inst_allocs(inst_id).len() > 2 {
        Some(vec_op(alloc, inst_id, 2)?.0)
    } else {
        None
    };
    emit_vec_popcnt_regs(asm, width, lane, dst, src, t1, f)
}

/// Core register-level packed vector popcount emitter shared by `VecPopcnt` and `VecLzcnt`.
fn emit_vec_popcnt_regs(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    src: VecReg,
    t1_opt: Option<VecReg>,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !lane.is_int() {
        return Err(CodegenError::unsupported("VecPopcnt on non-integer lane"));
    }
    const LUT16: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

    // Step 1: Per-byte popcount into `dst` (or direct 32-bit/64-bit SWAR on AVX-512F without BW).
    if width == VecWidth::V512 {
        let evex = EvexConfig::new(VecWidth::V512);
        if f.avx512bw {
            let t1 = t1_opt.ok_or_else(|| {
                CodegenError::new("wz-x86_64: V512 VecPopcnt missing scratch reg".to_owned())
            })?;
            let m0f_lbl = asm.add_const_pool(64, vec![0x0Fu8; 64]);
            let lut_lbl = asm.add_const_pool(64, LUT16.repeat(4));
            let m0f_mem = VecRm::Mem(Mem::rip_label(m0f_lbl));
            asm.evex_vpandd(evex, t1, src, m0f_mem)?;
            asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(src), 4)?;
            asm.evex_vpandd(evex, VEC_SCRATCH, VEC_SCRATCH, m0f_mem)?;
            asm.evex_vmovdqu32_rm(evex, dst, VecRm::Mem(Mem::rip_label(lut_lbl)))?;
            emit_evex_vpshufb_rr(asm, evex, dst, dst, t1);
            asm.evex_vmovdqu32_rm(evex, t1, VecRm::Mem(Mem::rip_label(lut_lbl)))?;
            emit_evex_vpshufb_rr(asm, evex, t1, t1, VEC_SCRATCH);
            asm.evex_vpaddb(evex, dst, dst, VecRm::Reg(t1))?;
        } else if matches!(lane, LaneType::I32 | LaneType::I64) {
            // Pure AVX-512F 32-bit SWAR popcount (no AVX-512BW required).
            let m55 = asm.add_const_pool(64, vec![0x55u8; 64]);
            let m33 = asm.add_const_pool(64, vec![0x33u8; 64]);
            let m0f = asm.add_const_pool(64, vec![0x0Fu8; 64]);
            let m01 = asm.add_const_pool(64, vec![0x01u8; 64]);
            asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(src), 1)?;
            asm.evex_vpandd(evex, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m55)))?;
            asm.evex_vpsubd(evex, dst, src, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 2)?;
            asm.evex_vpandd(evex, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m33)))?;
            asm.evex_vpandd(evex, dst, dst, VecRm::Mem(Mem::rip_label(m33)))?;
            asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 4)?;
            asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpandd(evex, dst, dst, VecRm::Mem(Mem::rip_label(m0f)))?;
            asm.evex_vpmulld(evex, dst, dst, VecRm::Mem(Mem::rip_label(m01)))?;
            asm.evex_vpsrld_imm(evex, dst, VecRm::Reg(dst), 24)?;
            if lane == LaneType::I64 {
                let m7f = asm.add_const_pool(
                    64,
                    splat_lane_bytes(VecWidth::V512, LaneType::I64, 0x7F),
                );
                asm.evex_vpsrlq_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 32)?;
                asm.evex_vpaddq(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpandq(evex, dst, dst, VecRm::Mem(Mem::rip_label(m7f)))?;
            }
            return Ok(());
        } else {
            return Err(CodegenError::unsupported(
                "V512 I8/I16 VecPopcnt requires AVX-512BW",
            ));
        }
    } else if f.ssse3 && matches!(width, VecWidth::V128 | VecWidth::V256) {
        let t1 = t1_opt.ok_or_else(|| {
            CodegenError::new("wz-x86_64: SSSE3/AVX2 VecPopcnt missing scratch reg".to_owned())
        })?;
        let n = width.bytes() as usize;
        let lut_bytes = if width == VecWidth::V256 {
            LUT16.repeat(2)
        } else {
            LUT16.to_vec()
        };
        let m0f_lbl = asm.add_const_pool(width.bytes(), vec![0x0Fu8; n]);
        let lut_lbl = asm.add_const_pool(width.bytes(), lut_bytes);
        let m0f_mem = VecRm::Mem(Mem::rip_label(m0f_lbl));
        let lut_mem = VecRm::Mem(Mem::rip_label(lut_lbl));
        if f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx()) {
            asm.vpand(width, t1, src, m0f_mem)?;
            asm.vpsrlw_imm(width, VEC_SCRATCH, src, 4)?;
            asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, m0f_mem)?;
            asm.vmovdqu_rm(width, dst, lut_mem)?;
            asm.vpshufb(width, dst, dst, VecRm::Reg(t1))?;
            asm.vmovdqu_rm(width, t1, lut_mem)?;
            asm.vpshufb(width, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpaddb(width, dst, dst, VecRm::Reg(t1))?;
        } else {
            emit_vec_mov(asm, VecWidth::V128, t1, src, f)?;
            asm.psrlw_imm(t1, 4)?;
            asm.pand(t1, m0f_mem)?;
            emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
            asm.pand(VEC_SCRATCH, m0f_mem)?;
            asm.movdqu_rm(dst, lut_mem)?;
            asm.pshufb(dst, VecRm::Reg(VEC_SCRATCH))?;
            asm.movdqu_rm(VEC_SCRATCH, lut_mem)?;
            asm.pshufb(VEC_SCRATCH, VecRm::Reg(t1))?;
            asm.paddb(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    } else if width == VecWidth::V128 {
        // Pure baseline SSE2 branchless SWAR byte popcount (works with zero extra scratches).
        let m55 = asm.add_const_pool(16, vec![0x55u8; 16]);
        let m33 = asm.add_const_pool(16, vec![0x33u8; 16]);
        let m0f = asm.add_const_pool(16, vec![0x0Fu8; 16]);
        emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
        emit_vec_mov(asm, VecWidth::V128, dst, src, f)?;
        asm.psrlw_imm(VEC_SCRATCH, 1)?;
        asm.pand(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m55)))?;
        asm.psubb(dst, VecRm::Reg(VEC_SCRATCH))?;
        emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, dst, f)?;
        asm.psrlw_imm(VEC_SCRATCH, 2)?;
        asm.pand(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m33)))?;
        asm.pand(dst, VecRm::Mem(Mem::rip_label(m33)))?;
        asm.paddb(dst, VecRm::Reg(VEC_SCRATCH))?;
        emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, dst, f)?;
        asm.psrlw_imm(VEC_SCRATCH, 4)?;
        asm.paddb(dst, VecRm::Reg(VEC_SCRATCH))?;
        asm.pand(dst, VecRm::Mem(Mem::rip_label(m0f)))?;
    } else {
        return Err(CodegenError::unsupported("VecPopcnt width/ISA"));
    }

    // Step 2: Horizontally sum per-byte counts into wider lanes (`I16`, `I32`, `I64`).
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    match lane {
        LaneType::I8 => Ok(()),
        LaneType::I16 => {
            if width == VecWidth::V512 {
                let evex = EvexConfig::new(VecWidth::V512);
                asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 8)?;
                asm.evex_vpaddw(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpsllw_imm(evex, dst, VecRm::Reg(dst), 8)?;
                asm.evex_vpsrlw_imm(evex, dst, VecRm::Reg(dst), 8)?;
            } else if use_vex {
                asm.vpsrlw_imm(width, VEC_SCRATCH, dst, 8)?;
                asm.vpaddw(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsllw_imm(width, dst, dst, 8)?;
                asm.vpsrlw_imm(width, dst, dst, 8)?;
            } else {
                emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                asm.psrlw_imm(VEC_SCRATCH, 8)?;
                asm.paddw(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.psllw_imm(dst, 8)?;
                asm.psrlw_imm(dst, 8)?;
            }
            Ok(())
        }
        LaneType::I32 => {
            if width == VecWidth::V512 {
                let evex = EvexConfig::new(VecWidth::V512);
                asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 8)?;
                asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(dst), 16)?;
                asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpslld_imm(evex, dst, VecRm::Reg(dst), 24)?;
                asm.evex_vpsrld_imm(evex, dst, VecRm::Reg(dst), 24)?;
            } else if use_vex {
                asm.vpsrld_imm(width, VEC_SCRATCH, dst, 8)?;
                asm.vpaddd(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsrld_imm(width, VEC_SCRATCH, dst, 16)?;
                asm.vpaddd(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpslld_imm(width, dst, dst, 24)?;
                asm.vpsrld_imm(width, dst, dst, 24)?;
            } else {
                emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                asm.psrld_imm(VEC_SCRATCH, 8)?;
                asm.paddd(dst, VecRm::Reg(VEC_SCRATCH))?;
                emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                asm.psrld_imm(VEC_SCRATCH, 16)?;
                asm.paddd(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.pslld_imm(dst, 24)?;
                asm.psrld_imm(dst, 24)?;
            }
            Ok(())
        }
        LaneType::I64 => {
            emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
            if width == VecWidth::V512 {
                asm.evex_vpsadbw(
                    EvexConfig::new(VecWidth::V512),
                    dst,
                    dst,
                    VecRm::Reg(VEC_SCRATCH),
                )?;
            } else if use_vex {
                asm.vpsadbw(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.psadbw(dst, VecRm::Reg(VEC_SCRATCH))?;
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

/// Emits packed vector leading-zero count (`Opcode::Clz`) across all integer lanes,
/// widths (`V128`/`V256`/`V512`), and ISA tiers (`baseline()` SSE2 -> `x86-64-v4` AVX-512CD).
pub(super) fn emit_vec_lzcnt(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    if f.supports_avx512()
        && f.avx512bw
        && f.avx512dq
        && (width == VecWidth::V512 || f.avx512vl)
        && matches!(lane, LaneType::I32 | LaneType::I64)
    {
        let evex = EvexConfig::new(width);
        match lane {
            LaneType::I32 => asm.evex_vplzcntd(evex, dst, VecRm::Reg(src))?,
            LaneType::I64 => asm.evex_vplzcntq(evex, dst, VecRm::Reg(src))?,
            _ => unreachable!(),
        }
        return Ok(());
    }

    let (t1, _) = vec_op(alloc, inst_id, 2)?;
    let (t2, _) = vec_op(alloc, inst_id, 3)?;

    // Fast nibble-LUT path for `I8` on SSSE3 / AVX2 / AVX-512BW.
    const CLZ_NIBBLE: [u8; 16] = [4, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    if lane == LaneType::I8
        && ((width == VecWidth::V512 && f.avx512bw)
            || (matches!(width, VecWidth::V128 | VecWidth::V256) && f.ssse3))
    {
        let n = width.bytes() as usize;
        let reps = n / 16;
        let lut_lbl = asm.add_const_pool(width.bytes(), CLZ_NIBBLE.repeat(reps));
        let m0f_lbl = asm.add_const_pool(width.bytes(), vec![0x0Fu8; n]);
        let lut_mem = VecRm::Mem(Mem::rip_label(lut_lbl));
        let m0f_mem = VecRm::Mem(Mem::rip_label(m0f_lbl));
        if width == VecWidth::V512 {
            let evex = EvexConfig::new(VecWidth::V512);
            let mask_cfg = evex.with_mask(EvexMask::zero(SCRATCH_KREG));
            asm.evex_vpsrlw_imm(evex, t1, VecRm::Reg(src), 4)?;
            asm.evex_vpandd(evex, t1, t1, m0f_mem)?;
            asm.evex_vpandd(evex, t2, src, m0f_mem)?;
            asm.evex_vmovdqu32_rm(evex, dst, lut_mem)?;
            emit_evex_vpshufb_rr(asm, evex, dst, dst, t1);
            emit_vec_zero(asm, VecWidth::V512, VEC_SCRATCH, f)?;
            asm.evex_vpcmpb(evex, SCRATCH_KREG, t1, VecRm::Reg(VEC_SCRATCH), 0)?;
            asm.evex_vmovdqu32_rm(evex, VEC_SCRATCH, lut_mem)?;
            emit_evex_vpshufb_rr(asm, mask_cfg, t2, VEC_SCRATCH, t2);
            asm.evex_vpaddb(evex, dst, dst, VecRm::Reg(t2))?;
            return Ok(());
        }
        let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
        if use_vex {
            asm.vpsrlw_imm(width, t1, src, 4)?;
            asm.vpand(width, t1, t1, m0f_mem)?;
            asm.vpand(width, t2, src, m0f_mem)?;
            asm.vmovdqu_rm(width, dst, lut_mem)?;
            asm.vpshufb(width, dst, dst, VecRm::Reg(t1))?;
            asm.vmovdqu_rm(width, VEC_SCRATCH, lut_mem)?;
            asm.vpshufb(width, t2, VEC_SCRATCH, VecRm::Reg(t2))?;
            emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
            asm.vpcmpeqb(width, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpand(width, t2, t2, VecRm::Reg(t1))?;
            asm.vpaddb(width, dst, dst, VecRm::Reg(t2))?;
        } else {
            emit_vec_mov(asm, VecWidth::V128, t1, src, f)?;
            asm.psrlw_imm(t1, 4)?;
            asm.pand(t1, m0f_mem)?;
            emit_vec_mov(asm, VecWidth::V128, t2, src, f)?;
            asm.pand(t2, m0f_mem)?;
            asm.movdqu_rm(dst, lut_mem)?;
            asm.pshufb(dst, VecRm::Reg(t1))?;
            asm.movdqu_rm(VEC_SCRATCH, lut_mem)?;
            asm.pshufb(VEC_SCRATCH, VecRm::Reg(t2))?;
            emit_vec_zero(asm, VecWidth::V128, t2, f)?;
            asm.pcmpeqb(t1, VecRm::Reg(t2))?;
            asm.pand(VEC_SCRATCH, VecRm::Reg(t1))?;
            asm.paddb(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        return Ok(());
    }

    // General branchless bit-smear + bitwise NOT + vector popcount (`I8`/`I16`/`I32`/`I64`).
    emit_vec_mov(asm, width, t2, src, f)?;
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    match lane {
        LaneType::I8 => {
            // Pure SSE2 `I8` bit-smear via masked 16-bit logical right shifts.
            for (sh, mask_b) in [(1u8, 0x7Fu8), (2, 0x3F), (4, 0x0F)] {
                let m_lbl = asm.add_const_pool(16, vec![mask_b; 16]);
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, t2, f)?;
                asm.psrlw_imm(VEC_SCRATCH, sh)?;
                asm.pand(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m_lbl)))?;
                asm.por(t2, VecRm::Reg(VEC_SCRATCH))?;
            }
        }
        LaneType::I16 => {
            for sh in [1u8, 2, 4, 8] {
                if width == VecWidth::V512 {
                    let evex = EvexConfig::new(VecWidth::V512);
                    asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(t2), sh)?;
                    asm.evex_vpord(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else if use_vex {
                    asm.vpsrlw_imm(width, VEC_SCRATCH, t2, sh)?;
                    asm.vpor(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, t2, f)?;
                    asm.psrlw_imm(VEC_SCRATCH, sh)?;
                    asm.por(t2, VecRm::Reg(VEC_SCRATCH))?;
                }
            }
        }
        LaneType::I32 => {
            for sh in [1u8, 2, 4, 8, 16] {
                if width == VecWidth::V512 {
                    let evex = EvexConfig::new(VecWidth::V512);
                    asm.evex_vpsrld_imm(evex, VEC_SCRATCH, VecRm::Reg(t2), sh)?;
                    asm.evex_vpord(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else if use_vex {
                    asm.vpsrld_imm(width, VEC_SCRATCH, t2, sh)?;
                    asm.vpor(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, t2, f)?;
                    asm.psrld_imm(VEC_SCRATCH, sh)?;
                    asm.por(t2, VecRm::Reg(VEC_SCRATCH))?;
                }
            }
        }
        LaneType::I64 => {
            for sh in [1u8, 2, 4, 8, 16, 32] {
                if width == VecWidth::V512 {
                    let evex = EvexConfig::new(VecWidth::V512);
                    asm.evex_vpsrlq_imm(evex, VEC_SCRATCH, VecRm::Reg(t2), sh)?;
                    asm.evex_vpord(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else if use_vex {
                    asm.vpsrlq_imm(width, VEC_SCRATCH, t2, sh)?;
                    asm.vpor(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, t2, f)?;
                    asm.psrlq_imm(VEC_SCRATCH, sh)?;
                    asm.por(t2, VecRm::Reg(VEC_SCRATCH))?;
                }
            }
        }
        _ => return Err(CodegenError::unsupported("VecLzcnt on non-integer lane")),
    }
    // Invert `t2 = ~t2` then popcount `t2` into `dst`.
    if width == VecWidth::V512 {
        asm.evex_vpternlogd(
            EvexConfig::new(VecWidth::V512),
            t2,
            t2,
            VecRm::Reg(t2),
            0x55,
        )?;
    } else if use_vex {
        asm.vpcmpeqd(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
        asm.vpxor(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
    } else {
        asm.pcmpeqd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
        asm.pxor(t2, VecRm::Reg(VEC_SCRATCH))?;
    }
    emit_vec_popcnt_regs(asm, width, lane, dst, t2, Some(t1), f)
}

// =============================================================================
// Additional SIMD Parity Helpers (I16 Movemask, V512 MSB Select, SSE2 I64 Cmp, V512 I8 Shifts)
// =============================================================================

/// Emits `VecMovemask` for `LaneType::I16` across `V128`, `V256`, and `V512`.
pub(super) fn emit_vec_movemask_i16(
    asm: &mut Assembler,
    width: VecWidth,
    dst: Gpr,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 if f.supports_avx() => {
            emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, f)?;
            asm.vpacksswb(VecWidth::V128, VEC_SCRATCH, src, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpmovmskb(VecWidth::V128, dst, VEC_SCRATCH)?;
        }
        VecWidth::V128 => {
            emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
            asm.packsswb(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
            asm.pmovmskb(dst, VEC_SCRATCH)?;
            asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
        }
        VecWidth::V256 if f.supports_avx2() => {
            asm.vextracti128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
            asm.vpacksswb(VecWidth::V128, VEC_SCRATCH, src, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpmovmskb(VecWidth::V128, dst, VEC_SCRATCH)?;
        }
        VecWidth::V512 if f.supports_avx512() && f.avx512bw => {
            asm.evex_vpmovw2m(EvexConfig::new(VecWidth::V512), SCRATCH_KREG, src)?;
            asm.kmovq_rk(dst, SCRATCH_KREG);
            asm.mov_rr(GprSize::B32, dst, dst)?;
        }
        _ => return Err(CodegenError::unsupported("I16 VecMovemask width/ISA")),
    }
    Ok(())
}

/// Broadcasts each lane's MSB to all bits of that lane into `mreg` on `V512`.
pub(super) fn emit_vec_select_v512_msb(
    asm: &mut Assembler,
    lane: LaneType,
    mreg: VecReg,
    mask: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let evex = EvexConfig::new(VecWidth::V512);
    match lane {
        LaneType::I8 if f.avx512bw => {
            asm.evex_vpmovb2m(evex, SCRATCH_KREG, mask)?;
            asm.evex_vpmovm2b(evex, mreg, SCRATCH_KREG)?;
        }
        LaneType::I16 if f.avx512bw => {
            asm.evex_vpsraw_imm(evex, mreg, VecRm::Reg(mask), 15)?;
        }
        LaneType::I32 | LaneType::F32 => {
            asm.evex_vpsrad_imm(evex, mreg, VecRm::Reg(mask), 31)?;
        }
        LaneType::I64 | LaneType::F64 => {
            asm.evex_vpsraq_imm(evex, mreg, VecRm::Reg(mask), 63)?;
        }
        _ => return Err(CodegenError::unsupported("V512 MSB_SELECT VecSelect lane")),
    }
    Ok(())
}

/// Baseline SSE2 64-bit vector equality `d = pcmpeqq(a, b)` (`!f.sse41`).
pub(super) fn emit_sse2_i64_eq(
    asm: &mut Assembler,
    d: VecReg,
    r: VecReg,
) -> Result<(), CodegenError> {
    asm.pcmpeqd(d, VecRm::Reg(r))?;
    asm.pshufd(VEC_SCRATCH, VecRm::Reg(d), 0xB1)?;
    asm.pand(d, VecRm::Reg(VEC_SCRATCH))?;
    Ok(())
}

/// Baseline SSE2 64-bit signed greater-than `d = pcmpgtq(a, b)` (`!f.sse42`).
/// Uses two EarlyClobber scratches `(t1, t2)` so `a == d` and `b == VEC_SCRATCH` are both safe.
pub(super) fn emit_sse2_i64_gt(
    asm: &mut Assembler,
    d: VecReg,
    a: VecReg,
    b: VecReg,
    t1: VecReg,
    t2: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    // `(a >_s b)` iff `(a_hi >_s b_hi) || (a_hi == b_hi && sign_bit(b - a))`.
    // Writes `d` only on the final `pshufd`, so any aliasing (`d == a`, `d == b`, `b == VEC_SCRATCH`) is safe.
    emit_vec_mov(asm, VecWidth::V128, t1, b, f)?;
    asm.psubq(t1, VecRm::Reg(a))?;
    emit_vec_mov(asm, VecWidth::V128, t2, a, f)?;
    asm.pcmpeqd(t2, VecRm::Reg(b))?;
    asm.pand(t1, VecRm::Reg(t2))?;
    emit_vec_mov(asm, VecWidth::V128, t2, a, f)?;
    asm.pcmpgtd(t2, VecRm::Reg(b))?;
    asm.por(t2, VecRm::Reg(t1))?;
    asm.psrad_imm(t2, 31)?;
    asm.pshufd(d, VecRm::Reg(t2), 0xF5)?;
    Ok(())
}

/// Emits `V512` `I8` variable shifts (`Shl`/`LShr`/`AShr`) using AVX-512BW `vps*vw` on even/odd bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_v512_i8_shift(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !f.avx512bw {
        return Err(CodegenError::unsupported("V512 I8 shift requires AVX-512BW"));
    }
    let (t1, _) = vec_op(alloc, inst_id, 3)?;
    let (t2, _) = vec_op(alloc, inst_id, 4)?;
    let evex = EvexConfig::new(VecWidth::V512);
    let m00ff_lbl =
        asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I16, 0x00FF));
    let m0007_lbl =
        asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I16, 0x0007));
    let m00ff_mem = VecRm::Mem(Mem::rip_label(m00ff_lbl));
    let m0007_mem = VecRm::Mem(Mem::rip_label(m0007_lbl));

    // Even bytes (low byte of each 16-bit lane).
    asm.evex_vpandd(evex, VEC_SCRATCH, rhs, m0007_mem)?;
    match op {
        VecArithOp::Shl => {
            asm.evex_vpandd(evex, t1, lhs, m00ff_mem)?;
            asm.evex_vpsllvw(evex, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpandd(evex, t1, t1, m00ff_mem)?;
        }
        VecArithOp::LShr => {
            asm.evex_vpandd(evex, t1, lhs, m00ff_mem)?;
            asm.evex_vpsrlvw(evex, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
        }
        VecArithOp::AShr => {
            asm.evex_vpsllw_imm(evex, t1, VecRm::Reg(lhs), 8)?;
            asm.evex_vpsravw(evex, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsrlw_imm(evex, t1, VecRm::Reg(t1), 8)?;
        }
        _ => unreachable!(),
    }

    // Odd bytes (high byte of each 16-bit lane).
    asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(rhs), 8)?;
    asm.evex_vpandd(evex, VEC_SCRATCH, VEC_SCRATCH, m0007_mem)?;
    match op {
        VecArithOp::Shl => {
            asm.evex_vpsrlw_imm(evex, t2, VecRm::Reg(lhs), 8)?;
            asm.evex_vpsllvw(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsllw_imm(evex, t2, VecRm::Reg(t2), 8)?;
        }
        VecArithOp::LShr => {
            asm.evex_vpsrlw_imm(evex, t2, VecRm::Reg(lhs), 8)?;
            asm.evex_vpsrlvw(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsllw_imm(evex, t2, VecRm::Reg(t2), 8)?;
        }
        VecArithOp::AShr => {
            asm.evex_vpsravw(evex, t2, lhs, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vmovdqu32_rm(evex, VEC_SCRATCH, m00ff_mem)?;
            asm.evex_vpandnd(evex, t2, VEC_SCRATCH, VecRm::Reg(t2))?;
        }
        _ => unreachable!(),
    }

    asm.evex_vpord(evex, dst, t1, VecRm::Reg(t2))?;
    Ok(())
}

/// Emits a zero-extending vector load (`(v)pmovzxbd` / `vpmovzxbw` / `vpmovzxwd`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_load_zext(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    width: VecWidth,
    src_lane: LaneType,
    dst_lane: LaneType,
    addr: VAddr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, alloc, inst_id, frame)?;
    let (dst, _) = vec_op(alloc, inst_id, addr_op_count(addr))?;
    match (src_lane, dst_lane) {
        (LaneType::I8, LaneType::I32) => {
            if f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2()) {
                asm.vpmovzxbd(width, dst, VecRm::Mem(mem))?;
            } else if width == VecWidth::V128 && f.sse41 {
                asm.pmovzxbd(dst, VecRm::Mem(mem))?;
            } else {
                return Err(CodegenError::unsupported("VecLoadZext I8->I32"));
            }
        }
        (LaneType::I8, LaneType::I16) if f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2()) => {
            asm.vpmovzxbw(width, dst, VecRm::Mem(mem))?;
        }
        (LaneType::I16, LaneType::I32) if f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2()) => {
            asm.vpmovzxwd(width, dst, VecRm::Mem(mem))?;
        }
        _ => return Err(CodegenError::unsupported("VecLoadZext lane conversion")),
    }
    Ok(())
}

/// Emits a constant-count per-lane vector shift (`(v)psllw/d/q`, `(v)psrlw/d/q`, `(v)psraw/d`,
/// plus compact 2-3 instruction `I64` `AShr` sequences avoiding variable-shift emulation).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_shift_imm(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    imm: u8,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    let use_vex = f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2());
    if lane == LaneType::I8 && matches!(op, VecArithOp::Shl | VecArithOp::LShr) {
        return super::simd_const::emit_vec_shift_imm_i8(asm, op, width, dst, src, imm, f);
    }
    if op == VecArithOp::AShr && lane == LaneType::I64 {
        let k = imm & 63;
        if k == 0 {
            if dst != src {
                emit_vec_mov(asm, width, dst, src, f)?;
            }
        } else if k == 63 {
            // Sign-bit broadcast per 64-bit lane: arithmetic-shift each 32-bit half by 31
            // and duplicate the high dword (`[1, 1, 3, 3]` = `0xF5`) into both halves.
            if use_vex {
                asm.vpsrad_imm(width, dst, src, 31)?;
                asm.vpshufd(width, dst, VecRm::Reg(dst), 0xF5)?;
            } else {
                if dst != src {
                    emit_vec_mov(asm, width, dst, src, f)?;
                }
                asm.psrad_imm(dst, 31)?;
                asm.pshufd(dst, VecRm::Reg(dst), 0xF5)?;
            }
        } else {
            // Exact constant arithmetic right shift via unsigned bias:
            // `x >>s k == ((x ^ 2^63) >>u k) - (2^63 >>u k)` for all 64-bit signed `x` and `1 <= k <= 62`.
            let sign_bit = 1u64 << 63;
            let shifted_bias = sign_bit >> k;
            let bias_lbl = asm.add_const_pool(
                width.bytes(),
                splat_lane_bytes(width, LaneType::I64, sign_bit),
            );
            let sub_lbl = asm.add_const_pool(
                width.bytes(),
                splat_lane_bytes(width, LaneType::I64, shifted_bias),
            );
            let bias_mem = VecRm::Mem(Mem::rip_label(bias_lbl));
            let sub_mem = VecRm::Mem(Mem::rip_label(sub_lbl));
            if use_vex {
                asm.vpxor(width, dst, src, bias_mem)?;
                asm.vpsrlq_imm(width, dst, dst, k)?;
                asm.vpsubq(width, dst, dst, sub_mem)?;
            } else {
                if dst != src {
                    emit_vec_mov(asm, width, dst, src, f)?;
                }
                asm.pxor(dst, bias_mem)?;
                asm.psrlq_imm(dst, k)?;
                asm.psubq(dst, sub_mem)?;
            }
        }
        return Ok(());
    }
    if use_vex {
        match (op, lane) {
            (VecArithOp::Shl, LaneType::I16) => asm.vpsllw_imm(width, dst, src, imm)?,
            (VecArithOp::Shl, LaneType::I32) => asm.vpslld_imm(width, dst, src, imm)?,
            (VecArithOp::Shl, LaneType::I64) => asm.vpsllq_imm(width, dst, src, imm)?,
            (VecArithOp::LShr, LaneType::I16) => asm.vpsrlw_imm(width, dst, src, imm)?,
            (VecArithOp::LShr, LaneType::I32) => asm.vpsrld_imm(width, dst, src, imm)?,
            (VecArithOp::LShr, LaneType::I64) => asm.vpsrlq_imm(width, dst, src, imm)?,
            (VecArithOp::AShr, LaneType::I16) => asm.vpsraw_imm(width, dst, src, imm)?,
            (VecArithOp::AShr, LaneType::I32) => asm.vpsrad_imm(width, dst, src, imm)?,
            _ => return Err(CodegenError::unsupported("VecShiftImm op/lane")),
        }
    } else {
        if dst != src {
            emit_vec_mov(asm, width, dst, src, f)?;
        }
        match (op, lane) {
            (VecArithOp::Shl, LaneType::I16) => asm.psllw_imm(dst, imm)?,
            (VecArithOp::Shl, LaneType::I32) => asm.pslld_imm(dst, imm)?,
            (VecArithOp::Shl, LaneType::I64) => asm.psllq_imm(dst, imm)?,
            (VecArithOp::LShr, LaneType::I16) => asm.psrlw_imm(dst, imm)?,
            (VecArithOp::LShr, LaneType::I32) => asm.psrld_imm(dst, imm)?,
            (VecArithOp::LShr, LaneType::I64) => asm.psrlq_imm(dst, imm)?,
            (VecArithOp::AShr, LaneType::I16) => asm.psraw_imm(dst, imm)?,
            (VecArithOp::AShr, LaneType::I32) => asm.psrad_imm(dst, imm)?,
            _ => return Err(CodegenError::unsupported("VecShiftImm SSE op/lane")),
        }
    }
    Ok(())
}

/// Emits a single `(v)pmuludq` or `(v)pmuldq` for widening 32x32->64 vector multiply.
pub(super) fn emit_vec_mul_low32_to_64(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    signed: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    let (rhs, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    if f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2()) {
        if signed {
            asm.vpmuldq(width, dst, lhs, VecRm::Reg(rhs))?;
        } else {
            asm.vpmuludq(width, dst, lhs, VecRm::Reg(rhs))?;
        }
    } else {
        let src_rhs = if dst == lhs {
            rhs
        } else if dst == rhs {
            lhs
        } else {
            emit_vec_mov(asm, width, dst, lhs, f)?;
            rhs
        };
        if signed {
            asm.pmuldq(dst, VecRm::Reg(src_rhs))?;
        } else {
            asm.pmuludq(dst, VecRm::Reg(src_rhs))?;
        }
    }
    Ok(())
}

/// Emits `(v)cmpss` / `(v)cmpsd` producing an XMM lane mask without touching EFLAGS or GPRs.
pub(super) fn emit_scalar_fp_cmp_mask(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    imm: u8,
    double: bool,
    rhs_bits: Option<u64>,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    if let Some(bits) = rhs_bits {
        let (dst, _) = vec_op(alloc, inst_id, 1)?;
        let lbl = if double {
            asm.add_const_pool(8, bits.to_le_bytes().to_vec())
        } else {
            asm.add_const_pool(4, (bits as u32).to_le_bytes().to_vec())
        };
        let mem = VecRm::Mem(Mem::rip_label(lbl));
        if f.supports_avx() {
            if double {
                asm.vcmpsd(dst, lhs, mem, imm)?;
            } else {
                asm.vcmpss(dst, lhs, mem, imm)?;
            }
        } else {
            if dst != lhs {
                asm.movaps_rm(dst, VecRm::Reg(lhs))?;
            }
            if double {
                asm.cmpsd(dst, mem, imm)?;
            } else {
                asm.cmpss(dst, mem, imm)?;
            }
        }
        return Ok(());
    }
    let (rhs, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    if f.supports_avx() {
        if double {
            asm.vcmpsd(dst, lhs, VecRm::Reg(rhs), imm)?;
        } else {
            asm.vcmpss(dst, lhs, VecRm::Reg(rhs), imm)?;
        }
    } else {
        let src_rhs = if dst == lhs {
            rhs
        } else if dst != rhs {
            asm.movaps_rm(dst, VecRm::Reg(lhs))?;
            rhs
        } else {
            asm.movaps_rm(VEC_SCRATCH, VecRm::Reg(rhs))?;
            asm.movaps_rm(dst, VecRm::Reg(lhs))?;
            VEC_SCRATCH
        };
        if double {
            asm.cmpsd(dst, VecRm::Reg(src_rhs), imm)?;
        } else {
            asm.cmpss(dst, VecRm::Reg(src_rhs), imm)?;
        }
    }
    Ok(())
}

/// Emits pure-XMM scalar FP blend (`zero_arm`: `0` = full blend, `1` = `mask & tv`, `2` = `~mask & fv`).
pub(super) fn emit_scalar_fp_blend(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    double: bool,
    zero_arm: u8,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (mask, _) = vec_op(alloc, inst_id, 0)?;
    if zero_arm == 1 {
        let (tv, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        if f.supports_avx() {
            asm.vandps(VecWidth::V128, dst, mask, VecRm::Reg(tv))?;
        } else {
            let rhs = if dst == mask {
                tv
            } else if dst == tv {
                mask
            } else {
                asm.movaps_rm(dst, VecRm::Reg(mask))?;
                tv
            };
            if double {
                asm.andpd(dst, VecRm::Reg(rhs))?;
            } else {
                asm.andps(dst, VecRm::Reg(rhs))?;
            }
        }
        return Ok(());
    }
    if zero_arm == 2 {
        let (fv, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        if f.supports_avx() {
            asm.vandnps(VecWidth::V128, dst, mask, VecRm::Reg(fv))?;
        } else if dst == mask {
            if double {
                asm.andnpd(dst, VecRm::Reg(fv))?;
            } else {
                asm.andnps(dst, VecRm::Reg(fv))?;
            }
        } else if dst != fv {
            asm.movaps_rm(dst, VecRm::Reg(mask))?;
            if double {
                asm.andnpd(dst, VecRm::Reg(fv))?;
            } else {
                asm.andnps(dst, VecRm::Reg(fv))?;
            }
        } else {
            asm.movaps_rm(VEC_SCRATCH, VecRm::Reg(mask))?;
            if double {
                asm.andnpd(VEC_SCRATCH, VecRm::Reg(fv))?;
            } else {
                asm.andnps(VEC_SCRATCH, VecRm::Reg(fv))?;
            }
            asm.movaps_rm(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        return Ok(());
    }
    let (tv, _) = vec_op(alloc, inst_id, 1)?;
    let (fv, _) = vec_op(alloc, inst_id, 2)?;
    let (dst, _) = vec_op(alloc, inst_id, 3)?;
    if f.supports_avx() {
        if double {
            asm.vblendvpd(VecWidth::V128, dst, fv, VecRm::Reg(tv), mask)?;
        } else {
            asm.vblendvps(VecWidth::V128, dst, fv, VecRm::Reg(tv), mask)?;
        }
    } else {
        asm.movaps_rm(VEC_SCRATCH, VecRm::Reg(mask))?;
        if double {
            asm.andnpd(VEC_SCRATCH, VecRm::Reg(fv))?;
            if dst == mask {
                asm.andpd(dst, VecRm::Reg(tv))?;
            } else if dst == tv {
                asm.andpd(dst, VecRm::Reg(mask))?;
            } else {
                asm.movaps_rm(dst, VecRm::Reg(mask))?;
                asm.andpd(dst, VecRm::Reg(tv))?;
            }
            asm.orpd(dst, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            asm.andnps(VEC_SCRATCH, VecRm::Reg(fv))?;
            if dst == mask {
                asm.andps(dst, VecRm::Reg(tv))?;
            } else if dst == tv {
                asm.andps(dst, VecRm::Reg(mask))?;
            } else {
                asm.movaps_rm(dst, VecRm::Reg(mask))?;
                asm.andps(dst, VecRm::Reg(tv))?;
            }
            asm.orps(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    }
    Ok(())
}

/// Emits a scalar `f32`/`f64` constant load (`xorps`/`vpxor` for +0.0, RIP-relative
/// `(v)movss`/`(v)movsd` for `xmm0..xmm15`, or 16B-padded EVEX load for `xmm16..xmm31`).
pub(super) fn emit_scalar_fp_const(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    double: bool,
    bits: u64,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (dst, _) = vec_op(alloc, inst_id, 0)?;
    if bits == 0 {
        emit_vec_zero(asm, VecWidth::V128, dst, f)?;
    } else if dst.enc() < 16 {
        if double {
            let lbl = asm.add_const_pool(8, bits.to_le_bytes().to_vec());
            asm.movsd_rm_vex(dst, Mem::rip_label(lbl), f.supports_avx())?;
        } else {
            let lbl = asm.add_const_pool(4, (bits as u32).to_le_bytes().to_vec());
            asm.movss_rm_vex(dst, Mem::rip_label(lbl), f.supports_avx())?;
        }
    } else {
        let mut buf = vec![0u8; 16];
        if double {
            buf[..8].copy_from_slice(&bits.to_le_bytes());
            let lbl = asm.add_const_pool(16, buf);
            asm.evex_vmovdqu64_rm(EvexConfig::new(VecWidth::V128), dst, VecRm::Mem(Mem::rip_label(lbl)))?;
        } else {
            buf[..4].copy_from_slice(&(bits as u32).to_le_bytes());
            let lbl = asm.add_const_pool(16, buf);
            asm.evex_vmovdqu32_rm(EvexConfig::new(VecWidth::V128), dst, VecRm::Mem(Mem::rip_label(lbl)))?;
        }
    }
    Ok(())
}

fn emit_scalar_fp_mem_raw(
    asm: &mut Assembler,
    op: ScalarFpOp,
    double: bool,
    dst: VecReg,
    src: VecReg,
    mem: VecRm,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if f.supports_avx() {
        match (op, double) {
            (ScalarFpOp::Add, true) => asm.vaddsd(dst, src, mem)?,
            (ScalarFpOp::Add, false) => asm.vaddss(dst, src, mem)?,
            (ScalarFpOp::Sub, true) => asm.vsubsd(dst, src, mem)?,
            (ScalarFpOp::Sub, false) => asm.vsubss(dst, src, mem)?,
            (ScalarFpOp::Mul, true) => asm.vmulsd(dst, src, mem)?,
            (ScalarFpOp::Mul, false) => asm.vmulss(dst, src, mem)?,
            (ScalarFpOp::Div, true) => asm.vdivsd(dst, src, mem)?,
            (ScalarFpOp::Div, false) => asm.vdivss(dst, src, mem)?,
            (ScalarFpOp::HwMin, true) => asm.vminsd(dst, src, mem)?,
            (ScalarFpOp::HwMin, false) => asm.vminss(dst, src, mem)?,
            (ScalarFpOp::HwMax, true) => asm.vmaxsd(dst, src, mem)?,
            (ScalarFpOp::HwMax, false) => asm.vmaxss(dst, src, mem)?,
            _ => return Err(CodegenError::unsupported("ScalarFpMem op")),
        }
    } else {
        if dst != src {
            asm.movaps_rm(dst, VecRm::Reg(src))?;
        }
        match (op, double) {
            (ScalarFpOp::Add, true) => asm.addsd(dst, mem)?,
            (ScalarFpOp::Add, false) => asm.addss(dst, mem)?,
            (ScalarFpOp::Sub, true) => asm.subsd(dst, mem)?,
            (ScalarFpOp::Sub, false) => asm.subss(dst, mem)?,
            (ScalarFpOp::Mul, true) => asm.mulsd(dst, mem)?,
            (ScalarFpOp::Mul, false) => asm.mulss(dst, mem)?,
            (ScalarFpOp::Div, true) => asm.divsd(dst, mem)?,
            (ScalarFpOp::Div, false) => asm.divss(dst, mem)?,
            (ScalarFpOp::HwMin, true) => asm.minsd(dst, mem)?,
            (ScalarFpOp::HwMin, false) => asm.minss(dst, mem)?,
            (ScalarFpOp::HwMax, true) => asm.maxsd(dst, mem)?,
            (ScalarFpOp::HwMax, false) => asm.maxss(dst, mem)?,
            _ => return Err(CodegenError::unsupported("ScalarFpMem op")),
        }
    }
    Ok(())
}

/// Emits a 1-instruction RIP-relative constant scalar FP binary op (`(v)add/sub/mul/div/min/max{ss,sd}`).
pub(super) fn emit_scalar_fp_imm(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: ScalarFpOp,
    double: bool,
    bits: u64,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    let lbl = if double {
        asm.add_const_pool(8, bits.to_le_bytes().to_vec())
    } else {
        asm.add_const_pool(4, (bits as u32).to_le_bytes().to_vec())
    };
    emit_scalar_fp_mem_raw(asm, op, double, dst, src, VecRm::Mem(Mem::rip_label(lbl)), f)
}

/// Emits a 1-instruction memory-operand scalar FP binary op (`(v)add/sub/mul/div/min/max{ss,sd} mem, %xmm`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_scalar_fp_mem(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    op: ScalarFpOp,
    double: bool,
    addr: VAddr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, alloc, inst_id, frame)?;
    let n = addr_op_count(addr);
    let (src, _) = vec_op(alloc, inst_id, n)?;
    let (dst, _) = vec_op(alloc, inst_id, n + 1)?;
    emit_scalar_fp_mem_raw(asm, op, double, dst, src, VecRm::Mem(mem), f)
}

fn emit_ucomi_mem_raw(
    asm: &mut Assembler,
    double: bool,
    lhs: VecReg,
    mem: VecRm,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if f.supports_avx() {
        if double {
            asm.vucomisd(lhs, mem)?;
        } else {
            asm.vucomiss(lhs, mem)?;
        }
    } else if double {
        asm.ucomisd(lhs, mem)?;
    } else {
        asm.ucomiss(lhs, mem)?;
    }
    Ok(())
}

/// Emits `(v)ucomi{ss,sd}` with a RIP-relative constant second operand.
pub(super) fn emit_ucomi_imm(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    double: bool,
    bits: u64,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    let lbl = if double {
        asm.add_const_pool(8, bits.to_le_bytes().to_vec())
    } else {
        asm.add_const_pool(4, (bits as u32).to_le_bytes().to_vec())
    };
    emit_ucomi_mem_raw(asm, double, lhs, VecRm::Mem(Mem::rip_label(lbl)), f)
}

/// Emits `(v)ucomi{ss,sd}` with a memory second operand.
pub(super) fn emit_ucomi_mem(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    double: bool,
    addr: VAddr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, alloc, inst_id, frame)?;
    let (lhs, _) = vec_op(alloc, inst_id, addr_op_count(addr))?;
    emit_ucomi_mem_raw(asm, double, lhs, VecRm::Mem(mem), f)
}

/// Direct XMM-to-XMM `VecInsertLane` fast path for 128-bit `f64` (lanes 0 & 1, SSE2 + AVX)
/// and baseline SSE2 `f32` lane 0, avoiding XMM->GPR->XMM domain-crossing roundtrips.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_vec_insert_lane_fp_v128(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    lane: LaneType,
    index: u8,
    vec_in: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<bool, CodegenError> {
    if vec_in.enc() >= 16 || dst.enc() >= 16 {
        return Ok(false);
    }
    match lane {
        LaneType::F64 => {
            let (s, _) = vec_op(alloc, inst_id, 1)?;
            if s.enc() >= 16 {
                return Ok(false);
            }
            if f.supports_avx() {
                if index == 1 {
                    asm.vshufpd(VecWidth::V128, dst, vec_in, VecRm::Reg(s), 0)?;
                } else {
                    asm.vshufpd(VecWidth::V128, dst, s, VecRm::Reg(vec_in), 2)?;
                }
                return Ok(true);
            }
            let src_reg = if dst == s && dst != vec_in {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, s, f)?;
                VEC_SCRATCH
            } else {
                s
            };
            emit_vec_mov(asm, VecWidth::V128, dst, vec_in, f)?;
            if index == 1 {
                asm.shufpd(dst, VecRm::Reg(src_reg), 0)?;
            } else {
                asm.movsd_rm(dst, VecRm::Reg(src_reg))?;
            }
            Ok(true)
        }
        LaneType::F32 if f.supports_avx() && index < 4 => {
            let (s, _) = vec_op(alloc, inst_id, 1)?;
            if s.enc() >= 16 { return Ok(false); }
            if index == 0 { asm.vmovss_rr(dst, vec_in, s)?; } else { asm.vinsertps(dst, vec_in, VecRm::Reg(s), index << 4)?; }
            Ok(true)
        }
        LaneType::F32 if index == 0 && !f.supports_avx() => {
            let (s, _) = vec_op(alloc, inst_id, 1)?;
            if s.enc() >= 16 {
                return Ok(false);
            }
            let src_reg = if dst == s && dst != vec_in {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, s, f)?;
                VEC_SCRATCH
            } else {
                s
            };
            emit_vec_mov(asm, VecWidth::V128, dst, vec_in, f)?;
            asm.movss_rm(dst, VecRm::Reg(src_reg))?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Emits 128-bit `F32`/`F64` vector square root using VEX `vsqrtps`/`vsqrtpd` when AVX is
/// enabled (avoiding legacy SSE-to-AVX transition penalties inside `.__wz_v3` functions).
pub(super) fn emit_vec_sqrt_v128(
    asm: &mut Assembler,
    lane: LaneType,
    dst: VecReg,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match (lane, f.supports_avx()) {
        (LaneType::F32, true) => asm.vsqrtps(VecWidth::V128, dst, VecRm::Reg(src))?,
        (LaneType::F32, false) => asm.sqrtps(dst, VecRm::Reg(src))?,
        (LaneType::F64, true) => asm.vsqrtpd(VecWidth::V128, dst, VecRm::Reg(src))?,
        (LaneType::F64, false) => asm.sqrtpd(dst, VecRm::Reg(src))?,
        _ => return Err(CodegenError::unsupported("v128 vector sqrt lane")),
    }
    Ok(())
}

/// Domain-aware vector constant materialization (`vxorps`/`vmovups` for FP, `vpxor`/`vmovdqu` for INT).
pub(super) fn emit_vec_const(
    asm: &mut Assembler,
    width: VecWidth,
    fp: bool,
    dst: VecReg,
    bytes: &[u8; 64],
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let n = width.bytes() as usize;
    if bytes[..n].iter().all(|&b| b == 0) {
        if fp && dst.enc() < 16 && width != VecWidth::V512 {
            if f.supports_avx() {
                asm.vxorps(VecWidth::V128, dst, dst, VecRm::Reg(dst))?;
            } else {
                asm.xorps(dst, VecRm::Reg(dst))?;
            }
            return Ok(());
        }
        return emit_vec_zero(asm, width, dst, f);
    }
    if fp && dst.enc() < 16 && width != VecWidth::V512 {
        let lbl = asm.add_const_pool(width.bytes(), bytes[..n].to_vec());
        let rm = VecRm::Mem(Mem::rip_label(lbl));
        if f.supports_avx() {
            asm.vmovups_rm(width, dst, rm)?;
        } else {
            asm.movups_rm(dst, rm)?;
        }
        return Ok(());
    }
    super::shuffle::emit_vec_load_pool(asm, width, dst, bytes[..n].to_vec(), f)
}

/// Domain-aware vector memory load (`(v)movaps`/`(v)movups` for FP, `(v)movdqa`/`(v)movdqu` for INT).
pub(super) fn emit_vec_load(
    asm: &mut Assembler,
    width: VecWidth,
    aligned: bool,
    fp: bool,
    dst: VecReg,
    mem: Mem,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let rm = VecRm::Mem(mem);
    match width {
        VecWidth::V128 => match (f.supports_avx(), fp, aligned) {
            (true, true, true) => asm.vmovaps_rm(VecWidth::V128, dst, rm)?,
            (true, true, false) => asm.vmovups_rm(VecWidth::V128, dst, rm)?,
            (true, false, true) => asm.vmovdqa_rm(VecWidth::V128, dst, rm)?,
            (true, false, false) => asm.vmovdqu_rm(VecWidth::V128, dst, rm)?,
            (false, true, true) => asm.movaps_rm(dst, rm)?,
            (false, true, false) => asm.movups_rm(dst, rm)?,
            (false, false, true) => asm.movdqa_rm(dst, rm)?,
            (false, false, false) => asm.movdqu_rm(dst, rm)?,
        },
        VecWidth::V256 => match (fp, aligned) {
            (true, true) => asm.vmovaps_rm(VecWidth::V256, dst, rm)?,
            (true, false) => asm.vmovups_rm(VecWidth::V256, dst, rm)?,
            (false, true) => asm.vmovdqa_rm(VecWidth::V256, dst, rm)?,
            (false, false) => asm.vmovdqu_rm(VecWidth::V256, dst, rm)?,
        },
        VecWidth::V512 => {
            let cfg = EvexConfig::new(VecWidth::V512);
            match (fp, aligned) {
                (true, true) => asm.evex_vmovaps_rm(cfg, dst, rm)?,
                (false, true) => asm.evex_vmovdqa64_rm(cfg, dst, rm)?,
                (_, false) => asm.evex_vmovdqu32_rm(cfg, dst, rm)?,
            }
        }
    }
    Ok(())
}

/// Domain-aware vector memory store (`(v)movaps`/`(v)movups` for FP, `(v)movdqa`/`(v)movdqu` for INT).
pub(super) fn emit_vec_store(
    asm: &mut Assembler,
    width: VecWidth,
    aligned: bool,
    fp: bool,
    mem: Mem,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => match (f.supports_avx(), fp, aligned) {
            (true, true, true) => asm.vmovaps_mr(VecWidth::V128, mem, src)?,
            (true, true, false) => asm.vmovups_mr(VecWidth::V128, mem, src)?,
            (true, false, true) => asm.vmovdqa_mr(VecWidth::V128, mem, src)?,
            (true, false, false) => asm.vmovdqu_mr(VecWidth::V128, mem, src)?,
            (false, true, true) => asm.movaps_mr(mem, src)?,
            (false, true, false) => asm.movups_mr(mem, src)?,
            (false, false, true) => asm.movdqa_mr(mem, src)?,
            (false, false, false) => asm.movdqu_mr(mem, src)?,
        },
        VecWidth::V256 => match (fp, aligned) {
            (true, true) => asm.vmovaps_mr(VecWidth::V256, mem, src)?,
            (true, false) => asm.vmovups_mr(VecWidth::V256, mem, src)?,
            (false, true) => asm.vmovdqa_mr(VecWidth::V256, mem, src)?,
            (false, false) => asm.vmovdqu_mr(VecWidth::V256, mem, src)?,
        },
        VecWidth::V512 => {
            let cfg = EvexConfig::new(VecWidth::V512);
            match (fp, aligned) {
                (true, true) => asm.evex_vmovaps_mr(cfg, mem, src)?,
                (false, true) => asm.evex_vmovdqa64_mr(cfg, mem, src)?,
                (_, false) => asm.evex_vmovdqu32_mr(cfg, mem, src)?,
            }
        }
    }
    Ok(())
}
