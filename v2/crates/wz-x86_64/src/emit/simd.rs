//! Wide-SIMD (`V128` / `V256` / `V512`) machine-code emission for `wz-x86_64`
//! (`07-wz-x86_64.md` §2).

#[path = "shuffle.rs"]
mod shuffle;

use wz_ir::{FCmpPred, ICmpPred, LaneType};
use wz_regalloc::{AllocOutput, Inst};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp as EncAluOp, EvexConfig, ShiftOp as EncShiftOp};
use crate::enc::regs::{Cc, EvexMask, GprRm, GprSize, Mem, VecReg, VecRm, VecWidth};
use crate::frame::FrameLayout;
use crate::regs::{SCRATCH_GPR_EMIT, SCRATCH_KREG};
use crate::vcode::{MKind, VecArithOp, VecCmpPred, VecReduceOp};

use super::{EmitConfig, gpr_op, resolve_vaddr, vec_op};
use shuffle::{emit_shuffle_plan, emit_vec_load_pool, emit_vec_mov, emit_vec_zero};

/// Reserved SIMD scratch register (`xmm15`/`ymm15`/`zmm15` from `regs.rs`).
const VEC_SCRATCH: VecReg = VecReg(15);

/// Emits any SIMD [`MKind`] variant, returning `Ok(true)` if handled or `Ok(false)` for scalar ops.
pub(super) fn emit_simd_inst(
    asm: &mut Assembler,
    inst_id: Inst,
    kind: &MKind,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    cfg: &EmitConfig,
) -> Result<bool, CodegenError> {
    let f = cfg.features;
    match kind {
        MKind::VecConst { width, bytes } => {
            let (dst, _) = vec_op(alloc, inst_id, 0)?;
            let n = width.bytes() as usize;
            if bytes[..n].iter().all(|&b| b == 0) {
                emit_vec_zero(asm, *width, dst, f)?;
            } else {
                emit_vec_load_pool(asm, *width, dst, bytes[..n].to_vec(), f)?;
            }
            Ok(true)
        }
        MKind::VecLoad {
            width,
            aligned,
            addr,
        } => {
            let mem = resolve_vaddr(*addr, alloc, inst_id, frame)?;
            let dst_idx = addr_op_count(*addr);
            let (dst, _) = vec_op(alloc, inst_id, dst_idx)?;
            emit_vec_load(asm, *width, *aligned, dst, mem, f)?;
            Ok(true)
        }
        MKind::VecStore {
            width,
            aligned,
            addr,
        } => {
            let mem = resolve_vaddr(*addr, alloc, inst_id, frame)?;
            let val_idx = addr_op_count(*addr);
            let (src, _) = vec_op(alloc, inst_id, val_idx)?;
            emit_vec_store(asm, *width, *aligned, mem, src, f)?;
            Ok(true)
        }
        MKind::VecMaskedLoad { width, lane } => {
            let ptr = gpr_op(alloc, inst_id, 0)?;
            let (mask, _) = vec_op(alloc, inst_id, 1)?;
            let (passthru, _) = vec_op(alloc, inst_id, 2)?;
            let (dst, _) = vec_op(alloc, inst_id, 3)?;
            emit_vec_masked_load(asm, *width, *lane, dst, ptr, mask, passthru, f)?;
            Ok(true)
        }
        MKind::VecMaskedStore { width, lane } => {
            let ptr = gpr_op(alloc, inst_id, 0)?;
            let (mask, _) = vec_op(alloc, inst_id, 1)?;
            let (val, _) = vec_op(alloc, inst_id, 2)?;
            emit_vec_masked_store(asm, *width, *lane, ptr, mask, val, f)?;
            Ok(true)
        }
        MKind::VecSplat { width, lane } => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            emit_vec_splat(asm, inst_id, alloc, *width, *lane, dst, f)?;
            Ok(true)
        }
        MKind::VecExtractLane { width, lane, index } => {
            let (src, _) = vec_op(alloc, inst_id, 0)?;
            emit_vec_extract_lane(asm, inst_id, alloc, *width, *lane, *index, src, f)?;
            Ok(true)
        }
        MKind::VecInsertLane { width, lane, index } => {
            let (vec_in, _) = vec_op(alloc, inst_id, 0)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            emit_vec_insert_lane(asm, inst_id, alloc, *width, *lane, *index, vec_in, dst, f)?;
            Ok(true)
        }
        MKind::VecShuffle { width, plan } => {
            let (v0, _) = vec_op(alloc, inst_id, 0)?;
            let (v1, _) = vec_op(alloc, inst_id, 1)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            emit_shuffle_plan(asm, dst, v0, v1, *width, plan, f)?;
            Ok(true)
        }
        MKind::VecMovemask { width, lane } => {
            let (src, _) = vec_op(alloc, inst_id, 0)?;
            let dst = gpr_op(alloc, inst_id, 1)?;
            emit_vec_movemask(asm, *width, *lane, dst, src, f)?;
            Ok(true)
        }
        MKind::VecSelect {
            width,
            lane,
            msb_select,
        } => {
            let (mask, _) = vec_op(alloc, inst_id, 0)?;
            let (tv, _) = vec_op(alloc, inst_id, 1)?;
            let (fv, _) = vec_op(alloc, inst_id, 2)?;
            let (dst, _) = vec_op(alloc, inst_id, 3)?;
            let scratch = if *msb_select {
                Some(vec_op(alloc, inst_id, 4)?.0)
            } else {
                None
            };
            emit_vec_select(
                asm,
                *width,
                *lane,
                *msb_select,
                dst,
                mask,
                tv,
                fv,
                scratch,
                f,
            )?;
            Ok(true)
        }
        MKind::VecArith { op, width, lane } => {
            emit_vec_arith(asm, inst_id, alloc, *op, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecCmp { width, lane, pred } => {
            let (lhs, _) = vec_op(alloc, inst_id, 0)?;
            let (rhs, _) = vec_op(alloc, inst_id, 1)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            emit_vec_cmp(asm, *width, *lane, *pred, dst, lhs, rhs, f)?;
            Ok(true)
        }
        MKind::VecPopcnt { width, lane } => {
            emit_vec_popcnt(asm, inst_id, alloc, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecSadZero { width, accumulate } => {
            emit_vec_sad_zero(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecUDot { width, accumulate } => {
            emit_vec_udot(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecSDot { width, accumulate } => {
            emit_vec_sdot(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecMaddWD { width, accumulate } => {
            emit_vec_maddwd(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecReduce { op, width, lane } => {
            let (src, _) = vec_op(alloc, inst_id, 0)?;
            emit_vec_reduce(asm, inst_id, alloc, *op, *width, *lane, src, f)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn addr_op_count(addr: crate::vcode::VAddr) -> usize {
    match addr {
        crate::vcode::VAddr::BaseDisp { .. } => 1,
        crate::vcode::VAddr::BaseIndexDisp { .. } => 2,
        _ => 0,
    }
}

fn emit_vec_load(
    asm: &mut Assembler,
    width: VecWidth,
    aligned: bool,
    dst: VecReg,
    mem: Mem,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            if f.supports_avx() {
                if aligned {
                    asm.vmovdqa_rm(VecWidth::V128, dst, VecRm::Mem(mem))?;
                } else {
                    asm.vmovdqu_rm(VecWidth::V128, dst, VecRm::Mem(mem))?;
                }
            } else if aligned {
                asm.movdqa_rm(dst, VecRm::Mem(mem))?;
            } else {
                asm.movdqu_rm(dst, VecRm::Mem(mem))?;
            }
        }
        VecWidth::V256 => {
            if aligned {
                asm.vmovdqa_rm(VecWidth::V256, dst, VecRm::Mem(mem))?;
            } else {
                asm.vmovdqu_rm(VecWidth::V256, dst, VecRm::Mem(mem))?;
            }
        }
        VecWidth::V512 => {
            let cfg = EvexConfig::new(VecWidth::V512);
            if aligned {
                asm.evex_vmovdqa64_rm(cfg, dst, VecRm::Mem(mem))?;
            } else {
                asm.evex_vmovdqu32_rm(cfg, dst, VecRm::Mem(mem))?;
            }
        }
    }
    Ok(())
}

fn emit_vec_store(
    asm: &mut Assembler,
    width: VecWidth,
    aligned: bool,
    mem: Mem,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            if f.supports_avx() {
                if aligned {
                    asm.vmovdqa_mr(VecWidth::V128, mem, src)?;
                } else {
                    asm.vmovdqu_mr(VecWidth::V128, mem, src)?;
                }
            } else if aligned {
                asm.movdqa_mr(mem, src)?;
            } else {
                asm.movdqu_mr(mem, src)?;
            }
        }
        VecWidth::V256 => {
            if aligned {
                asm.vmovdqa_mr(VecWidth::V256, mem, src)?;
            } else {
                asm.vmovdqu_mr(VecWidth::V256, mem, src)?;
            }
        }
        VecWidth::V512 => {
            let cfg = EvexConfig::new(VecWidth::V512);
            if aligned {
                asm.evex_vmovdqa64_mr(cfg, mem, src)?;
            } else {
                asm.evex_vmovdqu32_mr(cfg, mem, src)?;
            }
        }
    }
    Ok(())
}

fn emit_vec_splat(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match lane {
        LaneType::F32 => {
            let (s, _) = vec_op(alloc, inst_id, 0)?;
            match width {
                VecWidth::V128 if !f.supports_avx() => asm.pshufd(dst, VecRm::Reg(s), 0)?,
                VecWidth::V128 | VecWidth::V256 if f.supports_avx2() => {
                    asm.vbroadcastss(width, dst, VecRm::Reg(s))?;
                }
                VecWidth::V128 => asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(s), 0)?,
                VecWidth::V512 => {
                    asm.evex_vpbroadcastd(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(s))?;
                }
                _ => return Err(CodegenError::unsupported("V256 f32 splat without AVX2")),
            }
        }
        LaneType::F64 => {
            let (s, _) = vec_op(alloc, inst_id, 0)?;
            match width {
                VecWidth::V128 if !f.supports_avx() => asm.pshufd(dst, VecRm::Reg(s), 0x44)?,
                VecWidth::V128 => asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(s), 0x44)?,
                VecWidth::V256 if f.supports_avx2() => asm.vbroadcastsd(dst, VecRm::Reg(s))?,
                VecWidth::V512 => {
                    asm.evex_vpbroadcastq(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(s))?;
                }
                _ => return Err(CodegenError::unsupported("wide f64 splat")),
            }
        }
        LaneType::I8 | LaneType::I16 | LaneType::I32 | LaneType::I64 => {
            let g = gpr_op(alloc, inst_id, 0)?;
            if width == VecWidth::V512 && f.supports_avx512() {
                let evex = EvexConfig::new(VecWidth::V512);
                match lane {
                    LaneType::I8 if f.avx512bw => asm.evex_vpbroadcastb_gpr(evex, dst, g)?,
                    LaneType::I16 if f.avx512bw => asm.evex_vpbroadcastw_gpr(evex, dst, g)?,
                    LaneType::I8 => {
                        asm.movd_to_xmm(VEC_SCRATCH, GprRm::Reg(g))?;
                        asm.vpbroadcastb(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                        asm.evex_vpbroadcastq(evex, dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    LaneType::I16 => {
                        asm.movd_to_xmm(VEC_SCRATCH, GprRm::Reg(g))?;
                        asm.vpbroadcastw(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                        asm.evex_vpbroadcastq(evex, dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    LaneType::I32 => asm.evex_vpbroadcastd_gpr(evex, dst, g)?,
                    LaneType::I64 => asm.evex_vpbroadcastq_gpr(evex, dst, g)?,
                    _ => unreachable!(),
                }
                return Ok(());
            }
            if lane == LaneType::I64 {
                asm.movq_to_xmm(dst, GprRm::Reg(g))?;
            } else {
                asm.movd_to_xmm(dst, GprRm::Reg(g))?;
            }
            match (lane, width) {
                (LaneType::I8, VecWidth::V128 | VecWidth::V256) if f.supports_avx2() => {
                    asm.vpbroadcastb(width, dst, VecRm::Reg(dst))?;
                }
                (LaneType::I16, VecWidth::V128 | VecWidth::V256) if f.supports_avx2() => {
                    asm.vpbroadcastw(width, dst, VecRm::Reg(dst))?;
                }
                (LaneType::I32, VecWidth::V128 | VecWidth::V256) if f.supports_avx2() => {
                    asm.vpbroadcastd(width, dst, VecRm::Reg(dst))?;
                }
                (LaneType::I64, VecWidth::V128 | VecWidth::V256) if f.supports_avx2() => {
                    asm.vpbroadcastq(width, dst, VecRm::Reg(dst))?;
                }
                (LaneType::I64, VecWidth::V256) if f.supports_avx() => {
                    asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(dst), 0x44)?;
                    asm.vinsertf128(dst, dst, VecRm::Reg(dst), 1)?;
                }
                (LaneType::I8, VecWidth::V128) => {
                    asm.punpcklbw(dst, VecRm::Reg(dst))?;
                    asm.pshuflw(dst, VecRm::Reg(dst), 0)?;
                    asm.pshufd(dst, VecRm::Reg(dst), 0)?;
                }
                (LaneType::I16, VecWidth::V128) => {
                    asm.pshuflw(dst, VecRm::Reg(dst), 0)?;
                    asm.pshufd(dst, VecRm::Reg(dst), 0)?;
                }
                (LaneType::I32, VecWidth::V128) => asm.pshufd(dst, VecRm::Reg(dst), 0)?,
                (LaneType::I64, VecWidth::V128) => asm.pshufd(dst, VecRm::Reg(dst), 0x44)?,
                _ => return Err(CodegenError::unsupported("vector integer splat width")),
            }
        }
        LaneType::F16 => return Err(CodegenError::unsupported("f16 splat")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_extract_lane(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    index: u8,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let lanes_per_128 = 16 / (lane.bytes() as u8);
    let (lane_reg, sub_idx) = match width {
        VecWidth::V128 => {
            if src.enc() >= 16 {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
                (VEC_SCRATCH, index)
            } else {
                (src, index)
            }
        }
        VecWidth::V256 => {
            if index >= lanes_per_128 {
                if src.enc() >= 16 {
                    asm.evex_vextracti32x4(
                        EvexConfig::new(VecWidth::V256),
                        VecRm::Reg(VEC_SCRATCH),
                        src,
                        1,
                    )?;
                } else if f.supports_avx2() {
                    asm.vextracti128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                } else {
                    asm.vextractf128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
                }
                (VEC_SCRATCH, index - lanes_per_128)
            } else if src.enc() >= 16 {
                asm.evex_vextracti32x4(EvexConfig::new(VecWidth::V256), VecRm::Reg(VEC_SCRATCH), src, 0)?;
                (VEC_SCRATCH, index)
            } else {
                (src, index)
            }
        }
        VecWidth::V512 => {
            let quarter = index / lanes_per_128;
            let sub = index % lanes_per_128;
            asm.evex_vextracti32x4(
                EvexConfig::new(VecWidth::V512),
                VecRm::Reg(VEC_SCRATCH),
                src,
                quarter,
            )?;
            (VEC_SCRATCH, sub)
        }
    };

    match lane {
        LaneType::I8 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            if f.sse41 {
                asm.pextrb(GprRm::Reg(dst), lane_reg, sub_idx)?;
            } else {
                asm.pextrw(GprRm::Reg(dst), lane_reg, sub_idx / 2)?;
                if (sub_idx & 1) != 0 {
                    asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(dst), 8)?;
                }
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
            }
        }
        LaneType::I16 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            asm.pextrw(GprRm::Reg(dst), lane_reg, sub_idx)?;
        }
        LaneType::I32 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                asm.movd_from_xmm(GprRm::Reg(dst), lane_reg)?;
            } else if f.sse41 {
                asm.pextrd(GprRm::Reg(dst), lane_reg, sub_idx)?;
            } else {
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(lane_reg), sub_idx)?;
                asm.movd_from_xmm(GprRm::Reg(dst), VEC_SCRATCH)?;
            }
        }
        LaneType::I64 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                asm.movq_from_xmm(GprRm::Reg(dst), lane_reg)?;
            } else if f.sse41 {
                asm.pextrq(GprRm::Reg(dst), lane_reg, sub_idx)?;
            } else {
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(lane_reg), 0xEE)?;
                asm.movq_from_xmm(GprRm::Reg(dst), VEC_SCRATCH)?;
            }
        }
        LaneType::F32 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                emit_vec_mov(asm, VecWidth::V128, dst, lane_reg, f)?;
            } else if dst.enc() >= 16 {
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(lane_reg), sub_idx)?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            } else {
                asm.pshufd(dst, VecRm::Reg(lane_reg), sub_idx)?;
            }
        }
        LaneType::F64 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                emit_vec_mov(asm, VecWidth::V128, dst, lane_reg, f)?;
            } else if dst.enc() >= 16 {
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(lane_reg), 0xEE)?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            } else {
                asm.pshufd(dst, VecRm::Reg(lane_reg), 0xEE)?;
            }
        }
        LaneType::F16 => return Err(CodegenError::unsupported("f16 VecExtractLane")),
    }
    Ok(())
}

/// Inserts a scalar value held in `val_gpr` into 128-bit `dst` (`dst.enc() < 16`) at lane `sub_idx`.
/// Supports baseline SSE2 (`!f.sse41`) as well as SSE4.1+.
fn emit_vec_insert_lane_v128_from_gpr(
    asm: &mut Assembler,
    lane: LaneType,
    sub_idx: u8,
    val_gpr: crate::enc::regs::Gpr,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match lane {
        LaneType::I8 => {
            if f.sse41 {
                asm.pinsrb(dst, GprRm::Reg(val_gpr), sub_idx)?;
            } else {
                // Baseline SSE2 byte insert via 16-bit `pextrw` + byte splice + `pinsrw`.
                let word_idx = sub_idx / 2;
                let is_hi = (sub_idx & 1) != 0;
                asm.pextrw(GprRm::Reg(SCRATCH_GPR_EMIT), dst, word_idx)?;
                if is_hi {
                    asm.shift_imm(EncShiftOp::Rol, GprSize::B16, GprRm::Reg(SCRATCH_GPR_EMIT), 8)?;
                }
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 0xFF00)?;
                asm.alu_rr(EncAluOp::Or, GprSize::B8, SCRATCH_GPR_EMIT, val_gpr)?;
                if is_hi {
                    asm.shift_imm(EncShiftOp::Rol, GprSize::B16, GprRm::Reg(SCRATCH_GPR_EMIT), 8)?;
                }
                asm.pinsrw(dst, GprRm::Reg(SCRATCH_GPR_EMIT), word_idx)?;
            }
        }
        LaneType::I16 => {
            asm.pinsrw(dst, GprRm::Reg(val_gpr), sub_idx)?;
        }
        LaneType::I32 | LaneType::F32 => {
            if f.sse41 {
                asm.pinsrd(dst, GprRm::Reg(val_gpr), sub_idx)?;
            } else {
                // Baseline SSE2 32-bit insert via two 16-bit `pinsrw`s.
                asm.pinsrw(dst, GprRm::Reg(val_gpr), sub_idx * 2)?;
                if val_gpr != SCRATCH_GPR_EMIT {
                    asm.mov_rr(GprSize::B32, SCRATCH_GPR_EMIT, val_gpr)?;
                }
                asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
                asm.pinsrw(dst, GprRm::Reg(SCRATCH_GPR_EMIT), sub_idx * 2 + 1)?;
            }
        }
        LaneType::I64 | LaneType::F64 => {
            if f.sse41 {
                asm.pinsrq(dst, GprRm::Reg(val_gpr), sub_idx)?;
            } else if dst != VEC_SCRATCH {
                // Baseline SSE2 64-bit insert via `movq` + `movsd` (lane 0) / `punpcklqdq` (lane 1).
                asm.movq_to_xmm(VEC_SCRATCH, GprRm::Reg(val_gpr))?;
                if sub_idx == 0 {
                    asm.movsd_rm(dst, VecRm::Reg(VEC_SCRATCH))?;
                } else {
                    asm.punpcklqdq(dst, VecRm::Reg(VEC_SCRATCH))?;
                }
            } else {
                // When `dst == VEC_SCRATCH`, splice four 16-bit words without a second XMM scratch.
                let base_w = sub_idx * 4;
                if val_gpr != SCRATCH_GPR_EMIT {
                    asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, val_gpr)?;
                }
                asm.pinsrw(dst, GprRm::Reg(SCRATCH_GPR_EMIT), base_w)?;
                for step in 1..4u8 {
                    asm.shift_imm(EncShiftOp::Shr, GprSize::B64, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
                    asm.pinsrw(dst, GprRm::Reg(SCRATCH_GPR_EMIT), base_w + step)?;
                }
            }
        }
        LaneType::F16 => return Err(CodegenError::unsupported("f16 VecInsertLane")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_insert_lane(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    index: u8,
    vec_in: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if lane == LaneType::F16 {
        return Err(CodegenError::unsupported("f16 VecInsertLane"));
    }

    // For FP lanes, extract the scalar bits into `SCRATCH_GPR_EMIT` first so aliasing
    // between `dst`/`VEC_SCRATCH` and the scalar XMM operand can never clobber the scalar.
    let val_gpr = if matches!(lane, LaneType::F32 | LaneType::F64) {
        let (s, _) = vec_op(alloc, inst_id, 1)?;
        let s_low = if s.enc() >= 16 {
            emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, s, f)?;
            VEC_SCRATCH
        } else {
            s
        };
        if lane == LaneType::F32 {
            asm.movd_from_xmm(GprRm::Reg(SCRATCH_GPR_EMIT), s_low)?;
        } else {
            asm.movq_from_xmm(GprRm::Reg(SCRATCH_GPR_EMIT), s_low)?;
        }
        SCRATCH_GPR_EMIT
    } else {
        gpr_op(alloc, inst_id, 1)?
    };

    let lanes_per_128 = 16 / (lane.bytes() as u8);
    match width {
        VecWidth::V128 => {
            if dst.enc() >= 16 {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, vec_in, f)?;
                emit_vec_insert_lane_v128_from_gpr(asm, lane, index, val_gpr, VEC_SCRATCH, f)?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, dst, vec_in, f)?;
                emit_vec_insert_lane_v128_from_gpr(asm, lane, index, val_gpr, dst, f)?;
            }
        }
        VecWidth::V256 => {
            let half = index / lanes_per_128;
            let sub_idx = index % lanes_per_128;
            let use_evex = vec_in.enc() >= 16 || dst.enc() >= 16;
            if use_evex {
                asm.evex_vextracti32x4(
                    EvexConfig::new(VecWidth::V256),
                    VecRm::Reg(VEC_SCRATCH),
                    vec_in,
                    half,
                )?;
            } else if half == 0 {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, vec_in, f)?;
            } else if f.supports_avx2() {
                asm.vextracti128(VecRm::Reg(VEC_SCRATCH), vec_in, 1)?;
            } else {
                asm.vextractf128(VecRm::Reg(VEC_SCRATCH), vec_in, 1)?;
            }
            emit_vec_insert_lane_v128_from_gpr(asm, lane, sub_idx, val_gpr, VEC_SCRATCH, f)?;
            if use_evex {
                asm.evex_vinserti32x4(
                    EvexConfig::new(VecWidth::V256),
                    dst,
                    vec_in,
                    VecRm::Reg(VEC_SCRATCH),
                    half,
                )?;
            } else if f.supports_avx2() {
                asm.vinserti128(dst, vec_in, VecRm::Reg(VEC_SCRATCH), half)?;
            } else {
                asm.vinsertf128(dst, vec_in, VecRm::Reg(VEC_SCRATCH), half)?;
            }
        }
        VecWidth::V512 => {
            let quarter = index / lanes_per_128;
            let sub_idx = index % lanes_per_128;
            asm.evex_vextracti32x4(
                EvexConfig::new(VecWidth::V512),
                VecRm::Reg(VEC_SCRATCH),
                vec_in,
                quarter,
            )?;
            emit_vec_insert_lane_v128_from_gpr(asm, lane, sub_idx, val_gpr, VEC_SCRATCH, f)?;
            asm.evex_vinserti32x4(
                EvexConfig::new(VecWidth::V512),
                dst,
                vec_in,
                VecRm::Reg(VEC_SCRATCH),
                quarter,
            )?;
        }
    }
    Ok(())
}

fn emit_mask_vec_to_kreg(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    mask: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let evex = EvexConfig::new(width);
    match lane {
        LaneType::I8 if f.avx512bw => asm.evex_vpmovb2m(evex, SCRATCH_KREG, mask)?,
        LaneType::I16 if f.avx512bw => asm.evex_vpmovw2m(evex, SCRATCH_KREG, mask)?,
        LaneType::I32 | LaneType::F32 => {
            emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
            asm.evex_vpcmpd(evex, SCRATCH_KREG, mask, VecRm::Reg(VEC_SCRATCH), 1)?;
        }
        LaneType::I64 | LaneType::F64 => {
            emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
            asm.evex_vpcmpq(evex, SCRATCH_KREG, mask, VecRm::Reg(VEC_SCRATCH), 1)?;
        }
        _ => return Err(CodegenError::unsupported("EVEX mask conversion lane")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_masked_load(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    ptr: crate::enc::regs::Gpr,
    mask: VecReg,
    passthru: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    // Convert `mask` to `k7` before overwriting `dst` in case `dst == mask`.
    emit_mask_vec_to_kreg(asm, width, lane, mask, f)?;
    if dst != passthru {
        emit_vec_mov(asm, width, dst, passthru, f)?;
    }
    let mcfg = EvexConfig::new(width).with_mask(EvexMask::merge(SCRATCH_KREG));
    let rm = VecRm::Mem(Mem::base(ptr, 0));
    match lane {
        LaneType::I8 => asm.evex_vmovdqu8_rm(mcfg, dst, rm)?,
        LaneType::I16 => asm.evex_vmovdqu16_rm(mcfg, dst, rm)?,
        LaneType::I32 | LaneType::F32 => asm.evex_vmovdqu32_rm(mcfg, dst, rm)?,
        LaneType::I64 | LaneType::F64 => asm.evex_vmovdqu64_rm(mcfg, dst, rm)?,
        LaneType::F16 => return Err(CodegenError::unsupported("f16 VecMaskedLoad")),
    }
    Ok(())
}

fn emit_vec_masked_store(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    ptr: crate::enc::regs::Gpr,
    mask: VecReg,
    val: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    emit_mask_vec_to_kreg(asm, width, lane, mask, f)?;
    let mcfg = EvexConfig::new(width).with_mask(EvexMask::merge(SCRATCH_KREG));
    let mem = Mem::base(ptr, 0);
    match lane {
        LaneType::I8 => asm.evex_vmovdqu8_mr(mcfg, mem, val)?,
        LaneType::I16 => asm.evex_vmovdqu16_mr(mcfg, mem, val)?,
        LaneType::I32 | LaneType::F32 => asm.evex_vmovdqu32_mr(mcfg, mem, val)?,
        LaneType::I64 | LaneType::F64 => asm.evex_vmovdqu64_mr(mcfg, mem, val)?,
        LaneType::F16 => return Err(CodegenError::unsupported("f16 VecMaskedStore")),
    }
    Ok(())
}

fn emit_vec_movemask(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    dst: crate::enc::regs::Gpr,
    src: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match (lane, width) {
        (LaneType::I8, VecWidth::V128) => {
            if f.supports_avx() {
                asm.vpmovmskb(VecWidth::V128, dst, src)?;
            } else {
                asm.pmovmskb(dst, src)?;
            }
        }
        (LaneType::I8, VecWidth::V256) if f.supports_avx2() => {
            asm.vpmovmskb(VecWidth::V256, dst, src)?;
        }
        (LaneType::I32 | LaneType::F32, VecWidth::V128) => {
            if f.supports_avx() {
                asm.vmovmskps(VecWidth::V128, dst, src)?;
            } else {
                asm.movmskps(dst, src)?;
            }
        }
        (LaneType::I32 | LaneType::F32, VecWidth::V256) if f.supports_avx() => {
            asm.vmovmskps(VecWidth::V256, dst, src)?;
        }
        (LaneType::I64 | LaneType::F64, VecWidth::V128) => {
            if f.supports_avx() {
                asm.vmovmskpd(VecWidth::V128, dst, src)?;
            } else {
                asm.movmskpd(dst, src)?;
            }
        }
        (LaneType::I64 | LaneType::F64, VecWidth::V256) if f.supports_avx() => {
            asm.vmovmskpd(VecWidth::V256, dst, src)?;
        }
        (LaneType::I16, VecWidth::V512) if f.supports_avx512() && f.avx512bw => {
            let evex = EvexConfig::new(VecWidth::V512);
            asm.evex_vpmovw2m(evex, SCRATCH_KREG, src)?;
            asm.kmovq_rk(dst, SCRATCH_KREG);
        }
        (
            LaneType::I8 | LaneType::I32 | LaneType::F32 | LaneType::I64 | LaneType::F64,
            VecWidth::V512,
        ) if f.supports_avx512() => {
            let bits_per_quarter: u8 = match lane {
                LaneType::I8 => 16,
                LaneType::I32 | LaneType::F32 => 4,
                LaneType::I64 | LaneType::F64 => 2,
                _ => unreachable!(),
            };
            let evex = EvexConfig::new(VecWidth::V512);
            for q in 0..4u8 {
                asm.evex_vextracti32x4(evex, VecRm::Reg(VEC_SCRATCH), src, q)?;
                let target = if q == 0 { dst } else { SCRATCH_GPR_EMIT };
                match lane {
                    LaneType::I8 => asm.vpmovmskb(VecWidth::V128, target, VEC_SCRATCH)?,
                    LaneType::I32 | LaneType::F32 => {
                        asm.vmovmskps(VecWidth::V128, target, VEC_SCRATCH)?;
                    }
                    LaneType::I64 | LaneType::F64 => {
                        asm.vmovmskpd(VecWidth::V128, target, VEC_SCRATCH)?;
                    }
                    _ => unreachable!(),
                }
                if q > 0 {
                    asm.shift_imm(
                        EncShiftOp::Shl,
                        GprSize::B64,
                        GprRm::Reg(SCRATCH_GPR_EMIT),
                        q * bits_per_quarter,
                    )?;
                    asm.alu_rr(EncAluOp::Or, GprSize::B64, dst, SCRATCH_GPR_EMIT)?;
                }
            }
        }
        _ => return Err(CodegenError::unsupported("VecMovemask lane/width")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_select(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    msb_select: bool,
    dst: VecReg,
    mask: VecReg,
    tv: VecReg,
    fv: VecReg,
    msb_scratch: Option<VecReg>,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if msb_select && width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSelect without AVX2"));
    }
    let eff_mask = if msb_select {
        let Some(mreg) = msb_scratch else {
            return Err(CodegenError::new(
                "wz-x86_64: VecSelect(MSB_SELECT) missing scratch operand".to_owned(),
            ));
        };
        if width == VecWidth::V512 {
            return Err(CodegenError::unsupported("V512 MSB_SELECT VecSelect"));
        }
        let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
        // Broadcast each lane's MSB to all bits of that lane into `mreg` (`0 > signed_lane` -> all-1s iff MSB==1).
        match lane {
            LaneType::I8 => {
                emit_vec_zero(asm, width, mreg, f)?;
                if use_vex {
                    asm.vpcmpgtb(width, mreg, mreg, VecRm::Reg(mask))?;
                } else {
                    asm.pcmpgtb(mreg, VecRm::Reg(mask))?;
                }
            }
            LaneType::I16 => {
                emit_vec_zero(asm, width, mreg, f)?;
                if use_vex {
                    asm.vpcmpgtw(width, mreg, mreg, VecRm::Reg(mask))?;
                } else {
                    asm.pcmpgtw(mreg, VecRm::Reg(mask))?;
                }
            }
            LaneType::I32 | LaneType::F32 => {
                emit_vec_zero(asm, width, mreg, f)?;
                if use_vex {
                    asm.vpcmpgtd(width, mreg, mreg, VecRm::Reg(mask))?;
                } else {
                    asm.pcmpgtd(mreg, VecRm::Reg(mask))?;
                }
            }
            LaneType::I64 | LaneType::F64 => {
                if use_vex && width == VecWidth::V256 {
                    emit_vec_zero(asm, width, mreg, f)?;
                    asm.vpcmpgtq(width, mreg, mreg, VecRm::Reg(mask))?;
                } else if use_vex {
                    asm.vpshufd(width, mreg, VecRm::Reg(mask), 0xF5)?;
                    asm.psrad_imm(mreg, 31)?;
                } else {
                    asm.pshufd(mreg, VecRm::Reg(mask), 0xF5)?;
                    asm.psrad_imm(mreg, 31)?;
                }
            }
            LaneType::F16 => return Err(CodegenError::unsupported("f16 MSB_SELECT VecSelect")),
        }
        mreg
    } else {
        mask
    };

    match width {
        VecWidth::V128 if !f.supports_avx() => {
            // `((tv ^ fv) & eff_mask) ^ fv`: compute directly in `dst` when alias-safe to
            // avoid 1–2 `movdqa` copies through `VEC_SCRATCH`.
            if dst != fv && dst != eff_mask {
                emit_vec_mov(asm, VecWidth::V128, dst, tv, f)?;
                asm.pxor(dst, VecRm::Reg(fv))?;
                asm.pand(dst, VecRm::Reg(eff_mask))?;
                asm.pxor(dst, VecRm::Reg(fv))?;
            } else if dst == fv && dst != tv && dst != eff_mask {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, tv, f)?;
                asm.pxor(VEC_SCRATCH, VecRm::Reg(fv))?;
                asm.pand(VEC_SCRATCH, VecRm::Reg(eff_mask))?;
                asm.pxor(dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, tv, f)?;
                asm.pxor(VEC_SCRATCH, VecRm::Reg(fv))?;
                asm.pand(VEC_SCRATCH, VecRm::Reg(eff_mask))?;
                asm.pxor(VEC_SCRATCH, VecRm::Reg(fv))?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            }
        }
        VecWidth::V128 | VecWidth::V256 => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vxorps(width, VEC_SCRATCH, tv, VecRm::Reg(fv))?;
                asm.vandps(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(eff_mask))?;
                asm.vxorps(width, dst, VEC_SCRATCH, VecRm::Reg(fv))?;
            } else {
                asm.vpxor(width, VEC_SCRATCH, tv, VecRm::Reg(fv))?;
                asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(eff_mask))?;
                asm.vpxor(width, dst, VEC_SCRATCH, VecRm::Reg(fv))?;
            }
        }
        VecWidth::V512 => {
            emit_vec_mov(asm, VecWidth::V512, VEC_SCRATCH, eff_mask, f)?;
            asm.evex_vpternlogd(
                EvexConfig::new(VecWidth::V512),
                VEC_SCRATCH,
                tv,
                VecRm::Reg(fv),
                0xCA,
            )?;
            emit_vec_mov(asm, VecWidth::V512, dst, VEC_SCRATCH, f)?;
        }
    }
    Ok(())
}

fn emit_vec_arith(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match op {
        VecArithOp::Neg | VecArithOp::Not | VecArithOp::Abs | VecArithOp::Sqrt => {
            let (src, _) = vec_op(alloc, inst_id, 0)?;
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            match (op, lane, width) {
                (VecArithOp::Not, _, VecWidth::V512) => {
                    let evex = EvexConfig::new(VecWidth::V512);
                    emit_vec_mov(asm, VecWidth::V512, dst, src, f)?;
                    asm.evex_vpternlogd(evex, dst, dst, VecRm::Reg(dst), 0x0F)?;
                }
                (VecArithOp::Not, _, VecWidth::V128 | VecWidth::V256) => {
                    if f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx()) {
                        asm.vpcmpeqd(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                        asm.vpxor(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else if width == VecWidth::V256 {
                        let ones = vec![0xFFu8; width.bytes() as usize];
                        emit_vec_load_pool(asm, width, VEC_SCRATCH, ones, f)?;
                        asm.vxorps(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else {
                        asm.pcmpeqd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                        emit_vec_mov(asm, width, dst, src, f)?;
                        asm.pxor(dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                }
                (VecArithOp::Sqrt, LaneType::F32, VecWidth::V128) => {
                    asm.sqrtps(dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Sqrt, LaneType::F64, VecWidth::V128) => {
                    asm.sqrtpd(dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Sqrt, LaneType::F32, VecWidth::V256) => {
                    asm.vsqrtps(VecWidth::V256, dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Sqrt, LaneType::F64, VecWidth::V256) => {
                    asm.vsqrtpd(VecWidth::V256, dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Sqrt, LaneType::F32, VecWidth::V512) => {
                    asm.evex_vsqrtps(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Sqrt, LaneType::F64, VecWidth::V512) => {
                    asm.evex_vsqrtpd(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(src))?;
                }
                (VecArithOp::Neg, LaneType::F32 | LaneType::F64, VecWidth::V128 | VecWidth::V256 | VecWidth::V512) => {
                    let mut mask = vec![0u8; width.bytes() as usize];
                    let step = lane.bytes() as usize;
                    for i in (step - 1..mask.len()).step_by(step) {
                        mask[i] = 0x80;
                    }
                    emit_vec_load_pool(asm, width, VEC_SCRATCH, mask, f)?;
                    if width == VecWidth::V512 {
                        asm.evex_vpxord(
                            EvexConfig::new(VecWidth::V512),
                            dst,
                            src,
                            VecRm::Reg(VEC_SCRATCH),
                        )?;
                    } else if width == VecWidth::V256 && !f.supports_avx2() {
                        asm.vxorps(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else if f.supports_avx() {
                        asm.vpxor(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else {
                        emit_vec_mov(asm, width, dst, src, f)?;
                        asm.pxor(dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                }
                (VecArithOp::Abs, LaneType::F32 | LaneType::F64, VecWidth::V128 | VecWidth::V256 | VecWidth::V512) => {
                    let mut mask = vec![0xFFu8; width.bytes() as usize];
                    let step = lane.bytes() as usize;
                    for i in (step - 1..mask.len()).step_by(step) {
                        mask[i] = 0x7F;
                    }
                    emit_vec_load_pool(asm, width, VEC_SCRATCH, mask, f)?;
                    if width == VecWidth::V512 {
                        asm.evex_vpandd(
                            EvexConfig::new(VecWidth::V512),
                            dst,
                            src,
                            VecRm::Reg(VEC_SCRATCH),
                        )?;
                    } else if width == VecWidth::V256 && !f.supports_avx2() {
                        asm.vandps(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else if f.supports_avx() {
                        asm.vpand(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
                    } else {
                        emit_vec_mov(asm, width, dst, src, f)?;
                        asm.pand(dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                }
                (VecArithOp::Neg, _, VecWidth::V512) if lane.is_int() => {
                    let evex = EvexConfig::new(VecWidth::V512);
                    emit_vec_zero(asm, VecWidth::V512, VEC_SCRATCH, f)?;
                    match lane {
                        LaneType::I8 if f.avx512bw => {
                            asm.evex_vpsubb(evex, dst, VEC_SCRATCH, VecRm::Reg(src))?;
                        }
                        LaneType::I16 if f.avx512bw => {
                            asm.evex_vpsubw(evex, dst, VEC_SCRATCH, VecRm::Reg(src))?;
                        }
                        LaneType::I32 => {
                            asm.evex_vpsubd(evex, dst, VEC_SCRATCH, VecRm::Reg(src))?;
                        }
                        LaneType::I64 => {
                            asm.evex_vpsubq(evex, dst, VEC_SCRATCH, VecRm::Reg(src))?;
                        }
                        _ => return Err(CodegenError::unsupported("V512 integer neg without AVX-512BW")),
                    }
                }
                (VecArithOp::Neg, _, VecWidth::V128 | VecWidth::V256) if lane.is_int() => {
                    emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
                    // Subtract `src` into `VEC_SCRATCH` first so `dst == src` aliasing on SSE2
                    // never zeroes `src` before subtracting it.
                    emit_vec_int_sub(asm, width, lane, VEC_SCRATCH, VEC_SCRATCH, src, f)?;
                    emit_vec_mov(asm, width, dst, VEC_SCRATCH, f)?;
                }
                _ => return Err(CodegenError::unsupported("vector unary op/lane/width")),
            }
            return Ok(());
        }
        VecArithOp::Fma => {
            let (a, _) = vec_op(alloc, inst_id, 0)?;
            let (b, _) = vec_op(alloc, inst_id, 1)?;
            let (c, _) = vec_op(alloc, inst_id, 2)?;
            let (dst, _) = vec_op(alloc, inst_id, 3)?;
            emit_vec_mov(asm, width, dst, a, f)?;
            match (lane, width) {
                (LaneType::F32, VecWidth::V128 | VecWidth::V256) => {
                    asm.vfmadd213ps(width, dst, b, VecRm::Reg(c))?;
                }
                (LaneType::F64, VecWidth::V128 | VecWidth::V256) => {
                    asm.vfmadd213pd(width, dst, b, VecRm::Reg(c))?;
                }
                (LaneType::F32, VecWidth::V512) => {
                    asm.evex_vfmadd213ps(EvexConfig::new(VecWidth::V512), dst, b, VecRm::Reg(c))?;
                }
                (LaneType::F64, VecWidth::V512) => {
                    asm.evex_vfmadd213pd(EvexConfig::new(VecWidth::V512), dst, b, VecRm::Reg(c))?;
                }
                _ => return Err(CodegenError::unsupported("vector FMA width/lane")),
            }
            return Ok(());
        }
        _ => {}
    }

    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    let (rhs, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;

    if width == VecWidth::V512 {
        return emit_vec_arith_v512(asm, inst_id, alloc, op, lane, lhs, rhs, dst, f);
    }

    let use_vex = f.supports_avx() && (width == VecWidth::V256 || !lane.is_int() || f.supports_avx2());

    if matches!(op, VecArithOp::Shl | VecArithOp::LShr | VecArithOp::AShr) && lane.is_int() {
        return emit_vec_shift(asm, inst_id, alloc, op, width, lane, lhs, rhs, dst, use_vex, f);
    }

    if op == VecArithOp::Mul
        && matches!(lane, LaneType::I8 | LaneType::I64)
        || (op == VecArithOp::Mul && lane == LaneType::I32 && !use_vex && !f.sse41)
    {
        return emit_vec_mul_fallback(asm, inst_id, alloc, width, lane, lhs, rhs, dst, use_vex, f);
    }

    if matches!(
        op,
        VecArithOp::AddSatS | VecArithOp::AddSatU | VecArithOp::SubSatS | VecArithOp::SubSatU
    ) && matches!(lane, LaneType::I32 | LaneType::I64)
    {
        return emit_vec_sat_fallback(
            asm, inst_id, alloc, op, width, lane, lhs, rhs, dst, use_vex, f,
        );
    }

    if !use_vex && width == VecWidth::V128 {
        let is_comm_int = lane.is_int()
            && matches!(
                op,
                VecArithOp::Add
                    | VecArithOp::Mul
                    | VecArithOp::Min
                    | VecArithOp::Max
                    | VecArithOp::UMin
                    | VecArithOp::UMax
                    | VecArithOp::AddSatS
                    | VecArithOp::AddSatU
                    | VecArithOp::And
                    | VecArithOp::Or
                    | VecArithOp::Xor
            );
        let r = if dst == rhs && dst != lhs {
            if is_comm_int {
                lhs
            } else {
                emit_vec_mov(asm, width, VEC_SCRATCH, rhs, f)?;
                emit_vec_mov(asm, width, dst, lhs, f)?;
                VEC_SCRATCH
            }
        } else {
            emit_vec_mov(asm, width, dst, lhs, f)?;
            rhs
        };
        match (op, lane) {
            (VecArithOp::Add, LaneType::I8) => asm.paddb(dst, VecRm::Reg(r))?,
            (VecArithOp::Add, LaneType::I16) => asm.paddw(dst, VecRm::Reg(r))?,
            (VecArithOp::Add, LaneType::I32) => asm.paddd(dst, VecRm::Reg(r))?,
            (VecArithOp::Add, LaneType::I64) => asm.paddq(dst, VecRm::Reg(r))?,
            (VecArithOp::Add, LaneType::F32) => asm.addps(dst, VecRm::Reg(r))?,
            (VecArithOp::Add, LaneType::F64) => asm.addpd(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::I8) => asm.psubb(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::I16) => asm.psubw(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::I32) => asm.psubd(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::I64) => asm.psubq(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::F32) => asm.subps(dst, VecRm::Reg(r))?,
            (VecArithOp::Sub, LaneType::F64) => asm.subpd(dst, VecRm::Reg(r))?,
            (VecArithOp::Mul, LaneType::I16) => asm.pmullw(dst, VecRm::Reg(r))?,
            (VecArithOp::Mul, LaneType::I32) if f.sse41 => asm.pmulld(dst, VecRm::Reg(r))?,
            (VecArithOp::Mul, LaneType::F32) => asm.mulps(dst, VecRm::Reg(r))?,
            (VecArithOp::Mul, LaneType::F64) => asm.mulpd(dst, VecRm::Reg(r))?,
            (VecArithOp::Div, LaneType::F32) => asm.divps(dst, VecRm::Reg(r))?,
            (VecArithOp::Div, LaneType::F64) => asm.divpd(dst, VecRm::Reg(r))?,
            (VecArithOp::Min | VecArithOp::Max, LaneType::F32 | LaneType::F64) => {
                return Err(CodegenError::unsupported("IEEE-754 vector FMin/FMax"));
            }
            (VecArithOp::Min, LaneType::I8) if f.sse41 => asm.pminsb(dst, VecRm::Reg(r))?,
            (VecArithOp::Min, LaneType::I16) => asm.pminsw(dst, VecRm::Reg(r))?,
            (VecArithOp::Min, LaneType::I32) if f.sse41 => asm.pminsd(dst, VecRm::Reg(r))?,
            (VecArithOp::Max, LaneType::I8) if f.sse41 => asm.pmaxsb(dst, VecRm::Reg(r))?,
            (VecArithOp::Max, LaneType::I16) => asm.pmaxsw(dst, VecRm::Reg(r))?,
            (VecArithOp::Max, LaneType::I32) if f.sse41 => asm.pmaxsd(dst, VecRm::Reg(r))?,
            (VecArithOp::UMin, LaneType::I8) => asm.pminub(dst, VecRm::Reg(r))?,
            (VecArithOp::UMin, LaneType::I16) if f.sse41 => asm.pminuw(dst, VecRm::Reg(r))?,
            (VecArithOp::UMin, LaneType::I32) if f.sse41 => asm.pminud(dst, VecRm::Reg(r))?,
            (VecArithOp::UMax, LaneType::I8) => asm.pmaxub(dst, VecRm::Reg(r))?,
            (VecArithOp::UMax, LaneType::I16) if f.sse41 => asm.pmaxuw(dst, VecRm::Reg(r))?,
            (VecArithOp::UMax, LaneType::I32) if f.sse41 => asm.pmaxud(dst, VecRm::Reg(r))?,
            (VecArithOp::AddSatS, LaneType::I8) => asm.paddsb(dst, VecRm::Reg(r))?,
            (VecArithOp::AddSatS, LaneType::I16) => asm.paddsw(dst, VecRm::Reg(r))?,
            (VecArithOp::AddSatU, LaneType::I8) => asm.paddusb(dst, VecRm::Reg(r))?,
            (VecArithOp::AddSatU, LaneType::I16) => asm.paddusw(dst, VecRm::Reg(r))?,
            (VecArithOp::SubSatS, LaneType::I8) => asm.psubsb(dst, VecRm::Reg(r))?,
            (VecArithOp::SubSatS, LaneType::I16) => asm.psubsw(dst, VecRm::Reg(r))?,
            (VecArithOp::SubSatU, LaneType::I8) => asm.psubusb(dst, VecRm::Reg(r))?,
            (VecArithOp::SubSatU, LaneType::I16) => asm.psubusw(dst, VecRm::Reg(r))?,
            (VecArithOp::And, _) => asm.pand(dst, VecRm::Reg(r))?,
            (VecArithOp::Or, _) => asm.por(dst, VecRm::Reg(r))?,
            (VecArithOp::Xor, _) => asm.pxor(dst, VecRm::Reg(r))?,
            (VecArithOp::AndNot, _) => asm.pandn(dst, VecRm::Reg(r))?,
            _ => return Err(CodegenError::unsupported("SSE2 vector arithmetic op/lane")),
        }
        return Ok(());
    }

    match (op, lane) {
        (VecArithOp::Add, LaneType::I8) => asm.vpaddb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::I16) => asm.vpaddw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::I32) => asm.vpaddd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::I64) => asm.vpaddq(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::F32) => asm.vaddps(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::F64) => asm.vaddpd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::I8) => asm.vpsubb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::I16) => asm.vpsubw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::I32) => asm.vpsubd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::I64) => asm.vpsubq(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::F32) => asm.vsubps(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::F64) => asm.vsubpd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::I16) => asm.vpmullw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::I32) => asm.vpmulld(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::F32) => asm.vmulps(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::F64) => asm.vmulpd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Div, LaneType::F32) => asm.vdivps(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Div, LaneType::F64) => asm.vdivpd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Min, LaneType::I8) => asm.vpminsb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Min, LaneType::I16) => asm.vpminsw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Min, LaneType::I32) => asm.vpminsd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Max, LaneType::I8) => asm.vpmaxsb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Max, LaneType::I16) => asm.vpmaxsw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Max, LaneType::I32) => asm.vpmaxsd(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMin, LaneType::I8) => asm.vpminub(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMin, LaneType::I16) => asm.vpminuw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMin, LaneType::I32) => asm.vpminud(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMax, LaneType::I8) => asm.vpmaxub(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMax, LaneType::I16) => asm.vpmaxuw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMax, LaneType::I32) => asm.vpmaxud(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::AddSatS, LaneType::I8) => asm.vpaddsb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::AddSatS, LaneType::I16) => asm.vpaddsw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::AddSatU, LaneType::I8) => asm.vpaddusb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::AddSatU, LaneType::I16) => asm.vpaddusw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::SubSatS, LaneType::I8) => asm.vpsubsb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::SubSatS, LaneType::I16) => asm.vpsubsw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::SubSatU, LaneType::I8) => asm.vpsubusb(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::SubSatU, LaneType::I16) => asm.vpsubusw(width, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::And, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vandps(width, dst, lhs, VecRm::Reg(rhs))?;
            } else {
                asm.vpand(width, dst, lhs, VecRm::Reg(rhs))?;
            }
        }
        (VecArithOp::Or, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vorps(width, dst, lhs, VecRm::Reg(rhs))?;
            } else {
                asm.vpor(width, dst, lhs, VecRm::Reg(rhs))?;
            }
        }
        (VecArithOp::Xor, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vxorps(width, dst, lhs, VecRm::Reg(rhs))?;
            } else {
                asm.vpxor(width, dst, lhs, VecRm::Reg(rhs))?;
            }
        }
        (VecArithOp::AndNot, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vandnps(width, dst, lhs, VecRm::Reg(rhs))?;
            } else {
                asm.vpandn(width, dst, lhs, VecRm::Reg(rhs))?;
            }
        }
        _ => return Err(CodegenError::unsupported("VEX vector arithmetic op/lane")),
    }
    Ok(())
}

/// Branchless saturating integer add/sub lowering for `I32` and `I64` lanes on
/// `V128` (SSE2 / SSE4.1 / AVX2) and `V256` (AVX2), where x86-64 only provides
/// native saturating instructions for `I8` and `I16`.
#[allow(clippy::too_many_arguments)]
fn emit_vec_sat_fallback(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    use_vex: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match (op, lane) {
        (VecArithOp::AddSatU, LaneType::I32) => {
            if use_vex {
                asm.vpcmpeqd(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpxor(width, VEC_SCRATCH, rhs, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpminud(width, VEC_SCRATCH, lhs, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpaddd(width, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            } else if f.sse41 {
                asm.pcmpeqd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                asm.pxor(VEC_SCRATCH, VecRm::Reg(rhs))?;
                asm.pminud(VEC_SCRATCH, VecRm::Reg(lhs))?;
                asm.paddd(VEC_SCRATCH, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, dst, VEC_SCRATCH, f)?;
            } else {
                // Pure SSE2: `s = a + b`; overflow iff `s <u a` iff `(a ^ sign) >s (s ^ sign)`.
                let (t1, _) = vec_op(alloc, inst_id, 3)?;
                let sign_lbl = asm.add_const_pool(
                    16,
                    splat_lane_bytes(VecWidth::V128, LaneType::I32, 0x8000_0000),
                );
                let sign_mem = VecRm::Mem(Mem::rip_label(sign_lbl));
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.paddd(t1, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, dst, lhs, f)?;
                asm.pxor(dst, sign_mem)?;
                emit_vec_mov(asm, width, VEC_SCRATCH, t1, f)?;
                asm.pxor(VEC_SCRATCH, sign_mem)?;
                asm.pcmpgtd(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.por(dst, VecRm::Reg(t1))?;
            }
        }
        (VecArithOp::SubSatU, LaneType::I32) => {
            if use_vex {
                asm.vpmaxud(width, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.vpsubd(width, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            } else if f.sse41 {
                emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
                asm.pmaxud(VEC_SCRATCH, VecRm::Reg(rhs))?;
                asm.psubd(VEC_SCRATCH, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, dst, VEC_SCRATCH, f)?;
            } else {
                // Pure SSE2: `d = a - b`; keep iff `a >u b` iff `(a ^ sign) >s (b ^ sign)`.
                let (t1, _) = vec_op(alloc, inst_id, 3)?;
                let sign_lbl = asm.add_const_pool(
                    16,
                    splat_lane_bytes(VecWidth::V128, LaneType::I32, 0x8000_0000),
                );
                let sign_mem = VecRm::Mem(Mem::rip_label(sign_lbl));
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.psubd(t1, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, VEC_SCRATCH, rhs, f)?;
                asm.pxor(VEC_SCRATCH, sign_mem)?;
                emit_vec_mov(asm, width, dst, lhs, f)?;
                asm.pxor(dst, sign_mem)?;
                asm.pcmpgtd(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.pand(dst, VecRm::Reg(t1))?;
            }
        }
        (VecArithOp::AddSatU, LaneType::I64) => {
            // Exact carry-out bit 63: `(a & b) | ((a | b) & !s)`, smeared across all 64 bits.
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            if use_vex {
                asm.vpaddq(width, t1, lhs, VecRm::Reg(rhs))?;
                asm.vpand(width, t2, lhs, VecRm::Reg(rhs))?;
                asm.vpor(width, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.vpandn(width, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpor(width, dst, dst, VecRm::Reg(t2))?;
                asm.vpsrad_imm(width, dst, dst, 31)?;
                asm.vpshufd(width, dst, VecRm::Reg(dst), 0xF5)?;
                asm.vpor(width, dst, dst, VecRm::Reg(t1))?;
            } else {
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.paddq(t1, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, t2, lhs, f)?;
                asm.pand(t2, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
                asm.por(VEC_SCRATCH, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, dst, t1, f)?;
                asm.pandn(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.por(dst, VecRm::Reg(t2))?;
                asm.psrad_imm(dst, 31)?;
                asm.pshufd(dst, VecRm::Reg(dst), 0xF5)?;
                asm.por(dst, VecRm::Reg(t1))?;
            }
        }
        (VecArithOp::SubSatU, LaneType::I64) => {
            // Exact borrow-out bit 63: `(!a & b) | (!(a ^ b) & d)`, smeared across all 64 bits.
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            if use_vex {
                asm.vpsubq(width, t1, lhs, VecRm::Reg(rhs))?;
                asm.vpandn(width, t2, lhs, VecRm::Reg(rhs))?;
                asm.vpxor(width, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.vpandn(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.vpor(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t2))?;
                asm.vpsrad_imm(width, VEC_SCRATCH, VEC_SCRATCH, 31)?;
                asm.vpshufd(width, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xF5)?;
                asm.vpandn(width, dst, VEC_SCRATCH, VecRm::Reg(t1))?;
            } else {
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.psubq(t1, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, t2, lhs, f)?;
                asm.pandn(t2, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
                asm.pxor(VEC_SCRATCH, VecRm::Reg(rhs))?;
                asm.pandn(VEC_SCRATCH, VecRm::Reg(t1))?;
                asm.por(VEC_SCRATCH, VecRm::Reg(t2))?;
                asm.psrad_imm(VEC_SCRATCH, 31)?;
                asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xF5)?;
                emit_vec_mov(asm, width, dst, VEC_SCRATCH, f)?;
                asm.pandn(dst, VecRm::Reg(t1))?;
            }
        }
        (VecArithOp::AddSatS | VecArithOp::SubSatS, LaneType::I32 | LaneType::I64) => {
            // Signed overflow sign bit:
            //   AddSatS: `ovf = (s ^ a) & (s ^ b)`
            //   SubSatS: `ovf = (a ^ b) & (a ^ d)`
            // Saturated target: `sat = sign_mask(res) ^ SIGN_BIT`, blend `res ^ ((res ^ sat) & ovf_mask)`.
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let sign_val = if lane == LaneType::I32 {
                0x8000_0000u64
            } else {
                0x8000_0000_0000_0000u64
            };
            let sign_lbl = asm.add_const_pool(
                width.bytes(),
                splat_lane_bytes(width, lane, sign_val),
            );
            let sign_mem = VecRm::Mem(Mem::rip_label(sign_lbl));
            if use_vex {
                if op == VecArithOp::AddSatS {
                    if lane == LaneType::I32 {
                        asm.vpaddd(width, t1, lhs, VecRm::Reg(rhs))?;
                    } else {
                        asm.vpaddq(width, t1, lhs, VecRm::Reg(rhs))?;
                    }
                    asm.vpxor(width, t2, t1, VecRm::Reg(lhs))?;
                    asm.vpxor(width, VEC_SCRATCH, t1, VecRm::Reg(rhs))?;
                } else {
                    if lane == LaneType::I32 {
                        asm.vpsubd(width, t1, lhs, VecRm::Reg(rhs))?;
                    } else {
                        asm.vpsubq(width, t1, lhs, VecRm::Reg(rhs))?;
                    }
                    asm.vpxor(width, t2, lhs, VecRm::Reg(rhs))?;
                    asm.vpxor(width, VEC_SCRATCH, lhs, VecRm::Reg(t1))?;
                }
                asm.vpand(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsrad_imm(width, t2, t2, 31)?;
                asm.vpsrad_imm(width, VEC_SCRATCH, t1, 31)?;
                if lane == LaneType::I64 {
                    asm.vpshufd(width, t2, VecRm::Reg(t2), 0xF5)?;
                    asm.vpshufd(width, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xF5)?;
                }
                asm.vpxor(width, VEC_SCRATCH, VEC_SCRATCH, sign_mem)?;
                asm.vpxor(width, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpand(width, dst, dst, VecRm::Reg(t2))?;
                asm.vpxor(width, dst, dst, VecRm::Reg(t1))?;
            } else {
                if op == VecArithOp::AddSatS {
                    emit_vec_mov(asm, width, t1, lhs, f)?;
                    if lane == LaneType::I32 {
                        asm.paddd(t1, VecRm::Reg(rhs))?;
                    } else {
                        asm.paddq(t1, VecRm::Reg(rhs))?;
                    }
                    emit_vec_mov(asm, width, t2, t1, f)?;
                    asm.pxor(t2, VecRm::Reg(lhs))?;
                    emit_vec_mov(asm, width, VEC_SCRATCH, t1, f)?;
                    asm.pxor(VEC_SCRATCH, VecRm::Reg(rhs))?;
                } else {
                    emit_vec_mov(asm, width, t1, lhs, f)?;
                    if lane == LaneType::I32 {
                        asm.psubd(t1, VecRm::Reg(rhs))?;
                    } else {
                        asm.psubq(t1, VecRm::Reg(rhs))?;
                    }
                    emit_vec_mov(asm, width, t2, lhs, f)?;
                    asm.pxor(t2, VecRm::Reg(rhs))?;
                    emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
                    asm.pxor(VEC_SCRATCH, VecRm::Reg(t1))?;
                }
                asm.pand(t2, VecRm::Reg(VEC_SCRATCH))?;
                asm.psrad_imm(t2, 31)?;
                emit_vec_mov(asm, width, VEC_SCRATCH, t1, f)?;
                asm.psrad_imm(VEC_SCRATCH, 31)?;
                if lane == LaneType::I64 {
                    asm.pshufd(t2, VecRm::Reg(t2), 0xF5)?;
                    asm.pshufd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 0xF5)?;
                }
                asm.pxor(VEC_SCRATCH, sign_mem)?;
                emit_vec_mov(asm, width, dst, t1, f)?;
                asm.pxor(dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.pand(dst, VecRm::Reg(t2))?;
                asm.pxor(dst, VecRm::Reg(t1))?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn splat_lane_bytes(width: VecWidth, lane: LaneType, val: u64) -> Vec<u8> {
    let n = width.bytes() as usize;
    let lb = lane.bytes() as usize;
    let le = val.to_le_bytes();
    let mut buf = vec![0u8; n];
    for chunk in buf.chunks_exact_mut(lb) {
        chunk.copy_from_slice(&le[..lb]);
    }
    buf
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_shift(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    use_vex: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    // Fast native AVX2 variable per-lane shifts for I32/I64.
    if use_vex && f.supports_avx2() {
        match (op, lane) {
            (VecArithOp::Shl | VecArithOp::LShr, LaneType::I32 | LaneType::I64)
            | (VecArithOp::AShr, LaneType::I32) => {
                let mask_val = u64::from(lane.bytes()) * 8 - 1;
                let mask_lbl =
                    asm.add_const_pool(width.bytes(), splat_lane_bytes(width, lane, mask_val));
                asm.vpand(width, VEC_SCRATCH, rhs, VecRm::Mem(Mem::rip_label(mask_lbl)))?;
                match (op, lane) {
                    (VecArithOp::Shl, LaneType::I32) => {
                        asm.vpsllvd(width, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    (VecArithOp::Shl, LaneType::I64) => {
                        asm.vpsllvq(width, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    (VecArithOp::LShr, LaneType::I32) => {
                        asm.vpsrlvd(width, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    (VecArithOp::LShr, LaneType::I64) => {
                        asm.vpsrlvq(width, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    (VecArithOp::AShr, LaneType::I32) => {
                        asm.vpsravd(width, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    _ => unreachable!(),
                }
                return Ok(());
            }
            (VecArithOp::AShr, LaneType::I64) => {
                // Exact branchless 64-bit arithmetic right shift via unsigned bias:
                //   c = rhs & 63
                //   ((lhs ^ 2^63) >>_u c) - (2^63 >>_u c)
                let (t1, _) = vec_op(alloc, inst_id, 3)?;
                let mask_lbl =
                    asm.add_const_pool(width.bytes(), splat_lane_bytes(width, LaneType::I64, 63));
                asm.vpand(width, VEC_SCRATCH, rhs, VecRm::Mem(Mem::rip_label(mask_lbl)))?;
                emit_vec_load_pool(
                    asm,
                    width,
                    t1,
                    splat_lane_bytes(width, LaneType::I64, 0x8000_0000_0000_0000),
                    f,
                )?;
                asm.vpxor(width, dst, lhs, VecRm::Reg(t1))?;
                asm.vpsrlvq(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsrlvq(width, t1, t1, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsubq(width, dst, dst, VecRm::Reg(t1))?;
                return Ok(());
            }
            _ => {}
        }
    }

    // Exact branchless vector barrel shifter (zero stack, zero red zone) for
    // I8, I16, and non-AVX2 I32/I64 shifts.
    let (t_cnt, _) = vec_op(alloc, inst_id, 3)?;
    let (t_mask, _) = vec_op(alloc, inst_id, 4)?;
    // Copy `rhs` before touching `dst` so `dst == rhs` aliasing is always safe.
    emit_vec_mov(asm, width, t_cnt, rhs, f)?;
    emit_vec_mov(asm, width, dst, lhs, f)?;

    let stages: u32 = match lane {
        LaneType::I8 => 3,
        LaneType::I16 => 4,
        LaneType::I32 => 5,
        LaneType::I64 => 6,
        _ => return Err(CodegenError::unsupported("vector shift lane")),
    };

    for k in 0..stages {
        let amt: u8 = 1u8 << k;
        let bit_lbl =
            asm.add_const_pool(width.bytes(), splat_lane_bytes(width, lane, u64::from(amt)));
        let bit_mem = VecRm::Mem(Mem::rip_label(bit_lbl));

        // 1. Build per-lane all-1s/all-0s mask for bit `k` of `t_cnt`.
        if use_vex {
            asm.vpand(width, t_mask, t_cnt, bit_mem)?;
            match lane {
                LaneType::I8 => asm.vpcmpeqb(width, t_mask, t_mask, bit_mem)?,
                LaneType::I16 => asm.vpcmpeqw(width, t_mask, t_mask, bit_mem)?,
                LaneType::I32 => asm.vpcmpeqd(width, t_mask, t_mask, bit_mem)?,
                LaneType::I64 => asm.vpcmpeqq(width, t_mask, t_mask, bit_mem)?,
                _ => unreachable!(),
            }
        } else {
            emit_vec_mov(asm, width, t_mask, t_cnt, f)?;
            asm.pand(t_mask, bit_mem)?;
            match lane {
                LaneType::I8 => asm.pcmpeqb(t_mask, bit_mem)?,
                LaneType::I16 => asm.pcmpeqw(t_mask, bit_mem)?,
                LaneType::I32 => asm.pcmpeqd(t_mask, bit_mem)?,
                LaneType::I64 => {
                    if f.sse41 {
                        asm.pcmpeqq(t_mask, bit_mem)?;
                    } else {
                        asm.pcmpeqd(t_mask, bit_mem)?;
                        asm.pshufd(t_mask, VecRm::Reg(t_mask), 0xA0)?;
                    }
                }
                _ => unreachable!(),
            }
        }

        // 2. Compute `VEC_SCRATCH = shift(dst, amt)` for this power-of-two stage.
        match (op, lane) {
            (VecArithOp::Shl, LaneType::I8) => {
                let shl_mask = !((1u8 << amt) - 1);
                let m_lbl =
                    asm.add_const_pool(width.bytes(), vec![shl_mask; width.bytes() as usize]);
                let m_mem = VecRm::Mem(Mem::rip_label(m_lbl));
                if use_vex {
                    asm.vpsllw_imm(width, VEC_SCRATCH, dst, amt)?;
                    asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, m_mem)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psllw_imm(VEC_SCRATCH, amt)?;
                    asm.pand(VEC_SCRATCH, m_mem)?;
                }
            }
            (VecArithOp::LShr, LaneType::I8) => {
                let shr_mask = 0xFFu8 >> amt;
                let m_lbl =
                    asm.add_const_pool(width.bytes(), vec![shr_mask; width.bytes() as usize]);
                let m_mem = VecRm::Mem(Mem::rip_label(m_lbl));
                if use_vex {
                    asm.vpsrlw_imm(width, VEC_SCRATCH, dst, amt)?;
                    asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, m_mem)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psrlw_imm(VEC_SCRATCH, amt)?;
                    asm.pand(VEC_SCRATCH, m_mem)?;
                }
            }
            (VecArithOp::AShr, LaneType::I8) => {
                // Exact signed byte right shift: `(((x ^ 0x80) >>_u amt) - (0x80 >> amt))`.
                let sign_lbl =
                    asm.add_const_pool(width.bytes(), vec![0x80u8; width.bytes() as usize]);
                let shr_lbl =
                    asm.add_const_pool(width.bytes(), vec![0xFFu8 >> amt; width.bytes() as usize]);
                let bias_lbl =
                    asm.add_const_pool(width.bytes(), vec![0x80u8 >> amt; width.bytes() as usize]);
                if use_vex {
                    asm.vpxor(width, VEC_SCRATCH, dst, VecRm::Mem(Mem::rip_label(sign_lbl)))?;
                    asm.vpsrlw_imm(width, VEC_SCRATCH, VEC_SCRATCH, amt)?;
                    asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(shr_lbl)))?;
                    asm.vpsubb(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(bias_lbl)))?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.pxor(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(sign_lbl)))?;
                    asm.psrlw_imm(VEC_SCRATCH, amt)?;
                    asm.pand(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(shr_lbl)))?;
                    asm.psubb(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(bias_lbl)))?;
                }
            }
            (VecArithOp::Shl, LaneType::I16) => {
                if use_vex {
                    asm.vpsllw_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psllw_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::LShr, LaneType::I16) => {
                if use_vex {
                    asm.vpsrlw_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psrlw_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::AShr, LaneType::I16) => {
                if use_vex {
                    asm.vpsraw_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psraw_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::Shl, LaneType::I32) => {
                if use_vex {
                    asm.vpslld_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.pslld_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::LShr, LaneType::I32) => {
                if use_vex {
                    asm.vpsrld_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psrld_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::AShr, LaneType::I32) => {
                if use_vex {
                    asm.vpsrad_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psrad_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::Shl, LaneType::I64) => {
                if use_vex {
                    asm.vpsllq_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psllq_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::LShr, LaneType::I64) => {
                if use_vex {
                    asm.vpsrlq_imm(width, VEC_SCRATCH, dst, amt)?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.psrlq_imm(VEC_SCRATCH, amt)?;
                }
            }
            (VecArithOp::AShr, LaneType::I64) => {
                let sign_lbl = asm.add_const_pool(
                    width.bytes(),
                    splat_lane_bytes(width, LaneType::I64, 0x8000_0000_0000_0000),
                );
                let bias_lbl = asm.add_const_pool(
                    width.bytes(),
                    splat_lane_bytes(width, LaneType::I64, 0x8000_0000_0000_0000u64 >> amt),
                );
                if use_vex {
                    asm.vpxor(width, VEC_SCRATCH, dst, VecRm::Mem(Mem::rip_label(sign_lbl)))?;
                    asm.vpsrlq_imm(width, VEC_SCRATCH, VEC_SCRATCH, amt)?;
                    asm.vpsubq(
                        width,
                        VEC_SCRATCH,
                        VEC_SCRATCH,
                        VecRm::Mem(Mem::rip_label(bias_lbl)),
                    )?;
                } else {
                    emit_vec_mov(asm, width, VEC_SCRATCH, dst, f)?;
                    asm.pxor(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(sign_lbl)))?;
                    asm.psrlq_imm(VEC_SCRATCH, amt)?;
                    asm.psubq(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(bias_lbl)))?;
                }
            }
            _ => unreachable!(),
        }

        // 3. Branchless select: `dst = (VEC_SCRATCH & t_mask) | (dst & !t_mask)`.
        if use_vex {
            asm.vpxor(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(dst))?;
            asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(t_mask))?;
            asm.vpxor(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            asm.pxor(VEC_SCRATCH, VecRm::Reg(dst))?;
            asm.pand(VEC_SCRATCH, VecRm::Reg(t_mask))?;
            asm.pxor(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_mul_fallback(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    use_vex: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (t1, _) = vec_op(alloc, inst_id, 3)?;
    let (t2, _) = vec_op(alloc, inst_id, 4)?;
    match lane {
        LaneType::I8 => {
            let m00ff = asm.add_const_pool(
                width.bytes(),
                splat_lane_bytes(width, LaneType::I16, 0x00FF),
            );
            let m00ff_mem = VecRm::Mem(Mem::rip_label(m00ff));
            if use_vex {
                asm.vpmullw(width, t1, lhs, VecRm::Reg(rhs))?;
                asm.vpand(width, t1, t1, m00ff_mem)?;
                asm.vpsrlw_imm(width, t2, lhs, 8)?;
                asm.vpsrlw_imm(width, VEC_SCRATCH, rhs, 8)?;
                asm.vpmullw(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
                asm.vpsllw_imm(width, t2, t2, 8)?;
                asm.vpor(width, dst, t1, VecRm::Reg(t2))?;
            } else {
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.pmullw(t1, VecRm::Reg(rhs))?;
                asm.pand(t1, m00ff_mem)?;
                emit_vec_mov(asm, width, t2, lhs, f)?;
                asm.psrlw_imm(t2, 8)?;
                emit_vec_mov(asm, width, VEC_SCRATCH, rhs, f)?;
                asm.psrlw_imm(VEC_SCRATCH, 8)?;
                asm.pmullw(t2, VecRm::Reg(VEC_SCRATCH))?;
                asm.psllw_imm(t2, 8)?;
                asm.por(t1, VecRm::Reg(t2))?;
                emit_vec_mov(asm, width, dst, t1, f)?;
            }
            Ok(())
        }
        LaneType::I32 => {
            // Baseline SSE2 (`!sse41`) 4×i32 multiply via `pmuludq`.
            emit_vec_mov(asm, width, t1, lhs, f)?;
            asm.pmuludq(t1, VecRm::Reg(rhs))?;
            asm.pshufd(t1, VecRm::Reg(t1), 0x08)?;
            asm.pshufd(t2, VecRm::Reg(lhs), 0xF5)?;
            asm.pshufd(VEC_SCRATCH, VecRm::Reg(rhs), 0xF5)?;
            asm.pmuludq(t2, VecRm::Reg(VEC_SCRATCH))?;
            asm.pshufd(t2, VecRm::Reg(t2), 0x08)?;
            asm.punpckldq(t1, VecRm::Reg(t2))?;
            emit_vec_mov(asm, width, dst, t1, f)?;
            Ok(())
        }
        LaneType::I64 => {
            // Exact 64-bit wrapping multiply: `(a_lo * b_lo) + ((a_hi * b_lo + a_lo * b_hi) << 32)`.
            if use_vex {
                asm.vpsrlq_imm(width, t1, lhs, 32)?;
                asm.vpmuludq(width, t1, t1, VecRm::Reg(rhs))?;
                asm.vpsrlq_imm(width, t2, rhs, 32)?;
                asm.vpmuludq(width, t2, t2, VecRm::Reg(lhs))?;
                asm.vpaddq(width, t1, t1, VecRm::Reg(t2))?;
                asm.vpsllq_imm(width, t1, t1, 32)?;
                asm.vpmuludq(width, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.vpaddq(width, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                emit_vec_mov(asm, width, t1, lhs, f)?;
                asm.psrlq_imm(t1, 32)?;
                asm.pmuludq(t1, VecRm::Reg(rhs))?;
                emit_vec_mov(asm, width, t2, rhs, f)?;
                asm.psrlq_imm(t2, 32)?;
                asm.pmuludq(t2, VecRm::Reg(lhs))?;
                asm.paddq(t1, VecRm::Reg(t2))?;
                asm.psllq_imm(t1, 32)?;
                emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
                asm.pmuludq(VEC_SCRATCH, VecRm::Reg(rhs))?;
                asm.paddq(t1, VecRm::Reg(VEC_SCRATCH))?;
                emit_vec_mov(asm, width, dst, t1, f)?;
            }
            Ok(())
        }
        _ => Err(CodegenError::unsupported("vector mul fallback lane")),
    }
}

fn emit_vec_int_sub(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    lhs: VecReg,
    rhs: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx()) {
        match lane {
            LaneType::I8 => asm.vpsubb(width, dst, lhs, VecRm::Reg(rhs))?,
            LaneType::I16 => asm.vpsubw(width, dst, lhs, VecRm::Reg(rhs))?,
            LaneType::I32 => asm.vpsubd(width, dst, lhs, VecRm::Reg(rhs))?,
            LaneType::I64 => asm.vpsubq(width, dst, lhs, VecRm::Reg(rhs))?,
            _ => return Err(CodegenError::unsupported("non-int vec sub")),
        }
    } else if width == VecWidth::V128 {
        let r = if dst == rhs && dst != lhs {
            emit_vec_mov(asm, width, VEC_SCRATCH, rhs, f)?;
            emit_vec_mov(asm, width, dst, lhs, f)?;
            VEC_SCRATCH
        } else {
            emit_vec_mov(asm, width, dst, lhs, f)?;
            rhs
        };
        match lane {
            LaneType::I8 => asm.psubb(dst, VecRm::Reg(r))?,
            LaneType::I16 => asm.psubw(dst, VecRm::Reg(r))?,
            LaneType::I32 => asm.psubd(dst, VecRm::Reg(r))?,
            LaneType::I64 => asm.psubq(dst, VecRm::Reg(r))?,
            _ => return Err(CodegenError::unsupported("non-int vec sub")),
        }
    } else {
        return Err(CodegenError::unsupported("wide int sub without AVX2"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_fcmp(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    pred: FCmpPred,
    dst: VecReg,
    lhs: VecReg,
    rhs: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let is_f64 = match lane {
        LaneType::F32 => false,
        LaneType::F64 => true,
        _ => return Err(CodegenError::unsupported("vector FP compare lane")),
    };
    let use_vex = f.supports_avx();
    if width == VecWidth::V256 && !use_vex {
        return Err(CodegenError::unsupported("V256 vector FP compare without AVX"));
    }

    let emit_raw = |asm: &mut Assembler,
                    d: VecReg,
                    a: VecReg,
                    b: VecReg,
                    imm: u8|
     -> Result<(), CodegenError> {
        if use_vex {
            if is_f64 {
                asm.vcmppd(width, d, a, VecRm::Reg(b), imm)?;
            } else {
                asm.vcmpps(width, d, a, VecRm::Reg(b), imm)?;
            }
        } else {
            let r = if d == b && d != a {
                emit_vec_mov(asm, width, VEC_SCRATCH, b, f)?;
                emit_vec_mov(asm, width, d, a, f)?;
                VEC_SCRATCH
            } else {
                emit_vec_mov(asm, width, d, a, f)?;
                b
            };
            if is_f64 {
                asm.cmppd(d, VecRm::Reg(r), imm)?;
            } else {
                asm.cmpps(d, VecRm::Reg(r), imm)?;
            }
        }
        Ok(())
    };

    // Intel SDM SSE/AVX packed FP comparison imm8 codes:
    //   0 = EQ_OQ  (Oeq)        4 = NEQ_UQ (Une)
    //   1 = LT_OS  (Olt)        5 = NLT_US (Uge)
    //   2 = LE_OS  (Ole)        6 = NLE_US (Ugt)
    //   3 = UNORD_Q (Uno)       7 = ORD_Q  (Ord)
    // AVX 5-bit predicates:
    //   8 = EQ_UQ  (Ueq)       12 = NEQ_OQ (One)
    match pred {
        FCmpPred::Oeq => emit_raw(asm, dst, lhs, rhs, 0),
        FCmpPred::Olt => emit_raw(asm, dst, lhs, rhs, 1),
        FCmpPred::Ole => emit_raw(asm, dst, lhs, rhs, 2),
        FCmpPred::Ogt => emit_raw(asm, dst, rhs, lhs, 1),
        FCmpPred::Oge => emit_raw(asm, dst, rhs, lhs, 2),
        FCmpPred::Uno => emit_raw(asm, dst, lhs, rhs, 3),
        FCmpPred::Une => emit_raw(asm, dst, lhs, rhs, 4),
        FCmpPred::Uge => emit_raw(asm, dst, lhs, rhs, 5),
        FCmpPred::Ugt => emit_raw(asm, dst, lhs, rhs, 6),
        FCmpPred::Ule => emit_raw(asm, dst, rhs, lhs, 5),
        FCmpPred::Ult => emit_raw(asm, dst, rhs, lhs, 6),
        FCmpPred::Ord => emit_raw(asm, dst, lhs, rhs, 7),
        FCmpPred::Ueq if use_vex => emit_raw(asm, dst, lhs, rhs, 8),
        FCmpPred::One if use_vex => emit_raw(asm, dst, lhs, rhs, 12),
        FCmpPred::Ueq | FCmpPred::One => {
            // Baseline SSE2: both pairs (Oeq|Uno for Ueq, Une&Ord for One) are symmetric,
            // so computing the first predicate in VEC_SCRATCH and the second in `dst`
            // never clobbers a live input regardless of dst/lhs/rhs aliasing.
            let (imm1, imm2, is_and) = if pred == FCmpPred::One {
                (4u8, 7u8, true)
            } else {
                (0u8, 3u8, false)
            };
            emit_vec_mov(asm, width, VEC_SCRATCH, lhs, f)?;
            if is_f64 {
                asm.cmppd(VEC_SCRATCH, VecRm::Reg(rhs), imm1)?;
            } else {
                asm.cmpps(VEC_SCRATCH, VecRm::Reg(rhs), imm1)?;
            }
            if dst == rhs {
                if is_f64 {
                    asm.cmppd(dst, VecRm::Reg(lhs), imm2)?;
                } else {
                    asm.cmpps(dst, VecRm::Reg(lhs), imm2)?;
                }
            } else {
                emit_vec_mov(asm, width, dst, lhs, f)?;
                if is_f64 {
                    asm.cmppd(dst, VecRm::Reg(rhs), imm2)?;
                } else {
                    asm.cmpps(dst, VecRm::Reg(rhs), imm2)?;
                }
            }
            if is_and {
                asm.pand(dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_cmp(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    pred: VecCmpPred,
    dst: VecReg,
    lhs: VecReg,
    rhs: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 {
        return emit_vec_cmp_v512(asm, lane, pred, dst, lhs, rhs, f);
    }
    if let VecCmpPred::Float(fp) = pred {
        return emit_vec_fcmp(asm, width, lane, fp, dst, lhs, rhs, f);
    }
    let VecCmpPred::Int(ip) = pred else {
        unreachable!();
    };
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    let emit_eq = |asm: &mut Assembler, d: VecReg, a: VecReg, b: VecReg| -> Result<(), CodegenError> {
        if use_vex {
            match lane {
                LaneType::I8 => asm.vpcmpeqb(width, d, a, VecRm::Reg(b))?,
                LaneType::I16 => asm.vpcmpeqw(width, d, a, VecRm::Reg(b))?,
                LaneType::I32 => asm.vpcmpeqd(width, d, a, VecRm::Reg(b))?,
                LaneType::I64 => asm.vpcmpeqq(width, d, a, VecRm::Reg(b))?,
                _ => return Err(CodegenError::unsupported("vec icmp eq lane")),
            }
        } else {
            // Equality is commutative: if `d == b`, compare `d` directly against `a` with zero copies.
            let r = if d == b && d != a {
                a
            } else {
                emit_vec_mov(asm, width, d, a, f)?;
                b
            };
            match lane {
                LaneType::I8 => asm.pcmpeqb(d, VecRm::Reg(r))?,
                LaneType::I16 => asm.pcmpeqw(d, VecRm::Reg(r))?,
                LaneType::I32 => asm.pcmpeqd(d, VecRm::Reg(r))?,
                LaneType::I64 if f.sse41 => asm.pcmpeqq(d, VecRm::Reg(r))?,
                _ => return Err(CodegenError::unsupported("SSE2 vec icmp eq lane")),
            }
        }
        Ok(())
    };
    let emit_gt = |asm: &mut Assembler, d: VecReg, a: VecReg, b: VecReg| -> Result<(), CodegenError> {
        if use_vex {
            match lane {
                LaneType::I8 => asm.vpcmpgtb(width, d, a, VecRm::Reg(b))?,
                LaneType::I16 => asm.vpcmpgtw(width, d, a, VecRm::Reg(b))?,
                LaneType::I32 => asm.vpcmpgtd(width, d, a, VecRm::Reg(b))?,
                LaneType::I64 => asm.vpcmpgtq(width, d, a, VecRm::Reg(b))?,
                _ => return Err(CodegenError::unsupported("vec icmp sgt lane")),
            }
        } else {
            let r = if d == b && d != a {
                emit_vec_mov(asm, width, VEC_SCRATCH, b, f)?;
                emit_vec_mov(asm, width, d, a, f)?;
                VEC_SCRATCH
            } else {
                emit_vec_mov(asm, width, d, a, f)?;
                b
            };
            match lane {
                LaneType::I8 => asm.pcmpgtb(d, VecRm::Reg(r))?,
                LaneType::I16 => asm.pcmpgtw(d, VecRm::Reg(r))?,
                LaneType::I32 => asm.pcmpgtd(d, VecRm::Reg(r))?,
                LaneType::I64 if f.sse42 => asm.pcmpgtq(d, VecRm::Reg(r))?,
                _ => return Err(CodegenError::unsupported("SSE2 vec icmp sgt lane")),
            }
        }
        Ok(())
    };
    let emit_invert = |asm: &mut Assembler, d: VecReg| -> Result<(), CodegenError> {
        if use_vex {
            asm.vpcmpeqd(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpxor(width, d, d, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            asm.pcmpeqd(VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
            asm.pxor(d, VecRm::Reg(VEC_SCRATCH))?;
        }
        Ok(())
    };

    match ip {
        ICmpPred::Eq => emit_eq(asm, dst, lhs, rhs)?,
        ICmpPred::Ne => {
            emit_eq(asm, dst, lhs, rhs)?;
            emit_invert(asm, dst)?;
        }
        ICmpPred::Sgt => emit_gt(asm, dst, lhs, rhs)?,
        ICmpPred::Slt => emit_gt(asm, dst, rhs, lhs)?,
        ICmpPred::Sle => {
            emit_gt(asm, dst, lhs, rhs)?;
            emit_invert(asm, dst)?;
        }
        ICmpPred::Sge => {
            emit_gt(asm, dst, rhs, lhs)?;
            emit_invert(asm, dst)?;
        }
        ICmpPred::Ugt | ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Uge => {
            // Bias both operands by sign-bit (`0x80..`) and reuse signed compare.
            let mut sign = vec![0u8; width.bytes() as usize];
            let step = lane.bytes() as usize;
            for i in (step - 1..sign.len()).step_by(step) {
                sign[i] = 0x80;
            }
            let lbl = asm.add_const_pool(width.bytes(), sign);
            let sign_mem = VecRm::Mem(Mem::rip_label(lbl));
            // For `Ult`/`Uge` we compare `(rhs ^ sign) > (lhs ^ sign)`, so put the first
            // `pcmpgt` operand in `dst` and the second in `VEC_SCRATCH` (`d == a` never
            // triggers `emit_gt`'s scratch-aliasing branch on SSE2!).
            let swap_for_lt = matches!(ip, ICmpPred::Ult | ICmpPred::Uge);
            let (first_src, second_src) = if swap_for_lt { (rhs, lhs) } else { (lhs, rhs) };
            if use_vex {
                asm.vpxor(width, VEC_SCRATCH, second_src, sign_mem)?;
                asm.vpxor(width, dst, first_src, sign_mem)?;
            } else {
                // Guard `dst == second_src`: compute `VEC_SCRATCH = second_src ^ sign` BEFORE
                // writing `dst = first_src ^ sign`.
                emit_vec_mov(asm, width, VEC_SCRATCH, second_src, f)?;
                asm.pxor(VEC_SCRATCH, sign_mem)?;
                emit_vec_mov(asm, width, dst, first_src, f)?;
                asm.pxor(dst, sign_mem)?;
            }
            emit_gt(asm, dst, dst, VEC_SCRATCH)?;
            if matches!(ip, ICmpPred::Ule | ICmpPred::Uge) {
                emit_invert(asm, dst)?;
            }
        }
    }
    Ok(())
}

fn emit_vec_popcnt(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    if f.supports_avx512() && f.avx512vpopcntdq {
        let evex = EvexConfig::new(width);
        match lane {
            LaneType::I32 => {
                asm.evex_vpopcntd(evex, dst, VecRm::Reg(src))?;
                return Ok(());
            }
            LaneType::I64 => {
                asm.evex_vpopcntq(evex, dst, VecRm::Reg(src))?;
                return Ok(());
            }
            _ => {}
        }
    }
    if lane == LaneType::I8 && f.ssse3 && matches!(width, VecWidth::V128 | VecWidth::V256) {
        // SSSE3/AVX2 `pshufb` nibble-LUT byte popcount (`t1` is EarlyClobber scratch).
        let (t1, _) = vec_op(alloc, inst_id, 2)?;
        const LUT16: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
        let lut_bytes = if width == VecWidth::V256 {
            LUT16.repeat(2)
        } else {
            LUT16.to_vec()
        };
        let n = width.bytes() as usize;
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
            return Ok(());
        } else if width == VecWidth::V128 {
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
            return Ok(());
        }
    }
    if lane == LaneType::I8 && width == VecWidth::V128 {
        // Exact pure-SSE2 branchless SWAR byte popcount (works on every x86-64 CPU,
        // requires only `dst` and `VEC_SCRATCH`, safe even when `dst == src`):
        //   a = x - ((x >> 1) & 0x55)
        //   b = (a & 0x33) + ((a >> 2) & 0x33)
        //   c = (b + (b >> 4)) & 0x0F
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
        return Ok(());
    }
    Err(CodegenError::unsupported("VecPopcnt lane/width/ISA"))
}

fn emit_vec_sad_zero(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width != VecWidth::V128 && width != VecWidth::V256 {
        return Err(CodegenError::unsupported("V512 VecSadZero"));
    }
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    if width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSadZero without AVX2"));
    }
    emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
    if accumulate {
        let (acc, _) = vec_op(alloc, inst_id, 0)?;
        let (x, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        let (t1, _) = vec_op(alloc, inst_id, 3)?;
        if use_vex {
            asm.vpsadbw(width, t1, x, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpaddq(width, dst, acc, VecRm::Reg(t1))?;
        } else {
            emit_vec_mov(asm, VecWidth::V128, t1, x, f)?;
            asm.psadbw(t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.paddq(dst, VecRm::Reg(t1))?;
        }
    } else {
        let (x, _) = vec_op(alloc, inst_id, 0)?;
        let (dst, _) = vec_op(alloc, inst_id, 1)?;
        if use_vex {
            asm.vpsadbw(width, dst, x, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            asm.psadbw(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    }
    Ok(())
}

fn emit_vec_dot_impl(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    signed: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width != VecWidth::V128 {
        return Err(CodegenError::unsupported("wide VecUDot/VecSDot"));
    }
    let (a, b, dst, t1, t2) = if accumulate {
        let (a, _) = vec_op(alloc, inst_id, 1)?;
        let (b, _) = vec_op(alloc, inst_id, 2)?;
        let (dst, _) = vec_op(alloc, inst_id, 3)?;
        let (t1, _) = vec_op(alloc, inst_id, 4)?;
        let (t2, _) = vec_op(alloc, inst_id, 5)?;
        (a, b, dst, t1, t2)
    } else {
        let (a, _) = vec_op(alloc, inst_id, 0)?;
        let (b, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        let (t1, _) = vec_op(alloc, inst_id, 3)?;
        let (t2, _) = vec_op(alloc, inst_id, 4)?;
        (a, b, dst, t1, t2)
    };
    // Exact 4-way byte dot product using pure SSE2 `pmaddwd` (zero saturation):
    // Split each 16-bit lane into even byte (`[a0, a2, ...]`) and odd byte (`[a1, a3, ...]`),
    // widen to 8×`i16` (zero-extend for UDot, sign-extend for SDot), run `pmaddwd`, and sum.
    // `t1`, `t2` are `EarlyClobber` scratch registers distinct from `a`, `b`, `dst`, and `VEC_SCRATCH`.
    emit_vec_mov(asm, VecWidth::V128, t1, a, f)?;
    emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, b, f)?;
    if signed {
        asm.psllw_imm(t1, 8)?;
        asm.psraw_imm(t1, 8)?;
        asm.psllw_imm(VEC_SCRATCH, 8)?;
        asm.psraw_imm(VEC_SCRATCH, 8)?;
    } else {
        let m00ff = asm.add_const_pool(16, [0xFF, 0x00].repeat(8));
        asm.pand(t1, VecRm::Mem(Mem::rip_label(m00ff)))?;
        asm.pand(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m00ff)))?;
    }
    asm.pmaddwd(t1, VecRm::Reg(VEC_SCRATCH))?;

    emit_vec_mov(asm, VecWidth::V128, t2, a, f)?;
    emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, b, f)?;
    if signed {
        asm.psraw_imm(t2, 8)?;
        asm.psraw_imm(VEC_SCRATCH, 8)?;
    } else {
        asm.psrlw_imm(t2, 8)?;
        asm.psrlw_imm(VEC_SCRATCH, 8)?;
    }
    asm.pmaddwd(t2, VecRm::Reg(VEC_SCRATCH))?;

    asm.paddd(t1, VecRm::Reg(t2))?;
    if accumulate {
        asm.paddd(dst, VecRm::Reg(t1))?;
    } else {
        emit_vec_mov(asm, VecWidth::V128, dst, t1, f)?;
    }
    Ok(())
}

fn emit_vec_udot(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    emit_vec_dot_impl(asm, inst_id, alloc, width, accumulate, false, f)
}

fn emit_vec_sdot(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    emit_vec_dot_impl(asm, inst_id, alloc, width, accumulate, true, f)
}

fn emit_vec_maddwd(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width != VecWidth::V128 && width != VecWidth::V256 {
        return Err(CodegenError::unsupported("V512 VecMaddWD"));
    }
    if width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecMaddWD without AVX2"));
    }
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    if accumulate {
        let (acc, _) = vec_op(alloc, inst_id, 0)?;
        let (a, _) = vec_op(alloc, inst_id, 1)?;
        let (b, _) = vec_op(alloc, inst_id, 2)?;
        let (dst, _) = vec_op(alloc, inst_id, 3)?;
        if use_vex {
            asm.vpmaddwd(width, VEC_SCRATCH, a, VecRm::Reg(b))?;
            asm.vpaddd(width, dst, acc, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, a, f)?;
            asm.pmaddwd(VEC_SCRATCH, VecRm::Reg(b))?;
            emit_vec_mov(asm, VecWidth::V128, dst, acc, f)?;
            asm.paddd(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    } else {
        let (a, _) = vec_op(alloc, inst_id, 0)?;
        let (b, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        if use_vex {
            asm.vpmaddwd(width, dst, a, VecRm::Reg(b))?;
        } else {
            let r = if dst == b && dst != a {
                a
            } else {
                emit_vec_mov(asm, VecWidth::V128, dst, a, f)?;
                b
            };
            asm.pmaddwd(dst, VecRm::Reg(r))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_arith_v512(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    lane: LaneType,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let evex = EvexConfig::new(VecWidth::V512);
    match (op, lane) {
        // Bitwise logical ops are lane-width independent and require only AVX-512F.
        (VecArithOp::And, _) => asm.evex_vpandd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Or, _) => asm.evex_vpord(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Xor, _) => asm.evex_vpxord(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::AndNot, _) => asm.evex_vpandnd(evex, dst, lhs, VecRm::Reg(rhs))?,

        // Add / Sub
        (VecArithOp::Add, LaneType::I8) if f.avx512bw => {
            asm.evex_vpaddb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Add, LaneType::I16) if f.avx512bw => {
            asm.evex_vpaddw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Add, LaneType::I32) => asm.evex_vpaddd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::I64) => asm.evex_vpaddq(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::F32) => asm.evex_vaddps(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Add, LaneType::F64) => asm.evex_vaddpd(evex, dst, lhs, VecRm::Reg(rhs))?,

        (VecArithOp::Sub, LaneType::I8) if f.avx512bw => {
            asm.evex_vpsubb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Sub, LaneType::I16) if f.avx512bw => {
            asm.evex_vpsubw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Sub, LaneType::I32) => asm.evex_vpsubd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::I64) => asm.evex_vpsubq(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::F32) => asm.evex_vsubps(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Sub, LaneType::F64) => asm.evex_vsubpd(evex, dst, lhs, VecRm::Reg(rhs))?,

        // Multiply / Divide
        (VecArithOp::Mul, LaneType::I8) if f.avx512bw => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let m00ff = asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I16, 0x00FF));
            let m00ff_mem = VecRm::Mem(Mem::rip_label(m00ff));
            asm.evex_vpmullw(evex, t1, lhs, VecRm::Reg(rhs))?;
            asm.evex_vpandd(evex, t1, t1, m00ff_mem)?;
            asm.evex_vpsrlw_imm(evex, t2, VecRm::Reg(lhs), 8)?;
            asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(rhs), 8)?;
            asm.evex_vpmullw(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpsllw_imm(evex, t2, VecRm::Reg(t2), 8)?;
            asm.evex_vpord(evex, dst, t1, VecRm::Reg(t2))?;
        }
        (VecArithOp::Mul, LaneType::I16) if f.avx512bw => {
            asm.evex_vpmullw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Mul, LaneType::I32) => asm.evex_vpmulld(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::I64) if f.avx512dq => {
            asm.evex_vpmullq(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Mul, LaneType::I64) => {
            // Pure AVX-512F 64-bit wrapping multiply without AVX-512DQ:
            // `(a_lo * b_lo) + ((a_hi * b_lo + a_lo * b_hi) << 32)`.
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            asm.evex_vpsrlq_imm(evex, t1, VecRm::Reg(lhs), 32)?;
            asm.evex_vpmuludq(evex, t1, t1, VecRm::Reg(rhs))?;
            asm.evex_vpsrlq_imm(evex, t2, VecRm::Reg(rhs), 32)?;
            asm.evex_vpmuludq(evex, t2, t2, VecRm::Reg(lhs))?;
            asm.evex_vpaddq(evex, t1, t1, VecRm::Reg(t2))?;
            asm.evex_vpsllq_imm(evex, t1, VecRm::Reg(t1), 32)?;
            asm.evex_vpmuludq(evex, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
            asm.evex_vpaddq(evex, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
        }
        (VecArithOp::Mul, LaneType::F32) => asm.evex_vmulps(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Mul, LaneType::F64) => asm.evex_vmulpd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Div, LaneType::F32) => asm.evex_vdivps(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Div, LaneType::F64) => asm.evex_vdivpd(evex, dst, lhs, VecRm::Reg(rhs))?,

        // Saturating Add / Sub (AVX-512BW)
        (VecArithOp::AddSatS, LaneType::I8) if f.avx512bw => {
            asm.evex_vpaddsb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::AddSatS, LaneType::I16) if f.avx512bw => {
            asm.evex_vpaddsw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::AddSatU, LaneType::I8) if f.avx512bw => {
            asm.evex_vpaddusb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::AddSatU, LaneType::I16) if f.avx512bw => {
            asm.evex_vpaddusw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::SubSatS, LaneType::I8) if f.avx512bw => {
            asm.evex_vpsubsb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::SubSatS, LaneType::I16) if f.avx512bw => {
            asm.evex_vpsubsw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::SubSatU, LaneType::I8) if f.avx512bw => {
            asm.evex_vpsubusb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::SubSatU, LaneType::I16) if f.avx512bw => {
            asm.evex_vpsubusw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::AddSatU, LaneType::I32 | LaneType::I64) => {
            let ones_lbl = asm.add_const_pool(64, vec![0xFFu8; 64]);
            asm.evex_vpxord(evex, VEC_SCRATCH, rhs, VecRm::Mem(Mem::rip_label(ones_lbl)))?;
            if lane == LaneType::I32 {
                asm.evex_vpminud(evex, VEC_SCRATCH, lhs, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpaddd(evex, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            } else {
                asm.evex_vpminuq(evex, VEC_SCRATCH, lhs, VecRm::Reg(VEC_SCRATCH))?;
                asm.evex_vpaddq(evex, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            }
        }
        (VecArithOp::SubSatU, LaneType::I32 | LaneType::I64) => {
            if lane == LaneType::I32 {
                asm.evex_vpmaxud(evex, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.evex_vpsubd(evex, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            } else {
                asm.evex_vpmaxuq(evex, VEC_SCRATCH, lhs, VecRm::Reg(rhs))?;
                asm.evex_vpsubq(evex, dst, VEC_SCRATCH, VecRm::Reg(rhs))?;
            }
        }
        (VecArithOp::AddSatS | VecArithOp::SubSatS, LaneType::I32 | LaneType::I64) => {
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            let (t2, _) = vec_op(alloc, inst_id, 4)?;
            let (sign_val, shift_val) = if lane == LaneType::I32 {
                (0x8000_0000u64, 31u64)
            } else {
                (0x8000_0000_0000_0000u64, 63u64)
            };
            let sign_lbl = asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, lane, sign_val));
            let shift_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, lane, shift_val));
            if op == VecArithOp::AddSatS {
                if lane == LaneType::I32 {
                    asm.evex_vpaddd(evex, t1, lhs, VecRm::Reg(rhs))?;
                } else {
                    asm.evex_vpaddq(evex, t1, lhs, VecRm::Reg(rhs))?;
                }
                asm.evex_vpxord(evex, t2, t1, VecRm::Reg(lhs))?;
                asm.evex_vpxord(evex, VEC_SCRATCH, t1, VecRm::Reg(rhs))?;
            } else {
                if lane == LaneType::I32 {
                    asm.evex_vpsubd(evex, t1, lhs, VecRm::Reg(rhs))?;
                } else {
                    asm.evex_vpsubq(evex, t1, lhs, VecRm::Reg(rhs))?;
                }
                asm.evex_vpxord(evex, t2, lhs, VecRm::Reg(rhs))?;
                asm.evex_vpxord(evex, VEC_SCRATCH, lhs, VecRm::Reg(t1))?;
            }
            asm.evex_vpandd(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;
            let shift_mem = VecRm::Mem(Mem::rip_label(shift_lbl));
            if lane == LaneType::I32 {
                asm.evex_vpsravd(evex, t2, t2, shift_mem)?;
                asm.evex_vpsravd(evex, VEC_SCRATCH, t1, shift_mem)?;
            } else {
                asm.evex_vpsravq(evex, t2, t2, shift_mem)?;
                asm.evex_vpsravq(evex, VEC_SCRATCH, t1, shift_mem)?;
            }
            asm.evex_vpxord(
                evex,
                VEC_SCRATCH,
                VEC_SCRATCH,
                VecRm::Mem(Mem::rip_label(sign_lbl)),
            )?;
            asm.evex_vpxord(evex, dst, t1, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpandd(evex, dst, dst, VecRm::Reg(t2))?;
            asm.evex_vpxord(evex, dst, dst, VecRm::Reg(t1))?;
        }

        // Integer Min / Max (AVX-512F for I32/I64, AVX-512BW for I8/I16)
        (VecArithOp::Min, LaneType::I8) if f.avx512bw => {
            asm.evex_vpminsb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Min, LaneType::I16) if f.avx512bw => {
            asm.evex_vpminsw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Min, LaneType::I32) => asm.evex_vpminsd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Min, LaneType::I64) => asm.evex_vpminsq(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Max, LaneType::I8) if f.avx512bw => {
            asm.evex_vpmaxsb(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Max, LaneType::I16) if f.avx512bw => {
            asm.evex_vpmaxsw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::Max, LaneType::I32) => asm.evex_vpmaxsd(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::Max, LaneType::I64) => asm.evex_vpmaxsq(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMin, LaneType::I8) if f.avx512bw => {
            asm.evex_vpminub(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::UMin, LaneType::I16) if f.avx512bw => {
            asm.evex_vpminuw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::UMin, LaneType::I32) => asm.evex_vpminud(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMin, LaneType::I64) => asm.evex_vpminuq(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMax, LaneType::I8) if f.avx512bw => {
            asm.evex_vpmaxub(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::UMax, LaneType::I16) if f.avx512bw => {
            asm.evex_vpmaxuw(evex, dst, lhs, VecRm::Reg(rhs))?;
        }
        (VecArithOp::UMax, LaneType::I32) => asm.evex_vpmaxud(evex, dst, lhs, VecRm::Reg(rhs))?,
        (VecArithOp::UMax, LaneType::I64) => asm.evex_vpmaxuq(evex, dst, lhs, VecRm::Reg(rhs))?,

        // Variable per-lane shifts (AVX-512F for I32/I64, AVX-512BW for I16)
        (VecArithOp::Shl | VecArithOp::LShr | VecArithOp::AShr, LaneType::I16) if f.avx512bw => {
            let mask_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, LaneType::I16, 15));
            asm.evex_vpandd(evex, VEC_SCRATCH, rhs, VecRm::Mem(Mem::rip_label(mask_lbl)))?;
            match op {
                VecArithOp::Shl => asm.evex_vpsllvw(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?,
                VecArithOp::LShr => asm.evex_vpsrlvw(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?,
                VecArithOp::AShr => asm.evex_vpsravw(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?,
                _ => unreachable!(),
            }
        }
        (
            VecArithOp::Shl | VecArithOp::LShr | VecArithOp::AShr,
            LaneType::I32 | LaneType::I64,
        ) => {
            let mask_val = u64::from(lane.bytes()) * 8 - 1;
            let mask_lbl =
                asm.add_const_pool(64, splat_lane_bytes(VecWidth::V512, lane, mask_val));
            asm.evex_vpandd(evex, VEC_SCRATCH, rhs, VecRm::Mem(Mem::rip_label(mask_lbl)))?;
            match (op, lane) {
                (VecArithOp::Shl, LaneType::I32) => {
                    asm.evex_vpsllvd(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                (VecArithOp::Shl, LaneType::I64) => {
                    asm.evex_vpsllvq(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                (VecArithOp::LShr, LaneType::I32) => {
                    asm.evex_vpsrlvd(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                (VecArithOp::LShr, LaneType::I64) => {
                    asm.evex_vpsrlvq(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                (VecArithOp::AShr, LaneType::I32) => {
                    asm.evex_vpsravd(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                (VecArithOp::AShr, LaneType::I64) => {
                    asm.evex_vpsravq(evex, dst, lhs, VecRm::Reg(VEC_SCRATCH))?;
                }
                _ => unreachable!(),
            }
        }

        _ => return Err(CodegenError::unsupported("V512 vector arithmetic op")),
    }
    Ok(())
}

fn emit_vec_cmp_v512(
    asm: &mut Assembler,
    lane: LaneType,
    pred: VecCmpPred,
    dst: VecReg,
    lhs: VecReg,
    rhs: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let evex = EvexConfig::new(VecWidth::V512);
    let mask_cfg = evex.with_mask(EvexMask::zero(SCRATCH_KREG));
    match pred {
        VecCmpPred::Float(fp) => {
            // Intel SDM AVX-512 5-bit `vcmpps`/`vcmppd` predicate encoding.
            let imm = match fp {
                FCmpPred::Oeq | FCmpPred::Ueq => if fp == FCmpPred::Oeq { 0u8 } else { 8 },
                FCmpPred::Olt | FCmpPred::Ult => if fp == FCmpPred::Olt { 1 } else { 9 },
                FCmpPred::Ole | FCmpPred::Ule => if fp == FCmpPred::Ole { 2 } else { 10 },
                FCmpPred::Uno | FCmpPred::Ord => if fp == FCmpPred::Uno { 3 } else { 7 },
                FCmpPred::Une | FCmpPred::One => if fp == FCmpPred::Une { 4 } else { 12 },
                FCmpPred::Uge | FCmpPred::Oge => if fp == FCmpPred::Uge { 5 } else { 13 },
                FCmpPred::Ugt | FCmpPred::Ogt => if fp == FCmpPred::Ugt { 6 } else { 14 },
            };
            match lane {
                LaneType::F32 => {
                    asm.evex_vcmpps(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogd(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                LaneType::F64 => {
                    asm.evex_vcmppd(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogq(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                _ => return Err(CodegenError::unsupported("V512 vector FP compare lane")),
            }
            Ok(())
        }
        VecCmpPred::Int(ip) => {
            let unsigned = matches!(
                ip,
                ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Uge | ICmpPred::Ugt
            );
            let imm = match ip {
                ICmpPred::Eq => 0u8,
                ICmpPred::Slt | ICmpPred::Ult => 1,
                ICmpPred::Sle | ICmpPred::Ule => 2,
                ICmpPred::Ne => 4,
                ICmpPred::Sge | ICmpPred::Uge => 5,
                ICmpPred::Sgt | ICmpPred::Ugt => 6,
            };
            match (lane, unsigned) {
                (LaneType::I8, false) if f.avx512bw => {
                    asm.evex_vpcmpb(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpmovm2b(evex, dst, SCRATCH_KREG)?;
                }
                (LaneType::I8, true) if f.avx512bw => {
                    asm.evex_vpcmpub(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpmovm2b(evex, dst, SCRATCH_KREG)?;
                }
                (LaneType::I16, false) if f.avx512bw => {
                    asm.evex_vpcmpw(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpmovm2w(evex, dst, SCRATCH_KREG)?;
                }
                (LaneType::I16, true) if f.avx512bw => {
                    asm.evex_vpcmpuw(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpmovm2w(evex, dst, SCRATCH_KREG)?;
                }
                (LaneType::I32, false) => {
                    asm.evex_vpcmpd(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogd(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                (LaneType::I32, true) => {
                    asm.evex_vpcmpud(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogd(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                (LaneType::I64, false) => {
                    asm.evex_vpcmpq(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogq(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                (LaneType::I64, true) => {
                    asm.evex_vpcmpuq(evex, SCRATCH_KREG, lhs, VecRm::Reg(rhs), imm)?;
                    asm.evex_vpternlogq(mask_cfg, dst, dst, VecRm::Reg(dst), 0xFF)?;
                }
                _ => return Err(CodegenError::unsupported("V512 vector int compare lane")),
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_reduce(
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
                        asm.movq_from_xmm(GprRm::Reg(target), q_reg)?;
                    } else if f.sse41 {
                        asm.pextrq(GprRm::Reg(target), q_reg, 1)?;
                    } else {
                        asm.pshufd(t1, VecRm::Reg(q_reg), 0xEE)?;
                        asm.movq_from_xmm(GprRm::Reg(target), t1)?;
                    }
                } else if sub == 0 {
                    asm.movd_from_xmm(GprRm::Reg(target), q_reg)?;
                } else if f.sse41 {
                    asm.pextrd(GprRm::Reg(target), q_reg, sub)?;
                } else {
                    asm.pshufd(t1, VecRm::Reg(q_reg), sub)?;
                    asm.movd_from_xmm(GprRm::Reg(target), t1)?;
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
            asm.movq_from_xmm(GprRm::Reg(dst), t1)?;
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
            asm.movd_from_xmm(GprRm::Reg(dst), t1)?;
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
        asm.pextrw(GprRm::Reg(dst), t1, 0)?;
        if sse2_bias.is_some() {
            asm.alu_ri(EncAluOp::Xor, GprSize::B32, GprRm::Reg(dst), 0x8000)?;
        }
        return Ok(());
    }

    if lane == LaneType::I8 {
        // 2B -> 1B in GPR (`dst = byte0`, `SCRATCH_GPR_EMIT = byte1`).
        let dst = gpr_op(alloc, inst_id, 1)?;
        asm.pextrw(GprRm::Reg(dst), t1, 0)?;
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

    use super::super::{EmitConfig, emit_function};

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
            if i + 2 < bytes.len() && bytes[i + 1] == 0x0F && bytes[i + 2] == opcode {
                count += 1;
            } else if i + 3 < bytes.len()
                && (bytes[i + 1] & 0xF0) == 0x40
                && bytes[i + 2] == 0x0F
                && bytes[i + 3] == opcode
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
        let chkstk_sym = if frame.needs_chkstk {
            Some(mi.chkstk_sym())
        } else {
            None
        };
        let emit_cfg = EmitConfig {
            format: module.target.object_format(),
            pic: true,
            features: lowered.features,
            patchable_min_prefix: 0,
            chkstk_sym,
            returns_wide_avx: lowered.returns_wide_avx,
            emit_debug: false,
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
}
