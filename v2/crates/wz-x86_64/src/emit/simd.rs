//! Wide-SIMD (`V128` / `V256` / `V512`) machine-code emission for `wz-x86_64`
//! (`07-wz-x86_64.md` §2).

#[path = "shuffle.rs"]
mod shuffle;
#[path = "simd_ext.rs"]
mod simd_ext;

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
            if bytes[..n].iter().all(|&b| b == 0) { emit_vec_zero(asm, *width, dst, f)?; }
            else { emit_vec_load_pool(asm, *width, dst, bytes[..n].to_vec(), f)?; }
            Ok(true)
        }
        MKind::ScalarFpConst { double, bits } => { simd_ext::emit_scalar_fp_const(asm, inst_id, alloc, *double, *bits, f)?; Ok(true) }
        MKind::ScalarFpImm { op, double, bits } => { simd_ext::emit_scalar_fp_imm(asm, inst_id, alloc, *op, *double, *bits, f)?; Ok(true) }
        MKind::ScalarFpMem { op, double, addr } => { simd_ext::emit_scalar_fp_mem(asm, inst_id, alloc, frame, *op, *double, *addr, f)?; Ok(true) }
        MKind::UcomiImm { double, bits } => { simd_ext::emit_ucomi_imm(asm, inst_id, alloc, *double, *bits, f)?; Ok(true) }
        MKind::UcomiMem { double, addr } => { simd_ext::emit_ucomi_mem(asm, inst_id, alloc, frame, *double, *addr, f)?; Ok(true) }
        MKind::VecLoad { width, aligned, addr } => { let mem = resolve_vaddr(*addr, alloc, inst_id, frame)?; let (dst, _) = vec_op(alloc, inst_id, addr_op_count(*addr))?; emit_vec_load(asm, *width, *aligned, dst, mem, f)?; Ok(true) }
        MKind::VecLoadZext { width, src_lane, dst_lane, addr } => { simd_ext::emit_vec_load_zext(asm, inst_id, alloc, frame, *width, *src_lane, *dst_lane, *addr, f)?; Ok(true) }
        MKind::VecShiftImm { op, width, lane, imm } => { simd_ext::emit_vec_shift_imm(asm, inst_id, alloc, *op, *width, *lane, *imm, f)?; Ok(true) }
        MKind::ScalarFpCmpMask { imm, double, rhs_bits } => { simd_ext::emit_scalar_fp_cmp_mask(asm, inst_id, alloc, *imm, *double, *rhs_bits, f)?; Ok(true) }
        MKind::ScalarFpBlend { double, zero_arm } => { simd_ext::emit_scalar_fp_blend(asm, inst_id, alloc, *double, *zero_arm, f)?; Ok(true) }
        MKind::VecStore { width, aligned, addr } => { let mem = resolve_vaddr(*addr, alloc, inst_id, frame)?; let (src, _) = vec_op(alloc, inst_id, addr_op_count(*addr))?; emit_vec_store(asm, *width, *aligned, mem, src, f)?; Ok(true) }
        MKind::VecMaskedLoad { width, lane } => {
            let (ptr, (mask, _), (passthru, _), (dst, _)) = (gpr_op(alloc, inst_id, 0)?, vec_op(alloc, inst_id, 1)?, vec_op(alloc, inst_id, 2)?, vec_op(alloc, inst_id, 3)?);
            emit_vec_masked_load(asm, *width, *lane, dst, ptr, mask, passthru, f)?; Ok(true)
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
            emit_vec_cmp(asm, inst_id, alloc, *width, *lane, *pred, dst, lhs, rhs, f)?;
            Ok(true)
        }
        MKind::VecPopcnt { width, lane } => {
            simd_ext::emit_vec_popcnt(asm, inst_id, alloc, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecSadZero { width, accumulate } => {
            emit_vec_sad_zero(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecSadAbsDiff { width, accumulate } => {
            emit_vec_sad_abs_diff(asm, inst_id, alloc, *width, *accumulate, f)?;
            Ok(true)
        }
        MKind::VecAvg { width, lane } => {
            emit_vec_avg(asm, inst_id, alloc, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecCvtI32ToF64 { width } => {
            emit_vec_cvt_i32_to_f64(asm, inst_id, alloc, *width, f)?;
            Ok(true)
        }
        MKind::VecGatherD32 { width, scale, disp } => {
            emit_vec_gather_d32(asm, inst_id, alloc, *width, *scale, *disp, f)?;
            Ok(true)
        }
        MKind::VecLzcnt { width, lane } => {
            simd_ext::emit_vec_lzcnt(asm, inst_id, alloc, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecCompressStore { width, lane } => {
            emit_vec_compress_store(asm, inst_id, alloc, *width, *lane, f)?;
            Ok(true)
        }
        MKind::VecF32ToU8Sat { width } => {
            emit_vec_f32_to_u8_sat(asm, inst_id, alloc, *width, f)?;
            Ok(true)
        }
        MKind::VecBf16Dot { width } => {
            emit_vec_bf16_dot(asm, inst_id, alloc, *width, f)?;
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
                VecWidth::V128 if !f.supports_avx() => if f.sse3 { asm.movddup(dst, VecRm::Reg(s))? } else { asm.pshufd(dst, VecRm::Reg(s), 0x44)? },
                VecWidth::V128 => asm.vmovddup(VecWidth::V128, dst, VecRm::Reg(s))?,
                VecWidth::V256 if f.supports_avx2() => asm.vbroadcastsd(dst, VecRm::Reg(s))?,
                VecWidth::V512 => asm.evex_vpbroadcastq(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(s))?,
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
                        asm.vmovd_to_xmm(VEC_SCRATCH, GprRm::Reg(g))?;
                        asm.vpbroadcastb(VecWidth::V128, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH))?;
                        asm.evex_vpbroadcastq(evex, dst, VecRm::Reg(VEC_SCRATCH))?;
                    }
                    LaneType::I16 => {
                        asm.vmovd_to_xmm(VEC_SCRATCH, GprRm::Reg(g))?;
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
                asm.movq_to_xmm_vex(dst, GprRm::Reg(g), f.supports_avx())?;
            } else {
                asm.movd_to_xmm_vex(dst, GprRm::Reg(g), f.supports_avx())?;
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
                    if f.supports_avx() { asm.vpunpcklbw(VecWidth::V128, dst, dst, VecRm::Reg(dst))?; asm.vpshuflw(VecWidth::V128, dst, VecRm::Reg(dst), 0)?; } else { asm.punpcklbw(dst, VecRm::Reg(dst))?; asm.pshuflw(dst, VecRm::Reg(dst), 0)?; }
                    asm.pshufd_vex(dst, VecRm::Reg(dst), 0, f.supports_avx())?;
                }
                (LaneType::I16, VecWidth::V128) => {
                    if f.supports_avx() { asm.vpshuflw(VecWidth::V128, dst, VecRm::Reg(dst), 0)?; } else { asm.pshuflw(dst, VecRm::Reg(dst), 0)?; }
                    asm.pshufd_vex(dst, VecRm::Reg(dst), 0, f.supports_avx())?;
                }
                (LaneType::I32, VecWidth::V128) => asm.pshufd_vex(dst, VecRm::Reg(dst), 0, f.supports_avx())?,
                (LaneType::I64, VecWidth::V128) => asm.pshufd_vex(dst, VecRm::Reg(dst), 0x44, f.supports_avx())?,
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
                } else if f.supports_avx2() && !matches!(lane, LaneType::F32 | LaneType::F64) {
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
                asm.pextrb_vex(GprRm::Reg(dst), lane_reg, sub_idx, f.supports_avx())?;
            } else {
                asm.pextrw_vex(GprRm::Reg(dst), lane_reg, sub_idx / 2, f.supports_avx())?;
                if (sub_idx & 1) != 0 {
                    asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(dst), 8)?;
                }
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(dst), 0xFF)?;
            }
        }
        LaneType::I16 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            asm.pextrw_vex(GprRm::Reg(dst), lane_reg, sub_idx, f.supports_avx())?;
        }
        LaneType::I32 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                asm.movd_from_xmm_vex(GprRm::Reg(dst), lane_reg, f.supports_avx())?;
            } else if f.sse41 {
                asm.pextrd_vex(GprRm::Reg(dst), lane_reg, sub_idx, f.supports_avx())?;
            } else {
                asm.pshufd_vex(VEC_SCRATCH, VecRm::Reg(lane_reg), sub_idx, f.supports_avx())?;
                asm.movd_from_xmm_vex(GprRm::Reg(dst), VEC_SCRATCH, f.supports_avx())?;
            }
        }
        LaneType::I64 => {
            let dst = gpr_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                asm.movq_from_xmm_vex(GprRm::Reg(dst), lane_reg, f.supports_avx())?;
            } else if f.sse41 {
                asm.pextrq_vex(GprRm::Reg(dst), lane_reg, sub_idx, f.supports_avx())?;
            } else {
                asm.pshufd_vex(VEC_SCRATCH, VecRm::Reg(lane_reg), 0xEE, f.supports_avx())?;
                asm.movq_from_xmm_vex(GprRm::Reg(dst), VEC_SCRATCH, f.supports_avx())?;
            }
        }
        LaneType::F32 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                emit_vec_mov(asm, VecWidth::V128, dst, lane_reg, f)?;
            } else if dst.enc() >= 16 {
                asm.pshufd_vex(VEC_SCRATCH, VecRm::Reg(lane_reg), sub_idx, f.supports_avx())?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            } else {
                asm.pshufd_vex(dst, VecRm::Reg(lane_reg), sub_idx, f.supports_avx())?;
            }
        }
        LaneType::F64 => {
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            if sub_idx == 0 {
                emit_vec_mov(asm, VecWidth::V128, dst, lane_reg, f)?;
            } else if dst.enc() >= 16 {
                asm.pshufd_vex(VEC_SCRATCH, VecRm::Reg(lane_reg), 0xEE, f.supports_avx())?;
                emit_vec_mov(asm, VecWidth::V128, dst, VEC_SCRATCH, f)?;
            } else if f.supports_avx() { asm.vshufpd(VecWidth::V128, dst, lane_reg, VecRm::Reg(lane_reg), 1)?; } else { asm.pshufd(dst, VecRm::Reg(lane_reg), 0xEE)?; }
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
                asm.pinsrb_vex(dst, GprRm::Reg(val_gpr), sub_idx, f.supports_avx())?;
            } else {
                // Baseline SSE2 byte insert via 16-bit `pextrw` + byte splice + `pinsrw`.
                let word_idx = sub_idx / 2;
                let is_hi = (sub_idx & 1) != 0;
                asm.pextrw_vex(GprRm::Reg(SCRATCH_GPR_EMIT), dst, word_idx, f.supports_avx())?;
                if is_hi {
                    asm.shift_imm(EncShiftOp::Rol, GprSize::B16, GprRm::Reg(SCRATCH_GPR_EMIT), 8)?;
                }
                asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 0xFF00)?;
                asm.alu_rr(EncAluOp::Or, GprSize::B8, SCRATCH_GPR_EMIT, val_gpr)?;
                if is_hi {
                    asm.shift_imm(EncShiftOp::Rol, GprSize::B16, GprRm::Reg(SCRATCH_GPR_EMIT), 8)?;
                }
                asm.pinsrw_vex(dst, GprRm::Reg(SCRATCH_GPR_EMIT), word_idx, f.supports_avx())?;
            }
        }
        LaneType::I16 => {
            asm.pinsrw_vex(dst, GprRm::Reg(val_gpr), sub_idx, f.supports_avx())?;
        }
        LaneType::I32 | LaneType::F32 => {
            if f.sse41 {
                asm.pinsrd_vex(dst, GprRm::Reg(val_gpr), sub_idx, f.supports_avx())?;
            } else {
                // Baseline SSE2 32-bit insert via two 16-bit `pinsrw`s.
                asm.pinsrw_vex(dst, GprRm::Reg(val_gpr), sub_idx * 2, f.supports_avx())?;
                if val_gpr != SCRATCH_GPR_EMIT {
                    asm.mov_rr(GprSize::B32, SCRATCH_GPR_EMIT, val_gpr)?;
                }
                asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
                asm.pinsrw_vex(dst, GprRm::Reg(SCRATCH_GPR_EMIT), sub_idx * 2 + 1, f.supports_avx())?;
            }
        }
        LaneType::I64 | LaneType::F64 => {
            if f.sse41 {
                asm.pinsrq_vex(dst, GprRm::Reg(val_gpr), sub_idx, f.supports_avx())?;
            } else if dst != VEC_SCRATCH {
                // Baseline SSE2 64-bit insert via `movq` + `movsd` (lane 0) / `punpcklqdq` (lane 1).
                asm.movq_to_xmm_vex(VEC_SCRATCH, GprRm::Reg(val_gpr), f.supports_avx())?;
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
                asm.pinsrw_vex(dst, GprRm::Reg(SCRATCH_GPR_EMIT), base_w, f.supports_avx())?;
                for step in 1..4u8 {
                    asm.shift_imm(EncShiftOp::Shr, GprSize::B64, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
                    asm.pinsrw_vex(dst, GprRm::Reg(SCRATCH_GPR_EMIT), base_w + step, f.supports_avx())?;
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
    if lane == LaneType::F16 { return Err(CodegenError::unsupported("f16 VecInsertLane")); }
    if width == VecWidth::V128 && simd_ext::try_emit_vec_insert_lane_fp_v128(asm, inst_id, alloc, lane, index, vec_in, dst, f)? { return Ok(()); }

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
            asm.movd_from_xmm_vex(GprRm::Reg(SCRATCH_GPR_EMIT), s_low, f.supports_avx())?;
        } else {
            asm.movq_from_xmm_vex(GprRm::Reg(SCRATCH_GPR_EMIT), s_low, f.supports_avx())?;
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
        (LaneType::I16, _) => {
            simd_ext::emit_vec_movemask_i16(asm, width, dst, src, f)?;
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
            simd_ext::emit_vec_select_v512_msb(asm, lane, mreg, mask, f)?;
        } else {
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
        VecArithOp::Swizzle => {
            return simd_ext::emit_vec_swizzle(asm, inst_id, alloc, width, lane, f);
        }
        VecArithOp::SwizzleInLane16 => {
            return simd_ext::emit_vec_swizzle_in_lane16(asm, inst_id, alloc, width, f);
        }
        VecArithOp::SwizzleVpermd => {
            let ((table, _), (indices, _), (dst, _)) = (vec_op(alloc, inst_id, 0)?, vec_op(alloc, inst_id, 1)?, vec_op(alloc, inst_id, 2)?);
            return asm.vpermd(dst, indices, VecRm::Reg(table)).map_err(Into::into);
        }
        VecArithOp::MulLow32To64 | VecArithOp::MulLowS32To64 => return simd_ext::emit_vec_mul_low32_to_64(asm, inst_id, alloc, width, op == VecArithOp::MulLowS32To64, f),
        VecArithOp::Floor | VecArithOp::Ceil | VecArithOp::Trunc | VecArithOp::Round => {
            return simd_ext::emit_vec_round(asm, inst_id, alloc, op, width, lane, f);
        }
        VecArithOp::ConcatHalves => {
            return simd_ext::emit_vec_concat_halves(asm, inst_id, alloc, width, f);
        }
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
            let use_evex = width == VecWidth::V512
                || ((dst.enc() >= 16 || b.enc() >= 16 || c.enc() >= 16 || !f.fma)
                    && f.supports_avx512()
                    && f.avx512vl);
            if !use_evex && !(f.fma && f.supports_avx()) {
                return Err(CodegenError::unsupported(
                    "vector FMA requires FMA3 or AVX-512",
                ));
            }
            emit_vec_mov(asm, width, dst, a, f)?;
            match (lane, use_evex) {
                (LaneType::F32, false) => asm.vfmadd213ps(width, dst, b, VecRm::Reg(c))?,
                (LaneType::F64, false) => asm.vfmadd213pd(width, dst, b, VecRm::Reg(c))?,
                (LaneType::F32, true) => {
                    asm.evex_vfmadd213ps(EvexConfig::new(width), dst, b, VecRm::Reg(c))?;
                }
                (LaneType::F64, true) => {
                    asm.evex_vfmadd213pd(EvexConfig::new(width), dst, b, VecRm::Reg(c))?;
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

    // Branchless bit-exact IEEE-754 `minNum`/`maxNum` across V128/V256/V512.
    if lane.is_float() && matches!(op, VecArithOp::Min | VecArithOp::Max) {
        return emit_vec_fp_minmax(
            asm,
            inst_id,
            alloc,
            op == VecArithOp::Min,
            width,
            lane,
            lhs,
            rhs,
            dst,
            f,
        );
    }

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
    inst_id: Inst,
    alloc: &AllocOutput,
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
                LaneType::I64 => simd_ext::emit_sse2_i64_eq(asm, d, r)?,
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
            if lane == LaneType::I64 && !f.sse42 {
                let (t1, _) = vec_op(alloc, inst_id, 3)?;
                let (t2, _) = vec_op(alloc, inst_id, 4)?;
                return simd_ext::emit_sse2_i64_gt(asm, d, a, b, t1, t2, f);
            }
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

#[allow(clippy::too_many_arguments)]
fn emit_vec_fp_minmax(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    is_min: bool,
    width: VecWidth,
    lane: LaneType,
    lhs: VecReg,
    rhs: VecReg,
    dst: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let double = match lane {
        LaneType::F32 => false,
        LaneType::F64 => true,
        _ => return Err(CodegenError::unsupported("vector FP min/max lane")),
    };
    // `dst`, `t1`, and `t2` are `EarlyClobber` so all three are disjoint from `lhs`, `rhs`,
    // and each other. Sequence:
    //   t1 = select(isnan(lhs), rhs, lhs)
    //   t2 = select(isnan(rhs), t1, rhs)
    //   res = is_min ? (hw_min(t1, t2) | hw_min(t2, t1)) : (hw_max(t1, t2) & hw_max(t2, t1))
    // Preserves exact IEEE-754 `minNum`/`maxNum`, `-0.0`/`+0.0` tie-breaking, and NaN parity.
    let (t1, _) = vec_op(alloc, inst_id, 3)?;
    let (t2, _) = vec_op(alloc, inst_id, 4)?;
    if width == VecWidth::V512 {
        let evex = EvexConfig::new(VecWidth::V512);
        let merge = evex.with_mask(EvexMask::merge(SCRATCH_KREG));
        if double {
            asm.evex_vcmppd(evex, SCRATCH_KREG, lhs, VecRm::Reg(lhs), 3)?;
            asm.evex_vmovdqa64_rm(evex, t1, VecRm::Reg(lhs))?;
            asm.evex_vmovdqa64_rm(merge, t1, VecRm::Reg(rhs))?;
            asm.evex_vcmppd(evex, SCRATCH_KREG, rhs, VecRm::Reg(rhs), 3)?;
            asm.evex_vmovdqa64_rm(evex, t2, VecRm::Reg(rhs))?;
            asm.evex_vmovdqa64_rm(merge, t2, VecRm::Reg(t1))?;
            if is_min {
                asm.evex_vminpd(evex, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.evex_vminpd(evex, dst, t2, VecRm::Reg(t1))?;
                asm.evex_vpord(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.evex_vmaxpd(evex, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.evex_vmaxpd(evex, dst, t2, VecRm::Reg(t1))?;
                asm.evex_vpandd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            }
        } else {
            asm.evex_vcmpps(evex, SCRATCH_KREG, lhs, VecRm::Reg(lhs), 3)?;
            asm.evex_vmovdqa32_rm(evex, t1, VecRm::Reg(lhs))?;
            asm.evex_vmovdqa32_rm(merge, t1, VecRm::Reg(rhs))?;
            asm.evex_vcmpps(evex, SCRATCH_KREG, rhs, VecRm::Reg(rhs), 3)?;
            asm.evex_vmovdqa32_rm(evex, t2, VecRm::Reg(rhs))?;
            asm.evex_vmovdqa32_rm(merge, t2, VecRm::Reg(t1))?;
            if is_min {
                asm.evex_vminps(evex, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.evex_vminps(evex, dst, t2, VecRm::Reg(t1))?;
                asm.evex_vpord(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.evex_vmaxps(evex, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.evex_vmaxps(evex, dst, t2, VecRm::Reg(t1))?;
                asm.evex_vpandd(evex, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            }
        }
        return Ok(());
    }

    if f.supports_avx() {
        if double {
            asm.vcmppd(width, VEC_SCRATCH, lhs, VecRm::Reg(lhs), 3)?;
            asm.vblendvpd(width, t1, lhs, VecRm::Reg(rhs), VEC_SCRATCH)?;
            asm.vcmppd(width, VEC_SCRATCH, rhs, VecRm::Reg(rhs), 3)?;
            asm.vblendvpd(width, t2, rhs, VecRm::Reg(t1), VEC_SCRATCH)?;
            if is_min {
                asm.vminpd(width, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.vminpd(width, dst, t2, VecRm::Reg(t1))?;
                asm.vorps(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.vmaxpd(width, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.vmaxpd(width, dst, t2, VecRm::Reg(t1))?;
                asm.vandps(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            }
        } else {
            asm.vcmpps(width, VEC_SCRATCH, lhs, VecRm::Reg(lhs), 3)?;
            asm.vblendvps(width, t1, lhs, VecRm::Reg(rhs), VEC_SCRATCH)?;
            asm.vcmpps(width, VEC_SCRATCH, rhs, VecRm::Reg(rhs), 3)?;
            asm.vblendvps(width, t2, rhs, VecRm::Reg(t1), VEC_SCRATCH)?;
            if is_min {
                asm.vminps(width, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.vminps(width, dst, t2, VecRm::Reg(t1))?;
                asm.vorps(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                asm.vmaxps(width, VEC_SCRATCH, t1, VecRm::Reg(t2))?;
                asm.vmaxps(width, dst, t2, VecRm::Reg(t1))?;
                asm.vandps(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            }
        }
        return Ok(());
    }

    // Baseline SSE2 (`V128`): exact branchless bitwise blend.
    emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, lhs, f)?;
    if double {
        asm.cmppd(VEC_SCRATCH, VecRm::Reg(lhs), 3)?;
    } else {
        asm.cmpps(VEC_SCRATCH, VecRm::Reg(lhs), 3)?;
    }
    emit_vec_mov(asm, VecWidth::V128, t1, rhs, f)?;
    asm.pxor(t1, VecRm::Reg(lhs))?;
    asm.pand(t1, VecRm::Reg(VEC_SCRATCH))?;
    asm.pxor(t1, VecRm::Reg(lhs))?;

    emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, rhs, f)?;
    if double {
        asm.cmppd(VEC_SCRATCH, VecRm::Reg(rhs), 3)?;
    } else {
        asm.cmpps(VEC_SCRATCH, VecRm::Reg(rhs), 3)?;
    }
    emit_vec_mov(asm, VecWidth::V128, t2, t1, f)?;
    asm.pxor(t2, VecRm::Reg(rhs))?;
    asm.pand(t2, VecRm::Reg(VEC_SCRATCH))?;
    asm.pxor(t2, VecRm::Reg(rhs))?;

    emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, t1, f)?;
    emit_vec_mov(asm, VecWidth::V128, dst, t2, f)?;
    match (is_min, double) {
        (true, false) => {
            asm.minps(VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.minps(dst, VecRm::Reg(t1))?;
            asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        (true, true) => {
            asm.minpd(VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.minpd(dst, VecRm::Reg(t1))?;
            asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        (false, false) => {
            asm.maxps(VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.maxps(dst, VecRm::Reg(t1))?;
            asm.pand(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        (false, true) => {
            asm.maxpd(VEC_SCRATCH, VecRm::Reg(t2))?;
            asm.maxpd(dst, VecRm::Reg(t1))?;
            asm.pand(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
    }
    Ok(())
}

fn emit_vec_sad_zero(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 {
        if !(f.supports_avx512() && f.avx512bw) {
            return Err(CodegenError::unsupported("V512 VecSadZero without AVX-512BW"));
        }
        let evex = EvexConfig::new(VecWidth::V512);
        emit_vec_zero(asm, VecWidth::V512, VEC_SCRATCH, f)?;
        if accumulate {
            let (acc, _) = vec_op(alloc, inst_id, 0)?;
            let (x, _) = vec_op(alloc, inst_id, 1)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            let (t1, _) = vec_op(alloc, inst_id, 3)?;
            asm.evex_vpsadbw(evex, t1, x, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpaddq(evex, dst, acc, VecRm::Reg(t1))?;
        } else {
            let (x, _) = vec_op(alloc, inst_id, 0)?;
            let (dst, _) = vec_op(alloc, inst_id, 1)?;
            asm.evex_vpsadbw(evex, dst, x, VecRm::Reg(VEC_SCRATCH))?;
        }
        return Ok(());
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

fn emit_vec_sad_abs_diff(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    accumulate: bool,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 {
        if !(f.supports_avx512() && f.avx512bw) {
            return Err(CodegenError::unsupported(
                "V512 VecSadAbsDiff without AVX-512BW",
            ));
        }
        let evex = EvexConfig::new(VecWidth::V512);
        if accumulate {
            let (acc, _) = vec_op(alloc, inst_id, 0)?;
            let (a, _) = vec_op(alloc, inst_id, 1)?;
            let (b, _) = vec_op(alloc, inst_id, 2)?;
            let (dst, _) = vec_op(alloc, inst_id, 3)?;
            let (t1, _) = vec_op(alloc, inst_id, 4)?;
            asm.evex_vpsadbw(evex, t1, a, VecRm::Reg(b))?;
            asm.evex_vpaddq(evex, dst, acc, VecRm::Reg(t1))?;
        } else {
            let (a, _) = vec_op(alloc, inst_id, 0)?;
            let (b, _) = vec_op(alloc, inst_id, 1)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            asm.evex_vpsadbw(evex, dst, a, VecRm::Reg(b))?;
        }
        return Ok(());
    }
    if width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecSadAbsDiff without AVX2"));
    }
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    if accumulate {
        let (acc, _) = vec_op(alloc, inst_id, 0)?;
        let (a, _) = vec_op(alloc, inst_id, 1)?;
        let (b, _) = vec_op(alloc, inst_id, 2)?;
        let (dst, _) = vec_op(alloc, inst_id, 3)?;
        let (t1, _) = vec_op(alloc, inst_id, 4)?;
        if use_vex {
            asm.vpsadbw(width, t1, a, VecRm::Reg(b))?;
            asm.vpaddq(width, dst, acc, VecRm::Reg(t1))?;
        } else {
            emit_vec_mov(asm, VecWidth::V128, t1, a, f)?;
            asm.psadbw(t1, VecRm::Reg(b))?;
            asm.paddq(dst, VecRm::Reg(t1))?;
        }
    } else {
        let (a, _) = vec_op(alloc, inst_id, 0)?;
        let (b, _) = vec_op(alloc, inst_id, 1)?;
        let (dst, _) = vec_op(alloc, inst_id, 2)?;
        if use_vex {
            asm.vpsadbw(width, dst, a, VecRm::Reg(b))?;
        } else {
            let r = if dst == b && dst != a {
                a
            } else {
                emit_vec_mov(asm, VecWidth::V128, dst, a, f)?;
                b
            };
            asm.psadbw(dst, VecRm::Reg(r))?;
        }
    }
    Ok(())
}

fn emit_vec_avg(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    let (rhs, _) = vec_op(alloc, inst_id, 1)?;
    let (dst, _) = vec_op(alloc, inst_id, 2)?;
    if width == VecWidth::V512 {
        if !(f.supports_avx512() && f.avx512bw) {
            return Err(CodegenError::unsupported("V512 VecAvg without AVX-512BW"));
        }
        let evex = EvexConfig::new(VecWidth::V512);
        match lane {
            LaneType::I8 => asm.evex_vpavgb(evex, dst, lhs, VecRm::Reg(rhs))?,
            LaneType::I16 => asm.evex_vpavgw(evex, dst, lhs, VecRm::Reg(rhs))?,
            _ => return Err(CodegenError::unsupported("VecAvg lane")),
        }
        return Ok(());
    }
    let use_vex = f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx());
    if width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecAvg without AVX2"));
    }
    if use_vex {
        match lane {
            LaneType::I8 => asm.vpavgb(width, dst, lhs, VecRm::Reg(rhs))?,
            LaneType::I16 => asm.vpavgw(width, dst, lhs, VecRm::Reg(rhs))?,
            _ => return Err(CodegenError::unsupported("VecAvg lane")),
        }
    } else {
        let r = if dst == rhs && dst != lhs {
            lhs
        } else {
            emit_vec_mov(asm, VecWidth::V128, dst, lhs, f)?;
            rhs
        };
        match lane {
            LaneType::I8 => asm.pavgb(dst, VecRm::Reg(r))?,
            LaneType::I16 => asm.pavgw(dst, VecRm::Reg(r))?,
            _ => return Err(CodegenError::unsupported("VecAvg lane")),
        }
    }
    Ok(())
}

fn emit_vec_cvt_i32_to_f64(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    match width {
        VecWidth::V128 => {
            if f.supports_avx() {
                asm.vcvtdq2pd(VecWidth::V128, dst, VecRm::Reg(src))?;
            } else {
                asm.cvtdq2pd(dst, VecRm::Reg(src))?;
            }
        }
        VecWidth::V256 => {
            if !f.supports_avx() {
                return Err(CodegenError::unsupported("V256 VecCvtI32ToF64 without AVX"));
            }
            asm.vcvtdq2pd(VecWidth::V256, dst, VecRm::Reg(src))?;
        }
        VecWidth::V512 => {
            if !f.supports_avx512() {
                return Err(CodegenError::unsupported(
                    "V512 VecCvtI32ToF64 without AVX-512F",
                ));
            }
            asm.evex_vcvtdq2pd(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(src))?;
        }
    }
    Ok(())
}

fn emit_vec_gather_d32(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    scale: crate::enc::regs::Scale,
    disp: i32,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !f.supports_avx2() || !matches!(width, VecWidth::V128 | VecWidth::V256) {
        return Err(CodegenError::unsupported(
            "VecGatherD32 requires AVX2 (V128/V256)",
        ));
    }
    let base = gpr_op(alloc, inst_id, 0)?;
    let (vidx, _) = vec_op(alloc, inst_id, 1)?;
    let (mask_in, _) = vec_op(alloc, inst_id, 2)?;
    let (dst, _) = vec_op(alloc, inst_id, 3)?;
    let (mask_clobber, _) = vec_op(alloc, inst_id, 4)?;
    emit_vec_mov(asm, width, mask_clobber, mask_in, f)?;
    if alloc.inst_allocs(inst_id).len() >= 6 {
        let (passthru, _) = vec_op(alloc, inst_id, 5)?;
        emit_vec_mov(asm, width, dst, passthru, f)?;
    } else {
        emit_vec_zero(asm, width, dst, f)?;
    }
    asm.vpgatherdd(width, dst, base, vidx, scale, disp, mask_clobber)?;
    Ok(())
}

fn emit_vec_compress_store(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !(f.supports_avx512() && (width == VecWidth::V512 || f.avx512vl)) {
        return Err(CodegenError::unsupported(
            "VecCompressStore requires AVX-512F",
        ));
    }
    let ptr = gpr_op(alloc, inst_id, 0)?;
    let k = if let Some(kreg) = crate::regs::kreg_of(alloc.inst_allocs(inst_id)[1]) {
        kreg
    } else {
        let (mask_vec, _) = vec_op(alloc, inst_id, 1)?;
        emit_mask_vec_to_kreg(asm, width, lane, mask_vec, f)?;
        SCRATCH_KREG
    };
    let (src, _) = vec_op(alloc, inst_id, 2)?;
    let cfg = EvexConfig::new(width).with_mask(EvexMask::merge(k));
    let mem = Mem::base(ptr, 0);
    match lane {
        LaneType::I32 | LaneType::F32 => asm.evex_vpcompressd_mr(cfg, mem, src)?,
        LaneType::I64 | LaneType::F64 => asm.evex_vpcompressq_mr(cfg, mem, src)?,
        _ => return Err(CodegenError::unsupported("VecCompressStore lane")),
    }
    Ok(())
}

fn emit_vec_f32_to_u8_sat(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !matches!(width, VecWidth::V128 | VecWidth::V256) {
        return Err(CodegenError::unsupported("VecF32ToU8Sat width"));
    }
    if width == VecWidth::V256 && !f.supports_avx2() {
        return Err(CodegenError::unsupported("V256 VecF32ToU8Sat without AVX2"));
    }
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    let lanes = (width.bytes() / 4) as usize;
    let mut c255_bytes = Vec::with_capacity(width.bytes() as usize);
    for _ in 0..lanes {
        c255_bytes.extend_from_slice(&255.0f32.to_le_bytes());
    }
    let c255_lbl = asm.add_const_pool(width.bytes(), c255_bytes);
    let c255_mem = VecRm::Mem(Mem::rip_label(c255_lbl));
    // Note: x86 `maxps(x, 0.0)` returns the second operand (`0.0`) on NaN!
    emit_vec_zero(asm, width, VEC_SCRATCH, f)?;
    if f.supports_avx2() || (width == VecWidth::V128 && f.supports_avx()) {
        asm.vmaxps(width, dst, src, VecRm::Reg(VEC_SCRATCH))?;
        asm.vminps(width, dst, dst, c255_mem)?;
        asm.vcvtps2dq(width, dst, VecRm::Reg(dst))?;
        asm.vpackusdw(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
        asm.vpackuswb(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
    } else {
        emit_vec_mov(asm, VecWidth::V128, dst, src, f)?;
        asm.maxps(dst, VecRm::Reg(VEC_SCRATCH))?;
        asm.minps(dst, c255_mem)?;
        asm.cvtps2dq(dst, VecRm::Reg(dst))?;
        if f.sse41 {
            asm.packusdw(dst, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            // Clamped values are in `[0, 255]`, so `packssdw` is exact on baseline SSE2.
            asm.packssdw(dst, VecRm::Reg(VEC_SCRATCH))?;
        }
        asm.packuswb(dst, VecRm::Reg(VEC_SCRATCH))?;
    }
    Ok(())
}

fn emit_vec_bf16_dot(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if !(f.supports_avx512_bf16() && (width == VecWidth::V512 || f.avx512vl)) {
        return Err(CodegenError::unsupported(
            "VecBf16Dot requires AVX-512 BF16",
        ));
    }
    let (acc, _) = vec_op(alloc, inst_id, 0)?;
    let (a, _) = vec_op(alloc, inst_id, 1)?;
    let (b, _) = vec_op(alloc, inst_id, 2)?;
    let (dst, _) = vec_op(alloc, inst_id, 3)?;
    let evex = EvexConfig::new(width);
    if dst != acc {
        asm.evex_vmovdqa64_rm(evex, dst, VecRm::Reg(acc))?;
    }
    asm.evex_vdpbf16ps(evex, dst, a, VecRm::Reg(b))?;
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

    // Fast path 1: AVX-512 VNNI (`evex_vpdpbusd`) for V512 (and V128/V256 with AVX-512VL).
    if f.supports_avx512_vnni() && (width == VecWidth::V512 || f.avx512vl) {
        let evex = EvexConfig::new(width);
        let n = width.bytes() as usize;
        if signed {
            // Exact `i8*i8 -> i32`: `(a ^ 0x80) = a + 128` as `u8`, so
            // `vpdpbusd(a^0x80, b) - vpdpbusd(0x80, b) == sum(a_k * b_k)`.
            let c80_lbl = asm.add_const_pool(width.bytes(), vec![0x80u8; n]);
            let c80_mem = VecRm::Mem(Mem::rip_label(c80_lbl));
            asm.evex_vpxord(evex, t1, a, c80_mem)?;
            asm.evex_vmovdqa64_rm(evex, VEC_SCRATCH, c80_mem)?;
            emit_vec_zero(asm, width, t2, f)?;
            asm.evex_vpdpbusd(evex, t2, VEC_SCRATCH, VecRm::Reg(b))?;
            if !accumulate {
                emit_vec_zero(asm, width, dst, f)?;
            }
            asm.evex_vpdpbusd(evex, dst, t1, VecRm::Reg(b))?;
            asm.evex_vpsubd(evex, dst, dst, VecRm::Reg(t2))?;
        } else {
            // Exact `u8*u8 -> i32`: split `b = 2*(b>>1) + (b&1)` so both halves fit in `[0, 127]`.
            let m7f_lbl = asm.add_const_pool(width.bytes(), vec![0x7Fu8; n]);
            let m01_lbl = asm.add_const_pool(width.bytes(), vec![0x01u8; n]);
            asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(b), 1)?;
            asm.evex_vpandd(evex, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m7f_lbl)))?;
            emit_vec_zero(asm, width, t1, f)?;
            asm.evex_vpdpbusd(evex, t1, a, VecRm::Reg(VEC_SCRATCH))?;
            asm.evex_vpaddd(evex, t1, t1, VecRm::Reg(t1))?;
            asm.evex_vpandd(evex, t2, b, VecRm::Mem(Mem::rip_label(m01_lbl)))?;
            asm.evex_vpdpbusd(evex, t1, a, VecRm::Reg(t2))?;
            if accumulate {
                asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(t1))?;
            } else {
                asm.evex_vmovdqa64_rm(evex, dst, VecRm::Reg(t1))?;
            }
        }
        return Ok(());
    }

    // Fast path 2: VEX AVX-VNNI (`vpdpbusd`) for V128/V256 when all registers are in `0..15`.
    if f.supports_avx_vnni()
        && matches!(width, VecWidth::V128 | VecWidth::V256)
        && a.enc() < 16
        && b.enc() < 16
        && dst.enc() < 16
        && t1.enc() < 16
        && t2.enc() < 16
    {
        let n = width.bytes() as usize;
        if signed {
            let c80_lbl = asm.add_const_pool(width.bytes(), vec![0x80u8; n]);
            let c80_mem = VecRm::Mem(Mem::rip_label(c80_lbl));
            asm.vpxor(width, t1, a, c80_mem)?;
            asm.vmovdqu_rm(width, VEC_SCRATCH, c80_mem)?;
            emit_vec_zero(asm, width, t2, f)?;
            asm.vpdpbusd(width, t2, VEC_SCRATCH, VecRm::Reg(b))?;
            if !accumulate {
                emit_vec_zero(asm, width, dst, f)?;
            }
            asm.vpdpbusd(width, dst, t1, VecRm::Reg(b))?;
            asm.vpsubd(width, dst, dst, VecRm::Reg(t2))?;
        } else {
            let m7f_lbl = asm.add_const_pool(width.bytes(), vec![0x7Fu8; n]);
            let m01_lbl = asm.add_const_pool(width.bytes(), vec![0x01u8; n]);
            asm.vpsrlw_imm(width, VEC_SCRATCH, b, 1)?;
            asm.vpand(width, VEC_SCRATCH, VEC_SCRATCH, VecRm::Mem(Mem::rip_label(m7f_lbl)))?;
            emit_vec_zero(asm, width, t1, f)?;
            asm.vpdpbusd(width, t1, a, VecRm::Reg(VEC_SCRATCH))?;
            asm.vpaddd(width, t1, t1, VecRm::Reg(t1))?;
            asm.vpand(width, t2, b, VecRm::Mem(Mem::rip_label(m01_lbl)))?;
            asm.vpdpbusd(width, t1, a, VecRm::Reg(t2))?;
            if accumulate {
                asm.vpaddd(width, dst, dst, VecRm::Reg(t1))?;
            } else {
                emit_vec_mov(asm, width, dst, t1, f)?;
            }
        }
        return Ok(());
    }

    // Fallback 1: V512 AVX-512BW exact even/odd byte widening + `evex_vpmaddwd`.
    if width == VecWidth::V512 {
        if !(f.supports_avx512() && f.avx512bw) {
            return Err(CodegenError::unsupported(
                "V512 VecUDot/VecSDot requires AVX-512 VNNI or AVX-512BW",
            ));
        }
        let evex = EvexConfig::new(VecWidth::V512);
        if signed {
            asm.evex_vpsllw_imm(evex, t1, VecRm::Reg(a), 8)?;
            asm.evex_vpsraw_imm(evex, t1, VecRm::Reg(t1), 8)?;
            asm.evex_vpsllw_imm(evex, VEC_SCRATCH, VecRm::Reg(b), 8)?;
            asm.evex_vpsraw_imm(evex, VEC_SCRATCH, VecRm::Reg(VEC_SCRATCH), 8)?;
        } else {
            let m00ff = asm.add_const_pool(64, [0xFF, 0x00].repeat(32));
            let m00ff_mem = VecRm::Mem(Mem::rip_label(m00ff));
            asm.evex_vpandd(evex, t1, a, m00ff_mem)?;
            asm.evex_vpandd(evex, VEC_SCRATCH, b, m00ff_mem)?;
        }
        asm.evex_vpmaddwd(evex, t1, t1, VecRm::Reg(VEC_SCRATCH))?;

        if signed {
            asm.evex_vpsraw_imm(evex, t2, VecRm::Reg(a), 8)?;
            asm.evex_vpsraw_imm(evex, VEC_SCRATCH, VecRm::Reg(b), 8)?;
        } else {
            asm.evex_vpsrlw_imm(evex, t2, VecRm::Reg(a), 8)?;
            asm.evex_vpsrlw_imm(evex, VEC_SCRATCH, VecRm::Reg(b), 8)?;
        }
        asm.evex_vpmaddwd(evex, t2, t2, VecRm::Reg(VEC_SCRATCH))?;

        asm.evex_vpaddd(evex, t1, t1, VecRm::Reg(t2))?;
        if accumulate {
            asm.evex_vpaddd(evex, dst, dst, VecRm::Reg(t1))?;
        } else {
            asm.evex_vmovdqa64_rm(evex, dst, VecRm::Reg(t1))?;
        }
        return Ok(());
    }

    // Fallback 2: AVX2 VEX exact even/odd byte widening + `vpmaddwd` (V256 and V128).
    if f.supports_avx2() && matches!(width, VecWidth::V128 | VecWidth::V256) {
        if signed {
            asm.vpsllw_imm(width, t1, a, 8)?;
            asm.vpsraw_imm(width, t1, t1, 8)?;
            asm.vpsllw_imm(width, VEC_SCRATCH, b, 8)?;
            asm.vpsraw_imm(width, VEC_SCRATCH, VEC_SCRATCH, 8)?;
        } else {
            let m00ff = asm.add_const_pool(width.bytes(), [0xFF, 0x00].repeat((width.bytes() / 2) as usize));
            let m00ff_mem = VecRm::Mem(Mem::rip_label(m00ff));
            asm.vpand(width, t1, a, m00ff_mem)?;
            asm.vpand(width, VEC_SCRATCH, b, m00ff_mem)?;
        }
        asm.vpmaddwd(width, t1, t1, VecRm::Reg(VEC_SCRATCH))?;

        if signed {
            asm.vpsraw_imm(width, t2, a, 8)?;
            asm.vpsraw_imm(width, VEC_SCRATCH, b, 8)?;
        } else {
            asm.vpsrlw_imm(width, t2, a, 8)?;
            asm.vpsrlw_imm(width, VEC_SCRATCH, b, 8)?;
        }
        asm.vpmaddwd(width, t2, t2, VecRm::Reg(VEC_SCRATCH))?;

        asm.vpaddd(width, t1, t1, VecRm::Reg(t2))?;
        if accumulate {
            asm.vpaddd(width, dst, dst, VecRm::Reg(t1))?;
        } else {
            emit_vec_mov(asm, width, dst, t1, f)?;
        }
        return Ok(());
    }

    if width != VecWidth::V128 {
        return Err(CodegenError::unsupported("wide VecUDot/VecSDot without AVX2"));
    }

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
    if width == VecWidth::V512 {
        if !(f.supports_avx512() && f.avx512bw) {
            return Err(CodegenError::unsupported(
                "V512 VecMaddWD without AVX-512BW",
            ));
        }
        let evex = EvexConfig::new(VecWidth::V512);
        if accumulate {
            let (acc, _) = vec_op(alloc, inst_id, 0)?;
            let (a, _) = vec_op(alloc, inst_id, 1)?;
            let (b, _) = vec_op(alloc, inst_id, 2)?;
            let (dst, _) = vec_op(alloc, inst_id, 3)?;
            asm.evex_vpmaddwd(evex, VEC_SCRATCH, a, VecRm::Reg(b))?;
            asm.evex_vpaddd(evex, dst, acc, VecRm::Reg(VEC_SCRATCH))?;
        } else {
            let (a, _) = vec_op(alloc, inst_id, 0)?;
            let (b, _) = vec_op(alloc, inst_id, 1)?;
            let (dst, _) = vec_op(alloc, inst_id, 2)?;
            asm.evex_vpmaddwd(evex, dst, a, VecRm::Reg(b))?;
        }
        return Ok(());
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

        // Variable per-lane shifts (AVX-512F for I32/I64, AVX-512BW for I8/I16)
        (VecArithOp::Shl | VecArithOp::LShr | VecArithOp::AShr, LaneType::I8) if f.avx512bw => {
            simd_ext::emit_v512_i8_shift(asm, inst_id, alloc, op, lhs, rhs, dst, f)?;
        }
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


#[path = "simd_reduce.rs"]
mod simd_reduce;
use simd_reduce::emit_vec_reduce;
