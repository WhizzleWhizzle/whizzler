//! Machine-code emitters for RIP-relative constant-RHS vector arithmetic (`MKind::VecArithConst`),
//! `ExtractLo128`/`ExtractHi128`, and domain-aware `ConcatHalves`.

use wz_ir::LaneType;
use wz_regalloc::{AllocOutput, Inst};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Mem, VecRm, VecWidth};
use crate::vcode::VecArithOp;

use super::shuffle::emit_vec_mov;
use super::vec_op;

/// Emits a binary vector arithmetic op whose RHS is a RIP-relative aligned `.rodata` constant.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_arith_const(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    bytes: &[u8; 64],
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (lhs, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    let n = width.bytes() as usize;
    let lbl = asm.add_const_pool(width.bytes(), bytes[..n].to_vec());
    let rm = VecRm::Mem(Mem::rip_label(lbl));
    let use_vex = f.supports_avx() && (width == VecWidth::V256 || !lane.is_int() || f.supports_avx2());
    if !use_vex && width == VecWidth::V128 {
        emit_vec_mov(asm, width, dst, lhs, f)?;
        match (op, lane) {
            (VecArithOp::Add, LaneType::I8) => asm.paddb(dst, rm)?,
            (VecArithOp::Add, LaneType::I16) => asm.paddw(dst, rm)?,
            (VecArithOp::Add, LaneType::I32) => asm.paddd(dst, rm)?,
            (VecArithOp::Add, LaneType::I64) => asm.paddq(dst, rm)?,
            (VecArithOp::Add, LaneType::F32) => asm.addps(dst, rm)?,
            (VecArithOp::Add, LaneType::F64) => asm.addpd(dst, rm)?,
            (VecArithOp::Sub, LaneType::I8) => asm.psubb(dst, rm)?,
            (VecArithOp::Sub, LaneType::I16) => asm.psubw(dst, rm)?,
            (VecArithOp::Sub, LaneType::I32) => asm.psubd(dst, rm)?,
            (VecArithOp::Sub, LaneType::I64) => asm.psubq(dst, rm)?,
            (VecArithOp::Sub, LaneType::F32) => asm.subps(dst, rm)?,
            (VecArithOp::Sub, LaneType::F64) => asm.subpd(dst, rm)?,
            (VecArithOp::Mul, LaneType::I16) => asm.pmullw(dst, rm)?,
            (VecArithOp::Mul, LaneType::I32) if f.sse41 => asm.pmulld(dst, rm)?,
            (VecArithOp::Mul, LaneType::F32) => asm.mulps(dst, rm)?,
            (VecArithOp::Mul, LaneType::F64) => asm.mulpd(dst, rm)?,
            (VecArithOp::Div, LaneType::F32) => asm.divps(dst, rm)?,
            (VecArithOp::Div, LaneType::F64) => asm.divpd(dst, rm)?,
            (VecArithOp::And, _) => asm.pand(dst, rm)?,
            (VecArithOp::Or, _) => asm.por(dst, rm)?,
            (VecArithOp::Xor, _) => asm.pxor(dst, rm)?,
            _ => return Err(CodegenError::unsupported("SSE2 VecArithConst op/lane")),
        }
        return Ok(());
    }
    match (op, lane) {
        (VecArithOp::Add, LaneType::I8) => asm.vpaddb(width, dst, lhs, rm)?,
        (VecArithOp::Add, LaneType::I16) => asm.vpaddw(width, dst, lhs, rm)?,
        (VecArithOp::Add, LaneType::I32) => asm.vpaddd(width, dst, lhs, rm)?,
        (VecArithOp::Add, LaneType::I64) => asm.vpaddq(width, dst, lhs, rm)?,
        (VecArithOp::Add, LaneType::F32) => asm.vaddps(width, dst, lhs, rm)?,
        (VecArithOp::Add, LaneType::F64) => asm.vaddpd(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::I8) => asm.vpsubb(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::I16) => asm.vpsubw(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::I32) => asm.vpsubd(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::I64) => asm.vpsubq(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::F32) => asm.vsubps(width, dst, lhs, rm)?,
        (VecArithOp::Sub, LaneType::F64) => asm.vsubpd(width, dst, lhs, rm)?,
        (VecArithOp::Mul, LaneType::I16) => asm.vpmullw(width, dst, lhs, rm)?,
        (VecArithOp::Mul, LaneType::I32) => asm.vpmulld(width, dst, lhs, rm)?,
        (VecArithOp::Mul, LaneType::F32) => asm.vmulps(width, dst, lhs, rm)?,
        (VecArithOp::Mul, LaneType::F64) => asm.vmulpd(width, dst, lhs, rm)?,
        (VecArithOp::Div, LaneType::F32) => asm.vdivps(width, dst, lhs, rm)?,
        (VecArithOp::Div, LaneType::F64) => asm.vdivpd(width, dst, lhs, rm)?,
        (VecArithOp::And, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vandps(width, dst, lhs, rm)?;
            } else {
                asm.vpand(width, dst, lhs, rm)?;
            }
        }
        (VecArithOp::Or, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vorps(width, dst, lhs, rm)?;
            } else {
                asm.vpor(width, dst, lhs, rm)?;
            }
        }
        (VecArithOp::Xor, _) => {
            if width == VecWidth::V256 && !f.supports_avx2() {
                asm.vxorps(width, dst, lhs, rm)?;
            } else {
                asm.vpxor(width, dst, lhs, rm)?;
            }
        }
        _ => return Err(CodegenError::unsupported("AVX VecArithConst op/lane")),
    }
    Ok(())
}

/// Emits `ExtractLo128` (no-op when `dst == src`, else 128-bit domain move) or `ExtractHi128`
/// (`vextractf128` / `vextracti128 xmm_dst, ymm_src, 1`).
pub(super) fn emit_extract_half128(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    hi: bool,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let (src, _) = vec_op(alloc, inst_id, 0)?;
    let (dst, _) = vec_op(alloc, inst_id, 1)?;
    if hi {
        if lane.is_float() || !f.supports_avx2() {
            asm.vextractf128(VecRm::Reg(dst), src, 1)?;
        } else {
            asm.vextracti128(VecRm::Reg(dst), src, 1)?;
        }
    } else if dst != src {
        if lane.is_float() {
            asm.vmovaps_rm(VecWidth::V128, dst, VecRm::Reg(src))?;
        } else {
            asm.vmovdqa_rm(VecWidth::V128, dst, VecRm::Reg(src))?;
        }
    }
    Ok(())
}
