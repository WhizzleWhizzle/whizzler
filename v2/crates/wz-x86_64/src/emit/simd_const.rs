//! Machine-code emitters for RIP-relative constant-RHS vector arithmetic (`MKind::VecArithConst`),
//! `ExtractLo128`/`ExtractHi128`, and domain-aware `ConcatHalves`.

use wz_ir::LaneType;
use wz_regalloc::{AllocOutput, Inst};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Mem, VecReg, VecRm, VecWidth};
use crate::frame::FrameLayout;
use crate::vcode::{VAddr, VecArithOp};

use super::shuffle::emit_vec_mov;
use super::{addr_op_count, resolve_vaddr, vec_op};

/// Emits a VEX binary vector arithmetic op with a register or memory RHS operand.
#[allow(clippy::too_many_arguments)]
fn emit_vex_vec_arith_rm(
    asm: &mut Assembler,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    lhs: VecReg,
    rm: VecRm,
    f: X86_64Features,
) -> Result<(), CodegenError> {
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
        _ => return Err(CodegenError::unsupported("AVX VecArith mem op/lane")),
    }
    Ok(())
}

/// Emits a VEX binary vector op whose RHS is an unaligned memory operand (`[mem]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_arith_mem(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    op: VecArithOp,
    width: VecWidth,
    lane: LaneType,
    addr: VAddr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, alloc, inst_id, frame)?;
    let n = addr_op_count(addr);
    let (lhs, _) = vec_op(alloc, inst_id, n)?;
    let (dst, _) = vec_op(alloc, inst_id, n + 1)?;
    emit_vex_vec_arith_rm(asm, op, width, lane, dst, lhs, VecRm::Mem(mem), f)
}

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
    emit_vex_vec_arith_rm(asm, op, width, lane, dst, lhs, rm, f)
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

/// Emits constant-count packed `I8` logical shift (`Shl` / `LShr`) via word shift + byte mask
/// (`(v)psllw`/`(v)psrlw` + `(v)pand`), avoiding slow variable byte barrel-shifter fallbacks.
pub(super) fn emit_vec_shift_imm_i8(
    asm: &mut Assembler,
    op: VecArithOp,
    width: VecWidth,
    dst: VecReg,
    src: VecReg,
    imm: u8,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let k = imm & 7;
    if k == 0 {
        if dst != src {
            emit_vec_mov(asm, width, dst, src, f)?;
        }
        return Ok(());
    }
    let mask_byte = match op {
        VecArithOp::Shl => 0xFFu8.wrapping_shl(u32::from(k)),
        VecArithOp::LShr => 0xFFu8 >> k,
        _ => return Err(CodegenError::unsupported("VecShiftImm I8 op")),
    };
    let lbl = asm.add_const_pool(width.bytes(), vec![mask_byte; width.bytes() as usize]);
    let mask_mem = VecRm::Mem(Mem::rip_label(lbl));
    let use_vex = f.supports_avx() && (width == VecWidth::V128 || f.supports_avx2());
    if use_vex {
        match op {
            VecArithOp::Shl => asm.vpsllw_imm(width, dst, src, k)?,
            VecArithOp::LShr => asm.vpsrlw_imm(width, dst, src, k)?,
            _ => unreachable!(),
        }
        asm.vpand(width, dst, dst, mask_mem)?;
    } else {
        if dst != src {
            emit_vec_mov(asm, width, dst, src, f)?;
        }
        match op {
            VecArithOp::Shl => asm.psllw_imm(dst, k)?,
            VecArithOp::LShr => asm.psrlw_imm(dst, k)?,
            _ => unreachable!(),
        }
        asm.pand(dst, mask_mem)?;
    }
    Ok(())
}

/// Emits unsigned vector integer comparisons (`Ult`/`Ule`/`Ugt`/`Uge`).
///
/// For `Ule`/`Uge` on `I8` (baseline SSE2+) and `I16`/`I32` (SSE4.1+/AVX2), lowers
/// directly to 2-instruction `(v)pmaxu`/`(v)pminu` + `(v)pcmpeq` with zero memory loads
/// and zero `VEC_SCRATCH` clobber (`max_u(a, b) == b` iff `a <= b`; `min_u(a, b) == b` iff
/// `a >= b`). Falls back to sign-bit bias (`^ 0x80..`) + signed compare for other lanes/preds.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_cmp_unsigned(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    ip: wz_ir::ICmpPred,
    dst: VecReg,
    lhs: VecReg,
    rhs: VecReg,
    use_vex: bool,
    f: X86_64Features,
    emit_gt: &impl Fn(&mut Assembler, VecReg, VecReg, VecReg) -> Result<(), CodegenError>,
    emit_invert: &impl Fn(&mut Assembler, VecReg) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    use wz_ir::ICmpPred;
    const VEC_SCRATCH: VecReg = VecReg(15);

    let has_minmax = lane == LaneType::I8
        || ((f.sse41 || use_vex) && matches!(lane, LaneType::I16 | LaneType::I32));
    if has_minmax && matches!(ip, ICmpPred::Ule | ICmpPred::Uge) {
        if lhs == rhs {
            if use_vex {
                asm.vpcmpeqd(width, dst, dst, VecRm::Reg(dst))?;
            } else {
                asm.pcmpeqd(dst, VecRm::Reg(dst))?;
            }
            return Ok(());
        }
        // `lhs <= rhs` <=> `max_u(lhs, rhs) == rhs` <=> `min_u(lhs, rhs) == lhs`.
        // `lhs >= rhs` <=> `min_u(lhs, rhs) == rhs` <=> `max_u(lhs, rhs) == lhs`.
        // Pick the comparison operand (`cmp_ref`) disjoint from `dst` so neither SSE2 nor VEX
        // ever needs a temporary register or `VEC_SCRATCH`!
        let cmp_rhs = dst != rhs;
        let use_max = (ip == ICmpPred::Ule) == cmp_rhs;
        let (other, cmp_ref) = if cmp_rhs { (lhs, rhs) } else { (rhs, lhs) };
        if use_vex {
            match (lane, use_max) {
                (LaneType::I8, true) => asm.vpmaxub(width, dst, other, VecRm::Reg(cmp_ref))?,
                (LaneType::I8, false) => asm.vpminub(width, dst, other, VecRm::Reg(cmp_ref))?,
                (LaneType::I16, true) => asm.vpmaxuw(width, dst, other, VecRm::Reg(cmp_ref))?,
                (LaneType::I16, false) => asm.vpminuw(width, dst, other, VecRm::Reg(cmp_ref))?,
                (LaneType::I32, true) => asm.vpmaxud(width, dst, other, VecRm::Reg(cmp_ref))?,
                (LaneType::I32, false) => asm.vpminud(width, dst, other, VecRm::Reg(cmp_ref))?,
                _ => unreachable!(),
            }
            match lane {
                LaneType::I8 => asm.vpcmpeqb(width, dst, dst, VecRm::Reg(cmp_ref))?,
                LaneType::I16 => asm.vpcmpeqw(width, dst, dst, VecRm::Reg(cmp_ref))?,
                LaneType::I32 => asm.vpcmpeqd(width, dst, dst, VecRm::Reg(cmp_ref))?,
                _ => unreachable!(),
            }
        } else {
            if dst != other {
                emit_vec_mov(asm, width, dst, other, f)?;
            }
            match (lane, use_max) {
                (LaneType::I8, true) => asm.pmaxub(dst, VecRm::Reg(cmp_ref))?,
                (LaneType::I8, false) => asm.pminub(dst, VecRm::Reg(cmp_ref))?,
                (LaneType::I16, true) => asm.pmaxuw(dst, VecRm::Reg(cmp_ref))?,
                (LaneType::I16, false) => asm.pminuw(dst, VecRm::Reg(cmp_ref))?,
                (LaneType::I32, true) => asm.pmaxud(dst, VecRm::Reg(cmp_ref))?,
                (LaneType::I32, false) => asm.pminud(dst, VecRm::Reg(cmp_ref))?,
                _ => unreachable!(),
            }
            match lane {
                LaneType::I8 => asm.pcmpeqb(dst, VecRm::Reg(cmp_ref))?,
                LaneType::I16 => asm.pcmpeqw(dst, VecRm::Reg(cmp_ref))?,
                LaneType::I32 => asm.pcmpeqd(dst, VecRm::Reg(cmp_ref))?,
                _ => unreachable!(),
            }
        }
        return Ok(());
    }

    // Bias both operands by sign-bit (`0x80..`) and reuse signed compare.
    let mut sign = vec![0u8; width.bytes() as usize];
    let step = lane.bytes() as usize;
    for i in (step - 1..sign.len()).step_by(step) {
        sign[i] = 0x80;
    }
    let lbl = asm.add_const_pool(width.bytes(), sign);
    let sign_mem = VecRm::Mem(Mem::rip_label(lbl));
    let swap_for_lt = matches!(ip, ICmpPred::Ult | ICmpPred::Uge);
    let (first_src, second_src) = if swap_for_lt { (rhs, lhs) } else { (lhs, rhs) };
    if use_vex {
        asm.vpxor(width, VEC_SCRATCH, second_src, sign_mem)?;
        asm.vpxor(width, dst, first_src, sign_mem)?;
    } else {
        emit_vec_mov(asm, width, VEC_SCRATCH, second_src, f)?;
        asm.pxor(VEC_SCRATCH, sign_mem)?;
        emit_vec_mov(asm, width, dst, first_src, f)?;
        asm.pxor(dst, sign_mem)?;
    }
    emit_gt(asm, dst, dst, VEC_SCRATCH)?;
    if matches!(ip, ICmpPred::Ule | ICmpPred::Uge) {
        emit_invert(asm, dst)?;
    }
    Ok(())
}

/// Emits `(v)ptest a, b` setting `ZF = 1` iff `(a & b) == 0` across all bits of `width`.
pub(super) fn emit_vec_test_zero(
    asm: &mut Assembler,
    width: VecWidth,
    a: VecReg,
    b: VecReg,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    if f.supports_avx() {
        asm.vptest(width, a, VecRm::Reg(b))?;
    } else if width == VecWidth::V128 && f.sse41 {
        asm.ptest(a, VecRm::Reg(b))?;
    } else {
        return Err(CodegenError::unsupported("VecTestZero requires SSE4.1 or AVX"));
    }
    Ok(())
}
