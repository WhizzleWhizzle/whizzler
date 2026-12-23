//! Lowering of planned constant vector shuffles (`07-wz-x86_64.md` §2.3, Tiers 0–7).

use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::EvexConfig;
use crate::enc::regs::{GprRm, GprSize, Mem, VecReg, VecRm, VecWidth};
use crate::regs::SCRATCH_GPR_EMIT;
use crate::simd::{FallbackStrategy, ShuffleOp, ShufflePlan, UnpckKind};

/// Reserved SIMD scratch register (`xmm15`/`ymm15`/`zmm15` from `regs.rs`).
const VEC_SCRATCH: VecReg = VecReg(15);

#[inline]
fn pick_src(idx: u8, v0: VecReg, v1: VecReg) -> VecReg {
    if idx == 0 { v0 } else { v1 }
}

/// Emits a register-to-register move at `width` using SSE2, AVX, or EVEX.
pub(super) fn emit_vec_mov(
    asm: &mut Assembler,
    width: VecWidth,
    dst: VecReg,
    src: VecReg,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    if dst == src {
        return Ok(());
    }
    match width {
        VecWidth::V128 => {
            if dst.enc() >= 16 || src.enc() >= 16 {
                asm.evex_vmovdqa64_rm(EvexConfig::new(VecWidth::V128), dst, VecRm::Reg(src))?;
            } else if features.supports_avx() {
                asm.vmovdqa_rm(VecWidth::V128, dst, VecRm::Reg(src))?;
            } else {
                asm.movdqa_rm(dst, VecRm::Reg(src))?;
            }
        }
        VecWidth::V256 => {
            if dst.enc() >= 16 || src.enc() >= 16 {
                asm.evex_vmovdqa64_rm(EvexConfig::new(VecWidth::V256), dst, VecRm::Reg(src))?;
            } else {
                asm.vmovdqa_rm(VecWidth::V256, dst, VecRm::Reg(src))?;
            }
        }
        VecWidth::V512 => {
            asm.evex_vmovdqa64_rm(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(src))?;
        }
    }
    Ok(())
}

/// Emits an all-zero vector at `width`.
pub(super) fn emit_vec_zero(
    asm: &mut Assembler,
    width: VecWidth,
    dst: VecReg,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            if dst.enc() >= 16 {
                asm.evex_vpxord(EvexConfig::new(VecWidth::V128), dst, dst, VecRm::Reg(dst))?;
            } else if features.supports_avx() {
                asm.vpxor(VecWidth::V128, dst, dst, VecRm::Reg(dst))?;
            } else {
                asm.pxor(dst, VecRm::Reg(dst))?;
            }
        }
        VecWidth::V256 => {
            if dst.enc() >= 16 {
                asm.evex_vpxord(EvexConfig::new(VecWidth::V256), dst, dst, VecRm::Reg(dst))?;
            } else if features.supports_avx2() {
                asm.vpxor(VecWidth::V256, dst, dst, VecRm::Reg(dst))?;
            } else {
                asm.vxorps(VecWidth::V256, dst, dst, VecRm::Reg(dst))?;
            }
        }
        VecWidth::V512 => {
            if !dst.bit4() && features.supports_avx() {
                asm.vpxor(VecWidth::V128, dst, dst, VecRm::Reg(dst))?;
            } else {
                asm.evex_vpxord(EvexConfig::new(VecWidth::V512), dst, dst, VecRm::Reg(dst))?;
            }
        }
    }
    Ok(())
}

/// Emits an aligned constant-pool load at `width`.
pub(super) fn emit_vec_load_pool(
    asm: &mut Assembler,
    width: VecWidth,
    dst: VecReg,
    bytes: Vec<u8>,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    let align = width.bytes();
    let lbl = asm.add_const_pool(align, bytes);
    let mem = Mem::rip_label(lbl);
    match width {
        VecWidth::V128 => {
            if dst.enc() >= 16 {
                asm.evex_vmovdqu32_rm(EvexConfig::new(VecWidth::V128), dst, VecRm::Mem(mem))?;
            } else if features.supports_avx() {
                asm.vmovdqu_rm(VecWidth::V128, dst, VecRm::Mem(mem))?;
            } else {
                asm.movdqu_rm(dst, VecRm::Mem(mem))?;
            }
        }
        VecWidth::V256 => {
            if dst.enc() >= 16 {
                asm.evex_vmovdqu32_rm(EvexConfig::new(VecWidth::V256), dst, VecRm::Mem(mem))?;
            } else {
                asm.vmovdqu_rm(VecWidth::V256, dst, VecRm::Mem(mem))?;
            }
        }
        VecWidth::V512 => {
            asm.evex_vmovdqu32_rm(EvexConfig::new(VecWidth::V512), dst, VecRm::Mem(mem))?;
        }
    }
    Ok(())
}

/// Emits the complete planned constant shuffle (`07-wz-x86_64.md` §2.3).
pub(super) fn emit_shuffle_plan(
    asm: &mut Assembler,
    dst: VecReg,
    v0: VecReg,
    v1: VecReg,
    width: VecWidth,
    plan: &ShufflePlan,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    if plan.ops.is_empty() {
        return emit_vec_zero(asm, width, dst, features);
    }
    // Single-op plans cover Tiers 0..6 and most Tier 7 decompositions.
    // Multi-op plans (e.g., `Pshufd` followed by `Pshuflw`) feed `dst` into subsequent ops
    // when referencing src index 0 after the first step.
    let mut cur_v0 = v0;
    let mut cur_v1 = v1;
    for (step_idx, op) in plan.ops.iter().enumerate() {
        emit_one_shuffle_op(asm, dst, cur_v0, cur_v1, width, op, features)?;
        if step_idx + 1 < plan.ops.len() {
            cur_v0 = dst;
            cur_v1 = dst;
        }
    }
    Ok(())
}

fn emit_one_shuffle_op(
    asm: &mut Assembler,
    dst: VecReg,
    v0: VecReg,
    v1: VecReg,
    width: VecWidth,
    op: &ShuffleOp,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    match op {
        ShuffleOp::Zero => emit_vec_zero(asm, width, dst, features),
        ShuffleOp::CopySrc(s) => emit_vec_mov(asm, width, dst, pick_src(*s, v0, v1), features),
        ShuffleOp::Pshufd(s, imm) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.pshufd(dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vpshufd(width, dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 pshufd"));
                }
            }
            Ok(())
        }
        ShuffleOp::Pshuflw(s, imm) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.pshuflw(dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vpshuflw(width, dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 pshuflw"));
                }
            }
            Ok(())
        }
        ShuffleOp::Pshufhw(s, imm) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.pshufhw(dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vpshufhw(width, dst, VecRm::Reg(src), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 pshufhw"));
                }
            }
            Ok(())
        }
        ShuffleOp::Movddup(s) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.movddup(dst, VecRm::Reg(src))?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vmovddup(width, dst, VecRm::Reg(src))?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 movddup"));
                }
            }
            Ok(())
        }
        ShuffleOp::Movsldup(s) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.movsldup(dst, VecRm::Reg(src))?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vmovsldup(width, dst, VecRm::Reg(src))?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 movsldup"));
                }
            }
            Ok(())
        }
        ShuffleOp::Movshdup(s) => {
            let src = pick_src(*s, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    asm.movshdup(dst, VecRm::Reg(src))?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vmovshdup(width, dst, VecRm::Reg(src))?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 movshdup"));
                }
            }
            Ok(())
        }
        ShuffleOp::Shufps(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        asm.shufps(dst, VecRm::Reg(VEC_SCRATCH), *imm)?;
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        asm.shufps(dst, VecRm::Reg(rb), *imm)?;
                    }
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vshufps(width, dst, ra, VecRm::Reg(rb), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 shufps"));
                }
            }
            Ok(())
        }
        ShuffleOp::Shufpd(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        asm.shufpd(dst, VecRm::Reg(VEC_SCRATCH), *imm)?;
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        asm.shufpd(dst, VecRm::Reg(rb), *imm)?;
                    }
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vshufpd(width, dst, ra, VecRm::Reg(rb), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 shufpd"));
                }
            }
            Ok(())
        }
        ShuffleOp::Punpck(kind, a, b) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    let rhs = if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        VEC_SCRATCH
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        rb
                    };
                    match kind {
                        UnpckKind::LowBw => asm.punpcklbw(dst, VecRm::Reg(rhs))?,
                        UnpckKind::HighBw => asm.punpckhbw(dst, VecRm::Reg(rhs))?,
                        UnpckKind::LowWd => asm.punpcklwd(dst, VecRm::Reg(rhs))?,
                        UnpckKind::HighWd => asm.punpckhwd(dst, VecRm::Reg(rhs))?,
                        UnpckKind::LowDq => asm.punpckldq(dst, VecRm::Reg(rhs))?,
                        UnpckKind::HighDq => asm.punpckhdq(dst, VecRm::Reg(rhs))?,
                        UnpckKind::LowQdq => asm.punpcklqdq(dst, VecRm::Reg(rhs))?,
                        UnpckKind::HighQdq => asm.punpckhqdq(dst, VecRm::Reg(rhs))?,
                    }
                }
                VecWidth::V128 | VecWidth::V256 => match kind {
                    UnpckKind::LowBw => asm.vpunpcklbw(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::HighBw => asm.vpunpckhbw(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::LowWd => asm.vpunpcklwd(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::HighWd => asm.vpunpckhwd(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::LowDq => asm.vpunpckldq(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::HighDq => asm.vpunpckhdq(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::LowQdq => asm.vpunpcklqdq(width, dst, ra, VecRm::Reg(rb))?,
                    UnpckKind::HighQdq => asm.vpunpckhqdq(width, dst, ra, VecRm::Reg(rb))?,
                },
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 punpck"));
                }
            }
            Ok(())
        }
        ShuffleOp::Movlhps(a, b) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    let rhs = if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        VEC_SCRATCH
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        rb
                    };
                    asm.movlhps(dst, rhs)?;
                }
                VecWidth::V128 => {
                    asm.vmovlhps(dst, ra, rb)?;
                }
                VecWidth::V256 => {
                    // `vshufpd ymm, a, b, 0x00` selects `(a.q0, b.q0)` in each 128-bit lane.
                    asm.vshufpd(VecWidth::V256, dst, ra, VecRm::Reg(rb), 0x00)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 movlhps"));
                }
            }
            Ok(())
        }
        ShuffleOp::Movhlps(a, b) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    let rhs = if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        VEC_SCRATCH
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        rb
                    };
                    asm.movhlps(dst, rhs)?;
                }
                VecWidth::V128 => {
                    asm.vmovhlps(dst, ra, rb)?;
                }
                VecWidth::V256 => {
                    // `vshufpd ymm, b, a, 0x0F` selects `(b.q1, a.q1)` in each 128-bit lane.
                    asm.vshufpd(VecWidth::V256, dst, rb, VecRm::Reg(ra), 0x0F)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 movhlps"));
                }
            }
            Ok(())
        }
        ShuffleOp::Pblendw(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    let rhs = if dst == rb && dst != ra {
                        emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        VEC_SCRATCH
                    } else {
                        emit_vec_mov(asm, width, dst, ra, features)?;
                        rb
                    };
                    asm.pblendw(dst, VecRm::Reg(rhs), *imm)?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vpblendw(width, dst, ra, VecRm::Reg(rb), *imm)?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 pblendw"));
                }
            }
            Ok(())
        }
        ShuffleOp::Vpblendd(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            asm.vpblendd(width, dst, ra, VecRm::Reg(rb), *imm)?;
            Ok(())
        }
        ShuffleOp::Palignr(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            if features.supports_avx2() || (width == VecWidth::V128 && features.supports_avx()) {
                asm.vpalignr(width, dst, ra, VecRm::Reg(rb), *imm)?;
            } else if width == VecWidth::V128 {
                let rhs = if dst == rb && dst != ra {
                    emit_vec_mov(asm, width, VEC_SCRATCH, rb, features)?;
                    emit_vec_mov(asm, width, dst, ra, features)?;
                    VEC_SCRATCH
                } else {
                    emit_vec_mov(asm, width, dst, ra, features)?;
                    rb
                };
                asm.palignr(dst, VecRm::Reg(rhs), *imm)?;
            } else {
                return Err(CodegenError::unsupported("wide palignr without AVX2"));
            }
            Ok(())
        }
        ShuffleOp::ByteSlide { hi, lo, shift } => {
            let rhi = pick_src(*hi, v0, v1);
            let rlo = pick_src(*lo, v0, v1);
            let s = *shift;
            if width != VecWidth::V128 || s == 0 || s >= 16 {
                return Err(CodegenError::unsupported("invalid ByteSlide width/shift"));
            }
            if features.supports_avx() {
                asm.vpsrldq_imm(VecWidth::V128, VEC_SCRATCH, rlo, s)?;
                asm.vpslldq_imm(VecWidth::V128, dst, rhi, 16 - s)?;
                asm.vpor(VecWidth::V128, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else if dst == rhi {
                // Save original `rlo` first (also handles `rlo == rhi == dst`).
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, rlo, features)?;
                asm.psrldq_imm(VEC_SCRATCH, s)?;
                asm.pslldq_imm(dst, 16 - s)?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, rhi, features)?;
                asm.pslldq_imm(VEC_SCRATCH, 16 - s)?;
                emit_vec_mov(asm, VecWidth::V128, dst, rlo, features)?;
                asm.psrldq_imm(dst, s)?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
            }
            Ok(())
        }
        ShuffleOp::Broadcast {
            src,
            lane,
            elem_bytes,
        } => {
            let sreg = pick_src(*src, v0, v1);
            if *lane != 0 {
                // Move lane to position 0 / broadcast directly using SSE2/SSSE3/AVX.
                let byte_off = (*lane as u32) * u32::from(*elem_bytes);
                if width == VecWidth::V128 && byte_off < 16 {
                    if *elem_bytes == 4 && *lane < 4 {
                        let imm = *lane | (*lane << 2) | (*lane << 4) | (*lane << 6);
                        if features.supports_avx() {
                            asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(sreg), imm)?;
                        } else {
                            asm.pshufd(dst, VecRm::Reg(sreg), imm)?;
                        }
                        return Ok(());
                    }
                    if *elem_bytes == 8 && *lane == 1 {
                        if features.supports_avx() {
                            asm.vpshufd(VecWidth::V128, dst, VecRm::Reg(sreg), 0xEE)?;
                        } else {
                            asm.pshufd(dst, VecRm::Reg(sreg), 0xEE)?;
                        }
                        return Ok(());
                    }
                    if features.ssse3 {
                        let mut ctrl = vec![0u8; 16];
                        for (i, slot) in ctrl.iter_mut().enumerate() {
                            *slot = (byte_off as u8) + ((i as u8) % *elem_bytes);
                        }
                        let lbl = asm.add_const_pool(16, ctrl);
                        if features.supports_avx() {
                            asm.vpshufb(VecWidth::V128, dst, sreg, VecRm::Mem(Mem::rip_label(lbl)))?;
                        } else {
                            emit_vec_mov(asm, VecWidth::V128, dst, sreg, features)?;
                            asm.pshufb(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
                        }
                        return Ok(());
                    }
                    // Baseline SSE2 non-zero-lane `i16`/`i8` broadcast (zero constant pool, zero shifts!).
                    if *elem_bytes == 2 && *lane < 8 {
                        if *lane < 4 {
                            let imm = *lane * 0x55;
                            asm.pshuflw(dst, VecRm::Reg(sreg), imm)?;
                            asm.pshufd(dst, VecRm::Reg(dst), 0x00)?;
                        } else {
                            let imm = (*lane - 4) * 0x55;
                            asm.pshufhw(dst, VecRm::Reg(sreg), imm)?;
                            asm.pshufd(dst, VecRm::Reg(dst), 0xAA)?;
                        }
                        return Ok(());
                    }
                    if *elem_bytes == 1 && *lane < 16 {
                        emit_vec_mov(asm, VecWidth::V128, dst, sreg, features)?;
                        let rel = if *lane < 8 {
                            asm.punpcklbw(dst, VecRm::Reg(dst))?;
                            *lane
                        } else {
                            asm.punpckhbw(dst, VecRm::Reg(dst))?;
                            *lane - 8
                        };
                        if rel < 4 {
                            asm.pshuflw(dst, VecRm::Reg(dst), rel * 0x55)?;
                            asm.pshufd(dst, VecRm::Reg(dst), 0x00)?;
                        } else {
                            asm.pshufhw(dst, VecRm::Reg(dst), (rel - 4) * 0x55)?;
                            asm.pshufd(dst, VecRm::Reg(dst), 0xFF)?;
                        }
                        return Ok(());
                    }
                }
                return Err(CodegenError::unsupported(
                    "non-zero lane broadcast without SSSE3",
                ));
            }
            match (*elem_bytes, width) {
                (1, VecWidth::V128 | VecWidth::V256) if features.supports_avx2() => {
                    asm.vpbroadcastb(width, dst, VecRm::Reg(sreg))?;
                }
                (2, VecWidth::V128 | VecWidth::V256) if features.supports_avx2() => {
                    asm.vpbroadcastw(width, dst, VecRm::Reg(sreg))?;
                }
                (4, VecWidth::V128 | VecWidth::V256) if features.supports_avx2() => {
                    asm.vpbroadcastd(width, dst, VecRm::Reg(sreg))?;
                }
                (8, VecWidth::V128 | VecWidth::V256) if features.supports_avx2() => {
                    asm.vpbroadcastq(width, dst, VecRm::Reg(sreg))?;
                }
                (4, VecWidth::V512) if features.supports_avx512() => {
                    asm.evex_vpbroadcastd(EvexConfig::new(VecWidth::V512), dst, VecRm::Reg(sreg))?;
                }
                (4, VecWidth::V128) => {
                    asm.pshufd(dst, VecRm::Reg(sreg), 0)?;
                }
                (8, VecWidth::V128) => {
                    asm.pshufd(dst, VecRm::Reg(sreg), 0x44)?;
                }
                (2, VecWidth::V128) => {
                    asm.pshuflw(dst, VecRm::Reg(sreg), 0)?;
                    asm.pshufd(dst, VecRm::Reg(dst), 0)?;
                }
                (1, VecWidth::V128) => {
                    emit_vec_mov(asm, VecWidth::V128, dst, sreg, features)?;
                    asm.punpcklbw(dst, VecRm::Reg(dst))?;
                    asm.pshuflw(dst, VecRm::Reg(dst), 0)?;
                    asm.pshufd(dst, VecRm::Reg(dst), 0)?;
                }
                _ => {
                    return Err(CodegenError::unsupported("broadcast width/elem combination"));
                }
            }
            Ok(())
        }
        ShuffleOp::Pshufb { src, ctrl } => {
            let sreg = pick_src(*src, v0, v1);
            let lbl = asm.add_const_pool(width.bytes(), ctrl.clone());
            match width {
                VecWidth::V128 if !features.supports_avx() => {
                    emit_vec_mov(asm, VecWidth::V128, dst, sreg, features)?;
                    asm.pshufb(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
                }
                VecWidth::V128 | VecWidth::V256 => {
                    asm.vpshufb(width, dst, sreg, VecRm::Mem(Mem::rip_label(lbl)))?;
                }
                VecWidth::V512 => {
                    return Err(CodegenError::unsupported("V512 pshufb"));
                }
            }
            Ok(())
        }
        ShuffleOp::Vpermq(s, imm) => {
            let sreg = pick_src(*s, v0, v1);
            match width {
                VecWidth::V256 => asm.vpermq(dst, VecRm::Reg(sreg), *imm)?,
                VecWidth::V512 => {
                    asm.evex_vpermq_imm(
                        EvexConfig::new(VecWidth::V512),
                        dst,
                        VecRm::Reg(sreg),
                        *imm,
                    )?;
                }
                VecWidth::V128 => return Err(CodegenError::unsupported("V128 vpermq")),
            }
            Ok(())
        }
        ShuffleOp::Vpermd { src, idx_dwords } => {
            let sreg = pick_src(*src, v0, v1);
            let mut raw = Vec::with_capacity(idx_dwords.len() * 4);
            for &d in idx_dwords {
                raw.extend_from_slice(&d.to_le_bytes());
            }
            emit_vec_load_pool(asm, width, VEC_SCRATCH, raw, features)?;
            match width {
                VecWidth::V256 => asm.vpermd(dst, VEC_SCRATCH, VecRm::Reg(sreg))?,
                VecWidth::V512 => {
                    asm.evex_vpermd(
                        EvexConfig::new(VecWidth::V512),
                        dst,
                        VEC_SCRATCH,
                        VecRm::Reg(sreg),
                    )?;
                }
                VecWidth::V128 => return Err(CodegenError::unsupported("V128 vpermd")),
            }
            Ok(())
        }
        ShuffleOp::Vperm2i128(a, b, imm) => {
            let ra = pick_src(*a, v0, v1);
            let rb = pick_src(*b, v0, v1);
            asm.vperm2i128(dst, ra, VecRm::Reg(rb), *imm)?;
            Ok(())
        }
        ShuffleOp::Vpermw { src, idx_words } => {
            let sreg = pick_src(*src, v0, v1);
            let mut raw = Vec::with_capacity(idx_words.len() * 2);
            for &w in idx_words {
                raw.extend_from_slice(&w.to_le_bytes());
            }
            emit_vec_load_pool(asm, width, VEC_SCRATCH, raw, features)?;
            asm.evex_vpermw(EvexConfig::new(width), dst, VEC_SCRATCH, VecRm::Reg(sreg))?;
            Ok(())
        }
        ShuffleOp::Vpermb { src, idx_bytes } => {
            let sreg = pick_src(*src, v0, v1);
            emit_vec_load_pool(asm, width, VEC_SCRATCH, idx_bytes.clone(), features)?;
            asm.evex_vpermb(EvexConfig::new(width), dst, VEC_SCRATCH, VecRm::Reg(sreg))?;
            Ok(())
        }
        ShuffleOp::Vpermi2 { elem_bytes, idx } => {
            let mut raw = Vec::with_capacity(width.bytes() as usize);
            match *elem_bytes {
                1 => {
                    for &v in idx {
                        raw.push(v as u8);
                    }
                }
                2 => {
                    for &v in idx {
                        raw.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                }
                4 => {
                    for &v in idx {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                8 => {
                    for &v in idx {
                        raw.extend_from_slice(&u64::from(v).to_le_bytes());
                    }
                }
                _ => return Err(CodegenError::unsupported("vpermi2 element width")),
            }
            // `vpermi2* dst, src1, src2`: `dst` holds index table on entry and receives output!
            // Save `v0`/`v1` if aliased with `dst` before loading `idx` into `dst`.
            let (s0, s1) = if dst == v0 && dst == v1 {
                emit_vec_mov(asm, width, VEC_SCRATCH, v0, features)?;
                (VEC_SCRATCH, VEC_SCRATCH)
            } else if dst == v0 {
                emit_vec_mov(asm, width, VEC_SCRATCH, v0, features)?;
                (VEC_SCRATCH, v1)
            } else if dst == v1 {
                emit_vec_mov(asm, width, VEC_SCRATCH, v1, features)?;
                (v0, VEC_SCRATCH)
            } else {
                (v0, v1)
            };
            emit_vec_load_pool(asm, width, dst, raw, features)?;
            let evex = EvexConfig::new(width);
            match *elem_bytes {
                1 => asm.evex_vpermi2b(evex, dst, s0, VecRm::Reg(s1))?,
                2 => asm.evex_vpermi2w(evex, dst, s0, VecRm::Reg(s1))?,
                4 => asm.evex_vpermi2d(evex, dst, s0, VecRm::Reg(s1))?,
                8 => asm.evex_vpermi2q(evex, dst, s0, VecRm::Reg(s1))?,
                _ => unreachable!(),
            }
            Ok(())
        }
        ShuffleOp::TwoSrcPshufbOr { ctrl0, ctrl1 } => {
            let lbl0 = asm.add_const_pool(width.bytes(), ctrl0.clone());
            let lbl1 = asm.add_const_pool(width.bytes(), ctrl1.clone());
            if features.supports_avx2() || (width == VecWidth::V128 && features.supports_avx()) {
                // `VEC_SCRATCH = vpshufb(v1, ctrl1); dst = vpshufb(v0, ctrl0); dst = vpor(dst, VEC_SCRATCH)`
                // Order avoids clobbering `v1` when `dst == v1`.
                asm.vpshufb(width, VEC_SCRATCH, v1, VecRm::Mem(Mem::rip_label(lbl1)))?;
                asm.vpshufb(width, dst, v0, VecRm::Mem(Mem::rip_label(lbl0)))?;
                asm.vpor(width, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
            } else if width == VecWidth::V128 {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, v1, features)?;
                asm.pshufb(VEC_SCRATCH, VecRm::Mem(Mem::rip_label(lbl1)))?;
                emit_vec_mov(asm, VecWidth::V128, dst, v0, features)?;
                asm.pshufb(dst, VecRm::Mem(Mem::rip_label(lbl0)))?;
                asm.por(dst, VecRm::Reg(VEC_SCRATCH))?;
            } else {
                return Err(CodegenError::unsupported("TwoSrcPshufbOr width"));
            }
            Ok(())
        }
        ShuffleOp::CrossLaneFallback { strategy, byte_map } => {
            emit_cross_lane_fallback(asm, dst, v0, v1, width, *strategy, byte_map, features)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cross_lane_fallback(
    asm: &mut Assembler,
    dst: VecReg,
    v0: VecReg,
    v1: VecReg,
    width: VecWidth,
    strategy: FallbackStrategy,
    byte_map: &[i16],
    features: X86_64Features,
) -> Result<(), CodegenError> {
    match (strategy, width) {
        (FallbackStrategy::Sse2ScalarPack, VecWidth::V128) => {
            // Pure SSE2 16-byte shuffle using stack-free register/GPR byte extraction & word packing.
            // Uses `VEC_SCRATCH` to assemble result safely when `dst` aliases `v0` or `v1`.
            let out_reg = if dst == v0 || dst == v1 {
                VEC_SCRATCH
            } else {
                dst
            };
            emit_vec_zero(asm, VecWidth::V128, out_reg, features)?;
            // Pack 8 words via `pextrw` + `pinsrw` (pure SSE2, zero SSE4.1 required!).
            // For each output word `w` (`bytes 2*w` and `2*w+1`):
            for w in 0..8usize {
                let lo_m = byte_map.get(2 * w).copied().unwrap_or(-1);
                let hi_m = byte_map.get(2 * w + 1).copied().unwrap_or(-1);
                if lo_m < 0 && hi_m < 0 {
                    continue;
                }
                // Extract low byte into SCRATCH_GPR_EMIT (`r10`), high byte into `r11` (no, only `r10` is emit scratch!).
                // Instead, build the 16-bit word on stack? No, keep RSP untouched: use `pinsrw` directly if both bytes come from same word,
                // OR shift/combine in `r10` via `pextrw` + `shl`/`shr`/`or` using `r10` upper half!
                // Trick using ONLY `SCRATCH_GPR_EMIT` (`r10`):
                //   1. Extract `hi_m` byte into `r10[7:0]`, shift left 24 (`r10[31:24]`).
                //   2. Save `r10`? Wait: `pextrw r10d, xmm, imm` overwrites `r10` completely!
                // Use SSE4.1 `pextrb`/`pinsrb` when available (clean 2 instructions per byte, only touches `r10`)!
                if features.sse41 {
                    for b in [0usize, 1usize] {
                        let m = if b == 0 { lo_m } else { hi_m };
                        if m < 0 {
                            continue;
                        }
                        let (src_v, lane_b) = if m < 16 {
                            (v0, m as u8)
                        } else {
                            (v1, (m - 16) as u8)
                        };
                        asm.pextrb(GprRm::Reg(SCRATCH_GPR_EMIT), src_v, lane_b)?;
                        asm.pinsrb(out_reg, GprRm::Reg(SCRATCH_GPR_EMIT), (2 * w + b) as u8)?;
                    }
                } else {
                    // Pure SSE2 fallback using red-zone-free stack push/pop of `r10`? No: push/pop touches RSP!
                    // Pure SSE2 via `pshufb` if SSSE3, else `pextrw` when aligned word matches, else push/pop `rax` only if needed:
                    if lo_m >= 0 && hi_m == lo_m + 1 && (lo_m % 2 == 0) {
                        let (src_v, src_w) = if lo_m < 16 {
                            (v0, (lo_m / 2) as u8)
                        } else {
                            (v1, ((lo_m - 16) / 2) as u8)
                        };
                        asm.pextrw(GprRm::Reg(SCRATCH_GPR_EMIT), src_v, src_w)?;
                        asm.pinsrw(out_reg, GprRm::Reg(SCRATCH_GPR_EMIT), w as u8)?;
                    } else {
                        // General arbitrary byte shuffle on baseline SSE2 (no SSSE3/SSE4.1):
                        // Extract each byte via `pextrw`, using `push rbx`/`pop rbx`? Never modify RSP mid-block if frame offsets use RSP!
                        // Instead, assemble word in `out_reg` directly:
                        // 1. Insert `hi_m` byte shifted into `r10[15:8]` -> `pinsrw out_reg, r10, w`
                        // 2. If `lo_m >= 0`, we'd need OR; we can assemble via 2-register `pextrw` + `pinsrw` on low/high bytes using `movd` into a temp, OR since `r10` is 64-bit, `pextrw` writes `r10d` — we can avoid clobbering `hi` by saving `r10` into `out_reg` word `w`, no wait:
                        // Extract `lo_m` -> `r10`, mask `& 0xFF`, `pinsrw out_reg, r10, w`.
                        // If `hi_m >= 0`: `pextrw` `hi_m` -> `r10`, mask/shift to `r10[15:8]`, then `pinsrw` into a 16-byte constant mask? No, we only have `VEC_SCRATCH` (`xmm15`)!
                        // If `out_reg != VEC_SCRATCH`, we can use `VEC_SCRATCH` to OR!
                        if lo_m >= 0 {
                            extract_sse2_byte_to_r10(asm, v0, v1, lo_m as u8, false)?;
                            asm.pinsrw(out_reg, GprRm::Reg(SCRATCH_GPR_EMIT), w as u8)?;
                        }
                        if hi_m >= 0 {
                            if out_reg == VEC_SCRATCH {
                                return Err(CodegenError::unsupported(
                                    "baseline SSE2 unaligned aliased byte shuffle (enable SSSE3/SSE4.1)",
                                ));
                            }
                            emit_vec_zero(asm, VecWidth::V128, VEC_SCRATCH, features)?;
                            extract_sse2_byte_to_r10(asm, v0, v1, hi_m as u8, true)?;
                            asm.pinsrw(VEC_SCRATCH, GprRm::Reg(SCRATCH_GPR_EMIT), w as u8)?;
                            asm.por(out_reg, VecRm::Reg(VEC_SCRATCH))?;
                        }
                    }
                }
            }
            emit_vec_mov(asm, VecWidth::V128, dst, out_reg, features)?;
            Ok(())
        }
        (FallbackStrategy::Avx2Perm2i128PshufbOr, VecWidth::V256) => {
            // Decompose 256-bit arbitrary 2-source shuffle into up to 4 in-lane `vpshufb`s + `vpor`s:
            //   1. `v0` same-lane (`ctrl_v0_same`)
            //   2. `v0` swapped-128-lane (`vperm2i128(v0, v0, 0x01)` + `ctrl_v0_cross`)
            //   3. `v1` same-lane (`ctrl_v1_same`)
            //   4. `v1` swapped-128-lane (`vperm2i128(v1, v1, 0x01)` + `ctrl_v1_cross`)
            let mut c0_same = vec![0x80u8; 32];
            let mut c0_cross = vec![0x80u8; 32];
            let mut c1_same = vec![0x80u8; 32];
            let mut c1_cross = vec![0x80u8; 32];
            let (mut any0_s, mut any0_c, mut any1_s, mut any1_c) = (false, false, false, false);
            for (dst_b, &m) in byte_map.iter().enumerate().take(32) {
                if m < 0 {
                    continue;
                }
                let dst_lane = dst_b / 16;
                let (is_v1, src_b) = if m < 32 {
                    (false, m as usize)
                } else {
                    (true, (m - 32) as usize)
                };
                let src_lane = src_b / 16;
                let in_lane_off = (src_b % 16) as u8;
                match (is_v1, src_lane == dst_lane) {
                    (false, true) => {
                        c0_same[dst_b] = in_lane_off;
                        any0_s = true;
                    }
                    (false, false) => {
                        c0_cross[dst_b] = in_lane_off;
                        any0_c = true;
                    }
                    (true, true) => {
                        c1_same[dst_b] = in_lane_off;
                        any1_s = true;
                    }
                    (true, false) => {
                        c1_cross[dst_b] = in_lane_off;
                        any1_c = true;
                    }
                }
            }
            // If `dst` aliases `v0` or `v1`, pick non-overlapping evaluation order;
            // if `dst` aliases one of them AND we need multiple reads, only fail if `dst == v0 == v1` doesn't happen:
            // Wait: if `dst == v0` and `any0_s && any0_c`, overwriting `dst` first would clobber `v0`!
            // Guard cleanly: if `dst == v0` and both `any0_s` & `any0_c` (or `dst == v1` and both `any1_s` & `any1_c`),
            // we only have 1 scratch (`VEC_SCRATCH`) unless we finish `dst`'s source FIRST and merge via `VEC_SCRATCH`.
            let mut have_acc = false;
            let merge = |asm: &mut Assembler,
                         src: VecReg,
                         swap_lanes: bool,
                         ctrl: &[u8],
                         dst_reg: VecReg,
                         acc_live: &mut bool|
             -> Result<(), CodegenError> {
                let lbl = asm.add_const_pool(32, ctrl.to_vec());
                if swap_lanes {
                    asm.vperm2i128(VEC_SCRATCH, src, VecRm::Reg(src), 0x01)?;
                    asm.vpshufb(
                        VecWidth::V256,
                        VEC_SCRATCH,
                        VEC_SCRATCH,
                        VecRm::Mem(Mem::rip_label(lbl)),
                    )?;
                } else {
                    asm.vpshufb(
                        VecWidth::V256,
                        VEC_SCRATCH,
                        src,
                        VecRm::Mem(Mem::rip_label(lbl)),
                    )?;
                }
                if !*acc_live {
                    emit_vec_mov(asm, VecWidth::V256, dst_reg, VEC_SCRATCH, features)?;
                    *acc_live = true;
                } else {
                    asm.vpor(VecWidth::V256, dst_reg, dst_reg, VecRm::Reg(VEC_SCRATCH))?;
                }
                Ok(())
            };
            // Helper to consume an in-place aliased source (`src == dst`) as the FIRST
            // contributor before `dst` is overwritten by any other source.
            let consume_aliased_first = |asm: &mut Assembler,
                                         same_on: bool,
                                         c_same: &[u8],
                                         cross_on: bool,
                                         c_cross: &[u8],
                                         acc_live: &mut bool|
             -> Result<(), CodegenError> {
                match (same_on, cross_on) {
                    (true, true) => {
                        let lbl_c = asm.add_const_pool(32, c_cross.to_vec());
                        let lbl_s = asm.add_const_pool(32, c_same.to_vec());
                        asm.vperm2i128(VEC_SCRATCH, dst, VecRm::Reg(dst), 0x01)?;
                        asm.vpshufb(
                            VecWidth::V256,
                            VEC_SCRATCH,
                            VEC_SCRATCH,
                            VecRm::Mem(Mem::rip_label(lbl_c)),
                        )?;
                        asm.vpshufb(
                            VecWidth::V256,
                            dst,
                            dst,
                            VecRm::Mem(Mem::rip_label(lbl_s)),
                        )?;
                        asm.vpor(VecWidth::V256, dst, dst, VecRm::Reg(VEC_SCRATCH))?;
                        *acc_live = true;
                    }
                    (true, false) => {
                        let lbl_s = asm.add_const_pool(32, c_same.to_vec());
                        asm.vpshufb(
                            VecWidth::V256,
                            dst,
                            dst,
                            VecRm::Mem(Mem::rip_label(lbl_s)),
                        )?;
                        *acc_live = true;
                    }
                    (false, true) => {
                        let lbl_c = asm.add_const_pool(32, c_cross.to_vec());
                        asm.vperm2i128(VEC_SCRATCH, dst, VecRm::Reg(dst), 0x01)?;
                        asm.vpshufb(
                            VecWidth::V256,
                            dst,
                            VEC_SCRATCH,
                            VecRm::Mem(Mem::rip_label(lbl_c)),
                        )?;
                        *acc_live = true;
                    }
                    (false, false) => {}
                }
                Ok(())
            };
            let dst_is_v0 = dst == v0;
            let dst_is_v1 = dst == v1;
            if dst_is_v0 && dst_is_v1 {
                let mut combined_s = vec![0x80u8; 32];
                let mut combined_c = vec![0x80u8; 32];
                for i in 0..32 {
                    combined_s[i] = if c0_same[i] < 0x80 { c0_same[i] } else { c1_same[i] };
                    combined_c[i] = if c0_cross[i] < 0x80 { c0_cross[i] } else { c1_cross[i] };
                }
                consume_aliased_first(
                    asm,
                    any0_s || any1_s,
                    &combined_s,
                    any0_c || any1_c,
                    &combined_c,
                    &mut have_acc,
                )?;
            } else if dst_is_v0 {
                consume_aliased_first(asm, any0_s, &c0_same, any0_c, &c0_cross, &mut have_acc)?;
                if any1_s {
                    merge(asm, v1, false, &c1_same, dst, &mut have_acc)?;
                }
                if any1_c {
                    merge(asm, v1, true, &c1_cross, dst, &mut have_acc)?;
                }
            } else if dst_is_v1 {
                consume_aliased_first(asm, any1_s, &c1_same, any1_c, &c1_cross, &mut have_acc)?;
                if any0_s {
                    merge(asm, v0, false, &c0_same, dst, &mut have_acc)?;
                }
                if any0_c {
                    merge(asm, v0, true, &c0_cross, dst, &mut have_acc)?;
                }
            } else {
                if any0_s {
                    merge(asm, v0, false, &c0_same, dst, &mut have_acc)?;
                }
                if any0_c {
                    merge(asm, v0, true, &c0_cross, dst, &mut have_acc)?;
                }
                if any1_s {
                    merge(asm, v1, false, &c1_same, dst, &mut have_acc)?;
                }
                if any1_c {
                    merge(asm, v1, true, &c1_cross, dst, &mut have_acc)?;
                }
            }
            if !have_acc {
                emit_vec_zero(asm, VecWidth::V256, dst, features)?;
            }
            Ok(())
        }
        _ => Err(CodegenError::unsupported(
            "cross-lane shuffle fallback strategy for this ISA/width",
        )),
    }
}

fn extract_sse2_byte_to_r10(
    asm: &mut Assembler,
    v0: VecReg,
    v1: VecReg,
    idx: u8,
    shift_to_high_byte: bool,
) -> Result<(), CodegenError> {
    let (src_v, byte_in_vec) = if idx < 16 { (v0, idx) } else { (v1, idx - 16) };
    let word_idx = byte_in_vec / 2;
    let is_odd = (byte_in_vec & 1) != 0;
    asm.pextrw(GprRm::Reg(SCRATCH_GPR_EMIT), src_v, word_idx)?;
    if is_odd {
        asm.shift_imm(
            crate::enc::encode::ShiftOp::Shr,
            GprSize::B32,
            GprRm::Reg(SCRATCH_GPR_EMIT),
            8,
        )?;
    } else {
        asm.alu_ri(
            crate::enc::encode::AluOp::And,
            GprSize::B32,
            GprRm::Reg(SCRATCH_GPR_EMIT),
            0xFF,
        )?;
    }
    if shift_to_high_byte {
        asm.shift_imm(
            crate::enc::encode::ShiftOp::Shl,
            GprSize::B32,
            GprRm::Reg(SCRATCH_GPR_EMIT),
            8,
        )?;
    }
    Ok(())
}
