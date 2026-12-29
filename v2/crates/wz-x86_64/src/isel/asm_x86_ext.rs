//! Table-driven extended x86-64 SSE–AVX2, crypto, AVX-NE-CONVERT, and EVEX VAES/GFNI
//! inline assembly parser & machine-code emitter (`TS-1564`).
//!
//! Zero `unsafe` code. Handles all SSE/SSE2/SSSE3/SSE4.1/SSE4.2/SSE4a/AVX/AVX2/AES/VAES/
//! GFNI/SHA512/SM3/SM4/AVX-NE-CONVERT vector instructions (including AVX2 VSIB gathers) and
//! delegates scalar/system/RTM/Key Locker instructions to [`super::asm_x86_sys`].

#[path = "asm_x86_amx.rs"]
mod asm_x86_amx;
#[path = "asm_x86_avx512.rs"]
pub(super) mod asm_x86_avx512;

use wz_regalloc::PRegSet;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::Encoder;
use crate::enc::regs::{Gpr, GprSize, VecReg, VecWidth};
use crate::regs::preg_gpr;
use crate::vcode::{AsmOperand, AsmPrefixes, AsmRegRef, AsmVecRegRef};

use super::asm::{ArgSlot, parse_int_literal, parse_operand, parse_placeholder, parse_reg_token};
use super::asm_x86_sys::{
    SysAsmInst, collect_sys_literal_fixed_regs, emit_sys_asm, try_parse_sys_statement,
};

/// Mandatory legacy SIMD prefix byte.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LegacyPrefix {
    None,
    P66,
    PF2,
    PF3,
}

/// Legacy escape map (`0F`, `0F 38`, `0F 3A`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OpcodeMap {
    M0F,
    M0F38,
    M0F3A,
}

/// Implicit fixed-register side effects for legacy vector instructions (`maskmovdqu`, `pcmp*str*`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LegacyImplicit {
    None,
    MaskmovRdi,
    PcmpEstri,
    PcmpEstrm,
    PcmpIstri,
    PcmpIstrm,
}

/// One parsed extended x86-64 inline assembly instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExtAsmInst {
    /// Legacy SSE / SSE2 / SSSE3 / SSE4.1 / SSE4.2 / SSE4a / AES-NI instruction.
    LegacyVec {
        prefix: LegacyPrefix,
        map: OpcodeMap,
        opcode: u8,
        rex_w: bool,
        /// When `Some(ext)`, ModRM `reg = ext` and `rm = dst` (e.g. `extrq xmm, imm8, imm8`).
        modrm_ext: Option<u8>,
        dst: AsmOperand,
        src: AsmOperand,
        imm1: Option<u8>,
        imm2: Option<u8>,
        implicit: LegacyImplicit,
    },
    /// VEX-encoded AVX / AVX2 / VAES / GFNI / SHA512 / SM3 / SM4 / AVX-NE-CONVERT instruction.
    VexVec {
        pp: u8,
        mm: u8,
        w: bool,
        l: bool,
        opcode: u8,
        dst: AsmVecRegRef,
        vvvv: Option<AsmVecRegRef>,
        rm: AsmOperand,
        imm: Option<u8>,
    },
    /// AVX2 VSIB gather instruction (`vpgather*` / `vgather*`).
    VexGather {
        opcode: u8,
        w: bool,
        l: bool,
        dst: AsmVecRegRef,
        base: AsmRegRef,
        vindex: AsmVecRegRef,
        scale: u8,
        disp: i32,
        mask: AsmVecRegRef,
    },
    /// Unmasked 512-bit EVEX vector instruction (`vaes* zmm` / `vgf2p8* zmm`).
    EvexVec {
        pp: u8,
        mm: u8,
        w: bool,
        opcode: u8,
        dst: AsmVecRegRef,
        vvvv: AsmVecRegRef,
        rm: AsmOperand,
        imm: Option<u8>,
    },
    /// Scalar, bit-manipulation, RTM, XSAVE/FXSR, MOVRS, or Key Locker instruction.
    Sys(SysAsmInst),
    /// AVX-VNNI-INT8/16, AVX-512 (F..FP16/VP2INTERSECT), or opmask instruction.
    Avx512(asm_x86_avx512::Avx512AsmInst),
    /// Intel AMX / AMX-AVX512 instruction.
    Amx(asm_x86_amx::AmxAsmInst),
}

/// Returns `true` if `ext` is `vzeroall` (so `lower_inline_asm` adds full YMM/ZMM clobbers).
pub(super) fn is_vzeroall(ext: &ExtAsmInst) -> bool {
    matches!(ext, ExtAsmInst::Sys(SysAsmInst::Vzeroall))
}

/// Returns `true` if `ai` encodes a non-EVEX vector instruction whose vector register
/// operands must be allocated from `xmm0..15` / `ymm0..15` (never `xmm16..31` / `ymm16..31`).
#[cfg(test)]
pub(super) fn inst_requires_low16_vec(ai: &crate::vcode::AsmInst) -> bool {
    match ai {
        crate::vcode::AsmInst::Ext(ext) => match ext {
            ExtAsmInst::LegacyVec { .. }
            | ExtAsmInst::VexVec { .. }
            | ExtAsmInst::VexGather { .. }
            | ExtAsmInst::Sys(SysAsmInst::LoadIwKey { .. } | SysAsmInst::AesKl { .. }) => true,
            ExtAsmInst::Avx512(a) => a.requires_low16_vec(),
            _ => false,
        },
        crate::vcode::AsmInst::VecBinary { width, .. }
        | crate::vcode::AsmInst::VecBinaryImm { width, .. }
        | crate::vcode::AsmInst::VecTernaryImm { width, .. }
        | crate::vcode::AsmInst::VecQuaternary { width, .. } => *width != VecWidth::V512,
        crate::vcode::AsmInst::VecTernary { op, width, .. } => {
            *width != VecWidth::V512 && !matches!(op, crate::vcode::AsmVecTernOp::Vpermi2 { .. })
        }
        _ => false,
    }
}

/// Fails closed instead of silently truncating `xmm16..31`/`ymm16..31` in non-EVEX encodings.
pub(super) fn require_low16_vec(v: VecReg, what: &str) -> Result<(), CodegenError> {
    if v.bit4() {
        return Err(CodegenError::unsupported(&format!(
            "{what} cannot encode extended AVX-512 register xmm/ymm{}",
            v.enc()
        )));
    }
    Ok(())
}

fn rec_gpr(r: AsmRegRef, out_gprs: &mut PRegSet) {
    if let AsmRegRef::Fixed(g) = r {
        out_gprs.insert(preg_gpr(g));
    }
}

fn rec_vec(r: AsmVecRegRef, out_vec_banks: &mut u32) {
    if let AsmVecRegRef::Fixed(v) = r
        && v.enc() < 32
    {
        *out_vec_banks |= 1u32 << v.enc();
    }
}

fn rec_op(
    op: &AsmOperand,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match *op {
        AsmOperand::Reg { reg, .. } => rec_gpr(reg, out_gprs),
        AsmOperand::MemBaseDisp { base, .. } => rec_gpr(base, out_gprs),
        AsmOperand::VecReg { reg, width } => {
            rec_vec(reg, out_vec_banks);
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
        }
        AsmOperand::Imm(_) => {}
    }
}

/// Records literal physical registers and wide-AVX usage referenced by `ext`.
pub(super) fn collect_ext_literal_fixed_regs(
    ext: &ExtAsmInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match ext {
        ExtAsmInst::LegacyVec {
            dst, src, implicit, ..
        } => {
            rec_op(dst, out_gprs, out_vec_banks, uses_wide_avx);
            rec_op(src, out_gprs, out_vec_banks, uses_wide_avx);
            match implicit {
                LegacyImplicit::None => {}
                LegacyImplicit::MaskmovRdi => {
                    out_gprs.insert(preg_gpr(Gpr::Rdi));
                }
                LegacyImplicit::PcmpEstri => {
                    out_gprs.insert(preg_gpr(Gpr::Rax));
                    out_gprs.insert(preg_gpr(Gpr::Rdx));
                    out_gprs.insert(preg_gpr(Gpr::Rcx));
                }
                LegacyImplicit::PcmpEstrm => {
                    out_gprs.insert(preg_gpr(Gpr::Rax));
                    out_gprs.insert(preg_gpr(Gpr::Rdx));
                    *out_vec_banks |= 1u32 << 0;
                }
                LegacyImplicit::PcmpIstri => {
                    out_gprs.insert(preg_gpr(Gpr::Rcx));
                }
                LegacyImplicit::PcmpIstrm => {
                    *out_vec_banks |= 1u32 << 0;
                }
            }
        }
        ExtAsmInst::VexVec {
            l, dst, vvvv, rm, ..
        } => {
            if *l {
                *uses_wide_avx = true;
            }
            rec_vec(*dst, out_vec_banks);
            if let Some(v) = vvvv {
                rec_vec(*v, out_vec_banks);
            }
            rec_op(rm, out_gprs, out_vec_banks, uses_wide_avx);
        }
        ExtAsmInst::VexGather {
            l,
            dst,
            base,
            vindex,
            mask,
            ..
        } => {
            if *l {
                *uses_wide_avx = true;
            }
            rec_vec(*dst, out_vec_banks);
            rec_gpr(*base, out_gprs);
            rec_vec(*vindex, out_vec_banks);
            rec_vec(*mask, out_vec_banks);
        }
        ExtAsmInst::EvexVec {
            dst, vvvv, rm, ..
        } => {
            *uses_wide_avx = true;
            rec_vec(*dst, out_vec_banks);
            rec_vec(*vvvv, out_vec_banks);
            rec_op(rm, out_gprs, out_vec_banks, uses_wide_avx);
        }
        ExtAsmInst::Sys(sys) => {
            collect_sys_literal_fixed_regs(sys, out_gprs, out_vec_banks, uses_wide_avx);
        }
        ExtAsmInst::Avx512(a) => {
            asm_x86_avx512::collect_avx512_literal_fixed_regs(a, out_gprs, out_vec_banks, uses_wide_avx);
        }
        ExtAsmInst::Amx(a) => {
            asm_x86_amx::collect_amx_literal_fixed_regs(a, out_gprs, out_vec_banks, uses_wide_avx);
        }
    }
}

// =============================================================================
// Compact Descriptor Tables (Legacy SSE & VEX/EVEX)
// =============================================================================

#[derive(Copy, Clone)]
struct LegacySpec {
    mnem: &'static str,
    prefix: LegacyPrefix,
    map: OpcodeMap,
    opcode: u8,
    has_imm: bool,
    gpr_dst: bool,
    implicit: LegacyImplicit,
}

const LEGACY_TABLE: &[LegacySpec] = &[
    // Scalar/packed FP compare & convert
    LegacySpec { mnem: "comiss", prefix: LegacyPrefix::None, map: OpcodeMap::M0F, opcode: 0x2F, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "comisd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0x2F, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvtss2si", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0x2D, has_imm: false, gpr_dst: true, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvttss2si", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0x2C, has_imm: false, gpr_dst: true, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvtsd2si", prefix: LegacyPrefix::PF2, map: OpcodeMap::M0F, opcode: 0x2D, has_imm: false, gpr_dst: true, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvttsd2si", prefix: LegacyPrefix::PF2, map: OpcodeMap::M0F, opcode: 0x2C, has_imm: false, gpr_dst: true, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvtpd2dq", prefix: LegacyPrefix::PF2, map: OpcodeMap::M0F, opcode: 0xE6, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvttpd2dq", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xE6, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvttps2dq", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0x5B, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cvtsd2ss", prefix: LegacyPrefix::PF2, map: OpcodeMap::M0F, opcode: 0x5A, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    // Reciprocal / rsqrt / minpd / maxpd
    LegacySpec { mnem: "rcpss", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0x53, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "rcpps", prefix: LegacyPrefix::None, map: OpcodeMap::M0F, opcode: 0x53, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "rsqrtss", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0x52, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "rsqrtps", prefix: LegacyPrefix::None, map: OpcodeMap::M0F, opcode: 0x52, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "minpd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0x5D, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "maxpd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0x5F, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    // SSE/SSE2 packed avg, shifts by XMM count, SSSE3 psign, SSE4.1 ptest, SSE2 maskmovdqu
    LegacySpec { mnem: "pavgb", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xE0, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "pavgw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xE3, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psllw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xF1, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "pslld", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xF2, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psllq", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xF3, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psrlw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xD1, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psrld", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xD2, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psrlq", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xD3, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psraw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xE1, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psrad", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xE2, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psignb", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0x08, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psignw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0x09, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "psignd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0x0A, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "ptest", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0x17, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "maskmovdqu", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xF7, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::MaskmovRdi },
    // AES-NI
    LegacySpec { mnem: "aesimc", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0xDB, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "aesenc", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0xDC, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "aesenclast", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0xDD, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "aesdec", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0xDE, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "aesdeclast", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F38, opcode: 0xDF, has_imm: false, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "aeskeygenassist", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0xDF, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    // SSE/SSE2/SSE4.1/SSE4.2 imm8 instructions
    LegacySpec { mnem: "cmpss", prefix: LegacyPrefix::PF3, map: OpcodeMap::M0F, opcode: 0xC2, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cmpsd", prefix: LegacyPrefix::PF2, map: OpcodeMap::M0F, opcode: 0xC2, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "cmppd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F, opcode: 0xC2, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "roundps", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x08, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "roundpd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x09, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "roundss", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x0A, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "roundsd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x0B, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "insertps", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x21, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "dpps", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x40, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "dppd", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x41, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "mpsadbw", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x42, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::None },
    LegacySpec { mnem: "pcmpestrm", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x60, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::PcmpEstrm },
    LegacySpec { mnem: "pcmpestri", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x61, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::PcmpEstri },
    LegacySpec { mnem: "pcmpistrm", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x62, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::PcmpIstrm },
    LegacySpec { mnem: "pcmpistri", prefix: LegacyPrefix::P66, map: OpcodeMap::M0F3A, opcode: 0x63, has_imm: true, gpr_dst: false, implicit: LegacyImplicit::PcmpIstri },
];

#[derive(Copy, Clone, Eq, PartialEq)]
enum VexForm {
    /// 2-op: `mnem dst, rm` (no `vvvv`).
    TwoOp,
    /// 2-op + imm8: `mnem dst, rm, imm8` (no `vvvv`).
    TwoOpImm,
    /// 3-op: `mnem dst, vvvv, rm` (also allows 512-bit EVEX when `allow_evex512`).
    ThreeOp,
    /// 3-op + imm8: `mnem dst, vvvv, rm, imm8` (also allows 512-bit EVEX when `allow_evex512`).
    ThreeOpImm,
}

#[derive(Copy, Clone)]
struct VexTableSpec {
    mnem: &'static str,
    pp: u8,
    mm: u8,
    w: bool,
    form: VexForm,
    allow_evex512: bool,
    opcode: u8,
}

const VEX_TABLE: &[VexTableSpec] = &[
    // AVX 2-op
    VexTableSpec { mnem: "vcvtpd2dq", pp: 3, mm: 1, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xE6 },
    VexTableSpec { mnem: "vcvttpd2dq", pp: 1, mm: 1, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xE6 },
    VexTableSpec { mnem: "vcvttps2dq", pp: 2, mm: 1, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x5B },
    VexTableSpec { mnem: "vrcpps", pp: 0, mm: 1, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x53 },
    VexTableSpec { mnem: "vrsqrtps", pp: 0, mm: 1, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x52 },
    VexTableSpec { mnem: "vptest", pp: 1, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x17 },
    VexTableSpec { mnem: "vtestps", pp: 1, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x0E },
    VexTableSpec { mnem: "vtestpd", pp: 1, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x0F },
    // AVX 2-op + imm8
    VexTableSpec { mnem: "vroundps", pp: 1, mm: 3, w: false, form: VexForm::TwoOpImm, allow_evex512: false, opcode: 0x08 },
    VexTableSpec { mnem: "vroundpd", pp: 1, mm: 3, w: false, form: VexForm::TwoOpImm, allow_evex512: false, opcode: 0x09 },
    // AVX-NE-CONVERT (all VEX 2-op)
    VexTableSpec { mnem: "vbcstnebf162ps", pp: 2, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB1 },
    VexTableSpec { mnem: "vbcstnesh2ps", pp: 1, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB1 },
    VexTableSpec { mnem: "vcvtneebf162ps", pp: 2, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB0 },
    VexTableSpec { mnem: "vcvtneeph2ps", pp: 1, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB0 },
    VexTableSpec { mnem: "vcvtneobf162ps", pp: 3, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB0 },
    VexTableSpec { mnem: "vcvtneoph2ps", pp: 0, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xB0 },
    VexTableSpec { mnem: "vcvtneps2bf16", pp: 2, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0x72 },
    // SHA-512 2-op (`ymm, xmm`/`ymm`)
    VexTableSpec { mnem: "vsha512msg1", pp: 3, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xCC },
    VexTableSpec { mnem: "vsha512msg2", pp: 3, mm: 2, w: false, form: VexForm::TwoOp, allow_evex512: false, opcode: 0xCD },
    // AVX / AVX2 3-op
    VexTableSpec { mnem: "vminpd", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x5D },
    VexTableSpec { mnem: "vmaxpd", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x5F },
    VexTableSpec { mnem: "vpermilps", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x0C },
    VexTableSpec { mnem: "vpermilpd", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x0D },
    VexTableSpec { mnem: "vpavgb", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xE0 },
    VexTableSpec { mnem: "vpavgw", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xE3 },
    VexTableSpec { mnem: "vpsignb", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x08 },
    VexTableSpec { mnem: "vpsignw", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x09 },
    VexTableSpec { mnem: "vpsignd", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x0A },
    VexTableSpec { mnem: "vpsllw", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xF1 },
    VexTableSpec { mnem: "vpslld", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xF2 },
    VexTableSpec { mnem: "vpsllq", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xF3 },
    VexTableSpec { mnem: "vpsrlw", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xD1 },
    VexTableSpec { mnem: "vpsrld", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xD2 },
    VexTableSpec { mnem: "vpsrlq", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xD3 },
    VexTableSpec { mnem: "vpsraw", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xE1 },
    VexTableSpec { mnem: "vpsrad", pp: 1, mm: 1, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xE2 },
    VexTableSpec { mnem: "vpsllvd", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x47 },
    VexTableSpec { mnem: "vpsllvq", pp: 1, mm: 2, w: true, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x47 },
    VexTableSpec { mnem: "vpsrlvd", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x45 },
    VexTableSpec { mnem: "vpsrlvq", pp: 1, mm: 2, w: true, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x45 },
    VexTableSpec { mnem: "vpsravd", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0x46 },
    // VAES / GFNI (128/256 VEX, 512 EVEX)
    VexTableSpec { mnem: "vaesenc", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: true, opcode: 0xDC },
    VexTableSpec { mnem: "vaesenclast", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: true, opcode: 0xDD },
    VexTableSpec { mnem: "vaesdec", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: true, opcode: 0xDE },
    VexTableSpec { mnem: "vaesdeclast", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: true, opcode: 0xDF },
    VexTableSpec { mnem: "vgf2p8mulb", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: true, opcode: 0xCF },
    // SHA-512 / SM3 / SM4 3-op
    VexTableSpec { mnem: "vsha512rnds2", pp: 3, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xCB },
    VexTableSpec { mnem: "vsm3msg1", pp: 0, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xDA },
    VexTableSpec { mnem: "vsm3msg2", pp: 1, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xDA },
    VexTableSpec { mnem: "vsm4key4", pp: 2, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xDA },
    VexTableSpec { mnem: "vsm4rnds4", pp: 3, mm: 2, w: false, form: VexForm::ThreeOp, allow_evex512: false, opcode: 0xDA },
    // AVX / AVX2 / GFNI / SM3 3-op + imm8
    VexTableSpec { mnem: "vcmpps", pp: 0, mm: 1, w: false, form: VexForm::ThreeOpImm, allow_evex512: false, opcode: 0xC2 },
    VexTableSpec { mnem: "vcmppd", pp: 1, mm: 1, w: false, form: VexForm::ThreeOpImm, allow_evex512: false, opcode: 0xC2 },
    VexTableSpec { mnem: "vdpps", pp: 1, mm: 3, w: false, form: VexForm::ThreeOpImm, allow_evex512: false, opcode: 0x40 },
    VexTableSpec { mnem: "vmpsadbw", pp: 1, mm: 3, w: false, form: VexForm::ThreeOpImm, allow_evex512: false, opcode: 0x42 },
    VexTableSpec { mnem: "vgf2p8affineqb", pp: 1, mm: 3, w: true, form: VexForm::ThreeOpImm, allow_evex512: true, opcode: 0xCE },
    VexTableSpec { mnem: "vgf2p8affineinvqb", pp: 1, mm: 3, w: true, form: VexForm::ThreeOpImm, allow_evex512: true, opcode: 0xCF },
    VexTableSpec { mnem: "vsm3rnds2", pp: 1, mm: 3, w: false, form: VexForm::ThreeOpImm, allow_evex512: false, opcode: 0xDE },
];

// =============================================================================
// Parser Entry Point (Hooked From `isel/asm.rs`)
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn try_parse_ext_statement(
    mnem: &str,
    att_size: Option<GprSize>,
    raw_operands: &[&str],
    prefixes: AsmPrefixes,
    att_syntax: bool,
    slots: &[ArgSlot],
    allow_evex: bool,
    allow_evex_vl: bool,
) -> Result<Option<ExtAsmInst>, CodegenError> {
    if !prefixes.is_empty() {
        return Ok(None);
    }

    // 0. Priority AVX-512 / EVEX / opmask / `{vex}` / AMX dispatch.
    if let Some(amx) = asm_x86_amx::try_parse_amx_statement(mnem, raw_operands, att_syntax, slots)? {
        return Ok(Some(ExtAsmInst::Amx(amx)));
    }
    if asm_x86_avx512::is_avx512_priority(mnem, raw_operands, att_syntax, slots)
        && let Some(a) = asm_x86_avx512::try_parse_avx512_statement(
            mnem,
            raw_operands,
            att_syntax,
            slots,
            true,
            allow_evex,
            allow_evex_vl,
        )?
    {
        return Ok(Some(ExtAsmInst::Avx512(a)));
    }

    // 1. SSE4a `extrq` / `insertq` (2-op reg-reg or 3/4-op imm8, imm8).
    if mnem == "extrq" || mnem == "insertq" {
        return parse_sse4a(mnem, raw_operands, att_syntax, slots).map(Some);
    }

    // 2. AVX2 VSIB gathers (`vpgather*` / `vgather*`).
    if let Some((opcode, w)) = lookup_gather(mnem) {
        return parse_gather(mnem, opcode, w, raw_operands, att_syntax, slots).map(Some);
    }

    // 3. Table-driven legacy SSE / SSE2 / SSSE3 / SSE4.1 / SSE4.2 / AES-NI instructions.
    if let Some(spec) = LEGACY_TABLE.iter().find(|s| s.mnem == mnem) {
        return parse_legacy_vec(*spec, att_size, raw_operands, att_syntax, slots).map(Some);
    }

    // 4. Table-driven VEX / EVEX vector instructions.
    if let Some(spec) = VEX_TABLE.iter().find(|s| s.mnem == mnem) {
        return parse_vex_vec(*spec, raw_operands, att_syntax, slots).map(Some);
    }

    // 5. Scalar / system / crypto-sys / RTM / Key Locker instructions.
    if let Some(sys) = try_parse_sys_statement(mnem, att_size, raw_operands, att_syntax, slots)? {
        return Ok(Some(ExtAsmInst::Sys(sys)));
    }

    // 6. Remaining EVEX-only / AVX-VNNI-INT8/16 / dual-VEX instructions (never steal plain VEX
    //    forms handled natively by `isel/asm.rs`, and gate unprefixed EVEX on target features).
    if let Some(a) = asm_x86_avx512::try_parse_avx512_statement(
        mnem,
        raw_operands,
        att_syntax,
        slots,
        false,
        allow_evex,
        allow_evex_vl,
    )? {
        return Ok(Some(ExtAsmInst::Avx512(a)));
    }

    Ok(None)
}

fn parse_imm8_operand(op: AsmOperand, mnem: &str) -> Result<u8, CodegenError> {
    let AsmOperand::Imm(v) = op else {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires immediate byte operand"
        )));
    };
    u8::try_from(v)
        .or_else(|_| i8::try_from(v).map(|x| x as u8))
        .map_err(|_| CodegenError::unsupported(&format!("`{mnem}` imm8 out of range")))
}

fn parse_sse4a(
    mnem: &str,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<ExtAsmInst, CodegenError> {
    let prefix = if mnem == "extrq" {
        LegacyPrefix::P66
    } else {
        LegacyPrefix::PF2
    };
    match (mnem, raw_operands.len()) {
        ("extrq" | "insertq", 2) => {
            let (d_s, s_s) = if att_syntax {
                (raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1])
            };
            let dst = parse_operand(d_s, att_syntax, slots)?;
            let src = parse_operand(s_s, att_syntax, slots)?;
            Ok(ExtAsmInst::LegacyVec {
                prefix,
                map: OpcodeMap::M0F,
                opcode: 0x79,
                rex_w: false,
                modrm_ext: None,
                dst,
                src,
                imm1: None,
                imm2: None,
                implicit: LegacyImplicit::None,
            })
        }
        ("extrq", 3) => {
            let (d_s, i1_s, i2_s) = if att_syntax {
                (raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2])
            };
            let dst = parse_operand(d_s, att_syntax, slots)?;
            let imm1 = parse_imm8_operand(parse_operand(i1_s, att_syntax, slots)?, mnem)?;
            let imm2 = parse_imm8_operand(parse_operand(i2_s, att_syntax, slots)?, mnem)?;
            Ok(ExtAsmInst::LegacyVec {
                prefix,
                map: OpcodeMap::M0F,
                opcode: 0x78,
                rex_w: false,
                modrm_ext: Some(0),
                dst,
                src: dst,
                imm1: Some(imm1),
                imm2: Some(imm2),
                implicit: LegacyImplicit::None,
            })
        }
        ("insertq", 4) => {
            let (d_s, s_s, i1_s, i2_s) = if att_syntax {
                (raw_operands[3], raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2], raw_operands[3])
            };
            let dst = parse_operand(d_s, att_syntax, slots)?;
            let src = parse_operand(s_s, att_syntax, slots)?;
            let imm1 = parse_imm8_operand(parse_operand(i1_s, att_syntax, slots)?, mnem)?;
            let imm2 = parse_imm8_operand(parse_operand(i2_s, att_syntax, slots)?, mnem)?;
            Ok(ExtAsmInst::LegacyVec {
                prefix,
                map: OpcodeMap::M0F,
                opcode: 0x78,
                rex_w: false,
                modrm_ext: None,
                dst,
                src,
                imm1: Some(imm1),
                imm2: Some(imm2),
                implicit: LegacyImplicit::None,
            })
        }
        _ => Err(CodegenError::unsupported(&format!(
            "invalid operand count for `{mnem}`"
        ))),
    }
}

fn parse_legacy_vec(
    spec: LegacySpec,
    att_size: Option<GprSize>,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<ExtAsmInst, CodegenError> {
    let expected = if spec.has_imm { 3 } else { 2 };
    if raw_operands.len() != expected {
        return Err(CodegenError::unsupported(&format!(
            "`{}` expects {expected} operands",
            spec.mnem
        )));
    }
    let (d_s, s_s, imm_s) = if spec.has_imm {
        if att_syntax {
            (raw_operands[2], raw_operands[1], Some(raw_operands[0]))
        } else {
            (raw_operands[0], raw_operands[1], Some(raw_operands[2]))
        }
    } else if att_syntax {
        (raw_operands[1], raw_operands[0], None)
    } else {
        (raw_operands[0], raw_operands[1], None)
    };

    let dst = parse_operand(d_s, att_syntax, slots)?;
    let src = parse_operand(s_s, att_syntax, slots)?;
    let rex_w = if spec.gpr_dst {
        let AsmOperand::Reg { size, .. } = dst else {
            return Err(CodegenError::unsupported(&format!(
                "`{}` requires GPR destination",
                spec.mnem
            )));
        };
        att_size.unwrap_or(size) == GprSize::B64
    } else {
        if !matches!(dst, AsmOperand::VecReg { width: VecWidth::V128, .. }) {
            return Err(CodegenError::unsupported(&format!(
                "`{}` requires xmm destination",
                spec.mnem
            )));
        }
        false
    };
    if !matches!(
        src,
        AsmOperand::VecReg { width: VecWidth::V128, .. } | AsmOperand::MemBaseDisp { .. }
    ) {
        return Err(CodegenError::unsupported(&format!(
            "`{}` requires xmm or memory source",
            spec.mnem
        )));
    }
    let imm1 = match imm_s {
        Some(s) => Some(parse_imm8_operand(parse_operand(s, att_syntax, slots)?, spec.mnem)?),
        None => None,
    };
    Ok(ExtAsmInst::LegacyVec {
        prefix: spec.prefix,
        map: spec.map,
        opcode: spec.opcode,
        rex_w,
        modrm_ext: None,
        dst,
        src,
        imm1,
        imm2: None,
        implicit: spec.implicit,
    })
}

fn parse_vex_vec(
    spec: VexTableSpec,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<ExtAsmInst, CodegenError> {
    let expected = match spec.form {
        VexForm::TwoOp => 2,
        VexForm::TwoOpImm | VexForm::ThreeOp => 3,
        VexForm::ThreeOpImm => 4,
    };
    if raw_operands.len() != expected {
        return Err(CodegenError::unsupported(&format!(
            "`{}` expects {expected} operands",
            spec.mnem
        )));
    }
    let (d_s, v_s, rm_s, imm_s) = match spec.form {
        VexForm::TwoOp => {
            if att_syntax {
                (raw_operands[1], None, raw_operands[0], None)
            } else {
                (raw_operands[0], None, raw_operands[1], None)
            }
        }
        VexForm::TwoOpImm => {
            if att_syntax {
                (raw_operands[2], None, raw_operands[1], Some(raw_operands[0]))
            } else {
                (raw_operands[0], None, raw_operands[1], Some(raw_operands[2]))
            }
        }
        VexForm::ThreeOp => {
            if att_syntax {
                (raw_operands[2], Some(raw_operands[1]), raw_operands[0], None)
            } else {
                (raw_operands[0], Some(raw_operands[1]), raw_operands[2], None)
            }
        }
        VexForm::ThreeOpImm => {
            if att_syntax {
                (
                    raw_operands[3],
                    Some(raw_operands[2]),
                    raw_operands[1],
                    Some(raw_operands[0]),
                )
            } else {
                (
                    raw_operands[0],
                    Some(raw_operands[1]),
                    raw_operands[2],
                    Some(raw_operands[3]),
                )
            }
        }
    };

    let AsmOperand::VecReg {
        reg: dst,
        width: dst_w,
    } = parse_operand(d_s, att_syntax, slots)?
    else {
        return Err(CodegenError::unsupported(&format!(
            "`{}` requires vector destination",
            spec.mnem
        )));
    };
    let (vvvv, vvvv_w) = match v_s {
        Some(s) => {
            let AsmOperand::VecReg { reg, width } = parse_operand(s, att_syntax, slots)? else {
                return Err(CodegenError::unsupported(&format!(
                    "`{}` requires vector src1",
                    spec.mnem
                )));
            };
            (Some(reg), Some(width))
        }
        None => (None, None),
    };
    let rm = parse_operand(rm_s, att_syntax, slots)?;
    let rm_w = match rm {
        AsmOperand::VecReg { width, .. } => Some(width),
        AsmOperand::MemBaseDisp { .. } => None,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "`{}` requires vector or memory rm operand",
                spec.mnem
            )));
        }
    };
    let imm = match imm_s {
        Some(s) => Some(parse_imm8_operand(parse_operand(s, att_syntax, slots)?, spec.mnem)?),
        None => None,
    };

    if dst_w == VecWidth::V512 {
        if !spec.allow_evex512 {
            return Err(CodegenError::unsupported(&format!(
                "`{}` does not support 512-bit zmm operands",
                spec.mnem
            )));
        }
        let Some(v) = vvvv else {
            return Err(CodegenError::unsupported(&format!(
                "`{}` EVEX form requires src1",
                spec.mnem
            )));
        };
        return Ok(ExtAsmInst::EvexVec {
            pp: spec.pp,
            mm: spec.mm,
            w: spec.w,
            opcode: spec.opcode,
            dst,
            vvvv: v,
            rm,
            imm,
        });
    }

    // VEX.L = 1 if any vector operand is YMM (handles mixed-width `vcvtpd2dq xmm, ymm`,
    // `vcvtneps2bf16 xmm, ymm`, `vpslld ymm, ymm, xmm`, `vsha512msg1 ymm, xmm`, etc.).
    let l = dst_w == VecWidth::V256
        || vvvv_w == Some(VecWidth::V256)
        || rm_w == Some(VecWidth::V256);

    Ok(ExtAsmInst::VexVec {
        pp: spec.pp,
        mm: spec.mm,
        w: spec.w,
        l,
        opcode: spec.opcode,
        dst,
        vvvv,
        rm,
        imm,
    })
}

fn lookup_gather(mnem: &str) -> Option<(u8, bool)> {
    match mnem {
        "vpgatherdd" => Some((0x90, false)),
        "vpgatherdq" => Some((0x90, true)),
        "vpgatherqd" => Some((0x91, false)),
        "vpgatherqq" => Some((0x91, true)),
        "vgatherdps" => Some((0x92, false)),
        "vgatherdpd" => Some((0x92, true)),
        "vgatherqps" => Some((0x93, false)),
        "vgatherqpd" => Some((0x93, true)),
        _ => None,
    }
}

fn parse_gather(
    mnem: &str,
    opcode: u8,
    w: bool,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<ExtAsmInst, CodegenError> {
    if raw_operands.len() != 3 {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` expects 3 operands"
        )));
    }
    let (dst_s, mem_s, mask_s) = if att_syntax {
        (raw_operands[2], raw_operands[1], raw_operands[0])
    } else {
        (raw_operands[0], raw_operands[1], raw_operands[2])
    };
    let AsmOperand::VecReg {
        reg: dst,
        width: dst_w,
    } = parse_operand(dst_s, att_syntax, slots)?
    else {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires xmm/ymm dst"
        )));
    };
    let AsmOperand::VecReg {
        reg: mask,
        width: mask_w,
    } = parse_operand(mask_s, att_syntax, slots)?
    else {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires xmm/ymm mask"
        )));
    };
    if dst_w != mask_w || dst_w == VecWidth::V512 {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` dst/mask width mismatch"
        )));
    }
    let (base, vindex, idx_w, scale, disp) = parse_vsib_operand(mem_s, slots)?;
    // Reject duplicate literal vector registers (`dst == vindex`, `dst == mask`, `vindex == mask`),
    // which are architectural `#UD` on AVX2 gather instructions.
    if let (AsmVecRegRef::Fixed(a), AsmVecRegRef::Fixed(b)) = (dst, vindex)
        && a == b
    {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires distinct dst and index registers"
        )));
    }
    if let (AsmVecRegRef::Fixed(a), AsmVecRegRef::Fixed(b)) = (dst, mask)
        && a == b
    {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires distinct dst and mask registers"
        )));
    }
    if let (AsmVecRegRef::Fixed(a), AsmVecRegRef::Fixed(b)) = (vindex, mask)
        && a == b
    {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires distinct index and mask registers"
        )));
    }
    let l = dst_w == VecWidth::V256 || idx_w == VecWidth::V256;
    Ok(ExtAsmInst::VexGather {
        opcode,
        w,
        l,
        dst,
        base,
        vindex,
        scale,
        disp,
        mask,
    })
}

/// Parses an Intel VSIB memory operand `[base + vindex * scale (+ disp)]`.
pub(super) fn parse_vsib_operand(
    raw: &str,
    slots: &[ArgSlot],
) -> Result<(AsmRegRef, AsmVecRegRef, VecWidth, u8, i32), CodegenError> {
    let mut s = raw.trim();
    let lower = s.to_ascii_lowercase();
    for prefix in [
        "zmmword ptr",
        "xmmword ptr",
        "ymmword ptr",
        "qword ptr",
        "dword ptr",
        "oword ptr",
    ] {
        if lower.starts_with(prefix) {
            let after = &s[prefix.len()..];
            if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                s = after.trim();
                break;
            }
        }
    }
    let inner = s
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| CodegenError::unsupported(&format!("VSIB operand `{raw}`")))?
        .trim();

    // Split top-level `+` or `-` terms outside `{...}`, preserving leading `-` for negative disp.
    let mut terms: Vec<&str> = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '+' if depth == 0 && idx > start => {
                terms.push(inner[start..idx].trim());
                start = idx + 1;
            }
            '-' if depth == 0 && idx > start && !inner[start..idx].trim().is_empty() => {
                terms.push(inner[start..idx].trim());
                start = idx;
            }
            _ => {}
        }
    }
    terms.push(inner[start..].trim());
    if terms.len() < 2 || terms.len() > 3 {
        return Err(CodegenError::unsupported(&format!(
            "VSIB operand `{raw}` requires [base + vindex*scale]"
        )));
    }

    let (base, base_sz) = parse_reg_token(terms[0], false, slots)?;
    if base_sz != GprSize::B64 {
        return Err(CodegenError::unsupported(&format!(
            "VSIB base must be 64-bit GPR in `{raw}`"
        )));
    }

    let (vidx_tok, scale_tok) = if let Some((lhs, rhs)) = terms[1].split_once('*') {
        (lhs.trim(), Some(rhs.trim()))
    } else {
        (terms[1], None)
    };
    let AsmOperand::VecReg {
        reg: vindex,
        width: idx_w,
    } = parse_operand(vidx_tok, false, slots)?
    else {
        return Err(CodegenError::unsupported(&format!(
            "VSIB index must be xmm/ymm register in `{raw}`"
        )));
    };
    let scale = match scale_tok {
        None => 1u8,
        Some(sc) => {
            let v = if let Some((idx, _)) = parse_placeholder(sc) {
                match slots.get(idx) {
                    Some(ArgSlot::Const(c)) => *c as i64,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "VSIB scale must be constant in `{raw}`"
                        )));
                    }
                }
            } else {
                parse_int_literal(sc)?
            };
            match v {
                1 | 2 | 4 | 8 => v as u8,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "VSIB scale `{v}` must be 1, 2, 4, or 8"
                    )));
                }
            }
        }
    };
    let disp = if let Some(d_tok) = terms.get(2) {
        let v = parse_int_literal(d_tok)?;
        i32::try_from(v)
            .map_err(|_| CodegenError::unsupported(&format!("VSIB disp overflow `{raw}`")))?
    } else {
        0i32
    };
    Ok((base, vindex, idx_w, scale, disp))
}

// =============================================================================
// Machine-Code Emission Helpers (Shared With `asm_x86_sys.rs`)
// =============================================================================

pub(super) fn emit_rex_if_needed(
    enc: &mut Encoder,
    w: bool,
    r: bool,
    x: bool,
    b: bool,
    force: bool,
) {
    if w || r || x || b || force {
        let rex = 0x40
            | (u8::from(w) << 3)
            | (u8::from(r) << 2)
            | (u8::from(x) << 1)
            | u8::from(b);
        enc.emit_raw(&[rex]);
    }
}

pub(super) fn emit_mem_modrm(enc: &mut Encoder, reg_low3: u8, base: Gpr, disp: i32) {
    let base_low3 = base.low3();
    let needs_sib = base_low3 == 4;
    let (mod_bits, disp_kind) = if disp == 0 && base_low3 != 5 {
        (0u8, 0u8)
    } else if i8::try_from(disp).is_ok() {
        (1u8, 1u8)
    } else {
        (2u8, 4u8)
    };
    enc.emit_raw(&[(mod_bits << 6) | ((reg_low3 & 7) << 3) | base_low3]);
    if needs_sib {
        enc.emit_raw(&[0x24]);
    }
    match disp_kind {
        1 => enc.emit_raw(&[(disp as i8) as u8]),
        4 => enc.emit_raw(&disp.to_le_bytes()),
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vex3(
    enc: &mut Encoder,
    r: bool,
    x: bool,
    b: bool,
    mm: u8,
    w: bool,
    vvvv: u8,
    l: bool,
    pp: u8,
) {
    // Emit compact 2-byte VEX (C5) when mm==1 (0F) and W==0, X==0, B==0; else 3-byte VEX (C4).
    if mm == 1 && !w && !x && !b {
        let b1 = (u8::from(!r) << 7) | ((!vvvv & 0x0F) << 3) | (u8::from(l) << 2) | (pp & 3);
        enc.emit_raw(&[0xC5, b1]);
    } else {
        let b1 =
            (u8::from(!r) << 7) | (u8::from(!x) << 6) | (u8::from(!b) << 5) | (mm & 0x1F);
        let b2 =
            (u8::from(w) << 7) | ((!vvvv & 0x0F) << 3) | (u8::from(l) << 2) | (pp & 3);
        enc.emit_raw(&[0xC4, b1, b2]);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_evex_512(
    enc: &mut Encoder,
    dst: VecReg,
    vvvv: VecReg,
    rm_b3: bool,
    rm_x3: bool,
    mm: u8,
    w: bool,
    pp: u8,
) {
    let r3 = dst.bit3();
    let r4 = dst.bit4();
    let v4 = vvvv.bit4();
    let p0 = (u8::from(!r3) << 7)
        | (u8::from(!rm_x3) << 6)
        | (u8::from(!rm_b3) << 5)
        | (u8::from(!r4) << 4)
        | (mm & 3);
    let p1 = (u8::from(w) << 7) | ((!vvvv.enc() & 0x0F) << 3) | 0x04 | (pp & 3);
    // z=0, L'L=10 (512-bit), b=0, V'=~v4, aaa=0 (unmasked k0).
    let p2 = 0x40 | (u8::from(!v4) << 3);
    enc.emit_raw(&[0x62, p0, p1, p2]);
}

fn emit_evex_mem_modrm(enc: &mut Encoder, reg_low3: u8, base: Gpr, disp: i32) {
    let base_low3 = base.low3();
    let needs_sib = base_low3 == 4;
    // 512-bit EVEX Full tuple compressed disp8 uses N = 64.
    let (mod_bits, disp_kind, disp8_scaled) = if disp == 0 && base_low3 != 5 {
        (0u8, 0u8, 0u8)
    } else if disp % 64 == 0
        && let Ok(d8) = i8::try_from(disp / 64)
    {
        (1u8, 1u8, d8 as u8)
    } else {
        (2u8, 4u8, 0u8)
    };
    enc.emit_raw(&[(mod_bits << 6) | ((reg_low3 & 7) << 3) | base_low3]);
    if needs_sib {
        enc.emit_raw(&[0x24]);
    }
    match disp_kind {
        1 => enc.emit_raw(&[disp8_scaled]),
        4 => enc.emit_raw(&disp.to_le_bytes()),
        _ => {}
    }
}

/// Emits machine code for one [`ExtAsmInst`] (called from `emit/scalar.rs`).
pub(crate) fn emit_ext_asm(
    asm: &mut Assembler,
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    resolve_vec: &mut dyn FnMut(AsmVecRegRef) -> Result<VecReg, CodegenError>,
    inst: &ExtAsmInst,
) -> Result<(), CodegenError> {
    match inst {
        ExtAsmInst::LegacyVec {
            prefix,
            map,
            opcode,
            rex_w,
            modrm_ext,
            dst,
            src,
            imm1,
            imm2,
            ..
        } => {
            let enc = asm.encoder_mut();
            match prefix {
                LegacyPrefix::None => {}
                LegacyPrefix::P66 => enc.emit_raw(&[0x66]),
                LegacyPrefix::PF2 => enc.emit_raw(&[0xF2]),
                LegacyPrefix::PF3 => enc.emit_raw(&[0xF3]),
            }
            if let Some(ext) = modrm_ext {
                let AsmOperand::VecReg { reg, .. } = *dst else {
                    return Err(CodegenError::unsupported("expected xmm reg"));
                };
                let d = resolve_vec(reg)?;
                require_low16_vec(d, "legacy SSE instruction")?;
                emit_rex_if_needed(enc, *rex_w, false, false, d.bit3(), false);
                emit_map_bytes(enc, *map);
                enc.emit_raw(&[*opcode, 0xC0 | ((ext & 7) << 3) | d.low3()]);
            } else {
                let (reg_low3, reg_hi) = match *dst {
                    AsmOperand::Reg { reg, .. } => {
                        let g = resolve_gpr(reg)?;
                        (g.low3(), g.high_bit())
                    }
                    AsmOperand::VecReg { reg, .. } => {
                        let v = resolve_vec(reg)?;
                        require_low16_vec(v, "legacy SSE instruction")?;
                        (v.low3(), v.bit3())
                    }
                    _ => {
                        return Err(CodegenError::unsupported("expected reg/xmm dst"));
                    }
                };
                match *src {
                    AsmOperand::VecReg { reg, .. } => {
                        let s = resolve_vec(reg)?;
                        require_low16_vec(s, "legacy SSE instruction")?;
                        emit_rex_if_needed(enc, *rex_w, reg_hi, false, s.bit3(), false);
                        emit_map_bytes(enc, *map);
                        enc.emit_raw(&[*opcode, 0xC0 | (reg_low3 << 3) | s.low3()]);
                    }
                    AsmOperand::MemBaseDisp { base, disp, .. } => {
                        let b = resolve_gpr(base)?;
                        emit_rex_if_needed(enc, *rex_w, reg_hi, false, b.high_bit(), false);
                        emit_map_bytes(enc, *map);
                        enc.emit_raw(&[*opcode]);
                        emit_mem_modrm(enc, reg_low3, b, disp);
                    }
                    _ => return Err(CodegenError::unsupported("expected xmm/mem src")),
                }
            }
            if let Some(i1) = imm1 {
                enc.emit_raw(&[*i1]);
            }
            if let Some(i2) = imm2 {
                enc.emit_raw(&[*i2]);
            }
            Ok(())
        }
        ExtAsmInst::VexVec {
            pp,
            mm,
            w,
            l,
            opcode,
            dst,
            vvvv,
            rm,
            imm,
        } => {
            let d = resolve_vec(*dst)?;
            require_low16_vec(d, "VEX vector instruction")?;
            let v_enc = match vvvv {
                Some(v) => {
                    let vr = resolve_vec(*v)?;
                    require_low16_vec(vr, "VEX vector instruction")?;
                    vr.enc()
                }
                None => 0,
            };
            let enc = asm.encoder_mut();
            match *rm {
                AsmOperand::VecReg { reg, .. } => {
                    let s = resolve_vec(reg)?;
                    require_low16_vec(s, "VEX vector instruction")?;
                    emit_vex3(enc, d.bit3(), false, s.bit3(), *mm, *w, v_enc, *l, *pp);
                    enc.emit_raw(&[*opcode, 0xC0 | (d.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_vex3(enc, d.bit3(), false, b.high_bit(), *mm, *w, v_enc, *l, *pp);
                    enc.emit_raw(&[*opcode]);
                    emit_mem_modrm(enc, d.low3(), b, disp);
                }
                _ => return Err(CodegenError::unsupported("VEX rm must be vec or mem")),
            }
            if let Some(i) = imm {
                enc.emit_raw(&[*i]);
            }
            Ok(())
        }
        ExtAsmInst::VexGather {
            opcode,
            w,
            l,
            dst,
            base,
            vindex,
            scale,
            disp,
            mask,
        } => {
            let d = resolve_vec(*dst)?;
            let b = resolve_gpr(*base)?;
            let idx = resolve_vec(*vindex)?;
            let m = resolve_vec(*mask)?;
            require_low16_vec(d, "AVX2 gather dst")?;
            require_low16_vec(idx, "AVX2 gather index")?;
            require_low16_vec(m, "AVX2 gather mask")?;
            if d == idx || d == m || idx == m {
                return Err(CodegenError::unsupported(
                    "AVX2 gather requires 3 distinct vector registers",
                ));
            }
            let ss = match *scale {
                1 => 0u8,
                2 => 1u8,
                4 => 2u8,
                8 => 3u8,
                _ => return Err(CodegenError::unsupported("invalid VSIB scale")),
            };
            let enc = asm.encoder_mut();
            // Always VEX3 (`mm = 2` -> 0F38, `pp = 1` -> 66).
            emit_vex3(enc, d.bit3(), idx.bit3(), b.high_bit(), 2, *w, m.enc(), *l, 1);
            let base_low3 = b.low3();
            let (mod_bits, disp_kind) = if *disp == 0 && base_low3 != 5 {
                (0u8, 0u8)
            } else if i8::try_from(*disp).is_ok() {
                (1u8, 1u8)
            } else {
                (2u8, 4u8)
            };
            let modrm = (mod_bits << 6) | (d.low3() << 3) | 4;
            let sib = (ss << 6) | (idx.low3() << 3) | base_low3;
            enc.emit_raw(&[*opcode, modrm, sib]);
            match disp_kind {
                1 => enc.emit_raw(&[(*disp as i8) as u8]),
                4 => enc.emit_raw(&disp.to_le_bytes()),
                _ => {}
            }
            Ok(())
        }
        ExtAsmInst::EvexVec {
            pp,
            mm,
            w,
            opcode,
            dst,
            vvvv,
            rm,
            imm,
        } => {
            let d = resolve_vec(*dst)?;
            let v = resolve_vec(*vvvv)?;
            let enc = asm.encoder_mut();
            match *rm {
                AsmOperand::VecReg { reg, .. } => {
                    let s = resolve_vec(reg)?;
                    emit_evex_512(enc, d, v, s.bit3(), s.bit4(), *mm, *w, *pp);
                    enc.emit_raw(&[*opcode, 0xC0 | (d.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_evex_512(enc, d, v, b.high_bit(), false, *mm, *w, *pp);
                    enc.emit_raw(&[*opcode]);
                    emit_evex_mem_modrm(enc, d.low3(), b, disp);
                }
                _ => return Err(CodegenError::unsupported("EVEX rm must be zmm or mem")),
            }
            if let Some(i) = imm {
                enc.emit_raw(&[*i]);
            }
            Ok(())
        }
        ExtAsmInst::Sys(sys) => emit_sys_asm(asm, resolve_gpr, resolve_vec, sys),
        ExtAsmInst::Avx512(a) => asm_x86_avx512::emit_avx512_asm(asm, resolve_gpr, resolve_vec, a),
        ExtAsmInst::Amx(a) => asm_x86_amx::emit_amx_asm(asm, resolve_gpr, resolve_vec, a),
    }
}

fn emit_map_bytes(enc: &mut Encoder, map: OpcodeMap) {
    match map {
        OpcodeMap::M0F => enc.emit_raw(&[0x0F]),
        OpcodeMap::M0F38 => enc.emit_raw(&[0x0F, 0x38]),
        OpcodeMap::M0F3A => enc.emit_raw(&[0x0F, 0x3A]),
    }
}

// =============================================================================
// Encoding Verification Tests (Bit-Exact Against `clang` + `objdump`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::Assembler;

    fn encode_one(stmt: &str) -> Vec<u8> {
        let mut split = stmt.len();
        for (i, ch) in stmt.char_indices() {
            if ch.is_whitespace() {
                split = i;
                break;
            }
        }
        let mnem = stmt[..split].to_ascii_lowercase();
        let rest = stmt[split..].trim();
        let raw_ops: Vec<&str> = if rest.is_empty() {
            Vec::new()
        } else {
            rest.split(',').map(str::trim).collect()
        };
        let inst = try_parse_ext_statement(
            &mnem,
            None,
            &raw_ops,
            AsmPrefixes::default(),
            false,
            &[],
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("parse `{stmt}` failed: {e}"))
        .unwrap_or_else(|| panic!("`{stmt}` was not recognized by ext parser"));
        let mut asm = Assembler::new();
        let mut rg = |r: AsmRegRef| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            AsmRegRef::Op(_) => unreachable!(),
        };
        let mut rv = |v: AsmVecRegRef| match v {
            AsmVecRegRef::Fixed(vr) => Ok(vr),
            AsmVecRegRef::Op(_) => unreachable!(),
        };
        emit_ext_asm(&mut asm, &mut rg, &mut rv, &inst)
            .unwrap_or_else(|e| panic!("emit `{stmt}` failed: {e}"));
        asm.encoder().bytes().to_vec()
    }

    #[test]
    fn encodings_match_clang_reference_sse_avx2_gather() {
        let cases: &[(&str, &[u8])] = &[
            ("comiss xmm5, xmm13", &[0x41, 0x0f, 0x2f, 0xed]),
            ("comisd xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x2f, 0xed]),
            ("cvtss2si r11d, xmm13", &[0xf3, 0x45, 0x0f, 0x2d, 0xdd]),
            ("cvtss2si r11, xmm13", &[0xf3, 0x4d, 0x0f, 0x2d, 0xdd]),
            ("cvttss2si r11d, xmm13", &[0xf3, 0x45, 0x0f, 0x2c, 0xdd]),
            ("cvttss2si r11, xmm13", &[0xf3, 0x4d, 0x0f, 0x2c, 0xdd]),
            ("cvtsd2si r11d, xmm13", &[0xf2, 0x45, 0x0f, 0x2d, 0xdd]),
            ("cvtsd2si r11, xmm13", &[0xf2, 0x4d, 0x0f, 0x2d, 0xdd]),
            ("cvttsd2si r11d, xmm13", &[0xf2, 0x45, 0x0f, 0x2c, 0xdd]),
            ("cvttsd2si r11, xmm13", &[0xf2, 0x4d, 0x0f, 0x2c, 0xdd]),
            ("cvtpd2dq xmm5, xmm13", &[0xf2, 0x41, 0x0f, 0xe6, 0xed]),
            ("cvttpd2dq xmm5, xmm13", &[0x66, 0x41, 0x0f, 0xe6, 0xed]),
            ("cvttps2dq xmm5, xmm13", &[0xf3, 0x41, 0x0f, 0x5b, 0xed]),
            ("cvtsd2ss xmm5, xmm13", &[0xf2, 0x41, 0x0f, 0x5a, 0xed]),
            ("vcvtpd2dq xmm5, ymm13", &[0xc4, 0xc1, 0x7f, 0xe6, 0xed]),
            ("vcvttpd2dq xmm5, ymm13", &[0xc4, 0xc1, 0x7d, 0xe6, 0xed]),
            ("vcvttps2dq ymm5, ymm13", &[0xc4, 0xc1, 0x7e, 0x5b, 0xed]),
            ("rcpss xmm5, xmm13", &[0xf3, 0x41, 0x0f, 0x53, 0xed]),
            ("rcpps xmm5, xmm13", &[0x41, 0x0f, 0x53, 0xed]),
            ("vrcpps ymm5, ymm13", &[0xc4, 0xc1, 0x7c, 0x53, 0xed]),
            ("rsqrtss xmm5, xmm13", &[0xf3, 0x41, 0x0f, 0x52, 0xed]),
            ("rsqrtps xmm5, xmm13", &[0x41, 0x0f, 0x52, 0xed]),
            ("vrsqrtps ymm5, ymm13", &[0xc4, 0xc1, 0x7c, 0x52, 0xed]),
            ("minpd xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x5d, 0xed]),
            ("maxpd xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x5f, 0xed]),
            ("vminpd ymm5, ymm11, ymm13", &[0xc4, 0xc1, 0x25, 0x5d, 0xed]),
            ("vmaxpd ymm5, ymm11, ymm13", &[0xc4, 0xc1, 0x25, 0x5f, 0xed]),
            ("cmpss xmm5, xmm13, 3", &[0xf3, 0x41, 0x0f, 0xc2, 0xed, 0x03]),
            ("cmpsd xmm5, xmm13, 5", &[0xf2, 0x41, 0x0f, 0xc2, 0xed, 0x05]),
            ("cmppd xmm5, xmm13, 7", &[0x66, 0x41, 0x0f, 0xc2, 0xed, 0x07]),
            ("vcmppd ymm5, ymm11, ymm13, 11", &[0xc4, 0xc1, 0x25, 0xc2, 0xed, 0x0b]),
            ("vcmpps ymm5, ymm11, ymm13, 13", &[0xc4, 0xc1, 0x24, 0xc2, 0xed, 0x0d]),
            ("dppd xmm5, xmm13, 0x31", &[0x66, 0x41, 0x0f, 0x3a, 0x41, 0xed, 0x31]),
            ("dpps xmm5, xmm13, 0xf1", &[0x66, 0x41, 0x0f, 0x3a, 0x40, 0xed, 0xf1]),
            ("vdpps ymm5, ymm11, ymm13, 0xf1", &[0xc4, 0xc3, 0x25, 0x40, 0xed, 0xf1]),
            ("insertps xmm5, xmm13, 0x21", &[0x66, 0x41, 0x0f, 0x3a, 0x21, 0xed, 0x21]),
            ("mpsadbw xmm5, xmm13, 5", &[0x66, 0x41, 0x0f, 0x3a, 0x42, 0xed, 0x05]),
            ("vmpsadbw ymm5, ymm11, ymm13, 5", &[0xc4, 0xc3, 0x25, 0x42, 0xed, 0x05]),
            ("ptest xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0x17, 0xed]),
            ("vptest ymm5, ymm13", &[0xc4, 0xc2, 0x7d, 0x17, 0xed]),
            ("vtestps xmm5, xmm13", &[0xc4, 0xc2, 0x79, 0x0e, 0xed]),
            ("vtestps ymm5, ymm13", &[0xc4, 0xc2, 0x7d, 0x0e, 0xed]),
            ("vtestpd xmm5, xmm13", &[0xc4, 0xc2, 0x79, 0x0f, 0xed]),
            ("vtestpd ymm5, ymm13", &[0xc4, 0xc2, 0x7d, 0x0f, 0xed]),
            ("roundps xmm5, xmm13, 2", &[0x66, 0x41, 0x0f, 0x3a, 0x08, 0xed, 0x02]),
            ("roundpd xmm5, xmm13, 2", &[0x66, 0x41, 0x0f, 0x3a, 0x09, 0xed, 0x02]),
            ("roundss xmm5, xmm13, 2", &[0x66, 0x41, 0x0f, 0x3a, 0x0a, 0xed, 0x02]),
            ("roundsd xmm5, xmm13, 2", &[0x66, 0x41, 0x0f, 0x3a, 0x0b, 0xed, 0x02]),
            ("vroundps ymm5, ymm13, 2", &[0xc4, 0xc3, 0x7d, 0x08, 0xed, 0x02]),
            ("vroundpd ymm5, ymm13, 2", &[0xc4, 0xc3, 0x7d, 0x09, 0xed, 0x02]),
            ("vpermilps xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0x0c, 0xed]),
            ("vpermilps ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x0c, 0xed]),
            ("vpermilpd xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0x0d, 0xed]),
            ("vpermilpd ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x0d, 0xed]),
            ("pavgb xmm5, xmm13", &[0x66, 0x41, 0x0f, 0xe0, 0xed]),
            ("pavgw xmm5, xmm13", &[0x66, 0x41, 0x0f, 0xe3, 0xed]),
            ("vpavgb ymm5, ymm11, ymm13", &[0xc4, 0xc1, 0x25, 0xe0, 0xed]),
            ("vpavgw ymm5, ymm11, ymm13", &[0xc4, 0xc1, 0x25, 0xe3, 0xed]),
            ("psignb xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0x08, 0xed]),
            ("psignw xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0x09, 0xed]),
            ("psignd xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0x0a, 0xed]),
            ("vpsignb ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x08, 0xed]),
            ("vpsignw ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x09, 0xed]),
            ("vpsignd ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x0a, 0xed]),
            ("vpsllw ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xf1, 0xed]),
            ("vpslld ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xf2, 0xed]),
            ("vpsllq ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xf3, 0xed]),
            ("vpsrlw ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xd1, 0xed]),
            ("vpsrld ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xd2, 0xed]),
            ("vpsrlq ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xd3, 0xed]),
            ("vpsraw ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xe1, 0xed]),
            ("vpsrad ymm5, ymm11, xmm13", &[0xc4, 0xc1, 0x25, 0xe2, 0xed]),
            ("vpsllvd xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0x47, 0xed]),
            ("vpsllvd ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x47, 0xed]),
            ("vpsllvq xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0xa1, 0x47, 0xed]),
            ("vpsllvq ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0xa5, 0x47, 0xed]),
            ("vpsrlvd xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0x45, 0xed]),
            ("vpsrlvd ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x45, 0xed]),
            ("vpsrlvq xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0xa1, 0x45, 0xed]),
            ("vpsrlvq ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0xa5, 0x45, 0xed]),
            ("vpsravd xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0x46, 0xed]),
            ("vpsravd ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0x46, 0xed]),
            // AVX2 gathers (including rbp/r13 disp8=0 and r12 base)
            ("vpgatherdd xmm5, [r11 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x90, 0x2c, 0xa3]),
            ("vpgatherdd ymm5, [r11 + ymm12*8], ymm13", &[0xc4, 0x82, 0x15, 0x90, 0x2c, 0xe3]),
            ("vpgatherdq xmm5, [r11 + xmm12*2], xmm13", &[0xc4, 0x82, 0x91, 0x90, 0x2c, 0x63]),
            ("vpgatherdq ymm5, [r11 + xmm12*1], ymm13", &[0xc4, 0x82, 0x95, 0x90, 0x2c, 0x23]),
            ("vpgatherqd xmm5, [r11 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x91, 0x2c, 0xa3]),
            ("vpgatherqd xmm5, [r11 + ymm12*4], xmm13", &[0xc4, 0x82, 0x15, 0x91, 0x2c, 0xa3]),
            ("vpgatherqq xmm5, [r11 + xmm12*8], xmm13", &[0xc4, 0x82, 0x91, 0x91, 0x2c, 0xe3]),
            ("vpgatherqq ymm5, [r11 + ymm12*8], ymm13", &[0xc4, 0x82, 0x95, 0x91, 0x2c, 0xe3]),
            ("vgatherdps xmm5, [r11 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x92, 0x2c, 0xa3]),
            ("vgatherdps ymm5, [r11 + ymm12*4], ymm13", &[0xc4, 0x82, 0x15, 0x92, 0x2c, 0xa3]),
            ("vgatherdpd xmm5, [r11 + xmm12*8], xmm13", &[0xc4, 0x82, 0x91, 0x92, 0x2c, 0xe3]),
            ("vgatherdpd ymm5, [r11 + xmm12*8], ymm13", &[0xc4, 0x82, 0x95, 0x92, 0x2c, 0xe3]),
            ("vgatherqps xmm5, [r11 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x93, 0x2c, 0xa3]),
            ("vgatherqps xmm5, [r11 + ymm12*4], xmm13", &[0xc4, 0x82, 0x15, 0x93, 0x2c, 0xa3]),
            ("vgatherqpd xmm5, [r11 + xmm12*8], xmm13", &[0xc4, 0x82, 0x91, 0x93, 0x2c, 0xe3]),
            ("vgatherqpd ymm5, [r11 + ymm12*8], ymm13", &[0xc4, 0x82, 0x95, 0x93, 0x2c, 0xe3]),
            ("vpgatherdd xmm5, [rbp + xmm12*4], xmm13", &[0xc4, 0xa2, 0x11, 0x90, 0x6c, 0xa5, 0x00]),
            ("vpgatherdd xmm5, [r13 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x90, 0x6c, 0xa5, 0x00]),
            ("vpgatherdd xmm5, [r12 + xmm12*4], xmm13", &[0xc4, 0x82, 0x11, 0x90, 0x2c, 0xa4]),
        ];
        for (stmt, expected) in cases {
            assert_eq!(
                encode_one(stmt).as_slice(),
                *expected,
                "encoding mismatch for `{stmt}`"
            );
        }
    }

    #[test]
    fn encodings_match_clang_reference_crypto_neconvert_sys() {
        let cases: &[(&str, &[u8])] = &[
            // AVX-NE-CONVERT (VEX)
            ("vbcstnebf162ps xmm5, word ptr [r11]", &[0xc4, 0xc2, 0x7a, 0xb1, 0x2b]),
            ("vbcstnebf162ps ymm5, word ptr [r11]", &[0xc4, 0xc2, 0x7e, 0xb1, 0x2b]),
            ("vbcstnesh2ps xmm5, word ptr [r11]", &[0xc4, 0xc2, 0x79, 0xb1, 0x2b]),
            ("vbcstnesh2ps ymm5, word ptr [r11]", &[0xc4, 0xc2, 0x7d, 0xb1, 0x2b]),
            ("vcvtneebf162ps xmm5, [r11]", &[0xc4, 0xc2, 0x7a, 0xb0, 0x2b]),
            ("vcvtneebf162ps ymm5, [r11]", &[0xc4, 0xc2, 0x7e, 0xb0, 0x2b]),
            ("vcvtneeph2ps xmm5, [r11]", &[0xc4, 0xc2, 0x79, 0xb0, 0x2b]),
            ("vcvtneeph2ps ymm5, [r11]", &[0xc4, 0xc2, 0x7d, 0xb0, 0x2b]),
            ("vcvtneobf162ps xmm5, [r11]", &[0xc4, 0xc2, 0x7b, 0xb0, 0x2b]),
            ("vcvtneobf162ps ymm5, [r11]", &[0xc4, 0xc2, 0x7f, 0xb0, 0x2b]),
            ("vcvtneoph2ps xmm5, [r11]", &[0xc4, 0xc2, 0x78, 0xb0, 0x2b]),
            ("vcvtneoph2ps ymm5, [r11]", &[0xc4, 0xc2, 0x7c, 0xb0, 0x2b]),
            ("vcvtneps2bf16 xmm5, xmm13", &[0xc4, 0xc2, 0x7a, 0x72, 0xed]),
            ("vcvtneps2bf16 xmm5, ymm13", &[0xc4, 0xc2, 0x7e, 0x72, 0xed]),
            // AES / VAES / GFNI / EVEX-512
            ("aesenc xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0xdc, 0xed]),
            ("aesenclast xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0xdd, 0xed]),
            ("aesdec xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0xde, 0xed]),
            ("aesdeclast xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0xdf, 0xed]),
            ("aesimc xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x38, 0xdb, 0xed]),
            ("aeskeygenassist xmm5, xmm13, 7", &[0x66, 0x41, 0x0f, 0x3a, 0xdf, 0xed, 0x07]),
            ("vaesenc ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0xdc, 0xed]),
            ("vaesenclast ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0xdd, 0xed]),
            ("vaesdec ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0xde, 0xed]),
            ("vaesdeclast ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0xdf, 0xed]),
            ("vaesenc zmm5, zmm11, zmm13", &[0x62, 0xd2, 0x25, 0x48, 0xdc, 0xed]),
            ("vaesenclast zmm5, zmm11, zmm13", &[0x62, 0xd2, 0x25, 0x48, 0xdd, 0xed]),
            ("vaesdec zmm5, zmm11, zmm13", &[0x62, 0xd2, 0x25, 0x48, 0xde, 0xed]),
            ("vaesdeclast zmm5, zmm11, zmm13", &[0x62, 0xd2, 0x25, 0x48, 0xdf, 0xed]),
            ("vgf2p8mulb xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0xcf, 0xed]),
            ("vgf2p8mulb ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x25, 0xcf, 0xed]),
            ("vgf2p8mulb zmm5, zmm11, zmm13", &[0x62, 0xd2, 0x25, 0x48, 0xcf, 0xed]),
            ("vgf2p8affineqb xmm5, xmm11, xmm13, 0x5a", &[0xc4, 0xc3, 0xa1, 0xce, 0xed, 0x5a]),
            ("vgf2p8affineqb ymm5, ymm11, ymm13, 0x5a", &[0xc4, 0xc3, 0xa5, 0xce, 0xed, 0x5a]),
            ("vgf2p8affineqb zmm5, zmm11, zmm13, 0x5a", &[0x62, 0xd3, 0xa5, 0x48, 0xce, 0xed, 0x5a]),
            ("vgf2p8affineinvqb xmm5, xmm11, xmm13, 0x5a", &[0xc4, 0xc3, 0xa1, 0xcf, 0xed, 0x5a]),
            ("vgf2p8affineinvqb ymm5, ymm11, ymm13, 0x5a", &[0xc4, 0xc3, 0xa5, 0xcf, 0xed, 0x5a]),
            ("vgf2p8affineinvqb zmm5, zmm11, zmm13, 0x5a", &[0x62, 0xd3, 0xa5, 0x48, 0xcf, 0xed, 0x5a]),
            // SHA-512 / SM3 / SM4
            ("vsha512msg1 ymm5, xmm13", &[0xc4, 0xc2, 0x7f, 0xcc, 0xed]),
            ("vsha512msg2 ymm5, ymm13", &[0xc4, 0xc2, 0x7f, 0xcd, 0xed]),
            ("vsha512rnds2 ymm5, ymm11, xmm13", &[0xc4, 0xc2, 0x27, 0xcb, 0xed]),
            ("vsm3msg1 xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x20, 0xda, 0xed]),
            ("vsm3msg2 xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x21, 0xda, 0xed]),
            ("vsm3rnds2 xmm5, xmm11, xmm13, 0x25", &[0xc4, 0xc3, 0x21, 0xde, 0xed, 0x25]),
            ("vsm4key4 xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x22, 0xda, 0xed]),
            ("vsm4key4 ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x26, 0xda, 0xed]),
            ("vsm4rnds4 xmm5, xmm11, xmm13", &[0xc4, 0xc2, 0x23, 0xda, 0xed]),
            ("vsm4rnds4 ymm5, ymm11, ymm13", &[0xc4, 0xc2, 0x27, 0xda, 0xed]),
            // Key Locker
            ("loadiwkey xmm5, xmm13", &[0xf3, 0x41, 0x0f, 0x38, 0xdc, 0xed]),
            ("encodekey128 r11d, r12d", &[0xf3, 0x45, 0x0f, 0x38, 0xfa, 0xdc]),
            ("encodekey256 r11d, r12d", &[0xf3, 0x45, 0x0f, 0x38, 0xfb, 0xdc]),
            ("aesenc128kl xmm5, [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xdc, 0x2b]),
            ("aesdec128kl xmm5, [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xdd, 0x2b]),
            ("aesenc256kl xmm5, [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xde, 0x2b]),
            ("aesdec256kl xmm5, [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xdf, 0x2b]),
            ("aesencwide128kl [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xd8, 0x03]),
            ("aesdecwide128kl [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xd8, 0x0b]),
            ("aesencwide256kl [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xd8, 0x13]),
            ("aesdecwide256kl [r11]", &[0xf3, 0x41, 0x0f, 0x38, 0xd8, 0x1b]),
            // SSE4a / SSE4.2 / maskmovdqu
            ("extrq xmm5, xmm13", &[0x66, 0x41, 0x0f, 0x79, 0xed]),
            ("extrq xmm5, 7, 3", &[0x66, 0x0f, 0x78, 0xc5, 0x07, 0x03]),
            ("insertq xmm5, xmm13", &[0xf2, 0x41, 0x0f, 0x79, 0xed]),
            ("insertq xmm5, xmm13, 7, 3", &[0xf2, 0x41, 0x0f, 0x78, 0xed, 0x07, 0x03]),
            ("maskmovdqu xmm5, xmm13", &[0x66, 0x41, 0x0f, 0xf7, 0xed]),
            ("pcmpestri xmm5, xmm13, 0x18", &[0x66, 0x41, 0x0f, 0x3a, 0x61, 0xed, 0x18]),
            ("pcmpestrm xmm5, xmm13, 0x18", &[0x66, 0x41, 0x0f, 0x3a, 0x60, 0xed, 0x18]),
            ("pcmpistri xmm5, xmm13, 0x18", &[0x66, 0x41, 0x0f, 0x3a, 0x63, 0xed, 0x18]),
            ("pcmpistrm xmm5, xmm13, 0x18", &[0x66, 0x41, 0x0f, 0x3a, 0x62, 0xed, 0x18]),
            // CRC32 / BMI / TBM / RDRAND / RDSEED / ADX / SETcc / RTM / XSAVE / FXSR / MOVRS
            ("crc32 r11d, r13b", &[0xf2, 0x45, 0x0f, 0x38, 0xf0, 0xdd]),
            ("crc32 r11d, r13w", &[0x66, 0xf2, 0x45, 0x0f, 0x38, 0xf1, 0xdd]),
            ("crc32 r11d, r13d", &[0xf2, 0x45, 0x0f, 0x38, 0xf1, 0xdd]),
            ("crc32 r11, r13", &[0xf2, 0x4d, 0x0f, 0x38, 0xf1, 0xdd]),
            ("crc32 eax, spl", &[0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc4]),
            ("bextr r11d, r12d, r13d", &[0xc4, 0x42, 0x10, 0xf7, 0xdc]),
            ("bextr r11, r12, r13", &[0xc4, 0x42, 0x90, 0xf7, 0xdc]),
            ("bzhi r11d, r12d, r13d", &[0xc4, 0x42, 0x10, 0xf5, 0xdc]),
            ("bzhi r11, r12, r13", &[0xc4, 0x42, 0x90, 0xf5, 0xdc]),
            ("pdep r11d, r12d, r13d", &[0xc4, 0x42, 0x1b, 0xf5, 0xdd]),
            ("pdep r11, r12, r13", &[0xc4, 0x42, 0x9b, 0xf5, 0xdd]),
            ("pext r11d, r12d, r13d", &[0xc4, 0x42, 0x1a, 0xf5, 0xdd]),
            ("pext r11, r12, r13", &[0xc4, 0x42, 0x9a, 0xf5, 0xdd]),
            ("bextr r11d, r12d, 0x12345678", &[0x8f, 0x4a, 0x78, 0x10, 0xdc, 0x78, 0x56, 0x34, 0x12]),
            ("bextr r11, r12, 0x12345678", &[0x8f, 0x4a, 0xf8, 0x10, 0xdc, 0x78, 0x56, 0x34, 0x12]),
            ("rdrand r11w", &[0x66, 0x41, 0x0f, 0xc7, 0xf3]),
            ("rdrand r11d", &[0x41, 0x0f, 0xc7, 0xf3]),
            ("rdrand r11", &[0x49, 0x0f, 0xc7, 0xf3]),
            ("rdseed r11w", &[0x66, 0x41, 0x0f, 0xc7, 0xfb]),
            ("rdseed r11d", &[0x41, 0x0f, 0xc7, 0xfb]),
            ("rdseed r11", &[0x49, 0x0f, 0xc7, 0xfb]),
            ("adc r11d, r12d", &[0x45, 0x11, 0xe3]),
            ("adc r11, r12", &[0x4d, 0x11, 0xe3]),
            ("sbb r11d, r12d", &[0x45, 0x19, 0xe3]),
            ("sbb r11, r12", &[0x4d, 0x19, 0xe3]),
            ("setb r11b", &[0x41, 0x0f, 0x92, 0xc3]),
            ("setae r11b", &[0x41, 0x0f, 0x93, 0xc3]),
            ("sete r11b", &[0x41, 0x0f, 0x94, 0xc3]),
            ("setne r11b", &[0x41, 0x0f, 0x95, 0xc3]),
            ("seta r11b", &[0x41, 0x0f, 0x97, 0xc3]),
            ("seto r11b", &[0x41, 0x0f, 0x90, 0xc3]),
            ("sets r11b", &[0x41, 0x0f, 0x98, 0xc3]),
            ("setp r11b", &[0x41, 0x0f, 0x9a, 0xc3]),
            ("setnp r11b", &[0x41, 0x0f, 0x9b, 0xc3]),
            ("movzx r11d, r11b", &[0x45, 0x0f, 0xb6, 0xdb]),
            ("ldmxcsr dword ptr [r11]", &[0x41, 0x0f, 0xae, 0x13]),
            ("stmxcsr dword ptr [r11]", &[0x41, 0x0f, 0xae, 0x1b]),
            ("clflush byte ptr [r11]", &[0x41, 0x0f, 0xae, 0x3b]),
            ("clflushopt byte ptr [r11]", &[0x66, 0x41, 0x0f, 0xae, 0x3b]),
            ("fxsave [r11]", &[0x41, 0x0f, 0xae, 0x03]),
            ("fxsave64 [r11]", &[0x49, 0x0f, 0xae, 0x03]),
            ("fxrstor [r11]", &[0x41, 0x0f, 0xae, 0x0b]),
            ("fxrstor64 [r11]", &[0x49, 0x0f, 0xae, 0x0b]),
            ("xsave [r11]", &[0x41, 0x0f, 0xae, 0x23]),
            ("xsave64 [r11]", &[0x49, 0x0f, 0xae, 0x23]),
            ("xsavec [r11]", &[0x41, 0x0f, 0xc7, 0x23]),
            ("xsavec64 [r11]", &[0x49, 0x0f, 0xc7, 0x23]),
            ("xsaveopt [r11]", &[0x41, 0x0f, 0xae, 0x33]),
            ("xsaveopt64 [r11]", &[0x49, 0x0f, 0xae, 0x33]),
            ("xsaves [r11]", &[0x41, 0x0f, 0xc7, 0x2b]),
            ("xsaves64 [r11]", &[0x49, 0x0f, 0xc7, 0x2b]),
            ("xrstor [r11]", &[0x41, 0x0f, 0xae, 0x2b]),
            ("xrstor64 [r11]", &[0x49, 0x0f, 0xae, 0x2b]),
            ("xrstors [r11]", &[0x41, 0x0f, 0xc7, 0x1b]),
            ("xrstors64 [r11]", &[0x49, 0x0f, 0xc7, 0x1b]),
            ("xsetbv", &[0x0f, 0x01, 0xd1]),
            ("vzeroall", &[0xc5, 0xfc, 0x77]),
            ("xbegin_next", &[0xc7, 0xf8, 0x00, 0x00, 0x00, 0x00]),
            ("xend", &[0x0f, 0x01, 0xd5]),
            ("xabort 7", &[0xc6, 0xf8, 0x07]),
            ("xtest", &[0x0f, 0x01, 0xd6]),
            ("movrs al, [rdi]", &[0x0f, 0x38, 0x8a, 0x07]),
            ("movrs ax, [rdi]", &[0x66, 0x0f, 0x38, 0x8b, 0x07]),
            ("movrs eax, [rdi]", &[0x0f, 0x38, 0x8b, 0x07]),
            ("movrs rax, [rdi]", &[0x48, 0x0f, 0x38, 0x8b, 0x07]),
            ("prefetchrst2 [rdi]", &[0x0f, 0x18, 0x27]),
        ];
        for (stmt, expected) in cases {
            assert_eq!(
                encode_one(stmt).as_slice(),
                *expected,
                "encoding mismatch for `{stmt}`"
            );
        }
    }

    #[test]
    fn regalloc_and_emit_verify_gather_pcmpestri_addcarry_rdrand_xbegin_kl() {
        use wz_ir::{
            AsmData, AsmOperandKind, AsmOptions, CallingConv, InstFlags, ModuleBuilder, Opcode,
            TargetSpec, TypeId,
        };
        use wz_target::{CpuFeatures, ObjectFormat, X86_64Features};

        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut feats = X86_64Features::x86_64_v4();
        feats.avx2 = true;
        target.features = CpuFeatures::X86_64(feats);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ext_e2e",
            vec![TypeId::V128_I32, TypeId::PTR, TypeId::I32, TypeId::I32, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.param(0);
            let p = fb.param(1);
            let a = fb.param(2);
            let b = fb.param(3);
            let cf = fb.param(4);

            // 1. AVX2 gather where the SAME SSA value `v` is passed as src, offsets, and mask.
            // `InOut` copies must guarantee 3 distinct physical vector registers!
            let g_tok = fb
                .inline_asm(
                    AsmData {
                        template: "vpgatherdd {0}, [{2} + {3}*4], {1}".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "xmm_reg".to_owned(),
                                in_value: v,
                                out_ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::InOut {
                                constraint: "xmm_reg".to_owned(),
                                in_value: v,
                                out_ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: p,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: v,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let g_out = fb.extract_result(g_tok, 0);

            // 2. SSE4.2 `pcmpestri` with implicit `eax`/`edx`/`ecx`.
            let pcmp_idx = fb
                .inline_asm(
                    AsmData {
                        template: "pcmpestri {1}, {2}, 0x18".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "ecx".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: g_out,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: v,
                            },
                            AsmOperandKind::In {
                                constraint: "eax".to_owned(),
                                value: a,
                            },
                            AsmOperandKind::In {
                                constraint: "edx".to_owned(),
                                value: b,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: false,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I32,
                )
                .unwrap();

            // 3. ADX `addcarry.32` multi-output token.
            let ac_tok = fb
                .inline_asm(
                    AsmData {
                        template:
                            "add {0:l}, -1; adc {1:e}, {2:e}; setc {0:l}; movzx {0:e}, {0:l}"
                                .to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: cf,
                                out_ty: TypeId::I8,
                            },
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: pcmp_idx,
                                out_ty: TypeId::I32,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: b,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: false,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let ac_sum = fb.extract_result(ac_tok, 1);

            // 4. RDRAND 32-bit multi-output token.
            let rr_tok = fb
                .inline_asm(
                    AsmData {
                        template: "xor {1:e}, {1:e}; rdrand {0:e}; setc {1:l}".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: false,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let rr_val = fb.extract_result(rr_tok, 0);

            // 5. RTM `xbegin`.
            let xb = fb
                .inline_asm(
                    AsmData {
                        template: "mov {0:e}, -1; xbegin_next".to_owned(),
                        operands: vec![AsmOperandKind::Out {
                            constraint: "eax".to_owned(),
                            ty: TypeId::I32,
                        }],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            preserves_flags: false,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I32,
                )
                .unwrap();

            let t0 = fb.binop(Opcode::Add, InstFlags::NONE, ac_sum, rr_val);
            let t1 = fb.binop(Opcode::Add, InstFlags::NONE, t0, xb);
            fb.ret(&[t1]);
            fb.finish();
        }

        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let mi = crate::isel::ModuleInfo::new(&module, vec![crate::enc::SymRef(0)], vec![], vec![], 1);
        let lowered = crate::isel::lower_function(&mi, func).expect("lower_function failed");
        let env = crate::regs::sysv64_env(feats, true);
        let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc failed");
        wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify failed");

        // Verify the gather instruction received 3 distinct vector registers!
        for (idx, min) in lowered.vcode.insts.iter().enumerate() {
            if let crate::vcode::MKind::InlineAsm(data) = &min.kind {
                for ai in &data.insts {
                    if let crate::vcode::AsmInst::Ext(ExtAsmInst::VexGather {
                        dst: AsmVecRegRef::Op(d_i),
                        vindex: AsmVecRegRef::Op(v_i),
                        mask: AsmVecRegRef::Op(m_i),
                        ..
                    }) = ai
                    {
                        let allocs = alloc.inst_allocs(wz_regalloc::Inst(idx as u32));
                        let rd = crate::regs::vec_reg_of(allocs[*d_i as usize]).unwrap().0;
                        let rv = crate::regs::vec_reg_of(allocs[*v_i as usize]).unwrap().0;
                        let rm = crate::regs::vec_reg_of(allocs[*m_i as usize]).unwrap().0;
                        assert_ne!(rd, rv, "gather dst == vindex violates x86 ISA (#UD)");
                        assert_ne!(rd, rm, "gather dst == mask violates x86 ISA (#UD)");
                        assert_ne!(rv, rm, "gather vindex == mask violates x86 ISA (#UD)");
                    }
                }
            }
        }

        let frame = crate::frame::FrameLayout::compute(
            lowered.abi,
            &func.slots,
            &alloc.spill_slots,
            alloc.clobbered_callee_saved,
            lowered.has_calls,
            lowered.max_out_stack,
            lowered.force_fp,
            false,
        );
        let cfg = crate::emit::EmitConfig {
            format: ObjectFormat::Elf,
            pic: true,
            features: feats,
            patchable_min_prefix: 0,
            chkstk_sym: None,
            returns_wide_avx: lowered.returns_wide_avx,
            emit_debug: false,
            opt_size: false,
            external_const_pool: false,
        };
        let emitted = crate::emit::emit_function(&lowered.vcode, &alloc, &frame, &cfg)
            .expect("emit_function failed");
        assert!(!emitted.bytes.is_empty());
    }
}
