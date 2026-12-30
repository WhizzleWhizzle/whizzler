//! Extended AArch64 NEON/FP/FP16/Complex/Fixed-Point/Dot/MMLA inline-asm parser
//! and ARMv8 instruction encoder emitting [`A64Inst::RawWord`].
//!
//! Handles fixed physical register operands (`v0..v30`, `b/h/s/d/q0..30`,
//! `w/x0..30`, `xzr`/`wzr`, `sp`) and compile-time immediate operands (`#imm`
//! or `{N}` `AsmOperandKind::Const` slots).

use crate::CodegenError;
use crate::enc::A64Inst;
use crate::vcode::AsmStep;

use super::asm::{ArgSlot, parse_imm};
use super::asm_neon_ldst;

/// Extended vector arrangement including `.1d` and `.2h` (for `fmlal`/`ld1`/`st1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExtVArr {
    B8,
    B16,
    H2,
    H4,
    H8,
    S2,
    S4,
    D1,
    D2,
}

impl ExtVArr {
    pub(super) fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "8b" => Some(Self::B8),
            "16b" => Some(Self::B16),
            "2h" => Some(Self::H2),
            "4h" => Some(Self::H4),
            "8h" => Some(Self::H8),
            "2s" => Some(Self::S2),
            "4s" => Some(Self::S4),
            "1d" => Some(Self::D1),
            "2d" => Some(Self::D2),
            _ => None,
        }
    }

    pub(super) const fn is_q(self) -> bool {
        matches!(self, Self::B16 | Self::H8 | Self::S4 | Self::D2)
    }

    /// Element size log2: B=0, H=1, S=2, D=3.
    pub(super) const fn size_code(self) -> u32 {
        match self {
            Self::B8 | Self::B16 => 0,
            Self::H2 | Self::H4 | Self::H8 => 1,
            Self::S2 | Self::S4 => 2,
            Self::D1 | Self::D2 => 3,
        }
    }

    pub(super) const fn elem_bits(self) -> u8 {
        8u8 << self.size_code()
    }
}

/// Scalar SIMD register width (`b`/`h`/`s`/`d`/`q`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarVSize {
    B,
    H,
    S,
    D,
    Q,
}

impl ScalarVSize {
    pub(super) const fn size_code(self) -> Option<u32> {
        match self {
            Self::B => Some(0),
            Self::H => Some(1),
            Self::S => Some(2),
            Self::D => Some(3),
            Self::Q => None,
        }
    }

    pub(super) const fn elem_bits(self) -> Option<u8> {
        match self {
            Self::B => Some(8),
            Self::H => Some(16),
            Self::S => Some(32),
            Self::D => Some(64),
            Self::Q => None,
        }
    }
}

/// Parses a fixed vector register with arrangement suffix, e.g. `v5.16b`.
pub(super) fn parse_vreg_arr(tok: &str) -> Option<(u8, ExtVArr)> {
    let t = tok.trim();
    let (base, arr_s) = t.split_once('.')?;
    let low = base.to_ascii_lowercase();
    let num_s = low.strip_prefix('v')?;
    let reg: u8 = num_s.parse().ok()?;
    if reg > 31 {
        return None;
    }
    Some((reg, ExtVArr::parse(arr_s)?))
}

/// Parses a fixed scalar SIMD/FP register without arrangement suffix, e.g. `h5`, `s13`, `d29`.
pub(super) fn parse_scalar_vreg(tok: &str) -> Option<(u8, ScalarVSize)> {
    let low = tok.trim().to_ascii_lowercase();
    if low.contains('.') || low.contains('[') {
        return None;
    }
    let (sz, rest) = match low.as_bytes().first()? {
        b'b' => (ScalarVSize::B, &low[1..]),
        b'h' => (ScalarVSize::H, &low[1..]),
        b's' => (ScalarVSize::S, &low[1..]),
        b'd' => (ScalarVSize::D, &low[1..]),
        b'q' => (ScalarVSize::Q, &low[1..]),
        _ => return None,
    };
    let reg: u8 = rest.parse().ok()?;
    (reg <= 31).then_some((reg, sz))
}

/// Parses a fixed GPR (`w0..w30`, `x0..x30`, `wzr`, `xzr`, `sp`). Returns `(reg, is_x)`.
pub(super) fn parse_fixed_gpr(tok: &str) -> Option<(u8, bool)> {
    let low = tok.trim().to_ascii_lowercase();
    match low.as_str() {
        "xzr" | "sp" => return Some((31, true)),
        "wzr" | "wsp" => return Some((31, false)),
        _ => {}
    }
    let (is_x, rest) = match low.as_bytes().first()? {
        b'x' => (true, &low[1..]),
        b'w' => (false, &low[1..]),
        _ => return None,
    };
    let reg: u8 = rest.parse().ok()?;
    (reg <= 30).then_some((reg, is_x))
}

/// Parses a constant immediate from `#imm` or `{N}` const slot.
pub(super) fn parse_const_imm(tok: &str, slots: &[ArgSlot]) -> Result<i128, CodegenError> {
    parse_imm(tok, slots)
}

#[inline]
pub(super) const fn raw_step(word: u32) -> Result<AsmStep, CodegenError> {
    Ok(AsmStep::Raw(A64Inst::RawWord(word)))
}

#[inline]
const fn enc_rd_rn_rm(base: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    base | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}

#[inline]
const fn enc_rd_rn(base: u32, rd: u8, rn: u8) -> u32 {
    base | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}

/// Top-level hook invoked by `asm::parse_statement` when the base parser did
/// not recognize an instruction or operand shape.
pub(super) fn try_parse_ext(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Option<Result<AsmStep, CodegenError>> {
    if let Some(res) = asm_neon_ldst::try_parse_ldst_or_sys(mnemonic, ops, slots) {
        return Some(res);
    }
    if let Some(res) = try_parse_int_neon(mnemonic, ops, slots) {
        return Some(res);
    }
    if let Some(res) = try_parse_fp_neon(mnemonic, ops, slots) {
        return Some(res);
    }
    None
}

// ------------------------------------------------------------------ Integer NEON

/// Encodes Advanced SIMD 3-same integer vector (`Q` at bit 30, `U` at bit 29, `size` at 23:22, `opcode` at 15:11).
#[inline]
const fn enc_int_3same_vec(u: u32, opcode: u32, arr: ExtVArr, rd: u8, rn: u8, rm: u8) -> u32 {
    let q = arr.is_q() as u32;
    let base = 0x0e20_0400 | (q << 30) | (u << 29) | (arr.size_code() << 22) | (opcode << 11);
    enc_rd_rn_rm(base, rd, rn, rm)
}

/// Encodes Advanced SIMD 3-same integer scalar (`01U11110_size_1_Rm_opcode_1_Rn_Rd`).
#[inline]
const fn enc_int_3same_scalar(u: u32, opcode: u32, sz: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    let base = 0x5e20_0400 | (u << 29) | (sz << 22) | (opcode << 11);
    enc_rd_rn_rm(base, rd, rn, rm)
}

/// Encodes Advanced SIMD 2-reg misc integer vector (`0QU01110_size_10000_opcode_10_Rn_Rd`).
#[inline]
const fn enc_int_2reg_vec(u: u32, opcode: u32, arr: ExtVArr, rd: u8, rn: u8) -> u32 {
    let q = arr.is_q() as u32;
    let base = 0x0e20_0800 | (q << 30) | (u << 29) | (arr.size_code() << 22) | (opcode << 12);
    enc_rd_rn(base, rd, rn)
}

/// Encodes Advanced SIMD 2-reg misc integer scalar (`01U11110_size_10000_opcode_10_Rn_Rd`).
#[inline]
const fn enc_int_2reg_scalar(u: u32, opcode: u32, sz: u32, rd: u8, rn: u8) -> u32 {
    let base = 0x5e20_0800 | (u << 29) | (sz << 22) | (opcode << 12);
    enc_rd_rn(base, rd, rn)
}

/// Encodes shift-left `immh:immb` for element width `elem_bits` (`8|16|32|64`) and shift `0..elem_bits`.
fn encode_shl_immhb(elem_bits: u8, shift: i128) -> Option<u32> {
    if shift < 0 || shift >= i128::from(elem_bits) {
        return None;
    }
    Some(u32::from(elem_bits) + shift as u32)
}

/// Encodes shift-right `immh:immb` for narrow/right shift width `dst_bits` (`8|16|32|64`) and shift `1..=dst_bits`.
fn encode_shr_immhb(dst_bits: u8, shift: i128) -> Option<u32> {
    if shift < 1 || shift > i128::from(dst_bits) {
        return None;
    }
    Some(u32::from(dst_bits) * 2 - shift as u32)
}

fn try_parse_int_neon(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Option<Result<AsmStep, CodegenError>> {
    // 3-same integer vector & scalar ops
    if ops.len() == 3 {
        let int3 = match mnemonic {
            "shadd" => Some((0u32, 0b00000u32, false, false)),
            "uhadd" => Some((1, 0b00000, false, false)),
            "sqadd" => Some((0, 0b00001, true, true)),
            "uqadd" => Some((1, 0b00001, true, true)),
            "srhadd" => Some((0, 0b00010, false, false)),
            "urhadd" => Some((1, 0b00010, false, false)),
            "shsub" => Some((0, 0b00100, false, false)),
            "uhsub" => Some((1, 0b00100, false, false)),
            "sqsub" => Some((0, 0b00101, true, true)),
            "uqsub" => Some((1, 0b00101, true, true)),
            "sshl" => Some((0, 0b01000, true, true)),
            "ushl" => Some((1, 0b01000, true, true)),
            "sqshl" => Some((0, 0b01001, true, true)),
            "uqshl" => Some((1, 0b01001, true, true)),
            "srshl" => Some((0, 0b01010, true, true)),
            "urshl" => Some((1, 0b01010, true, true)),
            "sqrshl" => Some((0, 0b01011, true, true)),
            "uqrshl" => Some((1, 0b01011, true, true)),
            "sabd" => Some((0, 0b01110, false, false)),
            "uabd" => Some((1, 0b01110, false, false)),
            "sqdmulh" => Some((0, 0b10110, true, false)),
            "sqrdmulh" => Some((1, 0b10110, true, false)),
            "pmul" => Some((1, 0b10011, false, false)),
            "addp" => Some((0, 0b10111, false, true)),
            "smaxp" => Some((0, 0b10100, false, false)),
            "umaxp" => Some((1, 0b10100, false, false)),
            "sminp" => Some((0, 0b10101, false, false)),
            "uminp" => Some((1, 0b10101, false, false)),
            _ => None,
        };
        if let Some((u, opcode, allow_scalar, allow_d)) = int3 {
            if let (Some((rd, a0)), Some((rn, a1)), Some((rm, a2))) = (
                parse_vreg_arr(ops[0]),
                parse_vreg_arr(ops[1]),
                parse_vreg_arr(ops[2]),
            ) {
                if a0 != a1 || a0 != a2 {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` mismatched vector arrangements"
                    ))));
                }
                if mnemonic == "pmul" && !matches!(a0, ExtVArr::B8 | ExtVArr::B16) {
                    return Some(Err(CodegenError::unsupported(
                        "inline asm `pmul` requires .8b or .16b",
                    )));
                }
                if matches!(mnemonic, "sqdmulh" | "sqrdmulh")
                    && !matches!(a0, ExtVArr::H4 | ExtVArr::H8 | ExtVArr::S2 | ExtVArr::S4)
                {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` requires .4h/.8h/.2s/.4s"
                    ))));
                }
                if !allow_d && matches!(a0, ExtVArr::D1 | ExtVArr::D2) {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` does not support 64-bit elements"
                    ))));
                }
                if matches!(a0, ExtVArr::H2 | ExtVArr::D1) {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` unsupported arrangement"
                    ))));
                }
                return Some(raw_step(enc_int_3same_vec(u, opcode, a0, rd, rn, rm)));
            }
            if allow_scalar
                && let (Some((rd, s0)), Some((rn, s1)), Some((rm, s2))) = (
                    parse_scalar_vreg(ops[0]),
                    parse_scalar_vreg(ops[1]),
                    parse_scalar_vreg(ops[2]),
                )
            {
                if s0 != s1 || s0 != s2 {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm scalar `{mnemonic}` mismatched register widths"
                    ))));
                }
                if matches!(mnemonic, "sshl" | "ushl" | "srshl" | "urshl")
                    && s0 != ScalarVSize::D
                {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm scalar `{mnemonic}` requires `d` registers"
                    ))));
                }
                if matches!(mnemonic, "sqdmulh" | "sqrdmulh")
                    && !matches!(s0, ScalarVSize::H | ScalarVSize::S)
                {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm scalar `{mnemonic}` requires `h` or `s` registers"
                    ))));
                }
                if let Some(sz) = s0.size_code() {
                    return Some(raw_step(enc_int_3same_scalar(u, opcode, sz, rd, rn, rm)));
                }
            }
        }
    }

    // SQRDMLAH / SQRDMLSH (Advanced SIMD 3-same-extra: `0Q101110_size_0_Rm_1000_01/11_Rn_Rd`)
    if matches!(mnemonic, "sqrdmlah" | "sqrdmlsh")
        && ops.len() == 3
        && let (Some((rd, a0)), Some((rn, a1)), Some((rm, a2))) = (
            parse_vreg_arr(ops[0]),
            parse_vreg_arr(ops[1]),
            parse_vreg_arr(ops[2]),
        )
    {
        if a0 != a1
            || a0 != a2
            || !matches!(a0, ExtVArr::H4 | ExtVArr::H8 | ExtVArr::S2 | ExtVArr::S4)
        {
            return Some(Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` requires .4h/.8h/.2s/.4s"
            ))));
        }
        let q = a0.is_q() as u32;
        let op_bit = if mnemonic == "sqrdmlsh" { 1u32 << 11 } else { 0 };
        let base = 0x2e00_8400 | (q << 30) | (a0.size_code() << 22) | op_bit;
        return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
    }

    // 3-different integer: raddhn, rsubhn, sqdmull (vec & scalar), pmull
    if ops.len() == 3 {
        match mnemonic {
            "raddhn" | "rsubhn" => {
                let (rd, da) = parse_vreg_arr(ops[0])?;
                let (rn, sa1) = parse_vreg_arr(ops[1])?;
                let (rm, sa2) = parse_vreg_arr(ops[2])?;
                if sa1 != sa2
                    || !matches!(
                        (da, sa1),
                        (ExtVArr::B8, ExtVArr::H8)
                            | (ExtVArr::H4, ExtVArr::S4)
                            | (ExtVArr::S2, ExtVArr::D2)
                    )
                {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` requires (8b,8h)/(4h,4s)/(2s,2d)"
                    ))));
                }
                let op_bits = if mnemonic == "raddhn" { 0x4000 } else { 0x6000 };
                let base = 0x2e20_0000 | (da.size_code() << 22) | op_bits;
                return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
            }
            "sqdmull" => {
                if let (Some((rd, da)), Some((rn, sa1)), Some((rm, sa2))) = (
                    parse_vreg_arr(ops[0]),
                    parse_vreg_arr(ops[1]),
                    parse_vreg_arr(ops[2]),
                ) {
                    if sa1 != sa2
                        || !matches!(
                            (da, sa1),
                            (ExtVArr::S4, ExtVArr::H4) | (ExtVArr::D2, ExtVArr::S2)
                        )
                    {
                        return Some(Err(CodegenError::unsupported(
                            "inline asm `sqdmull` requires (4s,4h) or (2d,2s)",
                        )));
                    }
                    let base = 0x0e20_d000 | (sa1.size_code() << 22);
                    return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
                }
                if let (Some((rd, s0)), Some((rn, s1)), Some((rm, s2))) = (
                    parse_scalar_vreg(ops[0]),
                    parse_scalar_vreg(ops[1]),
                    parse_scalar_vreg(ops[2]),
                ) {
                    if s1 != s2 || !matches!((s0, s1), (ScalarVSize::S, ScalarVSize::H) | (ScalarVSize::D, ScalarVSize::S)) {
                        return Some(Err(CodegenError::unsupported(
                            "inline asm scalar `sqdmull` requires (s,h,h) or (d,s,s)",
                        )));
                    }
                    let sz = s1.size_code().unwrap();
                    let base = 0x5e20_d000 | (sz << 22);
                    return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
                }
            }
            "pmull" => {
                // The 64-bit polynomial form is the only instruction here with
                // a 1Q destination. Keep it out of the regular lane-size table.
                if let Some((reg, arr)) = ops[0].trim().split_once('.')
                    && arr.eq_ignore_ascii_case("1q")
                {
                    let rd: u8 = reg.strip_prefix(['v', 'V'])?.parse().ok()?;
                    let (rn, sa1) = parse_vreg_arr(ops[1])?;
                    let (rm, sa2) = parse_vreg_arr(ops[2])?;
                    if rd > 31 || sa1 != ExtVArr::D1 || sa2 != ExtVArr::D1 {
                        return Some(Err(CodegenError::unsupported(
                            "inline asm `pmull` requires (1q, 1d, 1d)",
                        )));
                    }
                    return Some(raw_step(enc_rd_rn_rm(0x0ee0_e000, rd, rn, rm)));
                }
                let (rd, da) = parse_vreg_arr(ops[0])?;
                let (rn, sa1) = parse_vreg_arr(ops[1])?;
                let (rm, sa2) = parse_vreg_arr(ops[2])?;
                if da != ExtVArr::H8 || sa1 != ExtVArr::B8 || sa2 != ExtVArr::B8 {
                    return Some(Err(CodegenError::unsupported(
                        "inline asm `pmull` requires (8h, 8b, 8b)",
                    )));
                }
                return Some(raw_step(enc_rd_rn_rm(0x0e20_e000, rd, rn, rm)));
            }
            "pmull2" => {
                if let Some((reg, arr)) = ops[0].trim().split_once('.')
                    && arr.eq_ignore_ascii_case("1q")
                {
                    let rd: u8 = reg.strip_prefix(['v', 'V'])?.parse().ok()?;
                    let (rn, sa1) = parse_vreg_arr(ops[1])?;
                    let (rm, sa2) = parse_vreg_arr(ops[2])?;
                    if rd > 31 || sa1 != ExtVArr::D2 || sa2 != ExtVArr::D2 {
                        return Some(Err(CodegenError::unsupported(
                            "inline asm `pmull2` requires (1q, 2d, 2d)",
                        )));
                    }
                    return Some(raw_step(enc_rd_rn_rm(0x4ee0_e000, rd, rn, rm)));
                }
                let (rd, da) = parse_vreg_arr(ops[0])?;
                let (rn, sa1) = parse_vreg_arr(ops[1])?;
                let (rm, sa2) = parse_vreg_arr(ops[2])?;
                if da != ExtVArr::H8 || sa1 != ExtVArr::B16 || sa2 != ExtVArr::B16 {
                    return Some(Err(CodegenError::unsupported(
                        "inline asm `pmull2` requires (8h, 16b, 16b)",
                    )));
                }
                return Some(raw_step(enc_rd_rn_rm(0x4e20_e000, rd, rn, rm)));
            }
            _ => {}
        }
    }

    // 2-reg misc integer (vec & scalar): abs, sqabs, sqneg, suqadd, usqadd, cls, urecpe, ursqrte, sqxtn, uqxtn, sqxtun, saddlp, uaddlp, saddlv, uaddlv, addp (scalar)
    if ops.len() == 2 {
        match mnemonic {
            "abs" => {
                if let (Some((rd, ScalarVSize::D)), Some((rn, ScalarVSize::D))) =
                    (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
                {
                    return Some(raw_step(enc_int_2reg_scalar(0, 0b01011, 3, rd, rn)));
                }
            }
            "sqabs" | "sqneg" | "suqadd" | "usqadd" | "cls" | "urecpe" | "ursqrte" => {
                let (u, op, allow_scalar, allow_d) = match mnemonic {
                    "suqadd" => (0u32, 0b00011u32, true, true),
                    "usqadd" => (1, 0b00011, true, true),
                    "cls" => (0, 0b00100, false, false),
                    "sqabs" => (0, 0b00111, true, true),
                    "sqneg" => (1, 0b00111, true, true),
                    "urecpe" => (0, 0b11100, false, false),
                    "ursqrte" => (1, 0b11100, false, false),
                    _ => unreachable!(),
                };
                if let (Some((rd, a0)), Some((rn, a1))) =
                    (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
                {
                    if a0 != a1 {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` mismatched vector arrangements"
                        ))));
                    }
                    if matches!(mnemonic, "urecpe" | "ursqrte")
                        && !matches!(a0, ExtVArr::S2 | ExtVArr::S4)
                    {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` requires .2s or .4s"
                        ))));
                    }
                    if !allow_d && matches!(a0, ExtVArr::D1 | ExtVArr::D2) {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` does not support 64-bit elements"
                        ))));
                    }
                    if matches!(a0, ExtVArr::H2 | ExtVArr::D1) {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` unsupported arrangement"
                        ))));
                    }
                    let word = if matches!(mnemonic, "urecpe" | "ursqrte") {
                        let q = a0.is_q() as u32;
                        let base = 0x0ea1_c800 | (q << 30) | (u << 29);
                        enc_rd_rn(base, rd, rn)
                    } else {
                        enc_int_2reg_vec(u, op, a0, rd, rn)
                    };
                    return Some(raw_step(word));
                }
                if allow_scalar
                    && let (Some((rd, s0)), Some((rn, s1))) =
                        (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
                    && s0 == s1
                    && let Some(sz) = s0.size_code()
                {
                    return Some(raw_step(enc_int_2reg_scalar(u, op, sz, rd, rn)));
                }
            }
            "sqxtn" | "uqxtn" => {
                if let (Some((rd, s0)), Some((rn, s1))) =
                    (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
                {
                    let sz = match (s0, s1) {
                        (ScalarVSize::B, ScalarVSize::H) => 0u32,
                        (ScalarVSize::H, ScalarVSize::S) => 1,
                        (ScalarVSize::S, ScalarVSize::D) => 2,
                        _ => {
                            return Some(Err(CodegenError::unsupported(&format!(
                                "inline asm scalar `{mnemonic}` invalid register widths"
                            ))));
                        }
                    };
                    let u = if mnemonic == "uqxtn" { 1u32 } else { 0 };
                    let base = 0x5e21_4800 | (u << 29) | (sz << 22);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
            }
            "sqxtun" => {
                if let (Some((rd, da)), Some((rn, sa))) =
                    (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
                {
                    if !matches!(
                        (da, sa),
                        (ExtVArr::B8, ExtVArr::H8)
                            | (ExtVArr::H4, ExtVArr::S4)
                            | (ExtVArr::S2, ExtVArr::D2)
                    ) {
                        return Some(Err(CodegenError::unsupported(
                            "inline asm `sqxtun` requires (8b,8h)/(4h,4s)/(2s,2d)",
                        )));
                    }
                    let base = 0x2e21_2800 | (da.size_code() << 22);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
            }
            "saddlp" | "uaddlp" => {
                if let (Some((rd, da)), Some((rn, sa))) =
                    (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
                {
                    let ok = matches!(
                        (da, sa),
                        (ExtVArr::H4, ExtVArr::B8)
                            | (ExtVArr::H8, ExtVArr::B16)
                            | (ExtVArr::S2, ExtVArr::H4)
                            | (ExtVArr::S4, ExtVArr::H8)
                            | (ExtVArr::D1, ExtVArr::S2)
                            | (ExtVArr::D2, ExtVArr::S4)
                    );
                    if !ok {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` invalid arrangements"
                        ))));
                    }
                    let u = if mnemonic == "uaddlp" { 1u32 } else { 0 };
                    return Some(raw_step(enc_int_2reg_vec(u, 0b00010, sa, rd, rn)));
                }
            }
            "saddlv" | "uaddlv" => {
                if let (Some((rd, dst_s)), Some((rn, sa))) =
                    (parse_scalar_vreg(ops[0]), parse_vreg_arr(ops[1]))
                {
                    let ok = matches!(
                        (dst_s, sa),
                        (ScalarVSize::H, ExtVArr::B8 | ExtVArr::B16)
                            | (ScalarVSize::S, ExtVArr::H4 | ExtVArr::H8)
                            | (ScalarVSize::D, ExtVArr::S4)
                    );
                    if !ok {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` invalid operand shapes"
                        ))));
                    }
                    let u = if mnemonic == "uaddlv" { 1u32 } else { 0 };
                    let q = sa.is_q() as u32;
                    let base = 0x0e30_3800 | (q << 30) | (u << 29) | (sa.size_code() << 22);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
            }
            "addp" => {
                if let (Some((rd, ScalarVSize::D)), Some((rn, ExtVArr::D2))) =
                    (parse_scalar_vreg(ops[0]), parse_vreg_arr(ops[1]))
                {
                    return Some(raw_step(enc_rd_rn(0x5ef1_b800, rd, rn)));
                }
            }
            _ => {}
        }
    }

    // Shift-by-immediate integer instructions: sli, sqshlu, rshrn, sqshrn, uqshrn, sqshrun, sqrshrn, uqrshrn, sqrshrun
    if ops.len() == 3 {
        match mnemonic {
            "sli" | "sqshlu" => {
                let opcode = if mnemonic == "sli" { 0b01010u32 } else { 0b01100u32 };
                let imm = match parse_const_imm(ops[2], slots) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                if let (Some((rd, a0)), Some((rn, a1))) =
                    (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
                {
                    if a0 != a1 || matches!(a0, ExtVArr::H2 | ExtVArr::D1) {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` invalid arrangements"
                        ))));
                    }
                    let Some(immhb) = encode_shl_immhb(a0.elem_bits(), imm) else {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` shift `{imm}` out of range"
                        ))));
                    };
                    let q = a0.is_q() as u32;
                    let base = 0x2f00_0400 | (q << 30) | (immhb << 16) | (opcode << 11);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
                if let (Some((rd, s0)), Some((rn, s1))) =
                    (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
                {
                    if s0 != s1 || (mnemonic == "sli" && s0 != ScalarVSize::D) {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm scalar `{mnemonic}` invalid register width"
                        ))));
                    }
                    let Some(bits) = s0.elem_bits() else {
                        return Some(Err(CodegenError::unsupported("invalid scalar width")));
                    };
                    let Some(immhb) = encode_shl_immhb(bits, imm) else {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` shift `{imm}` out of range"
                        ))));
                    };
                    let base = 0x7f00_0400 | (immhb << 16) | (opcode << 11);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
            }
            "rshrn" | "sqshrn" | "uqshrn" | "sqshrun" | "sqrshrn" | "uqrshrn" | "sqrshrun" => {
                let (u, opcode, allow_scalar) = match mnemonic {
                    "rshrn" => (0u32, 0b10001u32, false),
                    "sqshrun" => (1, 0b10000, true),
                    "sqrshrun" => (1, 0b10001, true),
                    "sqshrn" => (0, 0b10010, true),
                    "uqshrn" => (1, 0b10010, true),
                    "sqrshrn" => (0, 0b10011, true),
                    "uqrshrn" => (1, 0b10011, true),
                    _ => unreachable!(),
                };
                let imm = match parse_const_imm(ops[2], slots) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                if let (Some((rd, da)), Some((rn, sa))) =
                    (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
                {
                    if !matches!(
                        (da, sa),
                        (ExtVArr::B8, ExtVArr::H8)
                            | (ExtVArr::H4, ExtVArr::S4)
                            | (ExtVArr::S2, ExtVArr::D2)
                    ) {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` requires (8b,8h)/(4h,4s)/(2s,2d)"
                        ))));
                    }
                    let Some(immhb) = encode_shr_immhb(da.elem_bits(), imm) else {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` shift `{imm}` out of range"
                        ))));
                    };
                    let base = 0x0f00_0400 | (u << 29) | (immhb << 16) | (opcode << 11);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
                if allow_scalar
                    && let (Some((rd, s0)), Some((rn, s1))) =
                        (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
                {
                    let dst_bits = match (s0, s1) {
                        (ScalarVSize::B, ScalarVSize::H) => 8u8,
                        (ScalarVSize::H, ScalarVSize::S) => 16,
                        (ScalarVSize::S, ScalarVSize::D) => 32,
                        _ => {
                            return Some(Err(CodegenError::unsupported(&format!(
                                "inline asm scalar `{mnemonic}` invalid widths"
                            ))));
                        }
                    };
                    let Some(immhb) = encode_shr_immhb(dst_bits, imm) else {
                        return Some(Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` shift `{imm}` out of range"
                        ))));
                    };
                    let base = 0x5f00_0400 | (u << 29) | (immhb << 16) | (opcode << 11);
                    return Some(raw_step(enc_rd_rn(base, rd, rn)));
                }
            }
            _ => {}
        }
    }

    // Dot product & Matrix multiply: sdot, udot, usdot, sudot (vector & indexed .4b[0..3]), smmla, ummla, usmmla
    if matches!(
        mnemonic,
        "sdot" | "udot" | "usdot" | "sudot" | "smmla" | "ummla" | "usmmla"
    ) && ops.len() == 3
    {
        let (rd, a0) = parse_vreg_arr(ops[0])?;
        let (rn, a1) = parse_vreg_arr(ops[1])?;
        // Indexed dot product: `sdot|udot|usdot|sudot vd.2s|4s, vn.8b|16b, vm.4b[0..3]`
        if matches!(mnemonic, "sdot" | "udot" | "usdot" | "sudot") && ops[2].contains('[') {
            let t = ops[2].trim();
            let (before, idx_s) = t.strip_suffix(']')?.split_once('[')?;
            let (base_reg, arr_s) = before.trim().split_once('.')?;
            if !arr_s.eq_ignore_ascii_case("4b") {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm indexed `{mnemonic}` requires `.4b[0..3]`"
                ))));
            }
            let rm: u8 = base_reg
                .trim()
                .to_ascii_lowercase()
                .strip_prefix('v')?
                .parse()
                .ok()?;
            if rm > 31 {
                return None;
            }
            let idx = match parse_const_imm(idx_s, slots) {
                Ok(v) if (0..=3).contains(&v) => v as u32,
                _ => {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm indexed `{mnemonic}` lane index must be 0..=3"
                    ))));
                }
            };
            let q = match (a0, a1) {
                (ExtVArr::S2, ExtVArr::B8) => 0u32,
                (ExtVArr::S4, ExtVArr::B16) => 1u32,
                _ => {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm indexed `{mnemonic}` requires (2s,8b,4b[i]) or (4s,16b,4b[i])"
                    ))));
                }
            };
            let base = match mnemonic {
                "sdot" => 0x0f80_e000u32,
                "udot" => 0x2f80_e000u32,
                "usdot" => 0x0f80_f000u32,
                "sudot" => 0x0f00_f000u32,
                _ => unreachable!(),
            };
            let l = idx & 1;
            let h = (idx >> 1) & 1;
            let word = base | (q << 30) | (l << 21) | (h << 11);
            return Some(raw_step(enc_rd_rn_rm(word, rd, rn, rm)));
        }
        if mnemonic == "sudot" {
            return Some(Err(CodegenError::unsupported(
                "inline asm `sudot` requires indexed `.4b[0..3]` form",
            )));
        }
        let (rm, a2) = parse_vreg_arr(ops[2])?;
        if matches!(mnemonic, "smmla" | "ummla" | "usmmla") {
            if a0 != ExtVArr::S4 || a1 != ExtVArr::B16 || a2 != ExtVArr::B16 {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (4s, 16b, 16b)"
                ))));
            }
            let base = match mnemonic {
                "smmla" => 0x4e80_a400u32,
                "ummla" => 0x6e80_a400u32,
                "usmmla" => 0x4e80_ac00u32,
                _ => unreachable!(),
            };
            return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
        }
        let q = match (a0, a1, a2) {
            (ExtVArr::S2, ExtVArr::B8, ExtVArr::B8) => 0u32,
            (ExtVArr::S4, ExtVArr::B16, ExtVArr::B16) => 1u32,
            _ => {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (2s,8b,8b) or (4s,16b,16b)"
                ))));
            }
        };
        let base = match mnemonic {
            "sdot" => 0x0e80_9400u32,
            "udot" => 0x2e80_9400u32,
            "usdot" => 0x0e80_9c00u32,
            _ => unreachable!(),
        } | (q << 30);
        return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
    }

    None
}

// ------------------------------------------------------------------ FP / FP16 / Complex / Fixed-Point NEON

/// Encodes FP 3-same vector/scalar instruction for `.4h`/`.8h`/`.2s`/`.4s`/`.2d` and `h`/`s`/`d`.
fn try_parse_fp_neon(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Option<Result<AsmStep, CodegenError>> {
    // 3-same FP (vector including FP16 .4h/.8h, and scalar h/s/d)
    if ops.len() == 3 {
        // Check FP16 FMLAL/FMLAL2/FMLSL/FMLSL2 first (distinct arrangement shape)
        if matches!(mnemonic, "fmlal" | "fmlal2" | "fmlsl" | "fmlsl2") {
            let (rd, a0) = parse_vreg_arr(ops[0])?;
            let (rn, a1) = parse_vreg_arr(ops[1])?;
            let (rm, a2) = parse_vreg_arr(ops[2])?;
            let q = match (a0, a1, a2) {
                (ExtVArr::S2, ExtVArr::H2, ExtVArr::H2) => 0u32,
                (ExtVArr::S4, ExtVArr::H4, ExtVArr::H4) => 1u32,
                _ => {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` requires (2s,2h,2h) or (4s,4h,4h)"
                    ))));
                }
            };
            let base = match mnemonic {
                "fmlal" => 0x0e20_ec00u32,
                "fmlal2" => 0x2e20_cc00u32,
                "fmlsl" => 0x0ea0_ec00u32,
                "fmlsl2" => 0x2ea0_cc00u32,
                _ => unreachable!(),
            } | (q << 30);
            return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
        }

        // Standard FP 3-same ops: (u, sz_hi_for_s_d, op5_sd, op5_fp16, allow_scalar_simd, scalar_fp_op)
        // Note: FP16 3-same uses `0QU01110_0a1_Rm_00_op3_1_Rn_Rd` (vector) / `01U11110_0a1_Rm_00_op3_1_Rn_Rd` (scalar SIMD)
        // while `fmax`/`fmin`/`fmaxnm`/`fminnm` scalar `h` use FP data-processing 2-source (`0x1ee0_4800`..`7800`).
        if let Some(res) = try_parse_fp_3same(mnemonic, ops) {
            return Some(res);
        }

        // Fixed-point converts with immediate `#fbits`: `fcvtzs`, `fcvtzu`, `scvtf`, `ucvtf`
        if matches!(mnemonic, "fcvtzs" | "fcvtzu" | "scvtf" | "ucvtf") {
            return Some(parse_fixed_point_cvt(mnemonic, ops, slots));
        }
    }

    // Complex FP: `fcadd vd, vn, vm, #90|#270` and `fcmla vd, vn, vm, #0|#90|#180|#270`
    if matches!(mnemonic, "fcadd" | "fcmla") && ops.len() == 4 {
        let (rd, a0) = parse_vreg_arr(ops[0])?;
        let (rn, a1) = parse_vreg_arr(ops[1])?;
        let (rm, a2) = parse_vreg_arr(ops[2])?;
        if a0 != a1
            || a0 != a2
            || !matches!(
                a0,
                ExtVArr::H4 | ExtVArr::H8 | ExtVArr::S2 | ExtVArr::S4 | ExtVArr::D2
            )
        {
            return Some(Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` requires .4h/.8h/.2s/.4s/.2d"
            ))));
        }
        let rot = match parse_const_imm(ops[3], slots) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let q = a0.is_q() as u32;
        let sz = a0.size_code();
        if mnemonic == "fcadd" {
            let rot_bit = match rot {
                90 => 0u32,
                270 => 1u32,
                _ => {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `fcadd` rotation `{rot}` must be 90 or 270"
                    ))));
                }
            };
            let base = 0x2e00_e400 | (q << 30) | (sz << 22) | (rot_bit << 12);
            return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
        } else {
            let rot_bits = match rot {
                0 => 0u32,
                90 => 1u32,
                180 => 2u32,
                270 => 3u32,
                _ => {
                    return Some(Err(CodegenError::unsupported(&format!(
                        "inline asm `fcmla` rotation `{rot}` must be 0/90/180/270"
                    ))));
                }
            };
            let base = 0x2e00_c400 | (q << 30) | (sz << 22) | (rot_bits << 11);
            return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
        }
    }

    // 2-operand FP ops: FP16 unary, frecpx, fcvtxn, fcvt{a,m,n,p,z}{s,u} (GPR or FP16),
    // frint32/64{x,z}, fjcvtzs, fmaxv/fminv/fmaxnmv/fminnmv, scalar faddp/fmaxp/fminp/fmaxnmp/fminnmp
    if ops.len() == 2 {
        return try_parse_fp_2op(mnemonic, ops);
    }

    None
}

fn try_parse_fp_3same(mnemonic: &str, ops: &[&str]) -> Option<Result<AsmStep, CodegenError>> {
    // Table: (vec_sd_base, vec_fp16_base, scalar_simd_sd_base, scalar_simd_h_base, scalar_fp2src_h_base)
    // Where vec_sd_base has Q=0, sz_bit (bit 22) = 0 (set bit 22 for f64).
    // Note: some ops have sz in bit 22 (`0` for S, `1` for D).
    #[derive(Clone, Copy)]
    struct Fp3Spec {
        sd_vec: u32,
        h_vec: u32,
        sd_scalar: Option<u32>,
        h_scalar: Option<u32>,
    }
    let spec = match mnemonic {
        "fabd" => Fp3Spec {
            sd_vec: 0x2ea0_d400,
            h_vec: 0x2ec0_1400,
            sd_scalar: Some(0x7ea0_d400),
            h_scalar: Some(0x7ec0_1400),
        },
        "facge" => Fp3Spec {
            sd_vec: 0x2e20_ec00,
            h_vec: 0x2e40_2c00,
            sd_scalar: Some(0x7e20_ec00),
            h_scalar: Some(0x7e40_2c00),
        },
        "facgt" => Fp3Spec {
            sd_vec: 0x2ea0_ec00,
            h_vec: 0x2ec0_2c00,
            sd_scalar: Some(0x7ea0_ec00),
            h_scalar: Some(0x7ec0_2c00),
        },
        "fmulx" => Fp3Spec {
            sd_vec: 0x0e20_dc00,
            h_vec: 0x0e40_1c00,
            sd_scalar: Some(0x5e20_dc00),
            h_scalar: Some(0x5e40_1c00),
        },
        "fmax" => Fp3Spec {
            sd_vec: 0x0e20_f400,
            h_vec: 0x0e40_3400,
            sd_scalar: None,
            h_scalar: Some(0x1ee0_4800), // scalar FP 2-source FMAX h
        },
        "fmin" => Fp3Spec {
            sd_vec: 0x0ea0_f400,
            h_vec: 0x0ec0_3400,
            sd_scalar: None,
            h_scalar: Some(0x1ee0_5800), // scalar FP 2-source FMIN h
        },
        "fmaxnm" => Fp3Spec {
            sd_vec: 0x0e20_c400,
            h_vec: 0x0e40_0400,
            sd_scalar: None,
            h_scalar: Some(0x1ee0_6800), // scalar FP 2-source FMAXNM h
        },
        "fminnm" => Fp3Spec {
            sd_vec: 0x0ea0_c400,
            h_vec: 0x0ec0_0400,
            sd_scalar: None,
            h_scalar: Some(0x1ee0_7800), // scalar FP 2-source FMINNM h
        },
        "faddp" => Fp3Spec {
            sd_vec: 0x2e20_d400,
            h_vec: 0x2e40_1400,
            sd_scalar: None,
            h_scalar: None,
        },
        "fmaxp" => Fp3Spec {
            sd_vec: 0x2e20_f400,
            h_vec: 0x2e40_3400,
            sd_scalar: None,
            h_scalar: None,
        },
        "fminp" => Fp3Spec {
            sd_vec: 0x2ea0_f400,
            h_vec: 0x2ec0_3400,
            sd_scalar: None,
            h_scalar: None,
        },
        "fmaxnmp" => Fp3Spec {
            sd_vec: 0x2e20_c400,
            h_vec: 0x2e40_0400,
            sd_scalar: None,
            h_scalar: None,
        },
        "fminnmp" => Fp3Spec {
            sd_vec: 0x2ea0_c400,
            h_vec: 0x2ec0_0400,
            sd_scalar: None,
            h_scalar: None,
        },
        "frecps" => Fp3Spec {
            sd_vec: 0x0e20_fc00,
            h_vec: 0x0e40_3c00,
            sd_scalar: Some(0x5e20_fc00),
            h_scalar: Some(0x5e40_3c00),
        },
        "frsqrts" => Fp3Spec {
            sd_vec: 0x0ea0_fc00,
            h_vec: 0x0ec0_3c00,
            sd_scalar: Some(0x5ea0_fc00),
            h_scalar: Some(0x5ec0_3c00),
        },
        "famax" => Fp3Spec {
            sd_vec: 0x0ea0_dc00,
            h_vec: 0x0ec0_1c00,
            sd_scalar: None,
            h_scalar: None,
        },
        "famin" => Fp3Spec {
            sd_vec: 0x2ea0_dc00,
            h_vec: 0x2ec0_1c00,
            sd_scalar: None,
            h_scalar: None,
        },
        "fscale" => Fp3Spec {
            sd_vec: 0x2ea0_fc00,
            h_vec: 0x2ec0_3c00,
            sd_scalar: None,
            h_scalar: None,
        },
        _ => return None,
    };

    if let (Some((rd, a0)), Some((rn, a1)), Some((rm, a2))) = (
        parse_vreg_arr(ops[0]),
        parse_vreg_arr(ops[1]),
        parse_vreg_arr(ops[2]),
    ) {
        if a0 != a1 || a0 != a2 {
            return Some(Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` mismatched vector arrangements"
            ))));
        }
        let q = a0.is_q() as u32;
        let base = match a0 {
            ExtVArr::H4 | ExtVArr::H8 => spec.h_vec | (q << 30),
            ExtVArr::S2 | ExtVArr::S4 => spec.sd_vec | (q << 30),
            ExtVArr::D2 => spec.sd_vec | (1 << 30) | (1 << 22),
            _ => {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` unsupported FP vector arrangement"
                ))));
            }
        };
        return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
    }

    if let (Some((rd, s0)), Some((rn, s1)), Some((rm, s2))) = (
        parse_scalar_vreg(ops[0]),
        parse_scalar_vreg(ops[1]),
        parse_scalar_vreg(ops[2]),
    ) && s0 == s1
        && s0 == s2
    {
        let base = match s0 {
            ScalarVSize::H => spec.h_scalar?,
            ScalarVSize::S => spec.sd_scalar?,
            ScalarVSize::D => spec.sd_scalar? | (1 << 22),
            _ => return None,
        };
        return Some(raw_step(enc_rd_rn_rm(base, rd, rn, rm)));
    }

    None
}

fn try_parse_fp_2op(mnemonic: &str, ops: &[&str]) -> Option<Result<AsmStep, CodegenError>> {
    // FJCVTZS wD, dN
    if mnemonic == "fjcvtzs" {
        if ops[0].trim().eq_ignore_ascii_case("wsp") {
            return Some(Err(CodegenError::unsupported(
                "inline asm `fjcvtzs` does not accept `wsp`",
            )));
        }
        let (rd, is_x) = parse_fixed_gpr(ops[0])?;
        let (rn, sz) = parse_scalar_vreg(ops[1])?;
        if is_x || sz != ScalarVSize::D {
            return Some(Err(CodegenError::unsupported(
                "inline asm `fjcvtzs` requires (wD, dN)",
            )));
        }
        return Some(raw_step(enc_rd_rn(0x1e7e_0000, rd, rn)));
    }

    // FCVTXN vd.2s, vn.2d
    if mnemonic == "fcvtxn" {
        let (rd, da) = parse_vreg_arr(ops[0])?;
        let (rn, sa) = parse_vreg_arr(ops[1])?;
        if da != ExtVArr::S2 || sa != ExtVArr::D2 {
            return Some(Err(CodegenError::unsupported(
                "inline asm `fcvtxn` requires (2s, 2d)",
            )));
        }
        return Some(raw_step(enc_rd_rn(0x2e61_6800, rd, rn)));
    }

    // FRINT32Z / FRINT32X / FRINT64Z / FRINT64X (scalar d/s & vector 2s/4s/2d)
    if matches!(mnemonic, "frint32z" | "frint32x" | "frint64z" | "frint64x") {
        if let (Some((rd, a0)), Some((rn, a1))) =
            (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
        {
            if a0 != a1 || !matches!(a0, ExtVArr::S2 | ExtVArr::S4 | ExtVArr::D2) {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires .2s/.4s/.2d"
                ))));
            }
            let q = a0.is_q() as u32;
            let sz = u32::from(a0 == ExtVArr::D2);
            let base = match mnemonic {
                "frint32z" => 0x0e21_e800u32,
                "frint32x" => 0x2e21_e800u32,
                "frint64z" => 0x0e21_f800u32,
                "frint64x" => 0x2e21_f800u32,
                _ => unreachable!(),
            } | (q << 30)
                | (sz << 22);
            return Some(raw_step(enc_rd_rn(base, rd, rn)));
        }
        if let (Some((rd, s0)), Some((rn, s1))) =
            (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
            && s0 == s1
            && matches!(s0, ScalarVSize::S | ScalarVSize::D)
        {
            let ftype = u32::from(s0 == ScalarVSize::D);
            let base = match mnemonic {
                "frint32z" => 0x1e28_4000u32,
                "frint32x" => 0x1e28_c000u32,
                "frint64z" => 0x1e29_4000u32,
                "frint64x" => 0x1e29_c000u32,
                _ => unreachable!(),
            } | (ftype << 22);
            return Some(raw_step(enc_rd_rn(base, rd, rn)));
        }
    }

    // FRECPX h/s/d
    if mnemonic == "frecpx"
        && let (Some((rd, s0)), Some((rn, s1))) =
            (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
        && s0 == s1
    {
        let base = match s0 {
            ScalarVSize::H => 0x5ef9_f800u32,
            ScalarVSize::S => 0x5ea1_f800u32,
            ScalarVSize::D => 0x5ee1_f800u32,
            _ => return None,
        };
        return Some(raw_step(enc_rd_rn(base, rd, rn)));
    }

    // FP16 2-reg misc: frecpe, frsqrte, fcvtas/u, fcvtms/u, fcvtns/u, fcvtps/u, fcvtzs/u
    // Plus scalar FP->GPR fcvt{a,m,n,p,z}{s,u} wD/xD, hN/sN/dN
    if matches!(
        mnemonic,
        "frecpe"
            | "frsqrte"
            | "fcvtas"
            | "fcvtau"
            | "fcvtms"
            | "fcvtmu"
            | "fcvtns"
            | "fcvtnu"
            | "fcvtps"
            | "fcvtpu"
            | "fcvtzs"
            | "fcvtzu"
    ) {
        // Scalar FP -> GPR (`fcvt{a,m,n,p,z}{s,u} w/x, h/s/d`)
        if let (Some((rd, is_x)), Some((rn, src_sz))) =
            (parse_fixed_gpr(ops[0]), parse_scalar_vreg(ops[1]))
        {
            let ftype = match src_sz {
                ScalarVSize::S => 0b00u32,
                ScalarVSize::D => 0b01u32,
                ScalarVSize::H => 0b11u32,
                _ => return None,
            };
            let (rmode, opc) = match mnemonic {
                "fcvtns" => (0b00u32, 0b000u32),
                "fcvtnu" => (0b00, 0b001),
                "fcvtps" => (0b01, 0b000),
                "fcvtpu" => (0b01, 0b001),
                "fcvtms" => (0b10, 0b000),
                "fcvtmu" => (0b10, 0b001),
                "fcvtzs" => (0b11, 0b000),
                "fcvtzu" => (0b11, 0b001),
                "fcvtas" => (0b00, 0b100),
                "fcvtau" => (0b00, 0b101),
                _ => return None,
            };
            let sf = u32::from(is_x);
            let base = 0x1e20_0000 | (sf << 31) | (ftype << 22) | (rmode << 19) | (opc << 16);
            return Some(raw_step(enc_rd_rn(base, rd, rn)));
        }

        // Vector FP16 (.4h/.8h) and scalar SIMD FP16 (hD, hN)
        let fp16_base = match mnemonic {
            "frecpe" => 0x0ef9_d800u32,
            "frsqrte" => 0x2ef9_d800u32,
            "fcvtns" => 0x0e79_a800u32,
            "fcvtnu" => 0x2e79_a800u32,
            "fcvtps" => 0x0ef9_a800u32,
            "fcvtpu" => 0x2ef9_a800u32,
            "fcvtms" => 0x0e79_b800u32,
            "fcvtmu" => 0x2e79_b800u32,
            "fcvtzs" => 0x0ef9_b800u32,
            "fcvtzu" => 0x2ef9_b800u32,
            "fcvtas" => 0x0e79_c800u32,
            "fcvtau" => 0x2e79_c800u32,
            _ => unreachable!(),
        };
        if let (Some((rd, a0)), Some((rn, a1))) =
            (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1]))
            && a0 == a1
            && matches!(a0, ExtVArr::H4 | ExtVArr::H8)
        {
            let q = a0.is_q() as u32;
            return Some(raw_step(enc_rd_rn(fp16_base | (q << 30), rd, rn)));
        }
        if let (Some((rd, ScalarVSize::H)), Some((rn, ScalarVSize::H))) =
            (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
        {
            return Some(raw_step(enc_rd_rn(fp16_base | 0x5000_0000, rd, rn)));
        }
    }

    // Across-lanes FP: fmaxv, fminv, fmaxnmv, fminnmv (4h, 8h, 4s)
    if matches!(mnemonic, "fmaxv" | "fminv" | "fmaxnmv" | "fminnmv") {
        let (rd, dst_s) = parse_scalar_vreg(ops[0])?;
        let (rn, sa) = parse_vreg_arr(ops[1])?;
        let base = match (dst_s, sa) {
            (ScalarVSize::H, ExtVArr::H4 | ExtVArr::H8) => {
                let q = sa.is_q() as u32;
                let op = match mnemonic {
                    "fmaxnmv" => 0x0e30_c800u32,
                    "fminnmv" => 0x0eb0_c800u32,
                    "fmaxv" => 0x0e30_f800u32,
                    "fminv" => 0x0eb0_f800u32,
                    _ => unreachable!(),
                };
                op | (q << 30)
            }
            (ScalarVSize::S, ExtVArr::S4) => match mnemonic {
                "fmaxnmv" => 0x6e30_c800u32,
                "fminnmv" => 0x6eb0_c800u32,
                "fmaxv" => 0x6e30_f800u32,
                "fminv" => 0x6eb0_f800u32,
                _ => unreachable!(),
            },
            _ => {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` invalid across-lanes operands"
                ))));
            }
        };
        return Some(raw_step(enc_rd_rn(base, rd, rn)));
    }

    // Scalar pairwise FP: faddp, fmaxp, fminp, fmaxnmp, fminnmp (`sD, vN.2s` / `dD, vN.2d`)
    if matches!(mnemonic, "faddp" | "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp") {
        let (rd, dst_s) = parse_scalar_vreg(ops[0])?;
        let (rn, sa) = parse_vreg_arr(ops[1])?;
        let sz = match (dst_s, sa) {
            (ScalarVSize::S, ExtVArr::S2) => 0u32,
            (ScalarVSize::D, ExtVArr::D2) => 1u32,
            _ => {
                return Some(Err(CodegenError::unsupported(&format!(
                    "inline asm scalar `{mnemonic}` requires (s, 2s) or (d, 2d)"
                ))));
            }
        };
        let base = match mnemonic {
            "fmaxnmp" => 0x7e30_c800u32,
            "faddp" => 0x7e30_d800u32,
            "fmaxp" => 0x7e30_f800u32,
            "fminnmp" => 0x7eb0_c800u32,
            "fminp" => 0x7eb0_f800u32,
            _ => unreachable!(),
        } | (sz << 22);
        return Some(raw_step(enc_rd_rn(base, rd, rn)));
    }

    None
}

/// Parses fixed-point `fcvtzs`/`fcvtzu`/`scvtf`/`ucvtf` with `#fbits` (both SIMD vector/scalar and FP<->GPR).
fn parse_fixed_point_cvt(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let fbits = parse_const_imm(ops[2], slots)?;
    let is_unsigned = matches!(mnemonic, "fcvtzu" | "ucvtf");
    let is_to_int = matches!(mnemonic, "fcvtzs" | "fcvtzu");

    // 1. Scalar FP <-> GPR fixed-point: `fcvtz{s,u} w/x, h/s/d, #fbits` and `{s,u}cvtf h/s/d, w/x, #fbits`
    if is_to_int
        && let (Some((rd, is_x)), Some((rn, src_sz))) =
            (parse_fixed_gpr(ops[0]), parse_scalar_vreg(ops[1]))
    {
        let max_f = if is_x { 64i128 } else { 32i128 };
        if !(1..=max_f).contains(&fbits) {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` fbits `{fbits}` out of 1..={max_f}"
            )));
        }
        let ftype = match src_sz {
            ScalarVSize::S => 0b00u32,
            ScalarVSize::D => 0b01u32,
            ScalarVSize::H => 0b11u32,
            _ => return Err(CodegenError::unsupported("invalid FP source width")),
        };
        let scale = (64 - fbits) as u32;
        let sf = u32::from(is_x);
        let u = u32::from(is_unsigned);
        let base = 0x1e18_0000 | (sf << 31) | (ftype << 22) | (u << 16) | (scale << 10);
        return raw_step(enc_rd_rn(base, rd, rn));
    }
    if !is_to_int
        && let (Some((rd, dst_sz)), Some((rn, is_x))) =
            (parse_scalar_vreg(ops[0]), parse_fixed_gpr(ops[1]))
    {
        let max_f = if is_x { 64i128 } else { 32i128 };
        if !(1..=max_f).contains(&fbits) {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` fbits `{fbits}` out of 1..={max_f}"
            )));
        }
        let ftype = match dst_sz {
            ScalarVSize::S => 0b00u32,
            ScalarVSize::D => 0b01u32,
            ScalarVSize::H => 0b11u32,
            _ => return Err(CodegenError::unsupported("invalid FP dest width")),
        };
        let scale = (64 - fbits) as u32;
        let sf = u32::from(is_x);
        let u = u32::from(is_unsigned);
        let base = 0x1e02_0000 | (sf << 31) | (ftype << 22) | (u << 16) | (scale << 10);
        return raw_step(enc_rd_rn(base, rd, rn));
    }

    // 2. SIMD vector fixed-point: `4h`/`8h`/`2s`/`4s`/`2d`
    let u = u32::from(is_unsigned);
    let opcode = if is_to_int { 0b11111u32 } else { 0b11100u32 };
    if let (Some((rd, a0)), Some((rn, a1))) = (parse_vreg_arr(ops[0]), parse_vreg_arr(ops[1])) {
        if a0 != a1
            || !matches!(
                a0,
                ExtVArr::H4 | ExtVArr::H8 | ExtVArr::S2 | ExtVArr::S4 | ExtVArr::D2
            )
        {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` fixed-point requires .4h/.8h/.2s/.4s/.2d"
            )));
        }
        let Some(immhb) = encode_shr_immhb(a0.elem_bits(), fbits) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` fbits `{fbits}` out of range"
            )));
        };
        let q = a0.is_q() as u32;
        let base = 0x0f00_0400 | (q << 30) | (u << 29) | (immhb << 16) | (opcode << 11);
        return raw_step(enc_rd_rn(base, rd, rn));
    }

    // 3. SIMD scalar fixed-point: `h`/`s`/`d`
    if let (Some((rd, s0)), Some((rn, s1))) =
        (parse_scalar_vreg(ops[0]), parse_scalar_vreg(ops[1]))
        && s0 == s1
        && matches!(s0, ScalarVSize::H | ScalarVSize::S | ScalarVSize::D)
    {
        let bits = s0.elem_bits().unwrap();
        let Some(immhb) = encode_shr_immhb(bits, fbits) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm scalar `{mnemonic}` fbits `{fbits}` out of range"
            )));
        };
        let base = 0x5f00_0400 | (u << 29) | (immhb << 16) | (opcode << 11);
        return raw_step(enc_rd_rn(base, rd, rn));
    }

    Err(CodegenError::unsupported(&format!(
        "inline asm `{mnemonic}` unsupported fixed-point operands"
    )))
}
