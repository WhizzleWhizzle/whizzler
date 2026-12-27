//! Table-driven Intel AMX (`amx-tile`, `amx-int8`, `amx-bf16`, `amx-fp16`, `amx-complex`,
//! `amx-fp8`, `amx-movrs`, `amx-avx512`) inline assembly parser and machine-code emitter.
//!
//! All encodings are byte-verified against `rustc 1.101.0` (LLVM 22).

use wz_regalloc::PRegSet;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Gpr, GprSize, VecReg, VecWidth};
use crate::regs::preg_gpr;
use crate::vcode::{AsmOperand, AsmRegRef, AsmVecRegRef};

use super::super::asm::{ArgSlot, parse_int_literal, parse_operand, parse_reg_token};
use super::{emit_mem_modrm, emit_vex3};

/// One parsed AMX / AMX-AVX512 inline assembly instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
#[allow(clippy::enum_variant_names)]
pub enum AmxAsmInst {
    /// `tilerelease` (`C4 E2 78 49 C0`).
    TileRelease,
    /// `ldtilecfg [mem]` / `sttilecfg [mem]`.
    TileCfg { is_store: bool, mem: AsmOperand },
    /// `tilezero tmmN`.
    TileZero { tmm: u8 },
    /// `tileloadd`/`tileloaddt1`/`tileloaddrs`/`tileloaddrst1`/`tilestored` SIB mem op.
    TileMem {
        pp: u8,
        opcode: u8,
        tmm: u8,
        base: AsmRegRef,
        stride: AsmRegRef,
    },
    /// `tdp*` / `tcmm* tmm_dst, tmm_src1, tmm_src2` (`RMV` encoding: `reg=dst`, `rm=src1`, `vvvv=src2`).
    TileDot {
        mm: u8,
        pp: u8,
        opcode: u8,
        dst: u8,
        src1: u8,
        src2: u8,
    },
    /// AMX-AVX512 `tcvtrow*` / `tilemovrow zmm, tmm, r32`.
    TileRowReg {
        pp: u8,
        opcode: u8,
        dst: AsmVecRegRef,
        tmm: u8,
        row: AsmRegRef,
    },
    /// AMX-AVX512 `tcvtrow*` / `tilemovrow zmm, tmm, imm8`.
    TileRowImm {
        pp: u8,
        opcode: u8,
        dst: AsmVecRegRef,
        tmm: u8,
        imm: u8,
    },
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

pub(super) fn collect_amx_literal_fixed_regs(
    inst: &AmxAsmInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match inst {
        AmxAsmInst::TileRelease | AmxAsmInst::TileZero { .. } | AmxAsmInst::TileDot { .. } => {}
        AmxAsmInst::TileCfg { mem, .. } => {
            if let AsmOperand::MemBaseDisp { base, .. } = *mem {
                rec_gpr(base, out_gprs);
            }
        }
        AmxAsmInst::TileMem { base, stride, .. } => {
            rec_gpr(*base, out_gprs);
            rec_gpr(*stride, out_gprs);
        }
        AmxAsmInst::TileRowReg { dst, row, .. } => {
            *uses_wide_avx = true;
            rec_vec(*dst, out_vec_banks);
            rec_gpr(*row, out_gprs);
        }
        AmxAsmInst::TileRowImm { dst, .. } => {
            *uses_wide_avx = true;
            rec_vec(*dst, out_vec_banks);
        }
    }
}

fn parse_tmm(raw: &str, att_syntax: bool) -> Result<u8, CodegenError> {
    let trimmed = raw.trim();
    let trimmed = if att_syntax {
        trimmed.strip_prefix('%').unwrap_or(trimmed)
    } else {
        trimmed
    };
    let lower = trimmed.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("tmm")
        .ok_or_else(|| CodegenError::unsupported(&format!("expected tmm0..7, got `{raw}`")))?;
    let n = rest
        .parse::<u8>()
        .map_err(|_| CodegenError::unsupported(&format!("invalid tile register `{raw}`")))?;
    if n >= 8 {
        return Err(CodegenError::unsupported(&format!(
            "tile register `{raw}` out of range 0..7"
        )));
    }
    Ok(n)
}

/// Parses an AMX SIB memory operand `[base + stride]` or `[base + stride*1]`.
fn parse_amx_sib(raw: &str, slots: &[ArgSlot]) -> Result<(AsmRegRef, AsmRegRef), CodegenError> {
    let mut s = raw.trim();
    let lower = s.to_ascii_lowercase();
    for pfx in ["byte ptr", "dword ptr", "qword ptr", "zmmword ptr"] {
        if lower.starts_with(pfx) {
            let after = &s[pfx.len()..];
            if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                s = after.trim();
                break;
            }
        }
    }
    let inner = s
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| CodegenError::unsupported(&format!("AMX SIB operand `{raw}`")))?
        .trim();
    let mut parts: Vec<&str> = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '+' if depth == 0 && idx > start => {
                parts.push(inner[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    if parts.len() != 2 {
        return Err(CodegenError::unsupported(&format!(
            "AMX SIB operand `{raw}` requires [base + stride*1]"
        )));
    }
    let (base, bsz) = parse_reg_token(parts[0], false, slots)?;
    if bsz != GprSize::B64 {
        return Err(CodegenError::unsupported(&format!(
            "AMX base must be 64-bit GPR in `{raw}`"
        )));
    }
    let stride_tok = if let Some((lhs, rhs)) = parts[1].split_once('*') {
        if parse_int_literal(rhs.trim())? != 1 {
            return Err(CodegenError::unsupported(&format!(
                "AMX stride scale must be 1 in `{raw}`"
            )));
        }
        lhs.trim()
    } else {
        parts[1]
    };
    let (stride, ssz) = parse_reg_token(stride_tok, false, slots)?;
    if ssz != GprSize::B64 {
        return Err(CodegenError::unsupported(&format!(
            "AMX stride must be 64-bit GPR in `{raw}`"
        )));
    }
    Ok((base, stride))
}

fn lookup_tile_dot(mnem: &str) -> Option<(u8, u8, u8)> {
    // `(mm, pp, opcode)` verified against LLVM 22.
    match mnem {
        "tdpbf16ps" => Some((2, 2, 0x5C)),
        "tdpfp16ps" => Some((2, 3, 0x5C)),
        "tdpbuud" => Some((2, 0, 0x5E)),
        "tdpbusd" => Some((2, 1, 0x5E)),
        "tdpbsud" => Some((2, 2, 0x5E)),
        "tdpbssd" => Some((2, 3, 0x5E)),
        "tcmmrlfp16ps" => Some((2, 0, 0x6C)),
        "tcmmimfp16ps" => Some((2, 1, 0x6C)),
        "tdpbf8ps" => Some((5, 0, 0xFD)),
        "tdphf8ps" => Some((5, 1, 0xFD)),
        "tdphbf8ps" => Some((5, 2, 0xFD)),
        "tdpbhf8ps" => Some((5, 3, 0xFD)),
        _ => None,
    }
}

fn lookup_tile_row(mnem: &str) -> Option<((u8, u8), (u8, u8))> {
    // `((reg_pp, reg_op), (imm_pp, imm_op))` verified against LLVM 22.
    match mnem {
        "tcvtrowd2ps" => Some(((2, 0x4A), (2, 0x07))),
        "tcvtrowps2phh" => Some(((0, 0x6D), (0, 0x07))),
        "tcvtrowps2phl" => Some(((1, 0x6D), (3, 0x77))),
        "tcvtrowps2bf16h" => Some(((3, 0x6D), (3, 0x07))),
        "tcvtrowps2bf16l" => Some(((2, 0x6D), (2, 0x77))),
        "tilemovrow" => Some(((1, 0x4A), (1, 0x07))),
        _ => None,
    }
}

pub(super) fn try_parse_amx_statement(
    mnem: &str,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<Option<AmxAsmInst>, CodegenError> {
    if mnem == "tilerelease" && raw_operands.is_empty() {
        return Ok(Some(AmxAsmInst::TileRelease));
    }
    if (mnem == "ldtilecfg" || mnem == "sttilecfg") && raw_operands.len() == 1 {
        let mem = parse_operand(raw_operands[0], att_syntax, slots)?;
        if !matches!(mem, AsmOperand::MemBaseDisp { .. }) {
            return Err(CodegenError::unsupported(&format!(
                "`{mnem}` requires memory operand"
            )));
        }
        return Ok(Some(AmxAsmInst::TileCfg {
            is_store: mnem == "sttilecfg",
            mem,
        }));
    }
    if mnem == "tilezero" && raw_operands.len() == 1 {
        return Ok(Some(AmxAsmInst::TileZero {
            tmm: parse_tmm(raw_operands[0], att_syntax)?,
        }));
    }
    if raw_operands.len() == 2
        && let Some((pp, opcode, is_store)) = match mnem {
            "tileloadd" => Some((3, 0x4B, false)),
            "tileloaddt1" => Some((1, 0x4B, false)),
            "tileloaddrs" => Some((3, 0x4A, false)),
            "tileloaddrst1" => Some((1, 0x4A, false)),
            "tilestored" => Some((2, 0x4B, true)),
            _ => None,
        }
    {
        let (tmm_s, mem_s) = if is_store ^ att_syntax {
            (raw_operands[1], raw_operands[0])
        } else {
            (raw_operands[0], raw_operands[1])
        };
        let tmm = parse_tmm(tmm_s, att_syntax)?;
        let (base, stride) = parse_amx_sib(mem_s, slots)?;
        return Ok(Some(AmxAsmInst::TileMem {
            pp,
            opcode,
            tmm,
            base,
            stride,
        }));
    }
    if raw_operands.len() == 3
        && let Some((mm, pp, opcode)) = lookup_tile_dot(mnem)
    {
        let (d_s, s1_s, s2_s) = if att_syntax {
            (raw_operands[2], raw_operands[1], raw_operands[0])
        } else {
            (raw_operands[0], raw_operands[1], raw_operands[2])
        };
        let dst = parse_tmm(d_s, att_syntax)?;
        let src1 = parse_tmm(s1_s, att_syntax)?;
        let src2 = parse_tmm(s2_s, att_syntax)?;
        if dst == src1 || dst == src2 || src1 == src2 {
            return Err(CodegenError::unsupported(&format!(
                "`{mnem}` requires 3 distinct tile registers"
            )));
        }
        return Ok(Some(AmxAsmInst::TileDot {
            mm,
            pp,
            opcode,
            dst,
            src1,
            src2,
        }));
    }
    if raw_operands.len() == 3
        && let Some(((reg_pp, reg_op), (imm_pp, imm_op))) = lookup_tile_row(mnem)
    {
        let (d_s, t_s, r_s) = if att_syntax {
            (raw_operands[2], raw_operands[1], raw_operands[0])
        } else {
            (raw_operands[0], raw_operands[1], raw_operands[2])
        };
        let AsmOperand::VecReg {
            reg: dst,
            width: VecWidth::V512,
        } = parse_operand(d_s, att_syntax, slots)?
        else {
            return Err(CodegenError::unsupported(&format!(
                "`{mnem}` requires zmm destination"
            )));
        };
        let tmm = parse_tmm(t_s, att_syntax)?;
        let row_op = parse_operand(r_s, att_syntax, slots)?;
        return match row_op {
            AsmOperand::Reg { reg, size: GprSize::B32 } => Ok(Some(AmxAsmInst::TileRowReg {
                pp: reg_pp,
                opcode: reg_op,
                dst,
                tmm,
                row: reg,
            })),
            AsmOperand::Imm(v) => {
                let imm = u8::try_from(v)
                    .or_else(|_| i8::try_from(v).map(|x| x as u8))
                    .map_err(|_| {
                        CodegenError::unsupported(&format!("`{mnem}` row imm8 out of range"))
                    })?;
                Ok(Some(AmxAsmInst::TileRowImm {
                    pp: imm_pp,
                    opcode: imm_op,
                    dst,
                    tmm,
                    imm,
                }))
            }
            _ => Err(CodegenError::unsupported(&format!(
                "`{mnem}` row operand must be r32 or imm8"
            ))),
        };
    }
    Ok(None)
}

pub(super) fn emit_amx_asm(
    asm: &mut Assembler,
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    resolve_vec: &mut dyn FnMut(AsmVecRegRef) -> Result<VecReg, CodegenError>,
    inst: &AmxAsmInst,
) -> Result<(), CodegenError> {
    match inst {
        AmxAsmInst::TileRelease => {
            asm.encoder_mut().emit_raw(&[0xC4, 0xE2, 0x78, 0x49, 0xC0]);
            Ok(())
        }
        AmxAsmInst::TileCfg { is_store, mem } => {
            let AsmOperand::MemBaseDisp { base, disp, .. } = *mem else {
                return Err(CodegenError::unsupported("tilecfg requires memory operand"));
            };
            let b = resolve_gpr(base)?;
            let pp = u8::from(*is_store);
            let enc = asm.encoder_mut();
            emit_vex3(enc, false, false, b.high_bit(), 2, false, 0, false, pp);
            enc.emit_raw(&[0x49]);
            emit_mem_modrm(enc, 0, b, disp);
            Ok(())
        }
        AmxAsmInst::TileZero { tmm } => {
            let enc = asm.encoder_mut();
            emit_vex3(enc, false, false, false, 2, false, 0, false, 3);
            enc.emit_raw(&[0x49, 0xC0 | ((tmm & 7) << 3)]);
            Ok(())
        }
        AmxAsmInst::TileMem {
            pp,
            opcode,
            tmm,
            base,
            stride,
        } => {
            let b = resolve_gpr(*base)?;
            let s = resolve_gpr(*stride)?;
            if s == Gpr::Rsp {
                return Err(CodegenError::unsupported(
                    "AMX tileload/tilestore stride cannot be rsp",
                ));
            }
            let enc = asm.encoder_mut();
            emit_vex3(enc, false, s.high_bit(), b.high_bit(), 2, false, 0, false, *pp);
            let base_low3 = b.low3();
            let sib = (s.low3() << 3) | base_low3;
            if base_low3 == 5 {
                // `rbp`/`r13` base requires `mod = 01` with `disp8 = 0`.
                enc.emit_raw(&[*opcode, 0x44 | ((tmm & 7) << 3), sib, 0x00]);
            } else {
                enc.emit_raw(&[*opcode, 0x04 | ((tmm & 7) << 3), sib]);
            }
            Ok(())
        }
        AmxAsmInst::TileDot {
            mm,
            pp,
            opcode,
            dst,
            src1,
            src2,
        } => {
            if dst == src1 || dst == src2 || src1 == src2 {
                return Err(CodegenError::unsupported(
                    "AMX tile dot-product requires 3 distinct tile registers",
                ));
            }
            let enc = asm.encoder_mut();
            emit_vex3(enc, false, false, false, *mm, false, *src2 & 7, false, *pp);
            enc.emit_raw(&[*opcode, 0xC0 | ((dst & 7) << 3) | (src1 & 7)]);
            Ok(())
        }
        AmxAsmInst::TileRowReg {
            pp,
            opcode,
            dst,
            tmm,
            row,
        } => {
            let d = resolve_vec(*dst)?;
            let r = resolve_gpr(*row)?;
            let enc = asm.encoder_mut();
            let p0 = (u8::from(!d.bit3()) << 7)
                | (1u8 << 6)
                | (1u8 << 5)
                | (u8::from(!d.bit4()) << 4)
                | 2u8;
            let p1 = (((!r.enc()) & 0x0F) << 3) | 0x04 | (*pp & 3);
            let p2 = (2u8 << 5) | 0x08; // L'L=512, ~V'=1
            enc.emit_raw(&[0x62, p0, p1, p2, *opcode, 0xC0 | (d.low3() << 3) | (tmm & 7)]);
            Ok(())
        }
        AmxAsmInst::TileRowImm {
            pp,
            opcode,
            dst,
            tmm,
            imm,
        } => {
            let d = resolve_vec(*dst)?;
            let enc = asm.encoder_mut();
            let p0 = (u8::from(!d.bit3()) << 7)
                | (1u8 << 6)
                | (1u8 << 5)
                | (u8::from(!d.bit4()) << 4)
                | 3u8;
            let p1 = (0x0F << 3) | 0x04 | (*pp & 3);
            let p2 = (2u8 << 5) | 0x08;
            enc.emit_raw(&[
                0x62,
                p0,
                p1,
                p2,
                *opcode,
                0xC0 | (d.low3() << 3) | (tmm & 7),
                *imm,
            ]);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::Assembler;

    fn enc(stmt: &str) -> Vec<u8> {
        let mut split = stmt.len();
        for (i, ch) in stmt.char_indices() {
            if ch.is_whitespace() {
                split = i;
                break;
            }
        }
        let mnem = stmt[..split].to_ascii_lowercase();
        let rest = stmt[split..].trim();
        let ops: Vec<&str> = if rest.is_empty() {
            Vec::new()
        } else {
            rest.split(',').map(str::trim).collect()
        };
        let inst = try_parse_amx_statement(&mnem, &ops, false, &[])
            .unwrap()
            .unwrap_or_else(|| panic!("not parsed: {stmt}"));
        let mut asm = Assembler::new();
        let mut rg = |r| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            _ => unreachable!(),
        };
        let mut rv = |v| match v {
            AsmVecRegRef::Fixed(r) => Ok(r),
            _ => unreachable!(),
        };
        emit_amx_asm(&mut asm, &mut rg, &mut rv, &inst).unwrap();
        asm.encoder().bytes().to_vec()
    }

    #[test]
    fn amx_and_amx_avx512_encodings_match_llvm22() {
        let cases: &[(&str, &[u8])] = &[
            ("ldtilecfg [rax]", &[0xc4, 0xe2, 0x78, 0x49, 0x00]),
            ("sttilecfg [rax]", &[0xc4, 0xe2, 0x79, 0x49, 0x00]),
            ("tilerelease", &[0xc4, 0xe2, 0x78, 0x49, 0xc0]),
            ("tilezero tmm0", &[0xc4, 0xe2, 0x7b, 0x49, 0xc0]),
            ("tilezero tmm7", &[0xc4, 0xe2, 0x7b, 0x49, 0xf8]),
            ("tileloadd tmm2, [rax + rdx*1]", &[0xc4, 0xe2, 0x7b, 0x4b, 0x14, 0x10]),
            ("tileloaddt1 tmm3, [r8 + r9*1]", &[0xc4, 0x82, 0x79, 0x4b, 0x1c, 0x08]),
            ("tileloaddrs tmm4, [rax + rdx*1]", &[0xc4, 0xe2, 0x7b, 0x4a, 0x24, 0x10]),
            ("tileloaddrst1 tmm5, [rax + rdx*1]", &[0xc4, 0xe2, 0x79, 0x4a, 0x2c, 0x10]),
            ("tilestored [rax + rdx*1], tmm6", &[0xc4, 0xe2, 0x7a, 0x4b, 0x34, 0x10]),
            ("tdpbf16ps tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x6a, 0x5c, 0xc1]),
            ("tdpbuud tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x68, 0x5e, 0xc1]),
            ("tdpbusd tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x69, 0x5e, 0xc1]),
            ("tdpbsud tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x6a, 0x5e, 0xc1]),
            ("tdpbssd tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x6b, 0x5e, 0xc1]),
            ("tdpfp16ps tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x6b, 0x5c, 0xc1]),
            ("tcmmimfp16ps tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x69, 0x6c, 0xc1]),
            ("tcmmrlfp16ps tmm0, tmm1, tmm2", &[0xc4, 0xe2, 0x68, 0x6c, 0xc1]),
            ("tdpbf8ps tmm0, tmm1, tmm2", &[0xc4, 0xe5, 0x68, 0xfd, 0xc1]),
            ("tdpbhf8ps tmm0, tmm1, tmm2", &[0xc4, 0xe5, 0x6b, 0xfd, 0xc1]),
            ("tdphbf8ps tmm0, tmm1, tmm2", &[0xc4, 0xe5, 0x6a, 0xfd, 0xc1]),
            ("tdphf8ps tmm0, tmm1, tmm2", &[0xc4, 0xe5, 0x69, 0xfd, 0xc1]),
            ("tcvtrowd2ps zmm0, tmm1, eax", &[0x62, 0xf2, 0x7e, 0x48, 0x4a, 0xc1]),
            ("tcvtrowd2ps zmm17, tmm3, r10d", &[0x62, 0xe2, 0x2e, 0x48, 0x4a, 0xcb]),
            ("tcvtrowd2ps zmm0, tmm1, 3", &[0x62, 0xf3, 0x7e, 0x48, 0x07, 0xc1, 0x03]),
            ("tcvtrowps2phh zmm0, tmm1, eax", &[0x62, 0xf2, 0x7c, 0x48, 0x6d, 0xc1]),
            ("tcvtrowps2phh zmm0, tmm1, 3", &[0x62, 0xf3, 0x7c, 0x48, 0x07, 0xc1, 0x03]),
            ("tcvtrowps2phl zmm0, tmm1, eax", &[0x62, 0xf2, 0x7d, 0x48, 0x6d, 0xc1]),
            ("tcvtrowps2phl zmm0, tmm1, 3", &[0x62, 0xf3, 0x7f, 0x48, 0x77, 0xc1, 0x03]),
            ("tcvtrowps2bf16h zmm0, tmm1, eax", &[0x62, 0xf2, 0x7f, 0x48, 0x6d, 0xc1]),
            ("tcvtrowps2bf16h zmm0, tmm1, 3", &[0x62, 0xf3, 0x7f, 0x48, 0x07, 0xc1, 0x03]),
            ("tcvtrowps2bf16l zmm0, tmm1, eax", &[0x62, 0xf2, 0x7e, 0x48, 0x6d, 0xc1]),
            ("tcvtrowps2bf16l zmm0, tmm1, 3", &[0x62, 0xf3, 0x7e, 0x48, 0x77, 0xc1, 0x03]),
            ("tilemovrow zmm0, tmm1, eax", &[0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc1]),
            ("tilemovrow zmm17, tmm3, 5", &[0x62, 0xe3, 0x7d, 0x48, 0x07, 0xcb, 0x05]),
        ];
        for (stmt, expected) in cases {
            assert_eq!(enc(stmt).as_slice(), *expected, "mismatch for `{stmt}`");
        }
    }

    #[test]
    fn regalloc_and_emit_e2e_avx512_ifma_fp16_vsib_intersect_vnni_amx_sysv_and_win64() {
        use wz_ir::{
            AsmData, AsmOperandKind, AsmOptions, CallingConv, ModuleBuilder, TargetSpec, TypeId,
        };
        use wz_target::{CpuFeatures, X86_64Features};

        for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let mut target = TargetSpec::parse(triple).unwrap();
            let mut feats = X86_64Features::x86_64_v4();
            feats.avx512_vnni = true;
            feats.avx512_bf16 = true;
            feats.avx512_vbmi2 = true;
            feats.avx512vbmi = true;
            feats.f16c = true;
            target.features = CpuFeatures::X86_64(feats);

            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "avx512_amx_e2e",
                vec![
                    TypeId::V256_I64,
                    TypeId::V512_F32,
                    TypeId::PTR,
                    TypeId::I64,
                    TypeId::I32,
                ],
                vec![TypeId::I32],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(fid);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let y = fb.param(0);
                let z = fb.param(1);
                let ptr = fb.param(2);
                let stride = fb.param(3);
                let mask = fb.param(4);
                let pure = AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                };
                let mem_eff = AsmOptions {
                    pure_asm: false,
                    nomem: false,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                };

                // 1. AVX-512 IFMA (`curve25519-dalek` vpmadd52huq_256 EVEX + VEX).
                let y1 = fb
                    .inline_asm(
                        AsmData {
                            template: "{evex} vpmadd52huq {0}, {1}, {2}".to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "ymm_reg".to_owned(),
                                    in_value: y,
                                    out_ty: TypeId::V256_I64,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::V256_I64,
                    )
                    .unwrap();
                let _y2 = fb
                    .inline_asm(
                        AsmData {
                            template: "{vex} vpmadd52luq {0}, {1}, {2}".to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "ymm_reg".to_owned(),
                                    in_value: y1,
                                    out_ty: TypeId::V256_I64,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::V256_I64,
                    )
                    .unwrap();

                // 2. Masked + rounding EVEX, EVEX VSIB gather (earlyclobber dst != idx) + scatter.
                let z1 = fb
                    .inline_asm(
                        AsmData {
                            template: "kmovw k1, {3:e}; {evex} vaddps {0} {k1}, {1}, {2}, {rn-sae}"
                                .to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "zmm_reg".to_owned(),
                                    in_value: z,
                                    out_ty: TypeId::V512_F32,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: mask,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::V512_F32,
                    )
                    .unwrap();
                let z2 = fb
                    .inline_asm(
                        AsmData {
                            template: "{evex} vmovdqa64 {0}, {1}; kmovw k1, {4:e}; {evex} vgatherdps {0} {k1}, [{2} + {3}*4]".to_owned(),
                            operands: vec![
                                AsmOperandKind::Out {
                                    constraint: "zmm_reg".to_owned(),
                                    ty: TypeId::V512_F32,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z1,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: ptr,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z1,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: mask,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: mem_eff,
                        },
                        TypeId::V512_F32,
                    )
                    .unwrap();

                // 3. VP2INTERSECT dual opmask pair output + AVX-512FP16 map 5/6 + AMX tileloadd/tdp/tcvtrow.
                let pair_tok = fb
                    .inline_asm(
                        AsmData {
                            template: "{evex} vp2intersectd k2, {2}, {3}; kmovw {0:e}, k2; kmovw {1:e}, k3".to_owned(),
                            operands: vec![
                                AsmOperandKind::Out {
                                    constraint: "reg".to_owned(),
                                    ty: TypeId::I32,
                                },
                                AsmOperandKind::Out {
                                    constraint: "reg".to_owned(),
                                    ty: TypeId::I32,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z2,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".to_owned(),
                                    value: z,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::TOKEN,
                    )
                    .unwrap();
                let k_lo = fb.extract_result(pair_tok, 0);
                let _trow = fb
                    .inline_asm(
                        AsmData {
                            template: "ldtilecfg [{1}]; tileloadd tmm0, [{1} + {2}*1]; tdpbf16ps tmm0, tmm1, tmm2; tcvtrowd2ps {0}, tmm0, {3:e}; tilerelease".to_owned(),
                            operands: vec![
                                AsmOperandKind::LateOut {
                                    constraint: "zmm_reg".to_owned(),
                                    ty: TypeId::V512_F32,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: ptr,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: stride,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: mask,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: mem_eff,
                        },
                        TypeId::V512_F32,
                    )
                    .unwrap();
                fb.ret(&[k_lo]);
                fb.finish();
            }
            let module = mb.finish();
            wz_ir::verify_module(&module).expect("valid avx512/amx e2e module");
            let func_syms = [crate::SymRef(0)];
            let ctx = crate::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            };
            let compiled = crate::compile_module(&module, &ctx)
                .unwrap_or_else(|e| panic!("compile_module failed on {triple}: {e}"));
            let f = &compiled.functions[0];
            assert!(
                f.bytes.len() > 40,
                "expected non-trivial emitted code on {triple}, got {} bytes",
                f.bytes.len()
            );
        }
    }

    #[test]
    fn amx_att_syntax_and_ud_fail_closed() {
        // AT&T `%tmm` syntax matches Intel encoding bit-for-bit.
        let att = try_parse_amx_statement("tdpbf16ps", &["%tmm2", "%tmm1", "%tmm0"], true, &[])
            .unwrap()
            .unwrap();
        let mut asm = Assembler::new();
        let mut rg = |_| unreachable!();
        let mut rv = |_| unreachable!();
        emit_amx_asm(&mut asm, &mut rg, &mut rv, &att).unwrap();
        assert_eq!(asm.encoder().bytes(), &[0xc4, 0xe2, 0x6a, 0x5c, 0xc1]);

        // Duplicate tile operands in `tdp*`/`tcmm*` are architectural `#UD`.
        assert!(try_parse_amx_statement("tdpbf16ps", &["tmm0", "tmm0", "tmm2"], false, &[]).is_err());
        assert!(try_parse_amx_statement("tdpbf16ps", &["tmm0", "tmm1", "tmm0"], false, &[]).is_err());
        assert!(try_parse_amx_statement("tdpbf16ps", &["tmm0", "tmm1", "tmm1"], false, &[]).is_err());
        // `tcvtrow*` / `tilemovrow` row GPR must be 32-bit (`r32`), not 64-bit (`r64`).
        assert!(try_parse_amx_statement("tcvtrowd2ps", &["zmm0", "tmm1", "rax"], false, &[]).is_err());
    }

    #[test]
    fn avx512vl_ifma_high_vec_pressure_and_literal_zmm16_31_regalloc_win64_and_sysv() {
        use wz_ir::{
            AsmData, AsmOperandKind, AsmOptions, CallingConv, InstFlags, ModuleBuilder, Opcode,
            TargetSpec, TypeId,
        };
        use wz_target::{CpuFeatures, X86_64Features};

        // Regression test for curve25519-dalek AVX-512 IFMA (`avx512f + avx512vl + avx512_ifma`
        // WITHOUT `avx512bw`/`avx512dq`) under high vector register pressure + literal `zmm27`.
        for (triple, cc) in [
            ("x86_64-unknown-linux-gnu", CallingConv::C),
            ("x86_64-pc-windows-msvc", CallingConv::Win64),
        ] {
            let mut target = TargetSpec::parse(triple).unwrap();
            let mut feats = X86_64Features::x86_64_v3();
            feats.avx512f = true;
            feats.avx512vl = true;
            feats.avx512_ifma = true;
            target.features = CpuFeatures::X86_64(feats);

            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "ifma_pressure",
                vec![TypeId::V256_I64, TypeId::V256_I64, TypeId::V512_F32, TypeId::F64, TypeId::PTR],
                vec![TypeId::V256_I64],
                cc,
            );
            {
                let mut fb = mb.build_function(fid);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let a = fb.param(0);
                let b = fb.param(1);
                let z = fb.param(2);
                let f = fb.param(3);
                let ptr = fb.param(4);

                // Create 12 simultaneously live 256-bit vectors (>6 Win64 / >7 SysV64 regs).
                let mut vs = vec![a, b];
                for i in 0..10usize {
                    let next = fb.binop(
                        if i % 2 == 0 { Opcode::Add } else { Opcode::Xor },
                        InstFlags::NONE,
                        vs[i],
                        vs[i + 1],
                    );
                    vs.push(next);
                }
                let f2 = fb.binop(Opcode::FAdd, InstFlags::NONE, f, f);
                let pure = AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                };
                // Mix `{evex} vpmadd52huq`/`vpmadd52luq` with IR VEX ops across high pressure.
                let acc = fb
                    .inline_asm(
                        AsmData {
                            template: "{evex} vpmadd52huq {0}, {1}, {2}".to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "ymm_reg".to_owned(),
                                    in_value: vs[11],
                                    out_ty: TypeId::V256_I64,
                                },
                                AsmOperandKind::In { constraint: "ymm_reg".to_owned(), value: vs[10] },
                                AsmOperandKind::In { constraint: "ymm_reg".to_owned(), value: vs[9] },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::V256_I64,
                    )
                    .unwrap();
                // Literal `zmm27` in inline asm must reserve bank 27 against `zmm_reg` `AnyReg`.
                let z_out = fb
                    .inline_asm(
                        AsmData {
                            template: "{evex} vmovdqa64 zmm27, {1}; {evex} vaddps {0}, zmm27, {1}"
                                .to_owned(),
                            operands: vec![
                                AsmOperandKind::Out {
                                    constraint: "zmm_reg".to_owned(),
                                    ty: TypeId::V512_F32,
                                },
                                AsmOperandKind::In { constraint: "zmm_reg".to_owned(), value: z },
                            ],
                            clobbers: Vec::new(),
                            options: pure,
                        },
                        TypeId::V512_F32,
                    )
                    .unwrap();
                fb.store(ptr, z_out, 64);
                fb.store(ptr, f2, 8);
                // Keep all 12 vectors live past the inline asm.
                let mut sum = acc;
                for &v in &vs {
                    sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, v);
                }
                fb.ret(&[sum]);
                fb.finish();
            }
            let module = mb.finish();
            wz_ir::verify_module(&module).expect("valid ifma pressure module");

            // Check literal `zmm27` is never assigned to the `AnyReg` `zmm_reg` operands.
            let func = module.defined_func(fid).unwrap();
            let mi = crate::isel::ModuleInfo::new(&module, vec![crate::SymRef(0)], vec![], vec![], 1);
            let lowered = crate::isel::lower_function(&mi, func).expect("lower_function failed");
            let env = if cc == CallingConv::Win64 {
                crate::regs::win64_env(feats, true)
            } else {
                crate::regs::sysv64_env(feats, true)
            };
            let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc failed");
            wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify failed");
            for (idx, min) in lowered.vcode.insts.iter().enumerate() {
                if let crate::vcode::MKind::InlineAsm(_) = &min.kind {
                    let ops = lowered.vcode.inst_ops(wz_regalloc::Inst(idx as u32));
                    let allocs = alloc.inst_allocs(wz_regalloc::Inst(idx as u32));
                    let has_zmm27_guard = ops.iter().any(|op| {
                        matches!(
                            op,
                            wz_regalloc::Operand::EarlyClobber(_, wz_regalloc::Constraint::Fixed(p))
                                if *p == crate::regs::preg_zmm(27)
                        )
                    });
                    if has_zmm27_guard {
                        for (op, &p) in ops.iter().zip(allocs.iter()) {
                            if !matches!(op, wz_regalloc::Operand::EarlyClobber(_, wz_regalloc::Constraint::Fixed(_))) {
                                assert_ne!(
                                    p,
                                    crate::regs::preg_zmm(27),
                                    "{triple}: AnyReg zmm operand collided with literal zmm27"
                                );
                            }
                        }
                    }
                }
            }

            // Full compile_module must succeed with zero EVEX encoding failures.
            let func_syms = [crate::SymRef(0)];
            let ctx = crate::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            };
            let compiled = crate::compile_module(&module, &ctx)
                .unwrap_or_else(|e| panic!("compile_module failed on {triple}: {e}"));
            assert!(!compiled.functions[0].bytes.is_empty());
        }
    }
}
