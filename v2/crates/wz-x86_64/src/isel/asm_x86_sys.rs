//! Extended x86-64 scalar, bit-manipulation, system, RTM, Key Locker, and flag-setting
//! inline assembly parser & machine-code emitter (`TS-1564`).
//!
//! Zero `unsafe` code. Handles instructions delegated from [`super::asm_x86_ext`] that
//! operate on GPRs, flags, memory/cache/state areas, or special fixed-register protocols.

use wz_regalloc::PRegSet;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Gpr, GprSize, VecReg};
use crate::regs::preg_gpr;
use crate::vcode::{AsmOperand, AsmRegRef, AsmVecRegRef};

use super::asm::{ArgSlot, parse_operand};
use super::asm_x86_ext::{emit_mem_modrm, emit_rex_if_needed, emit_vex3, require_low16_vec};

/// Extended scalar/system/crypto-sys inline assembly instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SysAsmInst {
    /// `vzeroall` (`C5 FC 77`).
    Vzeroall,
    /// Inline-asm code alignment directive (`.p2align` / `.balign`), in power-of-two bytes.
    Align(u32),
    /// `xsetbv` (`0F 01 D1`).
    Xsetbv,
    /// `xend` (`0F 01 D5`).
    Xend,
    /// `xtest` (`0F 01 D6`).
    Xtest,
    /// `xabort imm8` (`C6 F8 ib`).
    Xabort(u8),
    /// `xbegin +0` (`C7 F8 00 00 00 00`, abort target immediately follows).
    XbeginNext,
    /// `setcc r/m8` (`0F 9x /0`).
    SetCc { cc_opcode: u8, dst: AsmOperand },
    /// `cmovcc dst(16/32/64), src(r/m16/32/64)` (`[66] [REX] 0F 4x /r`).
    CmovCc {
        cc_opcode: u8,
        size: GprSize,
        dst: AsmRegRef,
        src: AsmOperand,
    },
    /// `movzx dst(32/64), src(8/16)` (`0F B6 /r` or `0F B7 /r`).
    Movzx {
        dst: AsmRegRef,
        dst_size: GprSize,
        src: AsmOperand,
        src_size: GprSize,
    },
    /// `adc` (`11`/`13`) or `sbb` (`19`/`1B`) GPR-GPR.
    AdcSbb {
        is_sbb: bool,
        size: GprSize,
        dst: AsmRegRef,
        src: AsmRegRef,
    },
    /// `crc32 dst(32/64), src(8/16/32/64)`.
    Crc32 {
        dst: AsmRegRef,
        dst_size: GprSize,
        src: AsmRegRef,
        src_size: GprSize,
    },
    /// VEX BMI1/BMI2 3-operand GPR (`bextr`, `bzhi`, `pdep`, `pext`).
    BmiVex {
        pp: u8,
        opcode: u8,
        /// `true` for RMV (`bextr`, `bzhi`: `rm=src1, vvvv=src2`);
        /// `false` for RVM (`pdep`, `pext`: `vvvv=src1, rm=src2`).
        rmv_order: bool,
        w64: bool,
        dst: AsmRegRef,
        src1: AsmRegRef,
        src2: AsmRegRef,
    },
    /// AMD TBM `bextr dst, src, imm32` (`XOP 8F /0A W 0x10 /r id`).
    TbmBextri {
        w64: bool,
        dst: AsmRegRef,
        src: AsmRegRef,
        imm32: u32,
    },
    /// `rdrand` (`/6`) or `rdseed` (`/7`) into 16/32/64-bit GPR (`0F C7 /6|/7`).
    RdRandSeed {
        is_seed: bool,
        size: GprSize,
        dst: AsmRegRef,
    },
    /// 1-operand memory system instruction (`ldmxcsr`, `stmxcsr`, `clflush`, `clflushopt`,
    /// `fxsave*`, `fxrstor*`, `xsave*`, `xrstor*`, `prefetchrst2`, `aes*wide*kl`).
    MemSys {
        prefix: Option<u8>,
        rex_w: bool,
        opcodes: &'static [u8],
        modrm_ext: u8,
        mem: AsmOperand,
        /// Implicitly reads `eax`/`edx` (`xsave*`/`xrstor*`) or `xmm0..7` (`aes*wide*kl`).
        implicit: SysImplicit,
    },
    /// `movrs dst(8/16/32/64), [mem]` (`[66] [REX] 0F 38 8A|8B /r`).
    Movrs {
        size: GprSize,
        dst: AsmRegRef,
        mem: AsmOperand,
    },
    /// Key Locker `encodekey128`/`encodekey256 r32, r32` (`F3 0F 38 FA|FB /r`).
    EncodeKey {
        is_256: bool,
        dst: AsmRegRef,
        src: AsmRegRef,
    },
    /// Key Locker `loadiwkey xmm1, xmm2` (`F3 0F 38 DC /r`).
    LoadIwKey {
        src1: AsmVecRegRef,
        src2: AsmVecRegRef,
    },
    /// Key Locker `aes{enc,dec}{128,256}kl xmm, [mem]` (`F3 0F 38 DC..DF /r`).
    AesKl {
        opcode: u8,
        dst: AsmVecRegRef,
        mem: AsmOperand,
    },
    /// Clean-room table-encoded register-concrete x86-64 instruction (`isa_tables` + `table_emit`).
    TableEncoded {
        bytes: Vec<u8>,
        usage: crate::enc::table_emit::TableRegUsage,
    },
    /// Post-regalloc deferred `isa_tables` instruction with register placeholders.
    DeferredTable(Box<super::asm::asm_late::X86DeferredTable>),
}

/// Implicit fixed-register contract for a `MemSys` instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SysImplicit {
    None,
    EaxEdx,
    Xmm0To7,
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

fn rec_op(op: &AsmOperand, out_gprs: &mut PRegSet, out_vec_banks: &mut u32) {
    match *op {
        AsmOperand::Reg { reg, .. } => rec_gpr(reg, out_gprs),
        AsmOperand::MemBaseDisp { base, .. } => rec_gpr(base, out_gprs),
        AsmOperand::VecReg { reg, .. } => rec_vec(reg, out_vec_banks),
        AsmOperand::Imm(_) => {}
    }
}

pub(super) fn collect_sys_literal_fixed_regs(
    inst: &SysAsmInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match inst {
        SysAsmInst::Vzeroall => {
            *uses_wide_avx = true;
        }
        SysAsmInst::Xsetbv => {
            out_gprs.insert(preg_gpr(Gpr::Rax));
            out_gprs.insert(preg_gpr(Gpr::Rcx));
            out_gprs.insert(preg_gpr(Gpr::Rdx));
        }
        SysAsmInst::Align(_) | SysAsmInst::Xend | SysAsmInst::Xtest | SysAsmInst::Xabort(_) => {}
        SysAsmInst::XbeginNext => {
            out_gprs.insert(preg_gpr(Gpr::Rax));
        }
        SysAsmInst::SetCc { dst, .. } => rec_op(dst, out_gprs, out_vec_banks),
        SysAsmInst::CmovCc { dst, src, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_op(src, out_gprs, out_vec_banks);
        }
        SysAsmInst::Movzx { dst, src, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_op(src, out_gprs, out_vec_banks);
        }
        SysAsmInst::AdcSbb { dst, src, .. } | SysAsmInst::Crc32 { dst, src, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_gpr(*src, out_gprs);
        }
        SysAsmInst::BmiVex { dst, src1, src2, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_gpr(*src1, out_gprs);
            rec_gpr(*src2, out_gprs);
        }
        SysAsmInst::TbmBextri { dst, src, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_gpr(*src, out_gprs);
        }
        SysAsmInst::RdRandSeed { dst, .. } => rec_gpr(*dst, out_gprs),
        SysAsmInst::MemSys { mem, implicit, .. } => {
            rec_op(mem, out_gprs, out_vec_banks);
            match implicit {
                SysImplicit::None => {}
                SysImplicit::EaxEdx => {
                    out_gprs.insert(preg_gpr(Gpr::Rax));
                    out_gprs.insert(preg_gpr(Gpr::Rdx));
                }
                SysImplicit::Xmm0To7 => {
                    *out_vec_banks |= 0x00FF;
                }
            }
        }
        SysAsmInst::Movrs { dst, mem, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_op(mem, out_gprs, out_vec_banks);
        }
        SysAsmInst::EncodeKey { is_256, dst, src } => {
            rec_gpr(*dst, out_gprs);
            rec_gpr(*src, out_gprs);
            // Implicitly reads/writes xmm0..xmm2 (128) or xmm0..xmm3 (256) and zeroes xmm4..xmm6.
            *out_vec_banks |= if *is_256 { 0b0111_1111 } else { 0b0111_0111 };
        }
        SysAsmInst::LoadIwKey { src1, src2 } => {
            rec_vec(*src1, out_vec_banks);
            rec_vec(*src2, out_vec_banks);
            out_gprs.insert(preg_gpr(Gpr::Rax));
            *out_vec_banks |= 1u32 << 0;
        }
        SysAsmInst::AesKl { dst, mem, .. } => {
            rec_vec(*dst, out_vec_banks);
            rec_op(mem, out_gprs, out_vec_banks);
        }
        SysAsmInst::TableEncoded { usage, .. } => {
            for &g in &usage.gprs {
                out_gprs.insert(preg_gpr(g));
            }
            *out_vec_banks |= usage.vec_banks;
            if usage.uses_wide_avx {
                *uses_wide_avx = true;
            }
        }
        SysAsmInst::DeferredTable(def) => {
            for &g in &def.usage.gprs {
                out_gprs.insert(preg_gpr(g));
            }
            *out_vec_banks |= def.usage.vec_banks;
            if def.usage.uses_wide_avx {
                *uses_wide_avx = true;
            }
        }
    }
}

/// Attempts to parse a scalar/system/crypto-sys extended inline asm statement.
pub(super) fn try_parse_sys_statement(
    mnem: &str,
    att_size: Option<GprSize>,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<Option<SysAsmInst>, CodegenError> {
    // 0-operand system instructions.
    if raw_operands.is_empty() {
        let dedicated = match mnem {
            "vzeroall" => Some(SysAsmInst::Vzeroall),
            "xsetbv" => Some(SysAsmInst::Xsetbv),
            "xend" => Some(SysAsmInst::Xend),
            "xtest" => Some(SysAsmInst::Xtest),
            "xbegin_next" => Some(SysAsmInst::XbeginNext),
            _ => None,
        };
        if let Some(inst) = dedicated {
            return Ok(Some(inst));
        }
    }

    if matches!(mnem, ".p2align" | ".balign") && (1..=3).contains(&raw_operands.len()) {
        return parse_x86_align_directive(mnem, raw_operands, slots).map(Some);
    }

    // 1-operand instructions.
    if raw_operands.len() == 1 {
        if mnem == "xabort" {
            let op = parse_operand(raw_operands[0], att_syntax, slots)?;
            let AsmOperand::Imm(v) = op else {
                return Err(CodegenError::unsupported("`xabort` requires imm8 operand"));
            };
            let imm8 = u8::try_from(v)
                .or_else(|_| i8::try_from(v).map(|x| x as u8))
                .map_err(|_| CodegenError::unsupported("`xabort` imm8 out of range"))?;
            return Ok(Some(SysAsmInst::Xabort(imm8)));
        }
        if let Some(cc_opcode) = parse_setcc_opcode(mnem) {
            let dst = parse_operand(raw_operands[0], att_syntax, slots)?;
            if !matches!(dst, AsmOperand::Reg { .. } | AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires register or memory byte destination"
                )));
            }
            return Ok(Some(SysAsmInst::SetCc { cc_opcode, dst }));
        }
        if matches!(mnem, "rdrand" | "rdseed") {
            let op = parse_operand(raw_operands[0], att_syntax, slots)?;
            let AsmOperand::Reg { reg, size } = op else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires 16/32/64-bit GPR operand"
                )));
            };
            let eff_sz = att_size.unwrap_or(size);
            if eff_sz == GprSize::B8 {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` does not support 8-bit register"
                )));
            }
            return Ok(Some(SysAsmInst::RdRandSeed {
                is_seed: mnem == "rdseed",
                size: eff_sz,
                dst: reg,
            }));
        }
        if let Some((prefix, rex_w, opcodes, modrm_ext, implicit)) = lookup_mem_sys(mnem) {
            let mem = parse_operand(raw_operands[0], att_syntax, slots)?;
            if !matches!(mem, AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires memory operand"
                )));
            }
            return Ok(Some(SysAsmInst::MemSys {
                prefix,
                rex_w,
                opcodes,
                modrm_ext,
                mem,
                implicit,
            }));
        }
    }

    // 2-operand instructions.
    if raw_operands.len() == 2 {
        let (dst_s, src_s) = if att_syntax {
            (raw_operands[1], raw_operands[0])
        } else {
            (raw_operands[0], raw_operands[1])
        };

        if let Some((cc_opcode, cmov_sz)) = parse_cmovcc_opcode(mnem) {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let AsmOperand::Reg {
                reg: d_r,
                size: d_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires 16/32/64-bit GPR destination"
                )));
            };
            let eff_sz = att_size.or(cmov_sz).unwrap_or(d_sz);
            if eff_sz == GprSize::B8 || d_sz != eff_sz {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires matching 16/32/64-bit operands"
                )));
            }
            match src {
                AsmOperand::Reg { size: s_sz, .. } => {
                    if s_sz != eff_sz {
                        return Err(CodegenError::unsupported(&format!(
                            "`{mnem}` operand size mismatch"
                        )));
                    }
                }
                AsmOperand::MemBaseDisp { size: m_sz, .. } => {
                    if let Some(ms) = m_sz
                        && ms != eff_sz
                    {
                        return Err(CodegenError::unsupported(&format!(
                            "`{mnem}` memory operand size mismatch"
                        )));
                    }
                }
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "`{mnem}` requires GPR or memory source"
                    )));
                }
            }
            return Ok(Some(SysAsmInst::CmovCc {
                cc_opcode,
                size: eff_sz,
                dst: d_r,
                src,
            }));
        }

        if mnem == "movzx" {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let AsmOperand::Reg {
                reg: dst_r,
                size: dst_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported("`movzx` requires GPR dst"));
            };
            let src_sz = match src {
                AsmOperand::Reg { size, .. } => size,
                AsmOperand::MemBaseDisp { size: Some(sz), .. } => sz,
                _ => GprSize::B8,
            };
            return Ok(Some(SysAsmInst::Movzx {
                dst: dst_r,
                dst_size: att_size.unwrap_or(dst_sz),
                src,
                src_size: src_sz,
            }));
        }

        if matches!(mnem, "adc" | "sbb") {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let (
                AsmOperand::Reg {
                    reg: d_r,
                    size: d_sz,
                },
                AsmOperand::Reg { reg: s_r, .. },
            ) = (dst, src)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires GPR operands"
                )));
            };
            return Ok(Some(SysAsmInst::AdcSbb {
                is_sbb: mnem == "sbb",
                size: att_size.unwrap_or(d_sz),
                dst: d_r,
                src: s_r,
            }));
        }

        if mnem == "crc32" {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let (
                AsmOperand::Reg {
                    reg: d_r,
                    size: d_sz,
                },
                AsmOperand::Reg {
                    reg: s_r,
                    size: s_sz,
                },
            ) = (dst, src)
            else {
                return Err(CodegenError::unsupported("`crc32` requires GPR operands"));
            };
            return Ok(Some(SysAsmInst::Crc32 {
                dst: d_r,
                dst_size: d_sz,
                src: s_r,
                src_size: att_size.unwrap_or(s_sz),
            }));
        }

        if mnem == "movrs" {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let mem = parse_operand(src_s, att_syntax, slots)?;
            let AsmOperand::Reg {
                reg: d_r,
                size: d_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported("`movrs` requires GPR dst"));
            };
            if !matches!(mem, AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported("`movrs` requires memory src"));
            }
            return Ok(Some(SysAsmInst::Movrs {
                size: att_size.unwrap_or(d_sz),
                dst: d_r,
                mem,
            }));
        }

        if matches!(mnem, "encodekey128" | "encodekey256") {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let (AsmOperand::Reg { reg: d_r, .. }, AsmOperand::Reg { reg: s_r, .. }) = (dst, src)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires 32-bit GPR operands"
                )));
            };
            return Ok(Some(SysAsmInst::EncodeKey {
                is_256: mnem == "encodekey256",
                dst: d_r,
                src: s_r,
            }));
        }

        if mnem == "loadiwkey" {
            let s1 = parse_operand(dst_s, att_syntax, slots)?;
            let s2 = parse_operand(src_s, att_syntax, slots)?;
            let (AsmOperand::VecReg { reg: r1, .. }, AsmOperand::VecReg { reg: r2, .. }) = (s1, s2)
            else {
                return Err(CodegenError::unsupported(
                    "`loadiwkey` requires xmm register operands",
                ));
            };
            return Ok(Some(SysAsmInst::LoadIwKey { src1: r1, src2: r2 }));
        }

        if let Some(opcode) = match mnem {
            "aesenc128kl" => Some(0xDCu8),
            "aesdec128kl" => Some(0xDDu8),
            "aesenc256kl" => Some(0xDEu8),
            "aesdec256kl" => Some(0xDFu8),
            _ => None,
        } {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let mem = parse_operand(src_s, att_syntax, slots)?;
            let AsmOperand::VecReg { reg: d_r, .. } = dst else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires xmm dst"
                )));
            };
            if !matches!(mem, AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires memory handle operand"
                )));
            }
            return Ok(Some(SysAsmInst::AesKl {
                opcode,
                dst: d_r,
                mem,
            }));
        }
    }

    // 3-operand GPR instructions (`bextr`, `bzhi`, `pdep`, `pext`, TBM `bextri`).
    if raw_operands.len() == 3 {
        let (dst_s, src1_s, src2_s) = if att_syntax {
            (raw_operands[2], raw_operands[1], raw_operands[0])
        } else {
            (raw_operands[0], raw_operands[1], raw_operands[2])
        };

        if mnem == "bextr" || mnem == "bextri" {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src1 = parse_operand(src1_s, att_syntax, slots)?;
            let src2 = parse_operand(src2_s, att_syntax, slots)?;
            if let (
                AsmOperand::Reg {
                    reg: d_r,
                    size: d_sz,
                },
                AsmOperand::Reg { reg: s1_r, .. },
                AsmOperand::Imm(imm_v),
            ) = (dst, src1, src2)
            {
                let eff_sz = att_size.unwrap_or(d_sz);
                let imm32 = u32::try_from(imm_v)
                    .or_else(|_| i32::try_from(imm_v).map(|x| x as u32))
                    .map_err(|_| CodegenError::unsupported("`bextri` imm32 out of range"))?;
                return Ok(Some(SysAsmInst::TbmBextri {
                    w64: eff_sz == GprSize::B64,
                    dst: d_r,
                    src: s1_r,
                    imm32,
                }));
            }
            if mnem == "bextr" {
                let (
                    AsmOperand::Reg {
                        reg: d_r,
                        size: d_sz,
                    },
                    AsmOperand::Reg { reg: s1_r, .. },
                    AsmOperand::Reg { reg: s2_r, .. },
                ) = (dst, src1, src2)
                else {
                    return Err(CodegenError::unsupported(
                        "`bextr` requires (gpr, gpr, gpr|imm32)",
                    ));
                };
                let eff_sz = att_size.unwrap_or(d_sz);
                return Ok(Some(SysAsmInst::BmiVex {
                    pp: 0,
                    opcode: 0xF7,
                    rmv_order: true,
                    w64: eff_sz == GprSize::B64,
                    dst: d_r,
                    src1: s1_r,
                    src2: s2_r,
                }));
            }
        }

        if let Some((pp, opcode, rmv_order)) = match mnem {
            "bzhi" => Some((0u8, 0xF5u8, true)),
            "pdep" => Some((3u8, 0xF5u8, false)),
            "pext" => Some((2u8, 0xF5u8, false)),
            _ => None,
        } {
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src1 = parse_operand(src1_s, att_syntax, slots)?;
            let src2 = parse_operand(src2_s, att_syntax, slots)?;
            let (
                AsmOperand::Reg {
                    reg: d_r,
                    size: d_sz,
                },
                AsmOperand::Reg { reg: s1_r, .. },
                AsmOperand::Reg { reg: s2_r, .. },
            ) = (dst, src1, src2)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "`{mnem}` requires 3 GPR operands"
                )));
            };
            let eff_sz = att_size.unwrap_or(d_sz);
            return Ok(Some(SysAsmInst::BmiVex {
                pp,
                opcode,
                rmv_order,
                w64: eff_sz == GprSize::B64,
                dst: d_r,
                src1: s1_r,
                src2: s2_r,
            }));
        }
    }

    Ok(None)
}

/// Clean-room table-driven fallback for concrete v1.2 inline assembly statements
/// (AVX-512, AMX, x87, CET, BMI/ADX, system, crypto, etc.) invoked only after
/// the dedicated `isel/asm.rs` and `asm_x86_ext.rs` parsers decline a statement.
pub(super) fn try_parse_table_fallback(
    stmt: &str,
    prefixes: crate::vcode::AsmPrefixes,
    att_syntax: bool,
) -> Option<crate::vcode::AsmInst> {
    if prefixes.xacquire || prefixes.xrelease || has_template_placeholder(stmt) {
        return None;
    }
    let trimmed = stmt.trim();
    let split = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let mnem = trimmed[..split].to_ascii_lowercase();
    let ops_str = trimmed[split..].trim();

    struct ConstOnlyLookup;
    impl crate::enc::table_emit::AsmSymLookup for ConstOnlyLookup {
        fn eval_imm(&self, expr: &str) -> Option<i128> {
            let s = expr.trim();
            let (neg, body) = if let Some(r) = s.strip_prefix('-') {
                (true, r.trim())
            } else if let Some(r) = s.strip_prefix('+') {
                (false, r.trim())
            } else {
                (false, s)
            };
            let mag = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
                i128::from_str_radix(h, 16).ok()?
            } else {
                body.parse::<i128>().ok()?
            };
            Some(if neg { -mag } else { mag })
        }
        fn resolve_rip_mem(&mut self, _: &str, _: i64, _: bool) -> Option<crate::enc::regs::Mem> {
            None
        }
    }

    let mut scratch = Assembler::new();
    let mut lookup = ConstOnlyLookup;
    match crate::enc::table_emit::try_emit_x86_table_asm_with_usage(
        &mut scratch,
        &mnem,
        ops_str,
        att_syntax,
        prefixes.lock,
        &mut lookup,
    ) {
        Ok(Some(usage)) => Some(crate::vcode::AsmInst::Ext(
            super::asm_x86_ext::ExtAsmInst::Sys(SysAsmInst::TableEncoded {
                bytes: scratch.encoder().bytes().to_vec(),
                usage,
            }),
        )),
        _ => None,
    }
}

fn has_template_placeholder(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'}' || bytes[j] == b':') {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn parse_cmovcc_exact(mnem: &str) -> Option<u8> {
    match mnem {
        "cmovo" => Some(0x40),
        "cmovno" => Some(0x41),
        "cmovb" | "cmovc" | "cmovnae" => Some(0x42),
        "cmovae" | "cmovnb" | "cmovnc" => Some(0x43),
        "cmove" | "cmovz" => Some(0x44),
        "cmovne" | "cmovnz" => Some(0x45),
        "cmovbe" | "cmovna" => Some(0x46),
        "cmova" | "cmovnbe" => Some(0x47),
        "cmovs" => Some(0x48),
        "cmovns" => Some(0x49),
        "cmovp" | "cmovpe" => Some(0x4A),
        "cmovnp" | "cmovpo" => Some(0x4B),
        "cmovl" | "cmovnge" => Some(0x4C),
        "cmovge" | "cmovnl" => Some(0x4D),
        "cmovle" | "cmovng" => Some(0x4E),
        "cmovg" | "cmovnle" => Some(0x4F),
        _ => None,
    }
}

fn parse_cmovcc_opcode(mnem: &str) -> Option<(u8, Option<GprSize>)> {
    if let Some(op) = parse_cmovcc_exact(mnem) {
        return Some((op, None));
    }
    let (stem, last) = mnem.split_at_checked(mnem.len().checked_sub(1)?)?;
    let sz = match last {
        "w" => GprSize::B16,
        "l" => GprSize::B32,
        "q" => GprSize::B64,
        _ => return None,
    };
    parse_cmovcc_exact(stem).map(|op| (op, Some(sz)))
}

fn parse_setcc_opcode(mnem: &str) -> Option<u8> {
    match mnem {
        "seto" => Some(0x90),
        "setno" => Some(0x91),
        "setb" | "setc" | "setnae" => Some(0x92),
        "setae" | "setnc" | "setnb" => Some(0x93),
        "sete" | "setz" => Some(0x94),
        "setne" | "setnz" => Some(0x95),
        "setbe" | "setna" => Some(0x96),
        "seta" | "setnbe" => Some(0x97),
        "sets" => Some(0x98),
        "setns" => Some(0x99),
        "setp" | "setpe" => Some(0x9A),
        "setnp" | "setpo" => Some(0x9B),
        "setl" | "setnge" => Some(0x9C),
        "setge" | "setnl" => Some(0x9D),
        "setle" | "setng" => Some(0x9E),
        "setg" | "setnle" => Some(0x9F),
        _ => None,
    }
}

type MemSysEntry = (Option<u8>, bool, &'static [u8], u8, SysImplicit);

fn lookup_mem_sys(mnem: &str) -> Option<MemSysEntry> {
    match mnem {
        "ldmxcsr" => Some((None, false, &[0x0F, 0xAE], 2, SysImplicit::None)),
        "stmxcsr" => Some((None, false, &[0x0F, 0xAE], 3, SysImplicit::None)),
        "clflush" => Some((None, false, &[0x0F, 0xAE], 7, SysImplicit::None)),
        "clflushopt" => Some((Some(0x66), false, &[0x0F, 0xAE], 7, SysImplicit::None)),
        "prefetchrst2" => Some((None, false, &[0x0F, 0x18], 4, SysImplicit::None)),
        "fxsave" => Some((None, false, &[0x0F, 0xAE], 0, SysImplicit::None)),
        "fxsave64" => Some((None, true, &[0x0F, 0xAE], 0, SysImplicit::None)),
        "fxrstor" => Some((None, false, &[0x0F, 0xAE], 1, SysImplicit::None)),
        "fxrstor64" => Some((None, true, &[0x0F, 0xAE], 1, SysImplicit::None)),
        "xsave" => Some((None, false, &[0x0F, 0xAE], 4, SysImplicit::EaxEdx)),
        "xsave64" => Some((None, true, &[0x0F, 0xAE], 4, SysImplicit::EaxEdx)),
        "xrstor" => Some((None, false, &[0x0F, 0xAE], 5, SysImplicit::EaxEdx)),
        "xrstor64" => Some((None, true, &[0x0F, 0xAE], 5, SysImplicit::EaxEdx)),
        "xsaveopt" => Some((None, false, &[0x0F, 0xAE], 6, SysImplicit::EaxEdx)),
        "xsaveopt64" => Some((None, true, &[0x0F, 0xAE], 6, SysImplicit::EaxEdx)),
        "xsavec" => Some((None, false, &[0x0F, 0xC7], 4, SysImplicit::EaxEdx)),
        "xsavec64" => Some((None, true, &[0x0F, 0xC7], 4, SysImplicit::EaxEdx)),
        "xsaves" => Some((None, false, &[0x0F, 0xC7], 5, SysImplicit::EaxEdx)),
        "xsaves64" => Some((None, true, &[0x0F, 0xC7], 5, SysImplicit::EaxEdx)),
        "xrstors" => Some((None, false, &[0x0F, 0xC7], 3, SysImplicit::EaxEdx)),
        "xrstors64" => Some((None, true, &[0x0F, 0xC7], 3, SysImplicit::EaxEdx)),
        "aesencwide128kl" => Some((Some(0xF3), false, &[0x0F, 0x38, 0xD8], 0, SysImplicit::Xmm0To7)),
        "aesdecwide128kl" => Some((Some(0xF3), false, &[0x0F, 0x38, 0xD8], 1, SysImplicit::Xmm0To7)),
        "aesencwide256kl" => Some((Some(0xF3), false, &[0x0F, 0x38, 0xD8], 2, SysImplicit::Xmm0To7)),
        "aesdecwide256kl" => Some((Some(0xF3), false, &[0x0F, 0x38, 0xD8], 3, SysImplicit::Xmm0To7)),
        _ => None,
    }
}

/// Emits machine code for one [`SysAsmInst`].
pub(super) fn emit_sys_asm(
    asm: &mut Assembler,
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    resolve_vec: &mut dyn FnMut(AsmVecRegRef) -> Result<VecReg, CodegenError>,
    inst: &SysAsmInst,
) -> Result<(), CodegenError> {
    if let SysAsmInst::Align(align) = inst {
        asm.align_code(*align);
        return Ok(());
    }
    let enc = asm.encoder_mut();
    match inst {
        SysAsmInst::Align(_) => unreachable!(),
        SysAsmInst::Vzeroall => enc.emit_raw(&[0xC5, 0xFC, 0x77]),
        SysAsmInst::Xsetbv => enc.emit_raw(&[0x0F, 0x01, 0xD1]),
        SysAsmInst::Xend => enc.emit_raw(&[0x0F, 0x01, 0xD5]),
        SysAsmInst::Xtest => enc.emit_raw(&[0x0F, 0x01, 0xD6]),
        SysAsmInst::Xabort(imm) => enc.emit_raw(&[0xC6, 0xF8, *imm]),
        SysAsmInst::XbeginNext => enc.emit_raw(&[0xC7, 0xF8, 0x00, 0x00, 0x00, 0x00]),
        SysAsmInst::SetCc { cc_opcode, dst } => match *dst {
            AsmOperand::Reg { reg, .. } => {
                let g = resolve_gpr(reg)?;
                emit_rex_if_needed(enc, false, false, false, g.high_bit(), g.needs_rex_for_byte());
                enc.emit_raw(&[0x0F, *cc_opcode, 0xC0 | g.low3()]);
            }
            AsmOperand::MemBaseDisp { base, disp, .. } => {
                let b = resolve_gpr(base)?;
                emit_rex_if_needed(enc, false, false, false, b.high_bit(), false);
                enc.emit_raw(&[0x0F, *cc_opcode]);
                emit_mem_modrm(enc, 0, b, disp);
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "`setcc` requires GPR or memory destination",
                ));
            }
        },
        SysAsmInst::CmovCc {
            cc_opcode,
            size,
            dst,
            src,
        } => {
            let d = resolve_gpr(*dst)?;
            if *size == GprSize::B16 {
                enc.emit_raw(&[0x66]);
            }
            let w = *size == GprSize::B64;
            match *src {
                AsmOperand::Reg { reg, .. } => {
                    let s = resolve_gpr(reg)?;
                    emit_rex_if_needed(enc, w, d.high_bit(), false, s.high_bit(), false);
                    enc.emit_raw(&[0x0F, *cc_opcode, 0xC0 | (d.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_rex_if_needed(enc, w, d.high_bit(), false, b.high_bit(), false);
                    enc.emit_raw(&[0x0F, *cc_opcode]);
                    emit_mem_modrm(enc, d.low3(), b, disp);
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "`cmovcc` requires GPR or memory source",
                    ));
                }
            }
        }
        SysAsmInst::Movzx {
            dst,
            dst_size,
            src,
            src_size,
        } => {
            let d = resolve_gpr(*dst)?;
            let op = match src_size {
                GprSize::B8 => 0xB6u8,
                GprSize::B16 => 0xB7u8,
                _ => {
                    return Err(CodegenError::unsupported(
                        "`movzx` requires 8-bit or 16-bit source",
                    ));
                }
            };
            let w = *dst_size == GprSize::B64;
            match *src {
                AsmOperand::Reg { reg, .. } => {
                    let s = resolve_gpr(reg)?;
                    let force_rex = *src_size == GprSize::B8 && s.needs_rex_for_byte();
                    emit_rex_if_needed(enc, w, d.high_bit(), false, s.high_bit(), force_rex);
                    enc.emit_raw(&[0x0F, op, 0xC0 | (d.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_rex_if_needed(enc, w, d.high_bit(), false, b.high_bit(), false);
                    enc.emit_raw(&[0x0F, op]);
                    emit_mem_modrm(enc, d.low3(), b, disp);
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "`movzx` requires register or memory source",
                    ));
                }
            }
        }
        SysAsmInst::AdcSbb {
            is_sbb,
            size,
            dst,
            src,
        } => {
            let d = resolve_gpr(*dst)?;
            let s = resolve_gpr(*src)?;
            if *size == GprSize::B16 {
                enc.emit_raw(&[0x66]);
            }
            let force_rex = *size == GprSize::B8 && (d.needs_rex_for_byte() || s.needs_rex_for_byte());
            emit_rex_if_needed(
                enc,
                *size == GprSize::B64,
                s.high_bit(),
                false,
                d.high_bit(),
                force_rex,
            );
            let op = match (*is_sbb, *size) {
                (false, GprSize::B8) => 0x10u8,
                (false, _) => 0x11u8,
                (true, GprSize::B8) => 0x18u8,
                (true, _) => 0x19u8,
            };
            enc.emit_raw(&[op, 0xC0 | (s.low3() << 3) | d.low3()]);
        }
        SysAsmInst::Crc32 {
            dst,
            dst_size,
            src,
            src_size,
        } => {
            let d = resolve_gpr(*dst)?;
            let s = resolve_gpr(*src)?;
            if *src_size == GprSize::B16 {
                enc.emit_raw(&[0x66]);
            }
            enc.emit_raw(&[0xF2]);
            let w = *dst_size == GprSize::B64 || *src_size == GprSize::B64;
            let force_rex = *src_size == GprSize::B8 && s.needs_rex_for_byte();
            emit_rex_if_needed(enc, w, d.high_bit(), false, s.high_bit(), force_rex);
            let op = if *src_size == GprSize::B8 { 0xF0u8 } else { 0xF1u8 };
            enc.emit_raw(&[0x0F, 0x38, op, 0xC0 | (d.low3() << 3) | s.low3()]);
        }
        SysAsmInst::BmiVex {
            pp,
            opcode,
            rmv_order,
            w64,
            dst,
            src1,
            src2,
        } => {
            let d = resolve_gpr(*dst)?;
            let s1 = resolve_gpr(*src1)?;
            let s2 = resolve_gpr(*src2)?;
            let (rm_g, vvvv_g) = if *rmv_order { (s1, s2) } else { (s2, s1) };
            emit_vex3(
                enc,
                d.high_bit(),
                false,
                rm_g.high_bit(),
                2, // 0F38
                *w64,
                vvvv_g.enc(),
                false,
                *pp,
            );
            enc.emit_raw(&[*opcode, 0xC0 | (d.low3() << 3) | rm_g.low3()]);
        }
        SysAsmInst::TbmBextri {
            w64,
            dst,
            src,
            imm32,
        } => {
            let d = resolve_gpr(*dst)?;
            let s = resolve_gpr(*src)?;
            // XOP prefix: 8F, (~R<<7)|(~X<<6)|(~B<<5)|0x0A, (W<<7)|(0xF<<3)|(0<<2)|0
            let b1 = (u8::from(!d.high_bit()) << 7)
                | (1u8 << 6)
                | (u8::from(!s.high_bit()) << 5)
                | 0x0A;
            let b2 = (u8::from(*w64) << 7) | (0x0Fu8 << 3);
            enc.emit_raw(&[0x8F, b1, b2, 0x10, 0xC0 | (d.low3() << 3) | s.low3()]);
            enc.emit_raw(&imm32.to_le_bytes());
        }
        SysAsmInst::RdRandSeed { is_seed, size, dst } => {
            let d = resolve_gpr(*dst)?;
            if *size == GprSize::B16 {
                enc.emit_raw(&[0x66]);
            }
            emit_rex_if_needed(enc, *size == GprSize::B64, false, false, d.high_bit(), false);
            let ext = if *is_seed { 7u8 } else { 6u8 };
            enc.emit_raw(&[0x0F, 0xC7, 0xC0 | (ext << 3) | d.low3()]);
        }
        SysAsmInst::MemSys {
            prefix,
            rex_w,
            opcodes,
            modrm_ext,
            mem,
            ..
        } => {
            let AsmOperand::MemBaseDisp { base, disp, .. } = *mem else {
                return Err(CodegenError::unsupported("system op requires memory operand"));
            };
            let b = resolve_gpr(base)?;
            if let Some(p) = prefix {
                enc.emit_raw(&[*p]);
            }
            emit_rex_if_needed(enc, *rex_w, false, false, b.high_bit(), false);
            enc.emit_raw(opcodes);
            emit_mem_modrm(enc, *modrm_ext, b, disp);
        }
        SysAsmInst::Movrs { size, dst, mem } => {
            let d = resolve_gpr(*dst)?;
            let AsmOperand::MemBaseDisp { base, disp, .. } = *mem else {
                return Err(CodegenError::unsupported("`movrs` requires memory operand"));
            };
            let b = resolve_gpr(base)?;
            if *size == GprSize::B16 {
                enc.emit_raw(&[0x66]);
            }
            let force_rex = *size == GprSize::B8 && d.needs_rex_for_byte();
            emit_rex_if_needed(
                enc,
                *size == GprSize::B64,
                d.high_bit(),
                false,
                b.high_bit(),
                force_rex,
            );
            let op = if *size == GprSize::B8 { 0x8Au8 } else { 0x8Bu8 };
            enc.emit_raw(&[0x0F, 0x38, op]);
            emit_mem_modrm(enc, d.low3(), b, disp);
        }
        SysAsmInst::EncodeKey { is_256, dst, src } => {
            let d = resolve_gpr(*dst)?;
            let s = resolve_gpr(*src)?;
            enc.emit_raw(&[0xF3]);
            emit_rex_if_needed(enc, false, d.high_bit(), false, s.high_bit(), false);
            let op = if *is_256 { 0xFBu8 } else { 0xFAu8 };
            enc.emit_raw(&[0x0F, 0x38, op, 0xC0 | (d.low3() << 3) | s.low3()]);
        }
        SysAsmInst::LoadIwKey { src1, src2 } => {
            let r1 = resolve_vec(*src1)?;
            let r2 = resolve_vec(*src2)?;
            require_low16_vec(r1, "`loadiwkey`")?;
            require_low16_vec(r2, "`loadiwkey`")?;
            enc.emit_raw(&[0xF3]);
            emit_rex_if_needed(enc, false, r1.bit3(), false, r2.bit3(), false);
            enc.emit_raw(&[0x0F, 0x38, 0xDC, 0xC0 | (r1.low3() << 3) | r2.low3()]);
        }
        SysAsmInst::AesKl { opcode, dst, mem } => {
            let d = resolve_vec(*dst)?;
            require_low16_vec(d, "`aes*kl`")?;
            let AsmOperand::MemBaseDisp { base, disp, .. } = *mem else {
                return Err(CodegenError::unsupported("`aes*kl` requires memory operand"));
            };
            let b = resolve_gpr(base)?;
            enc.emit_raw(&[0xF3]);
            emit_rex_if_needed(enc, false, d.bit3(), false, b.high_bit(), false);
            enc.emit_raw(&[0x0F, 0x38, *opcode]);
            emit_mem_modrm(enc, d.low3(), b, disp);
        }
        SysAsmInst::TableEncoded { bytes, .. } => {
            enc.emit_raw(bytes);
        }
        SysAsmInst::DeferredTable(def) => {
            super::asm::asm_late::emit_deferred_table(asm, resolve_gpr, resolve_vec, def)?;
        }
    }
    Ok(())
}

fn parse_x86_align_directive(
    mnem: &str,
    raw_operands: &[&str],
    slots: &[ArgSlot],
) -> Result<SysAsmInst, CodegenError> {
    let tok = raw_operands[0].trim();
    let raw = if let Some((idx, None)) = super::asm::parse_placeholder(tok) {
        match slots.get(idx) {
            Some(ArgSlot::Const(v)) => u32::try_from(*v)
                .map_err(|_| CodegenError::unsupported("inline asm alignment out of range"))?,
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm alignment placeholder requires a `const` operand",
                ));
            }
        }
    } else if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
            .map_err(|_| CodegenError::unsupported(&format!("invalid inline asm alignment `{tok}`")))?
    } else {
        tok.parse::<u32>()
            .map_err(|_| CodegenError::unsupported(&format!("invalid inline asm alignment `{tok}`")))?
    };
    let bytes = match mnem {
        ".p2align" => {
            if raw > 12 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `.p2align {raw}` exceeds 4096-byte alignment"
                )));
            }
            1u32 << raw
        }
        ".balign" => {
            if raw == 0 {
                1
            } else if !raw.is_power_of_two() || raw > 4096 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `.balign {raw}` must be a power of two <= 4096"
                )));
            } else {
                raw
            }
        }
        _ => unreachable!(),
    };
    if bytes > 1 && raw_operands[1..].iter().any(|s| !s.trim().is_empty()) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnem}` custom fill or max-skip is not supported"
        )));
    }
    Ok(SysAsmInst::Align(bytes))
}

#[cfg(test)]
mod tests {
    use super::super::asm_x86_ext::{emit_ext_asm, try_parse_ext_statement};
    use crate::enc::Assembler;
    use crate::enc::regs::VecReg;
    use crate::vcode::{AsmPrefixes, AsmRegRef, AsmVecRegRef, MKind};
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, InstFlags, ModuleBuilder, Opcode,
        TargetSpec, TypeId,
    };
    use wz_target::{CpuFeatures, ObjectFormat, X86_64Features};

    fn parse_and_emit_one(stmt: &str) -> Result<Vec<u8>, crate::CodegenError> {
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
        let inst = try_parse_ext_statement(&mnem, None, &raw_ops, AsmPrefixes::default(), false, &[], false, false)?
            .expect("expected ext asm inst");
        let mut asm = Assembler::new();
        let mut rg = |r: AsmRegRef| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            AsmRegRef::Op(_) => unreachable!(),
        };
        let mut rv = |v: AsmVecRegRef| match v {
            AsmVecRegRef::Fixed(vr) => Ok(vr),
            AsmVecRegRef::Op(_) => unreachable!(),
        };
        emit_ext_asm(&mut asm, &mut rg, &mut rv, &inst)?;
        Ok(asm.encoder().bytes().to_vec())
    }

    #[test]
    fn evex_disp8_compression_and_gather_duplicate_and_low16_fail_closed() {
        // EVEX 512-bit Full-tuple compressed disp8 (N=64) matches clang bit-for-bit.
        assert_eq!(
            parse_and_emit_one("vaesenc zmm5, zmm11, [r11 + 64]").unwrap(),
            vec![0x62, 0xd2, 0x25, 0x48, 0xdc, 0x6b, 0x01]
        );
        assert_eq!(
            parse_and_emit_one("vaesenc zmm5, zmm11, [r11 + 16]").unwrap(),
            vec![0x62, 0xd2, 0x25, 0x48, 0xdc, 0xab, 0x10, 0x00, 0x00, 0x00]
        );
        assert_eq!(
            parse_and_emit_one("vaesenc zmm5, zmm11, [rbp]").unwrap(),
            vec![0x62, 0xf2, 0x25, 0x48, 0xdc, 0x6d, 0x00]
        );

        // Duplicate literal vector regs in gather must be rejected at parse time.
        assert!(parse_and_emit_one("vpgatherdd xmm5, [r11 + xmm5*4], xmm13").is_err());
        assert!(parse_and_emit_one("vpgatherdd xmm5, [r11 + xmm12*4], xmm5").is_err());
        assert!(parse_and_emit_one("vpgatherdd xmm5, [r11 + xmm12*4], xmm12").is_err());

        // Non-EVEX emitters fail closed (never truncate mod-16) if handed xmm16..31.
        let mut asm = Assembler::new();
        let mut rg = |r: AsmRegRef| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            AsmRegRef::Op(_) => unreachable!(),
        };
        let mut rv_hi = |_: AsmVecRegRef| Ok(VecReg::new(19));
        let inst = try_parse_ext_statement(
            "aesenc",
            None,
            &["xmm5", "xmm13"],
            AsmPrefixes::default(),
            false,
            &[],
            false,
            false,
        )
        .unwrap()
        .unwrap();
        assert!(emit_ext_asm(&mut asm, &mut rg, &mut rv_hi, &inst).is_err());
    }

    #[test]
    fn x86_64_v4_avx512vl_never_assigns_xmm16_31_to_non_evex_inline_asm() {
        let mut feats = X86_64Features::x86_64_v4();
        feats.avx2 = true;
        feats.avx512f = true;
        feats.avx512vl = true;

        for (triple, cc, fmt, is_win) in [
            ("x86_64-unknown-linux-gnu", CallingConv::C, ObjectFormat::Elf, false),
            ("x86_64-pc-windows-msvc", CallingConv::Win64, ObjectFormat::Coff, true),
        ] {
            let mut target = TargetSpec::parse(triple).unwrap();
            target.features = CpuFeatures::X86_64(feats);

            let mut mb = ModuleBuilder::new(target);
            // 10 live vector values (>6 on Win64, >7 on SysV64) force AVX-512VL allocator
            // into `xmm16..31` / `ymm16..31` pressure before/across our non-EVEX inline asm!
            let fid = mb.declare_function(
                "v4_pressure",
                vec![
                    TypeId::PTR,
                    TypeId::V128_I32,
                    TypeId::V128_I32,
                    TypeId::V256_I32,
                    TypeId::V256_I32,
                ],
                vec![TypeId::V256_I32],
                cc,
            );
            {
                let mut fb = mb.build_function(fid);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let p = fb.param(0);
                let x0 = fb.param(1);
                let x1 = fb.param(2);
                let y0 = fb.param(3);
                let y1 = fb.param(4);

                // Build 8 more live vectors so >= 10 vector values are simultaneously live.
                let x2 = fb.binop(Opcode::Add, InstFlags::NONE, x0, x1);
                let x3 = fb.binop(Opcode::Xor, InstFlags::NONE, x2, x0);
                let x4 = fb.binop(Opcode::Sub, InstFlags::NONE, x3, x1);
                let y2 = fb.binop(Opcode::Add, InstFlags::NONE, y0, y1);
                let y3 = fb.binop(Opcode::Xor, InstFlags::NONE, y2, y0);
                let y4 = fb.binop(Opcode::Sub, InstFlags::NONE, y3, y1);
                let y5 = fb.binop(Opcode::Add, InstFlags::NONE, y4, y2);
                let y6 = fb.binop(Opcode::Xor, InstFlags::NONE, y5, y3);

                // 1. LegacyVec (`aesenc` on XMM)
                let aes_out = fb
                    .inline_asm(
                        AsmData {
                            template: "aesenc {0}, {1}".to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "xmm_reg".to_owned(),
                                    in_value: x4,
                                    out_ty: TypeId::V128_I32,
                                },
                                AsmOperandKind::In {
                                    constraint: "xmm_reg".to_owned(),
                                    value: x3,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: AsmOptions {
                                pure_asm: true,
                                nomem: true,
                                nostack: true,
                                preserves_flags: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V128_I32,
                    )
                    .unwrap();

                // 2. VexVec (`vpsllvd` on YMM)
                let sh_out = fb
                    .inline_asm(
                        AsmData {
                            template: "vpsllvd {0}, {1}, {2}".to_owned(),
                            operands: vec![
                                AsmOperandKind::LateOut {
                                    constraint: "ymm_reg".to_owned(),
                                    ty: TypeId::V256_I32,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y6,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y5,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: AsmOptions {
                                pure_asm: true,
                                nomem: true,
                                nostack: true,
                                preserves_flags: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V256_I32,
                    )
                    .unwrap();

                // 3. VexGather (`vpgatherdd` on YMM)
                let g_tok = fb
                    .inline_asm(
                        AsmData {
                            template: "vpgatherdd {0}, [{2} + {3}*4], {1}".to_owned(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "ymm_reg".to_owned(),
                                    in_value: sh_out,
                                    out_ty: TypeId::V256_I32,
                                },
                                AsmOperandKind::InOut {
                                    constraint: "ymm_reg".to_owned(),
                                    in_value: y4,
                                    out_ty: TypeId::V256_I32,
                                },
                                AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: p,
                                },
                                AsmOperandKind::In {
                                    constraint: "ymm_reg".to_owned(),
                                    value: y3,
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

                // Keep all earlier vectors live across all 3 inline asms!
                let acc0 = fb.binop(Opcode::Add, InstFlags::NONE, g_out, y0);
                let acc1 = fb.binop(Opcode::Add, InstFlags::NONE, acc0, y1);
                let acc2 = fb.binop(Opcode::Add, InstFlags::NONE, acc1, y2);
                let acc3 = fb.binop(Opcode::Add, InstFlags::NONE, acc2, y3);
                let acc4 = fb.binop(Opcode::Add, InstFlags::NONE, acc3, y4);
                let acc5 = fb.binop(Opcode::Add, InstFlags::NONE, acc4, y5);
                let acc6 = fb.binop(Opcode::Add, InstFlags::NONE, acc5, y6);
                // Keep XMM values live too by folding into a dummy store at [p].
                let xsum = fb.binop(Opcode::Add, InstFlags::NONE, aes_out, x2);
                fb.store(p, xsum, 16);
                fb.ret(&[acc6]);
                fb.finish();
            }

            let module = mb.finish();
            let func = module.defined_func(fid).unwrap();
            let mi = crate::isel::ModuleInfo::new(
                &module,
                vec![crate::enc::SymRef(0)],
                vec![],
                vec![],
                1,
            );
            let lowered = crate::isel::lower_function(&mi, func).expect("lower_function failed");
            let env = if is_win {
                crate::regs::win64_env(feats, true)
            } else {
                crate::regs::sysv64_env(feats, true)
            };
            let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc failed");
            wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify failed");

            // Assert every non-EVEX InlineAsm vector operand was allocated in 0..15!
            for (idx, min) in lowered.vcode.insts.iter().enumerate() {
                if let MKind::InlineAsm(data) = &min.kind
                    && data
                        .insts
                        .iter()
                        .any(super::super::asm_x86_ext::inst_requires_low16_vec)
                {
                    let allocs = alloc.inst_allocs(wz_regalloc::Inst(idx as u32));
                    let ops = lowered.vcode.inst_ops(wz_regalloc::Inst(idx as u32));
                    for (op, &preg) in ops.iter().zip(allocs.iter()) {
                        if matches!(op, wz_regalloc::Operand::EarlyClobber(_, wz_regalloc::Constraint::Fixed(p)) if crate::regs::vec_reg_of(*p).is_some_and(|(v, _)| v.bit4())) {
                            continue;
                        }
                        if let Some((vr, _)) = crate::regs::vec_reg_of(preg) {
                            assert!(
                                !vr.bit4(),
                                "{triple}: non-EVEX inline asm operand allocated high reg xmm/ymm{}",
                                vr.enc()
                            );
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
                format: fmt,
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
                .expect("emit_function on x86_64_v4 failed");
            assert!(!emitted.bytes.is_empty());
        }
    }

    fn parse_and_emit_syntax(stmt: &str, att_syntax: bool) -> Result<Vec<u8>, crate::CodegenError> {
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
            att_syntax,
            &[],
            false,
            false,
        )?
        .expect("expected ext asm inst");
        let mut asm = Assembler::new();
        let mut rg = |r: AsmRegRef| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            AsmRegRef::Op(_) => unreachable!(),
        };
        let mut rv = |v: AsmVecRegRef| match v {
            AsmVecRegRef::Fixed(vr) => Ok(vr),
            AsmVecRegRef::Op(_) => unreachable!(),
        };
        emit_ext_asm(&mut asm, &mut rg, &mut rv, &inst)?;
        Ok(asm.encoder().bytes().to_vec())
    }

    #[test]
    fn cmovcc_all_conditions_sizes_mem_att_and_fail_closed() {
        // Every Intel/AT&T condition alias maps to the exact `0F 4x` opcode.
        let cc_cases: &[(&str, u8)] = &[
            ("cmovo", 0x40),
            ("cmovno", 0x41),
            ("cmovb", 0x42),
            ("cmovc", 0x42),
            ("cmovnae", 0x42),
            ("cmovae", 0x43),
            ("cmovnb", 0x43),
            ("cmovnc", 0x43),
            ("cmove", 0x44),
            ("cmovz", 0x44),
            ("cmovne", 0x45),
            ("cmovnz", 0x45),
            ("cmovbe", 0x46),
            ("cmovna", 0x46),
            ("cmova", 0x47),
            ("cmovnbe", 0x47),
            ("cmovs", 0x48),
            ("cmovns", 0x49),
            ("cmovp", 0x4A),
            ("cmovpe", 0x4A),
            ("cmovnp", 0x4B),
            ("cmovpo", 0x4B),
            ("cmovl", 0x4C),
            ("cmovnge", 0x4C),
            ("cmovge", 0x4D),
            ("cmovnl", 0x4D),
            ("cmovle", 0x4E),
            ("cmovng", 0x4E),
            ("cmovg", 0x4F),
            ("cmovnle", 0x4F),
        ];
        for &(mnem, op) in cc_cases {
            // 32-bit: `cmovcc eax, ecx` -> `0F op C1`
            assert_eq!(
                parse_and_emit_one(&format!("{mnem} eax, ecx")).unwrap(),
                vec![0x0F, op, 0xC1],
                "32-bit {mnem}"
            );
            // 64-bit: `cmovcc rax, rcx` -> `48 0F op C1`
            assert_eq!(
                parse_and_emit_one(&format!("{mnem} rax, rcx")).unwrap(),
                vec![0x48, 0x0F, op, 0xC1],
                "64-bit {mnem}"
            );
            // 16-bit: `cmovcc ax, cx` -> `66 0F op C1`
            assert_eq!(
                parse_and_emit_one(&format!("{mnem} ax, cx")).unwrap(),
                vec![0x66, 0x0F, op, 0xC1],
                "16-bit {mnem}"
            );
        }

        // High GPRs (REX.R / REX.B) and memory forms (SIB for rsp, disp8=0 for rbp).
        assert_eq!(
            parse_and_emit_one("cmovz r8d, r9d").unwrap(),
            vec![0x45, 0x0F, 0x44, 0xC1]
        );
        assert_eq!(
            parse_and_emit_one("cmovnz r10, qword ptr [r11 + 8]").unwrap(),
            vec![0x4D, 0x0F, 0x45, 0x53, 0x08]
        );
        assert_eq!(
            parse_and_emit_one("cmovz eax, dword ptr [rsp]").unwrap(),
            vec![0x0F, 0x44, 0x04, 0x24]
        );
        assert_eq!(
            parse_and_emit_one("cmovz ax, word ptr [rbp]").unwrap(),
            vec![0x66, 0x0F, 0x44, 0x45, 0x00]
        );

        // AT&T syntax (reversed operands, optional w/l/q suffix, including `cmovll`/`cmovbq`).
        assert_eq!(
            parse_and_emit_syntax("cmovzq %rcx, %rax", true).unwrap(),
            vec![0x48, 0x0F, 0x44, 0xC1]
        );
        assert_eq!(
            parse_and_emit_syntax("cmovzl %ecx, %eax", true).unwrap(),
            vec![0x0F, 0x44, 0xC1]
        );
        assert_eq!(
            parse_and_emit_syntax("cmovzw %cx, %ax", true).unwrap(),
            vec![0x66, 0x0F, 0x44, 0xC1]
        );
        assert_eq!(
            parse_and_emit_syntax("cmovll %ecx, %eax", true).unwrap(),
            vec![0x0F, 0x4C, 0xC1]
        );
        assert_eq!(
            parse_and_emit_syntax("cmovbq 8(%r11), %r10", true).unwrap(),
            vec![0x4D, 0x0F, 0x42, 0x53, 0x08]
        );

        // Fail-closed on invalid operand sizes / forms.
        assert!(parse_and_emit_one("cmovz al, cl").is_err());
        assert!(parse_and_emit_one("cmovz rax, ecx").is_err());
        assert!(parse_and_emit_one("cmovz rax, 1").is_err());
        assert!(parse_and_emit_one("cmovz [rax], rbx").is_err());
        assert!(parse_and_emit_one("cmovz rax, dword ptr [rbx]").is_err());
        assert!(parse_and_emit_syntax("cmovzq %ecx, %eax", true).is_err());
    }

    #[test]
    fn table_encoded_collects_literal_fixed_regs_and_wide_avx_usage() {
        use super::*;
        let mulx_inst = try_parse_table_fallback("mulx r8, r9, r10", AsmPrefixes::default(), false)
            .expect("mulx must parse via table fallback");
        let crate::vcode::AsmInst::Ext(super::super::asm_x86_ext::ExtAsmInst::Sys(ref mulx_sys)) =
            mulx_inst
        else {
            panic!("expected TableEncoded SysAsmInst");
        };
        let mut gprs = PRegSet::empty();
        let mut vec_banks = 0u32;
        let mut uses_wide_avx = false;
        collect_sys_literal_fixed_regs(mulx_sys, &mut gprs, &mut vec_banks, &mut uses_wide_avx);
        for g in [Gpr::R8, Gpr::R9, Gpr::R10, Gpr::Rdx] {
            assert!(gprs.contains(preg_gpr(g)), "missing {g:?} in mulx usage");
        }
        assert!(!uses_wide_avx);

        let avx512_inst = try_parse_table_fallback(
            "vaddph zmm0 {k1}{z}, zmm1, zmm2, {rn-sae}",
            AsmPrefixes::default(),
            false,
        )
        .expect("vaddph must parse via table fallback");
        let crate::vcode::AsmInst::Ext(super::super::asm_x86_ext::ExtAsmInst::Sys(ref avx512_sys)) =
            avx512_inst
        else {
            panic!("expected TableEncoded SysAsmInst");
        };
        let mut gprs2 = PRegSet::empty();
        let mut vec_banks2 = 0u32;
        let mut uses_wide_avx2 = false;
        collect_sys_literal_fixed_regs(
            avx512_sys,
            &mut gprs2,
            &mut vec_banks2,
            &mut uses_wide_avx2,
        );
        assert_eq!(vec_banks2 & 0b111, 0b111, "zmm0..zmm2 banks must be marked");
        assert!(uses_wide_avx2, "zmm EVEX instruction must set uses_wide_avx");
        if let SysAsmInst::TableEncoded { usage, .. } = avx512_sys {
            assert!(usage.uses_kreg, "masked EVEX instruction must set uses_kreg");
        }
    }

    #[test]
    fn p2align_and_balign_parse_and_emit_nop_alignment() {
        use super::{SysAsmInst, emit_sys_asm, try_parse_sys_statement};

        let p2 = try_parse_sys_statement(".p2align", None, &["6"], false, &[])
            .unwrap()
            .expect(".p2align 6 must parse");
        assert_eq!(p2, SysAsmInst::Align(64));
        let ba = try_parse_sys_statement(".balign", None, &["32"], true, &[])
            .unwrap()
            .expect(".balign 32 must parse in AT&T syntax");
        assert_eq!(ba, SysAsmInst::Align(32));

        let mut asm = Assembler::new();
        asm.nop_len(1);
        let mut no_gpr = |_| unreachable!();
        let mut no_vec = |_| unreachable!();
        emit_sys_asm(&mut asm, &mut no_gpr, &mut no_vec, &p2).unwrap();
        asm.ret();
        let out = asm.finish(wz_target::ObjectFormat::Elf).unwrap();
        assert_eq!(out.align, 64);
        assert_eq!(out.bytes.len(), 65);
        assert_eq!(out.bytes[64], 0xC3);
    }
}
