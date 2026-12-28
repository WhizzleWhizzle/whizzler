//! Milestone 3B extended x86-64 inline assembly parser:
//! - String ops (`movs*`/`stos*`/`lods*`/`cmps*`/`scas*` with `rep`/`repe`/`repz`/`repne`/`repnz`)
//! - Atomics & system (`cmpxchg16b`/`cmpxchg8b`, `syscall`, `sysenter`, `rdpid`, `rdfsbase`..`wrgsbase`,
//!   `endbr64`/`endbr32`, `cbw`/`cwde`/`cdqe`/`cwd`/`cdq`/`cqo`, `pushfq`/`popfq`, `sahf`/`lahf`,
//!   `stc`/`clc`/`cmc`, `movbe`, `prefetch*`, `clflush*`, `clwb`, `xsave*`/`xrstor*`)
//! - Bit/Shift/Sign-Ext/BMI1/BMI2/ADX (`movsx`/`movsxd`/`movzx` + AT&T `movs*`/`movz*`, `movabs*`,
//!   `bt`, `shld`/`shrd`, `adcx`/`adox`, `adc`/`sbb`, `mulx`, `rorx`, `shlx`/`shrx`/`sarx`,
//!   `andn`, `blsi`/`blsmsk`/`blsr`, `bzhi`, `pdep`/`pext`, `bextr`)
//! - AVX-512 opmask ALU (`kmov*` mem, `kadd*`/`kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`knot*`/
//!   `kshiftl*`/`kshiftr*`/`kortest*`/`ktest*`/`kunpck*`)
//! - Extended-memory `cmovcc` / `setcc`.

use wz_regalloc::PRegSet;

use crate::CodegenError;
use crate::enc::regs::{Cc, Gpr, GprSize, KReg};
use crate::regs::{preg_gpr, preg_k};
use crate::vcode::{
    AsmBmi1UnOp, AsmBmiOp, AsmCacheOp, AsmExt2Inst, AsmFsGsBaseOp, AsmKBinOp, AsmKUnOp,
    AsmKUnpckKind, AsmKWidth, AsmOpEx, AsmPrefixes, AsmRegRef, AsmRepPrefix, AsmShiftCount,
    AsmStringOp, AsmZeroExt2Op,
};

use super::asm_x86_cf::{
    LabelTable, parse_cc_suffix, parse_mem_ex, parse_operand_ex, record_mem_literal_gprs,
    record_opex_literal_regs,
};
use super::{ArgSlot, split_operands};

fn parse_kreg(raw: &str, att_syntax: bool, slots: &[ArgSlot]) -> Option<u8> {
    let t = raw.trim();
    let s = if att_syntax {
        t.strip_prefix("%%").or_else(|| t.strip_prefix('%')).unwrap_or(t)
    } else {
        t
    };
    if let Some((idx, None)) = super::parse_placeholder(s)
        && let Some(ArgSlot::FixedKReg(k)) = slots.get(idx).copied()
    {
        return Some(k.enc());
    }
    let lower = s.to_ascii_lowercase();
    let rest = lower.strip_prefix('k')?;
    if rest.len() == 1 {
        let d = rest.as_bytes()[0];
        if (b'0'..=b'7').contains(&d) {
            return Some(d - b'0');
        }
    }
    None
}

fn parse_kwidth(ch: u8) -> Option<AsmKWidth> {
    match ch {
        b'b' => Some(AsmKWidth::B),
        b'w' => Some(AsmKWidth::W),
        b'd' => Some(AsmKWidth::D),
        b'q' => Some(AsmKWidth::Q),
        _ => None,
    }
}

fn parse_string_op(mnem: &str) -> Option<(AsmStringOp, GprSize)> {
    let bytes = mnem.as_bytes();
    if bytes.len() != 5 {
        return None;
    }
    let op = match &mnem[..4] {
        "movs" => AsmStringOp::Movs,
        "stos" => AsmStringOp::Stos,
        "lods" => AsmStringOp::Lods,
        "cmps" => AsmStringOp::Cmps,
        "scas" => AsmStringOp::Scas,
        _ => return None,
    };
    let size = match bytes[4] {
        b'b' => GprSize::B8,
        b'w' => GprSize::B16,
        b'd' | b'l' => GprSize::B32,
        b'q' => GprSize::B64,
        _ => return None,
    };
    Some((op, size))
}

fn parse_zero_ext2(mnem: &str) -> Option<AsmZeroExt2Op> {
    match mnem {
        "syscall" => Some(AsmZeroExt2Op::Syscall),
        "sysenter" => Some(AsmZeroExt2Op::Sysenter),
        "endbr64" => Some(AsmZeroExt2Op::Endbr64),
        "endbr32" => Some(AsmZeroExt2Op::Endbr32),
        "cbw" | "cbtw" => Some(AsmZeroExt2Op::Cbw),
        "cwde" | "cwtl" => Some(AsmZeroExt2Op::Cwde),
        "cdqe" | "cltq" => Some(AsmZeroExt2Op::Cdqe),
        "cwd" | "cwtd" => Some(AsmZeroExt2Op::Cwd),
        "cdq" | "cltd" => Some(AsmZeroExt2Op::Cdq),
        "cqo" | "cqto" => Some(AsmZeroExt2Op::Cqo),
        "pushfq" | "pushf" => Some(AsmZeroExt2Op::Pushfq),
        "popfq" | "popf" => Some(AsmZeroExt2Op::Popfq),
        "pushfw" => Some(AsmZeroExt2Op::Pushfw),
        "popfw" => Some(AsmZeroExt2Op::Popfw),
        "sahf" => Some(AsmZeroExt2Op::Sahf),
        "lahf" => Some(AsmZeroExt2Op::Lahf),
        "stc" => Some(AsmZeroExt2Op::Stc),
        "clc" => Some(AsmZeroExt2Op::Clc),
        "cmc" => Some(AsmZeroExt2Op::Cmc),
        _ => None,
    }
}

fn strip_wlq_suffix(mnem: &str, base: &str) -> Option<Option<GprSize>> {
    if mnem == base {
        return Some(None);
    }
    let tail = mnem.strip_prefix(base)?;
    match tail {
        "w" => Some(Some(GprSize::B16)),
        "l" => Some(Some(GprSize::B32)),
        "q" => Some(Some(GprSize::B64)),
        _ => None,
    }
}

fn strip_lq_suffix(mnem: &str, base: &str) -> Option<Option<GprSize>> {
    if mnem == base {
        return Some(None);
    }
    let tail = mnem.strip_prefix(base)?;
    match tail {
        "l" => Some(Some(GprSize::B32)),
        "q" => Some(Some(GprSize::B64)),
        _ => None,
    }
}

fn strip_bwlq_suffix(mnem: &str, base: &str) -> Option<Option<GprSize>> {
    if mnem == base {
        return Some(None);
    }
    let tail = mnem.strip_prefix(base)?;
    match tail {
        "b" => Some(Some(GprSize::B8)),
        "w" => Some(Some(GprSize::B16)),
        "l" => Some(Some(GprSize::B32)),
        "q" => Some(Some(GprSize::B64)),
        _ => None,
    }
}

fn parse_explicit_mov_extend(mnem: &str) -> Option<(bool, GprSize, GprSize)> {
    match mnem {
        "movsbw" => Some((true, GprSize::B8, GprSize::B16)),
        "movsbl" => Some((true, GprSize::B8, GprSize::B32)),
        "movsbq" => Some((true, GprSize::B8, GprSize::B64)),
        "movswl" => Some((true, GprSize::B16, GprSize::B32)),
        "movswq" => Some((true, GprSize::B16, GprSize::B64)),
        "movslq" => Some((true, GprSize::B32, GprSize::B64)),
        "movzbw" => Some((false, GprSize::B8, GprSize::B16)),
        "movzbl" => Some((false, GprSize::B8, GprSize::B32)),
        "movzbq" => Some((false, GprSize::B8, GprSize::B64)),
        "movzwl" => Some((false, GprSize::B16, GprSize::B32)),
        "movzwq" => Some((false, GprSize::B16, GprSize::B64)),
        _ => None,
    }
}

fn parse_cmovcc_mnem(mnem: &str) -> Option<(Cc, Option<GprSize>)> {
    let rest = mnem.strip_prefix("cmov")?;
    if let Some(cc) = parse_cc_suffix(rest) {
        return Some((cc, None));
    }
    let (stem, last) = rest.split_at_checked(rest.len().checked_sub(1)?)?;
    let sz = match last {
        "w" => GprSize::B16,
        "l" => GprSize::B32,
        "q" => GprSize::B64,
        _ => return None,
    };
    parse_cc_suffix(stem).map(|cc| (cc, Some(sz)))
}

fn parse_setcc_mnem(mnem: &str) -> Option<Cc> {
    let rest = mnem.strip_prefix("set")?;
    parse_cc_suffix(rest)
}

fn parse_imm8_ex(op: AsmOpEx, mnem: &str) -> Result<u8, CodegenError> {
    let AsmOpEx::Imm(v) = op else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnem}` requires imm8 operand"
        )));
    };
    u8::try_from(v)
        .or_else(|_| i8::try_from(v).map(|x| x as u8))
        .map_err(|_| CodegenError::unsupported(&format!("inline asm `{mnem}` imm8 out of range")))
}

/// Attempts to parse a Milestone 3B extended x86-64 inline assembly statement.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_parse_ext2_statement(
    stmt: &str,
    prefixes: AsmPrefixes,
    rep: Option<AsmRepPrefix>,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
) -> Result<Option<AsmExt2Inst>, CodegenError> {
    let split_at = stmt.find(char::is_whitespace).unwrap_or(stmt.len());
    let lower_mnem = stmt[..split_at].to_ascii_lowercase();
    let m = lower_mnem.as_str();
    let rest = stmt[split_at..].trim();

    if matches!(m, "{evex}" | "{vex}") {
        return Ok(None);
    }

    // -------------------------------------------------------------------------
    // 0-operand instructions: string ops + system/CET/sign-ext/flag ops
    // -------------------------------------------------------------------------
    if rest.is_empty() {
        if let Some((op, size)) = parse_string_op(m) {
            if !prefixes.is_empty() {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `lock`/HLE prefix invalid on string op `{stmt}`"
                )));
            }
            if rep == Some(AsmRepPrefix::Repne)
                && !matches!(op, AsmStringOp::Cmps | AsmStringOp::Scas)
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `repne`/`repnz` only valid on `cmps*`/`scas*` in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::String { rep, op, size }));
        }
        if let Some(z) = parse_zero_ext2(m) {
            if !prefixes.is_empty() || rep.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm prefix invalid on 0-operand instruction `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::Zero(z)));
        }
        return Ok(None);
    }

    // No non-string instruction accepts `rep*`.
    if rep.is_some() {
        return Ok(None);
    }

    let raw_ops = split_operands(rest);

    // -------------------------------------------------------------------------
    // 1-operand instructions
    // -------------------------------------------------------------------------
    if raw_ops.len() == 1 {
        // `cmpxchg16b` / `cmpxchg8b` (with optional `lock` + HLE)
        if matches!(m, "cmpxchg16b" | "cmpxchg8b") {
            if !prefixes.is_empty() && !prefixes.lock {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm HLE prefix on `{m}` requires `lock` in `{stmt}`"
                )));
            }
            let Some(mem) = parse_mem_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)? else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires memory operand in `{stmt}`"
                )));
            };
            return Ok(Some(if m == "cmpxchg16b" {
                AsmExt2Inst::Cmpxchg16b { mem, prefixes }
            } else {
                AsmExt2Inst::Cmpxchg8b { mem, prefixes }
            }));
        }

        if !prefixes.is_empty() {
            return Ok(None);
        }

        // `rdpid r64`
        if m == "rdpid" {
            let op = parse_operand_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg {
                reg,
                size: GprSize::B64,
            } = op
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `rdpid` requires 64-bit GPR operand in `{stmt}`"
                )));
            };
            return Ok(Some(AsmExt2Inst::Rdpid { dst: reg }));
        }

        // `rdfsbase` / `rdgsbase` / `wrfsbase` / `wrgsbase` (+ AT&T `l`/`q`)
        for (base, fop) in [
            ("rdfsbase", AsmFsGsBaseOp::Rdfsbase),
            ("rdgsbase", AsmFsGsBaseOp::Rdgsbase),
            ("wrfsbase", AsmFsGsBaseOp::Wrfsbase),
            ("wrgsbase", AsmFsGsBaseOp::Wrgsbase),
        ] {
            if let Some(sz_hint) = strip_lq_suffix(m, base) {
                let op = parse_operand_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)?;
                let AsmOpEx::Reg { reg, size } = op else {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires 32/64-bit GPR operand in `{stmt}`"
                    )));
                };
                let eff = sz_hint.unwrap_or(size);
                if !matches!(eff, GprSize::B32 | GprSize::B64) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires 32/64-bit GPR operand in `{stmt}`"
                    )));
                }
                return Ok(Some(AsmExt2Inst::FsGsBase {
                    op: fop,
                    size: eff,
                    reg,
                }));
            }
        }

        // Cache / prefetch / XSAVE instructions with full `AsmMem`
        if let Some(cop) = match m {
            "prefetchnta" => Some(AsmCacheOp::PrefetchNta),
            "prefetcht0" => Some(AsmCacheOp::PrefetchT0),
            "prefetcht1" => Some(AsmCacheOp::PrefetchT1),
            "prefetcht2" => Some(AsmCacheOp::PrefetchT2),
            "prefetchw" => Some(AsmCacheOp::PrefetchW),
            "clflush" => Some(AsmCacheOp::Clflush),
            "clflushopt" => Some(AsmCacheOp::Clflushopt),
            "clwb" => Some(AsmCacheOp::Clwb),
            "xsave" => Some(AsmCacheOp::Xsave),
            "xsave64" => Some(AsmCacheOp::Xsave64),
            "xrstor" => Some(AsmCacheOp::Xrstor),
            "xrstor64" => Some(AsmCacheOp::Xrstor64),
            _ => None,
        } {
            let Some(mem) = parse_mem_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)? else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires memory operand in `{stmt}`"
                )));
            };
            return Ok(Some(AsmExt2Inst::Cache { op: cop, mem }));
        }

        // Extended-memory `setcc`
        if let Some(cc) = parse_setcc_mnem(m)
            && let Some(mem) = parse_mem_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)?
            && mem.is_extended()
        {
            return Ok(Some(AsmExt2Inst::SetCc {
                cc,
                dst: AsmOpEx::Mem(mem),
            }));
        }

        return Ok(None);
    }

    // -------------------------------------------------------------------------
    // 2-operand instructions
    // -------------------------------------------------------------------------
    if raw_ops.len() == 2 {
        let (dst_s, src_s) = if att_syntax {
            (raw_ops[1], raw_ops[0])
        } else {
            (raw_ops[0], raw_ops[1])
        };

        // `adc` / `sbb` (with AT&T `b`/`w`/`l`/`q`, imm, mem, optional `lock`/HLE)
        let adc_sbb = strip_bwlq_suffix(m, "adc")
            .map(|sz| (false, sz))
            .or_else(|| strip_bwlq_suffix(m, "sbb").map(|sz| (true, sz)));
        if let Some((is_sbb, sz_hint)) = adc_sbb {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            if !matches!(dst, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_))
                || matches!(src, AsmOpEx::VecReg { .. })
                || (dst.is_mem() && src.is_mem())
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` invalid operand combination in `{stmt}`"
                )));
            }
            if !prefixes.is_empty() && (!dst.is_mem() || !prefixes.lock) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `lock`/HLE prefix on `{m}` requires memory dst in `{stmt}`"
                )));
            }
            let size = sz_hint
                .or_else(|| dst.gpr_size())
                .or_else(|| src.gpr_size())
                .unwrap_or(GprSize::B64);
            return Ok(Some(AsmExt2Inst::AdcSbb {
                is_sbb,
                prefixes,
                size,
                dst,
                src,
            }));
        }

        if !prefixes.is_empty() {
            return Ok(None);
        }

        // `movabs` / `movabsq`
        if matches!(m, "movabs" | "movabsq") {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            let (
                AsmOpEx::Reg {
                    reg: d_r,
                    size: GprSize::B64,
                },
                AsmOpEx::Imm(v),
            ) = (dst, src)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires (r64, imm64) in `{stmt}`"
                )));
            };
            return Ok(Some(AsmExt2Inst::MovAbs {
                dst: d_r,
                imm: v as u64,
            }));
        }

        // Explicit AT&T `movsbw`/`movsbl`/`movsbq`/`movswl`/`movswq`/`movslq`/`movzbw`/`movzbl`/`movzbq`/`movzwl`/`movzwq`
        if let Some((signed, src_size, dst_size)) = parse_explicit_mov_extend(m) {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg { reg: d_r, .. } = dst else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR destination in `{stmt}`"
                )));
            };
            if !matches!(src, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR or memory source in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::MovExtend {
                signed,
                dst: d_r,
                dst_size,
                src,
                src_size,
            }));
        }

        // Intel / generic `movsx`, `movsxd`, `movzx`
        if matches!(m, "movsx" | "movsxd" | "movzx") {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg {
                reg: d_r,
                size: dst_size,
            } = dst
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR destination in `{stmt}`"
                )));
            };
            let signed = m != "movzx";
            let src_size = if m == "movsxd" {
                if dst_size != GprSize::B64 {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `movsxd` requires 64-bit GPR dst in `{stmt}`"
                    )));
                }
                match src {
                    AsmOpEx::Reg {
                        size: GprSize::B32, ..
                    } => GprSize::B32,
                    AsmOpEx::Mem(mem) if matches!(mem.size(), None | Some(GprSize::B32)) => {
                        GprSize::B32
                    }
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `movsxd` requires 32-bit GPR or memory src in `{stmt}`"
                        )));
                    }
                }
            } else {
                match src {
                    AsmOpEx::Reg { size, .. } => size,
                    AsmOpEx::Mem(mem) => mem.size().unwrap_or(GprSize::B8),
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `{m}` requires GPR or memory src in `{stmt}`"
                        )));
                    }
                }
            };
            return Ok(Some(AsmExt2Inst::MovExtend {
                signed,
                dst: d_r,
                dst_size,
                src,
                src_size,
            }));
        }

        // `movbe` (+ AT&T `w`/`l`/`q`)
        if let Some(sz_hint) = strip_wlq_suffix(m, "movbe") {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            return match (dst, src) {
                (AsmOpEx::Reg { reg, size }, AsmOpEx::Mem(mem)) => {
                    let eff = sz_hint.unwrap_or(size);
                    if eff == GprSize::B8 {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `movbe` does not support 8-bit operands in `{stmt}`"
                        )));
                    }
                    Ok(Some(AsmExt2Inst::Movbe {
                        size: eff,
                        reg,
                        mem,
                        is_store: false,
                    }))
                }
                (AsmOpEx::Mem(mem), AsmOpEx::Reg { reg, size }) => {
                    let eff = sz_hint.unwrap_or(size);
                    if eff == GprSize::B8 {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `movbe` does not support 8-bit operands in `{stmt}`"
                        )));
                    }
                    Ok(Some(AsmExt2Inst::Movbe {
                        size: eff,
                        reg,
                        mem,
                        is_store: true,
                    }))
                }
                _ => Err(CodegenError::unsupported(&format!(
                    "inline asm `movbe` requires one register and one memory operand in `{stmt}`"
                ))),
            };
        }

        // `bt` (+ AT&T `w`/`l`/`q`)
        if let Some(sz_hint) = strip_wlq_suffix(m, "bt") {
            let base = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let bit = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            if !matches!(base, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `bt` requires reg/mem base in `{stmt}`"
                )));
            }
            if !matches!(bit, AsmOpEx::Reg { .. } | AsmOpEx::Imm(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `bt` requires reg or imm8 bit index in `{stmt}`"
                )));
            }
            let size = sz_hint
                .or_else(|| base.gpr_size())
                .or_else(|| bit.gpr_size())
                .unwrap_or(GprSize::B64);
            if size == GprSize::B8 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `bt` does not support 8-bit operands in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::Bt { size, base, bit }));
        }

        // `adcx` / `adox` (+ AT&T `l`/`q`)
        let adx = strip_lq_suffix(m, "adcx")
            .map(|sz| (false, sz))
            .or_else(|| strip_lq_suffix(m, "adox").map(|sz| (true, sz)));
        if let Some((is_adox, sz_hint)) = adx {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg {
                reg: d_r,
                size: d_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit GPR dst in `{stmt}`"
                )));
            };
            if !matches!(src, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR or memory src in `{stmt}`"
                )));
            }
            let size = sz_hint.unwrap_or(d_sz);
            if !matches!(size, GprSize::B32 | GprSize::B64) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit operands in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::Adx {
                is_adox,
                size,
                dst: d_r,
                src,
            }));
        }

        // BMI1 2-operand `blsi` / `blsmsk` / `blsr` (+ AT&T `l`/`q`)
        for (base, bop) in [
            ("blsi", AsmBmi1UnOp::Blsi),
            ("blsmsk", AsmBmi1UnOp::Blsmsk),
            ("blsr", AsmBmi1UnOp::Blsr),
        ] {
            if let Some(sz_hint) = strip_lq_suffix(m, base) {
                let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
                let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
                let AsmOpEx::Reg {
                    reg: d_r,
                    size: d_sz,
                } = dst
                else {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires 32/64-bit GPR dst in `{stmt}`"
                    )));
                };
                if !matches!(src, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires GPR or memory src in `{stmt}`"
                    )));
                }
                let size = sz_hint.unwrap_or(d_sz);
                if !matches!(size, GprSize::B32 | GprSize::B64) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires 32/64-bit operands in `{stmt}`"
                    )));
                }
                return Ok(Some(AsmExt2Inst::Bmi1Un {
                    op: bop,
                    size,
                    dst: d_r,
                    src,
                }));
            }
        }

        // AVX-512 opmask `kmov{b,w,d,q}` memory forms (reg/kreg forms fall through to `asm_x86_avx512`)
        if let Some(tail) = m.strip_prefix("kmov")
            && tail.len() == 1
            && let Some(width) = parse_kwidth(tail.as_bytes()[0])
        {
            let dk = parse_kreg(dst_s, att_syntax, slots);
            let sk = parse_kreg(src_s, att_syntax, slots);
            if let (Some(k), None) = (dk, sk)
                && let Some(mem) = parse_mem_ex(src_s, att_syntax, slots, labels, cur_pos)?
            {
                return Ok(Some(AsmExt2Inst::KMovMem {
                    width,
                    k,
                    mem,
                    is_store: false,
                }));
            }
            if let (None, Some(k)) = (dk, sk)
                && let Some(mem) = parse_mem_ex(dst_s, att_syntax, slots, labels, cur_pos)?
            {
                return Ok(Some(AsmExt2Inst::KMovMem {
                    width,
                    k,
                    mem,
                    is_store: true,
                }));
            }
            return Ok(None);
        }

        // AVX-512 opmask 2-operand ALU: `knot*`, `kortest*`, `ktest*`
        if let Some((kop, width)) = parse_k_unop(m) {
            let dst = parse_kreg(dst_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            let src = parse_kreg(src_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            return Ok(Some(AsmExt2Inst::KUn {
                op: kop,
                width,
                dst,
                src,
            }));
        }

        // Extended-memory `cmovcc`
        if let Some((cc, cmov_sz)) = parse_cmovcc_mnem(m)
            && let Some(mem) = parse_mem_ex(src_s, att_syntax, slots, labels, cur_pos)?
            && mem.is_extended()
        {
            let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg {
                reg: d_r,
                size: d_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR dst in `{stmt}`"
                )));
            };
            let eff = cmov_sz.unwrap_or(d_sz);
            if eff == GprSize::B8 || d_sz != eff {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 16/32/64-bit GPR dst in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::CmovCc {
                cc,
                size: eff,
                dst: d_r,
                src: AsmOpEx::Mem(mem),
            }));
        }

        return Ok(None);
    }

    // -------------------------------------------------------------------------
    // 3-operand instructions
    // -------------------------------------------------------------------------
    if raw_ops.len() == 3 {
        if !prefixes.is_empty() {
            return Ok(None);
        }
        let (op0_s, op1_s, op2_s) = if att_syntax {
            (raw_ops[2], raw_ops[1], raw_ops[0])
        } else {
            (raw_ops[0], raw_ops[1], raw_ops[2])
        };

        // `shld` / `shrd` (imm8 or `cl`, + AT&T `w`/`l`/`q`)
        let dshift = strip_wlq_suffix(m, "shld")
            .map(|sz| (true, sz))
            .or_else(|| strip_wlq_suffix(m, "shrd").map(|sz| (false, sz)));
        if let Some((left, sz_hint)) = dshift {
            let dst = parse_operand_ex(op0_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(op1_s, att_syntax, slots, labels, cur_pos)?;
            let cnt = parse_operand_ex(op2_s, att_syntax, slots, labels, cur_pos)?;
            if !matches!(dst, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires reg/mem dst in `{stmt}`"
                )));
            }
            let AsmOpEx::Reg {
                reg: src_r,
                size: src_sz,
            } = src
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR src in `{stmt}`"
                )));
            };
            let count = match cnt {
                AsmOpEx::Imm(v) => AsmShiftCount::Imm(parse_imm8_ex(AsmOpEx::Imm(v), m)?),
                AsmOpEx::Reg {
                    reg,
                    size: GprSize::B8,
                } => {
                    if let AsmRegRef::Fixed(g) = reg
                        && g != Gpr::Rcx
                    {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `{m}` variable shift count must be `cl` in `{stmt}`"
                        )));
                    }
                    AsmShiftCount::Cl(reg)
                }
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` count must be `cl` or imm8 in `{stmt}`"
                    )));
                }
            };
            let size = sz_hint
                .or_else(|| dst.gpr_size())
                .unwrap_or(src_sz);
            if size == GprSize::B8 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` does not support 8-bit operands in `{stmt}`"
                )));
            }
            return Ok(Some(AsmExt2Inst::DoubleShift {
                left,
                size,
                dst,
                src: src_r,
                count,
            }));
        }

        // BMI2 `rorx dst, src(r/m), imm8`
        if let Some(sz_hint) = strip_lq_suffix(m, "rorx") {
            let dst = parse_operand_ex(op0_s, att_syntax, slots, labels, cur_pos)?;
            let src = parse_operand_ex(op1_s, att_syntax, slots, labels, cur_pos)?;
            let imm_op = parse_operand_ex(op2_s, att_syntax, slots, labels, cur_pos)?;
            let AsmOpEx::Reg {
                reg: d_r,
                size: d_sz,
            } = dst
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit GPR dst in `{stmt}`"
                )));
            };
            if !matches!(src, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires GPR or memory src in `{stmt}`"
                )));
            }
            let size = sz_hint.unwrap_or(d_sz);
            if !matches!(size, GprSize::B32 | GprSize::B64) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit operands in `{stmt}`"
                )));
            }
            let imm = parse_imm8_ex(imm_op, m)?;
            return Ok(Some(AsmExt2Inst::Rorx {
                size,
                dst: d_r,
                src,
                imm,
            }));
        }

        // 3-operand VEX BMI1/BMI2 GPR instructions
        if let Some((bop, sz_hint, rm_is_op1)) = parse_bmi3_mnem(m) {
            let op0 = parse_operand_ex(op0_s, att_syntax, slots, labels, cur_pos)?;
            let op1 = parse_operand_ex(op1_s, att_syntax, slots, labels, cur_pos)?;
            let op2 = parse_operand_ex(op2_s, att_syntax, slots, labels, cur_pos)?;
            // Let `asm_x86_sys` handle AMD TBM `bextr r, r, imm32`!
            if bop == AsmBmiOp::Bextr && matches!(op2, AsmOpEx::Imm(_)) {
                return Ok(None);
            }
            let AsmOpEx::Reg {
                reg: reg_r,
                size: d_sz,
            } = op0
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit GPR dst in `{stmt}`"
                )));
            };
            let size = sz_hint.unwrap_or(d_sz);
            if !matches!(size, GprSize::B32 | GprSize::B64) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{m}` requires 32/64-bit operands in `{stmt}`"
                )));
            }
            let (vvvv, rm) = if rm_is_op1 {
                let AsmOpEx::Reg { reg: v_r, .. } = op2 else {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires GPR third operand in `{stmt}`"
                    )));
                };
                if !matches!(op1, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires GPR or memory second operand in `{stmt}`"
                    )));
                }
                (v_r, op1)
            } else {
                let AsmOpEx::Reg { reg: v_r, .. } = op1 else {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires GPR second operand in `{stmt}`"
                    )));
                };
                if !matches!(op2, AsmOpEx::Reg { .. } | AsmOpEx::Mem(_)) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{m}` requires GPR or memory third operand in `{stmt}`"
                    )));
                }
                (v_r, op2)
            };
            return Ok(Some(AsmExt2Inst::BmiVex3 {
                op: bop,
                size,
                reg: reg_r,
                vvvv,
                rm,
            }));
        }

        // AVX-512 opmask shifts: `kshiftl{b,w,d,q}` / `kshiftr{b,w,d,q}`
        if let Some((left, width)) = parse_k_shift(m) {
            let dst = parse_kreg(op0_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 dst in `{stmt}`"))
            })?;
            let src = parse_kreg(op1_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 src in `{stmt}`"))
            })?;
            let imm = parse_imm8_ex(
                parse_operand_ex(op2_s, att_syntax, slots, labels, cur_pos)?,
                m,
            )?;
            return Ok(Some(AsmExt2Inst::KShift {
                left,
                width,
                dst,
                src,
                imm,
            }));
        }

        // AVX-512 opmask 3-operand ALU: `kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`kadd*`
        if let Some((kop, width)) = parse_k_binop(m) {
            let dst = parse_kreg(op0_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            let src1 = parse_kreg(op1_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            let src2 = parse_kreg(op2_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            return Ok(Some(AsmExt2Inst::KBin {
                op: kop,
                width,
                dst,
                src1,
                src2,
            }));
        }

        // AVX-512 opmask unpack: `kunpckbw`/`kunpckwd`/`kunpckdq`
        if let Some(kind) = match m {
            "kunpckbw" => Some(AsmKUnpckKind::Bw),
            "kunpckwd" => Some(AsmKUnpckKind::Wd),
            "kunpckdq" => Some(AsmKUnpckKind::Dq),
            _ => None,
        } {
            let dst = parse_kreg(op0_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            let src1 = parse_kreg(op1_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            let src2 = parse_kreg(op2_s, att_syntax, slots).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{m}` expects k0..k7 in `{stmt}`"))
            })?;
            return Ok(Some(AsmExt2Inst::KUnpck {
                kind,
                dst,
                src1,
                src2,
            }));
        }
    }

    Ok(None)
}

fn parse_bmi3_mnem(m: &str) -> Option<(AsmBmiOp, Option<GprSize>, bool)> {
    // `(op, size_hint, rm_is_op1)` where `rm_is_op1 == true` for RMV (`shlx`/`shrx`/`sarx`/`bzhi`/`bextr`).
    for (base, bop, rm_is_op1) in [
        ("mulx", AsmBmiOp::Mulx, false),
        ("shlx", AsmBmiOp::Shlx, true),
        ("shrx", AsmBmiOp::Shrx, true),
        ("sarx", AsmBmiOp::Sarx, true),
        ("andn", AsmBmiOp::Andn, false),
        ("bzhi", AsmBmiOp::Bzhi, true),
        ("pdep", AsmBmiOp::Pdep, false),
        ("pext", AsmBmiOp::Pext, false),
        ("bextr", AsmBmiOp::Bextr, true),
    ] {
        if let Some(sz) = strip_lq_suffix(m, base) {
            return Some((bop, sz, rm_is_op1));
        }
    }
    None
}

fn parse_k_binop(m: &str) -> Option<(AsmKBinOp, AsmKWidth)> {
    for (pfx, op) in [
        ("kandn", AsmKBinOp::Kandn),
        ("kand", AsmKBinOp::Kand),
        ("kxnor", AsmKBinOp::Kxnor),
        ("kxor", AsmKBinOp::Kxor),
        ("kor", AsmKBinOp::Kor),
        ("kadd", AsmKBinOp::Kadd),
    ] {
        if let Some(tail) = m.strip_prefix(pfx)
            && tail.len() == 1
            && let Some(w) = parse_kwidth(tail.as_bytes()[0])
        {
            return Some((op, w));
        }
    }
    None
}

fn parse_k_unop(m: &str) -> Option<(AsmKUnOp, AsmKWidth)> {
    for (pfx, op) in [
        ("knot", AsmKUnOp::Knot),
        ("kortest", AsmKUnOp::Kortest),
        ("ktest", AsmKUnOp::Ktest),
    ] {
        if let Some(tail) = m.strip_prefix(pfx)
            && tail.len() == 1
            && let Some(w) = parse_kwidth(tail.as_bytes()[0])
        {
            return Some((op, w));
        }
    }
    None
}

fn parse_k_shift(m: &str) -> Option<(bool, AsmKWidth)> {
    if let Some(tail) = m.strip_prefix("kshiftl")
        && tail.len() == 1
        && let Some(w) = parse_kwidth(tail.as_bytes()[0])
    {
        return Some((true, w));
    }
    if let Some(tail) = m.strip_prefix("kshiftr")
        && tail.len() == 1
        && let Some(w) = parse_kwidth(tail.as_bytes()[0])
    {
        return Some((false, w));
    }
    None
}

// =============================================================================
// Literal Physical Register Collection
// =============================================================================

fn rec_gpr(r: AsmRegRef, out_gprs: &mut PRegSet) {
    if let AsmRegRef::Fixed(g) = r {
        out_gprs.insert(preg_gpr(g));
    }
}

fn rec_k(k: u8, out_gprs: &mut PRegSet) {
    if k > 0
        && let Some(kr) = KReg::from_enc(k)
    {
        out_gprs.insert(preg_k(kr));
    }
}

pub(super) fn collect_ext2_literal_fixed_regs(
    inst: &AsmExt2Inst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match *inst {
        AsmExt2Inst::Zero(z) => match z {
            AsmZeroExt2Op::Syscall => {
                out_gprs.insert(preg_gpr(Gpr::Rcx));
                out_gprs.insert(preg_gpr(Gpr::R11));
            }
            AsmZeroExt2Op::Cbw
            | AsmZeroExt2Op::Cwde
            | AsmZeroExt2Op::Cdqe
            | AsmZeroExt2Op::Sahf
            | AsmZeroExt2Op::Lahf => {
                out_gprs.insert(preg_gpr(Gpr::Rax));
            }
            AsmZeroExt2Op::Cwd | AsmZeroExt2Op::Cdq | AsmZeroExt2Op::Cqo => {
                out_gprs.insert(preg_gpr(Gpr::Rax));
                out_gprs.insert(preg_gpr(Gpr::Rdx));
            }
            _ => {}
        },
        AsmExt2Inst::String { rep, op, .. } => {
            match op {
                AsmStringOp::Movs | AsmStringOp::Cmps => {
                    out_gprs.insert(preg_gpr(Gpr::Rsi));
                    out_gprs.insert(preg_gpr(Gpr::Rdi));
                }
                AsmStringOp::Stos | AsmStringOp::Scas => {
                    out_gprs.insert(preg_gpr(Gpr::Rax));
                    out_gprs.insert(preg_gpr(Gpr::Rdi));
                }
                AsmStringOp::Lods => {
                    out_gprs.insert(preg_gpr(Gpr::Rax));
                    out_gprs.insert(preg_gpr(Gpr::Rsi));
                }
            }
            if rep.is_some() {
                out_gprs.insert(preg_gpr(Gpr::Rcx));
            }
        }
        AsmExt2Inst::Cmpxchg16b { mem, .. } | AsmExt2Inst::Cmpxchg8b { mem, .. } => {
            record_mem_literal_gprs(mem, out_gprs);
            out_gprs.insert(preg_gpr(Gpr::Rax));
            out_gprs.insert(preg_gpr(Gpr::Rdx));
            out_gprs.insert(preg_gpr(Gpr::Rcx));
            out_gprs.insert(preg_gpr(Gpr::Rbx));
        }
        AsmExt2Inst::Rdpid { dst } => rec_gpr(dst, out_gprs),
        AsmExt2Inst::FsGsBase { reg, .. } => rec_gpr(reg, out_gprs),
        AsmExt2Inst::Movbe { reg, mem, .. } => {
            rec_gpr(reg, out_gprs);
            record_mem_literal_gprs(mem, out_gprs);
        }
        AsmExt2Inst::Cache { op, mem } => {
            record_mem_literal_gprs(mem, out_gprs);
            if matches!(
                op,
                AsmCacheOp::Xsave | AsmCacheOp::Xsave64 | AsmCacheOp::Xrstor | AsmCacheOp::Xrstor64
            ) {
                out_gprs.insert(preg_gpr(Gpr::Rax));
                out_gprs.insert(preg_gpr(Gpr::Rdx));
            }
        }
        AsmExt2Inst::MovExtend { dst, src, .. }
        | AsmExt2Inst::Adx { dst, src, .. }
        | AsmExt2Inst::Rorx { dst, src, .. }
        | AsmExt2Inst::Bmi1Un { dst, src, .. }
        | AsmExt2Inst::CmovCc { dst, src, .. } => {
            rec_gpr(dst, out_gprs);
            record_opex_literal_regs(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmExt2Inst::MovAbs { dst, .. } => rec_gpr(dst, out_gprs),
        AsmExt2Inst::Bt { base, bit, .. } => {
            record_opex_literal_regs(base, out_gprs, out_vec_banks, uses_wide_avx);
            record_opex_literal_regs(bit, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmExt2Inst::DoubleShift {
            dst, src, count, ..
        } => {
            record_opex_literal_regs(dst, out_gprs, out_vec_banks, uses_wide_avx);
            rec_gpr(src, out_gprs);
            if let AsmShiftCount::Cl(r) = count {
                rec_gpr(r, out_gprs);
            }
        }
        AsmExt2Inst::AdcSbb { dst, src, .. } => {
            record_opex_literal_regs(dst, out_gprs, out_vec_banks, uses_wide_avx);
            record_opex_literal_regs(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmExt2Inst::BmiVex3 {
            op, reg, vvvv, rm, ..
        } => {
            rec_gpr(reg, out_gprs);
            rec_gpr(vvvv, out_gprs);
            record_opex_literal_regs(rm, out_gprs, out_vec_banks, uses_wide_avx);
            if op == AsmBmiOp::Mulx {
                out_gprs.insert(preg_gpr(Gpr::Rdx));
            }
        }
        AsmExt2Inst::SetCc { dst, .. } => {
            record_opex_literal_regs(dst, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmExt2Inst::KMovMem { k, mem, .. } => {
            rec_k(k, out_gprs);
            record_mem_literal_gprs(mem, out_gprs);
        }
        AsmExt2Inst::KBin {
            dst, src1, src2, ..
        }
        | AsmExt2Inst::KUnpck {
            dst, src1, src2, ..
        } => {
            rec_k(dst, out_gprs);
            rec_k(src1, out_gprs);
            rec_k(src2, out_gprs);
        }
        AsmExt2Inst::KUn { dst, src, .. } | AsmExt2Inst::KShift { dst, src, .. } => {
            rec_k(dst, out_gprs);
            rec_k(src, out_gprs);
        }
    }
}
