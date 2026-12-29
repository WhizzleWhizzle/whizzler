//! AArch64 NEON structure loads/stores (`ld1`–`ld4`, `st1`–`st4`, `ld1r`–`ld4r`,
//! lane load/store), table lookups (`tbl`, `tbx`, `luti2`, `luti4`), SHA3/SM3/SM4
//! crypto, MTE, and RNG inline-asm parser and encoder.

use crate::CodegenError;
use crate::vcode::{AsmGpr, AsmStep};

use super::asm::{ArgSlot, parse_gpr_operand};
use super::asm_neon_ext::{
    ExtVArr, parse_const_imm, parse_fixed_gpr, parse_vreg_arr, raw_step,
};

#[inline]
const fn enc_rd_rn_rm(base: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    base | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}

#[inline]
const fn enc_rd_rn(base: u32, rd: u8, rn: u8) -> u32 {
    base | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}

#[inline]
const fn enc_rd_rn_rm_ra(base: u32, rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    base | ((rm as u32 & 31) << 16)
        | ((ra as u32 & 31) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}

/// Parses `[xN]` or `[sp]` base-register memory operand.
fn parse_base_mem(tok: &str) -> Option<u8> {
    let inner = tok.trim().strip_prefix('[')?.strip_suffix(']')?.trim();
    let (reg, is_x) = parse_fixed_gpr(inner)?;
    is_x.then_some(reg)
}

/// Parses a brace-delimited vector register list spanning `ops[start..]`.
///
/// Supports both arranged lists (`{v5.16b, v6.16b}`) and lane-indexed lists
/// (`{v5.b, v6.b}[11]`). Returns `(first_reg, reg_count, elem_or_arr, lane_idx, next_op_idx)`.
struct ParsedVecList {
    vt: u8,
    n_regs: u8,
    arr: Option<ExtVArr>,
    lane_elem: Option<(u32, u8)>, // (elem_size_code 0..=3, lane_idx)
    next_idx: usize,
}

fn parse_vec_list(
    ops: &[&str],
    start: usize,
    slots: &[ArgSlot],
) -> Result<Option<ParsedVecList>, CodegenError> {
    let Some(&first) = ops.get(start) else {
        return Ok(None);
    };
    if !first.trim_start().starts_with('{') {
        return Ok(None);
    }

    let mut items: Vec<&str> = Vec::with_capacity(4);
    let mut end_idx = start;
    let mut after_brace = "";
    let mut closed = false;
    for (idx, &tok) in ops.iter().enumerate().skip(start) {
        let mut s = tok.trim();
        if idx == start {
            s = s.strip_prefix('{').unwrap_or(s).trim();
        }
        if let Some(pos) = s.find('}') {
            let before = s[..pos].trim();
            if !before.is_empty() {
                items.push(before);
            }
            after_brace = s[pos + 1..].trim();
            end_idx = idx;
            closed = true;
            break;
        }
        if !s.is_empty() {
            items.push(s);
        }
    }
    if !closed || items.is_empty() || items.len() > 4 {
        return Err(CodegenError::unsupported(
            "inline asm malformed vector register list",
        ));
    }

    // Check optional `[lane]` after `}`
    let lane_idx = if after_brace.is_empty() {
        None
    } else {
        let inner = after_brace
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| {
                CodegenError::unsupported(&format!(
                    "inline asm invalid lane index suffix `{after_brace}`"
                ))
            })?;
        let v = parse_const_imm(inner, slots)?;
        let u = u8::try_from(v).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm lane index `{v}` out of range"))
        })?;
        Some(u)
    };

    if let Some(lane) = lane_idx {
        // Parse `vN.b` / `vN.h` / `vN.s` / `vN.d`
        let mut first_reg = 0u8;
        let mut elem_sz = 0u32;
        for (i, item) in items.iter().enumerate() {
            let (base, suf) = item.split_once('.').ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm lane list element `{item}`"))
            })?;
            let reg: u8 = base
                .to_ascii_lowercase()
                .strip_prefix('v')
                .and_then(|s| s.parse().ok())
                .filter(|&r: &u8| r < 32)
                .ok_or_else(|| {
                    CodegenError::unsupported(&format!("inline asm lane list reg `{item}`"))
                })?;
            let sz = match suf.to_ascii_lowercase().as_str() {
                "b" => 0u32,
                "h" => 1,
                "s" => 2,
                "d" => 3,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm lane list suffix `.{suf}`"
                    )));
                }
            };
            if i == 0 {
                first_reg = reg;
                elem_sz = sz;
            } else if reg != ((first_reg + i as u8) & 31) || sz != elem_sz {
                return Err(CodegenError::unsupported(
                    "inline asm vector list requires consecutive registers with matching width",
                ));
            }
        }
        return Ok(Some(ParsedVecList {
            vt: first_reg,
            n_regs: items.len() as u8,
            arr: None,
            lane_elem: Some((elem_sz, lane)),
            next_idx: end_idx + 1,
        }));
    }

    // A range is another spelling of a consecutive list, e.g. {v8.4s-v11.4s}.
    if let [item] = items.as_slice()
        && let Some((start, end)) = item.split_once('-')
    {
        let invalid = || CodegenError::unsupported("inline asm invalid vector register range");
        let (vt, arr) = parse_vreg_arr(start.trim()).ok_or_else(invalid)?;
        let (last, end_arr) = parse_vreg_arr(end.trim()).ok_or_else(invalid)?;
        let count = ((last + 32 - vt) & 31) + 1;
        if arr != end_arr || !(2..=4).contains(&count) {
            return Err(invalid());
        }
        return Ok(Some(ParsedVecList {
            vt,
            n_regs: count,
            arr: Some(arr),
            lane_elem: None,
            next_idx: end_idx + 1,
        }));
    }

    // Arranged vector list `{vN.arr, vN+1.arr, ...}`
    let mut first_reg = 0u8;
    let mut first_arr = ExtVArr::B16;
    for (i, item) in items.iter().enumerate() {
        let (reg, arr) = parse_vreg_arr(item).ok_or_else(|| {
            CodegenError::unsupported(&format!("inline asm vector list element `{item}`"))
        })?;
        if i == 0 {
            first_reg = reg;
            first_arr = arr;
        } else if reg != ((first_reg + i as u8) & 31) || arr != first_arr {
            return Err(CodegenError::unsupported(
                "inline asm vector list requires consecutive registers with matching arrangement",
            ));
        }
    }
    Ok(Some(ParsedVecList {
        vt: first_reg,
        n_regs: items.len() as u8,
        arr: Some(first_arr),
        lane_elem: None,
        next_idx: end_idx + 1,
    }))
}

/// Parses `vN[idx]` (for `luti2`/`luti4`) or `vN.s[idx]` (for `sm3tt*`).
fn parse_vreg_indexed(
    tok: &str,
    expected_elem: Option<char>,
    slots: &[ArgSlot],
) -> Result<Option<(u8, u8)>, CodegenError> {
    let t = tok.trim();
    let Some(lb) = t.find('[') else {
        return Ok(None);
    };
    let Some(inner) = t[lb + 1..].strip_suffix(']') else {
        return Ok(None);
    };
    let head = t[..lb].trim().to_ascii_lowercase();
    let reg_s = match expected_elem {
        Some(ch) => {
            let suffix = format!(".{ch}");
            let Some(base) = head.strip_suffix(&suffix) else {
                return Ok(None);
            };
            base.strip_prefix('v')
        }
        None => head.strip_prefix('v'),
    };
    let Some(reg) = reg_s.and_then(|s| s.parse::<u8>().ok()).filter(|&r| r < 32) else {
        return Ok(None);
    };
    let idx = parse_const_imm(inner, slots)?;
    let idx_u8 = u8::try_from(idx).map_err(|_| {
        CodegenError::unsupported(&format!("inline asm index `{idx}` out of range"))
    })?;
    Ok(Some((reg, idx_u8)))
}

pub(super) fn try_parse_ldst_or_sys(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Option<Result<AsmStep, CodegenError>> {
    // 1. Structure loads & stores: ld1/ld2/ld3/ld4, st1/st2/st3/st4, ld1r/ld2r/ld3r/ld4r
    if matches!(
        mnemonic,
        "ld1" | "ld2" | "ld3" | "ld4" | "st1" | "st2" | "st3" | "st4" | "ld1r" | "ld2r" | "ld3r"
            | "ld4r"
    ) {
        return Some(parse_neon_ldst(mnemonic, ops, slots));
    }

    // 2. Table lookups: tbl, tbx
    if matches!(mnemonic, "tbl" | "tbx") {
        return Some(parse_tbl_tbx(mnemonic, ops, slots));
    }

    // 3. FEAT_LUT: luti2, luti4
    if matches!(mnemonic, "luti2" | "luti4") {
        return Some(parse_luti(mnemonic, ops, slots));
    }

    // 4. SHA3 / SM3 / SM4 crypto
    if matches!(
        mnemonic,
        "bcax"
            | "eor3"
            | "rax1"
            | "xar"
            | "sm3ss1"
            | "sm3tt1a"
            | "sm3tt1b"
            | "sm3tt2a"
            | "sm3tt2b"
            | "sm3partw1"
            | "sm3partw2"
            | "sm4e"
            | "sm4ekey"
    ) {
        return Some(parse_crypto_ext(mnemonic, ops, slots));
    }

    // 5. MTE & RNG
    if matches!(mnemonic, "irg" | "gmi" | "ldg" | "stg" | "addg" | "subp") {
        return Some(parse_mte(mnemonic, ops, slots));
    }
    if mnemonic == "mrs" && ops.len() == 2 {
        let sys = ops[1].trim().to_ascii_lowercase();
        if matches!(sys.as_str(), "rndr" | "rndrrs") {
            let Some((rt, is_x)) = parse_fixed_gpr(ops[0]) else {
                return Some(Err(CodegenError::unsupported(
                    "inline asm `mrs rndr` requires fixed 64-bit GPR",
                )));
            };
            if !is_x {
                return Some(Err(CodegenError::unsupported(
                    "inline asm `mrs rndr` requires 64-bit register",
                )));
            }
            let base = if sys == "rndr" {
                0xd53b_2400u32
            } else {
                0xd53b_2420u32
            };
            return Some(raw_step(base | (rt as u32 & 31)));
        }
    }

    None
}

fn parse_neon_ldst(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let list = parse_vec_list(ops, 0, slots)?.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` expects vector list"))
    })?;
    let invalid_mem = || CodegenError::unsupported("inline asm expected [Xn] or [SP] base");
    let (mem, post) = match &ops[list.next_idx..] {
        [mem] => (*mem, None),
        [mem, inc] => (*mem, Some(*inc)),
        _ => return Err(invalid_mem()),
    };
    let inner = mem.trim().strip_prefix('[').and_then(|s| s.strip_suffix(']')).ok_or_else(invalid_mem)?;
    let (rn, size) = parse_gpr_operand(inner, slots)?;
    if size != crate::enc::Size::X || matches!(rn, AsmGpr::Fixed(r) if r.is_zr()) {
        return Err(invalid_mem());
    }
    let transfer = |base: u32, bytes_per_reg: u32| {
        let mut base_word = base | u32::from(list.vt);
        if let Some(inc) = post {
            // Rm=31 selects the implicit byte count (XZR is its register spelling).
            let rm = if let Ok((AsmGpr::Fixed(reg), crate::enc::Size::X)) = parse_gpr_operand(inc, slots) {
                if reg.is_sp() { return Err(invalid_mem()); }
                reg.hw()
            } else {
                if parse_const_imm(inc, slots)? != i128::from(bytes_per_reg * u32::from(list.n_regs)) {
                    return Err(CodegenError::unsupported("inline asm invalid NEON post-increment"));
                }
                31
            };
            base_word |= (1 << 23) | (rm << 16);
        }
        match rn {
            AsmGpr::Fixed(reg) => raw_step(base_word | (reg.hw() << 5)),
            AsmGpr::Op(_) => Ok(AsmStep::RawGpr { base_word, rn, rd: None }),
        }
    };

    // Replicating loads: ld1r / ld2r / ld3r / ld4r
    if let Some(stem) = mnemonic.strip_suffix('r') {
        let expected_n: u8 = match stem {
            "ld1" => 1,
            "ld2" => 2,
            "ld3" => 3,
            "ld4" => 4,
            _ => unreachable!(),
        };
        let arr = list.arr.ok_or_else(|| {
            CodegenError::unsupported(&format!("inline asm `{mnemonic}` requires arrangement"))
        })?;
        if list.n_regs != expected_n || arr == ExtVArr::H2 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` register count/arrangement mismatch"
            )));
        }
        let q = arr.is_q() as u32;
        let r = u32::from(matches!(expected_n, 2 | 4));
        let opcode = if matches!(expected_n, 1 | 2) {
            0b110u32
        } else {
            0b111u32
        };
        let base = 0x0d40_0000
            | (q << 30)
            | (r << 21)
            | (opcode << 13)
            | (arr.size_code() << 10);
        return transfer(base, 1 << arr.size_code());
    }

    let is_load = mnemonic.starts_with("ld");
    let struct_n: u8 = match &mnemonic[2..] {
        "1" => 1,
        "2" => 2,
        "3" => 3,
        "4" => 4,
        _ => unreachable!(),
    };

    // Single-lane structure load/store: `ld{1..4}`/`st{1..4} {vN.b/h/s/d, ...}[idx], [xM]`
    if let Some((elem_sz, lane)) = list.lane_elem {
        if list.n_regs != struct_n {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` lane requires {struct_n} registers"
            )));
        }
        let max_lanes: u8 = 16 >> elem_sz;
        if lane >= max_lanes {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` lane index `{lane}` out of 0..{max_lanes}"
            )));
        }
        let l = u32::from(is_load);
        let r = u32::from(matches!(struct_n, 2 | 4));
        let op_lo = u32::from(matches!(struct_n, 3 | 4));
        let (q, opcode, s_bit, size_bits) = match elem_sz {
            0 => (
                u32::from((lane >> 3) & 1),
                op_lo,
                u32::from((lane >> 2) & 1),
                u32::from(lane & 3),
            ),
            1 => (
                u32::from((lane >> 2) & 1),
                0b010 | op_lo,
                u32::from((lane >> 1) & 1),
                u32::from((lane & 1) << 1),
            ),
            2 => (
                u32::from((lane >> 1) & 1),
                0b100 | op_lo,
                u32::from(lane & 1),
                0b00u32,
            ),
            3 => (u32::from(lane & 1), 0b100 | op_lo, 0u32, 0b01u32),
            _ => unreachable!(),
        };
        let base = 0x0d00_0000
            | (q << 30)
            | (l << 22)
            | (r << 21)
            | (opcode << 13)
            | (s_bit << 12)
            | (size_bits << 10);
        return transfer(base, 1 << elem_sz);
    }

    // Multiple-structure load/store: `ld1`/`st1` (1..=4 regs) and `ld2..4`/`st2..4` (2..=4 regs)
    let arr = list.arr.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` requires arrangement"))
    })?;
    if arr == ExtVArr::H2 || (struct_n > 1 && arr == ExtVArr::D1) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` invalid arrangement"
        )));
    }
    let opcode: u32 = match (struct_n, list.n_regs) {
        (1, 1) => 0b0111,
        (1, 2) => 0b1010,
        (1, 3) => 0b0110,
        (1, 4) => 0b0010,
        (2, 2) => 0b1000,
        (3, 3) => 0b0100,
        (4, 4) => 0b0000,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` invalid register count {}",
                list.n_regs
            )));
        }
    };
    let q = arr.is_q() as u32;
    let l = u32::from(is_load);
    let base = 0x0c00_0000 | (q << 30) | (l << 22) | (opcode << 12) | (arr.size_code() << 10);
    transfer(base, 8 << q)
}

fn parse_tbl_tbx(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let (rd, dst_arr) = parse_vreg_arr(ops.first().copied().unwrap_or("")).ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid destination"))
    })?;
    if !matches!(dst_arr, ExtVArr::B8 | ExtVArr::B16) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` requires .8b or .16b destination"
        )));
    }
    let list = parse_vec_list(ops, 1, slots)?.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` expects table list"))
    })?;
    if list.arr != Some(ExtVArr::B16) || ops.len() != list.next_idx + 1 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` requires .16b table registers and index register"
        )));
    }
    let (rm, idx_arr) = parse_vreg_arr(ops[list.next_idx]).ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid index register"))
    })?;
    if idx_arr != dst_arr {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` destination and index arrangements must match"
        )));
    }
    let q = dst_arr.is_q() as u32;
    let len = u32::from(list.n_regs - 1);
    let op = u32::from(mnemonic == "tbx");
    let base = 0x0e00_0000 | (q << 30) | (len << 13) | (op << 12);
    raw_step(enc_rd_rn_rm(base, rd, list.vt, rm))
}

fn parse_luti(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let (rd, dst_arr) = parse_vreg_arr(ops.first().copied().unwrap_or("")).ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid destination"))
    })?;
    let list = parse_vec_list(ops, 1, slots)?.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` expects table list"))
    })?;
    if ops.len() != list.next_idx + 1 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` expects indexed vector operand"
        )));
    }
    let (rm, idx) = parse_vreg_indexed(ops[list.next_idx], None, slots)?.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid index operand"))
    })?;

    let base = match (mnemonic, dst_arr, list.arr, list.n_regs) {
        ("luti2", ExtVArr::B16, Some(ExtVArr::B16), 1) => {
            if idx > 3 {
                return Err(CodegenError::unsupported("luti2.16b index out of 0..=3"));
            }
            0x4e80_1000u32 | (u32::from(idx) << 13)
        }
        ("luti2", ExtVArr::H8, Some(ExtVArr::H8), 1) => {
            if idx > 7 {
                return Err(CodegenError::unsupported("luti2.8h index out of 0..=7"));
            }
            0x4ec0_0000u32 | (u32::from(idx) << 12)
        }
        ("luti4", ExtVArr::B16, Some(ExtVArr::B16), 1) => {
            if idx > 1 {
                return Err(CodegenError::unsupported("luti4.16b index out of 0..=1"));
            }
            0x4e40_2000u32 | (u32::from(idx) << 14)
        }
        ("luti4", ExtVArr::H8, Some(ExtVArr::H8), 2) => {
            if idx > 3 {
                return Err(CodegenError::unsupported("luti4.8h index out of 0..=3"));
            }
            0x4e40_1000u32 | (u32::from(idx) << 13)
        }
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{mnemonic}` unsupported operand shapes"
            )));
        }
    };
    raw_step(enc_rd_rn_rm(base, rd, list.vt, rm))
}

fn parse_crypto_ext(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    match mnemonic {
        "bcax" | "eor3" if ops.len() == 4 => {
            let (rd, a0) = parse_vreg_arr(ops[0]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rd"))
            })?;
            let (rn, a1) = parse_vreg_arr(ops[1]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rn"))
            })?;
            let (rm, a2) = parse_vreg_arr(ops[2]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rm"))
            })?;
            let (ra, a3) = parse_vreg_arr(ops[3]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid ra"))
            })?;
            if a0 != ExtVArr::B16 || a1 != ExtVArr::B16 || a2 != ExtVArr::B16 || a3 != ExtVArr::B16
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires .16b operands"
                )));
            }
            let base = if mnemonic == "eor3" {
                0xce00_0000u32
            } else {
                0xce20_0000u32
            };
            raw_step(enc_rd_rn_rm_ra(base, rd, rn, rm, ra))
        }
        "rax1" if ops.len() == 3 => {
            let (rd, a0) = parse_vreg_arr(ops[0])
                .ok_or_else(|| CodegenError::unsupported("inline asm `rax1` invalid rd"))?;
            let (rn, a1) = parse_vreg_arr(ops[1])
                .ok_or_else(|| CodegenError::unsupported("inline asm `rax1` invalid rn"))?;
            let (rm, a2) = parse_vreg_arr(ops[2])
                .ok_or_else(|| CodegenError::unsupported("inline asm `rax1` invalid rm"))?;
            if a0 != ExtVArr::D2 || a1 != ExtVArr::D2 || a2 != ExtVArr::D2 {
                return Err(CodegenError::unsupported(
                    "inline asm `rax1` requires .2d operands",
                ));
            }
            raw_step(enc_rd_rn_rm(0xce60_8c00, rd, rn, rm))
        }
        "xar" if ops.len() == 4 => {
            let (rd, a0) = parse_vreg_arr(ops[0])
                .ok_or_else(|| CodegenError::unsupported("inline asm `xar` invalid rd"))?;
            let (rn, a1) = parse_vreg_arr(ops[1])
                .ok_or_else(|| CodegenError::unsupported("inline asm `xar` invalid rn"))?;
            let (rm, a2) = parse_vreg_arr(ops[2])
                .ok_or_else(|| CodegenError::unsupported("inline asm `xar` invalid rm"))?;
            if a0 != ExtVArr::D2 || a1 != ExtVArr::D2 || a2 != ExtVArr::D2 {
                return Err(CodegenError::unsupported(
                    "inline asm `xar` requires .2d operands",
                ));
            }
            let imm = parse_const_imm(ops[3], slots)?;
            if !(0..=63).contains(&imm) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `xar` immediate `{imm}` out of 0..=63"
                )));
            }
            let base = 0xce80_0000 | ((imm as u32) << 10);
            raw_step(enc_rd_rn_rm(base, rd, rn, rm))
        }
        "sm3ss1" if ops.len() == 4 => {
            let (rd, a0) = parse_vreg_arr(ops[0])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm3ss1` invalid rd"))?;
            let (rn, a1) = parse_vreg_arr(ops[1])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm3ss1` invalid rn"))?;
            let (rm, a2) = parse_vreg_arr(ops[2])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm3ss1` invalid rm"))?;
            let (ra, a3) = parse_vreg_arr(ops[3])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm3ss1` invalid ra"))?;
            if a0 != ExtVArr::S4 || a1 != ExtVArr::S4 || a2 != ExtVArr::S4 || a3 != ExtVArr::S4 {
                return Err(CodegenError::unsupported(
                    "inline asm `sm3ss1` requires .4s operands",
                ));
            }
            raw_step(enc_rd_rn_rm_ra(0xce40_0000, rd, rn, rm, ra))
        }
        "sm3tt1a" | "sm3tt1b" | "sm3tt2a" | "sm3tt2b" if ops.len() == 3 => {
            let (rd, a0) = parse_vreg_arr(ops[0]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rd"))
            })?;
            let (rn, a1) = parse_vreg_arr(ops[1]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rn"))
            })?;
            let (rm, imm2) = parse_vreg_indexed(ops[2], Some('s'), slots)?.ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` requires vM.s[imm2]"))
            })?;
            if a0 != ExtVArr::S4 || a1 != ExtVArr::S4 || imm2 > 3 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` invalid arrangement or imm2"
                )));
            }
            let op2 = match mnemonic {
                "sm3tt1a" => 0b00u32,
                "sm3tt1b" => 0b01u32,
                "sm3tt2a" => 0b10u32,
                "sm3tt2b" => 0b11u32,
                _ => unreachable!(),
            };
            let base = 0xce40_8000 | (u32::from(imm2) << 12) | (op2 << 10);
            raw_step(enc_rd_rn_rm(base, rd, rn, rm))
        }
        "sm3partw1" | "sm3partw2" | "sm4ekey" if ops.len() == 3 => {
            let (rd, a0) = parse_vreg_arr(ops[0]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rd"))
            })?;
            let (rn, a1) = parse_vreg_arr(ops[1]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rn"))
            })?;
            let (rm, a2) = parse_vreg_arr(ops[2]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rm"))
            })?;
            if a0 != ExtVArr::S4 || a1 != ExtVArr::S4 || a2 != ExtVArr::S4 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires .4s operands"
                )));
            }
            let base = match mnemonic {
                "sm3partw1" => 0xce60_c000u32,
                "sm3partw2" => 0xce60_c400u32,
                "sm4ekey" => 0xce60_c800u32,
                _ => unreachable!(),
            };
            raw_step(enc_rd_rn_rm(base, rd, rn, rm))
        }
        "sm4e" if ops.len() == 2 => {
            let (rd, a0) = parse_vreg_arr(ops[0])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm4e` invalid rd"))?;
            let (rn, a1) = parse_vreg_arr(ops[1])
                .ok_or_else(|| CodegenError::unsupported("inline asm `sm4e` invalid rn"))?;
            if a0 != ExtVArr::S4 || a1 != ExtVArr::S4 {
                return Err(CodegenError::unsupported(
                    "inline asm `sm4e` requires .4s operands",
                ));
            }
            raw_step(enc_rd_rn(0xcec0_8400, rd, rn))
        }
        _ => Err(CodegenError::unsupported(&format!(
            "inline asm crypto instruction `{mnemonic}`"
        ))),
    }
}

fn parse_mte(mnemonic: &str, ops: &[&str], slots: &[ArgSlot]) -> Result<AsmStep, CodegenError> {
    match mnemonic {
        "irg" | "gmi" | "subp" if ops.len() == 3 => {
            let (rd, x0) = parse_fixed_gpr(ops[0]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rd"))
            })?;
            let (rn, x1) = parse_fixed_gpr(ops[1]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rn"))
            })?;
            let (rm, x2) = parse_fixed_gpr(ops[2]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rm"))
            })?;
            if !x0 || !x1 || !x2 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires 64-bit GPRs"
                )));
            }
            let base = match mnemonic {
                "subp" => 0x9ac0_0000u32,
                "irg" => 0x9ac0_1000u32,
                "gmi" => 0x9ac0_1400u32,
                _ => unreachable!(),
            };
            raw_step(enc_rd_rn_rm(base, rd, rn, rm))
        }
        "ldg" | "stg" if ops.len() == 2 => {
            let (rt, x0) = parse_fixed_gpr(ops[0]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid rt"))
            })?;
            let rn = parse_base_mem(ops[1]).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm `{mnemonic}` invalid [xN]"))
            })?;
            if !x0 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires 64-bit GPR"
                )));
            }
            let base = if mnemonic == "ldg" {
                0xd960_0000u32
            } else {
                0xd920_0800u32
            };
            raw_step(enc_rd_rn(base, rt, rn))
        }
        "addg" if ops.len() == 4 => {
            let (rd, x0) = parse_fixed_gpr(ops[0])
                .ok_or_else(|| CodegenError::unsupported("inline asm `addg` invalid rd"))?;
            let (rn, x1) = parse_fixed_gpr(ops[1])
                .ok_or_else(|| CodegenError::unsupported("inline asm `addg` invalid rn"))?;
            if !x0 || !x1 {
                return Err(CodegenError::unsupported(
                    "inline asm `addg` requires 64-bit GPRs",
                ));
            }
            let uimm6 = parse_const_imm(ops[2], slots)?;
            let uimm4 = parse_const_imm(ops[3], slots)?;
            if uimm6 < 0 || uimm6 % 16 != 0 || (uimm6 / 16) > 63 || !(0..=15).contains(&uimm4) {
                return Err(CodegenError::unsupported(
                    "inline asm `addg` immediates out of range",
                ));
            }
            let base = 0x9180_0000 | (((uimm6 / 16) as u32) << 16) | ((uimm4 as u32) << 10);
            raw_step(enc_rd_rn(base, rd, rn))
        }
        _ => Err(CodegenError::unsupported(&format!(
            "inline asm MTE instruction `{mnemonic}`"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::super::asm::parse_template_for_test;
    use crate::enc::A64Inst;
    use crate::vcode::AsmStep;

    fn encode_one(stmt: &str) -> u32 {
        use crate::enc::try_encode;
        use crate::vcode::{AsmFpr, AsmGpr};
        let steps = parse_template_for_test(stmt)
            .unwrap_or_else(|e| panic!("failed to parse `{stmt}`: {e:?}"));
        assert_eq!(steps.len(), 1, "expected 1 step for `{stmt}`");
        match steps[0] {
            AsmStep::Raw(inst) => try_encode(&inst).unwrap(),
            AsmStep::Mrs {
                rt: AsmGpr::Fixed(rt),
                reg,
            } => try_encode(&A64Inst::Mrs { rt, reg }).unwrap(),
            AsmStep::Msr {
                reg,
                rt: AsmGpr::Fixed(rt),
            } => try_encode(&A64Inst::Msr { reg, rt }).unwrap(),
            AsmStep::FpBinary {
                op,
                size,
                rd: AsmFpr::Fixed(rd),
                rn: AsmFpr::Fixed(rn),
                rm: AsmFpr::Fixed(rm),
            } => try_encode(&A64Inst::FpBinary { op, size, rd, rn, rm }).unwrap(),
            AsmStep::FpUnary {
                op,
                size,
                rd: AsmFpr::Fixed(rd),
                rn: AsmFpr::Fixed(rn),
            } => try_encode(&A64Inst::FpUnary { op, size, rd, rn }).unwrap(),
            AsmStep::VecBin(
                op,
                arr,
                AsmFpr::Fixed(rd),
                AsmFpr::Fixed(rn),
                AsmFpr::Fixed(rm),
            ) => try_encode(&A64Inst::vec(op, arr, rd, rn, rm)).unwrap(),
            AsmStep::VecUn(op, arr, AsmFpr::Fixed(rd), AsmFpr::Fixed(rn)) => {
                try_encode(&A64Inst::vec_un(op, arr, rd, rn)).unwrap()
            }
            AsmStep::RawVec3 {
                base_word,
                rd: AsmFpr::Fixed(rd),
                rn: AsmFpr::Fixed(rn),
                rm: AsmFpr::Fixed(rm),
                rm_low16,
            } => {
                let rm_bits = if rm_low16 { rm.hw() & 0xF } else { rm.hw() };
                base_word | (rm_bits << 16) | (rn.hw() << 5) | rd.hw()
            }
            ref other => panic!("expected RawWord/Fp/Mrs for `{stmt}`, got {other:?}"),
        }
    }

    #[test]
    fn verify_neon_int_encodings_against_clang() {
        let cases: &[(&str, u32)] = &[
            // 3-same integer (vec & scalar) with non-zero regs Rd=5, Rn=13, Rm=29
            ("sqadd v5.8b, v13.8b, v29.8b", 0x0e3d_0da5),
            ("sqadd v5.16b, v13.16b, v29.16b", 0x4e3d_0da5),
            ("sqadd v5.4h, v13.4h, v29.4h", 0x0e7d_0da5),
            ("sqadd v5.2d, v13.2d, v29.2d", 0x4efd_0da5),
            ("sqadd s5, s13, s29", 0x5ebd_0da5),
            ("sqadd d5, d13, d29", 0x5efd_0da5),
            ("uqadd s5, s13, s29", 0x7ebd_0da5),
            ("uqadd d5, d13, d29", 0x7efd_0da5),
            ("sqsub s5, s13, s29", 0x5ebd_2da5),
            ("sqsub d5, d13, d29", 0x5efd_2da5),
            ("uqsub s5, s13, s29", 0x7ebd_2da5),
            ("uqsub d5, d13, d29", 0x7efd_2da5),
            ("shadd v5.16b, v13.16b, v29.16b", 0x4e3d_05a5),
            ("uhadd v5.16b, v13.16b, v29.16b", 0x6e3d_05a5),
            ("srhadd v5.16b, v13.16b, v29.16b", 0x4e3d_15a5),
            ("urhadd v5.16b, v13.16b, v29.16b", 0x6e3d_15a5),
            ("shsub v5.16b, v13.16b, v29.16b", 0x4e3d_25a5),
            ("uhsub v5.16b, v13.16b, v29.16b", 0x6e3d_25a5),
            ("sabd v5.16b, v13.16b, v29.16b", 0x4e3d_75a5),
            ("uabd v5.16b, v13.16b, v29.16b", 0x6e3d_75a5),
            ("srshl v5.16b, v13.16b, v29.16b", 0x4e3d_55a5),
            ("urshl v5.16b, v13.16b, v29.16b", 0x6e3d_55a5),
            ("sqshl v5.16b, v13.16b, v29.16b", 0x4e3d_4da5),
            ("uqshl v5.16b, v13.16b, v29.16b", 0x6e3d_4da5),
            ("sqrshl v5.16b, v13.16b, v29.16b", 0x4e3d_5da5),
            ("uqrshl v5.16b, v13.16b, v29.16b", 0x6e3d_5da5),
            ("srshl d5, d13, d29", 0x5efd_55a5),
            ("urshl d5, d13, d29", 0x7efd_55a5),
            ("sqshl d5, d13, d29", 0x5efd_4da5),
            ("uqshl d5, d13, d29", 0x7efd_4da5),
            ("sqrshl s5, s13, s29", 0x5ebd_5da5),
            ("sqrshl d5, d13, d29", 0x5efd_5da5),
            ("uqrshl s5, s13, s29", 0x7ebd_5da5),
            ("uqrshl d5, d13, d29", 0x7efd_5da5),
            ("pmul v5.16b, v13.16b, v29.16b", 0x6e3d_9da5),
            ("pmul v5.8b, v13.8b, v29.8b", 0x2e3d_9da5),
            ("sqrdmlah v5.4s, v13.4s, v29.4s", 0x6e9d_85a5),
            ("sqrdmlsh v5.4s, v13.4s, v29.4s", 0x6e9d_8da5),
            // 3-different integer
            ("raddhn v5.8b, v13.8h, v29.8h", 0x2e3d_41a5),
            ("rsubhn v5.8b, v13.8h, v29.8h", 0x2e3d_61a5),
            ("sqdmull v5.4s, v13.4h, v29.4h", 0x0e7d_d1a5),
            ("sqdmull v5.2d, v13.2s, v29.2s", 0x0ebd_d1a5),
            ("sqdmull d5, s13, s29", 0x5ebd_d1a5),
            ("pmull v5.8h, v13.8b, v29.8b", 0x0e3d_e1a5),
            ("pmull v5.1q, v13.1d, v29.1d", 0x0efd_e1a5),
            ("pmull v0.1q, v1.1d, v2.1d", 0x0ee2_e020),
            // 2-reg misc integer
            ("abs d5, d13", 0x5ee0_b9a5),
            ("sqabs v5.16b, v13.16b", 0x4e20_79a5),
            ("sqabs s5, s13", 0x5ea0_79a5),
            ("sqabs d5, d13", 0x5ee0_79a5),
            ("sqneg v5.16b, v13.16b", 0x6e20_79a5),
            ("sqneg d5, d13", 0x7ee0_79a5),
            ("suqadd v5.16b, v13.16b", 0x4e20_39a5),
            ("suqadd s5, s13", 0x5ea0_39a5),
            ("suqadd d5, d13", 0x5ee0_39a5),
            ("usqadd v5.16b, v13.16b", 0x6e20_39a5),
            ("usqadd s5, s13", 0x7ea0_39a5),
            ("usqadd d5, d13", 0x7ee0_39a5),
            ("cls v5.16b, v13.16b", 0x4e20_49a5),
            ("urecpe v5.4s, v13.4s", 0x4ea1_c9a5),
            ("ursqrte v5.4s, v13.4s", 0x6ea1_c9a5),
            ("sqxtn s5, d13", 0x5ea1_49a5),
            ("uqxtn s5, d13", 0x7ea1_49a5),
            ("sqxtun v5.8b, v13.8h", 0x2e21_29a5),
            ("sqxtun v5.4h, v13.4s", 0x2e61_29a5),
            ("sqxtun v5.2s, v13.2d", 0x2ea1_29a5),
            // Shift-by-imm
            ("sli v5.16b, v13.16b, #3", 0x6f0b_55a5),
            ("sli v5.4h, v13.4h, #5", 0x2f15_55a5),
            ("sli v5.2d, v13.2d, #17", 0x6f51_55a5),
            ("sli d5, d13, #17", 0x7f51_55a5),
            ("sqshlu v5.16b, v13.16b, #3", 0x6f0b_65a5),
            ("sqshlu v5.2d, v13.2d, #17", 0x6f51_65a5),
            ("sqshlu d5, d13, #17", 0x7f51_65a5),
            ("rshrn v5.8b, v13.8h, #3", 0x0f0d_8da5),
            ("rshrn v5.4h, v13.4s, #5", 0x0f1b_8da5),
            ("rshrn v5.2s, v13.2d, #17", 0x0f2f_8da5),
            ("sqshrn v5.8b, v13.8h, #3", 0x0f0d_95a5),
            ("sqshrn s5, d13, #17", 0x5f2f_95a5),
            ("uqshrn v5.8b, v13.8h, #3", 0x2f0d_95a5),
            ("uqshrn s5, d13, #17", 0x7f2f_95a5),
            ("sqshrun v5.8b, v13.8h, #3", 0x2f0d_85a5),
            ("sqrshrn v5.8b, v13.8h, #3", 0x0f0d_9da5),
            ("uqrshrn v5.8b, v13.8h, #3", 0x2f0d_9da5),
            ("sqrshrun v5.8b, v13.8h, #3", 0x2f0d_8da5),
            // Dot & MMLA
            ("sdot v5.2s, v13.8b, v29.8b", 0x0e9d_95a5),
            ("sdot v5.4s, v13.16b, v29.16b", 0x4e9d_95a5),
            ("udot v5.2s, v13.8b, v29.8b", 0x2e9d_95a5),
            ("usdot v5.2s, v13.8b, v29.8b", 0x0e9d_9da5),
            ("usdot v5.4s, v13.16b, v29.16b", 0x4e9d_9da5),
            ("smmla v5.4s, v13.16b, v29.16b", 0x4e9d_a5a5),
            ("ummla v5.4s, v13.16b, v29.16b", 0x6e9d_a5a5),
            ("usmmla v5.4s, v13.16b, v29.16b", 0x4e9d_ada5),
            // Pairwise/across add
            ("saddlp v5.4h, v13.8b", 0x0e20_29a5),
            ("saddlp v5.8h, v13.16b", 0x4e20_29a5),
            ("saddlp v5.1d, v13.2s", 0x0ea0_29a5),
            ("uaddlp v5.8h, v13.16b", 0x6e20_29a5),
            ("saddlv h5, v13.16b", 0x4e30_39a5),
            ("uaddlv d5, v13.4s", 0x6eb0_39a5),
            ("addp d5, v13.2d", 0x5ef1_b9a5),
        ];
        for &(stmt, expected) in cases {
            assert_eq!(
                encode_one(stmt),
                expected,
                "encoding mismatch for `{stmt}`"
            );
        }
    }

    #[test]
    fn verify_neon_fp_and_complex_encodings_against_clang() {
        let cases: &[(&str, u32)] = &[
            ("fabd v5.4h, v13.4h, v29.4h", 0x2edd_15a5),
            ("fabd v5.8h, v13.8h, v29.8h", 0x6edd_15a5),
            ("fabd v5.2s, v13.2s, v29.2s", 0x2ebd_d5a5),
            ("fabd v5.4s, v13.4s, v29.4s", 0x6ebd_d5a5),
            ("fabd v5.2d, v13.2d, v29.2d", 0x6efd_d5a5),
            ("fabd d5, d13, d29", 0x7efd_d5a5),
            ("facge v5.4h, v13.4h, v29.4h", 0x2e5d_2da5),
            ("facge v5.8h, v13.8h, v29.8h", 0x6e5d_2da5),
            ("facge v5.2s, v13.2s, v29.2s", 0x2e3d_eda5),
            ("facge v5.4s, v13.4s, v29.4s", 0x6e3d_eda5),
            ("facge v5.2d, v13.2d, v29.2d", 0x6e7d_eda5),
            ("facge h5, h13, h29", 0x7e5d_2da5),
            ("facge s5, s13, s29", 0x7e3d_eda5),
            ("facge d5, d13, d29", 0x7e7d_eda5),
            ("facgt v5.8h, v13.8h, v29.8h", 0x6edd_2da5),
            ("facgt v5.4s, v13.4s, v29.4s", 0x6ebd_eda5),
            ("facgt h5, h13, h29", 0x7edd_2da5),
            ("facgt s5, s13, s29", 0x7ebd_eda5),
            ("facgt d5, d13, d29", 0x7efd_eda5),
            ("fmulx v5.4h, v13.4h, v29.4h", 0x0e5d_1da5),
            ("fmulx v5.8h, v13.8h, v29.8h", 0x4e5d_1da5),
            ("fmulx v5.2s, v13.2s, v29.2s", 0x0e3d_dda5),
            ("fmulx v5.4s, v13.4s, v29.4s", 0x4e3d_dda5),
            ("fmulx v5.2d, v13.2d, v29.2d", 0x4e7d_dda5),
            ("fmulx h5, h13, h29", 0x5e5d_1da5),
            ("fmulx s5, s13, s29", 0x5e3d_dda5),
            ("fmulx d5, d13, d29", 0x5e7d_dda5),
            ("fmax v5.4h, v13.4h, v29.4h", 0x0e5d_35a5),
            ("fmax v5.8h, v13.8h, v29.8h", 0x4e5d_35a5),
            ("fmax h5, h13, h29", 0x1efd_49a5),
            ("fmin v5.8h, v13.8h, v29.8h", 0x4edd_35a5),
            ("fmin h5, h13, h29", 0x1efd_59a5),
            ("fmaxnm v5.8h, v13.8h, v29.8h", 0x4e5d_05a5),
            ("fmaxnm h5, h13, h29", 0x1efd_69a5),
            ("fminnm v5.8h, v13.8h, v29.8h", 0x4edd_05a5),
            ("fminnm h5, h13, h29", 0x1efd_79a5),
            ("faddp v5.4h, v13.4h, v29.4h", 0x2e5d_15a5),
            ("fmaxp v5.8h, v13.8h, v29.8h", 0x6e5d_35a5),
            ("fminp v5.8h, v13.8h, v29.8h", 0x6edd_35a5),
            ("fmaxnmp v5.8h, v13.8h, v29.8h", 0x6e5d_05a5),
            ("fminnmp v5.8h, v13.8h, v29.8h", 0x6edd_05a5),
            ("frecps v5.8h, v13.8h, v29.8h", 0x4e5d_3da5),
            ("frecps h5, h13, h29", 0x5e5d_3da5),
            ("frsqrts v5.8h, v13.8h, v29.8h", 0x4edd_3da5),
            ("frsqrts h5, h13, h29", 0x5edd_3da5),
            ("frecpe v5.8h, v13.8h", 0x4ef9_d9a5),
            ("frecpe h5, h13", 0x5ef9_d9a5),
            ("frsqrte v5.8h, v13.8h", 0x6ef9_d9a5),
            ("frsqrte h5, h13", 0x7ef9_d9a5),
            ("frecpx h5, h13", 0x5ef9_f9a5),
            ("frecpx s5, s13", 0x5ea1_f9a5),
            ("frecpx d5, d13", 0x5ee1_f9a5),
            ("fcvtxn v5.2s, v13.2d", 0x2e61_69a5),
            ("fcvtas v5.4h, v13.4h", 0x0e79_c9a5),
            ("fcvtas v5.8h, v13.8h", 0x4e79_c9a5),
            ("fcvtas h5, h13", 0x5e79_c9a5),
            ("fcvtas w5, h13", 0x1ee4_01a5),
            ("fcvtas x5, h13", 0x9ee4_01a5),
            ("fcvtau w5, h13", 0x1ee5_01a5),
            ("fcvtau x5, h13", 0x9ee5_01a5),
            ("fcvtms w5, h13", 0x1ef0_01a5),
            ("fcvtmu x5, h13", 0x9ef1_01a5),
            ("fcvtns w5, h13", 0x1ee0_01a5),
            ("fcvtnu x5, h13", 0x9ee1_01a5),
            ("fcvtps w5, h13", 0x1ee8_01a5),
            ("fcvtpu x5, h13", 0x9ee9_01a5),
            ("fmaxv h5, v13.4h", 0x0e30_f9a5),
            ("fmaxv h5, v13.8h", 0x4e30_f9a5),
            ("fmaxv s5, v13.4s", 0x6e30_f9a5),
            ("fminv h5, v13.8h", 0x4eb0_f9a5),
            ("fmaxnmv h5, v13.8h", 0x4e30_c9a5),
            ("fminnmv h5, v13.8h", 0x4eb0_c9a5),
            ("faddp s5, v13.2s", 0x7e30_d9a5),
            ("faddp d5, v13.2d", 0x7e70_d9a5),
            ("fmaxp s5, v13.2s", 0x7e30_f9a5),
            ("fminp d5, v13.2d", 0x7ef0_f9a5),
            ("fmaxnmp s5, v13.2s", 0x7e30_c9a5),
            ("fminnmp d5, v13.2d", 0x7ef0_c9a5),
            ("fcvtzs v5.4h, v13.4h, #3", 0x0f1d_fda5),
            ("fcvtzs v5.8h, v13.8h, #3", 0x4f1d_fda5),
            ("fcvtzs v5.4s, v13.4s, #5", 0x4f3b_fda5),
            ("fcvtzs v5.2d, v13.2d, #17", 0x4f6f_fda5),
            ("fcvtzs h5, h13, #3", 0x5f1d_fda5),
            ("fcvtzs s5, s13, #5", 0x5f3b_fda5),
            ("fcvtzs d5, d13, #17", 0x5f6f_fda5),
            ("fcvtzs w5, h13, #3", 0x1ed8_f5a5),
            ("fcvtzs x5, h13, #3", 0x9ed8_f5a5),
            ("fcvtzu w5, h13, #3", 0x1ed9_f5a5),
            ("fcvtzu x5, h13, #3", 0x9ed9_f5a5),
            ("scvtf v5.8h, v13.8h, #3", 0x4f1d_e5a5),
            ("scvtf v5.4s, v13.4s, #5", 0x4f3b_e5a5),
            ("scvtf d5, d13, #17", 0x5f6f_e5a5),
            ("scvtf h5, w13, #3", 0x1ec2_f5a5),
            ("scvtf h5, x13, #3", 0x9ec2_f5a5),
            ("ucvtf h5, w13, #3", 0x1ec3_f5a5),
            ("ucvtf h5, x13, #3", 0x9ec3_f5a5),
            ("frint32z d5, d13", 0x1e68_41a5),
            ("frint32x d5, d13", 0x1e68_c1a5),
            ("frint64z d5, d13", 0x1e69_41a5),
            ("frint64x d5, d13", 0x1e69_c1a5),
            ("frint32z v5.2s, v13.2s", 0x0e21_e9a5),
            ("frint32z v5.4s, v13.4s", 0x4e21_e9a5),
            ("frint32z v5.2d, v13.2d", 0x4e61_e9a5),
            ("frint32x v5.4s, v13.4s", 0x6e21_e9a5),
            ("frint64z v5.4s, v13.4s", 0x4e21_f9a5),
            ("frint64x v5.4s, v13.4s", 0x6e21_f9a5),
            ("fjcvtzs w5, d13", 0x1e7e_01a5),
            ("fmlal v5.2s, v13.2h, v29.2h", 0x0e3d_eda5),
            ("fmlal v5.4s, v13.4h, v29.4h", 0x4e3d_eda5),
            ("fmlal2 v5.2s, v13.2h, v29.2h", 0x2e3d_cda5),
            ("fmlal2 v5.4s, v13.4h, v29.4h", 0x6e3d_cda5),
            ("fmlsl v5.2s, v13.2h, v29.2h", 0x0ebd_eda5),
            ("fmlsl v5.4s, v13.4h, v29.4h", 0x4ebd_eda5),
            ("fmlsl2 v5.2s, v13.2h, v29.2h", 0x2ebd_cda5),
            ("fmlsl2 v5.4s, v13.4h, v29.4h", 0x6ebd_cda5),
            ("fcadd v5.4h, v13.4h, v29.4h, #90", 0x2e5d_e5a5),
            ("fcadd v5.8h, v13.8h, v29.8h, #270", 0x6e5d_f5a5),
            ("fcadd v5.2s, v13.2s, v29.2s, #90", 0x2e9d_e5a5),
            ("fcadd v5.4s, v13.4s, v29.4s, #270", 0x6e9d_f5a5),
            ("fcadd v5.2d, v13.2d, v29.2d, #90", 0x6edd_e5a5),
            ("fcmla v5.4h, v13.4h, v29.4h, #0", 0x2e5d_c5a5),
            ("fcmla v5.8h, v13.8h, v29.8h, #90", 0x6e5d_cda5),
            ("fcmla v5.4s, v13.4s, v29.4s, #180", 0x6e9d_d5a5),
            ("fcmla v5.2d, v13.2d, v29.2d, #270", 0x6edd_dda5),
            ("famax v5.4h, v13.4h, v29.4h", 0x0edd_1da5),
            ("famax v5.8h, v13.8h, v29.8h", 0x4edd_1da5),
            ("famax v5.2s, v13.2s, v29.2s", 0x0ebd_dda5),
            ("famax v5.4s, v13.4s, v29.4s", 0x4ebd_dda5),
            ("famax v5.2d, v13.2d, v29.2d", 0x4efd_dda5),
            ("famin v5.8h, v13.8h, v29.8h", 0x6edd_1da5),
            ("famin v5.4s, v13.4s, v29.4s", 0x6ebd_dda5),
            ("fscale v5.4h, v13.4h, v29.4h", 0x2edd_3da5),
            ("fscale v5.8h, v13.8h, v29.8h", 0x6edd_3da5),
            ("fscale v5.4s, v13.4s, v29.4s", 0x6ebd_fda5),
            ("fscale v5.2d, v13.2d, v29.2d", 0x6efd_fda5),
        ];
        for &(stmt, expected) in cases {
            assert_eq!(
                encode_one(stmt),
                expected,
                "encoding mismatch for `{stmt}`"
            );
        }
    }

    #[test]
    fn verify_ldst_tbl_luti_crypto_mte_rng_encodings_against_clang() {
        let cases: &[(&str, u32)] = &[
            ("ld1 {v5.1d, v6.1d}, [x13]", 0x0c40_ada5),
            ("ld2 {v5.8b, v6.8b}, [x13]", 0x0c40_81a5),
            ("ld2 {v5.16b, v6.16b}, [x13]", 0x4c40_81a5),
            ("ld2 {v5.4h, v6.4h}, [x13]", 0x0c40_85a5),
            ("ld2 {v5.2s, v6.2s}, [x13]", 0x0c40_89a5),
            ("ld2 {v5.2d, v6.2d}, [x13]", 0x4c40_8da5),
            ("st1 {v5.16b, v6.16b}, [x13]", 0x4c00_a1a5),
            ("st1 {v5.16b, v6.16b, v7.16b}, [x13]", 0x4c00_61a5),
            ("st1 {v5.16b, v6.16b, v7.16b, v8.16b}, [x13]", 0x4c00_21a5),
            ("st1 {v5.8b, v6.8b}, [x13]", 0x0c00_a1a5),
            ("st1 {v5.1d, v6.1d}, [x13]", 0x0c00_ada5),
            ("st2 {v5.4h, v6.4h}, [x13]", 0x0c00_85a5),
            ("st2 {v5.8h, v6.8h}, [x13]", 0x4c00_85a5),
            ("st3 {v5.4h, v6.4h, v7.4h}, [x13]", 0x0c00_45a5),
            ("st3 {v5.8h, v6.8h, v7.8h}, [x13]", 0x4c00_45a5),
            ("st4 {v5.4h, v6.4h, v7.4h, v8.4h}, [x13]", 0x0c00_05a5),
            ("st4 {v5.8h, v6.8h, v7.8h, v8.8h}, [x13]", 0x4c00_05a5),
            ("ld2r {v5.8b, v6.8b}, [x13]", 0x0d60_c1a5),
            ("ld2r {v5.16b, v6.16b}, [x13]", 0x4d60_c1a5),
            ("ld2r {v5.4h, v6.4h}, [x13]", 0x0d60_c5a5),
            ("ld2r {v5.2s, v6.2s}, [x13]", 0x0d60_c9a5),
            ("ld2r {v5.1d, v6.1d}, [x13]", 0x0d60_cda5),
            ("ld2r {v5.2d, v6.2d}, [x13]", 0x4d60_cda5),
            ("ld3r {v5.16b, v6.16b, v7.16b}, [x13]", 0x4d40_e1a5),
            ("ld4r {v5.16b, v6.16b, v7.16b, v8.16b}, [x13]", 0x4d60_e1a5),
            ("ld2 {v5.b, v6.b}[11], [x13]", 0x4d60_0da5),
            ("ld2 {v5.h, v6.h}[5], [x13]", 0x4d60_49a5),
            ("ld2 {v5.s, v6.s}[3], [x13]", 0x4d60_91a5),
            ("ld2 {v5.d, v6.d}[1], [x13]", 0x4d60_85a5),
            ("ld3 {v5.b, v6.b, v7.b}[11], [x13]", 0x4d40_2da5),
            ("ld3 {v5.h, v6.h, v7.h}[5], [x13]", 0x4d40_69a5),
            ("ld3 {v5.s, v6.s, v7.s}[3], [x13]", 0x4d40_b1a5),
            ("ld3 {v5.d, v6.d, v7.d}[1], [x13]", 0x4d40_a5a5),
            ("ld4 {v5.b, v6.b, v7.b, v8.b}[11], [x13]", 0x4d60_2da5),
            ("ld4 {v5.h, v6.h, v7.h, v8.h}[5], [x13]", 0x4d60_69a5),
            ("ld4 {v5.s, v6.s, v7.s, v8.s}[3], [x13]", 0x4d60_b1a5),
            ("ld4 {v5.d, v6.d, v7.d, v8.d}[1], [x13]", 0x4d60_a5a5),
            ("st2 {v5.b, v6.b}[11], [x13]", 0x4d20_0da5),
            ("st2 {v5.h, v6.h}[5], [x13]", 0x4d20_49a5),
            ("st2 {v5.s, v6.s}[3], [x13]", 0x4d20_91a5),
            ("st2 {v5.d, v6.d}[1], [x13]", 0x4d20_85a5),
            ("st3 {v5.h, v6.h, v7.h}[5], [x13]", 0x4d00_69a5),
            ("st4 {v5.s, v6.s, v7.s, v8.s}[3], [x13]", 0x4d20_b1a5),
            ("tbl v5.8b, {v13.16b}, v29.8b", 0x0e1d_01a5),
            ("tbl v5.16b, {v13.16b}, v29.16b", 0x4e1d_01a5),
            ("tbl v5.16b, {v13.16b, v14.16b}, v29.16b", 0x4e1d_21a5),
            ("tbl v5.16b, {v13.16b, v14.16b, v15.16b}, v29.16b", 0x4e1d_41a5),
            ("tbl v5.16b, {v13.16b, v14.16b, v15.16b, v16.16b}, v29.16b", 0x4e1d_61a5),
            ("tbx v5.8b, {v13.16b}, v29.8b", 0x0e1d_11a5),
            ("tbx v5.16b, {v13.16b}, v29.16b", 0x4e1d_11a5),
            ("tbx v5.16b, {v13.16b, v14.16b}, v29.16b", 0x4e1d_31a5),
            ("tbx v5.16b, {v13.16b, v14.16b, v15.16b}, v29.16b", 0x4e1d_51a5),
            ("tbx v5.16b, {v13.16b, v14.16b, v15.16b, v16.16b}, v29.16b", 0x4e1d_71a5),
            ("luti2 v5.16b, {v13.16b}, v29[0]", 0x4e9d_11a5),
            ("luti2 v5.16b, {v13.16b}, v29[2]", 0x4e9d_51a5),
            ("luti2 v5.16b, {v13.16b}, v29[3]", 0x4e9d_71a5),
            ("luti2 v5.8h, {v13.8h}, v29[0]", 0x4edd_01a5),
            ("luti2 v5.8h, {v13.8h}, v29[5]", 0x4edd_51a5),
            ("luti2 v5.8h, {v13.8h}, v29[7]", 0x4edd_71a5),
            ("luti4 v5.16b, {v13.16b}, v29[0]", 0x4e5d_21a5),
            ("luti4 v5.16b, {v13.16b}, v29[1]", 0x4e5d_61a5),
            ("luti4 v5.8h, {v13.8h, v14.8h}, v29[0]", 0x4e5d_11a5),
            ("luti4 v5.8h, {v13.8h, v14.8h}, v29[2]", 0x4e5d_51a5),
            ("luti4 v5.8h, {v13.8h, v14.8h}, v29[3]", 0x4e5d_71a5),
            ("bcax v5.16b, v13.16b, v29.16b, v7.16b", 0xce3d_1da5),
            ("eor3 v5.16b, v13.16b, v29.16b, v7.16b", 0xce1d_1da5),
            ("rax1 v5.2d, v13.2d, v29.2d", 0xce7d_8da5),
            ("xar v5.2d, v13.2d, v29.2d, #23", 0xce9d_5da5),
            ("sm3ss1 v5.4s, v13.4s, v29.4s, v7.4s", 0xce5d_1da5),
            ("sm3tt1a v5.4s, v13.4s, v29.s[2]", 0xce5d_a1a5),
            ("sm3tt1b v5.4s, v13.4s, v29.s[3]", 0xce5d_b5a5),
            ("sm3tt2a v5.4s, v13.4s, v29.s[1]", 0xce5d_99a5),
            ("sm3tt2b v5.4s, v13.4s, v29.s[2]", 0xce5d_ada5),
            ("sm3partw1 v5.4s, v13.4s, v29.4s", 0xce7d_c1a5),
            ("sm3partw2 v5.4s, v13.4s, v29.4s", 0xce7d_c5a5),
            ("sm4e v5.4s, v13.4s", 0xcec0_85a5),
            ("sm4ekey v5.4s, v13.4s, v29.4s", 0xce7d_c9a5),
            ("irg x5, x13, x29", 0x9add_11a5),
            ("gmi x5, x13, x29", 0x9add_15a5),
            ("ldg x5, [x13]", 0xd960_01a5),
            ("stg x5, [x13]", 0xd920_09a5),
            ("addg x5, x13, #0, #7", 0x9180_1da5),
            ("subp x5, x13, x29", 0x9add_01a5),
            ("mrs x5, rndr", 0xd53b_2405),
            ("mrs x5, rndrrs", 0xd53b_2425),
            ("sshl d5, d13, d29", 0x5efd_45a5),
            ("ushl d5, d13, d29", 0x7efd_45a5),
        ];
        for &(stmt, expected) in cases {
            assert_eq!(
                encode_one(stmt),
                expected,
                "encoding mismatch for `{stmt}`"
            );
        }
        // Multi-line templates emitted by wz-mir (`faddv.f32.v4f32`, `rndr`, `rndrrs`)
        let faddv_steps =
            parse_template_for_test("faddp v0.4s, v1.4s, v1.4s\nfaddp s0, v0.2s").unwrap();
        assert_eq!(faddv_steps.len(), 2);
        let rndr_steps = parse_template_for_test("mrs x0, rndr\ncset w1, eq").unwrap();
        assert_eq!(rndr_steps.len(), 2);
        let rndrrs_steps = parse_template_for_test("mrs x0, rndrrs\ncset w1, eq").unwrap();
        assert_eq!(rndrrs_steps.len(), 2);
    }

    #[test]
    fn v128_f16_abi_load_store_bitcast_and_fp16_inline_asm_compile() {
        use wz_ir::{
            AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Opcode,
            Signature, TargetSpec, TypeId, verify_module,
        };

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_F16, TypeId::V128_F16, TypeId::PTR],
            vec![TypeId::V128_F16],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("f16_vec_fabd", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (a, bv, out_ptr) = (f.params[0], f.params[1], f.params[2]);
            let mut bd = FunctionBuilder::new(f);
            bd.switch_to_block(bb);
            // Bitcast V128_F16 <-> V128_I16 around `.8h` FP16 NEON inline asm
            let a_i16 = bd.cast(Opcode::Bitcast, a, TypeId::V128_I16);
            let b_i16 = bd.cast(Opcode::Bitcast, bv, TypeId::V128_I16);
            let res_i16 = bd
                .inline_asm(
                    AsmData {
                        template: "fabd v0.8h, v1.8h, v2.8h".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "v0".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "v1".to_owned(),
                                value: a_i16,
                            },
                            AsmOperandKind::In {
                                constraint: "v2".to_owned(),
                                value: b_i16,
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
                    TypeId::V128_I16,
                )
                .unwrap();
            let res_f16 = bd.cast(Opcode::Bitcast, res_i16, TypeId::V128_F16);
            // Also exercise Q-register store + reload of TypeId::V128_F16
            bd.store(out_ptr, res_f16, 16);
            let reloaded = bd.load(out_ptr, TypeId::V128_F16, 16);
            bd.ret(&[reloaded]);
        }
        verify_module(&m).expect("V128_F16 module must verify");
        let func_syms = [crate::enc::SymRef(0)];
        let ctx = crate::ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = crate::compile_module(&m, &ctx).expect("V128_F16 module must compile");
        let code = &compiled.functions[0].bytes;
        // Verify emitted code contains `fabd v0.8h, v1.8h, v2.8h` (`0x6ec2_1420`)
        let words: Vec<u32> = code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert!(
            words.contains(&0x6ec2_1420),
            "expected fabd v0.8h, v1.8h, v2.8h (0x6ec21420) in {words:#x?}"
        );
    }
}
