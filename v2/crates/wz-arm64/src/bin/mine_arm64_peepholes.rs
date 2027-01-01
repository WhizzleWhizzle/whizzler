//! Pure-Rust offline ARM64 peephole-window canonicalizer and pattern ranker.
//!
//! Reads per-PID TSV runs produced when compiling with
//! `WHIZZLER_MINE_PEEPHOLES=<dir>`, decodes the 32-bit AArch64 instructions,
//! extracts dataflow-connected sliding windows (plus optional trailing
//! conditional branches), canonicalizes register names and non-semantic
//! immediates, tracks provably dead intermediate registers and NZCV flags,
//! and ranks the top recurring patterns across release code and hot loops.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

const CONDS: [&str; 16] = [
    "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];
const SHIFTS: [&str; 4] = ["lsl", "lsr", "asr", "ror"];
const EXTENDS: [&str; 8] = ["uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"];

#[derive(Clone, Debug)]
enum Tok {
    Gpr(u8, char),
    Vreg(u8, &'static str),
    Imm(i64, bool),
    Off(i64),
    Lit(String),
    LBrack,
    RBrack(bool),
}

#[derive(Clone, Debug)]
struct DecodedInst {
    mnemonic: String,
    tokens: Vec<Tok>,
    reads_gpr: u32,
    writes_gpr: u32,
    reads_vreg: u32,
    writes_vreg: u32,
    reads_flags: bool,
    writes_flags: bool,
    is_mem: bool,
    mem_base: Option<u8>,
    decoded: bool,
}

impl DecodedInst {
    fn new(mnemonic: impl Into<String>, tokens: Vec<Tok>) -> Self {
        Self {
            mnemonic: mnemonic.into(),
            tokens,
            reads_gpr: 0,
            writes_gpr: 0,
            reads_vreg: 0,
            writes_vreg: 0,
            reads_flags: false,
            writes_flags: false,
            is_mem: false,
            mem_base: None,
            decoded: true,
        }
    }
}

#[inline]
const fn gpr_sp(r: u32) -> u8 {
    if r == 31 { 31 } else { r as u8 }
}

#[inline]
const fn gpr_zr(r: u32) -> u8 {
    if r == 31 { 32 } else { r as u8 }
}

#[inline]
const fn gbit(r: u8) -> u32 {
    if r <= 30 { 1u32 << r } else { 0 }
}

#[inline]
const fn vbit(r: u8) -> u32 {
    if r <= 31 { 1u32 << r } else { 0 }
}

#[inline]
const fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

fn decode_bitmask(sf: u32, n_bit: u32, immr: u32, imms: u32) -> Option<u64> {
    let reg_size = if sf != 0 { 64u32 } else { 32u32 };
    let combined = (n_bit << 6) | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 || (sf == 0 && len > 5) {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let welem = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let elem_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let rotated = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & elem_mask
    };
    let mut mask = 0u64;
    let mut shift = 0u32;
    while shift < reg_size {
        mask |= rotated << shift;
        shift += esize;
    }
    Some(mask)
}

fn decode_ls_op(size: u32, opc: u32) -> (&'static str, char, bool) {
    let is_load = opc != 0;
    let (op, wc) = match (size, opc) {
        (0, 0) => ("strb", 'w'),
        (0, 1) => ("ldrb", 'w'),
        (0, 2) => ("ldrsb", 'x'),
        (0, 3) => ("ldrsb", 'w'),
        (1, 0) => ("strh", 'w'),
        (1, 1) => ("ldrh", 'w'),
        (1, 2) => ("ldrsh", 'x'),
        (1, 3) => ("ldrsh", 'w'),
        (2, 0) => ("str", 'w'),
        (2, 1) => ("ldr", 'w'),
        (2, 2) => ("ldrsw", 'x'),
        (3, 0) => ("str", 'x'),
        (3, 1) => ("ldr", 'x'),
        _ => ("ls", 'x'),
    };
    (op, wc, is_load)
}

fn decode_word(w: u32) -> DecodedInst {
    // 1. Add/Sub (immediate)
    if (w & 0x1F80_0000) == 0x1100_0000 {
        let sf = (w >> 31) & 1;
        let sub = (w >> 30) & 1;
        let set_f = (w >> 29) & 1;
        let sh = (w >> 22) & 1;
        let imm12 = (w >> 10) & 0xFFF;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let imm = i64::from(if sh != 0 { imm12 << 12 } else { imm12 });
        let rn_id = gpr_sp(rn);
        if set_f != 0 && rd == 31 {
            let op = if sub != 0 { "cmp" } else { "cmn" };
            let mut ins = DecodedInst::new(op, vec![Tok::Gpr(rn_id, wc), Tok::Imm(imm, false)]);
            ins.reads_gpr = gbit(rn_id);
            ins.writes_flags = true;
            return ins;
        }
        let rd_id = if set_f != 0 { gpr_zr(rd) } else { gpr_sp(rd) };
        if sub == 0 && set_f == 0 && imm == 0 && (rn == 31 || rd == 31) {
            let mut ins = DecodedInst::new("mov", vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc)]);
            ins.reads_gpr = gbit(rn_id);
            ins.writes_gpr = gbit(rd_id);
            return ins;
        }
        let op = match (sub != 0, set_f != 0) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let mut ins = DecodedInst::new(
            op,
            vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Imm(imm, false)],
        );
        ins.reads_gpr = gbit(rn_id);
        ins.writes_gpr = gbit(rd_id);
        ins.writes_flags = set_f != 0;
        return ins;
    }

    // 2. Logical (immediate)
    if (w & 0x1F80_0000) == 0x1200_0000 {
        let sf = (w >> 31) & 1;
        let opc = (w >> 29) & 3;
        let n_bit = (w >> 22) & 1;
        let immr = (w >> 16) & 63;
        let imms = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let imm_tok = match decode_bitmask(sf, n_bit, immr, imms) {
            Some(v) => Tok::Lit(format!("#{v:#x}")),
            None => Tok::Lit(format!("#bm({n_bit},{immr},{imms})")),
        };
        let rn_id = gpr_zr(rn);
        if opc == 3 && rd == 31 {
            let mut ins = DecodedInst::new("tst", vec![Tok::Gpr(rn_id, wc), imm_tok]);
            ins.reads_gpr = gbit(rn_id);
            ins.writes_flags = true;
            return ins;
        }
        let rd_id = if opc == 3 { gpr_zr(rd) } else { gpr_sp(rd) };
        if opc == 1 && rn == 31 {
            let mut ins = DecodedInst::new("mov", vec![Tok::Gpr(rd_id, wc), imm_tok]);
            ins.writes_gpr = gbit(rd_id);
            return ins;
        }
        let op = ["and", "orr", "eor", "ands"][opc as usize];
        let mut ins = DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), imm_tok]);
        ins.reads_gpr = gbit(rn_id);
        ins.writes_gpr = gbit(rd_id);
        ins.writes_flags = opc == 3;
        return ins;
    }

    // 3. Move wide (immediate)
    if (w & 0x1F80_0000) == 0x1280_0000 {
        let sf = (w >> 31) & 1;
        let opc = (w >> 29) & 3;
        let hw = (w >> 21) & 3;
        let imm16 = (w >> 5) & 0xFFFF;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let op = match opc {
            0 => "movn",
            2 => "movz",
            3 => "movk",
            _ => "movw",
        };
        let rd_id = gpr_zr(rd);
        let mut toks = vec![Tok::Gpr(rd_id, wc), Tok::Imm(i64::from(imm16), false)];
        if hw != 0 {
            toks.push(Tok::Lit(format!("lsl #{}", hw * 16)));
        }
        let mut ins = DecodedInst::new(op, toks);
        if opc == 3 {
            ins.reads_gpr = gbit(rd_id);
        }
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 4. Bitfield (`sbfm`/`bfm`/`ubfm` + standard aliases)
    if (w & 0x1F80_0000) == 0x1300_0000 {
        let sf = (w >> 31) & 1;
        let opc = (w >> 29) & 3;
        let immr = (w >> 16) & 63;
        let imms = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let max_bit = if sf != 0 { 63 } else { 31 };
        let rd_id = gpr_zr(rd);
        let rn_id = gpr_zr(rn);
        let reads = if opc == 1 { gbit(rn_id) | gbit(rd_id) } else { gbit(rn_id) };

        let mut ins = if opc == 2 {
            if immr == 0 && imms == 7 {
                DecodedInst::new("uxtb", vec![Tok::Gpr(rd_id, 'w'), Tok::Gpr(rn_id, 'w')])
            } else if immr == 0 && imms == 15 {
                DecodedInst::new("uxth", vec![Tok::Gpr(rd_id, 'w'), Tok::Gpr(rn_id, 'w')])
            } else if imms == max_bit {
                DecodedInst::new(
                    "lsr",
                    vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Imm(i64::from(immr), true)],
                )
            } else if imms + 1 == immr {
                DecodedInst::new(
                    "lsl",
                    vec![
                        Tok::Gpr(rd_id, wc),
                        Tok::Gpr(rn_id, wc),
                        Tok::Imm(i64::from(max_bit + 1 - immr), true),
                    ],
                )
            } else if imms >= immr {
                DecodedInst::new(
                    "ubfx",
                    vec![
                        Tok::Gpr(rd_id, wc),
                        Tok::Gpr(rn_id, wc),
                        Tok::Imm(i64::from(immr), true),
                        Tok::Imm(i64::from(imms - immr + 1), true),
                    ],
                )
            } else {
                let lsb = (max_bit + 1 - immr) & max_bit;
                DecodedInst::new(
                    "ubfiz",
                    vec![
                        Tok::Gpr(rd_id, wc),
                        Tok::Gpr(rn_id, wc),
                        Tok::Imm(i64::from(lsb), true),
                        Tok::Imm(i64::from(imms + 1), true),
                    ],
                )
            }
        } else if opc == 0 {
            if immr == 0 && matches!(imms, 7 | 15 | 31) {
                let op = match imms {
                    7 => "sxtb",
                    15 => "sxth",
                    _ => "sxtw",
                };
                DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, 'w')])
            } else if imms == max_bit {
                DecodedInst::new(
                    "asr",
                    vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Imm(i64::from(immr), true)],
                )
            } else if imms >= immr {
                DecodedInst::new(
                    "sbfx",
                    vec![
                        Tok::Gpr(rd_id, wc),
                        Tok::Gpr(rn_id, wc),
                        Tok::Imm(i64::from(immr), true),
                        Tok::Imm(i64::from(imms - immr + 1), true),
                    ],
                )
            } else {
                DecodedInst::new(
                    "sbfm",
                    vec![
                        Tok::Gpr(rd_id, wc),
                        Tok::Gpr(rn_id, wc),
                        Tok::Imm(i64::from(immr), true),
                        Tok::Imm(i64::from(imms), true),
                    ],
                )
            }
        } else {
            let op = if opc == 1 { "bfm" } else { "bf" };
            DecodedInst::new(
                op,
                vec![
                    Tok::Gpr(rd_id, wc),
                    Tok::Gpr(rn_id, wc),
                    Tok::Imm(i64::from(immr), true),
                    Tok::Imm(i64::from(imms), true),
                ],
            )
        };
        ins.reads_gpr = reads;
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 5. Extract (`extr` / `ror`)
    if (w & 0x1F80_0000) == 0x1380_0000 {
        let sf = (w >> 31) & 1;
        let rm = (w >> 16) & 31;
        let imms = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        let mut ins = if rn == rm {
            DecodedInst::new(
                "ror",
                vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Imm(i64::from(imms), true)],
            )
        } else {
            DecodedInst::new(
                "extr",
                vec![
                    Tok::Gpr(rd_id, wc),
                    Tok::Gpr(rn_id, wc),
                    Tok::Gpr(rm_id, wc),
                    Tok::Imm(i64::from(imms), true),
                ],
            )
        };
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 6. Logical (shifted register)
    if (w & 0x1F00_0000) == 0x0A00_0000 {
        let sf = (w >> 31) & 1;
        let opc = (w >> 29) & 3;
        let sh = ((w >> 22) & 3) as usize;
        let inv = (w >> 21) & 1;
        let rm = (w >> 16) & 31;
        let imm6 = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        if opc == 1 && inv == 0 && rn == 31 && sh == 0 && imm6 == 0 {
            let mut ins = DecodedInst::new("mov", vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rm_id, wc)]);
            ins.reads_gpr = gbit(rm_id);
            ins.writes_gpr = gbit(rd_id);
            return ins;
        }
        if opc == 1 && inv != 0 && rn == 31 {
            let mut toks = vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rm_id, wc)];
            if imm6 != 0 {
                toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
            }
            let mut ins = DecodedInst::new("mvn", toks);
            ins.reads_gpr = gbit(rm_id);
            ins.writes_gpr = gbit(rd_id);
            return ins;
        }
        if opc == 3 && inv == 0 && rd == 31 {
            let mut toks = vec![Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)];
            if imm6 != 0 {
                toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
            }
            let mut ins = DecodedInst::new("tst", toks);
            ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
            ins.writes_flags = true;
            return ins;
        }
        let op = match (opc, inv != 0) {
            (0, false) => "and",
            (0, true) => "bic",
            (1, false) => "orr",
            (1, true) => "orn",
            (2, false) => "eor",
            (2, true) => "eon",
            (3, false) => "ands",
            _ => "bics",
        };
        let mut toks = vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)];
        if imm6 != 0 {
            toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
        }
        let mut ins = DecodedInst::new(op, toks);
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        ins.writes_flags = opc == 3;
        return ins;
    }

    // 7. Add/Sub (shifted register)
    if (w & 0x1F20_0000) == 0x0B00_0000 {
        let sf = (w >> 31) & 1;
        let sub = (w >> 30) & 1;
        let set_f = (w >> 29) & 1;
        let sh = ((w >> 22) & 3) as usize;
        let rm = (w >> 16) & 31;
        let imm6 = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        if set_f != 0 && rd == 31 {
            let op = if sub != 0 { "cmp" } else { "cmn" };
            let mut toks = vec![Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)];
            if imm6 != 0 {
                toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
            }
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
            ins.writes_flags = true;
            return ins;
        }
        if sub != 0 && rn == 31 {
            let op = if set_f != 0 { "negs" } else { "neg" };
            let mut toks = vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rm_id, wc)];
            if imm6 != 0 {
                toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
            }
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = gbit(rm_id);
            ins.writes_gpr = gbit(rd_id);
            ins.writes_flags = set_f != 0;
            return ins;
        }
        let op = match (sub != 0, set_f != 0) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let mut toks = vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)];
        if imm6 != 0 {
            toks.push(Tok::Lit(format!("{} #{imm6}", SHIFTS[sh])));
        }
        let mut ins = DecodedInst::new(op, toks);
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        ins.writes_flags = set_f != 0;
        return ins;
    }

    // 8. Add/Sub (extended register)
    if (w & 0x1FE0_0000) == 0x0B20_0000 {
        let sf = (w >> 31) & 1;
        let sub = (w >> 30) & 1;
        let set_f = (w >> 29) & 1;
        let rm = (w >> 16) & 31;
        let opt = ((w >> 13) & 7) as usize;
        let imm3 = (w >> 10) & 7;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let rm_w = if (opt & 3) == 3 { 'x' } else { 'w' };
        let rn_id = gpr_sp(rn);
        let rm_id = gpr_zr(rm);
        let ext = if imm3 != 0 {
            format!("{} #{imm3}", EXTENDS[opt])
        } else {
            EXTENDS[opt].to_string()
        };
        if set_f != 0 && rd == 31 {
            let op = if sub != 0 { "cmp" } else { "cmn" };
            let mut ins =
                DecodedInst::new(op, vec![Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, rm_w), Tok::Lit(ext)]);
            ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
            ins.writes_flags = true;
            return ins;
        }
        let rd_id = if set_f != 0 { gpr_zr(rd) } else { gpr_sp(rd) };
        let op = match (sub != 0, set_f != 0) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let mut ins = DecodedInst::new(
            op,
            vec![
                Tok::Gpr(rd_id, wc),
                Tok::Gpr(rn_id, wc),
                Tok::Gpr(rm_id, rm_w),
                Tok::Lit(ext),
            ],
        );
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        ins.writes_flags = set_f != 0;
        return ins;
    }

    // 9. Add/Sub with carry
    if (w & 0x1FE0_FC00) == 0x1A00_0000 {
        let sf = (w >> 31) & 1;
        let sub = (w >> 30) & 1;
        let set_f = (w >> 29) & 1;
        let rm = (w >> 16) & 31;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let op = match (sub != 0, set_f != 0) {
            (false, false) => "adc",
            (false, true) => "adcs",
            (true, false) => "sbc",
            (true, true) => "sbcs",
        };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        let mut ins =
            DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)]);
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        ins.reads_flags = true;
        ins.writes_flags = set_f != 0;
        return ins;
    }

    // 10. Conditional compare (`ccmp`/`ccmn`)
    if (w & 0x1FE0_0410) == 0x1A40_0000 && ((w >> 29) & 1) == 1 {
        let sf = (w >> 31) & 1;
        let sub = (w >> 30) & 1;
        let is_imm = (w >> 11) & 1;
        let rm_or_imm = (w >> 16) & 31;
        let cond = ((w >> 12) & 15) as usize;
        let rn = (w >> 5) & 31;
        let nzcv = w & 15;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let op = if sub != 0 { "ccmp" } else { "ccmn" };
        let rn_id = gpr_zr(rn);
        let mut ins = if is_imm != 0 {
            DecodedInst::new(
                op,
                vec![
                    Tok::Gpr(rn_id, wc),
                    Tok::Imm(i64::from(rm_or_imm), true),
                    Tok::Imm(i64::from(nzcv), true),
                    Tok::Lit(CONDS[cond].to_string()),
                ],
            )
        } else {
            let rm_id = gpr_zr(rm_or_imm);
            let mut i = DecodedInst::new(
                op,
                vec![
                    Tok::Gpr(rn_id, wc),
                    Tok::Gpr(rm_id, wc),
                    Tok::Imm(i64::from(nzcv), true),
                    Tok::Lit(CONDS[cond].to_string()),
                ],
            );
            i.reads_gpr = gbit(rm_id);
            i
        };
        ins.reads_gpr |= gbit(rn_id);
        ins.reads_flags = true;
        ins.writes_flags = true;
        return ins;
    }

    // 11. Conditional select (`csel`/`csinc`/`csinv`/`csneg` + `cset`/`csetm`/`cinc`)
    if (w & 0x1FE0_0800) == 0x1A80_0000 {
        let sf = (w >> 31) & 1;
        let op_bit = (w >> 30) & 1;
        let o2 = (w >> 10) & 1;
        let rm = (w >> 16) & 31;
        let cond = ((w >> 12) & 15) as usize;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        let mut ins = if op_bit == 0 && o2 == 1 && rn == 31 && rm == 31 && cond < 14 {
            DecodedInst::new("cset", vec![Tok::Gpr(rd_id, wc), Tok::Lit(CONDS[cond ^ 1].to_string())])
        } else if op_bit == 1 && o2 == 0 && rn == 31 && rm == 31 && cond < 14 {
            DecodedInst::new("csetm", vec![Tok::Gpr(rd_id, wc), Tok::Lit(CONDS[cond ^ 1].to_string())])
        } else if op_bit == 0 && o2 == 1 && rn == rm && rn != 31 && cond < 14 {
            let mut i = DecodedInst::new(
                "cinc",
                vec![
                    Tok::Gpr(rd_id, wc),
                    Tok::Gpr(rn_id, wc),
                    Tok::Lit(CONDS[cond ^ 1].to_string()),
                ],
            );
            i.reads_gpr = gbit(rn_id);
            i
        } else {
            let op = match (op_bit, o2) {
                (0, 0) => "csel",
                (0, 1) => "csinc",
                (1, 0) => "csinv",
                _ => "csneg",
            };
            let mut i = DecodedInst::new(
                op,
                vec![
                    Tok::Gpr(rd_id, wc),
                    Tok::Gpr(rn_id, wc),
                    Tok::Gpr(rm_id, wc),
                    Tok::Lit(CONDS[cond].to_string()),
                ],
            );
            i.reads_gpr = gbit(rn_id) | gbit(rm_id);
            i
        };
        ins.writes_gpr = gbit(rd_id);
        ins.reads_flags = true;
        return ins;
    }

    // 12. Data-processing (2-source)
    if (w & 0x5FE0_0000) == 0x1AC0_0000 {
        let sf = (w >> 31) & 1;
        let opcode = (w >> 10) & 63;
        let rm = (w >> 16) & 31;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let op = match opcode {
            2 => "udiv",
            3 => "sdiv",
            8 => "lslv",
            9 => "lsrv",
            10 => "asrv",
            11 => "rorv",
            _ => "dp2",
        };
        let (rd_id, rn_id, rm_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm));
        let mut ins =
            DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)]);
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 13. Data-processing (1-source)
    if (w & 0x5FE0_0000) == 0x5AC0_0000 {
        let sf = (w >> 31) & 1;
        let opcode = (w >> 10) & 63;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let op = match opcode {
            0 => "rbit",
            1 => "rev16",
            2 => "rev32",
            3 => "rev",
            4 => "clz",
            5 => "cls",
            _ => "dp1",
        };
        let (rd_id, rn_id) = (gpr_zr(rd), gpr_zr(rn));
        let mut ins = DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc)]);
        ins.reads_gpr = gbit(rn_id);
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 14. Data-processing (3-source: mul/madd/msub/umulh/smulh)
    if (w & 0x1F00_0000) == 0x1B00_0000 {
        let sf = (w >> 31) & 1;
        let op31 = (w >> 21) & 7;
        let o0 = (w >> 15) & 1;
        let rm = (w >> 16) & 31;
        let ra = (w >> 10) & 31;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let (rd_id, rn_id, rm_id, ra_id) = (gpr_zr(rd), gpr_zr(rn), gpr_zr(rm), gpr_zr(ra));
        let mut ins = if op31 == 0 && o0 == 0 && ra == 31 {
            DecodedInst::new("mul", vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)])
        } else if op31 == 0 && o0 == 1 && ra == 31 {
            DecodedInst::new("mneg", vec![Tok::Gpr(rd_id, wc), Tok::Gpr(rn_id, wc), Tok::Gpr(rm_id, wc)])
        } else if op31 == 4 || op31 == 6 {
            let op = if op31 == 4 { "smulh" } else { "umulh" };
            DecodedInst::new(op, vec![Tok::Gpr(rd_id, 'x'), Tok::Gpr(rn_id, 'x'), Tok::Gpr(rm_id, 'x')])
        } else {
            let op = match (op31, o0) {
                (0, 0) => "madd",
                (0, 1) => "msub",
                (1, 0) => "smaddl",
                (1, 1) => "smsubl",
                (5, 0) => "umaddl",
                (5, 1) => "umsubl",
                _ => "dp3",
            };
            let src_w = if op31 == 1 || op31 == 5 { 'w' } else { wc };
            DecodedInst::new(
                op,
                vec![
                    Tok::Gpr(rd_id, wc),
                    Tok::Gpr(rn_id, src_w),
                    Tok::Gpr(rm_id, src_w),
                    Tok::Gpr(ra_id, wc),
                ],
            )
        };
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id) | if ra != 31 { gbit(ra_id) } else { 0 };
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 15. Load/Store register (unsigned immediate offset)
    if (w & 0x3B00_0000) == 0x3900_0000 {
        let size = (w >> 30) & 3;
        let v = (w >> 26) & 1;
        let opc = (w >> 22) & 3;
        let imm12 = (w >> 10) & 0xFFF;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        let rn_id = gpr_sp(rn);
        if v == 0 {
            let (op, wc, is_load) = decode_ls_op(size, opc);
            let off = i64::from(imm12 << size);
            let rt_id = gpr_zr(rt);
            let mut toks = vec![Tok::Gpr(rt_id, wc), Tok::LBrack, Tok::Gpr(rn_id, 'x')];
            if off != 0 {
                toks.push(Tok::Off(off));
            }
            toks.push(Tok::RBrack(false));
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = if is_load { gbit(rn_id) } else { gbit(rn_id) | gbit(rt_id) };
            ins.writes_gpr = if is_load { gbit(rt_id) } else { 0 };
            ins.is_mem = true;
            ins.mem_base = Some(rn_id);
            return ins;
        }
        let is_load = (opc & 1) == 1;
        let fp_sz = ((opc & 2) << 1) | size;
        let off = i64::from(imm12 << fp_sz);
        let vsuf = match fp_sz {
            0 => "b",
            1 => "h",
            2 => "s",
            3 => "d",
            _ => "q",
        };
        let mut toks = vec![Tok::Vreg(rt as u8, vsuf), Tok::LBrack, Tok::Gpr(rn_id, 'x')];
        if off != 0 {
            toks.push(Tok::Off(off));
        }
        toks.push(Tok::RBrack(false));
        let mut ins = DecodedInst::new(if is_load { "ldr" } else { "str" }, toks);
        ins.reads_gpr = gbit(rn_id);
        if is_load {
            ins.writes_vreg = vbit(rt as u8);
        } else {
            ins.reads_vreg = vbit(rt as u8);
        }
        ins.is_mem = true;
        ins.mem_base = Some(rn_id);
        return ins;
    }

    // 16. Load/Store register (register offset)
    if (w & 0x3B20_0C00) == 0x3820_0800 {
        let size = (w >> 30) & 3;
        let v = (w >> 26) & 1;
        let opc = (w >> 22) & 3;
        let rm = (w >> 16) & 31;
        let opt = ((w >> 13) & 7) as usize;
        let s_bit = (w >> 12) & 1;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        let rn_id = gpr_sp(rn);
        let rm_id = gpr_zr(rm);
        let rm_w = if (opt & 1) != 0 { 'x' } else { 'w' };
        let scale = if v != 0 { ((opc & 2) << 1) | size } else { size };
        let shift_txt = if s_bit != 0 && scale != 0 {
            Some(format!("{} #{scale}", EXTENDS[opt]))
        } else if opt != 3 {
            Some(EXTENDS[opt].to_string())
        } else {
            None
        };
        if v == 0 {
            let (op, wc, is_load) = decode_ls_op(size, opc);
            let rt_id = gpr_zr(rt);
            let mut toks = vec![
                Tok::Gpr(rt_id, wc),
                Tok::LBrack,
                Tok::Gpr(rn_id, 'x'),
                Tok::Gpr(rm_id, rm_w),
            ];
            if let Some(st) = shift_txt {
                toks.push(Tok::Lit(st));
            }
            toks.push(Tok::RBrack(false));
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = if is_load {
                gbit(rn_id) | gbit(rm_id)
            } else {
                gbit(rn_id) | gbit(rm_id) | gbit(rt_id)
            };
            ins.writes_gpr = if is_load { gbit(rt_id) } else { 0 };
            ins.is_mem = true;
            ins.mem_base = Some(rn_id);
            return ins;
        }
        let is_load = (opc & 1) == 1;
        let vsuf = match scale {
            0 => "b",
            1 => "h",
            2 => "s",
            3 => "d",
            _ => "q",
        };
        let mut toks = vec![
            Tok::Vreg(rt as u8, vsuf),
            Tok::LBrack,
            Tok::Gpr(rn_id, 'x'),
            Tok::Gpr(rm_id, rm_w),
        ];
        if let Some(st) = shift_txt {
            toks.push(Tok::Lit(st));
        }
        toks.push(Tok::RBrack(false));
        let mut ins = DecodedInst::new(if is_load { "ldr" } else { "str" }, toks);
        ins.reads_gpr = gbit(rn_id) | gbit(rm_id);
        if is_load {
            ins.writes_vreg = vbit(rt as u8);
        } else {
            ins.reads_vreg = vbit(rt as u8);
        }
        ins.is_mem = true;
        ins.mem_base = Some(rn_id);
        return ins;
    }

    // 17. Load/Store unscaled / pre-index / post-index
    if (w & 0x3B20_0000) == 0x3800_0000 {
        let size = (w >> 30) & 3;
        let v = (w >> 26) & 1;
        let opc = (w >> 22) & 3;
        let imm9 = sign_extend((w >> 12) & 0x1FF, 9);
        let mode = (w >> 10) & 3;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        let rn_id = gpr_sp(rn);
        let wb = mode == 1 || mode == 3;
        if v == 0 {
            let (base_op, wc, is_load) = decode_ls_op(size, opc);
            let rt_id = gpr_zr(rt);
            let op = if mode == 0 {
                base_op.replace("dr", "dur").replace("tr", "tur")
            } else {
                base_op.to_string()
            };
            let mut toks = vec![Tok::Gpr(rt_id, wc), Tok::LBrack, Tok::Gpr(rn_id, 'x')];
            match mode {
                1 => {
                    toks.push(Tok::RBrack(false));
                    toks.push(Tok::Off(imm9));
                }
                3 => {
                    toks.push(Tok::Off(imm9));
                    toks.push(Tok::RBrack(true));
                }
                _ => {
                    if imm9 != 0 {
                        toks.push(Tok::Off(imm9));
                    }
                    toks.push(Tok::RBrack(false));
                }
            }
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = if is_load { gbit(rn_id) } else { gbit(rn_id) | gbit(rt_id) };
            ins.writes_gpr = (if is_load { gbit(rt_id) } else { 0 }) | (if wb { gbit(rn_id) } else { 0 });
            ins.is_mem = true;
            ins.mem_base = Some(rn_id);
            return ins;
        }
        let is_load = (opc & 1) == 1;
        let fp_sz = ((opc & 2) << 1) | size;
        let vsuf = match fp_sz {
            0 => "b",
            1 => "h",
            2 => "s",
            3 => "d",
            _ => "q",
        };
        let op = match (is_load, mode == 0) {
            (true, true) => "ldur",
            (false, true) => "stur",
            (true, false) => "ldr",
            (false, false) => "str",
        };
        let mut toks = vec![Tok::Vreg(rt as u8, vsuf), Tok::LBrack, Tok::Gpr(rn_id, 'x')];
        match mode {
            1 => {
                toks.push(Tok::RBrack(false));
                toks.push(Tok::Off(imm9));
            }
            3 => {
                toks.push(Tok::Off(imm9));
                toks.push(Tok::RBrack(true));
            }
            _ => {
                if imm9 != 0 {
                    toks.push(Tok::Off(imm9));
                }
                toks.push(Tok::RBrack(false));
            }
        }
        let mut ins = DecodedInst::new(op, toks);
        ins.reads_gpr = gbit(rn_id);
        ins.writes_gpr = if wb { gbit(rn_id) } else { 0 };
        if is_load {
            ins.writes_vreg = vbit(rt as u8);
        } else {
            ins.reads_vreg = vbit(rt as u8);
        }
        ins.is_mem = true;
        ins.mem_base = Some(rn_id);
        return ins;
    }

    // 18. Load/Store Pair (`ldp`/`stp`)
    if (w & 0x3A00_0000) == 0x2800_0000 {
        let opc = (w >> 30) & 3;
        let v = (w >> 26) & 1;
        let mode = (w >> 23) & 3;
        let is_load = ((w >> 22) & 1) != 0;
        let imm7 = sign_extend((w >> 15) & 0x7F, 7);
        let rt2 = (w >> 10) & 31;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        let rn_id = gpr_sp(rn);
        let wb = mode == 1 || mode == 3;
        let op = match (is_load, mode == 0) {
            (true, true) => "ldnp",
            (false, true) => "stnp",
            (true, false) => "ldp",
            (false, false) => "stp",
        };
        if v == 0 {
            let scale = 2 + (opc >> 1);
            let wc = if (opc & 2) != 0 { 'x' } else { 'w' };
            let off = imm7 << scale;
            let (rt_id, rt2_id) = (gpr_zr(rt), gpr_zr(rt2));
            let mut toks =
                vec![Tok::Gpr(rt_id, wc), Tok::Gpr(rt2_id, wc), Tok::LBrack, Tok::Gpr(rn_id, 'x')];
            match mode {
                1 => {
                    toks.push(Tok::RBrack(false));
                    toks.push(Tok::Off(off));
                }
                3 => {
                    toks.push(Tok::Off(off));
                    toks.push(Tok::RBrack(true));
                }
                _ => {
                    if off != 0 {
                        toks.push(Tok::Off(off));
                    }
                    toks.push(Tok::RBrack(false));
                }
            }
            let mut ins = DecodedInst::new(op, toks);
            ins.reads_gpr = if is_load {
                gbit(rn_id)
            } else {
                gbit(rn_id) | gbit(rt_id) | gbit(rt2_id)
            };
            ins.writes_gpr =
                (if is_load { gbit(rt_id) | gbit(rt2_id) } else { 0 }) | (if wb { gbit(rn_id) } else { 0 });
            ins.is_mem = true;
            ins.mem_base = Some(rn_id);
            return ins;
        }
        let scale = 2 + opc;
        let vsuf = match opc {
            0 => "s",
            1 => "d",
            _ => "q",
        };
        let off = imm7 << scale;
        let mut toks = vec![
            Tok::Vreg(rt as u8, vsuf),
            Tok::Vreg(rt2 as u8, vsuf),
            Tok::LBrack,
            Tok::Gpr(rn_id, 'x'),
        ];
        match mode {
            1 => {
                toks.push(Tok::RBrack(false));
                toks.push(Tok::Off(off));
            }
            3 => {
                toks.push(Tok::Off(off));
                toks.push(Tok::RBrack(true));
            }
            _ => {
                if off != 0 {
                    toks.push(Tok::Off(off));
                }
                toks.push(Tok::RBrack(false));
            }
        }
        let mut ins = DecodedInst::new(op, toks);
        ins.reads_gpr = gbit(rn_id);
        ins.writes_gpr = if wb { gbit(rn_id) } else { 0 };
        if is_load {
            ins.writes_vreg = vbit(rt as u8) | vbit(rt2 as u8);
        } else {
            ins.reads_vreg = vbit(rt as u8) | vbit(rt2 as u8);
        }
        ins.is_mem = true;
        ins.mem_base = Some(rn_id);
        return ins;
    }

    // 19. Scalar FP compare (`fcmp`)
    if (w & 0xFF20_FC07) == 0x1E20_2000 {
        let ftype = (w >> 22) & 3;
        let rm = ((w >> 16) & 31) as u8;
        let rn = ((w >> 5) & 31) as u8;
        let is_zero = ((w >> 3) & 1) != 0;
        let vsuf = match ftype {
            0 => "s",
            1 => "d",
            _ => "h",
        };
        let mut ins = if is_zero {
            DecodedInst::new("fcmp", vec![Tok::Vreg(rn, vsuf), Tok::Lit("#0.0".to_string())])
        } else {
            let mut i = DecodedInst::new("fcmp", vec![Tok::Vreg(rn, vsuf), Tok::Vreg(rm, vsuf)]);
            i.reads_vreg = vbit(rm);
            i
        };
        ins.reads_vreg |= vbit(rn);
        ins.writes_flags = true;
        return ins;
    }

    // 20. Scalar FP 2-source (`fadd`/`fsub`/`fmul`/`fdiv`/`fmax`/`fmin`)
    if (w & 0xFF20_0C00) == 0x1E20_0800 {
        let ftype = (w >> 22) & 3;
        let rm = ((w >> 16) & 31) as u8;
        let opc = (w >> 12) & 15;
        let rn = ((w >> 5) & 31) as u8;
        let rd = (w & 31) as u8;
        let vsuf = match ftype {
            0 => "s",
            1 => "d",
            _ => "h",
        };
        let op = match opc {
            0 => "fmul",
            1 => "fdiv",
            2 => "fadd",
            3 => "fsub",
            4 => "fmax",
            5 => "fmin",
            6 => "fmaxnm",
            7 => "fminnm",
            8 => "fnmul",
            _ => "fp2",
        };
        let mut ins = DecodedInst::new(
            op,
            vec![Tok::Vreg(rd, vsuf), Tok::Vreg(rn, vsuf), Tok::Vreg(rm, vsuf)],
        );
        ins.reads_vreg = vbit(rn) | vbit(rm);
        ins.writes_vreg = vbit(rd);
        return ins;
    }

    // 21. GPR <-> FP `fmov` & int/fp conversions
    if (w & 0x5F20_FC00) == 0x1E20_0000 {
        let sf = (w >> 31) & 1;
        let ftype = (w >> 22) & 3;
        let rmode = (w >> 19) & 3;
        let opc = (w >> 16) & 7;
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let wc = if sf != 0 { 'x' } else { 'w' };
        let vsuf = match ftype {
            0 => "s",
            1 => "d",
            _ => "h",
        };
        match (rmode, opc) {
            (0, 6) => {
                let rd_id = gpr_zr(rd);
                let mut ins = DecodedInst::new("fmov", vec![Tok::Gpr(rd_id, wc), Tok::Vreg(rn as u8, vsuf)]);
                ins.writes_gpr = gbit(rd_id);
                ins.reads_vreg = vbit(rn as u8);
                return ins;
            }
            (0, 7) => {
                let rn_id = gpr_zr(rn);
                let mut ins = DecodedInst::new("fmov", vec![Tok::Vreg(rd as u8, vsuf), Tok::Gpr(rn_id, wc)]);
                ins.reads_gpr = gbit(rn_id);
                ins.writes_vreg = vbit(rd as u8);
                return ins;
            }
            (0, 2) | (0, 3) => {
                let rn_id = gpr_zr(rn);
                let op = if opc == 2 { "scvtf" } else { "ucvtf" };
                let mut ins = DecodedInst::new(op, vec![Tok::Vreg(rd as u8, vsuf), Tok::Gpr(rn_id, wc)]);
                ins.reads_gpr = gbit(rn_id);
                ins.writes_vreg = vbit(rd as u8);
                return ins;
            }
            (3, 0) | (3, 1) => {
                let rd_id = gpr_zr(rd);
                let op = if opc == 0 { "fcvtzs" } else { "fcvtzu" };
                let mut ins = DecodedInst::new(op, vec![Tok::Gpr(rd_id, wc), Tok::Vreg(rn as u8, vsuf)]);
                ins.writes_gpr = gbit(rd_id);
                ins.reads_vreg = vbit(rn as u8);
                return ins;
            }
            _ => {}
        }
    }

    // 22. NEON `mov` / `orr` / `and` / `bic` / `eor` / `bsl` (16b / 8b)
    if (w & 0x9F20_FC00) == 0x0E20_1C00 {
        let q = (w >> 30) & 1;
        let u = (w >> 29) & 1;
        let size = (w >> 22) & 3;
        let rm = ((w >> 16) & 31) as u8;
        let rn = ((w >> 5) & 31) as u8;
        let rd = (w & 31) as u8;
        let arr = if q != 0 { "16b" } else { "8b" };
        let op = match (u, size) {
            (0, 0) => "and",
            (0, 1) => "bic",
            (0, 2) if rn == rm => "mov",
            (0, 2) => "orr",
            (0, 3) => "orn",
            (1, 0) => "eor",
            (1, 1) => "bsl",
            (1, 2) => "bit",
            _ => "bif",
        };
        let mut ins = if op == "mov" {
            DecodedInst::new("mov", vec![Tok::Vreg(rd, arr), Tok::Vreg(rn, arr)])
        } else {
            DecodedInst::new(op, vec![Tok::Vreg(rd, arr), Tok::Vreg(rn, arr), Tok::Vreg(rm, arr)])
        };
        ins.reads_vreg = vbit(rn) | vbit(rm) | if u == 1 && size >= 1 { vbit(rd) } else { 0 };
        ins.writes_vreg = vbit(rd);
        return ins;
    }

    // 23. NEON `movi` / `mvni` (zero/byte immediate splat)
    if (w & 0x9FF8_0C00) == 0x0F00_0400 {
        let q = (w >> 30) & 1;
        let rd = (w & 31) as u8;
        let arr = if q != 0 { "16b" } else { "8b" };
        let imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
        let mut ins = DecodedInst::new("movi", vec![Tok::Vreg(rd, arr), Tok::Imm(i64::from(imm8), true)]);
        ins.writes_vreg = vbit(rd);
        return ins;
    }

    // 24. NEON `dup` (general register -> vector) & `umov` (vector lane -> general register)
    if (w & 0xBFE0_FC00) == 0x0E00_0C00 {
        let q = (w >> 30) & 1;
        let imm5 = (w >> 16) & 31;
        let rn = (w >> 5) & 31;
        let rd = (w & 31) as u8;
        let arr = match (imm5 & 0xF, q) {
            (1 | 3 | 5 | 7 | 9 | 11 | 13 | 15, 1) => "16b",
            (1 | 3 | 5 | 7 | 9 | 11 | 13 | 15, 0) => "8b",
            (2 | 6 | 10 | 14, 1) => "8h",
            (2 | 6 | 10 | 14, 0) => "4h",
            (4 | 12, 1) => "4s",
            (4 | 12, 0) => "2s",
            _ => "2d",
        };
        let rn_id = gpr_zr(rn);
        let wc = if arr == "2d" { 'x' } else { 'w' };
        let mut ins = DecodedInst::new("dup", vec![Tok::Vreg(rd, arr), Tok::Gpr(rn_id, wc)]);
        ins.reads_gpr = gbit(rn_id);
        ins.writes_vreg = vbit(rd);
        return ins;
    }
    if (w & 0xBFE0_FC00) == 0x0E00_3C00 {
        let q = (w >> 30) & 1;
        let rn = ((w >> 5) & 31) as u8;
        let rd = w & 31;
        let rd_id = gpr_zr(rd);
        let wc = if q != 0 { 'x' } else { 'w' };
        let mut ins = DecodedInst::new("umov", vec![Tok::Gpr(rd_id, wc), Tok::Vreg(rn, "lane")]);
        ins.reads_vreg = vbit(rn);
        ins.writes_gpr = gbit(rd_id);
        return ins;
    }

    // 25. Fallback
    let mut ins = DecodedInst::new(format!("raw_{:03x}", w >> 21), vec![Tok::Lit(format!("{w:#010x}"))]);
    ins.decoded = false;
    ins
}

fn parse_tail(tail_str: &str) -> Option<DecodedInst> {
    if matches!(tail_str, "-" | "ret" | "call" | "") {
        return None;
    }
    if tail_str.starts_with("b.") {
        let mut ins = DecodedInst::new(tail_str, vec![Tok::Lit("L".to_string())]);
        ins.reads_flags = true;
        return Some(ins);
    }
    let mut parts = tail_str.split(':');
    let op = parts.next()?;
    match op {
        "cbz" | "cbnz" => {
            let wc = parts.next()?.chars().next()?;
            let r: u8 = parts.next()?.parse().ok()?;
            let mut ins = DecodedInst::new(op, vec![Tok::Gpr(r, wc), Tok::Lit("L".to_string())]);
            ins.reads_gpr = gbit(r);
            Some(ins)
        }
        "tbz" | "tbnz" => {
            let bit: i64 = parts.next()?.parse().ok()?;
            let r: u8 = parts.next()?.parse().ok()?;
            let wc = if bit >= 32 { 'x' } else { 'w' };
            let mut ins = DecodedInst::new(
                op,
                vec![Tok::Gpr(r, wc), Tok::Imm(bit, true), Tok::Lit("L".to_string())],
            );
            ins.reads_gpr = gbit(r);
            Some(ins)
        }
        _ => None,
    }
}

fn is_connected(insts: &[DecodedInst]) -> bool {
    let n = insts.len();
    if n < 2 || insts.iter().any(|ins| !ins.decoded) {
        return false;
    }
    let mut adj = [0u32; 8];
    for i in 0..n {
        let a = &insts[i];
        for (j, b) in insts.iter().enumerate().skip(i + 1) {
            let linked = (a.writes_gpr & (b.reads_gpr | b.writes_gpr)) != 0
                || (a.writes_vreg & (b.reads_vreg | b.writes_vreg)) != 0
                || (a.writes_flags && (b.reads_flags || b.writes_flags))
                || (a.is_mem && b.is_mem && a.mem_base.is_some() && a.mem_base == b.mem_base);
            if linked {
                adj[i] |= 1u32 << j;
                adj[j] |= 1u32 << i;
            }
        }
    }
    let mut seen = 1u32;
    let mut stack = 1u32;
    while stack != 0 {
        let cur = stack.trailing_zeros() as usize;
        stack &= !(1u32 << cur);
        let next = adj[cur] & !seen;
        seen |= next;
        stack |= next;
    }
    seen == ((1u32 << n) - 1)
}

fn compute_dead_after_window(
    run: &[DecodedInst],
    start: usize,
    end: usize,
    dead_gpr_out: u32,
    flags_dead_out: bool,
) -> (u32, bool) {
    let mut written_gprs = 0u32;
    let mut wrote_flags = false;
    for ins in &run[start..end] {
        written_gprs |= ins.writes_gpr;
        wrote_flags |= ins.writes_flags;
    }

    let mut dead_gprs = 0u32;
    let mut rem = written_gprs;
    while rem != 0 {
        let r = rem.trailing_zeros();
        let bit = 1u32 << r;
        rem &= !bit;
        let mut resolved = false;
        for nxt in &run[end..] {
            if (nxt.reads_gpr & bit) != 0 {
                resolved = true;
                break;
            }
            if (nxt.writes_gpr & bit) != 0 {
                dead_gprs |= bit;
                resolved = true;
                break;
            }
        }
        if !resolved && (dead_gpr_out & bit) != 0 {
            dead_gprs |= bit;
        }
    }

    let mut flags_dead = false;
    if wrote_flags {
        let mut resolved = false;
        for nxt in &run[end..] {
            if nxt.reads_flags {
                resolved = true;
                break;
            }
            if nxt.writes_flags {
                flags_dead = true;
                resolved = true;
                break;
            }
        }
        if !resolved && flags_dead_out {
            flags_dead = true;
        }
    }

    (dead_gprs, flags_dead)
}

#[inline]
fn is_semantic_imm(val: i64) -> bool {
    matches!(val, -1..=1)
}

fn fmt_imm(
    val: i64,
    exact: bool,
    map: &mut Vec<i64>,
    prefix: &str,
    out: &mut String,
) {
    if exact || is_semantic_imm(val) {
        if val < 0 {
            let abs = val.unsigned_abs();
            if abs >= 16 {
                let _ = write!(out, "#-{abs:#x}");
            } else {
                let _ = write!(out, "#{val}");
            }
        } else if val >= 16 {
            let _ = write!(out, "#{val:#x}");
        } else {
            let _ = write!(out, "#{val}");
        }
        return;
    }
    let idx = if let Some(pos) = map.iter().position(|&v| v == val) {
        pos
    } else {
        map.push(val);
        map.len() - 1
    };
    let _ = write!(out, "#{prefix}{idx}");
}

fn canonicalize_window(
    insts: &[DecodedInst],
    dead_gprs: u32,
    flags_dead: bool,
    exact_imms: bool,
) -> (String, bool, bool) {
    let mut gpr_map = [u8::MAX; 31];
    let mut gpr_next = 0u8;
    let mut vreg_map = [u8::MAX; 32];
    let mut vreg_next = 0u8;
    let mut imm_map: Vec<i64> = Vec::new();
    let mut off_map: Vec<i64> = Vec::new();

    let mut internal_defs = 0u32;
    let mut has_def_use = false;
    for i in 0..insts.len() {
        let a = &insts[i];
        for b in &insts[i + 1..] {
            let shared = a.writes_gpr & b.reads_gpr;
            if shared != 0 {
                internal_defs |= shared;
                has_def_use = true;
            }
            if (a.writes_vreg & b.reads_vreg) != 0 || (a.writes_flags && b.reads_flags) {
                has_def_use = true;
            }
        }
    }
    let dead_intermediates = internal_defs & dead_gprs;

    let mut out = String::with_capacity(96);
    for (i_idx, ins) in insts.iter().enumerate() {
        if i_idx > 0 {
            out.push_str(" ; ");
        }
        out.push_str(&ins.mnemonic);
        if !ins.tokens.is_empty() {
            out.push(' ');
        }
        let mut need_comma = false;
        let mut in_bracket = false;
        let mut brack_first = true;
        for tok in &ins.tokens {
            match tok {
                Tok::LBrack => {
                    if need_comma {
                        out.push_str(", ");
                    }
                    out.push('[');
                    in_bracket = true;
                    brack_first = true;
                    need_comma = false;
                    continue;
                }
                Tok::RBrack(wb) => {
                    out.push(']');
                    if *wb {
                        out.push('!');
                    }
                    in_bracket = false;
                    need_comma = true;
                    continue;
                }
                _ => {}
            }
            if in_bracket {
                if !brack_first {
                    out.push_str(", ");
                }
                brack_first = false;
            } else {
                if need_comma {
                    out.push_str(", ");
                }
                need_comma = true;
            }
            match tok {
                Tok::Gpr(r, wc) => match *r {
                    31 => out.push_str(if *wc == 'x' { "sp" } else { "wsp" }),
                    32 => out.push_str(if *wc == 'x' { "xzr" } else { "wzr" }),
                    n => {
                        let slot = &mut gpr_map[n as usize];
                        if *slot == u8::MAX {
                            *slot = gpr_next;
                            gpr_next += 1;
                        }
                        let _ = write!(out, "{wc}R{}", *slot);
                    }
                },
                Tok::Vreg(v, suf) => {
                    let slot = &mut vreg_map[*v as usize];
                    if *slot == u8::MAX {
                        *slot = vreg_next;
                        vreg_next += 1;
                    }
                    if matches!(*suf, "b" | "h" | "s" | "d" | "q") {
                        let _ = write!(out, "{suf}V{}", *slot);
                    } else {
                        let _ = write!(out, "V{}.{suf}", *slot);
                    }
                }
                Tok::Imm(v, sem) => fmt_imm(*v, exact_imms || *sem, &mut imm_map, "IMM", &mut out),
                Tok::Off(v) => fmt_imm(*v, exact_imms, &mut off_map, "OFF", &mut out),
                Tok::Lit(s) => out.push_str(s),
                Tok::LBrack | Tok::RBrack(_) => {}
            }
        }
    }

    let mut dead_tags: BTreeSet<String> = BTreeSet::new();
    let mut rem = dead_intermediates;
    while rem != 0 {
        let r = rem.trailing_zeros() as usize;
        rem &= !(1u32 << r);
        if gpr_map[r] != u8::MAX {
            dead_tags.insert(format!("R{}", gpr_map[r]));
        }
    }
    if flags_dead && insts.iter().any(|i| i.writes_flags) {
        dead_tags.insert("flags".to_string());
    }
    if !dead_tags.is_empty() {
        out.push_str("   [dead: ");
        for (idx, t) in dead_tags.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(t);
        }
        out.push(']');
    }
    (out, dead_intermediates != 0, has_def_use)
}

#[derive(Default, Debug)]
struct MineStats {
    files: usize,
    runs: usize,
    hot_runs: usize,
    loop_runs: usize,
    words: usize,
    decoded_words: usize,
    windows_total: usize,
}

#[derive(Default, Clone, Copy)]
struct Counts {
    total: u64,
    in_loop: u64,
}

struct Config {
    path: PathBuf,
    top: usize,
    min_len: usize,
    max_len: usize,
    include_cold: bool,
    exact_imms: bool,
    loop_sort: bool,
}

fn collect_input_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("path does not exist: {}", path.display()));
    }
    let mut files = Vec::new();
    let entries = fs::read_dir(path).map_err(|e| format!("read_dir {}: {e}", path.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.starts_with("arm64-mine-")
            && name.ends_with(".tsv")
        {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

type PatternBuckets = FxHashMap<String, FxHashMap<String, Counts>>;

fn mine_path(cfg: &Config) -> Result<(MineStats, PatternBuckets), String> {
    let files = collect_input_files(&cfg.path)?;
    let mut stats = MineStats {
        files: files.len(),
        ..MineStats::default()
    };
    let mut buckets: PatternBuckets = FxHashMap::default();
    let mut decode_cache: FxHashMap<u32, DecodedInst> = FxHashMap::default();

    let bump = |buckets: &mut PatternBuckets, cat: &str, pat: String, in_loop: bool| {
        let entry = buckets
            .entry(cat.to_string())
            .or_default()
            .entry(pat)
            .or_default();
        entry.total += 1;
        if in_loop {
            entry.in_loop += 1;
        }
    };

    let mut line = String::new();
    let mut decoded: Vec<DecodedInst> = Vec::new();

    for path in &files {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        loop {
            line.clear();
            let nread = reader
                .read_line(&mut line)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if nread == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(&['\n', '\r'][..]);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let (Some(_opt), Some(cold_s), Some(depth_s), Some(dead_hex), Some(fdead_s), Some(tail_s), Some(words_s)) = (
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
            ) else {
                continue;
            };
            let is_cold = cold_s == "1";
            let depth: u32 = depth_s.parse().unwrap_or(0);
            let dead_gpr_out = u32::from_str_radix(dead_hex, 16).unwrap_or(0);
            let flags_dead_out = fdead_s == "1";

            decoded.clear();
            for tok in words_s.split_whitespace() {
                if let Ok(w) = u32::from_str_radix(tok, 16) {
                    let ins = decode_cache.entry(w).or_insert_with(|| decode_word(w)).clone();
                    decoded.push(ins);
                }
            }
            if decoded.is_empty() {
                continue;
            }

            stats.runs += 1;
            stats.words += decoded.len();
            if !is_cold {
                stats.hot_runs += 1;
            }
            if depth > 0 && !is_cold {
                stats.loop_runs += 1;
            }
            if is_cold && !cfg.include_cold {
                continue;
            }
            stats.decoded_words += decoded.iter().filter(|d| d.decoded).count();
            let in_loop = depth > 0;
            let n = decoded.len();

            for k in cfg.min_len..=cfg.max_len {
                if n < k {
                    continue;
                }
                let cat = format!("len{k}");
                for i in 0..=(n - k) {
                    let win = &decoded[i..i + k];
                    if !is_connected(win) {
                        continue;
                    }
                    let (dead_g, f_dead) =
                        compute_dead_after_window(&decoded, i, i + k, dead_gpr_out, flags_dead_out);
                    let (pat, has_dead_temp, has_def_use) =
                        canonicalize_window(win, dead_g, f_dead, cfg.exact_imms);
                    stats.windows_total += 1;
                    if has_dead_temp && has_def_use {
                        bump(&mut buckets, "dead_temp", pat.clone(), in_loop);
                    }
                    bump(&mut buckets, &cat, pat, in_loop);
                }
            }

            if let Some(tail_inst) = parse_tail(tail_s) {
                for pre in [1usize, 2usize] {
                    if n < pre {
                        continue;
                    }
                    let mut win = Vec::with_capacity(pre + 1);
                    win.extend_from_slice(&decoded[n - pre..]);
                    win.push(tail_inst.clone());
                    if !is_connected(&win) {
                        continue;
                    }
                    let (pat, _has_dead_temp, has_def_use) =
                        canonicalize_window(&win, dead_gpr_out, flags_dead_out, cfg.exact_imms);
                    if !has_def_use {
                        continue;
                    }
                    stats.windows_total += 1;
                    bump(&mut buckets, "branch_tail", pat, in_loop);
                }
            }
        }
    }
    Ok((stats, buckets))
}

fn print_report(
    cfg: &Config,
    stats: &MineStats,
    buckets: &FxHashMap<String, FxHashMap<String, Counts>>,
) {
    let dec_pct = if stats.words > 0 {
        100.0 * (stats.decoded_words as f64) / (stats.words as f64)
    } else {
        0.0
    };
    println!("Harvested files:       {}", stats.files);
    println!(
        "Straight-line runs:    {} (non-cold: {}, loop: {})",
        stats.runs, stats.hot_runs, stats.loop_runs
    );
    println!(
        "Instruction words:     {} (decoded: {} / {:.1}%)",
        stats.words, stats.decoded_words, dec_pct
    );
    println!("Connected windows:     {}\n", stats.windows_total);

    let mut sections: Vec<(String, String)> = vec![
        (
            "dead_temp".to_string(),
            "Top Fusible Candidates (Provably Dead Intermediate Temp)".to_string(),
        ),
        (
            "branch_tail".to_string(),
            "Top Branch-Tail Patterns (Producer -> Conditional Branch)".to_string(),
        ),
    ];
    for k in cfg.min_len..=cfg.max_len {
        sections.push((
            format!("len{k}"),
            format!("Top {k}-Instruction Dataflow-Connected Patterns"),
        ));
    }

    for (cat, title) in sections {
        let Some(map) = buckets.get(&cat) else {
            continue;
        };
        if map.is_empty() {
            continue;
        }
        let mut rows: Vec<(&String, Counts)> = map.iter().map(|(k, &v)| (k, v)).collect();
        rows.sort_by(|a, b| {
            let ka = if cfg.loop_sort { (a.1.in_loop, a.1.total) } else { (a.1.total, a.1.in_loop) };
            let kb = if cfg.loop_sort { (b.1.in_loop, b.1.total) } else { (b.1.total, b.1.in_loop) };
            kb.cmp(&ka).then_with(|| a.0.cmp(b.0))
        });
        println!("=== {title} ===");
        println!("{:>8}  {:>8}  Pattern", "Total", "InLoop");
        for (pat, c) in rows.into_iter().take(cfg.top) {
            println!("{:8}  {:8}  {pat}", c.total, c.in_loop);
        }
        println!();
    }
}

fn parse_args() -> Result<Config, String> {
    let mut args = env::args().skip(1);
    let mut path: Option<PathBuf> = None;
    let mut top = 20usize;
    let mut min_len = 2usize;
    let mut max_len = 3usize;
    let mut include_cold = false;
    let mut exact_imms = false;
    let mut loop_sort = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--top" => {
                top = args
                    .next()
                    .ok_or("--top requires a number")?
                    .parse()
                    .map_err(|_| "invalid --top")?;
            }
            "--min-len" => {
                min_len = args
                    .next()
                    .ok_or("--min-len requires a number")?
                    .parse()
                    .map_err(|_| "invalid --min-len")?;
            }
            "--max-len" => {
                max_len = args
                    .next()
                    .ok_or("--max-len requires a number")?
                    .parse()
                    .map_err(|_| "invalid --max-len")?;
            }
            "--include-cold" => include_cold = true,
            "--exact-imms" => exact_imms = true,
            "--sort-loop" => loop_sort = true,
            "-h" | "--help" => {
                return Err(
                    "usage: mine_arm64_peepholes <dir_or_tsv> [--top N] [--min-len 2] [--max-len 3] [--include-cold] [--exact-imms] [--sort-loop]"
                        .to_string(),
                );
            }
            other if !other.starts_with('-') && path.is_none() => {
                path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument: {other}")),
        }
    }
    let path = path.ok_or("missing input directory or TSV path")?;
    if min_len < 2 || max_len < min_len || max_len > 6 {
        return Err("window length must satisfy 2 <= min-len <= max-len <= 6".to_string());
    }
    Ok(Config {
        path,
        top,
        min_len,
        max_len,
        include_cold,
        exact_imms,
        loop_sort,
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    match mine_path(&cfg) {
        Ok((stats, buckets)) => print_report(&cfg, &stats, &buckets),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn merges_add_ldr_with_dead_temp_across_registers_and_offsets() {
        let dir = env::temp_dir().join(format!("wz-mine-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("arm64-mine-1.tsv");
        let mut f = File::create(&file_path).unwrap();
        // add x8, x19, #0x18 (0x91006268); ldr x0, [x8] (0xf9400100), x8 dead
        writeln!(f, "3\t0\t1\t{:08x}\t1\t-\t91006268 f9400100", 1u32 << 8).unwrap();
        // add x9, x20, #0x28 (0x9100a289); ldr x1, [x9] (0xf9400121), x9 dead
        writeln!(f, "3\t0\t0\t{:08x}\t1\t-\t9100a289 f9400121", 1u32 << 9).unwrap();
        drop(f);

        let cfg = Config {
            path: dir.clone(),
            top: 10,
            min_len: 2,
            max_len: 2,
            include_cold: false,
            exact_imms: false,
            loop_sort: false,
        };
        let (stats, buckets) = mine_path(&cfg).unwrap();
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(stats.runs, 2);
        assert_eq!(stats.loop_runs, 1);
        let dead = buckets.get("dead_temp").expect("dead_temp bucket");
        let (pat, c) = dead.iter().next().unwrap();
        assert_eq!(c.total, 2);
        assert_eq!(c.in_loop, 1);
        assert!(pat.contains("add xR0, xR1, #IMM0 ; ldr xR2, [xR0]"), "got: {pat}");
        assert!(pat.contains("[dead: R0]"), "got: {pat}");
    }

    #[test]
    fn decodes_bitmask_and_tracks_branch_tail() {
        // and w8, w1, #1 -> 0x12000028
        let d = decode_word(0x1200_0028);
        assert_eq!(d.mnemonic, "and");
        assert_eq!(d.reads_gpr, 1 << 1);
        assert_eq!(d.writes_gpr, 1 << 8);

        let tail = parse_tail("cbz:w:8").unwrap();
        let win = [d, tail];
        assert!(is_connected(&win));
        let (pat, _, has_def_use) = canonicalize_window(&win, 0, true, false);
        assert!(has_def_use);
        assert_eq!(pat, "and wR0, wR1, #0x1 ; cbz wR0, L");
    }

    #[test]
    fn filters_disconnected_instructions() {
        // add x0, x1, #1 (0x91000420) followed by unrelated add x2, x3, #1 (0x91000462)
        let d0 = decode_word(0x9100_0420);
        let d1 = decode_word(0x9100_0462);
        assert!(!is_connected(&[d0, d1]));
    }
}
