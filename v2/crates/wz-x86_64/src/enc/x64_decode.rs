//! Pure-Rust x86-64 instruction length, mnemonic, and dataflow decoder for
//! offline peephole-window mining (`WHIZZLER_MINE_PEEPHOLES`).
//!
//! Covers the complete canonical x86-64 subset emitted by `wz-x86_64` (legacy
//! prefixes, `REX`, `VEX2`/`VEX3`, `EVEX`, 1/2/3-byte opcodes, `ModRM`/`SIB`,
//! displacements, and immediates) without external dependencies.

use std::fmt::Write as _;

#[path = "x64_decode_simd.rs"]
mod simd;
use simd::{decode_0f38_3a, decode_evex, decode_sse_0f, decode_vex};

/// Trailing control-flow terminator immediately following a straight-line run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailKind {
    None,
    Jcc(u8),
    Ret,
    Call,
}

impl TailKind {
    #[inline]
    pub const fn is_cond_branch(self) -> bool {
        matches!(self, Self::Jcc(_))
    }

    pub fn write_to(self, out: &mut String) {
        match self {
            Self::None => out.push('-'),
            Self::Jcc(cc) => {
                out.push('j');
                out.push_str(cc_name(cc));
            }
            Self::Ret => out.push_str("ret"),
            Self::Call => out.push_str("call"),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        if s == "-" || s.is_empty() {
            return Some(Self::None);
        }
        if s == "ret" {
            return Some(Self::Ret);
        }
        if s == "call" {
            return Some(Self::Call);
        }
        let cc_str = s.strip_prefix('j')?;
        CC_NAMES
            .iter()
            .position(|&name| name == cc_str)
            .map(|i| Self::Jcc(i as u8))
    }
}

pub const CC_NAMES: [&str; 16] = [
    "o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g",
];

#[inline]
pub const fn cc_name(cc: u8) -> &'static str {
    CC_NAMES[(cc & 0x0F) as usize]
}

const GPR64_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
    "r13", "r14", "r15",
];
const GPR32_NAMES: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
    "r13d", "r14d", "r15d",
];
const GPR16_NAMES: [&str; 16] = [
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w",
    "r14w", "r15w",
];
const GPR8_NAMES: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
    "r13b", "r14b", "r15b",
];

pub fn gpr_name(reg: u8, width_bits: u8) -> &'static str {
    let idx = (reg & 15) as usize;
    match width_bits {
        8 => GPR8_NAMES[idx],
        16 => GPR16_NAMES[idx],
        32 => GPR32_NAMES[idx],
        _ => GPR64_NAMES[idx],
    }
}

#[inline]
pub const fn gpr_bit(r: u8) -> u16 {
    if r < 16 { 1u16 << r } else { 0 }
}

#[inline]
pub const fn xmm_bit(r: u8) -> u16 {
    if r < 16 { 1u16 << r } else { 0 }
}

/// Structured operand token for formatting and canonicalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tok {
    /// Physical GPR (`reg: 0..16`, `width_bits: 8|16|32|64`).
    Gpr(u8, u8),
    /// Physical XMM/YMM/ZMM register (`reg: 0..32`, `width_bits: 128|256|512` or `32`/`64` scalar).
    Xmm(u8, u16),
    /// Signed/unsigned immediate value.
    Imm(i64),
    /// Memory operand `[base + index*scale + disp]` or `[rip + disp]`.
    Mem {
        base: Option<u8>,
        index: Option<u8>,
        scale: u8,
        disp: i32,
        rip: bool,
        seg: Option<&'static str>,
    },
    /// Literal token (e.g., `"L"` for branch target).
    Lit(&'static str),
}

/// Decoded x86-64 instruction with exact byte length and dataflow summary.
#[derive(Clone, Debug)]
pub struct DecodedX64 {
    pub len: usize,
    pub mnemonic: String,
    pub tokens: Vec<Tok>,
    pub reads_gpr: u16,
    pub writes_gpr: u16,
    pub reads_xmm: u16,
    pub writes_xmm: u16,
    pub reads_flags: bool,
    pub writes_flags: bool,
    pub is_mem: bool,
    pub is_breaker: bool,
    pub tail: Option<TailKind>,
    pub decoded: bool,
}

impl DecodedX64 {
    fn unknown(len: usize) -> Self {
        Self {
            len: len.max(1),
            mnemonic: "unk".to_string(),
            tokens: Vec::new(),
            reads_gpr: 0,
            writes_gpr: 0,
            reads_xmm: 0,
            writes_xmm: 0,
            reads_flags: false,
            writes_flags: false,
            is_mem: false,
            is_breaker: true,
            tail: None,
            decoded: false,
        }
    }

    fn breaker(len: usize, mnemonic: &str, tail: Option<TailKind>) -> Self {
        let mut d = Self::new(len, mnemonic, Vec::new());
        d.is_breaker = true;
        d.tail = tail;
        d
    }

    fn new(len: usize, mnemonic: impl Into<String>, tokens: Vec<Tok>) -> Self {
        Self {
            len,
            mnemonic: mnemonic.into(),
            tokens,
            reads_gpr: 0,
            writes_gpr: 0,
            reads_xmm: 0,
            writes_xmm: 0,
            reads_flags: false,
            writes_flags: false,
            is_mem: false,
            is_breaker: false,
            tail: None,
            decoded: true,
        }
    }

    /// Formats a concrete Intel-syntax representation (e.g., `add rax, 0x8`).
    pub fn format_intel(&self) -> String {
        let mut out = self.mnemonic.clone();
        for (i, tok) in self.tokens.iter().enumerate() {
            out.push_str(if i == 0 { " " } else { ", " });
            match tok {
                Tok::Gpr(r, w) => out.push_str(gpr_name(*r, *w)),
                Tok::Xmm(r, w) => {
                    let pfx = match w {
                        512 => "zmm",
                        256 => "ymm",
                        _ => "xmm",
                    };
                    let _ = write!(out, "{pfx}{r}");
                }
                Tok::Imm(v) => {
                    if (-15..16).contains(v) {
                        let _ = write!(out, "{v}");
                    } else {
                        let _ = write!(out, "0x{:x}", *v as u64);
                    }
                }
                Tok::Mem {
                    base,
                    index,
                    scale,
                    disp,
                    rip,
                    seg,
                } => {
                    if let Some(s) = seg {
                        out.push_str(s);
                        out.push(':');
                    }
                    out.push('[');
                    let mut first = true;
                    if *rip {
                        out.push_str("rip");
                        first = false;
                    } else if let Some(b) = base {
                        out.push_str(gpr_name(*b, 64));
                        first = false;
                    }
                    if let Some(ix) = index {
                        if !first {
                            out.push('+');
                        }
                        out.push_str(gpr_name(*ix, 64));
                        if *scale > 1 {
                            let _ = write!(out, "*{scale}");
                        }
                        first = false;
                    }
                    if *disp != 0 || first {
                        if !first {
                            if *disp > 0 {
                                let _ = write!(out, "+0x{:x}", *disp as u32);
                            } else {
                                let _ = write!(out, "-0x{:x}", disp.unsigned_abs());
                            }
                        } else if *disp >= 0 {
                            let _ = write!(out, "0x{:x}", *disp as u32);
                        } else {
                            let _ = write!(out, "-0x{:x}", disp.unsigned_abs());
                        }
                    }
                    out.push(']');
                }
                Tok::Lit(s) => out.push_str(s),
            }
        }
        out
    }

    /// Creates a synthetic instruction representing a trailing conditional branch.
    pub fn from_tail(tail: TailKind) -> Option<Self> {
        let TailKind::Jcc(cc) = tail else {
            return None;
        };
        let mut d = Self::new(2, format!("j{}", cc_name(cc)), vec![Tok::Lit("L")]);
        d.reads_flags = true;
        d.tail = Some(tail);
        Some(d)
    }
}

#[derive(Clone, Copy)]
struct ModRm {
    reg: u8,
    rm: u8,
    mem: Option<MemInfo>,
    extra_bytes: usize,
}

#[derive(Clone, Copy)]
struct MemInfo {
    base: Option<u8>,
    index: Option<u8>,
    scale: u8,
    disp: i32,
    rip: bool,
}

impl MemInfo {
    fn to_tok(self, seg: Option<&'static str>) -> Tok {
        Tok::Mem {
            base: self.base,
            index: self.index,
            scale: self.scale,
            disp: self.disp,
            rip: self.rip,
            seg,
        }
    }

    fn reads_gpr(self) -> u16 {
        let mut m = 0u16;
        if let Some(b) = self.base {
            m |= gpr_bit(b);
        }
        if let Some(i) = self.index {
            m |= gpr_bit(i);
        }
        m
    }
}

fn read_i8(bytes: &[u8], pos: usize) -> Option<i8> {
    bytes.get(pos).map(|&b| b as i8)
}

fn read_i16(bytes: &[u8], pos: usize) -> Option<i16> {
    let s: [u8; 2] = bytes.get(pos..pos + 2)?.try_into().ok()?;
    Some(i16::from_le_bytes(s))
}

fn read_i32(bytes: &[u8], pos: usize) -> Option<i32> {
    let s: [u8; 4] = bytes.get(pos..pos + 4)?.try_into().ok()?;
    Some(i32::from_le_bytes(s))
}

fn read_i64(bytes: &[u8], pos: usize) -> Option<i64> {
    let s: [u8; 8] = bytes.get(pos..pos + 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(s))
}

fn decode_modrm(
    bytes: &[u8],
    pos: usize,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
    evex_r2: u8,
    evex_x2: u8,
) -> Option<ModRm> {
    let m = *bytes.get(pos)?;
    let mod_bits = m >> 6;
    let reg = ((m >> 3) & 7) | (rex_r << 3) | (evex_r2 << 4);
    let rm_low = m & 7;
    if mod_bits == 3 {
        let rm = rm_low | (rex_b << 3) | (evex_x2 << 4);
        return Some(ModRm {
            reg,
            rm,
            mem: None,
            extra_bytes: 1,
        });
    }
    let mut cur = pos + 1;
    let (base, index, scale, rip, disp) = if rm_low == 4 {
        let sib = *bytes.get(cur)?;
        cur += 1;
        let sc = 1u8 << (sib >> 6);
        let idx_low = (sib >> 3) & 7;
        let base_low = sib & 7;
        let idx_full = idx_low | (rex_x << 3);
        let index = if idx_full == 4 { None } else { Some(idx_full) };
        if mod_bits == 0 && base_low == 5 {
            let disp = read_i32(bytes, cur)?;
            cur += 4;
            (None, index, sc, false, disp)
        } else {
            let base = Some(base_low | (rex_b << 3));
            let disp = match mod_bits {
                1 => {
                    let d = i32::from(read_i8(bytes, cur)?);
                    cur += 1;
                    d
                }
                2 => {
                    let d = read_i32(bytes, cur)?;
                    cur += 4;
                    d
                }
                _ => 0,
            };
            (base, index, sc, false, disp)
        }
    } else if mod_bits == 0 && rm_low == 5 {
        let disp = read_i32(bytes, cur)?;
        cur += 4;
        (None, None, 1, true, disp)
    } else {
        let base = Some(rm_low | (rex_b << 3));
        let disp = match mod_bits {
            1 => {
                let d = i32::from(read_i8(bytes, cur)?);
                cur += 1;
                d
            }
            2 => {
                let d = read_i32(bytes, cur)?;
                cur += 4;
                d
            }
            _ => 0,
        };
        (base, None, 1, false, disp)
    };

    Some(ModRm {
        reg,
        rm: rm_low | (rex_b << 3),
        mem: Some(MemInfo {
            base,
            index,
            scale,
            disp,
            rip,
        }),
        extra_bytes: cur - pos,
    })
}

const ALU_NAMES: [&str; 8] = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"];
const SHIFT_NAMES: [&str; 8] = ["rol", "ror", "rcl", "rcr", "shl", "shr", "shl", "sar"];

#[inline]
const fn gpr_op_size(rex_w: bool, p66: bool) -> u8 {
    if rex_w {
        64
    } else if p66 {
        16
    } else {
        32
    }
}

#[inline]
const fn full_write_reads_old(width_bits: u8) -> bool {
    width_bits < 32
}

fn finish_alu_rm_reg(
    len: usize,
    alu_idx: usize,
    width_bits: u8,
    mr: ModRm,
    reg_is_dst: bool,
    seg: Option<&'static str>,
) -> DecodedX64 {
    let name = ALU_NAMES[alu_idx];
    let is_cmp = alu_idx == 7;
    let is_adc_sbb = alu_idx == 2 || alu_idx == 3;
    let is_zero_idiom =
        !is_cmp && mr.mem.is_none() && mr.reg == mr.rm && (alu_idx == 5 || alu_idx == 6);
    let r_tok = Tok::Gpr(mr.reg, width_bits);
    let rm_tok = match mr.mem {
        Some(m) => m.to_tok(seg),
        None => Tok::Gpr(mr.rm, width_bits),
    };
    let tokens = if reg_is_dst {
        vec![r_tok, rm_tok]
    } else {
        vec![rm_tok, r_tok]
    };
    let mut d = DecodedX64::new(len, name, tokens);
    d.writes_flags = true;
    d.reads_flags = is_adc_sbb;
    if let Some(m) = mr.mem {
        d.is_mem = true;
        d.reads_gpr |= m.reads_gpr();
        if reg_is_dst {
            d.reads_gpr |= gpr_bit(mr.reg);
            if !is_cmp {
                d.writes_gpr |= gpr_bit(mr.reg);
            }
        } else {
            d.reads_gpr |= gpr_bit(mr.reg);
        }
    } else if is_zero_idiom {
        if full_write_reads_old(width_bits) {
            d.reads_gpr |= gpr_bit(mr.reg);
        }
        d.writes_gpr |= gpr_bit(mr.reg);
    } else {
        let (dst, src) = if reg_is_dst {
            (mr.reg, mr.rm)
        } else {
            (mr.rm, mr.reg)
        };
        d.reads_gpr |= gpr_bit(dst) | gpr_bit(src);
        if !is_cmp {
            d.writes_gpr |= gpr_bit(dst);
        }
    }
    d
}

fn finish_alu_rm_imm(
    len: usize,
    alu_idx: usize,
    width_bits: u8,
    mr: ModRm,
    imm: i64,
    seg: Option<&'static str>,
) -> DecodedX64 {
    let name = ALU_NAMES[alu_idx];
    let is_cmp = alu_idx == 7;
    let is_adc_sbb = alu_idx == 2 || alu_idx == 3;
    let rm_tok = match mr.mem {
        Some(m) => m.to_tok(seg),
        None => Tok::Gpr(mr.rm, width_bits),
    };
    let mut d = DecodedX64::new(len, name, vec![rm_tok, Tok::Imm(imm)]);
    d.writes_flags = true;
    d.reads_flags = is_adc_sbb;
    if let Some(m) = mr.mem {
        d.is_mem = true;
        d.reads_gpr |= m.reads_gpr();
    } else {
        d.reads_gpr |= gpr_bit(mr.rm);
        if !is_cmp {
            d.writes_gpr |= gpr_bit(mr.rm);
        }
    }
    d
}

/// Decodes one x86-64 instruction starting at `bytes[0]`. Always advances by at
/// least 1 byte (`decoded == false` and `is_breaker == true` on unrecognized bytes).
pub fn decode_one(bytes: &[u8]) -> DecodedX64 {
    if bytes.is_empty() {
        return DecodedX64::unknown(0);
    }
    let mut pos = 0usize;
    let mut p66 = false;
    let mut pf2 = false;
    let mut pf3 = false;
    let mut lock = false;
    let mut seg: Option<&'static str> = None;

    while pos < bytes.len() && pos < 8 {
        match bytes[pos] {
            0x66 => p66 = true,
            0xF2 => pf2 = true,
            0xF3 => pf3 = true,
            0xF0 => lock = true,
            0x64 => seg = Some("fs"),
            0x65 => seg = Some("gs"),
            0x2E | 0x3E | 0x67 => {}
            _ => break,
        }
        pos += 1;
    }
    if pos >= bytes.len() {
        return DecodedX64::unknown(pos);
    }

    // VEX2 (0xC5), VEX3 (0xC4), EVEX (0x62)
    if bytes[pos] == 0xC5 || bytes[pos] == 0xC4 {
        return decode_vex(bytes, pos, seg);
    }
    if bytes[pos] == 0x62 {
        return decode_evex(bytes, pos, seg);
    }

    // Optional REX prefix (0x40..=0x4F)
    let mut rex_w = false;
    let mut rex_r = 0u8;
    let mut rex_x = 0u8;
    let mut rex_b = 0u8;
    let mut has_rex = false;
    if (bytes[pos] & 0xF0) == 0x40 {
        let rex = bytes[pos];
        has_rex = true;
        rex_w = (rex & 0x08) != 0;
        rex_r = (rex >> 2) & 1;
        rex_x = (rex >> 1) & 1;
        rex_b = rex & 1;
        pos += 1;
        if pos >= bytes.len() {
            return DecodedX64::unknown(pos);
        }
    }

    let op = bytes[pos];
    pos += 1;

    if op == 0x0F {
        return decode_0f(bytes, pos, p66, pf2, pf3, lock, seg, rex_w, rex_r, rex_x, rex_b);
    }

    let sz = gpr_op_size(rex_w, p66);
    let _ = (has_rex, lock);

    match op {
        // Legacy ALU r/m, r and r, r/m
        0x00..=0x3D if (op & 7) <= 5 => {
            let alu_idx = (op >> 3) as usize;
            let low = op & 7;
            match low {
                0..=3 => {
                    let w = if (low & 1) == 0 { 8 } else { sz };
                    let reg_dst = (low & 2) != 0;
                    let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                        return DecodedX64::unknown(1);
                    };
                    let mut d = finish_alu_rm_reg(pos + mr.extra_bytes, alu_idx, w, mr, reg_dst, seg);
                    if lock {
                        d.is_breaker = true;
                    }
                    d
                }
                4 => {
                    let Some(imm) = read_i8(bytes, pos) else {
                        return DecodedX64::unknown(1);
                    };
                    let mr = ModRm { reg: 0, rm: 0, mem: None, extra_bytes: 0 };
                    finish_alu_rm_imm(pos + 1, alu_idx, 8, mr, i64::from(imm), seg)
                }
                5 => {
                    let (imm, ilen) = if p66 && !rex_w {
                        let Some(v) = read_i16(bytes, pos) else {
                            return DecodedX64::unknown(1);
                        };
                        (i64::from(v), 2)
                    } else {
                        let Some(v) = read_i32(bytes, pos) else {
                            return DecodedX64::unknown(1);
                        };
                        (i64::from(v), 4)
                    };
                    let mr = ModRm { reg: 0, rm: 0, mem: None, extra_bytes: 0 };
                    finish_alu_rm_imm(pos + ilen, alu_idx, sz, mr, imm, seg)
                }
                _ => DecodedX64::unknown(1),
            }
        }
        // push r64 / pop r64
        0x50..=0x57 => {
            let r = (op - 0x50) | (rex_b << 3);
            let mut d = DecodedX64::new(pos, "push", vec![Tok::Gpr(r, 64)]);
            d.reads_gpr = gpr_bit(r) | gpr_bit(4);
            d.writes_gpr = gpr_bit(4);
            d.is_mem = true;
            d
        }
        0x58..=0x5F => {
            let r = (op - 0x58) | (rex_b << 3);
            let mut d = DecodedX64::new(pos, "pop", vec![Tok::Gpr(r, 64)]);
            d.reads_gpr = gpr_bit(4);
            d.writes_gpr = gpr_bit(r) | gpr_bit(4);
            d.is_mem = true;
            d
        }
        // movsxd r64, r/m32
        0x63 => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let src_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, 32),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "movsxd", vec![Tok::Gpr(mr.reg, sz), src_tok]);
            d.writes_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // push imm32 / push imm8
        0x68 => {
            let Some(v) = read_i32(bytes, pos) else {
                return DecodedX64::unknown(1);
            };
            let mut d = DecodedX64::new(pos + 4, "push", vec![Tok::Imm(i64::from(v))]);
            d.reads_gpr = gpr_bit(4);
            d.writes_gpr = gpr_bit(4);
            d.is_mem = true;
            d
        }
        0x6A => {
            let Some(v) = read_i8(bytes, pos) else {
                return DecodedX64::unknown(1);
            };
            let mut d = DecodedX64::new(pos + 1, "push", vec![Tok::Imm(i64::from(v))]);
            d.reads_gpr = gpr_bit(4);
            d.writes_gpr = gpr_bit(4);
            d.is_mem = true;
            d
        }
        // imul r, r/m, imm32 / imm8
        0x69 | 0x6B => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let ipos = pos + mr.extra_bytes;
            let (imm, ilen) = if op == 0x6B {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (i64::from(v), 1)
            } else if p66 && !rex_w {
                let Some(v) = read_i16(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (i64::from(v), 2)
            } else {
                let Some(v) = read_i32(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (i64::from(v), 4)
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(ipos + ilen, "imul", vec![Tok::Gpr(mr.reg, sz), rm_tok, Tok::Imm(imm)]);
            d.writes_gpr = gpr_bit(mr.reg);
            d.writes_flags = true;
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // Short Jcc rel8
        0x70..=0x7F => {
            if pos >= bytes.len() {
                return DecodedX64::unknown(1);
            }
            let cc = op - 0x70;
            let mut d = DecodedX64::breaker(pos + 1, &format!("j{}", cc_name(cc)), Some(TailKind::Jcc(cc)));
            d.reads_flags = true;
            d
        }
        // Group 1 ALU r/m, imm
        0x80 | 0x81 | 0x83 => {
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let alu_idx = (mr.reg & 7) as usize;
            let ipos = pos + mr.extra_bytes;
            let (w, imm, ilen) = if op == 0x80 {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (8, i64::from(v), 1)
            } else if op == 0x83 {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (sz, i64::from(v), 1)
            } else if p66 && !rex_w {
                let Some(v) = read_i16(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (16, i64::from(v), 2)
            } else {
                let Some(v) = read_i32(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (sz, i64::from(v), 4)
            };
            let mut d = finish_alu_rm_imm(ipos + ilen, alu_idx, w, mr, imm, seg);
            if lock {
                d.is_breaker = true;
            }
            d
        }
        // test r/m, r
        0x84 | 0x85 => {
            let w = if op == 0x84 { 8 } else { sz };
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "test", vec![rm_tok, Tok::Gpr(mr.reg, w)]);
            d.writes_flags = true;
            d.reads_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr |= m.reads_gpr();
            } else {
                d.reads_gpr |= gpr_bit(mr.rm);
            }
            d
        }
        // xchg r/m, r
        0x86 | 0x87 => {
            let w = if op == 0x86 { 8 } else { sz };
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "xchg", vec![rm_tok, Tok::Gpr(mr.reg, w)]);
            d.reads_gpr = gpr_bit(mr.reg);
            d.writes_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.is_breaker = true;
                d.reads_gpr |= m.reads_gpr();
            } else {
                d.reads_gpr |= gpr_bit(mr.rm);
                d.writes_gpr |= gpr_bit(mr.rm);
            }
            d
        }
        // mov r/m, r and r, r/m
        0x88..=0x8B => {
            let w = if (op & 1) == 0 { 8 } else { sz };
            let reg_dst = (op & 2) != 0;
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let r_tok = Tok::Gpr(mr.reg, w);
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            let tokens = if reg_dst {
                vec![r_tok, rm_tok]
            } else {
                vec![rm_tok, r_tok]
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "mov", tokens);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr |= m.reads_gpr();
                if reg_dst {
                    d.writes_gpr |= gpr_bit(mr.reg);
                    if full_write_reads_old(w) {
                        d.reads_gpr |= gpr_bit(mr.reg);
                    }
                } else {
                    d.reads_gpr |= gpr_bit(mr.reg);
                }
            } else {
                let (dst, src) = if reg_dst { (mr.reg, mr.rm) } else { (mr.rm, mr.reg) };
                d.reads_gpr |= gpr_bit(src);
                if full_write_reads_old(w) {
                    d.reads_gpr |= gpr_bit(dst);
                }
                d.writes_gpr |= gpr_bit(dst);
            }
            d
        }
        // lea r, m
        0x8D => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let Some(m) = mr.mem else {
                return DecodedX64::unknown(pos + mr.extra_bytes);
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "lea", vec![Tok::Gpr(mr.reg, sz), m.to_tok(seg)]);
            d.reads_gpr = m.reads_gpr();
            d.writes_gpr = gpr_bit(mr.reg);
            d
        }
        // nop / pause
        0x90 => DecodedX64::breaker(pos, "nop", None),
        // cdqe / cwde
        0x98 => {
            let mut d = DecodedX64::new(pos, if rex_w { "cdqe" } else { "cwde" }, Vec::new());
            d.reads_gpr = gpr_bit(0);
            d.writes_gpr = gpr_bit(0);
            d
        }
        // cqo / cdq
        0x99 => {
            let mut d = DecodedX64::new(pos, if rex_w { "cqo" } else { "cdq" }, Vec::new());
            d.reads_gpr = gpr_bit(0);
            d.writes_gpr = gpr_bit(2);
            d
        }
        // test al/eax, imm
        0xA8 | 0xA9 => {
            let (w, imm, ilen) = if op == 0xA8 {
                let Some(v) = read_i8(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (8, i64::from(v), 1)
            } else if p66 && !rex_w {
                let Some(v) = read_i16(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (16, i64::from(v), 2)
            } else {
                let Some(v) = read_i32(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (sz, i64::from(v), 4)
            };
            let mut d = DecodedX64::new(pos + ilen, "test", vec![Tok::Gpr(0, w), Tok::Imm(imm)]);
            d.reads_gpr = gpr_bit(0);
            d.writes_flags = true;
            d
        }
        // mov r8, imm8
        0xB0..=0xB7 => {
            let Some(v) = read_i8(bytes, pos) else {
                return DecodedX64::unknown(1);
            };
            let r = (op - 0xB0) | (rex_b << 3);
            let mut d = DecodedX64::new(pos + 1, "mov", vec![Tok::Gpr(r, 8), Tok::Imm(i64::from(v))]);
            d.reads_gpr = gpr_bit(r);
            d.writes_gpr = gpr_bit(r);
            d
        }
        // mov r32/64, imm32/64
        0xB8..=0xBF => {
            let r = (op - 0xB8) | (rex_b << 3);
            let (imm, ilen) = if rex_w {
                let Some(v) = read_i64(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (v, 8)
            } else if p66 {
                let Some(v) = read_i16(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (i64::from(v), 2)
            } else {
                let Some(v) = read_i32(bytes, pos) else {
                    return DecodedX64::unknown(1);
                };
                (i64::from(v), 4)
            };
            let mut d = DecodedX64::new(pos + ilen, "mov", vec![Tok::Gpr(r, sz), Tok::Imm(imm)]);
            if full_write_reads_old(sz) {
                d.reads_gpr = gpr_bit(r);
            }
            d.writes_gpr = gpr_bit(r);
            d
        }
        // Shift/rotate by imm8 / 1 / cl
        0xC0 | 0xC1 | 0xD0 | 0xD1 | 0xD2 | 0xD3 => {
            let w = if (op & 1) == 0 { 8 } else { sz };
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let sname = SHIFT_NAMES[(mr.reg & 7) as usize];
            let ipos = pos + mr.extra_bytes;
            let (cnt_tok, ilen, reads_cl) = match op {
                0xC0 | 0xC1 => {
                    let Some(v) = read_i8(bytes, ipos) else {
                        return DecodedX64::unknown(1);
                    };
                    (Tok::Imm(i64::from(v as u8)), 1, false)
                }
                0xD0 | 0xD1 => (Tok::Imm(1), 0, false),
                _ => (Tok::Gpr(1, 8), 0, true),
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            let mut d = DecodedX64::new(ipos + ilen, sname, vec![rm_tok, cnt_tok]);
            d.writes_flags = true;
            if reads_cl {
                d.reads_gpr |= gpr_bit(1);
            }
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr |= m.reads_gpr();
            } else {
                d.reads_gpr |= gpr_bit(mr.rm);
                d.writes_gpr |= gpr_bit(mr.rm);
            }
            d
        }
        // ret
        0xC3 => DecodedX64::breaker(pos, "ret", Some(TailKind::Ret)),
        0xC2 => {
            if pos + 2 > bytes.len() {
                return DecodedX64::unknown(1);
            }
            DecodedX64::breaker(pos + 2, "ret", Some(TailKind::Ret))
        }
        // mov r/m, imm
        0xC6 | 0xC7 => {
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let ipos = pos + mr.extra_bytes;
            let (w, imm, ilen) = if op == 0xC6 {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (8, i64::from(v), 1)
            } else if p66 && !rex_w {
                let Some(v) = read_i16(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (16, i64::from(v), 2)
            } else {
                let Some(v) = read_i32(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (sz, i64::from(v), 4)
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            let mut d = DecodedX64::new(ipos + ilen, "mov", vec![rm_tok, Tok::Imm(imm)]);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                if full_write_reads_old(w) {
                    d.reads_gpr = gpr_bit(mr.rm);
                }
                d.writes_gpr = gpr_bit(mr.rm);
            }
            d
        }
        0xCC => DecodedX64::breaker(pos, "int3", None),
        // call rel32
        0xE8 => {
            if pos + 4 > bytes.len() {
                return DecodedX64::unknown(1);
            }
            DecodedX64::breaker(pos + 4, "call", Some(TailKind::Call))
        }
        // jmp rel32 / rel8
        0xE9 => {
            if pos + 4 > bytes.len() {
                return DecodedX64::unknown(1);
            }
            DecodedX64::breaker(pos + 4, "jmp", None)
        }
        0xEB => {
            if pos + 1 > bytes.len() {
                return DecodedX64::unknown(1);
            }
            DecodedX64::breaker(pos + 1, "jmp", None)
        }
        // Group 3 (test imm, not, neg, mul, imul, div, idiv)
        0xF6 | 0xF7 => {
            let w = if op == 0xF6 { 8 } else { sz };
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let ipos = pos + mr.extra_bytes;
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            match mr.reg & 7 {
                0 | 1 => {
                    let (imm, ilen) = if op == 0xF6 {
                        let Some(v) = read_i8(bytes, ipos) else {
                            return DecodedX64::unknown(1);
                        };
                        (i64::from(v), 1)
                    } else if p66 && !rex_w {
                        let Some(v) = read_i16(bytes, ipos) else {
                            return DecodedX64::unknown(1);
                        };
                        (i64::from(v), 2)
                    } else {
                        let Some(v) = read_i32(bytes, ipos) else {
                            return DecodedX64::unknown(1);
                        };
                        (i64::from(v), 4)
                    };
                    let mut d = DecodedX64::new(ipos + ilen, "test", vec![rm_tok, Tok::Imm(imm)]);
                    d.writes_flags = true;
                    if let Some(m) = mr.mem {
                        d.is_mem = true;
                        d.reads_gpr = m.reads_gpr();
                    } else {
                        d.reads_gpr = gpr_bit(mr.rm);
                    }
                    d
                }
                2 | 3 => {
                    let name = if (mr.reg & 7) == 2 { "not" } else { "neg" };
                    let mut d = DecodedX64::new(ipos, name, vec![rm_tok]);
                    d.writes_flags = (mr.reg & 7) == 3;
                    if let Some(m) = mr.mem {
                        d.is_mem = true;
                        d.reads_gpr = m.reads_gpr();
                    } else {
                        d.reads_gpr = gpr_bit(mr.rm);
                        d.writes_gpr = gpr_bit(mr.rm);
                    }
                    d
                }
                4..=7 => {
                    let name = match mr.reg & 7 {
                        4 => "mul",
                        5 => "imul",
                        6 => "div",
                        _ => "idiv",
                    };
                    let mut d = DecodedX64::new(ipos, name, vec![rm_tok]);
                    d.writes_flags = true;
                    d.reads_gpr = gpr_bit(0) | if (mr.reg & 7) >= 6 { gpr_bit(2) } else { 0 };
                    d.writes_gpr = gpr_bit(0) | gpr_bit(2);
                    if let Some(m) = mr.mem {
                        d.is_mem = true;
                        d.reads_gpr |= m.reads_gpr();
                    } else {
                        d.reads_gpr |= gpr_bit(mr.rm);
                    }
                    d
                }
                _ => DecodedX64::unknown(1),
            }
        }
        // Group 4/5 (inc, dec, call r/m, jmp r/m, push r/m)
        0xFE | 0xFF => {
            let w = if op == 0xFE { 8 } else { sz };
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let len = pos + mr.extra_bytes;
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, w),
            };
            match mr.reg & 7 {
                0 | 1 => {
                    let name = if (mr.reg & 7) == 0 { "inc" } else { "dec" };
                    let mut d = DecodedX64::new(len, name, vec![rm_tok]);
                    d.writes_flags = true;
                    if let Some(m) = mr.mem {
                        d.is_mem = true;
                        d.reads_gpr = m.reads_gpr();
                    } else {
                        d.reads_gpr = gpr_bit(mr.rm);
                        d.writes_gpr = gpr_bit(mr.rm);
                    }
                    if lock {
                        d.is_breaker = true;
                    }
                    d
                }
                2 => DecodedX64::breaker(len, "call", Some(TailKind::Call)),
                4 => DecodedX64::breaker(len, "jmp", None),
                6 => {
                    let mut d = DecodedX64::new(len, "push", vec![rm_tok]);
                    d.reads_gpr = gpr_bit(4) | mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
                    d.writes_gpr = gpr_bit(4);
                    d.is_mem = true;
                    d
                }
                _ => DecodedX64::unknown(len),
            }
        }
        _ => DecodedX64::unknown(1),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_0f(
    bytes: &[u8],
    mut pos: usize,
    p66: bool,
    pf2: bool,
    pf3: bool,
    lock: bool,
    seg: Option<&'static str>,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> DecodedX64 {
    let Some(&op2) = bytes.get(pos) else {
        return DecodedX64::unknown(1);
    };
    pos += 1;
    let sz = gpr_op_size(rex_w, p66);

    if op2 == 0x38 || op2 == 0x3A {
        return decode_0f38_3a(bytes, pos, op2 == 0x3A, p66, pf2, pf3, seg, rex_w, rex_r, rex_x, rex_b);
    }

    match op2 {
        0x0B => DecodedX64::breaker(pos, "ud2", None),
        0x1F => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            DecodedX64::breaker(pos + mr.extra_bytes, "nop", None)
        }
        // cmovcc r, r/m
        0x40..=0x4F => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(
                pos + mr.extra_bytes,
                format!("cmov{}", cc_name(op2 - 0x40)),
                vec![Tok::Gpr(mr.reg, sz), rm_tok],
            );
            d.reads_flags = true;
            d.reads_gpr = gpr_bit(mr.reg) | mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
            d.writes_gpr = gpr_bit(mr.reg);
            d.is_mem = mr.mem.is_some();
            d
        }
        // Near Jcc rel32
        0x80..=0x8F => {
            if pos + 4 > bytes.len() {
                return DecodedX64::unknown(1);
            }
            let cc = op2 - 0x80;
            let mut d = DecodedX64::breaker(pos + 4, &format!("j{}", cc_name(cc)), Some(TailKind::Jcc(cc)));
            d.reads_flags = true;
            d
        }
        // setcc r/m8
        0x90..=0x9F => {
            let Some(mr) = decode_modrm(bytes, pos, 0, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, 8),
            };
            let mut d = DecodedX64::new(
                pos + mr.extra_bytes,
                format!("set{}", cc_name(op2 - 0x90)),
                vec![rm_tok],
            );
            d.reads_flags = true;
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
                d.writes_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // shld/shrd
        0xA4 | 0xA5 | 0xAC | 0xAD => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let ipos = pos + mr.extra_bytes;
            let has_imm = op2 == 0xA4 || op2 == 0xAC;
            let (cnt_tok, ilen) = if has_imm {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                (Tok::Imm(i64::from(v as u8)), 1)
            } else {
                (Tok::Gpr(1, 8), 0)
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let name = if op2 <= 0xA5 { "shld" } else { "shrd" };
            let mut d = DecodedX64::new(ipos + ilen, name, vec![rm_tok, Tok::Gpr(mr.reg, sz), cnt_tok]);
            d.writes_flags = true;
            d.reads_gpr = gpr_bit(mr.reg) | if has_imm { 0 } else { gpr_bit(1) };
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr |= m.reads_gpr();
            } else {
                d.reads_gpr |= gpr_bit(mr.rm);
                d.writes_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // bt/bts/btr/btc
        0xA3 | 0xAB | 0xB3 | 0xBB | 0xBA => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let ipos = pos + mr.extra_bytes;
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let (name, is_write, bit_tok, ilen) = if op2 == 0xBA {
                let Some(v) = read_i8(bytes, ipos) else {
                    return DecodedX64::unknown(1);
                };
                let (n, w) = match mr.reg & 7 {
                    4 => ("bt", false),
                    5 => ("bts", true),
                    6 => ("btr", true),
                    7 => ("btc", true),
                    _ => return DecodedX64::unknown(ipos + 1),
                };
                (n, w, Tok::Imm(i64::from(v as u8)), 1)
            } else {
                let (n, w) = match op2 {
                    0xA3 => ("bt", false),
                    0xAB => ("bts", true),
                    0xB3 => ("btr", true),
                    _ => ("btc", true),
                };
                (n, w, Tok::Gpr(mr.reg, sz), 0)
            };
            let mut d = DecodedX64::new(ipos + ilen, name, vec![rm_tok, bit_tok]);
            d.writes_flags = true;
            if op2 != 0xBA {
                d.reads_gpr |= gpr_bit(mr.reg);
            }
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr |= m.reads_gpr();
            } else {
                d.reads_gpr |= gpr_bit(mr.rm);
                if is_write {
                    d.writes_gpr |= gpr_bit(mr.rm);
                }
            }
            d
        }
        // Fence / mxcsr / clflush
        0xAE => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            DecodedX64::breaker(pos + mr.extra_bytes, "fence", None)
        }
        // imul r, r/m
        0xAF => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, "imul", vec![Tok::Gpr(mr.reg, sz), rm_tok]);
            d.writes_flags = true;
            d.reads_gpr = gpr_bit(mr.reg) | mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
            d.writes_gpr = gpr_bit(mr.reg);
            d.is_mem = mr.mem.is_some();
            d
        }
        // movzx / movsx
        0xB6 | 0xB7 | 0xBE | 0xBF => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let src_w = if (op2 & 1) == 0 { 8 } else { 16 };
            let name = if op2 <= 0xB7 { "movzx" } else { "movsx" };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, src_w),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, name, vec![Tok::Gpr(mr.reg, sz), rm_tok]);
            d.writes_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // popcnt / tzcnt / lzcnt / bsf / bsr
        0xB8 | 0xBC | 0xBD => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let name = match (op2, pf3) {
                (0xB8, true) => "popcnt",
                (0xBC, true) => "tzcnt",
                (0xBD, true) => "lzcnt",
                (0xBC, false) => "bsf",
                (0xBD, false) => "bsr",
                _ => return DecodedX64::unknown(pos + mr.extra_bytes),
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(pos + mr.extra_bytes, name, vec![Tok::Gpr(mr.reg, sz), rm_tok]);
            d.writes_flags = true;
            d.writes_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // cmpxchg / xadd / cmpxchg16b (atomic breakers)
        0xB0 | 0xB1 | 0xC0 | 0xC1 | 0xC7 => {
            let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
                return DecodedX64::unknown(1);
            };
            let mut d = DecodedX64::breaker(pos + mr.extra_bytes, if lock { "lock_rmw" } else { "rmw" }, None);
            d.is_mem = mr.mem.is_some();
            d
        }
        // bswap r32/64
        0xC8..=0xCF => {
            let r = (op2 - 0xC8) | (rex_b << 3);
            let mut d = DecodedX64::new(pos, "bswap", vec![Tok::Gpr(r, sz)]);
            d.reads_gpr = gpr_bit(r);
            d.writes_gpr = gpr_bit(r);
            d
        }
        // Legacy SSE/SSE2 vector & scalar FP instructions
        _ => decode_sse_0f(bytes, pos, op2, p66, pf2, pf3, seg, rex_w, rex_r, rex_x, rex_b),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::encode::{AluOp, Encoder};
    use crate::enc::regs::{Cc, Gpr, GprRm, GprSize, Mem, Scale, VecReg, VecRm, VecWidth};

    #[test]
    fn decodes_scalar_alu_lea_xor_zero_and_jcc() {
        let mut enc = Encoder::new();
        enc.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax).unwrap();
        enc.lea(GprSize::B64, Gpr::Rcx, Mem::base_index(Gpr::Rdx, Gpr::Rsi, Scale::S4, 16)).unwrap();
        enc.mov_rm(GprSize::B64, Gpr::R8, Mem::base(Gpr::Rcx, 0)).unwrap();
        enc.alu_ri(AluOp::Cmp, GprSize::B64, GprRm::Reg(Gpr::R8), 0).unwrap();
        let buf = enc.bytes();

        let mut off = 0usize;
        let mut out = Vec::new();
        while off < buf.len() {
            let d = decode_one(&buf[off..]);
            assert!(d.decoded, "failed at off={off}: {:02x?}", &buf[off..]);
            off += d.len;
            out.push(d);
        }
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].mnemonic, "xor");
        assert_eq!(out[0].reads_gpr, 0, "xor eax, eax must be a zero-idiom with no reads");
        assert_eq!(out[0].writes_gpr, gpr_bit(0));
        assert_eq!(out[1].mnemonic, "lea");
        assert_eq!(out[1].reads_gpr, gpr_bit(2) | gpr_bit(6));
        assert_eq!(out[1].writes_gpr, gpr_bit(1));
        assert_eq!(out[2].mnemonic, "mov");
        assert!(out[2].is_mem);
        assert_eq!(out[3].mnemonic, "cmp");
        assert!(out[3].writes_flags);
        assert_eq!(out[3].writes_gpr, 0);

        let j = decode_one(&[0x74, 0x10]);
        assert_eq!(j.tail, Some(TailKind::Jcc(Cc::E as u8)));
        assert!(j.is_breaker);
    }

    #[test]
    fn decodes_avx2_vptest_vpshufb_and_vpmovmskb() {
        let mut enc = Encoder::new();
        enc.vpshufb(VecWidth::V256, VecReg::XMM4, VecReg::XMM2, VecRm::Reg(VecReg::XMM5)).unwrap();
        let mut buf = enc.bytes().to_vec();
        // VEX.256.66.0F38.WIG 17 /r: `vptest ymm4, ymm4`
        buf.extend_from_slice(&[0xC4, 0xE2, 0x7D, 0x17, 0xE4]);
        let mut enc2 = Encoder::new();
        enc2.vpmovmskb(VecWidth::V256, Gpr::Rax, VecReg::XMM4).unwrap();
        buf.extend_from_slice(enc2.bytes());

        let d0 = decode_one(&buf);
        assert_eq!(d0.mnemonic, "vpshufb");
        assert_eq!(d0.writes_xmm, xmm_bit(4));
        assert_eq!(d0.reads_xmm, xmm_bit(2) | xmm_bit(5));

        let d1 = decode_one(&buf[d0.len..]);
        assert_eq!(d1.mnemonic, "vptest");
        assert!(d1.writes_flags);
        assert_eq!(d1.writes_xmm, 0);
        assert_eq!(d1.reads_xmm, xmm_bit(4));

        let d2 = decode_one(&buf[d0.len + d1.len..]);
        assert_eq!(d2.mnemonic, "vpmovmskb");
        assert_eq!(d2.writes_gpr, gpr_bit(0));
        assert_eq!(d2.reads_xmm, xmm_bit(4));
        assert_eq!(d0.len + d1.len + d2.len, buf.len());
    }
}
