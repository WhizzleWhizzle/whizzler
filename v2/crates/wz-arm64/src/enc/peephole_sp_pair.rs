//! Post-regalloc AArch64 stack-pointer (`[sp, #off]`) burst pairing peephole:
//!
//! 1. **Out-of-order burst sorting & pairing (`<= imm7` limit):** Within a
//!    contiguous run of homogeneous `[sp, #off]` loads or stores (64-bit `x`/`d`,
//!    32-bit `w`/`s`/`sw`, or 128-bit `q`), partitions into dependency-free
//!    sub-bursts (distinct destination registers for loads, distinct offsets for
//!    stores), sorts by offset, and fuses adjacent pairs into `ldp`/`stp [sp, #off]`.
//! 2. **Scratch-register (`x17`) base clustering (`> imm7` limit):** When a burst
//!    still contains pairs past the signed 7-bit `ldp`/`stp` offset limit (`504` B
//!    for 64-bit, `252` B for 32-bit, `1,008` B for 128-bit), reuses an active
//!    `x17 = sp + base` in the same basic block for free or emits a single
//!    `add x17, sp, #base` (when `x17` is provably dead afterward) for clusters of
//!    `>= 2` pairs (or 2-instruction `add` for `>= 3` pairs above 4 KB), strictly
//!    shrinking instruction count on every rewrite.
//!
//! 3. **Windowed gap-1..3 pairing (hoist & sink):** After contiguous bursts are
//!    folded, scans a 1–3 instruction window for adjacent `[sp, #off]` pairs split
//!    by register-allocator moves/remats, pure ALU, disjoint `[sp]` loads/stores/pairs,
//!    or (for stack loads) general memory loads. Hoists the second access or sinks the
//!    first when provably dependency-free, also reusing any active `x17 = sp + base`.
//!
//! Preserves Apple Silicon narrow-store-forwarding hazard guards (refusing to pair
//! loads that overlap a recent narrower or misaligned stack store) and never crosses
//! `PinnedWord`, label bindings, calls, or control-flow boundaries.

use std::ops::Range;

use super::asm::{
    Assembler, BranchKind, Item, PoolDst, RET_WORD, RegEffect, is_brk_word, is_udf_word,
    word_gpr_effect,
};
use super::encode::encode;
use super::inst::{A64Inst, AddSubOp, PairMode, PairOp};
use super::regs::{FpMemSize, Gpr, Size, VReg};
use super::reloc::RelocKind;

const X17: u8 = 17;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SpKind {
    LdrX,
    StrX,
    LdrW,
    Ldrsw,
    StrW,
    LdrS,
    StrS,
    LdrD,
    StrD,
    LdrQ,
    StrQ,
}

impl SpKind {
    #[inline]
    const fn step(self) -> i32 {
        match self {
            SpKind::LdrX | SpKind::StrX | SpKind::LdrD | SpKind::StrD => 8,
            SpKind::LdrW | SpKind::Ldrsw | SpKind::StrW | SpKind::LdrS | SpKind::StrS => 4,
            SpKind::LdrQ | SpKind::StrQ => 16,
        }
    }

    #[inline]
    const fn max_pair_off(self) -> i32 {
        self.step() * 63
    }

    #[inline]
    const fn min_signed_off(self) -> i32 {
        -self.step() * 64
    }

    #[inline]
    const fn is_load(self) -> bool {
        matches!(
            self,
            SpKind::LdrX
                | SpKind::LdrW
                | SpKind::Ldrsw
                | SpKind::LdrS
                | SpKind::LdrD
                | SpKind::LdrQ
        )
    }

    #[inline]
    const fn is_fp(self) -> bool {
        matches!(
            self,
            SpKind::LdrS | SpKind::StrS | SpKind::LdrD | SpKind::StrD | SpKind::LdrQ | SpKind::StrQ
        )
    }
}

/// Decodes unsigned-offset scaled `[sp, #off]` loads and stores eligible for `ldp`/`stp`.
#[inline]
fn decode_sp_ldst(w: u32) -> Option<(SpKind, u8, i32)> {
    let rn = ((w >> 5) & 0x1F) as u8;
    if rn != 31 {
        return None;
    }
    let rt = (w & 0x1F) as u8;
    let imm12 = ((w >> 10) & 0xFFF) as i32;
    let kind = match w & 0xFFC0_0000 {
        0xF940_0000 => SpKind::LdrX,
        0xF900_0000 => SpKind::StrX,
        0xB940_0000 => SpKind::LdrW,
        0xB980_0000 => SpKind::Ldrsw,
        0xB900_0000 => SpKind::StrW,
        0xBD40_0000 => SpKind::LdrS,
        0xBD00_0000 => SpKind::StrS,
        0xFD40_0000 => SpKind::LdrD,
        0xFD00_0000 => SpKind::StrD,
        0x3DC0_0000 => SpKind::LdrQ,
        0x3D80_0000 => SpKind::StrQ,
        _ => return None,
    };
    // Integer loads into XZR/WZR cannot be paired into LDP.
    if kind.is_load() && !kind.is_fp() && rt == 31 {
        return None;
    }
    Some((kind, rt, imm12 * kind.step()))
}

#[inline]
fn encode_pair(kind: SpKind, rt_lo: u8, rt_hi: u8, rn: Gpr, off: i16) -> u32 {
    if kind.is_fp() {
        let size = match kind {
            SpKind::LdrS | SpKind::StrS => FpMemSize::S,
            SpKind::LdrD | SpKind::StrD => FpMemSize::D,
            SpKind::LdrQ | SpKind::StrQ => FpMemSize::Q,
            _ => unreachable!(),
        };
        encode(&A64Inst::LoadStorePairFp {
            load: kind.is_load(),
            size,
            rt: VReg::new(rt_lo),
            rt2: VReg::new(rt_hi),
            rn,
            mode: PairMode::Offset,
            offset: off,
        })
    } else {
        let op = match kind {
            SpKind::LdrX => PairOp::LdpX,
            SpKind::StrX => PairOp::StpX,
            SpKind::LdrW => PairOp::LdpW,
            SpKind::Ldrsw => PairOp::Ldpsw,
            SpKind::StrW => PairOp::StpW,
            _ => unreachable!(),
        };
        let gpr_rt = |r: u8| if r == 31 { Gpr::ZR } else { Gpr::new(r) };
        encode(&A64Inst::LoadStorePair {
            op,
            rt: gpr_rt(rt_lo),
            rt2: gpr_rt(rt_hi),
            rn,
            mode: PairMode::Offset,
            offset: off,
        })
    }
}

/// Decodes 64-bit `add x17, sp, #imm12{, lsl #12}` -> positive byte offset.
#[inline]
fn decode_add_x17_sp_imm(w: u32) -> Option<i32> {
    if (w & 0xFF80_03FF) != 0x9100_03F1 {
        return None;
    }
    let sh = (w >> 22) & 1;
    let imm12 = ((w >> 10) & 0xFFF) as i32;
    Some(if sh != 0 { imm12 << 12 } else { imm12 })
}

/// Encodes `x17 = sp + base` (`base > 0`) as 1 or 2 `add` instructions.
#[inline]
fn encode_add_x17_sp_imm(base: i32) -> Option<(u32, Option<u32>)> {
    if base <= 0 {
        return None;
    }
    let u = base as u32;
    if u <= 0xFFF {
        let w = encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: Gpr::IP1,
            rn: Gpr::SP,
            imm12: u as u16,
            lsl12: false,
        });
        return Some((w, None));
    }
    let hi = u >> 12;
    let lo = u & 0xFFF;
    if hi > 0xFFF {
        return None;
    }
    let w_hi = encode(&A64Inst::AddSubImm {
        op: AddSubOp::Add,
        size: Size::X,
        rd: Gpr::IP1,
        rn: Gpr::SP,
        imm12: hi as u16,
        lsl12: true,
    });
    if lo == 0 {
        return Some((w_hi, None));
    }
    let w_lo = encode(&A64Inst::AddSubImm {
        op: AddSubOp::Add,
        size: Size::X,
        rd: Gpr::IP1,
        rn: Gpr::IP1,
        imm12: lo as u16,
        lsl12: false,
    });
    Some((w_hi, Some(w_lo)))
}

/// Conservatively checks whether `w` might modify `sp` (register 31).
#[inline]
fn word_may_write_sp(w: u32) -> bool {
    if w == 0xD503_201F {
        return false;
    }
    // Flag-setting `adds`/`subs`/`ands` with Rd=31 target XZR/WZR, never SP.
    if (w & 0x3F80_0000) == 0x3100_0000
        || (w & 0x7F80_0000) == 0x7200_0000
        || (w & 0x3F20_0000) == 0x2B00_0000
        || (w & 0x7F20_0000) == 0x6A00_0000
    {
        return false;
    }
    !matches!(word_gpr_effect(w, 31), RegEffect::None | RegEffect::Read)
}

/// Checks whether reserved scratch register `x17` (`IP1`) is provably dead starting at
/// `start`. Because `wz-arm64` never allocates `x17` and invalidates `x17_base` at every
/// block entry and call, `x17` is dead at calls, returns, traps, unconditional branches,
/// or any write to `x17` before a read.
fn x17_dead_after(items: &[Item], start: usize) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    while i < items.len() && steps < 256 {
        match items[i] {
            Item::Bind(_) | Item::Align { .. } => {
                i += 1;
                continue;
            }
            Item::Word(w) => {
                if w == RET_WORD || is_brk_word(w) || is_udf_word(w) {
                    return true;
                }
                match word_gpr_effect(w, X17 as usize) {
                    RegEffect::Kill => return true,
                    RegEffect::None => {}
                    RegEffect::Read | RegEffect::ReadWrite | RegEffect::Unknown => return false,
                }
            }
            Item::PinnedWord(_) | Item::PcRel { .. } => return false,
            Item::Branch { kind, .. } => match kind {
                BranchKind::B | BranchKind::Bl => return true,
                BranchKind::Cbz { rt, .. } | BranchKind::Tbz { rt, .. }
                    if rt.index() == X17 =>
                {
                    return false;
                }
                BranchKind::BCond(_) | BranchKind::Cbz { .. } | BranchKind::Tbz { .. } => {}
            },
            Item::Reloc {
                kind: RelocKind::Call26,
                ..
            } => return true,
            Item::Reloc {
                word,
                kind: RelocKind::Page21 | RelocKind::GotLoadPage21 | RelocKind::TlsIePage21,
                ..
            } => {
                if (word & 0x1F) as u8 == X17 {
                    return true;
                }
            }
            Item::Reloc {
                word,
                kind: RelocKind::PageOff12 | RelocKind::TlsLeHi12 | RelocKind::TlsLeLo12,
                ..
            } => {
                if ((word >> 5) & 0x1F) as u8 == X17 {
                    return false;
                }
                if (word & 0x1F) as u8 == X17 {
                    return true;
                }
            }
            Item::Reloc {
                word,
                kind:
                    RelocKind::GotLoadPageOff12
                    | RelocKind::TlsIePageOff12
                    | RelocKind::PageOff12LdSt1
                    | RelocKind::PageOff12LdSt2
                    | RelocKind::PageOff12LdSt4
                    | RelocKind::PageOff12LdSt8
                    | RelocKind::PageOff12LdSt16,
                ..
            } => {
                let is_vec = (word & 0x0400_0000) != 0;
                let size = (word >> 30) & 3;
                let opc = (word >> 22) & 3;
                let is_prfm = !is_vec && size == 3 && opc == 2;
                let is_store = !is_vec && opc == 0;
                let rt = (word & 0x1F) as u8;
                let rn = ((word >> 5) & 0x1F) as u8;
                if rn == X17 || (is_store && rt == X17) {
                    return false;
                }
                if !is_vec && !is_store && !is_prfm && rt == X17 {
                    return true;
                }
            }
            Item::Reloc { .. } => return false,
            Item::PoolLoad {
                dst: PoolDst::W(g) | PoolDst::X(g),
                ..
            } if g.index() == X17 => return true,
            Item::PoolLoad { .. } => {}
            Item::Abs64 { .. }
            | Item::Bytes(_)
            | Item::JumpTable { .. }
            | Item::Pool { .. } => return true,
        }
        i += 1;
        steps += 1;
    }
    i >= items.len()
}

/// Decodes any single or pair store to `[rn, #off]` -> `(rn, off, size_bytes, is_pair)`.
#[inline]
fn decode_store_range(w: u32) -> Option<(u8, i32, i32, bool)> {
    let rn = ((w >> 5) & 0x1F) as u8;
    // Unsigned-offset single stores.
    let imm12 = ((w >> 10) & 0xFFF) as i32;
    match w & 0xFFC0_0000 {
        0x3900_0000 => return Some((rn, imm12, 1, false)),
        0x7900_0000 => return Some((rn, imm12 * 2, 2, false)),
        0xB900_0000 | 0xBD00_0000 => return Some((rn, imm12 * 4, 4, false)),
        0xF900_0000 | 0xFD00_0000 => return Some((rn, imm12 * 8, 8, false)),
        0x3D80_0000 => return Some((rn, imm12 * 16, 16, false)),
        _ => {}
    }
    // Unscaled `stur` stores.
    let imm9 = ((((w >> 12) & 0x1FF) as i32) << 23) >> 23;
    match w & 0xFFE0_0C00 {
        0x3800_0000 => return Some((rn, imm9, 1, false)),
        0x7800_0000 => return Some((rn, imm9, 2, false)),
        0xB800_0000 | 0xBC00_0000 => return Some((rn, imm9, 4, false)),
        0xF800_0000 | 0xFC00_0000 => return Some((rn, imm9, 8, false)),
        0x3C80_0000 => return Some((rn, imm9, 16, false)),
        _ => {}
    }
    // Offset `stp` stores (GPR and SIMD/FP).
    if (w & 0x3BC0_0000) == 0x2900_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let opc = (w >> 30) & 3;
        let step = match (is_vec, opc) {
            (false, 0) | (true, 0) => 4,
            (false, 2) | (true, 1) => 8,
            (true, 2) => 16,
            _ => return None,
        };
        let imm7 = ((((w >> 15) & 0x7F) as i32) << 25) >> 25;
        return Some((rn, imm7 * step, step * 2, true));
    }
    None
}

/// Prevents pairing two adjacent `[sp, #lo]` / `[sp, #lo + step]` loads into `ldp` right
/// after an overlapping narrower or misaligned stack store (partial store-forwarding stall).
fn has_narrow_store_hazard_sp(
    items: &[Item],
    keep: &[bool],
    burst_start: usize,
    lo: i32,
    step: i32,
    cur_x17_base: Option<i32>,
) -> bool {
    let pair_sz = step * 2;
    let hi = lo + pair_sz;
    let mut idx = burst_start;
    let mut seen = 0usize;
    let mut tracked_x17 = cur_x17_base;
    while idx > 0 && seen < 32 {
        idx -= 1;
        if !keep[idx] {
            continue;
        }
        match items[idx] {
            Item::Bind(_) => continue,
            Item::Word(ws) => {
                seen += 1;
                if let Some((srn, soff, ssz, is_pair)) = decode_store_range(ws) {
                    if srn == 31
                        && soff < hi
                        && soff + ssz > lo
                        && !(is_pair && soff == lo && ssz == pair_sz)
                    {
                        return true;
                    }
                    if srn == X17 {
                        let Some(base) = tracked_x17 else {
                            return true;
                        };
                        let abs_off = base.saturating_add(soff);
                        if abs_off < hi
                            && abs_off.saturating_add(ssz) > lo
                            && !(is_pair && abs_off == lo && ssz == pair_sz)
                        {
                            return true;
                        }
                    }
                }
                if word_may_write_sp(ws) {
                    break;
                }
                if matches!(
                    word_gpr_effect(ws, X17 as usize),
                    RegEffect::Kill | RegEffect::ReadWrite | RegEffect::Unknown
                ) {
                    tracked_x17 = None;
                }
            }
            _ => break,
        }
    }
    false
}

/// Picks the best 1- or 2-instruction `add x17, sp, #base` covering the longest prefix
/// of `pairs` (sorted ascending by offset) that strictly reduces instruction count.
fn choose_x17_cluster(
    pairs: &[(u8, u8, i32, u32, u32)],
    step: i32,
    min_s: i32,
    max_s: i32,
) -> Option<(i32, u32, Option<u32>, usize)> {
    let o0 = pairs[0].2;
    let count_covered = |base: i32| -> usize {
        if (o0 - base) % step != 0 {
            return 0;
        }
        let mut k = 0usize;
        while k < pairs.len() {
            let delta = pairs[k].2 - base;
            if delta < min_s || delta > max_s || delta % step != 0 {
                break;
            }
            k += 1;
        }
        k
    };

    // Option 1: Single-instruction `add x17, sp, #base` (base <= 4095, or 4 KB page).
    if o0 <= 4095 {
        // Prefer `base = o0` when all reachable pairs fit in [0..=max_s]; otherwise shift up
        // to use the full signed `imm7` window `[base + min_s ..= base + max_s]`.
        let k_direct = count_covered(o0);
        let shifted_base = ((o0 + 64 * step).min(4095)) & !(step - 1);
        let k_shifted = if shifted_base > o0 {
            count_covered(shifted_base)
        } else {
            0
        };
        let (base, k) = if k_shifted > k_direct {
            (shifted_base, k_shifted)
        } else {
            (o0, k_direct)
        };
        if k >= 2
            && let Some((w0, None)) = encode_add_x17_sp_imm(base)
        {
            return Some((base, w0, None, k));
        }
        return None;
    }

    // Above 4095: first check if a 1-instruction 4 KB page base (`add x17, sp, #hi, lsl #12`)
    // covers >= 2 pairs.
    let page = (o0 + 64 * step) & !0xFFF;
    if page > 0 && (page >> 12) <= 0xFFF {
        let k_page = count_covered(page);
        if k_page >= 2
            && let Some((w0, None)) = encode_add_x17_sp_imm(page)
        {
            return Some((page, w0, None, k_page));
        }
    }

    // Otherwise use a 2-instruction base (`add #hi, lsl #12; add #lo12`) only when >= 3 pairs
    // fit (saving k - 2 >= 1 instruction).
    let max_24 = 0xFF_F000 + 0xFFF;
    let shifted_base = ((o0 + 64 * step).min(max_24)) & !(step - 1);
    let k_direct = count_covered(o0);
    let k_shifted = if shifted_base > o0 {
        count_covered(shifted_base)
    } else {
        0
    };
    let (base, k) = if k_shifted > k_direct {
        (shifted_base, k_shifted)
    } else {
        (o0, k_direct)
    };
    if k >= 3
        && let Some((w0, w1)) = encode_add_x17_sp_imm(base)
    {
        return Some((base, w0, w1, k));
    }
    None
}

/// Conservative register and memory summary for an intervening `Item::Word` in Phase 2
/// windowed `[sp, #off]` pairing. Anything unrecognized sets `unknown = true`.
#[derive(Clone, Copy, Default)]
struct WordEff {
    gpr_r: u32,
    gpr_w: u32,
    fp_r: u32,
    fp_w: u32,
    writes_sp: bool,
    reads_mem: bool,
    writes_mem: bool,
    /// Exact `[sp, #off .. off + sz)` range when memory access is strictly `sp`-relative.
    sp_mem: Option<(i32, i32)>,
    /// True when a non-`sp` memory op uses `x17` (scratch base) or `x29` (frame pointer),
    /// which may address stack slots inside `no_alias_sp`.
    maybe_stack_base: bool,
    unknown: bool,
}

impl WordEff {
    const UNKNOWN: Self = Self {
        gpr_r: 0,
        gpr_w: 0,
        fp_r: 0,
        fp_w: 0,
        writes_sp: false,
        reads_mem: false,
        writes_mem: false,
        sp_mem: None,
        maybe_stack_base: false,
        unknown: true,
    };
}

#[inline]
fn is_no_alias_sp(off: i32, step: i32, no_alias_sp: &Range<u64>) -> bool {
    if off < 0 || no_alias_sp.is_empty() {
        return false;
    }
    let lo = off as u64;
    let hi = lo.saturating_add(step as u64);
    lo >= no_alias_sp.start && hi <= no_alias_sp.end
}

#[inline]
const fn gpr_bit(r: u8) -> u32 {
    if r < 31 { 1u32 << r } else { 0 }
}

/// Decodes `(is_store, byte_size, is_prfm)` for unsigned-offset or unscaled single load/store.
#[inline]
fn decode_single_mem_op(is_vec: bool, size: u32, opc: u32) -> Option<(bool, i32, bool)> {
    if is_vec {
        match (size, opc) {
            (0, 2) => Some((true, 16, false)),  // STR Q / STUR Q
            (0, 3) => Some((false, 16, false)), // LDR Q / LDUR Q
            (_, 0) => Some((true, 1i32 << size, false)),
            (_, 1) => Some((false, 1i32 << size, false)),
            _ => None,
        }
    } else {
        match (size, opc) {
            (_, 0) => Some((true, 1i32 << size, false)),
            (_, 1) => Some((false, 1i32 << size, false)),
            (3, 2) => Some((false, 0, true)), // PRFM / PRFUM
            (0..=2, 2) => Some((false, 1i32 << size, false)),
            (0..=1, 3) => Some((false, 1i32 << size, false)),
            _ => None,
        }
    }
}

/// Classifies register and memory effects of `w` for windowed stack-pair hoisting/sinking.
/// `ldr`/`str`/`ldp`/`stp` neither read nor write NZCV flags, so flag effects are ignored.
fn classify_word_effect(w: u32) -> WordEff {
    if w == 0xD503_201F {
        return WordEff::default();
    }
    let rd = (w & 0x1F) as u8;
    let rn = ((w >> 5) & 0x1F) as u8;
    let ra = ((w >> 10) & 0x1F) as u8;
    let rm = ((w >> 16) & 0x1F) as u8;
    let mut e = WordEff::default();

    // Move wide immediate (`movn` / `movz` / `movk`).
    if (w & 0x1F80_0000) == 0x1280_0000 {
        let opc = (w >> 29) & 3;
        if opc == 1 {
            return WordEff::UNKNOWN;
        }
        if opc == 3 {
            e.gpr_r |= gpr_bit(rd);
        }
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // Add/Sub immediate (`add`/`adds`/`sub`/`subs`, including `cmp #imm`).
    if (w & 0x1F80_0000) == 0x1100_0000 {
        let s = ((w >> 29) & 1) != 0;
        e.gpr_r |= gpr_bit(rn);
        if !s && rd == 31 {
            e.writes_sp = true;
        } else {
            e.gpr_w |= gpr_bit(rd);
        }
        return e;
    }
    // Logical immediate (`and`/`orr`/`eor`/`ands`).
    if (w & 0x1F80_0000) == 0x1200_0000 {
        let opc = (w >> 29) & 3;
        e.gpr_r |= gpr_bit(rn);
        if opc != 3 && rd == 31 {
            e.writes_sp = true;
        } else {
            e.gpr_w |= gpr_bit(rd);
        }
        return e;
    }
    // Bitfield (`sbfm`/`bfm`/`ubfm`).
    if (w & 0x1F80_0000) == 0x1300_0000 {
        let opc = (w >> 29) & 3;
        if opc == 3 {
            return WordEff::UNKNOWN;
        }
        e.gpr_r |= gpr_bit(rn);
        if opc == 1 {
            e.gpr_r |= gpr_bit(rd);
        }
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // Extract (`extr`).
    if (w & 0x1F80_0000) == 0x1380_0000 {
        e.gpr_r |= gpr_bit(rn) | gpr_bit(rm);
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // Logical shifted (`and`/`bic`/`orr`/`orn`/`eor`/`eon`/`ands`/`bics`, incl. `mov rD, rM`).
    if (w & 0x1F00_0000) == 0x0A00_0000 {
        e.gpr_r |= gpr_bit(rn) | gpr_bit(rm);
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // Add/Sub shifted or extended.
    if (w & 0x1F20_0000) == 0x0B00_0000 || (w & 0x1F20_0000) == 0x0B20_0000 {
        let is_ext = (w & 0x1F20_0000) == 0x0B20_0000;
        let s = ((w >> 29) & 1) != 0;
        e.gpr_r |= gpr_bit(rn) | gpr_bit(rm);
        if is_ext && !s && rd == 31 {
            e.writes_sp = true;
        } else {
            e.gpr_w |= gpr_bit(rd);
        }
        return e;
    }
    // Conditional compare (`ccmp`/`ccmn`).
    if (w & 0x3FE0_0410) == 0x3A40_0000 {
        let is_imm = ((w >> 11) & 1) != 0;
        e.gpr_r |= gpr_bit(rn);
        if !is_imm {
            e.gpr_r |= gpr_bit(rm);
        }
        return e;
    }
    // Add/Sub carry, CondSelect, DP 2-source.
    if (w & 0x1FE0_FC00) == 0x1A00_0000
        || (w & 0x3FE0_0800) == 0x1A80_0000
        || (w & 0x5FE0_0000) == 0x1AC0_0000
    {
        e.gpr_r |= gpr_bit(rn) | gpr_bit(rm);
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // DP 3-source (`madd`/`msub`/etc.).
    if (w & 0x1F00_0000) == 0x1B00_0000 {
        e.gpr_r |= gpr_bit(rn) | gpr_bit(rm) | gpr_bit(ra);
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // DP 1-source (`rbit`/`rev`/`clz`/`cls`).
    if (w & 0x7FFF_0000) == 0x5AC0_0000 {
        e.gpr_r |= gpr_bit(rn);
        e.gpr_w |= gpr_bit(rd);
        return e;
    }
    // Unsigned-offset single load/store (no writeback).
    if (w & 0x3B00_0000) == 0x3900_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let Some((is_store, sz, is_prfm)) = decode_single_mem_op(is_vec, size, opc) else {
            return WordEff::UNKNOWN;
        };
        e.gpr_r |= gpr_bit(rn);
        if is_prfm {
            e.reads_mem = true;
            return e;
        }
        let off = (((w >> 10) & 0xFFF) as i32) * sz;
        if is_store {
            e.writes_mem = true;
            if is_vec {
                e.fp_r |= 1u32 << rd;
            } else {
                e.gpr_r |= gpr_bit(rd);
            }
        } else {
            e.reads_mem = true;
            if is_vec {
                e.fp_w |= 1u32 << rd;
            } else {
                e.gpr_w |= gpr_bit(rd);
            }
        }
        if rn == 31 {
            e.sp_mem = Some((off, sz));
        } else if rn == X17 || rn == 29 {
            e.maybe_stack_base = true;
        }
        return e;
    }
    // Unscaled `ldur`/`stur` (no writeback).
    if (w & 0x3B20_0C00) == 0x3800_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let Some((is_store, sz, is_prfm)) = decode_single_mem_op(is_vec, size, opc) else {
            return WordEff::UNKNOWN;
        };
        e.gpr_r |= gpr_bit(rn);
        if is_prfm {
            e.reads_mem = true;
            return e;
        }
        let imm9 = ((((w >> 12) & 0x1FF) as i32) << 23) >> 23;
        if is_store {
            e.writes_mem = true;
            if is_vec {
                e.fp_r |= 1u32 << rd;
            } else {
                e.gpr_r |= gpr_bit(rd);
            }
        } else {
            e.reads_mem = true;
            if is_vec {
                e.fp_w |= 1u32 << rd;
            } else {
                e.gpr_w |= gpr_bit(rd);
            }
        }
        if rn == 31 {
            e.sp_mem = Some((imm9, sz));
        } else if rn == X17 || rn == 29 {
            e.maybe_stack_base = true;
        }
        return e;
    }
    // Signed-offset `ldp`/`stp` (no writeback).
    if (w & 0x3B80_0000) == 0x2900_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let is_load = ((w >> 22) & 1) != 0;
        let opc = (w >> 30) & 3;
        let step = match (is_vec, is_load, opc) {
            (false, _, 0) | (false, true, 1) | (true, _, 0) => 4,
            (false, _, 2) | (true, _, 1) => 8,
            (true, _, 2) => 16,
            _ => return WordEff::UNKNOWN,
        };
        let imm7 = ((((w >> 15) & 0x7F) as i32) << 25) >> 25;
        e.gpr_r |= gpr_bit(rn);
        if is_load {
            e.reads_mem = true;
            if is_vec {
                e.fp_w |= (1u32 << rd) | (1u32 << ra);
            } else {
                e.gpr_w |= gpr_bit(rd) | gpr_bit(ra);
            }
        } else {
            e.writes_mem = true;
            if is_vec {
                e.fp_r |= (1u32 << rd) | (1u32 << ra);
            } else {
                e.gpr_r |= gpr_bit(rd) | gpr_bit(ra);
            }
        }
        if rn == 31 {
            e.sp_mem = Some((imm7 * step, step * 2));
        } else if rn == X17 || rn == 29 {
            e.maybe_stack_base = true;
        }
        return e;
    }
    WordEff::UNKNOWN
}

/// Returns `true` iff a `[sp, #off .. off + step)` load/store on `rt` can safely move
/// across an intervening instruction summarized by `mid`.
#[inline]
fn can_move_sp_across(
    is_load: bool,
    is_fp: bool,
    rt: u8,
    off: i32,
    step: i32,
    mid: WordEff,
    no_alias_sp: &Range<u64>,
) -> bool {
    if mid.unknown || mid.writes_sp {
        return false;
    }
    if is_load {
        let clash = if is_fp {
            ((mid.fp_r | mid.fp_w) & (1u32 << rt)) != 0
        } else {
            ((mid.gpr_r | mid.gpr_w) & gpr_bit(rt)) != 0
        };
        if clash {
            return false;
        }
        if mid.writes_mem {
            if let Some((mo, msz)) = mid.sp_mem {
                return mo.saturating_add(msz) <= off || off.saturating_add(step) <= mo;
            }
            return !mid.maybe_stack_base && is_no_alias_sp(off, step, no_alias_sp);
        }
        true
    } else {
        let clash = if is_fp {
            (mid.fp_w & (1u32 << rt)) != 0
        } else {
            (mid.gpr_w & gpr_bit(rt)) != 0
        };
        if clash {
            return false;
        }
        if mid.reads_mem || mid.writes_mem {
            if let Some((mo, msz)) = mid.sp_mem {
                return mo.saturating_add(msz) <= off || off.saturating_add(step) <= mo;
            }
            return !mid.maybe_stack_base && is_no_alias_sp(off, step, no_alias_sp);
        }
        true
    }
}

impl Assembler {
    /// Pairs out-of-order `[sp, #off]` load/store bursts into `ldp`/`stp`, clusters
    /// multi-pair `> imm7` bursts via scratch register `x17`, and fuses windowed gap-1..3
    /// stack pairs across independent intervening instructions (hoist or sink).
    ///
    /// Zero-allocation fast exit when neither phase has a candidate.
    pub fn peephole_sp_pair(&mut self) {
        self.peephole_sp_pair_with_no_alias(0..0);
    }

    /// Runs [`Self::peephole_sp_pair`] with an optional provably non-address-taken `[sp]`
    /// byte range (`no_alias_sp`) whose slots cannot alias general-pointer (`rn != sp/x17/x29`)
    /// loads or stores.
    pub fn peephole_sp_pair_with_no_alias(&mut self, no_alias_sp: Range<u64>) {
        self.peephole_sp_pair_bursts();
        self.peephole_sp_pair_windowed(&no_alias_sp);
    }

    fn peephole_sp_pair_bursts(&mut self) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Fast zero-allocation pre-scan: require at least one pair of adjacent same-kind
        // `[sp, #off]` loads or stores.
        let mut has_burst = false;
        let mut prev_kind: Option<SpKind> = None;
        for item in &self.items {
            if let Item::Word(w) = *item
                && let Some((k, _, _)) = decode_sp_ldst(w)
            {
                if prev_kind == Some(k) {
                    has_burst = true;
                    break;
                }
                prev_kind = Some(k);
            } else {
                prev_kind = None;
            }
        }
        if !has_burst {
            return;
        }

        let mut keep = vec![true; n];
        let mut modified = false;
        let mut last_x17_sp_base: Option<i32> = None;
        let mut sorted: Vec<(u8, i32, u32)> = Vec::new();
        let mut le_pairs: Vec<(u8, u8, i32)> = Vec::new();
        let mut gt_pairs: Vec<(u8, u8, i32, u32, u32)> = Vec::new();
        let mut singles: Vec<u32> = Vec::new();
        let mut out_words: Vec<u32> = Vec::new();

        let mut i = 0usize;
        while i < n {
            let Item::Word(w0) = self.items[i] else {
                last_x17_sp_base = None;
                i += 1;
                continue;
            };
            let Some((kind, rt0, off0)) = decode_sp_ldst(w0) else {
                if let Some(base) = decode_add_x17_sp_imm(w0) {
                    last_x17_sp_base = Some(base);
                } else if word_gpr_effect(w0, X17 as usize) != RegEffect::None
                    || word_may_write_sp(w0)
                {
                    last_x17_sp_base = None;
                }
                i += 1;
                continue;
            };

            // Extend contiguous run of identical `SpKind` words.
            let burst_start = i;
            let mut burst_end = i + 1;
            while burst_end < n
                && let Item::Word(wk) = self.items[burst_end]
                && let Some((k2, _, _)) = decode_sp_ldst(wk)
                && k2 == kind
            {
                burst_end += 1;
            }
            if burst_end - burst_start < 2 {
                // Single `[sp]` load/store: check if it writes x17 (impossible for regalloc,
                // guard anyway).
                if kind.is_load() && !kind.is_fp() && rt0 == X17 {
                    last_x17_sp_base = None;
                }
                let _ = off0;
                i = burst_end;
                continue;
            }

            let step = kind.step();
            let max_off = kind.max_pair_off();
            let min_s = kind.min_signed_off();
            let is_load = kind.is_load();
            let is_fp = kind.is_fp();

            // Partition the homogeneous burst into conflict-free reorderable sub-bursts:
            // distinct destination regs for loads; distinct stack offsets for stores.
            let mut sub_start = burst_start;
            while sub_start < burst_end {
                sorted.clear();
                let mut sub_end = sub_start;
                let mut reg_mask = 0u32;
                while sub_end < burst_end {
                    let Item::Word(w) = self.items[sub_end] else {
                        unreachable!();
                    };
                    let (_, rt, off) = decode_sp_ldst(w).unwrap();
                    let conflict = if is_load {
                        (reg_mask & (1u32 << rt)) != 0
                    } else {
                        sorted.iter().any(|&(_, o, _)| o == off)
                    };
                    if conflict {
                        break;
                    }
                    if is_load {
                        reg_mask |= 1u32 << rt;
                    }
                    sorted.push((rt, off, w));
                    sub_end += 1;
                }

                let sub_len = sub_end - sub_start;
                if sub_len < 2 {
                    if let Some(&(rt, _, _)) = sorted.first()
                        && is_load
                        && !is_fp
                        && rt == X17
                    {
                        last_x17_sp_base = None;
                    }
                    sub_start = sub_end;
                    continue;
                }

                sorted.sort_by_key(|&(_, off, _)| off);
                le_pairs.clear();
                gt_pairs.clear();
                singles.clear();

                let mut s = 0usize;
                while s < sorted.len() {
                    if s + 1 < sorted.len() {
                        let (rt1, o1, w1) = sorted[s];
                        let (rt2, o2, w2) = sorted[s + 1];
                        if o2 == o1 + step
                            && (!is_load
                                || (rt1 != rt2
                                    && !has_narrow_store_hazard_sp(
                                        &self.items,
                                        &keep,
                                        burst_start,
                                        o1,
                                        step,
                                        last_x17_sp_base,
                                    )))
                        {
                            if o1 <= max_off {
                                le_pairs.push((rt1, rt2, o1));
                                s += 2;
                                continue;
                            }
                            if is_fp || (rt1 != X17 && rt2 != X17) {
                                gt_pairs.push((rt1, rt2, o1, w1, w2));
                                s += 2;
                                continue;
                            }
                        }
                    }
                    singles.push(sorted[s].2);
                    s += 1;
                }

                out_words.clear();
                // 1. `> max_off` pairs: reuse active `x17` base first (before anything can
                //    overwrite `x17`), then cluster remaining pairs with `add x17, sp, #base`.
                let mut cur_x17 = last_x17_sp_base;
                let mut rem_gt: Vec<(u8, u8, i32, u32, u32)> = Vec::new();
                if let Some(prev_base) = cur_x17 {
                    for &p in &gt_pairs {
                        let delta = p.2 - prev_base;
                        if delta >= min_s && delta <= max_off && delta % step == 0 {
                            out_words.push(encode_pair(kind, p.0, p.1, Gpr::IP1, delta as i16));
                        } else {
                            rem_gt.push(p);
                        }
                    }
                } else {
                    rem_gt.extend_from_slice(&gt_pairs);
                }

                if !rem_gt.is_empty() {
                    let allow_new_x17 = rem_gt.len() >= 2 && x17_dead_after(&self.items, sub_end);
                    let mut p = 0usize;
                    while p < rem_gt.len() {
                        if allow_new_x17
                            && let Some((base, w_add0, w_add1, k)) =
                                choose_x17_cluster(&rem_gt[p..], step, min_s, max_off)
                        {
                            out_words.push(w_add0);
                            if let Some(w1) = w_add1 {
                                out_words.push(w1);
                            }
                            for &(rt1, rt2, o1, _, _) in &rem_gt[p..p + k] {
                                let delta = (o1 - base) as i16;
                                out_words.push(encode_pair(kind, rt1, rt2, Gpr::IP1, delta));
                            }
                            cur_x17 = Some(base);
                            p += k;
                        } else {
                            out_words.push(rem_gt[p].3);
                            out_words.push(rem_gt[p].4);
                            p += 1;
                        }
                    }
                }
                // 2. Direct `<= max_off` `[sp, #off]` pairs.
                for &(rt1, rt2, o1) in &le_pairs {
                    out_words.push(encode_pair(kind, rt1, rt2, Gpr::SP, o1 as i16));
                }
                // 3. Unpaired singletons.
                out_words.extend_from_slice(&singles);

                // Only commit when instruction count strictly shrinks.
                if out_words.len() < sub_len {
                    for (k, &w) in out_words.iter().enumerate() {
                        self.items[sub_start + k] = Item::Word(w);
                    }
                    for slot in keep.iter_mut().take(sub_end).skip(sub_start + out_words.len()) {
                        *slot = false;
                    }
                    modified = true;
                    last_x17_sp_base = cur_x17;
                    // If any retained/paired integer load wrote x17, invalidate cache.
                    if is_load && !is_fp && (reg_mask & (1u32 << X17)) != 0 {
                        last_x17_sp_base = None;
                    }
                } else if is_load && !is_fp && (reg_mask & (1u32 << X17)) != 0 {
                    last_x17_sp_base = None;
                }

                sub_start = sub_end;
            }
            i = burst_end;
        }

        if modified {
            self.compact_kept(&keep);
        }
    }

    /// Phase 2: Fuses adjacent `[sp, #off]` load/store pairs separated by 0–3 intervening
    /// independent instructions (including materialized regalloc moves/remats, pure ALU,
    /// disjoint `[sp]` loads/stores/pairs, and general loads across stack loads) by either
    /// hoisting the second access or sinking the first.
    fn peephole_sp_pair_windowed(&mut self, no_alias_sp: &Range<u64>) {
        const MAX_GAP: usize = 3;
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Zero-allocation pre-scan: require at least one same-kind adjacent `[sp]` pair
        // within MAX_GAP intervening `Item::Word` instructions.
        let mut has_cand = false;
        'scan: for i in 0..(n - 1) {
            let Item::Word(w1) = self.items[i] else {
                continue;
            };
            let Some((k1, rt1, o1)) = decode_sp_ldst(w1) else {
                continue;
            };
            let step = k1.step();
            let lim = (i + 2 + MAX_GAP).min(n);
            for item in &self.items[(i + 1)..lim] {
                let Item::Word(w2) = *item else {
                    break;
                };
                if let Some((k2, rt2, o2)) = decode_sp_ldst(w2)
                    && k2 == k1
                    && o1.abs_diff(o2) as i32 == step
                    && (!k1.is_load() || rt1 != rt2)
                {
                    has_cand = true;
                    break 'scan;
                }
            }
        }
        if !has_cand {
            return;
        }

        let mut keep = vec![true; n];
        let mut modified = false;
        let mut last_x17_sp_base: Option<i32> = None;

        for i in 0..n {
            if !keep[i] {
                continue;
            }
            let Item::Word(w1) = self.items[i] else {
                last_x17_sp_base = None;
                continue;
            };
            let Some((k1, rt1, o1)) = decode_sp_ldst(w1) else {
                if let Some(base) = decode_add_x17_sp_imm(w1) {
                    last_x17_sp_base = Some(base);
                } else if word_gpr_effect(w1, X17 as usize) != RegEffect::None
                    || word_may_write_sp(w1)
                {
                    last_x17_sp_base = None;
                }
                continue;
            };

            let step = k1.step();
            let max_off = k1.max_pair_off();
            let min_s = k1.min_signed_off();
            let is_load = k1.is_load();
            let is_fp = k1.is_fp();

            // Walk forward up to MAX_GAP live intervening instructions.
            let mut mid_effs = [WordEff::default(); MAX_GAP];
            let mut live_gap = 0usize;
            let mut j = i + 1;
            let mut paired = false;
            let mut clobbers_x17 = is_load && !is_fp && rt1 == X17;
            while j < n {
                if !keep[j] {
                    j += 1;
                    continue;
                }
                let Item::Word(w2) = self.items[j] else {
                    break;
                };
                if let Some((k2, rt2, o2)) = decode_sp_ldst(w2)
                    && k2 == k1
                    && o1.abs_diff(o2) as i32 == step
                    && (!is_load || rt1 != rt2)
                {
                    let (o_lo, rt_lo, rt_hi) = if o1 < o2 {
                        (o1, rt1, rt2)
                    } else {
                        (o2, rt2, rt1)
                    };
                    // Resolve addressing: direct `[sp, #o_lo]` or free active `x17` reuse.
                    let addr_choice = if o_lo <= max_off {
                        Some((Gpr::SP, o_lo as i16, false))
                    } else if let Some(base) = last_x17_sp_base
                        && (is_fp || (rt1 != X17 && rt2 != X17))
                    {
                        let delta = o_lo - base;
                        (delta >= min_s && delta <= max_off && delta % step == 0)
                            .then_some((Gpr::IP1, delta as i16, true))
                    } else {
                        None
                    };
                    if let Some((rn, disp, uses_x17)) = addr_choice {
                        let can_hoist = mid_effs[..live_gap].iter().all(|&m| {
                            can_move_sp_across(is_load, is_fp, rt2, o2, step, m, no_alias_sp)
                        });
                        let can_sink = mid_effs[..live_gap].iter().all(|&m| {
                            can_move_sp_across(is_load, is_fp, rt1, o1, step, m, no_alias_sp)
                                && (!uses_x17 || (m.gpr_w & gpr_bit(X17)) == 0)
                        });
                        if can_hoist
                            && (!is_load
                                || !has_narrow_store_hazard_sp(
                                    &self.items,
                                    &keep,
                                    i,
                                    o_lo,
                                    step,
                                    last_x17_sp_base,
                                ))
                        {
                            self.items[i] = Item::Word(encode_pair(k1, rt_lo, rt_hi, rn, disp));
                            keep[j] = false;
                            modified = true;
                            paired = true;
                            clobbers_x17 |= is_load && !is_fp && rt2 == X17;
                            break;
                        }
                        if can_sink
                            && (!is_load
                                || !has_narrow_store_hazard_sp(
                                    &self.items,
                                    &keep,
                                    j,
                                    o_lo,
                                    step,
                                    None,
                                ))
                        {
                            self.items[j] = Item::Word(encode_pair(k1, rt_lo, rt_hi, rn, disp));
                            keep[i] = false;
                            modified = true;
                            paired = true;
                            clobbers_x17 |= is_load && !is_fp && rt2 == X17;
                            break;
                        }
                    }
                }
                if live_gap >= MAX_GAP {
                    break;
                }
                let eff = classify_word_effect(w2);
                if eff.unknown || eff.writes_sp {
                    break;
                }
                mid_effs[live_gap] = eff;
                live_gap += 1;
                j += 1;
            }
            let _ = paired;
            if clobbers_x17 {
                last_x17_sp_base = None;
            }
        }

        if modified {
            self.compact_kept(&keep);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{AddrMode, LdStOp, MovWideOp};

    fn movz_x(rd: Gpr, imm16: u16) -> A64Inst {
        A64Inst::MovWide {
            op: MovWideOp::Movz,
            size: Size::X,
            rd,
            imm16,
            shift: 0,
        }
    }

    fn collect_words(a: &Assembler) -> Vec<u32> {
        a.items
            .iter()
            .filter_map(|it| match *it {
                Item::Word(w) | Item::PinnedWord(w) => Some(w),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn sorts_and_pairs_out_of_order_sp_load_burst() {
        let mut a = Assembler::new();
        // Out-of-order burst: 368, 384, 360, 376 -> (360, 368) and (376, 384).
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(27), Gpr::SP, AddrMode::Scaled(368)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(26), Gpr::SP, AddrMode::Scaled(384)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(24), Gpr::SP, AddrMode::Scaled(360)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(28), Gpr::SP, AddrMode::Scaled(376)));
        a.emit(A64Inst::ret());

        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 3, "4 loads should fuse into 2 ldp + ret");
        assert_eq!(
            words[0],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(24),
                rt2: Gpr::new(27),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 360,
            })
        );
        assert_eq!(
            words[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(28),
                rt2: Gpr::new(26),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 376,
            })
        );
    }

    #[test]
    fn clusters_gt504_multi_pair_burst_via_x17() {
        let mut a = Assembler::new();
        // 6 stores at 984..1024 including xzr zero-stores (out of order).
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(1024)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(1016)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(11), Gpr::SP, AddrMode::Scaled(1000)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(12), Gpr::SP, AddrMode::Scaled(1008)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(984)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(992)));
        a.emit(A64Inst::ret());

        a.peephole_sp_pair();
        let words = collect_words(&a);
        // 1 `add x17, sp, #984` + 3 `stp [x17, #0/#16/#32]` + `ret` = 5 words (saved 2).
        assert_eq!(words.len(), 5);
        assert_eq!(decode_add_x17_sp_imm(words[0]), Some(984));
        assert_eq!(
            words[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::new(9),
                rt2: Gpr::new(10),
                rn: Gpr::IP1,
                mode: PairMode::Offset,
                offset: 0,
            })
        );
        assert_eq!(
            words[2],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::new(11),
                rt2: Gpr::new(12),
                rn: Gpr::IP1,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
        assert_eq!(
            words[3],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::ZR,
                rt2: Gpr::ZR,
                rn: Gpr::IP1,
                mode: PairMode::Offset,
                offset: 32,
            })
        );
    }

    #[test]
    fn reuses_active_x17_base_across_adjacent_bursts() {
        let mut a = Assembler::new();
        // Existing `add x17, sp, #888` followed by a 1-pair burst at 888/896.
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::IP1, Gpr::SP, 888));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(888)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(896)));
        // Live read of x17 afterward must still work because x17 was NOT overwritten.
        a.emit(A64Inst::ldst(LdStOp::Ldrb, Gpr::new(2), Gpr::IP1, AddrMode::Unscaled(3)));
        a.emit(A64Inst::ret());

        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 4, "single >504 pair reuses active x17 without overwriting it");
        assert_eq!(
            words[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(0),
                rt2: Gpr::new(1),
                rn: Gpr::IP1,
                mode: PairMode::Offset,
                offset: 0,
            })
        );
    }

    #[test]
    fn refuses_new_x17_base_when_x17_is_live_after_burst() {
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(888)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(896)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(904)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(912)));
        // Subsequent instruction reads x17!
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(4), Gpr::IP1, AddrMode::Scaled(0)));
        a.emit(A64Inst::ret());

        let before = collect_words(&a);
        a.peephole_sp_pair();
        assert_eq!(collect_words(&a), before, "must not clobber live x17");
    }

    #[test]
    fn respects_narrow_store_forwarding_hazard() {
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::StrW, Gpr::new(5), Gpr::SP, AddrMode::Scaled(364)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(27), Gpr::SP, AddrMode::Scaled(368)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(24), Gpr::SP, AddrMode::Scaled(360)));
        a.emit(A64Inst::ret());

        let before = collect_words(&a);
        a.peephole_sp_pair();
        assert_eq!(
            collect_words(&a),
            before,
            "must not pair ldr x [sp, #360]/#368 across overlapping str w [sp, #364]"
        );
    }

    #[test]
    fn respects_waw_duplicate_dest_in_load_burst_and_duplicate_off_in_store_burst() {
        let mut a = Assembler::new();
        // Second load overwrites x0: must not reorder past first load to x0.
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(40)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ret());
        let before = collect_words(&a);
        a.peephole_sp_pair();
        assert_eq!(collect_words(&a), before);

        let mut b = Assembler::new();
        // Second store overwrites [sp, #16]: must not reorder past first store to #16.
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(40)));
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(16)));
        b.emit(A64Inst::ret());
        let before_b = collect_words(&b);
        b.peephole_sp_pair();
        assert_eq!(collect_words(&b), before_b);
    }

    #[test]
    fn clusters_gt4096_burst_with_4kb_page_base_and_2insn_base() {
        // 4 KB page base (`add x17, sp, #1, lsl #12`) covers 4104..4136 with 1 setup insn.
        let mut a = Assembler::new();
        for (idx, off) in [4104u32, 4112, 4120, 4128].iter().enumerate() {
            a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(idx as u8), Gpr::SP, AddrMode::Scaled(*off)));
        }
        a.emit(A64Inst::ret());
        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 4, "1 add(lsl#12) + 2 ldp + ret");
        assert_eq!(decode_add_x17_sp_imm(words[0]), Some(4096));

        // Mid-page > 4095 (e.g., 5600..5640, 3 pairs): 2-insn setup + 3 ldp = 5 < 6.
        let mut b = Assembler::new();
        for (idx, off) in [5600u32, 5608, 5616, 5624, 5632, 5640].iter().enumerate() {
            b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(idx as u8), Gpr::SP, AddrMode::Scaled(*off)));
        }
        b.emit(A64Inst::ret());
        b.peephole_sp_pair();
        assert_eq!(collect_words(&b).len(), 6, "2 adds + 3 ldp + ret (saves 1)");
    }

    #[test]
    fn stp_x17_burst_followed_by_disjoint_exact_and_misaligned_ldr() {
        // 4 stores at 888..912 -> add x17, sp, #888 + stp [x17, #0] + stp [x17, #16],
        // followed by disjoint loads at 920/928 -> reuses x17 as ldp [x17, #32].
        let mut a = Assembler::new();
        for (idx, off) in [888u32, 896, 904, 912].iter().enumerate() {
            a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(idx as u8), Gpr::SP, AddrMode::Scaled(*off)));
        }
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(920)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(5), Gpr::SP, AddrMode::Scaled(928)));
        a.emit(A64Inst::ret());
        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 5, "add + 2 stp + 1 reused-x17 ldp + ret");
        assert_eq!(
            words[3],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(4),
                rt2: Gpr::new(5),
                rn: Gpr::IP1,
                mode: PairMode::Offset,
                offset: 32,
            })
        );

        // Misaligned overlapping loads at 896/904 after stp [888..904) and stp [904..920)
        // must NOT pair into ldp (avoids partial store-forwarding stall).
        let mut b = Assembler::new();
        for (idx, off) in [888u32, 896, 904, 912].iter().enumerate() {
            b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(idx as u8), Gpr::SP, AddrMode::Scaled(*off)));
        }
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(896)));
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(5), Gpr::SP, AddrMode::Scaled(904)));
        b.emit(A64Inst::ret());
        b.peephole_sp_pair();
        let words_b = collect_words(&b);
        assert_eq!(
            words_b.len(),
            6,
            "add + 2 stp + 2 UNPAIRED ldr + ret (misaligned overlap blocked)"
        );
    }

    #[test]
    fn windowed_sinks_store_across_mov_imm_and_hoists_load_across_alu() {
        // Sink-only store: `str x9, [sp, #16]; movz x10, #1; str x10, [sp, #24]`
        // -> `movz x10, #1; stp x9, x10, [sp, #16]`.
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(movz_x(Gpr::new(10), 1));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ret());
        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 3, "movz + stp + ret");
        assert_eq!(words[0], encode(&movz_x(Gpr::new(10), 1)));
        assert_eq!(
            words[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::new(9),
                rt2: Gpr::new(10),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );

        // Hoist load across ALU that reads rt1 (`x0`):
        // `ldr x0, [sp, #16]; add x1, x0, #1; ldr x2, [sp, #24]`
        // -> `ldp x0, x2, [sp, #16]; add x1, x0, #1`.
        let mut b = Assembler::new();
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        b.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(1), Gpr::new(0), 1));
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(24)));
        b.emit(A64Inst::ret());
        b.peephole_sp_pair();
        let words_b = collect_words(&b);
        assert_eq!(words_b.len(), 3, "ldp + add + ret");
        assert_eq!(
            words_b[0],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(0),
                rt2: Gpr::new(2),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
        assert_eq!(
            words_b[1],
            encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(1), Gpr::new(0), 1))
        );

        // Sink-only load when middle writes rt2 (`x2`) without touching rt1 (`x0`):
        // `ldr x0, [sp, #16]; mov x2, x3; ldr x2, [sp, #24]` -> `mov x2, x3; ldp x0, x2, [sp, #16]`.
        let mut c = Assembler::new();
        c.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        c.emit(A64Inst::mov(Size::X, Gpr::new(2), Gpr::new(3)));
        c.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(24)));
        c.emit(A64Inst::ret());
        c.peephole_sp_pair();
        let words_c = collect_words(&c);
        assert_eq!(words_c.len(), 3, "mov + ldp + ret");
        assert_eq!(words_c[0], encode(&A64Inst::mov(Size::X, Gpr::new(2), Gpr::new(3))));
        assert_eq!(
            words_c[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(0),
                rt2: Gpr::new(2),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
    }

    #[test]
    fn windowed_pairs_across_disjoint_sp_ldp_stp_and_heap_ldr_for_loads() {
        // Two loads split by an already-fused disjoint `ldp [sp, #32]` and a heap `ldr [x5]`.
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: Gpr::new(3),
            rt2: Gpr::new(4),
            rn: Gpr::SP,
            mode: PairMode::Offset,
            offset: 32,
        });
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(6), Gpr::new(5), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ret());
        a.peephole_sp_pair();
        let words = collect_words(&a);
        assert_eq!(words.len(), 4, "gap-2 load pair fused across disjoint sp ldp + heap ldr");
        assert_eq!(
            words[0],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(0),
                rt2: Gpr::new(1),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
    }

    #[test]
    fn windowed_rejects_same_temp_reg_alias_str_q_overlap_and_hazard() {
        // 1. Same temp register reused: `str x9, [sp, #16]; movz x9, #1; str x9, [sp, #24]`.
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(movz_x(Gpr::new(9), 1));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ret());
        let before_a = collect_words(&a);
        a.peephole_sp_pair();
        assert_eq!(collect_words(&a), before_a, "must not pair when middle clobbers rt1==rt2");

        // 2. General pointer load between two stack stores (conservative alias guard).
        let mut b = Assembler::new();
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(16)));
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::new(5), AddrMode::Scaled(0)));
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(11), Gpr::SP, AddrMode::Scaled(24)));
        b.emit(A64Inst::ret());
        let before_b = collect_words(&b);
        b.peephole_sp_pair();
        assert_eq!(collect_words(&b), before_b, "must not move stack store across potential alias");

        // 3. `str q0, [sp, #16]` (opc=2!) writes [16..32) — must block moving either overlapping ldr x!
        let mut c = Assembler::new();
        c.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        c.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(0),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(16),
        });
        c.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
        c.emit(A64Inst::ret());
        let before_c = collect_words(&c);
        c.peephole_sp_pair();
        assert_eq!(collect_words(&c), before_c, "str q0 [sp, #16] overlaps both #16 and #24");

        // 4. Overlapping narrow store before gap-1 load pair must stay blocked.
        let mut d = Assembler::new();
        d.emit(A64Inst::ldst(LdStOp::StrW, Gpr::new(5), Gpr::SP, AddrMode::Scaled(20)));
        d.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        d.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(3), Gpr::new(4), 1));
        d.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
        d.emit(A64Inst::ret());
        let before_d = collect_words(&d);
        d.peephole_sp_pair();
        assert_eq!(collect_words(&d), before_d, "narrow store hazard must block windowed ldp");
    }

    #[test]
    fn windowed_pairs_no_alias_spill_stores_and_loads_across_heap_mem_but_guards_x17_and_fp() {
        // 1. Spill stores inside `no_alias_sp = 0..64` pair across general-pointer `ldr [x5]`:
        //    `str x9, [sp, #16]; ldr x10, [x5, #0]; str x10, [sp, #24]`
        //    -> sink `str x9` -> `ldr x10, [x5, #0]; stp x9, x10, [sp, #16]`.
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::new(5), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ret());
        a.peephole_sp_pair_with_no_alias(0..64);
        let words_a = collect_words(&a);
        assert_eq!(words_a.len(), 3, "ldr [x5] + stp [sp, #16] + ret");
        assert_eq!(
            words_a[1],
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::new(9),
                rt2: Gpr::new(10),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );

        // 2. Spill loads inside `no_alias_sp = 0..64` pair across general-pointer `str [x5]`:
        let mut b = Assembler::new();
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        b.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(6), Gpr::new(5), AddrMode::Scaled(0)));
        b.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
        b.emit(A64Inst::ret());
        b.peephole_sp_pair_with_no_alias(0..64);
        assert_eq!(collect_words(&b).len(), 3, "ldp [sp, #16] + str [x5] + ret");

        // 3. Slots OUTSIDE `no_alias_sp` (e.g., [sp, #80..96) with range 0..64) stay blocked.
        let mut c = Assembler::new();
        c.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(80)));
        c.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::new(5), AddrMode::Scaled(0)));
        c.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(88)));
        c.emit(A64Inst::ret());
        let before_c = collect_words(&c);
        c.peephole_sp_pair_with_no_alias(0..64);
        assert_eq!(collect_words(&c), before_c, "escaped slot must stay blocked across ldr [x5]");

        // 4. `x17` and `x29` bases are conservatively treated as potential stack bases even in range.
        for base in [Gpr::IP1, Gpr::FP] {
            let mut d = Assembler::new();
            d.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(16)));
            d.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), base, AddrMode::Scaled(0)));
            d.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(11), Gpr::SP, AddrMode::Scaled(24)));
            d.emit(A64Inst::ret());
            let before_d = collect_words(&d);
            d.peephole_sp_pair_with_no_alias(0..64);
            assert_eq!(collect_words(&d), before_d, "x17/x29 memory ops must not be reordered across");
        }
    }
}
