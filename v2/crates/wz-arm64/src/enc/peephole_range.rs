//! Post-regalloc AArch64 range-check, boolean-bit, and redundant-compare peepholes
//! discovered via `WHIZZLER_MINE_PEEPHOLES` harvesting on `bench/systems100`:
//!
//! 1. **Unsigned range-check & `ccmp` fusion:**
//!    - `cmp rX, #hi; cset rD, ls/lo; cmp rX, #lo; csel rD, rD, zr, hs/hi`
//!      (and lower-first order, when `rD != rX` and NZCV is dead after `csel`)
//!      → `sub rD, rX, #lo; cmp rD, #(hi - lo); cset rD, ls` (or `cmp rX, #hi; cset rD, ls`
//!      when `lo == 0`).
//!    - General `cset rD, c1; cmp/cmn rY, rhs; csel rD, rD, zr, c2` (when `rhs` fits in
//!      `ccmp`/`ccmn`, `rD` is not read by `cmp`, and NZCV is dead after `csel`)
//!      → `ccmp/ccmn rY, rhs, #nzcv_false(c2), c1; cset rD, c2`.
//! 2. **Redundant mask-`and` elision & conditional bit-set fusion:**
//!    - Drops provably redundant `and rD, rS, #mask` after `cset` (known `{0, 1}`) or
//!      `cset; lsl #k` (known `{0, 1 << k}`) whenever `mask` preserves the sole possible bit.
//!    - Fuses `cset rT, cond; lsl rT, rT, #k; orr rD, rSrc, rT` (when `rD == rT` or `rT` is
//!      dead) → `orr rT, rSrc, #(1 << k); csel rD, rT, rSrc, cond`.
//! 3. **Redundant identical `cmp`/`cmn`/`tst` elimination:**
//!    - Drops a second identical `cmp`/`cmn`/`tst` within a short straight-line window when
//!      no intervening instruction writes NZCV or modifies any source operand.

use super::asm::{
    Assembler, BranchKind, Item, RegEffect, drain_anchors_to, flags_dead_at, reg_dead_at,
    word_gpr_effect,
};
use super::bitmask::{BitmaskImm, decode_bitmask};
use super::encode::encode;
use super::inst::{A64Inst, AddSubOp, CcmpRhs, CondCmpOp, CondSelOp, LogicImmOp};
use super::regs::{Cond, Gpr, Size};

const MAX_DUP_CMP_GAP: usize = 5;

/// Decodes `cset rD, cond` (`csinc rD, zr, zr, !cond`) -> `(size, rd, cond)`.
#[inline]
fn decode_cset_sized(w: u32) -> Option<(Size, usize, Cond)> {
    if (w & 0x7FFF_0FE0) != 0x1A9F_07E0 {
        return None;
    }
    let rd = (w & 31) as usize;
    let inv = ((w >> 12) & 15) as u8;
    if rd >= 31 || inv >= 14 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    Some((size, rd, Cond::from_bits(inv ^ 1)))
}

/// Follows `B`/`BCond`/`Cbz`/`Tbz` with a shared step budget to prove `r` is overwritten
/// along every outgoing path (e.g. across a trailing `cbnz` after `repeat_short_tests`).
fn reg_dead_cfg(
    items: &[Item],
    targets: &[Option<usize>],
    mut i: usize,
    r: usize,
    budget: &mut usize,
) -> bool {
    while *budget > 0 && i < items.len() {
        *budget -= 1;
        match items[i] {
            Item::Bind(_) => {}
            Item::Word(w) => match word_gpr_effect(w, r) {
                RegEffect::Kill => return true,
                RegEffect::None => {}
                _ => return false,
            },
            Item::Branch { kind, target } => {
                let Some(dest) = targets.get(target.index() as usize).copied().flatten() else {
                    return false;
                };
                match kind {
                    BranchKind::B => {
                        i = dest;
                        continue;
                    }
                    BranchKind::BCond(_) => {}
                    BranchKind::Cbz { rt, .. } | BranchKind::Tbz { rt, .. }
                        if rt.index() as usize != r => {}
                    _ => return false,
                }
                if !reg_dead_cfg(items, targets, dest, r, budget) {
                    return false;
                }
            }
            _ => return false,
        }
        i += 1;
    }
    false
}

fn reg_dead_here_or_cfg(
    items: &[Item],
    label_targets: &mut Option<Vec<Option<usize>>>,
    start: usize,
    r: usize,
) -> bool {
    if reg_dead_at(items, start, r, 16) {
        return true;
    }
    let targets = label_targets.get_or_insert_with(|| {
        let mut max_lbl = 0usize;
        for item in items {
            if let Item::Bind(l) = *item {
                max_lbl = max_lbl.max(l.index() as usize + 1);
            }
        }
        let mut t = vec![None; max_lbl];
        for (idx, item) in items.iter().enumerate() {
            if let Item::Bind(l) = *item {
                t[l.index() as usize] = Some(idx);
            }
        }
        t
    });
    let mut budget = 24usize;
    reg_dead_cfg(items, targets, start, r, &mut budget)
}

/// Decodes `sxtw xD, wN` (`sbfm xD, xN, #0, #31`, `rD < 31`, `rN < 31`) -> `(rd, rn)`.
#[inline]
fn decode_sxtw(w: u32) -> Option<(usize, usize)> {
    if (w & 0xFFFF_FC00) != 0x9340_7C00 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    (rd < 31 && rn < 31).then_some((rd, rn))
}

/// Decodes `movz rD, #0` or `mov rD, zr` (`rD < 31`) -> `rd`.
#[inline]
fn decode_zero_init(w: u32) -> Option<usize> {
    if (w & 0x7F9F_FFE0) == 0x5280_0000 || (w & 0x7FFF_FFE0) == 0x2A1F_03E0 {
        let rd = (w & 31) as usize;
        return (rd < 31).then_some(rd);
    }
    None
}

/// Decodes `mov rD, rSrc` (`orr rD, zr, rSrc`, `rD < 31`, `rSrc < 31`) -> `(size, rd, rsrc)`.
#[inline]
fn decode_mov_reg(w: u32) -> Option<(Size, usize, usize)> {
    if (w & 0x7FE0_FFE0) != 0x2A00_03E0 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    if rd >= 31 || rm >= 31 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    Some((size, rd, rm))
}

/// Decodes `csinv wD, wN, wzr, cond` (`rD < 31`, `rN < 31`, `cond < 14`) -> `(rd, rn, cond)`.
#[inline]
fn decode_csinv_w_zr(w: u32) -> Option<(usize, usize, Cond)> {
    if (w & 0xFFFF_0C00) != 0x5A9F_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let cond = ((w >> 12) & 15) as u8;
    (rd < 31 && rn < 31 && cond < 14).then(|| (rd, rn, Cond::from_bits(cond)))
}

/// Decodes `csel rD, rT, rF, eq/ne` (`rD < 31`) -> `(size, rd, reg_if_eq, reg_if_ne)`.
/// Register 31 denotes `ZR`.
#[inline]
fn decode_csel_eq_ne(w: u32) -> Option<(Size, usize, usize, usize)> {
    if (w & 0x7FE0_0C00) != 0x1A80_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    let cond = ((w >> 12) & 15) as u8;
    if rd >= 31 || (cond != 0 && cond != 1) {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    if cond == 0 {
        Some((size, rd, rn, rm))
    } else {
        Some((size, rd, rm, rn))
    }
}

/// Returns `true` iff `w` is a `cmp` (`subs zr, ...`) instruction, which guarantees
/// `Z=1 => C=1` and `Z=1 => (N == V)`.
#[inline]
fn is_subs_cmp(w: u32) -> bool {
    (w & 0x7F80_001F) == 0x7100_001F
        || (w & 0x7F20_001F) == 0x6B00_001F
        || (w & 0x7FE0_001F) == 0x6B20_001F
}

/// Decodes a 32-bit non-flag-setting `add`/`sub` (shifted register or non-SP immediate)
/// that can be upgraded to `adds`/`subs` by setting bit 29 -> `rd`.
#[inline]
fn decode_upgradeable_add_sub_w(w: u32) -> Option<usize> {
    if (w & 0xBF20_0000) == 0x0B00_0000 {
        let rd = (w & 31) as usize;
        return (rd < 31).then_some(rd);
    }
    if (w & 0xBF80_0000) == 0x1100_0000 {
        let rd = (w & 31) as usize;
        let rn = ((w >> 5) & 31) as usize;
        return (rd < 31 && rn < 31).then_some(rd);
    }
    None
}

/// Decodes `cmp rN, #imm` (`subs zr, rN, #imm12[, lsl #12]`, `rN < 31`) -> `(size, rn, imm)`.
#[inline]
fn decode_cmp_imm(w: u32) -> Option<(Size, usize, u32)> {
    if (w & 0x7F80_001F) != 0x7100_001F {
        return None;
    }
    let rn = ((w >> 5) & 31) as usize;
    if rn >= 31 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    let sh = (w >> 22) & 1;
    let imm12 = (w >> 10) & 0xFFF;
    Some((size, rn, if sh != 0 { imm12 << 12 } else { imm12 }))
}

/// Decodes `cmp`/`cmn` with either an unshifted register (`rM < 31`) or an immediate `0..=31`
/// directly encodable as a `ccmp`/`ccmn` instruction.
#[inline]
fn decode_ccmp_compatible_cmp(w: u32) -> Option<(CondCmpOp, Size, usize, CcmpRhs, Option<usize>)> {
    // Immediate form: `adds/subs zr, rN, #imm12` with `sh == 0` and `imm12 <= 31`.
    if (w & 0x3FC0_001F) == 0x3100_001F {
        let rn = ((w >> 5) & 31) as usize;
        let imm12 = (w >> 10) & 0xFFF;
        if rn < 31 && imm12 <= 31 {
            let size = if (w >> 31) != 0 { Size::X } else { Size::W };
            let op = if ((w >> 30) & 1) != 0 {
                CondCmpOp::Ccmp
            } else {
                CondCmpOp::Ccmn
            };
            return Some((op, size, rn, CcmpRhs::Imm(imm12 as u8), None));
        }
    }
    // Unshifted register form: `adds/subs zr, rN, rM` (`shift == 0`, `imm6 == 0`).
    if (w & 0x3FE0_FC1F) == 0x2B00_001F {
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        if rn < 31 && rm < 31 {
            let size = if (w >> 31) != 0 { Size::X } else { Size::W };
            let op = if ((w >> 30) & 1) != 0 {
                CondCmpOp::Ccmp
            } else {
                CondCmpOp::Ccmn
            };
            return Some((op, size, rn, CcmpRhs::Reg(Gpr::new(rm as u8)), Some(rm)));
        }
    }
    None
}

/// Decodes `csel rD, rD, zr, cond` or `csel rD, zr, rD, !cond` -> `(size, rd, effective_cond)`.
///
/// The returned `effective_cond` is the condition under which `rD` keeps its prior value
/// (otherwise `rD` becomes `0`).
#[inline]
fn decode_csel_keep_or_zero(w: u32) -> Option<(Size, usize, Cond)> {
    // CSEL: sf | 00 | 11010100 | rm | cond | 00 | rn | rd
    if (w & 0x7FE0_0C00) != 0x1A80_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    let cond = ((w >> 12) & 15) as u8;
    if rd >= 31 || cond >= 14 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    if rn == rd && rm == 31 {
        Some((size, rd, Cond::from_bits(cond)))
    } else if rn == 31 && rm == rd {
        Some((size, rd, Cond::from_bits(cond ^ 1)))
    } else {
        None
    }
}

/// Decodes `lsl rD, rN, #k` (`ubfm` alias with `0 < k < width`) -> `(size, rd, rn, k)`.
#[inline]
fn decode_lsl_imm(w: u32) -> Option<(Size, usize, usize, u8)> {
    // UBFM: sf | 10 | 100110 | N | immr | imms | rn | rd
    if (w & 0x7F80_0000) != 0x5300_0000 {
        return None;
    }
    let sf = (w >> 31) & 1;
    let n_bit = (w >> 22) & 1;
    if sf != n_bit {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    if rd >= 31 || rn >= 31 {
        return None;
    }
    let immr = ((w >> 16) & 63) as u8;
    let imms = ((w >> 10) & 63) as u8;
    let width = if sf != 0 { 64u8 } else { 32u8 };
    if immr == 0 || imms + 1 != immr || immr >= width {
        return None;
    }
    let k = width - immr;
    let size = if sf != 0 { Size::X } else { Size::W };
    Some((size, rd, rn, k))
}

/// Decodes non-flag-setting `and rD, rN, #bitmask` (`rD < 31`, `rN < 31`) -> `(size, rd, rn, mask)`.
#[inline]
fn decode_and_imm_mask(w: u32) -> Option<(Size, usize, usize, u64)> {
    // AND (immediate): sf | 00 | 100100 | N | immr | imms | rn | rd
    if (w & 0x7F80_0000) != 0x1200_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    if rd >= 31 || rn >= 31 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    let n = ((w >> 22) & 1) as u8;
    let immr = ((w >> 16) & 63) as u8;
    let imms = ((w >> 10) & 63) as u8;
    let mask = decode_bitmask(n, immr, imms, size)?;
    Some((size, rd, rn, mask))
}

/// Decodes unshifted register `orr rD, rN, rM` (`rD < 31`, `rN < 31`, `rM < 31`) -> `(size, rd, rn, rm)`.
#[inline]
fn decode_orr_reg_unshifted(w: u32) -> Option<(Size, usize, usize, usize)> {
    // ORR (shifted reg, shift=0, N=0, imm6=0): sf | 01 | 01010 | 00 | 0 | rm | 000000 | rn | rd
    if (w & 0x7FE0_FC00) != 0x2A00_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    if rd >= 31 || rn >= 31 || rm >= 31 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    Some((size, rd, rn, rm))
}

/// Decodes any pure flag-only compare (`cmp`/`cmn` imm/reg/ext or `tst` imm/reg) whose GPR
/// inputs are `< 31` -> `(rn, Option<rm>)`.
#[inline]
fn decode_flag_only_cmp(w: u32) -> Option<(usize, Option<usize>)> {
    // `cmp`/`cmn` immediate: `adds`/`subs` zr, rN, #imm
    if (w & 0x3F80_001F) == 0x3100_001F {
        let rn = ((w >> 5) & 31) as usize;
        return (rn < 31).then_some((rn, None));
    }
    // `cmp`/`cmn` shifted reg: `adds`/`subs` zr, rN, rM[, shift #imm6]
    if (w & 0x3F20_001F) == 0x2B00_001F {
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        return (rn < 31 && rm < 31).then_some((rn, Some(rm)));
    }
    // `cmp`/`cmn` extended reg: `adds`/`subs` zr, rN, rM, ext
    if (w & 0x3FE0_001F) == 0x2B20_001F {
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        return (rn < 31 && rm < 31).then_some((rn, Some(rm)));
    }
    // `tst` immediate: `ands` zr, rN, #bitmask
    if (w & 0x7F80_001F) == 0x7200_001F {
        let rn = ((w >> 5) & 31) as usize;
        return (rn < 31).then_some((rn, None));
    }
    // `tst` shifted reg: `ands` zr, rN, rM[, shift #imm6]
    if (w & 0x7F20_001F) == 0x6A00_001F {
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        return (rn < 31 && rm < 31).then_some((rn, Some(rm)));
    }
    None
}

/// Fail-closed check: returns `true` only when `w` is provably guaranteed NOT to modify PSTATE.NZCV.
#[inline]
fn word_preserves_nzcv(w: u32) -> bool {
    // NOP
    if w == 0xD503_201F {
        return true;
    }
    // Non-S Add/Sub immediate (`add`/`sub`)
    if (w & 0x3F80_0000) == 0x1100_0000 {
        return true;
    }
    // Non-S Logical immediate (`and`/`orr`/`eor`)
    if (w & 0x1F80_0000) == 0x1200_0000 && ((w >> 29) & 3) != 3 {
        return true;
    }
    // Move wide (`movn`/`movz`/`movk`)
    if (w & 0x1F80_0000) == 0x1280_0000 {
        return true;
    }
    // Bitfield (`sbfm`/`bfm`/`ubfm`) & Extract (`extr`)
    if (w & 0x1F00_0000) == 0x1300_0000 {
        return true;
    }
    // Non-S Logical shifted register (`and`/`bic`/`orr`/`orn`/`eor`/`eon`)
    if (w & 0x1F00_0000) == 0x0A00_0000 && ((w >> 29) & 3) != 3 {
        return true;
    }
    // Non-S Add/Sub shifted or extended register
    if (w & 0x3F20_0000) == 0x0B00_0000 || (w & 0x3FE0_0000) == 0x0B20_0000 {
        return true;
    }
    // Conditional select (`csel`/`csinc`/`csinv`/`csneg`, including `cset`)
    if (w & 0x1FE0_0800) == 0x1A80_0000 {
        return true;
    }
    // Data-processing 1/2/3-source (non-flag-setting: `udiv`/`lslv`/`rbit`/`clz`/`rev`/`madd`/`mul`)
    if (w & 0x1FE0_0000) == 0x1AC0_0000 || (w & 0x1F00_0000) == 0x1B00_0000 {
        return true;
    }
    // Loads/stores (unsigned offset, register offset, unscaled/pre/post, pair)
    if (w & 0x3B00_0000) == 0x3900_0000
        || (w & 0x3B20_0000) == 0x3800_0000
        || (w & 0x3A00_0000) == 0x2800_0000
    {
        return true;
    }
    false
}

/// Encodes an `AddSubImm` value `v` into `(imm12, lsl12)` if representable.
#[inline]
fn encode_addsub_imm(v: u32) -> Option<(u16, bool)> {
    if v <= 0xFFF {
        Some((v as u16, false))
    } else if (v & 0xFFF) == 0 && (v >> 12) <= 0xFFF {
        Some(((v >> 12) as u16, true))
    } else {
        None
    }
}

/// Interprets `(cond, imm)` as either an unsigned lower bound `x >= lo` or upper bound `x <= hi`.
#[derive(Clone, Copy)]
enum UBound {
    Lower(u32),
    Upper(u32),
}

#[inline]
fn classify_unsigned_bound(cond: Cond, imm: u32) -> Option<UBound> {
    match cond {
        Cond::Hs => Some(UBound::Lower(imm)),
        Cond::Hi => imm.checked_add(1).map(UBound::Lower),
        Cond::Ls => Some(UBound::Upper(imm)),
        Cond::Lo => imm.checked_sub(1).map(UBound::Upper),
        _ => None,
    }
}

/// Returns a 4-bit NZCV value (`N=8, Z=4, C=2, V=1`) that evaluates `cond` to `false`.
#[inline]
const fn nzcv_false_for(cond: Cond) -> u8 {
    match cond {
        Cond::Eq => 0b0000, // Z == 1 -> false when Z=0
        Cond::Ne => 0b0100, // Z == 0 -> false when Z=1
        Cond::Hs => 0b0000, // C == 1 -> false when C=0
        Cond::Lo => 0b0010, // C == 0 -> false when C=1
        Cond::Mi => 0b0000, // N == 1 -> false when N=0
        Cond::Pl => 0b1000, // N == 0 -> false when N=1
        Cond::Vs => 0b0000, // V == 1 -> false when V=0
        Cond::Vc => 0b0001, // V == 0 -> false when V=1
        Cond::Hi => 0b0000, // C==1 && Z==0 -> false when C=0
        Cond::Ls => 0b0010, // !(C==1 && Z==0) -> false when C=1, Z=0
        Cond::Ge => 0b1000, // N == V -> false when N=1, V=0
        Cond::Lt => 0b0000, // N != V -> false when N=0, V=0
        Cond::Gt => 0b0100, // Z==0 && N==V -> false when Z=1
        Cond::Le => 0b0000, // !(Z==0 && N==V) -> false when Z=0, N=0, V=0
        Cond::Al | Cond::Nv => 0b0000,
    }
}

impl Assembler {
    /// Runs mined post-regalloc range-check, boolean-bit, and duplicate-compare peepholes
    /// with a zero-allocation fast exit when no candidate exists.
    pub fn peephole_range_and_cmp(&mut self) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let mut has_candidate = false;
        for item in &self.items {
            if let Item::Word(w) = *item
                && (decode_cset_sized(w).is_some() || decode_flag_only_cmp(w).is_some())
            {
                has_candidate = true;
                break;
            }
        }
        if !has_candidate {
            return;
        }

        // Phase 1: In-place rewrites (`None` marks deleted slots compacted at the end).
        let mut keep = vec![true; n];
        let mut modified = false;

        // Pass 1A: Redundant identical `cmp`/`cmn`/`tst` elimination.
        for i in 0..n {
            if !keep[i] {
                continue;
            }
            let Item::Word(w_cmp) = self.items[i] else {
                continue;
            };
            let Some((rn, rm_opt)) = decode_flag_only_cmp(w_cmp) else {
                continue;
            };
            let limit = (i + 1 + MAX_DUP_CMP_GAP).min(n);
            for j in (i + 1)..limit {
                if !keep[j] {
                    continue;
                }
                let Item::Word(wj) = self.items[j] else {
                    break;
                };
                if wj == w_cmp {
                    keep[j] = false;
                    modified = true;
                    continue;
                }
                if !word_preserves_nzcv(wj) {
                    break;
                }
                let rn_ok = matches!(word_gpr_effect(wj, rn), RegEffect::None | RegEffect::Read);
                let rm_ok = rm_opt.is_none_or(|rm| {
                    matches!(word_gpr_effect(wj, rm), RegEffect::None | RegEffect::Read)
                });
                if !rn_ok || !rm_ok {
                    break;
                }
            }
        }

        // Compact after Pass 1A so Pass 1B/1C see contiguous live items for exact liveness.
        if modified {
            self.compact_kept(&keep);
            keep.clear();
            keep.resize(self.items.len(), true);
            modified = false;
        }

        // Pass 1B: Unsigned range-check (`sub + cmp + cset`) & general `ccmp` fusion.
        let n = self.items.len();
        let mut i = 0usize;
        while i < n {
            // Pattern A: `cmp rX, #imm1; cset rD, c1; cmp rX, #imm2; csel rD, rD/zr, zr/rD, c2`
            if i + 3 < n
                && keep[i]
                && keep[i + 1]
                && keep[i + 2]
                && keep[i + 3]
                && let (
                    Item::Word(w0),
                    Item::Word(w1),
                    Item::Word(w2),
                    Item::Word(w3),
                ) = (&self.items[i], &self.items[i + 1], &self.items[i + 2], &self.items[i + 3])
                && let Some((sz_cmp1, rx1, imm1)) = decode_cmp_imm(*w0)
                && let Some((_sz_cset, rd1, c1)) = decode_cset_sized(*w1)
                && let Some((sz_cmp2, rx2, imm2)) = decode_cmp_imm(*w2)
                && let Some((sz_csel, rd2, c2)) = decode_csel_keep_or_zero(*w3)
                && sz_cmp1 == sz_cmp2
                && rx1 == rx2
                && rd1 == rd2
                && rd1 != rx1
                && flags_dead_at(&self.items, i + 4, 16)
                && let (Some(b1), Some(b2)) = (
                    classify_unsigned_bound(c1, imm1),
                    classify_unsigned_bound(c2, imm2),
                )
            {
                let bounds = match (b1, b2) {
                    (UBound::Lower(lo), UBound::Upper(hi))
                    | (UBound::Upper(hi), UBound::Lower(lo))
                        if lo <= hi =>
                    {
                        Some((lo, hi))
                    }
                    _ => None,
                };
                if let Some((lo, hi)) = bounds {
                    let rd_g = Gpr::new(rd1 as u8);
                    let rx_g = Gpr::new(rx1 as u8);
                    if lo == 0 {
                        if let Some((hi12, hi_lsl)) = encode_addsub_imm(hi) {
                            self.items[i] = Item::Word(encode(&A64Inst::AddSubImm {
                                op: AddSubOp::Subs,
                                size: sz_cmp1,
                                rd: Gpr::ZR,
                                rn: rx_g,
                                imm12: hi12,
                                lsl12: hi_lsl,
                            }));
                            self.items[i + 1] =
                                Item::Word(encode(&A64Inst::cset(sz_csel, rd_g, Cond::Ls)));
                            keep[i + 2] = false;
                            keep[i + 3] = false;
                            modified = true;
                            i += 4;
                            continue;
                        }
                    } else {
                        let span = hi - lo;
                        if let (Some((lo12, lo_lsl)), Some((sp12, sp_lsl))) =
                            (encode_addsub_imm(lo), encode_addsub_imm(span))
                        {
                            self.items[i] = Item::Word(encode(&A64Inst::AddSubImm {
                                op: AddSubOp::Sub,
                                size: sz_cmp1,
                                rd: rd_g,
                                rn: rx_g,
                                imm12: lo12,
                                lsl12: lo_lsl,
                            }));
                            self.items[i + 1] = Item::Word(encode(&A64Inst::AddSubImm {
                                op: AddSubOp::Subs,
                                size: sz_cmp1,
                                rd: Gpr::ZR,
                                rn: rd_g,
                                imm12: sp12,
                                lsl12: sp_lsl,
                            }));
                            self.items[i + 2] =
                                Item::Word(encode(&A64Inst::cset(sz_csel, rd_g, Cond::Ls)));
                            keep[i + 3] = false;
                            modified = true;
                            i += 4;
                            continue;
                        }
                    }
                }
            }

            // Pattern B: General `cset rD, c1; cmp/cmn rY, rhs; csel rD, rD/zr, zr/rD, c2`
            // -> `ccmp/ccmn rY, rhs, #nzcv_false(c2), c1; cset rD, c2`.
            if i + 2 < n
                && keep[i]
                && keep[i + 1]
                && keep[i + 2]
                && let (Item::Word(w0), Item::Word(w1), Item::Word(w2)) =
                    (&self.items[i], &self.items[i + 1], &self.items[i + 2])
                && let Some((_sz_cset, rd1, c1)) = decode_cset_sized(*w0)
                && let Some((cc_op, sz_cmp, ry, rhs, rm_opt)) = decode_ccmp_compatible_cmp(*w1)
                && let Some((sz_csel, rd2, c2)) = decode_csel_keep_or_zero(*w2)
                && rd1 == rd2
                && ry != rd1
                && rm_opt != Some(rd1)
                && flags_dead_at(&self.items, i + 3, 16)
            {
                let ccmp = A64Inst::CondCompare {
                    op: cc_op,
                    size: sz_cmp,
                    rn: Gpr::new(ry as u8),
                    rhs,
                    nzcv: nzcv_false_for(c2),
                    cond: c1,
                };
                self.items[i] = Item::Word(encode(&ccmp));
                self.items[i + 1] =
                    Item::Word(encode(&A64Inst::cset(sz_csel, Gpr::new(rd1 as u8), c2)));
                keep[i + 2] = false;
                modified = true;
                i += 3;
                continue;
            }
            i += 1;
        }

        if modified {
            self.compact_kept(&keep);
            keep.clear();
            keep.resize(self.items.len(), true);
            modified = false;
        }

        // Pass 1C: Dead mask-`and` elision after `cset` / `cset; lsl #k`, and
        // `cset rT, cond; lsl rT, rT, #k; orr rD, rSrc, rT` -> `orr rT, rSrc, #(1<<k); csel`.
        let n = self.items.len();
        let mut i = 0usize;
        while i < n {
            if !keep[i] {
                i += 1;
                continue;
            }
            let Item::Word(w0) = self.items[i] else {
                i += 1;
                continue;
            };
            let Some((sz_cset, rt, cond)) = decode_cset_sized(w0) else {
                i += 1;
                continue;
            };

            // 1C-i: `cset rT, cond; and rD, rT, #mask` (with `(mask & 1) != 0`).
            if i + 1 < n
                && keep[i + 1]
                && let Item::Word(w1) = self.items[i + 1]
                && let Some((sz_and, rd, rn, mask)) = decode_and_imm_mask(w1)
                && rn == rt
                && (mask & 1) != 0
                && (rd == rt || reg_dead_at(&self.items, i + 2, rt, 16))
            {
                self.items[i] = Item::Word(encode(&A64Inst::cset(sz_and, Gpr::new(rd as u8), cond)));
                keep[i + 1] = false;
                modified = true;
                i += 2;
                continue;
            }

            // 1C-ii: `cset rT, cond; lsl rS, rT, #k; ...`
            if i + 1 < n
                && keep[i + 1]
                && let Item::Word(w1) = self.items[i + 1]
                && let Some((sz_lsl, rs, rn_lsl, k)) = decode_lsl_imm(w1)
                && rn_lsl == rt
                && k < 64
            {
                let bit_val = 1u64 << k;
                // Check redundant trailing `and rD, rS, #mask`.
                let mut next_idx = i + 2;
                let mut cur_reg = rs;
                if next_idx < n
                    && keep[next_idx]
                    && let Item::Word(w2) = self.items[next_idx]
                    && let Some((sz_and, rd_and, rn_and, mask)) = decode_and_imm_mask(w2)
                    && rn_and == rs
                    && (sz_and == Size::X || k < 32)
                    && (mask & bit_val) != 0
                    && (rd_and == rs || reg_dead_at(&self.items, next_idx + 1, rs, 16))
                {
                    if rd_and != rs {
                        let new_lsl = A64Inst::lsl_imm(
                            if sz_and == Size::W { Size::W } else { sz_lsl },
                            Gpr::new(rd_and as u8),
                            Gpr::new(rt as u8),
                            k,
                        );
                        self.items[i + 1] = Item::Word(encode(&new_lsl));
                        cur_reg = rd_and;
                    }
                    keep[next_idx] = false;
                    modified = true;
                    next_idx += 1;
                }

                // Check `orr rD, rSrc, cur_reg` (or commuted) right after -> `orr #bit; csel`.
                if next_idx < n
                    && keep[next_idx]
                    && rs == rt
                    && cur_reg == rt
                    && let Item::Word(w_orr) = self.items[next_idx]
                    && let Some((sz_orr, rd_orr, rn_orr, rm_orr)) = decode_orr_reg_unshifted(w_orr)
                    && (sz_orr == Size::X || k < 32)
                    && (sz_lsl == Size::X || k < 32)
                {
                    let src_opt = if rn_orr == rt && rm_orr != rt {
                        Some(rm_orr)
                    } else if rm_orr == rt && rn_orr != rt {
                        Some(rn_orr)
                    } else {
                        None
                    };
                    if let Some(r_src) = src_opt
                        && (rd_orr == rt || reg_dead_at(&self.items, next_idx + 1, rt, 16))
                        && let Some(bm) = BitmaskImm::new(bit_val, sz_orr)
                    {
                        let rt_g = Gpr::new(rt as u8);
                        let src_g = Gpr::new(r_src as u8);
                        let dst_g = Gpr::new(rd_orr as u8);
                        let _ = sz_cset;
                        self.items[i] = Item::Word(encode(&A64Inst::LogicalImm {
                            op: LogicImmOp::Orr,
                            size: sz_orr,
                            rd: rt_g,
                            rn: src_g,
                            imm: bm,
                        }));
                        self.items[i + 1] = Item::Word(encode(&A64Inst::CondSelect {
                            op: CondSelOp::Csel,
                            size: sz_orr,
                            rd: dst_g,
                            rn: rt_g,
                            rm: src_g,
                            cond,
                        }));
                        keep[next_idx] = false;
                        modified = true;
                        i = next_idx + 1;
                        continue;
                    }
                }
            }
            i += 1;
        }

        if modified {
            self.compact_kept(&keep);
        }
        self.peephole_sxtw_zero_select();
    }

    /// Eliminates redundant `sxtw + cmp #0 + csel` ordering-join sequences exposed by
    /// `MemcmpInlinePass` and `repeat_short_tests_with_cfg`:
    ///
    /// 1. `movz rW, #0; sxtw xT, wW; cmp wW, #0; csel rD, rAlt, xT, eq` -> `mov rD, rAlt`
    ///    (or 0 words when `rD == rAlt` at 64-bit width), plus forwarding `mov rD, rSrc; cmp rD, #imm`
    ///    into `cmp rSrc, #imm` when `rD` is dead afterward.
    /// 2. `cmp ...; cset wR, hi/gt; csinv wR, wR, wzr, hs/ge; sxtw xT, wR; cmp wR, #0; csel xD, xAlt, xT, eq`
    ///    -> `cset xT, hi/gt; csinv xT, xT, xzr, hs/ge; csel xD, xAlt, xT, eq`.
    /// 3. `sub/add wR, ...; sxtw xT, wR; cmp wR, #0; csel rD, rA, rB, eq/ne`
    ///    -> `subs/adds wR, ...; sxtw xT, wR; csel rD, rA, rB, eq/ne`.
    pub(crate) fn peephole_sxtw_zero_select(&mut self) {
        let n = self.items.len();
        if n < 4 {
            return;
        }
        let mut has_sxtw = false;
        for item in &self.items {
            if let Item::Word(w) = *item
                && decode_sxtw(w).is_some()
            {
                has_sxtw = true;
                break;
            }
        }
        if !has_sxtw {
            return;
        }

        let mut keep = vec![true; n];
        let mut modified = false;
        let mut label_targets: Option<Vec<Option<usize>>> = None;
        let mut i = 0usize;
        while i < n {
            // Pattern 1: `movz rW, #0; sxtw xT, wW; cmp wW, #0; csel rD, rEq, rNe, eq/ne`
            if i + 3 < n
                && keep[i]
                && keep[i + 1]
                && keep[i + 2]
                && keep[i + 3]
                && let (
                    Item::Word(w0),
                    Item::Word(w1),
                    Item::Word(w2),
                    Item::Word(w3),
                ) = (&self.items[i], &self.items[i + 1], &self.items[i + 2], &self.items[i + 3])
                && let Some(rw) = decode_zero_init(*w0)
                && let Some((rt, rn_sx)) = decode_sxtw(*w1)
                && let Some((_sz_cmp, rn_cmp, imm_cmp)) = decode_cmp_imm(*w2)
                && let Some((sz_sel, rd, r_eq, _r_ne)) = decode_csel_eq_ne(*w3)
                && rn_sx == rw
                && rn_cmp == rw
                && imm_cmp == 0
                && rt != rw
                && (rw == rd || reg_dead_here_or_cfg(&self.items, &mut label_targets, i + 4, rw))
                && (rt == rd || reg_dead_here_or_cfg(&self.items, &mut label_targets, i + 4, rt))
                && flags_dead_at(&self.items, i + 4, 16)
            {
                let src_g = if r_eq == 31 { Gpr::ZR } else { Gpr::new(r_eq as u8) };
                if sz_sel == Size::X && rd == r_eq {
                    keep[i] = false;
                    keep[i + 1] = false;
                    keep[i + 2] = false;
                    keep[i + 3] = false;
                } else {
                    self.items[i] = Item::Word(encode(&A64Inst::mov(sz_sel, Gpr::new(rd as u8), src_g)));
                    keep[i + 1] = false;
                    keep[i + 2] = false;
                    keep[i + 3] = false;
                }
                modified = true;
                i += 4;
                continue;
            }

            // Pattern 2: `cmp; cset wR, hi/gt; csinv wR, wR, wzr, hs/ge; sxtw xT, wR; cmp wR, #0; csel xD, xAlt, xT, eq/ne`
            if i > 0
                && i + 4 < n
                && keep[i - 1]
                && keep[i]
                && keep[i + 1]
                && keep[i + 2]
                && keep[i + 3]
                && keep[i + 4]
                && let Item::Word(w_prev) = self.items[i - 1]
                && is_subs_cmp(w_prev)
                && let (
                    Item::Word(w0),
                    Item::Word(w1),
                    Item::Word(w2),
                    Item::Word(w3),
                    Item::Word(w4),
                ) = (
                    &self.items[i],
                    &self.items[i + 1],
                    &self.items[i + 2],
                    &self.items[i + 3],
                    &self.items[i + 4],
                )
                && let Some((Size::W, rr, c_gt)) = decode_cset_sized(*w0)
                && let Some((rr1, rn1, c_ge)) = decode_csinv_w_zr(*w1)
                && let Some((rt, rn_sx)) = decode_sxtw(*w2)
                && let Some((Size::W, rn_cmp, 0)) = decode_cmp_imm(*w3)
                && let Some((Size::X, rd, r_alt, r_ne)) = decode_csel_eq_ne(*w4)
                && matches!((c_gt, c_ge), (Cond::Hi, Cond::Hs) | (Cond::Gt, Cond::Ge))
                && rr1 == rr
                && rn1 == rr
                && rn_sx == rr
                && rn_cmp == rr
                && r_ne == rt
                && rt != rr
                && r_alt != rt
                && r_alt != rr
                && (rr == rd || reg_dead_here_or_cfg(&self.items, &mut label_targets, i + 5, rr))
                && flags_dead_at(&self.items, i + 5, 16)
            {
                let w4_val = *w4;
                let rt_g = Gpr::new(rt as u8);
                self.items[i] = Item::Word(encode(&A64Inst::cset(Size::X, rt_g, c_gt)));
                self.items[i + 1] = Item::Word(encode(&A64Inst::CondSelect {
                    op: CondSelOp::Csinv,
                    size: Size::X,
                    rd: rt_g,
                    rn: rt_g,
                    rm: Gpr::ZR,
                    cond: c_ge,
                }));
                self.items[i + 2] = Item::Word(w4_val);
                keep[i + 3] = false;
                keep[i + 4] = false;
                modified = true;
                i += 5;
                continue;
            }

            // Pattern 3: `sub/add wR, ...; sxtw xT, wR; cmp wR, #0; csel rD, rA, rB, eq/ne`
            if i + 3 < n
                && keep[i]
                && keep[i + 1]
                && keep[i + 2]
                && keep[i + 3]
                && let (
                    Item::Word(w0),
                    Item::Word(w1),
                    Item::Word(w2),
                    Item::Word(w3),
                ) = (&self.items[i], &self.items[i + 1], &self.items[i + 2], &self.items[i + 3])
                && let Some(rr) = decode_upgradeable_add_sub_w(*w0)
                && let Some((_rt, rn_sx)) = decode_sxtw(*w1)
                && let Some((Size::W, rn_cmp, 0)) = decode_cmp_imm(*w2)
                && decode_csel_eq_ne(*w3).is_some()
                && rn_sx == rr
                && rn_cmp == rr
                && flags_dead_at(&self.items, i + 4, 16)
            {
                let w0_val = *w0;
                self.items[i] = Item::Word(w0_val | (1 << 29));
                keep[i + 2] = false;
                modified = true;
                i += 4;
                continue;
            }

            i += 1;
        }

        if modified {
            self.compact_kept(&keep);
        }

        // Follow-up: forward `mov rD, rSrc; cmp rD, #imm` -> `cmp rSrc, #imm` when `rD` is dead
        // (eliminates the `mov` left behind by Pattern 1 before `cmp x9, #0`).
        let n2 = self.items.len();
        if n2 >= 2 {
            let mut keep2 = vec![true; n2];
            let mut mod2 = false;
            let mut j = 0usize;
            while j + 1 < n2 {
                if let (Item::Word(w0), Item::Word(w1)) = (&self.items[j], &self.items[j + 1])
                    && let Some((sz_mov, rd, r_src)) = decode_mov_reg(*w0)
                    && let Some((sz_cmp, rn_cmp, _imm)) = decode_cmp_imm(*w1)
                    && sz_mov == sz_cmp
                    && rn_cmp == rd
                    && rd != r_src
                    && reg_dead_at(&self.items, j + 2, rd, 16)
                {
                    let new_cmp = (*w1 & !(31 << 5)) | ((r_src as u32) << 5);
                    self.items[j + 1] = Item::Word(new_cmp);
                    keep2[j] = false;
                    mod2 = true;
                    j += 2;
                    continue;
                }
                j += 1;
            }
            if mod2 {
                self.compact_kept(&keep2);
            }
        }
    }

    pub(super) fn compact_kept(&mut self, keep: &[bool]) {
        let n = self.items.len();
        let mut da_read = 0usize;
        let mut da_write = 0usize;
        let mut write_idx = 0usize;
        for (read_idx, &kept) in keep.iter().enumerate().take(n) {
            if !kept {
                continue;
            }
            drain_anchors_to(
                &mut self.debug_anchors,
                &mut da_read,
                &mut da_write,
                read_idx as u32,
                write_idx as u32,
            );
            if write_idx != read_idx {
                self.items.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            u32::MAX,
            write_idx as u32,
        );
        self.debug_anchors.truncate(da_write);
        self.items.truncate(write_idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::inst::{LogicOp, MovWideOp};

    fn eval_cond(cond: Cond, nzcv: u8) -> bool {
        let n = (nzcv >> 3) & 1 != 0;
        let z = (nzcv >> 2) & 1 != 0;
        let c = (nzcv >> 1) & 1 != 0;
        let v = (nzcv & 1) != 0;
        match cond {
            Cond::Eq => z,
            Cond::Ne => !z,
            Cond::Hs => c,
            Cond::Lo => !c,
            Cond::Mi => n,
            Cond::Pl => !n,
            Cond::Vs => v,
            Cond::Vc => !v,
            Cond::Hi => c && !z,
            Cond::Ls => !(c && !z),
            Cond::Ge => n == v,
            Cond::Lt => n != v,
            Cond::Gt => !z && (n == v),
            Cond::Le => z || (n != v),
            Cond::Al => true,
            Cond::Nv => false,
        }
    }

    fn words(a: Assembler) -> Vec<u32> {
        a.finish()
            .expect("assemble")
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn nzcv_false_for_evaluates_false_for_every_condition() {
        for raw in 0..14u8 {
            let cond = Cond::from_bits(raw);
            let flags = nzcv_false_for(cond);
            assert!(
                !eval_cond(cond, flags),
                "nzcv_false_for({cond:?}) = {flags:#06b} unexpectedly satisfied {cond:?}"
            );
        }
    }

    #[test]
    fn fuses_ascii_lowercase_seven_insns_into_four() {
        let (w0, w9, w2) = (Gpr::new(0), Gpr::new(9), Gpr::new(2));
        let mut a = Assembler::new();
        a.emit(A64Inst::cmp_imm(Size::W, w0, 0x5a));
        a.emit(A64Inst::cset(Size::W, w9, Cond::Ls));
        a.emit(A64Inst::cmp_imm(Size::W, w0, 0x41));
        a.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::W,
            rd: w9,
            rn: w9,
            rm: Gpr::ZR,
            cond: Cond::Hs,
        });
        a.emit(A64Inst::lsl_imm(Size::W, w9, w9, 5));
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, w9, w9, 0xff).unwrap());
        a.emit(A64Inst::logic(LogicOp::Orr, Size::W, w2, w0, w9));
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        // w9 is caller-saved scratch (dead at ret), so all three rewrites fire: 7 -> 4 insns.
        a.peephole_range_and_cmp();
        let out = words(a);
        // Expected: sub w9, w0, #0x41 ; cmp w9, #0x19 ; orr w9, w0, #0x20 ; csel w2, w9, w0, ls ; ret
        assert_eq!(out.len(), 5, "expected 7->4 instructions plus ret, got {}", out.len());
        assert_eq!(
            out[0],
            encode(&A64Inst::AddSubImm {
                op: AddSubOp::Sub,
                size: Size::W,
                rd: w9,
                rn: w0,
                imm12: 0x41,
                lsl12: false,
            })
        );
        assert_eq!(out[1], encode(&A64Inst::cmp_imm(Size::W, w9, 0x19)));
        assert_eq!(
            out[2],
            encode(&A64Inst::logic_imm(LogicImmOp::Orr, Size::W, w9, w0, 0x20).unwrap())
        );
        assert_eq!(
            out[3],
            encode(&A64Inst::CondSelect {
                op: CondSelOp::Csel,
                size: Size::W,
                rd: w2,
                rn: w9,
                rm: w0,
                cond: Cond::Ls,
            })
        );

        // When the temp is a live return register (w1 before ret), range+and still fold
        // (7 -> 5 insns) while `orr` fusion safely preserves w1's value.
        let w1 = Gpr::new(1);
        let mut live = Assembler::new();
        live.emit(A64Inst::cmp_imm(Size::W, w0, 0x5a));
        live.emit(A64Inst::cset(Size::W, w1, Cond::Ls));
        live.emit(A64Inst::cmp_imm(Size::W, w0, 0x41));
        live.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::W,
            rd: w1,
            rn: w1,
            rm: Gpr::ZR,
            cond: Cond::Hs,
        });
        live.emit(A64Inst::lsl_imm(Size::W, w1, w1, 5));
        live.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, w1, w1, 0xff).unwrap());
        live.emit(A64Inst::logic(LogicOp::Orr, Size::W, w2, w0, w1));
        live.emit(A64Inst::Ret { rn: Gpr::LR });
        live.peephole_range_and_cmp();
        assert_eq!(words(live).len(), 6, "live w1 must block orr->csel overwrite");
    }

    #[test]
    fn preserves_range_check_when_flags_are_still_live() {
        let (w0, w1, w2) = (Gpr::new(0), Gpr::new(1), Gpr::new(2));
        let mut a = Assembler::new();
        a.emit(A64Inst::cmp_imm(Size::W, w0, 0x5a));
        a.emit(A64Inst::cset(Size::W, w1, Cond::Ls));
        a.emit(A64Inst::cmp_imm(Size::W, w0, 0x41));
        a.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::W,
            rd: w1,
            rn: w1,
            rm: Gpr::ZR,
            cond: Cond::Hs,
        });
        // Consumes NZCV from `cmp w0, #0x41`!
        a.emit(A64Inst::cset(Size::W, w2, Cond::Eq));
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        a.peephole_range_and_cmp();
        let out = words(a);
        assert_eq!(out.len(), 6, "must not rewrite range check when flags remain live");
    }

    #[test]
    fn eliminates_duplicate_cmp_across_non_clobbering_ops_and_respects_clobbers() {
        let (w0, w1, w2, x3) = (Gpr::new(0), Gpr::new(1), Gpr::new(2), Gpr::new(3));
        let mut a = Assembler::new();
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, w0, w1));
        a.emit(A64Inst::cset(Size::W, w2, Cond::Ne));
        a.emit(A64Inst::MovWide {
            op: MovWideOp::Movz,
            size: Size::X,
            rd: x3,
            imm16: 0xff,
            shift: 0,
        });
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, w0, w1));
        a.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::W,
            rd: w2,
            rn: x3,
            rm: w2,
            cond: Cond::Lo,
        });
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        a.peephole_range_and_cmp();
        let out = words(a);
        assert_eq!(out.len(), 5, "duplicate cmp w0, w1 should be deleted");

        // Negative test: if w0 is modified in between, the second cmp MUST stay.
        let mut b = Assembler::new();
        b.emit(A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, w0, w1));
        b.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::W,
            rd: w0,
            rn: w0,
            imm12: 1,
            lsl12: false,
        });
        b.emit(A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, w0, w1));
        b.emit(A64Inst::cset(Size::W, w2, Cond::Lo));
        b.emit(A64Inst::Ret { rn: Gpr::LR });

        b.peephole_range_and_cmp();
        let out_b = words(b);
        assert_eq!(out_b.len(), 5, "must keep second cmp when source register changed");
    }

    #[test]
    fn folds_general_cset_cmp_csel_into_ccmp() {
        let (w0, w1, w2, w3) = (Gpr::new(0), Gpr::new(1), Gpr::new(2), Gpr::new(3));
        let mut a = Assembler::new();
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, w0, w1));
        a.emit(A64Inst::cset(Size::W, w2, Cond::Gt));
        a.emit(A64Inst::cmp_imm(Size::W, w3, 10));
        a.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::W,
            rd: w2,
            rn: w2,
            rm: Gpr::ZR,
            cond: Cond::Lt,
        });
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        a.peephole_range_and_cmp();
        let out = words(a);
        assert_eq!(out.len(), 4, "cset + cmp + csel should fold into ccmp + cset");
        assert_eq!(
            out[1],
            encode(&A64Inst::CondCompare {
                op: CondCmpOp::Ccmp,
                size: Size::W,
                rn: w3,
                rhs: CcmpRhs::Imm(10),
                nzcv: nzcv_false_for(Cond::Lt),
                cond: Cond::Gt,
            })
        );
        assert_eq!(out[2], encode(&A64Inst::cset(Size::W, w2, Cond::Lt)));
    }

    #[test]
    fn exhaustive_u32_range_equivalence_matches_original() {
        // Verify algebraic equivalence of `(x <= hi && x >= lo)` vs `x.wrapping_sub(lo) <= hi - lo`
        // over all ASCII bytes + edge u32 boundaries.
        let cases: &[(u32, u32)] = &[(0x41, 0x5a), (0x30, 0x39), (1, 1), (0, 127), (1000, 4095)];
        let mut probes: Vec<u32> = (0..=260).collect();
        probes.extend_from_slice(&[999, 1000, 1001, 4094, 4095, 4096, u32::MAX - 1, u32::MAX]);
        for &(lo, hi) in cases {
            let span = hi - lo;
            for &x in &probes {
                let orig = x >= lo && x <= hi;
                let fast = if lo == 0 {
                    x <= hi
                } else {
                    x.wrapping_sub(lo) <= span
                };
                assert_eq!(orig, fast, "mismatch for x={x:#x} in [{lo:#x}, {hi:#x}]");
            }
        }
    }

    #[test]
    fn collapses_memcmp_zero_edge_five_insns_into_one_cmp() {
        // Exact sequence mined from arm64-mine-54180.tsv (depth=3 loop):
        // movz x9, #0 ; sxtw x10, w9 ; cmp w9, #0 ; csel x9, x15, x10, eq ;
        // cmp x9, #0 ; cset w10, ne ; movz x11, #0xff ; csel w9, w11, w10, lt ; ret
        let mut a = Assembler::new();
        for w in [
            0xd280_0009u32,
            0x9340_7d2a,
            0x7100_013f,
            0x9a8a_01e9,
            0xf100_013f,
            0x1a9f_07ea,
            0xd280_1feb,
            0x1a8a_b169,
        ] {
            a.emit_word(w);
        }
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        a.peephole_sxtw_zero_select();
        let out = words(a);
        // Expected: cmp x15, #0 ; cset w10, ne ; movz x11, #0xff ; csel w9, w11, w10, lt ; ret
        assert_eq!(out.len(), 5, "expected 8->4 insns + ret, got {}", out.len());
        assert_eq!(out[0], encode(&A64Inst::cmp_imm(Size::X, Gpr::new(15), 0)));
        assert_eq!(out[1], 0x1a9f_07ea);
        assert_eq!(out[2], 0xd280_1feb);
        assert_eq!(out[3], 0x1a8a_b169);
    }

    #[test]
    fn collapses_memcmp_word_cmp_and_byte_sub_sxtw_sequences() {
        // 1. Word-compare path: cmp x10, x9 ; cset w9, hi ; csinv w9, w9, wzr, hs ;
        //    sxtw x10, w9 ; cmp w9, #0 ; csel x9, x15, x10, eq ; cmp x9, #0 ; ret
        let mut a = Assembler::new();
        for w in [
            0xeb09_015fu32,
            0x1a9f_97e9,
            0x5a9f_2129,
            0x9340_7d2a,
            0x7100_013f,
            0x9a8a_01e9,
            0xf100_013f,
        ] {
            a.emit_word(w);
        }
        a.emit(A64Inst::Ret { rn: Gpr::LR });
        a.peephole_sxtw_zero_select();
        let out = words(a);
        // Expected: cmp x10, x9 ; cset x10, hi ; csinv x10, x10, xzr, hs ; csel x9, x15, x10, eq ; cmp x9, #0 ; ret
        assert_eq!(out.len(), 6, "expected 5->3 insn reduction on 3-way cmp+sxtw, got {}", out.len());
        assert_eq!(out[0], 0xeb09_015f);
        assert_eq!(out[1], encode(&A64Inst::cset(Size::X, Gpr::new(10), Cond::Hi)));
        assert_eq!(
            out[2],
            encode(&A64Inst::CondSelect {
                op: CondSelOp::Csinv,
                size: Size::X,
                rd: Gpr::new(10),
                rn: Gpr::new(10),
                rm: Gpr::ZR,
                cond: Cond::Hs,
            })
        );
        assert_eq!(out[3], 0x9a8a_01e9);

        // 2. Byte-sub path: sub w9, w10, w9 ; sxtw x10, w9 ; cmp w9, #0 ; csel x9, x15, x10, eq ; cmp x9, #0 ; ret
        let mut b = Assembler::new();
        for w in [0x4b09_0149u32, 0x9340_7d2a, 0x7100_013f, 0x9a8a_01e9, 0xf100_013f] {
            b.emit_word(w);
        }
        b.emit(A64Inst::Ret { rn: Gpr::LR });
        b.peephole_sxtw_zero_select();
        let out_b = words(b);
        assert_eq!(out_b.len(), 5, "expected sub->subs and deleted cmp w9, #0, got {}", out_b.len());
        assert_eq!(out_b[0], 0x6b09_0149, "sub must upgrade to subs");
        assert_eq!(out_b[1], 0x9340_7d2a);
        assert_eq!(out_b[2], 0x9a8a_01e9);

        // 3. Guard: without preceding `cmp` (`subs zr`), 3-way cset+csinv must NOT rewrite.
        let mut c = Assembler::new();
        for w in [0x1a9f_97e9u32, 0x5a9f_2129, 0x9340_7d2a, 0x7100_013f, 0x9a8a_01e9, 0xf100_013f] {
            c.emit_word(w);
        }
        c.emit(A64Inst::Ret { rn: Gpr::LR });
        c.peephole_sxtw_zero_select();
        assert_eq!(words(c).len(), 7, "must not rewrite cset+csinv without preceding cmp");

        // 4. CFG liveness across trailing `cbnz` (arm64-mine-51456.tsv pattern):
        //    movz x9, #0 ; sxtw x10, w9 ; cmp w9, #0 ; csel x9, x19, x10, eq ; cbnz x9, l_nz
        //    (x10 dead on both fallthrough and l_nz) -> mov x9, x19 ; cbnz x9, l_nz
        let mut d = Assembler::new();
        let l_nz = d.new_label();
        for w in [0xd280_0009u32, 0x9340_7d2a, 0x7100_013f, 0x9a8a_0269] {
            d.emit_word(w);
        }
        d.cbnz(Size::X, Gpr::new(9), l_nz);
        d.emit(A64Inst::Ret { rn: Gpr::LR });
        d.bind(l_nz);
        d.emit(A64Inst::Ret { rn: Gpr::LR });
        d.peephole_sxtw_zero_select();
        let out_d = words(d);
        // Expected: mov x9, x19 ; cbnz x9, l_nz ; ret ; ret
        assert_eq!(out_d.len(), 4, "expected 4->1 collapse across cbnz when x10 dead on both targets");
        assert_eq!(out_d[0], encode(&A64Inst::mov(Size::X, Gpr::new(9), Gpr::new(19))));
    }
}
