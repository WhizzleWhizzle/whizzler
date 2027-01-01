//! Post-regalloc AArch64 `Ordering` 3-way branch, `sxtw`/`csel` chaining,
//! sign-bit extraction, and redundant `cset -> tst/cmp` flag-reuse peepholes
//! discovered via `WHIZZLER_MINE_PEEPHOLES` on `bench/systems100`:
//!
//! 1. **3-way `Ordering` branch collapse (`6 -> 2` insns):**
//!    - `cset wA, ne; movz rB, #k (k >= 2); csel wC, wB, wA, lo/lt/hi/gt; cbz wC, L_eq; [dead Bind]; cmp wC, #1; b.ne/b.eq L_other`
//!      (and `movz`-first or inverted-`csel` forms, when `rA`, `rB`, `rC` and NZCV
//!      are provably dead on `L_eq`, `L_other`, and fallthrough)
//!      → `b.eq L_eq; b.<ord> L_other`.
//! 2. **`sxtw; cmp #0; csel eq/ne; cmp #0` chaining (`4 -> 2` insns):**
//!    - `sxtw xT, wA; cmp wA, #0; csel xD, xB, xT, eq; cmp xD, #0` (or `csel xD, xT, xB, ne`)
//!      immediately feeding an `eq`/`ne` consumer (`cset eq/ne` or `b.eq/b.ne`) when
//!      `xT`, `xD`, and post-consumer NZCV are dead
//!      → `cmp wA, #0; ccmp xB, #0, #0, eq`.
//! 3. **Sign-bit extraction (`2 -> 1` insn):**
//!    - `cmp rN, #0; cset rD, lt/mi` when NZCV is dead after `cset`
//!      → `lsr xD, xN, #63` (64-bit `cmp`) or `lsr wD, wN, #31` (32-bit `cmp`).
//! 4. **Redundant `cset` → `tst #1` / `cmp #0` flag reuse (`drop tst/cmp`):**
//!    - `cset rT, cond; [0..=3 flag-preserving non-clobbering insns]; tst rT, #1 (or cmp rT, #0);`
//!      followed by `csel`/`csinc`/`csinv`/`csneg` or `b.eq`/`b.ne` testing `eq`/`ne`
//!      (when NZCV is dead after the consumer) → drops `tst`/`cmp` and reuses `cond` / `!cond`.

use rustc_hash::FxHashMap;

use super::asm::{
    Assembler, BranchKind, Item, Label, PoolDst, RET_WORD, RegEffect, drain_anchors_to,
    flags_dead_at, word_gpr_effect,
};
use super::encode::encode;
use super::inst::{A64Inst, CcmpRhs, CondCmpOp};
use super::regs::{Cond, Gpr, Size};
use super::reloc::RelocKind;

const REG_STEPS: usize = 48;
const FLAGS_STEPS: usize = 64;
const CFG_DEPTH: u8 = 3;
const MAX_CSET_GAP: usize = 4;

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

/// Decodes `movz rD, #imm16` (`hw == 0`) -> `(rd, imm16)`.
#[inline]
fn decode_movz_imm16(w: u32) -> Option<(usize, u32)> {
    if (w & 0x7FE0_0000) != 0x5280_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    if rd >= 31 {
        return None;
    }
    Some((rd, (w >> 5) & 0xFFFF))
}

/// Decodes `csel rD, rN, rM, cond` (all regs `< 31`, `cond < 14`) -> `(size, rd, rn, rm, cond)`.
#[inline]
fn decode_csel_regs(w: u32) -> Option<(Size, usize, usize, usize, Cond)> {
    if (w & 0x7FE0_0C00) != 0x1A80_0000 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    let cond = ((w >> 12) & 15) as u8;
    if rd >= 31 || rn >= 31 || rm >= 31 || cond >= 14 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    Some((size, rd, rn, rm, Cond::from_bits(cond)))
}

/// Decodes any `csel`/`csinc`/`csinv`/`csneg` (`cond < 14`) -> `cond`.
#[inline]
fn decode_cond_sel_cond(w: u32) -> Option<Cond> {
    if (w & 0x3FE0_0800) != 0x1A80_0000 {
        return None;
    }
    let cond = ((w >> 12) & 15) as u8;
    (cond < 14).then(|| Cond::from_bits(cond))
}

/// Decodes `sxtb/sxth xD, wN` (`sbfm xD, xN, #0, #7/#15`) -> `(is_half, rd, rn)`.
#[inline]
fn decode_sxtbh_x(w: u32) -> Option<(bool, usize, usize)> {
    let is_half = match w & 0xFFFF_FC00 {
        0x9340_1C00 => false,
        0x9340_3C00 => true,
        _ => return None,
    };
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    (rd < 31 && rn < 31).then_some((is_half, rd, rn))
}

/// Decodes `mov wD, wM` (`orr wD, wzr, wM`) -> `(rd, rm)`.
#[inline]
fn decode_mov_w(w: u32) -> Option<(usize, usize)> {
    if (w & 0xFFE0_FFE0) != 0x2A00_03E0 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    (rd < 31 && rm < 31).then_some((rd, rm))
}

/// Decodes `sxtw xD, wN` (`sbfm xD, xN, #0, #31`) -> `(rd, rn)`.
#[inline]
fn decode_sxtw(w: u32) -> Option<(usize, usize)> {
    if (w & 0xFFFF_FC00) != 0x9340_7C00 {
        return None;
    }
    let rd = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    if rd >= 31 || rn >= 31 {
        return None;
    }
    Some((rd, rn))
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

/// Decodes `tst wN, #1` (`0x7200_001F`) or `tst xN, #1` (`0xF240_001F`) -> `rn`.
#[inline]
fn decode_tst_imm1(w: u32) -> Option<usize> {
    if (w & 0xFFFF_FC1F) == 0x7200_001F || (w & 0xFFFF_FC1F) == 0xF240_001F {
        let rn = ((w >> 5) & 31) as usize;
        return (rn < 31).then_some(rn);
    }
    None
}

/// Decodes non-flag shifted-register `ADD`/`SUB` with `LSL` (`S == 0`, `shift == 00`)
/// -> `(size, is_sub, rd, rn, rm, imm6)`.
#[inline]
fn decode_add_sub_lsl(w: u32) -> Option<(Size, bool, usize, usize, usize, u32)> {
    if (w & 0x3FE0_0000) != 0x0B00_0000 {
        return None;
    }
    let size = if (w >> 31) != 0 { Size::X } else { Size::W };
    let is_sub = ((w >> 30) & 1) != 0;
    let rm = ((w >> 16) & 31) as usize;
    let imm6 = (w >> 10) & 63;
    let rn = ((w >> 5) & 31) as usize;
    let rd = (w & 31) as usize;
    Some((size, is_sub, rd, rn, rm, imm6))
}

/// Returns true if `w` reads NZCV flags (matches `enc/asm.rs::word_reads_nzcv`).
#[inline]
fn word_reads_nzcv_local(w: u32) -> bool {
    (w & 0xFF00_0010) == 0x5400_0000
        || (w & 0x3FE0_0800) == 0x1A80_0000
        || (w & 0x3FE0_0410) == 0x3A40_0000
        || (w & 0x1FE0_FC00) == 0x1A00_0000
        || (w & 0xFF20_0C00) == 0x1E20_0C00
        || (w & 0xFFFF_FFE0) == 0xD53B_4200
}

/// Returns true if `w` writes NZCV flags (matches `enc/asm.rs::word_writes_nzcv`).
#[inline]
fn word_writes_nzcv_local(w: u32) -> bool {
    (w & 0x3F80_0000) == 0x3100_0000
        || (w & 0x3F20_0000) == 0x2B00_0000
        || (w & 0x3F20_0000) == 0x2B20_0000
        || (w & 0x7F80_0000) == 0x7200_0000
        || (w & 0x7F00_0000) == 0x6A00_0000
        || (w & 0x3FE0_FC00) == 0x3A00_0000
        || (w & 0x3FE0_0410) == 0x3A40_0000
        || (w & 0xFF20_FC07) == 0x1E20_2000
}

#[inline]
fn is_brk_or_udf_word(w: u32) -> bool {
    (w & 0xFFE0_001F) == 0xD420_0000 || (w & 0xFFFF_0000) == 0x0000_0000
}

/// Conservative whitelist of AArch64 instructions that do NOT modify NZCV flags.
#[inline]
fn is_nzcv_preserving_word(w: u32) -> bool {
    // Non-flag add/sub imm (`S == 0`):
    if (w & 0x3F00_0000) == 0x1100_0000 {
        return true;
    }
    // Non-flag logical imm (`and`/`orr`/`eor`, `opc != 11`):
    if (w & 0x1F80_0000) == 0x1200_0000 && ((w >> 29) & 3) != 3 {
        return true;
    }
    // Non-flag logical shifted reg (`and`/`orr`/`eor`/`bic`/`orn`/`eon`, `opc != 11`):
    if (w & 0x1F00_0000) == 0x0A00_0000 && ((w >> 29) & 3) != 3 {
        return true;
    }
    // `movz` / `movn` / `movk`:
    if (w & 0x1F80_0000) == 0x1280_0000 {
        return true;
    }
    // Bitfield (`sbfm`/`bfm`/`ubfm`: `lsl`/`lsr`/`asr`/`sxtw`/`uxtb`):
    if (w & 0x1F80_0000) == 0x1300_0000 {
        return true;
    }
    // Non-flag add/sub shifted or extended reg (`S == 0`):
    if (w & 0x3F00_0000) == 0x0B00_0000 {
        return true;
    }
    // Conditional select (`csel`/`csinc`/`csinv`/`csneg`, including `cset`): reads NZCV, never writes it.
    if (w & 0x3FE0_0800) == 0x1A80_0000 {
        return true;
    }
    // Unsigned-offset / unscaled / reg-offset single load/store and offset pair load/store:
    if (w & 0x3B00_0000) == 0x3900_0000
        || (w & 0x3B20_0C00) == 0x3800_0000
        || (w & 0x3B20_0C00) == 0x3820_0800
        || (w & 0x3B80_0000) == 0x2900_0000
    {
        return true;
    }
    false
}

/// Maps a strict ordering condition (`Lo`/`Lt`/`Hi`/`Gt`) to its opposite strict ordering
/// condition when equality (`Eq`) has already been branched away.
#[inline]
fn opposite_strict_order(c: Cond) -> Option<Cond> {
    match c {
        Cond::Lo => Some(Cond::Hi),
        Cond::Hi => Some(Cond::Lo),
        Cond::Lt => Some(Cond::Gt),
        Cond::Gt => Some(Cond::Lt),
        _ => None,
    }
}

/// Checks whether `cond` is a strict ordering condition (`Lo`/`Lt`/`Hi`/`Gt`, each implying `Ne`).
#[inline]
fn is_strict_order(c: Cond) -> bool {
    matches!(c, Cond::Lo | Cond::Hi | Cond::Lt | Cond::Gt)
}

/// Builds `(label_positions, label_ref_counts)` across `items` on demand.
fn build_label_maps(items: &[Item]) -> (FxHashMap<Label, usize>, FxHashMap<Label, u32>) {
    let mut pos = FxHashMap::default();
    let mut refs: FxHashMap<Label, u32> = FxHashMap::default();
    for (idx, item) in items.iter().enumerate() {
        match item {
            Item::Bind(lbl) => {
                pos.insert(*lbl, idx);
            }
            Item::Branch { target, .. } | Item::PcRel { target, .. } => {
                *refs.entry(*target).or_insert(0) += 1;
            }
            Item::JumpTable { base, targets } => {
                *refs.entry(*base).or_insert(0) += 1;
                for &t in targets {
                    *refs.entry(t).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }
    (pos, refs)
}

/// Bounded CFG-aware register deadness check: proves `r` is overwritten (or clobbered by a
/// call if `r` is a caller-saved temp `9..=17`) on all paths within `depth` branches and
/// `max_steps` items, before any read.
fn reg_dead_at_cfg(
    items: &[Item],
    label_pos: &FxHashMap<Label, usize>,
    start: usize,
    r: usize,
    depth: u8,
    max_steps: usize,
) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    while i < items.len() && steps < max_steps {
        match items[i] {
            Item::Bind(_) => {
                i += 1;
                continue;
            }
            Item::Word(w) => match word_gpr_effect(w, r) {
                RegEffect::Kill => return true,
                RegEffect::None => {}
                RegEffect::Read | RegEffect::ReadWrite | RegEffect::Unknown => return false,
            },
            Item::Reloc {
                kind: RelocKind::Call26,
                ..
            } if (9..=17).contains(&r) => return true,
            Item::Reloc {
                word,
                kind: RelocKind::Page21 | RelocKind::GotLoadPage21 | RelocKind::TlsIePage21,
                ..
            } => {
                if (word & 0x1F) as usize == r {
                    return true;
                }
            }
            Item::Reloc {
                word,
                kind: RelocKind::PageOff12 | RelocKind::TlsLeHi12 | RelocKind::TlsLeLo12,
                ..
            } => {
                if ((word >> 5) & 0x1F) as usize == r {
                    return false;
                }
                if (word & 0x1F) as usize == r {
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
                let rt = (word & 0x1F) as usize;
                let rn = ((word >> 5) & 0x1F) as usize;
                if rn == r || (is_store && rt == r) {
                    return false;
                }
                if !is_vec && !is_store && !is_prfm && rt == r {
                    return true;
                }
            }
            Item::PoolLoad {
                dst: PoolDst::W(g) | PoolDst::X(g),
                ..
            } if g.index() as usize == r => return true,
            Item::PoolLoad { .. } => {}
            Item::Branch {
                kind: BranchKind::Bl,
                ..
            } if (9..=17).contains(&r) => return true,
            Item::Branch {
                kind: BranchKind::B,
                target,
            } => {
                if depth == 0 {
                    return false;
                }
                let Some(&tpos) = label_pos.get(&target) else {
                    return false;
                };
                return reg_dead_at_cfg(items, label_pos, tpos + 1, r, depth - 1, max_steps - steps);
            }
            Item::Branch { kind, target } => {
                match kind {
                    BranchKind::Cbz { rt, .. } | BranchKind::Tbz { rt, .. }
                        if rt.index() as usize == r =>
                    {
                        return false;
                    }
                    BranchKind::BCond(_) | BranchKind::Cbz { .. } | BranchKind::Tbz { .. } => {
                        if depth == 0 {
                            return false;
                        }
                        let Some(&tpos) = label_pos.get(&target) else {
                            return false;
                        };
                        let rem = max_steps - steps;
                        return reg_dead_at_cfg(items, label_pos, i + 1, r, depth - 1, rem)
                            && reg_dead_at_cfg(items, label_pos, tpos + 1, r, depth - 1, rem);
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
        i += 1;
        steps += 1;
    }
    false
}

impl Assembler {
    /// Runs mined `Ordering` 3-way branch collapse, `sxtw; cmp #0; csel; cmp #0` chaining,
    /// `cmp #0; cset lt/mi` sign-bit extraction, and redundant `cset -> tst/cmp` flag reuse.
    pub fn peephole_ordering_and_sign(&mut self) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let mut has_cand = false;
        let mut needs_labels = false;
        for i in 0..(n - 1) {
            if let Item::Word(w) = self.items[i] {
                if decode_sxtw(w).is_some() {
                    has_cand = true;
                    needs_labels = true;
                } else if let Some((_, _, 0)) = decode_cmp_imm(w)
                    && let Item::Word(w1) = self.items[i + 1]
                    && let Some((_, _, c1)) = decode_cset_sized(w1)
                    && matches!(c1, Cond::Lt | Cond::Mi)
                {
                    has_cand = true;
                } else if decode_cset_sized(w).is_some() {
                    has_cand = true;
                    needs_labels = true;
                } else if let Some((_, k)) = decode_movz_imm16(w)
                    && (k == 0 || (k >= 2 && i + 5 < n))
                {
                    has_cand = true;
                    needs_labels = true;
                } else if let Some((_, true, rd, 31, rm, 0)) = decode_add_sub_lsl(w)
                    && rd < 31
                    && rm < 31
                {
                    has_cand = true;
                    needs_labels = true;
                } else if decode_sxtbh_x(w).is_some()
                    && let Item::Word(w1) = self.items[i + 1]
                    && decode_mov_w(w1).is_some()
                {
                    has_cand = true;
                }
            }
        }
        if !has_cand {
            return;
        }

        let (label_pos, label_refs) = if needs_labels {
            build_label_maps(&self.items)
        } else {
            (FxHashMap::default(), FxHashMap::default())
        };

        let mut keep = vec![true; n];
        let mut changed = false;
        let mut i = 0usize;

        while i < n {
            if !keep[i] {
                i += 1;
                continue;
            }
            // Rule 1: 3-way `Ordering` branch collapse (`6 -> 2` insns).
            if i + 5 < n
                && let (Item::Word(w0), Item::Word(w1), Item::Word(w2), Item::Branch {
                    kind: BranchKind::Cbz { nonzero: false, size: Size::W, rt: cbz_rt },
                    target: l_eq,
                }) = (&self.items[i], &self.items[i + 1], &self.items[i + 2], &self.items[i + 3])
                && let Some((ra, rb, cset_idx, movz_idx)) =
                    match (decode_cset_sized(*w0), decode_movz_imm16(*w1)) {
                        (Some((Size::W, ra, Cond::Ne)), Some((rb, k))) if k >= 2 && ra != rb => {
                            Some((ra, rb, i, i + 1))
                        }
                        _ => match (decode_movz_imm16(*w0), decode_cset_sized(*w1)) {
                            (Some((rb, k)), Some((Size::W, ra, Cond::Ne)))
                                if k >= 2 && ra != rb =>
                            {
                                Some((ra, rb, i + 1, i))
                            }
                            _ => None,
                        },
                    }
                && let Some((Size::W, rc, rn, rm, csel_cond)) = decode_csel_regs(*w2)
                && rc == cbz_rt.index() as usize
                && let Some(ord_cond) = if rn == rb && rm == ra && is_strict_order(csel_cond) {
                    Some(csel_cond)
                } else if rn == ra && rm == rb && is_strict_order(csel_cond.invert()) {
                    Some(csel_cond.invert())
                } else {
                    None
                }
            {
                let (cmp_idx, br_idx) = if let Item::Bind(mid_lbl) = self.items[i + 4]
                    && label_refs.get(&mid_lbl).copied().unwrap_or(0) == 0
                    && i + 6 < n
                {
                    (i + 5, i + 6)
                } else {
                    (i + 4, i + 5)
                };
                if let (
                    Item::Word(w_cmp),
                    Item::Branch {
                        kind: BranchKind::BCond(bcond),
                        target: l_other,
                    },
                ) = (&self.items[cmp_idx], &self.items[br_idx])
                    && decode_cmp_imm(*w_cmp) == Some((Size::W, rc, 1))
                    && let Some(second_cond) = match *bcond {
                        Cond::Ne => Some(ord_cond),
                        Cond::Eq => opposite_strict_order(ord_cond),
                        _ => None,
                    }
                    && let Some(&eq_pos) = label_pos.get(l_eq)
                    && let Some(&oth_pos) = label_pos.get(l_other)
                {
                    let l_eq = *l_eq;
                    let l_other = *l_other;
                    let fall = br_idx + 1;
                    let dead_all_3 = |r: usize| {
                        reg_dead_at_cfg(&self.items, &label_pos, fall, r, CFG_DEPTH, REG_STEPS)
                            && reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                eq_pos + 1,
                                r,
                                CFG_DEPTH,
                                REG_STEPS,
                            )
                            && reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                oth_pos + 1,
                                r,
                                CFG_DEPTH,
                                REG_STEPS,
                            )
                    };
                    let flags_dead = flags_dead_at(&self.items, fall, FLAGS_STEPS)
                        && flags_dead_at(&self.items, eq_pos + 1, FLAGS_STEPS)
                        && flags_dead_at(&self.items, oth_pos + 1, FLAGS_STEPS);
                    // Only `rc` needs to be dead on all 3 exits; `cset` and `movz` do not
                    // touch NZCV, so if `ra`/`rb` (!= `rc`) cannot be proven dead we keep
                    // them and still eliminate `csel`, `cmp #1`, and the `cbz` dependency.
                    if dead_all_3(rc) && flags_dead {
                        if ra == rc || dead_all_3(ra) {
                            keep[cset_idx] = false;
                        }
                        if rb == rc || dead_all_3(rb) {
                            keep[movz_idx] = false;
                        }
                        keep[i + 2] = false;
                        self.items[i + 3] = Item::Branch {
                            kind: BranchKind::BCond(Cond::Eq),
                            target: l_eq,
                        };
                        keep[cmp_idx] = false;
                        self.items[br_idx] = Item::Branch {
                            kind: BranchKind::BCond(second_cond),
                            target: l_other,
                        };
                        changed = true;
                        i = br_idx + 1;
                        continue;
                    }
                }
            }

            // Rule 2: `sxtw xT, wA; cmp wA, #0; csel xD, xB, xT, eq; cmp xD, #0` feeding
            // `cset rOut, eq/ne` or `b.eq/b.ne L` -> `cmp wA, #0; ccmp xB, #0, #0, eq`.
            if i + 4 < n
                && let (Item::Word(w0), Item::Word(w1), Item::Word(w2), Item::Word(w3)) = (
                    &self.items[i],
                    &self.items[i + 1],
                    &self.items[i + 2],
                    &self.items[i + 3],
                )
                && let Some((xt, wa)) = decode_sxtw(*w0)
                && decode_cmp_imm(*w1) == Some((Size::W, wa, 0))
                && let Some((Size::X, xd, rn, rm, csel_cond)) = decode_csel_regs(*w2)
                && let Some(xb) = if csel_cond == Cond::Eq && rm == xt && rn != xt {
                    Some(rn)
                } else if csel_cond == Cond::Ne && rn == xt && rm != xt {
                    Some(rm)
                } else {
                    None
                }
                && decode_cmp_imm(*w3) == Some((Size::X, xd, 0))
            {
                let consumer_ok = match &self.items[i + 4] {
                    Item::Word(w4) => {
                        if let Some((_, rout, c4)) = decode_cset_sized(*w4)
                            && matches!(c4, Cond::Eq | Cond::Ne)
                        {
                            let xt_dead = rout == xt
                                || reg_dead_at_cfg(
                                    &self.items,
                                    &label_pos,
                                    i + 5,
                                    xt,
                                    CFG_DEPTH,
                                    REG_STEPS,
                                );
                            let xd_dead = rout == xd
                                || reg_dead_at_cfg(
                                    &self.items,
                                    &label_pos,
                                    i + 5,
                                    xd,
                                    CFG_DEPTH,
                                    REG_STEPS,
                                );
                            xt_dead
                                && xd_dead
                                && flags_dead_at(&self.items, i + 5, FLAGS_STEPS)
                        } else {
                            false
                        }
                    }
                    Item::Branch {
                        kind: BranchKind::BCond(Cond::Eq | Cond::Ne),
                        target: l_tgt,
                    } => {
                        if let Some(&tpos) = label_pos.get(l_tgt) {
                            let xt_dead = reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                i + 5,
                                xt,
                                CFG_DEPTH,
                                REG_STEPS,
                            ) && reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                tpos + 1,
                                xt,
                                CFG_DEPTH,
                                REG_STEPS,
                            );
                            let xd_dead = reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                i + 5,
                                xd,
                                CFG_DEPTH,
                                REG_STEPS,
                            ) && reg_dead_at_cfg(
                                &self.items,
                                &label_pos,
                                tpos + 1,
                                xd,
                                CFG_DEPTH,
                                REG_STEPS,
                            );
                            xt_dead
                                && xd_dead
                                && flags_dead_at(&self.items, i + 5, FLAGS_STEPS)
                                && flags_dead_at(&self.items, tpos + 1, FLAGS_STEPS)
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if consumer_ok {
                    let ccmp_w = encode(&A64Inst::CondCompare {
                        op: CondCmpOp::Ccmp,
                        size: Size::X,
                        rn: Gpr::new(xb as u8),
                        rhs: CcmpRhs::Imm(0),
                        nzcv: 0,
                        cond: Cond::Eq,
                    });
                    keep[i] = false; // drop sxtw
                    self.items[i + 2] = Item::Word(ccmp_w);
                    keep[i + 3] = false; // drop cmp xD, #0
                    changed = true;
                    i += 5;
                    continue;
                }
            }

            // Rule 3: `cmp rN, #0; cset rD, lt/mi` -> `lsr xD, xN, #63` / `lsr wD, wN, #31`
            // when NZCV is dead after `cset`.
            if i + 1 < n
                && let (Item::Word(w0), Item::Word(w1)) = (&self.items[i], &self.items[i + 1])
                && let Some((cmp_sz, rn, 0)) = decode_cmp_imm(*w0)
                && let Some((_, rd, c1)) = decode_cset_sized(*w1)
                && matches!(c1, Cond::Lt | Cond::Mi)
                && flags_dead_at(&self.items, i + 2, FLAGS_STEPS)
            {
                let shift = if cmp_sz == Size::X { 63 } else { 31 };
                let lsr_w = encode(&A64Inst::lsr_imm(
                    cmp_sz,
                    Gpr::new(rd as u8),
                    Gpr::new(rn as u8),
                    shift,
                ));
                self.items[i] = Item::Word(lsr_w);
                keep[i + 1] = false;
                changed = true;
                i += 2;
                continue;
            }

            // Rule 4 & Rule 5:
            // - Rule 4: `cset rT, orig_cond; [0..=4 NZCV-preserving words]; tst rT, #1 / cmp rT, #0;
            //   <chain of eq/ne csel/csinc/csinv/csneg and/or b.eq/b.ne until flags die>` -> drop
            //   `tst`/`cmp` and rewrite all consumers to `orig_cond` / `!orig_cond` (plus drop
            //   `cset` if `rT` is unread in gap and dead afterwards).
            // - Rule 5: `cset rT, orig_cond; [0..=4 NZCV-preserving items]; tbz/tbnz rT, #0, L |
            //   cbz/cbnz rT, L` -> `b.<orig_cond / !orig_cond> L` (plus drop `cset` when dead).
            if i + 1 < n
                && let Item::Word(w0) = self.items[i]
                && let Some((_, rt, orig_cond)) = decode_cset_sized(w0)
            {
                let max_k = (i + 1 + MAX_CSET_GAP).min(n - 1);
                let mut k = i + 1;
                let mut rt_read_in_gap = false;
                let mut saw_gap_branch = false;
                while k <= max_k {
                    if !keep[k] {
                        break;
                    }
                    match self.items[k] {
                        Item::Branch { kind, target } => match kind {
                            BranchKind::Tbz {
                                rt: br_rt,
                                bit: 0,
                                nonzero,
                            }
                            | BranchKind::Cbz {
                                rt: br_rt, nonzero, ..
                            } if br_rt.index() as usize == rt => {
                                let new_c = if nonzero {
                                    orig_cond
                                } else {
                                    orig_cond.invert()
                                };
                                self.items[k] = Item::Branch {
                                    kind: BranchKind::BCond(new_c),
                                    target,
                                };
                                if !rt_read_in_gap
                                    && !saw_gap_branch
                                    && let Some(&tpos) = label_pos.get(&target)
                                    && reg_dead_at_cfg(
                                        &self.items,
                                        &label_pos,
                                        k + 1,
                                        rt,
                                        CFG_DEPTH,
                                        REG_STEPS,
                                    )
                                    && reg_dead_at_cfg(
                                        &self.items,
                                        &label_pos,
                                        tpos + 1,
                                        rt,
                                        CFG_DEPTH,
                                        REG_STEPS,
                                    )
                                {
                                    keep[i] = false;
                                }
                                changed = true;
                                break;
                            }
                            BranchKind::Tbz { rt: br_rt, .. }
                            | BranchKind::Cbz { rt: br_rt, .. }
                                if br_rt.index() as usize != rt =>
                            {
                                saw_gap_branch = true;
                                k += 1;
                                continue;
                            }
                            _ => break,
                        },
                        Item::Word(wk) => {
                            let tests_rt = decode_tst_imm1(wk) == Some(rt)
                                || decode_cmp_imm(wk)
                                    .is_some_and(|(_, rn, imm)| rn == rt && imm == 0);
                            if tests_rt && k + 1 < n {
                                let mut consumers: Vec<usize> = Vec::new();
                                let mut m = k + 1;
                                let mut steps = 0usize;
                                let mut ok = false;
                                while m < n && steps < FLAGS_STEPS {
                                    if !keep[m] {
                                        m += 1;
                                        continue;
                                    }
                                    match self.items[m] {
                                        Item::Bind(_) => {
                                            ok = true;
                                            break;
                                        }
                                        Item::Branch {
                                            kind: BranchKind::B | BranchKind::Bl,
                                            ..
                                        } => {
                                            ok = true;
                                            break;
                                        }
                                        Item::Branch {
                                            kind: BranchKind::BCond(c_use),
                                            target: l_tgt,
                                        } => {
                                            if matches!(c_use, Cond::Eq | Cond::Ne)
                                                && let Some(&tpos) = label_pos.get(&l_tgt)
                                                && flags_dead_at(
                                                    &self.items,
                                                    tpos + 1,
                                                    FLAGS_STEPS,
                                                )
                                            {
                                                consumers.push(m);
                                            } else {
                                                break;
                                            }
                                        }
                                        Item::Branch {
                                            kind: BranchKind::Cbz { .. } | BranchKind::Tbz { .. },
                                            ..
                                        } => {}
                                        Item::Word(wm) => {
                                            if let Some(c_use) = decode_cond_sel_cond(wm) {
                                                if matches!(c_use, Cond::Eq | Cond::Ne) {
                                                    consumers.push(m);
                                                } else {
                                                    break;
                                                }
                                            } else if word_reads_nzcv_local(wm) {
                                                break;
                                            } else if word_writes_nzcv_local(wm)
                                                || wm == RET_WORD
                                                || is_brk_or_udf_word(wm)
                                            {
                                                ok = true;
                                                break;
                                            }
                                        }
                                        Item::Reloc {
                                            kind:
                                                RelocKind::Call26
                                                | RelocKind::Branch26
                                                | RelocKind::TlsGdCall,
                                            ..
                                        } => {
                                            ok = true;
                                            break;
                                        }
                                        Item::Reloc { .. }
                                        | Item::PoolLoad { .. }
                                        | Item::PcRel { .. } => {}
                                        _ => break,
                                    }
                                    m += 1;
                                    steps += 1;
                                }
                                if m >= n {
                                    ok = true;
                                }
                                if ok && !consumers.is_empty() {
                                    keep[k] = false;
                                    for &ci in &consumers {
                                        match self.items[ci] {
                                            Item::Word(wc) => {
                                                let c_use = decode_cond_sel_cond(wc).unwrap();
                                                let new_c = if c_use == Cond::Ne {
                                                    orig_cond
                                                } else {
                                                    orig_cond.invert()
                                                };
                                                let patched =
                                                    (wc & !0x0000_F000) | (new_c.enc() << 12);
                                                self.items[ci] = Item::Word(patched);
                                            }
                                            Item::Branch {
                                                kind: BranchKind::BCond(c_use),
                                                target: l_tgt,
                                            } => {
                                                let new_c = if c_use == Cond::Ne {
                                                    orig_cond
                                                } else {
                                                    orig_cond.invert()
                                                };
                                                self.items[ci] = Item::Branch {
                                                    kind: BranchKind::BCond(new_c),
                                                    target: l_tgt,
                                                };
                                            }
                                            _ => {}
                                        }
                                    }
                                    if !rt_read_in_gap
                                        && !saw_gap_branch
                                        && reg_dead_at_cfg(
                                            &self.items,
                                            &label_pos,
                                            k + 1,
                                            rt,
                                            CFG_DEPTH,
                                            REG_STEPS,
                                        )
                                    {
                                        keep[i] = false;
                                    }
                                    changed = true;
                                }
                                break;
                            }
                            if !is_nzcv_preserving_word(wk) {
                                break;
                            }
                            match word_gpr_effect(wk, rt) {
                                RegEffect::None => {}
                                RegEffect::Read => rt_read_in_gap = true,
                                _ => break,
                            }
                            k += 1;
                        }
                        _ => break,
                    }
                }
            }

            // Rule 7: `sxtb/sxth xD, wN; mov wD, wD` -> `sxtb/sxth wD, wN` (2 -> 1 insn).
            // Writing 32-bit `wD` sign-extends byte/half into `wD[31:0]` and zeros `xD[63:32]`,
            // which is bit-identical on all 64 bits to 64-bit sign-extend followed by `mov wD, wD`.
            if i + 1 < n
                && let (Item::Word(w0), Item::Word(w1)) = (&self.items[i], &self.items[i + 1])
                && let Some((is_half, rd, rn)) = decode_sxtbh_x(*w0)
                && decode_mov_w(*w1) == Some((rd, rd))
            {
                let base = if is_half { 0x1300_3C00u32 } else { 0x1300_1C00u32 };
                self.items[i] = Item::Word(base | ((rn as u32) << 5) | (rd as u32));
                keep[i + 1] = false;
                changed = true;
                i += 2;
                continue;
            }

            // Rule 6a: `movz rT, #0; sub rD1, rT, rM1[, lsl #s]` ->
            //   - if `s == 0` and followed by `add/sub rD2, rN2, rD1, lsl #s2` (same size,
            //     `rN2 != rD1`, `rD1` dead after): fuse `3 -> 1` into `sub/add rD2, rN2, rM1, lsl #s2`.
            //   - else if `rT` is dead after `sub`: fold `2 -> 1` into `sub rD1, zr, rM1[, lsl #s]`.
            if i + 1 < n
                && keep[i + 1]
                && let (&Item::Word(w0), &Item::Word(w1)) = (&self.items[i], &self.items[i + 1])
                && let Some((rt, 0)) = decode_movz_imm16(w0)
                && let Some((sz1, true, rd1, rn1, rm1, imm6_1)) = decode_add_sub_lsl(w1)
                && rn1 == rt
                && rm1 != rt
                && rd1 < 31
            {
                if imm6_1 == 0
                    && rm1 < 31
                    && i + 2 < n
                    && keep[i + 2]
                    && let Item::Word(w2) = self.items[i + 2]
                    && let Some((sz2, _, rd2, rn2, rm2, _)) = decode_add_sub_lsl(w2)
                    && sz2 == sz1
                    && rm2 == rd1
                    && rn2 != rd1
                    && rd2 < 31
                    && (rd2 == rd1
                        || reg_dead_at_cfg(&self.items, &label_pos, i + 3, rd1, CFG_DEPTH, REG_STEPS))
                {
                    let fused = (w2 ^ (1 << 30)) & !(0x1F << 16) | ((rm1 as u32) << 16);
                    self.items[i + 2] = Item::Word(fused);
                    keep[i + 1] = false;
                    if rt == rd1
                        || (rt != rn2
                            && rt != rm1
                            && (rd2 == rt
                                || reg_dead_at_cfg(
                                    &self.items,
                                    &label_pos,
                                    i + 3,
                                    rt,
                                    CFG_DEPTH,
                                    REG_STEPS,
                                )))
                    {
                        keep[i] = false;
                    }
                    changed = true;
                    i += 3;
                    continue;
                }
                if rd1 == rt
                    || reg_dead_at_cfg(&self.items, &label_pos, i + 2, rt, CFG_DEPTH, REG_STEPS)
                {
                    let neg_w = (w1 & !(0x1F << 5)) | (31 << 5);
                    self.items[i + 1] = Item::Word(neg_w);
                    keep[i] = false;
                    changed = true;
                    i += 2;
                    continue;
                }
            }

            // Rule 6b: `sub rD1, zr, rM1` (`neg`) + `add/sub rD2, rN2, rD1, lsl #s` (same size,
            // `rN2 != rD1`, `rD1` dead after) -> `sub/add rD2, rN2, rM1, lsl #s` (`2 -> 1`).
            if i + 1 < n
                && keep[i + 1]
                && let (&Item::Word(w0), &Item::Word(w1)) = (&self.items[i], &self.items[i + 1])
                && let Some((sz1, true, rd1, 31, rm1, 0)) = decode_add_sub_lsl(w0)
                && rd1 < 31
                && rm1 < 31
                && let Some((sz2, _, rd2, rn2, rm2, _)) = decode_add_sub_lsl(w1)
                && sz2 == sz1
                && rm2 == rd1
                && rn2 != rd1
                && rd2 < 31
                && (rd2 == rd1
                    || reg_dead_at_cfg(&self.items, &label_pos, i + 2, rd1, CFG_DEPTH, REG_STEPS))
            {
                let fused = (w1 ^ (1 << 30)) & !(0x1F << 16) | ((rm1 as u32) << 16);
                self.items[i + 1] = Item::Word(fused);
                keep[i] = false;
                changed = true;
                i += 2;
                continue;
            }

            i += 1;
        }

        if !changed {
            return;
        }

        let mut write_idx = 0usize;
        let mut da_read = 0usize;
        let mut da_write = 0usize;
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
    use crate::enc::inst::{AddSubOp, CondSelOp, LogicImmOp, MovWideOp};

    fn movz(rd: Gpr, imm16: u16) -> A64Inst {
        A64Inst::MovWide {
            op: MovWideOp::Movz,
            size: Size::X,
            rd,
            imm16,
            shift: 0,
        }
    }

    #[test]
    fn collapses_three_way_ordering_branch_across_nested_branch_liveness() {
        let mut a = Assembler::new();
        let (x5, x9, x10, x11, x12, x6, x0) = (
            Gpr::new(5),
            Gpr::new(9),
            Gpr::new(10),
            Gpr::new(11),
            Gpr::new(12),
            Gpr::new(6),
            Gpr::new(0),
        );
        let l_eq = a.new_label();
        let l_lt = a.new_label();
        let l_mid = a.new_label();
        let l_done = a.new_label();

        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x11, x9));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Ne));
        a.emit(movz(x5, 0xFF));
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::W, x9, x5, x10, Cond::Lo));
        a.cbz(Size::W, x9, l_eq);
        a.bind(l_mid);
        a.emit(A64Inst::cmp_imm(Size::W, x9, 1));
        a.b_cond(Cond::Ne, l_lt);
        // Fallthrough kills x9 immediately, branches to l_done, and both paths kill x5 & x10.
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x12, 16));
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x12, x6));
        a.b_cond(Cond::Eq, l_done);
        a.emit(movz(x5, 0));
        a.emit(movz(x10, 0));
        a.emit(movz(x0, 1));
        a.emit(A64Inst::ret());

        a.bind(l_done);
        a.emit(movz(x5, 0));
        a.emit(movz(x10, 0));
        a.emit(A64Inst::ret());

        a.bind(l_eq);
        a.emit(movz(x5, 0));
        a.emit(movz(x9, 0));
        a.emit(movz(x10, 0));
        a.emit(movz(x0, 0));
        a.emit(A64Inst::ret());

        a.bind(l_lt);
        a.emit(movz(x5, 0));
        a.emit(movz(x9, 0));
        a.emit(movz(x10, 0));
        a.emit(movz(x0, 2));
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();

        assert!(matches!(
            a.items[1],
            Item::Branch {
                kind: BranchKind::BCond(Cond::Eq),
                target
            } if target == l_eq
        ));
        assert!(matches!(
            a.items[3],
            Item::Branch {
                kind: BranchKind::BCond(Cond::Lo),
                target
            } if target == l_lt
        ));
    }

    #[test]
    fn skips_three_way_ordering_collapse_when_ord_reg_is_live_at_target() {
        let mut a = Assembler::new();
        let (x5, x9, x10, x11, x0) = (
            Gpr::new(5),
            Gpr::new(9),
            Gpr::new(10),
            Gpr::new(11),
            Gpr::new(0),
        );
        let l_eq = a.new_label();
        let l_lt = a.new_label();

        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x11, x9));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Ne));
        a.emit(movz(x5, 0xFF));
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::W, x9, x5, x10, Cond::Lo));
        a.cbz(Size::W, x9, l_eq);
        a.emit(A64Inst::cmp_imm(Size::W, x9, 1));
        a.b_cond(Cond::Ne, l_lt);
        a.emit(A64Inst::ret());

        a.bind(l_eq);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x9, 1));
        a.emit(A64Inst::ret());

        a.bind(l_lt);
        a.emit(A64Inst::ret());

        let before = a.items.len();
        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), before);
    }

    #[test]
    fn collapses_sxtw_cmp_csel_cmp_before_eq_ne_consumer_into_cmp_ccmp() {
        let mut a = Assembler::new();
        let (x9, x10, x14, x0) = (Gpr::new(9), Gpr::new(10), Gpr::new(14), Gpr::new(0));
        a.emit(A64Inst::sbfx(Size::X, x10, x9, 0, 32)); // sxtw x10, w9
        a.emit(A64Inst::cmp_imm(Size::W, x9, 0));
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::X, x9, x14, x10, Cond::Eq));
        a.emit(A64Inst::cmp_imm(Size::X, x9, 0));
        a.emit(A64Inst::cset(Size::W, x0, Cond::Ne));
        a.emit(movz(x9, 0));
        a.emit(movz(x10, 0));
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();

        let words: Vec<u32> = a
            .items
            .iter()
            .filter_map(|it| match *it {
                Item::Word(w) => Some(w),
                _ => None,
            })
            .collect();
        assert_eq!(words[0], encode(&A64Inst::cmp_imm(Size::W, x9, 0)));
        assert_eq!(
            words[1],
            encode(&A64Inst::CondCompare {
                op: CondCmpOp::Ccmp,
                size: Size::X,
                rn: x14,
                rhs: CcmpRhs::Imm(0),
                nzcv: 0,
                cond: Cond::Eq,
            })
        );
        assert_eq!(words[2], encode(&A64Inst::cset(Size::W, x0, Cond::Ne)));
    }

    #[test]
    fn folds_cmp_zero_cset_lt_to_sign_bit_lsr_and_respects_live_flags() {
        let mut a = Assembler::new();
        let (x9, x14) = (Gpr::new(9), Gpr::new(14));
        a.emit(A64Inst::cmp_imm(Size::X, x9, 0));
        a.emit(A64Inst::cset(Size::W, x14, Cond::Lt));
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), 2);
        let expected = encode(&A64Inst::lsr_imm(Size::X, x14, x9, 63));
        assert!(matches!(a.items[0], Item::Word(w) if w == expected));

        // Live flags after cset must NOT fold.
        let mut b = Assembler::new();
        let lbl = b.new_label();
        b.emit(A64Inst::cmp_imm(Size::X, x9, 0));
        b.emit(A64Inst::cset(Size::W, x14, Cond::Lt));
        b.b_cond(Cond::Eq, lbl);
        b.bind(lbl);
        b.emit(A64Inst::ret());
        let before = b.items.len();
        b.peephole_ordering_and_sign();
        assert_eq!(b.items.len(), before);
    }

    #[test]
    fn drops_redundant_tst_after_cset_across_flag_preserving_eor_and_reuses_cond() {
        let mut a = Assembler::new();
        let (x9, x10, x11, x20, x21) = (
            Gpr::new(9),
            Gpr::new(10),
            Gpr::new(11),
            Gpr::new(20),
            Gpr::new(21),
        );
        a.emit(A64Inst::cset(Size::W, x10, Cond::Lt));
        a.emit(A64Inst::logic_imm(LogicImmOp::Eor, Size::W, x11, x10, 1).unwrap());
        a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x10, 1).unwrap());
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::X, x9, x20, x21, Cond::Ne));
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), 4);
        let expected = encode(&A64Inst::csel(
            CondSelOp::Csel,
            Size::X,
            x9,
            x20,
            x21,
            Cond::Lt,
        ));
        assert!(matches!(a.items[2], Item::Word(w) if w == expected));

        // Negative: if intervening instruction modifies flags, must NOT drop `tst`.
        let mut b = Assembler::new();
        b.emit(A64Inst::cset(Size::W, x10, Cond::Lt));
        b.emit(A64Inst::cmp_imm(Size::W, x11, 0));
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x10, 1).unwrap());
        b.emit(A64Inst::csel(CondSelOp::Csel, Size::X, x9, x20, x21, Cond::Ne));
        b.emit(A64Inst::ret());
        let before = b.items.len();
        b.peephole_ordering_and_sign();
        assert_eq!(b.items.len(), before);

        // When `x10` is unread in the gap and dead afterwards, both `cset` and `tst` drop.
        let mut c = Assembler::new();
        c.emit(A64Inst::cset(Size::W, x10, Cond::Lt));
        c.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x10, 1).unwrap());
        c.emit(A64Inst::csel(CondSelOp::Csel, Size::X, x9, x20, x21, Cond::Ne));
        c.emit(A64Inst::ret());
        c.peephole_ordering_and_sign();
        assert_eq!(c.items.len(), 2);
        assert!(matches!(c.items[0], Item::Word(w) if w == expected));
    }

    #[test]
    fn folds_multi_consumer_cset_tst_chain_and_cset_tbz_branch() {
        // Mirrors `tokio::runtime::context::runtime::enter_runtime`:
        // `cset w9, eq; tst w9, #1; csinc w21, w10, wzr, eq; csel w22, wzr, w11, ne; mov x9, #1`
        let mut a = Assembler::new();
        let (x9, x10, x11, x21, x22) = (
            Gpr::new(9),
            Gpr::new(10),
            Gpr::new(11),
            Gpr::new(21),
            Gpr::new(22),
        );
        a.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap());
        a.emit(A64Inst::csel(CondSelOp::Csinc, Size::W, x21, x10, Gpr::ZR, Cond::Eq));
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::W, x22, Gpr::ZR, x11, Cond::Ne));
        a.emit(movz(x9, 1));
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), 4);
        assert!(matches!(
            a.items[0],
            Item::Word(w) if w == encode(&A64Inst::csel(CondSelOp::Csinc, Size::W, x21, x10, Gpr::ZR, Cond::Ne))
        ));
        assert!(matches!(
            a.items[1],
            Item::Word(w) if w == encode(&A64Inst::csel(CondSelOp::Csel, Size::W, x22, Gpr::ZR, x11, Cond::Eq))
        ));

        // Rule 5: `cset w9, eq; tbz w9, #0, L` -> `b.ne L` (both `cset` and `tbz` collapsed).
        let mut b = Assembler::new();
        let lbl = b.new_label();
        b.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        b.tbz(x9, 0, lbl);
        b.emit(A64Inst::ret());
        b.bind(lbl);
        b.emit(A64Inst::ret());
        b.peephole_ordering_and_sign();
        assert_eq!(b.items.len(), 4);
        assert!(matches!(
            b.items[0],
            Item::Branch { kind: BranchKind::BCond(Cond::Ne), target } if target == lbl
        ));
    }

    #[test]
    fn collapses_mov_zero_sub_and_fuses_negated_shifted_add() {
        let mut a = Assembler::new();
        let (x9, x12, x15) = (Gpr::new(9), Gpr::new(12), Gpr::new(15));
        a.emit(movz(x9, 0));
        a.emit(A64Inst::add_reg(AddSubOp::Sub, Size::X, x9, x9, x12));
        a.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x15,
            rn: x15,
            rm: x9,
            shift: crate::enc::regs::Shift::Lsl,
            amount: 4,
        });
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), 2);
        let expected = encode(&A64Inst::AddSubShifted {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: x15,
            rn: x15,
            rm: x12,
            shift: crate::enc::regs::Shift::Lsl,
            amount: 4,
        });
        assert!(matches!(a.items[0], Item::Word(w) if w == expected));

        // Negative: `rn2 == rd1` (`add x15, x9, x9, lsl #4`) must NOT fuse negation,
        // only fold `mov x9, #0; sub x9, x9, x12` -> `sub x9, xzr, x12`.
        let mut b = Assembler::new();
        b.emit(movz(x9, 0));
        b.emit(A64Inst::add_reg(AddSubOp::Sub, Size::X, x9, x9, x12));
        b.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x15,
            rn: x9,
            rm: x9,
            shift: crate::enc::regs::Shift::Lsl,
            amount: 4,
        });
        b.emit(A64Inst::ret());
        b.peephole_ordering_and_sign();
        assert_eq!(b.items.len(), 3);
        let neg_expected = encode(&A64Inst::add_reg(AddSubOp::Sub, Size::X, x9, Gpr::ZR, x12));
        assert!(matches!(b.items[0], Item::Word(w) if w == neg_expected));
    }

    #[test]
    fn collapses_three_way_ordering_keeping_live_movz_when_only_rc_is_dead() {
        let mut a = Assembler::new();
        let (x5, x9, x10, x11) = (Gpr::new(5), Gpr::new(9), Gpr::new(10), Gpr::new(11));
        let l_eq = a.new_label();
        let l_lt = a.new_label();
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x11, x9));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Ne));
        a.emit(movz(x5, 0xFF)); // x5 <= 7: conservatively live at `ret`
        a.emit(A64Inst::csel(CondSelOp::Csel, Size::W, x9, x5, x10, Cond::Lo));
        a.cbz(Size::W, x9, l_eq);
        a.emit(A64Inst::cmp_imm(Size::W, x9, 1));
        a.b_cond(Cond::Ne, l_lt);
        a.emit(A64Inst::ret());
        a.bind(l_eq);
        a.emit(A64Inst::ret());
        a.bind(l_lt);
        a.emit(A64Inst::ret());

        a.peephole_ordering_and_sign();
        // `cset w10`, `csel w9`, `cmp w9, #1` all dropped; `mov x5, #0xff` kept for soundness.
        assert!(matches!(a.items[1], Item::Word(w) if decode_movz_imm16(w) == Some((5, 0xFF))));
        assert!(matches!(
            a.items[2],
            Item::Branch { kind: BranchKind::BCond(Cond::Eq), target } if target == l_eq
        ));
        assert!(matches!(
            a.items[3],
            Item::Branch { kind: BranchKind::BCond(Cond::Lo), target } if target == l_lt
        ));
    }

    #[test]
    fn folds_sxtb_sxth_x_followed_by_mov_w_same_reg() {
        let mut a = Assembler::new();
        // `sxtb x9, w10; mov w9, w9` -> `sxtb w9, w10`
        a.items.push(Item::Word(0x9340_1C00 | (10 << 5) | 9));
        a.items.push(Item::Word(0x2A00_03E0 | (9 << 16) | 9));
        // `sxth x10, w9; mov w10, w10` -> `sxth w10, w9`
        a.items.push(Item::Word(0x9340_3C00 | (9 << 5) | 10));
        a.items.push(Item::Word(0x2A00_03E0 | (10 << 16) | 10));
        a.emit(A64Inst::ret());
        a.peephole_ordering_and_sign();
        assert_eq!(a.items.len(), 3);
        assert!(matches!(a.items[0], Item::Word(w) if w == (0x1300_1C00 | (10 << 5) | 9)));
        assert!(matches!(a.items[1], Item::Word(w) if w == (0x1300_3C00 | (9 << 5) | 10)));
    }
}
