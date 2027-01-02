//! Additional post-regalloc AArch64 peepholes run at the end of emission:
//!
//! 1. **NEON indexed-element fusion:** fuses `dup.{2s,4s,4h,8h} vT, vM[idx]` +
//!    `{mul,mla,mls,sqdmulh,sqrdmulh} vD, vN, vT` into a single indexed-element
//!    instruction (`VecIndexed`) whenever `vT` is dead after the consumer (and
//!    `vM < v16` for halfword arrangements).
//! 2. **Unsigned add-carry flag fusion:** fuses `add rD, rN, rM; cmp rD, rN;
//!    csel/csinc/csinv/csneg ... lo/hs` (and reversed `cmp rN, rD` with `hi/ls`)
//!    into `adds rD, rN, rM; <flipped hs/lo>` when NZCV is dead after the
//!    conditional select.
//! 3. **Redundant `& 1` / `tst #1` cleanup:** folds back-to-back `and rD, rN, #1`
//!    pairs and forwards `and rD, rN, #1; [indep]; tst rD, #1` to `tst rN, #1`
//!    (dropping the dead `and`).
//! 4. **Immediate add/sub & 24-bit offset combining:** merges consecutive
//!    `add/sub rT, rN, #imm1; add/sub rD, rT, #imm2` when the temporary dies
//!    and folds `movz xD, #imm16; add xD, xBase, xD; add xD, xD, #imm12` into
//!    `add xD, xBase, #hi, lsl #12; add xD, xD, #lo`.

use super::asm::{
    Assembler, BranchKind, Item, Label, RET_WORD, RegEffect, drain_anchors_to, flags_dead_at,
    is_brk_word, is_udf_word, reg_dead_at, word_gpr_effect,
};
use super::encode::encode;
use super::inst::{A64Inst, AddSubOp, VecIndexedOp};
use super::regs::{Gpr, Size, VArr, VReg};
use super::reloc::RelocKind;

/// Decodes `dup.{4h,8h,2s,4s} vT, vM[idx]` -> `(arr, vt, vm, idx)`.
#[inline]
fn decode_vec_dup_elem(w: u32) -> Option<(VArr, u32, u32, u8)> {
    if (w & 0xBFE0_FC00) != 0x0E00_0400 {
        return None;
    }
    let q = (w >> 30) & 1;
    let imm5 = (w >> 16) & 0x1F;
    let vm = (w >> 5) & 0x1F;
    let vt = w & 0x1F;
    if (imm5 & 0b00111) == 0b00100 {
        let arr = if q == 1 { VArr::S4 } else { VArr::S2 };
        let idx = ((imm5 >> 3) & 0b11) as u8;
        Some((arr, vt, vm, idx))
    } else if (imm5 & 0b00011) == 0b00010 {
        let arr = if q == 1 { VArr::H8 } else { VArr::H4 };
        let idx = ((imm5 >> 2) & 0b111) as u8;
        Some((arr, vt, vm, idx))
    } else {
        None
    }
}

/// Decodes integer `three_same` `{mul,mla,mls,sqdmulh,sqrdmulh}` on `4h/8h/2s/4s`.
/// Returns `(indexed_op, reads_rd, arr, rd, rn, rm)`.
#[inline]
fn decode_vec_mul_like(w: u32) -> Option<(VecIndexedOp, bool, VArr, u32, u32, u32)> {
    if (w & 0x9F20_0400) != 0x0E20_0400 {
        return None;
    }
    let q = (w >> 30) & 1;
    let u = (w >> 29) & 1;
    let size = (w >> 22) & 3;
    let rm = (w >> 16) & 0x1F;
    let opcode = (w >> 11) & 0x1F;
    let rn = (w >> 5) & 0x1F;
    let rd = w & 0x1F;
    let arr = match (size, q) {
        (1, 0) => VArr::H4,
        (1, 1) => VArr::H8,
        (2, 0) => VArr::S2,
        (2, 1) => VArr::S4,
        _ => return None,
    };
    let (op, reads_rd) = match (u, opcode) {
        (0, 0b10011) => (VecIndexedOp::Mul, false),
        (0, 0b10010) => (VecIndexedOp::Mla, true),
        (1, 0b10010) => (VecIndexedOp::Mls, true),
        (0, 0b10110) => (VecIndexedOp::Sqdmulh, false),
        (1, 0b10110) => (VecIndexedOp::Sqrdmulh, false),
        _ => return None,
    };
    Some((op, reads_rd, arr, rd, rn, rm))
}

/// Fail-closed vector-register effect of a single encoded AArch64 instruction word.
fn word_vreg_effect(w: u32, v: usize) -> RegEffect {
    if w == 0xD503_201F {
        return RegEffect::None;
    }
    if is_brk_word(w) || is_udf_word(w) {
        return RegEffect::Kill;
    }
    if w == RET_WORD {
        return if (16..=31).contains(&v) {
            RegEffect::Kill
        } else {
            RegEffect::Unknown
        };
    }
    // Pure integer data processing (immediate or register): never touches VRegs.
    if (w & 0x1C00_0000) == 0x1000_0000 || (w & 0x0E00_0000) == 0x0A00_0000 {
        return RegEffect::None;
    }
    // Pure integer load/store (V bit 26 == 0).
    if (w & 0x3F00_0000) == 0x3900_0000
        || (w & 0x3F20_0C00) == 0x3800_0000
        || (w & 0x3F20_0C00) == 0x3820_0800
        || (w & 0x3E00_0000) == 0x2800_0000
    {
        return RegEffect::None;
    }
    let rd = (w & 0x1F) as usize;
    let rn = ((w >> 5) & 0x1F) as usize;
    let rm = ((w >> 16) & 0x1F) as usize;
    // SIMD/FP single load/store (unsigned offset, unscaled, or register offset; V == 1).
    if (w & 0x3F00_0000) == 0x3D00_0000
        || (w & 0x3F20_0C00) == 0x3C00_0000
        || (w & 0x3F20_0C00) == 0x3C20_0800
    {
        let is_load = ((w >> 22) & 1) != 0;
        return if rd != v {
            RegEffect::None
        } else if is_load {
            RegEffect::Kill
        } else {
            RegEffect::Read
        };
    }
    // `dup vD, vN[idx]`.
    if (w & 0xBFE0_FC00) == 0x0E00_0400 {
        return if rn == v {
            RegEffect::Read
        } else if rd == v {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // `dup vD, xN/wN`.
    if (w & 0xBFE0_FC00) == 0x0E00_0C00 {
        return if rd == v {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // `VecShiftImm` (`shl`, `sshr`, `ushr`, `sshll`, `ushll`, `shrn`) and `VecMovi`/`VecFmovImm`.
    if (w & 0x9F80_0400) == 0x0F00_0400 {
        let immh = (w >> 19) & 0xF;
        if immh == 0 {
            let cmode = (w >> 12) & 0xF;
            let is_mov_imm = (cmode & 1) == 0 || cmode >= 0b1100;
            return if !is_mov_imm {
                RegEffect::Unknown
            } else if rd == v {
                RegEffect::Kill
            } else {
                RegEffect::None
            };
        }
        let opcode = (w >> 11) & 0x1F;
        if matches!(opcode, 0b01010 | 0b00000 | 0b10100 | 0b10000) {
            return if rn == v {
                RegEffect::Read
            } else if rd == v {
                RegEffect::Kill
            } else {
                RegEffect::None
            };
        }
    }
    // `three_same` NEON binary ops.
    if (w & 0x9F20_0400) == 0x0E20_0400 {
        if rn == v || rm == v {
            return RegEffect::Read;
        }
        if rd != v {
            return RegEffect::None;
        }
        let u = (w >> 29) & 1;
        let size = (w >> 22) & 3;
        let opcode = (w >> 11) & 0x1F;
        let reads_rd = opcode == 0b10010 // mla / mls
            || (u == 0 && opcode == 0b11001) // fmla / fmls
            || (u == 1 && opcode == 0b00011 && size >= 1); // bsl / bit / bif
        return if reads_rd {
            RegEffect::Read
        } else {
            RegEffect::Kill
        };
    }
    // `VecIndexed` ops (`0x0F00_0000` with bit 10 == 0).
    if (w & 0x9F00_0400) == 0x0F00_0000 {
        let size = (w >> 22) & 3;
        let m_bit = if size >= 2 { ((w >> 20) & 1) << 4 } else { 0 };
        let rm_idx = (((w >> 16) & 0xF) | m_bit) as usize;
        if rn == v || rm_idx == v {
            return RegEffect::Read;
        }
        if rd != v {
            return RegEffect::None;
        }
        let opcode = (w >> 12) & 0xF;
        return if matches!(opcode, 0b0000 | 0b0001 | 0b0100 | 0b0101) {
            RegEffect::Read
        } else {
            RegEffect::Kill
        };
    }
    // `two_misc` NEON unary ops (`rev64`, `cmgt #0`, `abs`, `neg`, `cnt`, `not`, etc.).
    if (w & 0x9F3F_0C00) == 0x0E20_0800 {
        if rn == v {
            return RegEffect::Read;
        }
        if rd != v {
            return RegEffect::None;
        }
        let q = (w >> 30) & 1;
        let opcode = (w >> 12) & 0x1F;
        let preserves_lo64 = q == 1 && matches!(opcode, 0b10010 | 0b10100 | 0b10110);
        return if preserves_lo64 {
            RegEffect::Read
        } else {
            RegEffect::Kill
        };
    }
    RegEffect::Unknown
}

fn vreg_dead_at(items: &[Item], start: usize, v: usize, max_steps: usize) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    while i < items.len() && steps < max_steps {
        match items[i] {
            Item::Word(w) => match word_vreg_effect(w, v) {
                RegEffect::Kill => return true,
                RegEffect::None => {}
                RegEffect::Read | RegEffect::ReadWrite | RegEffect::Unknown => return false,
            },
            Item::Reloc {
                kind: RelocKind::Call26,
                ..
            } if (16..=31).contains(&v) => return true,
            Item::Reloc {
                kind: RelocKind::Page21 | RelocKind::GotLoadPage21 | RelocKind::PageOff12,
                ..
            } => {}
            Item::PoolLoad { dst, .. } => match dst {
                super::asm::PoolDst::S(r)
                | super::asm::PoolDst::D(r)
                | super::asm::PoolDst::Q(r)
                    if r.hw() as usize == v =>
                {
                    return true;
                }
                _ => {}
            },
            _ => return false,
        }
        i += 1;
        steps += 1;
    }
    false
}

/// Checks whether GPR `r` is dead at `start`, following at most one unconditional `b`
/// via `label_targets`.
fn gpr_dead_with_b(
    items: &[Item],
    start: usize,
    r: usize,
    label_targets: &[Option<usize>],
    max_steps: usize,
) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    let mut followed_b = false;
    while i < items.len() && steps < max_steps {
        match items[i] {
            Item::Bind(_) => {
                i += 1;
                continue;
            }
            Item::Branch {
                kind: BranchKind::B,
                target,
            } if !followed_b => {
                if let Some(Some(tgt)) = label_targets.get(target.index() as usize) {
                    followed_b = true;
                    i = *tgt;
                    steps += 1;
                    continue;
                }
                return false;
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
            Item::PoolLoad {
                dst: super::asm::PoolDst::W(g) | super::asm::PoolDst::X(g),
                ..
            } if g.index() as usize == r => return true,
            Item::PoolLoad { .. } => {}
            _ => return false,
        }
        i += 1;
        steps += 1;
    }
    false
}

/// Decodes `and wD, wN, #1` (`is_64 == false`) or `and xD, xN, #1` (`is_64 == true`).
/// Excludes `rd == 31` (`SP`) and `rn == 31` (`ZR`).
#[inline]
fn decode_and_imm1(w: u32) -> Option<(bool, u32, u32)> {
    let is_64 = if (w & 0xFFFF_FC00) == 0x1200_0000 {
        false
    } else if (w & 0xFFFF_FC00) == 0x9240_0000 {
        true
    } else {
        return None;
    };
    let rd = w & 0x1F;
    let rn = (w >> 5) & 0x1F;
    if rd == 31 || rn == 31 {
        return None;
    }
    Some((is_64, rd, rn))
}

/// Decodes `tst wN, #1` (`is_64 == false`) or `tst xN, #1` (`is_64 == true`).
#[inline]
fn decode_tst_imm1(w: u32) -> Option<(bool, u32)> {
    let is_64 = if (w & 0xFFFF_FC1F) == 0x7200_001F {
        false
    } else if (w & 0xFFFF_FC1F) == 0xF240_001F {
        true
    } else {
        return None;
    };
    let rn = (w >> 5) & 0x1F;
    if rn == 31 {
        return None;
    }
    Some((is_64, rn))
}

/// Decodes non-flag-setting `add/sub rD, rN, #imm12` (`lsl12 == 0`), excluding `SP`.
/// Returns `(sf, is_sub, rd, rn, imm12)`.
#[inline]
fn decode_add_sub_imm12(w: u32) -> Option<(u32, bool, u32, u32, i32)> {
    if (w & 0x3FC0_0000) != 0x1100_0000 {
        return None;
    }
    let rd = w & 0x1F;
    let rn = (w >> 5) & 0x1F;
    if rd == 31 || rn == 31 {
        return None;
    }
    let sf = (w >> 31) & 1;
    let is_sub = ((w >> 30) & 1) != 0;
    let imm12 = ((w >> 10) & 0xFFF) as i32;
    Some((sf, is_sub, rd, rn, imm12))
}

/// Attempts to fuse `add + cmp + csel/csinc/csinv/csneg` at `i, i+1, i+2`.
/// Returns `(new_adds_word, new_csel_word)` on success.
#[inline]
fn try_match_add_cmp_carry(items: &[Item], i: usize) -> Option<(u32, u32)> {
    if i + 2 >= items.len() {
        return None;
    }
    let (&Item::Word(w0), &Item::Word(w1), &Item::Word(w2)) =
        (&items[i], &items[i + 1], &items[i + 2])
    else {
        return None;
    };
    // `w1` must be `cmp rn1, rm1` (`subs zr, rn1, rm1`, LSL #0).
    if (w1 & 0x7FE0_FC1F) != 0x6B00_001F {
        return None;
    }
    // `w2` must be `CondSelect` (`csel`/`csinc`/`csinv`/`csneg`).
    if (w2 & 0x3FE0_0800) != 0x1A80_0000 {
        return None;
    }
    let sf1 = (w1 >> 31) & 1;
    let rm1 = (w1 >> 16) & 0x1F;
    let rn1 = (w1 >> 5) & 0x1F;

    // `w0` is either unshifted `add rD, rN, rM` or `add rD, rN, #imm12` (lsl12=0).
    let (sf0, rd0, other_ok_direct, other_ok_rev) = if (w0 & 0x7FE0_FC00) == 0x0B00_0000 {
        let sf = (w0 >> 31) & 1;
        let rm = (w0 >> 16) & 0x1F;
        let rn = (w0 >> 5) & 0x1F;
        let rd = w0 & 0x1F;
        if rd == 31 || rn == 31 || rm == 31 {
            return None;
        }
        let d = rn1 == rd && ((rm1 == rn && rd != rn) || (rm1 == rm && rd != rm));
        let r = rm1 == rd && ((rn1 == rn && rd != rn) || (rn1 == rm && rd != rm));
        (sf, rd, d, r)
    } else if (w0 & 0x7FC0_0000) == 0x1100_0000 {
        let sf = (w0 >> 31) & 1;
        let rn = (w0 >> 5) & 0x1F;
        let rd = w0 & 0x1F;
        if rd == 31 || rn == 31 || rd == rn {
            return None;
        }
        (sf, rd, rn1 == rd && rm1 == rn, rm1 == rd && rn1 == rn)
    } else {
        return None;
    };
    let _ = rd0;
    if sf0 != sf1 || (!other_ok_direct && !other_ok_rev) {
        return None;
    }
    let cond = (w2 >> 12) & 0xF;
    let new_cond = if other_ok_direct {
        match cond {
            2 => 3, // Hs -> Lo
            3 => 2, // Lo -> Hs
            _ => return None,
        }
    } else {
        match cond {
            8 => 2, // Hi -> Hs
            9 => 3, // Ls -> Lo
            _ => return None,
        }
    };
    if !flags_dead_at(items, i + 3, 24) {
        return None;
    }
    let adds_word = w0 | 0x2000_0000;
    let csel_word = (w2 & !0x0000_F000) | (new_cond << 12);
    Some((adds_word, csel_word))
}

/// Attempts to fold `movz xD, #imm16; add xD, xBase, xD; add xD, xD, #imm12` at `i, i+1, i+2`.
/// Returns `(first_add, optional_second_add)`.
#[inline]
fn try_match_movz_add_add(items: &[Item], i: usize) -> Option<(u32, Option<u32>)> {
    if i + 2 >= items.len() {
        return None;
    }
    let (&Item::Word(w0), &Item::Word(w1), &Item::Word(w2)) =
        (&items[i], &items[i + 1], &items[i + 2])
    else {
        return None;
    };
    // `movz xD, #imm16, lsl #0`.
    if (w0 & 0xFFE0_0000) != 0xD280_0000 {
        return None;
    }
    let rd = w0 & 0x1F;
    if rd == 31 {
        return None;
    }
    let imm16 = (w0 >> 5) & 0xFFFF;
    // `add xD, xBase, xD` (or `add xD, xD, xBase`), LSL #0.
    if (w1 & 0xFFE0_FC00) != 0x8B00_0000 || (w1 & 0x1F) != rd {
        return None;
    }
    let rn1 = (w1 >> 5) & 0x1F;
    let rm1 = (w1 >> 16) & 0x1F;
    let base = if rm1 == rd && rn1 != rd {
        rn1
    } else if rn1 == rd && rm1 != rd {
        rm1
    } else {
        return None;
    };
    if base == 31 {
        return None;
    }
    // `add xD, xD, #imm12` (`lsl12 == 0`).
    if (w2 & 0xFFC0_0000) != 0x9100_0000 || (w2 & 0x1F) != rd || ((w2 >> 5) & 0x1F) != rd {
        return None;
    }
    let imm12 = (w2 >> 10) & 0xFFF;
    let off = imm16 + imm12;
    let hi12 = (off >> 12) as u16;
    let lo12 = (off & 0xFFF) as u16;
    let g_rd = Gpr::new(rd as u8);
    let g_base = Gpr::new(base as u8);
    if hi12 == 0 {
        let w = encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: g_rd,
            rn: g_base,
            imm12: lo12,
            lsl12: false,
        });
        Some((w, None))
    } else {
        let w_hi = encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: g_rd,
            rn: g_base,
            imm12: hi12,
            lsl12: true,
        });
        let w_lo = if lo12 == 0 {
            None
        } else {
            Some(encode(&A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd: g_rd,
                rn: g_rd,
                imm12: lo12,
                lsl12: false,
            }))
        };
        Some((w_hi, w_lo))
    }
}

impl Assembler {
    /// Runs the Wave 31 post-regalloc peepholes (NEON indexed fusion, unsigned add-carry
    /// flag fusion, redundant `and #1` / `tst #1` cleanup, and immediate add/offset combining)
    /// with a zero-allocation fast exit when no candidate matches.
    pub fn peephole_extra(&mut self) {
        self.peephole_extra_with_no_alias_sp(0..0);
    }

    pub fn peephole_extra_with_no_alias_sp(&mut self, no_alias_sp: std::ops::Range<u64>) {
        self.peephole_range_and_cmp();
        self.peephole_ordering_and_sign();
        self.peephole_sp_pair_with_no_alias(no_alias_sp);
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Fast zero-allocation pre-scan to avoid touching functions with no candidates.
        let mut has_candidate = false;
        for i in 0..(n - 1) {
            let Item::Word(w0) = self.items[i] else {
                continue;
            };
            if decode_vec_dup_elem(w0).is_some()
                || decode_and_imm1(w0).is_some()
                || decode_add_sub_imm12(w0).is_some()
                || (w0 & 0x7FE0_0000) == 0x5280_0000
                || ((w0 & 0x7FE0_FC00) == 0x0B00_0000
                    && matches!(self.items[i + 1], Item::Word(w1) if (w1 & 0x7FE0_FC1F) == 0x6B00_001F))
            {
                has_candidate = true;
                break;
            }
        }
        if !has_candidate {
            // Also check for back-to-back redundant `cbz rN` with <= 3 intervening non-writing ops.
            for item in self.items.iter().take(n - 1) {
                if matches!(
                    item,
                    Item::Branch {
                        kind: BranchKind::Cbz { nonzero: false, .. },
                        ..
                    }
                ) {
                    has_candidate = true;
                    break;
                }
            }
        }
        if !has_candidate {
            return;
        }

        // Lazy label target map (built only if an `and #1` / `tst #1` liveness check needs it).
        let mut label_targets: Option<Vec<Option<usize>>> = None;
        fn get_label_targets<'a>(
            items: &[Item],
            cache: &'a mut Option<Vec<Option<usize>>>,
        ) -> &'a [Option<usize>] {
            cache.get_or_insert_with(|| {
                let mut max_lbl = 0usize;
                for item in items {
                    if let Item::Bind(l) = *item {
                        max_lbl = max_lbl.max(l.index() as usize + 1);
                    }
                }
                let mut map = vec![None; max_lbl];
                for (idx, item) in items.iter().enumerate() {
                    if let Item::Bind(l) = *item {
                        let mut j = idx + 1;
                        while j < items.len() && matches!(items[j], Item::Bind(_)) {
                            j += 1;
                        }
                        if j < items.len() {
                            map[l.index() as usize] = Some(j);
                        }
                    }
                }
                map
            })
        }

        // Lazy label reference counts (built only if a `cbz` sees an `Item::Bind`).
        let mut label_refs: Option<Vec<u32>> = None;
        fn get_label_refs<'a>(items: &[Item], cache: &'a mut Option<Vec<u32>>) -> &'a [u32] {
            cache.get_or_insert_with(|| {
                let mut max_lbl = 0usize;
                for item in items {
                    if let Item::Bind(l) = *item {
                        max_lbl = max_lbl.max(l.index() as usize + 1);
                    }
                }
                let mut counts = vec![0u32; max_lbl];
                for item in items {
                    match item {
                        Item::Branch { target, .. } | Item::PcRel { target, .. } => {
                            if (target.index() as usize) < counts.len() {
                                counts[target.index() as usize] =
                                    counts[target.index() as usize].saturating_add(1);
                            }
                        }
                        Item::JumpTable { base, targets, .. } => {
                            if (base.index() as usize) < counts.len() {
                                counts[base.index() as usize] =
                                    counts[base.index() as usize].saturating_add(1);
                            }
                            for &t in targets {
                                if (t.index() as usize) < counts.len() {
                                    counts[t.index() as usize] =
                                        counts[t.index() as usize].saturating_add(1);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                counts
            })
        }

        let mut dropped = vec![false; n];
        let mut any_dropped = false;
        let mut i = 0usize;
        while i < n {
            if dropped[i] {
                i += 1;
                continue;
            }
            // 0. Redundant `cbz rN, L1; [0..=4 non-modifying insts or fallthrough-only labels]; cbz rN, L2`.
            if let Item::Branch {
                kind: BranchKind::Cbz { nonzero: false, size, rt },
                ..
            } = self.items[i]
                && rt.index() < 31
            {
                let r = rt.index() as usize;
                let max_j = (i + 5).min(n - 1);
                for (j, is_dropped) in dropped.iter_mut().enumerate().take(max_j + 1).skip(i + 1) {
                    if *is_dropped {
                        continue;
                    }
                    match self.items[j] {
                        Item::Branch {
                            kind: BranchKind::Cbz { nonzero: false, size: size2, rt: rt2 },
                            ..
                        } if rt2 == rt && (size2 == size || size == Size::W) => {
                            *is_dropped = true;
                            any_dropped = true;
                            break;
                        }
                        Item::Bind(lbl) => {
                            let refs = get_label_refs(&self.items, &mut label_refs);
                            if refs.get(lbl.index() as usize).copied().unwrap_or(1) != 0 {
                                break;
                            }
                        }
                        Item::Word(wm)
                            if wm != RET_WORD
                                && matches!(
                                    word_gpr_effect(wm, r),
                                    RegEffect::None | RegEffect::Read
                                ) => {}
                        _ => break,
                    }
                }
                i += 1;
                continue;
            }
            let Item::Word(w0) = self.items[i] else {
                i += 1;
                continue;
            };

            // 0b. Constant `movz wN/xN, #imm16` (lsl #0) + `cbz`/`cbnz`/`tbz`/`tbnz` on `rN`:
            // drop always-false branch, fold always-true branch into unconditional `b`.
            if i + 1 < n
                && !dropped[i + 1]
                && (w0 & 0x7FE0_0000) == 0x5280_0000
                && (w0 & 31) < 31
            {
                let rd = w0 & 31;
                let imm16 = (w0 >> 5) & 0xFFFF;
                let folded = match self.items[i + 1] {
                    Item::Branch {
                        kind: BranchKind::Cbz { nonzero, rt, .. },
                        target,
                    } if rt.index() as u32 == rd => Some(((imm16 != 0) == nonzero, target)),
                    Item::Branch {
                        kind: BranchKind::Tbz { nonzero, rt, bit },
                        target,
                    } if rt.index() as u32 == rd => {
                        let bit_set = bit < 16 && ((imm16 >> bit) & 1) != 0;
                        Some((bit_set == nonzero, target))
                    }
                    _ => None,
                };
                if let Some((taken, target)) = folded {
                    if taken {
                        self.items[i + 1] = Item::Branch { kind: BranchKind::B, target };
                    } else {
                        dropped[i + 1] = true;
                        any_dropped = true;
                    }
                    i += 2;
                    continue;
                }
            }

            // 1. NEON `dup.{2s,4s,4h,8h} vT, vM[idx]` + `{mul,mla,mls,sqdmulh,sqrdmulh}`.
            if i + 1 < n
                && !dropped[i + 1]
                && let Some((arr, vt, vm, idx)) = decode_vec_dup_elem(w0)
                && let Item::Word(w1) = self.items[i + 1]
                && let Some((op, reads_rd, arr1, rd, rn, rm)) = decode_vec_mul_like(w1)
                && arr == arr1
                && (matches!(arr, VArr::S2 | VArr::S4) || vm < 16)
                && (!reads_rd || rd != vt)
            {
                let other = if rm == vt && rn != vt {
                    Some(rn)
                } else if rn == vt && rm != vt {
                    Some(rm)
                } else {
                    None
                };
                if let Some(other_rn) = other
                    && ((!reads_rd && rd == vt) || vreg_dead_at(&self.items, i + 2, vt as usize, 24))
                {
                    let fused = encode(&A64Inst::VecIndexed {
                        op,
                        arr,
                        rd: VReg::new(rd as u8),
                        rn: VReg::new(other_rn as u8),
                        rm: VReg::new(vm as u8),
                        index: idx,
                    });
                    dropped[i] = true;
                    any_dropped = true;
                    self.items[i + 1] = Item::Word(fused);
                    i += 2;
                    continue;
                }
            }

            // 2. Unsigned add-carry fusion: `add + cmp + CondSelect` -> `adds + flipped CondSelect`.
            if let Some((adds_w, csel_w)) = try_match_add_cmp_carry(&self.items, i) {
                self.items[i] = Item::Word(adds_w);
                dropped[i + 1] = true;
                any_dropped = true;
                self.items[i + 2] = Item::Word(csel_w);
                i += 3;
                continue;
            }

            // 3. `movz xD, #imm16; add xD, xBase, xD; add xD, xD, #imm12` -> `add lsl #12 [+ add]`.
            if let Some((w_hi, w_lo)) = try_match_movz_add_add(&self.items, i) {
                self.items[i] = Item::Word(w_hi);
                if let Some(lo) = w_lo {
                    self.items[i + 1] = Item::Word(lo);
                    dropped[i + 2] = true;
                } else {
                    dropped[i + 1] = true;
                    dropped[i + 2] = true;
                }
                any_dropped = true;
                i += 3;
                continue;
            }

            // 4. Redundant `and rD, rN, #1` + (`and rD2, rD, #1` or `[indep]; tst rD, #1`).
            if let Some((is_64, rd0, rn0)) = decode_and_imm1(w0) {
                // 4a. Adjacent `and rD2, rD0, #1`.
                if i + 1 < n
                    && !dropped[i + 1]
                    && let Item::Word(w1) = self.items[i + 1]
                    && let Some((is_64_1, rd1, rn1)) = decode_and_imm1(w1)
                    && is_64 == is_64_1
                    && rn1 == rd0
                {
                    if rd1 == rd0 {
                        dropped[i + 1] = true;
                        any_dropped = true;
                        i += 2;
                        continue;
                    }
                    let lt = get_label_targets(&self.items, &mut label_targets);
                    let rewritten = (w1 & !(0x1F << 5)) | (rn0 << 5);
                    self.items[i + 1] = Item::Word(rewritten);
                    if gpr_dead_with_b(&self.items, i + 2, rd0 as usize, lt, 24) {
                        dropped[i] = true;
                        any_dropped = true;
                    }
                    i += 2;
                    continue;
                }
                // 4b. `and rD0, rN0, #1; [0..=1 indep inst]; tst rD0, #1`.
                let mut matched_tst = None;
                if i + 1 < n
                    && !dropped[i + 1]
                    && let Item::Word(w1) = self.items[i + 1]
                {
                    if let Some((is_64_t, rn_t)) = decode_tst_imm1(w1)
                        && is_64 == is_64_t
                        && rn_t == rd0
                    {
                        matched_tst = Some(i + 1);
                    } else if i + 2 < n
                        && !dropped[i + 2]
                        && let Item::Word(w2) = self.items[i + 2]
                        && let Some((is_64_t, rn_t)) = decode_tst_imm1(w2)
                        && is_64 == is_64_t
                        && rn_t == rd0
                        && word_gpr_effect(w1, rd0 as usize) == RegEffect::None
                        && matches!(
                            word_gpr_effect(w1, rn0 as usize),
                            RegEffect::None | RegEffect::Read
                        )
                    {
                        matched_tst = Some(i + 2);
                    }
                }
                if let Some(tst_idx) = matched_tst {
                    if let Item::Word(wt) = self.items[tst_idx] {
                        self.items[tst_idx] = Item::Word((wt & !(0x1F << 5)) | (rn0 << 5));
                    }
                    let lt = get_label_targets(&self.items, &mut label_targets);
                    if gpr_dead_with_b(&self.items, tst_idx + 1, rd0 as usize, lt, 24) {
                        dropped[i] = true;
                        any_dropped = true;
                    }
                    i = tst_idx + 1;
                    continue;
                }
            }

            // 5. Combine offsets if the second operation overwrites the temporary or it dies soon.
            if i + 1 < n
                && !dropped[i + 1]
                && let Some((sf0, sub0, rd0, rn0, imm0)) = decode_add_sub_imm12(w0)
                && let Item::Word(w1) = self.items[i + 1]
                && let Some((sf1, sub1, rd1, rn1, imm1)) = decode_add_sub_imm12(w1)
                && sf0 == sf1
                && rn1 == rd0
                && (rd1 == rd0 || reg_dead_at(&self.items, i + 2, rd0 as usize, 4))
            {
                let s0 = if sub0 { -imm0 } else { imm0 };
                let s1 = if sub1 { -imm1 } else { imm1 };
                let delta = s0 + s1;
                if (-4095..=4095).contains(&delta) {
                    let size = if sf0 == 1 { Size::X } else { Size::W };
                    let g_rd = Gpr::new(rd1 as u8);
                    let g_rn = Gpr::new(rn0 as u8);
                    if delta == 0 {
                        if rd1 == rn0 && sf0 == 1 {
                            dropped[i] = true;
                            dropped[i + 1] = true;
                        } else {
                            self.items[i] = Item::Word(encode(&A64Inst::mov(size, g_rd, g_rn)));
                            dropped[i + 1] = true;
                        }
                    } else {
                        let op = if delta > 0 {
                            AddSubOp::Add
                        } else {
                            AddSubOp::Sub
                        };
                        self.items[i] = Item::Word(encode(&A64Inst::AddSubImm {
                            op,
                            size,
                            rd: g_rd,
                            rn: g_rn,
                            imm12: delta.unsigned_abs() as u16,
                            lsl12: false,
                        }));
                        dropped[i + 1] = true;
                    }
                    any_dropped = true;
                    i += 2;
                    continue;
                }
            }

            i += 1;
        }

        if !any_dropped {
            return;
        }

        // Compact `self.items` and remap `self.debug_anchors` monotonically in place.
        let mut da_read = 0usize;
        let mut da_write = 0usize;
        let mut write_idx = 0usize;
        for (read_idx, &is_dropped) in dropped.iter().enumerate() {
            if is_dropped {
                drain_anchors_to(
                    &mut self.debug_anchors,
                    &mut da_read,
                    &mut da_write,
                    read_idx as u32,
                    write_idx as u32,
                );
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

    /// Inserts `Item::Align { align: 16 }` before compact (`<= 64` items) innermost hot
    /// backward-branch loop headers after all peepholes, preserving monotonic
    /// `debug_anchors` and raising function alignment.
    pub fn align_hot_loop_headers(&mut self) {
        self.align_hot_loop_headers_with_allow(std::iter::empty(), None, true);
    }

    /// Cold-aware, innermost-only loop header alignment: inserts `Item::Align { align: 16 }`
    /// before compact (`<= 24` items) hot innermost backward-branch loop headers while
    /// skipping cold block targets/sites and outer loops containing an inner backward branch.
    pub fn align_hot_loop_headers_filtered(
        &mut self,
        block_labels: impl IntoIterator<Item = (Label, bool)>,
    ) {
        self.align_hot_loop_headers_with_allow(block_labels, None, true);
    }

    /// Cold-aware, innermost-only loop header alignment that also skips labels where
    /// `allow_label.get(label.index()) == Some(&false)` (avoiding bogus NOP padding
    /// before non-loop merge/epilogue blocks targeted by backward jumps).
    ///
    /// Without `pad_fallthrough` a header is aligned only when the padding is never executed,
    /// behind an instruction that never falls through, or when the whole loop then fits one
    /// 16-byte fetch group. Cores that fetch well from any address, such as Apple's, gain
    /// nothing from longer loops that would pay for running the padding.
    pub fn align_hot_loop_headers_with_allow(
        &mut self,
        block_labels: impl IntoIterator<Item = (Label, bool)>,
        allow_label: Option<&[bool]>,
        pad_fallthrough: bool,
    ) {
        const MAX_ALIGN_LOOP_ITEMS: usize = 24;
        const FETCH_GROUP_ITEMS: usize = 4;
        let n = self.items.len();
        if n < 4 {
            return;
        }
        let mut max_lbl = 0usize;
        let mut has_branch = false;
        for item in &self.items {
            match *item {
                Item::Bind(l) => max_lbl = max_lbl.max(l.index() as usize + 1),
                Item::Branch {
                    kind:
                        BranchKind::B
                        | BranchKind::BCond(_)
                        | BranchKind::Cbz { .. }
                        | BranchKind::Tbz { .. },
                    ..
                } => has_branch = true,
                _ => {}
            }
        }
        if max_lbl == 0 || !has_branch {
            return;
        }
        // 0 = internal/unspecified label, 1 = hot block label, 2 = cold block label.
        let mut lbl_kind = vec![0u8; max_lbl];
        for (lbl, is_cold) in block_labels {
            let idx = lbl.index() as usize;
            if idx < max_lbl {
                if !is_cold {
                    lbl_kind[idx] = 1;
                } else if lbl_kind[idx] == 0 {
                    lbl_kind[idx] = 2;
                }
            }
        }
        let mut bind_pos = vec![usize::MAX; max_lbl];
        let mut bind_cold = vec![false; max_lbl];
        let mut in_cold = false;
        for (idx, item) in self.items.iter().enumerate() {
            if let Item::Bind(l) = *item {
                let li = l.index() as usize;
                match lbl_kind[li] {
                    1 => in_cold = false,
                    2 => in_cold = true,
                    _ => {}
                }
                bind_pos[li] = idx;
                bind_cold[li] = in_cold;
            }
        }
        let mut align_before = vec![false; n];
        let mut any = false;
        // Backward branches are visited in strictly increasing `j` order. Because every
        // earlier backward branch `m` satisfies `start_m < j_m`, `start_m > start_k` holds
        // for some `m < k` iff `start_k < start_m < j_m < j_k` (i.e. strictly nested inner loop).
        let mut max_prev_start: Option<usize> = None;
        in_cold = false;
        for (j, item) in self.items.iter().enumerate() {
            match *item {
                Item::Bind(l) => match lbl_kind[l.index() as usize] {
                    1 => in_cold = false,
                    2 => in_cold = true,
                    _ => {}
                },
                Item::Branch {
                    kind:
                        BranchKind::B
                        | BranchKind::BCond(_)
                        | BranchKind::Cbz { .. }
                        | BranchKind::Tbz { .. },
                    target,
                } => {
                    let ti = target.index() as usize;
                    if allow_label.is_some_and(|al| al.get(ti) == Some(&false)) {
                        continue;
                    }
                    let pos = bind_pos.get(ti).copied().unwrap_or(usize::MAX);
                    if pos < j {
                        let target_cold = bind_cold.get(ti).copied().unwrap_or(false);
                        if !in_cold && !target_cold {
                            let mut start = pos;
                            while start > 0 && matches!(self.items[start - 1], Item::Bind(_)) {
                                start -= 1;
                            }
                            let has_inner = max_prev_start.is_some_and(|s| s > start);
                            if !has_inner
                                && j - pos <= MAX_ALIGN_LOOP_ITEMS
                                && start > 0
                                && !matches!(self.items[start - 1], Item::Align { .. })
                                && (pad_fallthrough
                                    || j - pos <= FETCH_GROUP_ITEMS
                                    || never_falls_through(&self.items[start - 1]))
                            {
                                align_before[start] = true;
                                any = true;
                            }
                            max_prev_start =
                                Some(max_prev_start.map_or(start, |s| s.max(start)));
                        }
                    }
                }
                _ => {}
            }
        }
        if !any {
            return;
        }
        self.align = self.align.max(16);
        let extra = align_before.iter().filter(|&&b| b).count();
        let old_items = std::mem::replace(&mut self.items, Vec::with_capacity(n + extra));
        let mut da_read = 0usize;
        let mut da_write = 0usize;
        for (read_idx, item) in old_items.into_iter().enumerate() {
            if align_before[read_idx] {
                self.items.push(Item::Align { align: 16 });
            }
            let write_idx = self.items.len();
            drain_anchors_to(
                &mut self.debug_anchors,
                &mut da_read,
                &mut da_write,
                read_idx as u32,
                write_idx as u32,
            );
            self.items.push(item);
        }
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            u32::MAX,
            self.items.len() as u32,
        );
        self.debug_anchors.truncate(da_write);
    }
}

/// Whether control never reaches the item behind `item` by falling through.
fn never_falls_through(item: &Item) -> bool {
    match item {
        Item::Branch { kind, .. } => matches!(kind, BranchKind::B),
        Item::Word(w) | Item::PinnedWord(w) => {
            let is_ret = w & 0xFFFF_FC1F == 0xD65F_0000;
            let is_br = w & 0xFFFF_FC1F == 0xD61F_0000;
            is_ret || is_br || super::asm::is_brk_word(*w) || super::asm::is_udf_word(*w)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::inst::{
        AddrMode, CondSelOp, LdStOp, LogicImmOp, MovWideOp, PairMode, PairOp, VecBinOp, VecShiftOp,
    };
    use crate::enc::regs::{Cond, FpMemSize, Shift};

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
    fn fuses_neon_dup_elem_into_indexed_with_liveness_and_v16_guards() {
        let (v16, v17, v18, v19, v2) = (
            VReg::new(16),
            VReg::new(17),
            VReg::new(18),
            VReg::new(19),
            VReg::new(2),
        );
        let mut a = Assembler::new();
        // 1. `dup.2s v17, v18[0]; sqdmulh.2s v17, v16, v17` -> fused (rd == vt).
        a.mark_debug_inst(1);
        a.emit(A64Inst::VecDupElement { arr: VArr::S2, rd: v17, rn: v18, index: 0 });
        a.mark_debug_inst(2);
        a.emit(A64Inst::vec(VecBinOp::Sqdmulh, VArr::S2, v17, v16, v17));
        // 2. `dup.2s v18, v18[1]; mla.2s v16, v17, v18` followed by `ldr d18` -> fused (v18 killed).
        a.emit(A64Inst::VecDupElement { arr: VArr::S2, rd: v18, rn: v18, index: 1 });
        a.emit(A64Inst::vec(VecBinOp::Mla, VArr::S2, v16, v17, v18));
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushll, arr: VArr::H4, rd: v16, rn: v16, shift: 0 });
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::D,
            rt: v18,
            rn: Gpr::new(8),
            mode: AddrMode::Scaled(40),
        });
        // 3. `dup.8h v17, v18[0]; sqdmulh.8h v19, v16, v17` -> MUST NOT fuse (v18 >= 16 on .8h).
        a.emit(A64Inst::VecDupElement { arr: VArr::H8, rd: v17, rn: v18, index: 0 });
        a.emit(A64Inst::vec(VecBinOp::Sqdmulh, VArr::H8, v19, v16, v17));
        // 4. `dup.8h v17, v2[3]; mul.8h v19, v16, v17` followed by `dup.8h v17` -> fuses (v2 < 16).
        a.emit(A64Inst::VecDupElement { arr: VArr::H8, rd: v17, rn: v2, index: 3 });
        a.emit(A64Inst::vec(VecBinOp::Mul, VArr::H8, v19, v16, v17));
        // 5. `dup.4s v17, v18[1]; mul.4s v19, v16, v17; add.4s v16, v17, v19` -> MUST NOT fuse (v17 live!).
        a.emit(A64Inst::VecDupElement { arr: VArr::S4, rd: v17, rn: v18, index: 1 });
        a.emit(A64Inst::vec(VecBinOp::Mul, VArr::S4, v19, v16, v17));
        a.emit(A64Inst::vec(VecBinOp::Add, VArr::S4, v16, v17, v19));
        a.emit(A64Inst::ret());

        a.peephole_extra();
        let out = a.finish().expect("assemble");
        let ws: Vec<u32> = out
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Started with 14 insts; 3 `dup`s fused -> 11 insts.
        assert_eq!(ws.len(), 11, "expected 3 NEON dup fusions: {ws:#x?}");
        assert_eq!(
            ws[0],
            encode(&A64Inst::VecIndexed {
                op: VecIndexedOp::Sqdmulh,
                arr: VArr::S2,
                rd: v17,
                rn: v16,
                rm: v18,
                index: 0,
            })
        );
        assert_eq!(
            ws[1],
            encode(&A64Inst::VecIndexed {
                op: VecIndexedOp::Mla,
                arr: VArr::S2,
                rd: v16,
                rn: v17,
                rm: v18,
                index: 1,
            })
        );
        assert_eq!(
            ws[6],
            encode(&A64Inst::VecIndexed {
                op: VecIndexedOp::Mul,
                arr: VArr::H8,
                rd: v19,
                rn: v16,
                rm: v2,
                index: 3,
            })
        );
        assert!(
            out.debug_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug anchors must stay strictly increasing"
        );
    }

    #[test]
    fn fuses_add_cmp_carry_and_respects_live_flags_guard() {
        let (x9, x12, x13, x14, w7) = (
            Gpr::new(9),
            Gpr::new(12),
            Gpr::new(13),
            Gpr::new(14),
            Gpr::new(7),
        );
        let mut a = Assembler::new();
        // 1. `add x9, x12, x9; cmp x9, x12; cinc x14, x14, lo` -> `adds x9, x12, x9; cinc x14, x14, hs`.
        a.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x9,
            rn: x12,
            rm: x9,
            shift: Shift::Lsl,
            amount: 0,
        });
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x9, x12));
        a.emit(A64Inst::CondSelect {
            op: CondSelOp::Csinc,
            size: Size::X,
            rd: x14,
            rn: x14,
            rm: x14,
            cond: Cond::Hs, // `cinc x14, x14, lo`
        });
        // 2. `add x9, x13, x12; cmp x9, x13; cset w7, lo` followed by `cmp x12, x13` -> fuses.
        a.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x9,
            rn: x13,
            rm: x12,
            shift: Shift::Lsl,
            amount: 0,
        });
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x9, x13));
        a.emit(A64Inst::cset(Size::W, w7, Cond::Lo));
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x12, x13));
        // 3. Guard: live second `cset` reading NZCV must block fusion.
        a.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x9,
            rn: x13,
            rm: x12,
            shift: Shift::Lsl,
            amount: 0,
        });
        a.emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, Gpr::ZR, x9, x13));
        a.emit(A64Inst::cset(Size::W, w7, Cond::Lo));
        a.emit(A64Inst::cset(Size::W, Gpr::new(6), Cond::Eq));
        a.emit(A64Inst::ret());

        a.peephole_extra();
        let ws = words(a);
        // 12 insts - 2 fused `cmp`s = 10 insts.
        assert_eq!(ws.len(), 10, "expected 2 add+cmp fusions: {ws:#x?}");
        assert_eq!(
            ws[0],
            encode(&A64Inst::AddSubShifted {
                op: AddSubOp::Adds,
                size: Size::X,
                rd: x9,
                rn: x12,
                rm: x9,
                shift: Shift::Lsl,
                amount: 0,
            })
        );
        assert_eq!(
            ws[1],
            encode(&A64Inst::CondSelect {
                op: CondSelOp::Csinc,
                size: Size::X,
                rd: x14,
                rn: x14,
                rm: x14,
                cond: Cond::Lo, // `cinc x14, x14, hs`
            })
        );
        assert_eq!(ws[3], encode(&A64Inst::cset(Size::W, w7, Cond::Hs)));
    }

    #[test]
    fn cleans_and_imm1_and_combines_add_sub_and_movz_add_add() {
        let (x8, x9, x10, x14) = (Gpr::new(8), Gpr::new(9), Gpr::new(10), Gpr::new(14));
        let mut a = Assembler::new();
        let target = a.new_label();
        // 1. `and w9, w9, #1; and w14, w9, #1; b target` (w9 killed at target) -> drops first `and`.
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x14, x9, 1).unwrap());
        a.b(target);
        a.bind(target);
        // 2. `add w9, w10, #0x11; sub w9, w9, #2` -> `add w9, w10, #0xf`.
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::W, x9, x10, 0x11));
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::W, x9, x9, 2));
        // 3. `and w9, w14, #1; movz x10, #0x11; tst w9, #1` -> drops `and`, tests `w14`.
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x14, 1).unwrap());
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x10, imm16: 0x11, shift: 0 });
        a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap());
        // 4. `movz x9, #0x1c40; add x9, x8, x9; add x9, x9, #0xa28` -> `add x9, x8, #2, lsl #12; add x9, x9, #0x668`.
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0x1c40, shift: 0 });
        a.emit(A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x9,
            rn: x8,
            rm: x9,
            shift: Shift::Lsl,
            amount: 0,
        });
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 0xa28));
        a.emit(A64Inst::ldst(LdStOp::LdrX, x10, x9, AddrMode::Scaled(0)));
        a.emit(A64Inst::ret());

        a.peephole_extra();
        let ws = words(a);
        // 13 insts - 4 eliminated (and #1, sub #2, and #1 before tst, movz+add+add -> 2) = 9 insts.
        assert_eq!(ws.len(), 9, "expected 4 eliminated insts: {ws:#x?}");
        assert_eq!(ws[0], encode(&A64Inst::logic_imm(LogicImmOp::And, Size::W, x14, x9, 1).unwrap()));
        assert_eq!(ws[2], encode(&A64Inst::add_imm(AddSubOp::Add, Size::W, x9, x10, 0xf)));
        assert_eq!(ws[4], encode(&A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x14, 1).unwrap()));
        assert_eq!(
            ws[5],
            encode(&A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd: x9,
                rn: x8,
                imm12: 2,
                lsl12: true,
            })
        );
        assert_eq!(ws[6], encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 0x668)));
    }

    #[test]
    fn combines_offsets_into_the_final_register_when_the_temporary_dies() {
        let (x0, x9, x21) = (Gpr::new(0), Gpr::new(9), Gpr::new(21));
        let mut a = Assembler::new();
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 0x80));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x9, 0x250));
        a.bl_sym(crate::enc::SymRef(0), 0);
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x9, x0, 2));
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x21, x9, 16));
        let overwrite = A64Inst::add_reg(AddSubOp::Add, Size::X, x9, x0, x21);
        a.emit(overwrite);
        a.peephole_extra();
        let ws = words(a);
        assert_eq!(ws.len(), 4);
        assert_eq!(ws[0], encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x9, 0x2d0)));
        assert_eq!(ws[2], encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, x21, x0, 18)));
        assert_eq!(ws[3], encode(&overwrite));
    }

    #[test]
    fn cancelling_offsets_preserve_the_final_width_and_destination() {
        let (x0, x9) = (Gpr::new(0), Gpr::new(9));
        for size in [Size::X, Size::W] {
            let mut a = Assembler::new();
            a.emit(A64Inst::add_imm(AddSubOp::Add, size, x9, x0, 8));
            a.emit(A64Inst::add_imm(AddSubOp::Sub, size, x0, x9, 8));
            a.emit(A64Inst::ret());
            a.peephole_extra();
            let mut expected = Vec::new();
            if size == Size::W {
                expected.push(encode(&A64Inst::mov(Size::W, x0, x0)));
            }
            expected.push(encode(&A64Inst::ret()));
            assert_eq!(words(a), expected);
        }
    }

    #[test]
    fn keeps_offset_temporary_when_read_before_overwrite_or_passed_to_call() {
        let (x0, x1, x9) = (Gpr::new(0), Gpr::new(1), Gpr::new(9));
        let mut a = Assembler::new();
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x0, 8));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x1, x9, 16));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, x9, x9, x1));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x9, 8));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x1, x0, 16));
        a.bl_sym(crate::enc::SymRef(0), 0);
        a.peephole_extra();
        assert_eq!(words(a).len(), 6);
    }

    #[test]
    fn cbz_keeps_empty_slice_guard_after_register_reuse() {
        let (x9, x10, x11) = (Gpr::new(9), Gpr::new(10), Gpr::new(11));
        // The first CBZ checks the hash bucket pointer. The LDP then uses
        // that pointer as its base and replaces it with the Vec length.
        let pair = A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: x10,
            rt2: x9,
            rn: x9,
            mode: PairMode::Offset,
            offset: -16,
        };
        let scale = A64Inst::lsl_imm(Size::X, x9, x9, 4);
        let end = A64Inst::add_reg(AddSubOp::Add, Size::X, x11, x10, x9);
        let sub = A64Inst::add_imm(AddSubOp::Sub, Size::W, x9, x9, 1);
        for (gap, keep) in [
            (&[pair, scale, end][..], true),
            (&[pair][..], true),
            (&[scale][..], true),
            (&[sub][..], true),
            (&[end][..], false),
        ] {
            let mut a = Assembler::new();
            let absent = a.new_label();
            let empty = a.new_label();
            a.cbz(Size::X, x9, absent);
            for &inst in gap {
                a.emit(inst);
            }
            a.cbz(Size::X, x9, empty);
            a.bind(absent);
            a.bind(empty);
            a.peephole_extra();
            let has_guard = a.items.iter().any(|it| {
                matches!(it, Item::Branch { kind: BranchKind::Cbz { .. }, target } if *target == empty)
            });
            assert_eq!(has_guard, keep, "intervening instructions: {gap:?}");
        }
    }

    #[test]
    fn tst_forwarding_keeps_the_saved_bit_when_the_source_changes() {
        let (x9, x10) = (Gpr::new(9), Gpr::new(10));
        let mut a = Assembler::new();
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 1).unwrap());
        a.emit(A64Inst::lsl_imm(Size::X, x9, x9, 1));
        let test = A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x10, 1).unwrap();
        a.emit(test);
        a.emit(A64Inst::ret());
        a.peephole_extra();
        assert!(words(a).contains(&encode(&test)));
    }

    #[test]
    fn dedups_cbz_across_fallthrough_label_and_drops_movz_zero_cbnz() {
        let (x1, x9, x19, x20, x21) = (
            Gpr::new(1),
            Gpr::new(9),
            Gpr::new(19),
            Gpr::new(20),
            Gpr::new(21),
        );
        let mut a = Assembler::new();
        let l_done = a.new_label();
        let l_fallthrough = a.new_label();
        let l_joined = a.new_label();
        let l_dead = a.new_label();
        // 1. Fallthrough-only label between duplicate `cbz x20`: drop the second `cbz`.
        a.cbz(Size::X, x20, l_done);
        a.bind(l_fallthrough);
        a.emit(A64Inst::ldst(LdStOp::LdrX, x9, x21, AddrMode::Scaled(8)));
        a.cbz(Size::X, x20, l_done);
        // 2. Referenced label between two `cbz x20`: MUST keep the second `cbz`.
        a.b(l_joined);
        a.cbz(Size::X, x20, l_done);
        a.bind(l_joined);
        a.cbz(Size::X, x20, l_done);
        // 3. `movz x1, #0; cbnz x1, l_dead` -> drop `cbnz`; `movz x9, #1; tbnz w9, #0, l_done` -> `b l_done`.
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x1, imm16: 0, shift: 0 });
        a.cbnz(Size::X, x1, l_dead);
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 1, shift: 0 });
        a.tbnz(x9, 0, l_done);
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        a.tbnz(x9, 0, l_dead);
        a.bind(l_done);
        a.bind(l_dead);
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, x9, x19, x20));
        a.emit(A64Inst::ret());

        a.peephole_extra();
        let cbz_count = a
            .items
            .iter()
            .filter(|it| matches!(it, Item::Branch { kind: BranchKind::Cbz { .. } | BranchKind::Tbz { .. }, .. }))
            .count();
        let b_to_done = a
            .items
            .iter()
            .filter(|it| matches!(it, Item::Branch { kind: BranchKind::B, target } if *target == l_done))
            .count();
        // Kept: first `cbz` (1) + pre-`l_joined` `cbz` (2) + post-`l_joined` `cbz` (3) = 3.
        // Folded: `movz #1; tbnz #0` -> `b l_done`; dropped: dup `cbz`, dead `cbnz`, dead `tbnz`.
        assert_eq!(cbz_count, 3);
        assert_eq!(b_to_done, 1);
    }

    #[test]
    fn aligns_tight_hot_loop_headers_to_16_bytes_with_monotonic_debug_anchors() {
        let (x0, x1) = (Gpr::new(0), Gpr::new(1));
        let mut a = Assembler::new();
        let hdr = a.new_label();
        a.mark_debug_inst(1);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a.bind(hdr);
        a.mark_debug_inst(2);
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
        a.cbnz(Size::X, x1, hdr);
        a.emit(A64Inst::ret());

        a.align_hot_loop_headers();
        let out = a.finish().expect("assemble");
        assert_eq!(out.align, 16);
        let hdr_off = out.label_offset(hdr).expect("hdr offset");
        assert_eq!(hdr_off % 16, 0, "loop header must be 16-byte aligned (got {hdr_off})");
        assert!(
            out.debug_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug anchors must stay strictly increasing"
        );
    }

    #[test]
    fn executed_padding_is_only_for_loops_that_fit_one_fetch_group() {
        let x1 = Gpr::new(1);
        let build = |entered_by_jump: bool, pad_fallthrough: bool, body: usize| {
            let mut a = Assembler::new();
            let hdr = a.new_label();
            let other = a.new_label();
            if entered_by_jump {
                a.cbz(Size::X, x1, hdr);
                a.b(other);
            } else {
                a.cbz(Size::X, x1, other);
            }
            a.bind(hdr);
            for _ in 0..body {
                a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
            }
            a.cbnz(Size::X, x1, hdr);
            a.bind(other);
            a.emit(A64Inst::ret());
            a.align_hot_loop_headers_with_allow(std::iter::empty(), None, pad_fallthrough);
            a.items.iter().any(|it| matches!(it, Item::Align { .. }))
        };
        assert!(build(false, true, 8));
        assert!(!build(false, false, 8));
        assert!(build(true, false, 8));
        assert!(build(false, false, 3), "the loop fits one fetch group");
        assert!(!build(false, false, 4));
    }

    #[test]
    fn align_hot_loop_headers_filtered_skips_cold_outer_and_large_loops() {
        let (x0, x1, x2) = (Gpr::new(0), Gpr::new(1), Gpr::new(2));

        // 1. Cold block loop (both direct and internal label) + cold-to-hot retry branch:
        //    none may align or raise function align above 4.
        let mut a_cold = Assembler::new();
        let hot_entry = a_cold.new_label();
        let cold_loop = a_cold.new_label();
        let cold_inner = a_cold.new_label();
        a_cold.bind(hot_entry);
        a_cold.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_cold.cbz(Size::X, x1, cold_loop);
        a_cold.emit(A64Inst::ret());
        a_cold.bind(cold_loop);
        a_cold.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
        a_cold.cbnz(Size::X, x1, cold_loop);
        a_cold.bind(cold_inner);
        a_cold.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x2, x2, 1));
        a_cold.cbnz(Size::X, x2, cold_inner);
        a_cold.b(hot_entry);
        a_cold.align_hot_loop_headers_filtered([(hot_entry, false), (cold_loop, true)]);
        assert!(
            !a_cold.items.iter().any(|it| matches!(it, Item::Align { .. })),
            "cold block loops and cold-to-hot retries must not emit Item::Align"
        );
        let out_cold = a_cold.finish().expect("assemble cold");
        assert_eq!(out_cold.align, 4);

        // 2. Cold block followed by a hot block: hot loop after cold block still aligns.
        let mut a_mixed = Assembler::new();
        let c_blk = a_mixed.new_label();
        let h_blk = a_mixed.new_label();
        a_mixed.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_mixed.bind(c_blk);
        a_mixed.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
        a_mixed.cbnz(Size::X, x1, c_blk);
        a_mixed.bind(h_blk);
        a_mixed.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x2, x2, 1));
        a_mixed.cbnz(Size::X, x2, h_blk);
        a_mixed.emit(A64Inst::ret());
        a_mixed.align_hot_loop_headers_filtered([(c_blk, true), (h_blk, false)]);
        let align_count = a_mixed
            .items
            .iter()
            .filter(|it| matches!(it, Item::Align { align: 16 }))
            .count();
        assert_eq!(align_count, 1, "only hot loop header should be aligned");
        let out_mixed = a_mixed.finish().expect("assemble mixed");
        assert_eq!(out_mixed.align, 16);
        assert_eq!(out_mixed.label_offset(h_blk).unwrap() % 16, 0);
        assert_eq!(out_mixed.label_offset(c_blk).unwrap(), 4);

        // 3. Nested loops: only the compact innermost loop gets 16B alignment; outer is skipped.
        let mut a_nest = Assembler::new();
        let outer = a_nest.new_label();
        let inner = a_nest.new_label();
        a_nest.mark_debug_inst(1);
        a_nest.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_nest.bind(outer);
        a_nest.mark_debug_inst(2);
        a_nest.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x2, x1, 0));
        a_nest.bind(inner);
        a_nest.mark_debug_inst(3);
        a_nest.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x2, x2, 1));
        a_nest.cbnz(Size::X, x2, inner);
        a_nest.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
        a_nest.cbnz(Size::X, x1, outer);
        a_nest.emit(A64Inst::ret());
        a_nest.align_hot_loop_headers();
        let align_positions: Vec<usize> = a_nest
            .items
            .iter()
            .enumerate()
            .filter_map(|(idx, it)| matches!(it, Item::Align { align: 16 }).then_some(idx))
            .collect();
        assert_eq!(align_positions.len(), 1, "only inner loop should emit Item::Align");
        assert!(
            matches!(a_nest.items[align_positions[0] + 1], Item::Bind(l) if l == inner),
            "Item::Align must precede inner loop header, not outer"
        );
        let out_nest = a_nest.finish().expect("assemble nested");
        assert_eq!(out_nest.align, 16);
        assert_eq!(out_nest.label_offset(inner).unwrap() % 16, 0);
        assert_eq!(out_nest.label_offset(outer).unwrap(), 4);
        assert!(
            out_nest.debug_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug anchors must stay strictly increasing"
        );

        // 4. Loop body > 24 items is NOT aligned; <= 24 items IS aligned.
        let mut a_big = Assembler::new();
        let big_hdr = a_big.new_label();
        a_big.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_big.bind(big_hdr);
        for _ in 0..25 {
            a_big.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        }
        a_big.cbnz(Size::X, x1, big_hdr);
        a_big.emit(A64Inst::ret());
        a_big.align_hot_loop_headers();
        let out_big = a_big.finish().expect("assemble big");
        assert_eq!(out_big.align, 4, "loop > 24 items must not be aligned");

        let mut a_eq24 = Assembler::new();
        let eq24_hdr = a_eq24.new_label();
        a_eq24.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_eq24.bind(eq24_hdr);
        for _ in 0..23 {
            a_eq24.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        }
        a_eq24.cbnz(Size::X, x1, eq24_hdr);
        a_eq24.emit(A64Inst::ret());
        a_eq24.align_hot_loop_headers();
        let out_eq24 = a_eq24.finish().expect("assemble eq24");
        assert_eq!(out_eq24.align, 16, "loop with j - pos == 24 must be aligned");
        assert_eq!(out_eq24.label_offset(eq24_hdr).unwrap() % 16, 0);

        // 5. Multi-backedge single hot loop (same header) is still innermost and aligned.
        let mut a_multi = Assembler::new();
        let m_hdr = a_multi.new_label();
        a_multi.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        a_multi.bind(m_hdr);
        a_multi.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x1, x1, 1));
        a_multi.cbnz(Size::X, x1, m_hdr);
        a_multi.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, x2, x2, 1));
        a_multi.cbnz(Size::X, x2, m_hdr);
        a_multi.emit(A64Inst::ret());
        a_multi.align_hot_loop_headers();
        let out_multi = a_multi.finish().expect("assemble multi");
        assert_eq!(out_multi.align, 16);
        assert_eq!(out_multi.label_offset(m_hdr).unwrap() % 16, 0);
    }

    #[test]
    fn cold_function_and_cold_block_loops_keep_align_4_end_to_end() {
        use crate::enc::SymRef;
        use crate::{ModuleCtx, compile_module_with_opt};
        use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, TypeId};
        use wz_target::{OptLevel, TargetSpec};

        let compile_loop = |func_cold: bool, loop_block_cold: bool| {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "loop_align_fn",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                let hdr = fb.create_block();
                let exit = fb.create_block();
                if loop_block_cold {
                    fb.set_block_cold(hdr, true);
                }
                fb.switch_to_block(entry);
                let (n, init) = (fb.param(0), fb.param(1));
                let c1 = fb.const_int(TypeId::I64, 1);
                let c0 = fb.const_int(TypeId::I64, 0);
                let enter = fb.icmp(ICmpPred::Ne, n, c0);
                fb.branch(enter, hdr, exit);
                fb.switch_to_block(hdr);
                let (p_i, i) = fb.phi(TypeId::I64, &[(entry, n)]);
                let (p_a, a) = fb.phi(TypeId::I64, &[(entry, init)]);
                let na = fb.add(a, i);
                let ni = fb.sub(i, c1);
                fb.add_phi_incoming(p_i, hdr, ni);
                fb.add_phi_incoming(p_a, hdr, na);
                let cont = fb.icmp(ICmpPred::Ne, ni, c0);
                fb.branch(cont, hdr, exit);
                fb.switch_to_block(exit);
                let (_, res) = fb.phi(TypeId::I64, &[(entry, init), (hdr, na)]);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut m = mb.finish();
            let f = m.defined_func_mut(fid).unwrap();
            f.meta.opt_level = wz_ir::OptLevel::Aggressive;
            f.meta.cold = func_cold;
            let ctx = ModuleCtx {
                func_syms: &[SymRef(0)],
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
            compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).expect("compile")
        };

        let hot = compile_loop(false, false);
        assert_eq!(hot.functions[0].align, 16, "hot compact loop at -O3 must align to 16");

        let cold_fn = compile_loop(true, false);
        assert_eq!(cold_fn.functions[0].align, 4, "cold function must keep align == 4");

        let cold_blk = compile_loop(false, true);
        assert_eq!(cold_blk.functions[0].align, 4, "cold-block loop must keep align == 4");
    }

    #[test]
    fn redundant_cbz_rule_preserves_second_cbz_after_read_modify_write() {
        use crate::enc::{
            AddSubOp, AddrMode, Cond, CondSelOp, DataProc3Op, LdStOp, LogicImmOp, MovWideOp,
            PairMode, PairOp, RegExtend,
        };
        let (x9, x10, x11) = (Gpr::new(9), Gpr::new(10), Gpr::new(11));

        let rmw_insts: &[(&str, A64Inst)] = &[
            (
                "ldr x9, [x9, #0x78]",
                A64Inst::ldst(LdStOp::LdrX, x9, x9, AddrMode::Scaled(0x78)),
            ),
            (
                "ldr x9, [x9, x10]",
                A64Inst::ldst(
                    LdStOp::LdrX,
                    x9,
                    x9,
                    AddrMode::Reg { rm: x10, extend: RegExtend::Lsl, shifted: false },
                ),
            ),
            (
                "ldp x9, x10, [x9, #0]",
                A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: x9,
                    rt2: x10,
                    rn: x9,
                    mode: PairMode::Offset,
                    offset: 0,
                },
            ),
            (
                "ldp x10, x9, [x9, #0]",
                A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: x10,
                    rt2: x9,
                    rn: x9,
                    mode: PairMode::Offset,
                    offset: 0,
                },
            ),
            ("add x9, x9, #1", A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 1)),
            (
                "and x9, x9, #0xff",
                A64Inst::logic_imm(LogicImmOp::And, Size::X, x9, x9, 0xff).unwrap(),
            ),
            ("lsr x9, x9, #1", A64Inst::lsr_imm(Size::X, x9, x9, 1)),
            (
                "movk x9, #1, lsl #16",
                A64Inst::MovWide { op: MovWideOp::Movk, size: Size::X, rd: x9, imm16: 1, shift: 16 },
            ),
            ("add x9, x9, x10", A64Inst::add_reg(AddSubOp::Add, Size::X, x9, x9, x10)),
            (
                "csel x9, x9, x10, eq",
                A64Inst::csel(CondSelOp::Csel, Size::X, x9, x9, x10, Cond::Eq),
            ),
            (
                "madd x9, x9, x10, x11",
                A64Inst::DataProc3 {
                    op: DataProc3Op::Madd,
                    size: Size::X,
                    rd: x9,
                    rn: x9,
                    rm: x10,
                    ra: x11,
                },
            ),
        ];

        for &(label, inst) in rmw_insts {
            assert_eq!(
                word_gpr_effect(encode(&inst), 9),
                RegEffect::ReadWrite,
                "{label} must report RegEffect::ReadWrite on x9"
            );
            let mut a = Assembler::new();
            let l1 = a.new_label();
            let l2 = a.new_label();
            a.cbz(Size::X, x9, l1);
            a.emit(inst);
            a.cbz(Size::X, x9, l2);
            a.emit(A64Inst::ret());
            a.bind(l1);
            a.emit(A64Inst::ret());
            a.bind(l2);
            a.emit(A64Inst::ret());
            a.peephole_extra();
            let cbz_count = a
                .items
                .iter()
                .filter(|it| matches!(it, Item::Branch { kind: BranchKind::Cbz { .. }, .. }))
                .count();
            assert_eq!(
                cbz_count, 2,
                "redundant cbz rule must NOT drop second cbz after `{label}`"
            );
        }

        // Control: true read-only use of x9 still allows dropping the duplicate `cbz x9`.
        let mut a = Assembler::new();
        let l1 = a.new_label();
        let l2 = a.new_label();
        a.cbz(Size::X, x9, l1);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x9, 0x78));
        a.emit(A64Inst::ldst(LdStOp::LdrX, x10, x9, AddrMode::Scaled(0x78)));
        a.cbz(Size::X, x9, l2);
        a.emit(A64Inst::ret());
        a.bind(l1);
        a.emit(A64Inst::ret());
        a.bind(l2);
        a.emit(A64Inst::ret());
        a.peephole_extra();
        let cbz_count = a
            .items
            .iter()
            .filter(|it| matches!(it, Item::Branch { kind: BranchKind::Cbz { .. }, .. }))
            .count();
        assert_eq!(cbz_count, 1, "genuinely redundant cbz after read-only uses should still drop");
    }

    #[test]
    fn and_imm1_tst_rule_preserves_and_when_middle_inst_modifies_src() {
        use crate::enc::{AddSubOp, AddrMode, LdStOp, LogicImmOp};
        let (x9, x10, x11, xzr) = (Gpr::new(9), Gpr::new(10), Gpr::new(11), Gpr::ZR);

        for (label, mid) in [
            ("lsr x9, x9, #1", A64Inst::lsr_imm(Size::X, x9, x9, 1)),
            ("add x9, x9, #1", A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 1)),
            ("ldr x9, [x9, #8]", A64Inst::ldst(LdStOp::LdrX, x9, x9, AddrMode::Scaled(8))),
        ] {
            let mut a = Assembler::new();
            a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 1).unwrap());
            a.emit(mid);
            a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, xzr, x10, 1).unwrap());
            a.emit(A64Inst::ret());
            a.peephole_extra();
            let tst_word = a
                .items
                .iter()
                .filter_map(|it| match *it {
                    Item::Word(w) => Some(w),
                    _ => None,
                })
                .find(|&w| decode_tst_imm1(w).is_some())
                .expect("tst instruction must remain");
            assert_eq!(
                decode_tst_imm1(tst_word),
                Some((true, 10)),
                "rule 4b must NOT rewrite `tst x10, #1` to `tst x9, #1` across `{label}`"
            );
        }

        // Control: read-only middle instruction on x9 still folds `tst x10, #1` -> `tst x9, #1`.
        let mut a = Assembler::new();
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 1).unwrap());
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x9, 8));
        a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, xzr, x10, 1).unwrap());
        a.emit(A64Inst::ret());
        a.peephole_extra();
        let tst_word = a
            .items
            .iter()
            .filter_map(|it| match *it {
                Item::Word(w) => Some(w),
                _ => None,
            })
            .find(|&w| decode_tst_imm1(w).is_some())
            .expect("tst instruction must remain");
        assert_eq!(decode_tst_imm1(tst_word), Some((true, 9)));
    }
}
