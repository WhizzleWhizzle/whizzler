//! Compact per-value stack-slot bitset table (`SlotBitSets`).
//!
//! - When `num_slots <= 64`, stores a single flat `Vec<u64>` (1 word per value, O(1) all ops).
//! - When `num_slots > 64`, uses an inline tag per value (`Vec<u32>`):
//!   - `EMPTY_TAG` (`u32::MAX`): 0 slots (O(1)).
//!   - `s < MULTI_BIT`: singleton `{SlotId(s)}` (O(1) insert/contains/union/iter).
//!   - `MULTI_BIT | row`: dense `words_per_val`-word row in `overflow` (allocated only for the
//!     rare values aliasing `>= 2` distinct stack slots).
//!
//! Eliminates `O(V * ceil(S/64))` allocation and scan blowup on large Rust functions with
//! hundreds or thousands of stack slots while preserving exact bitset semantics and order.

use wz_ir::{SlotId, ValueId};

const EMPTY_TAG: u32 = u32::MAX;
const MULTI_BIT: u32 = 1u32 << 31;
const ROW_MASK: u32 = !MULTI_BIT;

pub(crate) struct SlotBitSets {
    num_vals: usize,
    num_slots: usize,
    words_per_val: usize,
    /// Flat 1-word-per-value storage when `words_per_val == 1`.
    flat: Vec<u64>,
    /// Per-value tag (`EMPTY_TAG`, singleton `slot_idx`, or `MULTI_BIT | overflow_row`) when `words_per_val > 1`.
    tags: Vec<u32>,
    /// Dense multi-slot rows (`words_per_val` words per row) when `words_per_val > 1`.
    overflow: Vec<u64>,
}

impl SlotBitSets {
    pub(crate) fn new(num_vals: usize, num_slots: usize) -> Self {
        let words_per_val = num_slots.div_ceil(64).max(1);
        if words_per_val == 1 {
            Self {
                num_vals,
                num_slots,
                words_per_val: 1,
                flat: vec![0u64; num_vals],
                tags: Vec::new(),
                overflow: Vec::new(),
            }
        } else {
            Self {
                num_vals,
                num_slots,
                words_per_val,
                flat: Vec::new(),
                tags: vec![EMPTY_TAG; num_vals],
                overflow: Vec::new(),
            }
        }
    }

    #[inline]
    fn alloc_row_with_slot(&mut self, first_slot: u32) -> usize {
        let row = self.overflow.len() / self.words_per_val;
        let base = self.overflow.len();
        self.overflow.resize(base + self.words_per_val, 0);
        let s = first_slot as usize;
        self.overflow[base + (s >> 6)] = 1u64 << (s & 63);
        row
    }

    #[inline]
    pub(crate) fn insert(&mut self, val_idx: usize, slot: SlotId) -> bool {
        let s = slot.index();
        if val_idx >= self.num_vals || s >= self.num_slots {
            return false;
        }
        if self.words_per_val == 1 {
            let mask = 1u64 << s;
            let old = self.flat[val_idx];
            let new = old | mask;
            self.flat[val_idx] = new;
            return new != old;
        }
        let s32 = s as u32;
        let tag = self.tags[val_idx];
        if tag == EMPTY_TAG {
            self.tags[val_idx] = s32;
            return true;
        }
        if (tag & MULTI_BIT) == 0 {
            if tag == s32 {
                return false;
            }
            let row = self.alloc_row_with_slot(tag);
            let base = row * self.words_per_val;
            self.overflow[base + (s >> 6)] |= 1u64 << (s & 63);
            self.tags[val_idx] = MULTI_BIT | (row as u32);
            return true;
        }
        let base = ((tag & ROW_MASK) as usize) * self.words_per_val;
        let idx = base + (s >> 6);
        let mask = 1u64 << (s & 63);
        let old = self.overflow[idx];
        let new = old | mask;
        self.overflow[idx] = new;
        new != old
    }

    #[inline]
    pub(crate) fn contains(&self, val_idx: usize, slot: SlotId) -> bool {
        let s = slot.index();
        if val_idx >= self.num_vals || s >= self.num_slots {
            return false;
        }
        if self.words_per_val == 1 {
            return (self.flat[val_idx] & (1u64 << s)) != 0;
        }
        let tag = self.tags[val_idx];
        if tag == EMPTY_TAG {
            return false;
        }
        if (tag & MULTI_BIT) == 0 {
            return tag == s as u32;
        }
        let base = ((tag & ROW_MASK) as usize) * self.words_per_val;
        (self.overflow[base + (s >> 6)] & (1u64 << (s & 63))) != 0
    }

    #[inline]
    pub(crate) fn is_empty(&self, val_idx: usize) -> bool {
        if val_idx >= self.num_vals {
            return true;
        }
        if self.words_per_val == 1 {
            return self.flat[val_idx] == 0;
        }
        self.tags[val_idx] == EMPTY_TAG
    }

    #[inline]
    pub(crate) fn union_into(&mut self, dst_idx: usize, src: ValueId) -> bool {
        if src.is_invalid() {
            return false;
        }
        let src_idx = src.index();
        if src_idx == dst_idx || src_idx >= self.num_vals || dst_idx >= self.num_vals {
            return false;
        }
        if self.words_per_val == 1 {
            let old = self.flat[dst_idx];
            let new = old | self.flat[src_idx];
            self.flat[dst_idx] = new;
            return new != old;
        }
        let stag = self.tags[src_idx];
        if stag == EMPTY_TAG {
            return false;
        }
        if (stag & MULTI_BIT) == 0 {
            return self.insert(dst_idx, SlotId::new(stag));
        }
        let srow = (stag & ROW_MASK) as usize;
        let dtag = self.tags[dst_idx];
        let drow = if dtag == EMPTY_TAG {
            let row = self.overflow.len() / self.words_per_val;
            let sbase = srow * self.words_per_val;
            let dbase = self.overflow.len();
            self.overflow.resize(dbase + self.words_per_val, 0);
            self.overflow.copy_within(sbase..sbase + self.words_per_val, dbase);
            self.tags[dst_idx] = MULTI_BIT | (row as u32);
            return true;
        } else if (dtag & MULTI_BIT) == 0 {
            let row = self.alloc_row_with_slot(dtag);
            self.tags[dst_idx] = MULTI_BIT | (row as u32);
            row
        } else {
            (dtag & ROW_MASK) as usize
        };
        let sbase = srow * self.words_per_val;
        let dbase = drow * self.words_per_val;
        let mut changed = false;
        for w in 0..self.words_per_val {
            let old = self.overflow[dbase + w];
            let new = old | self.overflow[sbase + w];
            if new != old {
                self.overflow[dbase + w] = new;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    pub(crate) fn for_each_slot(&self, val_idx: usize, mut f: impl FnMut(SlotId)) {
        if val_idx >= self.num_vals {
            return;
        }
        if self.words_per_val == 1 {
            let mut w = self.flat[val_idx];
            while w != 0 {
                let tz = w.trailing_zeros();
                f(SlotId::new(tz));
                w &= w - 1;
            }
            return;
        }
        let tag = self.tags[val_idx];
        if tag == EMPTY_TAG {
            return;
        }
        if (tag & MULTI_BIT) == 0 {
            f(SlotId::new(tag));
            return;
        }
        let base = ((tag & ROW_MASK) as usize) * self.words_per_val;
        for word_i in 0..self.words_per_val {
            let mut w = self.overflow[base + word_i];
            let slot_base = (word_i as u32) << 6;
            while w != 0 {
                let tz = w.trailing_zeros();
                f(SlotId::new(slot_base + tz));
                w &= w - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_multi_word_slot_bitsets_match_exact_semantics() {
        let mut bs = SlotBitSets::new(8, 200);
        assert!(bs.is_empty(0));
        assert!(bs.insert(0, SlotId::new(150)));
        assert!(!bs.insert(0, SlotId::new(150)));
        assert!(!bs.is_empty(0));
        assert!(bs.contains(0, SlotId::new(150)));
        assert!(!bs.contains(0, SlotId::new(1)));

        // Singleton -> singleton union into empty, then promote to multi-slot.
        assert!(bs.union_into(1, ValueId::new(0)));
        assert!(!bs.union_into(1, ValueId::new(0)));
        assert!(bs.insert(1, SlotId::new(3)));
        assert!(!bs.insert(1, SlotId::new(3)));
        assert!(bs.insert(1, SlotId::new(199)));

        // Multi -> empty union, then multi -> singleton union.
        assert!(bs.union_into(2, ValueId::new(1)));
        assert!(!bs.union_into(2, ValueId::new(1)));
        assert!(bs.insert(3, SlotId::new(64)));
        assert!(bs.union_into(3, ValueId::new(2)));
        assert!(!bs.union_into(3, ValueId::new(2)));

        let mut got = Vec::new();
        bs.for_each_slot(3, |s| got.push(s.raw()));
        assert_eq!(got, vec![3, 64, 150, 199]);
    }
}
