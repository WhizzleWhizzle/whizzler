//! Repeats a short test in place of the unconditional branch that leads to it.
//!
//! ```text
//!     head:  cmp; b.eq done         head:  cmp; b.eq done
//!     body:  ...                    body:  ...
//!            b head                        cmp; b.ne body
//!                                          b done
//! ```
//!
//! The copy runs one instruction less when the test falls through and as many as before when
//! it does not. Loops tested at the top gain that instruction in every round.
use super::{Assembler, BranchKind, Item, Label};

#[path = "known_test.rs"]
mod known_test;

/// The most instructions a test may have in front of its conditional branch.
const MAX_TEST_WORDS: usize = 7;

/// A conditional branch behind a few plain instructions.
struct Test {
    /// Index of the first instruction.
    start: usize,
    /// Index of the conditional branch.
    branch: usize,
}

fn invert(kind: BranchKind) -> Option<BranchKind> {
    match kind {
        BranchKind::BCond(cond) if cond.enc() < 14 => Some(BranchKind::BCond(cond.invert())),
        BranchKind::Cbz { nonzero, size, rt } => {
            Some(BranchKind::Cbz { nonzero: !nonzero, size, rt })
        }
        BranchKind::Tbz { nonzero, rt, bit } => {
            Some(BranchKind::Tbz { nonzero: !nonzero, rt, bit })
        }
        _ => None,
    }
}

/// Whether `word` does the same at any address and leaves the frame alone.
fn is_movable(word: u32) -> bool {
    let is_pc_relative = word & 0x1f00_0000 == 0x1000_0000 || word & 0x3b00_0000 == 0x1800_0000;
    let is_control_flow = word & 0x1c00_0000 == 0x1400_0000;
    let is_pair = word & 0x3a00_0000 == 0x2800_0000;
    let is_add_sub_immediate = word & 0x1f80_0000 == 0x1100_0000;
    let writes_sp = is_add_sub_immediate && word & 0x1f == 31 && word & 0x2000_0000 == 0;
    let has_writeback = word & 0x3b20_0400 == 0x3800_0400;
    let is_sp_based = word >> 5 & 0x1f == 31;
    !is_pc_relative
        && !is_control_flow
        && !is_pair
        && !writes_sp
        && !(has_writeback && is_sp_based)
}

fn test_at(items: &[Item], label: usize) -> Option<Test> {
    let start = label + items[label..].iter().take_while(|i| matches!(i, Item::Bind(_))).count();
    let words = items[start..]
        .iter()
        .take(MAX_TEST_WORDS + 1)
        .take_while(|i| matches!(i, Item::Word(w) if is_movable(*w)))
        .count();
    let branch = start + words;
    match items.get(branch)? {
        Item::Branch { kind, .. } if words <= MAX_TEST_WORDS => {
            invert(*kind).map(|_| Test { start, branch })
        }
        _ => None,
    }
}

/// For every item, whether it belongs to a block that `is_cold` marks as cold.
fn cold_items(items: &[Item], is_cold: &[Option<bool>]) -> Vec<bool> {
    let mut cold = false;
    items
        .iter()
        .map(|item| {
            if let Item::Bind(label) = item {
                let marked = is_cold.get(label.index() as usize).copied().flatten();
                cold = marked.unwrap_or(cold);
            }
            cold
        })
        .collect()
}

// A repeated test bypasses the shared header. Omit only its leading stores
// proven redundant on this edge. No facts survive a bind or an opaque item.
fn unchanged_spill(before: &[Item], first: &Item, spills: &std::ops::Range<u64>) -> bool {
    const MASK: u32 = 0xffc0_03e0; // opcode and Rn, ignoring imm12 and Rt
    const STR_SP: u32 = 0xf900_03e0;
    const LOAD: u32 = 1 << 22;
    let in_bank = |word: u32| {
        let off = u64::from((word >> 10) & 0xfff) * 8;
        spills.start <= off && off + 8 <= spills.end
    };
    let Item::Word(store) = *first else { return false };
    let rt = store & 31;
    if store & MASK != STR_SP || rt == 31 || !in_bank(store) {
        return false;
    }
    for item in before.iter().rev().take(16) {
        let Item::Word(w) = *item else { return false };
        let rd = w & 31;
        if rd == rt {
            return w == (store | LOAD);
        }
        // Only single-destination instructions. Reject SP writes and all
        // intervening stores, including partial and paired accesses.
        if rd == 31
            || !(w & MASK == (STR_SP | LOAD) && in_bank(w)
                || w & 0xffe0_ffe0 == 0xaa00_03e0 // mov Xd, Xm
                || w & 0xff80_0000 == 0xd280_0000 // movz Xd, #imm
                || w & 0xffe0_ffe0 == 0x8b20_63e0) // add Xd, sp, Xm
        {
            return false;
        }
    }
    false
}

impl Assembler {
    /// Repeats short tests at the end of the hot blocks that branch to them.
    ///
    /// `block_labels` gives each block's label and whether the block is cold.
    pub fn repeat_short_tests(&mut self, block_labels: impl IntoIterator<Item = (Label, bool)>) {
        self.repeat_short_tests_with_spills(block_labels, 0..0);
    }

    /// Only the emitter can identify the private fixed spill bank. Frame
    /// objects, outgoing arguments and saved registers are outside this range.
    pub(crate) fn repeat_short_tests_with_spills(
        &mut self,
        block_labels: impl IntoIterator<Item = (Label, bool)>,
        spills: std::ops::Range<u64>,
    ) {
        if !self.entries.is_empty() || self.pool_islands != 0 {
            return;
        }
        let mut is_cold = vec![None; self.labels as usize];
        for (label, cold) in block_labels {
            is_cold[label.index() as usize] = Some(cold);
        }
        let in_cold = cold_items(&self.items, &is_cold);
        let mut bind_at = vec![None; self.labels as usize];
        for (at, item) in self.items.iter().enumerate() {
            if let Item::Bind(label) = item {
                bind_at[label.index() as usize] = Some(at);
            }
        }
        let mut repeats = Vec::new();
        for (at, item) in self.items.iter().enumerate() {
            let &Item::Branch { kind: BranchKind::B, target } = item else {
                continue;
            };
            let Some(label) = bind_at[target.index() as usize] else {
                continue;
            };
            if in_cold[at] || in_cold[label] {
                continue;
            }
            if let Some(mut test) = test_at(&self.items, label) {
                while test.start < test.branch
                    && unchanged_spill(&self.items[..at], &self.items[test.start], &spills)
                {
                    test.start += 1;
                }
                repeats.push((at, test));
            }
        }
        if !repeats.is_empty() {
            self.insert_repeats(&repeats, &bind_at);
        }
    }

    fn insert_repeats(&mut self, repeats: &[(usize, Test)], bind_at: &[Option<usize>]) {
        let mut passed = vec![None; self.items.len()];
        for (_, test) in repeats {
            if passed[test.branch].is_none() {
                let label = self.new_label();
                self.bound[label.index() as usize] = true;
                passed[test.branch] = Some(label);
            }
        }
        let old = std::mem::take(&mut self.items);
        let mut moved_to = Vec::with_capacity(old.len() + 1);
        let mut pending = repeats.iter().peekable();
        for (at, item) in old.iter().enumerate() {
            moved_to.push(self.items.len() as u32);
            match pending.next_if(|(branch, _)| *branch == at) {
                Some((_, test)) => {
                    let Item::Branch { kind, target } = old[test.branch] else {
                        unreachable!("a test ends in a branch");
                    };
                    let mut start = test.start;
                    if let Some(Item::Word(last)) = self.items.last_mut()
                        && let Some((tmp, cond)) = super::bool_count::decode_cset(*last)
                        && let Some(word) = super::bool_count::combine(&old, bind_at, start, tmp, cond)
                    {
                        *last = word;
                        moved_to[at] -= 1;
                        start += 1;
                    }
                    self.items.extend_from_slice(&old[start..test.branch]);
                    self.items.extend(invert(kind).zip(passed[test.branch]).map(
                        |(kind, target)| Item::Branch { kind, target },
                    ));
                    self.nominal += 4 * (test.branch - start + 1) as u32;
                    if !falls_through_to(&old[at + 1..], target) {
                        self.items.push(Item::Branch { kind: BranchKind::B, target });
                    }
                }
                None => self.items.push(item.clone()),
            }
            self.items.extend(passed[at].map(Item::Bind));
        }
        moved_to.push(self.items.len() as u32);
        for (at, _) in &mut self.debug_anchors {
            *at = moved_to[(*at as usize).min(old.len())];
        }
    }
}

fn falls_through_to(next: &[Item], target: Label) -> bool {
    next.iter()
        .take_while(|item| matches!(item, Item::Bind(_)))
        .any(|item| matches!(item, Item::Bind(label) if *label == target))
}

#[cfg(test)]
#[path = "repeat_test_tests.rs"]
mod tests;
