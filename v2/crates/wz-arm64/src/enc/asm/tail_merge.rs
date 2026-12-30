use std::collections::hash_map::Entry;
use std::hash::BuildHasher;

use rustc_hash::FxHashMap;

use super::{
    Assembler, BranchKind, Item, Label, RET_WORD, drain_anchors_to, is_brk_word, is_udf_word,
};
use crate::enc::regs::Size;
use crate::enc::reloc::RelocKind;

const MAX_TAIL: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Word(u32),
    Jump {
        position: usize,
    },
    Branch {
        test: (u8, bool, u8, u8),
        position: usize,
    },
    Reloc {
        word: u32,
        kind: RelocKind,
        symbol: u32,
        addend: i64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Heat {
    Loop,
    Straight,
    Cold,
}

struct Tail {
    heat: Heat,
    falls_through: bool,
    trailing_trap: Option<usize>,
    items: Vec<(usize, Key)>,
}

impl Tail {
    fn emitted_len(&self, depth: usize) -> usize {
        depth - usize::from(self.falls_through) + usize::from(self.trailing_trap.is_some())
    }
}

#[derive(Default)]
struct Plan {
    dropped: Vec<usize>,
    jump_at: Vec<(usize, usize)>,
}

impl Assembler {
    pub fn merge_tails<S: BuildHasher>(
        &mut self,
        blocks: &[(Label, Heat)],
        entry: Label,
        noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
    ) {
        let tails = self.collect_tails(blocks, entry, noreturn_syms);
        let mut plan = Plan::default();
        merge_group(&tails, (0..tails.len()).collect(), 0, &mut plan);
        if !plan.dropped.is_empty() {
            self.apply(&plan);
        }
    }

    fn collect_tails<S: BuildHasher>(
        &self,
        blocks: &[(Label, Heat)],
        entry: Label,
        noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
    ) -> Vec<Tail> {
        let positions = self.label_positions();
        let referenced = self.referenced_labels();
        let block_heat: FxHashMap<Label, Heat> = blocks.iter().copied().collect();
        let mut tails = Vec::new();
        let mut open: Vec<(usize, Key)> = Vec::new();
        let mut heat = Heat::Loop;
        let mut in_entry = true;
        let n = self.items.len();
        for i in 0..n {
            let item = &self.items[i];
            if let Item::Bind(label) = item {
                let starts_block = block_heat.get(label);
                if starts_block.is_some() || referenced[label.index() as usize] {
                    if !open.is_empty()
                        && let Some(position) = positions[label.index() as usize]
                    {
                        open.push((i, Key::Jump { position }));
                        tails.push(close(&mut open, heat, true, None));
                    }
                    open.clear();
                }
                if let Some(&block_heat) = starts_block {
                    in_entry = *label == entry;
                    heat = block_heat;
                }
                continue;
            }
            let Some(key) = item_key(item, &positions) else {
                open.clear();
                continue;
            };
            if in_entry {
                continue;
            }
            open.push((i, key));
            let trap =
                |item: &Item| matches!(*item, Item::Word(w) if is_brk_word(w) || is_udf_word(w));
            if is_noreturn_call(item, noreturn_syms) {
                let trailing_trap = (i + 1 < n && trap(&self.items[i + 1])).then_some(i + 1);
                tails.push(close(&mut open, Heat::Cold, false, trailing_trap));
            } else if trap(item) && open.len() == 1 {
                open.clear();
            } else if ends_block(item) || trap(item) {
                tails.push(close(
                    &mut open,
                    if trap(item) { Heat::Cold } else { heat },
                    false,
                    None,
                ));
            }
        }
        tails
    }

    fn label_positions(&self) -> Vec<Option<usize>> {
        let mut positions = vec![None; self.labels as usize];
        let mut next = None;
        for (i, item) in self.items.iter().enumerate().rev() {
            match item {
                Item::Bind(label) => positions[label.index() as usize] = next,
                _ => next = Some(i),
            }
        }
        positions
    }

    fn referenced_labels(&self) -> Vec<bool> {
        let mut referenced = vec![false; self.labels as usize];
        for item in &self.items {
            match item {
                Item::Branch { target, .. } | Item::PcRel { target, .. } => {
                    referenced[target.index() as usize] = true;
                }
                Item::JumpTable { base, targets } => {
                    for label in targets.iter().chain([base]) {
                        referenced[label.index() as usize] = true;
                    }
                }
                _ => {}
            }
        }
        referenced
    }

    fn apply(&mut self, plan: &Plan) {
        let n = self.items.len();
        let mut labels: FxHashMap<usize, Label> = FxHashMap::default();
        let mut replacement = vec![None; n];
        for &(at, shared) in &plan.jump_at {
            let label = match labels.entry(shared) {
                Entry::Occupied(known) => *known.get(),
                Entry::Vacant(slot) => *slot.insert(self.new_label()),
            };
            replacement[at] = Some(label);
        }
        let mut dropped = vec![false; n];
        for &i in &plan.dropped {
            dropped[i] = true;
        }
        let mut kept = Vec::with_capacity(n);
        let (mut anchor_read, mut anchor_write) = (0, 0);
        let mut anchors = std::mem::take(&mut self.debug_anchors);
        for (i, item) in std::mem::take(&mut self.items).into_iter().enumerate() {
            if let Some(&label) = labels.get(&i) {
                self.bound[label.index() as usize] = true;
                kept.push(Item::Bind(label));
            }
            let new_index = kept.len() as u32;
            drain_anchors_to(
                &mut anchors,
                &mut anchor_read,
                &mut anchor_write,
                i as u32,
                new_index,
            );
            if let Some(target) = replacement[i] {
                kept.push(Item::Branch {
                    kind: BranchKind::B,
                    target,
                });
            } else if !dropped[i] {
                kept.push(item);
            }
        }
        let end = kept.len() as u32;
        drain_anchors_to(
            &mut anchors,
            &mut anchor_read,
            &mut anchor_write,
            u32::MAX,
            end,
        );
        anchors.truncate(anchor_write);
        self.debug_anchors = anchors;
        self.items = kept;
    }
}

fn close(
    open: &mut Vec<(usize, Key)>,
    heat: Heat,
    falls_through: bool,
    trailing_trap: Option<usize>,
) -> Tail {
    let items = open.iter().rev().take(MAX_TAIL).copied().collect();
    open.clear();
    Tail {
        heat,
        falls_through,
        trailing_trap,
        items,
    }
}

fn merge_group(tails: &[Tail], group: Vec<usize>, depth: usize, plan: &mut Plan) -> Vec<usize> {
    let mut order: Vec<Key> = Vec::new();
    let mut parts: FxHashMap<Key, Vec<usize>> = FxHashMap::default();
    let mut survivors = Vec::new();
    for t in group {
        let Some(&(_, key)) = tails[t].items.get(depth) else {
            survivors.push(t);
            continue;
        };
        let part = parts.entry(key).or_default();
        if part.is_empty() {
            order.push(key);
        }
        part.push(t);
    }
    for key in order {
        let part = parts.remove(&key).unwrap_or_default();
        if part.len() < 2 {
            survivors.extend(part);
            continue;
        }
        let left = merge_group(tails, part, depth + 1, plan);
        survivors.extend(share_tail(tails, left, depth + 1, key, plan));
    }
    survivors
}

fn share_tail(
    tails: &[Tail],
    group: Vec<usize>,
    depth: usize,
    first: Key,
    plan: &mut Plan,
) -> Vec<usize> {
    let shared = group
        .iter()
        .copied()
        .min_by_key(|&t| (!tails[t].falls_through, tails[t].heat, t));
    let Some(shared) = shared.filter(|_| can_start_tail(first)) else {
        return group;
    };
    let shared_start = tails[shared].items[depth - 1].0;
    let mut survivors = vec![shared];
    for t in group {
        if t == shared {
            continue;
        }
        let tail = &tails[t];
        let as_fast = match tail.heat {
            Heat::Cold => true,
            Heat::Straight => tails[shared].falls_through,
            Heat::Loop => false,
        };
        if !as_fast || tail.emitted_len(depth) < 2 {
            survivors.push(t);
            continue;
        }
        let bound = usize::from(tail.falls_through);
        let gone = tail.items[bound..depth].iter().map(|&(i, _)| i);
        plan.dropped.extend(gone.chain(tail.trailing_trap));
        plan.jump_at.push((tail.items[depth - 1].0, shared_start));
    }
    survivors
}

fn can_start_tail(key: Key) -> bool {
    match key {
        Key::Reloc { kind, .. } => matches!(
            kind,
            RelocKind::Branch26
                | RelocKind::Call26
                | RelocKind::Page21
                | RelocKind::GotLoadPage21
                | RelocKind::TlvpLoadPage21
                | RelocKind::TlsGdPage21
                | RelocKind::TlsIePage21
        ),
        _ => true,
    }
}

fn is_noreturn_call<S: BuildHasher>(
    item: &Item,
    noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
) -> bool {
    matches!(
        item,
        Item::Reloc { kind: RelocKind::Call26, sym, .. }
            if noreturn_syms.is_some_and(|set| set.contains(&sym.0))
    )
}

fn ends_block(item: &Item) -> bool {
    match *item {
        Item::Word(w) => w == RET_WORD || is_register_jump(w),
        Item::Branch {
            kind: BranchKind::B,
            ..
        }
        | Item::Reloc {
            kind: RelocKind::Branch26,
            ..
        } => true,
        _ => false,
    }
}

fn is_register_jump(w: u32) -> bool {
    w & 0xFFFF_FC1F == 0xD61F_0000
}

fn is_position_dependent(w: u32) -> bool {
    w & 0x1F00_0000 == 0x1000_0000
        || w & 0x3B00_0000 == 0x1800_0000
        || w & 0x7C00_0000 == 0x1400_0000
        || w & 0x7C00_0000 == 0x3400_0000
        || w & 0xFE00_0000 == 0x5400_0000
}

fn item_key(item: &Item, positions: &[Option<usize>]) -> Option<Key> {
    match *item {
        Item::Word(w) => (!is_position_dependent(w)).then_some(Key::Word(w)),
        Item::Reloc {
            word,
            kind,
            sym,
            addend,
        } => Some(Key::Reloc {
            word,
            kind,
            symbol: sym.0,
            addend,
        }),
        Item::Branch { kind, target } => {
            let position = positions[target.index() as usize]?;
            let test = match kind {
                BranchKind::B => return Some(Key::Jump { position }),
                BranchKind::Bl => (0, false, 0, 0),
                BranchKind::BCond(cond) => (1, false, cond.enc() as u8, 0),
                BranchKind::Cbz { nonzero, size, rt } => {
                    (2, nonzero, rt.index() as u8, u8::from(size == Size::X))
                }
                BranchKind::Tbz { nonzero, rt, bit } => (3, nonzero, rt.index() as u8, bit),
            };
            Some(Key::Branch { test, position })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use super::*;
    use crate::enc::inst::{A64Inst, AddSubOp};
    use crate::enc::regs::Gpr;
    use crate::enc::reloc::SymRef;

    const PANIC: SymRef = SymRef(7);
    const NOP: u32 = 0xD503_201F;

    fn step(a: &mut Assembler, amount: u16) {
        let reg = Gpr::new(1);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, reg, reg, amount));
    }

    fn words(mut a: Assembler, blocks: &[(Label, Heat)]) -> Vec<u32> {
        let noreturn: FxHashSet<u32> = [PANIC.0].into_iter().collect();
        a.merge_tails(blocks, blocks[0].0, Some(&noreturn));
        let out = a.finish().expect("assemble");
        out.code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn four_blocks(arm_heat: Heat, fill: impl Fn(&mut Assembler, usize, Label)) -> Vec<u32> {
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..5).map(|_| a.new_label()).collect();
        a.bind(labels[0]);
        for &target in &labels[2..4] {
            a.b_cond(crate::enc::regs::Cond::Eq, target);
        }
        for arm in 1..4 {
            a.bind(labels[arm]);
            fill(&mut a, arm, labels[4]);
        }
        a.bind(labels[4]);
        a.emit(A64Inst::ret());
        let blocks: Vec<(Label, Heat)> = labels.iter().map(|&l| (l, arm_heat)).collect();
        words(a, &blocks)
    }

    fn different_head_same_tail(a: &mut Assembler, arm: usize, join: Label) {
        step(a, 100 + arm as u16);
        step(a, 1);
        step(a, 2);
        a.b(join);
    }

    #[test]
    fn cold_blocks_share_their_common_tail() {
        let code = four_blocks(Heat::Cold, different_head_same_tail);
        assert_eq!(code.len(), 2 + 4 + 2 + 2 + 1);
        assert_eq!(code[7], 0x17FF_FFFC);
        assert_eq!(code[9], 0x17FF_FFFA);
    }

    #[test]
    fn hot_blocks_only_share_a_tail_that_falls_through() {
        for (heat, len) in [
            (Heat::Straight, 2 + 2 + 2 + 3 + 1),
            (Heat::Loop, 2 + 4 + 4 + 3 + 1),
        ] {
            let code = four_blocks(heat, |a, arm, join| {
                step(a, 100 + arm as u16);
                step(a, 1);
                step(a, 2);
                if arm < 3 {
                    a.b(join);
                }
            });
            assert_eq!(code.len(), len);
        }
    }

    #[test]
    fn hot_blocks_keep_their_tails() {
        for heat in [Heat::Straight, Heat::Loop] {
            let code = four_blocks(heat, different_head_same_tail);
            assert_eq!(code.len(), 2 + 4 * 3 + 1);
        }
    }

    #[test]
    fn the_copy_that_falls_through_is_kept() {
        let code = four_blocks(Heat::Cold, |a, arm, join| {
            step(a, 100 + arm as u16);
            step(a, 1);
            step(a, 2);
            if arm < 3 {
                a.b(join);
            }
        });
        assert_eq!(code.len(), 2 + 2 + 2 + 3 + 1);
        assert_eq!(code[3], 0x1400_0004);
        assert_eq!(code[5], 0x1400_0002);
    }

    #[test]
    fn calls_that_never_return_are_shared_with_their_traps() {
        let code = four_blocks(Heat::Cold, |a, arm, _| {
            step(a, 100 + arm as u16);
            step(a, 1);
            a.bl_sym(PANIC, 0);
            a.emit(A64Inst::Brk { imm: 1 });
        });
        assert_eq!(code.len(), 2 + 4 + 2 + 2 + 1);
    }

    #[test]
    fn a_branch_target_inside_a_tail_ends_it() {
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        let inner = a.new_label();
        a.bind(labels[0]);
        a.b_cond(crate::enc::regs::Cond::Eq, labels[2]);
        a.b_cond(crate::enc::regs::Cond::Ne, inner);
        for &block in &labels[1..] {
            a.bind(block);
            step(&mut a, 1);
            if block == labels[1] {
                a.bind(inner);
            }
            step(&mut a, 2);
            a.emit(A64Inst::ret());
        }
        let code = words(
            a,
            &labels.iter().map(|&l| (l, Heat::Cold)).collect::<Vec<_>>(),
        );
        assert_eq!(code.len(), 2 + 3 + 2);
        assert!(!code.contains(&NOP));
    }
}
