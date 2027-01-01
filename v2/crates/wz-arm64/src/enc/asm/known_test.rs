//! Repeating a register test can split a join into two separate tests of
//! constants. The normal MOVZ peephole has already run at that point.
use super::super::{
    Assembler, BranchKind, Item, Label, RET_WORD,
    bool_count::{dead, decode_cset},
    build_label_ref_counts, drain_anchors_to,
};

/// A MOVZ (W or X, no shift) followed by a test that cannot be taken.
/// Labels are checked for other incoming edges by the caller.
fn redundant_test(items: &[Item], at: usize) -> Option<(usize, usize)> {
    let Item::Word(w) = items[at] else {
        return None;
    };
    let movz = |word: u32| word & 0x7fe0_0000 == 0x5280_0000 && word & 31 != 31;
    if !movz(w) {
        return None;
    }
    let reg = (w & 31) as usize;
    let value = (w >> 5) & 0xffff;
    // A second MOVZ has no inputs. Compare register numbers across W/X aliases.
    let mut skipped_move = false;
    let mut test = at + 1;
    for item in items[test..].iter().take(4) {
        match *item {
            Item::Bind(_) => {}
            Item::Word(m) if !skipped_move && movz(m) && m & 31 != w & 31 => skipped_move = true,
            _ => break,
        }
        test += 1;
    }
    let Item::Branch { kind, .. } = *items.get(test)? else {
        return None;
    };
    let (rt, taken) = match kind {
        BranchKind::Tbz { rt, bit, nonzero } if bit < 64 => {
            (rt, (bit < 16 && (value >> bit) & 1 != 0) == nonzero)
        }
        BranchKind::Cbz { rt, nonzero, .. } if !skipped_move => (rt, (value != 0) == nonzero),
        _ => return None,
    };
    (!taken && rt.index() as usize == reg).then_some((test, reg))
}

/// A copied CMP/CSEL/CSET can select ZR on just this incoming edge.
/// Keep the MOVZ because it may still supply the return value.
fn selected_return(
    items: &[Item],
    test: usize,
    refs: &[u32],
    targets: &[Option<usize>],
) -> Option<(bool, Label)> {
    let [
        Item::Word(cmp),
        Item::Word(sel),
        Item::Word(set),
        Item::Branch {
            kind: BranchKind::Tbz { rt, bit, nonzero },
            target,
        },
    ] = items[test.checked_sub(3)?..=test]
    else {
        return None;
    };
    let (other, _) = decode_cset(set)?;
    let reg = (sel & 31) as usize;
    // Plain CSEL W/X, EQ or NE. The CSET must not overwrite the tested result.
    if sel & 0x7fe0_ec00 != 0x1a80_0000
        || reg == 31
        || reg == other
        || reg != rt.index() as usize
        || bit >= 64
    {
        return None;
    }
    let mut at = test.checked_sub(4)?;
    for _ in 0..3 {
        let Item::Bind(l) = items[at] else { break };
        if refs[l.index() as usize] != 0 {
            return None;
        }
        at = at.checked_sub(1)?;
    }
    let Item::Word(mov) = items[at] else { return None };
    // Unshifted MOVZ and CMP immediate. Either write width zero-extends imm16.
    let rd = mov & 31;
    if rd == 31
        || mov & 0x7fe0_0000 != 0x5280_0000
        || cmp & 0x7fc0_03ff != 0x7100_001f | (rd << 5)
    {
        return None;
    }
    let equal = (mov >> 5) & 0xffff == (cmp >> 10) & 0xfff;
    let shift = if equal == (sel & 0x1000 == 0) { 5 } else { 16 };
    if (sel >> shift) & 31 != 31 {
        return None;
    }

    // Only the zero edge executes. Prove both definitions dead there, then
    // prove NZCV reaches RET unread, including across shared labels.
    let mut i = if nonzero { test + 1 } else { targets[target.index() as usize]? };
    if !dead(items, targets, i, reg, &mut 24) || !dead(items, targets, i, other, &mut 24) {
        return None;
    }
    let mut dest = target;
    let mut started = false;
    for _ in 0..24 {
        match *items.get(i)? {
            Item::Bind(_) => {}
            Item::Branch { kind: BranchKind::B, target: next } => {
                if !started {
                    dest = next;
                }
                i = targets[next.index() as usize]?;
                continue;
            }
            Item::Word(RET_WORD) => return Some((!nonzero, dest)),
            Item::Word(w) if w & 0x7f80_0000 == 0x5280_0000 // MOVZ
                || w & 0x7fe0_ffe0 == 0x2a00_03e0 // MOV register
                || w & 0x7f80_0000 == 0x1100_0000 // ADD immediate
                || w & 0xffc0_0000 == 0xa940_0000 => started = true, // LDP X, offset
            _ => return None,
        }
        i += 1;
    }
    None
}

// ADD B,A,#stride; [ADD C,C,#n]; CMP A,end; B.cond exit; [edge:]
// MOV X16,A; MOV A,B; MOV B,X16; B head. Only the emitter can guarantee
// that X16, the allocator's cycle scratch, is dead at a VCode block entry.
fn edge_step(
    items: &[Item],
    at: usize,
    refs: &[u32],
    targets: &[Option<usize>],
) -> Option<(usize, u32, u32)> {
    let [Item::Word(save), Item::Word(set), Item::Word(copy)] = items[at..at + 3] else {
        return None;
    };
    let a = set & 31;
    let b = copy & 31;
    let mov = |dst: u32, src: u32| 0xaa00_03e0 | (src << 16) | dst;
    if a == b
        || matches!(a, 16 | 31)
        || !(9..=15).contains(&b)
        || (save, set, copy) != (mov(16, a), mov(a, b), mov(b, 16))
    {
        return None;
    }

    let mut end = at;
    if let Item::Bind(l) = items[end.checked_sub(1)?] {
        if refs[l.index() as usize] != 0 {
            return None;
        }
        end -= 1;
    }
    let pos = end.checked_sub(3)?;
    let [
        Item::Word(w),
        Item::Word(cmp),
        Item::Branch {
            kind: BranchKind::BCond(_),
            target,
        },
    ] = items[pos..end]
    else {
        return None;
    };
    if cmp & 0xffe0_ffff != 0xeb00_001f | (a << 5) || (cmp >> 16) & 31 == b {
        return None;
    }
    let c = w & 31;
    let counter = c != a && c != b && c != 31 && w & 0xff80_03ff == 0x9100_0000 | (c << 5) | c;
    let (pos, add) = if counter {
        let prev = pos.checked_sub(1)?;
        let Item::Word(add) = items[prev] else {
            return None;
        };
        (prev, add)
    } else {
        (pos, w)
    };
    if add & 0xff80_03ff != 0x9100_0000 | (a << 5) | b
        || !dead(
            items,
            targets,
            targets[target.index() as usize]?,
            b as usize,
            &mut 24,
        )
    {
        return None;
    }
    Some((pos, mov(b, a), (add & !31) | a))
}

impl Assembler {
    pub(crate) fn repeat_short_tests_with_cfg(
        &mut self,
        block_labels: impl IntoIterator<Item = (Label, bool)> + Clone,
        landing_pads: impl IntoIterator<Item = Label>,
        spills: std::ops::Range<u64>,
    ) {
        if !self.entries.is_empty() || self.pool_islands != 0 {
            return;
        }
        let before = self.labels;
        self.repeat_short_tests_with_spills(block_labels.clone(), spills);
        if self.labels != before {
            let pre_len = self.items.len();
            self.peephole_sxtw_zero_select();
            self.nominal = self.nominal.saturating_sub(((pre_len - self.items.len()) * 4) as u32);
        }
        let mut pads = landing_pads.into_iter().peekable();
        let allow_cross_bind = pads.peek().is_none();
        let items = &self.items;
        let mut swaps = Vec::new();
        let mut selects = Vec::new();
        for (i, pair) in items.windows(2).enumerate().skip(2) {
            let [Item::Word(w), Item::Branch { kind, target }] = pair else {
                continue;
            };
            match kind {
                BranchKind::B if w & 0xffff_ffe0 == 0xaa10_03e0 => {
                    swaps.push((i - 2, target.index() as usize));
                }
                BranchKind::Tbz { .. } if decode_cset(*w).is_some() => selects.push(i + 1),
                _ => {}
            }
        }
        // Every repeated test gets a fresh fallthrough label.
        let limit = if self.labels == before {
            0
        } else {
            items.len()
        };
        let mut candidates = (0..limit)
            .filter_map(|at| {
                let (test, reg) = redundant_test(items, at)?;
                (allow_cross_bind || matches!(items[at + 1..test], [] | [Item::Word(_)]))
                    .then_some((at, test, reg))
            })
            .peekable();
        if swaps.is_empty() && selects.is_empty() && candidates.peek().is_none() {
            return;
        }

        let mut refs = build_label_ref_counts(items, self.labels as usize);
        let mut targets = vec![None; self.labels as usize];
        for (at, item) in items.iter().enumerate() {
            if let Item::Bind(label) = item {
                targets[label.index() as usize] = Some(at);
            }
        }
        let mut drop_at = vec![false; items.len()];
        let mut changed = false;
        for (at, test, reg) in candidates {
            if items[at + 1..test]
                .iter()
                .any(|i| matches!(i, Item::Bind(l) if refs[l.index() as usize] != 0))
            {
                continue;
            }
            changed = true;
            drop_at[test] = true;
            drop_at[at] = dead(items, &targets, test + 1, reg, &mut 24);
        }
        for pad in pads {
            refs[pad.index() as usize] = 1;
        }
        for test in selects {
            let Some((taken, target)) = selected_return(&self.items, test, &refs, &targets) else {
                continue;
            };
            drop_at[test - 3..test].fill(true);
            drop_at[test] = !taken;
            if taken {
                self.items[test] = Item::Branch { kind: BranchKind::B, target };
                // Only an immediately adjacent B is unreachable. Never cross a bind.
                if matches!(self.items.get(test + 1), Some(Item::Branch { kind: BranchKind::B, .. })) {
                    drop_at[test + 1] = true;
                }
            }
            changed = true;
        }
        if !swaps.is_empty() {
            let mut hot = vec![false; self.labels as usize];
            for (label, cold) in block_labels {
                hot[label.index() as usize] = !cold;
            }
            for (at, head) in swaps {
                if hot[head]
                    && targets[head].is_some_and(|start| start < at)
                    && let Some((add, copy, step)) = edge_step(&self.items, at, &refs, &targets)
                {
                    self.items[at] = Item::Word(copy);
                    self.items[at + 1] = Item::Word(step);
                    drop_at[add] = true;
                    drop_at[at + 2] = true;
                    changed = true;
                }
            }
        }

        if !changed {
            return;
        }

        let (mut read, mut write, mut dst) = (0, 0, 0);
        for (src, remove) in drop_at.into_iter().enumerate() {
            drain_anchors_to(
                &mut self.debug_anchors,
                &mut read,
                &mut write,
                src as u32,
                dst as u32,
            );
            if !remove {
                self.items.swap(src, dst);
                dst += 1;
            }
        }
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut read,
            &mut write,
            u32::MAX,
            dst as u32,
        );
        self.debug_anchors.truncate(write);
        self.nominal -= ((self.items.len() - dst) * 4) as u32;
        self.items.truncate(dst);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Cond, Gpr};
    use super::*;

    const ONE: u32 = 0xd280_0029; // mov x9, #1
    const ZERO: u32 = 0xd280_0009; // mov x9, #0
    const READ: u32 = 0xaa09_03e0; // mov x0, x9

    const CMP: u32 = 0xf100_027f; // cmp x19, #0
    const SEL: u32 = 0x1a98_03e9; // csel w9, wzr, w24, eq
    const SET: u32 = 0x1a9f_17f4; // cset w20, eq
    const RESTORE: u32 = 0xa97f_4fb4; // ldp x20, x19, [x29, #-16]

    #[test]
    fn copied_select_returns_directly_and_keeps_the_shared_test() {
        for taken in [false, true] {
            let mut a = Assembler::new();
            let [join, side, exit] = std::array::from_fn(|_| a.new_label());
            a.emit_word(if taken { 0xd280_0000 } else { 0xd280_0013 });
            a.mark_debug_inst(1);
            a.b(join);
            a.bind(join);
            a.emit_word(if taken { 0xf100_081f } else { CMP }); // cmp x0, #2
            a.emit_word(if taken { 0x1a9f_02a9 } else { SEL }); // csel w9, w21, wzr, eq
            a.emit_word(SET);
            if taken {
                a.tbnz(Gpr::new(9), 0, side);
                a.b(exit);
            } else {
                a.tbz(Gpr::new(9), 0, exit);
            }
            a.bind(side);
            a.emit_word(READ);
            a.bind(exit);
            a.mark_debug_inst(2);
            a.emit_word(if taken { 0xaa02_03e1 } else { 0xaa13_03e0 });
            a.emit_word(RESTORE);
            a.emit_word(0x9102_43ff); // add sp, sp, #144
            a.emit_word(RET_WORD);
            a.repeat_short_tests_with_cfg([], [join], 0..0);
            assert_eq!(tests_left(&a), 1);
            assert!(matches!(a.items[1], Item::Branch { kind: BranchKind::B, target } if target == exit));
            let size = a.nominal_offset();
            let out = a.finish().unwrap();
            assert_eq!(out.code.len(), size as usize);
            assert_eq!(out.label_offset(join), Some(8));
            assert_eq!(out.debug_offsets, [(1, 4), (2, if taken { 32 } else { 28 })]);
        }
    }

    #[test]
    fn selected_return_requires_only_one_entry_and_dead_results_and_flags() {
        for mode in 0..10 {
            let mut a = Assembler::new();
            let [join, exit] = std::array::from_fn(|_| a.new_label());
            if mode == 1 {
                a.b_cond(Cond::Ne, join);
            }
            a.emit_word(if mode == 2 { 0xd280_0033 } else { 0xd280_0013 });
            a.bind(join);
            a.emit_word(CMP);
            a.set_pin_emits(mode == 3);
            a.emit_word(SEL);
            a.set_pin_emits(false);
            a.emit_word(if mode == 4 { SET - 11 } else { SET }); // w9 alias
            a.tbz(Gpr::new(9), 0, exit);
            a.emit_word(READ);
            a.bind(exit);
            match mode {
                5 => a.emit_word(READ),
                6 => a.emit_word(0xaa14_03e0), // mov x0, x20
                7 => a.emit_word(0x1a9f_17e0), // cset w0, eq
                8 => a.b(exit),
                _ => {}
            }
            a.emit_word(RESTORE);
            a.emit_word(RET_WORD);
            let original = a.clone().finish().unwrap().code;
            a.repeat_short_tests_with_cfg([], (mode == 9).then_some(join), 0..0);
            if mode == 0 {
                assert_eq!(tests_left(&a), 0);
            } else {
                assert_eq!(a.finish().unwrap().code, original, "mode {mode}");
            }
        }
    }

    fn diamond(other_entry: bool, live: bool) -> Assembler {
        let mut a = Assembler::new();
        let [join, skip, other, right] = std::array::from_fn(|_| a.new_label());
        if other_entry {
            a.b_cond(Cond::Eq, join);
        }
        a.b_cond(Cond::Ne, other);
        a.mark_debug_inst(1);
        a.emit_word(ONE);
        a.bind(join);
        a.tbz(Gpr::new(9), 0, skip);
        a.mark_debug_inst(2);
        a.emit_word(0xa900_340a); // stp x10, x13, [x0]
        a.b_cond(Cond::Eq, right);
        a.emit_word(if live { READ } else { ZERO });
        a.emit_word(0xd65f_03c0);
        a.bind(other);
        a.emit_word(ZERO);
        a.b(join);
        a.bind(skip);
        a.bind(right);
        a.mark_debug_inst(3);
        a.emit_word(ONE);
        a.emit_word(0xd65f_03c0);
        a
    }

    fn tests_left(a: &Assembler) -> usize {
        a.items
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    Item::Branch {
                        kind: BranchKind::Tbz { .. },
                        ..
                    }
                )
            })
            .count()
    }

    #[test]
    fn only_non_taken_tests_of_the_exact_unpinned_register_match() {
        let mut a = Assembler::new();
        let target = a.new_label();
        a.emit_word(ONE);
        a.cbz(super::super::super::Size::X, Gpr::new(9), target);
        assert_eq!(redundant_test(&a.items, 0), Some((1, 9)));
        a.items[0] = Item::PinnedWord(ONE);
        assert_eq!(redundant_test(&a.items, 0), None);
        a.items[0] = Item::Word(ZERO);
        assert_eq!(redundant_test(&a.items, 0), None);
        a.items[0] = Item::Word(ONE + 1);
        assert_eq!(redundant_test(&a.items, 0), None);
    }

    #[test]
    fn repeated_bit_test_skips_one_independent_movz_even_with_a_landing_pad() {
        const OTHER: u32 = 0xd280_0016; // mov x22, #0
        for live in [false, true] {
            let mut a = Assembler::new();
            let [join, done] = std::array::from_fn(|_| a.new_label());
            a.emit_word(ZERO);
            a.mark_debug_inst(1);
            a.b(join);
            a.bind(join);
            a.emit_word(OTHER);
            a.tbz(Gpr::new(9), 0, done);
            a.emit_word(READ);
            a.bind(done);
            a.emit_word(if live { READ } else { ONE });

            a.repeat_short_tests_with_cfg([], [join], 0..0);
            assert_eq!(tests_left(&a), 1);
            assert!(matches!(a.items[usize::from(live)], Item::Word(OTHER)));
            assert_eq!(
                a.finish().unwrap().debug_offsets,
                [(1, if live { 4 } else { 0 })]
            );
        }
    }

    #[test]
    fn intervening_write_to_w_register_invalidates_x_constant() {
        let mut a = Assembler::new();
        let target = a.new_label();
        a.emit_word(ZERO);
        a.emit_word(0x5280_0029); // mov w9, #1
        a.tbnz(Gpr::new(9), 0, target);
        assert_eq!(redundant_test(&a.items, 0), None);
    }

    #[test]
    fn both_tests_and_dead_moves_disappear_after_repetition() {
        let mut a = diamond(false, false);
        a.repeat_short_tests_with_cfg([], [], 0..0);
        assert_eq!(tests_left(&a), 0);
        let out = a.finish().unwrap();
        assert_eq!(out.code.len(), 7 * 4);
        assert_eq!(out.debug_offsets.last().unwrap().1, 5 * 4);
    }

    #[test]
    fn keep_the_move_if_either_path_reads_it() {
        let mut a = diamond(false, true);
        a.repeat_short_tests_with_cfg([], [], 0..0);
        assert_eq!(tests_left(&a), 0);
        assert_eq!(a.finish().unwrap().code.len(), 8 * 4);
    }

    #[test]
    fn keep_the_original_test_at_an_alternate_or_exception_entry() {
        for (other, cross) in [(true, true), (false, false)] {
            let mut a = diamond(other, false);
            a.repeat_short_tests_with_cfg([], (!cross).then_some(Label(0)), 0..0);
            assert_eq!(tests_left(&a), 1);
        }
    }

    fn edge_loop(other: bool, live: bool) -> (Assembler, Label, Label) {
        let mut a = Assembler::new();
        let [head, edge, done, alt] = std::array::from_fn(|_| a.new_label());
        if other {
            a.b_cond(Cond::Ne, edge);
        }
        a.bind(head);
        a.push(Item::PinnedWord(0xf940_0120), 4); // ldr x0, [x9]
        a.emit_word(0x9101_2269); // add x9, x19, #72
        a.emit_word(0x9100_a294); // add x20, x20, #40
        a.emit_word(0xeb15_027f); // cmp x19, x21
        a.b_cond(Cond::Eq, done);
        a.bind(edge);
        a.emit_word(0xaa13_03f0);
        a.emit_word(0xaa09_03f3);
        a.emit_word(0xaa10_03e9);
        a.b(head);
        a.bind(done);
        a.mark_debug_inst(9);
        a.cbz(super::super::super::Size::X, Gpr::new(3), alt);
        a.emit_word(ZERO);
        a.bind(alt);
        a.emit_word(if live { READ } else { ZERO });
        (a, head, edge)
    }

    #[test]
    fn swap_becomes_copy_and_in_place_step_only_on_the_backedge() {
        let (mut a, head, edge) = edge_loop(false, false);
        a.repeat_short_tests_with_cfg([(head, false)], [], 0..0);
        assert_eq!(a.nominal_offset(), 40);
        let out = a.finish().unwrap();
        assert_eq!(out.debug_offsets, [(9, 28)]);
        assert_eq!(out.label_offset(edge), Some(16));
        let words: Vec<_> = out
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(
            words,
            [
                0xf940_0120,
                0x9100_a294,
                0xeb15_027f,
                0x5400_0080,
                0xaa13_03e9,
                0x9101_2273,
                0x17ff_fffa,
                0xb400_0043,
                ZERO,
                ZERO,
            ]
        );
    }

    #[test]
    fn swap_requires_dead_exit_scratch_contract_and_no_side_entry_or_dependency() {
        for mode in 0..7 {
            let (mut a, head, edge) = edge_loop(mode == 0, mode == 1);
            match mode {
                2 => a.items[4] = Item::Word(0xeb09_027f), // cmp x19, x9
                3 => a.items[3] = Item::Word(0x9100_a134), // add x20, x9, #40
                4 => a.items[7] = Item::PinnedWord(0xaa13_03f0),
                _ => {}
            }
            let original = a.clone().finish().unwrap().code;
            let blocks = (mode != 5).then_some((head, false));
            a.repeat_short_tests_with_cfg(blocks, (mode == 6).then_some(edge), 0..0);
            assert_eq!(a.finish().unwrap().code, original, "mode {mode}");
        }
    }
}
