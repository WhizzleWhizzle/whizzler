use super::super::{Assembler, Gpr, Item, Label};

const NOP: u32 = 0xd503_201f;
const INDEX: Gpr = Gpr::new(9);

/// A dispatch with `before` instructions ahead of the first target, one more target `gap`
/// instructions later, and the dispatch itself as the last target.
fn dispatch(gap: usize) -> (Assembler, [Label; 3]) {
    let mut a = Assembler::new();
    let [back, near, far] = std::array::from_fn(|_| a.new_label());
    a.bind(back);
    a.push(Item::Word(NOP), 4);
    a.jump_table(INDEX, Gpr::new(16), Gpr::new(17), &[near, far, near]);
    a.bind(near);
    for _ in 0..gap {
        a.push(Item::Word(NOP), 4);
    }
    a.bind(far);
    a.push(Item::Word(NOP), 4);
    (a, [back, near, far])
}

/// Where the dispatch in `code` goes for each index, and the bytes of an entry.
fn follow(code: &[u8], entries: usize) -> (Vec<i64>, usize) {
    let word = |at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    let at = (0..code.len()).step_by(4).find(|&at| word(at) == 0xd61f_0200).unwrap();
    let [adr, load, add] = [word(at - 12), word(at - 8), word(at - 4)];
    assert_eq!(adr & 0x9f00_001f, 0x1000_0010);
    assert_eq!(load & 0x001f_03ff, 9 << 16 | 16 << 5 | 17);
    let table = at + 4;
    let (width, signed) = match load & 0xffe0_fc00 {
        0x3860_6800 => (1, false),
        0x38a0_6800 => (1, true),
        0x78a0_7800 => (2, true),
        0xb8a0_7800 => (4, true),
        other => panic!("{other:#x}"),
    };
    let shift = match add {
        0x8b11_0210 => 0,
        0x8b11_0a10 => 2,
        other => panic!("{other:#x}"),
    };
    let targets = (0..entries).map(|entry| {
        let mut bytes = [0; 8];
        let start = table + entry * width;
        bytes[..width].copy_from_slice(&code[start..start + width]);
        let unused = 64 - 8 * width as u32;
        let raw = i64::from_le_bytes(bytes);
        let value = if signed { raw << unused >> unused } else { raw };
        table as i64 + (value << shift)
    });
    (targets.collect(), width)
}

#[test]
fn entries_are_as_wide_as_the_farthest_target_needs() {
    for (gap, width) in [(1, 1), (254, 1), (255, 2), (30_000, 2), (40_000, 4)] {
        let (a, [_, near, far]) = dispatch(gap);
        let out = a.finish().unwrap();
        let (targets, got) = follow(&out.code, 3);
        let offset = |label: Label| i64::from(out.labels[label.index() as usize].unwrap());
        assert_eq!((targets, got), (vec![offset(near), offset(far), offset(near)], width), "{gap}");
        assert!(out.pc_rel_targets.contains(&(offset(far) as u32)));
    }
}

#[test]
fn targets_before_the_table_are_reached() {
    for gap in [1, 126, 140, 40_000] {
        let mut a = Assembler::new();
        let [back, after] = std::array::from_fn(|_| a.new_label());
        a.bind(back);
        for _ in 0..gap {
            a.push(Item::Word(NOP), 4);
        }
        a.jump_table(INDEX, Gpr::new(16), Gpr::new(17), &[back, after]);
        a.bind(after);
        a.push(Item::Word(NOP), 4);
        let out = a.finish().unwrap();
        let (targets, _) = follow(&out.code, 2);
        let offset = |label: Label| i64::from(out.labels[label.index() as usize].unwrap());
        assert_eq!(targets, [offset(back), offset(after)], "{gap}");
    }
}

#[test]
fn a_dispatch_that_was_changed_keeps_wide_entries() {
    let (mut a, _) = dispatch(1);
    let br = a.items.iter().position(|item| matches!(item, Item::Word(0xd61f_0200))).unwrap();
    a.items.insert(br, Item::Word(NOP));
    a.narrow_tables();
    let table = a.items.iter().find_map(|item| match item {
        Item::JumpTable { width, .. } => Some(*width),
        _ => None,
    });
    assert_eq!(table, Some(super::TableWidth::Word));
}

#[test]
fn a_dispatch_that_another_table_uses_keeps_wide_entries() {
    let (mut a, _) = dispatch(1);
    let load = a.items.iter().position(|item| matches!(item, Item::PcRel { .. })).unwrap() + 1;
    let shared = a.new_label();
    a.items.insert(load, Item::Bind(shared));
    a.narrow_tables();
    let table = a.items.iter().find_map(|item| match item {
        Item::JumpTable { width, .. } => Some(*width),
        _ => None,
    });
    assert_eq!(table, Some(super::TableWidth::Word));
}
