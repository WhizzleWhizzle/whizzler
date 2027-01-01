use super::super::{Assembler, BranchKind, Cond, Gpr, Item, Label, Size};
use super::MAX_TEST_WORDS;

const CMP: u32 = 0xeb01_001f;
const STEP: u32 = 0x9100_0400;
const NOP: u32 = 0xd503_201f;

/// A loop that tests at the top: `test` and `b.eq` leave it, `STEP` is its body.
fn top_tested_loop(test: &[Item]) -> (Assembler, [Label; 2]) {
    let mut a = Assembler::new();
    let [head, done] = std::array::from_fn(|_| a.new_label());
    a.bind(head);
    for item in test {
        a.push(item.clone(), 4);
    }
    a.b_cond(Cond::Eq, done);
    a.push(Item::Word(STEP), 4);
    a.b(head);
    a.push(Item::Word(NOP), 4);
    a.bind(done);
    a.push(Item::Word(NOP), 4);
    (a, [head, done])
}

fn code(a: Assembler) -> Vec<u32> {
    let code = a.finish().unwrap().code;
    code.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

fn is_repeated(a: &Assembler, labels: &[(Label, bool)]) -> bool {
    let mut repeated = a.clone();
    repeated.repeat_short_tests(labels.iter().copied());
    code(repeated) != code(a.clone())
}

/// The words a run executes when `b.eq` leaves the loop in round `rounds`.
fn run(a: &Assembler, rounds: usize) -> Vec<u32> {
    let mut words = Vec::new();
    let mut tests = 0;
    let mut at = 0;
    while let Some(item) = a.items.get(at) {
        at += 1;
        let target = match *item {
            Item::Word(word) => {
                words.push(word);
                None
            }
            Item::Branch { kind: BranchKind::B, target } => Some(target),
            Item::Branch { kind: BranchKind::BCond(cond), target } => {
                tests += 1;
                ((tests == rounds) == (cond == Cond::Eq)).then_some(target)
            }
            _ => None,
        };
        if let Some(target) = target {
            at = a
                .items
                .iter()
                .position(|item| matches!(item, Item::Bind(label) if *label == target))
                .unwrap();
        }
    }
    words
}

#[test]
fn a_loop_repeats_its_test_at_the_bottom_and_runs_the_same_instructions() {
    let (a, _) = top_tested_loop(&[Item::Word(CMP)]);
    let mut repeated = a.clone();
    repeated.repeat_short_tests([]);
    for rounds in 1..6 {
        assert_eq!(run(&a, rounds), run(&repeated, rounds));
    }
    let words = code(repeated);
    let [test, exit, step, again, back, leave] = words[..6] else {
        panic!("{words:x?}");
    };
    assert_eq!([test, step, again], [CMP, STEP, CMP]);
    assert_eq!(exit & 0xff00_001f, 0x5400_0000);
    assert_eq!(back, 0x5400_0001 | (0x7ffff - 1) << 5);
    assert_eq!(leave, 0x1400_0002);
}

#[test]
fn register_tests_are_inverted_too() {
    for (bits, nonzero) in [(None, false), (None, true), (Some(3), false), (Some(3), true)] {
        let mut a = Assembler::new();
        let [head, done] = std::array::from_fn(|_| a.new_label());
        let test = |a: &mut Assembler, nonzero, target| match (bits, nonzero) {
            (None, false) => a.cbz(Size::X, Gpr::new(3), target),
            (None, true) => a.cbnz(Size::X, Gpr::new(3), target),
            (Some(bit), false) => a.tbz(Gpr::new(3), bit, target),
            (Some(bit), true) => a.tbnz(Gpr::new(3), bit, target),
        };
        a.bind(head);
        test(&mut a, nonzero, done);
        let mut expected = a.clone();
        a.push(Item::Word(STEP), 4);
        a.b(head);
        a.bind(done);
        a.push(Item::Word(NOP), 4);
        a.repeat_short_tests([]);
        let body = expected.new_label();
        expected.bind(body);
        expected.push(Item::Word(STEP), 4);
        test(&mut expected, !nonzero, body);
        expected.bind(done);
        expected.push(Item::Word(NOP), 4);
        assert_eq!(code(a), code(expected));
    }
}

#[test]
fn long_tests_stay_where_they_are() {
    let words = |count| vec![Item::Word(CMP); count];
    assert!(is_repeated(&top_tested_loop(&words(MAX_TEST_WORDS)).0, &[]));
    assert!(!is_repeated(&top_tested_loop(&words(MAX_TEST_WORDS + 1)).0, &[]));
}

#[test]
fn instructions_bound_to_their_place_or_the_frame_are_not_repeated() {
    let adr = 0x1000_0000;
    let load_literal = 0x5800_0000;
    let call = 0x9400_0001;
    let return_call = 0xd65f_03c0;
    let subtract_from_sp = 0xd100_83ff;
    let restore_pair = 0xa941_4ff4;
    let pop = 0xf841_07fe;
    for word in [
        adr,
        load_literal,
        call,
        return_call,
        subtract_from_sp,
        restore_pair,
        pop,
    ] {
        assert!(!is_repeated(&top_tested_loop(&[Item::Word(word)]).0, &[]), "{word:x}");
    }
    assert!(!is_repeated(&top_tested_loop(&[Item::PinnedWord(NOP)]).0, &[]));
}

#[test]
fn compares_with_an_immediate_are_repeated() {
    let compare_with_zero = 0xf100_001f;
    assert!(is_repeated(&top_tested_loop(&[Item::Word(compare_with_zero)]).0, &[]));
}

#[test]
fn cold_blocks_are_left_alone() {
    let (a, [head, done]) = top_tested_loop(&[Item::Word(CMP)]);
    assert!(is_repeated(&a, &[(head, false), (done, true)]));
    assert!(!is_repeated(&a, &[(head, true), (done, false)]));
}

#[test]
fn debug_anchors_follow_their_instructions() {
    let (mut a, _) = top_tested_loop(&[Item::Word(CMP)]);
    a.debug_anchors = vec![(1, 10), (3, 20), (4, 30), (7, 40)];
    let mut repeated = a.clone();
    repeated.repeat_short_tests([]);
    let place = |a: &Assembler, id| a.debug_anchors.iter().find(|x| x.1 == id).unwrap().0 as usize;
    for id in [10, 20, 40] {
        let (Item::Word(old), Item::Word(new)) =
            (&a.items[place(&a, id)], &repeated.items[place(&repeated, id)])
        else {
            panic!("anchor {id} left its instruction");
        };
        assert_eq!(old, new);
    }
    assert!(matches!(repeated.items[place(&repeated, 30)], Item::Word(CMP)));
}

#[test]
fn only_the_backedge_omits_unchanged_spills() {
    let mut a = Assembler::new();
    let [head, done] = std::array::from_fn(|_| a.new_label());
    let stores = [0xf900_23e2, 0xf900_27e3]; // x2, x3 at sp+64, sp+72
    a.bind(head);
    for store in stores {
        a.emit_word(store);
    }
    a.emit_word(CMP);
    a.b_cond(Cond::Eq, done);
    for store in stores {
        a.emit_word(store | (1 << 22));
    }
    a.emit_word(0xaa05_03e4); // mov x4, x5
    a.emit_word(0xd280_2011); // mov x17, #256
    a.emit_word(0x8b31_63e5); // add x5, sp, x17
    a.b(head);
    a.bind(done);
    a.emit_word(NOP);

    for (bank, copies) in [(0..0, 2), (80..96, 2), (64..80, 1)] {
        let mut repeated = a.clone();
        repeated.repeat_short_tests_with_spills([], bank);
        let words = code(repeated);
        assert_eq!(&words[..2], &stores);
        assert_eq!(words.iter().filter(|&&w| w == CMP).count(), 2);
        for store in stores {
            assert_eq!(words.iter().filter(|&&w| w == store).count(), copies);
            assert!(words.contains(&(store | (1 << 22))));
        }
    }
}

#[test]
fn spill_proof_stops_at_side_entries_clobbers_and_other_memory() {
    let store = Item::Word(0xf900_23e2);
    let load = Item::Word(0xf940_23e2);
    let target = Assembler::new().new_label();
    let matches = |before: &[Item]| super::unchanged_spill(before, &store, &(64..72));
    assert!(matches(std::slice::from_ref(&load)));
    for barrier in [
        Item::Bind(target),
        Item::Branch { kind: BranchKind::B, target },
        Item::PinnedWord(0xf940_23e2),
        Item::Word(0x9400_0001), // bl
        Item::Word(0xaa05_03e2), // mov x2, x5
        Item::Word(0x2a05_03e2), // mov w2, w5
        Item::Word(0x8b31_63ff), // add sp, sp, x17
        Item::Word(0xf940_27e2), // wrong slot
        Item::Word(0xb900_43e3), // overlapping str w3
        Item::Word(0xa944_0fe2), // ldp
    ] {
        assert!(!matches(&[load.clone(), barrier]));
    }
    assert!(!matches(&[Item::Word(0xf940_23e3)]));
    assert!(!super::unchanged_spill(&[load], &store, &(64..71)));
}

#[test]
fn pending_literal_pool_entries_disable_repeat_short_tests() {
    let (mut a, _) = top_tested_loop(&[Item::Word(CMP)]);
    a.load_literal(crate::enc::PoolDst::X(Gpr::new(1)), 0x1234_5678_9abc_def0);
    assert!(!is_repeated(&a, &[]));
}
