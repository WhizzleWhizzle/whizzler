use crate::env::{ClassRegs, MachineEnv};
use crate::output::{AllocOutput, Edit};
use crate::testing::{TFunc, TestFunc, caller_saved_set};
use crate::types::Constraint::{AnyReg, Fixed};
use crate::types::Operand::{CallClobberSet, Def, Use};
use crate::types::RegClass::Gpr64;
use crate::types::{Block, PReg, PRegSet, VReg};

/// A machine on which no register survives a call.
fn env_without_callee_saved() -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: (0..=3).map(PReg).collect(),
        non_preferred_callee_saved: Vec::new(),
        scratch: vec![PReg(8)],
    };
    env.reserved = PRegSet::empty().with(PReg(31));
    env
}

fn allocate(f: &TestFunc) -> AllocOutput {
    let env = env_without_callee_saved();
    let out = crate::allocate(f, &env).expect("allocate");
    crate::verify(f, &env, &out).expect("verify");
    out
}

/// The blocks with a store to or a load from the stack, one entry per access.
fn accessed_blocks(f: &TestFunc, out: &AllocOutput) -> (Vec<u32>, Vec<u32>) {
    let block_of = |point: u32| f.inst_block(crate::types::Inst(point / 2)).0;
    let (mut stores, mut loads) = (Vec::new(), Vec::new());
    for placed in &out.edits {
        match placed.edit {
            Edit::Spill { .. } => stores.push(block_of(placed.point.0)),
            Edit::Reload { .. } => loads.push(block_of(placed.point.0)),
            _ => {}
        }
    }
    (stores, loads)
}

/// `entry` branches to `calls` or `hot`, `calls` falls into `hot`; `hot` branches to the last
/// block over a second pair of the same shape. The value is used on every hot block.
fn two_guarded_calls(cold: bool) -> (TestFunc, [Block; 2]) {
    let clobbers = caller_saved_set(&env_without_callee_saved());
    let mut t = TFunc::new();
    let value = t.vreg(Gpr64);
    let guarded = |t: &mut TFunc| if cold { t.block_cold(0) } else { t.block(0) };
    let entry = t.block(0);
    let first = guarded(&mut t);
    let middle_edge = t.block(0);
    let middle = t.block(0);
    let second = guarded(&mut t);
    let last_edge = t.block(0);
    let last = t.block(0);
    t.inst(entry, vec![Def(value, AnyReg)]);
    t.inst(entry, vec![Use(value, AnyReg)]);
    t.call(first, vec![CallClobberSet(clobbers)]);
    t.inst(first, vec![]);
    t.inst(middle_edge, vec![]);
    t.inst(middle, vec![Use(value, AnyReg)]);
    t.inst(middle, vec![Use(value, AnyReg)]);
    t.call(second, vec![CallClobberSet(clobbers)]);
    t.inst(second, vec![]);
    t.inst(last_edge, vec![]);
    t.inst(last, vec![Use(value, AnyReg)]);
    for (from, to) in [
        (entry, first),
        (entry, middle_edge),
        (first, middle),
        (middle_edge, middle),
        (middle, second),
        (middle, last_edge),
        (second, last),
        (last_edge, last),
    ] {
        t.edge(from, to);
    }
    (t.finish(), [first, second])
}

#[test]
fn a_value_visits_the_stack_only_around_cold_calls() {
    let (f, calls) = two_guarded_calls(true);
    let (stores, loads) = accessed_blocks(&f, &allocate(&f));
    let calls: Vec<u32> = calls.iter().map(|block| block.0).collect();
    assert_eq!(stores, calls);
    assert_eq!(loads, calls);
}

#[test]
fn a_value_is_stored_once_when_the_calls_are_as_common_as_its_definition() {
    let (f, _) = two_guarded_calls(false);
    let (stores, _) = accessed_blocks(&f, &allocate(&f));
    assert_eq!(stores, vec![0]);
}

#[test]
fn a_call_on_the_only_path_leaves_the_split_to_the_other_rules() {
    let clobbers = caller_saved_set(&env_without_callee_saved());
    let mut t = TFunc::new();
    let block = t.block(0);
    let value = t.vreg(Gpr64);
    t.inst(block, vec![Def(value, AnyReg)]);
    t.call(block, vec![CallClobberSet(clobbers)]);
    t.inst(block, vec![Use(value, AnyReg)]);
    let f = t.finish();
    let (stores, loads) = accessed_blocks(&f, &allocate(&f));
    assert_eq!((stores.len(), loads.len()), (1, 1));
}

#[test]
fn a_chain_of_cold_calls_stores_and_reloads_once() {
    let clobbers = caller_saved_set(&env_without_callee_saved());
    let mut t = TFunc::new();
    let value: VReg = t.vreg(Gpr64);
    let entry = t.block(0);
    let hot = t.block(0);
    let first = t.block_cold(0);
    let second = t.block_cold(0);
    let last = t.block(0);
    t.inst(entry, vec![Def(value, AnyReg)]);
    t.inst(entry, vec![Use(value, AnyReg)]);
    t.inst(hot, vec![Use(value, AnyReg)]);
    t.inst(hot, vec![]);
    t.call(first, vec![CallClobberSet(clobbers)]);
    t.inst(first, vec![]);
    t.call(second, vec![CallClobberSet(clobbers)]);
    t.inst(second, vec![]);
    t.inst(last, vec![Use(value, AnyReg)]);
    for (from, to) in [(entry, hot), (entry, first), (first, second), (hot, last), (second, last)] {
        t.edge(from, to);
    }
    let f = t.finish();
    let (stores, loads) = accessed_blocks(&f, &allocate(&f));
    assert_eq!(stores, vec![first.0]);
    assert_eq!(loads, vec![second.0]);
}

fn env_with_callee_saved() -> MachineEnv {
    let mut env = env_without_callee_saved();
    env.classes[Gpr64.index()].non_preferred_callee_saved = vec![PReg(6)];
    env
}

fn checked(f: &TestFunc, env: &MachineEnv) -> AllocOutput {
    let out = crate::allocate(f, env).expect("allocate");
    crate::verify(f, env, &out).expect("verify");
    out
}

#[test]
fn partial_clobber_keeps_a_surviving_caller_register() {
    let env = env_with_callee_saved();
    let mut t = TFunc::new();
    let b = t.block(0);
    let value = t.vreg(Gpr64);
    let result = t.vreg(Gpr64);
    let mask = PRegSet::from_slice(&[PReg(0), PReg(2)]);
    t.inst(b, vec![Def(value, AnyReg)]);
    t.call(b, vec![Def(result, Fixed(PReg(0))), CallClobberSet(mask)]);
    t.inst(b, vec![Use(value, AnyReg)]);
    let out = checked(&t.finish(), &env);
    assert_eq!(out.inst_allocs(crate::types::Inst(0)), &[PReg(1)]);
    assert_eq!(out.inst_allocs(crate::types::Inst(2)), &[PReg(1)]);
    assert!(out.clobbered_callee_saved.is_empty());
    assert!(out.edits.is_empty());
}

#[test]
fn only_cold_full_calls_justify_splitting_before_a_fresh_save() {
    let env = env_with_callee_saved();
    for cold in [true, false] {
        let (f, [first, second]) = two_guarded_calls(cold);
        let out = checked(&f, &env);
        if cold {
            let calls = vec![first.0, second.0];
            assert_eq!(accessed_blocks(&f, &out), (calls.clone(), calls));
            assert!(out.clobbered_callee_saved.is_empty());
            assert_eq!(out.stats.splits, 1);
        } else {
            assert!(out.clobbered_callee_saved.contains(PReg(6)));
            assert!(out.edits.is_empty());
            assert_eq!(out.stats.splits, 0);
        }
    }
}

#[test]
fn a_hot_partial_call_and_cold_full_call_need_one_common_survivor() {
    let env = env_with_callee_saved();
    for blocked in [false, true] {
        let mut t = TFunc::new();
        let entry = t.block(0);
        let hot = t.block(0);
        let slow = t.block_cold(0);
        let v = t.vreg(Gpr64);
        let full = caller_saved_set(&env);
        let partial = full.difference(PRegSet::from_slice(&[PReg(1)]));
        t.inst(entry, vec![Def(v, AnyReg)]);
        t.call(entry, vec![CallClobberSet(partial)]);
        if blocked {
            let other = t.vreg(Gpr64);
            t.inst(entry, vec![Def(other, Fixed(PReg(1)))]);
        }
        t.inst(entry, vec![Use(v, AnyReg)]);
        t.inst(hot, vec![Use(v, AnyReg)]);
        t.call(slow, vec![CallClobberSet(full)]);
        t.inst(slow, vec![Use(v, AnyReg)]);
        t.edge(entry, hot);
        t.edge(entry, slow);
        let f = t.finish();
        let out = checked(&f, &env);
        if blocked {
            assert!(out.clobbered_callee_saved.contains(PReg(6)));
            assert_eq!(out.stats.splits, 0);
            assert!(out.edits.is_empty());
        } else {
            assert_eq!(out.inst_allocs(crate::types::Inst(0)), &[PReg(1)]);
            assert!(out.clobbered_callee_saved.is_empty());
            assert_eq!(accessed_blocks(&f, &out), (vec![slow.0], vec![slow.0]));
            assert_eq!(out.stats.splits, 1);
        }
    }
}

/// `arriving` is defined and read in `p6`, the only register that survives a call; `busy` is
/// live together with it and crosses one call.
fn call_between_uses(cold: bool) -> (TestFunc, MachineEnv) {
    let mut env = env_without_callee_saved();
    env.classes[Gpr64.index()].non_preferred_callee_saved = vec![PReg(6)];
    let clobbers = caller_saved_set(&env);
    let mut t = TFunc::new();
    let arriving = t.vreg(Gpr64);
    let busy = t.vreg(Gpr64);
    let entry = t.block(0);
    let hot = t.block(0);
    let call = if cold { t.block_cold(0) } else { t.block(0) };
    let last = t.block(0);
    t.inst(entry, vec![Def(arriving, Fixed(PReg(6)))]);
    t.inst(entry, vec![Def(busy, AnyReg)]);
    t.inst(entry, vec![Use(busy, AnyReg)]);
    t.inst(entry, vec![Use(busy, AnyReg)]);
    t.inst(hot, vec![]);
    t.call(call, vec![CallClobberSet(clobbers)]);
    t.inst(call, vec![]);
    t.inst(last, vec![Use(busy, AnyReg)]);
    t.inst(last, vec![Use(arriving, Fixed(PReg(6)))]);
    for (from, to) in [(entry, hot), (entry, call), (hot, last), (call, last)] {
        t.edge(from, to);
    }
    (t.finish(), env)
}

#[test]
fn a_surviving_register_goes_to_the_value_that_arrives_in_it() {
    let (f, env) = call_between_uses(true);
    let out = crate::allocate(&f, &env).expect("allocate");
    crate::verify(&f, &env, &out).expect("verify");
    let (stores, loads) = accessed_blocks(&f, &out);
    assert_eq!((stores, loads), (vec![2], vec![2]));
    let moves = out.edits.iter().filter(|placed| matches!(placed.edit, Edit::Move { .. })).count();
    assert_eq!(moves, 0, "{:?}", out.edits);
}

#[test]
fn a_surviving_register_goes_to_the_busier_value_when_the_call_is_common() {
    let (f, env) = call_between_uses(false);
    let out = crate::allocate(&f, &env).expect("allocate");
    crate::verify(&f, &env, &out).expect("verify");
    assert_eq!(out.inst_allocs(crate::types::Inst(2)), &[PReg(6)]);
}
