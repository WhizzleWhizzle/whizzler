use wz_ir::{
    BlockId, CallingConv, FuncId, FunctionBuilder, ICmpPred, ModuleBuilder, Signature, TypeId,
};
use wz_target::{OptLevel, TargetSpec};

use crate::cfg::{MachCfg, build_with_opt};

fn layout<const N: usize>(
    fill: impl FnOnce(&mut FunctionBuilder<'_>, [BlockId; N], FuncId),
) -> [usize; N] {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let params = vec![TypeId::PTR, TypeId::I64];
    let helper = mb.declare_function("helper", params.clone(), vec![], CallingConv::C);
    let handler = mb.declare_function("handler", params, vec![], CallingConv::C);
    let blocks = {
        let mut fb = mb.build_function(handler);
        let blocks = std::array::from_fn(|_| fb.create_block());
        fill(&mut fb, blocks, helper);
        fb.finish();
        blocks
    };
    let module = mb.finish();
    let cfg = build_with_opt(module.defined_func(handler).unwrap(), OptLevel::Aggressive).unwrap();
    blocks.map(|block| position(&cfg, block))
}

fn position(cfg: &MachCfg, block: BlockId) -> usize {
    cfg.ir_to_m[block.index()].unwrap() as usize
}

fn branch_when_below(fb: &mut FunctionBuilder<'_>, limit: u128, then: BlockId, other: BlockId) {
    let (word, limit) = (fb.param(1), fb.const_int(TypeId::I64, limit));
    let below = fb.icmp(ICmpPred::Ult, word, limit);
    fb.branch(below, then, other);
}

fn work(fb: &mut FunctionBuilder<'_>, amount: usize) {
    let (state, word) = (fb.param(0), fb.param(1));
    for _ in 0..amount {
        let count = fb.load(state, TypeId::I64, 8);
        let sum = fb.add(count, word);
        fb.store(state, sum, 8);
    }
}

fn dispatch(fb: &mut FunctionBuilder<'_>) {
    let (state, word) = (fb.param(0), fb.param(1));
    let next = fb.load(state, TypeId::PTR, 8);
    let signature = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::C);
    fb.indirect_tail_call(next, signature, &[state, word], None);
}

fn order_of_arms(amounts: [usize; 2], finish: impl Fn(&mut FunctionBuilder<'_>)) -> [usize; 3] {
    layout(|fb, [entry, then, other], _| {
        fb.switch_to_block(entry);
        branch_when_below(fb, 40, then, other);
        for (arm, amount) in [then, other].into_iter().zip(amounts) {
            fb.switch_to_block(arm);
            work(fb, amount);
            finish(fb);
        }
    })
}

#[test]
fn a_handler_falls_through_on_its_shortest_way_to_the_next_handler() {
    assert_eq!(order_of_arms([1, 6], dispatch), [0, 1, 2]);
    assert_eq!(order_of_arms([6, 1], dispatch), [0, 2, 1]);
}

#[test]
fn a_function_without_a_dispatch_ignores_the_length_of_its_arms() {
    assert_eq!(order_of_arms([1, 6], leave), order_of_arms([6, 1], leave));
}

#[test]
fn leaving_the_dispatch_chain_comes_last() {
    let [entry, leave, check, next] = layout(|fb, [entry, leave, check, next], _| {
        fb.switch_to_block(entry);
        branch_when_below(fb, 40, leave, check);
        fb.switch_to_block(leave);
        fb.ret(&[]);
        fb.switch_to_block(check);
        work(fb, 6);
        branch_when_below(fb, 80, leave, next);
        fb.switch_to_block(next);
        dispatch(fb);
    });
    assert_eq!([entry, check, next], [0, 1, 2]);
    assert!(leave > next);
}

fn optional_arm(fill: impl FnOnce(&mut FunctionBuilder<'_>, FuncId)) -> [usize; 3] {
    layout(|fb, [entry, arm, join], helper| {
        fb.switch_to_block(entry);
        branch_when_below(fb, 40, arm, join);
        fb.switch_to_block(arm);
        fill(fb, helper);
        fb.jump(join);
        fb.switch_to_block(join);
        dispatch(fb);
    })
}

#[test]
fn a_short_optional_arm_stays_in_line() {
    let [entry, arm, join] = optional_arm(|fb, _| work(fb, 1));
    assert!(entry < arm && arm < join);
}

#[test]
fn an_optional_arm_with_a_call_moves_out_of_line() {
    let [entry, arm, join] = optional_arm(|fb, helper| {
        let arguments = [fb.param(0), fb.param(1)];
        fb.call(helper, &arguments, TypeId::VOID, None, None);
    });
    assert!(entry < join && join < arm);
}

#[test]
fn a_long_optional_arm_moves_out_of_line() {
    let [entry, arm, join] = optional_arm(|fb, _| work(fb, 12));
    assert!(entry < join && join < arm);
}

#[test]
fn tests_that_give_up_leave_the_path_that_finishes_in_line() {
    let [entry, first_fails, second, second_fails, done, fallback] = layout(
        |fb, [entry, first_fails, second, second_fails, done, fallback], _| {
            fb.switch_to_block(entry);
            branch_when_below(fb, 40, second, first_fails);
            fb.switch_to_block(first_fails);
            work(fb, 1);
            fb.jump(fallback);
            fb.switch_to_block(second);
            work(fb, 1);
            branch_when_below(fb, 20, second_fails, done);
            fb.switch_to_block(second_fails);
            fb.jump(fallback);
            fb.switch_to_block(done);
            work(fb, 12);
            dispatch(fb);
            fb.switch_to_block(fallback);
            work(fb, 1);
            dispatch(fb);
        },
    );
    assert!(entry < second && second < done, "{entry} {second} {done}");
    for later in [first_fails, second_fails, fallback] {
        assert!(done < later, "{done} {later}");
    }
}

fn order_after_null_test(
    predicate: ICmpPred,
    weights: Option<(u32, u32)>,
    finish: [fn(&mut FunctionBuilder<'_>); 2],
) -> [usize; 3] {
    layout(|fb, [entry, then, other], _| {
        fb.switch_to_block(entry);
        let state = fb.param(0);
        let pointer = fb.load(state, TypeId::PTR, 8);
        let null = fb.const_zero(TypeId::PTR);
        let test = fb.icmp(predicate, pointer, null);
        fb.branch(test, then, other);
        if let Some((then, other)) = weights {
            fb.set_branch_weight(entry, then, other);
        }
        for (arm, finish) in [then, other].into_iter().zip(finish) {
            fb.switch_to_block(arm);
            finish(fb);
        }
    })
}

fn leave(fb: &mut FunctionBuilder<'_>) {
    fb.ret(&[]);
}

#[test]
fn a_pointer_is_expected_not_to_be_null() {
    let order = |predicate| order_after_null_test(predicate, None, [dispatch, dispatch]);
    assert_eq!(order(ICmpPred::Ne), [0, 1, 2]);
    assert_eq!(order(ICmpPred::Eq), [0, 2, 1]);
}

#[test]
fn explicit_weights_win_over_the_guess_about_a_pointer() {
    let order =
        |predicate, weights| order_after_null_test(predicate, Some(weights), [dispatch, dispatch]);
    assert_eq!(order(ICmpPred::Ne, (1, 3)), [0, 2, 1]);
    assert_eq!(order(ICmpPred::Eq, (3, 1)), [0, 1, 2]);
}

#[test]
fn a_pointer_that_ends_the_dispatch_chain_is_expected_to_be_null() {
    let order = |predicate, finish| order_after_null_test(predicate, None, finish);
    assert_eq!(order(ICmpPred::Ne, [leave, dispatch]), [0, 2, 1]);
    assert_eq!(order(ICmpPred::Eq, [dispatch, leave]), [0, 1, 2]);
}
