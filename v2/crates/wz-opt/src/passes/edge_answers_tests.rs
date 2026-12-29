use wz_ir::{
    BlockId, FCmpPred, FuncId, FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpStatus,
    InterpValue, Interpreter, Module, ModuleBuilder, Opcode, TypeId, ValueId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use super::simplify_tag_phis;
use crate::analysis::CfgInfo;
use crate::passes::cfg_simplify::{CfgSimplifyPass, LazyValUses};
use crate::passes::dce_dse::DseAdcePass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

const NONE: u128 = 0xfe;
const INTS: [i64; 7] = [i64::MIN, -2, -1, 0, 1, 2, i64::MAX];
const ALL_WIDENINGS: [Option<Opcode>; 3] = [None, Some(Opcode::ZExt), Some(Opcode::SExt)];

/// Builds `name(selector, x, y)`: `selector == 0` enters the first arm, anything else the second.
/// `arms` returns the merged `i8` for each arm and `finish` consumes the phi.
fn merged(
    params: Vec<TypeId>,
    arms: impl Fn(&mut FunctionBuilder<'_>, usize) -> ValueId,
    finish: impl Fn(&mut FunctionBuilder<'_>, ValueId),
) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("merged", params, vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let blocks = [fb.create_block(), fb.create_block()];
        let merge = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_first = fb.icmp(ICmpPred::Eq, fb.param(0), zero);
        fb.branch(is_first, blocks[0], blocks[1]);
        let mut incoming = Vec::new();
        for (index, block) in blocks.into_iter().enumerate() {
            fb.switch_to_block(block);
            incoming.push((block, arms(&mut fb, index)));
            fb.jump(merge);
        }
        fb.switch_to_block(merge);
        let (_, phi) = fb.phi(TypeId::I8, &incoming);
        finish(&mut fb, phi);
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, fid)
}

/// `a.cmp(&b)` as an `i8`: `a < b ? -1 : (a != b)`.
fn int_order(fb: &mut FunctionBuilder<'_>, is_signed: bool, a: ValueId, b: ValueId) -> ValueId {
    let less = fb.icmp(if is_signed { ICmpPred::Slt } else { ICmpPred::Ult }, a, b);
    let differs = fb.icmp(ICmpPred::Ne, a, b);
    let positive = fb.cast(Opcode::ZExt, differs, TypeId::I8);
    let minus_one = fb.const_int(TypeId::I8, 0xff);
    fb.select(less, minus_one, positive)
}

/// `a.partial_cmp(&b)` as an `i8` with `unordered` for NaN.
fn float_order(fb: &mut FunctionBuilder<'_>, a: ValueId, b: ValueId, unordered: u128) -> ValueId {
    let at_most = fb.fcmp(FCmpPred::Ole, a, b);
    let at_least = fb.fcmp(FCmpPred::Oge, a, b);
    let [minus_one, zero, one, unordered] =
        [0xff, 0, 1, unordered].map(|value| fb.const_int(TypeId::I8, value));
    let not_greater = fb.select(at_least, zero, minus_one);
    let not_less = fb.select(at_least, one, unordered);
    fb.select(at_most, not_greater, not_less)
}

fn ask(fb: &mut FunctionBuilder<'_>, pred: ICmpPred, tag: ValueId, constant: i8, widen: Option<Opcode>) -> ValueId {
    let (tag, ty) = match widen {
        Some(op) => (fb.cast(op, tag, TypeId::I64), TypeId::I64),
        None => (tag, TypeId::I8),
    };
    let constant = fb.const_int(ty, i128::from(constant) as u128);
    fb.icmp(pred, tag, constant)
}

fn return_bool(fb: &mut FunctionBuilder<'_>, value: ValueId) {
    let wide = fb.cast(Opcode::ZExt, value, TypeId::I64);
    fb.ret(&[wide]);
}

fn answer_tags(module: &mut Module, fid: FuncId) -> bool {
    let func = module.defined_func_mut(fid).unwrap();
    let changed = simplify_tag_phis(func, &mut None, &mut None, &mut LazyValUses::empty());
    verify_module(module).unwrap();
    changed
}

fn run(module: &Module, fid: FuncId, args: &[InterpValue]) -> u64 {
    let outcome = Interpreter::new(module, InterpConfig::default()).run(fid, args).unwrap();
    match outcome.status {
        InterpStatus::Returned(values) => match values.as_slice() {
            [InterpValue::Int { bits, .. }] => *bits as u64,
            other => panic!("unexpected result {other:?}"),
        },
        other => panic!("unexpected status {other:?}"),
    }
}

fn int(value: i64) -> InterpValue {
    InterpValue::int(value as u64 as u128, 64)
}

fn dump(module: &Module, fid: FuncId) -> String {
    wz_ir::print::print_function(module, module.defined_func(fid).unwrap())
}

fn count_ops(module: &Module, fid: FuncId, wanted: &[Opcode]) -> usize {
    let func = module.defined_func(fid).unwrap();
    CfgInfo::compute(func)
        .rpo()
        .iter()
        .flat_map(|&block| func.block_insts(block))
        .filter(|iid| wanted.contains(&func.insts[iid.index()].op))
        .count()
}

fn i8_phis(module: &Module, fid: FuncId) -> usize {
    let func = module.defined_func(fid).unwrap();
    (0..func.blocks.len())
        .flat_map(|block| func.block_insts(BlockId::from_usize(block)))
        .map(|iid| func.insts[iid.index()])
        .filter(|inst| {
            inst.op == Opcode::Phi && func.value_type(inst.result) == Some(TypeId::I8)
        })
        .count()
}

#[test]
fn every_question_about_an_integer_order_keeps_its_answer() {
    for is_signed in [true, false] {
        for pred in ICmpPred::ALL {
            for constant in [-128, -2, -1, 0, 1, 2, 127] {
                for widen in ALL_WIDENINGS {
                    let (mut module, fid) = merged(
                        vec![TypeId::I64; 3],
                        |fb, arm| {
                            if arm == 0 {
                                return fb.const_int(TypeId::I8, NONE);
                            }
                            let (x, y) = (fb.param(1), fb.param(2));
                            int_order(fb, is_signed, x, y)
                        },
                        |fb, tag| {
                            let answer = ask(fb, pred, tag, constant, widen);
                            return_bool(fb, answer);
                        },
                    );
                    let original = module.clone();
                    assert!(answer_tags(&mut module, fid), "{pred:?} {constant} {widen:?}");
                    for arm in [0, 1] {
                        for x in INTS {
                            for y in INTS {
                                let args = [int(arm), int(x), int(y)];
                                assert_eq!(
                                    run(&module, fid, &args),
                                    run(&original, fid, &args),
                                    "{pred:?} {constant} {widen:?} on {arm} {x} {y}:\n{}",
                                    dump(&module, fid)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_question_about_a_float_order_keeps_its_answer_for_nan() {
    let floats = [f64::NEG_INFINITY, -1.0, -0.0, 0.0, 2.5, f64::NAN];
    for unordered in [NONE, 1] {
        for pred in ICmpPred::ALL {
            for constant in [-2, -1, 0, 1] {
                for widen in ALL_WIDENINGS {
                    let (mut module, fid) = merged(
                        vec![TypeId::I64, TypeId::F64, TypeId::F64],
                        |fb, arm| {
                            if arm == 0 {
                                return fb.const_int(TypeId::I8, 0);
                            }
                            let (x, y) = (fb.param(1), fb.param(2));
                            float_order(fb, x, y, unordered)
                        },
                        |fb, tag| {
                            let answer = ask(fb, pred, tag, constant, widen);
                            return_bool(fb, answer);
                        },
                    );
                    let original = module.clone();
                    assert!(answer_tags(&mut module, fid), "{pred:?} {constant} {widen:?}");
                    for x in floats {
                        for y in floats {
                            let args = [int(1), InterpValue::f64(x), InterpValue::f64(y)];
                            assert_eq!(
                                run(&module, fid, &args),
                                run(&original, fid, &args),
                                "{pred:?} {constant} {widen:?} on {x} {y}:\n{}",
                                dump(&module, fid)
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_select_on_an_unrelated_condition_is_answered_by_that_condition() {
    for (if_true, if_false) in [(1, 0), (0, 1), (3, 4)] {
        let (mut module, fid) = merged(
            vec![TypeId::I64; 2],
            |fb, arm| {
                if arm == 0 {
                    return fb.const_int(TypeId::I8, NONE);
                }
                let condition = fb.cast(Opcode::Trunc, fb.param(1), TypeId::I1);
                let if_true = fb.const_int(TypeId::I8, if_true);
                let if_false = fb.const_int(TypeId::I8, if_false);
                fb.select(condition, if_true, if_false)
            },
            |fb, tag| {
                let answer = ask(fb, ICmpPred::Eq, tag, 1, None);
                return_bool(fb, answer);
            },
        );
        let original = module.clone();
        assert!(answer_tags(&mut module, fid));
        for arm in [0, 1] {
            for x in [0, 1] {
                let args = [int(arm), int(x)];
                assert_eq!(run(&module, fid, &args), run(&original, fid, &args));
            }
        }
    }
}

/// `if let Some(order) = number_order(..) { order.is_lt() != k } else { 2 }` with two integer
/// edges that meet before the float edge joins, as in the interpreter's compare handler.
fn compare_handler() -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let params = vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I32];
    let fid = mb.declare_function("op_compare", params, vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let (kind, x, y, word) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let entry = fb.create_block();
        let [small, boxed, float, neither, ints, some, taken, fallen, none] =
            std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        fb.switch(kind, neither, vec![(0, small), (1, boxed), (2, float)]);
        let mut orders = Vec::new();
        for (block, amount) in [(small, 16), (boxed, 8)] {
            fb.switch_to_block(block);
            let amount = fb.const_int(TypeId::I64, amount);
            let a = fb.binop(Opcode::Shl, InstFlags::NONE, x, amount);
            let b = fb.binop(Opcode::Shl, InstFlags::NONE, y, amount);
            orders.push((block, int_order(&mut fb, true, a, b)));
            fb.jump(ints);
        }
        fb.switch_to_block(neither);
        let missing = fb.const_int(TypeId::I8, NONE);
        orders.push((neither, missing));
        fb.jump(ints);
        fb.switch_to_block(float);
        let a = fb.cast(Opcode::Bitcast, x, TypeId::F64);
        let b = fb.cast(Opcode::Bitcast, y, TypeId::F64);
        let float_order = float_order(&mut fb, a, b, 1);
        fb.jump(some);
        fb.switch_to_block(ints);
        let (_, int_order) = fb.phi(TypeId::I8, &orders);
        let is_none = ask(&mut fb, ICmpPred::Eq, int_order, -2, None);
        fb.branch(is_none, none, some);
        fb.switch_to_block(some);
        let (_, order) = fb.phi(TypeId::I8, &[(float, float_order), (ints, int_order)]);
        let is_less = ask(&mut fb, ICmpPred::Slt, order, 0, Some(Opcode::SExt));
        let fifteen = fb.const_int(TypeId::I32, 15);
        let one = fb.const_int(TypeId::I32, 1);
        let zero = fb.const_int(TypeId::I32, 0);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, word, fifteen);
        let k = fb.binop(Opcode::And, InstFlags::NONE, shifted, one);
        let k = fb.icmp(ICmpPred::Ne, k, zero);
        let differs = fb.icmp(ICmpPred::Ne, is_less, k);
        fb.branch(differs, taken, fallen);
        for (block, result) in [(taken, 1), (fallen, 0), (none, 2)] {
            fb.switch_to_block(block);
            let result = fb.const_int(TypeId::I64, result);
            fb.ret(&[result]);
        }
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, fid)
}

#[test]
fn an_optional_order_is_never_materialised() {
    let (mut module, fid) = compare_handler();
    let original = module.clone();
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for _ in 0..3 {
        let func = module.defined_func_mut(fid).unwrap();
        CfgSimplifyPass.run(func, None, &cfg, &mut FunctionAnalysisCache::default()).unwrap();
        DseAdcePass.run(func, None, &cfg, &mut FunctionAnalysisCache::default()).unwrap();
    }
    verify_module(&module).unwrap();
    let text = dump(&module, fid);
    assert_eq!(count_ops(&module, fid, &[Opcode::Select, Opcode::SExt]), 0, "{text}");
    assert_eq!(count_ops(&module, fid, &[Opcode::FCmp]), 1, "one float compare:\n{text}");
    assert_eq!(i8_phis(&module, fid), 0, "{text}");
    let nan = f64::NAN.to_bits() as i64;
    let values = [0, 1, -1, 7, i64::MIN, i64::MAX, 2.5f64.to_bits() as i64, nan];
    for kind in 0..4 {
        for x in values {
            for y in values {
                for word in [0u128, 0x8000, 0xffff_7fff] {
                    let args = [int(kind), int(x), int(y), InterpValue::int(word, 32)];
                    assert_eq!(
                        run(&module, fid, &args),
                        run(&original, fid, &args),
                        "{kind} {x} {y} {word:#x}:\n{text}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_compare_handler_compiles_to_flags_and_one_bit_branch() {
    use wz_arm64::enc::SymRef;

    let (mut module, fid) = compare_handler();
    module.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    crate::pipeline::OptPipeline::for_post_lto(OptLevel::Aggressive, target)
        .run_module(&mut module, None)
        .unwrap();
    let text = dump(&module, fid);
    let ctx = wz_arm64::ModuleCtx {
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
    let compiled = wz_arm64::compile_module(&module, &ctx).unwrap();
    let words: Vec<u32> = compiled.functions[0]
        .bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let is_eor_lsr_15 = |word: &&u32| **word & 0xffe0_fc00 == 0x4a40_3c00;
    let is_sign_extend_byte = |word: &&u32| **word & 0x7fbf_fc00 == 0x1300_1c00;
    let is_mov_255 = |word: &&u32| **word & 0x7fff_ffe0 == 0x5280_1fe0;
    assert!(words.iter().any(|word| is_eor_lsr_15(&word)), "{text}\n{words:08x?}");
    assert!(!words.iter().any(|word| is_sign_extend_byte(&word)), "{text}\n{words:08x?}");
    assert!(!words.iter().any(|word| is_mov_255(&word)), "{text}\n{words:08x?}");
}

/// An arm pair of `None` and `value(x, y)`, asked whether it is negative.
fn is_left_alone(
    value: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId) -> ValueId,
    finish: impl Fn(&mut FunctionBuilder<'_>, ValueId),
) -> bool {
    let (mut module, fid) = merged(
        vec![TypeId::I64; 3],
        |fb, arm| {
            if arm == 0 {
                return fb.const_int(TypeId::I8, NONE);
            }
            let (x, y) = (fb.param(1), fb.param(2));
            value(fb, x, y)
        },
        finish,
    );
    let before = dump(&module, fid);
    let changed = answer_tags(&mut module, fid);
    assert_eq!(changed, before != dump(&module, fid));
    !changed
}

fn finish_with_is_negative(fb: &mut FunctionBuilder<'_>, tag: ValueId) {
    let answer = ask(fb, ICmpPred::Slt, tag, 0, None);
    return_bool(fb, answer);
}

#[test]
fn an_arm_that_is_not_known_stays_a_number() {
    assert!(is_left_alone(
        |fb, x, y| {
            let less = fb.icmp(ICmpPred::Slt, x, y);
            let payload = fb.cast(Opcode::Trunc, y, TypeId::I8);
            let one = fb.const_int(TypeId::I8, 1);
            fb.select(less, payload, one)
        },
        finish_with_is_negative,
    ));
    assert!(is_left_alone(
        |fb, x, _| fb.cast(Opcode::Trunc, x, TypeId::I8),
        finish_with_is_negative,
    ));
}

#[test]
fn compares_of_different_operands_or_signedness_stay_numbers() {
    assert!(is_left_alone(
        |fb, x, y| {
            let [minus_one, zero, one] = [0xff, 0, 1].map(|v| fb.const_int(TypeId::I8, v));
            let limit = fb.const_int(TypeId::I64, 9);
            let less = fb.icmp(ICmpPred::Slt, x, y);
            let is_limit = fb.icmp(ICmpPred::Eq, x, limit);
            let rest = fb.select(is_limit, zero, one);
            let negated = fb.select(is_limit, minus_one, one);
            fb.select(less, rest, negated)
        },
        finish_with_is_negative,
    ));
    assert!(is_left_alone(
        |fb, x, y| {
            let [minus_one, zero, one] = [0xff, 0, 1].map(|v| fb.const_int(TypeId::I8, v));
            let less = fb.icmp(ICmpPred::Slt, x, y);
            let below = fb.icmp(ICmpPred::Ult, x, y);
            let rest = fb.select(below, minus_one, one);
            fb.select(less, zero, rest)
        },
        finish_with_is_negative,
    ));
}

#[test]
fn a_number_that_is_needed_elsewhere_keeps_its_compares() {
    assert!(is_left_alone(
        |fb, x, y| int_order(fb, true, x, y),
        |fb, tag| {
            let answer = ask(fb, ICmpPred::Slt, tag, 0, None);
            let answer = fb.cast(Opcode::ZExt, answer, TypeId::I64);
            let tag = fb.cast(Opcode::ZExt, tag, TypeId::I64);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, answer, tag);
            fb.ret(&[sum]);
        },
    ));
}

#[test]
fn an_edge_never_gets_two_new_compares() {
    assert!(is_left_alone(
        |fb, x, y| {
            let [minus_one, zero, one] = [0xff, 0, 1].map(|v| fb.const_int(TypeId::I8, v));
            let at_least = fb.icmp(ICmpPred::Sge, x, y);
            let at_most = fb.icmp(ICmpPred::Sle, x, y);
            let not_less = fb.select(at_most, zero, one);
            fb.select(at_least, not_less, minus_one)
        },
        |fb, tag| {
            let is_less = ask(fb, ICmpPred::Eq, tag, -1, None);
            let is_equal = ask(fb, ICmpPred::Eq, tag, 0, None);
            let is_less = fb.cast(Opcode::ZExt, is_less, TypeId::I64);
            let is_equal = fb.cast(Opcode::ZExt, is_equal, TypeId::I64);
            let sum = fb.binop(Opcode::Sub, InstFlags::NONE, is_less, is_equal);
            fb.ret(&[sum]);
        },
    ));
}

/// Counts down from `n`, keeping `next(counter)` for the next iteration to ask about.
fn loop_carried(next: impl Fn(&mut FunctionBuilder<'_>, ValueId) -> ValueId) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let params = vec![TypeId::I64];
    let fid = mb.declare_function("looped", params, vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let [entry, body, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let first = fb.const_int(TypeId::I8, 1);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.jump(body);
        fb.switch_to_block(body);
        let (counter_phi, counter) = fb.phi(TypeId::I64, &[(entry, fb.param(0))]);
        let (tag_phi, tag) = fb.phi(TypeId::I8, &[(entry, first)]);
        let (total_phi, total) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let is_negative = ask(&mut fb, ICmpPred::Slt, tag, 0, None);
        let step = fb.cast(Opcode::ZExt, is_negative, TypeId::I64);
        let next_total = fb.binop(Opcode::Add, InstFlags::NONE, total, step);
        let one = fb.const_int(TypeId::I64, 1);
        let next_counter = fb.binop(Opcode::Sub, InstFlags::NONE, counter, one);
        let next_tag = next(&mut fb, counter);
        let is_done = fb.icmp(ICmpPred::Eq, next_counter, zero);
        fb.branch(is_done, exit, body);
        fb.add_phi_incoming(counter_phi, body, next_counter);
        fb.add_phi_incoming(tag_phi, body, next_tag);
        fb.add_phi_incoming(total_phi, body, next_total);
        fb.switch_to_block(exit);
        fb.ret(&[next_total]);
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, fid)
}

#[test]
fn a_back_edge_reuses_a_compare_but_never_gets_a_new_one() {
    let (mut module, fid) = loop_carried(|fb, counter| {
        let five = fb.const_int(TypeId::I64, 5);
        int_order(fb, true, counter, five)
    });
    let original = module.clone();
    assert!(answer_tags(&mut module, fid));
    for n in 1..12 {
        assert_eq!(run(&module, fid, &[int(n)]), run(&original, fid, &[int(n)]));
    }

    let (mut module, fid) = loop_carried(|fb, counter| {
        let five = fb.const_int(TypeId::I64, 5);
        let [minus_one, zero, one] = [0xff, 0, 1].map(|v| fb.const_int(TypeId::I8, v));
        let at_least = fb.icmp(ICmpPred::Sge, counter, five);
        let at_most = fb.icmp(ICmpPred::Sle, counter, five);
        let not_less = fb.select(at_most, zero, one);
        fb.select(at_least, not_less, minus_one)
    });
    let before = dump(&module, fid);
    assert!(!answer_tags(&mut module, fid));
    assert_eq!(before, dump(&module, fid));
}
