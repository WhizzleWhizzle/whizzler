use wz_ir::{
    AtomicOrder, FunctionBuilder, FunctionMeta, ICmpPred, InterpConfig, InterpValue, ModuleBuilder,
    ParamKind, verify_module,
};

use super::*;
use crate::diff_check_module;

fn target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn sig(params: &[TypeId], returns: &[TypeId]) -> Signature {
    Signature::new(params.to_vec(), returns.to_vec(), CallingConv::Rust)
}

fn define(
    mb: &mut ModuleBuilder,
    name: &str,
    sig: Signature,
    linkage: Linkage,
    build: impl FnOnce(&mut FunctionBuilder),
) -> FuncId {
    let mut meta = FunctionMeta::new(target().features);
    meta.linkage = linkage;
    let id = mb.declare_function_with_meta(name, sig, meta);
    let mut fb = mb.build_function(id);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    build(&mut fb);
    fb.finish();
    id
}

fn load_at(fb: &mut FunctionBuilder, ptr: ValueId, offset: u128, ty: TypeId) -> ValueId {
    let ptr = if offset == 0 {
        ptr
    } else {
        let offset = fb.const_int(TypeId::I64, offset);
        fb.ptr_offset(ptr, offset)
    };
    fb.load(ptr, ty, 1)
}

/// Defines `main(x, y)`, which calls `callee` with the address of `{ x, y }` and then `rest`
/// zeros, returning what the callee returns.
fn define_main(mb: &mut ModuleBuilder, callee: FuncId, rest: usize) -> FuncId {
    define(
        mb,
        "main",
        sig(&[TypeId::I64, TypeId::I64], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let slot = fb.create_slot(16, 8);
            let ptr = fb.addr_of_slot(slot);
            let eight = fb.const_int(TypeId::I64, 8);
            let second = fb.ptr_offset(ptr, eight);
            let (x, y) = (fb.param(0), fb.param(1));
            fb.store(ptr, x, 8);
            fb.store(second, y, 8);
            let mut args = vec![ptr];
            args.resize_with(rest + 1, || fb.const_int(TypeId::I64, 0));
            let result = fb.call(callee, &args, TypeId::I64, None, None).unwrap();
            fb.ret(&[result]);
        },
    )
}

/// Runs the pass, checks the module still verifies and returns whether it changed.
fn promote(module: &mut Module) -> bool {
    promote_with(ArgPromotionPass::AfterHeapOpt, module)
}

fn promote_with(pass: ArgPromotionPass, module: &mut Module) -> bool {
    verify_module(module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    let preserved = pass
        .run(module, &cfg, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(module).unwrap();
    preserved != PreservedAnalyses::ALL
}

fn assert_same_result(before: &Module, after: &Module, main: FuncId, args: [u128; 2]) {
    let args = args.map(|bits| InterpValue::Int { width: 64, bits });
    let config = InterpConfig::default();
    assert!(
        wz_ir::Interpreter::new(before, config)
            .run(main, &args)
            .is_ok()
    );
    diff_check_module(before, after, main, &args, config).unwrap();
}

/// Builds an internal `callee(ptr) -> i64` with one caller and promotes it, checking that
/// running `main` still gives the same result.
fn promote_callee(
    build: impl FnOnce(&mut FunctionBuilder),
    flags: ValueFlags,
) -> (bool, Module, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let param = fb.param(0);
            fb.add_value_flags(param, flags);
            build(fb);
        },
    );
    let main = define_main(&mut mb, callee, 0);
    let mut module = mb.finish();
    let before = module.clone();
    let changed = promote(&mut module);
    for args in [[0, 0], [1, 2], [7, u128::from(u64::MAX)]] {
        assert_same_result(&before, &module, main, args);
    }
    (changed, module, callee)
}

fn params(module: &Module, id: FuncId) -> &[TypeId] {
    &module.func_signature(id).unwrap().params
}

fn assert_kept(build: impl FnOnce(&mut FunctionBuilder), flags: ValueFlags) {
    let (changed, module, callee) = promote_callee(build, flags);
    assert!(!changed);
    assert_eq!(params(&module, callee), [TypeId::PTR]);
}

fn count_op(func: &Function, op: Opcode) -> usize {
    (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
        .filter(|iid| func.insts[iid.index()].op == op)
        .count()
}

/// Returns the loaded value when the first word is not zero and zero otherwise, with the
/// load in its own block.
fn build_conditional_load(fb: &mut FunctionBuilder, offset: u128) {
    let ptr = fb.param(0);
    let first = fb.load(ptr, TypeId::I64, 8);
    let zero = fb.const_int(TypeId::I64, 0);
    let is_zero = fb.icmp(ICmpPred::Eq, first, zero);
    let (empty, full) = (fb.create_block(), fb.create_block());
    fb.branch(is_zero, empty, full);
    fb.switch_to_block(empty);
    fb.ret(&[zero]);
    fb.switch_to_block(full);
    let value = load_at(fb, ptr, offset, TypeId::I64);
    fb.ret(&[value]);
}

#[test]
fn passes_a_loaded_word_by_value_and_frees_the_caller_slot() {
    let (changed, mut module, callee) = promote_callee(
        |fb| {
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let sum = fb.add(value, one);
            fb.ret(&[sum]);
        },
        ValueFlags::NONE,
    );
    assert!(changed);
    assert_eq!(params(&module, callee), [TypeId::I64]);
    assert_eq!(
        count_op(module.defined_func(callee).unwrap(), Opcode::Load),
        0
    );

    let main = module.find_func_by_name("main").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    crate::OptPipeline::run_single_function_pass(
        &crate::passes::SroaMem2RegPass,
        &mut module,
        main,
        &cfg,
        &mut crate::pipeline::FunctionAnalysisCache::new(),
    )
    .unwrap();
    verify_module(&module).unwrap();
    let main = module.defined_func(main).unwrap();
    assert_eq!(count_op(main, Opcode::Store), 0);
    assert_eq!(count_op(main, Opcode::AddrOfSlot), 0);
}

#[test]
fn splits_a_pair_and_keeps_the_metadata_of_the_other_parameters() {
    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR, TypeId::PTR, TypeId::I64], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let (pair, out, extra) = (fb.param(0), fb.param(1), fb.param(2));
            fb.set_param_deref(1, 8, 8);
            fb.set_value_range(extra, ValueRange::new(0, 9));
            let low = fb.load(pair, TypeId::I32, 4);
            fb.set_value_range(low, ValueRange::new(0, 100));
            let high = load_at(fb, pair, 8, TypeId::I64);
            let low = fb.cast(Opcode::ZExt, low, TypeId::I64);
            let sum = fb.add(low, high);
            let sum = fb.add(sum, extra);
            fb.store(out, sum, 8);
            fb.ret(&[sum]);
        },
    );
    let main = define(
        &mut mb,
        "main",
        sig(&[TypeId::I64, TypeId::I64], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let (pair, out) = (fb.create_slot(16, 8), fb.create_slot(8, 8));
            let (pair, out) = (fb.addr_of_slot(pair), fb.addr_of_slot(out));
            let eight = fb.const_int(TypeId::I64, 8);
            let high = fb.ptr_offset(pair, eight);
            fb.store(pair, fb.param(0), 8);
            fb.store(high, fb.param(1), 8);
            fb.call(callee, &[pair, out, eight], TypeId::I64, None, None);
            let result = fb.load(out, TypeId::I64, 8);
            fb.ret(&[result]);
        },
    );
    let mut module = mb.finish();
    let before = module.clone();
    assert!(promote(&mut module));
    assert_same_result(&before, &module, main, [5, 6]);

    assert_eq!(
        params(&module, callee),
        [TypeId::I32, TypeId::I64, TypeId::PTR, TypeId::I64]
    );
    let func = module.defined_func(callee).unwrap();
    assert_eq!(func.param_deref, [(2, 8, 8)]);
    assert_eq!(
        func.value_range(func.params[0]),
        Some(ValueRange::new(0, 100))
    );
    assert_eq!(
        func.value_range(func.params[3]),
        Some(ValueRange::new(0, 9))
    );
}

#[test]
fn promotes_callees_first_so_wrappers_follow() {
    let mut mb = ModuleBuilder::new(target());
    let wrapper = mb.declare_function_with_meta(
        "wrapper",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        FunctionMeta {
            linkage: Linkage::Internal,
            ..FunctionMeta::new(target().features)
        },
    );
    let whole = define(
        &mut mb,
        "whole",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            fb.ret(&[value]);
        },
    );
    {
        let mut fb = mb.build_function(wrapper);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let tag = fb.load(ptr, TypeId::I64, 8);
        let rest = fb.call(whole, &[ptr], TypeId::I64, None, None).unwrap();
        let sum = fb.add(tag, rest);
        fb.ret(&[sum]);
        fb.finish();
    }
    let main = define_main(&mut mb, wrapper, 0);
    let mut module = mb.finish();
    let before = module.clone();
    assert!(promote(&mut module));
    assert_same_result(&before, &module, main, [21, 0]);
    assert_eq!(params(&module, whole), [TypeId::I64]);
    assert_eq!(params(&module, wrapper), [TypeId::I64]);
    assert_eq!(
        count_op(module.defined_func(wrapper).unwrap(), Opcode::Load),
        0
    );
}

#[test]
fn rewrites_invokes_and_tail_calls() {
    let mut mb = ModuleBuilder::new(target());
    let personality = mb.declare_extern("rust_eh_personality", sig(&[], &[TypeId::I32]));
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::Private,
        |fb| {
            let value = load_at(fb, fb.param(0), 8, TypeId::I64);
            fb.ret(&[value]);
        },
    );
    let forward = define(
        &mut mb,
        "forward",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            fb.tail_call(callee, &[fb.param(0)], None);
        },
    );
    let mut meta = FunctionMeta::new(target().features);
    meta.personality = Some(personality);
    let invoker =
        mb.declare_function_with_meta("invoker", sig(&[TypeId::PTR], &[TypeId::I64]), meta);
    {
        let mut fb = mb.build_function(invoker);
        let entry = fb.create_block();
        let normal = fb.create_block();
        let unwind = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let (_, result) = fb.invoke(callee, &[ptr], TypeId::I64, normal, unwind, None, None);
        fb.switch_to_block(normal);
        fb.ret(&[result.unwrap()]);
        fb.switch_to_block(unwind);
        let (_, pad) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
        fb.resume(pad);
        fb.finish();
    }
    let main = define_main(&mut mb, forward, 0);
    let mut module = mb.finish();
    let before = module.clone();
    assert!(promote(&mut module));
    assert_same_result(&before, &module, main, [3, 4]);
    assert_eq!(params(&module, callee), [TypeId::I64]);
    for caller in [forward, invoker] {
        assert_eq!(params(&module, caller), [TypeId::PTR]);
        assert_eq!(
            count_op(module.defined_func(caller).unwrap(), Opcode::Load),
            1
        );
    }
}

/// `callee(ptr, other)` writes `other` and then reads `ptr`.
fn promote_after_write(flags: ValueFlags, deref: u32) -> (bool, Vec<TypeId>) {
    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR, TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let (ptr, other) = (fb.param(0), fb.param(1));
            fb.add_value_flags(ptr, flags);
            fb.set_param_deref(0, deref, 8);
            let nine = fb.const_int(TypeId::I64, 9);
            fb.store(other, nine, 8);
            let value = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[value]);
        },
    );
    let main = define(
        &mut mb,
        "main",
        sig(&[TypeId::I64, TypeId::I64], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let (a, b) = (fb.create_slot(8, 8), fb.create_slot(8, 8));
            let (a, b) = (fb.addr_of_slot(a), fb.addr_of_slot(b));
            fb.store(a, fb.param(0), 8);
            let other = if flags.contains(ValueFlags::NO_ALIAS) {
                b
            } else {
                a
            };
            let result = fb.call(callee, &[a, other], TypeId::I64, None, None);
            fb.ret(&[result.unwrap()]);
        },
    );
    let mut module = mb.finish();
    let before = module.clone();
    let changed = promote(&mut module);
    assert_same_result(&before, &module, main, [4, 0]);
    (changed, params(&module, callee).to_vec())
}

#[test]
fn loads_after_a_write_need_no_alias() {
    assert_eq!(
        promote_after_write(ValueFlags::NO_ALIAS, 8),
        (true, vec![TypeId::I64, TypeId::PTR])
    );
    assert_eq!(
        promote_after_write(ValueFlags::NONE, 8),
        (false, vec![TypeId::PTR, TypeId::PTR])
    );
}

#[test]
fn ignores_writes_to_the_callees_own_slots() {
    let (changed, ..) = promote_callee(
        |fb| {
            let slot = fb.create_slot(8, 8);
            let slot = fb.addr_of_slot(slot);
            let one = fb.const_int(TypeId::I64, 1);
            fb.store(slot, one, 8);
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            let one = fb.load(slot, TypeId::I64, 8);
            let sum = fb.add(value, one);
            fb.ret(&[sum]);
        },
        ValueFlags::NONE,
    );
    assert!(changed);
}

#[test]
fn a_write_in_a_loop_reaches_the_load_before_it() {
    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR, TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let (ptr, other) = (fb.param(0), fb.param(1));
            fb.set_param_deref(0, 8, 8);
            let (body, done) = (fb.create_block(), fb.create_block());
            let limit = fb.const_int(TypeId::I64, 5);
            fb.jump(body);
            fb.switch_to_block(body);
            let value = fb.load(ptr, TypeId::I64, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let next = fb.add(value, one);
            fb.store(other, next, 8);
            let again = fb.icmp(ICmpPred::Ult, next, limit);
            fb.branch(again, body, done);
            fb.switch_to_block(done);
            fb.ret(&[next]);
        },
    );
    let main = define(
        &mut mb,
        "main",
        sig(&[TypeId::I64, TypeId::I64], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let slot = fb.create_slot(8, 8);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, fb.param(0), 8);
            let result = fb.call(callee, &[ptr, ptr], TypeId::I64, None, None);
            fb.ret(&[result.unwrap()]);
        },
    );
    let mut module = mb.finish();
    let before = module.clone();
    assert!(!promote(&mut module));
    assert_same_result(&before, &module, main, [1, 0]);
}

#[test]
fn conditional_loads_need_a_dereferenceable_parameter() {
    let (changed, module, callee) = promote_callee(
        |fb| {
            fb.set_param_deref(0, 16, 8);
            build_conditional_load(fb, 8);
        },
        ValueFlags::NONE,
    );
    assert!(changed);
    assert_eq!(params(&module, callee), [TypeId::I64, TypeId::I64]);

    assert_kept(|fb| build_conditional_load(fb, 8), ValueFlags::NONE);
    assert_kept(
        |fb| {
            fb.set_param_deref(0, 12, 8);
            build_conditional_load(fb, 8);
        },
        ValueFlags::NO_ALIAS,
    );
}

#[test]
fn a_load_behind_a_call_that_may_not_return_is_conditional() {
    let build = |deref: u32| {
        let mut mb = ModuleBuilder::new(target());
        let other = mb.declare_extern("other", sig(&[], &[]));
        let callee = define(
            &mut mb,
            "callee",
            sig(&[TypeId::PTR], &[TypeId::I64]),
            Linkage::Internal,
            |fb| {
                let ptr = fb.param(0);
                fb.add_value_flags(ptr, ValueFlags::NO_ALIAS);
                fb.set_param_deref(0, deref, 8);
                fb.call(other, &[], TypeId::VOID, None, None);
                let value = fb.load(ptr, TypeId::I64, 8);
                fb.ret(&[value]);
            },
        );
        define_main(&mut mb, callee, 0);
        mb.finish()
    };
    assert!(promote(&mut build(8)));
    assert!(!promote(&mut build(0)));
}

#[test]
fn facts_of_a_conditional_load_do_not_reach_the_parameter() {
    let (changed, module, callee) = promote_callee(
        |fb| {
            fb.set_param_deref(0, 16, 4);
            let ptr = fb.param(0);
            let first = fb.load(ptr, TypeId::I64, 8);
            fb.add_value_flags(first, ValueFlags::NO_UNDEF);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, first, zero);
            let (empty, full) = (fb.create_block(), fb.create_block());
            fb.branch(is_zero, empty, full);
            fb.switch_to_block(empty);
            fb.ret(&[zero]);
            fb.switch_to_block(full);
            let eight = fb.const_int(TypeId::I64, 8);
            let second = fb.ptr_offset(ptr, eight);
            let value = fb.load(second, TypeId::I64, 8);
            fb.add_value_flags(value, ValueFlags::NO_UNDEF);
            fb.set_value_range(value, ValueRange::new(1, 5));
            fb.ret(&[first]);
        },
        ValueFlags::NONE,
    );
    assert!(changed);
    let func = module.defined_func(callee).unwrap();
    let flags = |idx: usize| func.value_meta(func.params[idx]).unwrap().flags;
    assert!(flags(0).contains(ValueFlags::NO_UNDEF));
    assert!(!flags(1).contains(ValueFlags::NO_UNDEF));
    assert_eq!(func.value_range(func.params[1]), None);

    let main = module.defined_func(module.find_func_by_name("main").unwrap());
    let main = main.unwrap();
    let aligns: Vec<u32> = main
        .block_insts(BlockId::new(0))
        .map(|iid| main.insts[iid.index()])
        .filter(|inst| inst.op == Opcode::Load)
        .map(|inst| main.inst_raw_operands(&inst)[1])
        .collect();
    assert_eq!(aligns, [8, 4]);
}

/// Returns the second word when the first is one, and otherwise whether the second word is
/// below two (as 100 or 200). The load for the first case sits at the entry with its range,
/// which is where loop invariant code motion leaves it.
fn build_hoisted_variant_load(fb: &mut FunctionBuilder) {
    let ptr = fb.param(0);
    fb.set_param_deref(0, 16, 8);
    let tag = fb.load(ptr, TypeId::I64, 8);
    let flag = load_at(fb, ptr, 8, TypeId::I64);
    fb.add_value_flags(flag, ValueFlags::NO_UNDEF);
    fb.set_value_range(flag, ValueRange::new(0, 1));
    let one = fb.const_int(TypeId::I64, 1);
    let is_flag = fb.icmp(ICmpPred::Eq, tag, one);
    let (first, second) = (fb.create_block(), fb.create_block());
    fb.branch(is_flag, first, second);
    fb.switch_to_block(first);
    fb.ret(&[flag]);
    fb.switch_to_block(second);
    let number = load_at(fb, ptr, 8, TypeId::I64);
    let two = fb.const_int(TypeId::I64, 2);
    let small = fb.icmp(ICmpPred::Ult, number, two);
    let (low, high) = (
        fb.const_int(TypeId::I64, 100),
        fb.const_int(TypeId::I64, 200),
    );
    let result = fb.select(small, low, high);
    fb.ret(&[result]);
}

#[test]
fn facts_of_one_load_do_not_reach_another_load_of_the_same_word() {
    let (changed, mut module, callee) =
        promote_callee(build_hoisted_variant_load, ValueFlags::NONE);
    assert!(changed);
    let func = module.defined_func(callee).unwrap();
    assert_eq!(func.value_range(func.params[1]), None);
    let flags = func.value_meta(func.params[1]).unwrap().flags;
    assert!(!flags.contains(ValueFlags::NO_UNDEF));

    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    for pass in [
        &crate::passes::SccpPass as &dyn crate::pipeline::FunctionPass,
        &crate::passes::InstCombinePass,
    ] {
        crate::OptPipeline::run_single_function_pass(
            pass,
            &mut module,
            callee,
            &cfg,
            &mut crate::pipeline::FunctionAnalysisCache::new(),
        )
        .unwrap();
    }
    let main = module.find_func_by_name("main").unwrap();
    for args in [[0, 50], [0, 1], [1, 1]] {
        assert_same_result(&before, &module, main, args);
    }
}

#[test]
fn facts_reach_the_parameter_but_not_the_load_at_the_call() {
    let (changed, module, callee) = promote_callee(
        |fb| {
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            fb.set_value_range(value, ValueRange::new(0, 9));
            fb.add_value_flags(value, ValueFlags::NO_UNDEF);
            fb.ret(&[value]);
        },
        ValueFlags::NONE,
    );
    assert!(changed);
    let func = module.defined_func(callee).unwrap();
    assert_eq!(
        func.value_range(func.params[0]),
        Some(ValueRange::new(0, 9))
    );
    let main = module.find_func_by_name("main").unwrap();
    assert!(module.defined_func(main).unwrap().value_ranges.is_empty());
}

#[test]
fn a_load_after_synchronization_needs_no_alias() {
    let build = |fb: &mut FunctionBuilder| {
        fb.set_param_deref(0, 16, 8);
        let slot = fb.create_slot(8, 8);
        let ready = fb.addr_of_slot(slot);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.store(ready, zero, 8);
        fb.atomic_load(ready, TypeId::I64, 8, AtomicOrder::Acquire);
        let value = fb.load(fb.param(0), TypeId::I64, 8);
        fb.ret(&[value]);
    };
    assert_kept(build, ValueFlags::NONE);
    assert!(promote_callee(build, ValueFlags::NO_ALIAS).0);
}

#[test]
fn a_load_on_the_unwind_path_sees_the_writes_of_the_call() {
    let mut mb = ModuleBuilder::new(target());
    let personality = mb.declare_extern("rust_eh_personality", sig(&[], &[TypeId::I32]));
    let other = mb.declare_extern("other", sig(&[], &[]));
    let mut meta = FunctionMeta::new(target().features);
    meta.personality = Some(personality);
    meta.linkage = Linkage::Internal;
    let callee = mb.declare_function_with_meta("callee", sig(&[TypeId::PTR], &[TypeId::I64]), meta);
    {
        let mut fb = mb.build_function(callee);
        let (entry, normal, unwind) = (fb.create_block(), fb.create_block(), fb.create_block());
        fb.set_param_deref(0, 8, 8);
        fb.switch_to_block(entry);
        fb.invoke(other, &[], TypeId::VOID, normal, unwind, None, None);
        fb.switch_to_block(normal);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.ret(&[zero]);
        fb.switch_to_block(unwind);
        fb.landingpad(TypeId::PTR, personality, true, vec![]);
        let value = fb.load(fb.param(0), TypeId::I64, 8);
        fb.ret(&[value]);
        fb.finish();
    }
    define_main(&mut mb, callee, 0);
    let mut module = mb.finish();
    assert!(!promote(&mut module));
    assert_eq!(params(&module, callee), [TypeId::PTR]);
}

/// `callee(ptr, n)` returns the word behind `ptr` when `n` is zero, and otherwise calls itself
/// with the address of a slot (or with `ptr` itself) holding that word plus one.
fn recursive_module(same_pointer: bool) -> (Module, FuncId, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let mut meta = FunctionMeta::new(target().features);
    meta.linkage = Linkage::Internal;
    let callee = mb.declare_function_with_meta(
        "callee",
        sig(&[TypeId::PTR, TypeId::I64], &[TypeId::I64]),
        meta,
    );
    {
        let mut fb = mb.build_function(callee);
        let (entry, last, again) = (fb.create_block(), fb.create_block(), fb.create_block());
        fb.switch_to_block(entry);
        let (ptr, left) = (fb.param(0), fb.param(1));
        let slot = fb.create_slot(8, 8);
        let value = fb.load(ptr, TypeId::I64, 8);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_last = fb.icmp(ICmpPred::Eq, left, zero);
        fb.branch(is_last, last, again);
        fb.switch_to_block(last);
        fb.ret(&[value]);
        fb.switch_to_block(again);
        let one = fb.const_int(TypeId::I64, 1);
        let next = fb.add(value, one);
        let left = fb.sub(left, one);
        let address = fb.addr_of_slot(slot);
        fb.store(address, next, 8);
        let passed = if same_pointer { ptr } else { address };
        let result = fb.call(callee, &[passed, left], TypeId::I64, None, None);
        fb.ret(&[result.unwrap()]);
        fb.finish();
    }
    let main = define(
        &mut mb,
        "main",
        sig(&[TypeId::I64, TypeId::I64], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let slot = fb.create_slot(8, 8);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, fb.param(0), 8);
            let result = fb.call(callee, &[ptr, fb.param(1)], TypeId::I64, None, None);
            fb.ret(&[result.unwrap()]);
        },
    );
    (mb.finish(), callee, main)
}

#[test]
fn recursive_calls_load_from_the_pointer_they_pass() {
    let (mut module, callee, main) = recursive_module(false);
    let before = module.clone();
    assert!(promote(&mut module));
    assert_eq!(params(&module, callee), [TypeId::I64, TypeId::I64]);
    assert_same_result(&before, &module, main, [10, 4]);

    let (mut module, ..) = recursive_module(true);
    assert!(!promote(&mut module));
}

#[test]
fn keeps_parameters_with_any_other_use() {
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let value = fb.load(ptr, TypeId::I64, 8);
            let one = fb.const_int(TypeId::I64, 1);
            fb.store(ptr, one, 8);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let slot = fb.addr_of_slot(slot);
            fb.store(slot, ptr, 8);
            let value = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let index = fb.load(ptr, TypeId::I64, 8);
            let zero = fb.const_int(TypeId::I64, 0);
            let index = fb.binop(Opcode::And, InstFlags::NONE, index, zero);
            let element = fb.ptr_offset(ptr, index);
            let value = fb.load(element, TypeId::I64, 8);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
    assert_kept(
        |fb| {
            let zero = fb.const_int(TypeId::I64, 0);
            fb.ret(&[zero]);
        },
        ValueFlags::NO_ALIAS,
    );
}

#[test]
fn keeps_volatile_atomic_and_wide_loads() {
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let value = fb.load_with_flags(ptr, TypeId::I64, 8, InstFlags::VOLATILE);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let value = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Relaxed);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let value = fb.load(ptr, TypeId::I128, 8);
            let value = fb.cast(Opcode::Trunc, value, TypeId::I64);
            fb.ret(&[value]);
        },
        ValueFlags::NO_ALIAS,
    );
}

#[test]
fn keeps_parameters_that_need_three_scalars() {
    assert_kept(
        |fb| {
            let ptr = fb.param(0);
            let mut sum = fb.const_int(TypeId::I64, 0);
            for offset in [0, 4, 8] {
                let value = load_at(fb, ptr, offset, TypeId::I32);
                let value = fb.cast(Opcode::ZExt, value, TypeId::I64);
                sum = fb.add(sum, value);
            }
            fb.ret(&[sum]);
        },
        ValueFlags::NO_ALIAS,
    );
}

#[test]
fn keeps_parameters_only_read_in_cold_blocks() {
    assert_kept(
        |fb| {
            fb.set_param_deref(0, 16, 8);
            let (cold, done) = (fb.create_block(), fb.create_block());
            fb.set_block_cold(cold, true);
            let zero = fb.const_int(TypeId::I64, 0);
            let never = fb.const_int(TypeId::I1, 0);
            fb.branch(never, cold, done);
            fb.switch_to_block(cold);
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            fb.ret(&[value]);
            fb.switch_to_block(done);
            fb.ret(&[zero]);
        },
        ValueFlags::NO_ALIAS,
    );
}

/// Builds `callee(ptr, i64 * rest)` returning the sum of `loads` words behind `ptr`.
fn module_with_args(rest: usize, loads: u128, linkage: Linkage) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let mut types = vec![TypeId::PTR];
    types.resize(rest + 1, TypeId::I64);
    let callee = define(
        &mut mb,
        "callee",
        sig(&types, &[TypeId::I64]),
        linkage,
        |fb| {
            let ptr = fb.param(0);
            let mut sum = fb.const_int(TypeId::I64, 0);
            for word in 0..loads {
                let value = load_at(fb, ptr, word * 8, TypeId::I64);
                sum = fb.add(sum, value);
            }
            fb.ret(&[sum]);
        },
    );
    define_main(&mut mb, callee, rest);
    (mb.finish(), callee)
}

#[test]
fn arguments_must_stay_in_registers() {
    for (rest, loads, expected) in [(6, 2, true), (7, 1, true), (7, 2, false), (8, 1, false)] {
        let (mut module, _) = module_with_args(rest, loads, Linkage::Internal);
        assert_eq!(promote(&mut module), expected, "{rest} {loads}");
    }
    let (mut module, _) = module_with_args(5, 2, Linkage::Internal);
    module.target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    assert!(!args_fit_registers(
        &sig(&[TypeId::I64; 7], &[]),
        &module.target
    ));
    assert!(args_fit_registers(
        &sig(&[TypeId::I64; 6], &[]),
        &module.target
    ));
}

#[test]
fn keeps_functions_that_others_can_call() {
    for linkage in [
        Linkage::External,
        Linkage::LinkOnceOdr,
        Linkage::AvailableExternally,
    ] {
        let (mut module, _) = module_with_args(0, 1, linkage);
        assert!(!promote(&mut module), "{linkage}");
    }

    let (mut module, callee) = module_with_args(0, 1, Linkage::Internal);
    module.add_alias("other_name", callee, Linkage::External, Default::default());
    assert!(!promote(&mut module));

    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            fb.ret(&[value]);
        },
    );
    define_main(&mut mb, callee, 0);
    define(
        &mut mb,
        "address",
        sig(&[], &[TypeId::PTR]),
        Linkage::External,
        |fb| {
            let address = fb.addr_of_func(callee);
            fb.ret(&[address]);
        },
    );
    assert!(!promote(&mut mb.finish()));
}

#[test]
fn keeps_functions_reached_by_guaranteed_tail_calls() {
    let mut mb = ModuleBuilder::new(target());
    let callee = define(
        &mut mb,
        "callee",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::Internal,
        |fb| {
            let value = fb.load(fb.param(0), TypeId::I64, 8);
            fb.ret(&[value]);
        },
    );
    let forward = define(
        &mut mb,
        "forward",
        sig(&[TypeId::PTR], &[TypeId::I64]),
        Linkage::External,
        |fb| {
            let call = fb.tail_call(callee, &[fb.param(0)], None);
            fb.func_mut().insts[call.index()].flags = InstFlags::MUST_TAIL;
        },
    );
    let mut module = mb.finish();
    assert!(!promote(&mut module));
    assert_eq!(params(&module, forward), [TypeId::PTR]);
}

#[test]
fn keeps_struct_return_pointers() {
    let (mut module, callee) = module_with_args(0, 1, Linkage::Internal);
    let func = module.defined_func_mut(callee).unwrap();
    func.sig.param_attrs = vec![ParamAttrs::SRET];
    assert_eq!(func.sig.param_attr(0).kind, ParamKind::SRet);
    assert!(!may_have_promotable_param(func, &target()));
}

#[test]
fn runs_after_the_first_post_lto_inline_round_only_when_optimizing_for_speed() {
    for (level, expected) in [
        (OptLevel::Aggressive, true),
        (OptLevel::Default, true),
        (OptLevel::Size, false),
        (OptLevel::Less, false),
    ] {
        let (mut module, callee) = module_with_args(0, 1, Linkage::Internal);
        module.defined_func_mut(callee).unwrap().meta.no_inline = true;
        crate::OptPipeline::for_post_lto_early(level, module.target)
            .run_module(&mut module, None)
            .unwrap();
        let promoted = params(&module, callee) == [TypeId::I64];
        assert_eq!(promoted, expected, "{level:?}");
    }
}

/// `outer(p)` keeps `p` in a local environment and passes the address of that to `inner`, which
/// loads the word behind `p`.
fn module_with_captured_pointer() -> (Module, FuncId, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let word = || sig(&[TypeId::PTR], &[TypeId::I64]);
    let inner = define(&mut mb, "inner", word(), Linkage::Internal, |fb| {
        let env = fb.param(0);
        let captured = fb.load(env, TypeId::PTR, 8);
        let value = fb.load(captured, TypeId::I64, 8);
        fb.ret(&[value]);
    });
    let outer = define(&mut mb, "outer", word(), Linkage::Internal, |fb| {
        let slot = fb.create_slot(8, 8);
        let env = fb.addr_of_slot(slot);
        let captured = fb.param(0);
        fb.store(env, captured, 8);
        let value = fb.call(inner, &[env], TypeId::I64, None, None).unwrap();
        fb.ret(&[value]);
    });
    define_main(&mut mb, outer, 0);
    let mut module = mb.finish();
    for id in [inner, outer] {
        module.defined_func_mut(id).unwrap().meta.no_inline = true;
    }
    (module, inner, outer)
}

#[test]
fn a_pointer_captured_by_a_closure_is_promoted_once_the_environment_is_gone() {
    let (mut module, inner, outer) = module_with_captured_pointer();
    let main = module.functions.iter().find(|func| func.name == "main").unwrap().id;
    let before = module.clone();
    assert!(promote(&mut module));
    assert_eq!(params(&module, outer), [TypeId::PTR], "the environment still holds the pointer");

    let mut module = before.clone();
    crate::OptPipeline::for_post_lto(OptLevel::Aggressive, module.target)
        .run_module(&mut module, None)
        .unwrap();
    for id in [inner, outer] {
        if module.defined_func(id).is_some() {
            assert_eq!(params(&module, id), [TypeId::I64]);
        }
    }
    assert_same_result(&before, &module, main, [5, 6]);
}

#[test]
fn drop_glue_of_a_buffer_keeps_its_pointer_until_heap_opt_ran() {
    let mut mb = ModuleBuilder::new(target());
    let dealloc = mb.declare_extern(
        "___rust_dealloc",
        sig(&[TypeId::PTR, TypeId::I64, TypeId::I64], &[]),
    );
    let glue = define(&mut mb, "drop_glue", sig(&[TypeId::PTR], &[]), Linkage::Internal, |fb| {
        let capacity = load_at(fb, fb.param(0), 0, TypeId::I64);
        let buffer = load_at(fb, fb.param(0), 8, TypeId::PTR);
        let align = fb.const_int(TypeId::I64, 1);
        fb.call(dealloc, &[buffer, capacity, align], TypeId::VOID, None, None);
        fb.ret(&[]);
    });
    define(&mut mb, "main", sig(&[TypeId::PTR], &[]), Linkage::External, |fb| {
        let container = fb.param(0);
        fb.call(glue, &[container], TypeId::VOID, None, None);
        fb.ret(&[]);
    });
    let mut module = mb.finish();
    promote_with(ArgPromotionPass::BeforeHeapOpt, &mut module);
    assert_eq!(params(&module, glue), [TypeId::PTR]);
    promote_with(ArgPromotionPass::AfterHeapOpt, &mut module);
    assert_eq!(params(&module, glue), [TypeId::I64, TypeId::PTR]);
}
