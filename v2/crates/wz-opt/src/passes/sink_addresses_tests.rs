use wz_ir::{
    CallingConv, FuncId, FunctionBuilder, FunctionMeta, ICmpPred, InterpConfig, InterpValue,
    Module, ModuleBuilder, Signature, TypeId, verify_module,
};
use wz_target::TargetSpec;

use super::*;
use crate::diff_check_module;

fn field(fb: &mut FunctionBuilder, base: ValueId, offset: u128) -> ValueId {
    let offset = fb.const_int(TypeId::I64, offset);
    fb.ptr_offset(base, offset)
}

fn call(fb: &mut FunctionBuilder, callee: FuncId, address: ValueId) {
    fb.call(callee, &[address], TypeId::VOID, None, None);
}

/// Runs the pass on `get(object, pick)`, whose body `build` emits into its entry block, and checks
/// that it still returns the same for a real object. Also returns the function before the pass.
fn sink_in(build: impl FnOnce(&mut FunctionBuilder, FuncId)) -> (bool, Function) {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let touch = mb.declare_function("touch", vec![TypeId::PTR], vec![], CallingConv::Rust);
    let mut fb = mb.build_function(touch);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let word = fb.param(0);
    let old = fb.load(word, TypeId::I64, 8);
    let doubled = fb.binop(Opcode::Add, InstFlags::NONE, old, old);
    fb.store(word, doubled, 8);
    fb.ret(&[]);
    fb.finish();

    let params = vec![TypeId::PTR, TypeId::I64];
    let get = mb.declare_function("get", params, vec![TypeId::I64], CallingConv::Rust);
    let mut fb = mb.build_function(get);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    build(&mut fb, touch);
    fb.finish();

    let mut module = mb.finish();
    let main = add_main(&mut module, get);
    verify_module(&module).unwrap();
    let before = module.clone();
    let func = module.defined_func_mut(get).unwrap();
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let loops = LoopForest::compute(func, &cfg, &dom);
    let changed = sink(func, &cfg, &dom, &loops);
    verify_module(&module).unwrap();
    for bits in 0..4 {
        let args = [InterpValue::Int { width: 64, bits }];
        diff_check_module(&before, &module, main, &args, InterpConfig::default()).unwrap();
    }
    (changed, module.defined_func(get).unwrap().clone())
}

/// `main(pick)` fills an object of eight words and returns `get(object, pick)` plus its words.
fn add_main(module: &mut Module, get: FuncId) -> FuncId {
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let meta = FunctionMeta::new(module.target.features);
    let main = module.define_function("main", sig, Some(meta));
    let func = module.defined_func_mut(main).unwrap();
    let mut fb = FunctionBuilder::new(func);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let slot = fb.create_slot(64, 8);
    let object = fb.addr_of_slot(slot);
    let pick = fb.param(0);
    for index in 0..8 {
        let word = fb.const_int(TypeId::I64, 3 + index);
        let place = field(&mut fb, object, index * 8);
        fb.store(place, word, 8);
    }
    let mut sum = fb.call(get, &[object, pick], TypeId::I64, None, None).unwrap();
    for index in 0..8 {
        let place = field(&mut fb, object, index * 8);
        let word = fb.load(place, TypeId::I64, 8);
        sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, word);
    }
    fb.ret(&[sum]);
    fb.finish();
    main
}

/// Splits on whether the second parameter equals `value` and returns the blocks of both answers.
fn split(fb: &mut FunctionBuilder, value: u128) -> (BlockId, BlockId) {
    let (yes, no) = (fb.create_block(), fb.create_block());
    let value = fb.const_int(TypeId::I64, value);
    let pick = fb.param(1);
    let is_equal = fb.icmp(ICmpPred::Eq, pick, value);
    fb.branch(is_equal, yes, no);
    (yes, no)
}

/// The offset from the first parameter of the address each call passes, with the block of its
/// definition and that of the call.
fn passed_addresses(func: &Function) -> Vec<(u128, BlockId, BlockId)> {
    let mut found = Vec::new();
    for bb in (0..func.blocks.len()).map(BlockId::from_usize) {
        for id in func.block_insts(bb) {
            if func.insts[id.index()].op != Opcode::Call {
                continue;
            }
            let address = *func.inst_raw_operands(&func.insts[id.index()]).last().unwrap();
            let def = InstId::new(func.values[address as usize].def);
            let ops = func.inst_raw_operands(&func.insts[def.index()]);
            if ValueId::new(ops[0]) == func.params[0] {
                let (offset, _) = const_int_of(func, ValueId::new(ops[1])).unwrap();
                found.push((offset, func.inst_links[def.index()].block, bb));
            }
        }
    }
    found
}

#[test]
fn an_address_is_computed_where_a_rare_path_passes_it_on() {
    let (changed, func) = sink_in(|fb, touch| {
        let object = fb.param(0);
        let inner = field(fb, object, 16);
        let nested = field(fb, inner, 8);
        let word = fb.load(nested, TypeId::I64, 8);
        let (first, rest) = split(fb, 1);
        fb.switch_to_block(first);
        call(fb, touch, nested);
        fb.ret(&[word]);
        fb.switch_to_block(rest);
        let (second, done) = split(fb, 2);
        fb.switch_to_block(second);
        call(fb, touch, nested);
        fb.ret(&[word]);
        fb.switch_to_block(done);
        fb.ret(&[word]);
    });
    assert!(changed);
    let passed = passed_addresses(&func);
    assert_eq!(passed.len(), 2);
    for (offset, def, call) in passed {
        assert_eq!((offset, def), (24, call));
    }
}

#[test]
fn one_computation_serves_the_uses_behind_it() {
    let (changed, func) = sink_in(|fb, touch| {
        let object = fb.param(0);
        let nested = field(fb, object, 24);
        let word = fb.load(nested, TypeId::I64, 8);
        let (rare, done) = split(fb, 1);
        fb.switch_to_block(rare);
        call(fb, touch, nested);
        let (again, after) = split(fb, 1);
        fb.switch_to_block(again);
        call(fb, touch, nested);
        fb.ret(&[word]);
        for block in [after, done] {
            fb.switch_to_block(block);
            fb.ret(&[word]);
        }
    });
    assert!(changed);
    let passed = passed_addresses(&func);
    assert_eq!(passed.len(), 2);
    assert_eq!(passed[0].1, passed[1].1);
    assert_ne!(passed[0].1, BlockId::new(0));
}

#[test]
fn a_nested_address_needed_at_once_skips_the_one_it_is_named_from() {
    let (changed, func) = sink_in(|fb, touch| {
        let object = fb.param(0);
        let inner = field(fb, object, 16);
        let nested = field(fb, inner, 8);
        call(fb, touch, nested);
        let word = fb.load(inner, TypeId::I64, 8);
        fb.ret(&[word]);
    });
    assert!(changed);
    assert_eq!(passed_addresses(&func), [(24, BlockId::new(0), BlockId::new(0))]);
}

#[test]
fn an_address_already_in_a_register_stays() {
    let (changed, func) = sink_in(|fb, touch| {
        let object = fb.param(0);
        let nested = field(fb, object, 24);
        call(fb, touch, nested);
        let word = fb.load(nested, TypeId::I64, 8);
        let (rare, done) = split(fb, 1);
        fb.switch_to_block(rare);
        call(fb, touch, nested);
        fb.ret(&[word]);
        fb.switch_to_block(done);
        fb.ret(&[word]);
    });
    assert!(!changed);
    assert!(passed_addresses(&func).iter().all(|&(_, def, _)| def == BlockId::new(0)));
}

#[test]
fn an_address_used_in_a_loop_is_computed_before_it() {
    let (changed, _) = sink_in(|fb, touch| {
        let object = fb.param(0);
        let nested = field(fb, object, 24);
        let word = fb.load(nested, TypeId::I64, 8);
        let (body, done) = (fb.create_block(), fb.create_block());
        let entry = BlockId::new(0);
        let five = fb.const_int(TypeId::I64, 5);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(body);
        fb.switch_to_block(body);
        let (phi, left) = fb.phi(TypeId::I64, &[(entry, five)]);
        call(fb, touch, nested);
        let next = fb.binop(Opcode::Sub, InstFlags::NONE, left, one);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_done = fb.icmp(ICmpPred::Eq, next, zero);
        fb.add_phi_incoming(phi, body, next);
        fb.branch(is_done, done, body);
        fb.switch_to_block(done);
        fb.ret(&[word]);
    });
    assert!(!changed);
}

#[test]
fn far_and_variable_offsets_stay() {
    for is_far in [true, false] {
        let (changed, _) = sink_in(|fb, touch| {
            let object = fb.param(0);
            let pick = fb.param(1);
            let place = if is_far { field(fb, object, 4096) } else { fb.ptr_offset(object, pick) };
            let word = fb.load(object, TypeId::I64, 8);
            let (rare, done) = split(fb, 9);
            fb.switch_to_block(rare);
            call(fb, touch, place);
            fb.ret(&[word]);
            fb.switch_to_block(done);
            fb.ret(&[word]);
        });
        assert!(!changed);
    }
}
