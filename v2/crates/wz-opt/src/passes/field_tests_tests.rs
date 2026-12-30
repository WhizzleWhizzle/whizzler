use wz_ir::{
    BlockId, FuncId, FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue,
    Interpreter, Module, ModuleBuilder, Opcode, TypeId, ValueId, verify_module,
};
use wz_target::{CallingConv, TargetSpec};

use super::merge_field_tests;

const TABLE: u64 = 0x7ffb;

fn build(body: impl Fn(&mut FunctionBuilder<'_>)) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let params = vec![TypeId::I64, TypeId::I64];
    let fid = mb.declare_function("fields", params, vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        body(&mut fb);
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, fid)
}

fn constant(fb: &mut FunctionBuilder<'_>, value: u64) -> ValueId {
    fb.const_int(TypeId::I64, u128::from(value))
}

fn with_const(fb: &mut FunctionBuilder<'_>, op: Opcode, lhs: ValueId, rhs: u64) -> ValueId {
    let rhs = constant(fb, rhs);
    fb.binop(op, InstFlags::NONE, lhs, rhs)
}

fn compare(fb: &mut FunctionBuilder<'_>, pred: ICmpPred, lhs: ValueId, rhs: u64) -> ValueId {
    let rhs = constant(fb, rhs);
    fb.icmp(pred, lhs, rhs)
}

/// `tag == 0xffff || (tag & 0x7fff) < 0x7ff9`: the word is no heap object.
fn is_scalar(fb: &mut FunctionBuilder<'_>, tag: ValueId) -> ValueId {
    let is_int = compare(fb, ICmpPred::Eq, tag, 0xffff);
    let low = with_const(fb, Opcode::And, tag, 0x7fff);
    let is_float = compare(fb, ICmpPred::Ult, low, 0x7ff9);
    fb.binop(Opcode::Or, InstFlags::NONE, is_int, is_float)
}

/// `(tag & 7) | ((tag >> 12) & 8)`: the dense index of a heap object.
fn dense_index(fb: &mut FunctionBuilder<'_>, tag: ValueId) -> ValueId {
    let low = with_const(fb, Opcode::And, tag, 7);
    let shifted = with_const(fb, Opcode::LShr, tag, 12);
    let high = with_const(fb, Opcode::And, shifted, 8);
    fb.binop(Opcode::Or, InstFlags::NONE, low, high)
}

fn return_const(fb: &mut FunctionBuilder<'_>, block: BlockId, value: u64) {
    fb.switch_to_block(block);
    let value = constant(fb, value);
    fb.ret(&[value]);
}

/// Two forks over the tag of the first parameter; `is_shared` lets both leave to one block.
fn forks(is_shared: bool, field_shift: u64) -> (Module, FuncId) {
    build(|fb| {
        let blocks: Vec<BlockId> = (0..5).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), field_shift);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        let index = dense_index(fb, tag);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], if is_shared { blocks[2] } else { blocks[4] });
        for (at, value) in [(2, 20), (3, 30), (4, 40)] {
            return_const(fb, blocks[at], value);
        }
    })
}

fn result_of(module: &Module, fid: FuncId, args: [u64; 2]) -> u128 {
    let args = args.map(|arg| InterpValue::int(u128::from(arg), 64));
    let outcome = Interpreter::new(module, InterpConfig::default()).run(fid, &args).unwrap();
    match outcome.status {
        InterpStatus::Returned(values) => match values.as_slice() {
            [InterpValue::Int { bits, .. }] => *bits,
            other => panic!("unexpected result {other:?}"),
        },
        other => panic!("unexpected status {other:?}"),
    }
}

fn words() -> impl Iterator<Item = u64> {
    let edges = [0, 1, 7, 8, 0x7ff8, 0x7ff9, 0x7ffa, TABLE, 0x7ffc, 0x7fff, 0x8000, 0xfff8];
    let more = [0xfff9, 0xfffa, 0xfffb, 0xfffe, 0xffff, 0x7ff3, 0xf003, 0x000b];
    let all = (0..=0xffff_u64).step_by(997).chain(edges).chain(more);
    all.flat_map(|tag| [tag << 48, tag << 48 | 0xffff_ffff_ffff])
}

/// Runs the merge and checks that it changed nothing but the number of compares.
fn merge(mut module: Module, fid: FuncId) -> (Module, bool) {
    let before: Vec<u128> = words().map(|word| result_of(&module, fid, [word, 5])).collect();
    let has_changed = merge_field_tests(module.defined_func_mut(fid).unwrap());
    verify_module(&module).unwrap();
    for (word, expected) in words().zip(before) {
        assert_eq!(result_of(&module, fid, [word, 5]), expected, "{word:#x}");
    }
    (module, has_changed)
}

/// The compare each reachable fork branches on.
fn fork_compares(module: &Module, fid: FuncId) -> Vec<(ICmpPred, u128)> {
    let func = module.defined_func(fid).unwrap();
    let branches = func.insts.iter().filter(|inst| inst.op == Opcode::Branch);
    branches
        .filter_map(|inst| {
            let cond = ValueId::new(func.inst_raw_operands(inst)[0]);
            let compare = func.insts[func.value_meta(cond)?.def as usize];
            let rhs = ValueId::new(func.inst_raw_operands(&compare)[1]);
            let constant = super::const_int_of(func, rhs)?.0;
            Some((ICmpPred::from_u16(compare.aux)?, constant))
        })
        .collect()
}

#[test]
fn one_kind_of_a_packed_word_needs_one_compare() {
    let (module, fid) = forks(true, 48);
    let (merged, has_changed) = merge(module, fid);
    assert!(has_changed);
    assert_eq!(fork_compares(&merged, fid), [(ICmpPred::Eq, u128::from(TABLE))]);
}

#[test]
fn second_fork_uses_what_the_first_one_proved() {
    let (module, fid) = forks(false, 48);
    let (merged, has_changed) = merge(module, fid);
    assert!(has_changed);
    assert_eq!(fork_compares(&merged, fid), [(ICmpPred::Eq, u128::from(TABLE))]);
    let branches = merged.defined_func(fid).unwrap().insts.iter();
    assert_eq!(branches.filter(|inst| inst.op == Opcode::Branch).count(), 2);
}

#[test]
fn a_field_too_wide_to_list_is_left_alone() {
    let (module, fid) = forks(true, 47);
    assert!(!merge(module, fid).1);
}

#[test]
fn forks_over_different_words_are_left_alone() {
    let (module, fid) = build(|fb| {
        let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), 48);
        let other = with_const(fb, Opcode::LShr, fb.param(1), 48);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        let index = dense_index(fb, other);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], blocks[2]);
        return_const(fb, blocks[2], 20);
        return_const(fb, blocks[3], 30);
    });
    assert!(!merge(module, fid).1);
}

#[test]
fn different_values_for_the_shared_block_keep_both_forks() {
    let (module, fid) = build(|fb| {
        let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let ten = constant(fb, 10);
        let eleven = constant(fb, 11);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), 48);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        let index = dense_index(fb, tag);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], blocks[2]);
        fb.switch_to_block(blocks[2]);
        let (_, phi) = fb.phi(TypeId::I64, &[(blocks[0], ten), (blocks[1], eleven)]);
        fb.ret(&[phi]);
        return_const(fb, blocks[3], 30);
    });
    let (merged, _) = merge(module, fid);
    let branches = merged.defined_func(fid).unwrap().insts.iter();
    assert_eq!(branches.filter(|inst| inst.op == Opcode::Branch).count(), 2);
}

#[test]
fn equal_values_for_the_shared_block_follow_the_merged_fork() {
    let (module, fid) = build(|fb| {
        let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let ten = constant(fb, 10);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), 48);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        let index = dense_index(fb, tag);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], blocks[2]);
        fb.switch_to_block(blocks[2]);
        let (_, phi) = fb.phi(TypeId::I64, &[(blocks[0], ten), (blocks[1], ten)]);
        fb.ret(&[phi]);
        fb.switch_to_block(blocks[3]);
        let (_, phi) = fb.phi(TypeId::I64, &[(blocks[1], ten)]);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, phi, phi);
        fb.ret(&[sum]);
    });
    let (merged, _) = merge(module, fid);
    assert_eq!(fork_compares(&merged, fid), [(ICmpPred::Eq, u128::from(TABLE))]);
}

#[test]
fn a_store_between_the_forks_keeps_both() {
    let (module, fid) = build(|fb| {
        let slot = fb.create_slot(8, 8);
        let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let address = fb.addr_of_slot(slot);
        let zero = constant(fb, 0);
        fb.store(address, zero, 8);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), 48);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        fb.store(address, fb.param(0), 8);
        let index = dense_index(fb, tag);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], blocks[2]);
        fb.switch_to_block(blocks[2]);
        let stored = fb.load(address, TypeId::I64, 8);
        fb.ret(&[stored]);
        return_const(fb, blocks[3], 30);
    });
    let (merged, has_changed) = merge(module, fid);
    assert!(has_changed);
    let branches = merged.defined_func(fid).unwrap().insts.iter();
    assert_eq!(branches.filter(|inst| inst.op == Opcode::Branch).count(), 2);
}

#[test]
fn an_index_that_is_read_later_keeps_both_forks() {
    let (module, fid) = build(|fb| {
        let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
        fb.switch_to_block(blocks[0]);
        let tag = with_const(fb, Opcode::LShr, fb.param(0), 48);
        let scalar = is_scalar(fb, tag);
        fb.branch(scalar, blocks[2], blocks[1]);
        fb.switch_to_block(blocks[1]);
        let index = dense_index(fb, tag);
        let is_table = compare(fb, ICmpPred::Eq, index, 3);
        fb.branch(is_table, blocks[3], blocks[2]);
        return_const(fb, blocks[2], 20);
        fb.switch_to_block(blocks[3]);
        fb.ret(&[index]);
    });
    let (merged, _) = merge(module, fid);
    let branches = merged.defined_func(fid).unwrap().insts.iter();
    assert_eq!(branches.filter(|inst| inst.op == Opcode::Branch).count(), 2);
}

#[test]
fn ranges_and_signed_compares_agree_with_the_original() {
    let preds = [ICmpPred::Slt, ICmpPred::Ule, ICmpPred::Sge, ICmpPred::Ne, ICmpPred::Ugt];
    for first in preds {
        for second in preds {
            let (module, fid) = build(|fb| {
                let blocks: Vec<BlockId> = (0..4).map(|_| fb.create_block()).collect();
                fb.switch_to_block(blocks[0]);
                let shifted = with_const(fb, Opcode::LShr, fb.param(0), 48);
                let field = fb.cast(Opcode::Trunc, shifted, TypeId::I16);
                let limit = fb.const_int(TypeId::I16, 0x9000);
                let outer = fb.icmp(first, field, limit);
                fb.branch(outer, blocks[2], blocks[1]);
                fb.switch_to_block(blocks[1]);
                let wide = fb.cast(Opcode::SExt, field, TypeId::I64);
                let moved = with_const(fb, Opcode::Add, wide, 0x1234);
                let inner = compare(fb, second, moved, 0x3000);
                fb.branch(inner, blocks[3], blocks[2]);
                return_const(fb, blocks[2], 20);
                return_const(fb, blocks[3], 30);
            });
            merge(module, fid);
        }
    }
}
