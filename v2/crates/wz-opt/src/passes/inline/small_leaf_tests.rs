use wz_ir::{
    BlockId, CallingConv, FuncId, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, InterpConfig, InterpValue,
    Linkage, Module, ModuleBuilder, Opcode, Signature, TypeId, ValueId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

use crate::diff_check_module;
use crate::passes::InlinePass;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

const CALLERS: usize = 5;

/// `leaf(x)` compares `x` with a constant of its own `tests` times and answers with the constant
/// that matched. `extra` adds that many instructions of arithmetic.
fn build_leaf(fb: &mut FunctionBuilder, tests: u128, extra: usize) {
    let x = fb.param(0);
    let mut sum = fb.const_int(TypeId::I64, 0);
    for index in 1..=tests {
        let key = fb.const_int(TypeId::I64, index * 3);
        let answer = fb.const_int(TypeId::I64, index);
        let is_key = fb.icmp(ICmpPred::Eq, x, key);
        sum = fb.select(is_key, answer, sum);
    }
    for _ in 0..extra {
        sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, x);
    }
    fb.ret(&[sum]);
}

fn define(
    mb: &mut ModuleBuilder,
    name: &str,
    linkage: Linkage,
    build: impl FnOnce(&mut FunctionBuilder),
) -> FuncId {
    let mut meta = FunctionMeta::new(TargetSpec::parse("aarch64-apple-darwin").unwrap().features);
    meta.linkage = linkage;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let id = mb.declare_function_with_meta(name, sig, meta);
    let mut fb = mb.build_function(id);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    build(&mut fb);
    fb.finish();
    id
}

fn count(module: &Module, caller: FuncId, op: Opcode) -> usize {
    let func = module.defined_func(caller).unwrap();
    (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)))
        .filter(|id| func.insts[id.index()].op == op)
        .count()
}

/// Whether the calls of a leaf shared by several callers disappear.
fn inlines(tests: u128, extra: usize) -> bool {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let leaf = define(&mut mb, "leaf", Linkage::Internal, |fb| build_leaf(fb, tests, extra));
    let callers: Vec<FuncId> = (0..CALLERS)
        .map(|index| {
            define(&mut mb, &format!("caller{index}"), Linkage::External, |fb| {
                let x: ValueId = fb.param(0);
                let answer = fb.call(leaf, &[x], TypeId::I64, None, None).unwrap();
                let doubled = fb.binop(Opcode::Add, InstFlags::NONE, answer, answer);
                fb.ret(&[doubled]);
            })
        })
        .collect();
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();
    verify_module(&module).unwrap();
    for bits in [0u128, 3, 6, 30] {
        let args = [InterpValue::Int { width: 64, bits }];
        diff_check_module(&before, &module, callers[0], &args, InterpConfig::default()).unwrap();
    }
    callers.iter().all(|&caller| count(&module, caller, Opcode::Call) == 0)
}

#[test]
fn constants_do_not_keep_a_small_leaf_from_every_caller() {
    assert!(inlines(12, 0));
}

#[test]
fn leaves_that_do_more_work_stay_shared() {
    assert!(!inlines(12, 26));
    assert!(!inlines(1, 60));
}

#[test]
fn work_and_constants_are_limited_separately() {
    for (tests, extra, expected) in [(12, 0, true), (12, 13, false), (3, 40, false)] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let leaf = define(&mut mb, "leaf", Linkage::Internal, |fb| build_leaf(fb, tests, extra));
        let module = mb.finish();
        let func = module.defined_func(leaf).unwrap();
        let insts = func.block_insts(BlockId::new(0)).count();
        assert_eq!(super::is_small(func, insts), expected, "{tests} tests, {extra} extra");
    }
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let leaf = define(&mut mb, "leaf", Linkage::Internal, |fb| build_leaf(fb, 2, 0));
    let module = mb.finish();
    assert!(!super::is_small(module.defined_func(leaf).unwrap(), 65));
}
