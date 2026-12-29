use wz_ir::{
    CallingConv, FuncId, FunctionBuilder, FunctionMeta, ICmpPred, InterpConfig, InterpValue,
    Linkage, Module, ModuleBuilder, ParamAttrs, Pointer, Signature, TypeId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

use super::*;
use crate::diff_check_module;
use crate::passes::InlinePass;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

const SITES: usize = 6;

#[derive(Clone, Copy)]
struct Shape {
    constant_args: usize,
    decided: usize,
    padding: usize,
    has_loop: bool,
    into_slot: bool,
}

const FOLDING: Shape =
    Shape { constant_args: 2, decided: 2, padding: 10, has_loop: false, into_slot: true };

/// Stores `value` to `dst` when `param` is above 8, else 5, and continues in a new block.
fn build_choice(fb: &mut FunctionBuilder, param: ValueId, dst: ValueId, value: ValueId) {
    let [above, below, next] = std::array::from_fn(|_| fb.create_block());
    let eight = fb.const_int(TypeId::I64, 8);
    let five = fb.const_int(TypeId::I64, 5);
    let is_above = fb.icmp(ICmpPred::Ugt, param, eight);
    fb.branch(is_above, above, below);
    fb.switch_to_block(above);
    fb.store(dst, value, 8);
    fb.jump(next);
    fb.switch_to_block(below);
    fb.store(dst, five, 8);
    fb.jump(next);
    fb.switch_to_block(next);
}

/// `build(out, value, a, b)` writes one word through `out`.
fn build_constructor(fb: &mut FunctionBuilder, shape: Shape) {
    let (out, value) = (fb.param(0), fb.param(1));
    for index in 0..shape.decided {
        let param = fb.param(2 + index % 2);
        build_choice(fb, param, out, value);
    }
    let mut word = fb.load(out, TypeId::I64, 8);
    for _ in 0..shape.padding {
        word = fb.binop(Opcode::Xor, wz_ir::InstFlags::NONE, word, value);
        word = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, word, value);
    }
    fb.store(out, word, 8);
    if shape.has_loop {
        let (body, done) = (fb.create_block(), fb.create_block());
        fb.jump(body);
        fb.switch_to_block(body);
        let left = fb.load(out, TypeId::I64, 8);
        let half = fb.const_int(TypeId::I64, 1);
        let next = fb.binop(Opcode::LShr, wz_ir::InstFlags::NONE, left, half);
        fb.store(out, next, 8);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_done = fb.icmp(ICmpPred::Eq, next, zero);
        fb.branch(is_done, done, body);
        fb.switch_to_block(done);
    }
    fb.ret(&[]);
}

/// `main(value, spare, ptr)` calls the constructor at several sites and returns the sum.
fn module(shape: Shape) -> (Module, FuncId, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.linkage = Linkage::Internal;
    let mut sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    sig.param_attrs = vec![ParamAttrs::default(); 4];
    sig.param_attrs[0] = ParamAttrs::SRET;
    let build = mb.declare_function_with_meta("build", sig, meta);
    let mut fb = mb.build_function(build);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    build_constructor(&mut fb, shape);
    fb.finish();

    let main = mb.declare_function(
        "main",
        vec![TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(main);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let value = fb.param(0);
    let mut sum = value;
    for _ in 0..SITES {
        let out = if shape.into_slot {
            let slot = fb.create_slot(8, 8);
            fb.addr_of_slot(slot)
        } else {
            fb.param(1)
        };
        let args = [16, 8].map(|constant| fb.const_int(TypeId::I64, constant));
        let arg = |index: usize| if index < shape.constant_args { args[index] } else { value };
        fb.call(build, &[out, value, arg(0), arg(1)], TypeId::VOID, None, None);
        let word = fb.load(out, TypeId::I64, 8);
        sum = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, sum, word);
    }
    fb.ret(&[sum]);
    fb.finish();
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, build, main)
}

fn threshold(shape: Shape) -> Option<u32> {
    let (module, build, main) = module(shape);
    let (callee, caller) = (module.defined_func(build).unwrap(), module.defined_func(main).unwrap());
    let call = caller
        .block_insts(BlockId::new(0))
        .map(|id| caller.insts[id.index()])
        .find(|inst| inst.op == Opcode::Call)
        .unwrap();
    let insts = (0..callee.blocks.len())
        .map(|bb| callee.block_insts(BlockId::from_usize(bb)).count())
        .sum();
    constructor_threshold(caller, &call, callee, insts, SITES)
}

#[test]
fn constants_that_decide_several_branches_make_a_shared_constructor_worth_inlining() {
    assert_eq!(threshold(FOLDING), Some(u32::MAX));
    let (mut module, _, main) = module(FOLDING);
    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();
    verify_module(&module).unwrap();
    let caller = module.defined_func(main).unwrap();
    let is_call = |id: wz_ir::InstId| caller.insts[id.index()].op == Opcode::Call;
    let blocks = (0..caller.blocks.len()).map(BlockId::from_usize);
    assert_eq!(blocks.flat_map(|bb| caller.block_insts(bb)).filter(|&id| is_call(id)).count(), 0);
    for bits in [0u128, 3, 77] {
        let args = [
            InterpValue::Int { width: 64, bits },
            InterpValue::Ptr(Pointer::NULL),
        ];
        diff_check_module(&before, &module, main, &args, InterpConfig::default()).unwrap();
    }
}

#[test]
fn other_calls_keep_the_usual_threshold() {
    let shapes = [
        Shape { constant_args: 1, ..FOLDING },
        Shape { decided: 1, ..FOLDING },
        Shape { padding: 60, ..FOLDING },
        Shape { has_loop: true, ..FOLDING },
        Shape { into_slot: false, ..FOLDING },
    ];
    for (index, shape) in shapes.into_iter().enumerate() {
        assert_eq!(threshold(shape), None, "shape {index}");
    }
}
