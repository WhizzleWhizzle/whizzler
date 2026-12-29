use wz_ir::{
    BlockId, CallTarget, FuncId, FunctionMeta, ICmpPred, InstFlags, Module, ModuleBuilder, Opcode,
    Signature, TypeId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use super::InlinePass;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

const SITES: usize = 4;

fn builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

fn straight_leaf(mb: &mut ModuleBuilder, ty: TypeId, steps: usize) -> FuncId {
    let fid = mb.declare_function("leaf", vec![ty], vec![ty], CallingConv::Rust);
    let mut fb = mb.build_function(fid);
    let x = fb.param(0);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let op = if ty == TypeId::F64 { Opcode::FAdd } else { Opcode::Mul };
    let mut acc = x;
    for _ in 0..steps {
        acc = fb.binop(op, InstFlags::NONE, acc, x);
    }
    fb.ret(&[acc]);
    fb.finish();
    fid
}

fn looping_leaf(mb: &mut ModuleBuilder) -> FuncId {
    let params = vec![TypeId::F64, TypeId::I64];
    let fid = mb.declare_function("leaf", params, vec![TypeId::F64], CallingConv::Rust);
    let mut fb = mb.build_function(fid);
    let (x, n) = (fb.param(0), fb.param(1));
    let entry = fb.create_block();
    let body = fb.create_block();
    let done = fb.create_block();
    fb.switch_to_block(entry);
    let zero = fb.const_int(TypeId::I64, 0);
    let one = fb.const_int(TypeId::I64, 1);
    fb.jump(body);
    fb.switch_to_block(body);
    let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
    let (acc_phi, mut acc) = fb.phi(TypeId::F64, &[(entry, x)]);
    for _ in 0..20 {
        acc = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, x);
    }
    let next = fb.add(i, one);
    fb.add_phi_incoming(i_phi, body, next);
    fb.add_phi_incoming(acc_phi, body, acc);
    let more = fb.icmp(ICmpPred::Ult, next, n);
    fb.branch(more, body, done);
    fb.switch_to_block(done);
    fb.ret(&[acc]);
    fb.finish();
    fid
}

fn calls_left(mut mb: ModuleBuilder, leaf: FuncId, params: Vec<TypeId>, cold: bool) -> usize {
    let mut meta = FunctionMeta::new(mb.module().target.features);
    meta.cold = cold;
    let ty = params[0];
    let signature = Signature::new(params.clone(), vec![ty], CallingConv::Rust);
    let caller = mb.declare_function_with_meta("caller", signature, meta);
    let mut fb = mb.build_function(caller);
    let mut args: Vec<_> = (0..params.len()).map(|i| fb.param(i)).collect();
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    for _ in 0..SITES {
        args[0] = fb.call(leaf, &args, ty, None, None).unwrap();
    }
    fb.ret(&args[..1]);
    fb.finish();

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();
    verify_module(&module).unwrap();
    count_calls(&module, caller, leaf)
}

fn count_calls(module: &Module, caller: FuncId, callee: FuncId) -> usize {
    let func = module.defined_func(caller).unwrap();
    (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
        .map(|iid| func.insts[iid.index()])
        .filter(|inst| inst.op == Opcode::Call)
        .filter(|inst| func.aux_calls[inst.aux as usize].target == CallTarget::Direct(callee))
        .count()
}

#[test]
fn small_fp_leaf_is_copied_to_every_warm_call() {
    let mut mb = builder();
    let leaf = straight_leaf(&mut mb, TypeId::F64, 28);
    assert_eq!(calls_left(mb, leaf, vec![TypeId::F64], false), 0);
}

#[test]
fn larger_fp_leaf_stays_a_call() {
    let mut mb = builder();
    let leaf = straight_leaf(&mut mb, TypeId::F64, 29);
    assert_eq!(calls_left(mb, leaf, vec![TypeId::F64], false), SITES);
}

#[test]
fn integer_leaf_of_the_same_size_is_not_copied_everywhere() {
    let mut mb = builder();
    let leaf = straight_leaf(&mut mb, TypeId::I64, 28);
    assert_ne!(calls_left(mb, leaf, vec![TypeId::I64], false), 0);
}

#[test]
fn looping_fp_leaf_stays_a_call() {
    let mut mb = builder();
    let leaf = looping_leaf(&mut mb);
    assert_eq!(calls_left(mb, leaf, vec![TypeId::F64, TypeId::I64], false), SITES);
}

#[test]
fn cold_caller_keeps_its_calls() {
    let mut mb = builder();
    let leaf = straight_leaf(&mut mb, TypeId::F64, 28);
    assert_eq!(calls_left(mb, leaf, vec![TypeId::F64], true), SITES);
}
