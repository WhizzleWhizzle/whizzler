use wz_ir::{
    BlockId, CallTarget, CallingConv, FuncId, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, InterpConfig, InterpValue, Linkage,
    Module, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

use crate::diff_check_module;
use crate::passes::InlinePass;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

const GLUE: &str = "core::ptr::drop_glue::<Shared>";

fn define(
    mb: &mut ModuleBuilder,
    name: &str,
    params: &[TypeId],
    cold: bool,
    build: impl FnOnce(&mut FunctionBuilder),
) -> FuncId {
    let mut meta = FunctionMeta::new(TargetSpec::parse("aarch64-apple-darwin").unwrap().features);
    meta.cold = cold;
    meta.no_inline = cold;
    meta.linkage = if name == "main" { Linkage::External } else { Linkage::Internal };
    let id = mb.declare_function_with_meta(name, Signature::new(params.to_vec(), vec![], CallingConv::Rust), meta);
    let mut fb = mb.build_function(id);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    build(&mut fb);
    fb.finish();
    id
}

/// Lowers the count behind the pointer, or calls `free` when it is the last one.
fn build_glue(fb: &mut FunctionBuilder, free: FuncId) {
    let (last, shared) = (fb.create_block(), fb.create_block());
    let ptr = fb.param(0);
    let count = fb.load(ptr, TypeId::I64, 8);
    let one = fb.const_int(TypeId::I64, 1);
    let is_last = fb.icmp(ICmpPred::Eq, count, one);
    fb.branch(is_last, last, shared);
    fb.switch_to_block(last);
    fb.call(free, &[ptr], TypeId::VOID, None, None);
    fb.ret(&[]);
    fb.switch_to_block(shared);
    let fewer = fb.binop(Opcode::Sub, InstFlags::NONE, count, one);
    fb.store(ptr, fewer, 8);
    fb.ret(&[]);
}

#[derive(Clone, Copy, PartialEq)]
enum Site {
    Entry,
    AfterJump,
    BehindColdBranch,
}

/// How many calls of the glue are left in a cold function that releases a value at `site`.
fn calls_left(site: Site) -> usize {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let free = define(&mut mb, "free", &[TypeId::PTR], true, |fb| {
        let ptr = fb.param(0);
        let gone = fb.const_int(TypeId::I64, 99);
        fb.store(ptr, gone, 8);
        fb.ret(&[]);
    });
    let glue = define(&mut mb, GLUE, &[TypeId::PTR], false, |fb| build_glue(fb, free));
    let slow = define(&mut mb, "slow", &[TypeId::PTR], true, |fb| {
        let ptr = fb.param(0);
        if site != Site::Entry {
            let (release, done) = (fb.create_block(), fb.create_block());
            if site == Site::AfterJump {
                fb.jump(release);
            } else {
                let count = fb.load(ptr, TypeId::I64, 8);
                let five = fb.const_int(TypeId::I64, 5);
                let is_low = fb.icmp(ICmpPred::Ult, count, five);
                fb.branch(is_low, release, done);
            }
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.switch_to_block(release);
        }
        fb.call(glue, &[ptr], TypeId::VOID, None, None);
        fb.ret(&[]);
    });
    define(&mut mb, "main", &[TypeId::PTR], false, |fb| {
        let ptr = fb.param(0);
        fb.call(slow, &[ptr], TypeId::VOID, None, None);
        fb.ret(&[]);
    });
    let mut module = mb.finish();
    if site == Site::BehindColdBranch {
        module.functions[slow.index()].blocks[1].cold = true;
    }
    verify_module(&module).unwrap();
    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();
    verify_module(&module).unwrap();
    assert_same_counts(&before, &module, slow);
    count_calls(&module, slow, glue)
}

/// Runs `slow` on counts of 1, 2 and 7 in both modules through a caller that owns the count.
fn assert_same_counts(before: &Module, after: &Module, slow: FuncId) {
    let with_driver = |module: &Module| {
        let mut module = module.clone();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let driver = module.define_function("driver", sig, Some(FunctionMeta::new(module.target.features)));
        let func = module.defined_func_mut(driver).unwrap();
        let entry = func.create_block();
        let mut fb = FunctionBuilder::new(func);
        fb.switch_to_block(entry);
        let slot = fb.create_slot(8, 8);
        let ptr = fb.addr_of_slot(slot);
        let count = fb.param(0);
        fb.store(ptr, count, 8);
        fb.call(slow, &[ptr], TypeId::VOID, None, None);
        let left = fb.load(ptr, TypeId::I64, 8);
        fb.ret(&[left]);
        fb.finish();
        (module, driver)
    };
    let ((before, driver), (after, _)) = (with_driver(before), with_driver(after));
    for count in [1u128, 2, 7] {
        let args = [InterpValue::Int { width: 64, bits: count }];
        diff_check_module(&before, &after, driver, &args, InterpConfig::default()).unwrap();
    }
}

fn count_calls(module: &Module, caller: FuncId, callee: FuncId) -> usize {
    let func = module.defined_func(caller).unwrap();
    (0..func.blocks.len())
        .flat_map(|block| func.block_insts(BlockId::from_usize(block)))
        .map(|inst| func.insts[inst.index()])
        .filter(|inst| inst.op == Opcode::Call)
        .filter(|inst| func.aux_calls[inst.aux as usize].target == CallTarget::Direct(callee))
        .count()
}

#[test]
fn a_cold_function_releases_a_value_in_place_when_it_always_does() {
    assert_eq!(calls_left(Site::Entry), 0);
    assert_eq!(calls_left(Site::AfterJump), 0);
}

#[test]
fn a_cold_function_keeps_the_call_behind_a_cold_branch() {
    assert_eq!(calls_left(Site::BehindColdBranch), 1);
}
