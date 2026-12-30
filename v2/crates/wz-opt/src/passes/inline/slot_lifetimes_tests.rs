use wz_ir::{BlockId, FuncId, Module, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::passes::{InlinePass, StackColoringPass};
use crate::pipeline::{OptPipeline, OptPipelineConfig};

/// `caller` calls `helper` twice. `helper` passes a 48-byte slot to an unknown function.
fn calling_twice(is_marked: bool) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
    let keep = mb.declare_extern("keep", sig);
    let helper = mb.declare_function("helper", vec![TypeId::I64], vec![], CallingConv::Rust);
    {
        let mut b = mb.build_function(helper);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let slot = b.create_slot(48, 8);
        let ptr = b.addr_of_slot(slot);
        if is_marked {
            b.lifetime_start(slot);
        }
        b.store(ptr, b.param(0), 8);
        b.call(keep, &[ptr], TypeId::VOID, None, None);
        if is_marked {
            b.lifetime_end(slot);
        }
        b.ret(&[]);
        b.finish();
    }
    let caller = mb.declare_function("caller", vec![TypeId::I64], vec![], CallingConv::Rust);
    {
        let mut b = mb.build_function(caller);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let x = b.param(0);
        b.call(helper, &[x], TypeId::VOID, None, None);
        b.call(helper, &[x], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    (mb.finish(), caller)
}

fn run(m: &mut Module, is_coloring: bool) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    if is_coloring {
        pipe.add_function_pass(StackColoringPass);
    }
    pipe.run_module(m, None).unwrap();
    verify_module(m).unwrap();
}

fn count(m: &Module, caller: FuncId, op: Opcode) -> usize {
    let func = m.defined_func(caller).unwrap();
    (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)))
        .filter(|iid| func.insts[iid.index()].op == op)
        .count()
}

#[test]
fn escaping_slots_of_successive_inlined_calls_share_space() {
    let (mut m, caller) = calling_twice(false);
    run(&mut m, true);
    assert_eq!(m.defined_func(caller).unwrap().slots.len(), 1);
}

#[test]
fn unmarked_slots_are_bounded_to_the_inlined_call() {
    for is_marked in [false, true] {
        let (mut m, caller) = calling_twice(is_marked);
        run(&mut m, false);
        assert_eq!(count(&m, caller, Opcode::LifetimeStart), 2);
        assert_eq!(count(&m, caller, Opcode::LifetimeEnd), 2);
    }
}
