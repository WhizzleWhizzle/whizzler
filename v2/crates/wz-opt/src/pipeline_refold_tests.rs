use wz_ir::{
    BlockId, CallingConv, FuncId, ICmpPred, Module, ModuleBuilder, Opcode, Signature, SlotId,
    TargetSpec, TypeId, ValueFlags, verify_module,
};
use wz_target::OptLevel;

use super::RefoldGvnPass;
use crate::passes::GvnPass;
use crate::pipeline::{FunctionPass, OptPipeline, OptPipelineConfig};

fn target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn run(module: &mut Module, pass: impl FunctionPass + 'static) {
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target()));
    pipe.add_function_pass(pass);
    pipe.run_module(module, None).unwrap();
    verify_module(module).unwrap();
}

fn count(module: &Module, fid: FuncId, op: Opcode) -> usize {
    let f = module.defined_func(fid).unwrap();
    (0..f.blocks.len())
        .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
        .filter(|&iid| f.insts[iid.index()].op == op)
        .count()
}

/// Returns the strong count twice, before and after a store to the owner and a test that is
/// already decided when `repeat_test` is set. The undecided side calls an unknown function.
fn reads_count_again(owner_is_noalias: bool, repeat_test: bool) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let opaque = mb.declare_extern(
        "opaque",
        Signature::new(vec![TypeId::PTR], Vec::new(), CallingConv::Rust),
    );
    let fid = mb.declare_function(
        "count_twice",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(fid);
        let [entry, plain, stop, extra, last] = std::array::from_fn(|_| b.create_block());
        let owner = b.param(0);
        if owner_is_noalias {
            b.add_value_flags(owner, ValueFlags::NO_ALIAS);
        }
        b.switch_to_block(entry);
        let null = b.const_zero(TypeId::PTR);
        let closure = b.load(owner, TypeId::PTR, 8);
        let count = b.load(closure, TypeId::I64, 8);
        let c8 = b.const_int(TypeId::I64, 8);
        let held_at = b.ptr_offset(owner, c8);
        let held = b.load(held_at, TypeId::PTR, 8);
        let empty = b.icmp(ICmpPred::Eq, held, null);
        b.branch(empty, plain, stop);

        b.switch_to_block(stop);
        b.ret(&[count]);

        b.switch_to_block(plain);
        let c16 = b.const_int(TypeId::I64, 16);
        let depth_at = b.ptr_offset(owner, c16);
        b.store(depth_at, count, 8);
        let tested = if repeat_test {
            b.load(held_at, TypeId::PTR, 8)
        } else {
            closure
        };
        let still_empty = b.icmp(ICmpPred::Eq, tested, null);
        b.branch(still_empty, last, extra);

        b.switch_to_block(extra);
        b.call(opaque, &[tested], TypeId::VOID, None, None);
        b.jump(last);

        b.switch_to_block(last);
        let again = b.load(closure, TypeId::I64, 8);
        let sum = b.add(count, again);
        b.ret(&[sum]);
        b.finish();
    }
    (mb.finish(), fid)
}

#[test]
fn a_load_behind_a_dead_call_is_forwarded() {
    let (mut module, fid) = reads_count_again(true, true);
    run(&mut module, RefoldGvnPass);
    assert_eq!(count(&module, fid, Opcode::Call), 0);
    assert_eq!(count(&module, fid, Opcode::Load), 3);
}

#[test]
fn a_load_behind_a_live_call_stays() {
    let (mut module, fid) = reads_count_again(true, false);
    run(&mut module, RefoldGvnPass);
    assert_eq!(count(&module, fid, Opcode::Call), 1);
    assert_eq!(count(&module, fid, Opcode::Load), 4);
}

#[test]
fn a_store_that_may_alias_the_count_keeps_the_second_load() {
    let (mut module, fid) = reads_count_again(false, true);
    run(&mut module, RefoldGvnPass);
    assert_eq!(count(&module, fid, Opcode::Load), 4);
}

/// Loads through a loaded pointer on both sides of the lifetime marker of a slot, whose address
/// goes to memory first when `escapes` is set.
fn loads_around_marker(escapes: bool) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target());
    let fid = mb.declare_function(
        "around_marker",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(fid);
        let bb = b.create_block();
        let slot: SlotId = b.create_slot(8, 8);
        b.switch_to_block(bb);
        let address = b.addr_of_slot(slot);
        let one = b.const_int(TypeId::I64, 1);
        b.lifetime_start(slot);
        b.store(address, one, 8);
        if escapes {
            b.store(b.param(1), address, 8);
        }
        let inner = b.load(b.param(0), TypeId::PTR, 8);
        let first = b.load(inner, TypeId::I64, 8);
        b.lifetime_end(slot);
        b.lifetime_start(slot);
        let second = b.load(inner, TypeId::I64, 8);
        b.lifetime_end(slot);
        let sum = b.add(first, second);
        b.ret(&[sum]);
        b.finish();
    }
    (mb.finish(), fid)
}

#[test]
fn a_marker_of_a_private_slot_keeps_loads_through_loaded_pointers() {
    let (mut module, fid) = loads_around_marker(false);
    run(&mut module, GvnPass);
    assert_eq!(count(&module, fid, Opcode::Load), 2);
}

#[test]
fn a_marker_of_an_escaped_slot_forgets_loads_through_loaded_pointers() {
    let (mut module, fid) = loads_around_marker(true);
    run(&mut module, GvnPass);
    assert_eq!(count(&module, fid, Opcode::Load), 3);
}
