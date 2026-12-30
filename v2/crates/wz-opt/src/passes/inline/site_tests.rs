use wz_ir::{
    BlockId, CallTarget, FuncId, FunctionBuilder, ICmpPred, InstFlags, Linkage, Module,
    ModuleBuilder, Opcode, TypeId, ValueId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::passes::InlinePass;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

const GLUE: &str = "drop_in_place_of_a_shared_list";

fn inline(m: &mut Module) {
    verify_module(m).unwrap();
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.run_module(m, None).unwrap();
    verify_module(m).unwrap();
}

fn calls(m: &Module, caller: FuncId, callee: FuncId) -> usize {
    let func = m.defined_func(caller).unwrap();
    (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)))
        .filter(|iid| {
            let inst = func.insts[iid.index()];
            matches!(inst.op, Opcode::Call | Opcode::TailCall)
                && func.aux_calls[inst.aux as usize].target == CallTarget::Direct(callee)
        })
        .count()
}

fn builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

fn mix(b: &mut FunctionBuilder<'_>, mut x: ValueId, steps: u128) -> ValueId {
    for step in 0..steps {
        let by = b.const_int(TypeId::I64, step * 2 + 3);
        x = b.binop([Opcode::Mul, Opcode::Xor][step as usize % 2], InstFlags::NONE, x, by);
    }
    x
}

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    Local,
    Shared,
    Escaping,
}

/// `caller` fills a slot, does `slot`-dependent work and drops it with glue of about `steps`
/// instructions, which calls `release` on every path unless `has_free_path`.
fn dropping(slot: Slot, steps: u128, has_free_path: bool, is_cold: bool) -> (Module, FuncId, FuncId) {
    let mut mb = builder();
    let ptr = || vec![TypeId::PTR];
    let release = mb.declare_function("release", ptr(), vec![], CallingConv::Rust);
    {
        let mut b = mb.build_function(release);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let one = b.const_int(TypeId::I64, 1);
        b.store(b.param(0), one, 8);
        b.ret(&[]);
        b.finish();
    }
    let glue = mb.declare_function(GLUE, ptr(), vec![], CallingConv::Rust);
    {
        let mut b = mb.build_function(glue);
        let [entry, slow, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let count = b.load(b.param(0), TypeId::I64, 8);
        let is_empty = b.icmp(ICmpPred::Eq, count, zero);
        if has_free_path {
            b.branch(is_empty, done, slow);
        } else {
            b.jump(slow);
        }
        b.switch_to_block(slow);
        let mixed = mix(&mut b, count, steps);
        b.store(b.param(0), mixed, 8);
        b.call(release, &[b.param(0)], TypeId::VOID, None, None);
        b.jump(done);
        b.switch_to_block(done);
        b.ret(&[]);
        b.finish();
    }
    let caller = mb.declare_function("caller", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut b = mb.build_function(caller);
        let [entry, dropping, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let slot_id = b.create_slot(16, 8);
        let local = b.addr_of_slot(slot_id);
        let start = b.load(b.param(0), TypeId::I64, 8);
        b.store(local, start, 8);
        if slot == Slot::Escaping {
            b.store(b.param(0), local, 8);
        }
        let mixed = mix(&mut b, start, 60);
        let zero = b.const_int(TypeId::I64, 0);
        let is_zero = b.icmp(ICmpPred::Eq, b.param(1), zero);
        b.branch(is_zero, done, dropping);
        b.switch_to_block(dropping);
        b.call(glue, &[if slot == Slot::Shared { b.param(0) } else { local }], TypeId::VOID, None, None);
        b.jump(done);
        b.switch_to_block(done);
        b.ret(&[mixed]);
        b.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(release).unwrap().meta.no_inline = true;
    m.defined_func_mut(glue).unwrap().meta.linkage = Linkage::Internal;
    if is_cold {
        m.defined_func_mut(caller).unwrap().blocks[1].cold = true;
    }
    (m, caller, glue)
}

#[test]
fn glue_of_an_unshared_local_slot_is_inlined() {
    let (mut m, caller, glue) = dropping(Slot::Local, 50, true, false);
    inline(&mut m);
    assert_eq!(calls(&m, caller, glue), 0);
}

#[test]
fn glue_of_other_memory_large_glue_and_cold_drops_stay_calls() {
    for (slot, steps, has_free_path, is_cold) in [
        (Slot::Shared, 50, true, false),
        (Slot::Escaping, 50, true, false),
        (Slot::Local, 200, true, false),
        (Slot::Local, 50, false, false),
        (Slot::Local, 50, true, true),
    ] {
        let (mut m, caller, glue) = dropping(slot, steps, has_free_path, is_cold);
        inline(&mut m);
        assert_eq!(calls(&m, caller, glue), 1, "steps {steps}, free path {has_free_path}, cold {is_cold}");
    }
}

/// A recursive function whose loop calls `callee`, a loop of more than 100 instructions with
/// a buffer, once.
/// `extra_callers` more functions call it as well.
fn looping_callee(extra_callers: usize) -> (Module, FuncId, FuncId) {
    let mut mb = builder();
    let sig = || (vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64]);
    let (params, returns) = sig();
    let callee = mb.declare_function("merge_step", params, returns, CallingConv::Rust);
    let counted = |b: &mut FunctionBuilder<'_>, body: &mut dyn FnMut(&mut FunctionBuilder<'_>, ValueId) -> ValueId| {
        let [entry, header, step, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        b.jump(header);
        b.switch_to_block(header);
        let (phi, index) = b.phi(TypeId::I64, &[(entry, zero)]);
        let in_range = b.icmp(ICmpPred::Ult, index, b.param(1));
        b.branch(in_range, step, done);
        b.switch_to_block(step);
        let value = body(b, index);
        b.store(b.param(0), value, 8);
        let one = b.const_int(TypeId::I64, 1);
        let next = b.add(index, one);
        b.add_phi_incoming(phi, step, next);
        b.jump(header);
        b.switch_to_block(done);
        b.ret(&[index]);
    };
    {
        let mut b = mb.build_function(callee);
        counted(&mut b, &mut |b, index| {
            let buffer = b.create_slot(256, 8);
            let buffer = b.addr_of_slot(buffer);
            let at = b.ptr_offset(buffer, index);
            let mixed = mix(b, index, 75);
            b.store(at, mixed, 8);
            b.load(buffer, TypeId::I64, 8)
        });
        b.finish();
    }
    let mut caller = None;
    for index in 0..=extra_callers {
        let (params, returns) = sig();
        let id = mb.declare_function(&format!("sort_{index}"), params, returns, CallingConv::Rust);
        let mut b = mb.build_function(id);
        counted(&mut b, &mut |b, index| {
            let inner = b.call(callee, &[b.param(0), index], TypeId::I64, None, None).unwrap();
            b.call(id, &[b.param(0), inner], TypeId::I64, None, None).unwrap()
        });
        b.finish();
        caller.get_or_insert(id);
    }
    let mut m = mb.finish();
    m.defined_func_mut(callee).unwrap().meta.linkage = Linkage::Internal;
    (m, caller.unwrap(), callee)
}

#[test]
fn a_recursive_loop_absorbs_the_loop_only_it_calls() {
    let (mut m, caller, callee) = looping_callee(0);
    inline(&mut m);
    assert_eq!(calls(&m, caller, callee), 0);
}

#[test]
fn a_loop_several_recursive_functions_call_stays_shared() {
    let (mut m, caller, callee) = looping_callee(3);
    inline(&mut m);
    assert_eq!(calls(&m, caller, callee), 1);
}

/// Twelve long functions, each calling `forward` once, which calls `work` twice and then runs
/// `steps` more instructions.
fn forwarding(steps: u128) -> (Module, FuncId, FuncId) {
    let mut mb = builder();
    let words = |count: usize| vec![TypeId::I64; count];
    let work = mb.declare_function("work", words(8), words(1), CallingConv::Rust);
    {
        let mut b = mb.build_function(work);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let first = b.param(0);
        let mixed = mix(&mut b, first, 100);
        b.ret(&[mixed]);
        b.finish();
    }
    let forward = mb.declare_function("forward", words(8), words(1), CallingConv::Rust);
    {
        let mut b = mb.build_function(forward);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let mut args: Vec<ValueId> = (0..8).map(|index| b.param(index)).collect();
        for _ in 0..2 {
            args[0] = b.call(work, &args, TypeId::I64, None, None).unwrap();
        }
        let out = mix(&mut b, args[0], steps);
        b.ret(&[out]);
        b.finish();
    }
    let mut first = None;
    for index in 0..12 {
        let id = mb.declare_function(&format!("caller_{index}"), words(8), words(1), CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, calling, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let is_zero = b.icmp(ICmpPred::Eq, b.param(1), zero);
        b.branch(is_zero, done, calling);
        b.switch_to_block(calling);
        let args: Vec<ValueId> = (0..8).map(|index| b.param(index)).collect();
        let out = b.call(forward, &args, TypeId::I64, None, None).unwrap();
        let out = mix(&mut b, out, 1_500);
        b.jump(done);
        b.switch_to_block(done);
        let (_, merged) = b.phi(TypeId::I64, &[(entry, zero), (calling, out)]);
        b.ret(&[merged]);
        b.finish();
        first.get_or_insert(id);
    }
    let mut m = mb.finish();
    m.defined_func_mut(work).unwrap().meta.no_inline = true;
    m.defined_func_mut(forward).unwrap().meta.linkage = Linkage::Internal;
    (m, first.unwrap(), forward)
}

#[test]
fn a_body_no_larger_than_its_call_joins_a_long_caller() {
    let (mut m, caller, forward) = forwarding(0);
    inline(&mut m);
    assert_eq!(calls(&m, caller, forward), 0);
}

#[test]
fn a_larger_shared_body_stays_a_call_in_a_long_caller() {
    let (mut m, caller, forward) = forwarding(40);
    inline(&mut m);
    assert_eq!(calls(&m, caller, forward), 1);
}
