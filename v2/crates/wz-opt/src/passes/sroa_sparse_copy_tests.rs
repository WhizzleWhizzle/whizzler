//! Copies between slots whose lifetime ends, whose address is compared, or whose address also
//! flows through a `Select`, a `Phi` or a pointer `Bitcast`.

use wz_ir::{
    CallingConv, DataId, DataSection, FunctionBuilder, ICmpPred, InterpConfig, InterpStatus,
    InterpValue, Interpreter, ModuleBuilder, Opcode, TypeId, ValueId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

use crate::passes::SroaMem2RegPass;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

/// Runs SROA over a function that is called with 41 and may keep an address in `kept`.
///
/// Some copies are only forwarded in functions that contain a call.
fn returns_41_after_sroa(build: impl Fn(&mut FunctionBuilder<'_>, DataId)) {
    for has_call in [false, true] {
        check(&build, has_call);
    }
}

fn check(build: &impl Fn(&mut FunctionBuilder<'_>, DataId), has_call: bool) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let kept = mb.add_data("kept", 8, DataSection::Data, vec![0; 8]);
    let word = || vec![TypeId::I64];
    let nothing = mb.declare_function("nothing", vec![], vec![], CallingConv::Rust);
    let mut b = mb.build_function(nothing);
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.ret(&[]);
    b.finish();
    let fid = mb.declare_function("run", word(), word(), CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let entry = b.create_block();
    b.switch_to_block(entry);
    if has_call {
        b.call(nothing, &[], TypeId::VOID, None, None);
    }
    build(&mut b, kept);
    b.finish();
    let before = mb.finish();
    let mut after = before.clone();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(config);
    pipe.add_function_pass(SroaMem2RegPass);
    pipe.run_module(&mut after, None).unwrap();
    for module in [&before, &after] {
        verify_module(module).unwrap();
        let run = Interpreter::new(module, InterpConfig::default())
            .run(fid, &[InterpValue::i64(41)])
            .unwrap();
        assert_eq!(run.status, InterpStatus::Returned(vec![InterpValue::i64(41)]));
    }
}

/// Stores `value` in all four words of a 32-byte slot.
fn fill(b: &mut FunctionBuilder<'_>, address: ValueId, value: ValueId) {
    for offset in [0, 8, 16, 24] {
        let offset = b.const_int(TypeId::I64, offset);
        let word = b.ptr_offset(address, offset);
        b.store(word, value, 8);
    }
}

fn continue_in_new_block(b: &mut FunctionBuilder<'_>) {
    let next = b.create_block();
    b.jump(next);
    b.switch_to_block(next);
}

#[test]
fn keeps_loads_off_a_source_whose_lifetime_ended() {
    returns_41_after_sroa(|b, kept| {
        let (from, to) = (b.create_slot(8, 8), b.create_slot(16, 8));
        b.lifetime_start(from);
        let source = b.addr_of_slot(from);
        let copy = b.addr_of_slot(to);
        b.store(source, b.param(0), 8);
        let place = b.addr_of_data(kept);
        b.store(place, source, 8);
        let len = b.const_int(TypeId::I64, 8);
        b.memcpy(copy, source, len, 8, false);
        b.lifetime_end(from);
        let result = b.load(copy, TypeId::I64, 8);
        b.ret(&[result]);
    });
}

#[test]
fn slots_with_compared_addresses_keep_their_own_space() {
    returns_41_after_sroa(|b, kept| {
        let (from, to) = (b.create_slot(8, 8), b.create_slot(8, 8));
        let source = b.addr_of_slot(from);
        let copy = b.addr_of_slot(to);
        b.store(source, b.param(0), 8);
        let is_same = b.icmp(ICmpPred::Eq, source, copy);
        let len = b.const_int(TypeId::I64, 8);
        b.memcpy(copy, source, len, 8, false);
        let place = b.addr_of_data(kept);
        b.store(place, copy, 8);
        let zero = b.const_int(TypeId::I64, 0);
        let result = b.select(is_same, zero, b.param(0));
        b.ret(&[result]);
    });
}

const DERIVATIONS: [Opcode; 3] = [Opcode::Select, Opcode::Phi, Opcode::Bitcast];

/// Returns `address` again, through `op`. The other choice is never taken.
fn derive(b: &mut FunctionBuilder<'_>, op: Opcode, address: ValueId) -> ValueId {
    if op == Opcode::Bitcast {
        return b.cast(op, address, TypeId::PTR);
    }
    let unused = b.create_slot(16, 8);
    let other = b.addr_of_slot(unused);
    let expected = b.const_int(TypeId::I64, 41);
    let taken = b.icmp(ICmpPred::Eq, b.param(0), expected);
    if op == Opcode::Select {
        return b.select(taken, address, other);
    }
    let start = b.current_block();
    let (side, join) = (b.create_block(), b.create_block());
    b.branch(taken, join, side);
    b.switch_to_block(side);
    b.jump(join);
    b.switch_to_block(join);
    b.phi(TypeId::PTR, &[(start, address), (side, other)]).1
}

#[test]
fn keeps_loads_off_a_derived_source_whose_lifetime_ended() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, _| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(16, 8));
            b.lifetime_start(from);
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            b.store(source, b.param(0), 8);
            let derived = derive(b, op, source);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, derived, len, 8, false);
            b.lifetime_end(from);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn keeps_loads_off_a_derived_source_that_was_overwritten() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, _| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(16, 8));
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            b.store(source, b.param(0), 8);
            let derived = derive(b, op, source);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, derived, len, 8, false);
            let zero = b.const_int(TypeId::I64, 0);
            b.store(source, zero, 8);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn keeps_loads_off_a_source_overwritten_through_a_derived_pointer() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, _| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(16, 8));
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            b.store(source, b.param(0), 8);
            let derived = derive(b, op, source);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, source, len, 8, false);
            let zero = b.const_int(TypeId::I64, 0);
            b.store(derived, zero, 8);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn a_copy_overwritten_through_a_derived_pointer_is_read_again() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, _| {
            let (from, to) = (b.create_slot(16, 8), b.create_slot(16, 8));
            let copy = b.addr_of_slot(to);
            let source = b.addr_of_slot(from);
            let zero = b.const_int(TypeId::I64, 0);
            b.store(source, zero, 8);
            let derived = derive(b, op, copy);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, source, len, 8, false);
            b.store(derived, b.param(0), 8);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn a_stored_value_replaced_through_a_derived_pointer_is_not_copied() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, kept| {
            let from = b.create_slot(16, 8);
            let source = b.addr_of_slot(from);
            let place = b.addr_of_data(kept);
            let derived = derive(b, op, source);
            let zero = b.const_int(TypeId::I64, 0);
            b.store(source, zero, 8);
            b.store(derived, b.param(0), 8);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(place, source, len, 8, false);
            let result = b.load(place, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn copy_chains_see_writes_through_a_derived_pointer() {
    for op in DERIVATIONS {
        for (overwrites_source, crosses_block) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            returns_41_after_sroa(|b, kept| {
                let [from, through, to] = std::array::from_fn(|_| b.create_slot(32, 8));
                let source = b.addr_of_slot(from);
                let staging = b.addr_of_slot(through);
                let copy = b.addr_of_slot(to);
                let zero = b.const_int(TypeId::I64, 0);
                let (first, second) =
                    if overwrites_source { (b.param(0), zero) } else { (zero, b.param(0)) };
                fill(b, source, first);
                let derived = derive(b, op, if overwrites_source { source } else { staging });
                let len = b.const_int(TypeId::I64, 32);
                b.memcpy(staging, source, len, 8, false);
                b.store(derived, second, 8);
                if crosses_block {
                    continue_in_new_block(b);
                }
                b.memcpy(copy, staging, len, 8, false);
                let place = b.addr_of_data(kept);
                b.store(place, copy, 8);
                let result = b.load(copy, TypeId::I64, 8);
                b.ret(&[result]);
            });
        }
    }
}

#[test]
fn slots_with_compared_derived_addresses_keep_their_own_space() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, kept| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(8, 8));
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            let derived = derive(b, op, source);
            let is_same = b.icmp(ICmpPred::Eq, derived, copy);
            b.store(source, b.param(0), 8);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, source, len, 8, false);
            let place = b.addr_of_data(kept);
            b.store(place, copy, 8);
            let zero = b.const_int(TypeId::I64, 0);
            let result = b.select(is_same, zero, b.param(0));
            b.ret(&[result]);
        });
    }
}

#[test]
fn copy_chains_over_blocks_stay_off_a_source_whose_lifetime_ended() {
    for op in [None, Some(Opcode::Select), Some(Opcode::Phi), Some(Opcode::Bitcast)] {
        returns_41_after_sroa(|b, kept| {
            let [from, through, to] = std::array::from_fn(|_| b.create_slot(32, 8));
            b.lifetime_start(from);
            let source = b.addr_of_slot(from);
            let staging = b.addr_of_slot(through);
            let copy = b.addr_of_slot(to);
            fill(b, source, b.param(0));
            let address = if let Some(op) = op {
                derive(b, op, source)
            } else {
                let place = b.addr_of_data(kept);
                b.store(place, source, 8);
                source
            };
            let len = b.const_int(TypeId::I64, 32);
            b.memcpy(staging, address, len, 8, false);
            b.lifetime_end(from);
            continue_in_new_block(b);
            b.memcpy(copy, staging, len, 8, false);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}

#[test]
fn copy_chains_over_blocks_see_an_overwritten_derived_source() {
    for op in DERIVATIONS {
        returns_41_after_sroa(|b, _| {
            let [from, through, to] = std::array::from_fn(|_| b.create_slot(32, 8));
            let source = b.addr_of_slot(from);
            let staging = b.addr_of_slot(through);
            let copy = b.addr_of_slot(to);
            fill(b, source, b.param(0));
            let derived = derive(b, op, source);
            let len = b.const_int(TypeId::I64, 32);
            b.memcpy(staging, derived, len, 8, false);
            let zero = b.const_int(TypeId::I64, 0);
            b.store(source, zero, 8);
            continue_in_new_block(b);
            b.memcpy(copy, staging, len, 8, false);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }
}
