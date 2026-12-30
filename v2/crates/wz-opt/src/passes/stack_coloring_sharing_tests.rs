use wz_ir::{
    CallingConv, Function, FunctionBuilder, ICmpPred, InterpConfig, InterpValue, ModuleBuilder,
    Opcode, SlotId, TargetSpec, TypeId, ValueId,
};

use super::{OptLevel, OptPipelineConfig, StackColoringPass};
use crate::fuzz::diff_check_pass;

fn color(build: impl FnOnce(&mut FunctionBuilder<'_>)) -> Function {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "sharing",
        vec![TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    build(&mut fb);
    fb.finish();
    let module = mb.finish();
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    cfg.verify_each = true;
    let mut colored = None;
    for arg in [0, 1, 7] {
        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(arg), InterpValue::Ptr(wz_ir::Pointer::NULL)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("coloring keeps the result");
        colored = after.defined_func(fid).cloned();
    }
    colored.unwrap()
}

fn is_zero(fb: &mut FunctionBuilder<'_>, value: ValueId) -> ValueId {
    let zero = fb.const_int(TypeId::I64, 0);
    fb.icmp(ICmpPred::Eq, value, zero)
}

fn write_and_read(fb: &mut FunctionBuilder<'_>, slot: SlotId, value: ValueId) -> ValueId {
    let ptr = fb.addr_of_slot(slot);
    fb.store(ptr, value, 8);
    fb.load(ptr, TypeId::I64, 8)
}

fn count(func: &Function, op: Opcode) -> usize {
    (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(wz_ir::BlockId::from_usize(bb)))
        .filter(|iid| func.insts[iid.index()].op == op)
        .count()
}

#[test]
fn slots_left_open_on_different_edges_into_one_block_share() {
    let func = color(|fb| {
        let [entry, left, right, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let cond = is_zero(fb, x);
        fb.branch(cond, left, right);
        for bb in [left, right] {
            fb.switch_to_block(bb);
            let slot = fb.create_slot(32, 8);
            fb.lifetime_start(slot);
            write_and_read(fb, slot, x);
            fb.jump(exit);
        }
        fb.switch_to_block(exit);
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 1);
}

#[test]
fn slot_left_open_across_the_start_of_another_does_not_share() {
    let func = color(|fb| {
        let [entry, open, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let first = fb.create_slot(8, 8);
        let second = fb.create_slot(8, 8);
        let first_ptr = fb.addr_of_slot(first);
        fb.lifetime_start(first);
        fb.store(first_ptr, x, 8);
        let cond = is_zero(fb, x);
        fb.branch(cond, open, exit);
        fb.switch_to_block(open);
        fb.lifetime_start(second);
        let one = fb.const_int(TypeId::I64, 1);
        write_and_read(fb, second, one);
        fb.lifetime_end(second);
        fb.jump(exit);
        fb.switch_to_block(exit);
        let kept = fb.load(first_ptr, TypeId::I64, 8);
        fb.ret(&[kept]);
    });
    assert_eq!(func.slots.len(), 2);
}

#[test]
fn end_reached_with_only_one_sharer_live_does_not_end_the_other() {
    let func = color(|fb| {
        let [entry, left, right, join] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let a = fb.create_slot(8, 8);
        let b = fb.create_slot(8, 8);
        let b_ptr = fb.addr_of_slot(b);
        let cond = is_zero(fb, x);
        fb.branch(cond, left, right);
        fb.switch_to_block(left);
        fb.lifetime_start(a);
        write_and_read(fb, a, x);
        fb.jump(join);
        fb.switch_to_block(right);
        fb.lifetime_start(b);
        fb.store(b_ptr, x, 8);
        let early = fb.load(b_ptr, TypeId::I64, 8);
        fb.jump(join);
        fb.switch_to_block(join);
        let (_, seen) = fb.phi(TypeId::I64, &[(left, x), (right, early)]);
        fb.lifetime_end(a);
        fb.ret(&[seen]);
    });
    assert_eq!(func.slots.len(), 1);
    assert_eq!(count(&func, Opcode::LifetimeEnd), 0);
}

#[test]
fn slots_open_across_a_back_edge_keep_their_own_space() {
    let func = color(|fb| {
        let [entry, head, body, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let three = fb.const_int(TypeId::I64, 3);
        let first = fb.create_slot(8, 8);
        let second = fb.create_slot(8, 8);
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, i, three);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        fb.lifetime_start(second);
        write_and_read(fb, second, x);
        fb.lifetime_end(second);
        fb.lifetime_start(first);
        write_and_read(fb, first, x);
        let next = fb.add(i, one);
        fb.add_phi_incoming(phi, body, next);
        fb.jump(head);
        fb.switch_to_block(exit);
        fb.ret(&[i]);
    });
    assert_eq!(func.slots.len(), 2);
}

#[test]
fn address_stored_in_other_memory_does_not_stop_sharing() {
    let func = color(|fb| {
        let [entry, escape, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let out = fb.param(1);
        let null = fb.const_zero(TypeId::PTR);
        let some = fb.icmp(ICmpPred::Ne, out, null);
        fb.branch(some, escape, exit);
        fb.switch_to_block(escape);
        for _ in 0..2 {
            let slot = fb.create_slot(24, 8);
            fb.lifetime_start(slot);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, x, 8);
            fb.store(out, ptr, 8);
            fb.lifetime_end(slot);
        }
        fb.jump(exit);
        fb.switch_to_block(exit);
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 1);
}

#[test]
fn address_of_an_unmarked_slot_stored_in_other_memory_stops_sharing() {
    let func = color(|fb| {
        let [entry, escape, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let out = fb.param(1);
        let null = fb.const_zero(TypeId::PTR);
        let some = fb.icmp(ICmpPred::Ne, out, null);
        fb.branch(some, escape, exit);
        fb.switch_to_block(escape);
        for _ in 0..2 {
            let slot = fb.create_slot(24, 8);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, x, 8);
            fb.store(out, ptr, 8);
        }
        fb.jump(exit);
        fb.switch_to_block(exit);
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 2);
}

#[test]
fn unmarked_slot_shares_with_a_marked_one_and_drops_the_markers() {
    let func = color(|fb| {
        let [entry, marked, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let plain = fb.create_slot(40, 8);
        let bounded = fb.create_slot(40, 8);
        let plain_ptr = fb.addr_of_slot(plain);
        fb.store(plain_ptr, x, 8);
        let cond = is_zero(fb, x);
        fb.branch(cond, marked, exit);
        fb.switch_to_block(marked);
        let first = fb.load(plain_ptr, TypeId::I64, 8);
        fb.lifetime_start(bounded);
        write_and_read(fb, bounded, first);
        fb.lifetime_end(bounded);
        fb.jump(exit);
        fb.switch_to_block(exit);
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 1);
    assert_eq!(count(&func, Opcode::LifetimeStart), 0);
    assert_eq!(count(&func, Opcode::LifetimeEnd), 0);
}
