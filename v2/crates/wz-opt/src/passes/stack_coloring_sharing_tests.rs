use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, FuncId, Function, FunctionBuilder, ICmpPred,
    InterpConfig, InterpValue, Interpreter, ModuleBuilder, Opcode, SlotId, TargetSpec, TypeId,
    ValueId,
};

use super::{OptLevel, OptPipelineConfig, StackColoringPass};
use crate::fuzz::diff_check_pass;

fn declare(mb: &mut ModuleBuilder) -> FuncId {
    let params = vec![TypeId::I64, TypeId::PTR];
    mb.declare_function("sharing", params, vec![TypeId::I64], CallingConv::Rust)
}

fn config() -> OptPipelineConfig {
    let mut config = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    config.verify_each = true;
    config
}

fn color(build: impl FnOnce(&mut FunctionBuilder<'_>)) -> Function {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = declare(&mut mb);
    let mut fb = mb.build_function(fid);
    build(&mut fb);
    fb.finish();
    let module = mb.finish();
    let mut colored = None;
    for arg in [0, 1, 7] {
        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(arg), InterpValue::Ptr(wz_ir::Pointer::NULL)],
            config(),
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

/// Stores the addresses of `slots` in memory the function cannot follow, on a path never taken.
fn let_escape(fb: &mut FunctionBuilder<'_>, slots: &[SlotId]) {
    let [escape, next] = std::array::from_fn(|_| fb.create_block());
    let out = fb.param(1);
    let null = fb.const_zero(TypeId::PTR);
    let is_some = fb.icmp(ICmpPred::Ne, out, null);
    fb.branch(is_some, escape, next);
    fb.switch_to_block(escape);
    for &slot in slots {
        let ptr = fb.addr_of_slot(slot);
        fb.store(out, ptr, 8);
    }
    fb.jump(next);
    fb.switch_to_block(next);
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
        let slots = std::array::from_fn::<_, 2, _>(|_| fb.create_slot(32, 8));
        let_escape(fb, &slots);
        fb.branch(cond, left, right);
        for (bb, slot) in [left, right].into_iter().zip(slots) {
            fb.switch_to_block(bb);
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
fn one_slot_holding_thousands_of_addresses_is_quick() {
    let before = std::time::Instant::now();
    let func = color(|fb| {
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let holder = fb.create_slot(8, 8);
        let holder_ptr = fb.addr_of_slot(holder);
        for _ in 0..3_000 {
            let slot = fb.create_slot(8, 8);
            fb.lifetime_start(slot);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, x, 8);
            fb.store(holder_ptr, ptr, 8);
            let held = fb.load(holder_ptr, TypeId::PTR, 8);
            fb.load(held, TypeId::I64, 8);
            fb.lifetime_end(slot);
        }
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 3_001);
    assert!(before.elapsed().as_secs() < 10, "{:?}", before.elapsed());
}

/// Colors two slots with disjoint lifetimes that `observe` reaches, on a path never taken.
fn slots_after(observe: impl Fn(&mut FunctionBuilder<'_>, SlotId), is_scalable: bool) -> usize {
    let func = color(|fb| {
        let [entry, watch, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let slots = std::array::from_fn::<_, 2, _>(|_| match is_scalable {
            true => fb.create_scalable_slot(32, 16),
            false => fb.create_slot(32, 16),
        });
        let far = fb.const_int(TypeId::I64, 1 << 40);
        let is_far = fb.icmp(ICmpPred::Eq, x, far);
        fb.branch(is_far, watch, exit);
        fb.switch_to_block(watch);
        for slot in slots {
            fb.lifetime_start(slot);
            write_and_read(fb, slot, x);
            observe(fb, slot);
            fb.lifetime_end(slot);
        }
        fb.jump(exit);
        fb.switch_to_block(exit);
        fb.ret(&[x]);
    });
    func.slots.len()
}

#[test]
fn slots_whose_address_is_observed_do_not_share() {
    let ignore = |_: &mut FunctionBuilder<'_>, _| {};
    let as_number = |fb: &mut FunctionBuilder<'_>, slot| {
        let ptr = fb.addr_of_slot(slot);
        let bits = fb.cast(Opcode::PtrToInt, ptr, TypeId::I64);
        let out = fb.param(1);
        fb.store(out, bits, 8);
    };
    let compared = |fb: &mut FunctionBuilder<'_>, slot| {
        let (ptr, out) = (fb.addr_of_slot(slot), fb.param(1));
        let is_same = fb.icmp(ICmpPred::Eq, ptr, out);
        fb.store(out, is_same, 1);
    };
    let in_assembly = |fb: &mut FunctionBuilder<'_>, slot| {
        let value = fb.addr_of_slot(slot);
        let data = AsmData {
            template: "nop".to_owned(),
            operands: vec![AsmOperandKind::In { constraint: "r".to_owned(), value }],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        };
        fb.inline_asm(data, TypeId::VOID);
    };
    let as_arguments = |fb: &mut FunctionBuilder<'_>, slot| {
        let ptr = fb.addr_of_slot(slot);
        fb.va_start(ptr);
    };
    assert_eq!(slots_after(ignore, false), 1);
    assert_eq!(slots_after(as_number, false), 2);
    assert_eq!(slots_after(compared, false), 2);
    assert_eq!(slots_after(in_assembly, false), 2);
    assert_eq!(slots_after(as_arguments, false), 2);
    assert_eq!(slots_after(ignore, true), 2);
}

#[test]
fn sharers_drop_their_markers() {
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
    assert_eq!(count(&func, Opcode::LifetimeStart), 0);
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
        let_escape(fb, &[first, second]);
        let entry = fb.current_block();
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
fn escaping_slot_used_where_a_start_is_missing_keeps_its_own_space() {
    let func = color(|fb| {
        let [entry, start, join] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let slots = std::array::from_fn::<_, 2, _>(|_| fb.create_slot(8, 8));
        let_escape(fb, &slots);
        fb.lifetime_start(slots[0]);
        write_and_read(fb, slots[0], x);
        fb.lifetime_end(slots[0]);
        let cond = is_zero(fb, x);
        fb.branch(cond, start, join);
        fb.switch_to_block(start);
        fb.lifetime_start(slots[1]);
        fb.jump(join);
        fb.switch_to_block(join);
        let ptr = fb.addr_of_slot(slots[1]);
        fb.store(ptr, x, 8);
        fb.ret(&[x]);
    });
    assert_eq!(func.slots.len(), 2);
}

#[test]
fn slot_refilled_in_parts_is_free_until_its_start_in_the_next_round() {
    let func = color(|fb| {
        let [entry, head, body, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let three = fb.const_int(TypeId::I64, 3);
        let eight = fb.const_int(TypeId::I64, 8);
        let slots = std::array::from_fn::<_, 2, _>(|_| fb.create_slot(16, 8));
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, i, three);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        for slot in slots {
            fb.lifetime_start(slot);
            let ptr = fb.addr_of_slot(slot);
            let tail = fb.ptr_offset(ptr, eight);
            fb.store(ptr, x, 8);
            fb.store(tail, i, 8);
            fb.load(ptr, TypeId::I64, 8);
            fb.load(tail, TypeId::I64, 8);
        }
        let next = fb.add(i, one);
        fb.add_phi_incoming(phi, body, next);
        fb.jump(head);
        fb.switch_to_block(exit);
        fb.ret(&[i]);
    });
    assert_eq!(func.slots.len(), 1);
}

struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % bound
    }
}

/// Random blocks that start, fill, read and end random slots. Reads outside a lifetime or of
/// unwritten bytes trap before coloring too and prove nothing.
fn random_function(fb: &mut FunctionBuilder<'_>, random: &mut Random) {
    const BLOCKS: usize = 7;
    let entry = fb.create_block();
    let blocks: Vec<_> = (0..BLOCKS).map(|_| fb.create_block()).collect();
    let exit = fb.create_block();
    fb.switch_to_block(entry);
    let [zero, one, fuel, prime] =
        [0, 1, 24, 31].map(|value| fb.const_int(TypeId::I64, value));
    let input = fb.param(0);
    let sum = fb.create_slot(8, 8);
    let left = fb.create_slot(8, 8);
    let slots: Vec<_> = (0..5).map(|n| fb.create_slot([8, 8, 16][n % 3], 8)).collect();
    let is_marked: Vec<_> = slots.iter().map(|_| random.below(3) > 0).collect();
    let escaping: Vec<_> = slots
        .iter()
        .zip(&is_marked)
        .filter(|&(_, marked)| *marked && random.below(2) == 0)
        .map(|(&slot, _)| slot)
        .collect();
    let ptrs: Vec<_> = slots.iter().map(|&slot| fb.addr_of_slot(slot)).collect();
    let (sum_ptr, left_ptr) = (fb.addr_of_slot(sum), fb.addr_of_slot(left));
    fb.store(sum_ptr, input, 8);
    fb.store(left_ptr, fuel, 8);
    let_escape(fb, &escaping);
    fb.jump(blocks[0]);
    for &block in &blocks {
        fb.switch_to_block(block);
        for _ in 0..random.below(6) {
            let n = random.below(slots.len());
            match random.below(5) {
                0 if is_marked[n] => {
                    fb.lifetime_end(slots[n]);
                }
                0..=2 => {
                    if is_marked[n] && random.below(3) > 0 {
                        fb.lifetime_start(slots[n]);
                    }
                    let seen = fb.load(sum_ptr, TypeId::I64, 8);
                    fb.store(ptrs[n], seen, 8);
                }
                _ => {
                    let seen = fb.load(ptrs[n], TypeId::I64, 8);
                    let old = fb.load(sum_ptr, TypeId::I64, 8);
                    let scaled = fb.mul(old, prime);
                    let new = fb.add(scaled, seen);
                    fb.store(sum_ptr, new, 8);
                }
            }
        }
        let steps = fb.load(left_ptr, TypeId::I64, 8);
        let steps = fb.sub(steps, one);
        fb.store(left_ptr, steps, 8);
        let is_out = fb.icmp(ICmpPred::Eq, steps, zero);
        let choose = fb.create_block();
        fb.branch(is_out, exit, choose);
        fb.switch_to_block(choose);
        let mask = fb.const_int(TypeId::I64, 1 << random.below(4));
        let mixed = fb.load(sum_ptr, TypeId::I64, 8);
        let bit = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, mixed, mask);
        let is_unset = is_zero(fb, bit);
        fb.branch(is_unset, blocks[random.below(BLOCKS)], blocks[random.below(BLOCKS)]);
    }
    fb.switch_to_block(exit);
    let result = fb.load(sum_ptr, TypeId::I64, 8);
    fb.ret(&[result]);
}

#[test]
fn random_lifetimes_keep_their_results() {
    let (mut shared, mut proven) = (0, 0);
    for seed in 1..4_000u64 {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = declare(&mut mb);
        let mut fb = mb.build_function(fid);
        random_function(&mut fb, &mut random);
        fb.finish();
        let module = mb.finish();
        let args = [InterpValue::i64(seed as i64), InterpValue::Ptr(wz_ir::Pointer::NULL)];
        if Interpreter::new(&module, InterpConfig::default()).run(fid, &args).is_err() {
            continue;
        }
        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &args,
            config(),
            InterpConfig::default(),
        )
        .unwrap_or_else(|error| panic!("seed {seed}: {error:?}"));
        proven += 1;
        shared += usize::from(after.defined_func(fid).unwrap().slots.len() < 7);
    }
    assert!(proven > 100 && shared > 50, "{proven} functions ran and {shared} shared");
}
