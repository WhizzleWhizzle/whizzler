use super::*;
use crate::analysis::LoopForest;
use crate::fuzz::diff_check_module;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

const I: TypeId = TypeId::I64;

#[test]
fn byte_lookup_preserves_aliases_tails_and_final_index() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (alias_lut, volatile, nonzero) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("translate", vec![I], vec![I], CallingConv::C);
        let mut b = m.build_function(id);
        let [pre, h, body, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let n = b.param(0);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let two = b.const_int(I, 2);
        let size = b.const_int(I, 256);
        let a = b.const_int(TypeId::I8, 1);
        let c = b.const_int(TypeId::I8, 2);
        let src_slot = b.create_slot(256, 1);
        let lut_slot = b.create_slot(256, 1);
        let src = b.addr_of_slot(src_slot);
        let lut = b.addr_of_slot(lut_slot);
        b.memset(src, a, size, 1, false);
        b.memset(lut, a, size, 1, false);
        b.store(src, c, 1);
        let second = b.ptr_offset(lut, two);
        b.store(second, c, 1);
        // Lane zero writes 2 into the next source byte or the next lookup entry.
        let dst = b.ptr_offset(if alias_lut { lut } else { src }, one);
        b.jump(h);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, if nonzero { one } else { zero })]);
        let more = b.icmp(ICmpPred::Ult, i, n);
        b.branch(more, body, out);
        b.switch_to_block(body);
        let next = b.binop(Opcode::Add, InstFlags::NUW, i, one);
        let p = b.ptr_offset(src, i);
        let q = b.ptr_offset(dst, i);
        let flags = if volatile { InstFlags::VOLATILE } else { InstFlags::NONE };
        let ch = b.load_with_flags(p, TypeId::I8, 1, flags);
        let index = b.cast(Opcode::ZExt, ch, I);
        let entry = b.ptr_offset(lut, index);
        let value = b.load(entry, TypeId::I8, 1);
        b.store(q, value, 1);
        b.add_phi_incoming(phi, body, next);
        b.jump(h);
        b.switch_to_block(out);
        let mut hash = i;
        let factor = b.const_int(I, 131);
        for k in 0..9 {
            let offset = b.const_int(I, k * 8);
            let ptr = b.ptr_offset(dst, offset);
            let word = b.load(ptr, I, 1);
            let prev = b.mul(hash, factor);
            hash = b.add(prev, word);
        }
        b.ret(&[hash]);
        b.finish();
        let before = m.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &graph);
        let loops = LoopForest::compute(f, &graph, &dom);
        assert_eq!(
            counter_loop(f, &graph, &dom, &loops.loops[0]).is_some(),
            !volatile && !nonzero
        );
        f.recompute_cfg();
        verify_module(&after).unwrap();
        for n in (0..=9).chain([12, 16, 63, 64, 65]) {
            diff_check_module(
                &before,
                &after,
                id,
                &[InterpValue::i64(n)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn forward_only_a_single_plain_store_in_nonempty_loops() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (len, volatile, extra, earlier) in [
        (9, false, false, false),
        (9, false, false, true),
        (8, false, false, true),
        (1, false, false, false),
        (9, true, false, false),
        (9, false, true, false),
    ] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("rolling", vec![I], vec![I], CallingConv::C);
        let mut b = m.build_function(id);
        let [pre, h, body, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let start = b.param(0);
        let slot = b.create_slot(72, 8);
        let base = b.addr_of_slot(slot);
        b.store(base, start, 8);
        if len == 8 {
            let aux = b.create_slot(8, 8);
            let a = b.addr_of_slot(aux);
            b.store(a, start, 8);
        }
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let end = b.const_int(I, len);
        b.jump(h);
        b.switch_to_block(h);
        let (counter, i) = b.phi(I, &[(pre, one)]);
        let (last, acc) = b.phi(I, &[(pre, start)]);
        let more = b.icmp(ICmpPred::Slt, i, end);
        b.branch(more, body, out);
        b.switch_to_block(body);
        let j = b.sub(i, one);
        let offset = b.binop(Opcode::Shl, InstFlags::NONE, j, shift);
        let src = b.ptr_offset(base, offset);
        if earlier {
            b.load(base, I, 8);
        }
        let prior = b.load_with_flags(
            src,
            I,
            8,
            if volatile {
                InstFlags::VOLATILE
            } else {
                InstFlags::NONE
            },
        );
        let new = b.add(prior, i);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, i, shift);
        let dst = b.ptr_offset(base, bytes);
        b.store(dst, new, 8);
        if extra {
            b.store(dst, one, 8);
        }
        let next = b.add(i, one);
        b.add_phi_incoming(counter, body, next);
        b.add_phi_incoming(last, body, new);
        b.jump(h);
        b.switch_to_block(out);
        b.ret(&[acc]);
        b.finish();
        let before = m.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(f);
        let loops = LoopForest::compute(f, &graph, &DomTree::compute(f, &graph));
        assert_eq!(
            forward_store::run(f, &graph, &loops.loops[0]).is_some(),
            len > 1 && !volatile && !extra && len != 8
        );
        verify_module(&after).unwrap();
        for value in [0, -1, 42, i64::MIN, i64::MAX] {
            diff_check_module(
                &before,
                &after,
                id,
                &[InterpValue::i64(value)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn extremum_keeps_first_ties_and_the_original_failure_index() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (minimum, side_effect, accept_ties, aux) in [
        (true, false, false, false),
        (true, false, false, true),
        (false, false, false, false),
        (true, true, false, false),
        (false, false, true, false),
    ] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("best", vec![I, I], vec![I], CallingConv::C);
        let mut b = m.build_function(id);
        let [pre, h, guard, body, update, back, out, fail] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let len = b.param(0);
        let bias = b.param(1);
        let slot = b.create_slot(8, 8);
        let ptr = b.addr_of_slot(slot);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let mask = b.const_int(I, 15);
        let end = b.const_int(I, 103);
        let floor = b.const_int(I, 7);
        if aux {
            b.store(ptr, one, 8);
        }
        let init = if minimum { end } else { zero };
        b.jump(h);
        b.switch_to_block(h);
        let (iv, i) = b.phi(I, &[(pre, zero)]);
        let (arg, result) = b.phi(I, &[(pre, end)]);
        let (val, old) = b.phi(I, &[(pre, init)]);
        let more = b.icmp(ICmpPred::Slt, i, end);
        b.branch(more, guard, out);
        b.switch_to_block(guard);
        let next = b.add(i, one);
        let safe = b.icmp(ICmpPred::Ult, i, len);
        b.branch(safe, body, fail);
        b.switch_to_block(body);
        if aux {
            b.load(ptr, I, 8);
        }
        let x = b.add(i, bias);
        let v = b.binop(Opcode::And, InstFlags::NONE, x, mask);
        if side_effect {
            b.store(ptr, v, 8);
        }
        let ok = b.icmp(
            if minimum {
                ICmpPred::Sgt
            } else {
                ICmpPred::Slt
            },
            v,
            floor,
        );
        b.branch(ok, update, back);
        b.switch_to_block(update);
        let better = b.icmp(
            if minimum {
                ICmpPred::Slt
            } else if accept_ties {
                ICmpPred::Sge
            } else {
                ICmpPred::Sgt
            },
            v,
            old,
        );
        let take_i = b.select(better, i, result);
        let take_v = b.select(better, v, old);
        b.jump(back);
        b.switch_to_block(back);
        let (_, index) = b.phi(I, &[(body, result), (update, take_i)]);
        let (_, best) = b.phi(I, &[(body, old), (update, take_v)]);
        b.add_phi_incoming(iv, back, next);
        b.add_phi_incoming(val, back, best);
        b.add_phi_incoming(arg, back, index);
        b.jump(h);
        b.switch_to_block(out);
        let sum = b.add(i, result);
        let total = b.add(sum, old);
        b.ret(&[total]);
        b.switch_to_block(fail);
        let failure = b.sub(zero, i);
        b.ret(&[failure]);
        b.finish();
        let before = m.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(f);
        let loops = LoopForest::compute(f, &graph, &DomTree::compute(f, &graph));
        assert_eq!(
            bounded_extremum::shorten(f, &graph, &loops.loops[0]).is_some(),
            !side_effect && !accept_ties && !aux
        );
        verify_module(&after).unwrap();
        for n in [-1, 0, 1, 8, 9, 23, 102, 103, 104] {
            for shift in [0, 6, 8, 13] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(n), InterpValue::i64(shift)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
