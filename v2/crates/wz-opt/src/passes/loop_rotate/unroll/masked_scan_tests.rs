use super::*;
use crate::analysis::LoopForest;
use crate::fuzz::diff_check_module;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum Shape {
    Normal,
    AllSkipped,
    Volatile,
    Effect,
    OptionalLength,
    StepTwo,
}

fn exercise(bound: u128, shape: Shape) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("best_index", vec![I, I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [entry, pre, h, guard, take, skip, back, fail, out, empty] =
        std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let len = b.param(0);
    let cap = b.param(1);
    let mask_slot = b.create_slot(72 * 8, 8);
    let keys_slot = b.create_slot(72 * 8, 8);
    let mask = b.addr_of_slot(mask_slot);
    let keys = b.addr_of_slot(keys_slot);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let none = b.const_int(I, u64::MAX as u128);
    let stride = b.const_int(I, 3);
    let n = b.const_int(I, bound);
    let step = if shape == Shape::StepTwo {
        b.const_int(I, 2)
    } else {
        one
    };
    for j in 0..bound {
        let off = b.const_int(I, 8 * j);
        let mp = b.ptr_offset(mask, off);
        let blocked = shape == Shape::AllSkipped || j % 5 == 0;
        b.store(mp, if blocked { one } else { zero }, 8);
        if !blocked {
            // Ties in different lanes, across groups and in the scalar tail.
            let val = if j == 2 || j == 7 || j == bound - 1 {
                u64::MAX - 1
            } else {
                (j * 13 % 31) as u64
            };
            let key = b.const_int(I, u128::from(val));
            let p = b.ptr_offset(keys, off);
            b.store(p, key, 8);
        }
    }
    let checked = if shape == Shape::OptionalLength {
        cap
    } else {
        len
    };
    let ok = b.icmp(ICmpPred::Ne, checked, zero);
    b.branch(ok, pre, empty);
    b.switch_to_block(empty);
    b.ret(&[none]);
    b.switch_to_block(pre);
    b.jump(h);
    b.switch_to_block(h);
    let (iv, i) = b.phi(I, &[(pre, zero)]);
    let (value, best) = b.phi(I, &[(pre, cap)]);
    let (position, at) = b.phi(I, &[(pre, none)]);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, i, stride);
    let p = b.ptr_offset(mask, off);
    let m = b.load(p, I, 8);
    let active = b.icmp(ICmpPred::Eq, m, zero);
    b.branch(active, guard, skip);
    b.switch_to_block(guard);
    let valid = b.icmp(ICmpPred::Ult, i, len);
    b.branch(valid, take, fail);
    b.switch_to_block(fail);
    b.ret(&[i]);
    b.switch_to_block(take);
    let p = b.ptr_offset(keys, off);
    let flags = if shape == Shape::Volatile {
        InstFlags::VOLATILE
    } else {
        InstFlags::NONE
    };
    let k = b.load_with_flags(p, I, 8, flags);
    if shape == Shape::Effect {
        b.store(p, k, 8);
    }
    let better = b.icmp(ICmpPred::Slt, k, best);
    let pick = b.select(better, k, best);
    let idx = b.select(better, i, at);
    b.jump(back);
    b.switch_to_block(skip);
    b.jump(back);
    b.switch_to_block(back);
    let (_, v) = b.phi(I, &[(skip, best), (take, pick)]);
    let (_, a) = b.phi(I, &[(skip, at), (take, idx)]);
    let next = b.add(i, step);
    b.add_phi_incoming(iv, back, next);
    b.add_phi_incoming(value, back, v);
    b.add_phi_incoming(position, back, a);
    let more = b.icmp(ICmpPred::Slt, next, n);
    b.branch(more, h, out);
    b.switch_to_block(out);
    let factor = b.const_int(I, 127);
    let product = b.mul(v, factor);
    let result = b.add(product, a);
    b.ret(&[result]);
    b.finish();
    let before = mb.finish();
    verify_module(&before).unwrap();
    let mut after = before.clone();
    let f = after.defined_func_mut(fid).unwrap();
    let graph = CfgInfo::compute(f);
    let dom = DomTree::compute(f, &graph);
    let loops = LoopForest::compute(f, &graph, &dom);
    let changed = run(f, &graph, &dom, &loops.loops[0]).is_some();
    assert_eq!(
        changed,
        bound >= 64 && matches!(shape, Shape::Normal | Shape::AllSkipped),
        "{shape:?} n={bound}"
    );
    f.recompute_cfg();
    verify_module(&after).unwrap();
    let n = bound as i64;
    for len in [0, 1, 2, 3, 4, 17, 59, 60, 61, 63, 64, 65, n - 1, n, n + 1] {
        for start in [i64::MIN, -2, 0, 100] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[len, start].map(InterpValue::i64),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn honors_short_slices_skipped_loads_ties_and_tails() {
    for n in 63..=68 {
        exercise(n, Shape::Normal)
    }
    exercise(68, Shape::AllSkipped);
}

#[test]
fn rejects_effects_untested_lengths_and_nonunit_steps() {
    for shape in [
        Shape::Volatile,
        Shape::Effect,
        Shape::OptionalLength,
        Shape::StepTwo,
    ] {
        exercise(68, shape)
    }
}

#[test]
fn unrolls_unchecked_three_and_four_block_masked_scans() {
    for (with_skip, invert) in [(true, false), (true, true), (false, false), (false, true)] {
        let bound = 68u128;
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("best_unchecked", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let pre = b.create_block();
        let h = b.create_block();
        let take = b.create_block();
        let skip = with_skip.then(|| b.create_block());
        let back = b.create_block();
        let out = b.create_block();
        b.switch_to_block(pre);
        let cap = b.param(0);
        let mask_slot = b.create_slot(72 * 8, 8);
        let keys_slot = b.create_slot(72 * 8, 8);
        let mask = b.addr_of_slot(mask_slot);
        let keys = b.addr_of_slot(keys_slot);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let none = b.const_int(I, u64::MAX as u128);
        let stride = b.const_int(I, 3);
        let n = b.const_int(I, bound);
        for j in 0..bound {
            let off = b.const_int(I, 8 * j);
            let mp = b.ptr_offset(mask, off);
            let blocked = j % 5 == 0;
            b.store(mp, if blocked { one } else { zero }, 8);
            let val = if j == 2 || j == 7 || j == bound - 1 {
                u64::MAX - 1
            } else {
                (j * 13 % 31) as u64
            };
            let key = b.const_int(I, u128::from(val));
            let p = b.ptr_offset(keys, off);
            b.store(p, key, 8);
        }
        b.jump(h);
        b.switch_to_block(h);
        let (iv, i) = b.phi(I, &[(pre, zero)]);
        let (value, best) = b.phi(I, &[(pre, cap)]);
        let (position, at) = b.phi(I, &[(pre, none)]);
        let off = b.binop(Opcode::Shl, InstFlags::NONE, i, stride);
        let p = b.ptr_offset(mask, off);
        let m = b.load(p, I, 8);
        let cond = b.icmp(if invert { ICmpPred::Ne } else { ICmpPred::Eq }, m, zero);
        let skip_bb = skip.unwrap_or(back);
        if invert {
            b.branch(cond, skip_bb, take);
        } else {
            b.branch(cond, take, skip_bb);
        }
        b.switch_to_block(take);
        let kp = b.ptr_offset(keys, off);
        let k = b.load(kp, I, 8);
        let better = b.icmp(ICmpPred::Slt, k, best);
        let pick = b.select(better, k, best);
        let idx = b.select(better, i, at);
        b.jump(back);
        if let Some(sb) = skip {
            b.switch_to_block(sb);
            b.jump(back);
        }
        b.switch_to_block(back);
        let skip_pred = skip.unwrap_or(h);
        let (_, v) = b.phi(I, &[(skip_pred, best), (take, pick)]);
        let (_, a) = b.phi(I, &[(skip_pred, at), (take, idx)]);
        let next = b.add(i, one);
        b.add_phi_incoming(iv, back, next);
        b.add_phi_incoming(value, back, v);
        b.add_phi_incoming(position, back, a);
        let more = b.icmp(ICmpPred::Slt, next, n);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let factor = b.const_int(I, 127);
        let product = b.mul(v, factor);
        let result = b.add(product, a);
        b.ret(&[result]);
        b.finish();
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let graph = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &graph);
        let loops = LoopForest::compute(f, &graph, &dom);
        assert!(
            run(f, &graph, &dom, &loops.loops[0]).is_some(),
            "with_skip={with_skip} invert={invert}"
        );
        f.recompute_cfg();
        verify_module(&after).unwrap();
        for start in [i64::MIN, -2, 0, 100] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(start)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
