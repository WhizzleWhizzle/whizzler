//! Strip-mine a reverse scan whose equality test guards an update.
//! Test eight consecutive i64s in parallel, then use the high bit of the
//! match mask to execute each matching iteration in its original order.
//! Only the predicate moves ahead of preceding writes. Require all writes
//! to target the current or an already visited element of the same array.
//! A side exit could make later loads unsafe, so all must be proven dead.

use super::*;
use crate::analysis::LoopInfo;
use crate::passes::util::{
    batch_unlink_insts_clean, replace_terminator_target, replace_use_in_inst, value_use_counts,
};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const PLAIN: InstFlags = InstFlags::NONE;
const LANES: i128 = 8;

fn address(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, off) = operands(f, ptr, Opcode::PtrOffset)?;
    let (i, shift) = operands(f, off, Opcode::Shl)?;
    (const_int_of(f, shift)? == (3, 64)).then_some((base, i))
}

// Prove i + stride + delta < limit when the column + delta is checked
// against stride. Both the column and the index expressions must be
// non-wrapping. No assumption about the caller's allocation is needed.
fn in_bounds(
    r: &mut Ranges<'_>,
    cfg: &CfgInfo,
    bb: BlockId,
    idx: ValueId,
    v: ValueId,
    n: i128,
) -> Option<()> {
    let f = r.f;
    let val = r.get(v, 12, bb)?;
    if val.lo < 0 {
        return None;
    }
    if val.hi < n {
        return Some(());
    }
    let (base, delta) = operands(f, v, Opcode::Add)?;
    let (i, offset) = operands(f, base, Opcode::Add)?;
    let (stride, 64) = const_int_of(f, offset)? else {
        return None;
    };
    if i != idx || !stride.is_power_of_two() || stride > i64::MAX as u128 {
        return None;
    }
    let &[p] = cfg.preds(bb) else { return None };
    let br = f.insts[f.blocks[p.index()].last_inst.index()];
    let &[cond, t, e] = f.inst_raw_operands(&br) else {
        return None;
    };
    if br.op != Opcode::Branch || t != bb.raw() || e == t || bb.raw() == 0 {
        return None;
    }
    let c = ValueId::new(cond);
    let (x, end) = operands(f, c, Opcode::ICmp)?;
    let pred = ICmpPred::from_u16(f.insts[f.value_meta(c)?.def as usize].aux)?;
    if !matches!(pred, ICmpPred::Slt | ICmpPred::Ult) || const_int_of(f, end)?.0 != stride {
        return None;
    }
    let (col, d) = operands(f, x, Opcode::Add)?;
    let (src, mask) = operands(f, col, Opcode::And)?;
    if d != delta || src != idx || const_int_of(f, mask)?.0 != stride - 1 {
        return None;
    }
    r.get(x, 12, p)?;
    let top = r.get(idx, 12, bb)?;
    let stride = stride as i128;
    (top.lo >= 0 && top.hi / stride * stride + 2 * stride <= n).then_some(())
}

fn forward_store(
    r: &mut Ranges<'_>,
    bb: BlockId,
    i: ValueId,
    idx: ValueId,
    depth: u8,
) -> Option<i128> {
    if i == idx {
        return Some(0);
    }
    if depth == 0 {
        return None;
    }
    let (p, x) = operands(r.f, i, Opcode::Add)?;
    let d = r.get(x, 8, bb)?.lo;
    Some(d + forward_store(r, bb, p, idx, depth - 1)?)
}

pub(in crate::passes::range_inclusive) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
    opt: &OptPipelineConfig,
) -> Option<()> {
    if !(5..=32).contains(&lp.blocks.len()) || !lp.children.is_empty() {
        return None;
    }
    let (iv, range) = counter(f, cfg, dom, lp)?;
    if range.lo != 0 || range.hi < LANES * 4 || range.hi % LANES != 0 || f.value_type(iv) != Some(I)
    {
        return None;
    }
    let h = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let pre = lp.preheader?;
    let mut hi = f.block_insts(h);
    let phi = hi.next()?;
    let test = hi.next()?;
    let term = hi.next()?;
    if hi.next().is_some()
        || f.insts[phi.index()].result != iv
        || f.insts[test.index()].op != Opcode::ICmp
        || f.inst_raw_operands(&f.insts[term.index()])[0] != f.insts[test.index()].result.raw()
    {
        return None;
    }
    let body = BlockId::new(f.inst_raw_operands(&f.insts[term.index()])[1]);
    let mut bi = f.block_insts(body);
    let step = bi.next()?;
    let sub = bi.next()?;
    let scale = bi.next()?;
    let gep = bi.next()?;
    let load = bi.next()?;
    let cmp = bi.next()?;
    let br = bi.next()?;
    if bi.next().is_some() {
        return None;
    }
    let v = |id: InstId| f.insts[id.index()].result;
    let idx = v(sub);
    let (top, counter_iv) = operands(f, idx, Opcode::Sub)?;
    let (start, 64) = const_int_of(f, top)? else {
        return None;
    };
    let (ptr, elt) = address(f, v(gep))?;
    let (input, needle) = operands(f, v(cmp), Opcode::ICmp)?;
    let &[src, align] = f.inst_raw_operands(&f.insts[load.index()]) else {
        return None;
    };
    let &[cond, t, e] = f.inst_raw_operands(&f.insts[br.index()]) else {
        return None;
    };
    let hit = BlockId::new(t);
    let empty = BlockId::new(e);
    let block_jump = |bb: BlockId, to| {
        let b = &f.blocks[bb.index()];
        b.first_inst == b.last_inst
            && f.insts[b.last_inst.index()].op == Opcode::Jump
            && cfg.succs(bb) == [to]
    };
    if !is_step_plus_one(f, iv, v(step))
        || !f
            .phi_incomings(&f.insts[phi.index()])
            .contains(&(latch, v(step)))
        || counter_iv != iv
        || start as i128 + 1 != range.hi
        || start > i64::MAX as u128 / 8
        || elt != idx
        || f.inst_raw_operands(&f.insts[gep.index()])[1] != v(scale).raw()
        || f.insts[load.index()].op != Opcode::Load
        || src != v(gep).raw()
        || f.value_type(input) != Some(I)
        || input != v(load)
        || f.insts[cmp.index()].aux != ICmpPred::Eq as u16
        || const_int_of(f, needle).is_none()
        || f.insts[br.index()].op != Opcode::Branch
        || cond != v(cmp).raw()
        || t == e
        || !lp.blocks.contains(&hit)
        || !lp.blocks.contains(&empty)
        || cfg.preds(empty) != [body]
        || !block_jump(empty, latch)
        || !block_jump(latch, h)
        || cfg.preds(latch).len() != 2
        || !cfg.preds(latch).contains(&empty)
        || !dom.dominates(body, latch)
        || !dom.dominates(pre, h)
        || hit == latch
    {
        return None;
    }
    let inside: FxHashSet<_> = lp.blocks.iter().copied().collect();
    for val in [ptr, needle, top] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && inside.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let mut r = Ranges {
        f,
        dom,
        guarded: FxHashMap::default(),
        counters: FxHashMap::default(),
        cache: FxHashMap::default(),
        complements: FxHashMap::default(),
    };
    r.counters.insert(iv, (range, body, false, false));
    let mut checks = vec![];
    let mut cost = 0u32;
    let mut stores = 0;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            cost += 1;
            let i = f.insts[id.index()];
            if cost > 160 || i.flags != PLAIN {
                return None;
            }
            match i.op {
                Opcode::Phi if id == phi => {}
                Opcode::Branch
                | Opcode::Jump
                | Opcode::ICmp
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Xor
                | Opcode::Or
                | Opcode::PtrOffset
                | Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::Select => {}
                Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                    let (_, amt) = operands(f, i.result, i.op)?;
                    if const_int_of(f, amt)?.0 >= u128::from(f.value_type(i.result)?.int_bits()?) {
                        return None;
                    }
                }
                Opcode::Load if f.value_type(i.result) == Some(I) => {}
                Opcode::Store => {
                    let &[a, b, _] = f.inst_raw_operands(&i) else {
                        return None;
                    };
                    let (base, j) = address(f, ValueId::new(a))?;
                    if ptr != base
                        || f.value_type(ValueId::new(b)) != Some(I)
                        || forward_store(&mut r, bb, j, idx, 3)? < 0
                        || r.get(j, 12, bb)?.hi > i128::from(i64::MAX) / 8
                    {
                        return None;
                    }
                    stores += 1;
                }
                _ => return None,
            }
        }
        if bb == h {
            continue;
        }
        for exit in cfg.succs(bb).iter().filter(|x| !inside.contains(x)) {
            let last = f.blocks[bb.index()].last_inst;
            let branch = f.insts[last.index()];
            let &[c, y, n] = f.inst_raw_operands(&branch) else {
                return None;
            };
            let c = ValueId::new(c);
            let (x, end) = operands(f, c, Opcode::ICmp)?;
            if branch.op != Opcode::Branch
                || !inside.contains(&BlockId::new(y))
                || n != exit.raw()
                || f.insts[f.value_meta(c)?.def as usize].aux != ICmpPred::Ult as u16
            {
                return None;
            }
            let (limit, 64) = const_int_of(f, end)? else {
                return None;
            };
            in_bounds(&mut r, cfg, bb, idx, x, limit as i128)?;
            checks.push((last, c));
        }
    }
    if stores == 0
        || !crate::pipeline::allow_loop_expansion(
            opt.level,
            tier,
            cost * opt.target.avg_inst_bytes,
            (cost + 38) * opt.target.avg_inst_bytes,
        )
    {
        return None;
    }
    // Only the test, +1 and reverse index may observe the induction
    // variable. Require single uses of the values removed below.
    let counts = value_use_counts(f);
    if counts[iv.index()] != 3
        || [v(step), input, v(cmp)]
            .iter()
            .any(|x| counts[x.index()] != 1)
    {
        return None;
    }
    let joined = *cfg.preds(latch).iter().find(|&&x| x != empty)?;
    let step_val = v(step);
    for (id, c) in checks {
        let yes = insert_const_int_before(f, id, TypeId::I1, 1);
        replace_use_in_inst(f, id, c, yes);
    }
    let old_empty = f.blocks[empty.index()].last_inst;
    let old_latch = f.blocks[latch.index()].last_inst;
    replace_terminator_target(f, h, body, empty);
    batch_unlink_insts_clean(f, &[step, load, cmp, br, old_empty, old_latch]);
    f.branch_weights.retain(|e| e.0 != body);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(empty);
    let lanes = b.const_int(I, LANES as u128);
    let next = b.binop(Opcode::Add, PLAIN, iv, lanes);
    let last = b.const_int(I, LANES as u128 - 1);
    let high = b.binop(Opcode::Sub, PLAIN, top, iv);
    let low = b.binop(Opcode::Sub, PLAIN, high, last);
    let three = b.const_int(I, 3);
    let offset = b.binop(Opcode::Shl, PLAIN, low, three);
    let vector = b.vec_splat(needle, TypeId::V128_I64);
    let mut pairs = [vector; 4];
    for (j, pair) in pairs.iter_mut().enumerate() {
        let distance = b.const_int(I, (16 * j) as u128);
        let at = b.binop(Opcode::Add, PLAIN, offset, distance);
        let src = b.ptr_offset(ptr, at);
        let keys = b.load(src, TypeId::V128_I64, align.min(8));
        let eq = b.icmp(ICmpPred::Eq, keys, vector);
        *pair = b.cast(Opcode::Bitcast, eq, TypeId::V128_I32);
    }
    let mut pack = |l, r| {
        let m = b.vec_shuffle(l, r, &[0, 2, 4, 6]);
        b.cast(Opcode::Bitcast, m, TypeId::V128_I16)
    };
    let a = pack(pairs[0], pairs[1]);
    let d = pack(pairs[2], pairs[3]);
    let bits = b.vec_shuffle(a, d, &[0, 2, 4, 6, 8, 10, 12, 14]);
    let mask = b.vec_movemask(bits, I);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let msb = b.const_int(I, 63);
    b.jump(latch);
    b.switch_to_block(latch);
    let (remaining, left) = b.phi(I, &[(empty, mask)]);
    let active = b.icmp(ICmpPred::Ne, left, zero);
    let take = b.create_block();
    b.branch(active, take, h);
    b.switch_to_block(take);
    let n = b.unop(Opcode::Clz, PLAIN, left);
    let lane = b.binop(Opcode::Sub, PLAIN, msb, n);
    let bit = b.binop(Opcode::Shl, PLAIN, one, lane);
    let rest = b.binop(Opcode::Xor, PLAIN, left, bit);
    b.add_phi_incoming(remaining, joined, rest);
    b.jump(body);
    b.switch_to_block(body);
    b.jump(hit);
    replace_use_in_inst(f, phi, step_val, next);
    let (at, len) = f.push_operands(&[low.raw(), lane.raw()]);
    let i = &mut f.insts[sub.index()];
    i.op = Opcode::Add;
    i.ops_start = at;
    i.ops_len = len;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn scan_preserves_update_order_and_declines_future_stores_or_early_exits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, distance, limit, volatile, expect) in [
            (32, 0, 33, false, true),
            (32, 1, 33, false, true),
            (32, -1, 33, false, false),
            (32, 1, 32, false, false),
            (33, 0, 34, false, false),
            (32, 0, 33, true, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("scan", vec![I], vec![I], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, h, body, empty, hit, update, latch, out, fail] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let bound = b.const_int(I, n);
            let last = b.const_int(I, n - 1);
            let off = b.const_int(I, distance as i64 as u64 as u128);
            let len = b.const_int(I, limit);
            let slot = b.create_slot(288, 8);
            let origin = b.addr_of_slot(slot);
            let eight = b.const_int(I, 8);
            let base = b.ptr_offset(origin, eight);
            let mut addrs = vec![];
            for j in 0..=n {
                let c = b.const_int(I, 8 * j);
                let p = b.ptr_offset(base, c);
                let pos = b.const_int(I, j);
                let x = b.binop(Opcode::LShr, PLAIN, b.param(0), pos);
                let bit = b.binop(Opcode::And, PLAIN, x, one);
                b.store(p, bit, 8);
                addrs.push(p);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (phi, iv) = b.phi(I, &[(pre, zero)]);
            let more = b.icmp(ICmpPred::Slt, iv, bound);
            b.branch(more, body, out);
            b.switch_to_block(body);
            let next = b.add(iv, one);
            let idx = b.sub(last, iv);
            let pos = b.binop(Opcode::Shl, PLAIN, idx, three);
            let p = b.ptr_offset(base, pos);
            let x = b.load_with_flags(p, I, 8, if volatile { InstFlags::VOLATILE } else { PLAIN });
            let ok = b.icmp(ICmpPred::Eq, x, one);
            b.branch(ok, hit, empty);
            b.switch_to_block(empty);
            b.jump(latch);
            b.switch_to_block(hit);
            let j = b.add(idx, one);
            let safe = b.icmp(ICmpPred::Ult, j, len);
            b.branch(safe, update, fail);
            b.switch_to_block(update);
            let pos = b.binop(Opcode::Shl, PLAIN, j, three);
            let neighbor = b.ptr_offset(base, pos);
            let y = b.load(neighbor, I, 8);
            let result = b.add(y, j);
            let dest = b.add(idx, off);
            let bytes = b.binop(Opcode::Shl, PLAIN, dest, three);
            let dest = b.ptr_offset(base, bytes);
            b.store(dest, result, 8);
            b.jump(latch);
            b.switch_to_block(latch);
            b.add_phi_incoming(phi, latch, next);
            b.jump(h);
            b.switch_to_block(fail);
            b.ret(&[idx]);
            b.switch_to_block(out);
            let mut sum = zero;
            for p in addrs {
                let val = b.load(p, I, 8);
                let a = b.mul(sum, three);
                sum = b.add(a, val);
            }
            b.ret(&[sum]);
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let graph = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &graph);
            let loops = LoopForest::compute(f, &graph, &dom);
            let opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            assert_eq!(
                run(f, &graph, &dom, &loops.loops[0], crate::Tier::Hot, &opt).is_some(),
                expect,
                "n={n} distance={distance} limit={limit}"
            );
            f.recompute_cfg();
            verify_module(&after).unwrap();
            for bits in [0, 1, -1, 0x1234_abcd, 0x8001_8180, 0x135f_a503, 0x8181_8181] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(bits)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
