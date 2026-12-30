use super::*;
use crate::passes::util::const_int_of;

impl crate::passes::range_inclusive::LoopBceVersionPass {
    pub(crate) fn arm_scans(
        f: &mut Function,
        m: Option<&Module>,
        g: &CfgInfo,
        lp: &LoopInfo,
        tier: crate::Tier,
    ) -> Option<()> {
        if tier != crate::Tier::Hot || !lp.children.is_empty() || lp.blocks.len() > 9 {
            return None;
        }
        if lp.blocks.len() >= 3 && prefix_pair(f, m, g, lp).is_some() {
            return Some(());
        }
        if lp.blocks.len() == 2 && fill(f, g, lp).is_some() {
            return Some(());
        }
        for &bb in &lp.blocks {
            if let &[a, b] = g.preds(bb)
                && (forward_choice(f, g, bb, a, b).is_some()
                    || forward_choice(f, g, bb, b, a).is_some())
            {
                return Some(());
            }
        }
        None
    }
}

fn single_edge_ok(f: &Function, pred: BlockId, target: BlockId) -> bool {
    let term = f.insts[f.blocks[pred.index()].last_inst.index()];
    match term.op {
        Jump => true,
        Branch => {
            let ops = f.inst_raw_operands(&term);
            ops.len() == 3 && (ops[1] == target.raw()) != (ops[2] == target.raw())
        }
        _ => false,
    }
}

// Peel the first two comparisons of a bounded, same-buffer prefix scan.
// On a short match, take the existing normal exit with the exact length.
fn prefix_pair(f: &mut Function, module: Option<&Module>, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let &pre = g.preds(h).iter().find(|&&p| p != back)?;
    let (iv, cap, body, done) = branch(f, h, ICmpPred::Slt)?;
    let phi = def(f, iv)?;
    if phi.op != Phi || phi.ops_len != 4 {
        return None;
    }
    let init = incoming(f, phi, pre)?;
    let next = incoming(f, phi, back)?;
    let (j, one) = binary_args(f, next, Add)?;
    if j != iv
        || g.preds(h).len() != 2
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || const_int_of(f, init)? != (0, 64)
        || const_int_of(f, one)? != (1, 64)
        || !matches!(const_int_of(f, cap)?, (2..=64, 64))
        || !lp.blocks.contains(&body)
        || lp.blocks.contains(&done)
        || lp.blocks.contains(&pre)
        || f.blocks[pre.index()].region.is_valid()
        || !single_edge_ok(f, pre, h)
    {
        return None;
    }
    let (probe, (a, b, step, miss)) = lp
        .blocks
        .iter()
        .find_map(|&bb| branch(f, bb, ICmpPred::Eq).map(|cmp| (bb, cmp)))?;
    let sink = |mut bb: BlockId| {
        for _ in 0..3 {
            let i = f.insts[f.blocks[bb.index()].first_inst.index()];
            if i.op != Jump {
                return (i.op != Phi).then_some(bb);
            }
            bb = BlockId::new(f.inst_raw_operands(&i)[0]);
        }
        None
    };
    if !lp.blocks.contains(&step) || lp.blocks.contains(&miss) || sink(done)? != sink(miss)? {
        return None;
    }
    let read = |v| {
        let ld = def(f, v)?;
        if ld.op != Load
            || ld.aux != 0
            || f.value_type(v)? != I
            || !lp
                .blocks
                .contains(&f.inst_links[f.value_meta(v)?.def as usize].block)
        {
            return None;
        }
        let &[ptr, 8] = f.inst_raw_operands(&ld) else {
            return None;
        };
        array_index_8(f, ValueId::new(ptr))
    };
    let (base, x) = read(a)?;
    let (base2, y) = read(b)?;
    let (left, right, dist) = [(x, y), (y, x)].into_iter().find_map(|(p, q)| {
        let (u, d) = binary_args(f, q, Sub)?;
        (u == p).then_some((p, q, d))
    })?;
    let (u, v) = binary_args(f, left, Add)?;
    let pos = if u == iv {
        v
    } else if v == iv {
        u
    } else {
        return None;
    };
    if base != base2 || f.value_type(pos)? != I || f.value_type(iv)? != I {
        return None;
    }
    for val in [base, pos, dist] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let mut n = u128::from(proven_readable_bytes_if_nonnull(f, module, g, base) / 8);
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Phi if i.result == iv => (),
                Load if i.result == a || i.result == b => (),
                Add | Sub | PtrOffset | Shl | ICmp | ConstInt | ConstZero => (),
                Jump if lp.blocks.contains(&BlockId::new(f.inst_raw_operands(&i)[0])) => (),
                Branch if bb == h || bb == probe => (),
                Branch => {
                    let (idx, bound, yes, no) = branch(f, bb, ICmpPred::Ult)
                        .or_else(|| branch(f, bb, ICmpPred::Slt))?;
                    let (limit, 64) = const_int_of(f, bound)? else {
                        return None;
                    };
                    if ![left, right].contains(&idx)
                        || limit > i64::MAX as u128
                        || !lp.blocks.contains(&yes)
                        || lp.blocks.contains(&no)
                    {
                        return None;
                    }
                    n = n.min(limit);
                }
                _ => return None,
            }
        }
    }
    if n < 16 {
        return None;
    }
    let term = f.blocks[h.index()].last_inst;
    let &[test, on, off] = f.inst_raw_operands(&f.insts[term.index()]) else {
        return None;
    };
    if on != body.raw() || off != done.raw() {
        return None;
    }
    let [guard, peek, join] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(guard);
    let lim = fb.const_int(I, n - 1);
    let rhs = fb.sub(pos, dist);
    let xok = fb.icmp(ICmpPred::Ult, pos, lim);
    let yok = fb.icmp(ICmpPred::Ult, rhs, lim);
    let no = fb.const_int(TypeId::I1, 0);
    let both = fb.select(xok, yok, no);
    let addr = fb.cast(PtrToInt, base, I);
    let valid = fb.icmp(ICmpPred::Ne, addr, init);
    let safe = fb.select(both, valid, no);
    let yes = fb.const_int(TypeId::I1, 1);
    fb.branch(safe, peek, join);
    fb.set_branch_weight(guard, 128, 1);
    fb.switch_to_block(peek);
    let scale = fb.const_int(I, 3);
    let eight = fb.const_int(I, 8);
    let [(x0, x1), (y0, y1)] = [pos, rhs].map(|idx| {
        let off = fb.binop(Shl, InstFlags::NONE, idx, scale);
        let p = fb.ptr_offset(base, off);
        let q = fb.ptr_offset(p, eight);
        (fb.load(p, I, 8), fb.load(q, I, 8))
    });
    let same = fb.icmp(ICmpPred::Eq, x0, y0);
    let same2 = fb.icmp(ICmpPred::Eq, x1, y1);
    let pair = fb.select(same, same2, no);
    let first = fb.cast(ZExt, same, I);
    let two = fb.const_int(I, 2);
    let len0 = fb.select(pair, two, first);
    fb.jump(join);
    fb.switch_to_block(join);
    let (_, seed) = fb.phi(I, &[(guard, init), (peek, len0)]);
    let (_, run) = fb.phi(TypeId::I1, &[(guard, yes), (peek, pair)]);
    fb.jump(h);
    let raw = f.push_operands(&[join.raw(), seed.raw(), back.raw(), next.raw()]);
    let p = &mut f.insts[f.values[iv.index()].def as usize];
    (p.ops_start, p.ops_len) = raw;
    let go = before(f, term, And, TypeId::I1, &[run.raw(), test], 0);
    let raw = f.push_operands(&[go.raw(), body.raw(), done.raw()]);
    (f.insts[term.index()].ops_start, f.insts[term.index()].ops_len) = raw;
    Some(())
}

// Widen fixed contiguous fills. Keep a scalar tail for all live-outs.
fn fill(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let (iv, end, body, exit) = branch(f, h, ICmpPred::Slt)?;
    let (n @ 16..=4096, 64) = const_int_of(f, end)? else {
        return None;
    };
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let &pre = g.preds(h).iter().find(|&&p| p != back)?;
    let phi = def(f, iv)?;
    if phi.op != Phi
        || phi.ops_len != 4
        || !lp.blocks.contains(&body)
        || h == body
        || h == back
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || g.preds(h).len() != 2
        || g.preds(body) != [h]
        || lp.blocks.contains(&exit)
        || [h, body, pre]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !single_edge_ok(f, pre, h)
    {
        return None;
    }
    let init = incoming(f, phi, pre)?;
    let next = incoming(f, phi, back)?;
    let (i, inc) = binary_args(f, next, Add)?;
    if i != iv || const_int_of(f, init)? != (0, 64) || const_int_of(f, inc)? != (1, 64) {
        return None;
    }
    if back != body || n > 128 {
        return None;
    }
    let mut stores = Vec::new();
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE {
                return None;
            }
            match op.op {
                Phi if op.result == iv && bb == h => (),
                Add | ICmp | Shl | PtrOffset | ConstInt | ConstZero => (),
                Jump if bb != back || g.succs(back) == [h] => (),
                Branch if bb == h => (),
                Store if bb == body && op.aux == 0 && stores.len() < 2 => {
                    let &[ptr, value, 8] = f.inst_raw_operands(&op) else {
                        return None;
                    };
                    let (base, idx) = array_index_8(f, ValueId::new(ptr))?;
                    let (bits, 64) = const_int_of(f, ValueId::new(value))? else {
                        return None;
                    };
                    let m = f.value_meta(base)?;
                    if idx != iv
                        || (!m.flags.contains(ValueFlags::IS_PARAM)
                            && lp.blocks.contains(&f.inst_links[m.def as usize].block))
                    {
                        return None;
                    }
                    stores.push((base, bits));
                }
                _ => return None,
            }
        }
    }
    if stores.is_empty() {
        return None;
    }
    let [guard, group, tail] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let stop = b.const_int(I, n - 8);
    let stride = b.const_int(I, 8);
    let three = b.const_int(I, 3);
    let vectors = stores
        .iter()
        .map(|&(_, bits)| {
            let val = b.const_int(I, bits);
            b.vec_splat(val, TypeId::V256_I64)
        })
        .collect::<Vec<_>>();
    if let &[(a, _), (c, _)] = stores.as_slice() {
        let low = b.const_int(I, (1 << 56) - 1);
        let [x, y] = [a, c].map(|v| {
            let p = b.cast(PtrToInt, v, I);
            b.binop(And, InstFlags::NONE, p, low)
        });
        let span = b.const_int(I, n * 8);
        let [xy, yx] = [(x, y), (y, x)].map(|(v, w)| {
            let d = b.sub(v, w);
            let diff = b.binop(And, InstFlags::NONE, d, low);
            b.icmp(ICmpPred::Uge, diff, span)
        });
        let ok = b.binop(And, InstFlags::NONE, xy, yx);
        b.branch(ok, group, tail);
    } else {
        b.jump(group);
    }
    b.switch_to_block(group);
    let (ph, pos) = b.phi(I, &[(guard, init)]);
    let offset = b.binop(Shl, InstFlags::NONE, pos, three);
    let skip = b.add(pos, stride);
    for k in [0, 32] {
        let add = b.const_int(I, k);
        let bytes = b.add(offset, add);
        for (&(base, _), &v) in stores.iter().zip(&vectors) {
            let dst = b.ptr_offset(base, bytes);
            b.store(dst, v, 8);
        }
    }
    b.add_phi_incoming(ph, group, skip);
    let more = b.icmp(ICmpPred::Ule, skip, stop);
    b.branch(more, group, tail);
    b.switch_to_block(tail);
    let start = if stores.len() == 2 {
        b.phi(I, &[(guard, init), (group, skip)]).1
    } else {
        skip
    };
    b.jump(h);
    let raw = f.push_operands(&[tail.raw(), start.raw(), back.raw(), next.raw()]);
    let p = &mut f.insts[f.values[iv.index()].def as usize];
    (p.ops_start, p.ops_len) = raw;
    Some(())
}

// On the two-input arm, select the loaded value alongside the selected
// index. Keep the original load only on the other incoming edge.
fn forward_choice(
    f: &mut Function,
    g: &CfgInfo,
    join: BlockId,
    take: BlockId,
    other: BlockId,
) -> Option<()> {
    use crate::passes::util::batch_replace_uses;
    if [take, other, join]
        .iter()
        .any(|b| f.blocks[b.index()].region.is_valid())
        || take == join
        || other == join
        || take == other
        || g.succs(take) != [join]
        || !single_edge_ok(f, other, join)
    {
        return None;
    }
    let (sh, ptr, id) = {
        let mut it = f
            .block_insts(join)
            .skip_while(|id| f.insts[id.index()].op == Phi);
        (f.insts[it.next()?.index()], f.insts[it.next()?.index()], it.next()?)
    };
    let ld = f.insts[id.index()];
    if sh.op != Shl
        || ptr.op != PtrOffset
        || ld.op != Load
        || ld.aux != 0
        || ld.flags != InstFlags::NONE
        || f.value_type(ld.result)? != I
        || f.inst_raw_operands(&ld) != [ptr.result.raw(), 8]
    {
        return None;
    }
    let (base, idx) = array_index_8(f, ptr.result)?;
    let m = f.value_meta(base)?;
    let ph = def(f, idx)?;
    if f.value_type(idx)? != I
        || ph.op != Phi
        || ph.ops_len != 4
        || f.inst_links[f.value_meta(idx)?.def as usize].block != join
        || (!m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == join)
    {
        return None;
    }
    let slow = incoming(f, ph, other)?;
    let hot = incoming(f, ph, take)?;
    let sel = def(f, hot)?;
    if sel.op != Select || f.inst_links[f.value_meta(hot)?.def as usize].block != take {
        return None;
    }
    let &[cond, t, e] = f.inst_raw_operands(&sel) else {
        return None;
    };
    let (mut a, mut b) = (None, None);
    for iid in f.block_insts(take) {
        let i = f.insts[iid.index()];
        match i.op {
            Load if i.flags == InstFlags::NONE
                && i.aux == 0
                && f.value_type(i.result)? == I =>
            {
                let &[p, 8] = f.inst_raw_operands(&i) else {
                    return None;
                };
                let (arr, index) = array_index_8(f, ValueId::new(p))?;
                if arr != base {
                    return None;
                }
                if index.raw() == t {
                    a = Some(i.result);
                }
                if index.raw() == e {
                    b = Some(i.result);
                }
            }
            Add | Sub | Shl | PtrOffset | ICmp | ConstInt | ConstZero | Select | Jump => (),
            _ => return None,
        }
    }
    let (a, b) = (a?, b?);
    let term = f.blocks[take.index()].last_inst;
    let selected = before(f, term, Select, I, &[cond, a.raw(), b.raw()], 0);
    let edge = f.create_block();
    replace_terminator_target(f, other, join, edge);
    rename_phi_pred(f, join, other, edge);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(edge);
    let scale = fb.const_int(I, 3);
    let off = fb.binop(Shl, InstFlags::NONE, slow, scale);
    let p = fb.ptr_offset(base, off);
    let val = fb.load(p, I, 8);
    fb.jump(join);
    let first = f.blocks[join.index()].first_inst;
    let merged = before(
        f,
        first,
        Phi,
        I,
        &[take.raw(), selected.raw(), edge.raw(), val.raw()],
        0,
    );
    let mut map = FxHashMap::default();
    map.insert(ld.result, merged);
    batch_replace_uses(f, &map);
    f.unlink_inst(id);
    Some(())
}
