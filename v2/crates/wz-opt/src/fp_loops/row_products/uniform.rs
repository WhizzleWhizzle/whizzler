//! Batch independent, read-only reductions with a shared conditional
//! coefficient. Compute the index-only diamond once for each column and
//! evaluate the floating point body across rows. Replay the integer
//! consumer once per result, in its original order.
use super::*;
use crate::passes::small_unroll::clone_inst_into;
use crate::passes::util::for_each_inst_value_use;

const PAIRS: usize = 4;
const GROUP: u128 = PAIRS as u128 * 2;

fn condition(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let t = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[v, a, b] = f.inst_raw_operands(&t) else {
        return None;
    };
    (t.op == Opcode::Branch && a != b).then_some((
        ValueId::new(v),
        BlockId::new(a),
        BlockId::new(b),
    ))
}

struct UniformPlan {
    pre: BlockId,
    h: BlockId,
    tail: BlockId,
    row: ValueId,
    zero: ValueId,
    rows: u128,
    col: ValueId,
    init: ValueId,
    cols: u128,
    base: ValueId,
    input: ValueId,
    output: Inst,
    fold: Inst,
    initial: ValueId,
    state: ValueId,
    total: ValueId,
    update: ValueId,
    row_end: ValueId,
    scalar: Vec<Inst>,
    body: Vec<Inst>,
    consume: Vec<Inst>,
    /// Present for the 7-block branch-diamond weight form: `(c1, c2, a, bw, weight_res)`.
    /// `None` for the 3-block branchless `Select` form where the coefficient is already in `scalar`.
    diamond_weight: Option<(ValueId, ValueId, ValueId, ValueId, ValueId)>,
}

fn emit_uniform(f: &mut Function, plan: UniformPlan) -> Option<()> {
    use Opcode::*;
    let UniformPlan {
        pre,
        h,
        tail,
        row,
        zero,
        rows,
        col,
        init,
        cols,
        base,
        input,
        output,
        fold,
        initial,
        state,
        total,
        update,
        row_end,
        scalar,
        body,
        consume,
        diamond_weight,
    } = plan;
    let [group, loop_bb, finish] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, group);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(group);
    let (ri, r) = b.phi(I, &[(pre, zero)]);
    let (dest, mut hash) = b.phi(I, &[(pre, state)]);
    let shift = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, r, shift);
    let start = b.ptr_offset(base, bytes);
    let values: [_; PAIRS] = std::array::from_fn(|t| {
        let off = b.const_int(I, t as u128 * 16);
        let ptr = b.ptr_offset(start, off);
        b.load(ptr, V, 8)
    });
    let seed = b.vec_splat(initial, V);
    let one = b.const_int(I, 1);
    let end = b.const_int(I, cols);
    b.jump(loop_bb);
    b.switch_to_block(loop_bb);
    let (idx, j) = b.phi(I, &[(group, init)]);
    let sums: [_; PAIRS] = std::array::from_fn(|_| b.phi(V, &[(group, seed)]));
    let mut map = FxHashMap::default();
    map.insert(col, j);
    for i in scalar {
        clone_inst_into(b.func_mut(), loop_bb, i, &mut map);
    }
    if let Some((c1, c2, a, bw, weight_res)) = diamond_weight {
        let value = |v| map.get(&v).copied().unwrap_or(v);
        // Retain short-circuit semantics even if the second condition is poison.
        let either = b.select(value(c1), value(c1), value(c2));
        let coef = b.select(either, value(a), value(bw));
        map.insert(weight_res, coef);
    }
    let mut lanes = FxHashMap::default();
    lanes.insert(input, values);
    lanes.insert(fold.result, sums.map(|s| s.1));
    for op in body {
        let (x, y) = args(b.func_mut(), op.result, op.op).unwrap();
        let [xs, ys] = [x, y].map(|v| {
            *lanes
                .entry(v)
                .or_insert_with(|| [b.vec_splat(map.get(&v).copied().unwrap_or(v), V); PAIRS])
        });
        let results = std::array::from_fn(|t| b.binop(op.op, InstFlags::NONE, xs[t], ys[t]));
        lanes.insert(op.result, results);
    }
    let results = lanes[&total];
    for (s, t) in sums.into_iter().zip(results) {
        b.add_phi_incoming(s.0, loop_bb, t);
    }
    let next = b.add(j, one);
    b.add_phi_incoming(idx, loop_bb, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.branch(more, loop_bb, finish);
    b.switch_to_block(finish);
    let mut pos = r;
    for t in 0..GROUP as usize {
        let v = b.vec_extract_lane(results[t / 2], (t % 2) as u8);
        let mut m = FxHashMap::default();
        let next_row = b.add(pos, one);
        m.extend([
            (total, v),
            (output.result, hash),
            (row, pos),
            (row_end, next_row),
        ]);
        for &i in &consume {
            clone_inst_into(b.func_mut(), finish, i, &mut m);
        }
        hash = m[&update];
        pos = next_row;
    }
    b.add_phi_incoming(ri, finish, pos);
    b.add_phi_incoming(dest, finish, hash);
    let bound = b.const_int(I, rows - GROUP);
    let again = b.icmp(ICmpPred::Ult, pos, bound);
    b.branch(again, group, h);
    for (phi, v, last) in [(row, pos, row_end), (output.result, hash, update)] {
        let id = f.values[phi.index()].def as usize;
        let ops = f.push_operands(&[finish.raw(), v.raw(), tail.raw(), last.raw()]);
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    }
    Some(())
}

/// 3-block branchless variant where `cfg_simplify` already if-converted the
/// column-only weight diamond into `Or`/`Select` instructions inside `inner`.
pub(in crate::pipeline::fp_loops) fn run_flat(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let pre = lp.preheader?;
    let h = lp.header;
    let &[tail] = lp.latches.as_slice() else {
        return None;
    };
    let (row, zero, rows, out) = counter(f, h, pre, tail)?;
    let &[inner] = g.succs(h) else { return None };
    let (col, init, cols, latch) = counter(f, inner, h, inner)?;
    let blocks = [h, inner, tail];
    if rows < 16
        || cols < 32
        || latch != tail
        || lp.blocks.contains(&out)
        || blocks.iter().enumerate().any(|(n, b)| {
            blocks[..n].contains(b)
                || !lp.blocks.contains(b)
                || f.blocks[b.index()].region.is_valid()
                || f.blocks[b.index()].cold
        })
        || g.preds(h).len() != 2
        || g.preds(inner).len() != 2
        || g.preds(tail) != [inner]
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let col_next = incoming(f, def(f, col)?, inner)?;
    let inner_br = f.insts[f.blocks[inner.index()].last_inst.index()];
    let col_cmp = ValueId::new(f.inst_raw_operands(&inner_br)[0]);
    let external = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let mut scalar = Vec::new();
    let mut body = Vec::new();
    let mut consume = Vec::new();
    let mut domains = FxHashSet::default();
    domains.insert(col);
    let mut rows_only = FxHashSet::default();
    let mut input = None;
    let mut output = None;
    let mut fold = None;
    for bb in blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            let independent = |vars: &FxHashSet<ValueId>| {
                let mut ok = true;
                for_each_inst_value_use(f, &i, |v| ok &= vars.contains(&v) || external(v));
                ok
            };
            match i.op {
                Phi if i.result == row || i.result == col => (),
                Phi if bb == h && output.is_none() && f.value_type(i.result) == Some(I) => {
                    output = Some(i)
                }
                Phi if bb == inner && fold.is_none() && f.value_type(i.result) == Some(F) => {
                    fold = Some(i)
                }
                Load if bb == h && input.is_none() && i.aux == 0 => input = Some(i.result),
                Shl | PtrOffset | Add if bb == h => (),
                Jump if bb == h => (),
                Branch if bb == inner || bb == tail => (),
                Add | ICmp if bb == inner && (i.result == col_next || i.result == col_cmp) => (),
                SIToFP | UIToFP | FDiv | FMul | FAdd | FSub | And | Or | Xor | Shl | LShr
                | AShr | ICmp | Add | Sub | Mul | Select
                    if bb == inner && independent(&domains) =>
                {
                    domains.insert(i.result);
                    scalar.push(i);
                }
                FAdd | FSub | FMul | FDiv if bb == inner && f.value_type(i.result) == Some(F) => {
                    body.push(i);
                }
                FAdd | FDiv | FMul | FSub | Bitcast | Add | Mul | Sub | And | Or | Xor | LShr
                | AShr | ICmp
                    if bb == tail =>
                {
                    consume.push(i);
                }
                _ => return None,
            }
        }
    }
    let (input, output, fold) = (input?, output?, fold?);
    let (base, pos) = load(f, input)?;
    let initial = incoming(f, fold, h)?;
    let state = incoming(f, output, pre)?;
    let total = incoming(f, fold, inner)?;
    let update = incoming(f, output, tail)?;
    if pos != row
        || [base, zero, init, state, initial]
            .into_iter()
            .any(|v| !external(v))
        || body.is_empty()
        || body.len() > 16
        || scalar.is_empty()
        || scalar.len() > 20
        || consume.len() > 24
        || !body.iter().any(|i| i.result == total)
        || !consume.iter().any(|i| i.result == update)
    {
        return None;
    }
    domains.extend([fold.result, input]);
    for i in &body {
        let (x, y) = args(f, i.result, i.op)?;
        if [x, y]
            .iter()
            .any(|&v| !external(v) && !domains.contains(&v))
        {
            return None;
        }
        domains.insert(i.result);
    }
    let row_end = incoming(f, def(f, row)?, tail)?;
    rows_only.extend([total, output.result, row, row_end]);
    for i in &consume {
        let mut ok = true;
        for_each_inst_value_use(f, i, |v| ok &= external(v) || rows_only.contains(&v));
        if !ok {
            return None;
        }
        rows_only.insert(i.result);
    }
    emit_uniform(
        f,
        UniformPlan {
            pre,
            h,
            tail,
            row,
            zero,
            rows,
            col,
            init,
            cols,
            base,
            input,
            output,
            fold,
            initial,
            state,
            total,
            update,
            row_end,
            scalar,
            body,
            consume,
            diamond_weight: None,
        },
    )
}

pub(in crate::pipeline::fp_loops) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let pre = lp.preheader?;
    let h = lp.header;
    let &[tail] = lp.latches.as_slice() else {
        return None;
    };
    let (row, zero, rows, out) = counter(f, h, pre, tail)?;
    let &[inner] = g.succs(h) else { return None };
    let (c1, short, test) = condition(f, inner)?;
    let (c2, same, alt) = condition(f, test)?;
    let &[back] = g.succs(short) else { return None };
    let (col, init, cols, latch) = counter(f, inner, h, back)?;
    let blocks = [h, inner, test, short, alt, back, tail];
    if rows < 16
        || cols < 32
        || same != short
        || latch != tail
        || lp.blocks.contains(&out)
        || blocks.iter().enumerate().any(|(n, b)| {
            blocks[..n].contains(b)
                || !lp.blocks.contains(b)
                || f.blocks[b.index()].region.is_valid()
                || f.blocks[b.index()].cold
        })
        || g.preds(h).len() != 2
        || g.preds(inner).len() != 2
        || g.preds(test) != [inner]
        || g.preds(short).len() != 2
        || g.preds(alt) != [test]
        || g.succs(alt) != [back]
        || g.preds(back).len() != 2
        || g.preds(tail) != [back]
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let external = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let mut scalar = Vec::new();
    let mut body = Vec::new();
    let mut consume = Vec::new();
    let mut domains = FxHashSet::default();
    domains.insert(col);
    let mut rows_only = FxHashSet::default();
    let mut input = None;
    let mut output = None;
    let mut fold = None;
    let mut weight = None;
    for bb in blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            let independent = |vars: &FxHashSet<ValueId>| {
                let mut ok = true;
                for_each_inst_value_use(f, &i, |v| ok &= vars.contains(&v) || external(v));
                ok
            };
            match i.op {
                Phi if i.result == row || i.result == col => (),
                Phi if bb == h && output.is_none() && f.value_type(i.result) == Some(I) => {
                    output = Some(i)
                }
                Phi if bb == inner && fold.is_none() && f.value_type(i.result) == Some(F) => {
                    fold = Some(i)
                }
                Phi if bb == back && weight.is_none() && f.value_type(i.result) == Some(F) => {
                    weight = Some(i)
                }
                Load if bb == h && input.is_none() && i.aux == 0 => input = Some(i.result),
                Shl | PtrOffset | Add if bb == h => (),
                Branch if [inner, test, back, tail].contains(&bb) => (),
                Jump if [h, alt, short].contains(&bb) => (),
                Add | ICmp if bb == back => (),
                FAdd | FSub | FMul | FDiv if bb == back && f.value_type(i.result) == Some(F) => {
                    body.push(i);
                }
                SIToFP | UIToFP | FDiv | FMul | FAdd | FSub | And | ICmp | Add | Select
                    if (bb == inner
                        || ([test, alt].contains(&bb)
                            && matches!(i.op, And | ICmp | Add | Select)))
                        && independent(&domains) =>
                {
                    domains.insert(i.result);
                    scalar.push(i);
                }
                FAdd | FDiv | FMul | FSub | Bitcast | Add | Mul | Sub | And | Or | Xor | LShr
                | AShr | ICmp
                    if bb == tail =>
                {
                    consume.push(i);
                }
                _ => return None,
            }
        }
    }
    let (input, output, fold, weight) = (input?, output?, fold?, weight?);
    let (base, pos) = load(f, input)?;
    let initial = incoming(f, fold, h)?;
    let state = incoming(f, output, pre)?;
    let total = incoming(f, fold, back)?;
    let update = incoming(f, output, tail)?;
    let (a, bw) = (incoming(f, weight, short)?, incoming(f, weight, alt)?);
    if pos != row
        || [base, zero, init, state, initial]
            .into_iter()
            .any(|v| !external(v))
        || [c1, c2, a, bw]
            .into_iter()
            .any(|v| !external(v) && !domains.contains(&v))
        || body.is_empty()
        || body.len() > 16
        || scalar.len() > 16
        || consume.len() > 24
        || !body.iter().any(|i| i.result == total)
        || !consume.iter().any(|i| i.result == update)
    {
        return None;
    }
    domains.extend([fold.result, weight.result, input]);
    for i in &body {
        let (x, y) = args(f, i.result, i.op)?;
        if [x, y]
            .iter()
            .any(|&v| !external(v) && !domains.contains(&v))
        {
            return None;
        }
        domains.insert(i.result);
    }
    let row_end = incoming(f, def(f, row)?, tail)?;
    rows_only.extend([total, output.result, row, row_end]);
    for i in &consume {
        let mut ok = true;
        for_each_inst_value_use(f, i, |v| ok &= external(v) || rows_only.contains(&v));
        if !ok {
            return None;
        }
        rows_only.insert(i.result);
    }
    emit_uniform(
        f,
        UniformPlan {
            pre,
            h,
            tail,
            row,
            zero,
            rows,
            col,
            init,
            cols,
            base,
            input,
            output,
            fold,
            initial,
            state,
            total,
            update,
            row_end,
            scalar,
            body,
            consume,
            diamond_weight: Some((c1, c2, a, bw, weight.result)),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn flat_select_weight_batches_rows_with_exact_order() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("simpson_flat", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, inner, tail, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let slot = b.create_slot(16 * 8, 8);
        let base = b.addr_of_slot(slot);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let rows = b.const_int(I, 16);
        let cols = b.const_int(I, 33);
        let last_col = b.const_int(I, 32);
        let fzero = b.const_f64(0.0);
        let fone = b.const_f64(1.0);
        let ftwo = b.const_f64(2.0);
        let ffour = b.const_f64(4.0);
        let fden = b.const_f64(32.0);
        let eps = b.const_f64(0.01);
        for r in 0..16u128 {
            let off = b.const_int(I, r * 8);
            let p = b.ptr_offset(base, off);
            let v = b.const_f64((r as f64 + 0.5) / 16.0);
            b.store(p, v, 8);
        }
        b.jump(h);
        b.switch_to_block(h);
        let (r_id, r) = b.phi(I, &[(pre, zero)]);
        let (h_id, acc) = b.phi(I, &[(pre, zero)]);
        let off = b.binop(Opcode::Shl, InstFlags::NONE, r, three);
        let p = b.ptr_offset(base, off);
        let aj = b.load(p, F, 8);
        b.jump(inner);
        b.switch_to_block(inner);
        let (c_id, c) = b.phi(I, &[(h, zero)]);
        let (s_id, s) = b.phi(F, &[(h, fzero)]);
        let cn = b.add(c, one);
        let cf = b.cast(Opcode::SIToFP, c, F);
        let t = b.binop(Opcode::FDiv, InstFlags::NONE, cf, fden);
        let e0 = b.icmp(ICmpPred::Eq, c, zero);
        let en = b.icmp(ICmpPred::Eq, c, last_col);
        let edge = b.binop(Opcode::Or, InstFlags::NONE, e0, en);
        let bit = b.binop(Opcode::And, InstFlags::NONE, c, one);
        let odd = b.icmp(ICmpPred::Eq, bit, one);
        let w_mid = b.select(odd, ffour, ftwo);
        let w = b.select(edge, fone, w_mid);
        let d = b.binop(Opcode::FSub, InstFlags::NONE, t, aj);
        let d2 = b.binop(Opcode::FMul, InstFlags::NONE, d, d);
        let den = b.binop(Opcode::FAdd, InstFlags::NONE, eps, d2);
        let q = b.binop(Opcode::FDiv, InstFlags::NONE, w, den);
        let sn = b.binop(Opcode::FAdd, InstFlags::NONE, s, q);
        b.add_phi_incoming(c_id, inner, cn);
        b.add_phi_incoming(s_id, inner, sn);
        let more_c = b.icmp(ICmpPred::Slt, cn, cols);
        b.branch(more_c, inner, tail);
        b.switch_to_block(tail);
        let bits = b.cast(Opcode::Bitcast, sn, I);
        let acc_n = b.binop(Opcode::Xor, InstFlags::NONE, acc, bits);
        let rn = b.add(r, one);
        b.add_phi_incoming(r_id, tail, rn);
        b.add_phi_incoming(h_id, tail, acc_n);
        let more_r = b.icmp(ICmpPred::Slt, rn, rows);
        b.branch(more_r, h, exit);
        b.switch_to_block(exit);
        b.ret(&[acc_n]);
        b.finish();
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after =
            diff_check_pass(&m, &FpLoops, fid, &[], cfg, InterpConfig::default()).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert!(
            f.insts.iter().any(|i| f.value_type(i.result) == Some(V)),
            "flat 3-block uniform reduction should vectorize across rows"
        );
    }
}
