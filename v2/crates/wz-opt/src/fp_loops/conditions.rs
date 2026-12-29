//! Collapse integer sign tests and move independent operands out of
//! floating-point accumulator chains. Both transforms keep bitwise
//! semantics, including signed zero and NaN operand order.
use super::*;
use crate::passes::util::{const_int_of, value_use_counts};

fn fold(
    f: &mut Function,
    id: InstId,
    counts: &mut Option<Vec<u32>>,
    allow_wrapping_incr: bool,
) -> Option<()> {
    use Opcode::*;
    let op = f.insts[id.index()];
    if op.flags != InstFlags::NONE {
        return None;
    }
    if op.op == Select && f.value_type(op.result)? == TypeId::I64 {
        return super::extrema_chain::fold(f, id, allow_wrapping_incr);
    }
    let raw = f.inst_raw_operands(&op);
    let (new, aux, words) = match op.op {
        And | Or if f.value_type(op.result)? == TypeId::I1 => {
            let &[x, y] = raw else { return None };
            let (a, b) = (ValueId::new(x), ValueId::new(y));
            let (lhs, zero) = binary_args(f, a, ICmp)?;
            let (rhs, z) = binary_args(f, b, ICmp)?;
            let pred = ICmpPred::from_u16(def(f, a)?.aux)?;
            let ty = f.value_type(lhs)?;
            if !matches!(pred, ICmpPred::Slt | ICmpPred::Sge)
                || def(f, b)?.aux != pred as u16
                || f.value_type(rhs)? != ty
                || !matches!(ty, TypeId::I64 | TypeId::I32)
                || const_int_of(f, zero)?.0 != 0
                || const_int_of(f, z)?.0 != 0
            {
                return None;
            }
            let uses = counts.get_or_insert_with(|| value_use_counts(f));
            if uses[a.index()] != 1 || uses[b.index()] != 1 {
                return None;
            }
            // Negative iff the high bit is set. Nonnegative tests use
            // De Morgan's dual, allowing larger trees to fold bottom-up.
            let combine = if (op.op == And) == (pred == ICmpPred::Slt) {
                And
            } else {
                Or
            };
            let sign = before(f, id, combine, ty, &[lhs.raw(), rhs.raw()], 0);
            (ICmp, pred as u16, [sign.raw(), zero.raw()])
        }
        Select if f.value_type(op.result)? == TypeId::F64 => {
            let &[cond, x, y] = raw else { return None };
            let (a, b) = (ValueId::new(x), ValueId::new(y));
            let (acc, u) = binary_args(f, a, FMul)?;
            let (same, v) = binary_args(f, b, FMul)?;
            if acc != same
                || u == v
                || def(f, acc)?.op != Phi
                || incoming(f, def(f, acc)?, f.inst_links[id.index()].block)? != op.result
            {
                return None;
            }
            let uses = counts.get_or_insert_with(|| value_use_counts(f));
            if uses[a.index()] != 1 || uses[b.index()] != 1 {
                return None;
            }
            let factor = before(f, id, Select, TypeId::F64, &[cond, u.raw(), v.raw()], 0);
            (FMul, 0, [acc.raw(), factor.raw()])
        }
        _ => return None,
    };
    let ops = f.push_operands(&words);
    let i = &mut f.insts[id.index()];
    (i.op, i.aux, i.ops_start, i.ops_len) = (new, aux, ops.0, ops.1);
    Some(())
}

pub(super) fn run(f: &mut Function, blocks: &[BlockId], allow_wrapping_incr: bool) -> bool {
    let mut changed = false;
    let mut counts = None;
    for &bb in blocks {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        let term = f.blocks[bb.index()].last_inst;
        if term.is_valid()
            && let Some(old) = masked_in_bounds(f, term)
        {
            let yes = crate::passes::util::insert_const_int_before(f, term, TypeId::I1, 1);
            crate::passes::util::replace_use_in_inst(f, term, old, yes);
            changed = true;
        }
        let mut id = f.blocks[bb.index()].first_inst;
        while id.is_valid() {
            if matches!(
                f.insts[id.index()].op,
                Opcode::And | Opcode::Or | Opcode::Select
            ) {
                changed |= fold(f, id, &mut counts, allow_wrapping_incr).is_some();
            }
            id = f.inst_links[id.index()].next;
        }
    }
    changed
}

// Fold (a < 0 && b > 0) || (a > 0 && b < 0) into one exit test.
// Keep strict comparisons: a plain XOR sign test mishandles zero.
pub(super) fn opposite_signs(
    f: &mut Function,
    g: &crate::analysis::CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    opposite_signs_4blk(f, g, lp).or_else(|| opposite_signs_and(f, g, lp))
}

fn emit_opposite_signs(
    f: &mut Function,
    [pre, h, hit, miss]: [BlockId; 4],
    x: ValueId,
    positive: ValueId,
    negative: ValueId,
) -> Option<()> {
    use Opcode::*;
    let term = f.blocks[h.index()].last_inst;
    // For positive y, test x < 0. For negative y, !x < -1 is
    // equivalent to x > 0, even at MIN. With y == 0 no signed
    // value can be less than MIN. Only the xor and compare vary.
    let end = f.blocks[pre.index()].last_inst;
    let i = TypeId::I64;
    let min = crate::passes::util::insert_const_int_before(f, end, i, 1 << 63);
    let mask = before(f, end, SExt, i, &[negative.raw()], 0);
    let active = before(f, end, Or, TypeId::I1, &[positive.raw(), negative.raw()], 0);
    let cutoff = before(f, end, Select, i, &[active.raw(), mask.raw(), min.raw()], 0);
    let flipped = before(f, term, Xor, i, &[x.raw(), mask.raw()], 0);
    let take = before(
        f,
        term,
        ICmp,
        TypeId::I1,
        &[flipped.raw(), cutoff.raw()],
        ICmpPred::Slt as u16,
    );
    let args = f.push_operands(&[take.raw(), hit.raw(), miss.raw()]);
    (
        f.insts[term.index()].ops_start,
        f.insts[term.index()].ops_len,
    ) = args;
    f.recompute_cfg();
    crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(f);
    Some(())
}

/// 2-block `And`-flattened variant produced after `cfg_simplify/triangle`:
/// `h: br ((x < 0) & (y > 0)), hit, r`
/// `r: br ((x > 0) & (y < 0)), hit, miss`
fn opposite_signs_and(
    f: &mut Function,
    g: &crate::analysis::CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let term_h = f.insts[f.blocks[h.index()].last_inst.index()];
    if term_h.op != Branch {
        return None;
    }
    let &[c1, hit_raw, r_raw] = f.inst_raw_operands(&term_h) else {
        return None;
    };
    let (hit, r) = (BlockId::new(hit_raw), BlockId::new(r_raw));
    if !lp.blocks.contains(&r)
        || lp.blocks.contains(&hit)
        || g.preds(r) != [h]
        || f.block_insts(r).count() != 3
    {
        return None;
    }
    let term_r = f.insts[f.blocks[r.index()].last_inst.index()];
    if term_r.op != Branch {
        return None;
    }
    let &[c2, hit2_raw, miss_raw] = f.inst_raw_operands(&term_r) else {
        return None;
    };
    let miss = BlockId::new(miss_raw);
    if hit2_raw != hit_raw
        || hit == miss
        || !lp.blocks.contains(&miss)
        || [hit, miss]
            .iter()
            .any(|b| f.insts[f.blocks[b.index()].first_inst.index()].op == Phi)
        || [pre, h, r, hit, miss]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let cmp_zero = |v: ValueId, pred: ICmpPred| -> Option<ValueId> {
        let i = def(f, v)?;
        if i.op != ICmp || i.flags != InstFlags::NONE || i.aux != pred as u16 {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&i) else {
            return None;
        };
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        (const_int_of(f, b)? == (0, 64) && f.value_type(a) == Some(TypeId::I64)).then_some(a)
    };
    let split_and = |and_v: ValueId, p1: ICmpPred, p2: ICmpPred| -> Option<(ValueId, ValueId, ValueId, ValueId)> {
        let (a, b) = binary_args(f, and_v, And)?;
        if let (Some(x), Some(y)) = (cmp_zero(a, p1), cmp_zero(b, p2)) {
            Some((a, x, b, y))
        } else if let (Some(x), Some(y)) = (cmp_zero(b, p1), cmp_zero(a, p2)) {
            Some((b, x, a, y))
        } else {
            None
        }
    };
    let (_, x, positive, y) = split_and(ValueId::new(c1), ICmpPred::Slt, ICmpPred::Sgt)?;
    let (gt, x2, negative, y2) = split_and(ValueId::new(c2), ICmpPred::Sgt, ICmpPred::Slt)?;
    if x != x2
        || y != y2
        || f.inst_links[f.value_meta(gt)?.def as usize].block != r
        || f.inst_links[f.value_meta(ValueId::new(c2))?.def as usize].block != r
        || [positive, negative]
            .iter()
            .any(|&v| f.inst_links[f.value_meta(v).unwrap().def as usize].block != pre)
    {
        return None;
    }
    let uses = value_use_counts(f);
    if uses[gt.index()] != 1 || uses[ValueId::new(c2).index()] != 1 {
        return None;
    }
    emit_opposite_signs(f, [pre, h, hit, miss], x, positive, negative)
}

fn opposite_signs_4blk(
    f: &mut Function,
    g: &crate::analysis::CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use super::sparse_store::branch;
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let (x, zero, l, r) = branch(f, h, ICmpPred::Slt)?;
    let (y, z, hit, next) = branch(f, l, ICmpPred::Sgt)?;
    let (x2, z2, t, miss) = branch(f, r, ICmpPred::Sgt)?;
    let (y2, z3, ok, other) = branch(f, t, ICmpPred::Slt)?;
    if x != x2
        || y != y2
        || z != zero
        || z2 != zero
        || z3 != zero
        || next != r
        || ok != hit
        || other != miss
        || hit == miss
        || f.value_type(x) != Some(TypeId::I64)
        || const_int_of(f, zero)? != (0, 64)
        || ![l, r, t, miss].iter().all(|b| lp.blocks.contains(b))
        || lp.blocks.contains(&hit)
        || g.preds(l) != [h]
        || g.preds(t) != [r]
        || g.preds(r).len() != 2
        || f.block_insts(l).count() != 1
        || f.block_insts(t).count() != 1
        || f.block_insts(r).count() != 2
        || f.insts[f.blocks[r.index()].first_inst.index()].op != ICmp
        || [hit, miss]
            .iter()
            .any(|b| f.insts[f.blocks[b.index()].first_inst.index()].op == Phi)
        || [h, l, r, t, hit, miss]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let cond = |bb: BlockId| {
        ValueId::new(f.inst_raw_operands(&f.insts[f.blocks[bb.index()].last_inst.index()])[0])
    };
    let (positive, gt, negative) = (cond(l), cond(r), cond(t));
    if f.inst_links[f.value_meta(gt)?.def as usize].block != r
        || [positive, negative]
            .iter()
            .any(|&v| f.inst_links[f.value_meta(v).unwrap().def as usize].block != pre)
        || value_use_counts(f)[gt.index()] != 1
    {
        return None;
    }
    emit_opposite_signs(f, [pre, h, hit, miss], x, positive, negative)
}

// Handle scaled table lookups exposed by the late signed remainder
// transform. A bound is valid only if each arithmetic step fits in u64.
fn upper_bound(f: &Function, v: ValueId, depth: u8) -> Option<u64> {
    use Opcode::*;
    if let Some((k, 64)) = const_int_of(f, v) {
        return Some(k as u64);
    }
    let depth = depth.checked_sub(1)?;
    let op = def(f, v)?.op;
    if !matches!(op, And | Mul | Add | Shl) {
        return None;
    }
    let (x, y) = binary_args(f, v, op)?;
    let bound = |v| upper_bound(f, v, depth);
    match op {
        And => [x, y]
            .into_iter()
            .filter_map(|v| match const_int_of(f, v) {
                Some((k, 64)) => Some(k as u64),
                _ => None,
            })
            .min(),
        Add => bound(x)?.checked_add(bound(y)?),
        Mul => bound(x)?.checked_mul(bound(y)?),
        Shl => bound(x)?.checked_mul(1u64.checked_shl(bound(y)?.try_into().ok()?)?),
        _ => None,
    }
}

fn masked_in_bounds(f: &Function, id: InstId) -> Option<ValueId> {
    let br = f.insts[id.index()];
    if br.op != Opcode::Branch {
        return None;
    }
    let &[c, _, _] = f.inst_raw_operands(&br) else {
        return None;
    };
    let cond = ValueId::new(c);
    let (index, len) = binary_args(f, cond, Opcode::ICmp)?;
    let (limit, 64) = const_int_of(f, len)? else {
        return None;
    };
    (def(f, cond)?.aux == ICmpPred::Ult as u16 && (upper_bound(f, index, 3)? as u128) < limit)
        .then_some(cond)
}
