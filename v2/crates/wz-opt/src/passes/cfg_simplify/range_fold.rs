//! Dominated constant-range `ICmp` folding and singleton constant substitution
//! across non-critical `Branch` edges (including `value_range`-bounded boolean
//! `Trunc`/`And` guards, `ZExt` widening, and non-wrapping `Trunc`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstId, Opcode, TypeId, ValueFlags, ValueId, ValueRange,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_before, operand_pool_span, replace_use_in_inst,
};

use super::range_prove::trailing_zero_bits;
use super::{
    eval_range_icmp_const, icmp_implies, invert_pred, range_from_icmp_const, swap_pred,
};

fn extract_rel_icmp(func: &Function, inst: &Inst) -> Option<(ValueId, ValueId, ICmpPred)> {
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    if lhs == rhs || const_int_of(func, lhs).is_some() || const_int_of(func, rhs).is_some() {
        return None;
    }
    let ty = func.value_type(lhs)?;
    if ty != func.value_type(rhs)? || (ty.int_bits().is_none() && ty != TypeId::PTR) {
        return None;
    }
    if lhs.raw() <= rhs.raw() {
        Some((lhs, rhs, pred))
    } else {
        Some((rhs, lhs, swap_pred(pred)))
    }
}

fn extract_branch_rel_icmp(
    func: &Function,
    mut cond: ValueId,
) -> Option<(ValueId, ValueId, ICmpPred)> {
    let mut negated = false;
    for _ in 0..2 {
        let meta = func.value_meta(cond)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        if inst.op == Opcode::Not {
            let ops = func.inst_raw_operands(inst);
            if ops.len() != 1 {
                return None;
            }
            cond = ValueId::new(ops[0]);
            negated = !negated;
            continue;
        }
        let (a, b, mut pred) = extract_rel_icmp(func, inst)?;
        if negated {
            pred = invert_pred(pred);
        }
        return Some((a, b, pred));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn is_valid_01_inc(
    func: &Function,
    dom: &DomTree,
    facts: &FxHashMap<ValueId, Vec<(BlockId, ValueRange)>>,
    guards: &[BlockId],
    phi_val: ValueId,
    pred_bb: BlockId,
    inc_v: ValueId,
    depth: u8,
) -> bool {
    if inc_v == phi_val || const_int_of(func, inc_v).is_some_and(|(k, _)| k <= 1) {
        return true;
    }
    if is_add_one_of(func, inc_v, phi_val)
        && (guards.iter().any(|&gbb| dom.dominates(gbb, pred_bb))
            || compute_dom_range(func, dom, facts, phi_val, pred_bb)
                .is_some_and(|(vr, _)| vr.hi == 0))
    {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(meta) = func.value_meta(inc_v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::Phi => {
            let (s, l) = operand_pool_span(func, inst);
            if l < 2 {
                return false;
            }
            let entry_bb = BlockId::new(0);
            let mut saw_any = false;
            let mut j = 0;
            while j + 1 < l {
                let p = BlockId::new(func.operand_pool[s + j]);
                let v = ValueId::new(func.operand_pool[s + j + 1]);
                j += 2;
                if !dom.dominates(entry_bb, p) || v == inc_v {
                    continue;
                }
                saw_any = true;
                if !is_valid_01_inc(func, dom, facts, guards, phi_val, p, v, depth - 1) {
                    return false;
                }
            }
            saw_any
        }
        Opcode::Select => {
            let ops = func.inst_raw_operands(inst);
            ops.len() >= 3
                && is_valid_01_inc(
                    func,
                    dom,
                    facts,
                    guards,
                    phi_val,
                    pred_bb,
                    ValueId::new(ops[1]),
                    depth - 1,
                )
                && is_valid_01_inc(
                    func,
                    dom,
                    facts,
                    guards,
                    phi_val,
                    pred_bb,
                    ValueId::new(ops[2]),
                    depth - 1,
                )
        }
        _ => false,
    }
}

fn is_add_one_of(func: &Function, v: ValueId, base: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == base && const_int_of(func, b).is_some_and(|(k, _)| k == 1))
        || (b == base && const_int_of(func, a).is_some_and(|(k, _)| k == 1))
}

fn extract_const_icmp(func: &Function, inst: &Inst) -> Option<(ValueId, ICmpPred, u128, u8)> {
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let _ = func.value_type(lhs)?.int_bits()?;
    match (const_int_of(func, lhs), const_int_of(func, rhs)) {
        (None, Some((c, w))) => Some((lhs, pred, c, w)),
        (Some((c, w)), None) => Some((rhs, swap_pred(pred), c, w)),
        _ => None,
    }
}

fn extract_branch_const_icmp(
    func: &Function,
    mut cond: ValueId,
) -> Option<(ValueId, ICmpPred, u128, u8)> {
    let mut negated = false;
    for _ in 0..2 {
        let meta = func.value_meta(cond)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        if inst.op == Opcode::Not {
            let ops = func.inst_raw_operands(inst);
            if ops.len() != 1 {
                return None;
            }
            cond = ValueId::new(ops[0]);
            negated = !negated;
            continue;
        }
        let (val, mut pred, c, w) = extract_const_icmp(func, inst)?;
        if negated {
            pred = invert_pred(pred);
        }
        return Some((val, pred, c, w));
    }
    None
}

fn extract_branch_bool_range(func: &Function, mut cond: ValueId) -> Option<(ValueId, bool)> {
    let mut negated = false;
    for _ in 0..2 {
        let meta = func.value_meta(cond)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Not if ops.len() == 1 => {
                cond = ValueId::new(ops[0]);
                negated = !negated;
            }
            Opcode::Xor if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
                    cond = a;
                    negated = !negated;
                } else if const_int_of(func, a).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
                    cond = b;
                    negated = !negated;
                } else {
                    return None;
                }
            }
            Opcode::Trunc if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
                let src = ValueId::new(ops[0]);
                if func.value_range(src).is_some_and(|vr| vr.hi <= 1) {
                    return Some((src, !negated));
                }
                return None;
            }
            Opcode::ICmp if ops.len() >= 2 => {
                let pred = ICmpPred::from_u16(inst.aux)?;
                if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                    return None;
                }
                let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (masked, c) = match (const_int_of(func, lhs), const_int_of(func, rhs)) {
                    (None, Some((k, _))) if k <= 1 => (lhs, k),
                    (Some((k, _)), None) if k <= 1 => (rhs, k),
                    _ => return None,
                };
                let mmeta = func.value_meta(masked)?;
                if mmeta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let minst = func.insts.get(mmeta.def as usize)?;
                if minst.op != Opcode::And {
                    return None;
                }
                let mops = func.inst_raw_operands(minst);
                if mops.len() < 2 {
                    return None;
                }
                let (ma, mb) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
                let src = if const_int_of(func, mb).is_some_and(|(k, _)| k == 1) {
                    ma
                } else if const_int_of(func, ma).is_some_and(|(k, _)| k == 1) {
                    mb
                } else {
                    return None;
                };
                if func.value_range(src).is_some_and(|vr| vr.hi <= 1) {
                    let true_is_one = (pred == ICmpPred::Ne) ^ (c == 1) ^ negated;
                    return Some((src, true_is_one));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn is_direct_bool_value(func: &Function, v: ValueId) -> bool {
    if func.value_type(v) != Some(TypeId::I1) || const_int_of(func, v).is_some() {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    func.insts
        .get(meta.def as usize)
        .is_some_and(|i| i.op == Opcode::Load)
}

fn unwrap_zext_src(func: &Function, v: ValueId) -> Option<(ValueId, u8)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ZExt {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(inst).first()?);
    let src_bits = func.value_type(src)?.int_bits()?;
    Some((src, src_bits))
}

fn unwrap_trunc_src(func: &Function, v: ValueId) -> Option<(ValueId, u8)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::Trunc {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(inst).first()?);
    let src_bits = func.value_type(src)?.int_bits()?;
    Some((src, src_bits))
}

fn unwrap_add_or_const(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, u128, bool)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if !matches!(inst.op, Opcode::Add | Opcode::Or) {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let (base, c) = if let Some((k, kw)) = const_int_of(func, b)
        && kw == w
        && k > 0
        && k <= 64
    {
        (a, k)
    } else if let Some((k, kw)) = const_int_of(func, a)
        && kw == w
        && k > 0
        && k <= 64
    {
        (b, k)
    } else {
        return None;
    };
    if inst.op == Opcode::Or {
        let tz = trailing_zero_bits(func, base, w);
        if tz == 0 || tz >= 64 || c >= (1u128 << tz) {
            return None;
        }
    }
    Some((base, c, inst.op == Opcode::Or))
}

fn compute_dom_range(
    func: &Function,
    dom: &DomTree,
    facts: &FxHashMap<ValueId, Vec<(BlockId, ValueRange)>>,
    val: ValueId,
    bb: BlockId,
) -> Option<(ValueRange, BlockId)> {
    compute_dom_range_depth(func, dom, facts, val, bb, 0)
}

fn compute_dom_range_depth(
    func: &Function,
    dom: &DomTree,
    facts: &FxHashMap<ValueId, Vec<(BlockId, ValueRange)>>,
    val: ValueId,
    bb: BlockId,
    depth: u8,
) -> Option<(ValueRange, BlockId)> {
    let bits = func.value_type(val)?.int_bits()?;
    let max_val = if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let mut lo = 0u128;
    let mut hi = max_val;
    let mut deepest: Option<BlockId> = None;

    if let Some(vr) = func.value_range(val) {
        lo = lo.max(vr.lo);
        hi = hi.min(vr.hi);
    }
    if let Some(entries) = facts.get(&val) {
        for &(gbb, vr) in entries {
            if dom.dominates(gbb, bb) {
                lo = lo.max(vr.lo);
                hi = hi.min(vr.hi);
                if deepest.is_none_or(|cur| dom.dominates(cur, gbb)) {
                    deepest = Some(gbb);
                }
            }
        }
    }
    if depth < 4
        && let Some((base, c, _)) = unwrap_add_or_const(func, val, bits)
        && let Some((bvr, gbb)) = compute_dom_range_depth(func, dom, facts, base, bb, depth + 1)
        && bvr.hi <= max_val.saturating_sub(c)
    {
        lo = lo.max(bvr.lo + c);
        hi = hi.min(bvr.hi + c);
        if deepest.is_none_or(|cur| dom.dominates(cur, gbb)) {
            deepest = Some(gbb);
        }
    }
    if let Some((inner, inner_bits)) = unwrap_zext_src(func, val) {
        let inner_max = if inner_bits == 128 {
            u128::MAX
        } else {
            (1u128 << inner_bits) - 1
        };
        hi = hi.min(inner_max);
        if let Some(vr) = func.value_range(inner) {
            lo = lo.max(vr.lo);
            hi = hi.min(vr.hi);
        }
        if let Some(entries) = facts.get(&inner) {
            for &(gbb, vr) in entries {
                if dom.dominates(gbb, bb) {
                    lo = lo.max(vr.lo);
                    hi = hi.min(vr.hi);
                    if deepest.is_none_or(|cur| dom.dominates(cur, gbb)) {
                        deepest = Some(gbb);
                    }
                }
            }
        }
    } else if let Some((inner, inner_bits)) = unwrap_trunc_src(func, val) {
        let inner_max = if inner_bits == 128 {
            u128::MAX
        } else {
            (1u128 << inner_bits) - 1
        };
        let mut ilo = 0u128;
        let mut ihi = inner_max;
        let mut ideep = deepest;
        if let Some(vr) = func.value_range(inner) {
            ilo = ilo.max(vr.lo);
            ihi = ihi.min(vr.hi);
        }
        if let Some(entries) = facts.get(&inner) {
            for &(gbb, vr) in entries {
                if dom.dominates(gbb, bb) {
                    ilo = ilo.max(vr.lo);
                    ihi = ihi.min(vr.hi);
                    if ideep.is_none_or(|cur| dom.dominates(cur, gbb)) {
                        ideep = Some(gbb);
                    }
                }
            }
        }
        // Only propagate through `Trunc` when `inner`'s range never wraps `max_val`.
        if ilo <= ihi && ihi <= max_val {
            lo = lo.max(ilo);
            hi = hi.min(ihi);
            deepest = ideep;
        }
    }

    if let Some(gbb) = deepest
        && lo <= hi
    {
        let tz = trailing_zero_bits(func, val, bits);
        if tz > 0 && tz < bits {
            let mask = (1u128 << tz) - 1;
            hi &= !mask;
            if let Some(rounded_lo) = lo.checked_add(mask) {
                let aligned_lo = rounded_lo & !mask;
                if aligned_lo <= hi {
                    lo = aligned_lo;
                }
            }
        }
        if lo <= hi {
            Some((ValueRange::new(lo, hi), gbb))
        } else {
            None
        }
    } else {
        None
    }
}

/// `(K - phi) & mask` is zero when every incoming value is in `[0, K]`
/// and the lowest bit selected by mask is worth more than K.
fn masked_sub_is_zero(
    func: &Function,
    dom: &DomTree,
    facts: &FxHashMap<ValueId, Vec<(BlockId, ValueRange)>>,
    upper: &mut FxHashMap<ValueId, Option<u128>>,
    inst: &Inst,
) -> bool {
    let Some(ty) = func.value_type(inst.result) else { return false };
    let Some(width) = ty.int_bits() else { return false };
    let constant = |v| const_int_of(func, v).filter(|&(_, w)| w == width).map(|(c, _)| c);
    let operands = |v, op| {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != ty {
            return None;
        }
        let def = func.insts.get(meta.def as usize)?;
        (def.op == op && def.result == v && def.flags == wz_ir::InstFlags::NONE).then(|| func.inst_raw_operands(def))
    };
    let &[a, b] = func.inst_raw_operands(inst) else { return false };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let (diff, mask) = if let Some(mask) = constant(b) {
        (a, mask)
    } else if let Some(mask) = constant(a) {
        (b, mask)
    } else {
        return false;
    };
    let Some(&[lhs, rhs]) = operands(diff, Opcode::Sub) else { return false };
    let Some(k) = constant(ValueId::new(lhs)) else { return false };
    if k >= mask.isolate_lowest_one() {
        return false;
    }
    let Some(inputs) = operands(ValueId::new(rhs), Opcode::Phi) else { return false };
    // Check the incoming value at its predecessor. A guard on a different
    // arm of the join cannot rule out unsigned wrap on this one.
    let (pairs, rest) = inputs.as_chunks::<2>();
    if pairs.is_empty() || !rest.is_empty() {
        return false;
    }
    // Multiple masks and subtractions can share this Phi. Cache its maximum,
    // not the outcome of comparing that maximum with a particular K.
    let bound = *upper.entry(ValueId::new(rhs)).or_insert_with(|| {
        pairs.iter().try_fold(0u128, |hi, pair| {
            let pred = BlockId::new(pair[0]);
            let v = ValueId::new(pair[1]);
            (func.value_type(v)? == ty).then_some(())?;
            let edge = constant(v).or_else(|| {
                facts.get(&v)?.iter()
                    .filter(|&&(bb, _)| bb != BlockId::new(0) && dom.dominates(bb, pred))
                    .map(|&(_, range)| range.hi).min()
            })?;
            Some(hi.max(edge))
        })
    });
    bound.is_some_and(|hi| hi <= k)
}

/// Propagates constant unsigned range bounds from non-critical `Branch` edges (both `true_bb`
/// and `false_bb`, intersecting multiple dominating guards and `func.value_ranges`, and
/// following `ZExt`/non-wrapping `Trunc`), folds dominated `ICmp(x, K)` comparisons whose
/// outcome is proven constant, and substitutes dominated singleton `[C, C]` integer uses with
/// `ConstInt(ty, C)` (shrinking live ranges across calls, e.g. `RestoreOnPending::drop`).
pub(in crate::passes::cfg_simplify) fn fold_dominated_const_range_icmps(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    merged_blocks: &mut bool,
) -> bool {
    let has_guard_br = (0..func.blocks.len()).any(|bi| {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            return false;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 || ops[1] == ops[2] {
            return false;
        }
        let cond = ValueId::new(ops[0]);
        extract_branch_const_icmp(func, cond).is_some()
            || extract_branch_rel_icmp(func, cond).is_some()
            || extract_branch_bool_range(func, cond).is_some()
            || is_direct_bool_value(func, cond)
    });
    if !has_guard_br {
        let mut early = super::range_prove::prove_dominated_unsigned_relations(
            func, shared_cfg, shared_dom,
        );
        early |= super::byte_cmp_fold::fold_word_byte_cmps(func, shared_cfg, shared_dom, merged_blocks);
        return early;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut facts: FxHashMap<ValueId, Vec<(BlockId, ValueRange)>> = FxHashMap::default();
    let mut rel_facts: FxHashMap<(ValueId, ValueId), Vec<(BlockId, ICmpPred)>> =
        FxHashMap::default();
    let mut ne_one_guards: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let push_clamped_zext = |func: &Function,
                             facts: &mut FxHashMap<ValueId, Vec<(BlockId, ValueRange)>>,
                             val: ValueId,
                             succ: BlockId,
                             vr: ValueRange| {
        if let Some((inner, ibits)) = unwrap_zext_src(func, val) {
            let imax = if ibits == 128 {
                u128::MAX
            } else {
                (1u128 << ibits) - 1
            };
            let lo = vr.lo;
            let hi = vr.hi.min(imax);
            if lo <= hi && (lo > 0 || hi < imax) {
                facts
                    .entry(inner)
                    .or_default()
                    .push((succ, ValueRange::new(lo, hi)));
            }
        }
    };

    for &pred_bb in cfg.rpo() {
        let last = func.blocks[pred_bb.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 || ops[1] == ops[2] {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let true_bb = BlockId::new(ops[1]);
        let false_bb = BlockId::new(ops[2]);
        let true_dom = cfg.preds(true_bb) == [pred_bb];
        let false_dom = cfg.preds(false_bb) == [pred_bb];
        if !true_dom && !false_dom {
            continue;
        }

        if let Some((val, pred, c, w)) = extract_branch_const_icmp(func, cond) {
            if true_dom {
                if let Some(vr) = range_from_icmp_const(pred, c, u32::from(w)) {
                    facts.entry(val).or_default().push((true_bb, vr));
                    push_clamped_zext(func, &mut facts, val, true_bb, vr);
                }
                if pred == ICmpPred::Ne && c == 1 {
                    ne_one_guards.entry(val).or_default().push(true_bb);
                }
            }
            if false_dom {
                let inv = invert_pred(pred);
                if let Some(vr) = range_from_icmp_const(inv, c, u32::from(w)) {
                    facts.entry(val).or_default().push((false_bb, vr));
                    push_clamped_zext(func, &mut facts, val, false_bb, vr);
                }
                if inv == ICmpPred::Ne && c == 1 {
                    ne_one_guards.entry(val).or_default().push(false_bb);
                }
            }
        } else if let Some((a, b, pred)) = extract_branch_rel_icmp(func, cond) {
            if true_dom {
                rel_facts.entry((a, b)).or_default().push((true_bb, pred));
            }
            if false_dom {
                rel_facts
                    .entry((a, b))
                    .or_default()
                    .push((false_bb, invert_pred(pred)));
            }
        } else if let Some((val, true_is_one)) = extract_branch_bool_range(func, cond) {
            let (tv, fv) = if true_is_one { (1u128, 0u128) } else { (0u128, 1u128) };
            if true_dom {
                facts
                    .entry(val)
                    .or_default()
                    .push((true_bb, ValueRange::new(tv, tv)));
            }
            if false_dom {
                facts
                    .entry(val)
                    .or_default()
                    .push((false_bb, ValueRange::new(fv, fv)));
            }
        }
        if is_direct_bool_value(func, cond) {
            if true_dom {
                facts
                    .entry(cond)
                    .or_default()
                    .push((true_bb, ValueRange::new(1, 1)));
            }
            if false_dom {
                facts
                    .entry(cond)
                    .or_default()
                    .push((false_bb, ValueRange::new(0, 0)));
            }
        }
    }
    if facts.is_empty() && rel_facts.is_empty() && ne_one_guards.is_empty() {
        let mut early = super::range_prove::prove_dominated_unsigned_relations(
            func, shared_cfg, shared_dom,
        );
        early |= super::byte_cmp_fold::fold_word_byte_cmps(func, shared_cfg, shared_dom, merged_blocks);
        return early;
    }

    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let entry_bb = BlockId::new(0);

    // Induction for 0/1 bounded monotonic counters (e.g. `Chain<[T; 1]>` in `http::incremental`):
    // if a `Phi` starts at `<= 1`, only copies itself or increments by `+1` along edges dominated
    // by `phi != 1` (or `phi == 0`), then `phi` stays in `[0, 1]` everywhere, so every `phi != 1`
    // guard narrows `phi` to singleton `[0, 0]`.
    for (val, guards) in &ne_one_guards {
        let Some(meta) = func.value_meta(*val) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM)
            || func.value_type(*val).and_then(TypeId::int_bits).is_none_or(|b| b < 2)
        {
            continue;
        }
        let Some(phi_inst) = func.insts.get(meta.def as usize) else {
            continue;
        };
        if phi_inst.op != Opcode::Phi {
            continue;
        }
        let (start, len) = operand_pool_span(func, phi_inst);
        if len < 2 {
            continue;
        }
        let mut ok = true;
        let mut saw_const = false;
        let mut i = 0;
        while i + 1 < len {
            let pred_bb = BlockId::new(func.operand_pool[start + i]);
            let inc_v = ValueId::new(func.operand_pool[start + i + 1]);
            i += 2;
            if !dom.dominates(entry_bb, pred_bb) {
                continue;
            }
            if inc_v == *val {
                continue;
            }
            if const_int_of(func, inc_v).is_some_and(|(k, _)| k <= 1) {
                saw_const = true;
                continue;
            }
            if is_valid_01_inc(func, dom, &facts, guards, *val, pred_bb, inc_v, 2) {
                continue;
            }
            ok = false;
            break;
        }
        if ok && saw_const {
            let entry = facts.entry(*val).or_default();
            for &gbb in guards {
                entry.push((gbb, ValueRange::new(0, 0)));
            }
        }
    }

    let mut to_fold: Vec<(InstId, ValueId, bool)> = Vec::new();
    let mut folded_set: FxHashSet<InstId> = FxHashSet::default();
    let mut upper = FxHashMap::default();
    let mut singleton_inst_edits: Vec<(InstId, ValueId, BlockId, TypeId, u128)> = Vec::new();
    let mut singleton_phi_edits: Vec<(usize, BlockId, TypeId, u128)> = Vec::new();

    let has_fact_for = |func: &Function, v: ValueId| -> bool {
        facts.contains_key(&v)
            || unwrap_zext_src(func, v).is_some_and(|(inner, _)| facts.contains_key(&inner))
            || unwrap_trunc_src(func, v).is_some_and(|(inner, _)| facts.contains_key(&inner))
            || func
                .value_type(v)
                .and_then(TypeId::int_bits)
                .and_then(|w| unwrap_add_or_const(func, v, w))
                .is_some_and(|(base, _, _)| facts.contains_key(&base))
    };

    let eval_cmp = |val, pred, c, w: u8, bb| {
        if has_fact_for(func, val)
            && let Some((vr, _)) = compute_dom_range(func, dom, &facts, val, bb)
            && let Some(result) = eval_range_icmp_const(vr, pred, c, u32::from(w))
        {
            return Some(result);
        }

        let meta = func.value_meta(val)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let shift = func.insts.get(meta.def as usize)?;
        if shift.op != Opcode::LShr || shift.flags != wz_ir::InstFlags::NONE || shift.result != val {
            return None;
        }
        let &[base, count] = func.inst_raw_operands(shift) else { return None };
        let (k, _) = const_int_of(func, ValueId::new(count))?;
        if k == 0 || k >= u128::from(w) || func.value_type(ValueId::new(base))?.int_bits()? != w {
            return None;
        }

        // Only the guarded value and its zero extension are known defined here.
        // Recursing through an add.nsw could hide signed overflow.
        let guarded = |v| {
            facts.get(&v)?.iter().find_map(|&(edge, vr)| {
                if edge == entry_bb || !dom.dominates(edge, bb) {
                    return None;
                }
                let shifted = ValueRange::new(vr.lo >> k, vr.hi >> k);
                eval_range_icmp_const(shifted, pred, c, u32::from(w))
            })
        };
        let base = ValueId::new(base);
        guarded(base).or_else(|| guarded(unwrap_zext_src(func, base)?.0))
    };

    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::ICmp && inst.result.is_valid() {
                if let Some((val, pred, c, w)) = extract_const_icmp(func, &inst)
                    && let Some(bval) = eval_cmp(val, pred, c, w, bb)
                {
                    to_fold.push((iid, inst.result, bval));
                    folded_set.insert(iid);
                    continue;
                }
                if !rel_facts.is_empty()
                    && let Some((a, b, pred)) = extract_rel_icmp(func, &inst)
                    && let Some(entries) = rel_facts.get(&(a, b))
                    && let Some(bval) = entries.iter().find_map(|&(gbb, assumed)| {
                        dom.dominates(gbb, bb)
                            .then(|| icmp_implies(assumed, pred))
                            .flatten()
                    })
                {
                    to_fold.push((iid, inst.result, bval));
                    folded_set.insert(iid);
                    continue;
                }
            }
            if inst.op == Opcode::And && inst.result.is_valid()
                && masked_sub_is_zero(func, dom, &facts, &mut upper, &inst)
            {
                to_fold.push((iid, inst.result, false));
                folded_set.insert(iid);
                continue;
            }
            if inst.op == Opcode::Phi {
                let (start, len) = operand_pool_span(func, &inst);
                let mut i = 0;
                while i + 1 < len {
                    let pred_bb = BlockId::new(func.operand_pool[start + i]);
                    let inc_v = ValueId::new(func.operand_pool[start + i + 1]);
                    if dom.dominates(entry_bb, pred_bb)
                        && const_int_of(func, inc_v).is_none()
                        && has_fact_for(func, inc_v)
                        && let Some(ty) = func.value_type(inc_v)
                        && ty.int_bits().is_some()
                        && let Some((vr, gbb)) = compute_dom_range(func, dom, &facts, inc_v, pred_bb)
                        && vr.lo == vr.hi
                    {
                        singleton_phi_edits.push((start + i + 1, gbb, ty, vr.lo));
                    }
                    i += 2;
                }
                continue;
            }
            if matches!(inst.op, Opcode::InlineAsm | Opcode::InlineAsmBr) {
                continue;
            }
            let mut seen_v: Option<ValueId> = None;
            for_each_inst_value_use(func, &inst, |v| {
                if seen_v == Some(v) || const_int_of(func, v).is_some() || !has_fact_for(func, v) {
                    return;
                }
                if let Some(ty) = func.value_type(v)
                    && ty.int_bits().is_some()
                    && let Some((vr, gbb)) = compute_dom_range(func, dom, &facts, v, bb)
                    && vr.lo == vr.hi
                {
                    seen_v = Some(v);
                    singleton_inst_edits.push((iid, v, gbb, ty, vr.lo));
                }
            });
        }
    }

    let mut changed = false;
    if !(to_fold.is_empty() && singleton_inst_edits.is_empty() && singleton_phi_edits.is_empty()) {
        let mut const_cache: FxHashMap<(BlockId, TypeId, u128), ValueId> = FxHashMap::default();
        let mut materialize = |func: &mut Function, gbb: BlockId, ty: TypeId, c: u128| -> Option<ValueId> {
            if let Some(&v) = const_cache.get(&(gbb, ty, c)) {
                return Some(v);
            }
            let first_non_phi = func
                .block_insts(gbb)
                .find(|&i| func.insts[i.index()].op != Opcode::Phi)?;
            let cval = insert_const_int_before(func, first_non_phi, ty, c);
            const_cache.insert((gbb, ty, c), cval);
            Some(cval)
        };

        for (iid, old_v, gbb, ty, c) in singleton_inst_edits {
            if !folded_set.contains(&iid)
                && let Some(cval) = materialize(func, gbb, ty, c)
            {
                replace_use_in_inst(func, iid, old_v, cval);
            }
        }
        for (pool_idx, gbb, ty, c) in singleton_phi_edits {
            if let Some(cval) = materialize(func, gbb, ty, c) {
                func.operand_pool[pool_idx] = cval.raw();
            }
        }

        if !to_fold.is_empty() {
            let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut dead_iids: Vec<InstId> = Vec::with_capacity(to_fold.len());
            for (iid, old_val, bval) in to_fold {
                let ty = func.value_type(old_val).expect("folded result has a type");
                let cval = insert_const_int_before(func, iid, ty, u128::from(bval));
                replacements.insert(old_val, cval);
                dead_iids.push(iid);
            }
            batch_replace_uses(func, &replacements);
            batch_unlink_insts_clean(func, &dead_iids);
        }
        changed = true;
    }
    changed |= super::range_prove::prove_dominated_unsigned_relations(func, shared_cfg, shared_dom);
    changed |= super::byte_cmp_fold::fold_word_byte_cmps(func, shared_cfg, shared_dom, merged_blocks);
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn shifted_unsigned_bounds_require_a_defined_guarded_input() {
        use wz_ir::{InstFlags, ValueId};

        #[derive(Clone, Copy)]
        enum Case { Direct, Wide, Signed, Bypass, Exact, AddNsw }
        use Case::*;

        let check = |pred, bound, shift, case| {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function(
                "shifted_bounds",
                vec![TypeId::I8, TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(id);
            let x = b.param(0);
            let [entry, yes, no] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            if matches!(case, Bypass) {
                let guard = b.create_block();
                b.branch(b.param(1), yes, guard);
                b.switch_to_block(guard);
            }
            let limit = b.const_int(TypeId::I8, bound);
            let guard = b.icmp(pred, x, limit);
            b.branch(guard, yes, no);
            for bb in [yes, no] {
                b.switch_to_block(bb);
                let (base, ty) = match case {
                    Direct => (x, TypeId::I8),
                    AddNsw => {
                        let one = b.const_int(TypeId::I8, 1);
                        (b.binop(Opcode::Add, InstFlags::NSW, x, one), TypeId::I8)
                    }
                    Signed => (b.cast(Opcode::SExt, x, TypeId::I64), TypeId::I64),
                    _ => (b.cast(Opcode::ZExt, x, TypeId::I64), TypeId::I64),
                };
                let flags = if matches!(case, Exact) { InstFlags::EXACT } else { InstFlags::NONE };
                let k = b.const_int(ty, shift);
                let idx = b.binop(Opcode::LShr, flags, base, k);
                let end = b.const_int(ty, if matches!(case, AddNsw) { 5 } else { 4 });
                let ok = b.icmp(ICmpPred::Ult, idx, end);
                b.ret(&[ok]);
            }
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            super::fold_dominated_const_range_icmps(
                m.defined_func_mut(id).unwrap(),
                &mut None,
                &mut None,
            );
            verify_module(&m).unwrap();
            let f = m.defined_func(id).unwrap();
            [yes, no].map(|bb| {
                let ret = &f.insts[f.blocks[bb.index()].last_inst.index()];
                let v = ValueId::new(f.inst_raw_operands(ret)[0]);
                super::const_int_of(f, v).map(|(bits, _)| bits)
            })
        };

        use ICmpPred::{Sle, Ugt, Ule};
        assert_eq!(check(Ule, 127, 5, Direct), [Some(1), Some(0)]);
        assert_eq!(check(Ule, 127, 5, Wide), [Some(1), Some(0)]);
        assert_eq!(check(Ugt, 127, 5, Wide), [Some(0), Some(1)]);
        assert_eq!(check(Ule, 128, 5, Wide), [None, Some(0)]);
        assert_eq!(check(Ule, 127, 4, Wide), [None, Some(0)]);
        assert_eq!(check(Ule, 127, 5, Bypass), [None, Some(0)]);
        assert_eq!(check(Sle, 100, 5, Wide)[0], None);
        assert_eq!(check(Ule, 191, 6, Signed)[0], None);
        // x = 1 poisons the exact shift. x = 127 poisons the signed increment.
        assert_eq!(check(Ule, 127, 5, Exact), [None, None]);
        assert_eq!(check(Ule, 127, 5, AddNsw), [None, None]);
    }

    #[test]
    fn dominated_const_range_folds_false_branch_bounds_checks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "range_guard_unroll",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let len = b.param(0);
            let [b0, b_slow, b_fast, b_ok1, b_ok2, b_trap] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let c8 = b.const_int(TypeId::I64, 8);
            let lt8 = b.icmp(ICmpPred::Ult, len, c8);
            b.branch(lt8, b_slow, b_fast);

            b.switch_to_block(b_slow);
            let z = b.const_int(TypeId::I64, 0);
            b.ret(&[z]);

            b.switch_to_block(b_fast);
            let c0 = b.const_int(TypeId::I64, 0);
            let is_zero = b.icmp(ICmpPred::Eq, len, c0);
            b.branch(is_zero, b_trap, b_ok1);

            b.switch_to_block(b_ok1);
            let c7 = b.const_int(TypeId::I64, 7);
            let le7 = b.icmp(ICmpPred::Ule, len, c7);
            b.branch(le7, b_trap, b_ok2);

            b.switch_to_block(b_ok2);
            b.ret(&[len]);

            b.switch_to_block(b_trap);
            b.trap(wz_ir::TrapCode::BoundsCheck);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let traps: usize = f
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, _)| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&i| f.insts[i.index()].op == Opcode::Trap)
            .count();
        assert_eq!(traps, 0, "all dominated x == 0 / x <= 7 bounds checks must fold away");
    }

    #[test]
    fn masked_sub_requires_a_bound_on_every_phi_edge() {
        use wz_ir::InstFlags;

        let high = u128::from(!7u64);
        for (k, alt, pred, bypass, mask, fold) in [
            (2, 0, ICmpPred::Ult, false, high, true),
            (7, 1, ICmpPred::Ult, false, high, true),
            (8, 0, ICmpPred::Ult, false, high, false),
            (2, 3, ICmpPred::Ult, false, high, false),
            (2, 0, ICmpPred::Slt, false, high, false),
            (2, 0, ICmpPred::Ult, true, high, false),
            (4, 1, ICmpPred::Ult, false, 3, false),
        ] {
            let target = TargetSpec::host();
            let mut mb = ModuleBuilder::new(target);
            let ty = TypeId::I64;
            let id = mb.declare_function("bounded", vec![ty, TypeId::I1], vec![ty], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, guard, other, take, join, body, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let x = b.param(0);
            let skip = b.param(1);
            let limit = b.const_int(ty, k);
            let c = b.const_int(ty, alt);
            b.branch(skip, if bypass { take } else { other }, guard);
            b.switch_to_block(guard);
            let too_big = b.icmp(pred, limit, x);
            b.branch(too_big, other, take);
            b.switch_to_block(other);
            b.jump(join);
            b.switch_to_block(take);
            b.jump(join);
            b.switch_to_block(join);
            let (_, start) = b.phi(ty, &[(other, c), (take, x)]);
            let left = b.sub(limit, start);
            let m = b.const_int(ty, mask);
            let (a, d) = if k == 7 { (m, left) } else { (left, m) };
            let end = b.binop(Opcode::And, InstFlags::NONE, a, d);
            let smaller = (k == 2 && fold).then(|| {
                let one = b.const_int(ty, 1);
                let diff = b.sub(one, start);
                b.binop(Opcode::And, InstFlags::NONE, diff, m)
            });
            let more = b.icmp(ICmpPred::Ult, start, end);
            b.branch(more, body, exit);
            b.switch_to_block(body);
            b.trap(wz_ir::TrapCode::BoundsCheck);
            b.switch_to_block(exit);
            b.ret(&[left]);
            b.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let f = module.defined_func_mut(id).unwrap();
            super::fold_dominated_const_range_icmps(f, &mut None, &mut None);
            assert_eq!(f.block_insts(join).any(|i| f.insts[i.index()].result == end), !fold);
            if let Some(v) = smaller {
                // The same bound of two still allows 1 - start to wrap.
                assert!(f.block_insts(join).any(|i| f.insts[i.index()].result == v));
            }
            verify_module(&module).unwrap();

            if fold {
                let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
                pipe.add_function_pass(crate::passes::InstCombinePass);
                pipe.add_function_pass(CfgSimplifyPass);
                pipe.run_module(&mut module, None).unwrap();
                verify_module(&module).unwrap();
                let f = module.defined_func(id).unwrap();
                assert!(!(0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                    .any(|i| f.insts[i.index()].op == Opcode::Trap));
            }
        }
    }

    #[test]
    fn dominated_singleton_bool_range_substitutes_store_and_zext_folds_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext_cb = mb.declare_extern(
            "restore_cb",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );

        let f_id = mb.declare_function(
            "restore_on_pending_drop_like",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        let tag_vid;
        {
            let mut b = mb.build_function(f_id);
            let (p, p2) = (b.param(0), b.param(1));
            let [b0, b_slow, b_fast] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            tag_vid = b.load(p, TypeId::I8, 1);
            let cond = b.cast(Opcode::Trunc, tag_vid, TypeId::I1);
            b.branch(cond, b_slow, b_fast);
            b.switch_to_block(b_slow);
            let _ = b.call(ext_cb, &[p], TypeId::VOID, None, None);
            b.store(p2, tag_vid, 1);
            b.ret(&[]);
            b.switch_to_block(b_fast);
            b.ret(&[]);
            b.finish();
        }

        let g_id = mb.declare_function(
            "zext_dominated_bounds",
            vec![TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(g_id);
            let w = b.param(0);
            let [b0, b_ok1, b_ok2, b_trap] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c4_32 = b.const_int(TypeId::I32, 4);
            let ge4 = b.icmp(ICmpPred::Uge, w, c4_32);
            b.branch(ge4, b_trap, b_ok1);
            b.switch_to_block(b_ok1);
            let x = b.cast(Opcode::ZExt, w, TypeId::I64);
            let c4_64 = b.const_int(TypeId::I64, 4);
            let gt4 = b.icmp(ICmpPred::Ugt, x, c4_64);
            b.branch(gt4, b_trap, b_ok2);
            b.switch_to_block(b_ok2);
            b.ret(&[x]);
            b.switch_to_block(b_trap);
            b.trap(wz_ir::TrapCode::BoundsCheck);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(f_id)
            .unwrap()
            .set_value_range(tag_vid, wz_ir::ValueRange::new(0, 1));
        verify_module(&m).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let ff = m.defined_func(f_id).unwrap();
        let store_val = (0..ff.blocks.len())
            .flat_map(|bi| ff.block_insts(wz_ir::BlockId::from_usize(bi)))
            .find_map(|iid| {
                let inst = ff.insts[iid.index()];
                (inst.op == Opcode::Store)
                    .then(|| wz_ir::ValueId::new(ff.inst_raw_operands(&inst)[1]))
            })
            .expect("store must remain");
        assert_eq!(
            crate::passes::util::const_int_of(ff, store_val),
            Some((1, 8)),
            "Store(p2, tag) on true arm must fold to Store(p2, 1i8)"
        );

        let gf = m.defined_func(g_id).unwrap();
        let branches: usize = (0..gf.blocks.len())
            .flat_map(|bi| gf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&i| gf.insts[i.index()].op == Opcode::Branch)
            .count();
        assert_eq!(branches, 1, "second ZExt-widened bounds check must fold away");
    }

    #[test]
    fn dominated_relational_icmp_and_zero_one_counter_fold() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext_realloc = mb.declare_extern(
            "shrink_realloc",
            wz_ir::Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
        );

        // 1. Models `Bytes::from(Vec<u8>)`: `if len == cap { if cap > len { realloc } }`.
        let f_id = mb.declare_function(
            "bytes_from_vec_like",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (len, cap) = (b.param(0), b.param(1));
            let [b0, b_eq, b_shrink, b_done, b_ne] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let is_eq = b.icmp(ICmpPred::Eq, len, cap);
            b.branch(is_eq, b_eq, b_ne);
            b.switch_to_block(b_eq);
            let gt = b.icmp(ICmpPred::Ugt, cap, len);
            b.branch(gt, b_shrink, b_done);
            b.switch_to_block(b_shrink);
            let _ = b.call(ext_realloc, &[len], TypeId::VOID, None, None);
            b.jump(b_done);
            b.switch_to_block(b_done);
            b.ret(&[len]);
            b.switch_to_block(b_ne);
            b.ret(&[cap]);
            b.finish();
        }

        // 2. Models `http::incremental` `Chain<[usize; 1]>` 0/1 counter:
        //    `idx = Phi(0, idx + 1)`; `if idx == 1 { ret 0 } else { v = load(p + idx*8); idx += 1 }`
        let g_id = mb.declare_function(
            "chain_one_elem_counter",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(g_id);
            let p = b.param(0);
            let [b0, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            b.jump(b_hdr);
            b.switch_to_block(b_hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let (sp, sv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let done = b.icmp(ICmpPred::Eq, iv, c1);
            b.branch(done, b_exit, b_body);
            b.switch_to_block(b_body);
            let off = b.mul(iv, c8);
            let ep = b.ptr_offset(p, off);
            let elem = b.load(ep, TypeId::I64, 8);
            let nsum = b.add(sv, elem);
            let next = b.add(iv, c1);
            b.add_phi_incoming(ip, b_body, next);
            b.add_phi_incoming(sp, b_body, nsum);
            b.jump(b_hdr);
            b.switch_to_block(b_exit);
            b.ret(&[sv]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let ff = m.defined_func(f_id).unwrap();
        let calls: usize = (0..ff.blocks.len())
            .flat_map(|bi| ff.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&i| ff.insts[i.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 0, "dominated cap > len under len == cap must fold dead realloc");

        let gf = m.defined_func(g_id).unwrap();
        let mul_lhs = (0..gf.blocks.len())
            .flat_map(|bi| gf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .find_map(|iid| {
                let inst = gf.insts[iid.index()];
                (inst.op == Opcode::Mul)
                    .then(|| wz_ir::ValueId::new(gf.inst_raw_operands(&inst)[0]))
            })
            .expect("mul in body");
        assert_eq!(
            crate::passes::util::const_int_of(gf, mul_lhs),
            Some((0, 64)),
            "0/1 counter index under idx != 1 must substitute to constant 0"
        );
    }
}
