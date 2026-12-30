//! Collapse integer sign tests and move independent operands out of
//! floating-point accumulator chains. Both transforms keep bitwise
//! semantics, including signed zero and NaN operand order.
use super::*;
use crate::passes::util::{const_int_of, value_use_counts};

fn fold(
    f: &mut Function,
    module: Option<&Module>,
    id: InstId,
    counts: &mut Option<Vec<u32>>,
    bounded_bases: &mut Option<FxHashSet<ValueId>>,
    allow_wrapping_incr: bool,
) -> Option<()> {
    use Opcode::*;
    let op = f.insts[id.index()];
    if op.flags != InstFlags::NONE {
        return None;
    }
    if op.op == Select && f.value_type(op.result)? == TypeId::I64 {
        if fold_bounded_min_abs_diff_one(f, module, id, bounded_bases).is_some() {
            return Some(());
        }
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

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    blocks: &[BlockId],
    allow_wrapping_incr: bool,
) -> bool {
    let mut changed = false;
    let mut counts = None;
    let mut bounded_bases = None;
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
                changed |= fold(f, module, id, &mut counts, &mut bounded_bases, allow_wrapping_incr)
                    .is_some();
            }
            id = f.inst_links[id.index()].next;
        }
    }
    changed
}

/// Returns `true` if scalar `i64` value `v` is directly provably in `(-2^62, 2^62)`.
fn is_direct_abs_lt_2p62(f: &Function, v: ValueId, depth: u8) -> bool {
    const LIMIT: u64 = 1u64 << 62;
    if let Some((c, 64)) = const_int_of(f, v) {
        return (c as i64).unsigned_abs() < LIMIT;
    }
    let Some(i) = def(f, v) else {
        return false;
    };
    match i.op {
        Opcode::ConstZero => true,
        Opcode::SRem => {
            let ops = f.inst_raw_operands(&i);
            ops.len() >= 2
                && const_int_of(f, ValueId::new(ops[1]))
                    .is_some_and(|(m, bits)| bits == 64 && (m as i64).unsigned_abs() <= LIMIT)
        }
        Opcode::And => {
            let ops = f.inst_raw_operands(&i);
            ops.len() >= 2
                && (const_int_of(f, ValueId::new(ops[1]))
                    .is_some_and(|(m, _)| m < u128::from(LIMIT))
                    || const_int_of(f, ValueId::new(ops[0]))
                        .is_some_and(|(m, _)| m < u128::from(LIMIT)))
        }
        Opcode::ZExt | Opcode::SExt => {
            let ops = f.inst_raw_operands(&i);
            ops.first()
                .and_then(|&w| f.value_type(ValueId::new(w)))
                .is_some_and(|t| matches!(t, TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32))
        }
        Opcode::Select if depth > 0 => {
            let ops = f.inst_raw_operands(&i);
            ops.len() >= 3
                && is_direct_abs_lt_2p62(f, ValueId::new(ops[1]), depth - 1)
                && is_direct_abs_lt_2p62(f, ValueId::new(ops[2]), depth - 1)
        }
        _ => false,
    }
}

/// Computes the set of non-escaping local allocation root pointers in `f` whose stored `i64`
/// elements are all provably in `(-2^62, 2^62)` (initialized to zero or written only with
/// directly bounded values).
fn compute_bounded_i64_bases(f: &Function, module: Option<&Module>) -> FxHashSet<ValueId> {
    use crate::analysis::{AllocatorKind, classify_callee_allocator};
    use wz_ir::CallTarget;

    // Collect candidate local allocation roots (fresh alloc calls + slots).
    let mut alloc_roots: Vec<ValueId> = Vec::new();
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            if !inst.result.is_valid() || f.value_type(inst.result) != Some(TypeId::PTR) {
                continue;
            }
            let is_local_root = match inst.op {
                Opcode::AddrOfSlot => true,
                Opcode::Call => module.is_some_and(|m| {
                    f.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        matches!(cd.target, CallTarget::Direct(cid)
                            if matches!(
                                classify_callee_allocator(m, cid),
                                Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                            ))
                    })
                }),
                _ => false,
            };
            if is_local_root {
                alloc_roots.push(inst.result);
            }
        }
    }

    let mut safe_ptrs = FxHashSet::default();
    'root: for root in alloc_roots {
        // Propagate pointer derivations strictly reachable from `root` (and null-guarded Phi).
        let mut derived = FxHashSet::default();
        derived.insert(root);
        let mut grew = true;
        while grew {
            grew = false;
            for bi in 0..f.blocks.len() {
                for iid in f.block_insts(BlockId::from_usize(bi)) {
                    let inst = f.insts[iid.index()];
                    if !inst.result.is_valid() || derived.contains(&inst.result) {
                        continue;
                    }
                    let ops = f.inst_raw_operands(&inst);
                    let adds = match inst.op {
                        Opcode::PtrOffset | Opcode::Bitcast => {
                            ops.first().is_some_and(|&w| derived.contains(&ValueId::new(w)))
                        }
                        Opcode::Select if ops.len() >= 3 => {
                            let (a, b) = (ValueId::new(ops[1]), ValueId::new(ops[2]));
                            let a_ok = derived.contains(&a)
                                || def(f, a).is_some_and(|d| d.op == Opcode::ConstZero);
                            let b_ok = derived.contains(&b)
                                || def(f, b).is_some_and(|d| d.op == Opcode::ConstZero);
                            (derived.contains(&a) || derived.contains(&b)) && a_ok && b_ok
                        }
                        Opcode::Phi => {
                            let incs = f.phi_incomings(&inst);
                            incs.iter().any(|&(_, v)| derived.contains(&v))
                                && incs.iter().all(|&(_, v)| {
                                    derived.contains(&v)
                                        || v == inst.result
                                        || def(f, v).is_some_and(|d| d.op == Opcode::ConstZero)
                                })
                        }
                        _ => false,
                    };
                    if adds && derived.insert(inst.result) {
                        grew = true;
                    }
                }
            }
        }

        // Verify every use of any value in `derived` neither escapes nor stores unbounded values.
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                let mut uses_derived = false;
                for_each_inst_value_use(f, &inst, |v| {
                    if derived.contains(&v) {
                        uses_derived = true;
                    }
                });
                if !uses_derived {
                    continue;
                }
                let ops = f.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    | Opcode::ICmp | Opcode::Load => {
                        if inst.op == Opcode::Load && inst.flags != InstFlags::NONE {
                            continue 'root;
                        }
                        if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi)
                            && !derived.contains(&inst.result)
                        {
                            continue 'root;
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        let dst = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        if derived.contains(&val) {
                            // Pointer itself stored into memory: may escape.
                            continue 'root;
                        }
                        if derived.contains(&dst)
                            && (inst.flags != InstFlags::NONE
                                || f.value_type(val) != Some(TypeId::I64)
                                || !is_direct_abs_lt_2p62(f, val, 3))
                        {
                            continue 'root;
                        }
                    }
                    Opcode::Memset if ops.len() >= 2 => {
                        let val = ValueId::new(ops[1]);
                        if const_int_of(f, val).is_none_or(|(c, _)| c != 0)
                            && def(f, val).is_none_or(|d| d.op != Opcode::ConstZero)
                        {
                            continue 'root;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let is_dealloc = module.is_some_and(|m| {
                            f.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                                matches!(cd.target, CallTarget::Direct(cid)
                                    if classify_callee_allocator(m, cid) == Some(AllocatorKind::Dealloc))
                            })
                        });
                        if !is_dealloc {
                            continue 'root;
                        }
                    }
                    _ => continue 'root,
                }
            }
        }
        safe_ptrs.extend(derived);
    }
    safe_ptrs
}

fn value_abs_lt_2p62(
    f: &Function,
    module: Option<&Module>,
    v: ValueId,
    bounded_bases: &mut Option<FxHashSet<ValueId>>,
) -> bool {
    if is_direct_abs_lt_2p62(f, v, 3) {
        return true;
    }
    let Some(i) = def(f, v) else {
        return false;
    };
    if i.op == Opcode::Load && i.flags == InstFlags::NONE && f.value_type(v) == Some(TypeId::I64) {
        let Some(&ptr_raw) = f.inst_raw_operands(&i).first() else {
            return false;
        };
        let bases = bounded_bases.get_or_insert_with(|| compute_bounded_i64_bases(f, module));
        return bases.contains(&ValueId::new(ptr_raw));
    }
    false
}

/// Folds `SMin(abs(a - b), 1)` into `ZExt(ICmp(Ne, a, b), I64)` when both `a` and `b` are
/// provably in `(-2^62, 2^62)` (so `a - b != i64::MIN`, making `abs(a - b) >= 0` exact).
fn fold_bounded_min_abs_diff_one(
    f: &mut Function,
    module: Option<&Module>,
    id: InstId,
    bounded_bases: &mut Option<FxHashSet<ValueId>>,
) -> Option<()> {
    let op = f.insts[id.index()];
    let &[c_raw, t_raw, f_raw] = f.inst_raw_operands(&op) else {
        return None;
    };
    let (c, t, fv) = (ValueId::new(c_raw), ValueId::new(t_raw), ValueId::new(f_raw));
    let abs_v = if const_int_of(f, fv) == Some((1, 64)) {
        t
    } else if const_int_of(f, t) == Some((1, 64)) {
        fv
    } else {
        return None;
    };
    let cinst = def(f, c)?;
    if cinst.op != Opcode::ICmp || cinst.flags != InstFlags::NONE {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let &[cl, cr] = f.inst_raw_operands(&cinst) else {
        return None;
    };
    let (cl, cr) = (ValueId::new(cl), ValueId::new(cr));
    let (norm_pred, k) = if cl == abs_v {
        (pred, const_int_of(f, cr)?.0)
    } else if cr == abs_v {
        let swapped = match pred {
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            other => other,
        };
        (swapped, const_int_of(f, cl)?.0)
    } else {
        return None;
    };
    let is_min_with_1 = if t == abs_v {
        matches!((norm_pred, k), (ICmpPred::Slt | ICmpPred::Sle, 1) | (ICmpPred::Sle, 0))
    } else {
        matches!((norm_pred, k), (ICmpPred::Sgt | ICmpPred::Sge, 1) | (ICmpPred::Sgt, 0))
    };
    if !is_min_with_1 {
        return None;
    }
    // Match `abs_v = Select(d <s 0 | d <=s 0, -d, d)` (or mirrored).
    let abs_i = def(f, abs_v)?;
    if abs_i.op != Opcode::Select || abs_i.flags != InstFlags::NONE {
        return None;
    }
    let &[ac_raw, at_raw, af_raw] = f.inst_raw_operands(&abs_i) else {
        return None;
    };
    let (ac, at, af) = (ValueId::new(ac_raw), ValueId::new(at_raw), ValueId::new(af_raw));
    let is_neg = |cand: ValueId, x: ValueId| -> bool {
        def(f, cand).is_some_and(|n| {
            n.flags == InstFlags::NONE
                && ((n.op == Opcode::Neg && f.inst_raw_operands(&n) == [x.raw()])
                    || (n.op == Opcode::Sub
                        && f.inst_raw_operands(&n).len() >= 2
                        && f.inst_raw_operands(&n)[1] == x.raw()
                        && const_int_of(f, ValueId::new(f.inst_raw_operands(&n)[0])) == Some((0, 64))))
        })
    };
    let (d, neg_on_true) = if is_neg(at, af) {
        (af, true)
    } else if is_neg(af, at) {
        (at, false)
    } else {
        return None;
    };
    let aci = def(f, ac)?;
    if aci.op != Opcode::ICmp || aci.flags != InstFlags::NONE {
        return None;
    }
    let apred = ICmpPred::from_u16(aci.aux)?;
    let &[al, ar] = f.inst_raw_operands(&aci) else {
        return None;
    };
    let (al, ar) = (ValueId::new(al), ValueId::new(ar));
    let norm_a = if al == d && const_int_of(f, ar) == Some((0, 64)) {
        apred
    } else if ar == d && const_int_of(f, al) == Some((0, 64)) {
        match apred {
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            other => other,
        }
    } else {
        return None;
    };
    let ok_abs = if neg_on_true {
        matches!(norm_a, ICmpPred::Slt | ICmpPred::Sle)
    } else {
        matches!(norm_a, ICmpPred::Sgt | ICmpPred::Sge)
    };
    if !ok_abs {
        return None;
    }
    let (x, y) = binary_args(f, d, Opcode::Sub)?;
    if !value_abs_lt_2p62(f, module, x, bounded_bases)
        || !value_abs_lt_2p62(f, module, y, bounded_bases)
    {
        return None;
    }
    let ne = before(f, id, Opcode::ICmp, TypeId::I1, &[x.raw(), y.raw()], ICmpPred::Ne as u16);
    let ops = f.push_operands(&[ne.raw()]);
    let slot = &mut f.insts[id.index()];
    slot.op = Opcode::ZExt;
    slot.aux = 0;
    slot.ops_start = ops.0;
    slot.ops_len = ops.1;
    Some(())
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
