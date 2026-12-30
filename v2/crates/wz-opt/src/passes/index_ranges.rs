//! Prove nonnegative ranges for arithmetic derived from increasing loop
//! counters. Signed division and remainder by a positive power of two
//! can then use a logical shift and a mask, respectively.
use super::*;

#[path = "index_ranges/descending.rs"]
mod descending;
#[path = "index_ranges/halving.rs"]
mod halving;

#[path = "sparse_scan.rs"]
pub(super) mod sparse_scan;

#[derive(Clone, Copy)]
pub(super) struct Interval {
    pub(super) lo: i128,
    pub(super) hi: i128,
}

fn operands(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = &f.insts[m.def as usize];
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

pub(super) fn counter(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
) -> Option<(ValueId, Interval)> {
    let (iv, r, body_only) = counter_from(f, cfg, dom, lp, |v, _| {
        const_int_of(f, v).map(|(k, _)| (k, k))
    })?;
    (!body_only).then_some((iv, r))
}

fn counter_from(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
    mut bounds: impl FnMut(ValueId, BlockId) -> Option<(u128, u128)>,
) -> Option<(ValueId, Interval, bool)> {
    let hdr = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let br = f.insts[f.blocks[hdr.index()].last_inst.index()];
    let &[c, t, other] = f.inst_raw_operands(&br) else {
        return None;
    };
    let body = BlockId::new(t);
    if br.op != Opcode::Branch
        || t == other
        || body == hdr
        || body.index() == 0
        || cfg.preds(body) != [hdr]
        || !dom.dominates(body, back)
    {
        return None;
    }
    let c = ValueId::new(c);
    let (iv, end) = operands(f, c, Opcode::ICmp)?;
    let pred = ICmpPred::from_u16(f.insts[f.value_meta(c)?.def as usize].aux)?;
    if !matches!(pred, ICmpPred::Slt | ICmpPred::Ult) {
        return None;
    }
    let width = f.value_type(end)?.int_bits()?;
    let (_, hi) = bounds(end, hdr)?;
    if width > 64 || hi >= sign_bit(width) {
        return None;
    }
    let meta = f.value_meta(iv)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[meta.def as usize].block != hdr {
        return None;
    }
    let phi = f.insts[meta.def as usize];
    if phi.op != Opcode::Phi || f.inst_raw_operands(&phi).len() != 4 {
        return None;
    }
    let (mut lo, mut init_max, mut step) = (None, None, None);
    for (p, v) in f.phi_incomings(&phi) {
        if p == back {
            step = Some(v);
        } else {
            let (min, max) = bounds(v, p)?;
            if max >= sign_bit(width) {
                return None;
            }
            lo = Some(min);
            init_max = Some(max);
        }
    }
    let lo = lo?;
    let init_max = init_max?;
    // The exit test itself can observe the inclusive endpoint. A strict
    // comparison dominates the only backedge, so +1 cannot overflow.
    // When `init_max > hi` (e.g. `start + 1` with `start, end < N`), the
    // header may observe `init_max` before exiting, but inside `body`
    // (dominated by `iv < end`) `iv` is strictly in `[lo, hi - 1]`.
    if lo > hi || !is_step_plus_one(f, iv, step?) {
        return None;
    }
    Some((
        iv,
        Interval {
            lo: lo as i128,
            hi: hi as i128,
        },
        init_max > hi,
    ))
}

// Both endpoints of a half-open interval remain in [start, end] when
// each backedge replaces one of them by mid or mid + 1. The taken edge
// also implies lo < end. This is enough to prove mid < end even when
// the comparison driving the choice depends on an arbitrary load.
fn bisect(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
    known: &Ranges<'_>,
) -> Option<(ValueId, ValueId, Interval, BlockId)> {
    let hdr = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let br = f.insts[f.blocks[hdr.index()].last_inst.index()];
    let &[c, t, e] = f.inst_raw_operands(&br) else {
        return None;
    };
    let body = BlockId::new(t);
    if br.op != Opcode::Branch
        || t == e
        || body == hdr
        || body.index() == 0
        || cfg.preds(body) != [hdr]
        || !dom.dominates(body, back)
        || cfg.preds(hdr).len() != 2
    {
        return None;
    }
    let c = ValueId::new(c);
    let (test, hi) = operands(f, c, Opcode::ICmp)?;
    // A guarded search for adjacent endpoints tests lo + 1 < hi and
    // can use mid directly as its new lower endpoint.
    let lo = if let Some((x, k)) = operands(f, test, Opcode::Add) {
        if const_int_of(f, k)?.0 != 1 {
            return None;
        }
        x
    } else {
        test
    };
    let pred = ICmpPred::from_u16(f.insts[f.value_meta(c)?.def as usize].aux)?;
    if !matches!(pred, ICmpPred::Slt | ICmpPred::Ult) || lo == hi {
        return None;
    }
    let parts = |v| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != hdr {
            return None;
        }
        let phi = f.insts[m.def as usize];
        if phi.op != Opcode::Phi || phi.ops_len != 4 {
            return None;
        }
        let inc = f.phi_incomings(&phi);
        let &(pre, initial) = inc.iter().find(|x| x.0 != back)?;
        let w = f.value_type(initial)?.int_bits()?;
        let start = if let Some((x, _)) = const_int_of(f, initial) {
            x
        } else if v == hi {
            // An outer index gives a bound on the upper endpoint only
            // when its own strict test dominates the incoming edge.
            let &(range, guard, false, false) = known.counters.get(&initial)? else {
                return None;
            };
            if range.lo < 0 || range.hi <= range.lo || !dom.dominates(guard, pre) {
                return None;
            }
            (range.hi - 1) as u128
        } else {
            return None;
        };
        let upd = inc.iter().find(|x| x.0 == back)?.1;
        let u = f.value_meta(upd)?;
        if u.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let select = f.insts[u.def as usize];
        let &[_, a, b] = f.inst_raw_operands(&select) else {
            return None;
        };
        if select.op != Opcode::Select || select.flags != InstFlags::NONE {
            return None;
        }
        let next = if a == v.raw() {
            b
        } else if b == v.raw() {
            a
        } else {
            return None;
        };
        Some((
            start,
            w,
            ValueId::new(next),
            const_int_of(f, initial).is_none(),
        ))
    };
    let (l, width, next_lo, _) = parts(lo)?;
    let (r, _, mid, variable) = parts(hi)?;
    // At the largest valid interval, lo+hi is bounded by 2*end-1.
    if !(3..=64).contains(&width)
        || l >= r
        || (variable && l != 0)
        || r > sign_bit(width) / 2
        || !(is_step_plus_one(f, mid, next_lo) || (test != lo && next_lo == mid))
    {
        return None;
    }
    let (sum, two) = operands(f, mid, Opcode::SDiv)?;
    let pair = operands(f, sum, Opcode::Add)?;
    if const_int_of(f, two)?.0 != 2 || (pair != (lo, hi) && pair != (hi, lo)) {
        return None;
    }
    Some((
        lo,
        hi,
        Interval {
            lo: l as i128,
            hi: r as i128,
        },
        body,
    ))
}

// A loop that descends to zero from a known nonnegative start cannot
// borrow or wrap. The header still sees zero on exit.
fn countdown(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
) -> Option<(ValueId, BlockId, ValueId, BlockId)> {
    let hdr = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let term = &f.insts[f.blocks[hdr.index()].last_inst.index()];
    let &[c, t, e] = f.inst_raw_operands(term) else {
        return None;
    };
    let body = BlockId::new(t);
    if term.op != Opcode::Branch
        || t == e
        || t == 0
        || hdr == body
        || cfg.preds(body) != [hdr]
        || !dom.dominates(body, back)
    {
        return None;
    }
    let cond = ValueId::new(c);
    let (iv, zero) = operands(f, cond, Opcode::ICmp)?;
    if f.insts[f.value_meta(cond)?.def as usize].aux != ICmpPred::Sgt as u16
        || !matches!(const_int_of(f, zero), Some((0, 32 | 64)))
    {
        return None;
    }
    let m = f.value_meta(iv)?;
    if m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != hdr {
        return None;
    }
    let phi = &f.insts[m.def as usize];
    if phi.op != Opcode::Phi || phi.ops_len != 4 {
        return None;
    }
    let inc = f.phi_incomings(phi);
    let step = inc.iter().find(|i| i.0 == back)?.1;
    let (pre, start) = *inc.iter().find(|i| i.0 != back)?;
    let (a, b) = operands(f, step, Opcode::Sub)?;
    if a != iv || !matches!(const_int_of(f, b), Some((1, _))) {
        return None;
    }
    Some((iv, body, start, pre))
}

struct Ranges<'a> {
    f: &'a Function,
    dom: &'a DomTree,
    guarded: FxHashMap<ValueId, (BlockId, Interval)>,
    counters: FxHashMap<ValueId, (Interval, BlockId, bool, bool)>,
    cache: FxHashMap<ValueId, Option<Interval>>,
    // For a loop with i < n - d, i + d is strictly below n in the body.
    complements: FxHashMap<ValueId, (ValueId, i128)>,
}

impl Ranges<'_> {
    fn get(&mut self, v: ValueId, depth: u8, use_bb: BlockId) -> Option<Interval> {
        // At a use dominated by the strict test's taken edge the counter
        // excludes the terminating value. Never cache this as a global fact.
        if let Some(&(mut r, body, down, body_only)) = self.counters.get(&v) {
            let in_body = self.dom.dominates(body, use_bb);
            if body_only && !in_body {
                return None;
            }
            if r.hi > r.lo && in_body {
                if down {
                    r.lo += 1;
                } else {
                    r.hi -= 1;
                }
            }
            return Some(r);
        }
        let base = if let Some(&cached) = self.cache.get(&v) {
            cached
        } else if depth == 0 {
            None
        } else {
            let r = self.infer(v, depth - 1);
            self.cache.insert(v, r);
            r
        };
        if let Some(&(body, g)) = self.guarded.get(&v)
            && self.dom.dominates(body, use_bb)
        {
            return Some(match base {
                Some(b) if b.lo.max(g.lo) <= b.hi.min(g.hi) => Interval {
                    lo: b.lo.max(g.lo),
                    hi: b.hi.min(g.hi),
                },
                _ => g,
            });
        }
        base
    }

    fn infer(&mut self, v: ValueId, depth: u8) -> Option<Interval> {
        let f = self.f;
        let m = f.value_meta(v)?;
        let width = m.ty.int_bits()?;
        if width > 64 {
            return None;
        }
        let max = sign_bit(width) as i128;
        if let Some((c, _)) = const_int_of(f, v) {
            let c = crate::passes::util::sign_extend_bits(c, width);
            return Some(Interval { lo: c, hi: c });
        }
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = &f.insts[m.def as usize];
        let bb = f.inst_links[m.def as usize].block;
        if inst.op == Opcode::Select && inst.flags == InstFlags::NONE {
            let &[cond, x, y] = f.inst_raw_operands(inst) else {
                return None;
            };
            let (x, y) = (ValueId::new(x), ValueId::new(y));
            let c = ValueId::new(cond);
            if operands(f, c, Opcode::ICmp)? != (x, y)
                || f.insts[f.value_meta(c)?.def as usize].aux != ICmpPred::Slt as u16
            {
                return None;
            }
            let (a, b) = (self.get(x, depth, bb)?, self.get(y, depth, bb)?);
            return Some(Interval {
                lo: a.lo.min(b.lo),
                hi: a.hi.min(b.hi),
            });
        }
        if !matches!(
            inst.op,
            Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::SDiv
                | Opcode::SRem
                | Opcode::Shl
                | Opcode::And
        ) {
            return None;
        }
        let (lhs, rhs) = operands(f, v, inst.op)?;
        // For a positive constant divisor the remainder always lies
        // in [1-d,d-1], even for an otherwise unknown signed dividend.
        // The quotient-times-divisor form cannot overflow in this case.
        let rem = if inst.op == Opcode::SRem {
            Some(rhs)
        } else if inst.op == Opcode::Sub
            && let Some((q, k)) = operands(f, rhs, Opcode::Mul)
            && operands(f, q, Opcode::SDiv) == Some((lhs, k))
        {
            Some(k)
        } else {
            None
        };
        if let Some(k) = rem {
            let d = const_int_of(f, k)?.0 as i128;
            if d <= 0 || d >= max {
                return None;
            }
            let a = self.get(lhs, depth, bb);
            return Some(Interval {
                lo: if a.is_some_and(|x| x.lo >= 0) {
                    0
                } else {
                    1 - d
                },
                hi: d - 1,
            });
        }
        if inst.op == Opcode::And
            && let Some((k, _)) = const_int_of(f, rhs)
            && k < max as u128
        {
            return Some(Interval {
                lo: 0,
                hi: k as i128,
            });
        }
        let x = self.get(lhs, depth, bb)?;
        let y = self.get(rhs, depth, bb)?;
        // At most 64-bit inputs, so every endpoint fits in i128.
        let (lo, hi) = match inst.op {
            Opcode::Shl if x.lo >= 0 && y.lo == y.hi && (0..i128::from(width)).contains(&y.lo) => {
                (x.lo << y.lo, x.hi << y.lo)
            }
            Opcode::Add => {
                let mut upper = x.hi + y.hi;
                for (iv, delta) in [(lhs, rhs), (rhs, lhs)] {
                    if let Some(&(other, limit)) = self.complements.get(&iv)
                        && delta == other
                        && self.dom.dominates(self.counters[&iv].1, bb)
                    {
                        upper = upper.min(limit - 1);
                    }
                }
                (x.lo + y.lo, upper)
            }
            Opcode::Sub => (x.lo - y.hi, x.hi - y.lo),
            Opcode::Mul if x.lo >= 0 && y.lo >= 0 => (x.lo * y.lo, x.hi * y.hi),
            Opcode::SDiv if y.lo == y.hi && y.lo > 0 => (x.lo / y.lo, x.hi / y.lo),
            _ => return None,
        };
        (lo >= -max && hi < max).then_some(Interval { lo, hi })
    }
}

// Signed remainders retain the sign of the dividend. A test for
// divisibility ignores it. A test against half the modulus can only
// fail for nonnegative dividends whose highest remainder bit is set.
fn fold_remainder_test(f: &mut Function, id: InstId) -> Option<()> {
    let cmp = f.insts[id.index()];
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let (rem, k) = operands(f, cmp.result, Opcode::ICmp)?;
    let (mut x, d) = operands(f, rem, Opcode::SRem)?;
    let (d, width) = const_int_of(f, d)?;
    if width > 64 || d < 2 || !d.is_power_of_two() || d >= sign_bit(width) {
        return None;
    }
    let (k, _) = const_int_of(f, k)?;
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let (mask, pred) = match pred {
        ICmpPred::Eq | ICmpPred::Ne if k == 0 => {
            if let Some((source, larger)) = operands(f, x, Opcode::SRem)
                && const_int_of(f, larger)
                    .is_some_and(|(m, _)| m >= d && m < sign_bit(width) && m.is_multiple_of(d))
            {
                x = source;
            }
            (d - 1, pred)
        }
        ICmpPred::Slt if k == d / 2 => (sign_bit(width) | k, ICmpPred::Ne),
        ICmpPred::Sge if k == d / 2 => (sign_bit(width) | k, ICmpPred::Eq),
        _ => return None,
    };
    let ty = f.value_type(x)?;
    let mask = insert_const_int_before(f, id, ty, mask);
    let test = insert(f, id, Opcode::And, ty, x, mask);
    f.operand_pool[cmp.ops_start as usize] = test.raw();
    f.insts[id.index()].aux = pred as u16;
    Some(())
}

pub(super) fn simplify(f: &mut Function, cfg: &CfgInfo, dom: &DomTree, loops: &LoopForest) -> bool {
    let descending_changed = descending::simplify(f, cfg, dom, loops);
    let mut tests = Vec::new();
    let mut uses = None;
    let mut bounds = Vec::new();
    let mut candidates = vec![];
    for &bb in cfg.rpo() {
        for id in f.block_insts(bb) {
            let inst = &f.insts[id.index()];
            if inst.op == Opcode::ICmp
                && inst.aux != ICmpPred::Ult as u16
                && let Some((lhs, _)) = operands(f, inst.result, inst.op)
                && operands(f, lhs, Opcode::SRem).is_some()
            {
                // Keep shared equality dispatches together for the late
                // remainder switch pass. Splitting off case zero prevents
                // the entire chain from becoming conditional selects.
                if !matches!(
                    ICmpPred::from_u16(inst.aux),
                    Some(ICmpPred::Eq | ICmpPred::Ne)
                ) || uses.get_or_insert_with(|| crate::passes::util::value_use_counts(f))
                    [lhs.index()]
                    == 1
                {
                    tests.push(id);
                }
            }
            if inst.op == Opcode::ICmp
                && inst.aux == ICmpPred::Ult as u16
                && let Some((lhs, rhs)) = operands(f, inst.result, inst.op)
                && let Some((limit, width)) = const_int_of(f, rhs)
                && width <= 64
                && limit > 0
                && limit < sign_bit(width)
            {
                bounds.push((id, lhs, limit as i128, bb));
            } else if matches!(inst.op, Opcode::SDiv | Opcode::SRem)
                && let Some((lhs, rhs)) = operands(f, inst.result, inst.op)
                && let Some((k, w)) = const_int_of(f, rhs)
                && w <= 64
                && k.is_power_of_two()
                && k > 1
                && k < sign_bit(w)
            {
                candidates.push((id, lhs, k));
            }
        }
    }
    if candidates.is_empty() && bounds.is_empty() {
        return descending_changed;
    }
    let mut ranges = Ranges {
        f,
        dom,
        guarded: FxHashMap::default(),
        counters: FxHashMap::default(),
        cache: FxHashMap::default(),
        complements: FxHashMap::default(),
    };
    // Seed dominating unsigned bounds guards (`v <u K`, `v <=u K`, etc.) so counters
    // bounded by previously bounds-checked endpoints inherit their `[0, K - 1]` intervals.
    for &bb in cfg.rpo() {
        let term = f.blocks[bb.index()].last_inst;
        if !term.is_valid() {
            continue;
        }
        let br = &f.insts[term.index()];
        if br.op != Opcode::Branch {
            continue;
        }
        let &[cond_raw, t_raw, e_raw] = f.inst_raw_operands(br) else {
            continue;
        };
        let (t, e) = (BlockId::new(t_raw), BlockId::new(e_raw));
        if t == e {
            continue;
        }
        let cond = ValueId::new(cond_raw);
        let Some((lhs, rhs)) = operands(f, cond, Opcode::ICmp) else {
            continue;
        };
        let Some((limit, width)) = const_int_of(f, rhs) else {
            continue;
        };
        if width > 64 || limit >= sign_bit(width) {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(f.insts[f.value_meta(cond).unwrap().def as usize].aux)
        else {
            continue;
        };
        let ok = match pred {
            ICmpPred::Ult if limit > 0 => Some((t, limit as i128 - 1)),
            ICmpPred::Uge if limit > 0 => Some((e, limit as i128 - 1)),
            ICmpPred::Ule => Some((t, limit as i128)),
            ICmpPred::Ugt => Some((e, limit as i128)),
            _ => None,
        };
        if let Some((ok_bb, hi)) = ok
            && ok_bb != bb
            && cfg.preds(ok_bb) == [bb]
        {
            ranges
                .guarded
                .entry(lhs)
                .or_insert((ok_bb, Interval { lo: 0, hi }));
        }
    }
    for lp in &loops.loops {
        if let Some((iv, range)) = counter(f, cfg, dom, lp) {
            let br = &f.insts[f.blocks[lp.header.index()].last_inst.index()];
            ranges.counters.insert(
                iv,
                (range, BlockId::new(f.inst_raw_operands(br)[1]), false, false),
            );
        } else if let Some((lo, hi, r, body)) = bisect(f, cfg, dom, lp, &ranges) {
            ranges.counters.insert(lo, (r, body, false, false));
            ranges.counters.insert(hi, (r, body, true, false));
        }
    }
    // LoopForest visits outer loops before their children.
    for lp in &loops.loops {
        // Inner triangular loops and loops bounded by previously bounds-checked
        // endpoints inherit their incoming bounds on the entry edge only.
        if let Some((iv, r, body_only)) = counter_from(f, cfg, dom, lp, |v, bb| {
            let r = ranges.get(v, 12, bb)?;
            Some((r.lo.try_into().ok()?, r.hi.try_into().ok()?))
        }) && !ranges.counters.contains_key(&iv)
        {
            let br = &f.insts[f.blocks[lp.header.index()].last_inst.index()];
            ranges.counters.insert(
                iv,
                (r, BlockId::new(f.inst_raw_operands(br)[1]), false, body_only),
            );
            // Only record a relation if the subtraction is proven
            // nonnegative, representable, and uses exactly this delta.
            let cond = ValueId::new(f.inst_raw_operands(br)[0]);
            if !body_only
                && let Some((_, end)) = operands(f, cond, Opcode::ICmp)
                && let Some((n, d)) = operands(f, end, Opcode::Sub)
                && let Some((n, w)) = const_int_of(f, n)
                && n < sign_bit(w)
                && ranges
                    .get(d, 12, lp.header)
                    .is_some_and(|v| v.lo >= 0 && v.hi <= n as i128)
            {
                ranges.complements.insert(iv, (d, n as i128));
            }
        }
    }
    for lp in &loops.loops {
        if let Some((iv, body, start, pred)) = countdown(f, cfg, dom, lp)
            && let Some(init) = ranges.get(start, 12, pred)
            && init.lo >= 0
        {
            ranges
                .counters
                .insert(iv, (Interval { lo: 0, hi: init.hi }, body, true, false));
        }
    }
    if candidates
        .iter()
        .any(|&(id, _, _)| f.insts[id.index()].op == Opcode::SDiv)
    {
        halving::infer(&mut ranges, cfg, loops);
    }
    let proven: Vec<_> = bounds
        .into_iter()
        .filter_map(|(id, v, n, bb)| {
            ranges
                .get(v, 12, bb)
                .is_some_and(|r| r.lo >= 0 && r.hi < n)
                .then_some(id)
        })
        .collect();
    // Signed remainder needs truncation toward zero for negative inputs.
    // When a quotient is also needed in this block, compute it once.
    let mut quotients = FxHashMap::default();
    for (order, &(id, lhs, k)) in candidates.iter().enumerate() {
        if f.insts[id.index()].op == Opcode::SDiv {
            quotients
                .entry((f.inst_links[id.index()].block, lhs, k))
                .or_insert((order, id));
        }
    }
    let mut rewrites = Vec::new();
    for (order, (id, lhs, k)) in candidates.into_iter().enumerate() {
        if ranges
            .get(lhs, 12, f.inst_links[id.index()].block)
            .is_some_and(|r| r.lo >= 0)
        {
            rewrites.push((id, lhs, k, None));
        } else if f.insts[id.index()].op == Opcode::SRem {
            let key = (f.inst_links[id.index()].block, lhs, k);
            if let Some((div_order, div)) = quotients.get_mut(&key) {
                let before = order < *div_order;
                if before {
                    *div_order = order;
                }
                rewrites.push((id, lhs, k, Some((*div, before))));
            }
        }
    }
    let mut folded = false;
    for id in tests {
        folded |= fold_remainder_test(f, id).is_some();
    }
    for &id in &proven {
        let i = &mut f.insts[id.index()];
        i.op = Opcode::ConstInt;
        i.ops_start = f.aux_consts.len() as u32;
        i.aux = 0;
        i.ops_len = 0;
        f.aux_consts.push(wz_ir::ConstData::Int(1));
        f.values[i.result.index()].flags = ValueFlags::CONST;
    }
    for &(id, lhs, k, shared) in &rewrites {
        let ty = f.value_type(lhs).unwrap();
        let (op, rhs) = if let Some((div, move_earlier)) = shared {
            let mut quotient = f.insts[div.index()];
            let q = quotient.result;
            if move_earlier {
                // Positive constant divisors >1 cannot trap. Use the
                // remainder's operands, which already dominate this site.
                let args = f.inst_raw_operands(&f.insts[id.index()]).to_vec();
                (quotient.ops_start, quotient.ops_len) = f.push_operands(&args);
                f.unlink_inst(div);
                let new = f.insert_inst_before(id, quotient);
                f.values[q.index()].def = new.raw();
            }
            let shift = insert_const_int_before(f, id, ty, u128::from(k.trailing_zeros()));
            (Opcode::Sub, insert(f, id, Opcode::Shl, ty, q, shift))
        } else if f.insts[id.index()].op == Opcode::SDiv {
            (
                Opcode::LShr,
                insert_const_int_before(f, id, ty, u128::from(k.trailing_zeros())),
            )
        } else {
            (Opcode::And, insert_const_int_before(f, id, ty, k - 1))
        };
        let (ops_start, ops_len) = f.push_operands(&[lhs.raw(), rhs.raw()]);
        let inst = &mut f.insts[id.index()];
        inst.op = op;
        inst.ops_start = ops_start;
        inst.ops_len = ops_len;
    }
    folded || descending_changed || !rewrites.is_empty() || !proven.is_empty()
}

fn insert(
    f: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    x: ValueId,
    y: ValueId,
) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(&[x.raw(), y.raw()]);
    f.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start,
            ops_len,
        },
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, ModuleBuilder};
    use wz_target::TargetSpec;

    #[test]
    fn strict_edges_narrow_a_counter_only_inside_the_body() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for down in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("endpoints", vec![], vec![TypeId::I1], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [pre, h, body, end] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let zero = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let n = b.const_int(i, 32);
            let bound = b.const_int(i, 64);
            b.jump(h);
            b.switch_to_block(h);
            let (ix, iv) = b.phi(i, &[(pre, if down { n } else { zero })]);
            let c = if down {
                b.icmp(ICmpPred::Sgt, iv, zero)
            } else {
                b.icmp(ICmpPred::Slt, iv, n)
            };
            b.branch(c, body, end);
            b.switch_to_block(body);
            let index = if down { b.sub(iv, one) } else { iv };
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, index, one);
            let inside = b.icmp(ICmpPred::Ult, offset, bound);
            let next = if down { index } else { b.add(iv, one) };
            b.add_phi_incoming(ix, body, next);
            b.jump(h);
            b.switch_to_block(end);
            let index = if down { b.sub(iv, one) } else { iv };
            let exit_check = b.icmp(ICmpPred::Ult, index, n);
            b.ret(&[exit_check]);
            b.finish();
            let m = mb.finish();
            let after = diff_check_pass(
                &m,
                &RangeInclusiveOptPass,
                id,
                &[],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(const_int_of(f, inside), Some((1, 1)));
            assert_ne!(const_int_of(f, exit_check), Some((1, 1)));
        }
    }

    #[test]
    fn bisection_midpoint_excludes_the_upper_endpoint_only_within_the_loop() {
        use wz_ir::InterpValue;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for (start, end, delta, divisor, safe) in [
            (0, 32, 1, 2, true),
            (0, 32, 0, 2, true),
            (3, 26, 0, 2, true),
            (13, 31, 1, 2, true),
            (0, 1 << 62, 1, 2, true),
            (0, (1 << 62) + 1, 1, 2, false),
            (0, 32, 2, 2, false),
            (0, 32, 1, 3, false),
            (u64::MAX as u128, 32, 1, 2, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("bisect", vec![i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [entry, h, body, back, out, fail] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let x = b.param(0);
            let l = b.const_int(i, start);
            let r = b.const_int(i, end);
            let step = b.const_int(i, delta);
            let d = b.const_int(i, divisor);
            b.jump(h);
            b.switch_to_block(h);
            let (a, lo) = b.phi(i, &[(entry, l)]);
            let (z, hi) = b.phi(i, &[(entry, r)]);
            let lower = if delta == 0 {
                let one = b.const_int(i, 1);
                b.add(lo, one)
            } else {
                lo
            };
            let test = b.icmp(ICmpPred::Slt, lower, hi);
            b.branch(test, body, out);
            b.switch_to_block(body);
            let sum = b.add(lo, hi);
            let mid = b.binop(Opcode::SDiv, InstFlags::NONE, sum, d);
            let check = b.icmp(ICmpPred::Ult, mid, r);
            b.branch(check, back, fail);
            b.switch_to_block(back);
            let advance = if delta == 0 { mid } else { b.add(mid, step) };
            let cmp = b.icmp(ICmpPred::Slt, mid, x);
            let nl = b.select(cmp, advance, lo);
            let nh = b.select(cmp, hi, mid);
            b.add_phi_incoming(a, back, nl);
            b.add_phi_incoming(z, back, nh);
            b.jump(h);
            b.switch_to_block(fail);
            b.ret(&[r]);
            b.switch_to_block(out);
            b.ret(&[lo]);
            b.finish();
            let module = m.finish();
            // Malformed recurrences need not terminate. Only execute the
            // bounded examples and check rejection structurally otherwise.
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut after = module.clone();
            let fun = after.defined_func_mut(id).unwrap();
            let graph = CfgInfo::compute(fun);
            let dom = DomTree::compute(fun, &graph);
            let loops = LoopForest::compute(fun, &graph, &dom);
            simplify(fun, &graph, &dom, &loops);
            assert_eq!(const_int_of(fun, check) == Some((1, 1)), safe);
            wz_ir::verify_module(&after).unwrap();
            if safe {
                for key in [-1, 0, 13, 15, 31, 32, i64::MAX] {
                    diff_check_pass(
                        &module,
                        &RangeInclusiveOptPass,
                        id,
                        &[InterpValue::i64(key)],
                        cfg.clone(),
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }

    #[test]
    fn guarded_endpoints_eliminate_in_loop_bounds_check() {
        use wz_ir::InterpValue;
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let i = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("span", vec![i, i], vec![i], CallingConv::Rust);
        let in_loop_chk;
        {
            let mut b = mb.build_function(id);
            let [entry, ok1, ok2, hdr, body, exit, panic] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let start = b.param(0);
            let end = b.param(1);
            let n = b.const_int(i, 8192);
            let one = b.const_int(i, 1);
            let zero = b.const_int(i, 0);
            let c1 = b.icmp(ICmpPred::Ult, start, n);
            b.branch(c1, ok1, panic);
            b.switch_to_block(ok1);
            let c2 = b.icmp(ICmpPred::Ult, end, n);
            b.branch(c2, ok2, panic);
            b.switch_to_block(ok2);
            let init_j = b.add(start, one);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (j_id, j) = b.phi(i, &[(ok2, init_j)]);
            let (s_id, s) = b.phi(i, &[(ok2, zero)]);
            let more = b.icmp(ICmpPred::Slt, j, end);
            b.branch(more, body, exit);
            b.switch_to_block(body);
            in_loop_chk = b.icmp(ICmpPred::Ult, j, n);
            let s2 = b.add(s, j);
            let j2 = b.add(j, one);
            b.add_phi_incoming(j_id, body, j2);
            b.add_phi_incoming(s_id, body, s2);
            b.branch(in_loop_chk, hdr, panic);
            b.switch_to_block(exit);
            b.ret(&[s]);
            b.switch_to_block(panic);
            b.ret(&[n]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for args in [[0, 10], [8191, 8191], [5, 5], [100, 50], [9000, 10]] {
            let after = diff_check_pass(
                &m,
                &RangeInclusiveOptPass,
                id,
                &args.map(InterpValue::i64),
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                const_int_of(f, in_loop_chk),
                Some((1, 1)),
                "j in (start+1)..end with guarded start, end < 8192 must fold j <u 8192 to true"
            );
        }
    }

    #[test]
    fn wider_dominating_guard_never_widens_tighter_inferred_stencil_range() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let i = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("stencil_bce", vec![], vec![i], CallingConv::Rust);
        let chk_up;
        let chk_dn;
        {
            let mut b = mb.build_function(id);
            let [entry, y_hdr, x_pre, x_hdr, ok_i, ok_up, ok_dn, x_done, exit, panic] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let c1 = b.const_int(i, 1);
            let c63 = b.const_int(i, 63);
            let c64 = b.const_int(i, 64);
            let c4096 = b.const_int(i, 4096);
            let zero = b.const_int(i, 0);
            b.jump(y_hdr);
            b.switch_to_block(y_hdr);
            let (y_id, y) = b.phi(i, &[(entry, c1)]);
            let (acc_y_id, acc_y) = b.phi(i, &[(entry, zero)]);
            let y_ok = b.icmp(ICmpPred::Slt, y, c63);
            b.branch(y_ok, x_pre, exit);
            b.switch_to_block(x_pre);
            b.jump(x_hdr);
            b.switch_to_block(x_hdr);
            let (x_id, x) = b.phi(i, &[(x_pre, c1)]);
            let (acc_x_id, acc_x) = b.phi(i, &[(x_pre, acc_y)]);
            let x_ok = b.icmp(ICmpPred::Slt, x, c63);
            b.branch(x_ok, ok_i, x_done);
            b.switch_to_block(ok_i);
            let row = b.mul(y, c64);
            let idx = b.add(row, x);
            let chk_i = b.icmp(ICmpPred::Ult, idx, c4096);
            b.branch(chk_i, ok_up, panic);
            b.switch_to_block(ok_up);
            let up = b.sub(idx, c64);
            chk_up = b.icmp(ICmpPred::Ult, up, c4096);
            b.branch(chk_up, ok_dn, panic);
            b.switch_to_block(ok_dn);
            let dn = b.add(idx, c64);
            chk_dn = b.icmp(ICmpPred::Ult, dn, c4096);
            let acc2 = b.add(acc_x, dn);
            let x2 = b.add(x, c1);
            b.add_phi_incoming(x_id, ok_dn, x2);
            b.add_phi_incoming(acc_x_id, ok_dn, acc2);
            b.branch(chk_dn, x_hdr, panic);
            b.switch_to_block(x_done);
            let y2 = b.add(y, c1);
            b.add_phi_incoming(y_id, x_done, y2);
            b.add_phi_incoming(acc_y_id, x_done, acc_x);
            b.jump(y_hdr);
            b.switch_to_block(exit);
            b.ret(&[acc_y]);
            b.switch_to_block(panic);
            b.ret(&[c4096]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &RangeInclusiveOptPass, id, &[], cfg, InterpConfig::default())
            .unwrap();
        let f = after.defined_func(id).unwrap();
        assert_eq!(const_int_of(f, chk_up), Some((1, 1)));
        assert_eq!(const_int_of(f, chk_dn), Some((1, 1)));
    }
}

#[cfg(test)]
#[path = "index_ranges/derived_tests.rs"]
mod derived_tests;
