//! Zero-bloat deterministic unsigned SSA difference-constraint and structural bounds prover.
//!
//! Collects dominating non-critical `Branch` unsigned inequalities (`<u`, `<=u`, `>u`, `>=u`,
//! `==`, `!= 0`) plus global SSA structural invariants (`And`, `URem`, fused `x - (x/d)*d`,
//! `LShr`, unsigned `Select` min/max, wrap-safe `Add`/`Sub` by small constants, and exact
//! bitset `div_ceil(2^k)` / `ceil_shr`), then runs bounded 4-hop / 24-node zero-allocation
//! difference-constraint queries (`u(a) - u(b) <= c` in `i128` for equal integer widths
//! `2 <= w <= 64`) to fold dominated redundant bounds checks (`ICmp`) and unsigned
//! `*Overflow` flag extracts (`ExtractResult(AddOverflow|SubOverflow, 1) -> false`).

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, insert_const_int_before, mask_bits,
};

use super::invert_pred;

const MAX_HOPS: u8 = 4;
const MAX_VISITED: usize = 24;
const MAX_BLOCKS: usize = 4096;

/// Directed unsigned difference constraint: `u(from) - u(to) <= weight` whenever
/// `guard_bb` dominates the query block and `req_nonzero` (if any) is proven non-zero there.
#[derive(Copy, Clone, Debug)]
struct DiffEdge {
    to: ValueId,
    weight: i128,
    guard_bb: BlockId,
    req_nonzero: Option<ValueId>,
    /// `to` is `from + c` marked as never wrapping. That mark says something about the sum alone:
    /// it may sit behind the very overflow check it is asked to remove, so `from` is not bounded
    /// until the sum itself is used.
    from_nuw_sum: bool,
}

/// Non-zero proof guard: `val != 0` holds at any block `bb` where `guard_bb` dominates `bb`
/// (strictly when `strict == true`, preventing same-block pre-trap reordering).
#[derive(Copy, Clone, Debug)]
struct NonZeroGuard {
    guard_bb: BlockId,
    strict: bool,
}

#[inline]
fn int_width_2_64(func: &Function, v: ValueId) -> Option<u8> {
    let w = func.value_type(v)?.int_bits()?;
    (2..=64).contains(&w).then_some(w)
}

#[inline]
fn def_inst(func: &Function, v: ValueId) -> Option<&Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize)
}

/// Unwraps `Not(x)` and `Xor(x, 1)` up to 2 levels, returning `(inner, inverted)`.
fn unwrap_bool_neg(func: &Function, mut cond: ValueId) -> (ValueId, bool) {
    let mut inv = false;
    for _ in 0..2 {
        let Some(inst) = def_inst(func, cond) else {
            break;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Not if ops.len() == 1 => {
                cond = ValueId::new(ops[0]);
                inv = !inv;
            }
            Opcode::Xor if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
                    cond = a;
                    inv = !inv;
                } else if const_int_of(func, a).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
                    cond = b;
                    inv = !inv;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (cond, inv)
}

/// Extracts `(lhs, rhs, pred, width)` from an `ICmp` on equal-width `2..=64`-bit integers.
fn extract_int_icmp(func: &Function, inst: &Inst) -> Option<(ValueId, ValueId, ICmpPred, u8)> {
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
    let w = int_width_2_64(func, lhs)?;
    if int_width_2_64(func, rhs) != Some(w) {
        return None;
    }
    Some((lhs, rhs, pred, w))
}

/// Matches `Add(x, c)` or `ExtractResult(AddOverflow(x, c), 0)` for `1 <= c <= 8`.
/// Returns `(base_x, c, is_nuw)`.
fn match_add_small_const(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, i128, bool)> {
    let inst = def_inst(func, v)?;
    let (op, flags, ops) = match inst.op {
        Opcode::Add => (Opcode::Add, inst.flags, func.inst_raw_operands(inst)),
        Opcode::ExtractResult if inst.aux == 0 => {
            let eops = func.inst_raw_operands(inst);
            let ov = def_inst(func, ValueId::new(*eops.first()?))?;
            if ov.op != Opcode::AddOverflow {
                return None;
            }
            (Opcode::AddOverflow, InstFlags::NONE, func.inst_raw_operands(ov))
        }
        _ => return None,
    };
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let is_nuw = op == Opcode::Add && flags.contains(InstFlags::NUW);
    if let Some((k, kw)) = const_int_of(func, b)
        && kw == w
        && (1..=8).contains(&k)
    {
        return Some((a, k as i128, is_nuw));
    }
    if let Some((k, kw)) = const_int_of(func, a)
        && kw == w
        && (1..=8).contains(&k)
    {
        return Some((b, k as i128, is_nuw));
    }
    None
}

/// Matches `Sub(x, c)`, `ExtractResult(SubOverflow(x, c), 0)`, or `Add(x, mask(-c, w))`
/// for `1 <= c <= 8`. Returns `(base_x, c, is_nuw)`.
fn match_sub_small_const(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, i128, bool)> {
    let inst = def_inst(func, v)?;
    let all_ones = mask_bits(u128::MAX, w);
    match inst.op {
        Opcode::Sub => {
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (k, kw) = const_int_of(func, b)?;
            if kw == w && (1..=8).contains(&k) {
                return Some((a, k as i128, inst.flags.contains(InstFlags::NUW)));
            }
            None
        }
        Opcode::ExtractResult if inst.aux == 0 => {
            let eops = func.inst_raw_operands(inst);
            let ov = def_inst(func, ValueId::new(*eops.first()?))?;
            if ov.op != Opcode::SubOverflow {
                return None;
            }
            let ops = func.inst_raw_operands(ov);
            if ops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (k, kw) = const_int_of(func, b)?;
            if kw == w && (1..=8).contains(&k) {
                return Some((a, k as i128, false));
            }
            None
        }
        Opcode::Add => {
            // Canonicalized `x - c` as `Add(x, 2^w - c)`. Never NUW for non-zero `x`.
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            for (x, cand) in [(a, b), (b, a)] {
                if let Some((k, kw)) = const_int_of(func, cand)
                    && kw == w
                {
                    let neg_c = all_ones.wrapping_sub(k).wrapping_add(1) & all_ones;
                    if (1..=8).contains(&neg_c) {
                        return Some((x, neg_c as i128, false));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Matches `LShr(base, const_k)` with `1 <= k < w`.
fn match_lshr_const(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, u8)> {
    let inst = def_inst(func, v)?;
    if inst.op != Opcode::LShr {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let (base, sh) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let (k, _) = const_int_of(func, sh)?;
    if k >= 1 && k < u128::from(w) && int_width_2_64(func, base) == Some(w) {
        Some((base, k as u8))
    } else {
        None
    }
}

/// Matches `cond` testing whether `(n & mask) != 0` (`true_when_nonzero = true`)
/// or `(n & mask) == 0` (`true_when_nonzero = false`), where `mask == (1 << k) - 1`.
fn match_low_bits_zero_test(
    func: &Function,
    cond: ValueId,
    n: ValueId,
    k: u8,
    w: u8,
) -> Option<bool> {
    let (inner, inv) = unwrap_bool_neg(func, cond);
    let inst = def_inst(func, inner)?;
    let (lhs, rhs, pred, cw) = extract_int_icmp(func, inst)?;
    if cw != w {
        return None;
    }
    // Normalize to `cmp(expr, 0)` with predicate testing nonzero (`true`) vs zero (`false`).
    let (expr, nonzero_when_true) = match (const_int_of(func, lhs), const_int_of(func, rhs)) {
        (None, Some((0, _))) => match pred {
            ICmpPred::Ne | ICmpPred::Ugt => (lhs, true),
            ICmpPred::Eq | ICmpPred::Ule => (lhs, false),
            _ => return None,
        },
        (Some((0, _)), None) => match pred {
            ICmpPred::Ne | ICmpPred::Ult => (rhs, true),
            ICmpPred::Eq | ICmpPred::Uge => (rhs, false),
            _ => return None,
        },
        _ => return None,
    };

    let mask = (1u128 << k) - 1;
    let rem_inst = def_inst(func, expr)?;
    let rops = func.inst_raw_operands(rem_inst);
    if rops.len() < 2 {
        return None;
    }
    let matches_rem = match rem_inst.op {
        Opcode::And => {
            let (a, b) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
            (a == n && const_int_of(func, b).is_some_and(|(c, _)| c == mask))
                || (b == n && const_int_of(func, a).is_some_and(|(c, _)| c == mask))
        }
        Opcode::URem => {
            let (a, b) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
            a == n && const_int_of(func, b).is_some_and(|(c, _)| c == (1u128 << k))
        }
        _ => false,
    };
    matches_rem.then_some(nonzero_when_true ^ inv)
}

/// Matches `words == ceil(n / 2^k)` (`1 <= k < w`) across standard Rust `div_ceil(2^k)`
/// lowerings:
/// 1. `Add(LShr(n, k), ZExt((n & mask) != 0))`
/// 2. `Select((n & mask) == 0, LShr(n, k), LShr(n, k) + 1)` (or inverted with `!= 0`)
/// 3. `LShr(Add_nuw(n, mask), k)`
fn match_ceil_shr(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, u8)> {
    let inst = def_inst(func, v)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            for (d_val, z_val) in [(a, b), (b, a)] {
                let Some((n, k)) = match_lshr_const(func, d_val, w) else {
                    continue;
                };
                let Some(zinst) = def_inst(func, z_val) else {
                    continue;
                };
                if zinst.op != Opcode::ZExt {
                    continue;
                }
                let zops = func.inst_raw_operands(zinst);
                let Some(&raw_cond) = zops.first() else {
                    continue;
                };
                let cond = ValueId::new(raw_cond);
                if func.value_type(cond) == Some(TypeId::I1)
                    && match_low_bits_zero_test(func, cond, n, k, w) == Some(true)
                {
                    return Some((n, k));
                }
            }
            None
        }
        Opcode::Select if ops.len() >= 3 => {
            let (cond, tv, fv) = (
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
            );
            // Case A: true arm = d + 1, false arm = d, cond = (n & mask) != 0.
            if let Some((n, k)) = match_lshr_const(func, fv, w)
                && match_add_small_const(func, tv, w).is_some_and(|(x, c, _)| x == fv && c == 1)
                && match_low_bits_zero_test(func, cond, n, k, w) == Some(true)
            {
                return Some((n, k));
            }
            // Case B: true arm = d, false arm = d + 1, cond = (n & mask) == 0.
            if let Some((n, k)) = match_lshr_const(func, tv, w)
                && match_add_small_const(func, fv, w).is_some_and(|(x, c, _)| x == tv && c == 1)
                && match_low_bits_zero_test(func, cond, n, k, w) == Some(false)
            {
                return Some((n, k));
            }
            None
        }
        Opcode::LShr => {
            let (added, k) = match_lshr_const(func, v, w)?;
            let ainst = def_inst(func, added)?;
            if ainst.op != Opcode::Add || !ainst.flags.contains(InstFlags::NUW) {
                return None;
            }
            let aops = func.inst_raw_operands(ainst);
            if aops.len() < 2 {
                return None;
            }
            let mask = (1u128 << k) - 1;
            let (a, b) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            if const_int_of(func, b).is_some_and(|(c, _)| c == mask) {
                return Some((a, k));
            }
            if const_int_of(func, a).is_some_and(|(c, _)| c == mask) {
                return Some((b, k));
            }
            None
        }
        _ => None,
    }
}

/// Matches fused unsigned remainder `Sub(x, Mul(UDiv(x, d), d))` (either `Mul` order).
/// Returns `(x, d, udiv_bb)`.
fn match_fused_urem(func: &Function, inst: &Inst, w: u8) -> Option<(ValueId, ValueId, BlockId)> {
    if inst.op != Opcode::Sub {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let (x, prod) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let pinst = def_inst(func, prod)?;
    if pinst.op != Opcode::Mul {
        return None;
    }
    let pops = func.inst_raw_operands(pinst);
    if pops.len() < 2 {
        return None;
    }
    let (m0, m1) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
    for (q_cand, d_cand) in [(m0, m1), (m1, m0)] {
        let Some(qmeta) = func.value_meta(q_cand) else {
            continue;
        };
        if qmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let Some(qinst) = func.insts.get(qmeta.def as usize) else {
            continue;
        };
        if qinst.op != Opcode::UDiv {
            continue;
        }
        let qops = func.inst_raw_operands(qinst);
        if qops.len() >= 2
            && ValueId::new(qops[0]) == x
            && ValueId::new(qops[1]) == d_cand
            && int_width_2_64(func, d_cand) == Some(w)
        {
            let udiv_bb = func.inst_links[qmeta.def as usize].block;
            if udiv_bb.is_valid() {
                return Some((x, d_cand, udiv_bb));
            }
        }
    }
    None
}

/// Classifies `Select(ICmp(pred, l, r), tv, fv)` as unsigned min or max of `(tv, fv)`.
/// Returns `Some((true_is_min, a, b))`.
fn match_unsigned_minmax_select(func: &Function, inst: &Inst, w: u8) -> Option<(bool, ValueId, ValueId)> {
    if inst.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 3 {
        return None;
    }
    let (cond, tv, fv) = (
        ValueId::new(ops[0]),
        ValueId::new(ops[1]),
        ValueId::new(ops[2]),
    );
    if tv == fv {
        return None;
    }
    let cinst = def_inst(func, cond)?;
    let (l, r, pred, cw) = extract_int_icmp(func, cinst)?;
    if cw != w {
        return None;
    }
    let is_min = if (l, r) == (tv, fv) {
        match pred {
            ICmpPred::Ult | ICmpPred::Ule => true,
            ICmpPred::Ugt | ICmpPred::Uge => false,
            _ => return None,
        }
    } else if (l, r) == (fv, tv) {
        match pred {
            ICmpPred::Ugt | ICmpPred::Uge => true,
            ICmpPred::Ult | ICmpPred::Ule => false,
            _ => return None,
        }
    } else {
        return None;
    };
    Some((is_min, tv, fv))
}

struct DiffProver<'a> {
    func: &'a Function,
    dom: &'a DomTree,
    edges: FxHashMap<ValueId, Vec<DiffEdge>>,
    nonzero: FxHashMap<ValueId, Vec<NonZeroGuard>>,
    const_hi: FxHashMap<ValueId, Vec<(BlockId, u128)>>,
    ceil_shrs: FxHashMap<ValueId, (ValueId, u8)>,
}

impl<'a> DiffProver<'a> {
    fn new(func: &'a Function, dom: &'a DomTree) -> Self {
        Self {
            func,
            dom,
            edges: FxHashMap::default(),
            nonzero: FxHashMap::default(),
            const_hi: FxHashMap::default(),
            ceil_shrs: FxHashMap::default(),
        }
    }

    #[inline]
    fn add_edge(&mut self, from: ValueId, to: ValueId, weight: i128, guard_bb: BlockId, req_nonzero: Option<ValueId>) {
        self.push_edge(from, DiffEdge { to, weight, guard_bb, req_nonzero, from_nuw_sum: false });
    }

    /// Relates `x` to `sum = x + c`, where the addition is marked as never wrapping.
    fn add_nuw_sum(&mut self, x: ValueId, sum: ValueId, c: i128, guard_bb: BlockId) {
        let to_sum = DiffEdge { to: sum, weight: -c, guard_bb, req_nonzero: None, from_nuw_sum: true };
        self.push_edge(x, to_sum);
        self.add_edge(sum, x, c, guard_bb, None);
    }

    fn push_edge(&mut self, from: ValueId, edge: DiffEdge) {
        if from == edge.to {
            return;
        }
        let list = self.edges.entry(from).or_default();
        if list.len() < 16 {
            list.push(edge);
        }
    }

    #[inline]
    fn add_nonzero(&mut self, v: ValueId, guard_bb: BlockId, strict: bool) {
        let list = self.nonzero.entry(v).or_default();
        if list.len() < 8 {
            list.push(NonZeroGuard { guard_bb, strict });
        }
    }

    fn record_rel_guard(&mut self, a: ValueId, b: ValueId, pred: ICmpPred, gbb: BlockId) {
        if a == b {
            return;
        }
        match pred {
            ICmpPred::Ult => {
                // a <u b => u(a) - u(b) <= -1, and b >= 1.
                self.add_edge(a, b, -1, gbb, None);
                self.add_nonzero(b, gbb, false);
            }
            ICmpPred::Ule => {
                self.add_edge(a, b, 0, gbb, None);
            }
            ICmpPred::Ugt => {
                self.add_edge(b, a, -1, gbb, None);
                self.add_nonzero(a, gbb, false);
            }
            ICmpPred::Uge => {
                self.add_edge(b, a, 0, gbb, None);
            }
            ICmpPred::Eq => {
                self.add_edge(a, b, 0, gbb, None);
                self.add_edge(b, a, 0, gbb, None);
            }
            _ => {}
        }
    }

    fn record_const_guard(&mut self, val: ValueId, pred: ICmpPred, c: u128, w: u8, gbb: BlockId) {
        let sign_bit = 1u128 << (w - 1);
        let is_nonneg_nonzero = match pred {
            ICmpPred::Ne => c == 0,
            ICmpPred::Ugt => true,
            ICmpPred::Uge => c >= 1,
            ICmpPred::Eq => c >= 1,
            ICmpPred::Sgt => c < sign_bit,
            ICmpPred::Sge => c >= 1 && c < sign_bit,
            _ => false,
        };
        if is_nonneg_nonzero {
            self.add_nonzero(val, gbb, false);
        }
        let hi_opt = match pred {
            ICmpPred::Ult if c > 0 => Some(c - 1),
            ICmpPred::Ule => Some(c),
            ICmpPred::Eq => Some(c),
            _ => None,
        };
        if let Some(hi) = hi_opt {
            let list = self.const_hi.entry(val).or_default();
            if list.len() < 8 {
                list.push((gbb, hi));
            }
        }
    }

    fn dom_const_hi(&self, v: ValueId, bb: BlockId) -> Option<u128> {
        let mut best: Option<u128> = self.func.value_range(v).map(|vr| vr.hi);
        if let Some(entries) = self.const_hi.get(&v) {
            for &(gbb, hi) in entries {
                if self.dom.dominates(gbb, bb) {
                    best = Some(best.map_or(hi, |cur| cur.min(hi)));
                }
            }
        }
        best
    }

    fn is_nonzero(&self, v: ValueId, bb: BlockId) -> bool {
        if const_int_of(self.func, v).is_some_and(|(k, _)| k != 0) {
            return true;
        }
        if self.func.value_range(v).is_some_and(|vr| vr.lo >= 1) {
            return true;
        }
        if let Some(guards) = self.nonzero.get(&v)
            && guards.iter().any(|g| {
                if g.strict {
                    g.guard_bb != bb && self.dom.dominates(g.guard_bb, bb)
                } else {
                    self.dom.dominates(g.guard_bb, bb)
                }
            })
        {
            return true;
        }
        if let Some(inst) = def_inst(self.func, v) {
            let ops = self.func.inst_raw_operands(inst);
            if inst.op == Opcode::Or && ops.len() >= 2 {
                if const_int_of(self.func, ValueId::new(ops[0])).is_some_and(|(k, _)| k != 0)
                    || const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(k, _)| k != 0)
                {
                    return true;
                }
            } else if inst.op == Opcode::Add
                && inst.flags.contains(InstFlags::NUW)
                && ops.len() >= 2
                && (const_int_of(self.func, ValueId::new(ops[0])).is_some_and(|(k, _)| k != 0)
                    || const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(k, _)| k != 0))
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn edge_active(&self, e: DiffEdge, bb: BlockId) -> bool {
        self.dom.dominates(e.guard_bb, bb)
            && e.req_nonzero.is_none_or(|nz| self.is_nonzero(nz, bb))
    }

    /// Bounded 4-hop / 24-node zero-allocation BFS computing the tightest provable `w`
    /// such that `u(src) - u(dst) <= w` at block `bb`.
    fn bfs_diff(&self, src: ValueId, dst: ValueId, bb: BlockId) -> Option<i128> {
        if src == dst {
            return Some(0);
        }
        if !self.edges.contains_key(&src) {
            return None;
        }
        let mut nodes = [(ValueId::INVALID, i128::MAX, 0u8); MAX_VISITED];
        nodes[0] = (src, 0, 0);
        let mut count = 1usize;
        let mut best_dst: Option<i128> = None;

        let mut head = 0usize;
        while head < count {
            let (cur, cur_w, hops) = nodes[head];
            head += 1;
            if hops >= MAX_HOPS {
                continue;
            }
            let Some(adj) = self.edges.get(&cur) else {
                continue;
            };
            for &e in adj {
                if !self.edge_active(e, bb) {
                    continue;
                }
                let next_w = cur_w.saturating_add(e.weight);
                if e.to == dst {
                    best_dst = Some(match best_dst {
                        Some(prev) => prev.min(next_w),
                        None => next_w,
                    });
                    if next_w <= -2 {
                        return best_dst;
                    }
                    continue;
                }
                if hops + 1 >= MAX_HOPS {
                    continue;
                }
                if let Some(pos) = (0..count).find(|&i| nodes[i].0 == e.to) {
                    if next_w < nodes[pos].1 {
                        nodes[pos].1 = next_w;
                        nodes[pos].2 = nodes[pos].2.min(hops + 1);
                    }
                } else if count < MAX_VISITED {
                    nodes[count] = (e.to, next_w, hops + 1);
                    count += 1;
                }
            }
        }
        best_dst
    }

    /// Returns `true` if `u(x) <= MAX_W - c` is proven at `bb` (so unsigned `x + c` cannot wrap).
    fn is_below_max_by(&self, x: ValueId, c: i128, bb: BlockId, w: u8) -> bool {
        let max_w = mask_bits(u128::MAX, w);
        if c <= 0 {
            return true;
        }
        if let Some(vr) = self.func.value_range(x)
            && vr.hi <= max_w.saturating_sub(c as u128)
        {
            return true;
        }
        // Any valid outgoing edge `x -> z` with weight <= -c proves `u(x) + c <= u(z) <= MAX_W`.
        if let Some(adj) = self.edges.get(&x) {
            for &e in adj {
                if e.weight <= -c && !e.from_nuw_sum && self.edge_active(e, bb) {
                    return true;
                }
            }
        }
        false
    }

    /// Proves `u(src) - u(dst) <= res` with `res <= goal` (`goal <= 0`), combining the
    /// difference graph with wrap-safe `Add`/`Sub` lifting and exact bitset `ceil_shr`.
    fn prove_diff_goal(
        &self,
        src: ValueId,
        dst: ValueId,
        bb: BlockId,
        w: u8,
        goal: i128,
    ) -> Option<i128> {
        if let Some(d) = self.bfs_diff(src, dst, bb)
            && d <= goal
        {
            return Some(d);
        }

        // Exact bitset theorem: `x <u n => (x >> k) <u ceil(n / 2^k)` for all `1 <= k < w`.
        if let Some(&(n, k_dst)) = self.ceil_shrs.get(&dst)
            && let Some((x, k_src)) = match_lshr_const(self.func, src, w)
            && k_src == k_dst
            && self.bfs_diff(x, n, bb).is_some_and(|d| d <= -1)
            && -1 <= goal
        {
            return Some(-1);
        }

        // Wrap-safe `src = Add(x, c)` with `goal <= 0`:
        // `u(x) - u(dst) <= goal - c <= -c` proves `u(x) <= MAX_W - c` (no wrap!)
        // and `u(x + c) - u(dst) <= goal`.
        if goal <= 0
            && let Some((x, c, _)) = match_add_small_const(self.func, src, w)
            && let Some(d) = self.bfs_diff(x, dst, bb)
            && d <= goal - c
        {
            return Some(d + c);
        }

        // Wrap-safe `dst = Add(z, c)` when `z + c` is proven non-wrapping:
        if let Some((z, c, nuw)) = match_add_small_const(self.func, dst, w)
            && (nuw || self.is_below_max_by(z, c, bb, w))
        {
            if let Some(d) = self.bfs_diff(src, z, bb)
                && d - c <= goal
            {
                return Some(d - c);
            }
            // Same-offset monotonic step: `u(x) <= u(z) <= MAX_W - c` => neither wraps.
            if let Some((x, c2, _)) = match_add_small_const(self.func, src, w)
                && c2 == c
                && let Some(d) = self.bfs_diff(x, z, bb)
                && d <= 0
                && d <= goal
            {
                return Some(d);
            }
        }

        // Non-underflowing variable subtraction `src = Sub(a, b)`:
        // if `b <=u a`, then `u(a - b) <= u(a)` (and `< u(a)` if `b != 0`).
        if let Some(sinst) = def_inst(self.func, src)
            && sinst.op == Opcode::Sub
        {
            let sops = self.func.inst_raw_operands(sinst);
            if sops.len() >= 2 {
                let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                if const_int_of(self.func, b).is_none()
                    && (sinst.flags.contains(InstFlags::NUW)
                        || self.bfs_diff(b, a, bb).is_some_and(|d| d <= 0))
                {
                    let step = if self.is_nonzero(b, bb) { -1 } else { 0 };
                    if let Some(d) = self.bfs_diff(a, dst, bb)
                        && d + step <= goal
                    {
                        return Some(d + step);
                    }
                }
            }
        }

        None
    }

    fn eval_icmp(&self, lhs: ValueId, rhs: ValueId, pred: ICmpPred, w: u8, bb: BlockId) -> Option<bool> {
        // Non-zero constant-0 discharge (`x != 0`, `x == 0`, `x >u 0`, `x <=u 0`).
        match (const_int_of(self.func, lhs), const_int_of(self.func, rhs)) {
            (None, Some((0, _))) => {
                if self.is_nonzero(lhs, bb) {
                    return match pred {
                        ICmpPred::Eq | ICmpPred::Ule => Some(false),
                        ICmpPred::Ne | ICmpPred::Ugt => Some(true),
                        _ => None,
                    };
                }
                return None;
            }
            (Some((0, _)), None) => {
                if self.is_nonzero(rhs, bb) {
                    return match pred {
                        ICmpPred::Eq | ICmpPred::Uge => Some(false),
                        ICmpPred::Ne | ICmpPred::Ult => Some(true),
                        _ => None,
                    };
                }
                return None;
            }
            (None, Some((c, _))) => {
                // Non-underflowing variable subtraction `Sub(a, b)` against constant `c`:
                // if `b <=u a` and `u(a) <= hi`, then `u(a - b) <= hi` (and `< hi` if `b != 0`).
                if let Some(sinst) = def_inst(self.func, lhs)
                    && sinst.op == Opcode::Sub
                {
                    let sops = self.func.inst_raw_operands(sinst);
                    if sops.len() >= 2 {
                        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        if const_int_of(self.func, b).is_none()
                            && (sinst.flags.contains(InstFlags::NUW)
                                || self.bfs_diff(b, a, bb).is_some_and(|d| d <= 0))
                            && let Some(hi) = self.dom_const_hi(a, bb)
                        {
                            let eff_hi = if self.is_nonzero(b, bb) { hi.saturating_sub(1) } else { hi };
                            return match pred {
                                ICmpPred::Ult if eff_hi < c => Some(true),
                                ICmpPred::Ule if eff_hi <= c => Some(true),
                                ICmpPred::Ugt if eff_hi <= c => Some(false),
                                ICmpPred::Uge if eff_hi < c => Some(false),
                                _ => None,
                            };
                        }
                    }
                }
                return None;
            }
            (Some(_), None) => {
                return self.eval_icmp(rhs, lhs, super::swap_pred(pred), w, bb);
            }
            (Some(_), Some(_)) => return None,
            (None, None) => {}
        }

        if lhs == rhs {
            return None;
        }
        match pred {
            ICmpPred::Ult => {
                if self.prove_diff_goal(lhs, rhs, bb, w, -1).is_some() {
                    Some(true)
                } else if self.prove_diff_goal(rhs, lhs, bb, w, 0).is_some() {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ule => {
                if self.prove_diff_goal(lhs, rhs, bb, w, 0).is_some() {
                    Some(true)
                } else if self.prove_diff_goal(rhs, lhs, bb, w, -1).is_some() {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ugt => {
                if self.prove_diff_goal(rhs, lhs, bb, w, -1).is_some() {
                    Some(true)
                } else if self.prove_diff_goal(lhs, rhs, bb, w, 0).is_some() {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Uge => {
                if self.prove_diff_goal(rhs, lhs, bb, w, 0).is_some() {
                    Some(true)
                } else if self.prove_diff_goal(lhs, rhs, bb, w, -1).is_some() {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Eq => {
                if self.prove_diff_goal(lhs, rhs, bb, w, -1).is_some()
                    || self.prove_diff_goal(rhs, lhs, bb, w, -1).is_some()
                {
                    Some(false)
                } else if self.prove_diff_goal(lhs, rhs, bb, w, 0).is_some()
                    && self.prove_diff_goal(rhs, lhs, bb, w, 0).is_some()
                {
                    Some(true)
                } else {
                    None
                }
            }
            ICmpPred::Ne => {
                if self.prove_diff_goal(lhs, rhs, bb, w, -1).is_some()
                    || self.prove_diff_goal(rhs, lhs, bb, w, -1).is_some()
                {
                    Some(true)
                } else if self.prove_diff_goal(lhs, rhs, bb, w, 0).is_some()
                    && self.prove_diff_goal(rhs, lhs, bb, w, 0).is_some()
                {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn overflow_flag_proven_false(&self, ov_val: ValueId, bb: BlockId) -> bool {
        let Some(ov) = def_inst(self.func, ov_val) else {
            return false;
        };
        if ov.flags.contains(InstFlags::SIGNED) {
            return false;
        }
        let ops = self.func.inst_raw_operands(ov);
        if ops.len() < 2 {
            return false;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let Some(w) = int_width_2_64(self.func, a) else {
            return false;
        };
        if int_width_2_64(self.func, b) != Some(w) {
            return false;
        }
        match ov.op {
            Opcode::AddOverflow => {
                if let Some((c, _)) = const_int_of(self.func, b)
                    && (1..=8).contains(&c)
                    && self.is_below_max_by(a, c as i128, bb, w)
                {
                    return true;
                }
                if let Some((c, _)) = const_int_of(self.func, a)
                    && (1..=8).contains(&c)
                    && self.is_below_max_by(b, c as i128, bb, w)
                {
                    return true;
                }
                false
            }
            Opcode::SubOverflow => {
                if let Some((1, _)) = const_int_of(self.func, b) {
                    return self.is_nonzero(a, bb);
                }
                const_int_of(self.func, b).is_none()
                    && self.prove_diff_goal(b, a, bb, w, 0).is_some()
            }
            _ => false,
        }
    }
}

/// Folds dominated redundant unsigned bounds checks (`ICmp`) and unsigned `*Overflow`
/// overflow-flag extracts using a bounded SSA difference-constraint + structural prover.
pub(in crate::passes::cfg_simplify) fn prove_dominated_unsigned_relations(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
) -> bool {
    if func.blocks.is_empty() || func.blocks.len() > MAX_BLOCKS {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let entry_bb = BlockId::new(0);
    let mut prover = DiffProver::new(func, dom);

    // Phase 1: Collect dominating non-critical branch constraints and global SSA structural edges.
    let mut has_query_cand = false;
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::ICmp if inst.result.is_valid() => {
                    has_query_cand = true;
                }
                Opcode::ExtractResult if inst.result.is_valid() && inst.aux == 1 => {
                    has_query_cand = true;
                }
                _ => {}
            }

            if !inst.result.is_valid() {
                continue;
            }
            let Some(w) = int_width_2_64(func, inst.result) else {
                continue;
            };
            let res = inst.result;
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi if ops.len() == 4 => {
                    // Counted unit-step loop induction `iv = Phi(pre: start, latch: iv + 1)`
                    // bounded strictly below a non-negative constant `C <= 2^(w-1) - 1`:
                    // whenever a dominating guard proves `iv <u N` (`N <= 2^(w-1)`), iteration 0
                    // already ruled out `start < 0` or `start >= N`, so `0 <= start <= iv < C`
                    // (hence `start <=u iv` and `u(iv - start) <= u(iv) < N`).
                    let p0 = BlockId::new(ops[0]);
                    let v0 = ValueId::new(ops[1]);
                    let p1 = BlockId::new(ops[2]);
                    let v1 = ValueId::new(ops[3]);
                    let (start, latch_bb, step_v) = if match_add_small_const(func, v1, w)
                        .is_some_and(|(x, c, _)| x == res && c == 1)
                        && dom.dominates(bb, p1)
                        && !dom.dominates(bb, p0)
                    {
                        (v0, p1, v1)
                    } else if match_add_small_const(func, v0, w)
                        .is_some_and(|(x, c, _)| x == res && c == 1)
                        && dom.dominates(bb, p0)
                        && !dom.dominates(bb, p1)
                    {
                        (v1, p0, v0)
                    } else {
                        continue;
                    };
                    let sign_bit = 1u128 << (w - 1);
                    let mut bounded_nonneg = false;
                    // Check latch backedge (`step_v <s/u C`) or header guard (`iv <s/u C`).
                    for (cand_bb, cand_v) in [(latch_bb, step_v), (bb, res)] {
                        let t_id = func.blocks[cand_bb.index()].last_inst;
                        if t_id.is_invalid() {
                            continue;
                        }
                        let t = func.insts[t_id.index()];
                        if t.op != Opcode::Branch {
                            continue;
                        }
                        let tops = func.inst_raw_operands(&t);
                        if tops.len() < 3 || tops[1] == tops[2] {
                            continue;
                        }
                        let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
                        let (cond_val, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
                        let Some(cinst) = def_inst(func, cond_val) else {
                            continue;
                        };
                        let Some((cl, cr, raw_p, cw)) = extract_int_icmp(func, cinst) else {
                            continue;
                        };
                        if cw != w {
                            continue;
                        }
                        let back_on_true = if cand_bb == latch_bb {
                            t_bb == bb && f_bb != bb
                        } else {
                            dom.dominates(t_bb, latch_bb) && !dom.dominates(f_bb, latch_bb)
                        };
                        let back_on_false = if cand_bb == latch_bb {
                            f_bb == bb && t_bb != bb
                        } else {
                            dom.dominates(f_bb, latch_bb) && !dom.dominates(t_bb, latch_bb)
                        };
                        if !back_on_true && !back_on_false {
                            continue;
                        }
                        let mut p = if inv { invert_pred(raw_p) } else { raw_p };
                        if back_on_false {
                            p = invert_pred(p);
                        }
                        let ok = match (cl == cand_v, cr == cand_v) {
                            (true, false) => const_int_of(func, cr).is_some_and(|(k, _)| match p {
                                ICmpPred::Slt | ICmpPred::Ult => k > 0 && k < sign_bit,
                                ICmpPred::Sle | ICmpPred::Ule => k + 1 < sign_bit,
                                _ => false,
                            }),
                            (false, true) => const_int_of(func, cl).is_some_and(|(k, _)| match p {
                                ICmpPred::Sgt | ICmpPred::Ugt => k > 0 && k < sign_bit,
                                ICmpPred::Sge | ICmpPred::Uge => k + 1 < sign_bit,
                                _ => false,
                            }),
                            _ => false,
                        };
                        if ok {
                            bounded_nonneg = true;
                            break;
                        }
                    }
                    if bounded_nonneg {
                        // Look for a dominating `iv <u N` (`N <= sign_bit`) guard in `bb` (checked
                        // unconditionally on every iteration, including iteration 0 where `iv == start`).
                        let t_id = func.blocks[bb.index()].last_inst;
                        if t_id.is_valid() {
                            let t = func.insts[t_id.index()];
                            if t.op == Opcode::Branch {
                                let tops = func.inst_raw_operands(&t);
                                if tops.len() >= 3 && tops[1] != tops[2] {
                                    let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
                                    let (cv, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
                                    if let Some(ci) = def_inst(func, cv)
                                        && let Some((cl, cr, rp, cw)) = extract_int_icmp(func, ci)
                                        && cw == w
                                    {
                                        let p = if inv { invert_pred(rp) } else { rp };
                                        for (succ_bb, eff_p) in [(t_bb, p), (f_bb, invert_pred(p))] {
                                            if succ_bb != bb
                                                && cfg.preds(succ_bb) == [bb]
                                                && dom.dominates(succ_bb, latch_bb)
                                            {
                                                let lt_sign = (cl == res
                                                    && const_int_of(func, cr).is_some_and(|(k, _)| {
                                                        matches!(eff_p, ICmpPred::Ult) && k <= sign_bit
                                                            || matches!(eff_p, ICmpPred::Ule) && k < sign_bit
                                                    }))
                                                    || (cr == res
                                                        && const_int_of(func, cl).is_some_and(|(k, _)| {
                                                            matches!(eff_p, ICmpPred::Ugt) && k <= sign_bit
                                                                || matches!(eff_p, ICmpPred::Uge) && k < sign_bit
                                                        }));
                                                if lt_sign {
                                                    // At `succ_bb`, `0 <= start <= iv < N` (so `start <=u iv`).
                                                    prover.add_edge(start, res, 0, succ_bb, None);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::And if ops.len() >= 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    prover.add_edge(res, a, 0, entry_bb, None);
                    prover.add_edge(res, b, 0, entry_bb, None);
                }
                Opcode::URem if ops.len() >= 2 => {
                    let (x, d) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    // SSA guarantees `res` (and thus `URem`) executed before any use of `res`.
                    prover.add_edge(res, d, -1, bb, None);
                    prover.add_edge(res, x, 0, bb, None);
                    prover.add_nonzero(d, bb, true);
                }
                Opcode::UDiv if ops.len() >= 2 => {
                    let d = ValueId::new(ops[1]);
                    prover.add_nonzero(d, bb, true);
                }
                Opcode::LShr if ops.len() >= 2 => {
                    let x = ValueId::new(ops[0]);
                    prover.add_edge(res, x, 0, entry_bb, None);
                    if let Some((n, k)) = match_ceil_shr(func, res, w) {
                        prover.ceil_shrs.insert(res, (n, k));
                    }
                }
                Opcode::Sub => {
                    if let Some((x, d, udiv_bb)) = match_fused_urem(func, &inst, w) {
                        prover.add_edge(res, d, -1, udiv_bb, None);
                        prover.add_edge(res, x, 0, udiv_bb, None);
                    } else if let Some((x, c, is_nuw)) = match_sub_small_const(func, res, w) {
                        if is_nuw {
                            prover.add_edge(res, x, -c, entry_bb, None);
                            prover.add_edge(x, res, c, entry_bb, None);
                        } else if c == 1 {
                            prover.add_edge(res, x, -1, entry_bb, Some(x));
                            prover.add_edge(x, res, 1, entry_bb, Some(x));
                        }
                    } else if ops.len() >= 2 && inst.flags.contains(InstFlags::NUW) {
                        let a = ValueId::new(ops[0]);
                        prover.add_edge(res, a, 0, entry_bb, None);
                    }
                }
                Opcode::Add => {
                    if let Some((x, c, is_nuw)) = match_add_small_const(func, res, w) {
                        if is_nuw {
                            prover.add_nuw_sum(x, res, c, entry_bb);
                        }
                    } else if let Some((x, 1, _)) = match_sub_small_const(func, res, w) {
                        // Canonicalized `x - 1` as `Add(x, all_ones)`.
                        prover.add_edge(res, x, -1, entry_bb, Some(x));
                        prover.add_edge(x, res, 1, entry_bb, Some(x));
                    }
                    if let Some((n, k)) = match_ceil_shr(func, res, w) {
                        prover.ceil_shrs.insert(res, (n, k));
                    }
                }
                Opcode::ExtractResult if inst.aux == 0 => {
                    if let Some((x, 1, _)) = match_sub_small_const(func, res, w) {
                        prover.add_edge(res, x, -1, entry_bb, Some(x));
                        prover.add_edge(x, res, 1, entry_bb, Some(x));
                    }
                }
                Opcode::Select => {
                    if let Some((is_min, a, b)) = match_unsigned_minmax_select(func, &inst, w) {
                        if is_min {
                            prover.add_edge(res, a, 0, entry_bb, None);
                            prover.add_edge(res, b, 0, entry_bb, None);
                        } else {
                            prover.add_edge(a, res, 0, entry_bb, None);
                            prover.add_edge(b, res, 0, entry_bb, None);
                        }
                    }
                    if let Some((n, k)) = match_ceil_shr(func, res, w) {
                        prover.ceil_shrs.insert(res, (n, k));
                    }
                }
                _ => {}
            }
        }

        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 || tops[1] == tops[2] {
            continue;
        }
        let true_bb = BlockId::new(tops[1]);
        let false_bb = BlockId::new(tops[2]);
        let true_dom = true_bb != bb && cfg.preds(true_bb) == [bb];
        let false_dom = false_bb != bb && cfg.preds(false_bb) == [bb];
        if !true_dom && !false_dom {
            continue;
        }
        let (cond_val, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
        let Some(cinst) = def_inst(func, cond_val) else {
            continue;
        };
        let Some((lhs, rhs, raw_pred, w)) = extract_int_icmp(func, cinst) else {
            continue;
        };
        let pred = if inv { invert_pred(raw_pred) } else { raw_pred };
        match (const_int_of(func, lhs), const_int_of(func, rhs)) {
            (None, None) => {
                if true_dom {
                    prover.record_rel_guard(lhs, rhs, pred, true_bb);
                }
                if false_dom {
                    prover.record_rel_guard(lhs, rhs, invert_pred(pred), false_bb);
                }
            }
            (None, Some((c, _))) => {
                if true_dom {
                    prover.record_const_guard(lhs, pred, c, w, true_bb);
                }
                if false_dom {
                    prover.record_const_guard(lhs, invert_pred(pred), c, w, false_bb);
                }
            }
            (Some((c, _)), None) => {
                let sp = super::swap_pred(pred);
                if true_dom {
                    prover.record_const_guard(rhs, sp, c, w, true_bb);
                }
                if false_dom {
                    prover.record_const_guard(rhs, invert_pred(sp), c, w, false_bb);
                }
            }
            (Some(_), Some(_)) => {}
        }
    }

    if !has_query_cand || (prover.edges.is_empty() && prover.nonzero.is_empty()) {
        return false;
    }

    // Phase 2: Evaluate candidate `ICmp` and unsigned `*Overflow` flag extracts.
    let mut to_fold: Vec<(InstId, ValueId, bool)> = Vec::new();
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::ICmp
                && let Some((lhs, rhs, pred, w)) = extract_int_icmp(func, &inst)
                && let Some(bval) = prover.eval_icmp(lhs, rhs, pred, w, bb)
            {
                to_fold.push((iid, inst.result, bval));
            } else if inst.op == Opcode::ExtractResult
                && inst.aux == 1
                && func.value_type(inst.result) == Some(TypeId::I1)
            {
                let ops = func.inst_raw_operands(&inst);
                if let Some(&raw_ov) = ops.first()
                    && prover.overflow_flag_proven_false(ValueId::new(raw_ov), bb)
                {
                    to_fold.push((iid, inst.result, false));
                }
            }
        }
    }

    if to_fold.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_iids: Vec<InstId> = Vec::with_capacity(to_fold.len());
    for (iid, old_val, bval) in to_fold {
        let cval = insert_const_int_before(func, iid, TypeId::I1, u128::from(bval));
        replacements.insert(old_val, cval);
        dead_iids.push(iid);
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_iids);
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn run_cfg_simplify(module: &mut wz_ir::Module, target: TargetSpec) {
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(module, None).unwrap();
        verify_module(module).unwrap();
    }

    fn count_traps(func: &wz_ir::Function) -> usize {
        func.blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, _)| func.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| func.insts[iid.index()].op == Opcode::Trap)
            .count()
    }

    /// `x.checked_add(1).expect(..)`: the sum that cannot wrap is only reached once the check has
    /// passed, so it must not be what removes the check.
    #[test]
    fn a_sum_behind_an_overflow_check_does_not_prove_the_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("checked", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let [entry, ok, overflowed] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let one = fb.const_int(TypeId::I64, 1);
            let sum = fb.int_overflow(Opcode::AddOverflow, false, x, one);
            let wrapped = fb.extract_result(sum, 1);
            fb.branch(wrapped, overflowed, ok);
            fb.switch_to_block(overflowed);
            fb.trap(wz_ir::TrapCode::BoundsCheck);
            fb.switch_to_block(ok);
            let next = fb.binop(Opcode::Add, InstFlags::NUW, x, one);
            fb.ret(&[next]);
            fb.finish();
        }
        let mut module = mb.finish();
        run_cfg_simplify(&mut module, target);
        assert_eq!(count_traps(&module.functions[0]), 1, "the overflow check was removed");
    }

    #[test]
    fn proves_bitmap_ceil_shr_bounds_check_and_rejects_unconstrained() {
        // Positive: `if i <u n { words = (n >> 6) + zext((n & 63) != 0); check (i >> 6) <u words }`
        // -> Trap MUST be eliminated.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bitmap_ceil_shr_ok",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let i = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            let bb_in = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_trap = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c63 = fb.const_int(TypeId::I64, 63);
            let c0 = fb.const_int(TypeId::I64, 0);
            let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
            let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
            let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
            let rem_u64 = fb.cast(Opcode::ZExt, has_rem, TypeId::I64);
            let words = fb.add(q, rem_u64);
            let in_bounds = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(in_bounds, bb_in, bb_ret);

            fb.switch_to_block(bb_in);
            let word_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i, c6);
            let chk = fb.icmp(ICmpPred::Ult, word_idx, words);
            fb.branch(chk, bb_ok, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok);
            fb.ret(&[word_idx]);

            fb.switch_to_block(bb_ret);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        run_cfg_simplify(&mut module, target);
        assert_eq!(count_traps(&module.functions[0]), 0);

        // Negative: `if i <=u n` (e.g. `i = n = 64`, `i >> 6 = 1`, `words = 1`, `1 < 1` is FALSE!)
        // -> Trap MUST be preserved.
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "bitmap_ceil_shr_ule_must_keep",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let i = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            let bb_in = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_trap = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c63 = fb.const_int(TypeId::I64, 63);
            let c0 = fb.const_int(TypeId::I64, 0);
            let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
            let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
            let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
            let rem_u64 = fb.cast(Opcode::ZExt, has_rem, TypeId::I64);
            let words = fb.add(q, rem_u64);
            let le_n = fb.icmp(ICmpPred::Ule, i, n);
            fb.branch(le_n, bb_in, bb_ret);

            fb.switch_to_block(bb_in);
            let word_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i, c6);
            let chk = fb.icmp(ICmpPred::Ult, word_idx, words);
            fb.branch(chk, bb_ok, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok);
            fb.ret(&[word_idx]);

            fb.switch_to_block(bb_ret);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module2 = mb2.finish();
        run_cfg_simplify(&mut module2, target);
        assert_eq!(count_traps(&module2.functions[0]), 1);
    }

    #[test]
    fn proves_and_cap_minus_one_only_when_nonzero() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // Positive: `if cap != 0 { idx = h & (cap + -1); check idx <u cap }` -> Trap eliminated.
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "mask_cap_nonzero",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let h = fb.param(0);
            let cap = fb.param(1);
            let bb0 = fb.create_block();
            let bb_in = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_trap = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let cm1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            let nz = fb.icmp(ICmpPred::Ne, cap, c0);
            fb.branch(nz, bb_in, bb_ret);

            fb.switch_to_block(bb_in);
            let mask = fb.add(cap, cm1);
            let idx = fb.binop(Opcode::And, InstFlags::NONE, h, mask);
            let chk = fb.icmp(ICmpPred::Ult, idx, cap);
            fb.branch(chk, bb_ok, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok);
            fb.ret(&[idx]);

            fb.switch_to_block(bb_ret);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        run_cfg_simplify(&mut module, target);
        assert_eq!(count_traps(&module.functions[0]), 0);

        // Negative: without `cap != 0`, `cap = 0` makes `h & u64::MAX < 0` FALSE -> keep trap!
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "mask_cap_maybe_zero",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let h = fb.param(0);
            let cap = fb.param(1);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_trap = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mask = fb.sub(cap, c1);
            let idx = fb.binop(Opcode::And, InstFlags::NONE, h, mask);
            let chk = fb.icmp(ICmpPred::Ult, idx, cap);
            fb.branch(chk, bb_ok, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok);
            fb.ret(&[idx]);
            fb.finish();
        }
        let mut module2 = mb2.finish();
        run_cfg_simplify(&mut module2, target);
        assert_eq!(count_traps(&module2.functions[0]), 1);
    }

    #[test]
    fn proves_fused_div_mod_and_add_one_and_overflow_discharge() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "fused_urem_and_ovf",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let d = fb.param(1);
            let bb0 = fb.create_block();
            let bb_ok1 = fb.create_block();
            let bb_ok2 = fb.create_block();
            let bb_ok3 = fb.create_block();
            let bb_trap = fb.create_block();

            fb.switch_to_block(bb0);
            // 1. Fused remainder `r = x - (x / d) * d` satisfies `r <u d`.
            let q = fb.udiv(x, d);
            let prod = fb.mul(q, d);
            let r = fb.sub(x, prod);
            let chk1 = fb.icmp(ICmpPred::Ult, r, d);
            fb.branch(chk1, bb_ok1, bb_trap);

            // 2. Since `r <u d`, unsigned `AddOverflow(r, 1)` cannot overflow AND `r + 1 <=u d`.
            fb.switch_to_block(bb_ok1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let ov_pair = fb.int_overflow(Opcode::AddOverflow, false, r, c1);
            let r_plus_1 = fb.extract_result(ov_pair, 0);
            let ov_flag = fb.extract_result(ov_pair, 1);
            fb.branch(ov_flag, bb_trap, bb_ok2);

            fb.switch_to_block(bb_ok2);
            let chk2 = fb.icmp(ICmpPred::Ule, r_plus_1, d);
            fb.branch(chk2, bb_ok3, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok3);
            fb.ret(&[r_plus_1]);
            fb.finish();
        }
        let mut module = mb.finish();
        run_cfg_simplify(&mut module, target);
        assert_eq!(count_traps(&module.functions[0]), 0);
    }

    #[test]
    fn rejects_wrapping_add_one_when_only_ule_known() {
        // Negative: `if x <=u len { check (x + 1) <=u len }` -> if `x = len = u64::MAX`,
        // `x + 1 = 0 <= u64::MAX` is TRUE, whereas if `x = len = 5`, `6 <= 5` is FALSE!
        // Must NOT fold!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "add_one_ule_must_keep",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let len = fb.param(1);
            let bb0 = fb.create_block();
            let bb_in = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_trap = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let le = fb.icmp(ICmpPred::Ule, x, len);
            fb.branch(le, bb_in, bb_ret);

            fb.switch_to_block(bb_in);
            let x1 = fb.add(x, c1);
            let chk = fb.icmp(ICmpPred::Ule, x1, len);
            fb.branch(chk, bb_ok, bb_trap);

            fb.switch_to_block(bb_trap);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(bb_ok);
            fb.ret(&[x1]);

            fb.switch_to_block(bb_ret);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        run_cfg_simplify(&mut module, target);
        assert_eq!(count_traps(&module.functions[0]), 1);
    }

    #[test]
    fn eliminates_monotonic_unit_iv_sub_start_bounds_check() {
        // Models `coin_change`: `for j in coin..=8192 { check j <u 8193; check (j - coin) <u 8193; }`.
        // The second check `(j - coin) <u 8193` must be eliminated because `coin <=u j` and `j <=u 8192`.
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "coin_change_bce",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let coin = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let ok1 = fb.create_block();
            let ok2 = fb.create_block();
            let trap1 = fb.create_block();
            let trap2 = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8193 = fb.const_int(TypeId::I64, 8193);
            let enter = fb.icmp(ICmpPred::Slt, coin, c8193);
            fb.branch(enter, hdr, exit);

            fb.switch_to_block(hdr);
            let (j_phi, j) = fb.phi(TypeId::I64, &[(entry, coin)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let in_j = fb.icmp(ICmpPred::Ult, j, c8193);
            fb.branch(in_j, ok1, trap1);

            fb.switch_to_block(ok1);
            let sub = fb.sub(j, coin);
            let in_sub = fb.icmp(ICmpPred::Ult, sub, c8193);
            fb.branch(in_sub, ok2, trap2);

            fb.switch_to_block(ok2);
            let acc_n = fb.add(acc, sub);
            let j_n = fb.add(j, c1);
            fb.add_phi_incoming(j_phi, ok2, j_n);
            fb.add_phi_incoming(acc_phi, ok2, acc_n);
            let more = fb.icmp(ICmpPred::Slt, j_n, c8193);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(trap1);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(trap2);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(exit);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, c0), (ok2, acc_n)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        assert_eq!(count_traps(&module.functions[0]), 2);
        run_cfg_simplify(&mut module, target);
        // `in_sub` (`(j - coin) <u 8193`) must fold away, leaving at most 1 trap (`in_j`, if coin < 0).
        assert_eq!(count_traps(&module.functions[0]), 1);
    }
}
