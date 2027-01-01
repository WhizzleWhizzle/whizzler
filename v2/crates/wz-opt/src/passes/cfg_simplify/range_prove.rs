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
/// `guard_bb` dominates the query block and `req_min` (if any) `(v, lo)` holds (`u(v) >= lo`).
#[derive(Copy, Clone, Debug)]
struct DiffEdge {
    to: ValueId,
    weight: i128,
    guard_bb: BlockId,
    req_min: Option<(ValueId, u128)>,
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

pub(super) fn trailing_zero_bits(func: &Function, v: ValueId, w: u8) -> u8 {
    let zeros = |c: u128| (c.trailing_zeros() as u8).min(w);
    if let Some((c, _)) = const_int_of(func, v) {
        return zeros(c);
    }
    let Some(inst) = def_inst(func, v) else { return 0 };
    let ops = func.inst_raw_operands(inst);
    let factors = match (inst.op, ops) {
        (Opcode::Shl, [_, sh, ..]) => {
            return const_int_of(func, ValueId::new(*sh))
                .map_or(0, |(n, _)| n.min(u128::from(w)) as u8);
        }
        (Opcode::Mul | Opcode::And, _) => ops,
        (Opcode::ExtractResult, [pair, ..]) if inst.aux == 0 => {
            // Lane zero is the wrapped product even when the multiply overflows.
            let Some(mul) = def_inst(func, ValueId::new(*pair)) else { return 0 };
            if mul.op != Opcode::MulOverflow {
                return 0;
            }
            func.inst_raw_operands(mul)
        }
        _ => return 0,
    };
    let [a, b, ..] = factors else { return 0 };
    const_int_of(func, ValueId::new(*b))
        .or_else(|| const_int_of(func, ValueId::new(*a)))
        .map_or(0, |(c, _)| zeros(c))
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
        && (1..=64).contains(&k)
        && k <= mask_bits(u128::MAX, w)
    {
        return Some((a, k as i128, is_nuw));
    }
    if let Some((k, kw)) = const_int_of(func, a)
        && kw == w
        && (1..=64).contains(&k)
        && k <= mask_bits(u128::MAX, w)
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
            if kw == w && (1..=64).contains(&k) && k <= all_ones {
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
            if kw == w && (1..=64).contains(&k) && k <= all_ones {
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
                    if (1..=64).contains(&neg_c) && neg_c < all_ones {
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
    ranges: std::cell::OnceCell<FxHashMap<ValueId, wz_ir::ValueRange>>,
    edges: FxHashMap<ValueId, Vec<DiffEdge>>,
    nonzero: FxHashMap<ValueId, Vec<NonZeroGuard>>,
    const_hi: FxHashMap<ValueId, Vec<(BlockId, u128)>>,
    const_lo: FxHashMap<ValueId, Vec<(BlockId, u128)>>,
    ceil_shrs: FxHashMap<ValueId, (ValueId, u8)>,
    rems: FxHashMap<ValueId, Vec<(ValueId, ValueId)>>,
}

impl<'a> DiffProver<'a> {
    fn new(func: &'a Function, dom: &'a DomTree) -> Self {
        Self {
            func,
            dom,
            ranges: std::cell::OnceCell::new(),
            edges: FxHashMap::default(),
            nonzero: FxHashMap::default(),
            const_hi: FxHashMap::default(),
            const_lo: FxHashMap::default(),
            ceil_shrs: FxHashMap::default(),
            rems: FxHashMap::default(),
        }
    }

    fn value_range(&self, v: ValueId) -> Option<wz_ir::ValueRange> {
        if self.func.value_ranges.len() <= 8 {
            return self.func.value_range(v);
        }
        self.ranges
            .get_or_init(|| self.func.value_ranges.iter().copied().collect())
            .get(&v)
            .copied()
    }

    #[inline]
    fn add_edge(&mut self, from: ValueId, to: ValueId, weight: i128, guard_bb: BlockId, req_min: Option<(ValueId, u128)>) {
        self.push_edge(from, DiffEdge { to, weight, guard_bb, req_min, from_nuw_sum: false });
    }

    /// Relates `x` to `sum = x + c`, where the addition is marked as never wrapping.
    fn add_nuw_sum(&mut self, x: ValueId, sum: ValueId, c: i128, guard_bb: BlockId) {
        let to_sum = DiffEdge { to: sum, weight: -c, guard_bb, req_min: None, from_nuw_sum: true };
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
        let lo_opt = match pred {
            ICmpPred::Uge | ICmpPred::Eq if c > 0 => Some(c),
            ICmpPred::Ugt if c < mask_bits(u128::MAX, w) => Some(c + 1),
            _ => None,
        };
        if let Some(lo) = lo_opt {
            let list = self.const_lo.entry(val).or_default();
            if list.len() < 8 { list.push((gbb, lo)); }
        }
        // Derive `pos - end <= -gap` from `Sub(end, pos) >= c` (or `> c`) when `Sub` cannot wrap,
        // and `end >= c` when `Sub(end, pos) >= c` (non-wrapping) proves `end >= pos + c >= c`.
        if matches!(pred, ICmpPred::Uge | ICmpPred::Ugt)
            && let Some(sub) = def_inst(self.func, val)
            && sub.op == Opcode::Sub
            && let &[a, b] = self.func.inst_raw_operands(sub)
        {
            let (end, pos) = (ValueId::new(a), ValueId::new(b));
            let gap = (c as i128).saturating_add(i128::from(pred == ICmpPred::Ugt));
            if gap > 0 && (sub.flags.contains(InstFlags::NUW) || self.bounded(pos, end, gbb, w)) {
                self.add_edge(pos, end, -gap, gbb, None);
                let list = self.const_lo.entry(end).or_default();
                if list.len() < 8 { list.push((gbb, gap as u128)); }
            }
        }
    }

    fn dom_const_lo(&self, v: ValueId, bb: BlockId) -> u128 {
        let mut best = self.value_range(v).map_or(0, |vr| vr.lo);
        if let Some(entries) = self.const_lo.get(&v) {
            for &(gbb, lo) in entries {
                if self.dom.dominates(gbb, bb) { best = best.max(lo); }
            }
        }
        best
    }

    fn dom_const_hi(&self, v: ValueId, bb: BlockId) -> Option<u128> {
        let mut best: Option<u128> = self.value_range(v).map(|vr| vr.hi);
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
        if self.value_range(v).is_some_and(|vr| vr.lo >= 1) {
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
            && e.req_min.is_none_or(|(v, lo)| {
                self.dom_const_lo(v, bb) >= lo || (lo == 1 && self.is_nonzero(v, bb))
            })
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
        if let Some(vr) = self.value_range(x)
            && vr.hi <= max_w.saturating_sub(c as u128)
        {
            return true;
        }
        // Any active non-NUW-sum path `x -> ... -> z` with cumulative weight <= -c proves `u(x) + c <= MAX_W`.
        if !self.edges.contains_key(&x) { return false; }
        let mut nodes = [(ValueId::INVALID, i128::MAX, 0u8); MAX_VISITED];
        nodes[0] = (x, 0, 0);
        let (mut head, mut count) = (0usize, 1usize);
        while head < count {
            let (cur, cw, hops) = nodes[head];
            head += 1;
            if hops >= MAX_HOPS { continue; }
            for &e in self.edges.get(&cur).into_iter().flatten() {
                if e.from_nuw_sum || !self.edge_active(e, bb) { continue; }
                let nw = cw.saturating_add(e.weight);
                if nw <= -c { return true; }
                if hops + 1 >= MAX_HOPS { continue; }
                if let Some(p) = (0..count).find(|&i| nodes[i].0 == e.to) {
                    if nw < nodes[p].1 { nodes[p].1 = nw; nodes[p].2 = nodes[p].2.min(hops + 1); }
                } else if count < MAX_VISITED {
                    nodes[count] = (e.to, nw, hops + 1);
                    count += 1;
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

    fn bounded(&self, x: ValueId, y: ValueId, bb: BlockId, w: u8) -> bool {
        if self.prove_diff_goal(x, y, bb, w, 0).is_some() {
            return true;
        }
        let Some((k, kw)) = const_int_of(self.func, y) else { return false };
        let small = |v| const_int_of(self.func, v).is_some_and(|(c, cw)| cw == w && c <= k);
        kw == w
            && (small(x)
                || self.dom_const_hi(x, bb).is_some_and(|h| h <= k)
                || self.edges.get(&x).into_iter().flatten().any(|&e| {
                    e.weight <= 0 && self.edge_active(e, bb) && small(e.to)
                }))
    }

    /// Proves `0 <= a + b <= dst` (without wrap) when one operand `off <= lim` (and `lim <= dst`)
    /// and the other operand `count <= Sub(lim, off)` (including `Select` unsigned min).
    fn sum_fits(&self, a: ValueId, b: ValueId, dst: Option<ValueId>, bb: BlockId, w: u8) -> bool {
        if [a, b].into_iter().any(|v| int_width_2_64(self.func, v) != Some(w)) {
            return false;
        }
        [(a, b), (b, a)].into_iter().any(|(off, count)| {
            let Some(subs) = self.rems.get(&off) else { return false };
            let min = def_inst(self.func, count)
                .and_then(|i| match_unsigned_minmax_select(self.func, i, w));
            subs.iter().any(|&(rem, lim)| {
                let fits = |v| self.prove_diff_goal(v, rem, bb, w, 0).is_some();
                int_width_2_64(self.func, lim) == Some(w)
                    && int_width_2_64(self.func, rem) == Some(w)
                    && dst.is_none_or(|d| self.bounded(lim, d, bb, w))
                    && self.bounded(off, lim, bb, w)
                    && (fits(count) || matches!(min, Some((true, x, y)) if fits(x) || fits(y)))
            })
        })
    }

    /// Returns `true` iff `v` is provably free of `undef`/`poison` (conservatively rejecting
    /// poison-producing flags like `EXACT`/`NSW`/`NUW` unless proven non-overflowing).
    fn is_defined_int(&self, v: ValueId, depth: u8) -> bool {
        let Some(meta) = self.func.value_meta(v) else { return false };
        if meta.flags.contains(ValueFlags::IS_PARAM) { return true; }
        let Some(inst) = self.func.insts.get(meta.def as usize) else { return false };
        let ops = self.func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstInt | Opcode::ConstZero | Opcode::Load | Opcode::Call | Opcode::IndirectCall => true,
            Opcode::ConstUndef | Opcode::ConstPoison => false,
            _ if depth == 0 => false,
            Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::Not => {
                ops.first().is_some_and(|&a| self.is_defined_int(ValueId::new(a), depth - 1))
            }
            Opcode::And | Opcode::Or | Opcode::Xor | Opcode::ICmp => {
                ops.len() >= 2
                    && self.is_defined_int(ValueId::new(ops[0]), depth - 1)
                    && self.is_defined_int(ValueId::new(ops[1]), depth - 1)
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Neg => {
                inst.flags == InstFlags::NONE
                    && ops.iter().all(|&a| self.is_defined_int(ValueId::new(a), depth - 1))
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                if inst.flags != InstFlags::NONE || ops.len() < 2 { return false; }
                let Some(w) = int_width_2_64(self.func, v) else { return false };
                const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(k, _)| k < u128::from(w))
                    && self.is_defined_int(ValueId::new(ops[0]), depth - 1)
            }
            Opcode::UDiv | Opcode::URem => {
                inst.flags == InstFlags::NONE
                    && ops.len() >= 2
                    && const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(c, _)| c >= 1)
                    && self.is_defined_int(ValueId::new(ops[0]), depth - 1)
            }
            Opcode::SDiv | Opcode::SRem => {
                let Some(w) = int_width_2_64(self.func, v) else { return false };
                let s_max = (1u128 << (w - 1)) - 1;
                inst.flags == InstFlags::NONE
                    && ops.len() >= 2
                    && const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(c, _)| c >= 1 && c <= s_max)
                    && self.is_defined_int(ValueId::new(ops[0]), depth - 1)
            }
            Opcode::Select => {
                ops.len() >= 3
                    && self.is_defined_int(ValueId::new(ops[0]), depth - 1)
                    && self.is_defined_int(ValueId::new(ops[1]), depth - 1)
                    && self.is_defined_int(ValueId::new(ops[2]), depth - 1)
            }
            _ => false,
        }
    }

    /// Evaluates a proven unsigned constant upper bound on `v` at `bb` through dominating
    /// guards, `URem` / `rem_euclid`, `ZExt`, `Shl`, `LShr`, `And`, and `Or`.
    fn eval_const_upper_bound(&self, v: ValueId, bb: BlockId, depth: u8) -> Option<u128> {
        let w = int_width_2_64(self.func, v)?;
        let max_w = mask_bits(u128::MAX, w);
        if let Some((c, cw)) = const_int_of(self.func, v) && cw == w {
            return Some(c & max_w);
        }
        if !self.is_defined_int(v, 16) {
            return None;
        }
        let mut best: Option<u128> = self.dom_const_hi(v, bb);
        if let Some(vr) = self.value_range(v) {
            best = Some(best.map_or(vr.hi, |b| b.min(vr.hi)));
        }
        if depth == 0 {
            return best;
        }
        if let Some(inst) = def_inst(self.func, v) {
            let ops = self.func.inst_raw_operands(inst);
            let derived = match inst.op {
                Opcode::ZExt if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]);
                    let sw = int_width_2_64(self.func, src)?;
                    let smax = mask_bits(u128::MAX, sw);
                    Some(self.eval_const_upper_bound(src, bb, depth - 1).map_or(smax, |h| h.min(smax)))
                }
                Opcode::SExt if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]);
                    let sw = int_width_2_64(self.func, src)?;
                    let s_max = (1u128 << (sw - 1)) - 1;
                    self.eval_const_upper_bound(src, bb, depth - 1).filter(|&h| h <= s_max)
                }
                Opcode::URem if ops.len() >= 2 => const_int_of(self.func, ValueId::new(ops[1]))
                    .filter(|&(c, cw)| cw == w && c >= 1)
                    .map(|(c, _)| (c & max_w) - 1),
                Opcode::And if ops.len() >= 2 => {
                    match (
                        self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1),
                        self.eval_const_upper_bound(ValueId::new(ops[1]), bb, depth - 1),
                    ) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    }
                }
                Opcode::LShr if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
                    let (k, _) = const_int_of(self.func, ValueId::new(ops[1]))?;
                    (k < u128::from(w)).then(|| {
                        self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1).unwrap_or(max_w) >> k
                    })
                }
                Opcode::Shl if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
                    let (k, _) = const_int_of(self.func, ValueId::new(ops[1]))?;
                    let ha = self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1)?;
                    (k < u128::from(w) && ha <= (max_w >> k)).then_some(ha << k)
                }
                Opcode::Or if ops.len() >= 2 => {
                    let ha = self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1)?;
                    let hb = self.eval_const_upper_bound(ValueId::new(ops[1]), bb, depth - 1)?;
                    let lmask = |x: u128| {
                        if x == 0 { 0u128 } else {
                            let b = 128 - x.leading_zeros();
                            if b >= 128 { u128::MAX } else { (1u128 << b) - 1 }
                        }
                    };
                    Some((ha | lmask(hb)).min(hb | lmask(ha)).min(ha.saturating_add(hb)).min(max_w))
                }
                Opcode::Sub if ops.len() >= 2 => match_fused_urem(self.func, inst, w).and_then(|(_, d, _)| {
                    const_int_of(self.func, d).filter(|&(c, cw)| cw == w && c >= 1).map(|(c, _)| (c & max_w) - 1)
                }),
                Opcode::Select if ops.len() >= 3 => {
                    let (cv, tv, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
                    let s_max = (1u128 << (w - 1)) - 1;
                    let euclid = (|| {
                        let (cl, cr, cp, cw) = extract_int_icmp(self.func, def_inst(self.func, cv)?)?;
                        if cw != w { return None; }
                        let (r, add_arm) = match (cp, const_int_of(self.func, cr), const_int_of(self.func, cl)) {
                            (ICmpPred::Slt, Some((0, _)), _) if cl == fv => (fv, tv),
                            (ICmpPred::Sge, Some((0, _)), _) if cl == tv => (tv, fv),
                            (ICmpPred::Sgt, _, Some((0, _))) if cr == fv => (fv, tv),
                            (ICmpPred::Sle, _, Some((0, _))) if cr == tv => (tv, fv),
                            _ => return None,
                        };
                        let rinst = def_inst(self.func, r)?;
                        if rinst.op != Opcode::SRem { return None; }
                        let rops = self.func.inst_raw_operands(rinst);
                        let (d, dw) = const_int_of(self.func, ValueId::new(*rops.get(1)?))?;
                        let dm = d & max_w;
                        if dw != w || dm == 0 || dm > s_max { return None; }
                        let ainst = def_inst(self.func, add_arm)?;
                        if ainst.op != Opcode::Add { return None; }
                        let aops = self.func.inst_raw_operands(ainst);
                        if aops.len() < 2 { return None; }
                        let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                        let ok = (aa == r && const_int_of(self.func, ab).is_some_and(|(k, kw)| kw == w && (k & max_w) == dm))
                            || (ab == r && const_int_of(self.func, aa).is_some_and(|(k, kw)| kw == w && (k & max_w) == dm));
                        ok.then_some(dm - 1)
                    })();
                    euclid.or_else(|| {
                        Some(self.eval_const_upper_bound(tv, bb, depth - 1)?.max(self.eval_const_upper_bound(fv, bb, depth - 1)?))
                    })
                }
                _ => None,
            };
            if let Some(d) = derived {
                best = Some(best.map_or(d, |b| b.min(d)));
            }
        }
        best
    }

    fn sum_pair(&self, v: ValueId) -> Option<(ValueId, ValueId)> {
        let mut i = def_inst(self.func, v)?;
        if i.op == Opcode::ExtractResult && i.aux == 0 {
            i = def_inst(self.func, ValueId::new(*self.func.inst_raw_operands(i).first()?))?;
            if i.op != Opcode::AddOverflow || i.flags.contains(InstFlags::SIGNED) {
                return None;
            }
        } else if i.op != Opcode::Add {
            return None;
        }
        let &[a, b] = self.func.inst_raw_operands(i) else { return None };
        Some((ValueId::new(a), ValueId::new(b)))
    }

    fn eval_icmp(&self, lhs: ValueId, rhs: ValueId, pred: ICmpPred, w: u8, bb: BlockId) -> Option<bool> {
        let goal = match pred {
            ICmpPred::Ule => Some((lhs, rhs, true)),
            ICmpPred::Ugt => Some((lhs, rhs, false)),
            ICmpPred::Uge => Some((rhs, lhs, true)),
            ICmpPred::Ult => Some((rhs, lhs, false)),
            _ => None,
        };
        if let Some((x, y, answer)) = goal
            && (self.sum_pair(x).is_some_and(|(a, b)| self.sum_fits(a, b, Some(y), bb, w))
                || self.sum_pair(y).is_some_and(|(a, b)| (x == a || x == b) && self.sum_fits(a, b, None, bb, w)))
        {
            return Some(answer);
        }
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
                let lo = self.dom_const_lo(lhs, bb);
                if lo > 0 {
                    match pred {
                        ICmpPred::Ult if lo >= c => return Some(false),
                        ICmpPred::Ule if lo > c => return Some(false),
                        ICmpPred::Uge if lo >= c => return Some(true),
                        ICmpPred::Ugt if lo > c => return Some(true),
                        ICmpPred::Eq if lo > c => return Some(false),
                        ICmpPred::Ne if lo > c => return Some(true),
                        _ => {}
                    }
                }
                // Upper-bound evaluation through dominating guards, URem/rem_euclid, ZExt, Shl, LShr, And, Or.
                if let Some(hi) = self.eval_const_upper_bound(lhs, bb, 6) {
                    match pred {
                        ICmpPred::Ult if hi < c => return Some(true),
                        ICmpPred::Ule if hi <= c => return Some(true),
                        ICmpPred::Ugt if hi <= c => return Some(false),
                        ICmpPred::Uge if hi < c => return Some(false),
                        ICmpPred::Eq if hi < c => return Some(false),
                        ICmpPred::Ne if hi < c => return Some(true),
                        _ => {}
                    }
                }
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
                let fits = |x, k| {
                    const_int_of(self.func, k).is_some_and(|(c, _)| {
                        // With t low zero bits, x is at most 2^w - 2^t.
                        c < (1u128 << trailing_zero_bits(self.func, x, w))
                            || (c <= 64 && self.is_below_max_by(x, c as i128, bb, w))
                    })
                };
                fits(a, b) || fits(b, a) || self.sum_fits(a, b, None, bb, w)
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

/// Decode the edge implying a != b, including select(a == b, null, a) != null.
fn unequal_edge(func: &Function, bb: BlockId) -> Option<(ValueId, ValueId, BlockId)> {
    let term = func.insts.get(func.blocks[bb.index()].last_inst.index())?;
    let &[cond, yes, no, ..] = func.inst_raw_operands(term) else { return None };
    if term.op != Opcode::Branch || yes == no {
        return None;
    }
    let (cond, inv) = unwrap_bool_neg(func, ValueId::new(cond));
    let cmp = def_inst(func, cond)?;
    let &[a, b] = func.inst_raw_operands(cmp) else { return None };
    let eq = match (cmp.op, ICmpPred::from_u16(cmp.aux)?) {
        (Opcode::ICmp, ICmpPred::Eq) => true,
        (Opcode::ICmp, ICmpPred::Ne) => false,
        _ => return None,
    };
    let dest = BlockId::new(if eq ^ inv { no } else { yes });
    if let Some((ptr, _)) = super::super::match_ptr_zero_test(func, cond)
        && let Some(sel) = def_inst(func, ptr)
        && sel.op == Opcode::Select
        && let &[test, null, val] = func.inst_raw_operands(sel)
        && super::super::is_zero_ptr_const(func, ValueId::new(null))
        && let Some(inner) = def_inst(func, ValueId::new(test))
        && inner.op == Opcode::ICmp && inner.aux == ICmpPred::Eq as u16
        && let &[x, y] = func.inst_raw_operands(inner)
        && (x == val || y == val)
    {
        return Some((ValueId::new(x), ValueId::new(y), dest));
    }
    Some((ValueId::new(a), ValueId::new(b), dest))
}

/// At index n the pointer must equal end, so no continuing edge can pass n.
fn record_enumerate_ptr_bounds(prover: &mut DiffProver<'_>, cfg: &CfgInfo, hdr: BlockId) {
    let (func, dom) = (prover.func, prover.dom);
    let &[a, b] = cfg.preds(hdr) else { return };
    let (pre, latch) = if dom.dominates(hdr, a) { (b, a) } else { (a, b) };
    if !dom.strictly_dominates(pre, hdr) || !dom.dominates(hdr, latch) {
        return;
    }
    let incoming = |phi: &Inst| {
        let &[p, x, q, y] = func.inst_raw_operands(phi) else { return None };
        match (BlockId::new(p), BlockId::new(q)) {
            pair if pair == (pre, latch) => Some((ValueId::new(x), ValueId::new(y))),
            pair if pair == (latch, pre) => Some((ValueId::new(y), ValueId::new(x))),
            _ => None,
        }
    };
    let offset = |v| {
        let inst = def_inst(func, v)?;
        let &[p, d] = func.inst_raw_operands(inst) else { return None };
        (inst.op == Opcode::PtrOffset).then_some((ValueId::new(p), ValueId::new(d)))
    };
    for rotated in [false, true] {
        let Some((a, b, dest)) = unequal_edge(func, if rotated { latch } else { hdr }) else { continue };
        if (rotated && dest != hdr) || (!rotated && (cfg.preds(dest) != [hdr]
            || !dom.strictly_dominates(hdr, dest) || !dom.dominates(dest, latch)))
        {
            continue;
        }
        let match_len = |tested, end| {
            let (base, extent) = offset(end)?;
            let ptr = if rotated { offset(tested)?.0 } else { tested };
            let phi = def_inst(func, ptr)?;
            if phi.op != Opcode::Phi || func.inst_links[func.value_meta(ptr)?.def as usize].block != hdr {
                return None;
            }
            let (init, next) = incoming(phi)?;
            let (src, delta) = offset(next)?;
            if init != base || src != ptr || (rotated && tested != next)
                || func.value_type(extent) != Some(TypeId::I64)
            {
                return None;
            }
            let (stride @ 1..=1024, 64) = const_int_of(func, delta)? else { return None };
            let mut n = extent;
            if stride != 1 {
                let scale = def_inst(func, extent)?;
                let &[x, y] = func.inst_raw_operands(scale) else { return None };
                let (x, y) = (ValueId::new(x), ValueId::new(y));
                n = match scale.op {
                    Opcode::Mul if const_int_of(func, y) == Some((stride, 64)) => x,
                    Opcode::Mul if const_int_of(func, x) == Some((stride, 64)) => y,
                    Opcode::Shl if stride.is_power_of_two()
                        && const_int_of(func, y)?.0 == u128::from(stride.trailing_zeros()) => x,
                    _ => return None,
                };
                if !scale.flags.contains(InstFlags::NUW)
                    && prover.dom_const_hi(n, hdr)? > u128::from(u64::MAX) / stride
                {
                    return None;
                }
            }
            if func.value_type(n) != Some(TypeId::I64)
                || ![n, end].into_iter().all(|v| super::super::value_dominates_block_entry(func, cfg, dom, v, hdr))
            {
                return None;
            }
            if rotated {
                let guarded = |from, to| unequal_edge(func, from).is_some_and(|(x, y, dest)| {
                    dest == to && [(x, y), (y, x)].into_iter().any(|(u, v)| {
                        (u, v) == (base, end) || (u == n && const_int_of(func, v) == Some((0, 64)))
                    })
                });
                // Only the initial entry edge may share its destination with the backedge.
                let mut to = hdr;
                for _ in 0..MAX_HOPS {
                    let from = dom.idom(to)?;
                    if (to == hdr || cfg.preds(to) == [from]) && guarded(from, to) { return Some(n); }
                    to = from;
                }
                return None;
            }
            Some(n)
        };
        let Some(n) = match_len(a, b).or_else(|| match_len(b, a)) else { continue };
        for iid in func.block_insts(hdr) {
            let phi = &func.insts[iid.index()];
            if phi.op != Opcode::Phi { break; }
            if func.value_type(phi.result) == Some(TypeId::I64)
                && let Some((init, next)) = incoming(phi)
                && const_int_of(func, init) == Some((0, 64))
                && def_inst(func, next).is_some_and(|add| add.op == Opcode::Add)
                && matches!(match_add_small_const(func, next, 64), Some((x, 1, _)) if x == phi.result)
            {
                prover.add_edge(phi.result, n, -1, dest, None);
            }
        }
    }
}

/// Returns a proven unsigned lower bound `c > 0` on `val` guaranteed along edge `pred -> dest`.
fn edge_const_lo(func: &Function, pred: BlockId, dest: BlockId, val: ValueId, w: u8) -> Option<u128> {
    let last = func.blocks[pred.index()].last_inst;
    if last.is_invalid() { return None; }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch { return None; }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 || tops[1] == tops[2] { return None; }
    let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
    let is_true = if dest == t_bb { true } else if dest == f_bb { false } else { return None };
    let (cv, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
    let cinst = def_inst(func, cv)?;
    let (lhs, rhs, raw_p, cw) = extract_int_icmp(func, cinst)?;
    if cw != w { return None; }
    let mut p = if inv { invert_pred(raw_p) } else { raw_p };
    if !is_true { p = invert_pred(p); }
    let (ep, c) = if lhs == val {
        (p, const_int_of(func, rhs)?.0)
    } else if rhs == val {
        (super::swap_pred(p), const_int_of(func, lhs)?.0)
    } else {
        return None;
    };
    match ep {
        ICmpPred::Uge | ICmpPred::Eq if c > 0 => Some(c),
        ICmpPred::Ugt if c < mask_bits(u128::MAX, w) => Some(c + 1),
        _ => None,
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
    let mut has_unsigned_add = false;
    for &bb in cfg.rpo() {
        record_enumerate_ptr_bounds(&mut prover, cfg, bb);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddOverflow if !inst.flags.contains(InstFlags::SIGNED) => {
                    has_unsigned_add = true;
                }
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
                Opcode::Phi if ops.len() >= 4 && ops.len() % 2 == 0 => {
                    // Rotated-loop lower-bound join: if every incoming edge `(pi -> bb)` guards
                    // its incoming value `vi >= lo_i > 0`, then `phi >= min(lo_i)` holds at `bb`.
                    let mut min_lo = u128::MAX;
                    for pair in ops.as_chunks::<2>().0 {
                        let (pi, vi) = (BlockId::new(pair[0]), ValueId::new(pair[1]));
                        let Some(lo) = edge_const_lo(func, pi, bb, vi, w) else {
                            min_lo = 0;
                            break;
                        };
                        min_lo = min_lo.min(lo);
                    }
                    if min_lo > 0 && min_lo < u128::MAX {
                        let list = prover.const_lo.entry(res).or_default();
                        if list.len() < 8 { list.push((bb, min_lo)); }
                        prover.add_nonzero(res, bb, false);
                    }
                    if ops.len() != 4 {
                        continue;
                    }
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
                    if let &[lim, off] = ops {
                        let list = prover.rems.entry(ValueId::new(off)).or_default();
                        if list.len() < 8 {
                            list.push((res, ValueId::new(lim)));
                        }
                    }
                    if let Some((x, d, udiv_bb)) = match_fused_urem(func, &inst, w) {
                        prover.add_edge(res, d, -1, udiv_bb, None);
                        prover.add_edge(res, x, 0, udiv_bb, None);
                    } else if let Some((x, c, is_nuw)) = match_sub_small_const(func, res, w) {
                        if is_nuw {
                            prover.add_edge(res, x, -c, entry_bb, None);
                            prover.add_edge(x, res, c, entry_bb, None);
                        } else {
                            prover.add_edge(res, x, -c, entry_bb, Some((x, c as u128)));
                            prover.add_edge(x, res, c, entry_bb, Some((x, c as u128)));
                        }
                        let xlo = prover.dom_const_lo(x, bb);
                        if xlo > c as u128 {
                            let list = prover.const_lo.entry(res).or_default();
                            if list.len() < 8 { list.push((bb, xlo - c as u128)); }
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
                    } else if let Some((x, c, _)) = match_sub_small_const(func, res, w) {
                        // Canonicalized `x - c` as `Add(x, 2^w - c)`.
                        prover.add_edge(res, x, -c, entry_bb, Some((x, c as u128)));
                        prover.add_edge(x, res, c, entry_bb, Some((x, c as u128)));
                    }
                    if let Some((n, k)) = match_ceil_shr(func, res, w) {
                        prover.ceil_shrs.insert(res, (n, k));
                    }
                }
                Opcode::ExtractResult if inst.aux == 0 => {
                    if let Some((x, c, _)) = match_sub_small_const(func, res, w) {
                        prover.add_edge(res, x, -c, entry_bb, Some((x, c as u128)));
                        prover.add_edge(x, res, c, entry_bb, Some((x, c as u128)));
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
        fn collect_branch_icmps(
            func: &Function,
            cond: ValueId,
            want_true: bool,
            depth: u8,
            out: &mut Vec<(ValueId, ValueId, ICmpPred, u8)>,
        ) {
            if depth == 0 || out.len() >= 8 {
                return;
            }
            let (cv, inv) = unwrap_bool_neg(func, cond);
            let want = want_true ^ inv;
            let Some(cinst) = def_inst(func, cv) else { return };
            let ops = func.inst_raw_operands(cinst);
            if ((want && cinst.op == Opcode::And) || (!want && cinst.op == Opcode::Or))
                && ops.len() >= 2
            {
                collect_branch_icmps(func, ValueId::new(ops[0]), want, depth - 1, out);
                collect_branch_icmps(func, ValueId::new(ops[1]), want, depth - 1, out);
                return;
            }
            if let Some((lhs, rhs, raw_pred, w)) = extract_int_icmp(func, cinst) {
                let pred = if want { raw_pred } else { invert_pred(raw_pred) };
                out.push((lhs, rhs, pred, w));
            }
        }
        let cond_v = ValueId::new(tops[0]);
        for (dom_ok, gbb, want_true) in [(true_dom, true_bb, true), (false_dom, false_bb, false)] {
            if !dom_ok { continue; }
            let mut leaves = Vec::new();
            collect_branch_icmps(prover.func, cond_v, want_true, 3, &mut leaves);
            // Record relational guards first so `start <= len` is active before `Sub(len, start) >= c`.
            for &(lhs, rhs, pred, _) in &leaves {
                if const_int_of(prover.func, lhs).is_none() && const_int_of(prover.func, rhs).is_none() {
                    prover.record_rel_guard(lhs, rhs, pred, gbb);
                }
            }
            for &(lhs, rhs, pred, w) in &leaves {
                match (const_int_of(prover.func, lhs), const_int_of(prover.func, rhs)) {
                    (None, Some((c, _))) => prover.record_const_guard(lhs, pred, c, w, gbb),
                    (Some((c, _)), None) => prover.record_const_guard(rhs, super::swap_pred(pred), c, w, gbb),
                    _ => {}
                }
            }
        }
    }

    if !has_query_cand
        || (!has_unsigned_add
            && prover.edges.is_empty()
            && prover.nonzero.is_empty()
            && prover.rems.is_empty()
            && prover.const_lo.is_empty()
            && prover.const_hi.is_empty())
    {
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
#[path = "range_prove_tests.rs"]
mod range_prove_tests;
