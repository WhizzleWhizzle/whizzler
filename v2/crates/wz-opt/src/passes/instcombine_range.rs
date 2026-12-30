//! Dominating range-aware folds and self-loop recurrence optimizations for `InstCombinePass`.
//!
//! 1. Dominating non-negative `SRem`/`SDiv` by positive power-of-two constants -> `And`/`LShr`.
//! 2. Dominating-range & signed-lower-bound sentinel `Select(cond, expr, neg) >=s 0` folding
//!    (covering `Sub(x, c)` under `x >=s c` and `SRem(x, k) >s 0 => x >=s 1`) plus same-depth
//!    single-use `ICmp` sinking before `Branch`.
//! 3. Sign-extending round trips `AShr(Shl(x, n), n)` of a value that already fits -> `x`.
//! 4. Bit-exact associative loop-carried `SMax`/`SMin`/`UMax`/`UMin` reassociation and
//!    pure loop-backedge `Load` sinking past its paired `Phi`'s last use.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, InstFlags, InstId, InstLink, Opcode, TypeId, ValueId,
};

use crate::analysis::{CfgInfo, DomTree, EffectKind, LoopForest, classify_inst_effect};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_before, mask_bits, value_use_counts,
};

use super::{def_inst_id, replace_uses_dominated_by, sign_extend_u128};

#[path = "instcombine_range/sign_round_trip.rs"]
mod sign_round_trip;

pub(super) fn run(func: &mut Function) -> bool {
    let mut changed = false;
    changed |= sign_round_trip::fold(func);
    changed |= fold_const_fp_bitcasts(func);
    changed |= fold_dom_srem_sdiv_pow2(func);
    changed |= fold_select_neg_sge_zero_dom(func);
    changed |= fold_dom_icmp_branch_const(func);
    changed |= fold_nested_same_fallback_select(func);
    changed |= factor_common_binop_across_select(func);
    changed |= reassociate_loop_minmax_and_sink_phi_load(func);
    changed
}

fn fold_const_fp_bitcasts(func: &mut Function) -> bool {
    let (mut repl, mut dead) = (FxHashMap::default(), Vec::new());
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)).collect::<Vec<_>>() {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Bitcast || !inst.result.is_valid() { continue; }
            let Some(dst_ty) = func.value_type(inst.result) else { continue };
            let Some(&sraw) = func.inst_raw_operands(&inst).first() else { continue };
            let src = ValueId::new(sraw);
            let Some((st, (_, si))) = func.value_type(src).zip(def_inst_id(func, src)) else { continue };
            if !matches!((st, dst_ty), (TypeId::F16, TypeId::I16) | (TypeId::F32, TypeId::I32) | (TypeId::F64, TypeId::I64)) {
                continue;
            }
            let bits = match si.op {
                Opcode::ConstZero => 0u128,
                Opcode::ConstFloat => match func.aux_consts.get(si.ops_start as usize) {
                    Some(wz_ir::ConstData::Float(b)) => *b,
                    _ => continue,
                },
                _ => continue,
            };
            repl.insert(inst.result, insert_const_int_before(func, iid, dst_ty, bits));
            dead.push(iid);
        }
    }
    if repl.is_empty() { return false; }
    batch_replace_uses(func, &repl);
    batch_unlink_insts_clean(func, &dead);
    true
}

/// Factors a common operand out of `Select(c, Op(a, x), Op(a, y))` -> `Op(a, Select(c, x, y))`
/// (and right-common `Op(x, a), Op(y, a)` -> `Op(Select(c, x, y), a)`, plus commutative swaps)
/// when both arms are single-use pure instructions in the same block with matching opcode/flags.
/// Bit-exact for both integer and IEEE-754 floating-point ops (`FMul`, `FAdd`, `FSub`, etc.)
/// because the selected path evaluates the identical operation on identical operands.
fn factor_common_binop_across_select(func: &mut Function) -> bool {
    let mut uses: Option<Vec<u32>> = None;
    let mut dead: Vec<InstId> = Vec::new();
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for &iid in &insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Select || !inst.result.is_valid() {
                continue;
            }
            let Some(res_ty) = func.value_type(inst.result) else {
                continue;
            };
            if res_ty.is_vec() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 3 {
                continue;
            }
            let (cond, tv, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
            if tv == fv {
                continue;
            }
            let (Some((t_iid, t_inst)), Some((f_iid, f_inst))) =
                (def_inst_id(func, tv), def_inst_id(func, fv))
            else {
                continue;
            };
            if t_inst.op != f_inst.op
                || t_inst.flags != f_inst.flags
                || t_inst.aux != f_inst.aux
                || func.inst_links[t_iid.index()].block != bb
                || func.inst_links[f_iid.index()].block != bb
            {
                continue;
            }
            let is_comm = matches!(
                t_inst.op,
                Opcode::FMul
                    | Opcode::FAdd
                    | Opcode::Add
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
            );
            let supported = is_comm || matches!(t_inst.op, Opcode::FSub | Opcode::Sub);
            if !supported {
                continue;
            }
            let (tops, fops) = (
                func.inst_raw_operands(&t_inst),
                func.inst_raw_operands(&f_inst),
            );
            if tops.len() < 2 || fops.len() < 2 {
                continue;
            }
            let (ta, tb) = (ValueId::new(tops[0]), ValueId::new(tops[1]));
            let (fa, fb) = (ValueId::new(fops[0]), ValueId::new(fops[1]));
            let factored = if ta == fa {
                Some((true, ta, tb, fb))
            } else if tb == fb {
                Some((false, tb, ta, fa))
            } else if is_comm && ta == fb {
                Some((true, ta, tb, fa))
            } else if is_comm && tb == fa {
                Some((true, tb, ta, fb))
            } else {
                None
            };
            let Some((common_lhs, common, sel_t, sel_f)) = factored else {
                continue;
            };
            let uc = uses.get_or_insert_with(|| value_use_counts(func));
            if uc.get(tv.index()).copied().unwrap_or(0) != 1
                || uc.get(fv.index()).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let next_id = func.insts.len() as u32;
            let sel_v = func.alloc_value(next_id, res_ty, wz_ir::ValueFlags::NONE);
            let (sos, sol) = func.push_operands(&[cond.raw(), sel_t.raw(), sel_f.raw()]);
            func.insert_inst_before(
                iid,
                wz_ir::Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: sel_v,
                    ops_start: sos,
                    ops_len: sol,
                    aux: 0,
                },
            );
            let (op_a, op_b) = if common_lhs {
                (common, sel_v)
            } else {
                (sel_v, common)
            };
            let (nos, nol) = func.push_operands(&[op_a.raw(), op_b.raw()]);
            let slot = &mut func.insts[iid.index()];
            slot.op = t_inst.op;
            slot.flags = t_inst.flags;
            slot.aux = t_inst.aux;
            slot.ops_start = nos;
            slot.ops_len = nol;
            dead.push(t_iid);
            dead.push(f_iid);
            changed = true;
        }
    }
    if !dead.is_empty() {
        batch_unlink_insts_clean(func, &dead);
    }
    changed
}

/// Flattens `Select(c1, Select(c2, new_val, fb), fb)` into `Select(And(c1, c2), new_val, fb)`
/// when the inner `Select` is single-use in the same block, sharing `And(c1, c2)` across
/// sibling selects (cutting nested `cmov` dependency chains in half and exposing the combined
/// compound predicate `c1 & c2`).
fn fold_nested_same_fallback_select(func: &mut Function) -> bool {
    let mut uses: Option<Vec<u32>> = None;
    let mut dead: Vec<InstId> = Vec::new();
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut and_cache: FxHashMap<(ValueId, ValueId), ValueId> = FxHashMap::default();
        for &iid in &insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Select || !inst.result.is_valid() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 3 {
                continue;
            }
            let (c1, tv, fb) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
            let Some((inner_iid, inner)) = def_inst_id(func, tv) else {
                continue;
            };
            if inner.op != Opcode::Select || func.inst_links[inner_iid.index()].block != bb {
                continue;
            }
            let iops = func.inst_raw_operands(&inner);
            if iops.len() < 3 {
                continue;
            }
            let (c2, inner_t, inner_f) = (
                ValueId::new(iops[0]),
                ValueId::new(iops[1]),
                ValueId::new(iops[2]),
            );
            if inner_f != fb {
                continue;
            }
            let uc = uses.get_or_insert_with(|| value_use_counts(func));
            if uc.get(tv.index()).copied().unwrap_or(0) != 1 {
                continue;
            }
            let comb = *and_cache.entry((c1, c2)).or_insert_with(|| {
                let next_id = func.insts.len() as u32;
                let res = func.alloc_value(next_id, TypeId::I1, wz_ir::ValueFlags::NONE);
                let (os, ol) = func.push_operands(&[c1.raw(), c2.raw()]);
                func.insert_inst_before(
                    iid,
                    wz_ir::Inst {
                        op: Opcode::And,
                        flags: InstFlags::NONE,
                        result: res,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    },
                );
                res
            });
            let (os, ol) = func.push_operands(&[comb.raw(), inner_t.raw(), fb.raw()]);
            func.insts[iid.index()].ops_start = os;
            func.insts[iid.index()].ops_len = ol;
            dead.push(inner_iid);
            changed = true;
        }
    }
    if !dead.is_empty() {
        batch_unlink_insts_clean(func, &dead);
    }
    changed
}

fn move_inst_before(func: &mut Function, iid: InstId, before: InstId) {
    if iid == before || func.inst_links[iid.index()].next == before {
        return;
    }
    func.unlink_inst(iid);
    let bb = func.inst_links[before.index()].block;
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[iid.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    func.inst_links[before.index()].prev = iid;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[bb.index()].first_inst = iid;
    }
}

/// Tightens signed interval `[lo, hi]` for `x` in `bounds`.
fn tighten_signed(bounds: &mut FxHashMap<ValueId, (i128, i128)>, x: ValueId, lo: i128, hi: i128) {
    bounds
        .entry(x)
        .and_modify(|e| {
            e.0 = e.0.max(lo);
            e.1 = e.1.min(hi);
        })
        .or_insert((lo, hi));
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        other => other,
    }
}

/// Collects sound signed interval bounds `[lo, hi]` implied by `cond == assumed_true`
/// for `w`-bit integers (`8 <= w <= 64`).
fn collect_signed_bounds_from_cond(
    func: &Function,
    cond: ValueId,
    assumed_true: bool,
    w: u8,
    depth: u8,
    bounds: &mut FxHashMap<ValueId, (i128, i128)>,
) {
    if depth == 0 {
        return;
    }
    let Some((_, inst)) = def_inst_id(func, cond) else {
        return;
    };
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::And if assumed_true && ops.len() >= 2 => {
            collect_signed_bounds_from_cond(
                func,
                ValueId::new(ops[0]),
                true,
                w,
                depth - 1,
                bounds,
            );
            collect_signed_bounds_from_cond(
                func,
                ValueId::new(ops[1]),
                true,
                w,
                depth - 1,
                bounds,
            );
        }
        Opcode::Or if !assumed_true && ops.len() >= 2 => {
            collect_signed_bounds_from_cond(
                func,
                ValueId::new(ops[0]),
                false,
                w,
                depth - 1,
                bounds,
            );
            collect_signed_bounds_from_cond(
                func,
                ValueId::new(ops[1]),
                false,
                w,
                depth - 1,
                bounds,
            );
        }
        Opcode::Not if !ops.is_empty() => {
            collect_signed_bounds_from_cond(
                func,
                ValueId::new(ops[0]),
                !assumed_true,
                w,
                depth - 1,
                bounds,
            );
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let Some(mut pred) = ICmpPred::from_u16(inst.aux) else {
                return;
            };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if func.value_type(a).and_then(|t| t.int_bits()) != Some(w) {
                return;
            }
            if !assumed_true {
                pred = invert_pred(pred);
            }
            let mask = mask_bits(u128::MAX, w);
            let (x, c_u, p) = if let Some((cv, cw)) = const_int_of(func, b)
                && cw == w
            {
                (a, cv & mask, pred)
            } else if let Some((cv, cw)) = const_int_of(func, a)
                && cw == w
            {
                (b, cv & mask, swap_pred(pred))
            } else {
                return;
            };
            let s_min = -(1i128 << (w - 1));
            let s_max = (1i128 << (w - 1)) - 1;
            let c_s = sign_extend_u128(c_u, w);

            match p {
                ICmpPred::Ult if c_u <= (s_max as u128) + 1 && c_u > 0 => {
                    tighten_signed(bounds, x, 0, (c_u - 1) as i128);
                }
                ICmpPred::Ule if c_u <= s_max as u128 => {
                    tighten_signed(bounds, x, 0, c_u as i128);
                }
                ICmpPred::Sge => {
                    tighten_signed(bounds, x, c_s, s_max);
                }
                ICmpPred::Sgt if c_s < s_max => {
                    tighten_signed(bounds, x, c_s + 1, s_max);
                }
                ICmpPred::Sle => {
                    tighten_signed(bounds, x, s_min, c_s);
                }
                ICmpPred::Slt if c_s > s_min => {
                    tighten_signed(bounds, x, s_min, c_s - 1);
                }
                ICmpPred::Eq => {
                    tighten_signed(bounds, x, c_s, c_s);
                }
                _ => {}
            }

            // `SRem(v, k) >s 0` (for `k != 0`) strictly implies `v >=s 1` because signed
            // remainder has the sign of the dividend `v` (negative `v` yields `<= 0`).
            // Similarly `And(v, m) >s 0` / `Ne(And(v, m), 0)` when `v >= 0` implies `v >= 1`.
            if let Some((_, x_inst)) = def_inst_id(func, x) {
                let xops = func.inst_raw_operands(&x_inst);
                if matches!(x_inst.op, Opcode::SRem | Opcode::URem)
                    && xops.len() >= 2
                    && let Some((k, kw)) = const_int_of(func, ValueId::new(xops[1]))
                    && kw == w
                    && (k & mask) != 0
                {
                    let dividend = ValueId::new(xops[0]);
                    let m = k & mask;
                    if x_inst.op == Opcode::SRem {
                        let rem_pos = matches!(p, ICmpPred::Sgt if c_s >= 0)
                            || matches!(p, ICmpPred::Sge if c_s >= 1);
                        if rem_pos {
                            tighten_signed(bounds, dividend, 1, s_max);
                        }
                    }
                    // If `0 <= dividend <= hi` and `rem(dividend, m) <= r` with `r < m - 1`
                    // and `hi % m > r`, tighten `dividend <= hi - (hi % m) + r`.
                    let upper_rem = match p {
                        ICmpPred::Sle if c_s >= 0 => Some(c_s as u128),
                        ICmpPred::Slt if c_s >= 1 => Some((c_s - 1) as u128),
                        ICmpPred::Ule if c_u <= s_max as u128 => Some(c_u),
                        ICmpPred::Ult if c_u >= 1 && c_u <= (s_max as u128) + 1 => Some(c_u - 1),
                        ICmpPred::Eq if c_s >= 0 => Some(c_s as u128),
                        _ => None,
                    };
                    if let Some(r) = upper_rem
                        && m >= 2
                        && m <= s_max as u128
                        && r < m - 1
                        && let Some(&(lo, hi)) = bounds.get(&dividend)
                        && lo >= 0
                        && hi >= lo
                    {
                        let hi_u = hi as u128;
                        if (hi_u % m) > r {
                            let new_hi = (hi_u - (hi_u % m) + r) as i128;
                            tighten_signed(bounds, dividend, lo, new_hi);
                        }
                    }
                } else if x_inst.op == Opcode::And && xops.len() >= 2 {
                    let (lhs, rhs) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
                    let non_zero = matches!(p, ICmpPred::Sgt if c_s >= 0)
                        || matches!(p, ICmpPred::Sge if c_s >= 1)
                        || matches!(p, ICmpPred::Ne if c_u == 0)
                        || matches!(p, ICmpPred::Ugt if c_u == 0);
                    if non_zero {
                        // If `and(v, mask) != 0` and `v >= 0` is already known elsewhere,
                        // `v` cannot be `0`. Record `v >= 1` ONLY when `v` is already known >= 0.
                        for cand in [lhs, rhs] {
                            if let Some(&(lo, _)) = bounds.get(&cand)
                                && lo >= 0
                            {
                                tighten_signed(bounds, cand, 1, s_max);
                            }
                        }
                    }
                    // If `0 <= v <= hi` and `and(v, 2^s - 1) <= r` with `0 <= r < 2^s - 1`
                    // and `(hi & mask) > r`, then `v <= (hi & !mask) + r`.
                    let upper_rem = match p {
                        ICmpPred::Sle if c_s >= 0 => Some(c_s as u128),
                        ICmpPred::Slt if c_s >= 1 => Some((c_s - 1) as u128),
                        ICmpPred::Ule if c_u <= s_max as u128 => Some(c_u),
                        ICmpPred::Ult if c_u >= 1 && c_u <= (s_max as u128) + 1 => Some(c_u - 1),
                        ICmpPred::Eq if c_s >= 0 => Some(c_s as u128),
                        _ => None,
                    };
                    if let Some(r) = upper_rem {
                        let pair = if let Some((mv, mw)) = const_int_of(func, rhs)
                            && mw == w
                        {
                            Some((lhs, mv & mask))
                        } else if let Some((mv, mw)) = const_int_of(func, lhs)
                            && mw == w
                        {
                            Some((rhs, mv & mask))
                        } else {
                            None
                        };
                        if let Some((cand, m)) = pair
                            && m > 0
                            && m <= s_max as u128
                            && (m & (m + 1)) == 0
                            && r < m
                            && let Some(&(lo, hi)) = bounds.get(&cand)
                            && lo >= 0
                            && hi >= lo
                        {
                            let hi_u = hi as u128;
                            if (hi_u & m) > r {
                                let new_hi = ((hi_u & !m) + r) as i128;
                                tighten_signed(bounds, cand, lo, new_hi);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Walks up the dominator tree from `bb` (up to 16 ancestors) and collects signed bounds
/// established by dominating single-predecessor `Branch` guards in top-down order so
/// outer range facts (e.g. `Ult(i, 1024)`) are available when tightening inner `And` guards.
fn collect_dominating_signed_bounds(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb: BlockId,
    w: u8,
    bounds: &mut FxHashMap<ValueId, (i128, i128)>,
) {
    let mut guards: [(ValueId, bool); 16] = [(ValueId::INVALID, false); 16];
    let mut count = 0usize;
    let mut cur = bb;
    for _ in 0..16 {
        let preds = cfg.preds(cur);
        if preds.len() == 1 {
            let pred = preds[0];
            let term_id = func.blocks[pred.index()].last_inst;
            if term_id.is_valid() {
                let term = func.insts[term_id.index()];
                if term.op == Opcode::Branch {
                    let bops = func.inst_raw_operands(&term);
                    if bops.len() >= 3 && bops[1] != bops[2] {
                        let cond = ValueId::new(bops[0]);
                        let taken = BlockId::new(bops[1]);
                        let not_taken = BlockId::new(bops[2]);
                        if cur == taken {
                            guards[count] = (cond, true);
                            count += 1;
                        } else if cur == not_taken {
                            guards[count] = (cond, false);
                            count += 1;
                        }
                    }
                }
            }
        }
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom == cur {
            break;
        }
        cur = idom;
    }
    // Seed bounds for monotonic counted-loop induction Phis (`phi = [pre: c0 >= 0], [latch: phi + step]`
    // with latch `Branch(ICmp(Slt|Ult, next, hi), hdr, _)` where `0 <= c0 < hi` and `hi + step <= s_max`)
    // dominating `bb` before processing branch guards so `SRem`/`URem`/`And` guards can tighten them.
    let mut dom_blocks: [BlockId; 16] = [BlockId::INVALID; 16];
    let mut db_count = 0usize;
    let mut walk = bb;
    for _ in 0..16 {
        dom_blocks[db_count] = walk;
        db_count += 1;
        let Some(idom) = dom.idom(walk) else {
            break;
        };
        if idom == walk {
            break;
        }
        walk = idom;
    }
    for &dbb in dom_blocks[..db_count].iter().rev() {
        for iid in func.block_insts(dbb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            if inst.result.is_valid()
                && func.value_type(inst.result).and_then(|t| t.int_bits()) == Some(w)
                && let Some((lo, hi)) = eval_counted_phi_interval(func, dbb, inst.result, w)
            {
                tighten_signed(bounds, inst.result, lo, hi);
            }
        }
    }
    for &(cond, assumed_true) in guards[..count].iter().rev() {
        collect_signed_bounds_from_cond(func, cond, assumed_true, w, 4, bounds);
    }
}

/// Sound induction bound for a 2-incoming monotonic loop header `Phi`:
/// `phi = [pre: c0], [latch: phi + step]` where `0 <= c0 < hi`, `0 < step <= 1024`,
/// `hi + step <= s_max`, and `latch` branches back to `hdr` only when `next < hi` (`Slt`/`Ult`).
fn eval_counted_phi_interval(
    func: &Function,
    hdr: BlockId,
    phi_v: ValueId,
    w: u8,
) -> Option<(i128, i128)> {
    let (_, phi_inst) = def_inst_id(func, phi_v)?;
    if phi_inst.op != Opcode::Phi || phi_inst.ops_len != 4 {
        return None;
    }
    let pops = func.inst_raw_operands(&phi_inst);
    let pairs = [
        (BlockId::new(pops[0]), ValueId::new(pops[1])),
        (BlockId::new(pops[2]), ValueId::new(pops[3])),
    ];
    let mask = mask_bits(u128::MAX, w);
    let s_max = (1i128 << (w - 1)) - 1;
    for (idx, &(_, init_v)) in pairs.iter().enumerate() {
        let Some((c0_raw, cw)) = const_int_of(func, init_v) else {
            continue;
        };
        if cw != w {
            continue;
        }
        let c0 = sign_extend_u128(c0_raw & mask, w);
        if c0 < 0 {
            continue;
        }
        let (latch, next_v) = pairs[1 - idx];
        let Some((_, next_inst)) = def_inst_id(func, next_v) else {
            continue;
        };
        if next_inst.op != Opcode::Add {
            continue;
        }
        let nops = func.inst_raw_operands(&next_inst);
        if nops.len() < 2 {
            continue;
        }
        let (na, nb) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
        let step_v = if na == phi_v {
            nb
        } else if nb == phi_v {
            na
        } else {
            continue;
        };
        let Some((st_raw, sw)) = const_int_of(func, step_v) else {
            continue;
        };
        if sw != w {
            continue;
        }
        let step = sign_extend_u128(st_raw & mask, w);
        if !(1..=1024).contains(&step) {
            continue;
        }
        let term_id = func.blocks[latch.index()].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&term);
        if bops.len() < 3 || bops[1] == bops[2] {
            continue;
        }
        let (t_bb, f_bb) = (BlockId::new(bops[1]), BlockId::new(bops[2]));
        let back_on_true = if t_bb == hdr {
            true
        } else if f_bb == hdr {
            false
        } else {
            continue;
        };
        let Some((_, cmp_inst)) = def_inst_id(func, ValueId::new(bops[0])) else {
            continue;
        };
        if cmp_inst.op != Opcode::ICmp {
            continue;
        }
        let Some(mut pred) = ICmpPred::from_u16(cmp_inst.aux) else {
            continue;
        };
        if !back_on_true {
            pred = invert_pred(pred);
        }
        let cops = func.inst_raw_operands(&cmp_inst);
        if cops.len() < 2 {
            continue;
        }
        let (ca, cb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (rhs_v, norm_pred) = if ca == next_v {
            (cb, pred)
        } else if cb == next_v {
            (ca, swap_pred(pred))
        } else {
            continue;
        };
        let Some((hi_raw, hw)) = const_int_of(func, rhs_v) else {
            continue;
        };
        if hw != w {
            continue;
        }
        let hi_m = hi_raw & mask;
        let hi_excl: i128 = match norm_pred {
            ICmpPred::Slt => sign_extend_u128(hi_m, w),
            ICmpPred::Sle => sign_extend_u128(hi_m, w).checked_add(1)?,
            ICmpPred::Ult if hi_m <= s_max as u128 => hi_m as i128,
            ICmpPred::Ule if hi_m < s_max as u128 => (hi_m as i128) + 1,
            ICmpPred::Ne => {
                let h = sign_extend_u128(hi_m, w);
                if h > c0 && (h - c0) % step == 0 {
                    h
                } else {
                    continue;
                }
            }
            _ => continue,
        };
        if hi_excl > c0 && hi_excl.checked_add(step).is_some_and(|lim| lim <= s_max) {
            return Some((c0, hi_excl - 1));
        }
    }
    None
}

fn eval_signed_interval(
    func: &Function,
    v: ValueId,
    w: u8,
    bounds: &FxHashMap<ValueId, (i128, i128)>,
    depth: u8,
) -> Option<(i128, i128)> {
    let s_min = -(1i128 << (w - 1));
    let s_max = (1i128 << (w - 1)) - 1;
    let mask = mask_bits(u128::MAX, w);
    let mut best = bounds.get(&v).copied();
    if let Some((c, cw)) = const_int_of(func, v)
        && cw == w
    {
        let cs = sign_extend_u128(c & mask, w);
        best = Some(best.map_or((cs, cs), |(lo, hi)| (lo.max(cs), hi.min(cs))));
    }
    if depth == 0 {
        return best.filter(|&(lo, hi)| lo <= hi);
    }
    let computed = if let Some((_, inst)) = def_inst_id(func, v) {
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Add if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let ia = eval_signed_interval(func, a, w, bounds, depth - 1);
                let ib = eval_signed_interval(func, b, w, bounds, depth - 1);
                ia.zip(ib).and_then(|((alo, ahi), (blo, bhi))| {
                    let lo = alo.checked_add(blo)?;
                    let hi = ahi.checked_add(bhi)?;
                    (lo >= s_min && hi <= s_max).then_some((lo, hi))
                })
            }
            Opcode::Sub if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let ia = eval_signed_interval(func, a, w, bounds, depth - 1);
                let ib = eval_signed_interval(func, b, w, bounds, depth - 1);
                ia.zip(ib).and_then(|((alo, ahi), (blo, bhi))| {
                    let lo = alo.checked_sub(bhi)?;
                    let hi = ahi.checked_sub(blo)?;
                    (lo >= s_min && hi <= s_max).then_some((lo, hi))
                })
            }
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let ia = eval_signed_interval(func, a, w, bounds, depth - 1);
                let ib = eval_signed_interval(func, b, w, bounds, depth - 1);
                match (ia, ib) {
                    (Some((alo, ahi)), Some((blo, bhi))) if alo >= 0 && blo >= 0 => {
                        Some((0, ahi.min(bhi)))
                    }
                    (Some((alo, ahi)), _) if alo >= 0 => Some((0, ahi)),
                    (_, Some((blo, bhi))) if blo >= 0 => Some((0, bhi)),
                    _ => None,
                }
            }
            Opcode::LShr if ops.len() >= 2 => {
                if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                    && sh >= 1
                    && sh < u128::from(w)
                {
                    let hi = (mask >> (sh as u32)) as i128;
                    Some((0, hi.min(s_max)))
                } else {
                    None
                }
            }
            Opcode::AShr if ops.len() >= 2 => const_int_of(func, ValueId::new(ops[1]))
                .filter(|&(sh, _)| sh < u128::from(w))
                .map(|(sh, _)| {
                    let x = ValueId::new(ops[0]);
                    let (lo, hi) = eval_signed_interval(func, x, w, bounds, depth - 1)
                        .unwrap_or((s_min, s_max));
                    (lo >> sh, hi >> sh)
                }),
            Opcode::SRem if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let whole = (s_min, s_max);
                let (alo, ahi) =
                    eval_signed_interval(func, a, w, bounds, depth - 1).unwrap_or(whole);
                let (blo, bhi) =
                    eval_signed_interval(func, b, w, bounds, depth - 1).unwrap_or(whole);
                let largest = (blo.abs().max(bhi.abs()) - 1).max(0);
                Some((alo.clamp(-largest, 0), ahi.clamp(0, largest)))
            }
            Opcode::Select if ops.len() >= 3 => {
                let arm = |value: u32, taken: bool| {
                    let mut bounds = bounds.clone();
                    collect_signed_bounds_from_cond(
                        func,
                        ValueId::new(ops[0]),
                        taken,
                        w,
                        2,
                        &mut bounds,
                    );
                    eval_signed_interval(func, ValueId::new(value), w, &bounds, depth - 1)
                };
                arm(ops[1], true)
                    .zip(arm(ops[2], false))
                    .map(|((lo1, hi1), (lo2, hi2))| (lo1.min(lo2), hi1.max(hi2)))
            }
            Opcode::ZExt if !ops.is_empty() => func
                .value_type(ValueId::new(ops[0]))
                .and_then(|t| t.int_bits())
                .filter(|&sw| sw < w)
                .map(|sw| (0, mask_bits(u128::MAX, sw) as i128)),
            _ => None,
        }
    } else {
        None
    };
    let merged = match (best, computed) {
        (Some((l1, h1)), Some((l2, h2))) => Some((l1.max(l2), h1.min(h2))),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    };
    merged.filter(|&(lo, hi)| lo <= hi)
}

/// Folds `SRem(x, 2^s)` -> `And(x, 2^s - 1)` and `SDiv(x, 2^s)` -> `LShr(x, s)`
/// whenever dominating branch guards (e.g. slice bounds checks `Ult(x, len)`) prove `x >=s 0`.
fn fold_dom_srem_sdiv_pow2(func: &mut Function) -> bool {
    struct Cand {
        bb: BlockId,
        iid: InstId,
        op: Opcode,
        lhs: ValueId,
        ty: TypeId,
        w: u8,
        pow2: u128,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::SRem | Opcode::SDiv) || !inst.result.is_valid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            let Some(w) = ty.int_bits() else {
                continue;
            };
            if !(8..=64).contains(&w) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let mask = mask_bits(u128::MAX, w);
            let Some((c, cw)) = const_int_of(func, ValueId::new(ops[1])) else {
                continue;
            };
            let cm = c & mask;
            let s_max = (1u128 << (w - 1)) - 1;
            if cw == w && cm >= 2 && cm <= s_max && cm.is_power_of_two() {
                cands.push(Cand {
                    bb,
                    iid,
                    op: inst.op,
                    lhs: ValueId::new(ops[0]),
                    ty,
                    w,
                    pow2: cm,
                });
            }
        }
    }
    if cands.is_empty() {
        return false;
    }

    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut changed = false;
    for c in cands {
        let mut bounds = FxHashMap::default();
        collect_dominating_signed_bounds(func, &cfg, &dom, c.bb, c.w, &mut bounds);
        let Some((lo, _)) = eval_signed_interval(func, c.lhs, c.w, &bounds, 3) else {
            continue;
        };
        if lo < 0 {
            continue;
        }
        let (new_op, imm) = if c.op == Opcode::SRem {
            (Opcode::And, c.pow2 - 1)
        } else {
            (Opcode::LShr, u128::from(c.pow2.trailing_zeros()))
        };
        let cv = insert_const_int_before(func, c.iid, c.ty, imm);
        let (os, ol) = func.push_operands(&[c.lhs.raw(), cv.raw()]);
        let slot = &mut func.insts[c.iid.index()];
        slot.op = new_op;
        slot.flags = InstFlags::NONE;
        slot.ops_start = os;
        slot.ops_len = ol;
        slot.aux = 0;
        changed = true;
    }
    changed
}

/// Late-stage fold (called after `fp_loops` remainder passes): rewrites non-power-of-two
/// `SRem(x, pos_c)` / `SDiv(x, pos_c)` -> `URem` / `UDiv` when dominating bounds prove `x >=s 0`.
pub(crate) fn fold_dom_nonneg_srem_sdiv_to_unsigned(func: &mut Function) -> bool {
    let mut cands: Vec<(BlockId, InstId, Opcode, ValueId, u8)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::SRem | Opcode::SDiv) || !inst.result.is_valid() {
                continue;
            }
            let Some(w) = func.value_type(inst.result).and_then(|t| t.int_bits()) else {
                continue;
            };
            if !(32..=64).contains(&w) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let mask = mask_bits(u128::MAX, w);
            let Some((c, cw)) = const_int_of(func, ValueId::new(ops[1])) else {
                continue;
            };
            let cm = c & mask;
            let s_max = (1u128 << (w - 1)) - 1;
            if cw == w && cm >= 3 && cm <= s_max && !cm.is_power_of_two() {
                cands.push((bb, iid, inst.op, ValueId::new(ops[0]), w));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut changed = false;
    for (bb, iid, op, lhs, w) in cands {
        let mut bounds = FxHashMap::default();
        collect_dominating_signed_bounds(func, &cfg, &dom, bb, w, &mut bounds);
        if eval_signed_interval(func, lhs, w, &bounds, 3).is_some_and(|(lo, _)| lo >= 0) {
            func.insts[iid.index()].op = if op == Opcode::SRem {
                Opcode::URem
            } else {
                Opcode::UDiv
            };
            changed = true;
        }
    }
    changed
}

/// Dominating-range + signed-lower-bound sentinel `Select(cond, val, sentinel) >=s C` folding
/// (`sentinel <s C`, `C >= 0`) with same-depth single-use `ICmp` sinking before `Branch`.
/// When `val >=s C` is implied under `dom + cond`, folds directly to `cond`; otherwise on a
/// sole-branch condition with a dedicated true block and `!neg_on_true`, unfolds to
/// `And(cond, ICmp(Sge, val, C))` and replaces dominated uses of `Select` in the true arm with `val`.
fn fold_select_neg_sge_zero_dom(func: &mut Function) -> bool {
    struct Match {
        bb: BlockId,
        cmp_iid: InstId,
        cmp_res: ValueId,
        sel_iid: InstId,
        sel_res: ValueId,
        cond: ValueId,
        non_neg_val: ValueId,
        equals_cond: bool,
        non_neg_when_cmp_true: bool,
        extra_ge_thresh: Option<(i128, TypeId)>,
    }
    let mut has_cand = false;
    for inst in &func.insts {
        if inst.op == Opcode::ICmp
            && inst.result.is_valid()
            && matches!(
                ICmpPred::from_u16(inst.aux),
                Some(ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sgt | ICmpPred::Sle)
            )
        {
            has_cand = true;
            break;
        }
    }
    if !has_cand {
        return false;
    }

    let mut cfg_dom: Option<(CfgInfo, DomTree)> = None;
    let mut matches: Vec<Match> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some(w) = func.value_type(a).and_then(|t| t.int_bits()) else {
                continue;
            };
            if !(8..=64).contains(&w) {
                continue;
            }
            let mask = mask_bits(u128::MAX, w);
            let s_max = (1i128 << (w - 1)) - 1;
            let norm: Option<(ValueId, i128, bool)> = if let Some((c, cw)) = const_int_of(func, b)
                && cw == w
            {
                let cs = sign_extend_u128(c & mask, w);
                match pred {
                    ICmpPred::Sge if cs >= 0 => Some((a, cs, true)),
                    ICmpPred::Slt if cs >= 0 => Some((a, cs, false)),
                    ICmpPred::Sgt if cs >= -1 && cs < s_max => Some((a, cs + 1, true)),
                    ICmpPred::Sle if cs >= -1 && cs < s_max => Some((a, cs + 1, false)),
                    _ => None,
                }
            } else if let Some((c, cw)) = const_int_of(func, a)
                && cw == w
            {
                let cs = sign_extend_u128(c & mask, w);
                match pred {
                    ICmpPred::Sle if cs >= 0 => Some((b, cs, true)),
                    ICmpPred::Sgt if cs >= 0 => Some((b, cs, false)),
                    ICmpPred::Slt if cs >= -1 && cs < s_max => Some((b, cs + 1, true)),
                    ICmpPred::Sge if cs >= -1 && cs < s_max => Some((b, cs + 1, false)),
                    _ => None,
                }
            } else {
                None
            };
            let Some((sel_val, thresh, is_ge_thresh)) = norm else {
                continue;
            };
            let Some(val_ty) = func.value_type(sel_val) else {
                continue;
            };
            let Some((sel_iid, sel_inst)) = def_inst_id(func, sel_val) else {
                continue;
            };
            if sel_inst.op != Opcode::Select {
                continue;
            }
            let sops = func.inst_raw_operands(&sel_inst);
            if sops.len() < 3 {
                continue;
            }
            let (cond, t_val, f_val) = (
                ValueId::new(sops[0]),
                ValueId::new(sops[1]),
                ValueId::new(sops[2]),
            );
            let (neg_on_true, non_neg_val) = if let Some((tc, tw)) = const_int_of(func, t_val)
                && tw == w
                && sign_extend_u128(tc & mask, w) < thresh
            {
                (true, f_val)
            } else if let Some((fc, fw)) = const_int_of(func, f_val)
                && fw == w
                && sign_extend_u128(fc & mask, w) < thresh
            {
                (false, t_val)
            } else {
                continue;
            };

            let (cfg, dom) = cfg_dom.get_or_insert_with(|| {
                let c = CfgInfo::compute(func);
                let d = DomTree::compute(func, &c);
                (c, d)
            });
            let mut bounds = FxHashMap::default();
            collect_dominating_signed_bounds(func, cfg, dom, bb, w, &mut bounds);
            collect_signed_bounds_from_cond(func, cond, !neg_on_true, w, 4, &mut bounds);
            let proven_ge = eval_signed_interval(func, non_neg_val, w, &bounds, 4)
                .is_some_and(|(lo, _hi)| lo >= thresh);
            let extra_ge_thresh = if proven_ge {
                None
            } else if !neg_on_true && thresh > 0 {
                Some((thresh, val_ty))
            } else {
                continue;
            };
            let equals_cond = neg_on_true ^ is_ge_thresh;
            matches.push(Match {
                bb,
                cmp_iid: iid,
                cmp_res: inst.result,
                sel_iid,
                sel_res: sel_val,
                cond,
                non_neg_val,
                equals_cond,
                non_neg_when_cmp_true: is_ge_thresh,
                extra_ge_thresh,
            });
        }
    }
    if matches.is_empty() {
        return false;
    }

    let (cfg, dom) = cfg_dom.unwrap();
    let loops = LoopForest::compute(func, &cfg, &dom);
    let uses = value_use_counts(func);
    let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut cand_dead_selects: Vec<(InstId, ValueId)> = Vec::new();
    let mut sink_icmps: Vec<(InstId, InstId)> = Vec::new();
    let mut changed = false;

    for m in matches {
        let last_iid = func.blocks[m.bb.index()].last_inst;
        let sole_branch = uses.get(m.cmp_res.index()).copied().unwrap_or(0) == 1
            && last_iid.is_valid()
            && func.insts[last_iid.index()].op == Opcode::Branch
            && func.inst_raw_operands(&func.insts[last_iid.index()]).len() >= 3
            && ValueId::new(func.inst_raw_operands(&func.insts[last_iid.index()])[0]) == m.cmp_res;

        if sole_branch {
            let bops = func.inst_raw_operands(&func.insts[last_iid.index()]);
            let orig_then = BlockId::new(bops[1]);
            let orig_else = BlockId::new(bops[2]);
            let br_cond = if let Some((thresh, val_ty)) = m.extra_ge_thresh {
                let non_neg_bb = if m.non_neg_when_cmp_true {
                    orig_then
                } else {
                    orig_else
                };
                if orig_then == orig_else || non_neg_bb == m.bb || cfg.preds(non_neg_bb) != [m.bb] {
                    continue;
                }
                let ct = insert_const_int_before(func, last_iid, val_ty, thresh as u128);
                let cmp_id = func.insts.len() as u32;
                let ge_v = func.alloc_value(cmp_id, TypeId::I1, wz_ir::ValueFlags::NONE);
                let (cos, col) = func.push_operands(&[m.non_neg_val.raw(), ct.raw()]);
                func.insert_inst_before(
                    last_iid,
                    wz_ir::Inst {
                        op: Opcode::ICmp,
                        flags: InstFlags::NONE,
                        result: ge_v,
                        ops_start: cos,
                        ops_len: col,
                        aux: ICmpPred::Sge as u16,
                    },
                );
                let and_id = func.insts.len() as u32;
                let and_v = func.alloc_value(and_id, TypeId::I1, wz_ir::ValueFlags::NONE);
                let (aos, aol) = func.push_operands(&[m.cond.raw(), ge_v.raw()]);
                func.insert_inst_before(
                    last_iid,
                    wz_ir::Inst {
                        op: Opcode::And,
                        flags: InstFlags::NONE,
                        result: and_v,
                        ops_start: aos,
                        ops_len: aol,
                        aux: 0,
                    },
                );
                and_v
            } else {
                m.cond
            };
            let (new_then, new_else) = if m.equals_cond {
                (orig_then, orig_else)
            } else {
                (orig_else, orig_then)
            };
            let (os, ol) = func.push_operands(&[br_cond.raw(), new_then.raw(), new_else.raw()]);
            func.insts[last_iid.index()].ops_start = os;
            func.insts[last_iid.index()].ops_len = ol;
            changed = true;
            if !m.equals_cond {
                for bw in &mut func.branch_weights {
                    if bw.0 == m.bb {
                        std::mem::swap(&mut bw.1, &mut bw.2);
                    }
                }
            }
            dead_insts.push(m.cmp_iid);

            if orig_then != orig_else {
                let non_neg_bb = if m.non_neg_when_cmp_true {
                    orig_then
                } else {
                    orig_else
                };
                if non_neg_bb != m.bb && cfg.preds(non_neg_bb) == [m.bb] {
                    replace_uses_dominated_by(func, &dom, non_neg_bb, m.sel_res, m.non_neg_val);
                    cand_dead_selects.push((m.sel_iid, m.sel_res));
                }
            }

            // If `m.cond` is a pure `ICmp` in a strictly dominating block in the exact same
            // innermost loop whose only remaining consumer will be this `Branch` (once the
            // sentinel `Select` is unlinked), sink it right before `Branch` for `cmp + jcc`.
            if m.extra_ge_thresh.is_none()
                && let Some((cond_iid, cond_inst)) = def_inst_id(func, m.cond)
                && cond_inst.op == Opcode::ICmp
            {
                let cond_bb = func.inst_links[cond_iid.index()].block;
                if cond_bb.is_valid()
                    && cond_bb != m.bb
                    && loops.loop_of(cond_bb) == loops.loop_of(m.bb)
                {
                    sink_icmps.push((cond_iid, last_iid));
                }
            }
        } else if m.extra_ge_thresh.is_some() {
            continue;
        } else if m.equals_cond {
            repl_map.insert(m.cmp_res, m.cond);
            dead_insts.push(m.cmp_iid);
            changed = true;
        } else {
            let (os, ol) = func.push_operands(&[m.cond.raw()]);
            let slot = &mut func.insts[m.cmp_iid.index()];
            slot.op = Opcode::Not;
            slot.flags = InstFlags::NONE;
            slot.ops_start = os;
            slot.ops_len = ol;
            slot.aux = 0;
            changed = true;
        }
    }

    if !changed {
        return false;
    }

    if !repl_map.is_empty() {
        batch_replace_uses(func, &repl_map);
    }
    if !dead_insts.is_empty() {
        batch_unlink_insts_clean(func, &dead_insts);
    }
    // Immediately unlink sentinel `Select` instructions that became dead so their condition
    // `ICmp` drops to single-use and can sink right before `Branch`.
    if !cand_dead_selects.is_empty() {
        let mid_uses = value_use_counts(func);
        let mut dead_sels: Vec<InstId> = Vec::new();
        for (sel_iid, sel_res) in cand_dead_selects {
            if func.inst_links[sel_iid.index()].block.is_valid()
                && mid_uses.get(sel_res.index()).copied().unwrap_or(0) == 0
            {
                dead_sels.push(sel_iid);
            }
        }
        if !dead_sels.is_empty() {
            batch_unlink_insts_clean(func, &dead_sels);
        }
    }
    if !sink_icmps.is_empty() {
        let post_uses = value_use_counts(func);
        for (cond_iid, br_iid) in sink_icmps {
            if !func.inst_links[cond_iid.index()].block.is_valid()
                || !func.inst_links[br_iid.index()].block.is_valid()
            {
                continue;
            }
            let cv = func.insts[cond_iid.index()].result;
            if post_uses.get(cv.index()).copied().unwrap_or(0) == 1 {
                move_inst_before(func, cond_iid, br_iid);
            }
        }
    }
    true
}

/// Folds `Branch(ICmp(pred, x, const))` conditions whose outcome is statically proven true or
/// false by dominating branch guards and signed interval arithmetic (e.g., slice bounds checks
/// `Ult(i + 1, 1024)` guarded by `Ult(i, 1024)` + `And(i, 31) < 31`).
fn fold_dom_icmp_branch_const(func: &mut Function) -> bool {
    struct Cand {
        bb: BlockId,
        cmp_iid: InstId,
        cmp_res: ValueId,
        x: ValueId,
        pred: ICmpPred,
        c_u: u128,
        w: u8,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&term);
        if bops.len() < 3 || bops[1] == bops[2] {
            continue;
        }
        let cond = ValueId::new(bops[0]);
        let Some((cmp_iid, cmp)) = def_inst_id(func, cond) else {
            continue;
        };
        if cmp.op != Opcode::ICmp || func.inst_links[cmp_iid.index()].block != bb {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(cmp.aux) else {
            continue;
        };
        let cops = func.inst_raw_operands(&cmp);
        if cops.len() < 2 {
            continue;
        }
        let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let Some(w) = func.value_type(a).and_then(|t| t.int_bits()) else {
            continue;
        };
        if !(8..=64).contains(&w) {
            continue;
        }
        let mask = mask_bits(u128::MAX, w);
        let norm = if let Some((cv, cw)) = const_int_of(func, b)
            && cw == w
        {
            Some((a, pred, cv & mask))
        } else if let Some((cv, cw)) = const_int_of(func, a)
            && cw == w
        {
            Some((b, swap_pred(pred), cv & mask))
        } else {
            None
        };
        if let Some((x, p, c_u)) = norm {
            cands.push(Cand {
                bb,
                cmp_iid,
                cmp_res: cmp.result,
                x,
                pred: p,
                c_u,
                w,
            });
        }
    }
    if cands.is_empty() {
        return false;
    }

    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_insts: Vec<InstId> = Vec::new();
    for c in cands {
        if c.bb != BlockId::new(0) && dom.idom(c.bb).is_none() {
            continue;
        }
        let mut bounds = FxHashMap::default();
        collect_dominating_signed_bounds(func, &cfg, &dom, c.bb, c.w, &mut bounds);
        if bounds.values().any(|&(lo, hi)| lo > hi) {
            continue;
        }
        let Some((lo, hi)) = eval_signed_interval(func, c.x, c.w, &bounds, 4) else {
            continue;
        };
        let c_s = sign_extend_u128(c.c_u, c.w);
        let known = match c.pred {
            ICmpPred::Slt => {
                if hi < c_s {
                    Some(true)
                } else if lo >= c_s {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Sle => {
                if hi <= c_s {
                    Some(true)
                } else if lo > c_s {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Sgt => {
                if lo > c_s {
                    Some(true)
                } else if hi <= c_s {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Sge => {
                if lo >= c_s {
                    Some(true)
                } else if hi < c_s {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Eq => {
                if lo == hi && lo == c_s {
                    Some(true)
                } else if c_s < lo || c_s > hi {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ne => {
                if c_s < lo || c_s > hi {
                    Some(true)
                } else if lo == hi && lo == c_s {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ult if lo >= 0 => {
                if (hi as u128) < c.c_u {
                    Some(true)
                } else if (lo as u128) >= c.c_u {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ule if lo >= 0 => {
                if (hi as u128) <= c.c_u {
                    Some(true)
                } else if (lo as u128) > c.c_u {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ugt if lo >= 0 => {
                if (lo as u128) > c.c_u {
                    Some(true)
                } else if (hi as u128) <= c.c_u {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Uge if lo >= 0 => {
                if (lo as u128) >= c.c_u {
                    Some(true)
                } else if (hi as u128) < c.c_u {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(val) = known {
            let cv = insert_const_int_before(func, c.cmp_iid, TypeId::I1, u128::from(val));
            repl_map.insert(c.cmp_res, cv);
            dead_insts.push(c.cmp_iid);
        }
    }
    if repl_map.is_empty() {
        return false;
    }
    batch_replace_uses(func, &repl_map);
    batch_unlink_insts_clean(func, &dead_insts);
    true
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MinMaxOp {
    SMax,
    SMin,
    UMax,
    UMin,
}

impl MinMaxOp {
    fn pred(self) -> ICmpPred {
        match self {
            Self::SMax => ICmpPred::Sgt,
            Self::SMin => ICmpPred::Slt,
            Self::UMax => ICmpPred::Ugt,
            Self::UMin => ICmpPred::Ult,
        }
    }
}

/// Recognizes integer `Select(ICmp(pred, a, b), a, b)` (and swapped arm order).
fn match_int_minmax(
    func: &Function,
    sel_iid: InstId,
) -> Option<(MinMaxOp, InstId, ValueId, ValueId)> {
    let sel = func.insts[sel_iid.index()];
    if sel.op != Opcode::Select || !sel.result.is_valid() {
        return None;
    }
    let ty = func.value_type(sel.result)?;
    ty.int_bits()?;
    let sops = func.inst_raw_operands(&sel);
    if sops.len() < 3 {
        return None;
    }
    let (cond, tv, fv) = (
        ValueId::new(sops[0]),
        ValueId::new(sops[1]),
        ValueId::new(sops[2]),
    );
    let (cmp_iid, cmp) = def_inst_id(func, cond)?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(&cmp);
    if cops.len() < 2 {
        return None;
    }
    let (ca, cb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let norm_pred = if (ca, cb) == (tv, fv) {
        pred
    } else if (ca, cb) == (fv, tv) {
        invert_pred(pred)
    } else {
        return None;
    };
    let kind = match norm_pred {
        ICmpPred::Sgt | ICmpPred::Sge => MinMaxOp::SMax,
        ICmpPred::Slt | ICmpPred::Sle => MinMaxOp::SMin,
        ICmpPred::Ugt | ICmpPred::Uge => MinMaxOp::UMax,
        ICmpPred::Ult | ICmpPred::Ule => MinMaxOp::UMin,
        _ => return None,
    };
    Some((kind, cmp_iid, tv, fv))
}

fn depends_on_val_in_block(
    func: &Function,
    bb: BlockId,
    start: ValueId,
    target: ValueId,
    depth: u8,
) -> bool {
    if start == target {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some((iid, inst)) = def_inst_id(func, start) else {
        return false;
    };
    if func.inst_links[iid.index()].block != bb || inst.op == Opcode::Phi {
        return false;
    }
    let mut found = false;
    for_each_inst_value_use(func, &inst, |u| {
        if !found && depends_on_val_in_block(func, bb, u, target, depth - 1) {
            found = true;
        }
    });
    found
}

/// Optimizes single-block self-loops:
/// 1. Reassociates `op(x, op(y, z))` -> `op(op(x, y), z)` for integer `SMax`/`SMin`/`UMax`/`UMin`
///    when `z` carries a loop-`Phi` recurrence fed by the outer `op` and `x`/`y` are independent,
///    shortening the loop-carried critical path without changing any bit result.
/// 2. Sinks a pure non-volatile `Load` feeding a `Phi` backedge past the last use of that `Phi`
///    (before the `Load`'s first use) so regalloc coalesces the `Phi` with zero backedge copies.
fn reassociate_loop_minmax_and_sink_phi_load(func: &mut Function) -> bool {
    let mut changed = false;
    let mut uses_cache: Option<Vec<u32>> = None;

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold {
            continue;
        }
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&term);
        if bops.len() < 3
            || (BlockId::new(bops[1]) != bb && BlockId::new(bops[2]) != bb)
        {
            continue;
        }

        // Collect `(phi_result, backedge_val)` pairs in this self-loop block.
        let mut self_phis: Vec<(ValueId, ValueId)> = Vec::new();
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let mut back_v = None;
            func.for_each_phi_incoming(&inst, |pred, inc| {
                if pred == bb {
                    back_v = Some(inc);
                }
            });
            if let Some(bv) = back_v {
                self_phis.push((inst.result, bv));
            }
        }
        if self_phis.is_empty() {
            continue;
        }

        // 1. Associative loop-carried MinMax reassociation.
        let mut reassoc: Vec<(InstId, InstId, InstId, InstId, MinMaxOp, ValueId, ValueId, ValueId)> =
            Vec::new();
        let mut used_outer: FxHashSet<InstId> = FxHashSet::default();
        for &(phi_v, back_v) in &self_phis {
            let Some((outer_iid, _)) = def_inst_id(func, back_v) else {
                continue;
            };
            if func.inst_links[outer_iid.index()].block != bb || used_outer.contains(&outer_iid) {
                continue;
            }
            let Some((kind, outer_cmp, oa, ob)) = match_int_minmax(func, outer_iid) else {
                continue;
            };
            if oa == ob || func.inst_links[outer_cmp.index()].block != bb {
                continue;
            }
            let uc = uses_cache.get_or_insert_with(|| value_use_counts(func));
            if uc.get(func.insts[outer_cmp.index()].result.index()).copied().unwrap_or(0) != 1 {
                continue;
            }
            // Identify `(x, inner_v)` where `inner_v` is the same `kind` MinMax and its ONLY
            // two uses are `outer_cmp` and `outer_iid`.
            let try_orient = |x: ValueId, inner_v: ValueId| -> Option<(InstId, InstId, ValueId, ValueId)> {
                if depends_on_val_in_block(func, bb, x, phi_v, 8) {
                    return None;
                }
                if uc.get(inner_v.index()).copied().unwrap_or(0) != 2 {
                    return None;
                }
                let (inner_iid, _) = def_inst_id(func, inner_v)?;
                if func.inst_links[inner_iid.index()].block != bb {
                    return None;
                }
                let (ikind, inner_cmp, ia, ib) = match_int_minmax(func, inner_iid)?;
                if ikind != kind
                    || func.inst_links[inner_cmp.index()].block != bb
                    || uc.get(func.insts[inner_cmp.index()].result.index()).copied().unwrap_or(0) != 1
                {
                    return None;
                }
                let a_dep = depends_on_val_in_block(func, bb, ia, phi_v, 8);
                let b_dep = depends_on_val_in_block(func, bb, ib, phi_v, 8);
                if a_dep && !b_dep {
                    Some((inner_iid, inner_cmp, ib, ia))
                } else if b_dep && !a_dep {
                    Some((inner_iid, inner_cmp, ia, ib))
                } else {
                    None
                }
            };
            if let Some((inner_iid, inner_cmp, y, z)) = try_orient(oa, ob) {
                used_outer.insert(outer_iid);
                reassoc.push((outer_iid, outer_cmp, inner_iid, inner_cmp, kind, oa, y, z));
            } else if let Some((inner_iid, inner_cmp, y, z)) = try_orient(ob, oa) {
                used_outer.insert(outer_iid);
                reassoc.push((outer_iid, outer_cmp, inner_iid, inner_cmp, kind, ob, y, z));
            }
        }
        for (outer_iid, outer_cmp, inner_iid, inner_cmp, kind, x, y, z) in reassoc {
            // Rewrite `inner` to `op(x, y)` placed right before `outer_cmp` (Wait: after both x and y,
            // which are strictly before `inner_iid` or `outer_iid`!). Placing both `inner_cmp` and
            // `inner_iid` right before `outer_cmp` guarantees both `x` and `y` dominate them AND
            // `z` is computed independently before `outer_cmp`!
            let pred = kind.pred() as u16;
            let (c1_s, c1_l) = func.push_operands(&[x.raw(), y.raw()]);
            let c1 = &mut func.insts[inner_cmp.index()];
            c1.aux = pred;
            c1.ops_start = c1_s;
            c1.ops_len = c1_l;
            let c1_res = c1.result;
            let (s1_s, s1_l) = func.push_operands(&[c1_res.raw(), x.raw(), y.raw()]);
            let s1 = &mut func.insts[inner_iid.index()];
            s1.ops_start = s1_s;
            s1.ops_len = s1_l;
            let xy_res = s1.result;

            let (c2_s, c2_l) = func.push_operands(&[xy_res.raw(), z.raw()]);
            let c2 = &mut func.insts[outer_cmp.index()];
            c2.aux = pred;
            c2.ops_start = c2_s;
            c2.ops_len = c2_l;
            let c2_res = c2.result;
            let (s2_s, s2_l) = func.push_operands(&[c2_res.raw(), xy_res.raw(), z.raw()]);
            let s2 = &mut func.insts[outer_iid.index()];
            s2.ops_start = s2_s;
            s2.ops_len = s2_l;

            // Move `inner_cmp` and `inner_iid` right before `outer_cmp` so `x` (if defined
            // after original `inner_iid`) dominates them.
            move_inst_before(func, inner_cmp, outer_cmp);
            move_inst_before(func, inner_iid, outer_cmp);
            uses_cache = None;
            changed = true;
        }

        // 2. Sink pure backedge `Load` past last use of its paired `Phi` (before load's first use).
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut moves: Vec<(InstId, InstId)> = Vec::new();
        for &(phi_v, back_v) in &self_phis {
            let Some((ld_iid, ld_inst)) = def_inst_id(func, back_v) else {
                continue;
            };
            if ld_inst.op != Opcode::Load
                || ld_inst.flags.contains(InstFlags::VOLATILE)
                || func.inst_links[ld_iid.index()].block != bb
            {
                continue;
            }
            let Some(ld_pos) = bb_insts.iter().position(|&id| id == ld_iid) else {
                continue;
            };
            let mut last_phi_use: Option<usize> = None;
            let mut first_ld_use: Option<usize> = None;
            for (pos, &iid) in bb_insts.iter().enumerate() {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    continue;
                }
                for_each_inst_value_use(func, &inst, |u| {
                    if u == phi_v {
                        last_phi_use = Some(pos);
                    }
                    if u == back_v && first_ld_use.is_none() {
                        first_ld_use = Some(pos);
                    }
                });
            }
            let (Some(lp), Some(fl)) = (last_phi_use, first_ld_use) else {
                continue;
            };
            if !(ld_pos < lp && lp < fl) {
                continue;
            }
            let mem_clean = bb_insts[ld_pos + 1..=lp].iter().all(|&iid| {
                matches!(
                    classify_inst_effect(func, &func.insts[iid.index()], None),
                    EffectKind::Pure | EffectKind::ReadOnly
                )
            });
            if mem_clean {
                moves.push((ld_iid, bb_insts[lp + 1]));
            }
        }
        let mut moved: FxHashSet<InstId> = FxHashSet::default();
        for (ld_iid, before_iid) in moves {
            if moved.contains(&before_iid) || moved.contains(&ld_iid) {
                continue;
            }
            move_inst_before(func, ld_iid, before_iid);
            moved.insert(ld_iid);
            changed = true;
        }
    }

    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, OptLevel, TypeId, verify_module};
    use wz_target::TargetSpec;

    use crate::passes::InstCombinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_dom_ult_srem_pow2_and_sub_sentinel_select() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "step_dom",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let i = b.param(0);
            let b0 = b.create_block();
            let b_ok = b.create_block();
            let b_use = b.create_block();
            let b_safe = b.create_block();
            let b_exit = b.create_block();
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1024 = b.const_int(TypeId::I64, 1024);
            let in_bounds = b.icmp(ICmpPred::Ult, i, c1024);
            b.branch(in_bounds, b_ok, b_exit);

            b.switch_to_block(b_ok);
            let c32 = b.const_int(TypeId::I64, 32);
            let c1 = b.const_int(TypeId::I64, 1);
            let cm1 = b.const_int(TypeId::I64, u128::from(u64::MAX));
            let rem = b.binop(Opcode::SRem, InstFlags::NONE, i, c32);
            let has_left = b.icmp(ICmpPred::Sgt, rem, c0);
            let im1 = b.sub(i, c1);
            let j = b.select(has_left, im1, cm1);
            let j_ok = b.icmp(ICmpPred::Sge, j, c0);
            b.branch(j_ok, b_use, b_exit);

            b.switch_to_block(b_use);
            let bce = b.icmp(ICmpPred::Ult, j, c1024);
            b.branch(bce, b_safe, b_exit);

            b.switch_to_block(b_safe);
            b.ret(&[j]);

            b.switch_to_block(b_exit);
            b.ret(&[c0]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert!(
            !f.insts.iter().enumerate().any(|(idx, inst)| {
                f.inst_links[idx].block.is_valid() && inst.op == Opcode::SRem
            }),
            "dominating Ult(i, 1024) must fold SRem(i, 32) to And(i, 31)"
        );
        // `b_safe` should return `im1` directly instead of the sentinel `Select`.
        let b_safe = wz_ir::BlockId::new(3);
        let ret_inst = f.insts[f.blocks[b_safe.index()].last_inst.index()];
        let ret_v = wz_ir::ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        let def_op = f.insts[f.value_meta(ret_v).unwrap().def as usize].op;
        assert_ne!(def_op, Opcode::Select, "sentinel Select should be bypassed");
        // `b_use` bounds check `Ult(i - 1, 1024)` should fold to constant `true`.
        let b_use = wz_ir::BlockId::new(2);
        let br_inst = f.insts[f.blocks[b_use.index()].last_inst.index()];
        let cond_v = wz_ir::ValueId::new(f.inst_raw_operands(&br_inst)[0]);
        assert_eq!(
            crate::passes::util::const_int_of(f, cond_v),
            Some((1, 1)),
            "dominating bounds must fold Ult(i - 1, 1024) to true"
        );
    }

    #[test]
    fn reassociates_self_loop_smax_and_sinks_backedge_load() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sw_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (ptr, n) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            let bloop = b.create_block();
            let bexit = b.create_block();
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            let c3 = b.const_int(TypeId::I64, 3);
            b.jump(bloop);

            b.switch_to_block(bloop);
            let (iv_phi, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let (diag_phi, diag) = b.phi(TypeId::I64, &[(b0, c0)]);
            let (left_phi, left) = b.phi(TypeId::I64, &[(b0, c0)]);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, iv, c3);
            let ep = b.ptr_offset(ptr, off);
            let up = b.load(ep, TypeId::I64, 8);
            let dscore = b.add(diag, c2);
            let c_ul = b.icmp(ICmpPred::Sgt, up, left);
            let m_ul = b.select(c_ul, up, left);
            let m_ul2 = b.sub(m_ul, c2);
            let c_in = b.icmp(ICmpPred::Sgt, dscore, m_ul2);
            let m_in = b.select(c_in, dscore, m_ul2);
            let c_out = b.icmp(ICmpPred::Sgt, c0, m_in);
            let cur = b.select(c_out, c0, m_in);
            b.store(ep, cur, 8);
            let next_iv = b.add(iv, c1);
            b.add_phi_incoming(iv_phi, bloop, next_iv);
            b.add_phi_incoming(diag_phi, bloop, up);
            b.add_phi_incoming(left_phi, bloop, cur);
            let cont = b.icmp(ICmpPred::Slt, next_iv, n);
            b.branch(cont, bloop, bexit);

            b.switch_to_block(bexit);
            b.ret(&[cur]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let bloop = wz_ir::BlockId::new(1);
        let insts: Vec<wz_ir::InstId> = f.block_insts(bloop).collect();
        let load_pos = insts
            .iter()
            .position(|&id| f.insts[id.index()].op == Opcode::Load)
            .unwrap();
        // `dscore = add(diag, 2)` must precede the sunk `up = load(ep)`.
        let add_pos = insts
            .iter()
            .position(|&id| {
                let ins = f.insts[id.index()];
                ins.op == Opcode::Add
                    && f.inst_raw_operands(&ins)[0] == f.insts[insts[1].index()].result.raw()
            })
            .unwrap();
        assert!(
            add_pos < load_pos,
            "backedge Load should sink past last use of its paired Phi (add_pos={add_pos}, load_pos={load_pos})"
        );
        // `max(0, max(dscore, m_ul2))` should reassociate so `dscore` is directly compared with `0`.
        let add_res = f.insts[insts[add_pos].index()].result;
        let has_reassoc_cmp = insts.iter().any(|&id| {
            let ins = f.insts[id.index()];
            if ins.op != Opcode::ICmp {
                return false;
            }
            let ops = f.inst_raw_operands(&ins);
            let (a, b) = (wz_ir::ValueId::new(ops[0]), wz_ir::ValueId::new(ops[1]));
            (a == add_res && crate::passes::util::const_int_of(f, b) == Some((0, 64)))
                || (b == add_res && crate::passes::util::const_int_of(f, a) == Some((0, 64)))
        });
        assert!(
            has_reassoc_cmp,
            "associative SMax reassociation should compare const 0 directly with dscore"
        );
    }
}
