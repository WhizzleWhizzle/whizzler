//! Dominator-scoped boolean peeling and lookup helpers for [`super::GvnPass`].
//!
//! Unwraps Rust's `I8`/`I1` boolean conversions (`Not`, `Xor(_, 1)`, `Trunc(ZExt(b_i1))`,
//! `ICmp(Eq/Ne, ZExt(b_i1), 0/1)`, `And`/`Or` short-circuit chains) and consults
//! `known_consts` so dominated `Select(cond, null, &slot)` and redundant branches fold
//! cleanly before `SroaMem2RegPass` checks whether stack slots escape.

use rustc_hash::FxHashMap;
use wz_ir::{Function, ICmpPred, Inst, InstId, Opcode, TypeId, ValueFlags, ValueId};

use super::{ExprKey, KnownConstEntry, invert_icmp_key, lookup_known_bool, resolve_val};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, mask_bits, replace_use_in_inst, sign_extend_bits,
};

/// Extracts the inner `I1` value from `ZExt(b_i1)` or `SExt(b_i1)` when `masked` is an
/// exact boolean comparison constant (`0` or `1` for `ZExt`; `0` or all-ones for `SExt`).
/// Returns `Some((b_i1, target_bool))` where `key == masked` iff `b_i1 == target_bool`.
fn peel_ext_bool_eq_const(
    func: &Function,
    replacements: &[Option<ValueId>],
    key: ValueId,
    bits: u8,
    masked: u128,
) -> Option<(ValueId, bool)> {
    if func.value_type(key) == Some(TypeId::I1) && (masked == 0 || masked == 1) {
        return Some((key, masked == 1));
    }
    let meta = func.value_meta(key)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let inner_raw = *func.inst_raw_operands(inst).first()?;
    let inner = resolve_val(replacements, ValueId::new(inner_raw));
    if func.value_type(inner) != Some(TypeId::I1) {
        return None;
    }
    match inst.op {
        Opcode::ZExt if masked == 0 || masked == 1 => Some((inner, masked == 1)),
        Opcode::SExt if masked == 0 || masked == mask_bits(u128::MAX, bits) => {
            Some((inner, masked != 0))
        }
        _ => None,
    }
}

/// Records `root_cond == root_truth` plus peeled `Not` / `Xor(_, 1)` / `And` / `Or` /
/// `Trunc(ZExt(b_i1))` / `ICmp(Eq/Ne, ZExt(b_i1), 0/1)` facts into `known_bools` and
/// `known_cmps`, pushing undo records onto `bool_undo` and `cmp_undo`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_peeled_bool_facts(
    func: &Function,
    replacements: &[Option<ValueId>],
    root_cond: ValueId,
    root_truth: bool,
    known_bools: &mut FxHashMap<ValueId, bool>,
    bool_undo: &mut Vec<(ValueId, Option<bool>)>,
    val_to_cmp_key: &FxHashMap<ValueId, ExprKey>,
    known_cmps: &mut FxHashMap<ExprKey, bool>,
    cmp_undo: &mut Vec<(ExprKey, Option<bool>)>,
) {
    let mut stack: [(ValueId, bool, u8); 8] = [(root_cond, root_truth, 6); 8];
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let (raw_cond, truth, depth) = stack[sp];
        let cond = resolve_val(replacements, raw_cond);
        let prev = known_bools.insert(cond, truth);
        bool_undo.push((cond, prev));

        if let Some(key) = val_to_cmp_key.get(&cond).cloned() {
            let prev_k = known_cmps.insert(key.clone(), truth);
            cmp_undo.push((key.clone(), prev_k));
            if let Some(inv) = invert_icmp_key(&key) {
                let prev_inv = known_cmps.insert(inv.clone(), !truth);
                cmp_undo.push((inv, prev_inv));
            }
        }

        if depth == 0 {
            continue;
        }
        let Some(meta) = func.value_meta(cond) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            continue;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Not if !ops.is_empty() && sp < stack.len() => {
                stack[sp] = (ValueId::new(ops[0]), !truth, depth - 1);
                sp += 1;
            }
            Opcode::Xor if ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                let lhs = resolve_val(replacements, ValueId::new(ops[0]));
                let rhs = resolve_val(replacements, ValueId::new(ops[1]));
                let next = if let Some((c, _)) = const_int_of(func, rhs) {
                    Some((lhs, if (c & 1) != 0 { !truth } else { truth }))
                } else if let Some((c, _)) = const_int_of(func, lhs) {
                    Some((rhs, if (c & 1) != 0 { !truth } else { truth }))
                } else {
                    None
                };
                if let Some((x, t)) = next
                    && sp < stack.len()
                {
                    stack[sp] = (x, t, depth - 1);
                    sp += 1;
                }
            }
            Opcode::And if truth && ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[0]), true, depth - 1);
                    sp += 1;
                }
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[1]), true, depth - 1);
                    sp += 1;
                }
            }
            Opcode::Or if !truth && ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[0]), false, depth - 1);
                    sp += 1;
                }
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[1]), false, depth - 1);
                    sp += 1;
                }
            }
            Opcode::Trunc if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
                let inner = resolve_val(replacements, ValueId::new(ops[0]));
                if let Some(imeta) = func.value_meta(inner)
                    && !imeta.flags.contains(ValueFlags::IS_PARAM)
                    && let Some(zinst) = func.insts.get(imeta.def as usize)
                    && matches!(zinst.op, Opcode::ZExt | Opcode::SExt)
                    && let Some(&b_raw) = func.inst_raw_operands(zinst).first()
                {
                    let b = resolve_val(replacements, ValueId::new(b_raw));
                    if func.value_type(b) == Some(TypeId::I1) && sp < stack.len() {
                        stack[sp] = (b, truth, depth - 1);
                        sp += 1;
                    }
                }
            }
            Opcode::ICmp if ops.len() == 2 => {
                let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                    continue;
                };
                if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                    continue;
                }
                let lhs = resolve_val(replacements, ValueId::new(ops[0]));
                let rhs = resolve_val(replacements, ValueId::new(ops[1]));
                let Some((key, c_val)) = (if let Some((c, _)) = const_int_of(func, rhs) {
                    const_int_of(func, lhs).is_none().then_some((lhs, c))
                } else if let Some((c, _)) = const_int_of(func, lhs) {
                    Some((rhs, c))
                } else {
                    None
                }) else {
                    continue;
                };
                let Some(bits) = func.value_type(key).and_then(|t| t.int_bits()) else {
                    continue;
                };
                let masked = mask_bits(c_val, bits);
                if let Some((b_i1, eq_target)) =
                    peel_ext_bool_eq_const(func, replacements, key, bits, masked)
                {
                    let eff_eq =
                        (truth && pred == ICmpPred::Eq) || (!truth && pred == ICmpPred::Ne);
                    let b_truth = if eff_eq { eq_target } else { !eq_target };
                    if sp < stack.len() {
                        stack[sp] = (b_i1, b_truth, depth - 1);
                        sp += 1;
                    }
                }
            }
            _ => {}
        }
    }
}

fn eval_icmp_const(pred: ICmpPred, a: u128, b: u128, bits: u8) -> bool {
    let ua = mask_bits(a, bits);
    let ub = mask_bits(b, bits);
    match pred {
        ICmpPred::Eq => ua == ub,
        ICmpPred::Ne => ua != ub,
        ICmpPred::Ult => ua < ub,
        ICmpPred::Ule => ua <= ub,
        ICmpPred::Ugt => ua > ub,
        ICmpPred::Uge => ua >= ub,
        ICmpPred::Slt => sign_extend_bits(ua, bits) < sign_extend_bits(ub, bits),
        ICmpPred::Sle => sign_extend_bits(ua, bits) <= sign_extend_bits(ub, bits),
        ICmpPred::Sgt => sign_extend_bits(ua, bits) > sign_extend_bits(ub, bits),
        ICmpPred::Sge => sign_extend_bits(ua, bits) >= sign_extend_bits(ub, bits),
    }
}

/// Checks whether `cond` has a known truth value under dominating branch/switch facts,
/// peeling wrapped `Not` / `Xor(_, 1)` / `Trunc(ZExt(b_i1))` / `ICmp(Eq/Ne, ZExt(b_i1), 0/1)`
/// and evaluating `known_consts` comparisons.
#[allow(clippy::too_many_arguments)]
pub(super) fn lookup_peeled_known_bool(
    func: &Function,
    replacements: &[Option<ValueId>],
    cond: ValueId,
    known_bools: &FxHashMap<ValueId, bool>,
    known_consts: &FxHashMap<ValueId, KnownConstEntry>,
    val_to_cmp_key: &FxHashMap<ValueId, ExprKey>,
    known_cmps: &FxHashMap<ExprKey, bool>,
) -> Option<bool> {
    lookup_peeled_inner(
        func,
        replacements,
        cond,
        known_bools,
        known_consts,
        val_to_cmp_key,
        known_cmps,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn lookup_peeled_inner(
    func: &Function,
    replacements: &[Option<ValueId>],
    raw_cond: ValueId,
    known_bools: &FxHashMap<ValueId, bool>,
    known_consts: &FxHashMap<ValueId, KnownConstEntry>,
    val_to_cmp_key: &FxHashMap<ValueId, ExprKey>,
    known_cmps: &FxHashMap<ExprKey, bool>,
    depth: u8,
) -> Option<bool> {
    let cond = resolve_val(replacements, raw_cond);
    if let Some(b) = lookup_known_bool(
        func,
        replacements,
        cond,
        known_bools,
        val_to_cmp_key,
        known_cmps,
    ) {
        return Some(b);
    }
    if let Some(&(_, _, c)) = known_consts.get(&cond) {
        return Some((c & 1) != 0);
    }
    if depth >= 4 {
        return None;
    }
    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Not if !ops.is_empty() => lookup_peeled_inner(
            func,
            replacements,
            ValueId::new(ops[0]),
            known_bools,
            known_consts,
            val_to_cmp_key,
            known_cmps,
            depth + 1,
        )
        .map(|b| !b),
        Opcode::Xor if ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
            let lhs = resolve_val(replacements, ValueId::new(ops[0]));
            let rhs = resolve_val(replacements, ValueId::new(ops[1]));
            if let Some((c, _)) = const_int_of(func, rhs) {
                return lookup_peeled_inner(
                    func,
                    replacements,
                    lhs,
                    known_bools,
                    known_consts,
                    val_to_cmp_key,
                    known_cmps,
                    depth + 1,
                )
                .map(|b| if (c & 1) != 0 { !b } else { b });
            }
            if let Some((c, _)) = const_int_of(func, lhs) {
                return lookup_peeled_inner(
                    func,
                    replacements,
                    rhs,
                    known_bools,
                    known_consts,
                    val_to_cmp_key,
                    known_cmps,
                    depth + 1,
                )
                .map(|b| if (c & 1) != 0 { !b } else { b });
            }
            None
        }
        Opcode::Trunc if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
            let inner = resolve_val(replacements, ValueId::new(ops[0]));
            if let Some(&(_, _, c)) = known_consts.get(&inner) {
                return Some((c & 1) != 0);
            }
            let imeta = func.value_meta(inner)?;
            if imeta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let zinst = func.insts.get(imeta.def as usize)?;
            if matches!(zinst.op, Opcode::ZExt | Opcode::SExt)
                && let Some(&b_raw) = func.inst_raw_operands(zinst).first()
            {
                let b = resolve_val(replacements, ValueId::new(b_raw));
                if func.value_type(b) == Some(TypeId::I1) {
                    return lookup_peeled_inner(
                        func,
                        replacements,
                        b,
                        known_bools,
                        known_consts,
                        val_to_cmp_key,
                        known_cmps,
                        depth + 1,
                    );
                }
            }
            None
        }
        Opcode::ICmp if ops.len() == 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let lhs = resolve_val(replacements, ValueId::new(ops[0]));
            let rhs = resolve_val(replacements, ValueId::new(ops[1]));
            let bits = func.value_type(lhs).and_then(|t| t.int_bits())?;
            let lconst = const_int_of(func, lhs)
                .map(|(c, _)| c)
                .or_else(|| known_consts.get(&lhs).map(|&(_, _, c)| c));
            let rconst = const_int_of(func, rhs)
                .map(|(c, _)| c)
                .or_else(|| known_consts.get(&rhs).map(|&(_, _, c)| c));
            if let (Some(a), Some(b)) = (lconst, rconst) {
                return Some(eval_icmp_const(pred, a, b, bits));
            }
            if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                let pair = if let Some(c) = rconst {
                    Some((lhs, c))
                } else {
                    lconst.map(|c| (rhs, c))
                };
                if let Some((key, c_val)) = pair
                    && let Some((b_i1, eq_target)) =
                        peel_ext_bool_eq_const(func, replacements, key, bits, mask_bits(c_val, bits))
                    && let Some(b_truth) = lookup_peeled_inner(
                        func,
                        replacements,
                        b_i1,
                        known_bools,
                        known_consts,
                        val_to_cmp_key,
                        known_cmps,
                        depth + 1,
                    )
                {
                    let is_eq = b_truth == eq_target;
                    return Some(if pred == ICmpPred::Eq { is_eq } else { !is_eq });
                }
            }
            None
        }
        _ => None,
    }
}

/// Records dominated use-site rewrites for any operand defined by `Select(cond, t, f)`
/// where `cond` is now proven under dominating branch/switch facts at `inst_id`'s block,
/// even when the `Select` itself was defined in an earlier dominating block before the branch.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_dominated_select_uses(
    func: &Function,
    inst_id: InstId,
    inst: &Inst,
    replacements: &[Option<ValueId>],
    known_bools: &FxHashMap<ValueId, bool>,
    known_consts: &FxHashMap<ValueId, KnownConstEntry>,
    val_to_cmp_key: &FxHashMap<ValueId, ExprKey>,
    known_cmps: &FxHashMap<ExprKey, bool>,
    out: &mut Vec<(InstId, ValueId, ValueId)>,
) {
    if known_bools.is_empty() && known_consts.is_empty() && known_cmps.is_empty() {
        return;
    }
    for_each_inst_value_use(func, inst, |raw_u| {
        let ur = resolve_val(replacements, raw_u);
        let mut cur = ur;
        let mut changed = false;
        for _ in 0..4 {
            let Some(meta) = func.value_meta(cur) else {
                break;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                break;
            }
            let Some(def) = func.insts.get(meta.def as usize) else {
                break;
            };
            if def.op != Opcode::Select {
                break;
            }
            let ops = func.inst_raw_operands(def);
            if ops.len() < 3 {
                break;
            }
            let c = resolve_val(replacements, ValueId::new(ops[0]));
            let Some(truth) = lookup_peeled_known_bool(
                func,
                replacements,
                c,
                known_bools,
                known_consts,
                val_to_cmp_key,
                known_cmps,
            ) else {
                break;
            };
            let next =
                resolve_val(replacements, ValueId::new(if truth { ops[1] } else { ops[2] }));
            if next == cur {
                break;
            }
            cur = next;
            changed = true;
        }
        if changed && cur != ur {
            out.push((inst_id, ur, cur));
        }
    });
}

/// Applies dominated `Select` operand rewrites recorded during the GVN dominator walk.
pub(super) fn apply_dominated_select_uses(
    func: &mut Function,
    replacements: &[Option<ValueId>],
    rewrites: &mut Vec<(InstId, ValueId, ValueId)>,
) {
    for (use_iid, raw_old, raw_new) in rewrites.drain(..) {
        if func.inst_links[use_iid.index()].block.is_invalid() {
            continue;
        }
        let old_v = resolve_val(replacements, raw_old);
        let new_v = resolve_val(replacements, raw_new);
        if old_v != new_v {
            replace_use_in_inst(func, use_iid, old_v, new_v);
        }
    }
}

/// Infers an exact equality constant `key == k` when a branch comparison (`Ne`/`Ult`/`Ule`/
/// `Ugt`/`Uge`) against a constant narrows `key`'s unsigned range `[lo, hi]` (from
/// `func.value_ranges` or structural IR bounds like `ZExt(I1)`, `And(_, mask)`, `Select`, or
/// constant-valued `Phi`s) down to a single point (`lo == hi`).
///
/// Unlocks constant indexing and SROA on patterns such as `core::iter::once` (`i in [0, 1]`
/// with `i != 1 => i == 0`, or `i <u 1 => i == 0`) and `NonZero` / enum niche discriminants.
#[inline]
fn invert_icmp(p: ICmpPred) -> ICmpPred {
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

#[inline]
fn swap_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

pub(super) fn extract_range_implied_eq_const(
    func: &Function,
    replacements: &[Option<ValueId>],
    pred: ICmpPred,
    truth: bool,
    lhs: ValueId,
    rhs: ValueId,
    out: &mut Vec<(ValueId, TypeId, u128)>,
) {
    let eff_raw = if truth { pred } else { invert_icmp(pred) };
    let (key, eff, c_raw) = if let Some((c, _)) = const_int_of(func, rhs) {
        if const_int_of(func, lhs).is_some() {
            return;
        }
        (lhs, eff_raw, c)
    } else if let Some((c, _)) = const_int_of(func, lhs) {
        (rhs, swap_icmp(eff_raw), c)
    } else {
        return;
    };
    if eff == ICmpPred::Eq {
        return;
    }
    let Some(ty) = func.value_type(key) else {
        return;
    };
    let Some(bits) = ty.int_bits() else {
        return;
    };
    if bits == 0 || bits > 64 {
        return;
    }
    let max_u = mask_bits(u128::MAX, bits);
    let c = mask_bits(c_raw, bits);
    let (mut lo, mut hi) = unsigned_value_bounds(func, replacements, key, bits, max_u);

    match eff {
        ICmpPred::Ne => {
            if c == lo {
                lo = lo.saturating_add(1);
            } else if c == hi {
                if hi == 0 {
                    return;
                }
                hi -= 1;
            }
        }
        ICmpPred::Ult => {
            if c == 0 {
                return;
            }
            hi = hi.min(c - 1);
        }
        ICmpPred::Ule => {
            hi = hi.min(c);
        }
        ICmpPred::Ugt => {
            if c >= max_u {
                return;
            }
            lo = lo.max(c + 1);
        }
        ICmpPred::Uge => {
            lo = lo.max(c);
        }
        _ => return,
    }
    if lo == hi && !out.iter().any(|&(v, _, _)| v == key) {
        out.push((key, ty, lo));
    }
}

fn unsigned_value_bounds(
    func: &Function,
    replacements: &[Option<ValueId>],
    key: ValueId,
    bits: u8,
    max_u: u128,
) -> (u128, u128) {
    let mut lo = 0u128;
    let mut hi = max_u;
    if let Some(&(_, vr)) = func.value_ranges.iter().find(|&&(v, _)| v == key) {
        let rlo = mask_bits(u128::from(vr.lo), bits);
        let rhi = mask_bits(u128::from(vr.hi), bits);
        if rlo <= rhi {
            lo = lo.max(rlo);
            hi = hi.min(rhi);
        }
    }
    let Some(meta) = func.value_meta(key) else {
        return (lo, hi);
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return (lo, hi);
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return (lo, hi);
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let src = resolve_val(replacements, ValueId::new(ops[0]));
            if let Some(sb) = func.value_type(src).and_then(|t| t.int_bits())
                && sb < bits
            {
                hi = hi.min(mask_bits(u128::MAX, sb));
            }
        }
        Opcode::And if ops.len() >= 2 => {
            let a = resolve_val(replacements, ValueId::new(ops[0]));
            let b = resolve_val(replacements, ValueId::new(ops[1]));
            if let Some((m, _)) = const_int_of(func, b) {
                hi = hi.min(mask_bits(m, bits));
            } else if let Some((m, _)) = const_int_of(func, a) {
                hi = hi.min(mask_bits(m, bits));
            }
        }
        Opcode::LShr if ops.len() >= 2 => {
            let b = resolve_val(replacements, ValueId::new(ops[1]));
            if let Some((k, _)) = const_int_of(func, b)
                && k < u128::from(bits)
            {
                hi = hi.min(max_u >> (k as u32));
            }
        }
        Opcode::Select if ops.len() >= 3 => {
            let tv = resolve_val(replacements, ValueId::new(ops[1]));
            let fv = resolve_val(replacements, ValueId::new(ops[2]));
            if let (Some((ct, _)), Some((cf, _))) = (const_int_of(func, tv), const_int_of(func, fv))
            {
                let ct = mask_bits(ct, bits);
                let cf = mask_bits(cf, bits);
                lo = lo.max(ct.min(cf));
                hi = hi.min(ct.max(cf));
            }
        }
        Opcode::Phi => {
            let mut p_lo = u128::MAX;
            let mut p_hi = 0u128;
            let mut any = false;
            let mut all_const = true;
            func.for_each_phi_incoming(inst, |_, iv| {
                let rv = resolve_val(replacements, iv);
                if rv == key {
                    return;
                }
                if let Some((c, _)) = const_int_of(func, rv) {
                    let cm = mask_bits(c, bits);
                    p_lo = p_lo.min(cm);
                    p_hi = p_hi.max(cm);
                    any = true;
                } else {
                    all_const = false;
                }
            });
            if all_const && any && p_lo <= p_hi {
                lo = lo.max(p_lo);
                hi = hi.min(p_hi);
            }
        }
        _ => {}
    }
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::{GvnPass, SroaMem2RegPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_dominated_wrapped_bool_select_and_unlocks_sroa() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "peek_select_sroa",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb0 = b.create_block();
            let bb_body = b.create_block();
            let bb_exit = b.create_block();
            let x = b.param(0);
            let val = b.param(1);
            let slot = b.create_slot(8, 8);

            b.switch_to_block(bb0);
            let sptr = b.addr_of_slot(slot);
            b.store(sptr, val, 8);
            let z64 = b.const_int(TypeId::I64, 0);
            let is_none = b.icmp(ICmpPred::Eq, x, z64);
            let tag_i8 = b.cast(Opcode::ZExt, is_none, TypeId::I8);
            // Branch tests wrapped `Trunc(ZExt(is_none))` while body selects on `is_none`.
            let br_cond = b.cast(Opcode::Trunc, tag_i8, TypeId::I1);
            b.branch(br_cond, bb_exit, bb_body);

            b.switch_to_block(bb_body);
            let null_p = b.const_zero(TypeId::PTR);
            let chosen_p = b.select(is_none, null_p, sptr);
            let loaded = b.load(chosen_p, TypeId::I64, 8);
            b.ret(&[loaded]);

            b.switch_to_block(bb_exit);
            b.ret(&[z64]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let has_select = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|i| f.insts[i.index()].op == Opcode::Select)
        });
        assert!(!has_select, "dominated Select(is_none, null, &slot) must fold to &slot");
        let has_load = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|i| f.insts[i.index()].op == Opcode::Load)
        });
        assert!(!has_load, "folding Select must unlock SROA to eliminate stack Load");
    }

    #[test]
    fn folds_predominating_select_at_dominated_use_and_unlocks_sroa() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "peek_predom_select_sroa",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb0 = b.create_block();
            let bb_body = b.create_block();
            let bb_exit = b.create_block();
            let x = b.param(0);
            let val = b.param(1);
            let slot = b.create_slot(8, 8);

            b.switch_to_block(bb0);
            let sptr = b.addr_of_slot(slot);
            b.store(sptr, val, 8);
            let z64 = b.const_int(TypeId::I64, 0);
            let is_none = b.icmp(ICmpPred::Eq, x, z64);
            let null_p = b.const_zero(TypeId::PTR);
            // Select is defined in bb0 BEFORE Branch(is_none, bb_exit, bb_body)!
            let chosen_p = b.select(is_none, null_p, sptr);
            b.branch(is_none, bb_exit, bb_body);

            b.switch_to_block(bb_body);
            let loaded = b.load(chosen_p, TypeId::I64, 8);
            b.ret(&[loaded]);

            b.switch_to_block(bb_exit);
            b.ret(&[z64]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let has_load = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|i| f.insts[i.index()].op == Opcode::Load)
        });
        assert!(
            !has_load,
            "dominated use-site Select folding must rewrite Load(Select) -> Load(&slot) and unlock SROA"
        );
    }

    #[test]
    fn folds_once_range_ne_one_and_ult_one_to_zero_and_unlocks_sroa() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "once_idx_sroa",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let flag = b.param(0);
            let val = b.param(1);
            let slot = b.create_slot(8, 8);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_f = b.create_block();
            let bb_join = b.create_block();
            let bb_use = b.create_block();
            let bb_done = b.create_block();

            b.switch_to_block(bb0);
            let sptr = b.addr_of_slot(slot);
            b.store(sptr, val, 8);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            b.branch(flag, bb_t, bb_f);
            b.switch_to_block(bb_t);
            b.jump(bb_join);
            b.switch_to_block(bb_f);
            b.jump(bb_join);

            b.switch_to_block(bb_join);
            // `idx` is in `[0, 1]`; when `idx != 1`, GVN must prove `idx == 0` -> `[slot + 0]`!
            let (_, idx) = b.phi(TypeId::I64, &[(bb_t, c0), (bb_f, c1)]);
            let not_done = b.icmp(ICmpPred::Ne, idx, c1);
            b.branch(not_done, bb_use, bb_done);

            b.switch_to_block(bb_use);
            let byte_off = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx, c3);
            let elem_p = b.ptr_offset(sptr, byte_off);
            let loaded = b.load(elem_p, TypeId::I64, 8);
            b.ret(&[loaded]);

            b.switch_to_block(bb_done);
            b.ret(&[c0]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(crate::passes::InstCombinePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let has_load = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|i| f.insts[i.index()].op == Opcode::Load)
        });
        assert!(!has_load, "idx in [0,1] && idx != 1 must fold to 0 and unlock SROA");
    }
}
