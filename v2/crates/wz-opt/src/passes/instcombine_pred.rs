//! Predicate and vector boolean simplifications for `InstCombinePass`.
//!
//! 1. Sign-bit `LShr` zero/one comparisons -> `ICmp(Sge|Slt, x, 0)` (or single-bit `And` mask
//!    when upper bits are known zero), enabling direct AArch64 `tbz`/`tbnz` lowering.
//! 2. ASCII case-insensitive alphabetic range folding:
//!    `((b - 0x41) <=u 25) || ((b - 0x61) <=u 25)` -> `((b | 0x20) - 0x61) <=u 25`
//!    (and De Morgan `And` dual with `>u 25`), valid for all integer widths `>= 8`.
//! 3. Vector De Morgan & `Not(ICmp)` folding (skipping `Eq -> Ne` on vectors so ARM64 NEON
//!    keeps `cmeq + bic` instead of emitting `cmeq + mvn`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::pipeline::FunctionAnalysisCache;
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, insert_const_int_before, mask_bits,
    operand_pool_span, unlink_inst_clean, value_use_counts,
};

#[path = "instcombine_eq_pair.rs"]
mod eq_pair;
#[path = "instcombine_not_phi.rs"]
mod not_phi;
#[path = "instcombine_range.rs"]
pub(crate) mod instcombine_range;

pub(super) const PM_EXTRACT: u16 = 1 << 0;
pub(super) const PM_FDIV: u16 = 1 << 1;
pub(super) const PM_TRUNC: u16 = 1 << 2;
pub(super) const PM_PHI: u16 = 1 << 3;
pub(super) const PM_SELECT: u16 = 1 << 4;
pub(super) const PM_ICMP: u16 = 1 << 5;
pub(super) const PM_LSHR: u16 = 1 << 6;
pub(super) const PM_OR_AND: u16 = 1 << 7;
pub(super) const PM_VEC_NOT: u16 = 1 << 8;
pub(super) const PM_BITCAST: u16 = 1 << 9;
pub(super) const PM_SREM_SDIV: u16 = 1 << 10;
pub(super) const PM_BRANCH: u16 = 1 << 11;
pub(super) const PM_MEMCPY: u16 = 1 << 12;
pub(super) const PM_SUB: u16 = 1 << 13;
pub(super) const PM_CTZ: u16 = 1 << 14;
pub(super) const PM_SUB_AND: u16 = PM_SUB | PM_OR_AND;

fn scan_pred_op_mask(func: &Function, not_phis: &mut Vec<(InstId, InstId)>) -> u16 {
    let mut mask = 0u16;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::ExtractResult => mask |= PM_EXTRACT,
                Opcode::FDiv => mask |= PM_FDIV,
                Opcode::Trunc => mask |= PM_TRUNC,
                Opcode::Phi => mask |= PM_PHI,
                Opcode::Select => mask |= PM_SELECT,
                Opcode::ICmp => mask |= PM_ICMP,
                Opcode::LShr => mask |= PM_LSHR,
                Opcode::Or | Opcode::And => mask |= PM_OR_AND,
                Opcode::Not if inst.result.is_valid()
                    && func.value_type(inst.result).is_some_and(TypeId::is_vec) =>
                {
                    mask |= PM_VEC_NOT;
                }
                Opcode::Not if func.value_type(inst.result) == Some(TypeId::I1) => {
                    if let &[src] = func.inst_raw_operands(&inst)
                        && let Some((phi, p)) = def_inst_id(func, ValueId::new(src))
                        && p.op == Opcode::Phi && p.ops_len == 4
                    {
                        not_phis.push((iid, phi));
                    }
                }
                Opcode::Bitcast => mask |= PM_BITCAST,
                Opcode::SRem | Opcode::SDiv => mask |= PM_SREM_SDIV,
                Opcode::Branch => mask |= PM_BRANCH,
                Opcode::Memcpy => mask |= PM_MEMCPY,
                Opcode::Sub => mask |= PM_SUB,
                Opcode::Ctz => mask |= PM_CTZ,
                _ => {}
            }
        }
    }
    mask
}

pub(super) fn run(func: &mut Function, analyses: &mut FunctionAnalysisCache) -> (bool, u16) {
    let mut not_phis = Vec::new();
    let mut mask = scan_pred_op_mask(func, &mut not_phis);
    if mask == 0 {
        return (false, 0);
    }
    let mut changed = not_phi::fold(func, &not_phis);
    if (mask & PM_EXTRACT) != 0 && fold_const_overflow_extract(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & PM_FDIV) != 0 && fold_fdiv_pow2(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & (PM_TRUNC | PM_PHI)) == (PM_TRUNC | PM_PHI) && narrow_zext_bool_phi_trunc(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & (PM_ICMP | PM_SELECT)) == (PM_ICMP | PM_SELECT) && fold_select_neg_sge_zero(func) {
        changed = true;
        mask = u16::MAX;
    }
    if instcombine_range::run(func, analyses, mask) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & (PM_ICMP | PM_SELECT)) == (PM_ICMP | PM_SELECT) && fold_abs_zero_icmp(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & (PM_ICMP | PM_LSHR)) == (PM_ICMP | PM_LSHR) && fold_sign_bit_lshr_icmp(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & (PM_OR_AND | PM_ICMP)) == (PM_OR_AND | PM_ICMP) && fold_cmp_pairs(func) {
        changed = true;
        mask = u16::MAX;
    }
    if (mask & PM_VEC_NOT) != 0 && fold_vec_demorgan(func) {
        changed = true;
        mask = u16::MAX;
    }
    (changed, mask)
}

/// Exact IEEE-754 power-of-2 reciprocal: rewrites `FDiv(x, ±2^k)` to `FMul(x, ±2^-k)`
/// when both `2^k` and `2^-k` are strictly normal finite floats (`|k| <= 125` for `f32`,
/// `|k| <= 1021` for `f64`), which is bit-identical across all normals, subnormals,
/// `±0.0`, `±Inf`, and `NaN`.
fn fold_fdiv_pow2(func: &mut Function) -> bool {
    let mut rewrites: Vec<(InstId, TypeId, u128)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::FDiv || !inst.result.is_valid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else { continue };
            if !matches!(ty, TypeId::F32 | TypeId::F64) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let Some((_, c_inst)) = def_inst_id(func, ValueId::new(ops[1])) else { continue };
            if c_inst.op != Opcode::ConstFloat {
                continue;
            }
            let Some(&ConstData::Float(raw)) = func.aux_consts.get(c_inst.ops_start as usize) else {
                continue;
            };
            let recip_bits = match ty {
                TypeId::F64 => {
                    let b = raw as u64;
                    let s = b >> 63;
                    let e = (b >> 52) & 0x7FF;
                    let m = b & ((1u64 << 52) - 1);
                    if m == 0 && (2..=2044).contains(&e) {
                        Some(u128::from((s << 63) | ((2046 - e) << 52)))
                    } else {
                        None
                    }
                }
                TypeId::F32 => {
                    let b = raw as u32;
                    let s = b >> 31;
                    let e = (b >> 23) & 0xFF;
                    let m = b & ((1u32 << 23) - 1);
                    if m == 0 && (2..=252).contains(&e) {
                        Some(u128::from((s << 31) | ((254 - e) << 23)))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(rb) = recip_bits {
                rewrites.push((iid, ty, rb));
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (iid, ty, recip_bits) in rewrites {
        let lhs = ValueId::new(func.inst_raw_operands(&func.insts[iid.index()])[0]);
        let next_iid = func.insts.len() as u32;
        let c_vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Float(recip_bits));
        let actual = func.insert_inst_before(
            iid,
            Inst {
                op: Opcode::ConstFloat,
                flags: InstFlags::NONE,
                result: c_vid,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            },
        );
        func.values[c_vid.index()].def = actual.raw();
        let (os, ol) = func.push_operands(&[lhs.raw(), c_vid.raw()]);
        let slot = &mut func.insts[iid.index()];
        slot.op = Opcode::FMul;
        slot.ops_start = os;
        slot.ops_len = ol;
    }
    true
}

fn sign_extend_u128(v: u128, w: u8) -> i128 {
    if w >= 128 {
        v as i128
    } else {
        let shift = 128 - w;
        ((v << shift) as i128) >> shift
    }
}

fn eval_const_overflow(op: Opcode, signed: bool, a: u128, b: u128, w: u8) -> (u128, bool) {
    let mask = mask_bits(u128::MAX, w);
    let (a, b) = (a & mask, b & mask);
    match op {
        Opcode::AddOverflow => {
            let res = a.wrapping_add(b) & mask;
            let ovf = if signed {
                let (sa, sb, sr) = (sign_extend_u128(a, w), sign_extend_u128(b, w), sign_extend_u128(res, w));
                (sa >= 0 && sb >= 0 && sr < 0) || (sa < 0 && sb < 0 && sr >= 0)
            } else if w == 128 {
                a.overflowing_add(b).1
            } else {
                (a + b) > mask
            };
            (res, ovf)
        }
        Opcode::SubOverflow => {
            let res = a.wrapping_sub(b) & mask;
            let ovf = if signed {
                let (sa, sb, sr) = (sign_extend_u128(a, w), sign_extend_u128(b, w), sign_extend_u128(res, w));
                (sa >= 0 && sb < 0 && sr < 0) || (sa < 0 && sb >= 0 && sr >= 0)
            } else {
                a < b
            };
            (res, ovf)
        }
        Opcode::MulOverflow => {
            let res = a.wrapping_mul(b) & mask;
            let ovf = if signed {
                if w == 128 {
                    (a as i128).overflowing_mul(b as i128).1
                } else {
                    let (sa, sb) = (sign_extend_u128(a, w), sign_extend_u128(b, w));
                    let min_v = -(1i128 << (w - 1));
                    let max_v = (1i128 << (w - 1)) - 1;
                    sa.checked_mul(sb).is_none_or(|p| p < min_v || p > max_v)
                }
            } else if w == 128 {
                a.overflowing_mul(b).1
            } else {
                a.checked_mul(b).is_none_or(|p| p > mask)
            };
            (res, ovf)
        }
        _ => (0, false),
    }
}

/// Constant-folds `ExtractResult(AddOverflow | SubOverflow | MulOverflow (ConstA, ConstB), 0 | 1)`
/// across all scalar integer widths (e.g., `vec![v; CONST]` layout size checks).
fn fold_const_overflow_extract(func: &mut Function) -> bool {
    let mut repls: Vec<(InstId, ValueId, TypeId, u128)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ExtractResult || !matches!(inst.aux, 0 | 1) || !inst.result.is_valid() {
                continue;
            }
            let Some(res_ty) = func.value_type(inst.result) else { continue };
            if !res_ty.is_int() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.is_empty() {
                continue;
            }
            let Some((_, pinst)) = def_inst_id(func, ValueId::new(ops[0])) else { continue };
            if !matches!(pinst.op, Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow) {
                continue;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() < 2 {
                continue;
            }
            let Some((la, lw)) = const_int_of(func, ValueId::new(pops[0])) else { continue };
            let Some((rb, rw)) = const_int_of(func, ValueId::new(pops[1])) else { continue };
            if lw != rw || lw == 0 {
                continue;
            }
            let (res, ovf) = eval_const_overflow(
                pinst.op,
                pinst.flags.contains(InstFlags::SIGNED),
                la,
                rb,
                lw,
            );
            let bits = if inst.aux == 0 { res } else { u128::from(ovf) };
            repls.push((iid, inst.result, res_ty, bits));
        }
    }
    if repls.is_empty() {
        return false;
    }
    let mut map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead: Vec<InstId> = Vec::with_capacity(repls.len());
    for (iid, old_v, ty, bits) in repls {
        let c = insert_const_int_before(func, iid, ty, bits);
        map.insert(old_v, c);
        dead.push(iid);
    }
    batch_replace_uses(func, &map);
    batch_unlink_insts_clean(func, &dead);
    true
}

/// Narrows single-use `Trunc(Phi(I8..I64), I1)` whose incoming values are all `ZExt(i1)`,
/// integer constants, or self-references (with at least one `ZExt(i1)`) into a `Phi(I1)`.
/// Eliminating the `zext -> phi -> trunc` roundtrip exposes direct bool tail calls to `TailRecPass`.
fn narrow_zext_bool_phi_trunc(func: &mut Function) -> bool {
    let has_cand = func.insts.iter().any(|i| {
        i.op == Opcode::Trunc
            && i.result.is_valid()
            && func.value_type(i.result) == Some(TypeId::I1)
    });
    if !has_cand {
        return false;
    }

    let uses = value_use_counts(func);
    struct Cand {
        trunc_iid: InstId,
        trunc_res: ValueId,
        phi_iid: InstId,
        phi_res: ValueId,
        incomings: Vec<(BlockId, IncomingSrc)>,
    }
    enum IncomingSrc {
        ZExt { inner: ValueId, zext_iid: InstId, zext_val: ValueId },
        Const(u128),
        SelfRef,
    }

    let mut cands: Vec<Cand> = Vec::new();
    let mut claimed_phis: FxHashSet<InstId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Trunc
                || !inst.result.is_valid()
                || func.value_type(inst.result) != Some(TypeId::I1)
            {
                continue;
            }
            let Some(&src_raw) = func.inst_raw_operands(&inst).first() else { continue };
            let src = ValueId::new(src_raw);
            if uses.get(src.index()).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some((phi_iid, phi_inst)) = def_inst_id(func, src) else { continue };
            if phi_inst.op != Opcode::Phi
                || claimed_phis.contains(&phi_iid)
                || func.value_type(src).and_then(|t| t.int_bits()).is_none_or(|w| w < 8)
            {
                continue;
            }
            let mut incomings = Vec::new();
            let mut has_zext = false;
            let mut ok = true;
            func.for_each_phi_incoming(&phi_inst, |pred, inc| {
                if !ok {
                    return;
                }
                if inc == src {
                    incomings.push((pred, IncomingSrc::SelfRef));
                } else if let Some((c, _)) = const_int_of(func, inc) {
                    incomings.push((pred, IncomingSrc::Const(c & 1)));
                } else if let Some((z_iid, z_inst)) = def_inst_id(func, inc)
                    && z_inst.op == Opcode::ZExt
                    && let Some(&inner_raw) = func.inst_raw_operands(&z_inst).first()
                    && func.value_type(ValueId::new(inner_raw)) == Some(TypeId::I1)
                {
                    has_zext = true;
                    incomings.push((
                        pred,
                        IncomingSrc::ZExt {
                            inner: ValueId::new(inner_raw),
                            zext_iid: z_iid,
                            zext_val: inc,
                        },
                    ));
                } else {
                    ok = false;
                }
            });
            if !ok || !has_zext || incomings.is_empty() {
                continue;
            }
            // Ensure every predecessor block has a valid terminator where `const.i1` can be placed.
            if incomings.iter().any(|(p, src)| {
                matches!(src, IncomingSrc::Const(_))
                    && (p.index() >= func.blocks.len() || func.blocks[p.index()].last_inst.is_invalid())
            }) {
                continue;
            }
            claimed_phis.insert(phi_iid);
            cands.push(Cand {
                trunc_iid: iid,
                trunc_res: inst.result,
                phi_iid,
                phi_res: src,
                incomings,
            });
        }
    }
    if cands.is_empty() {
        return false;
    }

    let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut zext_removed_uses: FxHashMap<ValueId, (InstId, u32)> = FxHashMap::default();

    for cand in cands {
        let next_iid = func.insts.len() as u32;
        let new_phi_vid = func.alloc_value(next_iid, TypeId::I1, ValueFlags::NONE);
        let mut words = Vec::with_capacity(cand.incomings.len() * 2);
        for (pred, inc_src) in cand.incomings {
            let v = match inc_src {
                IncomingSrc::SelfRef => new_phi_vid,
                IncomingSrc::Const(bit) => {
                    let pred_term = func.blocks[pred.index()].last_inst;
                    insert_const_int_before(func, pred_term, TypeId::I1, bit)
                }
                IncomingSrc::ZExt { inner, zext_iid, zext_val } => {
                    zext_removed_uses
                        .entry(zext_val)
                        .and_modify(|e| e.1 += 1)
                        .or_insert((zext_iid, 1));
                    inner
                }
            };
            words.push(pred.raw());
            words.push(v.raw());
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        let actual = func.insert_inst_before(
            cand.phi_iid,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: new_phi_vid,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        func.values[new_phi_vid.index()].def = actual.raw();
        repl_map.insert(cand.trunc_res, new_phi_vid);
        dead_insts.push(cand.trunc_iid);
        dead_insts.push(cand.phi_iid);
        let _ = cand.phi_res;
    }

    // Immediately unlink `ZExt(i1)` instructions whose only uses were the narrowed `Phi` edges,
    // so downstream `TailRecPass` sees `Call; Jump(merge)` cleanly without waiting for `DseAdce`.
    for (z_val, (z_iid, removed)) in zext_removed_uses {
        if uses.get(z_val.index()).copied().unwrap_or(0) == removed {
            dead_insts.push(z_iid);
        }
    }
    batch_replace_uses(func, &repl_map);
    dead_insts.sort_unstable();
    dead_insts.dedup();
    batch_unlink_insts_clean(func, &dead_insts);
    true
}

/// Canonical `(base, add_const_masked)` key for 1-level `Add(base, c)` / `Sub(base, c)` matching.
fn canonical_add_const(func: &Function, v: ValueId, w: u8) -> Option<(ValueId, u128)> {
    let (_, inst) = def_inst_id(func, v)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let mask = mask_bits(u128::MAX, w);
    match inst.op {
        Opcode::Add => {
            if let Some((c, cw)) = const_int_of(func, ValueId::new(ops[1]))
                && cw == w
            {
                Some((ValueId::new(ops[0]), c & mask))
            } else if let Some((c, cw)) = const_int_of(func, ValueId::new(ops[0]))
                && cw == w
            {
                Some((ValueId::new(ops[1]), c & mask))
            } else {
                None
            }
        }
        Opcode::Sub => {
            let (c, cw) = const_int_of(func, ValueId::new(ops[1]))?;
            (cw == w).then(|| (ValueId::new(ops[0]), 0u128.wrapping_sub(c) & mask))
        }
        _ => None,
    }
}

fn record_upper_bound(
    func: &Function,
    x: ValueId,
    hi: u128,
    w: u8,
    by_val: &mut FxHashMap<ValueId, u128>,
    by_expr: &mut FxHashMap<(ValueId, u128), u128>,
) {
    by_val
        .entry(x)
        .and_modify(|e| *e = (*e).min(hi))
        .or_insert(hi);
    if let Some(key) = canonical_add_const(func, x, w) {
        by_expr
            .entry(key)
            .and_modify(|e| *e = (*e).min(hi))
            .or_insert(hi);
    }
}

/// Collects provable unsigned upper bounds `x <=u hi` implied by `cond == assumed_true`.
fn collect_cond_upper_bounds(
    func: &Function,
    cond: ValueId,
    assumed_true: bool,
    w: u8,
    depth: u8,
    by_val: &mut FxHashMap<ValueId, u128>,
    by_expr: &mut FxHashMap<(ValueId, u128), u128>,
) {
    if depth == 0 {
        return;
    }
    let Some((_, inst)) = def_inst_id(func, cond) else { return };
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Or if !assumed_true && ops.len() >= 2 => {
            collect_cond_upper_bounds(func, ValueId::new(ops[0]), false, w, depth - 1, by_val, by_expr);
            collect_cond_upper_bounds(func, ValueId::new(ops[1]), false, w, depth - 1, by_val, by_expr);
        }
        Opcode::And if assumed_true && ops.len() >= 2 => {
            collect_cond_upper_bounds(func, ValueId::new(ops[0]), true, w, depth - 1, by_val, by_expr);
            collect_cond_upper_bounds(func, ValueId::new(ops[1]), true, w, depth - 1, by_val, by_expr);
        }
        Opcode::Not if !ops.is_empty() => {
            collect_cond_upper_bounds(func, ValueId::new(ops[0]), !assumed_true, w, depth - 1, by_val, by_expr);
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let Some(mut pred) = ICmpPred::from_u16(inst.aux) else { return };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some(aty) = func.value_type(a) else { return };
            if aty.int_bits() != Some(w) {
                return;
            }
            if !assumed_true {
                pred = match pred {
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
                };
            }
            let (x, c, p) = if let Some((cv, cw)) = const_int_of(func, b)
                && cw == w
            {
                (a, cv & mask_bits(u128::MAX, w), pred)
            } else if let Some((cv, cw)) = const_int_of(func, a)
                && cw == w
            {
                let sp = match pred {
                    ICmpPred::Slt => ICmpPred::Sgt,
                    ICmpPred::Sle => ICmpPred::Sge,
                    ICmpPred::Sgt => ICmpPred::Slt,
                    ICmpPred::Sge => ICmpPred::Sle,
                    ICmpPred::Ult => ICmpPred::Ugt,
                    ICmpPred::Ule => ICmpPred::Uge,
                    ICmpPred::Ugt => ICmpPred::Ult,
                    ICmpPred::Uge => ICmpPred::Ule,
                    other => other,
                };
                (b, cv & mask_bits(u128::MAX, w), sp)
            } else {
                return;
            };
            let s_max = (1u128 << (w - 1)) - 1;
            let hi = match p {
                ICmpPred::Ule => Some(c),
                ICmpPred::Ult if c > 0 => Some(c - 1),
                ICmpPred::Sge if c == 0 => Some(s_max),
                ICmpPred::Sgt if c == mask_bits(u128::MAX, w) => Some(s_max),
                _ => None,
            };
            if let Some(hi) = hi {
                record_upper_bound(func, x, hi, w, by_val, by_expr);
            }
        }
        _ => {}
    }
}

/// Evaluates a sound unsigned upper bound `v <=u max` (wrap-free) given condition-implied bounds.
fn proven_u_max(
    func: &Function,
    v: ValueId,
    w: u8,
    by_val: &FxHashMap<ValueId, u128>,
    by_expr: &FxHashMap<(ValueId, u128), u128>,
    depth: u8,
) -> Option<u128> {
    let mask = mask_bits(u128::MAX, w);
    let mut best: Option<u128> = by_val.get(&v).copied();
    if let Some((c, cw)) = const_int_of(func, v)
        && cw == w
    {
        let m = c & mask;
        best = Some(best.map_or(m, |b| b.min(m)));
    }
    if let Some(key) = canonical_add_const(func, v, w)
        && let Some(&hi) = by_expr.get(&key)
    {
        best = Some(best.map_or(hi, |b| b.min(hi)));
    }
    if depth == 0 {
        return best;
    }
    let Some((_, inst)) = def_inst_id(func, v) else {
        return best;
    };
    let ops = func.inst_raw_operands(&inst);
    let computed = match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let l = proven_u_max(func, ValueId::new(ops[0]), w, by_val, by_expr, depth - 1);
            let r = proven_u_max(func, ValueId::new(ops[1]), w, by_val, by_expr, depth - 1);
            l.zip(r)
                .and_then(|(a, b)| a.checked_add(b))
                .filter(|&s| s <= mask)
        }
        Opcode::Mul if ops.len() >= 2 => {
            let l = proven_u_max(func, ValueId::new(ops[0]), w, by_val, by_expr, depth - 1);
            let r = proven_u_max(func, ValueId::new(ops[1]), w, by_val, by_expr, depth - 1);
            l.zip(r)
                .and_then(|(a, b)| a.checked_mul(b))
                .filter(|&p| p <= mask)
        }
        Opcode::Shl if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(w)
            {
                proven_u_max(func, ValueId::new(ops[0]), w, by_val, by_expr, depth - 1)
                    .and_then(|a| a.checked_shl(sh as u32))
                    .filter(|&s| s <= mask)
            } else {
                None
            }
        }
        Opcode::And if ops.len() >= 2 => {
            let l = proven_u_max(func, ValueId::new(ops[0]), w, by_val, by_expr, depth - 1);
            let r = proven_u_max(func, ValueId::new(ops[1]), w, by_val, by_expr, depth - 1);
            match (l, r) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        }
        Opcode::LShr if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(w)
            {
                let a = proven_u_max(func, ValueId::new(ops[0]), w, by_val, by_expr, depth - 1)
                    .unwrap_or(mask);
                Some(a >> (sh as u32))
            } else {
                None
            }
        }
        Opcode::ZExt if !ops.is_empty() => func
            .value_type(ValueId::new(ops[0]))
            .and_then(|t| t.int_bits())
            .filter(|&sw| sw < w)
            .map(|sw| mask_bits(u128::MAX, sw)),
        _ => None,
    };
    match (best, computed) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Replaces value uses of `old_v` with `new_v` across instructions strictly dominated by `dom_root`
/// (and `Phi` incoming edges whose predecessor is dominated by `dom_root`).
fn replace_uses_dominated_by(
    func: &mut Function,
    dom: &DomTree,
    dom_root: BlockId,
    old_v: ValueId,
    new_v: ValueId,
) {
    let old_raw = old_v.raw();
    let new_raw = new_v.raw();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let bb_dom = dom.dominates(dom_root, bb);
        let iids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in iids {
            let inst = func.insts[iid.index()];
            let (start, len) = operand_pool_span(func, &inst);
            if inst.op == Opcode::Phi {
                let mut i = 0;
                while i + 1 < len {
                    let pred = BlockId::new(func.operand_pool[start + i]);
                    if func.operand_pool[start + i + 1] == old_raw && dom.dominates(dom_root, pred) {
                        func.operand_pool[start + i + 1] = new_raw;
                    }
                    i += 2;
                }
                continue;
            }
            if !bb_dom {
                continue;
            }
            let rewrite_range = |pool: &mut [u32], lo: usize, hi: usize| {
                for slot in &mut pool[lo..hi] {
                    if *slot == old_raw {
                        *slot = new_raw;
                    }
                }
            };
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Fence
                | Opcode::Jump
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::LandingPad
                | Opcode::CatchSwitch
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => {}
                Opcode::Branch
                | Opcode::Switch
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::Load
                | Opcode::AtomicLoad => {
                    if len >= 1 {
                        rewrite_range(&mut func.operand_pool, start, start + 1);
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    rewrite_range(&mut func.operand_pool, start, start + len.min(2));
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    rewrite_range(&mut func.operand_pool, start, start + len.min(3));
                }
                Opcode::Invoke => {
                    if len > 2 {
                        rewrite_range(&mut func.operand_pool, start + 2, start + len);
                    }
                }
                _ => {
                    rewrite_range(&mut func.operand_pool, start, start + len);
                }
            }
        }
    }
}

/// Folds `ICmp(Sge | Slt, Select(cond, neg_const, non_neg_expr), 0)` (and `Sgt`/`Sle` vs `-1`,
/// plus swapped `Select` arms) to `cond` or `!cond` when `non_neg_expr` is provably in
/// `[0, 2^(w-1) - 1]` under the non-negative arm's condition. When feeding a `Branch` directly,
/// rewrites the branch to `cond` and replaces uses of the `Select` dominated by the non-negative
/// single-predecessor arm so the sentinel `Select` becomes dead.
fn fold_select_neg_sge_zero(func: &mut Function) -> bool {
    let has_cand = func.insts.iter().any(|i| {
        i.op == Opcode::ICmp
            && i.result.is_valid()
            && matches!(
                ICmpPred::from_u16(i.aux),
                Some(ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sgt | ICmpPred::Sle)
            )
    });
    if !has_cand {
        return false;
    }

    struct Match {
        bb: BlockId,
        cmp_iid: InstId,
        cmp_res: ValueId,
        sel_res: ValueId,
        cond: ValueId,
        non_neg_val: ValueId,
        /// `true` iff `cmp_res == cond`; `false` iff `cmp_res == !cond`.
        equals_cond: bool,
        /// `true` iff `cmp_res == true` implies `sel_res == non_neg_val`.
        non_neg_when_cmp_true: bool,
    }

    let mut matches: Vec<Match> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else { continue };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some(ty) = func.value_type(a) else { continue };
            let Some(w) = ty.int_bits() else { continue };
            if !(8..=64).contains(&w) {
                continue;
            }
            let mask = mask_bits(u128::MAX, w);
            // Normalize to `(val, is_ge_zero)`: `true` for `val >=s 0`, `false` for `val <s 0`.
            let norm = if let Some((c, cw)) = const_int_of(func, b)
                && cw == w
            {
                let cm = c & mask;
                match (pred, cm) {
                    (ICmpPred::Sge, 0) => Some((a, true)),
                    (ICmpPred::Slt, 0) => Some((a, false)),
                    (ICmpPred::Sgt, m) if m == mask => Some((a, true)),
                    (ICmpPred::Sle, m) if m == mask => Some((a, false)),
                    _ => None,
                }
            } else if let Some((c, cw)) = const_int_of(func, a)
                && cw == w
            {
                let cm = c & mask;
                match (pred, cm) {
                    (ICmpPred::Sle, 0) => Some((b, true)),
                    (ICmpPred::Sgt, 0) => Some((b, false)),
                    (ICmpPred::Slt, m) if m == mask => Some((b, true)),
                    (ICmpPred::Sge, m) if m == mask => Some((b, false)),
                    _ => None,
                }
            } else {
                None
            };
            let Some((sel_val, is_ge_zero)) = norm else { continue };
            let Some((_, sel_inst)) = def_inst_id(func, sel_val) else { continue };
            if sel_inst.op != Opcode::Select {
                continue;
            }
            let sops = func.inst_raw_operands(&sel_inst);
            if sops.len() < 3 {
                continue;
            }
            let cond = ValueId::new(sops[0]);
            let t_val = ValueId::new(sops[1]);
            let f_val = ValueId::new(sops[2]);
            let (neg_on_true, non_neg_val) = if let Some((tc, tw)) = const_int_of(func, t_val)
                && tw == w
                && sign_extend_u128(tc, w) < 0
            {
                (true, f_val)
            } else if let Some((fc, fw)) = const_int_of(func, f_val)
                && fw == w
                && sign_extend_u128(fc, w) < 0
            {
                (false, t_val)
            } else {
                continue;
            };

            let mut by_val = FxHashMap::default();
            let mut by_expr = FxHashMap::default();
            collect_cond_upper_bounds(func, cond, !neg_on_true, w, 4, &mut by_val, &mut by_expr);
            let s_max = (1u128 << (w - 1)) - 1;
            let Some(u_max) = proven_u_max(func, non_neg_val, w, &by_val, &by_expr, 4) else {
                continue;
            };
            if u_max > s_max {
                continue;
            }
            // If `neg_on_true`: `sel >=s 0` iff `!cond`, `sel <s 0` iff `cond`.
            // If `!neg_on_true`: `sel >=s 0` iff `cond`, `sel <s 0` iff `!cond`.
            let equals_cond = neg_on_true ^ is_ge_zero;
            matches.push(Match {
                bb,
                cmp_iid: iid,
                cmp_res: inst.result,
                sel_res: sel_val,
                cond,
                non_neg_val,
                equals_cond,
                non_neg_when_cmp_true: is_ge_zero,
            });
        }
    }
    if matches.is_empty() {
        return false;
    }

    let uses = value_use_counts(func);
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_insts: Vec<InstId> = Vec::new();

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
            let (new_then, new_else) = if m.equals_cond {
                (orig_then, orig_else)
            } else {
                (orig_else, orig_then)
            };
            let (os, ol) = func.push_operands(&[m.cond.raw(), new_then.raw(), new_else.raw()]);
            func.insts[last_iid.index()].ops_start = os;
            func.insts[last_iid.index()].ops_len = ol;
            if !m.equals_cond {
                for bw in &mut func.branch_weights {
                    if bw.0 == m.bb {
                        std::mem::swap(&mut bw.1, &mut bw.2);
                    }
                }
            }
            dead_insts.push(m.cmp_iid);

            if orig_then != orig_else {
                let non_neg_bb = if m.non_neg_when_cmp_true { orig_then } else { orig_else };
                if cfg.preds(non_neg_bb) == [m.bb] {
                    replace_uses_dominated_by(func, &dom, non_neg_bb, m.sel_res, m.non_neg_val);
                }
            }
        } else if m.equals_cond {
            repl_map.insert(m.cmp_res, m.cond);
            dead_insts.push(m.cmp_iid);
        } else {
            let (os, ol) = func.push_operands(&[m.cond.raw()]);
            let slot = &mut func.insts[m.cmp_iid.index()];
            slot.op = Opcode::Not;
            slot.flags = InstFlags::NONE;
            slot.ops_start = os;
            slot.ops_len = ol;
            slot.aux = 0;
        }
    }

    if !repl_map.is_empty() {
        batch_replace_uses(func, &repl_map);
    }
    if !dead_insts.is_empty() {
        batch_unlink_insts_clean(func, &dead_insts);
    }
    true
}

/// Folds `ICmp(Eq | Ne, Select(_, Neg(x), x), 0)` (and `Select(_, x, Neg(x))` / `Sub(0, x)`)
/// to `ICmp(Eq | Ne, x, 0)`, which holds bit-exact for every integer width including `MIN`.
fn fold_abs_zero_icmp(func: &mut Function) -> bool {
    let is_neg_of = |f: &Function, neg_v: ValueId, x: ValueId| -> bool {
        let Some((_, ni)) = def_inst_id(f, neg_v) else { return false };
        let nops = f.inst_raw_operands(&ni);
        match ni.op {
            Opcode::Neg => nops.first().copied() == Some(x.raw()),
            Opcode::Sub => {
                nops.len() >= 2
                    && nops[1] == x.raw()
                    && const_int_of(f, ValueId::new(nops[0])).is_some_and(|(c, _)| c == 0)
            }
            _ => false,
        }
    };
    let mut rewrites: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp {
                continue;
            }
            if !matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne)) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (val, zero_v, val_on_lhs) = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
                (a, b, true)
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
                (b, a, false)
            } else {
                continue;
            };
            let Some((_, si)) = def_inst_id(func, val) else { continue };
            if si.op != Opcode::Select {
                continue;
            }
            let sops = func.inst_raw_operands(&si);
            if sops.len() < 3 {
                continue;
            }
            let (t_v, f_v) = (ValueId::new(sops[1]), ValueId::new(sops[2]));
            let x = if is_neg_of(func, t_v, f_v) {
                f_v
            } else if is_neg_of(func, f_v, t_v) {
                t_v
            } else {
                continue;
            };
            let (nl, nr) = if val_on_lhs { (x, zero_v) } else { (zero_v, x) };
            rewrites.push((iid, nl, nr));
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (iid, nl, nr) in rewrites {
        let (os, ol) = func.push_operands(&[nl.raw(), nr.raw()]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }
    true
}

#[inline]
fn def_inst_id(func: &Function, v: ValueId) -> Option<(InstId, Inst)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let inst = *func.insts.get(iid.index())?;
    Some((iid, inst))
}

#[inline]
fn insert_unary_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    src: ValueId,
) -> ValueId {
    let start = func.operand_pool.len() as u32;
    func.operand_pool.push(src.raw());
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: start,
            ops_len: 1,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

#[inline]
fn insert_binop_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let start = func.operand_pool.len() as u32;
    func.operand_pool.push(a.raw());
    func.operand_pool.push(b.raw());
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: start,
            ops_len: 2,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

#[inline]
fn rewrite_inst_binop_in_place(
    func: &mut Function,
    iid: InstId,
    op: Opcode,
    aux: u16,
    a: ValueId,
    b: ValueId,
) {
    let start = func.operand_pool.len() as u32;
    func.operand_pool.push(a.raw());
    func.operand_pool.push(b.raw());
    let inst = &mut func.insts[iid.index()];
    inst.op = op;
    inst.flags = InstFlags::NONE;
    inst.ops_start = start;
    inst.ops_len = 2;
    inst.aux = aux;
}

/// Checks whether all bits strictly above bit `k` in `v` (of integer width `width`) are proven 0.
fn bits_above_known_zero(func: &Function, v: ValueId, k: u8, width: u8) -> bool {
    let Some((_, def)) = def_inst_id(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::LShr if ops.len() >= 2 => {
            const_int_of(func, ValueId::new(ops[1]))
                .is_some_and(|(s, _)| s < u128::from(width) && s + u128::from(k) + 1 >= u128::from(width))
        }
        Opcode::And if ops.len() >= 2 => {
            let check = |c: u128| -> bool {
                let m = mask_bits(c, width);
                u32::from(k) + 1 < 128 && (m >> (u32::from(k) + 1)) == 0
            };
            const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| check(c))
                || const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| check(c))
        }
        Opcode::ZExt if !ops.is_empty() => func
            .value_type(ValueId::new(ops[0]))
            .and_then(|t| t.int_bits())
            .is_some_and(|nw| nw <= k + 1),
        _ => false,
    }
}

/// Rewrites `ICmp(Eq|Ne, LShr(x, width - 1), 0|1)` and `ICmp(Eq|Ne, LShr(ZExt(narrow), narrow_w - 1), 0|1)`
/// into `ICmp(Sge|Slt, x/narrow, 0)`, and single-surviving-bit `ICmp(Eq|Ne, LShr(src, k), 0|1)`
/// into `ICmp(Eq|Ne, And(src, 1 << k), 0)` so AArch64 lowers them directly to `tbz`/`tbnz`.
fn fold_sign_bit_lshr_icmp(func: &mut Function) -> bool {
    let has_cand = func.insts.iter().any(|i| {
        i.op == Opcode::ICmp
            && i.result.is_valid()
            && matches!(ICmpPred::from_u16(i.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
    });
    if !has_cand {
        return false;
    }

    let mut uses: Option<Vec<u32>> = None;
    let mut changed = false;
    let mut dead_iids: Vec<InstId> = Vec::new();
    let nblocks = func.blocks.len();

    for bi in 0..nblocks {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            let Some(pred @ (ICmpPred::Eq | ICmpPred::Ne)) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some(ty) = func.value_type(lhs) else {
                continue;
            };
            let Some(width) = ty.int_bits().filter(|&w| (2..=64).contains(&w)) else {
                continue;
            };

            let (val, c) = match (const_int_of(func, lhs), const_int_of(func, rhs)) {
                (None, Some((c, _))) => (lhs, mask_bits(c, width)),
                (Some((c, _)), None) => (rhs, mask_bits(c, width)),
                _ => continue,
            };
            if c > 1 {
                continue;
            }
            let Some((lshr_iid, lshr_inst)) = def_inst_id(func, val) else {
                continue;
            };
            if lshr_inst.op != Opcode::LShr {
                continue;
            }
            let lops = func.inst_raw_operands(&lshr_inst);
            if lops.len() < 2 {
                continue;
            }
            let src = ValueId::new(lops[0]);
            let Some((raw_k, _)) = const_int_of(func, ValueId::new(lops[1])) else {
                continue;
            };
            if raw_k >= u128::from(width) {
                continue;
            }
            let k = raw_k as u8;
            let is_nonzero = (pred == ICmpPred::Ne && c == 0) || (pred == ICmpPred::Eq && c == 1);
            let sign_pred = if is_nonzero { ICmpPred::Slt } else { ICmpPred::Sge };

            if k == width - 1 {
                let zero = insert_const_int_before(func, iid, ty, 0);
                rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, sign_pred as u16, src, zero);
                changed = true;
                continue;
            }

            if let Some((_, zinst)) = def_inst_id(func, src)
                && zinst.op == Opcode::ZExt
                && let Some(&narrow_raw) = func.inst_raw_operands(&zinst).first()
            {
                let narrow = ValueId::new(narrow_raw);
                if let Some(nty) = func.value_type(narrow)
                    && let Some(nw) = nty.int_bits()
                    && nw >= 2
                    && nw < width
                    && k == nw - 1
                {
                    let zero = insert_const_int_before(func, iid, nty, 0);
                    rewrite_inst_binop_in_place(
                        func,
                        iid,
                        Opcode::ICmp,
                        sign_pred as u16,
                        narrow,
                        zero,
                    );
                    changed = true;
                    continue;
                }
            }

            if k > 0 && bits_above_known_zero(func, src, k, width) {
                let uc = uses.get_or_insert_with(|| value_use_counts(func));
                if uc.get(val.index()).copied().unwrap_or(0) == 1 {
                    let mask_val = insert_const_int_before(func, iid, ty, 1u128 << k);
                    let masked = insert_binop_before(func, iid, Opcode::And, ty, src, mask_val);
                    let zero = insert_const_int_before(func, iid, ty, 0);
                    let bit_pred = if is_nonzero { ICmpPred::Ne } else { ICmpPred::Eq };
                    rewrite_inst_binop_in_place(
                        func,
                        iid,
                        Opcode::ICmp,
                        bit_pred as u16,
                        masked,
                        zero,
                    );
                    dead_iids.push(lshr_iid);
                    changed = true;
                }
            }
        }
    }

    if !dead_iids.is_empty() {
        batch_unlink_insts_clean(func, &dead_iids);
    }
    changed
}

/// Matches `ICmp` testing `(b.wrapping_sub(base) <=u 25)` when `want_in_range == true`,
/// or `(b.wrapping_sub(base) >u 25)` when `want_in_range == false`, for `base in {0x41, 0x61}`.
/// Returns `(b, b_ty, base)`.
fn match_ascii_alpha_half(func: &Function, v: ValueId, want_in_range: bool) -> Option<(ValueId, TypeId, u8)> {
    let (_, inst) = def_inst_id(func, v)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let ty = func.value_type(lhs)?;
    let width = ty.int_bits().filter(|&w| (8..=64).contains(&w))?;

    let (diff_v, norm_pred, raw_c) = match (const_int_of(func, lhs), const_int_of(func, rhs)) {
        (None, Some((c, _))) => (lhs, pred, mask_bits(c, width)),
        (Some((c, _)), None) => {
            let swapped = match pred {
                ICmpPred::Ult => ICmpPred::Ugt,
                ICmpPred::Ule => ICmpPred::Uge,
                ICmpPred::Ugt => ICmpPred::Ult,
                ICmpPred::Uge => ICmpPred::Ule,
                _ => return None,
            };
            (rhs, swapped, mask_bits(c, width))
        }
        _ => return None,
    };

    let ok_bound = if want_in_range {
        (norm_pred == ICmpPred::Ule && raw_c == 25) || (norm_pred == ICmpPred::Ult && raw_c == 26)
    } else {
        (norm_pred == ICmpPred::Ugt && raw_c == 25) || (norm_pred == ICmpPred::Uge && raw_c == 26)
    };
    if !ok_bound {
        return None;
    }

    let (_, dinst) = def_inst_id(func, diff_v)?;
    let dops = func.inst_raw_operands(&dinst);
    if dops.len() < 2 {
        return None;
    }
    let (da, db) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
    let wmask = mask_bits(u128::MAX, width);
    let base_from_sub = |c: u128| -> Option<u8> {
        match c & wmask {
            0x41 => Some(0x41),
            0x61 => Some(0x61),
            _ => None,
        }
    };
    let base_from_add = |c: u128| -> Option<u8> {
        let neg = (0u128.wrapping_sub(c)) & wmask;
        base_from_sub(neg)
    };
    match dinst.op {
        Opcode::Sub => {
            let (c, _) = const_int_of(func, db)?;
            Some((da, ty, base_from_sub(c)?))
        }
        Opcode::Add => {
            if let Some((c, _)) = const_int_of(func, db) {
                Some((da, ty, base_from_add(c)?))
            } else if let Some((c, _)) = const_int_of(func, da) {
                Some((db, ty, base_from_add(c)?))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Folds paired equality comparisons differing in one bit and ASCII ranges.
/// Folds `Or((b - 0x41) <=u 25, (b - 0x61) <=u 25)` -> `((b | 0x20) - 0x61) <=u 25`
/// and its De Morgan dual `And((b - 0x41) >u 25, (b - 0x61) >u 25)` -> `((b | 0x20) - 0x61) >u 25`.
fn fold_cmp_pairs(func: &mut Function) -> bool {
    let mut changed = false;
    let mut uses = None;
    let nblocks = func.blocks.len();
    for bi in 0..nblocks {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Or | Opcode::And)
                || !inst.result.is_valid()
                || func.value_type(inst.result) != Some(TypeId::I1)
            {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let want_in = inst.op == Opcode::Or;
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some((b1, ty1, base1)) = match_ascii_alpha_half(func, lhs, want_in) else {
                changed |= eq_pair::fold(func, iid, lhs, rhs, &mut uses);
                continue;
            };
            let Some((b2, ty2, base2)) = match_ascii_alpha_half(func, rhs, want_in) else {
                continue;
            };
            if b1 != b2 || ty1 != ty2 || base1 == base2 {
                continue;
            }
            let c20 = insert_const_int_before(func, iid, ty1, 0x20);
            let lowered = insert_binop_before(func, iid, Opcode::Or, ty1, b1, c20);
            let c61 = insert_const_int_before(func, iid, ty1, 0x61);
            let diff = insert_binop_before(func, iid, Opcode::Sub, ty1, lowered, c61);
            let c25 = insert_const_int_before(func, iid, ty1, 25);
            let pred = if want_in { ICmpPred::Ule } else { ICmpPred::Ugt };
            rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, pred as u16, diff, c25);
            changed = true;
        }
    }
    changed
}

#[inline]
fn vec_invert_pred(pred: ICmpPred) -> Option<ICmpPred> {
    match pred {
        ICmpPred::Ne => Some(ICmpPred::Eq),
        ICmpPred::Ult => Some(ICmpPred::Uge),
        ICmpPred::Ule => Some(ICmpPred::Ugt),
        ICmpPred::Ugt => Some(ICmpPred::Ule),
        ICmpPred::Uge => Some(ICmpPred::Ult),
        ICmpPred::Slt => Some(ICmpPred::Sge),
        ICmpPred::Sle => Some(ICmpPred::Sgt),
        ICmpPred::Sgt => Some(ICmpPred::Sle),
        ICmpPred::Sge => Some(ICmpPred::Slt),
        // Keep `Not(Eq)` so ARM64 NEON can fuse `And(x, Not(Eq))` into `cmeq + bic`.
        ICmpPred::Eq => None,
    }
}

fn can_absorb_vec_not(func: &Function, uses: &[u32], v: ValueId, depth: u8) -> bool {
    let Some((_, def)) = def_inst_id(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::Not => true,
        Opcode::ICmp => {
            uses.get(v.index()).copied().unwrap_or(0) == 1
                && ICmpPred::from_u16(def.aux).and_then(vec_invert_pred).is_some()
        }
        Opcode::Or if depth > 0 && ops.len() >= 2 && uses.get(v.index()).copied().unwrap_or(0) == 1 => {
            can_absorb_vec_not(func, uses, ValueId::new(ops[0]), depth - 1)
                || can_absorb_vec_not(func, uses, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::And if depth > 0 && ops.len() >= 2 && uses.get(v.index()).copied().unwrap_or(0) == 1 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let a_not = def_inst_id(func, a).is_some_and(|(_, i)| i.op == Opcode::Not);
            let b_not = def_inst_id(func, b).is_some_and(|(_, i)| i.op == Opcode::Not);
            (a_not && can_absorb_vec_not(func, uses, b, depth - 1))
                || (b_not && can_absorb_vec_not(func, uses, a, depth - 1))
        }
        _ => false,
    }
}

/// Simplifies inverted vector predicates (`Not(And(Not(c), y)) -> Or(c, Not(y))`,
/// `Not(Or(a, b)) -> And(Not(a), Not(b))`, `Not(ICmp(pred)) -> ICmp(inv)` for `pred != Eq`,
/// and `Not(Not(x)) -> x`).
fn fold_vec_demorgan(func: &mut Function) -> bool {
    let has_vec_not = func.insts.iter().any(|i| {
        i.op == Opcode::Not
            && i.result.is_valid()
            && func.value_type(i.result).is_some_and(|t| t.is_vec())
    });
    if !has_vec_not {
        return false;
    }

    let mut any_changed = false;
    for _round in 0..4 {
        let uses = value_use_counts(func);
        let mut round_changed = false;
        let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead_iids: Vec<InstId> = Vec::new();
        let nblocks = func.blocks.len();

        for bi in 0..nblocks {
            let bb = BlockId::from_usize(bi);
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Not || !inst.result.is_valid() {
                    continue;
                }
                let res = inst.result;
                let Some(ty) = func.value_type(res).filter(|t| t.is_vec()) else {
                    continue;
                };
                let ops = func.inst_raw_operands(&inst);
                if ops.len() != 1 {
                    continue;
                }
                let src = ValueId::new(ops[0]);
                if replacements.contains_key(&src) {
                    continue;
                }
                let Some((src_iid, src_inst)) = def_inst_id(func, src) else {
                    continue;
                };
                let sops = func.inst_raw_operands(&src_inst);
                match src_inst.op {
                    Opcode::Not if sops.len() == 1 => {
                        let inner = ValueId::new(sops[0]);
                        replacements.insert(res, inner);
                        dead_iids.push(iid);
                        if uses.get(src.index()).copied().unwrap_or(0) == 1 {
                            dead_iids.push(src_iid);
                        }
                        round_changed = true;
                    }
                    Opcode::ICmp
                        if uses.get(src.index()).copied().unwrap_or(0) == 1
                            && let Some(inv) =
                                ICmpPred::from_u16(src_inst.aux).and_then(vec_invert_pred) =>
                    {
                        func.insts[src_iid.index()].aux = inv as u16;
                        replacements.insert(res, src);
                        dead_iids.push(iid);
                        round_changed = true;
                    }
                    Opcode::And
                        if sops.len() >= 2 && uses.get(src.index()).copied().unwrap_or(0) == 1 =>
                    {
                        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        let a_not = def_inst_id(func, a).filter(|(_, i)| i.op == Opcode::Not);
                        let b_not = def_inst_id(func, b).filter(|(_, i)| i.op == Opcode::Not);
                        if let Some((na_iid, na_inst)) = a_not
                            && let Some(&c_raw) = func.inst_raw_operands(&na_inst).first()
                            && can_absorb_vec_not(func, &uses, b, 2)
                        {
                            let c = ValueId::new(c_raw);
                            let nb = insert_unary_before(func, iid, Opcode::Not, ty, b);
                            rewrite_inst_binop_in_place(func, iid, Opcode::Or, 0, c, nb);
                            unlink_inst_clean(func, src_iid);
                            if uses.get(a.index()).copied().unwrap_or(0) == 1 {
                                unlink_inst_clean(func, na_iid);
                            }
                            round_changed = true;
                        } else if let Some((nb_iid, nb_inst)) = b_not
                            && let Some(&c_raw) = func.inst_raw_operands(&nb_inst).first()
                            && can_absorb_vec_not(func, &uses, a, 2)
                        {
                            let c = ValueId::new(c_raw);
                            let na = insert_unary_before(func, iid, Opcode::Not, ty, a);
                            rewrite_inst_binop_in_place(func, iid, Opcode::Or, 0, na, c);
                            unlink_inst_clean(func, src_iid);
                            if uses.get(b.index()).copied().unwrap_or(0) == 1 {
                                unlink_inst_clean(func, nb_iid);
                            }
                            round_changed = true;
                        }
                    }
                    Opcode::Or
                        if sops.len() >= 2
                            && uses.get(src.index()).copied().unwrap_or(0) == 1
                            && (can_absorb_vec_not(func, &uses, ValueId::new(sops[0]), 1)
                                || can_absorb_vec_not(func, &uses, ValueId::new(sops[1]), 1)) =>
                    {
                        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        let na = insert_unary_before(func, iid, Opcode::Not, ty, a);
                        let nb = insert_unary_before(func, iid, Opcode::Not, ty, b);
                        rewrite_inst_binop_in_place(func, iid, Opcode::And, 0, na, nb);
                        unlink_inst_clean(func, src_iid);
                        round_changed = true;
                    }
                    _ => {}
                }
            }
        }

        if !replacements.is_empty() {
            batch_replace_uses(func, &replacements);
        }
        if !dead_iids.is_empty() {
            dead_iids.sort_unstable();
            dead_iids.dedup();
            batch_unlink_insts_clean(func, &dead_iids);
        }
        if !round_changed {
            break;
        }
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, OptLevel, TypeId, verify_module};
    use wz_target::TargetSpec;

    use crate::passes::InstCombinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn sign_bit_lshr_zext_rewrites_to_signed_zero_compare() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "lshr_zext_sign",
            vec![TypeId::I32],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let w = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let wide = b.cast(Opcode::ZExt, w, TypeId::I64);
            let c31 = b.const_int(TypeId::I64, 31);
            let sh = b.binop(Opcode::LShr, InstFlags::NONE, wide, c31);
            let zero = b.const_int(TypeId::I64, 0);
            let cmp = b.icmp(ICmpPred::Ne, sh, zero);
            b.ret(&[cmp]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_slt_i32 = f.block_insts(wz_ir::BlockId::new(0)).any(|iid| {
            let inst = f.insts[iid.index()];
            inst.op == Opcode::ICmp
                && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Slt)
                && f.value_type(wz_ir::ValueId::new(f.inst_raw_operands(&inst)[0])) == Some(TypeId::I32)
        });
        assert!(has_slt_i32, "expected LShr(ZExt(i32), 31) != 0 to become ICmp(Slt, i32, 0)");
    }

    #[test]
    fn ascii_case_alpha_fold_exact_for_all_256_bytes() {
        for b in 0u8..=255 {
            let orig = b.wrapping_sub(0x41) <= 25 || b.wrapping_sub(0x61) <= 25;
            let folded = (b | 0x20).wrapping_sub(0x61) <= 25;
            assert_eq!(orig, folded, "mismatch at byte {b:#x}");
        }

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "is_ascii_alpha",
            vec![TypeId::I8],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let ch = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c41 = b.const_int(TypeId::I8, 0x41);
            let c61 = b.const_int(TypeId::I8, 0x61);
            let c25 = b.const_int(TypeId::I8, 25);
            let d1 = b.binop(Opcode::Sub, InstFlags::NONE, ch, c41);
            let d2 = b.binop(Opcode::Sub, InstFlags::NONE, ch, c61);
            let upper = b.icmp(ICmpPred::Ule, d1, c25);
            let lower = b.icmp(ICmpPred::Ule, d2, c25);
            let res = b.binop(Opcode::Or, InstFlags::NONE, upper, lower);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let icmps = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
            .count();
        assert_eq!(icmps, 1, "two alpha range compares must fold into one (b | 0x20) - 0x61 <= 25");
    }

    #[test]
    fn vec_demorgan_folds_httparse_header_value_and_token_predicates() {
        // Mirrors `httparse::parse_headers_iter_uninit`:
        // bb192: Not(And(Not(Eq(x, 0x7f)), Or(Ule(0x20, x), Eq(x, 0x09))))
        //     -> Or(Eq(x, 0x7f), And(Ugt(0x20, x), Not(Eq(x, 0x09))))
        // bb90:  Not(And(Not(Eq(x, 0x7f)), Ule(0x20, x)))
        //     -> Or(Eq(x, 0x7f), Ugt(0x20, x))
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "httparse_bb192",
            vec![TypeId::V128_I8, TypeId::V128_I8, TypeId::V128_I8, TypeId::V128_I8],
            vec![TypeId::V128_I8],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (x, c7f, c20, c09) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let eq7f = b.icmp(ICmpPred::Eq, x, c7f);
            let ne7f = b.unop(Opcode::Not, InstFlags::NONE, eq7f);
            let ge20 = b.icmp(ICmpPred::Ule, c20, x);
            let eq09 = b.icmp(ICmpPred::Eq, x, c09);
            let ok_or = b.binop(Opcode::Or, InstFlags::NONE, ge20, eq09);
            let ok = b.binop(Opcode::And, InstFlags::NONE, ne7f, ok_or);
            let bad = b.unop(Opcode::Not, InstFlags::NONE, ok);
            b.ret(&[bad]);
            b.finish();
        }
        let g_id = mb.declare_function(
            "httparse_bb90",
            vec![TypeId::V128_I8, TypeId::V128_I8, TypeId::V128_I8],
            vec![TypeId::V128_I8],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(g_id);
            let (x, c7f, c20) = (b.param(0), b.param(1), b.param(2));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let eq7f = b.icmp(ICmpPred::Eq, x, c7f);
            let ne7f = b.unop(Opcode::Not, InstFlags::NONE, eq7f);
            let ge20 = b.icmp(ICmpPred::Ule, c20, x);
            let ok = b.binop(Opcode::And, InstFlags::NONE, ne7f, ge20);
            let bad = b.unop(Opcode::Not, InstFlags::NONE, ok);
            b.ret(&[bad]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let f_nots = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Not)
            .count();
        assert_eq!(f_nots, 1, "bb192 should leave only 1 Not(Eq(x, 0x09)) for NEON bic");
        let f_ugts = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| {
                let i = f.insts[iid.index()];
                i.op == Opcode::ICmp && ICmpPred::from_u16(i.aux) == Some(ICmpPred::Ugt)
            })
            .count();
        assert_eq!(f_ugts, 1, "bb192 must invert Ule(0x20, x) -> Ugt(0x20, x)");

        let g = m.defined_func(g_id).unwrap();
        let g_nots = g
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| g.insts[iid.index()].op == Opcode::Not)
            .count();
        assert_eq!(g_nots, 0, "bb90 should eliminate all Not ops into Or(Eq, Ugt)");
    }

    #[test]
    fn folds_const_overflow_extract_and_abs_zero_icmp() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_ovf = mb.declare_function("const_ovf", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(f_ovf);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16384 = b.const_int(TypeId::I64, 16384);
            let pair = b.int_overflow(Opcode::MulOverflow, false, c8, c16384);
            let prod = b.extract_result(pair, 0);
            let ovf = b.extract_result(pair, 1);
            let ovf64 = b.cast(Opcode::ZExt, ovf, TypeId::I64);
            let r = b.add(prod, ovf64);
            b.ret(&[r]);
            b.finish();
        }
        let f_abs = mb.declare_function(
            "abs_zero",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_abs);
            let (a, c) = (b.param(0), b.param(1));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let d = b.sub(a, c);
            let z = b.const_int(TypeId::I64, 0);
            let neg = b.unop(Opcode::Neg, InstFlags::NONE, d);
            let is_neg = b.icmp(ICmpPred::Slt, d, z);
            let abs = b.select(is_neg, neg, d);
            let eq0 = b.icmp(ICmpPred::Eq, abs, z);
            b.ret(&[eq0]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let fo = m.defined_func(f_ovf).unwrap();
        assert!(!fo.block_insts(wz_ir::BlockId::new(0)).any(|i| fo.insts[i.index()].op == Opcode::MulOverflow));
        let fa = m.defined_func(f_abs).unwrap();
        assert!(!fa.block_insts(wz_ir::BlockId::new(0)).any(|i| matches!(fa.insts[i.index()].op, Opcode::Select | Opcode::Neg)));
    }

    #[test]
    fn narrows_zext_bool_phi_trunc_and_folds_select_neg_sge_zero() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 1. `zext i1 -> phi i8 -> trunc i1` (mirrors `sudoku` bool tail-call merge).
        let f_phi = mb.declare_function(
            "narrow_phi",
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_phi);
            let (c, x) = (b.param(0), b.param(1));
            let [b0, b1, b2, m] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            b.branch(c, b1, b2);
            b.switch_to_block(b1);
            let c1 = b.const_int(TypeId::I8, 1);
            b.jump(m);
            b.switch_to_block(b2);
            let zx = b.cast(Opcode::ZExt, x, TypeId::I8);
            b.jump(m);
            b.switch_to_block(m);
            let (_, p) = b.phi(TypeId::I8, &[(b1, c1), (b2, zx)]);
            let tr = b.cast(Opcode::Trunc, p, TypeId::I1);
            b.ret(&[tr]);
            b.finish();
        }

        // 2. `select (x >u 4 || y >u 4), -1, (x + y * 5)` followed by `>=s 0` branch
        //    (mirrors `knights_tour`, including duplicate structural `add` on `y`).
        let f_sel = mb.declare_function(
            "grid_move",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_sel);
            let (rx, ry) = (b.param(0), b.param(1));
            let [entry, ok_bb, skip_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            let c4 = b.const_int(TypeId::I64, 4);
            let c5 = b.const_int(TypeId::I64, 5);
            let c0 = b.const_int(TypeId::I64, 0);
            let neg1 = b.const_int(TypeId::I64, u64::MAX as u128);
            let nx = b.add(rx, c1);
            let ny_a = b.add(ry, c2);
            let ny_b = b.add(ry, c2);
            let oob_x = b.icmp(ICmpPred::Ugt, nx, c4);
            let oob_y = b.icmp(ICmpPred::Ugt, ny_a, c4);
            let oob = b.binop(Opcode::Or, InstFlags::NONE, oob_x, oob_y);
            let row = b.mul(ny_b, c5);
            let idx = b.add(nx, row);
            let sel = b.select(oob, neg1, idx);
            let in_bounds = b.icmp(ICmpPred::Sge, sel, c0);
            b.branch(in_bounds, ok_bb, skip_bb);
            b.switch_to_block(ok_bb);
            b.ret(&[sel]);
            b.switch_to_block(skip_bb);
            b.ret(&[c0]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let fp = m.defined_func(f_phi).unwrap();
        for bi in 0..fp.blocks.len() {
            for iid in fp.block_insts(wz_ir::BlockId::from_usize(bi)) {
                assert!(
                    !matches!(fp.insts[iid.index()].op, Opcode::ZExt | Opcode::Trunc),
                    "zext/trunc bool phi roundtrip should be eliminated"
                );
            }
        }
        let fs = m.defined_func(f_sel).unwrap();
        for bi in 0..fs.blocks.len() {
            for iid in fs.block_insts(wz_ir::BlockId::from_usize(bi)) {
                assert_ne!(
                    fs.insts[iid.index()].op,
                    Opcode::Select,
                    "sentinel -1 Select should be eliminated along non-negative branch"
                );
            }
        }
    }

    #[test]
    fn folds_pow2_fdiv_bit_exact() {
        for &x in &[
            0.0f64, -0.0, 1.0, -3.5, f64::MIN_POSITIVE, f64::from_bits(1),
            f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ] {
            for &d in &[64.0f64, -64.0, 0.25, -0.125, 1.0, -1.0] {
                let a = (x / d).to_bits();
                let b = (x * (1.0 / d)).to_bits();
                assert_eq!(a.is_nan_bits(), b.is_nan_bits());
                if !x.is_nan() {
                    assert_eq!(a, b, "mismatch for {x} / {d}");
                }
            }
        }
        trait NanBits { fn is_nan_bits(&self) -> bool; }
        impl NanBits for u64 { fn is_nan_bits(&self) -> bool { f64::from_bits(*self).is_nan() } }

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "pow2_fdiv",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let fx = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c64 = b.const_f64(64.0);
            let q = b.binop(Opcode::FDiv, InstFlags::NONE, fx, c64);
            b.ret(&[q]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let b0 = wz_ir::BlockId::new(0);
        assert!(!f.block_insts(b0).any(|i| f.insts[i.index()].op == Opcode::FDiv));
        assert!(f.block_insts(b0).any(|i| f.insts[i.index()].op == Opcode::FMul));
    }
}
