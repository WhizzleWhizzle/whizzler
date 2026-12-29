//! Predicate and vector boolean simplifications for `InstCombinePass`.
//!
//! 1. Sign-bit `LShr` zero/one comparisons -> `ICmp(Sge|Slt, x, 0)` (or single-bit `And` mask
//!    when upper bits are known zero), enabling direct AArch64 `tbz`/`tbnz` lowering.
//! 2. ASCII case-insensitive alphabetic range folding:
//!    `((b - 0x41) <=u 25) || ((b - 0x61) <=u 25)` -> `((b | 0x20) - 0x61) <=u 25`
//!    (and De Morgan `And` dual with `>u 25`), valid for all integer widths `>= 8`.
//! 3. Vector De Morgan & `Not(ICmp)` folding (skipping `Eq -> Ne` on vectors so ARM64 NEON
//!    keeps `cmeq + bic` instead of emitting `cmeq + mvn`).

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, insert_const_int_before, mask_bits,
    unlink_inst_clean, value_use_counts,
};

pub(super) fn run(func: &mut Function) -> bool {
    let mut changed = false;
    changed |= fold_const_overflow_extract(func);
    changed |= fold_abs_zero_icmp(func);
    changed |= fold_sign_bit_lshr_icmp(func);
    changed |= fold_ascii_case_alpha_range(func);
    changed |= fold_vec_demorgan(func);
    changed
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

/// Folds `Or((b - 0x41) <=u 25, (b - 0x61) <=u 25)` -> `((b | 0x20) - 0x61) <=u 25`
/// and its De Morgan dual `And((b - 0x41) >u 25, (b - 0x61) >u 25)` -> `((b | 0x20) - 0x61) >u 25`.
fn fold_ascii_case_alpha_range(func: &mut Function) -> bool {
    let mut changed = false;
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
            let Some((b1, ty1, base1)) = match_ascii_alpha_half(func, ValueId::new(ops[0]), want_in)
            else {
                continue;
            };
            let Some((b2, ty2, base2)) = match_ascii_alpha_half(func, ValueId::new(ops[1]), want_in)
            else {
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
}
