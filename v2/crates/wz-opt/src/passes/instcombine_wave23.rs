use super::*;

pub(super) fn are_equiv_i1(func: &Function, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return true;
    }
    let (Some(da), Some(db)) = (defining_inst(func, a), defining_inst(func, b)) else {
        return false;
    };
    if da.op != Opcode::ICmp || db.op != Opcode::ICmp {
        return false;
    }
    let (Some(pa), Some(pb)) = (ICmpPred::from_u16(da.aux), ICmpPred::from_u16(db.aux)) else {
        return false;
    };
    let (oa, ob) = (func.inst_raw_operands(&da), func.inst_raw_operands(&db));
    if oa.len() < 2 || ob.len() < 2 {
        return false;
    }
    let (la, ra) = (ValueId::new(oa[0]), ValueId::new(oa[1]));
    let (lb, rb) = (ValueId::new(ob[0]), ValueId::new(ob[1]));
    let same_op = |x: ValueId, y: ValueId| -> bool {
        x == y
            || matches!(
                (const_int_of(func, x), const_int_of(func, y)),
                (Some((cx, wx)), Some((cy, wy))) if cx == cy && wx == wy
            )
    };
    (pa == pb && same_op(la, lb) && same_op(ra, rb))
        || (pa == swap_icmp_pred(pb) && same_op(la, rb) && same_op(ra, lb))
}

pub(super) fn are_complementary_i1(func: &Function, a: ValueId, b: ValueId) -> bool {
    if let Some(da) = defining_inst(func, a)
        && da.op == Opcode::Not
        && let Some(&inner) = func.inst_raw_operands(&da).first()
        && are_equiv_i1(func, ValueId::new(inner), b)
    {
        return true;
    }
    if let Some(db) = defining_inst(func, b)
        && db.op == Opcode::Not
        && let Some(&inner) = func.inst_raw_operands(&db).first()
        && are_equiv_i1(func, a, ValueId::new(inner))
    {
        return true;
    }
    let (Some(da), Some(db)) = (defining_inst(func, a), defining_inst(func, b)) else {
        return false;
    };
    if da.op != Opcode::ICmp || db.op != Opcode::ICmp {
        return false;
    }
    let (Some(pa), Some(pb)) = (ICmpPred::from_u16(da.aux), ICmpPred::from_u16(db.aux)) else {
        return false;
    };
    let (oa, ob) = (func.inst_raw_operands(&da), func.inst_raw_operands(&db));
    if oa.len() < 2 || ob.len() < 2 {
        return false;
    }
    let (la, ra) = (ValueId::new(oa[0]), ValueId::new(oa[1]));
    let (lb, rb) = (ValueId::new(ob[0]), ValueId::new(ob[1]));
    let ty = func.value_type(la);
    if ty.is_none_or(|t| !t.is_int() && t != TypeId::PTR) {
        return false;
    }
    let inv_pb = invert_icmp_pred(pb);
    (pa == inv_pb && la == lb && ra == rb)
        || (pa == swap_icmp_pred(inv_pb) && la == rb && ra == lb)
}

/// Folds boolean consensus and absorption on `i1` (including `f64::classify()` / `is_finite`
/// idioms `(exp == 0x7ff && mant != 0) || (exp == 0x7ff && mant == 0) -> exp == 0x7ff`
/// and negated De Morgan forms `!(p && q) && !(p && !q) -> !p`).
pub(super) fn try_fold_i1_and_or(func: &Function, is_or: bool, a: ValueId, b: ValueId) -> Option<Action> {
    if are_complementary_i1(func, a, b) {
        return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(is_or)));
    }
    let inner_op = if is_or { Opcode::And } else { Opcode::Or };
    let demorgan_op = if is_or { Opcode::Or } else { Opcode::And };

    let extract_bin = |v: ValueId, op: Opcode| -> Option<(ValueId, ValueId)> {
        let def = defining_inst(func, v)?;
        if def.op != op {
            return None;
        }
        let ops = func.inst_raw_operands(&def);
        (ops.len() >= 2).then(|| (ValueId::new(ops[0]), ValueId::new(ops[1])))
    };
    let extract_not_bin = |v: ValueId, op: Opcode| -> Option<(ValueId, ValueId)> {
        let def = defining_inst(func, v)?;
        if def.op != Opcode::Not {
            return None;
        }
        let inner = ValueId::new(*func.inst_raw_operands(&def).first()?);
        extract_bin(inner, op)
    };
    let consensus = |x: ValueId, y: ValueId, z: ValueId, w: ValueId| -> Option<ValueId> {
        if (are_equiv_i1(func, x, z) && are_complementary_i1(func, y, w))
            || (are_equiv_i1(func, x, w) && are_complementary_i1(func, y, z))
        {
            Some(x)
        } else if (are_equiv_i1(func, y, z) && are_complementary_i1(func, x, w))
            || (are_equiv_i1(func, y, w) && are_complementary_i1(func, x, z))
        {
            Some(y)
        } else {
            None
        }
    };

    if let (Some((x, y)), Some((z, w))) = (extract_bin(a, inner_op), extract_bin(b, inner_op))
        && let Some(common) = consensus(x, y, z, w)
    {
        return Some(Action::ReplaceWithValue(common));
    }
    if let (Some((x, y)), Some((z, w))) =
        (extract_not_bin(a, demorgan_op), extract_not_bin(b, demorgan_op))
        && let Some(common) = consensus(x, y, z, w)
    {
        return Some(Action::RewriteUnary {
            op: Opcode::Not,
            src: common,
        });
    }
    let mixed = |neg_side: (ValueId, ValueId), pos_side: (ValueId, ValueId)| -> Option<ValueId> {
        let (x, y) = neg_side;
        let (z, w) = pos_side;
        if are_complementary_i1(func, x, z) && are_equiv_i1(func, y, w) {
            Some(z)
        } else if are_complementary_i1(func, x, w) && are_equiv_i1(func, y, z) {
            Some(w)
        } else if are_complementary_i1(func, y, z) && are_equiv_i1(func, x, w) {
            Some(z)
        } else if are_complementary_i1(func, y, w) && are_equiv_i1(func, x, z) {
            Some(w)
        } else {
            None
        }
    };
    if let (Some(neg), Some(pos)) = (extract_not_bin(a, demorgan_op), extract_bin(b, inner_op))
        && let Some(res) = mixed(neg, pos)
    {
        return Some(Action::ReplaceWithValue(res));
    }
    if let (Some(neg), Some(pos)) = (extract_not_bin(b, demorgan_op), extract_bin(a, inner_op))
        && let Some(res) = mixed(neg, pos)
    {
        return Some(Action::ReplaceWithValue(res));
    }
    if let Some((x, y)) = extract_bin(a, inner_op)
        && (are_equiv_i1(func, x, b) || are_equiv_i1(func, y, b))
    {
        return Some(Action::ReplaceWithValue(b));
    }
    if let Some((x, y)) = extract_bin(b, inner_op)
        && (are_equiv_i1(func, x, a) || are_equiv_i1(func, y, a))
    {
        return Some(Action::ReplaceWithValue(a));
    }

    // Drop redundant zero tests implied by subsequent nonzero equality/comparison, and
    // merge shared packed-flag word tests on the same base integer word:
    // - `(x != 0) && (x == C)` (C != 0) -> `x == C`
    // - `(x == 0) || (x != C)` (C != 0) -> `x != C`
    // - `(x & m1) != 0 || (x & m2) != 0` -> `(x & (m1 | m2)) != 0`
    // - `(x & m1) == 0 && (x & m2) == 0` -> `(x & (m1 | m2)) == 0`
    // - `(x & m1) == c1 && (x & m2) == c2` (disjoint m1,m2) -> `(x & (m1|m2)) == (c1|c2)`
    if let (Some(da), Some(db)) = (defining_inst(func, a), defining_inst(func, b))
        && da.op == Opcode::ICmp
        && db.op == Opcode::ICmp
        && let (Some(pa), Some(pb)) = (ICmpPred::from_u16(da.aux), ICmpPred::from_u16(db.aux))
    {
        let norm_cmp_const = |d: &Inst, p: ICmpPred| -> Option<(ICmpPred, ValueId, u128, TypeId)> {
            let ops = func.inst_raw_operands(d);
            if ops.len() < 2 {
                return None;
            }
            let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let ty = func.value_type(l)?;
            if !ty.is_int() {
                return None;
            }
            if let Some((c, _)) = const_int_of(func, r) {
                Some((p, l, c, ty))
            } else if let Some((c, _)) = const_int_of(func, l) {
                Some((swap_icmp_pred(p), r, c, ty))
            } else {
                None
            }
        };

        if let (Some((pa_n, xa, ca, tya)), Some((pb_n, xb, cb, tyb))) =
            (norm_cmp_const(&da, pa), norm_cmp_const(&db, pb))
            && tya == tyb
        {
            if xa == xb {
                if !is_or {
                    let implies_nz = |p: ICmpPred, c: u128| {
                        (p == ICmpPred::Eq && c != 0)
                            || (p == ICmpPred::Uge && c >= 1)
                            || p == ICmpPred::Ugt
                    };
                    if pa_n == ICmpPred::Ne && ca == 0 && implies_nz(pb_n, cb) {
                        return Some(Action::ReplaceWithValue(b));
                    }
                    if pb_n == ICmpPred::Ne && cb == 0 && implies_nz(pa_n, ca) {
                        return Some(Action::ReplaceWithValue(a));
                    }
                } else {
                    if pa_n == ICmpPred::Eq && ca == 0 && pb_n == ICmpPred::Ne && cb != 0 {
                        return Some(Action::ReplaceWithValue(b));
                    }
                    if pb_n == ICmpPred::Eq && cb == 0 && pa_n == ICmpPred::Ne && ca != 0 {
                        return Some(Action::ReplaceWithValue(a));
                    }
                }
            }

            let extract_and_const = |v: ValueId, bits: u8| -> Option<(ValueId, u128, u32)> {
                let d = defining_inst(func, v)?;
                if d.op != Opcode::And {
                    return None;
                }
                let ops = func.inst_raw_operands(&d);
                if ops.len() < 2 {
                    return None;
                }
                let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (base_v, m) = if let Some((c, _)) = const_int_of(func, r) {
                    (l, c)
                } else if let Some((c, _)) = const_int_of(func, l) {
                    (r, c)
                } else {
                    return None;
                };
                if let Some(sd) = defining_inst(func, base_v)
                    && sd.op == Opcode::LShr
                {
                    let sops = func.inst_raw_operands(&sd);
                    if sops.len() >= 2
                        && let Some((k_c, _)) = const_int_of(func, ValueId::new(sops[1]))
                        && let Ok(k) = u32::try_from(k_c)
                        && k < u32::from(bits)
                    {
                        let full = mask_bits(u128::MAX, bits);
                        let shifted_m = (m.wrapping_shl(k)) & full;
                        if (shifted_m >> k) == m {
                            return Some((ValueId::new(sops[0]), shifted_m, k));
                        }
                    }
                }
                Some((base_v, m, 0))
            };
            let bits = tya.int_bits().unwrap_or(64);
            if let (Some((wa, m1, sh1)), Some((wb, m2, sh2))) =
                (extract_and_const(xa, bits), extract_and_const(xb, bits))
                && wa == wb
            {
                let full = mask_bits(u128::MAX, bits);
                let combined_mask = (m1 | m2) & full;
                let ca_lifted = (ca.wrapping_shl(sh1)) & full;
                let cb_lifted = (cb.wrapping_shl(sh2)) & full;
                if is_or && pa_n == ICmpPred::Ne && pb_n == ICmpPred::Ne && ca == 0 && cb == 0 {
                    return Some(Action::RewriteShiftedMaskICmp {
                        pred: ICmpPred::Ne,
                        x: wa,
                        op_ty: tya,
                        lsb: 0,
                        width_mask: combined_mask,
                        shifted_cmp: 0,
                    });
                }
                if !is_or && pa_n == ICmpPred::Eq && pb_n == ICmpPred::Eq {
                    if ca == 0 && cb == 0 {
                        return Some(Action::RewriteShiftedMaskICmp {
                            pred: ICmpPred::Eq,
                            x: wa,
                            op_ty: tya,
                            lsb: 0,
                            width_mask: combined_mask,
                            shifted_cmp: 0,
                        });
                    }
                    if (m1 & m2) == 0
                        && (ca_lifted & !m1) == 0
                        && (cb_lifted & !m2) == 0
                        && (ca_lifted >> sh1) == ca
                        && (cb_lifted >> sh2) == cb
                    {
                        return Some(Action::RewriteShiftedMaskICmp {
                            pred: ICmpPred::Eq,
                            x: wa,
                            op_ty: tya,
                            lsb: 0,
                            width_mask: combined_mask,
                            shifted_cmp: (ca_lifted | cb_lifted) & full,
                        });
                    }
                }
            }
        }
    }

    // Also combine canonicalized single-bit tests `Trunc(LShr(w, k1), I1) | Trunc(LShr(w, k2), I1)`
    // (produced when `ICmp Ne(And(w, 1 << k), 0)` is folded to `Trunc(LShr(w, k), I1)`!).
    let extract_bit_test = |v: ValueId| -> Option<(ValueId, TypeId, u128, bool)> {
        let d = defining_inst(func, v)?;
        match d.op {
            Opcode::Trunc => {
                let inner = ValueId::new(*func.inst_raw_operands(&d).first()?);
                let ty = func.value_type(inner)?;
                let bits = ty.int_bits()?;
                if let Some(sd) = defining_inst(func, inner)
                    && sd.op == Opcode::LShr
                {
                    let sops = func.inst_raw_operands(&sd);
                    if sops.len() >= 2
                        && let Some((k_c, _)) = const_int_of(func, ValueId::new(sops[1]))
                        && let Ok(k) = u32::try_from(k_c)
                        && k < u32::from(bits)
                    {
                        return Some((ValueId::new(sops[0]), ty, 1u128 << k, false));
                    }
                }
                Some((inner, ty, 1u128, false))
            }
            Opcode::Not => {
                let inner = ValueId::new(*func.inst_raw_operands(&d).first()?);
                let d2 = defining_inst(func, inner)?;
                if d2.op != Opcode::Trunc {
                    return None;
                }
                let src = ValueId::new(*func.inst_raw_operands(&d2).first()?);
                let ty = func.value_type(src)?;
                let bits = ty.int_bits()?;
                if let Some(sd) = defining_inst(func, src)
                    && sd.op == Opcode::LShr
                {
                    let sops = func.inst_raw_operands(&sd);
                    if sops.len() >= 2
                        && let Some((k_c, _)) = const_int_of(func, ValueId::new(sops[1]))
                        && let Ok(k) = u32::try_from(k_c)
                        && k < u32::from(bits)
                    {
                        return Some((ValueId::new(sops[0]), ty, 1u128 << k, true));
                    }
                }
                Some((src, ty, 1u128, true))
            }
            _ => None,
        }
    };
    if let (Some((wa, tya, m1, inv1)), Some((wb, tyb, m2, inv2))) =
        (extract_bit_test(a), extract_bit_test(b))
        && wa == wb
        && tya == tyb
        && inv1 == inv2
    {
        if is_or && !inv1 {
            return Some(Action::RewriteShiftedMaskICmp {
                pred: ICmpPred::Ne,
                x: wa,
                op_ty: tya,
                lsb: 0,
                width_mask: m1 | m2,
                shifted_cmp: 0,
            });
        }
        if !is_or && inv1 {
            return Some(Action::RewriteShiftedMaskICmp {
                pred: ICmpPred::Eq,
                x: wa,
                op_ty: tya,
                lsb: 0,
                width_mask: m1 | m2,
                shifted_cmp: 0,
            });
        }
    }
    None
}

/// Computes an exact 64-bit magic multiplier `(mult, shift)` for unsigned 32-bit division by
/// non-power-of-two `d >= 3` such that `((x as u64 * mult) >> (32 + shift)) as u32 == x / d`
/// for EVERY `x in 0..=u32::MAX` with zero 64-bit multiplication overflow.
pub(super) fn compute_udiv_magic_u32(d: u32) -> Option<(u64, u32)> {
    if d < 3 || d.is_power_of_two() {
        return None;
    }
    let d128 = u128::from(d);
    let max_x = u128::from(u32::MAX);
    for s in 0u32..32 {
        let pow = 1u128 << (32 + s);
        let m = pow.div_ceil(d128);
        if m > (1u128 << 32) {
            continue;
        }
        let err = m * d128 - pow;
        if max_x * err < pow {
            return Some((m as u64, s));
        }
    }
    None
}

/// Folds `And`/`Or` of two relational `ICmp`s comparing the same integer `x` against constants
/// (with identical signedness, `2 <= bits <= 128`) into a single range check `(x - lo) <=u span`
/// or `(x - lo) >u span`, handling empty, tautology, single-point, and boundary intervals cleanly.
pub(super) fn try_fold_icmp_range(func: &Function, is_or: bool, a: ValueId, b: ValueId) -> Option<Action> {
    let (x1, mut p1, c1, op_ty, bits) = extract_const_icmp(func, a)?;
    let (x2, mut p2, c2, _, _) = extract_const_icmp(func, b)?;
    if x1 != x2 {
        return None;
    }
    if is_or {
        p1 = invert_icmp_pred(p1);
        p2 = invert_icmp_pred(p2);
    }

    let is_unsigned = |p: ICmpPred| {
        matches!(
            p,
            ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
        )
    };
    let is_signed = |p: ICmpPred| {
        matches!(
            p,
            ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge
        )
    };

    if is_unsigned(p1) && is_unsigned(p2) {
        let u_max = mask_bits(u128::MAX, bits);
        let to_u_interval = |p: ICmpPred, c: u128| -> Option<(u128, u128)> {
            match p {
                ICmpPred::Uge => Some((c, u_max)),
                ICmpPred::Ugt => {
                    if c < u_max {
                        Some((c + 1, u_max))
                    } else {
                        None
                    }
                }
                ICmpPred::Ule => Some((0, c)),
                ICmpPred::Ult => {
                    if c > 0 {
                        Some((0, c - 1))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        let (Some((l1, h1)), Some((l2, h2))) = (to_u_interval(p1, c1), to_u_interval(p2, c2))
        else {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(is_or)));
        };
        let lo = l1.max(l2);
        let hi = h1.min(h2);
        if lo > hi {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(is_or)));
        }
        if lo == 0 && hi == u_max {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(!is_or)));
        }
        if lo == hi {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Ne } else { ICmpPred::Eq },
                lhs: x1,
                rhs_const: lo,
                op_ty,
            });
        }
        if lo == 0 {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Ugt } else { ICmpPred::Ule },
                lhs: x1,
                rhs_const: hi,
                op_ty,
            });
        }
        if hi == u_max {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Ult } else { ICmpPred::Uge },
                lhs: x1,
                rhs_const: lo,
                op_ty,
            });
        }
        let span = hi - lo;
        return Some(Action::RewriteRangeCheck {
            x: x1,
            op_ty,
            lo,
            span,
            pred: if is_or { ICmpPred::Ugt } else { ICmpPred::Ule },
        });
    }

    if is_signed(p1) && is_signed(p2) {
        let s_min = sign_extend_bits(1u128 << (bits - 1), bits);
        let s_max = if bits == 128 {
            i128::MAX
        } else {
            (1i128 << (bits - 1)) - 1
        };
        let to_s_interval = |p: ICmpPred, c_raw: u128| -> Option<(i128, i128)> {
            let c = sign_extend_bits(c_raw, bits);
            match p {
                ICmpPred::Sge => Some((c, s_max)),
                ICmpPred::Sgt => {
                    if c < s_max {
                        Some((c + 1, s_max))
                    } else {
                        None
                    }
                }
                ICmpPred::Sle => Some((s_min, c)),
                ICmpPred::Slt => {
                    if c > s_min {
                        Some((s_min, c - 1))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        let (Some((l1, h1)), Some((l2, h2))) = (to_s_interval(p1, c1), to_s_interval(p2, c2))
        else {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(is_or)));
        };
        let lo = l1.max(l2);
        let hi = h1.min(h2);
        if lo > hi {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(is_or)));
        }
        if lo == s_min && hi == s_max {
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(!is_or)));
        }
        let lo_u = mask_bits(lo as u128, bits);
        let hi_u = mask_bits(hi as u128, bits);
        if lo == hi {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Ne } else { ICmpPred::Eq },
                lhs: x1,
                rhs_const: lo_u,
                op_ty,
            });
        }
        if lo == s_min {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Sgt } else { ICmpPred::Sle },
                lhs: x1,
                rhs_const: hi_u,
                op_ty,
            });
        }
        if hi == s_max {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Slt } else { ICmpPred::Sge },
                lhs: x1,
                rhs_const: lo_u,
                op_ty,
            });
        }
        if lo == 0 {
            return Some(Action::RewriteICmpConst {
                pred: if is_or { ICmpPred::Ugt } else { ICmpPred::Ule },
                lhs: x1,
                rhs_const: hi_u,
                op_ty,
            });
        }
        let span = mask_bits(hi_u.wrapping_sub(lo_u), bits);
        return Some(Action::RewriteRangeCheck {
            x: x1,
            op_ty,
            lo: lo_u,
            span,
            pred: if is_or { ICmpPred::Ugt } else { ICmpPred::Ule },
        });
    }

    None
}

/// Folds `And(AShr(x, k), (1 << (bits - k)) - 1) -> LShr(x, k)` when `1 <= k < bits`
/// (masking off every sign-extended top bit turns arithmetic right shift into logical right shift),
/// then delegates to SWAR `And`/`Or` simplification.
pub(super) fn try_fold_and_wave23(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
    ca: Option<u128>,
    cb: Option<u128>,
) -> Option<Action> {
    let try_ashr_mask = |v: ValueId, m: u128| -> Option<Action> {
        let def = defining_inst(func, v)?;
        if def.op != Opcode::AShr {
            return None;
        }
        let dops = func.inst_raw_operands(&def);
        if dops.len() < 2 {
            return None;
        }
        let (k_raw, _) = const_int_of(func, ValueId::new(dops[1]))?;
        let k = u8::try_from(k_raw).ok()?;
        if k == 0 || k >= bits {
            return None;
        }
        let keep_bits = u32::from(bits - k);
        let low_mask = (1u128 << keep_bits) - 1;
        if m == low_mask {
            return Some(Action::RewriteBinary {
                op: Opcode::LShr,
                flags: InstFlags::NONE,
                lhs: ValueId::new(dops[0]),
                rhs_const: u128::from(k),
                ty: res_ty,
            });
        }
        None
    };
    if let Some(m) = cb
        && let Some(act) = try_ashr_mask(a, m)
    {
        return Some(act);
    }
    if let Some(m) = ca
        && let Some(act) = try_ashr_mask(b, m)
    {
        return Some(act);
    }
    try_fold_swar_and_or(func, res_ty, bits, a, b, ca, cb)
}

#[cfg(test)]
mod wave23_and_ashr_tests {
    use super::*;
    use wz_ir::{FuncId, FunctionBuilder, FunctionMeta, Signature, TargetSpec};

    #[test]
    fn folds_and_ashr_low_mask_to_lshr() {
        let target = TargetSpec::host();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], wz_target::CallingConv::C);
        let mut func = Function::new(FuncId::new(0), "f", sig, FunctionMeta::new(target.features));
        let bb = func.create_block();
        let x = func.params[0];
        let mut b = FunctionBuilder::new(&mut func);
        b.switch_to_block(bb);
        let c32 = b.const_int(TypeId::I64, 32);
        let shr = b.binop(Opcode::AShr, InstFlags::NONE, x, c32);
        let m32 = b.const_int(TypeId::I64, 0xFFFF_FFFF);
        let res = b.binop(Opcode::And, InstFlags::NONE, shr, m32);
        b.ret(&[res]);

        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        InstCombinePass.run(&mut func, None, &cfg, &mut analyses).unwrap();
        let ops: Vec<Opcode> = func
            .block_insts(bb)
            .map(|id| func.insts[id.index()].op)
            .collect();
        assert!(ops.contains(&Opcode::LShr), "expected LShr fold: {ops:?}");
        assert!(!ops.contains(&Opcode::And), "expected And eliminated: {ops:?}");
    }
}

