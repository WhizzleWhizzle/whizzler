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

/// Computes an exact `(wide_ty, mult, total_shift)` for unsigned `I8`/`I16`/`I32` division by
/// non-power-of-two `d >= 3` such that `((zext(x, wide_ty) * mult) >> total_shift) as T == x / d`
/// for EVERY `x` in `T` with zero multiplication overflow (`NUW`). Uses 32-bit `Mul` for
/// `I8`/`I16` whenever `max_x * mult <= u32::MAX` (e.g. `u16 / 10` -> `(* 0xCCCD) >> 19`).
pub(super) fn compute_udiv_magic_small(ty: TypeId, d: u32) -> Option<(TypeId, u64, u32)> {
    if d < 3 || d.is_power_of_two() {
        return None;
    }
    match ty {
        TypeId::I32 => {
            let (m, s) = compute_udiv_magic_u32(d)?;
            Some((TypeId::I64, m, 32 + s))
        }
        TypeId::I8 | TypeId::I16 => {
            let bits = ty.int_bits()? as u32;
            let max_x = (1u128 << bits) - 1;
            let d128 = u128::from(d);
            if d128 > max_x {
                return None;
            }
            for s in bits..=(bits * 2) {
                let pow = 1u128 << s;
                let m = pow.div_ceil(d128);
                let err = m * d128 - pow;
                if max_x * err < pow {
                    let wide_ty = if max_x * m <= u128::from(u32::MAX) {
                        TypeId::I32
                    } else {
                        TypeId::I64
                    };
                    return Some((wide_ty, m as u64, s));
                }
            }
            None
        }
        _ => None,
    }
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

fn vec_lane_max(ty: TypeId) -> Option<u64> {
    let (_, lane, _) = ty.vec_info()?;
    Some(if lane.bytes() == 8 { u64::MAX } else { (1u64 << (lane.bytes() * 8)) - 1 })
}

fn is_vec_uniform_val(func: &Function, v: ValueId, ty: TypeId, target: u64) -> bool {
    if func.value_type(v) != Some(ty) {
        return false;
    }
    if target == 0 && defining_inst(func, v).is_some_and(|d| d.op == Opcode::ConstZero) {
        return true;
    }
    const_vec_lanes(func, v, ty).is_some_and(|ls| !ls.is_empty() && ls.iter().all(|&x| x == target))
}

fn is_all_bits_vec_mask(func: &Function, v: ValueId, expected_ty: TypeId, depth: u8) -> bool {
    if depth > 6 || func.value_type(v) != Some(expected_ty) {
        return false;
    }
    let Some(lane_max) = vec_lane_max(expected_ty) else {
        return false;
    };
    let Some(def) = defining_inst(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::ICmp | Opcode::FCmp | Opcode::ConstZero => true,
        Opcode::ConstVec => {
            const_vec_lanes(func, v, expected_ty)
                .is_some_and(|ls| !ls.is_empty() && ls.iter().all(|&x| x == 0 || x == lane_max))
        }
        Opcode::VecSplat if !ops.is_empty() => const_int_of(func, ValueId::new(ops[0]))
            .is_some_and(|(c, _)| {
                let m = (c as u64) & lane_max;
                m == 0 || m == lane_max
            }),
        Opcode::Not if !ops.is_empty() => {
            is_all_bits_vec_mask(func, ValueId::new(ops[0]), expected_ty, depth + 1)
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            is_all_bits_vec_mask(func, ValueId::new(ops[0]), expected_ty, depth + 1)
                && is_all_bits_vec_mask(func, ValueId::new(ops[1]), expected_ty, depth + 1)
        }
        Opcode::VecSelect if ops.len() >= 3 => {
            is_all_bits_vec_mask(func, ValueId::new(ops[1]), expected_ty, depth + 1)
                && is_all_bits_vec_mask(func, ValueId::new(ops[2]), expected_ty, depth + 1)
        }
        Opcode::Bitcast if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            let Some(src_ty) = func.value_type(src) else {
                return false;
            };
            let (Some((_, el, _)), Some((_, sl, _))) = (expected_ty.vec_info(), src_ty.vec_info()) else {
                return false;
            };
            src_ty.is_int_vec() && sl.bytes() >= el.bytes() && is_all_bits_vec_mask(func, src, src_ty, depth + 1)
        }
        _ => false,
    }
}

/// Vector integer `And`/`Or` idempotence/absorption/identity folds and redundant
/// `ICmp(Slt/Sgt/Ne/Eq)` folds on provably all-bits lane masks (`0x00..` / `0xFF..`).
pub(super) fn try_fold_vec_wave23(
    func: &Function,
    op: Opcode,
    aux: u16,
    res_ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let lane_max = vec_lane_max(res_ty)?;
    match op {
        Opcode::And => {
            if a == b {
                return Some(Action::ReplaceWithValue(a));
            }
            if is_vec_uniform_val(func, b, res_ty, 0) {
                return Some(Action::ReplaceWithValue(b));
            }
            if is_vec_uniform_val(func, a, res_ty, 0) {
                return Some(Action::ReplaceWithValue(a));
            }
            if is_vec_uniform_val(func, b, res_ty, lane_max) {
                return Some(Action::ReplaceWithValue(a));
            }
            if is_vec_uniform_val(func, a, res_ty, lane_max) {
                return Some(Action::ReplaceWithValue(b));
            }
            // Idempotence: `And(And(x, y), y) -> And(x, y)` (all 4 operand orders).
            for (cand, other) in [(a, b), (b, a)] {
                if let Some(def) = defining_inst(func, cand) {
                    let dops = func.inst_raw_operands(&def);
                    if def.op == Opcode::And
                        && dops.len() >= 2
                        && (ValueId::new(dops[0]) == other || ValueId::new(dops[1]) == other)
                    {
                        return Some(Action::ReplaceWithValue(cand));
                    }
                    // Absorption: `And(x, Or(x, y)) -> x`.
                    if def.op == Opcode::Or
                        && dops.len() >= 2
                        && (ValueId::new(dops[0]) == other || ValueId::new(dops[1]) == other)
                    {
                        return Some(Action::ReplaceWithValue(other));
                    }
                }
            }
            if let Some(res) = try_fold_vec_and_lshr(func, res_ty, a, b)
                .or_else(|| try_fold_vec_and_lshr(func, res_ty, b, a))
            {
                return Some(Action::ReplaceWithValue(res));
            }
            None
        }
        Opcode::Or => {
            if a == b {
                return Some(Action::ReplaceWithValue(a));
            }
            if is_vec_uniform_val(func, b, res_ty, 0) {
                return Some(Action::ReplaceWithValue(a));
            }
            if is_vec_uniform_val(func, a, res_ty, 0) {
                return Some(Action::ReplaceWithValue(b));
            }
            if is_vec_uniform_val(func, b, res_ty, lane_max) {
                return Some(Action::ReplaceWithValue(b));
            }
            if is_vec_uniform_val(func, a, res_ty, lane_max) {
                return Some(Action::ReplaceWithValue(a));
            }
            for (cand, other) in [(a, b), (b, a)] {
                if let Some(def) = defining_inst(func, cand) {
                    let dops = func.inst_raw_operands(&def);
                    if def.op == Opcode::Or
                        && dops.len() >= 2
                        && (ValueId::new(dops[0]) == other || ValueId::new(dops[1]) == other)
                    {
                        return Some(Action::ReplaceWithValue(cand));
                    }
                    if def.op == Opcode::And
                        && dops.len() >= 2
                        && (ValueId::new(dops[0]) == other || ValueId::new(dops[1]) == other)
                    {
                        return Some(Action::ReplaceWithValue(other));
                    }
                }
            }
            None
        }
        Opcode::ICmp => {
            let pred = ICmpPred::from_u16(aux)?;
            if func.value_type(a) != Some(res_ty) || func.value_type(b) != Some(res_ty) {
                return None;
            }
            match pred {
                ICmpPred::Slt if is_vec_uniform_val(func, b, res_ty, 0) && is_all_bits_vec_mask(func, a, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(a))
                }
                ICmpPred::Sgt if is_vec_uniform_val(func, a, res_ty, 0) && is_all_bits_vec_mask(func, b, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(b))
                }
                ICmpPred::Ne if is_vec_uniform_val(func, b, res_ty, 0) && is_all_bits_vec_mask(func, a, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(a))
                }
                ICmpPred::Ne if is_vec_uniform_val(func, a, res_ty, 0) && is_all_bits_vec_mask(func, b, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(b))
                }
                ICmpPred::Eq if is_vec_uniform_val(func, b, res_ty, lane_max) && is_all_bits_vec_mask(func, a, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(a))
                }
                ICmpPred::Eq if is_vec_uniform_val(func, a, res_ty, lane_max) && is_all_bits_vec_mask(func, b, res_ty, 0) => {
                    Some(Action::ReplaceWithValue(b))
                }
                _ => None,
            }
        }
        _ => None,
    }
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

    #[test]
    fn folds_vec_and_or_idempotence_absorption_and_mask_icmp() {
        let target = TargetSpec::host();
        let vty = TypeId::V256_I8;
        let sig = Signature::new(vec![vty, vty], vec![vty], wz_target::CallingConv::C);
        let mut func = Function::new(FuncId::new(0), "vec_fold", sig, FunctionMeta::new(target.features));
        let bb = func.create_block();
        let x = func.params[0];
        let y = func.params[1];
        let mut b = FunctionBuilder::new(&mut func);
        b.switch_to_block(bb);
        // `and(and(x, y), y)` -> `and(x, y)`
        let xy = b.binop(Opcode::And, InstFlags::NONE, x, y);
        let dup_and = b.binop(Opcode::And, InstFlags::NONE, xy, y);
        // `or(dup_and, and(dup_and, x))` -> `dup_and` (absorption)
        let inner = b.binop(Opcode::And, InstFlags::NONE, dup_and, x);
        let absorbed = b.binop(Opcode::Or, InstFlags::NONE, dup_and, inner);
        // All-bits lane mask: `icmp(Eq, absorbed, y)` -> `icmp(Slt, mask, 0)` folds to `mask`
        let mask = b.icmp(ICmpPred::Eq, absorbed, y);
        let zero = b.const_zero(vty);
        let red_slt = b.icmp(ICmpPred::Slt, mask, zero);
        let red_ne = b.icmp(ICmpPred::Ne, red_slt, zero);
        let ones = b.const_vec(vty, &[0xFF; 32]);
        let red_eq = b.icmp(ICmpPred::Eq, red_ne, ones);
        b.ret(&[red_eq]);

        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        InstCombinePass.run(&mut func, None, &cfg, &mut analyses).unwrap();
        let ret = func.insts[func.blocks[bb.index()].last_inst.index()];
        assert_eq!(ret.op, Opcode::Return);
        let ret_val = ValueId::new(func.inst_raw_operands(&ret)[0]);
        assert_eq!(ret_val, mask, "redundant Slt/Ne/Eq on all-bits mask must fold back to mask");
        let mask_def = defining_inst(&func, mask).unwrap();
        assert_eq!(
            ValueId::new(func.inst_raw_operands(&mask_def)[0]),
            xy,
            "duplicate And and Or-absorption must collapse to xy"
        );
    }

    #[test]
    fn preserves_vec_icmp_slt_zero_on_non_mask_vector() {
        let target = TargetSpec::host();
        let vty = TypeId::V128_I8;
        let sig = Signature::new(vec![vty], vec![vty], wz_target::CallingConv::C);
        let mut func = Function::new(FuncId::new(0), "non_mask", sig, FunctionMeta::new(target.features));
        let bb = func.create_block();
        let x = func.params[0];
        let mut b = FunctionBuilder::new(&mut func);
        b.switch_to_block(bb);
        let zero = b.const_zero(vty);
        let slt = b.icmp(ICmpPred::Slt, x, zero);
        b.ret(&[slt]);

        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        InstCombinePass.run(&mut func, None, &cfg, &mut analyses).unwrap();
        let ret = func.insts[func.blocks[bb.index()].last_inst.index()];
        assert_eq!(ValueId::new(func.inst_raw_operands(&ret)[0]), slt);
    }

    #[test]
    fn udiv_magic_small_is_exact_across_all_u8_and_u16_inputs() {
        for d in [3u32, 5, 6, 7, 9, 10, 11, 12, 100, 255] {
            let (wty, m, s) = compute_udiv_magic_small(TypeId::I8, d).expect("u8 magic");
            assert_eq!(wty, TypeId::I32, "u8 / {d} must fit in 32-bit mul");
            for x in 0u32..=255 {
                let prod = (x as u64) * m;
                assert!(prod <= u64::from(u32::MAX));
                assert_eq!((prod >> s) as u32, x / d, "u8 mismatch x={x} d={d}");
            }
        }
        for d in [3u32, 5, 6, 7, 9, 10, 11, 12, 100, 1000, 10000, 65535] {
            let (wty, m, s) = compute_udiv_magic_small(TypeId::I16, d).expect("u16 magic");
            if d == 10 {
                assert_eq!((wty, m, s), (TypeId::I32, 0xCCCD, 19));
            }
            for x in 0u32..=65535 {
                let prod = (x as u64).checked_mul(m).expect("no u64 overflow");
                if wty == TypeId::I32 {
                    assert!(prod <= u64::from(u32::MAX));
                }
                assert_eq!((prod >> s) as u32, x / d, "u16 mismatch x={x} d={d}");
            }
        }
    }

    #[test]
    fn instcombine_strength_reduces_u16_div_rem_10_without_div() {
        use wz_ir::{CallingConv, InterpConfig, InterpValue, Interpreter, ModuleBuilder, verify_module};
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("u16_divrem10", vec![TypeId::I16], vec![TypeId::I16], CallingConv::Win64);
        {
            let mut b = mb.build_function(fid);
            let x = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let k10 = b.const_int(TypeId::I16, 10);
            let q = b.binop(Opcode::UDiv, InstFlags::NONE, x, k10);
            let r = b.binop(Opcode::URem, InstFlags::NONE, x, k10);
            let k100 = b.const_int(TypeId::I16, 100);
            let hi = b.binop(Opcode::Mul, InstFlags::NONE, q, k100);
            let out = b.binop(Opcode::Add, InstFlags::NONE, hi, r);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        InstCombinePass.run(opt.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses).unwrap();
        verify_module(&opt).unwrap();
        let f = opt.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::UDiv | Opcode::URem)),
            "u16 / 10 and u16 % 10 must strength-reduce to magic multiply"
        );
        for v in [0u16, 1, 9, 10, 11, 80, 443, 8080, 65529, 65530, 65535] {
            let args = [InterpValue::int(u128::from(v), 16)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                "parity mismatch for port={v}"
            );
        }
    }
}

