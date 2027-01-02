//! Packed-integer shift and truncation folds for `InstCombinePass`.
//!
//! Eliminates redundant high/low half packing/unpacking sequences emitted when
//! Rust lowers `(i32, i32)` / `[i32; 2]` scalar pairs into a single `i64`:
//! - `LShr(x, C) -> 0` (and `AShr`/`Shl`) whenever all surviving bits are known constant
//!   (in particular `LShr(ZExt(lo: i32 -> i64), 32) -> 0`),
//! - `LShr(Or|Xor(l, r), C) -> LShr(other, C)` when one operand has all bits `>= C` known zero,
//! - `LShr(And(x, M), C) -> LShr(x, C)` when `M` preserves all bits `>= C`,
//! - `LShr((v << k) +| low, k) -> v` (or `v & (mask >> k)`),
//! - `Trunc(x -> T_dst) -> ConstInt` when all low `dst_w` bits are known constant,
//! - `Trunc(Or|Xor|Add|Sub(a, b) -> T_dst) -> Trunc(a -> T_dst)` when `b`'s low `dst_w` bits
//!   are all known zero (folding `Trunc(ZExt(lo) | (hi << 32)) -> lo`), and
//! - `Trunc(And(a, b) -> T_dst) -> Trunc(a -> T_dst)` when `b`'s low `dst_w` bits are all one.

use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use super::{Action, LazyKnownBits, defining_inst};
use crate::passes::util::{const_int_of, for_each_inst_value_use, insert_const_int_before, mask_bits};

/// Folds `Not(Sub(Neg(x), 1)) -> x`, `Not(Add(Neg(x), -1)) -> x`, and sign-extended
/// `Not(SExt(Sub(Neg(x), 1))) -> SExt(x)` (`~(-x - 1) == x` identically in two's complement).
pub(super) fn try_fold_not_neg_sub_one(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    src: ValueId,
) -> Option<Action> {
    if res_ty == TypeId::I1
        && let Some(cdef) = defining_inst(func, src)
        && cdef.op == Opcode::ICmp
        && let Some(pred) = ICmpPred::from_u16(cdef.aux)
    {
        let cops = func.inst_raw_operands(&cdef);
        if cops.len() >= 2
            && func
                .value_type(ValueId::new(cops[0]))
                .is_some_and(|t| !t.is_vec())
        {
            return Some(Action::RewriteICmp {
                pred: super::invert_icmp_pred(pred),
                lhs: ValueId::new(cops[0]),
                rhs: ValueId::new(cops[1]),
            });
        }
    }
    let match_neg_sub_one = |v: ValueId, w: u8| -> Option<ValueId> {
        let mask = mask_bits(u128::MAX, w);
        let def = defining_inst(func, v)?;
        let ops = func.inst_raw_operands(&def);
        if ops.len() < 2 {
            return None;
        }
        let neg_cand = match def.op {
            Opcode::Sub if const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| (c & mask) == 1) => {
                ValueId::new(ops[0])
            }
            Opcode::Add if const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| (c & mask) == mask) => {
                ValueId::new(ops[0])
            }
            Opcode::Add if const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| (c & mask) == mask) => {
                ValueId::new(ops[1])
            }
            _ => return None,
        };
        let ndef = defining_inst(func, neg_cand)?;
        let nops = func.inst_raw_operands(&ndef);
        match ndef.op {
            Opcode::Neg if !nops.is_empty() => Some(ValueId::new(nops[0])),
            Opcode::Sub
                if nops.len() >= 2
                    && const_int_of(func, ValueId::new(nops[0])).is_some_and(|(c, _)| c == 0) =>
            {
                Some(ValueId::new(nops[1]))
            }
            _ => None,
        }
    };

    if let Some(x) = match_neg_sub_one(src, bits) {
        return Some(Action::ReplaceWithValue(x));
    }
    if let Some(sdef) = defining_inst(func, src)
        && sdef.op == Opcode::SExt
        && let Some(&inner_raw) = func.inst_raw_operands(&sdef).first()
    {
        let inner = ValueId::new(inner_raw);
        let inner_bits = func.value_type(inner)?.int_bits()?;
        if let Some(x) = match_neg_sub_one(inner, inner_bits) {
            return Some(Action::RewriteUnary {
                op: Opcode::SExt,
                src: x,
            });
        }
    }
    None
}

/// Folds identity low/high half repacking `Or(ZExt(Trunc(x, W/2), W), Shl(LShr(x, W/2), W/2)) -> x`
/// (and `Or(And(x, low_mask), Shl(LShr(x, W/2), W/2)) -> x`), common when Rust unpacks and
/// immediately repacks a 64-bit `(u32, u32)` pair.
pub(super) fn try_fold_or_repack(
    func: &Function,
    bits: u8,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    if bits != 64 && bits != 32 {
        return None;
    }
    let half = bits / 2;
    let low_mask = (1u128 << half) - 1;
    let match_lo = |v: ValueId| -> Option<ValueId> {
        let def = defining_inst(func, v)?;
        let ops = func.inst_raw_operands(&def);
        match def.op {
            Opcode::ZExt if !ops.is_empty() => {
                let t = ValueId::new(ops[0]);
                let tdef = defining_inst(func, t)?;
                if tdef.op == Opcode::Trunc
                    && func.value_type(t).and_then(TypeId::int_bits) == Some(half)
                    && let Some(&orig) = func.inst_raw_operands(&tdef).first()
                    && func.value_type(ValueId::new(orig)).and_then(TypeId::int_bits) == Some(bits)
                {
                    return Some(ValueId::new(orig));
                }
                None
            }
            Opcode::And if ops.len() >= 2 => {
                let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, y).is_some_and(|(c, _)| c == low_mask) {
                    Some(x)
                } else if const_int_of(func, x).is_some_and(|(c, _)| c == low_mask) {
                    Some(y)
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let match_hi = |v: ValueId| -> Option<ValueId> {
        let def = defining_inst(func, v)?;
        let ops = func.inst_raw_operands(&def);
        if def.op != Opcode::Shl
            || ops.len() < 2
            || !const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == u128::from(half))
        {
            return None;
        }
        let sdef = defining_inst(func, ValueId::new(ops[0]))?;
        let sops = func.inst_raw_operands(&sdef);
        if sdef.op == Opcode::LShr
            && sops.len() >= 2
            && const_int_of(func, ValueId::new(sops[1])).is_some_and(|(c, _)| c == u128::from(half))
        {
            return Some(ValueId::new(sops[0]));
        }
        None
    };

    for (lo_v, hi_v) in [(a, b), (b, a)] {
        if let (Some(x1), Some(x2)) = (match_lo(lo_v), match_hi(hi_v))
            && x1 == x2
        {
            return Some(Action::ReplaceWithValue(x1));
        }
    }
    let (src, mask) = repack::source_and_mask(func, bits, a, b)?;
    if u128::from(mask) == mask_bits(u128::MAX, bits) {
        Some(Action::ReplaceWithValue(src))
    } else {
        Some(Action::RewriteBinary {
            op: Opcode::And,
            flags: InstFlags::NONE,
            lhs: src,
            rhs_const: u128::from(mask),
            ty: func.value_type(src)?,
        })
    }
}

#[path = "instcombine_repack.rs"]
mod repack;
pub(super) use repack::fold_small_slot_memcpy_loads;

// A shift by the word width is poison, even for zero. A mask bounds
// the count but does not make a poison operand defined.
fn bounded_count(f: &Function, count: ValueId, width: u8) -> bool {
    let small = |v| const_int_of(f, v).is_some_and(|(c, _)| c < u128::from(width));
    small(count)
        || defining_inst(f, count).is_some_and(|i| {
            i.op == Opcode::And
                && f.inst_raw_operands(&i)
                    .iter()
                    .any(|&r| small(ValueId::new(r)))
        })
}

// Follow small, wrapping induction expressions through loop phis. The
// visited set breaks cycles, but all incoming initializers must still pass.
fn concrete_count<const MAX_PHI_ARITY: usize>(
    f: &Function,
    v: ValueId,
    seen: &mut Vec<ValueId>,
) -> bool {
    use Opcode::*;
    if const_int_of(f, v).is_some() || seen.contains(&v) {
        return true;
    }
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    if m.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return m.flags.contains(wz_ir::ValueFlags::NO_UNDEF);
    }
    if seen.len() >= 16 {
        return false;
    }
    seen.push(v);
    let Some(i) = defining_inst(f, v) else {
        return false;
    };
    if i.flags != InstFlags::NONE {
        return false;
    }
    let ops = f.inst_raw_operands(&i);
    match i.op {
        Phi => {
            // Each incoming edge occupies a block/value pair, even for constants.
            if ops.len() > MAX_PHI_ARITY.saturating_mul(2) {
                return false;
            }
            let mut ok = true;
            let mut any = false;
            f.for_each_phi_incoming(&i, |_, arg| {
                any = true;
                ok = ok && concrete_count::<MAX_PHI_ARITY>(f, arg, seen);
            });
            return any && ok;
        }
        Trunc | ZExt | SExt | Neg | Not if ops.len() == 1 => (),
        Add | Sub | Mul | And | Or | Xor if ops.len() == 2 => (),
        Shl | LShr | AShr
            if ops.len() == 2
                && m.ty
                    .int_bits()
                    .is_some_and(|w| bounded_count(f, ValueId::new(ops[1]), w)) => {}
        _ => return false,
    }
    ops.iter()
        .all(|&r| concrete_count::<MAX_PHI_ARITY>(f, ValueId::new(r), seen))
}

pub(super) fn is_concrete_int(f: &Function, v: ValueId) -> bool {
    concrete_count::<16>(f, v, &mut Vec::new())
}

pub(super) fn zero_shift(f: &Function, bits: u8, x: ValueId, count: ValueId) -> Option<Action> {
    (const_int_of(f, x) == Some((0, bits))
        && bounded_count(f, count, bits)
        && concrete_count::<{ usize::MAX }>(f, count, &mut Vec::new()))
    .then_some(Action::ReplaceWithValue(x))
}

/// Move a narrow logical shift through its widening cast only if the inner
/// shift was already wide enough to make every discarded high bit zero.
pub(super) fn fold_zext_source(f: &Function, ty: TypeId, src: &Inst) -> Option<Action> {
    match src.op {
        Opcode::ZExt => Some(Action::RewriteUnary {
            op: Opcode::ZExt,
            src: ValueId::new(*f.inst_raw_operands(src).first()?),
        }),
        Opcode::LShr => fold_lshr_pair(f, ty, src),
        _ => None,
    }
}

fn fold_lshr_pair(f: &Function, ty: TypeId, outer: &Inst) -> Option<Action> {
    let &[v, n] = f.inst_raw_operands(outer) else {
        return None;
    };
    let mut v = ValueId::new(v);
    let sh = u8::try_from(const_int_of(f, ValueId::new(n))?.0).ok()?;
    if outer.flags != InstFlags::NONE || sh == 0 || sh >= f.value_type(v)?.int_bits()? {
        return None;
    }
    let bits = ty.int_bits()?;
    let mask = mask_bits(u128::MAX, bits);
    let mut keep = mask;
    // Look through at most two bit-preserving wrappers (including zext/trunc).
    for _ in 0..3 {
        let def = defining_inst(f, v)?;
        if def.flags != InstFlags::NONE {
            return None;
        }
        v = match (def.op, f.inst_raw_operands(&def)) {
            (Opcode::LShr, &[x, k]) => {
                let x = ValueId::new(x);
                let k = u8::try_from(const_int_of(f, ValueId::new(k))?.0).ok()?;
                let sum = k.checked_add(sh)?;
                if f.value_type(x)? != ty || sum >= bits || ((mask >> k) & !keep) >> sh != 0 {
                    return None;
                }
                return Some(Action::RewriteBinary {
                    op: Opcode::LShr,
                    flags: InstFlags::NONE,
                    lhs: x,
                    rhs_const: u128::from(sum),
                    ty,
                });
            }
            (Opcode::And, &[l, r]) => {
                let (l, r) = (ValueId::new(l), ValueId::new(r));
                if let Some((m, _)) = const_int_of(f, r) {
                    keep &= m;
                    l
                } else {
                    keep &= const_int_of(f, l)?.0;
                    r
                }
            }
            (Opcode::Trunc | Opcode::ZExt, &[x]) => {
                keep &= mask_bits(u128::MAX, f.value_type(v)?.int_bits()?);
                ValueId::new(x)
            }
            _ => return None,
        };
    }
    None
}

// A tag check can only clear a payload already zero above the shift.
fn unguarded_payload(
    f: &Function,
    kb: &mut LazyKnownBits<'_>,
    ops: &[u32],
    high: u128,
) -> Option<ValueId> {
    let &[cond, yes, no] = ops else { return None };
    let cmp = defining_inst(f, ValueId::new(cond))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let (zero, src) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (yes, no),
        ICmpPred::Ne => (no, yes),
        _ => return None,
    };
    let &[low, key] = f.inst_raw_operands(&cmp) else { return None };
    let (tag, width) = const_int_of(f, ValueId::new(key))?;
    let trunc = defining_inst(f, ValueId::new(low))?;
    if trunc.op != Opcode::Trunc || f.inst_raw_operands(&trunc) != [src]
        || const_int_of(f, ValueId::new(zero))?.0 != 0
    {
        return None;
    }
    let src = ValueId::new(src);
    let phi = defining_inst(f, src)?;
    let edges = f.inst_raw_operands(&phi);
    if phi.op != Opcode::Phi || edges.is_empty() || edges.len() > 16 {
        return None;
    }
    let low_mask = mask_bits(u128::MAX, width);
    edges.as_chunks::<2>().0.iter().all(|edge| {
        let (z, o) = kb.get(f, ValueId::new(edge[1]), high | low_mask);
        z & high == high || ((z & tag) | (o & !tag)) & low_mask != 0
    }).then_some(src)
}

/// Folds constant-amount `Shl`/`LShr`/`AShr` (`0 < sh < bits`) using `KnownBits`
/// and packed-integer shift patterns.
pub(super) fn try_fold_shift_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    inst: &Inst,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    sh: u32,
) -> Option<Action> {
    if sh == 0 || sh >= u32::from(bits) {
        return None;
    }
    let mask = mask_bits(u128::MAX, bits);
    let low_sh_mask = (1u128 << sh) - 1;
    let hi_mask = mask & !low_sh_mask;

    match inst.op {
        Opcode::LShr => {
            // Fast path + general KnownBits: if all bits >= `sh` of `a` are known 0,
            // `LShr(a, sh)` is identically 0 (covers `LShr(ZExt(x: T_src -> T_dst), C)` for `C >= T_src`).
            let (az, _) = kb.get(func, a, mask);
            if (az & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            if let Some(act) = fold_lshr_pair(func, res_ty, inst) {
                return Some(act);
            }
            // Shift-pack collapse: `(((v << sh) +| c) >>u sh) -> v & (mask >> sh)` (or `v`).
            if let Some(act) = try_fold_lshr_shl_pack(func, kb, res_ty, bits, a, sh, mask, hi_mask)
            {
                return Some(act);
            }
            // Strip irrelevant low-bit operands beneath `LShr(_, sh)`:
            // - `LShr(Or|Xor(l, r), sh) -> LShr(l, sh)` when all bits >= `sh` of `r` are known 0.
            // - `LShr(And(x, M), sh) -> LShr(x, sh)` when `M` keeps all bits >= `sh`.
            if let Some(def) = defining_inst(func, a) {
                let dops = func.inst_raw_operands(&def);
                // `LShr(Bswap(x), bits - 8) -> And(x, 0xff)` (top byte of bswap is original low byte).
                if def.op == Opcode::Bswap
                    && inst.flags == InstFlags::NONE
                    && matches!(bits, 16 | 32 | 64)
                    && sh == u32::from(bits) - 8
                    && let Some(&x_raw) = dops.first()
                {
                    let x = ValueId::new(x_raw);
                    if func.value_type(x) == Some(res_ty) {
                        return Some(Action::RewriteBinary {
                            op: Opcode::And,
                            flags: InstFlags::NONE,
                            lhs: x,
                            rhs_const: 0xff,
                            ty: res_ty,
                        });
                    }
                }
                if def.op == Opcode::Select && inst.flags == InstFlags::NONE
                    && let Some(lhs) = unguarded_payload(func, kb, dops, hi_mask)
                {
                    return Some(Action::RewriteBinary {
                        op: Opcode::LShr,
                        flags: InstFlags::NONE,
                        lhs,
                        rhs_const: u128::from(sh),
                        ty: res_ty,
                    });
                }
                if dops.len() >= 2 {
                    let (l, r) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
                    match def.op {
                        Opcode::Or | Opcode::Xor => {
                            let (rz, _) = kb.get(func, r, mask);
                            if (rz & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: l,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                            let (lz, _) = kb.get(func, l, mask);
                            if (lz & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: r,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                        }
                        Opcode::And => {
                            let (_, ro) = kb.get(func, r, mask);
                            if (ro & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: l,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                            let (_, lo) = kb.get(func, l, mask);
                            if (lo & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: r,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        Opcode::AShr => {
            // Since `sh < bits`, `hi_mask` includes the sign bit `bits - 1`.
            let (az, ao) = kb.get(func, a, mask);
            if (az & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            if (ao & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, mask));
            }
            None
        }
        Opcode::Shl => {
            // A no-wrap shift can overflow even when all surviving bits are zero.
            let required = if inst.flags.contains(InstFlags::NUW) || inst.flags.contains(InstFlags::NSW)
            {
                mask
            } else {
                mask >> sh
            };
            let (az, _) = kb.get(func, a, mask);
            if (az & required) == required {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            None
        }
        _ => None,
    }
}

/// Collapses `(((v << k) +| c) >>u k)` (and `(v << k) >>u k`) to `v & (mask >> k)` (or `v` when
/// its upper `k` bits are already known zero) whenever `0 <= c < (1 << k)` cannot carry into bit `k`.
#[allow(clippy::too_many_arguments)]
fn try_fold_lshr_shl_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    res_ty: TypeId,
    _bits: u8,
    a: ValueId,
    k: u32,
    mask: u128,
    hi_mask: u128,
) -> Option<Action> {
    let rem_mask = mask >> k;

    let match_shl_k = |val: ValueId| -> Option<ValueId> {
        let sdef = defining_inst(func, val)?;
        if sdef.op != Opcode::Shl {
            return None;
        }
        let sops = func.inst_raw_operands(&sdef);
        if sops.len() < 2 {
            return None;
        }
        let (sk, _) = const_int_of(func, ValueId::new(sops[1]))?;
        (sk == u128::from(k)).then_some(ValueId::new(sops[0]))
    };

    let def = defining_inst(func, a)?;
    let v = match def.op {
        Opcode::Shl => match_shl_k(a)?,
        Opcode::Add | Opcode::Or | Opcode::Xor => {
            let dops = func.inst_raw_operands(&def);
            if dops.len() < 2 {
                return None;
            }
            let (l, r) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
            let (sh_cand, other) = if let Some(v) = match_shl_k(l) {
                (v, r)
            } else {
                (match_shl_k(r)?, l)
            };
            let fits_low_k = if let Some((c, _)) = const_int_of(func, other) {
                ((c & mask) & hi_mask) == 0
            } else {
                let (oz, _) = kb.get(func, other, mask);
                (oz & hi_mask) == hi_mask
            };
            if !fits_low_k {
                return None;
            }
            sh_cand
        }
        _ => return None,
    };

    let v_hi_mask = mask & !rem_mask;
    let (vz, _) = kb.get(func, v, mask);
    if v_hi_mask == 0 || (vz & v_hi_mask) == v_hi_mask {
        Some(Action::ReplaceWithValue(v))
    } else {
        Some(Action::RewriteBinary {
            op: Opcode::And,
            flags: InstFlags::NONE,
            lhs: v,
            rhs_const: rem_mask,
            ty: res_ty,
        })
    }
}

/// Immediately folds `Trunc(target -> res_ty)` through `ConstInt`/`ZExt`/`SExt`/`Trunc` when
/// possible so packed-int extraction collapses in a single round.
fn simplify_trunc_target(func: &Function, target: ValueId, res_ty: TypeId, dst_w: u8) -> Action {
    if let Some((c, _)) = const_int_of(func, target) {
        return Action::ReplaceWithConst(res_ty, mask_bits(c, dst_w));
    }
    if let Some(tdef) = defining_inst(func, target) {
        match tdef.op {
            Opcode::ZExt | Opcode::SExt => {
                if let Some(&inner_raw) = func.inst_raw_operands(&tdef).first() {
                    let inner = ValueId::new(inner_raw);
                    if let Some(inner_w) = func.value_type(inner).and_then(TypeId::int_bits) {
                        if inner_w == dst_w {
                            return Action::ReplaceWithValue(inner);
                        } else if dst_w < inner_w {
                            return Action::RewriteUnary {
                                op: Opcode::Trunc,
                                src: inner,
                            };
                        } else {
                            return Action::RewriteUnary {
                                op: tdef.op,
                                src: inner,
                            };
                        }
                    }
                }
            }
            Opcode::Trunc => {
                if let Some(&inner_raw) = func.inst_raw_operands(&tdef).first() {
                    return Action::RewriteUnary {
                        op: Opcode::Trunc,
                        src: ValueId::new(inner_raw),
                    };
                }
            }
            _ => {}
        }
    }
    Action::RewriteUnary {
        op: Opcode::Trunc,
        src: target,
    }
}

/// Folds `Trunc(src -> res_ty)` using `KnownBits` on the low `dst_w` bits:
/// - Constant-folds when all low `dst_w` bits are known,
/// - Strips zero-low-bit operands of `Or`/`Xor`/`Add`/`Sub`,
/// - Strips all-ones-low-bit operands of `And`.
pub(super) fn try_fold_trunc_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    res_ty: TypeId,
    dst_w: u8,
    src: ValueId,
) -> Option<Action> {
    let dst_mask = mask_bits(u128::MAX, dst_w);
    let (sz, so) = kb.get(func, src, dst_mask);
    if ((sz | so) & dst_mask) == dst_mask {
        return Some(Action::ReplaceWithConst(res_ty, so & dst_mask));
    }

    let src_inst = defining_inst(func, src)?;
    let sops = func.inst_raw_operands(&src_inst);
    if sops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));

    match src_inst.op {
        Opcode::Or | Opcode::Xor | Opcode::Add => {
            let (bz, _) = kb.get(func, b, dst_mask);
            if (bz & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
            let (az, _) = kb.get(func, a, dst_mask);
            if (az & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, b, res_ty, dst_w));
            }
        }
        Opcode::Sub => {
            let (bz, _) = kb.get(func, b, dst_mask);
            if (bz & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
        }
        Opcode::And => {
            let (_, bo) = kb.get(func, b, dst_mask);
            if (bo & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
            let (_, ao) = kb.get(func, a, dst_mask);
            if (ao & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, b, res_ty, dst_w));
            }
        }
        Opcode::LShr => {
            // `Trunc(LShr(pack, sh), T_dst)` where `pack` is an `Or`/`Xor`/`And` tree containing
            // `Shl(v, sh)` and all sibling terms are known-zero (or known-ones for `And`) across
            // `[sh .. sh + dst_w)`: extract `v` directly (e.g. `((sid | (b0 << 32)) | (b1 << 40)) >> 32` -> `b0`).
            if let Some((sh_c, src_bits)) = const_int_of(func, b)
                && let Ok(sh) = u32::try_from(sh_c)
                && sh > 0
                && sh + u32::from(dst_w) <= u32::from(src_bits)
            {
                let ext_mask = dst_mask << sh;
                let mut cur = a;
                for _ in 0..4 {
                    let Some(cdef) = defining_inst(func, cur) else {
                        break;
                    };
                    let cops = func.inst_raw_operands(&cdef);
                    if cops.len() < 2 {
                        break;
                    }
                    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                    match cdef.op {
                        Opcode::Shl => {
                            if const_int_of(func, cr).is_some_and(|(k, _)| k == u128::from(sh)) {
                                return Some(simplify_trunc_target(func, cl, res_ty, dst_w));
                            }
                            break;
                        }
                        Opcode::Or | Opcode::Xor => {
                            let (rz, _) = kb.get(func, cr, ext_mask);
                            if (rz & ext_mask) == ext_mask {
                                cur = cl;
                                continue;
                            }
                            let (lz, _) = kb.get(func, cl, ext_mask);
                            if (lz & ext_mask) == ext_mask {
                                cur = cr;
                                continue;
                            }
                            break;
                        }
                        Opcode::And => {
                            let (_, ro) = kb.get(func, cr, ext_mask);
                            if (ro & ext_mask) == ext_mask {
                                cur = cl;
                                continue;
                            }
                            let (_, lo) = kb.get(func, cl, ext_mask);
                            if (lo & ext_mask) == ext_mask {
                                cur = cr;
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
        }
        _ => {}
    }
    None
}

/// Widens `i8` unsigned range checks `ICmp(Ule|Ult|Ugt|Uge, Sub(b: i8, C), K)` (or
/// `Add(b, -C)`) to `i32` whenever `C > 0` and `C + K_inclusive <= 255`, eliminating
/// redundant `and w, w, #0xff` masks on AArch64/x86-64. Also rewrites `ZExt(d -> i32|i64)`
/// users strictly dominated by the in-range branch edge (e.g. `parse_integer` / `parse_number`).
pub(super) fn widen_subword_range_checks(func: &mut Function) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return false;
    }

    // Fast O(I) scan: collect candidate `(icmp_bb, icmp_iid, d_val, sub_iid, b_val, sub_c, k, pred, swapped)`.
    struct Cand {
        icmp_bb: BlockId,
        icmp_iid: InstId,
        d_val: ValueId,
        sub_iid: InstId,
        b_val: ValueId,
        sub_c: u128,
        k_val: u128,
        pred: ICmpPred,
        in_range_on_true: bool,
    }

    let mut cands: Vec<Cand> = Vec::new();
    for bi in 0..n_blocks {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp {
                continue;
            }
            let Some(raw_pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if func.value_type(lhs) != Some(TypeId::I8) {
                continue;
            }
            let (d_val, k, pred) = if let Some((kc, _)) = const_int_of(func, rhs) {
                (lhs, kc & 0xff, raw_pred)
            } else if let Some((kc, _)) = const_int_of(func, lhs) {
                let flipped = match raw_pred {
                    ICmpPred::Ult => ICmpPred::Ugt,
                    ICmpPred::Ule => ICmpPred::Uge,
                    ICmpPred::Ugt => ICmpPred::Ult,
                    ICmpPred::Uge => ICmpPred::Ule,
                    _ => continue,
                };
                (rhs, kc & 0xff, flipped)
            } else {
                continue;
            };
            let (k_inc, in_range_on_true) = match pred {
                ICmpPred::Ule => (k, true),
                ICmpPred::Ult if k > 0 => (k - 1, true),
                ICmpPred::Ugt => (k, false),
                ICmpPred::Uge if k > 0 => (k - 1, false),
                _ => continue,
            };
            let Some(d_meta) = func.value_meta(d_val) else {
                continue;
            };
            if d_meta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let sub_iid = InstId::new(d_meta.def);
            if sub_iid.index() >= func.insts.len()
                || func.inst_links[sub_iid.index()].block != bb
            {
                continue;
            }
            let sinst = func.insts[sub_iid.index()];
            let sops = func.inst_raw_operands(&sinst);
            if sops.len() < 2 {
                continue;
            }
            let (sl, sr) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
            let (b_val, sub_c) = match sinst.op {
                Opcode::Sub => {
                    let Some((c, _)) = const_int_of(func, sr) else {
                        continue;
                    };
                    (sl, c & 0xff)
                }
                Opcode::Add => {
                    if let Some((c, _)) = const_int_of(func, sr) {
                        (sl, (256 - (c & 0xff)) & 0xff)
                    } else if let Some((c, _)) = const_int_of(func, sl) {
                        (sr, (256 - (c & 0xff)) & 0xff)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            if sub_c == 0 || sub_c + k_inc > 255 {
                continue;
            }
            cands.push(Cand {
                icmp_bb: bb,
                icmp_iid: iid,
                d_val,
                sub_iid,
                b_val,
                sub_c,
                k_val: k,
                pred,
                in_range_on_true,
            });
        }
    }
    if cands.is_empty() {
        return false;
    }

    // Single O(I) linear scan to build use-lists ONLY for candidate `d_val`s (avoids O(C*I)).
    let mut cand_uses: rustc_hash::FxHashMap<ValueId, Vec<(BlockId, InstId)>> =
        rustc_hash::FxHashMap::default();
    for c in &cands {
        cand_uses.entry(c.d_val).or_default();
    }
    for bi in 0..n_blocks {
        let ubb = BlockId::from_usize(bi);
        for uiid in func.block_insts(ubb) {
            let uinst = func.insts[uiid.index()];
            for_each_inst_value_use(func, &uinst, |v| {
                if let Some(list) = cand_uses.get_mut(&v)
                    && list.last().copied() != Some((ubb, uiid))
                {
                    list.push((ubb, uiid));
                }
            });
        }
    }

    // Lazily build predecessor lists only if a candidate has extra `ZExt` uses or branch dom.
    let mut preds_cache: Option<Vec<Vec<BlockId>>> = None;
    let mut changed = false;

    for c in cands {
        if !func.inst_links[c.icmp_iid.index()].block.is_valid()
            || !func.inst_links[c.sub_iid.index()].block.is_valid()
        {
            continue;
        }
        let mut zext_users: Vec<(BlockId, InstId, TypeId)> = Vec::new();
        let mut unsupported_use = false;
        if let Some(uses) = cand_uses.get(&c.d_val) {
            for &(ubb, uiid) in uses {
                if !func.inst_links[uiid.index()].block.is_valid() || uiid == c.icmp_iid {
                    continue;
                }
                let uinst = func.insts[uiid.index()];
                if uinst.op == Opcode::ZExt
                    && uinst.result.is_valid()
                    && let Some(dst_ty) = func.value_type(uinst.result)
                    && matches!(dst_ty, TypeId::I32 | TypeId::I64)
                {
                    zext_users.push((ubb, uiid, dst_ty));
                } else {
                    unsupported_use = true;
                    break;
                }
            }
        }
        if unsupported_use {
            continue;
        }

        // Compute `dom_set` strictly dominated by the in-range branch edge of `c.icmp_iid`
        // when `c.icmp_iid` drives a non-degenerate `Branch` (used both to validate `zext_users`
        // and to fold duplicate in-range `Sub(b, sub_c)` + `ZExt` pairs such as `parse_integer`).
        let mut dom_set_opt: Option<Vec<bool>> = None;
        let icmp_res = func.insts[c.icmp_iid.index()].result;
        let last = func.blocks[c.icmp_bb.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
            let bops = func.inst_raw_operands(&func.insts[last.index()]);
            if bops.len() >= 3 && ValueId::new(bops[0]) == icmp_res {
                let then_bb = BlockId::new(bops[1]);
                let else_bb = BlockId::new(bops[2]);
                if then_bb != else_bb {
                    let (in_bb, out_bb) = if c.in_range_on_true {
                        (then_bb, else_bb)
                    } else {
                        (else_bb, then_bb)
                    };
                    let preds = preds_cache.get_or_insert_with(|| {
                        let mut p = vec![Vec::new(); n_blocks];
                        for pbi in 0..n_blocks {
                            let pbb = BlockId::from_usize(pbi);
                            let plast = func.blocks[pbi].last_inst;
                            if plast.is_valid() {
                                for s in func.terminator_succs(&func.insts[plast.index()]) {
                                    if s.index() < n_blocks && !p[s.index()].contains(&pbb) {
                                        p[s.index()].push(pbb);
                                    }
                                }
                            }
                        }
                        p
                    });
                    if preds[in_bb.index()].as_slice() == [c.icmp_bb] {
                        let mut dom_set = vec![false; n_blocks];
                        dom_set[in_bb.index()] = true;
                        for _ in 0..4 {
                            let mut grew = false;
                            for ubi in 0..n_blocks {
                                let ubb = BlockId::from_usize(ubi);
                                if dom_set[ubi]
                                    || ubb == c.icmp_bb
                                    || ubb == out_bb
                                    || preds[ubi].is_empty()
                                {
                                    continue;
                                }
                                if preds[ubi].iter().all(|&pr| dom_set[pr.index()]) {
                                    dom_set[ubi] = true;
                                    grew = true;
                                }
                            }
                            if !grew {
                                break;
                            }
                        }
                        dom_set_opt = Some(dom_set);
                    }
                }
            }
        }

        if !zext_users.is_empty() {
            let Some(dom_set) = dom_set_opt.as_ref() else {
                continue;
            };
            let mut zexts_ok = true;
            for &(zbb, ziid, _) in &zext_users {
                if dom_set[zbb.index()] {
                    continue;
                }
                if zbb == c.icmp_bb {
                    let zres = func.insts[ziid.index()].result;
                    let mut all_in_dom = true;
                    'zscan: for ubi in 0..n_blocks {
                        for uiid in func.block_insts(BlockId::from_usize(ubi)) {
                            let uinst = func.insts[uiid.index()];
                            if uinst.op == Opcode::Phi {
                                let pops = func.inst_raw_operands(&uinst);
                                let mut i = 0;
                                while i + 1 < pops.len() {
                                    if ValueId::new(pops[i + 1]) == zres
                                        && !dom_set[BlockId::new(pops[i]).index()]
                                    {
                                        all_in_dom = false;
                                        break 'zscan;
                                    }
                                    i += 2;
                                }
                            } else {
                                let mut uses_z = false;
                                for_each_inst_value_use(func, &uinst, |v| {
                                    if v == zres {
                                        uses_z = true;
                                    }
                                });
                                if uses_z && !dom_set[ubi] {
                                    all_in_dom = false;
                                    break 'zscan;
                                }
                            }
                        }
                    }
                    if all_in_dom {
                        continue;
                    }
                }
                zexts_ok = false;
                break;
            }
            if !zexts_ok {
                continue;
            }
        }

        // Also discover duplicate `Sub(b, sub_c)` -> `ZExt` inside `dom_set` (e.g.
        // `parse_integer`'s second `b - b'0'` after `<= 9`) BEFORE mutating so we only widen
        // when the shifted byte actually has a widened consumer (avoiding de-vectorizing
        // `i8` byte-range reductions such as `wz_digits` before `ByteReductionsPass`).
        let mut dup_zexts: Vec<(InstId, TypeId)> = Vec::new();
        if let Some(dom_set) = dom_set_opt.as_ref() {
            for (ubi, &is_dom) in dom_set.iter().enumerate() {
                if !is_dom {
                    continue;
                }
                for ziid in func.block_insts(BlockId::from_usize(ubi)) {
                    let zinst = func.insts[ziid.index()];
                    if zinst.op != Opcode::ZExt || !zinst.result.is_valid() {
                        continue;
                    }
                    let Some(dst_ty) = func.value_type(zinst.result) else {
                        continue;
                    };
                    if !matches!(dst_ty, TypeId::I32 | TypeId::I64) {
                        continue;
                    }
                    let Some(&src_raw) = func.inst_raw_operands(&zinst).first() else {
                        continue;
                    };
                    let src_v = ValueId::new(src_raw);
                    if func.value_type(src_v) != Some(TypeId::I8) {
                        continue;
                    }
                    let Some(sdef) = defining_inst(func, src_v) else {
                        continue;
                    };
                    let sops = func.inst_raw_operands(&sdef);
                    if sops.len() < 2 {
                        continue;
                    }
                    let (sl, sr) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                    let matches_dup = match sdef.op {
                        Opcode::Sub => {
                            sl == c.b_val
                                && const_int_of(func, sr).is_some_and(|(x, _)| (x & 0xff) == c.sub_c)
                        }
                        Opcode::Add => {
                            (sl == c.b_val
                                && const_int_of(func, sr)
                                    .is_some_and(|(x, _)| ((256 - (x & 0xff)) & 0xff) == c.sub_c))
                                || (sr == c.b_val
                                    && const_int_of(func, sl).is_some_and(|(x, _)| {
                                        ((256 - (x & 0xff)) & 0xff) == c.sub_c
                                    }))
                        }
                        _ => false,
                    };
                    if matches_dup {
                        dup_zexts.push((ziid, dst_ty));
                    }
                }
            }
        }
        if zext_users.is_empty() && dup_zexts.is_empty() {
            continue;
        }

        // Insert `b32 = zext.i32(b)`, `c32 = const(sub_c)`, `d32 = sub.i32(b32, c32)`, `k32 = const(k)`
        // right before `c.sub_iid` so `d32` dominates both `c.icmp_iid` and `dom_set`.
        let b32_est = func.insts.len() as u32;
        let b32 = func.alloc_value(b32_est, TypeId::I32, ValueFlags::NONE);
        let (z_os, z_ol) = func.push_operands(&[c.b_val.raw()]);
        let b32_iid = func.insert_inst_before(
            c.sub_iid,
            Inst {
                op: Opcode::ZExt,
                flags: InstFlags::NONE,
                result: b32,
                ops_start: z_os,
                ops_len: z_ol,
                aux: 0,
            },
        );
        func.values[b32.index()].def = b32_iid.raw();

        let c32 = insert_const_int_before(func, c.sub_iid, TypeId::I32, c.sub_c);
        let d32_est = func.insts.len() as u32;
        let d32 = func.alloc_value(d32_est, TypeId::I32, ValueFlags::NONE);
        let (s_os, s_ol) = func.push_operands(&[b32.raw(), c32.raw()]);
        let d32_iid = func.insert_inst_before(
            c.sub_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                result: d32,
                ops_start: s_os,
                ops_len: s_ol,
                aux: 0,
            },
        );
        func.values[d32.index()].def = d32_iid.raw();

        let k32 = insert_const_int_before(func, c.icmp_iid, TypeId::I32, c.k_val);
        let (cmp_os, cmp_ol) = func.push_operands(&[d32.raw(), k32.raw()]);
        let cmp_slot = &mut func.insts[c.icmp_iid.index()];
        cmp_slot.ops_start = cmp_os;
        cmp_slot.ops_len = cmp_ol;
        cmp_slot.aux = c.pred as u16;

        for (_, ziid, dst_ty) in zext_users {
            if dst_ty == TypeId::I32 {
                let old_z = func.insts[ziid.index()].result;
                crate::passes::util::replace_all_uses_with(func, old_z, d32);
                crate::passes::util::unlink_inst_clean(func, ziid);
            } else {
                let (nos, nol) = func.push_operands(&[d32.raw()]);
                func.insts[ziid.index()].ops_start = nos;
                func.insts[ziid.index()].ops_len = nol;
            }
        }
        for (ziid, dst_ty) in dup_zexts {
            if dst_ty == TypeId::I32 {
                let old_z = func.insts[ziid.index()].result;
                crate::passes::util::replace_all_uses_with(func, old_z, d32);
                crate::passes::util::unlink_inst_clean(func, ziid);
            } else {
                let (nos, nol) = func.push_operands(&[d32.raw()]);
                func.insts[ziid.index()].ops_start = nos;
                func.insts[ziid.index()].ops_len = nol;
            }
        }
        crate::passes::util::unlink_inst_clean(func, c.sub_iid);
        changed = true;
    }

    changed
}

/// Folds `Bitcast(Load(p, F64/F32), I64/I32)` into a direct integer `Load(p, I64/I32)`
/// whenever either:
/// - every non-cold use of the float load is an integer `Bitcast`, or
/// - an integer `Bitcast` lives in the load's own block and every non-`Bitcast` float use
///   lives in another block (`ubb != load_bb`, e.g. union payload loads such as
///   `serde_json::de::ParserNumber` where `load_bb` bitcasts to `I64` for `U64`/`I64`
///   arms while `F64` is only used in a separate float arm).
///
/// Remaining float uses receive a single per-block `Bitcast(int_load -> float_ty)` right
/// before the first float use in that block.
pub(super) fn fold_float_load_int_bitcasts(func: &mut Function) -> bool {
    let mut store_rewrites: Vec<(usize, u32)> = Vec::new();
    let mut cands: Vec<(BlockId, InstId, ValueId, TypeId, TypeId)> = Vec::new();
    let mut has_int_bitcast = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Store
                && !inst.flags.contains(InstFlags::VOLATILE)
                && inst.ops_len >= 2
            {
                let val_idx = inst.ops_start as usize + 1;
                let stored = ValueId::new(func.operand_pool[val_idx]);
                if let Some(fp_ty @ (TypeId::F32 | TypeId::F64)) = func.value_type(stored)
                    && let Some(def) = defining_inst(func, stored)
                    && def.op == Opcode::Bitcast
                    && def.ops_len >= 1
                {
                    let src = ValueId::new(func.operand_pool[def.ops_start as usize]);
                    let expected_int = if fp_ty == TypeId::F64 { TypeId::I64 } else { TypeId::I32 };
                    if func.value_type(src) == Some(expected_int) {
                        store_rewrites.push((val_idx, src.raw()));
                    }
                }
                continue;
            }
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE) {
                match func.value_type(inst.result) {
                    Some(TypeId::F64) => cands.push((bb, iid, inst.result, TypeId::F64, TypeId::I64)),
                    Some(TypeId::F32) => cands.push((bb, iid, inst.result, TypeId::F32, TypeId::I32)),
                    _ => {}
                }
            } else if inst.op == Opcode::Bitcast
                && matches!(func.value_type(inst.result), Some(TypeId::I64 | TypeId::I32))
            {
                has_int_bitcast = true;
            }
        }
    }
    let store_changed = !store_rewrites.is_empty();
    for (val_idx, raw) in store_rewrites {
        func.operand_pool[val_idx] = raw;
    }
    if cands.is_empty() || !has_int_bitcast {
        return store_changed;
    }

    let mut cand_map: rustc_hash::FxHashMap<ValueId, usize> = rustc_hash::FxHashMap::default();
    for (idx, &(_, _, v, _, _)) in cands.iter().enumerate() {
        cand_map.insert(v, idx);
    }
    let mut uses_per_cand: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); cands.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |v| {
                if let Some(&ci) = cand_map.get(&v) {
                    let list = &mut uses_per_cand[ci];
                    if list.last().copied() != Some((bb, iid)) {
                        list.push((bb, iid));
                    }
                }
            });
        }
    }

    let mut changed = false;
    for (ci, &(load_bb, _load_iid, load_val, float_ty, int_ty)) in cands.iter().enumerate() {
        let uses = &uses_per_cand[ci];
        if uses.is_empty() {
            continue;
        }
        let mut bitcasts: Vec<InstId> = Vec::new();
        let mut float_uses: Vec<(BlockId, InstId)> = Vec::new();
        let mut has_hot_bitcast = false;
        let mut has_same_block_bitcast = false;
        let mut has_non_cold_float_use = false;
        let mut ok = true;
        for &(ubb, uiid) in uses {
            let uinst = func.insts[uiid.index()];
            if uinst.op == Opcode::Bitcast
                && uinst.result.is_valid()
                && func.value_type(uinst.result) == Some(int_ty)
            {
                bitcasts.push(uiid);
                if !func.blocks[ubb.index()].cold {
                    has_hot_bitcast = true;
                }
                if ubb == load_bb {
                    has_same_block_bitcast = true;
                }
            } else if uinst.op != Opcode::Phi
                && !uinst.op.is_eh_pad()
                && (func.blocks[ubb.index()].cold || ubb != load_bb)
            {
                if !func.blocks[ubb.index()].cold {
                    has_non_cold_float_use = true;
                }
                float_uses.push((ubb, uiid));
            } else {
                ok = false;
                break;
            }
        }
        if !ok
            || bitcasts.is_empty()
            || (!float_uses.is_empty() && !has_hot_bitcast)
            || (has_non_cold_float_use && !has_same_block_bitcast)
        {
            continue;
        }

        // Flip load result type in place to `int_ty` and materialize one local float bitcast
        // per distinct block that still needs the float view.
        func.values[load_val.index()].ty = int_ty;
        func.value_ranges.retain(|&(v, _)| v != load_val);
        let mut block_fval: rustc_hash::FxHashMap<BlockId, ValueId> =
            rustc_hash::FxHashMap::default();
        for (ubb, uiid) in float_uses {
            let f_val = *block_fval.entry(ubb).or_insert_with(|| {
                let next_id = func.insts.len() as u32;
                let fv = func.alloc_value(next_id, float_ty, ValueFlags::NONE);
                let (ops_start, ops_len) = func.push_operands(&[load_val.raw()]);
                let bc_iid = func.insert_inst_before(
                    uiid,
                    Inst {
                        op: Opcode::Bitcast,
                        flags: InstFlags::NONE,
                        result: fv,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                func.values[fv.index()].def = bc_iid.raw();
                fv
            });
            crate::passes::util::replace_use_in_inst(func, uiid, load_val, f_val);
        }
        for biid in bitcasts {
            let b_val = func.insts[biid.index()].result;
            crate::passes::util::replace_all_uses_with(func, b_val, load_val);
            crate::passes::util::unlink_inst_clean(func, biid);
        }
        changed = true;
    }

    changed || store_changed
}

/// Folds `ICmp` against `Popcnt(x)`, `Ctz(x)`, or `Clz(x)` (peeling value-preserving `ZExt`)
/// into direct comparisons on `x` (e.g. `Popcnt(x) == 0 -> x == 0`, `Ctz(x) <u W -> x != 0`,
/// `Clz(x) == 0 -> x <s 0`). Eliminates expensive SWAR popcnt and `bsf; cmove` chains on
/// baseline x86-64 (such as `regex_automata::onepass::DFA::search_imp`).
pub(super) fn try_fold_icmp_bitcount(
    func: &Function,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    bits: u8,
    mask: u128,
) -> Option<Action> {
    let swap_pred = |p: ICmpPred| match p {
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
    };
    let (lhs_raw, c, norm_pred) = if let Some((cv, _)) = const_int_of(func, b) {
        (a, cv & mask, pred)
    } else if let Some((cv, _)) = const_int_of(func, a) {
        (b, cv & mask, swap_pred(pred))
    } else {
        return None;
    };

    // Peel value-preserving `ZExt` (e.g. `ZExt(Popcnt(x: I32), I64) == 0`).
    let mut cur = lhs_raw;
    for _ in 0..2 {
        let def = defining_inst(func, cur)?;
        if def.op == Opcode::ZExt
            && let Some(&inner) = func.inst_raw_operands(&def).first()
        {
            cur = ValueId::new(inner);
        } else {
            break;
        }
    }
    let def = defining_inst(func, cur)?;
    if !matches!(def.op, Opcode::Popcnt | Opcode::Ctz | Opcode::Clz) {
        return None;
    }
    let &x_raw = func.inst_raw_operands(&def).first()?;
    let x = ValueId::new(x_raw);
    let x_ty = func.value_type(x)?;
    let w = x_ty.int_bits()?;
    if w < 8 || u128::from(w) > mask {
        return None;
    }
    let x_mask = mask_bits(u128::MAX, w);
    let w_u128 = u128::from(w);
    // Signed predicates require the entire result range `0..=w` to be non-negative in `bits`.
    let signed_safe = bits >= 2 && w_u128 < (1u128 << (bits - 1));
    let is_zero_eq = matches!(norm_pred, ICmpPred::Eq | ICmpPred::Ule) && c == 0
        || (norm_pred == ICmpPred::Ult && c == 1)
        || (signed_safe && ((norm_pred == ICmpPred::Sle && c == 0) || (norm_pred == ICmpPred::Slt && c == 1)));
    let is_zero_ne = matches!(norm_pred, ICmpPred::Ne | ICmpPred::Ugt) && c == 0
        || (norm_pred == ICmpPred::Uge && c == 1)
        || (signed_safe && ((norm_pred == ICmpPred::Sgt && c == 0) || (norm_pred == ICmpPred::Sge && c == 1)));
    let is_w_eq = matches!(norm_pred, ICmpPred::Eq | ICmpPred::Uge) && c == w_u128
        || (signed_safe && norm_pred == ICmpPred::Sge && c == w_u128);
    let is_w_ne = matches!(norm_pred, ICmpPred::Ne | ICmpPred::Ult) && c == w_u128
        || (signed_safe && norm_pred == ICmpPred::Slt && c == w_u128);

    match def.op {
        Opcode::Popcnt => {
            if is_zero_eq {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Eq, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_zero_ne {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Ne, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_w_eq {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Eq, lhs: x, rhs_const: x_mask, op_ty: x_ty })
            } else if is_w_ne {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Ne, lhs: x, rhs_const: x_mask, op_ty: x_ty })
            } else {
                None
            }
        }
        Opcode::Ctz => {
            if is_w_eq {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Eq, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_w_ne {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Ne, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else {
                None
            }
        }
        Opcode::Clz => {
            if is_w_eq {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Eq, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_w_ne {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Ne, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_zero_eq {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Slt, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else if is_zero_ne {
                Some(Action::RewriteICmpConst { pred: ICmpPred::Sge, lhs: x, rhs_const: 0, op_ty: x_ty })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Folds `x - (x & -x)` (and `x - (-x & x)`) as well as `x & !(1 << ctz(x))` into
/// `x & (x - 1)` for 32/64-bit integers. Bit-exact for all two's-complement values including
/// `0` and `INT_MIN`; enables single-instruction BMI1 `blsr` on x86-64-v3 and 2-cycle
/// `lea -1 + and` on baseline SSE2 / AArch64 while letting `Neg`/`Shl`/`Not`/`Ctz` DCE.
pub(super) fn fold_sub_lowbit_to_blsr(func: &mut Function) -> bool {
    let mut hits: Vec<(InstId, ValueId, TypeId, u8)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Sub | Opcode::And) || inst.result.is_invalid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            if !matches!(ty, TypeId::I32 | TypeId::I64) {
                continue;
            }
            let bits = ty.int_bits().unwrap_or(64);
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            if inst.op == Opcode::And {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let mask = mask_bits(u128::MAX, bits);
                let match_not_shl_ctz = |x: ValueId, other: ValueId| -> bool {
                    let Some(ni) = defining_inst(func, other) else { return false };
                    let nops = func.inst_raw_operands(&ni);
                    let shl_v = match ni.op {
                        Opcode::Not if !nops.is_empty() => ValueId::new(nops[0]),
                        Opcode::Xor if nops.len() >= 2 => {
                            let (u0, u1) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
                            if const_int_of(func, u1).is_some_and(|(c, _)| (c & mask) == mask) {
                                u0
                            } else if const_int_of(func, u0).is_some_and(|(c, _)| (c & mask) == mask) {
                                u1
                            } else {
                                return false;
                            }
                        }
                        _ => return false,
                    };
                    let Some(si) = defining_inst(func, shl_v) else { return false };
                    if si.op != Opcode::Shl { return false; }
                    let sops = func.inst_raw_operands(&si);
                    if sops.len() < 2 || const_int_of(func, ValueId::new(sops[0])).map(|(c, _)| c & mask) != Some(1) {
                        return false;
                    }
                    let peel_ctz_cast = |mut v: ValueId| -> ValueId {
                        let req = u128::from(bits - 1);
                        for _ in 0..3 {
                            let Some(ci) = defining_inst(func, v) else { break };
                            let cops = func.inst_raw_operands(&ci);
                            match ci.op {
                                Opcode::ZExt if !cops.is_empty() => v = ValueId::new(cops[0]),
                                Opcode::Trunc
                                    if !cops.is_empty()
                                        && func.value_type(v).and_then(TypeId::int_bits).unwrap_or(0) >= 8 =>
                                {
                                    v = ValueId::new(cops[0]);
                                }
                                Opcode::And if cops.len() >= 2 => {
                                    let (u0, u1) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                    if const_int_of(func, u1).is_some_and(|(c, _)| (c & req) == req) {
                                        v = u0;
                                    } else if const_int_of(func, u0).is_some_and(|(c, _)| (c & req) == req) {
                                        v = u1;
                                    } else {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                        v
                    };
                    let is_direct_ctz = |cand: ValueId, target: ValueId| -> bool {
                        let c = peel_ctz_cast(cand);
                        defining_inst(func, c).is_some_and(|ci| {
                            ci.op == Opcode::Ctz && func.inst_raw_operands(&ci).first().copied() == Some(target.raw())
                        })
                    };
                    let sh = peel_ctz_cast(ValueId::new(sops[1]));
                    if is_direct_ctz(sh, x) {
                        return true;
                    }
                    // Parallel loop-carried `Phi`s: `x = phi[(p, x_i)]`, `sh = phi[(p, ctz(x_i))]`
                    // in the same block (e.g. `regex-automata::onepass` `apply_slots` loop).
                    if let (Some(sh_def), Some(x_def)) = (defining_inst(func, sh), defining_inst(func, x))
                        && sh_def.op == Opcode::Phi
                        && x_def.op == Opcode::Phi
                    {
                        let sh_iid = InstId::new(func.values[sh.index()].def);
                        let x_iid = InstId::new(func.values[x.index()].def);
                        if func.inst_links[sh_iid.index()].block == func.inst_links[x_iid.index()].block {
                            let sh_inc = func.phi_incomings(&sh_def);
                            let x_inc = func.phi_incomings(&x_def);
                            if sh_inc.len() >= 2
                                && sh_inc.len() == x_inc.len()
                                && sh_inc.iter().all(|&(pred, sh_in)| {
                                    x_inc
                                        .iter()
                                        .find(|&&(xp, _)| xp == pred)
                                        .is_some_and(|&(_, x_in)| is_direct_ctz(sh_in, x_in))
                                })
                            {
                                return true;
                            }
                        }
                    }
                    false
                };
                if match_not_shl_ctz(a, b) {
                    hits.push((iid, a, ty, bits));
                } else if match_not_shl_ctz(b, a) {
                    hits.push((iid, b, ty, bits));
                }
                continue;
            }
            let x = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let Some(and_inst) = defining_inst(func, rhs) else {
                continue;
            };
            if and_inst.op != Opcode::And {
                continue;
            }
            let aops = func.inst_raw_operands(&and_inst);
            if aops.len() < 2 {
                continue;
            }
            let (a0, a1) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let neg_cand = if a0 == x {
                a1
            } else if a1 == x {
                a0
            } else {
                continue;
            };
            let Some(n_inst) = defining_inst(func, neg_cand) else {
                continue;
            };
            let nops = func.inst_raw_operands(&n_inst);
            let is_neg_x = (n_inst.op == Opcode::Neg
                && !nops.is_empty()
                && ValueId::new(nops[0]) == x)
                || (n_inst.op == Opcode::Sub
                    && nops.len() >= 2
                    && const_int_of(func, ValueId::new(nops[0])).is_some_and(|(c, _)| c == 0)
                    && ValueId::new(nops[1]) == x);
            if is_neg_x {
                hits.push((iid, x, ty, bits));
            }
        }
    }
    let mut changed = !hits.is_empty();
    for (sub_iid, x, ty, bits) in hits {
        let neg_one = insert_const_int_before(func, sub_iid, ty, mask_bits(u128::MAX, bits));
        let (a_start, a_len) = func.push_operands(&[x.raw(), neg_one.raw()]);
        let dec_v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        let dec_iid = func.insert_inst_before(
            sub_iid,
            Inst {
                op: Opcode::Add,
                flags: InstFlags::NONE,
                result: dec_v,
                ops_start: a_start,
                ops_len: a_len,
                aux: 0,
            },
        );
        func.values[dec_v.index()].def = dec_iid.raw();
        let (s_start, s_len) = func.push_operands(&[x.raw(), dec_v.raw()]);
        let sub_slot = &mut func.insts[sub_iid.index()];
        sub_slot.op = Opcode::And;
        sub_slot.flags = InstFlags::NONE;
        sub_slot.ops_start = s_start;
        sub_slot.ops_len = s_len;
    }
    if fold_trunc_lshr_and_mask(func) {
        changed = true;
    }
    changed
}

/// Folds `Trunc(LShr(And(x, C), k), DstTy)` -> `Trunc(LShr(x, k), DstTy)` whenever
/// `((C >> k) & dst_mask) == dst_mask`, eliminating dead high-bit masks (such as
/// `((trans & 0x3FF_FFFF_FFFF) >> 10) as u32` in `regex-automata::onepass::DFA::search_imp`).
fn fold_trunc_lshr_and_mask(func: &mut Function) -> bool {
    let mut hits: Vec<(InstId, ValueId, TypeId, u128)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Trunc || !inst.result.is_valid() {
                continue;
            }
            let Some(dst_ty) = func.value_type(inst.result) else {
                continue;
            };
            let Some(dst_w) = dst_ty.int_bits() else {
                continue;
            };
            let Some(&src_raw) = func.inst_raw_operands(&inst).first() else {
                continue;
            };
            let src = ValueId::new(src_raw);
            let Some(src_ty) = func.value_type(src) else {
                continue;
            };
            let Some(src_w) = src_ty.int_bits() else {
                continue;
            };
            if src_w <= dst_w {
                continue;
            }
            let Some(sh_inst) = defining_inst(func, src) else {
                continue;
            };
            if sh_inst.op != Opcode::LShr {
                continue;
            }
            let shops = func.inst_raw_operands(&sh_inst);
            if shops.len() < 2 {
                continue;
            }
            let Some((k, _)) = const_int_of(func, ValueId::new(shops[1])) else {
                continue;
            };
            if k >= u128::from(src_w) {
                continue;
            }
            let and_v = ValueId::new(shops[0]);
            let Some(and_inst) = defining_inst(func, and_v) else {
                continue;
            };
            if and_inst.op != Opcode::And {
                continue;
            }
            let aops = func.inst_raw_operands(&and_inst);
            if aops.len() < 2 {
                continue;
            }
            let (a0, a1) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let (x, c_val) = if let Some((c, _)) = const_int_of(func, a1) {
                (a0, c)
            } else if let Some((c, _)) = const_int_of(func, a0) {
                (a1, c)
            } else {
                continue;
            };
            let src_mask = mask_bits(u128::MAX, src_w);
            let dst_mask = mask_bits(u128::MAX, dst_w);
            if (((c_val & src_mask) >> (k as u32)) & dst_mask) == dst_mask {
                hits.push((iid, x, src_ty, k));
            }
        }
    }
    if hits.is_empty() {
        return false;
    }
    for (trunc_iid, x, src_ty, k) in hits {
        let kc = insert_const_int_before(func, trunc_iid, src_ty, k);
        let (os, ol) = func.push_operands(&[x.raw(), kc.raw()]);
        let sh_v = func.alloc_value(func.insts.len() as u32, src_ty, ValueFlags::NONE);
        let sh_iid = func.insert_inst_before(
            trunc_iid,
            Inst {
                op: Opcode::LShr,
                flags: InstFlags::NONE,
                result: sh_v,
                ops_start: os,
                ops_len: ol,
                aux: 0,
            },
        );
        func.values[sh_v.index()].def = sh_iid.raw();
        let (ts, tl) = func.push_operands(&[sh_v.raw()]);
        let tslot = &mut func.insts[trunc_iid.index()];
        tslot.ops_start = ts;
        tslot.ops_len = tl;
    }
    true
}

/// Folds 128-bit single-bit membership tests into a 64-bit half-word select + shift test:
/// - `ICmp(Eq|Ne, And(mask: I128, Shl(1, cnt)), 0)`
/// - `ICmp(Eq|Ne, And(LShr(mask: I128, cnt), 1), 0)`
///
/// Rewrites to `word = Select((c64 & 64) != 0, hi64(mask), lo64(mask))` followed by
/// `ICmp(Eq|Ne, And(LShr(word, c64 & 63), 1), 0)`.
///
/// Sound for all inputs: `Shl`/`LShr` on `I128` return poison for `cnt >= 128`, and for
/// `0 <= cnt < 128` selecting `hi64`/`lo64` via bit 6 and indexing by `cnt & 63` computes
/// the identical bit without `shld`+`shl`+2x`cmov`+2x`and`+2x`xor`+`or` (`AsciiDenyList::contains`
/// in `idna`/`url`, lowering directly to `test c, 64; cmovne; bt` on x86-64).
pub(super) fn fold_i128_bit_test(func: &mut Function) -> bool {
    let mut raw_hits: Vec<(InstId, ValueId, ICmpPred, ValueId, ValueId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp {
                continue;
            }
            let Some(pred @ (ICmpPred::Eq | ICmpPred::Ne)) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if func.value_type(l) != Some(TypeId::I128) {
                continue;
            }
            let and_v = if const_int_of(func, r).is_some_and(|(c, _)| c == 0) {
                l
            } else if const_int_of(func, l).is_some_and(|(c, _)| c == 0) {
                r
            } else {
                continue;
            };
            let Some(and_inst) = defining_inst(func, and_v) else {
                continue;
            };
            if and_inst.op != Opcode::And {
                continue;
            }
            let aops = func.inst_raw_operands(&and_inst);
            if aops.len() < 2 {
                continue;
            }
            let (a0, a1) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let match_shl_one = |v: ValueId| -> Option<ValueId> {
                let s = defining_inst(func, v)?;
                if s.op != Opcode::Shl {
                    return None;
                }
                let sops = func.inst_raw_operands(&s);
                if sops.len() >= 2
                    && const_int_of(func, ValueId::new(sops[0])).is_some_and(|(c, _)| c == 1)
                {
                    let cnt = ValueId::new(sops[1]);
                    if const_int_of(func, cnt).is_none() {
                        return Some(cnt);
                    }
                }
                None
            };
            let match_lshr = |v: ValueId| -> Option<(ValueId, ValueId)> {
                let s = defining_inst(func, v)?;
                if s.op != Opcode::LShr {
                    return None;
                }
                let sops = func.inst_raw_operands(&s);
                if sops.len() >= 2 {
                    let cnt = ValueId::new(sops[1]);
                    if const_int_of(func, cnt).is_none() {
                        return Some((ValueId::new(sops[0]), cnt));
                    }
                }
                None
            };
            if let Some(cnt) = match_shl_one(a1) {
                raw_hits.push((iid, and_v, pred, a0, cnt));
            } else if let Some(cnt) = match_shl_one(a0) {
                raw_hits.push((iid, and_v, pred, a1, cnt));
            } else if const_int_of(func, a1).is_some_and(|(c, _)| c == 1)
                && let Some((mask_v, cnt)) = match_lshr(a0)
            {
                raw_hits.push((iid, and_v, pred, mask_v, cnt));
            } else if const_int_of(func, a0).is_some_and(|(c, _)| c == 1)
                && let Some((mask_v, cnt)) = match_lshr(a1)
            {
                raw_hits.push((iid, and_v, pred, mask_v, cnt));
            }
        }
    }
    if raw_hits.is_empty() {
        return false;
    }
    let uses = crate::passes::util::value_use_counts(func);
    let hits: Vec<(InstId, ICmpPred, ValueId, ValueId)> = raw_hits
        .into_iter()
        .filter(|&(_, and_v, _, _, _)| uses.get(and_v.index()).copied().unwrap_or(0) == 1)
        .map(|(iid, _, pred, mask_v, cnt)| (iid, pred, mask_v, cnt))
        .collect();
    if hits.is_empty() {
        return false;
    }
    let emit_before = |f: &mut Function, at: InstId, op: Opcode, ty: TypeId, args: &[u32], aux: u16| -> ValueId {
        let (os, ol) = f.push_operands(args);
        let v = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
        let iid = f.insert_inst_before(
            at,
            Inst { op, flags: InstFlags::NONE, result: v, ops_start: os, ops_len: ol, aux },
        );
        f.values[v.index()].def = iid.raw();
        v
    };
    for (cmp_iid, pred, mask_v, cnt_v) in hits {
        let c64 = if let Some(zinst) = defining_inst(func, cnt_v)
            && zinst.op == Opcode::ZExt
            && let Some(&src_raw) = func.inst_raw_operands(&zinst).first()
        {
            let src = ValueId::new(src_raw);
            match func.value_type(src).and_then(|t| t.int_bits()) {
                Some(64) => src,
                Some(w) if w < 64 => emit_before(func, cmp_iid, Opcode::ZExt, TypeId::I64, &[src.raw()], 0),
                _ => emit_before(func, cmp_iid, Opcode::Trunc, TypeId::I64, &[cnt_v.raw()], 0),
            }
        } else {
            emit_before(func, cmp_iid, Opcode::Trunc, TypeId::I64, &[cnt_v.raw()], 0)
        };
        let (lo_word, hi_word) = if let Some((m, _)) = const_int_of(func, mask_v) {
            (
                insert_const_int_before(func, cmp_iid, TypeId::I64, u128::from(m as u64)),
                insert_const_int_before(func, cmp_iid, TypeId::I64, u128::from((m >> 64) as u64)),
            )
        } else {
            let lo = emit_before(func, cmp_iid, Opcode::Trunc, TypeId::I64, &[mask_v.raw()], 0);
            let k64_128 = insert_const_int_before(func, cmp_iid, TypeId::I128, 64);
            let hi128 = emit_before(func, cmp_iid, Opcode::LShr, TypeId::I128, &[mask_v.raw(), k64_128.raw()], 0);
            let hi = emit_before(func, cmp_iid, Opcode::Trunc, TypeId::I64, &[hi128.raw()], 0);
            (lo, hi)
        };
        let k64 = insert_const_int_before(func, cmp_iid, TypeId::I64, 64);
        let k63 = insert_const_int_before(func, cmp_iid, TypeId::I64, 63);
        let k1 = insert_const_int_before(func, cmp_iid, TypeId::I64, 1);
        let k0 = insert_const_int_before(func, cmp_iid, TypeId::I64, 0);
        let hi_bit = emit_before(func, cmp_iid, Opcode::And, TypeId::I64, &[c64.raw(), k64.raw()], 0);
        let is_hi = emit_before(func, cmp_iid, Opcode::ICmp, TypeId::I1, &[hi_bit.raw(), k0.raw()], ICmpPred::Ne as u16);
        let word = emit_before(func, cmp_iid, Opcode::Select, TypeId::I64, &[is_hi.raw(), hi_word.raw(), lo_word.raw()], 0);
        let sh = emit_before(func, cmp_iid, Opcode::And, TypeId::I64, &[c64.raw(), k63.raw()], 0);
        let shr = emit_before(func, cmp_iid, Opcode::LShr, TypeId::I64, &[word.raw(), sh.raw()], 0);
        let bit = emit_before(func, cmp_iid, Opcode::And, TypeId::I64, &[shr.raw(), k1.raw()], 0);
        let (os, ol) = func.push_operands(&[bit.raw(), k0.raw()]);
        let slot = &mut func.insts[cmp_iid.index()];
        slot.ops_start = os;
        slot.ops_len = ol;
        slot.aux = pred as u16;
    }
    true
}

/// Simplifies integer operations with `ConstUndef` operands by refining `undef` to `0`.
///
/// Rust enum/struct packing frequently widens undef padding bytes (`zext undef: i16 -> i64`,
/// shifts them into place, and masks/ORs them with live fields). Choosing `0` for `undef` is
/// a sound refinement (`0` is an allowed bit pattern of `undef`, and `0` also refines any
/// resulting `poison` / `UndefUse`) that collapses dead padding chains into constants.
pub(super) fn fold_const_undef(
    func: &Function,
    inst: &Inst,
    res_ty: TypeId,
    ops: &[u32],
) -> Option<Action> {
    if !res_ty.is_int() {
        return None;
    }
    let is_undef = |v: ValueId| defining_inst(func, v).is_some_and(|d| d.op == Opcode::ConstUndef);
    match inst.op {
        Opcode::ZExt | Opcode::SExt | Opcode::Trunc if !ops.is_empty() => {
            is_undef(ValueId::new(ops[0])).then_some(Action::ReplaceWithConst(res_ty, 0))
        }
        Opcode::Shl | Opcode::LShr | Opcode::AShr if ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            (is_undef(ValueId::new(ops[0]))
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c < u128::from(bits)))
            .then_some(Action::ReplaceWithConst(res_ty, 0))
        }
        Opcode::Or | Opcode::Xor | Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            match (is_undef(a), is_undef(b)) {
                (true, true) => Some(Action::ReplaceWithConst(res_ty, 0)),
                (true, false) => Some(Action::ReplaceWithValue(b)),
                (false, true) => Some(Action::ReplaceWithValue(a)),
                (false, false) => None,
            }
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if is_undef(b) {
                Some(if is_undef(a) {
                    Action::ReplaceWithConst(res_ty, 0)
                } else {
                    Action::ReplaceWithValue(a)
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "instcombine_pack_fold_tests.rs"]
mod tests;
