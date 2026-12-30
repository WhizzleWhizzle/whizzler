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
    _res_ty: TypeId,
    bits: u8,
    src: ValueId,
) -> Option<Action> {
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
    repack::identity(func, bits, a, b).map(Action::ReplaceWithValue)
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
fn concrete_count(f: &Function, v: ValueId, seen: &mut Vec<ValueId>) -> bool {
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
            let mut ok = true;
            let mut any = false;
            f.for_each_phi_incoming(&i, |_, arg| {
                any = true;
                ok = ok && concrete_count(f, arg, seen);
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
        .all(|&r| concrete_count(f, ValueId::new(r), seen))
}

pub(super) fn zero_shift(f: &Function, bits: u8, x: ValueId, count: ValueId) -> Option<Action> {
    (const_int_of(f, x) == Some((0, bits))
        && bounded_count(f, count, bits)
        && concrete_count(f, count, &mut Vec::new()))
    .then_some(Action::ReplaceWithValue(x))
}

/// Folds constant-amount `Shl`/`LShr`/`AShr` (`0 < sh < bits`) using `KnownBits`
/// and packed-integer shift patterns.
pub(super) fn try_fold_shift_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    op: Opcode,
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

    match op {
        Opcode::LShr => {
            // Fast path + general KnownBits: if all bits >= `sh` of `a` are known 0,
            // `LShr(a, sh)` is identically 0 (covers `LShr(ZExt(x: T_src -> T_dst), C)` for `C >= T_src`).
            let (az, _) = kb.get(func, a, mask);
            if (az & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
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
            let lo_mask = mask >> sh;
            let (az, _) = kb.get(func, a, mask);
            if (az & lo_mask) == lo_mask {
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

/// Folds `x - (x & -x)` (and `x - (-x & x)`, with either `Neg(x)` or `Sub(0, x)`) into
/// `x & (x - 1)` for 32/64-bit integers. Bit-exact for all two's-complement values including
/// `0` and `INT_MIN`; enables single-instruction BMI1 `blsr` on x86-64-v3 and 2-cycle
/// `lea -1 + and` on baseline SSE2 / AArch64 while letting `Neg(x)` and `And(x, -x)` DCE.
pub(super) fn fold_sub_lowbit_to_blsr(func: &mut Function) -> bool {
    let mut hits: Vec<(InstId, ValueId, TypeId, u8)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Sub || inst.result.is_invalid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            if !matches!(ty, TypeId::I32 | TypeId::I64) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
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
                hits.push((iid, x, ty, ty.int_bits().unwrap_or(64)));
            }
        }
    }
    if hits.is_empty() {
        return false;
    }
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
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, ModuleBuilder, Opcode,
        TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use crate::passes::{DseAdcePass, InstCombinePass};
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

    pub(super) fn run_ic_and_dce(func: &mut wz_ir::Function, target: TargetSpec) {
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let p1 = InstCombinePass.run(func, None, &cfg, &mut cache).unwrap();
        cache.invalidate(p1);
        let p2 = DseAdcePass.run(func, None, &cfg, &mut cache).unwrap();
        cache.invalidate(p2);
    }

    /// Exact packed `(i32, i32)`-in-`i64` extraction pattern from 2-output remainder loops:
    /// `zext(lo) -> lshr 32 -> trunc -> or(_, hi) -> zext -> shl 32 -> or(zext(lo), _) -> trunc`
    /// must simplify directly to `(lo, hi)` with zero shift/or/zext/trunc instructions left.
    #[test]
    fn packed_i32_pair_in_i64_folds_completely_to_direct_lo_and_hi() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "unpack_pair",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c32 = fb.const_int(TypeId::I64, 32);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let shifted0 = fb.binop(Opcode::LShr, InstFlags::NONE, lo64, c32);
            let zero32 = fb.cast(Opcode::Trunc, shifted0, TypeId::I32);
            let hi_or = fb.binop(Opcode::Or, InstFlags::NONE, zero32, hi);
            let hi64 = fb.cast(Opcode::ZExt, hi_or, TypeId::I64);
            let hi_shl = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_shl);
            let lo_out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
            let lo_sext = fb.cast(Opcode::SExt, lo_out, TypeId::I64);
            let hi_sext = fb.cast(Opcode::SExt, hi_or, TypeId::I64);
            fb.ret(&[lo_sext, hi_sext]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let live_ops: Vec<Opcode> = f
            .block_insts(wz_ir::BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(
            !live_ops.contains(&Opcode::LShr)
                && !live_ops.contains(&Opcode::Shl)
                && !live_ops.contains(&Opcode::Or)
                && !live_ops.contains(&Opcode::ZExt)
                && !live_ops.contains(&Opcode::Trunc),
            "expected all packing ops eliminated, got {live_ops:?}"
        );

        for (a, b) in [
            (0u32, 0u32),
            (1, 2),
            (u32::MAX, 0x8000_0000),
            (0x7fff_ffff, 0x1234_5678),
            (0xdead_beef, 0xcafe_babe),
        ] {
            let args = vec![
                InterpValue::int(u128::from(a), 32),
                InterpValue::int(u128::from(b), 32),
            ];
            let s_orig = Interpreter::new(&orig, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            let s_opt = Interpreter::new(&opt, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            assert_eq!(s_opt, s_orig, "mismatch for ({a:#x}, {b:#x})");
        }
    }

    /// Tests `LShr(ZExt)` boundary (folds when `C >= src_bits`, keeps when `C < src_bits`),
    /// `Trunc(LShr(Or(ZExt(lo), Shl(ZExt(hi), 32)), 32)) -> hi`,
    /// `LShr(Or(And(packed, HI_MASK), ZExt(lo)), 32) -> LShr(packed, 32)`,
    /// and negative cases where low bits are NOT known zero.
    #[test]
    fn shift_and_trunc_pack_folds_positive_and_negative_boundaries() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 1. `lshr(zext(x: i16 -> i64), 16) -> 0`, while `lshr(zext(x: i16 -> i64), 15)` must NOT fold to 0.
        let f_zext_lshr = mb.declare_function(
            "zext_lshr_boundary",
            vec![TypeId::I16],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_zext_lshr);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let zx = fb.cast(Opcode::ZExt, x, TypeId::I64);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c15 = fb.const_int(TypeId::I64, 15);
            let r_zero = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c16);
            let r_keep = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c15);
            fb.ret(&[r_zero, r_keep]);
            fb.finish();
        }

        // 2. `trunc(lshr(or(zext(lo), shl(zext(hi), 32)), 32)) -> hi`
        let f_hi_extract = mb.declare_function(
            "pack_unpack_hi",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_hi_extract);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c32 = fb.const_int(TypeId::I64, 32);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
            let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
            let unsh = fb.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
            let out = fb.cast(Opcode::Trunc, unsh, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        // 3. `lshr(or(and(packed, 0xffff_ffff_0000_0000), zext(lo)), 32) -> lshr(packed, 32)`
        let f_mid_lshr = mb.declare_function(
            "mid_lshr_strip",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_mid_lshr);
            let (packed, lo) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let hi_mask = fb.const_int(TypeId::I64, 0xFFFF_FFFF_0000_0000);
            let c32 = fb.const_int(TypeId::I64, 32);
            let keep_hi = fb.binop(Opcode::And, InstFlags::NONE, packed, hi_mask);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let mid = fb.binop(Opcode::Or, InstFlags::NONE, keep_hi, lo64);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mid, c32);
            let out = fb.cast(Opcode::Trunc, shr, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        // 4. Negative test: `trunc(or(zext(lo), shl(zext(hi), 31)) -> i32)` must NOT drop `shl`!
        let f_neg_sh31 = mb.declare_function(
            "neg_trunc_shl31",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_neg_sh31);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c31 = fb.const_int(TypeId::I64, 31);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
            let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c31);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
            let out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        for fid in [f_zext_lshr, f_hi_extract, f_mid_lshr, f_neg_sh31] {
            run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        }
        verify_module(&opt).unwrap();

        let ops_of = |fid| -> Vec<Opcode> {
            let f = opt.defined_func(fid).unwrap();
            f.block_insts(wz_ir::BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect()
        };
        assert_eq!(
            ops_of(f_zext_lshr).iter().filter(|&&o| o == Opcode::LShr).count(),
            1,
            "shift by 16 must fold to 0, shift by 15 must remain"
        );
        assert_eq!(
            ops_of(f_hi_extract),
            vec![Opcode::Return],
            "pack + unpack hi must collapse straight to param hi"
        );
        assert!(
            !ops_of(f_mid_lshr).contains(&Opcode::Or) && !ops_of(f_mid_lshr).contains(&Opcode::And),
            "mid_lshr_strip must eliminate Or and And, got {:?}",
            ops_of(f_mid_lshr)
        );
        assert!(
            ops_of(f_neg_sh31).contains(&Opcode::Or),
            "shift by 31 overlaps bit 31 of i32 and must NOT fold away"
        );

        // Bit-exact interpreter check across all 4 functions.
        for x in [0u16, 1, 0x7fff, 0x8000, 0xffff] {
            let a = vec![InterpValue::int(u128::from(x), 16)];
            assert_eq!(
                Interpreter::new(&opt, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
                Interpreter::new(&orig, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
            );
        }
        for (a, b) in [(0u32, 1u32), (0x1234_5678, 0x8000_0001), (u32::MAX, 0)] {
            let args = vec![
                InterpValue::int(u128::from(a), 32),
                InterpValue::int(u128::from(b), 32),
            ];
            for fid in [f_hi_extract, f_neg_sh31] {
                assert_eq!(
                    Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                    Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                );
            }
            let args64 = vec![
                InterpValue::int((u128::from(b) << 32) | u128::from(a), 64),
                InterpValue::int(u128::from(a ^ 0x5555_aaaa), 32),
            ];
            assert_eq!(
                Interpreter::new(&opt, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
                Interpreter::new(&orig, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
            );
        }
    }

    #[test]
    fn zero_shift_poison_undef() {
        let mut orig = wz_ir::parse_module(
            r#"target = "aarch64-apple-darwin"
func @masked(%b: i64, %x: i64) -> i64 {
bb0:
  %z: i64 = const_zero
  %m: i64 = const.i64 63
  %d: i64 = sub.wrap %b, %x
  %a: i64 = and %d, %m
  %e: i64 = shl.nuw %z, %a
  %f: i64 = lshr.exact %z, %a
  %g: i64 = ashr %z, %a
  %h: i64 = add.wrap %b, %e
  %j: i64 = add.wrap %h, %f
  %o: i64 = add.wrap %j, %g
  ret %o
}
func @hazards(%x: i64, %y: i64) -> [i64, i64, i64, i64] {
bb0:
  %z: i64 = const_zero
  %c: i64 = const.i64 63
  %k: i64 = const.i64 64
  %q: i64 = poison
  %w: i64 = and %x, %k
  %s: i64 = add.nsw %x, %y
  %t: i64 = and %s, %c
  %p: i64 = and %q, %c
  %e: i64 = shl.wrap %z, %x
  %f: i64 = shl.wrap %z, %w
  %g: i64 = shl.wrap %z, %t
  %h: i64 = shl.wrap %z, %p
  ret %e, %f, %g, %h
}
func @uninitialized() -> i64 {
bb0:
  %z: i64 = const_zero
  %c: i64 = const.i64 63
  %u: i64 = undef
  %a: i64 = and %u, %c
  %r: i64 = shl.wrap %z, %a
  ret %r
}"#,
        )
        .unwrap();
        // An unannotated parameter may be poison even after masking.
        let mut unknown = orig.clone();
        run_ic_and_dce(&mut unknown.functions[0], orig.target);
        let f = &unknown.functions[0];
        assert!(f.block_insts(wz_ir::BlockId::new(0)).any(|id| matches!(
            f.insts[id.index()].op,
            Opcode::Shl | Opcode::LShr | Opcode::AShr
        )));
        let f = &mut orig.functions[0];
        for &param in &f.params {
            let flags = &mut f.values[param.index()].flags;
            *flags = flags.union(wz_ir::ValueFlags::NO_UNDEF);
        }
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        for f in &mut opt.functions {
            run_ic_and_dce(f, orig.target);
        }
        verify_module(&opt).unwrap();
        let (b0, f, i) = (wz_ir::BlockId::new(0), &opt.functions, InterpValue::i64);
        let shls = |k: usize| {
            f[k].block_insts(b0)
                .filter(|&j| f[k].insts[j.index()].op == Opcode::Shl)
                .count()
        };
        assert_eq!((f[0].block_insts(b0).count(), shls(1), shls(2)), (1, 4, 1));
        let ev = |m: &wz_ir::Module, k: usize, a: &[InterpValue]| {
            Interpreter::new(m, InterpConfig::default())
                .run(m.functions[k].id, a)
                .map(|o| o.status)
        };
        for (k, a) in [
            (0, &[i(7), i(9)][..]),
            (1, &[i(64), i(0)]),
            (1, &[i(i64::MAX), i(1)]),
            (2, &[]),
        ] {
            assert_eq!(ev(&opt, k, a), ev(&orig, k, a));
        }
    }

    #[test]
    fn widens_subword_digit_range_check_and_dominated_zext_bit_exact() {
        use wz_ir::{BlockId, ICmpPred};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_digit",
            vec![TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (b, acc) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let in_range = fb.create_block();
            let out_range = fb.create_block();

            fb.switch_to_block(entry);
            let c48 = fb.const_int(TypeId::I8, 48);
            let d = fb.binop(Opcode::Sub, InstFlags::NONE, b, c48);
            let c9 = fb.const_int(TypeId::I8, 9);
            let bad = fb.icmp(ICmpPred::Ugt, d, c9);
            fb.branch(bad, out_range, in_range);

            fb.switch_to_block(in_range);
            let d64 = fb.cast(Opcode::ZExt, d, TypeId::I64);
            let c10 = fb.const_int(TypeId::I64, 10);
            let mul = fb.binop(Opcode::Mul, InstFlags::NONE, acc, c10);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, mul, d64);
            fb.ret(&[sum]);

            fb.switch_to_block(out_range);
            fb.ret(&[acc]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0)).any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Sub && f.value_type(inst.result) == Some(TypeId::I8)
            }),
            "i8 sub should be widened to i32 to avoid redundant and #0xff"
        );
        for byte in 0u8..=255 {
            let args = vec![InterpValue::int(u128::from(byte), 8), InterpValue::i64(7)];
            let r_orig = Interpreter::new(&orig, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            let r_opt = Interpreter::new(&opt, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            assert_eq!(r_orig, r_opt, "mismatch for byte={byte}");
        }
    }

    #[test]
    fn folds_float_load_bitcast_to_int_load_and_sinks_cold_float_bitcast() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data(
            "NUM",
            8,
            wz_ir::DataSection::Rodata,
            42.5f64.to_le_bytes().to_vec(),
        );
        let fid = mb.declare_function(
            "parse_num_union",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let cold_bb;
        {
            let mut fb = mb.build_function(fid);
            let (p, is_float) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let hot_int = fb.create_block();
            let cold_flt = fb.create_block();
            cold_bb = cold_flt;

            fb.switch_to_block(entry);
            let fl = fb.load(p, TypeId::F64, 8);
            let bits = fb.cast(Opcode::Bitcast, fl, TypeId::I64);
            fb.branch(is_float, cold_flt, hot_int);

            fb.switch_to_block(hot_int);
            let c1 = fb.const_int(TypeId::I64, 1);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, bits, c1);
            fb.ret(&[res]);

            fb.switch_to_block(cold_flt);
            let doubled = fb.binop(Opcode::FAdd, InstFlags::NONE, fl, fl);
            let doubled_bits = fb.cast(Opcode::Bitcast, doubled, TypeId::I64);
            fb.ret(&[doubled_bits]);
            fb.finish();
        }
        let drv = mb.declare_function(
            "drv",
            vec![TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drv);
            let flag = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(data_id);
            let r = fb.call(fid, &[p, flag], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().blocks[cold_bb.index()].cold = true;
        verify_module(&m).unwrap();
        let orig = m.clone();
        run_ic_and_dce(m.defined_func_mut(fid).unwrap(), target);
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert!(
            f.block_insts(wz_ir::BlockId::new(0)).any(|iid| {
                f.insts[iid.index()].op == Opcode::Load
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I64)
            }),
            "hot F64 load only bitcast to I64 on hot path must flip to I64 load"
        );
        assert!(
            !f.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
            "hot block Bitcast(Load(F64), I64) must be eliminated"
        );
        for is_flt in [false, true] {
            let args = [InterpValue::bool_val(is_flt)];
            let r_orig = Interpreter::new(&orig, InterpConfig::default())
                .run(drv, &args)
                .unwrap()
                .status;
            let r_opt = Interpreter::new(&m, InterpConfig::default())
                .run(drv, &args)
                .unwrap()
                .status;
            assert_eq!(r_orig, r_opt, "mismatch for is_flt={is_flt}");
        }
    }

    #[test]
    fn folds_same_block_float_load_bitcast_when_float_arm_not_marked_cold() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data(
            "NUM_NONCOLD",
            8,
            wz_ir::DataSection::Rodata,
            13.25f64.to_le_bytes().to_vec(),
        );
        let fid = mb.declare_function(
            "parse_num_noncold",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let flt_bb;
        {
            let mut fb = mb.build_function(fid);
            let (p, is_float) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let int_arm = fb.create_block();
            let flt_arm = fb.create_block();
            flt_bb = flt_arm;

            fb.switch_to_block(entry);
            let fl = fb.load(p, TypeId::F64, 8);
            let bits = fb.cast(Opcode::Bitcast, fl, TypeId::I64);
            fb.branch(is_float, flt_arm, int_arm);

            fb.switch_to_block(int_arm);
            let c5 = fb.const_int(TypeId::I64, 5);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, bits, c5);
            fb.ret(&[res]);

            fb.switch_to_block(flt_arm);
            let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, fl, fl);
            let out = fb.cast(Opcode::Bitcast, sum, TypeId::I64);
            fb.ret(&[out]);
            fb.finish();
        }
        let drv = mb.declare_function(
            "drv_noncold",
            vec![TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drv);
            let flag = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(data_id);
            let r = fb.call(fid, &[p, flag], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        // Leave `flt_bb.cold == false` (matches `ParserNumber` before cold block materialization).
        verify_module(&m).unwrap();
        let orig = m.clone();
        run_ic_and_dce(m.defined_func_mut(fid).unwrap(), target);
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert!(
            f.block_insts(wz_ir::BlockId::new(0)).any(|iid| {
                f.insts[iid.index()].op == Opcode::Load
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I64)
            }),
            "same-block Bitcast(Load(F64), I64) must flip Load to I64 even when float arm is not cold"
        );
        assert!(
            !f.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
            "entry block must not retain Bitcast"
        );
        assert_eq!(
            f.block_insts(flt_bb)
                .filter(|&iid| {
                    f.insts[iid.index()].op == Opcode::Bitcast
                        && f.value_type(f.insts[iid.index()].result) == Some(TypeId::F64)
                })
                .count(),
            1,
            "float arm must materialize exactly one I64->F64 Bitcast"
        );
        for is_flt in [false, true] {
            let args = [InterpValue::bool_val(is_flt)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(drv, &args).unwrap().status,
                Interpreter::new(&m, InterpConfig::default()).run(drv, &args).unwrap().status,
            );
        }
    }

    #[test]
    fn preserves_i8_range_predicate_without_zext_consumer_for_simd_byte_reductions() {
        use wz_ir::{BlockId, ICmpPred};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "is_digit_count_step",
            vec![TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (b, acc) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let c48 = fb.const_int(TypeId::I8, 48);
            let d = fb.binop(Opcode::Sub, InstFlags::NONE, b, c48);
            let c9 = fb.const_int(TypeId::I8, 9);
            let is_d = fb.icmp(ICmpPred::Ule, d, c9);
            let inc = fb.cast(Opcode::ZExt, is_d, TypeId::I64);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, acc, inc);
            fb.ret(&[out]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        assert!(
            f.block_insts(BlockId::new(0)).any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Sub && f.value_type(inst.result) == Some(TypeId::I8)
            }),
            "i8 range check without ZExt(d) consumer must stay i8 so ByteReductionsPass vectorizes wz_digits"
        );
    }

    #[test]
    fn rewrites_store_of_int_to_fp_bitcast_to_direct_int_store_bit_exact() {
        use wz_ir::BlockId;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "store_f64_bits",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bits = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let ptr = fb.addr_of_slot(slot);
            let fp = fb.cast(Opcode::Bitcast, bits, TypeId::F64);
            fb.store(ptr, fp, 8);
            let out = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
            "Store(ptr, Bitcast(i64 -> f64)) must fold to Store(ptr, i64) and DCE Bitcast"
        );
        for bits in [0u64, 0x3ff0_0000_0000_0000, 0x7ff8_0000_0000_0001, u64::MAX] {
            let args = [InterpValue::i64(bits as i64)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
            );
        }
    }

    #[test]
    fn folds_sub_lowbit_to_and_dec_bit_exact() {
        use wz_ir::BlockId;
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "clear_lowbit",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let zero = fb.const_int(TypeId::I64, 0);
            let neg = fb.sub(zero, x);
            let low = fb.binop(Opcode::And, InstFlags::NONE, x, neg);
            let out = fb.sub(x, low);
            fb.ret(&[out]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();
        let f = opt.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Sub | Opcode::Neg)),
            "x - (x & -x) must fold to x & (x + -1) and DCE Neg/Sub"
        );
        for v in [0i64, 1, 2, 3, 6, 12, 0x4000, i64::MAX, i64::MIN, -1, -2] {
            let args = [InterpValue::i64(v)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
            );
        }
    }
}
