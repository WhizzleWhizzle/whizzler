//! Exact two's-complement `Sub` cancellation identities for [`super::InstCombinePass`].
//!
//! All rewrites here hold unconditionally in modular `2^W` arithmetic without
//! requiring `nsw`/`nuw` flags (e.g. slice-length expressions `start - (start - w)`
//! and `(start + 2*w) - (start + w)`).

use wz_ir::{Function, ICmpPred, InstFlags, Opcode, TypeId, ValueId};

use super::{Action, defining_inst};
use crate::passes::util::{const_int_of, mask_bits};

fn is_double_of(func: &Function, maybe_double: ValueId, x: ValueId) -> bool {
    let Some(def) = defining_inst(func, maybe_double) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match def.op {
        Opcode::Shl => a == x && const_int_of(func, b).is_some_and(|(c, _)| c == 1),
        Opcode::Mul => {
            (a == x && const_int_of(func, b).is_some_and(|(c, _)| c == 2))
                || (b == x && const_int_of(func, a).is_some_and(|(c, _)| c == 2))
        }
        Opcode::Add => a == x && b == x,
        _ => false,
    }
}

/// At a two-way exit, the bypass proves the byte offset is zero and the
/// other edge proves the cursor reached the end. Only fold the integer
/// difference, since equal addresses need not make pointers interchangeable.
fn exhausted_cursor(func: &Function, end: ValueId, cursor: ValueId) -> Option<()> {
    let offset = defining_inst(func, end)?;
    let phi = defining_inst(func, cursor)?;
    if offset.op != Opcode::PtrOffset || phi.op != Opcode::Phi {
        return None;
    }
    let &[base, bytes] = func.inst_raw_operands(&offset) else { return None };
    let &[p, x, q, y] = func.inst_raw_operands(&phi) else { return None };
    let join = func.inst_links[func.value_meta(cursor)?.def as usize].block.raw();
    let entry = func.inst_links[func.value_meta(end)?.def as usize].block.raw();
    // The end must be defined on the bypass, never redefined in the join.
    if p == q || entry == join || (entry != p && entry != q) {
        return None;
    }

    for raw in [bytes, x, y] {
        if defining_inst(func, ValueId::new(raw))
            .is_some_and(|d| matches!(d.op, Opcode::ConstUndef | Opcode::ConstPoison))
        {
            return None;
        }
    }
    for (pred, incoming) in [(p, x), (q, y)] {
        let last = func.blocks[pred as usize].last_inst;
        let br = func.insts.get(last.index())?;
        if br.op != Opcode::Branch {
            return None;
        }
        let &[cond, yes, no, ..] = func.inst_raw_operands(br) else { return None };
        let cmp = defining_inst(func, ValueId::new(cond))?;
        let expected = match (yes == join, no == join) {
            (true, false) => ICmpPred::Eq,
            (false, true) => ICmpPred::Ne,
            _ => return None,
        };
        if cmp.op != Opcode::ICmp || ICmpPred::from_u16(cmp.aux)? != expected {
            return None;
        }
        let &[a, b] = func.inst_raw_operands(&cmp) else { return None };
        if pred == entry {
            let zero = |v| const_int_of(func, ValueId::new(v)).is_some_and(|(c, _)| c == 0);
            if incoming != base || !((a == bytes && zero(b)) || (b == bytes && zero(a))) {
                return None;
            }
        } else if !((a == incoming && b == end.raw()) || (b == incoming && a == end.raw())) {
            return None;
        }
    }
    Some(())
}

// Match one index step, without looking through casts, PHIs or pointer offsets.
fn offset_from(func: &Function, v: ValueId, base: ValueId) -> Option<u128> {
    let def = defining_inst(func, v)?;
    if def.flags != InstFlags::NONE || !matches!(def.op, Opcode::Add | Opcode::Sub) {
        return None;
    }
    let &[x, y] = func.inst_raw_operands(&def) else {
        return None;
    };
    let (x, y) = (ValueId::new(x), ValueId::new(y));
    let delta = match def.op {
        Opcode::Add if x == base => const_int_of(func, y)?.0,
        Opcode::Add if y == base => const_int_of(func, x)?.0,
        Opcode::Sub if x == base => const_int_of(func, y)?.0.wrapping_neg(),
        _ => return None,
    };
    // Cancelling the base also erases poison propagated through wrapping operations.
    if !super::pack_fold::is_concrete_int(func, base) {
        return None;
    }
    Some(delta)
}

/// Attempts exact modular two's-complement cancellation for `Sub(a, b)`.
pub(super) fn fold(
    func: &Function,
    flags: InstFlags,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let a_def = defining_inst(func, a);
    let b_def = defining_inst(func, b);

    // 0. Constant-reassociation: `(x + C1) - C2 -> x + (C1 - C2)` and `(x - C1) - C2 -> x - (C1 + C2)`.
    if let (Some(ad), Some((c2, _))) = (a_def, const_int_of(func, b)) {
        let a_ops = func.inst_raw_operands(&ad);
        if a_ops.len() >= 2 {
            let (a0, a1) = (ValueId::new(a_ops[0]), ValueId::new(a_ops[1]));
            match ad.op {
                Opcode::Add => {
                    let pair = if let Some((c1, _)) = const_int_of(func, a1) {
                        Some((a0, c1))
                    } else if let Some((c1, _)) = const_int_of(func, a0) {
                        Some((a1, c1))
                    } else {
                        None
                    };
                    if let Some((x, c1)) = pair {
                        let d = mask_bits(c1.wrapping_sub(c2), bits);
                        return Some(if d == 0 {
                            Action::ReplaceWithValue(x)
                        } else {
                            Action::RewriteBinary {
                                op: Opcode::Add,
                                flags: InstFlags::NONE,
                                lhs: x,
                                rhs_const: d,
                                ty: res_ty,
                            }
                        });
                    }
                }
                Opcode::Sub => {
                    if let Some((c1, _)) = const_int_of(func, a1) {
                        let s = mask_bits(c1.wrapping_add(c2), bits);
                        return Some(if s == 0 {
                            Action::ReplaceWithValue(a0)
                        } else {
                            Action::RewriteBinary {
                                op: Opcode::Sub,
                                flags: InstFlags::NONE,
                                lhs: a0,
                                rhs_const: s,
                                ty: res_ty,
                            }
                        });
                    }
                }
                _ => {}
            }
        }
    }

    // 1. `a - (a - y) -> y` and `a - (a + c) -> -c` (exact mod 2^W).
    if let Some(bd) = b_def {
        let b_ops = func.inst_raw_operands(&bd);
        if b_ops.len() >= 2 {
            let bx = ValueId::new(b_ops[0]);
            let by = ValueId::new(b_ops[1]);
            if bd.op == Opcode::Sub && bx == a {
                return Some(Action::ReplaceWithValue(by));
            }
            if bd.op == Opcode::Add {
                if bx == a
                    && let Some((c, _)) = const_int_of(func, by)
                {
                    return Some(Action::ReplaceWithConst(
                        res_ty,
                        mask_bits(0u128.wrapping_sub(c), bits),
                    ));
                }
                if by == a
                    && let Some((c, _)) = const_int_of(func, bx)
                {
                    return Some(Action::ReplaceWithConst(
                        res_ty,
                        mask_bits(0u128.wrapping_sub(c), bits),
                    ));
                }
            }
        }
    }

    // 2. `(b << 1) - b -> b` and `(b * 2) - b -> b` (exact mod 2^W).
    if is_double_of(func, a, b) {
        return Some(Action::ReplaceWithValue(b));
    }

    // 3. Common-term cancellation between `Add`/`Sub` pairs:
    //    - `(x + y) - (x + z) -> y - z`
    //    - `(x - y) - (x - z) -> z - y`
    //    - `(x + c1) - (x - c2) -> c1 + c2`
    //    - `(x - c1) - (x + c2) -> -(c1 + c2)`
    if let (Some(ad), Some(bd)) = (a_def, b_def) {
        let a_ops = func.inst_raw_operands(&ad);
        let b_ops = func.inst_raw_operands(&bd);
        if ad.op == Opcode::PtrToInt && bd.op == Opcode::PtrToInt {
            let lhs = ValueId::new(*a_ops.first()?);
            let rhs = ValueId::new(*b_ops.first()?);
            if exhausted_cursor(func, lhs, rhs).is_some() || exhausted_cursor(func, rhs, lhs).is_some() {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
        }
        if a_ops.len() >= 2 && b_ops.len() >= 2 {
            let (a0, a1) = (ValueId::new(a_ops[0]), ValueId::new(a_ops[1]));
            let (b0, b1) = (ValueId::new(b_ops[0]), ValueId::new(b_ops[1]));
            match (ad.op, bd.op) {
                // (x + d)*k - x*k = d*k modulo 2^W. A power-of-two Mul may
                // already be a Shl. Only cancel wrapping operations.
                (Opcode::Mul | Opcode::Shl, Opcode::Mul | Opcode::Shl)
                    if flags == InstFlags::NONE
                        && ad.flags == InstFlags::NONE
                        && bd.flags == InstFlags::NONE =>
                {
                    let scaled = |op, x, y| {
                        if op == Opcode::Mul
                            && let Some((k, _)) = const_int_of(func, x)
                        {
                            return Some((y, k));
                        }
                        let (k, _) = const_int_of(func, y)?;
                        match op {
                            Opcode::Mul => Some((x, k)),
                            Opcode::Shl if k < u128::from(bits) => Some((x, 1u128 << k)),
                            _ => None,
                        }
                    };
                    let (x, k) = scaled(ad.op, a0, a1)?;
                    let (y, other) = scaled(bd.op, b0, b1)?;
                    if k != other
                        || func.value_type(x) != Some(res_ty)
                        || func.value_type(y) != Some(res_ty)
                    {
                        return None;
                    }
                    let delta = offset_from(func, x, y)
                        .or_else(|| offset_from(func, y, x).map(u128::wrapping_neg))?;
                    let value = mask_bits(delta.wrapping_mul(k), bits);
                    return Some(Action::ReplaceWithConst(res_ty, value));
                }
                (Opcode::Add, Opcode::Add) => {
                    let pair = if a0 == b0 {
                        Some((a1, b1))
                    } else if a0 == b1 {
                        Some((a1, b0))
                    } else if a1 == b0 {
                        Some((a0, b1))
                    } else if a1 == b1 {
                        Some((a0, b0))
                    } else {
                        None
                    };
                    if let Some((lhs, rhs)) = pair {
                        if lhs == rhs {
                            return Some(Action::ReplaceWithConst(res_ty, 0));
                        }
                        if is_double_of(func, lhs, rhs) {
                            return Some(Action::ReplaceWithValue(rhs));
                        }
                        if let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, lhs), const_int_of(func, rhs))
                        {
                            return Some(Action::ReplaceWithConst(
                                res_ty,
                                mask_bits(c1.wrapping_sub(c2), bits),
                            ));
                        }
                        return Some(Action::RewriteBinaryVals {
                            op: Opcode::Sub,
                            flags: InstFlags::NONE,
                            lhs,
                            rhs,
                        });
                    }
                }
                (Opcode::Sub, Opcode::Sub) if a0 == b0 => {
                    if a1 == b1 {
                        return Some(Action::ReplaceWithConst(res_ty, 0));
                    }
                    if let (Some((c1, _)), Some((c2, _))) =
                        (const_int_of(func, a1), const_int_of(func, b1))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(c2.wrapping_sub(c1), bits),
                        ));
                    }
                    return Some(Action::RewriteBinaryVals {
                        op: Opcode::Sub,
                        flags: InstFlags::NONE,
                        lhs: b1,
                        rhs: a1,
                    });
                }
                (Opcode::Add, Opcode::Sub) => {
                    let c1_val = if a0 == b0 {
                        Some(a1)
                    } else if a1 == b0 {
                        Some(a0)
                    } else {
                        None
                    };
                    if let Some(v1) = c1_val
                        && let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, v1), const_int_of(func, b1))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(c1.wrapping_add(c2), bits),
                        ));
                    }
                }
                (Opcode::Sub, Opcode::Add) => {
                    let c2_val = if b0 == a0 {
                        Some(b1)
                    } else if b1 == a0 {
                        Some(b0)
                    } else {
                        None
                    };
                    if let Some(v2) = c2_val
                        && let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, a1), const_int_of(func, v2))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(0u128.wrapping_sub(c1.wrapping_add(c2)), bits),
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec, TypeId};
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::{DseAdcePass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn cursor_distance_requires_equality_on_both_exit_edges() {
        use wz_ir::{ICmpPred, ValueId, verify_module};

        for case in ["empty_or_done", "nonzero_bypass", "early_exit", "wrong_cursor", "truncated"] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let (ptr, ty) = (TypeId::PTR, TypeId::I64);
            let id = mb.declare_function(case, vec![ptr, ty], vec![ty], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, body, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (base, bytes) = (b.param(0), b.param(1));
            let end = b.ptr_offset(base, bytes);
            let zero = b.const_zero(ty);
            let step = b.const_int(ty, 16);
            let guard = if case == "nonzero_bypass" { step } else { zero };
            let empty = if case == "truncated" {
                let low = b.cast(Opcode::Trunc, bytes, TypeId::I32);
                let z32 = b.const_zero(TypeId::I32);
                b.icmp(ICmpPred::Eq, low, z32)
            } else {
                b.icmp(ICmpPred::Eq, bytes, guard)
            };
            b.branch(empty, exit, body);

            b.switch_to_block(body);
            let (iv, cur) = b.phi(ptr, &[(entry, base)]);
            let next = b.ptr_offset(cur, step);
            b.add_phi_incoming(iv, body, next);
            let more = b.icmp(ICmpPred::Ne, end, next);
            if case == "early_exit" {
                b.branch(more, exit, body);
            } else {
                b.branch(more, body, exit);
            }

            b.switch_to_block(exit);
            let out = if case == "wrong_cursor" { cur } else { next };
            let (_, cursor) = b.phi(ptr, &[(body, out), (entry, base)]);
            let a = b.cast(Opcode::PtrToInt, end, ty);
            let c = b.cast(Opcode::PtrToInt, cursor, ty);
            let distance = b.sub(a, c);
            let ret = b.ret(&[distance]);
            b.finish();

            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            let f = m.defined_func(id).unwrap();
            let result = ValueId::new(f.inst_raw_operands(&f.insts[ret.index()])[0]);
            if case == "empty_or_done" {
                assert_eq!(super::const_int_of(f, result), Some((0, 64)));
            } else {
                assert_eq!(result, distance, "{case}");
            }
        }
    }

    #[test]
    fn folds_wrapping_stride_differences() {
        use wz_ir::{InstFlags, ValueId};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I8;
        let wrap = InstFlags::NONE;
        for (step, mul, sub, k, other, same_base, reverse, expected) in [
            (wrap, wrap, wrap, 24, 24, true, false, Some(24)),
            (wrap, wrap, wrap, 24, 24, true, true, Some(232)),
            (wrap, wrap, wrap, 8, 8, true, false, Some(8)),
            (wrap, wrap, wrap, 24, 23, true, false, None),
            (wrap, wrap, wrap, 24, 24, false, false, None),
            (InstFlags::NSW, wrap, wrap, 24, 24, true, false, None),
            (wrap, InstFlags::NUW, wrap, 24, 24, true, false, None),
            (wrap, wrap, InstFlags::NUW, 24, 24, true, false, None),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("stride", vec![t, t], vec![t, t], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let x = f.param(0);
            f.add_value_flags(x, wz_ir::ValueFlags::NO_UNDEF);
            let y = if same_base { x } else { f.param(1) };
            let one = f.const_int(t, 1);
            let a = f.const_int(t, k);
            let b = f.const_int(t, other);
            let next = f.binop(Opcode::Add, step, one, x);
            let hi = f.binop(Opcode::Mul, mul, next, a);
            let lo = f.mul(b, y);
            let (l, r) = if reverse { (lo, hi) } else { (hi, lo) };
            let diff = f.binop(Opcode::Sub, sub, l, r);
            f.ret(&[diff, lo]);
            f.finish();
            let x = if expected.is_some() { 255 } else { 2 };
            let m = crate::diff_check_pass(
                &mb.finish(),
                &InstCombinePass,
                id,
                &[InterpValue::int(x, 8), InterpValue::int(5, 8)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = m.defined_func(id).unwrap();
            let ret = &f.insts[f.block_insts(bb).last().unwrap().index()];
            let v = ValueId::new(f.inst_raw_operands(ret)[0]);
            assert_eq!(super::const_int_of(f, v).map(|p| p.0), expected);
        }
    }

    #[test]
    fn preserves_poison_from_overflowing_stride_base() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let t = TypeId::I8;
        let id = mb.declare_function("stride_poison", vec![], vec![t], CallingConv::Rust);
        let mut f = mb.build_function(id);
        let bb = f.create_block();
        f.switch_to_block(bb);
        let max = f.const_int(t, 127);
        let one = f.const_int(t, 1);
        let k = f.const_int(t, 24);
        let x = f.binop(Opcode::Add, wz_ir::InstFlags::NSW, max, one);
        let next = f.add(x, one);
        let hi = f.mul(next, k);
        let lo = f.mul(x, k);
        let diff = f.sub(hi, lo);
        f.ret(&[diff]);
        f.finish();

        let m = mb.finish();
        assert_eq!(super::offset_from(m.defined_func(id).unwrap(), next, x), None);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        crate::diff_check_pass(&m, &InstCombinePass, id, &[], cfg, InterpConfig::default())
            .unwrap();
    }

    #[test]
    fn preserves_poison_through_xor_stride_base() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let t = TypeId::I8;
        let id = mb.declare_function("stride_xor", vec![t], vec![t], CallingConv::Rust);
        let mut f = mb.build_function(id);
        let bb = f.create_block();
        f.switch_to_block(bb);
        let p = f.param(0);
        f.add_value_flags(p, wz_ir::ValueFlags::NO_UNDEF);
        let one = f.const_int(t, 1);
        let seven = f.const_int(t, 7);
        let k = f.const_int(t, 24);
        let sum = f.binop(Opcode::Add, wz_ir::InstFlags::NSW, p, one);
        let x = f.binop(Opcode::Xor, wz_ir::InstFlags::NONE, sum, seven);
        let next = f.add(x, one);
        let hi = f.mul(next, k);
        let lo = f.mul(x, k);
        let diff = f.sub(hi, lo);
        f.ret(&[diff]);
        f.finish();

        let m = mb.finish();
        assert_eq!(super::offset_from(m.defined_func(id).unwrap(), next, x), None);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let args = [InterpValue::int(127, 8)];
        crate::diff_check_pass(&m, &InstCombinePass, id, &args, cfg, InterpConfig::default())
            .unwrap();
    }

    #[test]
    fn stride_phi_requires_a_defined_seed() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let t = TypeId::I64;
        let id = mb.declare_function("stride_phi", vec![t], vec![], CallingConv::Rust);
        let mut f = mb.build_function(id);
        let [entry, body, exit] = std::array::from_fn(|_| f.create_block());
        f.switch_to_block(entry);
        let zero = f.const_zero(t);
        let one = f.const_int(t, 1);
        let p = f.param(0);
        f.jump(body);
        f.switch_to_block(body);
        let (iv, x) = f.phi(t, &[(entry, zero)]);
        let (other, y) = f.phi(t, &[(entry, p)]);
        let next = f.add(x, one);
        let step = f.add(y, one);
        f.add_phi_incoming(iv, body, next);
        f.add_phi_incoming(other, body, step);
        let more = f.icmp(wz_ir::ICmpPred::Ne, x, one);
        f.branch(more, body, exit);
        f.switch_to_block(exit);
        f.ret(&[]);
        f.finish();

        let m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        assert_eq!(super::offset_from(f, next, x), Some(1));
        assert_eq!(super::offset_from(f, step, y), None);
    }

    #[test]
    fn wide_phi_limits_stride_but_not_zero_shift() {
        for n in [16, 17] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let t = TypeId::I64;
            let id = mb.declare_function("wide_phi", vec![t], vec![], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let mut pred = f.create_block();
            let join = f.create_block();
            f.switch_to_block(pred);
            let p = f.param(0);
            f.add_value_flags(p, wz_ir::ValueFlags::NO_UNDEF);
            let zero = f.const_zero(t);
            let one = f.const_int(t, 1);
            let mut incoming = Vec::new();
            for i in 0..n - 1 {
                let v = f.const_int(t, i);
                incoming.push((pred, v));
                let cond = f.icmp(wz_ir::ICmpPred::Eq, p, v);
                pred = f.create_block();
                f.branch(cond, join, pred);
                f.switch_to_block(pred);
            }
            incoming.push((pred, p));
            f.jump(join);
            f.switch_to_block(join);
            let (_, phi) = f.phi(t, &incoming);
            let count = f.binop(Opcode::And, wz_ir::InstFlags::NONE, phi, one);
            let next = f.add(count, one);
            f.ret(&[]);
            f.finish();

            let m = mb.finish();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(id).unwrap();
            assert_eq!(super::offset_from(f, next, count), (n == 16).then_some(1));
            assert!(super::super::pack_fold::zero_shift(f, 64, zero, count).is_some());
        }
    }

    #[test]
    fn rejects_undefined_stride_bases() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("steps", vec![], vec![], CallingConv::Rust);
        let mut f = mb.build_function(id);
        let bb = f.create_block();
        f.switch_to_block(bb);
        let one = f.const_int(TypeId::I64, 1);
        let undef = f.const_undef(TypeId::I64);
        let poison = f.const_poison(TypeId::I64);
        let a = f.add(undef, one);
        let b = f.sub(poison, one);
        f.ret(&[]);
        f.finish();
        let m = mb.finish();
        let f = m.defined_func(id).unwrap();
        assert_eq!(super::offset_from(f, a, undef), None);
        assert_eq!(super::offset_from(f, b, poison), None);
    }

    #[test]
    fn folds_slice_length_sub_cancellation_identities() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "slice_lens",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let start = fb.param(0);
            let w = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c512 = fb.const_int(TypeId::I64, 512);
            let c1024 = fb.const_int(TypeId::I64, 1024);
            // `start - (start - 512) -> 512`
            let s_sub = fb.sub(start, c512);
            let len1 = fb.sub(start, s_sub);
            // `(start + 1024) - (start + 512) -> 512`
            let s_p1 = fb.add(start, c512);
            let s_p2 = fb.add(start, c1024);
            let len2 = fb.sub(s_p2, s_p1);
            // `(start + (w << 1)) - (start + w) -> w`
            let c1 = fb.const_int(TypeId::I64, 1);
            let w2 = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, w, c1);
            let sw1 = fb.add(start, w);
            let sw2 = fb.add(start, w2);
            let len3 = fb.sub(sw2, sw1);
            let t = fb.add(len1, len2);
            let res = fb.add(t, len3);
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        for &(s, w) in &[(0i64, 512i64), (100, 17), (-1, -7), (i64::MAX, 1024)] {
            let after = diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[InterpValue::i64(s), InterpValue::i64(w)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let subs = f
                .block_insts(wz_ir::BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Sub)
                .count();
            assert_eq!(subs, 0, "all three slice-length Sub expressions must cancel cleanly");
        }
    }

    #[test]
    fn folds_add_sub_const_reassoc_and_not_icmp() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("reassoc_and_not", vec![TypeId::I8], vec![TypeId::I8], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let b = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c10 = fb.const_int(TypeId::I8, 0x0A);
            let c61 = fb.const_int(TypeId::I8, 0x61);
            let c9 = fb.const_int(TypeId::I8, 9);
            let t1 = fb.add(b, c10);
            let hex = fb.sub(t1, c61);
            let eq = fb.icmp(wz_ir::ICmpPred::Eq, b, c9);
            let ne = fb.unop(Opcode::Not, wz_ir::InstFlags::NONE, eq);
            let ne8 = fb.cast(Opcode::ZExt, ne, TypeId::I8);
            let out = fb.add(hex, ne8);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        for &v in &[0u8, 9, b'a', b'f', 255] {
            let after = diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[InterpValue::Int { bits: u128::from(v), width: 8 }],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(wz_ir::BlockId::new(0))
                .map(|i| f.insts[i.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::Sub), "(b + 0x0A) - 0x61 must fold to single Add");
            assert!(!ops.contains(&Opcode::Not), "Not(ICmp(Eq)) must fold to ICmp(Ne)");
        }
    }
}
