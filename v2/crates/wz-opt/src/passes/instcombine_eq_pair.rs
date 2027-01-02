//! Fold (x == a || x == b) and its De Morgan dual for a single differing bit.

use super::{
    const_int_of, def_inst_id, insert_binop_before, insert_const_int_before, mask_bits,
    rewrite_inst_binop_in_place, value_use_counts,
};
use wz_ir::{Function, ICmpPred, InstFlags, InstId, Opcode, ValueId};

fn const_operand(
    func: &Function,
    v: ValueId,
    op: Opcode,
    aux: u16,
) -> Option<(ValueId, ValueId, u128)> {
    let (_, inst) = def_inst_id(func, v)?;
    if inst.op != op || inst.aux != aux || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match (const_int_of(func, a), const_int_of(func, b)) {
        (None, Some((c, _))) => Some((a, b, c)),
        (Some((c, _)), None) => Some((b, a, c)),
        _ => None,
    }
}

fn eq_or_ne_const(func: &Function, v: ValueId) -> Option<(ICmpPred, ValueId, ValueId, u128)> {
    let (_, inst) = def_inst_id(func, v)?;
    if inst.op != Opcode::ICmp || inst.flags != InstFlags::NONE {
        return None;
    }
    let pred = match ICmpPred::from_u16(inst.aux)? {
        p @ (ICmpPred::Eq | ICmpPred::Ne) => p,
        _ => return None,
    };
    let &[a, b] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match (const_int_of(func, a), const_int_of(func, b)) {
        (None, Some((c, w))) => Some((pred, a, b, mask_bits(c, w))),
        (Some((c, w)), None) => Some((pred, b, a, mask_bits(c, w))),
        _ => None,
    }
}

pub(super) fn fold(
    func: &mut Function,
    iid: InstId,
    lhs: ValueId,
    rhs: ValueId,
    uses: &mut Option<Vec<u32>>,
) -> bool {
    let root = func.insts[iid.index()];
    if root.flags != InstFlags::NONE {
        return false;
    }
    // Subsumed equality/inequality pairs on the same value with distinct constants (`a != b`):
    // - `(x == a) & (x != b)` -> `x == a`
    // - `(x != a) | (x == b)` -> `x != a`
    if matches!(root.op, Opcode::And | Opcode::Or)
        && let Some((lp, lx, lca, la)) = eq_or_ne_const(func, lhs)
        && let Some((rp, rx, rcb, rb)) = eq_or_ne_const(func, rhs)
        && lx == rx
        && la != rb
    {
        match (root.op, lp, rp) {
            (Opcode::And, ICmpPred::Eq, ICmpPred::Ne) => {
                rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, ICmpPred::Eq as u16, lx, lca);
                return true;
            }
            (Opcode::And, ICmpPred::Ne, ICmpPred::Eq) => {
                rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, ICmpPred::Eq as u16, lx, rcb);
                return true;
            }
            (Opcode::Or, ICmpPred::Ne, ICmpPred::Eq) => {
                rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, ICmpPred::Ne as u16, lx, lca);
                return true;
            }
            (Opcode::Or, ICmpPred::Eq, ICmpPred::Ne) => {
                rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, ICmpPred::Ne as u16, lx, rcb);
                return true;
            }
            _ => {}
        }
    }
    let pred = match root.op {
        Opcode::Or => ICmpPred::Eq,
        Opcode::And => ICmpPred::Ne,
        _ => return false,
    };
    let cmp = |v| const_operand(func, v, Opcode::ICmp, pred as u16);
    let Some((x, ca, a)) = cmp(lhs) else {
        return false;
    };
    let Some((y, cb, b)) = cmp(rhs) else {
        return false;
    };
    let bit = a ^ b;
    if x != y || !bit.is_power_of_two() {
        return false;
    }
    let Some(ty) = func.value_type(x) else {
        return false;
    };
    let Some(width) = ty.int_bits().filter(|w| (8..=64).contains(w)) else {
        return false;
    };

    // Ignore exactly the differing bit. Absorb an existing mask only if
    // both constants are attainable, so clearing the bit cannot admit a new case.
    let mut keep = mask_bits(!bit, width);
    let mut base = x;
    if let Some((src, _, mask)) = const_operand(func, x, Opcode::And, 0) {
        if (a | b) & !mask != 0 {
            return false;
        }
        keep &= mask;
        base = src;
    }
    let counts = uses.get_or_insert_with(|| value_use_counts(func));
    if counts[lhs.index()] != 1 || counts[rhs.index()] != 1 {
        return false;
    }
    let mask = insert_const_int_before(func, iid, ty, keep);
    let masked = insert_binop_before(func, iid, Opcode::And, ty, base, mask);
    let common = if a < b { ca } else { cb };
    rewrite_inst_binop_in_place(func, iid, Opcode::ICmp, pred as u16, masked, common);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, TypeId, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn paired_integer_comparisons() {
        use ICmpPred::{Eq, Ne};
        use Opcode::{And, Or};

        for (op, p, q, a, b, mask, other, shared, expected) in [
            (Or, Eq, Eq, 0, 2, Some(3), false, false, Some((1, 0))),
            (
                And,
                Ne,
                Ne,
                0xa5,
                0x25,
                None,
                false,
                false,
                Some((0x7f, 0x25)),
            ),
            (Or, Eq, Eq, 0, 3, None, false, false, None),
            (Or, Eq, Ne, 2, 2, None, false, false, None),
            (And, Eq, Eq, 0, 2, None, false, false, None),
            (Or, Eq, Eq, 0, 2, Some(1), false, false, None),
            (Or, Eq, Eq, 0, 2, None, true, false, None),
            (Or, Eq, Eq, 0, 2, None, false, true, None),
        ] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let ty = if mask.is_some() {
                TypeId::I64
            } else {
                TypeId::I8
            };
            let id = mb.declare_function("pair", vec![ty, ty], vec![TypeId::I1], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let x = f.param(0);
            let v = if let Some(m) = mask {
                let c = f.const_int(ty, m);
                f.binop(And, InstFlags::NONE, c, x)
            } else {
                x
            };
            let y = if other { f.param(1) } else { v };
            let ca = if a == 0 {
                f.const_zero(ty)
            } else {
                f.const_int(ty, a)
            };
            let cb = f.const_int(ty, b);
            let lhs = f.icmp(p, v, ca);
            let rhs = f.icmp(q, cb, y);
            let pair = f.binop(op, InstFlags::NONE, lhs, rhs);
            let out = if shared {
                f.binop(Opcode::Xor, InstFlags::NONE, pair, lhs)
            } else {
                pair
            };
            f.ret(&[out]);
            f.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let func = module.defined_func_mut(id).unwrap();
            assert_eq!(super::super::fold_cmp_pairs(func), expected.is_some());
            if let Some((keep, target)) = expected {
                let (masked, _, c) = const_operand(func, pair, Opcode::ICmp, p as u16).unwrap();
                let (base, _, m) = const_operand(func, masked, And, 0).unwrap();
                assert_eq!((base, m, c), (x, keep, target));
            }
            verify_module(&module).unwrap();
        }
    }

    #[test]
    fn subsumed_eq_ne_comparisons() {
        use ICmpPred::{Eq, Ne};
        use Opcode::{And, Or};

        for (op, lp, rp, a, b, expected_pred, expected_c) in [
            (And, Eq, Ne, 0x5c, 0xffff_ffff, Eq, 0x5c),
            (And, Ne, Eq, 0xffff_ffff, 0x5c, Eq, 0x5c),
            (Or, Ne, Eq, 0x5c, 0x2f, Ne, 0x5c),
            (Or, Eq, Ne, 0x2f, 0x5c, Ne, 0x5c),
        ] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
            let id = mb.declare_function("sub", vec![TypeId::I32], vec![TypeId::I1], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let x = f.param(0);
            let ca = f.const_int(TypeId::I32, a);
            let cb = f.const_int(TypeId::I32, b);
            let lhs = f.icmp(lp, x, ca);
            let rhs = f.icmp(rp, x, cb);
            let out = f.binop(op, InstFlags::NONE, lhs, rhs);
            f.ret(&[out]);
            f.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let func = module.defined_func_mut(id).unwrap();
            assert!(super::super::fold_cmp_pairs(func));
            let (got_x, _, got_c) =
                const_operand(func, out, Opcode::ICmp, expected_pred as u16).unwrap();
            assert_eq!((got_x, got_c), (x, expected_c));
            verify_module(&module).unwrap();
        }
    }
}
