//! Reduce the latency of a carried integer minimum or maximum. Reorder
//! only exact integer comparisons, and handle wrapping increments explicitly.
use super::*;
use crate::passes::util::{const_int_of, insert_const_int_before};
use Opcode::*;

const I: TypeId = TypeId::I64;

fn extremum(f: &Function, v: ValueId) -> Option<(ICmpPred, ValueId, ValueId)> {
    let op = def(f, v)?;
    if op.op != Select || op.flags != InstFlags::NONE || f.value_type(v)? != I {
        return None;
    }
    let &[c, l, r] = f.inst_raw_operands(&op) else {
        return None;
    };
    let (x, y) = binary_args(f, ValueId::new(c), ICmp)?;
    let pred = ICmpPred::from_u16(def(f, ValueId::new(c))?.aux)?;
    (matches!(pred, ICmpPred::Slt | ICmpPred::Sgt) && l == x.raw() && r == y.raw())
        .then_some((pred, x, y))
}

fn compare(f: &mut Function, id: InstId, p: ICmpPred, a: ValueId, b: ValueId) -> ValueId {
    before(f, id, ICmp, TypeId::I1, &[a.raw(), b.raw()], p as u16)
}
fn select(f: &mut Function, id: InstId, c: ValueId, a: ValueId, b: ValueId) -> ValueId {
    before(f, id, Select, I, &[c.raw(), a.raw(), b.raw()], 0)
}

pub(super) fn fold(f: &mut Function, id: InstId, allow_wrapping_incr: bool) -> Option<()> {
    let op = f.insts[id.index()];
    let bb = f.inst_links[id.index()].block;
    let &[test, l, r] = f.inst_raw_operands(&op) else {
        return None;
    };
    let [test, x, inner] = [test, l, r].map(ValueId::new);
    let (v, incr) = if let Some((v, step)) = binary_args(f, inner, Add) {
        if const_int_of(f, step)? != (1, 64) {
            return None;
        }
        (v, Some(step))
    } else {
        (inner, None)
    };
    let (pred, a, carry) = extremum(f, v)?;
    let phi = def(f, carry)?;
    if phi.op != Phi || f.inst_links[f.value_meta(carry)?.def as usize].block != bb {
        return None;
    }
    let update = incoming(f, phi, bb)?;
    let direct = update == op.result;
    if !direct && binary_args(f, update, Add)?.1 != op.result {
        return None;
    }
    let (c, t, n) = if let Some((outer, _, _)) = extremum(f, op.result) {
        if pred != outer {
            return None;
        }
        if let Some(one) = incr {
            if !allow_wrapping_incr || !direct || pred != ICmpPred::Slt {
                return None;
            }
            // min(x, min(a,carry)+1). Clamp each increment at x before
            // it can overflow, then restore MIN for the one wrapping case.
            let max = insert_const_int_before(f, id, I, i64::MAX as u128);
            let min = insert_const_int_before(f, id, I, 1 << 63);
            let small = compare(f, id, pred, a, x);
            let plus = before(f, id, Add, I, &[a.raw(), one.raw()], 0);
            let limit = select(f, id, small, plus, x);
            let less = compare(f, id, pred, carry, limit);
            let step = before(f, id, Add, I, &[carry.raw(), one.raw()], 0);
            let result = select(f, id, less, step, limit);
            let m = compare(f, id, ICmpPred::Eq, a, max);
            let p = compare(f, id, ICmpPred::Eq, carry, max);
            let wrap = before(f, id, And, TypeId::I1, &[m.raw(), p.raw()], 0);
            (wrap, min, result)
        } else {
            // min(x,min(a,carry)) = min(min(x,a),carry).
            let order = compare(f, id, pred, x, a);
            let local = select(f, id, order, x, a);
            (compare(f, id, pred, local, carry), local, carry)
        }
    } else {
        if !direct || incr.is_some() || def(f, test)?.op != ICmp {
            return None;
        }
        // A forced update uses the extreme as its threshold, so even
        // equality takes the local result. Require a fully defined seed
        // and a recurrence fed only by ordinary integer loads.
        let (diag, k) = binary_args(f, x, Add)?;
        const_int_of(f, k)?;
        let prev = def(f, diag)?;
        if prev.op != Phi
            || phi.ops_len != 4
            || prev.ops_len != 4
            || incoming(f, prev, bb)? != a
            || def(f, a)?.op != Load
            || f.inst_links[f.value_meta(diag)?.def as usize].block != bb
        {
            return None;
        }
        let (entry, init) = f.phi_incomings(&phi).into_iter().find(|(b, _)| *b != bb)?;
        if incoming(f, prev, entry)? != init
            || !matches!(def(f, init)?.op, Load | ConstInt | ConstZero)
        {
            return None;
        }
        let extreme = insert_const_int_before(
            f,
            id,
            I,
            if pred == ICmpPred::Slt {
                1 << 63
            } else {
                i64::MAX as u128
            },
        );
        let limit = select(f, id, test, extreme, a);
        let local = select(f, id, test, x, a);
        (compare(f, id, pred, carry, limit), carry, local)
    };
    let args = f.push_operands(&[c.raw(), t.raw(), n.raw()]);
    (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = args;
    Some(())
}
