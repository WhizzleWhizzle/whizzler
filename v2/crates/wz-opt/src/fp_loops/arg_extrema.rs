//! Carry the key alongside the index in a read-only argmin or argmax.
//! The winning index is initially zero and thereafter either unchanged
//! or the current in-range counter. The winning load is therefore safe
//! on entry and its value cannot change between iterations.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, insert_const_int_before, replace_use_in_inst};

const I: TypeId = TypeId::I64;

pub(crate) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<(InstId, ValueId, ValueId, ValueId)> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let start = f.blocks[pre.index()].last_inst;
    let top = f.insts[f.blocks[back.index()].last_inst.index()].op == Jump;
    let test_bb = if top { h } else { back };
    let (test, len, enter, exit) = sparse_store::branch(f, test_bb, ICmpPred::Slt)?;
    let guard = if top { enter } else { h };
    let checked = guard != back;
    if lp.blocks.len() != 1 + top as usize + checked as usize
        || !lp.blocks.contains(&guard)
        || lp.blocks.contains(&exit)
        || (top && g.preds(guard) != [h])
        || (!top && enter != h)
        || (checked && g.preds(back) != [guard])
        || g.preds(h).len() != 2
        || f.insts[start.index()].op != Jump
        || [pre, h, guard, back]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let next = if top { incoming(f, def(f, test)?, back)? } else { test };
    let (iv, one) = binary_args(f, next, Add)?;
    let (size, 64) = const_int_of(f, len)? else {
        return None;
    };
    if (top && test != iv)
        || !(2..=1 << 60).contains(&size)
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let carried = |v, init| {
        let p = def(f, v)?;
        (p.op == Phi
            && p.ops_len == 4
            && f.inst_links[f.value_meta(v)?.def as usize].block == h
            && const_int_of(f, incoming(f, p, pre)?)? == (init, 64))
            .then_some(())?;
        incoming(f, p, back)
    };
    let idx = if checked {
        let (idx, n, pass, fail) = sparse_store::branch(f, guard, ICmpPred::Ult)?;
        if pass != back || lp.blocks.contains(&fail) || const_int_of(f, n)? != (size, 64) {
            return None;
        }
        idx
    } else {
        f.block_insts(h)
            .map(|id| f.insts[id.index()])
            .take_while(|i| i.op == Phi)
            .find(|i| carried(i.result, 0).is_some())?
            .result
    };
    let winner = carried(idx, 0)?;
    let choose = def(f, winner)?;
    let &[c, a, b] = f.inst_raw_operands(&choose) else {
        return None;
    };
    if carried(iv, 1)? != next
        || choose.op != Select
        || a != iv.raw()
        || b != idx.raw()
        || f.inst_links[f.value_meta(winner)?.def as usize].block != back
    {
        return None;
    }
    let cond = ValueId::new(c);
    let (new, old) = binary_args(f, cond, ICmp)?;
    let read = |key, block| {
        let load = def(f, key)?;
        let &[ptr, 8] = f.inst_raw_operands(&load) else {
            return None;
        };
        if load.op != Load
            || load.aux != 0
            || f.value_type(key)? != I
            || f.inst_links[f.value_meta(key)?.def as usize].block != block
        {
            return None;
        }
        array_index_8(f, ValueId::new(ptr))
    };
    let (base, i) = read(new, guard).or_else(|| read(new, back))?;
    if i != iv || read(old, back)? != (base, idx) {
        return None;
    }
    let m = f.value_meta(base)?;
    if !m.flags.contains(ValueFlags::IS_PARAM)
        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
    {
        return None;
    }
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if inst.flags != InstFlags::NONE
                || !matches!(
                    inst.op,
                    Phi | Add
                        | Shl
                        | PtrOffset
                        | Load
                        | ICmp
                        | Select
                        | Branch
                        | Jump
                        | ConstInt
                        | ConstZero
                )
            {
                return None;
            }
        }
    }
    let seed = before(f, start, Load, I, &[base.raw(), 8], 0);
    let key = before(
        f,
        f.blocks[h.index()].first_inst,
        Phi,
        I,
        &[pre.raw(), seed.raw()],
        0,
    );
    let cmp = InstId::new(f.values[cond.index()].def);
    replace_use_in_inst(f, cmp, old, key);
    let updated = before(
        f,
        f.blocks[back.index()].last_inst,
        Select,
        I,
        &[c, new.raw(), key.raw()],
        0,
    );
    add_edge(f, key, back, updated);
    if checked {
        let end = f.blocks[guard.index()].last_inst;
        let cond = ValueId::new(f.inst_raw_operands(&f.insts[end.index()])[0]);
        let yes = insert_const_int_before(f, end, TypeId::I1, 1);
        replace_use_in_inst(f, end, cond, yes);
    }
    Some((InstId::new(f.values[key.index()].def), key, seed, updated))
}

// Clamped neighbor windows have an interior case with a center seed
// and two adjacent keys. Preserve the seed on ties, then the first
// winning neighbor. Edge windows and failed checks stay scalar.
pub(super) fn neighbors(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::{rename_phi_pred, replace_terminator_target};
    use Opcode::*;
    use wz_ir::FunctionBuilder;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 3 || g.preds(h).len() != 2 {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&b| b != back)?;
    let (first, end, enter, out) = sparse_store::branch(f, pre, ICmpPred::Slt)?;
    let (j, n, mid, fail) = sparse_store::branch(f, h, ICmpPred::Ult)?;
    let (k, bound, ok, bad) = sparse_store::branch(f, mid, ICmpPred::Ult)?;
    let (next, stop, again, exit) = sparse_store::branch(f, back, ICmpPred::Slt)?;
    let (i, unit) = binary_args(f, next, Add)?;
    let (x, off) = binary_args(f, j, Add)?;
    let (base, best) = binary_args(f, k, Add)?;
    let (size, 64) = const_int_of(f, n)? else {
        return None;
    };
    if h != enter
        || [pre, h, mid, back].contains(&out)
        || h != again
        || out != exit
        || n != bound
        || end != stop
        || x != i
        || base != off
        || ok != back
        || g.preds(back) != [mid]
        || g.preds(mid) != [h]
        || !lp.blocks.contains(&mid)
        || [bad, fail, pre, out].iter().any(|b| lp.blocks.contains(b))
        || !(3..=1 << 52).contains(&size)
        || const_int_of(f, unit)? != (1, 64)
        || [pre, h, mid, back, out]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || def(f, first)?.op != Select
        || def(f, end)?.op != Select
    {
        return None;
    }
    let carry = |v| {
        let p = def(f, v)?;
        if p.op != Phi || p.ops_len != 4 || f.inst_links[f.value_meta(v)?.def as usize].block != h {
            return None;
        }
        Some((incoming(f, p, pre)?, incoming(f, p, back)?))
    };
    if carry(i)? != (first, next) {
        return None;
    }
    let (seed, win) = carry(best)?;
    let sel = def(f, win)?;
    let &[cond, l, r] = f.inst_raw_operands(&sel) else {
        return None;
    };
    if sel.op != Select || l != i.raw() || r != best.raw() {
        return None;
    }
    let cmp = ValueId::new(cond);
    let pred = ICmpPred::from_u16(def(f, cmp)?.aux)?;
    if !matches!(
        pred,
        ICmpPred::Slt | ICmpPred::Sgt | ICmpPred::Ult | ICmpPred::Ugt
    ) {
        return None;
    }
    let (left, right) = binary_args(f, cmp, ICmp)?;
    let read = |v| {
        let load = def(f, v)?;
        let &[p, 8] = f.inst_raw_operands(&load) else {
            return None;
        };
        if load.op != Load || load.aux != 0 || f.value_type(v) != Some(I) {
            return None;
        }
        array_index_8(f, ValueId::new(p))
    };
    let (src, a) = read(left)?;
    let outside = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if a != j || read(right)? != (src, k) || !outside(src) || !outside(off) {
        return None;
    }
    let result = f.insts[f.blocks[out.index()].first_inst.index()];
    if result.op != Phi
        || incoming(f, result, back)? != win
        || incoming(f, result, pre)? != seed
        || f.block_insts(out)
            .nth(1)
            .is_some_and(|id| f.insts[id.index()].op == Phi)
    {
        return None;
    }
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let ins = f.insts[id.index()];
            if ins.flags != InstFlags::NONE {
                return None;
            }
            match ins.op {
                Phi if ins.result == i || ins.result == best => (),
                Load if ins.result == left || ins.result == right => (),
                PtrOffset | Add | Shl | Select | ICmp | Branch | ConstInt | ConstZero => (),
                _ => return None,
            }
        }
    }
    let guard = f.create_block();
    let fast = f.create_block();
    replace_terminator_target(f, pre, h, guard);
    rename_phi_pred(f, h, pre, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let one = b.const_int(I, 1);
    let three = b.const_int(I, 3);
    let second = b.add(first, one);
    let centered = b.icmp(ICmpPred::Eq, second, seed);
    let length = b.sub(end, first);
    let three_keys = b.icmp(ICmpPred::Eq, length, three);
    let window = b.binop(And, InstFlags::NONE, centered, three_keys);
    let start = b.add(off, first);
    let bound = b.const_int(I, size - 2);
    let valid = b.icmp(ICmpPred::Ult, start, bound);
    let use_window = b.binop(And, InstFlags::NONE, window, valid);
    b.branch(use_window, fast, h);
    b.switch_to_block(fast);
    let offset = b.binop(Shl, InstFlags::NONE, start, three);
    let addr = b.ptr_offset(src, offset);
    let [a, c, d] = [0, 8, 16].map(|k| {
        let bytes = b.const_int(I, k);
        let ptr = b.ptr_offset(addr, bytes);
        b.load(ptr, I, 8)
    });
    let right = b.add(second, one);
    let lt = b.icmp(pred, a, c);
    let key = b.select(lt, a, c);
    let idx = b.select(lt, first, seed);
    let gt = b.icmp(pred, d, key);
    let selected = b.select(gt, right, idx);
    b.jump(out);
    add_edge(f, result.result, fast, selected);
    Some(())
}
