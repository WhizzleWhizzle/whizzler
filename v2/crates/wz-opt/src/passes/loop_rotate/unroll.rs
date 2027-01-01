//! Four-way expansion for small, scalar counter updates and prefix scans.
//! Never speculate a memory operation across a check or across another lane.
//! The scalar loop remains the single source of truth for tails and errors.

use super::*;
use crate::analysis::LoopInfo;
use crate::passes::util::const_int_of;
use wz_ir::{FunctionBuilder, ICmpPred, TypeId};

mod bounded_extremum;
mod byte_lut;
mod forward_store;
mod masked_scan;

fn def(f: &Function, v: ValueId) -> Option<(InstId, Inst)> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    let i = f.insts[id.index()];
    (i.flags == InstFlags::NONE).then_some((id, i))
}

fn emit(f: &mut Function, site: InstId, op: Opcode, ty: TypeId, aux: u16, args: &[u32]) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(args);
    let id = f.insert_inst_before(
        site,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux,
            result,
            ops_start,
            ops_len,
        },
    );
    f.values[result.index()].def = id.raw();
    result
}

const WIDTH: u128 = 4;

struct State {
    id: InstId,
    value: ValueId,
    initial: ValueId,
    next: ValueId,
}

pub(super) fn counter_loop(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<()> {
    if lp.blocks.len() == 5 {
        return bounded_extremum::shorten(f, cfg, lp).or_else(|| masked_scan::run(f, cfg, dom, lp));
    }
    if (3..=4).contains(&lp.blocks.len()) && masked_scan::run(f, cfg, dom, lp).is_some() {
        return Some(());
    }
    if lp.blocks.len() == 2 && forward_store::run(f, cfg, lp).is_some() {
        return Some(());
    }
    let head = lp.header;
    let pre = lp.preheader?;
    let [latch] = *lp.latches.as_slice() else {
        return None;
    };
    if !(2..=4).contains(&lp.blocks.len())
        || cfg.preds(head).len() != 2
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let mut header = f.block_insts(head).peekable();
    let mut state = Vec::new();
    while let Some(id) = header.next_if(|id| f.insts[id.index()].op == Opcode::Phi) {
        let phi = f.insts[id.index()];
        if phi.ops_len != 4 || state.len() == 2 {
            return None;
        }
        let inputs = f.phi_incomings(&phi);
        let get = |bb| inputs.iter().find(|x| x.0 == bb).map(|x| x.1);
        state.push(State {
            id,
            value: phi.result,
            initial: get(pre)?,
            next: get(latch)?,
        });
    }
    let cmp = f.insts[header.next()?.index()];
    let br = f.insts[header.next()?.index()];
    if header.next().is_some()
        || cmp.op != Opcode::ICmp
        || cmp.aux != ICmpPred::Ult as u16
        || br.op != Opcode::Branch
    {
        return None;
    }
    let [cond, yes, no] = *f.inst_raw_operands(&br) else {
        return None;
    };
    if cond != cmp.result.raw() || lp.blocks.contains(&BlockId::new(no)) {
        return None;
    }
    let [idx, end] = *f.inst_raw_operands(&cmp) else {
        return None;
    };
    let end = ValueId::new(end);
    let iv = state.iter().find(|s| s.value.raw() == idx)?;
    let ty = f.value_type(iv.value)?;
    let bound = f.value_meta(end)?;
    if ty != TypeId::I64
        || (!bound.flags.contains(ValueFlags::IS_PARAM)
            && !dom.dominates(f.inst_links[bound.def as usize].block, pre))
    {
        return None;
    }
    let step = f.value_meta(iv.next)?;
    if step.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[step.def as usize].block != latch {
        return None;
    }
    let add = f.insts[step.def as usize];
    if add.op != Opcode::Add {
        return None;
    }
    let [base, one] = *f.inst_raw_operands(&add) else {
        return None;
    };
    if base != idx || const_int_of(f, ValueId::new(one))?.0 != 1 {
        return None;
    }
    if lp.blocks.len() == 2
        && state.len() == 1
        && yes == latch.raw()
        && cfg.preds(latch) == [head]
        && (add.flags == InstFlags::NONE || add.flags == InstFlags::NUW)
        && byte_lut::run(f, dom, lp, iv, end).is_some()
    {
        return Some(());
    }
    if add.flags != InstFlags::NONE {
        return None;
    }

    // A linear chain of zero, one or two cold guards followed by all writes.
    // Reject early side effects: a failed lane must be safe to enter again.
    let mut body = Vec::new();
    let mut prev = head;
    let mut bb = BlockId::new(yes);
    let mut loads = 0;
    let mut stores = 0;
    for _ in 1..lp.blocks.len() {
        if bb == head || !lp.blocks.contains(&bb) || cfg.preds(bb) != [prev] {
            return None;
        }
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if body.len() >= 20 || inst.flags != InstFlags::NONE {
                return None;
            }
            let ops = f.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Branch if bb != latch => {
                    let [_, good, bad] = *ops else { return None };
                    if lp.blocks.contains(&BlockId::new(bad)) || !f.blocks[bad as usize].cold {
                        return None;
                    }
                    prev = bb;
                    bb = BlockId::new(good);
                }
                Opcode::Jump if bb == latch && ops == [head.raw()] => break,
                Opcode::Store if bb == latch => stores += 1,
                Opcode::Load => loads += 1,
                Opcode::ICmp if inst.aux == ICmpPred::Ult as u16 => {}
                Opcode::Add | Opcode::PtrOffset | Opcode::Shl | Opcode::LShr | Opcode::And => {}
                _ => return None,
            }
            if ops[0] == cond || (inst.op != Opcode::Branch && ops.get(1) == Some(&cond)) {
                return None;
            }
            body.push(inst);
        }
    }
    if bb != latch || loads == 0 || stores == 0 || stores > 2 {
        return None;
    }
    // Require a single scaled, contiguous access driven by the index.
    // This lets all four copies share the first address, with fixed byte offsets.
    let [shift, ptr, ..] = body.as_slice() else {
        return None;
    };
    if shift.op != Opcode::Shl
        || ptr.op != Opcode::PtrOffset
        || f.inst_raw_operands(shift)[0] != idx
        || f.inst_raw_operands(ptr)[1] != shift.result.raw()
        || state
            .iter()
            .any(|s| s.value.raw() == f.inst_raw_operands(ptr)[0])
        || body.last()?.result != iv.next
    {
        return None;
    }
    let scale = const_int_of(f, ValueId::new(f.inst_raw_operands(shift)[1]))?.0;
    if scale > 3 {
        return None;
    }
    for inst in &body[2..body.len() - 1] {
        let mut invalid = false;
        for_each_inst_value_use(f, inst, |v| invalid |= v == iv.value || v == shift.result);
        if invalid {
            return None;
        }
    }
    let stride = 1 << scale;
    if lp.blocks.len() == 2 {
        // A fixed multiple of four needs neither a new guard nor a remainder.
        // Keep both the running prefix and index threaded through every copy.
        let count = const_int_of(f, end)?.0;
        let acc = state.iter().find(|s| s.value != iv.value)?;
        let [_, _, load, store, sum, _] = body.as_slice() else {
            return None;
        };
        if count < 16
            || count % WIDTH != 0
            || const_int_of(f, iv.initial)?.0 != 0
            || load.op != Opcode::Load
            || store.op != Opcode::Store
            || sum.op != Opcode::Add
            || f.inst_raw_operands(load)[0] != ptr.result.raw()
            || f.inst_raw_operands(store)[..2] != [ptr.result.raw(), acc.value.raw()]
            || f.inst_raw_operands(sum) != [acc.value.raw(), load.result.raw()]
            || sum.result != acc.next
            || f.value_type(load.result)? != TypeId::I64
            || stride != 8
        {
            return None;
        }
        expand_scan(f, lp, iv, acc, ptr.result, *load, *store);
    } else {
        if state.len() != 1 || loads < 2 {
            return None;
        }
        expand_checked(f, pre, head, latch, iv, end, ty, &body, stride);
    }
    Some(())
}

fn set_inputs(
    f: &mut Function,
    state: &State,
    pre: BlockId,
    start: ValueId,
    latch: BlockId,
    next: ValueId,
) {
    let (start, len) = f.push_operands(&[pre.raw(), start.raw(), latch.raw(), next.raw()]);
    let phi = &mut f.insts[state.id.index()];
    phi.ops_start = start;
    phi.ops_len = len;
}

type Values = FxHashMap<ValueId, ValueId>;

fn mapped(map: &Values, v: ValueId) -> ValueId {
    map.get(&v).copied().unwrap_or(v)
}

/// Only the whitelisted instructions reach here. Alignment is an immediate.
fn copy_op(b: &mut FunctionBuilder<'_>, map: &mut Values, src: Inst) {
    let ops = b.func().inst_raw_operands(&src);
    let a = mapped(map, ValueId::new(ops[0]));
    let rhs = mapped(map, ValueId::new(ops[1]));
    let val = match src.op {
        Opcode::Store => {
            b.store(a, rhs, ops[2]);
            return;
        }
        Opcode::Load => b.load(a, b.func().value_type(src.result).unwrap(), ops[1]),
        Opcode::PtrOffset => b.ptr_offset(a, rhs),
        Opcode::ICmp => b.icmp(
            ICmpPred::from_u16(src.aux).expect("validated predicate"),
            a,
            rhs,
        ),
        Opcode::Select => {
            let other = mapped(map, ValueId::new(ops[2]));
            b.select(a, rhs, other)
        }
        _ => b.binop(src.op, src.flags, a, rhs),
    };
    map.insert(src.result, val);
}

fn expand_scan(
    f: &mut Function,
    lp: &LoopInfo,
    iv: &State,
    acc: &State,
    first: ValueId,
    load: Inst,
    store: Inst,
) {
    let latch = lp.latches[0];
    let pre = lp.preheader.unwrap();
    let load_align = f.inst_raw_operands(&load)[1];
    let store_align = f.inst_raw_operands(&store)[2];
    unlink_inst_clean(f, f.blocks[latch.index()].last_inst);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(latch);
    // These are distinct adjacent words. Reassociating wrapping sums reduces
    // the loop-carried dependency from four additions to one.
    let [p1, p2, p3] = [8, 16, 24].map(|off| {
        let n = b.const_int(TypeId::I64, off);
        b.ptr_offset(first, n)
    });
    let [x1, x2, x3] = [p1, p2, p3].map(|p| b.load(p, TypeId::I64, load_align));
    let lo = b.add(load.result, x1);
    let hi = b.add(x2, x3);
    let sum = b.add(lo, hi);
    let at2 = b.add(acc.value, lo);
    let at3 = b.add(at2, x2);
    b.store(p1, acc.next, store_align);
    b.store(p2, at2, store_align);
    b.store(p3, at3, store_align);
    let next = b.add(acc.value, sum);
    let four = b.const_int(TypeId::I64, WIDTH);
    let index = b.add(iv.value, four);
    b.jump(lp.header);
    set_inputs(f, iv, pre, iv.initial, latch, index);
    set_inputs(f, acc, pre, acc.initial, latch, next);
}

#[allow(clippy::too_many_arguments)]
fn expand_checked(
    f: &mut Function,
    pre: BlockId,
    head: BlockId,
    latch: BlockId,
    iv: &State,
    end: ValueId,
    ty: TypeId,
    body: &[Inst],
    stride: u128,
) {
    unlink_inst_clean(f, f.blocks[pre.index()].last_inst);
    let mut b = FunctionBuilder::new(f);
    let fast = b.create_block();
    let tail = b.create_block();
    b.switch_to_block(pre);
    // i < end.saturating_sub(3) proves all four indices are in the
    // original iteration space, including when end is the largest integer.
    let three = b.const_int(ty, WIDTH - 1);
    let zero = b.const_int(ty, 0);
    let short = b.icmp(ICmpPred::Ult, end, three);
    let reduced = b.binop(Opcode::Sub, InstFlags::NONE, end, three);
    let limit = b.select(short, zero, reduced);
    let enter = b.icmp(ICmpPred::Ult, iv.initial, limit);
    b.branch(enter, fast, tail);
    b.switch_to_block(fast);
    let (phi, base) = b.phi(ty, &[(pre, iv.initial)]);
    let mut resume = vec![(pre, iv.initial)];
    let mut values = Values::default();
    values.insert(iv.value, base);
    copy_op(&mut b, &mut values, body[0]);
    copy_op(&mut b, &mut values, body[1]);
    let first = values[&body[1].result];
    for lane in 0..WIDTH {
        values.clear();
        let addr = if lane == 0 {
            first
        } else {
            let off = b.const_int(ty, lane * stride);
            b.ptr_offset(first, off)
        };
        values.insert(body[1].result, addr);
        // Compute the exact failed index only on a slow edge. No replay of
        // earlier successful lanes, even if all of them hit the same counter.
        let retry = b.create_block();
        let work = b.current_block();
        b.switch_to_block(retry);
        let delta = b.const_int(ty, lane);
        let index = b.add(base, delta);
        resume.push((retry, index));
        b.jump(tail);
        b.switch_to_block(work);
        for &inst in &body[2..body.len() - 1] {
            if inst.op == Opcode::Branch {
                let cond = mapped(&values, ValueId::new(b.func().inst_raw_operands(&inst)[0]));
                let work = b.create_block();
                b.branch(cond, work, retry);
                b.switch_to_block(work);
            } else {
                copy_op(&mut b, &mut values, inst);
            }
        }
    }
    let step = b.const_int(ty, WIDTH);
    let i = b.add(base, step);
    let last = b.current_block();
    b.add_phi_incoming(phi, last, i);
    let more = b.icmp(ICmpPred::Ult, i, limit);
    b.branch(more, fast, tail);
    resume.push((last, i));
    b.switch_to_block(tail);
    let (_, start) = b.phi(ty, &resume);
    b.jump(head);
    set_inputs(f, iv, tail, start, latch, iv.next);
}

#[cfg(test)]
mod recurrence_tests;
