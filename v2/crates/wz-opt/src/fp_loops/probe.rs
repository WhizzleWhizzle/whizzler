//! Batch the rejection test of a pure strided minimum search. The
//! threshold and its payloads are unchanged on a miss. If any lower
//! bound passes, replay *one* iteration in the original loop, retaining
//! its conditional loads, signed wraparound, tie rule and side values.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const WIDTH: usize = 12;

#[path = "probe/filter.rs"]
pub(super) mod filter;

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 4
        || g.preds(h).len() != 2
        || h.index() == 0
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, step) = args(f, next, Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if !(64..=0x7fff_ffff).contains(&n)
        || const_int_of(f, step)? != (1, 64)
        || again != h
        || lp.blocks.contains(&out)
    {
        return None;
    }
    let (square, best, hit, miss) = branch(f, h, ICmpPred::Slt)?;
    if [hit, miss].into_iter().any(|b| {
        b == h || b == back || !lp.blocks.contains(&b) || g.preds(b) != [h] || g.succs(b) != [back]
    }) || g.preds(back).len() != 2
        || f.blocks[miss.index()].first_inst != f.blocks[miss.index()].last_inst
    {
        return None;
    }
    // Stop at the first potential hit and replay it in the original loop.
    // No subsequent probe executes until the threshold is up to date.
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if inst.flags != InstFlags::NONE
                || (inst.op == Load && inst.aux != 0)
                || !matches!(
                    inst.op,
                    Phi | Load | Shl | PtrOffset | Add | Sub | Mul | ICmp | Select | Jump | Branch
                )
            {
                return None;
            }
        }
    }
    let (a, b) = args(f, square, Mul)?;
    let (val, origin) = args(f, a, Sub)?;
    let load = def(f, val)?;
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    if a != b
        || load.op != Load
        || f.value_type(val)? != I
        || f.inst_links[f.value_meta(val)?.def as usize].block != h
    {
        return None;
    }
    let (base, bytes) = args(f, ValueId::new(ptr), PtrOffset)?;
    let (index, shift) = args(f, bytes, Shl)?;
    let (v, stride) = args(f, index, Shl)?;
    if v != iv
        || const_int_of(f, shift)? != (3, 64)
        || !matches!(const_int_of(f, stride), Some((1..=3, 64)))
    {
        return None;
    }
    for value in [base, origin] {
        let m = f.value_meta(value)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let mut carry = Vec::new();
    for id in f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Phi)
    {
        let phi = f.insts[id.index()];
        if f.value_type(phi.result)? != I || phi.ops_len != 4 || carry.len() >= 4 {
            return None;
        }
        let exit = incoming(f, phi, back)?;
        if phi.result == iv {
            if exit != next {
                return None;
            }
        } else {
            let join = def(f, exit)?;
            if join.op != Phi
                || f.inst_links[f.value_meta(exit)?.def as usize].block != back
                || incoming(f, join, miss)? != phi.result
            {
                return None;
            }
            if phi.result == best {
                let updated = def(f, incoming(f, join, hit)?)?;
                if updated.op != Select || f.inst_raw_operands(&updated)[2] != best.raw() {
                    return None;
                }
            }
        }
        carry.push((id, phi.result, incoming(f, phi, pre)?, exit));
    }
    let driver = carry.iter().position(|&(_, v, _, _)| v == iv)?;
    let threshold = carry.iter().position(|&(_, v, _, _)| v == best)?;
    if driver == threshold {
        return None;
    }
    let scale_bits = const_int_of(f, stride)?.0;
    let check = f.create_block();
    let probes: [_; WIDTH] = std::array::from_fn(|_| f.create_block());
    let resume: [_; WIDTH] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    replace_terminator_target(f, back, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let rolling: Vec<_> = carry
        .iter()
        .map(|&(_, _, x, y)| b.phi(I, &[(pre, x), (back, y)]))
        .collect();
    let i = rolling[driver].1;
    let key = rolling[threshold].1;
    // Leave at least one original trip to define every live-out.
    let bound = b.const_int(I, n - WIDTH as u128);
    let enough = b.icmp(ICmpPred::Slt, i, bound);

    let bits = b.const_int(I, 3);
    let scale = b.const_int(I, scale_bits);
    // Factor the common byte address so the other probes can use
    // immediate load offsets. All shifts and adds wrap modulo 2^64.
    let index = b.binop(Shl, InstFlags::NONE, i, scale);
    let offset = b.binop(Shl, InstFlags::NONE, index, bits);
    let start = b.ptr_offset(base, offset);
    let size = b.const_int(I, WIDTH as u128);
    let step = b.add(i, size);
    b.branch(enough, probes[0], h);
    let mut indices = Vec::with_capacity(WIDTH);
    for (k, bb) in probes.into_iter().enumerate() {
        b.switch_to_block(bb);
        let offset = b.const_int(I, (k as u128) << (scale_bits + 3));
        let p = b.ptr_offset(start, offset);
        let cell = b.load(p, I, 8);
        let d = b.sub(cell, origin);
        let distance = b.mul(d, d);
        let take = b.icmp(ICmpPred::Slt, distance, key);
        b.branch(take, resume[k], probes.get(k + 1).copied().unwrap_or(check));
        b.set_branch_weight(bb, 1, 16);
        b.switch_to_block(resume[k]);
        let k_value = b.const_int(I, k as u128);
        indices.push(b.add(i, k_value));
        b.jump(h);
    }
    for (k, &(id, value)) in rolling.iter().enumerate() {
        b.add_phi_incoming(
            id,
            probes[WIDTH - 1],
            if k == driver { step } else { value },
        );
    }
    for (k, ((id, ..), (_, value))) in carry.into_iter().zip(rolling).enumerate() {
        let mut words = vec![check.raw(), value.raw()];
        for (bb, &idx) in resume.iter().zip(&indices) {
            words.extend([bb.raw(), if k == driver { idx.raw() } else { value.raw() }]);
        }
        let ops = f.push_operands(&words);
        (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
    }
    f.branch_weights.retain(|&(bb, _, _)| bb != back);
    Some(())
}

// Short-circuit a run of misses in a conditional range update. A hit
// may write the next cell or take an exception. Give each probe a real
// control edge, so even a faulting or uninitialized later element is
// never read early. Replay the first hit and the final trip in full.
pub(super) fn skip_range(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    initialized: Option<&Module>,
    arch: wz_target::Arch,
) -> Option<()> {
    use Opcode::*;
    const GROUP: usize = 12;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() < 5
        || g.preds(h).len() != 2
        || h.index() == 0
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, unit) = args(f, next, Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if !(64..=1 << 30).contains(&n)
        || again != h
        || lp.blocks.contains(&out)
        || const_int_of(f, unit)? != (1, 64)
    {
        return None;
    }
    let (value, low, upper, miss) = branch(f, h, ICmpPred::Sgt)?;
    if !lp.blocks.contains(&upper)
        || g.preds(upper) != [h]
        || f.block_insts(upper).count() != 2
        || f.insts[f.blocks[upper.index()].first_inst.index()].op != ICmp
    {
        return None;
    }
    let (same, high, hit, large) = branch(f, upper, ICmpPred::Sle)?;
    if same != value || !lp.blocks.contains(&hit) {
        return None;
    }
    for (bb, from) in [(miss, h), (large, upper)] {
        if !lp.blocks.contains(&bb)
            || g.preds(bb) != [from]
            || g.succs(bb) != [back]
            || f.blocks[bb.index()].first_inst != f.blocks[bb.index()].last_inst
            || f.insts[f.blocks[bb.index()].last_inst.index()].op != Jump
        {
            return None;
        }
    }
    let (lo, 64) = const_int_of(f, low)? else {
        return None;
    };
    let (hi, 64) = const_int_of(f, high)? else {
        return None;
    };
    if (lo as i64) >= (hi as i64) {
        return None;
    }
    let first = (lo as u64).wrapping_add(1) as u128;
    let len = (hi as u64).wrapping_sub(lo as u64) as u128;
    let load = def(f, value)?;
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    if load.op != Load
        || load.aux != 0
        || f.value_type(value)? != I
        || f.inst_links[f.value_meta(value)?.def as usize].block != h
    {
        return None;
    }
    let (base, index) = array_index_8(f, ValueId::new(ptr))?;
    let m = f.value_meta(base)?;
    if index != iv
        || (!m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block))
    {
        return None;
    }
    let mut carry = Vec::new();
    for bb in [h, back] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Phi if bb == h => {
                    if f.value_type(i.result)? != I || i.ops_len != 4 || carry.len() >= 4 {
                        return None;
                    }
                    let init = incoming(f, i, pre)?;
                    let update = incoming(f, i, back)?;
                    if i.result == iv {
                        if update != next || const_int_of(f, init)? != (0, 64) {
                            return None;
                        }
                    } else {
                        let join = def(f, update)?;
                        if join.op != Phi
                            || f.inst_links[f.value_meta(update)?.def as usize].block != back
                            || incoming(f, join, miss)? != i.result
                            || incoming(f, join, large)? != i.result
                        {
                            return None;
                        }
                    }
                    carry.push((id, i.result, init, update));
                }
                Load if i.result == value => (),
                Phi | Shl | PtrOffset | Add | Sub | ICmp | Branch | ConstInt | ConstZero => (),
                _ => return None,
            }
        }
    }
    let driver = carry.iter().position(|&(_, v, _, _)| v == iv)?;
    if let Some(module) = initialized {
        use super::sparse_store::initialized::available;
        // Pack one bit for each matching lane. Consume matches in order.
        // This is legal only when a hit cannot turn a later miss into a hit.
        if !n.is_multiple_of(8) || f.aux_shuffles.len() > u16::MAX as usize - 3 {
            return None;
        }
        let readable = available(f, g, module, h, base, n).is_some()
            || (n <= (u64::MAX / 8) as u128
                && super::scan::proven_readable_bytes(f, Some(module), g, base) >= (n as u64) * 8);
        if !readable {
            return None;
        }
        for &bb in &lp.blocks {
            for id in f.block_insts(bb) {
                let op = f.insts[id.index()];
                if op.op != Store {
                    continue;
                }
                let &[p, x, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                if p == ptr {
                    continue;
                }
                // A write to another whole cell is harmless when guarded by
                // a comparison against an out-of-range value and the new
                // value is out of range too. Any cached hits are rechecked.
                let &[pred] = g.preds(bb) else { return None };
                let (old, expected, t, _) = branch(f, pred, ICmpPred::Eq)?;
                let outside = |v| {
                    const_int_of(f, v).is_some_and(|(x, bits)| {
                        bits == 64 && (x as u64).wrapping_sub(first as u64) >= len as u64
                    })
                };
                let cmp = def(f, old)?;
                if array_index_8(f, ValueId::new(p))?.0 != base
                    || t != bb
                    || cmp.op != Load
                    || f.inst_raw_operands(&cmp) != [p, 8]
                    || !outside(expected)
                    || !outside(ValueId::new(x))
                    || f.inst_links[f.value_meta(old)?.def as usize].block != pred
                    || f.block_insts(pred).any(|i| f.insts[i.index()].op == Store)
                    || f.blocks[bb.index()].first_inst != id
                {
                    return None;
                }
            }
        }
        let [entry, scan, pending, apply] = std::array::from_fn(|_| f.create_block());
        replace_terminator_target(f, pre, h, entry);
        replace_terminator_target(f, back, h, pending);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let zero = carry[driver].2;
        let scale = b.const_int(I, 3);
        let chunk = b.const_int(I, 8);
        let bound = b.const_int(I, n);
        let wide_x86 = arch == wz_target::Arch::X86_64;
        if wide_x86 {
            let lo_c = b.const_int(I, lo);
            let hi_c = b.const_int(I, hi);
            let v_lo = b.vec_splat(lo_c, TypeId::V256_I64);
            let v_hi = b.vec_splat(hi_c, TypeId::V256_I64);
            let c32 = b.const_int(I, 32);
            let sh4 = b.const_int(TypeId::I32, 4);
            let sentinel = b.const_int(I, 1 << 7);
            b.jump(scan);
            b.switch_to_block(scan);
            let states: Vec<_> = carry
                .iter()
                .map(|&(_, _, v, _)| b.phi(I, &[(entry, v)]))
                .collect();
            let pos = states[driver].1;
            let off = b.binop(Shl, InstFlags::NONE, pos, scale);
            let start = b.ptr_offset(base, off);
            let d0 = b.load(start, TypeId::V256_I64, 8);
            let p1 = b.ptr_offset(start, c32);
            let d1 = b.load(p1, TypeId::V256_I64, 8);
            let gt_lo0 = b.icmp(ICmpPred::Sgt, d0, v_lo);
            let gt_hi0 = b.icmp(ICmpPred::Sgt, d0, v_hi);
            let le_hi0 = b.unop(Not, InstFlags::NONE, gt_hi0);
            let hit0 = b.binop(And, InstFlags::NONE, gt_lo0, le_hi0);
            let gt_lo1 = b.icmp(ICmpPred::Sgt, d1, v_lo);
            let gt_hi1 = b.icmp(ICmpPred::Sgt, d1, v_hi);
            let le_hi1 = b.unop(Not, InstFlags::NONE, gt_hi1);
            let hit1 = b.binop(And, InstFlags::NONE, gt_lo1, le_hi1);
            let m0 = b.vec_movemask(hit0, TypeId::I32);
            let m1_raw = b.vec_movemask(hit1, TypeId::I32);
            let m1 = b.binop(Shl, InstFlags::NONE, m1_raw, sh4);
            let m01 = b.binop(Or, InstFlags::NONE, m0, m1);
            let bits = b.cast(ZExt, m01, I);
            let step = b.add(pos, chunk);
            let last = b.icmp(ICmpPred::Eq, step, bound);
            let marker = b.select(last, sentinel, zero);
            let active = b.binop(Or, InstFlags::NONE, bits, marker);
            b.jump(pending);
            b.switch_to_block(pending);
            let (rem, word) = b.phi(I, &[(scan, active)]);
            let data: Vec<_> = carry
                .iter()
                .enumerate()
                .map(|(k, &(_, _, _, u))| {
                    if k == driver {
                        return step;
                    }
                    b.phi(I, &[(scan, states[k].1), (back, u)]).1
                })
                .collect();
            for (k, &(id, _)) in states.iter().enumerate() {
                b.add_phi_incoming(id, pending, data[k]);
            }
            let more = b.icmp(ICmpPred::Ne, word, zero);
            b.branch(more, apply, scan);
            b.switch_to_block(apply);
            let unit = b.const_int(I, 1);
            let dec = b.sub(word, unit);
            let rest = b.binop(And, InstFlags::NONE, word, dec);
            b.add_phi_incoming(rem, back, rest);
            let index = b.unop(Ctz, InstFlags::NONE, word);
            let j = b.add(pos, index);
            b.jump(h);
            for (k, (id, _, _, _)) in carry.into_iter().enumerate() {
                let v = if k == driver { j } else { data[k] };
                let ops = f.push_operands(&[apply.raw(), v.raw()]);
                (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
            }
            f.branch_weights.retain(|&(bb, _, _)| bb != back);
            return Some(());
        }
        let first = b.const_int(I, first);
        let width = b.const_int(I, len);
        let lo = b.vec_splat(first, TypeId::V128_I64);
        let limit = b.vec_splat(width, TypeId::V128_I64);
        let mask = b.const_int(I, 0x0101_0101_0101_0101);
        let sentinel = b.const_int(I, 1 << 56);
        b.jump(scan);
        b.switch_to_block(scan);
        let states: Vec<_> = carry
            .iter()
            .map(|&(_, _, v, _)| b.phi(I, &[(entry, v)]))
            .collect();
        let pos = states[driver].1;
        let off = b.binop(Shl, InstFlags::NONE, pos, scale);
        let start = b.ptr_offset(base, off);
        let mut masks: [_; 4] = std::array::from_fn(|k| {
            let offset = b.const_int(I, k as u128 * 16);
            let ptr = b.ptr_offset(start, offset);
            let data = b.load(ptr, TypeId::V128_I64, 8);
            let d = b.sub(data, lo);
            b.icmp(ICmpPred::Ult, d, limit)
        });
        for (ty, lanes) in [(TypeId::V128_I32, 4), (TypeId::V128_I16, 8)] {
            for k in 0..8 / lanes {
                let [a, c] = [masks[k * 2], masks[k * 2 + 1]].map(|v| b.cast(Bitcast, v, ty));
                masks[k] = b.vec_shuffle(a, c, &[0, 2, 4, 6, 8, 10, 12, 14][..lanes]);
            }
        }
        let v = b.cast(Bitcast, masks[0], TypeId::V128_I8);
        let bytes = b.vec_shuffle(
            v,
            v,
            &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
        );
        let lanes = b.cast(Bitcast, bytes, TypeId::V128_I64);
        let word = b.vec_extract_lane(lanes, 0);
        let bits = b.binop(And, InstFlags::NONE, word, mask);
        let step = b.add(pos, chunk);
        let last = b.icmp(ICmpPred::Eq, step, bound);
        // Always run the original last iteration to define every live-out.
        let marker = b.select(last, sentinel, zero);
        let active = b.binop(Or, InstFlags::NONE, bits, marker);
        b.jump(pending);
        b.switch_to_block(pending);
        let (rem, word) = b.phi(I, &[(scan, active)]);
        let data: Vec<_> = carry
            .iter()
            .enumerate()
            .map(|(k, &(_, _, _, u))| {
                if k == driver {
                    return step;
                }
                b.phi(I, &[(scan, states[k].1), (back, u)]).1
            })
            .collect();
        for (k, &(id, _)) in states.iter().enumerate() {
            b.add_phi_incoming(id, pending, data[k]);
        }
        let more = b.icmp(ICmpPred::Ne, word, zero);
        b.branch(more, apply, scan);
        b.switch_to_block(apply);
        let unit = b.const_int(I, 1);
        let dec = b.sub(word, unit);
        let rest = b.binop(And, InstFlags::NONE, word, dec);
        b.add_phi_incoming(rem, back, rest);
        let bit = b.unop(Ctz, InstFlags::NONE, word);
        let index = b.binop(LShr, InstFlags::NONE, bit, scale);
        let j = b.add(pos, index);
        b.jump(h);
        for (k, (id, _, _, _)) in carry.into_iter().enumerate() {
            let v = if k == driver { j } else { data[k] };
            let ops = f.push_operands(&[apply.raw(), v.raw()]);
            (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
        }
        f.branch_weights.retain(|&(bb, _, _)| bb != back);
        return Some(());
    }
    let check = f.create_block();
    let probes: [_; GROUP] = std::array::from_fn(|_| f.create_block());
    let resume: [_; GROUP] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    replace_terminator_target(f, back, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let rolling: Vec<_> = carry
        .iter()
        .map(|&(_, _, x, y)| b.phi(I, &[(pre, x), (back, y)]))
        .collect();
    let i = rolling[driver].1;
    let limit = b.const_int(I, n - GROUP as u128);
    let enough = b.icmp(ICmpPred::Ult, i, limit);
    let three = b.const_int(I, 3);
    let off = b.binop(Shl, InstFlags::NONE, i, three);
    let addr = b.ptr_offset(base, off);
    let lo = b.const_int(I, first);
    let width = b.const_int(I, len);
    let size = b.const_int(I, GROUP as u128);
    let step = b.add(i, size);
    b.branch(enough, probes[0], h);
    let mut indices = Vec::with_capacity(GROUP);
    for (k, bb) in probes.into_iter().enumerate() {
        b.switch_to_block(bb);
        let offset = b.const_int(I, k as u128 * 8);
        let p = b.ptr_offset(addr, offset);
        let cell = b.load(p, I, 8);
        let d = b.sub(cell, lo);
        let take = b.icmp(ICmpPred::Ult, d, width);
        b.branch(take, resume[k], probes.get(k + 1).copied().unwrap_or(check));
        b.set_branch_weight(bb, 1, 16);
        b.switch_to_block(resume[k]);
        let k_value = b.const_int(I, k as u128);
        indices.push(b.add(i, k_value));
        b.jump(h);
    }
    for (k, &(id, value)) in rolling.iter().enumerate() {
        b.add_phi_incoming(
            id,
            probes[GROUP - 1],
            if k == driver { step } else { value },
        );
    }
    for (k, ((id, ..), (_, value))) in carry.into_iter().zip(rolling).enumerate() {
        let mut words = vec![check.raw(), value.raw()];
        for (bb, &idx) in resume.iter().zip(&indices) {
            words.extend([bb.raw(), if k == driver { idx.raw() } else { value.raw() }]);
        }
        let ops = f.push_operands(&words);
        (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
    }
    f.branch_weights.retain(|&(bb, _, _)| bb != back);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn scan_retains_first_tie_conditional_load_and_last_scalar_result() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for writes in [false, true] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("search", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, yes, no, back, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let origin = b.param(0);
            let slot = b.create_slot(67 * 16, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let end = b.const_int(I, 67);
            let three = b.const_int(I, 3);
            let best = b.const_int(I, 10000);
            for k in 0..67 {
                for (offset, value) in [(16 * k, (k * 13) % 29), (16 * k + 8, k % 3)] {
                    let off = b.const_int(I, offset);
                    let addr = b.ptr_offset(base, off);
                    let val = b.const_int(I, value);
                    b.store(addr, val, 8);
                }
            }
            b.jump(h);
            b.switch_to_block(h);
            let (counter, i) = b.phi(I, &[(pre, zero)]);
            let (record, index) = b.phi(I, &[(pre, zero)]);
            let (minimum, score) = b.phi(I, &[(pre, best)]);
            let row = b.binop(Opcode::Shl, InstFlags::NONE, i, one);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, row, three);
            let addr = b.ptr_offset(base, off);
            let x = b.load(addr, I, 8);
            let delta = b.sub(x, origin);
            let square = b.mul(delta, delta);
            let might = b.icmp(ICmpPred::Slt, square, score);
            b.branch(might, yes, no);
            b.switch_to_block(no);
            b.jump(back);
            b.switch_to_block(yes);
            if writes {
                b.store(addr, origin, 8);
            }
            let second = b.add(row, one);
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, second, three);
            let p = b.ptr_offset(base, bytes);
            let adjust = b.load(p, I, 8);
            let total = b.add(square, adjust);
            let better = b.icmp(ICmpPred::Slt, total, score);
            let winner = b.select(better, i, index);
            let value = b.select(better, total, score);
            b.jump(back);
            b.switch_to_block(back);
            let (_, idx) = b.phi(I, &[(yes, winner), (no, index)]);
            let (_, new) = b.phi(I, &[(yes, value), (no, score)]);
            let next = b.add(i, one);
            b.add_phi_incoming(counter, back, next);
            b.add_phi_incoming(record, back, idx);
            b.add_phi_incoming(minimum, back, new);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let scaled = b.mul(idx, best);
            let result = b.add(scaled, new);
            let hash = b.add(result, square);
            b.ret(&[hash]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(11)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(after.defined_func(id).unwrap().blocks.len() > 6, !writes);
            for v in [-500, -1, 0, 2, 3, 16, 19, 28, 70, i64::MIN, i64::MAX] {
                diff_check_module(
                    &orig,
                    &after,
                    id,
                    &[InterpValue::i64(v)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
