//! Batch a guarded filter over pairs of integers. When the output
//! cannot change the input, all tests in a group are independent.
//! Emit only the passing indices, in ascending order. A final scalar
//! iteration preserves the original exit values and error paths.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const WIDTH: usize = 8;

fn read(f: &Function, v: ValueId) -> Option<ValueId> {
    let op = def(f, v)?;
    let &[p, 8] = f.inst_raw_operands(&op) else {
        return None;
    };
    (op.op == Opcode::Load && op.aux == 0 && f.value_type(v) == Some(I)).then_some(ValueId::new(p))
}

fn test(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let op = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[v, a, b] = f.inst_raw_operands(&op) else {
        return None;
    };
    (op.op == Opcode::Branch && a != b).then_some((
        ValueId::new(v),
        BlockId::new(a),
        BlockId::new(b),
    ))
}

pub(super) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    use Opcode::*;
    if lp.blocks.len() != 7 {
        return None;
    }
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if g.preds(h).len() != 2
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, exit) = branch(f, back, ICmpPred::Slt)?;
    let (i, unit) = binary_args(f, next, Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if again != h || !(64..=1 << 26).contains(&n) || const_int_of(f, unit)? != (1, 64) {
        return None;
    }
    let (gx, x, failx) = test(f, h)?;
    let (gy, y, faily) = test(f, x)?;
    let (cond, hit, miss) = test(f, y)?;
    let (write, put, bad) = test(f, hit)?;
    let chain = [h, x, y, hit, put, miss, back];
    if chain
        .iter()
        .enumerate()
        .any(|(k, b)| !lp.blocks.contains(b) || chain[..k].contains(b))
        || [exit, failx, faily, bad]
            .iter()
            .any(|b| lp.blocks.contains(b))
        || g.preds(x) != [h]
        || g.preds(y) != [x]
        || g.preds(put) != [hit]
        || g.preds(miss) != [y]
        || g.preds(hit) != [y]
        || g.succs(miss) != [back]
        || g.succs(put) != [back]
        || g.preds(back).len() != 2
        || const_int_of(f, write)? != (1, 1)
    {
        return None;
    }
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let mut store = None;
    let mut reads = Vec::new();
    let mut phis = Vec::new();
    for bb in chain {
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE {
                return None;
            }
            match op.op {
                Load if bb == x || bb == y => reads.push(op.result),
                Store if bb == put && store.is_none() && op.aux == 0 => store = Some(op),
                Phi if (bb == h || bb == back) && op.ops_len == 4 => phis.push(op.result),
                Jump | ICmp | Branch | Shl | Add | Sub | Mul | PtrOffset | ConstInt | ConstZero => {
                }
                _ => return None,
            }
        }
    }
    let &[p, v, 8] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (dst, count) = array_index_8(f, ValueId::new(p))?;
    let carried = |v| {
        let op = def(f, v)?;
        let init = incoming(f, op, pre)?;
        if op.op != Phi
            || f.inst_links[f.value_meta(v)?.def as usize].block != h
            || const_int_of(f, init)? != (0, 64)
        {
            return None;
        }
        Some((init, incoming(f, op, back)?))
    };
    let (zero, step) = carried(i)?;
    let (_, updated) = carried(count)?;
    let join = def(f, updated)?;
    let inc = incoming(f, join, put)?;
    if count == i
        || f.inst_links[f.value_meta(updated)?.def as usize].block != back
        || v != i.raw()
        || step != next
        || join.op != Phi
        || phis != [i, count, updated] && phis != [count, i, updated]
        || incoming(f, join, miss)? != count
        || binary_args(f, inc, Add)? != (count, unit)
    {
        return None;
    }
    let pred = ICmpPred::from_u16(def(f, cond)?.aux)?;
    let (expr, cutoff) = binary_args(f, cond, ICmp)?;
    let (first, second) = binary_args(f, expr, Add)?;
    let field = |term| {
        let (a, b) = binary_args(f, term, Mul)?;
        if a != b {
            return None;
        }
        let (key, sample) = binary_args(f, a, Sub)?;
        let (src, idx) = array_index_8(f, read(f, sample)?)?;
        Some((key, sample, read(f, key)?, src, idx))
    };
    let (ax, bx, px, src, j) = field(first)?;
    let (ay, by, py, other, k) = field(second)?;
    let (base, scale) = binary_args(f, j, Shl)?;
    if base != i
        || const_int_of(f, scale)? != (1, 64)
        || binary_args(f, k, Add)? != (j, unit)
        || src != other
        || reads != [ax, bx, ay, by]
        || ![unit, dst, px, py, src, gx, gy, cutoff]
            .into_iter()
            .all(invariant)
    {
        return None;
    }
    let [guard, setup, scan, emit, advance, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let valid = b.binop(And, InstFlags::NONE, gx, gy);
    let dest = b.cast(PtrToInt, dst, I);
    let mask = b.const_int(I, (1 << 56) - 1);
    let mut safe = valid;
    for (p, len) in [(src, 16 * n), (px, 8), (py, 8)] {
        let start = b.cast(PtrToInt, p, I);
        let gap = b.sub(start, dest);
        let last = b.const_int(I, len - 1);
        let span = b.const_int(I, len + 8 * n - 1);
        let biased = b.add(gap, last);
        let d = b.binop(And, InstFlags::NONE, biased, mask);
        let separate = b.icmp(ICmpPred::Uge, d, span);
        safe = b.binop(And, InstFlags::NONE, safe, separate);
    }
    b.branch(safe, setup, resume);
    b.switch_to_block(setup);
    let x0 = b.load(px, I, 8);
    let y0 = b.load(py, I, 8);
    let width = b.const_int(I, WIDTH as u128);
    let stop = b.const_int(I, n - WIDTH as u128);
    let four = b.const_int(I, 4);
    let three = b.const_int(I, 3);
    b.jump(scan);
    b.switch_to_block(scan);
    let (cursor, pos) = b.phi(I, &[(setup, zero)]);
    let (carry, offset) = b.phi(I, &[(setup, zero)]);
    let ix = b.binop(Shl, InstFlags::NONE, pos, four);
    let row = b.ptr_offset(src, ix);
    let mask_val = if arch == wz_target::Arch::X86_64 {
        // On x86-64 (14 allocatable GPRs), accumulate into 2 running masks using
        // `Select(passes, acc + (1 << lane), acc)` (`lea + cmov` = 2 insns instead of
        // `mov + mov + cmov + or` = 4 insns) since bit `lane` is guaranteed clear in `acc`.
        let mut even = zero;
        let mut odd = zero;
        for lane in 0..WIDTH {
            let [dx, dy] = [(0, x0), (1, y0)].map(|(j, q)| {
                let off = b.const_int(I, (16 * lane + 8 * j) as u128);
                let p = b.ptr_offset(row, off);
                let sample = b.load(p, I, 8);
                let d = b.sub(q, sample);
                b.mul(d, d)
            });
            let sum = b.add(dx, dy);
            let passes = b.icmp(pred, sum, cutoff);
            if lane == 0 {
                even = b.cast(ZExt, passes, I);
            } else if lane == 1 {
                let bit = b.const_int(I, 2);
                odd = b.select(passes, bit, zero);
            } else if lane & 1 == 0 {
                let bit = b.const_int(I, 1 << lane);
                let with_bit = b.add(even, bit);
                even = b.select(passes, with_bit, even);
            } else {
                let bit = b.const_int(I, 1 << lane);
                let with_bit = b.add(odd, bit);
                odd = b.select(passes, with_bit, odd);
            }
        }
        b.binop(Or, InstFlags::NONE, even, odd)
    } else {
        let mut bits: [_; WIDTH] = std::array::from_fn(|lane| {
            let [dx, dy] = [(0, x0), (1, y0)].map(|(j, q)| {
                let off = b.const_int(I, (16 * lane + 8 * j) as u128);
                let p = b.ptr_offset(row, off);
                let sample = b.load(p, I, 8);
                let d = b.sub(q, sample);
                b.mul(d, d)
            });
            let sum = b.add(dx, dy);
            let passes = b.icmp(pred, sum, cutoff);
            let bit = b.const_int(I, 1 << lane);
            b.select(passes, bit, zero)
        });
        for half in [4, 2, 1] {
            for lane in 0..half {
                bits[lane] = b.binop(Or, InstFlags::NONE, bits[lane], bits[lane + half]);
            }
        }
        bits[0]
    };
    let active = b.icmp(ICmpPred::Ne, mask_val, zero);
    b.branch(active, emit, advance);
    b.switch_to_block(emit);
    let (pending, word) = b.phi(I, &[(scan, mask_val)]);
    let (slot, num) = b.phi(I, &[(scan, offset)]);
    let bit = b.unop(Ctz, InstFlags::NONE, word);
    let index = b.add(pos, bit);
    let at = b.binop(Shl, InstFlags::NONE, num, three);
    let out = b.ptr_offset(dst, at);
    b.store(out, index, 8);
    let total = b.add(num, unit);
    let dec = b.sub(word, unit);
    let rest = b.binop(And, InstFlags::NONE, word, dec);
    b.add_phi_incoming(slot, emit, total);
    b.add_phi_incoming(pending, emit, rest);
    let another = b.icmp(ICmpPred::Ne, rest, zero);
    b.branch(another, emit, advance);
    b.switch_to_block(advance);
    let (_, kept) = b.phi(I, &[(scan, offset), (emit, total)]);
    let cursor1 = b.add(pos, width);
    b.add_phi_incoming(cursor, advance, cursor1);
    b.add_phi_incoming(carry, advance, kept);
    let more = b.icmp(ICmpPred::Ult, cursor1, stop);
    b.branch(more, scan, resume);
    b.switch_to_block(resume);
    let (_, tail) = b.phi(I, &[(guard, zero), (advance, cursor1)]);
    let (_, acc) = b.phi(I, &[(guard, zero), (advance, kept)]);
    b.jump(h);
    for (value, entry, latch) in [(i, tail, next), (count, acc, updated)] {
        let args = f.push_operands(&[resume.raw(), entry.raw(), back.raw(), latch.raw()]);
        let inst = &mut f.insts[f.values[value.index()].def as usize];
        (inst.ops_start, inst.ops_len) = args;
    }
    Some(())
}
