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

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

pub(super) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    use Opcode::*;
    if !(3..=7).contains(&lp.blocks.len()) {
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
    // Peel 0..=2 leading invariant bounds-guard blocks (`h -> x -> y`) whose fail edge exits
    // `lp`, stopping at the distance-test block `y` where both branch arms stay inside `lp`.
    let mut guards: Vec<ValueId> = Vec::new();
    let mut load_blocks: Vec<BlockId> = Vec::new();
    let mut chain: Vec<BlockId> = Vec::new();
    let mut cur = h;
    let (cond_v, raw_t, raw_f) = loop {
        if chain.contains(&cur) || !lp.blocks.contains(&cur) || cur == back {
            return None;
        }
        chain.push(cur);
        load_blocks.push(cur);
        let (c, a, b) = test(f, cur)?;
        let a_in = lp.blocks.contains(&a);
        let b_in = lp.blocks.contains(&b);
        if a_in && b_in {
            break (c, a, b);
        }
        if a_in && !b_in && guards.len() < 2 && g.preds(a) == [cur] {
            guards.push(c);
            cur = a;
            continue;
        }
        return None;
    };
    let y = cur;
    // Identify `(hit, miss, inverted)` where `hit` leads to the store block `put` and `miss`
    // is either `back` directly or an empty trampoline jumping to `back`.
    let is_miss_arm = |bb: BlockId| -> bool {
        bb == back
            || (bb != h
                && g.preds(bb) == [y]
                && g.succs(bb) == [back]
                && f.block_insts(bb).count() == 1
                && f.insts[f.blocks[bb.index()].last_inst.index()].op == Jump)
    };
    let (hit, miss, inverted) = if is_miss_arm(raw_f) && !is_miss_arm(raw_t) {
        (raw_t, raw_f, false)
    } else if is_miss_arm(raw_t) && !is_miss_arm(raw_f) {
        (raw_f, raw_t, true)
    } else {
        return None;
    };
    if hit == back || hit == h || g.preds(hit) != [y] {
        return None;
    }
    chain.push(hit);
    // Optional always-true store guard block (`hit -> put`).
    let put = if g.succs(hit) == [back] {
        hit
    } else {
        let (write, put, bad) = test(f, hit)?;
        if !lp.blocks.contains(&put)
            || lp.blocks.contains(&bad)
            || put == back
            || g.preds(put) != [hit]
            || g.succs(put) != [back]
            || const_int_of(f, write)? != (1, 1)
        {
            return None;
        }
        chain.push(put);
        put
    };
    let miss_pred = if miss == back {
        y
    } else {
        chain.push(miss);
        miss
    };
    chain.push(back);
    if chain.len() != lp.blocks.len()
        || chain
            .iter()
            .enumerate()
            .any(|(k, b)| !lp.blocks.contains(b) || chain[..k].contains(b))
        || lp.blocks.contains(&exit)
        || g.preds(back).len() != 2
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
    for &bb in &chain {
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE {
                return None;
            }
            match op.op {
                Load if load_blocks.contains(&bb) => reads.push(op.result),
                Store if bb == put && store.is_none() && op.aux == 0 => store = Some(op),
                Phi if (bb == h || bb == back) && op.ops_len == 4 => phis.push(op.result),
                Jump | ICmp | Branch | Shl | Add | Sub | Mul | Or | PtrOffset | ConstInt | ConstZero => {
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
        || incoming(f, join, miss_pred)? != count
        || binary_args(f, inc, Add)? != (count, unit)
    {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(def(f, cond_v)?.aux)?;
    let pred = if inverted { invert_pred(raw_pred) } else { raw_pred };
    let (expr, cutoff) = binary_args(f, cond_v, ICmp)?;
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
        || binary_args(f, k, Add).or_else(|| binary_args(f, k, Or))? != (j, unit)
        || src != other
        || reads.len() != 4
        || ![ax, bx, ay, by].into_iter().all(|r| reads.contains(&r))
        || ![unit, dst, px, py, src, cutoff].into_iter().all(invariant)
        || !guards.iter().copied().all(invariant)
    {
        return None;
    }
    let use_avx2_v256 = arch == wz_target::Arch::X86_64
        && matches!(pred, ICmpPred::Sle | ICmpPred::Slt)
        && f.aux_shuffles.len() <= u16::MAX as usize - 8;
    let [guard, setup, scan, emit, advance, resume] = std::array::from_fn(|_| f.create_block());
    let vec_eval = use_avx2_v256.then(|| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let mut safe = b.const_int(TypeId::I1, 1);
    for g_val in guards {
        safe = b.binop(And, InstFlags::NONE, safe, g_val);
    }
    let dest = b.cast(PtrToInt, dst, I);
    let mask = b.const_int(I, (1 << 56) - 1);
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
    // Hoist AVX2 V256_I64 constants once outside the scan loop: `q_pair = [x0, y0, x0, y0]`,
    // overflow check `|d| < 2^30` (`((d + 2^30) & !0x7fff_ffff) == 0`), and `v_cutoff`.
    let avx_consts = if use_avx2_v256 {
        let vx = b.vec_splat(x0, TypeId::V256_I64);
        let vy = b.vec_splat(y0, TypeId::V256_I64);
        let q_pair = b.vec_shuffle(vx, vy, &[0, 4, 2, 6]);
        let c_bias = b.const_int(I, 1u128 << 30);
        let v_bias = b.vec_splat(c_bias, TypeId::V256_I64);
        let c_hi = b.const_int(I, 0xFFFF_FFFF_8000_0000u64 as u128);
        let v_hi = b.vec_splat(c_hi, TypeId::V256_I64);
        let v_zero = b.const_zero(TypeId::V256_I64);
        let c32 = b.const_int(I, 32);
        let v_c32 = b.vec_splat(c32, TypeId::V256_I64);
        let v_cut = b.vec_splat(cutoff, TypeId::V256_I64);
        let c_xf = b.const_int(TypeId::I32, 0xF);
        let c_sh4 = b.const_int(TypeId::I32, 4);
        Some((q_pair, v_bias, v_hi, v_zero, v_c32, v_cut, c_xf, c_sh4))
    } else {
        None
    };
    b.jump(scan);
    b.switch_to_block(scan);
    let (cursor, pos) = b.phi(I, &[(setup, zero)]);
    let (carry, offset) = b.phi(I, &[(setup, zero)]);
    let ix = b.binop(Shl, InstFlags::NONE, pos, four);
    let row = b.ptr_offset(src, ix);
    let mask_val = if let (
        Some(eval_bb),
        Some((q_pair, v_bias, v_hi, v_zero, v_c32, v_cut, c_xf, c_sh4)),
    ) = (vec_eval, avx_consts)
    {
        // Load 8 interleaved `(x, y)` pairs (`4 x V256_I64`), check `|dx|, |dy| < 2^30` so
        // signed 32x32->64 `vpmuldq` and `dx^2 + dy^2` are exact without overflow; fall back
        // to the original scalar loop via `resume` if any lane overflows.
        let diffs: [ValueId; 4] = std::array::from_fn(|k| {
            let ptr = if k == 0 {
                row
            } else {
                let off = b.const_int(I, (32 * k) as u128);
                b.ptr_offset(row, off)
            };
            let chunk = b.load(ptr, TypeId::V256_I64, 8);
            b.sub(q_pair, chunk)
        });
        let b0 = b.add(diffs[0], v_bias);
        let b1 = b.add(diffs[1], v_bias);
        let u0 = b.binop(Or, InstFlags::NONE, b0, b1);
        let b2 = b.add(diffs[2], v_bias);
        let b3 = b.add(diffs[3], v_bias);
        let u1 = b.binop(Or, InstFlags::NONE, b2, b3);
        let u01 = b.binop(Or, InstFlags::NONE, u0, u1);
        let bad = b.binop(And, InstFlags::NONE, u01, v_hi);
        let ok_v = b.icmp(ICmpPred::Eq, bad, v_zero);
        let ok_m = b.vec_movemask(ok_v, TypeId::I32);
        let in_range = b.icmp(ICmpPred::Eq, ok_m, c_xf);
        b.branch(in_range, eval_bb, resume);
        b.set_branch_weight(scan, 1024, 1);

        b.switch_to_block(eval_bb);
        let sqs: [ValueId; 4] = diffs.map(|d| {
            let sh = b.binop(Shl, InstFlags::NONE, d, v_c32);
            let lo_s = b.binop(AShr, InstFlags::NONE, sh, v_c32);
            b.mul(lo_s, lo_s)
        });
        let mut group_mask = |a: ValueId, c: ValueId| -> ValueId {
            let xs = b.vec_shuffle(a, c, &[0, 4, 2, 6]);
            let ys = b.vec_shuffle(a, c, &[1, 5, 3, 7]);
            let r_inter = b.add(xs, ys);
            let r_ord = b.vec_shuffle(r_inter, r_inter, &[0, 2, 1, 3]);
            if pred == ICmpPred::Sle {
                let gt = b.icmp(ICmpPred::Sgt, r_ord, v_cut);
                let gm = b.vec_movemask(gt, TypeId::I32);
                b.binop(Xor, InstFlags::NONE, gm, c_xf)
            } else {
                let lt = b.icmp(ICmpPred::Sgt, v_cut, r_ord);
                b.vec_movemask(lt, TypeId::I32)
            }
        };
        let m0 = group_mask(sqs[0], sqs[1]);
        let m1 = group_mask(sqs[2], sqs[3]);
        let m1_hi = b.binop(Shl, InstFlags::NONE, m1, c_sh4);
        let m8 = b.binop(Or, InstFlags::NONE, m0, m1_hi);
        b.cast(ZExt, m8, I)
    } else if arch == wz_target::Arch::X86_64 {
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
    let mask_pred_bb = vec_eval.unwrap_or(scan);
    let active = b.icmp(ICmpPred::Ne, mask_val, zero);
    b.branch(active, emit, advance);
    b.switch_to_block(emit);
    let (pending, word) = b.phi(I, &[(mask_pred_bb, mask_val)]);
    let (slot, num) = b.phi(I, &[(mask_pred_bb, offset)]);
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
    let (_, kept) = b.phi(I, &[(mask_pred_bb, offset), (emit, total)]);
    let cursor1 = b.add(pos, width);
    b.add_phi_incoming(cursor, advance, cursor1);
    b.add_phi_incoming(carry, advance, kept);
    let more = b.icmp(ICmpPred::Ult, cursor1, stop);
    b.branch(more, scan, resume);
    b.switch_to_block(resume);
    let mut tail_in = vec![(guard, zero), (advance, cursor1)];
    let mut acc_in = vec![(guard, zero), (advance, kept)];
    if vec_eval.is_some() {
        tail_in.push((scan, pos));
        acc_in.push((scan, offset));
    }
    let (_, tail) = b.phi(I, &tail_in);
    let (_, acc) = b.phi(I, &acc_in);
    b.jump(h);
    for (value, entry, latch) in [(i, tail, next), (count, acc, updated)] {
        let args = f.push_operands(&[resume.raw(), entry.raw(), back.raw(), latch.raw()]);
        let inst = &mut f.insts[f.values[value.index()].def as usize];
        (inst.ops_start, inst.ops_len) = args;
    }
    Some(())
}
