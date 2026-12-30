//! Shorten loop-carried multiply / remainder chains for divisors 2^k - 1.
//! Keep a redundant nonnegative residue on the backedge. The normalization
//! and sign restoration feed only the observable uses, not the next multiply.
use super::*;
use crate::analysis::LoopForest;
use crate::passes::util::{const_int_of, insert_const_int_before, value_use_counts};

const I: TypeId = TypeId::I64;

struct Plan {
    entry: BlockId,
    latch: BlockId,
    state: InstId,
    init: ValueId,
    rem: InstId,
    second_rem: Option<(InstId, u128)>,
    product: ValueId,
    divisor: ValueId,
    bits: u32,
    rotate: Option<(u128, u128)>,
    normalize_backedge: bool,
}

// A join of residues is itself bounded. Cycles consisting entirely of
// phis transmit a value from a non-phi entry, never a new value.
fn bounded(f: &Function, v: ValueId, m: u128) -> bool {
    let mut seen = FxHashSet::default();
    let mut todo = vec![v];
    let mut found = false;
    while let Some(v) = todo.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        let Some(i) = def(f, v) else {
            return false;
        };
        match i.op {
            Opcode::Phi => f.for_each_phi_incoming(&i, |_, x| todo.push(x)),
            Opcode::SRem
                if i.flags == InstFlags::NONE
                    && const_int_of(f, ValueId::new(f.inst_raw_operands(&i)[1]))
                        .is_some_and(|(n, _)| n > 0 && n <= m) =>
            {
                found = true
            }
            _ if const_int_of(f, v)
                .is_some_and(|(x, _)| ((x as i64).unsigned_abs() as u128) < m) =>
            {
                found = true
            }
            _ => return false,
        }
    }
    found
}
fn analyze(
    f: &Function,
    lp: &LoopInfo,
    state: InstId,
    uses: &mut Option<Vec<u32>>,
) -> Option<Plan> {
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let phi = f.insts[state.index()];
    if f.value_type(phi.result)? != I
        || phi.flags != InstFlags::NONE
        || f.inst_raw_operands(&phi).len() != 4
    {
        return None;
    }
    let out = incoming(f, phi, latch)?;
    let rem = def(f, out)?;
    if rem.op != Opcode::SRem || rem.flags != InstFlags::NONE {
        return None;
    }
    let &[p, d] = f.inst_raw_operands(&rem) else {
        return None;
    };
    let (product, divisor) = (ValueId::new(p), ValueId::new(d));
    let mul = def(f, product)?;
    if mul.op != Opcode::Mul || mul.flags != InstFlags::NONE {
        return None;
    }
    let &[x, y] = f.inst_raw_operands(&mul) else {
        return None;
    };
    let (input, c) = if const_int_of(f, ValueId::new(x)).is_some() {
        (ValueId::new(y), x)
    } else {
        (ValueId::new(x), y)
    };
    let (m, 64) = const_int_of(f, divisor)? else {
        return None;
    };
    let (k, 64) = const_int_of(f, ValueId::new(c))? else {
        return None;
    };
    // For state < 2m and k < m/2, product < 2mk < 2^63 and low + high < 2m.
    // For large Mersenne moduli (m >= 0xFFFF) with m/2 <= k < m and m * k <= i64::MAX
    // (e.g. 4x-pipelined LCG stride 48271^4 mod (2^31 - 1)), normalizing the backedge
    // to `< m` keeps product <= (m - 1)^2 < 2^62 and low + high <= 2m - 2 < 2m.
    if !(m + 1).is_power_of_two() || m > i64::MAX as u128 || k < 2 || k >= m {
        return None;
    }
    let small_k = k < m / 2 && 2 * m * k <= i64::MAX as u128;
    let large_k = !small_k && m >= 0xFFFF && m.checked_mul(k).is_some_and(|p| p <= i64::MAX as u128);
    if !small_k && !large_k {
        return None;
    }
    // When two consecutive steps feed the backedge, rotate the first
    // remainder to the preheader. Advance by k^2 mod m in parallel with
    // evaluating the second term. The initial wrapping product retains
    // the original sign. Later products preserve it until reaching zero.
    let (product, divisor, output, rotate, second_rem, normalize_backedge) = if input == phi.result {
        (product, divisor, out, None, None, large_k)
    } else {
        if !small_k {
            return None;
        }
        let first = def(f, input)?;
        if first.op != Opcode::SRem || first.flags != InstFlags::NONE {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&first) else {
            return None;
        };
        if const_int_of(f, ValueId::new(b))? != (m, 64) {
            return None;
        }
        let p = ValueId::new(a);
        let mul = def(f, p)?;
        if mul.op != Opcode::Mul || mul.flags != InstFlags::NONE {
            return None;
        }
        let &[x, y] = f.inst_raw_operands(&mul) else {
            return None;
        };
        let coeff = if x == phi.result.raw() {
            y
        } else if y == phi.result.raw() {
            x
        } else {
            return None;
        };
        if const_int_of(f, ValueId::new(coeff))? != (k, 64) {
            return None;
        }
        let skip = k * k % m;
        if skip < 2 || skip >= m / 2 || 2 * m * skip > i64::MAX as u128 {
            return None;
        }
        let rem2_id = InstId::new(f.value_meta(out)?.def);
        (p, ValueId::new(b), input, Some((k, skip)), Some((rem2_id, k)), false)
    };
    let counts = uses.get_or_insert_with(|| value_use_counts(f));
    if counts[phi.result.index()] != 1 || counts[product.index()] != 1 {
        return None;
    }
    let (entry, init) = f
        .phi_incomings(&phi)
        .into_iter()
        .find(|&(bb, _)| bb != latch)?;
    if lp.blocks.contains(&entry)
        || f.blocks[entry.index()].region.is_valid()
        || !matches!(
            f.insts[f.blocks[entry.index()].last_inst.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }
    // An arbitrary seed may wrap once. Peel that product exactly and
    // carry its first reduced value just as in the two-step rotation.
    let rotate = rotate.or_else(|| (!bounded(f, init, m)).then_some((k, k)));
    Some(Plan {
        entry,
        latch,
        state,
        init,
        rem: InstId::new(f.value_meta(output)?.def),
        second_rem,
        rotate,
        product,
        divisor,
        bits: (m + 1).trailing_zeros(),
        normalize_backedge,
    })
}
fn emit(f: &mut Function, p: Plan) {
    let at = f.blocks[p.entry.index()].last_inst;
    let n = insert_const_int_before(f, at, I, p.bits as u128);
    let zero = insert_const_int_before(f, at, I, 0);
    let init = if let Some((factor, skip)) = p.rotate {
        let k = insert_const_int_before(f, at, I, factor);
        let m = insert_const_int_before(f, at, I, (1u128 << p.bits) - 1);
        let first = before(f, at, Opcode::Mul, I, &[p.init.raw(), k.raw()], 0);
        let start = before(f, at, Opcode::SRem, I, &[first.raw(), m.raw()], 0);
        let stride = insert_const_int_before(f, at, I, skip);
        let state = f.insts[p.state.index()].result;
        let ops = f.push_operands(&[state.raw(), stride.raw()]);
        let id = f.value_meta(p.product).unwrap().def as usize;
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
        start
    } else {
        p.init
    };
    let neg = before(
        f,
        at,
        Opcode::ICmp,
        TypeId::I1,
        &[init.raw(), zero.raw()],
        ICmpPred::Slt as u16,
    );
    let abs = before(f, at, Opcode::Sub, I, &[zero.raw(), init.raw()], 0);
    let start = before(
        f,
        at,
        Opcode::Select,
        I,
        &[neg.raw(), abs.raw(), init.raw()],
        0,
    );
    let low = before(
        f,
        p.rem,
        Opcode::And,
        I,
        &[p.product.raw(), p.divisor.raw()],
        0,
    );
    let high = before(f, p.rem, Opcode::LShr, I, &[p.product.raw(), n.raw()], 0);
    let sum = before(f, p.rem, Opcode::Add, I, &[low.raw(), high.raw()], 0);
    let back_val = if p.normalize_backedge {
        let lt = before(
            f,
            p.rem,
            Opcode::ICmp,
            TypeId::I1,
            &[sum.raw(), p.divisor.raw()],
            ICmpPred::Ult as u16,
        );
        let sub = before(f, p.rem, Opcode::Sub, I, &[sum.raw(), p.divisor.raw()], 0);
        before(f, p.rem, Opcode::Select, I, &[lt.raw(), sum.raw(), sub.raw()], 0)
    } else {
        sum
    };
    let edge = f.push_operands(&[p.entry.raw(), start.raw(), p.latch.raw(), back_val.raw()]);
    let phi = &mut f.insts[p.state.index()];
    (phi.ops_start, phi.ops_len) = edge;
    // A rotated recurrence exposes the incoming term at the old
    // remainder site. Only the next iteration consumes the advanced sum.
    let result = if p.normalize_backedge && p.rotate.is_none() {
        back_val
    } else {
        let cur = if p.rotate.is_some() { phi.result } else { sum };
        if p.normalize_backedge {
            // Rotated normalized phi is already `< m`!
            cur
        } else {
            let test = before(
                f,
                p.rem,
                Opcode::ICmp,
                TypeId::I1,
                &[cur.raw(), p.divisor.raw()],
                ICmpPred::Ult as u16,
            );
            let sub = before(f, p.rem, Opcode::Sub, I, &[cur.raw(), p.divisor.raw()], 0);
            before(
                f,
                p.rem,
                Opcode::Select,
                I,
                &[test.raw(), cur.raw(), sub.raw()],
                0,
            )
        }
    };
    let minus = before(f, p.rem, Opcode::Sub, I, &[zero.raw(), result.raw()], 0);
    let ops = f.push_operands(&[neg.raw(), minus.raw(), result.raw()]);
    let rem = &mut f.insts[p.rem.index()];
    (rem.ops_start, rem.ops_len) = ops;
    rem.op = Opcode::Select;
    rem.aux = 0;
    // In a 2-step recurrence, also replace the second remainder `(s1 * k) % m` using
    // the already-normalized magnitude `result < m` and invariant sign `neg`.
    if let Some((rem2_id, k)) = p.second_rem
        && f.insts[rem2_id.index()].op == Opcode::SRem
    {
        let k_c = insert_const_int_before(f, rem2_id, I, k);
        let p2 = before(f, rem2_id, Opcode::Mul, I, &[result.raw(), k_c.raw()], 0);
        let low2 = before(f, rem2_id, Opcode::And, I, &[p2.raw(), p.divisor.raw()], 0);
        let high2 = before(f, rem2_id, Opcode::LShr, I, &[p2.raw(), n.raw()], 0);
        let sum2 = before(f, rem2_id, Opcode::Add, I, &[low2.raw(), high2.raw()], 0);
        let test2 = before(
            f,
            rem2_id,
            Opcode::ICmp,
            TypeId::I1,
            &[sum2.raw(), p.divisor.raw()],
            ICmpPred::Ult as u16,
        );
        let sub2 = before(f, rem2_id, Opcode::Sub, I, &[sum2.raw(), p.divisor.raw()], 0);
        let res2 = before(
            f,
            rem2_id,
            Opcode::Select,
            I,
            &[test2.raw(), sum2.raw(), sub2.raw()],
            0,
        );
        let minus2 = before(f, rem2_id, Opcode::Sub, I, &[zero.raw(), res2.raw()], 0);
        let ops2 = f.push_operands(&[neg.raw(), minus2.raw(), res2.raw()]);
        let r2 = &mut f.insts[rem2_id.index()];
        (r2.ops_start, r2.ops_len) = ops2;
        r2.op = Opcode::Select;
        r2.aux = 0;
    }
}
// Unrolled, successive positive scales of a signed remainder can all
// start from the first observed residue. Never look through the initial
// multiplication: its input is unbounded and it can wrap or change sign.
fn collapse(f: &mut Function, at: InstId) -> Option<()> {
    fn term(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, u128)> {
        let i = def(f, v)?;
        if i.op != op || i.flags != InstFlags::NONE {
            return None;
        }
        let &[x, k] = f.inst_raw_operands(&i) else {
            return None;
        };
        let (k, 64) = const_int_of(f, ValueId::new(k))? else {
            return None;
        };
        Some((ValueId::new(x), k))
    }
    let rem = f.insts[at.index()];
    let (product, m) = term(f, rem.result, Opcode::SRem)?;
    if !(2..=1 << 31).contains(&m) {
        return None;
    }
    let (mut base, mut k) = term(f, product, Opcode::Mul)?;
    if k == 0 || k > i64::MAX as u128 / (m - 1) {
        return None;
    }
    let mut changed = false;
    for _ in 0..12 {
        let Some((prod, d)) = term(f, base, Opcode::SRem) else {
            break;
        };
        let Some((x, scale)) = term(f, prod, Opcode::Mul) else {
            break;
        };
        if d != m
            || scale == 0
            || scale > i64::MAX as u128 / (m - 1)
            || !matches!(term(f, x, Opcode::SRem), Some((_, n)) if n == m)
        {
            break;
        }
        // Both original products fit in signed i64 and preserve the
        // sign of x unless zero. The reduced coefficient is below m,
        // so the new product also fits, even when the sign is negative.
        k = k * scale % m;
        base = x;
        changed = true;
    }
    if !changed {
        return None;
    }
    let coeff = insert_const_int_before(f, at, I, k);
    let scaled = before(f, at, Opcode::Mul, I, &[base.raw(), coeff.raw()], 0);
    f.operand_pool[rem.ops_start as usize] = scaled.raw();
    Some(())
}

pub(super) fn run(f: &mut Function, graph: &crate::analysis::CfgInfo, loops: &LoopForest) -> bool {
    let mut plans = Vec::new();
    let mut chains = Vec::new();
    let mut uses = None;
    for lp in &loops.loops {
        if (!lp.children.is_empty() && lp.blocks.len() > 32)
            || f.blocks[lp.header.index()].cold
            || lp
                .blocks
                .iter()
                .any(|b| f.blocks[b.index()].region.is_valid())
        {
            continue;
        }
        if lp.children.is_empty() {
            for &bb in &lp.blocks {
                chains.extend(
                    f.block_insts(bb)
                        .filter(|id| f.insts[id.index()].op == Opcode::SRem),
                );
            }
        }
        for id in f
            .block_insts(lp.header)
            .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
        {
            let Some(p) = analyze(f, lp, id, &mut uses) else {
                continue;
            };
            // The update in a top-tested loop may be in the block
            // immediately after the test. A unique predecessor prevents
            // a nested backedge from executing it twice per outer trip.
            let site = f.inst_links[p.rem.index()].block;
            if lp.children.is_empty()
                || (f.inst_links[f.values[p.product.index()].def as usize].block == site
                    && (site == lp.header || graph.preds(site) == [lp.header]))
            {
                plans.push(p);
            }
        }
    }
    let mut changed = !plans.is_empty();
    for p in plans {
        emit(f, p);
    }
    for id in chains {
        changed |= collapse(f, id).is_some();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn signed_recurrences_keep_every_term_including_wrapping_starts() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (m, k, bounded, double, expected) in [
            (31, 7, true, false, true),
            (63, 9, true, false, true),
            (127, 61, true, false, true),
            (31, 17, true, false, false),
            (31, 5, false, false, true),
            (127, 5, false, true, true),
            (31, 5, false, true, false),
            (2147483647, 48271, false, true, true),
            (2147483647, 0x7220_517d, false, false, true),
            (511, 9, false, true, true),
            (1023, 9, false, true, true),
            (32, 5, true, false, false),
        ] {
            let mut b = ModuleBuilder::new(target);
            let id = b.declare_function("sequence", vec![I], vec![I], CallingConv::Rust);
            let mut f = b.build_function(id);
            let [entry, head, end] = std::array::from_fn(|_| f.create_block());
            f.switch_to_block(entry);
            let seed = f.param(0);
            let divisor = f.const_int(I, m);
            let factor = f.const_int(I, k);
            let initial = if bounded {
                f.binop(Opcode::SRem, InstFlags::NONE, seed, divisor)
            } else {
                seed
            };
            let zero = f.const_int(I, 0);
            let one = f.const_int(I, 1);
            let stop = f.const_int(I, 127);
            f.jump(head);
            f.switch_to_block(head);
            let (counter, i) = f.phi(I, &[(entry, zero)]);
            let (state, x) = f.phi(I, &[(entry, initial)]);
            let (acc, h) = f.phi(I, &[(entry, zero)]);
            let body = if m == 1023 {
                let body = f.create_block();
                let early = f.create_block();
                let more = f.icmp(ICmpPred::Slt, i, stop);
                f.branch(more, body, early);
                f.switch_to_block(early);
                f.ret(&[h]);
                f.switch_to_block(body);
                body
            } else {
                head
            };
            let p = f.mul(x, factor);
            let y = f.binop(Opcode::SRem, InstFlags::NONE, p, divisor);
            let mix = f.mul(h, divisor);
            let result = f.add(mix, y);
            let next = if double {
                let p = f.mul(y, factor);
                f.binop(Opcode::SRem, InstFlags::NONE, p, divisor)
            } else {
                y
            };
            let result = if double { f.add(result, next) } else { result };
            // Include a nested traversal after both products. The
            // outer state must advance once, even when the child repeats.
            let back = if m == 511 || m == 1023 {
                let inner = f.create_block();
                let back = f.create_block();
                f.jump(inner);
                f.switch_to_block(inner);
                let (idx, j) = f.phi(I, &[(body, zero)]);
                let inc = f.add(j, one);
                f.add_phi_incoming(idx, inner, inc);
                let again = f.icmp(ICmpPred::Slt, inc, factor);
                f.branch(again, inner, back);
                f.switch_to_block(back);
                back
            } else {
                head
            };
            let step = f.add(i, one);
            let more = f.icmp(ICmpPred::Slt, step, stop);
            f.branch(more, head, end);
            f.add_phi_incoming(counter, back, step);
            f.add_phi_incoming(state, back, next);
            f.add_phi_incoming(acc, back, result);
            f.switch_to_block(end);
            f.ret(&[result]);
            f.finish();
            let module = b.finish();
            let opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &module,
                &FpLoops,
                id,
                &[InterpValue::i64(-13)],
                opt,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(f.insts.iter().any(|i| i.op == Opcode::LShr), expected);
            for seed in [
                i64::MIN,
                -124,
                -62,
                -8,
                -1,
                0,
                1,
                7,
                22,
                30,
                61,
                127,
                i64::MAX,
            ] {
                diff_check_module(
                    &module,
                    &after,
                    id,
                    &[InterpValue::i64(seed)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn unrolled_products_keep_wrapping_input_and_intermediate_signs() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (k, m, last, valid) in [
            (3, 100, 100, true),
            (15, 101, 101, true),
            (12, 36, 36, true),
            (5, 31, 29, false),
            (i64::MAX as u128, 101, 101, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("chain", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, end] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let input = b.param(0);
            let factor = b.const_int(I, k);
            let d = b.const_int(I, m);
            let d2 = b.const_int(I, last);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let limit = b.const_int(I, 32);
            b.jump(head);
            b.switch_to_block(head);
            let (count, i) = b.phi(I, &[(entry, zero)]);
            let (state, v) = b.phi(I, &[(entry, input)]);
            let x = b.mul(v, factor);
            let r = b.binop(Opcode::SRem, InstFlags::NONE, x, d);
            let y = b.mul(r, factor);
            let s = b.binop(Opcode::SRem, InstFlags::NONE, y, d);
            let z = b.mul(s, factor);
            let t = b.binop(Opcode::SRem, InstFlags::NONE, z, d2);
            let a = b.sub(t, s);
            let next_state = b.add(a, r);
            let next = b.add(i, one);
            let again = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(again, head, end);
            b.add_phi_incoming(count, head, next);
            b.add_phi_incoming(state, head, next_state);
            b.switch_to_block(end);
            b.ret(&[next_state]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(-103)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.inst_raw_operands(&def(f, t).unwrap())[0] != z.raw(),
                valid
            );
            for seed in [i64::MIN, i64::MIN + 1, -19, 0, 13, i64::MAX] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(seed)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
