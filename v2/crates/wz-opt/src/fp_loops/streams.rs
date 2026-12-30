//! Vectorize the middle of a checked, unit-stride f64 loop. The first
//! scalar iteration supplies real addresses and establishes every guard.
//! Re-enter the original header for the final one to eight iterations, so
//! every exit (including unwind) keeps its original scalar definitions.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_terminator_target,
};
use wz_ir::ICmpPred;

#[path = "streams/carry.rs"]
mod carry;
#[path = "streams/fuse.rs"]
pub(super) mod fuse;
#[path = "streams/sweep.rs"]
pub(super) mod sweep;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

struct Fold {
    phi: ValueId,
    update: ValueId,
    term: ValueId,
    accumulator_first: bool,
}

struct StreamPlan {
    fold: Option<Fold>,
    header: BlockId,
    latch: BlockId,
    iv: ValueId,
    first: ValueId,
    next: ValueId,
    end: ValueId,
    checks: Vec<(ValueId, ValueId)>,
    unchecked: Vec<ValueId>,
    // All read addresses except the exact read of the output element.
    // Scalar loads, including array metadata, must also be disjoint.
    reads: Vec<(ValueId, bool)>,
    ops: Vec<Inst>,
    dst: ValueId,
    result: ValueId,
    second: Option<(ValueId, ValueId)>,
    // Periodic lag-1 read addresses `base[((iv + N - 1) & (N - 1)) << 3]` mapped to `base`:
    // peeled scalar iter `iv = 0` reads `base[N - 1]`; vector iters `iv = 1..=n` read `base[0..n]`.
    wrapped_prev: FxHashMap<u32, ValueId>,
}

fn wrapped_prev_mask(f: &Function, idx: ValueId, iv: ValueId) -> Option<u128> {
    let (a, b) = binary(f, idx, Opcode::And)?;
    let (expr, mask) = if let Some((m, 64)) = const_int_of(f, b) {
        (a, m)
    } else if let Some((m, 64)) = const_int_of(f, a) {
        (b, m)
    } else {
        return None;
    };
    let n = mask.checked_add(1)?;
    if !(32..=1_048_576).contains(&n) || !n.is_power_of_two() {
        return None;
    }
    let ok = if let Some((x, y)) = binary(f, expr, Opcode::Sub) {
        const_int_of(f, y) == Some((1, 64))
            && (x == iv
                || binary(f, x, Opcode::Add).is_some_and(|(p, q)| {
                    (p == iv && const_int_of(f, q) == Some((n, 64)))
                        || (q == iv && const_int_of(f, p) == Some((n, 64)))
                }))
    } else if let Some((x, y)) = binary(f, expr, Opcode::Add) {
        (x == iv && const_int_of(f, y) == Some((mask, 64)))
            || (y == iv && const_int_of(f, x) == Some((mask, 64)))
    } else {
        false
    };
    ok.then_some(mask)
}

fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let inst = def(f, v)?;
    if inst.op != op || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[x, y] = f.inst_raw_operands(&inst) else {
        return None;
    };
    Some((ValueId::new(x), ValueId::new(y)))
}

fn analyze(f: &Function, graph: &CfgInfo, lp: &LoopInfo) -> Option<StreamPlan> {
    // Fusion and sweeps have a single loop-carried index and affine reads.
    analyze_stream(f, graph, lp).filter(|p| p.fold.is_none() && p.wrapped_prev.is_empty())
}

fn analyze_stream(f: &Function, graph: &CfgInfo, lp: &LoopInfo) -> Option<StreamPlan> {
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let header = lp.header;
    if !(1..=7).contains(&lp.blocks.len()) || graph.preds(header).len() != 2 {
        return None;
    }
    let phi = f.insts[f.blocks[header.index()].first_inst.index()];
    let iv = phi.result;
    if phi.op != Opcode::Phi || f.value_type(iv) != Some(I) || f.inst_raw_operands(&phi).len() != 4
    {
        return None;
    }
    let first = incoming(f, phi, *graph.preds(header).iter().find(|&&p| p != latch)?)?;
    let next = incoming(f, phi, latch)?;
    let (x, one) = binary(f, next, Opcode::Add)?;
    if x != iv || const_int_of(f, one)?.0 != 1 {
        return None;
    }
    let outside = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !outside(first) {
        return None;
    }
    let unit = |v: ValueId| {
        v == iv
            || binary(f, v, Opcode::Add)
                .is_some_and(|(a, b)| (a == iv && outside(b)) || (b == iv && outside(a)))
            || binary(f, v, Opcode::Sub).is_some_and(|(a, b)| a == iv && outside(b))
    };
    // A row origin plus an induction variable can itself be the
    // center of several shifted streams. All adds/subs are wrapping.
    let affine = |v: ValueId| {
        unit(v)
            || binary(f, v, Opcode::Add)
                .is_some_and(|(a, b)| (unit(a) && outside(b)) || (unit(b) && outside(a)))
            || binary(f, v, Opcode::Sub).is_some_and(|(a, b)| unit(a) && outside(b))
    };
    let mut second = None;
    let mut stable = FxHashSet::default();
    let mut checks = vec![];
    let mut unchecked = vec![];
    let mut reads = vec![];
    let mut ops = vec![];
    let mut fold = None;
    let mut dst = None;
    let mut wrapped_prev: FxHashMap<u32, ValueId> = FxHashMap::default();
    let mut wrapped_masks: Vec<u128> = Vec::new();
    let mut bb = header;
    let mut visited = 0;
    let mut sources = FxHashSet::default();
    let end = loop {
        visited += 1;
        if visited > lp.blocks.len() {
            return None;
        }
        let last = f.blocks[bb.index()].last_inst;
        for id in f.block_insts(bb) {
            if id == last {
                break;
            }
            let inst = f.insts[id.index()];
            if inst.flags != InstFlags::NONE {
                return None;
            }
            let words = f.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi if inst.result == iv => {}
                Opcode::Phi
                    if header == latch
                        && fold.is_none()
                        && f.value_type(inst.result) == Some(F)
                        && words.len() == 4 =>
                {
                    let update = incoming(f, inst, latch)?;
                    let (a, b) = binary(f, update, Opcode::FAdd)?;
                    let accumulator_first = a == inst.result;
                    if !accumulator_first && b != inst.result {
                        return None;
                    }
                    fold = Some(Fold {
                        phi: inst.result,
                        update,
                        term: if accumulator_first { b } else { a },
                        accumulator_first,
                    });
                }
                Opcode::FAdd if fold.as_ref().is_some_and(|x| x.update == inst.result) => {
                    // No other local expression may depend on this sum.
                    // Leave it out of the vector sources and fold lanes in order.
                }
                Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Shl | Opcode::PtrOffset | Opcode::ICmp => {}
                Opcode::Load | Opcode::Store => {
                    // Both stores must follow every check. A later read
                    // cannot bypass a write to the exact same address.
                    if second.is_some() || words.last() != Some(&8) {
                        return None;
                    }
                    let addr = ValueId::new(words[0]);
                    if dst.is_some_and(|(ptr, _)| ptr == addr) {
                        return None;
                    }
                    if outside(addr) && inst.op == Opcode::Load {
                        if dst.is_some() {
                            return None;
                        }
                        if !matches!(f.value_type(inst.result)?, F | I | TypeId::PTR) {
                            return None;
                        }
                        stable.insert(inst.result);
                        reads.push((addr, false));
                        continue;
                    }
                    let (base, off) = binary(f, addr, Opcode::PtrOffset)?;
                    let (idx, scale) = binary(f, off, Opcode::Shl)?;
                    if !(outside(base) || stable.contains(&base))
                        || const_int_of(f, scale)?.0 != 3
                    {
                        return None;
                    }
                    if affine(idx) {
                        if !checks.iter().any(|&(a, _)| a == idx) {
                            // After range analysis an affine access may have
                            // no surviving comparison. Still guard offset wrap.
                            if header != latch {
                                return None;
                            }
                            unchecked.push(idx);
                        }
                    } else if inst.op == Opcode::Load
                        && header == latch
                        && const_int_of(f, first) == Some((0, 64))
                        && let Some(mask) = wrapped_prev_mask(f, idx, iv)
                    {
                        wrapped_prev.insert(addr.raw(), base);
                        wrapped_masks.push(mask);
                    } else {
                        return None;
                    }
                    if inst.op == Opcode::Store {
                        let result = ValueId::new(words[1]);
                        if bb != latch || !sources.contains(&result) {
                            return None;
                        }
                        if dst.is_none() {
                            dst = Some((addr, result));
                        } else {
                            second = Some((addr, result));
                        }
                    } else {
                        if f.value_type(inst.result) != Some(F) {
                            return None;
                        }
                        // For periodic lag-1 reads, record `base` (the iter-1 start address `base[0]`)
                        // in `reads` so alias checking tests `[base, base + span)` against `dst`.
                        let alias_ptr = wrapped_prev.get(&addr.raw()).copied().unwrap_or(addr);
                        reads.push((alias_ptr, true));
                        ops.push(inst);
                        sources.insert(inst.result);
                    }
                }
                Opcode::FAdd | Opcode::FSub | Opcode::FMul => {
                    if f.value_type(inst.result) != Some(F)
                        || !words.iter().all(|&w| {
                            let v = ValueId::new(w);
                            outside(v) || stable.contains(&v) || sources.contains(&v)
                        })
                    {
                        return None;
                    }
                    ops.push(inst);
                    sources.insert(inst.result);
                }
                _ => return None,
            }
        }
        let term = &f.insts[last.index()];
        let &[cond, t, other] = f.inst_raw_operands(term) else {
            return None;
        };
        let t = BlockId::new(t);
        if term.op != Opcode::Branch || lp.blocks.contains(&BlockId::new(other)) {
            return None;
        }
        let cond = ValueId::new(cond);
        let (a, b) = binary(f, cond, Opcode::ICmp)?;
        let pred = ICmpPred::from_u16(def(f, cond)?.aux)?;
        if bb == latch {
            if visited != lp.blocks.len()
                || t != header
                || a != next
                || pred != ICmpPred::Slt
                || !outside(b)
                || !(24..=1_048_576).contains(&const_int_of(f, b)?.0)
            {
                return None;
            }
            break b;
        }
        if !lp.blocks.contains(&t) || graph.preds(t) != [bb] {
            return None;
        }
        // An invariant branch already succeeded for the scalar prefix.
        if !outside(cond) {
            if pred != ICmpPred::Ult || !affine(a) || !(outside(b) || stable.contains(&b)) {
                return None;
            }
            checks.push((a, b));
        }
        bb = t;
    };
    if !wrapped_masks.is_empty() {
        let Some((end_n, 64)) = const_int_of(f, end) else {
            return None;
        };
        if !end_n.is_power_of_two() || wrapped_masks.iter().any(|&m| m + 1 != end_n) {
            return None;
        }
    }
    let (dst, result) = dst?;
    if reads.len() > 16
        || ops.len() > 40
        || second.is_none()
            && !ops
                .iter()
                .any(|i| matches!(i.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul))
    {
        return None;
    }
    if let Some(acc) = &fold {
        if !sources.contains(&acc.term) {
            return None;
        }
        // Exact read-before-write pairs are lane local. The guard below
        // still tests both outputs against each other and all other reads.
        reads.retain(|&(addr, _)| addr != dst && second.is_none_or(|(d, _)| addr != d));
    } else if second.is_none() {
        reads.retain(|&(addr, _)| addr != dst);
    }
    Some(StreamPlan {
        fold,
        header,
        latch,
        iv,
        first,
        next,
        end,
        checks,
        unchecked,
        reads,
        ops,
        dst,
        result,
        second,
        wrapped_prev,
    })
}

fn branch(f: &mut Function, bb: BlockId, t: BlockId, other: BlockId) -> InstId {
    let (ops_start, ops_len) = f.push_operands(&[0, t.raw(), other.raw()]);
    f.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            aux: 0,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
        },
    )
}

fn set_cond(f: &mut Function, id: InstId, c: ValueId) {
    f.operand_pool[f.insts[id.index()].ops_start as usize] = c.raw();
}

fn position(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId, i64)> {
    let (base, idx, 3) = fields::parts(f, def(f, ptr)?)? else {
        return None;
    };
    let (center, shift) = [Opcode::Add, Opcode::Sub]
        .into_iter()
        .find_map(|op| {
            let (a, b) = binary(f, idx, op)?;
            let k = i32::try_from(const_int_of(f, b)?.0).ok()? as i64;
            Some((a, if op == Opcode::Add { k } else { -k }))
        })
        .unwrap_or((idx, 0));
    Some((base, center, shift))
}

// All accesses have stride eight. Merge halo streams with a common
// base and index into a conservative byte envelope for the alias checks.
// Relative offsets are computed modulo 2^64, just like the scalar IR.
// Distances for the alias checks use the same modular arithmetic.
fn read_ranges(f: &Function, reads: &[(ValueId, bool)]) -> Vec<(ValueId, bool, u64)> {
    let mut ranges = Vec::new();
    let mut groups = Vec::<(ValueId, ValueId, i64, i64, ValueId)>::new();
    for &(ptr, varying) in reads {
        let Some((base, center, shift)) = position(f, ptr).filter(|_| varying) else {
            ranges.push((ptr, varying, 0));
            continue;
        };
        if let Some(g) = groups.iter_mut().find(|g| g.0 == base && g.1 == center) {
            if shift < g.2 {
                g.2 = shift;
                g.4 = ptr;
            }
            g.3 = g.3.max(shift);
        } else {
            groups.push((base, center, shift, shift, ptr));
        }
    }
    for (_, _, lo, hi, ptr) in groups {
        ranges.push((ptr, true, ((hi - lo) * 8) as u64));
    }
    ranges
}

fn emit(f: &mut Function, p: StreamPlan, arch: wz_target::Arch) {
    let wide = arch == wz_target::Arch::X86_64;
    let vec_ty = if wide { TypeId::V256_F64 } else { V };
    let vlanes = if wide { 4usize } else { 2usize };
    // Evaluate the full bounds and alias tests once, never once per
    // element on an overlapping input or on the scalar tail.
    let prefix = f.create_block();
    let check = f.create_block();
    let first_trip = branch(f, prefix, check, p.header);
    let vector = f.create_block();
    let guard = branch(f, check, vector, p.header);
    let again = branch(f, vector, vector, p.header);
    replace_terminator_target(f, p.latch, p.header, prefix);
    let first = before(
        f,
        first_trip,
        Opcode::ICmp,
        TypeId::I1,
        &[p.iv.raw(), p.first.raw()],
        ICmpPred::Eq as u16,
    );
    set_cond(f, first_trip, first);
    add_edge(f, p.iv, prefix, p.next);
    if let Some(acc) = &p.fold {
        add_edge(f, acc.phi, prefix, acc.update);
    }
    rename_phi_pred(f, p.header, p.latch, check);
    let val = |f: &mut Function, op, a: ValueId, b: ValueId| {
        before(f, guard, op, I, &[a.raw(), b.raw()], 0)
    };
    let cmp = |f: &mut Function, pred: ICmpPred, a: ValueId, b: ValueId| {
        before(
            f,
            guard,
            Opcode::ICmp,
            TypeId::I1,
            &[a.raw(), b.raw()],
            pred as u16,
        )
    };
    let both = |f: &mut Function, a: ValueId, b: ValueId| {
        before(f, guard, Opcode::And, TypeId::I1, &[a.raw(), b.raw()], 0)
    };
    let address =
        |f: &mut Function, a: ValueId| before(f, guard, Opcode::PtrToInt, I, &[a.raw()], 0);
    let one = insert_const_int_before(f, guard, I, 1);
    let eight = insert_const_int_before(f, guard, I, 8);
    let mut fixed = None;
    let mut group_loads = false;
    let (mut ok, count, next_scalar, span) = if let Some((first, 64)) = const_int_of(f, p.first)
        && let Some((end, 64)) = const_int_of(f, p.end)
        && first + 15 < end
    {
        let cells = end - first - 2;
        let n = if p.fold.is_none()
            && p.second.is_none()
            && (32..=96).contains(&cells)
            && (cells as usize / vlanes) * (p.ops.len() + 1) <= 288
        {
            fixed = Some(cells as usize / vlanes);
            cells & !(vlanes as u128 - 1)
        } else {
            // Limit register pressure and setup costs to compact, long streams.
            group_loads = cells >= 512 && p.ops.len() <= 12 && p.reads.len() <= 5;
            if group_loads { cells & !7 } else { cells & !3 }
        };
        (
            cmp(f, ICmpPred::Eq, p.iv, p.first),
            insert_const_int_before(f, guard, I, n),
            insert_const_int_before(f, guard, I, first + 1 + n),
            insert_const_int_before(f, guard, I, (n + 1) * 8),
        )
    } else {
        let three = insert_const_int_before(f, guard, I, 3);
        let mask = insert_const_int_before(f, guard, I, (u64::MAX - 3) as u128);
        let min = insert_const_int_before(f, guard, I, 15);
        let limit = val(f, Opcode::Sub, p.end, min);
        let ok = cmp(f, ICmpPred::Ult, p.iv, limit);
        // At least one iteration always remains on the scalar path.
        let remain = val(f, Opcode::Sub, p.end, p.next);
        let space = val(f, Opcode::Sub, remain, one);
        let count = val(f, Opcode::And, space, mask);
        let next_scalar = val(f, Opcode::Add, p.next, count);
        let bytes = val(f, Opcode::Shl, count, three);
        let span = val(f, Opcode::Add, bytes, eight);
        (ok, count, next_scalar, span)
    };
    // Every stream advanced by count must stay in its original slice,
    // without wrapping either the subscript or the scaled byte offset.
    let max = insert_const_int_before(f, guard, I, (i64::MAX as u128 >> 3) - 1_048_576);
    let mut seen = FxHashSet::default();
    for &idx in &p.unchecked {
        if seen.insert(idx) {
            let fits = cmp(f, ICmpPred::Ule, idx, max);
            ok = both(f, ok, fits);
        }
    }
    for &(idx, bound) in &p.checks {
        if seen.insert(idx) {
            let fits = cmp(f, ICmpPred::Ule, idx, max);
            ok = both(f, ok, fits);
        }
        let high = val(f, Opcode::Add, idx, count);
        let within = cmp(f, ICmpPred::Ult, high, bound);
        ok = both(f, ok, within);
    }
    // Check disjoint half-open intervals, including the first scalar
    // store. Otherwise a cached scalar or a buffer header could be stale.
    // Check each output against all inputs and against earlier outputs.
    // A possible alias takes the original scalar path.
    let mut reads = read_ranges(f, &p.reads);
    // On AArch64 bits 56..63 can be tags. In the ring of untagged
    // addresses two ranges overlap iff src - dst falls in
    // [1 - src_len, dst_len - 1]. Shift this interval down to zero.
    // Both lengths are bounded well below 2^55 by analyze and read_ranges.
    let mask = insert_const_int_before(f, guard, I, (1u128 << 56) - 1);
    for (output, _) in std::iter::once((p.dst, p.result)).chain(p.second) {
        let dst = address(f, output);
        for &(ptr, varying, extra) in &reads {
            let src = address(f, ptr);
            let len = if extra != 0 {
                let extra = insert_const_int_before(f, guard, I, extra.into());
                val(f, Opcode::Add, span, extra)
            } else if varying {
                span
            } else {
                eight
            };
            let last = val(f, Opcode::Sub, len, one);
            let delta = val(f, Opcode::Sub, src, dst);
            let shifted = val(f, Opcode::Add, delta, last);
            let distance = val(f, Opcode::And, shifted, mask);
            let bound = val(f, Opcode::Add, span, last);
            let apart = cmp(f, ICmpPred::Uge, distance, bound);
            ok = both(f, ok, apart);
        }
        reads.push((output, true, 0));
    }
    set_cond(f, guard, ok);
    if let Some(chunks) = fixed {
        let ops = f.push_operands(&[p.header.raw()]);
        let term = &mut f.insts[again.index()];
        (term.op, term.ops_start, term.ops_len) = (Opcode::Jump, ops.0, ops.1);
        body(f, &p, guard, again, eight, chunks, &FxHashMap::default(), vec_ty);
        add_edge(f, p.iv, vector, next_scalar);
        return;
    }
    f.branch_weights.push((vector, 16, 1));
    let initial = before(f, again, Opcode::Phi, I, &[check.raw(), eight.raw()], 0);
    let stride = insert_const_int_before(f, guard, I, if group_loads { 64 } else { 32 });
    if group_loads {
        grouped(f, &p, guard, again, initial, vec_ty);
    } else {
        body(
            f,
            &p,
            guard,
            again,
            initial,
            if wide { 1 } else { 2 },
            &FxHashMap::default(),
            vec_ty,
        );
    }
    let step = before(f, again, Opcode::Add, I, &[initial.raw(), stride.raw()], 0);
    add_edge(f, initial, vector, step);
    let cont = before(
        f,
        again,
        Opcode::ICmp,
        TypeId::I1,
        &[step.raw(), span.raw()],
        ICmpPred::Ult as u16,
    );
    set_cond(f, again, cont);
    add_edge(f, p.iv, vector, next_scalar);
}

// Each stream has already passed the overlap and bounds guards. Emit
// four independent vectors per operation, so the backend can pair loads
// and stores. The loop-carried sum still visits every lane in scalar order.
fn grouped(
    f: &mut Function,
    p: &StreamPlan,
    guard: InstId,
    again: InstId,
    initial: ValueId,
    vec_ty: TypeId,
) {
    let lanes = if vec_ty == TypeId::V256_F64 { 4u8 } else { 2u8 };
    let vbytes = u128::from(lanes) * 8;
    let count = (64 / vbytes) as usize;
    let start = p.fold.as_ref().map(|acc| {
        let check = f.inst_links[guard.index()].block;
        before(
            f,
            again,
            Opcode::Phi,
            F,
            &[check.raw(), acc.update.raw()],
            0,
        )
    });
    let mut values = FxHashMap::<u32, Vec<ValueId>>::default();
    let mut addresses = FxHashMap::<u32, Vec<ValueId>>::default();
    let mut stream = |f: &mut Function, k| {
        addresses
            .entry(k)
            .or_insert_with(|| {
                let base = if let Some(&raw_base) = p.wrapped_prev.get(&k) {
                    let eight = insert_const_int_before(f, guard, I, 8);
                    let prev_off =
                        before(f, again, Opcode::Sub, I, &[initial.raw(), eight.raw()], 0);
                    before(
                        f,
                        again,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[raw_base.raw(), prev_off.raw()],
                        0,
                    )
                } else {
                    before(
                        f,
                        again,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[k, initial.raw()],
                        0,
                    )
                };
                (0..count)
                    .map(|j| {
                        if j == 0 {
                            return base;
                        }
                        let off = insert_const_int_before(f, guard, I, j as u128 * vbytes);
                        before(
                            f,
                            again,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            &[base.raw(), off.raw()],
                            0,
                        )
                    })
                    .collect()
            })
            .clone()
    };
    for op in &p.ops {
        let &[a, b] = f.inst_raw_operands(op) else {
            unreachable!()
        };
        let out: Vec<ValueId> = if op.op == Opcode::Load {
            stream(f, a)
                .into_iter()
                .map(|ptr| before(f, again, Opcode::Load, vec_ty, &[ptr.raw(), 8], 0))
                .collect()
        } else {
            let [left, right] = [a, b].map(|input| {
                values
                    .entry(input)
                    .or_insert_with(|| vec![before(f, guard, Opcode::VecSplat, vec_ty, &[input], 0); count])
                    .clone()
            });
            (0..count)
                .map(|j| before(f, again, op.op, vec_ty, &[left[j].raw(), right[j].raw()], 0))
                .collect()
        };
        values.insert(op.result.raw(), out);
    }
    for (addr, val) in std::iter::once((p.dst, p.result)).chain(p.second) {
        for (ptr, v) in stream(f, addr.raw())
            .into_iter()
            .zip(values[&val.raw()].iter().copied())
        {
            let (ops_start, ops_len) = f.push_operands(&[ptr.raw(), v.raw(), 8]);
            f.insert_inst_before(
                again,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    aux: 0,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                },
            );
        }
    }
    if let (Some(acc), Some(start)) = (&p.fold, start) {
        let mut sum = start;
        for &v in &values[&acc.term.raw()] {
            for lane in 0..lanes {
                let t = before(f, again, Opcode::VecExtractLane, F, &[v.raw()], u16::from(lane));
                let args = if acc.accumulator_first {
                    [sum, t]
                } else {
                    [t, sum]
                };
                sum = before(f, again, Opcode::FAdd, F, &args.map(ValueId::raw), 0);
            }
        }
        let vector = f.inst_links[again.index()].block;
        add_edge(f, start, vector, sum);
        add_edge(f, acc.phi, vector, sum);
    }
}

#[allow(clippy::too_many_arguments)]
fn body(
    f: &mut Function,
    p: &StreamPlan,
    guard: InstId,
    again: InstId,
    initial: ValueId,
    chunks: usize,
    remap: &FxHashMap<u32, ValueId>,
    vec_ty: TypeId,
) {
    let lanes = if vec_ty == TypeId::V256_F64 { 4u8 } else { 2u8 };
    let vbytes = u128::from(lanes) * 8;
    let mut splats = FxHashMap::default();
    let mut sum = p.fold.as_ref().map(|acc| {
        let check = f.inst_links[guard.index()].block;
        before(
            f,
            again,
            Opcode::Phi,
            F,
            &[check.raw(), acc.update.raw()],
            0,
        )
    });
    let initial_sum = sum;
    let mut offset = initial;
    let mut bases = FxHashMap::default();
    // `lanes` apart means the previous chunk already loaded this
    // vector. Only reuse guarded read streams, never an output that the
    // preceding chunk could have modified.
    let mut reuse = FxHashMap::default();
    if chunks > 4 && remap.is_empty() && p.second.is_none() {
        let positions: Vec<_> = p
            .ops
            .iter()
            .filter(|i| i.op == Opcode::Load)
            .filter_map(|i| {
                let a = ValueId::new(f.inst_raw_operands(i)[0]);
                if !p.reads.contains(&(a, true)) {
                    return None;
                }
                Some((a.raw(), position(f, a)?, i.result.raw()))
            })
            .collect();
        for &(a, (base, center, off), _) in &positions {
            if let Some(&(_, _, r)) = positions
                .iter()
                .find(|(_, p, _)| *p == (base, center, off + i64::from(lanes)))
            {
                reuse.insert(a, r);
            }
        }
    }
    let mut previous = FxHashMap::default();
    for chunk in 0..chunks {
        if chunks > 4 {
            offset = insert_const_int_before(f, guard, I, vbytes * chunk as u128);
        } else if chunk != 0 {
            let step = insert_const_int_before(f, guard, I, vbytes);
            offset = before(f, again, Opcode::Add, I, &[offset.raw(), step.raw()], 0);
        }
        let mut lane_vals = FxHashMap::<u32, ValueId>::default();
        let mut pointers = FxHashMap::default();
        let mut pointer = |f: &mut Function, addr| {
            *pointers.entry(addr).or_insert_with(|| {
                if let Some(&raw_base) = p.wrapped_prev.get(&addr) {
                    if chunks > 4 {
                        if chunk == 0 {
                            return raw_base;
                        }
                        return before(
                            f,
                            again,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            &[raw_base.raw(), offset.raw()],
                            0,
                        );
                    }
                    let eight = insert_const_int_before(f, guard, I, 8);
                    let prev_off =
                        before(f, again, Opcode::Sub, I, &[offset.raw(), eight.raw()], 0);
                    return before(
                        f,
                        again,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[raw_base.raw(), prev_off.raw()],
                        0,
                    );
                }
                if chunks > 4 {
                    let base = *bases.entry(addr).or_insert_with(|| {
                        before(
                            f,
                            again,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            &[remap.get(&addr).map_or(addr, |v| v.raw()), initial.raw()],
                            0,
                        )
                    });
                    if chunk == 0 {
                        return base;
                    }
                    return before(
                        f,
                        again,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[base.raw(), offset.raw()],
                        0,
                    );
                }
                before(
                    f,
                    again,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[remap.get(&addr).map_or(addr, |v| v.raw()), offset.raw()],
                    0,
                )
            })
        };

        for op in &p.ops {
            let [a, b] = f.inst_raw_operands(op) else {
                unreachable!()
            };
            let (a, b) = (*a, *b);
            let v = if op.op == Opcode::Load {
                if let Some(&loaded) = reuse.get(&a).and_then(|prev| previous.get(prev)) {
                    loaded
                } else {
                    let ptr = pointer(f, a);
                    before(f, again, Opcode::Load, vec_ty, &[ptr.raw(), 8], 0)
                }
            } else {
                let args = [a, b].map(|w| {
                    lane_vals
                        .get(&w)
                        .copied()
                        .unwrap_or_else(|| {
                            *splats
                                .entry(w)
                                .or_insert_with(|| {
                                    before(f, guard, Opcode::VecSplat, vec_ty, &[w], 0)
                                })
                        })
                        .raw()
                });
                before(f, again, op.op, vec_ty, &args, 0)
            };
            lane_vals.insert(op.result.raw(), v);
        }
        if let (Some(acc), Some(mut partial)) = (&p.fold, sum) {
            let terms = lane_vals[&acc.term.raw()];
            for lane in 0..lanes {
                let t = before(f, again, Opcode::VecExtractLane, F, &[terms.raw()], u16::from(lane));
                let args = if acc.accumulator_first {
                    [partial, t]
                } else {
                    [t, partial]
                };
                partial = before(f, again, Opcode::FAdd, F, &args.map(ValueId::raw), 0);
            }
            sum = Some(partial);
        }
        for (output, value) in std::iter::once((p.dst, p.result)).chain(p.second) {
            let out = pointer(f, output.raw());
            let (ops_start, ops_len) =
                f.push_operands(&[out.raw(), lane_vals[&value.raw()].raw(), 8]);
            f.insert_inst_before(
                again,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    aux: 0,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                },
            );
        }
        if !reuse.is_empty() {
            previous = lane_vals;
        }
    }
    if let (Some(acc), Some(start), Some(end)) = (&p.fold, initial_sum, sum) {
        let vector = f.inst_links[again.index()].block;
        add_edge(f, start, vector, end);
        add_edge(f, acc.phi, vector, end);
    }
}

pub(super) fn transform(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> bool {
    let Some(plan) = analyze_stream(f, g, lp) else {
        return false;
    };
    if plan.fold.is_none() && plan.wrapped_prev.is_empty() && carry::forward(f, lp, &plan).is_some() {
        return true;
    }
    emit(f, plan, arch);
    true
}

#[cfg(test)]
#[path = "streams_tests.rs"]
mod tests;
