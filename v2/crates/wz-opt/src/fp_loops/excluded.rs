//! Ordered, nested f64 reductions over an interleaved input. One index is
//! excluded, but all its fields are also read as invariant reference values.
//! That extra proof permits complete vector loads, even for the skipped lane.
//! Preserve scalar addition order and keep a fallback for any overlap.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_terminator_target,
};
use wz_ir::ICmpPred;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;
const BIT: TypeId = TypeId::I1;

struct Update {
    ptr: ValueId,
    term: ValueId,
    op: Opcode,
}
struct Plan {
    pre: BlockId,
    header: BlockId,
    exit: BlockId,
    length: ValueId,
    excluded: ValueId,
    base: ValueId,
    width: usize,
    streams: Vec<(ValueId, usize)>,
    references: Vec<(ValueId, ValueId)>,
    math: Vec<Inst>,
    updates: Vec<Update>,
}

fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn field(f: &Function, ptr: ValueId, index: ValueId) -> Option<(ValueId, usize, usize)> {
    let (base, bytes) = binary(f, ptr, Opcode::PtrOffset)?;
    let (mut item, k) = binary(f, bytes, Opcode::Shl)?;
    if const_int_of(f, k) != Some((3, 64)) {
        return None;
    }
    let mut field = 0;
    if let Some((a, b)) = binary(f, item, Opcode::Add) {
        field = const_int_of(f, b)?.0;
        item = a;
    }
    let width = if item == index {
        1
    } else {
        let (v, s) = binary(f, item, Opcode::Shl)?;
        let (n, 64) = const_int_of(f, s)? else {
            return None;
        };
        if v != index || n > 2 {
            return None;
        }
        1u128 << n
    };
    (field < width).then_some((base, width as usize, field as usize))
}

fn analyze(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<Plan> {
    let header = lp.header;
    let pre = lp.preheader?;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 3
        || pre == header
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
        || f.blocks[pre.index()].region.is_valid()
        || g.preds(header).len() != 2
    {
        return None;
    }
    let branch = |bb: BlockId| {
        let t = &f.insts[f.blocks[bb.index()].last_inst.index()];
        let &[c, taken, other] = f.inst_raw_operands(t) else {
            return None;
        };
        if t.op != Opcode::Branch {
            return None;
        }
        let c = ValueId::new(c);
        let (x, y) = binary(f, c, Opcode::ICmp)?;
        Some((
            ICmpPred::from_u16(def(f, c)?.aux)?,
            x,
            y,
            BlockId::new(taken),
            BlockId::new(other),
        ))
    };
    let (ICmpPred::Ne, a, b, body, skip) = branch(header)? else {
        return None;
    };
    if skip != latch
        || !lp.blocks.contains(&body)
        || g.preds(body) != [header]
        || g.succs(body) != [latch]
        || f.insts[f.blocks[body.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let phi = f.insts[f.blocks[header.index()].first_inst.index()];
    if phi.op != Opcode::Phi || const_int_of(f, incoming(f, phi, pre)?) != Some((0, 64)) {
        return None;
    }
    let iv = phi.result;
    let excluded = if a == iv {
        b
    } else if b == iv {
        a
    } else {
        return None;
    };
    let outside = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !outside(excluded) {
        return None;
    }
    let (ICmpPred::Slt, next, length, target, exit) = branch(latch)? else {
        return None;
    };
    let (n, 64) = const_int_of(f, length)? else {
        return None;
    };
    if target != header
        || !(32..=65536).contains(&n)
        || n % 4 != 0
        || !outside(length)
        || lp.blocks.contains(&exit)
        || incoming(f, phi, latch)? != next
        || !binary(f, next, Opcode::Add)
            .is_some_and(|(a, b)| a == iv && const_int_of(f, b) == Some((1, 64)))
        || f.insts[f.blocks[exit.index()].first_inst.index()].op == Opcode::Phi
    {
        return None;
    }
    if f.block_insts(header).count() != 4 || f.block_insts(latch).count() != 2 {
        return None;
    }
    for bb in [header, latch] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE
                || !matches!(
                    i.op,
                    Opcode::Phi | Opcode::Add | Opcode::ICmp | Opcode::Branch
                )
            {
                return None;
            }
        }
    }
    let mut dests = Vec::new();
    if f.block_insts(body).take(65).count() > 64 {
        return None;
    }
    for id in f.block_insts(body) {
        let i = &f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return None;
        }
        if i.op == Opcode::Store {
            let &[p, w, 8] = f.inst_raw_operands(i) else {
                return None;
            };
            let (ptr, w) = (ValueId::new(p), ValueId::new(w));
            if !outside(ptr) || f.value_type(w) != Some(F) || dests.iter().any(|&(p, _)| p == ptr) {
                return None;
            }
            dests.push((ptr, w));
        }
    }
    if !(1..=3).contains(&dests.len()) {
        return None;
    }
    let mut streams = Vec::new();
    let mut references = Vec::new();
    let mut math = Vec::new();
    let mut updates = Vec::new();
    let mut available = FxHashSet::default();
    let mut layout = None;
    let mut seen = 0u8;
    let mut loaded = FxHashMap::default();
    let mut computed = FxHashMap::default();
    for id in f.block_insts(body) {
        let i = f.insts[id.index()];
        let args = f.inst_raw_operands(&i);
        match i.op {
            Opcode::Add | Opcode::Shl | Opcode::PtrOffset | Opcode::Jump => {}
            Opcode::Load if f.value_type(i.result) == Some(F) => {
                let &[addr, 8] = args else { return None };
                let ptr = ValueId::new(addr);
                if dests.iter().any(|&(p, _)| p == ptr) {
                    if loaded.insert(ptr, i.result).is_some() {
                        return None;
                    }
                    continue;
                }
                let stable = outside(ptr);
                let (base, width, k) = field(f, ptr, if stable { excluded } else { iv })?;
                if !outside(base) || *layout.get_or_insert((base, width)) != (base, width) {
                    return None;
                }
                if stable {
                    references.push((i.result, ptr));
                    seen |= 1 << k;
                } else {
                    streams.push((i.result, k));
                }
                available.insert(i.result);
            }
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FSqrt
                if f.value_type(i.result) == Some(F) =>
            {
                if let Some(&(ptr, _)) = dests.iter().find(|&&(_, w)| w == i.result) {
                    let &[a, b] = args else { return None };
                    if !matches!(i.op, Opcode::FAdd | Opcode::FSub)
                        || loaded.get(&ptr) != Some(&ValueId::new(a))
                        || !available.contains(&ValueId::new(b))
                    {
                        return None;
                    }
                    computed.insert(
                        ptr,
                        Update {
                            ptr,
                            term: ValueId::new(b),
                            op: i.op,
                        },
                    );
                } else {
                    if !args
                        .iter()
                        .all(|&v| outside(ValueId::new(v)) || available.contains(&ValueId::new(v)))
                    {
                        return None;
                    }
                    available.insert(i.result);
                    math.push(i);
                }
            }
            Opcode::Store => updates.push(computed.remove(&ValueId::new(args[0]))?),
            _ => return None,
        }
    }
    let (base, width) = layout?;
    // Each displaced sample has a valid address because the reference
    // with the same field is loaded in every non-skipped iteration.
    if streams.is_empty()
        || streams.len() > 4
        || streams.iter().any(|&(_, k)| seen & (1 << k) == 0)
        || math.len() > 18
        || !math
            .iter()
            .any(|i| matches!(i.op, Opcode::FSqrt | Opcode::FDiv))
    {
        return None;
    }
    for &bb in g.rpo() {
        if lp.blocks.contains(&bb) {
            continue;
        }
        for id in f.block_insts(bb) {
            let mut escapes = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| escapes |= !outside(v));
            if escapes {
                return None;
            }
        }
    }
    Some(Plan {
        pre,
        header,
        exit,
        length,
        excluded,
        base,
        width,
        streams,
        references,
        math,
        updates,
    })
}

fn emit(f: &mut Function, p: Plan, arch: wz_target::Arch) {
    if arch == wz_target::Arch::X86_64 && f.aux_shuffles.len() <= u16::MAX as usize - 16 {
        emit_v256(f, p);
        return;
    }
    let term = |f: &mut Function, bb, op, args: &[u32]| {
        let (ops_start, ops_len) = f.push_operands(args);
        f.append_inst(
            bb,
            Inst {
                op,
                flags: InstFlags::NONE,
                aux: 0,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
            },
        )
    };
    let [check, start, chunk, fast, slow, latch, out] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.pre, p.header, check);
    rename_phi_pred(f, p.header, p.pre, check);
    let guard = term(f, check, Opcode::Branch, &[0, start.raw(), p.header.raw()]);
    let init = term(f, start, Opcode::Jump, &[chunk.raw()]);
    let step = term(f, chunk, Opcode::Branch, &[0, slow.raw(), fast.raw()]);
    let take = term(f, fast, Opcode::Jump, &[latch.raw()]);
    let mask = term(f, slow, Opcode::Jump, &[latch.raw()]);
    let back = term(f, latch, Opcode::Branch, &[0, chunk.raw(), out.raw()]);
    let end = term(f, out, Opcode::Jump, &[p.exit.raw()]);
    let pos = |f: &mut Function, v: ValueId| before(f, guard, Opcode::PtrToInt, I, &[v.raw()], 0);
    let cmp = |f: &mut Function, a: ValueId, b: ValueId| {
        before(
            f,
            guard,
            Opcode::ICmp,
            BIT,
            &[a.raw(), b.raw()],
            ICmpPred::Ult as u16,
        )
    };
    let and = |f: &mut Function, a: ValueId, b: ValueId| {
        before(f, guard, Opcode::And, BIT, &[a.raw(), b.raw()], 0)
    };
    let n = const_int_of(f, p.length).unwrap().0;
    let bytes = insert_const_int_before(f, guard, I, 8 * n * p.width as u128);
    let eight = insert_const_int_before(f, guard, I, 8);
    let base = pos(f, p.base);
    let high = before(f, guard, Opcode::Add, I, &[base.raw(), bytes.raw()], 0);
    let mut ok = cmp(f, p.excluded, p.length);
    let nowrap = cmp(f, base, high);
    ok = and(f, ok, nowrap);
    let mut ranges = vec![(base, high)];
    for u in &p.updates {
        let addr = pos(f, u.ptr);
        let past = before(f, guard, Opcode::Add, I, &[addr.raw(), eight.raw()], 0);
        let valid = cmp(f, addr, past);
        ok = and(f, ok, valid);
        for &(a, b) in &ranges {
            let left = before(
                f,
                guard,
                Opcode::ICmp,
                BIT,
                &[past.raw(), a.raw()],
                ICmpPred::Ule as u16,
            );
            let right = before(
                f,
                guard,
                Opcode::ICmp,
                BIT,
                &[b.raw(), addr.raw()],
                ICmpPred::Ule as u16,
            );
            let apart = before(f, guard, Opcode::Or, BIT, &[left.raw(), right.raw()], 0);
            ok = and(f, ok, apart);
        }
        ranges.push((addr, past));
    }
    f.operand_pool[f.insts[guard.index()].ops_start as usize] = ok.raw();
    let zero = insert_const_int_before(f, init, I, 0);
    let stride = insert_const_int_before(f, init, I, 4);
    let shift = insert_const_int_before(f, init, I, (p.width * 8).trailing_zeros() as u128);
    let index = before(f, step, Opcode::Phi, I, &[start.raw(), zero.raw()], 0);
    let mut constants = FxHashMap::default();
    for &(v, ptr) in &p.references {
        let x = before(f, init, Opcode::Load, F, &[ptr.raw(), 8], 0);
        constants.insert(v, before(f, init, Opcode::VecSplat, V, &[x.raw()], 0));
    }
    let mut accumulators = Vec::new();
    for u in &p.updates {
        let value = before(f, init, Opcode::Load, F, &[u.ptr.raw(), 8], 0);
        let phi = before(f, step, Opcode::Phi, F, &[start.raw(), value.raw()], 0);
        accumulators.push((u, phi, phi, phi));
    }
    let offset = before(f, step, Opcode::Shl, I, &[index.raw(), shift.raw()], 0);
    let addr = before(
        f,
        step,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p.base.raw(), offset.raw()],
        0,
    );
    let diff = before(f, step, Opcode::Sub, I, &[p.excluded.raw(), index.raw()], 0);
    let hit = before(f, step, Opcode::ICmp, BIT, &[diff.raw(), stride.raw()], ICmpPred::Ult as u16);
    f.operand_pool[f.insts[step.index()].ops_start as usize] = hit.raw();
    f.branch_weights.push((chunk, 1, (n / 4).saturating_sub(1).max(1) as u32));
    // Only widen if both fields were accessed, even at the excluded index.
    let masks = (arch == wz_target::Arch::AArch64
        && p.width == 2
        && (0..2).all(|i| p.streams.iter().any(|&(_, k)| k == i))
        && f.aux_shuffles.len() <= u16::MAX as usize - 2)
        .then(|| {
            [[0, 2], [1, 3]].map(|m| {
                let id = f.aux_shuffles.len() as u16;
                f.aux_shuffles.push(wz_ir::ShuffleMask::from_slice(&m).unwrap());
                id
            })
        });
    for first in [0, 2] {
        let mut values = FxHashMap::default();
        let xy = masks.map(|ids| {
            let ab = [first, first + 1].map(|i| {
                let off = insert_const_int_before(f, init, I, (16 * i) as u128);
                let ptr = before(f, step, Opcode::PtrOffset, TypeId::PTR, &[addr.raw(), off.raw()], 0);
                before(f, step, Opcode::Load, V, &[ptr.raw(), 8], 0).raw()
            });
            ids.map(|id| before(f, step, Opcode::VecShuffle, V, &ab, id))
        });
        for &(v, k) in &p.streams {
            if let Some(pair) = xy {
                values.insert(v, pair[k]);
                continue;
            }
            let mut load = |s: usize| {
                let offset = insert_const_int_before(f, init, I, (8 * (p.width * s + k)) as u128);
                let ptr = before(
                    f,
                    step,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[addr.raw(), offset.raw()],
                    0,
                );
                before(f, step, Opcode::Load, F, &[ptr.raw(), 8], 0)
            };
            let a = load(first);
            let b = load(first + 1);
            let pair = before(f, step, Opcode::VecSplat, V, &[a.raw()], 0);
            let lanes = before(f, step, Opcode::VecInsertLane, V, &[pair.raw(), b.raw()], 1);
            values.insert(v, lanes);
        }
        for op in &p.math {
            let inputs = f.inst_raw_operands(op).to_vec();
            let args: Vec<_> = inputs
                .iter()
                .map(|&val| {
                    let v = ValueId::new(val);
                    if let Some(&r) = values.get(&v) {
                        return r.raw();
                    }
                    constants
                        .entry(v)
                        .or_insert_with(|| before(f, init, Opcode::VecSplat, V, &[val], 0))
                        .raw()
                })
                .collect();
            values.insert(op.result, before(f, step, op.op, V, &args, op.aux));
        }
        for lane in 0..2 {
            let k = insert_const_int_before(f, init, I, (first + lane) as u128);
            let active = before(
                f,
                mask,
                Opcode::ICmp,
                BIT,
                &[diff.raw(), k.raw()],
                ICmpPred::Ne as u16,
            );
            for (u, _, all, sum) in &mut accumulators {
                let item = before(
                    f,
                    step,
                    Opcode::VecExtractLane,
                    F,
                    &[values[&u.term].raw()],
                    lane as u16,
                );
                *all = before(f, take, u.op, F, &[all.raw(), item.raw()], 0);
                let added = before(f, mask, u.op, F, &[sum.raw(), item.raw()], 0);
                *sum = before(
                    f,
                    mask,
                    Opcode::Select,
                    F,
                    &[active.raw(), added.raw(), sum.raw()],
                    0,
                );
            }
        }
    }
    let step = back;
    for (u, phi, all, masked) in accumulators {
        let args = [fast.raw(), all.raw(), slow.raw(), masked.raw()];
        let sum = before(f, step, Opcode::Phi, F, &args, 0);
        add_edge(f, phi, latch, sum);
        let (ops_start, ops_len) = f.push_operands(&[u.ptr.raw(), sum.raw(), 8]);
        f.insert_inst_before(
            end,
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
    let next = before(f, step, Opcode::Add, I, &[index.raw(), stride.raw()], 0);
    add_edge(f, index, latch, next);
    let more = before(
        f,
        step,
        Opcode::ICmp,
        BIT,
        &[next.raw(), p.length.raw()],
        ICmpPred::Ult as u16,
    );
    f.operand_pool[f.insts[step.index()].ops_start as usize] = more.raw();
    f.recompute_cfg();
}

pub(super) fn transform(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> bool {
    if let Some(plan) = analyze(f, g, lp) {
        emit(f, plan, arch);
        true
    } else {
        false
    }
}

/// 4-wide `V256_F64` AVX2 emission for x86-64: computes 4 items in one `vsqrtpd`/`vdivpd`,
/// uses `2 x V256_F64` loads + `vshufpd` de-interleave for `width == 2` (extracting in
/// `[0, 2, 1, 3]` order to preserve exact scalar accumulation), and branches past the
/// 4 per-lane `Select` masks on the `>95%` of chunks not containing `p.excluded`.
fn emit_v256(f: &mut Function, p: Plan) {
    use wz_ir::ShuffleMask;
    const V4: TypeId = TypeId::V256_F64;
    let term = |f: &mut Function, bb: BlockId, op: Opcode, args: &[u32]| {
        let (ops_start, ops_len) = f.push_operands(args);
        f.append_inst(
            bb,
            Inst {
                op,
                flags: InstFlags::NONE,
                aux: 0,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
            },
        )
    };
    let [check, start, chunk, fast_acc, slow_acc, latch, out] =
        std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.pre, p.header, check);
    rename_phi_pred(f, p.header, p.pre, check);
    let guard = term(f, check, Opcode::Branch, &[0, start.raw(), p.header.raw()]);
    let init = term(f, start, Opcode::Jump, &[chunk.raw()]);
    let split_br = term(f, chunk, Opcode::Branch, &[0, slow_acc.raw(), fast_acc.raw()]);
    let fast_jmp = term(f, fast_acc, Opcode::Jump, &[latch.raw()]);
    let slow_jmp = term(f, slow_acc, Opcode::Jump, &[latch.raw()]);
    let step = term(f, latch, Opcode::Branch, &[0, chunk.raw(), out.raw()]);
    let end = term(f, out, Opcode::Jump, &[p.exit.raw()]);

    let pos = |f: &mut Function, v: ValueId| before(f, guard, Opcode::PtrToInt, I, &[v.raw()], 0);
    let cmp_ult = |f: &mut Function, a: ValueId, b: ValueId| {
        before(f, guard, Opcode::ICmp, BIT, &[a.raw(), b.raw()], ICmpPred::Ult as u16)
    };
    let and_b = |f: &mut Function, a: ValueId, b: ValueId| {
        before(f, guard, Opcode::And, BIT, &[a.raw(), b.raw()], 0)
    };
    let n = const_int_of(f, p.length).unwrap().0;
    let bytes = insert_const_int_before(f, guard, I, 8 * n * p.width as u128);
    let eight = insert_const_int_before(f, guard, I, 8);
    let base = pos(f, p.base);
    let high = before(f, guard, Opcode::Add, I, &[base.raw(), bytes.raw()], 0);
    let mut ok = cmp_ult(f, p.excluded, p.length);
    let nowrap = cmp_ult(f, base, high);
    ok = and_b(f, ok, nowrap);
    let mut ranges = vec![(base, high)];
    for u in &p.updates {
        let addr = pos(f, u.ptr);
        let past = before(f, guard, Opcode::Add, I, &[addr.raw(), eight.raw()], 0);
        let valid = cmp_ult(f, addr, past);
        ok = and_b(f, ok, valid);
        for &(a, b) in &ranges {
            let left = before(
                f,
                guard,
                Opcode::ICmp,
                BIT,
                &[past.raw(), a.raw()],
                ICmpPred::Ule as u16,
            );
            let right = before(
                f,
                guard,
                Opcode::ICmp,
                BIT,
                &[b.raw(), addr.raw()],
                ICmpPred::Ule as u16,
            );
            let apart = before(f, guard, Opcode::Or, BIT, &[left.raw(), right.raw()], 0);
            ok = and_b(f, ok, apart);
        }
        ranges.push((addr, past));
    }
    f.operand_pool[f.insts[guard.index()].ops_start as usize] = ok.raw();

    let zero = insert_const_int_before(f, init, I, 0);
    let stride = insert_const_int_before(f, init, I, 4);
    let shift = insert_const_int_before(f, init, I, (p.width * 8).trailing_zeros() as u128);
    let c32 = insert_const_int_before(f, init, I, 32);
    let index = before(f, split_br, Opcode::Phi, I, &[start.raw(), zero.raw()], 0);
    let mut constants = FxHashMap::default();
    for &(v, ptr) in &p.references {
        let x = before(f, init, Opcode::Load, F, &[ptr.raw(), 8], 0);
        constants.insert(v, before(f, init, Opcode::VecSplat, V4, &[x.raw()], 0));
    }
    let mut acc_phis = Vec::new();
    for u in &p.updates {
        let value = before(f, init, Opcode::Load, F, &[u.ptr.raw(), 8], 0);
        let phi = before(f, split_br, Opcode::Phi, F, &[start.raw(), value.raw()], 0);
        acc_phis.push((u, phi));
    }

    let offset = before(f, split_br, Opcode::Shl, I, &[index.raw(), shift.raw()], 0);
    let addr = before(
        f,
        split_br,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p.base.raw(), offset.raw()],
        0,
    );
    let mut values = FxHashMap::default();
    let lane_order: [u16; 4] = if p.width == 2 {
        let p01 = before(f, split_br, Opcode::Load, V4, &[addr.raw(), 8], 0);
        let addr32 = before(
            f,
            split_br,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[addr.raw(), c32.raw()],
            0,
        );
        let p23 = before(f, split_br, Opcode::Load, V4, &[addr32.raw(), 8], 0);
        let m_even = f.aux_shuffles.len() as u16;
        f.aux_shuffles.push(ShuffleMask::from_slice(&[0, 4, 2, 6]).unwrap());
        let m_odd = f.aux_shuffles.len() as u16;
        f.aux_shuffles.push(ShuffleMask::from_slice(&[1, 5, 3, 7]).unwrap());
        let mut cache: [Option<ValueId>; 2] = [None, None];
        for &(v, k) in &p.streams {
            let vec_val = *cache[k].get_or_insert_with(|| {
                let m = if k == 0 { m_even } else { m_odd };
                before(f, split_br, Opcode::VecShuffle, V4, &[p01.raw(), p23.raw()], m)
            });
            values.insert(v, vec_val);
        }
        [0, 2, 1, 3]
    } else if p.width == 1 {
        let loaded = before(f, split_br, Opcode::Load, V4, &[addr.raw(), 8], 0);
        for &(v, _) in &p.streams {
            values.insert(v, loaded);
        }
        [0, 1, 2, 3]
    } else {
        let m_pair = f.aux_shuffles.len() as u16;
        f.aux_shuffles.push(ShuffleMask::from_slice(&[0, 4, 2, 6]).unwrap());
        let m_join = f.aux_shuffles.len() as u16;
        f.aux_shuffles.push(ShuffleMask::from_slice(&[0, 1, 4, 5]).unwrap());
        for &(v, k) in &p.streams {
            let mut s = [ValueId::INVALID; 4];
            for (idx_s, slot) in s.iter_mut().enumerate() {
                let off = insert_const_int_before(f, init, I, (8 * (p.width * idx_s + k)) as u128);
                let ptr = before(
                    f,
                    split_br,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[addr.raw(), off.raw()],
                    0,
                );
                let val = before(f, split_br, Opcode::Load, F, &[ptr.raw(), 8], 0);
                *slot = before(f, split_br, Opcode::VecSplat, V4, &[val.raw()], 0);
            }
            let ab = before(f, split_br, Opcode::VecShuffle, V4, &[s[0].raw(), s[1].raw()], m_pair);
            let cd = before(f, split_br, Opcode::VecShuffle, V4, &[s[2].raw(), s[3].raw()], m_pair);
            let vec_val = before(f, split_br, Opcode::VecShuffle, V4, &[ab.raw(), cd.raw()], m_join);
            values.insert(v, vec_val);
        }
        [0, 1, 2, 3]
    };

    for op in &p.math {
        let inputs = f.inst_raw_operands(op).to_vec();
        let args: Vec<_> = inputs
            .iter()
            .map(|&val| {
                let v = ValueId::new(val);
                if let Some(&r) = values.get(&v) {
                    return r.raw();
                }
                constants
                    .entry(v)
                    .or_insert_with(|| before(f, init, Opcode::VecSplat, V4, &[val], 0))
                    .raw()
            })
            .collect();
        values.insert(op.result, before(f, split_br, op.op, V4, &args, op.aux));
    }

    // Check whether `p.excluded` lies in `[index, index + 4)` (unsigned `excluded - index < 4`).
    let diff = before(f, split_br, Opcode::Sub, I, &[p.excluded.raw(), index.raw()], 0);
    let has_excl = before(
        f,
        split_br,
        Opcode::ICmp,
        BIT,
        &[diff.raw(), stride.raw()],
        ICmpPred::Ult as u16,
    );
    f.operand_pool[f.insts[split_br.index()].ops_start as usize] = has_excl.raw();
    f.branch_weights.push((chunk, 1, 32));

    // Fast path (`fast_acc`): no lane equals `p.excluded`; accumulate all 4 lanes in exact order.
    let mut fast_sums: Vec<ValueId> = acc_phis.iter().map(|&(_, phi)| phi).collect();
    for &lane in &lane_order {
        for (idx_u, &(u, _)) in acc_phis.iter().enumerate() {
            let item = before(
                f,
                fast_jmp,
                Opcode::VecExtractLane,
                F,
                &[values[&u.term].raw()],
                lane,
            );
            fast_sums[idx_u] = before(f, fast_jmp, u.op, F, &[fast_sums[idx_u].raw(), item.raw()], 0);
        }
    }

    // Slow path (`slow_acc`): mask out the single excluded lane in exact order.
    let mut slow_sums: Vec<ValueId> = acc_phis.iter().map(|&(_, phi)| phi).collect();
    for (step_k, &lane) in lane_order.iter().enumerate() {
        let k_c = insert_const_int_before(f, init, I, step_k as u128);
        let cur_i = before(f, slow_jmp, Opcode::Add, I, &[index.raw(), k_c.raw()], 0);
        let active = before(
            f,
            slow_jmp,
            Opcode::ICmp,
            BIT,
            &[cur_i.raw(), p.excluded.raw()],
            ICmpPred::Ne as u16,
        );
        for (idx_u, &(u, _)) in acc_phis.iter().enumerate() {
            let item = before(
                f,
                slow_jmp,
                Opcode::VecExtractLane,
                F,
                &[values[&u.term].raw()],
                lane,
            );
            let added = before(f, slow_jmp, u.op, F, &[slow_sums[idx_u].raw(), item.raw()], 0);
            slow_sums[idx_u] = before(
                f,
                slow_jmp,
                Opcode::Select,
                F,
                &[active.raw(), added.raw(), slow_sums[idx_u].raw()],
                0,
            );
        }
    }

    for (idx_u, &(u, phi)) in acc_phis.iter().enumerate() {
        let merged = before(
            f,
            step,
            Opcode::Phi,
            F,
            &[
                fast_acc.raw(),
                fast_sums[idx_u].raw(),
                slow_acc.raw(),
                slow_sums[idx_u].raw(),
            ],
            0,
        );
        add_edge(f, phi, latch, merged);
        let (ops_start, ops_len) = f.push_operands(&[u.ptr.raw(), merged.raw(), 8]);
        f.insert_inst_before(
            end,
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
    let next = before(f, step, Opcode::Add, I, &[index.raw(), stride.raw()], 0);
    add_edge(f, index, latch, next);
    let more = before(
        f,
        step,
        Opcode::ICmp,
        BIT,
        &[next.raw(), p.length.raw()],
        ICmpPred::Ult as u16,
    );
    f.operand_pool[f.insts[step.index()].ops_start as usize] = more.raw();
    f.branch_weights.push((latch, 32, 1));
    f.recompute_cfg();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};
    use wz_target::OptLevel;
    #[test]
    fn keeps_excluded_lanes_ordered_and_falls_back_on_alias() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (length, other_reference, volatile) in [
            (32, false, false),
            (33, false, false),
            (32, true, false),
            (32, false, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("reduce_except", vec![I; 2], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, body, latch, end] = std::array::from_fn(|_| b.create_block());
            let (skip, out) = (b.param(0), b.param(1));
            b.switch_to_block(pre);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let n = b.const_int(I, length);
            let slot = b.create_slot(320, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..40 {
                let k = b.const_int(I, j * 8);
                let loc = b.ptr_offset(base, k);
                let v = b.const_float_bits(F, ((j as f64 + 2.) / 3.).to_bits() as u128);
                b.store(loc, v, 8);
            }
            let stable = b.binop(
                Opcode::Shl,
                InstFlags::NONE,
                if other_reference { one } else { skip },
                three,
            );
            let p = b.ptr_offset(base, stable);
            let dst = b.ptr_offset(base, out);
            b.jump(h);
            b.switch_to_block(h);
            let (ix, iv) = b.phi(I, &[(pre, zero)]);
            let next = b.add(iv, one);
            let active = b.icmp(ICmpPred::Ne, iv, skip);
            b.branch(active, body, latch);
            b.switch_to_block(body);
            let scaled = b.binop(Opcode::Shl, InstFlags::NONE, iv, three);
            let ptr = b.ptr_offset(base, scaled);
            let sample = b.load(ptr, F, 8);
            let reference = b.load(p, F, 8);
            let square = b.binop(Opcode::FMul, InstFlags::NONE, sample, sample);
            let v = b.binop(Opcode::FDiv, InstFlags::NONE, square, reference);
            let old = b.load(dst, F, 8);
            let sum = b.binop(Opcode::FAdd, InstFlags::NONE, old, v);
            b.store_with_flags(
                dst,
                sum,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            b.jump(latch);
            b.switch_to_block(latch);
            let more = b.icmp(ICmpPred::Slt, next, n);
            b.add_phi_incoming(ix, latch, next);
            b.branch(more, h, end);
            b.switch_to_block(end);
            let final_value = b.load(dst, F, 8);
            let bits = b.cast(Opcode::Bitcast, final_value, I);
            b.ret(&[bits]);
            b.finish();
            let m = m.finish();
            let args = [3, 312].map(InterpValue::i64);
            let after = diff_check_pass(
                &m,
                &FpLoops,
                id,
                &args,
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                f.insts
                    .iter()
                    .any(|i| i.op == Opcode::FDiv && f.value_type(i.result) == Some(V)),
                !volatile && !other_reference && length == 32
            );
            for excluded in [0, 1, 2, 3, 4, 31, 35] {
                for addr in [0, 64, 248, 304] {
                    let args = [excluded, addr].map(InterpValue::i64);
                    diff_check_module(&m, &after, id, &args, InterpConfig::default()).unwrap();
                }
            }
        }
    }
}
