//! Split fixed-length nearest-point scans into independent lanes. Each lane
//! keeps the first strict improvement. Equal distances across lanes resolve
//! to the smaller original index, including when no point beats the bound.
use super::*;
use crate::passes::util::insert_const_int_before;
use wz_ir::{FCmpPred, ShuffleMask};
const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const M: TypeId = TypeId::V128_I64;

struct Scan {
    base: ValueId,
    point: [ValueId; 2],
    bound: ValueId,
    zero: ValueId,
    count: u128,
    result: ValueId,
    reverse: bool,
}

fn analyze(f: &Function, lp: &LoopInfo) -> Option<(Scan, u32)> {
    use Opcode::*;
    let h = lp.header;
    let p = lp.preheader?;
    let term = |bb: BlockId| f.insts[f.blocks[bb.index()].last_inst.index()];
    if lp.blocks.len() != 1
        || lp.latches.as_slice() != [h]
        || term(p).op != Jump
        || term(h).op != Branch
    {
        return None;
    }
    let &[cond, back, out] = f.inst_raw_operands(&term(h)) else {
        return None;
    };
    if back != h.raw() || out == back {
        return None;
    }
    let cmp = def(f, ValueId::new(cond))?;
    let (inc, n) = binary(f, cmp, ICmp)?;
    let (iv, one) = binary(f, def(f, inc)?, Add)?;
    let (count, 64) = const_int_of(f, n)? else {
        return None;
    };
    if cmp.aux != ICmpPred::Slt as u16
        || const_int_of(f, one)? != (1, 64)
        || !(4..=32).contains(&count)
        || count % 2 != 0
    {
        return None;
    }
    let initial = |v| {
        let i = def(f, v)?;
        (i.op == Phi && i.ops_len == 4 && f.inst_links[f.value_meta(v)?.def as usize].block == h)
            .then_some(())?;
        incoming(f, i, p)
    };
    let zero = initial(iv)?;
    if const_int_of(f, zero)? != (0, 64) || incoming(f, def(f, iv)?, h)? != inc {
        return None;
    }
    let mut phis = f
        .block_insts(h)
        .map(|id| f.insts[id.index()])
        .take_while(|i| i.op == Phi)
        .filter(|i| i.result != iv);
    let (mut best, mut key) = (phis.next()?, phis.next()?);
    if f.value_type(best.result)? == I {
        std::mem::swap(&mut best, &mut key);
    }
    if phis.next().is_some()
        || f.value_type(best.result)? != F
        || const_int_of(f, initial(key.result)?)? != (0, 64)
    {
        return None;
    }
    let bound = initial(best.result)?;
    let result = incoming(f, key, h)?;
    let update = def(f, result)?;
    let &[test, candidate, previous] = f.inst_raw_operands(&update) else {
        return None;
    };
    if update.op != Select || candidate != iv.raw() || previous != key.result.raw() {
        return None;
    }
    let pred = def(f, ValueId::new(test))?;
    let (d, prior) = binary(f, pred, FCmp)?;
    let minimum = def(f, incoming(f, best, h)?)?;
    if pred.aux != FCmpPred::Olt as u16
        || prior != best.result
        || minimum.op != Select
        || f.inst_raw_operands(&minimum) != [test, d.raw(), prior.raw()]
    {
        return None;
    }
    let (x, y) = binary(f, def(f, d)?, FAdd)?;
    let delta = |v| {
        let (a, b) = binary(f, def(f, v)?, FMul)?;
        if a != b {
            return None;
        }
        binary(f, def(f, a)?, FSub)
    };
    let (a, b) = delta(x)?;
    let (c, d) = delta(y)?;
    let local = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == h
        })
    };
    let reverse = !local(a);
    let (lo, hi, point) = if reverse {
        (b, d, [a, c])
    } else {
        (a, c, [b, d])
    };
    let first = addresses(f, lo, hi)?;
    let (base, idx, 3) = fields::parts(f, def(f, first)?)? else {
        return None;
    };
    let (counter, shift) = binary(f, def(f, idx)?, Shl)?;
    if counter != iv || const_int_of(f, shift)? != (1, 64) {
        return None;
    }
    if !local(lo) || !local(hi) || local(base) || point.iter().any(|&v| local(v)) {
        return None;
    }
    for &v in &point {
        let i = def(f, v)?;
        if !matches!(i.op, Load | ConstZero | ConstFloat) || i.flags != InstFlags::NONE {
            return None;
        }
    }
    let mut uses = value_use_counts(f);
    for id in f.block_insts(h) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE
            || !match i.op {
                Load => i.result == lo || i.result == hi,
                Branch | Phi | Add | Shl | ICmp | FCmp | PtrOffset | FAdd | FSub | FMul
                | Select => true,
                _ => false,
            }
        {
            return None;
        }
        for_each_inst_value_use(f, &i, |v| uses[v.index()] -= 1);
    }
    for id in f.block_insts(h) {
        let v = f.insts[id.index()].result;
        if v.is_valid() && v != result && uses[v.index()] != 0 {
            return None;
        }
    }
    if f.aux_shuffles.len() + count as usize > u16::MAX as usize {
        return None;
    }
    Some((
        Scan {
            base,
            point,
            bound,
            zero,
            count,
            result,
            reverse,
        },
        out,
    ))
}

pub(in super::super) fn transform(
    f: &mut Function,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> bool {
    use Opcode::*;
    let Some((p, out)) = analyze(f, lp) else {
        return false;
    };
    let end = f.blocks[lp.header.index()].last_inst;
    let dead = f
        .block_insts(lp.header)
        .take_while(|&id| id != end)
        .collect::<Vec<_>>();
    let (ops_start, ops_len) = f.push_operands(&[out]);
    f.insts[end.index()] = Inst {
        op: Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    f.branch_weights.retain(|&(b, _, _)| b != lp.header);
    emit(f, &p, end, &dead, None, arch);
    true
}

fn emit(
    f: &mut Function,
    p: &Scan,
    end: InstId,
    dead: &[InstId],
    packed: Option<ValueId>,
    arch: wz_target::Arch,
) {
    use Opcode::*;
    if arch == wz_target::Arch::X86_64
        && p.count >= 8
        && p.count.is_multiple_of(4)
        && f.aux_shuffles.len() <= u16::MAX as usize - 4
    {
        emit_v256(f, p, end, dead);
        return;
    }
    let query = packed.unwrap_or_else(|| {
        let x = before(f, end, VecSplat, V, &[p.point[0].raw()], 0);
        before(f, end, VecInsertLane, V, &[x.raw(), p.point[1].raw()], 1)
    });
    let mut min = before(f, end, VecSplat, V, &[p.bound.raw()], 0);
    let mut best = before(f, end, VecSplat, M, &[p.zero.raw()], 0);
    // Lane zero owns every earlier index. On an equal score (or when
    // neither side improves the initial bound), it wins by construction.
    let half = p.count / 2;
    for j in 0..half {
        let [a, b] = [j, j + half].map(|k| {
            let off = insert_const_int_before(f, end, I, k * 16);
            let addr = before(
                f,
                end,
                PtrOffset,
                TypeId::PTR,
                &[p.base.raw(), off.raw()],
                0,
            );
            let v = before(f, end, Load, V, &[addr.raw(), 8], 0);
            let args = if p.reverse {
                [query.raw(), v.raw()]
            } else {
                [v.raw(), query.raw()]
            };
            let r = before(f, end, FSub, V, &args, 0);
            before(f, end, FMul, V, &[r.raw(), r.raw()], 0)
        });
        let [xs, ys] = [[0, 2], [1, 3]].map(|mask| {
            let n = f.aux_shuffles.len() as u16;
            f.aux_shuffles.push(ShuffleMask::from_slice(&mask).unwrap());
            before(f, end, VecShuffle, V, &[a.raw(), b.raw()], n)
        });
        let d = before(f, end, FAdd, V, &[xs.raw(), ys.raw()], 0);
        let mask = before(f, end, FCmp, M, &[d.raw(), min.raw()], FCmpPred::Olt as u16);
        let mut bytes = [0; 64];
        bytes[..8].copy_from_slice(&(j as u64).to_le_bytes());
        bytes[8..16].copy_from_slice(&((j + half) as u64).to_le_bytes());
        let ops_start = f.aux_consts.len() as u32;
        f.aux_consts.push(wz_ir::ConstData::Vec { bytes, len: 16 });
        let idx = f.alloc_value(f.insts.len() as u32, M, ValueFlags::CONST);
        f.insert_inst_before(
            end,
            Inst {
                op: ConstVec,
                flags: InstFlags::NONE,
                result: idx,
                ops_start,
                ops_len: 0,
                aux: 0,
            },
        );
        best = before(
            f,
            end,
            VecSelect,
            M,
            &[mask.raw(), idx.raw(), best.raw()],
            0,
        );
        min = before(f, end, VecSelect, V, &[mask.raw(), d.raw(), min.raw()], 0);
    }
    let [a, b] = [0, 1].map(|k| before(f, end, VecExtractLane, F, &[min.raw()], k));
    let [x, y] = [0, 1].map(|k| before(f, end, VecExtractLane, I, &[best.raw()], k));
    let less = before(
        f,
        end,
        FCmp,
        TypeId::I1,
        &[b.raw(), a.raw()],
        FCmpPred::Olt as u16,
    );
    let winner = before(f, end, Select, I, &[less.raw(), y.raw(), x.raw()], 0);
    let mut outputs = FxHashMap::default();
    outputs.insert(p.result, winner);
    batch_replace_uses(f, &outputs);
    batch_unlink_insts_clean(f, dead);
}

/// 4-wide `V256_F64` AVX2 emission for x86-64: loads 4 contiguous `(x, y)` pairs in 2 `V256_F64`
/// loads (`vmovupd`/`vmovdqu`), squares deltas, de-interleaves via two `vshufpd`s, tracks per-lane
/// `(min, best_idx)` in `V256`, and finishes with exact lexicographic `(min, idx)` reduction so
/// equal distances always resolve to the globally smallest index.
fn emit_v256(f: &mut Function, p: &Scan, end: InstId, dead: &[InstId]) {
    use Opcode::*;
    const V4: TypeId = TypeId::V256_F64;
    const M4: TypeId = TypeId::V256_I64;
    let qx = before(f, end, VecSplat, V4, &[p.point[0].raw()], 0);
    let qy = before(f, end, VecSplat, V4, &[p.point[1].raw()], 0);
    let m_even = f.aux_shuffles.len() as u16;
    f.aux_shuffles.push(ShuffleMask::from_slice(&[0, 4, 2, 6]).unwrap());
    let m_odd = f.aux_shuffles.len() as u16;
    f.aux_shuffles.push(ShuffleMask::from_slice(&[1, 5, 3, 7]).unwrap());
    let query = before(f, end, VecShuffle, V4, &[qx.raw(), qy.raw()], m_even);
    let mut min = before(f, end, VecSplat, V4, &[p.bound.raw()], 0);
    let mut best = before(f, end, VecSplat, M4, &[p.zero.raw()], 0);

    let groups = p.count / 4;
    for g in 0..groups {
        let base_idx = g * 4;
        let load_sq = |f: &mut Function, byte_off: u128| {
            let off = insert_const_int_before(f, end, I, byte_off);
            let addr = before(
                f,
                end,
                PtrOffset,
                TypeId::PTR,
                &[p.base.raw(), off.raw()],
                0,
            );
            let v = before(f, end, Load, V4, &[addr.raw(), 8], 0);
            let args = if p.reverse {
                [query.raw(), v.raw()]
            } else {
                [v.raw(), query.raw()]
            };
            let r = before(f, end, FSub, V4, &args, 0);
            before(f, end, FMul, V4, &[r.raw(), r.raw()], 0)
        };
        let d01 = load_sq(f, base_idx * 16);
        let d23 = load_sq(f, base_idx * 16 + 32);
        let xs = before(f, end, VecShuffle, V4, &[d01.raw(), d23.raw()], m_even);
        let ys = before(f, end, VecShuffle, V4, &[d01.raw(), d23.raw()], m_odd);
        let dist = before(f, end, FAdd, V4, &[xs.raw(), ys.raw()], 0);
        let mask = before(f, end, FCmp, M4, &[dist.raw(), min.raw()], FCmpPred::Olt as u16);
        // `m_even`/`m_odd` produce lane order `[base+0, base+2, base+1, base+3]`.
        let mut bytes = [0u8; 64];
        for (lane, delta) in [0u64, 2, 1, 3].into_iter().enumerate() {
            bytes[lane * 8..(lane + 1) * 8].copy_from_slice(&(base_idx as u64 + delta).to_le_bytes());
        }
        let ops_start = f.aux_consts.len() as u32;
        f.aux_consts.push(wz_ir::ConstData::Vec { bytes, len: 32 });
        let idx = f.alloc_value(f.insts.len() as u32, M4, ValueFlags::CONST);
        f.insert_inst_before(
            end,
            Inst {
                op: ConstVec,
                flags: InstFlags::NONE,
                result: idx,
                ops_start,
                ops_len: 0,
                aux: 0,
            },
        );
        best = before(f, end, VecSelect, M4, &[mask.raw(), idx.raw(), best.raw()], 0);
        min = before(f, end, VecSelect, V4, &[mask.raw(), dist.raw(), min.raw()], 0);
    }

    let d = [0u16, 1, 2, 3].map(|k| before(f, end, VecExtractLane, F, &[min.raw()], k));
    let x = [0u16, 1, 2, 3].map(|k| before(f, end, VecExtractLane, I, &[best.raw()], k));
    let merge = |f: &mut Function, (da, xa): (ValueId, ValueId), (db, xb): (ValueId, ValueId)| {
        let lt = before(f, end, FCmp, TypeId::I1, &[db.raw(), da.raw()], FCmpPred::Olt as u16);
        let eq = before(f, end, FCmp, TypeId::I1, &[db.raw(), da.raw()], FCmpPred::Oeq as u16);
        let idx_lt = before(f, end, ICmp, TypeId::I1, &[xb.raw(), xa.raw()], ICmpPred::Slt as u16);
        let tie = before(f, end, And, TypeId::I1, &[eq.raw(), idx_lt.raw()], 0);
        let take_b = before(f, end, Or, TypeId::I1, &[lt.raw(), tie.raw()], 0);
        let dm = before(f, end, Select, F, &[take_b.raw(), db.raw(), da.raw()], 0);
        let xm = before(f, end, Select, I, &[take_b.raw(), xb.raw(), xa.raw()], 0);
        (dm, xm)
    };
    let m01 = merge(f, (d[0], x[0]), (d[1], x[1]));
    let m23 = merge(f, (d[2], x[2]), (d[3], x[3]));
    let (_, winner) = merge(f, m01, m23);

    let mut outputs = FxHashMap::default();
    outputs.insert(p.result, winner);
    batch_replace_uses(f, &outputs);
    batch_unlink_insts_clean(f, dead);
}
// Constant-trip loops can already have been unrolled. Match their use-def
// chain in program order. Consume exactly the load/arithmetic sequence, so
// a store, call, extra observable result or even a skipped point stops us.
fn straight(f: &Function, start: InstId, uses: &[u32]) -> Option<(Scan, Vec<InstId>)> {
    use Opcode::*;
    let mut id = start;
    let mut dead = Vec::new();
    let mut next = |op, refs| {
        let i = *f.insts.get(id.index())?;
        if i.op != op || i.flags != InstFlags::NONE || (refs != 0 && uses[i.result.index()] != refs)
        {
            return None;
        }
        dead.push(id);
        id = f.inst_links[id.index()].next;
        Some(i)
    };
    let mut point = [ValueId::INVALID; 2];
    let mut base = ValueId::INVALID;
    let mut bound = ValueId::INVALID;
    let mut zero = ValueId::INVALID;
    let mut min = ValueId::INVALID;
    let mut key = ValueId::INVALID;
    for k in 0..32u128 {
        let mut sq = [ValueId::INVALID; 2];
        for lane in 0..2 {
            let l = next(Load, 1)?;
            let &[addr, 8] = f.inst_raw_operands(&l) else {
                return None;
            };
            let (buf, off) = binary(f, def(f, ValueId::new(addr))?, PtrOffset)?;
            if !base.is_valid() {
                base = buf;
            }
            if f.value_type(l.result)? != F
                || buf != base
                || const_int_of(f, off)? != (16 * k + 8 * lane as u128, 64)
            {
                return None;
            }
            let sub = next(FSub, 2)?;
            let (a, b) = binary(f, sub, FSub)?;
            if k == 0 {
                point[lane] = a;
            }
            if b != l.result || a != point[lane] {
                return None;
            }
            let m = next(FMul, 1)?;
            if f.inst_raw_operands(&m) != [sub.result.raw(); 2] {
                return None;
            }
            sq[lane] = m.result;
        }
        let sum = next(FAdd, 0)?;
        if f.inst_raw_operands(&sum) != sq.map(ValueId::raw) {
            return None;
        }
        let cmp = next(FCmp, 0)?;
        let (a, b) = binary(f, cmp, FCmp)?;
        if k == 0 {
            bound = b;
            min = b;
        }
        if cmp.aux != FCmpPred::Olt as u16 || a != sum.result || b != min {
            return None;
        }
        if k != 0 {
            let idx = next(Select, 0)?;
            let &[test, n, old] = f.inst_raw_operands(&idx) else {
                return None;
            };
            if k == 1 {
                zero = ValueId::new(old);
                if const_int_of(f, zero)? != (0, 64) {
                    return None;
                }
                key = zero;
            }
            if test != cmp.result.raw()
                || const_int_of(f, ValueId::new(n))? != (k, 64)
                || old != key.raw()
            {
                return None;
            }
            key = idx.result;
            if uses[cmp.result.index()] == 1 && uses[sum.result.index()] == 1 {
                let count = k + 1;
                if uses[min.index()] != 1
                    || count < 4
                    || count % 2 != 0
                    || f.aux_shuffles.len() + count as usize > u16::MAX as usize
                {
                    return None;
                }
                return Some((
                    Scan {
                        base,
                        point,
                        bound,
                        zero,
                        count,
                        result: key,
                        reverse: true,
                    },
                    dead,
                ));
            }
            if uses[key.index()] != 1 {
                return None;
            }
        }
        if k > 0 && uses[min.index()] != 2 {
            return None;
        }
        if uses[cmp.result.index()] != if k == 0 { 1 } else { 2 } || uses[sum.result.index()] != 2 {
            return None;
        }
        let sel = next(Select, 0)?;
        if f.inst_raw_operands(&sel) != [cmp.result.raw(), sum.result.raw(), min.raw()] {
            return None;
        }
        min = sel.result;
    }
    None
}

// LICM can leave an unrolled scan with no center loads in the point loop.
// Pack the invariant coordinates at their definitions. Keep the entire
// ordered compare/select chain (including the bound and default key).
fn paired_squares(
    f: &mut Function,
    bb: BlockId,
    blocks: &[BlockId],
    uses: &mut Option<Vec<u32>>,
) -> bool {
    use Opcode::*;
    let mut coordinate = |v| {
        let (d, e) = binary(f, def(f, v)?, FMul)?;
        if d != e {
            return None;
        }
        let (q, c) = binary(f, def(f, d)?, FSub)?;
        if def(f, c)?.op != Load {
            return None;
        }
        let home = f.inst_links[f.value_meta(c)?.def as usize].block;
        if blocks.contains(&home) || f.blocks[home.index()].region.is_valid() {
            return None;
        }
        let counts = uses.get_or_insert_with(|| value_use_counts(f));
        (counts[v.index()] == 1 && counts[d.index()] == 2).then_some((q, c, home))
    };
    let mut groups = FxHashMap::default();
    for id in f.block_insts(bb) {
        let i = f.insts[id.index()];
        if i.op == FAdd
            && f.value_type(i.result) == Some(F)
            && let Some((a, b)) = binary(f, i, FAdd)
            && let Some((x, cx, home)) = coordinate(a)
            && let Some((y, cy, other)) = coordinate(b)
            && home == other
        {
            groups
                .entry((home, [x, y]))
                .or_insert_with(Vec::new)
                .push((id, [cx, cy]));
        }
    }
    let Some(((home, point), sites)) = groups.into_iter().find(|(_, sites)| sites.len() >= 4) else {
        return false;
    };
    let at = f.blocks[home.index()].last_inst;
    let query = point.map(|v| before(f, sites[0].0, VecSplat, V, &[v.raw()], 0));
    for pair in sites.as_chunks::<2>().0 {
        let pos = pair[0].0;
        let [x, y] = [0, 1].map(|k| {
            let a = before(f, at, VecSplat, V, &[pair[0].1[k].raw()], 0);
            let c = before(f, at, VecInsertLane, V, &[a.raw(), pair[1].1[k].raw()], 1);
            let d = before(f, pos, FSub, V, &[query[k].raw(), c.raw()], 0);
            before(f, pos, FMul, V, &[d.raw(), d.raw()], 0)
        });
        let sum = before(f, pos, FAdd, V, &[x.raw(), y.raw()], 0);
        for (lane, &(id, _)) in pair.iter().enumerate() {
            let (ops_start, ops_len) = f.push_operands(&[sum.raw()]);
            let i = &mut f.insts[id.index()];
            i.op = VecExtractLane;
            i.flags = InstFlags::NONE;
            i.ops_start = ops_start;
            i.ops_len = ops_len;
            i.aux = lane as u16;
        }
    }
    true
}

pub(in super::super) fn straight_line(
    f: &mut Function,
    graph: &CfgInfo,
    blocks: &[BlockId],
    uses: &mut Option<Vec<u32>>,
    arch: wz_target::Arch,
) -> bool {
    for &bb in blocks {
        let scan = f.block_insts(bb).find_map(|id| {
            let l = f.insts[id.index()];
            if l.op != Opcode::Load || f.value_type(l.result) != Some(F) {
                return None;
            }
            let &[addr, 8] = f.inst_raw_operands(&l) else {
                return None;
            };
            let (_, offset) = binary(f, def(f, ValueId::new(addr))?, Opcode::PtrOffset)?;
            if const_int_of(f, offset)?.0 != 0 {
                return None;
            }
            straight(f, id, uses.get_or_insert_with(|| value_use_counts(f)))
        });
        if let Some((p, dead)) = scan {
            let query = addresses(f, p.point[0], p.point[1])
                .filter(|_| clean_path(f, graph, dead[0], &p.point))
                .map(|ptr| before(f, dead[0], Opcode::Load, V, &[ptr.raw(), 8], 0));
            if let Some(v) = query {
                accumulate(f, graph, &p, bb, v, uses.as_ref().unwrap());
            }
            emit(f, &p, *dead.last().unwrap(), &dead, query, arch);
            return true;
        }
    }
    arch == wz_target::Arch::AArch64
        && blocks.len() <= 16
        && blocks.iter().any(|&bb| paired_squares(f, bb, blocks, uses))
}

#[cfg(test)]
#[path = "nearest_tests.rs"]
mod tests;

// Reuse the packed query in a pair of adjacent read-modify-writes.
// Every selected index is in [0, count), including the default. Both
// unsigned checks must be true and no effect may intervene between
// the two stores. Other uses of the scalar sums prevent packing.
fn accumulate(
    f: &mut Function,
    g: &CfgInfo,
    p: &Scan,
    bb: BlockId,
    query: ValueId,
    uses: &[u32],
) -> Option<()> {
    use super::super::sparse_store::branch;
    use crate::passes::util::replace_use_in_inst;
    use Opcode::*;
    let (lo, size, a, _) = branch(f, bb, ICmpPred::Ult)?;
    let (hi, limit, b, _) = branch(f, a, ICmpPred::Ult)?;
    let (winner, k) = binary(f, def(f, lo)?, Shl)?;
    let (x, one) = binary(f, def(f, hi)?, Add)?;
    if g.preds(a) != [bb]
        || g.preds(b) != [a]
        || a == b
        || [a, b]
            .iter()
            .any(|v| v.index() == 0 || *v == bb || f.blocks[v.index()].region.is_valid())
        || winner != p.result
        || const_int_of(f, k)? != (1, 64)
        || x != lo
        || const_int_of(f, one)? != (1, 64)
        || size != limit
        || const_int_of(f, size)?.0 < 2 * p.count
    {
        return None;
    }
    let mut dead = Vec::new();
    let mut first = None;
    let mut base = None;
    for ((block, index), lane) in [(a, lo), (b, hi)].into_iter().zip(p.point) {
        let mut it = f.block_insts(block);
        let [sh, addr, load, sum, store] =
            [it.next()?, it.next()?, it.next()?, it.next()?, it.next()?];
        let [s, q, l, r, t] = [sh, addr, load, sum, store].map(|id| f.insts[id.index()]);
        let (v, amount) = binary(f, s, Shl)?;
        let (ptr, offset) = binary(f, q, PtrOffset)?;
        if v != index
            || const_int_of(f, amount)? != (3, 64)
            || offset != s.result
            || ptr != *base.get_or_insert(ptr)
            || l.op != Load
            || l.flags != InstFlags::NONE
            || f.inst_raw_operands(&l) != [q.result.raw(), 8]
            || binary(f, r, FAdd)? != (l.result, lane)
            || t.op != Store
            || t.flags != InstFlags::NONE
            || f.inst_raw_operands(&t) != [q.result.raw(), r.result.raw(), 8]
            || uses[l.result.index()] != 1
            || uses[r.result.index()] != 1
        {
            return None;
        }
        if block == a {
            first = Some(q.result);
            if !it.all(|id| {
                let i = f.insts[id.index()];
                i.flags == InstFlags::NONE && matches!(i.op, Add | ICmp | Branch)
            }) {
                return None;
            }
        }
        dead.extend([load, sum, store]);
    }
    let ptr = first?.raw();
    let pos = dead[0];
    let prev = before(f, pos, Load, V, &[ptr, 8], 0);
    let pair = before(f, pos, FAdd, V, &[prev.raw(), query.raw()], 0);
    let (ops_start, ops_len) = f.push_operands(&[ptr, pair.raw(), 8]);
    f.insert_inst_before(
        pos,
        Inst {
            op: Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    for block in [bb, a] {
        let at = f.blocks[block.index()].last_inst;
        let cond = ValueId::new(f.inst_raw_operands(&f.insts[at.index()])[0]);
        let t = insert_const_int_before(f, at, TypeId::I1, 1);
        replace_use_in_inst(f, at, cond, t);
    }
    batch_unlink_insts_clean(f, &dead);
    Some(())
}
