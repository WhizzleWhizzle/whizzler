//! Alternate disjoint buffers between fixed rectangular sweeps. The first
//! full copy establishes both identical borders and all invariant checks.
//! Each pair of updates restores the original roles. A final scalar update
//! and copy produce both observable arrays and all original live-outs.
use super::*;
use crate::analysis::{ColdTierMap, LoopForest};
use crate::passes::util::value_use_counts;

#[path = "sweep_single.rs"]
mod sweep_single;

struct Rows {
    header: BlockId,
    latch: BlockId,
    origin: ValueId,
    height: u128,
    base: u128,
    pitch: u128,
    width: u128,
}

// Only the row index, its unit increment and the scaled row origin
// can vary outside the inner loop. In particular a scalar length or
// a pointer loaded from a stable address must not depend on the row.
fn rectangle(f: &Function, g: &CfgInfo, lp: &LoopInfo, p: &StreamPlan) -> Option<Rows> {
    let header = lp.preheader?;
    let &[_, _, exit] = f.inst_raw_operands(&f.insts[f.blocks[p.latch.index()].last_inst.index()])
    else {
        return None;
    };
    let latch = BlockId::new(exit);
    if p.second.is_none()
        || g.preds(header).len() != 2
        || g.preds(latch) != [p.latch]
        || [header, latch]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let code = |bb| {
        f.block_insts(bb)
            .take(5)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let [phi, advance, shift, jump] = code(header)[..] else {
        return None;
    };
    let [test, br] = code(latch)[..] else {
        return None;
    };
    if phi.op != Opcode::Phi
        || f.value_type(phi.result) != Some(I)
        || shift.op != Opcode::Shl
        || jump.op != Opcode::Jump
        || f.inst_raw_operands(&jump) != [p.header.raw()]
        || br.op != Opcode::Branch
        || test.op != Opcode::ICmp
        || test.aux != ICmpPred::Slt as u16
        || [phi, advance, shift, jump, test, br]
            .iter()
            .any(|i| i.flags != InstFlags::NONE)
    {
        return None;
    }
    let &[cond, back, done] = f.inst_raw_operands(&br) else {
        return None;
    };
    if cond != test.result.raw()
        || back != header.raw()
        || done == back
        || done == exit
        || lp.blocks.contains(&BlockId::new(done))
    {
        return None;
    }
    let row = phi.result;
    let next = incoming(f, phi, latch)?;
    let entry = *g.preds(header).iter().find(|&&b| b != latch)?;
    let first = incoming(f, phi, entry)?;
    let (x, one) = binary(f, next, Opcode::Add)?;
    let (y, k) = binary(f, shift.result, Opcode::Shl)?;
    let (n, limit) = binary(f, test.result, Opcode::ICmp)?;
    if advance.result != next
        || x != row
        || y != row
        || n != next
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let k = const_int_of(f, k)?.0;
    let lo = const_int_of(f, first)?.0;
    let hi = const_int_of(f, limit)?.0;
    let width = const_int_of(f, p.end)?
        .0
        .checked_sub(const_int_of(f, p.first)?.0)?;
    if k > 19 || hi > 1_048_576 || hi < lo + 5 || width < 8 || !width.is_multiple_of(2) {
        return None;
    }
    let pitch = 1u128 << k;
    if width > pitch || (hi - lo) * pitch > 1_048_576 {
        return None;
    }
    let center = |idx| {
        binary(f, idx, Opcode::Add).is_some_and(|(a, b)| {
            (a == p.iv && b == shift.result) || (a == shift.result && b == p.iv)
        })
    };
    let index = |v| {
        center(v)
            || [Opcode::Add, Opcode::Sub].iter().any(|&op| {
                binary(f, v, op).is_some_and(|(a, b)| center(a) && const_int_of(f, b).is_some())
            })
    };
    if p.checks
        .iter()
        .any(|&(v, b)| !index(v) || [row, next, shift.result].contains(&b))
        || p.unchecked.iter().any(|&v| !index(v))
    {
        return None;
    }
    Some(Rows {
        header,
        latch,
        origin: shift.result,
        height: hi - lo,
        base: lo * pitch + const_int_of(f, p.first)?.0,
        pitch,
        width,
    })
}

struct Plan {
    grid: StreamPlan,
    rows: Rows,
    header: BlockId,
    latch: BlockId,
    iv: ValueId,
    start: ValueId,
    next: ValueId,
    steps: u128,
    size: u128,
    pairs: [(ValueId, ValueId); 2],
    // Scalar stream pointer, backing array, byte displacement at the first cell.
    streams: Vec<(ValueId, ValueId, u128)>,
}

fn parts(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, idx, 3) = fields::parts(f, def(f, ptr)?)? else {
        return None;
    };
    Some((base, idx))
}
fn jump(f: &Function, bb: BlockId, to: BlockId) -> bool {
    let j = f.insts[f.blocks[bb.index()].last_inst.index()];
    j.op == Opcode::Jump && f.inst_raw_operands(&j) == [to.raw()]
}
fn analyze_sweep(f: &Function, g: &CfgInfo, loops: &LoopForest, lp: &LoopInfo) -> Option<Plan> {
    let mid = &loops.loops[lp.parent?.index()];
    let outer = &loops.loops[mid.parent?.index()];
    if mid.children.len() != 1
        || outer.children.len() != 2
        || outer.blocks.len() > 24
        || outer
            .blocks
            .iter()
            .any(|&bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let grid = analyze(f, g, lp)?;
    let rows = rectangle(f, g, lp, &grid)?;
    let copy_loop = &loops.loops[outer.children.iter().find(|&&id| id != mid.id)?.index()];
    let copy = analyze(f, g, copy_loop)?;
    let header = outer.header;
    let &[latch] = outer.latches.as_slice() else {
        return None;
    };
    let link = copy_loop.preheader?;
    if mid.header != rows.header
        || mid.blocks.len() != lp.blocks.len() + 2
        || outer.blocks.len() != mid.blocks.len() + copy_loop.blocks.len() + 3
        || !jump(f, header, rows.header)
        || g.preds(link) != [rows.latch]
        || f.block_insts(link).count() != 1
        || !jump(f, link, copy.header)
        || g.preds(latch) != [copy.latch]
        || g.preds(header).len() != 2
        || copy.reads.iter().any(|&(_, varying)| !varying)
        || copy.ops.len() != 2
        || copy.ops.iter().any(|op| op.op != Opcode::Load)
        || const_int_of(f, copy.first)? != (0, 64)
    {
        return None;
    }
    // No evolving state other than time and the arrays is allowed. Time
    // cannot participate in any address, branch guard or arithmetic.
    let code = |bb| {
        f.block_insts(bb)
            .take(4)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let [phi, inc, _] = code(header)[..] else {
        return None;
    };
    let [cmp, br] = code(latch)[..] else {
        return None;
    };
    let iv = phi.result;
    let ty = f.value_type(iv)?;
    let next = inc.result;
    let &[cond, back, exit] = f.inst_raw_operands(&br) else {
        return None;
    };
    if phi.op != Opcode::Phi
        || !matches!(ty, TypeId::I32 | I)
        || incoming(f, phi, latch)? != next
        || br.op != Opcode::Branch
        || cmp.aux != ICmpPred::Slt as u16
        || cond != cmp.result.raw()
        || back != header.raw()
        || outer.blocks.contains(&BlockId::new(exit))
    {
        return None;
    }
    let (x, one) = binary(f, next, Opcode::Add)?;
    let (y, end) = binary(f, cmp.result, Opcode::ICmp)?;
    let start = incoming(f, phi, *g.preds(header).iter().find(|&&b| b != latch)?)?;
    let lo = const_int_of(f, start)?.0;
    let hi = const_int_of(f, end)?.0;
    if x != iv || y != next || const_int_of(f, one)?.0 != 1 || hi > 1_048_576 || hi < lo + 8 {
        return None;
    }
    let size = const_int_of(f, copy.end)?.0;
    let pair = |dst, value| {
        let (from, k) = parts(f, dst)?;
        let (to, i) = parts(f, ValueId::new(f.inst_raw_operands(&def(f, value)?)[0]))?;
        (i == copy.iv && k == copy.iv).then_some((from, to))
    };
    let (to, val) = copy.second?;
    let pairs = [pair(copy.dst, copy.result)?, pair(to, val)?];
    let center = |idx| {
        binary(f, idx, Opcode::Add).is_some_and(|(a, b)| {
            (a == grid.iv && b == rows.origin) || (b == grid.iv && a == rows.origin)
        })
    };
    let (dst, _) = grid.second?;
    let (a, ia) = parts(f, grid.dst)?;
    let (b, ib) = parts(f, dst)?;
    if !center(ia) || !center(ib) || [a, b] != [pairs[0].1, pairs[1].1] {
        return None;
    }
    let mut streams = vec![(grid.dst, a, rows.base * 8), (dst, b, rows.base * 8)];
    let last = (rows.height - 1) * rows.pitch + rows.width;
    if rows.base + last > size {
        return None;
    }
    for &(ptr, varying) in &grid.reads {
        if !varying {
            continue;
        }
        let (array, idx) = parts(f, ptr)?;
        if !pairs.iter().any(|&(src, _)| src == array) {
            return None;
        }
        let offset = if center(idx) {
            0
        } else {
            [Opcode::Add, Opcode::Sub].into_iter().find_map(|op| {
                let (c, k) = binary(f, idx, op)?;
                let k = const_int_of(f, k)?.0 as i64 as i128;
                center(c).then_some(if op == Opcode::Add { k } else { -k })
            })?
        };
        let base = u128::try_from(rows.base as i128 + offset).ok()?;
        if base + last > size {
            return None;
        }
        streams.push((ptr, array, base * 8));
    }
    // Every varying guard has to refer to one of the proven interior
    // or halo streams. Unrelated subscripts could fail on a later pass.
    if grid.checks.iter().any(|&(idx, _)| {
        !streams
            .iter()
            .any(|&(ptr, _, _)| parts(f, ptr).is_some_and(|(_, i)| i == idx))
    }) {
        return None;
    }
    let uses = value_use_counts(f);
    if uses[iv.index()] != 1 || uses[next.index()] != 2 {
        return None;
    }
    Some(Plan {
        grid,
        rows,
        header,
        latch,
        iv,
        start,
        next,
        steps: (hi - lo - 2) & !1,
        size,
        pairs,
        streams,
    })
}

fn go(f: &mut Function, from: BlockId, to: BlockId) -> InstId {
    let (ops_start, ops_len) = f.push_operands(&[to.raw()]);
    f.append_inst(
        from,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            ops_start,
            ops_len,
            result: ValueId::INVALID,
            aux: 0,
        },
    )
}
fn emit_sweep(f: &mut Function, p: Plan) {
    let [check, step, row, inner, tail, done] = std::array::from_fn(|_| f.create_block());
    let guard = branch(f, check, step, p.header);
    let begin = go(f, step, row);
    let iter = go(f, row, inner);
    let more = branch(f, inner, inner, tail);
    let advance = branch(f, tail, row, done);
    let repeat = branch(f, done, step, p.header);
    replace_terminator_target(f, p.latch, p.header, check);
    rename_phi_pred(f, p.header, p.latch, check);
    let mut ok = before(
        f,
        guard,
        Opcode::ICmp,
        TypeId::I1,
        &[p.iv.raw(), p.start.raw()],
        ICmpPred::Eq as u16,
    );
    // For [addr, addr+size) and [other, other+n), the overlapping
    // differences addr-other run from 1-size to n-1, modulo tag bits.
    let mask = insert_const_int_before(f, guard, I, (1 << 56) - 1);
    let bytes = insert_const_int_before(f, guard, I, p.size * 8 - 1);
    let both = insert_const_int_before(f, guard, I, p.size * 16 - 1);
    let mut addresses = vec![];
    // A pointer or length loaded by the last scalar cell must stay
    // unchanged, including through the copy back to the input arrays.
    let combined = insert_const_int_before(f, guard, I, p.size * 8 + 7);
    for &(addr, varying) in &p.grid.reads {
        if !varying {
            let addr = before(f, guard, Opcode::PtrToInt, I, &[addr.raw()], 0);
            addresses.push((addr.raw(), combined));
        }
    }
    let size = insert_const_int_before(f, guard, I, p.size);
    for &(_, bound) in &p.grid.checks {
        let valid = before(
            f,
            guard,
            Opcode::ICmp,
            TypeId::I1,
            &[bound.raw(), size.raw()],
            ICmpPred::Uge as u16,
        );
        ok = before(
            f,
            guard,
            Opcode::And,
            TypeId::I1,
            &[ok.raw(), valid.raw()],
            0,
        );
    }
    for (a, b) in p.pairs {
        for base in [a, b] {
            let addr = before(f, guard, Opcode::PtrToInt, I, &[base.raw()], 0);
            for &(other, limit) in &addresses {
                let diff = before(f, guard, Opcode::Sub, I, &[addr.raw(), other], 0);
                let shifted = before(f, guard, Opcode::Add, I, &[diff.raw(), bytes.raw()], 0);
                let dist = before(f, guard, Opcode::And, I, &[shifted.raw(), mask.raw()], 0);
                let apart = before(
                    f,
                    guard,
                    Opcode::ICmp,
                    TypeId::I1,
                    &[dist.raw(), limit.raw()],
                    ICmpPred::Uge as u16,
                );
                ok = before(
                    f,
                    guard,
                    Opcode::And,
                    TypeId::I1,
                    &[ok.raw(), apart.raw()],
                    0,
                );
            }
            addresses.push((addr.raw(), both));
        }
    }
    set_cond(f, guard, ok);
    let ty = f.value_type(p.iv).unwrap();
    let k = insert_const_int_before(f, guard, ty, p.steps);
    let end = before(f, guard, Opcode::Add, ty, &[p.next.raw(), k.raw()], 0);
    let one = insert_const_int_before(f, guard, ty, 1);
    let current = before(f, begin, Opcode::Phi, ty, &[check.raw(), p.next.raw()], 0);
    let mut buffers = FxHashMap::default();
    for (a, b) in p.pairs {
        let [input, output] = [a, b].map(|ptr| {
            before(
                f,
                begin,
                Opcode::Phi,
                TypeId::PTR,
                &[check.raw(), ptr.raw()],
                0,
            )
        });
        add_edge(f, input, done, output);
        add_edge(f, output, done, input);
        buffers.insert(a, input);
        buffers.insert(b, output);
    }
    let mut remap = FxHashMap::default();
    for (orig, base, bytes) in p.streams {
        let delta = insert_const_int_before(f, guard, I, bytes);
        let ptr = before(
            f,
            begin,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[buffers[&base].raw(), delta.raw()],
            0,
        );
        remap.insert(orig.raw(), ptr);
    }
    let mut k = |x| insert_const_int_before(f, guard, I, x);
    let (zero, stride, width, pitch, stop) = (
        k(0),
        k(16),
        k(p.rows.width * 8),
        k(p.rows.pitch * 8),
        k(p.rows.pitch * p.rows.height * 8),
    );
    let start = before(f, iter, Opcode::Phi, I, &[step.raw(), zero.raw()], 0);
    let limit = before(f, iter, Opcode::Add, I, &[start.raw(), width.raw()], 0);
    let col = before(f, more, Opcode::Phi, I, &[row.raw(), start.raw()], 0);
    body(f, &p.grid, guard, more, col, 1, &remap, V);
    let mut backedge = |from, pos, iv: ValueId, delta: ValueId, to: ValueId, t| {
        let next = before(f, pos, Opcode::Add, t, &[iv.raw(), delta.raw()], 0);
        add_edge(f, iv, from, next);
        let cont = before(
            f,
            pos,
            Opcode::ICmp,
            TypeId::I1,
            &[next.raw(), to.raw()],
            ICmpPred::Ult as u16,
        );
        set_cond(f, pos, cont);
        f.branch_weights.push((from, 16, 1));
    };
    backedge(inner, more, col, stride, limit, I);
    backedge(tail, advance, start, pitch, stop, I);
    backedge(done, repeat, current, one, end, ty);
    add_edge(f, p.iv, done, end);
}

pub(in super::super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> bool {
    for lp in &loops.loops {
        if lp.depth >= 3
            && lp.children.is_empty()
            && tiers.tier(lp.header) == crate::Tier::Hot
            && !f.blocks[lp.header.index()].cold
            && allow_loop_expansion(cfg.level, crate::Tier::Hot, 256, 960)
            && let Some(plan) = analyze_sweep(f, g, loops, lp)
        {
            emit_sweep(f, plan);
            return true;
        }
    }
    sweep_single::run(f, module, g, loops, tiers, cfg)
}

#[cfg(test)]
#[path = "sweep_tests.rs"]
mod tests;
