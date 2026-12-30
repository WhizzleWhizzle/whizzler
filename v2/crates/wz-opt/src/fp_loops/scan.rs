//! Short-circuit scans and conditional memory updates.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::replace_terminator_target;
use Opcode::*;
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;

// A conditional update of two parallel arrays often immediately reloads
// the first field. Both stores are 8-byte aligned, so they are identical
// or disjoint. Compare the bases to account for aliasing at the same index.
pub(super) fn forward(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    for &join in &lp.blocks {
        let &[a, b] = g.preds(join) else { continue };
        let reload = f.blocks[join.index()].first_inst;
        if f.insts[reload.index()].op != Load {
            continue;
        }
        for (take, skip) in [(a, b), (b, a)] {
            if update(f, g, reload, take, skip).is_some() {
                return Some(());
            }
        }
    }
    None
}

fn update(
    f: &mut Function,
    g: &CfgInfo,
    reload: InstId,
    take: BlockId,
    skip: BlockId,
) -> Option<()> {
    let &[head] = g.preds(take) else { return None };
    let join = f.inst_links[reload.index()].block;
    if g.preds(skip) != [head]
        || f.block_insts(skip).count() != 1
        || [join, head, take, skip]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || f.insts[f.blocks[skip.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let term = f.blocks[head.index()].last_inst;
    let test = f.inst_links[term.index()].prev;
    if !test.is_valid() || f.insts[term.index()].op != Branch || f.insts[test.index()].op != ICmp {
        return None;
    }
    let prev = f.inst_links[test.index()].prev;
    if !prev.is_valid() {
        return None;
    }
    let old = f.insts[prev.index()];
    let new = f.insts[reload.index()];
    let &[addr, 8] = f.inst_raw_operands(&new) else {
        return None;
    };
    if old.op != Load
        || [old, new]
            .iter()
            .any(|i| i.aux != 0 || i.flags != InstFlags::NONE || f.value_type(i.result) != Some(I))
        || f.inst_raw_operands(&old) != [addr, 8]
    {
        return None;
    }
    let mut ops = f.block_insts(take);
    let [first, offset, second, jump] =
        std::array::from_fn(|_| ops.next().map(|id| f.insts[id.index()]));
    if ops.next().is_some() || jump?.op != Jump || offset?.op != PtrOffset {
        return None;
    }

    let (a, b) = (first?, second?);
    if [a, b]
        .iter()
        .any(|i| i.op != Store || i.aux != 0 || i.flags != InstFlags::NONE)
    {
        return None;
    }
    let &[p, x, 8] = f.inst_raw_operands(&a) else {
        return None;
    };
    let &[q, y, 8] = f.inst_raw_operands(&b) else {
        return None;
    };
    let (left, index) = binary_args(f, ValueId::new(p), PtrOffset)?;
    let (right, j) = binary_args(f, ValueId::new(q), PtrOffset)?;
    if p != addr
        || index != j
        || [x, y]
            .iter()
            .any(|&v| f.value_type(ValueId::new(v)) != Some(I))
    {
        return None;
    }
    let end = f.blocks[take.index()].last_inst;
    // Ignore top-byte tags when comparing AArch64 addresses.
    let l = before(f, end, PtrToInt, I, &[left.raw()], 0);
    let r = before(f, end, PtrToInt, I, &[right.raw()], 0);
    let diff = before(f, end, Xor, I, &[l.raw(), r.raw()], 0);
    let mask = crate::passes::util::insert_const_int_before(f, end, I, (1 << 56) - 1);
    let low = before(f, end, And, I, &[diff.raw(), mask.raw()], 0);
    let zero = crate::passes::util::insert_const_int_before(f, end, I, 0);
    let same = before(
        f,
        end,
        ICmp,
        TypeId::I1,
        &[low.raw(), zero.raw()],
        ICmpPred::Eq as u16,
    );
    let value = before(f, end, Select, I, &[same.raw(), y, x], 0);
    let args = f.push_operands(&[take.raw(), value.raw(), skip.raw(), old.result.raw()]);
    let i = &mut f.insts[reload.index()];
    i.op = Phi;
    (i.ops_start, i.ops_len) = args;
    Some(())
}

// Reuse a successful checked lookup when a scan distinguishes its two
// exits with another equality test. A hit implies both i != end and an
// in-bounds index. Preserve the full checked lookup on the other edge,
// where an oversized initial cursor could still take the error path.
pub(super) fn reuse_hit(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::{batch_replace_uses, split_block_before, value_use_counts};
    if lp.blocks.len() != 4 {
        return None;
    }
    let h = lp.header;
    let (iv, end, bounds, exit) = branch(f, h, ICmpPred::Slt)?;
    let (idx, limit, probe, bad) = branch(f, bounds, ICmpPred::Ult)?;
    let (v, _, back, hit) = branch(f, probe, ICmpPred::Eq)?;
    let &[join] = g.succs(hit) else { return None };
    let (a, b, _, check) = branch(f, join, ICmpPred::Eq)?;
    let (other, len, read, fail) = branch(f, check, ICmpPred::Ult)?;
    if (a, b) != (iv, end)
        || len != limit
        || !lp.blocks.contains(&back)
        || [exit, bad, hit, join, check, read, fail]
            .iter()
            .any(|b| lp.blocks.contains(b))
        || [h, bounds, probe, hit, join, check, read]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !lp.blocks.contains(&bounds)
        || !lp.blocks.contains(&probe)
        || g.preds(exit) != [h]
        || g.succs(exit) != [join]
        || f.block_insts(exit).count() != 1
        || f.insts[f.blocks[exit.index()].last_inst.index()].op != Jump
        || g.preds(bounds) != [h]
        || g.preds(probe) != [bounds]
        || g.preds(hit) != [probe]
        || g.preds(check) != [join]
        || g.preds(read) != [check]
        || g.preds(join).len() != 2
        || f.block_insts(hit).count() != 1
        || f.insts[f.blocks[hit.index()].last_inst.index()].op != Jump
        || f.block_insts(join).count() != 2
        || f.block_insts(check).count() != 3
        || binary_args(f, idx, Add)? != binary_args(f, other, Add)?
        || f.inst_links[f.value_meta(idx)?.def as usize].block != bounds
    {
        return None;
    }
    if [hit, join, check, read]
        .iter()
        .any(|b| f.blocks[b.index()].cold)
    {
        return None;
    }
    let mut it = f.block_insts(read);
    let [shift, ptr, load, next] = [it.next()?, it.next()?, it.next()?, it.next()?];
    let op = def(f, v)?;
    let &[p, 8] = f.inst_raw_operands(&op) else {
        return None;
    };
    let p = ValueId::new(p);
    let (base, offset) = binary_args(f, p, PtrOffset)?;
    let (index, scale) = binary_args(f, offset, Shl)?;
    let [q, u, z] = [shift, ptr, load].map(|id| f.insts[id.index()].result);
    if index != idx
        || op.op != Load
        || op.aux != 0
        || op.flags != InstFlags::NONE
        || f.inst_links[f.value_meta(v)?.def as usize].block != probe
        || f.inst_links[f.value_meta(other)?.def as usize].block != check
        || binary_args(f, q, Shl)? != (other, scale)
        || binary_args(f, u, PtrOffset)? != (base, q)
        || f.value_type(z)? != I
        || f.value_type(v)? != I
        || f.insts[load.index()].op != Load
        || f.insts[load.index()].aux != 0
        || f.insts[load.index()].flags != InstFlags::NONE
        || f.inst_raw_operands(&f.insts[load.index()]) != [u.raw(), 8]
    {
        return None;
    }
    let compare = f.inst_links[f.blocks[probe.index()].last_inst.index()].prev;
    if !compare.is_valid()
        || f.insts[compare.index()].op != ICmp
        || f.inst_links[compare.index()].prev.raw() != f.value_meta(v)?.def
    {
        return None;
    }
    let counts = value_use_counts(f);
    for bb in [join, check] {
        let term = f.blocks[bb.index()].last_inst;
        let cmp = f.insts[f.inst_links[term.index()].prev.index()];
        if cmp.op != ICmp
            || cmp.result.raw() != f.inst_raw_operands(&f.insts[term.index()])[0]
            || counts[cmp.result.index()] != 1
        {
            return None;
        }
    }
    if counts[q.index()] != 1 {
        return None;
    }
    // The duplicate index may also be used by the cold error path.
    // Move its wrapping addition to the common dominator.
    let (x, y) = binary_args(f, other, Add)?;
    for val in [x, y] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == bounds {
            return None;
        }
    }
    let term = f.blocks[h.index()].last_inst;
    let addr = before(f, term, Add, I, &[x.raw(), y.raw()], 0);
    let cont = split_block_before(f, read, next);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(read);
    fb.jump(cont);
    replace_terminator_target(f, hit, join, cont);
    let pointer = before(f, next, Phi, TypeId::PTR, &[], 0);
    let value = before(f, next, Phi, I, &[], 0);
    let mut map = FxHashMap::default();
    map.insert(other, addr);
    map.insert(idx, addr);
    map.insert(u, pointer);
    map.insert(z, value);
    // Keep the original pointer for the load on the slow path.
    batch_replace_uses(f, &map);
    let raw = f.push_operands(&[u.raw(), 8]);
    (
        f.insts[load.index()].ops_start,
        f.insts[load.index()].ops_len,
    ) = raw;
    for (phi, fast, slow) in [(pointer, p, u), (value, v, z)] {
        let args = f.push_operands(&[hit.raw(), fast.raw(), read.raw(), slow.raw()]);
        let i = &mut f.insts[f.values[phi.index()].def as usize];
        (i.ops_start, i.ops_len) = args;
    }
    Some(())
}

// After load forwarding, an in-place prefix sum has one stream and a
// scalar carry. Amortize the loop control and keep the last iteration
// scalar so that all externally used values still come from the original.
pub(super) fn rolling_sum(f: &mut Function, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::const_int_of;
    const WIDTH: u128 = 8;
    let h = lp.header;
    let pre = lp.preheader?;
    let (next, end, again, exit) = branch(f, h, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let phi = def(f, iv)?;
    if again != h
        || h == exit
        || phi.op != Phi
        || phi.ops_len != 4
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || f.blocks[h.index()].region.is_valid()
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || incoming(f, phi, h)? != next
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let first = incoming(f, phi, pre)?;
    let (lo, 64) = const_int_of(f, first)? else {
        return None;
    };
    let (hi, 64) = const_int_of(f, end)? else {
        return None;
    };
    if hi > 1 << 30 || lo + 64 > hi {
        return None;
    }
    let mut state = None;
    let mut read = None;
    let mut write = None;
    for id in f.block_insts(h) {
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        match op.op {
            Phi if op.result == iv => (),
            Phi if state.is_none() && op.ops_len == 4 && f.value_type(op.result)? == I => {
                state = Some(op)
            }
            Load if read.is_none() && op.aux == 0 && f.value_type(op.result)? == I => {
                read = Some(op)
            }
            Store if write.is_none() && op.aux == 0 && read.is_some() => write = Some(op),
            Add | Sub | Shl | PtrOffset | ICmp | Branch => (),
            _ => return None,
        }
    }
    let (state, read) = (state?, read?);
    let seed = incoming(f, state, pre)?;
    let sum = incoming(f, state, h)?;
    let &[p, 8] = f.inst_raw_operands(&read) else {
        return None;
    };
    let (base, index) = array_index_8(f, ValueId::new(p))?;
    let m = f.value_meta(base)?;
    let (x, y) = binary_args(f, sum, Add)?;
    if (!m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == h)
        || index != iv
        || f.inst_raw_operands(&write?) != [p, sum.raw(), 8]
        || ![(x, y), (y, x)].contains(&(read.result, state.result))
    {
        return None;
    }
    let group = f.create_block();
    replace_terminator_target(f, pre, h, group);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(group);
    let (idx, start) = b.phi(I, &[(pre, first)]);
    let (acc, mut carry) = b.phi(I, &[(pre, seed)]);
    let scale = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, start, scale);
    let row = b.ptr_offset(base, bytes);
    for t in 0..WIDTH {
        let offset = b.const_int(I, t * 8);
        let dst = b.ptr_offset(row, offset);
        let value = b.load(dst, I, 8);
        carry = b.add(carry, value);
        b.store(dst, carry, 8);
    }
    let stride = b.const_int(I, WIDTH);
    let bound = b.const_int(I, hi - WIDTH);
    let pos = b.add(start, stride);
    b.add_phi_incoming(idx, group, pos);
    b.add_phi_incoming(acc, group, carry);
    let more = b.icmp(ICmpPred::Ult, pos, bound);
    b.branch(more, group, h);
    for (v, new, old) in [(iv, pos, next), (state.result, carry, sum)] {
        let raw = f.push_operands(&[group.raw(), new.raw(), h.raw(), old.raw()]);
        let op = &mut f.insts[f.values[v.index()].def as usize];
        (op.ops_start, op.ops_len) = raw;
    }
    Some(())
}

/// Conservative lower bound on statically known dereferenceable bytes from `ptr`,
/// tracing through `Phi`s, zero-offset `PtrOffset`, stack slots, and known allocator calls.
fn is_null_ptr(f: &Function, v: ValueId) -> bool {
    def(f, v).is_some_and(|i| {
        i.op == ConstZero
            || (i.op == ConstInt && crate::passes::util::const_int_of(f, v).is_some_and(|(k, _)| k == 0))
    })
}

fn matches_ptr_val(f: &Function, x: ValueId, ptr: ValueId) -> bool {
    if x == ptr {
        return true;
    }
    def(f, x).is_some_and(|i| {
        matches!(i.op, PtrToInt | Bitcast)
            && f.inst_raw_operands(&i).first() == Some(&ptr.raw())
    })
}

fn cond_implies_nonnull(f: &Function, cond: ValueId, ptr: ValueId, truth: bool, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(i) = def(f, cond) else {
        return false;
    };
    let ops = f.inst_raw_operands(&i);
    match i.op {
        ICmp if ops.len() >= 2 => {
            let Some(pred) = ICmpPred::from_u16(i.aux) else {
                return false;
            };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let want_ne = truth;
            let ptr_is_a = matches_ptr_val(f, a, ptr) && is_null_ptr(f, b);
            let ptr_is_b = !ptr_is_a && matches_ptr_val(f, b, ptr) && is_null_ptr(f, a);
            if !ptr_is_a && !ptr_is_b {
                return false;
            }
            if want_ne {
                matches!(pred, ICmpPred::Ne)
                    || (pred == ICmpPred::Ugt && ptr_is_a)
                    || (pred == ICmpPred::Ult && ptr_is_b)
            } else {
                matches!(pred, ICmpPred::Eq)
            }
        }
        And if truth && ops.len() >= 2 => {
            cond_implies_nonnull(f, ValueId::new(ops[0]), ptr, true, depth - 1)
                || cond_implies_nonnull(f, ValueId::new(ops[1]), ptr, true, depth - 1)
        }
        Or if !truth && ops.len() >= 2 => {
            cond_implies_nonnull(f, ValueId::new(ops[0]), ptr, false, depth - 1)
                || cond_implies_nonnull(f, ValueId::new(ops[1]), ptr, false, depth - 1)
        }
        Not if !ops.is_empty() => {
            cond_implies_nonnull(f, ValueId::new(ops[0]), ptr, !truth, depth - 1)
        }
        _ => false,
    }
}

fn edge_checks_nonnull(f: &Function, g: &CfgInfo, mut pred: BlockId, mut target: BlockId, ptr: ValueId) -> bool {
    for _ in 0..4 {
        let last = f.blocks[pred.index()].last_inst;
        if last.is_valid() {
            let term = f.insts[last.index()];
            if term.op == Branch {
                let ops = f.inst_raw_operands(&term);
                if ops.len() >= 3 && ops[1] != ops[2] {
                    let c = ValueId::new(ops[0]);
                    if BlockId::new(ops[1]) == target && cond_implies_nonnull(f, c, ptr, true, 4) {
                        return true;
                    }
                    if BlockId::new(ops[2]) == target && cond_implies_nonnull(f, c, ptr, false, 4) {
                        return true;
                    }
                }
            }
        }
        let preds = g.preds(pred);
        if preds.len() != 1 || preds[0] == pred {
            break;
        }
        target = pred;
        pred = preds[0];
    }
    false
}

fn proven_readable_bytes_rec(
    f: &Function,
    module: Option<&Module>,
    g: &CfgInfo,
    ptr: ValueId,
    depth: u8,
    allow_null: bool,
    visited: &mut FxHashSet<ValueId>,
) -> u64 {
    use crate::passes::util::const_int_of;
    if depth == 0 {
        return 0;
    }
    let Some(m) = f.value_meta(ptr) else {
        return 0;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        let pidx = m.def as usize;
        return f
            .param_deref
            .iter()
            .find(|&&(i, _, _)| i as usize == pidx)
            .map_or(0, |&(_, bytes, _)| u64::from(bytes));
    }
    let inst = f.insts[m.def as usize];
    let ops = f.inst_raw_operands(&inst);
    match inst.op {
        AddrOfSlot => ops
            .first()
            .and_then(|&s| f.slots.get(s as usize))
            .map_or(0, |s| u64::from(s.size)),
        PtrOffset if ops.len() >= 2 => {
            if const_int_of(f, ValueId::new(ops[1])).is_some_and(|(v, _)| v == 0) {
                proven_readable_bytes_rec(
                    f,
                    module,
                    g,
                    ValueId::new(ops[0]),
                    depth - 1,
                    allow_null,
                    visited,
                )
            } else {
                0
            }
        }
        Bitcast if !ops.is_empty() => proven_readable_bytes_rec(
            f,
            module,
            g,
            ValueId::new(ops[0]),
            depth - 1,
            allow_null,
            visited,
        ),
        Phi if ops.len() >= 2 => {
            if !visited.insert(ptr) {
                return u64::MAX;
            }
            let phi_bb = f.inst_links[m.def as usize].block;
            let mut min_b = u64::MAX;
            for pair in ops.as_chunks::<2>().0 {
                let pred_bb = BlockId::new(pair[0]);
                let inc_v = ValueId::new(pair[1]);
                if allow_null && is_null_ptr(f, inc_v) {
                    continue;
                }
                if visited.contains(&inc_v) {
                    continue;
                }
                let child_allow_null =
                    allow_null || edge_checks_nonnull(f, g, pred_bb, phi_bb, inc_v);
                let b = proven_readable_bytes_rec(
                    f,
                    module,
                    g,
                    inc_v,
                    depth - 1,
                    child_allow_null,
                    visited,
                );
                if b == 0 {
                    visited.remove(&ptr);
                    return 0;
                }
                min_b = min_b.min(b);
            }
            visited.remove(&ptr);
            min_b
        }
        Call => {
            let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                return 0;
            };
            let wz_ir::CallTarget::Direct(fid) = cd.target else {
                return 0;
            };
            let kind = module.and_then(|md| crate::analysis::alias::classify_callee_allocator(md, fid));
            if matches!(
                kind,
                Some(
                    crate::analysis::alias::AllocatorKind::Alloc
                        | crate::analysis::alias::AllocatorKind::AllocZeroed
                )
            ) && !ops.is_empty()
                && let Some((sz, 64)) = const_int_of(f, ValueId::new(ops[0]))
            {
                u64::try_from(sz).unwrap_or(0)
            } else {
                0
            }
        }
        _ => 0,
    }
}

pub(super) fn proven_readable_bytes(f: &Function, module: Option<&Module>, g: &CfgInfo, ptr: ValueId) -> u64 {
    let mut visited = FxHashSet::default();
    let b = proven_readable_bytes_rec(f, module, g, ptr, 10, false, &mut visited);
    if b == u64::MAX { 0 } else { b }
}

/// Vectorizes a 2-block bounded `i64` early-exit scan (`while a[j] < target { j += 1; }`)
/// on x86-64 using a 4-wide `V256_I64` (`vmovdqu` + `vpcmpgtq`/`vpcmpeqq` + `vmovmskpd`)
/// fast-skip loop that drops straight into the original scalar loop `h` on any match or
/// tail (`j >= N - 4`), preserving exact exit values, pointers, and out-of-bounds panic paths.
pub(super) fn first_match(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    use crate::passes::util::const_int_of;
    if arch != wz_target::Arch::X86_64 || lp.blocks.len() != 2 || !lp.children.is_empty() {
        return None;
    }
    let h = lp.header;
    let pre = lp.preheader?;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if latch == h
        || g.preds(h).len() != 2
        || g.preds(latch) != [h]
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || [pre, h, latch]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    // Latch must be: `next = add(iv, 1); ok = icmp.ult(next, n); br ok, h, panic`.
    let (next, n_val, again, fail) = branch(f, latch, ICmpPred::Ult)?;
    if again != h || lp.blocks.contains(&fail) {
        return None;
    }
    let (iv, one) = binary_args(f, next, Add)?;
    if const_int_of(f, one)? != (1, 64) {
        return None;
    }
    let (n, 64) = const_int_of(f, n_val)? else {
        return None;
    };
    if !(16..=1 << 28).contains(&n) {
        return None;
    }
    // Latch must have only `add`, `icmp`, `br`.
    if f.block_insts(latch).count() != 3 {
        return None;
    }
    // Header must have only: `iv = phi [pre: init], [latch: next]`, `shl`, `ptr_offset`, `load`, `icmp`, `br`.
    let iv_phi = def(f, iv)?;
    if iv_phi.op != Phi
        || iv_phi.ops_len != 4
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || incoming(f, iv_phi, latch)? != next
    {
        return None;
    }
    let init = incoming(f, iv_phi, pre)?;
    let h_insts: Vec<_> = f.block_insts(h).map(|id| f.insts[id.index()]).collect();
    let [p_inst, s_inst, ptr_inst, ld_inst, cmp_inst, br_inst] = h_insts.as_slice() else {
        return None;
    };
    if h_insts.iter().any(|i| i.flags != InstFlags::NONE)
        || p_inst.result != iv
        || ld_inst.op != Load
        || ld_inst.aux != 0
        || f.value_type(ld_inst.result) != Some(I)
        || cmp_inst.op != ICmp
        || br_inst.op != Branch
    {
        return None;
    }
    let &[br_c, br_t, br_f] = f.inst_raw_operands(br_inst) else {
        return None;
    };
    if br_c != cmp_inst.result.raw() {
        return None;
    }
    let (cont_on_true, exit_bb) = if BlockId::new(br_t) == latch && !lp.blocks.contains(&BlockId::new(br_f)) {
        (true, BlockId::new(br_f))
    } else if BlockId::new(br_f) == latch && !lp.blocks.contains(&BlockId::new(br_t)) {
        (false, BlockId::new(br_t))
    } else {
        return None;
    };
    if exit_bb == h || exit_bb == latch {
        return None;
    }
    let &[ld_ptr, 8] = f.inst_raw_operands(ld_inst) else {
        return None;
    };
    if ld_ptr != ptr_inst.result.raw() {
        return None;
    }
    let (base, idx) = array_index_8(f, ptr_inst.result)?;
    if idx != iv || s_inst.op != Shl {
        return None;
    }
    let &[ca, cb] = f.inst_raw_operands(cmp_inst) else {
        return None;
    };
    let raw_pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let (target, mut cont_pred) = if ca == ld_inst.result.raw() {
        (ValueId::new(cb), raw_pred)
    } else if cb == ld_inst.result.raw() {
        let swapped = match raw_pred {
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            other => other,
        };
        (ValueId::new(ca), swapped)
    } else {
        return None;
    };
    if !cont_on_true {
        cont_pred = match cont_pred {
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
        };
    }
    // Select a single-instruction AVX2 `V256_I64` comparison (`vpcmpgtq` or `vpcmpeqq`):
    // `(vec_pred, lhs_is_vec, want_mask)` where all 4 lanes continue iff `movemask == want_mask`.
    let (vec_pred, lhs_is_vec, want_mask): (ICmpPred, bool, u128) = match cont_pred {
        ICmpPred::Slt => (ICmpPred::Sgt, false, 0xF), // target > a[j]
        ICmpPred::Sgt => (ICmpPred::Sgt, true, 0xF),  // a[j] > target
        ICmpPred::Sge => (ICmpPred::Sgt, false, 0x0), // !(target > a[j])
        ICmpPred::Sle => (ICmpPred::Sgt, true, 0x0),  // !(a[j] > target)
        ICmpPred::Eq => (ICmpPred::Eq, true, 0xF),    // a[j] == target
        ICmpPred::Ne => (ICmpPred::Eq, true, 0x0),    // !(a[j] == target)
        _ => return None,
    };
    let invariant = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !invariant(base) || !invariant(target) || f.value_type(target) != Some(I) {
        return None;
    }
    // Memory safety: prove at least `n * 8` readable bytes from `base` so loading 8 elements
    // at any `j < n - 8` (`j + 7 < n`) cannot fault even if an earlier lane matches.
    let needed_bytes = u64::try_from(n).ok()?.checked_mul(8)?;
    if proven_readable_bytes(f, module, g, base) < needed_bytes {
        return None;
    }

    let [vguard, vloop, vstep, vhit, vjoin] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, vguard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(vguard);
    let limit = b.const_int(I, n - 8);
    let can_vec = b.icmp(ICmpPred::Ult, init, limit);
    let splat = b.vec_splat(target, TypeId::V256_I64);
    let three = b.const_int(I, 3);
    let thirty_two = b.const_int(I, 32);
    let eight = b.const_int(I, 8);
    let want = b.const_int(TypeId::I32, want_mask);
    b.branch(can_vec, vloop, vjoin);

    // 8-element (`2 x V256_I64`, one 64B cache line) scan per iteration: combine both
    // predicate vectors (`And` for `want == 0xF`, `Or` for `want == 0x0`) into one `movemask`.
    b.switch_to_block(vloop);
    let (vpos_phi, vpos) = b.phi(I, &[(vguard, init)]);
    let off = b.binop(Shl, InstFlags::NONE, vpos, three);
    let ptr0 = b.ptr_offset(base, off);
    let ptr1 = b.ptr_offset(ptr0, thirty_two);
    let chunk0 = b.load(ptr0, TypeId::V256_I64, 8);
    let chunk1 = b.load(ptr1, TypeId::V256_I64, 8);
    let (va0, vb0, va1, vb1) = if lhs_is_vec {
        (chunk0, splat, chunk1, splat)
    } else {
        (splat, chunk0, splat, chunk1)
    };
    let cmp0 = b.icmp(vec_pred, va0, vb0);
    let cmp1 = b.icmp(vec_pred, va1, vb1);
    let comb_op = if want_mask == 0xF { And } else { Or };
    let comb = b.binop(comb_op, InstFlags::NONE, cmp0, cmp1);
    let mask = b.vec_movemask(comb, TypeId::I32);
    let all_cont = b.icmp(ICmpPred::Eq, mask, want);
    b.branch(all_cont, vstep, vhit);

    b.switch_to_block(vstep);
    let vnext = b.add(vpos, eight);
    b.add_phi_incoming(vpos_phi, vstep, vnext);
    let more = b.icmp(ICmpPred::Ult, vnext, limit);
    b.branch(more, vloop, vjoin);

    // Compute exact first matching lane in `0..=7` via `ctz(m0 | (m1 << 4))` so scalar `h`
    // exits immediately on its first load without re-scanning or mispredicting lanes `0..k`.
    b.switch_to_block(vhit);
    let m0 = b.vec_movemask(cmp0, TypeId::I32);
    let m1 = b.vec_movemask(cmp1, TypeId::I32);
    let (e0, e1) = if want_mask == 0xF {
        (
            b.binop(Xor, InstFlags::NONE, m0, want),
            b.binop(Xor, InstFlags::NONE, m1, want),
        )
    } else {
        (m0, m1)
    };
    let four32 = b.const_int(TypeId::I32, 4);
    let e1_hi = b.binop(Shl, InstFlags::NONE, e1, four32);
    let m8 = b.binop(Or, InstFlags::NONE, e0, e1_hi);
    let lane32 = b.unop(Ctz, InstFlags::NONE, m8);
    let lane64 = b.cast(ZExt, lane32, I);
    let hit_pos = b.add(vpos, lane64);
    b.jump(vjoin);

    b.switch_to_block(vjoin);
    let (_, resume_j) = b.phi(I, &[(vguard, init), (vstep, vnext), (vhit, hit_pos)]);
    b.jump(h);

    let iv_def = f.values[iv.index()].def as usize;
    let raw = f.push_operands(&[vjoin.raw(), resume_j.raw(), latch.raw(), next.raw()]);
    (f.insts[iv_def].ops_start, f.insts[iv_def].ops_len) = raw;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{DomTree, LoopForest};
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn first_match_vectorizes_bounded_scan_with_exact_parity_and_panic_boundary() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "find_ge",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, hdr, latch, found, oob] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(32 * 8, 8);
            let base = b.addr_of_slot(slot);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let n = b.const_int(I, 32);
            let neg1 = b.const_int(I, u64::MAX as u128);
            for k in 0..32u64 {
                let off = b.const_int(I, u128::from(k * 8));
                let p = b.ptr_offset(base, off);
                let v = b.const_int(I, u128::from(k * 3));
                b.store(p, v, 8);
            }
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_phi, iv) = b.phi(I, &[(entry, b.param(0))]);
            let sh = b.binop(Shl, InstFlags::NONE, iv, three);
            let ptr = b.ptr_offset(base, sh);
            let val = b.load(ptr, I, 8);
            let lt = b.icmp(ICmpPred::Slt, val, b.param(1));
            b.branch(lt, latch, found);

            b.switch_to_block(latch);
            let next = b.add(iv, one);
            b.add_phi_incoming(iv_phi, latch, next);
            let ok = b.icmp(ICmpPred::Ult, next, n);
            b.branch(ok, hdr, oob);

            b.switch_to_block(found);
            b.ret(&[iv]);

            b.switch_to_block(oob);
            b.ret(&[neg1]);
            b.finish();
        }
        let before = mb.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        assert!(first_match(f, None, &cfg, &loops.loops[0], wz_target::Arch::X86_64).is_some());
        f.recompute_cfg();
        verify_module(&after).unwrap();

        for start in [0i64, 1, 3, 27, 28, 31] {
            for thresh in [-5i64, 0, 1, 9, 12, 13, 84, 93, 94, 200] {
                let args = [InterpValue::i64(start), InterpValue::i64(thresh)];
                diff_check_module(&before, &after, fid, &args, InterpConfig::default()).unwrap();
            }
        }
    }

    #[test]
    fn proven_readable_bytes_handles_guarded_reuse_phi_and_rejects_unguarded_null() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            wz_ir::Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let f_ok = mb.declare_function("reused_ok", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let ok_base;
        {
            let mut b = mb.build_function(f_ok);
            let [entry, outer, alloc_bb, merge, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let null_p = b.const_zero(TypeId::PTR);
            let zero = b.const_int(I, 0);
            let sz = b.const_int(I, 256);
            let al = b.const_int(I, 8);
            b.jump(outer);

            b.switch_to_block(outer);
            let (cp_phi, cp) = b.phi(TypeId::PTR, &[(entry, null_p)]);
            let cp_i = b.cast(PtrToInt, cp, I);
            let nonnull = b.icmp(ICmpPred::Ne, cp_i, zero);
            let extra = b.icmp(ICmpPred::Ne, b.param(0), zero);
            let reuse = b.binop(And, InstFlags::NONE, nonnull, extra);
            b.branch(reuse, merge, alloc_bb);

            b.switch_to_block(alloc_bb);
            let fresh = b.call(alloc_fn, &[sz, al], TypeId::PTR, None, None).unwrap();
            b.jump(merge);

            b.switch_to_block(merge);
            let (_, base) = b.phi(TypeId::PTR, &[(outer, cp), (alloc_bb, fresh)]);
            ok_base = base;
            b.add_phi_incoming(cp_phi, merge, base);
            b.branch(extra, outer, exit);

            b.switch_to_block(exit);
            b.ret(&[zero]);
            b.finish();
        }
        let f_bad = mb.declare_function("unguarded_null", vec![TypeId::I1], vec![TypeId::I64], CallingConv::C);
        let bad_base;
        {
            let mut b = mb.build_function(f_bad);
            let [entry, alloc_bb, merge] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let null_p = b.const_zero(TypeId::PTR);
            let zero = b.const_int(I, 0);
            let sz = b.const_int(I, 256);
            let al = b.const_int(I, 8);
            b.branch(b.param(0), merge, alloc_bb);

            b.switch_to_block(alloc_bb);
            let fresh = b.call(alloc_fn, &[sz, al], TypeId::PTR, None, None).unwrap();
            b.jump(merge);

            b.switch_to_block(merge);
            let (_, base) = b.phi(TypeId::PTR, &[(entry, null_p), (alloc_bb, fresh)]);
            bad_base = base;
            b.ret(&[zero]);
            b.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let ok_f = m.defined_func(f_ok).unwrap();
        let ok_cfg = CfgInfo::compute(ok_f);
        assert_eq!(proven_readable_bytes(ok_f, Some(&m), &ok_cfg, ok_base), 256);
        let bad_f = m.defined_func(f_bad).unwrap();
        let bad_cfg = CfgInfo::compute(bad_f);
        assert_eq!(proven_readable_bytes(bad_f, Some(&m), &bad_cfg, bad_base), 0);
    }
}
