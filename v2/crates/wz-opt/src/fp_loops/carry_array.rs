//! Forward the previous element of a unit-stride recurrence through a phi.
//! All stores remain visible. Two output streams need an alias guard, since
//! writing either stream might otherwise invalidate the other carry.
use super::*;
use crate::passes::small_unroll::clone_inst_into;
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, rename_phi_pred, replace_terminator_target,
};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;

fn index(f: &Function, ptr: u32, h: BlockId) -> Option<(ValueId, ValueId)> {
    let (base, idx) = array_index_8(f, ValueId::new(ptr))?;
    let m = f.value_meta(base)?;
    (m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h)
        .then_some((base, idx))
}

struct Carry {
    base: ValueId,
    row_offset: Option<ValueId>,
    load: InstId,
    stored: ValueId,
    ty: TypeId,
}

fn is_inv_in_header(f: &Function, v: ValueId, h: BlockId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
    })
}

/// Decomposes an index `idx` into `(row_offset, iv_with_optional_step)`:
/// - `idx == iv` -> `(None, 0)`
/// - `idx == iv + inv` (or `inv + iv`) -> `(Some(inv), 0)`
/// - `idx == p - 1` or `p + (-1)` where `p` is `iv` or `iv + inv` -> `(row_offset, -1)`
/// - `idx == p + 1` where `p` is `iv` or `iv + inv` -> `(row_offset, +1)`
fn decompose_row_iv(f: &Function, idx: ValueId, iv: ValueId, h: BlockId) -> Option<(Option<ValueId>, i8)> {
    use Opcode::*;
    if idx == iv {
        return Some((None, 0));
    }
    let ins = def(f, idx)?;
    if ins.flags != InstFlags::NONE {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&ins) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    match ins.op {
        Add => {
            // Check constant ±1 offset FIRST so `Add(iv, 1)` / `Add(iv, -1)` isn't misclassified
            // as an invariant `row_offset` with delta 0.
            for (base_idx, c_val) in [(a, b), (b, a)] {
                if let Some((c, 64)) = const_int_of(f, c_val) {
                    let delta = if c == 1 {
                        1i8
                    } else if c as u64 == u64::MAX {
                        -1i8
                    } else {
                        continue;
                    };
                    if let Some((row, 0)) = decompose_row_iv(f, base_idx, iv, h) {
                        return Some((row, delta));
                    }
                }
            }
            if a == iv && is_inv_in_header(f, b, h) {
                return Some((Some(b), 0));
            }
            if b == iv && is_inv_in_header(f, a, h) {
                return Some((Some(a), 0));
            }
            None
        }
        Sub => {
            if const_int_of(f, b) == Some((1, 64))
                && let Some((row, 0)) = decompose_row_iv(f, a, iv, h)
            {
                return Some((row, -1));
            }
            None
        }
        _ => None,
    }
}

pub(super) fn run(
    f: &mut Function,
    loops: &crate::analysis::LoopForest,
    tiers: &crate::analysis::ColdTierMap,
    cfg: &OptPipelineConfig,
) -> bool {
    let mut escapes = None;
    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    for lp in &loops.loops {
        let tier = tiers.tier(lp.header);
        if lp.blocks.len() == 1
            && tier == crate::Tier::Hot
            && allow_loop_expansion(cfg.level, tier, 48, 128)
        {
            forward(f, lp, &mut escapes, &mut replacements, &mut dead);
        }
    }
    if dead.is_empty() {
        return false;
    }
    batch_replace_uses(f, &replacements);
    batch_unlink_insts_clean(f, &dead);
    true
}

fn forward(
    f: &mut Function,
    lp: &LoopInfo,
    escapes: &mut Option<Vec<bool>>,
    replacements: &mut FxHashMap<ValueId, ValueId>,
    dead: &mut Vec<InstId>,
) -> Option<()> {
    use Opcode::*;
    let pre = lp.preheader?;
    let h = lp.header;
    if lp.latches.as_slice() != [h]
        || f.blocks[h.index()].region.is_valid()
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let phi = f.insts[f.blocks[h.index()].first_inst.index()];
    let iv = phi.result;
    if phi.op != Phi || phi.ops_len != 4 || f.value_type(iv)? != I {
        return None;
    }
    let first = incoming(f, phi, pre)?;
    let next = incoming(f, phi, h)?;
    let step = def(f, next)?;
    let &[v, one] = f.inst_raw_operands(&step) else {
        return None;
    };
    if f.inst_links[f.value_meta(next)?.def as usize].block != h
        || v != iv.raw()
        || step.flags != InstFlags::NONE
        || const_int_of(f, ValueId::new(one))? != (1, 64)
    {
        return None;
    }
    let want_delta: i8 = match step.op {
        Add => -1,
        Sub => 1,
        _ => return None,
    };
    let reverse = if want_delta < 0 { Sub } else { Add };
    let term = f.insts[f.blocks[h.index()].last_inst.index()];
    let &[cond, back, end] = f.inst_raw_operands(&term) else {
        return None;
    };
    if term.op != Branch || back != h.raw() || end == back {
        return None;
    }
    let exit = BlockId::new(end);
    let mut reads = Vec::new();
    let mut carries = Vec::new();
    for (n, id) in f.block_insts(h).enumerate() {
        let ins = f.insts[id.index()];
        if n >= 48 || ins.flags != InstFlags::NONE {
            return None;
        }
        match ins.op {
            Phi if n == 0 => {}
            Add | Sub | Mul | Shl | PtrOffset | FMul | FAdd | FSub | FDiv | ICmp | Branch
            | ConstInt | ConstFloat | ConstZero => {}
            Load => {
                let &[p, 8] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let ty = f.value_type(ins.result)?;
                if !matches!(ty, F | I) || ins.aux != 0 {
                    return None;
                }
                if let Some((base, idx)) = index(f, p, h)
                    && let Some((row_offset, delta)) = decompose_row_iv(f, idx, iv, h)
                    && delta == want_delta
                {
                    reads.push((base, row_offset, id, ty));
                }
            }
            Store => {
                let &[p, v, 8] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let (base, idx) = index(f, p, h)?;
                let stored = ValueId::new(v);
                let ty = f.value_type(stored)?;
                let Some((row_offset, 0)) = decompose_row_iv(f, idx, iv, h) else {
                    return None;
                };
                if ins.aux != 0 || carries.len() >= 2 {
                    return None;
                }
                let &(_, _, load, _) = reads
                    .iter()
                    .find(|(b, ro, _, t)| *b == base && *ro == row_offset && *t == ty)?;
                carries.push(Carry {
                    base,
                    row_offset,
                    load,
                    stored,
                    ty,
                });
            }
            _ => return None,
        }
    }
    let pos = first_non_phi_inst(f, h)?;
    let entry = match carries.as_slice() {
        [_] => pre,
        [a, b]
            if a.base != b.base
                && a.row_offset.is_none()
                && b.row_offset.is_none()
                && !escapes.get_or_insert_with(|| live_out_blocks(f))[h.index()] =>
        {
            // A clobber can only come from the same index after the store
            // or the adjacent index before the next read. Check both
            // directions, including partially overlapping 8-byte elements.
            let [guard, init, slow, join] = std::array::from_fn(|_| f.create_block());
            replace_terminator_target(f, pre, h, guard);
            rename_phi_pred(f, h, pre, init);
            replace_terminator_target(f, h, exit, join);
            rename_phi_pred(f, exit, h, join);
            let mut builder = FunctionBuilder::new(f);
            builder.switch_to_block(guard);
            // Bias [-16, 15] to [0, 31] so one bit test detects
            // possible overlap, ignoring AArch64 pointer tags. This
            // also sends the safe -16 boundary to the scalar path.
            let left = builder.cast(PtrToInt, a.base, I);
            let right = builder.cast(PtrToInt, b.base, I);
            let gap = builder.sub(left, right);
            let bias = builder.const_int(I, 16);
            let biased = builder.add(gap, bias);
            let mask = builder.const_int(I, (1 << 56) - 32);
            let distance = builder.binop(And, InstFlags::NONE, biased, mask);
            let zero = builder.const_int(I, 0);
            let safe = builder.icmp(ICmpPred::Ne, distance, zero);
            builder.branch(safe, init, slow);
            builder.switch_to_block(init);
            builder.jump(h);
            builder.switch_to_block(join);
            builder.jump(exit);
            builder.switch_to_block(slow);
            let (counter, value) = builder.phi(I, &[(guard, first)]);
            let mut map = FxHashMap::default();
            map.insert(iv, value);
            let body: Vec<_> = f
                .block_insts(h)
                .skip(1)
                .map(|id| f.insts[id.index()])
                .take_while(|i| i.op != Branch)
                .collect();
            for i in body {
                clone_inst_into(f, slow, i, &mut map);
            }
            let mut builder = FunctionBuilder::new(f);
            builder.switch_to_block(slow);
            builder.add_phi_incoming(counter, slow, map[&next]);
            let c = ValueId::new(cond);
            builder.branch(map.get(&c).copied().unwrap_or(c), slow, join);
            init
        }
        _ => return None,
    };
    let end = f.blocks[entry.index()].last_inst;
    let initial = before(f, end, reverse, I, &[first.raw(), one], 0);
    let three = crate::passes::util::insert_const_int_before(f, end, I, 3);
    for c in carries {
        let idx0 = if let Some(row) = c.row_offset {
            before(f, end, Add, I, &[row.raw(), initial.raw()], 0)
        } else {
            initial
        };
        let offset = before(f, end, Shl, I, &[idx0.raw(), three.raw()], 0);
        let ptr = before(
            f,
            end,
            PtrOffset,
            TypeId::PTR,
            &[c.base.raw(), offset.raw()],
            0,
        );
        let start = before(f, end, Load, c.ty, &[ptr.raw(), 8], 0);
        let carried = before(
            f,
            pos,
            Phi,
            c.ty,
            &[entry.raw(), start.raw(), h.raw(), c.stored.raw()],
            0,
        );
        replacements.insert(f.insts[c.load.index()].result, carried);
        dead.push(c.load);
    }
    Some(())
}
