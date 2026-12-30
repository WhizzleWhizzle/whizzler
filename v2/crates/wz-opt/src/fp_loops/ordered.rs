//! Vectorize independent products feeding a left-to-right sum. Fold the
//! lanes in source order, so rounding is independent of the vector width.
use super::*;
use crate::analysis::{CfgInfo, ColdTierMap};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, insert_const_int_before, replace_terminator_target,
    value_use_counts,
};
use wz_ir::FunctionBuilder;
const F: TypeId = TypeId::F64;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_F64;

fn args(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(a), ValueId::new(b)))
}

// The index may include invariant offsets. The unique variable term
// must advance one element per iteration, with no narrowing casts.
// Returns `(base, invariant_addends)` so callers can hoist row offsets and guard wraparound.
fn consecutive_parts(
    f: &Function,
    h: BlockId,
    iv: ValueId,
    ptr: ValueId,
) -> Option<(ValueId, Vec<ValueId>)> {
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
        })
    };
    let (base, off) = args(f, ptr, Opcode::PtrOffset)?;
    let (mut i, bits) = args(f, off, Opcode::Shl)?;
    if !invariant(base) || const_int_of(f, bits)?.0 != 3 || f.value_type(i)? != I {
        return None;
    }
    let mut invs = Vec::new();
    for _ in 0..4 {
        if i == iv {
            return Some((base, invs));
        }
        let (a, b) = args(f, i, Opcode::Add)?;
        if invariant(b) {
            invs.push(b);
            i = a;
        } else if invariant(a) {
            invs.push(a);
            i = b;
        } else {
            return None;
        }
    }
    None
}

fn match_accum(f: &Function, total: ValueId, h: BlockId) -> Option<(Opcode, ValueId, ValueId, bool)> {
    let op = def(f, total)?;
    if op.flags != InstFlags::NONE || !matches!(op.op, Opcode::FAdd | Opcode::FSub) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&op) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let is_acc = |v: ValueId| {
        def(f, v).is_some_and(|p| {
            p.op == Opcode::Phi
                && p.ops_len == 4
                && incoming(f, p, h) == Some(total)
                && f.value_meta(v)
                    .is_some_and(|m| f.inst_links[m.def as usize].block == h)
                && f.value_type(v) == Some(F)
        })
    };
    if is_acc(a) && def(f, b)?.op == Opcode::FMul {
        Some((op.op, a, b, true))
    } else if op.op == Opcode::FAdd && is_acc(b) && def(f, a)?.op == Opcode::FMul {
        Some((op.op, b, a, false))
    } else {
        None
    }
}

pub(super) fn transform(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    tiers: &ColdTierMap,
    arch: wz_target::Arch,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    if transform_counted(f, lp, tiers, arch, counts).is_some() {
        return Some(());
    }
    transform_dynamic(f, g, lp, tiers, arch, counts)
}

fn transform_counted(
    f: &mut Function,
    lp: &LoopInfo,
    tiers: &ColdTierMap,
    arch: wz_target::Arch,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let s = series::counted(f, lp, tiers)?;
    let h = s.head;
    let trips = s.end - s.begin;
    if trips < 16 || !trips.is_multiple_of(8) {
        return None;
    }
    let inst = |v| Some(InstId::new(f.value_meta(v)?.def));
    let next = incoming(f, def(f, s.iv)?, h)?;
    let step = inst(next)?;
    let term = f.blocks[h.index()].last_inst;
    let cmp = f.inst_links[term.index()].prev;
    let sum = f.inst_links[cmp.index()].prev;
    if !sum.is_valid() || f.insts[cmp.index()].op != ICmp || f.inst_links[step.index()].block != h {
        return None;
    }
    let total = f.insts[sum.index()].result;
    let (acc_op, acc, product, acc_first) = match_accum(f, total, h)?;
    let mut dead = Vec::new();
    let mut values = FxHashSet::default();
    for (n, id) in f.block_insts(h).enumerate() {
        if n > 24 {
            return None;
        }
        if id == sum {
            break;
        }
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        let v = op.result;
        match op.op {
            Phi if v == s.iv || v == acc => continue,
            Shl | PtrOffset | Add => continue,
            Load if f.value_type(v)? == F => {
                let &[ptr, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                consecutive_parts(f, h, s.iv, ValueId::new(ptr))?;
            }
            FSub | FAdd | FMul if f.value_type(v)? == F => {
                if !f
                    .inst_raw_operands(&op)
                    .iter()
                    .all(|&x| values.contains(&ValueId::new(x)))
                {
                    return None;
                }
            }
            _ => return None,
        }
        values.insert(v);
        dead.push(id);
    }
    if !values.contains(&product) || dead.len() > 6 {
        return None;
    }
    // Only the final sum may escape the loop. No cloned address or
    // intermediate is allowed to have an observable scalar live-out.
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let mut local = FxHashMap::default();
    for id in f.block_insts(h) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| {
            *local.entry(v).or_insert(0u32) += 1
        });
    }
    if local.get(&next) != Some(&2)
        || f.block_insts(h).any(|id| {
            let v = f.insts[id.index()].result;
            v.is_valid() && v != total && uses[v.index()] != local.get(&v).copied().unwrap_or(0)
        })
    {
        return None;
    }
    let wide = arch == wz_target::Arch::X86_64;
    let vec_ty = if wide { TypeId::V256_F64 } else { V };
    let chunks: usize = if wide { 2 } else { 4 };
    let lanes: u8 = if wide { 4 } else { 2 };
    let vbytes: u128 = u128::from(lanes) * 8;
    let mut products = Vec::with_capacity(chunks);
    for pair in 0..chunks {
        let mut wide_map = FxHashMap::default();
        let offset = insert_const_int_before(f, sum, I, vbytes * pair as u128);
        for &id in &dead {
            let op = f.insts[id.index()];
            let raw = f.inst_raw_operands(&op);
            let (x, y) = (raw[0], raw[1]);
            let v = if op.op == Load {
                let ptr = if pair == 0 {
                    ValueId::new(x)
                } else {
                    before(f, sum, PtrOffset, TypeId::PTR, &[x, offset.raw()], 0)
                };
                before(f, sum, Load, vec_ty, &[ptr.raw(), 8], 0)
            } else {
                before(f, sum, op.op, vec_ty, &[wide_map[&x], wide_map[&y]], 0)
            };
            wide_map.insert(op.result.raw(), v.raw());
        }
        products.push(wide_map[&product.raw()]);
    }
    let mut running = acc;
    for (n, v) in products.into_iter().enumerate() {
        for lane in 0..lanes {
            let x = before(f, sum, VecExtractLane, F, &[v], u16::from(lane));
            let args = if acc_first {
                [running.raw(), x.raw()]
            } else {
                [x.raw(), running.raw()]
            };
            if n + 1 == chunks && lane + 1 == lanes {
                let ops = f.push_operands(&args);
                (f.insts[sum.index()].ops_start, f.insts[sum.index()].ops_len) = ops;
            } else {
                running = before(f, sum, acc_op, F, &args, 0);
            }
        }
    }
    latch_iv::move_inst_before(f, step, cmp);
    let width = insert_const_int_before(f, step, I, 8);
    let ops = f.push_operands(&[s.iv.raw(), width.raw()]);
    (
        f.insts[step.index()].ops_start,
        f.insts[step.index()].ops_len,
    ) = ops;
    batch_unlink_insts_clean(f, &dead);
    Some(())
}

/// Vectorizes dynamic-bound single-block ordered FP product reductions
/// (e.g. `for k in 0..j { s -= a[row_i + k] * a[row_j + k]; }` in Cholesky) using
/// `V256_F64` (x86-64) or `2 x V128_F64` (AArch64) in a guarded prefix loop while
/// leaving 1..=4 tail iterations in the original scalar header `h` for exact rounding
/// and live-out preservation.
fn transform_dynamic(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    tiers: &ColdTierMap,
    arch: wz_target::Arch,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    if lp.blocks.len() != 1
        || lp.latches.as_slice() != [h]
        || g.preds(h).len() != 2
        || f.blocks[h.index()].cold
        || tiers.tier(h) != crate::Tier::Hot
        || f.blocks[h.index()].region.is_valid()
    {
        return None;
    }
    let &entry = g.preds(h).iter().find(|&&p| p != h)?;
    if f.blocks[entry.index()].region.is_valid()
        || !matches!(
            f.insts[f.blocks[entry.index()].last_inst.index()].op,
            Jump | Branch
        )
    {
        return None;
    }
    let term = f.blocks[h.index()].last_inst;
    let br = f.insts[term.index()];
    let &[c, back, out] = f.inst_raw_operands(&br) else {
        return None;
    };
    if br.op != Branch || back != h.raw() || out == h.raw() {
        return None;
    }
    let cmp_id = f.inst_links[term.index()].prev;
    if !cmp_id.is_valid() || f.insts[cmp_id.index()].result.raw() != c {
        return None;
    }
    let cmp = f.insts[cmp_id.index()];
    if cmp.op != ICmp || cmp.flags != InstFlags::NONE || cmp.aux != ICmpPred::Slt as u16 {
        return None;
    }
    let &[next_raw, end_raw] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (next, end) = (ValueId::new(next_raw), ValueId::new(end_raw));
    let invariant = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
        })
    };
    if !invariant(end) || const_int_of(f, end).is_some() {
        return None;
    }
    let (iv, one) = args(f, next, Add)?;
    if const_int_of(f, one)? != (1, 64) || f.value_type(iv)? != I {
        return None;
    }
    let iv_def_id = InstId::new(f.value_meta(iv)?.def);
    let iv_phi = f.insts[iv_def_id.index()];
    if iv_phi.op != Phi
        || iv_phi.ops_len != 4
        || f.inst_links[iv_def_id.index()].block != h
        || incoming(f, iv_phi, h)? != next
    {
        return None;
    }
    let init = incoming(f, iv_phi, entry)?;
    if !invariant(init) {
        return None;
    }
    let next_def_id = InstId::new(f.value_meta(next)?.def);
    let mut acc_phi_cand = None;
    for id in f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Phi)
    {
        if id == iv_def_id {
            continue;
        }
        if acc_phi_cand.is_some() {
            return None;
        }
        acc_phi_cand = Some(id);
    }
    let acc_def_id = acc_phi_cand?;
    let acc_phi = f.insts[acc_def_id.index()];
    if acc_phi.ops_len != 4 || f.value_type(acc_phi.result)? != F {
        return None;
    }
    let total = incoming(f, acc_phi, h)?;
    let sum_id = InstId::new(f.value_meta(total)?.def);
    if f.inst_links[sum_id.index()].block != h {
        return None;
    }
    let (acc_op, acc, product, acc_first) = match_accum(f, total, h)?;
    if acc != acc_phi.result {
        return None;
    }
    let acc_init = incoming(f, acc_phi, entry)?;

    let mut body_ops: Vec<(Opcode, ValueId, u32, u32)> = Vec::new();
    let mut load_parts: FxHashMap<u32, (ValueId, Vec<ValueId>)> = FxHashMap::default();
    let mut values = FxHashSet::default();
    for (n, id) in f.block_insts(h).enumerate() {
        if n > 24 {
            return None;
        }
        if id == term || id == cmp_id || id == sum_id || id == next_def_id {
            continue;
        }
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        let v = op.result;
        match op.op {
            Phi if v == iv || v == acc => continue,
            Shl | PtrOffset | Add | ConstInt => continue,
            Load if f.value_type(v)? == F => {
                let &[ptr, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                let parts = consecutive_parts(f, h, iv, ValueId::new(ptr))?;
                load_parts.insert(v.raw(), parts);
                body_ops.push((Load, v, ptr, 8));
            }
            FSub | FAdd | FMul if f.value_type(v)? == F => {
                let &[lx, ly] = f.inst_raw_operands(&op) else {
                    return None;
                };
                if !values.contains(&ValueId::new(lx)) || !values.contains(&ValueId::new(ly)) {
                    return None;
                }
                body_ops.push((op.op, v, lx, ly));
            }
            _ => return None,
        }
        values.insert(v);
    }
    if !values.contains(&product) || body_ops.len() > 6 || load_parts.is_empty() {
        return None;
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let mut local = FxHashMap::default();
    for id in f.block_insts(h) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| {
            *local.entry(v).or_insert(0u32) += 1
        });
    }
    if local.get(&next) != Some(&2)
        || f.block_insts(h).any(|id| {
            let v = f.insts[id.index()].result;
            v.is_valid() && v != total && uses[v.index()] != local.get(&v).copied().unwrap_or(0)
        })
    {
        return None;
    }

    // Build guarded 4-lane vector prefix loop (`V256_F64` on x86-64, `2 x V128_F64` on AArch64)
    // and re-enter scalar `h` with `1..=4` remaining iterations.
    let [vguard, vprep, vloop, vjoin] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, entry, h, vguard);
    let wide = arch == wz_target::Arch::X86_64;
    let vec_ty = if wide { TypeId::V256_F64 } else { V };
    let chunks: usize = if wide { 1 } else { 2 };
    let lanes: u8 = if wide { 4 } else { 2 };

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(vguard);
    let c0 = b.const_int(I, 0);
    let c4 = b.const_int(I, 4);
    let c5 = b.const_int(I, 5);
    let max_idx = b.const_int(I, 1u128 << 58);
    let init_nn = b.icmp(ICmpPred::Sge, init, c0);
    let end_ok = b.icmp(ICmpPred::Ule, end, max_idx);
    let rem = b.sub(end, init);
    let enough = b.icmp(ICmpPred::Sge, rem, c5);
    let mut safe = b.binop(And, InstFlags::NONE, init_nn, end_ok);
    safe = b.binop(And, InstFlags::NONE, safe, enough);
    let mut checked_invs = FxHashSet::default();
    for (_, invs) in load_parts.values() {
        for &inv in invs {
            if checked_invs.insert(inv) {
                let inv_ok = b.icmp(ICmpPred::Ule, inv, max_idx);
                safe = b.binop(And, InstFlags::NONE, safe, inv_ok);
            }
        }
    }
    b.branch(safe, vprep, vjoin);

    // Precompute row base pointers `base + (sum(invs) << 3)` once outside `vloop`.
    b.switch_to_block(vprep);
    let three = b.const_int(I, 3);
    let vec_stop = b.sub(end, c4);
    let mut row_bases: FxHashMap<u32, ValueId> = FxHashMap::default();
    for &(op, res, _, _) in &body_ops {
        if op == Load {
            let (base, invs) = &load_parts[&res.raw()];
            let mut row_ptr = *base;
            if let Some((&first_inv, rest)) = invs.split_first() {
                let mut sum_inv = first_inv;
                for &inv in rest {
                    sum_inv = b.add(sum_inv, inv);
                }
                let sh = b.binop(Shl, InstFlags::NONE, sum_inv, three);
                row_ptr = b.ptr_offset(row_ptr, sh);
            }
            row_bases.insert(res.raw(), row_ptr);
        }
    }
    let c16 = b.const_int(I, 16);
    b.jump(vloop);

    b.switch_to_block(vloop);
    let (viv_phi, viv) = b.phi(I, &[(vprep, init)]);
    let (vacc_phi, mut running) = b.phi(F, &[(vprep, acc_init)]);
    let voff = b.binop(Shl, InstFlags::NONE, viv, three);
    let mut products = Vec::with_capacity(chunks);
    for ch in 0..chunks {
        let mut wide_map: FxHashMap<u32, ValueId> = FxHashMap::default();
        for &(op, res, lx, ly) in &body_ops {
            let v = if op == Load {
                let rbase = row_bases[&res.raw()];
                let mut ptr = b.ptr_offset(rbase, voff);
                if ch != 0 {
                    ptr = b.ptr_offset(ptr, c16);
                }
                b.load(ptr, vec_ty, 8)
            } else {
                b.binop(op, InstFlags::NONE, wide_map[&lx], wide_map[&ly])
            };
            wide_map.insert(res.raw(), v);
        }
        products.push(wide_map[&product.raw()]);
    }
    for pv in products {
        for lane in 0..lanes {
            let x = b.vec_extract_lane(pv, lane);
            let (lhs, rhs) = if acc_first { (running, x) } else { (x, running) };
            running = b.binop(acc_op, InstFlags::NONE, lhs, rhs);
        }
    }
    let vnext = b.add(viv, c4);
    b.add_phi_incoming(viv_phi, vloop, vnext);
    b.add_phi_incoming(vacc_phi, vloop, running);
    let more = b.icmp(ICmpPred::Slt, vnext, vec_stop);
    b.branch(more, vloop, vjoin);
    b.set_branch_weight(vloop, 16, 1);

    b.switch_to_block(vjoin);
    let (_, join_iv) = b.phi(I, &[(vguard, init), (vloop, vnext)]);
    let (_, join_acc) = b.phi(F, &[(vguard, acc_init), (vloop, running)]);
    b.jump(h);

    for (phi_id, join_v, back_v) in [(iv_def_id, join_iv, next), (acc_def_id, join_acc, total)] {
        let ops = f.push_operands(&[vjoin.raw(), join_v.raw(), h.raw(), back_v.raw()]);
        (f.insts[phi_id.index()].ops_start, f.insts[phi_id.index()].ops_len) = ops;
    }
    Some(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn ordered_products_preserve_rounding_and_refuse_partial_groups() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (count, escape, volatile) in [
            (24, false, false),
            (23, false, false),
            (16, true, false),
            (16, false, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("products", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, h, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let seed = b.cast(Opcode::Bitcast, arg, F);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let limit = b.const_int(I, count);
            let slot = b.create_slot(26 * 8, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..26 {
                let off = b.const_int(I, j * 8);
                let ptr = b.ptr_offset(base, off);
                let c = b.const_f64(if j % 3 == 0 { 1.0e10 } else { 0.05 * j as f64 });
                b.store(ptr, c, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (ctr, i) = b.phi(I, &[(entry, zero)]);
            let (acc, s) = b.phi(F, &[(entry, seed)]);
            let next = b.add(i, one);
            let j = b.add(i, one);
            let [a, c] = [i, j].map(|idx| {
                let offset = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
                let ptr = b.ptr_offset(base, offset);
                b.load_with_flags(
                    ptr,
                    F,
                    8,
                    if volatile {
                        InstFlags::VOLATILE
                    } else {
                        InstFlags::NONE
                    },
                )
            });
            let delta = b.binop(Opcode::FSub, InstFlags::NONE, a, c);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, delta, delta);
            let total = b.binop(Opcode::FAdd, InstFlags::NONE, s, prod);
            b.add_phi_incoming(ctr, h, next);
            b.add_phi_incoming(acc, h, total);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let bits = b.cast(Opcode::Bitcast, if escape { prod } else { total }, I);
            b.ret(&[bits]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let args = |x: f64| [InterpValue::i64(x.to_bits() as i64)];
            let after =
                diff_check_pass(&m, &FpLoops, fid, &args(5.0), cfg, InterpConfig::default())
                    .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(h)
                    .filter(|id| {
                        let i = f.insts[id.index()];
                        i.op == Opcode::FMul && f.value_type(i.result) == Some(V)
                    })
                    .count(),
                if count == 24 { 4 } else { 0 }
            );
            for x in [0., -0., -1.0e20, f64::MIN_POSITIVE, 1.0e30] {
                diff_check_module(&m, &after, fid, &args(x), InterpConfig::default()).unwrap();
            }
        }
    }

    #[test]
    fn dynamic_fsub_dot_vectorizes_with_v256_on_x86_and_matches_all_lengths() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("chol_dot", vec![I, I], vec![I], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let [entry, h, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let row_off = b.param(0);
            let limit = b.param(1);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let seed = b.const_f64(100.5);
            let slot = b.create_slot(64 * 8, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..64u128 {
                let off = b.const_int(I, j * 8);
                let ptr = b.ptr_offset(base, off);
                let c = b.const_f64(0.125 * (j as f64 + 1.0));
                b.store(ptr, c, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (ctr, k) = b.phi(I, &[(entry, zero)]);
            let (acc, s) = b.phi(F, &[(entry, seed)]);
            let idx_a = b.add(row_off, k);
            let off_a = b.binop(Opcode::Shl, InstFlags::NONE, idx_a, three);
            let pa = b.ptr_offset(base, off_a);
            let va = b.load(pa, F, 8);
            let off_b = b.binop(Opcode::Shl, InstFlags::NONE, k, three);
            let pb = b.ptr_offset(base, off_b);
            let vb = b.load(pb, F, 8);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, va, vb);
            let total = b.binop(Opcode::FSub, InstFlags::NONE, s, prod);
            let next = b.add(k, one);
            b.add_phi_incoming(ctr, h, next);
            b.add_phi_incoming(acc, h, total);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let bits = b.cast(Opcode::Bitcast, total, I);
            b.ret(&[bits]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &FpLoops,
            fid,
            &[InterpValue::i64(16), InterpValue::i64(13)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert!(
            f.insts.iter().any(|i| {
                i.op == Opcode::FMul && f.value_type(i.result) == Some(TypeId::V256_F64)
            }),
            "expected V256_F64 FMul on x86-64 dynamic FSub dot product"
        );
        for len in [1i64, 2, 4, 5, 7, 8, 9, 12, 16, 25] {
            diff_check_module(
                &m,
                &after,
                fid,
                &[InterpValue::i64(16), InterpValue::i64(len)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
