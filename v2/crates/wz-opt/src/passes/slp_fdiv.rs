//! Same-block scalar `FDiv` superword packing for `SlpVectorizePass`.
//!
//! Packs independent `F64` `FDiv` pairs into `V128_F64` (`divpd`/`vdivpd`/`fdiv.2d`)
//! and independent `F32` `FDiv` quads into `V128_F32` (`divps`/`vdivps`/`fdiv.4s`),
//! prioritizing groups that share a common denominator so one hoisted `ConstVec` or
//! `VecSplat` feeds the entire vector division. Strictly IEEE-754 bit-exact lane-by-lane.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, InstId, InstLink, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, TargetSpec};

use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, for_each_inst_value_use,
};

struct FDivCand {
    iid: InstId,
    pos: usize,
    res: ValueId,
    num: ValueId,
    den: ValueId,
    flags: InstFlags,
}

fn insert_inst_before_with_val(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(ops);
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

fn insert_const_vec_before(
    func: &mut Function,
    before: InstId,
    vty: TypeId,
    bytes: [u8; 64],
    len: u8,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len });
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, vty, ValueFlags::CONST);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

fn const_float_bits(func: &Function, v: ValueId, elem_ty: TypeId) -> Option<u64> {
    let def_raw = func.values.get(v.index())?.def;
    if def_raw == u32::MAX {
        return None;
    }
    let inst = func.insts.get(def_raw as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstFloat => {
            let Some(&ConstData::Float(raw)) = func.aux_consts.get(inst.ops_start as usize) else {
                return None;
            };
            match elem_ty {
                TypeId::F32 => Some((raw as u32) as u64),
                TypeId::F64 => Some(raw as u64),
                _ => None,
            }
        }
        _ => None,
    }
}

fn move_inst_after(func: &mut Function, id: InstId, after: InstId) {
    if id == after || func.inst_links[after.index()].next == id {
        return;
    }
    func.unlink_inst(id);
    let bb = func.inst_links[after.index()].block;
    let next = func.inst_links[after.index()].next;
    func.inst_links[id.index()] = InstLink {
        prev: after,
        next,
        block: bb,
    };
    func.inst_links[after.index()].next = id;
    if next.is_valid() {
        func.inst_links[next.index()].prev = id;
    } else {
        func.blocks[bb.index()].last_inst = id;
    }
}

fn is_sinkable_pure_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FMin
            | Opcode::FMax
            | Opcode::FCmp
            | Opcode::Select
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ICmp
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Bitcast
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::FPExt
            | Opcode::FPTrunc
    )
}

fn build_vec_from_lanes(
    func: &mut Function,
    bb: BlockId,
    anchor: InstId,
    vty: TypeId,
    elem_ty: TypeId,
    lanes: &[ValueId],
) -> ValueId {
    // All-constant lanes materialize as a `ConstVec`, hoisted to `bb0` when `bb != bb0`
    // so loop-invariant denominators never execute `vmovddup`/`pshufd` inside the loop.
    let elem_bytes = if elem_ty == TypeId::F32 { 4usize } else { 8usize };
    if lanes.len() * elem_bytes == 16
        && lanes
            .iter()
            .all(|&v| const_float_bits(func, v, elem_ty).is_some())
    {
        let mut bytes = [0u8; 64];
        for (i, &v) in lanes.iter().enumerate() {
            let bits = const_float_bits(func, v, elem_ty).unwrap();
            let off = i * elem_bytes;
            if elem_bytes == 4 {
                bytes[off..off + 4].copy_from_slice(&(bits as u32).to_le_bytes());
            } else {
                bytes[off..off + 8].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let insert_pt = if bb != BlockId::new(0) && func.blocks[0].last_inst.is_valid() {
            func.blocks[0].last_inst
        } else {
            anchor
        };
        return insert_const_vec_before(func, insert_pt, vty, bytes, 16);
    }

    if lanes.iter().all(|&v| v == lanes[0]) {
        // If the splatted scalar is defined in a strictly dominating block (non-terminator)
        // or is a function param, hoist the `VecSplat` out of `bb` so loops reuse one register.
        let v = lanes[0];
        let mut splat_pt = anchor;
        if let Some(meta) = func.values.get(v.index()) {
            if meta.def == u32::MAX {
                if bb != BlockId::new(0) && func.blocks[0].last_inst.is_valid() {
                    splat_pt = func.blocks[0].last_inst;
                }
            } else {
                let def_iid = InstId::new(meta.def);
                let def_bb = func.inst_links[def_iid.index()].block;
                if def_bb.is_valid() && def_bb != bb {
                    let def_last = func.blocks[def_bb.index()].last_inst;
                    if def_last.is_valid() && def_iid != def_last {
                        splat_pt = def_last;
                    }
                }
            }
        }
        return insert_inst_before_with_val(
            func,
            splat_pt,
            Opcode::VecSplat,
            InstFlags::NONE,
            vty,
            &[v.raw()],
            0,
        );
    }

    let mut vec_v = insert_inst_before_with_val(
        func,
        anchor,
        Opcode::VecSplat,
        InstFlags::NONE,
        vty,
        &[lanes[0].raw()],
        0,
    );
    for (idx, &lane_v) in lanes.iter().enumerate().skip(1) {
        vec_v = insert_inst_before_with_val(
            func,
            anchor,
            Opcode::VecInsertLane,
            InstFlags::NONE,
            vty,
            &[vec_v.raw(), lane_v.raw()],
            idx as u16,
        );
    }
    vec_v
}

struct BundlePlan {
    anchor: InstId,
    group: Vec<usize>,
    sink_positions: Vec<usize>,
}

/// Checks whether a bundle of `FDivCand`s (sorted by `pos`) can be safely materialized
/// together either right before `last.iid` (optionally sinking up to 8 pure intermediate
/// users of earlier lane results past `last.iid`) or right before `first.iid`.
fn plan_bundle(
    func: &Function,
    bb_insts: &[InstId],
    bundle: &[&FDivCand],
    val_def_pos: &FxHashMap<ValueId, usize>,
    first_use_in_bb: &FxHashMap<ValueId, usize>,
    claimed_pos: &[bool],
) -> Option<(InstId, Vec<usize>)> {
    let first = bundle[0];
    let last = bundle[bundle.len() - 1];
    if bundle.iter().any(|c| c.flags != first.flags) {
        return None;
    }
    if bundle.iter().any(|c| claimed_pos[c.pos]) {
        return None;
    }
    // Option A1: anchor right before `last` with no sinking.
    let can_anchor_last = bundle[..bundle.len() - 1]
        .iter()
        .all(|c| first_use_in_bb.get(&c.res).is_none_or(|&u| u > last.pos));
    if can_anchor_last {
        return Some((last.iid, Vec::new()));
    }
    // Option A2: anchor right before `last`, sinking small pure transitive users of earlier
    // lane results in `(first.pos, last.pos)` right after `last.iid`.
    if !(first.pos..=last.pos).any(|p| claimed_pos[p]) {
        let mut tainted: FxHashSet<ValueId> = FxHashSet::default();
        for c in &bundle[..bundle.len() - 1] {
            tainted.insert(c.res);
        }
        let mut bundle_pos: FxHashSet<usize> = FxHashSet::default();
        for c in bundle {
            bundle_pos.insert(c.pos);
        }
        let mut sink_positions: Vec<usize> = Vec::new();
        let mut ok = true;
        for (p, &iid) in bb_insts.iter().enumerate().take(last.pos).skip(first.pos + 1) {
            let inst = func.insts[iid.index()];
            let mut uses_tainted = false;
            for_each_inst_value_use(func, &inst, |u| {
                if tainted.contains(&u) {
                    uses_tainted = true;
                }
            });
            if !uses_tainted {
                continue;
            }
            if bundle_pos.contains(&p) || !is_sinkable_pure_op(inst.op) || sink_positions.len() >= 8
            {
                ok = false;
                break;
            }
            sink_positions.push(p);
            if inst.result.is_valid() {
                tainted.insert(inst.result);
            }
        }
        if ok && !tainted.contains(&last.num) && !tainted.contains(&last.den) {
            return Some((last.iid, sink_positions));
        }
    }
    // Option B: anchor right before `first` — valid iff every operand of later lanes is defined strictly before `first.pos`.
    let can_anchor_first = bundle[1..].iter().all(|c| {
        val_def_pos.get(&c.num).is_none_or(|&p| p < first.pos)
            && val_def_pos.get(&c.den).is_none_or(|&p| p < first.pos)
    });
    if can_anchor_first {
        return Some((first.iid, Vec::new()));
    }
    None
}

fn mark_claimed(claimed_pos: &mut [bool], cands: &[FDivCand], group: &[usize], sink_pos: &[usize]) {
    if sink_pos.is_empty() {
        for &k in group {
            claimed_pos[cands[k].pos] = true;
        }
    } else {
        let lo = cands[group[0]].pos;
        let hi = cands[group[group.len() - 1]].pos;
        for slot in &mut claimed_pos[lo..=hi] {
            *slot = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_fdiv_bundles_for_ty(
    func: &mut Function,
    bb: BlockId,
    bb_insts: &[InstId],
    cands: &[FDivCand],
    lanes: usize,
    vty: TypeId,
    elem_ty: TypeId,
    val_def_pos: &FxHashMap<ValueId, usize>,
    first_use_in_bb: &FxHashMap<ValueId, usize>,
    claimed_pos: &mut [bool],
) -> bool {
    if cands.len() < lanes {
        return false;
    }

    let mut used = vec![false; cands.len()];
    let mut chosen: Vec<BundlePlan> = Vec::new();

    // Pass 1: greedily bundle FDivs sharing the exact same denominator (saves splat/insert work).
    let mut by_den: FxHashMap<ValueId, Vec<usize>> = FxHashMap::default();
    for (idx, c) in cands.iter().enumerate() {
        by_den.entry(c.den).or_default().push(idx);
    }
    let mut den_order: Vec<ValueId> = Vec::new();
    let mut seen_den: FxHashSet<ValueId> = FxHashSet::default();
    for c in cands {
        if seen_den.insert(c.den) {
            den_order.push(c.den);
        }
    }
    for den in den_order {
        let Some(indices) = by_den.get(&den) else { continue };
        if indices.len() < lanes {
            continue;
        }
        let mut i = 0;
        while i + lanes <= indices.len() {
            let mut group = Vec::with_capacity(lanes);
            let mut j = i;
            while j < indices.len() && group.len() < lanes {
                if !used[indices[j]] {
                    group.push(indices[j]);
                }
                j += 1;
            }
            if group.len() < lanes {
                break;
            }
            let refs: Vec<&FDivCand> = group.iter().map(|&k| &cands[k]).collect();
            if let Some((anchor, sink_positions)) = plan_bundle(
                func,
                bb_insts,
                &refs,
                val_def_pos,
                first_use_in_bb,
                claimed_pos,
            ) {
                for &k in &group {
                    used[k] = true;
                }
                mark_claimed(claimed_pos, cands, &group, &sink_positions);
                chosen.push(BundlePlan {
                    anchor,
                    group,
                    sink_positions,
                });
                i = j;
            } else {
                i += 1;
            }
        }
    }

    // Pass 2: greedily bundle remaining independent same-block FDivs (different denominators).
    let mut i = 0;
    while i < cands.len() {
        if used[i] {
            i += 1;
            continue;
        }
        let mut group = vec![i];
        let mut j = i + 1;
        while j < cands.len() && group.len() < lanes {
            if !used[j] && cands[j].flags == cands[i].flags {
                let mut trial: Vec<&FDivCand> = group.iter().map(|&k| &cands[k]).collect();
                trial.push(&cands[j]);
                if plan_bundle(
                    func,
                    bb_insts,
                    &trial,
                    val_def_pos,
                    first_use_in_bb,
                    claimed_pos,
                )
                .is_some()
                {
                    group.push(j);
                }
            }
            j += 1;
        }
        if group.len() == lanes {
            let refs: Vec<&FDivCand> = group.iter().map(|&k| &cands[k]).collect();
            if let Some((anchor, sink_positions)) = plan_bundle(
                func,
                bb_insts,
                &refs,
                val_def_pos,
                first_use_in_bb,
                claimed_pos,
            ) {
                for &k in &group {
                    used[k] = true;
                }
                mark_claimed(claimed_pos, cands, &group, &sink_positions);
                chosen.push(BundlePlan {
                    anchor,
                    group,
                    sink_positions,
                });
            }
        }
        i += 1;
    }

    if chosen.is_empty() {
        return false;
    }

    let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead: Vec<InstId> = Vec::with_capacity(chosen.len() * lanes);
    for plan in chosen {
        // Sink pure intermediate consumers right after `plan.anchor` (preserving order)
        // before inserting the vector bundle right before `plan.anchor`.
        if !plan.sink_positions.is_empty() {
            let mut cursor = plan.anchor;
            for &sp in &plan.sink_positions {
                let s_iid = bb_insts[sp];
                move_inst_after(func, s_iid, cursor);
                cursor = s_iid;
            }
        }
        let nums: Vec<ValueId> = plan.group.iter().map(|&k| cands[k].num).collect();
        let dens: Vec<ValueId> = plan.group.iter().map(|&k| cands[k].den).collect();
        let flags = cands[plan.group[0]].flags;
        let num_vec = build_vec_from_lanes(func, bb, plan.anchor, vty, elem_ty, &nums);
        let den_vec = build_vec_from_lanes(func, bb, plan.anchor, vty, elem_ty, &dens);
        let q_vec = insert_inst_before_with_val(
            func,
            plan.anchor,
            Opcode::FDiv,
            flags,
            vty,
            &[num_vec.raw(), den_vec.raw()],
            0,
        );
        for (lane_idx, &k) in plan.group.iter().enumerate() {
            let lane_val = insert_inst_before_with_val(
                func,
                plan.anchor,
                Opcode::VecExtractLane,
                InstFlags::NONE,
                elem_ty,
                &[q_vec.raw()],
                lane_idx as u16,
            );
            repl_map.insert(cands[k].res, lane_val);
            dead.push(cands[k].iid);
        }
    }

    batch_replace_uses(func, &repl_map);
    batch_unlink_insts_clean(func, &dead);
    true
}

/// Packs independent same-block `F64` (`×2 -> V128_F64`) and `F32` (`×4 -> V128_F32`)
/// scalar `FDiv` instructions across all non-cold blocks of `func`.
pub(super) fn pack_block_fdivs(func: &mut Function, target: TargetSpec) -> bool {
    if !matches!(target.arch, Arch::X86_64 | Arch::AArch64) {
        return false;
    }

    let mut changed = false;
    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let mut f64_cnt = 0usize;
        let mut f32_cnt = 0usize;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::FDiv && inst.result.is_valid() {
                match func.value_type(inst.result) {
                    Some(TypeId::F64) => f64_cnt += 1,
                    Some(TypeId::F32) => f32_cnt += 1,
                    _ => {}
                }
            }
        }
        if f64_cnt < 2 && f32_cnt < 4 {
            continue;
        }

        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut val_def_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut first_use_in_bb: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut f64_cands: Vec<FDivCand> = Vec::with_capacity(f64_cnt);
        let mut f32_cands: Vec<FDivCand> = Vec::with_capacity(f32_cnt);

        for (pos, &iid) in bb_insts.iter().enumerate() {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                val_def_pos.insert(inst.result, pos);
            }
            for_each_inst_value_use(func, &inst, |u| {
                first_use_in_bb.entry(u).or_insert(pos);
            });
            if inst.op == Opcode::FDiv && inst.result.is_valid() {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2 {
                    let cand = FDivCand {
                        iid,
                        pos,
                        res: inst.result,
                        num: ValueId::new(ops[0]),
                        den: ValueId::new(ops[1]),
                        flags: inst.flags,
                    };
                    match func.value_type(inst.result) {
                        Some(TypeId::F64) => f64_cands.push(cand),
                        Some(TypeId::F32) => f32_cands.push(cand),
                        _ => {}
                    }
                }
            }
        }

        // Three scalar normalizations need six instructions when packed 2+1
        // (splat, insert, splat, vector divide, extract, scalar divide).
        if target.arch == Arch::AArch64
            && target.os == wz_target::Os::MacOs
            && let Some([x, y, z]) = f64_cands.last_chunk::<3>()
            && x.den == y.den
            && x.den == z.den
            && let Some(&p) = val_def_pos.get(&x.den)
            && func.insts[bb_insts[p].index()].op == Opcode::FSqrt
        {
            f64_cands.truncate(f64_cands.len() - 3);
        }
        let mut claimed_pos = vec![false; bb_insts.len()];
        if f64_cands.len() >= 2 {
            changed |= pack_fdiv_bundles_for_ty(
                func,
                bb,
                &bb_insts,
                &f64_cands,
                2,
                TypeId::V128_F64,
                TypeId::F64,
                &val_def_pos,
                &first_use_in_bb,
                &mut claimed_pos,
            );
        }
        if f32_cands.len() >= 4 {
            changed |= pack_fdiv_bundles_for_ty(
                func,
                bb,
                &bb_insts,
                &f32_cands,
                4,
                TypeId::V128_F32,
                TypeId::F32,
                &val_def_pos,
                &first_use_in_bb,
                &mut claimed_pos,
            );
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, OptLevel, TypeId, verify_module};
    use wz_target::TargetSpec;

    use crate::passes::SlpVectorizePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn packs_shared_denominator_f64_fdivs_into_v128_f64() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "norm3",
            vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (x, y, z, len) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let qx = b.binop(Opcode::FDiv, InstFlags::NONE, x, len);
            let qy = b.binop(Opcode::FDiv, InstFlags::NONE, y, len);
            let qz = b.binop(Opcode::FDiv, InstFlags::NONE, z, len);
            let s1 = b.binop(Opcode::FAdd, InstFlags::NONE, qx, qy);
            let s2 = b.binop(Opcode::FAdd, InstFlags::NONE, s1, qz);
            b.ret(&[s2]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SlpVectorizePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let vec_fdivs = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| {
                let i = f.insts[iid.index()];
                i.op == Opcode::FDiv && f.value_type(i.result) == Some(TypeId::V128_F64)
            })
            .count();
        assert_eq!(vec_fdivs, 1, "expected 2 of 3 f64 FDivs to pack into V128_F64");
    }

    #[test]
    fn sinks_pure_intermediate_user_and_hoists_const_vec_den() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sink_and_hoist",
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (a, c) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            let b1 = b.create_block();
            b.switch_to_block(b0);
            let c1 = b.const_f64(1.0);
            let den = b.const_f64(2147483647.0);
            b.jump(b1);
            b.switch_to_block(b1);
            let q0 = b.binop(Opcode::FDiv, InstFlags::NONE, a, den);
            let inv0 = b.binop(Opcode::FSub, InstFlags::NONE, c1, q0);
            let c2 = b.binop(Opcode::FAdd, InstFlags::NONE, c, c1);
            let q1 = b.binop(Opcode::FDiv, InstFlags::NONE, c2, den);
            let inv1 = b.binop(Opcode::FSub, InstFlags::NONE, c1, q1);
            let sum = b.binop(Opcode::FAdd, InstFlags::NONE, inv0, inv1);
            b.ret(&[sum]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SlpVectorizePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let b0_cvec = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::ConstVec)
            .count();
        let b1_vdiv = f
            .block_insts(wz_ir::BlockId::new(1))
            .filter(|&iid| {
                let i = f.insts[iid.index()];
                i.op == Opcode::FDiv && f.value_type(i.result) == Some(TypeId::V128_F64)
            })
            .count();
        assert_eq!(b0_cvec, 1, "expected constant denominator hoisted to bb0 ConstVec");
        assert_eq!(b1_vdiv, 1, "expected FDivs with pure intervening FSub to pack");
    }
}
