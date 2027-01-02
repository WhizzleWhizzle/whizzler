//! Branch-weight and cold-aware hot-trace machine CFG layout for `wz-x86_64`.
//!
//! Uses `f.branch_weights`, `Invoke` normal/unwind bias, indirect-tail-call dispatch path
//! analysis, detour heuristics, and loop-nesting depth to lay out hot traces contiguously
//! and sink cold blocks in fallthrough chains at the tail, preserving valid dominator-first
//! RPO in near-linear time via an incremental ready frontier.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Opcode};

use super::branch_guess::{
    counter_edge_weights, phi_cold_branch_weight, pointer_branch_weight, static_icmp_branch_weight,
};
use super::cold_layout::append_cold_traces;
use super::detours::Detours;
use super::dispatch::DispatchPaths;
use super::{MBlockInfo, compute_loop_depth_with_idom, dominates, dominators};

/// Propagates coldness forward (all predecessors cold, `Invoke` unwind edges, or `< 1%`
/// conditional branch edges) and backward (all successors cold) across reachable IR blocks.
pub(crate) fn propagate_cold_blocks(
    f: &Function,
    entry: usize,
    reach: &[bool],
    succs: &[Vec<BlockId>],
    ir_preds: &[Vec<BlockId>],
    node_cold: &mut [bool],
) {
    let n = f.blocks.len();
    let bw_by_ir: FxHashMap<u32, (u32, u32)> = if f.meta.opt_level.is_optimized() {
        f.branch_weights
            .iter()
            .map(|&(bb, tw, fw)| (bb.raw(), (tw, fw)))
            .collect()
    } else {
        FxHashMap::default()
    };

    let is_cold_branch_edge = |pi: usize, target: usize| -> bool {
        let Some(&(tw, fw)) = bw_by_ir.get(&(pi as u32)) else {
            return false;
        };
        let total = u64::from(tw) + u64::from(fw);
        if total == 0 {
            return false;
        }
        let last = f.blocks[pi].last_inst;
        if !last.is_valid() {
            return false;
        }
        let inst = &f.insts[last.index()];
        if inst.op != Opcode::Branch {
            return false;
        }
        let ops = f.inst_raw_operands(inst);
        if ops.len() < 3 {
            return false;
        }
        let then_idx = BlockId::new(ops[1]).index();
        let else_idx = BlockId::new(ops[2]).index();
        if then_idx == else_idx {
            return false;
        }
        let edge_w = if target == then_idx {
            u64::from(tw)
        } else if target == else_idx {
            u64::from(fw)
        } else {
            return false;
        };
        edge_w.saturating_mul(100) < total
    };

    let mut cold_changed = true;
    while cold_changed {
        cold_changed = false;
        for b in 0..n {
            if b == entry || !reach[b] || node_cold[b] {
                continue;
            }
            let all_succs_cold =
                !succs[b].is_empty() && succs[b].iter().all(|&s| node_cold[s.index()]);
            let all_preds_cold = !ir_preds[b].is_empty()
                && ir_preds[b].iter().all(|&p| {
                    let pi = p.index();
                    if node_cold[pi] {
                        return true;
                    }
                    let last = f.blocks[pi].last_inst;
                    if last.is_valid()
                        && f.insts[last.index()].op == Opcode::Invoke
                        && succs[pi].len() == 2
                        && succs[pi][1].index() == b
                    {
                        return true;
                    }
                    is_cold_branch_edge(pi, b)
                });
            if all_succs_cold || all_preds_cold {
                node_cold[b] = true;
                cold_changed = true;
            }
        }
    }
}

/// Maximum block count for the greedy hot-trace pass; giant switch/table functions above
/// this cap use an `O(B + E)` loop-contiguous DFS + cold-trace sink to avoid quadratic scans.
const MAX_HOT_TRACE_BLOCKS: usize = 512;

/// Computes natural loop depths and reorders an RPO machine CFG into weighted, loop-contiguous
/// hot traces followed by sunk cold traces while preserving dominator-first valid RPO.
pub(crate) fn optimize_rpo_layout_for_func(
    f: &Function,
    blocks: &mut Vec<MBlockInfo>,
    remap: &mut [u32],
) {
    let mcount = blocks.len();
    if mcount == 0 {
        return;
    }
    let idom = dominators(blocks);
    compute_loop_depth_with_idom(blocks, &idom);

    if mcount <= 2 || !f.meta.opt_level.is_optimized() {
        return;
    }
    if mcount > MAX_HOT_TRACE_BLOCKS {
        optimize_large_rpo_layout(blocks, &idom, remap);
        return;
    }

    // 1. Mark `keep_early`: every non-cold block plus its dominator chain and at least one
    //    earlier predecessor in initial RPO so `keep_early` is closed under RPO readiness.
    let mut keep_early = vec![false; mcount];
    keep_early[0] = true;
    let mark_dom_chain = |mut cur: usize, keep: &mut [bool], idom: &[u32]| {
        while !keep[cur] {
            keep[cur] = true;
            if cur == 0 {
                break;
            }
            cur = idom[cur] as usize;
        }
    };
    for (b, blk) in blocks.iter().enumerate().take(mcount) {
        if !blk.cold {
            mark_dom_chain(b, &mut keep_early, &idom);
        }
    }
    for b in (1..mcount).rev() {
        if keep_early[b] {
            let has_earlier = blocks[b]
                .preds
                .iter()
                .any(|&p| (p as usize) < b && keep_early[p as usize]);
            if !has_earlier
                && let Some(p_min) = blocks[b]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&p| (p as usize) < b)
                    .min()
            {
                mark_dom_chain(p_min as usize, &mut keep_early, &idom);
            }
        }
    }

    let bw_by_ir: FxHashMap<u32, (u32, u32)> = f
        .branch_weights
        .iter()
        .map(|&(bb, tw, fw)| (bb.raw(), (tw, fw)))
        .collect();
    let mut ir_cold = vec![false; f.blocks.len()];
    for blk in blocks.iter() {
        if blk.cold
            && let Some(ir) = blk.ir
            && ir.index() < ir_cold.len()
        {
            ir_cold[ir.index()] = true;
        }
    }
    let mut phi_cold_by_ir: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
    for blk in blocks.iter() {
        if blk.cold || blk.loop_depth > 0 {
            continue;
        }
        let Some(ir) = blk.ir else {
            continue;
        };
        if bw_by_ir.contains_key(&ir.raw()) {
            continue;
        }
        let last = f.blocks[ir.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let inst = &f.insts[last.index()];
        if inst.op == Opcode::Branch
            && let Some(&cond_raw) = f.inst_raw_operands(inst).first()
            && let Some(w) = phi_cold_branch_weight(f, &ir_cold, cond_raw)
        {
            phi_cold_by_ir.insert(ir.raw(), w);
        }
    }
    let detours = Detours::find(f, blocks, |block| {
        bw_by_ir.contains_key(&block.raw()) || phi_cold_by_ir.contains_key(&block.raw())
    });
    let dispatch_paths = DispatchPaths::find(f, blocks);

    // 2. Collect directed edge weights from `branch_weights`, `Invoke`, dispatch chains,
    //    nested counter comparisons, and static non-loop heuristics.
    let succ_ir_target = |s: u32| -> Option<BlockId> {
        let blk = &blocks[s as usize];
        blk.ir.or_else(|| {
            (blk.succs.len() == 1)
                .then(|| blocks[blk.succs[0] as usize].ir)
                .flatten()
        })
    };
    let mut edge_weights: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    if let Some(paths) = &dispatch_paths {
        for from in 0..mcount {
            if let Some((to, weight)) = paths.jump_weight(blocks, from) {
                edge_weights.insert((from as u32, to), weight);
            }
        }
    }
    for (u_idx, blk) in blocks.iter().enumerate() {
        let Some(bb) = blk.ir else {
            continue;
        };
        let last = f.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let inst = &f.insts[last.index()];
        let ops = f.inst_raw_operands(inst);
        let u = u_idx as u32;
        match inst.op {
            Opcode::Branch if ops.len() >= 3 && blk.succs.len() >= 2 => {
                let then_ir = BlockId::new(ops[1]);
                let else_ir = BlockId::new(ops[2]);
                let tm = blk
                    .succs
                    .iter()
                    .copied()
                    .find(|&s| succ_ir_target(s) == Some(then_ir));
                let em = blk
                    .succs
                    .iter()
                    .copied()
                    .find(|&s| succ_ir_target(s) == Some(else_ir));
                if let (Some(tm), Some(em)) = (tm, em)
                    && tm != em
                {
                    if let Some((tw, fw)) = bw_by_ir
                        .get(&bb.raw())
                        .or_else(|| phi_cold_by_ir.get(&bb.raw()))
                        .copied()
                        .or_else(|| {
                        match blocks[u_idx].loop_depth {
                            0 => dispatch_paths.as_ref().and_then(|paths| {
                                let guess = pointer_branch_weight(f, ops[0]);
                                paths.branch_weights(blocks, tm, em, guess)
                            }),
                            1 => None,
                            _ => counter_edge_weights(f, bb, ops[0]),
                        }
                    }) {
                        edge_weights.insert((u, tm), tw);
                        edge_weights.insert((u, em), fw);
                    } else if blocks[u_idx].loop_depth == 0
                        && !detours.decides(u)
                        && !blocks[tm as usize].succs.contains(&em)
                        && !blocks[em as usize].succs.contains(&tm)
                        && let Some((tw, fw)) = static_icmp_branch_weight(f, ops[0])
                    {
                        edge_weights.insert((u, tm), tw);
                        edge_weights.insert((u, em), fw);
                    }
                }
            }
            Opcode::Invoke if ops.len() >= 2 && blk.succs.len() >= 2 => {
                let norm_ir = BlockId::new(ops[0]);
                let uw_ir = BlockId::new(ops[1]);
                let nm = blk
                    .succs
                    .iter()
                    .copied()
                    .find(|&s| succ_ir_target(s) == Some(norm_ir));
                let um = blk
                    .succs
                    .iter()
                    .copied()
                    .find(|&s| succ_ir_target(s) == Some(uw_ir));
                if let (Some(nm), Some(um)) = (nm, um)
                    && nm != um
                {
                    edge_weights.insert((u, nm), 1_000_000);
                    edge_weights.insert((u, um), 1);
                }
            }
            _ => {}
        }
    }

    // 3. Precompute loop-header, direct-latch, and exit/call-detour metadata in O(B + E).
    let early_count = keep_early.iter().filter(|&&k| k).count();
    let has_loops = blocks.iter().any(|b| b.loop_depth > 0);
    let mut is_loop_header = vec![false; mcount];
    for (u, blk) in blocks.iter().enumerate() {
        for &s in &blk.succs {
            if dominates(&idom, s, u as u32) {
                is_loop_header[s as usize] = true;
            }
        }
    }
    let enters_deeper_loop: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks[b].loop_depth;
            blocks[b].succs.iter().any(|&t| {
                let ti = t as usize;
                blocks[ti].loop_depth > d
                    || (blocks[ti].ir.is_none()
                        && blocks[ti].succs.len() == 1
                        && blocks[blocks[ti].succs[0] as usize].loop_depth > d)
            })
        })
        .collect();
    let ir_has_call: Vec<bool> = (0..mcount)
        .map(|b| {
            blocks[b].ir.is_some_and(|ir| {
                f.block_insts(ir).any(|iid| {
                    matches!(
                        f.insts[iid.index()].op,
                        Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
                    )
                })
            })
        })
        .collect();
    let ir_is_small: Vec<bool> = (0..mcount)
        .map(|b| {
            blocks[b]
                .ir
                .is_none_or(|ir| f.block_insts(ir).take(9).count() <= 8)
        })
        .collect();
    let is_split_to_same_depth_backedge = |u: usize, d: u32| -> bool {
        blocks[u].ir.is_none()
            && blocks[u].succs.len() == 1
            && blocks[u].loop_depth == d
            && dominates(&idom, blocks[u].succs[0], u as u32)
            && blocks[blocks[u].succs[0] as usize].loop_depth == d
    };
    let has_same_depth_backedge = |u: usize, d: u32| -> bool {
        blocks[u].succs.iter().any(|&t| {
            let ti = t as usize;
            (dominates(&idom, t, u as u32) && blocks[ti].loop_depth == d)
                || is_split_to_same_depth_backedge(ti, d)
        })
    };
    let is_direct_backedge_or_latch: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks[b].loop_depth;
            if d == 0 || blocks[b].cold || ir_has_call[b] || enters_deeper_loop[b] {
                return false;
            }
            if has_same_depth_backedge(b, d) {
                return true;
            }
            if blocks[b].succs.len() == 1 && ir_is_small[b] {
                let sole = blocks[b].succs[0] as usize;
                return blocks[sole].loop_depth == d
                    && !blocks[sole].cold
                    && !ir_has_call[sole]
                    && !enters_deeper_loop[sole]
                    && has_same_depth_backedge(sole, d);
            }
            false
        })
        .collect();
    let is_unconditional_backedge = |s: usize| -> bool {
        let d = blocks[s].loop_depth;
        if blocks[s].succs.len() != 1 {
            return false;
        }
        let sole = blocks[s].succs[0] as usize;
        (dominates(&idom, sole as u32, s as u32) && blocks[sole].loop_depth == d)
            || is_split_to_same_depth_backedge(sole, d)
    };
    let raw_exit_or_call: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks[b].loop_depth;
            if d == 0 {
                return false;
            }
            ir_has_call[b]
                || enters_deeper_loop[b]
                || blocks[b].succs.iter().any(|&t| {
                    let ti = t as usize;
                    !blocks[ti].cold && !is_direct_backedge_or_latch[b] && blocks[ti].loop_depth < d
                })
        })
        .collect();
    let mut has_loop_exit_or_call: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks[b].loop_depth;
            if d == 0 {
                return false;
            }
            raw_exit_or_call[b]
                || (blocks[b].ir.is_none()
                    && blocks[b].succs.len() == 1
                    && raw_exit_or_call[blocks[b].succs[0] as usize])
        })
        .collect();
    let mut detour_wl: Vec<usize> = (0..mcount)
        .filter(|&b| {
            blocks[b].loop_depth > 0
                && has_loop_exit_or_call[b]
                && !is_loop_header[b]
                && !is_direct_backedge_or_latch[b]
        })
        .collect();
    while let Some(ti) = detour_wl.pop() {
        let td = blocks[ti].loop_depth;
        for &p in &blocks[ti].preds {
            let pi = p as usize;
            let pd = blocks[pi].loop_depth;
            if pd > 0
                && td >= pd
                && !has_loop_exit_or_call[pi]
                && !is_loop_header[pi]
                && !is_direct_backedge_or_latch[pi]
            {
                has_loop_exit_or_call[pi] = true;
                detour_wl.push(pi);
            }
        }
    }

    // Identify in-loop call-containing `if`-body detours around a loop-level merge `m`:
    // when an unweighted two-way branch `u -> {arm, skip}` inside a loop has `arm` reaching
    // `m = landing(skip)` through a block with a call (while `skip` itself has no call),
    // lay out `u -> skip -> m` contiguously and sink `arm` after the hot loop body.
    let mut avoid_call_detour_arm: Vec<Option<usize>> = vec![None; mcount];
    let mut skip_call_merge = vec![false; mcount];
    let mut in_call_detour = vec![false; mcount];
    if has_loops {
        let mut seen = vec![0u32; mcount];
        let mut stamp = 0u32;
        let mut stack: Vec<usize> = Vec::with_capacity(32);
        let mut region: Vec<usize> = Vec::with_capacity(32);
        let landing_split = |mut x: usize| -> usize {
            for _ in 0..4 {
                if blocks[x].succs.len() != 1 {
                    break;
                }
                let trivial = blocks[x].ir.is_none_or(|ir| {
                    let first = f.blocks[ir.index()].first_inst;
                    first.is_valid() && f.insts[first.index()].op == Opcode::Jump
                });
                if !trivial {
                    break;
                }
                let nxt = blocks[x].succs[0] as usize;
                if nxt == x {
                    break;
                }
                x = nxt;
            }
            x
        };
        for u in 0..mcount {
            let d = blocks[u].loop_depth;
            if d == 0 || blocks[u].cold || blocks[u].succs.len() != 2 {
                continue;
            }
            let (a, b) = (blocks[u].succs[0] as usize, blocks[u].succs[1] as usize);
            if edge_weights.contains_key(&(u as u32, a as u32))
                || edge_weights.contains_key(&(u as u32, b as u32))
            {
                continue;
            }
            for (arm, skip) in [(a, b), (b, a)] {
                let m = landing_split(skip);
                if arm == m
                    || blocks[arm].cold
                    || blocks[skip].cold
                    || blocks[m].cold
                    || ir_has_call[skip]
                    || blocks[m].loop_depth != d
                    || is_loop_header[m]
                    || blocks[arm].loop_depth < d
                    || is_loop_header[arm]
                {
                    continue;
                }
                stamp += 1;
                stack.clear();
                region.clear();
                seen[arm] = stamp;
                stack.push(arm);
                let mut reaches_m = false;
                let mut saw_call = false;
                let mut overflow = false;
                while let Some(x) = stack.pop() {
                    if region.len() >= 256 {
                        overflow = true;
                        break;
                    }
                    region.push(x);
                    if ir_has_call[x] {
                        saw_call = true;
                    }
                    for &nxt_u32 in &blocks[x].succs {
                        let nxt = nxt_u32 as usize;
                        if nxt == m {
                            reaches_m = true;
                            continue;
                        }
                        if nxt == skip || nxt == u || blocks[nxt].cold || blocks[nxt].loop_depth < d {
                            continue;
                        }
                        if is_loop_header[nxt] && blocks[nxt].loop_depth <= d {
                            continue;
                        }
                        if seen[nxt] != stamp {
                            seen[nxt] = stamp;
                            stack.push(nxt);
                        }
                    }
                }
                if !overflow && reaches_m && saw_call {
                    avoid_call_detour_arm[u] = Some(arm);
                    skip_call_merge[m] = true;
                    for &x in &region {
                        in_call_detour[x] = true;
                    }
                    break;
                }
            }
        }
    }

    let max_in_weight_of: Vec<u32> = (0..mcount)
        .map(|b| {
            blocks[b]
                .preds
                .iter()
                .filter_map(|&p| edge_weights.get(&(p, b as u32)).copied())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let is_leaf_exit =
        |b: usize| has_loops && blocks[b].loop_depth == 0 && blocks[b].succs.is_empty();
    let is_ret_exit: Vec<bool> = (0..mcount)
        .map(|b| {
            blocks[b].loop_depth == 0
                && blocks[b].succs.is_empty()
                && !blocks[b].cold
                && blocks[b].ir.is_some_and(|ir| {
                    let last = f.blocks[ir.index()].last_inst;
                    last.is_valid() && f.insts[last.index()].op == Opcode::Return
                })
        })
        .collect();
    // Incrementally track warm forward predecessors at depth >= s so `is_deferred_merge`
    // stays O(1) on high fan-in merge blocks (including outer latches fed by inner loops).
    let mut warm_preds_at_depth = vec![0u32; mcount];
    for s in 0..mcount {
        let d = blocks[s].loop_depth;
        for &p in &blocks[s].preds {
            let pi = p as usize;
            if pi < s
                && keep_early[pi]
                && !blocks[pi].cold
                && !(detours.contains(pi) && !detours.contains(s))
                && blocks[pi].loop_depth >= d
            {
                warm_preds_at_depth[s] += 1;
            }
        }
    }
    let mut unplaced_warm_preds = warm_preds_at_depth.clone();
    let is_deferred_merge =
        |s: usize, cur_b: usize, placed: &[bool], unplaced_warm: &[u32]| -> bool {
            let d = blocks[s].loop_depth;
            if blocks[s].cold
                || is_loop_header[s]
                || d > blocks[cur_b].loop_depth
                || warm_preds_at_depth[s] <= 1
                || unplaced_warm[s] == 0
            {
                return false;
            }
            if d > 0
                && is_direct_backedge_or_latch[s]
                && is_unconditional_backedge(s)
                && blocks[s].preds.iter().all(|&p| {
                    let pi = p as usize;
                    pi == cur_b
                        || placed[pi]
                        || has_loop_exit_or_call[pi]
                        || blocks[pi].loop_depth > d
                        || (blocks[pi].ir.is_none()
                            && blocks[pi].preds.len() == 1
                            && (has_loop_exit_or_call[blocks[pi].preds[0] as usize]
                                || blocks[blocks[pi].preds[0] as usize].loop_depth > d))
                })
            {
                return false;
            }
            let branch_for_cur = if blocks[cur_b].loop_depth == d && blocks[cur_b].succs.len() >= 2
            {
                Some(cur_b)
            } else if blocks[cur_b].ir.is_none() && blocks[cur_b].preds.len() == 1 {
                let p = blocks[cur_b].preds[0] as usize;
                (blocks[p].loop_depth == d && blocks[p].succs.len() >= 2).then_some(p)
            } else {
                None
            };
            if d > 0
                && is_direct_backedge_or_latch[s]
                && is_unconditional_backedge(s)
                && ir_is_small[s]
                && let Some(br) = branch_for_cur
                && blocks[br].succs.iter().all(|&alt| {
                    let ai = alt as usize;
                    ai == cur_b
                        || ai == s
                        || (edge_weights.get(&(br as u32, alt)).copied().unwrap_or(0) == 0
                            && has_loop_exit_or_call[ai]
                            && !(is_direct_backedge_or_latch[ai]
                                || (blocks[ai].preds.len() == 1
                                    && blocks[ai].succs.len() == 1
                                    && blocks[ai].succs[0] == s as u32
                                    && ir_is_small[ai]
                                    && !has_loop_exit_or_call[ai])))
                })
            {
                return false;
            }
            if d > 0
                && cur_b != s
                && skip_call_merge[s]
                && blocks[s].preds.iter().all(|&p| {
                    let pi = p as usize;
                    pi == cur_b
                        || placed[pi]
                        || blocks[pi].cold
                        || in_call_detour[pi]
                        || (blocks[pi].ir.is_none()
                            && blocks[pi].preds.len() == 1
                            && in_call_detour[blocks[pi].preds[0] as usize])
                })
            {
                return false;
            }
            let cur_in_w = if cur_b == s { 0 } else { max_in_weight_of[cur_b] };
            if cur_in_w == 0 {
                return true;
            }
            blocks[s].preds.iter().any(|&p| {
                let pi = p as usize;
                pi < s
                    && !placed[pi]
                    && keep_early[pi]
                    && !blocks[pi].cold
                    && !(detours.contains(pi) && !detours.contains(s))
                    && blocks[pi].loop_depth >= d
                    && max_in_weight_of[pi] >= cur_in_w
            })
        };

    // 4. Greedy hot-trace placement over `keep_early` using an incremental ready frontier.
    let mut idom_children: Vec<Vec<usize>> = vec![Vec::new(); mcount];
    for b in 1..mcount {
        idom_children[idom[b] as usize].push(b);
    }
    let mut placed = vec![false; mcount];
    let mut placed_pred_count = vec![0u32; mcount];
    let mut placed_max_in_w = vec![0u32; mcount];
    let mut in_ready = vec![false; mcount];
    let mut ready: Vec<usize> = Vec::with_capacity(32);
    let mut new_order: Vec<usize> = Vec::with_capacity(mcount);

    let on_place = |just_placed: usize,
                    placed: &[bool],
                    placed_pred_count: &mut [u32],
                    placed_max_in_w: &mut [u32],
                    unplaced_warm: &mut [u32],
                    in_ready: &mut [bool],
                    ready: &mut Vec<usize>| {
        let jp_d = blocks[just_placed].loop_depth;
        let jp_warm = keep_early[just_placed] && !blocks[just_placed].cold;
        let jp_detour = detours.contains(just_placed);
        for &s in &blocks[just_placed].succs {
            let s = s as usize;
            placed_pred_count[s] += 1;
            if let Some(&w) = edge_weights.get(&(just_placed as u32, s as u32))
                && w > placed_max_in_w[s]
            {
                placed_max_in_w[s] = w;
            }
            if jp_warm
                && just_placed < s
                && jp_d >= blocks[s].loop_depth
                && !(jp_detour && !detours.contains(s))
            {
                unplaced_warm[s] = unplaced_warm[s].saturating_sub(1);
            }
            if keep_early[s] && !placed[s] && !in_ready[s] && placed[idom[s] as usize] {
                in_ready[s] = true;
                ready.push(s);
            }
        }
        for &c in &idom_children[just_placed] {
            if keep_early[c] && !placed[c] && !in_ready[c] && placed_pred_count[c] > 0 {
                in_ready[c] = true;
                ready.push(c);
            }
        }
    };

    placed[0] = true;
    new_order.push(0);
    on_place(
        0,
        &placed,
        &mut placed_pred_count,
        &mut placed_max_in_w,
        &mut unplaced_warm_preds,
        &mut in_ready,
        &mut ready,
    );
    let mut cur = 0usize;

    while new_order.len() < early_count {
        let cur_depth = blocks[cur].loop_depth;
        let has_ready_in_cur_loop =
            cur_depth > 0 && ready.iter().any(|&b| blocks[b].loop_depth >= cur_depth);
        let has_ready_warm_non_exit = ready
            .iter()
            .any(|&b| !blocks[b].cold && !detours.contains(b) && !is_ret_exit[b]);

        let next_on_trace = blocks[cur]
            .succs
            .iter()
            .map(|&s| s as usize)
            .filter(|&s| in_ready[s])
            .filter(|&s| !(has_ready_in_cur_loop && blocks[s].loop_depth < cur_depth))
            .max_by_key(|&s| {
                let w = edge_weights.get(&(cur as u32, s as u32)).copied().unwrap_or(0);
                let in_loop = cur_depth > 0 && blocks[s].loop_depth >= cur_depth;
                let defer_merge =
                    w == 0 && is_deferred_merge(s, cur, &placed, &unplaced_warm_preds);
                let defer_ret = w == 0 && has_ready_warm_non_exit && is_ret_exit[s];
                let is_triangle_arm = blocks[s].preds.len() == 1
                    && blocks[s].succs.len() == 1
                    && blocks[s].succs[0] != cur as u32
                    && blocks[cur].succs.contains(&blocks[s].succs[0]);
                let waits_for_merge = w == 0
                    && cur_depth == 0
                    && blocks[s].ir.is_none()
                    && blocks[s].succs.iter().any(|&t| {
                        placed[t as usize]
                            || is_deferred_merge(t as usize, s, &placed, &unplaced_warm_preds)
                    });
                let in_loop_unweighted = w == 0 && in_loop;
                let exits_past_cur = blocks[s].loop_depth > cur_depth
                    && blocks[s]
                        .succs
                        .iter()
                        .any(|&t| blocks[t as usize].loop_depth < cur_depth);
                let loop_detour =
                    in_loop_unweighted && (has_loop_exit_or_call[s] || exits_past_cur);
                let loop_latch = in_loop_unweighted
                    && blocks[s].loop_depth == cur_depth
                    && is_unconditional_backedge(s);
                (
                    !blocks[s].cold,
                    w,
                    in_loop,
                    !defer_ret,
                    !defer_merge,
                    avoid_call_detour_arm[cur] != Some(s),
                    !is_leaf_exit(s),
                    !loop_detour,
                    blocks[s].loop_depth,
                    loop_latch,
                    (
                        !detours.avoids(cur, s),
                        !waits_for_merge,
                        is_triangle_arm,
                        std::cmp::Reverse(s),
                    ),
                )
            })
            .filter(|&s| {
                let w = edge_weights.get(&(cur as u32, s as u32)).copied().unwrap_or(0);
                w > 0
                    || !(is_deferred_merge(s, cur, &placed, &unplaced_warm_preds)
                        || (has_ready_warm_non_exit && is_ret_exit[s]))
            });

        let chosen = if let Some(s) = next_on_trace {
            s
        } else {
            let latch_pred = if cur_depth > 0
                && blocks[cur].ir.is_none()
                && blocks[cur].preds.len() == 1
                && blocks[cur].succs.len() == 1
                && placed[blocks[cur].succs[0] as usize]
            {
                Some(blocks[cur].preds[0] as usize)
            } else if cur_depth > 0
                && blocks[cur].succs.iter().any(|&s| {
                    placed[s as usize] && blocks[s as usize].loop_depth >= cur_depth
                })
                && blocks[cur]
                    .succs
                    .iter()
                    .any(|&s| !placed[s as usize] && !blocks[s as usize].cold)
            {
                Some(cur)
            } else {
                None
            };
            ready
                .iter()
                .copied()
                .max_by_key(|&b| {
                    let stay_in_loop = cur_depth > 0 && blocks[b].loop_depth >= cur_depth;
                    let is_latch_exit = latch_pred
                        .is_some_and(|lp| blocks[lp].succs.contains(&(b as u32)));
                    let max_in_w = placed_max_in_w[b];
                    let defer_merge =
                        max_in_w == 0 && is_deferred_merge(b, b, &placed, &unplaced_warm_preds);
                    let defer_ret = max_in_w == 0 && is_ret_exit[b];
                    (
                        stay_in_loop,
                        !blocks[b].cold,
                        is_latch_exit,
                        max_in_w,
                        !defer_ret,
                        !defer_merge,
                        !is_leaf_exit(b),
                        blocks[b].loop_depth,
                        !detours.contains(b),
                        std::cmp::Reverse(b),
                    )
                })
                .expect("keep_early always has a ready unplaced block")
        };

        placed[chosen] = true;
        in_ready[chosen] = false;
        if let Some(pos) = ready.iter().position(|&x| x == chosen) {
            ready.swap_remove(pos);
        }
        new_order.push(chosen);
        on_place(
            chosen,
            &placed,
            &mut placed_pred_count,
            &mut placed_max_in_w,
            &mut unplaced_warm_preds,
            &mut in_ready,
            &mut ready,
        );
        cur = chosen;
    }

    append_cold_traces(blocks, &idom, &mut placed, &mut new_order);
    apply_block_order(blocks, &new_order, remap);
}

/// Fast `O(B + E)` loop-contiguous DFS + cold-trace sink for giant (>512-block) functions.
fn optimize_large_rpo_layout(blocks: &mut Vec<MBlockInfo>, idom: &[u32], remap: &mut [u32]) {
    let mcount = blocks.len();
    let mut lvis = vec![false; mcount];
    let mut lpost: Vec<usize> = Vec::with_capacity(mcount);
    let mut lst: Vec<(usize, Vec<usize>, usize)> = Vec::with_capacity(mcount);
    let sorted_succs = |b: usize, blks: &[MBlockInfo]| -> Vec<usize> {
        let mut ss: Vec<usize> = blks[b].succs.iter().map(|&s| s as usize).collect();
        ss.sort_by_key(|&s| (!blks[s].cold, blks[s].loop_depth));
        ss
    };
    lvis[0] = true;
    lst.push((0, sorted_succs(0, blocks), 0));
    while let Some(&mut (b, ref ss, ref mut idx)) = lst.last_mut() {
        if *idx < ss.len() {
            let s = ss[*idx];
            *idx += 1;
            if !lvis[s] {
                lvis[s] = true;
                lst.push((s, sorted_succs(s, blocks), 0));
            }
        } else {
            lpost.push(b);
            lst.pop();
        }
    }
    lpost.reverse();
    let idom_after = if lpost.len() == mcount {
        apply_block_order(blocks, &lpost, remap);
        let d = dominators(blocks);
        for blk in blocks.iter_mut() {
            blk.loop_depth = 0;
        }
        compute_loop_depth_with_idom(blocks, &d);
        d
    } else {
        idom.to_vec()
    };

    let mut keep_early = vec![false; mcount];
    keep_early[0] = true;
    let mark_dom_chain = |mut cur: usize, keep: &mut [bool], idom: &[u32]| {
        while !keep[cur] {
            keep[cur] = true;
            if cur == 0 {
                break;
            }
            cur = idom[cur] as usize;
        }
    };
    for (b, blk) in blocks.iter().enumerate().take(mcount) {
        if !blk.cold {
            mark_dom_chain(b, &mut keep_early, &idom_after);
        }
    }
    for b in (1..mcount).rev() {
        if keep_early[b] {
            let has_earlier = blocks[b]
                .preds
                .iter()
                .any(|&p| (p as usize) < b && keep_early[p as usize]);
            if !has_earlier
                && let Some(p_min) = blocks[b]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&p| (p as usize) < b)
                    .min()
            {
                mark_dom_chain(p_min as usize, &mut keep_early, &idom_after);
            }
        }
    }
    if (1..mcount).any(|b| !keep_early[b]) {
        let mut order = Vec::with_capacity(mcount);
        let mut placed = vec![false; mcount];
        for b in 0..mcount {
            if keep_early[b] {
                placed[b] = true;
                order.push(b);
            }
        }
        append_cold_traces(blocks, &idom_after, &mut placed, &mut order);
        apply_block_order(blocks, &order, remap);
    }
}

fn apply_block_order(blocks: &mut Vec<MBlockInfo>, new_order: &[usize], remap: &mut [u32]) {
    let mcount = blocks.len();
    if !new_order.iter().enumerate().any(|(i, &old)| i != old) {
        return;
    }
    let mut order_remap = vec![0u32; mcount];
    let mut moved: Vec<Option<MBlockInfo>> = blocks.drain(..).map(Some).collect();
    for (new_idx, &old_b) in new_order.iter().enumerate() {
        order_remap[old_b] = new_idx as u32;
        blocks.push(moved[old_b].take().unwrap());
    }
    for blk in blocks.iter_mut() {
        for s in &mut blk.succs {
            *s = order_remap[*s as usize];
        }
        blk.preds.clear();
    }
    for i in 0..blocks.len() {
        let ss = blocks[i].succs.clone();
        for s in ss {
            blocks[s as usize].preds.push(i as u32);
        }
    }
    for r in remap.iter_mut() {
        *r = order_remap[*r as usize];
    }
    debug_assert!(
        (1..blocks.len()).all(|b| blocks[b].preds.iter().any(|&p| (p as usize) < b)),
        "hot-trace CFG layout must preserve valid RPO"
    );
}

#[cfg(test)]
mod tests {
    use wz_ir::{ICmpPred, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::cfg::MachCfg;

    #[test]
    fn branch_weights_place_hot_arm_immediately_and_sink_cold_arm() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("weighted", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let (bb_entry, bb_rare, bb_hot, bb_merge) = {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_rare = fb.create_block();
            let bb_hot = fb.create_block();
            let bb_merge = fb.create_block();
            let x = fb.param(0);

            fb.switch_to_block(bb_entry);
            let z = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, x, z);
            // Put `bb_rare` first in terminator order, but give `bb_hot` 99.9% weight!
            fb.branch(cond, bb_rare, bb_hot);
            fb.func_mut().branch_weights.push((bb_entry, 1, 1000));

            fb.switch_to_block(bb_rare);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r1 = fb.add(x, c1);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_hot);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.add(x, c2);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let (_, v) = fb.phi(TypeId::I64, &[(bb_rare, r1), (bb_hot, r2)]);
            fb.ret(&[v]);
            fb.finish();
            (bb_entry, bb_rare, bb_hot, bb_merge)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_entry = cfg.map_block(bb_entry).unwrap();
        let m_hot = cfg.map_block(bb_hot).unwrap();
        let m_merge = cfg.map_block(bb_merge).unwrap();
        let m_rare = cfg.map_block(bb_rare).unwrap();

        assert_eq!(m_entry, 0);
        assert_eq!(m_hot, 1, "hot arm must follow entry directly");
        assert!(m_merge < m_rare, "cold <1% arm must be sunk past hot merge");
        assert!(cfg.blocks[m_rare as usize].cold);
    }

    #[test]
    fn conditional_exit_latch_stays_after_if_body_and_before_exit() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cond_latch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let (hdr, body, latch, exit) = {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (s_phi, s) = fb.phi(TypeId::I64, &[(entry, z)]);
            let is_odd = fb.icmp(ICmpPred::Ne, i, z);
            fb.branch(is_odd, body, latch);

            fb.switch_to_block(body);
            let s1 = fb.add(s, i);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, s2) = fb.phi(TypeId::I64, &[(hdr, s), (body, s1)]);
            let i1 = fb.add(i, one);
            let more = fb.icmp(ICmpPred::Slt, i1, n);
            fb.add_phi_incoming(i_phi, latch, i1);
            fb.add_phi_incoming(s_phi, latch, s2);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[s2]);
            fb.finish();
            (hdr, body, latch, exit)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_hdr = cfg.map_block(hdr).unwrap();
        let m_body = cfg.map_block(body).unwrap();
        let m_latch = cfg.map_block(latch).unwrap();
        let m_exit = cfg.map_block(exit).unwrap();

        assert!(m_hdr < m_body, "body must follow header");
        assert!(m_body < m_latch, "conditional-exit latch must stay after body");
        assert!(m_latch < m_exit, "conditional-exit latch must sit immediately before exit");
    }

    #[test]
    fn outer_conditional_latch_stays_after_inner_loop() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nested_latch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let (outer_hdr, inner_hdr, outer_latch, exit) = {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let inner_hdr = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (s_phi, s) = fb.phi(TypeId::I64, &[(entry, z)]);
            let has_inner = fb.icmp(ICmpPred::Sgt, i, z);
            fb.branch(has_inner, inner_hdr, outer_latch);

            fb.switch_to_block(inner_hdr);
            let (j_phi, j) = fb.phi(TypeId::I64, &[(outer_hdr, z)]);
            let (sj_phi, sj) = fb.phi(TypeId::I64, &[(outer_hdr, s)]);
            let sj1 = fb.add(sj, j);
            let j1 = fb.add(j, one);
            let j_more = fb.icmp(ICmpPred::Slt, j1, i);
            fb.add_phi_incoming(j_phi, inner_hdr, j1);
            fb.add_phi_incoming(sj_phi, inner_hdr, sj1);
            fb.branch(j_more, inner_hdr, outer_latch);

            fb.switch_to_block(outer_latch);
            let (_, s_out) = fb.phi(TypeId::I64, &[(outer_hdr, s), (inner_hdr, sj1)]);
            let i1 = fb.add(i, one);
            let i_more = fb.icmp(ICmpPred::Slt, i1, n);
            fb.add_phi_incoming(i_phi, outer_latch, i1);
            fb.add_phi_incoming(s_phi, outer_latch, s_out);
            fb.branch(i_more, outer_hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[s_out]);
            fb.finish();
            (outer_hdr, inner_hdr, outer_latch, exit)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_outer_hdr = cfg.map_block(outer_hdr).unwrap();
        let m_inner_hdr = cfg.map_block(inner_hdr).unwrap();
        let m_outer_latch = cfg.map_block(outer_latch).unwrap();
        let m_exit = cfg.map_block(exit).unwrap();

        assert!(m_outer_hdr < m_inner_hdr);
        assert!(
            m_inner_hdr < m_outer_latch,
            "outer conditional latch must stay after inner loop"
        );
        assert!(m_outer_latch < m_exit);
    }

    #[test]
    fn unconditional_latch_still_places_early_before_call_detour() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let helper = mb.declare_function("rare_helper", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let fid = mb.declare_function("scan_loop", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let (hdr, call_detour, latch) = {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let call_detour = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let done = fb.icmp(ICmpPred::Sge, i, n);
            let check = fb.create_block();
            fb.branch(done, exit, check);

            fb.switch_to_block(check);
            let hit = fb.icmp(ICmpPred::Eq, i, one);
            fb.branch(hit, call_detour, latch);

            fb.switch_to_block(call_detour);
            let _ = fb.call(helper, &[i], TypeId::I64, None, None);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let i1 = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, i1);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
            (hdr, call_detour, latch)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_hdr = cfg.map_block(hdr).unwrap();
        let m_call = cfg.map_block(call_detour).unwrap();
        let m_latch = cfg.map_block(latch).unwrap();

        assert!(m_hdr < m_latch);
        assert!(
            m_latch < m_call,
            "unconditional backedge latch should stay before call detour"
        );
    }

    #[test]
    fn unrolled_loop_before_shared_scalar_tail_stays_in_forward_order() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("unrolled_tail", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let (unrolled_hdr, scalar_join, scalar_hdr, outer_latch) = {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let scalar_init = fb.create_block();
            let unrolled_pre = fb.create_block();
            let unrolled_hdr = fb.create_block();
            let unrolled_exit = fb.create_block();
            let scalar_join = fb.create_block();
            let scalar_hdr = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let four = fb.const_int(TypeId::I64, 4);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (oi_phi, oi) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, z)]);
            let big = fb.icmp(ICmpPred::Sgt, n, four);
            // Put `scalar_init` first in terminator order so RPO visits it before `unrolled_pre`.
            fb.branch(big, scalar_init, unrolled_pre);

            fb.switch_to_block(scalar_init);
            fb.jump(scalar_join);

            fb.switch_to_block(unrolled_pre);
            fb.jump(unrolled_hdr);

            fb.switch_to_block(unrolled_hdr);
            let (uk_phi, uk) = fb.phi(TypeId::I64, &[(unrolled_pre, z)]);
            let (us_phi, us) = fb.phi(TypeId::I64, &[(unrolled_pre, acc)]);
            let uk1 = fb.add(uk, four);
            let us1 = fb.add(us, uk);
            let u_more = fb.icmp(ICmpPred::Slt, uk1, n);
            fb.add_phi_incoming(uk_phi, unrolled_hdr, uk1);
            fb.add_phi_incoming(us_phi, unrolled_hdr, us1);
            fb.branch(u_more, unrolled_hdr, unrolled_exit);

            fb.switch_to_block(unrolled_exit);
            fb.jump(scalar_join);

            fb.switch_to_block(scalar_join);
            let (_, sj_k) = fb.phi(TypeId::I64, &[(scalar_init, z), (unrolled_exit, uk1)]);
            let (_, sj_s) = fb.phi(TypeId::I64, &[(scalar_init, acc), (unrolled_exit, us1)]);
            fb.jump(scalar_hdr);

            fb.switch_to_block(scalar_hdr);
            let (sk_phi, sk) = fb.phi(TypeId::I64, &[(scalar_join, sj_k)]);
            let (ss_phi, ss) = fb.phi(TypeId::I64, &[(scalar_join, sj_s)]);
            let sk1 = fb.add(sk, one);
            let ss1 = fb.add(ss, sk);
            let s_more = fb.icmp(ICmpPred::Slt, sk1, n);
            fb.add_phi_incoming(sk_phi, scalar_hdr, sk1);
            fb.add_phi_incoming(ss_phi, scalar_hdr, ss1);
            fb.branch(s_more, scalar_hdr, outer_latch);

            fb.switch_to_block(outer_latch);
            let oi1 = fb.add(oi, one);
            let o_more = fb.icmp(ICmpPred::Slt, oi1, n);
            fb.add_phi_incoming(oi_phi, outer_latch, oi1);
            fb.add_phi_incoming(acc_phi, outer_latch, ss1);
            fb.branch(o_more, outer_hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[ss1]);
            fb.finish();
            (unrolled_hdr, scalar_join, scalar_hdr, outer_latch)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_unrolled = cfg.map_block(unrolled_hdr).unwrap();
        let m_join = cfg.map_block(scalar_join).unwrap();
        let m_scalar = cfg.map_block(scalar_hdr).unwrap();
        let m_latch = cfg.map_block(outer_latch).unwrap();

        assert!(
            m_unrolled < m_join && m_join < m_scalar && m_scalar < m_latch,
            "unrolled loop ({m_unrolled}) must precede shared scalar tail ({m_join} -> {m_scalar}) and outer latch ({m_latch})"
        );
    }
}
