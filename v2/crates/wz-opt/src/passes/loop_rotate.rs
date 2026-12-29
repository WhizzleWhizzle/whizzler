//! Simple loop rotation pass converting top-tested natural loops into
//! bottom-tested loops with a single conditional backedge branch per iteration.
//!
//! For a natural loop with header `H`, single outside preheader `P -> H`,
//! single in-loop latch `L -> H`, single-predecessor body `H -> B`, and exit `H -> E`:
//!
//! - Duplicates `H`'s small pure/load header condition (`<= 16` non-phi insts) into
//!   both `P` (guard branch to `B` or `E`) and `L` (bottom-tested latch branch to `B` or `E`).
//! - Moves `H`'s `Phi` nodes into `B` (keeping their `ValueId`s intact).
//! - Updates `exit_bb` `Phi` nodes (and inserts exit `Phi`s for any `H` phi used outside
//!   the loop when `E` is a dedicated exit).
//! - Leaves `H` unreachable so `CfgSimplifyPass` prunes it cleanly.

mod first_flag;
mod unroll;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, ValueFlags, ValueId};
use wz_target::OptLevel;

use crate::Tier;

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{for_each_inst_value_use, replace_use_in_inst, unlink_inst_clean};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Maximum number of non-phi instructions in a loop header eligible for rotation.
const MAX_HEADER_INSTS: usize = 16;

/// Rotates simple top-tested loops into bottom-tested loops (`-O2`/`-O3`).
#[derive(Copy, Clone, Debug, Default)]
pub struct LoopRotatePass;

impl FunctionPass for LoopRotatePass {
    fn name(&self) -> &'static str {
        "loop-rotate"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg_opt.level, OptLevel::Default | OptLevel::Aggressive)
            || func.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // Every rotatable loop requires a latch block ending in an unconditional `Jump`,
        // while `-O3` first-flag peeling also handles already-rotated `Branch`-latch loops.
        let mut has_jump = (0..func.blocks.len()).any(|bi| {
            let last = func.blocks[bi].last_inst;
            last.is_valid() && func.insts[last.index()].op == Opcode::Jump
        });
        if !has_jump && cfg_opt.level != OptLevel::Aggressive {
            return Ok(PreservedAnalyses::ALL);
        }
        if !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func)) {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut any_changed = false;
        if cfg_opt.level == OptLevel::Aggressive {
            let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
            // Only disjoint innermost loops are eligible. Their rewritten
            // edges stay local, and only the two comparisons need use counts.
            let mut counts = None;
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && !func.blocks[lp.header.index()].cold
                    && combine_loop_bounds(func, cfg, dom, lp, &mut counts).is_some()
                {
                    any_changed = true;
                }
            }
            if any_changed {
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            // Expand only small scalar counter loops left by the vectorizers.
            // Their original top test still gives us the exact trip bound.
            let has_large_candidate = cfg_opt.cold_tier_enabled && {
                let (_, _, loops) = analyses.cfg_dom_loops(func);
                loops.loops.iter().any(|lp| {
                    lp.children.is_empty()
                        && !func.blocks[lp.header.index()].cold
                        && lp
                            .blocks
                            .iter()
                            .map(|&bb| func.block_insts(bb).count())
                            .sum::<usize>()
                            > 20
                })
            };
            let mut expanded = 0;
            if has_large_candidate {
                let (cfg, dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                for lp in &loops.loops {
                    let loop_body_insts: usize = lp
                        .blocks
                        .iter()
                        .map(|&bb| func.block_insts(bb).count())
                        .sum();
                    if lp.children.is_empty()
                        && !func.blocks[lp.header.index()].cold
                        && (cold_tiers.tier(lp.header) == Tier::Hot || loop_body_insts <= 20)
                        && unroll::counter_loop(func, cfg, dom, lp).is_some()
                    {
                        expanded += 1;
                        if expanded == 8 {
                            break;
                        }
                    }
                }
            } else {
                let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
                for lp in &loops.loops {
                    if lp.children.is_empty()
                        && !func.blocks[lp.header.index()].cold
                        && unroll::counter_loop(func, cfg, dom, lp).is_some()
                    {
                        expanded += 1;
                        if expanded == 8 {
                            break;
                        }
                    }
                }
            }
            if expanded != 0 {
                any_changed = true;
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            // Peel 1 iteration off small innermost loops carrying a constant `first`-flag
            // `Phi` (e.g. `let mut first = true; for v in arr { if !first { write(','); } first = false; ... }`)
            // so the main loop's flag becomes constant `C1` and `CfgSimplifyPass` deletes the branch.
            if !crate::optimize_for_size(cfg_opt.level)
                && !func.meta.cold
                && !is_fmt_debug_display_name(&func.name)
            {
                for _ in 0..4 {
                    // Check cheap structural + flag-Phi eligibility on borrowed analyses BEFORE
                    // cloning CfgInfo/DomTree/LoopForest or computing ColdTierMap.
                    let has_peel_candidate = {
                        let (cfg_ref, _dom_ref, loops_ref) = analyses.cfg_dom_loops(func);
                        !loops_ref.loops.is_empty()
                            && loops_ref
                                .loops
                                .iter()
                                .any(|lp| loop_has_first_flag_phi_shape(func, cfg_ref, lp))
                    };
                    if !has_peel_candidate {
                        break;
                    }
                    let (cfg, dom, loops, cold_tiers) = if cfg_opt.cold_tier_enabled {
                        let (cfg_ref, dom_ref, loops_ref, cold_ref) =
                            analyses.cfg_dom_loops_cold_tiers(func, module);
                        let any_warm = loops_ref.loops.iter().any(|lp| {
                            cold_ref.tier(lp.header) != Tier::Cold
                                && loop_has_first_flag_phi_shape(func, cfg_ref, lp)
                        });
                        if !any_warm {
                            break;
                        }
                        (
                            cfg_ref.clone(),
                            dom_ref.clone(),
                            loops_ref.clone(),
                            Some(cold_ref.clone()),
                        )
                    } else {
                        let (cfg_ref, dom_ref, loops_ref) = analyses.cfg_dom_loops(func);
                        (cfg_ref.clone(), dom_ref.clone(), loops_ref.clone(), None)
                    };
                    let mut peeled = false;
                    for lp in &loops.loops {
                        if cold_tiers
                            .as_ref()
                            .is_some_and(|ct| ct.tier(lp.header) == Tier::Cold)
                        {
                            continue;
                        }
                        if loop_has_first_flag_phi_shape(func, &cfg, lp)
                            && peel_first_iteration_flag_loop(func, &cfg, &dom, lp)
                        {
                            peeled = true;
                            any_changed = true;
                            func.recompute_cfg();
                            analyses.invalidate(PreservedAnalyses::NONE);
                            has_jump = true;
                            break;
                        }
                    }
                    if !peeled {
                        break;
                    }
                }
            }
        }
        if !has_jump {
            return if any_changed {
                Ok(PreservedAnalyses::NONE)
            } else {
                Ok(PreservedAnalyses::ALL)
            };
        }
        // Iterate a bounded number of times so nested/consecutive loops rotate cleanly.
        for _ in 0..16 {
            // Check cheap structural rotation eligibility on borrowed analyses BEFORE
            // computing PostDomTree/ColdTierMap or cloning CfgInfo/DomTree/LoopForest.
            let has_candidate = {
                let (cfg_ref, _dom_ref, loops_ref) = analyses.cfg_dom_loops(func);
                !loops_ref.loops.is_empty()
                    && loops_ref.loops.iter().any(|lp| {
                        !func.blocks[lp.header.index()].cold
                            && loop_has_rotatable_shape(func, cfg_ref, &lp.blocks, lp.header)
                    })
            };
            if !has_candidate {
                break;
            }
            let (cfg, dom, mut loops, cold_tiers) = if cfg_opt.cold_tier_enabled {
                let (cfg_ref, dom_ref, loops_ref, cold_ref) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let has_non_cold_loop = loops_ref.loops.iter().any(|lp| {
                    !func.blocks[lp.header.index()].cold
                        && cold_ref.tier(lp.header) != Tier::Cold
                        && loop_has_rotatable_shape(func, cfg_ref, &lp.blocks, lp.header)
                });
                if !has_non_cold_loop {
                    break;
                }
                (
                    cfg_ref.clone(),
                    dom_ref.clone(),
                    loops_ref.clone(),
                    Some(cold_ref.clone()),
                )
            } else {
                let (cfg_ref, dom_ref, loops_ref) = analyses.cfg_dom_loops(func);
                (cfg_ref.clone(), dom_ref.clone(), loops_ref.clone(), None)
            };

            let mut rotated_one = false;
            // Spend the bounded rotation budget on the most deeply nested
            // loops first. Only the ordered list is used below, not loop IDs.
            if loops.loops.len() > 8 {
                loops.loops.sort_by_key(|lp| std::cmp::Reverse(lp.depth));
            }
            for lp in &loops.loops {
                if func.blocks[lp.header.index()].cold
                    || cold_tiers
                        .as_ref()
                        .is_some_and(|ct| ct.tier(lp.header) == Tier::Cold)
                {
                    continue;
                }
                if try_rotate_loop(func, &cfg, &dom, &lp.blocks, lp.header) {
                    rotated_one = true;
                    any_changed = true;
                    func.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    break;
                }
            }
            if !rotated_one {
                break;
            }
        }

        // Post-rotation cleanups: fuse final-update + single-pred latch guard blocks and
        // thread integer reduction Phis through single-pred exit trampolines so downstream
        // SIMD/reduction retry sees clean bottom-tested single-exit loops.
        if any_changed || cfg_opt.level == OptLevel::Aggressive {
            let (cfg_ref, dom_ref, loops_ref) = analyses.cfg_dom_loops(func);
            let cfg_c = cfg_ref.clone();
            let dom_c = dom_ref.clone();
            let loops_c = loops_ref.clone();
            if fuse_final_update_and_latch_guards(func, &cfg_c, &loops_c) {
                any_changed = true;
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            let (cfg_ref2, dom_ref2, loops_ref2) = analyses.cfg_dom_loops(func);
            let cfg_c2 = cfg_ref2.clone();
            let dom_c2 = dom_ref2.clone();
            let loops_c2 = loops_ref2.clone();
            if thread_integer_reductions_through_exits(func, &cfg_c2, &dom_c2, &loops_c2) {
                any_changed = true;
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            let _ = dom_c;
        }

        if any_changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[path = "loop_rotate_ext.rs"]
mod loop_rotate_ext;
use loop_rotate_ext::*;


/// Combine consecutive tests of the same unsigned induction variable:
///   if i >= end { exit } else if i >= len { fail } else { work }
/// becomes a single hot check against min(end, len). On leaving the loop
/// test i < end to distinguish failure from completion, including zero trips.
/// The original failure edge still carries exactly the first failing index.
fn combine_loop_bounds(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use crate::passes::util::{const_int_of, rename_phi_pred, value_use_counts};
    use wz_ir::{ICmpPred, TypeId};

    let head = lp.header;
    let pre = lp.preheader?;
    let before = func.blocks[pre.index()].last_inst;
    if func.insts[before.index()].op != Opcode::Jump {
        return None;
    }
    let test = |bb: BlockId| {
        let term = func.blocks[bb.index()].last_inst;
        let br = func.insts[term.index()];
        if br.op != Opcode::Branch {
            return None;
        }
        let id = func.inst_links[term.index()].prev;
        if !id.is_valid() {
            return None;
        }
        let cmp = func.insts[id.index()];
        let [cond, yes, no] = *func.inst_raw_operands(&br) else {
            return None;
        };
        if cmp.op != Opcode::ICmp || cmp.aux != ICmpPred::Ult as u16 || cmp.result.raw() != cond {
            return None;
        }
        let [i, bound] = *func.inst_raw_operands(&cmp) else {
            return None;
        };
        Some((
            term,
            id,
            ValueId::new(i),
            ValueId::new(bound),
            BlockId::new(yes),
            BlockId::new(no),
        ))
    };
    let (ht, hc, i, end, check, exit) = test(head)?;
    if !lp.blocks.contains(&check) || lp.blocks.contains(&exit) || cfg.preds(check) != [head] {
        return None;
    }
    let (ct, cc, j, len, work, fail) = test(check)?;
    if i != j
        || end == len
        || !lp.blocks.contains(&work)
        || work == head
        || work == check
        || lp.blocks.contains(&fail)
        || fail == exit
        || cfg.preds(work) != [check]
        || func.blocks[check.index()].first_inst != cc
        || !defined_loop_limit(func, len)
        || (const_int_of(func, len).is_some() && const_int_of(func, end).is_some())
    {
        return None;
    }
    let ty = func.value_type(i)?;
    if !matches!(ty, TypeId::I32 | TypeId::I64)
        || !func.block_insts(head).any(|id| {
            let v = func.insts[id.index()];
            v.op == Opcode::Phi && v.result == i
        })
    {
        return None;
    }
    for v in [end, len] {
        let meta = func.value_meta(v)?;
        if !meta.flags.contains(ValueFlags::IS_PARAM)
            && !dom.dominates(func.inst_links[meta.def as usize].block, pre)
        {
            return None;
        }
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(func));
    if [hc, cc]
        .iter()
        .any(|id| uses[func.insts[id.index()].result.index()] != 1)
    {
        return None;
    }
    let mut emit = |op, ty, aux, ops: &[u32]| {
        let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        let (ops_start, ops_len) = func.push_operands(ops);
        func.insert_inst_before(
            before,
            Inst {
                op,
                flags: InstFlags::NONE,
                result,
                ops_start,
                ops_len,
                aux,
            },
        );
        result
    };
    let smaller = emit(
        Opcode::ICmp,
        TypeId::I1,
        ICmpPred::Ult as u16,
        &[end.raw(), len.raw()],
    );
    let limit = emit(
        Opcode::Select,
        ty,
        0,
        &[smaller.raw(), end.raw(), len.raw()],
    );
    let hcond = func.insts[hc.index()].result.raw();
    let ccond = func.insts[cc.index()].result.raw();
    for (id, ops) in [
        (hc, &[i.raw(), limit.raw()][..]),
        (ht, &[hcond, work.raw(), check.raw()]),
        (cc, &[i.raw(), end.raw()]),
        (ct, &[ccond, fail.raw(), exit.raw()]),
    ] {
        let (start, len) = func.push_operands(ops);
        func.insts[id.index()].ops_start = start;
        func.insts[id.index()].ops_len = len;
    }
    rename_phi_pred(func, work, check, head);
    rename_phi_pred(func, exit, head, check);
    if let Some((ok, bad)) = func.branch_weight(check) {
        func.set_branch_weight(check, bad, ok);
    }
    Some(())
}

fn is_peelable_loop_op(op: Opcode) -> bool {
    is_duplicable_header_op(op)
        || matches!(
            op,
            Opcode::AddOverflow
                | Opcode::SubOverflow
                | Opcode::MulOverflow
                | Opcode::AddCarry
                | Opcode::SubBorrow
                | Opcode::ExtractResult
                | Opcode::FMin
                | Opcode::FMax
                | Opcode::FRem
                | Opcode::FSqrt
                | Opcode::FCeil
                | Opcode::FFloor
                | Opcode::FTrunc
                | Opcode::FRound
                | Opcode::FCopySign
                | Opcode::Fma
                | Opcode::FPTrunc
                | Opcode::FPExt
                | Opcode::SIToFP
                | Opcode::UIToFP
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::FPToSISat
                | Opcode::FPToUISat
                | Opcode::Store
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::Call
                | Opcode::Invoke
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::Switch
                | Opcode::Return
                | Opcode::Unreachable
                | Opcode::Trap
        )
}

fn is_fmt_debug_display_name(name: &str) -> bool {
    name.contains("::fmt::")
        || ((name.contains("Debug") || name.contains("Display")) && name.contains("fmt"))
}

/// Check the backedge before cloning the function analyses.
fn loop_has_first_flag_phi_shape(
    func: &Function,
    cfg: &CfgInfo,
    lp: &crate::analysis::LoopInfo,
) -> bool {
    let header = lp.header;
    if header.index() == 0
        || !lp.children.is_empty()
        || func.blocks[header.index()].cold
        || lp.blocks.len() > 12
        || lp.blocks.first().copied() != Some(header)
    {
        return false;
    }
    let [latch] = *lp.latches.as_slice() else {
        return false;
    };
    if latch == header {
        return false;
    }
    let hdr_preds = cfg.preds(header);
    if !(2..=4).contains(&hdr_preds.len()) || !hdr_preds.contains(&latch) {
        return false;
    }
    for iid in func.block_insts(header) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        if first_flag::steady(func, cfg, &inst, latch).is_some() {
            return true;
        }
    }
    false
}

/// Peel one iteration so the steady-state flag test folds to a constant.
fn peel_first_iteration_flag_loop(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &crate::analysis::LoopInfo,
) -> bool {
    use crate::passes::util::insert_const_int_before;

    let header = lp.header;
    if header.index() == 0 || !lp.children.is_empty() || lp.blocks.len() > 12 {
        return false;
    }
    let Some(&first_blk) = lp.blocks.first() else {
        return false;
    };
    if first_blk != header {
        return false;
    }
    let [latch] = *lp.latches.as_slice() else { return false; };
    if latch == header { return false; }
    let hdr_preds = cfg.preds(header);
    if !(2..=4).contains(&hdr_preds.len()) || !hdr_preds.contains(&latch) { return false; }
    let mut pre_is_branch = false;
    for &pre in hdr_preds {
        if pre == latch { continue; }
        if dom.dominates(header, pre) || (hdr_preds.len() == 2 && !dom.dominates(pre, header)) {
            return false;
        }
        let last = func.blocks[pre.index()].last_inst;
        if last.is_invalid() { return false; }
        let term = func.insts[last.index()];
        match (term.op, func.inst_raw_operands(&term)) {
            (Opcode::Jump, [to]) if *to == header.raw() => {}
            (Opcode::Branch, [_, t, e]) if (*t == header.raw()) ^ (*e == header.raw()) => {
                pre_is_branch = true;
            }
            _ => return false,
        }
    }

    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let pos_in_loop: FxHashMap<BlockId, usize> = lp
        .blocks
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i))
        .collect();

    // Ensure `lp.blocks[1..]` forms a strict DAG with no external entry edges.
    for &bb in &lp.blocks[1..] {
        for &p in cfg.preds(bb) {
            if !cfg.is_reachable(p) {
                continue;
            }
            let Some(&pi) = pos_in_loop.get(&p) else {
                return false;
            };
            if pi >= pos_in_loop[&bb] {
                return false;
            }
        }
    }

    let mut total_insts = 0usize;
    let mut non_cold_insts = 0usize;
    let mut call_count = 0usize;
    let mut non_cold_call_count = 0usize;
    let mut invoke_count = 0usize;
    let mut switch_count = 0usize;
    let mut loop_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut hdr_phis = Vec::new();
    let mut exit_edges: Vec<(BlockId, BlockId, bool)> = Vec::new(); // (src, dst, is_unwind)

    for &bb in &lp.blocks {
        let blk_is_cold = func.blocks[bb.index()].cold;
        for iid in func.block_insts(bb) {
            total_insts += 1;
            if !blk_is_cold {
                non_cold_insts += 1;
            }
            if non_cold_insts > if pre_is_branch { 48 } else { 72 } || total_insts > if pre_is_branch { 72 } else { 128 } {
                return false;
            }
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                loop_vals.insert(inst.result);
            }
            if inst.op == Opcode::Phi {
                if bb == header {
                    let Some(vl) = first_flag::back(func, &inst, latch) else { return false; };
                    hdr_phis.push((iid, inst.result, vl));
                } else {
                    let ops = func.inst_raw_operands(&inst);
                    for &[p_raw, _] in ops.as_chunks::<2>().0 {
                        if !loop_set.contains(&BlockId::new(p_raw)) {
                            return false;
                        }
                    }
                }
                continue;
            }
            if !is_peelable_loop_op(inst.op) {
                return false;
            }
            if inst.op == Opcode::Call || inst.op == Opcode::Invoke {
                call_count += 1;
                if !blk_is_cold { non_cold_call_count += 1; }
                if (pre_is_branch && non_cold_call_count > 1) || non_cold_call_count > 2 || call_count > 4 { return false; }
                if inst.op == Opcode::Invoke {
                    invoke_count += 1;
                    if invoke_count > 3 {
                        return false;
                    }
                }
                if func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_none_or(|cd| cd.funclet.is_some())
                {
                    return false;
                }
                if inst.op == Opcode::Invoke {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 {
                        return false;
                    }
                    let norm_bb = BlockId::new(ops[0]);
                    let unwind_bb = BlockId::new(ops[1]);
                    if !loop_set.contains(&norm_bb) {
                        exit_edges.push((bb, norm_bb, false));
                    }
                    if loop_set.contains(&unwind_bb) {
                        return false;
                    }
                    exit_edges.push((bb, unwind_bb, true));
                }
            } else if inst.op == Opcode::Branch {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return false;
                }
                for &raw in &ops[1..3] {
                    let dst = BlockId::new(raw);
                    if !loop_set.contains(&dst) {
                        exit_edges.push((bb, dst, false));
                    }
                }
            } else if inst.op == Opcode::Jump {
                let ops = func.inst_raw_operands(&inst);
                if ops.is_empty() {
                    return false;
                }
                let dst = BlockId::new(ops[0]);
                if !loop_set.contains(&dst) {
                    exit_edges.push((bb, dst, false));
                }
            } else if inst.op == Opcode::Switch {
                switch_count += 1;
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 || inst.aux as usize >= func.aux_switches.len() {
                    return false;
                }
                let def_bb = BlockId::new(ops[1]);
                if !loop_set.contains(&def_bb) {
                    exit_edges.push((bb, def_bb, false));
                }
                for &(_, c_bb) in &func.aux_switches[inst.aux as usize].cases {
                    if !loop_set.contains(&c_bb) {
                        exit_edges.push((bb, c_bb, false));
                    }
                }
            }
        }
    }
    if func.aux_calls.len() + call_count > u16::MAX as usize
        || func.aux_switches.len() + switch_count > u16::MAX as usize
    {
        return false;
    }

    // Reject normal exits entering EH pads.
    for &(_, dst, is_unwind) in &exit_edges {
        if !is_unwind
            && func
                .block_insts(dst)
                .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
                .is_some_and(|fi| {
                    let op = func.insts[fi.index()].op;
                    op.is_eh_pad() || op == Opcode::CatchSwitch
                })
        {
            return false;
        }
    }

    // Find a header `Phi` alternating from constant `C0` (`pre`) to constant `C1 != C0` (`latch`)
    // that drives a `Branch` inside the loop body (directly or via up to 3 `ICmp`/`Not`/`Trunc`/`ZExt` hops).
    fn val_depends_on_flag_phi(
        func: &Function,
        v: ValueId,
        phi_val: ValueId,
        depth: u8,
    ) -> bool {
        if v == phi_val {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let Some(cm) = func.value_meta(v) else {
            return false;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(&ci) = func.insts.get(cm.def as usize) else {
            return false;
        };
        if !matches!(
            ci.op,
            Opcode::ICmp | Opcode::Not | Opcode::Trunc | Opcode::ZExt
        ) {
            return false;
        }
        let mut hit = false;
        for_each_inst_value_use(func, &ci, |u| {
            if !hit && val_depends_on_flag_phi(func, u, phi_val, depth - 1) {
                hit = true;
            }
        });
        hit
    }

    let mut flag_phi_info = None;
    for &(phi_iid, phi_val, _) in &hdr_phis {
        let phi = &func.insts[phi_iid.index()];
        let Some(c1) = first_flag::steady(func, cfg, phi, latch) else { continue; };
        let drives_branch = lp.blocks.iter().any(|&bb| {
            let last = func.blocks[bb.index()].last_inst;
            if last.is_invalid() {
                return false;
            }
            let term = func.insts[last.index()];
            if term.op != Opcode::Branch {
                return false;
            }
            let Some(&cond_raw) = func.inst_raw_operands(&term).first() else {
                return false;
            };
            val_depends_on_flag_phi(func, ValueId::new(cond_raw), phi_val, 3)
        });
        if drives_branch {
            flag_phi_info = Some((phi_iid, phi_val, c1));
            break;
        }
    }
    let Some((flag_phi_iid, flag_phi_val, flag_c1)) = flag_phi_info else {
        return false;
    };
    let Some(flag_ty) = func.value_type(flag_phi_val) else {
        return false;
    };
    let Some(hdr_first_non_phi) = func
        .block_insts(header)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
    else {
        return false;
    };

    // Collect every dedicated non-EH normal exit block (`cfg.preds(ex_bb) == [ex_src]`)
    // that can receive merge `Phi`s for loop-defined values escaping along that exit edge.
    let mut non_unwind_exits: Vec<(BlockId, BlockId)> = Vec::new();
    for &(src, dst, is_unwind) in &exit_edges {
        if !is_unwind && !non_unwind_exits.contains(&(src, dst)) { non_unwind_exits.push((src, dst)); }
    }
    let dedicated_exits: Vec<(BlockId, BlockId)> = non_unwind_exits.iter().copied().filter(|&(ex_src, ex_bb)| {
        ex_bb.index() != 0 && cfg.preds(ex_bb) == [ex_src] && !func.block_insts(ex_bb).any(|iid| {
            let op = func.insts[iid.index()].op; op.is_eh_pad() || op == Opcode::CatchSwitch
        })
    }).collect();

    let mut escaping_vals: Vec<(BlockId, BlockId, ValueId)> = Vec::new();
    let mut escaping_set: FxHashSet<(BlockId, ValueId)> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) { continue; }
        let bb_dom_exit = dedicated_exits.iter().copied().find(|&(_, ex_bb)| dom.dominates(ex_bb, bb));
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(&inst);
                for &[p_raw, v_raw] in ops.as_chunks::<2>().0 {
                    let pred_bb = BlockId::new(p_raw);
                    let v = ValueId::new(v_raw);
                    if !loop_vals.contains(&v) || loop_set.contains(&pred_bb) { continue; }
                    let Some((ex_src, ex_bb)) = dedicated_exits.iter().copied().find(|&(_, eb)| dom.dominates(eb, pred_bb)) else { return false; };
                    if escaping_set.insert((ex_bb, v)) { escaping_vals.push((ex_src, ex_bb, v)); }
                }
                continue;
            }
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |v| {
                if !loop_vals.contains(&v) { return; }
                let Some((ex_src, ex_bb)) = bb_dom_exit else { bad = true; return; };
                if escaping_set.insert((ex_bb, v)) { escaping_vals.push((ex_src, ex_bb, v)); }
            });
            if bad { return false; }
        }
    }

    // Check `flag_phi`'s preheader/latch constants won't dangle after unlinking.
    // All soundness checks passed! Create peeled blocks.
    let mut peel_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &bb in &lp.blocks {
        let pbb = func.create_block();
        func.blocks[pbb.index()].region = func.blocks[bb.index()].region;
        func.blocks[pbb.index()].cold = func.blocks[bb.index()].cold;
        peel_map.insert(bb, pbb);
    }
    let peel_header = peel_map[&header];
    let peel_latch = peel_map[&latch];

    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &(iid, phi_val, _) in &hdr_phis {
        vmap.insert(phi_val, first_flag::initial(func, iid, latch, peel_header));
    }

    let remap_target = |tgt: BlockId| -> BlockId {
        if tgt == header {
            header
        } else {
            peel_map.get(&tgt).copied().unwrap_or(tgt)
        }
    };

    let mut cloned_body_phis: Vec<(InstId, InstId)> = Vec::new();
    for &bb in &lp.blocks {
        let pbb = peel_map[&bb];
        let src_insts: Vec<InstId> = func.block_insts(bb).collect();
        for src_iid in src_insts {
            let src_inst = func.insts[src_iid.index()];
            if src_inst.op == Opcode::Phi {
                if bb == header {
                    continue;
                }
                let ty = func.value_type(src_inst.result).unwrap();
                let next_id = func.insts.len() as u32;
                let vf = func.values[src_inst.result.index()].flags;
                let keep_f = if vf.contains(ValueFlags::NON_NULL) { ValueFlags::NON_NULL } else { ValueFlags::NONE };
                let new_res = func.alloc_value(next_id, ty, keep_f);
                let new_iid = func.append_inst(
                    pbb,
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result: new_res,
                        ops_start: 0,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                vmap.insert(src_inst.result, new_res);
                cloned_body_phis.push((new_iid, src_iid));
                continue;
            }

            let new_res = if src_inst.result.is_valid() {
                let ty = func.value_type(src_inst.result).unwrap();
                let next_id = func.insts.len() as u32;
                let vf = func.values[src_inst.result.index()].flags;
                let mut keep_f = ValueFlags::NONE;
                if vf.contains(ValueFlags::NON_NULL) { keep_f = keep_f.union(ValueFlags::NON_NULL); }
                if vf.contains(ValueFlags::CONST) { keep_f = keep_f.union(ValueFlags::CONST); }
                func.alloc_value(next_id, ty, keep_f)
            } else {
                ValueId::INVALID
            };
            let mut new_aux = src_inst.aux;
            let (ops_start, ops_len) = match src_inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal => {
                    if src_inst.ops_len == 0 {
                        (src_inst.ops_start, 0)
                    } else {
                        let orig = func.inst_raw_operands(&src_inst).to_vec();
                        func.push_operands(&orig)
                    }
                }
                Opcode::Load => {
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    if let Some(p) = ops.first_mut() {
                        let v = ValueId::new(*p);
                        if let Some(&mv) = vmap.get(&v) {
                            *p = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
                Opcode::Store => {
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    for op in ops.iter_mut().take(2) {
                        let v = ValueId::new(*op);
                        if let Some(&mv) = vmap.get(&v) {
                            *op = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    for op in ops.iter_mut().take(3) {
                        let v = ValueId::new(*op);
                        if let Some(&mv) = vmap.get(&v) {
                            *op = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
                Opcode::Call => {
                    let cd = func.aux_calls[src_inst.aux as usize].clone();
                    new_aux = func.aux_calls.len() as u16;
                    func.aux_calls.push(cd);
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    for op in &mut ops {
                        let v = ValueId::new(*op);
                        if let Some(&mv) = vmap.get(&v) {
                            *op = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
                Opcode::Invoke => {
                    let cd = func.aux_calls[src_inst.aux as usize].clone();
                    new_aux = func.aux_calls.len() as u16;
                    func.aux_calls.push(cd);
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    ops[0] = remap_target(BlockId::new(ops[0])).raw();
                    ops[1] = remap_target(BlockId::new(ops[1])).raw();
                    for op in &mut ops[2..] {
                        let v = ValueId::new(*op);
                        if let Some(&mv) = vmap.get(&v) {
                            *op = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
                Opcode::Jump => {
                    let dst = BlockId::new(func.inst_raw_operands(&src_inst)[0]);
                    func.push_operands(&[remap_target(dst).raw()])
                }
                Opcode::Branch => {
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    let cv = ValueId::new(ops[0]);
                    if let Some(&mv) = vmap.get(&cv) {
                        ops[0] = mv.raw();
                    }
                    ops[1] = remap_target(BlockId::new(ops[1])).raw();
                    ops[2] = remap_target(BlockId::new(ops[2])).raw();
                    func.push_operands(&ops)
                }
                Opcode::Switch => {
                    let mut sw = func.aux_switches[src_inst.aux as usize].clone();
                    for (_, tgt) in &mut sw.cases {
                        *tgt = remap_target(*tgt);
                    }
                    new_aux = func.aux_switches.len() as u16;
                    func.aux_switches.push(sw);
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    let kv = ValueId::new(ops[0]);
                    if let Some(&mv) = vmap.get(&kv) {
                        ops[0] = mv.raw();
                    }
                    ops[1] = remap_target(BlockId::new(ops[1])).raw();
                    func.push_operands(&ops)
                }
                _ => {
                    let mut ops = func.inst_raw_operands(&src_inst).to_vec();
                    for op in &mut ops {
                        let v = ValueId::new(*op);
                        if let Some(&mv) = vmap.get(&v) {
                            *op = mv.raw();
                        }
                    }
                    func.push_operands(&ops)
                }
            };
            func.append_inst(
                pbb,
                Inst {
                    op: src_inst.op,
                    flags: src_inst.flags,
                    result: new_res,
                    ops_start,
                    ops_len,
                    aux: new_aux,
                },
            );
            if src_inst.result.is_valid() {
                vmap.insert(src_inst.result, new_res);
            }
        }
        if let Some((tw, fw)) = func.branch_weight(bb) {
            func.set_branch_weight(pbb, tw, fw);
        }
    }

    // Populate cloned non-header `Phi` operands.
    for (new_iid, src_iid) in cloned_body_phis {
        let orig_ops = func.inst_raw_operands(&func.insts[src_iid.index()]).to_vec();
        let mut new_ops = Vec::with_capacity(orig_ops.len());
        for &[p_raw, v_raw] in orig_ops.as_chunks::<2>().0 {
            let new_p = peel_map[&BlockId::new(p_raw)];
            let v = ValueId::new(v_raw);
            let new_v = vmap.get(&v).copied().unwrap_or(v);
            new_ops.push(new_p.raw());
            new_ops.push(new_v.raw());
        }
        let (ops_start, ops_len) = func.push_operands(&new_ops);
        func.insts[new_iid.index()].ops_start = ops_start;
        func.insts[new_iid.index()].ops_len = ops_len;
    }

    for &pre in hdr_preds {
        if pre != latch {
            crate::passes::util::replace_terminator_target(func, pre, header, peel_header);
        }
    }

    // Append peeled incoming edges to any existing `Phi`s in outside exit/unwind blocks.
    let num_orig_blocks = func.blocks.len() - lp.blocks.len();
    for bi in 0..num_orig_blocks {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_iid in phis {
            let orig_ops = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
            let mut extra = Vec::new();
            for &[p_raw, v_raw] in orig_ops.as_chunks::<2>().0 {
                let p = BlockId::new(p_raw);
                if let Some(&peel_p) = peel_map.get(&p) {
                    let v = ValueId::new(v_raw);
                    let pv = vmap.get(&v).copied().unwrap_or(v);
                    extra.push(peel_p.raw());
                    extra.push(pv.raw());
                }
            }
            if !extra.is_empty() {
                let mut combined = orig_ops;
                combined.extend(extra);
                let (ops_start, ops_len) = func.push_operands(&combined);
                func.insts[phi_iid.index()].ops_start = ops_start;
                func.insts[phi_iid.index()].ops_len = ops_len;
            }
        }
    }

    // Insert exit-merge `Phi`s in each dedicated exit block for its escaping loop values.
    if !escaping_vals.is_empty() {
        let mut exit_remap: FxHashMap<(BlockId, ValueId), ValueId> = FxHashMap::default();
        for &(ex_src, ex_bb, v) in &escaping_vals {
            let peel_ex_src = peel_map[&ex_src];
            let ex_first = func.blocks[ex_bb.index()].first_inst;
            let ty = func.value_type(v).unwrap();
            let pv = vmap.get(&v).copied().unwrap_or(v);
            let next_id = func.insts.len() as u32;
            let ev = func.alloc_value(next_id, ty, ValueFlags::NONE);
            let (ops_start, ops_len) =
                func.push_operands(&[ex_src.raw(), v.raw(), peel_ex_src.raw(), pv.raw()]);
            func.insert_inst_before(
                ex_first,
                Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: ev, ops_start, ops_len, aux: 0 },
            );
            exit_remap.insert((ex_bb, v), ev);
        }
        for bi in 0..num_orig_blocks {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) { continue; }
            let bb_dom_ex = dedicated_exits.iter().copied().find(|&(_, eb)| dom.dominates(eb, bb)).map(|(_, eb)| eb);
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    if exit_remap.values().any(|&ev| ev == inst.result) { continue; }
                    let mut new_ops = func.inst_raw_operands(&inst).to_vec();
                    let mut touched = false;
                    for pair in new_ops.as_chunks_mut::<2>().0 {
                        let pred = BlockId::new(pair[0]);
                        if !loop_set.contains(&pred)
                            && !peel_map.values().any(|&pb| pb == pred)
                            && let Some((_, eb)) = dedicated_exits.iter().copied().find(|&(_, eb)| dom.dominates(eb, pred))
                            && let Some(&ev) = exit_remap.get(&(eb, ValueId::new(pair[1])))
                        {
                            pair[1] = ev.raw();
                            touched = true;
                        }
                    }
                    if touched {
                        let (ops_start, ops_len) = func.push_operands(&new_ops);
                        func.insts[iid.index()].ops_start = ops_start;
                        func.insts[iid.index()].ops_len = ops_len;
                    }
                    continue;
                }
                let Some(eb) = bb_dom_ex else { continue; };
                let mut pairs = Vec::new();
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&ev) = exit_remap.get(&(eb, v)) { pairs.push((v, ev)); }
                });
                for (old_v, new_v) in pairs { replace_use_in_inst(func, iid, old_v, new_v); }
            }
        }
    }

    // Rewrite remaining `header` `Phi`s to receive `(peel_latch, map(vl))` instead of `(pre, vp)`.
    for &(phi_iid, phi_val, vl) in &hdr_phis {
        if phi_val == flag_phi_val {
            continue;
        }
        let peel_vl = vmap.get(&vl).copied().unwrap_or(vl);
        let (ops_start, ops_len) =
            func.push_operands(&[peel_latch.raw(), peel_vl.raw(), latch.raw(), vl.raw()]);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }

    // Materialize `C1` at the top of `header`, replace all steady-state uses of `flag_phi`,
    // and unlink `flag_phi` cleanly.
    let c1_hdr = insert_const_int_before(func, hdr_first_non_phi, flag_ty, flag_c1);
    for &bb in &lp.blocks {
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            if iid == flag_phi_iid {
                continue;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let mut new_ops = func.inst_raw_operands(&inst).to_vec();
                let mut touched = false;
                for pair in new_ops.as_chunks_mut::<2>().0 {
                    if ValueId::new(pair[1]) == flag_phi_val {
                        pair[1] = c1_hdr.raw();
                        touched = true;
                    }
                }
                if touched {
                    let (ops_start, ops_len) = func.push_operands(&new_ops);
                    func.insts[iid.index()].ops_start = ops_start;
                    func.insts[iid.index()].ops_len = ops_len;
                }
            } else {
                replace_use_in_inst(func, iid, flag_phi_val, c1_hdr);
            }
        }
    }
    for bi in 0..num_orig_blocks {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_iid in phis {
            let mut new_ops = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
            let mut touched = false;
            for pair in new_ops.as_chunks_mut::<2>().0 {
                if loop_set.contains(&BlockId::new(pair[0]))
                    && ValueId::new(pair[1]) == flag_phi_val
                {
                    pair[1] = c1_hdr.raw();
                    touched = true;
                }
            }
            if touched {
                let (ops_start, ops_len) = func.push_operands(&new_ops);
                func.insts[phi_iid.index()].ops_start = ops_start;
                func.insts[phi_iid.index()].ops_len = ops_len;
            }
        }
    }
    unlink_inst_clean(func, flag_phi_iid);

    true
}

/// Cheap zero-allocation pre-check mirroring steps 1–4 of [`try_rotate_loop`].
fn loop_has_rotatable_shape(
    func: &Function,
    cfg: &CfgInfo,
    loop_blocks: &[BlockId],
    header: BlockId,
) -> bool {
    if header.index() == 0 {
        return false;
    }
    let preds = cfg.preds(header);
    if preds.len() != 2 {
        return false;
    }
    let (preheader, latch) = match (
        loop_blocks.contains(&preds[0]),
        loop_blocks.contains(&preds[1]),
    ) {
        (false, true) => (preds[0], preds[1]),
        (true, false) => (preds[1], preds[0]),
        _ => return false,
    };
    if latch == header || preheader == header {
        return false;
    }
    let pre_last = func.blocks[preheader.index()].last_inst;
    let latch_last = func.blocks[latch.index()].last_inst;
    let hdr_last = func.blocks[header.index()].last_inst;
    if pre_last.is_invalid() || latch_last.is_invalid() || hdr_last.is_invalid() {
        return false;
    }
    let latch_term = func.insts[latch_last.index()];
    if latch_term.op != Opcode::Jump || BlockId::new(func.inst_raw_operands(&latch_term)[0]) != header
    {
        return false;
    }
    let pre_term = func.insts[pre_last.index()];
    if !matches!(pre_term.op, Opcode::Jump | Opcode::Branch) {
        return false;
    }
    let hdr_term = func.insts[hdr_last.index()];
    if hdr_term.op != Opcode::Branch {
        return false;
    }
    let hdr_ops = func.inst_raw_operands(&hdr_term);
    if hdr_ops.len() < 3 {
        return false;
    }
    let then_bb = BlockId::new(hdr_ops[1]);
    let else_bb = BlockId::new(hdr_ops[2]);
    if then_bb == else_bb {
        return false;
    }
    let (body_bb, exit_bb) = match (
        loop_blocks.contains(&then_bb),
        loop_blocks.contains(&else_bb),
    ) {
        (true, false) => (then_bb, else_bb),
        (false, true) => (else_bb, then_bb),
        _ => return false,
    };
    body_bb != header
        && exit_bb != header
        && exit_bb != preheader
        && exit_bb != latch
        && cfg.preds(body_bb) == [header]
}

fn is_duplicable_header_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::UDiv
            | Opcode::SDiv
            | Opcode::URem
            | Opcode::SRem
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Rotl
            | Opcode::Rotr
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Bswap
            | Opcode::BitRev
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::Popcnt
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Bitcast
            | Opcode::IntToPtr
            | Opcode::PtrToInt
            | Opcode::PtrOffset
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::Load
    )
}

fn try_rotate_loop(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loop_blocks_vec: &[BlockId],
    header: BlockId,
) -> bool {
    // 1. Header must not be the entry block and must have exactly 2 predecessors:
    //    one outside preheader `P` and one in-loop latch `L`.
    if header.index() == 0 {
        return false;
    }
    let loop_set: FxHashSet<BlockId> = loop_blocks_vec.iter().copied().collect();
    let preds = cfg.preds(header);
    if preds.len() != 2 {
        return false;
    }
    let (preheader, latch) = match (loop_set.contains(&preds[0]), loop_set.contains(&preds[1])) {
        (false, true) => (preds[0], preds[1]),
        (true, false) => (preds[1], preds[0]),
        _ => return false,
    };
    if latch == header || preheader == header {
        return false;
    }

    // 2. `latch` must end in an unconditional `Jump(header)`. `preheader` may end in
    //    either `Jump(header)` or a conditional `Branch(cond, then, else)` where exactly
    //    one arm targets `header` (we split that edge with a dedicated preheader block).
    let pre_last = func.blocks[preheader.index()].last_inst;
    let latch_last = func.blocks[latch.index()].last_inst;
    if pre_last.is_invalid() || latch_last.is_invalid() {
        return false;
    }
    let pre_term = func.insts[pre_last.index()];
    let latch_term = func.insts[latch_last.index()];
    if latch_term.op != Opcode::Jump || BlockId::new(func.inst_raw_operands(&latch_term)[0]) != header
    {
        return false;
    }
    let pre_is_branch = match pre_term.op {
        Opcode::Jump => {
            if BlockId::new(func.inst_raw_operands(&pre_term)[0]) != header {
                return false;
            }
            false
        }
        Opcode::Branch => {
            let pops = func.inst_raw_operands(&pre_term);
            if pops.len() < 3 {
                return false;
            }
            let pt = BlockId::new(pops[1]);
            let pf = BlockId::new(pops[2]);
            if (pt == header) != (pf == header) {
                true
            } else {
                return false;
            }
        }
        _ => return false,
    };

    // 3. Header must end in `Branch(cond, then_bb, else_bb)` where one target is inside
    //    the loop (`body_bb != header`) and the other is outside (`exit_bb`).
    let hdr_last = func.blocks[header.index()].last_inst;
    if hdr_last.is_invalid() {
        return false;
    }
    let hdr_term = func.insts[hdr_last.index()];
    if hdr_term.op != Opcode::Branch {
        return false;
    }
    let hdr_term_ops = func.inst_raw_operands(&hdr_term);
    if hdr_term_ops.len() < 3 {
        return false;
    }
    let cond_val = ValueId::new(hdr_term_ops[0]);
    let then_bb = BlockId::new(hdr_term_ops[1]);
    let else_bb = BlockId::new(hdr_term_ops[2]);
    if then_bb == else_bb {
        return false;
    }
    let (body_bb, exit_bb) = match (loop_set.contains(&then_bb), loop_set.contains(&else_bb)) {
        (true, false) => (then_bb, else_bb),
        (false, true) => (else_bb, then_bb),
        _ => return false,
    };
    if body_bb == header || exit_bb == header || exit_bb == preheader || exit_bb == latch {
        return false;
    }

    // 4. `body_bb` must have `header` as its sole predecessor and no existing `Phi`s.
    if cfg.preds(body_bb) != [header] {
        return false;
    }
    for iid in func.block_insts(body_bb) {
        let op = func.insts[iid.index()].op;
        if op == Opcode::Phi || op.is_eh_pad() {
            return false;
        }
    }

    // 5. `exit_bb` must not be an EH pad and must not already have the effective preheader
    //    or `latch` as predecessors (to avoid duplicate `Phi` incoming predecessor entries).
    //    When `pre_is_branch`, a brand-new dedicated preheader block is created so `preheader`
    //    itself may even target `exit_bb` directly on its bypass arm.
    let exit_preds = cfg.preds(exit_bb);
    if (!pre_is_branch && exit_preds.contains(&preheader)) || exit_preds.contains(&latch) {
        return false;
    }
    for iid in func.block_insts(exit_bb) {
        if func.insts[iid.index()].op.is_eh_pad() {
            return false;
        }
    }
    let dedicated_exit = exit_preds.len() == 1 && exit_preds[0] == header;
    let mut other_exit_preds: Vec<BlockId> = Vec::new();
    let mut exit_closed_in_loop = !exit_preds.is_empty();
    for &p in exit_preds {
        if !loop_set.contains(&p) { exit_closed_in_loop = false; break; }
        if p != header {
            if other_exit_preds.contains(&p) { exit_closed_in_loop = false; break; }
            other_exit_preds.push(p);
        }
    }
    let mut trampoline_merge: Option<(BlockId, Vec<BlockId>)> = None;
    if dedicated_exit {
        let efirst = func.blocks[exit_bb.index()].first_inst;
        if efirst.is_valid() && efirst == func.blocks[exit_bb.index()].last_inst && func.insts[efirst.index()].op == Opcode::Jump {
            let mbb = BlockId::new(func.inst_raw_operands(&func.insts[efirst.index()])[0]);
            if mbb != exit_bb && mbb != header && mbb != preheader && mbb != latch && !loop_set.contains(&mbb) && !func.block_insts(mbb).any(|i| func.insts[i.index()].op.is_eh_pad()) {
                let (mut others, mut ok, mut saw_exit) = (Vec::new(), !cfg.preds(mbb).is_empty(), false);
                for &p in cfg.preds(mbb) {
                    if p == exit_bb { if saw_exit { ok = false; break; } saw_exit = true; }
                    else if dom.dominates(body_bb, p) && !others.contains(&p) { others.push(p); }
                    else { ok = false; break; }
                }
                if ok && saw_exit && !others.is_empty() { trampoline_merge = Some((mbb, others)); }
            }
        }
    }
    let merge_bb_opt = trampoline_merge.as_ref().map(|&(m, _)| m);

    // 6. Inspect header instructions: separate `Phi`s from non-phi instructions.
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId, ValueId)> = Vec::new();
    let mut hdr_non_phis: Vec<InstId> = Vec::new();
    let mut hdr_phi_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut hdr_non_phi_vals: FxHashSet<ValueId> = FxHashSet::default();

    for iid in func.block_insts(header) {
        if iid == hdr_last {
            break;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() != 4 {
                return false;
            }
            let (b0, v0) = (BlockId::new(ops[0]), ValueId::new(ops[1]));
            let (b1, v1) = (BlockId::new(ops[2]), ValueId::new(ops[3]));
            let (vp, vl) = if b0 == preheader && b1 == latch {
                (v0, v1)
            } else if b0 == latch && b1 == preheader {
                (v1, v0)
            } else {
                return false;
            };
            hdr_phis.push((iid, inst.result, vp, vl));
            hdr_phi_set.insert(inst.result);
        } else {
            if !is_duplicable_header_op(inst.op) {
                return false;
            }
            // Reject volatile/atomic loads or non-empty aux on loads/ops that aren't trivial.
            if inst.op == Opcode::Load && inst.flags.contains(InstFlags::VOLATILE) {
                return false;
            }
            hdr_non_phis.push(iid);
            if inst.result.is_valid() {
                hdr_non_phi_vals.insert(inst.result);
            }
        }
    }
    if hdr_non_phis.len() > MAX_HEADER_INSTS {
        return false;
    }

    // 7. Verify value-use constraints:
    //    - Non-phi values defined in `header` may be used inside `header`, by non-phi or
    //      in-loop `Phi` instructions inside `loop_set \ {header}` (threaded via a new
    //      `body_bb` `Phi` from `(effective_preheader, latch)`), and by outside uses
    //      dominated by `dedicated_exit` (threaded via a new `exit_bb` `Phi`).
    //    - Non-phi values defined in `header` may NOT be used by `header`'s own `Phi`s
    //      or by outside `Phi`s whose incoming edge is neither `header` (at `exit_bb`)
    //      nor dominated by `dedicated_exit`.
    //    - Track which `header` phis and non-phis need merge `Phi`s in `body_bb` / `exit_bb`.
    let mut phis_used_outside: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_phis_used_in_body: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_phis_used_outside: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let in_loop = loop_set.contains(&bb);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(&inst);
                for &[p_raw, v_raw] in ops.as_chunks::<2>().0 {
                    let pred_bb = BlockId::new(p_raw);
                    let v = ValueId::new(v_raw);
                    if hdr_non_phi_vals.contains(&v) {
                        if bb == header {
                            if pred_bb == latch {
                                non_phis_used_in_body.insert(v);
                            } else {
                                return false;
                            }
                        } else if bb == exit_bb && pred_bb == header {
                            // Handled by Step 2 (splitting `[header, v]` into `[eff_ph, vp]` and `[latch, vl]`).
                        } else if in_loop || loop_set.contains(&pred_bb) {
                            non_phis_used_in_body.insert(v);
                        } else if dedicated_exit && dom.dominates(exit_bb, pred_bb) {
                            non_phis_used_outside.insert(v);
                        } else {
                            return false;
                        }
                    }
                    if !in_loop && hdr_phi_set.contains(&v) {
                        if (bb == exit_bb && pred_bb == header) || dom.dominates(body_bb, pred_bb) {
                        } else if (exit_closed_in_loop && dom.dominates(exit_bb, pred_bb))
                            || merge_bb_opt.is_some_and(|mbb| dom.dominates(mbb, pred_bb))
                        {
                            phis_used_outside.insert(v);
                        } else {
                            return false;
                        }
                    }
                }
                continue;
            }
            let mut invalid = false;
            for_each_inst_value_use(func, &inst, |v| {
                if hdr_non_phi_vals.contains(&v) && bb != header {
                    if in_loop { non_phis_used_in_body.insert(v); }
                    else if dedicated_exit && dom.dominates(exit_bb, bb) { non_phis_used_outside.insert(v); }
                    else { invalid = true; }
                }
                if !in_loop && hdr_phi_set.contains(&v) && !dom.dominates(body_bb, bb) {
                    if (exit_closed_in_loop && dom.dominates(exit_bb, bb))
                        || merge_bb_opt.is_some_and(|mbb| dom.dominates(mbb, bb))
                    { phis_used_outside.insert(v); } else { invalid = true; }
                }
            });
            if invalid {
                return false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // All soundness checks passed! Perform rotation.
    // -----------------------------------------------------------------------
    // If `preheader` ended in a conditional `Branch`, split its `header` edge into a
    // dedicated `new_ph` block so `exit_bb` never receives duplicate predecessors from `preheader`.
    let (eff_preheader, eff_pre_last) = if pre_is_branch {
        let new_ph = func.create_block();
        func.blocks[new_ph.index()].region = func.blocks[preheader.index()].region;
        func.blocks[new_ph.index()].cold = func.blocks[preheader.index()].cold;
        let pre_inst = func.insts[pre_last.index()];
        let mut new_pre_ops = func.inst_raw_operands(&pre_inst).to_vec();
        if BlockId::new(new_pre_ops[1]) == header {
            new_pre_ops[1] = new_ph.raw();
        } else {
            new_pre_ops[2] = new_ph.raw();
        }
        let (ops_start, ops_len) = func.push_operands(&new_pre_ops);
        func.insts[pre_last.index()].ops_start = ops_start;
        func.insts[pre_last.index()].ops_len = ops_len;

        let (j_start, j_len) = func.push_operands(&[header.raw()]);
        let j_id = func.append_inst(
            new_ph,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_start,
                ops_len: j_len,
                aux: 0,
            },
        );
        (new_ph, j_id)
    } else {
        (preheader, pre_last)
    };

    let mut map_p: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut map_l: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &(_, phi_val, vp, vl) in &hdr_phis {
        map_p.insert(phi_val, vp);
        map_l.insert(phi_val, vl);
    }

    let hdr_bw = func.branch_weight(header);

    // Helper: clone `hdr_non_phis` before `insert_before` with value substitution `vmap`,
    // then rewrite `insert_before` into `Branch(mapped_cond, then_bb, else_bb)`.
    let clone_header_into = |func: &mut Function,
                             target_bb: BlockId,
                             term_id: InstId,
                             vmap: &mut FxHashMap<ValueId, ValueId>| {
        for &src_iid in &hdr_non_phis {
            let src_inst = func.insts[src_iid.index()];
            let new_res = if src_inst.result.is_valid() {
                let ty = func.value_type(src_inst.result).unwrap();
                let next_id = func.insts.len() as u32;
                let vf = func.values[src_inst.result.index()].flags;
                let mut keep_f = ValueFlags::NONE;
                if vf.contains(ValueFlags::NON_NULL) { keep_f = keep_f.union(ValueFlags::NON_NULL); }
                if vf.contains(ValueFlags::CONST) { keep_f = keep_f.union(ValueFlags::CONST); }
                func.alloc_value(next_id, ty, keep_f)
            } else {
                ValueId::INVALID
            };
            // Preserve `ops_start` verbatim on `ConstInt`/`ConstFloat`/`ConstVec` (which store
            // their `aux_consts` index in `ops_start` with `ops_len == 0`) and never remap
            // non-value operands (`AddrOfSlot` / `AddrOfGlobal`). For all other duplicable ops,
            // every operand is a `ValueId` and is substituted simultaneously in one pass so
            // cyclic/swapped header phis (e.g. `p1 -> p2, p2 -> p1`) never clobber each other.
            let (ops_start, ops_len) = if matches!(
                src_inst.op,
                Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::ConstVec
                    | Opcode::AddrOfSlot
                    | Opcode::AddrOfGlobal
            ) {
                if src_inst.ops_len == 0 {
                    (src_inst.ops_start, 0)
                } else {
                    let orig_ops: Vec<u32> = func.inst_raw_operands(&src_inst).to_vec();
                    func.push_operands(&orig_ops)
                }
            } else if src_inst.op == Opcode::Load {
                // `Load` operands are `[ptr: ValueId, align: u32]` — only remap `ops[0]`.
                let mut new_ops: Vec<u32> = func.inst_raw_operands(&src_inst).to_vec();
                if let Some(ptr_raw) = new_ops.first_mut() {
                    let v = ValueId::new(*ptr_raw);
                    if let Some(&mapped) = vmap.get(&v) {
                        *ptr_raw = mapped.raw();
                    }
                }
                func.push_operands(&new_ops)
            } else {
                let mut new_ops: Vec<u32> = func.inst_raw_operands(&src_inst).to_vec();
                for op_raw in &mut new_ops {
                    let v = ValueId::new(*op_raw);
                    if let Some(&mapped) = vmap.get(&v) {
                        *op_raw = mapped.raw();
                    }
                }
                func.push_operands(&new_ops)
            };
            func.insert_inst_before(
                term_id,
                Inst {
                    op: src_inst.op,
                    flags: src_inst.flags,
                    result: new_res,
                    ops_start,
                    ops_len,
                    aux: src_inst.aux,
                },
            );
            if src_inst.result.is_valid() {
                vmap.insert(src_inst.result, new_res);
            }
        }
        let mapped_cond = vmap.get(&cond_val).copied().unwrap_or(cond_val);
        let (ops_start, ops_len) =
            func.push_operands(&[mapped_cond.raw(), then_bb.raw(), else_bb.raw()]);
        func.insts[term_id.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        if let Some((tw, fw)) = hdr_bw {
            func.set_branch_weight(target_bb, tw, fw);
        }
    };

    // 1. Emit guard branch into `eff_preheader` and bottom-tested branch into `latch`.
    clone_header_into(func, eff_preheader, eff_pre_last, &mut map_p);
    clone_header_into(func, latch, latch_last, &mut map_l);

    // 2. Update existing `Phi`s in `exit_bb`: replace `(header, val)` with
    //    `(eff_preheader, subst_p(val))` and `(latch, subst_l(val))`.
    let exit_phis: Vec<InstId> = func
        .block_insts(exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in exit_phis {
        let inst = func.insts[phi_iid.index()];
        let orig_ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
        let mut new_ops = Vec::with_capacity(orig_ops.len() + 2);
        for &[p_raw, v_raw] in orig_ops.as_chunks::<2>().0 {
            let pred = BlockId::new(p_raw);
            let val = ValueId::new(v_raw);
            if pred == header {
                let vp = map_p.get(&val).copied().unwrap_or(val);
                let vl = map_l.get(&val).copied().unwrap_or(val);
                new_ops.push(eff_preheader.raw());
                new_ops.push(vp.raw());
                new_ops.push(latch.raw());
                new_ops.push(vl.raw());
            } else {
                new_ops.push(p_raw);
                new_ops.push(v_raw);
            }
        }
        let (ops_start, ops_len) = func.push_operands(&new_ops);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }

    // 3. For any `header` phi or non-phi used outside the loop, insert merge `Phi`s in `exit_bb`
    //    (and `merge_bb` for trampoline-merged exits) and rewrite outside uses.
    if !phis_used_outside.is_empty() || !non_phis_used_outside.is_empty() {
        let mut exit_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut merge_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut new_merge_phi_vals: FxHashSet<ValueId> = FxHashSet::default();
        let exit_first = func.blocks[exit_bb.index()].first_inst;
        for &(_, phi_val, vp, vl) in &hdr_phis {
            if !phis_used_outside.contains(&phi_val) { continue; }
            let ty = func.value_type(phi_val).unwrap();
            let pf = if func.values[phi_val.index()].flags.contains(ValueFlags::NON_NULL) { ValueFlags::NON_NULL } else { ValueFlags::NONE };
            let exit_val = func.alloc_value(func.insts.len() as u32, ty, pf);
            let mut phi_ops = Vec::with_capacity(4 + 2 * other_exit_preds.len());
            phi_ops.extend_from_slice(&[eff_preheader.raw(), vp.raw(), latch.raw(), vl.raw()]);
            for &op in &other_exit_preds { phi_ops.extend_from_slice(&[op.raw(), phi_val.raw()]); }
            let (ops_start, ops_len) = func.push_operands(&phi_ops);
            func.insert_inst_before(exit_first, Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: exit_val, ops_start, ops_len, aux: 0 });
            exit_remap.insert(phi_val, exit_val);
            if let Some((mbb, ref m_others)) = trampoline_merge {
                let mfirst = func.blocks[mbb.index()].first_inst;
                let mval = func.alloc_value(func.insts.len() as u32, ty, pf);
                let mut mops = Vec::with_capacity(2 + 2 * m_others.len());
                mops.extend_from_slice(&[exit_bb.raw(), exit_val.raw()]);
                for &op in m_others { mops.extend_from_slice(&[op.raw(), phi_val.raw()]); }
                let (mos, mol) = func.push_operands(&mops);
                func.insert_inst_before(mfirst, Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: mval, ops_start: mos, ops_len: mol, aux: 0 });
                merge_remap.insert(phi_val, mval);
                new_merge_phi_vals.insert(mval);
            }
        }
        for &src_iid in &hdr_non_phis {
            let v = func.insts[src_iid.index()].result;
            if !v.is_valid() || !non_phis_used_outside.contains(&v) { continue; }
            let ty = func.value_type(v).unwrap();
            let vf = if func.values[v.index()].flags.contains(ValueFlags::NON_NULL) { ValueFlags::NON_NULL } else { ValueFlags::NONE };
            let exit_val = func.alloc_value(func.insts.len() as u32, ty, vf);
            let (ops_start, ops_len) = func.push_operands(&[eff_preheader.raw(), map_p[&v].raw(), latch.raw(), map_l[&v].raw()]);
            func.insert_inst_before(exit_first, Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: exit_val, ops_start, ops_len, aux: 0 });
            exit_remap.insert(v, exit_val);
        }
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) { continue; }
            let use_merge = merge_bb_opt.is_some_and(|mbb| dom.dominates(mbb, bb));
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    if bb == exit_bb || new_merge_phi_vals.contains(&inst.result) { continue; }
                    let mut new_ops = func.inst_raw_operands(&inst).to_vec();
                    let mut touched = false;
                    for pair in new_ops.as_chunks_mut::<2>().0 {
                        let pred_bb = BlockId::new(pair[0]);
                        if dom.dominates(body_bb, pred_bb) { continue; }
                        let rm = if merge_bb_opt.is_some_and(|mbb| dom.dominates(mbb, pred_bb)) { &merge_remap } else { &exit_remap };
                        if let Some(&rep) = rm.get(&ValueId::new(pair[1])) { pair[1] = rep.raw(); touched = true; }
                    }
                    if touched {
                        let (ops_start, ops_len) = func.push_operands(&new_ops);
                        func.insts[iid.index()].ops_start = ops_start;
                        func.insts[iid.index()].ops_len = ops_len;
                    }
                    continue;
                }
                if dom.dominates(body_bb, bb) { continue; }
                let rm = if use_merge { &merge_remap } else { &exit_remap };
                let mut pairs: Vec<(ValueId, ValueId)> = Vec::new();
                for_each_inst_value_use(func, &inst, |v| { if let Some(&rep) = rm.get(&v) { pairs.push((v, rep)); } });
                for (old_v, new_v) in pairs { replace_use_in_inst(func, iid, old_v, new_v); }
            }
        }
    }

    // 4. Move `header`'s `Phi` nodes to the front of `body_bb` (preserving `ValueId`s!),
    //    rewriting `preheader` -> `eff_preheader` when the entry edge was split.
    for &(phi_iid, _, vp, vl) in hdr_phis.iter().rev() {
        if pre_is_branch {
            let (ops_start, ops_len) =
                func.push_operands(&[eff_preheader.raw(), vp.raw(), latch.raw(), vl.raw()]);
            func.insts[phi_iid.index()].ops_start = ops_start;
            func.insts[phi_iid.index()].ops_len = ops_len;
        }
        func.unlink_inst(phi_iid);
        let first_body = func.blocks[body_bb.index()].first_inst;
        func.inst_links[phi_iid.index()] = wz_ir::InstLink {
            prev: InstId::INVALID,
            next: first_body,
            block: body_bb,
        };
        if first_body.is_valid() {
            func.inst_links[first_body.index()].prev = phi_iid;
        } else {
            func.blocks[body_bb.index()].last_inst = phi_iid;
        }
        func.blocks[body_bb.index()].first_inst = phi_iid;
    }

    // 4b. For any non-phi `header` value used inside the loop body (or on an early-exit
    //     edge out of the loop), materialize a merge `Phi` in `body_bb` receiving its
    //     `(eff_preheader, latch)` clones and rewrite uses inside `loop_set \ {header}`
    //     (plus early-exit `Phi` edges). Original `latch` instructions are rewritten while
    //     newly cloned instructions in `latch` already reference `map_l` values directly.
    if !non_phis_used_in_body.is_empty() {
        let mut body_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let body_first = func.blocks[body_bb.index()].first_inst;
        for &src_iid in &hdr_non_phis {
            let v = func.insts[src_iid.index()].result;
            if !v.is_valid() || !non_phis_used_in_body.contains(&v) {
                continue;
            }
            let vp = map_p[&v];
            let vl = map_l[&v];
            let ty = func.value_type(v).unwrap();
            let next_id = func.insts.len() as u32;
            let body_val = func.alloc_value(next_id, ty, ValueFlags::NONE);
            let (ops_start, ops_len) =
                func.push_operands(&[eff_preheader.raw(), vp.raw(), latch.raw(), vl.raw()]);
            func.insert_inst_before(
                body_first,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: body_val,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            body_remap.insert(v, body_val);
        }
        for &bb in loop_blocks_vec {
            if bb == header {
                continue;
            }
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let orig_ops = func.inst_raw_operands(&inst);
                    let mut new_ops = orig_ops.to_vec();
                    let mut touched = false;
                    for pair in new_ops.as_chunks_mut::<2>().0 {
                        if let Some(&rep) = body_remap.get(&ValueId::new(pair[1])) {
                            pair[1] = rep.raw();
                            touched = true;
                        }
                    }
                    if touched {
                        let (ops_start, ops_len) = func.push_operands(&new_ops);
                        func.insts[iid.index()].ops_start = ops_start;
                        func.insts[iid.index()].ops_len = ops_len;
                    }
                    continue;
                }
                let mut pairs: Vec<(ValueId, ValueId)> = Vec::new();
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&rep) = body_remap.get(&v) {
                        pairs.push((v, rep));
                    }
                });
                for (old_v, new_v) in pairs {
                    replace_use_in_inst(func, iid, old_v, new_v);
                }
            }
        }
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) {
                continue;
            }
            let insts: Vec<InstId> = func
                .block_insts(bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                let mut new_ops = func.inst_raw_operands(&inst).to_vec();
                let mut touched = false;
                for pair in new_ops.as_chunks_mut::<2>().0 {
                    let pred_bb = BlockId::new(pair[0]);
                    if loop_set.contains(&pred_bb)
                        && let Some(&rep) = body_remap.get(&ValueId::new(pair[1]))
                    {
                        pair[1] = rep.raw();
                        touched = true;
                    }
                }
                if touched {
                    let (ops_start, ops_len) = func.push_operands(&new_ops);
                    func.insts[iid.index()].ops_start = ops_start;
                    func.insts[iid.index()].ops_len = ops_len;
                }
            }
        }
    }

    // 5. Clear `header`'s remaining non-phi instructions and replace terminator with `Unreachable`.
    for &iid in hdr_non_phis.iter().rev() {
        unlink_inst_clean(func, iid);
    }
    func.insts[hdr_last.index()] = Inst {
        op: Opcode::Unreachable,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    func.branch_weights.retain(|&(b, _, _)| b != header);

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ICmpPred, ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn rotates_simple_top_tested_loop_into_bottom_tested_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("sum", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let (entry, hdr, body, exit);
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[]);
            let cmp = fb.icmp(ICmpPred::Slt, i_phi, n);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let acc_next = fb.add(acc_phi, i_phi);
            let one = fb.const_int(TypeId::I64, 1);
            let i_next = fb.add(i_phi, one);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc_phi]);

            fb.add_phi_incoming(i_phi_id, entry, zero);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, entry, zero);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let func = module.defined_func_mut(fid).unwrap();
        let preserved = LoopRotatePass
            .run(func, None, &cfg_opt, &mut analyses)
            .expect("loop rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR must verify");

        let func = module.defined_func(fid).unwrap();
        assert_eq!(
            func.insts[func.blocks[entry.index()].last_inst.index()].op,
            Opcode::Branch
        );
        assert_eq!(
            func.insts[func.blocks[body.index()].last_inst.index()].op,
            Opcode::Branch
        );
        assert_eq!(
            func.insts[func.blocks[hdr.index()].last_inst.index()].op,
            Opcode::Unreachable
        );
    }

    pub(super) fn eval_i64(module: &Module, fid: wz_ir::FuncId, args: &[i64]) -> i64 {
        use wz_ir::interp::{InterpConfig, InterpStatus, InterpValue, Interpreter};
        let ivs: Vec<InterpValue> = args.iter().map(|&a| InterpValue::i64(a)).collect();
        let mut interp = Interpreter::new(module, InterpConfig::default());
        match interp.run(fid, &ivs).expect("interp").status {
            InterpStatus::Returned(vals) => vals[0].as_i64().expect("i64 return"),
            other => panic!("unexpected interp status: {other:?}"),
        }
    }

    #[test]
    fn checked_counter_preserves_tail_and_first_failure() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "count",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut b = mb.build_function(fid);
        let [entry, head, check, latch, bad, done] = std::array::from_fn(|_| b.create_block());
        b.set_block_cold(bad, true);
        let n = b.param(0);
        let limit = b.param(1);
        b.switch_to_block(entry);
        let input = b.create_slot(96, 8);
        let count = b.create_slot(8, 8);
        let src = b.addr_of_slot(input);
        let dst = b.addr_of_slot(count);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let three = b.const_int(TypeId::I64, 3);
        let factor = b.const_int(TypeId::I64, 100);
        b.store(dst, zero, 8);
        for i in 0..12 {
            let off = b.const_int(TypeId::I64, i * 8);
            let ptr = b.ptr_offset(src, off);
            let value = b.const_int(TypeId::I64, i);
            b.store(ptr, value, 8);
        }
        b.jump(head);
        b.switch_to_block(head);
        let (phi, i) = b.phi(TypeId::I64, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Ult, i, n);
        b.branch(more, check, done);
        b.switch_to_block(check);
        let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
        let p = b.ptr_offset(src, off);
        let value = b.load(p, TypeId::I64, 8);
        let ok = b.icmp(ICmpPred::Ult, value, limit);
        b.branch(ok, latch, bad);
        b.switch_to_block(latch);
        let old = b.load(dst, TypeId::I64, 8);
        let new = b.add(old, one);
        b.store(dst, new, 8);
        let next = b.add(i, one);
        b.add_phi_incoming(phi, latch, next);
        b.jump(head);
        b.switch_to_block(bad);
        // Observe both the first failed index and all preceding writes.
        let count = b.load(dst, TypeId::I64, 8);
        let position = b.mul(i, factor);
        let err = b.add(position, count);
        b.ret(&[err]);
        b.switch_to_block(done);
        let result = b.load(dst, TypeId::I64, 8);
        b.ret(&[result]);
        b.finish();
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let f = module.defined_func_mut(fid).unwrap();
        LoopRotatePass
            .run(f, None, &cfg, &mut FunctionAnalysisCache::default())
            .unwrap();
        assert_eq!(
            f.insts.iter().filter(|i| i.op == Opcode::Store).count(),
            13 + 1 + 4
        );
        verify_module(&module).unwrap();
        for n in 0..=12 {
            for limit in 0..=12 {
                let expected = if limit < n { limit * 101 } else { n };
                assert_eq!(
                    eval_i64(&module, fid, &[n, limit]),
                    expected,
                    "n={n} limit={limit}"
                );
            }
        }
    }

    #[test]
    fn prefix_scan_preserves_wrapping_sums_and_rejects_partial_groups() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        for count in [16, 17] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("scan", vec![], vec![TypeId::I64], CallingConv::C);
            let mut b = mb.build_function(fid);
            let [entry, head, body, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(17 * 8, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let three = b.const_int(TypeId::I64, 3);
            let start = b.const_int(TypeId::I64, u64::MAX as u128);
            let n = b.const_int(TypeId::I64, count);
            let mut ptrs = Vec::new();
            for j in 0..count {
                let off = b.const_int(TypeId::I64, j * 8);
                let p = b.ptr_offset(base, off);
                let value = b.const_int(TypeId::I64, j + 1);
                b.store(p, value, 8);
                ptrs.push(p);
            }
            b.jump(head);
            b.switch_to_block(head);
            let (index, i) = b.phi(TypeId::I64, &[(entry, zero)]);
            let (prefix, acc) = b.phi(TypeId::I64, &[(entry, start)]);
            let more = b.icmp(ICmpPred::Ult, i, n);
            b.branch(more, body, exit);
            b.switch_to_block(body);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let p = b.ptr_offset(base, off);
            let old = b.load(p, TypeId::I64, 8);
            b.store(p, acc, 8);
            let sum = b.add(acc, old);
            let next = b.add(i, one);
            b.add_phi_incoming(index, body, next);
            b.add_phi_incoming(prefix, body, sum);
            b.jump(head);
            b.switch_to_block(exit);
            let mut digest = acc;
            for ptr in ptrs {
                let word = b.load(ptr, TypeId::I64, 8);
                let scaled = b.mul(digest, three);
                digest = b.add(scaled, word);
            }
            b.ret(&[digest]);
            b.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let expected = eval_i64(&module, fid, &[]);
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let f = module.defined_func_mut(fid).unwrap();
            LoopRotatePass
                .run(f, None, &cfg, &mut FunctionAnalysisCache::default())
                .unwrap();
            let stores = f.insts.iter().filter(|i| i.op == Opcode::Store).count();
            assert_eq!(stores - count as usize, if count == 16 { 4 } else { 1 });
            verify_module(&module).unwrap();
            assert_eq!(eval_i64(&module, fid, &[]), expected);
        }
    }

    #[test]
    fn preserves_nonzero_aux_consts_index_in_cloned_header() {
        // `0` at aux_consts[0], `10` at aux_consts[1] inside header: `while i < 10 { acc += i; i += 1; }`
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("sum10", vec![], vec![TypeId::I64], CallingConv::C);
        let (entry, hdr, body, exit);
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            exit = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[]);
            let ten = fb.const_int(TypeId::I64, 10);
            let cmp = fb.icmp(ICmpPred::Slt, i_phi, ten);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let acc_next = fb.add(acc_phi, i_phi);
            let one = fb.const_int(TypeId::I64, 1);
            let i_next = fb.add(i_phi, one);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc_phi]);

            fb.add_phi_incoming(i_phi_id, entry, zero);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, entry, zero);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");
        let before = eval_i64(&module, fid, &[]);
        assert_eq!(before, 45);

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR must verify");

        let after = eval_i64(&module, fid, &[]);
        assert_eq!(
            after, before,
            "cloned ConstInt in rotated header must preserve exact aux_consts index (10 -> sum 45)"
        );
    }

    #[test]
    fn simultaneous_substitution_for_swapped_header_phis() {
        // Swapped phis: `p1 = phi [entry: a, body: p2]`, `p2 = phi [entry: b, body: p1]`
        // Header tests `icmp slt p1, p2`: for (a=1, b=5):
        //   iter 0: 1 < 5 -> true -> body -> swap to (5, 1)
        //   iter 1: 5 < 1 -> false -> exit returning p1 (= 5)!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swap_phis",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let (a, b) = (fb.param(0), fb.param(1));

            fb.switch_to_block(entry);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p1_id, p1) = fb.phi(TypeId::I64, &[]);
            let (p2_id, p2) = fb.phi(TypeId::I64, &[]);
            let cmp = fb.icmp(ICmpPred::Slt, p1, p2);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[p1]);

            fb.add_phi_incoming(p1_id, entry, a);
            fb.add_phi_incoming(p1_id, body, p2);
            fb.add_phi_incoming(p2_id, entry, b);
            fb.add_phi_incoming(p2_id, body, p1);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");
        let before = eval_i64(&module, fid, &[1, 5]);
        assert_eq!(before, 5);

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR must verify");

        // Verify latch `ICmp` has distinct operands `(p2, p1)` (simultaneous substitution).
        let f = module.defined_func(fid).unwrap();
        let body_bb = BlockId::new(2);
        let latch_icmp = f
            .block_insts(body_bb)
            .find(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
            .expect("latch must have cloned ICmp");
        let ops = f.inst_raw_operands(&f.insts[latch_icmp.index()]);
        assert_ne!(
            ops[0], ops[1],
            "swapped header phis must substitute simultaneously (`icmp slt p2, p1`, not `p1, p1`)"
        );

        let after = eval_i64(&module, fid, &[1, 5]);
        assert_eq!(after, before);
    }

    #[test]
    fn handles_downstream_outside_phi_and_early_exit_phi_dominance() {
        // Case A + B combined:
        //   entry -> hdr (i_phi < n ? body : exit)
        //   body -> (i_phi == 3 ? merge : latch)
        //   latch -> hdr
        //   exit -> merge (passes i_phi via [exit, i_phi] into merge!)
        //   merge: r = phi [exit: i_phi, body: i_phi]; ret r
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "early_and_downstream_phi",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let merge = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let three = fb.const_int(TypeId::I64, 3);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[]);
            let cmp = fb.icmp(ICmpPred::Slt, i_phi, n);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let is_three = fb.icmp(ICmpPred::Eq, i_phi, three);
            fb.branch(is_three, merge, latch);

            fb.switch_to_block(latch);
            let i_next = fb.add(i_phi, one);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, merged) = fb.phi(TypeId::I64, &[(exit, i_phi), (body, i_phi)]);
            fb.ret(&[merged]);

            fb.add_phi_incoming(i_phi_id, entry, zero);
            fb.add_phi_incoming(i_phi_id, latch, i_next);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");

        let expected: Vec<i64> = [0, 2, 3, 5]
            .into_iter()
            .map(|arg| eval_i64(&module, fid, &[arg]))
            .collect();

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR with early+downstream phis must verify");

        for (idx, arg) in [0, 2, 3, 5].into_iter().enumerate() {
            let got = eval_i64(&module, fid, &[arg]);
            assert_eq!(got, expected[idx], "mismatch for n={arg}");
        }
    }

    #[test]
    fn only_speculates_defined_counter_limits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "count",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let head = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        let n = fb.param(0);
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, count) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, count, n);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        let next = fb.add(count, one);
        fb.add_phi_incoming(phi, body, next);
        fb.jump(head);
        fb.switch_to_block(exit);
        fb.ret(&[count]);
        fb.finish();
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let f = module.defined_func_mut(fid).unwrap();
        assert!(defined_loop_limit(f, count));
        let step = f.value_meta(next).unwrap().def as usize;
        f.insts[step].flags = InstFlags::NSW;
        assert!(!defined_loop_limit(f, count));
    }

    #[test]
    fn preserves_current_index_on_direct_early_return() {
        check_early_return(false);
        check_early_return(true);
    }

    fn check_early_return(constant_limit: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "early_index",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let head = fb.create_block();
        let body = fb.create_block();
        let latch = fb.create_block();
        let early = fb.create_block();
        let exit = fb.create_block();
        let n = fb.param(0);
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let limit = if constant_limit {
            fb.const_int(TypeId::I64, 3)
        } else {
            fb.param(1)
        };
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        let ok = fb.icmp(ICmpPred::Ult, i, limit);
        fb.branch(ok, latch, early);
        fb.switch_to_block(latch);
        let next = fb.add(i, one);
        fb.add_phi_incoming(phi, latch, next);
        fb.jump(head);
        fb.switch_to_block(early);
        fb.ret(&[i]);
        fb.switch_to_block(exit);
        let normal = fb.add(i, one);
        fb.ret(&[normal]);
        fb.finish();
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let preserved = LoopRotatePass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        let folded = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|id| f.insts[id.index()].op == Opcode::Select)
        });
        assert_eq!(folded, constant_limit);
        for (n, expected) in [(0, 1), (1, 2), (3, 4), (5, 3)] {
            assert_eq!(eval_i64(&module, fid, &[n, 3]), expected);
        }
    }

    #[test]
    fn preserves_header_load_alignment_when_align_matches_phi_value_id() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "hdr_load_align_collision",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let (entry, hdr, body, exit);
        let p_phi_raw;
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            exit = fb.create_block();
            let (ptr, limit) = (fb.param(0), fb.param(1));

            fb.switch_to_block(entry);
            // Allocate enough values before `hdr` so `p_phi` gets raw `ValueId(8)` == `align = 8`!
            let _d0 = fb.const_int(TypeId::I64, 0);
            let _d1 = fb.const_int(TypeId::I64, 1);
            let _d2 = fb.const_int(TypeId::I64, 2);
            let _d3 = fb.const_int(TypeId::I64, 3);
            let _d4 = fb.const_int(TypeId::I64, 4);
            let _d5 = fb.const_int(TypeId::I64, 5);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_phi_id, p_phi) = fb.phi(TypeId::PTR, &[]);
            p_phi_raw = p_phi.raw();
            assert_eq!(p_phi_raw, 8, "header phi must have raw ValueId(8) matching align=8");
            let loaded = fb.load(p_phi, TypeId::I64, 8);
            let cmp = fb.icmp(ICmpPred::Slt, loaded, limit);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let step = fb.const_int(TypeId::I64, 8);
            let p_next = fb.ptr_offset(p_phi, step);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[limit]);

            fb.add_phi_incoming(p_phi_id, entry, ptr);
            fb.add_phi_incoming(p_phi_id, body, p_next);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR with header Load align==phi ValueId must verify");

        let f = module.defined_func(fid).unwrap();
        for bb in [entry, body] {
            let load_iid = f
                .block_insts(bb)
                .find(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .expect("cloned Load must exist in guard and latch");
            let ops = f.inst_raw_operands(&f.insts[load_iid.index()]);
            assert_eq!(ops[1], 8, "cloned Load alignment must remain 8 (not remapped as ValueId)");
        }
    }

    #[test]
    fn rotates_conditional_preheader_and_threads_header_value_into_body() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cond_preheader_and_hdr_val",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let (entry, hdr, body, exit);
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            exit = fb.create_block();
            let n = fb.param(0);
            let flag = fb.param(1);

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let enter = fb.icmp(ICmpPred::Ne, flag, zero);
            // Conditional preheader targeting either `hdr` or `exit` directly!
            fb.branch(enter, hdr, exit);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            // Non-phi value defined in `hdr` and reused inside `body`.
            let step_val = fb.add(i_phi, one);
            let cmp = fb.icmp(ICmpPred::Sle, step_val, n);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let acc_next = fb.add(acc_phi, step_val);
            fb.add_phi_incoming(i_phi_id, body, step_val);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, zero), (hdr, acc_phi)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("input valid");

        let cases = [(0, 0), (0, 1), (5, 0), (5, 1), (10, 1)];
        let expected: Vec<i64> = cases
            .iter()
            .map(|&(n, flag)| eval_i64(&module, fid, &[n, flag]))
            .collect();

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated IR must verify");

        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[hdr.index()].last_inst.index()].op,
            Opcode::Unreachable,
            "original header must be dead after rotation"
        );
        assert_eq!(
            f.insts[f.blocks[body.index()].last_inst.index()].op,
            Opcode::Branch,
            "latch must become bottom-tested branch"
        );
        // Entry's `hdr` arm must now jump to a freshly split preheader block, not `hdr` or `exit`.
        let entry_ops = f.inst_raw_operands(&f.insts[f.blocks[entry.index()].last_inst.index()]);
        let new_ph = BlockId::new(entry_ops[1]);
        assert_ne!(new_ph, hdr);
        assert_ne!(new_ph, exit);
        assert_eq!(
            f.insts[f.blocks[new_ph.index()].last_inst.index()].op,
            Opcode::Branch
        );

        for (idx, &(n, flag)) in cases.iter().enumerate() {
            let got = eval_i64(&module, fid, &[n, flag]);
            assert_eq!(got, expected[idx], "mismatch for n={n}, flag={flag}");
        }
    }

    #[test]
    fn rewrites_outer_loop_header_phi_when_preheader_receives_inner_header_phi_on_backedge() {
        // Reproduces nested rotation where an outer loop header (`outer_hdr`, also serving as
        // the inner loop's `eff_preheader`) has a `Phi` whose backedge incoming from
        // `outer_latch` (dominated by `inner_exit`) uses an inner-loop header `Phi`.
        // Rotating the inner loop must rewrite that outer-loop `Phi` incoming to the new
        // `inner_exit` merge `Phi` instead of skipping `eff_preheader`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nested_preheader_phi_rewrite",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let inner_exit = fb.create_block();
            let outer_exit = fb.create_block();
            let n_outer = fb.param(0);
            let n_inner = fb.param(1);

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let has_outer = fb.icmp(ICmpPred::Sgt, n_outer, zero);
            fb.branch(has_outer, outer_hdr, outer_exit);

            // `outer_hdr` is simultaneously the outer loop header and the inner loop's preheader.
            fb.switch_to_block(outer_hdr);
            let (oi_id, oi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, zero)]);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (ii_id, ii) = fb.phi(TypeId::I64, &[(outer_hdr, zero)]);
            let (inner_acc_id, inner_acc) = fb.phi(TypeId::I64, &[(outer_hdr, acc)]);
            let icond = fb.icmp(ICmpPred::Slt, ii, n_inner);
            fb.branch(icond, inner_body, inner_exit);

            fb.switch_to_block(inner_body);
            let ii_next = fb.add(ii, one);
            let inner_acc_next = fb.add(inner_acc, one);
            fb.add_phi_incoming(ii_id, inner_body, ii_next);
            fb.add_phi_incoming(inner_acc_id, inner_body, inner_acc_next);
            fb.jump(inner_hdr);

            // `inner_exit` is the dedicated exit of the inner loop and the latch of the outer loop.
            fb.switch_to_block(inner_exit);
            let oi_next = fb.add(oi, one);
            fb.add_phi_incoming(oi_id, inner_exit, oi_next);
            // Outer-loop `Phi` in `outer_hdr` (== inner `eff_preheader`) uses `inner_acc` directly!
            fb.add_phi_incoming(acc_id, inner_exit, inner_acc);
            let ocond = fb.icmp(ICmpPred::Slt, oi_next, n_outer);
            fb.branch(ocond, outer_hdr, outer_exit);

            fb.switch_to_block(outer_exit);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, zero), (inner_exit, inner_acc)]);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).expect("input valid");

        let cases = [(0, 0), (3, 0), (3, 4), (5, 2)];
        let expected: Vec<i64> = cases
            .iter()
            .map(|&(o, i)| eval_i64(&module, fid, &[o, i]))
            .collect();

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .expect("rotate");
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("rotated nested IR must verify without dominance violation");

        for (idx, &(o, i)) in cases.iter().enumerate() {
            let got = eval_i64(&module, fid, &[o, i]);
            assert_eq!(got, expected[idx], "mismatch for o={o}, i={i}");
        }
    }

    #[test]
    fn loop_rotate_fast_skips_function_without_jump_latch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "no_jump_diamond",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let cond = fb.param(0);
            let x = fb.param(1);
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();
            fb.switch_to_block(entry);
            fb.branch(cond, t_bb, f_bb);
            fb.switch_to_block(t_bb);
            fb.ret(&[x]);
            fb.switch_to_block(f_bb);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);
    }

    #[test]
    fn peels_first_flag_loop_and_eliminates_flag_branch_in_main_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "first_flag_sep",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (hdr, body, sep_bb, latch);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let pre = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            sep_bb = fb.create_block();
            latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c100 = fb.const_int(TypeId::I64, 100);
            let t_i1 = fb.const_int(TypeId::I1, 1);
            let f_i1 = fb.const_int(TypeId::I1, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (first_phi, first) = fb.phi(TypeId::I1, &[(pre, t_i1)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            fb.branch(first, latch, sep_bb);

            fb.switch_to_block(sep_bb);
            let acc_sep = fb.add(acc, c100);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, acc_mid) = fb.phi(TypeId::I64, &[(body, acc), (sep_bb, acc_sep)]);
            let acc_next = fb.add(acc_mid, i);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, i_next);
            fb.add_phi_incoming(acc_phi, latch, acc_next);
            fb.add_phi_incoming(first_phi, latch, f_i1);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cases = [0i64, 1, 2, 5, 10];
        let expected: Vec<i64> = cases.iter().map(|&n| eval_i64(&module, fid, &[n])).collect();

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let preserved = LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("peeled loop must verify");

        crate::passes::CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg_opt,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        verify_module(&module).expect("simplified peeled loop must verify");

        for (idx, &n) in cases.iter().enumerate() {
            assert_eq!(eval_i64(&module, fid, &[n]), expected[idx], "n={n}");
        }

        // Steady-state loop blocks must no longer contain any `first`-flag conditional branch.
        let f = module.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(body)
                .any(|iid| f.insts[iid.index()].op == Opcode::Branch)
                || (f.insts[f.blocks[body.index()].last_inst.index()].op == Opcode::Branch
                    && f.block_insts(body)
                        .any(|iid| f.insts[iid.index()].op == Opcode::ICmp)),
            "main loop must no longer branch on the peeled first flag"
        );
        let _ = (hdr, sep_bb, latch);
    }

    #[test]
    fn peels_first_flag_loop_rejects_too_large_and_landingpad_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "too_large_first_flag",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let t_i1 = fb.const_int(TypeId::I1, 1);
            let f_i1 = fb.const_int(TypeId::I1, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (first_phi, first) = fb.phi(TypeId::I1, &[(pre, t_i1)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let mut body_acc = acc;
            for _ in 0..60 {
                body_acc = fb.add(body_acc, one);
            }
            let acc_next = fb.select(first, body_acc, i);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(acc_phi, body, acc_next);
            fb.add_phi_incoming(first_phi, body, f_i1);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut module = mb.finish();
        let orig_blocks = module.defined_func(fid).unwrap().blocks.len();
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        // Header + body > 55 insts; `first` is also only used in Select, not Branch.
        let mut analyses = FunctionAnalysisCache::default();
        LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        assert_eq!(
            module.defined_func(fid).unwrap().blocks.len(),
            orig_blocks,
            "oversized loop (>55 insts) must NOT be peeled"
        );

        // LandingPad inside loop body must never be peeled.
        let mut mb2 = ModuleBuilder::new(target);
        let pers = mb2.declare_extern(
            "__gxx_personality_v0_lr_18b",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid2 = mb2.declare_function_with_meta(
            "lp_in_loop_no_peel_18b",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let n = fb.param(0);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(pre);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let t_i1 = fb.const_int(TypeId::I1, 1);
            let f_i1 = fb.const_int(TypeId::I1, 0);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (first_phi, first) = fb.phi(TypeId::I1, &[(pre, t_i1)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let _ = fb.landingpad(TypeId::PTR, pers, true, vec![]);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(first_phi, body, f_i1);
            fb.branch(first, hdr, exit);
            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
        }
        let mut mod2 = mb2.finish();
        let orig_b2 = mod2.defined_func(fid2).unwrap().blocks.len();
        let mut a2 = FunctionAnalysisCache::default();
        LoopRotatePass
            .run(mod2.defined_func_mut(fid2).unwrap(), None, &cfg_opt, &mut a2)
            .unwrap();
        assert_eq!(
            mod2.defined_func(fid2).unwrap().blocks.len(),
            orig_b2,
            "loop containing LandingPad must NOT be peeled"
        );
    }

    #[test]
    fn peels_i8_bool_first_flag_ten_block_two_invoke_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__gxx_personality_v0_lr_19b",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let step_fn = mb.declare_function(
            "ser_step_19b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(step_fn);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let y = fb.add(x, c1);
            fb.ret(&[y]);
            fb.finish();
        }
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "value_serialize_i8_first_19b",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let check_first = fb.create_block();
            let comma_bb = fb.create_block();
            let after_comma = fb.create_block();
            let reserve_chk = fb.create_block();
            let reserve_cold = fb.create_block();
            let elem_inv1 = fb.create_block();
            let elem_inv2 = fb.create_block();
            let body_pad = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let unwind = fb.create_block();
            fb.set_block_cold(reserve_cold, true);

            fb.switch_to_block(pre);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let ten = fb.const_int(TypeId::I64, 10);
            let t_i8 = fb.const_int(TypeId::I8, 1);
            let f_i8 = fb.const_int(TypeId::I8, 0);
            fb.jump(hdr);

            // 10-block loop: hdr, check_first, comma_bb, after_comma, reserve_chk,
            // reserve_cold, elem_inv1, elem_inv2, body_pad, latch.
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (first_phi, first) = fb.phi(TypeId::I8, &[(pre, t_i8)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, check_first, exit);

            fb.switch_to_block(check_first);
            let is_first = fb.cast(Opcode::Trunc, first, TypeId::I1);
            fb.branch(is_first, after_comma, comma_bb);

            fb.switch_to_block(comma_bb);
            let acc_comma = fb.add(acc, ten);
            fb.jump(after_comma);

            fb.switch_to_block(after_comma);
            let (_, acc1) = fb.phi(TypeId::I64, &[(check_first, acc), (comma_bb, acc_comma)]);
            fb.jump(reserve_chk);

            fb.switch_to_block(reserve_chk);
            let need_grow = fb.icmp(ICmpPred::Eq, i, n);
            fb.branch(need_grow, reserve_cold, elem_inv1);

            fb.switch_to_block(reserve_cold);
            let acc_grow = fb.add(acc1, one);
            fb.jump(elem_inv1);

            fb.switch_to_block(elem_inv1);
            let (_, acc2) = fb.phi(TypeId::I64, &[(reserve_chk, acc1), (reserve_cold, acc_grow)]);
            let (_, r1_opt) = fb.invoke(step_fn, &[acc2], TypeId::I64, elem_inv2, unwind, None, None);
            let r1 = r1_opt.unwrap();

            fb.switch_to_block(elem_inv2);
            let (_, r2_opt) = fb.invoke(step_fn, &[r1], TypeId::I64, body_pad, unwind, None, None);
            let r2 = r2_opt.unwrap();

            fb.switch_to_block(body_pad);
            let acc3 = fb.add(r2, i);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, i_next);
            fb.add_phi_incoming(acc_phi, latch, acc3);
            fb.add_phi_incoming(first_phi, latch, f_i8);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);

            fb.switch_to_block(unwind);
            let _ = fb.landingpad(TypeId::PTR, pers, true, vec![]);
            fb.unreachable();
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let orig_blocks = module.defined_func(fid).unwrap().blocks.len();
        let before: Vec<i64> = [0, 1, 2, 5].into_iter().map(|n| eval_i64(&module, fid, &[n])).collect();

        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        LoopRotatePass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        assert!(
            module.defined_func(fid).unwrap().blocks.len() > orig_blocks,
            "10-block I8-bool Trunc->Branch loop with 2 invokes must peel"
        );
        let after: Vec<i64> = [0, 1, 2, 5].into_iter().map(|n| eval_i64(&module, fid, &[n])).collect();
        assert_eq!(before, after, "peeled loop must match interpreter output");
    }

    #[test]
    fn peels_multi_exit_loop_with_non_const_initial_flag() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("peel_multi_exit_flag", vec![TypeId::I64, TypeId::I8], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (pre, hdr, body, comma, body2, early_err, latch, exit) = (
                fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
                fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
            );
            fb.switch_to_block(pre);
            let (n, init_flag) = (fb.param(0), fb.param(1));
            let (z, one, ten, c2_8, c1_8) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1), fb.const_int(TypeId::I64, 10), fb.const_int(TypeId::I8, 2), fb.const_int(TypeId::I8, 1));
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(pre, z)]);
            let (st_phi, st) = fb.phi(TypeId::I8, &[(pre, init_flag)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let is_rest = fb.icmp(ICmpPred::Eq, st, c2_8);
            fb.branch(is_rest, comma, body2);
            fb.switch_to_block(comma);
            let acc_c = fb.add(acc, ten);
            fb.jump(body2);
            fb.switch_to_block(body2);
            let (_, acc1) = fb.phi(TypeId::I64, &[(body, acc), (comma, acc_c)]);
            let is_first = fb.icmp(ICmpPred::Eq, st, c1_8);
            let bad = fb.icmp(ICmpPred::Eq, i, ten);
            let err_cond = fb.binop(Opcode::And, InstFlags::NONE, bad, is_first);
            fb.branch(err_cond, early_err, latch);
            fb.switch_to_block(latch);
            let acc2 = fb.add(acc1, one);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, i_next); fb.add_phi_incoming(acc_phi, latch, acc2); fb.add_phi_incoming(st_phi, latch, c2_8);
            fb.jump(hdr);
            fb.switch_to_block(early_err); fb.ret(&[acc1]);
            fb.switch_to_block(exit); fb.ret(&[acc]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let orig_blocks = module.defined_func(fid).unwrap().blocks.len();
        let inputs = [(0, 1), (1, 1), (3, 1), (3, 2), (12, 1)];
        let before: Vec<i64> = inputs.iter().map(|&(n, f)| eval_i64(&module, fid, &[n, f])).collect();
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        LoopRotatePass.run(module.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut FunctionAnalysisCache::default()).unwrap();
        verify_module(&module).unwrap();
        assert!(module.defined_func(fid).unwrap().blocks.len() > orig_blocks);
        assert_eq!(before, inputs.iter().map(|&(n, f)| eval_i64(&module, fid, &[n, f])).collect::<Vec<_>>());
    }
}
