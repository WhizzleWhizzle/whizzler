//! Code sinking for entry-block hoisted address definitions (`AddrOfGlobal`,
//! `AddrOfSlot`, and constant-offset `PtrOffset`s thereof) into their lowest
//! common dominating use block when doing so reduces live register pressure
//! across hot loops without adding work to unconditional loop spines.

use rustc_hash::FxHashMap;
use wz_ir::{
    AsmOperandKind, BlockId, EhAux, Function, Inst, InstFlags, InstId, InstLink, Module, Opcode,
    ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, sign_extend_bits, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Sinks pure address materializations (`AddrOfGlobal`, `AddrOfSlot`, and constant-offset
/// `PtrOffset`s) out of outer/entry blocks into cold or conditional use blocks so cold
/// literals and panic metadata never occupy callee-saved registers across hot loops.
#[derive(Copy, Clone, Debug, Default)]
pub struct SinkColdDefsPass;

impl FunctionPass for SinkColdDefsPass {
    fn name(&self) -> &'static str {
        "sink-cold-defs"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        opt_cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: skip CfgInfo/DomTree/LoopForest computation when no sinkable
        // address materialization, conditional pure ALU def, or loop-exit-only pure
        // candidate exists in the function, or when the CFG is too small/acyclic.
        let mut has_addr_candidate = false;
        let mut has_exit_candidate = false;
        let mut has_cond_pure_candidate = false;
        let mut has_cond_branch = false;
        let mut has_multi_succ = false;
        let mut has_cold_block = false;
        let mut has_ptr_offset = false;
        let mut has_synth_back_edge = false;
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].cold {
                has_cold_block = true;
            }
            let last = func.blocks[bi].last_inst;
            if last.is_valid() {
                let term = &func.insts[last.index()];
                let tops = func.inst_raw_operands(term);
                match term.op {
                    Opcode::Jump => {
                        if tops.first().is_some_and(|&r| BlockId::new(r).index() <= bi) {
                            has_synth_back_edge = true;
                        }
                    }
                    Opcode::Branch => {
                        if tops.len() >= 3 && tops[1] != tops[2] {
                            has_cond_branch = true;
                            has_multi_succ = true;
                        }
                        if (tops.len() >= 2 && BlockId::new(tops[1]).index() <= bi)
                            || (tops.len() >= 3 && BlockId::new(tops[2]).index() <= bi)
                        {
                            has_synth_back_edge = true;
                        }
                    }
                    Opcode::Switch => {
                        has_cond_branch = true;
                        has_multi_succ = true;
                        if (tops.len() >= 2 && BlockId::new(tops[1]).index() <= bi)
                            || func
                                .aux_switches
                                .get(term.aux as usize)
                                .is_none_or(|sw| sw.cases.iter().any(|&(_, b)| b.index() <= bi))
                        {
                            has_synth_back_edge = true;
                        }
                    }
                    Opcode::Invoke => {
                        if tops.len() >= 2 && tops[0] != tops[1] {
                            has_multi_succ = true;
                        }
                        if (!tops.is_empty() && BlockId::new(tops[0]).index() <= bi)
                            || (tops.len() >= 2 && BlockId::new(tops[1]).index() <= bi)
                        {
                            has_synth_back_edge = true;
                        }
                    }
                    Opcode::CatchSwitch | Opcode::CatchRet | Opcode::CleanupRet => {
                        has_synth_back_edge = true;
                    }
                    _ => {}
                }
            }
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if !inst.result.is_valid() {
                    continue;
                }
                match inst.op {
                    Opcode::PtrOffset => {
                        has_addr_candidate = true;
                        has_exit_candidate = true;
                        has_ptr_offset = true;
                    }
                    Opcode::AddrOfGlobal | Opcode::AddrOfSlot => {
                        has_addr_candidate = true;
                        has_exit_candidate = true;
                    }
                    op if is_sinkable_pure_alu(op) => {
                        has_cond_pure_candidate = true;
                        if matches!(
                            op,
                            Opcode::Add
                                | Opcode::Sub
                                | Opcode::ICmp
                                | Opcode::Select
                                | Opcode::ZExt
                                | Opcode::SExt
                                | Opcode::Trunc
                                | Opcode::Bitcast
                        ) {
                            has_exit_candidate = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        let may_run_cfg = func.blocks.len() >= 2
            && (func.blocks.len() >= 3 || has_cold_block || has_synth_back_edge);
        let want_addr_sink =
            may_run_cfg && has_addr_candidate && (has_cold_block || has_multi_succ);
        let want_exit_sink = may_run_cfg && has_exit_candidate && has_synth_back_edge;
        let want_cond_pure = matches!(opt_cfg.level, OptLevel::Default | OptLevel::Aggressive)
            && func.blocks.len() >= 3
            && has_cond_pure_candidate
            && has_cond_branch;
        let want_post_inc =
            matches!(opt_cfg.level, OptLevel::Default | OptLevel::Aggressive) && has_ptr_offset;
        if !want_addr_sink && !want_exit_sink && !want_cond_pure && !want_post_inc {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut any_changed = false;
        let mut split_any_edge = false;

        if may_run_cfg {
            if want_addr_sink {
                let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
                // Up to 4 rounds so constant-offset `PtrOffset` children sink first and allow
                // their `AddrOfGlobal`/`AddrOfSlot` base producers to follow on the next round.
                for _ in 0..4 {
                    if !sink_one_round(func, cfg, dom, loops) {
                        break;
                    }
                    any_changed = true;
                }
            }

            if want_exit_sink
                && crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
            {
                for _ in 0..16 {
                    let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
                    if loops.loops.is_empty() {
                        break;
                    }
                    match sink_loop_exit_only_defs(func, cfg, dom, loops) {
                        ExitSinkOutcome::Unchanged => break,
                        ExitSinkOutcome::Moved => {
                            any_changed = true;
                        }
                        ExitSinkOutcome::SplitEdges => {
                            any_changed = true;
                            split_any_edge = true;
                            func.recompute_cfg();
                            analyses.invalidate(PreservedAnalyses::CALL_GRAPH);
                        }
                    }
                }
            }

            if want_cond_pure {
                let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
                for _ in 0..2 {
                    if !sink_conditional_pure_defs(func, cfg, dom, loops) {
                        break;
                    }
                    any_changed = true;
                }
            }
        }

        if want_post_inc && sink_ptr_offsets_past_loads(func) {
            any_changed = true;
        }

        if !any_changed {
            Ok(PreservedAnalyses::ALL)
        } else if split_any_edge {
            Ok(PreservedAnalyses::CALL_GRAPH)
        } else {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH))
        }
    }
}

/// Intra-block sinking of `p_next = PtrOffset(p, imm9)` immediately after the last
/// `Load(p)` / non-self `Store(p, v)` where `p` dies, enabling post-indexed addressing
/// modes (`ldrb w, [x], #1`, `ldr x, [x], #8`) without changing the `InstId`/`ValueId`.
fn sink_ptr_offsets_past_loads(func: &mut Function) -> bool {
    let mut use_counts: Option<Vec<u32>> = None;
    let mut moved_any = false;
    let mut candidates: Vec<InstId> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        candidates.clear();
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                continue;
            }
            let off_val = ValueId::new(ops[1]);
            let Some((raw, bits)) = const_int_of(func, off_val) else {
                continue;
            };
            let off = sign_extend_bits(raw, bits);
            if off != 0 && (-256..=255).contains(&off) {
                candidates.push(iid);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let use_counts = use_counts.get_or_insert_with(|| value_use_counts(func));

        for &p_next_id in &candidates {
            let p_next_inst = func.insts[p_next_id.index()];
            let p_next = p_next_inst.result;
            let p = ValueId::new(func.inst_raw_operands(&p_next_inst)[0]);
            if p == p_next || p.is_invalid() || p.index() >= use_counts.len() {
                continue;
            }
            let total_uses_of_p = use_counts[p.index()];
            if total_uses_of_p < 2 || total_uses_of_p == u32::MAX {
                continue;
            }

            // Count `p` uses inside `p_next` itself (normally 1, since `ops[1]` is ConstInt).
            let mut seen_p_uses: u32 = 0;
            for_each_inst_value_use(func, &p_next_inst, |v| {
                if v == p {
                    seen_p_uses = seen_p_uses.saturating_add(1);
                }
            });
            let mut last_load: Option<(InstId, u32)> = None;
            let mut cur = func.inst_links[p_next_id.index()].next;
            while cur.is_valid() {
                let cinst = &func.insts[cur.index()];
                if cinst.op.is_terminator()
                    || matches!(
                        cinst.op,
                        Opcode::Call
                            | Opcode::TailCall
                            | Opcode::IndirectCall
                            | Opcode::Invoke
                            | Opcode::InlineAsm
                            | Opcode::LandingPad
                            | Opcode::CatchPad
                            | Opcode::CleanupPad
                    )
                {
                    break;
                }
                let mut uses_p_next = false;
                let mut cur_p_uses: u32 = 0;
                for_each_inst_value_use(func, cinst, |v| {
                    if v == p_next {
                        uses_p_next = true;
                    }
                    if v == p {
                        cur_p_uses = cur_p_uses.saturating_add(1);
                    }
                });
                if uses_p_next {
                    break;
                }
                seen_p_uses = seen_p_uses.saturating_add(cur_p_uses);
                let cops = func.inst_raw_operands(cinst);
                let is_mem_on_p = cops.first().copied() == Some(p.raw())
                    && (cinst.op == Opcode::Load
                        || (cinst.op == Opcode::Store && cops.get(1).copied() != Some(p.raw())));
                if is_mem_on_p {
                    last_load = Some((cur, seen_p_uses));
                }
                cur = func.inst_links[cur.index()].next;
            }

            if let Some((target_load, uses_at_load)) = last_load
                && uses_at_load == total_uses_of_p
            {
                move_inst_after(func, p_next_id, target_load);
                moved_any = true;
            }
        }
    }

    moved_any
}

fn move_inst_after(func: &mut Function, inst_id: InstId, after: InstId) {
    debug_assert_ne!(inst_id, after);
    func.unlink_inst(inst_id);
    let bb = func.inst_links[after.index()].block;
    let next = func.inst_links[after.index()].next;
    func.inst_links[inst_id.index()] = InstLink {
        prev: after,
        next,
        block: bb,
    };
    func.inst_links[after.index()].next = inst_id;
    if next.is_valid() {
        func.inst_links[next.index()].prev = inst_id;
    } else {
        func.blocks[bb.index()].last_inst = inst_id;
    }
}

fn sink_one_round(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    // 1. Collect candidate definitions first (reverse RPO + reverse block order via `prev`
    //    links) so we only track use blocks for candidate values (zero `n_vals`-sized vecs).
    let mut candidates: Vec<InstId> = Vec::new();
    let mut use_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    for &bb in cfg.rpo().iter().rev() {
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let prev = func.inst_links[iid.index()].prev;
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() {
                let sinkable = match inst.op {
                    Opcode::AddrOfGlobal | Opcode::AddrOfSlot => true,
                    Opcode::PtrOffset => {
                        let ops = func.inst_raw_operands(inst);
                        ops.len() >= 2 && const_int_of(func, ValueId::new(ops[1])).is_some()
                    }
                    _ => false,
                };
                if sinkable {
                    candidates.push(iid);
                    use_blocks.entry(inst.result).or_default();
                }
            }
            iid = prev;
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // 2. Collect all use blocks for candidate values in reachable blocks (zero Vec allocs per inst).
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(inst);
                let mut i = 0;
                while i + 1 < ops.len() {
                    let pred = BlockId::new(ops[i]);
                    let val = ValueId::new(ops[i + 1]);
                    if cfg.is_reachable(pred)
                        && let Some(ubs) = use_blocks.get_mut(&val)
                    {
                        ubs.push(pred);
                    }
                    i += 2;
                }
            } else if matches!(
                inst.op,
                Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
            ) {
                // EH pads must remain the first non-Phi instruction in `bb`, so any
                // operand they use must be defined in a strict dominator of `bb`.
                let req_bb = dom.idom(bb).unwrap_or(bb);
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(req_bb);
                    }
                });
            } else {
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(bb);
                    }
                });
            }
        }
    }

    let mut moved_any = false;
    let mut op_buf: Vec<ValueId> = Vec::with_capacity(4);
    for iid in candidates {
        let def_bb = func.inst_links[iid.index()].block;
        if def_bb.is_invalid() || !cfg.is_reachable(def_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let res = inst.result;
        let Some(ublocks) = use_blocks.get(&res) else {
            continue;
        };
        if ublocks.is_empty() {
            continue;
        }

        // Compute lowest common dominator of all use blocks.
        let mut lca = ublocks[0];
        for &ub in &ublocks[1..] {
            lca = dom_lca(dom, lca, ub);
            if lca.is_invalid() {
                break;
            }
        }
        if lca.is_invalid() || lca == def_bb || !dom.dominates(def_bb, lca) {
            continue;
        }

        // Never sink into the unconditional spine of a deeper loop; allow sinking when
        // loop depth does not increase OR when `lca` sits on a conditional/cold branch
        // inside the loop (does not dominate every latch of an enclosing deeper loop).
        let def_depth = loops.loop_depth(def_bb);
        let lca_depth = loops.loop_depth(lca);
        if lca_depth > def_depth && !is_cold_branch_in_loop(lca, def_depth, dom, loops) {
            continue;
        }

        // Find the safe insertion point in `lca`: after all Phis and EH pads, and
        // before the first non-Phi use in `lca` (or before the terminator).
        let Some(insert_before) = find_insert_point(func, lca, res) else {
            continue;
        };
        if insert_before == iid {
            continue;
        }

        // Verify every value operand of `iid` dominates the insertion point in `lca`.
        op_buf.clear();
        for_each_safe_inst_use(func, &inst, |v| op_buf.push(v));
        let operands_ok = op_buf.iter().all(|&op| {
            let Some(meta) = func.value_meta(op) else {
                return false;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return true;
            }
            let op_iid = InstId::new(meta.def);
            let op_bb = func.inst_links[op_iid.index()].block;
            if op_bb.is_invalid() {
                return false;
            }
            if op_bb == lca {
                appears_before(func, lca, op_iid, insert_before)
            } else {
                dom.dominates(op_bb, lca)
            }
        });
        if !operands_ok {
            continue;
        }

        move_inst_before(func, iid, insert_before);
        // Update operand use-block tracking so producers can sink into `lca` immediately.
        for &op in &op_buf {
            if let Some(ubs) = use_blocks.get_mut(&op) {
                for ub in ubs {
                    if *ub == def_bb {
                        *ub = lca;
                        break;
                    }
                }
            }
        }
        moved_any = true;
    }

    moved_any
}

#[inline]
fn is_sinkable_pure_alu(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Bitcast
            | Opcode::ICmp
            | Opcode::Select
    )
}

#[inline]
fn is_call_like_barrier(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call
            | Opcode::TailCall
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::InlineAsm
    )
}

/// Returns `Some(hops)` when `lca` is strictly dominated by `def_bb` (`1..=8` idom hops),
/// passes through at least one single-predecessor conditional branch arm (so `lca` is not
/// unconditionally executed from `def_bb`), and crosses no call-like instruction in any
/// intermediate block strictly between `def_bb` and `lca`.
fn conditional_sink_hops(
    def_bb: BlockId,
    lca: BlockId,
    cfg: &CfgInfo,
    dom: &DomTree,
    block_has_call: &[bool],
) -> Option<usize> {
    let mut cur = lca;
    let mut saw_branch_arm = false;
    let mut hops = 0usize;
    while cur != def_bb {
        hops += 1;
        if hops > 8 {
            return None;
        }
        if cur != lca && block_has_call[cur.index()] {
            return None;
        }
        let preds = cfg.preds(cur);
        if preds.len() == 1 {
            let p = preds[0];
            if cfg.succs(p).len() >= 2 {
                saw_branch_arm = true;
            }
        }
        let idom = dom.idom(cur)?;
        if idom == cur || idom.is_invalid() {
            return None;
        }
        cur = idom;
    }
    saw_branch_arm.then_some(hops)
}

/// Sinks pure integer ALU / bitfield / cast expressions out of branching blocks into
/// strictly conditional dominated branch arms (never into deeper loops and never across
/// calls). Eliminates speculative unpack work on miss paths (e.g. `Table::get` unpacking
/// an entry before checking `k == key`).
fn sink_conditional_pure_defs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    // Quick check: at least one reachable block must be a single-predecessor branch arm.
    let has_branch_arm = cfg.rpo().iter().any(|&bb| {
        let preds = cfg.preds(bb);
        preds.len() == 1 && cfg.succs(preds[0]).len() >= 2 && is_non_eh_block(func, bb)
    });
    if !has_branch_arm {
        return false;
    }

    // Precompute per-block call presence and collect candidates from blocks that have
    // a multi-successor branch/switch terminator (stopping backwards at the first call
    // barrier in each block so no candidate ever sinks across a call inside `def_bb`).
    let mut block_has_call = vec![false; func.blocks.len()];
    let mut candidates: Vec<InstId> = Vec::new();
    let mut use_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();

    for &bb in cfg.rpo().iter().rev() {
        let can_branch_out = cfg.succs(bb).len() >= 2;
        let mut saw_call = false;
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let prev = func.inst_links[iid.index()].prev;
            let inst = &func.insts[iid.index()];
            if is_call_like_barrier(inst.op) {
                saw_call = true;
                block_has_call[bb.index()] = true;
            } else if can_branch_out
                && !saw_call
                && inst.result.is_valid()
                && is_sinkable_pure_alu(inst.op)
            {
                candidates.push(iid);
                use_blocks.entry(inst.result).or_default();
            }
            iid = prev;
        }
    }
    if candidates.is_empty() {
        return false;
    }

    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(inst);
                let mut i = 0;
                while i + 1 < ops.len() {
                    let pred = BlockId::new(ops[i]);
                    let val = ValueId::new(ops[i + 1]);
                    if cfg.is_reachable(pred)
                        && let Some(ubs) = use_blocks.get_mut(&val)
                    {
                        ubs.push(pred);
                    }
                    i += 2;
                }
            } else if matches!(
                inst.op,
                Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
            ) {
                let req_bb = dom.idom(bb).unwrap_or(bb);
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(req_bb);
                    }
                });
            } else {
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(bb);
                    }
                });
            }
        }
    }

    let mut moved_any = false;
    let mut op_buf: Vec<ValueId> = Vec::with_capacity(4);
    let mut ext_ops: Vec<ValueId> = Vec::with_capacity(4);
    for iid in candidates {
        let def_bb = func.inst_links[iid.index()].block;
        if def_bb.is_invalid() || !cfg.is_reachable(def_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let res = inst.result;
        let Some(ublocks) = use_blocks.get(&res) else {
            continue;
        };
        if ublocks.is_empty() {
            continue;
        }

        let mut lca = ublocks[0];
        for &ub in &ublocks[1..] {
            lca = dom_lca(dom, lca, ub);
            if lca.is_invalid() {
                break;
            }
        }
        if lca.is_invalid() || lca == def_bb || !dom.dominates(def_bb, lca) {
            continue;
        }
        if loops.loop_depth(lca) > loops.loop_depth(def_bb) || !is_non_eh_block(func, lca) {
            continue;
        }
        let Some(hops) = conditional_sink_hops(def_bb, lca, cfg, dom, &block_has_call) else {
            continue;
        };

        let Some(insert_before) = find_insert_point(func, lca, res) else {
            continue;
        };
        if insert_before == iid {
            continue;
        }

        op_buf.clear();
        ext_ops.clear();
        for_each_safe_inst_use(func, &inst, |v| {
            op_buf.push(v);
            let is_const = func
                .value_meta(v)
                .is_some_and(|m| m.flags.contains(ValueFlags::CONST));
            if !is_const && !use_blocks.contains_key(&v) && !ext_ops.contains(&v) {
                ext_ops.push(v);
            }
        });
        // Guard live-range expansion: allow at most 2 distinct external non-candidate live
        // inputs across a direct branch (`hops == 1`), and at most 1 across multi-hop sinks
        // (sibling pure-ALU candidates in `def_bb` sink right behind `iid` in reverse order).
        if (hops == 1 && ext_ops.len() > 2) || (hops > 1 && ext_ops.len() > 1) {
            continue;
        }
        if !inst_operands_dominate_block(func, dom, &op_buf, lca, Some(insert_before)) {
            continue;
        }

        move_inst_before(func, iid, insert_before);
        for &op in &op_buf {
            if let Some(ubs) = use_blocks.get_mut(&op) {
                for ub in ubs {
                    if *ub == def_bb {
                        *ub = lca;
                        break;
                    }
                }
            }
        }
        moved_any = true;
    }

    moved_any
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ExitSinkOutcome {
    Unchanged,
    Moved,
    SplitEdges,
}

fn inst_operands_dominate_block(
    func: &Function,
    dom: &DomTree,
    op_buf: &[ValueId],
    target_bb: BlockId,
    insert_before: Option<InstId>,
) -> bool {
    op_buf.iter().all(|&op| {
        let Some(meta) = func.value_meta(op) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let op_iid = InstId::new(meta.def);
        let op_bb = func.inst_links[op_iid.index()].block;
        if op_bb.is_invalid() {
            return false;
        }
        if op_bb == target_bb {
            insert_before.is_some_and(|ib| appears_before(func, target_bb, op_iid, ib))
        } else {
            dom.dominates(op_bb, target_bb)
        }
    })
}

fn clone_pure_inst_before(func: &mut Function, src_inst: Inst, before: InstId) -> ValueId {
    let ty = func.values[src_inst.result.index()].ty;
    let next_iid = func.insts.len() as u32;
    let new_val = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let raw_ops: Vec<u32> = func.inst_raw_operands(&src_inst).to_vec();
    let (ops_start, ops_len) = func.push_operands(&raw_ops);
    func.insert_inst_before(
        before,
        Inst {
            op: src_inst.op,
            flags: src_inst.flags,
            result: new_val,
            ops_start,
            ops_len,
            aux: src_inst.aux,
        },
    );
    new_val
}

fn replace_phi_incoming_val(
    func: &mut Function,
    phi_iid: InstId,
    pred: BlockId,
    old_val: ValueId,
    new_val: ValueId,
) {
    let inst = func.insts[phi_iid.index()];
    let (start, len) = crate::passes::util::operand_pool_span(func, &inst);
    let mut i = 0;
    while i + 1 < len {
        if BlockId::new(func.operand_pool[start + i]) == pred
            && ValueId::new(func.operand_pool[start + i + 1]) == old_val
        {
            func.operand_pool[start + i + 1] = new_val.raw();
        }
        i += 2;
    }
}

fn rename_all_phi_preds(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        let inst = func.insts[cur.index()];
        let next = func.inst_links[cur.index()].next;
        if inst.op != Opcode::Phi {
            break;
        }
        let (start, len) = crate::passes::util::operand_pool_span(func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if BlockId::new(func.operand_pool[start + i]) == old_pred {
                func.operand_pool[start + i] = new_pred.raw();
            }
            i += 2;
        }
        cur = next;
    }
}

fn is_non_eh_block(func: &Function, bb: BlockId) -> bool {
    let first_non_phi = func
        .block_insts(bb)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi);
    match first_non_phi {
        Some(fi) => {
            let fop = func.insts[fi.index()].op;
            !fop.is_eh_pad() && fop != Opcode::CatchSwitch
        }
        None => false,
    }
}

/// Sinks loop-exit-only pure instructions (`PtrOffset`, `Add`, `Sub`, `ICmp`, `Select`,
/// `ZExt`, `SExt`, `Trunc`, `Bitcast`) out of loops in three sound ways:
/// 1. Into a single-predecessor exit block dominating all live uses.
/// 2. Onto exiting `Branch -> Phi` critical edges (for multi-predecessor match-exit blocks
///    like `memchr`/`memchr2`/`memchr3` NEON scan loops, creating at most 1 cold edge block
///    per `(pred, exit_bb)` and cloning cheap pure defs across `<= 4` edges).
/// 3. Cloning cheap `PtrOffset`/`Add`/`Sub`/`Select`/cast defs into `2..=4` disjoint
///    single-predecessor exit blocks when no single exit dominates every use.
fn sink_loop_exit_only_defs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> ExitSinkOutcome {
    let num_orig_blocks = func.blocks.len();
    let mut moved_any = false;
    let mut op_buf: Vec<ValueId> = Vec::with_capacity(4);
    let mut edge_blocks: FxHashMap<(BlockId, BlockId), BlockId> = FxHashMap::default();

    for lp in loops.loops.iter().rev() {
        let loop_blocks: rustc_hash::FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

        // Collect unique single-predecessor non-EH exit blocks.
        let mut single_pred_exits: Vec<(BlockId, BlockId)> = Vec::new();
        let mut has_any_branch_exit = false;
        let mut has_any_non_eh_exit = false;
        for &bb in &lp.blocks {
            let term_id = func.blocks[bb.index()].last_inst;
            if term_id.is_invalid() {
                continue;
            }
            let term = &func.insts[term_id.index()];
            if term.op == Opcode::Invoke {
                continue;
            }
            let is_split_branch = term.op == Opcode::Branch && {
                let tops = func.inst_raw_operands(term);
                tops.len() >= 3 && tops[1] != tops[2]
            };
            for &succ in cfg.succs(bb) {
                if loop_blocks.contains(&succ) || loops.loop_depth(succ) >= lp.depth {
                    continue;
                }
                if !is_non_eh_block(func, succ) {
                    continue;
                }
                has_any_non_eh_exit = true;
                if is_split_branch {
                    has_any_branch_exit = true;
                }
                if cfg.preds(succ) == [bb]
                    && dom.dominates(bb, succ)
                    && !single_pred_exits.contains(&(bb, succ))
                {
                    single_pred_exits.push((bb, succ));
                }
            }
        }
        if single_pred_exits.is_empty() && !has_any_branch_exit && !has_any_non_eh_exit {
            continue;
        }

        // Collect candidate pure definitions in reverse block order so users sink before producers.
        let mut candidates: Vec<InstId> = Vec::new();
        // Record `(dominance_block, inst_block, inst_id, is_phi)` for every live use of a candidate.
        let mut use_sites: FxHashMap<ValueId, Vec<(BlockId, BlockId, InstId, bool)>> =
            FxHashMap::default();
        for &bb in lp.blocks.iter().rev() {
            let mut iid = func.blocks[bb.index()].last_inst;
            while iid.is_valid() {
                let prev = func.inst_links[iid.index()].prev;
                let inst = &func.insts[iid.index()];
                if inst.result.is_valid()
                    && matches!(
                        inst.op,
                        Opcode::PtrOffset
                            | Opcode::Add
                            | Opcode::Sub
                            | Opcode::ICmp
                            | Opcode::Select
                            | Opcode::ZExt
                            | Opcode::SExt
                            | Opcode::Trunc
                            | Opcode::Bitcast
                    )
                {
                    candidates.push(iid);
                    use_sites.entry(inst.result).or_default();
                }
                iid = prev;
            }
        }
        if candidates.is_empty() {
            continue;
        }

        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let ops = func.inst_raw_operands(inst);
                    let mut i = 0;
                    while i + 1 < ops.len() {
                        let pred = BlockId::new(ops[i]);
                        let val = ValueId::new(ops[i + 1]);
                        if cfg.is_reachable(pred)
                            && let Some(sites) = use_sites.get_mut(&val)
                        {
                            sites.push((pred, bb, iid, true));
                        }
                        i += 2;
                    }
                } else {
                    for_each_safe_inst_use(func, inst, |v| {
                        if let Some(sites) = use_sites.get_mut(&v) {
                            sites.push((bb, bb, iid, false));
                        }
                    });
                }
            }
        }

        let mut split_in_loop = false;
        for iid in candidates {
            let def_bb = func.inst_links[iid.index()].block;
            if def_bb.is_invalid() || !loop_blocks.contains(&def_bb) {
                continue;
            }
            let inst = func.insts[iid.index()];
            let res = inst.result;
            let Some(sites) = use_sites.get(&res) else {
                continue;
            };
            if sites.is_empty() {
                continue;
            }

            let any_in_loop_non_phi = sites
                .iter()
                .any(|&(dom_bb, inst_bb, _, is_phi)| {
                    if is_phi {
                        loop_blocks.contains(&inst_bb)
                    } else {
                        loop_blocks.contains(&dom_bb)
                    }
                });
            if any_in_loop_non_phi {
                continue;
            }

            op_buf.clear();
            for_each_safe_inst_use(func, &inst, |v| op_buf.push(v));

            // If an earlier Shape 2 split in this round moved a consumer into a brand-new
            // block not yet present in `dom`, defer this producer to the next recomputed round.
            if split_in_loop
                && sites.iter().any(|&(db, ib, _, _)| {
                    db.index() >= num_orig_blocks || ib.index() >= num_orig_blocks
                })
            {
                continue;
            }

            // Shape 0 & 1: sink directly into a dominating non-EH exit block outside the loop
            // (LCA covers multi-predecessor exits with non-Phi uses, e.g. `memchr` match-exit
            // blocks where `hdr` dominates `found`; single-pred fallback preserves prior behavior).
            let no_in_loop_phi_pred = sites
                .iter()
                .all(|&(dom_bb, _, _, _)| !loop_blocks.contains(&dom_bb));
            if no_in_loop_phi_pred {
                let mut lca = sites[0].0;
                for &(dom_bb, _, _, _) in &sites[1..] {
                    lca = dom_lca(dom, lca, dom_bb);
                    if lca.is_invalid() {
                        break;
                    }
                }
                if lca.is_valid()
                    && lca != def_bb
                    && !loop_blocks.contains(&lca)
                    && loops.loop_depth(lca) < lp.depth
                    && is_non_eh_block(func, lca)
                    && dom.dominates(def_bb, lca)
                    && sites.iter().all(|&(dom_bb, inst_bb, _, is_phi)| {
                        !(is_phi && inst_bb == lca) && dom.dominates(lca, dom_bb)
                    })
                    && let Some(insert_before) = find_insert_point(func, lca, res)
                    && insert_before != iid
                    && inst_operands_dominate_block(
                        func,
                        dom,
                        &op_buf,
                        lca,
                        Some(insert_before),
                    )
                {
                    move_inst_before(func, iid, insert_before);
                    for &op in &op_buf {
                        if let Some(op_sites) = use_sites.get_mut(&op) {
                            for site in op_sites.iter_mut() {
                                if site.2 == iid && !site.3 {
                                    site.0 = lca;
                                    site.1 = lca;
                                }
                            }
                        }
                    }
                    moved_any = true;
                    continue;
                }
            }
            if no_in_loop_phi_pred && !single_pred_exits.is_empty() {
                let mut target_exit: Option<BlockId> = None;
                for &(_, exit_bb) in &single_pred_exits {
                    let all_dom = sites.iter().all(|&(dom_bb, inst_bb, _, is_phi)| {
                        if is_phi && inst_bb == exit_bb {
                            return false;
                        }
                        dom.dominates(exit_bb, dom_bb)
                    });
                    if all_dom {
                        target_exit = Some(exit_bb);
                        break;
                    }
                }
                if let Some(exit_bb) = target_exit
                    && let Some(insert_before) = find_insert_point(func, exit_bb, res)
                    && insert_before != iid
                    && inst_operands_dominate_block(
                        func,
                        dom,
                        &op_buf,
                        exit_bb,
                        Some(insert_before),
                    )
                {
                    move_inst_before(func, iid, insert_before);
                    for &op in &op_buf {
                        if let Some(op_sites) = use_sites.get_mut(&op) {
                            for site in op_sites.iter_mut() {
                                if site.2 == iid && !site.3 {
                                    site.0 = exit_bb;
                                    site.1 = exit_bb;
                                }
                            }
                        }
                    }
                    moved_any = true;
                    continue;
                }

                // Shape 3: clone cheap `PtrOffset`/`Add`/`Sub`/`Select`/cast across 2..=4 disjoint single-pred exits.
                if matches!(
                    inst.op,
                    Opcode::PtrOffset
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Select
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::Trunc
                        | Opcode::Bitcast
                ) && single_pred_exits.len() >= 2
                {
                    let mut site_targets: Vec<BlockId> = Vec::with_capacity(sites.len());
                    let mut needed: Vec<BlockId> = Vec::new();
                    let mut all_covered = true;
                    for &(dom_bb, inst_bb, _, is_phi) in sites {
                        let Some((_, exit_bb)) = single_pred_exits.iter().copied().find(
                            |&(_, eb)| {
                                !(is_phi && inst_bb == eb) && dom.dominates(eb, dom_bb)
                            },
                        ) else {
                            all_covered = false;
                            break;
                        };
                        site_targets.push(exit_bb);
                        if !needed.contains(&exit_bb) {
                            needed.push(exit_bb);
                        }
                    }
                    if all_covered
                        && (2..=4).contains(&needed.len())
                        && needed.iter().all(|&eb| {
                            find_insert_point(func, eb, res).is_some_and(|ib| {
                                ib != iid
                                    && inst_operands_dominate_block(func, dom, &op_buf, eb, Some(ib))
                            })
                        })
                        && needed.iter().enumerate().all(|(i, &a)| {
                            needed
                                .iter()
                                .enumerate()
                                .all(|(j, &b)| i == j || !dom.dominates(a, b))
                        })
                    {
                        let sites_snapshot = sites.clone();
                        let first_exit = needed[0];
                        let first_before = find_insert_point(func, first_exit, res).unwrap();
                        move_inst_before(func, iid, first_before);
                        for &op in &op_buf {
                            if let Some(op_sites) = use_sites.get_mut(&op) {
                                for site in op_sites.iter_mut() {
                                    if site.2 == iid && !site.3 {
                                        site.0 = first_exit;
                                        site.1 = first_exit;
                                    }
                                }
                            }
                        }
                        for &extra_exit in &needed[1..] {
                            let before = find_insert_point(func, extra_exit, res).unwrap();
                            let clone_v = clone_pure_inst_before(func, inst, before);
                            let clone_iid = InstId::new(func.values[clone_v.index()].def);
                            for (&(dom_bb, _, use_iid, is_phi), &assigned_exit) in
                                sites_snapshot.iter().zip(&site_targets)
                            {
                                if assigned_exit != extra_exit {
                                    continue;
                                }
                                if is_phi {
                                    replace_phi_incoming_val(func, use_iid, dom_bb, res, clone_v);
                                } else {
                                    crate::passes::util::replace_use_in_inst(
                                        func, use_iid, res, clone_v,
                                    );
                                }
                            }
                            for &op in &op_buf {
                                if let Some(op_sites) = use_sites.get_mut(&op) {
                                    op_sites.push((extra_exit, extra_exit, clone_iid, false));
                                }
                            }
                        }
                        moved_any = true;
                        continue;
                    }
                }
            }

            // Shape 2: every use is a `Phi` incoming on a non-EH exiting `Branch` edge
            // `pred -> exit_bb` outside the loop. Split the critical edge(s) (`<= 4`) so
            // `PtrOffset`/`Add`/`Sub`/`Select`/`ICmp` (and pure exit-only casts) move
            // completely out of the loop.
            if matches!(
                inst.op,
                Opcode::PtrOffset
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Select
                    | Opcode::ICmp
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
            ) {
                let mut edges: Vec<(BlockId, BlockId)> = Vec::new();
                let mut all_exiting_phi = true;
                for &(pred, exit_bb, _, is_phi) in sites {
                    let pred_term = func.blocks[pred.index()].last_inst;
                    if !is_phi
                        || !loop_blocks.contains(&pred)
                        || loop_blocks.contains(&exit_bb)
                        || loops.loop_depth(exit_bb) >= lp.depth
                        || !is_non_eh_block(func, exit_bb)
                        || !dom.dominates(def_bb, pred)
                        || pred_term.is_invalid()
                        || !inst_operands_dominate_block(
                            func,
                            dom,
                            &op_buf,
                            pred,
                            Some(pred_term),
                        )
                    {
                        all_exiting_phi = false;
                        break;
                    }
                    let already_split = edge_blocks.contains_key(&(pred, exit_bb));
                    if !already_split {
                        let term_id = func.blocks[pred.index()].last_inst;
                        if term_id.is_invalid() {
                            all_exiting_phi = false;
                            break;
                        }
                        let term = &func.insts[term_id.index()];
                        if term.op != Opcode::Branch {
                            all_exiting_phi = false;
                            break;
                        }
                        let tops = func.inst_raw_operands(term);
                        if tops.len() < 3 || tops[1] == tops[2] {
                            all_exiting_phi = false;
                            break;
                        }
                        if BlockId::new(tops[1]) != exit_bb && BlockId::new(tops[2]) != exit_bb {
                            all_exiting_phi = false;
                            break;
                        }
                    }
                    if !edges.contains(&(pred, exit_bb)) {
                        edges.push((pred, exit_bb));
                    }
                }
                let max_edges = if matches!(
                    inst.op,
                    Opcode::PtrOffset | Opcode::Add | Opcode::Sub | Opcode::Select
                ) {
                    6
                } else {
                    4
                };
                if !all_exiting_phi || edges.is_empty() || edges.len() > max_edges {
                    // Shape 4: mixed exiting-edge `Phi` + direct non-loop exit uses for cheap
                    // `PtrOffset`/`Add`/`Sub`/`Select` (e.g. `memchr` NEON scan `add p, 16/32/48`).
                    if matches!(
                        inst.op,
                        Opcode::PtrOffset | Opcode::Add | Opcode::Sub | Opcode::Select
                    ) {
                        #[derive(Copy, Clone, PartialEq, Eq)]
                        enum MixTarget {
                            Edge(BlockId, BlockId),
                            Block(BlockId),
                        }
                        let mut mix_targets: Vec<MixTarget> = Vec::new();
                        let mut site_target_idx: Vec<usize> = Vec::with_capacity(sites.len());
                        let mut has_edge = false;
                        let mut has_block = false;
                        let mut mix_ok = true;
                        for &(dom_bb, inst_bb, _, is_phi) in sites {
                            let tgt = if is_phi && loop_blocks.contains(&dom_bb) {
                                let pred = dom_bb;
                                let exit_bb = inst_bb;
                                let pred_term = func.blocks[pred.index()].last_inst;
                                if loop_blocks.contains(&exit_bb)
                                    || loops.loop_depth(exit_bb) >= lp.depth
                                    || !is_non_eh_block(func, exit_bb)
                                    || !dom.dominates(def_bb, pred)
                                    || pred_term.is_invalid()
                                    || !inst_operands_dominate_block(
                                        func,
                                        dom,
                                        &op_buf,
                                        pred,
                                        Some(pred_term),
                                    )
                                {
                                    mix_ok = false;
                                    break;
                                }
                                if !edge_blocks.contains_key(&(pred, exit_bb)) {
                                    let term = &func.insts[pred_term.index()];
                                    if term.op != Opcode::Branch {
                                        mix_ok = false;
                                        break;
                                    }
                                    let tops = func.inst_raw_operands(term);
                                    if tops.len() < 3
                                        || tops[1] == tops[2]
                                        || (BlockId::new(tops[1]) != exit_bb
                                            && BlockId::new(tops[2]) != exit_bb)
                                    {
                                        mix_ok = false;
                                        break;
                                    }
                                }
                                has_edge = true;
                                MixTarget::Edge(pred, exit_bb)
                            } else {
                                if loop_blocks.contains(&dom_bb)
                                    || loops.loop_depth(dom_bb) >= lp.depth
                                    || !is_non_eh_block(func, dom_bb)
                                    || !dom.dominates(def_bb, dom_bb)
                                    || (is_phi && inst_bb == dom_bb)
                                    || !find_insert_point(func, dom_bb, res).is_some_and(|ib| {
                                        ib != iid
                                            && inst_operands_dominate_block(
                                                func,
                                                dom,
                                                &op_buf,
                                                dom_bb,
                                                Some(ib),
                                            )
                                    })
                                {
                                    mix_ok = false;
                                    break;
                                }
                                has_block = true;
                                MixTarget::Block(dom_bb)
                            };
                            let idx = if let Some(pos) =
                                mix_targets.iter().position(|&t| t == tgt)
                            {
                                pos
                            } else {
                                let pos = mix_targets.len();
                                mix_targets.push(tgt);
                                pos
                            };
                            site_target_idx.push(idx);
                        }
                        let direct_bbs: Vec<BlockId> = mix_targets
                            .iter()
                            .filter_map(|&t| match t {
                                MixTarget::Block(b) => Some(b),
                                MixTarget::Edge(_, _) => None,
                            })
                            .collect();
                        let direct_disjoint = direct_bbs.iter().enumerate().all(|(i, &a)| {
                            direct_bbs
                                .iter()
                                .enumerate()
                                .all(|(j, &b)| i == j || !dom.dominates(a, b))
                        });
                        if mix_ok
                            && has_edge
                            && has_block
                            && mix_targets.len() <= 6
                            && direct_bbs.len() <= 4
                            && direct_disjoint
                        {
                            let sites_snapshot = sites.clone();
                            let mut target_bbs: Vec<BlockId> =
                                Vec::with_capacity(mix_targets.len());
                            for &t in &mix_targets {
                                match t {
                                    MixTarget::Edge(pred, exit_bb) => {
                                        let ebb =
                                            if let Some(&existing) =
                                                edge_blocks.get(&(pred, exit_bb))
                                            {
                                                existing
                                            } else {
                                                let ebb = func.create_block();
                                                let (j_start, j_len) =
                                                    func.push_operands(&[exit_bb.raw()]);
                                                func.append_inst(
                                                    ebb,
                                                    Inst {
                                                        op: Opcode::Jump,
                                                        flags: InstFlags::NONE,
                                                        result: ValueId::INVALID,
                                                        ops_start: j_start,
                                                        ops_len: j_len,
                                                        aux: 0,
                                                    },
                                                );
                                                let term_id = func.blocks[pred.index()].last_inst;
                                                let start =
                                                    crate::passes::util::operand_pool_span(
                                                        func,
                                                        &func.insts[term_id.index()],
                                                    )
                                                    .0;
                                                if BlockId::new(func.operand_pool[start + 1])
                                                    == exit_bb
                                                {
                                                    func.operand_pool[start + 1] = ebb.raw();
                                                } else if BlockId::new(
                                                    func.operand_pool[start + 2],
                                                ) == exit_bb
                                                {
                                                    func.operand_pool[start + 2] = ebb.raw();
                                                }
                                                rename_all_phi_preds(func, exit_bb, pred, ebb);
                                                edge_blocks.insert((pred, exit_bb), ebb);
                                                ebb
                                            };
                                        target_bbs.push(ebb);
                                    }
                                    MixTarget::Block(b) => target_bbs.push(b),
                                }
                            }
                            let first_bb = target_bbs[0];
                            let first_before = find_insert_point(func, first_bb, res)
                                .unwrap_or_else(|| func.blocks[first_bb.index()].last_inst);
                            move_inst_before(func, iid, first_before);
                            for &op in &op_buf {
                                if let Some(op_sites) = use_sites.get_mut(&op) {
                                    for site in op_sites.iter_mut() {
                                        if site.2 == iid && !site.3 {
                                            site.0 = first_bb;
                                            site.1 = first_bb;
                                        }
                                    }
                                }
                            }
                            let mut cloned_vals: Vec<ValueId> = vec![ValueId::INVALID; target_bbs.len()];
                            cloned_vals[0] = res;
                            for (ti, &tbb) in target_bbs.iter().enumerate().skip(1) {
                                let before = find_insert_point(func, tbb, res)
                                    .unwrap_or_else(|| func.blocks[tbb.index()].last_inst);
                                let clone_v = clone_pure_inst_before(func, inst, before);
                                let clone_iid = InstId::new(func.values[clone_v.index()].def);
                                cloned_vals[ti] = clone_v;
                                for &op in &op_buf {
                                    if let Some(op_sites) = use_sites.get_mut(&op) {
                                        op_sites.push((tbb, tbb, clone_iid, false));
                                    }
                                }
                            }
                            for (&(s_dom, _, use_iid, is_phi), &ti) in
                                sites_snapshot.iter().zip(&site_target_idx)
                            {
                                if ti == 0 {
                                    continue;
                                }
                                let clone_v = cloned_vals[ti];
                                if is_phi {
                                    let pred_bb = match mix_targets[ti] {
                                        MixTarget::Edge(_, _) => target_bbs[ti],
                                        MixTarget::Block(_) => s_dom,
                                    };
                                    replace_phi_incoming_val(func, use_iid, pred_bb, res, clone_v);
                                } else {
                                    crate::passes::util::replace_use_in_inst(
                                        func, use_iid, res, clone_v,
                                    );
                                }
                            }
                            split_in_loop = true;
                            moved_any = true;
                        }
                    }
                    continue;
                }
                // Only clone multi-edge defs when cheap single-op address/arithmetic/select math.
                if edges.len() > 1
                    && !matches!(
                        inst.op,
                        Opcode::PtrOffset | Opcode::Add | Opcode::Sub | Opcode::Select
                    )
                {
                    continue;
                }

                let sites_snapshot = sites.clone();
                let mut created_edge_bbs: Vec<BlockId> = Vec::with_capacity(edges.len());
                for &(pred, exit_bb) in &edges {
                    let edge_bb = if let Some(&existing) = edge_blocks.get(&(pred, exit_bb)) {
                        existing
                    } else {
                        let ebb = func.create_block();
                        let (j_start, j_len) = func.push_operands(&[exit_bb.raw()]);
                        func.append_inst(
                            ebb,
                            Inst {
                                op: Opcode::Jump,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: j_start,
                                ops_len: j_len,
                                aux: 0,
                            },
                        );
                        let term_id = func.blocks[pred.index()].last_inst;
                        let start = crate::passes::util::operand_pool_span(
                            func,
                            &func.insts[term_id.index()],
                        )
                        .0;
                        if BlockId::new(func.operand_pool[start + 1]) == exit_bb {
                            func.operand_pool[start + 1] = ebb.raw();
                        } else if BlockId::new(func.operand_pool[start + 2]) == exit_bb {
                            func.operand_pool[start + 2] = ebb.raw();
                        }
                        rename_all_phi_preds(func, exit_bb, pred, ebb);
                        edge_blocks.insert((pred, exit_bb), ebb);
                        ebb
                    };
                    created_edge_bbs.push(edge_bb);
                }

                let first_edge_bb = created_edge_bbs[0];
                let first_before = find_insert_point(func, first_edge_bb, res)
                    .unwrap_or_else(|| func.blocks[first_edge_bb.index()].last_inst);
                move_inst_before(func, iid, first_before);
                for &op in &op_buf {
                    if let Some(op_sites) = use_sites.get_mut(&op) {
                        for site in op_sites.iter_mut() {
                            if site.2 == iid && !site.3 {
                                site.0 = first_edge_bb;
                                site.1 = first_edge_bb;
                            }
                        }
                    }
                }
                for (edge_idx, &(pred, exit_bb)) in edges.iter().enumerate().skip(1) {
                    let ebb = created_edge_bbs[edge_idx];
                    let before = find_insert_point(func, ebb, res)
                        .unwrap_or_else(|| func.blocks[ebb.index()].last_inst);
                    let clone_v = clone_pure_inst_before(func, inst, before);
                    let clone_iid = InstId::new(func.values[clone_v.index()].def);
                    for &(s_pred, s_exit, phi_iid, is_phi) in &sites_snapshot {
                        if is_phi && s_pred == pred && s_exit == exit_bb {
                            replace_phi_incoming_val(func, phi_iid, ebb, res, clone_v);
                        }
                    }
                    for &op in &op_buf {
                        if let Some(op_sites) = use_sites.get_mut(&op) {
                            op_sites.push((ebb, ebb, clone_iid, false));
                        }
                    }
                }
                split_in_loop = true;
                moved_any = true;
            }
        }
        if split_in_loop {
            return ExitSinkOutcome::SplitEdges;
        }
    }

    if moved_any {
        ExitSinkOutcome::Moved
    } else {
        ExitSinkOutcome::Unchanged
    }
}

/// Returns `true` when `lca` (which has `loop_depth > def_depth`) does NOT dominate
/// all backedge latches of every enclosing loop deeper than `def_depth` — i.e., `lca`
/// executes only on a conditional/cold branch inside the loop rather than every iteration.
fn is_cold_branch_in_loop(
    lca: BlockId,
    def_depth: u16,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut cur = loops.loop_of(lca);
    let mut checked_any = false;
    while let Some(lid) = cur {
        let lp = loops.get(lid);
        if lp.depth <= def_depth {
            break;
        }
        checked_any = true;
        // If `lca` dominates all latches of this loop, it is on the unconditional hot
        // spine (executes on every loop iteration) -> keep the def hoisted!
        if lp.latches.iter().all(|&latch| dom.dominates(lca, latch)) {
            return false;
        }
        cur = lp.parent;
    }
    checked_any
}

fn dom_lca(dom: &DomTree, mut a: BlockId, b: BlockId) -> BlockId {
    if a == b {
        return a;
    }
    if a.is_invalid() || b.is_invalid() {
        return BlockId::INVALID;
    }
    // Walk `a` up the dominator tree until it dominates `b`.
    let mut steps = 0usize;
    while !dom.dominates(a, b) {
        let Some(idom) = dom.idom(a) else {
            return BlockId::INVALID;
        };
        if idom == a || idom.is_invalid() || steps > 10_000 {
            return BlockId::INVALID;
        }
        a = idom;
        steps += 1;
    }
    a
}

fn find_insert_point(func: &Function, bb: BlockId, val: ValueId) -> Option<InstId> {
    let mut first_valid: Option<InstId> = None;
    let mut last_inst: Option<InstId> = None;
    for iid in func.block_insts(bb) {
        last_inst = Some(iid);
        let inst = &func.insts[iid.index()];
        match inst.op {
            Opcode::Phi => {
                continue;
            }
            Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad => {
                if inst_uses_val(func, inst, val) {
                    // Cannot insert before an EH pad, so `val` cannot be sunk into `bb`.
                    return None;
                }
                continue;
            }
            Opcode::CatchSwitch => {
                // CatchSwitch is the block's sole terminator and cannot be preceded by ordinary ops.
                return None;
            }
            _ => {
                if first_valid.is_none() {
                    first_valid = Some(iid);
                }
                if inst_uses_val(func, inst, val) {
                    return Some(iid);
                }
            }
        }
    }
    // No direct non-Phi use in `bb`: insert right before the terminator (provided `bb`
    // has a valid non-CatchSwitch terminator).
    let term = last_inst?;
    if matches!(
        func.insts[term.index()].op,
        Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
    ) {
        return None;
    }
    first_valid.map(|_| term)
}

fn appears_before(func: &Function, bb: BlockId, a: InstId, b: InstId) -> bool {
    for iid in func.block_insts(bb) {
        if iid == a {
            return true;
        }
        if iid == b {
            return false;
        }
    }
    false
}

fn move_inst_before(func: &mut Function, inst_id: InstId, before: InstId) {
    func.unlink_inst(inst_id);
    let bb = func.inst_links[before.index()].block;
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[inst_id.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    func.inst_links[before.index()].prev = inst_id;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = inst_id;
    } else {
        func.blocks[bb.index()].first_inst = inst_id;
    }
}

#[inline]
fn inst_uses_val(func: &Function, inst: &Inst, target: ValueId) -> bool {
    let mut found = false;
    for_each_safe_inst_use(func, inst, |v| {
        if v == target {
            found = true;
        }
    });
    found
}

fn for_each_safe_inst_use(func: &Function, inst: &Inst, mut f: impl FnMut(ValueId)) {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap => {}
        Opcode::Branch | Opcode::Switch => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::Phi => {
            let mut i = 1;
            while i < ops.len() {
                f(ValueId::new(ops[i]));
                i += 2;
            }
        }
        Opcode::Invoke => {
            for &w in ops.iter().skip(2) {
                f(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                f(tok);
            }
        }
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
            for &w in ops {
                f(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                f(tok);
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            for &w in ops.iter().take(2) {
                f(ValueId::new(w));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for &w in ops.iter().take(3) {
                f(ValueId::new(w));
            }
        }
        Opcode::LandingPad => {}
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                parent_pad: Some(p),
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                f(*p);
            }
        }
        Opcode::CatchRet | Opcode::CleanupRet => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::InlineAsm => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for op in &asm.operands {
                    match *op {
                        AsmOperandKind::In { value, .. }
                        | AsmOperandKind::InOut {
                            in_value: value, ..
                        }
                        | AsmOperandKind::InLateOut {
                            in_value: value, ..
                        } => f(value),
                        _ => {}
                    }
                }
            }
        }
        _ => {
            for &w in ops {
                f(ValueId::new(w));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{DataSection, ICmpPred, ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn sink_cold_defs_sinks_conditional_branch_addr_but_keeps_loop_spine_hoisted() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let hot_data = mb.add_data("HOT_TBL", 1, DataSection::Rodata, vec![1, 2, 3, 4]);
        let cold_data = mb.add_data("COLD_LIT", 1, DataSection::Rodata, vec![9, 9]);
        let fid = mb.declare_function(
            "loop_with_cold_arm",
            vec![TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        let (bb0, bb_loop, bb_cold, bb_latch, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            [bb0, bb_loop, bb_cold, bb_latch, bb_exit] = std::array::from_fn(|_| fb.create_block());

            fb.switch_to_block(bb0);
            let [p_hot, p_cold] = [hot_data, cold_data].map(|d| fb.addr_of_data(d));
            let [zero, one, mask3] = [0u128, 1, 3].map(|v| fb.const_int(TypeId::I64, v));
            let two = fb.const_int(TypeId::I8, 2);
            fb.jump(bb_loop);

            fb.switch_to_block(bb_loop);
            let (i_phi_inst, i_phi) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let idx = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, i_phi, mask3);
            let elem_ptr = fb.ptr_offset(p_hot, idx);
            let v = fb.load(elem_ptr, TypeId::I8, 1);
            let is_cold = fb.icmp(ICmpPred::Eq, v, two);
            fb.branch(is_cold, bb_cold, bb_latch);

            fb.switch_to_block(bb_cold);
            let cv = fb.load(p_cold, TypeId::I8, 1);
            fb.ret(&[cv]);

            fb.switch_to_block(bb_latch);
            let next_i = fb.add(i_phi, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.branch(cont, bb_loop, bb_exit);

            fb.switch_to_block(bb_exit);
            fb.ret(&[v]);

            fb.add_phi_incoming(i_phi_inst, bb_latch, next_i);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .expect("SinkColdDefsPass must succeed");
        verify_module(&module).expect("module after SinkColdDefsPass must verify");

        let f = module.defined_func(fid).unwrap();
        let bb0_globals: Vec<u32> = f
            .block_insts(bb0)
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
            })
            .collect();
        let cold_globals: Vec<u32> = f
            .block_insts(bb_cold)
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
            })
            .collect();
        assert_eq!(bb0_globals, vec![hot_data.raw()], "hot loop-spine global must remain hoisted in bb0");
        assert_eq!(cold_globals, vec![cold_data.raw()], "cold branch global must sink into bb_cold");
    }

    #[test]
    fn sink_cold_defs_does_not_sink_catchpad_operand_after_catchpad() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let type_desc = mb.add_data("SEH_TYPE_DESC", 8, DataSection::Rodata, vec![0; 16]);
        let may_throw = mb.declare_extern(
            "may_throw",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let fid = mb.declare_function(
            "seh_catchpad_sink",
            vec![],
            vec![TypeId::I32],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_cont = fb.create_block();
            let bb_cs = fb.create_block();
            let bb_cp = fb.create_block();
            let bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let td_ptr = fb.addr_of_data(type_desc);
            let catch_slot = fb.create_slot(8, 8);
            let catch_ptr = fb.addr_of_slot(catch_slot);
            let zero = fb.const_int(TypeId::I32, 0);
            let one = fb.const_int(TypeId::I32, 1);
            fb.invoke(may_throw, &[], TypeId::VOID, bb_cont, bb_cs, None, None);

            fb.switch_to_block(bb_cont);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_cs);
            let (_, cs_tok) = fb.catch_switch(None, vec![bb_cp], None);

            fb.switch_to_block(bb_cp);
            let (_, cp_tok) = fb.catch_pad(cs_tok, &[td_ptr, zero, catch_ptr]);
            fb.catch_ret(cp_tok, bb_merge);

            fb.switch_to_block(bb_merge);
            let (_, res) = fb.phi(TypeId::I32, &[(bb_cont, zero), (bb_cp, one)]);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).expect("initial SEH IR must verify");
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .expect("SinkColdDefsPass must succeed on SEH catchpad");
        verify_module(&module).expect("SEH module after SinkColdDefsPass must verify");
    }

    fn block_ops(func: &Function, bb: BlockId) -> Vec<Opcode> {
        func.block_insts(bb)
            .map(|iid| func.insts[iid.index()].op)
            .collect()
    }

    #[test]
    fn sink_ptr_offset_sinks_past_load_store_and_negative_imm9() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // Case 1: sinks `p_next = PtrOffset(p, 8)` past `Load(p)`, preserving InstId/ValueId.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "sink_past_load",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let (bb0, p_next_val, load_val);
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let seed = fb.param(1);
                bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                p_next_val = fb.ptr_offset(p, c8);
                let _x = fb.add(seed, c8);
                load_val = fb.load(p, TypeId::I64, 8);
                let _y = fb.add(load_val, seed);
                fb.ret(&[p_next_val]);
                fb.finish();
            }
            let mut module = mb.finish();
            let orig_def = module.defined_func(fid).unwrap().value_meta(p_next_val).unwrap().def;
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            assert_eq!(f.value_meta(p_next_val).unwrap().def, orig_def);
            let load_id = InstId::new(f.value_meta(load_val).unwrap().def);
            let p_next_id = InstId::new(orig_def);
            assert_eq!(
                f.inst_links[load_id.index()].next,
                p_next_id,
                "PtrOffset must sit immediately after Load(p)"
            );
        }

        // Case 2: sinks past the last of two Loads on `p`, and supports non-self `Store(p, v)`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "sink_past_two_loads_and_store",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (p_next_val, q_next_val, l2_val);
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let q = fb.param(1);
                let val = fb.param(2);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let neg8 = fb.const_int(TypeId::I64, (-8i64 as u64) as u128);
                let c1 = fb.const_int(TypeId::I64, 1);
                p_next_val = fb.ptr_offset(p, neg8);
                q_next_val = fb.ptr_offset(q, c1);
                let l1 = fb.load(p, TypeId::I64, 8);
                l2_val = fb.load(p, TypeId::I64, 8);
                fb.store(q, val, 1);
                let p_i = fb.cast(Opcode::PtrToInt, p_next_val, TypeId::I64);
                let q_i = fb.cast(Opcode::PtrToInt, q_next_val, TypeId::I64);
                let s1 = fb.add(l1, l2_val);
                let s2 = fb.add(p_i, q_i);
                let out = fb.add(s1, s2);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut module = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            let l2_id = InstId::new(f.value_meta(l2_val).unwrap().def);
            let p_next_id = InstId::new(f.value_meta(p_next_val).unwrap().def);
            let q_next_id = InstId::new(f.value_meta(q_next_val).unwrap().def);
            assert_eq!(f.inst_links[l2_id.index()].next, p_next_id);
            let after_store = f.inst_links[q_next_id.index()].prev;
            assert_eq!(f.insts[after_store.index()].op, Opcode::Store);
        }
    }

    #[test]
    fn sink_ptr_offset_negative_soundness_cases() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // 1. Base `p` used after `Load(p)` in same block -> must NOT sink.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "no_sink_base_used_after",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb0;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let pn = fb.ptr_offset(p, c8);
                let v = fb.load(p, TypeId::I64, 8);
                let pi = fb.cast(Opcode::PtrToInt, p, TypeId::I64);
                let pni = fb.cast(Opcode::PtrToInt, pn, TypeId::I64);
                let s = fb.add(v, pi);
                let out = fb.add(s, pni);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut module = mb.finish();
            let before = block_ops(module.defined_func(fid).unwrap(), bb0);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            assert_eq!(block_ops(module.defined_func(fid).unwrap(), bb0), before);
        }

        // 2. Base `p` used in another block's Phi -> must NOT sink.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "no_sink_base_used_in_phi",
                vec![TypeId::PTR],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let bb0;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                bb0 = fb.create_block();
                let bb1 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let _pn = fb.ptr_offset(p, c8);
                let _v = fb.load(p, TypeId::I64, 8);
                fb.jump(bb1);
                fb.switch_to_block(bb1);
                let (_, pv) = fb.phi(TypeId::PTR, &[(bb0, p)]);
                fb.ret(&[pv]);
                fb.finish();
            }
            let mut module = mb.finish();
            let before = block_ops(module.defined_func(fid).unwrap(), bb0);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            assert_eq!(block_ops(module.defined_func(fid).unwrap(), bb0), before);
        }

        // 3. `p_next` is used before `Load(p)` -> must NOT sink past the use of `p_next`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "no_sink_past_p_next_use",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb0;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let pn = fb.ptr_offset(p, c1);
                let p2 = fb.ptr_offset(pn, c1);
                let v = fb.load(p, TypeId::I8, 1);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                let p2i = fb.cast(Opcode::PtrToInt, p2, TypeId::I64);
                let out = fb.add(v64, p2i);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut module = mb.finish();
            let before = block_ops(module.defined_func(fid).unwrap(), bb0);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            assert_eq!(block_ops(module.defined_func(fid).unwrap(), bb0), before);
        }

        // 4. `Store(p, p)` stores base pointer itself -> must NOT sink.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "no_sink_self_store",
                vec![TypeId::PTR],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let bb0;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let pn = fb.ptr_offset(p, c8);
                fb.store(p, p, 8);
                fb.ret(&[pn]);
                fb.finish();
            }
            let mut module = mb.finish();
            let before = block_ops(module.defined_func(fid).unwrap(), bb0);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            assert_eq!(block_ops(module.defined_func(fid).unwrap(), bb0), before);
        }

        // 5. Out-of-imm9 offset (256), zero offset, and OptLevel::Size -> must NOT sink.
        for (off_bits, level) in [
            (256u128, OptLevel::Default),
            ((-257i64 as u64) as u128, OptLevel::Default),
            (0u128, OptLevel::Default),
            (8u128, OptLevel::Size),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "no_sink_offset_or_level",
                vec![TypeId::PTR],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let bb0;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c = fb.const_int(TypeId::I64, off_bits);
                let pn = fb.ptr_offset(p, c);
                let _v = fb.load(p, TypeId::I64, 8);
                fb.ret(&[pn]);
                fb.finish();
            }
            let mut module = mb.finish();
            let before = block_ops(module.defined_func(fid).unwrap(), bb0);
            let level_cfg = OptPipelineConfig::for_level(level, target);
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &level_cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            assert_eq!(
                block_ops(module.defined_func(fid).unwrap(), bb0),
                before,
                "must not sink for off={off_bits}, level={level:?}"
            );
        }
    }

    #[test]
    fn sink_loop_exit_only_pure_defs_and_keep_loop_used_or_multi_pred_exit() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: `add`, `sub`, `ptr_offset`, and `icmp` used only in single-pred exit sink out.
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sink_exit_only",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            let bb_latch = fb.create_block();
            bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c5 = fb.const_int(TypeId::I64, 5);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let p_cur = fb.ptr_offset(p, i);
            let b = fb.load(p_cur, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            // Exit-only chain: `i_plus = i + 1`, `exit_diff = i_plus - 5`, `exit_flag = exit_diff != 0`.
            let i_plus = fb.add(i, one);
            let exit_ptr = fb.ptr_offset(p, i_plus);
            let exit_diff = fb.sub(i_plus, c5);
            let exit_flag = fb.icmp(ICmpPred::Ne, exit_diff, zero);
            let stop = fb.icmp(ICmpPred::Eq, b64, zero);
            fb.branch(stop, bb_exit, bb_latch);

            fb.switch_to_block(bb_latch);
            let next_i = fb.add(i, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi, bb_latch, next_i);
            fb.branch(cont, bb_hdr, bb_exit);

            // Second test uses a single-predecessor exit block below.
            fb.switch_to_block(bb_exit);
            let pi = fb.cast(Opcode::PtrToInt, exit_ptr, TypeId::I64);
            let flag64 = fb.cast(Opcode::ZExt, exit_flag, TypeId::I64);
            let out = fb.add(pi, flag64);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut multi_mod = mb.finish();
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(multi_mod.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&multi_mod).unwrap();
        let mf = multi_mod.defined_func(fid).unwrap();
        assert!(
            !block_ops(mf, bb_hdr).contains(&Opcode::Sub),
            "dominated multi-predecessor exit should receive sunk exit-only defs via Shape 0 LCA"
        );
        assert!(
            block_ops(mf, bb_exit).contains(&Opcode::Sub),
            "sunk Sub must land in dominated multi-pred bb_exit"
        );

        // Non-dominated multi-predecessor exit (`bb0 -> bb_exit` bypasses `bb_hdr`):
        // defs inside `bb_hdr` MUST NOT sink into `bb_exit`.
        let mut mb_nd = ModuleBuilder::new(target);
        let fid_nd = mb_nd.declare_function(
            "no_sink_nondom_exit",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr_nd;
        {
            let mut fb = mb_nd.build_function(fid_nd);
            let p = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            hdr_nd = fb.create_block();
            let bb_latch = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let has_iters = fb.icmp(ICmpPred::Ne, n, zero);
            fb.branch(has_iters, hdr_nd, bb_exit);

            fb.switch_to_block(hdr_nd);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let p_cur = fb.ptr_offset(p, i);
            let b = fb.load(p_cur, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let exit_add = fb.add(i, one);
            fb.switch(b64, bb_latch, vec![(0, bb_exit)]);

            fb.switch_to_block(bb_latch);
            let next_i = fb.add(i, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi, bb_latch, next_i);
            fb.branch(cont, hdr_nd, bb_exit);

            fb.switch_to_block(bb_exit);
            let (_, val) = fb.phi(TypeId::I64, &[(bb0, zero), (hdr_nd, exit_add), (bb_latch, next_i)]);
            fb.ret(&[val]);
            fb.finish();
        }
        let mut nd_mod = mb_nd.finish();
        let before_nd = block_ops(nd_mod.defined_func(fid_nd).unwrap(), hdr_nd);
        let mut analyses_nd = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(nd_mod.defined_func_mut(fid_nd).unwrap(), None, &cfg, &mut analyses_nd)
            .unwrap();
        verify_module(&nd_mod).unwrap();
        assert_eq!(
            block_ops(nd_mod.defined_func(fid_nd).unwrap(), hdr_nd),
            before_nd,
            "non-dominated multi-predecessor exit (with pre-loop bb0 -> bb_exit edge and Switch exit) must NOT sink defs from hdr_nd"
        );

        // Single-predecessor exit block: pure exit-only chain MUST sink into `bb_exit`.
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "sink_single_pred_exit",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (hdr2, exit2);
        {
            let mut fb = mb2.build_function(fid2);
            let p = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            hdr2 = fb.create_block();
            let latch2 = fb.create_block();
            exit2 = fb.create_block();
            let done2 = fb.create_block();

            fb.switch_to_block(bb0);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c5 = fb.const_int(TypeId::I64, 5);
            fb.jump(hdr2);

            fb.switch_to_block(hdr2);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let p_cur = fb.ptr_offset(p, i);
            let b = fb.load(p_cur, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let exit_add = fb.add(i, one);
            let exit_ptr = fb.ptr_offset(p, exit_add);
            let exit_sub = fb.sub(exit_add, c5);
            let exit_cmp = fb.icmp(ICmpPred::Ne, exit_sub, zero);
            let stop = fb.icmp(ICmpPred::Eq, b64, zero);
            fb.branch(stop, exit2, latch2);

            fb.switch_to_block(latch2);
            let next_i = fb.add(i, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi, latch2, next_i);
            fb.branch(cont, hdr2, done2);

            fb.switch_to_block(exit2);
            let pi = fb.cast(Opcode::PtrToInt, exit_ptr, TypeId::I64);
            let flag64 = fb.cast(Opcode::ZExt, exit_cmp, TypeId::I64);
            let out = fb.add(pi, flag64);
            fb.ret(&[out]);

            fb.switch_to_block(done2);
            fb.ret(&[zero]);
            fb.finish();
        }
        let mut single_mod = mb2.finish();
        let mut analyses2 = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(single_mod.defined_func_mut(fid2).unwrap(), None, &cfg, &mut analyses2)
            .unwrap();
        verify_module(&single_mod).unwrap();
        let f2 = single_mod.defined_func(fid2).unwrap();
        let hdr_ops = block_ops(f2, hdr2);
        let exit_ops = block_ops(f2, exit2);
        assert!(!hdr_ops.contains(&Opcode::Add), "exit-only Add must sink out of loop header");
        assert!(!hdr_ops.contains(&Opcode::Sub), "exit-only Sub must sink out of loop header");
        assert_eq!(
            hdr_ops.iter().filter(|&&o| o == Opcode::PtrOffset).count(),
            1,
            "only loop-used PtrOffset may stay in loop header"
        );
        assert_eq!(
            hdr_ops.iter().filter(|&&o| o == Opcode::ICmp).count(),
            1,
            "only loop branch ICmp may stay in loop header"
        );
        assert!(exit_ops.contains(&Opcode::Add));
        assert!(exit_ops.contains(&Opcode::Sub));
        assert!(exit_ops.contains(&Opcode::PtrOffset));
        assert!(exit_ops.contains(&Opcode::ICmp));
    }

    #[test]
    fn sink_loop_exit_only_ptr_offsets_on_phi_exit_edges() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "neon_scan_exit_phi",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_chk1);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            bb_chk1 = fb.create_block();
            let bb_latch = fb.create_block();
            let bb_match = fb.create_block();
            let bb_done = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_zero(TypeId::I64);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c64 = fb.const_int(TypeId::I64, 64);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (p_phi, p0) = fb.phi(TypeId::PTR, &[(bb0, base)]);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            // Exit-only pointer offsets (e.g. `add x11, x10, #0x10` / `#0x20`).
            let p1 = fb.ptr_offset(p0, c16);
            let p2 = fb.ptr_offset(p0, c32);
            let b0 = fb.load(p0, TypeId::I8, 1);
            let b0_64 = fb.cast(Opcode::ZExt, b0, TypeId::I64);
            let hit0 = fb.icmp(ICmpPred::Eq, b0_64, c0);
            fb.branch(hit0, bb_match, bb_chk1);

            fb.switch_to_block(bb_chk1);
            let hit1 = fb.icmp(ICmpPred::Eq, i, c16);
            fb.branch(hit1, bb_match, bb_latch);

            fb.switch_to_block(bb_latch);
            let p_next = fb.ptr_offset(p0, c64);
            let i_next = fb.add(i, c64);
            let cont = fb.icmp(ICmpPred::Ult, i_next, n);
            fb.add_phi_incoming(p_phi, bb_latch, p_next);
            fb.add_phi_incoming(i_phi, bb_latch, i_next);
            fb.branch(cont, bb_hdr, bb_done);

            fb.switch_to_block(bb_match);
            let (_, found) = fb.phi(TypeId::PTR, &[(bb_hdr, p1), (bb_chk1, p2)]);
            fb.ret(&[found]);

            fb.switch_to_block(bb_done);
            fb.ret(&[p0]);
            fb.finish();
        }

        let mut module = mb.finish();
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert!(
            !block_ops(f, bb_hdr).contains(&Opcode::PtrOffset),
            "exit-only PtrOffsets must sink out of the hot loop header onto cold exit edges"
        );
        assert!(
            !block_ops(f, bb_chk1).contains(&Opcode::PtrOffset),
            "check block must stay free of sunk PtrOffsets"
        );
    }

    #[test]
    fn sink_loop_exit_only_clones_across_two_single_pred_exits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "clone_two_exits",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let (bb_hdr, exit_a, exit_b);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            let bb_chk = fb.create_block();
            let bb_latch = fb.create_block();
            exit_a = fb.create_block();
            exit_b = fb.create_block();
            let bb_done = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_zero(TypeId::I64);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (p_phi, p0) = fb.phi(TypeId::PTR, &[(bb0, base)]);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            let p1 = fb.ptr_offset(p0, c16);
            let b = fb.load(p0, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let c_a = fb.icmp(ICmpPred::Eq, b64, c0);
            fb.branch(c_a, exit_a, bb_chk);

            fb.switch_to_block(bb_chk);
            let c_b = fb.icmp(ICmpPred::Eq, i, c16);
            fb.branch(c_b, exit_b, bb_latch);

            fb.switch_to_block(bb_latch);
            let p_next = fb.ptr_offset(p0, c32);
            let i_next = fb.add(i, c32);
            let cont = fb.icmp(ICmpPred::Ult, i_next, n);
            fb.add_phi_incoming(p_phi, bb_latch, p_next);
            fb.add_phi_incoming(i_phi, bb_latch, i_next);
            fb.branch(cont, bb_hdr, bb_done);

            fb.switch_to_block(exit_a);
            fb.ret(&[p1]);

            fb.switch_to_block(exit_b);
            let p1b = fb.ptr_offset(p1, c16);
            fb.ret(&[p1b]);

            fb.switch_to_block(bb_done);
            fb.ret(&[p0]);
            fb.finish();
        }
        let mut module = mb.finish();
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert!(!block_ops(f, bb_hdr).contains(&Opcode::PtrOffset));
        assert!(block_ops(f, exit_a).contains(&Opcode::PtrOffset));
        assert!(block_ops(f, exit_b).contains(&Opcode::PtrOffset));
    }

    #[test]
    fn sinks_pure_unpack_chain_into_conditional_match_arm() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function(
            "tt_probe_sink",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let (bb_probe, bb_match, bb_pack, bb_miss);
        {
            let mut fb = mb.build_function(fid);
            let raw = fb.param(0);
            let key = fb.param(1);
            let target = fb.param(2);
            bb_probe = fb.create_block();
            bb_match = fb.create_block();
            bb_pack = fb.create_block();
            bb_miss = fb.create_block();

            fb.switch_to_block(bb_probe);
            let c0 = fb.const_zero(TypeId::I64);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c40 = fb.const_int(TypeId::I64, 40);
            let m3 = fb.const_int(TypeId::I64, 3);
            let m16 = fb.const_int(TypeId::I64, 0xffff);
            let x = fb.binop(Opcode::Xor, InstFlags::NONE, raw, key);
            // Speculative unpack before checking `x == target` (matches `Table::get`).
            let shr_b = fb.binop(Opcode::LShr, InstFlags::NONE, raw, c40);
            let bound = fb.binop(Opcode::And, InstFlags::NONE, shr_b, m3);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, raw, m16);
            let shr_hi = fb.binop(Opcode::LShr, InstFlags::NONE, raw, c16);
            let hi = fb.binop(Opcode::And, InstFlags::NONE, shr_hi, m16);
            let shl_hi = fb.binop(Opcode::Shl, InstFlags::NONE, hi, c16);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo, shl_hi);
            let eq = fb.icmp(ICmpPred::Eq, x, target);
            fb.branch(eq, bb_match, bb_miss);

            fb.switch_to_block(bb_match);
            let has_bound = fb.icmp(ICmpPred::Ne, bound, c0);
            fb.branch(has_bound, bb_pack, bb_miss);

            fb.switch_to_block(bb_pack);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, packed, bound);
            fb.ret(&[out]);

            fb.switch_to_block(bb_miss);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target.clone());
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        // Only the key XOR and equality check should remain in `bb_probe`.
        let probe_ops = block_ops(f, bb_probe);
        assert!(
            !probe_ops.contains(&Opcode::LShr)
                && !probe_ops.contains(&Opcode::And)
                && !probe_ops.contains(&Opcode::Or)
                && !probe_ops.contains(&Opcode::Shl),
            "speculative unpack ops should sink out of bb_probe: {probe_ops:?}"
        );
        // `bound` extraction sinks into `bb_match`, while `packed` sinks all the way into `bb_pack`.
        let match_ops = block_ops(f, bb_match);
        assert!(match_ops.contains(&Opcode::LShr) && match_ops.contains(&Opcode::And));
        assert!(!match_ops.contains(&Opcode::Shl) && !match_ops.contains(&Opcode::Or));
        let pack_ops = block_ops(f, bb_pack);
        assert!(pack_ops.contains(&Opcode::Shl) && pack_ops.contains(&Opcode::Or));
    }

    #[test]
    fn sink_loop_exit_only_add_into_multi_pred_exit_lca() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sink_add_to_multi_pred_exit",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_found);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            let bb_chk = fb.create_block();
            let bb_latch = fb.create_block();
            bb_found = fb.create_block();
            let bb_done = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c64 = fb.const_int(TypeId::I64, 64);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            let cold_off = fb.add(i, c16);
            let p = fb.ptr_offset(base, i);
            let b = fb.load(p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let hit0 = fb.icmp(ICmpPred::Eq, b64, c1);
            fb.branch(hit0, bb_found, bb_chk);

            fb.switch_to_block(bb_chk);
            let hit1 = fb.icmp(ICmpPred::Eq, b64, c16);
            fb.branch(hit1, bb_found, bb_latch);

            fb.switch_to_block(bb_latch);
            let i_next = fb.add(i, c64);
            let cont = fb.icmp(ICmpPred::Ult, i_next, n);
            fb.add_phi_incoming(i_phi, bb_latch, i_next);
            fb.branch(cont, bb_hdr, bb_done);

            fb.switch_to_block(bb_found);
            let out = fb.add(cold_off, c1);
            fb.ret(&[out]);

            fb.switch_to_block(bb_done);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert!(
            !block_ops(f, bb_hdr).contains(&Opcode::Add),
            "exit-only Add must sink out of loop header into multi-pred exit LCA"
        );
        assert_eq!(
            block_ops(f, bb_found)
                .iter()
                .filter(|&&op| op == Opcode::Add)
                .count(),
            2,
            "sunk Add must land in bb_found before its user"
        );
    }

    #[test]
    fn sink_loop_exit_only_select_and_three_ptr_offsets_on_cold_exit_edge() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sink_neon_replace_bytes_offsets",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_found);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            let bb_latch = fb.create_block();
            bb_found = fb.create_block();
            let bb_done = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c48 = fb.const_int(TypeId::I64, 48);
            let c64 = fb.const_int(TypeId::I64, 64);
            let zero_p = fb.const_zero(TypeId::PTR);
            let pre_hit = fb.icmp(ICmpPred::Eq, n, c0);
            fb.branch(pre_hit, bb_found, bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (p_phi, p) = fb.phi(TypeId::PTR, &[(bb0, base)]);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            // Three cold-exit-only PtrOffsets feeding a Select pushed to a multi-pred exit Phi.
            let p16 = fb.ptr_offset(p, c16);
            let p32 = fb.ptr_offset(p, c32);
            let p48 = fb.ptr_offset(p, c48);
            let b = fb.load(p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let m1 = fb.icmp(ICmpPred::Eq, b64, c1);
            let m2 = fb.icmp(ICmpPred::Eq, b64, c2);
            let sel_a = fb.select(m1, p16, p32);
            let sel_b = fb.select(m2, p48, sel_a);
            let hit = fb.icmp(ICmpPred::Ne, b64, c0);
            fb.branch(hit, bb_found, bb_latch);

            fb.switch_to_block(bb_latch);
            let p_next = fb.ptr_offset(p, c64);
            let i_next = fb.add(i, c64);
            let cont = fb.icmp(ICmpPred::Ult, i_next, n);
            fb.add_phi_incoming(p_phi, bb_latch, p_next);
            fb.add_phi_incoming(i_phi, bb_latch, i_next);
            fb.branch(cont, bb_hdr, bb_done);

            fb.switch_to_block(bb_found);
            let (_, out_p) = fb.phi(TypeId::PTR, &[(bb0, zero_p), (bb_hdr, sel_b)]);
            fb.ret(&[out_p]);

            fb.switch_to_block(bb_done);
            fb.ret(&[zero_p]);
            fb.finish();
        }
        let mut module = mb.finish();
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        let hdr_ops = block_ops(f, bb_hdr);
        assert!(
            !hdr_ops.contains(&Opcode::PtrOffset),
            "all 3 cold-exit PtrOffsets must sink out of hot loop header, got {hdr_ops:?}"
        );
        assert!(
            !hdr_ops.contains(&Opcode::Select),
            "cold-exit Select chain must sink out of hot loop header, got {hdr_ops:?}"
        );
        let _ = bb_found;
    }

    #[test]
    fn sink_loop_exit_only_add_offsets_mixed_and_five_edge_exits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        // 1. Mixed exiting-edge Phi + direct single-pred exit use for 3 `add p, 16/32/48` defs.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "sink_memchr_mixed_adds",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_hdr;
            {
                let mut fb = mb.build_function(fid);
                let base = fb.param(0);
                let n = fb.param(1);
                let bb0 = fb.create_block();
                bb_hdr = fb.create_block();
                let bb_c1 = fb.create_block();
                let bb_c2 = fb.create_block();
                let bb_latch = fb.create_block();
                let bb_found = fb.create_block();
                let bb_alt = fb.create_block();
                let bb_done = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c48 = fb.const_int(TypeId::I64, 48);
                let c64 = fb.const_int(TypeId::I64, 64);
                let pre_hit = fb.icmp(ICmpPred::Eq, n, c0);
                fb.branch(pre_hit, bb_found, bb_hdr);

                fb.switch_to_block(bb_hdr);
                let (p_phi, p) = fb.phi(TypeId::I64, &[(bb0, base)]);
                let p16 = fb.add(p, c16);
                let p32 = fb.add(p, c32);
                let p48 = fb.add(p, c48);
                let h0 = fb.icmp(ICmpPred::Eq, p, c0);
                fb.branch(h0, bb_found, bb_c1);

                fb.switch_to_block(bb_c1);
                let h1 = fb.icmp(ICmpPred::Eq, p, c1);
                fb.branch(h1, bb_alt, bb_c2);

                fb.switch_to_block(bb_c2);
                let h2 = fb.icmp(ICmpPred::Eq, p, n);
                fb.branch(h2, bb_found, bb_latch);

                fb.switch_to_block(bb_latch);
                let p_next = fb.add(p, c64);
                let cont = fb.icmp(ICmpPred::Ult, p_next, n);
                fb.add_phi_incoming(p_phi, bb_latch, p_next);
                fb.branch(cont, bb_hdr, bb_done);

                fb.switch_to_block(bb_found);
                let (_, found_v) = fb.phi(TypeId::I64, &[(bb0, c0), (bb_hdr, p16), (bb_c2, p32)]);
                fb.ret(&[found_v]);

                fb.switch_to_block(bb_alt);
                let sum = fb.add(p16, p32);
                let sum2 = fb.add(sum, p48);
                fb.ret(&[sum2]);

                fb.switch_to_block(bb_done);
                fb.ret(&[c0]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            let hdr_ops = block_ops(f, bb_hdr);
            assert!(
                !hdr_ops.contains(&Opcode::Add),
                "all 3 mixed-exit Add offsets must sink out of bb_hdr, got {hdr_ops:?}"
            );
        }

        // 2. Five exiting Branch edges sharing one `add p, 16` into a multi-pred exit Phi.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "sink_five_edge_add",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_hdr;
            {
                let mut fb = mb.build_function(fid);
                let base = fb.param(0);
                let n = fb.param(1);
                let bb0 = fb.create_block();
                bb_hdr = fb.create_block();
                let cs: [BlockId; 4] = std::array::from_fn(|_| fb.create_block());
                let bb_latch = fb.create_block();
                let bb_found = fb.create_block();
                let bb_done = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.const_zero(TypeId::I64);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c64 = fb.const_int(TypeId::I64, 64);
                let pre = fb.icmp(ICmpPred::Eq, n, c0);
                fb.branch(pre, bb_found, bb_hdr);

                fb.switch_to_block(bb_hdr);
                let (p_phi, p) = fb.phi(TypeId::I64, &[(bb0, base)]);
                let p16 = fb.add(p, c16);
                let k0 = fb.const_int(TypeId::I64, 1);
                let h0 = fb.icmp(ICmpPred::Eq, p, k0);
                fb.branch(h0, bb_found, cs[0]);

                for idx in 0..4 {
                    fb.switch_to_block(cs[idx]);
                    let k = fb.const_int(TypeId::I64, (idx + 2) as u128);
                    let h = fb.icmp(ICmpPred::Eq, p, k);
                    let next = if idx < 3 { cs[idx + 1] } else { bb_latch };
                    fb.branch(h, bb_found, next);
                }

                fb.switch_to_block(bb_latch);
                let p_next = fb.add(p, c64);
                let cont = fb.icmp(ICmpPred::Ult, p_next, n);
                fb.add_phi_incoming(p_phi, bb_latch, p_next);
                fb.branch(cont, bb_hdr, bb_done);

                fb.switch_to_block(bb_found);
                let (_, found_v) = fb.phi(
                    TypeId::I64,
                    &[
                        (bb0, c0),
                        (bb_hdr, p16),
                        (cs[0], p16),
                        (cs[1], p16),
                        (cs[2], p16),
                        (cs[3], p16),
                    ],
                );
                fb.ret(&[found_v]);

                fb.switch_to_block(bb_done);
                fb.ret(&[c0]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut analyses = FunctionAnalysisCache::default();
            SinkColdDefsPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            assert!(
                !block_ops(f, bb_hdr).contains(&Opcode::Add),
                "5-edge exit-only Add must sink out of bb_hdr"
            );
        }
    }
}
