//! Loop unswitching for small innermost loops (`LoopUnswitchPass`).
//!
//! When a small innermost loop contains a loop-invariant conditional `Branch(cond, t, f)`
//! where one direction (`fast_dir`) skips heavy operations (a `Call`, `Invoke`, `Memcpy`,
//! `Memmove`, `Memset`, or integer division/remainder) and the reachable fast-path loop
//! subset is free of `Invoke`/EH/asm/switch constructs, hoists `Branch(cond, fast_hdr,
//! slow_bridge)` before loop entry:
//! - Clones ONLY the reachable `fast_blocks` subset for the `fast_dir` path, folding
//!   `Branch(cond, ..)` to an unconditional `Jump` and dropping dead incoming edges from
//!   merged `Phi`s.
//! - Retains the original loop behind `slow_bridge`, folding `Branch(cond, ..)` inside it
//!   to the opposite direction so neither loop re-tests `cond`.
//!
//! Classic Rust beneficiary: `alloc::vec::Vec::spec_extend_with` cloning an empty-buffer
//! `Clone` struct (`Utf8BoundedEntry::default()`), where `LICM` hoists `value.trans.len == 0`
//! and unswitching splits the zero-alloc fill path cleanly away from `___rust_alloc` + `memcpy`,
//! enabling downstream DSE (eliminating SEH drop-guard stores in the call-free fast loop)
//! and loop unrolling/vectorization.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, DomTree, LoopInfo, Tier};
use crate::passes::util::{
    for_each_inst_value_use, operand_pool_span, replace_terminator_target, replace_use_in_inst,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

const MAX_LOOP_BLOCKS: usize = 24;
const MAX_FAST_INSTS: usize = 96;
const MAX_ROUNDS: usize = 2;
const MAX_GUARDS: usize = 4;

/// Unswitches loop-invariant heavy-op-guarding branches in small innermost loops.
#[derive(Copy, Clone, Debug, Default)]
pub struct LoopUnswitchPass;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitUse {
    Inst(InstId),
    PhiInput(InstId, usize),
}

struct UnswitchPlan {
    ph: BlockId,
    hdr: BlockId,
    /// Ordered loop-invariant `(cond, fast_is_true)` guards chained in the preheader.
    guards: Vec<(ValueId, bool)>,
    /// Blocks cloned for the fast loop (strict subset of `lp.blocks`, reachable under `guards`).
    fast_blocks: Vec<BlockId>,
    /// Blocks inside `lp.blocks` whose `Branch(cond, bt, bf)` folds to `fast_is_true` in the clone
    /// (and to `!fast_is_true` in the original loop when `guards.len() == 1`).
    branch_folds: Vec<(BlockId, BlockId, BlockId, bool)>,
    /// `(src_in_fast, dst_outside_lp)` edges retained by the fast loop.
    fast_exits: FxHashSet<(BlockId, BlockId)>,
    fast_exit_targets: Vec<BlockId>,
    /// Escaping loop definitions that need LCSSA merge Phis at dominated exit blocks.
    exit_uses: Vec<(BlockId, ValueId, Vec<ExitUse>)>,
    exit_loop_preds: FxHashMap<BlockId, Vec<BlockId>>,
}

impl FunctionPass for LoopUnswitchPass {
    fn name(&self) -> &'static str {
        "loop-unswitch"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive
            || crate::optimize_for_size(cfg.level)
            || func.meta.cold
            || func.blocks.len() < 4
            || !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut changed = false;
        for _ in 0..MAX_ROUNDS {
            let plan = {
                let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
                loops
                    .loops
                    .iter()
                    .rev()
                    .find_map(|lp| plan_unswitch(func, graph, dom, lp, tiers.tier(lp.header)))
            };
            let Some(plan) = plan else {
                break;
            };
            apply_unswitch(func, &plan);
            func.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn is_heavy_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call
            | Opcode::Invoke
            | Opcode::IndirectCall
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::UDiv
            | Opcode::SDiv
            | Opcode::URem
            | Opcode::SRem
    )
}

/// Returns `true` if `v` is guaranteed not to be `poison`/`undef` at loop preheader `ph`
/// (or is evaluated unconditionally at `lp.header`).
fn is_non_poison_branch_cond(func: &Function, v: ValueId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstInt | Opcode::ConstZero | Opcode::Load | Opcode::AtomicLoad => true,
        Opcode::Not | Opcode::ZExt | Opcode::SExt | Opcode::Trunc => {
            if inst.flags != InstFlags::NONE {
                return false;
            }
            func.inst_raw_operands(inst)
                .first()
                .is_some_and(|&r| is_non_poison_branch_cond(func, ValueId::new(r), depth - 1))
        }
        Opcode::ICmp | Opcode::And | Opcode::Or | Opcode::Xor => {
            let ops = func.inst_raw_operands(inst);
            ops.len() >= 2
                && is_non_poison_branch_cond(func, ValueId::new(ops[0]), depth - 1)
                && is_non_poison_branch_cond(func, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl | Opcode::LShr | Opcode::AShr => {
            if inst.flags.contains(InstFlags::NUW)
                || inst.flags.contains(InstFlags::NSW)
                || inst.flags.contains(InstFlags::EXACT)
            {
                return false;
            }
            let ops = func.inst_raw_operands(inst);
            ops.len() >= 2
                && is_non_poison_branch_cond(func, ValueId::new(ops[0]), depth - 1)
                && is_non_poison_branch_cond(func, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::ExtractResult => {
            let Some(&src_raw) = func.inst_raw_operands(inst).first() else {
                return false;
            };
            let Some(src_meta) = func.value_meta(ValueId::new(src_raw)) else {
                return false;
            };
            if src_meta.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let Some(src_inst) = func.insts.get(src_meta.def as usize) else {
                return false;
            };
            matches!(
                src_inst.op,
                Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow
            ) && {
                let sops = func.inst_raw_operands(src_inst);
                sops.len() >= 2
                    && is_non_poison_branch_cond(func, ValueId::new(sops[0]), depth - 1)
                    && is_non_poison_branch_cond(func, ValueId::new(sops[1]), depth - 1)
            }
        }
        _ => false,
    }
}

fn is_loop_invariant_val(func: &Function, v: ValueId, loop_set: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    func.inst_links
        .get(meta.def as usize)
        .is_some_and(|l| l.block.is_valid() && !loop_set.contains(&l.block))
}

fn block_clonable_for_fast(func: &Function, bb: BlockId) -> Option<usize> {
    if func.blocks[bb.index()].region.is_valid() {
        return None;
    }
    let mut count = 0usize;
    for iid in func.block_insts(bb) {
        let inst = &func.insts[iid.index()];
        if inst.op.is_eh_pad()
            || matches!(
                inst.op,
                Opcode::Invoke
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::InlineAsm
                    | Opcode::InlineAsmBr
                    | Opcode::Switch
                    | Opcode::Resume
                    | Opcode::CatchSwitch
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
            )
        {
            return None;
        }
        if !matches!(
            inst.op,
            Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::ConstInt | Opcode::ConstZero
        ) {
            count += 1;
        }
    }
    Some(count)
}

fn reachable_in_loop_when(
    func: &Function,
    hdr: BlockId,
    loop_set: &FxHashSet<BlockId>,
    guard_map: &FxHashMap<ValueId, bool>,
) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut order = Vec::new();
    let mut work = vec![hdr];
    visited.insert(hdr);
    while let Some(bb) = work.pop() {
        order.push(bb);
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = &func.insts[last.index()];
        let ops = func.inst_raw_operands(term);
        let mut push_succ = |b: BlockId| {
            if loop_set.contains(&b) && visited.insert(b) {
                work.push(b);
            }
        };
        match term.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    push_succ(BlockId::new(t));
                }
            }
            Opcode::Branch if ops.len() >= 3 => {
                let c = ValueId::new(ops[0]);
                let (bt, bf) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
                if let Some(&cond_val) = guard_map.get(&c) {
                    push_succ(if cond_val { bt } else { bf });
                } else {
                    push_succ(bt);
                    push_succ(bf);
                }
            }
            Opcode::Invoke if ops.len() >= 2 => {
                push_succ(BlockId::new(ops[0]));
                push_succ(BlockId::new(ops[1]));
            }
            Opcode::Switch if ops.len() >= 2 => {
                push_succ(BlockId::new(ops[1]));
                if let Some(sw) = func.aux_switches.get(term.aux as usize) {
                    for &(_, tgt) in &sw.cases {
                        push_succ(tgt);
                    }
                }
            }
            _ => {}
        }
    }
    order
}

fn count_skipped_heavy(func: &Function, lp: &LoopInfo, fast_set: &FxHashSet<BlockId>) -> usize {
    let mut skipped = 0usize;
    for &b in &lp.blocks {
        if fast_set.contains(&b) {
            continue;
        }
        for iid in func.block_insts(b) {
            if is_heavy_op(func.insts[iid.index()].op) {
                skipped += 1;
            }
        }
    }
    skipped
}

fn plan_unswitch(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: Tier,
) -> Option<UnswitchPlan> {
    if !lp.children.is_empty()
        || lp.blocks.len() < 3
        || lp.blocks.len() > MAX_LOOP_BLOCKS
        || func.blocks[lp.header.index()].cold
        || func.blocks[lp.header.index()].region.is_valid()
    {
        return None;
    }
    let hdr = lp.header;
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Require a single outside predecessor `ph` that dominates `hdr` and lives outside EH regions.
    let mut outside_preds = cfg_info
        .preds(hdr)
        .iter()
        .copied()
        .filter(|p| !loop_set.contains(p));
    let ph = outside_preds.next()?;
    if outside_preds.next().is_some()
        || func.blocks[ph.index()].cold
        || func.blocks[ph.index()].region.is_valid()
        || !dom.dominates(ph, hdr)
    {
        return None;
    }
    let ph_last = func.blocks[ph.index()].last_inst;
    if !ph_last.is_valid()
        || !matches!(func.insts[ph_last.index()].op, Opcode::Jump | Opcode::Branch)
    {
        return None;
    }

    // Collect all safe loop-invariant branches inside `lp` in RPO order (both interior branches
    // and loop-exiting invariant guards such as overflow / max-size checks).
    let mut inv_branches: Vec<(BlockId, ValueId, BlockId, BlockId, bool)> = Vec::new();
    let mut cond_rpo_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
    for (rpo_i, &bb) in lp.blocks.iter().enumerate() {
        if func.blocks[bb.index()].cold || func.blocks[bb.index()].region.is_valid() {
            continue;
        }
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = &func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(term);
        if ops.len() < 3 {
            continue;
        }
        let (cond, bt, bf) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
        let t_in = loop_set.contains(&bt);
        let f_in = loop_set.contains(&bf);
        if bt == bf || (!t_in && !f_in) || !is_loop_invariant_val(func, cond, &loop_set) {
            continue;
        }
        if let Some(meta) = func.value_meta(cond)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
        {
            let def_bb = func.inst_links[meta.def as usize].block;
            if !def_bb.is_valid() || !dom.dominates(def_bb, ph) {
                continue;
            }
        }
        let cond_exec_uncond = bb == hdr || lp.latches.iter().all(|&l| dom.dominates(bb, l));
        if !cond_exec_uncond && !is_non_poison_branch_cond(func, cond, 6) {
            continue;
        }
        cond_rpo_pos.entry(cond).or_insert(rpo_i);
        inv_branches.push((bb, cond, bt, bf, t_in && f_in));
    }

    // Seed each interior loop-invariant branch, then greedily fold any reachable loop-invariant
    // exiting guards (e.g. overflow/size-limit exits) and secondary heavy-op-skipping interior
    // branches (up to `MAX_GUARDS` total) into one preheader guard chain.
    type UnswitchCand = (Vec<(ValueId, bool)>, Vec<BlockId>, usize, usize);
    let mut candidates: Vec<UnswitchCand> = Vec::new();
    let mut seen_seeds = FxHashSet::default();
    for &(_, seed_cond, _, _, is_interior) in &inv_branches {
        if !is_interior || !seen_seeds.insert(seed_cond) {
            continue;
        }
        for seed_dir in [true, false] {
            let mut gmap = FxHashMap::default();
            gmap.insert(seed_cond, seed_dir);

            for _ in 1..MAX_GUARDS {
                let cur_fast = reachable_in_loop_when(func, hdr, &loop_set, &gmap);
                let cur_set: FxHashSet<BlockId> = cur_fast.iter().copied().collect();
                if !lp.latches.iter().any(|l| cur_set.contains(l)) {
                    break;
                }
                let cur_heavy = count_skipped_heavy(func, lp, &cur_set);
                let mut added = false;
                for &(b, c, t, _f, b_interior) in &inv_branches {
                    if !cur_set.contains(&b) || gmap.contains_key(&c) {
                        continue;
                    }
                    if !b_interior {
                        // Exiting invariant guard: stay in-loop on the fast path to prune cold/EH exits.
                        let stay_dir = loop_set.contains(&t);
                        gmap.insert(c, stay_dir);
                        added = true;
                        break;
                    }
                    // Secondary interior branch: fold only if one direction strictly skips more heavy ops.
                    let mut best: Option<(bool, usize)> = None;
                    for dir in [true, false] {
                        gmap.insert(c, dir);
                        let cand_fast = reachable_in_loop_when(func, hdr, &loop_set, &gmap);
                        let cand_set: FxHashSet<BlockId> = cand_fast.iter().copied().collect();
                        let has_latch = lp.latches.iter().any(|l| cand_set.contains(l));
                        let heavy = if has_latch {
                            count_skipped_heavy(func, lp, &cand_set)
                        } else {
                            0
                        };
                        gmap.remove(&c);
                        if heavy > cur_heavy && best.is_none_or(|(_, bh)| heavy > bh) {
                            best = Some((dir, heavy));
                        }
                    }
                    if let Some((dir, _)) = best {
                        gmap.insert(c, dir);
                        added = true;
                        break;
                    }
                }
                if !added {
                    break;
                }
            }

            let fast_blocks = reachable_in_loop_when(func, hdr, &loop_set, &gmap);
            if fast_blocks.len() >= lp.blocks.len() {
                continue;
            }
            let fast_set: FxHashSet<BlockId> = fast_blocks.iter().copied().collect();
            if !lp.latches.iter().any(|l| fast_set.contains(l)) {
                continue;
            }
            let skipped_heavy = count_skipped_heavy(func, lp, &fast_set);
            if skipped_heavy == 0 {
                continue;
            }
            let mut fast_insts = 0usize;
            let mut clonable = true;
            for &b in &fast_blocks {
                match block_clonable_for_fast(func, b) {
                    Some(n) => fast_insts += n,
                    None => {
                        clonable = false;
                        break;
                    }
                }
            }
            if !clonable || fast_insts == 0 || fast_insts > MAX_FAST_INSTS {
                continue;
            }
            let est_new = (fast_insts as u32).saturating_mul(4);
            if !allow_loop_expansion(OptLevel::Aggressive, tier, est_new, est_new.saturating_mul(2))
            {
                continue;
            }
            let mut guards: Vec<(ValueId, bool)> = gmap.into_iter().collect();
            guards.sort_by_key(|&(c, _)| (cond_rpo_pos.get(&c).copied().unwrap_or(usize::MAX), c.raw()));
            candidates.push((guards, fast_blocks, skipped_heavy, fast_insts));
        }
    }

    // Prefer the candidate skipping the most heavy ops, breaking ties by smaller fast clone.
    candidates.sort_by_key(|(gs, _, heavy, insts)| (std::cmp::Reverse(*heavy), *insts, gs.len()));
    let (guards, mut fast_blocks, _, _) = candidates.into_iter().next()?;
    let guard_map: FxHashMap<ValueId, bool> = guards.iter().copied().collect();
    // Keep RPO/original order for deterministic block creation.
    let fast_set: FxHashSet<BlockId> = fast_blocks.iter().copied().collect();
    fast_blocks = lp
        .blocks
        .iter()
        .copied()
        .filter(|b| fast_set.contains(b))
        .collect();

    // Collect every `Branch(cond, bt, bf)` inside `lp.blocks` controlled by `guard_map`.
    let mut branch_folds = Vec::new();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = &func.insts[last.index()];
        if term.op == Opcode::Branch {
            let ops = func.inst_raw_operands(term);
            if ops.len() >= 3
                && let Some(&fast_dir) = guard_map.get(&ValueId::new(ops[0]))
            {
                branch_folds.push((bb, BlockId::new(ops[1]), BlockId::new(ops[2]), fast_dir));
            }
        }
    }

    // Ensure every value used in `fast_blocks` that is defined inside `lp` is also defined inside
    // `fast_blocks` (guaranteed by dominance, double-checked defensively) and record exits.
    let mut loop_defs = FxHashSet::default();
    let mut fast_defs = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                loop_defs.insert(r);
                if fast_set.contains(&bb) {
                    fast_defs.insert(r);
                }
            }
        }
    }

    let mut fast_exits = FxHashSet::default();
    let mut fast_exit_targets = Vec::new();
    let mut record_exit = |src: BlockId, dst: BlockId| {
        if fast_exits.insert((src, dst)) && !fast_exit_targets.contains(&dst) {
            fast_exit_targets.push(dst);
        }
    };
    for &bb in &fast_blocks {
        let last = func.blocks[bb.index()].last_inst;
        let ti = func.insts[last.index()];
        let ops = func.inst_raw_operands(&ti);
        match ti.op {
            Opcode::Jump => {
                let dst = BlockId::new(ops[0]);
                if !loop_set.contains(&dst) {
                    record_exit(bb, dst);
                }
            }
            Opcode::Branch => {
                let c = ValueId::new(ops[0]);
                let (bt, bf) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
                if let Some(&fast_dir) = guard_map.get(&c) {
                    let chosen = if fast_dir { bt } else { bf };
                    if !loop_set.contains(&chosen) {
                        record_exit(bb, chosen);
                    }
                } else {
                    if !loop_set.contains(&bt) {
                        record_exit(bb, bt);
                    }
                    if !loop_set.contains(&bf) {
                        record_exit(bb, bf);
                    }
                }
            }
            _ => return None,
        }
    }

    // Verify any exit target of `fast_blocks` whose values escape the loop is loop-dedicated
    // (all its predecessors belong to `lp`) so we can insert clean LCSSA merge Phis.
    let lcssa_ok: Vec<BlockId> = fast_exit_targets
        .iter()
        .copied()
        .filter(|&eb| cfg_info.preds(eb).iter().all(|p| loop_set.contains(p)))
        .collect();
    let mut reached = vec![false; func.blocks.len()];
    let mut work = Vec::new();
    for &eb in &fast_exit_targets {
        if !reached[eb.index()] {
            reached[eb.index()] = true;
            work.push(eb);
        }
    }
    while let Some(bb) = work.pop() {
        for &s in cfg_info.succs(bb) {
            if !reached[s.index()] && !loop_set.contains(&s) {
                reached[s.index()] = true;
                work.push(s);
            }
        }
    }
    let owner_of = |site: BlockId| -> Option<BlockId> {
        let mut hit = None;
        for &eb in &lcssa_ok {
            if dom.dominates(eb, site) {
                if hit.is_some() {
                    return None;
                }
                hit = Some(eb);
            }
        }
        hit
    };
    let mut uses_map: FxHashMap<(BlockId, ValueId), Vec<ExitUse>> = FxHashMap::default();
    for (bi, &r) in reached.iter().enumerate() {
        if !r {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let is_fast_exit_tgt = fast_exit_targets.contains(&bb);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let (inputs, _) = func.inst_raw_operands(inst).as_chunks::<2>();
                for (i, &[pr, vr]) in inputs.iter().enumerate() {
                    let (pred, v) = (BlockId::new(pr), ValueId::new(vr));
                    if is_fast_exit_tgt && fast_set.contains(&pred) {
                        if loop_defs.contains(&v) && !fast_defs.contains(&v) {
                            return None;
                        }
                        continue;
                    }
                    if reached[pred.index()] && loop_defs.contains(&v) {
                        if !fast_defs.contains(&v) {
                            return None;
                        }
                        uses_map
                            .entry((owner_of(pred)?, v))
                            .or_default()
                            .push(ExitUse::PhiInput(iid, i));
                    }
                }
                continue;
            }
            let mut esc = Vec::new();
            for_each_inst_value_use(func, inst, |v| {
                if loop_defs.contains(&v) && !esc.contains(&v) {
                    esc.push(v);
                }
            });
            if !esc.is_empty() {
                let eb = owner_of(bb)?;
                for v in esc {
                    if !fast_defs.contains(&v) {
                        return None;
                    }
                    uses_map.entry((eb, v)).or_default().push(ExitUse::Inst(iid));
                }
            }
        }
    }
    let mut exit_uses: Vec<(BlockId, ValueId, Vec<ExitUse>)> =
        uses_map.into_iter().map(|((eb, v), u)| (eb, v, u)).collect();
    exit_uses.sort_by_key(|&(eb, v, _)| (eb.raw(), v.raw()));
    let mut exit_loop_preds = FxHashMap::default();
    for &(eb, _, _) in &exit_uses {
        exit_loop_preds
            .entry(eb)
            .or_insert_with(|| cfg_info.preds(eb).to_vec());
    }

    Some(UnswitchPlan {
        ph,
        hdr,
        guards,
        fast_blocks,
        branch_folds,
        fast_exits,
        fast_exit_targets,
        exit_uses,
        exit_loop_preds,
    })
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, ops: &[u32]) {
    let (os, ol) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn rename_phi_pred_in_block(func: &mut Function, bb: BlockId, old_p: BlockId, new_p: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == old_p.raw() {
                func.operand_pool[start + i] = new_p.raw();
            }
            i += 2;
        }
    }
}

fn add_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let mut raw = func.inst_raw_operands(&func.insts[phi_id.index()]).to_vec();
    raw.push(pred.raw());
    raw.push(val.raw());
    let (s, l) = func.push_operands(&raw);
    let inst = &mut func.insts[phi_id.index()];
    inst.ops_start = s;
    inst.ops_len = l;
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(p, v) in incomings {
        words.push(p.raw());
        words.push(v.raw());
    }
    let (s, l) = func.push_operands(&words);
    let res = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        aux: 0,
        ops_start: s,
        ops_len: l,
        result: res,
    };
    let first = func.blocks[bb.index()].first_inst;
    let iid = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    };
    func.values[res.index()].def = iid.raw();
    res
}

fn apply_unswitch(func: &mut Function, p: &UnswitchPlan) {
    let fast_set: FxHashSet<BlockId> = p.fast_blocks.iter().copied().collect();
    let fold_map: FxHashMap<BlockId, (BlockId, BlockId, bool)> = p
        .branch_folds
        .iter()
        .map(|&(b, t, f, dir)| (b, (t, f, dir)))
        .collect();

    let ph_region = func.blocks[p.ph.index()].region;
    let mut guard_bbs = Vec::with_capacity(p.guards.len());
    for _ in 0..p.guards.len() {
        let g = func.create_block();
        func.blocks[g.index()].region = ph_region;
        guard_bbs.push(g);
    }
    let slow_bridge = func.create_block();
    func.blocks[slow_bridge.index()].region = ph_region;
    let fast_entry_pred = *guard_bbs.last().expect("at least one guard");

    let mut block_map = FxHashMap::default();
    for &bb in &p.fast_blocks {
        let fbb = func.create_block();
        func.blocks[fbb.index()].cold = func.blocks[bb.index()].cold;
        func.blocks[fbb.index()].region = func.blocks[bb.index()].region;
        block_map.insert(bb, fbb);
    }
    let fast_hdr = block_map[&p.hdr];

    replace_terminator_target(func, p.ph, p.hdr, guard_bbs[0]);
    rename_phi_pred_in_block(func, p.hdr, p.ph, slow_bridge);
    append_void(func, slow_bridge, Opcode::Jump, &[p.hdr.raw()]);

    for (i, &(cond, fast_dir)) in p.guards.iter().enumerate() {
        let next_ok = if i + 1 < guard_bbs.len() {
            guard_bbs[i + 1]
        } else {
            fast_hdr
        };
        let (bt_guard, bf_guard) = if fast_dir {
            (next_ok, slow_bridge)
        } else {
            (slow_bridge, next_ok)
        };
        append_void(
            func,
            guard_bbs[i],
            Opcode::Branch,
            &[cond.raw(), bt_guard.raw(), bf_guard.raw()],
        );
    }

    // Clone only `fast_blocks`, folding guarded branches to their fast direction and pruning
    // skipped-predecessor incoming edges from Phis inside `fast_blocks`.
    let mut val_map = FxHashMap::default();
    let mut cloned = Vec::new();
    for &bb in &p.fast_blocks {
        let (fbb, term_id) = (block_map[&bb], func.blocks[bb.index()].last_inst);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let orig = func.insts[iid.index()];
            if iid == term_id
                && let Some(&(bt, bf, fast_dir)) = fold_map.get(&bb)
            {
                let chosen = if fast_dir { bt } else { bf };
                let stub = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    aux: 0,
                    ..orig
                };
                cloned.push((iid, fbb, stub, vec![chosen.raw()]));
                continue;
            }
            let raw_ops = func.inst_raw_operands(&orig).to_vec();
            let mut ni = orig;
            if orig.op == Opcode::Call {
                let cd = func.aux_calls[orig.aux as usize].clone();
                ni.aux = func.aux_calls.len() as u16;
                func.aux_calls.push(cd);
            }
            if orig.result.is_valid() {
                let ty = func.value_type(orig.result).unwrap();
                let flags = func.values[orig.result.index()].flags;
                let nv = func.alloc_value(func.insts.len() as u32, ty, flags);
                val_map.insert(orig.result, nv);
                ni.result = nv;
            }
            cloned.push((iid, fbb, ni, raw_ops));
        }
    }

    let rv = |v: ValueId| val_map.get(&v).copied().unwrap_or(v);
    let rb = |b: BlockId| block_map.get(&b).copied().unwrap_or(b);
    let mut scope_copies: Vec<(InstId, InstId)> = Vec::new();
    for (orig_iid, fbb, mut inst, mut raw_ops) in cloned {
        if !matches!(inst.op, Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec) {
            match inst.op {
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Trap
                | Opcode::Unreachable
                | Opcode::Fence => {}
                Opcode::Phi => {
                    let mut filtered = Vec::with_capacity(raw_ops.len());
                    for pair in raw_ops.as_chunks::<2>().0 {
                        let pred = BlockId::new(pair[0]);
                        let val = ValueId::new(pair[1]);
                        if fbb == fast_hdr && pred == slow_bridge {
                            filtered.push(fast_entry_pred.raw());
                            filtered.push(rv(val).raw());
                        } else if fast_set.contains(&pred) {
                            filtered.push(rb(pred).raw());
                            filtered.push(rv(val).raw());
                        }
                    }
                    raw_ops = filtered;
                }
                Opcode::Jump => {
                    if let Some(w) = raw_ops.first_mut() {
                        *w = rb(BlockId::new(*w)).raw();
                    }
                }
                Opcode::Branch => {
                    if raw_ops.len() >= 3 {
                        raw_ops[0] = rv(ValueId::new(raw_ops[0])).raw();
                        raw_ops[1] = rb(BlockId::new(raw_ops[1])).raw();
                        raw_ops[2] = rb(BlockId::new(raw_ops[2])).raw();
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    if let Some(w) = raw_ops.first_mut() {
                        *w = rv(ValueId::new(*w)).raw();
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    for w in raw_ops.iter_mut().take(2) {
                        *w = rv(ValueId::new(*w)).raw();
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    for w in raw_ops.iter_mut().take(3) {
                        *w = rv(ValueId::new(*w)).raw();
                    }
                }
                _ => {
                    for w in &mut raw_ops {
                        *w = rv(ValueId::new(*w)).raw();
                    }
                }
            }
            let (s, l) = func.push_operands(&raw_ops);
            inst.ops_start = s;
            inst.ops_len = l;
        }
        let actual_iid = func.append_inst(fbb, inst);
        if inst.result.is_valid() {
            func.values[inst.result.index()].def = actual_iid.raw();
        }
        scope_copies.push((orig_iid, actual_iid));
    }

    // Preserve scoped-noalias metadata on cloned memory instructions.
    if let Some(tbl) = func.alias_scopes.as_deref_mut()
        && !tbl.insts.is_empty()
    {
        let existing: FxHashMap<InstId, (u64, u64)> = tbl
            .insts
            .iter()
            .map(|&(id, scope, noalias)| (id, (scope, noalias)))
            .collect();
        for (orig_iid, new_iid) in scope_copies {
            if let Some(&(scope, noalias)) = existing.get(&orig_iid) {
                tbl.insts.push((new_iid, scope, noalias));
            }
        }
    }

    // When unswitching a single guard, fold `Branch(cond, bt, bf)` in the original (slow) loop
    // to `!fast_dir` so the slow loop also avoids re-testing `cond`. With chained guards, any
    // guard could have failed, so keep the original loop intact behind `slow_bridge`.
    if p.guards.len() == 1 {
        for &(bb, bt, bf, fast_dir) in &p.branch_folds {
            let slow_tgt = if fast_dir { bf } else { bt };
            let term_id = func.blocks[bb.index()].last_inst;
            if term_id.is_valid() && func.insts[term_id.index()].op == Opcode::Branch {
                let (os, ol) = func.push_operands(&[slow_tgt.raw()]);
                let ti = &mut func.insts[term_id.index()];
                ti.op = Opcode::Jump;
                ti.aux = 0;
                ti.ops_start = os;
                ti.ops_len = ol;
            }
        }
    }

    // Wire fast loop exits into existing exit-block Phis and insert LCSSA Phis for escaping defs.
    for &eb in &p.fast_exit_targets {
        let phis: Vec<InstId> = func
            .block_insts(eb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            for (pred, orig_v) in func.phi_incomings(&func.insts[phi_id.index()]) {
                if p.fast_exits.contains(&(pred, eb)) {
                    add_phi_incoming(func, phi_id, block_map[&pred], rv(orig_v));
                }
            }
        }
    }
    for (eb, orig_v, users) in &p.exit_uses {
        let ty = func.value_type(*orig_v).unwrap();
        let fast_v = rv(*orig_v);
        let preds = &p.exit_loop_preds[eb];
        let mut incs = Vec::with_capacity(preds.len() * 2);
        for &sp in preds {
            incs.push((sp, *orig_v));
            if p.fast_exits.contains(&(sp, *eb)) {
                incs.push((block_map[&sp], fast_v));
            }
        }
        let merged = insert_phi_at_top(func, *eb, ty, &incs);
        for &u in users {
            match u {
                ExitUse::Inst(iid) => {
                    replace_use_in_inst(func, iid, *orig_v, merged);
                }
                ExitUse::PhiInput(iid, i) => {
                    let (start, _) = operand_pool_span(func, &func.insts[iid.index()]);
                    func.operand_pool[start + 2 * i + 1] = merged.raw();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use super::LoopUnswitchPass;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, LicmPass, SccpPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn unswitches_invariant_zero_len_alloc_branch_out_of_fill_loop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let fid = mb.declare_function(
            "fill_entries",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let dst = b.param(0);
            let n = b.param(1);
            let elem_len = b.param(2);

            let bb_entry = b.create_block();
            let bb_hdr = b.create_block();
            let bb_alloc = b.create_block();
            let bb_zero = b.create_block();
            let bb_merge = b.create_block();
            let bb_exit = b.create_block();

            b.switch_to_block(bb_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let is_zero = b.icmp(ICmpPred::Eq, elem_len, c0);
            let has_work = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(has_work, bb_hdr, bb_exit);

            b.switch_to_block(bb_hdr);
            let (iv_inst, iv) = b.phi(TypeId::I64, &[]);
            b.branch(is_zero, bb_zero, bb_alloc);

            b.switch_to_block(bb_zero);
            let dangling = b.cast(Opcode::IntToPtr, c4, TypeId::PTR);
            b.jump(bb_merge);

            b.switch_to_block(bb_alloc);
            let raw = b.call(alloc_fid, &[elem_len, c4], TypeId::PTR, None, None).unwrap();
            b.jump(bb_merge);

            b.switch_to_block(bb_merge);
            let (_, ptr_phi) = b.phi(TypeId::PTR, &[(bb_zero, dangling), (bb_alloc, raw)]);
            let off = b.binop(Opcode::Mul, InstFlags::NONE, iv, c8);
            let slot_p = b.ptr_offset(dst, off);
            b.store(slot_p, ptr_phi, 8);
            let iv_next = b.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            let cont = b.icmp(ICmpPred::Ult, iv_next, n);
            b.add_phi_incoming(iv_inst, bb_entry, c0);
            b.add_phi_incoming(iv_inst, bb_merge, iv_next);
            b.branch(cont, bb_hdr, bb_exit);

            b.switch_to_block(bb_exit);
            let (_, res) = b.phi(TypeId::I64, &[(bb_entry, c0), (bb_merge, iv_next)]);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(LoopUnswitchPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // After unswitching, there must be a call-free loop storing the dangling ptr and a
        // separate slow loop containing the single `__rust_alloc` call.
        let f = &m.functions[0];
        let mut call_blocks = 0usize;
        let mut loop_backedges = 0usize;
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bb = wz_ir::BlockId::from_usize(bi);
            if f.block_insts(bb)
                .any(|id| f.insts[id.index()].op == Opcode::Call)
            {
                call_blocks += 1;
            }
            if blk.last_inst.is_valid() {
                let t = &f.insts[blk.last_inst.index()];
                if t.op == Opcode::Branch {
                    let ops = f.inst_raw_operands(t);
                    if ops[1] == bb.raw() || ops[2] == bb.raw() {
                        loop_backedges += 1;
                    }
                }
            }
        }
        assert_eq!(call_blocks, 1, "alloc call must stay in the slow loop only");
        assert!(
            loop_backedges >= 1,
            "fast zero-len path should simplify to a self-looping single-block loop"
        );
    }

    #[test]
    fn unswitches_chained_overflow_and_zero_len_guards_like_spec_extend_with() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let err_fid = mb.declare_extern(
            "handle_error",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "extend_like",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let dst = b.param(0);
            let n = b.param(1);
            let elem_len = b.param(2);
            let src = b.param(3);

            let bb_entry = b.create_block();
            let bb_hdr = b.create_block();
            let bb_chk_zero = b.create_block();
            let bb_zero = b.create_block();
            let bb_alloc = b.create_block();
            let bb_merge_ptr = b.create_block();
            let bb_copy = b.create_block();
            let bb_store = b.create_block();
            let bb_err = b.create_block();
            let bb_exit = b.create_block();

            b.switch_to_block(bb_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let has_work = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(has_work, bb_hdr, bb_exit);

            b.switch_to_block(bb_hdr);
            let (iv_inst, iv) = b.phi(TypeId::I64, &[]);
            let pair = b.int_overflow(Opcode::MulOverflow, false, elem_len, c8);
            let bytes = b.extract_result(pair, 0);
            let ovf = b.extract_result(pair, 1);
            b.branch(ovf, bb_err, bb_chk_zero);

            b.switch_to_block(bb_chk_zero);
            let is_zero = b.icmp(ICmpPred::Eq, bytes, c0);
            b.branch(is_zero, bb_zero, bb_alloc);

            b.switch_to_block(bb_zero);
            let dangling = b.cast(Opcode::IntToPtr, c4, TypeId::PTR);
            b.jump(bb_merge_ptr);

            b.switch_to_block(bb_alloc);
            let raw = b.call(alloc_fid, &[bytes, c4], TypeId::PTR, None, None).unwrap();
            b.jump(bb_merge_ptr);

            b.switch_to_block(bb_merge_ptr);
            let (_, p_phi) = b.phi(TypeId::PTR, &[(bb_zero, dangling), (bb_alloc, raw)]);
            let need_copy = b.icmp(ICmpPred::Ne, elem_len, c0);
            b.branch(need_copy, bb_copy, bb_store);

            b.switch_to_block(bb_copy);
            b.memcpy(p_phi, src, bytes, 4, false);
            b.jump(bb_store);

            b.switch_to_block(bb_store);
            let off = b.binop(Opcode::Mul, InstFlags::NONE, iv, c8);
            let slot_p = b.ptr_offset(dst, off);
            b.store(slot_p, p_phi, 8);
            let iv_next = b.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            let cont = b.icmp(ICmpPred::Ult, iv_next, n);
            b.add_phi_incoming(iv_inst, bb_entry, c0);
            b.add_phi_incoming(iv_inst, bb_store, iv_next);
            b.branch(cont, bb_hdr, bb_exit);

            b.switch_to_block(bb_err);
            b.call(err_fid, &[iv], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_exit);
            let (_, res) = b.phi(TypeId::I64, &[(bb_entry, c0), (bb_store, iv_next)]);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(LoopUnswitchPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let mut self_loop_clean = false;
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bb = wz_ir::BlockId::from_usize(bi);
            if blk.last_inst.is_valid() {
                let t = &f.insts[blk.last_inst.index()];
                if t.op == Opcode::Branch {
                    let ops = f.inst_raw_operands(t);
                    if (ops[1] == bb.raw() || ops[2] == bb.raw())
                        && !f.block_insts(bb).any(|id| {
                            matches!(f.insts[id.index()].op, Opcode::Call | Opcode::Memcpy)
                        })
                    {
                        self_loop_clean = true;
                    }
                }
            }
        }
        assert!(
            self_loop_clean,
            "chained unswitch must peel overflow + alloc + memcpy into a clean self-loop"
        );
    }
}
