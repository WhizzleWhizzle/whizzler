//! Loop-Invariant Code Motion (LICM) (`06-wz-opt.md` §3.4).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataSection, EhAux, FuncId, Function, ICmpPred,
    Inst, InstFlags, InstId, InstLink, Module, Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::alias::{
    BaseObj, KnownUnsignedBounds, PtrDecomp, alias_decomposed_with_bounds,
    alias_decomposed_with_param_safe, alias_with_module_and_param_safe,
    collect_dominating_unsigned_bounds, compute_noalias_param_safe, decompose_ptr,
    ptr_base_safe_noalias_param,
};
use crate::analysis::{
    AliasResult, AllocatorKind, CfgInfo, DomTree, EffectKind, EscapeKind, FnEffectSummary,
    LoopForest, LoopInfo, classify_inst_effect, compute_escape_map, ptr_base_noescape_slot,
    ptr_base_slot, ptr_is_heap_alloc,
};
use crate::passes::util::{
    batch_replace_uses, const_int_of, first_non_phi_inst, insert_const_int_before, inst_value_uses,
    rename_phi_pred, replace_terminator_target, split_block_before, unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Hoists loop-invariant pure expressions and alias-free guaranteed-to-execute loads
/// into dedicated loop preheaders, processing loops inner-to-outer.
pub struct LicmPass;

impl FunctionPass for LicmPass {
    fn name(&self) -> &'static str {
        "licm"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.len() < 2
            || !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
            || analyses.loop_forest(func).loops.is_empty()
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let has_eligible_preheader = analyses.loop_forest(func).loops.iter().any(|lp| {
            lp.preheader
                .is_some_and(|ph| preheader_jump_terminator(func, ph, lp.header).is_some())
        }) || {
            let (cfg_info, dom, loops) = analyses.cfg_dom_loops(func);
            loops
                .loops
                .iter()
                .any(|lp| splittable_branch_preheader(func, cfg_info, dom, lp).is_some())
        };
        if !has_eligible_preheader {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut cfg_info = analyses.cfg(func).clone();
        let mut dom = analyses.dom_tree(func).clone();
        let mut loops = analyses.loop_forest(func).clone();

        let effects = analyses.module_effects();
        let readonly_funcs = analyses.readonly_funcs();
        let mut escapes = compute_escape_map(func, effects);
        let mut param_safe = compute_noalias_param_safe(func, effects);
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let (mut changed, mut cfg_changed, mut done_headers) = (false, false, FxHashSet::<BlockId>::default());

        for _split_round in 0..12 {
            let mut round_cfg_changed = false;
            // `loops.loops` is ordered outer-before-inner by header RPO; iterate in reverse
            // so inner loops hoist into their preheaders before enclosing outer loops run.
            for lp in loops.loops.iter().rev() {
                if done_headers.contains(&lp.header) { continue; }
                let orig_ph = lp.preheader.and_then(|ph| {
                    preheader_jump_terminator(func, ph, lp.header).map(|ph_term| (ph, ph_term))
                });
                let split_branch = if orig_ph.is_none() {
                    splittable_branch_preheader(func, &cfg_info, &dom, lp)
                } else {
                    None
                };
                if orig_ph.is_none() && split_branch.is_none() {
                    continue;
                }
                let mut active_ph = orig_ph;
                let had_orig_ph = orig_ph.is_some();
                let mut loop_split_ph = false;

                let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
                let (loop_has_call, loop_has_hot_call) = super::licm_store_sink::classify_loop_calls(func, &lp.blocks);
                let mut spec_hoisted = 0usize;

                // Fixed-point hoisting in RPO order (`lp.blocks` is already sorted in RPO).
                loop {
                    let mut hoisted_any = false;
                    for &bb in &lp.blocks {
                        let insts: Vec<InstId> = func.block_insts(bb).collect();
                        for inst_id in insts {
                            let inst = func.insts[inst_id.index()];
                            if !is_hoist_candidate(func, &inst) || (inst.op == Opcode::AddrOfGlobal && loop_has_call && super::licm_store_sink::has_non_load_use_in_loop(func, &lp.blocks, inst.result)) {
                                continue;
                            }
                            if !all_operands_loop_invariant(func, &inst, &loop_blocks) {
                                continue;
                            }

                            let guaranteed = block_guaranteed_to_execute(&dom, lp, bb)
                                && !has_trapping_or_diverging_before(
                                    func,
                                    &cfg_info,
                                    &loops,
                                    lp,
                                    bb,
                                    inst_id,
                                    effects,
                                );
                            if !guaranteed && !super::licm_store_sink::allow_speculative_hoist(func, &dom, lp, bb, &inst, loop_has_hot_call, spec_hoisted) { continue; }

                            let effect = classify_inst_effect(func, &inst, effects);
                            let can_hoist = match effect {
                                EffectKind::Pure => {
                                    // Never speculatively hoist trapping FP-to-int conversions if not guaranteed.
                                    guaranteed || !matches!(inst.op, Opcode::FPToSI | Opcode::FPToUI)
                                }
                                EffectKind::ReadOnly if inst.op == Opcode::Load => {
                                    // Always anchor `load_provably_safe_at_preheader` at the pre-split
                                    // block (`orig_ph` or `split_branch.pred`), which is in-bounds of
                                    // `cfg_info`/`dom` and dominates `new_ph` immediately before entry.
                                    let safety_anchor_bb = orig_ph
                                        .map(|(ph, _)| ph)
                                        .or_else(|| split_branch.map(|(pred, _)| pred));
                                    !inst.flags.contains(InstFlags::VOLATILE)
                                        && (guaranteed
                                            || safety_anchor_bb.is_some_and(|ph| {
                                                load_provably_safe_at_preheader(
                                                    func,
                                                    module,
                                                    &cfg_info,
                                                    &dom,
                                                    ph,
                                                    inst_id,
                                                    ptr_bytes,
                                                    effects,
                                                    &escapes,
                                                    &param_safe,
                                                    cfg.allow_uninit_memcpy_scalarize,
                                                )
                                            }))
                                        && load_is_loop_memory_invariant(
                                            func,
                                            module,
                                            &cfg_info,
                                            &dom,
                                            effects,
                                            readonly_funcs,
                                            &escapes,
                                            &param_safe,
                                            lp,
                                            inst_id,
                                            ptr_bytes,
                                        )
                                }
                                _ => false,
                            };

                            if !can_hoist {
                                continue;
                            }

                            let (_, ph_term) = match active_ph {
                                Some(pair) => pair,
                                None => {
                                    let (outside_pred, branch_iid) = split_branch.unwrap();
                                    let new_ph = materialize_split_preheader(
                                        func,
                                        outside_pred,
                                        branch_iid,
                                        lp.header,
                                    );
                                    let pair = (new_ph, func.blocks[new_ph.index()].last_inst);
                                    active_ph = Some(pair);
                                    loop_split_ph = true;
                                    round_cfg_changed = true;
                                    cfg_changed = true;
                                    pair
                                }
                            };

                            // Drop poison-generating wrap/exact flags when hoisting speculatively.
                            if !guaranteed {
                                if effect == EffectKind::Pure { drop_speculative_flags(&mut func.insts[inst_id.index()]); }
                                drop_guarded_result_facts(func, inst.result);
                                if super::licm_store_sink::counts_toward_spec_budget(inst.op) { spec_hoisted += 1; }
                            }

                            move_inst_before(func, inst_id, ph_term);
                            hoisted_any = true;
                            changed = true;
                        }
                    }
                    if !hoisted_any {
                        break;
                    }
                }

                if !had_orig_ph {
                    if super::licm_store_sink::try_sink_loop_invariant_store(func, module, &cfg_info, lp, active_ph, split_branch, &loop_blocks, effects, &escapes, &param_safe, ptr_bytes) { changed = true; cfg_changed = true; round_cfg_changed = true; break; }
                    if loop_split_ph { break; }
                    done_headers.insert(lp.header); continue;
                }
                let (ph, ph_term) = orig_ph.unwrap();

                // Promote non-aliasing loop-invariant address load+store pairs (e.g. parser
                // cursor fields `self.pos`, `&mut Vec` `len`/`cap`) into SSA loop-carried
                // values with exit writebacks and cold-call flush/reload barriers.
                let mut promoted_cfg_changed = false;
                if try_promote_loop_fields(
                    func,
                    module,
                    &cfg_info,
                    &dom,
                    &loops,
                    lp,
                    ph,
                    ph_term,
                    &loop_blocks,
                    effects,
                    &escapes,
                    &param_safe,
                    ptr_bytes,
                    cfg.allow_uninit_memcpy_scalarize,
                    &mut promoted_cfg_changed,
                ) {
                    changed = true;
                    if promoted_cfg_changed {
                        cfg_changed = true;
                        round_cfg_changed = true;
                        break;
                    }
                }

                if super::licm_store_sink::try_constantize_loop_exit_conds(func, &cfg_info, &dom, lp, &loop_blocks) { changed = true; }
                if super::licm_store_sink::try_sink_loop_invariant_store(func, module, &cfg_info, lp, Some((ph, ph_term)), None, &loop_blocks, effects, &escapes, &param_safe, ptr_bytes) { changed = true; cfg_changed = true; round_cfg_changed = true; break; }
                // Delete provably-terminating empty pure counted loops.
                if lp.children.is_empty()
                    && try_delete_empty_counted_loop(
                        func,
                        &cfg_info,
                        &dom,
                        lp,
                        ph,
                        &loop_blocks,
                        (ptr_bytes * 8) as u8,
                    )
                {
                    changed = true; cfg_changed = true; round_cfg_changed = true; break;
                }
                done_headers.insert(lp.header);
            }

            if round_cfg_changed && _split_round + 1 < 12 {
                func.recompute_cfg();
                cfg_info = CfgInfo::compute(func);
                dom = DomTree::compute(func, &cfg_info);
                loops = LoopForest::compute(func, &cfg_info, &dom);
                if loops.loops.is_empty() {
                    break;
                }
                escapes = compute_escape_map(func, effects);
                param_safe = compute_noalias_param_safe(func, effects);
            } else {
                break;
            }
        }

        if cfg_changed {
            func.recompute_cfg();
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Deletes an innermost natural loop that:
/// 1. Has a unique preheader `ph` (`Jump(header)`), a single latch, and a single exiting
///    edge `(exiting_bb -> exit_bb)` where `exiting_bb` dominates the latch.
/// 2. Contains only side-effect-free, non-trapping instructions and `Jump`/`Branch` terminators.
/// 3. Defines no SSA value used outside the loop.
/// 4. Is mathematically guaranteed to terminate via a unit-step (`+1`/`-1`) induction
///    variable compared against a loop-invariant bound.
fn try_delete_empty_counted_loop(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    ph: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    ptr_bits: u8,
) -> bool {
    if lp.latches.len() != 1 {
        return false;
    }
    let latch = lp.latches[0];

    // 0. Ensure `lp.blocks` with the single backedge `(latch -> header)` removed is a DAG
    //    (rejects irreducible internal sub-cycles that `LoopForest` does not classify as children).
    if !loop_body_is_acyclic_without_backedge(cfg_info, lp, loop_blocks, latch) {
        return false;
    }

    // 1. Require a unique exiting edge `(exiting_bb, exit_bb)` out of the loop.
    let mut exit_edge: Option<(BlockId, BlockId)> = None;
    for &bb in &lp.blocks {
        for &succ in cfg_info.succs(bb) {
            if !loop_blocks.contains(&succ) {
                if exit_edge.is_some() {
                    return false;
                }
                exit_edge = Some((bb, succ));
            }
        }
    }
    let Some((exiting_bb, exit_bb)) = exit_edge else {
        return false;
    };
    if !dom.dominates(exiting_bb, latch) {
        return false;
    }

    // 2. Verify every instruction inside the loop is side-effect-free and non-trapping,
    //    and collect all SSA values defined inside the loop.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            if inst.op == Opcode::Phi {
                continue;
            }
            if inst.op.is_terminator() {
                if !matches!(inst.op, Opcode::Jump | Opcode::Branch) {
                    return false;
                }
                continue;
            }
            if inst.op.is_eh_pad() || matches!(inst.op, Opcode::FPToSI | Opcode::FPToUI) {
                return false;
            }
            if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                return false;
            }
        }
    }

    // 3. Ensure no loop-defined value escapes outside the loop (including into exit phis).
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            for u in inst_value_uses(func, &inst) {
                if loop_defs.contains(&u) {
                    return false;
                }
            }
        }
    }

    // 4. Prove finite termination on `exiting_bb`'s `Branch(cond, t_bb, f_bb)`.
    let term_id = func.blocks[exiting_bb.index()].last_inst;
    if term_id.is_invalid() {
        return false;
    }
    let term = func.insts[term_id.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let term_ops = func.inst_raw_operands(&term);
    if term_ops.len() < 3 {
        return false;
    }
    let cond_v = ValueId::new(term_ops[0]);
    let t_bb = BlockId::new(term_ops[1]);
    let f_bb = BlockId::new(term_ops[2]);
    let stay_when_true = if f_bb == exit_bb && loop_blocks.contains(&t_bb) {
        true
    } else if t_bb == exit_bb && loop_blocks.contains(&f_bb) {
        false
    } else {
        return false;
    };

    let Some(cond_def_id) = def_inst_of(func, cond_v) else {
        return false;
    };
    let cond_inst = func.insts[cond_def_id.index()];
    if cond_inst.op != Opcode::ICmp {
        return false;
    }
    let Some(raw_pred) = ICmpPred::from_u16(cond_inst.aux) else {
        return false;
    };
    let stay_pred = if stay_when_true {
        raw_pred
    } else {
        invert_icmp_pred(raw_pred)
    };
    let cmp_ops = func.inst_raw_operands(&cond_inst);
    if cmp_ops.len() < 2 {
        return false;
    }
    let lhs = ValueId::new(cmp_ops[0]);
    let rhs = ValueId::new(cmp_ops[1]);

    let terminates = if !loop_defs.contains(&rhs) {
        is_terminating_unit_iv(func, lp.header, ph, latch, lhs, stay_pred, ptr_bits)
    } else if !loop_defs.contains(&lhs) {
        is_terminating_unit_iv(
            func,
            lp.header,
            ph,
            latch,
            rhs,
            swap_icmp_pred(stay_pred),
            ptr_bits,
        )
    } else {
        false
    };
    if !terminates {
        return false;
    }

    // 5. Bypass the dead loop: `ph` jumps directly to `exit_bb`, `exit_bb` phis
    //    rename incoming predecessor `exiting_bb` -> `ph`, and every bypassed loop
    //    block is cleared to a single `Unreachable` so no stale Phi predecessors,
    //    stale `value_ranges`, or dangling loop-exit edges remain before CFG simplification.
    replace_terminator_target(func, ph, lp.header, exit_bb);
    rename_phi_pred(func, exit_bb, exiting_bb, ph);
    for &bb in &lp.blocks {
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            unlink_inst_clean(func, iid);
        }
        func.branch_weights.retain(|&(b, _, _)| b != bb);
        let iid = InstId::from_usize(func.insts.len());
        func.insts.push(Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        });
        func.inst_links.push(InstLink {
            prev: InstId::INVALID,
            next: InstId::INVALID,
            block: bb,
        });
        func.blocks[bb.index()].first_inst = iid;
        func.blocks[bb.index()].last_inst = iid;
    }
    true
}

/// Returns `true` iff the subgraph of `lp.blocks` with all loop backedges in
/// `backedges` removed is acyclic, and returns its topological ordering starting at `lp.header`.
fn loop_dag_topo_order(
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    backedges: &FxHashSet<(BlockId, BlockId)>,
) -> Option<Vec<BlockId>> {
    let mut in_deg: FxHashMap<BlockId, usize> = FxHashMap::default();
    for &bb in &lp.blocks {
        in_deg.insert(bb, 0);
    }
    for &bb in &lp.blocks {
        for &succ in cfg_info.succs(bb) {
            if !loop_blocks.contains(&succ) || backedges.contains(&(bb, succ)) {
                continue;
            }
            *in_deg.entry(succ).or_insert(0) += 1;
        }
    }
    let mut queue: Vec<BlockId> = Vec::new();
    for &bb in &lp.blocks {
        if in_deg.get(&bb).copied().unwrap_or(0) == 0 {
            queue.push(bb);
        }
    }
    // Ensure header is processed first when possible.
    if let Some(pos) = queue.iter().position(|&b| b == lp.header) {
        queue.swap(0, pos);
    }
    let mut order = Vec::with_capacity(lp.blocks.len());
    let mut idx = 0usize;
    while idx < queue.len() {
        let cur = queue[idx];
        idx += 1;
        order.push(cur);
        for &succ in cfg_info.succs(cur) {
            if !loop_blocks.contains(&succ) || backedges.contains(&(cur, succ)) {
                continue;
            }
            if let Some(d) = in_deg.get_mut(&succ) {
                *d -= 1;
                if *d == 0 {
                    queue.push(succ);
                }
            }
        }
    }
    if order.len() == lp.blocks.len() && order.first() == Some(&lp.header) {
        Some(order)
    } else {
        None
    }
}

/// Collects all blocks belonging to descendant loops of `lp` and all `(latch, header)`
/// backedges of `lp` and its descendants.
fn collect_loop_nest_backedges(
    loops: &LoopForest,
    lp: &LoopInfo,
) -> (FxHashSet<BlockId>, FxHashSet<(BlockId, BlockId)>) {
    let mut inner_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut backedges: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    for &latch in &lp.latches {
        backedges.insert((latch, lp.header));
    }
    let mut stack = lp.children.clone();
    while let Some(ci) = stack.pop() {
        let child = &loops.loops[ci.index()];
        for &b in &child.blocks {
            inner_blocks.insert(b);
        }
        for &latch in &child.latches {
            backedges.insert((latch, child.header));
        }
        stack.extend(child.children.iter().copied());
    }
    (inner_blocks, backedges)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DirtyState {
    False,
    True,
    Maybe,
}

impl DirtyState {
    fn join(self, other: Self) -> Self {
        if self == other { self } else { Self::Maybe }
    }
}

#[inline]
pub(crate) fn is_ptr_loop_invariant(func: &Function, ptr: ValueId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(ptr) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.is_invalid() || def_inst.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_inst.index()].block;
    def_bb.is_valid() && !loop_blocks.contains(&def_bb)
}

/// Returns `true` iff `ptr` points inside a local `StackSlot` with `[off, off + size)` in bounds.
fn is_inbounds_stack_slot(func: &Function, ptr: ValueId, size: u64) -> bool {
    let Some(def_id) = def_inst_of(func, ptr) else {
        return false;
    };
    let inst = func.insts[def_id.index()];
    match inst.op {
        Opcode::AddrOfSlot => {
            let Some(&slot_raw) = func.inst_raw_operands(&inst).first() else {
                return false;
            };
            func.slots
                .get(slot_raw as usize)
                .is_some_and(|s| u64::from(s.size) >= size)
        }
        Opcode::PtrOffset => {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return false;
            }
            let base = ValueId::new(ops[0]);
            let Some(base_def_id) = def_inst_of(func, base) else {
                return false;
            };
            let base_inst = func.insts[base_def_id.index()];
            if base_inst.op != Opcode::AddrOfSlot {
                return false;
            }
            let Some(&slot_raw) = func.inst_raw_operands(&base_inst).first() else {
                return false;
            };
            let Some(slot) = func.slots.get(slot_raw as usize) else {
                return false;
            };
            let Some((off_bits, off_w)) = const_int_of(func, ValueId::new(ops[1])) else {
                return false;
            };
            // Sign-extend offset width so negative offsets are rejected.
            let off_signed = if off_w > 0 && off_w < 128 {
                let sign = 1u128 << (off_w - 1);
                if (off_bits & sign) != 0 {
                    return false;
                }
                off_bits
            } else if off_w == 128 {
                if (off_bits >> 127) != 0 {
                    return false;
                }
                off_bits
            } else {
                return false;
            };
            off_signed
                .checked_add(u128::from(size))
                .is_some_and(|end| end <= u128::from(slot.size))
        }
        _ => false,
    }
}

/// Canonical structural identity for a loop-invariant constant-offset field pointer,
/// merging un-CSE'd `PtrOffset` derivations that provably `MustAlias`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum FieldAddrKey {
    /// Exact `(base, const_off_u64)` when `PtrDecomp` has `exact_terms && terms.is_empty()`.
    Decomposed(BaseObj, u64),
    /// Fallback exact SSA `ValueId` when pointer cannot be decomposed to a constant offset.
    ExactVal(ValueId),
}

#[inline]
fn field_addr_key(
    func: &Function,
    module: Option<&Module>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    ptr: ValueId,
) -> FieldAddrKey {
    let d = decomp_cache
        .entry(ptr)
        .or_insert_with(|| decompose_ptr(func, module, ptr));
    if let Some((base, off)) = d.exact_const_offset() {
        FieldAddrKey::Decomposed(base, off)
    } else {
        FieldAddrKey::ExactVal(ptr)
    }
}

/// Promotes non-aliasing loop-invariant address load+store pairs in innermost DAG-body loops
/// into SSA loop-carried values with writeback stores on loop exits.
#[allow(clippy::too_many_arguments)]
fn try_promote_loop_fields(
    func: &mut Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    ph: BlockId,
    ph_term: InstId,
    loop_blocks: &FxHashSet<BlockId>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
    allow_uninit_memcpy_scalarize: bool,
    cfg_changed: &mut bool,
) -> bool {
    const MAX_PROMOTED_PER_LOOP: usize = 16;

    if lp.latches.is_empty() || lp.exiting_blocks.is_empty() {
        return false;
    }
    let (inner_loop_blocks, all_backedges) = collect_loop_nest_backedges(loops, lp);
    let Some(mut topo) = loop_dag_topo_order(cfg_info, lp, loop_blocks, &all_backedges) else {
        return false;
    };
    let mut loop_blocks = loop_blocks.clone();
    let loop_blocks = &mut loop_blocks;

    // Require header's only non-loop predecessor to be `ph`, and reject loops where
    // any non-header loop block has an outside (e.g. unreachable) predecessor.
    if cfg_info
        .preds(lp.header)
        .iter()
        .any(|&p| !loop_blocks.contains(&p) && p != ph)
        || topo.iter().any(|&bb| {
            bb != lp.header
                && cfg_info
                    .preds(bb)
                    .iter()
                    .any(|p| !loop_blocks.contains(p))
        })
    {
        return false;
    }

    // Collect distinct candidate structural `(FieldAddrKey, ty)` groups that have both Load
    // and Store in `lp.blocks` and at least one loop-invariant representative pointer `rep_ptr`
    // (merging un-CSE'd `PtrOffset` instructions that share exact `(BaseObj, const_off)`).
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut load_seen: FxHashMap<FieldAddrKey, TypeId> = FxHashMap::default();
    let mut store_seen: FxHashSet<FieldAddrKey> = FxHashSet::default();
    let mut key_rep_ptr: FxHashMap<FieldAddrKey, ValueId> = FxHashMap::default();
    let mut key_matching_ptrs: FxHashMap<FieldAddrKey, FxHashSet<ValueId>> = FxHashMap::default();
    let mut bad_keys: FxHashSet<FieldAddrKey> = FxHashSet::default();
    let mut store_order: Vec<FieldAddrKey> = Vec::new();
    let mut load_order: Vec<FieldAddrKey> = Vec::new();
    let mut load_order_seen: FxHashSet<FieldAddrKey> = FxHashSet::default();
    for &bb in &topo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    let p = ValueId::new(ops[0]);
                    let key = field_addr_key(func, module, &mut decomp_cache, p);
                    if is_ptr_loop_invariant(func, p, loop_blocks) {
                        key_rep_ptr.entry(key).or_insert(p);
                    }
                    key_matching_ptrs.entry(key).or_default().insert(p);
                    if load_order_seen.insert(key) {
                        load_order.push(key);
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        bad_keys.insert(key);
                        continue;
                    };
                    if ty.is_token() || ty.is_pair() || ty.byte_size(ptr_bytes).is_none() {
                        bad_keys.insert(key);
                        continue;
                    }
                    if let Some(&prev_ty) = load_seen.get(&key) {
                        if prev_ty != ty {
                            bad_keys.insert(key);
                        }
                    } else {
                        load_seen.insert(key, ty);
                    }
                }
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let p = ValueId::new(ops[0]);
                    let key = field_addr_key(func, module, &mut decomp_cache, p);
                    if is_ptr_loop_invariant(func, p, loop_blocks) {
                        key_rep_ptr.entry(key).or_insert(p);
                    }
                    key_matching_ptrs.entry(key).or_default().insert(p);
                    let Some(ty) = func.value_type(ValueId::new(ops[1])) else {
                        bad_keys.insert(key);
                        continue;
                    };
                    if ty.is_token() || ty.is_pair() || ty.byte_size(ptr_bytes).is_none() {
                        bad_keys.insert(key);
                        continue;
                    }
                    if let Some(&prev_ty) = load_seen.get(&key) {
                        if prev_ty != ty {
                            bad_keys.insert(key);
                        }
                    } else {
                        load_seen.insert(key, ty);
                    }
                    if store_seen.insert(key) {
                        store_order.push(key);
                    }
                }
                _ => {}
            }
        }
    }
    let mut candidates: Vec<(FieldAddrKey, ValueId, TypeId, u64)> = Vec::new();
    for key in store_order {
        if !bad_keys.contains(&key)
            && let Some(&rep_ptr) = key_rep_ptr.get(&key)
            && let Some(&ty) = load_seen.get(&key)
            && let Some(sz) = ty.byte_size(ptr_bytes)
        {
            candidates.push((key, rep_ptr, ty, u64::from(sz)));
        }
    }
    if super::licm_store_sink::loop_has_cold_barrier(func, module, &topo) {
        let mut ro_added = 0usize;
        for key in load_order {
            if ro_added >= 4 {
                break;
            }
            if !store_seen.contains(&key)
                && !bad_keys.contains(&key)
                && let Some(&rep_ptr) = key_rep_ptr.get(&key)
                && let Some(&ty) = load_seen.get(&key)
                && let Some(sz) = ty.byte_size(ptr_bytes)
            {
                candidates.push((key, rep_ptr, ty, u64::from(sz)));
                ro_added += 1;
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let mut cur_cfg = cfg_info.clone();
    let mut cur_dom: Option<DomTree> = None;
    let mut block_bounds_cache: FxHashMap<BlockId, KnownUnsignedBounds> = FxHashMap::default();
    let mut promoted_count = 0usize;
    let mut any_promoted = false;

    for (key, ptr, ty, sz) in candidates {
        if promoted_count >= MAX_PROMOTED_PER_LOOP {
            break;
        }
        let Some(matching_ptrs) = key_matching_ptrs.get(&key) else {
            continue;
        };
        let Some(info) = check_field_promotable(
            func,
            module,
            &cur_cfg,
            cur_dom.as_ref().unwrap_or(dom),
            loops,
            lp,
            ph,
            &topo,
            loop_blocks,
            &inner_loop_blocks,
            effects,
            escapes,
            param_safe,
            ptr,
            matching_ptrs,
            &mut decomp_cache,
            &mut block_bounds_cache,
            ty,
            sz,
            ptr_bytes,
            allow_uninit_memcpy_scalarize,
        ) else {
            continue;
        };
        let FieldPromoteInfo {
            load_align,
            store_align,
            barriers,
            read_only_fallback,
            has_store,
        } = info;

        super::licm_store_sink::split_invoke_barrier_critical_edges(
            func, &barriers, loop_blocks, &mut topo, &mut cur_cfg, &mut cur_dom, cfg_changed,
        );

        // Collect distinct exiting edges `(exiting_bb, exit_bb)`.
        let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
        for &bb in &topo {
            for &succ in cur_cfg.succs(bb) {
                if !loop_blocks.contains(&succ) && !exit_edges.contains(&(bb, succ)) {
                    exit_edges.push((bb, succ));
                }
            }
        }
        if exit_edges.is_empty() {
            continue;
        }

        let is_writable_slot = ptr_base_slot(func, ptr).is_some_and(|s| {
            matches!(escapes.get(s.index()), Some(EscapeKind::NoEscape | EscapeKind::ArgEscape))
        }) && is_inbounds_stack_slot(func, ptr, sz);

        // Compute `DirtyState` fixed point across the loop DAG to decide whether any exit
        // edge or flush barrier needs a runtime `dirty: i1` guard (skipping writes when no
        // store ran). Read-side-only promotion keeps every Store in place, so no dirty
        // tracking or exit writeback is needed.
        let mut need_dirty = false;
        if !read_only_fallback && !is_writable_slot {
            let mut dirty_in: FxHashMap<BlockId, DirtyState> = FxHashMap::default();
            let mut dirty_out: FxHashMap<BlockId, DirtyState> = FxHashMap::default();
            dirty_in.insert(lp.header, DirtyState::False);
            for _ in 0..3 {
                let mut changed_d = false;
                for &bb in &topo {
                    let mut cur = if bb == lp.header {
                        dirty_in[&lp.header]
                    } else {
                        let mut acc: Option<DirtyState> = None;
                        for &pred in cur_cfg.preds(bb) {
                            if loop_blocks.contains(&pred)
                                && !all_backedges.contains(&(pred, bb))
                                && let Some(&pd) = dirty_out.get(&pred)
                            {
                                acc = Some(match acc {
                                    None => pd,
                                    Some(prev) => prev.join(pd),
                                });
                            }
                        }
                        acc.unwrap_or(DirtyState::False)
                    };
                    for iid in func.block_insts(bb) {
                        let inst = func.insts[iid.index()];
                        if inst.op == Opcode::Store
                            && func
                                .inst_raw_operands(&inst)
                                .first()
                                .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r)))
                        {
                            cur = DirtyState::True;
                        } else if barriers.contains(&iid) {
                            if cur == DirtyState::Maybe {
                                need_dirty = true;
                            }
                            cur = DirtyState::False;
                        }
                    }
                    if dirty_out.get(&bb).copied() != Some(cur) {
                        dirty_out.insert(bb, cur);
                        changed_d = true;
                    }
                }
                let mut new_hdr = DirtyState::False;
                for &latch in &lp.latches {
                    if let Some(&ld) = dirty_out.get(&latch) {
                        new_hdr = new_hdr.join(ld);
                    }
                }
                if dirty_in[&lp.header] != new_hdr {
                    dirty_in.insert(lp.header, new_hdr);
                    changed_d = true;
                }
                if !changed_d {
                    break;
                }
            }
            if exit_edges
                .iter()
                .any(|&(ex_bb, _)| dirty_out.get(&ex_bb).copied() == Some(DirtyState::Maybe))
            {
                need_dirty = true;
            }
        }

        // 1. Insert preheader `Load(ptr, ty, load_align)` (and optional `i1` dirty constants).
        let init_iid = InstId::from_usize(func.insts.len());
        let init_val = func.alloc_value(init_iid.raw(), ty, ValueFlags::NONE);
        let (l_start, l_len) = func.push_operands(&[ptr.raw(), load_align]);
        let actual_init_iid = func.insert_inst_before(
            ph_term,
            Inst {
                op: Opcode::Load,
                flags: InstFlags::NONE,
                result: init_val,
                ops_start: l_start,
                ops_len: l_len,
                aux: 0,
            },
        );
        func.values[init_val.index()].def = actual_init_iid.raw();

        let (c_false, c_true) = if need_dirty {
            let cf = insert_const_int_before(func, ph_term, TypeId::I1, 0);
            let ct = insert_const_int_before(func, ph_term, TypeId::I1, 1);
            (Some(cf), Some(ct))
        } else {
            (None, None)
        };

        // 2. Construct header Phi(s) with `(ph, init_val)` (and `(ph, c_false)` if `need_dirty`).
        let hdr_phi_iid = emit_phi_at_top(func, lp.header, ty, &[(ph, init_val)]);
        let hdr_phi_val = func.insts[hdr_phi_iid.index()].result;
        let hdr_dirty_phi_iid = c_false.map(|cf| emit_phi_at_top(func, lp.header, TypeId::I1, &[(ph, cf)]));
        let hdr_dirty_phi_val = hdr_dirty_phi_iid.map(|iid| func.insts[iid.index()].result);

        // 3. Walk loop DAG in topological order, replacing Loads, recording Stores, and
        //    flushing/reloading around cold `Call`/`Invoke` barriers.
        let mut block_out_val: FxHashMap<BlockId, ValueId> = FxHashMap::default();
        let mut block_out_dirty: FxHashMap<BlockId, DirtyState> = FxHashMap::default();
        let mut block_out_dirty_val: FxHashMap<BlockId, ValueId> = FxHashMap::default();
        let mut invoke_reloads: FxHashMap<BlockId, ValueId> = FxHashMap::default();
        let mut inserted_reloads: FxHashSet<InstId> = FxHashSet::default();
        let mut cond_flushes: Vec<(InstId, ValueId, ValueId)> = Vec::new();
        let mut val_subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut to_unlink: Vec<InstId> = Vec::new();
        let mut any_load = false;
        let mut any_store = false;

        for &bb in &topo {
            let (mut cur_val, mut cur_dirty, mut cur_dirty_val) = if let Some(&rel) =
                invoke_reloads.get(&bb)
            {
                (rel, DirtyState::False, c_false)
            } else {
                let cv = if bb == lp.header {
                    hdr_phi_val
                } else {
                    let incomings: Vec<(BlockId, ValueId)> = cur_cfg
                        .preds(bb)
                        .iter()
                        .copied()
                        .filter(|p| loop_blocks.contains(p) && !all_backedges.contains(&(*p, bb)))
                        .map(|p| (p, block_out_val[&p]))
                        .collect();
                    if incomings.is_empty() {
                        continue;
                    }
                    let first_v = incomings[0].1;
                    if incomings.iter().all(|&(_, v)| v == first_v) {
                        first_v
                    } else {
                        let phi_iid = emit_phi_at_top(func, bb, ty, &incomings);
                        func.insts[phi_iid.index()].result
                    }
                };

                let (cd, cdv) = if bb == lp.header {
                    if let Some(dv) = hdr_dirty_phi_val {
                        (DirtyState::Maybe, Some(dv))
                    } else {
                        (DirtyState::False, None)
                    }
                } else {
                    let incomings: Vec<(BlockId, DirtyState, Option<ValueId>)> = cur_cfg
                        .preds(bb)
                        .iter()
                        .copied()
                        .filter(|p| loop_blocks.contains(p) && !all_backedges.contains(&(*p, bb)))
                        .map(|p| {
                            (
                                p,
                                block_out_dirty.get(&p).copied().unwrap_or(DirtyState::False),
                                block_out_dirty_val.get(&p).copied(),
                            )
                        })
                        .collect();
                    let first_d = incomings[0].1;
                    if incomings.iter().all(|&(_, d, _)| d == first_d)
                        && first_d != DirtyState::Maybe
                    {
                        (first_d, incomings[0].2)
                    } else if need_dirty {
                        let phi_inc: Vec<(BlockId, ValueId)> = incomings
                            .iter()
                            .map(|&(p, d, dv)| {
                                let v = match d {
                                    DirtyState::False => c_false.unwrap(),
                                    DirtyState::True => c_true.unwrap(),
                                    DirtyState::Maybe => dv.unwrap(),
                                };
                                (p, v)
                            })
                            .collect();
                        let first_v = phi_inc[0].1;
                        if phi_inc.iter().all(|&(_, v)| v == first_v) {
                            let d_state = if Some(first_v) == c_false {
                                DirtyState::False
                            } else if Some(first_v) == c_true {
                                DirtyState::True
                            } else {
                                DirtyState::Maybe
                            };
                            (d_state, Some(first_v))
                        } else {
                            let dphi = emit_phi_at_top(func, bb, TypeId::I1, &phi_inc);
                            (DirtyState::Maybe, Some(func.insts[dphi.index()].result))
                        }
                    } else {
                        let joined = incomings
                            .iter()
                            .fold(first_d, |acc, &(_, d, _)| acc.join(d));
                        (joined, None)
                    }
                };
                (cv, cd, cdv)
            };

            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                if inserted_reloads.contains(&iid) {
                    continue;
                }
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Load
                        if ops
                            .first()
                            .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r))) =>
                    {
                        val_subst.insert(inst.result, cur_val);
                        to_unlink.push(iid);
                        any_load = true;
                    }
                    Opcode::Store
                        if ops
                            .first()
                            .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r))) =>
                    {
                        let raw_v = ValueId::new(ops[1]);
                        let mut resolved = raw_v;
                        while let Some(&next) = val_subst.get(&resolved) {
                            if next == resolved {
                                break;
                            }
                            resolved = next;
                        }
                        cur_val = resolved;
                        if !read_only_fallback {
                            cur_dirty = DirtyState::True;
                            cur_dirty_val = c_true;
                            to_unlink.push(iid);
                        }
                        any_store = true;
                    }
                    Opcode::Call | Opcode::Invoke if barriers.contains(&iid) => {
                        let normal_bb_opt = (inst.op == Opcode::Invoke).then(|| BlockId::new(ops[0]));
                        // Flush promoted value to memory before the cold Call/Invoke (skipped for read-only fields).
                        if has_store && !read_only_fallback {
                            let wb_align = if is_writable_slot {
                                load_align.min(store_align)
                            } else {
                                store_align
                            };
                            if is_writable_slot || cur_dirty == DirtyState::True {
                                insert_store_before(func, iid, ptr, cur_val, wb_align);
                            } else if cur_dirty == DirtyState::Maybe {
                                cond_flushes.push((iid, cur_val, cur_dirty_val.unwrap()));
                            }
                        }

                        // Reload promoted value after the Call (or at top of `normal_bb`
                        // for an in-loop Invoke continuation).
                        if let Some(normal_bb) = normal_bb_opt {
                            if loop_blocks.contains(&normal_bb) {
                                let (rel_iid, rel) =
                                    insert_load_after_phis(func, normal_bb, ptr, ty, load_align);
                                inserted_reloads.insert(rel_iid);
                                invoke_reloads.insert(normal_bb, rel);
                            }
                        } else {
                            let next_iid = func.inst_links[iid.index()].next;
                            debug_assert!(next_iid.is_valid(), "Call cannot be block terminator");
                            cur_val = insert_load_before(func, next_iid, ptr, ty, load_align);
                        }
                        cur_dirty = DirtyState::False;
                        cur_dirty_val = c_false;
                    }
                    _ => {}
                }
            }
            block_out_val.insert(bb, cur_val);
            block_out_dirty.insert(bb, cur_dirty);
            if let Some(dv) = cur_dirty_val {
                block_out_dirty_val.insert(bb, dv);
            }
        }
        debug_assert!(any_load && (any_store || !barriers.is_empty()));

        // 4. Patch header Phi backedge inputs from every unique latch.
        let mut seen_latches: FxHashSet<BlockId> = FxHashSet::default();
        let mut val_backedges = Vec::with_capacity(lp.latches.len());
        let mut dirty_backedges = Vec::with_capacity(lp.latches.len());
        for &latch in &lp.latches {
            if !seen_latches.insert(latch) {
                continue;
            }
            val_backedges.push((latch, block_out_val[&latch]));
            if need_dirty {
                let d_state = block_out_dirty
                    .get(&latch)
                    .copied()
                    .unwrap_or(DirtyState::False);
                let dv = match d_state {
                    DirtyState::False => c_false.unwrap(),
                    DirtyState::True => c_true.unwrap(),
                    DirtyState::Maybe => block_out_dirty_val[&latch],
                };
                dirty_backedges.push((latch, dv));
            }
        }
        append_phi_incomings(func, hdr_phi_iid, &val_backedges);
        if let Some(dphi_iid) = hdr_dirty_phi_iid {
            append_phi_incomings(func, dphi_iid, &dirty_backedges);
        }

        // 5. Replace all uses of eliminated Loads and unlink eliminated Loads/Stores.
        if !val_subst.is_empty() {
            batch_replace_uses(func, &val_subst);
        }
        for iid in to_unlink {
            unlink_inst_clean(func, iid);
        }

        // 6a. Emit exit writeback stores on every exit edge (skipped for read-side-only
        //     promotion, where original Stores stayed in place inside the loop).
        let mut split_any = false;
        let mut split_in_loop = false;
        if !read_only_fallback {
            for (exiting_bb, exit_bb) in exit_edges {
                // If `exiting_bb` ends in a barrier `Invoke`, we already flushed right before
                // the `Invoke`, so memory is exact on both `normal_bb` and `unwind_bb` (and
                // we must never attempt to split an EH unwind edge).
                let last = func.blocks[exiting_bb.index()].last_inst;
                if last.is_valid() && barriers.contains(&last) {
                    continue;
                }
                let val_out = block_out_val[&exiting_bb];
                let dirty_out = block_out_dirty
                    .get(&exiting_bb)
                    .copied()
                    .unwrap_or(DirtyState::False);
                if !is_writable_slot && dirty_out == DirtyState::False {
                    continue;
                }
                if is_writable_slot || dirty_out == DirtyState::True {
                    let wb_align = if is_writable_slot {
                        load_align.min(store_align)
                    } else {
                        store_align
                    };
                    if cur_cfg.preds(exit_bb).len() == 1 {
                        insert_store_after_phis(func, exit_bb, ptr, val_out, wb_align);
                    } else {
                        let pad_bb = func.create_block();
                        func.blocks[pad_bb.index()].cold = func.blocks[exit_bb.index()].cold;
                        emit_store_at_end(func, pad_bb, ptr, val_out, wb_align);
                        emit_jump_at_end(func, pad_bb, exit_bb);
                        replace_terminator_target(func, exiting_bb, exit_bb, pad_bb);
                        rename_phi_pred(func, exit_bb, exiting_bb, pad_bb);
                        *cfg_changed = true;
                        split_any = true;
                    }
                } else {
                    // Conditional writeback: `if dirty_val { *ptr = val_out; }`.
                    let dv = block_out_dirty_val[&exiting_bb];
                    let check_bb = func.create_block();
                    let store_bb = func.create_block();
                    func.blocks[check_bb.index()].cold = func.blocks[exit_bb.index()].cold;
                    func.blocks[store_bb.index()].cold = func.blocks[exit_bb.index()].cold;
                    let (b_start, b_len) =
                        func.push_operands(&[dv.raw(), store_bb.raw(), exit_bb.raw()]);
                    func.append_inst(
                        check_bb,
                        Inst {
                            op: Opcode::Branch,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start: b_start,
                            ops_len: b_len,
                            aux: 0,
                        },
                    );
                    emit_store_at_end(func, store_bb, ptr, val_out, store_align);
                    emit_jump_at_end(func, store_bb, exit_bb);
                    replace_terminator_target(func, exiting_bb, exit_bb, check_bb);
                    super::licm_store_sink::rewrite_phi_pred_pair(func, exit_bb, exiting_bb, check_bb, store_bb);
                    *cfg_changed = true;
                    split_any = true;
                }
            }

            // 6b. Materialize any conditional flushes before barrier Calls/Invokes by
            //     splitting the barrier block right before the Call/Invoke.
            split_in_loop = !cond_flushes.is_empty();
            for (call_iid, flush_val, dirty_v) in cond_flushes.into_iter().rev() {
                let orig_bb = func.inst_links[call_iid.index()].block;
                let cont_bb = split_block_before(func, orig_bb, call_iid);
                let store_bb = func.create_block();
                func.blocks[store_bb.index()].cold = func.blocks[orig_bb.index()].cold;
                func.blocks[store_bb.index()].region = func.blocks[orig_bb.index()].region;
                emit_store_at_end(func, store_bb, ptr, flush_val, store_align);
                emit_jump_at_end(func, store_bb, cont_bb);
                let (b_start, b_len) =
                    func.push_operands(&[dirty_v.raw(), store_bb.raw(), cont_bb.raw()]);
                func.append_inst(
                    orig_bb,
                    Inst {
                        op: Opcode::Branch,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: b_start,
                        ops_len: b_len,
                        aux: 0,
                    },
                );
                *cfg_changed = true;
                split_any = true;
            }
        }

        promoted_count += 1;
        any_promoted = true;
        if split_in_loop {
            break;
        }
        if split_any {
            cur_cfg = CfgInfo::compute(func);
            cur_dom = Some(DomTree::compute(func, &cur_cfg));
            block_bounds_cache.clear();
        }
    }

    any_promoted
}

struct FieldPromoteInfo {
    load_align: u32,
    store_align: u32,
    barriers: FxHashSet<InstId>,
    read_only_fallback: bool,
    has_store: bool,
}

/// Validates that `(ptr, ty)` (and all structurally `MustAlias` pointers in `matching_ptrs`)
/// can be soundly promoted to an SSA loop-carried value in `lp`.
/// Returns `Some(FieldPromoteInfo)` if legal.
#[allow(clippy::too_many_arguments)]
fn check_field_promotable(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    ph: BlockId,
    topo: &[BlockId],
    loop_blocks: &FxHashSet<BlockId>,
    inner_loop_blocks: &FxHashSet<BlockId>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr: ValueId,
    matching_ptrs: &FxHashSet<ValueId>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    block_bounds_cache: &mut FxHashMap<BlockId, KnownUnsignedBounds>,
    ty: TypeId,
    size: u64,
    ptr_bytes: u32,
    allow_uninit_memcpy_scalarize: bool,
) -> Option<FieldPromoteInfo> {
    let is_noescape_slot = ptr_base_noescape_slot(func, escapes, ptr).is_some();
    let is_argescape_slot = ptr_base_slot(func, ptr)
        .is_some_and(|s| escapes.get(s.index()).copied() == Some(EscapeKind::ArgEscape));
    let is_safe_noalias_param = ptr_base_safe_noalias_param(func, param_safe, ptr).is_some();
    let d_ptr = decomp_cache
        .entry(ptr)
        .or_insert_with(|| decompose_ptr(func, module, ptr))
        .clone();

    let mut alias_at = |bb: BlockId, other: ValueId, other_size: u64| -> AliasResult {
        if matching_ptrs.contains(&other) {
            return AliasResult::MustAlias;
        }
        let d_other = decomp_cache
            .entry(other)
            .or_insert_with(|| decompose_ptr(func, module, other));
        let quick = alias_decomposed_with_param_safe(
            func, escapes, param_safe, &d_ptr, size, d_other, other_size,
        );
        if quick != AliasResult::MayAlias || d_ptr.base != d_other.base {
            return quick;
        }
        let bounds = block_bounds_cache
            .entry(bb)
            .or_insert_with(|| collect_dominating_unsigned_bounds(func, cfg_info, dom, bb));
        alias_decomposed_with_bounds(
            func,
            escapes,
            Some(param_safe),
            Some(bounds),
            &d_ptr,
            size,
            d_other,
            other_size,
        )
    };

    let mut has_load = false;
    let mut has_store = false;
    let mut min_load_align = u32::MAX;
    let mut min_store_align = u32::MAX;
    let mut may_have_stored_out: FxHashMap<BlockId, bool> = FxHashMap::default();
    let mut has_guaranteed_initial_load = false;
    let mut has_aliasing_other_load = false;
    let mut barriers: FxHashSet<InstId> = FxHashSet::default();

    for &bb in topo {
        let mut stored_so_far = if bb == lp.header {
            false
        } else {
            cfg_info
                .preds(bb)
                .iter()
                .any(|p| loop_blocks.contains(p) && may_have_stored_out.get(p).copied().unwrap_or(false))
        };
        let bb_guaranteed = block_guaranteed_to_execute(dom, lp, bb);
        let in_inner_loop = inner_loop_blocks.contains(&bb);

        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            if inst.op.is_eh_pad() {
                return None;
            }
            match inst.op {
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 2 {
                        return None;
                    }
                    let lp_val = ValueId::new(ops[0]);
                    let lty = func.value_type(inst.result)?;
                    if matching_ptrs.contains(&lp_val) {
                        if lty != ty {
                            return None;
                        }
                        has_load = true;
                        let align = ops[1].max(1);
                        min_load_align = min_load_align.min(align);
                        if (!stored_so_far
                            && bb_guaranteed
                            && !has_trapping_or_diverging_before(
                                func, cfg_info, loops, lp, bb, iid, effects,
                            ))
                            || (!has_guaranteed_initial_load
                                && (is_noescape_slot || is_argescape_slot || is_safe_noalias_param)
                                && load_provably_safe_at_preheader(
                                    func,
                                    module,
                                    cfg_info,
                                    dom,
                                    ph,
                                    iid,
                                    ptr_bytes,
                                    effects,
                                    escapes,
                                    param_safe,
                                    allow_uninit_memcpy_scalarize,
                                ))
                        {
                            has_guaranteed_initial_load = true;
                        }
                    } else {
                        let lsz = u64::from(lty.byte_size(ptr_bytes)?);
                        if alias_at(bb, lp_val, lsz) != AliasResult::NoAlias {
                            // Keep `Store(val, ptr)` in place so the aliasing read sees
                            // exact updated memory, while still promoting `Load(ptr)`.
                            has_aliasing_other_load = true;
                        }
                    }
                }
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        return None;
                    }
                    let sp_val = ValueId::new(ops[0]);
                    let sv_val = ValueId::new(ops[1]);
                    let sty = func.value_type(sv_val)?;
                    if matching_ptrs.contains(&sv_val) {
                        return None;
                    }
                    if matching_ptrs.contains(&sp_val) {
                        if sty != ty || in_inner_loop {
                            return None;
                        }
                        has_store = true;
                        stored_so_far = true;
                        let align = ops[2].max(1);
                        min_store_align = min_store_align.min(align);
                    } else {
                        let ssz = u64::from(sty.byte_size(ptr_bytes)?);
                        if alias_at(bb, sp_val, ssz) != AliasResult::NoAlias {
                            return None;
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        return None;
                    }
                    let dst = ValueId::new(ops[0]);
                    let src = ValueId::new(ops[1]);
                    let len = const_int_of(func, ValueId::new(ops[2]))
                        .and_then(|(c, _)| u64::try_from(c).ok())?;
                    if matching_ptrs.contains(&dst)
                        || matching_ptrs.contains(&src)
                        || alias_at(bb, dst, len) != AliasResult::NoAlias
                        || alias_at(bb, src, len) != AliasResult::NoAlias
                    {
                        return None;
                    }
                }
                Opcode::Memset => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        return None;
                    }
                    let dst = ValueId::new(ops[0]);
                    let len = const_int_of(func, ValueId::new(ops[2]))
                        .and_then(|(c, _)| u64::try_from(c).ok())?;
                    if matching_ptrs.contains(&dst)
                        || alias_at(bb, dst, len) != AliasResult::NoAlias
                    {
                        return None;
                    }
                }
                Opcode::Call => {
                    let uses_ptr = safe_inst_value_uses(func, &inst)
                        .iter()
                        .any(|v| matching_ptrs.contains(v));
                    let callee_sum = func
                        .aux_calls
                        .get(inst.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(callee) => effects.and_then(|m| m.get(&callee)),
                            _ => None,
                        });
                    let all_ptr_args_noalias = ops.iter().all(|&w| {
                        let av = ValueId::new(w);
                        func.value_type(av) != Some(TypeId::PTR)
                            || alias_at(bb, av, 0) == AliasResult::NoAlias
                    });
                    let safe_call = !uses_ptr
                        && callee_sum.is_some_and(|s| {
                            s.nounwind
                                && s.willreturn
                                && (s.readnone
                                    || is_noescape_slot
                                    || ((is_argescape_slot || is_safe_noalias_param)
                                        && all_ptr_args_noalias))
                        });
                    if !safe_call {
                        // A `nounwind` call that cannot write `ptr` — either `readonly`
                        // (even with `!s.willreturn`, since `read_only_fallback` keeps every
                        // `Store(val, ptr)` in place inside the loop) or a `willreturn` call
                        // with bounded `param_write_end` disjointness on an `ArgEscape` slot /
                        // safe `NO_ALIAS` param — may still read `ptr`.
                        let read_only_call = callee_sum.is_some_and(|s| {
                            if !s.nounwind {
                                return false;
                            }
                            if s.readonly {
                                return true;
                            }
                            s.willreturn
                                && (is_argescape_slot || is_safe_noalias_param)
                                && ops.iter().enumerate().all(|(idx, &w)| {
                                    let av = ValueId::new(w);
                                    if func.value_type(av) != Some(TypeId::PTR) {
                                        return true;
                                    }
                                    match s.param_write_end.get(idx).copied().flatten() {
                                        Some(0) => true,
                                        Some(w_end) => {
                                            alias_at(bb, av, w_end) == AliasResult::NoAlias
                                        }
                                        None => alias_at(bb, av, 0) == AliasResult::NoAlias,
                                    }
                                })
                        });
                        if read_only_call {
                            has_aliasing_other_load = true;
                        } else if !bb_guaranteed && !in_inner_loop {
                            barriers.insert(iid);
                        } else {
                            return None;
                        }
                    }
                }
                Opcode::Invoke => {
                    if bb_guaranteed || in_inner_loop || ops.len() < 2 {
                        return None;
                    }
                    let normal_bb = BlockId::new(ops[0]);
                    let unwind_bb = BlockId::new(ops[1]);
                    if loop_blocks.contains(&unwind_bb) {
                        return None;
                    }
                    if loop_blocks.contains(&normal_bb) && normal_bb == lp.header {
                        return None;
                    }
                    barriers.insert(iid);
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    let safe_asm = func
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_some_and(|a| !a.options.may_unwind && !a.options.noreturn && a.options.nomem);
                    if !safe_asm
                        || safe_inst_value_uses(func, &inst)
                            .iter()
                            .any(|v| matching_ptrs.contains(v))
                    {
                        return None;
                    }
                }
                Opcode::UDiv | Opcode::URem => {
                    if safe_inst_value_uses(func, &inst)
                        .iter()
                        .any(|v| matching_ptrs.contains(v))
                    {
                        return None;
                    }
                    let non_zero_const = ops
                        .get(1)
                        .and_then(|&w| const_int_of(func, ValueId::new(w)))
                        .is_some_and(|(c, _)| c != 0);
                    if !non_zero_const {
                        return None;
                    }
                }
                Opcode::SDiv | Opcode::SRem => {
                    if safe_inst_value_uses(func, &inst)
                        .iter()
                        .any(|v| matching_ptrs.contains(v))
                    {
                        return None;
                    }
                    let safe_const = ops
                        .get(1)
                        .and_then(|&w| const_int_of(func, ValueId::new(w)))
                        .is_some_and(|(c, bits)| {
                            let s = crate::passes::util::sign_extend_bits(c, bits);
                            s != 0 && s != -1
                        });
                    if !safe_const {
                        return None;
                    }
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let &slot_raw = ops.first()?;
                    if !load_disjoint_from_slot(func, escapes, ptr, SlotId::new(slot_raw)) {
                        return None;
                    }
                }
                Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore
                | Opcode::Trap
                | Opcode::Unreachable
                | Opcode::LandingPad
                | Opcode::Resume
                | Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::FPToSI
                | Opcode::FPToUI => return None,
                _ => {
                    if safe_inst_value_uses(func, &inst)
                        .iter()
                        .any(|v| matching_ptrs.contains(v))
                    {
                        return None;
                    }
                }
            }
        }
        may_have_stored_out.insert(bb, stored_so_far);
    }

    if !has_load || !has_guaranteed_initial_load {
        return None;
    }
    if !has_store
        && !super::licm_store_sink::allow_readonly_barrier_promote(
            func, module, topo, &barriers, matching_ptrs, escapes, param_safe, ptr,
        )
    {
        return None;
    }
    if (has_store && has_aliasing_other_load && !barriers.is_empty())
        || super::licm_store_sink::only_barrier_flush_and_reload(func, cfg_info, loop_blocks, matching_ptrs, &barriers)
    {
        return None;
    }
    Some(FieldPromoteInfo {
        load_align: min_load_align.max(1),
        store_align: if has_store { min_store_align.max(1) } else { min_load_align.max(1) },
        barriers,
        read_only_fallback: has_aliasing_other_load || !has_store,
        has_store,
    })
}

fn emit_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> InstId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(pred, val) in incomings {
        words.push(pred.raw());
        words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let est_iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(est_iid.raw(), ty, ValueFlags::NONE);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    let actual_iid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(bb, phi)
    };
    func.values[vid.index()].def = actual_iid.raw();
    actual_iid
}

fn append_phi_incomings(func: &mut Function, phi_iid: InstId, extra: &[(BlockId, ValueId)]) {
    if extra.is_empty() {
        return;
    }
    let existing = func.inst_raw_operands(&func.insts[phi_iid.index()]);
    let mut words = Vec::with_capacity(existing.len() + extra.len() * 2);
    words.extend_from_slice(existing);
    for &(pred, val) in extra {
        words.push(pred.raw());
        words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_iid.index()].ops_start = ops_start;
    func.insts[phi_iid.index()].ops_len = ops_len;
}

fn insert_store_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
) {
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn insert_load_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> ValueId {
    let est_iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(est_iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), align]);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

fn insert_load_after_phis(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> (InstId, ValueId) {
    let est_iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(est_iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), align]);
    let ld = Inst {
        op: Opcode::Load,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let actual = if let Some(first) = first_non_phi_inst(func, bb) {
        func.insert_inst_before(first, ld)
    } else {
        func.append_inst(bb, ld)
    };
    func.values[vid.index()].def = actual.raw();
    (actual, vid)
}

fn insert_store_after_phis(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
) {
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    let st = Inst {
        op: Opcode::Store,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    if let Some(first) = first_non_phi_inst(func, bb) {
        func.insert_inst_before(first, st);
    } else {
        func.append_inst(bb, st);
    }
}

fn emit_store_at_end(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
) {
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn emit_jump_at_end(func: &mut Function, bb: BlockId, target: BlockId) {
    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

/// Returns `true` iff the subgraph of `lp.blocks` with the single backedge `(latch -> header)`
/// removed contains no directed cycles (rejecting irreducible internal sub-cycles).
fn loop_body_is_acyclic_without_backedge(
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    latch: BlockId,
) -> bool {
    // 0 = unvisited, 1 = on current DFS stack, 2 = finished.
    let mut state: FxHashMap<BlockId, u8> = FxHashMap::default();
    for &start in &lp.blocks {
        if state.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(BlockId, usize)> = vec![(start, 0)];
        state.insert(start, 1);
        while let Some((bb, idx)) = stack.last_mut() {
            let cur = *bb;
            let succs = cfg_info.succs(cur);
            if *idx < succs.len() {
                let succ = succs[*idx];
                *idx += 1;
                if !loop_blocks.contains(&succ) || (cur == latch && succ == lp.header) {
                    continue;
                }
                match state.get(&succ).copied().unwrap_or(0) {
                    1 => return false,
                    0 => {
                        state.insert(succ, 1);
                        stack.push((succ, 0));
                    }
                    _ => {}
                }
            } else {
                state.insert(cur, 2);
                stack.pop();
            }
        }
    }
    true
}

#[inline]
fn def_inst_of(func: &Function, v: ValueId) -> Option<InstId> {
    let meta = func.values.get(v.index())?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    if id.is_valid() && id.index() < func.insts.len() {
        Some(id)
    } else {
        None
    }
}

fn invert_icmp_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
    }
}

fn swap_icmp_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
    }
}

/// Checks whether `iv_val` is a header induction variable (or `PtrToInt` of one, or its
/// post-increment value in a bottom-tested loop) updated by a constant unit step (`+1` or `-1`)
/// on the latch edge such that `stay_pred(iv, bound)` is guaranteed to become false in finitely
/// many iterations for any loop-invariant `bound`.
fn is_terminating_unit_iv(
    func: &Function,
    header: BlockId,
    ph: BlockId,
    latch: BlockId,
    mut iv_val: ValueId,
    stay_pred: ICmpPred,
    ptr_bits: u8,
) -> bool {
    // Allow exact-width `PtrToInt(iv_ptr)` when comparing a pointer-typed ZST iterator counter.
    if let Some(def_id) = def_inst_of(func, iv_val)
        && func.insts[def_id.index()].op == Opcode::PtrToInt
    {
        if func.value_type(iv_val).and_then(TypeId::int_bits) != Some(ptr_bits) {
            return false;
        }
        let ops = func.inst_raw_operands(&func.insts[def_id.index()]);
        if let Some(&inner) = ops.first() {
            iv_val = ValueId::new(inner);
        }
    }

    // Check every header Phi (handles both header-tested `cmp(phi, bound)` and
    // bottom-tested `cmp(next, bound)` loops cleanly).
    for inst_id in func.block_insts(header) {
        let phi = func.insts[inst_id.index()];
        if phi.op != Opcode::Phi {
            break;
        }
        let phi_ops = func.inst_raw_operands(&phi);
        if phi_ops.len() != 4 {
            continue;
        }
        let b0 = BlockId::new(phi_ops[0]);
        let v0 = ValueId::new(phi_ops[1]);
        let b1 = BlockId::new(phi_ops[2]);
        let v1 = ValueId::new(phi_ops[3]);
        let next_val = if b0 == ph && b1 == latch {
            v1
        } else if b1 == ph && b0 == latch {
            v0
        } else {
            continue;
        };
        if phi.result != iv_val && next_val != iv_val {
            continue;
        }
        let Some(step) = unit_step_from_iv(func, phi.result, next_val, ptr_bits) else {
            continue;
        };
        let ok = match stay_pred {
            // In Z / 2^w Z, adding +1 or -1 visits every value, so `iv != bound` always terminates.
            ICmpPred::Ne => step == 1 || step == -1,
            // `iv < bound` with step +1 terminates once `iv == bound` (even for `bound == MAX`).
            ICmpPred::Ult | ICmpPred::Slt => step == 1,
            // `iv > bound` with step -1 terminates once `iv == bound` (even for `bound == MIN/0`).
            ICmpPred::Ugt | ICmpPred::Sgt => step == -1,
            _ => false,
        };
        if ok {
            return true;
        }
    }
    false
}

/// Returns `Some(1)` or `Some(-1)` if `next_val` computes `iv_val + 1` or `iv_val - 1`
/// via `Add`, `Sub`, `PtrOffset`, or exact-pointer-width `IntToPtr(Add/Sub(PtrToInt(iv_val), ±1))`.
fn unit_step_from_iv(
    func: &Function,
    iv_val: ValueId,
    next_val: ValueId,
    ptr_bits: u8,
) -> Option<i8> {
    let def_id = def_inst_of(func, next_val)?;
    let inst = func.insts[def_id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add | Opcode::PtrOffset if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let c = if a == iv_val {
                const_int_of(func, b)
            } else if inst.op == Opcode::Add && b == iv_val {
                const_int_of(func, a)
            } else {
                None
            }?;
            signed_unit_step(c)
        }
        Opcode::Sub if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if a != iv_val {
                return None;
            }
            let c = const_int_of(func, b)?;
            signed_unit_step(c).map(|s| -s)
        }
        Opcode::IntToPtr if !ops.is_empty() => {
            let inner = ValueId::new(ops[0]);
            if func.value_type(inner).and_then(TypeId::int_bits) != Some(ptr_bits) {
                return None;
            }
            let inner_def = def_inst_of(func, inner)?;
            let inner_inst = func.insts[inner_def.index()];
            let iops = func.inst_raw_operands(&inner_inst);
            if iops.len() < 2 {
                return None;
            }
            let is_ptr_to_iv = |v: ValueId| -> bool {
                func.value_type(v).and_then(TypeId::int_bits) == Some(ptr_bits)
                    && def_inst_of(func, v).is_some_and(|d| {
                        func.insts[d.index()].op == Opcode::PtrToInt
                            && func.inst_raw_operands(&func.insts[d.index()]).first()
                                == Some(&iv_val.raw())
                    })
            };
            let a = ValueId::new(iops[0]);
            let b = ValueId::new(iops[1]);
            match inner_inst.op {
                Opcode::Add => {
                    let c = if is_ptr_to_iv(a) {
                        const_int_of(func, b)
                    } else if is_ptr_to_iv(b) {
                        const_int_of(func, a)
                    } else {
                        None
                    }?;
                    signed_unit_step(c)
                }
                Opcode::Sub if is_ptr_to_iv(a) => {
                    let c = const_int_of(func, b)?;
                    signed_unit_step(c).map(|s| -s)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn signed_unit_step((bits, width): (u128, u8)) -> Option<i8> {
    if bits == 1 {
        return Some(1);
    }
    let all_ones = if width >= 128 {
        u128::MAX
    } else if width > 0 {
        (1u128 << width) - 1
    } else {
        return None;
    };
    if bits == all_ones {
        Some(-1)
    } else {
        None
    }
}

/// Verifies `ph` ends in an unconditional `Jump(header)` and returns its terminator `InstId`.
fn preheader_jump_terminator(func: &Function, ph: BlockId, header: BlockId) -> Option<InstId> {
    let blk = func.blocks.get(ph.index())?;
    let last = blk.last_inst;
    if last.is_invalid() || last.index() >= func.insts.len() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Jump {
        return None;
    }
    let target = BlockId::new(*func.inst_raw_operands(&term).first()?);
    if target == header { Some(last) } else { None }
}

/// Identifies a unique reachable outside `Branch` predecessor of `lp.header` whose
/// edge `(outside_pred -> lp.header)` can safely be split into a dedicated preheader
/// block on demand when a loop has at least one hoistable invariant.
fn splittable_branch_preheader(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<(BlockId, InstId)> {
    if lp.preheader.is_some() || lp.header == BlockId::new(0) {
        return None;
    }
    let header_first = func
        .block_insts(lp.header)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)?;
    let hop = func.insts[header_first.index()].op;
    if hop.is_eh_pad() || hop == Opcode::CatchSwitch {
        return None;
    }
    let mut outside_pred: Option<BlockId> = None;
    for &p in cfg_info.preds(lp.header) {
        if !cfg_info.is_reachable(p) || lp.blocks.contains(&p) {
            continue;
        }
        if outside_pred.is_some() {
            return None;
        }
        outside_pred = Some(p);
    }
    let pred = outside_pred?;
    if !dom.dominates(pred, lp.header)
        || func.blocks[pred.index()].region != func.blocks[lp.header.index()].region
    {
        return None;
    }
    let last = func.blocks[pred.index()].last_inst;
    if last.is_invalid() || last.index() >= func.insts.len() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let t_bb = BlockId::new(ops[1]);
    let f_bb = BlockId::new(ops[2]);
    if t_bb != lp.header && f_bb != lp.header {
        return None;
    }
    Some((pred, last))
}

pub(crate) fn materialize_split_preheader(
    func: &mut Function,
    outside_pred: BlockId,
    branch_iid: InstId,
    header: BlockId,
) -> BlockId {
    let new_ph = func.create_block();
    func.blocks[new_ph.index()].region = func.blocks[header.index()].region;
    let (j_start, j_len) = func.push_operands(&[header.raw()]);
    func.append_inst(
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
    let b_inst = func.insts[branch_iid.index()];
    let start = b_inst.ops_start as usize + usize::from(b_inst.ops_len == u16::MAX);
    if BlockId::new(func.operand_pool[start + 1]) == header {
        func.operand_pool[start + 1] = new_ph.raw();
    } else if BlockId::new(func.operand_pool[start + 2]) == header {
        func.operand_pool[start + 2] = new_ph.raw();
    }
    rename_phi_pred(func, header, outside_pred, new_ph);
    crate::passes::pgo_util::propagate_pgo_on_edge_split(func, outside_pred, header, new_ph);
    new_ph
}

fn is_hoist_candidate(func: &Function, inst: &Inst) -> bool {
    if inst.result.is_invalid() || inst.op.is_terminator() || inst.op.is_eh_pad() {
        return false;
    }
    if matches!(
        inst.op,
        Opcode::Phi
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::TailCall
            | Opcode::InlineAsm | Opcode::InlineAsmBr
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Fence
            | Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
    ) {
        return false;
    }
    let _ = func;
    true
}

fn all_operands_loop_invariant(
    func: &Function,
    inst: &Inst,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    for v in safe_inst_value_uses(func, inst) {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let def_inst = InstId::new(meta.def);
        if def_inst.is_invalid() || def_inst.index() >= func.inst_links.len() {
            return false;
        }
        let def_bb = func.inst_links[def_inst.index()].block;
        if def_bb.is_invalid() || loop_blocks.contains(&def_bb) {
            return false;
        }
    }
    true
}

/// Returns `true` if `bb` dominates every exiting block and every latch of `lp`
/// (hence executes on every loop entry unless an earlier instruction traps/diverges).
fn block_guaranteed_to_execute(dom: &DomTree, lp: &LoopInfo, bb: BlockId) -> bool {
    lp.exiting_blocks.iter().all(|&eb| dom.dominates(bb, eb))
        && lp.latches.iter().all(|&lb| dom.dominates(bb, lb))
}

fn inst_may_trap_or_diverge(
    func: &Function,
    inst: &Inst,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    let eff = classify_inst_effect(func, inst, effects);
    eff >= EffectKind::MayTrap || matches!(inst.op, Opcode::FPToSI | Opcode::FPToUI)
}

/// Conservatively checks whether any path inside `lp` from `lp.header` to `target_inst`
/// in `target_bb` may trap, unwind, synchronize, or diverge (including via a nested inner loop).
fn has_trapping_or_diverging_before(
    func: &Function,
    cfg: &CfgInfo,
    loops: &LoopForest,
    lp: &LoopInfo,
    target_bb: BlockId,
    target_inst: InstId,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    for iid in func.block_insts(target_bb) {
        if iid == target_inst {
            break;
        }
        let inst = func.insts[iid.index()];
        if inst_may_trap_or_diverge(func, &inst, effects) {
            return true;
        }
    }

    if target_bb == lp.header {
        return false;
    }

    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    visited.insert(target_bb);
    let mut worklist: Vec<BlockId> = Vec::new();
    for &pred in cfg.preds(target_bb) {
        if loops.contains(lp.id, pred) && visited.insert(pred) {
            worklist.push(pred);
        }
    }

    while let Some(bb) = worklist.pop() {
        // Any nested inner loop strictly preceding `target_bb` may diverge.
        if loops.loop_depth(bb) > lp.depth {
            return true;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst_may_trap_or_diverge(func, &inst, effects) {
                return true;
            }
        }
        // Do not step past `lp.header` across the loop's own backedge.
        if bb != lp.header {
            for &pred in cfg.preds(bb) {
                if loops.contains(lp.id, pred) && visited.insert(pred) {
                    worklist.push(pred);
                }
            }
        }
    }

    false
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DerefBase {
    Val(ValueId),
    Slot(SlotId),
    Global(DataId),
}

fn strip_ptr_const_offset(func: &Function, mut ptr: ValueId) -> (DerefBase, i128) {
    let mut off: i128 = 0;
    for _ in 0..16 {
        let Some(meta) = func.value_meta(ptr) else {
            return (DerefBase::Val(ptr), off);
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return (DerefBase::Val(ptr), off);
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return (DerefBase::Val(ptr), off);
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&slot_raw) = ops.first() {
                    return (DerefBase::Slot(SlotId::new(slot_raw)), off);
                }
                break;
            }
            Opcode::AddrOfGlobal => {
                if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                    && let Some(&did_raw) = ops.first()
                {
                    return (DerefBase::Global(DataId::new(did_raw)), off);
                }
                break;
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let Some((c, w)) = const_int_of(func, ValueId::new(ops[1])) else {
                    break;
                };
                let Some(next_off) = off.checked_add(crate::passes::util::sign_extend_bits(c, w))
                else {
                    break;
                };
                off = next_off;
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() => {
                ptr = ValueId::new(ops[0]);
            }
            _ => break,
        }
    }
    (DerefBase::Val(ptr), off)
}

fn base_disjoint_from_slot(
    func: &Function,
    escapes: &[EscapeKind],
    base: DerefBase,
    slot_s: SlotId,
) -> bool {
    match base {
        DerefBase::Slot(ls) => ls != slot_s,
        DerefBase::Global(_) => true,
        DerefBase::Val(v) => {
            if func
                .value_meta(v)
                .is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM))
            {
                return true;
            }
            escapes
                .get(slot_s.index())
                .is_some_and(|&e| e != EscapeKind::GlobalEscape)
                && def_inst_of(func, v).is_some_and(|d| {
                    matches!(func.insts[d.index()].op, Opcode::Load | Opcode::AtomicLoad)
                })
        }
    }
}

fn load_disjoint_from_slot(
    func: &Function,
    escapes: &[EscapeKind],
    load_ptr: ValueId,
    slot_s: SlotId,
) -> bool {
    let (base, _) = strip_ptr_const_offset(func, load_ptr);
    base_disjoint_from_slot(func, escapes, base, slot_s)
}

fn is_in_bounds_immutable_rodata(
    func: &Function,
    module: Option<&Module>,
    ptr: ValueId,
    size: u64,
) -> bool {
    let Some(m) = module else {
        return false;
    };
    let (DerefBase::Global(did), off) = strip_ptr_const_offset(func, ptr) else {
        return false;
    };
    let Some(obj) = m.data_objects.get(did.index()) else {
        return false;
    };
    let Some(end) = off.checked_add(i128::from(size)) else {
        return false;
    };
    obj.section == DataSection::Rodata
        && !obj.writable
        && matches!(
            obj.linkage,
            wz_ir::Linkage::Internal
                | wz_ir::Linkage::Private
                | wz_ir::Linkage::External
                | wz_ir::Linkage::LinkOnceOdr
                | wz_ir::Linkage::WeakOdr
                | wz_ir::Linkage::AvailableExternally
        )
        && off >= 0
        && end <= obj.bytes.len() as i128
}

struct DerefTarget<'a> {
    module: Option<&'a Module>,
    escapes: &'a [EscapeKind],
    param_safe: &'a [bool],
    base: DerefBase,
    ptr: ValueId,
    size: u64,
}

/// Returns `true` iff `call_inst` passes no pointer argument aliasing `(load_ptr, load_size)`
/// (or only passes arguments whose effect summary proves zero write across that range).
#[allow(clippy::too_many_arguments)]
fn call_avoids_load_ptr(
    func: &Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    call_inst: &Inst,
    load_ptr: ValueId,
    load_size: u64,
) -> bool {
    let callee_sum = func
        .aux_calls
        .get(call_inst.aux as usize)
        .and_then(|cd| match cd.target {
            CallTarget::Direct(callee) => effects.and_then(|m| m.get(&callee)),
            _ => None,
        });
    let may_free = callee_sum.is_some_and(|s| {
        matches!(
            s.alloc_kind,
            Some(AllocatorKind::Dealloc | AllocatorKind::Realloc)
        )
    });
    let ops = func.inst_raw_operands(call_inst);
    let args = if call_inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    };
    args.iter().enumerate().all(|(idx, &w)| {
        let av = ValueId::new(w);
        if func.value_type(av) != Some(TypeId::PTR) {
            return true;
        }
        if !may_free
            && let Some(sum) = callee_sum
        {
            match sum.param_write_end.get(idx).copied().flatten() {
                Some(0) => return true,
                Some(w_end) => {
                    return alias_with_module_and_param_safe(
                        func, module, escapes, param_safe, load_ptr, load_size, av, w_end,
                    ) == AliasResult::NoAlias;
                }
                None => {}
            }
        }
        alias_with_module_and_param_safe(
            func, module, escapes, param_safe, load_ptr, load_size, av, 0,
        ) == AliasResult::NoAlias
    })
}

fn inst_may_invalidate_deref(
    func: &Function,
    inst: &Inst,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    target: Option<&DerefTarget<'_>>,
) -> bool {
    if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
        let Some(t) = target else {
            return true;
        };
        let Some(&slot_raw) = func.inst_raw_operands(inst).first() else {
            return true;
        };
        return !base_disjoint_from_slot(func, t.escapes, t.base, SlotId::new(slot_raw));
    }
    // Strictly non-escaping local stack slots cannot be freed, unmapped, or concurrently
    // mutated by any callee or other thread; only matching LifetimeStart/LifetimeEnd above
    // affects their lifetime. Writable globals and escaped stack slots remain subject to
    // release/fence/call invalidation checks so speculative hoisting never introduces data races.
    if let Some(t) = target
        && let DerefBase::Slot(s) = t.base
        && t.escapes.get(s.index()).copied() == Some(EscapeKind::NoEscape)
    {
        return false;
    }
    match inst.op {
        Opcode::IndirectCall
        | Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::Fence => true,
        Opcode::Store if inst.flags.contains(InstFlags::VOLATILE) => true,
        Opcode::Call | Opcode::Invoke => {
            let safe_call = func
                .aux_calls
                .get(inst.aux as usize)
                .and_then(|cd| match cd.target {
                    CallTarget::Direct(callee) => effects.and_then(|m| m.get(&callee)),
                    _ => None,
                })
                .is_some_and(|s| {
                    (s.readonly
                        && !matches!(
                            s.alloc_kind,
                            Some(AllocatorKind::Dealloc | AllocatorKind::Realloc)
                        ))
                        || matches!(
                            s.alloc_kind,
                            Some(
                                AllocatorKind::Alloc
                                    | AllocatorKind::AllocZeroed
                                    | AllocatorKind::NoAllocShimMarker
                            )
                        )
                });
            if safe_call {
                return false;
            }
            if let Some(t) = target {
                let is_argescape = matches!(
                    t.base,
                    DerefBase::Slot(s)
                        if t.escapes.get(s.index()).copied() == Some(EscapeKind::ArgEscape)
                );
                if crate::analysis::alias::ptr_base_readonly_noalias_param(func, t.ptr).is_some() { return false; }
                let is_safe_noalias_param = ptr_base_safe_noalias_param(func, t.param_safe, t.ptr).is_some();
                if (is_argescape || is_safe_noalias_param)
                    && call_avoids_load_ptr(
                        func,
                        t.module,
                        effects,
                        t.escapes,
                        t.param_safe,
                        inst,
                        t.ptr,
                        t.size,
                    )
                {
                    return false;
                }
            }
            true
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => !func
            .aux_asm
            .get(inst.aux as usize)
            .is_some_and(|a| !a.options.may_unwind && !a.options.noreturn && (a.options.nomem || a.options.readonly)),
        _ => false,
    }
}

/// Returns `true` iff `ph` is reachable from entry `bb0` and no instruction on any path
/// from `bb0` through `ph` (inclusive of `ph`'s terminator) satisfies `inst_may_invalidate_deref`.
fn no_deref_invalidation_from_entry(
    func: &Function,
    cfg_info: &CfgInfo,
    ph: BlockId,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    target: Option<&DerefTarget<'_>>,
) -> bool {
    if !cfg_info.is_reachable(ph) {
        return false;
    }
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist: Vec<BlockId> = vec![ph];
    visited.insert(ph);
    while let Some(bb) = worklist.pop() {
        for iid in func.block_insts(bb) {
            if inst_may_invalidate_deref(func, &func.insts[iid.index()], effects, target) {
                return false;
            }
        }
        if bb == BlockId::new(0) {
            continue;
        }
        for &p in cfg_info.preds(bb) {
            if visited.insert(p) {
                worklist.push(p);
            }
        }
    }
    true
}

/// Returns `true` iff `load_id` is provably safe (dereferenceable, aligned, initialized)
/// at the end of `ph`, either because:
/// - it reads an in-bounds immutable `.rodata` global, or
/// - a dominating non-volatile `Load`/`Store` covering the same `(base, off, size)` with
///   compatible alignment executed in `load_bb` with no intervening invalidating instruction
///   (`Call`/`Invoke` not proven `readonly`, `IndirectCall`, aliasing `LifetimeStart`/`LifetimeEnd`,
///   or memory-affecting `InlineAsm`).
#[allow(clippy::too_many_arguments)]
fn load_provably_safe_at_preheader(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    ph: BlockId,
    load_id: InstId,
    ptr_bytes: u32,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    allow_uninit_memcpy_scalarize: bool,
) -> bool {
    let inst = func.insts[load_id.index()];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let ptr = ValueId::new(ops[0]);
    let align = ops[1].max(1);
    let Some(size) = func.value_type(inst.result).and_then(|t| t.byte_size(ptr_bytes)) else {
        return false;
    };
    let (target_base, target_off) = strip_ptr_const_offset(func, ptr);
    let Some(target_end) = target_off.checked_add(i128::from(size)) else {
        return false;
    };
    let deref_target = DerefTarget {
        module,
        escapes,
        param_safe,
        base: target_base,
        ptr,
        size: u64::from(size),
    };

    // Immutable in-bounds `.rodata` loads (including V128 constants) never fault,
    // provided the offset also satisfies the load's alignment requirement.
    if let DerefBase::Global(did) = target_base
        && let Some(m) = module
        && let Some(obj) = m.data_objects.get(did.index())
        && obj.section == DataSection::Rodata
        && !obj.writable
        && matches!(
            obj.linkage,
            wz_ir::Linkage::Internal
                | wz_ir::Linkage::Private
                | wz_ir::Linkage::External
                | wz_ir::Linkage::LinkOnceOdr
                | wz_ir::Linkage::WeakOdr
                | wz_ir::Linkage::AvailableExternally
        )
        && target_off >= 0
        && target_end <= obj.bytes.len() as i128
        && align <= obj.align.max(1)
        && target_off % i128::from(align) == 0
    {
        return true;
    }

    // Function parameters annotated `dereferenceable(bytes, align)` are safely readable
    // across `[0, bytes)` at function entry, provided no path from entry block `bb0` to
    // the end of `ph` executes an instruction that may invalidate dereferenceability.
    if let DerefBase::Val(param_vid) = target_base
        && let Some(meta) = func.value_meta(param_vid)
        && meta.flags.contains(ValueFlags::IS_PARAM)
        && let Some((deref_bytes, deref_align)) = func.param_dereferenceable(meta.def)
        && target_off >= 0
        && target_end <= i128::from(deref_bytes)
        && align <= deref_align.max(1)
        && deref_align.max(1) % align == 0
        && target_off % i128::from(align) == 0
        && no_deref_invalidation_from_entry(
            func,
            cfg_info,
            ph,
            effects,
            Some(&deref_target),
        )
    {
        return true;
    }

    let inst_proves_deref = |i: &Inst| -> bool {
        if i.flags.contains(InstFlags::VOLATILE) {
            return false;
        }
        let iops = func.inst_raw_operands(i);
        let (other_ptr, other_sz, other_align) = match i.op {
            Opcode::Load if iops.len() >= 2 => {
                let Some(sz) = func.value_type(i.result).and_then(|t| t.byte_size(ptr_bytes))
                else {
                    return false;
                };
                (ValueId::new(iops[0]), sz, iops[1].max(1))
            }
            Opcode::Store if iops.len() >= 3 => {
                let Some(sz) = func
                    .value_type(ValueId::new(iops[1]))
                    .and_then(|t| t.byte_size(ptr_bytes))
                else {
                    return false;
                };
                (ValueId::new(iops[0]), sz, iops[2].max(1))
            }
            Opcode::Memset if iops.len() >= 4 => {
                let Some((len_c, _)) = const_int_of(func, ValueId::new(iops[2])) else {
                    return false;
                };
                let Ok(sz) = u32::try_from(len_c) else {
                    return false;
                };
                if sz == 0 {
                    return false;
                }
                (ValueId::new(iops[0]), sz, iops[3].max(1))
            }
            Opcode::Memcpy | Opcode::Memmove
                if allow_uninit_memcpy_scalarize && iops.len() >= 4 =>
            {
                let Some((len_c, _)) = const_int_of(func, ValueId::new(iops[2])) else {
                    return false;
                };
                let Ok(sz) = u32::try_from(len_c) else {
                    return false;
                };
                if sz == 0 {
                    return false;
                }
                (ValueId::new(iops[0]), sz, iops[3].max(1))
            }
            _ => return false,
        };
        if other_align < align {
            return false;
        }
        let (other_base, other_off) = strip_ptr_const_offset(func, other_ptr);
        if other_base != target_base {
            return false;
        }
        let Some(other_end) = other_off.checked_add(i128::from(other_sz)) else {
            return false;
        };
        other_off <= target_off
            && other_end >= target_end
            && (target_off - other_off) % i128::from(align) == 0
    };

    // Walk up the dominator tree from `ph` to find the nearest dominating block `load_bb`
    // where a qualifying `Load`/`Store` executes with no subsequent invalidating instruction.
    let mut load_bb: Option<BlockId> = None;
    let mut cur = ph;
    loop {
        let mut proven_here = false;
        let mut invalidated_here = false;
        for iid in func.block_insts(cur) {
            let i = func.insts[iid.index()];
            if inst_proves_deref(&i) {
                proven_here = true;
            } else if inst_may_invalidate_deref(
                func,
                &i,
                effects,
                Some(&deref_target),
            ) {
                proven_here = false;
                invalidated_here = true;
            }
        }
        if proven_here {
            load_bb = Some(cur);
            break;
        }
        if invalidated_here {
            // An invalidation occurred in `cur` (which dominates `ph`) after any earlier load.
            return false;
        }
        if cur == BlockId::new(0) {
            break;
        }
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom.is_invalid() || idom == cur {
            break;
        }
        cur = idom;
    }

    let Some(load_bb) = load_bb else {
        return false;
    };
    if load_bb == ph {
        return true;
    }

    // Reverse CFG BFS from `ph`'s predecessors stopping at `load_bb`: every intermediate
    // block on ANY path from `load_bb` to `ph` must be free of invalidating instructions.
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist: Vec<BlockId> = Vec::new();
    for &p in cfg_info.preds(ph) {
        if p != load_bb && visited.insert(p) {
            worklist.push(p);
        }
    }
    while let Some(bb) = worklist.pop() {
        for iid in func.block_insts(bb) {
            if inst_may_invalidate_deref(
                func,
                &func.insts[iid.index()],
                effects,
                Some(&deref_target),
            ) {
                return false;
            }
        }
        if bb == BlockId::new(0) {
            // Reached entry without passing through `load_bb`.
            return false;
        }
        for &p in cfg_info.preds(bb) {
            if p != load_bb && visited.insert(p) {
                worklist.push(p);
            }
        }
    }
    true
}

/// Returns `true` iff no instruction anywhere inside `lp.blocks` may write or alias `load_id`.
#[allow(clippy::too_many_arguments)]
fn load_is_loop_memory_invariant(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    readonly_funcs: Option<&FxHashSet<FuncId>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    lp: &LoopInfo,
    load_id: InstId,
    ptr_bytes: u32,
) -> bool {
    let load_inst = func.insts[load_id.index()];
    let Some(&ptr_raw) = func.inst_raw_operands(&load_inst).first() else {
        return false;
    };
    let load_ptr = ValueId::new(ptr_raw);
    let Some(load_ty) = func.value_type(load_inst.result) else {
        return false;
    };
    let Some(load_size_u32) = load_ty.byte_size(ptr_bytes) else {
        return false;
    };
    let load_size = u64::from(load_size_u32);
    if is_in_bounds_immutable_rodata(func, module, load_ptr, load_size) {
        return true;
    }
    let load_noescape_slot = ptr_base_noescape_slot(func, escapes, load_ptr).is_some();
    let load_argescape_slot = ptr_base_slot(func, load_ptr)
        .filter(|s| escapes.get(s.index()).copied() == Some(EscapeKind::ArgEscape));
    let load_safe_noalias_param = ptr_base_safe_noalias_param(func, param_safe, load_ptr).is_some();
    let load_imm_param = crate::analysis::alias::ptr_base_readonly_noalias_param(func, load_ptr).is_some();
    let load_is_heap = ptr_is_heap_alloc(func, module, load_ptr);
    let scope_mask = crate::analysis::alias_scope_valid_mask_for_loop(func, dom, lp.header);
    let mut load_decomp: Option<PtrDecomp> = None;

    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            if iid == load_id {
                continue;
            }
            let other = func.insts[iid.index()];
            match other.op {
                Opcode::Store => {
                    if other.flags.contains(InstFlags::VOLATILE) {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&other);
                    if ops.len() < 2 {
                        return false;
                    }
                    let st_ptr = ValueId::new(ops[0]);
                    let st_val = ValueId::new(ops[1]);
                    let Some(st_ty) = func.value_type(st_val) else {
                        return false;
                    };
                    let Some(st_size) = st_ty.byte_size(ptr_bytes) else {
                        return false;
                    };
                    if load_imm_param || crate::analysis::scoped_noalias_with_mask(func, scope_mask, load_id, iid) {
                        continue;
                    }
                    let quick = alias_with_module_and_param_safe(func, module, escapes, param_safe, load_ptr, load_size, st_ptr, u64::from(st_size));
                    if quick != AliasResult::NoAlias {
                        let d_load =
                            load_decomp.get_or_insert_with(|| decompose_ptr(func, module, load_ptr));
                        let d_st = decompose_ptr(func, module, st_ptr);
                        if quick != AliasResult::MayAlias || d_load.base != d_st.base {
                            return false;
                        }
                        let bounds = collect_dominating_unsigned_bounds(func, cfg_info, dom, bb);
                        if alias_decomposed_with_bounds(
                            func,
                            escapes,
                            Some(param_safe),
                            Some(&bounds),
                            d_load,
                            load_size,
                            &d_st,
                            u64::from(st_size),
                        ) != AliasResult::NoAlias
                        {
                            return false;
                        }
                    }
                }
                Opcode::Load => {
                    if other.flags.contains(InstFlags::VOLATILE) {
                        return false;
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    if load_noescape_slot || load_imm_param {
                        continue;
                    }
                    let callee_sum = func
                        .aux_calls
                        .get(other.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(callee) => effects.and_then(|m| m.get(&callee)),
                            _ => None,
                        });
                    if (load_argescape_slot.is_some() || load_safe_noalias_param)
                        && call_avoids_load_ptr(
                            func, module, effects, escapes, param_safe, &other, load_ptr, load_size,
                        )
                    {
                        // An `ArgEscape` slot or non-captured `NO_ALIAS` parameter was never
                        // stored to memory, cast to int, returned, or passed to a capturing call.
                        // A call that passes no pointer aliasing this address (or whose bounded
                        // `param_write_end` range is disjoint) cannot modify it.
                        continue;
                    }
                    if let Some(sum) = callee_sum {
                        if sum.readonly {
                            continue;
                        }
                        if matches!(
                            sum.alloc_kind,
                            Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                        ) && load_is_heap
                        {
                            continue;
                        }
                        if matches!(
                            sum.alloc_kind,
                            Some(AllocatorKind::Dealloc | AllocatorKind::Realloc)
                        ) && load_is_heap
                        {
                            let ops = func.inst_raw_operands(&other);
                            let arg0_idx = if other.op == Opcode::Invoke { 2 } else { 0 };
                            if let Some(&w) = ops.get(arg0_idx)
                                && alias_with_module_and_param_safe(
                                    func,
                                    module,
                                    escapes,
                                    param_safe,
                                    load_ptr,
                                    load_size,
                                    ValueId::new(w),
                                    0,
                                ) == AliasResult::NoAlias
                            {
                                continue;
                            }
                        }
                        return false;
                    }
                    if direct_call_is_readonly(func, module, readonly_funcs, &other) {
                        continue;
                    }
                    return false;
                }
                Opcode::IndirectCall | Opcode::TailCall => {
                    if !(load_noescape_slot || load_imm_param) {
                        return false;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    let ops = func.inst_raw_operands(&other);
                    if other.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        return false;
                    }
                    let dst = ValueId::new(ops[0]);
                    let len = const_int_of(func, ValueId::new(ops[2]))
                        .map_or(0, |(c, _)| u64::try_from(c).unwrap_or(0));
                    if load_imm_param || crate::analysis::scoped_noalias_with_mask(func, scope_mask, load_id, iid) { continue; }
                    if alias_with_module_and_param_safe(func, module, escapes, param_safe, load_ptr, load_size, dst, len) != AliasResult::NoAlias {
                        return false;
                    }
                }
                Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedStore => return false,
                Opcode::SveOp if func.aux_sve.get(other.aux as usize)
                    .and_then(|s| s.opcode()).is_none_or(|op| op.writes_mem()) => return false,
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let Some(&slot_raw) = func.inst_raw_operands(&other).first() else { return false };
                    if !load_disjoint_from_slot(func, escapes, load_ptr, SlotId::new(slot_raw)) {
                        return false;
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    let is_readonly_asm = func
                        .aux_asm
                        .get(other.aux as usize)
                        .is_some_and(|a| !a.options.may_unwind && (a.options.nomem || a.options.readonly));
                    if !is_readonly_asm {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Precomputes the set of defined functions in `module` whose bodies are locally
/// `readonly`/`readnone` (matching [`direct_call_is_readonly`]).
pub(crate) fn compute_readonly_funcs(module: &Module) -> FxHashSet<FuncId> {
    let mut out = FxHashSet::default();
    for callee in &module.functions {
        if callee.blocks.is_empty()
            || matches!(
                callee.meta.linkage,
                wz_ir::Linkage::WeakAny | wz_ir::Linkage::LinkOnceAny
            )
        {
            continue;
        }
        let mut is_ro = true;
        'scan: for bi in 0..callee.blocks.len() {
            for iid in callee.block_insts(BlockId::from_usize(bi)) {
                let inst = callee.insts[iid.index()];
                if classify_inst_effect(callee, &inst, None) > EffectKind::ReadOnly {
                    is_ro = false;
                    break 'scan;
                }
            }
        }
        if is_ro {
            out.insert(callee.id);
        }
    }
    out
}

/// Checks whether a direct `Call` is provably `readonly`/`readnone` using `readonly_funcs`
/// (precomputed for parallel execution) or `module` if available.
fn direct_call_is_readonly(
    func: &Function,
    module: Option<&Module>,
    readonly_funcs: Option<&FxHashSet<FuncId>>,
    call_inst: &Inst,
) -> bool {
    let Some(cd) = func.aux_calls.get(call_inst.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(callee_id) = cd.target else {
        return false;
    };
    if let Some(ro) = readonly_funcs {
        return ro.contains(&callee_id);
    }
    let Some(m) = module else {
        return false;
    };
    let Some(callee) = m.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || matches!(
            callee.meta.linkage,
            wz_ir::Linkage::WeakAny | wz_ir::Linkage::LinkOnceAny
        )
    {
        return false;
    }
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            let eff = classify_inst_effect(callee, &inst, None);
            if eff > EffectKind::ReadOnly {
                return false;
            }
        }
    }
    true
}

fn drop_speculative_flags(inst: &mut Inst) {
    match inst.op {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Neg | Opcode::Shl => {
            inst.flags = InstFlags(inst.flags.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw()));
        }
        Opcode::SDiv | Opcode::UDiv | Opcode::LShr | Opcode::AShr => {
            inst.flags = InstFlags(inst.flags.raw() & !InstFlags::EXACT.raw());
        }
        _ => {}
    }
}

/// Forgets what a result promised under the guard it is hoisted past: its range and that it is not null.
fn drop_guarded_result_facts(func: &mut Function, result: ValueId) {
    if !result.is_valid() {
        return;
    }
    func.value_ranges.retain(|&(value, _)| value != result);
    let meta = &mut func.values[result.index()];
    meta.flags = meta.flags.without(ValueFlags::NON_NULL);
}

fn move_inst_before(func: &mut Function, inst_id: InstId, before: InstId) {
    func.unlink_inst(inst_id);
    if func.has_alias_scopes() { func.clear_inst_alias_scope(inst_id); }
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

fn safe_inst_value_uses(func: &Function, inst: &Inst) -> Vec<ValueId> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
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
        | Opcode::Fence
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::LandingPad => {}
        Opcode::Phi => {
            for (_, v) in func.phi_incomings(inst) {
                out.push(v);
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::CatchRet | Opcode::CleanupRet => {
            if let Some(&v) = ops.first() {
                out.push(ValueId::new(v));
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&v) = ops.first() {
                out.push(ValueId::new(v));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
            for &w in ops.iter().take(2) {
                out.push(ValueId::new(w));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg | Opcode::AtomicWait
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for &w in ops.iter().take(3) {
                out.push(ValueId::new(w));
            }
        }
        Opcode::Invoke => {
            for &w in ops.iter().skip(2) {
                out.push(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                out.push(tok);
            }
        }
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
            for &w in ops {
                out.push(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                out.push(tok);
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                parent_pad: Some(p),
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                out.push(*p);
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for op in &asm.operands {
                    match *op {
                        AsmOperandKind::In { value, .. }
                        | AsmOperandKind::InOut {
                            in_value: value, ..
                        }
                        | AsmOperandKind::InLateOut {
                            in_value: value, ..
                        } => out.push(value),
                        _ => {}
                    }
                }
            }
        }
        _ => {
            for &w in ops {
                out.push(ValueId::new(w));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    #[test]
    fn licm_hoists_invariant_pure_chain_and_guaranteed_load_to_preheader() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "licm_sum",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let k = fb.param(1);
            let slot = fb.create_slot(8, 8);

            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, k, 8);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            // Invariant load + invariant pure arithmetic inside loop header (guaranteed to execute)
            let inv_load = fb.load(ptr, TypeId::I64, 8);
            let inv_mul = fb.mul(inv_load, k);
            let next_acc = fb.add(acc_phi, inv_mul);
            let next_i = fb.add(i_phi, one);
            let cond = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi_id, hdr, next_i);
            fb.add_phi_incoming(acc_phi_id, hdr, next_acc);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[next_acc]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &LicmPass,
            fid,
            &[InterpValue::i64(5), InterpValue::i64(7)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let hdr_loads = f_after
            .block_insts(hdr)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        let hdr_muls = f_after
            .block_insts(hdr)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Mul)
            .count();
        let ph_loads = f_after
            .block_insts(ph)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(hdr_loads, 0, "invariant load should be hoisted out of hdr");
        assert_eq!(hdr_muls, 0, "invariant mul should be hoisted out of hdr");
        assert_eq!(ph_loads, 1, "invariant load should land in preheader");
    }

    #[test]
    fn licm_does_not_speculate_guarded_load_on_zero_trip_loop() {
        // Guarded load in loop body (does NOT dominate header/exit) must NOT be hoisted!
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "licm_guarded",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, body, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let ptr = fb.param(1);

            ph = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, i_phi, n);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            // If n == 0, ptr may be NULL -> hoisting this load would fault!
            let v = fb.load(ptr, TypeId::I64, 8);
            let next_acc = fb.add(acc_phi, v);
            let next_i = fb.add(i_phi, one);
            fb.add_phi_incoming(i_phi_id, body, next_i);
            fb.add_phi_incoming(acc_phi_id, body, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_phi]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        // Pass n = 0 and NULL ptr: must succeed cleanly without faulting!
        let after = diff_check_pass(
            &module,
            &LicmPass,
            fid,
            &[InterpValue::i64(0), InterpValue::Ptr(wz_ir::Pointer::NULL)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let body_loads = f_after
            .block_insts(body)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(body_loads, 1, "guarded load must remain inside body");
    }

    #[test]
    fn licm_deletes_pure_empty_unit_step_counted_loop() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "empty_counted_loop",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c99 = fb.const_int(TypeId::I64, 99);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let next_i = fb.add(i_phi, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi_id, hdr, next_i);
            fb.branch(cont, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[c99]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &LicmPass,
            fid,
            &[InterpValue::i64(10)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let ph_term = f_after.insts[f_after.blocks[ph.index()].last_inst.index()];
        assert_eq!(ph_term.op, Opcode::Jump);
        assert_eq!(
            BlockId::new(f_after.inst_raw_operands(&ph_term)[0]),
            exit_bb,
            "pure empty unit-step counted loop must bypass directly from preheader to exit_bb"
        );
    }

    #[test]
    fn licm_empty_counted_loop_deletion_scrubs_value_ranges() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "empty_loop_with_vr",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb);
        let iv_val;
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c7 = fb.const_int(TypeId::I64, 7);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            iv_val = i_phi;
            let next_i = fb.add(i_phi, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.add_phi_incoming(i_phi_id, hdr, next_i);
            fb.branch(cont, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[c7]);
            fb.finish();
        }
        let mut module = mb.finish();
        module
            .defined_func_mut(fid)
            .unwrap()
            .value_ranges
            .push((iv_val, wz_ir::ValueRange { lo: 0, hi: 100 }));
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &LicmPass,
            fid,
            &[InterpValue::i64(5)],
            cfg,
            InterpConfig::default(),
        )
        .expect("value_ranges on deleted loop IV must be scrubbed cleanly");
        let f_after = after.defined_func(fid).unwrap();
        assert!(f_after.value_ranges.is_empty());
        let ph_term = f_after.insts[f_after.blocks[ph.index()].last_inst.index()];
        assert_eq!(BlockId::new(f_after.inst_raw_operands(&ph_term)[0]), exit_bb);
    }

    #[test]
    fn licm_rejects_mismatched_ptrtoint_width_and_irreducible_subcycle() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Case A: 64-bit ptr IV compared via wide i128 PtrToInt against 1 << 65 (infinite loop!).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "wide_ptrtoint_inf",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (ph, hdr, exit_bb);
            {
                let mut fb = mb.build_function(fid);
                let p0 = fb.param(0);
                ph = fb.create_block();
                hdr = fb.create_block();
                exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let one = fb.const_int(TypeId::I64, 1);
                let big = fb.const_int(TypeId::I128, 1u128 << 65);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (p_phi_id, p_phi) = fb.phi(TypeId::PTR, &[(ph, p0)]);
                let next_p = fb.ptr_offset(p_phi, one);
                let as_i128 = fb.cast(Opcode::PtrToInt, next_p, TypeId::I128);
                let cont = fb.icmp(ICmpPred::Ult, as_i128, big);
                fb.add_phi_incoming(p_phi_id, hdr, next_p);
                fb.branch(cont, hdr, exit_bb);

                fb.switch_to_block(exit_bb);
                fb.ret(&[c1]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut analyses = FunctionAnalysisCache::default();
            LicmPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            let f = module.defined_func(fid).unwrap();
            let ph_term = f.insts[f.blocks[ph.index()].last_inst.index()];
            assert_eq!(
                BlockId::new(f.inst_raw_operands(&ph_term)[0]),
                hdr,
                "mismatched i128 PtrToInt comparison must NOT delete loop"
            );
        }

        // Case B: Irreducible internal cycle `a <-> b` inside counted loop (may diverge!).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "irred_subcycle",
                vec![TypeId::I64, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (ph, hdr, bb_c, bb_a, bb_b, latch, exit_bb);
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let flag = fb.param(1);
                ph = fb.create_block();
                hdr = fb.create_block();
                bb_c = fb.create_block();
                bb_a = fb.create_block();
                bb_b = fb.create_block();
                latch = fb.create_block();
                exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let cond = fb.icmp(ICmpPred::Ult, i_phi, n);
                fb.branch(cond, bb_c, exit_bb);

                fb.switch_to_block(bb_c);
                fb.branch(flag, bb_a, bb_b);

                fb.switch_to_block(bb_a);
                fb.branch(flag, bb_b, latch);

                fb.switch_to_block(bb_b);
                fb.branch(flag, bb_a, latch);

                fb.switch_to_block(latch);
                let next_i = fb.add(i_phi, one);
                fb.add_phi_incoming(i_phi_id, latch, next_i);
                fb.jump(hdr);

                fb.switch_to_block(exit_bb);
                fb.ret(&[zero]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut analyses = FunctionAnalysisCache::default();
            LicmPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            let f = module.defined_func(fid).unwrap();
            let ph_term = f.insts[f.blocks[ph.index()].last_inst.index()];
            assert_eq!(
                BlockId::new(f.inst_raw_operands(&ph_term)[0]),
                hdr,
                "loop containing irreducible internal sub-cycle must NOT be deleted"
            );
        }
    }

    #[test]
    fn licm_promotes_loop_field_load_store_pair_into_ssa() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "promote_cursor",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (entry, ph, hdr, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(1);
            let slot = fb.create_slot(8, 8);
            entry = fb.create_block();
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let cur_ptr = fb.addr_of_slot(slot);
            fb.store(cur_ptr, zero, 8);
            fb.jump(ph);

            fb.switch_to_block(ph);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let pos = fb.load(cur_ptr, TypeId::I64, 8);
            let next_pos = fb.add(pos, one);
            fb.store(cur_ptr, next_pos, 8);
            let cont = fb.icmp(ICmpPred::Ult, next_pos, n);
            fb.branch(cont, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            let final_pos = fb.load(cur_ptr, TypeId::I64, 8);
            fb.ret(&[final_pos]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &LicmPass,
            fid,
            &[InterpValue::Ptr(wz_ir::Pointer::NULL), InterpValue::i64(7)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let hdr_mem = f_after
            .block_insts(hdr)
            .filter(|&iid| matches!(f_after.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(hdr_mem, 0, "loop field load+store must be promoted out of hdr");
        let ph_loads = f_after
            .block_insts(ph)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        let exit_stores = f_after
            .block_insts(exit_bb)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(ph_loads, 1);
        assert_eq!(exit_stores, 1);
    }

    #[test]
    fn licm_promotes_multi_exit_and_conditional_store_with_dirty_guard() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let build_multi_exit = |mb: &mut ModuleBuilder, name: &str| {
            let f = mb.declare_function(
                name,
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(f);
            let (cursor_p, limit, early) = (fb.param(0), fb.param(1), fb.param(2));
            let [ph, hdr, body, exit_bb] = [0; 4].map(|_| fb.create_block());
            fb.switch_to_block(exit_bb);
            let (exit_phi, rv) = fb.phi(TypeId::I64, &[]);
            fb.ret(&[rv]);
            fb.switch_to_block(ph);
            let step = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let pos = fb.load(cursor_p, TypeId::I64, 8);
            let done = fb.icmp(ICmpPred::Uge, pos, limit);
            fb.add_phi_incoming(exit_phi, hdr, pos);
            fb.branch(done, exit_bb, body);
            fb.switch_to_block(body);
            let next_pos = fb.add(pos, step);
            fb.store(cursor_p, next_pos, 8);
            let cont = fb.icmp(ICmpPred::Ne, next_pos, early);
            fb.add_phi_incoming(exit_phi, body, next_pos);
            fb.branch(cont, hdr, exit_bb);
            fb.finish();
            (f, hdr, body)
        };

        let mut mb = ModuleBuilder::new(target);
        let (fid, hdr, body) = build_multi_exit(&mut mb, "promote_multi_exit");
        let f_wrap = mb.declare_function(
            "wrap",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_wrap);
            let init = fb.param(0);
            let limit = fb.param(1);
            let early = fb.param(2);
            let s = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p = fb.addr_of_slot(s);
            fb.store(p, init, 8);
            let r = fb
                .call(fid, &[p, limit, early], TypeId::I64, None, None)
                .unwrap();
            let after_mem = fb.load(p, TypeId::I64, 8);
            let c100 = fb.const_int(TypeId::I64, 100);
            let scaled = fb.mul(r, c100);
            let out = fb.add(scaled, after_mem);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut analyses = FunctionAnalysisCache::new();
        LicmPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut analyses,
            )
            .unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f_after = module.defined_func(fid).unwrap();
        assert_eq!(
            f_after
                .block_insts(hdr)
                .filter(|&iid| matches!(f_after.insts[iid.index()].op, Opcode::Load | Opcode::Store))
                .count(),
            0,
            "hdr load should be promoted"
        );
        assert_eq!(
            f_after
                .block_insts(body)
                .filter(|&iid| matches!(f_after.insts[iid.index()].op, Opcode::Load | Opcode::Store))
                .count(),
            0,
            "body store should be promoted"
        );
        for (init, limit, early) in [(5, 3, 99), (0, 5, 3), (0, 4, 99)] {
            let mut before_m = ModuleBuilder::new(target);
            let (f_b, _, _) = build_multi_exit(&mut before_m, "promote_multi_exit");
            let w_b = before_m.declare_function(
                "wrap",
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = before_m.build_function(w_b);
                let (a, b, c) = (fb.param(0), fb.param(1), fb.param(2));
                let s = fb.create_slot(8, 8);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let p = fb.addr_of_slot(s);
                fb.store(p, a, 8);
                let r = fb.call(f_b, &[p, b, c], TypeId::I64, None, None).unwrap();
                let m = fb.load(p, TypeId::I64, 8);
                let c100 = fb.const_int(TypeId::I64, 100);
                let scaled = fb.mul(r, c100);
                let out = fb.add(scaled, m);
                fb.ret(&[out]);
                fb.finish();
            }
            let mb_fin = before_m.finish();
            let mut i1 = wz_ir::Interpreter::new(&mb_fin, InterpConfig::default());
            let mut i2 = wz_ir::Interpreter::new(&module, InterpConfig::default());
            let args = [
                InterpValue::i64(init),
                InterpValue::i64(limit),
                InterpValue::i64(early),
            ];
            assert_eq!(
                i1.run(w_b, &args).unwrap().status,
                i2.run(f_wrap, &args).unwrap().status
            );
        }
    }

    #[test]
    fn licm_rejects_field_promotion_on_alias_call_and_invoke() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Case 1: Aliasing store through unknown pointer parameter `other_p`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "alias_store",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Win64,
            );
            let hdr;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let other_p = fb.param(1);
                let n = fb.param(2);
                let ph = fb.create_block();
                hdr = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                fb.store(other_p, c1, 8);
                let cond = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(cond, hdr, exit);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                2,
                "aliasing store must prevent field promotion"
            );
        }

        // Case 2: Unknown call inside loop.
        {
            let mut mb = ModuleBuilder::new(target);
            let ext = mb.declare_extern(
                "ext_unknown",
                wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
            );
            let fid = mb.declare_function(
                "call_in_loop",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Win64,
            );
            let hdr;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let n = fb.param(1);
                let ph = fb.create_block();
                hdr = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                fb.call(ext, &[], TypeId::VOID, None, None);
                let cond = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(cond, hdr, exit);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                1,
                "unknown call must prevent field promotion"
            );
        }

        // Case 3: Invoke (may unwind) inside loop, even on a NoEscape local slot.
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__CxxFrameHandler3",
                wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
            );
            let ext = mb.declare_extern(
                "ext_throw",
                wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
            );
            let fid = mb.declare_function(
                "invoke_in_loop",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Win64,
            );
            let hdr;
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let s = fb.create_slot(8, 8);
                let ph = fb.create_block();
                hdr = fb.create_block();
                let body = fb.create_block();
                let clean = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let p = fb.addr_of_slot(s);
                let zero = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(p, zero, 8);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                fb.invoke(ext, &[], TypeId::VOID, body, clean, None, None);
                fb.switch_to_block(body);
                let cond = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(cond, hdr, exit);
                fb.switch_to_block(clean);
                let (_, cp) = fb.cleanup_pad(None, &[]);
                fb.cleanup_ret(cp, None);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                1,
                "Invoke inside loop must prevent field promotion"
            );
        }
    }

    #[test]
    fn licm_field_promotion_soundness_regressions() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1) Nested loop where inner multi-exit split triggers `cfg_changed`:
        //    outer loop must not hoist inner preheader load out with stale blocks.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "nested_split_loop",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let [outer_n, inner_n] = [fb.param(0), fb.param(1)];
                let slot = fb.create_slot(8, 8);
                let [entry, o_hdr, i_ph, i_hdr, i_step, o_latch, done] =
                    std::array::from_fn(|_| fb.create_block());

                fb.switch_to_block(entry);
                let p = fb.addr_of_slot(slot);
                let [z, c1, c3] = [
                    fb.const_zero(TypeId::I64),
                    fb.const_int(TypeId::I64, 1),
                    fb.const_int(TypeId::I64, 3),
                ];
                fb.store(p, z, 8);
                fb.jump(o_hdr);

                fb.switch_to_block(o_hdr);
                let (oi_phi, oi) = fb.phi(TypeId::I64, &[(entry, z)]);
                fb.jump(i_ph);

                fb.switch_to_block(i_ph);
                fb.jump(i_hdr);

                fb.switch_to_block(i_hdr);
                let (ii_phi, ii) = fb.phi(TypeId::I64, &[(i_ph, z)]);
                let cur = fb.load(p, TypeId::I64, 8);
                let next_v = fb.add(cur, c1);
                fb.store(p, next_v, 8);
                let stop_early = fb.icmp(ICmpPred::Eq, ii, c3);
                fb.branch(stop_early, o_latch, i_step);

                fb.switch_to_block(i_step);
                let ii_next = fb.add(ii, c1);
                let i_more = fb.icmp(ICmpPred::Ult, ii_next, inner_n);
                fb.branch(i_more, i_hdr, o_latch);

                fb.switch_to_block(o_latch);
                let mid = fb.load(p, TypeId::I64, 8);
                let bumped = fb.add(mid, c1);
                fb.store(p, bumped, 8);
                let oi_next = fb.add(oi, c1);
                let o_more = fb.icmp(ICmpPred::Ult, oi_next, outer_n);
                fb.branch(o_more, o_hdr, done);

                fb.add_phi_incoming(oi_phi, o_latch, oi_next);
                fb.add_phi_incoming(ii_phi, i_step, ii_next);

                fb.switch_to_block(done);
                let res = fb.load(p, TypeId::I64, 8);
                fb.ret(&[res]);
                fb.finish();
            }
            let m = mb.finish();
            diff_check_pass(
                &m,
                &LicmPass,
                fid,
                &[InterpValue::i64(4), InterpValue::i64(6)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("nested loop with exit edge split must preserve exact semantics");
        }

        // 2) Escaped stack slot with conditional high-align store must use dirty guard,
        //    never unconditional writeback (so store stays in loop body or guarded exit).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "escaped_slot_cond_store",
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let exit_bb;
            {
                let mut fb = mb.build_function(fid);
                let sink = fb.param(0);
                let n = fb.param(1);
                let flag = fb.param(2);
                let slot = fb.create_slot(16, 16);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let then_bb = fb.create_block();
                let latch = fb.create_block();
                exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let p = fb.addr_of_slot(slot);
                // Escape `p` through `sink`.
                fb.store(sink, p, 8);
                let z = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(p, z, 4);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
                let v = fb.load(p, TypeId::I64, 4);
                let take = fb.icmp(ICmpPred::Ne, flag, z);
                fb.branch(take, then_bb, latch);

                fb.switch_to_block(then_bb);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 16);
                fb.jump(latch);

                fb.switch_to_block(latch);
                let i_next = fb.add(i, c1);
                let more = fb.icmp(ICmpPred::Ult, i_next, n);
                fb.branch(more, hdr, exit_bb);
                fb.add_phi_incoming(i_phi, latch, i_next);

                fb.switch_to_block(exit_bb);
                let out = fb.load(p, TypeId::I64, 4);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            let m_ro = m.clone();
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&m).expect("escaped slot loop must verify");
            let f = m.defined_func(fid).unwrap();
            let exit_uncond_stores = f
                .block_insts(exit_bb)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                .count();
            assert_eq!(
                exit_uncond_stores, 0,
                "escaped slot must not receive an unconditional writeback store in exit_bb"
            );
        }

        // 3) Non-willreturn nounwind readnone call and noreturn nomem asm must block promotion.
        {
            let mut mb = ModuleBuilder::new(target);
            let callee = mb.declare_function(
                "maybe_diverge",
                vec![],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(callee);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.jump(bb);
                fb.finish();
            }
            let f_call = mb.declare_function(
                "loop_with_non_willreturn_call",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let hdr_c;
            {
                let mut fb = mb.build_function(f_call);
                let n = fb.param(0);
                let s = fb.create_slot(8, 8);
                let ph = fb.create_block();
                hdr_c = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let p = fb.addr_of_slot(s);
                let z = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(p, z, 8);
                fb.jump(hdr_c);
                fb.switch_to_block(hdr_c);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                let _ = fb.call(callee, &[], TypeId::VOID, None, None);
                let more = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(more, hdr_c, exit);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let f_asm = mb.declare_function(
                "loop_with_noreturn_asm",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let hdr_a;
            {
                let mut fb = mb.build_function(f_asm);
                let n = fb.param(0);
                let s = fb.create_slot(8, 8);
                let ph = fb.create_block();
                hdr_a = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let p = fb.addr_of_slot(s);
                let z = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(p, z, 8);
                fb.jump(hdr_a);
                fb.switch_to_block(hdr_a);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                fb.inline_asm(
                    wz_ir::AsmData {
                        template: "ud2".to_owned(),
                        operands: vec![],
                        clobbers: vec![],
                        options: wz_ir::AsmOptions {
                            nomem: true,
                            noreturn: true,
                            may_unwind: false,
                            ..Default::default()
                        },
                    },
                    TypeId::VOID,
                );
                let more = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(more, hdr_a, exit);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff_map = mod_cache.effects_arc(&m);
            assert!(!eff_map[&callee].willreturn);

            let m_ro = m.clone();
            let mut fc1 = FunctionAnalysisCache::new();
            fc1.set_module_effects(Some(std::sync::Arc::clone(&eff_map)));
            LicmPass
                .run(m.defined_func_mut(f_call).unwrap(), Some(&m_ro), &cfg, &mut fc1)
                .unwrap();
            let mut fc2 = FunctionAnalysisCache::new();
            fc2.set_module_effects(Some(eff_map));
            LicmPass
                .run(m.defined_func_mut(f_asm).unwrap(), Some(&m_ro), &cfg, &mut fc2)
                .unwrap();

            for (fid, hdr, label) in [
                (f_call, hdr_c, "non-willreturn call"),
                (f_asm, hdr_a, "noreturn nomem inline asm"),
            ] {
                let f = m.defined_func(fid).unwrap();
                assert_eq!(
                    f.block_insts(hdr)
                        .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                        .count(),
                    1,
                    "{label} must block field promotion"
                );
            }
        }

        // 4) Unreachable outside block targeting a non-header loop block must block promotion.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "unreachable_pred_into_body",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let hdr;
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let s = fb.create_slot(8, 8);
                let ph = fb.create_block();
                let dead = fb.create_block();
                hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let p = fb.addr_of_slot(s);
                let z = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(p, z, 8);
                fb.jump(hdr);
                fb.switch_to_block(dead);
                fb.jump(body);
                fb.switch_to_block(hdr);
                let v = fb.load(p, TypeId::I64, 8);
                let nv = fb.add(v, c1);
                fb.store(p, nv, 8);
                fb.jump(body);
                fb.switch_to_block(body);
                let more = fb.icmp(ICmpPred::Ult, nv, n);
                fb.branch(more, hdr, exit);
                fb.switch_to_block(exit);
                fb.ret(&[nv]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&m).expect("module with unreachable outside pred must verify");
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                1,
                "unreachable outside predecessor into non-header loop block must block promotion"
            );
        }
    }

    #[test]
    fn licm_promotes_loop_field_with_cold_grow_call_flush_and_reload() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Cold helper `grow(p)`: reads `*p`, adds 100 to `*p` (simulating capacity/len update).
        let grow_fid = mb.declare_function(
            "cold_grow",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(grow_fid);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let old = fb.load(p, TypeId::I64, 8);
            let c100 = fb.const_int(TypeId::I64, 100);
            let nv = fb.add(old, c100);
            fb.store(p, nv, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // Hot loop: increments `*p` by 1 each iteration; when `i == 5` calls `cold_grow(p)`.
        let loop_fid = mb.declare_function(
            "hot_loop_with_cold_grow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        {
            let mut fb = mb.build_function(loop_fid);
            let n = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let ph = fb.create_block();
            hdr = fb.create_block();
            let cold = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let p = fb.addr_of_slot(slot);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c5 = fb.const_int(TypeId::I64, 5);
            fb.store(p, z, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let cur = fb.load(p, TypeId::I64, 8);
            let inc = fb.add(cur, c1);
            fb.store(p, inc, 8);
            let is_5 = fb.icmp(ICmpPred::Eq, i, c5);
            fb.branch(is_5, cold, latch);

            fb.switch_to_block(cold);
            fb.call(grow_fid, &[p], TypeId::VOID, None, None);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, latch, next_i);
            let more = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            let final_v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[final_v]);
            fb.finish();
        }

        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let snap = after.clone();
        LicmPass
            .run(after.defined_func_mut(loop_fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        // Differential check for n=3 (cold_grow never runs) and n=10 (cold_grow runs at i==5 -> +100!).
        for n in [0i64, 3, 6, 10] {
            crate::diff_check_module(
                &before,
                &after,
                loop_fid,
                &[wz_ir::InterpValue::i64(n)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }

        // Hot header block must have ZERO Load/Store instructions left!
        let f = after.defined_func(loop_fid).unwrap();
        let hdr_mem = f
            .block_insts(hdr)
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(hdr_mem, 0, "hot header must promote field to register despite cold grow call");
    }

    #[test]
    fn licm_promotes_loop_field_with_cold_invoke_flush_before_unwind() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let pers = mb.declare_extern(
            "rust_eh_personality",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb.declare_extern(
            "may_throw_grow",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "hot_loop_with_cold_invoke",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            let ph = fb.create_block();
            hdr = fb.create_block();
            let cold = fb.create_block();
            let normal = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let lpad = fb.create_block();

            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c5 = fb.const_int(TypeId::I64, 5);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let cur = fb.load(p, TypeId::I64, 8);
            let inc = fb.add(cur, c1);
            fb.store(p, inc, 8);
            let is_5 = fb.icmp(ICmpPred::Eq, i, c5);
            fb.branch(is_5, cold, latch);

            fb.switch_to_block(cold);
            fb.invoke(may_throw, &[p], TypeId::VOID, normal, lpad, None, None);

            fb.switch_to_block(normal);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, latch, next_i);
            let more = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);

            fb.switch_to_block(lpad);
            let (_, exn) = fb.landingpad(TypeId::I64, pers, true, vec![]);
            fb.resume(exn);
            fb.finish();
        }

        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let snap = m.clone();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&m).expect("module with promoted cold Invoke must verify");

        let f = m.defined_func(fid).unwrap();
        let hdr_mem = f
            .block_insts(hdr)
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(hdr_mem, 0, "hot header must promote field despite cold Invoke");
    }

    #[test]
    fn licm_promotes_outer_loop_field_across_inner_scan_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let fid = mb.declare_function(
            "outer_loop_cursor_promo",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let outer_hdr;
        {
            let mut fb = mb.build_function(fid);
            let outer_n = fb.param(0);
            let inner_n = fb.param(1);
            let slot = fb.create_slot(8, 8);
            let ph = fb.create_block();
            outer_hdr = fb.create_block();
            let inner_hdr = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let p = fb.addr_of_slot(slot);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.store(p, z, 8);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (oi_phi, oi) = fb.phi(TypeId::I64, &[(ph, z)]);
            let cur = fb.load(p, TypeId::I64, 8);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (j_phi, j) = fb.phi(TypeId::I64, &[(outer_hdr, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(outer_hdr, cur)]);
            let next_acc = fb.add(acc, c1);
            let next_j = fb.add(j, c1);
            fb.add_phi_incoming(j_phi, inner_hdr, next_j);
            fb.add_phi_incoming(acc_phi, inner_hdr, next_acc);
            let inner_more = fb.icmp(ICmpPred::Ult, next_j, inner_n);
            fb.branch(inner_more, inner_hdr, outer_latch);

            fb.switch_to_block(outer_latch);
            fb.store(p, next_acc, 8);
            let next_oi = fb.add(oi, c1);
            fb.add_phi_incoming(oi_phi, outer_latch, next_oi);
            let outer_more = fb.icmp(ICmpPred::Ult, next_oi, outer_n);
            fb.branch(outer_more, outer_hdr, exit);

            fb.switch_to_block(exit);
            let res = fb.load(p, TypeId::I64, 8);
            fb.ret(&[res]);
            fb.finish();
        }

        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let snap = after.clone();
        LicmPass
            .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        crate::diff_check_module(
            &before,
            &after,
            fid,
            &[wz_ir::InterpValue::i64(4), wz_ir::InterpValue::i64(5)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();

        let f = after.defined_func(fid).unwrap();
        let hdr_loads = f
            .block_insts(outer_hdr)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(hdr_loads, 0, "outer loop cursor load must be promoted to SSA");
    }

    #[test]
    fn licm_hoists_preheader_proven_load_and_promotes_field_with_const_udiv() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "hoist_proven_and_const_div_promo",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let body;
        {
            let mut fb = mb.build_function(fid);
            let ro_ptr = fb.param(0);
            let n = fb.param(1);
            let slot = fb.create_slot(8, 8);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let sp = fb.addr_of_slot(slot);
            let init_ro = fb.load(ro_ptr, TypeId::I64, 8);
            fb.store(sp, init_ro, 8);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c10 = fb.const_int(TypeId::I64, 10);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let cur = fb.load(sp, TypeId::I64, 8);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            // Non-guaranteed body reloads `ro_ptr` (proven safe by dominating preheader load!)
            // and computes `UDiv(cur, 10)` (safe non-zero constant divisor!).
            let ro_v = fb.load(ro_ptr, TypeId::I64, 8);
            let q = fb.binop(Opcode::UDiv, InstFlags::NONE, cur, c10);
            let nxt = fb.add(q, ro_v);
            fb.store(sp, nxt, 8);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            let res = fb.load(sp, TypeId::I64, 8);
            fb.ret(&[res]);
            fb.finish();
        }
        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let snap = after.clone();
        LicmPass
            .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let body_mem = f
            .block_insts(body)
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(
            body_mem, 0,
            "body must have 0 loads/stores after hoisting preheader-proven load and promoting field across const UDiv"
        );
    }

    #[test]
    fn licm_rejects_hoisting_when_non_dominating_branch_calls_before_preheader() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let free_fn = mb.declare_extern(
            "maybe_free",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "diamond_free_before_loop",
            vec![TypeId::I1, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let body;
        {
            let mut fb = mb.build_function(fid);
            let do_free = fb.param(0);
            let p = fb.param(1);
            let n = fb.param(2);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let ph = fb.create_block();
            let hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            // `bb0` loads `*p`, then conditionally frees `p` in `bb1` before merging into `ph`.
            fb.switch_to_block(bb0);
            let _init = fb.load(p, TypeId::I64, 8);
            fb.branch(do_free, bb1, bb2);

            fb.switch_to_block(bb1);
            fb.call(free_fn, &[p], TypeId::VOID, None, None);
            fb.jump(ph);

            fb.switch_to_block(bb2);
            fb.jump(ph);

            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            // Non-guaranteed body load: if `n == 0` and `do_free == true`, hoisting `*p`
            // into `ph` would dereference freed memory!
            let v = fb.load(p, TypeId::I64, 8);
            let next_acc = fb.add(acc, v);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let snap = m.clone();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let body_loads = f
            .block_insts(body)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            body_loads, 1,
            "Load(p) must NOT be hoisted into preheader when non-dominating branch calls maybe_free(p)"
        );
    }

    #[test]
    fn licm_noalias_param_hoists_past_disjoint_call_and_blocks_if_escaped() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: unescaped NO_ALIAS param load hoists past call taking disjoint pointer.
        {
            let mut mb = ModuleBuilder::new(target);
            let sink_fn = mb.declare_extern(
                "mut_other",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );
            let fid = mb.declare_function(
                "hoist_noalias_disjoint_call",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (ph, hdr);
            {
                let mut fb = mb.build_function(fid);
                let p_ro = fb.param(0);
                let p_other = fb.param(1);
                let n = fb.param(2);
                fb.add_value_flags(p_ro, ValueFlags::NO_ALIAS);
                ph = fb.create_block();
                hdr = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let v = fb.load(p_ro, TypeId::I64, 8);
                fb.call(sink_fn, &[p_other], TypeId::VOID, None, None);
                let next_acc = fb.add(acc, v);
                let next_i = fb.add(i, one);
                let more = fb.icmp(ICmpPred::Ult, next_i, n);
                fb.add_phi_incoming(i_phi, hdr, next_i);
                fb.add_phi_incoming(acc_phi, hdr, next_acc);
                fb.branch(more, hdr, exit);

                fb.switch_to_block(exit);
                fb.ret(&[next_acc]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut analyses = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(ph)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "unescaped NO_ALIAS param load should hoist into preheader past disjoint call"
            );
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0
            );
        }

        // Negative: NO_ALIAS param stored into `p_other` escapes -> call may mutate `*p_ro`,
        // so LICM must NOT hoist the load out of the loop!
        {
            let mut mb = ModuleBuilder::new(target);
            let mut_indirect = mb.declare_function(
                "mut_via_stored_ptr",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(mut_indirect);
                let pp = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p = fb.load(pp, TypeId::PTR, 8);
                let cur = fb.load(p, TypeId::I64, 8);
                let one = fb.const_int(TypeId::I64, 1);
                let next = fb.add(cur, one);
                fb.store(p, next, 8);
                fb.ret(&[]);
                fb.finish();
            }
            let fid = mb.declare_function(
                "no_hoist_escaped_noalias",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let hdr;
            {
                let mut fb = mb.build_function(fid);
                let p_ro = fb.param(0);
                let p_other = fb.param(1);
                let n = fb.param(2);
                fb.add_value_flags(p_ro, ValueFlags::NO_ALIAS);
                let ph = fb.create_block();
                hdr = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                fb.store(p_other, p_ro, 8);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let v = fb.load(p_ro, TypeId::I64, 8);
                fb.call(mut_indirect, &[p_other], TypeId::VOID, None, None);
                let next_acc = fb.add(acc, v);
                let next_i = fb.add(i, one);
                let more = fb.icmp(ICmpPred::Ult, next_i, n);
                fb.add_phi_incoming(i_phi, hdr, next_i);
                fb.add_phi_incoming(acc_phi, hdr, next_acc);
                fb.branch(more, hdr, exit);

                fb.switch_to_block(exit);
                fb.ret(&[next_acc]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff = mod_cache.effects_arc(&m);
            let m_ro = m.clone();
            let mut fc = FunctionAnalysisCache::new();
            fc.set_module_effects(Some(eff));
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "escaped/stored NO_ALIAS param load must NOT hoist past mutating call"
            );
        }
    }

    #[test]
    fn licm_read_side_field_promotion_keeps_store_when_other_load_may_alias() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_skip_read_side_promote",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, body);
        {
            let mut fb = mb.build_function(fid);
            let idx_ptr = fb.param(0);
            let slice_ptr = fb.param(1);
            let len = fb.param(2);
            ph = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c32 = fb.const_int(TypeId::I8, 32);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let idx = fb.load(idx_ptr, TypeId::I64, 8);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(in_bounds, body, exit);

            fb.switch_to_block(body);
            let bp = fb.ptr_offset(slice_ptr, idx);
            let b = fb.load(bp, TypeId::I8, 1);
            let is_space = fb.icmp(ICmpPred::Eq, b, c32);
            let next = fb.add(idx, c1);
            fb.store(idx_ptr, next, 8);
            fb.branch(is_space, hdr, exit);

            fb.switch_to_block(exit);
            let out = fb.load(idx_ptr, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let before = mb.finish();
        let mut after = before.clone();
        let mut analyses = FunctionAnalysisCache::new();
        LicmPass
            .run(after.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "read-side promotion must hoist initial idx_ptr Load to preheader"
        );
        assert_eq!(
            f.block_insts(hdr)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "header idx_ptr Load must be replaced by loop-carried Phi"
        );
        assert_eq!(
            f.block_insts(body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                .count(),
            1,
            "Store(idx_ptr, next) must stay in place for aliasing loads"
        );

        let run_case = |m: &Module, buf: &[u8], init_idx: i64| -> i64 {
            let mut interp = wz_ir::Interpreter::new(m, wz_ir::InterpConfig::default());
            let ip = interp
                .memory_mut()
                .alloc_external(&init_idx.to_le_bytes(), 8, true);
            let sp = interp.memory_mut().alloc_external(buf, 1, false);
            let res = interp
                .run(
                    fid,
                    &[
                        wz_ir::InterpValue::Ptr(ip),
                        wz_ir::InterpValue::Ptr(sp),
                        wz_ir::InterpValue::i64(buf.len() as i64),
                    ],
                )
                .unwrap();
            match res.status {
                wz_ir::InterpStatus::Returned(vs) => match vs[0] {
                    wz_ir::InterpValue::Int { bits, .. } => bits as i64,
                    _ => panic!("expected int return"),
                },
                other => panic!("unexpected status: {other:?}"),
            }
        };
        assert_eq!(run_case(&before, b"   x", 0), run_case(&after, b"   x", 0));
        assert_eq!(run_case(&before, b"    ", 0), run_case(&after, b"    ", 0));
        assert_eq!(run_case(&before, b"a   ", 0), run_case(&after, b"a   ", 0));
    }

    #[test]
    fn licm_hoists_v128_rodata_and_offset_proven_load_across_readonly_call() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let ro_vec = mb.add_data("RO_V128", 16, DataSection::Rodata, vec![0x20u8; 16]);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "hoist_neon_and_self_load",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, body);
        {
            let mut fb = mb.build_function(fid);
            let self_ptr = fb.param(0);
            let hay_ptr = fb.param(1);
            let n = fb.param(2);
            ph = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            // Load [self + 16] before the loop via one PtrOffset ValueId, then invoke
            // readonly `memcmp` before entering the loop.
            let pre_off = fb.ptr_offset(self_ptr, c16);
            let _pre_v = fb.load(pre_off, TypeId::V128_I8, 16);
            let _cmp0 = fb.call(memcmp_fn, &[self_ptr, hay_ptr, one], TypeId::I32, None, None);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            // Distinct PtrOffset ValueId targeting the same [self + 16] address.
            let body_off = fb.ptr_offset(self_ptr, c16);
            let _v_self = fb.load(body_off, TypeId::V128_I8, 16);
            // Immutable V128 .rodata constant load inside unrotated loop body.
            let ro_ptr = fb.addr_of_data(ro_vec);
            let _v_ro = fb.load(ro_ptr, TypeId::V128_I8, 16);
            // Readonly memcmp inside the loop body.
            let cmpr = fb
                .call(memcmp_fn, &[self_ptr, hay_ptr, one], TypeId::I32, None, None)
                .unwrap();
            let cmp64 = fb.cast(Opcode::ZExt, cmpr, TypeId::I64);
            let next_acc = fb.add(acc, cmp64);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut mod_cache = crate::pipeline::AnalysisCache::new();
        let eff = mod_cache.effects_arc(&m);
        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        fc.set_module_effects(Some(eff));
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "both V128 .rodata and offset-proven V128 self loads must hoist out of unrotated loop"
        );
        assert_eq!(
            f.block_insts(ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            3,
            "preheader must hold original pre_v plus both hoisted V128 loads"
        );
    }

    #[test]
    fn licm_rejects_misaligned_rodata_speculative_hoist() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let ro_vec = mb.add_data("ro_aligned_32", 16, DataSection::Rodata, vec![0xABu8; 32]);
        let fid = mb.declare_function(
            "f",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, body);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            ph = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            // Offset 1 with align=16 on a 16-byte aligned 32-byte .rodata global
            // is misaligned and must NOT be speculatively hoisted into `ph`.
            let ro_ptr = fb.addr_of_data(ro_vec);
            let mis_ptr = fb.ptr_offset(ro_ptr, one);
            let _v_mis = fb.load(mis_ptr, TypeId::V128_I8, 16);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
        }
        let mut m = mb.finish();
        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "misaligned .rodata load must stay in loop body and not hoist speculatively"
        );
        assert_eq!(
            f.block_insts(ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "preheader must not receive a misaligned speculative .rodata load"
        );
    }

    #[test]
    fn licm_forgets_guarded_facts_of_a_speculatively_hoisted_load() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let table = mb.add_data("guarded_table", 16, DataSection::Rodata, vec![0u8; 16]);
        let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let (ph, small, pointer);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let eight = fb.const_int(TypeId::I64, 8);
            let base = fb.addr_of_data(table);
            let second = fb.ptr_offset(base, eight);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            small = fb.load(base, TypeId::I64, 8);
            pointer = fb.load(second, TypeId::PTR, 8);
            fb.add_value_flags(pointer, ValueFlags::NON_NULL);
            let step = fb.add(i, one);
            let next_i = fb.add(step, small);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid)
            .unwrap()
            .value_ranges
            .push((small, wz_ir::ValueRange { lo: 1, hi: 4 }));
        let before = m.clone();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&before), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let hoisted = f
            .block_insts(ph)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(hoisted, 2, "both loads of the constant table move in front of the loop");
        assert!(f.value_ranges.iter().all(|&(value, _)| value != small));
        assert!(!f.values[pointer.index()].flags.contains(ValueFlags::NON_NULL));
    }

    #[test]
    fn licm_hoists_in_bounds_aligned_param_deref_load_without_invalidating_call() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "deref_hoist_ok",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, body);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            fb.set_param_deref(0, 48, 16);
            ph = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let off_p = fb.ptr_offset(p, c16);
            let _v = fb.load(off_p, TypeId::V128_I8, 16);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
        }
        let mut m = mb.finish();
        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "in-bounds aligned param_deref V128 load must hoist out of unrotated loop"
        );
        assert_eq!(
            f.block_insts(ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "preheader must receive the hoisted param_deref V128 load"
        );
    }

    #[test]
    fn licm_rejects_param_deref_oob_misaligned_and_intervening_call() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let build_case = |offset: u64, align: u32, barrier: u8| -> (Module, wz_ir::FuncId, BlockId, BlockId) {
            let mut mb = ModuleBuilder::new(target);
            let clobber = mb.declare_extern(
                "non_readonly_clobber",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );
            let fid = mb.declare_function(
                "deref_reject",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (entry, ph, body);
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let n = fb.param(1);
                fb.set_param_deref(0, 48, 16);
                entry = fb.create_block();
                ph = fb.create_block();
                let hdr = fb.create_block();
                body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let off = fb.const_int(TypeId::I64, u128::from(offset));
                if barrier == 1 {
                    let _ = fb.call(clobber, &[p], TypeId::VOID, None, None);
                } else if barrier == 2 {
                    let handoff = fb.create_slot(8, 8);
                    let hp = fb.addr_of_slot(handoff);
                    fb.atomic_store(hp, zero, 8, wz_ir::AtomicOrder::Release);
                }
                fb.jump(ph);

                fb.switch_to_block(ph);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more, body, exit);

                fb.switch_to_block(body);
                let off_p = fb.ptr_offset(p, off);
                let _v = fb.load(off_p, TypeId::V128_I8, align);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(i_phi, body, next_i);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[i]);
                fb.finish();
            }
            let _ = entry;
            (mb.finish(), fid, ph, body)
        };

        for (label, offset, align, barrier) in [
            ("out-of-bounds", 40, 16, 0u8),
            ("misaligned", 1, 16, 0u8),
            ("intervening non-readonly call", 16, 16, 1u8),
            ("intervening atomic release store", 16, 16, 2u8),
        ] {
            let (mut m, fid, ph, body) = build_case(offset, align, barrier);
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff = mod_cache.effects_arc(&m);
            let m_ro = m.clone();
            let mut fc = FunctionAnalysisCache::new();
            fc.set_module_effects(Some(eff));
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(body)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "{label} must block speculative param_deref hoist"
            );
            assert_eq!(
                f.block_insts(ph)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0,
                "{label} must not hoist load into preheader"
            );
        }
    }

    #[test]
    fn licm_field_promote_readonly_and_param_write_end_parity() {
        let target = TargetSpec::host();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive 1: read-only struct field hoisted out of a loop containing a `readonly` call.
        {
            let mut mb = ModuleBuilder::new(target);
            let ro_read = mb.declare_function(
                "ro_read_base",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(ro_read);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let v = fb.load(p, TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(ro_read)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "ro_field_with_ro_call",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (ph, body);
            {
                let mut fb = mb.build_function(fid);
                let base = fb.param(0);
                let n = fb.param(1);
                fb.add_value_flags(base, ValueFlags::NO_ALIAS);
                ph = fb.create_block();
                let hdr = fb.create_block();
                body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let field_p = fb.ptr_offset(base, c8);
                let _pre = fb.load(field_p, TypeId::I64, 8);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more, body, exit);

                fb.switch_to_block(body);
                let fv = fb.load(field_p, TypeId::I64, 8);
                let rv = fb
                    .call(ro_read, &[base], TypeId::I64, None, None)
                    .unwrap();
                let s0 = fb.add(acc, fv);
                let next_acc = fb.add(s0, rv);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(i_phi, body, next_i);
                fb.add_phi_incoming(acc_phi, body, next_acc);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff = mod_cache.effects_arc(&m);
            let m_ro = m.clone();
            let mut fc = FunctionAnalysisCache::new();
            fc.set_module_effects(Some(eff));
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(body)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0,
                "read-only field load must hoist out of loop containing readonly call"
            );
            assert_eq!(
                f.block_insts(ph)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                2,
                "preheader must receive the hoisted read-only field load"
            );
        }

        // Positive 2: read-write field at `[base + 8]` promotes its `Load` via `read_only_fallback`
        // across a `param_write_end` call that only writes `[base + 0, base + 8)`, keeping `Store`.
        {
            let mut mb = ModuleBuilder::new(target);
            let write_lo = mb.declare_function(
                "write_lo_only",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(write_lo);
                let p = fb.param(0);
                let v = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                fb.store(p, v, 8);
                let c8 = fb.const_int(TypeId::I64, 8);
                let hi_p = fb.ptr_offset(p, c8);
                let hi = fb.load(hi_p, TypeId::I64, 8);
                fb.ret(&[hi]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(write_lo)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "rw_field_disjoint_param_write_end",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (ph, hdr, body);
            {
                let mut fb = mb.build_function(fid);
                let base = fb.param(0);
                let n = fb.param(1);
                fb.add_value_flags(base, ValueFlags::NO_ALIAS);
                ph = fb.create_block();
                hdr = fb.create_block();
                body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let hi_p = fb.ptr_offset(base, c8);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let cur = fb.load(hi_p, TypeId::I64, 8);
                let more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more, body, exit);

                fb.switch_to_block(body);
                let next_cur = fb.add(cur, one);
                fb.store(hi_p, next_cur, 8);
                let seen = fb
                    .call(write_lo, &[base, i], TypeId::I64, None, None)
                    .unwrap();
                let next_acc = fb.add(acc, seen);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(i_phi, body, next_i);
                fb.add_phi_incoming(acc_phi, body, next_acc);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff = mod_cache.effects_arc(&after);
            let m_ro = after.clone();
            let mut fc = FunctionAnalysisCache::new();
            fc.set_module_effects(Some(eff));
            LicmPass
                .run(
                    after.defined_func_mut(fid).unwrap(),
                    Some(&m_ro),
                    &cfg,
                    &mut fc,
                )
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(ph)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "disjoint param_write_end call must allow read-side field promotion"
            );
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0,
                "header load must be promoted to a loop-carried phi"
            );
            assert_eq!(
                f.block_insts(body)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                1,
                "store must stay in place so write_lo observes updated [base + 8]"
            );

            for m in [&before, &after] {
                let mut interp = wz_ir::Interpreter::new(m, wz_ir::InterpConfig::default());
                let mut init = [0u8; 16];
                init[8..16].copy_from_slice(&10i64.to_le_bytes());
                let bp = interp.memory_mut().alloc_external(&init, 8, true);
                let res = interp
                    .run(fid, &[wz_ir::InterpValue::Ptr(bp), wz_ir::InterpValue::i64(4)])
                    .unwrap();
                // Iterations see 11, 12, 13, 14 -> sum = 50.
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(50)])
                );
            }
        }

        // Negative (CRITICAL SOUNDNESS): read-write field (`has_store == true`) MUST NOT drop or
        // defer its `Store` past a `readonly` call receiving the same base pointer.
        {
            let mut mb = ModuleBuilder::new(target);
            let ro_read_hi = mb.declare_function(
                "ro_read_hi",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(ro_read_hi);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let hi_p = fb.ptr_offset(p, c8);
                let v = fb.load(hi_p, TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(ro_read_hi)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "rw_field_with_ro_reader_same_base",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let body;
            {
                let mut fb = mb.build_function(fid);
                let base = fb.param(0);
                let n = fb.param(1);
                fb.add_value_flags(base, ValueFlags::NO_ALIAS);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let hi_p = fb.ptr_offset(base, c8);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let cur = fb.load(hi_p, TypeId::I64, 8);
                let more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more, body, exit);

                fb.switch_to_block(body);
                let next_cur = fb.add(cur, one);
                fb.store(hi_p, next_cur, 8);
                let seen = fb
                    .call(ro_read_hi, &[base], TypeId::I64, None, None)
                    .unwrap();
                let next_acc = fb.add(acc, seen);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(i_phi, body, next_i);
                fb.add_phi_incoming(acc_phi, body, next_acc);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let mut mod_cache = crate::pipeline::AnalysisCache::new();
            let eff = mod_cache.effects_arc(&after);
            let m_ro = after.clone();
            let mut fc = FunctionAnalysisCache::new();
            fc.set_module_effects(Some(eff));
            LicmPass
                .run(
                    after.defined_func_mut(fid).unwrap(),
                    Some(&m_ro),
                    &cfg,
                    &mut fc,
                )
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(body)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count(),
                1,
                "store must NOT be eliminated or deferred past readonly call reading same base"
            );

            for m in [&before, &after] {
                let mut interp = wz_ir::Interpreter::new(m, wz_ir::InterpConfig::default());
                let mut init = [0u8; 16];
                init[8..16].copy_from_slice(&5i64.to_le_bytes());
                let bp = interp.memory_mut().alloc_external(&init, 8, true);
                let res = interp
                    .run(fid, &[wz_ir::InterpValue::Ptr(bp), wz_ir::InterpValue::i64(4)])
                    .unwrap();
                // Iterations see 6, 7, 8, 9 -> sum = 30.
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(30)])
                );
            }
        }
    }

    #[test]
    fn licm_hoists_chained_invariant_loads_and_rodata_past_unrelated_lifetime_markers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_id = mb.add_data(
            "DFA_MASK",
            8,
            wz_ir::DataSection::Rodata,
            42i64.to_le_bytes().to_vec(),
        );
        let side_effect = mb.declare_extern(
            "side_effect_fn",
            wz_ir::Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
        );
        // 1. Positive: header loads `x10 = [p]`, `x11 = [x10 + 0x1b0]`, `x12 = [p + 8]` across
        //    `LifetimeStart/End` of an unrelated `NoEscape` scratch slot.
        let fid_chain = mb.declare_function(
            "hoist_chained_past_lifetime",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph_c, hdr_c, body_c);
        {
            let mut fb = mb.build_function(fid_chain);
            let p = fb.param(0);
            let n = fb.param(1);
            let tmp_slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            ph_c = fb.create_block();
            hdr_c = fb.create_block();
            body_c = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1b0 = fb.const_int(TypeId::I64, 0x1b0);
            let has_trip = fb.icmp(ICmpPred::Ugt, n, zero);
            fb.branch(has_trip, ph_c, exit);

            fb.switch_to_block(ph_c);
            fb.jump(hdr_c);

            fb.switch_to_block(hdr_c);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph_c, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph_c, zero)]);
            let x10 = fb.load(p, TypeId::PTR, 8);
            let p1b0 = fb.ptr_offset(x10, c1b0);
            let x11 = fb.load(p1b0, TypeId::I64, 8);
            let p8 = fb.ptr_offset(p, c8);
            let x12 = fb.load(p8, TypeId::I64, 8);
            let sum_inv = fb.add(x11, x12);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body_c, exit);

            fb.switch_to_block(body_c);
            fb.lifetime_start(tmp_slot);
            let tp = fb.addr_of_slot(tmp_slot);
            fb.store(tp, sum_inv, 8);
            let tv = fb.load(tp, TypeId::I64, 8);
            fb.lifetime_end(tmp_slot);
            let next_acc = fb.add(acc, tv);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body_c, next_i);
            fb.add_phi_incoming(acc_phi, body_c, next_acc);
            fb.jump(hdr_c);

            fb.switch_to_block(exit);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, zero), (hdr_c, acc)]);
            fb.ret(&[res]);
            fb.finish();
        }

        // 2. Positive: immutable `.rodata` load hoists past a non-readonly call.
        let fid_ro = mb.declare_function(
            "hoist_rodata_past_call",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph_r, hdr_r);
        {
            let mut fb = mb.build_function(fid_ro);
            let n = fb.param(0);
            let entry = fb.create_block();
            ph_r = fb.create_block();
            hdr_r = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let ro_p = fb.addr_of_data(ro_id);
            fb.jump(ph_r);

            fb.switch_to_block(ph_r);
            fb.jump(hdr_r);

            fb.switch_to_block(hdr_r);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph_r, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph_r, zero)]);
            let ro_v = fb.load(ro_p, TypeId::I64, 8);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            fb.call(side_effect, &[ro_v], TypeId::VOID, None, None);
            let next_acc = fb.add(acc, ro_v);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr_r);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        // 3. Negative: Load from loaded ptr past `LifetimeStart(esc_slot)` where `esc_slot`
        //    is `GlobalEscape` must NOT hoist.
        let fid_neg = mb.declare_function(
            "no_hoist_past_escaped_lifetime",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph_n, hdr_n);
        {
            let mut fb = mb.build_function(fid_neg);
            let p = fb.param(0);
            let n = fb.param(1);
            let esc_slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            ph_n = fb.create_block();
            hdr_n = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let ep = fb.addr_of_slot(esc_slot);
            // Escape `esc_slot` via `PtrToInt` into `side_effect_fn`.
            let ep_int = fb.cast(Opcode::PtrToInt, ep, TypeId::I64);
            fb.call(side_effect, &[ep_int], TypeId::VOID, None, None);
            fb.jump(ph_n);

            fb.switch_to_block(ph_n);
            fb.jump(hdr_n);

            fb.switch_to_block(hdr_n);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph_n, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph_n, zero)]);
            let x10 = fb.load(p, TypeId::PTR, 8);
            let loaded = fb.load(x10, TypeId::I64, 8);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            fb.lifetime_start(esc_slot);
            fb.lifetime_end(esc_slot);
            let next_acc = fb.add(acc, loaded);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr_n);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let snap = module.clone();
        for fid in [fid_chain, fid_ro, fid_neg] {
            let mut fc = FunctionAnalysisCache::new();
            LicmPass
                .run(module.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut fc)
                .unwrap();
        }
        wz_ir::verify_module(&module).unwrap();

        let fc_fn = module.defined_func(fid_chain).unwrap();
        assert_eq!(
            fc_fn
                .block_insts(ph_c)
                .filter(|&iid| fc_fn.insts[iid.index()].op == Opcode::Load)
                .count(),
            3,
            "x10, x11=[x10+0x1b0], and x12=[p+8] must all hoist past unrelated NoEscape lifetime markers"
        );
        assert_eq!(
            fc_fn
                .block_insts(hdr_c)
                .filter(|&iid| fc_fn.insts[iid.index()].op == Opcode::Load)
                .count(),
            0
        );
        assert_eq!(
            fc_fn
                .block_insts(body_c)
                .filter(|&iid| fc_fn.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );

        let fr_fn = module.defined_func(fid_ro).unwrap();
        assert_eq!(
            fr_fn
                .block_insts(ph_r)
                .filter(|&iid| fr_fn.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "immutable .rodata load must hoist past non-readonly call"
        );
        assert_eq!(
            fr_fn
                .block_insts(hdr_r)
                .filter(|&iid| fr_fn.insts[iid.index()].op == Opcode::Load)
                .count(),
            0
        );

        let fn_neg = module.defined_func(fid_neg).unwrap();
        assert_eq!(
            fn_neg
                .block_insts(ph_n)
                .filter(|&iid| fn_neg.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "param load x10 may hoist, but load from loaded ptr x10 must NOT hoist past GlobalEscape slot lifetime marker"
        );
        assert_eq!(
            fn_neg
                .block_insts(hdr_n)
                .filter(|&iid| fn_neg.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
    }

    #[test]
    fn licm_hoists_memcpy_initialized_v128_slot_load_past_preheader_call() {
        let target = TargetSpec::host();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        cfg.allow_uninit_memcpy_scalarize = true;
        let mut mb = ModuleBuilder::new(target);
        let clobber = mb.declare_extern(
            "non_readonly_fn",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "hoist_v128_slot_after_call",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, body);
        {
            let mut fb = mb.build_function(fid);
            let src = fb.param(0);
            let n = fb.param(1);
            let entry = fb.create_block();
            ph = fb.create_block();
            let hdr = fb.create_block();
            body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let slot = fb.create_slot(16, 16);
            let slot_p = fb.addr_of_slot(slot);
            let c16 = fb.const_int(TypeId::I64, 16);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.memcpy(slot_p, src, c16, 16, false);
            // Non-readonly call between memcpy and preheader cannot free a local stack slot.
            fb.call(clobber, &[], TypeId::VOID, None, None);
            fb.jump(ph);

            fb.switch_to_block(ph);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let _v = fb.load(slot_p, TypeId::V128_I8, 16);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[i]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut mod_cache = crate::pipeline::AnalysisCache::new();
        let eff = mod_cache.effects_arc(&m);
        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        fc.set_module_effects(Some(eff));
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "V128 load from memcpy-initialized local slot must hoist into preheader past call"
        );
        assert_eq!(
            f.block_insts(body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0
        );
    }

    #[test]
    fn promote_loop_field_across_guarded_array_store_uncsed_ptroffset_and_readonly_call() {
        use wz_ir::{InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, TrapCode};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut mb = ModuleBuilder::new(TargetSpec::host());

        // `readonly + nounwind + willreturn` helper (models a `NoAlias` board query).
        let helper_fid = mb.declare_function(
            "readonly_willreturn_helper",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_fid);
            let board = fb.param(0);
            let sq = fb.param(1);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let v = fb.load(board, TypeId::I64, 8);
            let res = fb.add(v, sq);
            fb.ret(&[res]);
            fb.finish();
        }

        // Loop pushing `n` moves into `MoveList { moves: [u16; 256], len: usize }` (`len` at +512)
        // with:
        // - THREE un-CSE'd `ptr_offset %list, 512` instructions,
        // - Guarded store `list.moves[len] = mv` (`icmp.ult len, 256`),
        // - Disjoint local slot `lifetime_start`/`lifetime_end`,
        // - `readonly + nounwind + !willreturn` `NoAlias` call `helper(board, i)`.
        let gen_fid = mb.declare_function(
            "push_moves_loop",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, hdr, check_bb, push_bb);
        {
            let mut fb = mb.build_function(gen_fid);
            let board = fb.param(0);
            let list = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            ph = fb.create_block();
            hdr = fb.create_block();
            check_bb = fb.create_block();
            push_bb = fb.create_block();
            let cold_oob = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let tmp_slot = fb.create_slot(2, 2);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c256 = fb.const_int(TypeId::I64, 256);
            let c512 = fb.const_int(TypeId::I64, 512);
            fb.jump(ph);

            fb.switch_to_block(ph);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let done = fb.icmp(ICmpPred::Eq, i, n);
            fb.branch(done, exit, check_bb);

            fb.switch_to_block(check_bb);
            fb.lifetime_start(tmp_slot);
            let hval = fb
                .call(helper_fid, &[board, i], TypeId::I64, None, None)
                .unwrap();
            let mv = fb.cast(Opcode::Trunc, hval, TypeId::I16);
            let p_len_1 = fb.ptr_offset(list, c512);
            let len_v = fb.load(p_len_1, TypeId::I64, 8);
            let in_cap = fb.icmp(ICmpPred::Ult, len_v, c256);
            fb.branch(in_cap, push_bb, cold_oob);

            fb.switch_to_block(push_bb);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, len_v, c1);
            let elem_ptr = fb.ptr_offset(list, off);
            fb.store(elem_ptr, mv, 2);
            // Un-CSE'd second and third `ptr_offset(list, 512)`!
            let p_len_2 = fb.ptr_offset(list, c512);
            let p_len_3 = fb.ptr_offset(list, c512);
            let len_v2 = fb.load(p_len_3, TypeId::I64, 8);
            let next_len = fb.add(len_v2, c1);
            fb.store(p_len_2, next_len, 8);
            fb.lifetime_end(tmp_slot);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, push_bb, next_i);
            fb.jump(hdr);

            fb.switch_to_block(cold_oob);
            fb.trap(TrapCode::BoundsCheck);

            fb.switch_to_block(exit);
            let p_len_exit = fb.ptr_offset(list, c512);
            let final_len = fb.load(p_len_exit, TypeId::I64, 8);
            fb.ret(&[final_len]);
            fb.finish();
        }

        // Driver function to test exact interpreter parity before & after LICM.
        let driver_fid = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver_fid);
            let n = fb.param(0);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let board_slot = fb.create_slot(8, 8);
            let list_slot = fb.create_slot(520, 8);
            let board_p = fb.addr_of_slot(board_slot);
            let list_p = fb.addr_of_slot(list_slot);
            let c10 = fb.const_int(TypeId::I64, 10);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c512 = fb.const_int(TypeId::I64, 512);
            fb.store(board_p, c10, 8);
            let len_p = fb.ptr_offset(list_p, c512);
            fb.store(len_p, c0, 8);
            let res_len = fb
                .call(gen_fid, &[board_p, list_p, n], TypeId::I64, None, None)
                .unwrap();
            // Also read back moves[2] to verify array writes stayed exact.
            let c4 = fb.const_int(TypeId::I64, 4);
            let m2_p = fb.ptr_offset(list_p, c4);
            let m2 = fb.load(m2_p, TypeId::I16, 2);
            let m2_64 = fb.cast(Opcode::ZExt, m2, TypeId::I64);
            let c1000 = fb.const_int(TypeId::I64, 1000);
            let shifted = fb.mul(res_len, c1000);
            let combined = fb.add(shifted, m2_64);
            fb.ret(&[combined]);
            fb.finish();
        }

        let mut m = mb.finish();
        {
            let gf = m.defined_func_mut(gen_fid).unwrap();
            let p0 = gf.params[0];
            let p1 = gf.params[1];
            gf.values[p0.index()].flags = ValueFlags(gf.values[p0.index()].flags.raw() | ValueFlags::NO_ALIAS.raw());
            gf.values[p1.index()].flags = ValueFlags(gf.values[p1.index()].flags.raw() | ValueFlags::NO_ALIAS.raw());
            gf.param_deref.push((1, 520, 8));
        }
        wz_ir::verify_module(&m).unwrap();

        let mut interp_before = Interpreter::new(&m, InterpConfig::default());
        let before = interp_before
            .run(driver_fid, &[InterpValue::i64(5)])
            .unwrap();

        let mut mod_cache = crate::pipeline::AnalysisCache::new();
        let eff = mod_cache.effects_arc(&m);
        assert!(eff[&helper_fid].readonly);
        assert!(eff[&helper_fid].nounwind);
        assert!(eff[&helper_fid].willreturn);

        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        fc.set_module_effects(Some(eff));
        LicmPass
            .run(m.defined_func_mut(gen_fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        // Verify `list.len` was promoted out of the loop!
        let gf = m.defined_func(gen_fid).unwrap();
        assert_eq!(
            gf.block_insts(ph)
                .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
                .count(),
            1,
            "initial Load(list.len) must be hoisted into preheader"
        );
        let loop_loads = gf
            .block_insts(check_bb)
            .chain(gf.block_insts(push_bb))
            .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            loop_loads, 0,
            "all in-loop Loads of list.len (across un-CSE'd PtrOffsets) must be eliminated"
        );
        let loop_stores = gf
            .block_insts(check_bb)
            .chain(gf.block_insts(push_bb))
            .filter(|&iid| gf.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            loop_stores, 1,
            "only the array element Store(list.moves[len]) should remain inside the loop"
        );

        let mut interp_after = Interpreter::new(&m, InterpConfig::default());
        let after = interp_after
            .run(driver_fid, &[InterpValue::i64(5)])
            .unwrap();
        assert_eq!(
            before.status, after.status,
            "interpreter output must match identically"
        );
        assert_eq!(
            after.status,
            InterpStatus::Returned(vec![InterpValue::i64(5012)])
        );
    }

    #[test]
    fn promote_loop_field_read_side_across_readonly_non_willreturn_call() {
        use wz_ir::{InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, TrapCode};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut mb = ModuleBuilder::new(TargetSpec::host());

        // `readonly + nounwind + !willreturn` helper (cold trap path, like `attackers_to`).
        let helper_fid = mb.declare_function(
            "readonly_helper_cold_trap",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_fid);
            let board = fb.param(0);
            let sq = fb.param(1);
            let entry = fb.create_block();
            let ok_bb = fb.create_block();
            let trap_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c64 = fb.const_int(TypeId::I64, 64);
            let in_bounds = fb.icmp(ICmpPred::Ult, sq, c64);
            fb.branch(in_bounds, ok_bb, trap_bb);

            fb.switch_to_block(ok_bb);
            let v = fb.load(board, TypeId::I64, 8);
            let res = fb.add(v, sq);
            fb.ret(&[res]);

            fb.switch_to_block(trap_bb);
            fb.trap(TrapCode::BoundsCheck);
            fb.finish();
        }

        let gen_fid = mb.declare_function(
            "push_moves_with_trap_helper",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, check_bb, push_bb);
        {
            let mut fb = mb.build_function(gen_fid);
            let board = fb.param(0);
            let list = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            ph = fb.create_block();
            let hdr = fb.create_block();
            check_bb = fb.create_block();
            push_bb = fb.create_block();
            let cold_oob = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c256 = fb.const_int(TypeId::I64, 256);
            let c512 = fb.const_int(TypeId::I64, 512);
            fb.jump(ph);

            fb.switch_to_block(ph);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let done = fb.icmp(ICmpPred::Eq, i, n);
            fb.branch(done, exit, check_bb);

            fb.switch_to_block(check_bb);
            let hval = fb
                .call(helper_fid, &[board, i], TypeId::I64, None, None)
                .unwrap();
            let mv = fb.cast(Opcode::Trunc, hval, TypeId::I16);
            let p_len_1 = fb.ptr_offset(list, c512);
            let len_v = fb.load(p_len_1, TypeId::I64, 8);
            let in_cap = fb.icmp(ICmpPred::Ult, len_v, c256);
            fb.branch(in_cap, push_bb, cold_oob);

            fb.switch_to_block(push_bb);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, len_v, c1);
            let elem_ptr = fb.ptr_offset(list, off);
            fb.store(elem_ptr, mv, 2);
            let p_len_2 = fb.ptr_offset(list, c512);
            let len_v2 = fb.load(p_len_2, TypeId::I64, 8);
            let next_len = fb.add(len_v2, c1);
            fb.store(p_len_2, next_len, 8);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, push_bb, next_i);
            fb.jump(hdr);

            fb.switch_to_block(cold_oob);
            fb.trap(TrapCode::BoundsCheck);

            fb.switch_to_block(exit);
            let p_len_exit = fb.ptr_offset(list, c512);
            let final_len = fb.load(p_len_exit, TypeId::I64, 8);
            fb.ret(&[final_len]);
            fb.finish();
        }

        let driver_fid = mb.declare_function(
            "driver_trap_helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver_fid);
            let n = fb.param(0);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let board_slot = fb.create_slot(8, 8);
            let list_slot = fb.create_slot(520, 8);
            let board_p = fb.addr_of_slot(board_slot);
            let list_p = fb.addr_of_slot(list_slot);
            let c10 = fb.const_int(TypeId::I64, 10);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c512 = fb.const_int(TypeId::I64, 512);
            fb.store(board_p, c10, 8);
            let len_p = fb.ptr_offset(list_p, c512);
            fb.store(len_p, c0, 8);
            let res_len = fb
                .call(gen_fid, &[board_p, list_p, n], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[res_len]);
            fb.finish();
        }

        let mut m = mb.finish();
        {
            let gf = m.defined_func_mut(gen_fid).unwrap();
            let p0 = gf.params[0];
            let p1 = gf.params[1];
            gf.values[p0.index()].flags =
                ValueFlags(gf.values[p0.index()].flags.raw() | ValueFlags::NO_ALIAS.raw());
            gf.values[p1.index()].flags =
                ValueFlags(gf.values[p1.index()].flags.raw() | ValueFlags::NO_ALIAS.raw());
            gf.param_deref.push((1, 520, 8));
        }
        wz_ir::verify_module(&m).unwrap();

        let mut interp_before = Interpreter::new(&m, InterpConfig::default());
        let before = interp_before
            .run(driver_fid, &[InterpValue::i64(4)])
            .unwrap();

        let mut mod_cache = crate::pipeline::AnalysisCache::new();
        let eff = mod_cache.effects_arc(&m);
        assert!(eff[&helper_fid].readonly);
        assert!(eff[&helper_fid].nounwind);
        assert!(!eff[&helper_fid].willreturn);

        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        fc.set_module_effects(Some(eff));
        LicmPass
            .run(m.defined_func_mut(gen_fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        // Read-side promotion must eliminate ALL in-loop `Load(list.len)` instructions while
        // keeping `Store(list.len)` in place before the `!willreturn` call!
        let gf = m.defined_func(gen_fid).unwrap();
        assert_eq!(
            gf.block_insts(ph)
                .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
        let loop_loads = gf
            .block_insts(check_bb)
            .chain(gf.block_insts(push_bb))
            .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            loop_loads, 0,
            "all in-loop Loads of list.len must be eliminated via read-side promotion"
        );
        let loop_stores = gf
            .block_insts(check_bb)
            .chain(gf.block_insts(push_bb))
            .filter(|&iid| gf.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            loop_stores, 2,
            "Store(list.len) must stay in place before !willreturn call (read_only_fallback)"
        );

        let mut interp_after = Interpreter::new(&m, InterpConfig::default());
        let after = interp_after
            .run(driver_fid, &[InterpValue::i64(4)])
            .unwrap();
        assert_eq!(before.status, after.status);
        assert_eq!(
            after.status,
            InterpStatus::Returned(vec![InterpValue::i64(4)])
        );
    }

    #[test]
    fn licm_splits_unique_branch_preheader_for_invariant_sub_and_readonly_asm() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "split_branch_ph_sub",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let end = fb.param(0);
            let start = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let c64 = fb.const_int(TypeId::I64, 64);
            let enter = fb.icmp(ICmpPred::Uge, end, c64);
            fb.branch(enter, bb_hdr, bb_exit);

            fb.switch_to_block(bb_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, start)]);
            let limit = fb.sub(end, c64);
            let ro_asm = wz_ir::AsmData {
                template: "nop".to_string(),
                operands: vec![],
                clobbers: vec![],
                options: wz_ir::AsmOptions {
                    readonly: true,
                    ..wz_ir::AsmOptions::default()
                },
            };
            let _ = fb.inline_asm(ro_asm, TypeId::VOID);
            let next_i = fb.add(i, c64);
            let cont = fb.icmp(ICmpPred::Ult, next_i, limit);
            fb.add_phi_incoming(i_phi, bb_hdr, next_i);
            fb.branch(cont, bb_hdr, bb_exit);

            fb.switch_to_block(bb_exit);
            let (_, res) = fb.phi(TypeId::I64, &[(bb0, start), (bb_hdr, next_i)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(bb_hdr)
                .any(|iid| f.insts[iid.index()].op == Opcode::Sub),
            "invariant Sub(end, 64) must hoist out of loop via split branch preheader"
        );
        // `wz_ir::Interpreter` returns `Err(UnsupportedInlineAsm)` on `InlineAsm`, so
        // assert directly on the materialized split preheader block.
        let split_ph = (0..f.blocks.len())
            .map(BlockId::from_usize)
            .find(|&bb| {
                bb != bb_hdr
                    && bb != bb_exit
                    && bb != BlockId::new(0)
                    && f.block_insts(bb)
                        .any(|iid| f.insts[iid.index()].op == Opcode::Sub)
            });
        assert!(
            split_ph.is_some(),
            "hoisted Sub(end, 64) must reside in a newly materialized split preheader block"
        );
    }

    #[test]
    fn promote_loop_field_rejects_overlapping_ule_256_guard() {
        use wz_ir::{ModuleBuilder, TrapCode};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let gen_fid = mb.declare_function(
            "push_moves_ule_overlap",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, check_bb, push_bb);
        {
            let mut fb = mb.build_function(gen_fid);
            let list = fb.param(0);
            let n = fb.param(1);
            let entry = fb.create_block();
            ph = fb.create_block();
            let hdr = fb.create_block();
            check_bb = fb.create_block();
            push_bb = fb.create_block();
            let cold_oob = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c256 = fb.const_int(TypeId::I64, 256);
            let c512 = fb.const_int(TypeId::I64, 512);
            let mv = fb.const_int(TypeId::I16, 42);
            fb.jump(ph);

            fb.switch_to_block(ph);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let done = fb.icmp(ICmpPred::Eq, i, n);
            fb.branch(done, exit, check_bb);

            fb.switch_to_block(check_bb);
            let p_len = fb.ptr_offset(list, c512);
            let len_v = fb.load(p_len, TypeId::I64, 8);
            // Off-by-one `ule 256` permits `len_v == 256` -> `256 * 2 == 512` (overlaps `list.len`!).
            let in_cap = fb.icmp(ICmpPred::Ule, len_v, c256);
            fb.branch(in_cap, push_bb, cold_oob);

            fb.switch_to_block(push_bb);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, len_v, c1);
            let elem_ptr = fb.ptr_offset(list, off);
            fb.store(elem_ptr, mv, 2);
            let next_len = fb.add(len_v, c1);
            fb.store(p_len, next_len, 8);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(i_phi, push_bb, next_i);
            fb.jump(hdr);

            fb.switch_to_block(cold_oob);
            fb.trap(TrapCode::BoundsCheck);

            fb.switch_to_block(exit);
            fb.ret(&[c0]);
            fb.finish();
        }

        let mut m = mb.finish();
        {
            let gf = m.defined_func_mut(gen_fid).unwrap();
            let p0 = gf.params[0];
            gf.values[p0.index()].flags = ValueFlags(gf.values[p0.index()].flags.raw() | ValueFlags::NO_ALIAS.raw());
            gf.param_deref.push((0, 520, 8));
        }
        wz_ir::verify_module(&m).unwrap();
        let m_ro = m.clone();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(gen_fid).unwrap(), Some(&m_ro), &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let gf = m.defined_func(gen_fid).unwrap();
        assert_eq!(
            gf.block_insts(ph)
                .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "overlapping `ule 256` guard must NOT allow promoting `list.len` at offset 512"
        );
        assert_eq!(
            gf.block_insts(check_bb)
                .filter(|&iid| gf.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
        assert_eq!(
            gf.block_insts(push_bb)
                .filter(|&iid| gf.insts[iid.index()].op == Opcode::Store)
                .count(),
            2
        );
    }

    #[test]
    fn licm_hoists_non_guaranteed_load_via_split_branch_preheader() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "split_ph_non_guaranteed_load",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_hdr, bb_body, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            let bb0 = fb.create_block();
            bb_hdr = fb.create_block();
            bb_body = fb.create_block();
            bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            // Proves `*p` is dereferenceable & aligned before entering the loop.
            let init_v = fb.load(p, TypeId::I64, 8);
            let enter = fb.icmp(ICmpPred::Ult, z, n);
            fb.branch(enter, bb_hdr, bb_exit);

            fb.switch_to_block(bb_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb0, init_v)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, bb_body, bb_exit);

            // Non-guaranteed body block loads invariant `*p`.
            fb.switch_to_block(bb_body);
            let inv = fb.load(p, TypeId::I64, 8);
            let next_acc = fb.add(acc, inv);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, bb_body, next_i);
            fb.add_phi_incoming(acc_phi, bb_body, next_acc);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_exit);
            let (_, res) = fb.phi(TypeId::I64, &[(bb0, init_v), (bb_hdr, acc)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(bb_body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "non-guaranteed invariant load must hoist out of bb_body via split branch preheader"
        );
        let split_ph_has_load = (0..f.blocks.len())
            .map(BlockId::from_usize)
            .any(|bb| {
                bb != BlockId::new(0)
                    && bb != bb_hdr
                    && bb != bb_body
                    && bb != bb_exit
                    && f.block_insts(bb)
                        .any(|iid| f.insts[iid.index()].op == Opcode::Load)
            });
        assert!(split_ph_has_load, "hoisted load must move into split preheader");
    }

    #[test]
    fn licm_hoists_inner_noalias_param_load_past_outer_call_and_keeps_plain_param() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let build = |mark_noalias: bool| {
            let mut mb = ModuleBuilder::new(target);
            let ext_fn = mb.declare_extern(
                "outer_mut_18b",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            );
            let fid = mb.declare_function(
                "nested_dfa_like_18b",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (entry, inner_ph, inner_body);
            {
                let mut fb = mb.build_function(fid);
                let ro_p = fb.param(0);
                let other_p = fb.param(1);
                let n = fb.param(2);
                if mark_noalias {
                    fb.add_value_flags(ro_p, ValueFlags::NO_ALIAS);
                }
                entry = fb.create_block();
                let outer_hdr = fb.create_block();
                inner_ph = fb.create_block();
                let inner_hdr = fb.create_block();
                inner_body = fb.create_block();
                let outer_latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let z = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let init_v = fb.load(ro_p, TypeId::I64, 8);
                fb.jump(outer_hdr);

                fb.switch_to_block(outer_hdr);
                let (o_phi, o) = fb.phi(TypeId::I64, &[(entry, z)]);
                let (acc_o_phi, acc_o) = fb.phi(TypeId::I64, &[(entry, init_v)]);
                // Outer loop performs a mutating call on an unrelated pointer.
                fb.call(ext_fn, &[other_p], TypeId::VOID, None, None);
                fb.jump(inner_ph);

                fb.switch_to_block(inner_ph);
                fb.jump(inner_hdr);

                fb.switch_to_block(inner_hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(inner_ph, z)]);
                let (acc_i_phi, acc_i) = fb.phi(TypeId::I64, &[(inner_ph, acc_o)]);
                let more_i = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more_i, inner_body, outer_latch);

                fb.switch_to_block(inner_body);
                let inv = fb.load(ro_p, TypeId::I64, 8);
                let next_acc_i = fb.add(acc_i, inv);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(i_phi, inner_body, next_i);
                fb.add_phi_incoming(acc_i_phi, inner_body, next_acc_i);
                fb.jump(inner_hdr);

                fb.switch_to_block(outer_latch);
                let next_o = fb.add(o, one);
                let more_o = fb.icmp(ICmpPred::Ult, next_o, n);
                fb.add_phi_incoming(o_phi, outer_latch, next_o);
                fb.add_phi_incoming(acc_o_phi, outer_latch, acc_i);
                fb.branch(more_o, outer_hdr, exit);

                fb.switch_to_block(exit);
                fb.ret(&[acc_i]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut fc = FunctionAnalysisCache::new();
            LicmPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut fc)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let entry_loads = f
                .block_insts(entry)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            let ph_loads = f
                .block_insts(inner_ph)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            let body_loads = f
                .block_insts(inner_body)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            (entry_loads, ph_loads, body_loads)
        };

        let (na_entry, na_ph, na_body) = build(true);
        assert_eq!(
            na_entry + na_ph,
            2,
            "NO_ALIAS param load must hoist out of inner_body past outer call (entry={na_entry}, inner_ph={na_ph})"
        );
        assert_eq!(na_body, 0, "inner_body must be load-free after hoisting");

        let (pl_entry, pl_ph, pl_body) = build(false);
        assert_eq!(pl_entry, 1, "plain possibly-aliasing param load must NOT hoist past outer call into entry");
        assert_eq!(pl_ph, 0, "plain possibly-aliasing param load must NOT hoist when deref is invalidated by outer call");
        assert_eq!(pl_body, 1);
    }

    #[test]
    fn licm_split_preheader_hoists_non_guaranteed_load_after_hoisted_gep() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "split_ph_gep_then_load_18b",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (entry, hdr, body, done);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let n = fb.param(1);
            entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            done = fb.create_block();

            // `entry` loads `base + 8` (proving dereferenceability) then branches directly
            // to `hdr` (no pre-existing preheader, so LICM materializes a split preheader).
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p_entry = fb.ptr_offset(base, off8);
            let init = fb.load(p_entry, TypeId::I64, 8);
            let nonzero = fb.icmp(ICmpPred::Ugt, n, z);
            fb.branch(nonzero, hdr, done);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, init)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, done);

            // Non-guaranteed body: first hoists pure `PtrOffset` (creating `new_ph`), then
            // must STILL prove `Load(p_loop)` safe using pre-split `entry` as anchor!
            fb.switch_to_block(body);
            let p_loop = fb.ptr_offset(base, off8);
            let v = fb.load(p_loop, TypeId::I64, 8);
            let next_acc = fb.add(acc, v);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(done);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, init), (hdr, acc)]);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut m = mb.finish();
        let mut fc = FunctionAnalysisCache::new();
        LicmPass
            .run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut fc)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let body_loads = f
            .block_insts(body)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            body_loads, 0,
            "non-guaranteed load after hoisted PtrOffset in split-preheader leaf loop must hoist"
        );
    }
}
