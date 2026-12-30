//! `-O3` Sound Heap-Allocation Scalarization, Stack Promotion & Loop Scratch Reuse (`HeapOptPass`).
#[path = "heap_opt_ext.rs"]
mod heap_opt_ext;
#[path = "heap_opt_fmt.rs"]
mod heap_opt_fmt;
pub use heap_opt_fmt::FormatOptPass;
#[path = "heap_opt_vec.rs"]
mod heap_opt_vec;
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AtomicOrder, BlockId, CallData, CallTarget, ConstData, DataId, EhAux, FuncId, Function, ICmpPred, Inst,
    InstFlags, InstId, InstLink, Linkage, Module, Opcode, SlotId, StackSlot, TypeId, ValueFlags,
    ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{
    AliasResult, AllocatorKind, CfgInfo, DomTree, EffectKind, EscapeKind, FnEffectSummary, LoopForest,
    LoopInfo, alias_with_module, classify_callee_allocator, classify_inst_effect, compute_escape_map,
};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, remove_phi_incoming, rename_phi_pred,
    replace_all_uses_with, replace_terminator_target, replace_use_in_inst, unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[inline]
pub(crate) fn inst_uses_any(func: &Function, inst: &Inst, mut pred: impl FnMut(ValueId) -> bool) -> bool {
    let mut found = false;
    for_each_inst_value_use(func, inst, |v| {
        if !found && pred(v) {
            found = true;
        }
    });
    found
}

#[inline]
fn inst_uses_val(func: &Function, inst: &Inst, target: ValueId) -> bool {
    inst_uses_any(func, inst, |v| v == target)
}

/// Precomputed immutable module-wide summary for [`HeapOptPass`].
///
/// Computed once per module while `module.functions` is intact, enabling parallel
/// execution of `HeapOptPass` across functions with O(1) interprocedural lookups.
#[derive(Default)]
pub struct HeapOptSummary {
    pub raw_vec_grow_one: FxHashSet<FuncId>,
    pub buffer_only_drop_glue: FxHashSet<FuncId>,
    pub vecdeque_grow: FxHashSet<FuncId>,
    pub cold_or_no_inline: FxHashSet<FuncId>,
    pub nocapture_params: FxHashSet<(FuncId, usize)>,
    pub alloc_callees: FxHashSet<FuncId>,
    pub alloc_zeroed_callees: FxHashSet<FuncId>,
    pub dealloc_callees: FxHashSet<FuncId>,
    format: heap_opt_fmt::Facts,
}
impl HeapOptSummary {
    /// Precomputes all interprocedural predicates needed by [`HeapOptPass`].
    pub fn compute(module: &Module) -> Self {
        let mut summary = Self::default();
        if module.functions.iter().all(|f| f.aux_calls.is_empty()) {
            return summary;
        }
        // Pre-classify allocator callees once per module so `HeapOptPass::run` never
        // repeats symbol string lookups on every function's `aux_calls`.
        let mut classify_and_record = |fid: FuncId| match classify_callee_allocator(module, fid) {
            Some(AllocatorKind::Alloc) => {
                summary.alloc_callees.insert(fid);
            }
            Some(AllocatorKind::AllocZeroed) => {
                summary.alloc_zeroed_callees.insert(fid);
            }
            Some(AllocatorKind::Dealloc) => {
                summary.dealloc_callees.insert(fid);
            }
            _ => {}
        };
        for ef in &module.extern_funcs {
            classify_and_record(ef.id);
            if heap_opt_ext::is_known_cold_raw_vec_grow_extern(module, ef.id) {
                summary.cold_or_no_inline.insert(ef.id);
            }
        }
        for func in &module.functions {
            classify_and_record(func.id);
        }

        let mut drop_candidates: Vec<FuncId> = Vec::new();

        for func in &module.functions {
            if func.meta.cold || func.meta.no_inline {
                summary.cold_or_no_inline.insert(func.id);
            }
            if is_vecdeque_grow(module, func.id) {
                summary.vecdeque_grow.insert(func.id);
            }
            if is_raw_vec_grow_one(module, func.id) {
                summary.raw_vec_grow_one.insert(func.id);
            }
            if !func.blocks.is_empty()
                && !func.sig.variadic
                && func.sig.params.as_slice() == [TypeId::PTR]
                && func.sig.returns.is_empty()
                && !matches!(func.meta.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
                && !func.aux_calls.is_empty()
            {
                let has_direct_dealloc = func.aux_calls.iter().any(|cd| {
                    matches!(
                        cd.target,
                        CallTarget::Direct(sub)
                            if classify_callee_allocator(module, sub)
                                == Some(AllocatorKind::Dealloc)
                    )
                });
                if has_direct_dealloc && is_buffer_only_drop_glue_inner(module, func.id, false) {
                    summary.buffer_only_drop_glue.insert(func.id);
                } else {
                    drop_candidates.push(func.id);
                }
            }
        }

        // Second pass for 1-level nested buffer-only drop glues.
        if !summary.buffer_only_drop_glue.is_empty() && !drop_candidates.is_empty() {
            let mut nested_hits = Vec::new();
            for fid in drop_candidates {
                if let Some(func) = module.defined_func(fid)
                    && func.aux_calls.iter().any(|cd| {
                        matches!(
                            cd.target,
                            CallTarget::Direct(sub) if summary.buffer_only_drop_glue.contains(&sub)
                        )
                    })
                    && is_buffer_only_drop_glue_inner(module, fid, true)
                {
                    nested_hits.push(fid);
                }
            }
            for fid in nested_hits {
                summary.buffer_only_drop_glue.insert(fid);
            }
        }

        // Precompute non-capturing `(callee_id, param_idx)` for cold-slot candidate call
        // sites AND for direct callees of functions containing alloc+dealloc pairs (step 3C).
        let mut checked_pairs: FxHashSet<(FuncId, usize)> = FxHashSet::default();
        for func in &module.functions {
            if func.blocks.is_empty() || func.aux_calls.is_empty() {
                continue;
            }
            let has_cold_slot_shape = func.slots.iter().any(|s| {
                !s.scalable && s.size >= 8 && s.size <= 128 && s.size.is_multiple_of(8) && s.align >= 8
            });
            let has_alloc_and_dealloc = func.aux_calls.iter().any(|cd| {
                matches!(cd.target, CallTarget::Direct(cid)
                    if summary.alloc_callees.contains(&cid) || summary.alloc_zeroed_callees.contains(&cid))
            }) && func.aux_calls.iter().any(|cd| {
                matches!(cd.target, CallTarget::Direct(cid)
                    if summary.dealloc_callees.contains(&cid) || summary.buffer_only_drop_glue.contains(&cid))
            });
            let has_cold_bb = has_cold_slot_shape && func.blocks.iter().any(|b| b.cold);
            let has_cold_callee = has_cold_slot_shape && func.aux_calls.iter().any(|cd| {
                matches!(
                    cd.target,
                    CallTarget::Direct(cid)
                        if summary.cold_or_no_inline.contains(&cid)
                            || summary.buffer_only_drop_glue.contains(&cid)
                )
            });
            if !has_alloc_and_dealloc && !has_cold_bb && !has_cold_callee {
                continue;
            }
            for bi in 0..func.blocks.len() {
                let bb_cold = func.blocks[bi].cold;
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(cid) = cd.target else {
                        continue;
                    };
                    if !has_alloc_and_dealloc
                        && !bb_cold
                        && !summary.buffer_only_drop_glue.contains(&cid)
                        && !summary.cold_or_no_inline.contains(&cid)
                    {
                        continue;
                    }
                    let Some(callee) = module.defined_func(cid) else {
                        continue;
                    };
                    if callee.blocks.is_empty()
                        || callee.sig.variadic
                        || matches!(
                            callee.meta.linkage,
                            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
                        )
                    {
                        continue;
                    }
                    let argc = call_arg_slice(func, &inst).len().min(callee.params.len());
                    for arg_idx in 0..argc {
                        if callee.sig.params.get(arg_idx) != Some(&TypeId::PTR) {
                            continue;
                        }
                        if !checked_pairs.insert((cid, arg_idx)) {
                            continue;
                        }
                        let mut visited = FxHashSet::default();
                        if callee_does_not_capture_param(module, cid, arg_idx, &mut visited, 8) {
                            summary.nocapture_params.insert((cid, arg_idx));
                        }
                    }
                }
            }
        }
        summary.format = heap_opt_fmt::Facts::compute(module, &summary);
        summary
    }
}

#[inline]
fn check_raw_vec_grow_one(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    callee_id: FuncId,
) -> bool {
    if let Some(s) = summary {
        s.raw_vec_grow_one.contains(&callee_id)
    } else {
        is_raw_vec_grow_one(module, callee_id)
    }
}

#[inline]
pub(crate) fn check_buffer_only_drop_glue(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    callee_id: FuncId,
) -> bool {
    if let Some(s) = summary {
        s.buffer_only_drop_glue.contains(&callee_id)
    } else {
        is_buffer_only_drop_glue(module, callee_id)
    }
}

#[inline]
pub(crate) fn check_vecdeque_grow(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    callee_id: FuncId,
) -> bool {
    if let Some(s) = summary {
        s.vecdeque_grow.contains(&callee_id)
    } else {
        is_vecdeque_grow(module, callee_id)
    }
}

#[inline]
pub(crate) fn check_cold_or_no_inline(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    callee_id: FuncId,
) -> bool {
    if let Some(s) = summary {
        s.cold_or_no_inline.contains(&callee_id)
            || heap_opt_ext::is_known_cold_raw_vec_grow_extern(module, callee_id)
    } else {
        module
            .defined_func(callee_id)
            .is_some_and(|c| c.meta.cold || c.meta.no_inline)
            || heap_opt_ext::is_known_cold_raw_vec_grow_extern(module, callee_id)
    }
}

#[inline]
pub(crate) fn check_callee_does_not_capture_param(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    callee_id: FuncId,
    param_idx: usize,
) -> bool {
    if let Some(s) = summary {
        s.nocapture_params.contains(&(callee_id, param_idx))
            || heap_opt_ext::is_known_nocapture_extern(module, callee_id, param_idx)
    } else {
        let mut visited: FxHashSet<(FuncId, usize)> = FxHashSet::default();
        callee_does_not_capture_param(module, callee_id, param_idx, &mut visited, 8)
    }
}

/// `-O3`-only sound heap scalarization and loop scratch buffer reuse pass.
pub struct HeapOptPass;

impl FunctionPass for HeapOptPass {
    fn name(&self) -> &'static str {
        "heap-opt"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };

        let summary = analyses.heap_opt_summary_arc();
        let summary_ref = summary.as_deref();

        // Fast structural pre-scan: skip 99%+ of functions that lack the slots,
        // allocator calls, cold-site candidates, or rev-index patterns targeted by
        // HeapOptPass (and do zero effects lookup or cloning for skipped functions).
        let mut has_24b_slot = false;
        let mut has_32b_slot = false;
        let mut has_cold_slot_shape = false;
        for s in &func.slots {
            if s.size == 24 {
                has_24b_slot = true;
            } else if s.size == 32 {
                has_32b_slot = true;
            }
            if !has_cold_slot_shape
                && s.size >= 8
                && s.size <= 128
                && s.size.is_multiple_of(8)
                && s.align >= 8
            {
                has_cold_slot_shape = true;
            }
            if has_24b_slot && has_32b_slot && has_cold_slot_shape {
                break;
            }
        }
        let has_any_call = !func.aux_calls.is_empty();
        let mut has_alloc_or_zeroed = false;
        let mut has_dealloc_call = false;
        let mut has_drop_glue_call = false;
        let mut has_cold_callee = false;
        if has_any_call {
            if let Some(s) = summary_ref {
                let any_alloc_in_mod = !s.alloc_callees.is_empty()
                    || !s.alloc_zeroed_callees.is_empty()
                    || !s.dealloc_callees.is_empty()
                    || !s.buffer_only_drop_glue.is_empty();
                let need_cold = has_cold_slot_shape
                    && (!s.cold_or_no_inline.is_empty() || !s.buffer_only_drop_glue.is_empty());
                if any_alloc_in_mod || need_cold {
                    for cd in &func.aux_calls {
                        let CallTarget::Direct(callee) = cd.target else { continue };
                        if any_alloc_in_mod {
                            if !has_alloc_or_zeroed
                                && (s.alloc_callees.contains(&callee)
                                    || s.alloc_zeroed_callees.contains(&callee))
                            {
                                has_alloc_or_zeroed = true;
                            } else if !has_dealloc_call && s.dealloc_callees.contains(&callee) {
                                has_dealloc_call = true;
                            }
                            if !has_drop_glue_call && s.buffer_only_drop_glue.contains(&callee) {
                                has_drop_glue_call = true;
                            }
                        }
                        if need_cold
                            && !has_cold_callee
                            && (s.cold_or_no_inline.contains(&callee) || s.buffer_only_drop_glue.contains(&callee))
                        {
                            has_cold_callee = true;
                        }
                    }
                }
            } else {
                for cd in &func.aux_calls {
                    let CallTarget::Direct(callee) = cd.target else { continue };
                    match classify_callee_allocator(module, callee) {
                        Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed) => {
                            has_alloc_or_zeroed = true;
                        }
                        Some(AllocatorKind::Dealloc) => has_dealloc_call = true,
                        _ => {}
                    }
                    if !has_drop_glue_call && is_buffer_only_drop_glue(module, callee) {
                        has_drop_glue_call = true;
                    }
                    if has_cold_slot_shape
                        && !has_cold_callee
                        && module.defined_func(callee).is_some_and(|c| {
                            c.meta.cold
                                || c.meta.no_inline
                                || (c.sig.params.as_slice() == [TypeId::PTR]
                                    && c.sig.returns.is_empty()
                                    && matches!(
                                        c.meta.linkage,
                                        Linkage::Internal | Linkage::Private
                                    ))
                        })
                    {
                        has_cold_callee = true;
                    }
                }
            }
        }
        // O(B) gate: `fold_reverse_index_bounds` can only fold when a dominating unsigned-LT
        // branch exists (`extract_ult_cond`). Avoid scanning every instruction of every
        // >=3-block function when no such branch terminator exists.
        let has_ult_branch_term = func.blocks.len() >= 3
            && (0..func.blocks.len()).any(|bi| {
                let last = func.blocks[bi].last_inst;
                if last.is_invalid() {
                    return false;
                }
                let term = &func.insts[last.index()];
                if term.op != Opcode::Branch {
                    return false;
                }
                let ops = func.inst_raw_operands(term);
                ops.len() >= 3
                    && ops[1] != ops[2]
                    && extract_ult_cond(func, ValueId::new(ops[0])).is_some()
            });
        let has_sub_one_and_ult = if has_ult_branch_term {
            let mut found_rev_cmp = false;
            'scan: for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::ICmp {
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 2
                            && let Some(pred) = ICmpPred::from_u16(inst.aux)
                        {
                            let check_pair = match pred {
                                ICmpPred::Ult => Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
                                ICmpPred::Ugt => Some((ValueId::new(ops[1]), ValueId::new(ops[0]))),
                                _ => None,
                            };
                            if let Some((j, n)) = check_pair
                                && match_rev_index(func, j, n).is_some()
                            {
                                found_rev_cmp = true;
                                break 'scan;
                            }
                        }
                    }
                }
            }
            found_rev_cmp
        } else {
            false
        };

        let can_dead_vec = has_24b_slot && has_alloc_or_zeroed;
        let can_vecdeque = has_32b_slot && has_dealloc_call && func.blocks.len() >= 2;
        let can_vec_hoist = has_24b_slot && (has_dealloc_call || has_drop_glue_call || has_cold_callee);
        let can_stack_promote = has_alloc_or_zeroed && (has_dealloc_call || has_drop_glue_call);
        let can_alloc_cache = has_alloc_or_zeroed && has_dealloc_call && func.blocks.len() >= 2;
        let can_cold_slot = has_cold_slot_shape
            && has_any_call
            && (has_cold_callee || func.blocks.iter().any(|b| b.cold));
        if !can_dead_vec && !can_vecdeque && !can_vec_hoist && !can_stack_promote && !can_alloc_cache && !has_sub_one_and_ult && !can_cold_slot {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut any_changed = false;

        // Borrow cached interprocedural effects via `Arc` only when loop passes (3A/3B) may run;
        // zero `FxHashMap` cloning.
        let effects = if can_vecdeque || can_vec_hoist || can_alloc_cache {
            analyses.module_effects_arc()
        } else {
            None
        };

        // 1. Dead-Vec scalarization (before loop transforms so dead `path` alloc/dealloc/reverse
        //    vanish and simplify the enclosing loop's unwind/dealloc structure).
        if can_dead_vec && scalarize_dead_vec_slots(func, module, summary_ref) {
            if prune_dead_blocks_and_eh_pads(func).is_none() {
                func.recompute_cfg();
            }
            any_changed = true;
        }

        // Lazily compute CfgInfo / DomTree / LoopForest at most once across steps 2, 3A, 3B,
        // recomputing only when a step actually mutates the function.
        let mut cached_cfg: Option<CfgInfo> = None;
        let mut cached_dom: Option<DomTree> = None;
        let mut cached_loops: Option<LoopForest> = None;

        // 2. Dominated reverse-index bounds check folding (`(n - 1) - i <u n` under `i <u n`).
        if has_sub_one_and_ult {
            let cfg_info = cached_cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = cached_dom.get_or_insert_with(|| DomTree::compute(func, cfg_info));
            if fold_reverse_index_bounds(func, cfg_info, dom) {
                if prune_dead_blocks_and_eh_pads(func).is_none() {
                    func.recompute_cfg();
                }
                cached_cfg = None;
                cached_dom = None;
                cached_loops = None;
                any_changed = true;
            }
        }

        // 3A. Loop-scoped VecDeque & 24-byte Vec/String scratch buffer reuse.
        if can_vecdeque || can_vec_hoist {
            let cfg_info = cached_cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = cached_dom.get_or_insert_with(|| DomTree::compute(func, cfg_info));
            let loops = cached_loops.get_or_insert_with(|| LoopForest::compute(func, cfg_info, dom));
            if (!loops.loops.is_empty() && can_vecdeque
                && hoist_loop_vecdeque_scratch(func, module, summary_ref, effects.as_deref(), cfg_info, dom, loops))
                || (can_vec_hoist && heap_opt_vec::hoist_loop_vec_scratch(func, module, summary_ref, effects.as_deref(), cfg_info, dom, loops))
            {
                if prune_dead_blocks_and_eh_pads(func).is_none() {
                    func.recompute_cfg();
                }
                cached_cfg = None;
                cached_dom = None;
                cached_loops = None;
                any_changed = true;
            }
        }

        // 3B. Ownership-transferring 1-slot loop allocation cache (`___rust_alloc[_zeroed]` / `___rust_dealloc`).
        if can_alloc_cache {
            for _ in 0..4 {
                let cfg_info = cached_cfg.get_or_insert_with(|| CfgInfo::compute(func));
                let dom = cached_dom.get_or_insert_with(|| DomTree::compute(func, cfg_info));
                let loops = cached_loops.get_or_insert_with(|| LoopForest::compute(func, cfg_info, dom));
                if loops.loops.is_empty()
                    || !cache_loop_alloc_pairs(func, module, summary_ref, effects.as_deref(), cfg_info, dom, loops)
                {
                    break;
                }
                if prune_dead_blocks_and_eh_pads(func).is_none() {
                    func.recompute_cfg();
                }
                cached_cfg = None;
                cached_dom = None;
                cached_loops = None;
                any_changed = true;
            }
        }

        // 3C. Small non-escaping heap-to-stack promotion (constant <= 256B or dynamic guarded).
        if can_stack_promote {
            let cfg_info = cached_cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = cached_dom.get_or_insert_with(|| DomTree::compute(func, cfg_info));
            if heap_opt_ext::promote_small_nonescaping_heap_allocs(func, module, summary_ref, cfg_info, dom) {
                if prune_dead_blocks_and_eh_pads(func).is_none() { func.recompute_cfg(); }
                any_changed = true;
            }
        }

        // 4. Cold-call slot promotion: shadow hot 8-byte aggregate fields (`VecDeque`, `Vec`,
        //    etc.) whose only escaping uses are cold/non-capturing calls (`VecDeque::grow`,
        //    unwind `drop_glue`), flushing/reloading the original stack slot only around those
        //    cold calls so `SroaMem2RegPass` promotes all hot accesses to SSA registers.
        if can_cold_slot && promote_cold_call_slots(func, module, summary_ref, true) {
            func.recompute_cfg();
            if prune_dead_blocks_and_eh_pads(func).is_some() {
                func.recompute_cfg();
            }
            any_changed = true;
        }

        if any_changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Late `-O3` pass running [`promote_cold_call_slots`] after `Gvn`/`Licm`/`CfgSimplify`/`DseAdce`
/// have simplified loop-hoisted scratch slots and cold callees.
pub struct ColdSlotPromotePass;

impl FunctionPass for ColdSlotPromotePass {
    fn name(&self) -> &'static str {
        "cold-slot-promote"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.aux_calls.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        let has_cold_slot_shape = func.slots.iter().any(|s| !s.scalable && s.size >= 2 && s.size <= 128);
        if !has_cold_slot_shape {
            return Ok(PreservedAnalyses::ALL);
        }
        let summary = analyses.heap_opt_summary_arc();
        let summary_ref = summary.as_deref();
        let has_cold_bb = func.blocks.iter().any(|b| b.cold);
        let has_cold_callee = !has_cold_bb
            && func.aux_calls.iter().any(|cd| {
                let CallTarget::Direct(callee) = cd.target else {
                    return false;
                };
                if let Some(s) = summary_ref {
                    s.cold_or_no_inline.contains(&callee)
                        || s.buffer_only_drop_glue.contains(&callee)
                } else {
                    module.defined_func(callee).is_some_and(|c| {
                        c.meta.cold
                            || c.meta.no_inline
                            || (c.sig.params.as_slice() == [TypeId::PTR]
                                && c.sig.returns.is_empty()
                                && matches!(c.meta.linkage, Linkage::Internal | Linkage::Private))
                    })
                }
            });
        if !has_cold_bb && !has_cold_callee {
            return Ok(PreservedAnalyses::ALL);
        }
        if promote_cold_call_slots(func, module, summary_ref, false) {
            func.recompute_cfg();
            prune_dead_blocks_and_eh_pads(func);
            func.recompute_cfg();
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Late `-O3` pass cloning single-exit loops behind `n <= i32::MAX` to narrow non-escaping
/// local `i64` buffers (`___rust_alloc(n * 8, 8)`) to `i32` (`n * 4` bytes) with `SExt` loads
/// whenever every stored value is proven in `{0, u64::MAX} ∪ [0, n)`.
pub struct NarrowLoopArrayPass;

impl FunctionPass for NarrowLoopArrayPass {
    fn name(&self) -> &'static str {
        "narrow-loop-array"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.aux_calls.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        let has_alloc = func.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid) if classify_callee_allocator(module, cid) == Some(AllocatorKind::Alloc))
        });
        if !has_alloc {
            return Ok(PreservedAnalyses::ALL);
        }
        if narrow_loop_i64_arrays(func, module) {
            func.recompute_cfg();
            prune_dead_blocks_and_eh_pads(func);
            func.recompute_cfg();
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ===========================================================================
// 1. Dominated Unsigned Reverse-Index Bounds Folding
// ===========================================================================

/// Folds `icmp.ult (sub (sub n, 1), i), n` (and symmetric `icmp.ugt n, ...`) to `true`
/// when dominated by a branch edge establishing `i <u n`.
fn fold_reverse_index_bounds(func: &mut Function, cfg_info: &CfgInfo, dom: &DomTree) -> bool {
    enum Ev {
        Enter(BlockId, Option<(ValueId, ValueId)>),
        Leave,
    }

    let mut known_ult: FxHashSet<(ValueId, ValueId)> = FxHashSet::default();
    let mut undo: Vec<(ValueId, ValueId)> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut fold_cmps: Vec<(BlockId, InstId)> = Vec::new();

    let mut stack = vec![Ev::Enter(BlockId::new(0), None)];
    while let Some(ev) = stack.pop() {
        match ev {
            Ev::Leave => {
                if let Some(m) = marks.pop() {
                    while undo.len() > m {
                        if let Some(pair) = undo.pop() {
                            known_ult.remove(&pair);
                        }
                    }
                }
            }
            Ev::Enter(bb, fact) => {
                marks.push(undo.len());
                if let Some(pair) = fact
                    && known_ult.insert(pair)
                {
                    undo.push(pair);
                }

                let mut branch_fact: Option<(ValueId, ValueId, BlockId, BlockId)> = None;
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::ICmp {
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 2
                            && let Some(pred) = ICmpPred::from_u16(inst.aux)
                        {
                            let lhs = ValueId::new(ops[0]);
                            let rhs = ValueId::new(ops[1]);
                            let check_pair = match pred {
                                ICmpPred::Ult => Some((lhs, rhs)),
                                ICmpPred::Ugt => Some((rhs, lhs)),
                                _ => None,
                            };
                            if let Some((j, n)) = check_pair
                                && let Some(i) = match_rev_index(func, j, n)
                                && known_ult.contains(&(i, n))
                            {
                                fold_cmps.push((bb, iid));
                            }
                        }
                    } else if inst.op == Opcode::Branch {
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 3 {
                            let cond = ValueId::new(ops[0]);
                            let t_bb = BlockId::new(ops[1]);
                            let f_bb = BlockId::new(ops[2]);
                            if t_bb != f_bb
                                && let Some((i, n, holds_on_true)) = extract_ult_cond(func, cond)
                            {
                                let (true_target, false_target) = if holds_on_true {
                                    (t_bb, f_bb)
                                } else {
                                    (f_bb, t_bb)
                                };
                                branch_fact = Some((i, n, true_target, false_target));
                            }
                        }
                    }
                }

                stack.push(Ev::Leave);
                for &child in dom.children(bb).iter().rev() {
                    let child_fact = if let Some((i, n, target_bb, _)) = branch_fact
                        && child == target_bb
                        && !cfg_info.preds(child).is_empty()
                        && cfg_info
                            .preds(child)
                            .iter()
                            .all(|&p| p == bb || dom.dominates(child, p))
                    {
                        Some((i, n))
                    } else {
                        None
                    };
                    stack.push(Ev::Enter(child, child_fact));
                }
            }
        }
    }

    if fold_cmps.is_empty() {
        return false;
    }

    let mut folded_set: FxHashSet<ValueId> = FxHashSet::default();
    for (_bb, iid) in fold_cmps {
        let res = func.insts[iid.index()].result;
        if res.is_invalid() {
            continue;
        }
        let c_true = insert_const_int_before(func, iid, TypeId::I1, 1);
        replace_all_uses_with(func, res, c_true);
        unlink_inst_clean(func, iid);
        folded_set.insert(c_true);
    }

    // Immediately fold any `Branch(c_true, t_bb, f_bb)` into `Jump(t_bb)`.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = func.insts[last.index()];
        if inst.op == Opcode::Branch {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 3 && folded_set.contains(&ValueId::new(ops[0])) {
                let t_bb = BlockId::new(ops[1]);
                let f_bb = BlockId::new(ops[2]);
                let (ops_start, ops_len) = func.push_operands(&[t_bb.raw()]);
                func.insts[last.index()] = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start,
                    ops_len,
                    result: ValueId::INVALID,
                };
                func.branch_weights.retain(|&(b, _, _)| b != bb);
                if t_bb != f_bb {
                    remove_phi_incoming(func, f_bb, bb);
                }
            }
        }
    }

    true
}

fn extract_ult_cond(func: &Function, cond: ValueId) -> Option<(ValueId, ValueId, bool)> {
    let meta = func.value_meta(cond).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize).filter(|i| i.op == Opcode::ICmp)?;
    let [a, b, ..] = func.inst_raw_operands(inst) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(*a), ValueId::new(*b));
    let pred = ICmpPred::from_u16(inst.aux)?;
    if pred == ICmpPred::Ult {
        Some((lhs, rhs, true))
    } else if pred == ICmpPred::Ugt {
        Some((rhs, lhs, true))
    } else if pred == ICmpPred::Uge {
        Some((lhs, rhs, false))
    } else if pred == ICmpPred::Ule {
        Some((rhs, lhs, false))
    } else {
        None
    }
}

/// Matches `j == Sub(Sub(n, 1), i)` (exact same integer type, `1` constant).
fn match_rev_index(func: &Function, j: ValueId, n: ValueId) -> Option<ValueId> {
    let ty = func.value_type(n).filter(|t| t.int_bits().is_some())?;
    if func.value_type(j) != Some(ty) {
        return None;
    }
    let def_sub = |v: ValueId| -> Option<(ValueId, ValueId)> {
        let m = func.value_meta(v).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
        let ins = func.insts.get(m.def as usize).filter(|i| i.op == Opcode::Sub)?;
        let [x, y, ..] = func.inst_raw_operands(ins) else {
            return None;
        };
        Some((ValueId::new(*x), ValueId::new(*y)))
    };
    let (nm1, idx) = def_sub(j)?;
    let (base, one) = def_sub(nm1)?;
    (base == n && const_int_of(func, one).is_some_and(|(b, _)| b == 1)).then_some(idx)
}

// ===========================================================================
// 2. Dead-Vec Scalarization
// ===========================================================================

fn scalarize_dead_vec_slots(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
) -> bool {
    let mut changed = false;
    let num_slots = func.slots.len();
    for si in 0..num_slots {
        let slot = SlotId::from_usize(si);
        if func.slots[si].scalable || func.slots[si].size != 24 || func.slots[si].align < 8 {
            continue;
        }
        if try_scalarize_vec_slot(func, module, summary, slot) {
            changed = true;
        }
    }
    changed
}

fn try_scalarize_vec_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    slot: SlotId,
) -> bool {
    let live_insts = collect_live_insts(func);

    // 1. Collect all pointers strictly derived from `slot` with constant offsets in {0, 8, 16}.
    let mut ptr_off: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_off.insert(inst.result, 0);
        }
    }
    if ptr_off.is_empty() {
        return false;
    }

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || ptr_off.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base_off) = ptr_off.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                            return false;
                        };
                        let Some(new_off) =
                            u64::try_from(delta).ok().and_then(|d| base_off.checked_add(d))
                        else {
                            return false;
                        };
                        if !matches!(new_off, 0 | 8 | 16) {
                            return false;
                        }
                        ptr_off.insert(inst.result, new_off);
                        progress = true;
                    }
                }
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                    if let Some(&w) = ops.first()
                        && let Some(&o) = ptr_off.get(&ValueId::new(w))
                    {
                        ptr_off.insert(inst.result, o);
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Classify every use of any slot pointer.
    let mut cap_loads: Vec<ValueId> = Vec::new();
    let mut ptr_loads: Vec<ValueId> = Vec::new();
    let mut ptr_stores_vals: Vec<ValueId> = Vec::new();
    let mut grow_calls: Vec<InstId> = Vec::new();
    let mut drop_calls: Vec<InstId> = Vec::new();

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if !inst_uses_any(func, &inst, |u| ptr_off.contains_key(&u)) {
            continue;
        }
        match inst.op {
            Opcode::PtrOffset | Opcode::Bitcast if ptr_off.contains_key(&inst.result) => {}
            Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                if ptr_off.get(&ValueId::new(ops[0])) != Some(&0) {
                    return false;
                }
                if const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(l, _)| l) != Some(24)
                {
                    return false;
                }
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let Some(&off) = ptr_off.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                if !inst.result.is_valid() {
                    return false;
                }
                let ty = func.value_type(inst.result);
                match off {
                    0 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                        cap_loads.push(inst.result);
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_loads.push(inst.result);
                    }
                    16 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    } // `len` reads are preserved intact.
                    _ => return false,
                }
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                // Slot pointer itself must never be stored into memory.
                if ptr_off.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_off.get(&dst) else {
                    return false;
                };
                let ty = func.value_type(val);
                match off {
                    0 | 16 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_stores_vals.push(val);
                    }
                    _ => return false,
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let args = call_arg_slice(func, &inst);
                if args.is_empty() || ptr_off.get(&ValueId::new(args[0])) != Some(&0) {
                    return false;
                }
                if args.iter().skip(1).any(|&w| ptr_off.contains_key(&ValueId::new(w))) {
                    return false;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    return false;
                };
                if check_raw_vec_grow_one(module, summary, callee_id) {
                    grow_calls.push(iid);
                } else if check_buffer_only_drop_glue(module, summary, callee_id) {
                    drop_calls.push(iid);
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }

    if ptr_stores_vals.is_empty() {
        return false;
    }

    // 3. Verify every value stored into `slot + 8` (`ptr`) originates from fresh extern
    //    `___rust_alloc` / `___rust_alloc_zeroed` (through optional OOM Phi/Select) or dangling const.
    let mut alloc_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut heap_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    for &v in &ptr_stores_vals {
        let mut visited: FxHashSet<ValueId> = FxHashSet::default();
        if !trace_vec_ptr_origins(func, module, v, &mut visited, &mut alloc_insts, &mut heap_ptrs)
        {
            return false;
        }
    }
    if alloc_insts.is_empty() {
        return false;
    }

    // Seed `heap_ptrs` with all loads from `slot + 8` and close forward over pointer derivations.
    for &v in &ptr_loads {
        heap_ptrs.insert(v);
    }
    let mut changed_hp = true;
    while changed_hp {
        changed_hp = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || heap_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if heap_ptrs.contains(&ValueId::new(ops[0])) {
                        heap_ptrs.insert(inst.result);
                        changed_hp = true;
                    }
                }
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                    if ops.first().is_some_and(|&w| heap_ptrs.contains(&ValueId::new(w))) {
                        heap_ptrs.insert(inst.result);
                        changed_hp = true;
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    let t = ValueId::new(ops[1]);
                    let f = ValueId::new(ops[2]);
                    let t_in = heap_ptrs.contains(&t);
                    let f_in = heap_ptrs.contains(&f);
                    if (t_in || (f_in && is_const_dangling_or_null_ptr(func, t)))
                        && (f_in || is_const_dangling_or_null_ptr(func, f))
                    {
                        heap_ptrs.insert(inst.result);
                        changed_hp = true;
                    }
                }
                Opcode::Phi => {
                    let mut any_in = false;
                    let mut all_ok = true;
                    for (_, inc) in func.phi_incomings(&inst) {
                        if inc == inst.result || heap_ptrs.contains(&inc) {
                            any_in = true;
                        } else if !is_const_dangling_or_null_ptr(func, inc) {
                            all_ok = false;
                            break;
                        }
                    }
                    if any_in && all_ok {
                        heap_ptrs.insert(inst.result);
                        changed_hp = true;
                    }
                }
                _ => {}
            }
        }
    }

    // 4. Verify EVERY use of EVERY value in `heap_ptrs` is strictly dead/non-escaping:
    //    - pointer derivation already in `heap_ptrs`
    //    - Store into `slot + 8` (`ptr_off == Some(&8)`)
    //    - Store/Memset into `heap_ptrs` (dead buffer write)
    //    - Memcpy/Memmove with BOTH dst and src in `heap_ptrs` (dead self-copy)
    //    - Load from `heap_ptrs` whose EVERY use is a Store into `heap_ptrs` (dead self-swap)
    //    - PtrToInt whose EVERY use is ICmp(Eq/Ne, _, 0) or direct ICmp(Eq/Ne, _, null) (OOM null check)
    //    - Call/Invoke to extern `___rust_dealloc` with arg0 in `heap_ptrs`
    let mut dead_mem_ops: Vec<InstId> = Vec::new();
    let mut self_swap_loads: Vec<(InstId, ValueId)> = Vec::new();
    let mut oom_p2is: Vec<ValueId> = Vec::new();
    let mut dealloc_calls: Vec<InstId> = Vec::new();

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if !inst_uses_any(func, &inst, |u| heap_ptrs.contains(&u)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi
                if heap_ptrs.contains(&inst.result) => {}
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_off.get(&dst) == Some(&8) && heap_ptrs.contains(&val) {
                    // Storing the Vec's own buffer pointer into `slot + 8` is allowed.
                } else if heap_ptrs.contains(&dst) && !heap_ptrs.contains(&val) {
                    dead_mem_ops.push(iid);
                } else {
                    return false;
                }
            }
            Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                if heap_ptrs.contains(&ValueId::new(ops[0])) {
                    dead_mem_ops.push(iid);
                } else {
                    return false;
                }
            }
            Opcode::Memcpy | Opcode::Memmove
                if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 =>
            {
                if heap_ptrs.contains(&ValueId::new(ops[0]))
                    && heap_ptrs.contains(&ValueId::new(ops[1]))
                {
                    dead_mem_ops.push(iid);
                } else {
                    return false;
                }
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                if heap_ptrs.contains(&ValueId::new(ops[0])) && inst.result.is_valid() {
                    self_swap_loads.push((iid, inst.result));
                } else {
                    return false;
                }
            }
            Opcode::PtrToInt if inst.result.is_valid() => {
                oom_p2is.push(inst.result);
            }
            Opcode::ICmp if ops.len() >= 2 => {
                let pred = ICmpPred::from_u16(inst.aux);
                let lhs = ValueId::new(ops[0]);
                let rhs = ValueId::new(ops[1]);
                let ok_null_cmp = matches!(pred, Some(ICmpPred::Eq | ICmpPred::Ne))
                    && ((heap_ptrs.contains(&lhs) && is_const_null_ptr(func, rhs))
                        || (heap_ptrs.contains(&rhs) && is_const_null_ptr(func, lhs)));
                if !ok_null_cmp {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    return false;
                };
                if classify_callee_allocator(module, callee_id) != Some(AllocatorKind::Dealloc) {
                    return false;
                }
                let args = call_arg_slice(func, &inst);
                if args.is_empty()
                    || !heap_ptrs.contains(&ValueId::new(args[0]))
                    || args.iter().skip(1).any(|&w| heap_ptrs.contains(&ValueId::new(w)))
                {
                    return false;
                }
                dealloc_calls.push(iid);
            }
            _ => return false,
        }
    }

    // Verify every `self_swap_loads` result ONLY feeds non-volatile Stores into `heap_ptrs`.
    for &(_ld_iid, ld_val) in &self_swap_loads {
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_val(func, &inst, ld_val) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op != Opcode::Store
                || inst.flags.contains(InstFlags::VOLATILE)
                || ops.len() < 2
                || !heap_ptrs.contains(&ValueId::new(ops[0]))
                || ValueId::new(ops[1]) != ld_val
            {
                return false;
            }
        }
    }

    // Verify every `oom_p2is` result ONLY feeds `ICmp(Eq/Ne, p2i, 0)`.
    for &p2i in &oom_p2is {
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_val(func, &inst, p2i) {
                continue;
            }
            if inst.op != Opcode::ICmp {
                return false;
            }
            let pred = ICmpPred::from_u16(inst.aux);
            if !matches!(pred, Some(ICmpPred::Eq | ICmpPred::Ne)) {
                return false;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return false;
            }
            let other = if ValueId::new(ops[0]) == p2i {
                ValueId::new(ops[1])
            } else {
                ValueId::new(ops[0])
            };
            if const_int_of(func, other).map(|(b, _)| b) != Some(0) {
                return false;
            }
        }
    }

    // Verify `cap_loads` never escape and only gate matched grow/dealloc ops.
    let dealloc_set: FxHashSet<InstId> = dealloc_calls.iter().copied().collect();
    let grow_set: FxHashSet<InstId> = grow_calls.iter().copied().collect();
    if !verify_cap_values_internal(
        func,
        &live_insts,
        &cap_loads,
        &heap_ptrs,
        &dealloc_set,
        &grow_set,
    ) {
        return false;
    }

    // 5. All soundness checks passed! Apply atomic rewrite.
    for iid in dead_mem_ops {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }
    for (ld_iid, _) in self_swap_loads {
        if func.inst_links[ld_iid.index()].block.is_valid() {
            unlink_inst_clean(func, ld_iid);
        }
    }
    for alloc_iid in alloc_insts {
        if !func.inst_links[alloc_iid.index()].block.is_valid() {
            continue;
        }
        let alloc_inst = func.insts[alloc_iid.index()];
        let args = call_arg_slice(func, &alloc_inst);
        let align_val = args
            .get(1)
            .and_then(|&w| const_int_of(func, ValueId::new(w)))
            .map(|(b, _)| b.max(1))
            .unwrap_or(8);
        if alloc_inst.result.is_valid() {
            let align_c = insert_const_int_before(func, alloc_iid, TypeId::I64, align_val);
            let dangling = insert_unary_before(func, alloc_iid, Opcode::IntToPtr, TypeId::PTR, align_c);
            replace_all_uses_with(func, alloc_inst.result, dangling);
        }
        neutralize_void_call_or_invoke(func, alloc_iid);
    }
    for iid in grow_calls.into_iter().chain(drop_calls).chain(dealloc_calls) {
        if func.inst_links[iid.index()].block.is_valid() {
            neutralize_void_call_or_invoke(func, iid);
        }
    }

    true
}

fn trace_vec_ptr_origins(
    func: &Function,
    module: &Module,
    val: ValueId,
    visited: &mut FxHashSet<ValueId>,
    alloc_insts: &mut FxHashSet<InstId>,
    heap_ptrs: &mut FxHashSet<ValueId>,
) -> bool {
    if !visited.insert(val) {
        return true;
    }
    if is_const_dangling_or_null_ptr(func, val) {
        return true;
    }
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let def_iid = InstId::new(meta.def);
    let Some(&inst) = func.insts.get(def_iid.index()) else {
        return false;
    };
    match inst.op {
        Opcode::Call | Opcode::Invoke => {
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                return false;
            };
            let CallTarget::Direct(callee_id) = cd.target else {
                return false;
            };
            if matches!(
                classify_callee_allocator(module, callee_id),
                Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
            ) {
                alloc_insts.insert(def_iid);
                heap_ptrs.insert(val);
                return true;
            }
            false
        }
        Opcode::Phi => {
            heap_ptrs.insert(val);
            for (_, inc) in func.phi_incomings(&inst) {
                // Allow the cold null/sentinel load on an OOM branch if the Phi immediately
                // feeds an OOM check (`ptrtoint == 0 -> handle_alloc_error`).
                if is_oom_rodata_or_null_load(func, module, inc) {
                    continue;
                }
                if !trace_vec_ptr_origins(func, module, inc, visited, alloc_insts, heap_ptrs) {
                    return false;
                }
            }
            true
        }
        Opcode::Select => {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 3 {
                return false;
            }
            heap_ptrs.insert(val);
            trace_vec_ptr_origins(func, module, ValueId::new(ops[1]), visited, alloc_insts, heap_ptrs)
                && trace_vec_ptr_origins(
                    func,
                    module,
                    ValueId::new(ops[2]),
                    visited,
                    alloc_insts,
                    heap_ptrs,
                )
        }
        Opcode::Bitcast if func.value_type(val) == Some(TypeId::PTR) => {
            let ops = func.inst_raw_operands(&inst);
            if let Some(&w) = ops.first() {
                heap_ptrs.insert(val);
                trace_vec_ptr_origins(func, module, ValueId::new(w), visited, alloc_insts, heap_ptrs)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Provably checks whether `val` is a non-volatile `PTR` load from a read-only (`!writable`)
/// `DataObject` whose 8 bytes at the constant offset are all zero with no overlapping relocation
/// (i.e. guaranteed to evaluate to `null` regardless of control flow).
fn is_oom_rodata_or_null_load(func: &Function, module: &Module, val: ValueId) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) || func.value_type(val) != Some(TypeId::PTR) {
        return false;
    }
    let Some(&inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let Some(&ptr_raw) = func.inst_raw_operands(&inst).first() else {
        return false;
    };
    let (mut cur, mut off) = (ValueId::new(ptr_raw), 0u64);
    for _ in 0..4 {
        let Some(pm) = func.value_meta(cur) else {
            return false;
        };
        if pm.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(&pi) = func.insts.get(pm.def as usize) else {
            return false;
        };
        let pops = func.inst_raw_operands(&pi);
        match pi.op {
            Opcode::AddrOfGlobal if !pi.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                let Some(&did_raw) = pops.first() else {
                    return false;
                };
                let Some(dobj) = module.data_objects.get(DataId::new(did_raw).index()) else {
                    return false;
                };
                let start = off as usize;
                let Some(end) = start.checked_add(8) else {
                    return false;
                };
                if dobj.writable || end > dobj.bytes.len() {
                    return false;
                }
                if dobj.bytes[start..end] != [0u8; 8] {
                    return false;
                }
                return dobj.relocs.iter().all(|r| {
                    let rs = r.offset as usize;
                    rs >= end || rs.saturating_add(8) <= start
                });
            }
            Opcode::PtrOffset if pops.len() >= 2 => {
                let Some((delta, _)) = const_int_of(func, ValueId::new(pops[1])) else {
                    return false;
                };
                let Some(d) = u64::try_from(delta).ok().and_then(|d| off.checked_add(d)) else {
                    return false;
                };
                off = d;
                cur = ValueId::new(pops[0]);
            }
            Opcode::Bitcast if !pops.is_empty() => {
                cur = ValueId::new(pops[0]);
            }
            _ => return false,
        }
    }
    false
}

/// Follows up to 4 trivial jump-only blocks (containing at most `LifetimeStart`/`LifetimeEnd` + `Jump`).
/// Returns `(dest_bb, entering_pred)` where `entering_pred` is the immediate predecessor of `dest_bb`
/// along the followed jump chain.
fn follow_empty_jumps(func: &Function, mut pred: BlockId, mut bb: BlockId) -> (BlockId, BlockId) {
    for _ in 0..4 {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            break;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Jump {
            break;
        }
        let only_trivial = func.block_insts(bb).all(|iid| {
            iid == last
                || matches!(
                    func.insts[iid.index()].op,
                    Opcode::LifetimeStart | Opcode::LifetimeEnd
                )
        });
        if !only_trivial {
            break;
        }
        let Some(&next_raw) = func.inst_raw_operands(&term).first() else {
            break;
        };
        let next = BlockId::new(next_raw);
        if next == bb {
            break;
        }
        pred = bb;
        bb = next;
    }
    (bb, pred)
}

/// Checks if a block `arm` only executes pure/address/const/lifetime ops plus at most matched
/// `grow`/`dealloc` calls and transfers straight to `target` (or another guarded dealloc branch
/// whose merge is `target`). Returns `(merge_bb, entering_preds)`.
fn arm_only_guards_internal_ops(
    func: &Function,
    arm: BlockId,
    allowed_calls: &FxHashSet<InstId>,
    tracked_vals: &FxHashSet<ValueId>,
    dead_vals: &FxHashSet<ValueId>,
    depth: u32,
) -> Option<(BlockId, Vec<BlockId>)> {
    if depth == 0 {
        return None;
    }
    let last = func.blocks[arm.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    for iid in func.block_insts(arm) {
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Phi
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::Shl
            | Opcode::Mul
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Load => {
                // `Load` only allowed if non-volatile and any uses are tracked/dead/internal.
                if inst.op == Opcode::Load {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    if inst.result.is_valid()
                        && !tracked_vals.contains(&inst.result)
                        && !dead_vals.contains(&inst.result)
                    {
                        let ok = func.block_insts(arm).all(|u| {
                            let ui = func.insts[u.index()];
                            !inst_uses_val(func, &ui, inst.result)
                                || allowed_calls.contains(&u)
                                || matches!(
                                    ui.op,
                                    Opcode::ICmp | Opcode::Shl | Opcode::Mul | Opcode::Phi
                                )
                        });
                        if !ok {
                            return None;
                        }
                    }
                }
            }
            Opcode::Call if allowed_calls.contains(&iid) => {}
            _ => return None,
        }
    }
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Jump => func.inst_raw_operands(&term).first().map(|&b| {
            let (dest, pred) = follow_empty_jumps(func, arm, BlockId::new(b));
            (dest, vec![pred])
        }),
        Opcode::Invoke if allowed_calls.contains(&last) => {
            func.inst_raw_operands(&term).first().map(|&b| {
                let (dest, pred) = follow_empty_jumps(func, arm, BlockId::new(b));
                (dest, vec![pred])
            })
        }
        Opcode::Branch => {
            let ops = func.inst_raw_operands(&term);
            if ops.len() < 3 {
                return None;
            }
            let (t_bb, t_pred) = follow_empty_jumps(func, arm, BlockId::new(ops[1]));
            let (f_bb, f_pred) = follow_empty_jumps(func, arm, BlockId::new(ops[2]));
            if let Some((mt, mut t_preds)) = arm_only_guards_internal_ops(
                func,
                t_bb,
                allowed_calls,
                tracked_vals,
                dead_vals,
                depth - 1,
            ) && mt == f_bb
            {
                t_preds.push(f_pred);
                return Some((f_bb, t_preds));
            }
            if let Some((mf, mut f_preds)) = arm_only_guards_internal_ops(
                func,
                f_bb,
                allowed_calls,
                tracked_vals,
                dead_vals,
                depth - 1,
            ) && mf == t_bb
            {
                f_preds.push(t_pred);
                return Some((t_bb, f_preds));
            }
            let (mt, mut t_preds) = arm_only_guards_internal_ops(
                func,
                t_bb,
                allowed_calls,
                tracked_vals,
                dead_vals,
                depth - 1,
            )?;
            let (mf, f_preds) = arm_only_guards_internal_ops(
                func,
                f_bb,
                allowed_calls,
                tracked_vals,
                dead_vals,
                depth - 1,
            )?;
            if mt == mf {
                t_preds.extend(f_preds);
                Some((mt, t_preds))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Checks that an `ICmp` on a tracked `cap` value only drives internal `grow`/`dealloc` guard
/// branches (whose two arms converge without differing on any observable side effect or non-dead Phi).
fn cap_icmp_only_guards_internal_branch(
    func: &Function,
    live_insts: &[InstId],
    cmp_val: ValueId,
    tracked: &FxHashSet<ValueId>,
    dead_vals: &FxHashSet<ValueId>,
    allowed_calls: &FxHashSet<InstId>,
) -> bool {
    let mut saw_branch = false;
    for &uid in live_insts {
        let uinst = func.insts[uid.index()];
        if !inst_uses_val(func, &uinst, cmp_val) {
            continue;
        }
        if uinst.op != Opcode::Branch {
            return false;
        }
        let branch_bb = func.inst_links[uid.index()].block;
        let ops = func.inst_raw_operands(&uinst);
        if ops.len() < 3 {
            return false;
        }
        let (t_bb, t_pred) = follow_empty_jumps(func, branch_bb, BlockId::new(ops[1]));
        let (f_bb, f_pred) = follow_empty_jumps(func, branch_bb, BlockId::new(ops[2]));
        let merge_info = if let Some((mt, t_preds)) =
            arm_only_guards_internal_ops(func, t_bb, allowed_calls, tracked, dead_vals, 4)
            && mt == f_bb
        {
            Some((f_bb, t_preds, vec![f_pred]))
        } else if let Some((mf, f_preds)) =
            arm_only_guards_internal_ops(func, f_bb, allowed_calls, tracked, dead_vals, 4)
            && mf == t_bb
        {
            Some((t_bb, vec![t_pred], f_preds))
        } else if let (Some((mt, t_preds)), Some((mf, f_preds))) = (
            arm_only_guards_internal_ops(func, t_bb, allowed_calls, tracked, dead_vals, 4),
            arm_only_guards_internal_ops(func, f_bb, allowed_calls, tracked, dead_vals, 4),
        ) && mt == mf
        {
            Some((mt, t_preds, f_preds))
        } else {
            None
        };
        let Some((merge_bb, t_preds, f_preds)) = merge_info else {
            return false;
        };
        // Every Phi in `merge_bb` must either be tracked/dead/internal OR receive the exact same
        // incoming value from both sides of the branch (so the `cap` condition never affects it).
        for pid in func
            .block_insts(merge_bb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        {
            let pinst = func.insts[pid.index()];
            let pres = pinst.result;
            if !pres.is_valid() || tracked.contains(&pres) || dead_vals.contains(&pres) {
                continue;
            }
            let only_internal = live_insts.iter().all(|&id| {
                let ui = func.insts[id.index()];
                !inst_uses_val(func, &ui, pres) || allowed_calls.contains(&id)
            });
            if only_internal {
                continue;
            }
            // Check whether every incoming edge from `t_preds` and `f_preds` carries the exact
            // same value (e.g., an outer loop header Phi untouched by either arm).
            let mut common_val: Option<ValueId> = None;
            let mut matched_t = 0usize;
            let mut matched_f = 0usize;
            let mut differs = false;
            for (inc_bb, inc_v) in func.phi_incomings(&pinst) {
                let in_t = t_preds.contains(&inc_bb);
                let in_f = f_preds.contains(&inc_bb);
                if in_t || in_f {
                    if in_t {
                        matched_t += 1;
                    }
                    if in_f {
                        matched_f += 1;
                    }
                    match common_val {
                        None => common_val = Some(inc_v),
                        Some(prev) if prev != inc_v => {
                            differs = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            if differs || matched_t == 0 || matched_f == 0 {
                return false;
            }
        }
        saw_branch = true;
    }
    saw_branch
}

fn verify_cap_values_internal(
    func: &Function,
    live_insts: &[InstId],
    cap_loads: &[ValueId],
    dead_vals: &FxHashSet<ValueId>,
    dealloc_set: &FxHashSet<InstId>,
    grow_set: &FxHashSet<InstId>,
) -> bool {
    let allowed_calls: FxHashSet<InstId> = dealloc_set.union(grow_set).copied().collect();
    let mut tracked: FxHashSet<ValueId> = cap_loads.iter().copied().collect();
    let mut icmp_vals: Vec<ValueId> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| tracked.contains(&u)) {
                continue;
            }
            match inst.op {
                Opcode::ICmp => {
                    if inst.result.is_valid() && !icmp_vals.contains(&inst.result) {
                        icmp_vals.push(inst.result);
                    }
                }
                Opcode::Phi | Opcode::Select | Opcode::Shl | Opcode::Mul => {
                    if inst.result.is_valid() && tracked.insert(inst.result) {
                        changed = true;
                    }
                }
                Opcode::Call | Opcode::Invoke if dealloc_set.contains(&iid) => {}
                _ => return false,
            }
        }
    }
    // Every `ICmp` fed by `cap` must ONLY gate internal `grow`/`dealloc` guard branches
    // (never observable branches/returns/stores!).
    for cmp_val in icmp_vals {
        if !cap_icmp_only_guards_internal_branch(
            func,
            live_insts,
            cmp_val,
            &tracked,
            dead_vals,
            &allowed_calls,
        ) {
            return false;
        }
    }
    true
}

/// Verifies that `VecDeque` `cap` loads inside `L` are never observed by user code (only used in
/// exact ring-buffer index wrap `select(idx >= cap, idx - cap, idx)` feeding `slot + 16` or buffer
/// indexing, `grow` guards, or `dealloc`).
fn verify_vecdeque_cap_internal(
    func: &Function,
    live_insts: &[InstId],
    cap_loads: &FxHashSet<ValueId>,
    ptr_off: &FxHashMap<ValueId, u64>,
    ptr_loads: &FxHashSet<ValueId>,
    dealloc_set: &FxHashSet<InstId>,
    grow_set: &FxHashSet<InstId>,
) -> bool {
    let allowed_calls: FxHashSet<InstId> = dealloc_set.union(grow_set).copied().collect();
    let mut tracked: FxHashSet<ValueId> = cap_loads.clone();
    // `wrap_subs`: maps `sub_res -> (idx_val, cap_val)` for `sub(idx, cap)`.
    let mut wrap_subs: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut cmp_vals: Vec<ValueId> = Vec::new();

    let mut changed = true;
    while changed {
        changed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| tracked.contains(&u)) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::ICmp => {
                    if inst.result.is_valid() && !cmp_vals.contains(&inst.result) {
                        cmp_vals.push(inst.result);
                    }
                }
                Opcode::Sub if ops.len() >= 2 && tracked.contains(&ValueId::new(ops[1])) => {
                    // `idx - cap` for ring-buffer wraparound; must only feed a verified wrap `Select`.
                    if inst.result.is_valid() {
                        let idx_v = ValueId::new(ops[0]);
                        let cap_v = ValueId::new(ops[1]);
                        if tracked.contains(&idx_v) {
                            return false;
                        }
                        wrap_subs.insert(inst.result, (idx_v, cap_v));
                    }
                }
                Opcode::Phi | Opcode::Shl | Opcode::Mul => {
                    if inst.result.is_valid() && tracked.insert(inst.result) {
                        changed = true;
                    }
                }
                Opcode::Call | Opcode::Invoke if dealloc_set.contains(&iid) => {}
                _ => return false,
            }
        }
    }

    // Helper: checks that `sel` is an exact ring-buffer wrap:
    //   `if idx >= cap { idx - cap } else { idx }`
    let is_exact_wrap_select = |sel_inst: &Inst| -> bool {
        if sel_inst.op != Opcode::Select {
            return false;
        }
        let uops = func.inst_raw_operands(sel_inst);
        if uops.len() < 3 {
            return false;
        }
        let cond_v = ValueId::new(uops[0]);
        let true_v = ValueId::new(uops[1]);
        let false_v = ValueId::new(uops[2]);
        let Some(cmeta) = func.value_meta(cond_v) else {
            return false;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(&cinst) = func.insts.get(cmeta.def as usize) else {
            return false;
        };
        if cinst.op != Opcode::ICmp {
            return false;
        }
        let Some(pred) = ICmpPred::from_u16(cinst.aux) else {
            return false;
        };
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            return false;
        }
        let (clhs, crhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        // Case A: `true_v == sub(idx, cap)` and `false_v == idx` -> cond must mean `idx >= cap`.
        if let Some(&(idx_v, cap_v)) = wrap_subs.get(&true_v)
            && false_v == idx_v
        {
            return (clhs == idx_v && crhs == cap_v && pred == ICmpPred::Uge)
                || (clhs == cap_v && crhs == idx_v && pred == ICmpPred::Ule);
        }
        // Case B: `false_v == sub(idx, cap)` and `true_v == idx` -> cond must mean `idx < cap`.
        if let Some(&(idx_v, cap_v)) = wrap_subs.get(&false_v)
            && true_v == idx_v
        {
            return (clhs == idx_v && crhs == cap_v && pred == ICmpPred::Ult)
                || (clhs == cap_v && crhs == idx_v && pred == ICmpPred::Ugt);
        }
        false
    };

    // Verify every `wrap_sub` is ONLY used inside an exact wrap `Select`, and collect those results.
    let mut wrap_results: FxHashSet<ValueId> = FxHashSet::default();
    for &sub_v in wrap_subs.keys() {
        for &uid in live_insts {
            let uinst = func.insts[uid.index()];
            if !inst_uses_val(func, &uinst, sub_v) {
                continue;
            }
            if !is_exact_wrap_select(&uinst) || !uinst.result.is_valid() {
                return false;
            }
            wrap_results.insert(uinst.result);
        }
    }

    // Verify every `cmp_val` ONLY feeds an exact ring-buffer wrap `Select` OR an internal
    // `grow`/`dealloc` guard `Branch`!
    for cmp_v in cmp_vals {
        let mut all_ok = true;
        for &uid in live_insts {
            let uinst = func.insts[uid.index()];
            if !inst_uses_val(func, &uinst, cmp_v) {
                continue;
            }
            match uinst.op {
                Opcode::Select => {
                    if !is_exact_wrap_select(&uinst) || !uinst.result.is_valid() {
                        all_ok = false;
                        break;
                    }
                    wrap_results.insert(uinst.result);
                }
                Opcode::Branch => {
                    let empty_dead = FxHashSet::default();
                    if !cap_icmp_only_guards_internal_branch(
                        func,
                        live_insts,
                        cmp_v,
                        &tracked,
                        &empty_dead,
                        &allowed_calls,
                    ) {
                        all_ok = false;
                        break;
                    }
                }
                _ => {
                    all_ok = false;
                    break;
                }
            }
        }
        if !all_ok {
            return false;
        }
    }

    // Verify wrapped ring-buffer indices never escape: they may only store back to `slot + 16`
    // (`head`) or scale/offset `slot`'s own buffer pointer!
    let mut buf_ptrs: FxHashSet<ValueId> = ptr_loads.clone();
    let mut bp_changed = true;
    while bp_changed {
        bp_changed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || buf_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Bitcast if !ops.is_empty() && buf_ptrs.contains(&ValueId::new(ops[0])) => {
                    buf_ptrs.insert(inst.result);
                    bp_changed = true;
                }
                Opcode::Phi => {
                    let incs = func.phi_incomings(&inst);
                    if incs.iter().any(|&(_, v)| buf_ptrs.contains(&v))
                        && incs.iter().all(|&(_, v)| {
                            buf_ptrs.contains(&v) || is_const_dangling_or_null_ptr(func, v)
                        })
                    {
                        buf_ptrs.insert(inst.result);
                        bp_changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    let mut idx_tracked: FxHashSet<ValueId> = wrap_results;
    let mut idx_changed = true;
    while idx_changed {
        idx_changed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| idx_tracked.contains(&u)) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store if ops.len() >= 2 => {
                    if ptr_off.get(&ValueId::new(ops[0])) != Some(&16)
                        || !idx_tracked.contains(&ValueId::new(ops[1]))
                    {
                        return false;
                    }
                }
                Opcode::Shl | Opcode::Mul if ops.len() >= 2 && inst.result.is_valid() => {
                    let other = if idx_tracked.contains(&ValueId::new(ops[0])) {
                        ValueId::new(ops[1])
                    } else {
                        ValueId::new(ops[0])
                    };
                    if const_int_of(func, other).is_none() {
                        return false;
                    }
                    if idx_tracked.insert(inst.result) {
                        idx_changed = true;
                    }
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if !buf_ptrs.contains(&ValueId::new(ops[0]))
                        || !idx_tracked.contains(&ValueId::new(ops[1]))
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

// ===========================================================================
// 3A. Loop-Scoped VecDeque Scratch Buffer Reuse
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn hoist_loop_vecdeque_scratch(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut changed = false;
    for lp in &loops.loops {
        let Some((ph, exit_bb)) = simple_loop_ph_and_exit(func, cfg_info, lp) else {
            continue;
        };
        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

        for si in 0..func.slots.len() {
            let slot = SlotId::from_usize(si);
            if func.slots[si].scalable || func.slots[si].size != 32 || func.slots[si].align < 8 {
                continue;
            }
            if try_hoist_vecdeque_slot_in_loop(
                func,
                module,
                summary,
                effects,
                cfg_info,
                dom,
                lp,
                &loop_blocks,
                ph,
                exit_bb,
                slot,
            ) {
                changed = true;
                // Recompute on next pass if another slot exists to keep CFG/dom clean.
                return changed;
            }
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn try_hoist_vecdeque_slot_in_loop(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    _lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    ph: BlockId,
    exit_bb: BlockId,
    slot: SlotId,
) -> bool {
    let live_insts = collect_live_insts(func);

    // 1. Collect all constant-offset pointers into `slot` ({0: cap, 8: ptr, 16: head, 24: len}).
    let mut ptr_off: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_off.insert(inst.result, 0);
        }
    }
    if ptr_off.is_empty() {
        return false;
    }

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || ptr_off.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset
                && ops.len() >= 2
                && let Some(&base_off) = ptr_off.get(&ValueId::new(ops[0]))
            {
                let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return false;
                };
                let Some(new_off) =
                    u64::try_from(delta).ok().and_then(|d| base_off.checked_add(d))
                else {
                    return false;
                };
                if !matches!(new_off, 0 | 8 | 16 | 24) {
                    return false;
                }
                ptr_off.insert(inst.result, new_off);
                progress = true;
            }
        }
    }

    // 2. Inspect every use of `slot` across the whole function.
    //    Outside `loop_blocks`: ONLY allow `is_buffer_only_drop_glue(slot)` in unwind blocks
    //    or pure `AddrOfSlot`/`PtrOffset` definitions hoisted into preheader/entry!
    let mut in_loop_use_bbs: Vec<BlockId> = Vec::new();
    let mut lifetime_starts_in_loop: Vec<InstId> = Vec::new();
    let mut lifetime_ends_in_loop: Vec<InstId> = Vec::new();
    let mut ptr_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut cap_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut init_zero_cap: Vec<(BlockId, InstId)> = Vec::new();
    let mut init_dangling_ptr: Vec<(BlockId, InstId, u128)> = Vec::new();
    let mut init_memsets: Vec<(BlockId, InstId)> = Vec::new();
    let mut grow_calls_in_loop: Vec<(BlockId, InstId)> = Vec::new();

    let mut outside_drop_bbs: FxHashSet<BlockId> = FxHashSet::default();

    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);

        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            if ops.first().copied() == Some(slot.raw()) {
                if !loop_blocks.contains(&bb) {
                    return false;
                }
                if inst.op == Opcode::LifetimeStart {
                    lifetime_starts_in_loop.push(iid);
                } else {
                    lifetime_ends_in_loop.push(iid);
                    in_loop_use_bbs.push(bb);
                }
            }
            continue;
        }

        if !inst_uses_any(func, &inst, |u| ptr_off.contains_key(&u)) {
            continue;
        }
        // Pure address definitions outside the loop (e.g. hoisted into preheader) are fine.
        if matches!(inst.op, Opcode::PtrOffset) && ptr_off.contains_key(&inst.result) {
            continue;
        }

        if !loop_blocks.contains(&bb) {
            // Outside the loop: ONLY allow `is_buffer_only_drop_glue(slot)` in non-reentering unwind blocks!
            if matches!(inst.op, Opcode::Call | Opcode::Invoke)
                && let args = call_arg_slice(func, &inst)
                && args.len() == 1
                && ptr_off.get(&ValueId::new(args[0])) == Some(&0)
                && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let CallTarget::Direct(callee_id) = cd.target
                && check_buffer_only_drop_glue(module, summary, callee_id)
            {
                outside_drop_bbs.insert(bb);
                continue;
            }
            return false;
        }

        in_loop_use_bbs.push(bb);
        match inst.op {
            Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                if ptr_off.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(l, _)| l) != Some(32)
                {
                    return false;
                }
                init_memsets.push((bb, iid));
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let Some(&off) = ptr_off.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                if !inst.result.is_valid() {
                    return false;
                }
                let ty = func.value_type(inst.result);
                match off {
                    0 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                        cap_loads_in_loop.insert(inst.result);
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_loads_in_loop.insert(inst.result);
                    }
                    16 | 24 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_off.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_off.get(&dst) else {
                    return false;
                };
                let ty = func.value_type(val);
                match off {
                    0 => {
                        if ty != Some(TypeId::I64)
                            || const_int_of(func, val).map(|(b, _)| b) != Some(0)
                        {
                            return false;
                        }
                        init_zero_cap.push((bb, iid));
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        let Some(align_c) = const_dangling_ptr_align(func, val) else {
                            return false;
                        };
                        init_dangling_ptr.push((bb, iid, align_c));
                    }
                    16 | 24 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            Opcode::Call | Opcode::Invoke => {
                if inst.op == Opcode::Invoke
                    && (ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]))
                {
                    return false;
                }
                let args = call_arg_slice(func, &inst);
                if args.len() != 1 || ptr_off.get(&ValueId::new(args[0])) != Some(&0) {
                    return false;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    return false;
                };
                if check_vecdeque_grow(module, summary, callee_id) {
                    grow_calls_in_loop.push((bb, iid));
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }

    // Must have exactly one init site `(init_bb)` setting cap=0, ptr=dangling that dominates
    // every other use of `slot` inside `loop_blocks`.
    if init_zero_cap.len() != 1 || init_dangling_ptr.len() != 1 {
        return false;
    }
    let (init_bb, init_cap_iid) = init_zero_cap[0];
    let (ptr_bb, init_ptr_iid, elem_align) = init_dangling_ptr[0];
    if ptr_bb != init_bb || !elem_align.is_power_of_two() {
        return false;
    }
    if !in_loop_use_bbs.iter().all(|&b| dom.dominates(init_bb, b)) {
        return false;
    }
    if !lifetime_starts_in_loop.iter().all(|&iid| {
        let lbb = func.inst_links[iid.index()].block;
        dom.dominates(lbb, init_bb) || dom.dominates(init_bb, lbb)
    }) {
        return false;
    }
    // Every memset on `slot` must also be in `init_bb`.
    if init_memsets.iter().any(|&(b, _)| b != init_bb) {
        return false;
    }
    // Every `head` and `len` must be explicitly reset to 0 in `init_bb` BEFORE any read of
    // `head`/`len` or any `grow` call in `init_bb` (so deleting `init_memsets` cannot expose
    // stale `head`/`len` from the previous iteration).
    let mut resets_head = false;
    let mut resets_len = false;
    for iid in func.block_insts(init_bb) {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                if ptr_off.get(&ValueId::new(ops[0])) == Some(&16) && !resets_head {
                    return false;
                }
                if ptr_off.get(&ValueId::new(ops[0])) == Some(&24) && !resets_len {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let args = call_arg_slice(func, &inst);
                if args.iter().any(|&w| ptr_off.contains_key(&ValueId::new(w)))
                    && (!resets_head || !resets_len)
                {
                    return false;
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                let dst_off = ptr_off.get(&ValueId::new(ops[0])).copied();
                let is_zero = const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) == Some(0);
                if dst_off == Some(16) && is_zero {
                    resets_head = true;
                } else if dst_off == Some(24) && is_zero {
                    resets_len = true;
                }
            }
            _ => {}
        }
    }
    if !resets_head || !resets_len {
        return false;
    }

    // 3. Find all `___rust_dealloc` calls inside `loop_blocks` freeing `slot`'s buffer pointer,
    //    and verify consistent `(dealloc_fid, elem_shift, elem_align)`.
    let mut dealloc_ptr_vals: FxHashSet<ValueId> = ptr_loads_in_loop.clone();
    let mut grown = true;
    while grown {
        grown = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || dealloc_ptr_vals.contains(&inst.result) {
                continue;
            }
            if inst.op == Opcode::Phi {
                let mut any_in = false;
                let mut all_ok = true;
                for (_, inc) in func.phi_incomings(&inst) {
                    if dealloc_ptr_vals.contains(&inc) {
                        any_in = true;
                    } else if !is_const_dangling_or_null_ptr(func, inc) {
                        all_ok = false;
                        break;
                    }
                }
                if any_in && all_ok {
                    dealloc_ptr_vals.insert(inst.result);
                    grown = true;
                }
            }
        }
    }

    let mut dealloc_iids: Vec<InstId> = Vec::new();
    let mut dealloc_fid_opt: Option<FuncId> = None;
    let mut elem_shift_opt: Option<u64> = None;
    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !loop_blocks.contains(&bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(callee_id) = cd.target else {
            continue;
        };
        if classify_callee_allocator(module, callee_id) != Some(AllocatorKind::Dealloc) {
            continue;
        }
        let args = call_arg_slice(func, &inst);
        if args.len() != 3 || !dealloc_ptr_vals.contains(&ValueId::new(args[0])) {
            continue;
        }
        let Some(shift) = match_cap_byte_shift(func, ValueId::new(args[1]), &cap_loads_in_loop)
        else {
            return false;
        };
        if !val_is_const_or_phi_of_const(func, ValueId::new(args[2]), elem_align) {
            return false;
        }
        if let Some(prev_f) = dealloc_fid_opt
            && prev_f != callee_id
        {
            return false;
        }
        if let Some(prev_s) = elem_shift_opt
            && prev_s != shift
        {
            return false;
        }
        dealloc_fid_opt = Some(callee_id);
        elem_shift_opt = Some(shift);
        dealloc_iids.push(iid);
    }

    let (Some(dealloc_fid), Some(elem_shift)) = (dealloc_fid_opt, elem_shift_opt) else {
        return false;
    };

    // Check `init_grows` BEFORE any IR mutation!
    let init_grows: Vec<InstId> = grow_calls_in_loop
        .iter()
        .filter(|&&(b, _)| b == init_bb)
        .map(|&(_, id)| id)
        .collect();
    if init_grows.len() > 1 {
        return false;
    }

    // Verify `cap` is never observed by user code (e.g. `sum += q.capacity()`).
    let dealloc_set: FxHashSet<InstId> = dealloc_iids.iter().copied().collect();
    let grow_set: FxHashSet<InstId> = grow_calls_in_loop.iter().map(|&(_, id)| id).collect();
    if !verify_vecdeque_cap_internal(
        func,
        &live_insts,
        &cap_loads_in_loop,
        &ptr_off,
        &ptr_loads_in_loop,
        &dealloc_set,
        &grow_set,
    ) {
        return false;
    }

    // Verify outside-loop `drop_glue(slot)` pads cannot re-enter `L` or `exit_bb`.
    for &db in &outside_drop_bbs {
        if can_reach_loop_or_exit(cfg_info, db, loop_blocks, exit_bb) {
            return false;
        }
    }

    // Compute the subset of `loop_blocks` where `slot` may hold a live in-use VecDeque
    // (reachable from `init_bb` inside `loop_blocks` without crossing a `dealloc` block or
    // looping back to `_lp.header`). Pre-call drains on normal-returning calls are ONLY sound
    // outside `live_slot_bbs` (or inside diverging blocks ending in `Unreachable`/`Trap`).
    let dealloc_bbs: FxHashSet<BlockId> = dealloc_iids
        .iter()
        .map(|&id| func.inst_links[id.index()].block)
        .collect();
    let mut live_slot_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut live_work: Vec<BlockId> = vec![init_bb];
    while let Some(cur) = live_work.pop() {
        if !live_slot_bbs.insert(cur) {
            continue;
        }
        if dealloc_bbs.contains(&cur) {
            continue;
        }
        for &s in cfg_info.succs(cur) {
            if s != _lp.header && loop_blocks.contains(&s) && !live_slot_bbs.contains(&s) {
                live_work.push(s);
            }
        }
    }

    // Collect every unwind `LandingPad` and potentially-unwinding non-Invoke `Call` across ALL
    // blocks in `loop_blocks` so hoisting `slot` never leaks on unwind (even before `init_bb`
    // or after `dealloc` on iteration 1+).
    let mut extra_unwind_pads: Vec<BlockId> = Vec::new();
    let mut pad_seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut pre_call_drains: Vec<InstId> = Vec::new();
    let mut drain_seen: FxHashSet<InstId> = FxHashSet::default();
    for &bb in loop_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Invoke => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]) {
                        return false;
                    }
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        return false;
                    };
                    let is_safe_nounwind = match cd.target {
                        CallTarget::Direct(cid) => {
                            classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc)
                                || effects.and_then(|m| m.get(&cid)).is_some_and(|s| s.nounwind)
                        }
                        _ => false,
                    };
                    if is_safe_nounwind {
                        continue;
                    }
                    let u_bb = BlockId::new(ops[1]);
                    if !u_bb.is_valid()
                        || find_cleanup_landingpad_inst(func, u_bb).is_none()
                        || can_reach_loop_or_exit(cfg_info, u_bb, loop_blocks, exit_bb)
                    {
                        return false;
                    }
                    if !unwind_chain_drops_slot(func, u_bb, &outside_drop_bbs)
                        && pad_seen.insert(u_bb)
                    {
                        extra_unwind_pads.push(u_bb);
                    }
                }
                Opcode::Call => {
                    let eff = classify_inst_effect(func, &inst, effects);
                    if eff < EffectKind::MayTrap || grow_set.contains(&iid) {
                        continue;
                    }
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(cid) = cd.target
                        && matches!(
                            classify_callee_allocator(module, cid),
                            Some(
                                AllocatorKind::Dealloc
                                    | AllocatorKind::Alloc
                                    | AllocatorKind::AllocZeroed
                                    | AllocatorKind::Realloc
                            )
                        )
                    {
                        continue;
                    }
                    if bb == init_bb || pre_call_drains.len() >= 12 {
                        return false;
                    }
                    let last = func.blocks[bb.index()].last_inst;
                    let is_tail_diverging = last.is_valid()
                        && func.inst_links[iid.index()].next == last
                        && matches!(
                            func.insts[last.index()].op,
                            Opcode::Unreachable | Opcode::Trap | Opcode::Resume
                        );
                    // Never free `slot` before a call while `slot` is live unless `iid` is
                    // immediately followed by `Unreachable`/`Trap`/`Resume` (no subsequent reads!).
                    if !is_tail_diverging && live_slot_bbs.contains(&bb) {
                        return false;
                    }
                    if drain_seen.insert(iid) {
                        pre_call_drains.push(iid);
                    }
                }
                Opcode::IndirectCall | Opcode::TailCall => {
                    if classify_inst_effect(func, &inst, effects) >= EffectKind::MayTrap {
                        return false;
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr
                    if func
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_none_or(|a| a.options.may_unwind) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }

    // 4. All soundness checks passed! Apply rewrite:
    //    (a) Initialize `slot` once at `bb0` (when extra shared unwind pads exist) or `preheader`.
    let init_before = if extra_unwind_pads.is_empty() {
        func.blocks[ph.index()].last_inst
    } else {
        func.blocks[0].first_inst
    };
    if !init_before.is_valid() {
        return false;
    }
    let ph_slot = insert_slot_addr_before(func, init_before, slot);
    insert_lifetime_before(func, init_before, Opcode::LifetimeStart, slot);
    let c0 = insert_const_int_before(func, init_before, TypeId::I64, 0);
    let c8 = insert_const_int_before(func, init_before, TypeId::I64, 8);
    let c16 = insert_const_int_before(func, init_before, TypeId::I64, 16);
    let c24 = insert_const_int_before(func, init_before, TypeId::I64, 24);
    let c_align = insert_const_int_before(func, init_before, TypeId::I64, elem_align);
    let c_dangling = insert_unary_before(func, init_before, Opcode::IntToPtr, TypeId::PTR, c_align);
    let p_ptr = insert_binop_before(func, init_before, Opcode::PtrOffset, TypeId::PTR, ph_slot, c8);
    let p_head =
        insert_binop_before(func, init_before, Opcode::PtrOffset, TypeId::PTR, ph_slot, c16);
    let p_len =
        insert_binop_before(func, init_before, Opcode::PtrOffset, TypeId::PTR, ph_slot, c24);
    insert_store_before(func, init_before, ph_slot, c0, 8);
    insert_store_before(func, init_before, p_ptr, c_dangling, 8);
    insert_store_before(func, init_before, p_head, c0, 8);
    insert_store_before(func, init_before, p_len, c0, 8);

    //    (b) In `init_bb`, remove `LifetimeStart`, `Memset`, `cap = 0`, `ptr = dangling`.
    for iid in lifetime_starts_in_loop {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }
    for (_, iid) in init_memsets {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }
    unlink_inst_clean(func, init_cap_iid);
    unlink_inst_clean(func, init_ptr_iid);

    //    If `init_bb` contains an unconditional `VecDeque::grow(slot)` (`Call` or `Invoke`),
    //    guard it with `cap == 0` so retained capacity skips growth on iterations 1..N!
    if let Some(&init_grow_iid) = init_grows.first() {
        guard_initial_grow_on_zero_cap(func, init_bb, init_grow_iid, slot);
    }
    //    Mark remaining guarded slow-path `VecDeque::grow` blocks inside `loop_blocks` cold so
    //    backend layout sinks them out of inner loops (and pre-call drain preserves `cold`).
    for &(g_bb, _) in &grow_calls_in_loop {
        if g_bb != init_bb && g_bb != _lp.header && g_bb.raw() != 0 {
            func.blocks[g_bb.index()].cold = true;
        }
    }

    //    (c) Neutralize per-iteration `dealloc` and `LifetimeEnd` inside `loop_blocks`.
    for iid in dealloc_iids {
        if func.inst_links[iid.index()].block.is_valid() {
            neutralize_void_call_or_invoke(func, iid);
        }
    }
    for iid in lifetime_ends_in_loop {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }

    //    (d) Emit single conditional dealloc + cap zeroing + `LifetimeEnd` before `exit_bb`.
    let exit_pre_bb = func.create_block();
    let exit_free_bb = func.create_block();
    let exit_done_bb = func.create_block();
    func.blocks[exit_free_bb.index()].cold = true;
    retarget_dedicated_exit(func, exit_bb, exit_pre_bb);

    let ex_slot = append_slot_addr(func, exit_pre_bb, slot);
    let ex_cap = append_load(func, exit_pre_bb, ex_slot, TypeId::I64, 8);
    let ex_zero = append_const_int(func, exit_pre_bb, TypeId::I64, 0);
    let ex_is_zero = append_icmp(func, exit_pre_bb, ICmpPred::Eq, ex_cap, ex_zero);
    append_branch(func, exit_pre_bb, ex_is_zero, exit_done_bb, exit_free_bb);

    let f_c8 = append_const_int(func, exit_free_bb, TypeId::I64, 8);
    let f_p_ptr = append_binop(func, exit_free_bb, Opcode::PtrOffset, TypeId::PTR, ex_slot, f_c8);
    let f_ptr = append_load(func, exit_free_bb, f_p_ptr, TypeId::PTR, 8);
    let f_bytes = if elem_shift == 0 {
        ex_cap
    } else {
        let sh = append_const_int(func, exit_free_bb, TypeId::I64, u128::from(elem_shift));
        append_binop(func, exit_free_bb, Opcode::Shl, TypeId::I64, ex_cap, sh)
    };
    let f_align = append_const_int(func, exit_free_bb, TypeId::I64, elem_align);
    append_direct_void_call(func, exit_free_bb, dealloc_fid, &[f_ptr, f_bytes, f_align]);
    let f_zero = append_const_int(func, exit_free_bb, TypeId::I64, 0);
    append_store(func, exit_free_bb, ex_slot, f_zero, 8);
    append_jump(func, exit_free_bb, exit_done_bb);

    append_lifetime(func, exit_done_bb, Opcode::LifetimeEnd, slot);
    append_jump(func, exit_done_bb, exit_bb);

    //    (e) Emit conditional free + cap=0 on extra unwind landing pads and pre-call drains.
    for u_bb in extra_unwind_pads {
        insert_landingpad_vecdeque_free(func, u_bb, slot, elem_shift, elem_align, dealloc_fid);
    }
    for call_iid in pre_call_drains {
        insert_pre_call_vecdeque_free(func, call_iid, slot, elem_shift, elem_align, dealloc_fid);
    }

    true
}

fn can_reach_loop_or_exit(
    cfg_info: &CfgInfo,
    start: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    exit_bb: BlockId,
) -> bool {
    let mut work = vec![start];
    let mut seen: FxHashSet<BlockId> = FxHashSet::default();
    seen.insert(start);
    while let Some(b) = work.pop() {
        if loop_blocks.contains(&b) || b == exit_bb {
            return true;
        }
        for &s in cfg_info.succs(b) {
            if seen.insert(s) {
                work.push(s);
            }
        }
    }
    false
}

fn unwind_chain_drops_slot(
    func: &Function,
    mut cur: BlockId,
    outside_drop_bbs: &FxHashSet<BlockId>,
) -> bool {
    let mut seen: FxHashSet<BlockId> = FxHashSet::default();
    for _ in 0..8 {
        if !seen.insert(cur) {
            return false;
        }
        if outside_drop_bbs.contains(&cur) {
            return true;
        }
        let last = func.blocks[cur.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Jump => {
                if let Some(&n) = func.inst_raw_operands(&term).first() {
                    cur = BlockId::new(n);
                } else {
                    return false;
                }
            }
            Opcode::Invoke => {
                // Only advance if normal target is deterministic cleanup chain.
                if let Some(&n) = func.inst_raw_operands(&term).first() {
                    cur = BlockId::new(n);
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    false
}

fn insert_pre_call_vecdeque_free(
    func: &mut Function,
    call_iid: InstId,
    slot: SlotId,
    elem_shift: u64,
    elem_align: u128,
    dealloc_fid: FuncId,
) {
    let bb = func.inst_links[call_iid.index()].block;
    if bb.is_invalid() {
        return;
    }
    let free_bb = func.create_block();
    let cont_bb = func.create_block();
    func.blocks[free_bb.index()].cold = true;
    func.blocks[cont_bb.index()].cold = func.blocks[bb.index()].cold;
    func.blocks[cont_bb.index()].region = func.blocks[bb.index()].region;
    for entry in &mut func.branch_weights {
        if entry.0 == bb {
            entry.0 = cont_bb;
        }
    }
    let mut tail = Vec::new();
    let mut cur = call_iid;
    while cur.is_valid() {
        tail.push(cur);
        cur = func.inst_links[cur.index()].next;
    }
    for iid in tail {
        func.unlink_inst(iid);
        append_existing_inst(func, cont_bb, iid);
    }
    let last = func.blocks[cont_bb.index()].last_inst;
    if last.is_valid() {
        let term = func.insts[last.index()];
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if seen.insert(succ) {
                rename_phi_pred(func, succ, bb, cont_bb);
            }
        }
    }
    let s_addr = append_slot_addr(func, bb, slot);
    let cap = append_load(func, bb, s_addr, TypeId::I64, 8);
    let z = append_const_int(func, bb, TypeId::I64, 0);
    let nz = append_icmp(func, bb, ICmpPred::Ne, cap, z);
    append_branch(func, bb, nz, free_bb, cont_bb);

    let c8 = append_const_int(func, free_bb, TypeId::I64, 8);
    let p_ptr = append_binop(func, free_bb, Opcode::PtrOffset, TypeId::PTR, s_addr, c8);
    let ptr = append_load(func, free_bb, p_ptr, TypeId::PTR, 8);
    let bytes = if elem_shift == 0 {
        cap
    } else {
        let sh = append_const_int(func, free_bb, TypeId::I64, u128::from(elem_shift));
        append_binop(func, free_bb, Opcode::Shl, TypeId::I64, cap, sh)
    };
    let al = append_const_int(func, free_bb, TypeId::I64, elem_align);
    append_direct_void_call(func, free_bb, dealloc_fid, &[ptr, bytes, al]);
    let zf = append_const_int(func, free_bb, TypeId::I64, 0);
    let dangling = append_unary(func, free_bb, Opcode::IntToPtr, TypeId::PTR, al);
    append_store(func, free_bb, s_addr, zf, 8);
    append_store(func, free_bb, p_ptr, dangling, 8);
    append_jump(func, free_bb, cont_bb);
}

fn insert_landingpad_vecdeque_free(
    func: &mut Function,
    u_bb: BlockId,
    slot: SlotId,
    elem_shift: u64,
    elem_align: u128,
    dealloc_fid: FuncId,
) {
    let Some(lp_iid) = find_cleanup_landingpad_inst(func, u_bb) else { return; };
    let funclet = (func.insts[lp_iid.index()].op == Opcode::CleanupPad).then_some(func.insts[lp_iid.index()].result);
    let (u_free_bb, u_cont_bb) = (func.create_block(), func.create_block());
    func.blocks[u_free_bb.index()].cold = true;
    func.blocks[u_free_bb.index()].region = func.blocks[u_bb.index()].region;
    func.blocks[u_cont_bb.index()].cold = func.blocks[u_bb.index()].cold;
    func.blocks[u_cont_bb.index()].region = func.blocks[u_bb.index()].region;
    for entry in &mut func.branch_weights {
        if entry.0 == u_bb {
            entry.0 = u_cont_bb;
        }
    }
    let mut after = Vec::new();
    let mut cur = func.inst_links[lp_iid.index()].next;
    while cur.is_valid() {
        after.push(cur);
        cur = func.inst_links[cur.index()].next;
    }
    for iid in after {
        func.unlink_inst(iid);
        append_existing_inst(func, u_cont_bb, iid);
    }
    let last = func.blocks[u_cont_bb.index()].last_inst;
    if last.is_valid() {
        let term = func.insts[last.index()];
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if seen.insert(succ) {
                rename_phi_pred(func, succ, u_bb, u_cont_bb);
            }
        }
    }
    let s_addr = append_slot_addr(func, u_bb, slot);
    let cap = append_load(func, u_bb, s_addr, TypeId::I64, 8);
    let z = append_const_int(func, u_bb, TypeId::I64, 0);
    let nz = append_icmp(func, u_bb, ICmpPred::Ne, cap, z);
    append_branch(func, u_bb, nz, u_free_bb, u_cont_bb);

    let c8 = append_const_int(func, u_free_bb, TypeId::I64, 8);
    let p_ptr = append_binop(func, u_free_bb, Opcode::PtrOffset, TypeId::PTR, s_addr, c8);
    let ptr = append_load(func, u_free_bb, p_ptr, TypeId::PTR, 8);
    let bytes = if elem_shift == 0 {
        cap
    } else {
        let sh = append_const_int(func, u_free_bb, TypeId::I64, u128::from(elem_shift));
        append_binop(func, u_free_bb, Opcode::Shl, TypeId::I64, cap, sh)
    };
    let al = append_const_int(func, u_free_bb, TypeId::I64, elem_align);
    append_direct_void_call(func, u_free_bb, dealloc_fid, &[ptr, bytes, al]);
    if let Some(cd) = func.aux_calls.last_mut() { cd.funclet = funclet; }
    let zf = append_const_int(func, u_free_bb, TypeId::I64, 0);
    append_store(func, u_free_bb, s_addr, zf, 8);
    append_jump(func, u_free_bb, u_cont_bb);
}

fn guard_initial_grow_on_zero_cap(
    func: &mut Function,
    init_bb: BlockId,
    grow_iid: InstId,
    slot: SlotId,
) {
    let grow_inst = func.insts[grow_iid.index()];
    if grow_inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&grow_inst).to_vec();
        if ops.len() < 2 {
            return;
        }
        let normal_bb = BlockId::new(ops[0]);
        let unwind_bb = BlockId::new(ops[1]);
        let grow_bb = func.create_block();
        func.blocks[grow_bb.index()].cold = true;
        func.blocks[grow_bb.index()].region = func.blocks[init_bb.index()].region;

        // Move `grow_iid` into `grow_bb`.
        func.unlink_inst(grow_iid);
        append_existing_inst(func, grow_bb, grow_iid);
        // Update Phis in `unwind_bb` (`init_bb` -> `grow_bb`) and duplicate incoming in `normal_bb`.
        rename_phi_pred(func, unwind_bb, init_bb, grow_bb);
        duplicate_phi_incoming(func, normal_bb, init_bb, grow_bb);

        // Append `cap == 0 ? grow_bb : normal_bb` to `init_bb`.
        let s_addr = append_slot_addr(func, init_bb, slot);
        let cap = append_load(func, init_bb, s_addr, TypeId::I64, 8);
        let z = append_const_int(func, init_bb, TypeId::I64, 0);
        let is_z = append_icmp(func, init_bb, ICmpPred::Eq, cap, z);
        append_branch(func, init_bb, is_z, grow_bb, normal_bb);
    } else if grow_inst.op == Opcode::Call {
        let grow_bb = func.create_block();
        let cont_bb = func.create_block();
        func.blocks[grow_bb.index()].cold = true;
        func.blocks[grow_bb.index()].region = func.blocks[init_bb.index()].region;
        func.blocks[cont_bb.index()].cold = func.blocks[init_bb.index()].cold;
        func.blocks[cont_bb.index()].region = func.blocks[init_bb.index()].region;

        for entry in &mut func.branch_weights {
            if entry.0 == init_bb {
                entry.0 = cont_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[grow_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, cont_bb, iid);
        }
        let last = func.blocks[cont_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, init_bb, cont_bb);
                }
            }
        }

        func.unlink_inst(grow_iid);
        append_existing_inst(func, grow_bb, grow_iid);
        append_jump(func, grow_bb, cont_bb);

        let s_addr = append_slot_addr(func, init_bb, slot);
        let cap = append_load(func, init_bb, s_addr, TypeId::I64, 8);
        let z = append_const_int(func, init_bb, TypeId::I64, 0);
        let is_z = append_icmp(func, init_bb, ICmpPred::Eq, cap, z);
        append_branch(func, init_bb, is_z, grow_bb, cont_bb);
    }
}

// ===========================================================================
// 3B. Ownership-Transferring 1-Slot Loop Allocation Cache
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn cache_loop_alloc_pairs(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    _dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let live_insts = collect_live_insts(func);
    let mut changed = false;
    for lp in &loops.loops {
        let Some((ph, exit_bb)) = simple_loop_ph_and_exit(func, cfg_info, lp) else {
            continue;
        };
        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

        // Find candidate extern `___rust_alloc[_zeroed](byte_size, align)` sites inside `loop_blocks`.
        for &alloc_iid in &live_insts {
            let alloc_bb = func.inst_links[alloc_iid.index()].block;
            if !loop_blocks.contains(&alloc_bb) || func.blocks[alloc_bb.index()].cold {
                continue;
            }
            let alloc_inst = func.insts[alloc_iid.index()];
            if !matches!(alloc_inst.op, Opcode::Call | Opcode::Invoke) || alloc_inst.result.is_invalid() {
                continue;
            }
            let Some(cd) = func.aux_calls.get(alloc_inst.aux as usize) else { continue };
            let CallTarget::Direct(callee_id) = cd.target else { continue };
            let is_zeroed = match classify_callee_allocator(module, callee_id) {
                Some(AllocatorKind::Alloc) => false,
                Some(AllocatorKind::AllocZeroed) => true,
                _ => continue,
            };
            if try_cache_single_alloc_in_loop(
                func, module, summary, effects, cfg_info, lp, &loop_blocks, ph, exit_bb, alloc_bb, alloc_iid, is_zeroed,
            ) {
                changed = true;
                return changed;
            }
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn try_cache_single_alloc_in_loop(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    _lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    ph: BlockId,
    exit_bb: BlockId,
    alloc_bb: BlockId,
    alloc_iid: InstId,
    is_zeroed: bool,
) -> bool {
    let alloc_inst = func.insts[alloc_iid.index()];
    if alloc_inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&alloc_inst);
        if ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]) {
            return false;
        }
    }
    let alloc_args = call_arg_slice(func, &alloc_inst);
    if alloc_args.len() != 2
        || func.value_type(ValueId::new(alloc_args[0])) != Some(TypeId::I64)
        || func.value_type(ValueId::new(alloc_args[1])) != Some(TypeId::I64)
    {
        return false;
    }
    let live_insts = collect_live_insts(func);

    // 1. Track forward flow of the allocated pointer `alloc_inst.result` through local slots
    //    and pointer derivations to discover all matching `___rust_dealloc` sites inside `L`.
    let mut tracked_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut tracked_slots: FxHashSet<SlotId> = FxHashSet::default();
    tracked_ptrs.insert(alloc_inst.result);

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::IntToPtr | Opcode::PtrToInt => {
                    if inst.result.is_valid()
                        && ops.first().is_some_and(|&w| tracked_ptrs.contains(&ValueId::new(w)))
                        && tracked_ptrs.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    if inst.result.is_valid()
                        && func
                            .phi_incomings(&inst)
                            .iter()
                            .any(|&(_, v)| tracked_ptrs.contains(&v))
                        && tracked_ptrs.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    if inst.result.is_valid()
                        && (tracked_ptrs.contains(&ValueId::new(ops[1]))
                            || tracked_ptrs.contains(&ValueId::new(ops[2])))
                        && tracked_ptrs.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                Opcode::Store if ops.len() >= 2 => {
                    if tracked_ptrs.contains(&ValueId::new(ops[1]))
                        && let Some(slot) = slot_of_ptr_const_offset(func, ValueId::new(ops[0]))
                        && tracked_slots.insert(slot)
                    {
                        progress = true;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove if ops.len() >= 2 => {
                    if let Some(src_slot) = slot_of_ptr_const_offset(func, ValueId::new(ops[1]))
                        && tracked_slots.contains(&src_slot)
                        && let Some(dst_slot) = slot_of_ptr_const_offset(func, ValueId::new(ops[0]))
                        && tracked_slots.insert(dst_slot)
                    {
                        progress = true;
                    }
                }
                Opcode::Load if !ops.is_empty() && inst.result.is_valid() => {
                    if func.value_type(inst.result) == Some(TypeId::PTR)
                        && let Some(src_slot) = slot_of_ptr_const_offset(func, ValueId::new(ops[0]))
                        && tracked_slots.contains(&src_slot)
                        && tracked_ptrs.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Collect all `___rust_dealloc` sites inside `loop_blocks` freeing a `tracked_ptrs` value,
    //    and ensure `tracked_ptrs`/`tracked_slots` do not escape past `L`'s normal exit.
    let mut dealloc_iids: Vec<(BlockId, InstId)> = Vec::new();
    let mut dealloc_fid_opt: Option<FuncId> = None;

    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Call | Opcode::Invoke)
            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
            && let CallTarget::Direct(callee_id) = cd.target
            && classify_callee_allocator(module, callee_id) == Some(AllocatorKind::Dealloc)
        {
            let args = call_arg_slice(func, &inst);
            if args.len() == 3 && tracked_ptrs.contains(&ValueId::new(args[0])) {
                if !loop_blocks.contains(&bb)
                    || func.value_type(ValueId::new(args[1])) != Some(TypeId::I64)
                    || func.value_type(ValueId::new(args[2])) != Some(TypeId::I64)
                {
                    return false;
                }
                if inst.op == Opcode::Invoke {
                    let iops = func.inst_raw_operands(&inst);
                    if iops.len() < 2 || BlockId::new(iops[0]) == BlockId::new(iops[1]) {
                        return false;
                    }
                }
                if let Some(prev) = dealloc_fid_opt
                    && prev != callee_id
                {
                    return false;
                }
                dealloc_fid_opt = Some(callee_id);
                dealloc_iids.push((bb, iid));
                continue;
            }
        }

        // Verify no tracked pointer escapes outside `L` on non-unwind paths!
        if !loop_blocks.contains(&bb) {
            if matches!(inst.op, Opcode::AddrOfSlot | Opcode::PtrOffset)
                || is_abnormal_exit(func, bb)
            {
                continue;
            }
            let touches_tracked = inst_uses_any(func, &inst, |u| {
                tracked_ptrs.contains(&u)
                    || slot_of_ptr_const_offset(func, u)
                        .is_some_and(|s| tracked_slots.contains(&s))
            });
            if touches_tracked {
                // Allow unwind-only `drop_glue` on tracked slots outside `L`.
                let ok_drop = matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && call_arg_slice(func, &inst).len() == 1
                    && func.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        matches!(cd.target, CallTarget::Direct(cid) if check_buffer_only_drop_glue(module, summary, cid))
                    });
                if !ok_drop {
                    return false;
                }
            }
        }
    }

    let Some(dealloc_fid) = dealloc_fid_opt else {
        return false;
    };
    if dealloc_iids.is_empty() {
        return false;
    }

    // 3. Unwind-safety check across ALL of `loop_blocks` (including cache-miss iterations where
    //    `c_ptr_slot` remains non-null across `alloc_iid` and the loop body!).
    let Some((unwind_pads, pre_call_drains)) = collect_unwind_sites_in_loop(
        func,
        module,
        effects,
        cfg_info,
        loop_blocks,
        exit_bb,
        alloc_iid,
    ) else {
        return false;
    };

    // 4. All checks passed! Allocate 3 fresh 8-byte cache slots in `func`:
    //    `c_ptr` (ptr = null), `c_size` (i64 = 0), `c_align` (i64 = 0).
    let c_ptr_slot = func.create_slot(StackSlot::new(8, 8));
    let c_sz_slot = func.create_slot(StackSlot::new(8, 8));
    let c_al_slot = func.create_slot(StackSlot::new(8, 8));

    //    (a) Initialize cache to `(null, 0, 0)` at the top of `bb0` (or `preheader` when no
    //        shared unwind pads exist) so every reachable LandingPad sees an initialized slot.
    let init_before = if unwind_pads.is_empty() {
        func.blocks[ph.index()].last_inst
    } else {
        let b0_first = func.blocks[0].first_inst;
        if b0_first.is_valid() {
            b0_first
        } else {
            return false;
        }
    };
    let ph_cp = insert_slot_addr_before(func, init_before, c_ptr_slot);
    let ph_cs = insert_slot_addr_before(func, init_before, c_sz_slot);
    let ph_ca = insert_slot_addr_before(func, init_before, c_al_slot);
    let null_ptr = insert_const_zero_before(func, init_before, TypeId::PTR);
    let zero_i64 = insert_const_int_before(func, init_before, TypeId::I64, 0);
    insert_store_before(func, init_before, ph_cp, null_ptr, 8);
    insert_store_before(func, init_before, ph_cs, zero_i64, 8);
    insert_store_before(func, init_before, ph_ca, zero_i64, 8);

    //    (b) Rewrite `alloc_iid` to check `(c_ptr != null && c_sz == byte_size && c_al == align)`.
    rewrite_alloc_with_cache(func, alloc_bb, alloc_iid, c_ptr_slot, c_sz_slot, c_al_slot, is_zeroed);

    //    (c) Rewrite each `dealloc_iid` to stash `(d_ptr, d_sz, d_al)` when `c_ptr == null`.
    //        Re-read each instruction's current block because `rewrite_alloc_with_cache` (or an
    //        earlier `dealloc` split) may have moved it into a split continuation block.
    for (_dbb, diid) in dealloc_iids {
        let cur_dbb = func.inst_links[diid.index()].block;
        if cur_dbb.is_valid() {
            rewrite_dealloc_with_cache(func, cur_dbb, diid, c_ptr_slot, c_sz_slot, c_al_slot);
        }
    }

    //    (d) Emit single conditional `dealloc` at `exit_bb` if `c_ptr != null`.
    let exit_pre_bb = func.create_block();
    let exit_free_bb = func.create_block();
    retarget_dedicated_exit(func, exit_bb, exit_pre_bb);

    let ex_cp_addr = append_slot_addr(func, exit_pre_bb, c_ptr_slot);
    let ex_cp = append_load(func, exit_pre_bb, ex_cp_addr, TypeId::PTR, 8);
    let ex_cp_i = append_unary(func, exit_pre_bb, Opcode::PtrToInt, TypeId::I64, ex_cp);
    let ex_z = append_const_int(func, exit_pre_bb, TypeId::I64, 0);
    let ex_non_null = append_icmp(func, exit_pre_bb, ICmpPred::Ne, ex_cp_i, ex_z);
    append_branch(func, exit_pre_bb, ex_non_null, exit_free_bb, exit_bb);

    let f_cs_addr = append_slot_addr(func, exit_free_bb, c_sz_slot);
    let f_ca_addr = append_slot_addr(func, exit_free_bb, c_al_slot);
    let f_cs = append_load(func, exit_free_bb, f_cs_addr, TypeId::I64, 8);
    let f_ca = append_load(func, exit_free_bb, f_ca_addr, TypeId::I64, 8);
    append_direct_void_call(func, exit_free_bb, dealloc_fid, &[ex_cp, f_cs, f_ca]);
    let f_null = append_const_zero(func, exit_free_bb, TypeId::PTR);
    append_store(func, exit_free_bb, ex_cp_addr, f_null, 8);
    append_jump(func, exit_free_bb, exit_bb);

    //    (e) Emit conditional `dealloc` + null-out right after each reachable `LandingPad`
    //        and right before any potentially-unwinding non-Invoke `Call` reachable while cached.
    for u_bb in unwind_pads {
        insert_landingpad_cache_free(func, u_bb, c_ptr_slot, c_sz_slot, c_al_slot, dealloc_fid);
    }
    for call_iid in pre_call_drains {
        insert_pre_call_cache_free(func, call_iid, c_ptr_slot, c_sz_slot, c_al_slot, dealloc_fid);
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn collect_unwind_sites_in_loop(
    func: &Function,
    module: &Module,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    exit_bb: BlockId,
    alloc_iid: InstId,
) -> Option<(Vec<BlockId>, Vec<InstId>)> {
    let mut unwind_pads: Vec<BlockId> = Vec::new();
    let mut pad_set: FxHashSet<BlockId> = FxHashSet::default();
    let mut pre_call_drains: Vec<InstId> = Vec::new();
    let mut drain_set: FxHashSet<InstId> = FxHashSet::default();

    for &bb in loop_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Invoke => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]) {
                        return None;
                    }
                    let cd = func.aux_calls.get(inst.aux as usize)?;
                    let is_safe_nounwind = match cd.target {
                        CallTarget::Direct(cid) => {
                            classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc)
                                || effects.and_then(|m| m.get(&cid)).is_some_and(|s| s.nounwind)
                        }
                        _ => false,
                    };
                    if is_safe_nounwind {
                        continue;
                    }
                    let u_bb = BlockId::new(ops[1]);
                    if !u_bb.is_valid()
                        || find_cleanup_landingpad_inst(func, u_bb).is_none()
                        || can_reach_loop_or_exit(cfg_info, u_bb, loop_blocks, exit_bb)
                    {
                        return None;
                    }
                    if pad_set.insert(u_bb) {
                        unwind_pads.push(u_bb);
                    }
                }
                Opcode::Call => {
                    if iid == alloc_iid {
                        continue;
                    }
                    let eff = classify_inst_effect(func, &inst, effects);
                    if eff < EffectKind::MayTrap {
                        continue;
                    }
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(cid) = cd.target
                        && matches!(
                            classify_callee_allocator(module, cid),
                            Some(
                                AllocatorKind::Dealloc
                                    | AllocatorKind::Alloc
                                    | AllocatorKind::AllocZeroed
                                    | AllocatorKind::Realloc
                            )
                        )
                    {
                        continue;
                    }
                    if pre_call_drains.len() >= 12 {
                        return None;
                    }
                    if drain_set.insert(iid) {
                        pre_call_drains.push(iid);
                    }
                }
                Opcode::IndirectCall | Opcode::TailCall => {
                    if classify_inst_effect(func, &inst, effects) >= EffectKind::MayTrap {
                        return None;
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr
                    if func
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_none_or(|a| a.options.may_unwind) =>
                {
                    return None;
                }
                _ => {}
            }
        }
    }

    Some((unwind_pads, pre_call_drains))
}

fn insert_pre_call_cache_free(
    func: &mut Function,
    call_iid: InstId,
    c_ptr_slot: SlotId,
    c_sz_slot: SlotId,
    c_al_slot: SlotId,
    dealloc_fid: FuncId,
) {
    let bb = func.inst_links[call_iid.index()].block;
    if bb.is_invalid() {
        return;
    }
    let free_bb = func.create_block();
    let cont_bb = func.create_block();
    func.blocks[free_bb.index()].cold = true;
    func.blocks[cont_bb.index()].cold = func.blocks[bb.index()].cold;
    func.blocks[cont_bb.index()].region = func.blocks[bb.index()].region;

    for entry in &mut func.branch_weights {
        if entry.0 == bb {
            entry.0 = cont_bb;
        }
    }
    // Move `call_iid` and everything after it in `bb` into `cont_bb`.
    let mut tail = Vec::new();
    let mut cur = call_iid;
    while cur.is_valid() {
        tail.push(cur);
        cur = func.inst_links[cur.index()].next;
    }
    for iid in tail {
        func.unlink_inst(iid);
        append_existing_inst(func, cont_bb, iid);
    }
    let last = func.blocks[cont_bb.index()].last_inst;
    if last.is_valid() {
        let term = func.insts[last.index()];
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if seen.insert(succ) {
                rename_phi_pred(func, succ, bb, cont_bb);
            }
        }
    }

    let cp_addr = append_slot_addr(func, bb, c_ptr_slot);
    let cp = append_load(func, bb, cp_addr, TypeId::PTR, 8);
    let cp_i = append_unary(func, bb, Opcode::PtrToInt, TypeId::I64, cp);
    let z = append_const_int(func, bb, TypeId::I64, 0);
    let nn = append_icmp(func, bb, ICmpPred::Ne, cp_i, z);
    append_branch(func, bb, nn, free_bb, cont_bb);

    let cs_addr = append_slot_addr(func, free_bb, c_sz_slot);
    let ca_addr = append_slot_addr(func, free_bb, c_al_slot);
    let cs = append_load(func, free_bb, cs_addr, TypeId::I64, 8);
    let ca = append_load(func, free_bb, ca_addr, TypeId::I64, 8);
    append_direct_void_call(func, free_bb, dealloc_fid, &[cp, cs, ca]);
    let null_p = append_const_zero(func, free_bb, TypeId::PTR);
    append_store(func, free_bb, cp_addr, null_p, 8);
    append_jump(func, free_bb, cont_bb);
}

fn find_cleanup_landingpad_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi { continue; }
        if inst.op == Opcode::CleanupPad { return Some(iid); }
        if inst.op != Opcode::LandingPad { return None; }
        let Some(EhAux::LandingPad { is_cleanup: true, clauses, .. }) = func.aux_eh.get(inst.aux as usize) else { return None; };
        return clauses.is_empty().then_some(iid);
    }
    None
}

pub(crate) fn find_landingpad_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    for iid in func.block_insts(bb) {
        let op = func.insts[iid.index()].op;
        if op == Opcode::Phi { continue; }
        return matches!(op, Opcode::LandingPad | Opcode::CleanupPad).then_some(iid);
    }
    None
}

fn insert_landingpad_cache_free(
    func: &mut Function,
    u_bb: BlockId,
    c_ptr_slot: SlotId,
    c_sz_slot: SlotId,
    c_al_slot: SlotId,
    dealloc_fid: FuncId,
) {
    let Some(lp_iid) = find_landingpad_inst(func, u_bb) else { return; };
    let funclet = (func.insts[lp_iid.index()].op == Opcode::CleanupPad).then_some(func.insts[lp_iid.index()].result);
    let (u_free_bb, u_cont_bb) = (func.create_block(), func.create_block());
    func.blocks[u_free_bb.index()].cold = true;
    func.blocks[u_free_bb.index()].region = func.blocks[u_bb.index()].region;
    func.blocks[u_cont_bb.index()].cold = func.blocks[u_bb.index()].cold;
    func.blocks[u_cont_bb.index()].region = func.blocks[u_bb.index()].region;

    for entry in &mut func.branch_weights {
        if entry.0 == u_bb {
            entry.0 = u_cont_bb;
        }
    }
    let mut after = Vec::new();
    let mut cur = func.inst_links[lp_iid.index()].next;
    while cur.is_valid() {
        after.push(cur);
        cur = func.inst_links[cur.index()].next;
    }
    for iid in after {
        func.unlink_inst(iid);
        append_existing_inst(func, u_cont_bb, iid);
    }
    let last = func.blocks[u_cont_bb.index()].last_inst;
    if last.is_valid() {
        let term = func.insts[last.index()];
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if seen.insert(succ) {
                rename_phi_pred(func, succ, u_bb, u_cont_bb);
            }
        }
    }

    let cp_addr = append_slot_addr(func, u_bb, c_ptr_slot);
    let cp = append_load(func, u_bb, cp_addr, TypeId::PTR, 8);
    let cp_i = append_unary(func, u_bb, Opcode::PtrToInt, TypeId::I64, cp);
    let z = append_const_int(func, u_bb, TypeId::I64, 0);
    let nn = append_icmp(func, u_bb, ICmpPred::Ne, cp_i, z);
    append_branch(func, u_bb, nn, u_free_bb, u_cont_bb);

    let cs_addr = append_slot_addr(func, u_free_bb, c_sz_slot);
    let ca_addr = append_slot_addr(func, u_free_bb, c_al_slot);
    let cs = append_load(func, u_free_bb, cs_addr, TypeId::I64, 8);
    let ca = append_load(func, u_free_bb, ca_addr, TypeId::I64, 8);
    append_direct_void_call(func, u_free_bb, dealloc_fid, &[cp, cs, ca]);
    if let Some(cd) = func.aux_calls.last_mut() { cd.funclet = funclet; }
    let null_p = append_const_zero(func, u_free_bb, TypeId::PTR);
    append_store(func, u_free_bb, cp_addr, null_p, 8);
    append_jump(func, u_free_bb, u_cont_bb);
}

fn rewrite_alloc_with_cache(
    func: &mut Function,
    alloc_bb: BlockId,
    alloc_iid: InstId,
    c_ptr_slot: SlotId,
    c_sz_slot: SlotId,
    c_al_slot: SlotId,
    is_zeroed: bool,
) {
    let alloc_inst = func.insts[alloc_iid.index()];
    let orig_res = alloc_inst.result;
    let is_invoke = alloc_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&alloc_inst).to_vec();
    let (byte_size, align, invoke_targets) = if is_invoke {
        (
            ValueId::new(ops[2]),
            ValueId::new(ops[3]),
            Some((BlockId::new(ops[0]), BlockId::new(ops[1]))),
        )
    } else {
        (ValueId::new(ops[0]), ValueId::new(ops[1]), None)
    };

    let hit_bb = func.create_block();
    let miss_bb = func.create_block();
    let merge_bb = func.create_block();
    func.blocks[miss_bb.index()].cold = true;

    // Collect instructions after `alloc_iid` in `alloc_bb` (for `Call`) and move to `merge_bb`.
    if let Some((normal_bb, unwind_bb)) = invoke_targets {
        rename_phi_pred(func, normal_bb, alloc_bb, merge_bb);
        rename_phi_pred(func, unwind_bb, alloc_bb, miss_bb);
        // Move `alloc_iid` to `miss_bb` and retarget its normal target to `merge_bb`.
        func.unlink_inst(alloc_iid);
        let mut new_ops = ops;
        new_ops[0] = merge_bb.raw();
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[alloc_iid.index()].ops_start = os;
        func.insts[alloc_iid.index()].ops_len = ol;
        append_existing_inst(func, miss_bb, alloc_iid);
        append_jump(func, merge_bb, normal_bb);
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == alloc_bb {
                entry.0 = merge_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[alloc_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, merge_bb, iid);
        }
        let last = func.blocks[merge_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, alloc_bb, merge_bb);
                }
            }
        }
        func.unlink_inst(alloc_iid);
        append_existing_inst(func, miss_bb, alloc_iid);
        append_jump(func, miss_bb, merge_bb);
    }

    // Build cache check at end of `alloc_bb`:
    //   cp = load c_ptr_slot; cs = load c_sz_slot; ca = load c_al_slot;
    //   hit = (ptrtoint(cp) != 0) & (cs == byte_size) & (ca == align);
    //   br hit, hit_bb, miss_bb
    let cp_addr = append_slot_addr(func, alloc_bb, c_ptr_slot);
    let cs_addr = append_slot_addr(func, alloc_bb, c_sz_slot);
    let ca_addr = append_slot_addr(func, alloc_bb, c_al_slot);
    let cp = append_load(func, alloc_bb, cp_addr, TypeId::PTR, 8);
    let cs = append_load(func, alloc_bb, cs_addr, TypeId::I64, 8);
    let ca = append_load(func, alloc_bb, ca_addr, TypeId::I64, 8);
    let cp_i = append_unary(func, alloc_bb, Opcode::PtrToInt, TypeId::I64, cp);
    let z = append_const_int(func, alloc_bb, TypeId::I64, 0);
    let ok_nn = append_icmp(func, alloc_bb, ICmpPred::Ne, cp_i, z);
    let ok_sz = append_icmp(func, alloc_bb, ICmpPred::Eq, cs, byte_size);
    let ok_al = append_icmp(func, alloc_bb, ICmpPred::Eq, ca, align);
    let ok_12 = append_binop(func, alloc_bb, Opcode::And, TypeId::I1, ok_nn, ok_sz);
    let ok_all = append_binop(func, alloc_bb, Opcode::And, TypeId::I1, ok_12, ok_al);
    append_branch(func, alloc_bb, ok_all, hit_bb, miss_bb);

    // `hit_bb`: null out `c_ptr_slot`, zero-fill on `AllocZeroed` hit, and jump to `merge_bb`.
    let null_p = append_const_zero(func, hit_bb, TypeId::PTR);
    append_store(func, hit_bb, cp_addr, null_p, 8);
    if is_zeroed {
        let z8 = append_const_zero(func, hit_bb, TypeId::I8);
        let a = const_int_of(func, align).and_then(|(v, _)| u32::try_from(v).ok()).filter(|a| a.is_power_of_two()).unwrap_or(1).min(64);
        let (ms, ml) = func.push_operands(&[cp.raw(), z8.raw(), byte_size.raw(), a]);
        func.append_inst(hit_bb, Inst { op: Opcode::Memset, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: ms, ops_len: ml, aux: 0 });
    }
    append_jump(func, hit_bb, merge_bb);

    // `merge_bb`: `p_merged = phi [hit_bb: cp], [miss_bb: orig_res]`.
    // Replace all existing uses of `orig_res` BEFORE inserting the Phi so the Phi's
    // `[miss_bb: orig_res]` operand stays intact!
    let next_iid = func.insts.len() as u32;
    let merged_vid = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
    replace_all_uses_with(func, orig_res, merged_vid);
    let (p_start, p_len) = func.push_operands(&[hit_bb.raw(), cp.raw(), miss_bb.raw(), orig_res.raw()]);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        aux: 0,
        ops_start: p_start,
        ops_len: p_len,
        result: merged_vid,
    };
    let first = func.blocks[merge_bb.index()].first_inst;
    let pid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(merge_bb, phi)
    };
    func.values[merged_vid.index()].def = pid.raw();
}

fn rewrite_dealloc_with_cache(
    func: &mut Function,
    dealloc_bb: BlockId,
    dealloc_iid: InstId,
    c_ptr_slot: SlotId,
    c_sz_slot: SlotId,
    c_al_slot: SlotId,
) {
    let d_inst = func.insts[dealloc_iid.index()];
    let is_invoke = d_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&d_inst).to_vec();
    let (d_ptr, d_sz, d_al, invoke_targets) = if is_invoke {
        (
            ValueId::new(ops[2]),
            ValueId::new(ops[3]),
            ValueId::new(ops[4]),
            Some((BlockId::new(ops[0]), BlockId::new(ops[1]))),
        )
    } else {
        (
            ValueId::new(ops[0]),
            ValueId::new(ops[1]),
            ValueId::new(ops[2]),
            None,
        )
    };

    let stash_bb = func.create_block();
    let free_bb = func.create_block();
    let after_bb = func.create_block();
    func.blocks[free_bb.index()].cold = true;

    if let Some((normal_bb, unwind_bb)) = invoke_targets {
        rename_phi_pred(func, normal_bb, dealloc_bb, after_bb);
        rename_phi_pred(func, unwind_bb, dealloc_bb, free_bb);
        func.unlink_inst(dealloc_iid);
        let mut new_ops = ops;
        new_ops[0] = after_bb.raw();
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[dealloc_iid.index()].ops_start = os;
        func.insts[dealloc_iid.index()].ops_len = ol;
        append_existing_inst(func, free_bb, dealloc_iid);
        append_jump(func, after_bb, normal_bb);
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == dealloc_bb {
                entry.0 = after_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[dealloc_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, after_bb, iid);
        }
        let last = func.blocks[after_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, dealloc_bb, after_bb);
                }
            }
        }
        func.unlink_inst(dealloc_iid);
        append_existing_inst(func, free_bb, dealloc_iid);
        append_jump(func, free_bb, after_bb);
    }

    // Check `c_ptr == null && d_ptr != null && d_sz != 0`.
    let cp_addr = append_slot_addr(func, dealloc_bb, c_ptr_slot);
    let cs_addr = append_slot_addr(func, dealloc_bb, c_sz_slot);
    let ca_addr = append_slot_addr(func, dealloc_bb, c_al_slot);
    let cp = append_load(func, dealloc_bb, cp_addr, TypeId::PTR, 8);
    let cp_i = append_unary(func, dealloc_bb, Opcode::PtrToInt, TypeId::I64, cp);
    let dp_i = append_unary(func, dealloc_bb, Opcode::PtrToInt, TypeId::I64, d_ptr);
    let z = append_const_int(func, dealloc_bb, TypeId::I64, 0);
    let is_empty = append_icmp(func, dealloc_bb, ICmpPred::Eq, cp_i, z);
    let d_nn = append_icmp(func, dealloc_bb, ICmpPred::Ne, dp_i, z);
    let d_nz = append_icmp(func, dealloc_bb, ICmpPred::Ne, d_sz, z);
    let c12 = append_binop(func, dealloc_bb, Opcode::And, TypeId::I1, is_empty, d_nn);
    let can_stash = append_binop(func, dealloc_bb, Opcode::And, TypeId::I1, c12, d_nz);
    append_branch(func, dealloc_bb, can_stash, stash_bb, free_bb);

    // `stash_bb`: store `(d_ptr, d_sz, d_al)` into cache and jump to `after_bb`.
    append_store(func, stash_bb, cp_addr, d_ptr, 8);
    append_store(func, stash_bb, cs_addr, d_sz, 8);
    append_store(func, stash_bb, ca_addr, d_al, 8);
    append_jump(func, stash_bb, after_bb);
}

// ===========================================================================
// 4. Cold-Call Slot Promotion (Shadow Scalar Slots + Cold Call Sync)
// ===========================================================================

fn promote_cold_call_slots(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    defer_inlinable_vecdeque: bool,
) -> bool {
    let initial_slots = func.slots.len();
    if initial_slots == 0 || func.aux_calls.is_empty() {
        return false;
    }

    // Fast zero-allocation pre-filter before allocating `eligible` / `val_slot` / `val_zero`:
    // require at least one live `AddrOfSlot` for an eligible 8..=96B (up to 12 qword fields)
    // 8-byte-aligned slot AND at least 4 non-cold `Load`/`Store` instructions in the function.
    let is_eligible_slot = |s_idx: usize| -> bool {
        func.slots.get(s_idx).is_some_and(|sl| {
            !sl.scalable && sl.size >= 8 && sl.size <= 128 && sl.size.is_multiple_of(8) && sl.align >= 8
        })
    };
    let mut has_live_eligible_addr = false;
    let mut non_cold_mem_ops = 0u32;
    'prescan: for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                    if !has_live_eligible_addr
                        && inst.result.is_valid()
                        && func
                            .inst_raw_operands(inst)
                            .first()
                            .is_some_and(|&raw| is_eligible_slot(SlotId::new(raw).index())) =>
                {
                    has_live_eligible_addr = true;
                }
                Opcode::Load | Opcode::Store if !is_cold_bb && non_cold_mem_ops < 4 => {
                    non_cold_mem_ops += 1;
                }
                _ => {}
            }
            if has_live_eligible_addr && non_cold_mem_ops >= 4 {
                break 'prescan;
            }
        }
    }
    if !has_live_eligible_addr || non_cold_mem_ops < 4 {
        return super::cold_slot_promote_mixed::promote_mixed_cold_call_slots(func, module, summary, defer_inlinable_vecdeque);
    }

    let mut eligible = vec![false; initial_slots];
    for (s_idx, sl) in func.slots.iter().enumerate() {
        if !sl.scalable && sl.size >= 8 && sl.size <= 128 && sl.size.is_multiple_of(8) && sl.align >= 8 {
            eligible[s_idx] = true;
        }
    }

    let num_vals = func.values.len();
    // Map SSA value -> (slot_index, is_zero_offset) for all eligible slots in one pass.
    let mut val_slot: Vec<u32> = vec![u32::MAX; num_vals];
    let mut val_zero: Vec<bool> = vec![false; num_vals];
    let mut any_addr = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && inst.result.is_valid()
                && inst.result.index() < num_vals
                && let Some(&slot_raw) = func.inst_raw_operands(&inst).first()
            {
                let s_idx = SlotId::new(slot_raw).index();
                if s_idx < initial_slots && eligible[s_idx] {
                    val_slot[inst.result.index()] = s_idx as u32;
                    val_zero[inst.result.index()] = true;
                    any_addr = true;
                }
            }
        }
    }
    if !any_addr {
        return super::cold_slot_promote_mixed::promote_mixed_cold_call_slots(func, module, summary, defer_inlinable_vecdeque);
    }

    // Propagate through PtrOffset / Bitcast (bounded fixed point, usually 1-2 sweeps).
    let mut progress = true;
    let mut rounds = 0u32;
    while progress && rounds < 8 {
        progress = false;
        rounds += 1;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || inst.result.index() >= num_vals {
                    continue;
                }
                let dst = inst.result.index();
                if val_slot[dst] != u32::MAX {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        let base = ValueId::new(ops[0]).index();
                        if base < num_vals && val_slot[base] != u32::MAX {
                            val_slot[dst] = val_slot[base];
                            val_zero[dst] = val_zero[base]
                                && const_int_of(func, ValueId::new(ops[1]))
                                    .is_some_and(|(d, _)| d == 0);
                            progress = true;
                        }
                    }
                    Opcode::Bitcast if !ops.is_empty() => {
                        let src = ValueId::new(ops[0]).index();
                        if src < num_vals && val_slot[src] != u32::MAX {
                            val_slot[dst] = val_slot[src];
                            val_zero[dst] = val_zero[src];
                            progress = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut hot_accesses = vec![0u32; initial_slots];
    let mut call_sites = vec![0u32; initial_slots];
    for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load | Opcode::Store if !is_cold_bb && !ops.is_empty() => {
                    let p = ValueId::new(ops[0]).index();
                    if p < num_vals && val_slot[p] != u32::MAX {
                        hot_accesses[val_slot[p] as usize] =
                            hot_accesses[val_slot[p] as usize].saturating_add(1);
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let args = call_arg_slice(func, &inst);
                    for &a in args {
                        let ai = ValueId::new(a).index();
                        if ai < num_vals && val_slot[ai] != u32::MAX && val_zero[ai] {
                            call_sites[val_slot[ai] as usize] =
                                call_sites[val_slot[ai] as usize].saturating_add(1);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut changed = false;
    for s_idx in 0..initial_slots {
        if call_sites[s_idx] == 0
            || hot_accesses[s_idx] < 4
            || hot_accesses[s_idx] < 2 * call_sites[s_idx]
        {
            continue;
        }
        let slot = SlotId::from_usize(s_idx);
        if try_promote_cold_call_slot(func, module, summary, slot, defer_inlinable_vecdeque) {
            func.recompute_cfg();
            changed = true;
        }
    }
    changed || super::cold_slot_promote_mixed::promote_mixed_cold_call_slots(func, module, summary, defer_inlinable_vecdeque)
}

fn try_promote_cold_call_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    slot: SlotId,
    defer_inlinable_vecdeque: bool,
) -> bool {
    let sl = &func.slots[slot.index()];
    if sl.size < 8 || sl.size > 128 || !sl.size.is_multiple_of(8) || sl.align < 8 {
        return false;
    }
    let slot_size = sl.size;
    let num_fields = (slot_size / 8) as usize;
    let live_insts = collect_live_insts(func);

    // 1. Collect all SSA pointers derived from `slot` with exact constant byte offsets.
    let mut ptr_offsets: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_offsets.insert(inst.result, 0);
        }
    }
    if ptr_offsets.is_empty() {
        return false;
    }

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || ptr_offsets.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                            return false;
                        };
                        if delta > u128::from(slot_size)
                            || base_off.saturating_add(delta as u64) > u64::from(slot_size)
                        {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off + delta as u64);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        if func.value_type(inst.result) != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off);
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    let incomings = func.phi_incomings(&inst);
                    if !incomings.is_empty() {
                        let mut uniform_off: Option<u64> = None;
                        let mut all_same = true;
                        for &(_, v) in &incomings {
                            if v == inst.result {
                                continue;
                            }
                            if let Some(&off) = ptr_offsets.get(&v) {
                                if let Some(prev) = uniform_off {
                                    if prev != off {
                                        all_same = false;
                                        break;
                                    }
                                } else {
                                    uniform_off = Some(off);
                                }
                            } else {
                                all_same = false;
                                break;
                            }
                        }
                        if all_same
                            && let Some(off) = uniform_off
                        {
                            ptr_offsets.insert(inst.result, off);
                            progress = true;
                        }
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    if let (Some(&t_off), Some(&f_off)) = (
                        ptr_offsets.get(&ValueId::new(ops[1])),
                        ptr_offsets.get(&ValueId::new(ops[2])),
                    ) && t_off == f_off
                    {
                        ptr_offsets.insert(inst.result, t_off);
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Reject any `Phi` or `Select` that touches a slot-derived pointer without converging to a
    // single uniform constant byte offset.
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::Select)
            && inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u))
            && (!inst.result.is_valid() || !ptr_offsets.contains_key(&inst.result))
        {
            return false;
        }
    }

    // 2. Classify every instruction that uses any `ptr_offsets` value.
    let mut field_types: Vec<Option<TypeId>> = vec![None; num_fields];
    let mut direct_loads: Vec<(InstId, usize)> = Vec::new();
    let mut direct_stores: Vec<(InstId, usize)> = Vec::new();
    let mut zero_memsets: Vec<InstId> = Vec::new();
    let mut copy_ins: Vec<(InstId, ValueId, u32)> = Vec::new();
    let mut copy_outs: Vec<(InstId, ValueId, usize, usize, u32)> = Vec::new();
    let mut cold_calls: Vec<(InstId, bool)> = Vec::new();
    let mut hot_accesses: usize = 0;

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Phi | Opcode::Select
        ) && inst.result.is_valid()
            && ptr_offsets.contains_key(&inst.result)
        {
            continue;
        }
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u)) {
            continue;
        }

        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() && inst.result.is_valid() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                if off % 8 != 0 || (off / 8) >= num_fields as u64 {
                    return false;
                }
                let Some(ty) = func.value_type(inst.result) else {
                    return false;
                };
                if !matches!(ty, TypeId::I64 | TypeId::PTR) {
                    return false;
                }
                let k = (off / 8) as usize;
                if let Some(prev) = field_types[k]
                    && prev != ty
                {
                    return false;
                }
                field_types[k] = Some(ty);
                direct_loads.push((iid, k));
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_offsets.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&dst) else {
                    return false;
                };
                if off % 8 != 0 || (off / 8) >= num_fields as u64 {
                    return false;
                }
                let Some(ty) = func.value_type(val) else {
                    return false;
                };
                if !matches!(ty, TypeId::I64 | TypeId::PTR) {
                    return false;
                }
                let k = (off / 8) as usize;
                if let Some(prev) = field_types[k]
                    && prev != ty
                {
                    return false;
                }
                field_types[k] = Some(ty);
                direct_stores.push((iid, k));
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if ptr_offsets.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                        != Some(u128::from(slot_size))
                {
                    return false;
                }
                zero_memsets.push(iid);
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                if inst.flags.contains(InstFlags::VOLATILE) { return false; }
                let (dst, src) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let Some((len_u128, _)) = const_int_of(func, ValueId::new(ops[2])) else { return false; };
                let word_align = ops[3].clamp(1, 8);
                if !ptr_offsets.contains_key(&src) && ptr_offsets.get(&dst) == Some(&0) && len_u128 == u128::from(slot_size) {
                    copy_ins.push((iid, src, word_align));
                } else if !ptr_offsets.contains_key(&dst) && let Some(&src_off) = ptr_offsets.get(&src) && src_off.is_multiple_of(8) && len_u128 > 0 && len_u128.is_multiple_of(8) && src_off.saturating_add(len_u128 as u64) <= u64::from(slot_size) {
                    copy_outs.push((iid, dst, (src_off / 8) as usize, (len_u128 as u64 / 8) as usize, word_align));
                } else {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(func, &inst);
                let mut found_arg: Option<usize> = None;
                for (idx, &a) in args.iter().enumerate() {
                    if let Some(&off) = ptr_offsets.get(&ValueId::new(a)) {
                        if off != 0 || found_arg.is_some() {
                            return false;
                        }
                        found_arg = Some(idx);
                    }
                }
                let Some(arg_idx) = found_arg else {
                    return false;
                };
                // Check `is_cold_site` FIRST before interprocedural nocapture recursion!
                let may_write = !check_buffer_only_drop_glue(module, summary, cid);
                let is_cold_site = func.blocks[bb.index()].cold
                    || !may_write
                    || check_cold_or_no_inline(module, summary, cid);
                if !is_cold_site {
                    return false;
                }
                if inst.op == Opcode::Invoke {
                    if ops.len() < 2 {
                        return false;
                    }
                    let normal_bb = BlockId::new(ops[0]);
                    let unwind_bb = BlockId::new(ops[1]);
                    if normal_bb == unwind_bb {
                        return false;
                    }
                    if may_write && find_landingpad_inst(func, unwind_bb).is_none() {
                        return false;
                    }
                }
                if !check_callee_does_not_capture_param(module, summary, cid, arg_idx) {
                    return false;
                }
                cold_calls.push((iid, may_write));
            }
            _ => return false,
        }
    }

    // Cold read-only unwind `drop_glue` calls (duplicated across Win64 SEH cleanup pads)
    // carry zero hot-path flush cost and must not block promoting hot `Vec` slots.
    let ratio_calls = cold_calls.iter().filter(|&&(iid, mw)| mw || !func.blocks[func.inst_links[iid.index()].block.index()].cold).count().max(1);
    if cold_calls.is_empty() || hot_accesses < 4 || hot_accesses < 2 * ratio_calls { return false; }
    // During early `HeapOptPass`, defer shadow-promoting a 32-byte `VecDeque` slot inside an
    // inlinable internal helper so an enclosing caller loop can still hoist and reuse the
    // `VecDeque` buffer after inlining. In late `ColdSlotPromotePass` (after all inlining and
    // loop buffer hoisting have completed), promote internal functions too—including Rust's
    // `fn main()`, which carries `Linkage::Internal`.
    if defer_inlinable_vecdeque
        && matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
        && !func.meta.no_inline
        && slot_size == 32
        && cold_calls.iter().any(|&(iid, _)| {
            func.aux_calls
                .get(func.insts[iid.index()].aux as usize)
                .is_some_and(|cd| {
                    matches!(cd.target, CallTarget::Direct(cid) if check_vecdeque_grow(module, summary, cid))
                })
        })
    {
        return false;
    }

    let resolved_types: Vec<TypeId> = field_types
        .into_iter()
        .map(|t| t.unwrap_or(TypeId::I64))
        .collect();

    // 3. Allocate `num_fields` 8-byte non-escaping shadow scalar slots and initialize at LCA dominator.
    let shadow: Vec<SlotId> = (0..num_fields).map(|_| func.create_slot(StackSlot::new(8, 8))).collect();
    let field_ty_align: Vec<(TypeId, u32)> = resolved_types.iter().map(|&t| (t, 8)).collect();
    let copy_out_meta: Vec<(InstId, ValueId, u32)> = copy_outs.iter().map(|&(i, d, _, _, a)| (i, d, a)).collect();
    if !super::cold_slot_promote_mixed::init_shadow_slots_at_dominator(
        func, &shadow, &field_ty_align, &direct_loads, &direct_stores, &zero_memsets, &copy_ins, &copy_out_meta, &cold_calls,
    ) { return false; }

    // 4. Redirect all direct loads/stores/memsets/memcpys to the shadow slots.
    for (iid, k) in direct_loads {
        let align = func
            .inst_raw_operands(&func.insts[iid.index()])
            .get(1)
            .copied()
            .unwrap_or(8)
            .clamp(1, 8);
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), align]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    for (iid, k) in direct_stores {
        let ops = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
        let val = ops[1];
        let align = ops.get(2).copied().unwrap_or(8).clamp(1, 8);
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), val, align]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    for iid in zero_memsets {
        for k in 0..num_fields {
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let z = insert_const_zero_before(func, iid, resolved_types[k]);
            insert_store_before(func, iid, sa, z, 8);
        }
        unlink_inst_clean(func, iid);
    }

    for (iid, src, word_align) in copy_ins {
        for k in 0..num_fields {
            let src_k = if k == 0 {
                src
            } else {
                let off_c = insert_const_int_before(func, iid, TypeId::I64, (k * 8) as u128);
                insert_binop_before(func, iid, Opcode::PtrOffset, TypeId::PTR, src, off_c)
            };
            let val = insert_load_before(func, iid, src_k, resolved_types[k], word_align);
            let dst_k = insert_slot_addr_before(func, iid, shadow[k]);
            insert_store_before(func, iid, dst_k, val, 8);
        }
        unlink_inst_clean(func, iid);
    }

    super::cold_slot_promote_mixed::rewrite_qword_copy_outs(func, &shadow, &resolved_types, &copy_outs);
    // 5. Wrap each cold call/invoke with pre-call flush and (when `may_write`) post-call reload.
    let mut unwind_reloads: FxHashMap<BlockId, Vec<InstId>> = FxHashMap::default();
    for (call_iid, may_write) in cold_calls {
        // Pre-call flush: `slot + 8*k <- shadow[k]`.
        let base_s = insert_slot_addr_before(func, call_iid, slot);
        for k in 0..num_fields {
            let sa = insert_slot_addr_before(func, call_iid, shadow[k]);
            let val = insert_load_before(func, call_iid, sa, resolved_types[k], 8);
            let dst_k = if k == 0 {
                base_s
            } else {
                let off_c =
                    insert_const_int_before(func, call_iid, TypeId::I64, (k * 8) as u128);
                insert_binop_before(func, call_iid, Opcode::PtrOffset, TypeId::PTR, base_s, off_c)
            };
            insert_store_before(func, call_iid, dst_k, val, 8);
        }

        if !may_write {
            continue;
        }

        let op = func.insts[call_iid.index()].op;
        if op == Opcode::Call {
            let next_iid = func.inst_links[call_iid.index()].next;
            if next_iid.is_valid() {
                let base_r = insert_slot_addr_before(func, next_iid, slot);
                for k in 0..num_fields {
                    let src_k = if k == 0 {
                        base_r
                    } else {
                        let off_c =
                            insert_const_int_before(func, next_iid, TypeId::I64, (k * 8) as u128);
                        insert_binop_before(
                            func,
                            next_iid,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            base_r,
                            off_c,
                        )
                    };
                    let val = insert_load_before(func, next_iid, src_k, resolved_types[k], 8);
                    let sa = insert_slot_addr_before(func, next_iid, shadow[k]);
                    insert_store_before(func, next_iid, sa, val, 8);
                }
            }
        } else if op == Opcode::Invoke {
            let call_bb = func.inst_links[call_iid.index()].block;
            let mut ops = func.inst_raw_operands(&func.insts[call_iid.index()]).to_vec();
            if ops.len() < 2 {
                continue;
            }
            let normal_bb = BlockId::new(ops[0]);
            let unwind_bb = BlockId::new(ops[1]);

            let reload_bb = func.create_block();
            func.blocks[reload_bb.index()].cold = func.blocks[call_bb.index()].cold;
            func.blocks[reload_bb.index()].region = func.blocks[call_bb.index()].region;
            let base_r = append_slot_addr(func, reload_bb, slot);
            for k in 0..num_fields {
                let src_k = if k == 0 {
                    base_r
                } else {
                    let off_c = append_const_int(func, reload_bb, TypeId::I64, (k * 8) as u128);
                    append_binop(func, reload_bb, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
                };
                let val = append_load(func, reload_bb, src_k, resolved_types[k], 8);
                let sa = append_slot_addr(func, reload_bb, shadow[k]);
                append_store(func, reload_bb, sa, val, 8);
            }
            append_jump(func, reload_bb, normal_bb);

            ops[0] = reload_bb.raw();
            let (os, ol) = func.push_operands(&ops);
            func.insts[call_iid.index()].ops_start = os;
            func.insts[call_iid.index()].ops_len = ol;
            rename_phi_pred(func, normal_bb, call_bb, reload_bb);

            unwind_reloads.entry(unwind_bb).or_default().push(call_iid);
        }
    }

    // 6. Synchronize shadow slots on unwind paths from any writing `Invoke` passing `slot`.
    for (unwind_bb, s_invokes) in unwind_reloads {
        let s_pred_bbs: FxHashSet<BlockId> = s_invokes
            .iter()
            .map(|&iid| func.inst_links[iid.index()].block)
            .collect();
        let mut all_preds: Vec<BlockId> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            let last = func.blocks[bi].last_inst;
            if !last.is_valid() {
                continue;
            }
            let term = func.insts[last.index()];
            if func.terminator_succs(&term).contains(&unwind_bb) {
                all_preds.push(bb);
            }
        }
        if all_preds.is_empty() {
            continue;
        }
        let lp_iid = func
            .block_insts(unwind_bb)
            .find(|&iid| func.insts[iid.index()].op.is_eh_pad());
        let Some(lp_iid) = lp_iid else {
            continue;
        };
        let after_lp = func.inst_links[lp_iid.index()].next;
        if !after_lp.is_valid() {
            continue;
        }

        if all_preds.iter().all(|p| s_pred_bbs.contains(p)) {
            let base_r = insert_slot_addr_before(func, after_lp, slot);
            for k in 0..num_fields {
                let src_k = if k == 0 {
                    base_r
                } else {
                    let off_c =
                        insert_const_int_before(func, after_lp, TypeId::I64, (k * 8) as u128);
                    insert_binop_before(
                        func,
                        after_lp,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        base_r,
                        off_c,
                    )
                };
                let val = insert_load_before(func, after_lp, src_k, resolved_types[k], 8);
                let sa = insert_slot_addr_before(func, after_lp, shadow[k]);
                insert_store_before(func, after_lp, sa, val, 8);
            }
        } else {
            let bb0_head = func.blocks[0].first_inst;
            let c1 = insert_const_int_before(func, bb0_head, TypeId::I1, 1);
            let c0 = insert_const_int_before(func, bb0_head, TypeId::I1, 0);

            let mut phi_words = Vec::with_capacity(all_preds.len() * 2);
            for &p in &all_preds {
                phi_words.push(p.raw());
                phi_words.push(if s_pred_bbs.contains(&p) {
                    c1.raw()
                } else {
                    c0.raw()
                });
            }
            let next_iid = func.insts.len() as u32;
            let from_s = func.alloc_value(next_iid, TypeId::I1, ValueFlags::NONE);
            let (pos, pol) = func.push_operands(&phi_words);
            let unwind_first = func.blocks[unwind_bb.index()].first_inst;
            let pid = func.insert_inst_before(
                unwind_first,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: pos,
                    ops_len: pol,
                    result: from_s,
                },
            );
            func.values[from_s.index()].def = pid.raw();

            let lp_reload_bb = func.create_block();
            let lp_cont_bb = func.create_block();
            func.blocks[lp_reload_bb.index()].cold = true;
            func.blocks[lp_cont_bb.index()].cold = func.blocks[unwind_bb.index()].cold;
            func.blocks[lp_reload_bb.index()].region = func.blocks[unwind_bb.index()].region;
            func.blocks[lp_cont_bb.index()].region = func.blocks[unwind_bb.index()].region;

            for entry in &mut func.branch_weights {
                if entry.0 == unwind_bb {
                    entry.0 = lp_cont_bb;
                }
            }
            let mut tail = Vec::new();
            let mut cur = after_lp;
            while cur.is_valid() {
                tail.push(cur);
                cur = func.inst_links[cur.index()].next;
            }
            for iid in tail {
                func.unlink_inst(iid);
                append_existing_inst(func, lp_cont_bb, iid);
            }
            let last = func.blocks[lp_cont_bb.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                let mut seen: FxHashSet<BlockId> = FxHashSet::default();
                for succ in func.terminator_succs(&term) {
                    if seen.insert(succ) {
                        rename_phi_pred(func, succ, unwind_bb, lp_cont_bb);
                    }
                }
            }

            append_branch(func, unwind_bb, from_s, lp_reload_bb, lp_cont_bb);

            let base_r = append_slot_addr(func, lp_reload_bb, slot);
            for k in 0..num_fields {
                let src_k = if k == 0 {
                    base_r
                } else {
                    let off_c =
                        append_const_int(func, lp_reload_bb, TypeId::I64, (k * 8) as u128);
                    append_binop(
                        func,
                        lp_reload_bb,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        base_r,
                        off_c,
                    )
                };
                let val = append_load(func, lp_reload_bb, src_k, resolved_types[k], 8);
                let sa = append_slot_addr(func, lp_reload_bb, shadow[k]);
                append_store(func, lp_reload_bb, sa, val, 8);
            }
            append_jump(func, lp_reload_bb, lp_cont_bb);
        }
    }

    true
}

fn is_extern_global_allocator_zst_self(module: &Module, fid: FuncId, param_idx: usize) -> bool {
    if param_idx != 0 {
        return false;
    }
    let Some(ext) = module.extern_func(fid) else {
        return false;
    };
    if ext.sig.variadic || ext.sig.params.first() != Some(&TypeId::PTR) {
        return false;
    }
    let name = ext.name.as_str();
    let is_global_alloc_impl = (name.contains("5alloc5alloc")
        && name.contains("6Global")
        && name.contains("4core5alloc9Allocator"))
        || (name.contains("alloc..alloc..Global") && name.contains("core..alloc..Allocator"));
    if !is_global_alloc_impl {
        return false;
    }
    name.ends_with("4grow")
        || name.ends_with("11grow_zeroed")
        || name.ends_with("6shrink")
        || name.ends_with("8allocate")
        || name.ends_with("15allocate_zeroed")
        || name.ends_with("10deallocate")
        || name.contains("4grow17h")
        || name.contains("11grow_zeroed17h")
        || name.contains("6shrink17h")
        || name.contains("8allocate17h")
        || name.contains("15allocate_zeroed17h")
        || name.contains("10deallocate17h")
}

// ===========================================================================
// 5. Guarded Loop Local `i64` -> `i32` Array Narrowing (`NarrowLoopArrayPass`)
// ===========================================================================

/// Matches `v == n * 8` (`Shl(n, 3)`, `Mul(n, 8)`, `Mul(8, n)`, or
/// `ExtractResult(MulOverflow(n, 8), 0)`).
fn extract_mul_by_8(func: &Function, v: ValueId) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Shl if ops.len() >= 2 => {
            if const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(3) {
                Some(ValueId::new(ops[0]))
            } else {
                None
            }
        }
        Opcode::Mul if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(8) {
                Some(a)
            } else if const_int_of(func, a).map(|(c, _)| c) == Some(8) {
                Some(b)
            } else {
                None
            }
        }
        Opcode::ExtractResult if !ops.is_empty() && inst.aux == 0 => {
            let agg_v = ValueId::new(ops[0]);
            let agg_m = func
                .value_meta(agg_v)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
            let agg_inst = func.insts.get(agg_m.def as usize)?;
            if agg_inst.op != Opcode::MulOverflow {
                return None;
            }
            let aops = func.inst_raw_operands(agg_inst);
            if aops.len() < 2 {
                return None;
            }
            let a = ValueId::new(aops[0]);
            let b = ValueId::new(aops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(8) {
                Some(a)
            } else if const_int_of(func, a).map(|(c, _)| c) == Some(8) {
                Some(b)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Checks if a pointer value is a benign non-heap constant (`null`, dangling small align `<= 16`,
/// `undef`/`poison`, or a load from an immutable rodata global containing a small constant `<= 16`).
fn is_benign_nonheap_ptr(func: &Function, module: &Module, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => true,
        Opcode::IntToPtr if !ops.is_empty() => {
            const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c <= 16)
        }
        Opcode::Bitcast if !ops.is_empty() => {
            is_benign_nonheap_ptr(func, module, ValueId::new(ops[0]))
        }
        Opcode::Load if !ops.is_empty() && !inst.flags.contains(InstFlags::VOLATILE) => {
            let addr = ValueId::new(ops[0]);
            let Some(am) = func
                .value_meta(addr)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
            else {
                return false;
            };
            let Some(ai) = func.insts.get(am.def as usize) else {
                return false;
            };
            if ai.op != Opcode::AddrOfGlobal || ai.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                return false;
            }
            let aops = func.inst_raw_operands(ai);
            if aops.is_empty() {
                return false;
            }
            let did = DataId::new(aops[0]);
            let Some(dobj) = module.data_objects.get(did.index()) else {
                return false;
            };
            !dobj.writable
                && dobj.relocs.is_empty()
                && dobj.bytes.len() >= 8
                && u64::from_le_bytes(dobj.bytes[..8].try_into().unwrap()) <= 16
        }
        _ => false,
    }
}

/// Structural proof that `callee_id` is a trivial buffer-only `Vec<T>` drop glue:
/// it only reads the `{cap, ptr, len}` fields of its single pointer parameter `param[0]`,
/// never dereferences the heap buffer pointer loaded from `param[0]`, performs zero writes,
/// and only calls `___rust_dealloc`.
fn is_dealloc_only_vec_drop_glue(module: &Module, callee_id: FuncId) -> bool {
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.params.len() != 1
        || callee.sig.params.first() != Some(&TypeId::PTR)
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return false;
    }
    let live = collect_live_insts(callee);
    let mut param_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    param_ptrs.insert(callee.params[0]);
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            if !inst.result.is_valid() || param_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                && !ops.is_empty()
                && param_ptrs.contains(&ValueId::new(ops[0]))
            {
                param_ptrs.insert(inst.result);
                progress = true;
            }
        }
    }
    let mut saw_dealloc = false;
    for &iid in &live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                if !param_ptrs.contains(&ValueId::new(ops[0])) {
                    return false;
                }
            }
            Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::IndirectCall
            | Opcode::InlineAsm | Opcode::InlineAsmBr
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg => return false,
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc) {
                    return false;
                }
                saw_dealloc = true;
            }
            _ => {}
        }
    }
    saw_dealloc
}

/// Checks if `dst_ptr` points into a local stack slot whose ONLY escaping uses across the
/// function are `Call`/`Invoke` to `is_dealloc_only_vec_drop_glue` (plus stores/lifetimes).
fn is_dealloc_only_slot_store(
    func: &Function,
    module: &Module,
    live_insts: &[InstId],
    dst_ptr: ValueId,
) -> bool {
    let Some((slot, _)) = slot_and_const_offset(func, dst_ptr) else {
        return false;
    };
    let mut slot_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || slot_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let is_slot_ptr = (inst.op == Opcode::AddrOfSlot
                && !ops.is_empty()
                && SlotId::new(ops[0]) == slot)
                || (matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && !ops.is_empty()
                    && slot_ptrs.contains(&ValueId::new(ops[0])));
            if is_slot_ptr {
                slot_ptrs.insert(inst.result);
                progress = true;
            }
        }
    }
    if slot_ptrs.is_empty() {
        return false;
    }
    let mut saw_drop = false;
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && slot_ptrs.contains(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| slot_ptrs.contains(&u)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Store if ops.len() >= 2 => {
                if !slot_ptrs.contains(&ValueId::new(ops[0]))
                    || slot_ptrs.contains(&ValueId::new(ops[1]))
                {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if !is_dealloc_only_vec_drop_glue(module, cid) {
                    return false;
                }
                let args = call_arg_slice(func, &inst);
                if args.len() != 1 || !slot_ptrs.contains(&ValueId::new(args[0])) {
                    return false;
                }
                saw_drop = true;
            }
            _ => return false,
        }
    }
    saw_drop
}

enum NSource {
    Outside(ValueId),
    HoistSlotLoad {
        orig_val: ValueId,
        slot: SlotId,
        off: u64,
        align: u32,
    },
}

fn narrow_loop_i64_arrays(func: &mut Function, module: &Module) -> bool {
    let cfg_info = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg_info);
    let loops = LoopForest::compute(func, &cfg_info, &dom);
    if loops.loops.is_empty() {
        return false;
    }
    let live_insts = collect_live_insts(func);
    for lp in &loops.loops {
        if try_narrow_loop_i64_alloc(func, module, &cfg_info, &dom, lp, &live_insts) {
            return true;
        }
    }
    false
}

/// Whether anything in `lp` may write to `slot`, which `slot_ptr` points into, whichever way the
/// address is computed, or passes the slot on to a call.
fn loop_may_write_slot(
    func: &Function,
    module: &Module,
    lp: &LoopInfo,
    slot: SlotId,
    slot_ptr: ValueId,
) -> bool {
    let escapes = compute_escape_map(func, None);
    let escaped = escapes.get(slot.index()) == Some(&EscapeKind::GlobalEscape);
    let reaches_slot = |raw: &u32| {
        let ptr = ValueId::new(*raw);
        func.value_type(ptr) == Some(TypeId::PTR)
            && alias_with_module(func, Some(module), &escapes, ptr, 0, slot_ptr, 0)
                != AliasResult::NoAlias
    };
    let is_allocator = |inst: &Inst| {
        func.aux_calls.get(inst.aux as usize).is_some_and(|call| match call.target {
            CallTarget::Direct(callee) => classify_callee_allocator(module, callee).is_some(),
            _ => false,
        })
    };
    let mut insts = lp.blocks.iter().flat_map(|&bb| func.block_insts(bb));
    insts.any(|iid| {
        let inst = func.insts[iid.index()];
        let first = func.inst_raw_operands(&inst).first();
        match inst.op {
            Opcode::Call | Opcode::Invoke => {
                (escaped && !is_allocator(&inst))
                    || call_arg_slice(func, &inst).iter().any(reaches_slot)
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => first == Some(&slot.raw()),
            op if op.is_terminator() => false,
            Opcode::Load | Opcode::VecMaskedLoad => false,
            Opcode::AtomicLoad => escaped && inst.aux != AtomicOrder::Relaxed as u16,
            _ if classify_inst_effect(func, &inst, None) <= EffectKind::ReadOnly => false,
            _ => first.is_none_or(reaches_slot),
        }
    })
}

fn try_narrow_loop_i64_alloc(
    func: &mut Function,
    module: &Module,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    live_insts: &[InstId],
) -> bool {
    let Some(ph) = lp.preheader else {
        return false;
    };
    if lp.blocks.is_empty() || lp.blocks.len() > 128 {
        return false;
    }
    let ph_last = func.blocks[ph.index()].last_inst;
    if !ph_last.is_valid() {
        return false;
    }
    let ph_term = func.insts[ph_last.index()];
    if ph_term.op != Opcode::Jump
        || func.inst_raw_operands(&ph_term).first().copied() != Some(lp.header.raw())
    {
        return false;
    }

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Reject unsupported instructions inside `L` so cloning stays simple and verifier-clean.
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let op = func.insts[iid.index()].op;
            if matches!(
                op,
                Opcode::Switch
                    | Opcode::InlineAsm | Opcode::InlineAsmBr
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::VecShuffle
                    | Opcode::LandingPad
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupPad
                    | Opcode::CleanupRet
                    | Opcode::CatchRet
            ) {
                return false;
            }
        }
    }

    // Find a candidate `___rust_alloc(n * 8, 8)` inside `L`.
    let mut candidate: Option<(InstId, ValueId, ValueId)> = None;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || !inst.result.is_valid() {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(cid) = cd.target else {
                continue;
            };
            if classify_callee_allocator(module, cid) != Some(AllocatorKind::Alloc) {
                continue;
            }
            let args = call_arg_slice(func, &inst);
            if args.len() != 2 {
                continue;
            }
            let byte_sz = ValueId::new(args[0]);
            let align_v = ValueId::new(args[1]);
            if const_int_of(func, align_v).map(|(c, _)| c) != Some(8) {
                continue;
            }
            if let Some(n_val) = extract_mul_by_8(func, byte_sz)
                && func.value_type(n_val) == Some(TypeId::I64)
            {
                candidate = Some((iid, byte_sz, n_val));
                break;
            }
        }
        if candidate.is_some() {
            break;
        }
    }
    let Some((alloc_iid, alloc_byte_sz, n_val)) = candidate else {
        return false;
    };

    // Guard against re-narrowing a loop that is already guarded by `n <= i32::MAX` from `ph`
    // or whose preheader predecessor already branches on `n <= i32::MAX`.
    for &pred in cfg_info.preds(ph) {
        let last = func.blocks[pred.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
            let bops = func.inst_raw_operands(&func.insts[last.index()]);
            if !bops.is_empty()
                && let Some(cm) = func.value_meta(ValueId::new(bops[0]))
                && !cm.flags.contains(ValueFlags::IS_PARAM)
                && let Some(ci) = func.insts.get(cm.def as usize)
                && ci.op == Opcode::ICmp
                && ICmpPred::from_u16(ci.aux) == Some(ICmpPred::Ule)
                && func.inst_raw_operands(ci).get(1).is_some_and(|&w| {
                    const_int_of(func, ValueId::new(w)).map(|(c, _)| c) == Some(i32::MAX as u128)
                })
            {
                return false;
            }
        }
    }

    // Resolve `n_val` at `ph`: either already dominates `ph`, or is an invariant non-escaping
    // stack-slot load inside `L` (e.g., `edges.len()`).
    let n_source = {
        let meta = match func.value_meta(n_val) {
            Some(m) => *m,
            None => return false,
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            NSource::Outside(n_val)
        } else {
            let def_bb = func.inst_links[meta.def as usize].block;
            if !loop_blocks.contains(&def_bb) && dom.dominates(def_bb, ph) {
                NSource::Outside(n_val)
            } else if loop_blocks.contains(&def_bb) {
                let def_inst = func.insts[meta.def as usize];
                let dops = func.inst_raw_operands(&def_inst);
                if def_inst.op != Opcode::Load
                    || def_inst.flags.contains(InstFlags::VOLATILE)
                    || dops.is_empty()
                {
                    return false;
                }
                let Some((slot, off)) = slot_and_const_offset(func, ValueId::new(dops[0])) else {
                    return false;
                };
                if loop_may_write_slot(func, module, lp, slot, ValueId::new(dops[0])) {
                    return false;
                }
                let align = dops.get(1).copied().unwrap_or(8).clamp(1, 8);
                NSource::HoistSlotLoad {
                    orig_val: n_val,
                    slot,
                    off,
                    align,
                }
            } else {
                return false;
            }
        }
    };

    // Track all base pointers (offset 0) and integer-cast carriers (`ptrtoint`/`inttoptr`,
    // `PtrOffset(_, 0)`, `Bitcast`, `Phi`, `Select`) derived from `alloc_iid.result` using a
    // greatest-fixed-point (optimistic expand + sound prune) closure so loop-carried Phi SCCs
    // (such as `cache_loop_alloc_pairs` cache pointers) are tracked cleanly.
    let alloc_res = func.insts[alloc_iid.index()].result;
    let mut base_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut base_ints: FxHashSet<ValueId> = FxHashSet::default();
    base_ptrs.insert(alloc_res);
    // Phase 1: optimistic forward expansion.
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if !base_ptrs.contains(&inst.result) {
                match inst.op {
                    Opcode::Bitcast if !ops.is_empty() => {
                        if func.value_type(inst.result) == Some(TypeId::PTR)
                            && base_ptrs.contains(&ValueId::new(ops[0]))
                        {
                            base_ptrs.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        if base_ptrs.contains(&ValueId::new(ops[0]))
                            && const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(0)
                        {
                            base_ptrs.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::IntToPtr if !ops.is_empty() => {
                        if base_ints.contains(&ValueId::new(ops[0])) {
                            base_ptrs.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::Phi if func.value_type(inst.result) == Some(TypeId::PTR) => {
                        if func
                            .phi_incomings(&inst)
                            .iter()
                            .any(|&(_, v)| base_ptrs.contains(&v))
                        {
                            base_ptrs.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::Select
                        if ops.len() >= 3
                            && func.value_type(inst.result) == Some(TypeId::PTR) =>
                    {
                        let t = ValueId::new(ops[1]);
                        let f = ValueId::new(ops[2]);
                        if base_ptrs.contains(&t) || base_ptrs.contains(&f) {
                            base_ptrs.insert(inst.result);
                            progress = true;
                        }
                    }
                    _ => {}
                }
            }
            if !base_ints.contains(&inst.result) {
                match inst.op {
                    Opcode::PtrToInt if !ops.is_empty() => {
                        if base_ptrs.contains(&ValueId::new(ops[0])) {
                            base_ints.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::Phi if func.value_type(inst.result) == Some(TypeId::I64) => {
                        if func
                            .phi_incomings(&inst)
                            .iter()
                            .any(|&(_, v)| base_ints.contains(&v))
                        {
                            base_ints.insert(inst.result);
                            progress = true;
                        }
                    }
                    Opcode::Select
                        if ops.len() >= 3
                            && func.value_type(inst.result) == Some(TypeId::I64) =>
                    {
                        let t = ValueId::new(ops[1]);
                        let f = ValueId::new(ops[2]);
                        if base_ints.contains(&t) || base_ints.contains(&f) {
                            base_ints.insert(inst.result);
                            progress = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    // Phase 2: sound greatest-fixed-point pruning of any Phi/Select merging unknown values.
    let mut pruned = true;
    while pruned {
        pruned = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || inst.result == alloc_res {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if base_ptrs.contains(&inst.result) {
                let keep = match inst.op {
                    Opcode::Bitcast | Opcode::PtrOffset => {
                        !ops.is_empty() && base_ptrs.contains(&ValueId::new(ops[0]))
                    }
                    Opcode::IntToPtr => {
                        !ops.is_empty() && base_ints.contains(&ValueId::new(ops[0]))
                    }
                    Opcode::Phi => {
                        let incs = func.phi_incomings(&inst);
                        !incs.is_empty()
                            && incs.iter().all(|&(_, v)| {
                                base_ptrs.contains(&v) || is_benign_nonheap_ptr(func, module, v)
                            })
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        let t = ValueId::new(ops[1]);
                        let f = ValueId::new(ops[2]);
                        (base_ptrs.contains(&t) || is_benign_nonheap_ptr(func, module, t))
                            && (base_ptrs.contains(&f) || is_benign_nonheap_ptr(func, module, f))
                    }
                    _ => false,
                };
                if !keep {
                    base_ptrs.remove(&inst.result);
                    pruned = true;
                }
            }
            if base_ints.contains(&inst.result) {
                let keep = match inst.op {
                    Opcode::PtrToInt => {
                        !ops.is_empty() && base_ptrs.contains(&ValueId::new(ops[0]))
                    }
                    Opcode::Phi => {
                        let incs = func.phi_incomings(&inst);
                        !incs.is_empty()
                            && incs.iter().all(|&(_, v)| {
                                base_ints.contains(&v)
                                    || const_int_of(func, v).is_some_and(|(c, _)| c <= 16)
                            })
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        let t = ValueId::new(ops[1]);
                        let f = ValueId::new(ops[2]);
                        (base_ints.contains(&t)
                            || const_int_of(func, t).is_some_and(|(c, _)| c <= 16))
                            && (base_ints.contains(&f)
                                || const_int_of(func, f).is_some_and(|(c, _)| c <= 16))
                    }
                    _ => false,
                };
                if !keep {
                    base_ints.remove(&inst.result);
                    pruned = true;
                }
            }
        }
    }

    // Verify no `base_int` escapes (only `ICmp`, `IntToPtr` in `base_ptrs`, or `Phi`/`Select` in `base_ints`).
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if !inst_uses_any(func, &inst, |u| base_ints.contains(&u)) {
            continue;
        }
        let ok = inst.op == Opcode::ICmp
            || (inst.op == Opcode::IntToPtr
                && inst.result.is_valid()
                && base_ptrs.contains(&inst.result))
            || (matches!(inst.op, Opcode::Phi | Opcode::Select)
                && inst.result.is_valid()
                && base_ints.contains(&inst.result));
        if !ok {
            return false;
        }
    }

    // Collect `elem_ptrs`: `PtrOffset(base_ptr, idx * 8)` (offset-0 already tracked in `base_ptrs`).
    let mut elem_ptrs: FxHashMap<ValueId, (InstId, Option<ValueId>)> = FxHashMap::default();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::PtrOffset && inst.result.is_valid() {
            if base_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2 && base_ptrs.contains(&ValueId::new(ops[0])) {
                let bb = func.inst_links[iid.index()].block;
                if !loop_blocks.contains(&bb) {
                    return false;
                }
                let off_v = ValueId::new(ops[1]);
                if let Some(idx) = extract_mul_by_8(func, off_v) {
                    elem_ptrs.insert(inst.result, (iid, Some(idx)));
                } else {
                    return false;
                }
            }
        }
    }

    // Collect all size values matching `n_val * 8` inside `L` (and their Phi/Select cache carriers).
    let mut size_mul8_vals: FxHashSet<ValueId> = FxHashSet::default();
    size_mul8_vals.insert(alloc_byte_sz);
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() && extract_mul_by_8(func, inst.result) == Some(n_val) {
                size_mul8_vals.insert(inst.result);
            }
        }
    }

    // Track `c_sz` cache carriers (`Phi` / `Select` merging `size_mul8_vals` and `0`) via
    // greatest-fixed-point closure so loop-carried `c_sz` Phi SCCs are tracked cleanly.
    let mut size_carriers: FxHashSet<ValueId> = size_mul8_vals.clone();
    let mut sz_prog = true;
    while sz_prog {
        sz_prog = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || size_carriers.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi => {
                    if func
                        .phi_incomings(&inst)
                        .iter()
                        .any(|&(_, v)| size_carriers.contains(&v))
                    {
                        size_carriers.insert(inst.result);
                        sz_prog = true;
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    let t = ValueId::new(ops[1]);
                    let f = ValueId::new(ops[2]);
                    if size_carriers.contains(&t) || size_carriers.contains(&f) {
                        size_carriers.insert(inst.result);
                        sz_prog = true;
                    }
                }
                _ => {}
            }
        }
    }
    let mut sz_pruned = true;
    while sz_pruned {
        sz_pruned = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid()
                || !size_carriers.contains(&inst.result)
                || size_mul8_vals.contains(&inst.result)
            {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let keep = match inst.op {
                Opcode::Phi => {
                    let incs = func.phi_incomings(&inst);
                    !incs.is_empty()
                        && incs.iter().all(|&(_, v)| {
                            size_carriers.contains(&v)
                                || const_int_of(func, v).map(|(c, _)| c) == Some(0)
                        })
                }
                Opcode::Select if ops.len() >= 3 => {
                    let t = ValueId::new(ops[1]);
                    let f = ValueId::new(ops[2]);
                    (size_carriers.contains(&t)
                        || const_int_of(func, t).map(|(c, _)| c) == Some(0))
                        && (size_carriers.contains(&f)
                            || const_int_of(func, f).map(|(c, _)| c) == Some(0))
                }
                _ => false,
            };
            if !keep {
                size_carriers.remove(&inst.result);
                sz_pruned = true;
            }
        }
    }

    // Classify and verify EVERY use of every `base_ptr` and `elem_ptr` across the entire function.
    let mut narrow_loads: Vec<InstId> = Vec::new();
    let mut narrow_stores: Vec<(InstId, ValueId)> = Vec::new();
    let mut narrow_memsets: Vec<InstId> = Vec::new();
    let mut dealloc_in_loop: Vec<InstId> = Vec::new();
    let mut narrow_alloc_size = true;

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if iid == alloc_iid {
            continue;
        }
        let bb = func.inst_links[iid.index()].block;
        let uses_base = inst_uses_any(func, &inst, |u| base_ptrs.contains(&u));
        let uses_elem = inst_uses_any(func, &inst, |u| elem_ptrs.contains_key(&u));
        if !uses_base && !uses_elem {
            continue;
        }
        if matches!(
            inst.op,
            Opcode::Phi | Opcode::Select | Opcode::Bitcast | Opcode::PtrOffset
        ) && inst.result.is_valid()
            && base_ptrs.contains(&inst.result)
        {
            continue;
        }
        if inst.op == Opcode::PtrToInt
            && inst.result.is_valid()
            && base_ints.contains(&inst.result)
        {
            continue;
        }
        if inst.op == Opcode::PtrOffset
            && inst.result.is_valid()
            && elem_ptrs.contains_key(&inst.result)
        {
            continue;
        }

        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ICmp | Opcode::PtrToInt => {
                if uses_elem {
                    return false;
                }
            }
            Opcode::Load if !ops.is_empty() && inst.result.is_valid() => {
                if !loop_blocks.contains(&bb)
                    || inst.flags.contains(InstFlags::VOLATILE)
                    || func.value_type(inst.result) != Some(TypeId::I64)
                {
                    return false;
                }
                let p = ValueId::new(ops[0]);
                if !base_ptrs.contains(&p) && !elem_ptrs.contains_key(&p) {
                    return false;
                }
                narrow_loads.push(iid);
            }
            Opcode::Store if ops.len() >= 2 => {
                let p = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if base_ptrs.contains(&val) {
                    // Allow storing the base pointer into a local `Vec` struct slot whose ONLY
                    // escaping use is a trivial buffer-only `drop_glue` (dealloc only, never reads
                    // elements). Keep `alloc`/`dealloc` at original `n * 8` size for exact ABI match.
                    if !uses_elem
                        && !inst.flags.contains(InstFlags::VOLATILE)
                        && is_dealloc_only_slot_store(func, module, live_insts, p)
                    {
                        narrow_alloc_size = false;
                        continue;
                    }
                    return false;
                }
                if elem_ptrs.contains_key(&val) {
                    return false;
                }
                if !loop_blocks.contains(&bb) || inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if (!base_ptrs.contains(&p) && !elem_ptrs.contains_key(&p))
                    || func.value_type(val) != Some(TypeId::I64)
                {
                    return false;
                }
                narrow_stores.push((iid, val));
            }
            Opcode::Memset if ops.len() >= 3 => {
                if !loop_blocks.contains(&bb)
                    || inst.flags.contains(InstFlags::VOLATILE)
                    || uses_elem
                {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let byte_v = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if !base_ptrs.contains(&dst)
                    || !matches!(const_int_of(func, byte_v).map(|(c, _)| c), Some(0 | 0xFF))
                    || !size_mul8_vals.contains(&len_v)
                {
                    return false;
                }
                narrow_memsets.push(iid);
            }
            Opcode::Call | Opcode::Invoke => {
                if uses_elem {
                    return false;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc) {
                    return false;
                }
                let args = call_arg_slice(func, &inst);
                if args.len() != 3
                    || !base_ptrs.contains(&ValueId::new(args[0]))
                    || !size_carriers.contains(&ValueId::new(args[1]))
                {
                    return false;
                }
                // If dealloc uses a dynamic align Phi (from loop-cached alloc) instead of const 8,
                // keep `alloc`/`dealloc` at original `n * 8` size.
                if const_int_of(func, ValueId::new(args[2])).map(|(c, _)| c) != Some(8) {
                    narrow_alloc_size = false;
                }
                if loop_blocks.contains(&bb) {
                    dealloc_in_loop.push(iid);
                }
            }
            _ => return false,
        }
    }

    if narrow_loads.is_empty() || narrow_stores.is_empty() {
        return false;
    }

    // Determine whether we can also narrow `alloc`/`dealloc` byte sizes (`n * 8 -> n * 4`),
    // or safely keep `alloc`/`dealloc` at `n * 8` and narrow only `Memset` + element accesses.
    let mut sz_rewrite_uses: Vec<(InstId, ValueId)> = Vec::new();
    if narrow_alloc_size {
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let mut touched: Vec<ValueId> = Vec::new();
                for_each_inst_value_use(func, &inst, |u| {
                    if size_mul8_vals.contains(&u) && !touched.contains(&u) {
                        touched.push(u);
                    }
                });
                if touched.is_empty() {
                    continue;
                }
                let allow = iid == alloc_iid
                    || narrow_memsets.contains(&iid)
                    || dealloc_in_loop.contains(&iid)
                    || (matches!(inst.op, Opcode::Phi | Opcode::Select)
                        && inst.result.is_valid()
                        && size_carriers.contains(&inst.result))
                    || (inst.op == Opcode::ICmp && {
                        let ops = func.inst_raw_operands(&inst);
                        ops.len() >= 2 && {
                            let a = ValueId::new(ops[0]);
                            let b = ValueId::new(ops[1]);
                            let other = if size_mul8_vals.contains(&a) { b } else { a };
                            size_carriers.contains(&other)
                                || const_int_of(func, other).is_some_and(|(c, _)| {
                                    c == 0
                                        || c == 0x7FFF_FFFF_FFFF_FFF8
                                        || c == (i64::MAX as u128)
                                })
                        }
                    })
                    || (matches!(inst.op, Opcode::Call | Opcode::Invoke)
                        && func.blocks[bb.index()].cold);
                if !allow {
                    narrow_alloc_size = false;
                    sz_rewrite_uses.clear();
                    break;
                }
                for u in touched {
                    sz_rewrite_uses.push((iid, u));
                }
            }
            if !narrow_alloc_size {
                break;
            }
        }
    }
    if !narrow_alloc_size {
        // Keep `alloc`, `dealloc`, and `c_sz` at `n * 8`; rewrite ONLY `Memset` length to `n * 4`.
        for &miid in &narrow_memsets {
            let ops = func.inst_raw_operands(&func.insts[miid.index()]);
            if ops.len() >= 3 {
                sz_rewrite_uses.push((miid, ValueId::new(ops[2])));
            }
        }
    }

    // Prove via DomTree DFS that every stored value in `narrow_stores` is in `{0, u64::MAX} ∪ [0, n)`.
    let store_set: FxHashMap<InstId, ValueId> = narrow_stores.iter().copied().collect();
    let mut proven_stores: FxHashSet<InstId> = FxHashSet::default();
    {
        enum Ev {
            Enter(BlockId, Option<ValueId>),
            Leave,
        }
        let mut known_lt_n: FxHashSet<ValueId> = FxHashSet::default();
        let mut undo: Vec<ValueId> = Vec::new();
        let mut marks: Vec<usize> = Vec::new();
        let mut stack = vec![Ev::Enter(BlockId::new(0), None)];
        while let Some(ev) = stack.pop() {
            match ev {
                Ev::Leave => {
                    if let Some(m) = marks.pop() {
                        while undo.len() > m {
                            if let Some(v) = undo.pop() {
                                known_lt_n.remove(&v);
                            }
                        }
                    }
                }
                Ev::Enter(bb, fact) => {
                    marks.push(undo.len());
                    if let Some(v) = fact
                        && known_lt_n.insert(v)
                    {
                        undo.push(v);
                    }
                    let mut branch_fact: Option<(ValueId, BlockId)> = None;
                    for iid in func.block_insts(bb) {
                        if let Some(&val) = store_set.get(&iid) {
                            let ok_const = matches!(
                                const_int_of(func, val).map(|(c, _)| c),
                                Some(0) | Some(0xFFFF_FFFF_FFFF_FFFF)
                            );
                            if ok_const || known_lt_n.contains(&val) {
                                proven_stores.insert(iid);
                            }
                        }
                        let inst = func.insts[iid.index()];
                        if inst.op == Opcode::Branch {
                            let ops = func.inst_raw_operands(&inst);
                            if ops.len() >= 3 {
                                let cond = ValueId::new(ops[0]);
                                let t_bb = BlockId::new(ops[1]);
                                let f_bb = BlockId::new(ops[2]);
                                if t_bb != f_bb
                                    && let Some((lhs, rhs, holds_on_true)) =
                                        extract_ult_cond(func, cond)
                                    && rhs == n_val
                                {
                                    let target = if holds_on_true { t_bb } else { f_bb };
                                    branch_fact = Some((lhs, target));
                                }
                            }
                        }
                    }
                    stack.push(Ev::Leave);
                    for &child in dom.children(bb).iter().rev() {
                        let cf = if let Some((v, tgt)) = branch_fact
                            && child == tgt
                            && !cfg_info.preds(child).is_empty()
                            && cfg_info
                                .preds(child)
                                .iter()
                                .all(|&p| p == bb || dom.dominates(child, p))
                        {
                            Some(v)
                        } else {
                            None
                        };
                        stack.push(Ev::Enter(child, cf));
                    }
                }
            }
        }
    }
    if proven_stores.len() != narrow_stores.len() {
        return false;
    }

    // Collect all values defined inside `L` and verify every outside-`L` use is either:
    // (a) a Phi incoming from a predecessor in `L`, or
    // (b) in a block (or Phi incoming predecessor) dominated by `lp.header` so Braun et al.
    //     recursive SSA reconstruction can place exact join Phis across `L` and `L_narrow`.
    let mut vals_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                vals_in_loop.insert(res);
            }
        }
    }
    let mut outside_inst_uses: Vec<(InstId, BlockId, ValueId)> = Vec::new();
    let mut outside_phi_uses: Vec<(InstId, BlockId, ValueId)> = Vec::new();
    for &iid in live_insts {
        let u_bb = func.inst_links[iid.index()].block;
        if loop_blocks.contains(&u_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            for (pred, v) in func.phi_incomings(&inst) {
                if vals_in_loop.contains(&v) && !loop_blocks.contains(&pred) {
                    if dom.dominates(lp.header, pred) {
                        outside_phi_uses.push((iid, pred, v));
                    } else {
                        return false;
                    }
                }
            }
            continue;
        }
        let mut seen_u: Vec<ValueId> = Vec::new();
        let mut bad = false;
        for_each_inst_value_use(func, &inst, |u| {
            if vals_in_loop.contains(&u) && !seen_u.contains(&u) {
                seen_u.push(u);
                if dom.dominates(lp.header, u_bb) {
                    outside_inst_uses.push((iid, u_bb, u));
                } else {
                    bad = true;
                }
            }
        });
        if bad {
            return false;
        }
    }

    // All soundness checks passed! Materialize `n_ph` and `narrow_bytes = Shl_nuw(n_ph, 2)` in `ph`.
    let n_ph = match n_source {
        NSource::Outside(v) => v,
        NSource::HoistSlotLoad {
            slot, off, align, ..
        } => {
            let base = insert_slot_addr_before(func, ph_last, slot);
            let addr = if off == 0 {
                base
            } else {
                let c_off = insert_const_int_before(func, ph_last, TypeId::I64, u128::from(off));
                insert_binop_before(func, ph_last, Opcode::PtrOffset, TypeId::PTR, base, c_off)
            };
            insert_load_before(func, ph_last, addr, TypeId::I64, align)
        }
    };
    let c2_ph = insert_const_int_before(func, ph_last, TypeId::I64, 2);
    let narrow_bytes = {
        let next_iid = func.insts.len() as u32;
        let res = func.alloc_value(next_iid, TypeId::I64, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[n_ph.raw(), c2_ph.raw()]);
        let iid = func.insert_inst_before(
            ph_last,
            Inst {
                op: Opcode::Shl,
                flags: InstFlags::NUW,
                aux: 0,
                ops_start: os,
                ops_len: ol,
                result: res,
            },
        );
        func.values[res.index()].def = iid.raw();
        res
    };

    // Clone all blocks of `L` into `L_narrow`.
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &bb in &lp.blocks {
        let cbb = func.create_block();
        func.blocks[cbb.index()].cold = func.blocks[bb.index()].cold;
        func.blocks[cbb.index()].region = func.blocks[bb.index()].region;
        bb_map.insert(bb, cbb);
    }

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut inst_map: FxHashMap<InstId, InstId> = FxHashMap::default();
    let mut cloned_insts: Vec<InstId> = Vec::new();

    for &bb in &lp.blocks {
        let cbb = bb_map[&bb];
        let orig_insts: Vec<InstId> = func.block_insts(bb).collect();
        for oiid in orig_insts {
            let oinst = func.insts[oiid.index()];
            let (ops_start, ops_len) = if oinst.ops_len == 0 {
                (oinst.ops_start, 0)
            } else {
                let mut words = func.inst_raw_operands(&oinst).to_vec();
                match oinst.op {
                    Opcode::Jump if !words.is_empty() => {
                        let t = BlockId::new(words[0]);
                        if let Some(&ct) = bb_map.get(&t) {
                            words[0] = ct.raw();
                        }
                    }
                    Opcode::Branch if words.len() >= 3 => {
                        for w in &mut words[1..=2] {
                            let t = BlockId::new(*w);
                            if let Some(&ct) = bb_map.get(&t) {
                                *w = ct.raw();
                            }
                        }
                    }
                    Opcode::Invoke if words.len() >= 2 => {
                        for w in &mut words[0..=1] {
                            let t = BlockId::new(*w);
                            if let Some(&ct) = bb_map.get(&t) {
                                *w = ct.raw();
                            }
                        }
                    }
                    Opcode::Phi => {
                        let mut i = 0;
                        while i + 1 < words.len() {
                            let p = BlockId::new(words[i]);
                            if let Some(&cp) = bb_map.get(&p) {
                                words[i] = cp.raw();
                            }
                            i += 2;
                        }
                    }
                    _ => {}
                }
                func.push_operands(&words)
            };
            let new_aux = if matches!(oinst.op, Opcode::Call | Opcode::Invoke) {
                let cd = func.aux_calls[oinst.aux as usize].clone();
                let idx = func.aux_calls.len() as u16;
                func.aux_calls.push(cd);
                idx
            } else {
                oinst.aux
            };
            let new_res = if oinst.result.is_valid() {
                let ty = func.values[oinst.result.index()].ty;
                let flags = func.values[oinst.result.index()].flags;
                let next_id = func.insts.len() as u32;
                let nv = func.alloc_value(next_id, ty, flags);
                val_map.insert(oinst.result, nv);
                nv
            } else {
                ValueId::INVALID
            };
            let ciid = func.append_inst(
                cbb,
                Inst {
                    op: oinst.op,
                    flags: oinst.flags,
                    aux: new_aux,
                    ops_start,
                    ops_len,
                    result: new_res,
                },
            );
            if new_res.is_valid() {
                func.values[new_res.index()].def = ciid.raw();
            }
            inst_map.insert(oiid, ciid);
            cloned_insts.push(ciid);
        }
    }

    // Copy branch weights for cloned blocks.
    let mut new_weights = Vec::new();
    for &(b, tw, fw) in &func.branch_weights {
        if let Some(&cb) = bb_map.get(&b) {
            new_weights.push((cb, tw, fw));
        }
    }
    func.branch_weights.extend(new_weights);

    // Remap all intra-loop SSA value uses inside cloned instructions.
    for &ciid in &cloned_insts {
        let inst = func.insts[ciid.index()];
        let mut old_uses: Vec<ValueId> = Vec::new();
        for_each_inst_value_use(func, &inst, |u| {
            if val_map.contains_key(&u) && !old_uses.contains(&u) {
                old_uses.push(u);
            }
        });
        for old_u in old_uses {
            let new_u = val_map[&old_u];
            replace_use_in_inst(func, ciid, old_u, new_u);
        }
    }

    // Update existing Phis in outside blocks whose predecessors include blocks in `L`.
    let mut outside_succs: FxHashSet<BlockId> = FxHashSet::default();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            for succ in func.terminator_succs(&term) {
                if !loop_blocks.contains(&succ) {
                    outside_succs.insert(succ);
                }
            }
        }
    }
    for &succ in &outside_succs {
        let phis: Vec<InstId> = func
            .block_insts(succ)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for pid in phis {
            let inst = func.insts[pid.index()];
            let ops = func.inst_raw_operands(&inst);
            let mut words = ops.to_vec();
            let mut changed_phi = false;
            let mut i = 0;
            while i + 1 < ops.len() {
                let p = BlockId::new(ops[i]);
                let v = ValueId::new(ops[i + 1]);
                if let Some(&cp) = bb_map.get(&p) {
                    let cv = val_map.get(&v).copied().unwrap_or(v);
                    words.push(cp.raw());
                    words.push(cv.raw());
                    changed_phi = true;
                }
                i += 2;
            }
            if changed_phi {
                let (os, ol) = func.push_operands(&words);
                func.insts[pid.index()].ops_start = os;
                func.insts[pid.index()].ops_len = ol;
            }
        }
    }

    // Reconstruct SSA for every loop-defined value used outside `L` via Braun et al. recursive
    // lookup over the post-clone predecessor graph.
    #[allow(clippy::too_many_arguments)]
    fn resolve_outside_val(
        func: &mut Function,
        cfg_info: &CfgInfo,
        loop_blocks: &FxHashSet<BlockId>,
        bb_map: &FxHashMap<BlockId, BlockId>,
        bb: BlockId,
        orig_v: ValueId,
        clone_v: ValueId,
        memo: &mut FxHashMap<(BlockId, ValueId), ValueId>,
    ) -> ValueId {
        if let Some(&v) = memo.get(&(bb, orig_v)) {
            return v;
        }
        if loop_blocks.contains(&bb) {
            return orig_v;
        }
        let mut new_preds: Vec<BlockId> = Vec::new();
        for &p in cfg_info.preds(bb) {
            new_preds.push(p);
            if let Some(&cp) = bb_map.get(&p) {
                new_preds.push(cp);
            }
        }
        if new_preds.len() == 1 {
            let p = new_preds[0];
            let v = if loop_blocks.contains(&p) {
                orig_v
            } else {
                resolve_outside_val(func, cfg_info, loop_blocks, bb_map, p, orig_v, clone_v, memo)
            };
            memo.insert((bb, orig_v), v);
            return v;
        }
        // Pre-insert a placeholder Phi before recursing so post-loop cycles terminate cleanly.
        let ty = func.values[orig_v.index()].ty;
        let first_iid = func.blocks[bb.index()].first_inst;
        let next_id = func.insts.len() as u32;
        let phi_v = func.alloc_value(next_id, ty, ValueFlags::NONE);
        let pid = func.insert_inst_before(
            first_iid,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: 0,
                ops_len: 0,
                result: phi_v,
            },
        );
        func.values[phi_v.index()].def = pid.raw();
        memo.insert((bb, orig_v), phi_v);

        let mut words: Vec<u32> = Vec::with_capacity(new_preds.len() * 2);
        for &p in cfg_info.preds(bb) {
            if let Some(&cp) = bb_map.get(&p) {
                words.push(p.raw());
                words.push(orig_v.raw());
                words.push(cp.raw());
                words.push(clone_v.raw());
            } else {
                let pv = resolve_outside_val(
                    func,
                    cfg_info,
                    loop_blocks,
                    bb_map,
                    p,
                    orig_v,
                    clone_v,
                    memo,
                );
                words.push(p.raw());
                words.push(pv.raw());
            }
        }
        let (os, ol) = func.push_operands(&words);
        func.insts[pid.index()].ops_start = os;
        func.insts[pid.index()].ops_len = ol;
        phi_v
    }

    let mut ssa_memo: FxHashMap<(BlockId, ValueId), ValueId> = FxHashMap::default();
    for (uiid, u_bb, orig_v) in outside_inst_uses {
        let Some(&clone_v) = val_map.get(&orig_v) else {
            continue;
        };
        let rv = resolve_outside_val(
            func,
            cfg_info,
            &loop_blocks,
            &bb_map,
            u_bb,
            orig_v,
            clone_v,
            &mut ssa_memo,
        );
        replace_use_in_inst(func, uiid, orig_v, rv);
    }
    for (pid, pred, orig_v) in outside_phi_uses {
        let Some(&clone_v) = val_map.get(&orig_v) else {
            continue;
        };
        let rv = resolve_outside_val(
            func,
            cfg_info,
            &loop_blocks,
            &bb_map,
            pred,
            orig_v,
            clone_v,
            &mut ssa_memo,
        );
        let mut words = func.inst_raw_operands(&func.insts[pid.index()]).to_vec();
        let mut i = 0;
        let mut changed_w = false;
        while i + 1 < words.len() {
            if BlockId::new(words[i]) == pred && ValueId::new(words[i + 1]) == orig_v {
                words[i + 1] = rv.raw();
                changed_w = true;
            }
            i += 2;
        }
        if changed_w {
            let (os, ol) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = os;
            func.insts[pid.index()].ops_len = ol;
        }
    }

    // Now apply the `i64 -> i32` narrowing transformations strictly inside `L_narrow`:
    // (a) Replace hoisted `n` inside `L_narrow` with `n_ph`.
    if let NSource::HoistSlotLoad { orig_val, .. } = n_source
        && let Some(&cloned_n) = val_map.get(&orig_val)
    {
        for &ciid in &cloned_insts {
            replace_use_in_inst(func, ciid, cloned_n, n_ph);
        }
    }

    // (b) Rewrite size operands (`alloc`, `dealloc`, `Memset`, `c_sz` carriers/compares) to `narrow_bytes`.
    for (oiid, old_sz) in sz_rewrite_uses {
        let Some(&ciid) = inst_map.get(&oiid) else {
            continue;
        };
        let remapped_sz = val_map.get(&old_sz).copied().unwrap_or(old_sz);
        replace_use_in_inst(func, ciid, remapped_sz, narrow_bytes);
    }

    // (c) Rewrite every `elem_ptr` `PtrOffset(base, idx * 8)` -> `PtrOffset(base, Shl_nuw(idx, 2))`.
    for (po_oiid, idx_opt) in elem_ptrs.values() {
        let Some(orig_idx) = *idx_opt else {
            continue;
        };
        let Some(&po_ciid) = inst_map.get(po_oiid) else {
            continue;
        };
        let remapped_idx = val_map.get(&orig_idx).copied().unwrap_or(orig_idx);
        let c2 = insert_const_int_before(func, po_ciid, TypeId::I64, 2);
        let next_id = func.insts.len() as u32;
        let off4 = func.alloc_value(next_id, TypeId::I64, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[remapped_idx.raw(), c2.raw()]);
        let shl_iid = func.insert_inst_before(
            po_ciid,
            Inst {
                op: Opcode::Shl,
                flags: InstFlags::NUW,
                aux: 0,
                ops_start: os,
                ops_len: ol,
                result: off4,
            },
        );
        func.values[off4.index()].def = shl_iid.raw();
        let mut pops = func.inst_raw_operands(&func.insts[po_ciid.index()]).to_vec();
        pops[1] = off4.raw();
        let (pos, pol) = func.push_operands(&pops);
        func.insts[po_ciid.index()].ops_start = pos;
        func.insts[po_ciid.index()].ops_len = pol;
    }

    // (d) Rewrite every `Store(elem_ptr, val_i64, align)` -> `Store(elem_ptr, Trunc(val_i64, I32), align.min(4))`.
    for (st_oiid, _) in &narrow_stores {
        let Some(&st_ciid) = inst_map.get(st_oiid) else {
            continue;
        };
        let sops = func.inst_raw_operands(&func.insts[st_ciid.index()]).to_vec();
        let dst_p = sops[0];
        let val64 = ValueId::new(sops[1]);
        let align = sops.get(2).copied().unwrap_or(8).clamp(1, 4);
        let val32 = insert_unary_before(func, st_ciid, Opcode::Trunc, TypeId::I32, val64);
        let (os, ol) = func.push_operands(&[dst_p, val32.raw(), align]);
        func.insts[st_ciid.index()].ops_start = os;
        func.insts[st_ciid.index()].ops_len = ol;
    }

    // (e) Rewrite every `Load(elem_ptr, I64, align)` -> `SExt(Load(elem_ptr, I32, align.min(4)), I64)`.
    for ld_oiid in &narrow_loads {
        let Some(&ld_ciid) = inst_map.get(ld_oiid) else {
            continue;
        };
        let old_res = func.insts[ld_ciid.index()].result;
        let lops = func.inst_raw_operands(&func.insts[ld_ciid.index()]).to_vec();
        let ptr_w = lops[0];
        let align = lops.get(1).copied().unwrap_or(8).clamp(1, 4);

        let ld32_val = func.alloc_value(ld_ciid.raw(), TypeId::I32, ValueFlags::NONE);
        let (los, lol) = func.push_operands(&[ptr_w, align]);
        func.insts[ld_ciid.index()].ops_start = los;
        func.insts[ld_ciid.index()].ops_len = lol;
        func.insts[ld_ciid.index()].result = ld32_val;

        let next_iid = func.inst_links[ld_ciid.index()].next;
        let (sos, sol) = func.push_operands(&[ld32_val.raw()]);
        let sext_iid = func.insert_inst_before(
            next_iid,
            Inst {
                op: Opcode::SExt,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: sos,
                ops_len: sol,
                result: old_res,
            },
        );
        func.values[old_res.index()].def = sext_iid.raw();
    }

    // (f) Wire `ph`: replace `Jump(lp.header)` with `Branch(n_ph <= i32::MAX, narrow_hdr, lp.header)`.
    let narrow_hdr = bb_map[&lp.header];
    unlink_inst_clean(func, ph_last);
    let max_i32 = append_const_int(func, ph, TypeId::I64, i32::MAX as u128);
    let fits_i32 = append_icmp(func, ph, ICmpPred::Ule, n_ph, max_i32);
    append_branch(func, ph, fits_i32, narrow_hdr, lp.header);

    true
}

/// Interprocedural structural proof that `callee_id` never captures (stores to memory,
/// converts to int, returns, or passes to an unknown/capturing callee) its pointer parameter
/// `param_idx` or any pointer derived from it.
fn callee_does_not_capture_param(
    module: &Module,
    callee_id: FuncId,
    param_idx: usize,
    visited: &mut FxHashSet<(FuncId, usize)>,
    depth: u32,
) -> bool {
    if !visited.insert((callee_id, param_idx)) {
        return true;
    }
    if is_extern_global_allocator_zst_self(module, callee_id, param_idx)
        || heap_opt_ext::is_known_nocapture_extern(module, callee_id, param_idx)
    {
        return true;
    }
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
        || param_idx >= callee.params.len()
    {
        return false;
    }

    let live_insts = collect_live_insts(callee);
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    derived.insert(callee.params[param_idx]);

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live_insts {
            let inst = callee.insts[iid.index()];
            if !inst.result.is_valid() || derived.contains(&inst.result) {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                    if derived.contains(&ValueId::new(ops[0])) {
                        derived.insert(inst.result);
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    if callee
                        .phi_incomings(&inst)
                        .iter()
                        .any(|&(_, v)| derived.contains(&v))
                    {
                        derived.insert(inst.result);
                        progress = true;
                    }
                }
                Opcode::Select
                    if ops.len() >= 3
                        && (derived.contains(&ValueId::new(ops[1]))
                            || derived.contains(&ValueId::new(ops[2]))) =>
                {
                    derived.insert(inst.result);
                    progress = true;
                }
                _ => {}
            }
        }
    }

    for &iid in &live_insts {
        let inst = callee.insts[iid.index()];
        if !inst_uses_any(callee, &inst, |u| derived.contains(&u)) {
            continue;
        }
        let ops = callee.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::Phi
            | Opcode::Select
            | Opcode::ICmp
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Store if ops.len() >= 2 => {
                if derived.contains(&ValueId::new(ops[1])) {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                if depth == 0 {
                    return false;
                }
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(sub) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(callee, &inst);
                for (k, &a) in args.iter().enumerate() {
                    if derived.contains(&ValueId::new(a))
                        && !callee_does_not_capture_param(module, sub, k, visited, depth - 1)
                    {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

// ===========================================================================
// Structural Callee & Helper Predicates
// ===========================================================================

/// Structurally verifies that `callee_id` is an internal trivial buffer-only drop glue
/// (`drop_glue::<Vec<T>>` or `drop_glue::<VecDeque<T>>` where `T` has no destructor):
/// takes 1 `ptr` param, returns void, ONLY reads offsets `{0, 8}` of param 0 (or local slots),
/// and its ONLY call(s) are extern `___rust_dealloc` freeing the pointer loaded from `param0 + 8`
/// (or a nested buffer-only drop glue on `param0 + 0`).
fn is_buffer_only_drop_glue(module: &Module, callee_id: FuncId) -> bool {
    is_buffer_only_drop_glue_inner(module, callee_id, true)
}

fn is_buffer_only_drop_glue_inner(module: &Module, callee_id: FuncId, allow_nested: bool) -> bool {
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.sig.params.as_slice() != [TypeId::PTR]
        || !callee.sig.returns.is_empty()
        || matches!(callee.meta.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
    {
        return false;
    }
    let live = collect_live_insts(callee);
    let mut param_offs: FxHashMap<ValueId, u64> = FxHashMap::default();
    param_offs.insert(callee.params[0], 0);
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            if !inst.result.is_valid() || param_offs.contains_key(&inst.result) {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base) = param_offs.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(callee, ValueId::new(ops[1])) else {
                            return false;
                        };
                        let Some(off) =
                            u64::try_from(delta).ok().and_then(|d| base.checked_add(d))
                        else {
                            return false;
                        };
                        if !matches!(off, 0 | 8 | 16 | 24) {
                            return false;
                        }
                        param_offs.insert(inst.result, off);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&base) = param_offs.get(&ValueId::new(ops[0])) {
                        param_offs.insert(inst.result, base);
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Track pointer values loaded from `param0 + 8` (including through exact `(SlotId, offset)`
    // slots and Phis). Reject any `(slot, off)` slot location that is overwritten with a non-buffer
    // value or overlapped by another store / memory intrinsic.
    let mut bad_slot_locs: FxHashSet<(SlotId, u64)> = FxHashSet::default();
    let mut memop_ranges: Vec<(SlotId, u64, u64)> = Vec::new();
    let mut store_ranges: Vec<(InstId, SlotId, u64, u64)> = Vec::new();
    for &iid in &live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        if matches!(inst.op, Opcode::Memset | Opcode::Memcpy | Opcode::Memmove) {
            if let Some((s, off)) = ops
                .first()
                .and_then(|&w| slot_and_const_offset(callee, ValueId::new(w)))
            {
                let len = ops
                    .get(2)
                    .and_then(|&w| const_int_of(callee, ValueId::new(w)))
                    .and_then(|(b, _)| u64::try_from(b).ok())
                    .unwrap_or(u64::MAX);
                memop_ranges.push((s, off, len));
            }
        } else if inst.op == Opcode::Store
            && ops.len() >= 2
            && let Some((s, off)) = slot_and_const_offset(callee, ValueId::new(ops[0]))
        {
            let sz = callee
                .value_type(ValueId::new(ops[1]))
                .and_then(|t| t.byte_size(8))
                .map(u64::from)
                .unwrap_or(16)
                .max(1);
            store_ranges.push((iid, s, off, sz));
        }
    }
    let mut buf_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut buf_slots: FxHashSet<(SlotId, u64)> = FxHashSet::default();
    let mut bp_progress = true;
    while bp_progress {
        bp_progress = false;
        let mut restart = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load
                    if !ops.is_empty()
                        && inst.result.is_valid()
                        && callee.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    let p = ValueId::new(ops[0]);
                    if (param_offs.get(&p) == Some(&8)
                        || slot_and_const_offset(callee, p)
                            .is_some_and(|loc| !bad_slot_locs.contains(&loc) && buf_slots.contains(&loc)))
                        && buf_ptrs.insert(inst.result)
                    {
                        bp_progress = true;
                    }
                }
                Opcode::Store if ops.len() >= 2 => {
                    if let Some((s, off)) = slot_and_const_offset(callee, ValueId::new(ops[0])) {
                        let v = ValueId::new(ops[1]);
                        let overlaps_memop = memop_ranges.iter().any(|&(ms, moff, mlen)| {
                            ms == s
                                && moff < off.saturating_add(8)
                                && moff.saturating_add(mlen) > off
                        });
                        let overlaps_other_store =
                            store_ranges.iter().any(|&(siid, ss, soff, ssz)| {
                                ss == s
                                    && siid != iid
                                    && (soff != off || ssz != 8)
                                    && soff < off.saturating_add(8)
                                    && soff.saturating_add(ssz) > off
                            });
                        if buf_ptrs.contains(&v)
                            && callee.value_type(v) == Some(TypeId::PTR)
                            && !overlaps_memop
                            && !overlaps_other_store
                            && !bad_slot_locs.contains(&(s, off))
                        {
                            if buf_slots.insert((s, off)) {
                                bp_progress = true;
                            }
                        } else if bad_slot_locs.insert((s, off)) {
                            // Restart from scratch so no earlier Load from `(s, off)` persists.
                            restart = true;
                            break;
                        }
                    }
                }
                Opcode::Phi if inst.result.is_valid() => {
                    if callee.phi_incomings(&inst).iter().any(|&(_, v)| buf_ptrs.contains(&v))
                        && callee.phi_incomings(&inst).iter().all(|&(_, v)| {
                            buf_ptrs.contains(&v) || is_const_dangling_or_null_ptr(callee, v)
                        })
                        && buf_ptrs.insert(inst.result)
                    {
                        bp_progress = true;
                    }
                }
                Opcode::Select if ops.len() >= 3 && inst.result.is_valid() => {
                    let (a, b) = (ValueId::new(ops[1]), ValueId::new(ops[2]));
                    if (buf_ptrs.contains(&a) || buf_ptrs.contains(&b))
                        && (buf_ptrs.contains(&a) || is_const_dangling_or_null_ptr(callee, a))
                        && (buf_ptrs.contains(&b) || is_const_dangling_or_null_ptr(callee, b))
                        && buf_ptrs.insert(inst.result)
                    {
                        bp_progress = true;
                    }
                }
                Opcode::Bitcast
                    if !ops.is_empty()
                        && inst.result.is_valid()
                        && buf_ptrs.contains(&ValueId::new(ops[0]))
                        && buf_ptrs.insert(inst.result) =>
                {
                    bp_progress = true;
                }
                _ => {}
            }
        }
        if restart {
            buf_ptrs.clear();
            buf_slots.clear();
            bp_progress = true;
        }
    }

    let mut saw_dealloc = false;
    for &iid in &live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        match inst.op {
            Opcode::InlineAsm | Opcode::InlineAsmBr
            | Opcode::IndirectCall
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence => return false,
            Opcode::Load if !ops.is_empty() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let p = ValueId::new(ops[0]);
                let ok_param = matches!(param_offs.get(&p), Some(0 | 8 | 16 | 24));
                let ok_slot = slot_of_ptr_const_offset(callee, p).is_some();
                if !ok_param && !ok_slot {
                    return false;
                }
            }
            Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if ops
                    .first()
                    .and_then(|&w| slot_of_ptr_const_offset(callee, ValueId::new(w)))
                    .is_none()
                {
                    return false;
                }
                if matches!(inst.op, Opcode::Memcpy | Opcode::Memmove)
                    && let Some(&src_raw) = ops.get(1)
                {
                    let src = ValueId::new(src_raw);
                    if !param_offs.contains_key(&src)
                        && slot_of_ptr_const_offset(callee, src).is_none()
                    {
                        return false;
                    }
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(sub) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(callee, &inst);
                if classify_callee_allocator(module, sub) == Some(AllocatorKind::Dealloc) {
                    if args.len() != 3 || !buf_ptrs.contains(&ValueId::new(args[0])) {
                        return false;
                    }
                    saw_dealloc = true;
                } else if allow_nested
                    && args.len() == 1
                    && param_offs.get(&ValueId::new(args[0])) == Some(&0)
                    && is_buffer_only_drop_glue_inner(module, sub, false)
                {
                    saw_dealloc = true;
                } else {
                    return false;
                }
            }
            _ => {}
        }
    }
    saw_dealloc
}

fn is_raw_vec_grow_one(module: &Module, callee_id: FuncId) -> bool {
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.sig.params.as_slice() != [TypeId::PTR]
        || !callee.sig.returns.is_empty()
        || matches!(callee.meta.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
    {
        return false;
    }
    // Confirm Rust `alloc::raw_vec::RawVec::grow_one` monomorphization name & verify transitively
    // that it never accesses offset >= 16 of `param0` or performs non-allocator side effects.
    if !(callee.name.contains("7raw_vec")
        && callee.name.contains("6RawVec")
        && callee.name.contains("8grow_one"))
    {
        return false;
    }
    let live = collect_live_insts(callee);
    let mut param_offs: FxHashMap<ValueId, u64> = FxHashMap::default();
    param_offs.insert(callee.params[0], 0);
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            if !inst.result.is_valid() || param_offs.contains_key(&inst.result) {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base) = param_offs.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(callee, ValueId::new(ops[1])) else {
                            return false;
                        };
                        let Some(off) =
                            u64::try_from(delta).ok().and_then(|d| base.checked_add(d))
                        else {
                            return false;
                        };
                        if off >= 16 {
                            return false;
                        }
                        param_offs.insert(inst.result, off);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&base) = param_offs.get(&ValueId::new(ops[0])) {
                        param_offs.insert(inst.result, base);
                        progress = true;
                    }
                }
                Opcode::Phi | Opcode::Select
                    if inst_uses_any(callee, &inst, |u| param_offs.contains_key(&u)) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    for &iid in &live {
        let inst = callee.insts[iid.index()];
        match inst.op {
            Opcode::InlineAsm | Opcode::InlineAsmBr
            | Opcode::IndirectCall
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence => return false,
            Opcode::Store => {
                let ops = callee.inst_raw_operands(&inst);
                let ok_dst = ops.first().is_some_and(|&w| {
                    let v = ValueId::new(w);
                    param_offs.contains_key(&v) || slot_of_ptr_const_offset(callee, v).is_some()
                });
                if !ok_dst {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(sub) = cd.target else {
                    return false;
                };
                let is_alloc = classify_callee_allocator(module, sub).is_some();
                let is_rawvec_helper = module.defined_func(sub).is_some_and(|sf| {
                    matches!(sf.meta.linkage, Linkage::Internal | Linkage::Private)
                        && (sf.name.contains("7raw_vec") || sf.name.contains("5alloc"))
                });
                let is_oom_abort = module
                    .extern_func(sub)
                    .is_some_and(|ef| ef.name.contains("handle_error") || ef.name.contains("handle_alloc_error"));
                if !is_alloc && !is_rawvec_helper && !is_oom_abort {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn is_vecdeque_grow(module: &Module, callee_id: FuncId) -> bool {
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.sig.params.as_slice() != [TypeId::PTR]
        || !callee.sig.returns.is_empty()
        || matches!(callee.meta.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
    {
        return false;
    }
    callee.name.contains("9vec_deque")
        && callee.name.contains("8VecDeque")
        && callee.name.contains("4grow")
}

/// Returns `true` when `bb` is an abnormal/noreturn loop exit (an EH pad or a straight-line
/// panic/abort block terminating in `Unreachable` or `Trap`, or an `Invoke` whose normal target
/// is `Unreachable`).
fn is_abnormal_exit(func: &Function, bb: BlockId) -> bool {
    let mut cur = bb;
    for _ in 0..8 {
        let first = func.blocks[cur.index()].first_inst;
        if first.is_valid() && func.insts[first.index()].op.is_eh_pad() {
            return true;
        }
        let last = func.blocks[cur.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Unreachable | Opcode::Trap | Opcode::Resume => return true,
            Opcode::Jump | Opcode::Invoke => {
                let Some(&t) = func.inst_raw_operands(&term).first() else {
                    return false;
                };
                let next = BlockId::new(t);
                if next == cur || next.index() >= func.blocks.len() {
                    return false;
                }
                cur = next;
            }
            _ => return false,
        }
    }
    false
}

/// Checks if `lp` has a valid `preheader` ending in `Jump(header)` and a unique dedicated
/// normal exit block `exit_bb` (all non-abnormal exits go to `exit_bb`, every pred of `exit_bb`
/// is inside `lp`, and `exit_bb` has no `Phi`s).
fn simple_loop_ph_and_exit(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
) -> Option<(BlockId, BlockId)> {
    let ph = lp.preheader?;
    let ph_last = func.blocks[ph.index()].last_inst;
    if ph_last.is_invalid() {
        return None;
    }
    let ph_term = func.insts[ph_last.index()];
    if ph_term.op != Opcode::Jump
        || func.inst_raw_operands(&ph_term).first().copied() != Some(lp.header.raw())
    {
        return None;
    }

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let mut normal_exits: Vec<BlockId> = Vec::new();
    for &ex in &lp.exit_blocks {
        if is_abnormal_exit(func, ex) {
            continue;
        }
        normal_exits.push(ex);
    }
    if normal_exits.len() != 1 {
        return None;
    }
    let exit_bb = normal_exits[0];
    if !cfg_info.preds(exit_bb).iter().all(|p| loop_blocks.contains(p)) {
        return None;
    }
    let has_phi = func
        .block_insts(exit_bb)
        .any(|iid| func.insts[iid.index()].op == Opcode::Phi);
    if has_phi {
        return None;
    }
    Some((ph, exit_bb))
}

fn retarget_dedicated_exit(func: &mut Function, old_exit: BlockId, new_exit: BlockId) {
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == old_exit || bb == new_exit {
            continue;
        }
        replace_terminator_target(func, bb, old_exit, new_exit);
    }
}

// ===========================================================================
// Low-Level IR Utilities
// ===========================================================================

pub(crate) fn collect_live_insts(func: &Function) -> Vec<InstId> {
    let mut out = Vec::new();
    for bi in 0..func.blocks.len() {
        out.extend(func.block_insts(BlockId::from_usize(bi)));
    }
    out
}

pub(crate) fn call_arg_slice<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

fn const_dangling_ptr_align(func: &Function, v: ValueId) -> Option<u128> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op == Opcode::IntToPtr
        && let Some(&w) = func.inst_raw_operands(inst).first()
        && let Some((c, _)) = const_int_of(func, ValueId::new(w))
        && c > 0
    {
        return Some(c);
    }
    None
}

fn is_const_null_ptr(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => meta.ty == TypeId::PTR,
        Opcode::IntToPtr => func
            .inst_raw_operands(inst)
            .first()
            .is_some_and(|&w| const_int_of(func, ValueId::new(w)).is_some_and(|(c, _)| c == 0)),
        _ => false,
    }
}

fn is_const_dangling_or_null_ptr(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    matches!(inst.op, Opcode::ConstZero | Opcode::ConstUndef)
        || const_dangling_ptr_align(func, v).is_some()
}

fn slot_and_const_offset(func: &Function, mut v: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..8 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return ops.first().map(|&s| (SlotId::new(s), off)),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (delta, _) = const_int_of(func, ValueId::new(ops[1]))?;
                off = off.checked_add(u64::try_from(delta).ok()?)?;
                v = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if func.value_type(v) == Some(TypeId::PTR) => {
                v = ValueId::new(*ops.first()?);
            }
            _ => return None,
        }
    }
    None
}

fn slot_of_ptr_const_offset(func: &Function, v: ValueId) -> Option<SlotId> {
    slot_and_const_offset(func, v).map(|(s, _)| s)
}

fn match_cap_byte_shift(
    func: &Function,
    val: ValueId,
    cap_loads: &FxHashSet<ValueId>,
) -> Option<u64> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op == Opcode::Phi {
        let mut shift: Option<u64> = None;
        for (_, inc) in func.phi_incomings(inst) {
            if const_int_of(func, inc).map(|(b, _)| b) == Some(0) {
                continue;
            }
            let s = match_cap_byte_shift(func, inc, cap_loads)?;
            if let Some(prev) = shift
                && prev != s
            {
                return None;
            }
            shift = Some(s);
        }
        return shift;
    }
    if cap_loads.contains(&val) {
        return Some(0);
    }
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Shl && ops.len() >= 2 && cap_loads.contains(&ValueId::new(ops[0])) {
        let (sh, _) = const_int_of(func, ValueId::new(ops[1]))?;
        if sh <= 6 {
            return Some(sh as u64);
        }
    }
    None
}

fn val_is_const_or_phi_of_const(func: &Function, val: ValueId, expected: u128) -> bool {
    if const_int_of(func, val).map(|(b, _)| b) == Some(expected) {
        return true;
    }
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Phi {
        return false;
    }
    let mut saw_expected = false;
    for (_, inc) in func.phi_incomings(inst) {
        let Some((b, _)) = const_int_of(func, inc) else {
            return false;
        };
        if b == expected {
            saw_expected = true;
        } else if b != 0 {
            return false;
        }
    }
    saw_expected
}

fn neutralize_void_call_or_invoke(func: &mut Function, iid: InstId) {
    let bb = func.inst_links[iid.index()].block;
    if bb.is_invalid() {
        return;
    }
    let inst = func.insts[iid.index()];
    if inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&inst);
        if ops.len() >= 2 {
            let norm = BlockId::new(ops[0]);
            let unw = BlockId::new(ops[1]);
            let (ops_start, ops_len) = func.push_operands(&[norm.raw()]);
            func.insts[iid.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start,
                ops_len,
                result: ValueId::INVALID,
            };
            if norm != unw {
                remove_phi_incoming(func, unw, bb);
            }
        }
    } else if inst.op == Opcode::Call {
        unlink_inst_clean(func, iid);
    }
}

fn duplicate_phi_incoming(
    func: &mut Function,
    bb: BlockId,
    existing_pred: BlockId,
    new_pred: BlockId,
) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let inst = func.insts[pid.index()];
        let ops = func.inst_raw_operands(&inst);
        let mut words = ops.to_vec();
        let mut matched_val = None;
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == existing_pred {
                matched_val = Some(ops[i + 1]);
                break;
            }
            i += 2;
        }
        if let Some(v) = matched_val {
            words.push(new_pred.raw());
            words.push(v);
            let (os, ol) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = os;
            func.insts[pid.index()].ops_len = ol;
        }
    }
}

fn append_existing_inst(func: &mut Function, bb: BlockId, iid: InstId) {
    let last = func.blocks[bb.index()].last_inst;
    func.inst_links[iid.index()] = InstLink {
        prev: last,
        next: InstId::INVALID,
        block: bb,
    };
    if last.is_valid() {
        func.inst_links[last.index()].next = iid;
    } else {
        func.blocks[bb.index()].first_inst = iid;
    }
    func.blocks[bb.index()].last_inst = iid;
}

pub(crate) fn insert_const_int_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    bits: u128,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cidx,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn insert_const_zero_before(func: &mut Function, before: InstId, ty: TypeId) -> ValueId {
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: 0,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn insert_slot_addr_before(func: &mut Function, before: InstId, slot: SlotId) -> ValueId {
    let (os, ol) = func.push_operands(&[slot.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NON_NULL);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::AddrOfSlot,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn insert_unary_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    src: ValueId,
) -> ValueId {
    let (os, ol) = func.push_operands(&[src.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn insert_binop_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let (os, ol) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn insert_load_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> ValueId {
    let (os, ol) = func.push_operands(&[ptr.raw(), align]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn insert_store_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
) {
    let (os, ol) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn insert_lifetime_before(func: &mut Function, before: InstId, op: Opcode, slot: SlotId) {
    let (os, ol) = func.push_operands(&[slot.raw()]);
    func.insert_inst_before(
        before,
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

pub(crate) fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cidx,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_const_zero(func: &mut Function, bb: BlockId, ty: TypeId) -> ValueId {
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: 0,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn append_slot_addr(func: &mut Function, bb: BlockId, slot: SlotId) -> ValueId {
    let (os, ol) = func.push_operands(&[slot.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NON_NULL);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::AddrOfSlot,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn append_load(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> ValueId {
    let (os, ol) = func.push_operands(&[ptr.raw(), align]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn append_store(func: &mut Function, bb: BlockId, ptr: ValueId, val: ValueId, align: u32) {
    let (os, ol) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn append_unary(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    src: ValueId,
) -> ValueId {
    let (os, ol) = func.push_operands(&[src.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

pub(crate) fn append_binop(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let (os, ol) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_icmp(
    func: &mut Function,
    bb: BlockId,
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let (os, ol) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, TypeId::I1, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            aux: pred as u16,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    t_bb: BlockId,
    f_bb: BlockId,
) {
    let (os, ol) = func.push_operands(&[cond.raw(), t_bb.raw(), f_bb.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

pub(crate) fn append_jump(func: &mut Function, bb: BlockId, target: BlockId) {
    let (os, ol) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn append_lifetime(func: &mut Function, bb: BlockId, op: Opcode, slot: SlotId) {
    let (os, ol) = func.push_operands(&[slot.raw()]);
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

fn append_direct_void_call(
    func: &mut Function,
    bb: BlockId,
    callee: FuncId,
    args: &[ValueId],
) {
    let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
    let (os, ol) = func.push_operands(&words);
    let aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData { target: CallTarget::Direct(callee), fixed_arg_count: None, funclet: None });
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Call,
            flags: InstFlags::NONE,
            aux,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId,
        verify_module,
    };
    use wz_target::OptLevel;

    use super::HeapOptPass;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, LicmPass, SccpPass, SroaMem2RegPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn heap_opt_scalarizes_dead_vec_with_self_swap_and_preserves_len() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );

        // entry(x: i64) -> i64:
        // Allocates 16-byte buffer in 24-byte Vec slot, stores x and x+1, swaps them in-place,
        // reads only len (2), frees buffer, returns len.
        let entry = mb.declare_function(
            "dead_vec_len_only",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(entry);
            let x = fb.param(0);
            let slot = fb.create_slot(24, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.addr_of_slot(slot);
            let (c1, c2, c8, c16) = (
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 2),
                fb.const_int(TypeId::I64, 8),
                fb.const_int(TypeId::I64, 16),
            );
            let (p_ptr, p_len) = (fb.ptr_offset(s, c8), fb.ptr_offset(s, c16));
            let buf = fb.call(alloc_fn, &[c16, c8], TypeId::PTR, None, None).unwrap();
            for (dst, val) in [(s, c2), (p_ptr, buf), (p_len, c2)] {
                fb.store(dst, val, 8);
            }
            let e0 = fb.load(p_ptr, TypeId::PTR, 8);
            let e1 = fb.ptr_offset(e0, c8);
            fb.store(e0, x, 8);
            let xp1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
            fb.store(e1, xp1, 8);

            // In-place self-swap (like Vec::reverse).
            let tmp = fb.load(e0, TypeId::I64, 8);
            fb.memcpy(e0, e1, c8, 8, false);
            fb.store(e1, tmp, 8);

            let (len_out, cap_out, ptr_out) = (
                fb.load(p_len, TypeId::I64, 8),
                fb.load(s, TypeId::I64, 8),
                fb.load(p_ptr, TypeId::PTR, 8),
            );
            let bytes = fb.binop(Opcode::Mul, InstFlags::NONE, cap_out, c8);
            fb.call(dealloc_fn, &[ptr_out, bytes, c8], TypeId::VOID, None, None);
            fb.ret(&[len_out]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(entry).unwrap();
        let any_calls = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Call | Opcode::Invoke))
        });
        assert!(!any_calls, "dead Vec alloc & dealloc should be eliminated at -O3");
    }

    #[test]
    fn heap_opt_folds_reverse_index_bounds_check_and_deletes_empty_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let panic_fn = mb.declare_extern(
            "panic_bounds_check",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let f_id = mb.declare_function(
            "rev_empty",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let n = fb.param(0);
            let b: Vec<_> = (0..6).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let (z, one) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
            let nm1 = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
            fb.jump(b[1]);

            fb.switch_to_block(b[1]);
            let (phi_id, iv) = fb.phi(TypeId::I64, &[(b[0], z)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, b[2], b[5]);

            fb.switch_to_block(b[2]);
            let j = fb.binop(Opcode::Sub, InstFlags::NONE, nm1, iv);
            let ok = fb.icmp(ICmpPred::Ult, j, n);
            fb.branch(ok, b[3], b[4]);

            fb.switch_to_block(b[4]);
            fb.call(panic_fn, &[j, n], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(b[3]);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, iv, one);
            fb.add_phi_incoming(phi_id, b[3], next);
            fb.jump(b[1]);

            fb.switch_to_block(b[5]);
            fb.ret(&[n]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(f_id).unwrap();
        let has_panic_call = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Call)
        });
        assert!(!has_panic_call, "dominated reverse-index bounds check should fold away");
    }

    #[test]
    fn heap_opt_caches_loop_alloc_dealloc_pair_soundly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );

        let f_id = mb.declare_function(
            "loop_alloc_reuse",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let (reps, sz) = (fb.param(0), fb.param(1));
            let b: Vec<_> = (0..4).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let (z, one, c8) = (
                fb.const_int(TypeId::I64, 0),
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 8),
            );
            fb.jump(b[1]);

            fb.switch_to_block(b[1]);
            let (iv_phi, iv) = fb.phi(TypeId::I64, &[(b[0], z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(b[0], z)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, reps);
            fb.branch(cond, b[2], b[3]);

            fb.switch_to_block(b[2]);
            let p = fb.call(alloc_fn, &[sz, c8], TypeId::PTR, None, None).unwrap();
            fb.store(p, iv, 8);
            let v = fb.load(p, TypeId::I64, 8);
            fb.call(dealloc_fn, &[p, sz, c8], TypeId::VOID, None, None);
            let acc2 = fb.binop(Opcode::Add, InstFlags::NONE, acc, v);
            let iv2 = fb.binop(Opcode::Add, InstFlags::NONE, iv, one);
            fb.add_phi_incoming(iv_phi, b[2], iv2);
            fb.add_phi_incoming(acc_phi, b[2], acc2);
            fb.jump(b[1]);

            fb.switch_to_block(b[3]);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // After caching, the loop exit has a dedicated cleanup `dealloc` call (2 total deallocs:
        // slow-path fallback inside loop + exit cleanup).
        let f = module.defined_func(f_id).unwrap();
        let dealloc_count = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        f.aux_calls[inst.aux as usize].target,
                        wz_ir::CallTarget::Direct(cid) if cid == dealloc_fn
                    )
            })
            .count();
        assert_eq!(dealloc_count, 2);
    }

    #[test]
    fn cold_call_slot_promotion_keeps_exact_semantics_across_cold_mutate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb2 = ModuleBuilder::new(target);
        let grow_fn = mb2.declare_function(
            "cold_grow",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(grow_fn);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(p, off8);
            for (ptr, step) in [(p, 4u128), (p1, 10u128)] {
                let prev = fb.load(ptr, TypeId::I64, 8);
                let delta = fb.const_int(TypeId::I64, step);
                let next = fb.binop(Opcode::Add, InstFlags::NONE, prev, delta);
                fb.store(ptr, next, 8);
            }
            fb.ret(&[]);
            fb.finish();
        }
        let main_fn = mb2.declare_function(
            "hot_loop_cold_grow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(main_fn);
            let n = fb.param(0);
            let s = fb.create_slot(16, 8);
            let b: Vec<_> = (0..6).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let (z, one, c8) = (
                fb.const_int(TypeId::I64, 0),
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 8),
            );
            let s0 = fb.addr_of_slot(s);
            let s1 = fb.ptr_offset(s0, c8);
            fb.store(s0, z, 8);
            fb.store(s1, z, 8);
            fb.jump(b[1]);

            fb.switch_to_block(b[1]);
            let (iv_phi, iv) = fb.phi(TypeId::I64, &[(b[0], z)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, b[2], b[5]);

            fb.switch_to_block(b[2]);
            let cap = fb.load(s0, TypeId::I64, 8);
            let need = fb.icmp(ICmpPred::Eq, iv, cap);
            fb.branch(need, b[3], b[4]);

            fb.switch_to_block(b[3]);
            fb.call(grow_fn, &[s0], TypeId::VOID, None, None);
            fb.jump(b[4]);

            fb.switch_to_block(b[4]);
            let acc = fb.load(s1, TypeId::I64, 8);
            let acc2 = fb.binop(Opcode::Add, InstFlags::NONE, acc, iv);
            fb.store(s1, acc2, 8);
            let iv2 = fb.binop(Opcode::Add, InstFlags::NONE, iv, one);
            fb.add_phi_incoming(iv_phi, b[4], iv2);
            fb.jump(b[1]);

            fb.switch_to_block(b[5]);
            let final_cap = fb.load(s0, TypeId::I64, 8);
            let final_acc = fb.load(s1, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, final_cap, final_acc);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb2.finish();
        {
            let gf = module.defined_func_mut(grow_fn).unwrap();
            gf.meta.linkage = wz_ir::Linkage::Internal;
            gf.meta.cold = true;
        }
        module.defined_func_mut(main_fn).unwrap().blocks[3].cold = true;
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        let module = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            main_fn,
            &[wz_ir::InterpValue::i64(10)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();
        verify_module(&module).unwrap();

        // Hot loop blocks (non-cold) must have ZERO remaining loads or stores!
        let f = module.defined_func(main_fn).unwrap();
        let hot_mem = (0..f.blocks.len())
            .filter(|&bi| !f.blocks[bi].cold)
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(hot_mem, 0, "expected all hot accesses to promote to SSA registers");
    }

    #[test]
    fn heap_opt_rejects_observable_vec_capacity_escape() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );
        let f_id = mb.declare_function(
            "observe_cap_branch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let x = fb.param(0);
            let s = fb.create_slot(24, 8);
            let b: Vec<_> = (0..4).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let (c0, c1, c2, c8, c16) = (
                fb.const_int(TypeId::I64, 0),
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 2),
                fb.const_int(TypeId::I64, 8),
                fb.const_int(TypeId::I64, 16),
            );
            let p = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
            let s0 = fb.addr_of_slot(s);
            let s8 = fb.ptr_offset(s0, c8);
            let s16 = fb.ptr_offset(s0, c16);
            fb.store(s0, c1, 8);
            fb.store(s8, p, 8);
            fb.store(s16, c1, 8);
            fb.store(p, x, 8);
            let cap = fb.load(s0, TypeId::I64, 8);
            let is_zero = fb.icmp(ICmpPred::Eq, cap, c0);
            fb.branch(is_zero, b[1], b[2]);

            fb.switch_to_block(b[1]);
            fb.jump(b[3]);

            fb.switch_to_block(b[2]);
            fb.call(dealloc_fn, &[p, c8, c8], TypeId::VOID, None, None);
            fb.jump(b[3]);

            fb.switch_to_block(b[3]);
            // Observable Phi whose arms differ based on `cap == 0`!
            let (_, res) = fb.phi(TypeId::I64, &[(b[1], c1), (b[2], c2)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(f_id).unwrap();
        let has_alloc = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(f.aux_calls[inst.aux as usize].target, wz_ir::CallTarget::Direct(cid) if cid == alloc_fn)
            })
        });
        assert!(has_alloc, "must NOT scalarize Vec whose capacity drives an observable Phi");
    }

    #[test]
    fn heap_opt_rejects_i128_store_and_writable_oom_load() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );
        // Writable zero global must NOT satisfy `is_oom_rodata_or_null_load`.
        let writable_g = mb.add_data(
            "writable_sentinel",
            8,
            wz_ir::DataSection::Data,
            vec![0u8; 8],
        );
        let f_id = mb.declare_function(
            "writable_oom_vec",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let (flag, x) = (fb.param(0), fb.param(1));
            let s = fb.create_slot(24, 8);
            let b: Vec<_> = (0..4).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let (c1, c8, c16) = (
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 8),
                fb.const_int(TypeId::I64, 16),
            );
            fb.branch(flag, b[1], b[2]);

            fb.switch_to_block(b[1]);
            let p_alloc = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
            fb.jump(b[3]);

            fb.switch_to_block(b[2]);
            let gaddr = fb.addr_of_data(writable_g);
            let p_glob = fb.load(gaddr, TypeId::PTR, 8);
            fb.jump(b[3]);

            fb.switch_to_block(b[3]);
            let (_, p) = fb.phi(TypeId::PTR, &[(b[1], p_alloc), (b[2], p_glob)]);
            let s0 = fb.addr_of_slot(s);
            let s8 = fb.ptr_offset(s0, c8);
            let s16 = fb.ptr_offset(s0, c16);
            fb.store(s0, c1, 8);
            fb.store(s8, p, 8);
            fb.store(s16, c1, 8);
            fb.store(p, x, 8);
            fb.call(dealloc_fn, &[p, c8, c8], TypeId::VOID, None, None);
            let len = fb.load(s16, TypeId::I64, 8);
            fb.ret(&[len]);
            fb.finish();
        }
        let mut module = mb.finish();
        module.data_objects[writable_g.index()].writable = true;
        verify_module(&module).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(f_id).unwrap();
        let has_alloc = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(f.aux_calls[inst.aux as usize].target, wz_ir::CallTarget::Direct(cid) if cid == alloc_fn)
            })
        });
        assert!(has_alloc, "must NOT scalarize Vec whose OOM sentinel comes from a writable global");
    }

    #[test]
    fn heap_opt_uses_shared_effects_arc_without_cloning_and_caches_loop_alloc() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );
        // Pure leaf helper that does not unwind; `cache_loop_alloc_pairs` consults
        // `effects` (borrowed via `module_effects_arc`) to prove `touch_fn` is `nounwind`.
        let touch_fn = mb.declare_function(
            "pure_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(touch_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let sum = fb.add(fb.param(0), fb.param(1));
            fb.ret(&[sum]);
            fb.finish();
        }
        let loop_fn = mb.declare_function(
            "loop_alloc_with_arc_effects",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(loop_fn);
            let [bb_pre, bb_hdr, bb_body, bb_done] = std::array::from_fn(|_| fb.create_block());

            fb.switch_to_block(bb_pre);
            let [k0, k1, k8, k16] = [0u128, 1, 8, 16].map(|v| fb.const_int(TypeId::I64, v));
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_done);
            let limit = fb.param(0);

            fb.switch_to_block(bb_hdr);
            let (sum_phi, cur_sum) = fb.phi(TypeId::I64, &[(bb_pre, k0)]);
            let (idx_phi, cur_idx) = fb.phi(TypeId::I64, &[(bb_pre, k0)]);
            let more = fb.icmp(ICmpPred::Ult, cur_idx, limit);
            fb.branch(more, bb_body, bb_done);

            fb.switch_to_block(bb_body);
            let mem = fb.call(alloc_fn, &[k16, k8], TypeId::PTR, None, None).unwrap();
            fb.store(mem, cur_idx, 8);
            let val = fb.load(mem, TypeId::I64, 8);
            fb.call(dealloc_fn, &[mem, k16, k8], TypeId::VOID, None, None);
            let next_sum = fb.call(touch_fn, &[cur_sum, val], TypeId::I64, None, None).unwrap();
            let next_idx = fb.add(cur_idx, k1);
            fb.add_phi_incoming(sum_phi, bb_body, next_sum);
            fb.add_phi_incoming(idx_phi, bb_body, next_idx);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_done);
            fb.ret(&[cur_sum]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        // Populate `AnalysisCache` effects and verify `FunctionAnalysisCache::module_effects_arc`
        // shares the exact same `Arc` with zero map cloning.
        let mut cache = crate::pipeline::AnalysisCache::new();
        let shared = cache.effects_arc(&module);
        let shared_ptr = std::sync::Arc::as_ptr(&shared);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let fcache = cache.func_cache(loop_fn);
        fcache.set_module_effects(Some(std::sync::Arc::clone(&shared)));
        assert_eq!(
            std::sync::Arc::as_ptr(&fcache.module_effects_arc().unwrap()),
            shared_ptr,
            "module_effects_arc must return a shared Arc handle without cloning the map"
        );

        let before_mod = module.clone();
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // With `touch_fn` proved `nounwind` via `Arc`-backed effects, `HeapOptPass` installs
        // the 1-slot loop allocation cache (emitting a second `dealloc` at the loop exit).
        let f = module.defined_func(loop_fn).unwrap();
        let deallocs = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        f.aux_calls[inst.aux as usize].target,
                        wz_ir::CallTarget::Direct(cid) if cid == dealloc_fn
                    )
            })
            .count();
        assert_eq!(
            deallocs, 2,
            "HeapOptPass should install loop allocation cache using Arc-backed nounwind effects"
        );
        crate::fuzz::diff_check_module(
            &before_mod,
            &module,
            loop_fn,
            &[wz_ir::InterpValue::i64(5)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn heap_opt_summary_matches_standalone_on_cold_slot_and_alloc_cache() {
        use super::{
            FunctionAnalysisCache, FunctionPass, HeapOptSummary, Linkage, PreservedAnalyses,
        };
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        // Internal cold non-capturing helper (mutates field 0 of its ptr param).
        let mut cold_meta = wz_ir::FunctionMeta::new(target.features);
        cold_meta.linkage = Linkage::Internal;
        cold_meta.cold = true;
        let cold_helper = mb.declare_function_with_meta(
            "cold_bump",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_helper);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let v = fb.load(p, TypeId::I64, 8);
            let k1 = fb.const_int(TypeId::I64, 1);
            let v2 = fb.add(v, k1);
            fb.store(p, v2, 8);
            fb.ret(&[]);
            fb.finish();
        }
        // Function with a hot 16-byte stack slot passed only to `cold_helper` in a cold block.
        let cold_slot_fn = mb.declare_function(
            "cold_slot_user",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cold_slot_fn);
            let entry = fb.create_block();
            let cold_bb = fb.create_block();
            let merge = fb.create_block();
            let slot = fb.create_slot(16, 8);

            fb.switch_to_block(entry);
            let x = fb.param(0);
            let p0 = fb.addr_of_slot(slot);
            let k8 = fb.const_int(TypeId::I64, 8);
            let k0 = fb.const_int(TypeId::I64, 0);
            let p8 = fb.ptr_offset(p0, k8);
            fb.store(p0, x, 8);
            fb.store(p8, x, 8);
            let a = fb.load(p0, TypeId::I64, 8);
            let b = fb.load(p8, TypeId::I64, 8);
            let s = fb.add(a, b);
            fb.store(p0, s, 8);
            let cond = fb.icmp(ICmpPred::Eq, x, k0);
            fb.branch(cond, cold_bb, merge);

            fb.switch_to_block(cold_bb);
            fb.call(cold_helper, &[p0], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let out0 = fb.load(p0, TypeId::I64, 8);
            let out1 = fb.load(p8, TypeId::I64, 8);
            let out = fb.add(out0, out1);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut base = mb.finish();
        base.defined_func_mut(cold_slot_fn).unwrap().blocks[1].cold = true;
        verify_module(&base).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Standalone run (summary = None)
        let mut m_standalone = base.clone();
        let mut fc_standalone = FunctionAnalysisCache::new();
        let mut f_standalone = m_standalone.defined_func(cold_slot_fn).unwrap().clone();
        let p_standalone = HeapOptPass
            .run(&mut f_standalone, Some(&m_standalone), &cfg, &mut fc_standalone)
            .unwrap();
        *m_standalone.defined_func_mut(cold_slot_fn).unwrap() = f_standalone;
        verify_module(&m_standalone).unwrap();

        // Summary-backed run (summary = Some(Arc<HeapOptSummary>))
        let mut m_summary = base.clone();
        let summary = std::sync::Arc::new(HeapOptSummary::compute(&m_summary));
        assert!(summary.cold_or_no_inline.contains(&cold_helper));
        assert!(summary.nocapture_params.contains(&(cold_helper, 0)));
        let mut fc_summary = FunctionAnalysisCache::new();
        fc_summary.set_heap_opt_summary(Some(summary));
        let mut f_summary = m_summary.defined_func(cold_slot_fn).unwrap().clone();
        let p_summary = HeapOptPass
            .run(&mut f_summary, Some(&m_summary), &cfg, &mut fc_summary)
            .unwrap();
        *m_summary.defined_func_mut(cold_slot_fn).unwrap() = f_summary;
        verify_module(&m_summary).unwrap();

        assert_eq!(p_standalone, PreservedAnalyses::NONE, "cold-slot promotion must fire");
        assert_eq!(p_summary, p_standalone);
        assert_eq!(
            m_standalone, m_summary,
            "HeapOptPass with HeapOptSummary must match standalone HeapOptPass"
        );
        let _ = (alloc_fn, dealloc_fn);
    }

    #[test]
    fn promote_cold_call_slot_accepts_same_offset_phi_and_global_alloc_zst_self() {
        use super::{
            FunctionAnalysisCache, FunctionPass, HeapOptSummary, Linkage, PreservedAnalyses,
        };
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let global_grow = mb.declare_extern(
            "_RNvXs1_NtCsi5ExzniCm18_5alloc5allocNtB5_6GlobalNtNtCscU3eBM7XTL9_4core5alloc9Allocator4grow",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::Rust,
            ),
        );
        let mut grow_meta = wz_ir::FunctionMeta::new(target.features);
        grow_meta.linkage = Linkage::Internal;
        grow_meta.no_inline = true;
        let cold_grow = mb.declare_function_with_meta(
            "cold_vecdeque_grow",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            grow_meta,
        );
        {
            let mut fb = mb.build_function(cold_grow);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p0 = fb.param(0);
            let c16 = fb.const_int(TypeId::I64, 16);
            let zst_self = fb.ptr_offset(p0, c16);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p_ptr = fb.ptr_offset(p0, c8);
            let old_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let c64 = fb.const_int(TypeId::I64, 64);
            let new_ptr = fb
                .call(global_grow, &[zst_self, old_ptr, c64], TypeId::PTR, None, None)
                .unwrap();
            fb.store(p_ptr, new_ptr, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "hot_with_phi_and_cold_grow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let entry = fb.create_block();
            let grow_bb = fb.create_block();
            let cont_bb = fb.create_block();
            let alt_bb = fb.create_block();
            let merge_bb = fb.create_block();

            let slot = fb.create_slot(32, 8);

            fb.switch_to_block(entry);
            let s0 = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let p_ptr = fb.ptr_offset(s0, c8);
            let p_head = fb.ptr_offset(s0, c16);
            let p_len = fb.ptr_offset(s0, c24);
            let n = fb.param(0);
            let null_p = fb.const_zero(TypeId::PTR);
            fb.store(s0, n, 8);
            fb.store(p_ptr, null_p, 8);
            fb.store(p_head, c0, 8);
            fb.store(p_len, n, 8);
            let is_z = fb.icmp(ICmpPred::Eq, n, c0);
            fb.branch(is_z, grow_bb, alt_bb);

            fb.switch_to_block(grow_bb);
            fb.call(cold_grow, &[s0], TypeId::VOID, None, None);
            fb.jump(cont_bb);

            fb.switch_to_block(cont_bb);
            let s_cont = fb.addr_of_slot(slot);
            fb.jump(merge_bb);

            fb.switch_to_block(alt_bb);
            let s_alt = fb.addr_of_slot(slot);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, s_phi) = fb.phi(TypeId::PTR, &[(cont_bb, s_cont), (alt_bb, s_alt)]);
            let v_cap = fb.load(s_phi, TypeId::I64, 8);
            let p_len2 = fb.ptr_offset(s_phi, c24);
            let v_len = fb.load(p_len2, TypeId::I64, 8);
            let sum = fb.add(v_cap, v_len);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.defined_func_mut(caller).unwrap().blocks[1].cold = true;
        verify_module(&module).unwrap();

        let summary = std::sync::Arc::new(HeapOptSummary::compute(&module));
        assert!(
            summary.nocapture_params.contains(&(cold_grow, 0)),
            "external Global::grow ZST self parameter 0 must not block nocapture proof"
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        fc.set_heap_opt_summary(Some(summary));
        let mut f = module.defined_func(caller).unwrap().clone();
        let preserved = HeapOptPass
            .run(&mut f, Some(&module), &cfg, &mut fc)
            .unwrap();
        *module.defined_func_mut(caller).unwrap() = f;
        verify_module(&module).unwrap();
        assert_eq!(
            preserved,
            PreservedAnalyses::NONE,
            "cold-call slot promotion must fire when Phi merges same-offset slot addresses"
        );
    }

    #[test]
    fn cold_slot_promote_promotes_internal_vecdeque_after_inlining() {
        use super::{
            ColdSlotPromotePass, FunctionAnalysisCache, FunctionPass, HeapOptSummary, Linkage,
            PreservedAnalyses,
        };
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let global_grow = mb.declare_extern(
            "_RNvXs1_NtCsi5ExzniCm18_5alloc5allocNtB5_6GlobalNtNtCscU3eBM7XTL9_4core5alloc9Allocator4grow",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::Rust,
            ),
        );
        let mut grow_meta = wz_ir::FunctionMeta::new(target.features);
        grow_meta.linkage = Linkage::Internal;
        grow_meta.no_inline = true;
        let vd_grow = mb.declare_function_with_meta(
            "_RNvMs4_NtNtCs_5alloc11collections9vec_dequeINtB5_8VecDequejE4growCs_test",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            grow_meta,
        );
        {
            let mut fb = mb.build_function(vd_grow);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p0 = fb.param(0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p_ptr = fb.ptr_offset(p0, c8);
            let old_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let c64 = fb.const_int(TypeId::I64, 64);
            let new_ptr = fb
                .call(global_grow, &[p0, old_ptr, c64], TypeId::PTR, None, None)
                .unwrap();
            fb.store(p_ptr, new_ptr, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let mut main_meta = wz_ir::FunctionMeta::new(target.features);
        main_meta.linkage = Linkage::Internal;
        let internal_main = mb.declare_function_with_meta(
            "_RNvCs_test4main",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            main_meta,
        );
        {
            let mut fb = mb.build_function(internal_main);
            let entry = fb.create_block();
            let grow_bb = fb.create_block();
            let merge_bb = fb.create_block();

            let slot = fb.create_slot(32, 8);

            fb.switch_to_block(entry);
            let s0 = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let p_ptr = fb.ptr_offset(s0, c8);
            let p_head = fb.ptr_offset(s0, c16);
            let p_len = fb.ptr_offset(s0, c24);
            let n = fb.param(0);
            let null_p = fb.const_zero(TypeId::PTR);
            fb.store(s0, n, 8);
            fb.store(p_ptr, null_p, 8);
            fb.store(p_head, c0, 8);
            fb.store(p_len, n, 8);
            let is_z = fb.icmp(ICmpPred::Eq, n, c0);
            fb.branch(is_z, grow_bb, merge_bb);

            fb.switch_to_block(grow_bb);
            fb.call(vd_grow, &[s0], TypeId::VOID, None, None);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let v_cap = fb.load(s0, TypeId::I64, 8);
            let v_len = fb.load(p_len, TypeId::I64, 8);
            let sum = fb.add(v_cap, v_len);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.defined_func_mut(internal_main).unwrap().blocks[1].cold = true;
        verify_module(&module).unwrap();

        let summary = std::sync::Arc::new(HeapOptSummary::compute(&module));
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Early HeapOptPass still defers 32-byte VecDeque slots inside inlinable internal funcs.
        let mut fc_early = FunctionAnalysisCache::new();
        fc_early.set_heap_opt_summary(Some(summary.clone()));
        let mut f_early = module.defined_func(internal_main).unwrap().clone();
        let early_preserved = HeapOptPass
            .run(&mut f_early, Some(&module), &cfg, &mut fc_early)
            .unwrap();
        assert_eq!(
            early_preserved,
            PreservedAnalyses::ALL,
            "early HeapOptPass should still defer 32B VecDeque promotion in inlinable internal funcs"
        );

        // Late ColdSlotPromotePass (after all inlining) must promote it.
        let mut fc_late = FunctionAnalysisCache::new();
        fc_late.set_heap_opt_summary(Some(summary));
        let mut f_late = module.defined_func(internal_main).unwrap().clone();
        let late_preserved = ColdSlotPromotePass
            .run(&mut f_late, Some(&module), &cfg, &mut fc_late)
            .unwrap();
        *module.defined_func_mut(internal_main).unwrap() = f_late;
        verify_module(&module).unwrap();
        assert_eq!(
            late_preserved,
            PreservedAnalyses::NONE,
            "late ColdSlotPromotePass must promote 32B VecDeque slots in Linkage::Internal functions like main"
        );
    }

    #[test]
    fn narrow_loop_array_narrows_bounded_i64_alloc_to_i32_with_sext_bijection() {
        use super::{
            FunctionAnalysisCache, FunctionPass, NarrowLoopArrayPass, PreservedAnalyses,
        };
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "narrow_loop_test",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let n = fb.param(0);
            let idx = fb.param(1);
            let reps = fb.param(2);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c8 = fb.const_int(TypeId::I64, 8);
            let cff = fb.const_int(TypeId::I8, 0xFF);
            let neg1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_iid, i_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (acc_phi_iid, acc_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let cont = fb.icmp(ICmpPred::Ult, i_phi, reps);
            fb.branch(cont, body, exit);

            fb.switch_to_block(body);
            let bytes = fb.binop(Opcode::Shl, InstFlags::NONE, n, c3);
            let ptr = fb
                .call(alloc_fn, &[bytes, c8], TypeId::PTR, None, None)
                .unwrap();
            fb.memset(ptr, cff, bytes, 8, false);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx, n);
            let store_bb = fb.create_block();
            let latch = fb.create_block();
            fb.branch(in_bounds, store_bb, latch);

            fb.switch_to_block(store_bb);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c3);
            let ep = fb.ptr_offset(ptr, off);
            let prev = fb.load(ep, TypeId::I64, 8);
            let was_max = fb.icmp(ICmpPred::Eq, prev, neg1);
            let was_max64 = fb.cast(Opcode::ZExt, was_max, TypeId::I64);
            fb.store(ep, idx, 8);
            let after = fb.load(ep, TypeId::I64, 8);
            let step = fb.add(was_max64, after);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, step_phi) = fb.phi(TypeId::I64, &[(body, c0), (store_bb, step)]);
            fb.call(dealloc_fn, &[ptr, bytes, c8], TypeId::VOID, None, None);
            let i_next = fb.add(i_phi, c1);
            let acc_next = fb.add(acc_phi, step_phi);
            fb.jump(hdr);

            fb.add_phi_incoming(i_phi_iid, latch, i_next);
            fb.add_phi_incoming(acc_phi_iid, latch, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc_phi]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        let mut f = module.defined_func(fid).unwrap().clone();
        let preserved = NarrowLoopArrayPass
            .run(&mut f, Some(&module), &cfg, &mut fc)
            .unwrap();
        *module.defined_func_mut(fid).unwrap() = f;
        verify_module(&module).unwrap();
        assert_eq!(
            preserved,
            PreservedAnalyses::NONE,
            "NarrowLoopArrayPass must clone loop behind n <= i32::MAX and narrow i64 buffer to i32"
        );
        let f_after = module.defined_func(fid).unwrap();
        let has_i32_load = (0..f_after.blocks.len()).any(|bi| {
            f_after
                .block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| {
                let ins = f_after.insts[iid.index()];
                ins.op == Opcode::Load && f_after.value_type(ins.result) == Some(TypeId::I32)
            })
        });
        assert!(has_i32_load, "narrowed clone must contain narrowed I32 Load");
    }

    #[test]
    fn cold_slot_promote_fast_skips_without_cold_block_or_cold_callee() {
        use super::{
            ColdSlotPromotePass, FunctionAnalysisCache, FunctionPass, HeapOptSummary,
            PreservedAnalyses,
        };
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let warm_callee = mb.declare_function(
            "warm_helper",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(warm_callee);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "warm_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(24, 8);
            let p = fb.addr_of_slot(s);
            fb.store(p, x, 8);
            let r = fb.call(warm_callee, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let summary = std::sync::Arc::new(HeapOptSummary::compute(&module));
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        fc.set_heap_opt_summary(Some(summary));
        let mut f = module.defined_func(caller).unwrap().clone();
        let preserved = ColdSlotPromotePass
            .run(&mut f, Some(&module), &cfg, &mut fc)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);
    }

    #[test]
    fn cold_slot_promote_handles_72b_btreemap_iter_slot() {
        use super::{
            ColdSlotPromotePass, FunctionAnalysisCache, FunctionPass, HeapOptSummary,
            PreservedAnalyses,
        };
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut cold_meta = wz_ir::FunctionMeta::new(target.features);
        cold_meta.cold = true;
        cold_meta.no_inline = true;
        let cold_callee = mb.declare_function_with_meta(
            "cold_drop_72b",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_callee);
            let _p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.ret(&[]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "caller_72b_iter",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let cold_bb = fb.create_block();
            let ret_bb = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(72, 8);
            let p = fb.addr_of_slot(s);
            let c64 = fb.const_int(TypeId::I64, 64);
            let p64 = fb.ptr_offset(p, c64);
            fb.store(p, x, 8);
            fb.store(p64, x, 8);
            let a = fb.load(p, TypeId::I64, 8);
            let b = fb.load(p64, TypeId::I64, 8);
            let sum = fb.add(a, b);
            let z = fb.const_zero(TypeId::I64);
            let cond = fb.icmp(wz_ir::ICmpPred::Eq, x, z);
            fb.branch(cond, cold_bb, ret_bb);
            fb.switch_to_block(cold_bb);
            fb.call(cold_callee, &[p], TypeId::VOID, None, None);
            fb.jump(ret_bb);
            fb.switch_to_block(ret_bb);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let summary = std::sync::Arc::new(HeapOptSummary::compute(&module));
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        fc.set_heap_opt_summary(Some(summary));
        let mut f = module.defined_func(caller).unwrap().clone();
        let preserved = ColdSlotPromotePass
            .run(&mut f, Some(&module), &cfg, &mut fc)
            .unwrap();
        assert_ne!(
            preserved,
            PreservedAnalyses::ALL,
            "72-byte 8-byte-aligned slot (e.g. BTreeMap::Iter) must be promoted by ColdSlotPromotePass"
        );
    }
}

#[cfg(test)]
#[path = "heap_opt_narrow_tests.rs"]
mod narrow_tests;
