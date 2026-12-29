//! Cost-model function inliner with bottom-up SCC traversal and `cold_tier`
//! `-O3` auto-tiering (`06-wz-opt.md` §3.9).
mod feature_followup;
mod main_path;
mod resolve;
mod reuse;
#[cfg(test)]
mod site_tests;
mod slot_drop;
#[cfg(test)]
mod small_fp_leaf_tests;
pub(crate) mod tree;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, EhAux, FuncEntry, FuncId, Function, Inst, InstFlags,
    InstId, InstLink, Linkage, Module, Opcode, ParamKind, SlotId, SwitchData, TypeId, ValueFlags,
    ValueId,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, OptLevel};

use crate::analysis::{AllocatorKind, CallGraph, Tier, classify_allocator_symbol};
use crate::passes::invoke_to_call::{
    compute_interposable_unwind_taint, is_callee_guaranteed_nounwind, is_interposable_linkage,
};
use crate::passes::util::{
    batch_replace_uses, const_int_of, for_each_inst_value_use, rename_phi_pred,
    replace_all_uses_with, unlink_inst_clean,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Hard per-caller instruction growth cap preventing exponential blowup on diamond call graphs.
const MAX_CALLER_INLINED_INSTS_OPT: usize = 1600;
const MAX_CALLER_INLINED_INSTS_SMALL: usize = 2048;
/// Growth allowed for `#[inline(always)]` callees once a caller has used up its ordinary budget.
/// The attribute is a request, not a hint, and large dispatch loops rely on it at hundreds of
/// sites; the cap only stops runaway growth.
const MAX_ALWAYS_INLINE_FOLLOWUP_INSTS: usize = 24_000;
/// A body of this many instructions is no larger than the call it replaces, so inlining it never
/// grows the caller and never counts against a budget.
const CALL_SIZED_INSTS: usize = 8;
/// Extra growth a large caller may spend on non-cold callees of up to [`SMALL_HELPER_INSTS`].
const MAX_SMALL_HELPER_FOLLOWUP_INSTS: usize = 8_192;
const SMALL_HELPER_INSTS: usize = 24;
/// A call-free, loop-free floating-point leaf of this many instructions that emit code is worth
/// copying to every call site that is not cold: no full vector register survives a call, so the
/// call costs a store and a load for each live float on top of the call sequence itself.
const SMALL_FP_LEAF_COST_INSTS: usize = 28;
/// Limits for merging the only call of an internal function that belongs to a recursive cycle. The
/// original disappears, so this costs no code, but each level of recursion then needs its stack.
const MAX_SOLE_CALL_INSTS: usize = 1_200;
const MAX_SOLE_CALL_STACK_BYTES: u64 = 1_024;
/// Drop glue this small is a check in front of a rare release, such as a reference count.
const SMALL_DROP_GLUE_INSTS: usize = 40;
/// Soft total-size cap on `Tier::Default` call sites (measured in caller non-cold substantive insts).
const MAX_CALLER_TOTAL_INSTS_DEFAULT: usize = 420;
/// Soft total-size cap on `Tier::Hot` (non-leaf) and small (`<= 320`-inst) single-caller
/// internal call sites when inlining callees with `> 60` live insts.
const MAX_CALLER_TOTAL_INSTS_OPT: usize = 1200;
/// Per-caller instruction growth cap for non-self calls within the same mutually recursive SCC.
const MAX_SAME_SCC_INLINED_INSTS: usize = 384;

/// Bottom-up SCC cost-model inliner with `cold_tier` O3 auto-tiering.
pub struct InlinePass;

impl ModulePass for InlinePass {
    fn name(&self) -> &'static str {
        "inline"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level == OptLevel::None || module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut any_inlined = reuse::prepare(module, cfg, analyses);
        let cg: Arc<CallGraph> = analyses.call_graph_arc(module);

        // Map each defined FuncId -> SCC index and collect recursive functions
        // (mutually recursive SCCs or self-recursive nodes).
        let mut scc_of: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut recursive_funcs: FxHashSet<FuncId> = FxHashSet::default();
        let mut self_recursive_funcs: FxHashSet<FuncId> = FxHashSet::default();
        for (scc_idx, scc) in cg.sccs.iter().enumerate() {
            for &fid in scc {
                scc_of.insert(fid, scc_idx);
                let is_self_rec = cg
                    .edges
                    .get(&fid)
                    .is_some_and(|sites| sites.iter().any(|s| s.callee == fid));
                if is_self_rec {
                    self_recursive_funcs.insert(fid);
                }
                if scc.len() >= 2 || is_self_rec {
                    recursive_funcs.insert(fid);
                }
            }
        }

        // Count total direct call sites targeting each callee (for single-caller bonus)
        // and track callees reached from recursive functions (plus 1 hop through tiny
        // `#[inline]` forwarding/lazy-init wrappers such as `Option::get_or_insert_with`)
        // so those tiny wrappers don't absorb large looping callees before inlining into
        // their recursive caller.
        let mut total_callers: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut called_by_recursive: FxHashSet<FuncId> = FxHashSet::default();
        for (&caller_fid, sites) in &cg.edges {
            let caller_rec = recursive_funcs.contains(&caller_fid);
            for site in sites {
                *total_callers.entry(site.callee).or_insert(0) += 1;
                if caller_rec && site.callee != caller_fid {
                    called_by_recursive.insert(site.callee);
                }
            }
        }
        let mut inlined_callees: FxHashSet<FuncId> = FxHashSet::default();
        let mut callee_summaries: FxHashMap<FuncId, CalleeSummary> = FxHashMap::default();
        let mut interposable_tainted: Option<FxHashSet<FuncId>> = None;

        // Propagate up to 3 hops through tiny non-recursive forwarding/lazy-init wrappers
        // (e.g. `Option::get_or_insert_with` -> `FnOnce::call_once` -> closure `|| board.check_info()`),
        // measuring live instructions (ignoring dead unlinked slots in `f.insts`).
        let mut frontier: Vec<FuncId> = called_by_recursive.iter().copied().collect();
        for _ in 0..3 {
            let mut next_frontier = Vec::new();
            for wf in frontier {
                if recursive_funcs.contains(&wf) {
                    continue;
                }
                let is_tiny_wrapper = module.defined_func(wf).is_some_and(|f| {
                    (f.meta.inline_hint || total_callers.get(&wf).copied().unwrap_or(0) == 1)
                        && get_callee_summary(module, wf, &mut callee_summaries)
                            .is_some_and(|s| s.live_insts <= 80)
                });
                if is_tiny_wrapper
                    && let Some(sites) = cg.edges.get(&wf)
                {
                    for site in sites {
                        if site.callee != wf && called_by_recursive.insert(site.callee) {
                            next_frontier.push(site.callee);
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        // Bottom-up topological SCC order: callees are processed before callers.
        for scc in &cg.sccs {
            for &caller_id in scc {
                let caller_is_recursive = recursive_funcs.contains(&caller_id);
                let caller_is_self_recursive = self_recursive_funcs.contains(&caller_id);
                let caller_called_by_recursive = called_by_recursive.contains(&caller_id);
                let inlined_here = inline_into_caller(
                    module,
                    caller_id,
                    caller_is_recursive,
                    caller_is_self_recursive,
                    caller_called_by_recursive,
                    any_inlined,
                    cfg,
                    analyses,
                    &scc_of,
                    &recursive_funcs,
                    &total_callers,
                    &mut callee_summaries,
                    &mut interposable_tainted,
                    &mut inlined_callees,
                );
                if inlined_here {
                    if let Some(caller) = module.defined_func_mut(caller_id) {
                        caller.compact_aux_tables();
                    }
                    callee_summaries.remove(&caller_id);
                    any_inlined = true;
                }
            }
        }

        if any_inlined {
            super::inline_live::prune_consumed_internal_funcs(module, &total_callers, &inlined_callees, analyses);
            Ok(PreservedAnalyses::EFFECTS.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Clone, Copy)]
struct CalleeSummary {
    basic_ok: bool,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    is_drop_glue: bool,
    has_may_unwind_asm: bool,
    has_invalid_resume: bool,
    has_itanium_eh: bool,
    has_resume: bool,
    has_seh: bool,
    has_switch: bool,
    has_fp_ops: bool,
    max_switch_cases: u16,
    cold_panic_blocks: u16,
    live_insts: usize,
    live_stack_bytes: u64,
    /// Lazily populated `(non_cold_insts, cold_insts, non_cold_calls)` (`ColdTierMap`-aware).
    cost_counts: Option<(usize, usize, u32)>,
    /// Lazily populated natural-loop count for recursive/multi-loop inline guards.
    loop_count: Option<u16>,
}

fn contains_mangled_drop_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    let needle = b"4drop";
    let mut start = 0;
    while let Some(pos) = name[start..].find("4drop") {
        let idx = start + pos;
        let prev_ok = idx == 0 || !bytes[idx - 1].is_ascii_digit();
        let after = idx + needle.len();
        let next_ok = bytes
            .get(after)
            .is_none_or(|&b| !b.is_ascii_lowercase() && b != b'_');
        if prev_ok && next_ok {
            return true;
        }
        start = after;
    }
    false
}

fn is_fmt_debug_display_name(name: &str) -> bool {
    name.contains("::fmt::")
        || ((name.contains("Debug") || name.contains("Display")) && name.contains("fmt"))
}

/// Whether some path through `func` returns without making a call, as in drop glue that first
/// checks a count or a tag and usually has nothing to release.
fn has_call_free_path(func: &Function) -> bool {
    let mut seen = vec![false; func.blocks.len()];
    let mut pending = vec![BlockId::new(0)];
    while let Some(bb) = pending.pop() {
        if std::mem::replace(&mut seen[bb.index()], true) {
            continue;
        }
        let mut calls = false;
        for iid in func.block_insts(bb) {
            calls |= matches!(
                func.insts[iid.index()].op,
                Opcode::Call | Opcode::Invoke | Opcode::TailCall
            );
        }
        if calls {
            continue;
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        let ops = func.inst_raw_operands(&term);
        match term.op {
            Opcode::Return => return true,
            Opcode::Jump => pending.push(BlockId::new(ops[0])),
            Opcode::Branch => pending.extend([BlockId::new(ops[1]), BlockId::new(ops[2])]),
            _ => {}
        }
    }
    false
}

fn is_drop_glue_name(name: &str) -> bool {
    if name.contains("drop_glue")
        || name.contains("drop_in_place")
        || name.contains("Drop4drop")
        || name.contains("Drop$GT$4drop")
        || name.contains("Drop>::drop")
        || (name.contains("Drop") && name.ends_with("4drop"))
        || name.ends_with("::drop")
    {
        return true;
    }
    if contains_mangled_drop_ident(name)
        && (name.contains("7raw_vec")
            || name.contains("6RawVec")
            || name.contains("11RawVecInner")
            || name.contains("3vec")
            || name.contains("3Vec")
            || name.contains("5boxed")
            || name.contains("3Box")
            || name.contains("6string")
            || name.contains("6String")
            || name.contains("5btree")
            || name.contains("8BTreeMap")
            || name.contains("7HashMap")
            || name.contains("8hash_map"))
    {
        return true;
    }
    if (name.contains("RawVec")
        || name.contains("Vec<")
        || name.contains("Box<")
        || name.contains("String")
        || name.contains("BTreeMap")
        || name.contains("HashMap"))
        && let Some(pos) = name.rfind("::drop")
    {
        let tail = &name[pos + "::drop".len()..];
        if tail.is_empty() || tail.starts_with('<') {
            return true;
        }
    }
    false
}

fn is_direct_leaf_nounwind(
    module: &Module,
    fid: FuncId,
    tainted: &FxHashSet<FuncId>,
) -> bool {
    let Some(callee) = module.defined_func(fid) else {
        return false;
    };
    if callee.blocks.is_empty()
        || is_interposable_linkage(callee.meta.linkage)
        || tainted.contains(&fid)
    {
        return false;
    }
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = &callee.insts[iid.index()];
            match inst.op {
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::Invoke
                | Opcode::TailCall
                | Opcode::Resume
                | Opcode::CatchSwitch => return false,
                Opcode::CleanupRet if !inst.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
                    return false;
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr
                    if callee
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_some_and(|a| a.options.may_unwind) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn summarize_callee(module: &Module, callee: &Function) -> CalleeSummary {
    let fail = CalleeSummary {
        basic_ok: false,
        has_calls: false,
        has_invoke_or_dealloc: false,
        is_drop_glue: false,
        has_may_unwind_asm: false,
        has_invalid_resume: false,
        has_itanium_eh: false,
        has_resume: false,
        has_seh: false,
        has_switch: false,
        has_fp_ops: false,
        max_switch_cases: 0,
        cold_panic_blocks: 0,
        live_insts: 0,
        live_stack_bytes: 0,
        cost_counts: None,
        loop_count: None,
    };
    if callee.blocks.is_empty()
        || callee.meta.no_inline
        || callee.sig.variadic
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
        || callee.meta.calling_conv == CallingConv::Naked
        || callee.sig.returns.len() > 2
    {
        return fail;
    }
    for (idx, attr) in callee.sig.param_attrs.iter().enumerate() {
        if let ParamKind::ByVal { size, align } = attr.kind
            && (size == 0
                || align == 0
                || !align.is_power_of_two()
                || callee.sig.params.get(idx) != Some(&TypeId::PTR))
        {
            return fail;
        }
    }

    let mut has_calls = false;
    let mut has_invoke_or_dealloc = false;
    let mut has_may_unwind_asm = false;
    let mut has_itanium_eh = false;
    let mut has_resume = false;
    let mut has_seh = false;
    let mut has_switch = false;
    let mut has_fp_ops = false;
    let mut max_switch_cases = 0u16;
    let mut cold_panic_blocks = 0u16;
    let mut live_insts = 0usize;

    for bi in 0..callee.blocks.len() {
        let blk = &callee.blocks[bi];
        let mut block_has_call = false;
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            live_insts += 1;
            let inst = callee.insts[iid.index()];
            if !has_fp_ops
                && inst.result.is_valid()
                && matches!(
                    callee.value_type(inst.result),
                    Some(TypeId::F16 | TypeId::F32 | TypeId::F64)
                )
            {
                has_fp_ops = true;
            }
            match inst.op {
                Opcode::Switch => {
                    has_switch = true;
                    let cases = callee
                        .aux_switches
                        .get(inst.aux as usize)
                        .map_or(0, |sw| sw.cases.len());
                    max_switch_cases = max_switch_cases.max(cases.min(u16::MAX as usize) as u16);
                }
                Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchRet
                | Opcode::CleanupRet => {
                    has_seh = true;
                }
                Opcode::LandingPad => {
                    has_itanium_eh = true;
                }
                Opcode::Invoke | Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
                    has_calls = true;
                    block_has_call = true;
                    if inst.op == Opcode::Invoke {
                        has_invoke_or_dealloc = true;
                    }
                    if let Some(cd) = callee.aux_calls.get(inst.aux as usize) {
                        if cd.funclet.is_some() {
                            has_seh = true;
                        }
                        if !has_invoke_or_dealloc
                            && let CallTarget::Direct(target_cid) = cd.target
                            && module.func_name(target_cid).is_some_and(|n| {
                                classify_allocator_symbol(n) == Some(AllocatorKind::Dealloc)
                                    || is_drop_glue_name(n)
                                    || n.contains("deallocate")
                            })
                        {
                            has_invoke_or_dealloc = true;
                        }
                    }
                }
                Opcode::Resume => {
                    let ops = callee.inst_raw_operands(&inst);
                    if ops.len() != 1
                        || callee.value_type(ValueId::new(ops[0])) != Some(TypeId::PTR)
                    {
                        return CalleeSummary {
                            basic_ok: false,
                            has_invalid_resume: true,
                            ..fail
                        };
                    }
                    has_itanium_eh = true;
                    has_resume = true;
                }
                Opcode::VaStart => return fail,
                Opcode::InlineAsm | Opcode::InlineAsmBr
                    if callee
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_some_and(|a| a.options.may_unwind) =>
                {
                    has_may_unwind_asm = true;
                }
                _ => {}
            }
        }
        let last_iid = blk.last_inst;
        let is_trap_exit = last_iid.is_valid()
            && matches!(
                callee.insts[last_iid.index()].op,
                Opcode::Unreachable | Opcode::Trap
            );
        if is_trap_exit || (blk.cold && block_has_call) {
            cold_panic_blocks = cold_panic_blocks.saturating_add(1);
        }
    }

    CalleeSummary {
        basic_ok: true,
        has_calls,
        has_invoke_or_dealloc,
        is_drop_glue: is_drop_glue_name(&callee.name),
        has_may_unwind_asm,
        has_invalid_resume: false,
        has_itanium_eh,
        has_resume,
        has_seh,
        has_switch,
        has_fp_ops,
        max_switch_cases,
        cold_panic_blocks,
        live_insts,
        live_stack_bytes: super::inline_live::compute_live_stack_bytes(callee),
        cost_counts: None,
        loop_count: None,
    }
}

fn get_callee_summary(
    module: &Module,
    callee_id: FuncId,
    cache: &mut FxHashMap<FuncId, CalleeSummary>,
) -> Option<CalleeSummary> {
    if let Some(&s) = cache.get(&callee_id) {
        return Some(s);
    }
    let callee = module.defined_func(callee_id)?;
    let s = summarize_callee(module, callee);
    cache.insert(callee_id, s);
    Some(s)
}

#[inline]
fn call_has_large_ptr_arg(caller: &Function, callee: &Function, call_inst: &Inst) -> bool {
    call_arg_operands(caller, call_inst)
        .iter()
        .enumerate()
        .any(|(arg_idx, &raw_arg)| {
            if callee
                .sig
                .param_attrs
                .get(arg_idx)
                .is_some_and(|a| matches!(a.kind, ParamKind::ByVal { size, .. } if size >= 64))
            {
                return true;
            }
            crate::analysis::ptr_base_slot(caller, ValueId::new(raw_arg)).is_some_and(|s| {
                caller.slots.get(s.index()).is_some_and(|sl| sl.size >= 64)
            })
        })
}

#[allow(clippy::too_many_arguments)]
fn inline_into_caller(
    module: &mut Module,
    caller_id: FuncId,
    caller_is_recursive: bool,
    caller_is_self_recursive: bool,
    caller_called_by_recursive: bool,
    any_inlined: bool,
    cfg: &OptPipelineConfig,
    analyses: &mut AnalysisCache,
    scc_of: &FxHashMap<FuncId, usize>,
    recursive_funcs: &FxHashSet<FuncId>,
    total_callers: &FxHashMap<FuncId, usize>,
    callee_summaries: &mut FxHashMap<FuncId, CalleeSummary>,
    interposable_tainted: &mut Option<FxHashSet<FuncId>>,
    inlined_callees: &mut FxHashSet<FuncId>,
) -> bool {
    let Some((caller_opt_level, caller_is_cold)) = module.defined_func(caller_id).map(|f| (f.meta.opt_level, crate::analysis::callgraph::has_cold_body(f))) else {
        return false;
    };
    let crate_level = cfg.level;
    let Some(caller_cfg_cow) = cfg.for_function(caller_opt_level) else {
        return false;
    };
    let cfg: &OptPipelineConfig = &caller_cfg_cow;

    // Reuse caller's cached ColdTierMap / CfgInfo and collect candidate direct Call instructions,
    // `(caller_non_cold_insts, caller_total_insts)`, and whether the caller performs a local
    // heap allocation (`Alloc`/`AllocZeroed`) in a single pass over RPO.
    let (
        mut block_tiers,
        mut call_insts,
        mut caller_non_cold_insts,
        mut caller_live_insts,
        mut caller_has_local_alloc,
    ): (Vec<Tier>, Vec<InstId>, usize, usize, bool) = {
        let Some(caller) = module.defined_func(caller_id) else {
            return false;
        };
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() {
            return false;
        }
        // Fast check: skip 5 heavy CFG/Dom/PostDom/Loop/ColdTier analyses when the
        // caller has no direct call targeting an eligible defined non-self callee.
        let allow_same_scc = matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
        let caller_scc = scc_of.get(&caller_id);
        let has_inlinable_target = caller.aux_calls.iter().any(|cd| {
            let CallTarget::Direct(cid) = cd.target else {
                return false;
            };
            let is_same_scc = scc_of.get(&cid) == caller_scc;
            if cid == caller_id || (is_same_scc && !allow_same_scc) {
                return false;
            }
            let Some(callee) = module.defined_func(cid) else {
                return false;
            };
            if crate::pipeline::effective_func_opt_level(crate_level, callee.meta.opt_level)
                == OptLevel::None
            {
                return false;
            }
            if !is_same_scc
                && !callee.meta.always_inline
                && !is_drop_glue_name(&callee.name)
                && recursive_funcs.contains(&cid)
            {
                return false;
            }
            get_callee_summary(module, cid, callee_summaries).is_some_and(|s| s.basic_ok)
        });
        if !has_inlinable_target {
            return false;
        }
        let fc = analyses.func_cache(caller_id);
        let tiers = fc.cold_tiers(caller, Some(module)).tiers.clone();
        let cfg_info = fc.cfg(caller);

        let mut calls = Vec::new();
        let mut non_cold_insts = 0usize;
        let mut live_insts = 0usize;
        let mut has_local_alloc = false;
        for &bb in cfg_info.rpo() {
            let is_cold = caller.blocks[bb.index()].cold
                || (cfg.cold_tier_enabled && tiers.get(bb.index()).copied() == Some(Tier::Cold));
            for iid in caller.block_insts(bb) {
                live_insts += 1;
                let inst = caller.insts[iid.index()];
                if !is_cold && !is_zero_cost_op(inst.op) {
                    non_cold_insts += 1;
                }
                if matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                    calls.push(iid);
                }
                if !has_local_alloc
                    && matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall)
                    && let Some(cd) = caller.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(target_cid) = cd.target
                    && module.func_name(target_cid).is_some_and(|n| {
                        matches!(
                            classify_allocator_symbol(n),
                            Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                        )
                    })
                {
                    has_local_alloc = true;
                }
            }
        }
        (tiers, calls, non_cold_insts, live_insts, has_local_alloc)
    };

    if call_insts.is_empty() {
        return false;
    }

    let max_caller_inlined = match cfg.level {
        OptLevel::Default | OptLevel::Aggressive => MAX_CALLER_INLINED_INSTS_OPT,
        _ => MAX_CALLER_INLINED_INSTS_SMALL,
    };

    let mut added_insts = 0usize;
    let mut hot_drop_followup_added = 0usize;
    let mut newly_exposed_hot_enqueued = 0usize;
    let mut feature_unlocked_enqueued = 0usize;
    let mut tiny_leaf_followup_added = 0usize;
    let mut always_inline_followup_added = 0usize;
    let mut small_helper_followup_added = 0usize;
    let mut single_caller_hot_followup_added = 0usize;
    let mut same_scc_added_insts = 0usize;
    let mut inlined_same_scc: FxHashSet<FuncId> = FxHashSet::default();
    let allow_same_scc = matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
    let aggressive = cfg.level == OptLevel::Aggressive && !caller_is_recursive;
    let mut changed = aggressive && reuse::run(module, caller_id, &mut call_insts, &mut block_tiers);
    let mut caller_has_seh_cache: Option<bool> = None;
    let (mut caller_has_itanium_eh_cache, mut caller_has_fp_cache, mut caller_callee_sites): (Option<bool>, Option<bool>, FxHashMap<FuncId, usize>) = (None, None, module.defined_func(caller_id).map(|c| super::inline_live::count_direct_call_sites(c, &call_insts)).unwrap_or_default());

    let mut call_idx = 0usize;
    while call_idx < call_insts.len() {
        let call_iid = call_insts[call_idx];
        call_idx += 1;
        if added_insts >= max_caller_inlined.max(2400)
            && hot_drop_followup_added >= 256
            && tiny_leaf_followup_added >= if feature_unlocked_enqueued > 0 { 2048 } else { 512 }
            && always_inline_followup_added >= MAX_ALWAYS_INLINE_FOLLOWUP_INSTS
            && small_helper_followup_added >= MAX_SMALL_HELPER_FOLLOWUP_INSTS
            && (caller_is_recursive || single_caller_hot_followup_added >= 1400)
        {
            break;
        }

        // Inspect call site and callee legality + cost before mutating `module`.
        let decision = {
            let Some(caller) = module.defined_func(caller_id) else {
                break;
            };
            let call_bb = caller.inst_links[call_iid.index()].block;
            if call_bb.is_invalid() {
                continue;
            }
            let call_inst = caller.insts[call_iid.index()];
            if !matches!(call_inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let invoke_targets = if call_inst.op == Opcode::Invoke {
                let ops = caller.inst_raw_operands(&call_inst);
                if ops.len() < 2 {
                    continue;
                }
                let normal_bb = BlockId::new(ops[0]);
                let unwind_bb = BlockId::new(ops[1]);
                if !normal_bb.is_valid() || !unwind_bb.is_valid() || normal_bb == unwind_bb {
                    continue;
                }
                Some((normal_bb, unwind_bb))
            } else {
                None
            };
            let Some(cd) = caller.aux_calls.get(call_inst.aux as usize) else {
                continue;
            };
            let caller_pad = cd.funclet;
            let CallTarget::Direct(callee_id) = cd.target else {
                continue;
            };
            if callee_id == caller_id {
                continue;
            }
            let is_same_scc = scc_of.get(&callee_id) == scc_of.get(&caller_id);
            if is_same_scc && !allow_same_scc {
                continue;
            }
            let Some(summary) = get_callee_summary(module, callee_id, callee_summaries) else {
                continue;
            };
            if !summary.basic_ok {
                continue;
            }
            let Some(callee) = module.defined_func(callee_id) else {
                continue;
            };
            if crate::pipeline::effective_func_opt_level(crate_level, callee.meta.opt_level)
                == OptLevel::None
            {
                continue;
            }
            let is_sole_call_in_cycle = cfg.level == OptLevel::Aggressive
                && total_callers.get(&callee_id).copied() == Some(1)
                && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                && !callee.meta.no_inline
                && !callee.meta.cold
                && !caller_is_cold
                && recursive_funcs.contains(&callee_id)
                && summary.live_insts <= MAX_SOLE_CALL_INSTS
                && summary.live_stack_bytes <= MAX_SOLE_CALL_STACK_BYTES
                && block_tiers.get(call_bb.index()).copied() != Some(Tier::Cold)
                && !callee.aux_calls.iter().any(|call| {
                    matches!(call.target, CallTarget::Direct(target) if target == callee_id)
                });
            let is_small_drop_glue = (summary.is_drop_glue
                && summary.live_insts <= SMALL_DROP_GLUE_INSTS
                && has_call_free_path(callee)
                || slot_drop::is_worth_inlining(
                    module,
                    caller,
                    callee,
                    &summary,
                    &call_inst,
                    block_tiers.get(call_bb.index()).copied(),
                ))
                && !caller_is_cold
                && !callee.meta.cold
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                && main_path::is_on_main_path(caller, call_bb, block_tiers.get(call_bb.index()).copied());
            if !is_same_scc
                && !callee.meta.always_inline
                && !is_small_drop_glue
                && !is_sole_call_in_cycle
                && recursive_funcs.contains(&callee_id)
            {
                continue;
            }
            if !is_callee_inlinable_with_summary(
                caller,
                callee,
                &summary,
                call_bb,
                &call_inst,
                invoke_targets,
                caller_pad,
                &mut caller_has_seh_cache,
                &mut caller_has_itanium_eh_cache,
            ) {
                continue;
            }

            let raw_tier = block_tiers
                .get(call_bb.index())
                .copied()
                .unwrap_or(Tier::Default);
            let call_site_tier = if cfg.cold_tier_enabled {
                raw_tier
            } else if raw_tier == Tier::Hot {
                Tier::Hot
            } else {
                Tier::Default
            };

            let callee_inst_count = summary.live_insts;
            let is_hot_small_drop_glue = call_site_tier == Tier::Hot
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                && summary.is_drop_glue
                && summary.has_invoke_or_dealloc
                && callee_inst_count <= 50;
            let is_single_caller_hot_large_ptr_early = cfg.level == OptLevel::Aggressive
                && !caller_is_recursive
                && !is_same_scc
                && !caller_is_cold
                && !callee.meta.cold
                && call_site_tier == Tier::Hot
                && !summary.is_drop_glue
                && total_callers.get(&callee_id).copied().unwrap_or(0) == 1
                && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                && callee_inst_count <= 1200
                && call_has_large_ptr_arg(caller, callee, &call_inst);
            let is_tiny_call_free_leaf = call_site_tier != Tier::Cold
                && !caller_is_cold
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                && !summary.is_drop_glue
                && !summary.has_calls
                && !summary.has_invoke_or_dealloc
                && callee_inst_count <= 42;
            let is_always_inline_non_cold = callee.meta.always_inline
                && call_site_tier != Tier::Cold
                && !caller_is_cold
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                && callee_inst_count <= 250;
            let callee_stack_bytes: u64 = if caller_is_recursive { summary.live_stack_bytes } else { 0 };
            let (caller_site_count_early, same_caller_sites) = (total_callers.get(&callee_id).copied().unwrap_or(0), caller_callee_sites.get(&callee_id).copied().unwrap_or(0));
            let is_hot_3caller_leaf_early = cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !caller_is_recursive && !is_same_scc && !summary.has_calls && !summary.is_drop_glue && caller_site_count_early <= 2 && callee_inst_count <= 260 && caller_non_cold_insts <= 800;
            let is_single_caller_hot_candidate = cfg.level == OptLevel::Aggressive
                && call_site_tier == Tier::Hot
                && !caller_is_cold
                && !is_same_scc
                && !recursive_funcs.contains(&callee_id)
                && !summary.is_drop_glue
                && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                && caller_site_count_early == 1
                && callee_inst_count <= if caller_is_recursive { 220 } else { 480 }
                && (!caller_is_recursive || callee_stack_bytes <= 512);
            let is_small_non_fp_default_early = cfg.level == OptLevel::Aggressive
                && call_site_tier == Tier::Default
                && !caller_is_cold
                && !is_same_scc
                && !recursive_funcs.contains(&callee_id)
                && !summary.is_drop_glue
                && !summary.has_fp_ops
                && !summary.has_invoke_or_dealloc
                && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                && caller_site_count_early == 1
                && callee_inst_count <= 130
                && (!caller_is_recursive || callee_stack_bytes <= 64);
            if is_same_scc
                && inlined_same_scc.contains(&callee_id)
                && !is_always_inline_non_cold
                && !is_small_drop_glue
                && !is_sole_call_in_cycle
            {
                continue;
            }
            let is_single_caller_hot_sret_tiny = cfg.level == OptLevel::Aggressive && !caller_is_recursive && !is_same_scc && !caller_is_cold && !callee.meta.cold && call_site_tier == Tier::Hot && !summary.is_drop_glue && caller_site_count_early == 1 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && callee.sig.sret_index() == Some(0) && caller_non_cold_insts <= 850 && callee_inst_count <= 1800 && call_arg_operands(caller, &call_inst).first().is_some_and(|&a| crate::analysis::ptr_base_slot(caller, ValueId::new(a)).is_some());
            let is_single_caller_sret_leaf_early = cfg.level == OptLevel::Aggressive && (!caller_is_recursive || callee_stack_bytes <= 128) && !is_same_scc && !caller_is_cold && !callee.meta.cold && call_site_tier == Tier::Hot && !summary.is_drop_glue && !summary.has_fp_ops && !summary.has_invoke_or_dealloc && caller_site_count_early == 1 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && callee.sig.sret_index() == Some(0) && caller_non_cold_insts <= 1100 && callee_inst_count <= 900 && call_arg_operands(caller, &call_inst).first().is_some_and(|&a| crate::analysis::ptr_base_slot(caller, ValueId::new(a)).is_some());
            let caller_inlined_cap = if is_single_caller_sret_leaf_early || is_single_caller_hot_sret_tiny { max_caller_inlined.max(4000) } else if cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !caller_is_recursive && !is_same_scc && !summary.is_drop_glue && !summary.has_itanium_eh && !summary.has_seh && same_caller_sites <= 2 && ((caller_site_count_early <= 4 && callee_inst_count <= 72 && callee.sig.sret_index() == Some(0)) || (caller_site_count_early <= 2 && ((callee_inst_count <= 220 && (callee.sig.sret_index() == Some(0) || callee.sig.params.contains(&TypeId::PTR))) || (matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && callee_inst_count <= 320 && callee.sig.params.contains(&TypeId::PTR) && callee.sig.returns.contains(&TypeId::PTR))))) && caller_non_cold_insts <= 3500 { max_caller_inlined.max(2400) } else if is_hot_3caller_leaf_early || is_single_caller_hot_large_ptr_early || (cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !caller_is_recursive && !is_same_scc && !summary.is_drop_glue && !summary.has_itanium_eh && !summary.has_seh && caller_site_count_early <= 2 && callee_inst_count <= 240 && caller_non_cold_insts <= 1400 && (callee.sig.sret_index() == Some(0) || callee.sig.params.contains(&TypeId::PTR))) { max_caller_inlined.max(2000) } else { max_caller_inlined };
            let is_tiny_feature_leaf = feature_followup::is_tiny_feature_leaf(
                module, callee, call_site_tier, caller_is_cold, cfg.level,
                summary.is_drop_glue, summary.has_calls, summary.has_invoke_or_dealloc, callee_inst_count,
            );
            let tiny_followup_cap = if is_tiny_feature_leaf { 2048 } else { 512 };
            let used_tiny_followup = added_insts + callee_inst_count > caller_inlined_cap
                && (is_tiny_call_free_leaf || is_tiny_feature_leaf)
                && tiny_leaf_followup_added + callee_inst_count <= tiny_followup_cap;
            let used_always_followup = added_insts + callee_inst_count > caller_inlined_cap
                && !used_tiny_followup
                && is_always_inline_non_cold
                && always_inline_followup_added + callee_inst_count
                    <= MAX_ALWAYS_INLINE_FOLLOWUP_INSTS;
            let used_single_hot_followup = !caller_is_recursive
                && added_insts + callee_inst_count > caller_inlined_cap
                && !used_tiny_followup
                && !used_always_followup
                && (is_single_caller_hot_candidate || is_small_non_fp_default_early)
                && single_caller_hot_followup_added + callee_inst_count <= 1400;
            let is_call_sized = callee_inst_count <= CALL_SIZED_INSTS;
            let is_small_helper = call_site_tier != Tier::Cold
                && !caller_is_cold
                && !is_same_scc
                && callee.meta.inline_hint
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                && callee_inst_count <= SMALL_HELPER_INSTS
                || is_small_drop_glue;
            let used_small_helper_followup = added_insts + callee_inst_count > caller_inlined_cap
                && !used_tiny_followup
                && !used_always_followup
                && (is_call_sized
                    || (is_small_helper
                        && small_helper_followup_added + callee_inst_count
                            <= MAX_SMALL_HELPER_FOLLOWUP_INSTS));
            let used_tiny_followup = used_tiny_followup && !is_call_sized;
            let used_small_helper_followup = used_small_helper_followup
                || (is_call_sized && added_insts + callee_inst_count > caller_inlined_cap);
            if !(added_insts + callee_inst_count <= caller_inlined_cap
                || used_small_helper_followup
                || is_sole_call_in_cycle
                || (is_hot_small_drop_glue && hot_drop_followup_added + callee_inst_count <= 256)
                || used_tiny_followup
                || used_always_followup
                || used_single_hot_followup)
            {
                continue;
            }
            let same_scc_cap = if is_always_inline_non_cold || is_small_drop_glue {
                MAX_ALWAYS_INLINE_FOLLOWUP_INSTS
            } else if cfg.level == OptLevel::Aggressive
                && call_site_tier == Tier::Hot
                && !caller_is_cold
                && callee_inst_count <= 120
            {
                MAX_SAME_SCC_INLINED_INSTS * 2
            } else {
                MAX_SAME_SCC_INLINED_INSTS
            };
            if is_same_scc && !is_sole_call_in_cycle && same_scc_added_insts + callee_inst_count > same_scc_cap {
                continue;
            }

            let has_local_slot_arg = call_arg_operands(caller, &call_inst)
                .iter().any(|&raw_arg| crate::analysis::ptr_base_slot(caller, ValueId::new(raw_arg)).is_some());
            let unescapes_local_slot_leaf = inline_alias::allow_cold_hint_leaf(matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive), caller_is_cold, callee.meta.inline_hint, summary.is_drop_glue, summary.has_calls, summary.has_invoke_or_dealloc, has_local_slot_arg, matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private), caller_site_count_early, callee_inst_count);

            let pgo_site_count = if caller.pgo_entry_count.is_some() {
                caller.pgo_block_count(call_bb).or(caller.pgo_entry_count)
            } else {
                None
            };
            let pgo_cold_site_count = total_callers.get(&callee_id).copied().unwrap_or(0);
            let pgo_cold_allow = call_site_tier == Tier::Cold
                && pgo_site_count.is_some()
                && !summary.is_drop_glue
                && !is_same_scc
                && ((pgo_cold_site_count == 1
                    && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                    && callee_inst_count <= 200)
                    || callee_inst_count <= cfg.target.call_overhead as usize);

            // Never inline call- or dealloc-containing drop glue into cold cleanup pads
            // (even if marked `always_inline`), and block non-tiny callees (`> 30` insts,
            // including `always_inline` helpers like `parse_escape`/`grow_one`) at `Tier::Cold`,
            // unless inlining a small call-free `#[inline]` leaf unescapes a local `StackSlot`
            // (e.g. `Skip::next` -> `Enumerate::nth`) so SROA can promote the hot loop's state,
            // or PGO allows single-caller internal / size-reducing cold inlining.
            if (callee.meta.cold && !caller_is_cold && !callee.meta.always_inline && !unescapes_local_slot_leaf) || (call_site_tier == Tier::Cold
                && !(unescapes_local_slot_leaf || is_small_drop_glue)
                && !pgo_cold_allow
                && ((summary.is_drop_glue
                    && (summary.has_calls || summary.has_invoke_or_dealloc))
                    || callee_inst_count > 30))
            {
                continue;
            }

            let mut accepted_callee_non_cold: Option<usize> = None;
            let mixer = aggressive && !is_same_scc && reuse::mixer(callee, callee_inst_count);
            let replaces_its_call = is_call_sized
                && !is_same_scc
                && call_site_tier != Tier::Cold
                && !caller.meta.cold
                && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
            if !(callee.meta.always_inline
                || mixer
                || is_small_drop_glue
                || is_sole_call_in_cycle
                || replaces_its_call)
            {
                // Keep tiny non-loop `<&T as Debug/Display>::fmt` forwarding thunks small
                // instead of duplicating large formatters into every reference-impl wrapper.
                let fmt_thunk_limit = if call_site_tier == Tier::Default { 24 } else { 12 };
                if call_site_tier != Tier::Hot
                    && caller_non_cold_insts <= fmt_thunk_limit
                    && callee_inst_count > 80
                    && !summary.is_drop_glue
                    && is_fmt_debug_display_name(&callee.name)
                {
                    continue;
                }
                let caller_site_count = total_callers.get(&callee_id).copied().unwrap_or(0);
                let mut threshold =
                    cfg.target
                        .inline_threshold(cfg.level, call_site_tier, cfg.max_inline_budget);
                if threshold == 0 {
                    continue;
                }
                let (non_cold_insts, cold_insts, non_cold_calls) =
                    if let Some(cached) = summary.cost_counts {
                        cached
                    } else {
                        let counts = if crate::optimize_for_size(cfg.level) {
                            (callee_inst_count, 0, u32::from(summary.has_calls))
                        } else {
                            let discount_cold =
                                matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
                            let callee_tiers = if discount_cold {
                                Some(
                                    analyses
                                        .func_cache(callee_id)
                                        .cold_tiers(callee, Some(module))
                                        .tiers
                                        .as_slice(),
                                )
                            } else {
                                None
                            };
                            count_cost_insts(callee, discount_cold, callee_tiers)
                        };
                        if let Some(entry) = callee_summaries.get_mut(&callee_id) {
                            entry.cost_counts = Some(counts);
                        }
                        counts
                    };
                let has_non_cold_calls = non_cold_calls > 0;
                accepted_callee_non_cold = Some(non_cold_insts);
                let is_cold_heavy = cold_insts > non_cold_insts;
                let is_single_caller_internal = caller_site_count == 1
                    && !is_same_scc
                    && !summary.is_drop_glue
                    && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private);
                // Disallow huge recursive-caller bonuses on looping, call+switch, or >200-inst
                // callees (e.g. `BTreeMap` serialization inside `Value::serialize`), and keep
                // large non-hint looping callees (e.g. `Board::check_info`) out of tiny
                // forwarding/lazy-init wrappers called by recursive functions so the wrapper
                // itself stays tiny and inlines cleanly without injecting an inner loop into
                // the recursive caller's hot loop.
                let caller_is_rec_wrapper = !caller_is_recursive
                    && caller_called_by_recursive
                    && caller_non_cold_insts <= 48
                    && (caller.meta.inline_hint
                        || total_callers.get(&caller_id).copied().unwrap_or(0) == 1);
                let is_small_fp_leaf_body = summary.has_fp_ops
                    && call_site_tier != Tier::Cold
                    && !caller.meta.cold
                    && !is_same_scc
                    && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                    && !summary.is_drop_glue
                    && !summary.has_calls
                    && !summary.has_invoke_or_dealloc
                    && non_cold_insts + cold_insts <= SMALL_FP_LEAF_COST_INSTS;
                let need_callee_loop = caller_is_recursive || is_single_caller_sret_leaf_early
                    || is_small_fp_leaf_body
                    || (caller_is_rec_wrapper
                        && !callee.meta.inline_hint
                        && callee_inst_count > 100)
                    || (cfg.level == OptLevel::Aggressive
                        && ((matches!(call_site_tier, Tier::Hot | Tier::Default)
                            && !callee.meta.inline_hint
                            && caller_site_count >= 2
                            && callee_inst_count > 100)
                            || (call_site_tier == Tier::Hot
                                && non_cold_calls >= 6
                                && callee_inst_count > 750)
                            || (call_site_tier != Tier::Hot
                                && caller.sig.sret_index() == Some(0)
                                && caller_non_cold_insts <= 100
                                && callee_inst_count > 120)
                            || (callee.sig.sret_index() == Some(0) && callee_inst_count <= 560)
                            || (summary.has_fp_ops && callee_inst_count > 100)
                            || (non_cold_calls <= 2 && non_cold_insts <= 145 && callee_inst_count <= 320)));
                let callee_loop_count: u16 = if need_callee_loop {
                    if let Some(c) = summary.loop_count {
                        c
                    } else {
                        let c = analyses
                            .func_cache(callee_id)
                            .loop_forest(callee)
                            .loops
                            .len()
                            .min(u16::MAX as usize) as u16;
                        if let Some(entry) = callee_summaries.get_mut(&callee_id) {
                            entry.loop_count = Some(c);
                        }
                        c
                    }
                } else { 0 };
                let callee_has_loop = callee_loop_count > 0;
                let is_small_fp_leaf = is_small_fp_leaf_body && !callee_has_loop;
                let is_sret_fwd_wrapper = cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Default && !caller_is_cold && !caller_is_recursive && !is_same_scc && !recursive_funcs.contains(&callee_id) && !summary.is_drop_glue && !summary.has_itanium_eh && !summary.has_seh && caller.sig.sret_index() == Some(0) && callee.sig.sret_index() == Some(0) && caller_non_cold_insts <= 80 && non_cold_calls <= 3 && caller_site_count <= 128 && non_cold_insts <= 260 && callee_inst_count <= 720 && call_arg_operands(caller, &call_inst).first().copied() == caller.params.first().map(|v| v.raw());
                if cfg.level == OptLevel::Aggressive && ((!caller_is_cold && call_site_tier != Tier::Hot && caller.sig.sret_index() == Some(0) && caller_non_cold_insts <= 100 && !is_sret_fwd_wrapper && (total_callers.get(&caller_id).copied().unwrap_or(0) >= 2 || !matches!(caller.meta.linkage, Linkage::Internal | Linkage::Private)) && callee_has_loop && callee_inst_count > 260 && non_cold_insts > 130) || (!caller_is_recursive && !is_sret_fwd_wrapper && callee_has_loop && summary.has_fp_ops && super::inline_live::func_has_fp_arith(callee) && callee_inst_count > 100 && !*caller_has_fp_cache.get_or_insert_with(|| super::inline_live::func_has_fp(caller))) || (!caller_is_cold && !summary.is_drop_glue && callee.sig.sret_index() == Some(0) && callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155 && caller_non_cold_insts > if callee_loop_count >= 2 { 40 } else { 120 })) { continue; }
                let is_sret_const_helper = cfg.level == OptLevel::Aggressive && matches!(call_site_tier, Tier::Hot | Tier::Default) && !caller_is_cold && !is_same_scc && !recursive_funcs.contains(&callee_id) && !summary.has_fp_ops && ((!callee_has_loop && (non_cold_calls <= 1 || (call_site_tier == Tier::Hot && (caller_is_recursive || *caller_has_fp_cache.get_or_insert_with(|| super::inline_live::func_has_fp(caller)))))) || (call_site_tier == Tier::Hot && callee_has_loop && non_cold_calls <= 2 && callee_stack_bytes <= 96)) && !summary.is_drop_glue && !summary.has_itanium_eh && !summary.has_seh && (call_site_tier == Tier::Hot || (!summary.has_invoke_or_dealloc && !is_cold_heavy)) && (matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) || (call_site_tier == Tier::Hot && callee.meta.linkage == Linkage::AvailableExternally)) && callee.sig.sret_index() == Some(0) && has_local_slot_arg && non_cold_insts <= if call_site_tier == Tier::Hot { 130 } else { 80 } && callee_inst_count <= if call_site_tier == Tier::Hot { 380 } else { 165 } && callee_stack_bytes <= 128 && caller_non_cold_insts <= if callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155 { 500 } else if call_site_tier == Tier::Hot { 2600 } else { 900 } && call_arg_operands(caller, &call_inst).get(1..).is_some_and(|args| args.iter().any(|&a| const_int_of(caller, ValueId::new(a)).is_some()));
                let is_hot_sret_cold_leaf = cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !is_same_scc && !recursive_funcs.contains(&callee_id) && !has_non_cold_calls && !summary.has_fp_ops && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && callee.sig.sret_index() == Some(0) && has_local_slot_arg && same_caller_sites <= 2 && (caller_site_count <= 4 || (non_cold_insts <= 115 && callee_inst_count <= 280)) && callee_stack_bytes <= 256 && non_cold_insts <= 185 && callee_inst_count <= 560 && !(callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155) && caller_non_cold_insts <= if callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155 { 500 } else if non_cold_insts <= 115 && callee_inst_count <= 280 { 6000 } else { 3500 };
                let is_small_rec_leaf_loop = (caller_is_recursive && callee_has_loop && is_hot_sret_cold_leaf) || (caller_is_recursive && callee_has_loop && matches!(call_site_tier, Tier::Hot | Tier::Default) && !caller_is_cold && !is_same_scc && !recursive_funcs.contains(&callee_id) && !summary.has_fp_ops && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && !is_cold_heavy && callee_stack_bytes <= 128 && ((!has_non_cold_calls && non_cold_insts <= 145 && callee_inst_count <= 320 && caller_site_count <= 256) || (call_site_tier == Tier::Hot && non_cold_calls <= 1 && non_cold_insts <= 95 && callee_inst_count <= 200 && caller_site_count <= 8) || (non_cold_calls <= 2 && non_cold_insts <= 60 && callee_inst_count <= 95 && callee_stack_bytes <= 64 && caller_non_cold_insts <= 450)));
                let is_small_rec_single_helper = cfg.level == OptLevel::Aggressive && caller_is_recursive && callee_has_loop && call_site_tier == Tier::Default && !caller_is_cold && !is_same_scc && !recursive_funcs.contains(&callee_id) && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && !is_cold_heavy && summary.has_fp_ops && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && caller_site_count <= 2 && callee_stack_bytes <= 128 && summary.cold_panic_blocks <= 2 && non_cold_calls <= 2 && non_cold_insts <= 380 && callee_inst_count <= 560 && (150..=950).contains(&caller_non_cold_insts);
                let is_sole_call_in_loop = call_site_tier == Tier::Hot && is_single_caller_internal && callee_stack_bytes <= MAX_SOLE_CALL_STACK_BYTES;
                if (caller_is_recursive || caller_is_rec_wrapper) && callee_has_loop && !callee.meta.inline_hint && callee_inst_count > 100 && !is_sole_call_in_loop && !is_small_rec_leaf_loop && !is_small_rec_single_helper && !is_sret_const_helper && !is_sret_fwd_wrapper {
                    continue;
                }
                let is_rec_hint_helper = (caller_is_recursive && !is_same_scc && !recursive_funcs.contains(&callee_id) && !caller_is_cold && call_site_tier != Tier::Cold && !summary.is_drop_glue && !is_cold_heavy && callee.meta.inline_hint && caller_site_count <= 3 && non_cold_insts <= 320 && callee_inst_count <= 580 && !(callee_has_loop && callee_inst_count > 160)) || is_small_rec_single_helper;
                let is_small_non_fp_default_helper = is_small_non_fp_default_early && non_cold_insts <= 95;
                if caller_is_self_recursive && call_site_tier != Tier::Hot && callee_inst_count >= 80 && has_non_cold_calls && !is_rec_hint_helper && !is_small_rec_leaf_loop && !is_sret_const_helper {
                    continue;
                }
                let callee_is_rec_safe = is_small_rec_leaf_loop || !(caller_is_recursive && (callee_has_loop || (summary.has_calls && summary.has_switch) || (has_non_cold_calls && summary.has_fp_ops) || callee_inst_count > 200));
                // Keep multi-caller or fmt/cold large jump tables out of `fmt`/cold callers
                // (e.g. `ErrorCode::fmt` -> `Error::fmt`) without blocking single-caller
                // non-fmt `Internal` helpers that disappear completely after inlining.
                let is_fmt_or_cold_caller =
                    caller_is_cold || is_fmt_debug_display_name(&caller.name);
                let is_single_caller_large_switch = caller_site_count == 1
                    && call_site_tier != Tier::Hot
                    && !is_rec_hint_helper
                    && summary.has_switch
                    && is_fmt_or_cold_caller
                    && summary.max_switch_cases >= 6;
                if is_fmt_or_cold_caller && is_single_caller_large_switch {
                    continue;
                }
                // Stop duplicating multi-caller / externally-retained panic-dense generic bodies
                // (e.g. `Visitor::visit_map` / `Compound` helpers) into callers like
                // `Vec<T>::deserialize` / `serialize_entry`, and stop duplicating >100-inst
                // call+panic-heavy callees into callers that are already large (>500 non-cold).
                // Never block `is_single_caller_internal` callees (which vanish on inlining, so
                // outlining them adds prologue/epilogue/unwind bloat instead of saving size).
                let is_multi_call_bloat_callee = !is_single_caller_internal
                    && non_cold_calls >= 2
                    && callee_inst_count > 220
                    && (is_cold_heavy || summary.cold_panic_blocks >= 2);
                let caller_is_already_large = caller_non_cold_insts > 500;
                let is_large_caller_call_panic_bloat = caller_is_already_large
                    && !is_single_caller_internal
                    && callee_inst_count > 100
                    && summary.has_calls
                    && (is_cold_heavy || summary.cold_panic_blocks >= 2)
                    && !is_hot_small_drop_glue
                    && !is_rec_hint_helper;
                if is_large_caller_call_panic_bloat && call_site_tier != Tier::Hot {
                    continue;
                }
                // Single-caller hot helpers without FP ops (e.g. `Board::gives_check`,
                // `get_or_insert_with`) and dual-caller non-recursive cold-call-only hot helpers
                // (`attacks::piece`) inline cleanly without inflating recursive FP CSR saves
                // (keeping float+libm `Pruning::reduction` out-of-line) and without pulling
                // looping callees into recursive callers.
                let is_huge_cold_panic_single_caller = !(call_site_tier == Tier::Hot && !caller_is_recursive && is_single_caller_internal && callee.sig.sret_index() == Some(0) && has_local_slot_arg && caller_non_cold_insts <= 850 && non_cold_insts <= 1800 && callee_inst_count <= 4000) && ((callee_inst_count > 280 && has_non_cold_calls && summary.cold_panic_blocks >= 3 && is_cold_heavy) || (call_site_tier == Tier::Hot && non_cold_calls >= 6 && callee_inst_count > 750 && callee_has_loop && (caller_non_cold_insts > 200 || callee_inst_count > 1050 || non_cold_insts > 600)));
                let is_single_caller_hot_internal = is_single_caller_hot_candidate
                    && !is_huge_cold_panic_single_caller
                    && !is_multi_call_bloat_callee
                    && !is_large_caller_call_panic_bloat
                    && (!has_non_cold_calls || (caller_site_count == 1 && !summary.has_fp_ops))
                    && (!caller_is_recursive || !callee_has_loop || is_small_rec_leaf_loop);
                if used_single_hot_followup
                    && !is_single_caller_hot_internal
                    && !is_small_non_fp_default_helper
                {
                    continue;
                }
                let allow_single_caller_internal_bonus = !caller_is_cold
                    && (!caller_is_recursive
                        || is_single_caller_hot_internal
                        || is_single_caller_sret_leaf_early
                        || (!is_same_scc
                            && !summary.is_drop_glue
                            && callee_is_rec_safe
                            && non_cold_insts <= 160
                            && callee_inst_count <= 320));
                let is_single_caller_hot_large_ptr = is_single_caller_hot_large_ptr_early
                    && !is_huge_cold_panic_single_caller
                    && !is_multi_call_bloat_callee
                    && !is_large_caller_call_panic_bloat
                    && non_cold_insts <= 900;
                let is_single_caller_sret_leaf = is_single_caller_sret_leaf_early && !has_non_cold_calls && !callee_has_loop && non_cold_insts <= 900;
                let single_caller_internal_ok = if call_site_tier == Tier::Hot {
                    is_single_caller_sret_leaf
                        || (non_cold_insts <= if is_single_caller_hot_sret_tiny { 1200 } else { 750 } && callee_inst_count <= if is_single_caller_hot_sret_tiny { 1800 } else { 1100 })
                        || is_single_caller_hot_large_ptr
                } else {
                    call_site_tier == Tier::Default && inline_alias::single_caller_default_ok(non_cold_insts, callee_inst_count, caller_non_cold_insts, summary.has_fp_ops, summary.is_drop_glue, is_cold_heavy)
                };
                let is_tiny_cold_call_leaf = cfg.level == OptLevel::Aggressive
                    && (call_site_tier == Tier::Hot
                        || (call_site_tier == Tier::Default && caller_site_count == 1))
                    && !caller_is_cold
                    && !has_non_cold_calls
                    && !summary.is_drop_glue
                    && !summary.has_invoke_or_dealloc
                    && non_cold_insts <= 50
                    && callee_inst_count <= 130;
                let is_dual_caller_cold_call_leaf = cfg.level == OptLevel::Aggressive
                    && (call_site_tier == Tier::Hot
                        || (call_site_tier == Tier::Default && caller_site_count == 1))
                    && !caller_is_cold
                    && summary.has_calls
                    && !has_non_cold_calls
                    && !summary.is_drop_glue
                    && !summary.has_invoke_or_dealloc
                    && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                    && caller_site_count <= 2
                    && !(caller_site_count == 2
                        && !callee.meta.inline_hint
                        && callee_inst_count > 100
                        && callee_has_loop)
                    && non_cold_insts <= 210
                    && callee_inst_count <= 360
                    && (!caller_is_recursive || callee_is_rec_safe);
                let is_single_caller_internal_eligible = cfg.level == OptLevel::Aggressive
                    && is_single_caller_internal
                    && !is_huge_cold_panic_single_caller
                    && !is_single_caller_large_switch
                    && !is_multi_call_bloat_callee
                    && !is_large_caller_call_panic_bloat
                    && allow_single_caller_internal_bonus
                    && single_caller_internal_ok;
                // A local indirect result plus constant inputs exposes the initialized
                // fields to scalar replacement and folds the constructor's branches.
                let constant_constructor = cfg.level == OptLevel::Aggressive
                    && call_site_tier != Tier::Cold
                    && callee.meta.inline_hint
                    && !is_same_scc
                    && !caller_is_recursive
                    && !summary.is_drop_glue
                    && callee_inst_count <= 200
                    && caller_site_count <= 4
                    && callee.sig.sret_index() == Some(0)
                    && call_arg_operands(caller, &call_inst)
                        .split_first()
                        .is_some_and(|(&dst, args)| {
                            args.len() >= 2
                                && crate::analysis::ptr_base_slot(caller, ValueId::new(dst))
                                    .is_some()
                                && args
                                    .iter()
                                    .all(|&a| const_int_of(caller, ValueId::new(a)).is_some())
                        });

                // Caller total-size cap (gated on `caller_non_cold_insts`, ignoring cold error
                // blocks such as serde's `duplicate_field`/`missing_field`):
                // - `420` on general `Tier::Default` sites across cumulative pipeline rounds
                //   (only tiny `<= 16`-inst non-call/non-dealloc wrappers may exceed `420`).
                // - `1200` on `Tier::Hot`, eligible single-caller internal helpers (including
                //   single-caller `<= 450` non-cold verification helpers in `<= 900`-non-cold
                //   callers), and `is_rec_hint_helper` (`Number::serialize` into `Value::serialize`).
                let callee_is_fp = summary.has_fp_ops || callee.sig.params.iter().any(|&t| matches!(t, TypeId::F32 | TypeId::F64));
                let is_hot_fp_parser_helper = cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !caller_is_recursive && !is_same_scc && callee_is_fp && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && !is_cold_heavy && has_local_slot_arg && caller_site_count <= 2 && non_cold_insts <= 240 && callee_inst_count <= 360 && caller_non_cold_insts <= 900 && *caller_has_fp_cache.get_or_insert_with(|| super::inline_live::func_has_fp(caller));
                let is_sole_dual_sret = feature_followup::is_sole_caller_dual_sret_leaf(
                    cfg.level, call_site_tier, caller_is_cold, callee.meta.cold, caller_is_recursive,
                    is_same_scc, recursive_funcs.contains(&callee_id), callee, summary.has_calls,
                    summary.has_invoke_or_dealloc, summary.is_drop_glue, summary.has_itanium_eh || summary.has_seh,
                    has_local_slot_arg, caller_site_count, same_caller_sites, inlined_callees.contains(&callee_id),
                    non_cold_insts, callee_inst_count, caller_non_cold_insts,
                );
                let is_pure_simd_leaf = feature_followup::is_small_pure_simd_leaf(
                    cfg.level, call_site_tier, caller_is_cold, callee.meta.cold, is_same_scc,
                    callee, summary.has_calls, summary.has_invoke_or_dealloc, summary.is_drop_glue,
                    summary.has_itanium_eh || summary.has_seh, callee_has_loop, caller_site_count,
                    callee_inst_count,
                );
                let total_insts_cap = if is_single_caller_hot_large_ptr {
                    2400
                } else if call_site_tier == Tier::Hot
                    || constant_constructor
                    || is_dual_caller_cold_call_leaf
                    || is_small_non_fp_default_helper
                    || is_single_caller_internal_eligible
                    || is_sret_const_helper || is_sole_dual_sret || is_pure_simd_leaf
                    || ((is_rec_hint_helper || is_small_rec_leaf_loop) && caller_non_cold_insts <= 1400)
                {
                    MAX_CALLER_TOTAL_INSTS_OPT
                } else {
                    MAX_CALLER_TOTAL_INSTS_DEFAULT
                };
                let is_inline_fast_path_helper = cfg.level == OptLevel::Aggressive
                    && call_site_tier != Tier::Cold
                    && !caller_is_cold
                    && !caller_is_recursive
                    && !is_same_scc
                    && !recursive_funcs.contains(&callee_id)
                    && !summary.is_drop_glue
                    && callee.meta.inline_hint
                    && summary.has_calls
                    && !has_non_cold_calls
                    && cold_insts > 0
                    && !callee_has_loop
                    && non_cold_insts <= 32
                    && callee_inst_count <= 110
                    && caller_non_cold_insts <= 1400;
                let is_fast_path_drop_glue = cfg.level == OptLevel::Aggressive
                    && call_site_tier != Tier::Cold
                    && !caller_is_cold
                    && !caller_is_recursive
                    && !is_same_scc
                    && summary.is_drop_glue
                    && !has_non_cold_calls
                    && !callee_has_loop
                    && non_cold_insts <= 24
                    && callee_inst_count <= 64
                    && caller_non_cold_insts <= 1200;
                let is_guarded_local_drop = cfg.level == OptLevel::Aggressive
                    && call_site_tier != Tier::Cold
                    && !caller_is_cold
                    && !caller_is_recursive
                    && !is_same_scc
                    && summary.is_drop_glue
                    && has_local_slot_arg
                    && !callee_has_loop
                    && callee_inst_count <= 40
                    && caller_non_cold_insts <= 1200
                    && (inline_eh::entry_has_early_ret(callee)
                        || (callee_inst_count <= 36
                            && non_cold_calls <= 1
                            && !summary.has_itanium_eh
                            && !summary.has_seh
                            && callee.sig.params.len() == 1));
                let is_guarded_dealloc_drop = inline_alias::is_small_guarded_dealloc_drop(
                    matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive),
                    call_site_tier, caller_is_cold, caller_is_recursive, is_same_scc,
                    summary.is_drop_glue, summary.has_invoke_or_dealloc, summary.has_switch,
                    summary.has_itanium_eh || summary.has_seh, callee_has_loop,
                    inline_eh::entry_has_early_ret(callee), non_cold_calls, callee_inst_count,
                    caller_non_cold_insts,
                );
                let is_small_default_helper = call_site_tier == Tier::Default
                    && (callee_inst_count <= if caller_site_count <= 1 { 60 } else { 32 }
                        || is_tiny_cold_call_leaf
                        || is_inline_fast_path_helper
                        || is_fast_path_drop_glue
                        || is_guarded_local_drop
                        || is_guarded_dealloc_drop)
                    && (!summary.is_drop_glue || is_fast_path_drop_glue || is_guarded_local_drop || is_guarded_dealloc_drop)
                    && caller_non_cold_insts + non_cold_insts <= if is_inline_fast_path_helper || is_fast_path_drop_glue || is_guarded_local_drop { 1400 } else { 900 };
                let is_hot_leaf_or_alloc_ctor = inline_alias::is_hot_leaf_or_alloc_ctor(
                    callee, cfg.level == OptLevel::Aggressive, call_site_tier, caller_is_cold,
                    caller_is_recursive, is_same_scc, callee.meta.inline_hint, summary.is_drop_glue, summary.has_calls,
                    summary.has_fp_ops, summary.has_invoke_or_dealloc,
                    summary.has_itanium_eh || summary.has_seh, callee_has_loop,
                    callee.sig.sret_index().is_some(), has_local_slot_arg, call_arg_operands(caller, &call_inst).get(1..).map_or(0, |a| a.iter().filter(|&&x| const_int_of(caller, ValueId::new(x)).is_some()).count().min(255) as u8),
                    non_cold_calls, non_cold_insts, callee_inst_count, caller_non_cold_insts,
                );
                let is_small_wrapper_hint = inline_alias::is_small_wrapper_hint_callee(cfg.level == OptLevel::Aggressive, call_site_tier, caller_is_cold, caller_is_recursive, is_same_scc, recursive_funcs.contains(&callee_id), callee.meta.inline_hint, matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private), summary.is_drop_glue, callee_has_loop, call_arg_operands(caller, &call_inst).iter().any(|&a| const_int_of(caller, ValueId::new(a)).is_some()), caller_site_count, non_cold_insts, callee_inst_count, caller_non_cold_insts);
                let exceeds_total_cap = if is_tiny_call_free_leaf
                    || is_hot_leaf_or_alloc_ctor || is_small_wrapper_hint
                    || is_single_caller_hot_internal || is_single_caller_sret_leaf
                    || is_small_non_fp_default_helper
                {
                    false
                } else if call_site_tier == Tier::Default
                    && total_insts_cap == MAX_CALLER_TOTAL_INSTS_DEFAULT
                {
                    !is_small_default_helper
                        && caller_non_cold_insts + non_cold_insts > MAX_CALLER_TOTAL_INSTS_DEFAULT
                } else {
                    (callee_inst_count > 60 || is_large_caller_call_panic_bloat)
                        && caller_non_cold_insts + non_cold_insts > total_insts_cap
                        && !(call_site_tier == Tier::Hot && (is_sret_const_helper || (!has_non_cold_calls
                            && ((same_caller_sites <= 2 && !(callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155 && caller_non_cold_insts > 500) && ((non_cold_insts <= 115 && callee_inst_count <= 280) || (non_cold_insts <= 120 && caller_site_count <= 6))) || is_hot_sret_cold_leaf || (summary.has_calls && !summary.is_drop_glue && !summary.has_itanium_eh && !summary.has_seh && (is_cold_heavy || ((summary.cold_panic_blocks == 0 && callee_inst_count <= 260) || (summary.cold_panic_blocks <= 8 && callee.sig.params.contains(&TypeId::PTR) && callee.sig.returns.contains(&TypeId::PTR) && callee_inst_count <= if caller_site_count <= 2 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) { 520 } else { 380 })) || (summary.has_invoke_or_dealloc && callee.sig.params.contains(&TypeId::PTR) && non_cold_insts <= 125 && callee_inst_count <= 380)) && ((caller_site_count <= 2 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && non_cold_insts <= 230 && callee_inst_count <= 520 && caller_non_cold_insts <= 3600) || (non_cold_insts <= 135 && callee_inst_count <= 380 && (caller_site_count <= 8 || (same_caller_sites <= 2 && non_cold_insts <= 90 && callee_inst_count <= 260)) && caller_non_cold_insts <= 2600))) || (callee_has_loop && !summary.has_fp_ops && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && !is_cold_heavy && non_cold_insts <= 115 && callee_inst_count <= 195 && caller_non_cold_insts <= 2600 && super::inline_live::has_rodata_const_slice_arg(caller, call_arg_operands(caller, &call_inst)))))))
                };
                if matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                    && exceeds_total_cap
                {
                    continue;
                }
                // Never inline non-tiny call- or dealloc-containing `drop_glue` / `Drop::drop`
                // into non-tiny callers (unless `always_inline` on a non-cold site, handled above).
                // On `Tier::Hot` loop sites under `-O2`/`-O3`, allow small (`<= 50`-inst) drop
                // glue ONLY when `has_invoke_or_dealloc` is true so `HeapOptPass` can observe
                // `__rust_dealloc` and promote/hoist temporary loop-local `Vec`/`VecDeque`
                // allocations out of the loop without bloating non-dealloc `Drop::drop` wrappers.
                // Elsewhere keep call/dealloc-containing `drop_glue` capped at `<= 16` insts.
                let drop_glue_inst_limit = if call_site_tier == Tier::Hot
                    && summary.has_invoke_or_dealloc
                    && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                {
                    50
                } else {
                    16
                };
                let block_drop_glue_calls = summary.is_drop_glue
                    && !is_fast_path_drop_glue
                    && !is_guarded_local_drop
                    && !is_guarded_dealloc_drop
                    && (summary.has_calls || summary.has_invoke_or_dealloc)
                    && callee_inst_count > drop_glue_inst_limit;
                if block_drop_glue_calls && (caller_live_insts > 40 || (is_drop_glue_name(&caller.name) && summary.has_switch && callee_inst_count > 30)) {
                    continue;
                }
                let is_hot_small_cold_call_leaf = call_site_tier == Tier::Hot
                    && !has_non_cold_calls
                    && !summary.is_drop_glue
                    && !summary.has_invoke_or_dealloc
                    && ((non_cold_insts <= 80 && caller_site_count <= 4 && callee_inst_count <= 450)
                        || (non_cold_insts <= 35 && callee_inst_count <= 140));
                let is_huge_cold_panic_hot_callee = callee_inst_count > 260
                    && is_cold_heavy
                    && summary.cold_panic_blocks >= 4
                    && has_non_cold_calls;
                let is_compact_hot_no_call_helper = is_hot_sret_cold_leaf || (cfg.level == OptLevel::Aggressive && !caller_is_cold && !caller_is_recursive && !is_same_scc && !has_non_cold_calls && !summary.has_fp_ops && !summary.is_drop_glue && ((call_site_tier == Tier::Hot && !summary.has_itanium_eh && !summary.has_seh && callee.sig.sret_index().is_none() && summary.has_calls && (is_cold_heavy || ((summary.cold_panic_blocks == 0 && callee_inst_count <= 260) || (summary.cold_panic_blocks <= 8 && callee.sig.params.contains(&TypeId::PTR) && callee.sig.returns.contains(&TypeId::PTR) && callee_inst_count <= if caller_site_count <= 2 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) { 520 } else { 380 })) || (summary.has_invoke_or_dealloc && callee.sig.params.contains(&TypeId::PTR) && non_cold_insts <= 125 && callee_inst_count <= 380)) && ((caller_site_count <= 2 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && non_cold_insts <= 230 && callee_inst_count <= 520 && caller_non_cold_insts <= 3600) || ((caller_site_count <= 8 || (same_caller_sites <= 2 && non_cold_insts <= 90 && callee_inst_count <= 260)) && non_cold_insts <= 135 && callee_inst_count <= 380 && caller_non_cold_insts <= 2600))) || (!summary.has_invoke_or_dealloc && summary.cold_panic_blocks <= 8 && ((call_site_tier == Tier::Hot && callee.sig.sret_index().is_none() && ((callee_inst_count <= 260 && caller_non_cold_insts <= 1600 && (non_cold_insts <= 75 || (summary.has_calls && caller_site_count >= 3 && non_cold_insts <= 92))) || (callee_inst_count <= 160 && non_cold_insts <= 60 && caller_non_cold_insts <= 1500))) || ((call_site_tier == Tier::Hot || (call_site_tier == Tier::Default && summary.has_calls)) && callee.sig.sret_index() == Some(0) && has_local_slot_arg && same_caller_sites <= 2 && !(callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155) && (caller_site_count <= 6 || (non_cold_insts <= 115 && callee_inst_count <= 280)) && callee_inst_count <= 320 && non_cold_insts <= 115 && caller_non_cold_insts <= if callee_has_loop && summary.has_calls && (caller_site_count >= 4 || callee.meta.linkage == Linkage::AvailableExternally) && callee_inst_count > 155 { 500 } else if call_site_tier == Tier::Hot { 1500 } else { 450 })))));
                let is_rodata_const_slice_loop = cfg.level == OptLevel::Aggressive && matches!(call_site_tier, Tier::Hot | Tier::Default) && !caller_is_cold && !caller_is_recursive && !is_same_scc && !has_non_cold_calls && !summary.has_fp_ops && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && !is_cold_heavy && callee_has_loop && ((non_cold_insts <= 115 && callee_inst_count <= 195 && caller_non_cold_insts <= if call_site_tier == Tier::Hot { 2600 } else { 1400 } && super::inline_live::has_rodata_const_slice_arg(caller, call_arg_operands(caller, &call_inst))) || (call_site_tier == Tier::Default && summary.has_calls && caller_site_count >= 3 && non_cold_insts <= 115 && callee_inst_count <= 195 && caller_non_cold_insts <= 185));
                // Penalize switch/jump-table and panic-dense callees (preserving `#[inline]`
                // helpers at `Tier::Hot` so hot-loop parsers such as serde's `parse_str`
                // do not lose cold-error discounting, except huge cold-heavy panic-dense
                // helpers with non-cold calls such as `deserialize_struct` / `serialize_entry`).
                let is_small_leaf_switch = cfg.level == OptLevel::Aggressive
                    && call_site_tier != Tier::Cold
                    && !caller_is_cold
                    && callee.meta.inline_hint
                    && summary.has_switch
                    && !summary.has_calls
                    && !callee_has_loop
                    && !summary.is_drop_glue
                    && non_cold_insts <= 64
                    && callee_inst_count <= 96;
                let is_large_switch_callee = (caller_site_count >= 2
                    && call_site_tier != Tier::Hot
                    && !is_rec_hint_helper
                    && !is_small_rec_leaf_loop
                    && !is_rodata_const_slice_loop
                    && !is_sret_const_helper && !is_sret_fwd_wrapper
                    && !is_small_leaf_switch
                    && !((is_tiny_call_free_leaf && !callee_has_loop) || is_small_fp_leaf)
                    && (summary.max_switch_cases >= 6
                        || (summary.has_switch && callee_inst_count > 120)))
                    || is_single_caller_large_switch;
                let is_panic_dense_callee = !(is_rec_hint_helper
                    || is_small_rec_leaf_loop
                    || is_compact_hot_no_call_helper
                    || is_rodata_const_slice_loop
                    || is_hot_fp_parser_helper || is_sret_const_helper || is_sret_fwd_wrapper || is_hot_leaf_or_alloc_ctor || is_small_wrapper_hint
                    || is_dual_caller_cold_call_leaf
                    || (call_site_tier == Tier::Hot
                        && callee.meta.inline_hint
                        && !(is_huge_cold_panic_hot_callee || is_huge_cold_panic_single_caller))
                    || (call_site_tier == Tier::Hot
                        && !has_non_cold_calls
                        && !summary.is_drop_glue
                        && !summary.has_invoke_or_dealloc
                        && !callee_has_loop
                        && (caller_site_count <= 1
                            || (caller_site_count == 2
                                && non_cold_insts <= 95
                                && callee_inst_count <= 220)
                            || (non_cold_insts <= 80 && callee_inst_count <= 160))))
                    && non_cold_insts > 55
                    && ((caller_site_count >= 2
                        && matches!(call_site_tier, Tier::Default | Tier::Hot)
                        && summary.cold_panic_blocks >= 3
                        && callee_inst_count > 100)
                        || (caller_site_count == 1
                            && call_site_tier != Tier::Hot
                            && !callee.meta.inline_hint
                            && summary.cold_panic_blocks >= 4
                            && callee_inst_count > 100)
                        || (caller_site_count == 1
                            && call_site_tier == Tier::Hot
                            && is_huge_cold_panic_single_caller));
                let is_bloat_callee = is_large_switch_callee || is_panic_dense_callee;
                let callee_is_nounwind = if invoke_targets.is_some()
                    && !is_bloat_callee
                    && !crate::optimize_for_size(cfg.level)
                {
                    let tainted = interposable_tainted
                        .get_or_insert_with(|| compute_interposable_unwind_taint(module));
                    if is_direct_leaf_nounwind(module, callee_id, tainted) {
                        true
                    } else {
                        analyses.set_extern_nounwind(cfg.extern_nounwind.clone());
                        if (any_inlined || changed) && analyses.effects_if_cached().is_none() {
                            analyses.invalidate_module(
                                PreservedAnalyses::EFFECTS
                                    .union(PreservedAnalyses::FUNC_CACHES_MANAGED),
                            );
                        }
                        let effects = analyses.effects(module);
                        is_callee_guaranteed_nounwind(module, callee_id, Some(effects), tainted)
                    }
                } else {
                    false
                };
                let is_compact_hot_helper = is_compact_hot_no_call_helper || is_sret_fwd_wrapper || (cfg.level == OptLevel::Aggressive && !caller_is_cold && !caller_is_recursive && !is_same_scc && !is_bloat_callee && !summary.is_drop_glue && !summary.has_fp_ops && !summary.has_invoke_or_dealloc && callee_has_loop && non_cold_calls <= 2 && non_cold_insts <= 95 && callee_inst_count <= 240 && ((call_site_tier == Tier::Hot && caller_site_count <= 3 && (summary.cold_panic_blocks == 0 || (!has_non_cold_calls && summary.cold_panic_blocks <= 3 && callee_inst_count <= 220)) && caller_non_cold_insts <= 1600) || (call_site_tier == Tier::Default && caller_site_count <= 2 && !is_cold_heavy && (70..=360).contains(&caller_non_cold_insts))));
                let is_hot_const_len_leaf_loop = is_rodata_const_slice_loop || (cfg.level == OptLevel::Aggressive && call_site_tier == Tier::Hot && !caller_is_cold && !caller_is_recursive && !is_same_scc && !is_bloat_callee && !has_non_cold_calls && !summary.has_fp_ops && !summary.is_drop_glue && !summary.has_invoke_or_dealloc && callee_has_loop && caller_site_count <= 4 && non_cold_insts <= 145 && callee_inst_count <= 320 && caller_non_cold_insts <= 800 && call_arg_operands(caller, &call_inst).iter().any(|&raw_arg| const_int_of(caller, ValueId::new(raw_arg)).is_some_and(|(c, _)| (1..=32).contains(&c))));
                let is_hot_3caller_leaf = is_hot_3caller_leaf_early && !is_bloat_callee;
                let allow_rec_hint_discount = cfg.level == OptLevel::Aggressive
                    && (is_rec_hint_helper || is_small_rec_leaf_loop || is_compact_hot_helper || is_hot_const_len_leaf_loop || is_sret_const_helper || is_hot_fp_parser_helper || is_inline_fast_path_helper || is_fast_path_drop_glue || is_hot_leaf_or_alloc_ctor || is_small_wrapper_hint);
                let no_cold_discount = is_bloat_callee
                    || crate::optimize_for_size(cfg.level)
                    || (invoke_targets.is_some() && !callee_is_nounwind && !allow_rec_hint_discount)
                    || (call_site_tier == Tier::Hot
                        && (is_huge_cold_panic_hot_callee || is_huge_cold_panic_single_caller)
                        && !(is_single_caller_internal && callee_inst_count <= 280))
                    || (!allow_rec_hint_discount
                        && !is_tiny_cold_call_leaf
                        && ((callee_inst_count > 200 && call_site_tier != Tier::Hot)
                            || (caller_site_count >= 2
                                && call_site_tier == Tier::Default
                                && (callee_inst_count > 48
                                    || (!callee.meta.inline_hint && cold_insts > non_cold_insts)))
                            || (caller_site_count >= 3
                                && cold_insts > non_cold_insts
                                && callee_inst_count > 60
                                && !is_hot_small_cold_call_leaf)
                            || (caller_site_count >= 3
                                && callee_inst_count > 120
                                && call_site_tier != Tier::Hot)));
                let cost_insts = if no_cold_discount {
                    non_cold_insts + cold_insts
                } else {
                    non_cold_insts + (cold_insts / 4)
                } as u32;
                let allow_aggressive_bonus =
                    !caller_is_cold && (!caller_is_recursive || non_cold_insts <= 60);
                let is_default_slot_leaf_hint = cfg.level == OptLevel::Aggressive
                    && call_site_tier == Tier::Default && !caller_is_cold && !caller_is_recursive
                    && !summary.is_drop_glue && !summary.has_calls && !summary.has_invoke_or_dealloc
                    && !summary.has_fp_ops && callee.sig.sret_index().is_none()
                    && has_local_slot_arg && callee_inst_count <= 75
                    && caller_non_cold_insts <= 260 && caller_site_count <= 2;
                if unescapes_local_slot_leaf && call_site_tier == Tier::Cold {
                    threshold = threshold.max(120);
                } else if is_default_slot_leaf_hint {
                    threshold = threshold.max(1100);
                }
                let is_small_hint_pure_leaf = inline_alias::is_small_hint_pure_leaf(
                    callee, cfg.level == OptLevel::Aggressive, call_site_tier, caller_is_cold,
                    caller_is_recursive, is_same_scc, callee.meta.inline_hint,
                    summary.is_drop_glue, summary.has_calls, summary.has_fp_ops,
                    summary.has_invoke_or_dealloc, callee_has_loop, is_bloat_callee,
                    call_arg_operands(caller, &call_inst).iter().any(|&a| const_int_of(caller, ValueId::new(a)).is_some()),
                    callee_inst_count, caller_non_cold_insts,
                );
                if is_small_hint_pure_leaf { threshold = threshold.max(360); }
                if (is_hot_leaf_or_alloc_ctor || is_small_wrapper_hint) && !is_bloat_callee {
                    threshold = threshold.max(960);
                }
                if is_tiny_cold_call_leaf && !is_bloat_callee {
                    threshold = threshold.max(360);
                }
                if is_small_fp_leaf {
                    threshold = threshold.max(4 * SMALL_FP_LEAF_COST_INSTS as u32);
                }
                if (is_inline_fast_path_helper || is_small_leaf_switch) && !is_bloat_callee {
                    threshold = threshold.max(240);
                }
                if (is_fast_path_drop_glue && has_local_slot_arg) || is_guarded_local_drop {
                    threshold = threshold.max(180);
                }
                if is_single_caller_internal_eligible && !block_drop_glue_calls {
                    threshold = if is_single_caller_sret_leaf { threshold.max(11000) } else if is_single_caller_hot_sret_tiny { threshold.max(8500) } else if is_single_caller_hot_large_ptr { threshold.max(4900) } else { threshold.max(4400) };
                } else if (is_dual_caller_cold_call_leaf || is_small_non_fp_default_helper || is_sret_fwd_wrapper) && !is_bloat_callee {
                    threshold = threshold.max(1400);
                } else if cfg.level == OptLevel::Aggressive && allow_aggressive_bonus && callee_is_rec_safe && !is_bloat_callee && !is_multi_call_bloat_callee && !is_large_caller_call_panic_bloat && !is_huge_cold_panic_single_caller && !(call_site_tier == Tier::Hot && is_huge_cold_panic_hot_callee) && caller_site_count == 1 && matches!(callee.meta.linkage, Linkage::LinkOnceOdr | Linkage::WeakOdr) && ((call_site_tier == Tier::Hot && callee_inst_count <= 350) || (call_site_tier == Tier::Default && callee_inst_count <= 220)) {
                    threshold = threshold.max(if call_site_tier == Tier::Hot { 1000 } else { 450 });
                } else if cfg.level == OptLevel::Aggressive && (is_rec_hint_helper || is_small_rec_leaf_loop || is_hot_sret_cold_leaf) {
                    threshold = threshold.max(if is_hot_sret_cold_leaf { 1600 } else { 1200 });
                } else if is_compact_hot_helper || is_hot_const_len_leaf_loop || is_sret_const_helper {
                    threshold = threshold.max(if is_sret_fwd_wrapper { 1400 } else if is_compact_hot_no_call_helper || is_rodata_const_slice_loop { 1200 } else { 960 });
                } else if is_hot_fp_parser_helper { threshold = threshold.max(1600);
                } else if is_hot_3caller_leaf {
                    threshold = threshold.max(2200);
                } else if is_sole_dual_sret || is_pure_simd_leaf {
                    threshold = threshold.max(1400);
                } else if cfg.level == OptLevel::Aggressive
                    && allow_aggressive_bonus
                    && !is_bloat_callee
                    && matches!(call_site_tier, Tier::Hot | Tier::Default)
                    && ((!summary.has_calls
                        && !summary.is_drop_glue
                        && ((call_site_tier == Tier::Hot
                            && caller_site_count <= 2
                            && callee_inst_count <= 280)
                            || (call_site_tier == Tier::Default
                                && (caller_site_count == 1 || (caller_site_count == 2 && callee_is_fp))
                                && non_cold_insts <= 175
                                && callee_inst_count <= 240
                                && callee.meta.linkage != Linkage::AvailableExternally)))
                        || (call_site_tier == Tier::Hot
                            && caller_site_count <= 2
                            && non_cold_calls <= 1
                            && callee_is_fp
                            && !summary.is_drop_glue
                            && !summary.has_invoke_or_dealloc
                            && has_local_slot_arg
                            && callee_inst_count <= 320
                            && caller_non_cold_insts <= 900)
                        || (summary.has_calls
                            && !has_non_cold_calls
                            && !summary.is_drop_glue
                            && !summary.has_invoke_or_dealloc
                            && non_cold_insts <= 100
                            && ((call_site_tier == Tier::Hot
                                && caller_site_count <= 3
                                && ((callee_inst_count <= 220
                                    && (caller_site_count <= 2
                                        || (non_cold_insts <= 80 && callee_inst_count <= 160)))
                                    || (((caller_site_count <= 2 && callee_inst_count <= 260)
                                        || (non_cold_insts <= 80 && callee_inst_count <= 450))
                                        && call_arg_operands(caller, &call_inst)
                                            .iter()
                                            .any(|&raw_arg| {
                                                let v = ValueId::new(raw_arg);
                                                crate::analysis::ptr_base_slot(caller, v).is_some()
                                                    || const_int_of(caller, v).is_some()
                                            }))))
                                || (call_site_tier == Tier::Default
                                    && caller_site_count == 1
                                    && non_cold_insts <= 80
                                    && callee_inst_count <= 200
                                    && call_arg_operands(caller, &call_inst)
                                        .iter()
                                        .any(|&raw_arg| {
                                            let v = ValueId::new(raw_arg);
                                            crate::analysis::ptr_base_slot(caller, v).is_some()
                                                || const_int_of(caller, v).is_some()
                                        })))))
                {
                    // Single-caller `Tier::Default` (or single-/dual-caller `Tier::Hot`) pure
                    // leaf helper (e.g. `zmij::to_decimal<f64>`) OR small cold-call-only helper
                    // taking a local StackSlot or constant arg.
                    threshold = threshold.max(1400);
                }
                let allow_hint_bonus = !is_bloat_callee
                    && !(is_large_caller_call_panic_bloat
                        && (is_cold_heavy || callee_inst_count > 220))
                    && !(call_site_tier != Tier::Hot
                        && caller_site_count >= 3
                        && callee_inst_count > 80
                        && is_cold_heavy);
                let extra_hint_bonus: u32 =
                    if cfg.level == OptLevel::Aggressive && is_rec_hint_helper {
                        105
                    } else {
                        0
                    };
                let effective_hot_cost_insts = if !callee.meta.inline_hint
                    && !summary.is_drop_glue
                    && caller_site_count >= 4
                    && non_cold_calls >= 2
                {
                    cost_insts.saturating_add(non_cold_calls.saturating_mul(20))
                } else {
                    cost_insts
                };
                let penalty_insts = if callee.meta.inline_hint
                    && non_cold_insts <= 35
                    && callee_inst_count <= 115
                    && !recursive_funcs.contains(&callee_id)
                {
                    non_cold_insts as u32
                } else {
                    cost_insts
                };
                let apply_multi_caller_penalty = !is_tiny_cold_call_leaf && !is_pure_simd_leaf
                    && !((is_tiny_call_free_leaf && !callee_has_loop) || is_small_fp_leaf)
                    && !is_default_slot_leaf_hint
                    && !is_compact_hot_helper
                    && !is_small_rec_leaf_loop
                    && !is_hot_const_len_leaf_loop
                    && !is_sret_const_helper && !is_hot_fp_parser_helper
                    && !is_hot_3caller_leaf
                    && !is_inline_fast_path_helper
                    && !is_fast_path_drop_glue
                    && !is_guarded_local_drop
                    && !is_small_leaf_switch
                    && !is_small_hint_pure_leaf && !is_hot_leaf_or_alloc_ctor && !is_small_wrapper_hint
                    && ((caller_site_count >= 3
                        && penalty_insts > 80
                        && (is_cold_heavy || penalty_insts > 90))
                        || (call_site_tier == Tier::Hot
                            && !callee.meta.inline_hint
                            && !summary.is_drop_glue
                            && caller_site_count >= 3
                            && effective_hot_cost_insts > 70
                            && (caller_non_cold_insts >= 200 || caller_site_count >= 4))
                        || (call_site_tier == Tier::Default
                            && !is_rec_hint_helper
                            && ((caller_site_count >= 3 && penalty_insts > 45)
                                || (!callee.meta.inline_hint
                                    && caller_site_count >= 2
                                    && (penalty_insts > 35
                                        || (cost_insts >= 28 && non_cold_calls >= 2))))));
                let bloat_penalty: u32 = if is_bloat_callee { 240 } else { 0 };
                // Account for deferred expansion / call-clobber cost when a widely shared
                // non-hint routine still makes multiple non-cold calls (e.g. a shared query
                // helper calling two table-lookup routines). Without this penalty, it looks
                // artificially small before its own callees expand and gets duplicated across
                // every caller, inflating stack spills.
                let deferred_call_penalty: u32 = if !callee.meta.inline_hint
                    && !is_compact_hot_helper
                    && !is_sret_const_helper && !is_hot_fp_parser_helper && !is_hot_leaf_or_alloc_ctor
                    && !summary.is_drop_glue
                    && caller_site_count >= 4
                    && cost_insts >= 30
                    && non_cold_calls >= 2
                {
                    non_cold_calls.saturating_mul(120).min(300)
                } else {
                    0
                };
                // Cap repetitive non-hot non-hint inlining bloat in very large callers
                // (gated on `caller_non_cold_insts`, ignoring cold error blocks), and
                // discourage duplicating large multi-caller helpers into already-large
                // loop callers where extra live ranges induce heavy stack spilling.
                let giant_caller_penalty: u32 = if caller_non_cold_insts > 900
                    && call_site_tier == Tier::Default
                    && !is_single_caller_internal
                    && !is_rec_hint_helper
                    && !is_small_rec_leaf_loop
                    && !callee.meta.inline_hint
                    && callee_inst_count > 80
                {
                    let excess_caller = (caller_non_cold_insts - 900) as u32;
                    let excess_callee = (callee_inst_count - 80) as u32;
                    (excess_caller / 4)
                        .saturating_add(excess_callee.saturating_mul(2))
                        .min(600)
                } else if call_site_tier == Tier::Hot
                    && caller_non_cold_insts >= 220
                    && !is_single_caller_internal
                    && !is_rec_hint_helper
                    && !is_small_rec_leaf_loop
                    && !is_compact_hot_helper
                    && !is_hot_const_len_leaf_loop
                    && !is_sret_const_helper && !is_hot_fp_parser_helper
                    && !is_hot_3caller_leaf
                    && !callee.meta.inline_hint
                    && !summary.is_drop_glue
                    && caller_site_count >= 3
                    && effective_hot_cost_insts > 75
                {
                    let excess_caller = (caller_non_cold_insts - 220) as u32;
                    80u32.saturating_add(excess_caller / 4).min(240)
                } else {
                    0
                };
                let cost = compute_inline_cost(
                    caller,
                    callee,
                    &call_inst,
                    cost_insts,
                    caller_site_count,
                    cfg.level,
                    call_site_tier,
                    allow_hint_bonus,
                    extra_hint_bonus,
                    apply_multi_caller_penalty,
                )
                .saturating_add(bloat_penalty)
                .saturating_add(deferred_call_penalty)
                .saturating_add(giant_caller_penalty);
                if constant_constructor && !is_bloat_callee {
                    threshold = threshold.max(600);
                }
                if pgo_cold_allow {
                    threshold = threshold.max(cost);
                } else if let Some(sc) = pgo_site_count
                    && sc >= crate::passes::pgo_util::PGO_HOT_BLOCK_THRESHOLD
                    && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                {
                    let boost = if sc >= 10_000 {
                        450
                    } else if sc >= 1_000 {
                        300
                    } else {
                        150
                    };
                    threshold = threshold
                        .saturating_add(boost)
                        .min(cfg.max_inline_budget.max(950));
                }
                if cost > threshold {
                    continue;
                }
            }

            // For 2-return (pair) calls, verify all uses of call_result are `ExtractResult`.
            let pair_extracts = if callee.sig.returns.len() == 2 && call_inst.result.is_valid() {
                let Some(extracts) = collect_only_pair_extracts(caller, call_inst.result) else {
                    continue;
                };
                Some(extracts)
            } else {
                None
            };

            Some((
                callee_id,
                is_same_scc,
                caller_inlined_cap,
                used_tiny_followup,
                used_always_followup,
                used_small_helper_followup,
                used_single_hot_followup,
                call_bb,
                call_site_tier,
                callee_inst_count,
                accepted_callee_non_cold,
                summary.has_seh,
                (summary.has_itanium_eh, summary.has_fp_ops),
                pair_extracts,
                invoke_targets,
                caller_pad,
            ))
        };

        let Some((
            callee_id,
            is_same_scc,
            caller_inlined_cap,
            used_tiny_followup,
            used_always_followup,
            used_small_helper_followup,
            used_single_hot_followup,
            call_bb,
            call_site_tier,
            callee_inst_count,
            accepted_callee_non_cold,
            callee_has_seh,
            (callee_has_itanium_eh, callee_has_fp),
            pair_extracts,
            invoke_targets,
            caller_pad,
        )) = decision
        else {
            continue;
        };

        if is_same_scc {
            inlined_same_scc.insert(callee_id);
            same_scc_added_insts += callee_inst_count;
        }

        let callee_nounwind_targets: FxHashSet<FuncId> = if invoke_targets.is_some() {
            analyses.set_extern_nounwind(cfg.extern_nounwind.clone());
            if (any_inlined || changed) && analyses.effects_if_cached().is_none() {
                // `analyses.call_graph` is stale after earlier inlining; drop only the
                // cached call graph so `analyses.effects(module)` recomputes SCCs on the
                // mutated module (while still incorporating cross-partition extern_nounwind).
                analyses.invalidate_module(
                    PreservedAnalyses::EFFECTS.union(PreservedAnalyses::FUNC_CACHES_MANAGED),
                );
            }
            let tainted = interposable_tainted
                .get_or_insert_with(|| compute_interposable_unwind_taint(module));
            let effects = analyses.effects(module);
            let mut set = FxHashSet::default();
            if let Some(callee_fn) = module.defined_func(callee_id) {
                for cd in &callee_fn.aux_calls {
                    if let CallTarget::Direct(cid) = cd.target
                        && (is_callee_guaranteed_nounwind(module, cid, Some(effects), tainted)
                            || is_direct_leaf_nounwind(module, cid, tainted))
                    {
                        set.insert(cid);
                    }
                }
            }
            set
        } else {
            FxHashSet::default()
        };

        // Always propagate inferred `Tier::Cold` blocks inside inlined callees (for both
        // `Tier::Hot` and `Tier::Default` callers).
        let callee_block_tiers: Option<Vec<Tier>> =
            if cfg.cold_tier_enabled && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            {
                module.defined_func(callee_id).map(|cf| {
                    analyses
                        .func_cache(callee_id)
                        .cold_tiers(cf, Some(module))
                        .tiers
                        .clone()
                })
            } else {
                None
            };

        let callee_non_cold_added = if call_site_tier == Tier::Cold {
            0
        } else if let Some(n) = accepted_callee_non_cold {
            n
        } else {
            module
                .defined_func(callee_id)
                .map(|cf| {
                    count_cost_insts(
                        cf,
                        cfg.cold_tier_enabled
                            && matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive),
                        callee_block_tiers.as_deref(),
                    )
                    .0
                })
                .unwrap_or(0)
        };

        let (FuncEntry::Defined(caller_fi), FuncEntry::Defined(callee_fi)) = (
            module.func_index[caller_id.index()],
            module.func_index[callee_id.index()],
        ) else {
            continue;
        };
        let (ci, ei) = (caller_fi as usize, callee_fi as usize);
        debug_assert_ne!(ci, ei);
        let (caller, callee) = if ci < ei {
            let (left, right) = module.functions.split_at_mut(ei);
            (&mut left[ci], &right[0])
        } else {
            let (left, right) = module.functions.split_at_mut(ci);
            (&mut right[0], &left[ei])
        };
        let ptr_int_ty = if cfg.target.target.pointer_bytes() == 4 {
            TypeId::I32
        } else {
            TypeId::I64
        };

        let callee_target_features = callee.meta.target_features;
        inlined_callees.insert(callee_id);
        if let Some(c) = caller_callee_sites.get_mut(&callee_id) { *c = c.saturating_sub(1); } let prev_inst_len = caller.insts.len();
        inline_call_site(
            caller, callee, call_bb, call_iid, call_site_tier, callee_block_tiers.as_deref(),
            &mut block_tiers, pair_extracts, invoke_targets, caller_pad, ptr_int_ty, &callee_nounwind_targets,
        );

        if callee.aux_calls.iter().any(|c| matches!(c.target, CallTarget::Indirect(_))) {
            resolve::resolve_calls(module, ci, prev_inst_len);
        }
        feature_followup::enqueue_newly_exposed(
            module, ci, caller_id, callee_target_features, prev_inst_len, call_site_tier, cfg.level,
            &block_tiers, scc_of, recursive_funcs, &mut caller_has_local_alloc, hot_drop_followup_added, tiny_leaf_followup_added,
            added_insts + callee_inst_count, max_caller_inlined, &mut newly_exposed_hot_enqueued,
            &mut feature_unlocked_enqueued, &mut call_insts, &mut caller_callee_sites,
        );

        if callee_has_seh {
            caller_has_seh_cache = Some(true);
        }
        if callee_has_itanium_eh { caller_has_itanium_eh_cache = Some(true); }
        if callee_has_fp { caller_has_fp_cache = Some(true); }
        if added_insts + callee_inst_count > caller_inlined_cap {
            if used_small_helper_followup {
                if callee_inst_count > CALL_SIZED_INSTS {
                    small_helper_followup_added += callee_inst_count;
                }
            } else if used_tiny_followup {
                tiny_leaf_followup_added += callee_inst_count;
            } else if used_always_followup {
                always_inline_followup_added += callee_inst_count;
            } else if used_single_hot_followup {
                single_caller_hot_followup_added += callee_inst_count;
            } else {
                hot_drop_followup_added += callee_inst_count;
            }
        }
        added_insts += callee_inst_count;
        if call_site_tier != Tier::Cold {
            caller_non_cold_insts = caller_non_cold_insts
                .saturating_sub(1)
                .saturating_add(callee_non_cold_added);
        }
        caller_live_insts = caller_live_insts.saturating_add(callee_inst_count.saturating_sub(1));
        changed = true;
    }

    if changed && let Some(caller) = module.defined_func_mut(caller_id) {
        if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(caller).is_none() {
            caller.recompute_cfg();
        }
        analyses.func_cache(caller_id).invalidate(PreservedAnalyses::NONE);
    }

    changed
}

fn func_has_seh(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupPad
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
            ) {
                return true;
            }
            if matches!(inst.op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
                && func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_some_and(|cd| cd.funclet.is_some())
            {
                return true;
            }
        }
    }
    false
}

fn func_has_itanium_eh(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            if matches!(
                func.insts[iid.index()].op,
                Opcode::LandingPad | Opcode::Resume
            ) {
                return true;
            }
        }
    }
    false
}

fn compute_pad_parents(func: &Function) -> FxHashMap<ValueId, Option<ValueId>> {
    let mut parents: FxHashMap<ValueId, Option<ValueId>> = FxHashMap::default();
    let mut catch_switch_of: Vec<(ValueId, ValueId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                        func.aux_eh.get(inst.aux as usize)
                    {
                        parents.insert(inst.result, *parent_pad);
                    }
                }
                Opcode::CleanupPad => {
                    let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                        func.inst_raw_operands(&inst).first().copied().map(ValueId::new)
                    } else {
                        None
                    };
                    parents.insert(inst.result, parent);
                }
                Opcode::CatchPad => {
                    if let Some(&sw_raw) = func.inst_raw_operands(&inst).first() {
                        catch_switch_of.push((inst.result, ValueId::new(sw_raw)));
                    }
                }
                _ => {}
            }
        }
    }
    for (cp, sw) in catch_switch_of {
        let p = parents.get(&sw).copied().flatten();
        parents.insert(cp, p);
    }
    parents
}

/// Returns `true` iff `unwind_bb`'s first non-Phi instruction is a root-level
/// (`parent_pad == None`) Win64 SEH `CleanupPad` or `CatchSwitch`.
fn is_root_seh_unwind_target(func: &Function, unwind_bb: BlockId) -> bool {
    let Some(first_iid) = func
        .block_insts(unwind_bb)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
    else {
        return false;
    };
    let inst = func.insts[first_iid.index()];
    match inst.op {
        Opcode::CleanupPad => !inst.flags.contains(InstFlags::HAS_PARENT_PAD),
        Opcode::CatchSwitch => matches!(
            func.aux_eh.get(inst.aux as usize),
            Some(EhAux::CatchSwitch {
                parent_pad: None,
                ..
            })
        ),
        _ => false,
    }
}

fn call_arg_operands<'a>(func: &'a Function, call_inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(call_inst);
    if call_inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

#[allow(clippy::too_many_arguments)]
fn is_callee_inlinable_with_summary(
    caller: &Function,
    callee: &Function,
    summary: &CalleeSummary,
    call_bb: BlockId,
    call_inst: &Inst,
    invoke_targets: Option<(BlockId, BlockId)>,
    caller_pad: Option<ValueId>,
    caller_has_seh_cache: &mut Option<bool>,
    caller_has_itanium_eh_cache: &mut Option<bool>,
) -> bool {
    let is_invoke_site = invoke_targets.is_some();
    if !summary.basic_ok
        || summary.has_invalid_resume
        || (is_invoke_site && summary.has_may_unwind_asm)
    {
        return false;
    }
    if callee.meta.cold && !crate::analysis::callgraph::has_cold_body(caller) && !callee.meta.always_inline && !(callee.meta.inline_hint && !summary.has_calls && !summary.has_invoke_or_dealloc && !summary.is_drop_glue && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private) && summary.live_insts <= 32) {
        return false;
    }
    if !callee
        .meta
        .target_features
        .is_subset_of(&caller.meta.target_features)
    {
        return false;
    }

    // Prevent u16 aux table overflow on large callers.
    let max_aux = (u16::MAX as usize) - 16;
    if caller.aux_calls.len() + callee.aux_calls.len() >= max_aux
        || caller.aux_eh.len() + callee.aux_eh.len() >= max_aux
        || caller.aux_switches.len() + callee.aux_switches.len() >= max_aux
        || caller.aux_shuffles.len() + callee.aux_shuffles.len() >= max_aux
        || caller.aux_asm.len() + callee.aux_asm.len() >= max_aux
    {
        return false;
    }

    // Verify call argument count & types match callee signature exactly.
    let call_ops = call_arg_operands(caller, call_inst);
    if call_ops.len() != callee.params.len() {
        return false;
    }
    for (idx, &raw_arg) in call_ops.iter().enumerate() {
        if caller.value_type(ValueId::new(raw_arg)) != callee.sig.params.get(idx).copied() {
            return false;
        }
    }

    if summary.has_seh {
        if caller_pad.is_some() || summary.has_itanium_eh {
            return false;
        }
        let caller_has_itanium =
            *caller_has_itanium_eh_cache.get_or_insert_with(|| func_has_itanium_eh(caller));
        if caller_has_itanium {
            return false;
        }
        if let (Some(cp), Some(ep)) = (caller.meta.personality, callee.meta.personality)
            && cp != ep
        {
            return false;
        }
        if let Some((_, unwind_bb)) = invoke_targets
            && !is_root_seh_unwind_target(caller, unwind_bb)
        {
            return false;
        }
    }

    if summary.has_itanium_eh {
        if caller_pad.is_some() {
            return false;
        }
        let caller_has_seh = *caller_has_seh_cache.get_or_insert_with(|| func_has_seh(caller));
        if caller_has_seh {
            return false;
        }
        if let (Some(cp), Some(ep)) = (caller.meta.personality, callee.meta.personality)
            && cp != ep
        {
            return false;
        }
        if let Some((_, unwind_bb)) = invoke_targets
            && summary.has_resume
            && inline_eh::inspect_cleanup_landingpad(caller, call_bb, unwind_bb).is_none()
        {
            return false;
        }
    }

    true
}

#[inline]
const fn is_zero_cost_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Jump
            | Opcode::Return
            | Opcode::ExtractResult
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

/// Counts substantive IR instructions for the inline cost model, excluding
/// zero-cost constants, lifetime markers, trivial jumps/returns, and slot/global
/// address definitions that fold into addressing modes or disappear after inlining.
/// Returns `(non_cold_insts, cold_insts, non_cold_call_count)`.
fn count_cost_insts(
    func: &Function,
    discount_cold: bool,
    cold_tiers: Option<&[Tier]>,
) -> (usize, usize, u32) {
    let mut hot = 0usize;
    let mut cold = 0usize;
    let mut non_cold_calls = 0u32;
    for bi in 0..func.blocks.len() {
        let is_cold = discount_cold
            && (func.blocks[bi].cold
                || cold_tiers.is_some_and(|tiers| tiers.get(bi).copied() == Some(Tier::Cold)));
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            if !is_cold
                && matches!(
                    op,
                    Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
                )
            {
                non_cold_calls = non_cold_calls.saturating_add(1);
            }
            if !is_zero_cost_op(op) {
                if is_cold {
                    cold += 1;
                } else {
                    hot += 1;
                }
            }
        }
    }
    (hot, cold, non_cold_calls)
}

#[allow(clippy::too_many_arguments)]
fn compute_inline_cost(
    caller: &Function,
    callee: &Function,
    call_inst: &Inst,
    callee_inst_count: u32,
    caller_site_count: usize,
    level: OptLevel,
    call_site_tier: Tier,
    allow_hint_bonus: bool,
    extra_hint_bonus: u32,
    apply_multi_caller_penalty: bool,
) -> u32 {
    let base = callee_inst_count.saturating_mul(4);
    let multi_caller_penalty: u32 = if apply_multi_caller_penalty {
        if call_site_tier == Tier::Default {
            (caller_site_count.saturating_sub(1) as u32).saturating_mul(45).min(240)
        } else {
            (caller_site_count.saturating_sub(2) as u32).saturating_mul(60).min(240)
        }
    } else {
        0
    };

    let mut const_arg_bonus: u32 = 0;
    let mut slot_arg_bonus: u32 = 0;
    for &raw_arg in call_arg_operands(caller, call_inst) {
        let v = ValueId::new(raw_arg);
        if const_int_of(caller, v).is_some() {
            const_arg_bonus = const_arg_bonus.saturating_add(8);
        } else if crate::analysis::ptr_base_slot(caller, v).is_some() {
            // Passing a local StackSlot or field pointer derived via `PtrOffset`
            // (e.g. `sret`, `&mut local`, or `&mut self.buf`) exposes it to SROA/mem2reg.
            slot_arg_bonus = slot_arg_bonus.saturating_add(16).min(32);
        }
    }

    let single_caller_bonus: u32 = if caller_site_count == 1
        && matches!(
            callee.meta.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
        )
    {
        24
    } else if caller_site_count == 1 && callee.meta.linkage != Linkage::AvailableExternally {
        12
    } else {
        0
    };

    let hint_bonus: u32 = if callee.meta.inline_hint && allow_hint_bonus {
        let base_hint: u32 = if level == OptLevel::Aggressive && call_site_tier == Tier::Hot {
            80
        } else {
            40
        };
        base_hint.saturating_add(extra_hint_bonus)
    } else {
        0
    };

    base.saturating_add(multi_caller_penalty)
        .saturating_sub(const_arg_bonus)
        .saturating_sub(slot_arg_bonus)
        .saturating_sub(single_caller_bonus)
        .saturating_sub(hint_bonus)
}

/// If every live use of `pair_val` in `func` is `ExtractResult(pair_val, lane)`,
/// returns `Some(vec![(extract_iid, lane), ...])`. Otherwise returns `None`.
fn collect_only_pair_extracts(func: &Function, pair_val: ValueId) -> Option<Vec<(InstId, u16)>> {
    let mut extracts = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let mut uses_pair = false;
            for_each_inst_value_use(func, &inst, |v| {
                if v == pair_val {
                    uses_pair = true;
                }
            });
            if !uses_pair {
                continue;
            }
            if inst.op == Opcode::ExtractResult && inst.aux <= 1 {
                extracts.push((iid, inst.aux));
            } else {
                return None;
            }
        }
    }
    Some(extracts)
}

#[allow(clippy::too_many_arguments)]
fn inline_call_site(
    caller: &mut Function,
    callee: &Function,
    call_bb: BlockId,
    call_iid: InstId,
    call_site_tier: Tier,
    callee_block_tiers: Option<&[Tier]>,
    block_tiers: &mut Vec<Tier>,
    pair_extracts: Option<Vec<(InstId, u16)>>,
    invoke_targets: Option<(BlockId, BlockId)>,
    caller_pad: Option<ValueId>,
    ptr_int_ty: TypeId,
    callee_nounwind_targets: &FxHashSet<FuncId>,
) {
    let call_inst = caller.insts[call_iid.index()];
    let call_result = call_inst.result;
    let call_args: Vec<ValueId> = call_arg_operands(caller, &call_inst)
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();

    // Propagate personality when inlining an EH-containing callee into a personality-free caller.
    if caller.meta.personality.is_none() && callee.meta.personality.is_some() {
        caller.meta.personality = callee.meta.personality;
    }

    // 1. Create `cont_bb` receiving callee returns.
    let cont_bb = caller.create_block();
    caller.blocks[cont_bb.index()].cold = caller.blocks[call_bb.index()].cold;
    caller.blocks[cont_bb.index()].region = caller.blocks[call_bb.index()].region;
    ensure_tier_slot(block_tiers, cont_bb, call_site_tier);

    if let Some((normal_bb, _unwind_bb)) = invoke_targets {
        // `Invoke` is already `call_bb`'s terminator: `cont_bb` simply jumps to `normal_bb`.
        append_jump(caller, cont_bb, normal_bb);
        rename_phi_pred(caller, normal_bb, call_bb, cont_bb);
    } else {
        // Move any branch_weights attached to `call_bb` over to `cont_bb` since `call_bb`'s
        // original terminator is moving to `cont_bb`.
        for entry in &mut caller.branch_weights {
            if entry.0 == call_bb {
                entry.0 = cont_bb;
            }
        }

        // Collect instructions strictly after `call_iid` and re-link them into `cont_bb`.
        let mut after_insts = Vec::new();
        let mut cur = caller.inst_links[call_iid.index()].next;
        while cur.is_valid() {
            after_insts.push(cur);
            cur = caller.inst_links[cur.index()].next;
        }
        for iid in after_insts {
            move_inst_to_block_end(caller, iid, cont_bb);
        }

        // Rewrite Phi predecessors in every successor of `cont_bb` (`call_bb` -> `cont_bb`).
        let cont_last = caller.blocks[cont_bb.index()].last_inst;
        if cont_last.is_valid() {
            let term = caller.insts[cont_last.index()];
            let mut succs: Vec<BlockId> = Vec::new();
            caller.for_each_terminator_succ(&term, |succ| {
                if !succs.contains(&succ) {
                    succs.push(succ);
                }
            });
            for succ in succs {
                rename_phi_pred(caller, succ, call_bb, cont_bb);
            }
        }
    }

    // Unlink the Call/Invoke instruction cleanly.
    unlink_inst_clean(caller, call_iid);

    // 2. Clone callee StackSlots.
    let mut slot_map: Vec<SlotId> = Vec::with_capacity(callee.slots.len());
    for slot in &callee.slots {
        slot_map.push(caller.create_slot(slot.clone()));
    }

    // 3. Clone callee Blocks (`block_map` = entry block for each callee block; `tail_block_map` =
    //    block holding that callee block's terminator after any Call -> Invoke block splits).
    let mut block_map: Vec<BlockId> = Vec::with_capacity(callee.blocks.len());
    for (bi, blk) in callee.blocks.iter().enumerate() {
        let new_bb = caller.create_block();
        let is_cold = blk.cold || caller.blocks[call_bb.index()].cold;
        let callee_tier_cold =
            callee_block_tiers.is_some_and(|tiers| tiers.get(bi).copied() == Some(Tier::Cold));
        caller.blocks[new_bb.index()].cold = is_cold;
        let tier = if is_cold || callee_tier_cold {
            Tier::Cold
        } else {
            call_site_tier
        };
        ensure_tier_slot(block_tiers, new_bb, tier);
        block_map.push(new_bb);
    }
    let mut tail_block_map: Vec<BlockId> = block_map.clone();

    // 4. Pre-allocate cloned ValueIds (so forward Phi references resolve cleanly).
    //    For `ParamKind::ByVal { size, align }` parameters, allocate a private caller stack slot,
    //    emit a `Memcpy` from the caller's argument pointer into that slot in `call_bb` (before
    //    jumping into `callee_entry`), and bind the callee parameter to `AddrOfSlot(new_slot)`.
    let callee_entry = block_map[0];
    let mut val_map: Vec<ValueId> = vec![ValueId::INVALID; callee.values.len()];
    for (idx, &param_vid) in callee.params.iter().enumerate() {
        if let Some(ParamKind::ByVal { size, align }) =
            callee.sig.param_attrs.get(idx).map(|a| a.kind)
        {
            let new_slot = caller.create_slot(wz_ir::StackSlot { size, align, addr_taken: true, name: None, scalable: false });
            let addr_iid = caller.insts.len() as u32;
            let slot_ptr = caller.alloc_value(addr_iid, TypeId::PTR, ValueFlags::NONE);
            let (a_start, a_len) = caller.push_operands(&[new_slot.raw()]);
            let actual_addr_iid = caller.append_inst(
                call_bb,
                Inst {
                    op: Opcode::AddrOfSlot,
                    flags: InstFlags::NONE,
                    result: slot_ptr,
                    ops_start: a_start,
                    ops_len: a_len,
                    aux: 0,
                },
            );
            caller.values[slot_ptr.index()].def = actual_addr_iid.raw();

            let len_iid = caller.insts.len() as u32;
            let len_val = caller.alloc_value(len_iid, ptr_int_ty, ValueFlags::NONE);
            let cidx = caller.aux_consts.len() as u32;
            caller.aux_consts.push(wz_ir::ConstData::Int(u128::from(size)));
            let actual_len_iid = caller.append_inst(
                call_bb,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: len_val,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            caller.values[len_val.index()].def = actual_len_iid.raw();

            let (m_start, m_len) =
                caller.push_operands(&[slot_ptr.raw(), call_args[idx].raw(), len_val.raw(), align]);
            caller.append_inst(
                call_bb,
                Inst {
                    op: Opcode::Memcpy,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: m_start,
                    ops_len: m_len,
                    aux: 0,
                },
            );
            val_map[param_vid.index()] = slot_ptr;
        } else {
            val_map[param_vid.index()] = call_args[idx];
        }
    }
    // Terminate `call_bb` with Jump(callee_entry) after any ByVal copies.
    append_jump(caller, call_bb, callee_entry);
    for bi in 0..callee.blocks.len() {
        for ciid in callee.block_insts(BlockId::from_usize(bi)) {
            let cinst = callee.insts[ciid.index()];
            if cinst.op == Opcode::Return || cinst.result.is_invalid() {
                continue;
            }
            let meta = callee.values[cinst.result.index()];
            let new_vid =
                caller.alloc_value(0, meta.ty, meta.flags.without(ValueFlags::IS_PARAM));
            val_map[cinst.result.index()] = new_vid;
        }
    }

    // 5. Clone instructions block-by-block:
    //    - Rewrite `Return` -> `Jump(cont_bb)`.
    //    - When inlining into an `Invoke(_, unwind_bb)`, rewrite each inner `Call` /
    //      `IndirectCall` into `Invoke(split_bb, unwind_bb, ...)` so unwinding routes cleanly
    //      through `unwind_bb`. If the callee has `Resume(exn)` instructions, split `unwind_bb`
    //      right after its `cleanup=true []` `LandingPad` (and optional `ExtractResult(lp, 0)`)
    //      into `unwind_cont_bb` and rewrite each `Resume(exn)` -> `Jump(unwind_cont_bb)`.
    let unwind_dest = invoke_targets.map(|(_, u)| u);
    let callee_pad_parents = if unwind_dest.is_some() {
        compute_pad_parents(callee)
    } else {
        FxHashMap::default()
    };
    let callee_has_resume = unwind_dest.is_some()
        && (0..callee.blocks.len()).any(|bi| {
            callee
                .block_insts(BlockId::from_usize(bi))
                .any(|iid| callee.insts[iid.index()].op == Opcode::Resume)
        });
    let resume_split = if callee_has_resume {
        Some(inline_eh::split_cleanup_landingpad(
            caller,
            call_bb,
            unwind_dest.unwrap(),
            block_tiers,
        ))
    } else {
        None
    };

    let mut ret_edges: Vec<(BlockId, Vec<ValueId>)> = Vec::new();
    let mut resume_edges: Vec<(BlockId, ValueId)> = Vec::new();
    let mut unwind_sources: Vec<BlockId> = Vec::new();
    let mut cloned_phis: Vec<(InstId, InstId)> = Vec::new();
    let track_alias_scopes = inline_alias::callee_needs_alias_scopes(callee);
    let mut cloned_mem_insts: Vec<(InstId, InstId)> = Vec::new();

    for bi in 0..callee.blocks.len() {
        let src_bb = BlockId::from_usize(bi);
        let mut cur_dst_bb = block_map[bi];
        for ciid in callee.block_insts(src_bb) {
            let cinst = callee.insts[ciid.index()];
            if cinst.op == Opcode::Return {
                let ret_vals: Vec<ValueId> = callee
                    .inst_raw_operands(&cinst)
                    .iter()
                    .map(|&w| val_map[ValueId::new(w).index()])
                    .collect();
                ret_edges.push((cur_dst_bb, ret_vals));
                append_jump(caller, cur_dst_bb, cont_bb);
                continue;
            }

            if cinst.op == Opcode::TailCall {
                let ops = callee.inst_raw_operands(&cinst);
                let mut cd = callee.aux_calls[cinst.aux as usize].clone();
                cd.funclet = caller_pad;
                let is_direct = matches!(cd.target, CallTarget::Direct(_));
                let is_nounwind_direct = matches!(
                    cd.target,
                    CallTarget::Direct(cid) if callee_nounwind_targets.contains(&cid)
                );
                let call_idx = caller.aux_calls.len() as u16;
                caller.aux_calls.push(cd);

                let call_res_ty = callee.sig.call_result_type();
                let new_res = match call_res_ty {
                    Some(rt) if !rt.is_void() => caller.alloc_value(0, rt, ValueFlags::NONE),
                    _ => ValueId::INVALID,
                };

                if let Some(u_bb) = unwind_dest
                    && !is_nounwind_direct
                {
                    let is_pair = callee.sig.returns.len() == 2;
                    let normal_target = if is_pair {
                        let split_bb = caller.create_block();
                        caller.blocks[split_bb.index()].cold =
                            caller.blocks[cur_dst_bb.index()].cold;
                        caller.blocks[split_bb.index()].region =
                            caller.blocks[cur_dst_bb.index()].region;
                        let cur_tier = block_tiers
                            .get(cur_dst_bb.index())
                            .copied()
                            .unwrap_or(call_site_tier);
                        ensure_tier_slot(block_tiers, split_bb, cur_tier);
                        split_bb
                    } else {
                        cont_bb
                    };

                    let mut words = Vec::with_capacity(ops.len() + 2);
                    words.push(normal_target.raw());
                    words.push(u_bb.raw());
                    for &w in ops {
                        words.push(val_map[ValueId::new(w).index()].raw());
                    }
                    let (ops_start, ops_len) = caller.push_operands(&words);
                    let invoke_inst = Inst {
                        op: Opcode::Invoke,
                        flags: InstFlags::NONE,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: call_idx,
                    };
                    let new_iid = caller.append_inst(cur_dst_bb, invoke_inst);
                    if new_res.is_valid() {
                        caller.values[new_res.index()].def = new_iid.raw();
                    }
                    unwind_sources.push(cur_dst_bb);

                    if is_pair {
                        let r0 = caller.alloc_value(0, callee.sig.returns[0], ValueFlags::NONE);
                        let (e0_s, e0_l) = caller.push_operands(&[new_res.raw()]);
                        let e0_iid = caller.append_inst(
                            normal_target,
                            Inst {
                                op: Opcode::ExtractResult,
                                flags: InstFlags::NONE,
                                result: r0,
                                ops_start: e0_s,
                                ops_len: e0_l,
                                aux: 0,
                            },
                        );
                        caller.values[r0.index()].def = e0_iid.raw();

                        let r1 = caller.alloc_value(0, callee.sig.returns[1], ValueFlags::NONE);
                        let (e1_s, e1_l) = caller.push_operands(&[new_res.raw()]);
                        let e1_iid = caller.append_inst(
                            normal_target,
                            Inst {
                                op: Opcode::ExtractResult,
                                flags: InstFlags::NONE,
                                result: r1,
                                ops_start: e1_s,
                                ops_len: e1_l,
                                aux: 1,
                            },
                        );
                        caller.values[r1.index()].def = e1_iid.raw();

                        ret_edges.push((normal_target, vec![r0, r1]));
                        append_jump(caller, normal_target, cont_bb);
                        cur_dst_bb = normal_target;
                    } else if callee.sig.returns.len() == 1 {
                        ret_edges.push((cur_dst_bb, vec![new_res]));
                    } else {
                        ret_edges.push((cur_dst_bb, Vec::new()));
                    }
                } else {
                    let words: Vec<u32> = ops
                        .iter()
                        .map(|&w| val_map[ValueId::new(w).index()].raw())
                        .collect();
                    let (ops_start, ops_len) = caller.push_operands(&words);
                    let lowered_call = Inst {
                        op: if is_direct {
                            Opcode::Call
                        } else {
                            Opcode::IndirectCall
                        },
                        flags: InstFlags::NONE,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: call_idx,
                    };
                    let new_iid = caller.append_inst(cur_dst_bb, lowered_call);
                    if new_res.is_valid() {
                        caller.values[new_res.index()].def = new_iid.raw();
                    }

                    let ret_vals = match callee.sig.returns.len() {
                        0 => Vec::new(),
                        1 => vec![new_res],
                        2 => {
                            let r0 =
                                caller.alloc_value(0, callee.sig.returns[0], ValueFlags::NONE);
                            let (e0_s, e0_l) = caller.push_operands(&[new_res.raw()]);
                            let e0_iid = caller.append_inst(
                                cur_dst_bb,
                                Inst {
                                    op: Opcode::ExtractResult,
                                    flags: InstFlags::NONE,
                                    result: r0,
                                    ops_start: e0_s,
                                    ops_len: e0_l,
                                    aux: 0,
                                },
                            );
                            caller.values[r0.index()].def = e0_iid.raw();

                            let r1 =
                                caller.alloc_value(0, callee.sig.returns[1], ValueFlags::NONE);
                            let (e1_s, e1_l) = caller.push_operands(&[new_res.raw()]);
                            let e1_iid = caller.append_inst(
                                cur_dst_bb,
                                Inst {
                                    op: Opcode::ExtractResult,
                                    flags: InstFlags::NONE,
                                    result: r1,
                                    ops_start: e1_s,
                                    ops_len: e1_l,
                                    aux: 1,
                                },
                            );
                            caller.values[r1.index()].def = e1_iid.raw();
                            vec![r0, r1]
                        }
                        _ => unreachable!("is_callee_inlinable rejects returns.len() > 2"),
                    };
                    ret_edges.push((cur_dst_bb, ret_vals));
                    append_jump(caller, cur_dst_bb, cont_bb);
                }
                continue;
            }

            if cinst.op == Opcode::Resume
                && let Some(ref rs) = resume_split
            {
                let ops = callee.inst_raw_operands(&cinst);
                let exn_v = val_map[ValueId::new(ops[0]).index()];
                resume_edges.push((cur_dst_bb, exn_v));
                append_jump(caller, cur_dst_bb, rs.unwind_cont_bb);
                continue;
            }

            let is_nounwind_direct_call = cinst.op == Opcode::Call
                && matches!(
                    callee.aux_calls.get(cinst.aux as usize).map(|cd| &cd.target),
                    Some(CallTarget::Direct(cid)) if callee_nounwind_targets.contains(cid)
                );
            if let Some(u_bb) = unwind_dest
                && !is_nounwind_direct_call
                && matches!(cinst.op, Opcode::Call | Opcode::IndirectCall)
                && callee
                    .aux_calls
                    .get(cinst.aux as usize)
                    .is_some_and(|cd| cd.funclet.is_none())
            {
                let next_bb = caller.create_block();
                caller.blocks[next_bb.index()].cold = caller.blocks[cur_dst_bb.index()].cold;
                caller.blocks[next_bb.index()].region = caller.blocks[cur_dst_bb.index()].region;
                let cur_tier = block_tiers
                    .get(cur_dst_bb.index())
                    .copied()
                    .unwrap_or(call_site_tier);
                ensure_tier_slot(block_tiers, next_bb, cur_tier);

                let new_res = if cinst.result.is_valid() {
                    val_map[cinst.result.index()]
                } else {
                    ValueId::INVALID
                };
                let ops = callee.inst_raw_operands(&cinst);
                let mut words = Vec::with_capacity(ops.len() + 2);
                words.push(next_bb.raw());
                words.push(u_bb.raw());
                for &w in ops {
                    words.push(val_map[ValueId::new(w).index()].raw());
                }
                let (ops_start, ops_len) = caller.push_operands(&words);
                let mut cd = callee.aux_calls[cinst.aux as usize].clone();
                cd.funclet = caller_pad;
                let call_idx = caller.aux_calls.len() as u16;
                caller.aux_calls.push(cd);

                let invoke_inst = Inst {
                    op: Opcode::Invoke,
                    flags: cinst.flags,
                    result: new_res,
                    ops_start,
                    ops_len,
                    aux: call_idx,
                };
                let new_iid = caller.append_inst(cur_dst_bb, invoke_inst);
                if new_res.is_valid() {
                    caller.values[new_res.index()].def = new_iid.raw();
                }
                unwind_sources.push(cur_dst_bb);
                cur_dst_bb = next_bb;
                continue;
            }

            let (cloned, wired_to_caller_unwind) = clone_inst(
                caller,
                callee,
                &cinst,
                &val_map,
                &block_map,
                &slot_map,
                unwind_dest,
                caller_pad,
                &callee_pad_parents,
            );
            if wired_to_caller_unwind {
                unwind_sources.push(cur_dst_bb);
            }
            let new_res = cloned.result;
            let is_phi = cloned.op == Opcode::Phi;
            let new_iid = caller.append_inst(cur_dst_bb, cloned);
            if new_res.is_valid() {
                caller.values[new_res.index()].def = new_iid.raw();
            }
            if track_alias_scopes && inline_alias::is_scoped_mem_op(cinst.op) {
                cloned_mem_insts.push((ciid, new_iid));
            }
            if is_phi {
                cloned_phis.push((ciid, new_iid));
            }
        }
        tail_block_map[bi] = cur_dst_bb;
    }

    // Rewrite cloned Phi predecessor blocks using `tail_block_map` (handles split blocks cleanly).
    if unwind_dest.is_some() && !cloned_phis.is_empty() {
        for (src_phi_iid, dst_phi_iid) in cloned_phis {
            let src_ops = callee.inst_raw_operands(&callee.insts[src_phi_iid.index()]);
            let mut words = Vec::with_capacity(src_ops.len());
            let mut i = 0;
            while i + 1 < src_ops.len() {
                let pred_bi = BlockId::new(src_ops[i]).index();
                words.push(tail_block_map[pred_bi].raw());
                words.push(val_map[ValueId::new(src_ops[i + 1]).index()].raw());
                i += 2;
            }
            let (ops_start, ops_len) = caller.push_operands(&words);
            caller.insts[dst_phi_iid.index()].ops_start = ops_start;
            caller.insts[dst_phi_iid.index()].ops_len = ops_len;
        }
    }

    // Update any Phis in `unwind_bb`: replace `(call_bb, v)` with `(src_k, v)` for each
    // rewritten `Invoke` inside the inlined callee (or drop `(call_bb, v)` for leaf callees).
    if let Some(u_bb) = unwind_dest {
        rewrite_phi_pred_multi(caller, u_bb, call_bb, &unwind_sources);
    }

    // Wire inlined `Resume` exception pointers, selectors, and leading phis into `unwind_cont_bb`.
    if let Some(rs) = resume_split {
        inline_eh::wire_resume_phis(caller, rs, callee_entry, &resume_edges);
    }

    // Propagate scoped-`noalias` metadata for callee `NO_ALIAS` pointer params and nested scopes.
    if track_alias_scopes {
        inline_alias::propagate_inlined_alias_scopes(
            caller,
            callee,
            callee_entry,
            &block_map,
            &cloned_mem_insts,
        );
    }

    // Clone branch_weights and non-param value_ranges from callee.
    for &(cb, tw, fw) in &callee.branch_weights {
        if cb.is_valid() && cb.index() < tail_block_map.len() {
            let mapped = tail_block_map[cb.index()];
            let last = caller.blocks[mapped.index()].last_inst;
            if last.is_valid() && caller.insts[last.index()].op == Opcode::Branch {
                caller.set_branch_weight(mapped, tw, fw);
            }
        }
    }
    for &(cv, range) in &callee.value_ranges {
        if cv.is_valid()
            && cv.index() < callee.values.len()
            && !callee.values[cv.index()].flags.contains(ValueFlags::IS_PARAM)
        {
            let mapped = val_map[cv.index()];
            if mapped.is_valid() {
                caller.set_value_range(mapped, range);
            }
        }
    }

    // 6. Wire callee return value(s) into `cont_bb` and replace all uses of `call_result`.
    if call_result.is_valid() {
        match callee.sig.returns.len() {
            1 => {
                let ret_ty = callee.sig.returns[0];
                let merged = merge_return_lane(caller, cont_bb, ret_ty, &ret_edges, 0);
                replace_all_uses_with(caller, call_result, merged);
            }
            2 => {
                let r0 = merge_return_lane(caller, cont_bb, callee.sig.returns[0], &ret_edges, 0);
                let r1 = merge_return_lane(caller, cont_bb, callee.sig.returns[1], &ret_edges, 1);
                if let Some(extracts) = pair_extracts {
                    let mut repls: FxHashMap<ValueId, ValueId> = FxHashMap::default();
                    for &(eiid, lane) in &extracts {
                        let eres = caller.insts[eiid.index()].result;
                        let target_val = if lane == 0 { r0 } else { r1 };
                        if eres != target_val {
                            repls.insert(eres, target_val);
                        }
                    }
                    batch_replace_uses(caller, &repls);
                    for (eiid, _) in extracts {
                        unlink_inst_clean(caller, eiid);
                    }
                }
            }
            _ => {}
        }
    }

    // 7. Propagate and scale PGO block/edge counts across the inlined callee body.
    if caller.has_pgo_profile() || callee.has_pgo_profile() {
        let ret_bbs: Vec<BlockId> = ret_edges.iter().map(|&(bb, _)| bb).collect();
        let site_cnt = caller.pgo_block_count(call_bb);
        crate::passes::pgo_util::scale_pgo_on_inline(
            caller,
            callee,
            call_bb,
            cont_bb,
            site_cnt,
            &block_map,
            &tail_block_map,
            &ret_bbs,
        );
    }
}

#[path = "inline_clone.rs"]
mod inline_clone;
use inline_clone::*;
#[path = "inline_eh.rs"]
mod inline_eh;
#[path = "inline_alias.rs"]
mod inline_alias;

#[cfg(test)]
mod tests {
    use wz_ir::{
        FunctionMeta, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Signature, TargetSpec,
        TypeId, verify_module,
    };
    use wz_target::{CpuFeatures, X86_64Features};

    use super::*;
    use crate::fuzz::diff_check_module;

    #[test]
    fn inline_multi_return_callee_with_slot_and_respects_cpu_features_and_cold_tier() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Multi-return helper with stack slot: if x > 0 { slot = x + 1; ret *slot } else { ret 0 }
        let helper = mb.declare_function(
            "helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let x = fb.param(0);
            let s = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            fb.switch_to_block(b0);
            let zero = fb.const_zero(TypeId::I64);
            let cond = fb.icmp(ICmpPred::Sgt, x, zero);
            fb.branch(cond, b1, b2);

            fb.switch_to_block(b1);
            let one = fb.const_int(TypeId::I64, 1);
            let inc = fb.add(x, one);
            let p = fb.addr_of_slot(s);
            fb.store(p, inc, 8);
            let ld = fb.load(p, TypeId::I64, 8);
            fb.ret(&[ld]);

            fb.switch_to_block(b2);
            fb.ret(&[zero]);
            fb.finish();
        }

        // Feature-gated callee requiring AVX2 (cannot inline into baseline caller).
        let mut avx2_meta = FunctionMeta::new(CpuFeatures::X86_64(X86_64Features::x86_64_v3()));
        avx2_meta.always_inline = true;
        let avx2_fn = mb.declare_function_with_meta(
            "avx2_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            avx2_meta,
        );
        {
            let mut fb = mb.build_function(avx2_fn);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.ret(&[x]);
            fb.finish();
        }

        // Medium-sized cold-path helper (11 insts => cost 44 > cold O3 budget 20, <= default O3 budget 90)
        let med_fn = mb.declare_function(
            "med_cold_helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(med_fn);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..9 {
                acc = fb.add(acc, one);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "caller",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let cond = fb.param(1);
            let b0 = fb.create_block();
            let cold_bb = fb.create_block();
            let hot_bb = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(b0);
            fb.set_branch_weight(b0, 1, 1000);
            fb.branch(cond, cold_bb, hot_bb);

            fb.switch_to_block(cold_bb);
            // Cold branch calls med_fn (must NOT be inlined under -O3 cold_tier!)
            let c_res = fb.call(med_fn, &[x], TypeId::I64, None, None).unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(hot_bb);
            let h1 = fb.call(helper, &[x], TypeId::I64, None, None).unwrap();
            let h2 = fb.call(avx2_fn, &[h1], TypeId::I64, None, None).unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, phi) = fb.phi(TypeId::I64, &[(cold_bb, c_res), (hot_bb, h2)]);
            fb.ret(&[phi]);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).unwrap();

        for (vx, vc) in [(10, false), (-5, false), (7, true)] {
            diff_check_module(
                &before,
                &after,
                caller,
                &[InterpValue::i64(vx), InterpValue::bool_val(vc)],
                InterpConfig::default(),
            )
            .unwrap();
        }

        let cf = after.defined_func(caller).unwrap();
        let remaining_callees: Vec<FuncId> = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = cf.insts[iid.index()];
                if inst.op == Opcode::Call
                    && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                {
                    Some(cid)
                } else {
                    None
                }
            })
            .collect();
        assert!(!remaining_callees.contains(&helper), "helper should be inlined");
        assert!(
            remaining_callees.contains(&avx2_fn),
            "AVX2 callee must NOT be inlined into baseline caller"
        );
        assert!(
            remaining_callees.contains(&med_fn),
            "cold-tier call site under -O3 must NOT inline medium helper"
        );
    }

    #[test]
    fn inline_invoke_sites_rewrites_inner_calls_and_prunes_dead_landing_pads() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let ext_may_unwind = mb.declare_extern(
            "ext_may_unwind",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        // Leaf callee (no calls): inlining at Invoke should make dead LandingPad prunable.
        let leaf = mb.declare_function(
            "leaf_add",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(leaf);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c7 = fb.const_int(TypeId::I64, 7);
            let sum = fb.add(x, c7);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Non-leaf EH-free callee with a Call inside a branch: inlining at Invoke must rewrite
        // its inner Call into an Invoke targeting the caller's unwind block.
        let wrapper = mb.declare_function(
            "wrapper_with_call",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wrapper);
            let x = fb.param(0);
            let slow = fb.param(1);
            let b0 = fb.create_block();
            let b_slow = fb.create_block();
            let b_fast = fb.create_block();
            let b_merge = fb.create_block();
            fb.switch_to_block(b0);
            fb.branch(slow, b_slow, b_fast);

            fb.switch_to_block(b_slow);
            let r_slow = fb
                .call(ext_may_unwind, &[x], TypeId::I64, None, None)
                .unwrap();
            fb.jump(b_merge);

            fb.switch_to_block(b_fast);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r_fast = fb.add(x, c1);
            fb.jump(b_merge);

            fb.switch_to_block(b_merge);
            let (_, res) = fb.phi(TypeId::I64, &[(b_slow, r_slow), (b_fast, r_fast)]);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut cmeta = FunctionMeta::new(target.features);
        cmeta.personality = Some(personality);
        let caller = mb.declare_function_with_meta(
            "caller_with_invokes",
            Signature::new(vec![TypeId::I64, TypeId::I1], vec![TypeId::I64], CallingConv::Rust),
            cmeta,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let slow = fb.param(1);
            let b0 = fb.create_block();
            let b_norm1 = fb.create_block();
            let b_lp1 = fb.create_block();
            let b_norm2 = fb.create_block();
            let b_lp2 = fb.create_block();

            fb.switch_to_block(b0);
            let r1 = fb
                .invoke(leaf, &[x], TypeId::I64, b_norm1, b_lp1, None, None)
                .1
                .unwrap();

            fb.switch_to_block(b_lp1);
            let (_, exn1) = fb.landingpad(TypeId::I64, personality, true, vec![]);
            fb.resume(exn1);

            fb.switch_to_block(b_norm1);
            let r2 = fb
                .invoke(wrapper, &[r1, slow], TypeId::I64, b_norm2, b_lp2, None, None)
                .1
                .unwrap();

            fb.switch_to_block(b_lp2);
            let (_, lp_phi) = fb.phi(TypeId::I64, &[(b_norm1, r1)]);
            let (_, exn2) = fb.landingpad(TypeId::I64, personality, true, vec![]);
            let _ = lp_phi;
            fb.resume(exn2);

            fb.switch_to_block(b_norm2);
            fb.ret(&[r2]);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).expect("pre-inline Invoke module must verify");

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).expect("post-inline Invoke module must verify");

        diff_check_module(
            &before,
            &after,
            caller,
            &[InterpValue::i64(42), InterpValue::bool_val(false)],
            InterpConfig::default(),
        )
        .unwrap();

        let cf = after.defined_func(caller).unwrap();
        let mut invokes = Vec::new();
        for bi in 0..cf.blocks.len() {
            for iid in cf.block_insts(BlockId::from_usize(bi)) {
                let inst = cf.insts[iid.index()];
                if inst.op == Opcode::Invoke
                    && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                {
                    invokes.push(cid);
                }
            }
        }
        assert!(!invokes.contains(&leaf), "leaf Invoke should be inlined");
        assert!(!invokes.contains(&wrapper), "wrapper Invoke should be inlined");
        assert!(
            invokes.contains(&ext_may_unwind),
            "inner Call inside inlined wrapper must be rewritten to Invoke targeting unwind_bb"
        );
    }

    #[test]
    fn inline_itanium_eh_callee_into_cleanup_invoke_site() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "rust_eh_personality",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let ext_may_unwind = mb.declare_extern(
            "ext_work",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let cleanup_hook = mb.declare_extern(
            "cleanup_hook",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let eh_pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();

        // Callee with its own Invoke -> cleanup LandingPad -> Resume(exn).
        let eh_callee = mb.declare_function(
            "eh_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(eh_callee);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_ok = fb.create_block();
            let b_lp = fb.create_block();
            fb.switch_to_block(b0);
            let res = fb
                .invoke(ext_may_unwind, &[x], TypeId::I64, b_ok, b_lp, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_lp);
            let (_, lp) = fb.landingpad(eh_pair_ty, personality, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            fb.call(cleanup_hook, &[], TypeId::VOID, None, None);
            fb.resume(exn);
            fb.switch_to_block(b_ok);
            let one = fb.const_int(TypeId::I64, 1);
            let out = fb.add(res, one);
            fb.ret(&[out]);
            fb.finish();
        }

        // Caller invokes `eh_callee` with a `cleanup=true []` landing pad extracting lane 0.
        let caller = mb.declare_function(
            "eh_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_ok = fb.create_block();
            let b_lp = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb
                .invoke(eh_callee, &[x], TypeId::I64, b_ok, b_lp, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_lp);
            let (_, lp) = fb.landingpad(eh_pair_ty, personality, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            fb.resume(exn);
            fb.switch_to_block(b_ok);
            fb.ret(&[r]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.defined_func_mut(eh_callee).unwrap().meta.personality = Some(personality);
        module.defined_func_mut(eh_callee).unwrap().meta.linkage = Linkage::Internal;
        module.defined_func_mut(caller).unwrap().meta.personality = Some(personality);
        verify_module(&module).expect("pre-inline EH-into-Invoke must verify");

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline EH-into-Invoke must verify");

        let cf = module.defined_func(caller).unwrap();
        let still_calls_eh_callee = (0..cf.blocks.len()).any(|bi| {
            cf.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = cf.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && matches!(
                        cf.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid) if cid == eh_callee
                    )
            })
        });
        assert!(!still_calls_eh_callee, "eh_callee should be inlined at cleanup Invoke site");
    }

    #[test]
    fn inline_win64_seh_cleanup_and_catch_at_root_call_invoke_and_inside_pad() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "__CxxFrameHandler3",
            Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let ext_work = mb.declare_extern(
            "ext_work",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
        );
        let drop_a = mb.declare_extern(
            "drop_a",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
        );
        let drop_b = mb.declare_extern(
            "drop_b",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
        );

        // EH-free helper called inside a CleanupPad (must inline with caller_pad attached).
        let drop_helper = mb.declare_function(
            "drop_helper",
            vec![TypeId::I64],
            vec![],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(drop_helper);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.call(drop_a, &[x], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        // Win64 SEH callee with Invoke -> CleanupPad -> CleanupRet(pad, None).
        let seh_cleanup_callee = mb.declare_function(
            "seh_cleanup_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(seh_cleanup_callee);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_ok = fb.create_block();
            let b_clean = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb
                .invoke(ext_work, &[x], TypeId::I64, b_ok, b_clean, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_clean);
            let (_, cp) = fb.cleanup_pad(None, &[]);
            fb.call(drop_helper, &[x], TypeId::VOID, None, Some(cp));
            fb.cleanup_ret(cp, None);
            fb.switch_to_block(b_ok);
            let c1 = fb.const_int(TypeId::I64, 1);
            let out = fb.add(r, c1);
            fb.ret(&[out]);
            fb.finish();
        }

        // Win64 SEH callee with CatchSwitch(None, unwind: None) -> CatchPad -> CatchRet.
        let seh_catch_callee = mb.declare_function(
            "seh_catch_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(seh_catch_callee);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_ok = fb.create_block();
            let b_sw = fb.create_block();
            let b_cp = fb.create_block();
            let b_rec = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb
                .invoke(ext_work, &[x], TypeId::I64, b_ok, b_sw, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_sw);
            let (_, sw) = fb.catch_switch(None, vec![b_cp], None);
            fb.switch_to_block(b_cp);
            let (_, cp) = fb.catch_pad(sw, &[]);
            fb.catch_ret(cp, b_rec);
            fb.switch_to_block(b_rec);
            let c9 = fb.const_int(TypeId::I64, 9);
            fb.ret(&[c9]);
            fb.switch_to_block(b_ok);
            fb.ret(&[r]);
            fb.finish();
        }

        // Caller 1: root Call sites to both SEH callees.
        let root_caller = mb.declare_function(
            "root_seh_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(root_caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r1 = fb
                .call(seh_cleanup_callee, &[x], TypeId::I64, None, None)
                .unwrap();
            let r2 = fb
                .call(seh_catch_callee, &[r1], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r2]);
            fb.finish();
        }

        // Caller 2: root Invoke sites targeting caller CleanupPad (verifies CleanupRet &
        // CatchSwitch unwind-out edges rewire cleanly to caller's unwind_bb AND SEH callee
        // called inside caller's CleanupPad stays conservatively gated).
        let invoke_caller = mb.declare_function(
            "invoke_seh_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(invoke_caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b_clean = fb.create_block();
            fb.switch_to_block(b0);
            let r1 = fb
                .invoke(
                    seh_cleanup_callee,
                    &[x],
                    TypeId::I64,
                    b1,
                    b_clean,
                    None,
                    None,
                )
                .1
                .unwrap();
            fb.switch_to_block(b1);
            let r2 = fb
                .invoke(
                    seh_catch_callee,
                    &[r1],
                    TypeId::I64,
                    b2,
                    b_clean,
                    None,
                    None,
                )
                .1
                .unwrap();
            fb.switch_to_block(b_clean);
            let (_, outer_cp) = fb.cleanup_pad(None, &[]);
            fb.call(drop_b, &[x], TypeId::VOID, None, Some(outer_cp));
            // Calling an SEH callee inside a caller pad must remain gated.
            fb.call(seh_cleanup_callee, &[x], TypeId::I64, None, Some(outer_cp));
            fb.cleanup_ret(outer_cp, None);
            fb.switch_to_block(b2);
            fb.ret(&[r2]);
            fb.finish();
        }

        let mut module = mb.finish();
        for fid in [seh_cleanup_callee, seh_catch_callee, root_caller, invoke_caller] {
            module.defined_func_mut(fid).unwrap().meta.personality = Some(personality);
        }
        module.defined_func_mut(drop_helper).unwrap().meta.linkage = Linkage::Internal;
        module
            .defined_func_mut(seh_cleanup_callee)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        module
            .defined_func_mut(seh_catch_callee)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;

        verify_module(&module).expect("pre-inline Win64 SEH module must verify");
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline Win64 SEH module must verify");

        // drop_helper must have been inlined into seh_cleanup_callee with caller_pad attached.
        let sc = module.defined_func(seh_cleanup_callee).unwrap();
        let sc_calls_drop_helper = (0..sc.blocks.len()).any(|bi| {
            sc.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = sc.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && matches!(
                        sc.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid) if cid == drop_helper
                    )
            })
        });
        assert!(
            !sc_calls_drop_helper,
            "EH-free drop_helper should inline inside CleanupPad with funclet token preserved"
        );

        // root_caller must have inlined both SEH callees.
        let rc = module.defined_func(root_caller).unwrap();
        let rc_has_seh_callee_call = (0..rc.blocks.len()).any(|bi| {
            rc.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = rc.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && matches!(
                        rc.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid)
                            if cid == seh_cleanup_callee || cid == seh_catch_callee
                    )
            })
        });
        assert!(
            !rc_has_seh_callee_call,
            "both Win64 SEH callees should inline at root Call sites"
        );

        // invoke_caller: root Invoke sites inlined, inner CleanupPad call to SEH callee kept gated.
        let ic = module.defined_func(invoke_caller).unwrap();
        let mut root_seh_calls = 0usize;
        let mut pad_seh_calls = 0usize;
        let mut rewired_cleanup_ret = false;
        let mut rewired_catch_switch = false;
        for bi in 0..ic.blocks.len() {
            for iid in ic.block_insts(BlockId::from_usize(bi)) {
                let inst = ic.insts[iid.index()];
                if matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && let Some(cd) = ic.aux_calls.get(inst.aux as usize)
                    && matches!(
                        cd.target,
                        CallTarget::Direct(cid)
                            if cid == seh_cleanup_callee || cid == seh_catch_callee
                    )
                {
                    if cd.funclet.is_some() {
                        pad_seh_calls += 1;
                    } else {
                        root_seh_calls += 1;
                    }
                }
                if inst.op == Opcode::CleanupRet
                    && inst.flags.contains(InstFlags::HAS_UNWIND_DEST)
                {
                    rewired_cleanup_ret = true;
                }
                if inst.op == Opcode::CatchSwitch
                    && let Some(EhAux::CatchSwitch {
                        unwind_dest: Some(_),
                        ..
                    }) = ic.aux_eh.get(inst.aux as usize)
                {
                    rewired_catch_switch = true;
                }
            }
        }
        assert_eq!(root_seh_calls, 0, "root Invoke sites to SEH callees should inline");
        assert_eq!(pad_seh_calls, 1, "SEH callee inside caller CleanupPad must stay gated");
        assert!(
            rewired_cleanup_ret,
            "inlined callee CleanupRet(None) must rewire to caller unwind_bb"
        );
        assert!(
            rewired_catch_switch,
            "inlined callee CatchSwitch(unwind: None) must rewire to caller unwind_bb"
        );
    }

    #[test]
    fn inline_byval_readonly_and_mutated_preserves_semantics_and_sroa_eliminates_copy() {
        use crate::passes::{DseAdcePass, SroaMem2RegPass};
        use crate::pipeline::{FunctionAnalysisCache, FunctionPass};

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let byval_attr = wz_ir::ParamAttrs {
            kind: ParamKind::ByVal {
                size: 16,
                align: 8,
            },
            ext: wz_ir::AbiExt::None,
        };
        let plain_attr = wz_ir::ParamAttrs::default();

        // Read-only ByVal callee: returns s.a + s.b.
        let mut ro_sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Win64);
        ro_sig.param_attrs = vec![byval_attr];
        let mut ro_meta = FunctionMeta::new(target.features);
        ro_meta.linkage = Linkage::Internal;
        let ro_callee = mb.declare_function_with_meta("byval_read", ro_sig, ro_meta);
        {
            let mut fb = mb.build_function(ro_callee);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(p, c8);
            let a = fb.load(p, TypeId::I64, 8);
            let b = fb.load(p1, TypeId::I64, 8);
            let sum = fb.add(a, b);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Mutating ByVal callee: writes s.a = s.a + delta, returns s.a + s.b.
        let mut mut_sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        mut_sig.param_attrs = vec![byval_attr, plain_attr];
        let mut mut_meta = FunctionMeta::new(target.features);
        mut_meta.linkage = Linkage::Internal;
        let mut_callee = mb.declare_function_with_meta("byval_mut", mut_sig, mut_meta);
        {
            let mut fb = mb.build_function(mut_callee);
            let p = fb.param(0);
            let delta = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(p, c8);
            let a = fb.load(p, TypeId::I64, 8);
            let a2 = fb.add(a, delta);
            fb.store(p, a2, 8);
            let a3 = fb.load(p, TypeId::I64, 8);
            let b = fb.load(p1, TypeId::I64, 8);
            let sum = fb.add(a3, b);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Caller stores {x, y} in local slot, calls byval_mut (must NOT affect slot!),
        // then calls byval_read and adds original slot.a to verify untouched original struct.
        let caller = mb.declare_function(
            "byval_caller",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let y = fb.param(1);
            let delta = fb.param(2);
            let slot = fb.create_slot(16, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p = fb.addr_of_slot(slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(p, c8);
            fb.store(p, x, 8);
            fb.store(p1, y, 8);
            let m = fb.call(mut_callee, &[p, delta], TypeId::I64, None, None).unwrap();
            let r = fb.call(ro_callee, &[p], TypeId::I64, None, None).unwrap();
            let orig_x = fb.load(p, TypeId::I64, 8);
            let s1 = fb.add(m, r);
            let out = fb.add(s1, orig_x);
            fb.ret(&[out]);
            fb.finish();
        }

        // Read-only caller passing external pointer (verifies SROA+DSE removes the ByVal copy!).
        let ro_caller = mb.declare_function(
            "byval_ro_ext_caller",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(ro_caller);
            let ext_p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb.call(ro_callee, &[ext_p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).expect("pre-inline ByVal module must verify");

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).expect("post-inline ByVal module must verify");

        // Verify caller's original struct is untouched on mutation:
        // m = (x + delta) + y = 130, r = x + y = 30, orig_x = x = 10 => out = 170.
        // (Note: wz_ir::Interpreter does not copy ByVal params on direct calls, so we verify
        // the exact ABI result on the post-inline module directly.)
        let mut interp = wz_ir::Interpreter::new(&after, InterpConfig::default());
        let outcome = interp
            .run(
                caller,
                &[
                    InterpValue::i64(10),
                    InterpValue::i64(20),
                    InterpValue::i64(100),
                ],
            )
            .unwrap();
        assert_eq!(
            outcome.status,
            wz_ir::InterpStatus::Returned(vec![InterpValue::i64(170)]),
            "mutating inlined ByVal struct must leave caller's original struct untouched"
        );

        for fid in [caller, ro_caller] {
            let cf = after.defined_func(fid).unwrap();
            let has_call = (0..cf.blocks.len()).any(|bi| {
                cf.block_insts(BlockId::from_usize(bi))
                    .any(|iid| cf.insts[iid.index()].op == Opcode::Call)
            });
            assert!(!has_call, "ByVal callee should be inlined in {fid}");
        }

        // Run SROA + DSE on `ro_caller` and `caller`: Memcpy from ByVal copy must vanish!
        for fid in [caller, ro_caller] {
            let f = after.defined_func_mut(fid).unwrap();
            let mut fc = FunctionAnalysisCache::new();
            SroaMem2RegPass.run(f, None, &cfg, &mut fc).unwrap();
            fc.invalidate(PreservedAnalyses::NONE);
            DseAdcePass.run(f, None, &cfg, &mut fc).unwrap();
            let has_memcpy = (0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy)
            });
            assert!(
                !has_memcpy,
                "SROA+DSE should eliminate ByVal Memcpy in {fid}"
            );
        }
    }

    #[test]
    fn inline_seh_rejects_mismatched_personality_and_propagates_missing_personality() {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let pers_a = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let pers_b = mb.declare_extern(
            "__gxx_personality_seh0",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let ext_throw = mb.declare_extern(
            "ext_may_throw_p",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let callee = mb.declare_function("seh_callee_a", vec![], vec![], CallingConv::Win64);
        {
            let mut fb = mb.build_function(callee);
            let bb0 = fb.create_block();
            let norm = fb.create_block();
            let pad_bb = fb.create_block();
            fb.switch_to_block(bb0);
            fb.invoke(ext_throw, &[], TypeId::VOID, norm, pad_bb, None, None);
            fb.switch_to_block(norm);
            fb.ret(&[]);
            fb.switch_to_block(pad_bb);
            let (_, cp) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(cp, None);
            fb.finish();
        }
        let caller_mismatch =
            mb.declare_function("caller_pers_b", vec![], vec![], CallingConv::Win64);
        {
            let mut fb = mb.build_function(caller_mismatch);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let _ = fb.call(callee, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let caller_none =
            mb.declare_function("caller_pers_none", vec![], vec![], CallingConv::Win64);
        {
            let mut fb = mb.build_function(caller_none);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let _ = fb.call(callee, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.defined_func_mut(callee).unwrap().meta.personality = Some(pers_a);
        module
            .defined_func_mut(caller_mismatch)
            .unwrap()
            .meta
            .personality = Some(pers_b);
        verify_module(&module).expect("pre-inline SEH personality module must verify");

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline SEH personality module must verify");

        let mismatch_f = module.defined_func(caller_mismatch).unwrap();
        let mismatch_still_calls = (0..mismatch_f.blocks.len()).any(|bi| {
            mismatch_f
                .block_insts(BlockId::from_usize(bi))
                .any(|iid| mismatch_f.insts[iid.index()].op == Opcode::Call)
        });
        assert!(
            mismatch_still_calls,
            "SEH callee with mismatched personality must NOT be inlined"
        );

        let none_f = module.defined_func(caller_none).unwrap();
        assert_eq!(
            none_f.meta.personality,
            Some(pers_a),
            "callee SEH personality must propagate when caller personality is None"
        );
        let none_inlined = !(0..none_f.blocks.len()).any(|bi| {
            none_f
                .block_insts(BlockId::from_usize(bi))
                .any(|iid| none_f.insts[iid.index()].op == Opcode::Call)
        });
        assert!(
            none_inlined,
            "SEH callee should inline into personality-free caller and propagate personality"
        );
    }

    #[test]
    fn inline_inlines_mutual_scc_wrapper_once_and_skips_cold_callee_into_hot_caller() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let cold_err = mb.declare_function(
            "cold_err_handler",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cold_err);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, c1);
            fb.ret(&[r]);
            fb.finish();
        }

        // Mutually recursive SCC: `a` calls `b`, `b` calls `a` (plus `a` calls `cold_err`).
        let fa = mb.declare_function("scc_a", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let fb_id =
            mb.declare_function("scc_b", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fa);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_base = fb.create_block();
            let b_rec = fb.create_block();
            fb.switch_to_block(b0);
            let z = fb.const_int(TypeId::I64, 0);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, x, z);
            fb.branch(is_z, b_base, b_rec);
            fb.switch_to_block(b_base);
            let er = fb.call(cold_err, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[er]);
            fb.switch_to_block(b_rec);
            let r = fb.call(fb_id, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fb_id);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let xm1 = fb.sub(x, c1);
            let r = fb.call(fa, &[xm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        after.defined_func_mut(cold_err).unwrap().meta.cold = true;
        verify_module(&after).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).unwrap();

        crate::diff_check_module(
            &before,
            &after,
            fa,
            &[wz_ir::InterpValue::i64(4)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();

        let fa_fn = after.defined_func(fa).unwrap();
        let callees: Vec<FuncId> = (0..fa_fn.blocks.len())
            .flat_map(|bi| fa_fn.block_insts(BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = fa_fn.insts[iid.index()];
                (inst.op == Opcode::Call).then(|| match fa_fn.aux_calls[inst.aux as usize].target {
                    CallTarget::Direct(cid) => Some(cid),
                    _ => None,
                })?
            })
            .collect();
        assert!(
            !callees.contains(&fb_id),
            "mutual-SCC wrapper `scc_b` must be inlined into `scc_a`"
        );
        assert!(
            callees.contains(&fa),
            "self-recursive call back to `scc_a` must remain a direct call"
        );
        assert!(
            callees.contains(&cold_err),
            "`#[cold]` callee `cold_err_handler` must NOT be inlined into non-cold caller"
        );
    }

    #[test]
    fn inline_callee_with_tail_call_into_call_and_invoke_callers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );

        // Leaf target that stays un-inlined (`no_inline`) so we verify TailCall -> Call/Invoke.
        let leaf_scalar = mb.declare_function(
            "leaf_scalar",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(leaf_scalar);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c10 = fb.const_int(TypeId::I64, 10);
            let res = fb.add(x, c10);
            fb.ret(&[res]);
            fb.finish();
        }
        mb.module_mut()
            .defined_func_mut(leaf_scalar)
            .unwrap()
            .meta
            .no_inline = true;

        let leaf_pair = mb.declare_function(
            "leaf_pair",
            vec![TypeId::I64],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(leaf_pair);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let a = fb.add(x, c1);
            let b = fb.add(x, c2);
            fb.ret(&[a, b]);
            fb.finish();
        }
        mb.module_mut()
            .defined_func_mut(leaf_pair)
            .unwrap()
            .meta
            .no_inline = true;

        // Callee mixing Return and TailCall for scalar return.
        let tail_scalar = mb.declare_function(
            "tail_scalar_callee",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(tail_scalar);
            let x = fb.param(0);
            let take_tail = fb.param(1);
            let b0 = fb.create_block();
            let b_tail = fb.create_block();
            let b_ret = fb.create_block();
            fb.switch_to_block(b0);
            fb.branch(take_tail, b_tail, b_ret);
            fb.switch_to_block(b_tail);
            let c5 = fb.const_int(TypeId::I64, 5);
            let arg = fb.add(x, c5);
            fb.tail_call(leaf_scalar, &[arg], None);
            fb.switch_to_block(b_ret);
            fb.ret(&[x]);
            fb.finish();
        }

        // Callee with pair-returning TailCall.
        let tail_pair = mb.declare_function(
            "tail_pair_callee",
            vec![TypeId::I64],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(tail_pair);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.tail_call(leaf_pair, &[x], None);
            fb.finish();
        }

        let pair_ty = TypeId::pair(TypeId::I64, TypeId::I64).unwrap();

        // Caller 1: normal `Call` sites to both tail-calling callees.
        let call_caller = mb.declare_function(
            "call_site_caller",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(call_caller);
            let x = fb.param(0);
            let flag = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb
                .call(tail_scalar, &[x, flag], TypeId::I64, None, None)
                .unwrap();
            let p = fb
                .call(tail_pair, &[s], pair_ty, None, None)
                .unwrap();
            let p0 = fb.extract_result(p, 0);
            let p1 = fb.extract_result(p, 1);
            let sum = fb.add(p0, p1);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Caller 2: `Invoke` sites to both tail-calling callees.
        let mut imeta = FunctionMeta::new(target.features);
        imeta.personality = Some(personality);
        let invoke_caller = mb.declare_function_with_meta(
            "invoke_site_caller",
            Signature::new(
                vec![TypeId::I64, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            imeta,
        );
        {
            let mut fb = mb.build_function(invoke_caller);
            let x = fb.param(0);
            let flag = fb.param(1);
            let b0 = fb.create_block();
            let b_n1 = fb.create_block();
            let b_n2 = fb.create_block();
            let b_lp = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb
                .invoke(tail_scalar, &[x, flag], TypeId::I64, b_n1, b_lp, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_n1);
            let p = fb
                .invoke(tail_pair, &[s], pair_ty, b_n2, b_lp, None, None)
                .1
                .unwrap();
            fb.switch_to_block(b_n2);
            let p0 = fb.extract_result(p, 0);
            let p1 = fb.extract_result(p, 1);
            let sum = fb.add(p0, p1);
            fb.ret(&[sum]);
            fb.switch_to_block(b_lp);
            let (_, exn) = fb.landingpad(TypeId::I64, personality, true, vec![]);
            fb.resume(exn);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).expect("pre-inline TailCall module must verify");

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).expect("post-inline TailCall module must verify");

        for caller_fid in [call_caller, invoke_caller] {
            let cf = after.defined_func(caller_fid).unwrap();
            for bi in 0..cf.blocks.len() {
                for iid in cf.block_insts(BlockId::from_usize(bi)) {
                    let inst = cf.insts[iid.index()];
                    if matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall)
                        && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                    {
                        assert!(
                            cid != tail_scalar && cid != tail_pair,
                            "TailCall callee {cid} should have been inlined into {caller_fid}"
                        );
                    }
                }
            }
            for (x_val, flag_val) in [(7i64, true), (7, false), (-3, true)] {
                diff_check_module(
                    &before,
                    &after,
                    caller_fid,
                    &[InterpValue::i64(x_val), InterpValue::bool_val(flag_val)],
                    InterpConfig::default(),
                )
                .expect("inlined TailCall must preserve exact runtime semantics");
            }
        }
    }

    #[test]
    fn inline_lowers_void_tailcall_without_allocating_void_result() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sink = mb.declare_extern(
            "void_sink",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
        );
        let tail_void = mb.declare_function(
            "tail_void",
            vec![TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(tail_void);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.param(0);
            fb.tail_call(sink, &[x], None);
            fb.finish();
        }
        let caller = mb.declare_function(
            "caller_void_tail",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.param(0);
            let _ = fb.call(tail_void, &[x], TypeId::VOID, None, None);
            fb.ret(&[x]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("pre-inline void TailCall must verify");
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("inlined void TailCall must verify without VOID result");
    }

    #[test]
    fn inline_local_constructor_only_with_constant_inputs() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut meta = FunctionMeta::new(target.features);
        meta.inline_hint = true;
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        )
        .with_param_attrs(vec![
            wz_ir::ParamAttrs::SRET,
            wz_ir::ParamAttrs::PLAIN,
            wz_ir::ParamAttrs::PLAIN,
        ]);
        let ctor = mb.declare_function_with_meta("construct", sig, meta);
        {
            let mut fb = mb.build_function(ctor);
            let out = fb.param(0);
            let x = fb.param(1);
            let mut y = fb.param(2);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            // Above the normal cost limit at a shared, non-hot call site.
            for _ in 0..110 {
                y = fb.add(y, x);
            }
            fb.store(out, y, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "use_values",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let runtime = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let p = fb.addr_of_slot(slot);
            let c = fb.const_int(TypeId::I64, 3);
            let mut total = c;
            for input in [runtime, c, runtime] {
                fb.call(ctor, &[p, c, input], TypeId::VOID, None, None);
                let value = fb.load(p, TypeId::I64, 8);
                total = fb.add(total, value);
            }
            fb.ret(&[total]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        InlinePass
            .run(&mut module, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(caller).unwrap();
        let calls: Vec<_> = (0..f.blocks.len())
            .flat_map(|i| f.block_insts(BlockId::from_usize(i)))
            .map(|i| &f.insts[i.index()])
            .filter(|inst| inst.op == Opcode::Call)
            .collect();
        assert_eq!(calls.len(), 2);
        for inst in calls {
            let arg = ValueId::new(call_arg_operands(f, inst)[2]);
            assert!(const_int_of(f, arg).is_none());
        }
    }

    #[test]
    fn inline_aggressive_inlines_dual_caller_leaf_sret_but_not_non_leaf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_ext = mb.declare_extern(
            "opaque_side_effect",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        // Leaf helper (~160 cost insts -> base cost 640 > 320 default Aggressive budget, <= 1400).
        let leaf_sret = mb.declare_function(
            "leaf_to_decimal_like",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(leaf_sret);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let is_normal = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..160 {
                acc = fb.add(acc, c1);
            }
            let z = fb.cast(Opcode::ZExt, is_normal, TypeId::I64);
            let res = fb.add(acc, z);
            fb.store(out_ptr, res, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // Identical-sized non-leaf helper (has 1 call -> must NOT get leaf bonus).
        let non_leaf_sret = mb.declare_function(
            "non_leaf_same_size",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(non_leaf_sret);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let is_normal = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = fb.call(helper_ext, &[x], TypeId::I64, None, None).unwrap();
            for _ in 0..159 {
                acc = fb.add(acc, c1);
            }
            let z = fb.cast(Opcode::ZExt, is_normal, TypeId::I64);
            let res = fb.add(acc, z);
            fb.store(out_ptr, res, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller calls each helper twice inside a hot loop (so `call_site_tier == Tier::Hot`
        // and `caller_site_count == 2`, exercising the dual-caller `-O3` leaf bonus without
        // triggering non-loop `Tier::Default` multi-site bloat).
        let caller = mb.declare_function(
            "caller_dual_sret",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (iv_inst, iv) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_inst, acc_phi) = fb.phi(TypeId::I64, &[(entry, x)]);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            let t = fb.const_int(TypeId::I1, 1);
            let f = fb.const_int(TypeId::I1, 0);
            fb.call(leaf_sret, &[p0, acc_phi, t], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.call(leaf_sret, &[p0, a, f], TypeId::VOID, None, None);
            let b = fb.load(p0, TypeId::I64, 8);
            fb.call(non_leaf_sret, &[p1, acc_phi, t], TypeId::VOID, None, None);
            let c = fb.load(p1, TypeId::I64, 8);
            fb.call(non_leaf_sret, &[p1, c, f], TypeId::VOID, None, None);
            let d = fb.load(p1, TypeId::I64, 8);
            let sum = fb.add(b, d);
            let next_iv = fb.add(iv, one);
            fb.add_phi_incoming(iv_inst, loop_bb, next_iv);
            fb.add_phi_incoming(acc_inst, loop_bb, sum);
            let keep = fb.icmp(ICmpPred::Ult, next_iv, x);
            fb.branch(keep, loop_bb, exit);

            fb.switch_to_block(exit);
            fb.ret(&[sum]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
        verify_module(&after).expect("post-inline module must verify");

        let cf = after.defined_func(caller).unwrap();
        let mut leaf_calls = 0usize;
        let mut non_leaf_calls = 0usize;
        for bi in 0..cf.blocks.len() {
            for iid in cf.block_insts(BlockId::from_usize(bi)) {
                let inst = cf.insts[iid.index()];
                if inst.op == Opcode::Call
                    && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                {
                    if cid == leaf_sret {
                        leaf_calls += 1;
                    } else if cid == non_leaf_sret {
                        non_leaf_calls += 1;
                    }
                }
            }
        }
        assert_eq!(
            leaf_calls, 0,
            "dual-caller leaf StackSlot/const helper must inline under -O3"
        );
        assert_eq!(
            non_leaf_calls, 2,
            "dual-caller non-leaf helper of same size must NOT receive leaf bonus"
        );
    }

    #[test]
    fn inline_aggressive_cold_call_only_helper_gets_leaf_bonus_and_hot_call_does_not() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_ext = mb.declare_extern(
            "opaque_slow_path",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        let build_helper = |mb: &mut ModuleBuilder, name: &str, cold_slow_block: bool| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::PTR, TypeId::I64, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let take_slow = fb.param(2);
            let entry = fb.create_block();
            let slow = fb.create_block();
            let fast = fb.create_block();
            if cold_slow_block {
                fb.set_block_cold(slow, true);
            }
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            // 70 hot adds (<= 80 non-cold insts) + 120 cold adds => cost ~400 > 320 Default threshold.
            for _ in 0..70 {
                acc = fb.add(acc, c1);
            }
            fb.branch(take_slow, slow, fast);

            fb.switch_to_block(slow);
            let mut s_acc = acc;
            for _ in 0..120 {
                s_acc = fb.add(s_acc, c1);
            }
            let r = fb.call(helper_ext, &[s_acc], TypeId::I64, None, None).unwrap();
            fb.store(out_ptr, r, 8);
            fb.ret(&[]);

            fb.switch_to_block(fast);
            fb.store(out_ptr, acc, 8);
            fb.ret(&[]);
            fb.finish();
            fid
        };

        let cold_only = build_helper(&mut mb, "cold_call_only_helper", true);
        let non_cold = build_helper(&mut mb, "non_cold_call_helper", false);

        let caller = mb.declare_function(
            "caller_cold_vs_hot_call",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (iv_inst, iv) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_inst, acc_phi) = fb.phi(TypeId::I64, &[(entry, x)]);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            let t = fb.const_int(TypeId::I1, 1);
            let f = fb.const_int(TypeId::I1, 0);
            fb.call(cold_only, &[p0, acc_phi, f], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.call(cold_only, &[p0, a, t], TypeId::VOID, None, None);
            let b = fb.load(p0, TypeId::I64, 8);
            fb.call(non_cold, &[p1, acc_phi, f], TypeId::VOID, None, None);
            let c = fb.load(p1, TypeId::I64, 8);
            fb.call(non_cold, &[p1, c, t], TypeId::VOID, None, None);
            let d = fb.load(p1, TypeId::I64, 8);
            let sum = fb.add(b, d);
            let next_iv = fb.add(iv, one);
            fb.add_phi_incoming(iv_inst, loop_bb, next_iv);
            fb.add_phi_incoming(acc_inst, loop_bb, sum);
            let keep = fb.icmp(ICmpPred::Ult, next_iv, x);
            fb.branch(keep, loop_bb, exit);

            fb.switch_to_block(exit);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline module must verify");

        let cf = module.defined_func(caller).unwrap();
        let mut cold_only_calls = 0usize;
        let mut non_cold_calls = 0usize;
        for bi in 0..cf.blocks.len() {
            for iid in cf.block_insts(BlockId::from_usize(bi)) {
                let inst = cf.insts[iid.index()];
                if inst.op == Opcode::Call
                    && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                {
                    if cid == cold_only {
                        cold_only_calls += 1;
                    } else if cid == non_cold {
                        non_cold_calls += 1;
                    }
                }
            }
        }
        assert_eq!(
            cold_only_calls, 0,
            "helper whose only Call is inside a cold block must get leaf-helper bonus under -O3"
        );
        assert_eq!(
            non_cold_calls, 2,
            "identical helper with a non-cold Call must NOT get leaf-helper bonus"
        );
    }

    #[test]
    fn inline_aggressive_small_hot_cold_call_helper_inlines_at_three_hot_sites() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_ext = mb.declare_extern(
            "opaque_cold_fail",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        let build_helper = |mb: &mut ModuleBuilder, name: &str, hot_adds: usize, cold_adds: usize| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::PTR, TypeId::I64, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let take_slow = fb.param(2);
            let entry = fb.create_block();
            let slow = fb.create_block();
            let fast = fb.create_block();
            fb.set_block_cold(slow, true);

            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..hot_adds {
                acc = fb.add(acc, c1);
            }
            fb.branch(take_slow, slow, fast);

            fb.switch_to_block(slow);
            let mut s_acc = acc;
            for _ in 0..cold_adds {
                s_acc = fb.add(s_acc, c1);
            }
            let r = fb.call(helper_ext, &[s_acc], TypeId::I64, None, None).unwrap();
            fb.store(out_ptr, r, 8);
            fb.ret(&[]);

            fb.switch_to_block(fast);
            fb.store(out_ptr, acc, 8);
            fb.ret(&[]);
            fb.finish();
            fid
        };

        // ~70 non-cold insts (<= 80) + ~340 cold insts => total ~415 (<= 450), cost ~608 > 550.
        let small_hot = build_helper(&mut mb, "small_hot_cold_call", 65, 340);
        // ~160 non-cold insts (> 80) + cold call => total ~170 (<= 450), cost ~624 > 550.
        let big_hot = build_helper(&mut mb, "big_hot_cold_call", 155, 2);

        let caller = mb.declare_function(
            "caller_hot_loop_three_sites",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let n = fb.param(0);
            let flag = fb.param(1);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let mut v0 = acc;
            for _ in 0..3 {
                fb.call(small_hot, &[p0, v0, flag], TypeId::VOID, None, None);
                v0 = fb.load(p0, TypeId::I64, 8);
            }
            let mut v1 = v0;
            for _ in 0..3 {
                fb.call(big_hot, &[p1, v1, flag], TypeId::VOID, None, None);
                v1 = fb.load(p1, TypeId::I64, 8);
            }
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, v1);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline module must verify");

        let cf = module.defined_func(caller).unwrap();
        let mut small_calls = 0usize;
        let mut big_calls = 0usize;
        for bi in 0..cf.blocks.len() {
            for iid in cf.block_insts(BlockId::from_usize(bi)) {
                let inst = cf.insts[iid.index()];
                if inst.op == Opcode::Call
                    && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
                {
                    if cid == small_hot {
                        small_calls += 1;
                    } else if cid == big_hot {
                        big_calls += 1;
                    }
                }
            }
        }
        assert_eq!(
            small_calls, 0,
            "small hot helper (<= 80 non-cold insts, 3 Hot call sites) must inline under -O3"
        );
        assert_eq!(
            big_calls, 3,
            "larger helper (> 80 non-cold insts, 3 Hot call sites) must NOT inline under -O3"
        );
    }

    #[test]
    fn inline_aggressive_blocks_large_bonuses_in_recursive_and_cold_callers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_leaf = |mb: &mut ModuleBuilder, name: &str, linkage: Linkage, adds: usize| {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = linkage;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..adds {
                acc = fb.add(acc, c1);
            }
            fb.store(out_ptr, acc, 8);
            fb.ret(&[]);
            fb.finish();
            fid
        };

        // ~160 non-cold insts (> 60): base cost ~640 > 320 Default threshold, <= 1400.
        let leaf_shared = build_leaf(&mut mb, "number_serialize_like", Linkage::External, 160);
        let leaf_scc = build_leaf(&mut mb, "scc_leaf_like", Linkage::External, 160);
        let leaf_cold_single =
            build_leaf(&mut mb, "cold_single_linkonce", Linkage::LinkOnceOdr, 160);
        let leaf_rec_single =
            build_leaf(&mut mb, "rec_single_linkonce", Linkage::LinkOnceOdr, 160);
        let leaf_cold_dual = build_leaf(&mut mb, "cold_dual_leaf", Linkage::External, 160);

        // Tiny helper (45 non-cold insts <= 60 + 180 cold insts => cost ~360 > 320 Default).
        let tiny_rec_leaf = mb.declare_function(
            "tiny_rec_cold_tail",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(tiny_rec_leaf);
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            let slow_flag = fb.param(2);
            let entry = fb.create_block();
            let slow = fb.create_block();
            let fast = fb.create_block();
            fb.set_block_cold(slow, true);
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..45 {
                acc = fb.add(acc, c1);
            }
            fb.branch(slow_flag, slow, fast);
            fb.switch_to_block(slow);
            let mut s_acc = acc;
            for _ in 0..180 {
                s_acc = fb.add(s_acc, c1);
            }
            fb.store(out_ptr, s_acc, 8);
            fb.ret(&[]);
            fb.switch_to_block(fast);
            fb.store(out_ptr, acc, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // 1. Self-recursive caller: must skip 1400/800 bonuses for > 60 non-cold inst helpers,
        //    while still granting the 1400 bonus for <= 60 non-cold inst helpers.
        let rec_caller = mb.declare_function(
            "self_recursive_caller",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(rec_caller);
            let n = fb.param(0);
            let flag = fb.param(1);
            let s0 = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(entry);
            let p0 = fb.addr_of_slot(s0);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, base, rec);

            fb.switch_to_block(base);
            fb.call(leaf_shared, &[p0, n], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.call(leaf_rec_single, &[p0, a], TypeId::VOID, None, None);
            let b = fb.load(p0, TypeId::I64, 8);
            fb.call(tiny_rec_leaf, &[p0, b, flag], TypeId::VOID, None, None);
            let c = fb.load(p0, TypeId::I64, 8);
            fb.ret(&[c]);

            fb.switch_to_block(rec);
            let nm1 = fb.sub(n, one);
            let r = fb.call(rec_caller, &[nm1, flag], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // 2. Mutual SCC of size 2: `scc_x` calls `scc_y` and `leaf_scc`, `scc_y` calls `scc_x`.
        let scc_x = mb.declare_function(
            "mutual_scc_x",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let scc_y = mb.declare_function(
            "mutual_scc_y",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(scc_x);
            let n = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(entry);
            let p0 = fb.addr_of_slot(s0);
            let z = fb.const_zero(TypeId::I64);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            fb.call(leaf_scc, &[p0, n], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.ret(&[a]);
            fb.switch_to_block(rec);
            let r = fb.call(scc_y, &[n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(scc_y);
            let n = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            let nm1 = fb.sub(n, one);
            let r = fb.call(scc_x, &[nm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // 3. Non-recursive non-cold caller: DOES get the 1400 bonus for the exact same callees.
        let non_rec_caller = mb.declare_function(
            "non_recursive_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(non_rec_caller);
            let x = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (iv_inst, iv) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_inst, acc_phi) = fb.phi(TypeId::I64, &[(entry, x)]);
            let p0 = fb.addr_of_slot(s0);
            fb.call(leaf_shared, &[p0, acc_phi], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.call(leaf_scc, &[p0, a], TypeId::VOID, None, None);
            let b = fb.load(p0, TypeId::I64, 8);
            fb.call(leaf_cold_dual, &[p0, b], TypeId::VOID, None, None);
            let c = fb.load(p0, TypeId::I64, 8);
            let next_iv = fb.add(iv, one);
            fb.add_phi_incoming(iv_inst, loop_bb, next_iv);
            fb.add_phi_incoming(acc_inst, loop_bb, c);
            let keep = fb.icmp(ICmpPred::Ult, next_iv, x);
            fb.branch(keep, loop_bb, exit);

            fb.switch_to_block(exit);
            fb.ret(&[c]);
            fb.finish();
        }

        // 4. Cold caller: must NOT receive 1400/800 bonuses even when `cold_tier_enabled == false`.
        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        let cold_caller = mb.declare_function_with_meta(
            "cold_drop_or_error_caller",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_caller);
            let x = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p0 = fb.addr_of_slot(s0);
            fb.call(leaf_cold_dual, &[p0, x], TypeId::VOID, None, None);
            let a = fb.load(p0, TypeId::I64, 8);
            fb.call(leaf_cold_single, &[p0, a], TypeId::VOID, None, None);
            let b = fb.load(p0, TypeId::I64, 8);
            fb.ret(&[b]);
            fb.finish();
        }

        let mut module = mb.finish();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        cfg.cold_tier_enabled = false;
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline module must verify");

        let count_direct_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };

        assert_eq!(
            count_direct_calls(rec_caller, leaf_shared),
            1,
            "self-recursive caller must NOT get 1400 bonus for > 60 non-cold inst leaf callee"
        );
        assert_eq!(
            count_direct_calls(rec_caller, leaf_rec_single),
            1,
            "self-recursive caller must NOT get 800 bonus for > 60 non-cold inst single-caller callee"
        );
        assert_eq!(
            count_direct_calls(rec_caller, tiny_rec_leaf),
            0,
            "self-recursive caller SHOULD still inline <= 60 non-cold inst helper"
        );
        assert_eq!(
            count_direct_calls(scc_x, leaf_scc),
            1,
            "mutual-SCC caller must NOT get 1400 bonus for > 60 non-cold inst leaf callee"
        );
        assert_eq!(
            count_direct_calls(non_rec_caller, leaf_shared),
            0,
            "non-recursive caller MUST get 1400 bonus for dual-caller leaf callee"
        );
        assert_eq!(
            count_direct_calls(non_rec_caller, leaf_scc),
            0,
            "non-recursive caller MUST get 1400 bonus for dual-caller leaf callee (SCC pair)"
        );
        assert_eq!(
            count_direct_calls(non_rec_caller, leaf_cold_dual),
            0,
            "non-recursive caller MUST get 1400 bonus for dual-caller leaf callee (cold pair)"
        );
        assert_eq!(
            count_direct_calls(cold_caller, leaf_cold_dual),
            1,
            "cold caller must NOT get 1400 bonus even with cold_tier_enabled == false"
        );
        assert_eq!(
            count_direct_calls(cold_caller, leaf_cold_single),
            1,
            "cold caller must NOT get 800 bonus even with cold_tier_enabled == false"
        );
    }

    #[test]
    fn inline_respects_tightened_same_scc_cap_384() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let fa = mb.declare_function(
            "big_scc_a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let fb_id = mb.declare_function(
            "big_scc_b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fa);
            let x = fb.param(0);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, x, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            fb.ret(&[z]);
            fb.switch_to_block(rec);
            let r = fb.call(fb_id, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fb_id);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            // ~400 live insts: exceeds MAX_SAME_SCC_INLINED_INSTS (384), below old cap (1024).
            let mut acc = x;
            for _ in 0..400 {
                acc = fb.add(acc, c1);
            }
            let r = fb.call(fa, &[acc], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).expect("post-inline module must verify");

        let fa_fn = module.defined_func(fa).unwrap();
        let still_calls_fb = (0..fa_fn.blocks.len()).any(|bi| {
            fa_fn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = fa_fn.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        fa_fn.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid) if cid == fb_id
                    )
            })
        });
        assert!(
            still_calls_fb,
            "mutual-SCC callee exceeding 384 live insts must NOT inline into same SCC"
        );
    }

    #[test]
    fn inlining_into_invoke_keeps_nounwind_calls_plain_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let panic_cleanup = mb.declare_extern(
            "core::panicking::panic_in_cleanup",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let callee = mb.declare_function(
            "cleanup_helper",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let p = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let sz = fb.const_int(TypeId::I64, 8);
            let al = fb.const_int(TypeId::I64, 8);
            fb.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            fb.call(panic_cleanup, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let caller = mb.declare_function_with_meta(
            "caller_invoke",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(caller);
            let p = fb.param(0);
            let entry = fb.create_block();
            let normal = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(callee, &[p], TypeId::VOID, normal, unwind, None, None);
            fb.switch_to_block(normal);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(caller).unwrap();
        let count_op = |op: Opcode| -> usize {
            (0..f.blocks.len())
                .map(|bi| {
                    f.block_insts(BlockId::from_usize(bi))
                        .filter(|&iid| f.insts[iid.index()].op == op)
                        .count()
                })
                .sum()
        };
        assert_eq!(
            count_op(Opcode::Invoke),
            0,
            "nounwind direct calls (__rust_dealloc, panic_in_cleanup) must stay plain Calls when inlined into an Invoke"
        );
        assert_eq!(count_op(Opcode::Call), 2);
        assert_eq!(f.meta.personality, None);
    }

    #[test]
    fn inline_into_invoke_uses_effects_lazily_when_not_pre_cached() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );

        // Defined non-leaf nounwind chain (`mid_nounwind` calls `leaf_nounwind`).
        // Because `mid_nounwind` contains a `Call`, `is_direct_leaf_nounwind` returns false;
        // only lazily computing `analyses.effects(module)` proves it is `nounwind`.
        let mut no_inline_meta = FunctionMeta::new(target.features);
        no_inline_meta.no_inline = true;
        let leaf_nounwind = mb.declare_function_with_meta(
            "leaf_nounwind",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            no_inline_meta.clone(),
        );
        {
            let mut fb = mb.build_function(leaf_nounwind);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, c1);
            fb.ret(&[r]);
            fb.finish();
        }
        let mid_nounwind = mb.declare_function_with_meta(
            "mid_nounwind",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            no_inline_meta,
        );
        {
            let mut fb = mb.build_function(mid_nounwind);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.call(leaf_nounwind, &[x], TypeId::I64, None, None).unwrap();
            let c2 = fb.const_int(TypeId::I64, 2);
            let r = fb.add(v, c2);
            fb.ret(&[r]);
            fb.finish();
        }
        let outer_callee = mb.declare_function(
            "outer_nounwind_wrapper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(outer_callee);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.call(mid_nounwind, &[x], TypeId::I64, None, None).unwrap();
            let c3 = fb.const_int(TypeId::I64, 3);
            let r = fb.add(v, c3);
            fb.ret(&[r]);
            fb.finish();
        }

        // Unrelated caller processed first so `any_inlined` is already true before the Invoke.
        let prep_leaf = mb.declare_function(
            "prep_leaf",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prep_leaf);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, c1);
            fb.ret(&[r]);
            fb.finish();
        }
        let prep_caller = mb.declare_function(
            "prep_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prep_caller);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(prep_leaf, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut cmeta = FunctionMeta::new(target.features);
        cmeta.personality = Some(pers);
        let caller = mb.declare_function_with_meta(
            "caller_invoke_no_precached_effects",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            cmeta,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let entry = fb.create_block();
            let normal = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            let r = fb
                .invoke(outer_callee, &[x], TypeId::I64, normal, unwind, None, None)
                .1
                .unwrap();
            fb.switch_to_block(normal);
            fb.ret(&[r]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        assert!(cache.effects_if_cached().is_none());
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        assert!(cache.effects_if_cached().is_some());
        verify_module(&module).unwrap();

        let f = module.defined_func(caller).unwrap();
        let count_op = |op: Opcode| -> usize {
            (0..f.blocks.len())
                .map(|bi| {
                    f.block_insts(BlockId::from_usize(bi))
                        .filter(|&iid| f.insts[iid.index()].op == op)
                        .count()
                })
                .sum()
        };
        assert_eq!(
            count_op(Opcode::Invoke),
            0,
            "non-leaf defined nounwind callee must remain a plain Call when effects were not pre-cached"
        );
        assert_eq!(count_op(Opcode::Call), 1);
        assert_eq!(f.meta.personality, None);
    }

    #[test]
    fn inline_skips_drop_glue_with_calls_in_cold_pads_and_large_callers() {
        // Check drop_glue / Drop::drop symbol recognition and negative guards.
        assert!(is_drop_glue_name("core::ptr::drop_in_place<Vec<u8>>"));
        assert!(is_drop_glue_name(
            "_ZN68_$LT$alloc..raw_vec..RawVec$LT$u8$GT$$u20$as$u20$core..ops..drop..Drop$GT$4drop17h0123456789abcdefE"
        ));
        assert!(is_drop_glue_name(
            "_RNvXMs0_NtC123_5alloc7raw_vecINtB5_6RawVecuENtNtNtC456_4core3ops4drop4Drop4drop"
        ));
        assert!(is_drop_glue_name(
            "_RNvMs0_NtC123_5alloc7raw_vec11RawVecInner4drop17habcd"
        ));
        assert!(is_drop_glue_name("_RNvMs0_NtC123_5alloc3vecINtB5_3VecuE4drop"));
        assert!(is_drop_glue_name("_RNvMs0_NtC123_5alloc5boxedINtB5_3BoxuE4drop"));
        assert!(is_drop_glue_name("_RNvMs0_NtC123_5alloc6string6String4drop"));
        assert!(is_drop_glue_name("alloc::raw_vec::RawVec<u8>::drop"));
        assert!(is_drop_glue_name("std::collections::btree::map::BTreeMap<u8, u8>::drop"));
        assert!(is_drop_glue_name("std::collections::hash::map::HashMap<u8, u8>::drop"));
        assert!(!is_drop_glue_name("drop_helper"));
        assert!(!is_drop_glue_name("alloc::raw_vec::RawVec<u8>::reserve"));
        assert!(!is_drop_glue_name("alloc::vec::Vec<u8>::drop_slow"));
        assert!(!is_drop_glue_name("Parser::drop_prefix"));
        assert!(!is_drop_glue_name("_RNvC123_3foo14drop_something"));

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );

        let build_raw_vec_drop = |mb: &mut ModuleBuilder, name: &str, always_inline: bool| {
            let mut meta = FunctionMeta::new(target.features);
            meta.always_inline = always_inline;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let sz = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = sz;
            for _ in 0..20 {
                acc = fb.add(acc, c1);
            }
            let al = fb.const_int(TypeId::I64, 8);
            fb.call(dealloc, &[p, acc, al], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
            fid
        };

        let raw_vec_drop = build_raw_vec_drop(
            &mut mb,
            "_RNvXMs0_NtC123_5alloc7raw_vecINtB5_6RawVecuENtNtNtC456_4core3ops4drop4Drop4drop",
            false,
        );
        let raw_vec_drop_always = build_raw_vec_drop(
            &mut mb,
            "_ZN68_$LT$alloc..raw_vec..RawVec$LT$u8$GT$$u20$as$u20$core..ops..drop..Drop$GT$4drop17h0123456789abcdefE",
            true,
        );
        let empty_drop_glue = mb.declare_function(
            "core::ptr::drop_in_place<u64>",
            vec![],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(empty_drop_glue);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller with a Cold cleanup branch: call-containing drop glue stays outlined (even
        // if `always_inline`), while empty no-call drop glue still inlines.
        let cold_caller = mb.declare_function(
            "caller_with_cold_drop_pad",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cold_caller);
            let p = fb.param(0);
            let sz = fb.param(1);
            let cond = fb.param(2);
            let entry = fb.create_block();
            let cold_bb = fb.create_block();
            let ok_bb = fb.create_block();
            fb.switch_to_block(entry);
            fb.set_branch_weight(entry, 1, 1000);
            fb.branch(cond, cold_bb, ok_bb);
            fb.switch_to_block(cold_bb);
            fb.call(raw_vec_drop, &[p, sz], TypeId::VOID, None, None);
            fb.call(raw_vec_drop_always, &[p, sz], TypeId::VOID, None, None);
            fb.call(empty_drop_glue, &[], TypeId::VOID, None, None);
            fb.ret(&[sz]);
            fb.switch_to_block(ok_bb);
            fb.ret(&[sz]);
            fb.finish();
        }

        // Large non-cold caller (> 40 live insts): non-tiny (> 16 inst) drop glue with calls
        // must NOT inline even at a Default block.
        let large_caller = mb.declare_function(
            "large_caller_with_raw_vec_drop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(large_caller);
            let p = fb.param(0);
            let sz = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = sz;
            for _ in 0..50 {
                acc = fb.add(acc, c1);
            }
            fb.call(raw_vec_drop, &[p, acc], TypeId::VOID, None, None);
            fb.ret(&[acc]);
            fb.finish();
        }

        // Hot-loop call site in a large caller (> 40 insts): small (<= 50-inst) dealloc drop
        // glue MUST still inline under -O3 so HeapOptPass can see `__rust_dealloc` and
        // hoist/promote temporary loop-local Vec/VecDeque buffers.
        let hot_loop_caller = mb.declare_function(
            "hot_loop_caller_with_raw_vec_drop",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_loop_caller);
            let p = fb.param(0);
            let sz = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit_bb = fb.create_block();
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let mut pad = sz;
            for _ in 0..45 {
                pad = fb.add(pad, one);
            }
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            fb.call(raw_vec_drop, &[p, pad], TypeId::VOID, None, None);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, loop_bb, next_i);
            let cond = fb.icmp(wz_ir::ICmpPred::Ult, next_i, n);
            fb.branch(cond, loop_bb, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[pad]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(count_calls(cold_caller, raw_vec_drop), 1);
        assert_eq!(
            count_calls(cold_caller, raw_vec_drop_always),
            1,
            "cold cleanup pad must NOT inline call-containing drop glue even with always_inline"
        );
        assert_eq!(
            count_calls(cold_caller, empty_drop_glue),
            0,
            "empty no-call drop glue may still inline into cold cleanup pad"
        );
        assert_eq!(
            count_calls(large_caller, raw_vec_drop),
            1,
            "large caller (> 40 insts) must NOT inline > 16-inst drop glue with calls"
        );
        assert_eq!(
            count_calls(hot_loop_caller, raw_vec_drop),
            0,
            "Tier::Hot loop call site must inline small (<= 50-inst) dealloc drop glue under -O3"
        );
    }

    #[test]
    fn inline_aggressive_inlines_single_caller_pure_f64_leaf_and_outlines_dual_caller() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_f64_leaf = |mb: &mut ModuleBuilder, name: &str| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::F64],
                vec![TypeId::F64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = x;
            for _ in 0..143 {
                acc = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, x);
            }
            fb.ret(&[acc]);
            fb.finish();
            fid
        };

        // Dual-caller pure f64 leaf (~143 insts, e.g. `zmij::to_decimal<f64>` called from
        // both Struct and DOM stringify) must inline under -O3.
        let dual_leaf = build_f64_leaf(&mut mb, "zmij_like_to_decimal_f64");
        // Triple-caller pure leaf at `Tier::Default` must stay outlined under -O3.
        let triple_leaf = build_f64_leaf(&mut mb, "multi_caller_pure_leaf");

        let caller = mb.declare_function(
            "write_to_zmij_buffer_like",
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r0 = fb.call(dual_leaf, &[a], TypeId::F64, None, None).unwrap();
            let r1 = fb.call(dual_leaf, &[r0], TypeId::F64, None, None).unwrap();
            let r2 = fb.call(triple_leaf, &[r1], TypeId::F64, None, None).unwrap();
            let r3 = fb.call(triple_leaf, &[r2], TypeId::F64, None, None).unwrap();
            let r4 = fb.call(triple_leaf, &[b], TypeId::F64, None, None).unwrap();
            let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, r3, r4);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(dual_leaf),
            0,
            "dual-caller pure call-free f64 leaf (~143 insts) must inline under -O3"
        );
        assert_eq!(
            count_calls(triple_leaf),
            3,
            "triple-caller pure leaf at Tier::Default must stay outlined under -O3"
        );
    }

    #[test]
    fn inline_aggressive_keeps_multi_caller_cold_panic_helper_outlined() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let panic_fn = mb.declare_extern(
            "core::panicking::panic_fmt",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        let mut hint_meta = FunctionMeta::new(target.features);
        hint_meta.inline_hint = true;
        let helper = mb.declare_function_with_meta(
            "look_matcher_unicode_like",
            Signature::new(
                vec![TypeId::I64, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            hint_meta,
        );
        {
            let mut fb = mb.build_function(helper);
            let x = fb.param(0);
            let flag = fb.param(1);
            let entry = fb.create_block();
            let cold = fb.create_block();
            let fast = fb.create_block();
            fb.set_block_cold(cold, true);
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..45 {
                acc = fb.add(acc, c1);
            }
            fb.branch(flag, cold, fast);
            fb.switch_to_block(cold);
            let mut s_acc = acc;
            for _ in 0..105 {
                s_acc = fb.add(s_acc, c1);
            }
            fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.ret(&[s_acc]);
            fb.switch_to_block(fast);
            fb.ret(&[acc]);
            fb.finish();
        }

        // 4 non-Hot (Default) call sites.
        let caller = mb.declare_function(
            "pike_vm_like_caller",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let flag = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = x;
            for _ in 0..4 {
                acc = fb
                    .call(helper, &[acc, flag], TypeId::I64, None, None)
                    .unwrap();
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let cf = module.defined_func(caller).unwrap();
        let remaining = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = cf.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        cf.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid) if cid == helper
                    )
            })
            .count();
        assert_eq!(
            remaining, 4,
            "multi-caller (4 sites) inline_hint helper with heavy cold panic path (>80 insts) must stay outlined at non-Hot sites"
        );
    }

    #[test]
    fn inline_blocks_cold_site_nontiny_and_avail_ext_single_caller_and_unlocks_rec_hint() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_fn =
            |mb: &mut ModuleBuilder, name: &str, linkage: Linkage, hint: bool, adds: usize| {
                let mut meta = FunctionMeta::new(target.features);
                meta.linkage = linkage;
                meta.inline_hint = hint;
                let fid = mb.declare_function_with_meta(
                    name,
                    Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                    meta,
                );
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let c1 = fb.const_int(TypeId::I64, 1);
                let mut acc = x;
                for _ in 0..adds {
                    acc = fb.add(acc, c1);
                }
                fb.ret(&[acc]);
                fb.finish();
                fid
            };

        // 1. Cold-site non-tiny (> 30 insts) inline_hint callee must NOT inline into Tier::Cold.
        let cold_hint_40 = build_fn(&mut mb, "cold_parse_escape_like", Linkage::Internal, true, 40);
        // 2. Single-caller AvailableExternally import (> 240/4 = 60 insts) must NOT get 800 bonus.
        let avail_ext_150 = build_fn(
            &mut mb,
            "thin_part_avail_ext_150",
            Linkage::AvailableExternally,
            false,
            150,
        );
        // 3. Multi-caller (3 sites) inline_hint non-cold helper (125 insts) in a recursive caller.
        let rec_hint_125 = build_fn(
            &mut mb,
            "number_serialize_hint_125",
            Linkage::External,
            true,
            125,
        );

        let caller_cold_and_avail = mb.declare_function(
            "caller_cold_and_avail",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_cold_and_avail);
            let x = fb.param(0);
            let cond = fb.param(1);
            let entry = fb.create_block();
            let cold_bb = fb.create_block();
            let hot_bb = fb.create_block();
            fb.set_block_cold(cold_bb, true);
            fb.switch_to_block(entry);
            fb.branch(cond, cold_bb, hot_bb);
            fb.switch_to_block(cold_bb);
            let c_res = fb.call(cold_hint_40, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[c_res]);
            fb.switch_to_block(hot_bb);
            let h_res = fb.call(avail_ext_150, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[h_res]);
            fb.finish();
        }

        // Three recursive callers so `rec_hint_125` has `caller_site_count == 3`.
        let mut rec_callers = Vec::new();
        for i in 0..3 {
            let rf = mb.declare_function(
                format!("value_ser_mono_{i}"),
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(rf);
            let n = fb.param(0);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            let r = fb.call(rec_hint_125, &[n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.switch_to_block(rec);
            let nm1 = fb.sub(n, c1);
            let rr = fb.call(rf, &[nm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[rr]);
            fb.finish();
            rec_callers.push(rf);
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(caller_cold_and_avail, cold_hint_40),
            1,
            "non-tiny (> 30 inst) inline_hint callee must NOT inline at Tier::Cold site"
        );
        assert_eq!(
            count_calls(caller_cold_and_avail, avail_ext_150),
            1,
            "AvailableExternally import must NOT receive single-caller 800 bonus"
        );
        for rf in rec_callers {
            assert_eq!(
                count_calls(rf, rec_hint_125),
                0,
                "multi-caller inline_hint helper (<= 140 non-cold insts) must inline into non-cold recursive caller"
            );
        }
    }

    #[test]
    fn inline_aggressive_allows_small_single_caller_internal_leaf_in_recursive_caller() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_internal = |mb: &mut ModuleBuilder, name: &str, adds: usize| {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..adds {
                acc = fb.add(acc, c1);
            }
            fb.ret(&[acc]);
            fb.finish();
            fid
        };

        // Models `Number::serialize` (110 non-cold insts <= 160, ~112 total <= 320, Internal).
        let num_ser = build_internal(&mut mb, "number_serialize_internal", 110);
        // Exceeds the 320-inst recursive single-caller internal cap -> must stay outlined.
        let too_big = build_internal(&mut mb, "too_big_internal_leaf", 330);
        // Drop glue -> must stay outlined in recursive caller.
        let drop_glue = build_internal(&mut mb, "core::ptr::drop_in_place<FakeNum>", 110);

        // Self-recursive non-cold caller (~720 live insts so `720 + 112` exceeds the 800
        // `Tier::Default` cap but passes the 1600 single-caller internal cap).
        let val_ser = mb.declare_function(
            "value_serialize_recursive",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(val_ser);
            let n = fb.param(0);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = n;
            for _ in 0..720 {
                acc = fb.add(acc, c1);
            }
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            let r1 = fb.call(num_ser, &[acc], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(too_big, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = fb.call(drop_glue, &[r2], TypeId::I64, None, None).unwrap();
            fb.ret(&[r3]);
            fb.switch_to_block(rec);
            let nm1 = fb.sub(n, c1);
            let rr = fb.call(val_ser, &[nm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[rr]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |target_fid: FuncId| -> usize {
            let cf = module.defined_func(val_ser).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(num_ser),
            0,
            "single-caller internal leaf (<= 160 non-cold, <= 320 total) must inline into recursive non-cold caller"
        );
        assert_eq!(
            count_calls(too_big),
            1,
            "single-caller internal helper > 320 insts must stay outlined in recursive caller"
        );
        assert_eq!(
            count_calls(drop_glue),
            1,
            "drop glue must NOT receive recursive single-caller internal bonus"
        );
    }

    #[test]
    fn inline_aggressive_keeps_hot_multi_caller_inline_hint_helper_eligible() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_hint = |mb: &mut ModuleBuilder, name: &str, adds: usize| {
            let mut meta = FunctionMeta::new(target.features);
            meta.inline_hint = true;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..adds {
                acc = fb.add(acc, c1);
            }
            fb.ret(&[acc]);
            fb.finish();
            fid
        };

        // 50 non-cold adds, 0 cold:
        // - At Tier::Default across 4 sites: `50*4 + (4-1)*60 - 40 = 340 > 105` -> stays outlined.
        // - At Tier::Hot across 4 sites: `50*4 + (4-2)*60 - 120 = 200 <= 550` -> inlines!
        let hot_hint_50 = build_hint(&mut mb, "memchr_like_hot_hint_50", 50);
        // 190 non-cold adds (> 180): keeps multi-caller penalty across 4 Hot call sites ->
        // `cost = 190*4 + 120 - 120 = 760 > 550` stays outlined.
        let big_hint_190 = build_hint(&mut mb, "bloated_hint_190", 190);

        let default_caller = mb.declare_function(
            "default_caller_four_sites",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(default_caller);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = x;
            for _ in 0..4 {
                acc = fb.call(hot_hint_50, &[acc], TypeId::I64, None, None).unwrap();
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let hot_caller = mb.declare_function(
            "hot_loop_caller_four_sites",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let mut v = acc;
            v = fb.call(hot_hint_50, &[v], TypeId::I64, None, None).unwrap();
            for _ in 0..4 {
                v = fb.call(big_hint_190, &[v], TypeId::I64, None, None).unwrap();
            }
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, v);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(default_caller, hot_hint_50),
            4,
            "multi-caller 50-inst inline_hint helper must stay outlined at Tier::Default under -O3"
        );
        assert_eq!(
            count_calls(hot_caller, hot_hint_50),
            0,
            "non-cold 50-inst inline_hint helper must still inline at Tier::Hot loop sites"
        );
        assert_eq!(
            count_calls(hot_caller, big_hint_190),
            4,
            "multi-caller helper > 180 insts must retain multi-caller penalty and stay outlined"
        );
    }

    #[test]
    fn inline_penalizes_multi_caller_switch_and_panic_dense_callees() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);

        let mut sw_meta = FunctionMeta::new(target.features);
        sw_meta.inline_hint = true;
        sw_meta.linkage = Linkage::LinkOnceOdr;
        let sw_callee = mb.declare_function_with_meta(
            "switch_6_cases",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            sw_meta,
        );
        {
            let mut fb = mb.build_function(sw_callee);
            let x = fb.param(0);
            let entry = fb.create_block();
            let def_bb = fb.create_block();
            let mut cases = Vec::new();
            for k in 0u128..6 {
                let cbb = fb.create_block();
                cases.push((k, cbb));
            }
            fb.switch_to_block(entry);
            fb.switch(x, def_bb, cases.clone());
            for (idx, (_, cbb)) in cases.iter().enumerate() {
                fb.switch_to_block(*cbb);
                let c = fb.const_int(TypeId::I64, (idx + 10) as u128);
                let v = fb.add(x, c);
                fb.ret(&[v]);
            }
            fb.switch_to_block(def_bb);
            let z = fb.const_zero(TypeId::I64);
            fb.ret(&[z]);
            fb.finish();
        }

        let mut pd_meta = FunctionMeta::new(target.features);
        pd_meta.inline_hint = true;
        pd_meta.linkage = Linkage::LinkOnceOdr;
        let panic_callee = mb.declare_function_with_meta(
            "panic_dense_105",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            pd_meta,
        );
        {
            let mut fb = mb.build_function(panic_callee);
            let x = fb.param(0);
            let cur = fb.create_block();
            fb.switch_to_block(cur);
            let mut acc = x;
            let one = fb.const_int(TypeId::I64, 1);
            for i in 0u128..3 {
                let pbb = fb.create_block();
                let next = fb.create_block();
                let lim = fb.const_int(TypeId::I64, i + 100);
                let bad = fb.icmp(wz_ir::ICmpPred::Eq, acc, lim);
                fb.branch(bad, pbb, next);
                fb.switch_to_block(pbb);
                fb.unreachable();
                fb.switch_to_block(next);
            }
            for _ in 0..95 {
                acc = fb.add(acc, one);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let make_default_caller = |mb: &mut wz_ir::ModuleBuilder, name: &str| -> FuncId {
            let fid = mb.declare_function(
                name,
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let a = fb.call(sw_callee, &[x], TypeId::I64, None, None).unwrap();
            let b = fb.call(panic_callee, &[a], TypeId::I64, None, None).unwrap();
            fb.ret(&[b]);
            fb.finish();
            fid
        };
        let c1 = make_default_caller(&mut mb, "default_caller_1");
        let c2 = make_default_caller(&mut mb, "default_caller_2");

        // Hot-loop caller calling `switch_6_cases` should still inline it.
        let hot_caller = mb.declare_function(
            "hot_switch_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_acc = fb.call(sw_callee, &[acc], TypeId::I64, None, None).unwrap();
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        for c in [c1, c2] {
            assert_eq!(
                count_calls(c, sw_callee),
                1,
                "multi-caller switch(6) callee must stay outlined at Tier::Default"
            );
            assert_eq!(
                count_calls(c, panic_callee),
                1,
                "multi-caller panic-dense callee must stay outlined at Tier::Default"
            );
        }
        assert_eq!(
            count_calls(hot_caller, sw_callee),
            0,
            "Tier::Hot loop caller must still inline small switch callee"
        );
    }

    #[test]
    fn a_large_caller_still_inlines_every_always_inline_callee() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let effect = mb.declare_extern(
            "effect",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let mut meta = FunctionMeta::new(target.features);
        meta.always_inline = true;
        let helper = mb.declare_function_with_meta(
            "helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(helper);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut value = fb.param(0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..40 {
                value = fb.add(value, one);
            }
            let value = fb.call(effect, &[value], TypeId::I64, None, None).unwrap();
            fb.ret(&[value]);
            fb.finish();
        }
        let dispatch = mb.declare_function(
            "dispatch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(dispatch);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut value = fb.param(0);
            for _ in 0..200 {
                value = fb.call(helper, &[value], TypeId::I64, None, None).unwrap();
            }
            fb.ret(&[value]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();

        let caller = module.defined_func(dispatch).unwrap();
        let left = caller
            .aux_calls
            .iter()
            .enumerate()
            .filter(|(_, call)| matches!(call.target, CallTarget::Direct(id) if id == helper))
            .filter(|(aux, _)| {
                caller.blocks.iter().enumerate().any(|(block, _)| {
                    caller.block_insts(BlockId::from_usize(block)).any(|id| {
                        let inst = &caller.insts[id.index()];
                        inst.op == Opcode::Call && inst.aux as usize == *aux
                    })
                })
            })
            .count();
        assert_eq!(left, 0, "every always-inline call must be inlined");
    }

    #[test]
    fn inline_wave12a_non_cold_gating_always_inline_cold_and_rec_loop_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );

        // 1. Non-tiny `always_inline` callee (35 insts) must NOT inline at `Tier::Cold`.
        let mut ai_big_meta = FunctionMeta::new(target.features);
        ai_big_meta.always_inline = true;
        let ai_big = mb.declare_function_with_meta(
            "parse_escape_always_inline_35",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            ai_big_meta,
        );
        {
            let mut fb = mb.build_function(ai_big);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..35 {
                acc = fb.add(acc, one);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        // 2. Looping single-caller internal callee with call + 80 body insts (BTreeMap-like)
        //    must NOT get recursive single-caller bonus.
        let visit_entry = mb.declare_extern(
            "btree_visit_entry",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let mut btree_meta = FunctionMeta::new(target.features);
        btree_meta.linkage = Linkage::Internal;
        let btree_loop = mb.declare_function_with_meta(
            "btreemap_like_loop_internal",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            btree_meta,
        );
        {
            let mut fb = mb.build_function(btree_loop);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let mut v = fb.call(visit_entry, &[acc], TypeId::I64, None, None).unwrap();
            for _ in 0..80 {
                v = fb.add(v, one);
            }
            let ni = fb.add(i, one);
            fb.add_phi_incoming(ip, body, ni);
            fb.add_phi_incoming(ap, body, v);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let rec_caller = mb.declare_function(
            "value_ser_rec_with_cold_and_btree",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(rec_caller);
            let n = fb.param(0);
            let flag = fb.param(1);
            let entry = fb.create_block();
            let cold_bb = fb.create_block();
            let base_bb = fb.create_block();
            let rec_bb = fb.create_block();
            fb.set_block_cold(cold_bb, true);
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.branch(flag, cold_bb, base_bb);
            fb.switch_to_block(cold_bb);
            let cr = fb.call(ai_big, &[n], TypeId::I64, None, None).unwrap();
            fb.ret(&[cr]);
            fb.switch_to_block(base_bb);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, rec_bb, cold_bb);
            fb.switch_to_block(rec_bb);
            let b = fb.call(btree_loop, &[n], TypeId::I64, None, None).unwrap();
            let nm1 = fb.sub(b, one);
            let rr = fb.call(rec_caller, &[nm1, flag], TypeId::I64, None, None).unwrap();
            fb.ret(&[rr]);
            fb.finish();
        }

        // 3. Single-caller `Tier::Default` verification helper (420 non-cold insts in 700-non-cold caller).
        let mut ver_meta = FunctionMeta::new(target.features);
        ver_meta.linkage = Linkage::Internal;
        let verify_helper = mb.declare_function_with_meta(
            "nfa_verify_single_caller_420",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            ver_meta,
        );
        {
            let mut fb = mb.build_function(verify_helper);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..420 {
                acc = fb.add(acc, one);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        // Also test a `hot_drop_followup` caller with NO local `Alloc`/`AllocZeroed`.
        let drop_callee = mb.declare_function(
            "core::ptr::drop_in_place<NoAllocVec>",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drop_callee);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let sz = fb.const_int(TypeId::I64, 8);
            let al = fb.const_int(TypeId::I64, 8);
            let mut acc = sz;
            for _ in 0..20 {
                acc = fb.add(acc, al);
            }
            fb.call(dealloc, &[p, acc, al], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let slim_caller = mb.declare_function(
            "slim_neon_like_caller_700",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(slim_caller);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..700 {
                acc = fb.add(acc, one);
            }
            let r = fb
                .call(verify_helper, &[acc], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // Caller with 1000 cold insts (ignored in `caller_non_cold_insts`) + small helper.
        let mut small_meta = FunctionMeta::new(target.features);
        small_meta.inline_hint = true;
        let small_helper = mb.declare_function_with_meta(
            "small_default_helper_20",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            small_meta,
        );
        {
            let mut fb = mb.build_function(small_helper);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..20 {
                acc = fb.add(acc, one);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let cold_heavy_caller = mb.declare_function(
            "twitter_user_deser_cold_heavy",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cold_heavy_caller);
            let x = fb.param(0);
            let flag = fb.param(1);
            let b0 = fb.create_block();
            let cold_err = fb.create_block();
            let ok_bb = fb.create_block();
            fb.set_block_cold(cold_err, true);
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.branch(flag, cold_err, ok_bb);
            fb.switch_to_block(cold_err);
            let mut ce = x;
            for _ in 0..1000 {
                ce = fb.add(ce, one);
            }
            fb.ret(&[ce]);
            fb.switch_to_block(ok_bb);
            let r = fb
                .call(small_helper, &[x], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // 4. `hot_drop_followup` must NOT fire when caller lacks any local `Alloc`/`AllocZeroed`.
        //    Pack `no_alloc_hot_caller` to 1583 insts (<= 1600) via a wrapper calling a 24-inst
        //    `drop_callee` (1583 + 24 > 1600), verifying `drop_callee` stays outlined.
        let mut big_wrap_meta = FunctionMeta::new(target.features);
        big_wrap_meta.always_inline = true;
        let big_no_alloc_wrap = mb.declare_function_with_meta(
            "no_alloc_wrapper_1580",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            big_wrap_meta,
        );
        {
            let mut fb = mb.build_function(big_no_alloc_wrap);
            let p = fb.param(0);
            let mut acc = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..1580 {
                acc = fb.add(acc, one);
            }
            fb.call(drop_callee, &[p], TypeId::VOID, None, None);
            fb.ret(&[acc]);
            fb.finish();
        }
        let no_alloc_hot_caller = mb.declare_function(
            "reverse_suffix_no_alloc_hot",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(no_alloc_hot_caller);
            let p = fb.param(0);
            let n = fb.param(1);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let v = fb
                .call(big_no_alloc_wrap, &[p, acc], TypeId::I64, None, None)
                .unwrap();
            let ni = fb.add(i, one);
            fb.add_phi_incoming(ip, body, ni);
            fb.add_phi_incoming(ap, body, v);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(rec_caller, ai_big),
            1,
            "non-tiny (>30 inst) always_inline callee must be blocked at Tier::Cold"
        );
        assert_eq!(
            count_calls(rec_caller, btree_loop),
            1,
            "looping single-caller internal callee must stay outlined in recursive caller"
        );
        assert_eq!(
            count_calls(slim_caller, verify_helper),
            0,
            "single-caller Tier::Default verification helper (<=450 non-cold in <=900 caller) must inline"
        );
        assert_eq!(
            count_calls(cold_heavy_caller, small_helper),
            0,
            "cold error blocks must not count toward caller_non_cold_insts cap"
        );
        assert_eq!(
            count_calls(no_alloc_hot_caller, drop_callee),
            1,
            "hot_drop_followup must NOT fire when caller has no local Alloc/AllocZeroed"
        );
    }

    #[test]
    fn inline_wave14a_self_rec_tightening_and_single_caller_hot_large_ptr() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_fn = mb.declare_extern(
            "ext_work_14a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );

        // 1. Non-hint >=80-inst callee with a non-cold external call.
        let mut big_rec_meta = FunctionMeta::new(target.features);
        big_rec_meta.linkage = Linkage::Internal;
        let big_rec_callee = mb.declare_function_with_meta(
            "big_non_hint_with_call",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            big_rec_meta,
        );
        {
            let mut fb = mb.build_function(big_rec_callee);
            let mut x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..85 {
                x = fb.add(x, one);
            }
            let r = fb.call(ext_fn, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let self_rec = mb.declare_function(
            "self_rec_14a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(self_rec);
            let n = fb.param(0);
            let b0 = fb.create_block();
            let base = fb.create_block();
            let step = fb.create_block();
            fb.switch_to_block(b0);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
            fb.branch(is_z, base, step);
            fb.switch_to_block(base);
            let r = fb
                .call(big_rec_callee, &[n], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.switch_to_block(step);
            let nm1 = fb.sub(n, one);
            let rr = fb.call(self_rec, &[nm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[rr]);
            fb.finish();
        }

        // 2. Single-caller internal callee (~1130 insts, >1100 old cap, <=1200 new cap)
        //    called inside a loop with a 144B local stack slot pointer.
        let mut large_ptr_meta = FunctionMeta::new(target.features);
        large_ptr_meta.linkage = Linkage::Internal;
        let large_ptr_callee = mb.declare_function_with_meta(
            "worker_run_one_like",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            large_ptr_meta,
        );
        {
            let mut fb = mb.build_function(large_ptr_callee);
            let p = fb.param(0);
            let mut acc = fb.param(1);
            let b0 = fb.create_block();
            let cold = fb.create_block();
            let done = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            let z = fb.const_zero(TypeId::I64);
            let v = fb.load(p, TypeId::I64, 8);
            acc = fb.add(acc, v);
            for _ in 0..850 {
                acc = fb.add(acc, one);
            }
            let c = fb.icmp(wz_ir::ICmpPred::Eq, v, z);
            let hot_acc = acc;
            fb.branch(c, cold, done);
            fb.switch_to_block(cold);
            fb.set_block_cold(cold, true);
            let mut cold_acc = hot_acc;
            for _ in 0..280 {
                cold_acc = fb.add(cold_acc, one);
            }
            fb.jump(done);
            fb.switch_to_block(done);
            let (_, final_acc) = fb.phi(TypeId::I64, &[(b0, hot_acc), (cold, cold_acc)]);
            fb.ret(&[final_acc]);
            fb.finish();
        }

        let worker_run = mb.declare_function(
            "worker_run_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker_run);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let msg_slot = fb.create_slot(144, 8);
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let p = fb.addr_of_slot(msg_slot);
            fb.store(p, z, 8);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_a = fb
                .call(large_ptr_callee, &[p, acc], TypeId::I64, None, None)
                .unwrap();
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(self_rec, big_rec_callee),
            1,
            "self-recursive caller must NOT inline >=80-inst non-hint callee with non-cold call outside a loop"
        );
        assert_eq!(
            count_calls(worker_run, large_ptr_callee),
            0,
            "single-caller internal Tier::Hot callee with 144B slot arg (<=1200 insts) must inline"
        );
    }

    #[test]
    fn inline_keeps_multi_caller_looping_and_large_helpers_out_of_loop_callers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_fn = mb.declare_extern(
            "panic_bounds",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
        );

        // 1. Dual-caller internal non-hint looping callee (~130 insts, 3 cold panic blocks),
        //    modeled after a move-ordering helper called from two closure wrappers.
        let mut internal_meta = FunctionMeta::new(target.features);
        internal_meta.linkage = Linkage::Internal;
        let order_callee = mb.declare_function_with_meta(
            "dual_caller_loop_order",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            internal_meta.clone(),
        );
        {
            let mut fb = mb.build_function(order_callee);
            let mut x = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let p1 = fb.create_block();
            let p2 = fb.create_block();
            let p3 = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c100 = fb.const_int(TypeId::I64, 100);
            for _ in 0..85 {
                x = fb.add(x, c1);
            }
            let ok1 = fb.icmp(wz_ir::ICmpPred::Ult, x, c100);
            fb.branch(ok1, hdr, p1);
            fb.switch_to_block(hdr);
            let (ip, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (ap, av) = fb.phi(TypeId::I64, &[(entry, x)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, iv, c4);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_a = fb.add(av, iv);
            let next_i = fb.add(iv, c1);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            let ok2 = fb.icmp(wz_ir::ICmpPred::Ult, next_a, c100);
            fb.branch(ok2, hdr, p2);
            fb.switch_to_block(exit);
            let ok3 = fb.icmp(wz_ir::ICmpPred::Ult, av, c100);
            let ret_bb = fb.create_block();
            fb.branch(ok3, ret_bb, p3);
            fb.switch_to_block(ret_bb);
            fb.ret(&[av]);
            for pb in [p1, p2, p3] {
                fb.switch_to_block(pb);
                fb.set_block_cold(pb, true);
                fb.call(panic_fn, &[x], TypeId::VOID, None, None);
                fb.unreachable();
            }
            fb.finish();
        }

        // Two tiny closure wrappers calling `order_callee` at Tier::Default.
        let mut closures = Vec::new();
        for idx in 0..2 {
            let cid = mb.declare_function_with_meta(
                format!("order_closure_{idx}"),
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                internal_meta.clone(),
            );
            let mut fb = mb.build_function(cid);
            let v = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(order_callee, &[v], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
            closures.push(cid);
        }

        // Loop caller (`Picker::new`-like) invoking `closures[0]` inside a loop.
        let picker_like = mb.declare_function(
            "picker_loop_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(picker_like);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (ap, av) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, iv, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let score = fb
                .call(closures[0], &[iv], TypeId::I64, None, None)
                .unwrap();
            let next_a = fb.add(av, score);
            let next_i = fb.add(iv, c1);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[av]);
            fb.finish();
        }

        // 2. Multi-caller (4 call sites) ~105-inst non-hint helper (`attackers_to`-like).
        let shared_helper = mb.declare_function(
            "shared_attackers_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(shared_helper);
            let mut x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..105 {
                x = fb.add(x, c1);
            }
            fb.ret(&[x]);
            fb.finish();
        }

        // Large looping caller (`Board::generate`-like, >220 non-cold insts) calling `shared_helper` 4 times.
        let large_loop_caller = mb.declare_function(
            "large_movegen_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(large_loop_caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc0 = c0;
            for _ in 0..220 {
                acc0 = fb.add(acc0, n);
            }
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (ap, av) = fb.phi(TypeId::I64, &[(ph, acc0)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, iv, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let r0 = fb
                .call(shared_helper, &[iv], TypeId::I64, None, None)
                .unwrap();
            let r1 = fb
                .call(shared_helper, &[r0], TypeId::I64, None, None)
                .unwrap();
            let r2 = fb
                .call(shared_helper, &[r1], TypeId::I64, None, None)
                .unwrap();
            let r3 = fb
                .call(shared_helper, &[r2], TypeId::I64, None, None)
                .unwrap();
            let next_a = fb.add(av, r3);
            let next_i = fb.add(iv, c1);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[av]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(picker_like, order_callee),
            1,
            "tiny closure should inline into picker_like, while large dual-caller looping order_callee stays out-of-line"
        );
        assert_eq!(
            count_calls(large_loop_caller, shared_helper),
            4,
            "4-site ~105-inst non-hint helper must stay out-of-line inside large looping caller"
        );
    }

    #[test]
    fn inline_keeps_multi_caller_deferred_call_helper_out_of_line() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sub_a = mb.declare_extern(
            "ext_lookup_a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let sub_b = mb.declare_extern(
            "ext_lookup_b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );

        // ~37-inst non-hint helper with 2 non-cold calls, called from 5 sites (Default + Hot).
        let shared = mb.declare_function(
            "shared_two_call_helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(shared);
            let mut x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..17 {
                x = fb.add(x, c1);
            }
            let ra = fb.call(sub_a, &[x], TypeId::I64, None, None).unwrap();
            for _ in 0..16 {
                x = fb.add(x, ra);
            }
            let rb = fb.call(sub_b, &[x], TypeId::I64, None, None).unwrap();
            let out = fb.add(x, rb);
            fb.ret(&[out]);
            fb.finish();
        }

        // 4 Tier::Default callers + 1 Tier::Hot loop caller = 5 call sites.
        let mut default_callers = Vec::new();
        for idx in 0..4 {
            let cid = mb.declare_function(
                format!("default_caller_{idx}"),
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(cid);
            let p = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(shared, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
            default_callers.push(cid);
        }
        let hot_caller = mb.declare_function(
            "hot_loop_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (ap, av) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, iv, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let r = fb.call(shared, &[iv], TypeId::I64, None, None).unwrap();
            let na = fb.add(av, r);
            let ni = fb.add(iv, c1);
            fb.add_phi_incoming(ip, body, ni);
            fb.add_phi_incoming(ap, body, na);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[av]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == shared
                        )
                })
                .count()
        };
        for &cid in &default_callers {
            assert_eq!(
                count_calls(cid),
                1,
                "5-caller ~37-inst non-hint helper with 2 non-cold calls must stay out-of-line at Tier::Default"
            );
        }
        assert_eq!(
            count_calls(hot_caller),
            1,
            "5-caller ~37-inst non-hint helper with 2 non-cold calls must stay out-of-line at Tier::Hot"
        );
    }

    #[test]
    fn fmt_debug_display_thunk_guard_blocks_large_non_loop_only() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_fmt = |mb: &mut ModuleBuilder, name: &str, n_adds: usize| -> FuncId {
            let fid = mb.declare_function(
                name,
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let mut x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..n_adds {
                x = fb.add(x, one);
            }
            fb.ret(&[x]);
            fb.finish();
            fid
        };

        let big_fmt = build_fmt(&mut mb, "<ItemBody as core::fmt::Debug>::fmt", 90);
        let small_fmt = build_fmt(&mut mb, "<Small as core::fmt::Debug>::fmt", 40);

        let ref_thunk_big = mb.declare_function(
            "<&ItemBody as core::fmt::Debug>::fmt",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(ref_thunk_big);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(big_fmt, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let ref_thunk_small = mb.declare_function(
            "<&Small as core::fmt::Debug>::fmt",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(ref_thunk_small);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(small_fmt, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let hot_caller = mb.declare_function(
            "hot_fmt_loop_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_caller);
            let n = fb.param(0);
            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(bb0);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let cont = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(cont, body, exit);
            fb.switch_to_block(body);
            let next_a = fb.call(big_fmt, &[acc], TypeId::I64, None, None).unwrap();
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(ref_thunk_big, big_fmt),
            1,
            "tiny non-loop Debug/Display forwarding thunk must NOT inline >80-inst formatter"
        );
        assert_eq!(
            count_calls(ref_thunk_small, small_fmt),
            0,
            "tiny forwarding thunk may still inline small <=60-inst formatter"
        );
        assert_eq!(
            count_calls(hot_caller, big_fmt),
            0,
            "Tier::Hot loop call to Debug::fmt must NOT be blocked by thunk guard"
        );
    }

    #[test]
    fn inline_blocks_cross_scc_recursive_callee_and_hot_followup_reenqueue() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_tick = mb.declare_extern(
            "ext_tick_17a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );

        // Non-`always_inline` self-recursive callee in its own SCC with `inline_hint`.
        let mut med_meta = FunctionMeta::new(target.features);
        med_meta.inline_hint = true;
        let median3_rec = mb.declare_function_with_meta(
            "median3_rec_like",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            med_meta,
        );
        {
            let mut fb = mb.build_function(median3_rec);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(b0);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let is_z = fb.icmp(ICmpPred::Eq, x, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            fb.ret(&[x]);
            fb.switch_to_block(rec);
            let xm1 = fb.sub(x, one);
            let r = fb.call(median3_rec, &[xm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // `always_inline` self-recursive callee in its own SCC; wrapper peels it once,
        // and `newly_exposed_hot_calls` must NOT re-enqueue it inside the caller's hot loop.
        let mut ai_rec_meta = FunctionMeta::new(target.features);
        ai_rec_meta.always_inline = true;
        let always_inline_rec = mb.declare_function_with_meta(
            "always_inline_rec_17a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            ai_rec_meta,
        );
        {
            let mut fb = mb.build_function(always_inline_rec);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(b0);
            let t = fb.call(ext_tick, &[x], TypeId::I64, None, None).unwrap();
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let is_z = fb.icmp(ICmpPred::Eq, t, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            fb.ret(&[t]);
            fb.switch_to_block(rec);
            let tm1 = fb.sub(t, one);
            let r = fb
                .call(always_inline_rec, &[tm1], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut wrap_meta = FunctionMeta::new(target.features);
        wrap_meta.always_inline = true;
        let non_rec_wrapper = mb.declare_function_with_meta(
            "non_rec_wrapper_17a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            wrap_meta,
        );
        {
            let mut fb = mb.build_function(non_rec_wrapper);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb
                .call(always_inline_rec, &[x], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let quicksort_like = mb.declare_function(
            "quicksort_like_caller_17a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(quicksort_like);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let m = fb.call(median3_rec, &[acc], TypeId::I64, None, None).unwrap();
            let w = fb
                .call(non_rec_wrapper, &[m], TypeId::I64, None, None)
                .unwrap();
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, w);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(quicksort_like, median3_rec),
            1,
            "non-always_inline self-recursive callee from another SCC must NOT be inlined"
        );
        assert_eq!(
            count_calls(quicksort_like, non_rec_wrapper),
            0,
            "non-recursive wrapper should inline into hot loop"
        );
        assert_eq!(
            count_calls(quicksort_like, ext_tick),
            1,
            "newly_exposed_hot_calls must NOT re-enqueue recursive always_inline callee"
        );
        assert_eq!(
            count_calls(quicksort_like, always_inline_rec),
            1,
            "remaining recursive call to always_inline_rec must stay un-peeled in hot loop"
        );
    }

    #[test]
    fn inline_blocks_huge_cold_heavy_panic_dense_inline_hint_at_hot_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_work = mb.declare_extern(
            "ext_work_17a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let panic_fn = mb.declare_extern(
            "core::panicking::panic_fmt_17a",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        let build_cold_panic_hint =
            |mb: &mut ModuleBuilder, name: &str, linkage: Linkage, cold_adds_each: usize| {
                let mut meta = FunctionMeta::new(target.features);
                meta.inline_hint = true;
                meta.linkage = linkage;
                let fid = mb.declare_function_with_meta(
                    name,
                    Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                    meta,
                );
                let mut fb = mb.build_function(fid);
                let mut acc = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let one = fb.const_int(TypeId::I64, 1);
                // 4 non-cold segments totaling 69 cost insts (> 55) including 1 non-cold call,
                // paired with 4 cold panic blocks ending in `Unreachable`.
                for i in 0u128..4 {
                    let pbb = fb.create_block();
                    let next = fb.create_block();
                    fb.set_block_cold(pbb, true);
                    for _ in 0..15 {
                        acc = fb.add(acc, one);
                    }
                    if i == 0 {
                        acc = fb.call(ext_work, &[acc], TypeId::I64, None, None).unwrap();
                    }
                    let lim = fb.const_int(TypeId::I64, i + 100);
                    let bad = fb.icmp(ICmpPred::Eq, acc, lim);
                    fb.branch(bad, pbb, next);
                    fb.switch_to_block(pbb);
                    let mut p_acc = acc;
                    for _ in 0..cold_adds_each {
                        p_acc = fb.add(p_acc, one);
                    }
                    let _ = p_acc;
                    fb.call(panic_fn, &[], TypeId::VOID, None, None);
                    fb.unreachable();
                    fb.switch_to_block(next);
                }
                fb.ret(&[acc]);
                fb.finish();
                fid
            };

        // ~74 non-cold live + 4 * 52 cold live => >= 282 live insts (> 260, > 280),
        // 4 cold panic blocks, cold_insts = 208 > non_cold_insts = 69, has_non_cold_calls = true.
        let huge_multi = build_cold_panic_hint(
            &mut mb,
            "deserialize_struct_like_17a",
            Linkage::LinkOnceOdr,
            50,
        );
        let huge_single_internal = build_cold_panic_hint(
            &mut mb,
            "ser_compound_single_internal_17a",
            Linkage::Internal,
            50,
        );
        let huge_single_linkonce = build_cold_panic_hint(
            &mut mb,
            "vec_deserialize_single_linkonce_17a",
            Linkage::LinkOnceOdr,
            50,
        );
        // ~74 non-cold live + 4 * 22 cold live => ~162 live insts (<= 200 and <= 260).
        let small_hot = build_cold_panic_hint(
            &mut mb,
            "small_hot_inline_helper_17a",
            Linkage::LinkOnceOdr,
            20,
        );

        let caller = mb.declare_function(
            "vec_deserialize_hot_loop_17a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let a = fb.call(huge_multi, &[acc], TypeId::I64, None, None).unwrap();
            let b = fb.call(huge_multi, &[a], TypeId::I64, None, None).unwrap();
            let c = fb
                .call(huge_single_internal, &[b], TypeId::I64, None, None)
                .unwrap();
            let c2 = fb
                .call(huge_single_linkonce, &[c], TypeId::I64, None, None)
                .unwrap();
            let d = fb.call(small_hot, &[c2], TypeId::I64, None, None).unwrap();
            let e = fb.call(small_hot, &[d], TypeId::I64, None, None).unwrap();
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, e);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(huge_multi),
            2,
            "huge (>260 inst) cold-heavy panic-dense inline_hint callee must NOT inline into Tier::Hot loop"
        );
        assert_eq!(
            count_calls(huge_single_internal),
            1,
            "huge (>280 inst) cold-heavy panic-dense single-caller Internal callee must NOT bypass threshold"
        );
        assert_eq!(
            count_calls(huge_single_linkonce),
            1,
            "huge (>280 inst) cold-heavy panic-dense single-caller LinkOnceOdr callee must NOT bypass threshold"
        );
        assert_eq!(
            count_calls(small_hot),
            0,
            "smaller (<=200 inst) hot inline_hint helper must still inline into Tier::Hot loop"
        );
    }

    #[test]
    fn inline_recursive_caller_rejects_looping_helpers_keeps_loop_free_hint() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_fmt = mb.declare_extern(
            "ext_num_fmt_17a",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );

        // Single-caller Internal `#[inline]` helper with a natural loop and >220 insts
        // (`small_sort_general_with_scratch` / `drift::sort` shape).
        let mut sort_meta = FunctionMeta::new(target.features);
        sort_meta.linkage = Linkage::Internal;
        sort_meta.inline_hint = true;
        let small_sort_like = mb.declare_function_with_meta(
            "small_sort_like_loop_230",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            sort_meta,
        );
        {
            let mut fb = mb.build_function(small_sort_like);
            let x = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, x)]);
            let more = fb.icmp(ICmpPred::Ult, i, x);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let mut v = acc;
            for _ in 0..230 {
                v = fb.add(v, one);
            }
            let ni = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, ni);
            fb.add_phi_incoming(acc_phi, body, v);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        // Loop-free `#[inline]` helper (~182 live insts, >160 and <=250 non-cold insts)
        // (`Number::serialize` shape).
        let mut num_meta = FunctionMeta::new(target.features);
        num_meta.inline_hint = true;
        let num_ser_like = mb.declare_function_with_meta(
            "number_serialize_loop_free_180",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            num_meta,
        );
        {
            let mut fb = mb.build_function(num_ser_like);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..180 {
                acc = fb.add(acc, one);
            }
            let r = fb.call(ext_fmt, &[acc], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let rec_caller = mb.declare_function(
            "rec_caller_sort_vs_num_17a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(rec_caller);
            let n = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();
            fb.switch_to_block(ph);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let v = fb
                .call(small_sort_like, &[acc], TypeId::I64, None, None)
                .unwrap();
            let ni = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, ni);
            fb.add_phi_incoming(acc_phi, body, v);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            let is_z = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(is_z, base, rec);
            fb.switch_to_block(base);
            let r = fb
                .call(num_ser_like, &[acc], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.switch_to_block(rec);
            let nm1 = fb.sub(n, one);
            let rr = fb.call(rec_caller, &[nm1], TypeId::I64, None, None).unwrap();
            fb.ret(&[rr]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |target_fid: FuncId| -> usize {
            let cf = module.defined_func(rec_caller).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(small_sort_like),
            1,
            "recursive caller must reject looping >220-inst single-caller helper"
        );
        assert_eq!(
            count_calls(num_ser_like),
            0,
            "recursive caller must still inline loop-free >160-inst inline_hint helper"
        );
    }

    #[test]
    fn inline_wave18b_blocks_single_caller_large_switch_and_caps_bloat() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_a = mb.declare_extern(
            "ext_a_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let panic_fn = mb.declare_extern(
            "core::panicking::panic_fmt_18b",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        // 1. Single-caller 8-case switch >120 insts in a Display::fmt caller must stay outlined.
        let mut sw_meta = FunctionMeta::new(target.features);
        sw_meta.linkage = Linkage::Internal;
        sw_meta.inline_hint = true;
        let big_sw_callee = mb.declare_function_with_meta(
            "ErrorCode::fmt_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            sw_meta,
        );
        {
            let mut fb = mb.build_function(big_sw_callee);
            let x = fb.param(0);
            let entry = fb.create_block();
            let def_bb = fb.create_block();
            let mut cases = Vec::new();
            for k in 0u128..8 {
                cases.push((k, fb.create_block()));
            }
            fb.switch_to_block(entry);
            let one = fb.const_int(TypeId::I64, 1);
            fb.switch(x, def_bb, cases.clone());
            for (_, cbb) in cases {
                fb.switch_to_block(cbb);
                let mut v = x;
                for _ in 0..16 {
                    v = fb.add(v, one);
                }
                fb.ret(&[v]);
            }
            fb.switch_to_block(def_bb);
            fb.ret(&[x]);
            fb.finish();
        }
        let fmt_caller = mb.declare_function(
            "<Error as core::fmt::Display>::fmt_18b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fmt_caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb.call(big_sw_callee, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // 2. LinkOnceOdr callee >220 insts with >=2 non-cold calls and >=2 cold panic
        //    blocks (even when NOT cold-heavy!) must NOT bypass threshold.
        let mut mc_meta = FunctionMeta::new(target.features);
        mc_meta.linkage = Linkage::LinkOnceOdr;
        let multi_call_bloat = mb.declare_function_with_meta(
            "visit_map_like_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            mc_meta,
        );
        {
            let mut fb = mb.build_function(multi_call_bloat);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            acc = fb.call(ext_a, &[acc], TypeId::I64, None, None).unwrap();
            acc = fb.call(ext_a, &[acc], TypeId::I64, None, None).unwrap();
            for i in 0u128..2 {
                let pbb = fb.create_block();
                let next = fb.create_block();
                fb.set_block_cold(pbb, true);
                for _ in 0..115 {
                    acc = fb.add(acc, one);
                }
                let lim = fb.const_int(TypeId::I64, i + 77);
                let bad = fb.icmp(ICmpPred::Eq, acc, lim);
                fb.branch(bad, pbb, next);
                fb.switch_to_block(pbb);
                fb.call(panic_fn, &[], TypeId::VOID, None, None);
                fb.unreachable();
                fb.switch_to_block(next);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        // 3. Tiny non-call leaf (<=40 insts) still inlines into a large (>500 non-cold) caller,
        //    while a call+panic callee stays outlined in that large caller.
        let mut tiny_meta = FunctionMeta::new(target.features);
        tiny_meta.inline_hint = true;
        tiny_meta.linkage = Linkage::Internal;
        let tiny_leaf = mb.declare_function_with_meta(
            "tiny_leaf_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            tiny_meta,
        );
        {
            let mut fb = mb.build_function(tiny_leaf);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            let y = fb.add(x, one);
            fb.ret(&[y]);
            fb.finish();
        }

        let mut cp_meta = FunctionMeta::new(target.features);
        cp_meta.inline_hint = true;
        cp_meta.linkage = Linkage::LinkOnceOdr;
        let call_panic_small = mb.declare_function_with_meta(
            "call_checked_small_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            cp_meta,
        );
        {
            let mut fb = mb.build_function(call_panic_small);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            acc = fb.call(ext_a, &[acc], TypeId::I64, None, None).unwrap();
            for i in 0u128..2 {
                let pbb = fb.create_block();
                let next = fb.create_block();
                fb.set_block_cold(pbb, true);
                for _ in 0..55 {
                    acc = fb.add(acc, one);
                }
                let lim = fb.const_int(TypeId::I64, i + 10);
                let bad = fb.icmp(ICmpPred::Eq, acc, lim);
                fb.branch(bad, pbb, next);
                fb.switch_to_block(pbb);
                fb.call(panic_fn, &[], TypeId::VOID, None, None);
                fb.unreachable();
                fb.switch_to_block(next);
            }
            acc = fb.add(acc, one);
            fb.ret(&[acc]);
            fb.finish();
        }

        let large_caller = mb.declare_function(
            "large_ser_caller_18b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(large_caller);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            for _ in 0..540 {
                acc = fb.add(acc, one);
            }
            acc = fb.call(multi_call_bloat, &[acc], TypeId::I64, None, None).unwrap();
            acc = fb.call(call_panic_small, &[acc], TypeId::I64, None, None).unwrap();
            acc = fb.call(tiny_leaf, &[acc], TypeId::I64, None, None).unwrap();
            fb.ret(&[acc]);
            fb.finish();
        }

        // 4. Warm (`!is_cold_heavy`) single-caller Internal callee (>220 insts, >=2 non-cold
        //    calls, >=2 cold panic blocks — `bfs$record=false` shape) called inside a `Tier::Hot`
        //    loop MUST still inline!
        let mut hot_bfs_meta = FunctionMeta::new(target.features);
        hot_bfs_meta.linkage = Linkage::Internal;
        let hot_bfs_callee = mb.declare_function_with_meta(
            "bfs_kernel_like_18b",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            hot_bfs_meta,
        );
        {
            let mut fb = mb.build_function(hot_bfs_callee);
            let mut acc = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            acc = fb.call(ext_a, &[acc], TypeId::I64, None, None).unwrap();
            acc = fb.call(ext_a, &[acc], TypeId::I64, None, None).unwrap();
            for i in 0u128..2 {
                let pbb = fb.create_block();
                let next = fb.create_block();
                fb.set_block_cold(pbb, true);
                for _ in 0..115 {
                    acc = fb.add(acc, one);
                }
                let lim = fb.const_int(TypeId::I64, i + 99);
                let bad = fb.icmp(ICmpPred::Eq, acc, lim);
                fb.branch(bad, pbb, next);
                fb.switch_to_block(pbb);
                fb.call(panic_fn, &[], TypeId::VOID, None, None);
                fb.unreachable();
                fb.switch_to_block(next);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let hot_loop_caller = mb.declare_function(
            "bfs_bench_main_18b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(hot_loop_caller);
            let n = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let done = fb.create_block();
            fb.switch_to_block(entry);
            let z = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, z)]);
            let step = fb.call(hot_bfs_callee, &[acc], TypeId::I64, None, None).unwrap();
            let ni = fb.add(i, one);
            let more = fb.icmp(ICmpPred::Ult, ni, n);
            fb.add_phi_incoming(i_phi, hdr, ni);
            fb.add_phi_incoming(acc_phi, hdr, step);
            fb.branch(more, hdr, done);
            fb.switch_to_block(done);
            fb.ret(&[step]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
            let cf = module.defined_func(caller_fid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = cf.insts[iid.index()];
                    inst.op == Opcode::Call
                        && matches!(
                            cf.aux_calls[inst.aux as usize].target,
                            CallTarget::Direct(cid) if cid == target_fid
                        )
                })
                .count()
        };
        assert_eq!(
            count_calls(fmt_caller, big_sw_callee),
            1,
            "single-caller 8-case switch >120 insts must stay outlined in Display::fmt"
        );
        assert_eq!(
            count_calls(large_caller, multi_call_bloat),
            1,
            "multi-call >220-inst panic-bearing single-caller Internal callee must stay outlined"
        );
        assert_eq!(
            count_calls(large_caller, call_panic_small),
            1,
            "call+panic callee must stay outlined once caller exceeds 500 non-cold insts"
        );
        assert_eq!(
            count_calls(large_caller, tiny_leaf),
            0,
            "tiny non-call leaf must still inline into large caller"
        );
        assert_eq!(
            count_calls(hot_loop_caller, hot_bfs_callee),
            0,
            "warm single-caller Internal bfs-shaped kernel at Tier::Hot must still inline"
        );
    }
}
