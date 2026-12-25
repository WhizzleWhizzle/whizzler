//! Release-only (`-O3`) Producer-Consumer Call-Pair & Loop Fusion (`FuseProducerConsumerPass`).
//!
//! 100% structural, general-purpose module pass (zero hardcoded function/crate/type names):
//! 1. Classifies non-EH **Producers** `P` (containing `>= 1` `i16` `ElemMap` loop writing a
//!    mutable slice/Vec buffer parameter), **Consumers** `C` (containing `>= 1` widening or
//!    chunked-widening reduction reading a slice/Vec parameter, plus optional 1-hop thin
//!    forwarding wrappers), and **Sync-Loop Wrappers** `S` (small counted loops calling `P`
//!    over `lo..=hi` on `&mut arr[p]` with simple post-call bookkeeping).
//! 2. Detects hot caller call-site pairs `(call_1, call_2)` — either direct `(P, C)` or
//!    sync-loop `(S, C)` — sharing the written-then-read buffer with no intervening aliasing
//!    writes.
//! 3. Synthesizes private `Linkage::Internal`, `no_inline = true` fused helpers
//!    (`__wz_fused_N` and `__wz_sync_fused_N`, bounded by `MAX_FUSED_HELPERS = 8` per module),
//!    hoists pure/readonly early-exit guards (e.g. optional alternate head checks), peels
//!    2-trip outer loops inside the private helper, and aligns matching 2-half perspective
//!    loops (`[0, 1]` vs `[s, s ^ 1]`) via commutative `i64` `add.wrap` so downstream
//!    `SimdLoopVecPass` emits a single write-through fused SIMD loop with zero reload of `dst`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, DataId, FuncEntry, FuncId, Function, FunctionMeta, ICmpPred,
    Inst, InstFlags, InstId, InstLink, LaneType, Linkage, Module, Opcode, ParamAttrs, RegionKind,
    Signature, SlotId, SwitchData, TypeId, ValueFlags, ValueId, VecWidth, Visibility,
    verify_function,
};
use wz_runtime::ContentCache;
use wz_target::OptLevel;

use crate::analysis::{
    AliasResult, CfgInfo, DomTree, EffectKind, EscapeKind, FnEffectSummary, LoopForest, alias,
    classify_callee_allocator, classify_inst_effect, compute_escape_map,
};
use crate::passes::simd_loop_vec::{
    ChunkedWideReducePlan, ElemMapPlan, analyze_chunked_wide_reduction, analyze_elem_map_or_prevec,
    analyze_widening_reduction, wide_acc_terms_equiv,
};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, operand_pool_span, replace_all_uses_with,
    replace_terminator_target, unlink_inst_clean,
};
use crate::passes::{
    CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass, SroaMem2RegPass,
    TinyConstLoopUnrollPass,
};
use crate::pipeline::{
    AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig,
    PreservedAnalyses, cfg_has_rpo_back_edge,
};

/// Maximum number of fused helper functions synthesized per module.
const MAX_FUSED_HELPERS: usize = 8;
/// Maximum live instructions in a classified Producer or Consumer function.
const MAX_PC_FUNC_INSTS: usize = 2000;
/// Maximum live instructions in a Sync-Loop Wrapper function.
const MAX_SYNC_WRAPPER_INSTS: usize = 350;
/// Maximum live instructions in a 1-hop thin Consumer forwarding wrapper.
const MAX_CONSUMER_WRAPPER_INSTS: usize = 220;

/// `-O3`-only module pass exposing adjacent producer-consumer loops for fused SIMD vectorization.
pub struct FuseProducerConsumerPass;

impl ModulePass for FuseProducerConsumerPass {
    fn name(&self) -> &'static str {
        "fuse-producer-consumer"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive
            || crate::optimize_for_size(cfg.level)
            || module.functions.len() < 2
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // O(|funcs|) fast linear prefilter: avoid building CFG/loop analyses on modules that
        // lack either an `i16` store producer candidate or an `i16->i32` widening consumer candidate.
        let mut prod_candidates: Vec<FuncId> = Vec::new();
        let mut cons_candidates: Vec<FuncId> = Vec::new();
        for f in &module.functions {
            if f.blocks.len() < 2
                || f.meta.cold
                || f.name.contains(".__wz_fused_")
                || f.name.contains(".__wz_sync_fused_")
            {
                continue;
            }
            let (is_p, is_c) = fast_prefilter_pc(f);
            if (!is_p && !is_c) || has_eh_or_unsupported_ops(f) {
                continue;
            }
            if is_p {
                prod_candidates.push(f.id);
            }
            if is_c {
                cons_candidates.push(f.id);
            }
        }
        if prod_candidates.is_empty() || cons_candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Stage 1: Structural classification of Producers, Consumers, and Sync-Loop Wrappers.
        let mut producers: FxHashMap<FuncId, ProducerInfo> = FxHashMap::default();
        for fid in prod_candidates {
            if let Some(f) = module.defined_func(fid)
                && let Some(info) = classify_producer(f, cfg)
            {
                producers.insert(fid, info);
            }
        }
        if producers.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut consumers: FxHashMap<FuncId, ConsumerInfo> = FxHashMap::default();
        for fid in cons_candidates {
            if let Some(f) = module.defined_func(fid)
                && let Some(info) = classify_consumer(f, cfg)
            {
                consumers.insert(fid, info);
            }
        }
        // Also classify 1-hop thin forwarding wrappers around classified Consumers
        // (e.g. small enum-dispatch or score-postprocess wrappers if not yet inlined).
        let base_consumers = consumers.clone();
        for f in &module.functions {
            if consumers.contains_key(&f.id)
                || f.meta.cold
                || !matches!(f.sig.returns.len(), 1 | 2)
                || f.name.contains(".__wz_fused_")
                || f.name.contains(".__wz_sync_fused_")
                || !f.aux_calls.iter().any(|cd| {
                    matches!(cd.target, CallTarget::Direct(c) if base_consumers.contains_key(&c))
                })
                || has_eh_or_unsupported_ops(f)
            {
                continue;
            }
            if let Some(winfo) = classify_consumer_wrapper(f, &base_consumers) {
                consumers.insert(f.id, winfo);
            }
        }
        if consumers.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut sync_wrappers: FxHashMap<FuncId, SyncWrapperInfo> = FxHashMap::default();
        for f in &module.functions {
            if f.meta.cold
                || f.blocks.len() < 2
                || !f.sig.returns.is_empty()
                || producers.contains_key(&f.id)
                || consumers.contains_key(&f.id)
                || f.name.contains(".__wz_fused_")
                || f.name.contains(".__wz_sync_fused_")
                || !f.aux_calls.iter().any(|cd| {
                    matches!(cd.target, CallTarget::Direct(c) if producers.contains_key(&c))
                })
                || has_eh_or_unsupported_ops(f)
            {
                continue;
            }
            if let Some(sinfo) = classify_sync_wrapper(f, &producers) {
                sync_wrappers.insert(f.id, sinfo);
            }
        }

        // Stage 2: Scan defined callers for direct `(P, C)` and sync-loop `(S, C)` pairs.
        // Zero-alloc `aux_calls` prefilter skips functions that cannot contain a matching call pair.
        // Note: callers may contain `InlineAsm` (e.g. prefetch hints) outside the `(call_1, call_2)`
        // span; `is_safe_intervening_inst` rejects any `InlineAsm` strictly between `call_1` and `call_2`.
        let caller_ids: Vec<FuncId> = module
            .functions
            .iter()
            .filter(|f| {
                !f.meta.cold
                    && !f.name.contains(".__wz_fused_")
                    && !f.name.contains(".__wz_sync_fused_")
                    && f.aux_calls.iter().any(|cd| {
                        matches!(
                            cd.target,
                            CallTarget::Direct(c)
                                if producers.contains_key(&c) || sync_wrappers.contains_key(&c)
                        )
                    })
                    && f.aux_calls.iter().any(|cd| {
                        matches!(cd.target, CallTarget::Direct(c) if consumers.contains_key(&c))
                    })
                    && !caller_has_eh(f)
            })
            .map(|f| f.id)
            .collect();
        if caller_ids.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Lazily compute module-wide `FnEffectSummary` ONLY when at least one candidate caller exists!
        let effects_arc = analyses.effects_arc(module);
        let effects = Some(effects_arc.as_ref());

        let mut helper_count = 0usize;
        let mut any_changed = false;
        let mut direct_helper_cache: FxHashMap<DirectHelperKey, FuncId> = FxHashMap::default();
        let mut sync_helper_cache: FxHashMap<SyncHelperKey, FuncId> = FxHashMap::default();

        for caller_id in caller_ids {
            if helper_count >= MAX_FUSED_HELPERS {
                break;
            }
            // Limit per caller to avoid quadratic rewrites on huge functions.
            for _ in 0..4 {
                if helper_count >= MAX_FUSED_HELPERS {
                    break;
                }
                let pair_opt = {
                    let Some(caller) = module.defined_func(caller_id) else {
                        break;
                    };
                    find_caller_pc_pair(caller, &producers, &consumers, &sync_wrappers)
                };
                let Some(pair) = pair_opt else {
                    break;
                };
                match pair {
                    CallerPair::Direct(dp) => {
                        let key = DirectHelperKey {
                            prod_fid: dp.prod_fid,
                            cons_fid: dp.cons_fid,
                            shared_param_map: dp.c_arg_to_p_param.clone(),
                        };
                        let helper_fid = if let Some(&cached) = direct_helper_cache.get(&key) {
                            cached
                        } else {
                            let Some(hf) = synthesize_direct_fused_helper(
                                module,
                                &dp,
                                &producers[&dp.prod_fid],
                                &consumers[&dp.cons_fid],
                                &consumers,
                                effects,
                                cfg,
                                helper_count,
                            ) else {
                                break;
                            };
                            helper_count += 1;
                            direct_helper_cache.insert(key, hf);
                            hf
                        };
                        if rewrite_caller_direct_pair(
                            module,
                            caller_id,
                            &dp,
                            &producers[&dp.prod_fid],
                            helper_fid,
                        ) {
                            any_changed = true;
                        } else {
                            break;
                        }
                    }
                    CallerPair::Sync(sp) => {
                        let sinfo = &sync_wrappers[&sp.sync_fid];
                        let pinfo = &producers[&sinfo.prod_fid];
                        let cinfo = &consumers[&sp.cons_fid];
                        // Compute inner direct spec + ctx field arg mapping BEFORE cache lookup
                        // so callers passing different `C` arguments NEVER share the wrong helper!
                        let Some((inner_dp, ctx_field_arg_mapping)) = build_sync_inner_direct_spec(
                            module,
                            caller_id,
                            sinfo,
                            pinfo,
                            cinfo,
                            &sp,
                        ) else {
                            break;
                        };
                        // Verify post-call bookkeeping no-alias against THIS caller's arguments
                        // unconditionally BEFORE `sync_helper_cache` lookup so a cache hit from an
                        // earlier safe caller NEVER skips verification for an aliasing second caller!
                        let post_call_ok = match (
                            module.defined_func(sp.sync_fid),
                            module.defined_func(caller_id),
                            module.defined_func(sp.cons_fid),
                        ) {
                            (Some(sync_fn), Some(caller_fn), Some(cons_fn)) => {
                                verify_sync_post_call_noalias_with_consumer(
                                    module,
                                    sync_fn,
                                    caller_fn,
                                    cons_fn,
                                    sinfo,
                                    &sp,
                                    &ctx_field_arg_mapping,
                                )
                            }
                            _ => false,
                        };
                        if !post_call_ok {
                            break;
                        }
                        let cache_key = SyncHelperKey {
                            sync_fid: sp.sync_fid,
                            cons_fid: sp.cons_fid,
                            c_src_param_idx: sp.c_src_param_idx,
                            inner_shared_param_map: inner_dp.c_arg_to_p_param.clone(),
                            ctx_field_arg_mapping: ctx_field_arg_mapping.clone(),
                        };
                        let sync_helper_fid = if let Some(&cached) =
                            sync_helper_cache.get(&cache_key)
                        {
                            cached
                        } else {
                            let inner_key = DirectHelperKey {
                                prod_fid: inner_dp.prod_fid,
                                cons_fid: inner_dp.cons_fid,
                                shared_param_map: inner_dp.c_arg_to_p_param.clone(),
                            };
                            let inner_fused_fid = if let Some(&cached) =
                                direct_helper_cache.get(&inner_key)
                            {
                                cached
                            } else {
                                if helper_count >= MAX_FUSED_HELPERS {
                                    break;
                                }
                                let Some(hf) = synthesize_direct_fused_helper(
                                    module,
                                    &inner_dp,
                                    pinfo,
                                    cinfo,
                                    &consumers,
                                    effects,
                                    cfg,
                                    helper_count,
                                ) else {
                                    break;
                                };
                                helper_count += 1;
                                direct_helper_cache.insert(inner_key, hf);
                                hf
                            };
                            if helper_count >= MAX_FUSED_HELPERS {
                                break;
                            }
                            let Some(shf) = synthesize_sync_fused_helper(
                                module,
                                &sp,
                                sinfo,
                                cinfo,
                                inner_fused_fid,
                                &inner_dp,
                                cfg,
                                helper_count,
                            ) else {
                                break;
                            };
                            helper_count += 1;
                            sync_helper_cache.insert(cache_key, shf);
                            shf
                        };
                        if rewrite_caller_sync_pair(
                            module,
                            caller_id,
                            &sp,
                            sinfo,
                            sync_helper_fid,
                        ) {
                            any_changed = true;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        if any_changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// =========================================================================
// Fast Prefilter & Structural Classification
// =========================================================================

fn caller_has_eh(func: &Function) -> bool {
    if func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::EhScope { .. }))
    {
        return true;
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            if matches!(
                op,
                Opcode::Invoke
                    | Opcode::LandingPad
                    | Opcode::Resume
                    | Opcode::CleanupPad
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupRet
                    | Opcode::CatchRet
            ) {
                return true;
            }
        }
    }
    false
}

fn has_eh_or_unsupported_ops(func: &Function) -> bool {
    if func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::EhScope { .. }))
    {
        return true;
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            if matches!(
                op,
                Opcode::Invoke
                    | Opcode::LandingPad
                    | Opcode::Resume
                    | Opcode::CleanupPad
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupRet
                    | Opcode::CatchRet
                    | Opcode::InlineAsm
                    | Opcode::TailCall
                    | Opcode::IndirectCall
            ) {
                return true;
            }
        }
    }
    false
}

fn count_live_insts(func: &Function) -> usize {
    let mut n = 0usize;
    for bi in 0..func.blocks.len() {
        n += func.block_insts(BlockId::from_usize(bi)).count();
    }
    n
}

fn param_is_readonly(func: &Function, param_idx: usize) -> bool {
    func.params
        .get(param_idx)
        .and_then(|&p| func.value_meta(p))
        .is_some_and(|m| m.flags.contains(ValueFlags::READ_ONLY))
}

/// Returns `(maybe_producer, maybe_consumer)` in a single early-exiting linear scan.
fn fast_prefilter_pc(func: &Function) -> (bool, bool) {
    let has_mut_ptr_param = func
        .sig
        .params
        .iter()
        .enumerate()
        .any(|(i, &ty)| ty == TypeId::PTR && !param_is_readonly(func, i));
    let has_ptr_param = func.sig.params.contains(&TypeId::PTR);
    let ret_ok = matches!(func.sig.returns.len(), 1 | 2)
        && func.sig.returns.iter().all(|t| t.int_bits().is_some());

    let mut has_i16_load = false;
    let mut has_i16_store = false;
    let mut has_ext = false;
    let mut has_mul = false;
    let mut live_insts = 0usize;

    let v128_i16 = TypeId::vec(VecWidth::V128, LaneType::I16);
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live_insts += 1;
            if live_insts > MAX_PC_FUNC_INSTS {
                return (false, false);
            }
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Load => {
                    if matches!(func.value_type(inst.result), Some(t) if t == TypeId::I16 || t == v128_i16)
                    {
                        has_i16_load = true;
                    }
                }
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2
                        && matches!(func.value_type(ValueId::new(ops[1])), Some(t) if t == TypeId::I16 || t == v128_i16)
                    {
                        has_i16_store = true;
                    }
                }
                Opcode::SExt | Opcode::ZExt => has_ext = true,
                Opcode::Mul => has_mul = true,
                _ => {}
            }
        }
    }
    let is_p = func.sig.returns.is_empty() && has_mut_ptr_param && has_i16_load && has_i16_store;
    let is_c = has_ptr_param && ret_ok && has_i16_load && has_ext && has_mul;
    (is_p, is_c)
}

/// Buffer access descriptor traced back to a function parameter:
/// - `field_off = None`: `params[param_idx]` is the raw buffer base pointer (`*const i16` / `*mut i16`).
/// - `field_off = Some(off)`: data pointer is loaded from `PtrOffset(params[param_idx], off)`
///   (e.g. `&Vec<i16>` where `ptr` lives at `off = 8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ParamBufAccess {
    param_idx: usize,
    field_off: Option<i64>,
}

/// Traces a slice base pointer back through `PtrOffset`s (and at most one `Load` from a struct
/// field at constant offset `off`) to its originating parameter.
fn trace_ptr_to_param(func: &Function, ptr: ValueId) -> Option<ParamBufAccess> {
    let mut cur = ptr;
    for _ in 0..8 {
        if let Some(idx) = func.params.iter().position(|&p| p == cur) {
            return Some(ParamBufAccess {
                param_idx: idx,
                field_off: None,
            });
        }
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                cur = ValueId::new(ops[0]);
            }
            Opcode::Select if ops.len() >= 3 => {
                let t = trace_ptr_to_param(func, ValueId::new(ops[1]))?;
                let f = trace_ptr_to_param(func, ValueId::new(ops[2]))?;
                return (t == f).then_some(t);
            }
            Opcode::Load if !ops.is_empty() => {
                let addr = ValueId::new(ops[0]);
                let (root, off) = decompose_ptr_const_offset(func, addr);
                if let Some(idx) = func.params.iter().position(|&p| p == root) {
                    return Some(ParamBufAccess {
                        param_idx: idx,
                        field_off: Some(off),
                    });
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn decompose_ptr_const_offset(func: &Function, mut p: ValueId) -> (ValueId, i64) {
    let mut total = 0i64;
    for _ in 0..8 {
        let Some(meta) = func.value_meta(p) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let inst = func.insts[meta.def as usize];
        if inst.op == Opcode::PtrOffset {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2
                && let Some((c, _)) = const_int_of(func, ValueId::new(ops[1]))
            {
                total = total.wrapping_add(c as i64);
                p = ValueId::new(ops[0]);
                continue;
            }
        }
        break;
    }
    (p, total)
}

#[derive(Clone, Debug)]
struct ProducerInfo {
    dst: ParamBufAccess,
}

#[derive(Clone, Debug)]
struct ConsumerInfo {
    /// Candidate buffer parameters read by the consumer's widening reduction loop(s).
    srcs: Vec<ParamBufAccess>,
    /// If `Some(inner_fid)`, this consumer is a 1-hop thin forwarding wrapper calling `inner_fid`.
    wrapper_of: Option<FuncId>,
}

fn classify_producer(func: &Function, cfg: &OptPipelineConfig) -> Option<ProducerInfo> {
    // Only void producers can be safely fused by replacing `call P; call C` with `call fused`.
    if !func.sig.returns.is_empty() {
        return None;
    }
    let mut cache = FunctionAnalysisCache::new();
    if !cfg_has_rpo_back_edge(cache.cfg(func)) {
        return None;
    }
    let (cfg_info, _dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);
    for lp in &loops.loops {
        if !lp.children.is_empty() {
            continue;
        }
        let Some(plan) = analyze_elem_map_or_prevec(func, cfg_info, lp, cold_tiers, cfg) else {
            continue;
        };
        if plan.elem_bytes != 2 {
            continue;
        }
        let Some(dst) = trace_ptr_to_param(func, plan.dst_base) else {
            continue;
        };
        if param_is_readonly(func, dst.param_idx) {
            continue;
        }
        return Some(ProducerInfo { dst });
    }
    None
}

fn classify_consumer(func: &Function, cfg: &OptPipelineConfig) -> Option<ConsumerInfo> {
    let mut cache = FunctionAnalysisCache::new();
    if !cfg_has_rpo_back_edge(cache.cfg(func)) {
        return None;
    }
    let (cfg_info, _dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);
    let mut srcs: Vec<ParamBufAccess> = Vec::new();
    for lp in &loops.loops {
        if lp.children.len() == 1
            && let Some(cplan) =
                analyze_chunked_wide_reduction(func, cfg_info, loops, lp, cold_tiers, cfg)
        {
            for &b in &cplan.bases {
                if let Some(acc) = trace_ptr_to_param(func, b)
                    && !srcs.contains(&acc)
                {
                    srcs.push(acc);
                }
            }
        }
        if lp.children.is_empty()
            && let Some(wplan) = analyze_widening_reduction(func, cfg_info, lp, cold_tiers, cfg)
        {
            for &b in &wplan.bases {
                if let Some(acc) = trace_ptr_to_param(func, b)
                    && !srcs.contains(&acc)
                {
                    srcs.push(acc);
                }
            }
        }
    }
    if srcs.is_empty() {
        return None;
    }
    Some(ConsumerInfo {
        srcs,
        wrapper_of: None,
    })
}

fn classify_consumer_wrapper(
    func: &Function,
    base_consumers: &FxHashMap<FuncId, ConsumerInfo>,
) -> Option<ConsumerInfo> {
    if !matches!(func.sig.returns.len(), 1 | 2)
        || count_live_insts(func) > MAX_CONSUMER_WRAPPER_INSTS
    {
        return None;
    }
    let mut found_inner: Option<(FuncId, Vec<ParamBufAccess>)> = None;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Call {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(callee) = cd.target else {
                continue;
            };
            let Some(cinfo) = base_consumers.get(&callee) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            let mut mapped_srcs = Vec::new();
            for &src in &cinfo.srcs {
                let Some(&arg_raw) = ops.get(src.param_idx) else {
                    continue;
                };
                let arg = ValueId::new(arg_raw);
                if let Some(pidx) = func.params.iter().position(|&p| p == arg) {
                    let acc = ParamBufAccess {
                        param_idx: pidx,
                        field_off: src.field_off,
                    };
                    if !mapped_srcs.contains(&acc) {
                        mapped_srcs.push(acc);
                    }
                }
            }
            if !mapped_srcs.is_empty() {
                found_inner = Some((callee, mapped_srcs));
                break;
            }
        }
    }
    let (inner_fid, srcs) = found_inner?;
    Some(ConsumerInfo {
        srcs,
        wrapper_of: Some(inner_fid),
    })
}

/// Pure/readonly entry-block guard in a Sync-Loop Wrapper `S` under which `S` immediately
/// returns with zero side effects (e.g. `load(ctx + 608) == null -> ret`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SyncNoopGuard {
    ctx_field_off: i64,
    load_ty: TypeId,
    pred: ICmpPred,
    const_bits: u128,
    noop_on_true: bool,
}

/// Descriptor for a Sync-Loop Wrapper `S(ctx, idx, ...)` that runs a loop over `p in lo..=hi`
/// calling Producer `P(..., &mut arr[p], ...)` with simple post-call bookkeeping.
#[derive(Clone, Debug)]
struct SyncWrapperInfo {
    prod_fid: FuncId,
    /// Parameter index of `ctx` holding the array pointer (or raw array base).
    ctx_param_idx: usize,
    /// Parameter index of `idx` (`hi`, inclusive upper bound of the sync loop).
    idx_param_idx: usize,
    /// Optional byte offset inside `ctx` where the `Vec`/slice array pointer is loaded from
    /// (e.g. `208 + 8 = 216` for `self.acc.ptr`; `None` if `ctx` IS the array base pointer).
    arr_ptr_field_off: Option<i64>,
    /// Element byte stride of `arr[p]` (e.g. `24` for `Vec<Accumulator>`).
    arr_elem_stride: i64,
    /// Block & instruction of the `Call` to `P` inside `loop_S`.
    call_p_bb: BlockId,
    call_p_iid: InstId,
    /// Loop header and induction variable `p` of `loop_S`.
    loop_hdr: BlockId,
    loop_blocks: Vec<BlockId>,
    p_iv_val: ValueId,
    /// True if `p` runs up to `idx` inclusive (`is_last = (p == idx)`).
    inclusive_end: bool,
    /// Optional pure/readonly entry guard under which `S` is a 0-side-effect no-op.
    entry_noop_guard: Option<SyncNoopGuard>,
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

fn swap_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

/// Peels redundant zero-offset `PtrOffset(p, 0)` wrappers.
fn peel_zero_ptr_offset(func: &Function, mut p: ValueId) -> ValueId {
    for _ in 0..4 {
        let Some(meta) = func.value_meta(p) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let inst = func.insts[meta.def as usize];
        if inst.op == Opcode::PtrOffset {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0)
            {
                p = ValueId::new(ops[0]);
                continue;
            }
        }
        break;
    }
    p
}

/// Matches `ptr == arr_base + p * stride` (or `PtrOffset(arr_base, Shl(p, shift))`),
/// peeling zero-offset `PtrOffset(ptr, 0)`, returning `(ctx_param_idx, arr_ptr_field_off, stride)`.
fn match_indexed_array_elem(
    func: &Function,
    ptr: ValueId,
    p_iv: ValueId,
) -> Option<(usize, Option<i64>, i64)> {
    let ptr = peel_zero_ptr_offset(func, ptr);
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    let stride = match_linear_scale_of(func, off, p_iv)?;
    let acc = trace_ptr_to_param(func, base)?;
    Some((acc.param_idx, acc.field_off, stride))
}

fn match_linear_scale_of(func: &Function, off: ValueId, idx: ValueId) -> Option<i64> {
    if off == idx {
        return Some(1);
    }
    let meta = func.value_meta(off)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Mul => {
            if a == idx {
                const_int_of(func, b).map(|(c, _)| c as i64)
            } else if b == idx {
                const_int_of(func, a).map(|(c, _)| c as i64)
            } else {
                None
            }
        }
        Opcode::Shl if a == idx => const_int_of(func, b).and_then(|(s, _)| {
            (s < 62).then_some(1i64 << (s as u32))
        }),
        _ => None,
    }
}

/// Matches `v` as `ICmp(pred, Load(PtrOffset(ctx, off)), const_bits)` (or swapped),
/// returning `(ctx_field_off, load_ty, norm_pred, const_bits, load_iid)` where `norm_pred`
/// compares `loaded <pred> const_bits`.
fn match_ctx_field_const_cmp(
    func: &Function,
    cond: ValueId,
    ctx: ValueId,
) -> Option<(i64, TypeId, ICmpPred, u128, InstId)> {
    let cm = func.value_meta(cond)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(ci.aux)?;
    let cops = func.inst_raw_operands(&ci);
    if cops.len() < 2 {
        return None;
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let const_or_null = |v: ValueId| -> Option<u128> {
        if let Some((c, _)) = const_int_of(func, v) {
            return Some(c);
        }
        let vm = func.value_meta(v)?;
        if !vm.flags.contains(ValueFlags::IS_PARAM)
            && func.insts[vm.def as usize].op == Opcode::ConstZero
        {
            return Some(0);
        }
        None
    };
    let match_ctx_load = |v: ValueId| -> Option<(i64, TypeId, InstId)> {
        let vm = func.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let load_iid = InstId::new(vm.def);
        let vi = func.insts[load_iid.index()];
        if vi.op != Opcode::Load {
            return None;
        }
        let load_ty = func.value_type(v)?;
        let addr = ValueId::new(*func.inst_raw_operands(&vi).first()?);
        let (root, off) = decompose_ptr_const_offset(func, addr);
        (root == ctx).then_some((off, load_ty, load_iid))
    };
    if let Some((off, load_ty, load_iid)) = match_ctx_load(cl)
        && let Some(c) = const_or_null(cr)
    {
        return Some((off, load_ty, pred, c, load_iid));
    }
    if let Some((off, load_ty, load_iid)) = match_ctx_load(cr)
        && let Some(c) = const_or_null(cl)
    {
        return Some((off, load_ty, swap_icmp_pred(pred), c, load_iid));
    }
    None
}

/// Checks if `start_bb` immediately returns with zero side effects (following only unconditional
/// `Jump`s and `LifetimeEnd`/`Return` instructions).
fn is_immediate_noop_return(func: &Function, start_bb: BlockId) -> bool {
    let mut cur = start_bb;
    for _ in 0..8 {
        for iid in func.block_insts(cur) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Jump => {
                    cur = BlockId::new(func.inst_raw_operands(&inst)[0]);
                    break;
                }
                Opcode::Return => return true,
                _ => return false,
            }
        }
        let term = func.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return false;
        }
        if func.insts[term.index()].op == Opcode::Return {
            // Check all insts before return in `cur` are pure/lifetime.
            let ok = func.block_insts(cur).all(|iid| {
                matches!(
                    func.insts[iid.index()].op,
                    Opcode::Phi | Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::Return
                )
            });
            return ok;
        }
        if func.insts[term.index()].op != Opcode::Jump {
            return false;
        }
    }
    false
}

/// Detects an optional pure/readonly entry-block guard in `S` under which `S` returns with zero
/// side effects (e.g. `if self.evaluator.is_none() { return; }`).
fn detect_sync_entry_noop_guard(func: &Function, ctx: ValueId) -> Option<SyncNoopGuard> {
    let entry = BlockId::new(0);
    for iid in func.block_insts(entry) {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::Phi | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
        ) {
            continue;
        }
        match classify_inst_effect(func, &inst, None) {
            EffectKind::Pure | EffectKind::ReadOnly => {}
            _ => return None,
        }
    }
    let term = func.blocks[entry.index()].last_inst;
    if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
        return None;
    }
    let bops = func.inst_raw_operands(&func.insts[term.index()]);
    let cond = ValueId::new(bops[0]);
    let bt = BlockId::new(bops[1]);
    let bf = BlockId::new(bops[2]);
    let (ctx_field_off, load_ty, pred, const_bits, _load_iid) =
        match_ctx_field_const_cmp(func, cond, ctx)?;
    if is_immediate_noop_return(func, bt) && !is_immediate_noop_return(func, bf) {
        Some(SyncNoopGuard {
            ctx_field_off,
            load_ty,
            pred,
            const_bits,
            noop_on_true: true,
        })
    } else if is_immediate_noop_return(func, bf) && !is_immediate_noop_return(func, bt) {
        Some(SyncNoopGuard {
            ctx_field_off,
            load_ty,
            pred,
            const_bits,
            noop_on_true: false,
        })
    } else {
        None
    }
}

/// Verifies that every block reachable from `loop_S`'s non-cold exit(s) to `Return` contains
/// ZERO side-effecting instructions (only pure/readonly/lifetime/CFG/return)!
fn verify_sync_post_loop_clean(
    func: &Function,
    cfg_info: &CfgInfo,
    loop_blocks: &[BlockId],
    loop_set: &FxHashSet<BlockId>,
) -> bool {
    let mut work: Vec<BlockId> = Vec::new();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    for &bb in loop_blocks {
        for &s in cfg_info.succs(bb) {
            if !loop_set.contains(&s) && !is_cold_term(func, s) && visited.insert(s) {
                work.push(s);
            }
        }
    }
    if work.is_empty() {
        return false;
    }
    while let Some(bb) = work.pop() {
        if loop_set.contains(&bb) {
            return false;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::Return
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => match classify_inst_effect(func, &inst, None) {
                    EffectKind::Pure | EffectKind::ReadOnly => {}
                    _ => return false,
                },
            }
        }
        for &s in cfg_info.succs(bb) {
            if !is_cold_term(func, s) && visited.insert(s) {
                work.push(s);
            }
        }
    }
    true
}

/// Checks if `back_v` is `p_iv + 1` (either `Add(p_iv, 1)` or Rust `RangeInclusive`'s
/// `ExtractResult(UAddOverflow(p_iv, 1), 0)`), returning `Some(optional_ovf_pair)`.
fn match_sync_iv_step_one(func: &Function, back_v: ValueId, p_iv: ValueId) -> Option<Option<ValueId>> {
    let bm = func.value_meta(back_v)?;
    if bm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let bi = func.insts[bm.def as usize];
    let bops = func.inst_raw_operands(&bi);
    match bi.op {
        Opcode::Add if bops.len() >= 2 => {
            let (a, b) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
            let ok = (a == p_iv && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == p_iv && const_int_of(func, a).is_some_and(|(c, _)| c == 1));
            ok.then_some(None)
        }
        Opcode::ExtractResult if bi.aux == 0 && !bops.is_empty() => {
            let pair = ValueId::new(bops[0]);
            let pm = func.value_meta(pair)?;
            if pm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let pi = func.insts[pm.def as usize];
            if pi.op != Opcode::AddOverflow || pi.flags.contains(InstFlags::SIGNED) {
                return None;
            }
            let pops = func.inst_raw_operands(&pi);
            if pops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
            let ok = (a == p_iv && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == p_iv && const_int_of(func, a).is_some_and(|(c, _)| c == 1));
            ok.then_some(Some(pair))
        }
        _ => None,
    }
}

/// When `back_v` comes from `UAddOverflow(p_iv, 1)`, verifies that `latch` exits the loop
/// cleanly when the overflow flag (`ExtractResult(pair, 1)`) is true (never wrapping back to `hdr`)!
fn verify_uadd_ovf_exits_loop(
    func: &Function,
    latch: BlockId,
    loop_set: &FxHashSet<BlockId>,
    pair: ValueId,
) -> bool {
    let term = func.blocks[latch.index()].last_inst;
    if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
        return false;
    }
    let bops = func.inst_raw_operands(&func.insts[term.index()]);
    let cond = ValueId::new(bops[0]);
    let bt = BlockId::new(bops[1]);
    let bf = BlockId::new(bops[2]);
    let Some(cm) = func.value_meta(cond) else {
        return false;
    };
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op == Opcode::ExtractResult
        && ci.aux == 1
        && func
            .inst_raw_operands(&ci)
            .first()
            .is_some_and(|&w| ValueId::new(w) == pair)
    {
        return !loop_set.contains(&bt) && !is_cold_term(func, bt) && loop_set.contains(&bf);
    }
    false
}

fn classify_sync_wrapper(
    func: &Function,
    producers: &FxHashMap<FuncId, ProducerInfo>,
) -> Option<SyncWrapperInfo> {
    if count_live_insts(func) > MAX_SYNC_WRAPPER_INSTS {
        return None;
    }
    let mut cache = FunctionAnalysisCache::new();
    if !cfg_has_rpo_back_edge(cache.cfg(func)) {
        return None;
    }
    let (cfg_info, _dom, loops, _cold) = cache.cfg_dom_loops_cold_tiers(func, None);

    for lp in &loops.loops {
        if !lp.children.is_empty() || lp.latches.len() != 1 {
            continue;
        }
        let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        // Find the single direct call to a classified Producer `P` inside `lp`.
        let mut prod_calls = Vec::new();
        let mut other_non_cold_calls = 0usize;
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Call
                    && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(callee) = cd.target
                {
                    if producers.contains_key(&callee) {
                        prod_calls.push((bb, iid, callee));
                    } else {
                        other_non_cold_calls += 1;
                    }
                }
            }
        }
        if prod_calls.len() != 1 || other_non_cold_calls > 0 {
            continue;
        }
        let (call_p_bb, call_p_iid, prod_fid) = prod_calls[0];
        let pinfo = &producers[&prod_fid];
        let call_ops = func.inst_raw_operands(&func.insts[call_p_iid.index()]);
        let dst_arg = ValueId::new(*call_ops.get(pinfo.dst.param_idx)?);

        // Find step-1 `i64` IV `p_iv` in `lp.header` whose upper bound matches an `i64` param `idx`!
        let hdr = lp.header;
        let latch = lp.latches[0];
        let mut matched_iv = None;
        for iid in func.block_insts(hdr) {
            let phi = func.insts[iid.index()];
            if phi.op != Opcode::Phi {
                break;
            }
            if func.value_type(phi.result) != Some(TypeId::I64) {
                continue;
            }
            let incs = func.phi_incomings(&phi);
            let Some(&(_, back_v)) = incs.iter().find(|&&(pred, _)| pred == latch) else {
                continue;
            };
            // Verify `back_v = p_iv + 1` (either `Add` or `RangeInclusive`'s `add_overflow.u`).
            let Some(ovf_pair) = match_sync_iv_step_one(func, back_v, phi.result) else {
                continue;
            };
            if let Some(pair) = ovf_pair
                && !verify_uadd_ovf_exits_loop(func, latch, &loop_set, pair)
            {
                continue;
            }

            // Check `dst_arg == arr_base(ctx) + p_iv * stride`.
            let Some((ctx_param_idx, arr_ptr_field_off, arr_elem_stride)) =
                match_indexed_array_elem(func, dst_arg, phi.result)
            else {
                continue;
            };

            // Check loop exit condition strictly proves inclusive `..=idx_param`!
            if let Some((idx_param_idx, inclusive_end)) = match_sync_loop_bound(
                func,
                &lp.blocks,
                &loop_set,
                hdr,
                latch,
                call_p_bb,
                phi.result,
                back_v,
            ) {
                matched_iv = Some((
                    phi.result,
                    ctx_param_idx,
                    idx_param_idx,
                    arr_ptr_field_off,
                    arr_elem_stride,
                    inclusive_end,
                ));
                break;
            }
        }
        let Some((
            p_iv_val,
            ctx_param_idx,
            idx_param_idx,
            arr_ptr_field_off,
            arr_elem_stride,
            inclusive_end,
        )) = matched_iv
        else {
            continue;
        };

        // Ensure `call_p_bb` has a clean linear path from `call_p_iid` to `lp` exit/latch
        // AND `S` has ZERO post-loop side-effecting instructions after `loop_S`!
        if !verify_sync_post_call_simple(func, cfg_info, &loop_set, hdr, call_p_bb, call_p_iid)
            || !verify_sync_post_loop_clean(func, cfg_info, &lp.blocks, &loop_set)
        {
            continue;
        }

        let entry_noop_guard = detect_sync_entry_noop_guard(func, func.params[ctx_param_idx]);

        return Some(SyncWrapperInfo {
            prod_fid,
            ctx_param_idx,
            idx_param_idx,
            arr_ptr_field_off,
            arr_elem_stride,
            call_p_bb,
            call_p_iid,
            loop_hdr: hdr,
            loop_blocks: lp.blocks.clone(),
            p_iv_val,
            inclusive_end,
            entry_noop_guard,
        });
    }
    None
}

fn match_sync_loop_bound(
    func: &Function,
    loop_blocks: &[BlockId],
    loop_set: &FxHashSet<BlockId>,
    loop_hdr: BlockId,
    loop_latch: BlockId,
    call_p_bb: BlockId,
    p_iv: ValueId,
    p_next: ValueId,
) -> Option<(usize, bool)> {
    for &bb in loop_blocks {
        // A top-tested header branch executes strictly BEFORE `call_p_iid` ONLY when
        // `call_p_bb != loop_hdr`; if `call_p_bb == loop_hdr` (e.g. a 1-block loop where
        // `loop_hdr == loop_latch == call_p_bb`), the terminator branch executes AFTER
        // `call_p_iid` and MUST be analyzed as a bottom-tested latch check!
        let is_top_check = bb == loop_hdr && call_p_bb != loop_hdr;
        let is_bottom_check = bb == loop_latch && (bb != loop_hdr || call_p_bb == loop_hdr);
        if !is_top_check && !is_bottom_check {
            continue;
        }
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        let bt = BlockId::new(ops[1]);
        let bf = BlockId::new(ops[2]);
        let cont_on_true =
            if loop_set.contains(&bt) && !loop_set.contains(&bf) && !is_cold_term(func, bf) {
                true
            } else if loop_set.contains(&bf) && !loop_set.contains(&bt) && !is_cold_term(func, bt) {
                false
            } else {
                continue;
            };
        let cond = ValueId::new(ops[0]);
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let raw_pred = ICmpPred::from_u16(ci.aux)?;
        // `cont_pred` holds when the loop CONTINUES.
        let cont_pred = if cont_on_true {
            raw_pred
        } else {
            invert_icmp_pred(raw_pred)
        };
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

        // Normalize so `lhs` is `p_iv` or `p_next`, swapping `cont_pred` when `(cl, cr)` are swapped!
        let (lhs, rhs, eff_pred) = if cl == p_iv || cl == p_next {
            (cl, cr, cont_pred)
        } else if cr == p_iv || cr == p_next {
            (cr, cl, swap_icmp_pred(cont_pred))
        } else {
            continue;
        };

        // Helper: matches `rhs == idx_param + 1` ONLY when proven non-overflowing (`NUW` flag).
        let match_idx_plus_one_nuw = |v: ValueId| -> Option<usize> {
            let vm = func.value_meta(v)?;
            if vm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let vi = func.insts[vm.def as usize];
            if vi.op != Opcode::Add || !vi.flags.contains(InstFlags::NUW) {
                return None;
            }
            let vops = func.inst_raw_operands(&vi);
            if vops.len() < 2 {
                return None;
            }
            let (x, y) = (ValueId::new(vops[0]), ValueId::new(vops[1]));
            if let Some(pidx) = func.params.iter().position(|&p| p == x)
                && const_int_of(func, y).is_some_and(|(c, _)| c == 1)
            {
                return Some(pidx);
            }
            if let Some(pidx) = func.params.iter().position(|&p| p == y)
                && const_int_of(func, x).is_some_and(|(c, _)| c == 1)
            {
                return Some(pidx);
            }
            None
        };

        if is_top_check {
            // Top-tested loop header (BEFORE `call P(p_iv)`):
            // - Continue iff `p_iv <= idx_param` (`Ule`/`Sle`) => inclusive `0..=idx_param`!
            // - Continue iff `p_iv < idx_param + 1` (`Ult` with `NUW`) => inclusive `0..=idx_param`!
            // NEVER accept `Ult`/`Slt`/`Ne` against `idx_param` (that is exclusive `0..idx_param`)!
            if lhs == p_iv {
                if let Some(pidx) = func.params.iter().position(|&p| p == rhs)
                    && matches!(eff_pred, ICmpPred::Ule | ICmpPred::Sle)
                {
                    return Some((pidx, true));
                }
                if eff_pred == ICmpPred::Ult
                    && let Some(pidx) = match_idx_plus_one_nuw(rhs)
                {
                    return Some((pidx, true));
                }
            }
        } else {
            // Bottom-tested latch (strictly AFTER `call P(p_iv)`):
            // - Continue iff `p_iv < idx_param` (`Ult`/`Slt`) or `p_iv != idx_param` (`Ne`)
            //   => exits right AFTER running `p_iv == idx_param` (inclusive)!
            // - Continue iff `p_next <= idx_param` (`Ule`/`Sle`)
            //   => runs `p_iv == idx_param`, then `p_next = idx_param + 1 > idx_param` -> exits (inclusive)!
            // - Continue iff `p_next < idx_param + 1` (`Ult` with `NUW`) => inclusive!
            if lhs == p_iv
                && let Some(pidx) = func.params.iter().position(|&p| p == rhs)
                && matches!(eff_pred, ICmpPred::Ult | ICmpPred::Slt | ICmpPred::Ne)
            {
                return Some((pidx, true));
            }
            if lhs == p_next {
                if let Some(pidx) = func.params.iter().position(|&p| p == rhs)
                    && matches!(eff_pred, ICmpPred::Ule | ICmpPred::Sle)
                {
                    return Some((pidx, true));
                }
                if eff_pred == ICmpPred::Ult
                    && let Some(pidx) = match_idx_plus_one_nuw(rhs)
                {
                    return Some((pidx, true));
                }
            }
        }
    }
    None
}

fn is_cold_term(func: &Function, bb: BlockId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    last.is_valid()
        && matches!(
            func.insts[last.index()].op,
            Opcode::Unreachable | Opcode::Trap
        )
}

fn verify_sync_post_call_simple(
    func: &Function,
    _cfg_info: &CfgInfo,
    loop_set: &FxHashSet<BlockId>,
    hdr: BlockId,
    call_bb: BlockId,
    call_iid: InstId,
) -> bool {
    let mut cur = call_bb;
    let mut skip_until_after_call = true;
    for _ in 0..8 {
        let mut saw_call = !skip_until_after_call;
        for iid in func.block_insts(cur) {
            if !saw_call {
                if iid == call_iid {
                    saw_call = true;
                }
                continue;
            }
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::Switch
            ) {
                return false;
            }
        }
        skip_until_after_call = false;
        let term = func.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return false;
        }
        let ti = func.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                if nxt == hdr || !loop_set.contains(&nxt) {
                    return true;
                }
                cur = nxt;
            }
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&ti);
                let bt = BlockId::new(ops[1]);
                let bf = BlockId::new(ops[2]);
                if is_cold_term(func, bf) {
                    if bt == hdr || !loop_set.contains(&bt) {
                        return true;
                    }
                    cur = bt;
                } else if is_cold_term(func, bt) {
                    if bf == hdr || !loop_set.contains(&bf) {
                        return true;
                    }
                    cur = bf;
                } else if bt == hdr || bf == hdr {
                    // Bottom-tested loop exit branch!
                    return true;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    false
}

// =========================================================================
// Stage 2: Caller Pair Detection
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DirectHelperKey {
    prod_fid: FuncId,
    cons_fid: FuncId,
    /// For each parameter of `C`: `Some(p_idx)` if shared with `P.param[p_idx]`, else `None`.
    shared_param_map: Vec<Option<usize>>,
}

#[derive(Clone, Debug)]
struct DirectPair {
    prod_fid: FuncId,
    cons_fid: FuncId,
    call_p_bb: BlockId,
    call_p_iid: InstId,
    call_c_bb: BlockId,
    call_c_iid: InstId,
    /// Blocks strictly between `call_p_bb` and `call_c_bb` (inclusive of `call_c_bb` when `!= call_p_bb`).
    intervening_blocks: Vec<BlockId>,
    /// For each `C` arg: `Some(p_idx)` if the caller passes the same SSA value as `P`'s `p_idx` arg.
    c_arg_to_p_param: Vec<Option<usize>>,
    /// Index of the shared buffer param in `C`.
    c_src_param_idx: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SyncHelperKey {
    sync_fid: FuncId,
    cons_fid: FuncId,
    c_src_param_idx: usize,
    inner_shared_param_map: Vec<Option<usize>>,
    ctx_field_arg_mapping: Vec<Option<CtxFieldExpr>>,
}

#[derive(Clone, Debug)]
struct SyncPair {
    sync_fid: FuncId,
    cons_fid: FuncId,
    call_s_bb: BlockId,
    call_s_iid: InstId,
    call_c_bb: BlockId,
    call_c_iid: InstId,
    /// Blocks strictly between `call_s_bb` and `call_c_bb` (inclusive of `call_c_bb` when `!= call_s_bb`).
    intervening_blocks: Vec<BlockId>,
    c_src_param_idx: usize,
}

enum CallerPair {
    Direct(DirectPair),
    Sync(SyncPair),
}

/// Checks if an instruction between `call_1` and `call_2` is purely read-only / non-aliasing.
fn is_safe_intervening_inst(func: &Function, inst: &Inst) -> bool {
    if matches!(
        inst.op,
        Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
    ) {
        return true;
    }
    if inst.op == Opcode::Call {
        return false;
    }
    matches!(
        classify_inst_effect(func, inst, None),
        EffectKind::Pure | EffectKind::ReadOnly
    )
}

fn find_caller_pc_pair(
    caller: &Function,
    producers: &FxHashMap<FuncId, ProducerInfo>,
    consumers: &FxHashMap<FuncId, ConsumerInfo>,
    sync_wrappers: &FxHashMap<FuncId, SyncWrapperInfo>,
) -> Option<CallerPair> {
    let cfg_info = CfgInfo::compute(caller);
    for bi in 0..caller.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = caller.block_insts(bb).collect();
        for (idx_in_bb, &call1_iid) in insts.iter().enumerate() {
            let inst1 = caller.insts[call1_iid.index()];
            if inst1.op != Opcode::Call {
                continue;
            }
            let Some(cd1) = caller.aux_calls.get(inst1.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(callee1) = cd1.target else {
                continue;
            };
            let is_prod = producers.contains_key(&callee1);
            let is_sync = sync_wrappers.contains_key(&callee1);
            if !is_prod && !is_sync {
                continue;
            }

            // Walk forward from `call1_iid` through same block and linear pure/readonly/cold-panic
            // successor blocks until finding a matching `call_2` to a Consumer `C`!
            let mut cur_bb = bb;
            let mut start_pos = idx_in_bb + 1;
            let mut intervening_blocks: Vec<BlockId> = Vec::new();
            let mut visited_bbs: FxHashSet<BlockId> = FxHashSet::default();
            visited_bbs.insert(bb);

            'walk: for _ in 0..8 {
                let cur_insts: Vec<InstId> = caller.block_insts(cur_bb).collect();
                for &iid in &cur_insts[start_pos..] {
                    let inst = caller.insts[iid.index()];
                    if inst.op == Opcode::Call {
                        let Some(cd2) = caller.aux_calls.get(inst.aux as usize) else {
                            break 'walk;
                        };
                        let CallTarget::Direct(callee2) = cd2.target else {
                            break 'walk;
                        };
                        let Some(cinfo) = consumers.get(&callee2) else {
                            break 'walk;
                        };
                        let ops1 = caller.inst_raw_operands(&inst1);
                        let ops2 = caller.inst_raw_operands(&inst);
                        if is_prod {
                            let pinfo = &producers[&callee1];
                            let dst_arg = ValueId::new(*ops1.get(pinfo.dst.param_idx)?);
                            // Check if any `cinfo.srcs` receives the exact same buffer!
                            for &csrc in &cinfo.srcs {
                                if csrc.field_off != pinfo.dst.field_off {
                                    continue;
                                }
                                let Some(&c_arg_raw) = ops2.get(csrc.param_idx) else {
                                    continue;
                                };
                                let c_arg = ValueId::new(c_arg_raw);
                                if c_arg == dst_arg {
                                    let c_arg_to_p_param: Vec<Option<usize>> = ops2
                                        .iter()
                                        .map(|&cw| {
                                            ops1.iter().position(|&pw| pw == cw)
                                        })
                                        .collect();
                                    return Some(CallerPair::Direct(DirectPair {
                                        prod_fid: callee1,
                                        cons_fid: callee2,
                                        call_p_bb: bb,
                                        call_p_iid: call1_iid,
                                        call_c_bb: cur_bb,
                                        call_c_iid: iid,
                                        intervening_blocks,
                                        c_arg_to_p_param,
                                        c_src_param_idx: csrc.param_idx,
                                    }));
                                }
                            }
                        } else if is_sync {
                            let sinfo = &sync_wrappers[&callee1];
                            let pinfo = &producers[&sinfo.prod_fid];
                            let ctx_arg = ValueId::new(*ops1.get(sinfo.ctx_param_idx)?);
                            let idx_arg = ValueId::new(*ops1.get(sinfo.idx_param_idx)?);
                            for &csrc in &cinfo.srcs {
                                if csrc.field_off != pinfo.dst.field_off {
                                    continue;
                                }
                                let Some(&c_arg_raw) = ops2.get(csrc.param_idx) else {
                                    continue;
                                };
                                let c_arg = ValueId::new(c_arg_raw);
                                if caller_arg_matches_sync_elem(
                                    caller,
                                    c_arg,
                                    ctx_arg,
                                    idx_arg,
                                    sinfo.arr_ptr_field_off,
                                    sinfo.arr_elem_stride,
                                ) {
                                    return Some(CallerPair::Sync(SyncPair {
                                        sync_fid: callee1,
                                        cons_fid: callee2,
                                        call_s_bb: bb,
                                        call_s_iid: call1_iid,
                                        call_c_bb: cur_bb,
                                        call_c_iid: iid,
                                        intervening_blocks,
                                        c_src_param_idx: csrc.param_idx,
                                    }));
                                }
                            }
                        }
                        break 'walk;
                    }
                    if !is_safe_intervening_inst(caller, &inst) {
                        break 'walk;
                    }
                }

                // Follow unconditional Jump, cold-panic Branch, OR (for Sync wrappers with an
                // entry-block pure no-op guard) a dominating non-cold Branch matching `S`'s own
                // entry no-op guard so `call_s` can be sunk into the active arm before `call_c`!
                let term = caller.blocks[cur_bb.index()].last_inst;
                if !term.is_valid() {
                    break;
                }
                let ti = caller.insts[term.index()];
                let next_bb = match ti.op {
                    Opcode::Jump => BlockId::new(caller.inst_raw_operands(&ti)[0]),
                    Opcode::Branch => {
                        let bops = caller.inst_raw_operands(&ti);
                        let cond = ValueId::new(bops[0]);
                        let bt = BlockId::new(bops[1]);
                        let bf = BlockId::new(bops[2]);
                        if is_cold_term(caller, bf) {
                            bt
                        } else if is_cold_term(caller, bt) {
                            bf
                        } else if is_sync
                            && let Some(guard) = sync_wrappers[&callee1].entry_noop_guard
                        {
                            let sinfo = &sync_wrappers[&callee1];
                            let ops1 = caller.inst_raw_operands(&inst1);
                            let Some(&ctx_raw) = ops1.get(sinfo.ctx_param_idx) else {
                                break;
                            };
                            let caller_ctx = ValueId::new(ctx_raw);
                            let Some((c_off, c_ty, c_pred, c_bits, load_iid)) =
                                match_ctx_field_const_cmp(caller, cond, caller_ctx)
                            else {
                                break;
                            };
                            if c_off != guard.ctx_field_off
                                || c_ty != guard.load_ty
                                || c_bits != guard.const_bits
                                || !caller_load_fresh_at_sync_guard(
                                    caller,
                                    &cfg_info,
                                    bb,
                                    call1_iid,
                                    &intervening_blocks,
                                    load_iid,
                                )
                            {
                                break;
                            }
                            // Determine which arm is the active (non-noop) arm!
                            if c_pred == guard.pred {
                                if guard.noop_on_true { bf } else { bt }
                            } else if invert_icmp_pred(c_pred) == guard.pred {
                                if guard.noop_on_true { bt } else { bf }
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    _ => break,
                };
                if !visited_bbs.insert(next_bb) || cfg_info.preds(next_bb).len() != 1 {
                    break;
                }
                intervening_blocks.push(next_bb);
                cur_bb = next_bb;
                start_pos = 0;
            }
        }
    }
    None
}

/// Verifies that `load_iid` (loading `ctx + off` for a sync-entry no-op guard in `caller`)
/// either executes strictly AFTER `call_s_iid` along the current intervening path OR executes
/// BEFORE `call_s_iid` with ZERO intervening writes/calls that could have modified `ctx + off`.
fn caller_load_fresh_at_sync_guard(
    caller: &Function,
    cfg_info: &CfgInfo,
    call_s_bb: BlockId,
    call_s_iid: InstId,
    intervening_blocks: &[BlockId],
    load_iid: InstId,
) -> bool {
    // Case 1: `load_iid` is strictly after `call_s_iid` in `call_s_bb` or in `intervening_blocks`.
    let mut saw_call = false;
    for iid in caller.block_insts(call_s_bb) {
        if !saw_call {
            if iid == call_s_iid {
                saw_call = true;
            }
            continue;
        }
        if iid == load_iid {
            return true;
        }
    }
    for &ibb in intervening_blocks {
        for iid in caller.block_insts(ibb) {
            if iid == load_iid {
                return true;
            }
        }
    }

    // Case 2: `load_iid` is strictly before `call_s_iid` with ZERO intervening writes/calls.
    let pre_insts: Vec<InstId> = caller
        .block_insts(call_s_bb)
        .take_while(|&iid| iid != call_s_iid)
        .collect();
    for &iid in pre_insts.iter().rev() {
        if iid == load_iid {
            return true;
        }
        if !is_safe_intervening_inst(caller, &caller.insts[iid.index()]) {
            return false;
        }
    }
    let mut cur = call_s_bb;
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    visited.insert(cur);
    for _ in 0..8 {
        let preds = cfg_info.preds(cur);
        if preds.len() != 1 {
            return false;
        }
        let prev = preds[0];
        if !visited.insert(prev) {
            return false;
        }
        let insts: Vec<InstId> = caller.block_insts(prev).collect();
        for &iid in insts.iter().rev() {
            if iid == load_iid {
                return true;
            }
            if !is_safe_intervening_inst(caller, &caller.insts[iid.index()]) {
                return false;
            }
        }
        cur = prev;
    }
    false
}

/// Checks whether `c_arg` in `caller` computes `&ctx.arr[idx]` matching `sinfo`'s
/// `(arr_ptr_field_off, arr_elem_stride)`.
fn caller_arg_matches_sync_elem(
    caller: &Function,
    c_arg: ValueId,
    ctx_arg: ValueId,
    idx_arg: ValueId,
    arr_ptr_field_off: Option<i64>,
    arr_elem_stride: i64,
) -> bool {
    let c_arg = peel_zero_ptr_offset(caller, c_arg);
    let Some(meta) = caller.value_meta(c_arg) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = caller.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = caller.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    if match_linear_scale_of(caller, off, idx_arg) != Some(arr_elem_stride) {
        return false;
    }
    match arr_ptr_field_off {
        None => base == ctx_arg,
        Some(want_off) => {
            let Some(bm) = caller.value_meta(base) else {
                return false;
            };
            if bm.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let bi = caller.insts[bm.def as usize];
            if bi.op != Opcode::Load {
                return false;
            }
            let addr = ValueId::new(caller.inst_raw_operands(&bi)[0]);
            let (root, off) = decompose_ptr_const_offset(caller, addr);
            root == ctx_arg && off == want_off
        }
    }
}

// =========================================================================
// Stage 3A: Self-Contained Non-EH Inliner & IR Helpers
// =========================================================================

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_void_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ops: &[u32],
    aux: u16,
) {
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    );
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(bits));
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn append_phi(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let actual = func.append_inst(
        bb,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    (actual, val)
}

fn add_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let mut words = func.inst_raw_operands(&inst).to_vec();
    words.push(pred.raw());
    words.push(val.raw());
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = ops_start;
    func.insts[phi_id.index()].ops_len = ops_len;
}

fn move_inst_to_block_end(func: &mut Function, iid: InstId, dst_bb: BlockId) {
    func.unlink_inst(iid);
    let prev = func.blocks[dst_bb.index()].last_inst;
    func.inst_links[iid.index()] = InstLink {
        prev,
        next: InstId::INVALID,
        block: dst_bb,
    };
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[dst_bb.index()].first_inst = iid;
    }
    func.blocks[dst_bb.index()].last_inst = iid;
}

fn emit_direct_call(
    func: &mut Function,
    bb: BlockId,
    callee: FuncId,
    sig: &Signature,
    args: &[ValueId],
) -> (InstId, ValueId) {
    let call_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(callee),
        fixed_arg_count: None,
        funclet: None,
    });
    let res_ty = sig.call_result_type().unwrap_or(TypeId::VOID);
    let raw_args: Vec<u32> = args.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = func.push_operands(&raw_args);
    let inst_id = InstId::from_usize(func.insts.len());
    let res = if res_ty == TypeId::VOID {
        ValueId::INVALID
    } else {
        func.alloc_value(inst_id.raw(), res_ty, ValueFlags::NONE)
    };
    let actual = func.append_inst(
        bb,
        Inst {
            op: Opcode::Call,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: call_aux,
        },
    );
    (actual, res)
}

/// Updates PHI predecessor block labels in every successor of `new_bb` (handling `Jump`,
/// `Branch`, `Switch`, and any other terminator via `for_each_terminator_succ`) from `old_bb`
/// to `new_bb` after splitting `old_bb` into `old_bb -> ... -> new_bb`.
fn update_split_succ_phi_preds(func: &mut Function, old_bb: BlockId, new_bb: BlockId) {
    let term = func.blocks[new_bb.index()].last_inst;
    if !term.is_valid() {
        return;
    }
    let mut succs = Vec::new();
    let ti = func.insts[term.index()];
    func.for_each_terminator_succ(&ti, |s| {
        if !succs.contains(&s) {
            succs.push(s);
        }
    });
    for sbb in succs {
        let phis: Vec<InstId> = func
            .block_insts(sbb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for pid in phis {
            let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
            let mut k = start;
            while k + 1 < start + len {
                if BlockId::new(func.operand_pool[k]) == old_bb {
                    func.operand_pool[k] = new_bb.raw();
                }
                k += 2;
            }
        }
    }
}

/// Remaps and clones a single non-PHI instruction from `src` into `dst` at `dst_bb` (or before
/// `before_iid` if `Some`). Supports all non-EH WzIR opcodes.
#[allow(clippy::too_many_arguments)]
fn clone_inst_cross_fn(
    dst: &mut Function,
    src: &Function,
    dst_bb: BlockId,
    before_iid: Option<InstId>,
    src_iid: InstId,
    vmap: &mut FxHashMap<ValueId, ValueId>,
    bmap: &FxHashMap<BlockId, BlockId>,
    smap: &FxHashMap<SlotId, SlotId>,
) -> Option<InstId> {
    let inst = src.insts[src_iid.index()];
    let new_res = if inst.result.is_valid() {
        let ty = src.value_type(inst.result)?;
        let src_flags = src.value_meta(inst.result)?.flags;
        let flags = if src_flags.contains(ValueFlags::CONST) {
            ValueFlags::CONST
        } else {
            ValueFlags::NONE
        };
        let next_id = InstId::from_usize(dst.insts.len());
        let v = dst.alloc_value(next_id.raw(), ty, flags);
        vmap.insert(inst.result, v);
        v
    } else {
        ValueId::INVALID
    };
    let map_v = |raw: u32| -> u32 {
        let v = ValueId::new(raw);
        vmap.get(&v).copied().unwrap_or(v).raw()
    };
    let map_b = |raw: u32| -> u32 {
        let b = BlockId::new(raw);
        bmap.get(&b).copied().unwrap_or(b).raw()
    };

    let mut new_aux = inst.aux;
    let (ops_start, ops_len) = match inst.op {
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
            let cdata = *src.aux_consts.get(inst.ops_start as usize)?;
            let cidx = dst.aux_consts.len() as u32;
            dst.aux_consts.push(cdata);
            (cidx, 0)
        }
        Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::Fence
        | Opcode::Unreachable
        | Opcode::Trap => (inst.ops_start, inst.ops_len),
        Opcode::AddrOfGlobal => {
            let g_raw = *src.inst_raw_operands(&inst).first()?;
            dst.push_operands(&[g_raw])
        }
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            let old_s = SlotId::new(*src.inst_raw_operands(&inst).first()?);
            let new_s = smap.get(&old_s).copied().unwrap_or(old_s);
            dst.push_operands(&[new_s.raw()])
        }
        Opcode::Load | Opcode::AtomicLoad => {
            let mut ops = src.inst_raw_operands(&inst).to_vec();
            if !ops.is_empty() {
                ops[0] = map_v(ops[0]);
            }
            dst.push_operands(&ops)
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            let mut ops = src.inst_raw_operands(&inst).to_vec();
            for w in ops.iter_mut().take(2) {
                *w = map_v(*w);
            }
            dst.push_operands(&ops)
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            let mut ops = src.inst_raw_operands(&inst).to_vec();
            for w in ops.iter_mut().take(3) {
                *w = map_v(*w);
            }
            dst.push_operands(&ops)
        }
        Opcode::Jump => {
            let t = *src.inst_raw_operands(&inst).first()?;
            dst.push_operands(&[map_b(t)])
        }
        Opcode::Branch => {
            let ops = src.inst_raw_operands(&inst);
            if ops.len() < 3 {
                return None;
            }
            dst.push_operands(&[map_v(ops[0]), map_b(ops[1]), map_b(ops[2])])
        }
        Opcode::Switch => {
            let ops = src.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return None;
            }
            let sw = src.aux_switches.get(inst.aux as usize)?;
            let new_cases = sw
                .cases
                .iter()
                .map(|&(k, b)| (k, BlockId::new(map_b(b.raw()))))
                .collect();
            new_aux = dst.aux_switches.len() as u16;
            dst.aux_switches.push(SwitchData { cases: new_cases });
            dst.push_operands(&[map_v(ops[0]), map_b(ops[1])])
        }
        Opcode::Call => {
            let cd = src.aux_calls.get(inst.aux as usize)?.clone();
            new_aux = dst.aux_calls.len() as u16;
            dst.aux_calls.push(cd);
            let ops = src.inst_raw_operands(&inst);
            let mapped: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            dst.push_operands(&mapped)
        }
        Opcode::VecShuffle => {
            let sh = src.aux_shuffles.get(inst.aux as usize)?.clone();
            new_aux = dst.aux_shuffles.len() as u16;
            dst.aux_shuffles.push(sh);
            let ops = src.inst_raw_operands(&inst);
            let mapped: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            dst.push_operands(&mapped)
        }
        Opcode::Phi => return None,
        _ => {
            let ops = src.inst_raw_operands(&inst);
            let mapped: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            dst.push_operands(&mapped)
        }
    };

    let new_inst = Inst {
        op: inst.op,
        flags: inst.flags,
        result: new_res,
        ops_start,
        ops_len,
        aux: new_aux,
    };
    let actual = if let Some(biid) = before_iid {
        dst.insert_inst_before(biid, new_inst)
    } else {
        dst.append_inst(dst_bb, new_inst)
    };
    Some(actual)
}

/// Inlines a non-EH direct `Call` (`call_iid` in `call_bb`) of `callee` into `caller`.
/// Returns `true` on success.
fn inline_non_eh_call(
    caller: &mut Function,
    callee: &Function,
    call_bb: BlockId,
    call_iid: InstId,
) -> bool {
    let call_inst = caller.insts[call_iid.index()];
    if call_inst.op != Opcode::Call {
        return false;
    }
    let call_args: Vec<ValueId> = caller
        .inst_raw_operands(&call_inst)
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    if call_args.len() != callee.params.len() {
        return false;
    }
    let call_res = call_inst.result;

    // 1. Split `call_bb` after `call_iid` into `cont_bb`.
    let cont_bb = caller.create_block();
    caller.blocks[cont_bb.index()].cold = caller.blocks[call_bb.index()].cold;

    let mut after_call: Vec<InstId> = Vec::new();
    let mut past = false;
    for iid in caller.block_insts(call_bb) {
        if past {
            after_call.push(iid);
        } else if iid == call_iid {
            past = true;
        }
    }
    // Move instructions after `call_iid` into `cont_bb` preserving their InstIds/ValueIds!
    for iid in after_call {
        move_inst_to_block_end(caller, iid, cont_bb);
    }
    // Update PHI predecessors in successors of `cont_bb` from `call_bb` -> `cont_bb`.
    update_split_succ_phi_preds(caller, call_bb, cont_bb);

    // Remove the original `Call` instruction.
    unlink_inst_clean(caller, call_iid);

    // 2. Clone callee's stack slots and blocks.
    let mut smap: FxHashMap<SlotId, SlotId> = FxHashMap::default();
    for (si, slot) in callee.slots.iter().enumerate() {
        let new_s = caller.create_slot(slot.clone());
        smap.insert(SlotId::from_usize(si), new_s);
    }
    let mut bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for bi in 0..callee.blocks.len() {
        let old_b = BlockId::from_usize(bi);
        let new_b = caller.create_block();
        caller.blocks[new_b.index()].cold = callee.blocks[bi].cold;
        bmap.insert(old_b, new_b);
    }
    let callee_entry = bmap[&BlockId::from_usize(0)];
    append_void_inst(
        caller,
        call_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[callee_entry.raw()],
        0,
    );

    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&p, &arg) in callee.params.iter().zip(&call_args) {
        vmap.insert(p, arg);
    }

    // Pass 1: allocate PHIs in all cloned callee blocks.
    let mut pending_phis: Vec<(InstId, InstId)> = Vec::new();
    for bi in 0..callee.blocks.len() {
        let old_b = BlockId::from_usize(bi);
        let new_b = bmap[&old_b];
        for iid in callee.block_insts(old_b) {
            let inst = callee.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let Some(ty) = callee.value_type(inst.result) else {
                return false;
            };
            let (new_pid, new_res) = append_phi(caller, new_b, ty, &[]);
            vmap.insert(inst.result, new_res);
            pending_phis.push((iid, new_pid));
        }
    }

    // Pass 2: clone non-PHI instructions in RPO order, rewriting `Return` -> `Jump(cont_bb)`.
    let mut ret_sites: Vec<(BlockId, Vec<ValueId>)> = Vec::new();
    let cfg_callee = CfgInfo::compute(callee);
    for &old_b in &cfg_callee.rpo {
        let new_b = bmap[&old_b];
        for iid in callee.block_insts(old_b) {
            let inst = callee.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if inst.op == Opcode::Return {
                let rvals: Vec<ValueId> = callee
                    .inst_raw_operands(&inst)
                    .iter()
                    .map(|&w| {
                        let v = ValueId::new(w);
                        vmap.get(&v).copied().unwrap_or(v)
                    })
                    .collect();
                ret_sites.push((new_b, rvals));
                append_void_inst(
                    caller,
                    new_b,
                    Opcode::Jump,
                    InstFlags::NONE,
                    &[cont_bb.raw()],
                    0,
                );
                continue;
            }
            if clone_inst_cross_fn(caller, callee, new_b, None, iid, &mut vmap, &bmap, &smap)
                .is_none()
            {
                return false;
            }
        }
    }

    // Pass 3: populate cloned PHI incomings.
    for (src_pid, new_pid) in pending_phis {
        let incs = callee.phi_incomings(&callee.insts[src_pid.index()]);
        for (pred, val) in incs {
            if let Some(&new_pred) = bmap.get(&pred) {
                let mapped_v = vmap.get(&val).copied().unwrap_or(val);
                add_phi_incoming(caller, new_pid, new_pred, mapped_v);
            }
        }
    }

    // Wire return values into `call_res` (supporting void, single scalar, and 2-value pair returns!).
    if call_res.is_valid() && !ret_sites.is_empty() {
        let res_ty = caller.value_type(call_res).unwrap();
        if let Some((t0, t1)) = res_ty.pair_elements() {
            // Pair return: collect `ExtractResult(call_res, 0|1)` users and replace with merged values.
            let mut incs0 = Vec::with_capacity(ret_sites.len());
            let mut incs1 = Vec::with_capacity(ret_sites.len());
            for (rb, rvals) in &ret_sites {
                if rvals.len() != 2 {
                    return false;
                }
                incs0.push((*rb, rvals[0]));
                incs1.push((*rb, rvals[1]));
            }
            let (v0, v1) = if ret_sites.len() == 1 {
                (incs0[0].1, incs1[0].1)
            } else {
                let p0 = insert_phi_at_top(caller, cont_bb, t0, &incs0).1;
                let p1 = insert_phi_at_top(caller, cont_bb, t1, &incs1).1;
                (p0, p1)
            };
            let mut extract_insts = Vec::new();
            for bi in 0..caller.blocks.len() {
                for iid in caller.block_insts(BlockId::from_usize(bi)) {
                    let inst = caller.insts[iid.index()];
                    if inst.op == Opcode::ExtractResult
                        && caller
                            .inst_raw_operands(&inst)
                            .first()
                            .is_some_and(|&w| ValueId::new(w) == call_res)
                    {
                        extract_insts.push((iid, inst.aux, inst.result));
                    }
                }
            }
            for (eiid, lane, eres) in extract_insts {
                let repl = if lane == 0 { v0 } else { v1 };
                replace_all_uses_with(caller, eres, repl);
                unlink_inst_clean(caller, eiid);
            }
        } else {
            let incs: Vec<(BlockId, ValueId)> = ret_sites
                .iter()
                .filter_map(|(rb, rv)| rv.first().map(|&v| (*rb, v)))
                .collect();
            if incs.len() != ret_sites.len() {
                return false;
            }
            let final_v = if incs.len() == 1 {
                incs[0].1
            } else {
                insert_phi_at_top(caller, cont_bb, res_ty, &incs).1
            };
            replace_all_uses_with(caller, call_res, final_v);
        }
    }

    caller.recompute_cfg();
    true
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let first = func.blocks[bb.index()].first_inst;
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: val,
        ops_start,
        ops_len,
        aux: 0,
    };
    let actual = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    };
    (actual, val)
}

fn run_local_cleanup(func: &mut Function, cfg: &OptPipelineConfig) {
    let mut fcache = FunctionAnalysisCache::new();
    let _ = CfgSimplifyPass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = SroaMem2RegPass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = InstCombinePass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = GvnPass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = CfgSimplifyPass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = DseAdcePass.run(func, None, cfg, &mut fcache);
    func.recompute_cfg();
}

// =========================================================================
// Stage 3B: Pure/ReadOnly Early-Exit Fast-Path Split (e.g. `head != null`)
// =========================================================================

/// Inspects Consumer `C`'s entry block for a pure/readonly early-exit branch on non-`dst`
/// parameters (e.g. `if self.head.is_some() { return evaluate_nova(...); }`) where one arm
/// leads to the widening reduction and the other arm does not.
/// Returns `Some((cond_val, fast_on_true))` if safe to hoist before `P`.
fn detect_consumer_early_fast_guard(
    cons: &Function,
    c_src_param_idx: usize,
) -> Option<(Vec<InstId>, ValueId, bool)> {
    let cfg_info = CfgInfo::compute(cons);
    let dom = DomTree::compute(cons, &cfg_info);
    let loops = LoopForest::compute(cons, &cfg_info, &dom);
    if loops.loops.is_empty() {
        return None;
    }

    // Walk at most 2 unconditional entry blocks (`bb0 -> bb1`) to find the first `Branch`.
    let mut cur = BlockId::from_usize(0);
    let mut prefix_insts: Vec<InstId> = Vec::new();
    let mut branch_inst = None;
    for _ in 0..3 {
        let mut ok = true;
        for iid in cons.block_insts(cur) {
            let inst = cons.insts[iid.index()];
            match inst.op {
                Opcode::Jump => {}
                Opcode::Branch => {
                    branch_inst = Some(inst);
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => {
                    if !matches!(
                        classify_inst_effect(cons, &inst, None),
                        EffectKind::Pure | EffectKind::ReadOnly
                    ) {
                        ok = false;
                        break;
                    }
                    prefix_insts.push(iid);
                }
            }
        }
        if !ok {
            return None;
        }
        if branch_inst.is_some() {
            break;
        }
        let term = cons.blocks[cur.index()].last_inst;
        if !term.is_valid() || cons.insts[term.index()].op != Opcode::Jump {
            return None;
        }
        cur = BlockId::new(cons.inst_raw_operands(&cons.insts[term.index()])[0]);
    }

    let br = branch_inst?;
    let bops = cons.inst_raw_operands(&br);
    let cond = ValueId::new(bops[0]);
    let bt = BlockId::new(bops[1]);
    let bf = BlockId::new(bops[2]);

    // Ensure the backward slice of `cond` only depends on pure/readonly ops and does NOT use
    // `cons.params[c_src_param_idx]` (so evaluating `cond` BEFORE `P` writes `dst` is 100% sound!).
    let src_param = cons.params[c_src_param_idx];
    let mut slice_set: FxHashSet<InstId> = FxHashSet::default();
    let mut work: Vec<ValueId> = vec![cond];
    while let Some(v) = work.pop() {
        if v == src_param {
            return None;
        }
        let meta = cons.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let iid = InstId::new(meta.def);
        if !prefix_insts.contains(&iid) {
            return None;
        }
        if slice_set.insert(iid) {
            let inst = cons.insts[iid.index()];
            if matches!(inst.op, Opcode::AddrOfSlot) {
                return None;
            }
            for_each_inst_value_use(cons, &inst, |u| work.push(u));
        }
    }
    let ordered_slice: Vec<InstId> = prefix_insts
        .into_iter()
        .filter(|iid| slice_set.contains(iid))
        .collect();

    // Check which arm (`bt` vs `bf`) reaches the loops and whether the other arm reaches ZERO loops!
    let reaches_loop = |start: BlockId| -> bool {
        let mut seen = FxHashSet::default();
        let mut stack = vec![start];
        while let Some(b) = stack.pop() {
            if !seen.insert(b) {
                continue;
            }
            if loops.loops.iter().any(|l| l.header == b) {
                return true;
            }
            for &s in cfg_info.succs(b) {
                stack.push(s);
            }
        }
        false
    };
    let t_loops = reaches_loop(bt);
    let f_loops = reaches_loop(bf);
    if t_loops == f_loops {
        return None;
    }
    Some((ordered_slice, cond, t_loops))
}

// =========================================================================
// Stage 3C: `{P}_{C}.__wz_fused` Synthesis & 2-Half Perspective Alignment
// =========================================================================

#[allow(clippy::too_many_arguments)]
fn synthesize_direct_fused_helper(
    module: &mut Module,
    dp: &DirectPair,
    pinfo: &ProducerInfo,
    cinfo: &ConsumerInfo,
    all_consumers: &FxHashMap<FuncId, ConsumerInfo>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg: &OptPipelineConfig,
    helper_idx: usize,
) -> Option<FuncId> {
    let prod_fn = module.defined_func(dp.prod_fid)?.clone();
    let mut cons_fn = module.defined_func(dp.cons_fid)?.clone();
    // Pre-unroll tiny 2-trip outer loops inside the cloned Consumer BEFORE inlining into the
    // combined helper (whose total size may exceed `TinyConstLoopUnrollPass`'s 600-inst cap when
    // `P` is a large multi-arm producer!).
    {
        let mut ccache = FunctionAnalysisCache::new();
        if TinyConstLoopUnrollPass
            .run(&mut cons_fn, None, cfg, &mut ccache)
            .is_ok_and(|p| p != PreservedAnalyses::ALL)
        {
            run_local_cleanup(&mut cons_fn, cfg);
        }
    }

    // Build deduplicated parameter signature: all of `P`'s params + non-shared `C` params.
    let mut param_tys = prod_fn.sig.params.clone();
    let mut param_attrs = prod_fn.sig.param_attrs.clone();
    param_attrs.resize(param_tys.len(), ParamAttrs::default());
    let mut c_param_to_helper: Vec<usize> = Vec::with_capacity(cons_fn.sig.params.len());
    for (ci, &cty) in cons_fn.sig.params.iter().enumerate() {
        if let Some(pi) = dp.c_arg_to_p_param.get(ci).copied().flatten() {
            c_param_to_helper.push(pi);
        } else {
            let hi = param_tys.len();
            param_tys.push(cty);
            param_attrs.push(
                cons_fn
                    .sig
                    .param_attrs
                    .get(ci)
                    .copied()
                    .unwrap_or_default(),
            );
            c_param_to_helper.push(hi);
        }
    }
    let mut sig = Signature {
        params: param_tys,
        returns: cons_fn.sig.returns.clone(),
        calling_conv: cons_fn.sig.calling_conv,
        variadic: false,
        param_attrs,
        ret_attrs: cons_fn.sig.ret_attrs.clone(),
    };
    sig.canonicalize_attrs();
    let mut meta = FunctionMeta::new(module.target.features);
    meta.linkage = Linkage::Internal;
    meta.visibility = Visibility::Hidden;
    meta.address_significant = false;
    meta.no_inline = true;
    meta.opt_level = OptLevel::Aggressive;
    meta.calling_conv = sig.calling_conv;

    let name = format!(
        "{}_{}.__wz_fused_{helper_idx}",
        short_sym(&prod_fn.name),
        short_sym(&cons_fn.name)
    );
    let tentative_fid = FuncId::from_usize(module.func_index.len());
    let mut helper = Function::new(tentative_fid, name, sig, meta);
    // Propagate `READ_ONLY` and `NOALIAS` flags from `P` and `C` parameters (keeping `dst` writable!).
    for pi in 0..prod_fn.params.len() {
        let src_flags = prod_fn
            .value_meta(prod_fn.params[pi])
            .map(|m| m.flags)
            .unwrap_or(ValueFlags::NONE);
        let hp = helper.params[pi];
        if pi != pinfo.dst.param_idx && src_flags.contains(ValueFlags::READ_ONLY) {
            helper.values[hp.index()].flags =
                helper.values[hp.index()].flags.union(ValueFlags::READ_ONLY);
        }
        if src_flags.contains(ValueFlags::NO_ALIAS) {
            helper.values[hp.index()].flags =
                helper.values[hp.index()].flags.union(ValueFlags::NO_ALIAS);
        }
    }
    for (ci, &hi) in c_param_to_helper.iter().enumerate() {
        if hi >= prod_fn.params.len() {
            let src_flags = cons_fn
                .value_meta(cons_fn.params[ci])
                .map(|m| m.flags)
                .unwrap_or(ValueFlags::NONE);
            let hp = helper.params[hi];
            if src_flags.contains(ValueFlags::READ_ONLY) {
                helper.values[hp.index()].flags =
                    helper.values[hp.index()].flags.union(ValueFlags::READ_ONLY);
            }
            if src_flags.contains(ValueFlags::NO_ALIAS) {
                helper.values[hp.index()].flags =
                    helper.values[hp.index()].flags.union(ValueFlags::NO_ALIAS);
            }
        }
    }

    let p_args: Vec<ValueId> = (0..prod_fn.params.len()).map(|i| helper.params[i]).collect();
    let c_args: Vec<ValueId> = c_param_to_helper
        .iter()
        .map(|&hi| helper.params[hi])
        .collect();

    // Check if `C` has a pure/readonly early-exit guard (e.g. `head != null`).
    let early_guard = detect_consumer_early_fast_guard(&cons_fn, dp.c_src_param_idx);

    let entry = helper.create_block();
    let slow_bb_opt: Option<BlockId>;
    let (fast_bb, fast_call_p, fast_call_c) = if let Some((ref slice, cond_v, fast_on_true)) =
        early_guard
    {
        let slow_bb = helper.create_block();
        slow_bb_opt = Some(slow_bb);
        let fbb = helper.create_block();
        let mut g_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (ci, &cp) in cons_fn.params.iter().enumerate() {
            g_vmap.insert(cp, c_args[ci]);
        }
        let empty_bmap = FxHashMap::default();
        let empty_smap = FxHashMap::default();
        for &iid in slice {
            clone_inst_cross_fn(
                &mut helper,
                &cons_fn,
                entry,
                None,
                iid,
                &mut g_vmap,
                &empty_bmap,
                &empty_smap,
            )?;
        }
        let mapped_cond = g_vmap.get(&cond_v).copied().unwrap_or(cond_v);
        let (bt, bf) = if fast_on_true {
            (fbb, slow_bb)
        } else {
            (slow_bb, fbb)
        };
        append_void_inst(
            &mut helper,
            entry,
            Opcode::Branch,
            InstFlags::NONE,
            &[mapped_cond.raw(), bt.raw(), bf.raw()],
            0,
        );

        // Slow path: call original `P`, then call original `C`, then return!
        emit_direct_call(&mut helper, slow_bb, dp.prod_fid, &prod_fn.sig, &p_args);
        let (_, slow_res) =
            emit_direct_call(&mut helper, slow_bb, dp.cons_fid, &cons_fn.sig, &c_args);
        emit_return_of_call(&mut helper, slow_bb, slow_res, &cons_fn.sig);

        // Inside `fast_bb`, `early_guard` already proved the readonly entry guard holds
        // (`cond_v == fast_on_true`): fold `cons_fn`'s entry branch to `Jump(fast_target)`
        // before inlining `cons_fn` into `fast_bb` so no redundant branch sits between `P` and `C`!
        let c_entry = BlockId::new(0);
        let c_term = cons_fn.blocks[c_entry.index()].last_inst;
        if c_term.is_valid() && cons_fn.insts[c_term.index()].op == Opcode::Branch {
            let cops = cons_fn.inst_raw_operands(&cons_fn.insts[c_term.index()]);
            if ValueId::new(cops[0]) == cond_v {
                let fast_target = if fast_on_true {
                    BlockId::new(cops[1])
                } else {
                    BlockId::new(cops[2])
                };
                unlink_inst_clean(&mut cons_fn, c_term);
                append_void_inst(
                    &mut cons_fn,
                    c_entry,
                    Opcode::Jump,
                    InstFlags::NONE,
                    &[fast_target.raw()],
                    0,
                );
                cons_fn.recompute_cfg();
                run_local_cleanup(&mut cons_fn, cfg);
            }
        }

        // Fast path: call `P`, then call `C`, then return (both will be inlined!).
        let (cp_iid, _) = emit_direct_call(&mut helper, fbb, dp.prod_fid, &prod_fn.sig, &p_args);
        let (cc_iid, fast_res) =
            emit_direct_call(&mut helper, fbb, dp.cons_fid, &cons_fn.sig, &c_args);
        emit_return_of_call(&mut helper, fbb, fast_res, &cons_fn.sig);
        (fbb, cp_iid, cc_iid)
    } else {
        // Always synthesize a tiny fallback `slow_bb` (`call orig_P; call orig_C; ret`) so
        // 2-half interleaving/loop-embedded splicing can guard readonly consumer bounds checks
        // BEFORE `P` executes; `CfgSimplifyPass` deletes `slow_bb` if unused.
        let slow_bb = helper.create_block();
        slow_bb_opt = Some(slow_bb);
        emit_direct_call(&mut helper, slow_bb, dp.prod_fid, &prod_fn.sig, &p_args);
        let (_, slow_res) =
            emit_direct_call(&mut helper, slow_bb, dp.cons_fid, &cons_fn.sig, &c_args);
        emit_return_of_call(&mut helper, slow_bb, slow_res, &cons_fn.sig);

        let fbb = helper.create_block();
        append_void_inst(
            &mut helper,
            entry,
            Opcode::Jump,
            InstFlags::NONE,
            &[fbb.raw()],
            0,
        );
        let (cp_iid, _) = emit_direct_call(&mut helper, fbb, dp.prod_fid, &prod_fn.sig, &p_args);
        let (cc_iid, res) =
            emit_direct_call(&mut helper, fbb, dp.cons_fid, &cons_fn.sig, &c_args);
        emit_return_of_call(&mut helper, fbb, res, &cons_fn.sig);
        (fbb, cp_iid, cc_iid)
    };

    // Inline `C` first (so `fast_call_p`'s block `fast_bb` stays intact!), then inline `P`.
    if !inline_non_eh_call(&mut helper, &cons_fn, fast_bb, fast_call_c) {
        return None;
    }
    if !inline_non_eh_call(&mut helper, &prod_fn, fast_bb, fast_call_p) {
        return None;
    }
    // If `C` was a 1-hop thin forwarding wrapper, inline its inner Consumer too.
    if let Some(inner_cfid) = cinfo.wrapper_of
        && all_consumers.contains_key(&inner_cfid)
        && let Some(inner_cfn) = module.defined_func(inner_cfid).cloned()
    {
        let mut inner_calls = Vec::new();
        for bi in 0..helper.blocks.len() {
            let b = BlockId::from_usize(bi);
            for iid in helper.block_insts(b) {
                let inst = helper.insts[iid.index()];
                if inst.op == Opcode::Call
                    && helper
                        .aux_calls
                        .get(inst.aux as usize)
                        .is_some_and(|cd| cd.target == CallTarget::Direct(inner_cfid))
                {
                    inner_calls.push((b, iid));
                }
            }
        }
        for (cb, ciid) in inner_calls {
            let _ = inline_non_eh_call(&mut helper, &inner_cfn, cb, ciid);
        }
    }

    run_local_cleanup(&mut helper, cfg);

    // Attempt general 2-half perspective alignment (`[0, 1]` vs `[s, s ^ 1]`):
    // 1. If `P` is already straight-line unrolled `P_0 -> P_1`, interleave directly.
    // 2. If `P` has a multi-arm `for view in 0..2` loop (`>= 2` hot arms or fallback arms),
    //    splice `C_A` per-arm BEFORE `TinyConstLoopUnrollPass` can unroll the multi-arm diamond!
    // 3. Otherwise peel tiny straight-line 2-trip outer loops inside the private helper and retry
    //    straight-line interleaving (or single-arm loop-embedded splicing).
    if try_interleave_two_halves(&mut helper, fast_bb, slow_bb_opt, cfg) {
        run_local_cleanup(&mut helper, cfg);
    } else if try_splice_consumer_into_two_half_producer_loop(
        &mut helper,
        module,
        effects,
        fast_bb,
        slow_bb_opt,
        cfg,
        true,
    ) {
        run_local_cleanup(&mut helper, cfg);
    } else {
        {
            let mut fcache = FunctionAnalysisCache::new();
            let _ = TinyConstLoopUnrollPass.run(&mut helper, None, cfg, &mut fcache);
        }
        run_local_cleanup(&mut helper, cfg);
        if try_interleave_two_halves(&mut helper, fast_bb, slow_bb_opt, cfg) {
            run_local_cleanup(&mut helper, cfg);
        } else if try_splice_consumer_into_two_half_producer_loop(
            &mut helper,
            module,
            effects,
            fast_bb,
            slow_bb_opt,
            cfg,
            false,
        ) {
            run_local_cleanup(&mut helper, cfg);
        }
    }

    helper.compact_aux_tables();
    helper.recompute_cfg();

    // Push tentatively, verify against module, and fail closed (pop & discard) on any error!
    let fn_idx = module.functions.len() as u32;
    let fid = FuncId::from_usize(module.func_index.len());
    helper.id = fid;
    module.functions.push(helper);
    module.func_index.push(FuncEntry::Defined(fn_idx));
    if verify_function(module, fid).is_err() {
        module.functions.pop();
        module.func_index.pop();
        return None;
    }
    Some(fid)
}

fn emit_return_of_call(func: &mut Function, bb: BlockId, call_res: ValueId, sig: &Signature) {
    if sig.returns.is_empty() {
        append_void_inst(func, bb, Opcode::Return, InstFlags::NONE, &[], 0);
    } else if sig.returns.len() == 1 {
        append_void_inst(
            func,
            bb,
            Opcode::Return,
            InstFlags::NONE,
            &[call_res.raw()],
            0,
        );
    } else if sig.returns.len() == 2 {
        let r0 = append_val_inst(
            func,
            bb,
            Opcode::ExtractResult,
            InstFlags::NONE,
            sig.returns[0],
            &[call_res.raw()],
            0,
        );
        let r1 = append_val_inst(
            func,
            bb,
            Opcode::ExtractResult,
            InstFlags::NONE,
            sig.returns[1],
            &[call_res.raw()],
            1,
        );
        append_void_inst(
            func,
            bb,
            Opcode::Return,
            InstFlags::NONE,
            &[r0.raw(), r1.raw()],
            0,
        );
    }
}

fn short_sym(name: &str) -> &str {
    let tail = name.rsplit("::").next().unwrap_or(name);
    let max = tail.len().min(32);
    &tail[tail.len() - max..]
}

// =========================================================================
// Stage 3D: General 2-Half Perspective Alignment (`[0, 1]` vs `[s, s ^ 1]`)
// =========================================================================

/// Decomposes a half-slice pointer `p` into `(root_base, half_selector)` where `half_selector`
/// represents offset `0` or `h * 2` or `(sel * h) * 2`.
#[derive(Clone, Copy, Debug)]
enum HalfOffset {
    ConstHalf0,
    ConstHalf1,
    Dynamic,
}

fn same_readonly_val(func: &Function, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return true;
    }
    if let (Some(ca), Some(cb)) = (const_int_of(func, a), const_int_of(func, b)) {
        return ca == cb;
    }
    let (Some(ma), Some(mb)) = (func.value_meta(a), func.value_meta(b)) else {
        return false;
    };
    if ma.flags.contains(ValueFlags::IS_PARAM) || mb.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let ia = func.insts[ma.def as usize];
    let ib = func.insts[mb.def as usize];
    if ia.op == Opcode::Load && ib.op == Opcode::Load {
        let pa = ValueId::new(func.inst_raw_operands(&ia)[0]);
        let pb = ValueId::new(func.inst_raw_operands(&ib)[0]);
        let (ra, oa) = decompose_ptr_const_offset(func, pa);
        let (rb, ob) = decompose_ptr_const_offset(func, pb);
        if ra == rb
            && oa == ob
            && let Some(pidx) = func.params.iter().position(|&p| p == ra)
            && param_is_readonly(func, pidx)
        {
            return true;
        }
    }
    false
}

fn match_scaled_by_2_of(func: &Function, off: ValueId, half_len: ValueId) -> bool {
    if match_linear_scale_of(func, off, half_len) == Some(2) {
        return true;
    }
    if let (Some((oc, _)), Some((hc, _))) = (const_int_of(func, off), const_int_of(func, half_len))
        && oc == hc.saturating_mul(2)
    {
        return true;
    }
    let Some(meta) = func.value_meta(off) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Shl if ops.len() >= 2 => {
            const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
                && same_readonly_val(func, ValueId::new(ops[0]), half_len)
        }
        Opcode::Mul if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (const_int_of(func, b).is_some_and(|(c, _)| c == 2)
                && same_readonly_val(func, a, half_len))
                || (const_int_of(func, a).is_some_and(|(c, _)| c == 2)
                    && same_readonly_val(func, b, half_len))
        }
        _ => false,
    }
}

fn classify_half_ptr(
    func: &Function,
    ptr: ValueId,
    expected_root: ValueId,
    half_len: ValueId,
) -> Option<HalfOffset> {
    if same_root_ptr(func, ptr, expected_root) && ptr == expected_root {
        return Some(HalfOffset::ConstHalf0);
    }
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Select if ops.len() >= 3 => {
            let c = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            let th = classify_half_ptr(func, tv, expected_root, half_len)?;
            let fh = classify_half_ptr(func, fv, expected_root, half_len)?;
            match (th, fh) {
                (HalfOffset::ConstHalf0, HalfOffset::ConstHalf1) => Some(HalfOffset::Dynamic),
                (HalfOffset::ConstHalf1, HalfOffset::ConstHalf0) => {
                    let cm = func.value_meta(c)?;
                    if !cm.flags.contains(ValueFlags::IS_PARAM)
                        && func.insts[cm.def as usize].op == Opcode::Not
                    {
                        return Some(HalfOffset::Dynamic);
                    }
                    None
                }
                _ => None,
            }
        }
        Opcode::PtrOffset if ops.len() >= 2 => {
            let base = ValueId::new(ops[0]);
            let off = ValueId::new(ops[1]);
            if !same_root_ptr(func, base, expected_root) {
                return None;
            }
            if const_int_of(func, off).is_some_and(|(c, _)| c == 0) {
                return Some(HalfOffset::ConstHalf0);
            }
            if match_scaled_by_2_of(func, off, half_len) {
                return Some(HalfOffset::ConstHalf1);
            }
            // Check `off = Shl(elem_off, 1)` or `Mul(elem_off, 2)`.
            let om = func.value_meta(off)?;
            if om.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let oi = func.insts[om.def as usize];
            let oops = func.inst_raw_operands(&oi);
            let elem_off = if oi.op == Opcode::Shl
                && oops.len() >= 2
                && const_int_of(func, ValueId::new(oops[1])).is_some_and(|(c, _)| c == 1)
            {
                ValueId::new(oops[0])
            } else if oi.op == Opcode::Mul && oops.len() >= 2 {
                let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| c == 2) {
                    a
                } else if const_int_of(func, a).is_some_and(|(c, _)| c == 2) {
                    b
                } else {
                    return None;
                }
            } else if oi.op == Opcode::Select && oops.len() >= 3 {
                // `PtrOffset(base, Select(c, 0, h*2))`
                let c = ValueId::new(oops[0]);
                let tv = ValueId::new(oops[1]);
                let fv = ValueId::new(oops[2]);
                if const_int_of(func, tv).is_some_and(|(v, _)| v == 0)
                    && match_linear_scale_of(func, fv, half_len) == Some(2)
                {
                    return Some(HalfOffset::Dynamic);
                }
                if const_int_of(func, fv).is_some_and(|(v, _)| v == 0)
                    && match_linear_scale_of(func, tv, half_len) == Some(2)
                {
                    if let Some(cm) = func.value_meta(c)
                        && !cm.flags.contains(ValueFlags::IS_PARAM)
                        && func.insts[cm.def as usize].op == Opcode::Not
                    {
                        return Some(HalfOffset::Dynamic);
                    }
                }
                return None;
            } else {
                return None;
            };
            if elem_off == half_len {
                return Some(HalfOffset::ConstHalf1);
            }
            // Check `elem_off == Mul(sel, half_len)` or `Select(c, 0, half_len)`.
            let em = func.value_meta(elem_off)?;
            if em.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ei = func.insts[em.def as usize];
            let eops = func.inst_raw_operands(&ei);
            match ei.op {
                Opcode::Mul if eops.len() >= 2 => {
                    let (a, b) = (ValueId::new(eops[0]), ValueId::new(eops[1]));
                    let sel = if a == half_len {
                        b
                    } else if b == half_len {
                        a
                    } else {
                        return None;
                    };
                    classify_bool_01_sel(func, sel)
                }
                Opcode::Select if eops.len() >= 3 => {
                    let tv = ValueId::new(eops[1]);
                    let fv = ValueId::new(eops[2]);
                    if const_int_of(func, tv).is_some_and(|(v, _)| v == 0) && fv == half_len {
                        Some(HalfOffset::Dynamic)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Checks if `sel` is a `{0, 1}` value (`ZExt(b: i1)`, `Select(c, 0, 1)`, `Xor(zext(b), 1)`, etc.).
fn classify_bool_01_sel(func: &Function, sel: ValueId) -> Option<HalfOffset> {
    if let Some((c, _)) = const_int_of(func, sel) {
        return match c {
            0 => Some(HalfOffset::ConstHalf0),
            1 => Some(HalfOffset::ConstHalf1),
            _ => None,
        };
    }
    let meta = func.value_meta(sel)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let b = ValueId::new(ops[0]);
            if func.value_type(b) != Some(TypeId::I1) {
                return None;
            }
            // `ZExt(b)` == 0 when `!b`. If `b` is `Not(x)`, then `is_zero = x`!
            if let Some(bm) = func.value_meta(b)
                && !bm.flags.contains(ValueFlags::IS_PARAM)
                && func.insts[bm.def as usize].op == Opcode::Not
            {
                return Some(HalfOffset::Dynamic);
            }
            None
        }
        Opcode::Select if ops.len() >= 3 => {
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            if const_int_of(func, tv).is_some_and(|(v, _)| v == 0)
                && const_int_of(func, fv).is_some_and(|(v, _)| v == 1)
            {
                Some(HalfOffset::Dynamic)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns `Some(is_zero_val_to_emit_or_use)` if `(ptr_a, ptr_b)` are complementary halves
/// `(dst[s*h..], dst[(s^1)*h..])` of `root_base`!
/// Returns `Some((cond_i1, invert_cond))` where `C_A` reads half 0 iff `(cond_i1 ^ invert_cond) == true`.
fn match_complementary_halves(
    func: &Function,
    ptr_a: ValueId,
    ptr_b: ValueId,
    root_base: ValueId,
    half_len: ValueId,
) -> Option<(Option<(ValueId, bool)>, bool)> {
    // Try direct `classify_half_ptr` first.
    if let (Some(ha), Some(hb)) = (
        classify_half_ptr(func, ptr_a, root_base, half_len),
        classify_half_ptr(func, ptr_b, root_base, half_len),
    ) {
        match (ha, hb) {
            (HalfOffset::ConstHalf0, HalfOffset::ConstHalf1) => return Some((None, false)),
            (HalfOffset::ConstHalf1, HalfOffset::ConstHalf0) => return Some((None, true)),
            _ => {}
        }
    }

    // Match `PtrOffset(root, Shl(Mul(sel_a, h), 1))` vs `PtrOffset(root, Shl(Mul(sel_b, h), 1))`
    // or `Select(c, half0, half1)` vs `Select(c, half1, half0)`.
    let extract_sel_i1 = |p: ValueId| -> Option<(ValueId, bool)> {
        // Returns `(b: i1, is_one_when_b_true)`: `p` selects half 1 when `(b ^ !is_one_when_b_true)`.
        let meta = func.value_meta(p)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Select && ops.len() >= 3 {
            let c = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            let th = classify_half_ptr(func, tv, root_base, half_len)?;
            let fh = classify_half_ptr(func, fv, root_base, half_len)?;
            return match (th, fh) {
                (HalfOffset::ConstHalf0, HalfOffset::ConstHalf1) => Some((c, false)),
                (HalfOffset::ConstHalf1, HalfOffset::ConstHalf0) => Some((c, true)),
                _ => None,
            };
        }
        if inst.op != Opcode::PtrOffset || ops.len() < 2 {
            return None;
        }
        if !same_root_ptr(func, ValueId::new(ops[0]), root_base) {
            return None;
        }
        let off = ValueId::new(ops[1]);
        let om = func.value_meta(off)?;
        if om.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let oi = func.insts[om.def as usize];
        let oops = func.inst_raw_operands(&oi);
        if oi.op == Opcode::Select && oops.len() >= 3 {
            let c = ValueId::new(oops[0]);
            let tv = ValueId::new(oops[1]);
            let fv = ValueId::new(oops[2]);
            if const_int_of(func, tv).is_some_and(|(v, _)| v == 0)
                && match_linear_scale_of(func, fv, half_len) == Some(2)
            {
                return Some((c, false));
            }
            if const_int_of(func, fv).is_some_and(|(v, _)| v == 0)
                && match_linear_scale_of(func, tv, half_len) == Some(2)
            {
                return Some((c, true));
            }
        }
        let elem_off = if oi.op == Opcode::Shl
            && oops.len() >= 2
            && const_int_of(func, ValueId::new(oops[1])).is_some_and(|(c, _)| c == 1)
        {
            ValueId::new(oops[0])
        } else {
            return None;
        };
        let em = func.value_meta(elem_off)?;
        if em.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ei = func.insts[em.def as usize];
        let eops = func.inst_raw_operands(&ei);
        if ei.op == Opcode::Mul && eops.len() >= 2 {
            let (a, b) = (ValueId::new(eops[0]), ValueId::new(eops[1]));
            let sel = if same_readonly_val(func, a, half_len) {
                b
            } else if same_readonly_val(func, b, half_len) {
                a
            } else {
                return None;
            };
            return extract_01_bit(func, sel);
        }
        None
    };

    let (ba, a_is_one_when_true) = extract_sel_i1(ptr_a)?;
    let (bb, b_is_one_when_true) = extract_sel_i1(ptr_b)?;
    // Complementary iff same `i1` with opposite polarity, OR `bb == Not(ba)` with same polarity,
    // OR `ba` and `bb` are complementary `ICmp` predicates on the same operands!
    if ba == bb && a_is_one_when_true != b_is_one_when_true {
        // `C_A` reads half 0 iff `ba` is false (when `a_is_one_when_true`) or true (when `!a_is_one_when_true`).
        return Some((Some((ba, a_is_one_when_true)), false));
    }
    let is_not_of = |x: ValueId, y: ValueId| -> bool {
        func.value_meta(x).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && func.insts[m.def as usize].op == Opcode::Not
                && func
                    .inst_raw_operands(&func.insts[m.def as usize])
                    .first()
                    .is_some_and(|&w| ValueId::new(w) == y)
        })
    };
    let are_complementary_icmps = |x: ValueId, y: ValueId| -> bool {
        let (Some(mx), Some(my)) = (func.value_meta(x), func.value_meta(y)) else {
            return false;
        };
        if mx.flags.contains(ValueFlags::IS_PARAM) || my.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let ix = func.insts[mx.def as usize];
        let iy = func.insts[my.def as usize];
        if ix.op != Opcode::ICmp || iy.op != Opcode::ICmp {
            return false;
        }
        let ox = func.inst_raw_operands(&ix);
        let oy = func.inst_raw_operands(&iy);
        if ox.len() < 2 || oy.len() < 2 {
            return false;
        }
        let (xl, xr) = (ValueId::new(ox[0]), ValueId::new(ox[1]));
        let (yl, yr) = (ValueId::new(oy[0]), ValueId::new(oy[1]));
        let (Some(px), Some(py)) = (ICmpPred::from_u16(ix.aux), ICmpPred::from_u16(iy.aux)) else {
            return false;
        };
        if xl == yl && xr == yr && py == invert_icmp_pred(px) {
            return true;
        }
        if xl == yr && xr == yl && py == invert_icmp_pred(swap_icmp_pred(px)) {
            return true;
        }
        false
    };
    if (is_not_of(bb, ba) || is_not_of(ba, bb) || are_complementary_icmps(ba, bb))
        && a_is_one_when_true == b_is_one_when_true
    {
        return Some((Some((ba, a_is_one_when_true)), false));
    }
    None
}

/// Extracts `(b: i1, is_one_when_b_true)` from `ZExt(b)`, `Xor(ZExt(b), 1)`, `Sub(1, ZExt(b))`,
/// `Select(c, 0, 1)` / `Select(c, 1, 0)`, or packed 2-byte `[bool; 2]` in `i16` (`Or(ZExt(b0), Shl(ZExt(b1), 8))`).
fn extract_01_bit(func: &Function, v: ValueId) -> Option<(ValueId, bool)> {
    extract_01_bit_rec(func, v, 0)
}

fn extract_01_bit_rec(func: &Function, v: ValueId, depth: usize) -> Option<(ValueId, bool)> {
    if depth > 10 {
        return None;
    }
    let is_i1 = func.value_type(v) == Some(TypeId::I1);
    let Some(meta) = func.value_meta(v) else {
        return is_i1.then_some((v, true));
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return is_i1.then_some((v, true));
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Not if is_i1 && !ops.is_empty() => {
            if let Some((bit, pol)) = extract_01_bit_rec(func, ValueId::new(ops[0]), depth + 1) {
                return Some((bit, !pol));
            }
            Some((v, true))
        }
        Opcode::ZExt if !ops.is_empty() => {
            extract_01_bit_rec(func, ValueId::new(ops[0]), depth + 1)
        }
        Opcode::Trunc if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            let trunc_to_le8 = func
                .value_type(v)
                .and_then(|t| t.int_bits())
                .is_some_and(|bits| bits <= 8);
            // Low byte of `Or(ZExt(b0), Shl(ZExt(b1), 8))` (ONLY valid when truncating to <= 8 bits!)
            // or high byte via `Trunc(LShr(zext(or), 8))`!
            if trunc_to_le8
                && let Some(sm) = func.value_meta(src)
                && !sm.flags.contains(ValueFlags::IS_PARAM)
            {
                let si = func.insts[sm.def as usize];
                let sops = func.inst_raw_operands(&si);
                if si.op == Opcode::Or && sops.len() >= 2 {
                    let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                    let is_shl8 = |x: ValueId| -> bool {
                        func.value_meta(x).is_some_and(|xm| {
                            !xm.flags.contains(ValueFlags::IS_PARAM)
                                && func.insts[xm.def as usize].op == Opcode::Shl
                                && func
                                    .inst_raw_operands(&func.insts[xm.def as usize])
                                    .get(1)
                                    .is_some_and(|&w| {
                                        const_int_of(func, ValueId::new(w))
                                            .is_some_and(|(c, _)| c == 8)
                                    })
                        })
                    };
                    if is_shl8(b) {
                        if let Some(r) = extract_01_bit_rec(func, a, depth + 1) {
                            return Some(r);
                        }
                    }
                    if is_shl8(a) {
                        if let Some(r) = extract_01_bit_rec(func, b, depth + 1) {
                            return Some(r);
                        }
                    }
                }
                if si.op == Opcode::LShr
                    && sops.len() >= 2
                    && const_int_of(func, ValueId::new(sops[1])).is_some_and(|(c, _)| c == 8)
                {
                    let mut inner = ValueId::new(sops[0]);
                    if let Some(im) = func.value_meta(inner)
                        && !im.flags.contains(ValueFlags::IS_PARAM)
                        && func.insts[im.def as usize].op == Opcode::ZExt
                    {
                        inner = ValueId::new(func.inst_raw_operands(&func.insts[im.def as usize])[0]);
                    }
                    if let Some(im) = func.value_meta(inner)
                        && !im.flags.contains(ValueFlags::IS_PARAM)
                    {
                        let ii = func.insts[im.def as usize];
                        let iops = func.inst_raw_operands(&ii);
                        if ii.op == Opcode::Or && iops.len() >= 2 {
                            let (oa, ob) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
                            for (cand, other) in [(oa, ob), (ob, oa)] {
                                // Ensure `other` fits in the low byte (e.g. a 0/1 bit) so it
                                // cannot contribute high bits after `>> 8`.
                                if extract_01_bit_rec(func, other, depth + 1).is_none() {
                                    continue;
                                }
                                if let Some(om) = func.value_meta(cand)
                                    && !om.flags.contains(ValueFlags::IS_PARAM)
                                    && func.insts[om.def as usize].op == Opcode::Shl
                                {
                                    let sh_ops =
                                        func.inst_raw_operands(&func.insts[om.def as usize]);
                                    if sh_ops.len() >= 2
                                        && const_int_of(func, ValueId::new(sh_ops[1]))
                                            .is_some_and(|(c, _)| c == 8)
                                    {
                                        if let Some(r) = extract_01_bit_rec(
                                            func,
                                            ValueId::new(sh_ops[0]),
                                            depth + 1,
                                        ) {
                                            return Some(r);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(r) = extract_01_bit_rec(func, src, depth + 1) {
                return Some(r);
            }
            is_i1.then_some((v, true))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let inner = if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                a
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                b
            } else {
                return is_i1.then_some((v, true));
            };
            if let Some((bit, pol)) = extract_01_bit_rec(func, inner, depth + 1) {
                return Some((bit, !pol));
            }
            is_i1.then_some((v, true))
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if const_int_of(func, a).is_some_and(|(c, _)| c == 1)
                && let Some((bit, pol)) = extract_01_bit_rec(func, b, depth + 1)
            {
                return Some((bit, !pol));
            }
            None
        }
        Opcode::Select if ops.len() >= 3 => {
            let c = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            if const_int_of(func, tv).is_some_and(|(x, _)| x == 1)
                && const_int_of(func, fv).is_some_and(|(x, _)| x == 0)
            {
                Some((c, true))
            } else if const_int_of(func, tv).is_some_and(|(x, _)| x == 0)
                && const_int_of(func, fv).is_some_and(|(x, _)| x == 1)
            {
                Some((c, false))
            } else {
                is_i1.then_some((v, true))
            }
        }
        Opcode::ICmp if is_i1 && ops.len() >= 2 => {
            // Canonicalize `ICmp(Eq/Ne, x, 0)` where `x` itself traces to a 0/1 bit!
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                return Some((v, true));
            };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let cmp_zero_arg = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
                Some(a)
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
                Some(b)
            } else {
                None
            };
            if let Some(arg) = cmp_zero_arg
                && matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
                && let Some((bit, pol)) = extract_01_bit_rec(func, arg, depth + 1)
            {
                return Some((bit, if pred == ICmpPred::Ne { pol } else { !pol }));
            }
            Some((v, true))
        }
        _ => is_i1.then_some((v, true)),
    }
}

fn same_root_ptr(func: &Function, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return true;
    }
    match (trace_ptr_to_param(func, a), trace_ptr_to_param(func, b)) {
        (Some(pa), Some(pb)) => pa == pb,
        _ => false,
    }
}

/// Checks whether a linear single-entry/single-exit path exists from `start_bb` to `target_bb`
/// containing ONLY Pure/ReadOnly/Phi/Jump/Branch/Lifetime instructions (zero stores, zero calls,
/// zero non-cold side branches!). Returns `(path_blocks_excluding_target, cold_panic_checks)` where
/// each `cold_panic_checks` item is `(cond_val, pass_on_true, check_bb, cold_bb)`.
fn verify_linear_pure_path(
    func: &Function,
    cfg_info: &CfgInfo,
    start_bb: BlockId,
    target_bb: BlockId,
    allowed_initial_preds: Option<&FxHashSet<BlockId>>,
) -> Option<(Vec<BlockId>, Vec<(ValueId, bool, BlockId, BlockId)>)> {
    let mut blocks = Vec::new();
    let mut cold_checks = Vec::new();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut cur = start_bb;
    for step in 0..24 {
        if cur == target_bb {
            return Some((blocks, cold_checks));
        }
        if !visited.insert(cur) {
            return None;
        }
        if step > 0 && cfg_info.preds(cur).len() != 1 {
            return None;
        }
        if step == 0
            && let Some(allowed) = allowed_initial_preds
            && cfg_info.preds(cur).iter().any(|p| !allowed.contains(p))
        {
            return None;
        }
        for iid in func.block_insts(cur) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => match classify_inst_effect(func, &inst, None) {
                    EffectKind::Pure | EffectKind::ReadOnly => {}
                    _ => return None,
                },
            }
        }
        let term = func.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return None;
        }
        let ti = func.insts[term.index()];
        let nxt = match ti.op {
            Opcode::Jump => BlockId::new(func.inst_raw_operands(&ti)[0]),
            Opcode::Branch => {
                let bops = func.inst_raw_operands(&ti);
                let cond = ValueId::new(bops[0]);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                if is_cold_term(func, bf) {
                    cold_checks.push((cond, true, cur, bf));
                    bt
                } else if is_cold_term(func, bt) {
                    cold_checks.push((cond, false, cur, bt));
                    bf
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        blocks.push(cur);
        cur = nxt;
    }
    None
}

/// Checks whether a value `v` transitively depends on any value in `base_set` via pure ops
/// outside `ca_all_set`, returning `Some(true)` if dependent, `Some(false)` if independent,
/// or `None` if it encounters a cycle, a base-dependent `Phi`, or a non-pure op depending on
/// `base_set`. Always inspects operands even when `v` dominates `hoist_bb` (e.g. a GVN-CSE'd
/// `ca_end = PtrOffset(dst, h * 2)` hoisted to `fast_bb` or `hoist_bb`!).
#[allow(clippy::too_many_arguments)]
fn collect_base_dependent_slice(
    func: &Function,
    val_def_bb: &FxHashMap<ValueId, BlockId>,
    ca_all_set: &FxHashSet<BlockId>,
    base_set: &FxHashSet<ValueId>,
    v: ValueId,
    memo: &mut FxHashMap<ValueId, bool>,
    visiting: &mut FxHashSet<ValueId>,
    out_slice: &mut Vec<InstId>,
    slice_seen: &mut FxHashSet<InstId>,
    depth: usize,
) -> Option<bool> {
    if depth > 32 {
        return None;
    }
    if base_set.contains(&v) {
        return Some(true);
    }
    if let Some(&res) = memo.get(&v) {
        return Some(res);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        memo.insert(v, false);
        return Some(false);
    }
    let &dbb = val_def_bb.get(&v)?;
    if ca_all_set.contains(&dbb) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let inst = func.insts[iid.index()];
    if matches!(
        inst.op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstVec
            | Opcode::AddrOfGlobal
            | Opcode::AddrOfSlot
    ) {
        memo.insert(v, false);
        return Some(false);
    }
    if !visiting.insert(v) {
        // Loop-carried cycle (e.g. loop Phi outside `C_A`): fail closed!
        return None;
    }
    let mut deps = Vec::new();
    for_each_inst_value_use(func, &inst, |u| deps.push(u));
    let mut any_base_dep = false;
    for u in deps {
        if collect_base_dependent_slice(
            func,
            val_def_bb,
            ca_all_set,
            base_set,
            u,
            memo,
            visiting,
            out_slice,
            slice_seen,
            depth + 1,
        )? {
            any_base_dep = true;
        }
    }
    visiting.remove(&v);
    if any_base_dep {
        // Any value that depends on `ca.bases[j]` MUST be pure (never a `Phi`, `Load`, `Call`, etc.)
        // so we can safely recompute it per half from `(target_dst, target_w)`!
        if inst.op == Opcode::Phi || classify_inst_effect(func, &inst, None) != EffectKind::Pure {
            return None;
        }
        if slice_seen.insert(iid) {
            out_slice.push(iid);
        }
    }
    memo.insert(v, any_base_dep);
    Some(any_base_dep)
}

/// Collects backward hoist slice to `hoist_bb` (pure ops + loads provably non-aliasing `root_base`).
/// When `strict_dom` is true, instructions defined in `hoist_bb` itself are also included in `out`
/// (needed when inserting at the TOP of `hoist_bb` before splitting its existing body into `cont_bb`).
#[allow(clippy::too_many_arguments)]
fn collect_hoist_slice_checked(
    func: &Function,
    dom: &DomTree,
    escapes: &[crate::analysis::EscapeKind],
    val_def_bb: &FxHashMap<ValueId, BlockId>,
    hoist_bb: BlockId,
    strict_dom: bool,
    root_base: ValueId,
    readonly_only: bool,
    v: ValueId,
    seen: &mut FxHashSet<InstId>,
    out: &mut Vec<InstId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(&dbb) = val_def_bb.get(&v) else {
        return false;
    };
    if dom.dominates(dbb, hoist_bb) && (!strict_dom || dbb != hoist_bb) {
        return true;
    }
    let iid = InstId::new(meta.def);
    if seen.contains(&iid) {
        return true;
    }
    let inst = func.insts[iid.index()];
    if matches!(inst.op, Opcode::Phi | Opcode::AddrOfSlot) {
        return false;
    }
    match classify_inst_effect(func, &inst, None) {
        EffectKind::Pure => {}
        EffectKind::ReadOnly if inst.op == Opcode::Load => {
            let ptr = ValueId::new(func.inst_raw_operands(&inst)[0]);
            let from_readonly_param = trace_ptr_to_param(func, ptr)
                .is_some_and(|acc| param_is_readonly(func, acc.param_idx));
            if readonly_only {
                if !from_readonly_param {
                    return false;
                }
            } else if !from_readonly_param
                && alias(func, escapes, ptr, 8, root_base, 0) != AliasResult::NoAlias
            {
                return false;
            }
        }
        _ => return false,
    }
    let mut deps = Vec::new();
    for_each_inst_value_use(func, &inst, |u| deps.push(u));
    for u in deps {
        if !collect_hoist_slice_checked(
            func,
            dom,
            escapes,
            val_def_bb,
            hoist_bb,
            strict_dom,
            root_base,
            readonly_only,
            u,
            seen,
            out,
            depth + 1,
        ) {
            return false;
        }
    }
    seen.insert(iid);
    out.push(iid);
    true
}

/// Finds a chained, structurally equivalent pair `(ia, ib)` of `ChunkedWideReducePlan`s
/// with matching `chunk_size`, `rem_mode`, `bases.len()`, `accs` (verified via
/// `wide_acc_terms_equiv` with identity base ordering!), clean linear path `ca_exit -> cb_hdr`,
/// and `cb_final_exit_bb` having ONLY `cb`-internal predecessors and sum-only PHIs.
fn find_equiv_chunked_pair(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    chunkeds: &[ChunkedWideReducePlan],
) -> Option<(usize, usize, Vec<BlockId>, Vec<(ValueId, bool, BlockId, BlockId)>)> {
    for (ia, ca) in chunkeds.iter().enumerate() {
        for (ib, cb) in chunkeds.iter().enumerate() {
            if ia == ib {
                continue;
            }
            if ca.chunk_size != cb.chunk_size
                || ca.rem_mode != cb.rem_mode
                || ca.outer_sums.len() != cb.outer_sums.len()
                || ca.bases.len() != cb.bases.len()
                || ca.accs.len() != cb.accs.len()
                || !dom.dominates(ca.outer_hdr, cb.outer_hdr)
            {
                continue;
            }
            // Full structural equivalence between `C_A` and `C_B` (Bug 1b)!
            let id_base_map: Vec<usize> = (0..ca.bases.len()).collect();
            let accs_equiv = (0..ca.accs.len()).all(|ai| {
                wide_acc_terms_equiv(&ca.nodes, &ca.accs[ai], &cb.nodes, &cb.accs[ai], &id_base_map)
            });
            if !accs_equiv {
                continue;
            }
            let sums_match = ca
                .outer_sums
                .iter()
                .zip(&cb.outer_sums)
                .all(|(sa, sb)| sa.acc_idx == sb.acc_idx && sb.init_val == sa.final_exit_val);
            if !sums_match {
                continue;
            }
            let lens_ok = match (ca.total_len, cb.total_len) {
                (Some(la), Some(lb)) => same_readonly_val(func, la, lb),
                (None, None) => {
                    const_int_of(func, ca.chunks_val).is_some()
                        && const_int_of(func, ca.chunks_val) == const_int_of(func, cb.chunks_val)
                }
                _ => false,
            };
            if !lens_ok {
                continue;
            }
            // Verify `cb_final_exit_bb` has ONLY `C_B` predecessors and sum-only PHIs (Bug 1c)!
            if cfg_info
                .preds(cb.final_exit_bb)
                .iter()
                .any(|p| !cb.all_blocks.contains(p))
            {
                continue;
            }
            let cb_exit_phis_ok = func
                .block_insts(cb.final_exit_bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .all(|iid| {
                    let r = func.insts[iid.index()].result;
                    cb.outer_sums.iter().any(|s| s.final_exit_val == r)
                });
            if !cb_exit_phis_ok {
                continue;
            }
            // Verify linear pure/readonly path `ca.final_exit_bb -> cb.outer_hdr` with ZERO stores,
            // ZERO calls, ZERO non-cold side branches (Bug 1c)!
            let Some((mid_blocks, mid_cold_checks)) = verify_linear_pure_path(
                func,
                cfg_info,
                ca.final_exit_bb,
                cb.outer_hdr,
                Some(&ca.all_blocks),
            ) else {
                continue;
            };
            // Ensure NO value defined in `mid_blocks` (which will be bypassed) escapes outside `C_B`!
            let mut mid_defs: FxHashSet<ValueId> = FxHashSet::default();
            for &mb in &mid_blocks {
                for iid in func.block_insts(mb) {
                    let r = func.insts[iid.index()].result;
                    if r.is_valid() {
                        mid_defs.insert(r);
                    }
                }
            }
            let mut bypassed_set: FxHashSet<BlockId> = ca.all_blocks.clone();
            for &mb in &mid_blocks {
                bypassed_set.insert(mb);
            }
            for &cbb in &cb.all_blocks {
                bypassed_set.insert(cbb);
            }
            let mut mid_escapes = false;
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if bypassed_set.contains(&bb) || is_cold_term(func, bb) {
                    continue;
                }
                for iid in func.block_insts(bb) {
                    for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                        if mid_defs.contains(&u) {
                            mid_escapes = true;
                        }
                    });
                }
            }
            if mid_escapes {
                continue;
            }
            return Some((ia, ib, mid_blocks, mid_cold_checks));
        }
    }
    None
}

/// Clones `C_A` right at `splice_bb` (splitting `splice_bb` into `splice_bb -> cloned_C -> post_bb`),
/// recomputing `base_dep_slice` from `(target_dst, target_w)` BEFORE entering `cloned_C` (Bug 1a!),
/// and passing `target_inits` as the outer sum PHI initial values.
#[allow(clippy::too_many_arguments)]
fn splice_chunked_clone_at_exit(
    func: &mut Function,
    snap: &Function,
    splice_bb: BlockId,
    split_existing_insts: bool,
    ca_all_blocks: &[BlockId],
    ca_all_set: &FxHashSet<BlockId>,
    ca_preheader: BlockId,
    ca_outer_hdr: BlockId,
    ca_final_exit_bb: BlockId,
    ca_final_exit_pred: BlockId,
    ca_skip_rem_pred: Option<BlockId>,
    ca_extra_exit_preds: &[BlockId],
    ca_bases: &[ValueId],
    dst_base_idx: usize,
    ca_outer_sums: &[crate::passes::simd_loop_vec::ChunkedOuterSum],
    hoist_vmap: &FxHashMap<ValueId, ValueId>,
    base_dep_slice: &[InstId],
    target_dst: ValueId,
    target_w: &FxHashMap<usize, ValueId>,
    target_inits: &[ValueId],
) -> Option<(Vec<ValueId>, BlockId)> {
    let post_bb = func.create_block();
    if split_existing_insts {
        // Move all non-PHI instructions of `splice_bb` into `post_bb`.
        let to_move: Vec<InstId> = func
            .block_insts(splice_bb)
            .filter(|&iid| func.insts[iid.index()].op != Opcode::Phi)
            .collect();
        for iid in to_move {
            move_inst_to_block_end(func, iid, post_bb);
        }
        // Update PHI predecessors in successors of `post_bb` from `splice_bb` -> `post_bb`.
        update_split_succ_phi_preds(func, splice_bb, post_bb);
    }

    // Create cloned blocks for `ca_all_blocks`.
    let mut bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &ob in ca_all_blocks {
        let nb = func.create_block();
        func.blocks[nb.index()].cold = snap.blocks[ob.index()].cold;
        bmap.insert(ob, nb);
    }
    bmap.insert(ca_preheader, splice_bb);
    bmap.insert(ca_final_exit_bb, post_bb);

    let mut vmap = hoist_vmap.clone();
    vmap.insert(ca_bases[dst_base_idx], target_dst);
    for (&j, &wv) in target_w {
        vmap.insert(ca_bases[j], wv);
    }

    let empty_bmap = FxHashMap::default();
    let empty_smap = FxHashMap::default();
    // Recompute per-half derived values (like `end_ptr`, `rest_ptr`) from `(target_dst, target_w)`
    // inside `splice_bb` BEFORE jumping into `bmap[ca_outer_hdr]` (Bug 1a)!
    for &dep_iid in base_dep_slice {
        clone_inst_cross_fn(
            func,
            snap,
            splice_bb,
            None,
            dep_iid,
            &mut vmap,
            &empty_bmap,
            &empty_smap,
        )?;
    }

    // Allocate PHIs in all cloned blocks, overriding ONLY outer sum PHIs' preheader incoming edge.
    let mut pending_phis = Vec::new();
    let mut outer_sum_phi_override: FxHashMap<InstId, ValueId> = FxHashMap::default();
    for &ob in ca_all_blocks {
        let nb = bmap[&ob];
        for iid in snap.block_insts(ob) {
            let inst = snap.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let ty = snap.value_type(inst.result)?;
            let (new_pid, new_res) = append_phi(func, nb, ty, &[]);
            vmap.insert(inst.result, new_res);
            if ob == ca_outer_hdr
                && let Some(si) = ca_outer_sums.iter().position(|os| {
                    let incs = snap.phi_incomings(&inst);
                    incs.contains(&(ca_preheader, os.init_val))
                        && (inst.result == os.outer_exit_val
                            || incs.iter().any(|&(_, bv)| bv == os.outer_exit_val))
                })
            {
                outer_sum_phi_override.insert(iid, target_inits[si]);
            }
            pending_phis.push((iid, new_pid));
        }
    }

    // Clone instructions in RPO order of `snap`.
    let snap_cfg = CfgInfo::compute(snap);
    for &ob in &snap_cfg.rpo {
        if !ca_all_set.contains(&ob) {
            continue;
        }
        let nb = bmap[&ob];
        for iid in snap.block_insts(ob) {
            let inst = snap.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            clone_inst_cross_fn(func, snap, nb, None, iid, &mut vmap, &bmap, &empty_smap)?;
        }
    }

    // Populate cloned PHI incomings.
    for (src_pid, new_pid) in pending_phis {
        let incs = snap.phi_incomings(&snap.insts[src_pid.index()]);
        for (pred, val) in incs {
            let new_pred = bmap.get(&pred).copied().unwrap_or(pred);
            let mapped_v = if pred == ca_preheader
                && let Some(&ov) = outer_sum_phi_override.get(&src_pid)
            {
                ov
            } else {
                vmap.get(&val).copied().unwrap_or(val)
            };
            add_phi_incoming(func, new_pid, new_pred, mapped_v);
        }
    }

    // Connect `splice_bb` -> `bmap[ca_outer_hdr]`.
    append_void_inst(
        func,
        splice_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[bmap[&ca_outer_hdr].raw()],
        0,
    );

    // Collect cloned final exit sums (inserting merge PHIs in `post_bb` if `ca_final_exit_bb`
    // had a `skip_rem_pred` or `extra_exit_preds` merge PHI!).
    let mut valid_exit_preds: Vec<BlockId> = vec![ca_final_exit_pred];
    if let Some(sp) = ca_skip_rem_pred
        && !valid_exit_preds.contains(&sp)
    {
        valid_exit_preds.push(sp);
    }
    for &ep in ca_extra_exit_preds {
        if !valid_exit_preds.contains(&ep) {
            valid_exit_preds.push(ep);
        }
    }
    let mut out_sums = Vec::with_capacity(ca_outer_sums.len());
    for os in ca_outer_sums {
        if let Some(&mapped) = vmap.get(&os.final_exit_val) {
            out_sums.push(mapped);
        } else if snap
            .block_insts(ca_final_exit_bb)
            .take_while(|&iid| snap.insts[iid.index()].op == Opcode::Phi)
            .any(|iid| snap.insts[iid.index()].result == os.final_exit_val)
        {
            let phi_iid = snap
                .block_insts(ca_final_exit_bb)
                .find(|&iid| snap.insts[iid.index()].result == os.final_exit_val)?;
            let incs = snap.phi_incomings(&snap.insts[phi_iid.index()]);
            let mut new_incs = Vec::new();
            for (pred, val) in incs {
                if valid_exit_preds.contains(&pred) {
                    let np = *bmap.get(&pred)?;
                    let nv = vmap.get(&val).copied().unwrap_or(val);
                    new_incs.push((np, nv));
                }
            }
            if new_incs.is_empty() {
                return None;
            }
            let (_, pv) = insert_phi_at_top(func, post_bb, TypeId::I64, &new_incs);
            out_sums.push(pv);
        } else {
            return None;
        }
    }
    Some((out_sums, post_bb))
}

/// Verifies that every non-readonly load feeding `cond` is EXCLUSIVELY a direct field load
/// `Load(PtrOffset(dst_param, proven_len_off))` matching `proven_dst_len_fields` (and all other
/// operations in the full backward slice back to parameters/constants are pure or loads from
/// `READ_ONLY` parameters). Fails closed on any `Phi`, `AddrOfSlot`, call, or non-proven load!
fn check_only_uses_ro_or_proven_dst_len(
    snap: &Function,
    proven_dst_len_fields: &FxHashSet<(usize, i64)>,
    cond: ValueId,
) -> bool {
    fn walk(
        snap: &Function,
        proven: &FxHashSet<(usize, i64)>,
        v: ValueId,
        seen: &mut FxHashSet<InstId>,
        depth: usize,
    ) -> bool {
        if depth > 32 {
            return false;
        }
        let Some(meta) = snap.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let iid = InstId::new(meta.def);
        if !seen.insert(iid) {
            return true;
        }
        let inst = snap.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::AddrOfSlot) {
            return false;
        }
        match classify_inst_effect(snap, &inst, None) {
            EffectKind::Pure => {}
            EffectKind::ReadOnly if inst.op == Opcode::Load => {
                let ptr = ValueId::new(snap.inst_raw_operands(&inst)[0]);
                let from_ro_param = trace_ptr_to_param(snap, ptr)
                    .is_some_and(|acc| param_is_readonly(snap, acc.param_idx));
                if !from_ro_param {
                    let (root, off) = decompose_ptr_const_offset(snap, ptr);
                    let is_proven_dst_len = snap
                        .params
                        .iter()
                        .position(|&p| p == root)
                        .is_some_and(|pi| proven.contains(&(pi, off)));
                    if !is_proven_dst_len {
                        return false;
                    }
                    // `decompose_ptr_const_offset` only traverses constant `PtrOffset`/`Bitcast`
                    // back to the parameter `root`, so no hidden dynamic loads exist in `ptr`.
                    return true;
                }
            }
            _ => return false,
        }
        let mut deps = Vec::new();
        for_each_inst_value_use(snap, &inst, |u| deps.push(u));
        deps.into_iter()
            .all(|u| walk(snap, proven, u, seen, depth + 1))
    }
    let mut seen = FxHashSet::default();
    walk(snap, proven_dst_len_fields, cond, &mut seen, 0)
}

/// Emits pre-`P` readonly consumer bounds checks at the top of `fast_bb` branching to `slow_bb`
/// if any cold-panic check from `C`'s setup fails (preserving 100% exact panic & memory semantics!).
///
/// NEVER silently drops ANY cold check!
/// - Checks provably depending ONLY on `READ_ONLY` params / pure ops are hoisted to `fast_bb -> slow_bb`.
/// - When `proven_dst_len_fields` is `Some(proven)` (exact `(dst_param_idx, len_off)` pairs proven
///   in `L_P`), a non-readonly check may ONLY be deferred if EVERY non-readonly load feeding it is
///   exclusively `Load(PtrOffset(dst_param, proven_len_off))`! Any other non-readonly guard (e.g.
///   protecting another pointer `w_ptr` via `state.w_len` or a validity flag) fails closed (`None`).
/// - Deferred checks from `pre_ca_checks` remain live on `lp_exit_bb -> ... -> ca_preheader`, and
///   deferred checks from `mid_checks` are returned in `deferred_mid_checks` so the caller MUST
///   re-emit them at `ca_preheader` before bypassing `C_A -> C_B`!
#[allow(clippy::too_many_arguments)]
fn hoist_readonly_consumer_bounds_guards(
    func: &mut Function,
    snap: &Function,
    dom: &DomTree,
    escapes: &[EscapeKind],
    val_def_bb: &FxHashMap<ValueId, BlockId>,
    fast_bb: BlockId,
    slow_bb_opt: Option<BlockId>,
    root_base: ValueId,
    pre_ca_checks: &[(ValueId, bool, BlockId, BlockId)],
    mid_checks: &[(ValueId, bool, BlockId, BlockId)],
    proven_dst_len_fields: Option<&FxHashSet<(usize, i64)>>,
) -> Option<(BlockId, Vec<(ValueId, bool, BlockId, BlockId)>)> {
    if pre_ca_checks.is_empty() && mid_checks.is_empty() {
        return Some((fast_bb, Vec::new()));
    }
    let mut ro_checks: Vec<(ValueId, bool)> = Vec::new();
    let mut ro_slice: Vec<InstId> = Vec::new();
    let mut ro_seen: FxHashSet<InstId> = FxHashSet::default();
    let mut deferred_mid_checks: Vec<(ValueId, bool, BlockId, BlockId)> = Vec::new();

    for &(cond, pass_on_true, _check_bb, _cold_bb) in pre_ca_checks {
        let mut tmp_slice = Vec::new();
        let mut tmp_seen = ro_seen.clone();
        if collect_hoist_slice_checked(
            snap,
            dom,
            escapes,
            val_def_bb,
            fast_bb,
            true,
            root_base,
            true,
            cond,
            &mut tmp_seen,
            &mut tmp_slice,
            0,
        ) {
            ro_seen = tmp_seen;
            ro_slice.extend(tmp_slice);
            ro_checks.push((cond, pass_on_true));
        } else if let Some(proven) = proven_dst_len_fields
            && check_only_uses_ro_or_proven_dst_len(snap, proven, cond)
        {
            // Keep live on `lp_exit_bb -> ... -> ca_preheader` (never dropped!).
            continue;
        } else {
            return None;
        }
    }
    for &(cond, pass_on_true, check_bb, cold_bb) in mid_checks {
        let mut tmp_slice = Vec::new();
        let mut tmp_seen = ro_seen.clone();
        if collect_hoist_slice_checked(
            snap,
            dom,
            escapes,
            val_def_bb,
            fast_bb,
            true,
            root_base,
            true,
            cond,
            &mut tmp_seen,
            &mut tmp_slice,
            0,
        ) {
            ro_seen = tmp_seen;
            ro_slice.extend(tmp_slice);
            ro_checks.push((cond, pass_on_true));
        } else if let Some(proven) = proven_dst_len_fields
            && check_only_uses_ro_or_proven_dst_len(snap, proven, cond)
        {
            // Re-emit at `ca_preheader` before bypassing `C_A -> C_B` (never dropped!).
            deferred_mid_checks.push((cond, pass_on_true, check_bb, cold_bb));
        } else {
            return None;
        }
    }
    if ro_checks.is_empty() {
        return Some((fast_bb, deferred_mid_checks));
    }
    let slow_bb = slow_bb_opt?;
    // Split `fast_bb` BEFORE its first non-PHI instruction so `ro_checks` execute BEFORE `P`!
    let cont_bb = func.create_block();
    let to_move: Vec<InstId> = func
        .block_insts(fast_bb)
        .filter(|&iid| func.insts[iid.index()].op != Opcode::Phi)
        .collect();
    for iid in to_move {
        move_inst_to_block_end(func, iid, cont_bb);
    }
    // Fix PHI preds in successors of `cont_bb` from `fast_bb` -> `cont_bb`.
    update_split_succ_phi_preds(func, fast_bb, cont_bb);
    let mut g_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let empty_bmap = FxHashMap::default();
    let empty_smap = FxHashMap::default();
    for &iid in &ro_slice {
        clone_inst_cross_fn(
            func,
            snap,
            fast_bb,
            None,
            iid,
            &mut g_vmap,
            &empty_bmap,
            &empty_smap,
        )?;
    }
    let mut all_ok: Option<ValueId> = None;
    for &(cond, pass_on_true) in &ro_checks {
        let mc = g_vmap.get(&cond).copied().unwrap_or(cond);
        let c_ok = if pass_on_true {
            mc
        } else {
            append_val_inst(
                func,
                fast_bb,
                Opcode::Not,
                InstFlags::NONE,
                TypeId::I1,
                &[mc.raw()],
                0,
            )
        };
        all_ok = Some(match all_ok {
            None => c_ok,
            Some(prev) => append_val_inst(
                func,
                fast_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[prev.raw(), c_ok.raw()],
                0,
            ),
        });
    }
    let cond_v = all_ok.expect("non-empty ro_checks");
    append_void_inst(
        func,
        fast_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[cond_v.raw(), cont_bb.raw(), slow_bb.raw()],
        0,
    );
    Some((cont_bb, deferred_mid_checks))
}

/// Collects the exact set of `(dst_param_idx, len_off)` field pairs for which `L_P` itself
/// executes dominating cold-panic slice bounds checks `off <= dst_len && half_len <= dst_len - off`
/// (where `off == half_len * view_bit` and `dst_len == Load(PtrOffset(dst_param, len_off))`)
/// before reaching every latch of `L_P`.
#[allow(clippy::too_many_arguments)]
fn lp_proven_dst_len_fields(
    func: &Function,
    dom: &DomTree,
    lp_blocks: &[BlockId],
    lp_latches: &[BlockId],
    dst_root: ValueId,
    view_iv: ValueId,
    half_len: ValueId,
) -> FxHashSet<(usize, i64)> {
    let mut proven_fields: FxHashSet<(usize, i64)> = FxHashSet::default();
    if lp_latches.is_empty() {
        return proven_fields;
    }

    // `dst_root` must be loaded from a `Vec`/slice struct parameter `dst_param`, and `L_P`
    // must execute dominating cold-panic bounds checks proving `off <= dst_len && half_len <= dst_len - off`
    // (where `off == half_len * view_bit` and `dst_len == Load(PtrOffset(dst_param, len_off))`).
    let Some(dst_acc) = trace_ptr_to_param(func, dst_root) else {
        return proven_fields;
    };
    let Some(dst_ptr_off) = dst_acc.field_off else {
        return proven_fields;
    };
    let dst_param_idx = dst_acc.param_idx;

    let dst_len_load_off = |v: ValueId| -> Option<i64> {
        let m = func.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[m.def as usize];
        if inst.op != Opcode::Load {
            return None;
        }
        let ptr = ValueId::new(func.inst_raw_operands(&inst)[0]);
        let (root, off) = decompose_ptr_const_offset(func, ptr);
        if func.params.get(dst_param_idx).copied() == Some(root) && off != dst_ptr_off {
            Some(off)
        } else {
            None
        }
    };
    let is_view_half_off = |v: ValueId| -> bool {
        let Some(m) = func.value_meta(v) else {
            return false;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let inst = func.insts[m.def as usize];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Mul && ops.len() >= 2 {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            return (same_readonly_val(func, a, half_len) && is_view_01_of(func, b, view_iv))
                || (same_readonly_val(func, b, half_len) && is_view_01_of(func, a, view_iv));
        }
        false
    };

    // Collect `(off_val, len_load_val, len_off)` tuples proven `off_val <= len_load_val` dominating all latches.
    let mut proven_off_le_len: Vec<(ValueId, ValueId, i64)> = Vec::new();
    for &bb in lp_blocks {
        if !lp_latches.iter().all(|&l| dom.dominates(bb, l)) {
            continue;
        }
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&func.insts[term.index()]);
        let cond = ValueId::new(bops[0]);
        let bt = BlockId::new(bops[1]);
        let bf = BlockId::new(bops[2]);
        let pass_on_true = if is_cold_term(func, bf) {
            true
        } else if is_cold_term(func, bt) {
            false
        } else {
            continue;
        };
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(raw_pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        let pred = if pass_on_true {
            raw_pred
        } else {
            invert_icmp_pred(raw_pred)
        };
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        if pred == ICmpPred::Ule && is_view_half_off(cl) {
            if let Some(len_off) = dst_len_load_off(cr) {
                proven_off_le_len.push((cl, cr, len_off));
            }
        } else if pred == ICmpPred::Uge && is_view_half_off(cr) {
            if let Some(len_off) = dst_len_load_off(cl) {
                proven_off_le_len.push((cr, cl, len_off));
            }
        }
    }
    if proven_off_le_len.is_empty() {
        return proven_fields;
    }

    // Now verify a dominating cold-panic check proves `half_len <= len_load - off`!
    for &bb in lp_blocks {
        if !lp_latches.iter().all(|&l| dom.dominates(bb, l)) {
            continue;
        }
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&func.insts[term.index()]);
        let cond = ValueId::new(bops[0]);
        let bt = BlockId::new(bops[1]);
        let bf = BlockId::new(bops[2]);
        let pass_on_true = if is_cold_term(func, bf) {
            true
        } else if is_cold_term(func, bt) {
            false
        } else {
            continue;
        };
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(raw_pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        let pred = if pass_on_true {
            raw_pred
        } else {
            invert_icmp_pred(raw_pred)
        };
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let rem_v = if pred == ICmpPred::Ule && same_readonly_val(func, cl, half_len) {
            Some(cr)
        } else if pred == ICmpPred::Uge && same_readonly_val(func, cr, half_len) {
            Some(cl)
        } else {
            None
        };
        let Some(rem) = rem_v else {
            continue;
        };
        let Some(rm) = func.value_meta(rem) else {
            continue;
        };
        if rm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ri = func.insts[rm.def as usize];
        if ri.op == Opcode::Sub {
            let rops = func.inst_raw_operands(&ri);
            if rops.len() >= 2 {
                let (sa, sb) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
                for &(p_off, p_len, len_off) in &proven_off_le_len {
                    if p_off == sb && p_len == sa {
                        proven_fields.insert((dst_param_idx, len_off));
                    }
                }
            }
        }
    }
    proven_fields
}

/// Re-emits non-readonly `mid_checks` (from bypassed `C_A -> C_B`) right at `ca_preheader`
/// BEFORE jumping to `cb_final_exit_bb` so NO cold check (e.g. `acc.len` or `assert!(dst[0] > 0)`)
/// is ever silently dropped! Fails closed (`false`) if any check or its cold panic block depends
/// on a value inside `C_A`, a `Phi`, or a non-pure/non-load op.
#[allow(clippy::too_many_arguments)]
fn emit_deferred_mid_checks_at_ca_preheader(
    func: &mut Function,
    snap: &Function,
    sdom: &DomTree,
    val_def_bb: &FxHashMap<ValueId, BlockId>,
    ca_all_set: &FxHashSet<BlockId>,
    ca_preheader: BlockId,
    cb_final_exit_bb: BlockId,
    deferred_mid_checks: &[(ValueId, bool, BlockId, BlockId)],
) -> bool {
    fn collect_post_lp_slice(
        snap: &Function,
        sdom: &DomTree,
        val_def_bb: &FxHashMap<ValueId, BlockId>,
        ca_all_set: &FxHashSet<BlockId>,
        ca_preheader: BlockId,
        v: ValueId,
        seen: &mut FxHashSet<InstId>,
        out: &mut Vec<InstId>,
        depth: usize,
    ) -> bool {
        if depth > 32 {
            return false;
        }
        let Some(meta) = snap.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let Some(&dbb) = val_def_bb.get(&v) else {
            return false;
        };
        if ca_all_set.contains(&dbb) {
            return false;
        }
        if sdom.dominates(dbb, ca_preheader) {
            return true;
        }
        let iid = InstId::new(meta.def);
        if seen.contains(&iid) {
            return true;
        }
        let inst = snap.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::AddrOfSlot) {
            return false;
        }
        match classify_inst_effect(snap, &inst, None) {
            EffectKind::Pure => {}
            EffectKind::ReadOnly if inst.op == Opcode::Load => {}
            _ => return false,
        }
        let mut deps = Vec::new();
        for_each_inst_value_use(snap, &inst, |u| deps.push(u));
        for u in deps {
            if !collect_post_lp_slice(
                snap,
                sdom,
                val_def_bb,
                ca_all_set,
                ca_preheader,
                u,
                seen,
                out,
                depth + 1,
            ) {
                return false;
            }
        }
        seen.insert(iid);
        out.push(iid);
        true
    }

    let mut slice_seen: FxHashSet<InstId> = FxHashSet::default();
    let mut slice_insts: Vec<InstId> = Vec::new();
    // (cond, pass_on_true, phi_substitutions, non_phi_cold_insts)
    let mut cold_plans: Vec<(ValueId, bool, Vec<(ValueId, ValueId)>, Vec<InstId>)> = Vec::new();

    for &(cond, pass_on_true, check_bb, cold_bb) in deferred_mid_checks {
        if ca_all_set.contains(&cold_bb) || !is_cold_term(snap, cold_bb) {
            return false;
        }
        let cold_insts: Vec<InstId> = snap.block_insts(cold_bb).collect();
        if cold_insts.is_empty() || cold_insts.len() > 16 {
            return false;
        }
        if !collect_post_lp_slice(
            snap,
            sdom,
            val_def_bb,
            ca_all_set,
            ca_preheader,
            cond,
            &mut slice_seen,
            &mut slice_insts,
            0,
        ) {
            return false;
        }
        // Resolve any `Phi` in a shared `cold_bb` along the specific incoming edge `check_bb`!
        let mut phi_subs: Vec<(ValueId, ValueId)> = Vec::new();
        let mut non_phi_insts: Vec<InstId> = Vec::new();
        for &ciid in &cold_insts {
            let cinst = snap.insts[ciid.index()];
            if cinst.op == Opcode::Phi {
                let incs = snap.phi_incomings(&cinst);
                let Some(&(_, inc_v)) = incs.iter().find(|&&(p, _)| p == check_bb) else {
                    return false;
                };
                if !collect_post_lp_slice(
                    snap,
                    sdom,
                    val_def_bb,
                    ca_all_set,
                    ca_preheader,
                    inc_v,
                    &mut slice_seen,
                    &mut slice_insts,
                    0,
                ) {
                    return false;
                }
                phi_subs.push((cinst.result, inc_v));
            } else {
                non_phi_insts.push(ciid);
            }
        }
        let cold_defs: FxHashSet<ValueId> = cold_insts
            .iter()
            .filter_map(|&iid| {
                let r = snap.insts[iid.index()].result;
                r.is_valid().then_some(r)
            })
            .collect();
        let mut cold_ext_uses = Vec::new();
        for &ciid in &non_phi_insts {
            for_each_inst_value_use(snap, &snap.insts[ciid.index()], |u| {
                if !cold_defs.contains(&u) {
                    cold_ext_uses.push(u);
                }
            });
        }
        for u in cold_ext_uses {
            if !collect_post_lp_slice(
                snap,
                sdom,
                val_def_bb,
                ca_all_set,
                ca_preheader,
                u,
                &mut slice_seen,
                &mut slice_insts,
                0,
            ) {
                return false;
            }
        }
        cold_plans.push((cond, pass_on_true, phi_subs, non_phi_insts));
    }

    // Replace `ca_preheader`'s `Jump(ca_outer_hdr)` with the deferred check chain -> `cb_final_exit_bb`.
    let old_term = func.blocks[ca_preheader.index()].last_inst;
    if !old_term.is_valid() {
        return false;
    }
    unlink_inst_clean(func, old_term);

    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let empty_bmap = FxHashMap::default();
    let empty_smap = FxHashMap::default();
    for &iid in &slice_insts {
        if clone_inst_cross_fn(
            func,
            snap,
            ca_preheader,
            None,
            iid,
            &mut vmap,
            &empty_bmap,
            &empty_smap,
        )
        .is_none()
        {
            return false;
        }
    }

    let mut cur_bb = ca_preheader;
    for (cond, pass_on_true, phi_subs, non_phi_insts) in cold_plans {
        let cold_clone = func.create_block();
        func.blocks[cold_clone.index()].cold = true;
        let mut cold_vmap = vmap.clone();
        for (phi_res, inc_v) in phi_subs {
            let mapped_inc = vmap.get(&inc_v).copied().unwrap_or(inc_v);
            cold_vmap.insert(phi_res, mapped_inc);
        }
        for ciid in non_phi_insts {
            if clone_inst_cross_fn(
                func,
                snap,
                cold_clone,
                None,
                ciid,
                &mut cold_vmap,
                &empty_bmap,
                &empty_smap,
            )
            .is_none()
            {
                return false;
            }
        }
        let next_bb = func.create_block();
        let mapped_cond = vmap.get(&cond).copied().unwrap_or(cond);
        let (bt, bf) = if pass_on_true {
            (next_bb, cold_clone)
        } else {
            (cold_clone, next_bb)
        };
        append_void_inst(
            func,
            cur_bb,
            Opcode::Branch,
            InstFlags::NONE,
            &[mapped_cond.raw(), bt.raw(), bf.raw()],
            0,
        );
        cur_bb = next_bb;
    }
    append_void_inst(
        func,
        cur_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[cb_final_exit_bb.raw()],
        0,
    );
    true
}

/// Recognizes external heap allocator and OOM runtime hooks whose signatures differ from
/// the raw C/Rust `__rust_alloc` ABI handled by `classify_callee_allocator` (for example,
/// extern `alloc::alloc::Global as core::alloc::Allocator::{allocate, allocate_zeroed,
/// deallocate, grow, grow_zeroed, shrink}`, C `malloc`/`calloc`/`realloc`/`free`, and OOM
/// abort handlers `__rdl_oom` / `handle_alloc_error`). Defined functions are intentionally
/// excluded so their actual IR bodies are always analyzed recursively.
fn is_known_extern_allocator_or_oom(module: &Module, fid: FuncId) -> bool {
    let Some(ext) = module.extern_func(fid) else {
        return false;
    };
    if ext.sig.variadic {
        return false;
    }
    let name = ext.name.as_str();
    let c_name = name.strip_prefix('_').unwrap_or(name);
    if matches!(
        c_name,
        "malloc" | "calloc" | "realloc" | "free" | "posix_memalign" | "aligned_alloc"
    ) {
        return true;
    }
    if matches!(
        name,
        "__rdl_oom"
            | "___rdl_oom"
            | "__rust_alloc_error_handler"
            | "___rust_alloc_error_handler"
    ) {
        return true;
    }
    let v0 = name.strip_prefix("__R").map(|_| &name[1..]).unwrap_or(name);
    if v0.starts_with("_R") {
        if v0.ends_with("7___rustc9___rdl_oom")
            || v0.ends_with("7___rustc26___rust_alloc_error_handler")
            || (v0.contains("5alloc5alloc") && v0.ends_with("18handle_alloc_error"))
        {
            return true;
        }
        if v0.contains("5alloc5alloc")
            && v0.contains("6Global")
            && v0.contains("4core5alloc9Allocator")
            && (v0.ends_with("8allocate")
                || v0.ends_with("15allocate_zeroed")
                || v0.ends_with("10deallocate")
                || v0.ends_with("4grow")
                || v0.ends_with("11grow_zeroed")
                || v0.ends_with("6shrink"))
        {
            return true;
        }
    }
    let leg = name.strip_prefix("__ZN").map(|_| &name[1..]).unwrap_or(name);
    if leg.starts_with("_ZN") {
        if leg.contains("5alloc5alloc18handle_alloc_error") {
            return true;
        }
        if leg.contains("alloc..alloc..Global")
            && leg.contains("core..alloc..Allocator")
            && (leg.contains("8allocate17h")
                || leg.contains("15allocate_zeroed17h")
                || leg.contains("10deallocate17h")
                || leg.contains("4grow17h")
                || leg.contains("11grow_zeroed17h")
                || leg.contains("6shrink17h"))
        {
            return true;
        }
    }
    false
}

/// Recursively verifies that `fid` ONLY writes through its pointer parameters or known global
/// allocator hooks (never touching writable globals, unknown external callees, inline asm, or
/// atomics/indirect calls).
fn callee_only_touches_args_or_alloc(
    module: &Module,
    fid: FuncId,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    visited: &mut FxHashSet<FuncId>,
) -> bool {
    if !visited.insert(fid) {
        return true;
    }
    if effects
        .and_then(|e| e.get(&fid))
        .is_some_and(|s| s.readnone || s.readonly)
    {
        return true;
    }
    if classify_callee_allocator(module, fid).is_some()
        || is_known_extern_allocator_or_oom(module, fid)
    {
        return true;
    }
    let Some(cfn) = module.defined_func(fid) else {
        return false;
    };
    for bi in 0..cfn.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if cfn.blocks[bi].cold || is_cold_term(cfn, bb) {
            continue;
        }
        for iid in cfn.block_insts(bb) {
            let inst = cfn.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfGlobal => {
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        return false;
                    }
                    let Some(&raw_id) = cfn.inst_raw_operands(&inst).first() else {
                        return false;
                    };
                    let did = DataId::new(raw_id);
                    if module
                        .data_objects
                        .get(did.index())
                        .is_none_or(|d| d.writable)
                    {
                        return false;
                    }
                }
                Opcode::Call | Opcode::TailCall => {
                    let Some(cd) = cfn.aux_calls.get(inst.aux as usize) else {
                        return false;
                    };
                    let CallTarget::Direct(sub_fid) = cd.target else {
                        return false;
                    };
                    if !callee_only_touches_args_or_alloc(module, sub_fid, effects, visited) {
                        return false;
                    }
                }
                Opcode::IndirectCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg => return false,
                _ => {}
            }
        }
    }
    true
}

/// Aligns 2-half producer `[0, 1]` and 2-half perspective consumer `[s, s ^ 1]` inside a private
/// fused helper so `C_half0` sits directly after `P_half0` (using `Select(is_zero, wA, wB)`) and
/// `C_half1` sits directly after `P_half1` (using `Select(is_zero, wB, wA)`), exposing BOTH halves
/// directly to `SimdLoopVecPass::analyze_fused_map_wide_reduce`.
fn try_interleave_two_halves(
    func: &mut Function,
    fast_bb: BlockId,
    slow_bb_opt: Option<BlockId>,
    cfg: &OptPipelineConfig,
) -> bool {
    let mut cache = FunctionAnalysisCache::new();
    let (cfg_info, dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);

    // 1. Collect all `i16` `ElemMapPlan`s and all `ChunkedWideReducePlan`s.
    let mut maps: Vec<ElemMapPlan> = Vec::new();
    let mut chunkeds: Vec<ChunkedWideReducePlan> = Vec::new();
    for lp in &loops.loops {
        if lp.children.is_empty()
            && let Some(m) = analyze_elem_map_or_prevec(func, cfg_info, lp, cold_tiers, cfg)
            && m.elem_bytes == 2
            && const_int_of(func, m.base.iv_start).is_some_and(|(c, _)| c == 0)
        {
            maps.push(m);
        }
        if lp.children.len() == 1
            && let Some(c) = analyze_chunked_wide_reduction(func, cfg_info, loops, lp, cold_tiers, cfg)
        {
            chunkeds.push(c);
        }
    }
    if maps.len() < 2 || chunkeds.len() < 2 {
        return false;
    }

    // 2. Find a chained, structurally equivalent pair `(c_a, c_b)` (Bugs 1b & 1c)!
    let Some((ia, ib, _mid_blocks, mid_cold_checks)) =
        find_equiv_chunked_pair(func, cfg_info, dom, &chunkeds)
    else {
        return false;
    };
    let ca = &chunkeds[ia];
    let cb = &chunkeds[ib];
    let const_total_len = ca
        .total_len
        .and_then(|v| const_int_of(func, v).map(|(c, _)| c))
        .or_else(|| {
            const_int_of(func, ca.chunks_val).map(|(cc, _)| cc * u128::from(ca.chunk_size))
        });

    // 3. Find producer `ElemMap`s writing half 0 (`root + 0`) and half 1 (`root + h * 2`) with length `half_len`,
    //    verifying strict linear post-dominance (no early exits, no aliasing writes!) between
    //    `P_0 -> P_1 -> C_A` (Bug 1c)!
    let len_matches = |v: ValueId| -> bool {
        if let Some(tl) = ca.total_len
            && same_readonly_val(func, v, tl)
        {
            return true;
        }
        if let Some(ct) = const_total_len
            && const_int_of(func, v).is_some_and(|(c, _)| c == ct)
        {
            return true;
        }
        false
    };
    let mut p0_idx = None;
    let mut p1_idx = None;
    let mut root_base = ValueId::INVALID;
    let mut half1_dst = ValueId::INVALID;
    let mut half_len = ValueId::INVALID;
    let mut p1_to_ca_cold_checks = Vec::new();
    for (i0, m0) in maps.iter().enumerate() {
        if !len_matches(m0.base.iv_end) || !dom.dominates(m0.base.exit_bb, ca.outer_hdr) {
            continue;
        }
        let m0_set: FxHashSet<BlockId> = m0
            .base
            .chain
            .iter()
            .chain(m0.prevec_blocks.iter())
            .copied()
            .collect();
        for (i1, m1) in maps.iter().enumerate() {
            if i0 == i1 || !len_matches(m1.base.iv_end) {
                continue;
            }
            let m1_entry = m1.prevec_entry_bb.unwrap_or(m1.base.hdr);
            if !dom.dominates(m0.base.exit_bb, m1_entry)
                || !dom.dominates(m1.base.exit_bb, ca.outer_hdr)
            {
                continue;
            }
            if !matches!(
                classify_half_ptr(func, m1.dst_base, m0.dst_base, m0.base.iv_end),
                Some(HalfOffset::ConstHalf1)
            ) {
                continue;
            }
            let m1_set: FxHashSet<BlockId> = m1
                .base
                .chain
                .iter()
                .chain(m1.prevec_blocks.iter())
                .copied()
                .collect();
            // Verify zero early exits and zero side-effecting stores/calls between `P_0` and `P_1`,
            // and between `P_1` and `C_A` (Bug 1c)!
            if verify_linear_pure_path(func, cfg_info, m0.base.exit_bb, m1_entry, Some(&m0_set))
                .is_none()
            {
                continue;
            }
            let Some((_, checks_1a)) = verify_linear_pure_path(
                func,
                cfg_info,
                m1.base.exit_bb,
                ca.outer_hdr,
                Some(&m1_set),
            ) else {
                continue;
            };
            p0_idx = Some(i0);
            p1_idx = Some(i1);
            root_base = m0.dst_base;
            half1_dst = m1.dst_base;
            half_len = m0.base.iv_end;
            p1_to_ca_cold_checks = checks_1a;
            break;
        }
        if p0_idx.is_some() {
            break;
        }
    }
    let (Some(i0), Some(i1)) = (p0_idx, p1_idx) else {
        return false;
    };
    let m0 = &maps[i0];
    let m1 = &maps[i1];

    // 4. Match `C_A`'s and `C_B`'s `dst` base index as complementary halves of `root_base`!
    let mut matched_dst_idx = None;
    let mut swizzle_spec = None;
    for j in 0..ca.bases.len() {
        if let Some(sw) =
            match_complementary_halves(func, ca.bases[j], cb.bases[j], root_base, half_len)
        {
            matched_dst_idx = Some(j);
            swizzle_spec = Some(sw);
            break;
        }
    }
    let (Some(dst_base_idx), Some((dyn_cond, const_swapped))) = (matched_dst_idx, swizzle_spec)
    else {
        return false;
    };

    // 5. Partition `ca_live_in` into invariant values (hoisted once to `hoist_bb`) vs
    //    `ca.bases[j]`-derived values (`base_dep_slice`, recomputed per half in `splice_bb` — Bug 1a!).
    let hoist_bb = m0.prevec_entry_bb.unwrap_or(m0.base.ph);
    let mut val_def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                val_def_bb.insert(r, bb);
            }
        }
    }
    let escapes = compute_escape_map(func, None);
    let ca_blocks: Vec<BlockId> = ca.all_blocks.iter().copied().collect();
    let ca_defs: FxHashSet<ValueId> = ca_blocks
        .iter()
        .flat_map(|&b| func.block_insts(b))
        .filter_map(|iid| {
            let r = func.insts[iid.index()].result;
            r.is_valid().then_some(r)
        })
        .collect();
    let ca_base_set: FxHashSet<ValueId> = ca.bases.iter().copied().collect();
    let mut ca_live_in: Vec<ValueId> = Vec::new();
    for &b in &ca_blocks {
        for iid in func.block_insts(b) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |u| {
                if !ca_defs.contains(&u) && !ca_base_set.contains(&u) && !ca_live_in.contains(&u) {
                    ca_live_in.push(u);
                }
            });
        }
    }

    let mut base_dep_memo: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut base_dep_slice: Vec<InstId> = Vec::new();
    let mut base_dep_seen: FxHashSet<InstId> = FxHashSet::default();
    let mut need_vals: Vec<ValueId> = Vec::new();
    for j in 0..ca.bases.len() {
        if j != dst_base_idx {
            need_vals.push(ca.bases[j]);
            need_vals.push(cb.bases[j]);
        }
    }
    if let Some((cbit, _)) = dyn_cond {
        need_vals.push(cbit);
    }
    need_vals.push(ca.chunks_val);
    for os in &ca.outer_sums {
        need_vals.push(os.init_val);
    }
    for &v in &ca_live_in {
        let mut visiting: FxHashSet<ValueId> = FxHashSet::default();
        let Some(is_dep) = collect_base_dependent_slice(
            func,
            &val_def_bb,
            &ca.all_blocks,
            &ca_base_set,
            v,
            &mut base_dep_memo,
            &mut visiting,
            &mut base_dep_slice,
            &mut base_dep_seen,
            0,
        ) else {
            return false;
        };
        if !is_dep && !need_vals.contains(&v) {
            need_vals.push(v);
        }
    }
    // Also hoist any non-base-dependent operands of `base_dep_slice` to `hoist_bb`!
    for &dep_iid in &base_dep_slice {
        let inst = func.insts[dep_iid.index()];
        for_each_inst_value_use(func, &inst, |u| {
            if !ca_base_set.contains(&u)
                && !base_dep_memo.get(&u).copied().unwrap_or(false)
                && !need_vals.contains(&u)
            {
                need_vals.push(u);
            }
        });
    }

    let mut to_hoist: Vec<InstId> = Vec::new();
    let mut hoist_seen: FxHashSet<InstId> = FxHashSet::default();
    for &v in &need_vals {
        if v == ca.bases[dst_base_idx] {
            continue;
        }
        if !collect_hoist_slice_checked(
            func,
            dom,
            &escapes,
            &val_def_bb,
            hoist_bb,
            false,
            root_base,
            false,
            v,
            &mut hoist_seen,
            &mut to_hoist,
            0,
        ) {
            return false;
        }
    }

    // Snapshot all data we need before mutating `func`.
    let p0_exit_bb = m0.base.exit_bb;
    let p1_exit_bb = m1.base.exit_bb;
    let ca_preheader = ca.preheader;
    let ca_outer_hdr = ca.outer_hdr;
    let ca_final_exit_bb = ca.final_exit_bb;
    let cb_final_exit_bb = cb.final_exit_bb;
    let ca_bases = ca.bases.clone();
    let cb_bases = cb.bases.clone();
    let ca_outer_sums = ca.outer_sums.clone();
    let cb_outer_sums = cb.outer_sums.clone();
    let ca_all_blocks: Vec<BlockId> = ca.all_blocks.iter().copied().collect();
    let ca_all_set = ca.all_blocks.clone();
    let ca_final_exit_pred = ca.final_exit_pred;
    let ca_skip_rem_pred = ca.skip_rem_pred;
    let ca_extra_exit_preds = ca.extra_exit_preds.clone();

    let ca_ph_term = func.blocks[ca_preheader.index()].last_inst;
    if !ca_ph_term.is_valid()
        || func.insts[ca_ph_term.index()].op != Opcode::Jump
        || BlockId::new(func.inst_raw_operands(&func.insts[ca_ph_term.index()])[0]) != ca_outer_hdr
    {
        return false;
    }

    // 6. Take a snapshot before mutating so we can abort cleanly on any failure!
    let func_snap = func.clone();
    let mut hoist_bb = hoist_bb;
    if !p1_to_ca_cold_checks.is_empty() || !mid_cold_checks.is_empty() {
        let mut scache = FunctionAnalysisCache::new();
        let (_, sdom, _, _) = scache.cfg_dom_loops_cold_tiers(&func_snap, None);
        let Some((cont_bb, _)) = hoist_readonly_consumer_bounds_guards(
            func,
            &func_snap,
            sdom,
            &escapes,
            &val_def_bb,
            fast_bb,
            slow_bb_opt,
            root_base,
            &p1_to_ca_cold_checks,
            &mid_cold_checks,
            None,
        ) else {
            *func = func_snap;
            return false;
        };
        if hoist_bb == fast_bb {
            hoist_bb = cont_bb;
        }
    }

    // Clone hoisted setup instructions right before `hoist_bb`'s terminator!
    let hoist_term = func.blocks[hoist_bb.index()].last_inst;
    if !hoist_term.is_valid() {
        *func = func_snap;
        return false;
    }
    let mut hoist_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let empty_bmap = FxHashMap::default();
    let empty_smap = FxHashMap::default();
    for &iid in &to_hoist {
        if clone_inst_cross_fn(
            func,
            &func_snap,
            hoist_bb,
            Some(hoist_term),
            iid,
            &mut hoist_vmap,
            &empty_bmap,
            &empty_smap,
        )
        .is_none()
        {
            *func = func_snap;
            return false;
        }
    }
    let map_h = |v: ValueId| hoist_vmap.get(&v).copied().unwrap_or(v);

    // Emit `w_for_0[j]` and `w_for_1[j]` in `hoist_bb` before `hoist_term`!
    let mut w_for_0: FxHashMap<usize, ValueId> = FxHashMap::default();
    let mut w_for_1: FxHashMap<usize, ValueId> = FxHashMap::default();
    let is_zero_v = dyn_cond.map(|(cbit, invert)| {
        let cb_h = map_h(cbit);
        if invert {
            let inst_id = InstId::from_usize(func.insts.len());
            let val = func.alloc_value(inst_id.raw(), TypeId::I1, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&[cb_h.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Not,
                    flags: InstFlags::NONE,
                    result: val,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
            val
        } else {
            cb_h
        }
    });
    for j in 0..ca_bases.len() {
        if j == dst_base_idx {
            continue;
        }
        let wa = map_h(ca_bases[j]);
        let wb = map_h(cb_bases[j]);
        if let Some(iz) = is_zero_v {
            let id0 = InstId::from_usize(func.insts.len());
            let v0 = func.alloc_value(id0.raw(), TypeId::PTR, ValueFlags::NONE);
            let (os0, ol0) = func.push_operands(&[iz.raw(), wa.raw(), wb.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: v0,
                    ops_start: os0,
                    ops_len: ol0,
                    aux: 0,
                },
            );
            let id1 = InstId::from_usize(func.insts.len());
            let v1 = func.alloc_value(id1.raw(), TypeId::PTR, ValueFlags::NONE);
            let (os1, ol1) = func.push_operands(&[iz.raw(), wb.raw(), wa.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: v1,
                    ops_start: os1,
                    ops_len: ol1,
                    aux: 0,
                },
            );
            w_for_0.insert(j, v0);
            w_for_1.insert(j, v1);
        } else if const_swapped {
            w_for_0.insert(j, wb);
            w_for_1.insert(j, wa);
        } else {
            w_for_0.insert(j, wa);
            w_for_1.insert(j, wb);
        }
    }

    let init_sums_0: Vec<ValueId> = ca_outer_sums.iter().map(|s| map_h(s.init_val)).collect();
    let Some((sums_after_0, post_bb_0)) = splice_chunked_clone_at_exit(
        func,
        &func_snap,
        p0_exit_bb,
        true,
        &ca_all_blocks,
        &ca_all_set,
        ca_preheader,
        ca_outer_hdr,
        ca_final_exit_bb,
        ca_final_exit_pred,
        ca_skip_rem_pred,
        &ca_extra_exit_preds,
        &ca_bases,
        dst_base_idx,
        &ca_outer_sums,
        &hoist_vmap,
        &base_dep_slice,
        root_base,
        &w_for_0,
        &init_sums_0,
    ) else {
        *func = func_snap;
        return false;
    };

    let Some((sums_after_1, post_bb_1)) = splice_chunked_clone_at_exit(
        func,
        &func_snap,
        p1_exit_bb,
        true,
        &ca_all_blocks,
        &ca_all_set,
        ca_preheader,
        ca_outer_hdr,
        ca_final_exit_bb,
        ca_final_exit_pred,
        ca_skip_rem_pred,
        &ca_extra_exit_preds,
        &ca_bases,
        dst_base_idx,
        &ca_outer_sums,
        &hoist_vmap,
        &base_dep_slice,
        half1_dst,
        &w_for_1,
        &sums_after_0,
    ) else {
        *func = func_snap;
        return false;
    };

    // Bypass the now-redundant original `C_A -> C_B` by redirecting `effective_ca_preheader -> cb_final_exit_bb`
    // and replacing all uses of `C_B`'s final sums with `sums_after_1`!
    let effective_ca_preheader = if ca_preheader == p1_exit_bb {
        post_bb_1
    } else if ca_preheader == p0_exit_bb {
        post_bb_0
    } else {
        ca_preheader
    };
    replace_terminator_target(func, effective_ca_preheader, ca_outer_hdr, cb_final_exit_bb);
    let cb_exit_phis: Vec<InstId> = func
        .block_insts(cb_final_exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for (si, os_b) in cb_outer_sums.iter().enumerate() {
        replace_all_uses_with(func, os_b.final_exit_val, sums_after_1[si]);
    }
    for pid in cb_exit_phis {
        let res = func.insts[pid.index()].result;
        if cb_outer_sums.iter().any(|s| s.final_exit_val == res) {
            unlink_inst_clean(func, pid);
        }
    }

    func.recompute_cfg();
    true
}

/// Checks if `view_bit` evaluates to `0` when `view_iv == 0` and `1` when `view_iv == 1`
/// (e.g. `view_iv` itself, `ZExt(Not(ICmp::Eq(view_iv, 0)))`, or `ZExt(ICmp::Ne(view_iv, 0))`).
fn is_view_01_of(func: &Function, v: ValueId, view_iv: ValueId) -> bool {
    if v == view_iv {
        return true;
    }
    let Some(m) = func.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if inst.op == Opcode::ZExt && !ops.is_empty() {
        let inner = ValueId::new(ops[0]);
        let Some(im) = func.value_meta(inner) else {
            return false;
        };
        if im.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let ii = func.insts[im.def as usize];
        let iops = func.inst_raw_operands(&ii);
        let is_cmp_zero = |cmp_v: ValueId, want_pred: ICmpPred| -> bool {
            let Some(cm) = func.value_meta(cmp_v) else {
                return false;
            };
            if cm.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let ci = func.insts[cm.def as usize];
            if ci.op != Opcode::ICmp || ICmpPred::from_u16(ci.aux) != Some(want_pred) {
                return false;
            }
            let cops = func.inst_raw_operands(&ci);
            cops.len() >= 2 && {
                let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                (cl == view_iv && const_int_of(func, cr).is_some_and(|(c, _)| c == 0))
                    || (cr == view_iv && const_int_of(func, cl).is_some_and(|(c, _)| c == 0))
            }
        };
        if ii.op == Opcode::Not && !iops.is_empty() {
            return is_cmp_zero(ValueId::new(iops[0]), ICmpPred::Eq);
        }
        return is_cmp_zero(inner, ICmpPred::Ne);
    }
    false
}

/// Checks if `to_ptr == PtrOffset(dst_root_in_p, Shl(Mul(half_len, view_bit), 1))` (or `Mul(..., 2)`),
/// returning `(dst_root_in_p, half_len)` when matched!
fn match_view_half_slice_ptr(
    func: &Function,
    to_ptr: ValueId,
    view_iv: ValueId,
    expected_len: Option<ValueId>,
    expected_const_len: Option<u128>,
) -> Option<(ValueId, ValueId)> {
    let m = func.value_meta(to_ptr)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let dst_root = ValueId::new(ops[0]);
    let byte_off = ValueId::new(ops[1]);
    let om = func.value_meta(byte_off)?;
    if om.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let oi = func.insts[om.def as usize];
    let oops = func.inst_raw_operands(&oi);
    let elem_off = if oi.op == Opcode::Shl
        && oops.len() >= 2
        && const_int_of(func, ValueId::new(oops[1])).is_some_and(|(c, _)| c == 1)
    {
        ValueId::new(oops[0])
    } else if oi.op == Opcode::Mul && oops.len() >= 2 {
        let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
        if const_int_of(func, b).is_some_and(|(c, _)| c == 2) {
            a
        } else if const_int_of(func, a).is_some_and(|(c, _)| c == 2) {
            b
        } else {
            return None;
        }
    } else {
        return None;
    };
    let em = func.value_meta(elem_off)?;
    if em.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ei = func.insts[em.def as usize];
    let eops = func.inst_raw_operands(&ei);
    if ei.op != Opcode::Mul || eops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(eops[0]), ValueId::new(eops[1]));
    let half_len = if is_view_01_of(func, b, view_iv) {
        a
    } else if is_view_01_of(func, a, view_iv) {
        b
    } else {
        return None;
    };
    let len_ok = expected_len.is_some_and(|el| same_readonly_val(func, half_len, el))
        || expected_const_len
            .is_some_and(|cl| const_int_of(func, half_len).is_some_and(|(c, _)| c == cl));
    len_ok.then_some((dst_root, half_len))
}

/// Loop-Embedded Per-Arm Consumer Splicing for Multi-Arm 2-Half Producer Loops (`for view in 0..2`):
/// When `P` has an outer 2-iteration loop (`view = 0, 1`, with 1+ latches) computing a disjoint
/// half slice `to = &mut dst[view * h .. (view + 1) * h]` across 2+ mutually-exclusive arms
/// (hot `ElemMap` fast arms + fallback/call arms like `refresh_cached`) AND `C` computes a
/// structurally equivalent commutative `i64` `add.wrap` `ChunkedWideReduce` pair `(C_A, C_B)`
/// over complementary halves `[dst[s*h..], dst[(s^1)*h..]]`:
/// 1. Keeps `P`'s `for view in 0..2` loop INTACT (zero 2x producer code bloat!).
/// 2. Threads `C`'s `i64` sum accumulator(s) as loop-carried PHIs on `P`'s `for view` header.
/// 3. Computes per-view weight pointers `w_view = Select(view == 0, w_for_0, w_for_1)`.
/// 4. Splices a fresh clone of `C_A` directly at the normal exit of each hot `ElemMap` arm
///    (recomputing derived pointers from `(to, w_view)`!), exposing BOTH arms directly to
///    downstream `SimdLoopVecPass::analyze_fused_map_wide_reduce` for single-pass write-through SIMD!
/// 5. Splices ONE shared standalone clone of `C_A` for all remaining fallback arms.
/// 6. After `for view` exits, bypasses original `C_A -> C_B` straight into `C`'s epilogue!
#[allow(clippy::too_many_arguments)]
fn try_splice_consumer_into_two_half_producer_loop(
    func: &mut Function,
    module: &Module,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    fast_bb: BlockId,
    slow_bb_opt: Option<BlockId>,
    cfg: &OptPipelineConfig,
    multi_arm_only: bool,
) -> bool {
    let mut cache = FunctionAnalysisCache::new();
    let (cfg_info, dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);

    // 1. Find a chained, structurally equivalent pair `(C_A, C_B)` of `ChunkedWideReducePlan`s.
    let mut chunkeds: Vec<ChunkedWideReducePlan> = Vec::new();
    for lp in &loops.loops {
        if lp.children.len() == 1
            && let Some(c) =
                analyze_chunked_wide_reduction(func, cfg_info, loops, lp, cold_tiers, cfg)
        {
            chunkeds.push(c);
        }
    }
    if chunkeds.len() < 2 {
        return false;
    }
    let Some((ia, ib, _mid_blocks, mid_cold_checks)) =
        find_equiv_chunked_pair(func, cfg_info, dom, &chunkeds)
    else {
        return false;
    };
    let ca = &chunkeds[ia];
    let cb = &chunkeds[ib];
    let const_total_len = ca
        .total_len
        .and_then(|v| const_int_of(func, v).map(|(c, _)| c))
        .or_else(|| {
            const_int_of(func, ca.chunks_val).map(|(cc, _)| cc * u128::from(ca.chunk_size))
        });

    // Build def-block map.
    let mut val_def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                val_def_bb.insert(r, bb);
            }
        }
    }

    // 2. Find a 2-trip outer producer loop `L_P` dominating `ca.outer_hdr` (with `>=1` hot
    //    `ElemMap` arms inside `L_P` writing `to_ptr = dst_root + view * half_len * 2`).
    struct ProdLoopCandidate {
        lp_hdr: BlockId,
        lp_ph: BlockId,
        lp_latches: Vec<BlockId>,
        view_iv: ValueId,
        to_ptr: ValueId,
        to_def_bb: BlockId,
        dst_root: ValueId,
        dst_base_idx: usize,
        dyn_cond: Option<(ValueId, bool)>,
        const_swapped: bool,
        hot_arms: Vec<(ElemMapPlan, BlockId)>, // (arm_plan, pure_jump_latch_bb)
        lp_to_ca_cold_checks: Vec<(ValueId, bool, BlockId, BlockId)>,
        proven_dst_len_fields: FxHashSet<(usize, i64)>,
    }

    let mut found_cand: Option<ProdLoopCandidate> = None;
    // Collect parameter indices and stack slots potentially read by `C` (`ca`, `cb`, and `mid_blocks`)
    // so `lp_writes_safe` rejects any write or call inside `L_P` that could alias `C`'s inputs!
    let mut c_read_params: FxHashSet<usize> = FxHashSet::default();
    let mut c_read_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut record_ptr_origin = |p: ValueId| {
        if let Some(acc) = trace_ptr_to_param(func, p) {
            c_read_params.insert(acc.param_idx);
        }
        let mut cur = p;
        for _ in 0..8 {
            let Some(m) = func.value_meta(cur) else {
                break;
            };
            if m.flags.contains(ValueFlags::IS_PARAM) {
                break;
            }
            let inst = func.insts[m.def as usize];
            match inst.op {
                Opcode::AddrOfSlot => {
                    if let Some(&raw_s) = func.inst_raw_operands(&inst).first() {
                        c_read_slots.insert(SlotId::new(raw_s));
                    }
                    break;
                }
                Opcode::PtrOffset | Opcode::Bitcast => {
                    cur = ValueId::new(func.inst_raw_operands(&inst)[0]);
                }
                _ => break,
            }
        }
    };
    for &b in ca.bases.iter().chain(cb.bases.iter()) {
        record_ptr_origin(b);
    }
    for &bb in ca.all_blocks.iter().chain(cb.all_blocks.iter()) {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                record_ptr_origin(ValueId::new(func.inst_raw_operands(&inst)[0]));
            }
        }
    }
    let ptr_slot_id = |mut p: ValueId| -> Option<SlotId> {
        for _ in 0..6 {
            let m = func.value_meta(p)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts[m.def as usize];
            match inst.op {
                Opcode::AddrOfSlot => {
                    return func.inst_raw_operands(&inst).first().map(|&s| SlotId::new(s));
                }
                Opcode::PtrOffset | Opcode::Bitcast => {
                    p = ValueId::new(func.inst_raw_operands(&inst)[0]);
                }
                _ => return None,
            }
        }
        None
    };

    for lp in &loops.loops {
        if lp.children.is_empty()
            || lp.latches.is_empty()
            || ca.all_blocks.contains(&lp.header)
            || cb.all_blocks.contains(&lp.header)
            || !dom.dominates(lp.header, ca.outer_hdr)
        {
            continue;
        }
        let lp_hdr = lp.header;
        let lp_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let hdr_preds = cfg_info.preds(lp_hdr);
        let non_loop_preds: Vec<BlockId> = hdr_preds
            .iter()
            .copied()
            .filter(|p| !lp_set.contains(p))
            .collect();
        if non_loop_preds.len() != 1 {
            continue;
        }
        let lp_ph = non_loop_preds[0];
        if lp.latches.iter().any(|l| !hdr_preds.contains(l)) {
            continue;
        }
        // Check `lp` exits ONLY from `lp_hdr` (no non-cold early exits inside `lp`!).
        let mut lp_non_cold_exits: Vec<(BlockId, BlockId)> = Vec::new();
        for &bb in &lp.blocks {
            for &s in cfg_info.succs(bb) {
                if !lp_set.contains(&s) && !is_cold_term(func, s) {
                    lp_non_cold_exits.push((bb, s));
                }
            }
        }
        if lp_non_cold_exits.len() != 1 || lp_non_cold_exits[0].0 != lp_hdr {
            continue;
        }
        let lp_exit_bb = lp_non_cold_exits[0].1;
        if !dom.dominates(lp_exit_bb, ca.outer_hdr) {
            continue;
        }
        // Verify clean linear pure/readonly path from `lp_exit_bb` to `ca.outer_hdr`!
        let Some((_, lp_to_ca_checks)) =
            verify_linear_pure_path(func, cfg_info, lp_exit_bb, ca.outer_hdr, Some(&lp_set))
        else {
            continue;
        };

        // Match top-tested `0..2` induction variable `view_iv` in `lp_hdr`!
        let term = func.blocks[lp_hdr.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&func.insts[term.index()]);
        let cond = ValueId::new(bops[0]);
        let bt = BlockId::new(bops[1]);
        let bf = BlockId::new(bops[2]);
        let cont_on_true = if lp_set.contains(&bt) && bf == lp_exit_bb {
            true
        } else if lp_set.contains(&bf) && bt == lp_exit_bb {
            false
        } else {
            continue;
        };
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(raw_pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        let cont_pred = if cont_on_true {
            raw_pred
        } else {
            invert_icmp_pred(raw_pred)
        };
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

        let mut matched_view_iv = None;
        for iid in func.block_insts(lp_hdr) {
            let phi = func.insts[iid.index()];
            if phi.op != Opcode::Phi {
                break;
            }
            if func.value_type(phi.result) != Some(TypeId::I64) {
                continue;
            }
            let incs = func.phi_incomings(&phi);
            let init_ok = incs
                .iter()
                .find(|&&(p, _)| p == lp_ph)
                .is_some_and(|&(_, v)| const_int_of(func, v).is_some_and(|(c, _)| c == 0));
            if !init_ok {
                continue;
            }
            // Every latch edge must pass `phi + 1`!
            let all_latches_step1 = lp.latches.iter().all(|&lbb| {
                incs.iter()
                    .find(|&&(p, _)| p == lbb)
                    .is_some_and(|&(_, bv)| match_sync_iv_step_one(func, bv, phi.result).is_some())
            });
            if !all_latches_step1 {
                continue;
            }
            let norm_pred = if cl == phi.result && const_int_of(func, cr).is_some_and(|(c, _)| c == 2)
            {
                Some(cont_pred)
            } else if cr == phi.result && const_int_of(func, cl).is_some_and(|(c, _)| c == 2) {
                Some(swap_icmp_pred(cont_pred))
            } else {
                None
            };
            if matches!(norm_pred, Some(ICmpPred::Ne | ICmpPred::Ult | ICmpPred::Slt)) {
                matched_view_iv = Some(phi.result);
                break;
            }
        }
        let Some(view_iv) = matched_view_iv else {
            continue;
        };

        // Find `to_ptr = dst_root + view * half_len * 2` defined in a block `to_def_bb` inside
        // `lp` that dominates ALL latches of `lp` AND matches `(ca.bases[j], cb.bases[j])`!
        let mut to_match = None;
        for &bb in &lp.blocks {
            if !lp.latches.iter().all(|&l| dom.dominates(bb, l)) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::PtrOffset {
                    continue;
                }
                let Some((dst_root, half_len)) = match_view_half_slice_ptr(
                    func,
                    inst.result,
                    view_iv,
                    ca.total_len,
                    const_total_len,
                ) else {
                    continue;
                };
                // Check if `(ca.bases[j], cb.bases[j])` are complementary halves of `dst_root`!
                for j in 0..ca.bases.len() {
                    if let Some((dc, cs)) = match_complementary_halves(
                        func,
                        ca.bases[j],
                        cb.bases[j],
                        dst_root,
                        half_len,
                    ) {
                        to_match = Some((inst.result, bb, dst_root, half_len, j, dc, cs));
                        break;
                    }
                }
                if to_match.is_some() {
                    break;
                }
            }
            if to_match.is_some() {
                break;
            }
        }
        let Some((to_ptr, to_def_bb, dst_root, half_len, dst_base_idx, dyn_cond, const_swapped)) =
            to_match
        else {
            continue;
        };

        // Verify safety of ALL writes/calls inside `L_P`:
        // - Every `Store`/`Memcpy`/`Memset` inside `L_P` writes ONLY to `to_ptr` (derived from `to_ptr`)
        //   or to a local stack slot not read by `C`.
        // - Every `Call` inside `L_P` MUST be a direct call whose callee only touches its args or
        //   known allocator hooks (`callee_only_touches_args_or_alloc`), and unless `readonly`/`readnone`,
        //   every `PTR` arg MUST be:
        //   (a) a `READ_ONLY` (or zero-write-end) param of a known callee,
        //   (b) derived strictly from `to_ptr` (current half only — never arbitrary `dst_root`!),
        //   (c) a local stack slot not read by `C`, or
        //   (d) a `NO_ALIAS` parameter of `func` distinct from `dst_param` and all `C` read params!
        // - Reject ALL other writing/side-effecting ops (`Memmove`, `Atomic*`, `VecMaskedStore`, etc.)!
        let dst_param_idx_opt = trace_ptr_to_param(func, dst_root).map(|acc| acc.param_idx);
        let mut c_non_dst_read_params = c_read_params.clone();
        if let Some(didx) = dst_param_idx_opt {
            c_non_dst_read_params.remove(&didx);
        }
        if let Some((cbit, _)) = dyn_cond {
            // Also ensure any pointer feeding `dyn_cond` is protected from `L_P` calls!
            if let Some(m) = func.value_meta(cbit)
                && !m.flags.contains(ValueFlags::IS_PARAM)
            {
                let ci = func.insts[m.def as usize];
                for_each_inst_value_use(func, &ci, |u| {
                    if let Some(acc) = trace_ptr_to_param(func, u) {
                        c_non_dst_read_params.insert(acc.param_idx);
                    }
                });
            }
        }
        let ptr_is_derived_from = |mut p: ValueId, target: ValueId| -> bool {
            for _ in 0..8 {
                if p == target {
                    return true;
                }
                let Some(m) = func.value_meta(p) else {
                    return false;
                };
                if m.flags.contains(ValueFlags::IS_PARAM) {
                    return false;
                }
                let inst = func.insts[m.def as usize];
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        p = ValueId::new(func.inst_raw_operands(&inst)[0]);
                    }
                    Opcode::Phi => {
                        // Allow loop-carried pointer PHI initialized from `target` (or `PtrOffset(target, _)`).
                        let incs = func.phi_incomings(&inst);
                        let mut any_init = false;
                        let mut ok = true;
                        for (pred, iv) in incs {
                            if iv == p {
                                continue;
                            }
                            if val_def_bb.get(&iv).is_some_and(|&db| db == pred) {
                                // Backedge step: check `PtrOffset(p, _)`.
                                if let Some(im) = func.value_meta(iv)
                                    && !im.flags.contains(ValueFlags::IS_PARAM)
                                    && func.insts[im.def as usize].op == Opcode::PtrOffset
                                    && ValueId::new(
                                        func.inst_raw_operands(&func.insts[im.def as usize])[0],
                                    ) == p
                                {
                                    continue;
                                }
                            }
                            let mut cur = iv;
                            let mut found_t = false;
                            for _ in 0..4 {
                                if cur == target {
                                    found_t = true;
                                    break;
                                }
                                if let Some(im) = func.value_meta(cur)
                                    && !im.flags.contains(ValueFlags::IS_PARAM)
                                    && func.insts[im.def as usize].op == Opcode::PtrOffset
                                {
                                    cur = ValueId::new(
                                        func.inst_raw_operands(&func.insts[im.def as usize])[0],
                                    );
                                } else {
                                    break;
                                }
                            }
                            if found_t {
                                any_init = true;
                            } else {
                                ok = false;
                            }
                        }
                        return ok && any_init;
                    }
                    _ => return false,
                }
            }
            false
        };
        let ptr_is_safe_local_slot = |p: ValueId| -> bool {
            ptr_slot_id(p).is_some_and(|sid| !c_read_slots.contains(&sid))
        };
        let ptr_is_distinct_noalias_param = |p: ValueId| -> bool {
            let (root, _) = decompose_ptr_const_offset(func, p);
            let Some(pidx) = func.params.iter().position(|&fp| fp == root) else {
                return false;
            };
            if dst_param_idx_opt == Some(pidx) || c_non_dst_read_params.contains(&pidx) {
                return false;
            }
            func.value_meta(root)
                .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS))
        };
        let mut lp_writes_safe = true;
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Store | Opcode::Memcpy | Opcode::Memset => {
                        let dp = ValueId::new(func.inst_raw_operands(&inst)[0]);
                        if !ptr_is_derived_from(dp, to_ptr) && !ptr_is_safe_local_slot(dp) {
                            lp_writes_safe = false;
                            break;
                        }
                    }
                    Opcode::Call => {
                        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                            lp_writes_safe = false;
                            break;
                        };
                        let CallTarget::Direct(callee_fid) = cd.target else {
                            lp_writes_safe = false;
                            break;
                        };
                        let mut visited_callees = FxHashSet::default();
                        if !callee_only_touches_args_or_alloc(
                            module,
                            callee_fid,
                            effects,
                            &mut visited_callees,
                        ) {
                            lp_writes_safe = false;
                            break;
                        }
                        let callee_ro = effects
                            .and_then(|e| e.get(&callee_fid))
                            .is_some_and(|s| s.readnone || s.readonly);
                        if !callee_ro {
                            let callee_fn = module.defined_func(callee_fid);
                            let callee_summary = effects.and_then(|e| e.get(&callee_fid));
                            let ops = func.inst_raw_operands(&inst);
                            for (ai, &a_raw) in ops.iter().enumerate() {
                                let av = ValueId::new(a_raw);
                                if func.value_type(av) != Some(TypeId::PTR) {
                                    continue;
                                }
                                let arg_is_ro_in_callee = callee_fn
                                    .is_some_and(|cf| param_is_readonly(cf, ai))
                                    || callee_summary.is_some_and(|s| {
                                        s.param_write_end.get(ai) == Some(&Some(0))
                                    });
                                if arg_is_ro_in_callee
                                    || ptr_is_derived_from(av, to_ptr)
                                    || ptr_is_safe_local_slot(av)
                                    || ptr_is_distinct_noalias_param(av)
                                {
                                    continue;
                                }
                                lp_writes_safe = false;
                                break;
                            }
                            if !lp_writes_safe {
                                break;
                            }
                        }
                    }
                    Opcode::IndirectCall | Opcode::Invoke | Opcode::InlineAsm | Opcode::TailCall => {
                        lp_writes_safe = false;
                        break;
                    }
                    _ => {
                        if !matches!(
                            inst.op,
                            Opcode::Phi
                                | Opcode::Jump
                                | Opcode::Branch
                                | Opcode::Switch
                                | Opcode::LifetimeStart
                                | Opcode::LifetimeEnd
                        ) && !matches!(
                            classify_inst_effect(func, &inst, effects),
                            EffectKind::Pure | EffectKind::ReadOnly
                        ) {
                            lp_writes_safe = false;
                            break;
                        }
                    }
                }
            }
            if !lp_writes_safe {
                break;
            }
        }
        if !lp_writes_safe {
            continue;
        }

        // Collect all mutually-exclusive hot `ElemMap` arms inside `L_P` writing `to_ptr` with
        // length `half_len`, whose `exit_bb` jumps directly to a pure-jump latch of `L_P`!
        let mut hot_arms: Vec<(ElemMapPlan, BlockId)> = Vec::new();
        let mut seen_arm_exits: FxHashSet<BlockId> = FxHashSet::default();
        for inner_lp in &loops.loops {
            if !inner_lp.children.is_empty() || !lp_set.contains(&inner_lp.header) {
                continue;
            }
            let Some(m) = analyze_elem_map_or_prevec(func, cfg_info, inner_lp, cold_tiers, cfg)
            else {
                continue;
            };
            if m.elem_bytes != 2
                || m.dst_base != to_ptr
                || !const_int_of(func, m.base.iv_start).is_some_and(|(c, _)| c == 0)
                || !same_readonly_val(func, m.base.iv_end, half_len)
            {
                continue;
            }
            let exit_bb = m.base.exit_bb;
            if !lp_set.contains(&exit_bb) || !seen_arm_exits.insert(exit_bb) {
                continue;
            }
            // `exit_bb` must contain ONLY a `Jump(target_latch)` (no side effects!) and all preds
            // of `exit_bb` must belong exclusively to this `ElemMap` arm!
            let mut arm_blocks: FxHashSet<BlockId> = m.base.chain.iter().copied().collect();
            for &pb in &m.prevec_blocks {
                arm_blocks.insert(pb);
            }
            if cfg_info.preds(exit_bb).iter().any(|p| !arm_blocks.contains(p)) {
                continue;
            }
            let exit_insts: Vec<InstId> = func.block_insts(exit_bb).collect();
            if exit_insts.len() != 1 || func.insts[exit_insts[0].index()].op != Opcode::Jump {
                continue;
            }
            let latch_bb = BlockId::new(func.inst_raw_operands(&func.insts[exit_insts[0].index()])[0]);
            if !lp.latches.contains(&latch_bb) {
                continue;
            }
            // Verify `latch_bb` is a pure jump to `lp_hdr` (no side effects skipped by bypassing it!).
            let latch_insts: Vec<InstId> = func.block_insts(latch_bb).collect();
            if latch_insts.len() != 1
                || func.insts[latch_insts[0].index()].op != Opcode::Jump
                || BlockId::new(func.inst_raw_operands(&func.insts[latch_insts[0].index()])[0])
                    != lp_hdr
            {
                continue;
            }
            hot_arms.push((m, latch_bb));
        }
        if hot_arms.is_empty() || hot_arms.len() > 4 {
            continue;
        }
        if multi_arm_only {
            let hot_arm_exits: FxHashSet<BlockId> =
                hot_arms.iter().map(|(m, _)| m.base.exit_bb).collect();
            let has_fallback_arm = lp
                .latches
                .iter()
                .any(|&lbb| cfg_info.preds(lbb).iter().any(|p| !hot_arm_exits.contains(p)));
            if hot_arms.len() < 2 && !has_fallback_arm {
                continue;
            }
        }
        // Ensure every latch of `lp` terminates in unconditional `Jump(lp_hdr)` (so redirecting
        // latches to `fallback_cons_bb` is exact and clean).
        if lp.latches.iter().any(|&lbb| {
            let lt = func.blocks[lbb.index()].last_inst;
            !lt.is_valid()
                || func.insts[lt.index()].op != Opcode::Jump
                || BlockId::new(func.inst_raw_operands(&func.insts[lt.index()])[0]) != lp_hdr
        }) {
            continue;
        }

        let proven_dst_len_fields = lp_proven_dst_len_fields(
            func,
            dom,
            &lp.blocks,
            &lp.latches,
            dst_root,
            view_iv,
            half_len,
        );

        found_cand = Some(ProdLoopCandidate {
            lp_hdr,
            lp_ph,
            lp_latches: lp.latches.clone(),
            view_iv,
            to_ptr,
            to_def_bb,
            dst_root,
            dst_base_idx,
            dyn_cond,
            const_swapped,
            hot_arms,
            lp_to_ca_cold_checks: lp_to_ca_checks,
            proven_dst_len_fields,
        });
        break;
    }

    let Some(mut cand) = found_cand else {
        return false;
    };

    // 3. Partition `ca_live_in` into invariant values (hoisted to `cand.lp_ph`) and
    //    `ca.bases[j]`-derived values (`base_dep_slice`, recomputed per splice from `(to_ptr, w_view)`!).
    let escapes = compute_escape_map(func, None);
    let ca_blocks: Vec<BlockId> = ca.all_blocks.iter().copied().collect();
    let ca_defs: FxHashSet<ValueId> = ca_blocks
        .iter()
        .flat_map(|&b| func.block_insts(b))
        .filter_map(|iid| {
            let r = func.insts[iid.index()].result;
            r.is_valid().then_some(r)
        })
        .collect();
    let ca_base_set: FxHashSet<ValueId> = ca.bases.iter().copied().collect();
    let mut ca_live_in: Vec<ValueId> = Vec::new();
    for &b in &ca_blocks {
        for iid in func.block_insts(b) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |u| {
                if !ca_defs.contains(&u) && !ca_base_set.contains(&u) && !ca_live_in.contains(&u) {
                    ca_live_in.push(u);
                }
            });
        }
    }

    let hoist_bb = cand.lp_ph;
    let mut base_dep_memo: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut base_dep_slice: Vec<InstId> = Vec::new();
    let mut base_dep_seen: FxHashSet<InstId> = FxHashSet::default();
    let mut need_vals: Vec<ValueId> = Vec::new();
    for j in 0..ca.bases.len() {
        if j != cand.dst_base_idx {
            need_vals.push(ca.bases[j]);
            need_vals.push(cb.bases[j]);
        }
    }
    if let Some((cbit, _)) = cand.dyn_cond {
        need_vals.push(cbit);
    }
    need_vals.push(ca.chunks_val);
    for os in &ca.outer_sums {
        need_vals.push(os.init_val);
    }
    for &v in &ca_live_in {
        let mut visiting: FxHashSet<ValueId> = FxHashSet::default();
        let Some(is_dep) = collect_base_dependent_slice(
            func,
            &val_def_bb,
            &ca.all_blocks,
            &ca_base_set,
            v,
            &mut base_dep_memo,
            &mut visiting,
            &mut base_dep_slice,
            &mut base_dep_seen,
            0,
        ) else {
            return false;
        };
        if !is_dep && !need_vals.contains(&v) {
            need_vals.push(v);
        }
    }
    for &dep_iid in &base_dep_slice {
        let inst = func.insts[dep_iid.index()];
        for_each_inst_value_use(func, &inst, |u| {
            if !ca_base_set.contains(&u)
                && !base_dep_memo.get(&u).copied().unwrap_or(false)
                && !need_vals.contains(&u)
            {
                need_vals.push(u);
            }
        });
    }

    // Hoist ONLY readonly-safe values to `hoist_bb = cand.lp_ph`!
    let mut to_hoist: Vec<InstId> = Vec::new();
    let mut hoist_seen: FxHashSet<InstId> = FxHashSet::default();
    for &v in &need_vals {
        if v == ca.bases[cand.dst_base_idx] {
            continue;
        }
        if !collect_hoist_slice_checked(
            func,
            dom,
            &escapes,
            &val_def_bb,
            hoist_bb,
            false,
            cand.dst_root,
            true,
            v,
            &mut hoist_seen,
            &mut to_hoist,
            0,
        ) {
            return false;
        }
    }

    let ca_preheader = ca.preheader;
    let ca_outer_hdr = ca.outer_hdr;
    let ca_final_exit_bb = ca.final_exit_bb;
    let cb_final_exit_bb = cb.final_exit_bb;
    let ca_bases = ca.bases.clone();
    let cb_bases = cb.bases.clone();
    let ca_outer_sums = ca.outer_sums.clone();
    let cb_outer_sums = cb.outer_sums.clone();
    let ca_all_blocks: Vec<BlockId> = ca.all_blocks.iter().copied().collect();
    let ca_all_set = ca.all_blocks.clone();
    let ca_final_exit_pred = ca.final_exit_pred;
    let ca_skip_rem_pred = ca.skip_rem_pred;
    let ca_extra_exit_preds = ca.extra_exit_preds.clone();
    let ca_ph_term = func.blocks[ca_preheader.index()].last_inst;
    if !ca_ph_term.is_valid()
        || func.insts[ca_ph_term.index()].op != Opcode::Jump
        || BlockId::new(func.inst_raw_operands(&func.insts[ca_ph_term.index()])[0]) != ca_outer_hdr
    {
        return false;
    }

    // Snapshot before mutating so we can abort cleanly on any failure!
    let func_snap = func.clone();
    let mut hoist_bb = hoist_bb;
    let mut deferred_mid_checks: Vec<(ValueId, bool, BlockId, BlockId)> = Vec::new();
    if !cand.lp_to_ca_cold_checks.is_empty() || !mid_cold_checks.is_empty() {
        let mut scache = FunctionAnalysisCache::new();
        let (_, sdom, _, _) = scache.cfg_dom_loops_cold_tiers(&func_snap, None);
        let Some((cont_bb, deferred)) = hoist_readonly_consumer_bounds_guards(
            func,
            &func_snap,
            sdom,
            &escapes,
            &val_def_bb,
            fast_bb,
            slow_bb_opt,
            cand.dst_root,
            &cand.lp_to_ca_cold_checks,
            &mid_cold_checks,
            (!cand.proven_dst_len_fields.is_empty()).then_some(&cand.proven_dst_len_fields),
        ) else {
            *func = func_snap;
            return false;
        };
        deferred_mid_checks = deferred;
        if hoist_bb == fast_bb {
            hoist_bb = cont_bb;
        }
        if cand.lp_ph == fast_bb {
            cand.lp_ph = cont_bb;
        }
    }

    // 4. Clone hoisted setup instructions right before `hoist_bb`'s terminator and emit `w_for_0`, `w_for_1`.
    let hoist_term = func.blocks[hoist_bb.index()].last_inst;
    if !hoist_term.is_valid() {
        *func = func_snap;
        return false;
    }
    let mut hoist_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let empty_bmap = FxHashMap::default();
    let empty_smap = FxHashMap::default();
    for &iid in &to_hoist {
        if clone_inst_cross_fn(
            func,
            &func_snap,
            hoist_bb,
            Some(hoist_term),
            iid,
            &mut hoist_vmap,
            &empty_bmap,
            &empty_smap,
        )
        .is_none()
        {
            *func = func_snap;
            return false;
        }
    }
    let map_h = |v: ValueId| hoist_vmap.get(&v).copied().unwrap_or(v);
    let mut w_for_0: FxHashMap<usize, ValueId> = FxHashMap::default();
    let mut w_for_1: FxHashMap<usize, ValueId> = FxHashMap::default();
    let is_zero_v = cand.dyn_cond.map(|(cbit, invert)| {
        let cb_h = map_h(cbit);
        if invert {
            let inst_id = InstId::from_usize(func.insts.len());
            let val = func.alloc_value(inst_id.raw(), TypeId::I1, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&[cb_h.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Not,
                    flags: InstFlags::NONE,
                    result: val,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
            val
        } else {
            cb_h
        }
    });
    for j in 0..ca_bases.len() {
        if j == cand.dst_base_idx {
            continue;
        }
        let wa = map_h(ca_bases[j]);
        let wb = map_h(cb_bases[j]);
        if let Some(iz) = is_zero_v {
            let id0 = InstId::from_usize(func.insts.len());
            let v0 = func.alloc_value(id0.raw(), TypeId::PTR, ValueFlags::NONE);
            let (os0, ol0) = func.push_operands(&[iz.raw(), wa.raw(), wb.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: v0,
                    ops_start: os0,
                    ops_len: ol0,
                    aux: 0,
                },
            );
            let id1 = InstId::from_usize(func.insts.len());
            let v1 = func.alloc_value(id1.raw(), TypeId::PTR, ValueFlags::NONE);
            let (os1, ol1) = func.push_operands(&[iz.raw(), wb.raw(), wa.raw()]);
            func.insert_inst_before(
                hoist_term,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: v1,
                    ops_start: os1,
                    ops_len: ol1,
                    aux: 0,
                },
            );
            w_for_0.insert(j, v0);
            w_for_1.insert(j, v1);
        } else if cand.const_swapped {
            w_for_0.insert(j, wb);
            w_for_1.insert(j, wa);
        } else {
            w_for_0.insert(j, wa);
            w_for_1.insert(j, wb);
        }
    }

    // 5. Emit per-view weight pointers `w_view[j] = Select(view_iv == 0, w_for_0[j], w_for_1[j])`
    //    right before `cand.to_def_bb`'s terminator (dominating ALL hot arms and fallback latches!).
    let to_term = func.blocks[cand.to_def_bb.index()].last_inst;
    if !to_term.is_valid() {
        *func = func_snap;
        return false;
    }
    let c0_i64 = {
        let id = InstId::from_usize(func.insts.len());
        let v = func.alloc_value(id.raw(), TypeId::I64, ValueFlags::CONST);
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(wz_ir::ConstData::Int(0));
        func.insert_inst_before(
            to_term,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: v,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            },
        );
        v
    };
    let view_is_0 = {
        let id = InstId::from_usize(func.insts.len());
        let v = func.alloc_value(id.raw(), TypeId::I1, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[cand.view_iv.raw(), c0_i64.raw()]);
        func.insert_inst_before(
            to_term,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: v,
                ops_start: os,
                ops_len: ol,
                aux: ICmpPred::Eq as u16,
            },
        );
        v
    };
    let mut w_view: FxHashMap<usize, ValueId> = FxHashMap::default();
    for j in 0..ca_bases.len() {
        if j == cand.dst_base_idx {
            continue;
        }
        let id = InstId::from_usize(func.insts.len());
        let v = func.alloc_value(id.raw(), TypeId::PTR, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[view_is_0.raw(), w_for_0[&j].raw(), w_for_1[&j].raw()]);
        func.insert_inst_before(
            to_term,
            Inst {
                op: Opcode::Select,
                flags: InstFlags::NONE,
                result: v,
                ops_start: os,
                ops_len: ol,
                aux: 0,
            },
        );
        w_view.insert(j, v);
    }

    // 6. Snapshot existing `L_P.header` PHIs (their per-latch backedge values), create
    //    `fallback_cons_bb` and `latch_merge_bb`, and thread `C`'s `i64` sum(s) as header PHIs!
    let orig_hdr_phis: Vec<(InstId, TypeId, Vec<(BlockId, ValueId)>)> = func
        .block_insts(cand.lp_hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .filter_map(|pid| {
            let ty = func.value_type(func.insts[pid.index()].result)?;
            let incs = func.phi_incomings(&func.insts[pid.index()]);
            Some((pid, ty, incs))
        })
        .collect();

    let fallback_cons_bb = func.create_block();
    let latch_merge_bb = func.create_block();

    let init_sums: Vec<ValueId> = ca_outer_sums.iter().map(|s| map_h(s.init_val)).collect();
    let mut hdr_sum_pids: Vec<InstId> = Vec::with_capacity(init_sums.len());
    let mut hdr_sum_vals: Vec<ValueId> = Vec::with_capacity(init_sums.len());
    for &isum in &init_sums {
        let (pid, sv) = insert_phi_at_top(func, cand.lp_hdr, TypeId::I64, &[(cand.lp_ph, isum)]);
        hdr_sum_pids.push(pid);
        hdr_sum_vals.push(sv);
    }

    // Redirect ALL original latches of `L_P` to `fallback_cons_bb` and merge any existing
    // `L_P.header` PHI backedge values at `fallback_cons_bb`.
    for &lbb in &cand.lp_latches {
        replace_terminator_target(func, lbb, cand.lp_hdr, fallback_cons_bb);
    }
    let mut fb_hdr_phi_vals: Vec<ValueId> = Vec::with_capacity(orig_hdr_phis.len());
    for &(_, ty, ref incs) in &orig_hdr_phis {
        let fb_incs: Vec<(BlockId, ValueId)> = cand
            .lp_latches
            .iter()
            .filter_map(|&lbb| {
                incs.iter()
                    .find(|&&(p, _)| p == lbb)
                    .map(|&(_, v)| (lbb, v))
            })
            .collect();
        if fb_incs.len() != cand.lp_latches.len() {
            *func = func_snap;
            return false;
        }
        let all_same = fb_incs.iter().all(|&(_, v)| v == fb_incs[0].1);
        if all_same {
            fb_hdr_phi_vals.push(fb_incs[0].1);
        } else {
            let (_, pv) = append_phi(func, fallback_cons_bb, ty, &fb_incs);
            fb_hdr_phi_vals.push(pv);
        }
    }

    // Splice ONE shared standalone clone of `C_A` at `fallback_cons_bb` -> `fb_post_bb` -> `latch_merge_bb`.
    let Some((fb_sums, fb_post_bb)) = splice_chunked_clone_at_exit(
        func,
        &func_snap,
        fallback_cons_bb,
        false,
        &ca_all_blocks,
        &ca_all_set,
        ca_preheader,
        ca_outer_hdr,
        ca_final_exit_bb,
        ca_final_exit_pred,
        ca_skip_rem_pred,
        &ca_extra_exit_preds,
        &ca_bases,
        cand.dst_base_idx,
        &ca_outer_sums,
        &hoist_vmap,
        &base_dep_slice,
        cand.to_ptr,
        &w_view,
        &hdr_sum_vals,
    ) else {
        *func = func_snap;
        return false;
    };
    append_void_inst(
        func,
        fb_post_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[latch_merge_bb.raw()],
        0,
    );

    // 7. Splice a fresh clone of `C_A` directly at EACH hot `ElemMap` arm's `exit_bb` -> `arm_post_bb` -> `latch_merge_bb`!
    let mut merge_sum_incs: Vec<Vec<(BlockId, ValueId)>> = (0..init_sums.len())
        .map(|si| vec![(fb_post_bb, fb_sums[si])])
        .collect();
    let mut merge_hdr_incs: Vec<Vec<(BlockId, ValueId)>> = (0..orig_hdr_phis.len())
        .map(|pi| vec![(fb_post_bb, fb_hdr_phi_vals[pi])])
        .collect();

    for (arm, orig_latch_bb) in &cand.hot_arms {
        let arm_exit_bb = arm.base.exit_bb;
        // Remove `arm_exit_bb`'s old `Jump(orig_latch_bb)` so `splice_chunked_clone_at_exit`
        // appends `base_dep_slice` + `Jump(cloned_C_hdr)` directly inside `arm_exit_bb`!
        let old_term = func.blocks[arm_exit_bb.index()].last_inst;
        unlink_inst_clean(func, old_term);

        let Some((arm_sums, arm_post_bb)) = splice_chunked_clone_at_exit(
            func,
            &func_snap,
            arm_exit_bb,
            false,
            &ca_all_blocks,
            &ca_all_set,
            ca_preheader,
            ca_outer_hdr,
            ca_final_exit_bb,
            ca_final_exit_pred,
            ca_skip_rem_pred,
            &ca_extra_exit_preds,
            &ca_bases,
            cand.dst_base_idx,
            &ca_outer_sums,
            &hoist_vmap,
            &base_dep_slice,
            cand.to_ptr,
            &w_view,
            &hdr_sum_vals,
        ) else {
            *func = func_snap;
            return false;
        };
        append_void_inst(
            func,
            arm_post_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[latch_merge_bb.raw()],
            0,
        );
        for si in 0..init_sums.len() {
            merge_sum_incs[si].push((arm_post_bb, arm_sums[si]));
        }
        for (pi, &(_, _, ref incs)) in orig_hdr_phis.iter().enumerate() {
            let Some(&(_, v_for_latch)) = incs.iter().find(|&&(p, _)| p == *orig_latch_bb) else {
                *func = func_snap;
                return false;
            };
            merge_hdr_incs[pi].push((arm_post_bb, v_for_latch));
        }
    }

    // 8. Build `latch_merge_bb` PHIs and connect single unified backedge `latch_merge_bb -> cand.lp_hdr`!
    for si in 0..init_sums.len() {
        let (_, msum) = append_phi(func, latch_merge_bb, TypeId::I64, &merge_sum_incs[si]);
        add_phi_incoming(func, hdr_sum_pids[si], latch_merge_bb, msum);
    }
    for (pi, &(orig_pid, ty, ref orig_incs)) in orig_hdr_phis.iter().enumerate() {
        let (_, mval) = append_phi(func, latch_merge_bb, ty, &merge_hdr_incs[pi]);
        // Rebuild `orig_pid`'s incomings to keep ONLY `cand.lp_ph` and `latch_merge_bb`!
        let Some(&(_, ph_v)) = orig_incs.iter().find(|&&(p, _)| p == cand.lp_ph) else {
            *func = func_snap;
            return false;
        };
        let raw = [cand.lp_ph.raw(), ph_v.raw(), latch_merge_bb.raw(), mval.raw()];
        let (ops_start, ops_len) = func.push_operands(&raw);
        let p_inst = &mut func.insts[orig_pid.index()];
        p_inst.ops_start = ops_start;
        p_inst.ops_len = ops_len;
    }
    append_void_inst(
        func,
        latch_merge_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[cand.lp_hdr.raw()],
        0,
    );

    // 9. Bypass original `C_A -> C_B` straight into `cb_final_exit_bb` (re-emitting any
    //    non-readonly `deferred_mid_checks` right at `ca_preheader` so ZERO cold checks are
    //    ever dropped!), replacing `C_B`'s final sums with `hdr_sum_vals`!
    if deferred_mid_checks.is_empty() {
        replace_terminator_target(func, ca_preheader, ca_outer_hdr, cb_final_exit_bb);
    } else {
        let mut scache = FunctionAnalysisCache::new();
        let (_, sdom, _, _) = scache.cfg_dom_loops_cold_tiers(&func_snap, None);
        if !emit_deferred_mid_checks_at_ca_preheader(
            func,
            &func_snap,
            sdom,
            &val_def_bb,
            &ca_all_set,
            ca_preheader,
            cb_final_exit_bb,
            &deferred_mid_checks,
        ) {
            *func = func_snap;
            return false;
        }
    }
    let cb_exit_phis: Vec<InstId> = func
        .block_insts(cb_final_exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for (si, os_b) in cb_outer_sums.iter().enumerate() {
        replace_all_uses_with(func, os_b.final_exit_val, hdr_sum_vals[si]);
    }
    for pid in cb_exit_phis {
        let res = func.insts[pid.index()].result;
        if cb_outer_sums.iter().any(|s| s.final_exit_val == res) {
            unlink_inst_clean(func, pid);
        }
    }

    func.recompute_cfg();
    true
}

// =========================================================================
// Stage 3E: Sync-Loop Helper Synthesis (`{S}_{C}.__wz_sync_fused`)
// =========================================================================

/// Describes a value derived from a base `ctx` pointer (`PtrOffset(ctx, off)`,
/// `Load(PtrOffset(ctx, off))`, or `PtrOffset(Load(PtrOffset(ctx, off1)), off2)` such as
/// `Arc<T>` deref `*(ctx + 608) + 16`), used to deduplicate shared `net`/`board` parameters
/// between `sync_wrapper`'s call to `P` and `caller`'s call to `C`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CtxFieldExpr {
    Offset(i64),
    LoadOffset(i64),
    LoadThenOffset(i64, i64),
}

fn match_ctx_field_expr(func: &Function, val: ValueId, ctx: ValueId) -> Option<CtxFieldExpr> {
    let (base, post_off) = decompose_ptr_const_offset(func, val);
    if base == ctx {
        return Some(CtxFieldExpr::Offset(post_off));
    }
    let meta = func.value_meta(base)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op == Opcode::Load {
        let addr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
        let (lroot, loff) = decompose_ptr_const_offset(func, addr);
        if lroot == ctx {
            return if post_off == 0 {
                Some(CtxFieldExpr::LoadOffset(loff))
            } else {
                Some(CtxFieldExpr::LoadThenOffset(loff, post_off))
            };
        }
    }
    None
}

fn build_sync_inner_direct_spec(
    module: &Module,
    caller_id: FuncId,
    sinfo: &SyncWrapperInfo,
    pinfo: &ProducerInfo,
    cinfo: &ConsumerInfo,
    sp: &SyncPair,
) -> Option<(DirectPair, Vec<Option<CtxFieldExpr>>)> {
    let cons_fn = module.defined_func(sp.cons_fid)?;
    let sync_fn = module.defined_func(sp.sync_fid)?;
    let caller_fn = module.defined_func(caller_id)?;
    let mut c_arg_to_p_param: Vec<Option<usize>> = vec![None; cons_fn.sig.params.len()];
    let mut ctx_field_arg_mapping: Vec<Option<CtxFieldExpr>> = vec![None; cons_fn.sig.params.len()];
    // Map `C`'s consumed buffer param directly to `P`'s destination buffer param!
    c_arg_to_p_param[sp.c_src_param_idx] = Some(pinfo.dst.param_idx);

    // Deduplicate any other `C` argument that loads/offsets the exact same `ctx` field as a `P` arg
    // (e.g. `net = *(ctx + 608) + 16` passed to both `Network::update` and `Network::score`!).
    let sync_ctx = sync_fn.params[sinfo.ctx_param_idx];
    let p_call_args: Vec<ValueId> = sync_fn
        .inst_raw_operands(&sync_fn.insts[sinfo.call_p_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let s_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_s_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let caller_ctx = *s_call_args.get(sinfo.ctx_param_idx)?;
    for (ci, &carg) in c_call_args.iter().enumerate() {
        if ci == sp.c_src_param_idx {
            continue;
        }
        let c_expr = match_ctx_field_expr(caller_fn, carg, caller_ctx);
        ctx_field_arg_mapping[ci] = c_expr;
        let Some(c_expr) = c_expr else {
            continue;
        };
        for (pi, &parg) in p_call_args.iter().enumerate() {
            if pi == pinfo.dst.param_idx {
                continue;
            }
            if sync_fn.value_type(parg) == caller_fn.value_type(carg)
                && match_ctx_field_expr(sync_fn, parg, sync_ctx) == Some(c_expr)
            {
                c_arg_to_p_param[ci] = Some(pi);
                break;
            }
        }
    }

    let _ = cinfo;
    let dp = DirectPair {
        prod_fid: sinfo.prod_fid,
        cons_fid: sp.cons_fid,
        call_p_bb: sinfo.call_p_bb,
        call_p_iid: sinfo.call_p_iid,
        call_c_bb: sp.call_c_bb,
        call_c_iid: sp.call_c_iid,
        intervening_blocks: Vec::new(),
        c_arg_to_p_param,
        c_src_param_idx: sp.c_src_param_idx,
    };
    Some((dp, ctx_field_arg_mapping))
}

/// Verifies that every `Store` (or other write) in `S`'s post-call bookkeeping (`ready[p] = true`,
/// etc.) writes to a pointer provably `NoAlias` with ALL of `C`'s arguments passed by `caller`
/// so executing `inner_fused(P; C)` before post-call bookkeeping on `last_bb` is 100% observationally
/// equivalent!
fn verify_sync_post_call_noalias_with_consumer(
    module: &Module,
    sync_fn: &Function,
    caller_fn: &Function,
    cons_fn: &Function,
    sinfo: &SyncWrapperInfo,
    sp: &SyncPair,
    ctx_field_arg_mapping: &[Option<CtxFieldExpr>],
) -> bool {
    let loop_set: FxHashSet<BlockId> = sinfo.loop_blocks.iter().copied().collect();
    let sync_ctx = sync_fn.params[sinfo.ctx_param_idx];

    let s_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_s_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let Some(&caller_ctx) = s_call_args.get(sinfo.ctx_param_idx) else {
        return false;
    };
    let caller_escapes = compute_escape_map(caller_fn, None);

    // Classify EVERY non-`dst` pointer argument passed by `caller` to `C`:
    // Must be one of:
    //   (a) a known `ctx` field expression (`match_ctx_field_expr`),
    //   (b) a `caller` parameter with `NO_ALIAS` distinct from `caller_ctx`, or
    //   (c) a `NoEscape` local slot of `caller` or an `AddrOfGlobal`.
    // Reject if ANY `caller` pointer arg to `C` is an unknown/dynamic `ctx`-derived pointer
    // that could alias `*(ctx + off)`!
    let mut c_takes_ctx_direct = false;
    let mut c_has_writable_global_arg = false;
    let mut c_loaded_ctx_offs: FxHashSet<i64> = FxHashSet::default();
    let mut c_distinct_noalias_params: FxHashSet<ValueId> = FxHashSet::default();
    let mut all_c_ptr_args_proven_disjoint = true;
    for (ci, &ty) in cons_fn.sig.params.iter().enumerate() {
        if ci == sp.c_src_param_idx || ty != TypeId::PTR {
            continue;
        }
        let Some(&carg) = c_call_args.get(ci) else {
            all_c_ptr_args_proven_disjoint = false;
            continue;
        };
        if let Some(expr) = ctx_field_arg_mapping.get(ci).copied().flatten() {
            match expr {
                CtxFieldExpr::Offset(_) => c_takes_ctx_direct = true,
                CtxFieldExpr::LoadOffset(off) | CtxFieldExpr::LoadThenOffset(off, _) => {
                    c_loaded_ctx_offs.insert(off);
                }
            }
            continue;
        }
        let (croot, _) = decompose_ptr_const_offset(caller_fn, carg);
        if caller_fn.params.contains(&croot)
            && croot != caller_ctx
            && caller_fn
                .value_meta(croot)
                .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS))
        {
            c_distinct_noalias_params.insert(croot);
            continue;
        }
        let is_noescape_slot_or_global = caller_fn.value_meta(croot).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM) && {
                let ci_inst = caller_fn.insts[m.def as usize];
                match ci_inst.op {
                    Opcode::AddrOfGlobal => {
                        let is_writable = ci_inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                            || caller_fn
                                .inst_raw_operands(&ci_inst)
                                .first()
                                .and_then(|&raw_id| {
                                    module.data_objects.get(DataId::new(raw_id).index())
                                })
                                .is_none_or(|d| d.writable);
                        if is_writable {
                            c_has_writable_global_arg = true;
                        }
                        true
                    }
                    Opcode::AddrOfSlot => caller_fn
                        .inst_raw_operands(&ci_inst)
                        .first()
                        .and_then(|&s| caller_escapes.get(SlotId::new(s).index()))
                        .is_some_and(|&ek| ek == EscapeKind::NoEscape),
                    _ => false,
                }
            }
        });
        if is_noescape_slot_or_global {
            continue;
        }
        all_c_ptr_args_proven_disjoint = false;
    }

    let mut cur = sinfo.call_p_bb;
    let mut skip_until_after_call = true;
    for _ in 0..8 {
        let mut saw_call = !skip_until_after_call;
        for iid in sync_fn.block_insts(cur) {
            if !saw_call {
                if iid == sinfo.call_p_iid {
                    saw_call = true;
                }
                continue;
            }
            let inst = sync_fn.insts[iid.index()];
            match inst.op {
                Opcode::Store | Opcode::Memcpy | Opcode::Memset => {
                    if !all_c_ptr_args_proven_disjoint {
                        return false;
                    }
                    let dst_ptr = ValueId::new(sync_fn.inst_raw_operands(&inst)[0]);
                    let Some(acc) = trace_ptr_to_param(sync_fn, dst_ptr) else {
                        return false;
                    };
                    if acc.param_idx != sinfo.ctx_param_idx {
                        // Store to a non-`ctx` param of `S`: require both `NO_ALIAS` in `S` AND
                        // in `caller` that the passed arg is a `NO_ALIAS` caller param distinct
                        // from `caller_ctx` and every `C` pointer argument!
                        let Some(&s_caller_arg) = s_call_args.get(acc.param_idx) else {
                            return false;
                        };
                        let (sroot, _) = decompose_ptr_const_offset(caller_fn, s_caller_arg);
                        let sync_param_noalias = sync_fn
                            .value_meta(sync_fn.params[acc.param_idx])
                            .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS));
                        let caller_param_distinct_noalias = caller_fn.params.contains(&sroot)
                            && sroot != caller_ctx
                            && !c_distinct_noalias_params.contains(&sroot)
                            && caller_fn
                                .value_meta(sroot)
                                .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS));
                        if !sync_param_noalias || !caller_param_distinct_noalias {
                            return false;
                        }
                        continue;
                    }
                    let ctx_noalias = sync_fn
                        .value_meta(sync_ctx)
                        .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS));
                    // Store to `ctx` or a heap buffer loaded from `ctx + store_off`:
                    match acc.field_off {
                        Some(store_off) => {
                            // E.g. `ready[p] = true` where `ready.ptr = *(ctx + 296)`:
                            // Must be a DIFFERENT `ctx` field than `arr.ptr` AND every `ctx`
                            // field passed to `C`, `C` must NOT receive `ctx` directly, and ALL
                            // other `C` pointer args were proven disjoint in `caller` above!
                            // NOTE: `NO_ALIAS` on `ctx` does NOT prevent `*(ctx + store_off)`
                            // from pointing to a writable global passed to `C`, so unconditionally
                            // reject whenever `c_has_writable_global_arg` is true!
                            if c_takes_ctx_direct
                                || sinfo.arr_ptr_field_off == Some(store_off)
                                || c_loaded_ctx_offs.contains(&store_off)
                                || c_has_writable_global_arg
                            {
                                return false;
                            }
                        }
                        None => {
                            // Direct store to `ctx + off`: reject if `C` receives `ctx` directly,
                            // if `ctx` isn't `NO_ALIAS`, or if `C` reads a writable global!
                            if c_takes_ctx_direct || !ctx_noalias || c_has_writable_global_arg {
                                return false;
                            }
                        }
                    }
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::InlineAsm => {
                    return false;
                }
                _ => {
                    if !matches!(
                        inst.op,
                        Opcode::Phi
                            | Opcode::Jump
                            | Opcode::Branch
                            | Opcode::LifetimeStart
                            | Opcode::LifetimeEnd
                    ) && !matches!(
                        classify_inst_effect(sync_fn, &inst, None),
                        EffectKind::Pure | EffectKind::ReadOnly
                    ) {
                        return false;
                    }
                }
            }
        }
        skip_until_after_call = false;
        let term = sync_fn.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return false;
        }
        let ti = sync_fn.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(sync_fn.inst_raw_operands(&ti)[0]);
                if nxt == sinfo.loop_hdr || !loop_set.contains(&nxt) {
                    return true;
                }
                cur = nxt;
            }
            Opcode::Branch => {
                let bops = sync_fn.inst_raw_operands(&ti);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                if is_cold_term(sync_fn, bf) {
                    if bt == sinfo.loop_hdr || !loop_set.contains(&bt) {
                        return true;
                    }
                    cur = bt;
                } else if is_cold_term(sync_fn, bt) {
                    if bf == sinfo.loop_hdr || !loop_set.contains(&bf) {
                        return true;
                    }
                    cur = bf;
                } else if bt == sinfo.loop_hdr || bf == sinfo.loop_hdr {
                    return true;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    false
}

/// Synthesizes `{S}_{C}.__wz_sync_fused_{n}(s_params..., c_extra_params...) -> C.returns`:
/// - Clones `S` completely.
/// - Splits `call_p_iid` inside `loop_S` on `is_last = (p == idx)`:
///   - `is_last == false`: executes original `call P(...)` + bookkeeping + continues loop.
///   - `is_last == true`: executes `res = call {P}_{C}.__wz_fused(...)` + cloned post-call bookkeeping
///     (e.g. `ready[p] = true`, verified `NoAlias` with `C`'s reads!) + returns `res` directly!
/// - Replaces every original `Return` of `S` (the `known == ply` / 0-iteration / alternate-arm paths)
///   with a fallback call `res = call C(..., &arr[idx], ...)` + `ret res`!
#[allow(clippy::too_many_arguments)]
fn synthesize_sync_fused_helper(
    module: &mut Module,
    sp: &SyncPair,
    sinfo: &SyncWrapperInfo,
    _cinfo: &ConsumerInfo,
    inner_fused_fid: FuncId,
    inner_dp: &DirectPair,
    cfg: &OptPipelineConfig,
    helper_idx: usize,
) -> Option<FuncId> {
    let sync_fn = module.defined_func(sp.sync_fid)?.clone();
    let cons_fn = module.defined_func(sp.cons_fid)?.clone();
    let inner_fused_sig = module.defined_func(inner_fused_fid)?.sig.clone();

    // Collect `C`'s non-dst extra parameter indices (passed from caller into `{S}_{C}.__wz_sync_fused`).
    let mut c_extra_indices: Vec<usize> = Vec::new();
    for ci in 0..cons_fn.sig.params.len() {
        if ci != sp.c_src_param_idx {
            c_extra_indices.push(ci);
        }
    }

    // Build signature: `(s_params..., c_extra_params...) -> cons_fn.sig.returns`.
    let mut param_tys = sync_fn.sig.params.clone();
    let mut param_attrs = sync_fn.sig.param_attrs.clone();
    param_attrs.resize(param_tys.len(), ParamAttrs::default());
    let mut c_extra_to_helper_param: FxHashMap<usize, usize> = FxHashMap::default();
    for &ci in &c_extra_indices {
        let hi = param_tys.len();
        param_tys.push(cons_fn.sig.params[ci]);
        param_attrs.push(
            cons_fn
                .sig
                .param_attrs
                .get(ci)
                .copied()
                .unwrap_or_default(),
        );
        c_extra_to_helper_param.insert(ci, hi);
    }

    let mut sig = Signature {
        params: param_tys,
        returns: cons_fn.sig.returns.clone(),
        calling_conv: cons_fn.sig.calling_conv,
        variadic: false,
        param_attrs,
        ret_attrs: cons_fn.sig.ret_attrs.clone(),
    };
    sig.canonicalize_attrs();
    let mut meta = FunctionMeta::new(module.target.features);
    meta.linkage = Linkage::Internal;
    meta.visibility = Visibility::Hidden;
    meta.address_significant = false;
    meta.no_inline = true;
    meta.opt_level = OptLevel::Aggressive;
    meta.calling_conv = sig.calling_conv;

    let name = format!(
        "{}_{}.__wz_sync_fused_{helper_idx}",
        short_sym(&sync_fn.name),
        short_sym(&cons_fn.name)
    );
    let tentative_fid = FuncId::from_usize(module.func_index.len());
    let mut helper = Function::new(tentative_fid, name, sig, meta);

    // Clone all of `sync_fn` into `helper`.
    let mut smap: FxHashMap<SlotId, SlotId> = FxHashMap::default();
    for (si, slot) in sync_fn.slots.iter().enumerate() {
        smap.insert(SlotId::from_usize(si), helper.create_slot(slot.clone()));
    }
    let mut bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for bi in 0..sync_fn.blocks.len() {
        let ob = BlockId::from_usize(bi);
        let nb = helper.create_block();
        helper.blocks[nb.index()].cold = sync_fn.blocks[bi].cold;
        bmap.insert(ob, nb);
    }
    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (i, &p) in sync_fn.params.iter().enumerate() {
        vmap.insert(p, helper.params[i]);
    }
    let mut pending_phis = Vec::new();
    for bi in 0..sync_fn.blocks.len() {
        let ob = BlockId::from_usize(bi);
        let nb = bmap[&ob];
        for iid in sync_fn.block_insts(ob) {
            let inst = sync_fn.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let ty = sync_fn.value_type(inst.result)?;
            let (new_pid, new_res) = append_phi(&mut helper, nb, ty, &[]);
            vmap.insert(inst.result, new_res);
            pending_phis.push((iid, new_pid));
        }
    }
    let mut cloned_call_p_iid = InstId::INVALID;
    let mut ret_bbs: Vec<(BlockId, InstId)> = Vec::new();
    let sync_cfg = CfgInfo::compute(&sync_fn);
    for &ob in &sync_cfg.rpo {
        let nb = bmap[&ob];
        for iid in sync_fn.block_insts(ob) {
            let inst = sync_fn.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            let new_iid = clone_inst_cross_fn(
                &mut helper,
                &sync_fn,
                nb,
                None,
                iid,
                &mut vmap,
                &bmap,
                &smap,
            )?;
            if iid == sinfo.call_p_iid {
                cloned_call_p_iid = new_iid;
            }
            if inst.op == Opcode::Return {
                ret_bbs.push((nb, new_iid));
            }
        }
    }
    for (src_pid, new_pid) in pending_phis {
        let incs = sync_fn.phi_incomings(&sync_fn.insts[src_pid.index()]);
        for (pred, val) in incs {
            if let Some(&np) = bmap.get(&pred) {
                let nv = vmap.get(&val).copied().unwrap_or(val);
                add_phi_incoming(&mut helper, new_pid, np, nv);
            }
        }
    }
    if !cloned_call_p_iid.is_valid() || !sinfo.inclusive_end {
        return None;
    }

    let cloned_call_bb = bmap[&sinfo.call_p_bb];
    let cloned_p_iv = vmap[&sinfo.p_iv_val];
    let cloned_idx = helper.params[sinfo.idx_param_idx];
    let cloned_ctx = helper.params[sinfo.ctx_param_idx];
    let cloned_p_args: Vec<ValueId> = helper
        .inst_raw_operands(&helper.insts[cloned_call_p_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();

    // 1. Split `cloned_call_bb` RIGHT BEFORE `cloned_call_p_iid` on `is_last = (p_iv == idx)`!
    let non_last_bb = helper.create_block();
    let last_bb = helper.create_block();

    // Move `cloned_call_p_iid` and everything after it in `cloned_call_bb` into `non_last_bb`.
    let mut from_call_on: Vec<InstId> = Vec::new();
    let mut at_call = false;
    for iid in helper.block_insts(cloned_call_bb) {
        if iid == cloned_call_p_iid {
            at_call = true;
        }
        if at_call {
            from_call_on.push(iid);
        }
    }
    for iid in &from_call_on {
        move_inst_to_block_end(&mut helper, *iid, non_last_bb);
    }
    // Fix PHI preds in successors of `non_last_bb` from `cloned_call_bb` -> `non_last_bb`.
    update_split_succ_phi_preds(&mut helper, cloned_call_bb, non_last_bb);

    // Emit `is_last = icmp.eq(p_iv, idx); br is_last, last_bb, non_last_bb` in `cloned_call_bb`.
    let is_last = append_val_inst(
        &mut helper,
        cloned_call_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[cloned_p_iv.raw(), cloned_idx.raw()],
        ICmpPred::Eq as u16,
    );
    append_void_inst(
        &mut helper,
        cloned_call_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[is_last.raw(), last_bb.raw(), non_last_bb.raw()],
        0,
    );

    // 2. Populate `last_bb`:
    //    - Call `res = inner_fused_fid(p_args..., c_extra_args...)`
    //    - Clone post-call bookkeeping instructions from `non_last_bb` (after `cloned_call_p_iid`,
    //      e.g. `ready[p] = true` + any linear non-loop-backedge continuation blocks!)
    //    - Return `res`!
    let mut fused_args = cloned_p_args.clone();
    for (ci, slot) in inner_dp.c_arg_to_p_param.iter().enumerate() {
        if slot.is_none() {
            let hi = c_extra_to_helper_param[&ci];
            fused_args.push(helper.params[hi]);
        }
    }
    let (_, fused_res) = emit_direct_call(
        &mut helper,
        last_bb,
        inner_fused_fid,
        &inner_fused_sig,
        &fused_args,
    );

    // Clone simple post-call bookkeeping (`ready[p] = true`, etc.) from `non_last_bb` (and any
    // linear blocks before the loop latch/header/exit) into `last_bb`!
    let helper_snap = helper.clone();
    let cloned_loop_set: FxHashSet<BlockId> =
        sinfo.loop_blocks.iter().map(|b| bmap[b]).collect();
    let cloned_hdr = bmap[&sinfo.loop_hdr];
    let mut post_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut cur_post_src = non_last_bb;
    let mut cur_post_dst = last_bb;
    let mut first_post = true;
    for _ in 0..8 {
        let insts: Vec<InstId> = helper_snap.block_insts(cur_post_src).collect();
        let mut after_call = !first_post;
        for &iid in &insts {
            if !after_call {
                if iid == cloned_call_p_iid {
                    after_call = true;
                }
                continue;
            }
            let inst = helper_snap.insts[iid.index()];
            if matches!(inst.op, Opcode::Jump | Opcode::Branch) {
                break;
            }
            clone_inst_cross_fn(
                &mut helper,
                &helper_snap,
                cur_post_dst,
                None,
                iid,
                &mut post_vmap,
                &FxHashMap::default(),
                &FxHashMap::default(),
            )?;
        }
        first_post = false;
        let term = helper_snap.blocks[cur_post_src.index()].last_inst;
        if !term.is_valid() {
            break;
        }
        let ti = helper_snap.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(helper_snap.inst_raw_operands(&ti)[0]);
                if nxt == cloned_hdr || !cloned_loop_set.contains(&nxt) {
                    break;
                }
                cur_post_src = nxt;
            }
            Opcode::Branch => {
                let bops = helper_snap.inst_raw_operands(&ti);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                let clone_cold_stub = |helper: &mut Function,
                                       snap: &Function,
                                       cold_src: BlockId,
                                       vmap: &FxHashMap<ValueId, ValueId>|
                 -> Option<BlockId> {
                    let cbb = helper.create_block();
                    helper.blocks[cbb.index()].cold = true;
                    let mut lv = vmap.clone();
                    let empty_b = FxHashMap::default();
                    let empty_s = FxHashMap::default();
                    for ciid in snap.block_insts(cold_src) {
                        if snap.insts[ciid.index()].op == Opcode::Phi {
                            return None;
                        }
                        clone_inst_cross_fn(helper, snap, cbb, None, ciid, &mut lv, &empty_b, &empty_s)?;
                    }
                    Some(cbb)
                };
                if is_cold_term(&helper_snap, bf) {
                    let cond = ValueId::new(bops[0]);
                    let mc = post_vmap.get(&cond).copied().unwrap_or(cond);
                    let nxt_dst = helper.create_block();
                    let cold_dst = clone_cold_stub(&mut helper, &helper_snap, bf, &post_vmap)?;
                    append_void_inst(
                        &mut helper,
                        cur_post_dst,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[mc.raw(), nxt_dst.raw(), cold_dst.raw()],
                        0,
                    );
                    cur_post_dst = nxt_dst;
                    if bt == cloned_hdr || !cloned_loop_set.contains(&bt) {
                        break;
                    }
                    cur_post_src = bt;
                } else if is_cold_term(&helper_snap, bt) {
                    let cond = ValueId::new(bops[0]);
                    let mc = post_vmap.get(&cond).copied().unwrap_or(cond);
                    let nxt_dst = helper.create_block();
                    let cold_dst = clone_cold_stub(&mut helper, &helper_snap, bt, &post_vmap)?;
                    append_void_inst(
                        &mut helper,
                        cur_post_dst,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[mc.raw(), cold_dst.raw(), nxt_dst.raw()],
                        0,
                    );
                    cur_post_dst = nxt_dst;
                    if bf == cloned_hdr || !cloned_loop_set.contains(&bf) {
                        break;
                    }
                    cur_post_src = bf;
                } else {
                    // Loop backedge/exit branch: we are done with the final iteration!
                    break;
                }
            }
            _ => break,
        }
    }
    emit_return_of_call(&mut helper, cur_post_dst, fused_res, &cons_fn.sig);

    // 3. Replace every original `Return` of `S` (the `known == ply` / 0-iteration fallback paths)
    //    with a jump to `fallback_eval_bb` which computes `&arr[idx]` and calls `C` directly!
    if !ret_bbs.is_empty() {
        let fallback_eval_bb = helper.create_block();
        for (rbb, ret_iid) in ret_bbs {
            unlink_inst_clean(&mut helper, ret_iid);
            append_void_inst(
                &mut helper,
                rbb,
                Opcode::Jump,
                InstFlags::NONE,
                &[fallback_eval_bb.raw()],
                0,
            );
        }
        // Compute `&arr[idx]` in `fallback_eval_bb` (matching `sinfo.arr_ptr_field_off` and `arr_elem_stride`).
        let arr_base = if let Some(foff) = sinfo.arr_ptr_field_off {
            let fptr = if foff == 0 {
                cloned_ctx
            } else {
                let c_foff = append_const_int(&mut helper, fallback_eval_bb, TypeId::I64, foff as u128);
                append_val_inst(
                    &mut helper,
                    fallback_eval_bb,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[cloned_ctx.raw(), c_foff.raw()],
                    0,
                )
            };
            append_val_inst(
                &mut helper,
                fallback_eval_bb,
                Opcode::Load,
                InstFlags::NONE,
                TypeId::PTR,
                &[fptr.raw(), 8],
                0,
            )
        } else {
            cloned_ctx
        };
        let byte_off = if sinfo.arr_elem_stride == 1 {
            cloned_idx
        } else {
            let c_st = append_const_int(
                &mut helper,
                fallback_eval_bb,
                TypeId::I64,
                sinfo.arr_elem_stride as u128,
            );
            append_val_inst(
                &mut helper,
                fallback_eval_bb,
                Opcode::Mul,
                InstFlags::NONE,
                TypeId::I64,
                &[cloned_idx.raw(), c_st.raw()],
                0,
            )
        };
        let elem_ptr = append_val_inst(
            &mut helper,
            fallback_eval_bb,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[arr_base.raw(), byte_off.raw()],
            0,
        );
        let mut fb_c_args = Vec::with_capacity(cons_fn.sig.params.len());
        for ci in 0..cons_fn.sig.params.len() {
            if ci == sp.c_src_param_idx {
                fb_c_args.push(elem_ptr);
            } else {
                fb_c_args.push(helper.params[c_extra_to_helper_param[&ci]]);
            }
        }
        let (_, fb_res) = emit_direct_call(
            &mut helper,
            fallback_eval_bb,
            sp.cons_fid,
            &cons_fn.sig,
            &fb_c_args,
        );
        emit_return_of_call(&mut helper, fallback_eval_bb, fb_res, &cons_fn.sig);
    }

    run_local_cleanup(&mut helper, cfg);
    helper.compact_aux_tables();
    helper.recompute_cfg();

    let fn_idx = module.functions.len() as u32;
    let fid = FuncId::from_usize(module.func_index.len());
    helper.id = fid;
    module.functions.push(helper);
    module.func_index.push(FuncEntry::Defined(fn_idx));
    if verify_function(module, fid).is_err() {
        module.functions.pop();
        module.func_index.pop();
        return None;
    }
    Some(fid)
}

// =========================================================================
// Stage 4: Caller Rewriting
// =========================================================================

fn rewrite_caller_direct_pair(
    module: &mut Module,
    caller_id: FuncId,
    dp: &DirectPair,
    pinfo: &ProducerInfo,
    helper_fid: FuncId,
) -> bool {
    let Some(prod_fn) = module.defined_func(dp.prod_fid) else {
        return false;
    };
    let writable_p_params: Vec<usize> = prod_fn
        .sig
        .params
        .iter()
        .enumerate()
        .filter_map(|(pi, &ty)| (ty == TypeId::PTR && !param_is_readonly(prod_fn, pi)).then_some(pi))
        .collect();
    let prod_has_non_cold_call = (0..prod_fn.blocks.len()).any(|bi| {
        let bb = BlockId::from_usize(bi);
        !prod_fn.blocks[bi].cold
            && !is_cold_term(prod_fn, bb)
            && prod_fn
                .block_insts(bb)
                .any(|iid| prod_fn.insts[iid.index()].op == Opcode::Call)
    });
    let dst_has_field_off = pinfo.dst.field_off.is_some();

    let Some(caller_ref) = module.defined_func(caller_id) else {
        return false;
    };
    let p_args: Vec<ValueId> = caller_ref
        .inst_raw_operands(&caller_ref.insts[dp.call_p_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_args: Vec<ValueId> = caller_ref
        .inst_raw_operands(&caller_ref.insts[dp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let writable_args: Vec<ValueId> = writable_p_params
        .iter()
        .filter_map(|&pi| p_args.get(pi).copied())
        .collect();
    let ptr_bytes = module.target.pointer_bytes() as u32;
    if !intervening_loads_safe_across_prod(
        caller_ref,
        ptr_bytes,
        dp.call_p_bb,
        dp.call_p_iid,
        dp.call_c_bb,
        dp.call_c_iid,
        &dp.intervening_blocks,
        &writable_args,
        dst_has_field_off,
        prod_has_non_cold_call,
    ) {
        return false;
    }

    let mut new_args = p_args;
    for (ci, slot) in dp.c_arg_to_p_param.iter().enumerate() {
        if slot.is_none() {
            new_args.push(c_args[ci]);
        }
    }

    let caller_snap = caller_ref.clone();
    let Some(caller) = module.defined_func_mut(caller_id) else {
        return false;
    };
    let call_aux = caller.aux_calls.len() as u16;
    caller.aux_calls.push(CallData {
        target: CallTarget::Direct(helper_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let raw_args: Vec<u32> = new_args.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = caller.push_operands(&raw_args);
    let c_inst = &mut caller.insts[dp.call_c_iid.index()];
    c_inst.ops_start = ops_start;
    c_inst.ops_len = ops_len;
    c_inst.aux = call_aux;

    unlink_inst_clean(caller, dp.call_p_iid);
    caller.compact_aux_tables();
    caller.recompute_cfg();

    if verify_function(module, caller_id).is_err() {
        if let Some(c) = module.defined_func_mut(caller_id) {
            *c = caller_snap;
        }
        return false;
    }
    true
}

/// Checks whether all intervening loads between `call_s` and `call_c` in `caller` are safe to
/// execute BEFORE `call_s` (i.e. `S` does NOT write to any memory read by those loads — Bug 2d!).
fn intervening_loads_safe_across_sync(
    module: &Module,
    caller: &Function,
    sp: &SyncPair,
    sinfo: &SyncWrapperInfo,
    caller_ctx: ValueId,
    s_args: &[ValueId],
) -> bool {
    let Some(sync_fn) = module.defined_func(sp.sync_fid) else {
        return false;
    };
    let ptr_bytes = module.target.pointer_bytes() as u32;
    let sync_ctx = sync_fn.params[sinfo.ctx_param_idx];

    // Collect every byte range `[off, off + size)` directly written inside `sync_fn` on `sync_ctx`
    // (or passed as a non-readonly `PtrOffset(sync_ctx, off)` to a call inside `sync_fn`)!
    // Note: passing `*(sync_ctx + arr_off) + p * stride` (a heap element pointed to by `ctx.arr.ptr`)
    // mutates the heap element, NOT `sync_ctx`'s own struct header `(sync_ctx + arr_off)`!
    let mut written_ctx_ranges: Vec<(i64, i64)> = Vec::new(); // (lo_off, hi_off_excl)
    let mut written_heap_ctx_fields: FxHashSet<i64> = FxHashSet::default();
    let mut writes_unknown = false;

    for bi in 0..sync_fn.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if sync_fn.blocks[bi].cold || is_cold_term(sync_fn, bb) {
            continue;
        }
        for iid in sync_fn.block_insts(bb) {
            let inst = sync_fn.insts[iid.index()];
            match inst.op {
                Opcode::Store | Opcode::Memcpy | Opcode::Memset => {
                    let ops = sync_fn.inst_raw_operands(&inst);
                    let dst_ptr = ValueId::new(ops[0]);
                    let (root, off) = decompose_ptr_const_offset(sync_fn, dst_ptr);
                    if root == sync_ctx {
                        let sz_opt: Option<i64> = if inst.op == Opcode::Store {
                            sync_fn
                                .value_type(ValueId::new(ops[1]))
                                .and_then(|t| t.byte_size(ptr_bytes))
                                .map(i64::from)
                        } else {
                            ops.get(2)
                                .and_then(|&w| const_int_of(sync_fn, ValueId::new(w)))
                                .and_then(|(c, _)| i64::try_from(c).ok())
                        };
                        if let Some(sz) = sz_opt {
                            written_ctx_ranges.push((off, off.saturating_add(sz)));
                        } else {
                            writes_unknown = true;
                        }
                    } else if let Some(acc) = trace_ptr_to_param(sync_fn, dst_ptr)
                        && acc.param_idx == sinfo.ctx_param_idx
                        && let Some(foff) = acc.field_off
                    {
                        // Store to heap buffer pointed to by `*(ctx + foff)` (e.g. `ready[p] = true`).
                        written_heap_ctx_fields.insert(foff);
                    } else {
                        // Local stack slot store is fine; anything else is conservative unknown.
                        let mut p = dst_ptr;
                        let mut is_slot = false;
                        for _ in 0..6 {
                            if let Some(m) = sync_fn.value_meta(p)
                                && !m.flags.contains(ValueFlags::IS_PARAM)
                            {
                                let pi = sync_fn.insts[m.def as usize];
                                if pi.op == Opcode::AddrOfSlot {
                                    is_slot = true;
                                    break;
                                } else if matches!(pi.op, Opcode::PtrOffset | Opcode::Bitcast) {
                                    p = ValueId::new(sync_fn.inst_raw_operands(&pi)[0]);
                                    continue;
                                }
                            }
                            break;
                        }
                        if !is_slot {
                            writes_unknown = true;
                        }
                    }
                }
                Opcode::Call => {
                    let Some(cd) = sync_fn.aux_calls.get(inst.aux as usize) else {
                        writes_unknown = true;
                        continue;
                    };
                    let CallTarget::Direct(callee_fid) = cd.target else {
                        writes_unknown = true;
                        continue;
                    };
                    let callee_fn = module.defined_func(callee_fid);
                    let call_ops = sync_fn.inst_raw_operands(&inst);
                    for (ai, &a_raw) in call_ops.iter().enumerate() {
                        let av = ValueId::new(a_raw);
                        if sync_fn.value_type(av) != Some(TypeId::PTR) {
                            continue;
                        }
                        if let Some(cf) = callee_fn
                            && param_is_readonly(cf, ai)
                        {
                            continue;
                        }
                        let (root, off) = decompose_ptr_const_offset(sync_fn, av);
                        if root == sync_ctx {
                            // Direct mutable pointer into `ctx` (e.g. `&mut ctx.refresh` at off 232):
                            // require `NO_ALIAS` on `cf.params[ai]` before trusting `param_deref`
                            // as a write upper bound, else conservative unknown!
                            if let Some(cf) = callee_fn
                                && cf
                                    .params
                                    .get(ai)
                                    .and_then(|&pv| cf.value_meta(pv))
                                    .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS))
                                && let Some(&(_, deref_bytes, _)) = cf
                                    .param_deref
                                    .iter()
                                    .find(|&&(pidx, _, _)| pidx as usize == ai)
                                && deref_bytes > 0
                            {
                                written_ctx_ranges
                                    .push((off, off.saturating_add(i64::from(deref_bytes))));
                            } else {
                                writes_unknown = true;
                            }
                        } else if let Some(acc) = trace_ptr_to_param(sync_fn, av)
                            && acc.param_idx == sinfo.ctx_param_idx
                            && let Some(foff) = acc.field_off
                        {
                            // Mutable pointer into heap array element `*(ctx + foff) + ...`
                            // (e.g. `&mut acc[p]`): mutates heap elements, NOT `ctx` header!
                            written_heap_ctx_fields.insert(foff);
                        } else {
                            writes_unknown = true;
                        }
                    }
                }
                Opcode::IndirectCall | Opcode::Invoke | Opcode::InlineAsm => {
                    writes_unknown = true;
                }
                _ => {
                    if !matches!(
                        inst.op,
                        Opcode::Phi
                            | Opcode::Jump
                            | Opcode::Branch
                            | Opcode::Switch
                            | Opcode::Return
                            | Opcode::LifetimeStart
                            | Opcode::LifetimeEnd
                    ) && !matches!(
                        classify_inst_effect(sync_fn, &inst, None),
                        EffectKind::Pure | EffectKind::ReadOnly
                    ) {
                        writes_unknown = true;
                    }
                }
            }
        }
    }

    let escapes = compute_escape_map(caller, None);
    let mut bbs = vec![sp.call_s_bb];
    bbs.extend_from_slice(&sp.intervening_blocks);
    for (bi, &bb) in bbs.iter().enumerate() {
        let mut active = bi > 0;
        for iid in caller.block_insts(bb) {
            if bb == sp.call_s_bb && iid == sp.call_s_iid {
                active = true;
                continue;
            }
            if bb == sp.call_c_bb && iid == sp.call_c_iid {
                break;
            }
            if !active {
                continue;
            }
            let inst = caller.insts[iid.index()];
            if inst.op == Opcode::Load {
                let load_ptr = ValueId::new(caller.inst_raw_operands(&inst)[0]);
                let Some(load_sz) = caller
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .map(i64::from)
                else {
                    return false;
                };
                // Case 1: Load of a field directly on `caller_ctx` (e.g. `ctx.acc.ptr` at 216,
                // `ctx.acc.len` at 224, `ctx.evaluator` at 608).
                let (lroot, loff) = decompose_ptr_const_offset(caller, load_ptr);
                if lroot == caller_ctx {
                    if writes_unknown {
                        return false;
                    }
                    let lhi = loff.saturating_add(load_sz);
                    let overlaps_ctx_write = written_ctx_ranges
                        .iter()
                        .any(|&(wlo, whi)| loff < whi && wlo < lhi);
                    if overlaps_ctx_write {
                        return false;
                    }
                    continue;
                }
                // Case 2: Load from a `readonly` param of `caller` (or non-escaping local slot
                // disjoint from all `s_args`).
                if let Some(acc) = trace_ptr_to_param(caller, load_ptr)
                    && param_is_readonly(caller, acc.param_idx)
                {
                    continue;
                }
                if writes_unknown {
                    return false;
                }
                // Check against heap fields written by `S` and against all pointer args of `S`!
                if let Some(acc) = trace_ptr_to_param(caller, load_ptr)
                    && caller.params[acc.param_idx] == caller_ctx
                    && acc
                        .field_off
                        .is_some_and(|foff| written_heap_ctx_fields.contains(&foff))
                {
                    return false;
                }
                for &sa in s_args {
                    if caller.value_type(sa) == Some(TypeId::PTR)
                        && alias(caller, &escapes, load_ptr, load_sz as u64, sa, 0)
                            != AliasResult::NoAlias
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn rewrite_caller_sync_pair(
    module: &mut Module,
    caller_id: FuncId,
    sp: &SyncPair,
    sinfo: &SyncWrapperInfo,
    sync_helper_fid: FuncId,
) -> bool {
    let Some(caller_ref) = module.defined_func(caller_id) else {
        return false;
    };
    let s_args: Vec<ValueId> = caller_ref
        .inst_raw_operands(&caller_ref.insts[sp.call_s_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_args: Vec<ValueId> = caller_ref
        .inst_raw_operands(&caller_ref.insts[sp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let Some(&caller_ctx) = s_args.get(sinfo.ctx_param_idx) else {
        return false;
    };
    if !intervening_loads_safe_across_sync(module, caller_ref, sp, sinfo, caller_ctx, &s_args) {
        return false;
    }

    let mut new_args = s_args;
    for (ci, &ca) in c_args.iter().enumerate() {
        if ci != sp.c_src_param_idx {
            new_args.push(ca);
        }
    }

    let caller_snap = caller_ref.clone();
    let Some(caller) = module.defined_func_mut(caller_id) else {
        return false;
    };
    let call_aux = caller.aux_calls.len() as u16;
    caller.aux_calls.push(CallData {
        target: CallTarget::Direct(sync_helper_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let raw_args: Vec<u32> = new_args.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = caller.push_operands(&raw_args);
    let c_inst = &mut caller.insts[sp.call_c_iid.index()];
    c_inst.ops_start = ops_start;
    c_inst.ops_len = ops_len;
    c_inst.aux = call_aux;

    unlink_inst_clean(caller, sp.call_s_iid);
    caller.compact_aux_tables();
    caller.recompute_cfg();

    if verify_function(module, caller_id).is_err() {
        if let Some(c) = module.defined_func_mut(caller_id) {
            *c = caller_snap;
        }
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn intervening_loads_safe_across_prod(
    caller: &Function,
    ptr_bytes: u32,
    start_bb: BlockId,
    start_iid: InstId,
    end_bb: BlockId,
    end_iid: InstId,
    intervening_blocks: &[BlockId],
    writable_p_args: &[ValueId],
    dst_has_field_off: bool,
    prod_has_non_cold_call: bool,
) -> bool {
    let escapes = compute_escape_map(caller, None);
    let mut bbs = vec![start_bb];
    bbs.extend_from_slice(intervening_blocks);
    for (bi, &bb) in bbs.iter().enumerate() {
        let mut active = bi > 0;
        for iid in caller.block_insts(bb) {
            if bb == start_bb && iid == start_iid {
                active = true;
                continue;
            }
            if bb == end_bb && iid == end_iid {
                break;
            }
            if !active {
                continue;
            }
            let inst = caller.insts[iid.index()];
            if inst.op == Opcode::Load {
                let ptr = ValueId::new(caller.inst_raw_operands(&inst)[0]);
                let Some(load_sz) = caller
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .map(u64::from)
                else {
                    return false;
                };
                let from_ro_param = trace_ptr_to_param(caller, ptr)
                    .is_some_and(|acc| param_is_readonly(caller, acc.param_idx));
                if prod_has_non_cold_call && !from_ro_param {
                    return false;
                }
                for &w_arg in writable_p_args {
                    if alias(caller, &escapes, ptr, load_sz, w_arg, 0) != AliasResult::NoAlias {
                        return false;
                    }
                    // If `dst` is a struct holding a heap pointer (e.g. `Vec<i16>` with `field_off`),
                    // also reject intervening loads from a pointer loaded out of `w_arg`!
                    if dst_has_field_off {
                        let (pbase, _) = decompose_ptr_const_offset(caller, ptr);
                        if let Some(pm) = caller.value_meta(pbase)
                            && !pm.flags.contains(ValueFlags::IS_PARAM)
                            && caller.insts[pm.def as usize].op == Opcode::Load
                        {
                            let src_addr = ValueId::new(
                                caller.inst_raw_operands(&caller.insts[pm.def as usize])[0],
                            );
                            if alias(caller, &escapes, src_addr, u64::from(ptr_bytes), w_arg, 0)
                                != AliasResult::NoAlias
                            {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpStatus, Interpreter,
        ModuleBuilder, Opcode, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::passes::SimdLoopVecPass;
    use crate::pipeline::OptPipeline;

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn run_interp(m: &Module, entry: FuncId) -> i64 {
        let mut interp = Interpreter::new(
            m,
            InterpConfig {
                step_fuel: 10_000_000,
                ..InterpConfig::default()
            },
        );
        let res = interp.run(entry, &[]).expect("interpreter must succeed");
        match res.status {
            InterpStatus::Returned(vals) if vals.len() == 1 => match vals[0] {
                wz_ir::InterpValue::Int { bits, .. } => bits as i64,
                ref other => panic!("unexpected non-int return: {other:?}"),
            },
            other => panic!("unexpected interpreter status: {other:?}"),
        }
    }

    fn run_fuse_and_simd_pipeline(m: &mut Module, level: OptLevel, target: TargetSpec) {
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(level, target));
        pipe.add_module_pass(FuseProducerConsumerPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(TinyConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SimdLoopVecPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(m, None).expect("pipeline must succeed");
        verify_module(m).expect("module must verify");
    }

    /// Builds a direct `(Producer, Consumer)` module where `Producer` maps `dst[i] = from[i] + a[i] - s[i]`
    /// and `Consumer` runs a `CHUNK = 256` clamped widening reduction on `dst[0..len]`, with optional
    /// `head != null` early-exit arm and optional intervening store to `dst` (negative test).
    #[allow(clippy::too_many_arguments)]
    fn build_direct_pc_module(
        target: TargetSpec,
        len: usize,
        head_nonnull: bool,
        intervening_store_to_dst: bool,
    ) -> (Module, FuncId, FuncId) {
        let from: Vec<i16> = (0..len).map(|i| ((i * 23) % 450) as i16 - 100).collect();
        let a: Vec<i16> = (0..len).map(|i| ((i * 11) % 70) as i16 - 20).collect();
        let s: Vec<i16> = (0..len).map(|i| ((i * 7) % 60) as i16 - 25).collect();
        let w: Vec<i16> = (0..len).map(|i| ((i * 17) % 240) as i16 - 120).collect();

        let mut mb = ModuleBuilder::new(target);
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_s = mb.add_data("s", 2, DataSection::Rodata, i16_bytes(&s));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));

        // Producer `prod_update(dst, from, a, s, len)`
        let prod = mb.declare_function(
            "prod_update",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prod);
            let dst = fb.param(0);
            let pf = fb.param(1);
            let pa = fb.param(2);
            let ps = fb.param(3);
            let n = fb.param(4);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p_pf = fb.ptr_offset(pf, off);
            let vf = fb.load(p_pf, TypeId::I16, 2);
            let p_pa = fb.ptr_offset(pa, off);
            let va = fb.load(p_pa, TypeId::I16, 2);
            let p_ps = fb.ptr_offset(ps, off);
            let vs = fb.load(p_ps, TypeId::I16, 2);
            let t1 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let t2 = fb.binop(Opcode::Sub, InstFlags::NONE, t1, vs);
            let p_dst = fb.ptr_offset(dst, off);
            fb.store(p_dst, t2, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        // Consumer `cons_score(head_flag, dst, w, len) -> i64`
        let cons = mb.declare_function(
            "cons_score",
            vec![TypeId::I64, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cons);
            let head = fb.param(0);
            let dst = fb.param(1);
            let pw = fb.param(2);
            let n = fb.param(3);
            let entry = fb.create_block();
            let alt_head = fb.create_block();
            let fast = fb.create_block();
            let ch_hdr = fb.create_block();
            let ch_body = fb.create_block();
            let in_hdr = fb.create_block();
            let in_body = fb.create_block();
            let ch_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c9 = fb.const_int(TypeId::I64, 9);
            let c256 = fb.const_int(TypeId::I64, 256);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            let is_alt = fb.icmp(ICmpPred::Ne, head, c0);
            fb.branch(is_alt, alt_head, fast);

            fb.switch_to_block(alt_head);
            // Alternate path reads `dst[0]` so we prove `prod` still ran before `cons`!
            let d0 = fb.load(dst, TypeId::I16, 2);
            let d0_64 = fb.cast(Opcode::SExt, d0, TypeId::I64);
            let alt_res = fb.binop(Opcode::Add, InstFlags::NONE, d0_64, head);
            fb.ret(&[alt_res]);

            fb.switch_to_block(fast);
            let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, n, c8);
            fb.jump(ch_hdr);

            fb.switch_to_block(ch_hdr);
            let (ci_id, ci) = fb.phi(TypeId::I64, &[(fast, c0)]);
            let (sum_id, sum) = fb.phi(TypeId::I64, &[(fast, c0)]);
            let ch_ok = fb.icmp(ICmpPred::Ult, ci, chunks);
            fb.branch(ch_ok, ch_body, exit);

            fb.switch_to_block(ch_body);
            let ch_off = fb.binop(Opcode::Shl, InstFlags::NONE, ci, c9);
            let cd = fb.ptr_offset(dst, ch_off);
            let cw = fb.ptr_offset(pw, ch_off);
            fb.jump(in_hdr);

            fb.switch_to_block(in_hdr);
            let (ji_id, ji) = fb.phi(TypeId::I64, &[(ch_body, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ch_body, z32)]);
            let in_ok = fb.icmp(ICmpPred::Ult, ji, c256);
            fb.branch(in_ok, in_body, ch_latch);

            fb.switch_to_block(in_body);
            let joff = fb.binop(Opcode::Shl, InstFlags::NONE, ji, c1);
            let pcd = fb.ptr_offset(cd, joff);
            let v = fb.load(pcd, TypeId::I16, 2);
            let pcw = fb.ptr_offset(cw, joff);
            let wv = fb.load(pcw, TypeId::I16, 2);
            let chi = fb.icmp(ICmpPred::Slt, v, hi16);
            let thi = fb.select(chi, v, hi16);
            let clo = fb.icmp(ICmpPred::Slt, v, lo16);
            let x = fb.select(clo, lo16, thi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod32 = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod32);
            let ji_next = fb.binop(Opcode::Add, InstFlags::NONE, ji, c1);
            fb.jump(in_hdr);
            fb.add_phi_incoming(ji_id, in_body, ji_next);
            fb.add_phi_incoming(acc_id, in_body, acc_next);

            fb.switch_to_block(ch_latch);
            let acc64 = fb.cast(Opcode::SExt, acc, TypeId::I64);
            let sum_next = fb.binop(Opcode::Add, InstFlags::NONE, sum, acc64);
            let ci_next = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
            fb.jump(ch_hdr);
            fb.add_phi_incoming(ci_id, ch_latch, ci_next);
            fb.add_phi_incoming(sum_id, ch_latch, sum_next);

            fb.switch_to_block(exit);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Caller calling `prod` then `cons`.
        let caller = mb.declare_function(
            "caller_eval",
            vec![
                TypeId::I64,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::I64,
            ],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let head = fb.param(0);
            let dst = fb.param(1);
            let pf = fb.param(2);
            let pa = fb.param(3);
            let ps = fb.param(4);
            let pw = fb.param(5);
            let n = fb.param(6);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(prod, &[dst, pf, pa, ps, n], TypeId::VOID, None, None);
            if intervening_store_to_dst {
                let c99 = fb.const_int(TypeId::I16, 99);
                fb.store(dst, c99, 2);
            }
            let r = fb
                .call(cons, &[head, dst, pw, n], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let slot = fb.create_slot((len * 2) as u32, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let head_c = fb.const_int(TypeId::I64, if head_nonnull { 12345 } else { 0 });
            let pf = fb.addr_of_data(d_from);
            let pa = fb.addr_of_data(d_a);
            let ps = fb.addr_of_data(d_s);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, len as u128);
            let r = fb
                .call(
                    caller,
                    &[head_c, dst, pf, pa, ps, pw, cn],
                    TypeId::I64,
                    None,
                    None,
                )
                .unwrap();
            // Mix `dst[0]` and `dst[len-1]` so write-through bytes are checked too!
            let d0_raw = fb.load(dst, TypeId::I16, 2);
            let d0 = fb.cast(Opcode::SExt, d0_raw, TypeId::I64);
            let last_off = fb.const_int(TypeId::I64, ((len - 1) * 2) as u128);
            let last_ptr = fb.ptr_offset(dst, last_off);
            let dlast_raw = fb.load(last_ptr, TypeId::I16, 2);
            let dlast = fb.cast(Opcode::SExt, dlast_raw, TypeId::I64);
            let mix1 = fb.binop(Opcode::Xor, InstFlags::NONE, r, d0);
            let mix2 = fb.binop(Opcode::Add, InstFlags::NONE, mix1, dlast);
            fb.ret(&[mix2]);
            fb.finish();
        }
        (mb.finish(), caller, entry)
    }

    #[test]
    fn direct_pc_pair_fuses_and_vectorizes_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (orig, _, entry) = build_direct_pc_module(target.clone(), 512, false, false);
        let expected = run_interp(&orig, entry);

        let mut opt = orig.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        let actual = run_interp(&opt, entry);
        assert_eq!(actual, expected, "direct fused PC pair must match interpreter");

        // Verify a private `__wz_fused_` helper was synthesized AND vectorized with VecReduceAdd!
        let fused = opt
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_fused_"))
            .expect("expected synthesized __wz_fused_ helper");
        assert!(fused.meta.no_inline);
        assert_eq!(fused.meta.linkage, Linkage::Internal);
        let has_vec_reduce = fused.blocks.iter().enumerate().any(|(bi, _)| {
            fused
                .block_insts(BlockId::from_usize(bi))
                .any(|iid| fused.insts[iid.index()].op == Opcode::VecReduceAdd)
        });
        assert!(has_vec_reduce, "fused helper must lower to a fused SIMD loop");
    }

    #[test]
    fn direct_pc_pair_head_nonnull_fallback_preserves_exact_result() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (orig, _, entry) = build_direct_pc_module(target.clone(), 512, true, false);
        let expected = run_interp(&orig, entry);

        let mut opt = orig.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        let actual = run_interp(&opt, entry);
        assert_eq!(
            actual, expected,
            "head != null fallback path must run producer + consumer identically"
        );
    }

    #[test]
    fn direct_pc_pair_negative_intervening_store_and_opt_level_gates() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // 1. Intervening write to `dst` between call_1 and call_2 MUST reject fusion!
        let (orig_store, _, entry_store) = build_direct_pc_module(target.clone(), 512, false, true);
        let expected = run_interp(&orig_store, entry_store);
        let mut opt_store = orig_store.clone();
        run_fuse_and_simd_pipeline(&mut opt_store, OptLevel::Aggressive, target.clone());
        assert!(
            !opt_store
                .functions
                .iter()
                .any(|f| f.name.contains(".__wz_fused_")),
            "intervening store to dst must reject fusion"
        );
        assert_eq!(run_interp(&opt_store, entry_store), expected);

        // 2. Non-O3 (`OptLevel::Default`, `OptLevel::Size`) MUST skip immediately!
        let (orig_clean, _, _) = build_direct_pc_module(target.clone(), 512, false, false);
        for level in [OptLevel::Default, OptLevel::Size, OptLevel::MinSize] {
            let mut m = orig_clean.clone();
            let cfg = OptPipelineConfig::for_level(level, target.clone());
            let mut analyses = AnalysisCache::new();
            let pres = FuseProducerConsumerPass
                .run(&mut m, &cfg, &mut analyses, None)
                .unwrap();
            assert_eq!(pres, PreservedAnalyses::ALL, "must skip at {level:?}");
        }
    }

    /// Builds a full Sync-Loop Wrapper `(S(ctx, ply), C(net, &acc[ply], stm))` test with 2-half
    /// perspective alignment (`P` writes `[0, 1]` halves; `C` reads `[stm, !stm]` halves with
    /// weights `[w0, w1]`), parameterized by `(known, ply, stm)`!
    fn build_sync_wrapper_2half_module(
        target: TargetSpec,
        known: usize,
        ply: usize,
        stm: bool,
    ) -> (Module, FuncId) {
        let h: usize = 512;
        let max_plies: usize = 6;
        let init_acc: Vec<i16> = (0..(2 * h)).map(|i| ((i * 19) % 400) as i16 - 80).collect();
        let add_row: Vec<i16> = (0..(2 * h)).map(|i| ((i * 13) % 50) as i16 - 10).collect();
        let sub_row: Vec<i16> = (0..(2 * h)).map(|i| ((i * 7) % 40) as i16 - 15).collect();
        let w_row0: Vec<i16> = (0..h).map(|i| ((i * 11) % 200) as i16 - 100).collect();
        let w_row1: Vec<i16> = (0..h).map(|i| ((i * 29) % 200) as i16 - 95).collect();

        let mut mb = ModuleBuilder::new(target);
        let d_init = mb.add_data("init_acc", 2, DataSection::Rodata, i16_bytes(&init_acc));
        let d_add = mb.add_data("add_row", 2, DataSection::Rodata, i16_bytes(&add_row));
        let d_sub = mb.add_data("sub_row", 2, DataSection::Rodata, i16_bytes(&sub_row));
        let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w_row0));
        let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w_row1));

        // Net struct layout (40 bytes):
        //   +0: add_row ptr, +8: sub_row ptr, +16: w_row0 ptr, +24: w_row1 ptr, +32: hidden (i64)
        // Ctx struct layout (24 bytes):
        //   +0: net ptr, +8: acc_arr ptr (elem stride = 2*h*2), +16: ready_arr ptr (u8[max_plies])

        // Producer `net_update(net, prev_acc, next_acc)`:
        // Writes half 0 (`0..h`) then half 1 (`h..2*h`)!
        let prod = mb.declare_function(
            "net_update",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prod);
            let net = fb.param(0);
            let prev = fb.param(1);
            let next = fb.param(2);
            let entry = fb.create_block();
            let h0_hdr = fb.create_block();
            let h0_body = fb.create_block();
            let h0_exit = fb.create_block();
            let h1_hdr = fb.create_block();
            let h1_body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c32 = fb.const_int(TypeId::I64, 32);
            let net_32 = fb.ptr_offset(net, c32);
            let ch = fb.load(net_32, TypeId::I64, 8);
            let ch_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, ch, c1);
            let add_p = fb.load(net, TypeId::PTR, 8);
            let net_8 = fb.ptr_offset(net, c8);
            let sub_p = fb.load(net_8, TypeId::PTR, 8);
            fb.jump(h0_hdr);

            // Half 0: `next[0..h] = prev[0..h] + add[0..h] - sub[0..h]`
            fb.switch_to_block(h0_hdr);
            let (i0_id, i0) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let c0_ok = fb.icmp(ICmpPred::Ult, i0, ch);
            fb.branch(c0_ok, h0_body, h0_exit);

            fb.switch_to_block(h0_body);
            let off0 = fb.binop(Opcode::Shl, InstFlags::NONE, i0, c1);
            let p_prev0 = fb.ptr_offset(prev, off0);
            let vf0 = fb.load(p_prev0, TypeId::I16, 2);
            let p_add0 = fb.ptr_offset(add_p, off0);
            let va0 = fb.load(p_add0, TypeId::I16, 2);
            let p_sub0 = fb.ptr_offset(sub_p, off0);
            let vs0 = fb.load(p_sub0, TypeId::I16, 2);
            let s0_a = fb.binop(Opcode::Add, InstFlags::NONE, vf0, va0);
            let t0 = fb.binop(Opcode::Sub, InstFlags::NONE, s0_a, vs0);
            let p_next0 = fb.ptr_offset(next, off0);
            fb.store(p_next0, t0, 2);
            let i0_next = fb.binop(Opcode::Add, InstFlags::NONE, i0, c1);
            fb.jump(h0_hdr);
            fb.add_phi_incoming(i0_id, h0_body, i0_next);

            fb.switch_to_block(h0_exit);
            let prev1 = fb.ptr_offset(prev, ch_bytes);
            let next1 = fb.ptr_offset(next, ch_bytes);
            let add1 = fb.ptr_offset(add_p, ch_bytes);
            let sub1 = fb.ptr_offset(sub_p, ch_bytes);
            fb.jump(h1_hdr);

            // Half 1: `next[h..2*h] = prev[h..2*h] + add[h..2*h] - sub[h..2*h]`
            fb.switch_to_block(h1_hdr);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(h0_exit, c0)]);
            let c1_ok = fb.icmp(ICmpPred::Ult, i1, ch);
            fb.branch(c1_ok, h1_body, exit);

            fb.switch_to_block(h1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
            let p_prev1 = fb.ptr_offset(prev1, off1);
            let vf1 = fb.load(p_prev1, TypeId::I16, 2);
            let p_add1 = fb.ptr_offset(add1, off1);
            let va1 = fb.load(p_add1, TypeId::I16, 2);
            let p_sub1 = fb.ptr_offset(sub1, off1);
            let vs1 = fb.load(p_sub1, TypeId::I16, 2);
            let s1_a = fb.binop(Opcode::Add, InstFlags::NONE, vf1, va1);
            let t1 = fb.binop(Opcode::Sub, InstFlags::NONE, s1_a, vs1);
            let p_next1 = fb.ptr_offset(next1, off1);
            fb.store(p_next1, t1, 2);
            let i1_next = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
            fb.jump(h1_hdr);
            fb.add_phi_incoming(i1_id, h1_body, i1_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        // Consumer `net_score(net, acc, stm: i1) -> i64`:
        // Reads `acc[stm*h..]` with `w_row0`, then `acc[(!stm)*h..]` with `w_row1`!
        let cons = mb.declare_function(
            "net_score",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cons);
            let net = fb.param(0);
            let acc = fb.param(1);
            let stm_v = fb.param(2);
            let entry = fb.create_block();
            let ca_hdr = fb.create_block();
            let ca_body = fb.create_block();
            let ia_hdr = fb.create_block();
            let ia_body = fb.create_block();
            let ca_latch = fb.create_block();
            let mid = fb.create_block();
            let cb_hdr = fb.create_block();
            let cb_body = fb.create_block();
            let ib_hdr = fb.create_block();
            let ib_body = fb.create_block();
            let cb_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c9 = fb.const_int(TypeId::I64, 9);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let net_32 = fb.ptr_offset(net, c32);
            let ch = fb.load(net_32, TypeId::I64, 8);
            let ch_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, ch, c1);
            let c256 = fb.const_int(TypeId::I64, 256);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            let net_16 = fb.ptr_offset(net, c16);
            let w0 = fb.load(net_16, TypeId::PTR, 8);
            let net_24 = fb.ptr_offset(net, c24);
            let w1 = fb.load(net_24, TypeId::PTR, 8);
            let acc_h0 = acc;
            let acc_h1 = fb.ptr_offset(acc, ch_bytes);
            // `stm == 1` -> first half is `acc_h1`, second is `acc_h0`!
            let view_a = fb.select(stm_v, acc_h1, acc_h0);
            let view_b = fb.select(stm_v, acc_h0, acc_h1);
            let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, ch, c8);
            fb.jump(ca_hdr);

            // Consumer Half A
            fb.switch_to_block(ca_hdr);
            let (cia_id, cia) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (sa_id, sa) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let ca_ok = fb.icmp(ICmpPred::Ult, cia, chunks);
            fb.branch(ca_ok, ca_body, mid);

            fb.switch_to_block(ca_body);
            let off_ca = fb.binop(Opcode::Shl, InstFlags::NONE, cia, c9);
            let pa = fb.ptr_offset(view_a, off_ca);
            let pwa = fb.ptr_offset(w0, off_ca);
            fb.jump(ia_hdr);

            fb.switch_to_block(ia_hdr);
            let (jia_id, jia) = fb.phi(TypeId::I64, &[(ca_body, c0)]);
            let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_body, z32)]);
            let ia_ok = fb.icmp(ICmpPred::Ult, jia, c256);
            fb.branch(ia_ok, ia_body, ca_latch);

            fb.switch_to_block(ia_body);
            let joff_a = fb.binop(Opcode::Shl, InstFlags::NONE, jia, c1);
            let p_va = fb.ptr_offset(pa, joff_a);
            let va = fb.load(p_va, TypeId::I16, 2);
            let p_wa = fb.ptr_offset(pwa, joff_a);
            let wa = fb.load(p_wa, TypeId::I16, 2);
            let cmp_a_hi = fb.icmp(ICmpPred::Slt, va, hi16);
            let xa_hi = fb.select(cmp_a_hi, va, hi16);
            let cmp_a_lo = fb.icmp(ICmpPred::Slt, va, lo16);
            let xa = fb.select(cmp_a_lo, lo16, xa_hi);
            let xwa = fb.binop(Opcode::Mul, InstFlags::NONE, xa, wa);
            let xwa32 = fb.cast(Opcode::SExt, xwa, TypeId::I32);
            let xa32 = fb.cast(Opcode::SExt, xa, TypeId::I32);
            let pa32 = fb.binop(Opcode::Mul, InstFlags::NONE, xwa32, xa32);
            let aa_next = fb.binop(Opcode::Add, InstFlags::NONE, aa, pa32);
            let jia_next = fb.binop(Opcode::Add, InstFlags::NONE, jia, c1);
            fb.jump(ia_hdr);
            fb.add_phi_incoming(jia_id, ia_body, jia_next);
            fb.add_phi_incoming(aa_id, ia_body, aa_next);

            fb.switch_to_block(ca_latch);
            let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
            let sa_next = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
            let cia_next = fb.binop(Opcode::Add, InstFlags::NONE, cia, c1);
            fb.jump(ca_hdr);
            fb.add_phi_incoming(cia_id, ca_latch, cia_next);
            fb.add_phi_incoming(sa_id, ca_latch, sa_next);

            // Consumer Half B (chained `sb` initialized from `sa`!)
            fb.switch_to_block(mid);
            fb.jump(cb_hdr);

            fb.switch_to_block(cb_hdr);
            let (cib_id, cib) = fb.phi(TypeId::I64, &[(mid, c0)]);
            let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid, sa)]);
            let cb_ok = fb.icmp(ICmpPred::Ult, cib, chunks);
            fb.branch(cb_ok, cb_body, exit);

            fb.switch_to_block(cb_body);
            let off_cb = fb.binop(Opcode::Shl, InstFlags::NONE, cib, c9);
            let pb = fb.ptr_offset(view_b, off_cb);
            let pwb = fb.ptr_offset(w1, off_cb);
            fb.jump(ib_hdr);

            fb.switch_to_block(ib_hdr);
            let (jib_id, jib) = fb.phi(TypeId::I64, &[(cb_body, c0)]);
            let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_body, z32)]);
            let ib_ok = fb.icmp(ICmpPred::Ult, jib, c256);
            fb.branch(ib_ok, ib_body, cb_latch);

            fb.switch_to_block(ib_body);
            let joff_b = fb.binop(Opcode::Shl, InstFlags::NONE, jib, c1);
            let p_vb = fb.ptr_offset(pb, joff_b);
            let vb = fb.load(p_vb, TypeId::I16, 2);
            let p_wb = fb.ptr_offset(pwb, joff_b);
            let wb = fb.load(p_wb, TypeId::I16, 2);
            let cmp_b_hi = fb.icmp(ICmpPred::Slt, vb, hi16);
            let xb_hi = fb.select(cmp_b_hi, vb, hi16);
            let cmp_b_lo = fb.icmp(ICmpPred::Slt, vb, lo16);
            let xb = fb.select(cmp_b_lo, lo16, xb_hi);
            let xwb = fb.binop(Opcode::Mul, InstFlags::NONE, xb, wb);
            let xwb32 = fb.cast(Opcode::SExt, xwb, TypeId::I32);
            let xb32 = fb.cast(Opcode::SExt, xb, TypeId::I32);
            let pb32 = fb.binop(Opcode::Mul, InstFlags::NONE, xwb32, xb32);
            let ab_next = fb.binop(Opcode::Add, InstFlags::NONE, ab, pb32);
            let jib_next = fb.binop(Opcode::Add, InstFlags::NONE, jib, c1);
            fb.jump(ib_hdr);
            fb.add_phi_incoming(jib_id, ib_body, jib_next);
            fb.add_phi_incoming(ab_id, ib_body, ab_next);

            fb.switch_to_block(cb_latch);
            let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
            let sb_next = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
            let cib_next = fb.binop(Opcode::Add, InstFlags::NONE, cib, c1);
            fb.jump(cb_hdr);
            fb.add_phi_incoming(cib_id, cb_latch, cib_next);
            fb.add_phi_incoming(sb_id, cb_latch, sb_next);

            fb.switch_to_block(exit);
            fb.ret(&[sb]);
            fb.finish();
        }

        // Sync wrapper `sync_accs(ctx, ply)`:
        // Finds `known` scanning backwards from `ply`, then loops `for p in known+1..=ply`:
        //   `net_update(ctx.net, &acc[p-1], &mut acc[p]); ctx.ready[p] = 1;`
        let sync = mb.declare_function(
            "sync_accs",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(sync);
            let ctx = fb.param(0);
            let ply_v = fb.param(1);
            let entry = fb.create_block();
            let find_hdr = fb.create_block();
            let find_step = fb.create_block();
            let sync_pre = fb.create_block();
            let sync_hdr = fb.create_block();
            let sync_body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c_stride = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            let z8 = fb.const_int(TypeId::I8, 0);
            let o8 = fb.const_int(TypeId::I8, 1);
            let net = fb.load(ctx, TypeId::PTR, 8);
            let ctx_8 = fb.ptr_offset(ctx, c8);
            let acc_arr = fb.load(ctx_8, TypeId::PTR, 8);
            let ctx_16 = fb.ptr_offset(ctx, c16);
            let ready_arr = fb.load(ctx_16, TypeId::PTR, 8);
            fb.jump(find_hdr);

            // Reverse scan for `known`
            fb.switch_to_block(find_hdr);
            let (k_id, k_val) = fb.phi(TypeId::I64, &[(entry, ply_v)]);
            let p_rk = fb.ptr_offset(ready_arr, k_val);
            let rk = fb.load(p_rk, TypeId::I8, 1);
            let is_r = fb.icmp(ICmpPred::Ne, rk, z8);
            fb.branch(is_r, sync_pre, find_step);

            fb.switch_to_block(find_step);
            let k_dec = fb.binop(Opcode::Sub, InstFlags::NONE, k_val, c1);
            fb.jump(find_hdr);
            fb.add_phi_incoming(k_id, find_step, k_dec);

            // `for p in (known + 1)..=ply`
            fb.switch_to_block(sync_pre);
            let lo = fb.binop(Opcode::Add, InstFlags::NONE, k_val, c1);
            fb.jump(sync_hdr);

            fb.switch_to_block(sync_hdr);
            let (p_id, p_val) = fb.phi(TypeId::I64, &[(sync_pre, lo)]);
            let cont = fb.icmp(ICmpPred::Ule, p_val, ply_v);
            fb.branch(cont, sync_body, exit);

            fb.switch_to_block(sync_body);
            let pm1 = fb.binop(Opcode::Sub, InstFlags::NONE, p_val, c1);
            let prev_off = fb.binop(Opcode::Mul, InstFlags::NONE, pm1, c_stride);
            let prev_p = fb.ptr_offset(acc_arr, prev_off);
            let next_off = fb.binop(Opcode::Mul, InstFlags::NONE, p_val, c_stride);
            let next_p = fb.ptr_offset(acc_arr, next_off);
            fb.call(prod, &[net, prev_p, next_p], TypeId::VOID, None, None);
            let r_p = fb.ptr_offset(ready_arr, p_val);
            fb.store(r_p, o8, 1);
            let p_next = fb.binop(Opcode::Add, InstFlags::NONE, p_val, c1);
            fb.jump(sync_hdr);
            fb.add_phi_incoming(p_id, sync_body, p_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller `search_eval(ctx, ply, stm) -> i64`: calls `sync_accs(ctx, ply)`, then `net_score(ctx.net, &acc[ply], stm)`!
        let caller = mb.declare_function(
            "search_eval",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let ctx = fb.param(0);
            let ply_v = fb.param(1);
            let stm_v = fb.param(2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c_stride = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            fb.call(sync, &[ctx, ply_v], TypeId::VOID, None, None);
            let net = fb.load(ctx, TypeId::PTR, 8);
            let ctx_8 = fb.ptr_offset(ctx, c8);
            let acc_arr = fb.load(ctx_8, TypeId::PTR, 8);
            let ply_off = fb.binop(Opcode::Mul, InstFlags::NONE, ply_v, c_stride);
            let acc_ply = fb.ptr_offset(acc_arr, ply_off);
            let score = fb
                .call(cons, &[net, acc_ply, stm_v], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[score]);
            fb.finish();
        }

        // `main`: initializes `ctx`, `acc[0..=known]`, `ready[0..=known] = 1`, calls `search_eval(ctx, ply, stm)`,
        // and mixes `score` + `ready[ply]` + `acc[ply][0]` + `acc[ply][h]` so BOTH ready flags AND
        // write-through accumulator bytes AND perspective score are verified bit-identically!
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let net_slot = fb.create_slot(40, 8);
            let ctx_slot = fb.create_slot(24, 8);
            let acc_slot = fb.create_slot((max_plies * 2 * h * 2) as u32, 2);
            let ready_slot = fb.create_slot(max_plies as u32, 1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let ch_init = fb.const_int(TypeId::I64, h as u128);
            let z8 = fb.const_int(TypeId::I8, 0);
            let o8 = fb.const_int(TypeId::I8, 1);

            let net_p = fb.addr_of_slot(net_slot);
            let ctx_p = fb.addr_of_slot(ctx_slot);
            let acc_p = fb.addr_of_slot(acc_slot);
            let ready_p = fb.addr_of_slot(ready_slot);

            let p_d_add = fb.addr_of_data(d_add);
            fb.store(net_p, p_d_add, 8);
            let net_8 = fb.ptr_offset(net_p, c8);
            let p_d_sub = fb.addr_of_data(d_sub);
            fb.store(net_8, p_d_sub, 8);
            let net_16 = fb.ptr_offset(net_p, c16);
            let p_d_w0 = fb.addr_of_data(d_w0);
            fb.store(net_16, p_d_w0, 8);
            let net_24 = fb.ptr_offset(net_p, c24);
            let p_d_w1 = fb.addr_of_data(d_w1);
            fb.store(net_24, p_d_w1, 8);
            let net_32 = fb.ptr_offset(net_p, c32);
            fb.store(net_32, ch_init, 8);

            fb.store(ctx_p, net_p, 8);
            let ctx_8 = fb.ptr_offset(ctx_p, c8);
            fb.store(ctx_8, acc_p, 8);
            let ctx_16 = fb.ptr_offset(ctx_p, c16);
            fb.store(ctx_16, ready_p, 8);

            let acc_total_bytes = fb.const_int(TypeId::I64, (max_plies * 2 * h * 2) as u128);
            fb.memset(acc_p, z8, acc_total_bytes, 2, false);
            let ready_bytes = fb.const_int(TypeId::I64, max_plies as u128);
            fb.memset(ready_p, z8, ready_bytes, 1, false);

            let init_src = fb.addr_of_data(d_init);
            let one_acc_bytes = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            for p in 0..=known {
                let off = fb.const_int(TypeId::I64, (p * 2 * h * 2) as u128);
                let dst_p = fb.ptr_offset(acc_p, off);
                fb.memcpy(dst_p, init_src, one_acc_bytes, 2, false);
                let roff = fb.const_int(TypeId::I64, p as u128);
                let rp = fb.ptr_offset(ready_p, roff);
                fb.store(rp, o8, 1);
            }

            let ply_c = fb.const_int(TypeId::I64, ply as u128);
            let stm_c = fb.const_int(TypeId::I1, u128::from(stm));
            let score = fb
                .call(caller, &[ctx_p, ply_c, stm_c], TypeId::I64, None, None)
                .unwrap();

            // Verify `ready[ply] == 1` and write-through `acc[ply][0]` and `acc[ply][h]`!
            let p_rply = fb.ptr_offset(ready_p, ply_c);
            let r_ply8 = fb.load(p_rply, TypeId::I8, 1);
            let r_ply = fb.cast(Opcode::ZExt, r_ply8, TypeId::I64);
            let ply_acc_off = fb.const_int(TypeId::I64, (ply * 2 * h * 2) as u128);
            let ply_acc = fb.ptr_offset(acc_p, ply_acc_off);
            let a0_16 = fb.load(ply_acc, TypeId::I16, 2);
            let a0 = fb.cast(Opcode::SExt, a0_16, TypeId::I64);
            let ah_off = fb.const_int(TypeId::I64, (h * 2) as u128);
            let p_ah = fb.ptr_offset(ply_acc, ah_off);
            let ah_16 = fb.load(p_ah, TypeId::I16, 2);
            let ah = fb.cast(Opcode::SExt, ah_16, TypeId::I64);
            let c17 = fb.const_int(TypeId::I64, 17);
            let r17 = fb.binop(Opcode::Mul, InstFlags::NONE, r_ply, c17);
            let mix = fb.binop(Opcode::Add, InstFlags::NONE, score, r17);
            let mix2 = fb.binop(Opcode::Xor, InstFlags::NONE, mix, a0);
            let mix3 = fb.binop(Opcode::Add, InstFlags::NONE, mix2, ah);
            fb.ret(&[mix3]);
            fb.finish();
        }
        let mut m = mb.finish();
        if let Some(f) = m.defined_func_mut(prod) {
            let p0 = f.params[0];
            let p1 = f.params[1];
            f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
            f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
        }
        if let Some(f) = m.defined_func_mut(cons) {
            let p0 = f.params[0];
            let p1 = f.params[1];
            f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
            f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
        }
        (m, entry)
    }

    #[test]
    fn sync_loop_wrapper_peels_final_iter_and_aligns_2half_perspectives_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ply = 4usize;
        // Test all 3 cases: `known == ply` (0 iters), `known == ply - 1` (1 iter), `known == ply - 3` (3 iters)
        // AND BOTH perspective permutations (`stm = false` and `stm = true`)!
        for &known in &[ply, ply - 1, ply - 3] {
            for &stm in &[false, true] {
                let (orig, entry) = build_sync_wrapper_2half_module(target.clone(), known, ply, stm);
                let expected = run_interp(&orig, entry);

                let mut opt = orig.clone();
                run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
                let actual = run_interp(&opt, entry);
                assert_eq!(
                    actual, expected,
                    "sync-fused 2-half mismatch for known={known}, ply={ply}, stm={stm}"
                );

                // Confirm BOTH `__wz_sync_fused_` AND `__wz_fused_` helpers were synthesized,
                // AND BOTH halves inside `__wz_fused_` fused into write-through SIMD loops!
                assert!(
                    opt.functions
                        .iter()
                        .any(|f| f.name.contains(".__wz_sync_fused_")),
                    "expected synthesized __wz_sync_fused_ helper"
                );
                let fused = opt
                    .functions
                    .iter()
                    .find(|f| f.name.contains(".__wz_fused_"))
                    .expect("expected synthesized __wz_fused_ helper");
                let mut fused_simd_loops = 0usize;
                for bi in 0..fused.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    let mut v_stores = 0usize;
                    let mut v_loads = 0usize;
                    for iid in fused.block_insts(bb) {
                        let inst = fused.insts[iid.index()];
                        if inst.op == Opcode::Load
                            && fused.value_type(inst.result).is_some_and(|t| t.is_vec())
                        {
                            v_loads += 1;
                        }
                        if inst.op == Opcode::Store {
                            let val = ValueId::new(fused.inst_raw_operands(&inst)[1]);
                            if fused.value_type(val).is_some_and(|t| t.is_vec()) {
                                v_stores += 1;
                            }
                        }
                    }
                    if v_stores == 4 && v_loads == 16 {
                        fused_simd_loops += 1;
                    }
                }
                assert_eq!(
                    fused_simd_loops, 2,
                    "both half 0 and half 1 must fuse into 2 write-through SIMD loops (zero dst reload!)"
                );
            }
        }
    }

    #[test]
    fn bug1a_interleave_recomputes_base_derived_live_ins_per_half() {
        // Bug 1a regression: `C_A` and `C_B` use pointer-stepped outer loops (`ptr != end_ptr`)
        // where `end_ptr = PtrOffset(view_a, chunks * 512)` is a `ca_live_in` derived from
        // `ca.bases[0]`. Cloning `C_A` for each half MUST recompute `end_ptr` from each half's
        // own `dst_base`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let h = 512usize;
        let from_data: Vec<i16> = (0..2 * h).map(|i| ((i * 23) % 300) as i16 - 90).collect();
        let add_data: Vec<i16> = (0..h).map(|i| ((i * 11) % 60) as i16 - 20).collect();
        let sub_data: Vec<i16> = (0..h).map(|i| ((i * 7) % 50) as i16 - 25).collect();
        let w0_data: Vec<i16> = (0..h).map(|i| ((i * 17) % 200) as i16 - 100).collect();
        let w1_data: Vec<i16> = (0..h).map(|i| ((i * 19) % 200) as i16 - 95).collect();

        for &stm in &[false, true] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from_data));
            let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add_data));
            let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub_data));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0_data));
            let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1_data));

            let prod = mb.declare_function(
                "prod_2h",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let e = fb.create_block();
                let h0 = fb.create_block();
                let b0 = fb.create_block();
                let x0 = fb.create_block();
                let h1 = fb.create_block();
                let b1 = fb.create_block();
                let done = fb.create_block();
                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c32 = fb.const_int(TypeId::I64, 32);
                let pa = fb.load(net, TypeId::PTR, 8);
                let p_net8 = fb.ptr_offset(net, c8);
                let ps = fb.load(p_net8, TypeId::PTR, 8);
                let p_net32 = fb.ptr_offset(net, c32);
                let hv = fb.load(p_net32, TypeId::I64, 8);
                let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                let src1 = fb.ptr_offset(src, h_bytes);
                let dst1 = fb.ptr_offset(dst, h_bytes);
                fb.jump(h0);

                fb.switch_to_block(h0);
                let (i0_id, i0) = fb.phi(TypeId::I64, &[(e, c0)]);
                let c0_ok = fb.icmp(ICmpPred::Ult, i0, hv);
                fb.branch(c0_ok, b0, x0);
                fb.switch_to_block(b0);
                let o0 = fb.binop(Opcode::Shl, InstFlags::NONE, i0, c1);
                let p_s0 = fb.ptr_offset(src, o0);
                let vs0 = fb.load(p_s0, TypeId::I16, 2);
                let p_a0 = fb.ptr_offset(pa, o0);
                let va0 = fb.load(p_a0, TypeId::I16, 2);
                let p_b0 = fb.ptr_offset(ps, o0);
                let vb0 = fb.load(p_b0, TypeId::I16, 2);
                let t0 = fb.binop(Opcode::Add, InstFlags::NONE, vs0, va0);
                let u0 = fb.binop(Opcode::Sub, InstFlags::NONE, t0, vb0);
                let p_d0 = fb.ptr_offset(dst, o0);
                fb.store(p_d0, u0, 2);
                let i0_n = fb.binop(Opcode::Add, InstFlags::NONE, i0, c1);
                fb.jump(h0);
                fb.add_phi_incoming(i0_id, b0, i0_n);

                fb.switch_to_block(x0);
                fb.jump(h1);
                fb.switch_to_block(h1);
                let (i1_id, i1) = fb.phi(TypeId::I64, &[(x0, c0)]);
                let c1_ok = fb.icmp(ICmpPred::Ult, i1, hv);
                fb.branch(c1_ok, b1, done);
                fb.switch_to_block(b1);
                let o1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
                let p_s1 = fb.ptr_offset(src1, o1);
                let vs1 = fb.load(p_s1, TypeId::I16, 2);
                let p_a1 = fb.ptr_offset(pa, o1);
                let va1 = fb.load(p_a1, TypeId::I16, 2);
                let p_b1 = fb.ptr_offset(ps, o1);
                let vb1 = fb.load(p_b1, TypeId::I16, 2);
                let t1 = fb.binop(Opcode::Add, InstFlags::NONE, vs1, va1);
                let u1 = fb.binop(Opcode::Sub, InstFlags::NONE, t1, vb1);
                let p_d1 = fb.ptr_offset(dst1, o1);
                fb.store(p_d1, u1, 2);
                let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
                fb.jump(h1);
                fb.add_phi_incoming(i1_id, b1, i1_n);

                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.finish();
            }

            // Consumer using POINTER-STEPPED outer loops with `end_a = PtrOffset(view_a, chunks*512)`!
            let cons = mb.declare_function(
                "cons_ptr_step",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let net = fb.param(0);
                let acc = fb.param(1);
                let stm_v = fb.param(2);
                let e = fb.create_block();
                let ca_hdr = fb.create_block();
                let ia_hdr = fb.create_block();
                let ia_body = fb.create_block();
                let ca_latch = fb.create_block();
                let mid = fb.create_block();
                let cb_hdr = fb.create_block();
                let ib_hdr = fb.create_block();
                let ib_body = fb.create_block();
                let cb_latch = fb.create_block();
                let done = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c9 = fb.const_int(TypeId::I64, 9);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c256 = fb.const_int(TypeId::I64, 256);
                let c512 = fb.const_int(TypeId::I64, 512);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                let p_net16 = fb.ptr_offset(net, c16);
                let w0 = fb.load(p_net16, TypeId::PTR, 8);
                let p_net24 = fb.ptr_offset(net, c24);
                let w1 = fb.load(p_net24, TypeId::PTR, 8);
                let p_net32 = fb.ptr_offset(net, c32);
                let hv = fb.load(p_net32, TypeId::I64, 8);
                let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                let half1 = fb.ptr_offset(acc, h_bytes);
                let view_a = fb.select(stm_v, half1, acc);
                let view_b = fb.select(stm_v, acc, half1);
                let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, hv, c8);
                let chunk_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, chunks, c9);
                let end_a = fb.ptr_offset(view_a, chunk_bytes);
                let end_b = fb.ptr_offset(view_b, chunk_bytes);
                fb.jump(ca_hdr);

                fb.switch_to_block(ca_hdr);
                let (pa_id, pa_p) = fb.phi(TypeId::PTR, &[(e, view_a)]);
                let (wa_id, wa_p) = fb.phi(TypeId::PTR, &[(e, w0)]);
                let (sa_id, sa) = fb.phi(TypeId::I64, &[(e, c0)]);
                let ca_ok = fb.icmp(ICmpPred::Ne, pa_p, end_a);
                fb.branch(ca_ok, ia_hdr, mid);

                fb.switch_to_block(ia_hdr);
                let (ja_id, ja) = fb.phi(TypeId::I64, &[(ca_hdr, c0)]);
                let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_hdr, z32)]);
                let ia_ok = fb.icmp(ICmpPred::Ult, ja, c256);
                fb.branch(ia_ok, ia_body, ca_latch);

                fb.switch_to_block(ia_body);
                let joa = fb.binop(Opcode::Shl, InstFlags::NONE, ja, c1);
                let p_va = fb.ptr_offset(pa_p, joa);
                let va = fb.load(p_va, TypeId::I16, 2);
                let p_wa = fb.ptr_offset(wa_p, joa);
                let wa = fb.load(p_wa, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, va, hi16);
                let x_hi = fb.select(c_hi, va, hi16);
                let c_lo = fb.icmp(ICmpPred::Slt, va, lo16);
                let x = fb.select(c_lo, lo16, x_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wa);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod_a = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let aa_n = fb.binop(Opcode::Add, InstFlags::NONE, aa, prod_a);
                let ja_n = fb.binop(Opcode::Add, InstFlags::NONE, ja, c1);
                fb.jump(ia_hdr);
                fb.add_phi_incoming(ja_id, ia_body, ja_n);
                fb.add_phi_incoming(aa_id, ia_body, aa_n);

                fb.switch_to_block(ca_latch);
                let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
                let sa_n = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
                let pa_n = fb.ptr_offset(pa_p, c512);
                let wa_n = fb.ptr_offset(wa_p, c512);
                fb.jump(ca_hdr);
                fb.add_phi_incoming(pa_id, ca_latch, pa_n);
                fb.add_phi_incoming(wa_id, ca_latch, wa_n);
                fb.add_phi_incoming(sa_id, ca_latch, sa_n);

                fb.switch_to_block(mid);
                fb.jump(cb_hdr);

                fb.switch_to_block(cb_hdr);
                let (pb_id, pb_p) = fb.phi(TypeId::PTR, &[(mid, view_b)]);
                let (wb_id, wb_p) = fb.phi(TypeId::PTR, &[(mid, w1)]);
                let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid, sa)]);
                let cb_ok = fb.icmp(ICmpPred::Ne, pb_p, end_b);
                fb.branch(cb_ok, ib_hdr, done);

                fb.switch_to_block(ib_hdr);
                let (jb_id, jb) = fb.phi(TypeId::I64, &[(cb_hdr, c0)]);
                let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_hdr, z32)]);
                let ib_ok = fb.icmp(ICmpPred::Ult, jb, c256);
                fb.branch(ib_ok, ib_body, cb_latch);

                fb.switch_to_block(ib_body);
                let job = fb.binop(Opcode::Shl, InstFlags::NONE, jb, c1);
                let p_vb = fb.ptr_offset(pb_p, job);
                let vb = fb.load(p_vb, TypeId::I16, 2);
                let p_wb = fb.ptr_offset(wb_p, job);
                let wb = fb.load(p_wb, TypeId::I16, 2);
                let c_hi2 = fb.icmp(ICmpPred::Slt, vb, hi16);
                let x_hi2 = fb.select(c_hi2, vb, hi16);
                let c_lo2 = fb.icmp(ICmpPred::Slt, vb, lo16);
                let x2 = fb.select(c_lo2, lo16, x_hi2);
                let xw2 = fb.binop(Opcode::Mul, InstFlags::NONE, x2, wb);
                let xw32_2 = fb.cast(Opcode::SExt, xw2, TypeId::I32);
                let x32_2 = fb.cast(Opcode::SExt, x2, TypeId::I32);
                let prod_b = fb.binop(Opcode::Mul, InstFlags::NONE, xw32_2, x32_2);
                let ab_n = fb.binop(Opcode::Add, InstFlags::NONE, ab, prod_b);
                let jb_n = fb.binop(Opcode::Add, InstFlags::NONE, jb, c1);
                fb.jump(ib_hdr);
                fb.add_phi_incoming(jb_id, ib_body, jb_n);
                fb.add_phi_incoming(ab_id, ib_body, ab_n);

                fb.switch_to_block(cb_latch);
                let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
                let sb_n = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
                let pb_n = fb.ptr_offset(pb_p, c512);
                let wb_n = fb.ptr_offset(wb_p, c512);
                fb.jump(cb_hdr);
                fb.add_phi_incoming(pb_id, cb_latch, pb_n);
                fb.add_phi_incoming(wb_id, cb_latch, wb_n);
                fb.add_phi_incoming(sb_id, cb_latch, sb_n);

                fb.switch_to_block(done);
                fb.ret(&[sb]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "caller_ptr_step",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let stm_v = fb.param(3);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(prod, &[net, src, dst], TypeId::VOID, None, None);
                let s = fb.call(cons, &[net, dst, stm_v], TypeId::I64, None, None).unwrap();
                fb.ret(&[s]);
                fb.finish();
            }

            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let net_slot = fb.create_slot(40, 8);
                let dst_slot = fb.create_slot((2 * h * 2) as u32, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let net_p = fb.addr_of_slot(net_slot);
                let dst_p = fb.addr_of_slot(dst_slot);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let ch = fb.const_int(TypeId::I64, h as u128);
                let pa = fb.addr_of_data(d_add);
                fb.store(net_p, pa, 8);
                let ps = fb.addr_of_data(d_sub);
                let np8 = fb.ptr_offset(net_p, c8);
                fb.store(np8, ps, 8);
                let pw0 = fb.addr_of_data(d_w0);
                let np16 = fb.ptr_offset(net_p, c16);
                fb.store(np16, pw0, 8);
                let pw1 = fb.addr_of_data(d_w1);
                let np24 = fb.ptr_offset(net_p, c24);
                fb.store(np24, pw1, 8);
                let np32 = fb.ptr_offset(net_p, c32);
                fb.store(np32, ch, 8);
                let src_p = fb.addr_of_data(d_from);
                let stm_c = fb.const_int(TypeId::I1, u128::from(stm));
                let s = fb
                    .call(caller, &[net_p, src_p, dst_p, stm_c], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[s]);
                fb.finish();
            }
            let mut m = mb.finish();
            for fid in [prod, cons] {
                if let Some(f) = m.defined_func_mut(fid) {
                    let p0 = f.params[0];
                    let p1 = f.params[1];
                    f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
                    f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
                }
            }
            let expected = run_interp(&m, main_f);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
            let actual = run_interp(&opt, main_f);
            assert_eq!(actual, expected, "Bug 1a: pointer-stepped end_ptr must be recomputed per half (stm={stm})");
            let fused = opt
                .functions
                .iter()
                .find(|f| f.name.contains(".__wz_fused_"))
                .expect("Bug 1a: expected synthesized __wz_fused_ helper");
            let mut simd_loops = 0usize;
            for bi in 0..fused.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let mut vs = 0usize;
                let mut vl = 0usize;
                for iid in fused.block_insts(bb) {
                    let inst = fused.insts[iid.index()];
                    if inst.op == Opcode::Load && fused.value_type(inst.result).is_some_and(|t| t.is_vec()) {
                        vl += 1;
                    }
                    if inst.op == Opcode::Store && fused.value_type(ValueId::new(fused.inst_raw_operands(&inst)[1])).is_some_and(|t| t.is_vec()) {
                        vs += 1;
                    }
                }
                if vs == 4 && vl == 16 {
                    simd_loops += 1;
                }
            }
            assert_eq!(simd_loops, 2, "Bug 1a: both halves must fuse cleanly with recomputed end_ptr");
        }
    }

    #[test]
    fn bug1b_interleave_rejects_mismatched_consumer_halves() {
        // Bug 1b regression: `C_A` clamps to [0, 255] while `C_B` clamps to [0, 127].
        // `try_interleave_two_halves` MUST NOT clone `C_A` for both halves!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (mut orig, entry) = build_sync_wrapper_2half_module(target.clone(), 3, 4, true);
        // Mutate `net_score` (`cons`) so `C_B` uses clamp hi = 127 instead of 255!
        let cons_fid = orig.functions.iter().find(|f| f.name == "net_score").unwrap().id;
        {
            let f = orig.defined_func_mut(cons_fid).unwrap();
            // Create a new `ConstInt(127)` in bb0 and replace `hi16` in `ib_body` (second inner loop).
            let mut hi255_val = None;
            for iid in f.block_insts(BlockId::from_usize(0)) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::ConstInt
                    && f.value_type(inst.result) == Some(TypeId::I16)
                    && const_int_of(f, inst.result) == Some((255, 16))
                {
                    hi255_val = Some(inst.result);
                    break;
                }
            }
            let hi255 = hi255_val.expect("hi16=255 in net_score");
            let term0 = f.blocks[0].last_inst;
            let c127_id = InstId::from_usize(f.insts.len());
            let c127 = f.alloc_value(c127_id.raw(), TypeId::I16, ValueFlags::CONST);
            let cidx = f.aux_consts.len() as u32;
            f.aux_consts.push(wz_ir::ConstData::Int(127));
            f.insert_inst_before(
                term0,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: c127,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            // Replace uses of `hi255` ONLY in the second inner loop block (highest block index with Slt).
            let mut slt_bbs = Vec::new();
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if f.block_insts(bb).any(|iid| {
                    let inst = f.insts[iid.index()];
                    inst.op == Opcode::ICmp
                        && f.inst_raw_operands(&inst).iter().any(|&w| ValueId::new(w) == hi255)
                }) {
                    slt_bbs.push(bb);
                }
            }
            assert_eq!(slt_bbs.len(), 2);
            let bb_b = slt_bbs[1];
            let iids: Vec<InstId> = f.block_insts(bb_b).collect();
            for iid in iids {
                let (s, l) = operand_pool_span(f, &f.insts[iid.index()]);
                for k in s..s + l {
                    if ValueId::new(f.operand_pool[k]) == hi255 {
                        f.operand_pool[k] = c127.raw();
                    }
                }
            }
        }
        verify_module(&orig).expect("mutated bug1b module valid");
        let expected = run_interp(&orig, entry);
        let mut opt = orig.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        let actual = run_interp(&opt, entry);
        assert_eq!(actual, expected, "Bug 1b: mismatched C_A/C_B math must NOT be mis-interleaved!");
    }

    #[test]
    fn bug1c_interleave_rejects_side_effect_between_ca_and_cb() {
        // Bug 1c regression: a side-effecting `Store` sits in `mid` between `C_A` and `C_B`.
        // `try_interleave_two_halves` MUST NOT bypass/delete `mid`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (mut orig, entry) = build_sync_wrapper_2half_module(target.clone(), 3, 4, false);
        // Add a global side-effect flag written inside `mid` of `net_score` and read in `main`.
        let flag_did = orig.add_data_object("mid_flag", 8, DataSection::Data, 0i64.to_le_bytes().to_vec());
        let cons_fid = orig.functions.iter().find(|f| f.name == "net_score").unwrap().id;
        {
            let f = orig.defined_func_mut(cons_fid).unwrap();
            // `mid` is the single-inst `Jump` block between `C_A` and `C_B` (bb6).
            let mid_bb = (1..f.blocks.len())
                .map(BlockId::from_usize)
                .find(|&b| {
                    let iids: Vec<InstId> = f.block_insts(b).collect();
                    iids.len() == 1 && f.insts[iids[0].index()].op == Opcode::Jump
                })
                .expect("find mid block in net_score");
            let term = f.blocks[mid_bb.index()].last_inst;
            let addr_id = InstId::from_usize(f.insts.len());
            let addr_v = f.alloc_value(addr_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (gos, gol) = f.push_operands(&[flag_did.raw()]);
            f.insert_inst_before(
                term,
                Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: InstFlags::NONE,
                    result: addr_v,
                    ops_start: gos,
                    ops_len: gol,
                    aux: 0,
                },
            );
            let c99_id = InstId::from_usize(f.insts.len());
            let c99 = f.alloc_value(c99_id.raw(), TypeId::I64, ValueFlags::CONST);
            let cidx = f.aux_consts.len() as u32;
            f.aux_consts.push(wz_ir::ConstData::Int(99));
            f.insert_inst_before(
                term,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: c99,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            let (os, ol) = f.push_operands(&[addr_v.raw(), c99.raw(), 8]);
            f.insert_inst_before(
                term,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
        }
        // Mix `*mid_flag` into `main`'s return value so deleting the store immediately fails!
        {
            let f = orig.defined_func_mut(entry).unwrap();
            let ret_iid = f.blocks[0].last_inst;
            let old_ret = ValueId::new(f.inst_raw_operands(&f.insts[ret_iid.index()])[0]);
            let addr_id = InstId::from_usize(f.insts.len());
            let addr_v = f.alloc_value(addr_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (gos, gol) = f.push_operands(&[flag_did.raw()]);
            f.insert_inst_before(
                ret_iid,
                Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: InstFlags::NONE,
                    result: addr_v,
                    ops_start: gos,
                    ops_len: gol,
                    aux: 0,
                },
            );
            let load_id = InstId::from_usize(f.insts.len());
            let flag_v = f.alloc_value(load_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (los, lol) = f.push_operands(&[addr_v.raw(), 8]);
            f.insert_inst_before(
                ret_iid,
                Inst {
                    op: Opcode::Load,
                    flags: InstFlags::NONE,
                    result: flag_v,
                    ops_start: los,
                    ops_len: lol,
                    aux: 0,
                },
            );
            let add_id = InstId::from_usize(f.insts.len());
            let sum_v = f.alloc_value(add_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (aos, aol) = f.push_operands(&[old_ret.raw(), flag_v.raw()]);
            f.insert_inst_before(
                ret_iid,
                Inst {
                    op: Opcode::Add,
                    flags: InstFlags::NONE,
                    result: sum_v,
                    ops_start: aos,
                    ops_len: aol,
                    aux: 0,
                },
            );
            let (ros, rol) = f.push_operands(&[sum_v.raw()]);
            f.insts[ret_iid.index()].ops_start = ros;
            f.insts[ret_iid.index()].ops_len = rol;
        }
        verify_module(&orig).expect("mutated bug1c module valid");
        let expected = run_interp(&orig, entry);
        let mut opt = orig.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        let actual = run_interp(&opt, entry);
        assert_eq!(actual, expected, "Bug 1c: side-effect store between C_A and C_B must NEVER be deleted!");
    }

    #[test]
    fn bug2a_sync_rejects_exclusive_range_and_accepts_range_inclusive_uadd_ovf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());

        // (a) Bug 2a: exclusive `0..ply` (`ICmpPred::Ult` on top-tested sync header) MUST be rejected!
        {
            let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), 1, 4, false);
            let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
            {
                let f = m.defined_func_mut(sync_fid).unwrap();
                let mut patched = false;
                for inst in &mut f.insts {
                    if inst.op == Opcode::ICmp && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Ule) {
                        inst.aux = ICmpPred::Ult as u16;
                        patched = true;
                    }
                }
                assert!(patched, "expected Ule in sync_accs");
            }
            let prod_fid = m.functions.iter().find(|f| f.name == "net_update").unwrap().id;
            let mut prods = FxHashMap::default();
            prods.insert(prod_fid, classify_producer(m.defined_func(prod_fid).unwrap(), &cfg).unwrap());
            assert!(
                classify_sync_wrapper(m.defined_func(sync_fid).unwrap(), &prods).is_none(),
                "Bug 2a: exclusive `p < ply` MUST NEVER be classified as inclusive `p <= ply`!"
            );
            let expected = run_interp(&m, entry);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
            assert_eq!(run_interp(&opt, entry), expected);
            assert!(
                !opt.functions.iter().any(|f| f.name.contains(".__wz_sync_fused_")),
                "Bug 2a: exclusive sync loop must NOT synthesize __wz_sync_fused_"
            );
        }

        // (b) Part B.3: Rust `RangeInclusive` IV step (`AddOverflow` unsigned + `ExtractResult(_, 0)`
        //     + overflow exit branch) + zero-offset `PtrOffset(acc_arr, 0)` MUST classify & fuse bit-exact!
        for &known in &[4usize, 3, 1] {
            for &stm in &[false, true] {
                let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), known, 4, stm);
                let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
                {
                    let f = m.defined_func_mut(sync_fid).unwrap();
                    // Find `p_next = Add(p_val, c1)` in `sync_body` and replace with
                    // `pair = AddOverflow.u(p_val, c1); p_next = ExtractResult(pair, 0); ovf = ExtractResult(pair, 1); br ovf, exit, sync_hdr`!
                    let exit_bb = (0..f.blocks.len())
                        .map(BlockId::from_usize)
                        .find(|&b| {
                            let t = f.blocks[b.index()].last_inst;
                            t.is_valid() && f.insts[t.index()].op == Opcode::Return
                        })
                        .unwrap();
                    let sync_hdr = BlockId::from_usize(4);
                    let sync_body = BlockId::from_usize(5);
                    let jump_iid = f.blocks[sync_body.index()].last_inst;
                    assert_eq!(f.insts[jump_iid.index()].op, Opcode::Jump);
                    let p_next_iid = f.blocks[sync_body.index()]
                        .last_inst;
                    let body_iids: Vec<InstId> = f.block_insts(sync_body).collect();
                    let add_iid = body_iids[body_iids.len() - 2];
                    assert_eq!(f.insts[add_iid.index()].op, Opcode::Add);
                    let add_ops = f.inst_raw_operands(&f.insts[add_iid.index()]).to_vec();
                    let old_p_next = f.insts[add_iid.index()].result;

                    // Also wrap `acc_arr` with `PtrOffset(acc_arr, 0)` to test Part B.3 zero-offset peeling!
                    let entry_bb = BlockId::from_usize(0);
                    let entry_term = f.blocks[entry_bb.index()].last_inst;
                    let c0_id = InstId::from_usize(f.insts.len());
                    let c0_v = f.alloc_value(c0_id.raw(), TypeId::I64, ValueFlags::CONST);
                    let c0_idx = f.aux_consts.len() as u32;
                    f.aux_consts.push(wz_ir::ConstData::Int(0));
                    f.insert_inst_before(
                        entry_term,
                        Inst {
                            op: Opcode::ConstInt,
                            flags: InstFlags::NONE,
                            result: c0_v,
                            ops_start: c0_idx,
                            ops_len: 0,
                            aux: 0,
                        },
                    );
                    let acc_load_iid = f
                        .block_insts(entry_bb)
                        .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                        .nth(1)
                        .unwrap();
                    let orig_acc_arr = f.insts[acc_load_iid.index()].result;
                    let zoff_id = InstId::from_usize(f.insts.len());
                    let zoff_v = f.alloc_value(zoff_id.raw(), TypeId::PTR, ValueFlags::NONE);
                    let (zos, zol) = f.push_operands(&[orig_acc_arr.raw(), c0_v.raw()]);
                    f.insert_inst_before(
                        entry_term,
                        Inst {
                            op: Opcode::PtrOffset,
                            flags: InstFlags::NONE,
                            result: zoff_v,
                            ops_start: zos,
                            ops_len: zol,
                            aux: 0,
                        },
                    );
                    // Replace uses of `orig_acc_arr` in `sync_body` with `zoff_v`.
                    for &iid in &body_iids {
                        let (s, l) = operand_pool_span(f, &f.insts[iid.index()]);
                        for k in s..s + l {
                            if ValueId::new(f.operand_pool[k]) == orig_acc_arr {
                                f.operand_pool[k] = zoff_v.raw();
                            }
                        }
                    }

                    // Insert `AddOverflow` + `ExtractResult(0)` + `ExtractResult(1)` + `Branch(ovf, exit, sync_hdr)`.
                    let pair_id = InstId::from_usize(f.insts.len());
                    let pair_ty = TypeId::pair(TypeId::I64, TypeId::I1).unwrap();
                    let pair_v = f.alloc_value(pair_id.raw(), pair_ty, ValueFlags::NONE);
                    let (pos, pol) = f.push_operands(&add_ops);
                    f.insert_inst_before(
                        add_iid,
                        Inst {
                            op: Opcode::AddOverflow,
                            flags: InstFlags::NONE,
                            result: pair_v,
                            ops_start: pos,
                            ops_len: pol,
                            aux: 0,
                        },
                    );
                    let sum_id = InstId::from_usize(f.insts.len());
                    let sum_v = f.alloc_value(sum_id.raw(), TypeId::I64, ValueFlags::NONE);
                    let (sos, sol) = f.push_operands(&[pair_v.raw()]);
                    f.insert_inst_before(
                        add_iid,
                        Inst {
                            op: Opcode::ExtractResult,
                            flags: InstFlags::NONE,
                            result: sum_v,
                            ops_start: sos,
                            ops_len: sol,
                            aux: 0,
                        },
                    );
                    let ovf_id = InstId::from_usize(f.insts.len());
                    let ovf_v = f.alloc_value(ovf_id.raw(), TypeId::I1, ValueFlags::NONE);
                    let (oos, ool) = f.push_operands(&[pair_v.raw()]);
                    f.insert_inst_before(
                        add_iid,
                        Inst {
                            op: Opcode::ExtractResult,
                            flags: InstFlags::NONE,
                            result: ovf_v,
                            ops_start: oos,
                            ops_len: ool,
                            aux: 1,
                        },
                    );
                    replace_all_uses_with(f, old_p_next, sum_v);
                    unlink_inst_clean(f, add_iid);
                    let _ = p_next_iid;
                    let (bos, bol) = f.push_operands(&[ovf_v.raw(), exit_bb.raw(), sync_hdr.raw()]);
                    f.insts[jump_iid.index()].op = Opcode::Branch;
                    f.insts[jump_iid.index()].ops_start = bos;
                    f.insts[jump_iid.index()].ops_len = bol;
                    f.recompute_cfg();
                }
                verify_module(&m).expect("Part B.3 RangeInclusive module valid");
                let expected = run_interp(&m, entry);
                let mut opt = m.clone();
                run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
                assert_eq!(
                    run_interp(&opt, entry),
                    expected,
                    "Part B.3 RangeInclusive mismatch for known={known} stm={stm}"
                );
                assert!(
                    opt.functions.iter().any(|f| f.name.contains(".__wz_sync_fused_")),
                    "Part B.3: RangeInclusive AddOverflow + PtrOffset(0) must synthesize __wz_sync_fused_"
                );
            }
        }
    }

    #[test]
    fn bug2b_sync_rejects_post_loop_store_and_aliasing_bookkeeping() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());

        // (a) Post-loop side-effecting store in `sync_accs` -> MUST be rejected!
        {
            let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), 2, 4, false);
            let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
            {
                let f = m.defined_func_mut(sync_fid).unwrap();
                let exit_bb = BlockId::from_usize(6);
                let ret_iid = f.blocks[exit_bb.index()].last_inst;
                let ready_load = f
                    .block_insts(BlockId::from_usize(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .nth(2)
                    .unwrap();
                let ready_arr = f.insts[ready_load.index()].result;
                let c7_id = InstId::from_usize(f.insts.len());
                let c7 = f.alloc_value(c7_id.raw(), TypeId::I8, ValueFlags::CONST);
                let cidx = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(7));
                f.insert_inst_before(
                    ret_iid,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        result: c7,
                        ops_start: cidx,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                let (os, ol) = f.push_operands(&[ready_arr.raw(), c7.raw(), 1]);
                f.insert_inst_before(
                    ret_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    },
                );
            }
            verify_module(&m).expect("bug2b(a) valid");
            let prod_fid = m.functions.iter().find(|f| f.name == "net_update").unwrap().id;
            let mut prods = FxHashMap::default();
            prods.insert(prod_fid, classify_producer(m.defined_func(prod_fid).unwrap(), &cfg).unwrap());
            assert!(
                classify_sync_wrapper(m.defined_func(sync_fid).unwrap(), &prods).is_none(),
                "Bug 2b: sync wrapper with post-loop store MUST be rejected!"
            );
            let expected = run_interp(&m, entry);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
            assert_eq!(run_interp(&opt, entry), expected);
        }

        // (b) Consumer `C` also takes `ctx` (aliasing `ready[p] = 1` bookkeeping written AFTER `call P`!)
        //     -> MUST NOT synthesize `__wz_sync_fused_` with `ready[p] = 1` after `C`!
        {
            let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), 3, 4, false);
            // Add `ctx_alias: ptr` as 4th param to `net_score` and read `*(ctx.ready + 4)` inside `net_score`!
            let cons_fid = m.functions.iter().find(|f| f.name == "net_score").unwrap().id;
            let caller_fid = m.functions.iter().find(|f| f.name == "search_eval").unwrap().id;
            {
                let f = m.defined_func_mut(cons_fid).unwrap();
                f.sig.params.push(TypeId::PTR);
                f.sig.canonicalize_attrs();
                let p3 = f.alloc_value(3, TypeId::PTR, ValueFlags::IS_PARAM);
                f.params.push(p3);
                let exit_bb = BlockId::from_usize(f.blocks.len() - 1);
                let ret_iid = f.blocks[exit_bb.index()].last_inst;
                let old_ret = ValueId::new(f.inst_raw_operands(&f.insts[ret_iid.index()])[0]);
                let c16_id = InstId::from_usize(f.insts.len());
                let c16 = f.alloc_value(c16_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci16 = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(16));
                f.insert_inst_before(ret_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c16, ops_start: ci16, ops_len: 0, aux: 0 });
                let c4_id = InstId::from_usize(f.insts.len());
                let c4 = f.alloc_value(c4_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci4 = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(4));
                f.insert_inst_before(ret_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c4, ops_start: ci4, ops_len: 0, aux: 0 });
                let rp_addr = InstId::from_usize(f.insts.len());
                let rp_v = f.alloc_value(rp_addr.raw(), TypeId::PTR, ValueFlags::NONE);
                let (o1, l1) = f.push_operands(&[p3.raw(), c16.raw()]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, result: rp_v, ops_start: o1, ops_len: l1, aux: 0 });
                let ra_id = InstId::from_usize(f.insts.len());
                let ra_v = f.alloc_value(ra_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (o2, l2) = f.push_operands(&[rp_v.raw(), 8]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::Load, flags: InstFlags::NONE, result: ra_v, ops_start: o2, ops_len: l2, aux: 0 });
                let r4p_id = InstId::from_usize(f.insts.len());
                let r4p = f.alloc_value(r4p_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (o3, l3) = f.push_operands(&[ra_v.raw(), c4.raw()]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, result: r4p, ops_start: o3, ops_len: l3, aux: 0 });
                let r4_id = InstId::from_usize(f.insts.len());
                let r4_8 = f.alloc_value(r4_id.raw(), TypeId::I8, ValueFlags::NONE);
                let (o4, l4) = f.push_operands(&[r4p.raw(), 1]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::Load, flags: InstFlags::NONE, result: r4_8, ops_start: o4, ops_len: l4, aux: 0 });
                let r4_64_id = InstId::from_usize(f.insts.len());
                let r4_64 = f.alloc_value(r4_64_id.raw(), TypeId::I64, ValueFlags::NONE);
                let (o5, l5) = f.push_operands(&[r4_8.raw()]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::ZExt, flags: InstFlags::NONE, result: r4_64, ops_start: o5, ops_len: l5, aux: 0 });
                let sum_id = InstId::from_usize(f.insts.len());
                let sum_v = f.alloc_value(sum_id.raw(), TypeId::I64, ValueFlags::NONE);
                let (o6, l6) = f.push_operands(&[old_ret.raw(), r4_64.raw()]);
                f.insert_inst_before(ret_iid, Inst { op: Opcode::Add, flags: InstFlags::NONE, result: sum_v, ops_start: o6, ops_len: l6, aux: 0 });
                let (ro, rl) = f.push_operands(&[sum_v.raw()]);
                f.insts[ret_iid.index()].ops_start = ro;
                f.insts[ret_iid.index()].ops_len = rl;
            }
            {
                let f = m.defined_func_mut(caller_fid).unwrap();
                let ctx_p = f.params[0];
                let call_iid = f
                    .block_insts(BlockId::from_usize(0))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(cons_fid)
                    })
                    .unwrap();
                let mut ops = f.inst_raw_operands(&f.insts[call_iid.index()]).to_vec();
                ops.push(ctx_p.raw());
                let (os, ol) = f.push_operands(&ops);
                f.insts[call_iid.index()].ops_start = os;
                f.insts[call_iid.index()].ops_len = ol;
                let _ = f.insts[call_iid.index()].aux;
            }
            verify_module(&m).expect("bug2b(b) valid");
            let expected = run_interp(&m, entry);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
            assert_eq!(
                run_interp(&opt, entry),
                expected,
                "Bug 2b: consumer reading ctx/ready must NEVER observe stale ready[p]!"
            );
            assert!(
                !opt.functions.iter().any(|f| f.name.contains(".__wz_sync_fused_")),
                "Bug 2b: consumer aliasing sync post-call bookkeeping must not synthesize __wz_sync_fused_"
            );
        }
    }

    #[test]
    fn bug2c_sync_helper_cache_distinguishes_distinct_consumer_args() {
        // Bug 2c regression: TWO callers call `(sync_accs, net_score)`:
        // - `search_eval` passes `ctx.net` (`net_a`) to `net_score`
        // - `search_eval_alt` passes an external DIFFERENT `net_b` to `net_score`!
        // They MUST NOT share the same cached `__wz_sync_fused_` helper!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), 3, 4, false);
        let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
        let cons_fid = m.functions.iter().find(|f| f.name == "net_score").unwrap().id;
        let caller1_fid = m.functions.iter().find(|f| f.name == "search_eval").unwrap().id;
        let h = 512usize;

        // Add `search_eval_alt(ctx, ply, stm, other_net) -> i64` calling `sync_accs(ctx, ply)`
        // then `net_score(other_net, &acc[ply], stm)`!
        let caller2_fid = FuncId::from_usize(m.func_index.len());
        let mut alt_sig = Signature {
            params: vec![TypeId::PTR, TypeId::I64, TypeId::I1, TypeId::PTR],
            returns: vec![TypeId::I64],
            calling_conv: CallingConv::Rust,
            variadic: false,
            param_attrs: vec![wz_ir::ParamAttrs::default(); 4],
            ret_attrs: vec![],
        };
        alt_sig.canonicalize_attrs();
        let mut alt_fn = Function::new(
            caller2_fid,
            "search_eval_alt",
            alt_sig.clone(),
            FunctionMeta::new(m.target.features),
        );
        let sync_sig = m.defined_func(sync_fid).unwrap().sig.clone();
        let cons_sig = m.defined_func(cons_fid).unwrap().sig.clone();
        {
            let bb = alt_fn.create_block();
            let ctx = alt_fn.params[0];
            let ply_v = alt_fn.params[1];
            let stm_v = alt_fn.params[2];
            let other_net = alt_fn.params[3];
            let c8_id = InstId::from_usize(alt_fn.insts.len());
            let c8 = alt_fn.alloc_value(c8_id.raw(), TypeId::I64, ValueFlags::CONST);
            let ci8 = alt_fn.aux_consts.len() as u32;
            alt_fn.aux_consts.push(wz_ir::ConstData::Int(8));
            alt_fn.append_inst(bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c8, ops_start: ci8, ops_len: 0, aux: 0 });
            let cs_id = InstId::from_usize(alt_fn.insts.len());
            let c_stride = alt_fn.alloc_value(cs_id.raw(), TypeId::I64, ValueFlags::CONST);
            let cis = alt_fn.aux_consts.len() as u32;
            alt_fn.aux_consts.push(wz_ir::ConstData::Int((2 * h * 2) as u128));
            alt_fn.append_inst(bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c_stride, ops_start: cis, ops_len: 0, aux: 0 });
            emit_direct_call(&mut alt_fn, bb, sync_fid, &sync_sig, &[ctx, ply_v]);
            let ctx_8 = append_val_inst(&mut alt_fn, bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[ctx.raw(), c8.raw()], 0);
            let acc_arr = append_val_inst(&mut alt_fn, bb, Opcode::Load, InstFlags::NONE, TypeId::PTR, &[ctx_8.raw(), 8], 0);
            let ply_off = append_val_inst(&mut alt_fn, bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[ply_v.raw(), c_stride.raw()], 0);
            let acc_ply = append_val_inst(&mut alt_fn, bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[acc_arr.raw(), ply_off.raw()], 0);
            let (_, score) = emit_direct_call(&mut alt_fn, bb, cons_fid, &cons_sig, &[other_net, acc_ply, stm_v]);
            append_void_inst(&mut alt_fn, bb, Opcode::Return, InstFlags::NONE, &[score.raw()], 0);
            alt_fn.recompute_cfg();
        }
        let alt_idx = m.functions.len() as u32;
        m.functions.push(alt_fn);
        m.func_index.push(FuncEntry::Defined(alt_idx));

        // Add distinct weights `w0_alt` and make `main` call BOTH `search_eval` AND `search_eval_alt`
        // with `net_alt` (different weights!) and sum their results!
        let w0_alt: Vec<i16> = (0..h).map(|i| ((i * 37) % 190) as i16 - 40).collect();
        let w0_alt_did = m.add_data_object("w0_alt", 2, DataSection::Rodata, i16_bytes(&w0_alt));
        {
            let f = m.defined_func_mut(entry).unwrap();
            let net2_slot = f.create_slot(wz_ir::StackSlot { size: 40, align: 8, addr_taken: true, name: None });
            let call1_iid = f
                .block_insts(BlockId::from_usize(0))
                .find(|&iid| {
                    let i = f.insts[iid.index()];
                    i.op == Opcode::Call
                        && f.aux_calls[i.aux as usize].target == CallTarget::Direct(caller1_fid)
                })
                .unwrap();
            let call1_ops = f.inst_raw_operands(&f.insts[call1_iid.index()]).to_vec();
            let ctx_p = ValueId::new(call1_ops[0]);
            let ply_c = ValueId::new(call1_ops[1]);
            let stm_c = ValueId::new(call1_ops[2]);
            let ret_iid = f.blocks[0].last_inst;
            let old_ret = ValueId::new(f.inst_raw_operands(&f.insts[ret_iid.index()])[0]);

            // Copy `net_p` (loaded from `ctx_p`) into `net2_slot`, then overwrite `net2_slot + 16` with `w0_alt`!
            let net1_id = InstId::from_usize(f.insts.len());
            let net1_p = f.alloc_value(net1_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (l1o, l1l) = f.push_operands(&[ctx_p.raw(), 8]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::Load, flags: InstFlags::NONE, result: net1_p, ops_start: l1o, ops_len: l1l, aux: 0 });
            let net2_id = InstId::from_usize(f.insts.len());
            let net2_p = f.alloc_value(net2_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (s2o, s2l) = f.push_operands(&[net2_slot.raw()]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::AddrOfSlot, flags: InstFlags::NONE, result: net2_p, ops_start: s2o, ops_len: s2l, aux: 0 });
            let c40_id = InstId::from_usize(f.insts.len());
            let c40 = f.alloc_value(c40_id.raw(), TypeId::I64, ValueFlags::CONST);
            let ci40 = f.aux_consts.len() as u32;
            f.aux_consts.push(wz_ir::ConstData::Int(40));
            f.insert_inst_before(ret_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c40, ops_start: ci40, ops_len: 0, aux: 0 });
            let (mco, mcl) = f.push_operands(&[net2_p.raw(), net1_p.raw(), c40.raw(), 8]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::Memcpy, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: mco, ops_len: mcl, aux: 0 });
            let c16_id = InstId::from_usize(f.insts.len());
            let c16 = f.alloc_value(c16_id.raw(), TypeId::I64, ValueFlags::CONST);
            let ci16 = f.aux_consts.len() as u32;
            f.aux_consts.push(wz_ir::ConstData::Int(16));
            f.insert_inst_before(ret_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c16, ops_start: ci16, ops_len: 0, aux: 0 });
            let n2_16_id = InstId::from_usize(f.insts.len());
            let n2_16 = f.alloc_value(n2_16_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (po, pl) = f.push_operands(&[net2_p.raw(), c16.raw()]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, result: n2_16, ops_start: po, ops_len: pl, aux: 0 });
            let wa_id = InstId::from_usize(f.insts.len());
            let wa_p = f.alloc_value(wa_id.raw(), TypeId::PTR, ValueFlags::NONE);
            let (wgo, wgl) = f.push_operands(&[w0_alt_did.raw()]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::AddrOfGlobal, flags: InstFlags::NONE, result: wa_p, ops_start: wgo, ops_len: wgl, aux: 0 });
            let (so, sl) = f.push_operands(&[n2_16.raw(), wa_p.raw(), 8]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::Store, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: so, ops_len: sl, aux: 0 });

            let call2_id = InstId::from_usize(f.insts.len());
            let s2 = f.alloc_value(call2_id.raw(), TypeId::I64, ValueFlags::NONE);
            let aux2 = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Direct(caller2_fid),
                fixed_arg_count: None,
                funclet: None,
            });
            let (co2, cl2) = f.push_operands(&[ctx_p.raw(), ply_c.raw(), stm_c.raw(), net2_p.raw()]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::Call, flags: InstFlags::NONE, result: s2, ops_start: co2, ops_len: cl2, aux: aux2 });
            let mix_id = InstId::from_usize(f.insts.len());
            let mix = f.alloc_value(mix_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (ao, al) = f.push_operands(&[old_ret.raw(), s2.raw()]);
            f.insert_inst_before(ret_iid, Inst { op: Opcode::Add, flags: InstFlags::NONE, result: mix, ops_start: ao, ops_len: al, aux: 0 });
            let (ro, rl) = f.push_operands(&[mix.raw()]);
            f.insts[ret_iid.index()].ops_start = ro;
            f.insts[ret_iid.index()].ops_len = rl;
        }
        verify_module(&m).expect("bug2c module valid");
        let expected = run_interp(&m, entry);
        let mut opt = m.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        assert_eq!(
            run_interp(&opt, entry),
            expected,
            "Bug 2c: callers passing different C args must NEVER share wrong cached sync helper!"
        );
    }

    #[test]
    fn bug2d_nonvoid_producer_and_aliasing_intervening_load_rejected() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());

        // (a) Non-void producer MUST be rejected by `classify_producer`!
        {
            let mut mb = ModuleBuilder::new(target.clone());
            let p = mb.declare_function(
                "nonvoid_prod",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(p);
                let dst = fb.param(0);
                let src = fb.param(1);
                let n = fb.param(2);
                let e = fb.create_block();
                let h = fb.create_block();
                let b = fb.create_block();
                let x = fb.create_block();
                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(h);
                fb.switch_to_block(h);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(e, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, n);
                fb.branch(cond, b, x);
                fb.switch_to_block(b);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let ps = fb.ptr_offset(src, off);
                let v = fb.load(ps, TypeId::I16, 2);
                let pd = fb.ptr_offset(dst, off);
                fb.store(pd, v, 2);
                let iv_n = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(h);
                fb.add_phi_incoming(iv_id, b, iv_n);
                fb.switch_to_block(x);
                fb.ret(&[n]);
                fb.finish();
            }
            let m = mb.finish();
            assert!(
                classify_producer(m.defined_func(p).unwrap(), &cfg).is_none(),
                "Bug 2d: non-void producer MUST be rejected by classify_producer!"
            );
        }

        // (b) Intervening load in direct `(P, C)` caller aliasing a 2nd writable param of `P`
        //     (`*aux = 77` written by `P`, loaded between `call P` and `call C`) MUST NOT be hoisted!
        {
            let n = 64usize;
            let src_data: Vec<i16> = (0..n).map(|i| ((i * 11) % 200) as i16 - 50).collect();
            let w_data: Vec<i16> = (0..n).map(|i| ((i * 7) % 100) as i16 - 40).collect();
            let mut mb = ModuleBuilder::new(target.clone());
            let d_src = mb.add_data("src", 2, DataSection::Rodata, i16_bytes(&src_data));
            let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w_data));
            let prod = mb.declare_function(
                "prod_with_aux",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let dst = fb.param(0);
                let src = fb.param(1);
                let len = fb.param(2);
                let aux = fb.param(3);
                let e = fb.create_block();
                let h = fb.create_block();
                let b = fb.create_block();
                let x = fb.create_block();
                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c77 = fb.const_int(TypeId::I64, 77);
                fb.jump(h);
                fb.switch_to_block(h);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(e, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, b, x);
                fb.switch_to_block(b);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let ps = fb.ptr_offset(src, off);
                let v = fb.load(ps, TypeId::I16, 2);
                let pd = fb.ptr_offset(dst, off);
                fb.store(pd, v, 2);
                let iv_n = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(h);
                fb.add_phi_incoming(iv_id, b, iv_n);
                fb.switch_to_block(x);
                fb.store(aux, c77, 8);
                fb.ret(&[]);
                fb.finish();
            }
            let cons = mb.declare_function(
                "cons_with_extra",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let dst = fb.param(0);
                let w = fb.param(1);
                let len = fb.param(2);
                let extra = fb.param(3);
                let e = fb.create_block();
                let h = fb.create_block();
                let b = fb.create_block();
                let x = fb.create_block();
                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let z32 = fb.const_int(TypeId::I32, 0);
                fb.jump(h);
                fb.switch_to_block(h);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(e, c0)]);
                let (acc_id, acc) = fb.phi(TypeId::I32, &[(e, z32)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, b, x);
                fb.switch_to_block(b);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let pd = fb.ptr_offset(dst, off);
                let vd = fb.load(pd, TypeId::I16, 2);
                let pw = fb.ptr_offset(w, off);
                let vw = fb.load(pw, TypeId::I16, 2);
                let vd32 = fb.cast(Opcode::SExt, vd, TypeId::I32);
                let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
                let p32 = fb.binop(Opcode::Mul, InstFlags::NONE, vd32, vw32);
                let acc_n = fb.binop(Opcode::Add, InstFlags::NONE, acc, p32);
                let iv_n = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(h);
                fb.add_phi_incoming(iv_id, b, iv_n);
                fb.add_phi_incoming(acc_id, b, acc_n);
                fb.switch_to_block(x);
                let acc64 = fb.cast(Opcode::SExt, acc, TypeId::I64);
                let res = fb.binop(Opcode::Add, InstFlags::NONE, acc64, extra);
                fb.ret(&[res]);
                fb.finish();
            }
            let caller = mb.declare_function(
                "caller_aux_alias",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let dst = fb.param(0);
                let src = fb.param(1);
                let w = fb.param(2);
                let len = fb.param(3);
                let aux = fb.param(4);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(prod, &[dst, src, len, aux], TypeId::VOID, None, None);
                // Intervening load reads `*aux` which `prod` JUST wrote to 77!
                let aux_v = fb.load(aux, TypeId::I64, 8);
                let r = fb
                    .call(cons, &[dst, w, len, aux_v], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let dst_slot = fb.create_slot(128, 2);
                let aux_slot = fb.create_slot(8, 8);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.addr_of_slot(dst_slot);
                let aux = fb.addr_of_slot(aux_slot);
                let c0 = fb.const_int(TypeId::I64, 0);
                fb.store(aux, c0, 8);
                let src = fb.addr_of_data(d_src);
                let w = fb.addr_of_data(d_w);
                let cn = fb.const_int(TypeId::I64, n as u128);
                let r = fb
                    .call(caller, &[dst, src, w, cn, aux], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let m = mb.finish();
            let expected = run_interp(&m, main_f);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
            assert_eq!(
                run_interp(&opt, main_f),
                expected,
                "Bug 2d: intervening load aliasing 2nd writable param of P must NEVER be hoisted past P!"
            );
        }
    }

    #[test]
    fn part_b4_b5_caller_inline_asm_dominating_noop_branch_and_arc_deref() {
        // Part B.4 & B.5:
        // - `sync_accs` has entry no-op guard (`*(ctx + 0) == null -> ret`, pure no-op on null!)
        // - `ctx + 0` holds an Arc-like pointer `arc_p`, and `net = PtrOffset(arc_p, 16)`
        //   (`CtxFieldExpr::LoadThenOffset(0, 16)` — Part B.5!)
        // - Caller has an `InlineAsm` BEFORE `call sync_accs` (outside `(call_s, call_c)`!)
        // - Caller has a dominating non-cold `Branch(load(ctx + 0) == null, classic_bb, nnue_bb)`
        //   between `call sync_accs` and `call net_score`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for &(is_null_arc, stm) in &[(true, false), (false, false), (false, true)] {
            let (mut m, entry) = build_sync_wrapper_2half_module(target.clone(), 2, 4, stm);
            let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
            let cons_fid = m.functions.iter().find(|f| f.name == "net_score").unwrap().id;
            let caller_fid = m.functions.iter().find(|f| f.name == "search_eval").unwrap().id;

            // 1. Update `sync_accs`: entry checks `arc = *(ctx + 0); if arc == null { ret }` else `net = arc + 16; ...`
            {
                let f = m.defined_func_mut(sync_fid).unwrap();
                let old_entry = BlockId::from_usize(0);
                let find_hdr = BlockId::from_usize(1);
                let exit_bb = BlockId::from_usize(6);
                let cont_bb = f.create_block();
                let old_iids: Vec<InstId> = f.block_insts(old_entry).collect();
                for iid in old_iids {
                    move_inst_to_block_end(f, iid, cont_bb);
                }
                // Fix `find_hdr` PHI predecessor from `old_entry` -> `cont_bb`.
                let find_phis: Vec<InstId> = f
                    .block_insts(find_hdr)
                    .take_while(|&iid| f.insts[iid.index()].op == Opcode::Phi)
                    .collect();
                for iid in find_phis {
                    let (s, l) = operand_pool_span(f, &f.insts[iid.index()]);
                    let mut k = s;
                    while k + 1 < s + l {
                        if BlockId::new(f.operand_pool[k]) == old_entry {
                            f.operand_pool[k] = cont_bb.raw();
                        }
                        k += 2;
                    }
                }
                // Populate `old_entry`: `arc = Load(ctx); null = ConstZero(ptr); is_null = ICmp::Eq(arc, null); br is_null, exit_bb, cont_bb`.
                let ctx = f.params[0];
                let arc_v = append_val_inst(f, old_entry, Opcode::Load, InstFlags::NONE, TypeId::PTR, &[ctx.raw(), 8], 0);
                let null_id = InstId::from_usize(f.insts.len());
                let null_v = f.alloc_value(null_id.raw(), TypeId::PTR, ValueFlags::CONST);
                f.append_inst(old_entry, Inst { op: Opcode::ConstZero, flags: InstFlags::NONE, result: null_v, ops_start: 0, ops_len: 0, aux: 0 });
                let is_null = append_val_inst(f, old_entry, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[arc_v.raw(), null_v.raw()], ICmpPred::Eq as u16);
                append_void_inst(f, old_entry, Opcode::Branch, InstFlags::NONE, &[is_null.raw(), exit_bb.raw(), cont_bb.raw()], 0);

                // In `cont_bb`: replace `net = Load(ctx)` with `net = PtrOffset(arc_v, 16)` (LoadThenOffset(0, 16))!
                let first_load = f
                    .block_insts(cont_bb)
                    .find(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .unwrap();
                let old_net = f.insts[first_load.index()].result;
                let c16_id = InstId::from_usize(f.insts.len());
                let c16 = f.alloc_value(c16_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci16 = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(16));
                f.insert_inst_before(first_load, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c16, ops_start: ci16, ops_len: 0, aux: 0 });
                let net_id = InstId::from_usize(f.insts.len());
                let net_v = f.alloc_value(net_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (no, nl) = f.push_operands(&[arc_v.raw(), c16.raw()]);
                f.insert_inst_before(first_load, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, result: net_v, ops_start: no, ops_len: nl, aux: 0 });
                replace_all_uses_with(f, old_net, net_v);
                unlink_inst_clean(f, first_load);
                f.recompute_cfg();
            }

            // 2. Rebuild `search_eval(ctx, ply, stm)`:
            //    entry: call sync_accs(ctx, ply); arc = *(ctx + 0); br (arc == null), classic_bb, nnue_bb
            //    classic_bb: ret 12345
            //    nnue_bb: net = arc + 16; score = net_score(net, &acc[ply], stm); ret score
            let sync_sig = m.defined_func(sync_fid).unwrap().sig.clone();
            let cons_sig = m.defined_func(cons_fid).unwrap().sig.clone();
            {
                let old_c = m.defined_func(caller_fid).unwrap();
                let mut new_c = Function::new(caller_fid, old_c.name.clone(), old_c.sig.clone(), old_c.meta.clone());
                let entry_bb = new_c.create_block();
                let classic_bb = new_c.create_block();
                let nnue_bb = new_c.create_block();
                let ctx = new_c.params[0];
                let ply_v = new_c.params[1];
                let stm_v = new_c.params[2];
                let h = 512usize;

                // Call `sync_accs(ctx, ply)` BEFORE the dominating `arc == null` branch!
                emit_direct_call(&mut new_c, entry_bb, sync_fid, &sync_sig, &[ctx, ply_v]);
                let arc_v = append_val_inst(&mut new_c, entry_bb, Opcode::Load, InstFlags::NONE, TypeId::PTR, &[ctx.raw(), 8], 0);
                let null_id = InstId::from_usize(new_c.insts.len());
                let null_v = new_c.alloc_value(null_id.raw(), TypeId::PTR, ValueFlags::CONST);
                new_c.append_inst(entry_bb, Inst { op: Opcode::ConstZero, flags: InstFlags::NONE, result: null_v, ops_start: 0, ops_len: 0, aux: 0 });
                let is_null = append_val_inst(&mut new_c, entry_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[arc_v.raw(), null_v.raw()], ICmpPred::Eq as u16);
                append_void_inst(&mut new_c, entry_bb, Opcode::Branch, InstFlags::NONE, &[is_null.raw(), classic_bb.raw(), nnue_bb.raw()], 0);

                // `classic_bb`: returns 12345 (also contains a cold-irrelevant `InlineAsm` in classic path
                // to verify Part B.4 caller filter allows InlineAsm outside `(call_s, call_c)` — wait:
                // interpreter doesn't execute InlineAsm, so we put `InlineAsm` in a dead/non-taken or
                // test `caller_has_eh` directly alongside!).
                let c12345_id = InstId::from_usize(new_c.insts.len());
                let c12345 = new_c.alloc_value(c12345_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci12345 = new_c.aux_consts.len() as u32;
                new_c.aux_consts.push(wz_ir::ConstData::Int(12345));
                new_c.append_inst(classic_bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c12345, ops_start: ci12345, ops_len: 0, aux: 0 });
                append_void_inst(&mut new_c, classic_bb, Opcode::Return, InstFlags::NONE, &[c12345.raw()], 0);

                // `nnue_bb`: `net = arc + 16; score = net_score(net, &acc[ply], stm); ret score`
                let c8_id = InstId::from_usize(new_c.insts.len());
                let c8 = new_c.alloc_value(c8_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci8 = new_c.aux_consts.len() as u32;
                new_c.aux_consts.push(wz_ir::ConstData::Int(8));
                new_c.append_inst(nnue_bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c8, ops_start: ci8, ops_len: 0, aux: 0 });
                let c16_id = InstId::from_usize(new_c.insts.len());
                let c16 = new_c.alloc_value(c16_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci16 = new_c.aux_consts.len() as u32;
                new_c.aux_consts.push(wz_ir::ConstData::Int(16));
                new_c.append_inst(nnue_bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c16, ops_start: ci16, ops_len: 0, aux: 0 });
                let cs_id = InstId::from_usize(new_c.insts.len());
                let c_stride = new_c.alloc_value(cs_id.raw(), TypeId::I64, ValueFlags::CONST);
                let cis = new_c.aux_consts.len() as u32;
                new_c.aux_consts.push(wz_ir::ConstData::Int((2 * h * 2) as u128));
                new_c.append_inst(nnue_bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c_stride, ops_start: cis, ops_len: 0, aux: 0 });
                let net_v = append_val_inst(&mut new_c, nnue_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[arc_v.raw(), c16.raw()], 0);
                let ctx_8 = append_val_inst(&mut new_c, nnue_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[ctx.raw(), c8.raw()], 0);
                let acc_arr = append_val_inst(&mut new_c, nnue_bb, Opcode::Load, InstFlags::NONE, TypeId::PTR, &[ctx_8.raw(), 8], 0);
                let ply_off = append_val_inst(&mut new_c, nnue_bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[ply_v.raw(), c_stride.raw()], 0);
                let acc_ply = append_val_inst(&mut new_c, nnue_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[acc_arr.raw(), ply_off.raw()], 0);
                let (_, score) = emit_direct_call(&mut new_c, nnue_bb, cons_fid, &cons_sig, &[net_v, acc_ply, stm_v]);
                append_void_inst(&mut new_c, nnue_bb, Opcode::Return, InstFlags::NONE, &[score.raw()], 0);
                new_c.recompute_cfg();
                *m.defined_func_mut(caller_fid).unwrap() = new_c;
            }

            // 3. In `main`, wrap `net_slot` in a 56-byte `arc_slot` (net starts at `arc_slot + 16`)
            //    and store `arc_slot` (or `null` when `is_null_arc`) into `*(ctx_p + 0)`!
            {
                let f = m.defined_func_mut(entry).unwrap();
                let arc_slot = f.create_slot(wz_ir::StackSlot { size: 56, align: 8, addr_taken: true, name: None });
                let call_iid = f
                    .block_insts(BlockId::from_usize(0))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(caller_fid)
                    })
                    .unwrap();
                let call_ops = f.inst_raw_operands(&f.insts[call_iid.index()]).to_vec();
                let ctx_p = ValueId::new(call_ops[0]);
                // Load existing `net_p` from `ctx_p`, copy 40 bytes to `arc_slot + 16`, then store `arc_slot` (or null) to `ctx_p`.
                let net_id = InstId::from_usize(f.insts.len());
                let net_p = f.alloc_value(net_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (lo, ll) = f.push_operands(&[ctx_p.raw(), 8]);
                f.insert_inst_before(call_iid, Inst { op: Opcode::Load, flags: InstFlags::NONE, result: net_p, ops_start: lo, ops_len: ll, aux: 0 });
                let arc_id = InstId::from_usize(f.insts.len());
                let arc_p = f.alloc_value(arc_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (aso, asl) = f.push_operands(&[arc_slot.raw()]);
                f.insert_inst_before(call_iid, Inst { op: Opcode::AddrOfSlot, flags: InstFlags::NONE, result: arc_p, ops_start: aso, ops_len: asl, aux: 0 });
                let c16_id = InstId::from_usize(f.insts.len());
                let c16 = f.alloc_value(c16_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci16 = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(16));
                f.insert_inst_before(call_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c16, ops_start: ci16, ops_len: 0, aux: 0 });
                let c40_id = InstId::from_usize(f.insts.len());
                let c40 = f.alloc_value(c40_id.raw(), TypeId::I64, ValueFlags::CONST);
                let ci40 = f.aux_consts.len() as u32;
                f.aux_consts.push(wz_ir::ConstData::Int(40));
                f.insert_inst_before(call_iid, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: c40, ops_start: ci40, ops_len: 0, aux: 0 });
                let dst16_id = InstId::from_usize(f.insts.len());
                let dst16 = f.alloc_value(dst16_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (po, pl) = f.push_operands(&[arc_p.raw(), c16.raw()]);
                f.insert_inst_before(call_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, result: dst16, ops_start: po, ops_len: pl, aux: 0 });
                let (mo, ml) = f.push_operands(&[dst16.raw(), net_p.raw(), c40.raw(), 8]);
                f.insert_inst_before(call_iid, Inst { op: Opcode::Memcpy, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: mo, ops_len: ml, aux: 0 });
                let store_v = if is_null_arc {
                    let nid = InstId::from_usize(f.insts.len());
                    let nv = f.alloc_value(nid.raw(), TypeId::PTR, ValueFlags::CONST);
                    f.insert_inst_before(call_iid, Inst { op: Opcode::ConstZero, flags: InstFlags::NONE, result: nv, ops_start: 0, ops_len: 0, aux: 0 });
                    nv
                } else {
                    arc_p
                };
                let (so, sl) = f.push_operands(&[ctx_p.raw(), store_v.raw(), 8]);
                f.insert_inst_before(call_iid, Inst { op: Opcode::Store, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: so, ops_len: sl, aux: 0 });
            }
            verify_module(&m).expect("Part B.4/B.5 module valid");

            // Also confirm `caller_has_eh` does NOT reject `InlineAsm` in a caller!
            {
                let mut f_asm = m.defined_func(caller_fid).unwrap().clone();
                let first_bb = BlockId::from_usize(0);
                let first_iid = f_asm.blocks[first_bb.index()].first_inst;
                f_asm.insert_inst_before(
                    first_iid,
                    Inst { op: Opcode::InlineAsm, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: 0, ops_len: 0, aux: 0 },
                );
                assert!(!caller_has_eh(&f_asm), "Part B.4: caller_has_eh must allow InlineAsm outside (call_s, call_c)!");
            }

            let expected = run_interp(&m, entry);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
            assert_eq!(
                run_interp(&opt, entry),
                expected,
                "Part B.4/B.5 mismatch for is_null_arc={is_null_arc} stm={stm}"
            );
            assert!(
                opt.functions.iter().any(|f| f.name.contains(".__wz_sync_fused_")),
                "Part B.4/B.5: dominating noop branch + LoadThenOffset(0, 16) must synthesize __wz_sync_fused_"
            );
        }
    }

    #[test]
    fn part_b6_multi_arm_two_half_loop_embedded_per_arm_fusion_bit_exact() {
        // Part B.6: Multi-arm `for view in 0..2` producer loop with:
        // - arm == 0: 3-input ElemMap (`to[i] = from[i] + a[i] - s[i]`)
        // - arm == 1: 4-input ElemMap (`to[i] = from[i] + a[i] - s[i] - t[i]`)
        // - arm == 2: fallback call (`fallback_fill(to, from, h)`)
        // paired with 2-half perspective `ChunkedWideReduce` consumer (`[stm, !stm]`, `h = 512`, `chunk = 256`).
        // Verifies loop-embedded per-arm consumer splicing, 2 write-through fused SIMD loops,
        // AND bit-exact interpreter parity across ALL fast/fallback arm combinations & both `stm`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let h = 512usize;
        let from_data: Vec<i16> = (0..2 * h).map(|i| ((i * 29) % 360) as i16 - 110).collect();
        let add_data: Vec<i16> = (0..h).map(|i| ((i * 11) % 70) as i16 - 25).collect();
        let sub_data: Vec<i16> = (0..h).map(|i| ((i * 7) % 60) as i16 - 30).collect();
        let sub2_data: Vec<i16> = (0..h).map(|i| ((i * 13) % 50) as i16 - 20).collect();
        let w0_data: Vec<i16> = (0..h).map(|i| ((i * 17) % 210) as i16 - 105).collect();
        let w1_data: Vec<i16> = (0..h).map(|i| ((i * 19) % 210) as i16 - 100).collect();

        for &(arm0, arm1) in &[(0u64, 0u64), (1, 1), (0, 1), (0, 2), (2, 1), (2, 2)] {
            for &stm in &[false, true] {
                let mut mb = ModuleBuilder::new(target.clone());
                let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from_data));
                let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add_data));
                let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub_data));
                let d_sub2 = mb.add_data("sub2", 2, DataSection::Rodata, i16_bytes(&sub2_data));
                let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0_data));
                let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1_data));

                // Fallback helper called on `arm == 2`: writes `to[i] = from[i] ^ 0x33`
                let fb_helper = mb.declare_function(
                    "fallback_fill",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(fb_helper);
                    let to = fb.param(0);
                    let fr = fb.param(1);
                    let hv = fb.param(2);
                    let e = fb.create_block();
                    let lp = fb.create_block();
                    let bd = fb.create_block();
                    let ex = fb.create_block();
                    fb.switch_to_block(e);
                    let c0 = fb.const_int(TypeId::I64, 0);
                    let c1 = fb.const_int(TypeId::I64, 1);
                    let c33 = fb.const_int(TypeId::I16, 0x33);
                    fb.jump(lp);
                    fb.switch_to_block(lp);
                    let (i_id, i) = fb.phi(TypeId::I64, &[(e, c0)]);
                    let ok = fb.icmp(ICmpPred::Ult, i, hv);
                    fb.branch(ok, bd, ex);
                    fb.switch_to_block(bd);
                    let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, c1);
                    let pf = fb.ptr_offset(fr, off);
                    let vf = fb.load(pf, TypeId::I16, 2);
                    let out = fb.binop(Opcode::Xor, InstFlags::NONE, vf, c33);
                    let pt = fb.ptr_offset(to, off);
                    fb.store(pt, out, 2);
                    let i_n = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                    fb.jump(lp);
                    fb.add_phi_incoming(i_id, bd, i_n);
                    fb.switch_to_block(ex);
                    fb.ret(&[]);
                    fb.finish();
                }

                // Multi-arm `for view in 0..2` producer `net_update_multi(net, src, dst, arm0, arm1)`
                let prod = mb.declare_function(
                    "net_update_multi",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
                    vec![],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(prod);
                    let net = fb.param(0);
                    let src = fb.param(1);
                    let dst = fb.param(2);
                    let a0_sel = fb.param(3);
                    let a1_sel = fb.param(4);

                    let entry = fb.create_block();
                    let view_hdr = fb.create_block();
                    let view_body = fb.create_block();
                    let arm0_hdr = fb.create_block();
                    let arm0_body = fb.create_block();
                    let arm0_exit = fb.create_block();
                    let chk_arm1 = fb.create_block();
                    let arm1_hdr = fb.create_block();
                    let arm1_body = fb.create_block();
                    let arm1_exit = fb.create_block();
                    // Add 16 dispatch blocks so `for view in 0..2` has >24 blocks (exceeding
                    // `TinyConstLoopUnrollPass`'s `max_blocks=24`, just like real multi-arm Rust
                    // match producers) and MUST be handled by `try_splice_consumer_into_two_half_producer_loop`!
                    let extra_chk: Vec<BlockId> = (0..16).map(|_| fb.create_block()).collect();
                    let arm2_fb = fb.create_block();
                    let latch = fb.create_block();
                    let done = fb.create_block();

                    fb.switch_to_block(entry);
                    let c0 = fb.const_int(TypeId::I64, 0);
                    let c1 = fb.const_int(TypeId::I64, 1);
                    let c2 = fb.const_int(TypeId::I64, 2);
                    let c8 = fb.const_int(TypeId::I64, 8);
                    let c16 = fb.const_int(TypeId::I64, 16);
                    let c40 = fb.const_int(TypeId::I64, 40);
                    let pa = fb.load(net, TypeId::PTR, 8);
                    let pn8 = fb.ptr_offset(net, c8);
                    let ps = fb.load(pn8, TypeId::PTR, 8);
                    let pn16 = fb.ptr_offset(net, c16);
                    let pt = fb.load(pn16, TypeId::PTR, 8);
                    let pn40 = fb.ptr_offset(net, c40);
                    let hv = fb.load(pn40, TypeId::I64, 8);
                    fb.jump(view_hdr);

                    fb.switch_to_block(view_hdr);
                    let (v_id, view) = fb.phi(TypeId::I64, &[(entry, c0)]);
                    let v_ok = fb.icmp(ICmpPred::Ult, view, c2);
                    fb.branch(v_ok, view_body, done);

                    fb.switch_to_block(view_body);
                    let v_next = fb.binop(Opcode::Add, InstFlags::NONE, view, c1);
                    let elem_off = fb.binop(Opcode::Mul, InstFlags::NONE, hv, view);
                    let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, elem_off, c1);
                    let from_p = fb.ptr_offset(src, byte_off);
                    let to_p = fb.ptr_offset(dst, byte_off);
                    let is_v0 = fb.icmp(ICmpPred::Eq, view, c0);
                    let arm = fb.select(is_v0, a0_sel, a1_sel);
                    let is_a0 = fb.icmp(ICmpPred::Eq, arm, c0);
                    fb.branch(is_a0, arm0_hdr, chk_arm1);

                    // Hot arm 0: `to[i] = from[i] + a[i] - s[i]`
                    fb.switch_to_block(arm0_hdr);
                    let (i0_id, i0) = fb.phi(TypeId::I64, &[(view_body, c0)]);
                    let ok0 = fb.icmp(ICmpPred::Ult, i0, hv);
                    fb.branch(ok0, arm0_body, arm0_exit);
                    fb.switch_to_block(arm0_body);
                    let o0 = fb.binop(Opcode::Shl, InstFlags::NONE, i0, c1);
                    let p_f0 = fb.ptr_offset(from_p, o0);
                    let vf0 = fb.load(p_f0, TypeId::I16, 2);
                    let p_a0 = fb.ptr_offset(pa, o0);
                    let va0 = fb.load(p_a0, TypeId::I16, 2);
                    let p_s0 = fb.ptr_offset(ps, o0);
                    let vs0 = fb.load(p_s0, TypeId::I16, 2);
                    let u0 = fb.binop(Opcode::Add, InstFlags::NONE, vf0, va0);
                    let r0 = fb.binop(Opcode::Sub, InstFlags::NONE, u0, vs0);
                    let p_t0 = fb.ptr_offset(to_p, o0);
                    fb.store(p_t0, r0, 2);
                    let i0_n = fb.binop(Opcode::Add, InstFlags::NONE, i0, c1);
                    fb.jump(arm0_hdr);
                    fb.add_phi_incoming(i0_id, arm0_body, i0_n);
                    fb.switch_to_block(arm0_exit);
                    fb.jump(latch);

                    // Dispatch arm 1 vs extra checks -> arm 2
                    fb.switch_to_block(chk_arm1);
                    let is_a1 = fb.icmp(ICmpPred::Eq, arm, c1);
                    fb.branch(is_a1, arm1_hdr, extra_chk[0]);

                    for k in 0..16 {
                        fb.switch_to_block(extra_chk[k]);
                        let ck = fb.const_int(TypeId::I64, (100 + k) as u128);
                        let eq_k = fb.icmp(ICmpPred::Eq, arm, ck);
                        let nxt = if k + 1 < 16 { extra_chk[k + 1] } else { arm2_fb };
                        fb.branch(eq_k, arm2_fb, nxt);
                    }

                    // Hot arm 1: `to[i] = from[i] + a[i] - s[i] - t[i]`
                    fb.switch_to_block(arm1_hdr);
                    let (i1_id, i1) = fb.phi(TypeId::I64, &[(chk_arm1, c0)]);
                    let ok1 = fb.icmp(ICmpPred::Ult, i1, hv);
                    fb.branch(ok1, arm1_body, arm1_exit);
                    fb.switch_to_block(arm1_body);
                    let o1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
                    let p_f1 = fb.ptr_offset(from_p, o1);
                    let vf1 = fb.load(p_f1, TypeId::I16, 2);
                    let p_a1 = fb.ptr_offset(pa, o1);
                    let va1 = fb.load(p_a1, TypeId::I16, 2);
                    let p_s1 = fb.ptr_offset(ps, o1);
                    let vs1 = fb.load(p_s1, TypeId::I16, 2);
                    let p_t1 = fb.ptr_offset(pt, o1);
                    let vt1 = fb.load(p_t1, TypeId::I16, 2);
                    let u1 = fb.binop(Opcode::Add, InstFlags::NONE, vf1, va1);
                    let u2 = fb.binop(Opcode::Sub, InstFlags::NONE, u1, vs1);
                    let r1 = fb.binop(Opcode::Sub, InstFlags::NONE, u2, vt1);
                    let p_d1 = fb.ptr_offset(to_p, o1);
                    fb.store(p_d1, r1, 2);
                    let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
                    fb.jump(arm1_hdr);
                    fb.add_phi_incoming(i1_id, arm1_body, i1_n);
                    fb.switch_to_block(arm1_exit);
                    fb.jump(latch);

                    // Fallback call arm 2
                    fb.switch_to_block(arm2_fb);
                    fb.call(fb_helper, &[to_p, from_p, hv], TypeId::VOID, None, None);
                    fb.jump(latch);

                    fb.switch_to_block(latch);
                    fb.jump(view_hdr);
                    fb.add_phi_incoming(v_id, latch, v_next);

                    fb.switch_to_block(done);
                    fb.ret(&[]);
                    fb.finish();
                }

                // 2-half perspective ChunkedWideReduce consumer `net_score_multi(net, acc, stm)`
                let cons = mb.declare_function(
                    "net_score_multi",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(cons);
                    let net = fb.param(0);
                    let acc = fb.param(1);
                    let stm_v = fb.param(2);
                    let e = fb.create_block();
                    let ca_hdr = fb.create_block();
                    let ca_body = fb.create_block();
                    let ia_hdr = fb.create_block();
                    let ia_body = fb.create_block();
                    let ca_latch = fb.create_block();
                    let mid = fb.create_block();
                    let cb_hdr = fb.create_block();
                    let cb_body = fb.create_block();
                    let ib_hdr = fb.create_block();
                    let ib_body = fb.create_block();
                    let cb_latch = fb.create_block();
                    let exit = fb.create_block();

                    fb.switch_to_block(e);
                    let c0 = fb.const_int(TypeId::I64, 0);
                    let c1 = fb.const_int(TypeId::I64, 1);
                    let c8 = fb.const_int(TypeId::I64, 8);
                    let c9 = fb.const_int(TypeId::I64, 9);
                    let c24 = fb.const_int(TypeId::I64, 24);
                    let c32 = fb.const_int(TypeId::I64, 32);
                    let c40 = fb.const_int(TypeId::I64, 40);
                    let c256 = fb.const_int(TypeId::I64, 256);
                    let z32 = fb.const_int(TypeId::I32, 0);
                    let lo16 = fb.const_int(TypeId::I16, 0);
                    let hi16 = fb.const_int(TypeId::I16, 255);
                    let pn24 = fb.ptr_offset(net, c24);
                    let w0 = fb.load(pn24, TypeId::PTR, 8);
                    let pn32 = fb.ptr_offset(net, c32);
                    let w1 = fb.load(pn32, TypeId::PTR, 8);
                    let pn40 = fb.ptr_offset(net, c40);
                    let hv = fb.load(pn40, TypeId::I64, 8);
                    let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                    let half1 = fb.ptr_offset(acc, h_bytes);
                    let view_a = fb.select(stm_v, half1, acc);
                    let view_b = fb.select(stm_v, acc, half1);
                    let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, hv, c8);
                    fb.jump(ca_hdr);

                    fb.switch_to_block(ca_hdr);
                    let (cia_id, cia) = fb.phi(TypeId::I64, &[(e, c0)]);
                    let (sa_id, sa) = fb.phi(TypeId::I64, &[(e, c0)]);
                    let ca_ok = fb.icmp(ICmpPred::Ult, cia, chunks);
                    fb.branch(ca_ok, ca_body, mid);
                    fb.switch_to_block(ca_body);
                    let off_ca = fb.binop(Opcode::Shl, InstFlags::NONE, cia, c9);
                    let pa_c = fb.ptr_offset(view_a, off_ca);
                    let pwa = fb.ptr_offset(w0, off_ca);
                    fb.jump(ia_hdr);
                    fb.switch_to_block(ia_hdr);
                    let (ja_id, ja) = fb.phi(TypeId::I64, &[(ca_body, c0)]);
                    let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_body, z32)]);
                    let ia_ok = fb.icmp(ICmpPred::Ult, ja, c256);
                    fb.branch(ia_ok, ia_body, ca_latch);
                    fb.switch_to_block(ia_body);
                    let joa = fb.binop(Opcode::Shl, InstFlags::NONE, ja, c1);
                    let p_va = fb.ptr_offset(pa_c, joa);
                    let va = fb.load(p_va, TypeId::I16, 2);
                    let p_wa = fb.ptr_offset(pwa, joa);
                    let wa = fb.load(p_wa, TypeId::I16, 2);
                    let c_hi = fb.icmp(ICmpPred::Slt, va, hi16);
                    let x_hi = fb.select(c_hi, va, hi16);
                    let c_lo = fb.icmp(ICmpPred::Slt, va, lo16);
                    let x = fb.select(c_lo, lo16, x_hi);
                    let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wa);
                    let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                    let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                    let prod_a = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                    let aa_n = fb.binop(Opcode::Add, InstFlags::NONE, aa, prod_a);
                    let ja_n = fb.binop(Opcode::Add, InstFlags::NONE, ja, c1);
                    fb.jump(ia_hdr);
                    fb.add_phi_incoming(ja_id, ia_body, ja_n);
                    fb.add_phi_incoming(aa_id, ia_body, aa_n);
                    fb.switch_to_block(ca_latch);
                    let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
                    let sa_n = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
                    let cia_n = fb.binop(Opcode::Add, InstFlags::NONE, cia, c1);
                    fb.jump(ca_hdr);
                    fb.add_phi_incoming(cia_id, ca_latch, cia_n);
                    fb.add_phi_incoming(sa_id, ca_latch, sa_n);

                    fb.switch_to_block(mid);
                    fb.jump(cb_hdr);

                    fb.switch_to_block(cb_hdr);
                    let (cib_id, cib) = fb.phi(TypeId::I64, &[(mid, c0)]);
                    let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid, sa)]);
                    let cb_ok = fb.icmp(ICmpPred::Ult, cib, chunks);
                    fb.branch(cb_ok, cb_body, exit);
                    fb.switch_to_block(cb_body);
                    let off_cb = fb.binop(Opcode::Shl, InstFlags::NONE, cib, c9);
                    let pb_c = fb.ptr_offset(view_b, off_cb);
                    let pwb = fb.ptr_offset(w1, off_cb);
                    fb.jump(ib_hdr);
                    fb.switch_to_block(ib_hdr);
                    let (jb_id, jb) = fb.phi(TypeId::I64, &[(cb_body, c0)]);
                    let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_body, z32)]);
                    let ib_ok = fb.icmp(ICmpPred::Ult, jb, c256);
                    fb.branch(ib_ok, ib_body, cb_latch);
                    fb.switch_to_block(ib_body);
                    let job = fb.binop(Opcode::Shl, InstFlags::NONE, jb, c1);
                    let p_vb = fb.ptr_offset(pb_c, job);
                    let vb = fb.load(p_vb, TypeId::I16, 2);
                    let p_wb = fb.ptr_offset(pwb, job);
                    let wb = fb.load(p_wb, TypeId::I16, 2);
                    let c_hi2 = fb.icmp(ICmpPred::Slt, vb, hi16);
                    let x_hi2 = fb.select(c_hi2, vb, hi16);
                    let c_lo2 = fb.icmp(ICmpPred::Slt, vb, lo16);
                    let x2 = fb.select(c_lo2, lo16, x_hi2);
                    let xw2 = fb.binop(Opcode::Mul, InstFlags::NONE, x2, wb);
                    let xw32_2 = fb.cast(Opcode::SExt, xw2, TypeId::I32);
                    let x32_2 = fb.cast(Opcode::SExt, x2, TypeId::I32);
                    let prod_b = fb.binop(Opcode::Mul, InstFlags::NONE, xw32_2, x32_2);
                    let ab_n = fb.binop(Opcode::Add, InstFlags::NONE, ab, prod_b);
                    let jb_n = fb.binop(Opcode::Add, InstFlags::NONE, jb, c1);
                    fb.jump(ib_hdr);
                    fb.add_phi_incoming(jb_id, ib_body, jb_n);
                    fb.add_phi_incoming(ab_id, ib_body, ab_n);
                    fb.switch_to_block(cb_latch);
                    let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
                    let sb_n = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
                    let cib_n = fb.binop(Opcode::Add, InstFlags::NONE, cib, c1);
                    fb.jump(cb_hdr);
                    fb.add_phi_incoming(cib_id, cb_latch, cib_n);
                    fb.add_phi_incoming(sb_id, cb_latch, sb_n);

                    fb.switch_to_block(exit);
                    fb.ret(&[sb]);
                    fb.finish();
                }

                let caller = mb.declare_function(
                    "caller_multi_arm",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I1],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(caller);
                    let net = fb.param(0);
                    let src = fb.param(1);
                    let dst = fb.param(2);
                    let a0 = fb.param(3);
                    let a1 = fb.param(4);
                    let stm_v = fb.param(5);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    fb.call(prod, &[net, src, dst, a0, a1], TypeId::VOID, None, None);
                    let s = fb.call(cons, &[net, dst, stm_v], TypeId::I64, None, None).unwrap();
                    fb.ret(&[s]);
                    fb.finish();
                }

                let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
                {
                    let mut fb = mb.build_function(main_f);
                    let net_slot = fb.create_slot(48, 8);
                    let dst_slot = fb.create_slot((2 * h * 2) as u32, 2);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    let net_p = fb.addr_of_slot(net_slot);
                    let dst_p = fb.addr_of_slot(dst_slot);
                    let c8 = fb.const_int(TypeId::I64, 8);
                    let c16 = fb.const_int(TypeId::I64, 16);
                    let c24 = fb.const_int(TypeId::I64, 24);
                    let c32 = fb.const_int(TypeId::I64, 32);
                    let c40 = fb.const_int(TypeId::I64, 40);
                    let ch = fb.const_int(TypeId::I64, h as u128);
                    let pa = fb.addr_of_data(d_add);
                    fb.store(net_p, pa, 8);
                    let ps = fb.addr_of_data(d_sub);
                    let np8 = fb.ptr_offset(net_p, c8);
                    fb.store(np8, ps, 8);
                    let pt = fb.addr_of_data(d_sub2);
                    let np16 = fb.ptr_offset(net_p, c16);
                    fb.store(np16, pt, 8);
                    let pw0 = fb.addr_of_data(d_w0);
                    let np24 = fb.ptr_offset(net_p, c24);
                    fb.store(np24, pw0, 8);
                    let pw1 = fb.addr_of_data(d_w1);
                    let np32 = fb.ptr_offset(net_p, c32);
                    fb.store(np32, pw1, 8);
                    let np40 = fb.ptr_offset(net_p, c40);
                    fb.store(np40, ch, 8);
                    let src_p = fb.addr_of_data(d_from);
                    let ca0 = fb.const_int(TypeId::I64, u128::from(arm0));
                    let ca1 = fb.const_int(TypeId::I64, u128::from(arm1));
                    let stm_c = fb.const_int(TypeId::I1, u128::from(stm));
                    let s = fb
                        .call(caller, &[net_p, src_p, dst_p, ca0, ca1, stm_c], TypeId::I64, None, None)
                        .unwrap();
                    // Also mix write-through `dst[0]` and `dst[h]` into return value!
                    let d0_16 = fb.load(dst_p, TypeId::I16, 2);
                    let d0 = fb.cast(Opcode::SExt, d0_16, TypeId::I64);
                    let dh_off = fb.const_int(TypeId::I64, (h * 2) as u128);
                    let p_dh = fb.ptr_offset(dst_p, dh_off);
                    let dh_16 = fb.load(p_dh, TypeId::I16, 2);
                    let dh = fb.cast(Opcode::SExt, dh_16, TypeId::I64);
                    let mix = fb.binop(Opcode::Xor, InstFlags::NONE, s, d0);
                    let mix2 = fb.binop(Opcode::Add, InstFlags::NONE, mix, dh);
                    fb.ret(&[mix2]);
                    fb.finish();
                }

                let mut m = mb.finish();
                for fid in [prod, cons] {
                    if let Some(f) = m.defined_func_mut(fid) {
                        let p0 = f.params[0];
                        let p1 = f.params[1];
                        f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
                        f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
                    }
                }
                let expected = run_interp(&m, main_f);
                let mut opt = m.clone();
                run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
                let actual = run_interp(&opt, main_f);
                assert_eq!(
                    actual, expected,
                    "Part B.6 multi-arm loop-embedded fusion mismatch for arms=({arm0},{arm1}) stm={stm}"
                );

                if arm0 == 0 && arm1 == 1 && !stm {
                    let fused = opt
                        .functions
                        .iter()
                        .find(|f| f.name.contains(".__wz_fused_"))
                        .expect("Part B.6: expected synthesized __wz_fused_ helper");
                    let mut fused_arm0 = 0usize;
                    let mut fused_arm1 = 0usize;
                    for bi in 0..fused.blocks.len() {
                        let bb = BlockId::from_usize(bi);
                        let mut vs = 0usize;
                        let mut vl = 0usize;
                        for iid in fused.block_insts(bb) {
                            let inst = fused.insts[iid.index()];
                            if inst.op == Opcode::Load
                                && fused.value_type(inst.result).is_some_and(|t| t.is_vec())
                            {
                                vl += 1;
                            }
                            if inst.op == Opcode::Store
                                && fused
                                    .value_type(ValueId::new(fused.inst_raw_operands(&inst)[1]))
                                    .is_some_and(|t| t.is_vec())
                            {
                                vs += 1;
                            }
                        }
                        if vs == 4 && vl == 16 {
                            fused_arm0 += 1;
                        } else if vs == 4 && vl == 20 {
                            fused_arm1 += 1;
                        }
                    }
                    assert_eq!(fused_arm0, 1, "Part B.6: 3-input hot arm 0 must fuse into write-through SIMD (16 v_loads, 4 v_stores)");
                    assert_eq!(fused_arm1, 1, "Part B.6: 4-input hot arm 1 must fuse into write-through SIMD (20 v_loads, 4 v_stores)");
                }
            }
        }
    }

    /// Regression test for Bug S1: `hoist_readonly_consumer_bounds_guards` must NEVER silently
    /// drop a non-readonly cold check on `dst` (e.g. `assert!(dst[0] > 0)` or `acc.len >= 4096`).
    #[test]
    fn regression_s1_never_silently_drops_dst_bounds_or_value_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let h = 256usize;
        let from: Vec<i16> = (0..2 * h).map(|i| ((i * 19) % 200) as i16 - 50).collect();
        let add: Vec<i16> = (0..h).map(|i| ((i * 7) % 40) as i16 - 10).collect();
        let sub: Vec<i16> = (0..h).map(|i| ((i * 5) % 30) as i16 - 15).collect();
        let w0: Vec<i16> = (0..h).map(|i| ((i * 13) % 100) as i16 - 50).collect();
        let w1: Vec<i16> = (0..h).map(|i| ((i * 17) % 100) as i16 - 50).collect();

        // Test BOTH `trigger_trap = false` (check passes -> exact value) and `trigger_trap = true`
        // (mid_cold_check `dst[0] > threshold` FAILS -> MUST still trap, NEVER silently dropped!).
        for &trigger_trap in &[false, true] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add));
            let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0));
            let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1));

            // Producer `prod(net, src, dst_vec)` where `dst_vec` is `{ptr: +0, len: +8}`
            // with 2-half `for view in 0..2` loop that checks `off <= len && h <= len - off`.
            let prod = mb.declare_function(
                "prod_vec_s1",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst_vec = fb.param(2);
                let e = fb.create_block();
                let vhdr = fb.create_block();
                let vchk0 = fb.create_block();
                let vchk1 = fb.create_block();
                let arm0_hdr = fb.create_block();
                let arm0_bd = fb.create_block();
                let arm0_ex = fb.create_block();
                let latch = fb.create_block();
                let done = fb.create_block();
                let trap0 = fb.create_block();
                let trap1 = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c2 = fb.const_int(TypeId::I64, 2);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c32 = fb.const_int(TypeId::I64, 32);
                let pa = fb.load(net, TypeId::PTR, 8);
                let pn8 = fb.ptr_offset(net, c8);
                let ps = fb.load(pn8, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                let p_dlen = fb.ptr_offset(dst_vec, c8);
                fb.jump(vhdr);

                fb.switch_to_block(vhdr);
                let (v_id, view) = fb.phi(TypeId::I64, &[(e, c0)]);
                let vok = fb.icmp(ICmpPred::Ult, view, c2);
                fb.branch(vok, vchk0, done);

                fb.switch_to_block(vchk0);
                let v_next = fb.binop(Opcode::Add, InstFlags::NONE, view, c1);
                let elem_off = fb.binop(Opcode::Mul, InstFlags::NONE, hv, view);
                let dptr = fb.load(dst_vec, TypeId::PTR, 8);
                let dlen = fb.load(p_dlen, TypeId::I64, 8);
                let oob0 = fb.icmp(ICmpPred::Ugt, elem_off, dlen);
                fb.branch(oob0, trap0, vchk1);

                fb.switch_to_block(vchk1);
                let rem = fb.binop(Opcode::Sub, InstFlags::NUW, dlen, elem_off);
                let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, elem_off, c1);
                let from_p = fb.ptr_offset(src, byte_off);
                let to_p = fb.ptr_offset(dptr, byte_off);
                let ok1 = fb.icmp(ICmpPred::Ule, hv, rem);
                fb.branch(ok1, arm0_hdr, trap1);

                fb.switch_to_block(arm0_hdr);
                let (i_id, i) = fb.phi(TypeId::I64, &[(vchk1, c0)]);
                let iok = fb.icmp(ICmpPred::Ult, i, hv);
                fb.branch(iok, arm0_bd, arm0_ex);

                fb.switch_to_block(arm0_bd);
                let o = fb.binop(Opcode::Shl, InstFlags::NONE, i, c1);
                let pf = fb.ptr_offset(from_p, o);
                let vf = fb.load(pf, TypeId::I16, 2);
                let p_a = fb.ptr_offset(pa, o);
                let va = fb.load(p_a, TypeId::I16, 2);
                let p_s = fb.ptr_offset(ps, o);
                let vs = fb.load(p_s, TypeId::I16, 2);
                let t0 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
                let r = fb.binop(Opcode::Sub, InstFlags::NONE, t0, vs);
                let pt = fb.ptr_offset(to_p, o);
                fb.store(pt, r, 2);
                let inxt = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                fb.jump(arm0_hdr);
                fb.add_phi_incoming(i_id, arm0_bd, inxt);

                fb.switch_to_block(arm0_ex);
                fb.jump(latch);

                fb.switch_to_block(latch);
                fb.jump(vhdr);
                fb.add_phi_incoming(v_id, latch, v_next);

                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.switch_to_block(trap0);
                fb.trap(wz_ir::TrapCode::BoundsCheck);
                fb.switch_to_block(trap1);
                fb.trap(wz_ir::TrapCode::BoundsCheck);
                fb.finish();
            }

            // Consumer `cons(net, dst_vec)` with a non-readonly check between `C_A` and `C_B`:
            // `assert!(dst_vec.len >= req_len)` where `req_len == 4096` when `trigger_trap` else `512`!
            let cons = mb.declare_function(
                "cons_vec_s1",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let net = fb.param(0);
                let dst_vec = fb.param(1);
                let e = fb.create_block();
                let ca_hdr = fb.create_block();
                let ca_bd = fb.create_block();
                let ia_hdr = fb.create_block();
                let ia_bd = fb.create_block();
                let ca_lt = fb.create_block();
                let mid = fb.create_block();
                let mid_ok = fb.create_block();
                let mid_trap = fb.create_block();
                let cb_hdr = fb.create_block();
                let cb_bd = fb.create_block();
                let ib_hdr = fb.create_block();
                let ib_bd = fb.create_block();
                let cb_lt = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c9 = fb.const_int(TypeId::I64, 9);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c256 = fb.const_int(TypeId::I64, 256);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                let pn16 = fb.ptr_offset(net, c16);
                let w0p = fb.load(pn16, TypeId::PTR, 8);
                let pn24 = fb.ptr_offset(net, c24);
                let w1p = fb.load(pn24, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                let dptr = fb.load(dst_vec, TypeId::PTR, 8);
                let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                let half1 = fb.ptr_offset(dptr, h_bytes);
                let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, hv, c8);
                fb.jump(ca_hdr);

                fb.switch_to_block(ca_hdr);
                let (cia_id, cia) = fb.phi(TypeId::I64, &[(e, c0)]);
                let (sa_id, sa) = fb.phi(TypeId::I64, &[(e, c0)]);
                let ca_ok = fb.icmp(ICmpPred::Ult, cia, chunks);
                fb.branch(ca_ok, ca_bd, mid);
                fb.switch_to_block(ca_bd);
                let off_ca = fb.binop(Opcode::Shl, InstFlags::NONE, cia, c9);
                let pa_c = fb.ptr_offset(dptr, off_ca);
                let pwa = fb.ptr_offset(w0p, off_ca);
                fb.jump(ia_hdr);
                fb.switch_to_block(ia_hdr);
                let (ja_id, ja) = fb.phi(TypeId::I64, &[(ca_bd, c0)]);
                let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_bd, z32)]);
                let ia_ok = fb.icmp(ICmpPred::Ult, ja, c256);
                fb.branch(ia_ok, ia_bd, ca_lt);
                fb.switch_to_block(ia_bd);
                let joa = fb.binop(Opcode::Shl, InstFlags::NONE, ja, c1);
                let p_va = fb.ptr_offset(pa_c, joa);
                let va = fb.load(p_va, TypeId::I16, 2);
                let p_wa = fb.ptr_offset(pwa, joa);
                let wa = fb.load(p_wa, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, va, hi16);
                let x_hi = fb.select(c_hi, va, hi16);
                let c_lo = fb.icmp(ICmpPred::Slt, va, lo16);
                let x = fb.select(c_lo, lo16, x_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wa);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod_a = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let aa_n = fb.binop(Opcode::Add, InstFlags::NONE, aa, prod_a);
                let ja_n = fb.binop(Opcode::Add, InstFlags::NONE, ja, c1);
                fb.jump(ia_hdr);
                fb.add_phi_incoming(ja_id, ia_bd, ja_n);
                fb.add_phi_incoming(aa_id, ia_bd, aa_n);
                fb.switch_to_block(ca_lt);
                let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
                let sa_n = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
                let cia_n = fb.binop(Opcode::Add, InstFlags::NONE, cia, c1);
                fb.jump(ca_hdr);
                fb.add_phi_incoming(cia_id, ca_lt, cia_n);
                fb.add_phi_incoming(sa_id, ca_lt, sa_n);

                // Cold check between C_A and C_B on `dst_vec.len >= req_len`!
                fb.switch_to_block(mid);
                let p_len = fb.ptr_offset(dst_vec, c8);
                let len_v = fb.load(p_len, TypeId::I64, 8);
                let req = fb.const_int(TypeId::I64, if trigger_trap { 4096 } else { 512 });
                let len_ok = fb.icmp(ICmpPred::Uge, len_v, req);
                fb.branch(len_ok, mid_ok, mid_trap);
                fb.switch_to_block(mid_trap);
                fb.trap(wz_ir::TrapCode::BoundsCheck);
                fb.switch_to_block(mid_ok);
                fb.jump(cb_hdr);

                fb.switch_to_block(cb_hdr);
                let (cib_id, cib) = fb.phi(TypeId::I64, &[(mid_ok, c0)]);
                let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid_ok, sa)]);
                let cb_ok = fb.icmp(ICmpPred::Ult, cib, chunks);
                fb.branch(cb_ok, cb_bd, exit);
                fb.switch_to_block(cb_bd);
                let off_cb = fb.binop(Opcode::Shl, InstFlags::NONE, cib, c9);
                let pb_c = fb.ptr_offset(half1, off_cb);
                let pwb = fb.ptr_offset(w1p, off_cb);
                fb.jump(ib_hdr);
                fb.switch_to_block(ib_hdr);
                let (jb_id, jb) = fb.phi(TypeId::I64, &[(cb_bd, c0)]);
                let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_bd, z32)]);
                let ib_ok = fb.icmp(ICmpPred::Ult, jb, c256);
                fb.branch(ib_ok, ib_bd, cb_lt);
                fb.switch_to_block(ib_bd);
                let job = fb.binop(Opcode::Shl, InstFlags::NONE, jb, c1);
                let p_vb = fb.ptr_offset(pb_c, job);
                let vb = fb.load(p_vb, TypeId::I16, 2);
                let p_wb = fb.ptr_offset(pwb, job);
                let wb = fb.load(p_wb, TypeId::I16, 2);
                let c_hi2 = fb.icmp(ICmpPred::Slt, vb, hi16);
                let x_hi2 = fb.select(c_hi2, vb, hi16);
                let c_lo2 = fb.icmp(ICmpPred::Slt, vb, lo16);
                let x2 = fb.select(c_lo2, lo16, x_hi2);
                let xw2 = fb.binop(Opcode::Mul, InstFlags::NONE, x2, wb);
                let xw32_2 = fb.cast(Opcode::SExt, xw2, TypeId::I32);
                let x32_2 = fb.cast(Opcode::SExt, x2, TypeId::I32);
                let prod_b = fb.binop(Opcode::Mul, InstFlags::NONE, xw32_2, x32_2);
                let ab_n = fb.binop(Opcode::Add, InstFlags::NONE, ab, prod_b);
                let jb_n = fb.binop(Opcode::Add, InstFlags::NONE, jb, c1);
                fb.jump(ib_hdr);
                fb.add_phi_incoming(jb_id, ib_bd, jb_n);
                fb.add_phi_incoming(ab_id, ib_bd, ab_n);
                fb.switch_to_block(cb_lt);
                let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
                let sb_n = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
                let cib_n = fb.binop(Opcode::Add, InstFlags::NONE, cib, c1);
                fb.jump(cb_hdr);
                fb.add_phi_incoming(cib_id, cb_lt, cib_n);
                fb.add_phi_incoming(sb_id, cb_lt, sb_n);

                fb.switch_to_block(exit);
                fb.ret(&[sb]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "caller_s1",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let net = fb.param(0);
                let src = fb.param(1);
                let dv = fb.param(2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(prod, &[net, src, dv], TypeId::VOID, None, None);
                let r = fb.call(cons, &[net, dv], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let net_slot = fb.create_slot(40, 8);
                let vec_slot = fb.create_slot(16, 8);
                let buf_slot = fb.create_slot((2 * h * 2) as u32, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let net_p = fb.addr_of_slot(net_slot);
                let vec_p = fb.addr_of_slot(vec_slot);
                let buf_p = fb.addr_of_slot(buf_slot);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let ch = fb.const_int(TypeId::I64, h as u128);
                let c2h = fb.const_int(TypeId::I64, (2 * h) as u128);
                let pa = fb.addr_of_data(d_add);
                fb.store(net_p, pa, 8);
                let ps = fb.addr_of_data(d_sub);
                let np8 = fb.ptr_offset(net_p, c8);
                fb.store(np8, ps, 8);
                let pw0 = fb.addr_of_data(d_w0);
                let np16 = fb.ptr_offset(net_p, c16);
                fb.store(np16, pw0, 8);
                let pw1 = fb.addr_of_data(d_w1);
                let np24 = fb.ptr_offset(net_p, c24);
                fb.store(np24, pw1, 8);
                let np32 = fb.ptr_offset(net_p, c32);
                fb.store(np32, ch, 8);
                fb.store(vec_p, buf_p, 8);
                let vp8 = fb.ptr_offset(vec_p, c8);
                fb.store(vp8, c2h, 8);
                let src_p = fb.addr_of_data(d_from);
                let r = fb
                    .call(caller, &[net_p, src_p, vec_p], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let mut m = mb.finish();
            for fid in [prod, cons] {
                if let Some(f) = m.defined_func_mut(fid) {
                    let p0 = f.params[0];
                    f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
                }
            }
            if let Some(f) = m.defined_func_mut(prod) {
                let p1 = f.params[1];
                f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
            }

            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());

            let run_status = |mod_ref: &Module| {
                let mut interp = Interpreter::new(
                    mod_ref,
                    InterpConfig {
                        step_fuel: 10_000_000,
                        ..InterpConfig::default()
                    },
                );
                interp.run(main_f, &[]).expect("interp run").status
            };
            let orig_st = run_status(&m);
            let opt_st = run_status(&opt);
            if trigger_trap {
                assert!(
                    matches!(orig_st, InterpStatus::Trapped(_)),
                    "orig must trap when acc.len < 4096"
                );
                assert!(
                    matches!(opt_st, InterpStatus::Trapped(_)),
                    "Bug S1: optimized fused helper MUST STILL TRAP when acc.len < 4096 (never silently drop check!)"
                );
            } else {
                assert_eq!(opt_st, orig_st, "Bug S1: non-trapping path must match bit-identically");
            }
        }
    }

    /// Regression test for Bug S2: `lp_writes_safe` in `try_splice_consumer_into_two_half_producer_loop`
    /// must reject (a) calls passing `PtrOffset(dst_root, 0)` (could clobber half 0 during half 1),
    /// (b) calls to unknown external functions, and (c) `Memmove` / `AtomicStore` inside `L_P`.
    #[test]
    fn regression_s2_lp_writes_safe_rejects_aliasing_call_and_memmove() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let h = 256usize;
        let from: Vec<i16> = (0..2 * h).map(|i| ((i * 11) % 120) as i16 - 30).collect();
        let add: Vec<i16> = (0..h).map(|i| ((i * 3) % 30) as i16 - 5).collect();
        let sub: Vec<i16> = (0..h).map(|i| ((i * 5) % 20) as i16 - 5).collect();
        let w0: Vec<i16> = (0..h).map(|i| ((i * 7) % 80) as i16 - 40).collect();
        let w1: Vec<i16> = (0..h).map(|i| ((i * 9) % 80) as i16 - 40).collect();

        // Case 0: Call inside `L_P` passing `PtrOffset(dst_root, 4)` that overwrites `dst[2]`
        // during view=1 (clobbering half 0 after C_A would have already read half 0!).
        // Case 1: `Memmove` inside `L_P` overwriting `dst[0..2]` from `dst[h..h+2]` during view=1!
        for &mode in &[0u8, 1u8] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add));
            let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0));
            let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1));

            let clobber = mb.declare_function(
                "clobber_half0",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(clobber);
                let p = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let v = fb.const_int(TypeId::I16, 123);
                fb.store(p, v, 2);
                fb.ret(&[]);
                fb.finish();
            }

            let prod = mb.declare_function(
                "prod_s2",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let e = fb.create_block();
                let vhdr = fb.create_block();
                let vbd = fb.create_block();
                let arm0_hdr = fb.create_block();
                let arm0_bd = fb.create_block();
                let arm0_ex = fb.create_block();
                let fb_arm = fb.create_block();
                let latch = fb.create_block();
                let done = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c2 = fb.const_int(TypeId::I64, 2);
                let c4 = fb.const_int(TypeId::I64, 4);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c32 = fb.const_int(TypeId::I64, 32);
                let pa = fb.load(net, TypeId::PTR, 8);
                let pn8 = fb.ptr_offset(net, c8);
                let ps = fb.load(pn8, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                fb.jump(vhdr);

                fb.switch_to_block(vhdr);
                let (v_id, view) = fb.phi(TypeId::I64, &[(e, c0)]);
                let vok = fb.icmp(ICmpPred::Ult, view, c2);
                fb.branch(vok, vbd, done);

                fb.switch_to_block(vbd);
                let v_next = fb.binop(Opcode::Add, InstFlags::NONE, view, c1);
                let elem_off = fb.binop(Opcode::Mul, InstFlags::NONE, hv, view);
                let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, elem_off, c1);
                let from_p = fb.ptr_offset(src, byte_off);
                let to_p = fb.ptr_offset(dst, byte_off);
                let is_v0 = fb.icmp(ICmpPred::Eq, view, c0);
                fb.branch(is_v0, arm0_hdr, fb_arm);

                fb.switch_to_block(arm0_hdr);
                let (i_id, i) = fb.phi(TypeId::I64, &[(vbd, c0)]);
                let iok = fb.icmp(ICmpPred::Ult, i, hv);
                fb.branch(iok, arm0_bd, arm0_ex);
                fb.switch_to_block(arm0_bd);
                let o = fb.binop(Opcode::Shl, InstFlags::NONE, i, c1);
                let pf = fb.ptr_offset(from_p, o);
                let vf = fb.load(pf, TypeId::I16, 2);
                let p_a = fb.ptr_offset(pa, o);
                let va = fb.load(p_a, TypeId::I16, 2);
                let p_s = fb.ptr_offset(ps, o);
                let vs = fb.load(p_s, TypeId::I16, 2);
                let t0 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
                let r = fb.binop(Opcode::Sub, InstFlags::NONE, t0, vs);
                let pt = fb.ptr_offset(to_p, o);
                fb.store(pt, r, 2);
                let inxt = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                fb.jump(arm0_hdr);
                fb.add_phi_incoming(i_id, arm0_bd, inxt);
                fb.switch_to_block(arm0_ex);
                fb.jump(latch);

                // View=1 arm clobbers half 0 via `PtrOffset(dst, 4)` call OR `Memmove`!
                fb.switch_to_block(fb_arm);
                let dst_4 = fb.ptr_offset(dst, c4);
                if mode == 0 {
                    fb.call(clobber, &[dst_4], TypeId::VOID, None, None);
                } else {
                    fb.memmove(dst_4, to_p, c4, 2, false);
                }
                fb.jump(latch);

                fb.switch_to_block(latch);
                fb.jump(vhdr);
                fb.add_phi_incoming(v_id, latch, v_next);

                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.finish();
            }

            let cons = mb.declare_function(
                "cons_s2",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let net = fb.param(0);
                let acc = fb.param(1);
                let e = fb.create_block();
                let ca_hdr = fb.create_block();
                let ca_bd = fb.create_block();
                let ia_hdr = fb.create_block();
                let ia_bd = fb.create_block();
                let ca_lt = fb.create_block();
                let mid = fb.create_block();
                let cb_hdr = fb.create_block();
                let cb_bd = fb.create_block();
                let ib_hdr = fb.create_block();
                let ib_bd = fb.create_block();
                let cb_lt = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c9 = fb.const_int(TypeId::I64, 9);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c256 = fb.const_int(TypeId::I64, 256);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                let pn16 = fb.ptr_offset(net, c16);
                let w0p = fb.load(pn16, TypeId::PTR, 8);
                let pn24 = fb.ptr_offset(net, c24);
                let w1p = fb.load(pn24, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                let half1 = fb.ptr_offset(acc, h_bytes);
                let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, hv, c8);
                fb.jump(ca_hdr);

                fb.switch_to_block(ca_hdr);
                let (cia_id, cia) = fb.phi(TypeId::I64, &[(e, c0)]);
                let (sa_id, sa) = fb.phi(TypeId::I64, &[(e, c0)]);
                let ca_ok = fb.icmp(ICmpPred::Ult, cia, chunks);
                fb.branch(ca_ok, ca_bd, mid);
                fb.switch_to_block(ca_bd);
                let off_ca = fb.binop(Opcode::Shl, InstFlags::NONE, cia, c9);
                let pa_c = fb.ptr_offset(acc, off_ca);
                let pwa = fb.ptr_offset(w0p, off_ca);
                fb.jump(ia_hdr);
                fb.switch_to_block(ia_hdr);
                let (ja_id, ja) = fb.phi(TypeId::I64, &[(ca_bd, c0)]);
                let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_bd, z32)]);
                let ia_ok = fb.icmp(ICmpPred::Ult, ja, c256);
                fb.branch(ia_ok, ia_bd, ca_lt);
                fb.switch_to_block(ia_bd);
                let joa = fb.binop(Opcode::Shl, InstFlags::NONE, ja, c1);
                let p_va = fb.ptr_offset(pa_c, joa);
                let va = fb.load(p_va, TypeId::I16, 2);
                let p_wa = fb.ptr_offset(pwa, joa);
                let wa = fb.load(p_wa, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, va, hi16);
                let x_hi = fb.select(c_hi, va, hi16);
                let c_lo = fb.icmp(ICmpPred::Slt, va, lo16);
                let x = fb.select(c_lo, lo16, x_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wa);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod_a = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let aa_n = fb.binop(Opcode::Add, InstFlags::NONE, aa, prod_a);
                let ja_n = fb.binop(Opcode::Add, InstFlags::NONE, ja, c1);
                fb.jump(ia_hdr);
                fb.add_phi_incoming(ja_id, ia_bd, ja_n);
                fb.add_phi_incoming(aa_id, ia_bd, aa_n);
                fb.switch_to_block(ca_lt);
                let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
                let sa_n = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
                let cia_n = fb.binop(Opcode::Add, InstFlags::NONE, cia, c1);
                fb.jump(ca_hdr);
                fb.add_phi_incoming(cia_id, ca_lt, cia_n);
                fb.add_phi_incoming(sa_id, ca_lt, sa_n);

                fb.switch_to_block(mid);
                fb.jump(cb_hdr);

                fb.switch_to_block(cb_hdr);
                let (cib_id, cib) = fb.phi(TypeId::I64, &[(mid, c0)]);
                let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid, sa)]);
                let cb_ok = fb.icmp(ICmpPred::Ult, cib, chunks);
                fb.branch(cb_ok, cb_bd, exit);
                fb.switch_to_block(cb_bd);
                let off_cb = fb.binop(Opcode::Shl, InstFlags::NONE, cib, c9);
                let pb_c = fb.ptr_offset(half1, off_cb);
                let pwb = fb.ptr_offset(w1p, off_cb);
                fb.jump(ib_hdr);
                fb.switch_to_block(ib_hdr);
                let (jb_id, jb) = fb.phi(TypeId::I64, &[(cb_bd, c0)]);
                let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_bd, z32)]);
                let ib_ok = fb.icmp(ICmpPred::Ult, jb, c256);
                fb.branch(ib_ok, ib_bd, cb_lt);
                fb.switch_to_block(ib_bd);
                let job = fb.binop(Opcode::Shl, InstFlags::NONE, jb, c1);
                let p_vb = fb.ptr_offset(pb_c, job);
                let vb = fb.load(p_vb, TypeId::I16, 2);
                let p_wb = fb.ptr_offset(pwb, job);
                let wb = fb.load(p_wb, TypeId::I16, 2);
                let c_hi2 = fb.icmp(ICmpPred::Slt, vb, hi16);
                let x_hi2 = fb.select(c_hi2, vb, hi16);
                let c_lo2 = fb.icmp(ICmpPred::Slt, vb, lo16);
                let x2 = fb.select(c_lo2, lo16, x_hi2);
                let xw2 = fb.binop(Opcode::Mul, InstFlags::NONE, x2, wb);
                let xw32_2 = fb.cast(Opcode::SExt, xw2, TypeId::I32);
                let x32_2 = fb.cast(Opcode::SExt, x2, TypeId::I32);
                let prod_b = fb.binop(Opcode::Mul, InstFlags::NONE, xw32_2, x32_2);
                let ab_n = fb.binop(Opcode::Add, InstFlags::NONE, ab, prod_b);
                let jb_n = fb.binop(Opcode::Add, InstFlags::NONE, jb, c1);
                fb.jump(ib_hdr);
                fb.add_phi_incoming(jb_id, ib_bd, jb_n);
                fb.add_phi_incoming(ab_id, ib_bd, ab_n);
                fb.switch_to_block(cb_lt);
                let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
                let sb_n = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
                let cib_n = fb.binop(Opcode::Add, InstFlags::NONE, cib, c1);
                fb.jump(cb_hdr);
                fb.add_phi_incoming(cib_id, cb_lt, cib_n);
                fb.add_phi_incoming(sb_id, cb_lt, sb_n);

                fb.switch_to_block(exit);
                fb.ret(&[sb]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "caller_s2",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(prod, &[net, src, dst], TypeId::VOID, None, None);
                let r = fb.call(cons, &[net, dst], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let net_slot = fb.create_slot(40, 8);
                let dst_slot = fb.create_slot((2 * h * 2) as u32, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let net_p = fb.addr_of_slot(net_slot);
                let dst_p = fb.addr_of_slot(dst_slot);
                let c0_8 = fb.const_int(TypeId::I8, 7);
                let total_b = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
                fb.memset(dst_p, c0_8, total_b, 2, false);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let ch = fb.const_int(TypeId::I64, h as u128);
                let pa = fb.addr_of_data(d_add);
                fb.store(net_p, pa, 8);
                let ps = fb.addr_of_data(d_sub);
                let np8 = fb.ptr_offset(net_p, c8);
                fb.store(np8, ps, 8);
                let pw0 = fb.addr_of_data(d_w0);
                let np16 = fb.ptr_offset(net_p, c16);
                fb.store(np16, pw0, 8);
                let pw1 = fb.addr_of_data(d_w1);
                let np24 = fb.ptr_offset(net_p, c24);
                fb.store(np24, pw1, 8);
                let np32 = fb.ptr_offset(net_p, c32);
                fb.store(np32, ch, 8);
                let src_p = fb.addr_of_data(d_from);
                let r = fb
                    .call(caller, &[net_p, src_p, dst_p], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let mut m = mb.finish();
            for fid in [prod, cons] {
                if let Some(f) = m.defined_func_mut(fid) {
                    let p0 = f.params[0];
                    f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
                }
            }
            if let Some(f) = m.defined_func_mut(prod) {
                let p1 = f.params[1];
                f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
            }

            let expected = run_interp(&m, main_f);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target.clone());
            let actual = run_interp(&opt, main_f);
            assert_eq!(
                actual, expected,
                "Bug S2 (mode={mode}): clobbering half 0 inside L_P MUST NOT be miscompiled!"
            );
        }
    }

    /// Regression test for Bug S3: `collect_base_dependent_slice` must inspect operands even when
    /// a base-derived value (`ca_end = PtrOffset(dst, h * 2)`) was GVN-CSE'd into a block
    /// dominating `hoist_bb`, and must fail closed (`None`) on any `Phi` depending on `base_set`.
    #[test]
    fn regression_s3_collect_base_dependent_slice_gvn_cse_and_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "s3_fn",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let (base_v, cse_end, dep_phi, ca_bb_id) = {
            let mut fb = mb.build_function(fid);
            let dst = fb.param(0);
            let h = fb.param(1);
            let cond = fb.param(2);
            let fast_bb = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let hoist_bb = fb.create_block();
            let ca_bb = fb.create_block();

            fb.switch_to_block(fast_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let h2 = fb.binop(Opcode::Shl, InstFlags::NONE, h, c1);
            // GVN-CSE'd `ca_end` defined in `fast_bb` (strictly dominating `hoist_bb`!)
            let cse_end = fb.ptr_offset(dst, h2);
            fb.branch(cond, b1, b2);

            fb.switch_to_block(b1);
            fb.jump(hoist_bb);

            fb.switch_to_block(b2);
            fb.jump(hoist_bb);

            fb.switch_to_block(hoist_bb);
            let (_, pv) = fb.phi(TypeId::PTR, &[(b1, dst), (b2, cse_end)]);
            fb.jump(ca_bb);

            fb.switch_to_block(ca_bb);
            fb.ret(&[cse_end]);
            fb.finish();
            (dst, cse_end, pv, ca_bb)
        };
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        let mut val_def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in f.block_insts(bb) {
                let r = f.insts[iid.index()].result;
                if r.is_valid() {
                    val_def_bb.insert(r, bb);
                }
            }
        }
        let mut ca_set = FxHashSet::default();
        ca_set.insert(ca_bb_id);
        let mut base_set = FxHashSet::default();
        base_set.insert(base_v);

        let mut memo = FxHashMap::default();
        let mut visiting = FxHashSet::default();
        let mut slice = Vec::new();
        let mut seen = FxHashSet::default();
        let res = collect_base_dependent_slice(
            f,
            &val_def_bb,
            &ca_set,
            &base_set,
            cse_end,
            &mut memo,
            &mut visiting,
            &mut slice,
            &mut seen,
            0,
        );
        assert_eq!(
            res,
            Some(true),
            "Bug S3: GVN-CSE'd PtrOffset(dst, h*2) in fast_bb MUST be detected as base-dependent!"
        );
        assert_eq!(slice.len(), 1, "Bug S3: slice must include cse_end instruction");

        // A Phi depending on `base_set` MUST fail closed (`None`)!
        let mut memo2 = FxHashMap::default();
        let mut visiting2 = FxHashSet::default();
        let mut slice2 = Vec::new();
        let mut seen2 = FxHashSet::default();
        let phi_res = collect_base_dependent_slice(
            f,
            &val_def_bb,
            &ca_set,
            &base_set,
            dep_phi,
            &mut memo2,
            &mut visiting2,
            &mut slice2,
            &mut seen2,
            0,
        );
        assert_eq!(
            phi_res, None,
            "Bug S3: Phi depending on base_set MUST fail closed (None)"
        );
    }

    /// Regression test for Bug S4: `verify_sync_post_call_noalias_with_consumer` must NOT rely on
    /// `NO_ALIAS` on `cons_fn`'s params; if `caller` passes a dynamic `ctx`-derived pointer
    /// (`*(ctx + ready_off) + dyn_idx`) that aliases `S`'s post-call `ready[p] = 1` store, fusion
    /// MUST be rejected!
    #[test]
    fn regression_s4_sync_post_call_noalias_rejects_dynamic_ready_alias() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let h = 256usize;
        let max_plies = 6usize;
        let known = 1usize;
        let ply = 3usize;
        let init_vals: Vec<i16> = (0..2 * h).map(|i| ((i * 13) % 150) as i16 - 40).collect();
        let add_vals: Vec<i16> = (0..h).map(|i| ((i * 7) % 30) as i16 - 10).collect();
        let sub_vals: Vec<i16> = (0..h).map(|i| ((i * 5) % 25) as i16 - 10).collect();
        let w0_vals: Vec<i16> = (0..h).map(|i| ((i * 17) % 120) as i16 - 60).collect();
        let w1_vals: Vec<i16> = (0..h).map(|i| ((i * 19) % 120) as i16 - 60).collect();

        let mut mb = ModuleBuilder::new(target.clone());
        let d_init = mb.add_data("init", 2, DataSection::Rodata, i16_bytes(&init_vals));
        let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add_vals));
        let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub_vals));
        let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0_vals));
        let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1_vals));

        let prod = mb.declare_function(
            "prod_s4",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prod);
            let net = fb.param(0);
            let from = fb.param(1);
            let to = fb.param(2);
            let e = fb.create_block();
            let hdr = fb.create_block();
            let bd = fb.create_block();
            let ex = fb.create_block();
            fb.switch_to_block(e);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c32 = fb.const_int(TypeId::I64, 32);
            let pa = fb.load(net, TypeId::PTR, 8);
            let pn8 = fb.ptr_offset(net, c8);
            let ps = fb.load(pn8, TypeId::PTR, 8);
            let pn32 = fb.ptr_offset(net, c32);
            let hv = fb.load(pn32, TypeId::I64, 8);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(e, c0)]);
            let ok = fb.icmp(ICmpPred::Ult, i, hv);
            fb.branch(ok, bd, ex);
            fb.switch_to_block(bd);
            let o = fb.binop(Opcode::Shl, InstFlags::NONE, i, c1);
            let pf = fb.ptr_offset(from, o);
            let vf = fb.load(pf, TypeId::I16, 2);
            let p_a = fb.ptr_offset(pa, o);
            let va = fb.load(p_a, TypeId::I16, 2);
            let p_s = fb.ptr_offset(ps, o);
            let vs = fb.load(p_s, TypeId::I16, 2);
            let t0 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let r = fb.binop(Opcode::Sub, InstFlags::NONE, t0, vs);
            let pt = fb.ptr_offset(to, o);
            fb.store(pt, r, 2);
            let inxt = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, bd, inxt);
            fb.switch_to_block(ex);
            fb.ret(&[]);
            fb.finish();
        }

        // Consumer `cons_s4(net, acc, flag_ptr)` reads `*flag_ptr` (which caller passes as `&ready[ply]`!)
        // AND marks `flag_ptr` as `NO_ALIAS` on `cons_s4`!
        let cons = mb.declare_function(
            "cons_s4",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cons);
            let net = fb.param(0);
            let acc = fb.param(1);
            let flag_ptr = fb.param(2);
            let e = fb.create_block();
            let hdr = fb.create_block();
            let bd = fb.create_block();
            let ex = fb.create_block();
            fb.switch_to_block(e);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let z32 = fb.const_int(TypeId::I32, 0);
            let pn16 = fb.ptr_offset(net, c16);
            let w0p = fb.load(pn16, TypeId::PTR, 8);
            let pn32 = fb.ptr_offset(net, c32);
            let hv = fb.load(pn32, TypeId::I64, 8);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(e, c0)]);
            let (s_id, s) = fb.phi(TypeId::I32, &[(e, z32)]);
            let ok = fb.icmp(ICmpPred::Ult, i, hv);
            fb.branch(ok, bd, ex);
            fb.switch_to_block(bd);
            let o = fb.binop(Opcode::Shl, InstFlags::NONE, i, c1);
            let pa = fb.ptr_offset(acc, o);
            let va = fb.load(pa, TypeId::I16, 2);
            let pw = fb.ptr_offset(w0p, o);
            let vw = fb.load(pw, TypeId::I16, 2);
            let va32 = fb.cast(Opcode::SExt, va, TypeId::I32);
            let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
            let pr = fb.binop(Opcode::Mul, InstFlags::NONE, va32, vw32);
            let sn = fb.binop(Opcode::Add, InstFlags::NONE, s, pr);
            let inxt = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, bd, inxt);
            fb.add_phi_incoming(s_id, bd, sn);
            fb.switch_to_block(ex);
            let s64 = fb.cast(Opcode::SExt, s, TypeId::I64);
            let fl8 = fb.load(flag_ptr, TypeId::I8, 1);
            let fl64 = fb.cast(Opcode::ZExt, fl8, TypeId::I64);
            let c1000 = fb.const_int(TypeId::I64, 1000);
            let flm = fb.binop(Opcode::Mul, InstFlags::NONE, fl64, c1000);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, s64, flm);
            fb.ret(&[out]);
            fb.finish();
        }

        // Sync wrapper `sync_s4(ctx, ply)` sets `ready[p] = 1` AFTER calling `prod_s4`!
        let sync = mb.declare_function(
            "sync_s4",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(sync);
            let ctx = fb.param(0);
            let ply_v = fb.param(1);
            let e = fb.create_block();
            let hdr = fb.create_block();
            let bd = fb.create_block();
            let ex = fb.create_block();
            fb.switch_to_block(e);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c_start = fb.const_int(TypeId::I64, (known + 1) as u128);
            let c_stride = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            let o8 = fb.const_int(TypeId::I8, 1);
            let net = fb.load(ctx, TypeId::PTR, 8);
            let c8p = fb.ptr_offset(ctx, c8);
            let acc_arr = fb.load(c8p, TypeId::PTR, 8);
            let c16p = fb.ptr_offset(ctx, c16);
            let ready_arr = fb.load(c16p, TypeId::PTR, 8);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (p_id, p) = fb.phi(TypeId::I64, &[(e, c_start)]);
            let ok = fb.icmp(ICmpPred::Ule, p, ply_v);
            fb.branch(ok, bd, ex);
            fb.switch_to_block(bd);
            let pm1 = fb.binop(Opcode::Sub, InstFlags::NONE, p, c1);
            let prev_off = fb.binop(Opcode::Mul, InstFlags::NONE, pm1, c_stride);
            let prev_p = fb.ptr_offset(acc_arr, prev_off);
            let cur_off = fb.binop(Opcode::Mul, InstFlags::NONE, p, c_stride);
            let cur_p = fb.ptr_offset(acc_arr, cur_off);
            fb.call(prod, &[net, prev_p, cur_p], TypeId::VOID, None, None);
            let rp = fb.ptr_offset(ready_arr, p);
            fb.store(rp, o8, 1);
            let pn = fb.binop(Opcode::Add, InstFlags::NONE, p, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(p_id, bd, pn);
            fb.switch_to_block(ex);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller passes dynamic `ready_ptr = PtrOffset(Load(ctx + 16), ply)` to `cons_s4`!
        let caller = mb.declare_function(
            "caller_s4",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let ctx = fb.param(0);
            let ply_v = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c_stride = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            fb.call(sync, &[ctx, ply_v], TypeId::VOID, None, None);
            let net = fb.load(ctx, TypeId::PTR, 8);
            let c8p = fb.ptr_offset(ctx, c8);
            let acc_arr = fb.load(c8p, TypeId::PTR, 8);
            let ply_off = fb.binop(Opcode::Mul, InstFlags::NONE, ply_v, c_stride);
            let acc_ply = fb.ptr_offset(acc_arr, ply_off);
            let c16p = fb.ptr_offset(ctx, c16);
            let ready_arr = fb.load(c16p, TypeId::PTR, 8);
            let ready_ply = fb.ptr_offset(ready_arr, ply_v);
            let r = fb
                .call(cons, &[net, acc_ply, ready_ply], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(main_f);
            let net_slot = fb.create_slot(40, 8);
            let ctx_slot = fb.create_slot(24, 8);
            let acc_slot = fb.create_slot((max_plies * 2 * h * 2) as u32, 2);
            let ready_slot = fb.create_slot(max_plies as u32, 1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let net_p = fb.addr_of_slot(net_slot);
            let ctx_p = fb.addr_of_slot(ctx_slot);
            let acc_p = fb.addr_of_slot(acc_slot);
            let ready_p = fb.addr_of_slot(ready_slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let ch = fb.const_int(TypeId::I64, h as u128);
            let z8 = fb.const_int(TypeId::I8, 0);
            let pa = fb.addr_of_data(d_add);
            fb.store(net_p, pa, 8);
            let ps = fb.addr_of_data(d_sub);
            let np8 = fb.ptr_offset(net_p, c8);
            fb.store(np8, ps, 8);
            let pw0 = fb.addr_of_data(d_w0);
            let np16 = fb.ptr_offset(net_p, c16);
            fb.store(np16, pw0, 8);
            let pw1 = fb.addr_of_data(d_w1);
            let np24 = fb.ptr_offset(net_p, c24);
            fb.store(np24, pw1, 8);
            let np32 = fb.ptr_offset(net_p, c32);
            fb.store(np32, ch, 8);
            fb.store(ctx_p, net_p, 8);
            let cp8 = fb.ptr_offset(ctx_p, c8);
            fb.store(cp8, acc_p, 8);
            let cp16 = fb.ptr_offset(ctx_p, c16);
            fb.store(cp16, ready_p, 8);
            let rb = fb.const_int(TypeId::I64, max_plies as u128);
            fb.memset(ready_p, z8, rb, 1, false);
            let ab = fb.const_int(TypeId::I64, (max_plies * 2 * h * 2) as u128);
            fb.memset(acc_p, z8, ab, 2, false);
            let init_src = fb.addr_of_data(d_init);
            let one_b = fb.const_int(TypeId::I64, (2 * h * 2) as u128);
            let off_k = fb.const_int(TypeId::I64, (known * 2 * h * 2) as u128);
            let dst_k = fb.ptr_offset(acc_p, off_k);
            fb.memcpy(dst_k, init_src, one_b, 2, false);
            let ply_c = fb.const_int(TypeId::I64, ply as u128);
            let r = fb.call(caller, &[ctx_p, ply_c], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut m = mb.finish();
        if let Some(f) = m.defined_func_mut(prod) {
            for idx in [0, 1] {
                let p = f.params[idx];
                f.values[p.index()].flags = f.values[p.index()].flags.union(ValueFlags::READ_ONLY);
            }
        }
        // Mark `flag_ptr` (param 2) as `NO_ALIAS` on `cons_s4` — Bug S4 previously fell for this!
        if let Some(f) = m.defined_func_mut(cons) {
            for idx in [0, 1, 2] {
                let p = f.params[idx];
                f.values[p.index()].flags = f.values[p.index()]
                    .flags
                    .union(ValueFlags::READ_ONLY)
                    .union(ValueFlags::NO_ALIAS);
            }
        }
        if let Some(f) = m.defined_func_mut(sync) {
            let p0 = f.params[0];
            f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::NO_ALIAS);
        }

        let expected = run_interp(&m, main_f);
        let mut opt = m.clone();
        run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
        let actual = run_interp(&opt, main_f);
        assert_eq!(
            actual, expected,
            "Bug S4: dynamic ptr aliasing ready[ply] MUST NOT be miscompiled!"
        );
        assert!(
            !opt.functions
                .iter()
                .any(|f| f.name.contains(".__wz_sync_fused_")),
            "Bug S4: dynamic ctx-derived pointer aliasing ready[ply] MUST NOT synthesize __wz_sync_fused_"
        );
    }

    /// Regression test for Bug S5: a 1-block bottom-tested sync loop (`call_p_bb == loop_hdr == loop_latch`)
    /// with `icmp.ule p_iv, idx` executes `0..=idx+1` and MUST NOT be misclassified as top-tested `0..=idx`!
    #[test]
    fn regression_s5_single_block_bottom_tested_sync_loop_rejected() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for &(pred, expect_classified) in &[(ICmpPred::Ule, false), (ICmpPred::Ult, true)] {
            let mut mb = ModuleBuilder::new(target.clone());
            let prod = mb.declare_function(
                "prod_s5",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.ret(&[]);
                fb.finish();
            }
            let sync = mb.declare_function(
                "sync_1block",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let ctx = fb.param(0);
                let idx = fb.param(1);
                let e = fb.create_block();
                let lp = fb.create_block();
                let ex = fb.create_block();
                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c24 = fb.const_int(TypeId::I64, 24);
                let arr = fb.load(ctx, TypeId::PTR, 8);
                fb.jump(lp);
                // 1-block loop: `call_p_bb == loop_hdr == loop_latch`!
                fb.switch_to_block(lp);
                let (p_id, p) = fb.phi(TypeId::I64, &[(e, c0)]);
                let off = fb.binop(Opcode::Mul, InstFlags::NONE, p, c24);
                let elem = fb.ptr_offset(arr, off);
                fb.call(prod, &[elem, idx], TypeId::VOID, None, None);
                let pn = fb.binop(Opcode::Add, InstFlags::NONE, p, c1);
                let cont = fb.icmp(pred, p, idx);
                fb.branch(cont, lp, ex);
                fb.add_phi_incoming(p_id, lp, pn);
                fb.switch_to_block(ex);
                fb.ret(&[]);
                fb.finish();
            }
            let m = mb.finish();
            let mut producers = FxHashMap::default();
            producers.insert(
                prod,
                ProducerInfo {
                    dst: ParamBufAccess {
                        param_idx: 0,
                        field_off: None,
                    },
                },
            );
            let sfn = m.defined_func(sync).unwrap();
            let res = classify_sync_wrapper(sfn, &producers);
            assert_eq!(
                res.is_some(),
                expect_classified,
                "Bug S5: 1-block bottom-tested loop with pred={pred:?} expect_classified={expect_classified}"
            );
        }
    }

    /// Regression test for Bug S6: sync entry no-op guard matching MUST compare `load_ty` (so `i8`
    /// never matches `ptr`/`i64` at the same offset) AND reject stale pre-`call_s` loads separated
    /// from `call_s` by an intervening write!
    #[test]
    fn regression_s6_sync_noop_guard_load_type_and_freshness() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let prod = mb.declare_function("p_s6", vec![TypeId::PTR], vec![], CallingConv::Rust);
        let cons = mb.declare_function(
            "c_s6",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let sync = mb.declare_function(
            "s_s6",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        for f in [prod] {
            let mut fb = mb.build_function(f);
            let b = fb.create_block();
            fb.switch_to_block(b);
            fb.ret(&[]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(cons);
            let b = fb.create_block();
            fb.switch_to_block(b);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        {
            // Sync `s_s6`: entry guards on `Load(ctx + 64): PTR == null -> ret`
            let mut fb = mb.build_function(sync);
            let ctx = fb.param(0);
            let e = fb.create_block();
            let ret_bb = fb.create_block();
            let body = fb.create_block();
            fb.switch_to_block(e);
            let c64 = fb.const_int(TypeId::I64, 64);
            let p64 = fb.ptr_offset(ctx, c64);
            let v = fb.load(p64, TypeId::PTR, 8);
            let nullp = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, v, nullp);
            fb.branch(is_null, ret_bb, body);
            fb.switch_to_block(ret_bb);
            fb.ret(&[]);
            fb.switch_to_block(body);
            fb.call(prod, &[ctx], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller A: compares `Load(ctx + 64): I8 == 0` (WRONG TYPE vs PTR!).
        let caller_ty = mb.declare_function(
            "caller_s6_wrong_ty",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_ty);
            let ctx = fb.param(0);
            let idx = fb.param(1);
            let e = fb.create_block();
            let act = fb.create_block();
            let alt = fb.create_block();
            fb.switch_to_block(e);
            let c64 = fb.const_int(TypeId::I64, 64);
            let c24 = fb.const_int(TypeId::I64, 24);
            let z8 = fb.const_int(TypeId::I8, 0);
            fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
            let p64 = fb.ptr_offset(ctx, c64);
            let b8 = fb.load(p64, TypeId::I8, 1);
            let cond = fb.icmp(ICmpPred::Eq, b8, z8);
            fb.branch(cond, alt, act);
            fb.switch_to_block(act);
            let off = fb.binop(Opcode::Mul, InstFlags::NONE, idx, c24);
            let elem = fb.ptr_offset(ctx, off);
            let r = fb.call(cons, &[elem], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.switch_to_block(alt);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }

        // Caller B: loads `Load(ctx + 64): PTR` BEFORE a `Store(ctx + 64, nonnull)` BEFORE `call_s`!
        let caller_stale = mb.declare_function(
            "caller_s6_stale_load",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_stale);
            let ctx = fb.param(0);
            let idx = fb.param(1);
            let nonnull = fb.param(2);
            let e = fb.create_block();
            let act = fb.create_block();
            let alt = fb.create_block();
            fb.switch_to_block(e);
            let c64 = fb.const_int(TypeId::I64, 64);
            let c24 = fb.const_int(TypeId::I64, 24);
            let p64 = fb.ptr_offset(ctx, c64);
            let stale_v = fb.load(p64, TypeId::PTR, 8);
            fb.store(p64, nonnull, 8);
            fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
            let nullp = fb.const_zero(TypeId::PTR);
            let cond = fb.icmp(ICmpPred::Eq, stale_v, nullp);
            fb.branch(cond, alt, act);
            fb.switch_to_block(act);
            let off = fb.binop(Opcode::Mul, InstFlags::NONE, idx, c24);
            let elem = fb.ptr_offset(ctx, off);
            let r = fb.call(cons, &[elem], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.switch_to_block(alt);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }

        let m = mb.finish();
        let sfn = m.defined_func(sync).unwrap();
        let guard = detect_sync_entry_noop_guard(sfn, sfn.params[0]).expect("guard detected");
        assert_eq!(guard.load_ty, TypeId::PTR);

        let mut producers = FxHashMap::default();
        producers.insert(
            prod,
            ProducerInfo {
                dst: ParamBufAccess {
                    param_idx: 0,
                    field_off: None,
                },
            },
        );
        let mut consumers = FxHashMap::default();
        consumers.insert(
            cons,
            ConsumerInfo {
                srcs: vec![ParamBufAccess {
                    param_idx: 0,
                    field_off: None,
                }],
                wrapper_of: None,
            },
        );
        let mut sync_wrappers = FxHashMap::default();
        sync_wrappers.insert(
            sync,
            SyncWrapperInfo {
                prod_fid: prod,
                ctx_param_idx: 0,
                idx_param_idx: 1,
                arr_ptr_field_off: None,
                arr_elem_stride: 24,
                call_p_bb: BlockId::new(2),
                call_p_iid: InstId::new(0),
                loop_hdr: BlockId::new(2),
                loop_blocks: vec![BlockId::new(2)],
                p_iv_val: ValueId::INVALID,
                inclusive_end: true,
                entry_noop_guard: Some(guard),
            },
        );

        assert!(
            find_caller_pc_pair(
                m.defined_func(caller_ty).unwrap(),
                &producers,
                &consumers,
                &sync_wrappers,
            )
            .is_none(),
            "Bug S6: i8 load at ctx+64 MUST NOT match PTR noop guard at ctx+64"
        );
        assert!(
            find_caller_pc_pair(
                m.defined_func(caller_stale).unwrap(),
                &producers,
                &consumers,
                &sync_wrappers,
            )
            .is_none(),
            "Bug S6: stale pre-call_s load across Store(ctx+64) MUST NOT match noop guard"
        );
    }

    /// Regression test for the 3 minor fixes:
    /// 1. `extract_01_bit_rec` only strips `Shl(_, 8)` inside `Trunc` when result width `<= 8` bits.
    /// 2. `intervening_loads_safe_across_sync` uses exact `byte_size` (catching `V128` overlap),
    ///    exact const length for `Memcpy`/`Memset` (fail-closed on non-const), and `classify_inst_effect`.
    /// 3. `try_splice_consumer_into_two_half_producer_loop` updates `cand.lp_ph = cont_bb` when
    ///    `fast_bb` splits for readonly bounds guards.
    #[test]
    fn regression_minor_fixes_extract01_byte_size_and_stale_lp_ph() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // --- Minor #2: `extract_01_bit_rec` on Trunc to i16 vs Trunc to i8 ---
        {
            let mut mb = ModuleBuilder::new(target.clone());
            let fid = mb.declare_function(
                "extract_test",
                vec![TypeId::I1, TypeId::I1],
                vec![TypeId::I16],
                CallingConv::Rust,
            );
            let (tr16_v, tr8_v, b0_v) = {
                let mut fb = mb.build_function(fid);
                let b0 = fb.param(0);
                let b1 = fb.param(1);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let z0 = fb.cast(Opcode::ZExt, b0, TypeId::I32);
                let z1 = fb.cast(Opcode::ZExt, b1, TypeId::I32);
                let c8 = fb.const_int(TypeId::I32, 8);
                let sh = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
                let packed = fb.binop(Opcode::Or, InstFlags::NONE, z0, sh);
                let tr16 = fb.cast(Opcode::Trunc, packed, TypeId::I16);
                let tr8 = fb.cast(Opcode::Trunc, packed, TypeId::I8);
                fb.ret(&[tr16]);
                fb.finish();
                (tr16, tr8, b0)
            };
            let m = mb.finish();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                extract_01_bit(f, tr16_v),
                None,
                "Minor #2: Trunc(i32 -> i16) of Or(b0, b1 << 8) keeps bit 8 and MUST return None!"
            );
            assert_eq!(
                extract_01_bit(f, tr8_v),
                Some((b0_v, true)),
                "Minor #2: Trunc(i32 -> i8) of Or(b0, b1 << 8) cleanly extracts low bit b0"
            );
        }

        // --- Minor #1: `intervening_loads_safe_across_sync` V128 overlap & non-const memcpy ---
        for &mode in &[0u8, 1u8] {
            let mut mb = ModuleBuilder::new(target.clone());
            let sync = mb.declare_function(
                "sync_m1",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let ctx = fb.param(0);
                let dyn_len = fb.param(1);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                if mode == 0 {
                    // Store i64 at `ctx + 16` (bytes [16, 24)), overlapping caller's V128 load at `ctx + 8` ([8, 24))!
                    let c16 = fb.const_int(TypeId::I64, 16);
                    let p16 = fb.ptr_offset(ctx, c16);
                    let v = fb.const_int(TypeId::I64, 42);
                    fb.store(p16, v, 8);
                } else {
                    // Non-constant length memset on `ctx + 0` (could write `ctx + 128`)!
                    let z8 = fb.const_int(TypeId::I8, 0);
                    fb.memset(ctx, z8, dyn_len, 1, false);
                }
                fb.ret(&[]);
                fb.finish();
            }
            let cons = mb.declare_function(
                "cons_m1",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
                fb.finish();
            }
            let caller = mb.declare_function(
                "caller_m1",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut call_s_iid = InstId::INVALID;
            let mut call_c_iid = InstId::INVALID;
            {
                let mut fb = mb.build_function(caller);
                let ctx = fb.param(0);
                let idx = fb.param(1);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
                if mode == 0 {
                    let c8 = fb.const_int(TypeId::I64, 8);
                    let p8 = fb.ptr_offset(ctx, c8);
                    let v128_ty = TypeId::vec(VecWidth::V128, LaneType::I8);
                    let _v = fb.load(p8, v128_ty, 8);
                } else {
                    let c128 = fb.const_int(TypeId::I64, 128);
                    let p128 = fb.ptr_offset(ctx, c128);
                    let _v = fb.load(p128, TypeId::I64, 8);
                }
                let r = fb.call(cons, &[ctx], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let m = mb.finish();
            let cfn = m.defined_func(caller).unwrap();
            for iid in cfn.block_insts(BlockId::new(0)) {
                if cfn.insts[iid.index()].op == Opcode::Call {
                    if !call_s_iid.is_valid() {
                        call_s_iid = iid;
                    } else {
                        call_c_iid = iid;
                    }
                }
            }
            let sp = SyncPair {
                sync_fid: sync,
                cons_fid: cons,
                call_s_bb: BlockId::new(0),
                call_s_iid,
                call_c_bb: BlockId::new(0),
                call_c_iid,
                intervening_blocks: Vec::new(),
                c_src_param_idx: 0,
            };
            let sinfo = SyncWrapperInfo {
                prod_fid: sync,
                ctx_param_idx: 0,
                idx_param_idx: 1,
                arr_ptr_field_off: None,
                arr_elem_stride: 24,
                call_p_bb: BlockId::new(0),
                call_p_iid: InstId::new(0),
                loop_hdr: BlockId::new(0),
                loop_blocks: vec![BlockId::new(0)],
                p_iv_val: ValueId::INVALID,
                inclusive_end: true,
                entry_noop_guard: None,
            };
            let s_args = [cfn.params[0], cfn.params[1]];
            assert!(
                !intervening_loads_safe_across_sync(&m, cfn, &sp, &sinfo, cfn.params[0], &s_args),
                "Minor #1 (mode={mode}): V128 overlap / non-const memset MUST return false!"
            );
        }

        // --- Minor #3: `cand.lp_ph == fast_bb` split when readonly weights check is hoisted ---
        {
            let h = 256usize;
            let from: Vec<i16> = (0..2 * h).map(|i| ((i * 13) % 140) as i16 - 40).collect();
            let add: Vec<i16> = (0..h).map(|i| ((i * 5) % 30) as i16 - 10).collect();
            let sub: Vec<i16> = (0..h).map(|i| ((i * 7) % 25) as i16 - 5).collect();
            let w0: Vec<i16> = (0..h).map(|i| ((i * 11) % 90) as i16 - 45).collect();
            let w1: Vec<i16> = (0..h).map(|i| ((i * 17) % 90) as i16 - 45).collect();

            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_add = mb.add_data("add", 2, DataSection::Rodata, i16_bytes(&add));
            let d_sub = mb.add_data("sub", 2, DataSection::Rodata, i16_bytes(&sub));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0));
            let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1));

            // Producer whose entry block IS `lp_ph` (so after inlining into `fast_bb`, `cand.lp_ph == fast_bb`!)
            let prod = mb.declare_function(
                "prod_m3",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let arm_sel = fb.param(3);
                let e = fb.create_block();
                let vhdr = fb.create_block();
                let vbd = fb.create_block();
                let arm0_hdr = fb.create_block();
                let arm0_bd = fb.create_block();
                let arm0_ex = fb.create_block();
                let arm1_hdr = fb.create_block();
                let arm1_bd = fb.create_block();
                let arm1_ex = fb.create_block();
                let latch = fb.create_block();
                let done = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c2 = fb.const_int(TypeId::I64, 2);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c32 = fb.const_int(TypeId::I64, 32);
                let pa = fb.load(net, TypeId::PTR, 8);
                let pn8 = fb.ptr_offset(net, c8);
                let ps = fb.load(pn8, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                fb.jump(vhdr);

                fb.switch_to_block(vhdr);
                let (v_id, view) = fb.phi(TypeId::I64, &[(e, c0)]);
                let vok = fb.icmp(ICmpPred::Ult, view, c2);
                fb.branch(vok, vbd, done);
                fb.switch_to_block(vbd);
                let v_next = fb.binop(Opcode::Add, InstFlags::NONE, view, c1);
                let elem_off = fb.binop(Opcode::Mul, InstFlags::NONE, hv, view);
                let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, elem_off, c1);
                let from_p = fb.ptr_offset(src, byte_off);
                let to_p = fb.ptr_offset(dst, byte_off);
                let is_a0 = fb.icmp(ICmpPred::Eq, arm_sel, c0);
                fb.branch(is_a0, arm0_hdr, arm1_hdr);

                // Hot arm 0
                fb.switch_to_block(arm0_hdr);
                let (i0_id, i0) = fb.phi(TypeId::I64, &[(vbd, c0)]);
                let ok0 = fb.icmp(ICmpPred::Ult, i0, hv);
                fb.branch(ok0, arm0_bd, arm0_ex);
                fb.switch_to_block(arm0_bd);
                let o0 = fb.binop(Opcode::Shl, InstFlags::NONE, i0, c1);
                let pf0 = fb.ptr_offset(from_p, o0);
                let vf0 = fb.load(pf0, TypeId::I16, 2);
                let pa0 = fb.ptr_offset(pa, o0);
                let va0 = fb.load(pa0, TypeId::I16, 2);
                let ps0 = fb.ptr_offset(ps, o0);
                let vs0 = fb.load(ps0, TypeId::I16, 2);
                let u0 = fb.binop(Opcode::Add, InstFlags::NONE, vf0, va0);
                let r0 = fb.binop(Opcode::Sub, InstFlags::NONE, u0, vs0);
                let pt0 = fb.ptr_offset(to_p, o0);
                fb.store(pt0, r0, 2);
                let i0n = fb.binop(Opcode::Add, InstFlags::NONE, i0, c1);
                fb.jump(arm0_hdr);
                fb.add_phi_incoming(i0_id, arm0_bd, i0n);
                fb.switch_to_block(arm0_ex);
                fb.jump(latch);

                // Hot arm 1
                fb.switch_to_block(arm1_hdr);
                let (i1_id, i1) = fb.phi(TypeId::I64, &[(vbd, c0)]);
                let ok1 = fb.icmp(ICmpPred::Ult, i1, hv);
                fb.branch(ok1, arm1_bd, arm1_ex);
                fb.switch_to_block(arm1_bd);
                let o1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
                let pf1 = fb.ptr_offset(from_p, o1);
                let vf1 = fb.load(pf1, TypeId::I16, 2);
                let pa1 = fb.ptr_offset(pa, o1);
                let va1 = fb.load(pa1, TypeId::I16, 2);
                let u1 = fb.binop(Opcode::Add, InstFlags::NONE, vf1, va1);
                let pt1 = fb.ptr_offset(to_p, o1);
                fb.store(pt1, u1, 2);
                let i1n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
                fb.jump(arm1_hdr);
                fb.add_phi_incoming(i1_id, arm1_bd, i1n);
                fb.switch_to_block(arm1_ex);
                fb.jump(latch);

                fb.switch_to_block(latch);
                fb.jump(vhdr);
                fb.add_phi_incoming(v_id, latch, v_next);
                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.finish();
            }

            // Consumer with a readonly `net.w_len >= h` cold check BEFORE `C_A` (forcing `fast_bb` to split!)
            let cons = mb.declare_function(
                "cons_m3",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let net = fb.param(0);
                let acc = fb.param(1);
                let e = fb.create_block();
                let chk_ok = fb.create_block();
                let chk_trap = fb.create_block();
                let ca_hdr = fb.create_block();
                let ca_bd = fb.create_block();
                let ia_hdr = fb.create_block();
                let ia_bd = fb.create_block();
                let ca_lt = fb.create_block();
                let mid = fb.create_block();
                let cb_hdr = fb.create_block();
                let cb_bd = fb.create_block();
                let ib_hdr = fb.create_block();
                let ib_bd = fb.create_block();
                let cb_lt = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(e);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c9 = fb.const_int(TypeId::I64, 9);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c40 = fb.const_int(TypeId::I64, 40);
                let c256 = fb.const_int(TypeId::I64, 256);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                let pn16 = fb.ptr_offset(net, c16);
                let w0p = fb.load(pn16, TypeId::PTR, 8);
                let pn24 = fb.ptr_offset(net, c24);
                let w1p = fb.load(pn24, TypeId::PTR, 8);
                let pn32 = fb.ptr_offset(net, c32);
                let hv = fb.load(pn32, TypeId::I64, 8);
                let pn40 = fb.ptr_offset(net, c40);
                let wlen = fb.load(pn40, TypeId::I64, 8);
                let w_ok = fb.icmp(ICmpPred::Uge, wlen, hv);
                fb.branch(w_ok, chk_ok, chk_trap);

                fb.switch_to_block(chk_trap);
                fb.trap(wz_ir::TrapCode::BoundsCheck);

                fb.switch_to_block(chk_ok);
                let h_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, hv, c1);
                let half1 = fb.ptr_offset(acc, h_bytes);
                let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, hv, c8);
                fb.jump(ca_hdr);

                fb.switch_to_block(ca_hdr);
                let (cia_id, cia) = fb.phi(TypeId::I64, &[(chk_ok, c0)]);
                let (sa_id, sa) = fb.phi(TypeId::I64, &[(chk_ok, c0)]);
                let ca_ok = fb.icmp(ICmpPred::Ult, cia, chunks);
                fb.branch(ca_ok, ca_bd, mid);
                fb.switch_to_block(ca_bd);
                let off_ca = fb.binop(Opcode::Shl, InstFlags::NONE, cia, c9);
                let pa_c = fb.ptr_offset(acc, off_ca);
                let pwa = fb.ptr_offset(w0p, off_ca);
                fb.jump(ia_hdr);
                fb.switch_to_block(ia_hdr);
                let (ja_id, ja) = fb.phi(TypeId::I64, &[(ca_bd, c0)]);
                let (aa_id, aa) = fb.phi(TypeId::I32, &[(ca_bd, z32)]);
                let ia_ok = fb.icmp(ICmpPred::Ult, ja, c256);
                fb.branch(ia_ok, ia_bd, ca_lt);
                fb.switch_to_block(ia_bd);
                let joa = fb.binop(Opcode::Shl, InstFlags::NONE, ja, c1);
                let p_va = fb.ptr_offset(pa_c, joa);
                let va = fb.load(p_va, TypeId::I16, 2);
                let p_wa = fb.ptr_offset(pwa, joa);
                let wa = fb.load(p_wa, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, va, hi16);
                let x_hi = fb.select(c_hi, va, hi16);
                let c_lo = fb.icmp(ICmpPred::Slt, va, lo16);
                let x = fb.select(c_lo, lo16, x_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wa);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod_a = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let aa_n = fb.binop(Opcode::Add, InstFlags::NONE, aa, prod_a);
                let ja_n = fb.binop(Opcode::Add, InstFlags::NONE, ja, c1);
                fb.jump(ia_hdr);
                fb.add_phi_incoming(ja_id, ia_bd, ja_n);
                fb.add_phi_incoming(aa_id, ia_bd, aa_n);
                fb.switch_to_block(ca_lt);
                let aa64 = fb.cast(Opcode::SExt, aa, TypeId::I64);
                let sa_n = fb.binop(Opcode::Add, InstFlags::NONE, sa, aa64);
                let cia_n = fb.binop(Opcode::Add, InstFlags::NONE, cia, c1);
                fb.jump(ca_hdr);
                fb.add_phi_incoming(cia_id, ca_lt, cia_n);
                fb.add_phi_incoming(sa_id, ca_lt, sa_n);

                fb.switch_to_block(mid);
                fb.jump(cb_hdr);

                fb.switch_to_block(cb_hdr);
                let (cib_id, cib) = fb.phi(TypeId::I64, &[(mid, c0)]);
                let (sb_id, sb) = fb.phi(TypeId::I64, &[(mid, sa)]);
                let cb_ok = fb.icmp(ICmpPred::Ult, cib, chunks);
                fb.branch(cb_ok, cb_bd, exit);
                fb.switch_to_block(cb_bd);
                let off_cb = fb.binop(Opcode::Shl, InstFlags::NONE, cib, c9);
                let pb_c = fb.ptr_offset(half1, off_cb);
                let pwb = fb.ptr_offset(w1p, off_cb);
                fb.jump(ib_hdr);
                fb.switch_to_block(ib_hdr);
                let (jb_id, jb) = fb.phi(TypeId::I64, &[(cb_bd, c0)]);
                let (ab_id, ab) = fb.phi(TypeId::I32, &[(cb_bd, z32)]);
                let ib_ok = fb.icmp(ICmpPred::Ult, jb, c256);
                fb.branch(ib_ok, ib_bd, cb_lt);
                fb.switch_to_block(ib_bd);
                let job = fb.binop(Opcode::Shl, InstFlags::NONE, jb, c1);
                let p_vb = fb.ptr_offset(pb_c, job);
                let vb = fb.load(p_vb, TypeId::I16, 2);
                let p_wb = fb.ptr_offset(pwb, job);
                let wb = fb.load(p_wb, TypeId::I16, 2);
                let c_hi2 = fb.icmp(ICmpPred::Slt, vb, hi16);
                let x_hi2 = fb.select(c_hi2, vb, hi16);
                let c_lo2 = fb.icmp(ICmpPred::Slt, vb, lo16);
                let x2 = fb.select(c_lo2, lo16, x_hi2);
                let xw2 = fb.binop(Opcode::Mul, InstFlags::NONE, x2, wb);
                let xw32_2 = fb.cast(Opcode::SExt, xw2, TypeId::I32);
                let x32_2 = fb.cast(Opcode::SExt, x2, TypeId::I32);
                let prod_b = fb.binop(Opcode::Mul, InstFlags::NONE, xw32_2, x32_2);
                let ab_n = fb.binop(Opcode::Add, InstFlags::NONE, ab, prod_b);
                let jb_n = fb.binop(Opcode::Add, InstFlags::NONE, jb, c1);
                fb.jump(ib_hdr);
                fb.add_phi_incoming(jb_id, ib_bd, jb_n);
                fb.add_phi_incoming(ab_id, ib_bd, ab_n);
                fb.switch_to_block(cb_lt);
                let ab64 = fb.cast(Opcode::SExt, ab, TypeId::I64);
                let sb_n = fb.binop(Opcode::Add, InstFlags::NONE, sb, ab64);
                let cib_n = fb.binop(Opcode::Add, InstFlags::NONE, cib, c1);
                fb.jump(cb_hdr);
                fb.add_phi_incoming(cib_id, cb_lt, cib_n);
                fb.add_phi_incoming(sb_id, cb_lt, sb_n);

                fb.switch_to_block(exit);
                fb.ret(&[sb]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "caller_m3",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let net = fb.param(0);
                let src = fb.param(1);
                let dst = fb.param(2);
                let sel = fb.param(3);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(prod, &[net, src, dst, sel], TypeId::VOID, None, None);
                let r = fb.call(cons, &[net, dst], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let net_slot = fb.create_slot(48, 8);
                let dst_slot = fb.create_slot((2 * h * 2) as u32, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let net_p = fb.addr_of_slot(net_slot);
                let dst_p = fb.addr_of_slot(dst_slot);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                let c40 = fb.const_int(TypeId::I64, 40);
                let ch = fb.const_int(TypeId::I64, h as u128);
                let pa = fb.addr_of_data(d_add);
                fb.store(net_p, pa, 8);
                let ps = fb.addr_of_data(d_sub);
                let np8 = fb.ptr_offset(net_p, c8);
                fb.store(np8, ps, 8);
                let pw0 = fb.addr_of_data(d_w0);
                let np16 = fb.ptr_offset(net_p, c16);
                fb.store(np16, pw0, 8);
                let pw1 = fb.addr_of_data(d_w1);
                let np24 = fb.ptr_offset(net_p, c24);
                fb.store(np24, pw1, 8);
                let np32 = fb.ptr_offset(net_p, c32);
                fb.store(np32, ch, 8);
                let np40 = fb.ptr_offset(net_p, c40);
                fb.store(np40, ch, 8);
                let src_p = fb.addr_of_data(d_from);
                let r = fb
                    .call(caller, &[net_p, src_p, dst_p, c0], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let mut m = mb.finish();
            for fid in [prod, cons] {
                if let Some(f) = m.defined_func_mut(fid) {
                    let p0 = f.params[0];
                    f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::READ_ONLY);
                }
            }
            if let Some(f) = m.defined_func_mut(prod) {
                let p1 = f.params[1];
                f.values[p1.index()].flags = f.values[p1.index()].flags.union(ValueFlags::READ_ONLY);
            }
            let expected = run_interp(&m, main_f);
            let mut opt = m.clone();
            run_fuse_and_simd_pipeline(&mut opt, OptLevel::Aggressive, target);
            let actual = run_interp(&opt, main_f);
            assert_eq!(actual, expected, "Minor #3: split fast_bb == lp_ph must be bit-exact!");
            let fused = opt
                .functions
                .iter()
                .find(|f| f.name.contains(".__wz_fused_"))
                .expect("Minor #3: must synthesize __wz_fused_");
            let has_fused_simd = (0..fused.blocks.len()).any(|bi| {
                let bb = BlockId::from_usize(bi);
                let mut vs = 0usize;
                let mut vm = 0usize;
                for iid in fused.block_insts(bb) {
                    let inst = fused.insts[iid.index()];
                    if inst.op == Opcode::Store
                        && fused
                            .value_type(ValueId::new(fused.inst_raw_operands(&inst)[1]))
                            .is_some_and(|t| t.is_vec())
                    {
                        vs += 1;
                    }
                    if inst.op == Opcode::Mul
                        && fused
                            .value_type(inst.result)
                            .is_some_and(|t| t.vec_info().is_some_and(|(_, lt, _)| lt == LaneType::I32))
                    {
                        vm += 1;
                    }
                }
                vs >= 4 && vm >= 4
            });
            assert!(
                has_fused_simd,
                "Minor #3: cand.lp_ph updated to cont_bb must allow loop-embedded fused SIMD!"
            );
        }
    }

    /// Regression test for Fix 1: `callee_only_touches_args_or_alloc` accepts:
    /// - extern `__rdl_alloc` / `___rdl_dealloc` / v0 `_RNv...7___rustc13___rdl_realloc` / `__rdl_oom`,
    /// - extern `alloc::alloc::Global as core::alloc::Allocator::grow` (v0 & legacy),
    /// - Fat-LTO defined `_RNv...7___rustc14___rust_dealloc` forwarding to extern `___rdl_dealloc`,
    /// and rejects:
    /// - a defined custom `#[global_allocator]` wrapper writing a writable user global,
    /// - an unknown external function.
    #[test]
    fn regression_allocator_rdl_and_global_trait_recognition() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let rdl_alloc = mb.declare_extern(
            "___rdl_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let rdl_dealloc = mb.declare_extern(
            "_RNvCsc4aNUjb6LIV_7___rustc13___rdl_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let rdl_realloc = mb.declare_extern(
            "_RNvCsc4aNUjb6LIV_7___rustc13___rdl_realloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let rdl_oom = mb.declare_extern(
            "___rdl_oom",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let global_grow = mb.declare_extern(
            "_RNvXs1_NtCs0Y9qVIp3Wl0_5alloc5allocNtB5_6GlobalNtNtCsjccnkZYuDsx_4core5alloc9Allocator4grow",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::PTR, TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let unknown_ext = mb.declare_extern(
            "mystery_side_effect_fn",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
        );

        // Fat-LTO defined shim `_RNv...7___rustc14___rust_dealloc` -> extern `___rdl_dealloc`.
        let defined_shim = mb.declare_function(
            "_RNvCsc4aNUjb6LIV_7___rustc14___rust_dealloc",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(defined_shim);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let p2 = fb.param(2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(rdl_dealloc, &[p0, p1, p2], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        // Custom defined `#[global_allocator]` wrapper that writes a writable global -> MUST reject!
        let user_global = mb.add_data("user_alloc_counter", 8, DataSection::Data, vec![0; 8]);
        let bad_custom_shim = mb.declare_function(
            "_RNvCsc4aNUjb6LIV_7___rustc12___rust_alloc",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(bad_custom_shim);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let gp = fb.addr_of_data(user_global);
            fb.store(gp, p0, 8);
            let r = fb.call(rdl_alloc, &[p0, p1], TypeId::PTR, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // Wrapper calling `defined_shim`, `rdl_realloc`, `global_grow`, `rdl_oom`.
        let helper = mb.declare_function(
            "alloc_user",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let p0 = fb.param(0);
            let n = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.call(rdl_alloc, &[n, c8], TypeId::PTR, None, None).unwrap();
            let p2 = fb
                .call(rdl_realloc, &[p1, n, c8, n], TypeId::PTR, None, None)
                .unwrap();
            let _ = fb.call(global_grow, &[p0, p2, n, c8, n, c8], TypeId::VOID, None, None);
            fb.call(defined_shim, &[p2, n, c8], TypeId::VOID, None, None);
            fb.call(rdl_oom, &[n, c8], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let m = mb.finish();
        for fid in [rdl_alloc, rdl_dealloc, rdl_realloc, rdl_oom, global_grow, defined_shim, helper]
        {
            let mut vis = FxHashSet::default();
            assert!(
                callee_only_touches_args_or_alloc(&m, fid, None, &mut vis),
                "expected allocator/wrapper {fid:?} to be accepted"
            );
        }
        for fid in [bad_custom_shim, unknown_ext] {
            let mut vis = FxHashSet::default();
            assert!(
                !callee_only_touches_args_or_alloc(&m, fid, None, &mut vis),
                "expected non-allocator/writable-global callee {fid:?} to be rejected"
            );
        }
    }

    /// Regression test for Bug A (`AddrOfSlot` decodes `SlotId` from operand 0, NOT `.aux`),
    /// Bug B (`sync_helper_cache` hit must NOT skip `verify_sync_post_call_noalias_with_consumer`),
    /// and Bug C (writable global passed to `C` with `ctx: NO_ALIAS` and `Some(store_off)` rejected;
    /// read-only global accepted).
    #[test]
    fn regression_bugs_a_b_c_sync_post_call_slot_cache_and_writable_global() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());

        // Helper: add an extra PTR param `extra_p` to `net_score` (and a dummy load from it)
        // so we can control what argument `caller` passes to `C`!
        let add_extra_c_param = |m: &mut Module| -> (FuncId, FuncId, FuncId, FuncId) {
            let prod_fid = m.functions.iter().find(|f| f.name == "net_update").unwrap().id;
            let sync_fid = m.functions.iter().find(|f| f.name == "sync_accs").unwrap().id;
            let cons_fid = m.functions.iter().find(|f| f.name == "net_score").unwrap().id;
            let caller_fid = m.functions.iter().find(|f| f.name == "search_eval").unwrap().id;
            {
                let f = m.defined_func_mut(cons_fid).unwrap();
                f.sig.params.push(TypeId::PTR);
                f.sig.canonicalize_attrs();
                let p3 = f.alloc_value(3, TypeId::PTR, ValueFlags::IS_PARAM);
                f.params.push(p3);
            }
            // Mark `ctx` on `sync_accs` as `NO_ALIAS` (just like Rust `&mut Searcher`).
            {
                let f = m.defined_func_mut(sync_fid).unwrap();
                let p0 = f.params[0];
                f.values[p0.index()].flags = f.values[p0.index()].flags.union(ValueFlags::NO_ALIAS);
            }
            (prod_fid, sync_fid, cons_fid, caller_fid)
        };

        // --- Bug A: escaping `slot_1` while `slot_0` is `NoEscape` MUST be rejected ---
        {
            let (mut m, _entry) = build_sync_wrapper_2half_module(target.clone(), 2, 3, false);
            let (prod_fid, sync_fid, cons_fid, caller_fid) = add_extra_c_param(&mut m);
            {
                let f = m.defined_func_mut(caller_fid).unwrap();
                // slot_0: NoEscape; slot_1: GlobalEscape (address stored into `ctx`).
                let s0 = f.create_slot(wz_ir::StackSlot {
                    size: 8,
                    align: 8,
                    addr_taken: false,
                    name: None,
                });
                let s1 = f.create_slot(wz_ir::StackSlot {
                    size: 8,
                    align: 8,
                    addr_taken: true,
                    name: None,
                });
                assert_eq!(s0.index(), 0);
                assert_eq!(s1.index(), 1);
                let call_s_iid = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(sync_fid)
                    })
                    .unwrap();
                let call_c_iid = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(cons_fid)
                    })
                    .unwrap();
                let a1_id = InstId::from_usize(f.insts.len());
                let a1_v = f.alloc_value(a1_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (o1, l1) = f.push_operands(&[s1.raw()]);
                f.insert_inst_before(
                    call_s_iid,
                    Inst {
                        op: Opcode::AddrOfSlot,
                        flags: InstFlags::NONE,
                        result: a1_v,
                        ops_start: o1,
                        ops_len: l1,
                        aux: 0,
                    },
                );
                // Escape `slot_1` BEFORE `call_s` by storing its address into `*ctx`!
                let ctx_p = f.params[0];
                let (so, sl) = f.push_operands(&[ctx_p.raw(), a1_v.raw(), 8]);
                f.insert_inst_before(
                    call_s_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: so,
                        ops_len: sl,
                        aux: 0,
                    },
                );
                // Pass `a1_v` (`AddrOfSlot(slot_1)`) as 4th argument to `cons_fid`.
                let mut ops = f.inst_raw_operands(&f.insts[call_c_iid.index()]).to_vec();
                ops.push(a1_v.raw());
                let (no, nl) = f.push_operands(&ops);
                f.insts[call_c_iid.index()].ops_start = no;
                f.insts[call_c_iid.index()].ops_len = nl;
            }
            let mut prods = FxHashMap::default();
            let pinfo = classify_producer(m.defined_func(prod_fid).unwrap(), &cfg).unwrap();
            prods.insert(prod_fid, pinfo.clone());
            let mut conss = FxHashMap::default();
            let cinfo = classify_consumer(m.defined_func(cons_fid).unwrap(), &cfg).unwrap();
            conss.insert(cons_fid, cinfo.clone());
            let mut syncs = FxHashMap::default();
            let sinfo = classify_sync_wrapper(m.defined_func(sync_fid).unwrap(), &prods).unwrap();
            syncs.insert(sync_fid, sinfo.clone());
            let CallerPair::Sync(sp) =
                find_caller_pc_pair(m.defined_func(caller_fid).unwrap(), &prods, &conss, &syncs)
                    .unwrap()
            else {
                panic!("expected Sync pair");
            };
            let (_, ctx_map) =
                build_sync_inner_direct_spec(&m, caller_fid, &sinfo, &pinfo, &cinfo, &sp).unwrap();
            assert!(
                !verify_sync_post_call_noalias_with_consumer(
                    &m,
                    m.defined_func(sync_fid).unwrap(),
                    m.defined_func(caller_fid).unwrap(),
                    m.defined_func(cons_fid).unwrap(),
                    &sinfo,
                    &sp,
                    &ctx_map,
                ),
                "Bug A: GlobalEscape slot_1 (while slot_0 is NoEscape) MUST be rejected!"
            );
        }

        // --- Bug C: writable global with `ctx: NO_ALIAS` & `Some(store_off)` rejected; RO global accepted ---
        for &is_writable in &[true, false] {
            let (mut m, _entry) = build_sync_wrapper_2half_module(target.clone(), 2, 3, false);
            let (prod_fid, sync_fid, cons_fid, caller_fid) = add_extra_c_param(&mut m);
            let did = DataId::from_usize(m.data_objects.len());
            m.data_objects.push(wz_ir::DataObject {
                id: did,
                name: if is_writable {
                    "g_writable".into()
                } else {
                    "g_readonly".into()
                },
                align: 8,
                section: if is_writable {
                    DataSection::Data
                } else {
                    DataSection::Rodata
                },
                linkage: Linkage::Internal,
                visibility: Visibility::Hidden,
                writable: is_writable,
                bytes: vec![0; 16],
                relocs: vec![],
            });
            {
                let f = m.defined_func_mut(caller_fid).unwrap();
                let call_c_iid = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(cons_fid)
                    })
                    .unwrap();
                let g_id = InstId::from_usize(f.insts.len());
                let g_v = f.alloc_value(g_id.raw(), TypeId::PTR, ValueFlags::NONE);
                let (go, gl) = f.push_operands(&[did.raw()]);
                f.insert_inst_before(
                    call_c_iid,
                    Inst {
                        op: Opcode::AddrOfGlobal,
                        flags: InstFlags::NONE,
                        result: g_v,
                        ops_start: go,
                        ops_len: gl,
                        aux: 0,
                    },
                );
                let mut ops = f.inst_raw_operands(&f.insts[call_c_iid.index()]).to_vec();
                ops.push(g_v.raw());
                let (no, nl) = f.push_operands(&ops);
                f.insts[call_c_iid.index()].ops_start = no;
                f.insts[call_c_iid.index()].ops_len = nl;
            }
            let mut prods = FxHashMap::default();
            let pinfo = classify_producer(m.defined_func(prod_fid).unwrap(), &cfg).unwrap();
            prods.insert(prod_fid, pinfo.clone());
            let mut conss = FxHashMap::default();
            let cinfo = classify_consumer(m.defined_func(cons_fid).unwrap(), &cfg).unwrap();
            conss.insert(cons_fid, cinfo.clone());
            let mut syncs = FxHashMap::default();
            let sinfo = classify_sync_wrapper(m.defined_func(sync_fid).unwrap(), &prods).unwrap();
            syncs.insert(sync_fid, sinfo.clone());
            let CallerPair::Sync(sp) =
                find_caller_pc_pair(m.defined_func(caller_fid).unwrap(), &prods, &conss, &syncs)
                    .unwrap()
            else {
                panic!("expected Sync pair");
            };
            let (_, ctx_map) =
                build_sync_inner_direct_spec(&m, caller_fid, &sinfo, &pinfo, &cinfo, &sp).unwrap();
            let ok = verify_sync_post_call_noalias_with_consumer(
                &m,
                m.defined_func(sync_fid).unwrap(),
                m.defined_func(caller_fid).unwrap(),
                m.defined_func(cons_fid).unwrap(),
                &sinfo,
                &sp,
                &ctx_map,
            );
            assert_eq!(
                ok, !is_writable,
                "Bug C: writable={is_writable} global with ctx:NO_ALIAS + Some(store_off) must have ok={}",
                !is_writable
            );
        }

        // --- Bug B: two callers sharing `sync_helper_cache` key; safe caller fuses, aliasing caller rejected ---
        {
            let (mut m, _entry) = build_sync_wrapper_2half_module(target.clone(), 2, 3, false);
            let (_prod_fid, sync_fid, cons_fid, caller_safe_fid) = add_extra_c_param(&mut m);
            // Add an extra PTR param `extra_p` to `caller_safe_fid` WITH `NO_ALIAS`, pass it to `cons_fid`.
            {
                let f = m.defined_func_mut(caller_safe_fid).unwrap();
                f.sig.params.push(TypeId::PTR);
                f.sig.canonicalize_attrs();
                let extra_p = f.alloc_value(
                    f.params.len() as u32,
                    TypeId::PTR,
                    ValueFlags::IS_PARAM.union(ValueFlags::NO_ALIAS),
                );
                f.params.push(extra_p);
                let call_c_iid = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                    .find(|&iid| {
                        let i = f.insts[iid.index()];
                        i.op == Opcode::Call
                            && f.aux_calls[i.aux as usize].target == CallTarget::Direct(cons_fid)
                    })
                    .unwrap();
                let mut ops = f.inst_raw_operands(&f.insts[call_c_iid.index()]).to_vec();
                ops.push(extra_p.raw());
                let (no, nl) = f.push_operands(&ops);
                f.insts[call_c_iid.index()].ops_start = no;
                f.insts[call_c_iid.index()].ops_len = nl;
            }
            // Clone `caller_safe_fid` into `caller_alias_fid` WITHOUT `NO_ALIAS` on `extra_p`!
            // Both callers have the EXACT same `SyncHelperKey`, but `caller_alias_fid` must NOT fuse!
            let caller_alias_fid = FuncId::from_usize(m.func_index.len());
            let mut alias_fn = m.defined_func(caller_safe_fid).unwrap().clone();
            alias_fn.id = caller_alias_fid;
            alias_fn.name = "search_eval_aliasing".to_string();
            let last_p = *alias_fn.params.last().unwrap();
            alias_fn.values[last_p.index()].flags = ValueFlags::IS_PARAM;
            let fn_idx = m.functions.len() as u32;
            m.functions.push(alias_fn);
            m.func_index.push(FuncEntry::Defined(fn_idx));

            let mut ac = AnalysisCache::new();
            let pass = FuseProducerConsumerPass;
            let _ = pass.run(&mut m, &cfg, &mut ac, None);

            let safe_calls_sync = m
                .defined_func(caller_safe_fid)
                .unwrap()
                .aux_calls
                .iter()
                .any(|c| c.target == CallTarget::Direct(sync_fid));
            let alias_calls_sync = m
                .defined_func(caller_alias_fid)
                .unwrap()
                .aux_calls
                .iter()
                .any(|c| c.target == CallTarget::Direct(sync_fid));
            assert!(
                !safe_calls_sync,
                "Bug B: safe NO_ALIAS caller should fuse into __wz_sync_fused"
            );
            assert!(
                alias_calls_sync,
                "Bug B: second aliasing caller hitting sync_helper_cache MUST be rejected and keep original sync call!"
            );
        }
    }

    /// Regression test for Bug D: `hoist_readonly_consumer_bounds_guards` may ONLY defer a
    /// non-readonly check whose non-readonly loads are exclusively `Load(PtrOffset(dst_param, proven_len_off))`!
    /// Non-readonly guards on a different field offset of `dst_param` OR on another non-readonly param
    /// (e.g. `state.w_len` protecting `w_ptr`) MUST fail closed (`None`) instead of being deferred!
    #[test]
    fn regression_bug_d_non_proven_non_ro_guard_never_deferred() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Mode 0: check loads `(dst_param=2, off=8)` (matches proven `(2, 8)`) -> accepted/deferred!
        // Mode 1: check loads `(dst_param=2, off=16)` (wrong offset on `dst_param`) -> REJECTED!
        // Mode 2: check loads `(other_mut=3, off=8)` (`state.w_len` on another param) -> REJECTED!
        for mode in 0..=2u8 {
            let mut mb = ModuleBuilder::new(target.clone());
            let fid = mb.declare_function(
                &format!("bug_d_mode_{mode}"),
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (fast_bb, slow_bb, dst_root, cond, check_bb, trap_bb) = {
                let mut fb = mb.build_function(fid);
                let _ro_net = fb.param(0);
                let _ro_src = fb.param(1);
                let dst_vec = fb.param(2);
                let other_state = fb.param(3);

                let fast = fb.create_block();
                let slow = fb.create_block();
                let chk = fb.create_block();
                let ok_bb = fb.create_block();
                let trap = fb.create_block();

                fb.switch_to_block(fast);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c512 = fb.const_int(TypeId::I64, 512);
                let dptr = fb.load(dst_vec, TypeId::PTR, 8);
                fb.jump(chk);

                fb.switch_to_block(chk);
                let len_ptr = match mode {
                    0 => fb.ptr_offset(dst_vec, c8),
                    1 => fb.ptr_offset(dst_vec, c16),
                    _ => fb.ptr_offset(other_state, c8),
                };
                let len_v = fb.load(len_ptr, TypeId::I64, 8);
                let c_ok = fb.icmp(ICmpPred::Uge, len_v, c512);
                fb.branch(c_ok, ok_bb, trap);

                fb.switch_to_block(ok_bb);
                fb.ret(&[c0]);

                fb.switch_to_block(trap);
                fb.trap(wz_ir::TrapCode::BoundsCheck);

                fb.switch_to_block(slow);
                fb.ret(&[c0]);

                fb.finish();
                (fast, slow, dptr, c_ok, chk, trap)
            };

            let mut m = mb.finish();
            {
                let f = m.defined_func_mut(fid).unwrap();
                for pi in [0usize, 1] {
                    let pv = f.params[pi];
                    f.values[pv.index()].flags =
                        f.values[pv.index()].flags.union(ValueFlags::READ_ONLY);
                }
            }
            let func = m.defined_func_mut(fid).unwrap();
            let snap = func.clone();
            let mut cache = FunctionAnalysisCache::new();
            let (_, dom, _, _) = cache.cfg_dom_loops_cold_tiers(&snap, None);
            let escapes = compute_escape_map(&snap, None);
            let mut val_def_bb = FxHashMap::default();
            for bi in 0..snap.blocks.len() {
                let bb = BlockId::from_usize(bi);
                for iid in snap.block_insts(bb) {
                    let r = snap.insts[iid.index()].result;
                    if r.is_valid() {
                        val_def_bb.insert(r, bb);
                    }
                }
            }
            let mut proven = FxHashSet::default();
            proven.insert((2usize, 8i64));
            let res = hoist_readonly_consumer_bounds_guards(
                func,
                &snap,
                dom,
                &escapes,
                &val_def_bb,
                fast_bb,
                Some(slow_bb),
                dst_root,
                &[],
                &[(cond, true, check_bb, trap_bb)],
                Some(&proven),
            );
            if mode == 0 {
                let (_, deferred) = res.expect("Bug D: exact proven (dst_param=2, off=8) must be deferred");
                assert_eq!(deferred.len(), 1);
            } else {
                assert!(
                    res.is_none(),
                    "Bug D (mode={mode}): non-readonly guard outside proven (dst_param, len_off) MUST fail closed!"
                );
            }
        }
    }
}
