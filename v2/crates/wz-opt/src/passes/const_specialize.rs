//! `-O3` Constant-Argument Function Specialization (`ConstSpecializePass`).
//!
//! Clones internal/private callees at direct `Call`/`Invoke` sites that supply
//! compile-time constant integer arguments feeding control flow (`Branch`, `Switch`,
//! `ICmp`, `Select`) or memory fills (`Store`, `Memset`, nested calls). Keeping the
//! cloned function's ABI signature intact avoids parameter-attribute churn while
//! allowing downstream SCCP, CFG simplification, fill-to-memset, and inlining to
//! eliminate dead paths (e.g., `bfs(..., record = false)` and `from_elem(usize::MAX, n)`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataSection, EhAux, EhClause, FuncId,
    Function, GlobalRef, Inst, InstFlags, InstId, Linkage, Module, Opcode, TypeId, ValueFlags,
    ValueId, Visibility,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, OptLevel};

use crate::Tier;

use crate::passes::util::{const_int_of, inst_value_uses, replace_all_uses_with};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Maximum live instruction count of a callee eligible for cloning at `Tier::Hot`.
const MAX_CALLEE_INSTS: usize = 450;
/// Live instruction cap for `Tier::Hot` constant `.rodata` slice `(ptr, len)` specialization,
/// where compile-time scan folding collapses the specialized clone dramatically.
const MAX_CALLEE_INSTS_RODATA_SLICE: usize = 550;
/// Tight live instruction cap for `Tier::Default` specialization sites to prevent code bloat.
const MAX_CALLEE_INSTS_DEFAULT_TIER: usize = 80;
/// Maximum specialized clones created per original callee (general integer specialization).
const MAX_CLONES_PER_CALLEE: usize = 8;
/// Maximum specialized clones created per callee for `Tier::Hot` constant `.rodata` slices,
/// where compile-time scan folding collapses each clone by 65–80%.
const MAX_CLONES_PER_CALLEE_RODATA: usize = 24;
/// Maximum total non-rodata specialized clones created across one module run.
const MAX_TOTAL_CLONES: usize = 36;
/// Maximum total `Tier::Hot` `.rodata`-slice clones created across one module run.
const MAX_TOTAL_RODATA_CLONES: usize = 120;

/// Constant argument value materialized into a specialized clone or IPCP target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SpecConstVal {
    Int(u128, TypeId),
    RoData(DataId),
}

// A small dispatcher may itself be cold even when the selected function
// contains hot loops. Budget those clones separately, so they cannot take
// the regular inliner's specialization slots.
const MAX_LOOP_BODY: usize = 800;
const MAX_LOOP_MODES: usize = 6;
const MAX_MODE_COPIES: usize = 24;
const MAX_MODE_INSTS: usize = 6_144;

/// `-O3`-only module pass cloning internal callees on constant integer arguments.
pub struct ConstSpecializePass;

#[path = "bounded_calls.rs"]
mod bounded_calls;
#[path = "const_ctor_fold.rs"]
pub mod const_ctor_fold;
#[path = "const_field_ipcp.rs"]
mod const_field_ipcp;
#[path = "const_slice_fields.rs"]
mod const_slice_fields;
#[path = "fmt_write_direct.rs"]
pub mod fmt_write_direct;
#[path = "rodata_devirt.rs"]
pub mod rodata_devirt;

impl ModulePass for ConstSpecializePass {
    fn name(&self) -> &'static str {
        "const-specialize"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Devirtualize plain `"{}"` `core::fmt::write` calls before `rodata_devirt` and
        // inlining so formatter targets are direct calls for inlining and `const_ctor_fold`.
        let fw_mutated = fmt_write_direct::devirt_plain_fmt_write_in_module(module);
        let fw_changed = !fw_mutated.is_empty();
        for &fid in &fw_mutated {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        // Devirtualize immutable `.rodata` function-pointer calls (e.g. `LocalKey::inner`
        // for Tokio `CONTEXT`, `<String as fmt::Write>` vtables, `WAKER_VTABLE`) before
        // IPCP, specialization, and inlining so direct calls expose cross-partition imports
        // and inline fast paths immediately.
        let devirt_mutated = rodata_devirt::devirtualize_module(module);
        let devirt_changed = fw_changed || !devirt_mutated.is_empty();
        for &fid in &devirt_mutated {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        // Specialize callees taking a read-only local struct pointer with constant `.rodata`
        // slice fields (e.g. `DelayedFormat { items: StrftimeItems }`) before scalar/rodata
        // specialization so newly exposed constant slices fold immediately.
        let csf_mutated = const_slice_fields::specialize_const_slice_fields(module, analyses);
        let csf_changed = !csf_mutated.is_empty();
        for &fid in &csf_mutated {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        // Fold constant `.rodata`-slice allocating constructors (e.g. `IntoUrlSealed::into_url` /
        // `Url::parse("http://...")`) via bounded two-run differential interpretation so downstream
        // `HeapOptPass` can stack-promote non-escaping allocations and fold `Result::Ok` checks.
        let ctor_mutated = const_ctor_fold::fold_const_ctors(module);
        let ctor_changed = !ctor_mutated.is_empty();
        for &fid in &ctor_mutated {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        // Zero-bloat uniform Interprocedural Constant Propagation (IPCP): when every live
        // call site of a non-address-taken internal/private function passes the exact
        // same integer constant for a parameter (including transitive wrapper forwarding
        // and self-recursive pass-through), materialize that constant in place.
        let mut ipcp_changed = false;
        for _ in 0..3 {
            let ipcp_mutated = propagate_uniform_const_params(module);
            if ipcp_mutated.is_empty() {
                break;
            }
            ipcp_changed = true;
            for &fid in &ipcp_mutated {
                analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
            }
        }

        // Snapshot existing defined function IDs before adding clones.
        let caller_ids: Vec<FuncId> = module.functions.iter().map(|f| f.id).collect();

        // Memoize callee sizes and parameter benefits across call sites.
        enum Kind {
            Regular,
            LoopMode,
            ZeroInit,
            Reuse,
        }
        type SpecCandidate = (FuncId, InstId, FuncId, Kind, Vec<(usize, SpecConstVal)>, bool);
        let mut candidates: Vec<SpecCandidate> = Vec::new();
        let mut budget = bounded_calls::Budget::new();
        let mut folds = Vec::new();
        let mut ptr_benefit_cache = FxHashMap::default();
        let mut mode_params = FxHashMap::default();
        let mut sizes = FxHashMap::default();
        let mut param_benefit_cache = FxHashMap::default();
        for &caller_id in &caller_ids {
            let Some(caller) = module.defined_func(caller_id) else {
                continue;
            };
            if caller.blocks.is_empty() || caller.aux_calls.is_empty() {
                continue;
            }
            for bi in 0..caller.blocks.len() {
                if caller.blocks[bi].cold {
                    continue;
                }
                let bb = BlockId::from_usize(bi);
                let mut block_tier: Option<Tier> = None;
                for iid in caller.block_insts(bb) {
                    let inst = caller.insts[iid.index()];
                    let tail = inst.op == Opcode::TailCall;
                    if !tail && !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(callee_id) = cd.target else {
                        continue;
                    };
                    if callee_id == caller_id {
                        continue;
                    }
                    let Some(callee) = module.defined_func(callee_id) else {
                        continue;
                    };
                    let Some(callee_live_insts) = *sizes
                        .entry(callee_id)
                        .or_insert_with(|| callee_eligible_live_insts(callee))
                    else {
                        continue;
                    };
                    if !tail && callee_live_insts > MAX_CALLEE_INSTS_RODATA_SLICE {
                        continue;
                    }
                    let args = call_arg_slice(caller, &inst);
                    if args.len() != callee.params.len() {
                        continue;
                    }
                    if let Some(fold) = budget.try_call(callee, caller, &inst, args) {
                        folds.push((caller_id, iid, fold));
                        continue;
                    }
                    let mut spec_args: Vec<(usize, SpecConstVal)> = Vec::new();
                    let mut rodata_ptrs: Vec<(usize, DataId)> = Vec::new();
                    let mut has_small_len = false;
                    if !tail
                        && callee_live_insts <= 180
                        && callee.sig.sret_index() == Some(0)
                        && let Some((idx, bits, ty)) = zero_selector(callee, caller, args)
                    {
                        candidates.push((caller_id, iid, callee_id, Kind::ZeroInit, vec![(idx, SpecConstVal::Int(bits, ty))], false));
                        continue;
                    }
                    let mut types_match = true;
                    for (idx, &raw_arg) in args.iter().enumerate() {
                        let arg_v = ValueId::new(raw_arg);
                        let Some(arg_ty) = caller.value_type(arg_v) else {
                            types_match = false;
                            break;
                        };
                        if callee.sig.params.get(idx).copied() != Some(arg_ty) {
                            types_match = false;
                            break;
                        }
                        if arg_ty.int_bits().is_some()
                            && let Some((bits, _width)) = const_int_of(caller, arg_v)
                            && if tail {
                                mode_params
                                    .entry(callee_id)
                                    .or_insert_with(|| loop_selectors(callee, analyses))
                                    .contains(&callee.params[idx])
                            } else {
                                *param_benefit_cache.entry((callee_id, idx)).or_insert_with(|| {
                                    param_benefits_from_const(callee, callee.params[idx])
                                })
                            }
                        {
                            if (1..=64).contains(&bits) {
                                has_small_len = true;
                            }
                            spec_args.push((idx, SpecConstVal::Int(bits, arg_ty)));
                        } else if !tail && arg_ty == TypeId::PTR
                            && let Some(did) = rodata_global_of(module, caller, arg_v)
                            && *ptr_benefit_cache
                                .entry((callee_id, idx))
                                .or_insert_with(|| {
                                    param_benefits_from_rodata_ptr(callee, callee.params[idx])
                                })
                        {
                            rodata_ptrs.push((idx, did));
                        }
                    }
                    let has_rodata_slice = has_small_len && !rodata_ptrs.is_empty();
                    if has_rodata_slice {
                        for (idx, did) in rodata_ptrs {
                            spec_args.push((idx, SpecConstVal::RoData(did)));
                        }
                        spec_args.sort_by_key(|&(idx, _)| idx);
                    }
                    if types_match && !spec_args.is_empty() {
                        if tail {
                            candidates.push((caller_id, iid, callee_id, Kind::LoopMode, spec_args, false));
                            continue;
                        }
                        let tier = *block_tier.get_or_insert_with(|| {
                            analyses
                                .func_cache(caller_id)
                                .cold_tiers(caller, Some(module))
                                .tier(bb)
                        });
                        if cfg.cold_tier_enabled && tier == Tier::Cold {
                            break;
                        }
                        let default_rodata_slice_ok = has_rodata_slice
                            && callee.meta.inline_hint
                            && callee_live_insts <= MAX_CALLEE_INSTS_RODATA_SLICE;
                        if callee_live_insts > MAX_CALLEE_INSTS
                            && !(has_rodata_slice && (tier == Tier::Hot || callee.meta.inline_hint))
                        {
                            continue;
                        }
                        if tier != Tier::Hot
                            && !default_rodata_slice_ok
                            && callee_live_insts > MAX_CALLEE_INSTS_DEFAULT_TIER
                            && !(spec_args.len() >= 2 && callee_live_insts <= 260)
                        {
                            // A matching hot call may already pay for this specialization.
                            // Resolve these last so declaration order cannot hide reuse.
                            candidates.push((caller_id, iid, callee_id, Kind::Reuse, spec_args, false));
                            continue;
                        }
                        candidates.push((caller_id, iid, callee_id, Kind::Regular, spec_args, tier == Tier::Hot));
                    }
                }
            }
        }

        let folded = !folds.is_empty();
        for (id, site, fold) in folds {
            fold.apply(module.defined_func_mut(id).unwrap(), site);
        }
        if candidates.is_empty() {
            let cf_addr_taken = collect_ipcp_addr_taken(module);
            let cf_mutated = const_field_ipcp::run(module, &cf_addr_taken);
            if !cf_mutated.is_empty() {
                ipcp_changed = true;
                for &fid in &cf_mutated {
                    analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
                }
            }
            return if folded || ipcp_changed || devirt_changed || csf_changed || ctor_changed {
                Ok(PreservedAnalyses::NONE)
            } else {
                Ok(PreservedAnalyses::ALL)
            };
        }

        // Lazily snapshot only existing `.__wz_spec_` symbol names to guarantee fresh clone
        // names never collide without cloning the entire module symbol table on no-op runs.
        let mut used_names: FxHashSet<String> = FxHashSet::default();
        for f in &module.functions {
            if f.name.contains(".__wz_spec_") {
                used_names.insert(f.name.clone());
            }
        }
        for e in &module.extern_funcs {
            if e.name.contains(".__wz_spec_") {
                used_names.insert(e.name.clone());
            }
        }
        for a in &module.aliases {
            if a.name.contains(".__wz_spec_") {
                used_names.insert(a.name.clone());
            }
        }
        for d in &module.data_objects {
            if d.name.contains(".__wz_spec_") {
                used_names.insert(d.name.clone());
            }
        }

        // Prioritize specialization groups with the highest `(site_count * spec_arg_count)`
        // score so hot multi-site multi-constant helpers (e.g. `RawVecInner::try_allocate_in`)
        // never lose clone budget to single-site single-constant specializations.
        type SpecKeyArgs = Vec<(usize, SpecConstVal)>;
        let mut group_counts: FxHashMap<(FuncId, SpecKeyArgs), usize> = FxHashMap::default();
        let mut group_sole_caller: FxHashMap<(FuncId, SpecKeyArgs), Option<FuncId>> = FxHashMap::default();
        let mut hot_groups: FxHashSet<(FuncId, SpecKeyArgs)> = FxHashSet::default();
        let mut key_args_list: Vec<SpecKeyArgs> = Vec::with_capacity(candidates.len());
        for (caller_id, _, callee_id, _, spec_args, is_hot) in &candidates {
            let key_args: SpecKeyArgs = spec_args.clone();
            let gk = (*callee_id, key_args.clone());
            *group_counts.entry(gk.clone()).or_insert(0) += 1;
            group_sole_caller
                .entry(gk.clone())
                .and_modify(|slot| {
                    if *slot != Some(*caller_id) {
                        *slot = None;
                    }
                })
                .or_insert(Some(*caller_id));
            if *is_hot {
                hot_groups.insert(gk);
            }
            key_args_list.push(key_args);
        }
        let mut scored: Vec<(bool, usize, SpecCandidate, SpecKeyArgs)> = candidates
            .into_iter()
            .zip(key_args_list)
            .map(|(cand, key_args)| {
                let int_args = cand
                    .4
                    .iter()
                    .filter(|&&(_, v)| matches!(v, SpecConstVal::Int(_, _)))
                    .count()
                    .max(1);
                let is_hot_group = hot_groups.contains(&(cand.2, key_args.clone()));
                let score =
                    group_counts.get(&(cand.2, key_args.clone())).copied().unwrap_or(1)
                        * int_args;
                (is_hot_group, score, cand, key_args)
            })
            .collect();
        // Rewrite constructors before cloning their callers. Only reuse a
        // specialization after every eligible site has had a chance to create it.
        scored.sort_unstable_by_key(|(hot, score, (caller, site, callee, kind, _, _), _)| {
            let phase = match kind {
                Kind::ZeroInit => 0,
                Kind::Regular | Kind::LoopMode => 1,
                Kind::Reuse => 2,
            };
            (phase, !*hot, std::cmp::Reverse(*score), *callee, *caller, *site)
        });

        // Deduplicate clones by `(callee_id, [(param_idx, bits)])`.
        let mut clone_map: FxHashMap<(FuncId, SpecKeyArgs), FuncId> = FxHashMap::default();
        let mut clones_per_callee: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut mutated_callers: FxHashSet<FuncId> = FxHashSet::default();
        let mut modes_per_callee: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut mode_copies = 0;
        let mut mode_insts = 0;
        let mut total_clones = 0usize;
        let mut total_rodata_clones = 0usize;
        let mut name_seq = 0usize;

        for (hot, _, (caller_id, call_iid, callee_id, kind, spec_args, _), key_args) in scored {
            let caller = module.defined_func(caller_id).unwrap();
            if caller.aux_calls.len() > u16::MAX as usize {
                continue;
            }
            let key = (callee_id, key_args);

            let target_fid = if let Some(&existing) = clone_map.get(&key) {
                existing
            } else {
                if matches!(kind, Kind::Reuse) {
                    continue;
                }
                if !matches!(kind, Kind::Regular) {
                    let size = sizes[&callee_id].unwrap();
                    let count = modes_per_callee.entry(callee_id).or_default();
                    if mode_copies >= MAX_MODE_COPIES
                        || *count >= MAX_LOOP_MODES
                        || mode_insts + size > MAX_MODE_INSTS
                    {
                        continue;
                    }
                    *count += 1;
                    mode_copies += 1;
                    mode_insts += size;
                } else {
                    let rodata = spec_args.iter().any(|(_, val)| matches!(val, SpecConstVal::RoData(_)));
                    let _ = hot;
                    let (total, limit, cap) = if rodata {
                        (&mut total_rodata_clones, MAX_TOTAL_RODATA_CLONES, MAX_CLONES_PER_CALLEE_RODATA)
                    } else {
                        (&mut total_clones, MAX_TOTAL_CLONES, MAX_CLONES_PER_CALLEE)
                    };
                    let count = clones_per_callee.entry(callee_id).or_default();
                    if *total >= limit || *count >= cap {
                        continue;
                    }
                    *count += 1;
                    *total += 1;
                }
                let Some(orig_callee) = module.defined_func(callee_id) else {
                    continue;
                };
                let mut cloned = orig_callee.clone();
                let base_name = cloned.name.clone();
                let mut fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                name_seq += 1;
                while !used_names.insert(fresh_name.clone()) {
                    fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                    name_seq += 1;
                }
                cloned.name = fresh_name.clone();
                cloned.meta.linkage = Linkage::Internal;
                cloned.meta.address_significant = false;

                materialize_const_params(&mut cloned, &spec_args);
                if matches!(kind, Kind::ZeroInit) {
                    // The tested bit pattern is all zero. Fold only the branch,
                    // keeping the full function signature including unwind edges.
                    let br = cloned.blocks[0].last_inst;
                    let c = ValueId::new(cloned.inst_raw_operands(&cloned.insts[br.index()])[0]);
                    let ci = cloned.insts[cloned.value_meta(c).unwrap().def as usize];
                    let value = ci.aux == wz_ir::ICmpPred::Eq as u16;
                    let folded = crate::passes::util::insert_const_int_before(
                        &mut cloned,
                        br,
                        TypeId::I1,
                        u128::from(value),
                    );
                    crate::passes::util::replace_use_in_inst(&mut cloned, br, c, folded);
                    cloned.meta.always_inline = true;
                } else if hot
                    && matches!(kind, Kind::Regular)
                    && cloned.meta.personality.is_none()
                    && cloned.blocks.len() <= 20
                    && group_sole_caller.get(&key) == Some(&Some(caller_id))
                    && group_counts.get(&key).copied().unwrap_or(0) <= 4
                {
                    // Single-caller hot specialized clone with zero loops and zero non-cold calls:
                    // mark `always_inline` so the specialized straight-line body vanishes into its
                    // sole caller without causing register-spill bloat from inlining loops.
                    let cloned_cfg = crate::analysis::CfgInfo::compute(&cloned);
                    let cloned_dom = crate::analysis::DomTree::compute(&cloned, &cloned_cfg);
                    let cloned_loops =
                        crate::analysis::LoopForest::compute(&cloned, &cloned_cfg, &cloned_dom);
                    let (mut nc_insts, mut total_insts, mut nc_calls, mut calls_caller) =
                        (0usize, 0usize, 0usize, false);
                    for bi in 0..cloned.blocks.len() {
                        let cold = cloned.blocks[bi].cold;
                        for iid in cloned.block_insts(BlockId::from_usize(bi)) {
                            total_insts += 1;
                            if !cold {
                                nc_insts += 1;
                            }
                            let op = cloned.insts[iid.index()].op;
                            if matches!(
                                op,
                                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
                            ) {
                                if !cold {
                                    nc_calls += 1;
                                }
                                if let Some(cd) =
                                    cloned.aux_calls.get(cloned.insts[iid.index()].aux as usize)
                                    && matches!(cd.target, CallTarget::Direct(id) if id == caller_id)
                                {
                                    calls_caller = true;
                                }
                            }
                        }
                    }
                    if cloned_loops.loops.is_empty()
                        && nc_calls == 0
                        && !calls_caller
                        && nc_insts <= 120
                        && total_insts <= 180
                    {
                        cloned.meta.always_inline = true;
                    }
                }

                let new_fid = module.define_function(
                    fresh_name,
                    cloned.sig.clone(),
                    Some(cloned.meta.clone()),
                );
                cloned.id = new_fid;
                *module.defined_func_mut(new_fid).unwrap() = cloned;
                analyses.copy_effect_summary(callee_id, new_fid);

                clone_map.insert(key, new_fid);
                new_fid
            };

            if let Some(caller) = module.defined_func_mut(caller_id) {
                // A descriptor may be shared with a call passing different arguments.
                let inst = &mut caller.insts[call_iid.index()];
                let mut cd = caller.aux_calls[inst.aux as usize].clone();
                cd.target = CallTarget::Direct(target_fid);
                inst.aux = caller.aux_calls.len() as u16;
                caller.aux_calls.push(cd);
                mutated_callers.insert(caller_id);
            }
        }

        let cf_addr_taken = collect_ipcp_addr_taken(module);
        let cf_mutated = const_field_ipcp::run(module, &cf_addr_taken);
        if !cf_mutated.is_empty() {
            ipcp_changed = true;
            for &fid in &cf_mutated {
                analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
            }
        }

        if folded || ipcp_changed || devirt_changed || csf_changed || ctor_changed {
            Ok(PreservedAnalyses::NONE)
        } else if !mutated_callers.is_empty() {
            // Specialized clones inherit their original callee's effect summary and only
            // mutated callers redirect direct call targets; keep untouched functions' caches.
            let preserved = PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::COLD_TIER)
                .union(PreservedAnalyses::EFFECTS);
            for caller_id in mutated_callers {
                analyses.func_cache(caller_id).invalidate(preserved);
            }
            Ok(preserved.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// Some aggregate constructors select a cheap initialization branch by
// testing all bits of a parameter. This is not a floating-point equality:
// negative zero, in particular, does not take the all-zero path.
fn tested_param(f: &Function) -> Option<usize> {
    let term = f.insts.get(f.blocks.first()?.last_inst.index())?;
    if term.op != Opcode::Branch {
        return None;
    }
    let def = |v: ValueId| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        f.insts.get(m.def as usize)
    };
    let cond = def(ValueId::new(f.inst_raw_operands(term)[0]))?;
    if cond.op != Opcode::ICmp
        || cond.flags != InstFlags::NONE
        || !matches!(
            wz_ir::ICmpPred::from_u16(cond.aux)?,
            wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne
        )
    {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(cond) else {
        return None;
    };
    if !matches!(const_int_of(f, ValueId::new(b)), Some((0, 64))) {
        return None;
    }
    let mut value = ValueId::new(a);
    if let Some(i) = def(value)
        && i.op == Opcode::Bitcast
        && i.flags == InstFlags::NONE
    {
        value = ValueId::new(f.inst_raw_operands(i)[0]);
    }
    f.params.iter().position(|v| *v == value)
}
fn zero_selector(f: &Function, caller: &Function, args: &[u32]) -> Option<(usize, u128, TypeId)> {
    let idx = tested_param(f)?;
    let ty = f.sig.params[idx];
    if !matches!(ty, TypeId::I64 | TypeId::F64)
        || args
            .iter()
            .zip(&f.sig.params)
            .any(|(&v, &t)| caller.value_type(ValueId::new(v)) != Some(t))
    {
        return None;
    }
    let arg = ValueId::new(args[idx]);
    let m = caller.value_meta(arg)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = caller.insts[m.def as usize];
    (i.op == Opcode::ConstZero
        || matches!(const_int_of(caller, arg), Some((0, 64)))
        || (i.op == Opcode::ConstFloat
            && matches!(
                caller.aux_consts.get(i.ops_start as usize),
                Some(ConstData::Float(0))
            )))
    .then_some((idx, 0, ty))
}

fn call_arg_slice<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

fn callee_eligible_live_insts(callee: &Function) -> Option<usize> {
    let link_ok = matches!(
        callee.meta.linkage,
        Linkage::Internal | Linkage::Private | Linkage::AvailableExternally
    ) || (callee.meta.linkage == Linkage::External
        && callee.meta.visibility == Visibility::Hidden);
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.meta.no_inline
        || callee.meta.calling_conv == CallingConv::Naked
        || !link_ok
    {
        return None;
    }
    let live_insts: usize = (0..callee.blocks.len())
        .map(|bi| callee.block_insts(BlockId::from_usize(bi)).count())
        .sum();
    (live_insts > 0 && live_insts <= MAX_LOOP_BODY).then_some(live_insts)
}

/// Returns `Some(did)` when `v` is defined by an `AddrOfGlobal` pointing to an immutable,
/// relocation-free, non-interposable `.rodata` object.
fn rodata_global_of(module: &Module, func: &Function, v: ValueId) -> Option<DataId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::AddrOfGlobal
        || inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        || inst.ops_len == 0
    {
        return None;
    }
    let did = DataId::new(func.operand_pool[inst.ops_start as usize]);
    let obj = module.data_objects.get(did.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || obj.bytes.is_empty()
        || !obj.relocs.is_empty()
        || matches!(
            obj.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return None;
    }
    Some(did)
}

/// Returns `true` when pointer `param` flows within 2 hops (`Bitcast`/`PtrOffset`) into
/// a `Load`, `Memcpy`, or nested `Call`/`Invoke` (where an immutable `.rodata` global
/// unlocks compile-time constant evaluation or byte-scan folding).
fn param_benefits_from_rodata_ptr(func: &Function, param: ValueId) -> bool {
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param);
    for hop in 0..3 {
        let mut next_layer: Vec<ValueId> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Load => {
                        if ops.first().is_some_and(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::Memcpy => {
                        if ops.get(1).is_some_and(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        if call_arg_slice(func, &inst)
                            .iter()
                            .any(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Bitcast | Opcode::PtrOffset
                        if hop < 2
                            && inst.result.is_valid()
                            && ops.first().is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                            && !tracked.contains(&inst.result) =>
                    {
                        next_layer.push(inst.result);
                    }
                    _ => {}
                }
            }
        }
        if next_layer.is_empty() {
            break;
        }
        tracked.extend(next_layer);
    }
    false
}

/// Specialize a mode passed through a sibling call only when it directly
/// selects a branch of a looping callee. Do not clone it for buffer lengths,
/// seeds or ordinary arithmetic parameters.
fn loop_selectors(f: &Function, analyses: &mut AnalysisCache) -> FxHashSet<ValueId> {
    let mut modes = FxHashSet::default();
    if f.params.len() > 16 || f.blocks.len() < 2 {
        return modes;
    }
    for b in &f.blocks {
        if b.cold || b.last_inst.is_invalid() {
            continue;
        }
        let term = &f.insts[b.last_inst.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let cond = ValueId::new(f.inst_raw_operands(term)[0]);
        if f.params.contains(&cond) {
            modes.insert(cond);
        } else if let Some(m) = f.value_meta(cond)
            && !m.flags.contains(ValueFlags::IS_PARAM)
            && let cmp = &f.insts[m.def as usize]
            && cmp.op == Opcode::ICmp
            && let &[a, b] = f.inst_raw_operands(cmp)
        {
            for (param, other) in [(a, b), (b, a)] {
                let v = ValueId::new(param);
                if f.params.contains(&v) && const_int_of(f, ValueId::new(other)).is_some() {
                    modes.insert(v);
                }
            }
        }
    }
    if !modes.is_empty() && analyses.func_cache(f.id).loop_forest(f).loops.is_empty() {
        modes.clear();
    }
    modes
}

/// Returns `true` when `param` flows within 2 pure hops into a branch, switch,
/// select, comparison, store value, memset fill byte, or nested call argument.
fn param_benefits_from_const(func: &Function, param: ValueId) -> bool {
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param);

    for hop in 0..3 {
        let mut next_layer: Vec<ValueId> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Branch | Opcode::Switch => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Select => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Store => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Memset => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let args = call_arg_slice(func, &inst);
                        if args.iter().any(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::ICmp
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::AddOverflow
                    | Opcode::SubOverflow
                    | Opcode::MulOverflow
                    | Opcode::ExtractResult
                        if hop < 2
                            && inst.result.is_valid()
                            && inst_value_uses(func, &inst)
                                .iter()
                                .any(|v| tracked.contains(v))
                            && !tracked.contains(&inst.result) =>
                    {
                        next_layer.push(inst.result);
                    }
                    _ => {}
                }
            }
        }
        if next_layer.is_empty() {
            break;
        }
        tracked.extend(next_layer);
    }
    false
}

/// Collects every defined function whose address may escape (including vtable relocs,
/// aliases, global_asm, personalities, `AddrOfGlobal(GLOBAL_IS_FUNC)`, `InlineAsm`, and
/// `LandingPad` clauses) or whose linkage is externally visible.
fn collect_ipcp_addr_taken(module: &Module) -> FxHashSet<FuncId> {
    let mut addr_taken: FxHashSet<FuncId> = FxHashSet::default();
    let has_global_asm = !module.global_asm.is_empty();

    for alias in &module.aliases {
        addr_taken.insert(alias.target);
    }
    for data in &module.data_objects {
        for reloc in &data.relocs {
            if let GlobalRef::Func(fid) = reloc.target {
                addr_taken.insert(fid);
            }
        }
    }
    for func in &module.functions {
        if !matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
            || func.meta.pin_identity
        {
            addr_taken.insert(func.id);
        }
        if has_global_asm
            && module
                .global_asm
                .iter()
                .any(|asm| asm.contains(func.name.as_str()))
        {
            addr_taken.insert(func.id);
        }
        if let Some(pers) = func.meta.personality {
            addr_taken.insert(pers);
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::AddrOfGlobal
                        if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                            && inst.ops_len >= 1 =>
                    {
                        addr_taken.insert(FuncId::new(func.operand_pool[inst.ops_start as usize]));
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                            for op in &asm.operands {
                                if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                    addr_taken.insert(fid);
                                }
                            }
                        }
                    }
                    Opcode::LandingPad => {
                        if let Some(EhAux::LandingPad {
                            personality,
                            clauses,
                            ..
                        }) = func.aux_eh.get(inst.aux as usize)
                        {
                            addr_taken.insert(*personality);
                            for clause in clauses {
                                match clause {
                                    EhClause::Catch(GlobalRef::Func(fid)) => {
                                        addr_taken.insert(*fid);
                                    }
                                    EhClause::Filter(grefs) => {
                                        for gref in grefs {
                                            if let GlobalRef::Func(fid) = gref {
                                                addr_taken.insert(*fid);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    addr_taken
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamConstState {
    Unseen,
    Const(SpecConstVal),
    // Only the callback loaded at offset zero is known. Other fields and the
    // identity of the object may differ between call sites.
    Callback(FuncId),
    Varying,
}

/// Propagates constants and callback targets that agree across all live direct call
/// sites of a non-address-taken `Internal`/`Private` function, rewriting the callee in
/// place with zero code duplication (for multi-caller callees or callees exceeding
/// `MAX_CALLEE_INSTS`). Returns mutated `FuncId`s.
fn propagate_uniform_const_params(module: &mut Module) -> Vec<FuncId> {
    let addr_taken = collect_ipcp_addr_taken(module);
    let mut eligible = FxHashMap::default();
    for f in &module.functions {
        if addr_taken.contains(&f.id)
            || f.blocks.is_empty()
            || f.params.is_empty()
            || f.sig.variadic
            || f.meta.no_inline
            || f.meta.calling_conv == CallingConv::Naked
        {
            continue;
        }
        let live_insts: usize = (0..f.blocks.len())
            .map(|bi| f.block_insts(BlockId::from_usize(bi)).count())
            .sum();
        if live_insts == 0 {
            continue;
        }
        eligible.insert(
            f.id,
            (
                live_insts,
                0usize,
                vec![ParamConstState::Unseen; f.params.len()],
                f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Indirect(_))),
            ),
        );
    }
    if eligible.is_empty() {
        return Vec::new();
    }

    // Skip dead stub functions (e.g. already-inlined internal bodies reduced to `Trap`/`Unreachable`).
    let is_dead_stub = |f: &Function| -> bool {
        f.blocks.len() == 1
            && f.aux_calls.is_empty()
            && f.blocks[0]
                .last_inst
                .is_valid()
            && matches!(
                f.insts[f.blocks[0].last_inst.index()].op,
                Opcode::Unreachable | Opcode::Trap
            )
    };
    let mut has_incoming_call: FxHashSet<FuncId> = FxHashSet::default();
    for caller in &module.functions {
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() || is_dead_stub(caller) {
            continue;
        }
        for cd in &caller.aux_calls {
            if let CallTarget::Direct(cid) = cd.target
                && cid != caller.id
            {
                has_incoming_call.insert(cid);
            }
        }
    }

    for caller in &module.functions {
        if caller.blocks.is_empty()
            || caller.aux_calls.is_empty()
            || is_dead_stub(caller)
            || (!addr_taken.contains(&caller.id) && !has_incoming_call.contains(&caller.id))
        {
            continue;
        }
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = caller.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                let Some((_, site_count, states, has_indirect)) = eligible.get_mut(&callee_id) else {
                    continue;
                };
                *site_count += 1;
                let args = call_arg_slice(caller, &inst);
                if args.len() != states.len() {
                    states.fill(ParamConstState::Varying);
                    continue;
                }
                for (idx, (&raw_arg, state)) in args.iter().zip(states.iter_mut()).enumerate() {
                    if *state == ParamConstState::Varying {
                        continue;
                    }
                    let arg_v = ValueId::new(raw_arg);
                    // Self-recursive pass-through of the same parameter preserves uniformity.
                    if caller.id == callee_id && caller.params.get(idx).copied() == Some(arg_v) {
                        continue;
                    }
                    let Some(arg_ty) = caller.value_type(arg_v) else {
                        *state = ParamConstState::Varying;
                        continue;
                    };
                    let val = if arg_ty.int_bits().is_some() {
                        const_int_of(caller, arg_v)
                            .map(|(bits, _)| SpecConstVal::Int(bits, arg_ty))
                    } else if arg_ty == TypeId::PTR {
                        rodata_global_of(module, caller, arg_v).map(SpecConstVal::RoData)
                    } else {
                        None
                    };
                    let incoming = if let Some(cval) = val {
                        ParamConstState::Const(cval)
                    } else if *has_indirect && arg_ty == TypeId::PTR {
                        rodata_devirt::callback_at_base(module, caller, arg_v)
                            .map_or(ParamConstState::Varying, ParamConstState::Callback)
                    } else {
                        ParamConstState::Varying
                    };
                    if *state == ParamConstState::Unseen {
                        *state = incoming;
                    } else if *state != incoming {
                        *state = ParamConstState::Varying;
                    }
                }
            }
        }
    }

    let param_forwarded_to_defined_call = |callee: &Function, param: ValueId| -> bool {
        if callee.aux_calls.is_empty() {
            return false;
        }
        for bi in 0..callee.blocks.len() {
            for iid in callee.block_insts(BlockId::from_usize(bi)) {
                let inst = callee.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                    continue;
                }
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                if let CallTarget::Direct(cid) = cd.target
                    && cid != callee.id
                    && module.defined_func(cid).is_some()
                    && call_arg_slice(callee, &inst).contains(&param.raw())
                {
                    return true;
                }
            }
        }
        false
    };

    type UniformApply = (FuncId, Vec<(usize, SpecConstVal)>);
    let mut to_apply: Vec<UniformApply> = Vec::new();
    let mut callbacks = Vec::new();
    for (callee_id, (live_insts, site_count, states, has_indirect)) in eligible {
        let Some(callee) = module.defined_func(callee_id) else {
            continue;
        };
        // A single site is enough for devirtualization, even without a constant
        // length. Keep relocations out of the byte-oriented specializations.
        if has_indirect && states.iter().any(|s| matches!(s, ParamConstState::Callback(_)))
        {
            callbacks.push((callee_id, states.clone()));
        }
        let has_rodata = states
            .iter()
            .any(|s| matches!(s, ParamConstState::Const(SpecConstVal::RoData(_))));
        let has_small_int = states
            .iter()
            .any(|s| matches!(s, ParamConstState::Const(SpecConstVal::Int(b, _)) if (1..=64).contains(b)));
        let has_forwarded_int = states.iter().enumerate().any(|(idx, s)| {
            matches!(s, ParamConstState::Const(SpecConstVal::Int(_, _)))
                && callee
                    .params
                    .get(idx)
                    .is_some_and(|&p| param_forwarded_to_defined_call(callee, p))
        });
        if site_count == 0
            || (site_count < 2
                && live_insts <= MAX_CALLEE_INSTS
                && !(has_rodata && has_small_int)
                && !has_forwarded_int)
        {
            continue;
        }
        let mut uniform_args = Vec::new();
        for (idx, state) in states.into_iter().enumerate() {
            let ParamConstState::Const(cval) = state else {
                continue;
            };
            match cval {
                SpecConstVal::Int(_, ty) => {
                    if callee.sig.params.get(idx).copied() == Some(ty)
                        && (param_benefits_from_const(callee, callee.params[idx])
                            || param_forwarded_to_defined_call(callee, callee.params[idx]))
                    {
                        uniform_args.push((idx, cval));
                    }
                }
                SpecConstVal::RoData(_) if has_small_int => {
                    if callee.sig.params.get(idx).copied() == Some(TypeId::PTR)
                        && param_benefits_from_rodata_ptr(callee, callee.params[idx])
                    {
                        uniform_args.push((idx, cval));
                    }
                }
                SpecConstVal::RoData(_) => {}
            }
        }
        if !uniform_args.is_empty() {
            to_apply.push((callee_id, uniform_args));
        }
    }
    to_apply.sort_by_key(|(fid, _)| *fid);

    let mut mutated = Vec::with_capacity(to_apply.len());
    callbacks.sort_by_key(|(fid, _)| *fid);
    for (id, states) in callbacks {
        if let wz_ir::FuncEntry::Defined(ci) = module.func_index[id.index()]
            && rodata_devirt::resolve_calls_in_func(module, ci as usize, &states)
        {
            mutated.push(id);
        }
    }
    for (callee_id, uniform_args) in to_apply {
        if let Some(callee) = module.defined_func_mut(callee_id) {
            materialize_const_params(callee, &uniform_args);
            mutated.push(callee_id);
        }
    }
    mutated
}

/// Inserts `ConstInt` / `AddrOfGlobal` definitions at the top of `bb0` for each
/// specialized parameter and rewrites all uses of `func.params[param_idx]`.
fn materialize_const_params(func: &mut Function, spec_args: &[(usize, SpecConstVal)]) {
    let entry = BlockId::new(0);
    for &(param_idx, val) in spec_args {
        let param_vid = func.params[param_idx];
        let next_iid = func.insts.len() as u32;
        let (c_vid, c_inst) = match val {
            SpecConstVal::Int(bits, ty) => {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(if ty == TypeId::F64 { ConstData::Float(bits) } else { ConstData::Int(bits) });
                let vid = func.alloc_value(next_iid, ty, ValueFlags::CONST);
                let inst = Inst {
                    op: if ty == TypeId::F64 { Opcode::ConstFloat } else { Opcode::ConstInt },
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: cidx,
                    ops_len: 0,
                    result: vid,
                };
                (vid, inst)
            }
            SpecConstVal::RoData(did) => {
                let op_start = func.operand_pool.len() as u32;
                func.operand_pool.push(did.raw());
                let vid = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
                let inst = Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: op_start,
                    ops_len: 1,
                    result: vid,
                };
                (vid, inst)
            }
        };
        let first = func.blocks[entry.index()].first_inst;
        let inserted = if first.is_valid() {
            func.insert_inst_before(first, c_inst)
        } else {
            func.append_inst(entry, c_inst)
        };
        func.values[c_vid.index()].def = inserted.raw();
        replace_all_uses_with(func, param_vid, c_vid);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, Linkage, ModuleBuilder,
        Opcode, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::ConstSpecializePass;
    use crate::passes::{CfgSimplifyPass, SccpPass};
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipeline, OptPipelineConfig};

    #[test]
    fn const_specialize_clones_branching_callee_and_preserves_semantics() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // internal helper(x: i64, flag: i1) -> i64 { if flag { x + 10 } else { x * 3 } }
        let helper_id = mb.declare_function(
            "helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c10 = fb.const_int(TypeId::I64, 10);
            let r1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c10);
            fb.ret(&[r1]);

            fb.switch_to_block(else_bb);
            let c3 = fb.const_int(TypeId::I64, 3);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c3);
            fb.ret(&[r2]);
        }

        // entry(x: i64) -> i64 { helper(x, true) + helper(x, false) }
        let entry_id = mb.declare_function(
            "entry",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(entry_id);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let t = fb.const_int(TypeId::I1, 1);
            let f = fb.const_int(TypeId::I1, 0);
            let a = fb
                .call(helper_id, &[x, t], TypeId::I64, None, None)
                .unwrap();
            let b = fb
                .call(helper_id, &[x, f], TypeId::I64, None, None)
                .unwrap();
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, a, b);
            fb.ret(&[sum]);
        }

        let mut module = mb.finish();
        module.defined_func_mut(helper_id).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let before = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();

        // Must be a no-op under -O2.
        let cfg_o2 = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut module, &cfg_o2, &mut cache, None)
            .unwrap();
        assert_eq!(module.functions.len(), 2);

        // Under -O3, creates 2 specialized clones and folds each branch cleanly.
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 4);
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();
        assert_eq!(before, after);

        // Verify each specialized clone folded its branch into a single block.
        let spec_fns: Vec<_> = module
            .functions
            .iter()
            .filter(|f| f.name.contains(".__wz_spec_"))
            .collect();
        assert_eq!(spec_fns.len(), 2);
        for sf in spec_fns {
            let has_branch = (0..sf.blocks.len()).any(|bi| {
                sf.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|iid| sf.insts[iid.index()].op == wz_ir::Opcode::Branch)
            });
            assert!(
                !has_branch,
                "expected specialized clone {} to fold branch",
                sf.name
            );
        }
    }

    #[test]
    fn const_specialize_caps_default_tier_callee_size_while_keeping_hot_budget() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_id = mb.declare_function(
            "large_branching_helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }

        let default_caller = mb.declare_function(
            "default_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(default_caller);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let t = fb.const_int(TypeId::I1, 1);
            let r = fb
                .call(helper_id, &[fb.param(0), t], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
        }

        let mut default_only = mb.finish();
        default_only
            .defined_func_mut(helper_id)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        verify_module(&default_only).unwrap();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut default_only, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(
            default_only.functions.len(),
            2,
            "Tier::Default must NOT specialize >80-inst callee"
        );

        // Now call the same >80-inst callee inside a loop (`Tier::Hot`).
        let mut mb2 = ModuleBuilder::new(target);
        let h2 = mb2.declare_function(
            "large_branching_helper_hot",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(h2);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }
        let hot_caller = mb2.declare_function(
            "hot_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(hot_caller);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);
            fb.switch_to_block(ph);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let t = fb.const_int(TypeId::I1, 1);
            let seed = fb.call(h2, &[n, t], TypeId::I64, None, None).unwrap();
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, seed)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_a = fb.call(h2, &[acc, t], TypeId::I64, None, None).unwrap();
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            // A third, nonconstant call prevents uniform propagation from
            // folding the original and hiding reuse of the hot specialization.
            let flag = fb.icmp(wz_ir::ICmpPred::Ult, acc, n);
            let result = fb.call(h2, &[acc, flag], TypeId::I64, None, None).unwrap();
            fb.ret(&[result]);
        }
        let mut hot_mod = mb2.finish();
        hot_mod.defined_func_mut(h2).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&hot_mod).unwrap();

        let mut hot_cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut hot_mod, &cfg_o3, &mut hot_cache, None)
            .unwrap();
        verify_module(&hot_mod).unwrap();
        let caller = hot_mod.defined_func(hot_caller).unwrap();
        let calls: Vec<_> = caller
            .insts
            .iter()
            .filter(|i| i.op == Opcode::Call)
            .map(|i| caller.aux_calls[i.aux as usize].target.clone())
            .collect();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0], calls[1]);
        assert_ne!(calls[0], wz_ir::CallTarget::Direct(h2));
        assert_eq!(calls[2], wz_ir::CallTarget::Direct(h2));
        assert_eq!(
            hot_mod.functions.len(),
            3,
            "Tier::Hot loop site must retain full 450-inst specialization budget"
        );
    }

    #[test]
    fn tail_dispatch_only_specializes_a_loop_selector() {
        use wz_ir::{CallTarget, ICmpPred};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let callee = mb.declare_function("sum_or_scale", vec![i, i, i], vec![i], CallingConv::Rust);
        let mut b = mb.build_function(callee);
        let [entry, hdr, body, yes, no, cont, end] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let (n, mode, x) = (b.param(0), b.param(1), b.param(2));
        let z = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        b.jump(hdr);
        b.switch_to_block(hdr);
        let (idx, k) = b.phi(i, &[(entry, z)]);
        let (aid, acc) = b.phi(i, &[(entry, one)]);
        let test = b.icmp(ICmpPred::Slt, k, n);
        b.branch(test, body, end);
        b.switch_to_block(body);
        let pred = b.icmp(ICmpPred::Eq, mode, z);
        b.branch(pred, yes, no);
        b.switch_to_block(yes);
        let sum = b.add(acc, x);
        b.jump(cont);
        b.switch_to_block(no);
        let product = b.mul(acc, x);
        b.jump(cont);
        b.switch_to_block(cont);
        let (_, v) = b.phi(i, &[(yes, sum), (no, product)]);
        let next = b.add(k, one);
        b.add_phi_incoming(idx, cont, next);
        b.add_phi_incoming(aid, cont, v);
        b.jump(hdr);
        b.switch_to_block(end);
        b.ret(&[acc]);
        b.finish();
        let mut entries = vec![];
        for (name, mode, value) in [
            ("sum", Some(0), 2),
            ("more", Some(0), 4),
            ("scale", Some(1), 2),
            ("dynamic", None, 2),
        ] {
            let id = mb.declare_function(name, vec![i, i], vec![i], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let n = b.param(0);
            let m = if let Some(raw) = mode {
                b.const_int(i, raw)
            } else {
                b.param(1)
            };
            let x = b.const_int(i, value);
            b.tail_call(callee, &[n, m, x], None);
            b.finish();
            entries.push(id);
        }
        let mut m = mb.finish();
        m.defined_func_mut(callee).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&m).unwrap();
        let run = |m: &wz_ir::Module| {
            entries
                .iter()
                .map(|&id| {
                    Interpreter::new(m, InterpConfig::default())
                        .run(id, &[InterpValue::i64(7), InterpValue::i64(1)])
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let before = run(&m);
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        for (a, b) in before.iter().zip(run(&m)) {
            assert_eq!(a.status, b.status);
            assert_eq!(a.memory_digest, b.memory_digest);
        }
        assert_eq!(m.functions.len(), 7);
        let target_of = |idx: usize| {
            let f = m.defined_func(entries[idx]).unwrap();
            let term = f.insts[f.blocks[0].last_inst.index()];
            assert_eq!(term.op, Opcode::TailCall);
            f.aux_calls[term.aux as usize].target.clone()
        };
        assert_eq!(target_of(0), target_of(1));
        assert_ne!(target_of(0), target_of(2));
        assert_eq!(target_of(3), CallTarget::Direct(callee));
    }

    #[test]
    fn aggregate_initializer_tests_the_sign_bit_of_zero() {
        use wz_ir::{ICmpPred, ParamAttrs, ParamKind};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let i = TypeId::I64;
        let helper = mb.declare_function(
            "init",
            vec![TypeId::PTR, TypeId::F64],
            vec![],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(helper);
        let [pre, init, fill] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let ptr = b.param(0);
        let arg = b.param(1);
        let bits = b.cast(Opcode::Bitcast, arg, i);
        let zero = b.const_int(i, 0);
        let c = b.icmp(ICmpPred::Eq, bits, zero);
        b.branch(c, init, fill);
        b.switch_to_block(init);
        let value = b.const_int(i, 17);
        b.store(ptr, value, 8);
        b.ret(&[]);
        b.switch_to_block(fill);
        b.store(ptr, bits, 8);
        b.ret(&[]);
        b.finish();
        let caller = mb.declare_function("caller", vec![], vec![i], CallingConv::Rust);
        let mut b = mb.build_function(caller);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let slot = b.create_slot(8, 8);
        let ptr = b.addr_of_slot(slot);
        let mut result = b.const_int(i, 0);
        for v in [0f64, -0f64] {
            let x = b.const_float_bits(TypeId::F64, v.to_bits() as u128);
            b.call(helper, &[ptr, x], TypeId::VOID, None, None);
            let word = b.load(ptr, i, 8);
            result = b.add(result, word);
        }
        b.ret(&[result]);
        b.finish();
        let mut m = mb.finish();
        let h = m.defined_func_mut(helper).unwrap();
        h.sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::PLAIN
            },
            ParamAttrs::PLAIN,
        ];
        h.meta.linkage = Linkage::Internal;
        verify_module(&m).unwrap();
        let run = |m: &wz_ir::Module| {
            Interpreter::new(m, InterpConfig::default())
                .run(caller, &[])
                .unwrap()
                .status
        };
        let before = run(&m);
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert_eq!(run(&m), before);
        assert_eq!(m.functions.len(), 3);
        assert!(m.functions.last().unwrap().meta.always_inline);
    }

    #[test]
    fn caller_clone_inherits_specialized_constructor() {
        use wz_ir::{CallTarget, ICmpPred, ParamAttrs, ParamKind};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let i = TypeId::I64;
        // Intentionally declare the caller first. Cloning the worker before
        // rewriting its constructor used to leave a generic call in the copy.
        let entry = mb.declare_function("entry", vec![i], vec![i], CallingConv::Rust);
        let worker = mb.declare_function("worker", vec![i, i], vec![i], CallingConv::Rust);
        let ctor = mb.declare_function("init", vec![TypeId::PTR, i], vec![], CallingConv::Rust);
        let mut b = mb.build_function(entry);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.param(0);
        let mode = b.const_int(i, 1);
        let result = b.call(worker, &[x, mode], i, None, None).unwrap();
        b.ret(&[result]);
        b.finish();
        let mut b = mb.build_function(worker);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let slot = b.create_slot(8, 8);
        let ptr = b.addr_of_slot(slot);
        let zero = b.const_int(i, 0);
        b.call(ctor, &[ptr, zero], TypeId::VOID, None, None);
        let base = b.load(ptr, i, 8);
        let data = b.param(0);
        let flag = b.param(1);
        let pred = b.icmp(ICmpPred::Ne, flag, zero);
        let value = b.select(pred, data, base);
        b.ret(&[value]);
        b.finish();
        let mut b = mb.build_function(ctor);
        let [before, a, z] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(before);
        let dest = b.param(0);
        let value = b.param(1);
        let zero = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        let c = b.icmp(ICmpPred::Eq, value, zero);
        b.branch(c, z, a);
        b.switch_to_block(z);
        b.store(dest, one, 8);
        b.ret(&[]);
        b.switch_to_block(a);
        b.store(dest, value, 8);
        b.ret(&[]);
        b.finish();
        let mut m = mb.finish();
        m.defined_func_mut(worker).unwrap().meta.linkage = Linkage::Internal;
        let init = m.defined_func_mut(ctor).unwrap();
        init.meta.linkage = Linkage::Internal;
        init.sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::PLAIN
            },
            ParamAttrs::PLAIN,
        ];
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        ConstSpecializePass
            .run(&mut m, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&m).unwrap();
        let clone = m
            .functions
            .iter()
            .find(|f| f.name.starts_with("worker.__wz_spec_"))
            .unwrap();
        let call = clone.insts.iter().find(|i| i.op == Opcode::Call).unwrap();
        let CallTarget::Direct(init) = clone.aux_calls[call.aux as usize].target else {
            panic!()
        };
        assert_ne!(init, ctor);
        assert!(m.defined_func(init).unwrap().meta.always_inline);
    }

    #[test]
    fn uniform_ipcp_folds_large_multi_caller_internal_callee_in_place() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Large internal callee (>450 insts) called from 2 sites, both passing flag=1.
        let callee_id = mb.declare_function(
            "large_uniform_callee",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_id);
            let entry = fb.create_block();
            let fast = fb.create_block();
            let dead = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, fast, dead);

            fb.switch_to_block(fast);
            let c7 = fb.const_int(TypeId::I64, 7);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, x, c7);
            fb.ret(&[r]);

            fb.switch_to_block(dead);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..480 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);
        }

        let caller_id = mb.declare_function(
            "caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let t = fb.const_int(TypeId::I1, 1);
            let a = fb.call(callee_id, &[x, t], TypeId::I64, None, None).unwrap();
            let b = fb.call(callee_id, &[a, t], TypeId::I64, None, None).unwrap();
            fb.ret(&[b]);
        }

        let mut module = mb.finish();
        module.defined_func_mut(callee_id).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let before = Interpreter::new(&module, InterpConfig::default())
            .run(caller_id, &[InterpValue::i64(5)])
            .unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 2, "uniform IPCP must not clone");
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(caller_id, &[InterpValue::i64(5)])
            .unwrap();
        assert_eq!(before, after);
        let callee = module.defined_func(callee_id).unwrap();
        assert_eq!(
            callee.blocks.len(),
            1,
            "dead 480-inst branch must fold away completely via uniform IPCP"
        );
    }
}
