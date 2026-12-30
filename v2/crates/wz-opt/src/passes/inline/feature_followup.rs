//! Follow-up inlining helpers for `#[target_feature]`-unlocked calls and sole-caller
//! dual-site pure `sret` leaf helpers (e.g. `memchr`/`aho-corasick` generic `Vector`
//! wrappers into `#[target_feature(enable = "avx2")]`, and `zmij::to_decimal<f64>`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{CallTarget, FuncId, InstId, Linkage, Module, Opcode};
use wz_target::{CpuFeatures, OptLevel};

use crate::analysis::{AllocatorKind, Tier, classify_allocator_symbol};

use super::is_drop_glue_name;

/// Maximum newly-exposed feature-unlocked follow-up calls enqueued per caller.
/// Generous enough for unrolled AVX2 scanners (`memchr3`, `SlimAVX2<4>`) with 30-60
/// tiny `_mm256_*` wrapper calls.
pub(super) const MAX_FEATURE_UNLOCKED_FOLLOWUPS: usize = 128;

/// Returns `true` when `callee` is a tiny call-free leaf with non-baseline target
/// features (e.g. `core::arch::x86_64::_mm256_*` wrappers, whose Win64 ABI passes and
/// returns `__m256i` via stack pointers + `sret`). Inlining them shrinks the caller.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_tiny_feature_leaf(
    module: &Module,
    callee: &wz_ir::Function,
    call_site_tier: Tier,
    caller_cold: bool,
    level: OptLevel,
    is_drop_glue: bool,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    callee_inst_count: usize,
) -> bool {
    call_site_tier != Tier::Cold
        && !caller_cold
        && matches!(level, OptLevel::Default | OptLevel::Aggressive)
        && !is_drop_glue
        && !has_calls
        && !has_invoke_or_dealloc
        && callee_inst_count <= 36
        && callee.meta.target_features != module.target.features
}

/// Returns `true` when `callee` is a small pure call-free loop-free SIMD helper
/// (e.g. `zmij::to_bcd_4x4`) that should inline at `Tier::Default` across up to 4 sites
/// without paying the multi-caller non-hint penalty.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_small_pure_simd_leaf(
    level: OptLevel,
    call_site_tier: Tier,
    caller_cold: bool,
    callee_cold: bool,
    is_same_scc: bool,
    callee: &wz_ir::Function,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    is_drop_glue: bool,
    has_eh: bool,
    callee_has_loop: bool,
    caller_site_count: usize,
    callee_inst_count: usize,
) -> bool {
    level == OptLevel::Aggressive
        && call_site_tier != Tier::Cold
        && !caller_cold
        && !callee_cold
        && !is_same_scc
        && !has_calls
        && !has_invoke_or_dealloc
        && !is_drop_glue
        && !has_eh
        && !callee_has_loop
        && caller_site_count <= 4
        && callee_inst_count <= 64
        && (callee.sig.params.iter().any(|t| t.is_vec())
            || callee.sig.returns.iter().any(|t| t.is_vec()))
}

/// Returns `true` when `callee` is a pure call-free `sret` leaf invoked at exactly two
/// `Tier::Default` sites inside the same sole caller (e.g. normal + subnormal paths of
/// `write_to_zmij_buffer` calling `zmij::to_decimal<f64>`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_sole_caller_dual_sret_leaf(
    level: OptLevel,
    call_site_tier: Tier,
    caller_cold: bool,
    callee_cold: bool,
    caller_is_recursive: bool,
    is_same_scc: bool,
    callee_is_recursive: bool,
    callee: &wz_ir::Function,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    is_drop_glue: bool,
    has_eh: bool,
    has_local_slot_arg: bool,
    caller_site_count: usize,
    same_caller_sites: usize,
    already_inlined_here: bool,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    level == OptLevel::Aggressive
        && call_site_tier == Tier::Default
        && !caller_cold
        && !callee_cold
        && !caller_is_recursive
        && !is_same_scc
        && !callee_is_recursive
        && !has_calls
        && !has_invoke_or_dealloc
        && !is_drop_glue
        && !has_eh
        && callee.meta.linkage != Linkage::AvailableExternally
        && callee.sig.sret_index() == Some(0)
        && has_local_slot_arg
        && caller_site_count == 2
        && (same_caller_sites == 2 || (same_caller_sites == 1 && already_inlined_here))
        && non_cold_insts <= 220
        && callee_inst_count <= 280
        && caller_non_cold_insts <= 700
}

/// Whether inlining `start` can expose another call to `start` through callees that are always
/// inlined. Recursion that passes through an ordinary function stops there and is fine.
fn expands_into_itself(module: &Module, start: FuncId) -> bool {
    let mut seen: FxHashSet<FuncId> = FxHashSet::default();
    let mut pending = vec![start];
    while let Some(id) = pending.pop() {
        let Some(func) = module.defined_func(id) else {
            continue;
        };
        for call in &func.aux_calls {
            let CallTarget::Direct(target) = call.target else {
                continue;
            };
            if target == start {
                return true;
            }
            let follows = module
                .defined_func(target)
                .is_some_and(|f| f.meta.always_inline || is_drop_glue_name(&f.name));
            if follows && seen.insert(target) {
                pending.push(target);
            }
        }
    }
    false
}

/// Scans `[prev_inst_len..caller.insts.len()]` after an inline site to:
/// 1. Detect newly exposed allocator calls (`caller_has_local_alloc`).
/// 2. Enqueue newly exposed hot drop-glue calls (enabling `HeapOptPass`).
/// 3. Enqueue newly exposed hot non-drop calls (`newly_exposed_hot_enqueued < 16`).
/// 4. Enqueue newly exposed calls unlocked by richer caller `target_features`
///    (e.g. generic `#[inline(always)]` `One<__m256i>::find_raw` inlined into
///    `#[target_feature(enable = "avx2")]`, unlocking `_mm256_*` calls that were
///    legally blocked during bottom-up inlining of the generic helper).
#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_newly_exposed(
    module: &Module,
    caller_idx: usize,
    caller_id: FuncId,
    callee_features: CpuFeatures,
    prev_inst_len: usize,
    call_site_tier: Tier,
    level: OptLevel,
    block_tiers: &[Tier],
    scc_of: &FxHashMap<FuncId, usize>,
    recursive_funcs: &FxHashSet<FuncId>,
    caller_has_local_alloc: &mut bool,
    hot_drop_followup_added: usize,
    tiny_leaf_followup_added: usize,
    added_insts_plus_callee: usize,
    max_caller_inlined: usize,
    newly_exposed_hot_enqueued: &mut usize,
    feature_unlocked_enqueued: &mut usize,
    call_insts: &mut Vec<InstId>,
    caller_callee_sites: &mut FxHashMap<FuncId, usize>,
) {
    let caller = &module.functions[caller_idx];
    let caller_features = caller.meta.target_features;
    let check_hot_drops = call_site_tier == Tier::Hot
        && matches!(level, OptLevel::Default | OptLevel::Aggressive)
        && hot_drop_followup_added < 256;
    let check_hot_followups = call_site_tier == Tier::Hot
        && level == OptLevel::Aggressive
        && (added_insts_plus_callee < max_caller_inlined || tiny_leaf_followup_added < 512)
        && *newly_exposed_hot_enqueued < 16;
    let check_feature_unlock = callee_features != caller_features
        && !caller.meta.cold
        && matches!(level, OptLevel::Default | OptLevel::Aggressive)
        && *feature_unlocked_enqueued < MAX_FEATURE_UNLOCKED_FOLLOWUPS;

    let check_always = call_site_tier != Tier::Cold
        && !caller.meta.cold
        && matches!(level, OptLevel::Default | OptLevel::Aggressive);

    if *caller_has_local_alloc
        && !check_hot_drops
        && !check_hot_followups
        && !check_feature_unlock
        && !check_always
    {
        return;
    }

    let mut newly_exposed_calls: Vec<FuncId> = Vec::new();
    let mut newly_exposed_hot_drops: Vec<(InstId, FuncId)> = Vec::new();
    let mut newly_exposed_hot_calls: Vec<(InstId, FuncId)> = Vec::new();
    let mut newly_unlocked_calls: Vec<(InstId, FuncId)> = Vec::new();
    let mut newly_exposed_always: Vec<(InstId, FuncId)> = Vec::new();

    for raw_idx in prev_inst_len..caller.insts.len() {
        let inst = caller.insts[raw_idx];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
            continue;
        }
        let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(target_fid) = cd.target else {
            continue;
        };
        if !*caller_has_local_alloc {
            newly_exposed_calls.push(target_fid);
        }
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || target_fid == caller_id {
            continue;
        }
        let new_bb = caller.inst_links[raw_idx].block;
        if !new_bb.is_valid() {
            continue;
        }
        let new_iid = InstId::from_usize(raw_idx);
        let new_tier = block_tiers.get(new_bb.index()).copied();

        if (check_hot_drops || check_hot_followups) && new_tier == Some(Tier::Hot) {
            if check_hot_drops {
                newly_exposed_hot_drops.push((new_iid, target_fid));
            }
            if check_hot_followups
                && scc_of.get(&target_fid) != scc_of.get(&caller_id)
                && !recursive_funcs.contains(&target_fid)
            {
                newly_exposed_hot_calls.push((new_iid, target_fid));
            }
        }
        if check_always
            && new_tier != Some(Tier::Cold)
            && module.defined_func(target_fid).is_some_and(|f| f.meta.always_inline)
        {
            newly_exposed_always.push((new_iid, target_fid));
        }
        if check_feature_unlock
            && new_tier != Some(Tier::Cold)
            && scc_of.get(&target_fid) != scc_of.get(&caller_id)
            && !recursive_funcs.contains(&target_fid)
        {
            newly_unlocked_calls.push((new_iid, target_fid));
        }
    }

    if !*caller_has_local_alloc {
        for target_fid in newly_exposed_calls {
            if module.func_name(target_fid).is_some_and(|n| {
                matches!(
                    classify_allocator_symbol(n),
                    Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                )
            }) {
                *caller_has_local_alloc = true;
                break;
            }
        }
    }
    let mut pushed_iids: FxHashSet<InstId> = FxHashSet::default();
    if *caller_has_local_alloc {
        for (new_iid, target_fid) in newly_exposed_hot_drops {
            if let Some(target_fn) = module.defined_func(target_fid)
                && is_drop_glue_name(&target_fn.name)
                && pushed_iids.insert(new_iid)
            {
                call_insts.push(new_iid);
                *caller_callee_sites.entry(target_fid).or_insert(0) += 1;
            }
        }
    }
    for (new_iid, target_fid) in newly_exposed_always {
        if !recursive_funcs.contains(&target_fid) || !expands_into_itself(module, target_fid) {
            if pushed_iids.insert(new_iid) {
                call_insts.push(new_iid);
                *caller_callee_sites.entry(target_fid).or_insert(0) += 1;
            }
        }
    }
    for (new_iid, target_fid) in newly_exposed_hot_calls {
        if *newly_exposed_hot_enqueued >= 16 {
            break;
        }
        if let Some(target_fn) = module.defined_func(target_fid)
            && !is_drop_glue_name(&target_fn.name)
            && (added_insts_plus_callee < max_caller_inlined
                || super::inline_alias::is_tiny_call_free_leaf_fn(target_fn))
            && pushed_iids.insert(new_iid)
        {
            call_insts.push(new_iid);
            *caller_callee_sites.entry(target_fid).or_insert(0) += 1;
            *newly_exposed_hot_enqueued += 1;
        }
    }
    for (new_iid, target_fid) in newly_unlocked_calls {
        if *feature_unlocked_enqueued >= MAX_FEATURE_UNLOCKED_FOLLOWUPS {
            break;
        }
        let Some(target_fn) = module.defined_func(target_fid) else {
            continue;
        };
        if target_fn.meta.no_inline
            || target_fn.meta.cold
            || is_drop_glue_name(&target_fn.name)
            || !target_fn.meta.target_features.is_subset_of(&caller_features)
        {
            continue;
        }
        let newly_legal = !target_fn.meta.target_features.is_subset_of(&callee_features);
        let wrapper_candidate = (target_fn.meta.always_inline || target_fn.meta.inline_hint)
            && target_fn.insts.len() <= 250;
        if (newly_legal || wrapper_candidate) && pushed_iids.insert(new_iid) {
            call_insts.push(new_iid);
            *caller_callee_sites.entry(target_fid).or_insert(0) += 1;
            *feature_unlocked_enqueued += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{FunctionMeta, ModuleBuilder, Opcode, Signature, TypeId};
    use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec, X86_64Features};

    use crate::passes::inline::InlinePass;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

    #[test]
    fn inlines_feature_gated_callee_exposed_through_generic_inline_wrapper() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let avx2_feats = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let mut intrinsic_meta = FunctionMeta::new(avx2_feats);
        intrinsic_meta.inline_hint = true;
        let intrinsic_id = mb.declare_function_with_meta(
            "mm256_cmpeq_epi8_wrap",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            intrinsic_meta,
        );
        {
            let mut fb = mb.build_function(intrinsic_id);
            let b0 = fb.create_block();
            let p0 = fb.param(0);
            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            let r = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, p0, one);
            fb.ret(&[r]);
        }

        // Generic wrapper with baseline features (cannot inline `intrinsic_id` bottom-up).
        let mut generic_meta = FunctionMeta::new(target.features);
        generic_meta.always_inline = true;
        let generic_id = mb.declare_function_with_meta(
            "generic_find_raw",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            generic_meta,
        );
        {
            let mut fb = mb.build_function(generic_id);
            let b0 = fb.create_block();
            let p0 = fb.param(0);
            fb.switch_to_block(b0);
            let c1 = fb.call(intrinsic_id, &[p0], TypeId::I64, None, None).unwrap();
            let c2 = fb.call(intrinsic_id, &[c1], TypeId::I64, None, None).unwrap();
            fb.ret(&[c2]);
        }

        // Outer `#[target_feature(enable = "avx2")]` caller at Tier::Default (no loop).
        let caller_meta = FunctionMeta::new(avx2_feats);
        let caller_id = mb.declare_function_with_meta(
            "find_avx2",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            caller_meta,
        );
        {
            let mut fb = mb.build_function(caller_id);
            let b0 = fb.create_block();
            let p0 = fb.param(0);
            fb.switch_to_block(b0);
            let r = fb.call(generic_id, &[p0], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();

        let caller = module.defined_func(caller_id).unwrap();
        let remaining_calls = caller
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, _)| caller.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|iid| matches!(caller.insts[iid.index()].op, Opcode::Call | Opcode::Invoke))
            .count();
        assert_eq!(
            remaining_calls, 0,
            "AVX2 caller must transitively inline feature-gated helpers exposed by generic wrapper"
        );
    }
}
