//! Runtime CPUID `x86-64-v3` multiversion dispatch pass (`MultiversionX86Pass`).
//!
//! When compiling portable x86-64 code (no static AVX2/SSE4.1), clones functions
//! containing vectorizable `PrefixScan`, `ByteReductions`, or `ScanUnroll` loops
//! into module-local `Linkage::Internal` helpers tagged with
//! `X86_64Features::x86_64_v3()` (`V256` AVX2 / `pminud` / `palignr` / `pshufb` / `popcnt`).
//!
//! The original entry function keeps its full signature, linkage, and fast baseline
//! SSE2 vectorized body, guarded by a relaxed module-local cache global (`0` = uninit,
//! `1` = baseline SSE2, `2` = `x86-64-v3`) initialized lazily via the backend-emitted
//! `__wz_x86_64_v3_probe` CPUID+OSXSAVE+XGETBV leaf helper.

use rustc_hash::FxHashSet;
use wz_ir::{
    AtomicOrder, BlockId, CallData, CallTarget, DataId, DataSection, FuncId, Function,
    FunctionMeta, ICmpPred, Inst, InstFlags, InstId, Linkage, Module, Opcode, ParamKind, RegionId,
    Signature, TypeId, ValueFlags, ValueId, Visibility,
};
use wz_target::{Arch, CallingConv, CpuFeatures, Os, X86_64Features};

use crate::passes::byte_reductions::{ByteReductionsPass, can_vectorize_byte_reduction};
use crate::passes::cfg_simplify::CfgSimplifyPass;
use crate::passes::dce_dse::DseAdcePass;
use crate::passes::gvn::GvnPass;
use crate::passes::licm::LicmPass;
use crate::passes::prefix_scan::{PrefixScanPass, can_vectorize_prefix_scan};
use crate::passes::scan_unroll::{ScanUnrollPass, can_vectorize_scan_unroll};
use crate::passes::sccp::SccpPass;
use crate::passes::simd_loop_vec::{
    SimdLoopVecPass, can_vectorize_simd_loop_v3, run_simd_loop_vec_on_v3_clone,
};
use crate::passes::util::{const_int_of, operand_pool_span, replace_use_in_inst};
use crate::passes::x86_vec_ext::{X86VecExtPass, can_vectorize_x86_ext};
use crate::pipeline::{
    AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig,
    PreservedAnalyses, TargetCostModel,
};

/// Module-local relaxed atomic cache (`0 = uninit`, `1 = SSE2`, `2 = SSSE3+SSE4.1`, `3 = x86-64-v3`).
pub const V3_STATE_NAME: &str = "__wz_x86_64_v3_state";
/// Module-local internal probe function intercepted by `wz-x86_64::compile_module`.
pub const V3_PROBE_NAME: &str = "__wz_x86_64_v3_probe";
/// Suffix identifying outlined baseline `SSE2` slow-path + probe fallback functions.
pub const V1_FUNC_SUFFIX: &str = ".__wz_v1";
/// Suffix identifying specialized `SSE3 + SSSE3 + SSE4.1` internal clone functions.
pub const V2_FUNC_SUFFIX: &str = ".__wz_v2";
/// Suffix identifying specialized `x86-64-v3` internal clone functions.
pub const V3_FUNC_SUFFIX: &str = ".__wz_v3";

/// Clones vectorizable x86-64 functions into `x86-64-v3` helpers behind a cached
/// runtime CPUID+OSXSAVE+XGETBV guard for portable default binaries.
pub struct MultiversionX86Pass;

impl ModulePass for MultiversionX86Pass {
    fn name(&self) -> &'static str {
        "multiversion-x86"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&wz_runtime::ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if module.target.arch != Arch::X86_64
            || cfg.target.target.arch != Arch::X86_64
            || matches!(cfg.target.target.features, CpuFeatures::X86_64(f) if f.supports_avx2())
            || !cfg.level.allows_wide_vectorization()
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let baseline_has_v2 = matches!(
            cfg.target.target.features,
            CpuFeatures::X86_64(f) if f.supports_sse41_ssse3()
        );
        let mut v2_target = cfg.target.target;
        v2_target.features = CpuFeatures::X86_64(X86_64Features::sse41_ssse3());
        let v2_cfg = OptPipelineConfig {
            target: TargetCostModel::from_target(v2_target),
            ..cfg.clone()
        };

        let mut v3_target = cfg.target.target;
        v3_target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let v3_cfg = OptPipelineConfig {
            target: TargetCostModel::from_target(v3_target),
            ..cfg.clone()
        };

        let orig_func_count = module.functions.len();
        let mut candidates: Vec<FuncId> = Vec::new();
        for idx in 0..orig_func_count {
            let f = &module.functions[idx];
            if !is_multiversion_candidate(f) {
                continue;
            }
            // Check using a fresh analysis cache so we never mutate cached entries mid-scan.
            let mut fc = FunctionAnalysisCache::new();
            let wants_v3 = can_vectorize_prefix_scan(f, Some(module), &v3_cfg, &mut fc)
                || can_vectorize_byte_reduction(f, Some(module), &v3_cfg, &mut fc)
                || can_vectorize_scan_unroll(f, Some(module), &v3_cfg, &mut fc)
                || can_vectorize_x86_ext(f, Some(module), &v3_cfg, &mut fc);
            if wants_v3 {
                candidates.push(f.id);
            }
        }

        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut state_data_id: Option<DataId> = None;
        let mut probe_fid: Option<FuncId> = None;
        let mut changed = false;
        let mut existing_names: FxHashSet<String> =
            module.functions.iter().map(|f| f.name.clone()).collect();

        for orig_fid in candidates {
            let Some(orig_fn) = module.defined_func(orig_fid).cloned() else {
                continue;
            };
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", orig_fn.name);
            if existing_names.contains(&v3_name) {
                continue;
            }

            let mut v3_fn = orig_fn.clone();
            v3_fn.meta.linkage = Linkage::Internal;
            v3_fn.meta.visibility = Visibility::Hidden;
            v3_fn.meta.address_significant = false;
            v3_fn.meta.no_inline = true;
            v3_fn.meta.target_features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());

            // Optimize the `v3` clone with AVX2/SSE4.1/SSSE3/POPCNT enabled before renaming
            // to `V3_FUNC_SUFFIX`, since the vectorizers skip already-specialized clones.
            let mut v3_cache = FunctionAnalysisCache::new();
            let p1 = PrefixScanPass.run(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p1);
            let p2 = ByteReductionsPass.run(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p2);
            let p3 = ScanUnrollPass.run(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p3);
            let p3b = X86VecExtPass.run(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p3b);
            if p1 == PreservedAnalyses::ALL
                && p2 == PreservedAnalyses::ALL
                && p3 == PreservedAnalyses::ALL
                && p3b == PreservedAnalyses::ALL
            {
                continue;
            }
            v3_fn.name = v3_name;
            let p4 = LicmPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p4);
            let p5 = GvnPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p5);
            if prune_dead_avx2_tails(&mut v3_fn) {
                v3_fn.recompute_cfg();
                v3_cache.invalidate(PreservedAnalyses::NONE);
            }
            let p5b = SccpPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p5b);
            let p6 = CfgSimplifyPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p6);
            if prune_dead_avx2_tails(&mut v3_fn) {
                v3_fn.recompute_cfg();
                v3_cache.invalidate(PreservedAnalyses::NONE);
                let p6b = CfgSimplifyPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
                v3_cache.invalidate(p6b);
            }
            let p7 = DseAdcePass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p7);
            v3_fn.recompute_cfg();

            let state_id = *state_data_id.get_or_insert_with(|| ensure_v3_state_data(module));
            let p_fid = *probe_fid.get_or_insert_with(|| ensure_v3_probe_func(module));

            let v3_fid = FuncId::from_usize(module.func_index.len());
            v3_fn.id = v3_fid;
            v3_fn.meta.inline_hint = false;
            v3_fn.meta.always_inline = false;
            v3_fn.meta.pin_identity = false;
            for cd in &mut v3_fn.aux_calls {
                if cd.target == CallTarget::Direct(orig_fid) {
                    cd.target = CallTarget::Direct(v3_fid);
                }
            }
            existing_names.insert(v3_fn.name.clone());
            let fn_idx = module.functions.len() as u32;
            module.functions.push(v3_fn);
            module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

            let orig_has_v2 = baseline_has_v2
                || matches!(
                    orig_fn.meta.target_features,
                    CpuFeatures::X86_64(f) if f.supports_sse41_ssse3()
                );
            let v2_name = format!("{}{V2_FUNC_SUFFIX}", orig_fn.name);
            let v2_fid = if !orig_has_v2 && !existing_names.contains(&v2_name) {
                let mut v2_fn = orig_fn.clone();
                v2_fn.meta.linkage = Linkage::Internal;
                v2_fn.meta.visibility = Visibility::Hidden;
                v2_fn.meta.address_significant = false;
                v2_fn.meta.no_inline = true;
                v2_fn.meta.inline_hint = false;
                v2_fn.meta.always_inline = false;
                v2_fn.meta.pin_identity = false;
                v2_fn.meta.target_features = CpuFeatures::X86_64(X86_64Features::sse41_ssse3());

                // Run `PrefixScanPass` with `sse41_ssse3` features (it selects `i16`/`pminud`/
                // `palignr` IR); `ByteReductionsPass` and `ScanUnrollPass` are 128-bit feature-
                // agnostic and run once later in the main pipeline on this clone.
                let mut v2_cache = FunctionAnalysisCache::new();
                let vp1 = PrefixScanPass.run(&mut v2_fn, Some(module), &v2_cfg, &mut v2_cache)?;
                v2_cache.invalidate(vp1);
                v2_fn.name = v2_name;
                if vp1 != PreservedAnalyses::ALL {
                    let vp4 = LicmPass.run(&mut v2_fn, None, &v2_cfg, &mut v2_cache)?;
                    v2_cache.invalidate(vp4);
                    let vp5 = GvnPass.run(&mut v2_fn, None, &v2_cfg, &mut v2_cache)?;
                    v2_cache.invalidate(vp5);
                    let vp6 = CfgSimplifyPass.run(&mut v2_fn, None, &v2_cfg, &mut v2_cache)?;
                    v2_cache.invalidate(vp6);
                    let vp7 = DseAdcePass.run(&mut v2_fn, None, &v2_cfg, &mut v2_cache)?;
                    v2_cache.invalidate(vp7);
                }
                v2_fn.recompute_cfg();

                let fid = FuncId::from_usize(module.func_index.len());
                v2_fn.id = fid;
                for cd in &mut v2_fn.aux_calls {
                    if cd.target == CallTarget::Direct(orig_fid) {
                        cd.target = CallTarget::Direct(fid);
                    }
                }
                existing_names.insert(v2_fn.name.clone());
                let idx = module.functions.len() as u32;
                module.functions.push(v2_fn);
                module.func_index.push(wz_ir::FuncEntry::Defined(idx));
                Some(fid)
            } else {
                None
            };

            install_frameless_dispatch(
                module,
                orig_fid,
                v3_fid,
                v2_fid,
                state_id,
                p_fid,
                &mut existing_names,
            );
            analyses.invalidate_function(orig_fid, PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            analyses.invalidate_module(PreservedAnalyses::NONE);
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Post-fusion `x86-64-v3` multiversion pass for [`SimdLoopVecPass`] (`FusedMapWideReduce`,
/// `WideReduce`, and AVX2 `V256`-capable `ElemMap` loops).
///
/// Runs strictly after `FuseProducerConsumerPass` and immediately before `SimdLoopVecPass`
/// on portable x86-64 builds:
/// 1. Upgrades any pre-existing `.__wz_v3` clone (created earlier by [`MultiversionX86Pass`])
///    with AVX2 `V256` `SimdLoopVecPass`.
/// 2. Clones newly eligible functions into `.__wz_v3` (`V256` AVX2) behind the shared cached
///    CPUID guard (without creating a redundant `.__wz_v2` clone), leaving the original entry
///    function to be vectorized to baseline SSE2 `V128` by the immediately following
///    [`SimdLoopVecPass`].
pub struct MultiversionX86SimdLoopsPass;

impl ModulePass for MultiversionX86SimdLoopsPass {
    fn name(&self) -> &'static str {
        "multiversion-x86-simd-loops"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&wz_runtime::ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if module.target.arch != Arch::X86_64
            || cfg.target.target.arch != Arch::X86_64
            || matches!(cfg.target.target.features, CpuFeatures::X86_64(f) if f.supports_avx2())
            || !cfg.level.allows_wide_vectorization()
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut v3_target = cfg.target.target;
        v3_target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let v3_cfg = OptPipelineConfig {
            target: TargetCostModel::from_target(v3_target),
            ..cfg.clone()
        };

        let orig_func_count = module.functions.len();
        let mut existing_names: FxHashSet<String> =
            module.functions.iter().map(|f| f.name.clone()).collect();
        let mut existing_v3: Vec<FuncId> = Vec::new();
        let mut candidates: Vec<FuncId> = Vec::new();
        for idx in 0..orig_func_count {
            let f = &module.functions[idx];
            if f.name.ends_with(V3_FUNC_SUFFIX) {
                let mut fc = FunctionAnalysisCache::new();
                if can_vectorize_simd_loop_v3(f, Some(module), &v3_cfg, &mut fc) {
                    existing_v3.push(f.id);
                }
                continue;
            }
            if !is_multiversion_candidate(f) {
                continue;
            }
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", f.name);
            if existing_names.contains(&v3_name) {
                continue;
            }
            let mut fc = FunctionAnalysisCache::new();
            if can_vectorize_simd_loop_v3(f, Some(module), &v3_cfg, &mut fc) {
                candidates.push(f.id);
            }
        }

        if existing_v3.is_empty() && candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut changed = false;

        // 1. Upgrade any pre-existing `.__wz_v3` clone with AVX2 `V256` `SimdLoopVecPass`.
        for v3_fid in existing_v3 {
            let Some(mut v3_fn) = module.defined_func(v3_fid).cloned() else {
                continue;
            };
            let mut v3_cache = FunctionAnalysisCache::new();
            let p1 = run_simd_loop_vec_on_v3_clone(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p1);
            if p1 == PreservedAnalyses::ALL {
                continue;
            }
            run_v3_simd_cleanup(&mut v3_fn, &v3_cfg, &mut v3_cache)?;
            v3_fn.recompute_cfg();
            *module
                .defined_func_mut(v3_fid)
                .expect("pre-existing v3 clone exists") = v3_fn;
            analyses.invalidate_function(v3_fid, PreservedAnalyses::NONE);
            changed = true;
        }

        // 2. Clone newly eligible functions into `.__wz_v3` and install cached CPUID dispatch.
        let mut state_data_id: Option<DataId> = None;
        let mut probe_fid: Option<FuncId> = None;

        for orig_fid in candidates {
            let Some(orig_fn) = module.defined_func(orig_fid).cloned() else {
                continue;
            };
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", orig_fn.name);
            if existing_names.contains(&v3_name) {
                continue;
            }

            let mut v3_fn = orig_fn.clone();
            v3_fn.meta.linkage = Linkage::Internal;
            v3_fn.meta.visibility = Visibility::Hidden;
            v3_fn.meta.address_significant = false;
            v3_fn.meta.no_inline = true;
            v3_fn.meta.target_features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());

            // Run `SimdLoopVecPass` BEFORE renaming to `.__wz_v3`.
            let mut v3_cache = FunctionAnalysisCache::new();
            let p1 = SimdLoopVecPass.run(&mut v3_fn, Some(module), &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p1);
            if p1 == PreservedAnalyses::ALL {
                continue;
            }
            v3_fn.name = v3_name;
            run_v3_simd_cleanup(&mut v3_fn, &v3_cfg, &mut v3_cache)?;
            v3_fn.recompute_cfg();

            let state_id = *state_data_id.get_or_insert_with(|| ensure_v3_state_data(module));
            let p_fid = *probe_fid.get_or_insert_with(|| ensure_v3_probe_func(module));

            let v3_fid = FuncId::from_usize(module.func_index.len());
            v3_fn.id = v3_fid;
            v3_fn.meta.inline_hint = false;
            v3_fn.meta.always_inline = false;
            v3_fn.meta.pin_identity = false;
            for cd in &mut v3_fn.aux_calls {
                if cd.target == CallTarget::Direct(orig_fid) {
                    cd.target = CallTarget::Direct(v3_fid);
                }
            }
            existing_names.insert(v3_fn.name.clone());
            let fn_idx = module.functions.len() as u32;
            module.functions.push(v3_fn);
            module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

            install_frameless_dispatch(
                module,
                orig_fid,
                v3_fid,
                None,
                state_id,
                p_fid,
                &mut existing_names,
            );
            analyses.invalidate_function(orig_fid, PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            analyses.invalidate_module(PreservedAnalyses::NONE);
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn run_v3_simd_cleanup(
    v3_fn: &mut Function,
    v3_cfg: &OptPipelineConfig,
    v3_cache: &mut FunctionAnalysisCache,
) -> Result<(), String> {
    let p2 = GvnPass.run(v3_fn, None, v3_cfg, v3_cache)?;
    v3_cache.invalidate(p2);
    let p3 = SccpPass.run(v3_fn, None, v3_cfg, v3_cache)?;
    v3_cache.invalidate(p3);
    let p4 = CfgSimplifyPass.run(v3_fn, None, v3_cfg, v3_cache)?;
    v3_cache.invalidate(p4);
    let p5 = DseAdcePass.run(v3_fn, None, v3_cfg, v3_cache)?;
    v3_cache.invalidate(p5);
    Ok(())
}

pub(crate) fn is_multiversion_candidate(f: &Function) -> bool {
    if f.name == V3_PROBE_NAME
        || f.name.ends_with(V3_FUNC_SUFFIX)
        || f.name.ends_with(V2_FUNC_SUFFIX)
        || f.name.ends_with(V1_FUNC_SUFFIX)
    {
        return false;
    }
    if matches!(f.meta.target_features, CpuFeatures::X86_64(feats) if feats.supports_avx2())
        || f.meta.opt_level.optimize_for_size()
        || f.meta.cold
        || f.meta.calling_conv == CallingConv::Naked
        || f.sig.calling_conv == CallingConv::Naked
        || f.sig.variadic
        || f.sig.returns.len() > 2
        || f.sig.call_result_type().is_none()
        || (f.sig.returns.len() == 2
            && !f.sig.returns.iter().all(|&t| {
                matches!(
                    t,
                    TypeId::I1
                        | TypeId::I8
                        | TypeId::I16
                        | TypeId::I32
                        | TypeId::I64
                        | TypeId::PTR
                        | TypeId::F32
                        | TypeId::F64
                )
            }))
        || f.blocks.is_empty()
        || f.aux_calls.len() + 3 >= u16::MAX as usize
        || f.sig
            .params
            .iter()
            .chain(f.sig.returns.iter())
            .any(|t| t.is_vec() && t.byte_size(8).is_some_and(|b| b > 16))
    {
        return false;
    }
    if f.sig.param_attrs.iter().any(|a| a.kind != ParamKind::Plain) {
        return false;
    }
    if f.blocks[0].region.is_valid()
        || f.block_insts(BlockId::from_usize(0))
            .next()
            .is_some_and(|iid| f.insts[iid.index()].op.is_eh_pad())
    {
        return false;
    }
    let mut has_eh = false;
    let mut live_insts = 0usize;
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            live_insts += 1;
            match f.insts[iid.index()].op {
                Opcode::InlineAsm | Opcode::InlineAsmBr => return false,
                Opcode::Invoke
                | Opcode::LandingPad
                | Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::Resume
                | Opcode::CatchRet
                | Opcode::CleanupRet => has_eh = true,
                _ => {}
            }
        }
    }
    // Cap EH-bearing multiversion clones to avoid duplicating huge unwind-dense functions.
    !(has_eh && live_insts > 3000)
}

fn func_has_eh(f: &Function) -> bool {
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            if matches!(
                f.insts[iid.index()].op,
                Opcode::Invoke
                    | Opcode::LandingPad
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupPad
                    | Opcode::Resume
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
            ) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn ensure_v3_state_data(module: &mut Module) -> DataId {
    if let Some(d) = module.data_objects.iter().find(|d| d.name == V3_STATE_NAME) {
        return d.id;
    }
    let id = module.add_data_object(V3_STATE_NAME, 4, DataSection::Bss, vec![0u8; 4]);
    let obj = &mut module.data_objects[id.index()];
    obj.linkage = Linkage::Internal;
    obj.visibility = Visibility::Hidden;
    obj.writable = true;
    id
}

pub(crate) fn ensure_v3_probe_func(module: &mut Module) -> FuncId {
    if let Some(f) = module.functions.iter().find(|f| f.name == V3_PROBE_NAME) {
        return f.id;
    }
    let mut meta = FunctionMeta::new(CpuFeatures::X86_64(X86_64Features::baseline()));
    meta.linkage = Linkage::Internal;
    meta.visibility = Visibility::Hidden;
    meta.address_significant = false;
    meta.no_inline = true;
    meta.calling_conv = module.target.default_c_call_conv();
    let sig = Signature {
        params: Vec::new(),
        returns: vec![TypeId::I32],
        calling_conv: meta.calling_conv,
        variadic: false,
        param_attrs: Vec::new(),
        ret_attrs: Vec::new(),
    };
    let fid = module.define_function(V3_PROBE_NAME, sig, Some(meta));
    let f = module.defined_func_mut(fid).expect("probe function created");
    let bb = f.create_block();
    // Safe baseline fallback body (`return 1` -> SSE2) for IR interpreter / non-x86 tests;
    // `wz-x86_64::compile_module` replaces this with the real CPUID+OSXSAVE+XGETBV probe.
    let one = emit_const_int(f, bb, TypeId::I32, 1);
    emit_void(f, bb, Opcode::Return, InstFlags::NONE, &[one.raw()], 0);
    f.recompute_cfg();
    fid
}

fn can_use_tail_call(func: &Function, target_os_windows: bool) -> bool {
    if func_has_eh(func) {
        return false;
    }
    let is_win64 = matches!(func.meta.calling_conv, CallingConv::Win64)
        || (target_os_windows && !matches!(func.meta.calling_conv, CallingConv::SysV64));
    match func.sig.returns.as_slice() {
        [] => {}
        [ret_ty] => {
            // Exclude I128/F128/Pair/V256/V512 so Win64 never requires hidden `sret`.
            let ok = matches!(
                *ret_ty,
                TypeId::I1
                    | TypeId::I8
                    | TypeId::I16
                    | TypeId::I32
                    | TypeId::I64
                    | TypeId::PTR
                    | TypeId::F32
                    | TypeId::F64
            ) || (!is_win64 && ret_ty.is_vec() && ret_ty.byte_size(8) == Some(16));
            if !ok {
                return false;
            }
        }
        [r0, r1] => {
            // Both SysV64 and Win64 return 2-scalar pairs in `(rax, rdx)` / `(xmm0, xmm1)`
            // directly (since `is_multiversion_candidate` excludes `ParamKind::SRet` and `F128`).
            let is_reg = |t: TypeId| {
                matches!(
                    t,
                    TypeId::I1
                        | TypeId::I8
                        | TypeId::I16
                        | TypeId::I32
                        | TypeId::I64
                        | TypeId::PTR
                        | TypeId::F32
                        | TypeId::F64
                )
            };
            if !is_reg(*r0) || !is_reg(*r1) {
                return false;
            }
        }
        _ => return false,
    }
    if is_win64 {
        if func.sig.params.len() > 4 {
            return false;
        }
        func.sig.params.iter().all(|&ty| {
            matches!(
                ty,
                TypeId::I1
                    | TypeId::I8
                    | TypeId::I16
                    | TypeId::I32
                    | TypeId::I64
                    | TypeId::PTR
                    | TypeId::F32
                    | TypeId::F64
            )
        })
    } else {
        let mut gpr = 0usize;
        let mut xmm = 0usize;
        for &ty in &func.sig.params {
            match ty {
                TypeId::I1
                | TypeId::I8
                | TypeId::I16
                | TypeId::I32
                | TypeId::I64
                | TypeId::PTR => gpr += 1,
                TypeId::F32 | TypeId::F64 => xmm += 1,
                t if t.is_vec() && t.byte_size(8) == Some(16) => xmm += 1,
                _ => return false,
            }
        }
        gpr <= 6 && xmm <= 8
    }
}

fn emit_dispatch_call(
    func: &mut Function,
    bb: BlockId,
    target_fid: FuncId,
    target_os_windows: bool,
) {
    let param_words: Vec<u32> = func.params.iter().map(|v| v.raw()).collect();
    let call_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(target_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    if can_use_tail_call(func, target_os_windows) {
        emit_void(
            func,
            bb,
            Opcode::TailCall,
            InstFlags::NONE,
            &param_words,
            call_aux,
        );
        return;
    }
    match func.sig.returns.as_slice() {
        [] => {
            emit_void(
                func,
                bb,
                Opcode::Call,
                InstFlags::NONE,
                &param_words,
                call_aux,
            );
            emit_void(func, bb, Opcode::Return, InstFlags::NONE, &[], 0);
        }
        [ret_ty] => {
            let ret_ty = *ret_ty;
            let res = emit_val(
                func,
                bb,
                Opcode::Call,
                InstFlags::NONE,
                ret_ty,
                ValueFlags::NONE,
                &param_words,
                call_aux,
            );
            emit_void(
                func,
                bb,
                Opcode::Return,
                InstFlags::NONE,
                &[res.raw()],
                0,
            );
        }
        [r0_ty, r1_ty] => {
            let (r0_ty, r1_ty) = (*r0_ty, *r1_ty);
            let pair_ty = func
                .sig
                .call_result_type()
                .expect("validated 2-return pair result type");
            let pair = emit_val(
                func,
                bb,
                Opcode::Call,
                InstFlags::NONE,
                pair_ty,
                ValueFlags::NONE,
                &param_words,
                call_aux,
            );
            let r0 = emit_val(
                func,
                bb,
                Opcode::ExtractResult,
                InstFlags::NONE,
                r0_ty,
                ValueFlags::NONE,
                &[pair.raw()],
                0,
            );
            let r1 = emit_val(
                func,
                bb,
                Opcode::ExtractResult,
                InstFlags::NONE,
                r1_ty,
                ValueFlags::NONE,
                &[pair.raw()],
                1,
            );
            emit_void(
                func,
                bb,
                Opcode::Return,
                InstFlags::NONE,
                &[r0.raw(), r1.raw()],
                0,
            );
        }
        _ => unreachable!("is_multiversion_candidate limits returns.len() <= 2"),
    }
}

/// Outlines the baseline SSE2 body + lazy CPUID probe into an internal `.__wz_v1`
/// helper and replaces `orig_fid` with a tiny frameless 3-block fast-path dispatcher:
///
/// ```text
/// if atomic_load(Relaxed, __wz_x86_64_v3_state) == 3 {
///     tailcall fn.__wz_v3(params...)
/// } else {
///     tailcall fn.__wz_v1(params...)
/// }
/// ```
///
/// Keeping both the cold CPUID probe call and the heavy SSE2 fallback body out of the
/// entry function prevents `wz-x86_64` from saving/restoring callee-saved GPRs, Win64
/// `xmm6..xmm15`, or an SEH `rbp` frame before dispatching to `.__wz_v3`.
pub(crate) fn install_frameless_dispatch(
    module: &mut Module,
    orig_fid: FuncId,
    v3_fid: FuncId,
    v2_fid: Option<FuncId>,
    state_id: DataId,
    probe_fid: FuncId,
    existing_names: &mut FxHashSet<String>,
) {
    let is_win_os = module.target.os == Os::Windows;
    let orig_fn = module
        .defined_func(orig_fid)
        .expect("candidate function exists")
        .clone();
    let v1_name = format!("{}{V1_FUNC_SUFFIX}", orig_fn.name);
    if !existing_names.insert(v1_name.clone()) {
        let orig_mut = module
            .defined_func_mut(orig_fid)
            .expect("candidate function exists");
        rewrite_entry_with_dispatch(orig_mut, v3_fid, v2_fid, state_id, probe_fid, is_win_os);
        orig_mut.recompute_cfg();
        return;
    }

    // 1. Move the original baseline SSE2 body + lazy probe/tier-2 dispatch into `.__wz_v1`.
    let v1_fid = FuncId::from_usize(module.func_index.len());
    let mut v1_fn = orig_fn.clone();
    v1_fn.id = v1_fid;
    v1_fn.name = v1_name;
    v1_fn.meta.linkage = Linkage::Internal;
    v1_fn.meta.visibility = Visibility::Hidden;
    v1_fn.meta.address_significant = false;
    v1_fn.meta.no_inline = true;
    v1_fn.meta.inline_hint = false;
    v1_fn.meta.always_inline = false;
    v1_fn.meta.pin_identity = false;
    for cd in &mut v1_fn.aux_calls {
        if cd.target == CallTarget::Direct(orig_fid) {
            cd.target = CallTarget::Direct(v1_fid);
        }
    }
    rewrite_entry_with_dispatch(&mut v1_fn, v3_fid, v2_fid, state_id, probe_fid, is_win_os);
    v1_fn.recompute_cfg();
    let fn_idx = module.functions.len() as u32;
    module.functions.push(v1_fn);
    module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

    // 2. Replace `orig_fid` with a 3-block frameless fast-path dispatcher (no calls, no EH,
    //    no SSE2 body registers).
    let mut thunk = Function::new(
        orig_fid,
        orig_fn.name.clone(),
        orig_fn.sig.clone(),
        orig_fn.meta.clone(),
    );
    thunk.param_deref = orig_fn.param_deref.clone();
    for (p_idx, &old_p) in orig_fn.params.iter().enumerate() {
        if let Some(old_meta) = orig_fn.value_meta(old_p)
            && let Some(&new_p) = thunk.params.get(p_idx)
        {
            thunk.values[new_p.index()].flags = old_meta.flags;
        }
    }

    let bb0 = thunk.create_block();
    let bb_v3 = thunk.create_block();
    let bb_slow = thunk.create_block();
    thunk.blocks[bb_slow.index()].cold = true;

    let p_state = emit_val(
        &mut thunk,
        bb0,
        Opcode::AddrOfGlobal,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[state_id.raw()],
        0,
    );
    let state = emit_val(
        &mut thunk,
        bb0,
        Opcode::AtomicLoad,
        InstFlags::NONE,
        TypeId::I32,
        ValueFlags::NONE,
        &[p_state.raw(), 4],
        AtomicOrder::Relaxed as u16,
    );
    let c3 = emit_const_int(&mut thunk, bb0, TypeId::I32, 3);
    let is_v3 = emit_val(
        &mut thunk,
        bb0,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[state.raw(), c3.raw()],
        ICmpPred::Eq as u16,
    );
    emit_void(
        &mut thunk,
        bb0,
        Opcode::Branch,
        InstFlags::NONE,
        &[is_v3.raw(), bb_v3.raw(), bb_slow.raw()],
        0,
    );
    thunk.branch_weights.push((bb0, 1000, 1));

    emit_dispatch_call(&mut thunk, bb_v3, v3_fid, is_win_os);
    emit_dispatch_call(&mut thunk, bb_slow, v1_fid, is_win_os);
    thunk.recompute_cfg();

    *module
        .defined_func_mut(orig_fid)
        .expect("candidate function exists") = thunk;
}

pub(crate) fn rewrite_entry_with_dispatch(
    func: &mut Function,
    v3_fid: FuncId,
    v2_fid: Option<FuncId>,
    state_id: DataId,
    probe_fid: FuncId,
    target_os_windows: bool,
) {
    let bb0 = BlockId::from_usize(0);
    let orig_entry = func.create_block();
    let bb_chk_zero = func.create_block();
    let bb_probe = func.create_block();
    let bb_call_v3 = func.create_block();
    let v2_blocks = v2_fid.map(|fid| {
        let bb_chk_v2 = func.create_block();
        let bb_probe_chk_v2 = func.create_block();
        let bb_call_v2 = func.create_block();
        func.blocks[bb_probe_chk_v2.index()].cold = true;
        (fid, bb_chk_v2, bb_probe_chk_v2, bb_call_v2)
    });

    // Move original `bb0` instructions cleanly into `orig_entry`.
    let first = func.blocks[0].first_inst;
    let last = func.blocks[0].last_inst;
    func.blocks[orig_entry.index()].first_inst = first;
    func.blocks[orig_entry.index()].last_inst = last;
    func.blocks[orig_entry.index()].cold = func.blocks[0].cold;
    func.blocks[orig_entry.index()].region = func.blocks[0].region;
    func.blocks[0].first_inst = InstId::INVALID;
    func.blocks[0].last_inst = InstId::INVALID;
    func.blocks[0].cold = false;
    func.blocks[0].region = RegionId::INVALID;
    func.blocks[bb_probe.index()].cold = true;
    for entry in &mut func.branch_weights {
        if entry.0 == bb0 {
            entry.0 = orig_entry;
        }
    }

    let mut cur = first;
    while cur.is_valid() {
        func.inst_links[cur.index()].block = orig_entry;
        cur = func.inst_links[cur.index()].next;
    }

    // Redirect any Phi incoming from `bb0` to `orig_entry`.
    let bb0_raw = bb0.raw();
    let orig_raw = orig_entry.raw();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == bb0 {
            continue;
        }
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for pid in phis {
            let inst = func.insts[pid.index()];
            let (start, len) = operand_pool_span(func, &inst);
            let mut i = 0;
            while i + 1 < len {
                if func.operand_pool[start + i] == bb0_raw {
                    func.operand_pool[start + i] = orig_raw;
                }
                i += 2;
            }
        }
    }

    // `bb0`: fast-path `if atomic_load(Relaxed, state) == 3 { call v3 } else { chk_v2 / chk_zero }`.
    let p_state = emit_val(
        func,
        bb0,
        Opcode::AddrOfGlobal,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[state_id.raw()],
        0,
    );
    let state = emit_val(
        func,
        bb0,
        Opcode::AtomicLoad,
        InstFlags::NONE,
        TypeId::I32,
        ValueFlags::NONE,
        &[p_state.raw(), 4],
        AtomicOrder::Relaxed as u16,
    );
    let c0 = emit_const_int(func, bb0, TypeId::I32, 0);
    let c2 = emit_const_int(func, bb0, TypeId::I32, 2);
    let c3 = emit_const_int(func, bb0, TypeId::I32, 3);
    let is_v3 = emit_val(
        func,
        bb0,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[state.raw(), c3.raw()],
        ICmpPred::Eq as u16,
    );
    let after_v3 = v2_blocks.map_or(bb_chk_zero, |(_, bb_chk_v2, _, _)| bb_chk_v2);
    emit_void(
        func,
        bb0,
        Opcode::Branch,
        InstFlags::NONE,
        &[is_v3.raw(), bb_call_v3.raw(), after_v3.raw()],
        0,
    );

    if let Some((_, bb_chk_v2, _, bb_call_v2)) = v2_blocks {
        // `bb_chk_v2`: `if state == 2 { call v2 } else { bb_chk_zero }`.
        let is_v2 = emit_val(
            func,
            bb_chk_v2,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[state.raw(), c2.raw()],
            ICmpPred::Eq as u16,
        );
        emit_void(
            func,
            bb_chk_v2,
            Opcode::Branch,
            InstFlags::NONE,
            &[is_v2.raw(), bb_call_v2.raw(), bb_chk_zero.raw()],
            0,
        );
    }

    // `bb_chk_zero`: `if state == 0 { bb_probe } else { orig_entry }`.
    let is_zero = emit_val(
        func,
        bb_chk_zero,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[state.raw(), c0.raw()],
        ICmpPred::Eq as u16,
    );
    emit_void(
        func,
        bb_chk_zero,
        Opcode::Branch,
        InstFlags::NONE,
        &[is_zero.raw(), bb_probe.raw(), orig_entry.raw()],
        0,
    );

    // `bb_probe` (cold): run 3-tier CPUID+OSXSAVE+XGETBV once, cache result, then dispatch.
    let probe_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(probe_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let ok = emit_val(
        func,
        bb_probe,
        Opcode::Call,
        InstFlags::NONE,
        TypeId::I32,
        ValueFlags::NONE,
        &[],
        probe_aux,
    );
    emit_void(
        func,
        bb_probe,
        Opcode::AtomicStore,
        InstFlags::NONE,
        &[p_state.raw(), ok.raw(), 4],
        AtomicOrder::Relaxed as u16,
    );
    let ok_v3 = emit_val(
        func,
        bb_probe,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[ok.raw(), c3.raw()],
        ICmpPred::Eq as u16,
    );
    let probe_after_v3 = v2_blocks.map_or(orig_entry, |(_, _, bb_probe_chk_v2, _)| bb_probe_chk_v2);
    emit_void(
        func,
        bb_probe,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok_v3.raw(), bb_call_v3.raw(), probe_after_v3.raw()],
        0,
    );

    if let Some((v2_fid, _, bb_probe_chk_v2, bb_call_v2)) = v2_blocks {
        let ok_v2 = emit_val(
            func,
            bb_probe_chk_v2,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[ok.raw(), c2.raw()],
            ICmpPred::Eq as u16,
        );
        emit_void(
            func,
            bb_probe_chk_v2,
            Opcode::Branch,
            InstFlags::NONE,
            &[ok_v2.raw(), bb_call_v2.raw(), orig_entry.raw()],
            0,
        );
        emit_dispatch_call(func, bb_call_v2, v2_fid, target_os_windows);
    }

    // `bb_call_v3`: invoke specialized `x86-64-v3` clone (tail-call jump when eligible).
    emit_dispatch_call(func, bb_call_v3, v3_fid, target_os_windows);
}

fn emit_const_int(func: &mut Function, bb: BlockId, ty: TypeId, raw_bits: u128) -> ValueId {
    let masked = match ty.int_bits() {
        Some(128) => raw_bits,
        Some(w) => raw_bits & ((1u128 << w) - 1),
        None => raw_bits,
    };
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(masked));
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

#[allow(clippy::too_many_arguments)]
fn emit_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    vflags: ValueFlags,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, vflags);
    let (ops_start, ops_len) = func.push_operands(words);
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

fn emit_void(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    words: &[u32],
    aux: u16,
) {
    let (ops_start, ops_len) = func.push_operands(words);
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

#[inline]
fn const_u128(func: &Function, v: ValueId) -> Option<u128> {
    const_int_of(func, v).map(|(c, _)| c)
}

fn compute_known_low_zeros(func: &Function) -> Vec<u32> {
    let nvals = func.values.len();
    let mut zeros = vec![0u32; nvals];
    // Greatest-fixed-point initialization: pure integer values & phis start at TOP (`bits`),
    // while params, loads, calls, and unknown ops start at BOTTOM (`0`).
    for (vi, meta) in func.values.iter().enumerate() {
        if !meta.flags.contains(ValueFlags::IS_PARAM) && meta.def != u32::MAX {
            let inst = func.insts[meta.def as usize];
            if matches!(
                inst.op,
                Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::Shl
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Phi
            ) {
                zeros[vi] = meta.ty.int_bits().unwrap_or(0) as u32;
            }
        }
    }
    for _ in 0..8 {
        let mut changed = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() {
                    continue;
                }
                let Some(bits) = func.value_type(inst.result).and_then(TypeId::int_bits) else {
                    continue;
                };
                let bits = bits as u32;
                let ops = func.inst_raw_operands(&inst);
                let new_z = match inst.op {
                    Opcode::ConstInt => {
                        let c = const_u128(func, inst.result).unwrap_or(1);
                        if c == 0 {
                            bits
                        } else {
                            c.trailing_zeros().min(bits)
                        }
                    }
                    Opcode::ConstZero => bits,
                    Opcode::Shl if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        if let Some(sh) = const_u128(func, b) {
                            zeros[a.index()].saturating_add(sh as u32).min(bits)
                        } else {
                            zeros[a.index()].min(bits)
                        }
                    }
                    Opcode::Mul if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        zeros[a.index()]
                            .saturating_add(zeros[b.index()])
                            .min(bits)
                    }
                    Opcode::And if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        zeros[a.index()].max(zeros[b.index()]).min(bits)
                    }
                    Opcode::Add | Opcode::Sub | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        zeros[a.index()].min(zeros[b.index()]).min(bits)
                    }
                    Opcode::ZExt | Opcode::SExt if !ops.is_empty() => {
                        zeros[ValueId::new(ops[0]).index()].min(bits)
                    }
                    Opcode::Phi => {
                        let mut acc = bits;
                        func.for_each_phi_incoming(&inst, |_, v| {
                            acc = acc.min(zeros[v.index()]);
                        });
                        acc
                    }
                    _ => 0,
                };
                if new_z != zeros[inst.result.index()] {
                    zeros[inst.result.index()] = new_z;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    zeros
}

fn replace_all_value_uses(func: &mut Function, old_v: ValueId, new_v: ValueId) {
    for bi in 0..func.blocks.len() {
        let iids: Vec<InstId> = func.block_insts(BlockId::from_usize(bi)).collect();
        for iid in iids {
            replace_use_in_inst(func, iid, old_v, new_v);
        }
    }
}

fn remove_phi_incoming_for_pred(func: &mut Function, bb: BlockId, dead_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let dead_raw = dead_pred.raw();
    for pid in phis {
        let inst = func.insts[pid.index()];
        let (start, len) = operand_pool_span(func, &inst);
        let mut words = Vec::with_capacity(len);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] != dead_raw {
                words.push(func.operand_pool[start + i]);
                words.push(func.operand_pool[start + i + 1]);
            }
            i += 2;
        }
        if words.len() != len {
            let (ns, nl) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = ns;
            func.insts[pid.index()].ops_len = nl;
        }
    }
}

/// Eliminates provably dead post-AVX2 remainder/tail checks in specialized `x86-64-v3` clones
/// when the loop trip count is statically known to be a multiple of the vector step.
fn prune_dead_avx2_tails(func: &mut Function) -> bool {
    let low_zeros = compute_known_low_zeros(func);
    let mut changed = false;

    // Step 1: Simplify `x & !(K-1) -> x` and `x & (K-1) -> 0` when `low_zeros[x] >= log2(K)`.
    let mut rewrites: Vec<(ValueId, Option<ValueId>, TypeId, BlockId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::And || !inst.result.is_valid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            let Some(bits) = ty.int_bits() else {
                continue;
            };
            let ty_mask: u128 = if bits == 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (x, c) = if let Some(cv) = const_u128(func, b) {
                (a, cv & ty_mask)
            } else if let Some(cv) = const_u128(func, a) {
                (b, cv & ty_mask)
            } else {
                continue;
            };
            let lz = low_zeros[x.index()];
            if lz == 0 {
                continue;
            }
            // Check `c == (1 << k) - 1` with `k <= lz` -> result is always 0.
            let c_plus_1 = c.wrapping_add(1);
            if c != 0 && c_plus_1.is_power_of_two() && c_plus_1.trailing_zeros() <= lz {
                rewrites.push((inst.result, None, ty, bb));
                continue;
            }
            // Check `c == (!((1 << k) - 1)) & ty_mask` with `k <= lz` -> result is `x`.
            let inv = (!c) & ty_mask;
            let inv_plus_1 = inv.wrapping_add(1);
            if inv != 0 && inv_plus_1.is_power_of_two() && inv_plus_1.trailing_zeros() <= lz {
                rewrites.push((inst.result, Some(x), ty, bb));
            }
        }
    }
    for (old_v, repl, ty, _bb) in rewrites {
        let target_v = match repl {
            Some(v) => v,
            None => {
                // Insert a fresh `ConstInt(0)` at the start of entry block (before terminator).
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(0));
                let inst_id = InstId::from_usize(func.insts.len());
                let z = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
                let first = func.blocks[0].first_inst;
                let cinst = Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: z,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                };
                if first.is_valid() {
                    func.insert_inst_before(first, cinst);
                } else {
                    func.append_inst(BlockId::from_usize(0), cinst);
                }
                z
            }
        };
        replace_all_value_uses(func, old_v, target_v);
        changed = true;
    }

    // Step 2: Fold provably-dead post-AVX2 tail-check branches `Branch(ICmp(Ult|Slt|Ne, phi, end), tail, exit)`
    // when both incoming edges of `phi` are guaranteed equal to `end` (one from a `< K` bypass of a
    // `K`-aligned remainder, and the other from a vector loop whose bound `vec_end` simplifies to `end`).
    let low_zeros = if changed {
        compute_known_low_zeros(func)
    } else {
        low_zeros
    };
    let mut dead_tail_folds: Vec<(BlockId, BlockId, BlockId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        let cond = ValueId::new(tops[0]);
        let tail_bb = BlockId::new(tops[1]);
        let exit_bb = BlockId::new(tops[2]);
        let cmeta = &func.values[cond.index()];
        if cmeta.def == u32::MAX {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(cinst.aux) else {
            continue;
        };
        if !matches!(pred, ICmpPred::Ult | ICmpPred::Slt | ICmpPred::Ne) {
            continue;
        }
        let cops = func.inst_raw_operands(&cinst);
        let lhs = ValueId::new(cops[0]);
        let end_idx = ValueId::new(cops[1]);
        let lmeta = &func.values[lhs.index()];
        if lmeta.def == u32::MAX || func.inst_links[lmeta.def as usize].block != bb {
            continue;
        }
        let phi_inst = func.insts[lmeta.def as usize];
        if phi_inst.op != Opcode::Phi {
            continue;
        }
        let mut incs: Vec<(BlockId, ValueId)> = Vec::new();
        func.for_each_phi_incoming(&phi_inst, |p, v| incs.push((p, v)));
        if incs.len() != 2 {
            continue;
        }
        let all_equal_end = incs.iter().all(|&(pred_bb, in_v)| {
            edge_guarantees_eq_end(func, &low_zeros, pred_bb, bb, in_v, end_idx)
        });
        if all_equal_end {
            dead_tail_folds.push((bb, tail_bb, exit_bb));
        }
    }

    for (bb, dead_tail, exit_bb) in dead_tail_folds {
        let term_id = func.blocks[bb.index()].last_inst;
        let (ns, nl) = func.push_operands(&[exit_bb.raw()]);
        func.insts[term_id.index()].op = Opcode::Jump;
        func.insts[term_id.index()].ops_start = ns;
        func.insts[term_id.index()].ops_len = nl;
        func.insts[term_id.index()].aux = 0;
        remove_phi_incoming_for_pred(func, dead_tail, bb);
        changed = true;
    }

    changed
}

/// Returns `true` if taking the CFG edge `pred_bb -> dst_bb` guarantees `in_v == end_idx`.
fn edge_guarantees_eq_end(
    func: &Function,
    low_zeros: &[u32],
    pred_bb: BlockId,
    dst_bb: BlockId,
    in_v: ValueId,
    end_idx: ValueId,
) -> bool {
    if in_v == end_idx {
        return true;
    }
    let term_id = func.blocks[pred_bb.index()].last_inst;
    if !term_id.is_valid() {
        return false;
    }
    let term = func.insts[term_id.index()];
    // Case A: `pred_bb` is a 1-hop trampoline (`Jump(dst_bb)`) from a vector loop whose false
    // exit guarantees `in_v == vec_end == end_idx`.
    if term.op == Opcode::Jump {
        // Find unique predecessor of `pred_bb`.
        let mut sole_pred = None;
        for bi in 0..func.blocks.len() {
            let b = BlockId::from_usize(bi);
            let tid = func.blocks[bi].last_inst;
            if !tid.is_valid() {
                continue;
            }
            let t = func.insts[tid.index()];
            let tops = func.inst_raw_operands(&t);
            let reaches = match t.op {
                Opcode::Jump => tops.first().copied() == Some(pred_bb.raw()),
                Opcode::Branch => {
                    tops.get(1).copied() == Some(pred_bb.raw())
                        || tops.get(2).copied() == Some(pred_bb.raw())
                }
                _ => false,
            };
            if reaches {
                if sole_pred.is_some() {
                    return false;
                }
                sole_pred = Some(b);
            }
        }
        if let Some(p) = sole_pred {
            return edge_guarantees_eq_end(func, low_zeros, p, pred_bb, in_v, end_idx);
        }
        return false;
    }
    if term.op != Opcode::Branch {
        return false;
    }
    let tops = func.inst_raw_operands(&term);
    let cond = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    // Must be taking the FALSE branch (`!(cond)`).
    if f_bb != dst_bb || t_bb == dst_bb {
        return false;
    }
    let cmeta = &func.values[cond.index()];
    if cmeta.def == u32::MAX {
        return false;
    }
    let cinst = func.insts[cmeta.def as usize];

    // Case B: Vector loop exit `Branch(ICmp(Ult, in_v, vec_end), vec_loop, dst_bb)` where
    // `vec_end == end_idx` (or `init + (end_idx - init)`) and both `in_v` and `vec_end` are
    // aligned to the loop step `K` (`in_v` steps by `K`, so exiting `!(in_v < end_idx)` implies `in_v == end_idx`).
    if cinst.op == Opcode::ICmp && ICmpPred::from_u16(cinst.aux) == Some(ICmpPred::Ult) {
        let cops = func.inst_raw_operands(&cinst);
        let clhs = ValueId::new(cops[0]);
        let crhs = ValueId::new(cops[1]);
        if clhs == in_v && expr_equals_end(func, crhs, end_idx) {
            // Verify `in_v` is `Add(prev, K)` with `K` a power of 2 dividing `end_idx - start`.
            let im = &func.values[in_v.index()];
            if im.def != u32::MAX {
                let ii = func.insts[im.def as usize];
                if ii.op == Opcode::Add {
                    let iops = func.inst_raw_operands(&ii);
                    if let Some(step) = const_u128(func, ValueId::new(iops[1]))
                        && step.is_power_of_two()
                        && low_zeros[end_idx.index()] >= step.trailing_zeros()
                        && low_zeros[in_v.index()] >= step.trailing_zeros()
                    {
                        return true;
                    }
                }
            }
        }
    }

    // Case C: `vec_entry` bypass `Branch(Uge(rem, K), ...)` or
    // `Branch(And(Ult|Slt(in_v, end_idx), Uge(rem, K)), vec_pre, dst_bb)`
    // where `rem = Sub(end_idx, in_v)` (or `rem == end_idx` when `in_v == 0`) has
    // `low_zeros[rem] >= log2(K)`.
    // On the false branch: either `in_v >= end_idx` (0 elements -> tail `in_v < end_idx` is false)
    // or `rem < K` with `K | rem` -> `rem == 0` -> `in_v == end_idx`!
    let is_aligned_rem_ge_k = |vi: Inst| -> bool {
        if vi.op != Opcode::ICmp || ICmpPred::from_u16(vi.aux) != Some(ICmpPred::Uge) {
            return false;
        }
        let vops = func.inst_raw_operands(&vi);
        let rem_v = ValueId::new(vops[0]);
        let Some(k) = const_u128(func, ValueId::new(vops[1])) else {
            return false;
        };
        if !k.is_power_of_two() || low_zeros[rem_v.index()] < k.trailing_zeros() {
            return false;
        }
        if rem_v == end_idx && const_u128(func, in_v) == Some(0) {
            return true;
        }
        let rm = &func.values[rem_v.index()];
        if rm.def != u32::MAX {
            let ri = func.insts[rm.def as usize];
            if ri.op == Opcode::Sub {
                let rops = func.inst_raw_operands(&ri);
                return ValueId::new(rops[0]) == end_idx && ValueId::new(rops[1]) == in_v;
            }
        }
        false
    };
    if is_aligned_rem_ge_k(cinst) {
        return true;
    }
    if cinst.op == Opcode::And {
        let aops = func.inst_raw_operands(&cinst);
        let (x, y) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
        let mut saw_lt = false;
        let mut saw_ge_k = false;
        for v in [x, y] {
            let vm = &func.values[v.index()];
            if vm.def == u32::MAX {
                continue;
            }
            let vi = func.insts[vm.def as usize];
            if is_aligned_rem_ge_k(vi) {
                saw_ge_k = true;
                continue;
            }
            if vi.op == Opcode::ICmp {
                let vops = func.inst_raw_operands(&vi);
                if matches!(ICmpPred::from_u16(vi.aux), Some(ICmpPred::Ult | ICmpPred::Slt))
                    && ValueId::new(vops[0]) == in_v
                    && ValueId::new(vops[1]) == end_idx
                {
                    saw_lt = true;
                }
            }
        }
        if saw_lt && saw_ge_k {
            return true;
        }
    }

    false
}

/// Checks if `v` equals `end_idx` directly or via `Add(init, Sub(end_idx, init))`.
fn expr_equals_end(func: &Function, v: ValueId, end_idx: ValueId) -> bool {
    if v == end_idx {
        return true;
    }
    let m = &func.values[v.index()];
    if m.flags.contains(ValueFlags::IS_PARAM) || m.def == u32::MAX {
        return false;
    }
    let inst = func.insts[m.def as usize];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    for (init, diff) in [(a, b), (b, a)] {
        if const_u128(func, init) == Some(0) && diff == end_idx {
            return true;
        }
        let dm = &func.values[diff.index()];
        if !dm.flags.contains(ValueFlags::IS_PARAM) && dm.def != u32::MAX {
            let di = func.insts[dm.def as usize];
            if di.op == Opcode::Sub {
                let dops = func.inst_raw_operands(&di);
                if ValueId::new(dops[0]) == end_idx && ValueId::new(dops[1]) == init {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
#[path = "multiversion_tests.rs"]
mod tests;
