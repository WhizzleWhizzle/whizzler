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
use wz_target::{Arch, CallingConv, CpuFeatures, X86_64Features};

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
use crate::passes::util::operand_pool_span;
use crate::pipeline::{
    AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig,
    PreservedAnalyses, TargetCostModel,
};

/// Module-local relaxed atomic cache (`0 = uninit`, `1 = SSE2`, `2 = SSSE3+SSE4.1`, `3 = x86-64-v3`).
pub const V3_STATE_NAME: &str = "__wz_x86_64_v3_state";
/// Module-local internal probe function intercepted by `wz-x86_64::compile_module`.
pub const V3_PROBE_NAME: &str = "__wz_x86_64_v3_probe";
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
                || can_vectorize_scan_unroll(f, Some(module), &v3_cfg, &mut fc);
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
            if p1 == PreservedAnalyses::ALL
                && p2 == PreservedAnalyses::ALL
                && p3 == PreservedAnalyses::ALL
            {
                continue;
            }
            v3_fn.name = v3_name;
            let p4 = LicmPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p4);
            let p5 = GvnPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p5);
            let p6 = CfgSimplifyPass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p6);
            let p7 = DseAdcePass.run(&mut v3_fn, None, &v3_cfg, &mut v3_cache)?;
            v3_cache.invalidate(p7);
            v3_fn.recompute_cfg();

            let state_id = *state_data_id.get_or_insert_with(|| ensure_v3_state_data(module));
            let p_fid = *probe_fid.get_or_insert_with(|| ensure_v3_probe_func(module));

            let v3_fid = FuncId::from_usize(module.func_index.len());
            v3_fn.id = v3_fid;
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
                existing_names.insert(v2_fn.name.clone());
                let idx = module.functions.len() as u32;
                module.functions.push(v2_fn);
                module.func_index.push(wz_ir::FuncEntry::Defined(idx));
                Some(fid)
            } else {
                None
            };

            let orig_mut = module
                .defined_func_mut(orig_fid)
                .expect("candidate function exists");
            rewrite_entry_with_dispatch(orig_mut, v3_fid, v2_fid, state_id, p_fid);
            orig_mut.recompute_cfg();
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
            existing_names.insert(v3_fn.name.clone());
            let fn_idx = module.functions.len() as u32;
            module.functions.push(v3_fn);
            module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

            let orig_mut = module
                .defined_func_mut(orig_fid)
                .expect("candidate function exists");
            rewrite_entry_with_dispatch(orig_mut, v3_fid, None, state_id, p_fid);
            orig_mut.recompute_cfg();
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

fn is_multiversion_candidate(f: &Function) -> bool {
    if f.name == V3_PROBE_NAME
        || f.name.ends_with(V3_FUNC_SUFFIX)
        || f.name.ends_with(V2_FUNC_SUFFIX)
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
                    | Opcode::InlineAsm
            ) {
                return false;
            }
        }
    }
    true
}

fn ensure_v3_state_data(module: &mut Module) -> DataId {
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

fn ensure_v3_probe_func(module: &mut Module) -> FuncId {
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

fn can_use_tail_call(func: &Function) -> bool {
    if func.sig.returns.len() > 1 {
        return false;
    }
    let max_reg_params = match func.meta.calling_conv {
        CallingConv::SysV64 => 6,
        _ => 4,
    };
    if func.sig.params.len() > max_reg_params {
        return false;
    }
    func.sig.params.iter().all(|&ty| {
        matches!(
            ty,
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR
        )
    })
}

fn emit_dispatch_call(func: &mut Function, bb: BlockId, target_fid: FuncId) {
    let param_words: Vec<u32> = func.params.iter().map(|v| v.raw()).collect();
    let call_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(target_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    if can_use_tail_call(func) {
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

fn rewrite_entry_with_dispatch(
    func: &mut Function,
    v3_fid: FuncId,
    v2_fid: Option<FuncId>,
    state_id: DataId,
    probe_fid: FuncId,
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
        emit_dispatch_call(func, bb_call_v2, v2_fid);
    }

    // `bb_call_v3`: invoke specialized `x86-64-v3` clone (tail-call jump when eligible).
    emit_dispatch_call(func, bb_call_v3, v3_fid);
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

#[cfg(test)]
mod tests {
    use wz_ir::{
        DataSection, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, LaneType,
        Module, ModuleBuilder, Opcode, TargetSpec, TypeId, VecWidth, verify_module,
    };
    use wz_target::{CallingConv, CpuFeatures, OptLevel, X86_64Features};

    use super::*;
    use crate::pipeline::{AnalysisCache, FunctionAnalysisCache, OptPipelineConfig};

    fn x86_portable_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn func_has_inst(
        m: &Module,
        fn_name: &str,
        pred: impl Fn(&Function, &Inst) -> bool,
    ) -> bool {
        let f = m
            .functions
            .iter()
            .find(|f| f.name == fn_name)
            .unwrap_or_else(|| panic!("missing function {fn_name}"));
        f.insts.iter().any(|inst| pred(f, inst))
    }

    fn run_mv_then_simd(m: &mut Module, cfg: &OptPipelineConfig) -> PreservedAnalyses {
        let mut analyses = AnalysisCache::new();
        let mv_pres = MultiversionX86SimdLoopsPass
            .run(m, cfg, &mut analyses, None)
            .unwrap();
        let n_funcs = m.functions.len();
        for idx in 0..n_funcs {
            let mut fc = FunctionAnalysisCache::new();
            let mut f = m.functions[idx].clone();
            SimdLoopVecPass
                .run(&mut f, Some(m), cfg, &mut fc)
                .unwrap();
            m.functions[idx] = f;
        }
        mv_pres
    }

    #[test]
    fn multiversion_simd_loops_clones_wide_reduce_to_v3_and_keeps_sse2_fallback() {
        let target = x86_portable_target();
        let vs: Vec<i16> = (0..128).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let ws: Vec<i16> = (0..128).map(|i| ((i * 19) % 240) as i16 - 120).collect();

        let mut mb = ModuleBuilder::new(target);
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&ws));
        let k = mb.declare_function(
            "screlu_eval",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let wp = fb.param(1);
            let len = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let s0 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let pw = fb.ptr_offset(wp, off);
            let wv = fb.load(pw, TypeId::I16, 2);
            let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
            let t_hi = fb.select(c_hi, vv, hi);
            let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
            let x = fb.select(c_lo, lo, t_hi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, 128);
            let r = fb.call(k, &[pv, pw, cn], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        let expected = wz_ir::Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let pres = run_mv_then_simd(&mut m, &cfg);
        assert_ne!(pres, PreservedAnalyses::ALL);
        verify_module(&m).expect("verify_module clean");

        // Shared CPUID state + probe created, `.__wz_v3` clone created, NO `.__wz_v2` clone!
        assert!(m.data_objects.iter().any(|d| d.name == V3_STATE_NAME));
        assert!(m.functions.iter().any(|f| f.name == V3_PROBE_NAME));
        assert!(m.functions.iter().any(|f| f.name == "screlu_eval.__wz_v3"));
        assert!(!m.functions.iter().any(|f| f.name == "screlu_eval.__wz_v2"));

        // `.__wz_v3` clone has AVX2 `V256(I32)` `VecSDot` and `x86_64_v3` features.
        let v3_fn = m
            .functions
            .iter()
            .find(|f| f.name == "screlu_eval.__wz_v3")
            .unwrap();
        assert!(matches!(
            v3_fn.meta.target_features,
            CpuFeatures::X86_64(f) if f.supports_avx2()
        ));
        assert!(func_has_inst(&m, "screlu_eval.__wz_v3", |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
        }));

        // Original entry function has SSE2 `V128(I32)` `VecSDot` fallback (and no `V256`).
        assert!(func_has_inst(&m, "screlu_eval", |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
        }));
        assert!(!func_has_inst(&m, "screlu_eval", |f, inst| {
            inst.result.is_valid()
                && f.value_type(inst.result)
                    .and_then(|t| t.vec_info())
                    .is_some_and(|(w, _, _)| w == VecWidth::V256)
        }));

        // Interpreter executes baseline fallback path (`probe -> 1`) bit-exact!
        let got_sse2 = wz_ir::Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;
        assert_eq!(got_sse2, expected);

        // Also execute via the `x86-64-v3` dispatch path by seeding `__wz_x86_64_v3_state = 3`!
        let mut m_v3 = m.clone();
        let state_obj = m_v3
            .data_objects
            .iter_mut()
            .find(|d| d.name == V3_STATE_NAME)
            .unwrap();
        state_obj.bytes = 3u32.to_le_bytes().to_vec();
        let got_v3 = wz_ir::Interpreter::new(&m_v3, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;
        assert_eq!(got_v3, expected);
    }

    #[test]
    fn multiversion_simd_loops_clones_elem_map_and_skips_static_avx2() {
        let target = x86_portable_target();
        let a: Vec<i16> = (0..96).map(|i| (i * 5 - 100) as i16).collect();
        let b: Vec<i16> = (0..96).map(|i| (i * 3 + 7) as i16).collect();
        let dst = vec![0i16; 96];

        let mut mb = ModuleBuilder::new(target);
        let d_dst = mb.add_data("dst", 2, DataSection::Data, i16_bytes(&dst));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&b));
        let k = mb.declare_function(
            "vec_add",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dp = fb.param(0);
            let ap = fb.param(1);
            let bp = fb.param(2);
            let len = fb.param(3);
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
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pa = fb.ptr_offset(ap, off);
            let va = fb.load(pa, TypeId::I16, 2);
            let pb = fb.ptr_offset(bp, off);
            let vb = fb.load(pb, TypeId::I16, 2);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, va, vb);
            let pd = fb.ptr_offset(dp, off);
            fb.store(pd, s, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I16], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pd = fb.addr_of_data(d_dst);
            let pa = fb.addr_of_data(d_a);
            let pb = fb.addr_of_data(d_b);
            let cn = fb.const_int(TypeId::I64, 96);
            let _ = fb.call(k, &[pd, pa, pb, cn], TypeId::VOID, None, None);
            let c95 = fb.const_int(TypeId::I64, 95 * 2);
            let p95 = fb.ptr_offset(pd, c95);
            let last = fb.load(p95, TypeId::I16, 2);
            fb.ret(&[last]);
            fb.finish();
        }
        let orig_m = mb.finish();

        // 1. Portable baseline x86-64: clones `vec_add.__wz_v3` (V256) + keeps `vec_add` (V128).
        let mut m = orig_m.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let pres = run_mv_then_simd(&mut m, &cfg);
        assert_ne!(pres, PreservedAnalyses::ALL);
        verify_module(&m).expect("verify_module clean");
        assert!(func_has_inst(&m, "vec_add.__wz_v3", |f, inst| {
            inst.op == Opcode::Add
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
        }));
        assert!(func_has_inst(&m, "vec_add", |f, inst| {
            inst.op == Opcode::Add
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I16))
        }));
        let res = wz_ir::Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;
        assert_eq!(
            res,
            InterpStatus::Returned(vec![InterpValue::int(
                a[95].wrapping_add(b[95]) as u16 as u128,
                16
            )])
        );

        // 2. Static AVX2 target: `MultiversionX86SimdLoopsPass` must be a complete no-op.
        let mut avx2_target = target;
        avx2_target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let mut m_static = orig_m;
        m_static.target = avx2_target;
        let cfg_static = OptPipelineConfig::for_level(OptLevel::Aggressive, avx2_target);
        let mut analyses = AnalysisCache::new();
        let p_static = MultiversionX86SimdLoopsPass
            .run(&mut m_static, &cfg_static, &mut analyses, None)
            .unwrap();
        assert_eq!(p_static, PreservedAnalyses::ALL);
        assert!(!m_static.functions.iter().any(|f| f.name.ends_with(V3_FUNC_SUFFIX)));
    }

    #[test]
    fn multiversion_simd_loops_upgrades_preexisting_v3_clone_without_double_cloning() {
        let target = x86_portable_target();
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "mixed.__wz_v3",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dp = fb.param(0);
            let sp = fb.param(1);
            let len = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c7 = fb.const_int(TypeId::I16, 7);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let ps = fb.ptr_offset(sp, off);
            let v = fb.load(ps, TypeId::I16, 2);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, v, c7);
            let pd = fb.ptr_offset(dp, off);
            fb.store(pd, r, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.functions[0].meta.target_features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = AnalysisCache::new();
        let pres = MultiversionX86SimdLoopsPass
            .run(&mut m, &cfg, &mut analyses, None)
            .unwrap();
        assert_ne!(pres, PreservedAnalyses::ALL);
        verify_module(&m).expect("verify_module clean");
        assert_eq!(m.functions.len(), 1, "must upgrade in-place without double-cloning");
        assert!(func_has_inst(&m, "mixed.__wz_v3", |f, inst| {
            inst.op == Opcode::Add
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
        }));
    }

    #[test]
    fn multiversion_simd_loops_supports_two_return_scalar_pairs_with_few_and_many_params() {
        let target = x86_portable_target();
        let vs: Vec<i16> = (0..128).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let w0s: Vec<i16> = (0..128).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let w1s: Vec<i16> = (0..128).map(|i| ((i * 23) % 240) as i16 - 110).collect();

        // Test both <= 6 params (4 params) and > 6 params (7 params: extra biases b0, b1, scale).
        for &(extra_params, fn_name) in &[(false, "eval_pair_4p"), (true, "eval_pair_7p")] {
            let mut mb = ModuleBuilder::new(target);
            let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0s));
            let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1s));
            let params = if extra_params {
                vec![
                    TypeId::PTR,
                    TypeId::PTR,
                    TypeId::PTR,
                    TypeId::I64,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                ]
            } else {
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64]
            };
            let k = mb.declare_function(
                fn_name,
                params,
                vec![TypeId::I32, TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let vp = fb.param(0);
                let w0p = fb.param(1);
                let w1p = fb.param(2);
                let len = fb.param(3);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let s0 = fb.const_int(TypeId::I32, 0);
                let lo = fb.const_int(TypeId::I16, 0);
                let hi = fb.const_int(TypeId::I16, 255);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (a0_id, a0) = fb.phi(TypeId::I32, &[(ph, s0)]);
                let (a1_id, a1) = fb.phi(TypeId::I32, &[(ph, s0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, body, exit);
                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let pv = fb.ptr_offset(vp, off);
                let vv = fb.load(pv, TypeId::I16, 2);
                let pw0 = fb.ptr_offset(w0p, off);
                let wv0 = fb.load(pw0, TypeId::I16, 2);
                let pw1 = fb.ptr_offset(w1p, off);
                let wv1 = fb.load(pw1, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
                let t_hi = fb.select(c_hi, vv, hi);
                let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
                let x = fb.select(c_lo, lo, t_hi);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let xw0 = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv0);
                let xw0_32 = fb.cast(Opcode::SExt, xw0, TypeId::I32);
                let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xw0_32, x32);
                let a0_next = fb.binop(Opcode::Add, InstFlags::NONE, a0, p0);
                let xw1 = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv1);
                let xw1_32 = fb.cast(Opcode::SExt, xw1, TypeId::I32);
                let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xw1_32, x32);
                let a1_next = fb.binop(Opcode::Add, InstFlags::NONE, a1, p1);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, iv_next);
                fb.add_phi_incoming(a0_id, body, a0_next);
                fb.add_phi_incoming(a1_id, body, a1_next);
                fb.switch_to_block(exit);
                if extra_params {
                    let b0 = fb.param(4);
                    let b1 = fb.param(5);
                    let sc = fb.param(6);
                    let r0 = fb.binop(Opcode::Add, InstFlags::NONE, a0, b0);
                    let r1_add = fb.binop(Opcode::Add, InstFlags::NONE, a1, b1);
                    let r1 = fb.binop(Opcode::Xor, InstFlags::NONE, r1_add, sc);
                    fb.ret(&[r0, r1]);
                } else {
                    fb.ret(&[a0, a1]);
                }
                fb.finish();
            }

            let entry = mb.declare_function(
                "main",
                vec![],
                vec![TypeId::I32, TypeId::I32],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(entry);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let pv = fb.addr_of_data(d_v);
                let pw0 = fb.addr_of_data(d_w0);
                let pw1 = fb.addr_of_data(d_w1);
                let cn = fb.const_int(TypeId::I64, 128);
                let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32).unwrap();
                let args = if extra_params {
                    let b0 = fb.const_int(TypeId::I32, 13);
                    let b1 = fb.const_int(TypeId::I32, 29);
                    let sc = fb.const_int(TypeId::I32, 0x55aa);
                    vec![pv, pw0, pw1, cn, b0, b1, sc]
                } else {
                    vec![pv, pw0, pw1, cn]
                };
                let pair = fb.call(k, &args, pair_ty, None, None).unwrap();
                let r0 = fb.extract_result(pair, 0);
                let r1 = fb.extract_result(pair, 1);
                fb.ret(&[r0, r1]);
                fb.finish();
            }

            let mut m = mb.finish();
            verify_module(&m).expect("initial 2-return module verifies");
            let expected = wz_ir::Interpreter::new(&m, InterpConfig::default())
                .run(entry, &[])
                .unwrap()
                .status;

            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let pres = run_mv_then_simd(&mut m, &cfg);
            assert_ne!(pres, PreservedAnalyses::ALL);
            verify_module(&m).expect("2-return multiversioned module must verify");

            let v3_name = format!("{fn_name}{V3_FUNC_SUFFIX}");
            assert!(m.functions.iter().any(|f| f.name == v3_name));
            assert!(func_has_inst(&m, &v3_name, |f, inst| {
                inst.op == Opcode::VecSDot
                    && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
            }));
            assert!(func_has_inst(&m, fn_name, |f, inst| {
                inst.op == Opcode::VecSDot
                    && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
            }));
            assert!(func_has_inst(&m, fn_name, |_f, inst| {
                inst.op == Opcode::ExtractResult
            }));

            // SSE2 fallback path (`probe -> 1`) matches bit-exact `(r0, r1)`.
            let got_sse2 = wz_ir::Interpreter::new(&m, InterpConfig::default())
                .run(entry, &[])
                .unwrap()
                .status;
            assert_eq!(got_sse2, expected, "{fn_name} SSE2 mismatch");

            // `x86-64-v3` AVX2 dispatched path (`state = 3`) matches bit-exact `(r0, r1)`.
            let mut m_v3 = m.clone();
            m_v3.data_objects
                .iter_mut()
                .find(|d| d.name == V3_STATE_NAME)
                .unwrap()
                .bytes = 3u32.to_le_bytes().to_vec();
            let got_v3 = wz_ir::Interpreter::new(&m_v3, InterpConfig::default())
                .run(entry, &[])
                .unwrap()
                .status;
            assert_eq!(got_v3, expected, "{fn_name} AVX2 v3 dispatch mismatch");
        }
    }
}
