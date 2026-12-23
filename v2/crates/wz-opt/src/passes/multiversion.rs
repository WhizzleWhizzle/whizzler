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

        for orig_fid in candidates {
            let Some(orig_fn) = module.defined_func(orig_fid).cloned() else {
                continue;
            };
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", orig_fn.name);
            if module.functions.iter().any(|f| f.name == v3_name) {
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
            let fn_idx = module.functions.len() as u32;
            module.functions.push(v3_fn);
            module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

            let orig_has_v2 = baseline_has_v2
                || matches!(
                    orig_fn.meta.target_features,
                    CpuFeatures::X86_64(f) if f.supports_sse41_ssse3()
                );
            let v2_name = format!("{}{V2_FUNC_SUFFIX}", orig_fn.name);
            let v2_fid = if !orig_has_v2 && !module.functions.iter().any(|f| f.name == v2_name) {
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
        || f.sig.returns.len() > 1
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
    } else if let Some(&ret_ty) = func.sig.returns.first() {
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
    } else {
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
