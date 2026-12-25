//! Top-level `WzCodegenBackend` driver implementing `CodegenBackend`,
//! `ExtraBackendMethods`, and `WriteBackendMethods`, plus the pluggable
//! [`ModuleOptimizer`] / [`CodegenEmitter`] seam through which `wz-opt`,
//! `wz-arm64`, and `wz-x86_64` attach without touching MIR lowering.
//!
//! # Emitter selection (spec 04 §1.3.3 fail-closed)
//!
//! No machine-code backend exists in this crate. The default emitter is
//! [`NoMachineBackendEmitter`], which makes object emission fail with a clear
//! diagnostic (rustc exits non-zero) instead of writing objects with fabricated
//! function bodies. A machine backend plugs in via [`register_pipeline`] (process
//! wide) or [`WzCodegenBackend::with_pipeline`] (per backend instance).
//!
//! For IR-level testing only, `WHIZZLER_V2_EMITTER=ir-only` (parsed in
//! `CodegenBackend::init`) selects [`WzIrObjectEmitter`], which writes *skeleton*
//! objects (real data/symbols, trapping function bodies). Combine it with
//! `WZ_MIR_DUMP_IR_DIR=<dir>` to obtain the verified `wz-ir` of every CGU. Skeleton
//! objects are never linked into runnable artifacts: `link()` refuses every crate
//! type except `rlib` while that emitter is active.

use std::any::Any;
use std::collections::{HashSet, VecDeque};
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_codegen_ssa::back::link::{ensure_removed, link_binary};
use rustc_codegen_ssa::back::lto::{SerializedModule, ThinModule, ThinShared};
use rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
use rustc_codegen_ssa::back::write::{
    CodegenContext, EmitObj, FatLtoInput, ModuleConfig, OngoingCodegen, SharedEmitter,
    TargetMachineFactoryConfig, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::base::{codegen_crate, maybe_create_entry_wrapper};
use rustc_codegen_ssa::mir::codegen_mir;
use rustc_codegen_ssa::traits::{
    CodegenBackend, ExtraBackendMethods, ModuleBufferMethods, PreDefineCodegenMethods,
    WriteBackendMethods,
};
use rustc_codegen_ssa::{
    CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, ModuleKind, TargetConfig,
};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_data_structures::sync::IntoDynSyncSend;
use rustc_data_structures::unord::UnordSet;
use rustc_errors::{DiagCtxt, DiagCtxtHandle};
use rustc_metadata::EncodedMetadata;
use rustc_metadata::creader::MetadataLoaderDyn;
use rustc_middle::dep_graph::{WorkProduct, WorkProductMap};
use rustc_middle::mono::{MonoItem, MonoItemData};
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_session::config::{DebugInfo, InstrumentCoverage, OutputFilenames, OutputType};
use rustc_session::{
    BorrowedIncrCompSession, CodegenBackendInit, EarlySession, IncrCompSession, Session,
};
use rustc_span::Symbol;
use rustc_target::spec::RelocModel;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataRelocKind as IrDataRelocKind, DataSection as IrDataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function as IrFunction, FunctionMeta as IrFunctionMeta,
    GlobalRef, InstFlags, Linkage as IrLinkage, Module as IrModule, Opcode,
    Signature as IrSignature, Visibility as IrVisibility, encode_module, print_module,
    verify_module,
};
use wz_obj::{
    DataObject as ObjDataObject, DebugFile, DebugFormat, DebugInfo as ObjDebugInfo, DebugVariable,
    DefinedFunction as ObjDefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation as ObjRelocation, SectionKind,
    SymbolAlias as ObjSymbolAlias, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
use wz_opt::passes::mono_cache::{
    self, CachedCfiOp, CachedFunclet, CachedItaniumAction, CachedItaniumCallSite,
    CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode,
    MonoCacheContext, RelocTarget, RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
};
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
use wz_target::{Abi, Arch, ObjectFormat, OptLevel, Os, TargetSpec};

use crate::allocator::codegen_allocator_module;
use crate::builder::WzBuilder;
use crate::cx::{WzCodegenCx, WzModule};
use crate::debuginfo::{COVERAGE_UNSUPPORTED_MSG, DebugUnitInfo};
use crate::fast_deps::{install_fast_deps_providers, parse_fast_deps_env};
use crate::lto::{
    LtoInputModule, ThinImportBudget, WzThinData, compute_cross_partition_refs,
    dedup_cross_partition_rodata, dedup_identical_functions,
    dedup_identical_partition_functions_with_max_rounds, gc_and_reinternalize_partitions,
    gc_dead_module_items, hide_non_exported_exe_symbols, import_immutable_rodata_into_partitions,
    import_thin_functions, internalize_partition_module, internalize_thin_module_with_keep,
    is_object_member_name, mark_non_addr_taken_functions_unnamed_addr,
    mark_partition_non_addr_taken_unnamed_addr, merge_and_icf_post_late_partitions,
    merge_lto_modules, module_inst_weight, partition_modules_balanced_disambiguated,
    recompute_partitions_extern_nounwind, select_reachable_modules,
    select_reachable_modules_with_dedup,
};
use crate::pre_lto::{
    ModuleSymbolSummary, WzModuleBuffer, WzModuleMeta, WzSymbolSummary, decode_wzlt_bundle_full,
    decode_wzlt_reach_summary, decode_wzlt_summary, encode_wzlt_bundle_full,
    encode_wzlt_bundle_with_meta,
};
use crate::pruning_loader::clear_prune_cache;
use crate::rmeta_loader::{CachingMetadataLoader, clear_global_rmeta_cache};
use crate::rustc_compat::{
    non_rlib_crate_types, opt_level_from_rustc, target_base_has_feature, target_spec_from_cgcx,
    target_spec_from_rustc, target_spec_from_sess,
};

const WFC6_NS_OBJECT: u32 = 1;

/// Environment variable selecting the emitter (`ir-only` is the only accepted value).
pub const EMITTER_ENV: &str = "WHIZZLER_V2_EMITTER";
/// Environment variable set by `whizzler-cargo-driver` on direct `rustc` cold debug
/// compiles so `WzCodegenBackend` records `<leaf>.whizzler-abi` and `<leaf>.whizzler-inputs`
/// without going through `whizzlerd-v2`.
pub const DELTA_BASELINE_ENV: &str = "WHIZZLER_DELTA_BASELINE";
/// `WHIZZLER_V2_EMITTER` value selecting the opt-in IR-only [`WzIrObjectEmitter`].
pub const EMITTER_IR_ONLY: &str = "ir-only";
/// `WHIZZLER_V2_EMITTER` value forcing the AArch64 machine backend ([`Arm64Emitter`]).
pub const EMITTER_ARM64: &str = "arm64";
/// `WHIZZLER_V2_EMITTER` value forcing the x86-64 machine backend ([`X86_64Emitter`]).
pub const EMITTER_X86_64: &str = "x86_64";

fn emit_shared_fatal(shared_emitter: &SharedEmitter, msg: impl Into<String>) -> ! {
    let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
    dcx.handle().fatal(msg.into())
}

// ---------------------------------------------------------------------------
// Pluggable Optimizer & Machine-Code Emitter Seam
// ---------------------------------------------------------------------------

/// Emission options forwarded to a pluggable [`CodegenEmitter`], derived from the real
/// session options (`-C opt-level`, `-C relocation-model`, `-g`) together with the
/// target container [`ObjectOptions`] (`fold_identical`, `fold_rodata`,
/// `cold_section_split`, debug format, and platform version metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmitOptions {
    pub opt_level: OptLevel,
    pub pic: bool,
    pub emit_debug: bool,
    pub object_options: ObjectOptions,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            opt_level: OptLevel::None,
            pic: true,
            emit_debug: false,
            object_options: ObjectOptions::default(),
        }
    }
}

/// Pluggable SSA IR optimizer interface (implemented by `wz-opt`).
pub trait ModuleOptimizer: Send + Sync {
    fn name(&self) -> &'static str;
    fn optimize(&self, module: &mut IrModule, opt_level: OptLevel) -> Result<(), String>;

    /// Runs optimization with optional access to the process-wide `WFC6`
    /// [`ContentCache`] (used by `wz-opt`'s cross-crate `monomorphization_cache`).
    /// Defaults to ignoring the cache and delegating to [`Self::optimize`].
    fn optimize_with_cache(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        _cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize(module, opt_level)
    }

    /// Lean pre-LTO canonicalization used before ThinLTO/FatLTO so modules are not
    /// put through the full optimization pipeline twice. Defaults to [`Self::optimize_with_cache`].
    fn optimize_pre_lto(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize_with_cache(module, opt_level, cache)
    }

    /// Runs optimization with an optional `WFC6` cache and an explicit intra-module thread budget.
    fn optimize_with_cache_and_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        _threads: usize,
    ) -> Result<(), String> {
        self.optimize_with_cache(module, opt_level, cache)
    }

    /// Runs lean pre-LTO canonicalization with an explicit intra-module thread budget.
    fn optimize_pre_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        _threads: usize,
    ) -> Result<(), String> {
        self.optimize_pre_lto(module, opt_level, cache)
    }

    /// Runs the post-LTO optimization pipeline with an explicit intra-module thread budget
    /// on modules that already passed through [`Self::optimize_pre_lto_with_threads`].
    fn optimize_post_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_with_cache_and_threads(module, opt_level, cache, threads)
    }

    /// Runs the post-LTO optimization pipeline with an optional cross-partition
    /// `extern_nounwind` symbol set.
    fn optimize_post_lto_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        _extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        self.optimize_post_lto_with_threads(module, opt_level, cache, threads)
    }

    /// Runs the early (pre-GC) half of the post-LTO optimization pipeline (through
    /// `ConstSpecialize` and the final `InlinePass` round) so LTO callers can prune
    /// `AvailableExternally` imports and dead internalized functions before the late passes.
    fn optimize_post_lto_early_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_post_lto_with_threads(module, opt_level, cache, threads)
    }

    /// Runs the early (pre-GC) half of the post-LTO optimization pipeline with an optional
    /// cross-partition `extern_nounwind` symbol set.
    fn optimize_post_lto_early_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        _extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        self.optimize_post_lto_early_with_threads(module, opt_level, cache, threads)
    }

    /// Runs the late (post-GC) half of the post-LTO optimization pipeline (`HeapOpt`
    /// through `SinkColdDefs`).
    fn optimize_post_lto_late_with_threads(
        &self,
        _module: &mut IrModule,
        _opt_level: OptLevel,
        _cache: Option<&ContentCache>,
        _threads: usize,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Runs the late (post-GC) half of the post-LTO optimization pipeline with an optional
    /// cross-partition `extern_nounwind` symbol set.
    fn optimize_post_lto_late_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        _extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        self.optimize_post_lto_late_with_threads(module, opt_level, cache, threads)
    }

    /// Whether [`Self::optimize`] keeps every `InstId`/`ValueId` of the input valid.
    /// When `false`, IR-anchored debuginfo (`DebugUnitInfo::inst_locs` /
    /// `var_bindings`) is dropped after optimization rather than left dangling.
    fn preserves_inst_ids(&self) -> bool {
        false
    }
}

/// Pluggable target code generator interface (implemented by `wz-arm64` and
/// `wz-x86_64`). The lowering never depends on which emitter is attached.
pub trait CodegenEmitter: Send + Sync {
    fn name(&self) -> &'static str;

    /// Full identity of this emitter *including* every option that influences its
    /// output (name, version, tuning knobs). Part of the object cache key.
    fn identity(&self) -> String {
        self.name().to_owned()
    }

    /// `false` for emitters whose objects contain no real machine code (IR-only
    /// skeleton emitters); `link()` then refuses to produce runnable artifacts.
    fn produces_executable_code(&self) -> bool {
        true
    }

    /// Whether this emitter consumes per-variable debuginfo (`DebugUnitInfo::vars`,
    /// `var_bindings`, `scopes`, `vtable_debug_names`). When `false`, MIR lowering
    /// runs in line-tables-only mode and skips variable/type/binding metadata.
    fn consumes_debug_vars(&self) -> bool {
        true
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String>;

    /// Emits a target object file from a full [`WzModule`], preserving CGU-level
    /// metadata such as [`WzModule::extern_data`] declarations and the debuginfo side
    /// table [`WzModule::debug`] (`inst_locs`, `vars`, `var_bindings`), from which a
    /// machine backend builds `wz_obj` `line_entries` / `local_vars` keyed by its own
    /// machine offsets when `opts.emit_debug` is set.
    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_object(&module.ir, target, opts)
    }

    /// Emits a target object file from a full [`WzModule`] using up to `threads`
    /// intra-module codegen threads (guaranteed bit-identical to `threads = 1`).
    fn emit_wz_object_with_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_wzir_and_threads(module, target, opts, None, threads)
    }

    /// Emits a target object file from a full [`WzModule`] with an optional embedded
    /// non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) `WZLT` v1 payload.
    fn emit_wz_object_with_wzir(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_wzir_and_threads(module, target, opts, wzir, 1)
    }

    /// Emits a target object file from a full [`WzModule`] with an optional embedded
    /// `.wzir` payload using up to `threads` intra-module codegen threads.
    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        _wzir: Option<&[u8]>,
        _threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object(module, target, opts)
    }

    /// Emits a `WzModule` with optional `.wzir` payload and post-opt `WFC6_NS_MONO_BODY`
    /// caching metadata. Emitters without per-function mono caching delegate cleanly to
    /// [`Self::emit_wz_object_with_wzir_and_threads`].
    fn emit_wz_object_with_mono(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, mono, 1)
    }

    /// Emits a `WzModule` with optional `.wzir` payload, post-opt `WFC6_NS_MONO_BODY`
    /// caching metadata, and up to `threads` intra-module codegen threads.
    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        _mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_wzir_and_threads(module, target, opts, wzir, threads)
    }

    /// Same as [`Self::emit_wz_object_with_mono_and_threads`], for callers that already
    /// ran `demote_available_externally_in_place(&mut module.ir)`.
    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, mono, threads)
    }

    /// Same as [`Self::emit_wz_object_with_mono_and_threads_demoted`], allowing callers to
    /// disable `-O0` patchable function-entry padding for external registry/git deps.
    #[allow(clippy::too_many_arguments)]
    fn emit_wz_object_with_mono_threads_demoted_and_patchable(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        _patchable_o0: bool,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads_demoted(module, target, opts, wzir, mono, threads)
    }

    /// Same as [`Self::emit_wz_object_with_mono_threads_demoted_and_patchable`], allowing
    /// callers to forward a cross-partition `extern_nounwind` symbol set to emitters that
    /// prune unreachable unwind metadata/LSDAs.
    #[allow(clippy::too_many_arguments)]
    fn emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        _extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_and_patchable(
            module,
            target,
            opts,
            wzir,
            mono,
            threads,
            patchable_o0,
        )
    }

    fn emit_assembly(
        &self,
        _module: &IrModule,
        target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<String, String> {
        Err(format!(
            "wz-mir: emitter `{}` cannot produce assembly for `{target}`",
            self.name()
        ))
    }
}

/// Default no-op optimizer (available for IR-only tests and opt-out).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopOptimizer;

impl ModuleOptimizer for NoopOptimizer {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn optimize(&self, _module: &mut IrModule, _opt_level: OptLevel) -> Result<(), String> {
        Ok(())
    }

    fn preserves_inst_ids(&self) -> bool {
        true
    }
}

/// Clean-room SSA optimizer backed by [`wz_opt::OptPipeline`].
#[derive(Debug, Default, Clone, Copy)]
pub struct WzOptOptimizer;

impl ModuleOptimizer for WzOptOptimizer {
    fn name(&self) -> &'static str {
        "wz-opt"
    }

    fn optimize(&self, module: &mut IrModule, opt_level: OptLevel) -> Result<(), String> {
        self.optimize_with_cache(module, opt_level, None)
    }

    fn optimize_with_cache(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize_with_cache_and_threads(module, opt_level, cache, 1)
    }

    fn optimize_with_cache_and_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let mut pipe = wz_opt::OptPipeline::for_level(opt_level, module.target).with_threads(threads);
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::cx::zero_init_stack_slots_enabled();
        pipe.run_module(module, cache)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn optimize_pre_lto(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize_pre_lto_with_threads(module, opt_level, cache, 1)
    }

    fn optimize_pre_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let mut pipe =
            wz_opt::OptPipeline::for_pre_lto(opt_level, module.target).with_threads(threads);
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::cx::zero_init_stack_slots_enabled();
        pipe.run_module(module, cache)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn optimize_post_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_post_lto_with_extern_nounwind(module, opt_level, cache, threads, None)
    }

    fn optimize_post_lto_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let mut pipe =
            wz_opt::OptPipeline::for_post_lto(opt_level, module.target).with_threads(threads);
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::cx::zero_init_stack_slots_enabled();
        pipe.config_mut().extern_nounwind = extern_nounwind;
        pipe.run_module(module, cache)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn optimize_post_lto_early_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_post_lto_early_with_extern_nounwind(module, opt_level, cache, threads, None)
    }

    fn optimize_post_lto_early_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let mut pipe =
            wz_opt::OptPipeline::for_post_lto_early(opt_level, module.target).with_threads(threads);
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::cx::zero_init_stack_slots_enabled();
        pipe.config_mut().extern_nounwind = extern_nounwind;
        pipe.run_module(module, cache)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn optimize_post_lto_late_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_post_lto_late_with_extern_nounwind(module, opt_level, cache, threads, None)
    }

    fn optimize_post_lto_late_with_extern_nounwind(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let mut pipe =
            wz_opt::OptPipeline::for_post_lto_late(opt_level, module.target).with_threads(threads);
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::cx::zero_init_stack_slots_enabled();
        pipe.config_mut().extern_nounwind = extern_nounwind;
        pipe.run_module(module, cache)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn preserves_inst_ids(&self) -> bool {
        false
    }
}

/// Returns the diagnostic used when no machine-code backend is registered.
pub fn no_machine_backend_message(target: &TargetSpec) -> String {
    format!(
        "wz-mir: no machine-code backend registered for `{target}`; refusing to emit an \
         object file with fabricated function bodies. A machine backend (wz-arm64 / \
         wz-x86_64) attaches via `register_pipeline` or `WzCodegenBackend::with_pipeline`. \
         IR-only mode for testing is available via `{EMITTER_ENV}={EMITTER_IR_ONLY}` \
         (dump IR with `WZ_MIR_DUMP_IR_DIR=<dir>`)."
    )
}

/// Default emitter: fails closed because no machine-code backend exists yet.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoMachineBackendEmitter;

impl CodegenEmitter for NoMachineBackendEmitter {
    fn name(&self) -> &'static str {
        "no-machine-backend"
    }

    fn emit_object(
        &self,
        _module: &IrModule,
        target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        Err(no_machine_backend_message(target))
    }

    fn emit_wz_object(
        &self,
        _module: &WzModule,
        target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        Err(no_machine_backend_message(target))
    }

    /// Emits a target object file from a full [`WzModule`] with an optional embedded
    /// non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) `WZLT` v1 payload.
    fn emit_wz_object_with_wzir(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        _wzir: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object(module, target, opts)
    }

    /// Emits a `WzModule` with optional `.wzir` payload and post-opt `WFC6_NS_MONO_BODY`
    /// caching metadata. Emitters without per-function mono caching delegate cleanly to
    /// [`Self::emit_wz_object_with_wzir_and_threads`].
    fn emit_wz_object_with_mono(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, mono, 1)
    }

    /// Emits a `WzModule` with optional `.wzir` payload, post-opt `WFC6_NS_MONO_BODY`
    /// caching metadata, and up to `threads` intra-module codegen threads.
    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        _mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_wzir_and_threads(module, target, opts, wzir, threads)
    }

    /// Same as [`Self::emit_wz_object_with_mono_and_threads`], for callers that already
    /// ran `demote_available_externally_in_place(&mut module.ir)`.
    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, mono, threads)
    }

    /// Same as [`Self::emit_wz_object_with_mono_and_threads_demoted`], allowing callers to
    /// disable `-O0` patchable function-entry padding for external registry/git deps.
    #[allow(clippy::too_many_arguments)]
    fn emit_wz_object_with_mono_threads_demoted_and_patchable(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        _patchable_o0: bool,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads_demoted(module, target, opts, wzir, mono, threads)
    }

    fn emit_assembly(
        &self,
        _module: &IrModule,
        target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<String, String> {
        Err(no_machine_backend_message(target))
    }
}

/// **Opt-in, IR-only** skeleton emitter (selected by `WHIZZLER_V2_EMITTER=ir-only`
/// or explicit registration; never the default):
/// 1. Strictly verifies `wz_ir::verify_module(module)` on every lowered CGU.
/// 2. Writes a relocatable object via `wz_obj::write_object` with all defined data
///    objects (and relocations), external symbols, and one symbol per defined
///    function whose body is a single *trap* instruction (`brk #0xf000` / `ud2`) so
///    that executing skeleton code can never silently "succeed".
///
/// It produces no machine code and no line tables (`line_entries`/`local_vars` stay
/// empty: those are keyed by machine offsets that only a machine backend has).
#[derive(Debug, Default, Clone, Copy)]
pub struct WzIrObjectEmitter;

impl WzIrObjectEmitter {
    /// Constructs a validated `ObjectModule` from a verified `wz_ir::Module`.
    pub fn build_object_module(
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<ObjectModule, String> {
        Self::build_object_module_with_externs(module, &FxHashSet::default(), target, opts)
    }

    /// Constructs a validated `ObjectModule` from a verified `wz_ir::Module` and its
    /// set of external (undefined) static data declarations, honoring `opts.object_options`.
    pub fn build_object_module_with_externs(
        module: &IrModule,
        extern_data: &FxHashSet<DataId>,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<ObjectModule, String> {
        let lowered = demote_available_externally(module);
        build_object_module_with_options(&lowered, extern_data, target, opts, None)
    }

    /// Verifies and emits a full [`WzModule`] (including `extern_data` undefined declarations)
    /// to a relocatable target object file.
    pub fn emit_wz_module(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_module_with_wzir(module, target, opts, None)
    }

    /// Verifies and emits a full [`WzModule`] with an optional embedded `.wzir` payload.
    pub fn emit_wz_module_with_wzir(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        if let Err(errs) = verify_module(&module.ir) {
            let summary = errs
                .iter()
                .take(8)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            return Err(format!(
                "wz-ir verification failed ({} errors):\n  {summary}",
                errs.len()
            ));
        }

        let lowered = demote_available_externally(&module.ir);
        let meta = WzLinkMeta::from_module(module);
        let mut obj_mod = build_object_module_with_meta(
            &lowered,
            &module.extern_data,
            target,
            opts,
            None,
            Some(&meta),
        )?;
        obj_mod.embedded_wzir = wzir.filter(|b| !b.is_empty()).map(|b| b.to_vec());
        wz_obj::write_object(target, &obj_mod, &obj_mod.options)
            .map_err(|e| format!("wz-obj emission failed: {e}"))
    }
}

/// Demotes `AvailableExternally` function definitions and aliases (kept alive through
/// `wz-opt` solely for cross-CGU inlining) into external declarations in place and GCs
/// any unreachable ThinLTO helper clones, while keeping `AvailableExternally` `.rodata`
/// `DataObject` bytes intact so late passes (`ScanUnrollPass`, `InstCombinePass`,
/// `ByteReductionsPass`, `GvnPass`) can optimize against them before backend emission.
///
/// `FuncId` indices in `module.func_index` are preserved in place so no IR operands
/// or data relocations need to be rewritten.
fn demote_available_externally_funcs_in_place(module: &mut IrModule) {
    let has_avail_fn = module
        .functions
        .iter()
        .any(|f| f.meta.linkage == IrLinkage::AvailableExternally);
    let has_avail_alias = module
        .aliases
        .iter()
        .any(|a| a.linkage == IrLinkage::AvailableExternally);
    let has_thin_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(crate::lto::THIN_CLONED_FN_PREFIX));
    if !has_avail_fn && !has_avail_alias && !has_thin_clones {
        return;
    }

    if has_avail_fn || has_avail_alias {
        let old_funcs = std::mem::take(&mut module.functions);
        let mut new_funcs = Vec::with_capacity(old_funcs.len());
        let mut fi_map: Vec<Option<u32>> = vec![None; old_funcs.len()];

        for (old_fi, func) in old_funcs.into_iter().enumerate() {
            if func.meta.linkage == IrLinkage::AvailableExternally {
                let ext_idx = module.extern_funcs.len() as u32;
                let fid = func.id;
                module.extern_funcs.push(wz_ir::ExternFunc {
                    id: fid,
                    name: func.name,
                    sig: func.sig,
                    linkage: IrLinkage::External,
                    visibility: func.meta.visibility,
                });
                module.func_index[fid.index()] = FuncEntry::Extern(ext_idx);
            } else {
                let new_fi = new_funcs.len() as u32;
                fi_map[old_fi] = Some(new_fi);
                new_funcs.push(func);
            }
        }
        for entry in &mut module.func_index {
            if let FuncEntry::Defined(old_fi) = *entry
                && let Some(new_fi) = fi_map[old_fi as usize]
            {
                *entry = FuncEntry::Defined(new_fi);
            }
        }
        module.functions = new_funcs;
        module
            .aliases
            .retain(|a| a.linkage != IrLinkage::AvailableExternally);
    }
    if has_thin_clones {
        crate::lto::gc_unreachable_thin_clones(module);
    }
}

/// Demotes all `AvailableExternally` functions, aliases, and `.rodata` `DataObject`s
/// into external declarations in place and GCs any unreachable ThinLTO helper clones
/// so zero duplicate definitions are ever emitted into the output object file.
fn demote_available_externally_in_place(module: &mut IrModule) {
    demote_available_externally_funcs_in_place(module);
    for d in &mut module.data_objects {
        if d.linkage == IrLinkage::AvailableExternally {
            d.bytes.clear();
            d.relocs.clear();
            d.linkage = IrLinkage::External;
        }
    }
}

/// Read-only check matching `crate::lto::gc_unreachable_thin_clones` so
/// `demote_available_externally(&IrModule)` avoids cloning `module` when all
/// remaining ThinLTO helper clones are reachable.
fn has_unreachable_thin_clones(module: &IrModule) -> bool {
    let prefix = crate::lto::THIN_CLONED_FN_PREFIX;
    let mut reachable: FxHashSet<wz_ir::FuncId> = FxHashSet::default();
    let mut work: std::collections::VecDeque<wz_ir::FuncId> = std::collections::VecDeque::new();
    let enqueue = |fid: wz_ir::FuncId,
                   reachable: &mut FxHashSet<wz_ir::FuncId>,
                   work: &mut std::collections::VecDeque<wz_ir::FuncId>| {
        if reachable.insert(fid) {
            work.push_back(fid);
        }
    };

    for f in &module.functions {
        if !f.name.starts_with(prefix) {
            enqueue(f.id, &mut reachable, &mut work);
        }
    }
    for d in &module.data_objects {
        for r in &d.relocs {
            if let GlobalRef::Func(fid) = r.target {
                enqueue(fid, &mut reachable, &mut work);
            }
        }
    }
    for a in &module.aliases {
        enqueue(a.target, &mut reachable, &mut work);
    }

    while let Some(fid) = work.pop_front() {
        let Some(FuncEntry::Defined(fi)) = module.func_index.get(fid.index()).copied() else {
            continue;
        };
        let f = &module.functions[fi as usize];
        if let Some(pers) = f.meta.personality {
            enqueue(pers, &mut reachable, &mut work);
        }
        for eh in &f.aux_eh {
            if let wz_ir::EhAux::LandingPad {
                personality,
                clauses,
                ..
            } = eh
            {
                enqueue(*personality, &mut reachable, &mut work);
                for clause in clauses {
                    match *clause {
                        wz_ir::EhClause::Catch(GlobalRef::Func(tfid)) => {
                            enqueue(tfid, &mut reachable, &mut work);
                        }
                        wz_ir::EhClause::Filter(ref gs) => {
                            for &g in gs {
                                if let GlobalRef::Func(tfid) = g {
                                    enqueue(tfid, &mut reachable, &mut work);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for asm in &f.aux_asm {
            for op in &asm.operands {
                if let wz_ir::AsmOperandKind::Sym(GlobalRef::Func(tfid)) = *op {
                    enqueue(tfid, &mut reachable, &mut work);
                }
            }
        }
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op == wz_ir::Opcode::AddrOfGlobal
                    && inst.ops_len == 1
                    && inst.flags.contains(wz_ir::InstFlags::GLOBAL_IS_FUNC)
                {
                    let raw = f.operand_pool[inst.ops_start as usize];
                    enqueue(wz_ir::FuncId::new(raw), &mut reachable, &mut work);
                }
            }
        }
        for call in &f.aux_calls {
            if let wz_ir::CallTarget::Direct(tfid) = call.target {
                enqueue(tfid, &mut reachable, &mut work);
            }
        }
    }

    module
        .functions
        .iter()
        .any(|f| f.name.starts_with(prefix) && !reachable.contains(&f.id))
}

fn demote_available_externally<'a>(module: &'a IrModule) -> std::borrow::Cow<'a, IrModule> {
    let has_avail_fn = module
        .functions
        .iter()
        .any(|f| f.meta.linkage == IrLinkage::AvailableExternally);
    let has_avail_alias = module
        .aliases
        .iter()
        .any(|a| a.linkage == IrLinkage::AvailableExternally);
    let has_avail_data = module
        .data_objects
        .iter()
        .any(|d| d.linkage == IrLinkage::AvailableExternally);
    let has_thin_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(crate::lto::THIN_CLONED_FN_PREFIX));
    if !has_avail_fn
        && !has_avail_alias
        && !has_avail_data
        && (!has_thin_clones || !has_unreachable_thin_clones(module))
    {
        return std::borrow::Cow::Borrowed(module);
    }

    let mut cloned = module.clone();
    demote_available_externally_in_place(&mut cloned);
    std::borrow::Cow::Owned(cloned)
}

/// Object symbol ids assigned to a module's functions and data objects, handed to a
/// machine backend so its relocations name the same symbols as the object module.
#[derive(Clone, Debug)]
pub struct ObjectSymbolMap {
    /// Object symbol id of each `FuncId` (by index).
    pub func_syms: Vec<u32>,
    /// Object symbol id of each `DataId` (by index).
    pub data_syms: Vec<u32>,
    /// `true` for data objects declared as undefined imports (`extern static`).
    pub extern_data: Vec<bool>,
    /// First unused symbol id (backend helper symbols are allocated from here).
    pub first_free_sym: u32,
}

/// Machine code of one defined function.
#[derive(Clone, Debug, Default)]
pub struct MachineFunctionCode {
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<ObjRelocation>,
    pub unwind: Option<wz_obj::UnwindRecord>,
    pub line_entries: Vec<LineEntry>,
    pub local_vars: Vec<DebugVariable>,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
}

/// Machine code for a whole module.
#[derive(Clone, Debug, Default)]
pub struct MachineModuleCode {
    /// Indexed by `FuncId` index; `Some` for every defined function.
    pub functions: Vec<Option<MachineFunctionCode>>,
    /// Additional undefined symbols referenced by the code (runtime helpers).
    pub extra_externs: Vec<SymbolDecl>,
    /// Outlined machine-level functions emitted directly into the object module
    /// (e.g. Windows MSVC SEH `?catch$N`/`?dtor$N` funclets and outlined cold tails).
    pub extra_functions: Vec<ObjDefinedFunction>,
    /// Functions assembled from module-level `global_asm!` blocks. Entries whose
    /// `symbol.id` matches an existing `obj.extern_symbols` entry promote that
    /// declaration in-place so intra-object calls resolve directly to the defined body.
    pub global_asm_functions: Vec<ObjDefinedFunction>,
}

/// Callback producing machine code once object symbol ids are assigned.
pub type MachineCodeGen<'a> = &'a dyn Fn(&ObjectSymbolMap) -> Result<MachineModuleCode, String>;

/// Shared object-module construction for every emitter using default [`EmitOptions`]:
/// symbol ids (functions `0..n`, then data objects), unique linker names, extern
/// function/data declarations, data sections/relocations, and any outlined
/// [`MachineModuleCode::extra_functions`]. Defined function bodies come from `code`
/// (a machine backend) or are trap stubs when `code` is `None`.
pub fn build_object_module_with_code(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    code: Option<MachineCodeGen<'_>>,
) -> Result<ObjectModule, String> {
    build_object_module_with_options(
        module,
        extern_data,
        target,
        &EmitOptions::default(),
        code,
    )
}

/// Optional `#[link_section]`, `#[align]`, static alias, and `#[used]` metadata forwarded from [`WzModule`].
struct WzLinkMeta<'a> {
    fn_link_sections: &'a rustc_hash::FxHashMap<wz_ir::FuncId, String>,
    data_link_sections: &'a rustc_hash::FxHashMap<DataId, String>,
    fn_aligns: &'a rustc_hash::FxHashMap<wz_ir::FuncId, u32>,
    data_aliases: &'a [(DataId, DataId, IrLinkage, IrVisibility)],
    used_symbols: &'a [String],
}

impl<'a> WzLinkMeta<'a> {
    fn from_module(module: &'a WzModule) -> Self {
        Self {
            fn_link_sections: &module.fn_link_sections,
            data_link_sections: &module.data_link_sections,
            fn_aligns: &module.fn_aligns,
            data_aliases: &module.data_aliases,
            used_symbols: &module.used_symbols,
        }
    }
}

/// Shared object-module construction honoring [`EmitOptions::object_options`].
pub fn build_object_module_with_options(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    opts: &EmitOptions,
    code: Option<MachineCodeGen<'_>>,
) -> Result<ObjectModule, String> {
    build_object_module_with_meta(module, extern_data, target, opts, code, None)
}

fn is_c_string_rodata(
    section: IrDataSection,
    writable: bool,
    has_relocs: bool,
    align: u32,
    bytes: &[u8],
    is_anon_rodata: bool,
    has_section_override: bool,
) -> bool {
    section == IrDataSection::Rodata
        && !writable
        && !has_relocs
        && is_anon_rodata
        && align <= 1
        && !has_section_override
        && !bytes.is_empty()
        && bytes.last() == Some(&0)
        && !bytes[..bytes.len() - 1].contains(&0)
}

fn is_safe_anon_rodata_name(name: &str) -> bool {
    name.starts_with("__wz_str_")
        || name.starts_with("__wz_rodata_")
        || name.starts_with("__wz_lut_")
        || name.starts_with("__wz_typeid_")
        || name.starts_with("__wz_vtable_")
        || name.starts_with("__wz_thin_ro_")
        || name.starts_with("__wz_sro_")
        || name.starts_with("__wz_shrod_")
        || name.starts_with("anon.")
        || name.starts_with(".L")
}

/// Canonical linker-symbol lookup key normalizing leading underscores and Mach-O's
/// implicit `_` prefix so non-colliding lookups/inserts borrow `&str` with zero heap
/// allocations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LinkerNameKey<'a> {
    leading_underscores: usize,
    rest: std::borrow::Cow<'a, str>,
}

impl<'a> LinkerNameKey<'a> {
    #[inline]
    fn from_raw(raw: &'a str, format: ObjectFormat) -> Self {
        let (stripped, verbatim) = match raw.strip_prefix('\x01') {
            Some(r) => (r, true),
            None => (raw, false),
        };
        let prefix = usize::from(format == ObjectFormat::MachO && !verbatim);
        let leading = stripped.bytes().take_while(|&b| b == b'_').count();
        Self {
            leading_underscores: prefix + leading,
            rest: std::borrow::Cow::Borrowed(&stripped[leading..]),
        }
    }

    #[inline]
    fn from_owned(raw: String, format: ObjectFormat) -> Self {
        let (verbatim, strip_len) = match raw.as_bytes().first() {
            Some(b'\x01') => (true, 1usize),
            _ => (false, 0usize),
        };
        let prefix = usize::from(format == ObjectFormat::MachO && !verbatim);
        let leading = raw.as_bytes()[strip_len..]
            .iter()
            .take_while(|&&b| b == b'_')
            .count();
        let mut rest = raw;
        let drain_len = strip_len + leading;
        if drain_len > 0 {
            rest.drain(..drain_len);
        }
        Self {
            leading_underscores: prefix + leading,
            rest: std::borrow::Cow::Owned(rest),
        }
    }

    #[inline]
    fn from_linker_name(lname: String) -> Self {
        let leading = lname.bytes().take_while(|&b| b == b'_').count();
        let mut rest = lname;
        if leading > 0 {
            rest.drain(..leading);
        }
        Self {
            leading_underscores: leading,
            rest: std::borrow::Cow::Owned(rest),
        }
    }
}

fn make_unique_linker_name<'a>(
    raw: &'a str,
    seen: &mut FxHashSet<LinkerNameKey<'a>>,
    format: ObjectFormat,
    fallback_prefix: &str,
    id: u32,
) -> String {
    if !raw.is_empty() && !raw.as_bytes().contains(&0) {
        let key = LinkerNameKey::from_raw(raw, format);
        if seen.insert(key) {
            return raw.to_owned();
        }
        let mut n = 1u32;
        loop {
            let cand = format!("{raw}__wzdup{n}");
            if seen.insert(LinkerNameKey::from_owned(cand.clone(), format)) {
                return cand;
            }
            n += 1;
        }
    }
    let base = if raw.is_empty() {
        format!("{fallback_prefix}_{id}")
    } else {
        raw.replace('\0', "_")
    };
    if seen.insert(LinkerNameKey::from_owned(base.clone(), format)) {
        return base;
    }
    let mut n = 1u32;
    loop {
        let cand = format!("{base}__wzdup{n}");
        if seen.insert(LinkerNameKey::from_owned(cand.clone(), format)) {
            return cand;
        }
        n += 1;
    }
}

fn build_object_module_with_meta(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    opts: &EmitOptions,
    code: Option<MachineCodeGen<'_>>,
    wz_meta: Option<&WzLinkMeta<'_>>,
) -> Result<ObjectModule, String> {
    let used_set: FxHashSet<&str> = wz_meta
        .map(|m| m.used_symbols.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let mut obj = ObjectModule::new(*target);
    obj.options = opts.object_options;

    let obj_fmt = target.object_format();
    let mut next_sym_id: u32 = 0;
    let mut alloc_id = || -> ObjSymbolId {
        let id = ObjSymbolId(next_sym_id);
        next_sym_id += 1;
        id
    };

    let mut seen_linker_names: FxHashSet<LinkerNameKey<'_>> = FxHashSet::with_capacity_and_hasher(
        module.func_index.len() + module.data_objects.len(),
        Default::default(),
    );
    let mut func_sym_ids: Vec<ObjSymbolId> = vec![ObjSymbolId(0); module.func_index.len()];
    let mut data_sym_ids: Vec<ObjSymbolId> = vec![ObjSymbolId(0); module.data_objects.len()];

    let make_unique_name = make_unique_linker_name;

    // 1. Assign ObjSymbolIds for all functions (defined & external).
    for (idx, entry) in module.func_index.iter().enumerate() {
        let id = alloc_id();
        func_sym_ids[idx] = id;
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            let name = make_unique_name(
                &ext.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_extfn",
                id.0,
            );
            let is_weak = matches!(ext.linkage, IrLinkage::WeakOdr | IrLinkage::LinkOnceOdr);
            let linkage = if is_weak {
                ObjLinkage::ExternalWeak
            } else {
                ObjLinkage::External
            };
            obj.extern_symbols.push(SymbolDecl {
                id,
                name,
                linkage,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: is_weak,
                verbatim_name: false,
            });
        }
    }

    // 2. Assign ObjSymbolIds for all data objects and function aliases.
    for (idx, _d) in module.data_objects.iter().enumerate() {
        data_sym_ids[idx] = alloc_id();
    }
    let alias_sym_ids: Vec<ObjSymbolId> = (0..module.aliases.len()).map(|_| alloc_id()).collect();

    // 3a. Machine code (when a machine backend supplies it) keyed by the symbol ids
    //     assigned above. Extra backend symbols (`extra_externs`, `extra_functions`)
    //     are validated and appended after steps 3–4 so they can never collide with
    //     or silently mangle defined IR symbol names.
    let is_extern_data = |idx: usize| -> bool {
        let did = DataId::from_usize(idx);
        extern_data.contains(&did)
            || module.data_objects[idx].linkage == IrLinkage::AvailableExternally
    };
    let first_free_sym = next_sym_id;
    let mut machine = match code {
        Some(gen_code) => {
            let map = ObjectSymbolMap {
                func_syms: func_sym_ids.iter().map(|s| s.0).collect(),
                data_syms: data_sym_ids.iter().map(|s| s.0).collect(),
                extern_data: (0..module.data_objects.len()).map(is_extern_data).collect(),
                first_free_sym,
            };
            Some(gen_code(&map)?)
        }
        None => None,
    };

    // 3. Emit defined function symbols. Without machine code each body is a single
    //    trapping instruction (IR-only skeleton: executing it must never appear to
    //    succeed).
    let stub_bytes: Vec<u8> = match target.arch {
        Arch::AArch64 => 0xD43E_0000u32.to_le_bytes().to_vec(), // `brk #0xf000`
        Arch::X86_64 => vec![0x0F, 0x0B],                       // `ud2`
    };
    let fn_align = match target.arch {
        Arch::AArch64 => 4,
        Arch::X86_64 => 16,
    };

    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(fi) = *entry else {
            continue;
        };
        let func = &module.functions[fi as usize];
        let id = func_sym_ids[idx];
        let name =
            make_unique_name(&func.name, &mut seen_linker_names, obj_fmt, "__wz_fn", id.0);
        let (linkage, visibility) =
            map_defined_linkage_visibility(func.meta.linkage, func.meta.visibility);
        let body = machine
            .as_mut()
            .and_then(|mc| mc.functions.get_mut(idx).and_then(Option::take));
        if machine.is_some() && body.is_none() {
            return Err(format!(
                "wz-mir: machine backend produced no code for defined function `{}`",
                func.name
            ));
        }
        let mc_fn = match body {
            Some(b) => b,
            None => MachineFunctionCode {
                bytes: stub_bytes.clone(),
                align: fn_align,
                ..MachineFunctionCode::default()
            },
        };
        let comdat = mc_fn.comdat.or_else(|| {
            if obj_fmt == ObjectFormat::Coff && linkage == ObjLinkage::Weak {
                // PE/COFF lacks weak defined symbols; COMDAT `SELECT_ANY` is required
                // so `link.exe` deduplicates weak/linkonce functions across CGUs.
                Some(name.clone())
            } else {
                None
            }
        });
        let section_override = mc_fn.section_override.or_else(|| {
            wz_meta.and_then(|m| m.fn_link_sections.get(&wz_ir::FuncId(idx as u32)).cloned())
        });
        let explicit_align = wz_meta
            .and_then(|m| m.fn_aligns.get(&wz_ir::FuncId(idx as u32)).copied())
            .unwrap_or(1)
            .next_power_of_two()
            .min(4096);
        let align = mc_fn.align.max(explicit_align);
        if used_set.contains(func.name.as_str()) {
            obj.retained_symbols.push(id);
        }
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: mc_fn.bytes,
            align,
            relocs: mc_fn.relocs,
            unwind: mc_fn.unwind,
            cold: func.meta.cold,
            address_significant: func.meta.address_significant,
            comdat,
            section_override,
            line_entries: mc_fn.line_entries,
            local_vars: mc_fn.local_vars,
        });
    }

    // 3b. Emit zero-byte function symbol aliases (e.g., from pre-late bisimulation ICF).
    for (idx, alias) in module.aliases.iter().enumerate() {
        let id = alias_sym_ids[idx];
        let target_sym = func_sym_ids[alias.target.index()];
        let name = make_unique_name(
            &alias.name,
            &mut seen_linker_names,
            obj_fmt,
            "__wz_alias",
            id.0,
        );
        let (linkage, visibility) =
            map_defined_linkage_visibility(alias.linkage, alias.visibility);
        obj.function_aliases.push(ObjSymbolAlias {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            target: target_sym,
        });
    }

    // (extra_functions and extra_externs are validated & appended after step 4)

    // 4. Emit defined data objects & their pointer relocations (plus zero-byte EII data aliases).
    let abs64_reloc = match obj_fmt {
        ObjectFormat::Coff => RelocKind::CoffAddr64,
        ObjectFormat::Elf | ObjectFormat::MachO => RelocKind::Abs64,
    };
    let data_alias_map: FxHashMap<DataId, (DataId, IrLinkage, IrVisibility)> = wz_meta
        .map(|m| {
            m.data_aliases
                .iter()
                .map(|&(alias_did, target_did, link, vis)| (alias_did, (target_did, link, vis)))
                .collect()
        })
        .unwrap_or_default();

    // Disqualify data objects targeted by `data_aliases` or non-zero-addend relocations
    // (e.g., const sub-slices, `as_ptr_range().end`, or wrapping pointer offsets) from
    // `SectionKind::RodataCString`: Mach-O `S_CSTRING_LITERALS` splits atoms at `\0` and
    // forbids non-local alias symbols or out-of-atom addends.
    let mut disallow_cstring = vec![false; module.data_objects.len()];
    for &(target_did, _, _) in data_alias_map.values() {
        if target_did.index() < disallow_cstring.len() {
            disallow_cstring[target_did.index()] = true;
        }
    }
    for d in &module.data_objects {
        for r in &d.relocs {
            if r.addend != 0
                && let GlobalRef::Data(did) = r.target
                && did.index() < disallow_cstring.len()
            {
                disallow_cstring[did.index()] = true;
            }
        }
    }
    if let (Some(&first_data_sym), Some(&last_data_sym)) =
        (data_sym_ids.first(), data_sym_ids.last())
    {
        let mark_fn_relocs = |relocs: &[ObjRelocation], disallow: &mut [bool]| {
            for r in relocs {
                if r.addend != 0
                    && r.symbol.0 >= first_data_sym.0
                    && r.symbol.0 <= last_data_sym.0
                {
                    let off = (r.symbol.0 - first_data_sym.0) as usize;
                    if data_sym_ids.get(off).copied() == Some(r.symbol) {
                        disallow[off] = true;
                    }
                }
            }
        };
        for f in &obj.functions {
            mark_fn_relocs(&f.relocs, &mut disallow_cstring);
        }
        if let Some(ref mc) = machine {
            for f in &mc.extra_functions {
                mark_fn_relocs(&f.relocs, &mut disallow_cstring);
            }
        }
    }

    for (idx, d) in module.data_objects.iter().enumerate() {
        let id = data_sym_ids[idx];
        if let Some(&(target_did, alias_link, alias_vis)) = data_alias_map.get(&DataId(idx as u32))
            && target_did.index() < module.data_objects.len()
            && !is_extern_data(target_did.index())
        {
            let name = make_unique_name(
                &d.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_data_alias",
                id.0,
            );
            let (linkage, visibility) = map_defined_linkage_visibility(alias_link, alias_vis);
            let sym_kind = if module.data_objects[target_did.index()].section == IrDataSection::Tls
            {
                SymbolKind::Tls
            } else {
                SymbolKind::Data
            };
            obj.data_aliases.push(ObjSymbolAlias {
                symbol: SymbolDecl {
                    id,
                    name,
                    linkage,
                    visibility,
                    kind: sym_kind,
                    weak_import: false,
                    verbatim_name: false,
                },
                target: data_sym_ids[target_did.index()],
            });
            continue;
        }
        if is_extern_data(idx) {
            let name = make_unique_name(
                &d.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_extdata",
                id.0,
            );
            let is_weak = matches!(
                d.linkage,
                IrLinkage::WeakAny
                    | IrLinkage::WeakOdr
                    | IrLinkage::LinkOnceAny
                    | IrLinkage::LinkOnceOdr
            );
            let linkage = if is_weak {
                ObjLinkage::ExternalWeak
            } else {
                ObjLinkage::External
            };
            let sym_kind = if d.section == IrDataSection::Tls {
                SymbolKind::Tls
            } else {
                SymbolKind::Data
            };
            obj.extern_symbols.push(SymbolDecl {
                id,
                name,
                linkage,
                visibility: ObjVisibility::Default,
                kind: sym_kind,
                weak_import: is_weak,
                verbatim_name: false,
            });
            continue;
        }
        let name =
            make_unique_name(&d.name, &mut seen_linker_names, obj_fmt, "__wz_data", id.0);
        let (linkage, visibility) = map_defined_linkage_visibility(d.linkage, d.visibility);
        let align = d.align.max(1).next_power_of_two().min(4096);

        let mut relocs = Vec::with_capacity(d.relocs.len());
        for r in &d.relocs {
            let (width, kind) = match r.kind {
                IrDataRelocKind::AbsPtr => (8usize, abs64_reloc),
                IrDataRelocKind::ImgRel32 => {
                    if obj_fmt != ObjectFormat::Coff {
                        return Err(format!(
                            "wz-mir: data object `{}` has an ImgRel32 relocation at offset {} \
                             which is only supported on PE/COFF targets (got {obj_fmt})",
                            d.name, r.offset
                        ));
                    }
                    (4usize, RelocKind::CoffAddr32Nb)
                }
            };
            if (r.offset as usize).saturating_add(width) > d.bytes.len() {
                return Err(format!(
                    "wz-mir: data object `{}` has a {width}-byte relocation at offset {} \
                     that does not fit in its {} bytes",
                    d.name,
                    r.offset,
                    d.bytes.len()
                ));
            }
            let sym = match r.target {
                GlobalRef::Func(fid) => func_sym_ids[fid.index()],
                GlobalRef::Data(did) => data_sym_ids[did.index()],
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol: sym,
                kind,
                addend: r.addend,
            });
        }

        let section_override =
            wz_meta.and_then(|m| m.data_link_sections.get(&DataId(idx as u32)).cloned());
        let is_anon_rodata = linkage == ObjLinkage::Local
            && section_override.is_none()
            && !used_set.contains(d.name.as_str())
            && is_safe_anon_rodata_name(&d.name);
        let is_all_zero = d.bytes.iter().all(|&b| b == 0);
        let (section, sym_kind, bytes, zero_fill_len) = match d.section {
            IrDataSection::Tls => {
                if is_all_zero && relocs.is_empty() && !d.bytes.is_empty() {
                    (
                        SectionKind::TlsBss,
                        SymbolKind::Tls,
                        Vec::new(),
                        d.bytes.len() as u64,
                    )
                } else {
                    let b = if d.bytes.is_empty() {
                        vec![0u8]
                    } else {
                        d.bytes.clone()
                    };
                    (SectionKind::TlsData, SymbolKind::Tls, b, 0)
                }
            }
            IrDataSection::Bss if is_all_zero && relocs.is_empty() && !d.bytes.is_empty() => (
                SectionKind::Bss,
                SymbolKind::Data,
                Vec::new(),
                d.bytes.len() as u64,
            ),
            IrDataSection::Rodata if relocs.is_empty() => {
                if !disallow_cstring[idx]
                    && is_c_string_rodata(
                        d.section,
                        d.writable,
                        !relocs.is_empty(),
                        d.align,
                        &d.bytes,
                        is_anon_rodata,
                        section_override.is_some(),
                    )
                {
                    (
                        SectionKind::RodataCString,
                        SymbolKind::Data,
                        d.bytes.clone(),
                        0,
                    )
                } else {
                    let b = if d.bytes.is_empty() {
                        vec![0u8]
                    } else {
                        d.bytes.clone()
                    };
                    (SectionKind::Rodata, SymbolKind::Data, b, 0)
                }
            }
            IrDataSection::Rodata => {
                (SectionKind::DataRelRo, SymbolKind::Data, d.bytes.clone(), 0)
            }
            IrDataSection::Data | IrDataSection::Bss => {
                let b = if d.bytes.is_empty() {
                    vec![0u8]
                } else {
                    d.bytes.clone()
                };
                (SectionKind::Data, SymbolKind::Data, b, 0)
            }
        };

        let comdat = if obj_fmt == ObjectFormat::Coff && linkage == ObjLinkage::Weak {
            // PE/COFF deduplicates weak/linkonce static definitions via COMDAT `SELECT_ANY`.
            Some(name.clone())
        } else {
            None
        };
        let is_safe_anon_rodata = matches!(
            section,
            SectionKind::Rodata | SectionKind::RodataCString | SectionKind::DataRelRo
        ) && is_anon_rodata;
        if used_set.contains(d.name.as_str()) {
            obj.retained_symbols.push(id);
        }
        obj.data.push(ObjDataObject {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: sym_kind,
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes,
            zero_fill_len,
            align,
            relocs,
            address_significant: !is_safe_anon_rodata,
            comdat,
            section_override,
        });
    }

    // 5. Validate and append backend-synthesized extra symbols (`extra_externs` and
    //    `extra_functions`, e.g. runtime helpers and outlined MSVC SEH funclets).
    //    IDs must be `>= first_free_sym` and unique; linker names must not collide
    //    with any IR symbol or another extra symbol.
    if let Some(mut mc) = machine {
        let mut seen_extra_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();
        for decl in &mc.extra_externs {
            if decl.id.0 < first_free_sym {
                return Err(format!(
                    "wz-mir: extra_extern `{}` uses reserved symbol id {} (< first_free_sym {})",
                    decl.name, decl.id.0, first_free_sym
                ));
            }
            if !seen_extra_ids.insert(decl.id) {
                return Err(format!(
                    "wz-mir: duplicate extra symbol id {} on extra_extern `{}`",
                    decl.id.0, decl.name
                ));
            }
            let lname = decl.linker_name(obj_fmt);
            if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                return Err(format!(
                    "wz-mir: extra_extern `{}` collides with existing linker symbol `{lname}`",
                    decl.name
                ));
            }
        }
        for extra_fn in &mc.extra_functions {
            let decl = &extra_fn.symbol;
            if decl.id.0 < first_free_sym {
                return Err(format!(
                    "wz-mir: extra_function `{}` uses reserved symbol id {} (< first_free_sym {})",
                    decl.name, decl.id.0, first_free_sym
                ));
            }
            if !seen_extra_ids.insert(decl.id) {
                return Err(format!(
                    "wz-mir: duplicate extra symbol id {} on extra_function `{}`",
                    decl.id.0, decl.name
                ));
            }
            let lname = decl.linker_name(obj_fmt);
            if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                return Err(format!(
                    "wz-mir: extra_function `{}` collides with existing linker symbol `{lname}`",
                    decl.name
                ));
            }
        }
        // Associate outlined Windows SEH funclets with their parent function's COMDAT
        // group so `link.exe` discards the parent, its funclets, and their `.pdata`/`.xdata`
        // atomically when deduplicating weak/linkonce functions across CGUs.
        // Match both `chained_parent` and parent `MsvcSehFuncInfo` references (`unwind_map`
        // cleanup actions and `try_blocks` catch handlers).
        if obj_fmt == ObjectFormat::Coff {
            let parent_comdats: FxHashMap<ObjSymbolId, String> = obj
                .functions
                .iter()
                .filter_map(|f| f.comdat.as_ref().map(|g| (f.symbol.id, g.clone())))
                .collect();
            if !parent_comdats.is_empty() {
                let mut seh_claims: FxHashMap<ObjSymbolId, Option<ObjSymbolId>> =
                    FxHashMap::default();
                let mut claim_parent = |funclet_id: ObjSymbolId, parent_id: ObjSymbolId| {
                    match seh_claims.get_mut(&funclet_id) {
                        None => {
                            seh_claims.insert(funclet_id, Some(parent_id));
                        }
                        Some(Some(existing)) if *existing == parent_id => {}
                        Some(slot) => {
                            *slot = None;
                        }
                    }
                };
                for func in &obj.functions {
                    let seh = match func.unwind.as_ref() {
                        Some(wz_obj::UnwindRecord::Win64Unwind {
                            seh_func_info: Some(seh),
                            ..
                        })
                        | Some(wz_obj::UnwindRecord::WinArm64Unwind {
                            seh_func_info: Some(seh),
                            ..
                        }) => seh,
                        _ => continue,
                    };
                    for entry in &seh.unwind_map {
                        if let Some(action_id) = entry.action {
                            claim_parent(action_id, func.symbol.id);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            claim_parent(h.catch_handler, func.symbol.id);
                        }
                    }
                }
                for extra_fn in &mut mc.extra_functions {
                    if extra_fn.comdat.is_some() {
                        continue;
                    }
                    let chained = match extra_fn.unwind {
                        Some(wz_obj::UnwindRecord::Win64Unwind {
                            chained_parent: Some(parent_id),
                            ..
                        }) => Some(parent_id),
                        _ => None,
                    };
                    let parent_id = match (chained, seh_claims.get(&extra_fn.symbol.id)) {
                        (Some(c), Some(Some(s))) if c != *s => None,
                        (Some(c), Some(None)) => {
                            let _ = c;
                            None
                        }
                        (Some(c), _) => Some(c),
                        (None, Some(Some(s))) => Some(*s),
                        _ => None,
                    };
                    if let Some(pid) = parent_id
                        && let Some(group) = parent_comdats.get(&pid)
                    {
                        extra_fn.comdat = Some(group.clone());
                    }
                }
            }
        }
        for gfn in &mc.global_asm_functions {
            let decl = &gfn.symbol;
            let lname = decl.linker_name(obj_fmt);
            if decl.id.0 < first_free_sym {
                let Some(pos) = obj
                    .extern_symbols
                    .iter()
                    .position(|ext| ext.id == decl.id && ext.linker_name(obj_fmt) == lname)
                else {
                    return Err(format!(
                        "wz-mir: global_asm function `{}` (id {}) does not match an extern symbol",
                        decl.name, decl.id.0
                    ));
                };
                obj.extern_symbols.swap_remove(pos);
            } else {
                if !seen_extra_ids.insert(decl.id) {
                    return Err(format!(
                        "wz-mir: duplicate extra symbol id {} on global_asm function `{}`",
                        decl.id.0, decl.name
                    ));
                }
                if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                    return Err(format!(
                        "wz-mir: global_asm function `{}` collides with existing linker symbol `{lname}`",
                        decl.name
                    ));
                }
            }
        }
        obj.extern_symbols.append(&mut mc.extra_externs);
        obj.functions.append(&mut mc.extra_functions);
        obj.functions.append(&mut mc.global_asm_functions);
    }

    prune_or_reject_llvm_extern_symbols(&mut obj)?;

    Ok(obj)
}

fn is_llvm_intrinsic_extern_name(name: &str) -> bool {
    name.trim_start_matches('\x01').starts_with("llvm.")
}

/// Ensures no undefined `llvm.*` intrinsic symbol can ever leak into an emitted object:
/// - Unreferenced `llvm.*` extern declarations (e.g. left over from `get_fn` on an
///   inlined/lowered intrinsic) are pruned cleanly.
/// - Any `llvm.*` extern symbol actually referenced by a relocation, alias, unwind
///   record, or `#[used]` entry fails closed immediately.
fn prune_or_reject_llvm_extern_symbols(obj: &mut ObjectModule) -> Result<(), String> {
    if !obj
        .extern_symbols
        .iter()
        .any(|s| is_llvm_intrinsic_extern_name(&s.name))
    {
        return Ok(());
    }

    let mut referenced: FxHashSet<ObjSymbolId> = FxHashSet::default();
    if let Some(p) = obj.personality {
        referenced.insert(p);
    }
    for &id in &obj.retained_symbols {
        referenced.insert(id);
    }
    for alias in &obj.function_aliases {
        referenced.insert(alias.target);
    }
    for alias in &obj.data_aliases {
        referenced.insert(alias.target);
    }
    for data in &obj.data {
        for r in &data.relocs {
            referenced.insert(r.symbol);
        }
    }
    for func in &obj.functions {
        for r in &func.relocs {
            referenced.insert(r.symbol);
        }
        if let Some(ref unwind) = func.unwind {
            let record_lsda = |lsda: &wz_obj::ItaniumLsda, refs: &mut FxHashSet<ObjSymbolId>| {
                for sym in lsda.type_table.iter().flatten() {
                    refs.insert(*sym);
                }
            };
            let record_seh =
                |seh: &wz_obj::MsvcSehFuncInfo, refs: &mut FxHashSet<ObjSymbolId>| {
                    for u in &seh.unwind_map {
                        if let Some(a) = u.action {
                            refs.insert(a);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            if let Some(td) = h.type_desc {
                                refs.insert(td);
                            }
                            refs.insert(h.catch_handler);
                        }
                    }
                };
            match unwind {
                wz_obj::UnwindRecord::DwarfCfi {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::MachoCompact {
                    lsda, personality, ..
                } => {
                    if let Some(p) = personality {
                        referenced.insert(*p);
                    }
                    if let Some(l) = lsda {
                        record_lsda(l, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::Win64Unwind {
                    handler,
                    seh_func_info,
                    chained_parent,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(p) = chained_parent {
                        referenced.insert(*p);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::WinArm64Unwind {
                    handler,
                    seh_func_info,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
            }
        }
    }

    for ext in &obj.extern_symbols {
        if is_llvm_intrinsic_extern_name(&ext.name) && referenced.contains(&ext.id) {
            return Err(format!(
                "wz-mir: unresolved LLVM intrinsic `{}` escaped lowering",
                ext.name
            ));
        }
    }
    obj.extern_symbols
        .retain(|ext| !is_llvm_intrinsic_extern_name(&ext.name));
    Ok(())
}

fn map_defined_linkage_visibility(
    linkage: IrLinkage,
    visibility: IrVisibility,
) -> (ObjLinkage, ObjVisibility) {
    let obj_linkage = match linkage {
        IrLinkage::Internal | IrLinkage::Private => ObjLinkage::Local,
        IrLinkage::External => ObjLinkage::Global,
        IrLinkage::WeakAny
        | IrLinkage::WeakOdr
        | IrLinkage::LinkOnceAny
        | IrLinkage::LinkOnceOdr
        | IrLinkage::AvailableExternally => ObjLinkage::Weak,
        IrLinkage::Common => ObjLinkage::Common,
    };
    let obj_vis = if obj_linkage == ObjLinkage::Local {
        ObjVisibility::Default
    } else {
        match visibility {
            IrVisibility::Default => ObjVisibility::Default,
            IrVisibility::Hidden => ObjVisibility::Hidden,
            IrVisibility::Protected => ObjVisibility::Protected,
        }
    };
    (obj_linkage, obj_vis)
}

impl CodegenEmitter for WzIrObjectEmitter {
    fn name(&self) -> &'static str {
        "wz-ir-skeleton"
    }

    fn identity(&self) -> String {
        format!("{}/trap-stubs/v2", self.name())
    }

    fn produces_executable_code(&self) -> bool {
        false
    }

    /// IR-only mode: "assembly" output is the textual `wz-ir` of the module.
    fn emit_assembly(
        &self,
        module: &IrModule,
        _target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<String, String> {
        Ok(print_module(module))
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        if let Err(errs) = verify_module(module) {
            let summary = errs
                .iter()
                .take(8)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            return Err(format!(
                "wz-ir verification failed ({} errors):\n  {summary}",
                errs.len()
            ));
        }

        let obj_mod = Self::build_object_module(module, target, opts)?;
        wz_obj::write_object(target, &obj_mod, &obj_mod.options)
            .map_err(|e| format!("wz-obj emission failed: {e}"))
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_module(module, target, opts)
    }

    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        _threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_module_with_wzir(module, target, opts, wzir)
    }
}

/// Resolves the built-in default for `target`: when no machine backend has been
/// registered (the emitter is [`NoMachineBackendEmitter`]), `aarch64-apple-darwin`
/// selects [`Arm64Emitter`] and `x86_64` Windows MSVC / Linux / macOS targets
/// select [`X86_64Emitter`].
/// Every other target keeps failing closed; explicitly registered emitters are never replaced.
pub fn default_emitter_for(
    target: &TargetSpec,
    emitter: Arc<dyn CodegenEmitter>,
) -> Arc<dyn CodegenEmitter> {
    if emitter.name() == NoMachineBackendEmitter.name() {
        if Arm64Emitter::supports(target) {
            return Arc::new(Arm64Emitter);
        }
        if X86_64Emitter::supports(target) {
            return Arc::new(X86_64Emitter);
        }
    }
    emitter
}

/// Zero-copy per-module index over [`DebugUnitInfo::inst_locs`].
///
/// In the normal MIR lowering case, instructions are emitted one function at a time
/// in monotonically non-decreasing `InstId` order, so this borrows `dbg.inst_locs`
/// directly and maps each function to a contiguous `(start, end)` range with zero
/// element cloning and no per-function `Vec`/`FxHashMap` allocations. If `inst_locs`
/// is interleaved across functions or unsorted (e.g. synthetic tests), it falls back
/// to a single module-wide stable sort.
struct ModuleInstLocIndex<'a> {
    entries: std::borrow::Cow<'a, [crate::debuginfo::DebugInstLoc]>,
    func_ranges: Vec<(u32, u32)>,
}

impl<'a> ModuleInstLocIndex<'a> {
    fn build(dbg: &'a DebugUnitInfo, num_funcs: usize) -> Self {
        let raw = dbg.inst_locs.as_slice();
        if raw.is_empty() {
            return Self {
                entries: std::borrow::Cow::Borrowed(raw),
                func_ranges: Vec::new(),
            };
        }

        let mut func_ranges = vec![(0u32, 0u32); num_funcs];
        let mut grouped_and_sorted = true;
        let mut cur_func = raw[0].func;
        let mut run_start = 0usize;
        let mut prev_inst = raw[0].inst.raw();

        for (idx, entry) in raw.iter().enumerate() {
            let fidx = entry.func.index();
            if fidx >= func_ranges.len() {
                func_ranges.resize(fidx + 1, (0, 0));
            }
            if entry.func == cur_func {
                if idx > run_start && entry.inst.raw() < prev_inst {
                    grouped_and_sorted = false;
                    break;
                }
                prev_inst = entry.inst.raw();
            } else {
                let prev_fidx = cur_func.index();
                if func_ranges[prev_fidx] != (0, 0) {
                    grouped_and_sorted = false;
                    break;
                }
                func_ranges[prev_fidx] = (run_start as u32, idx as u32);
                if func_ranges[fidx] != (0, 0) {
                    grouped_and_sorted = false;
                    break;
                }
                cur_func = entry.func;
                run_start = idx;
                prev_inst = entry.inst.raw();
            }
        }
        if grouped_and_sorted {
            let last_fidx = cur_func.index();
            if func_ranges[last_fidx] != (0, 0) {
                grouped_and_sorted = false;
            } else {
                func_ranges[last_fidx] = (run_start as u32, raw.len() as u32);
            }
        }

        if grouped_and_sorted {
            return Self {
                entries: std::borrow::Cow::Borrowed(raw),
                func_ranges,
            };
        }

        let mut sorted = raw.to_vec();
        sorted.sort_by_key(|e| (e.func.raw(), e.inst.raw()));
        let max_fidx = sorted.last().map_or(0, |e| e.func.index() + 1);
        func_ranges.clear();
        func_ranges.resize(num_funcs.max(max_fidx), (0, 0));
        let mut i = 0;
        while i < sorted.len() {
            let f = sorted[i].func;
            let start = i;
            while i < sorted.len() && sorted[i].func == f {
                i += 1;
            }
            func_ranges[f.index()] = (start as u32, i as u32);
        }
        Self {
            entries: std::borrow::Cow::Owned(sorted),
            func_ranges,
        }
    }

    #[inline]
    fn entries_for(&self, func: wz_ir::FuncId) -> &[crate::debuginfo::DebugInstLoc] {
        match self.func_ranges.get(func.index()) {
            Some(&(start, end)) if start < end => &self.entries[start as usize..end as usize],
            _ => &[],
        }
    }

    #[inline]
    fn lookup_loc(
        slice: &[crate::debuginfo::DebugInstLoc],
        ir_raw: u32,
    ) -> Option<crate::repr::WzDebugLoc> {
        if let Some(e) = slice.get(ir_raw as usize)
            && e.inst.raw() == ir_raw
            && slice
                .get(ir_raw as usize + 1)
                .is_none_or(|next| next.inst.raw() != ir_raw)
        {
            return Some(e.loc);
        }
        let pos = slice.partition_point(|e| e.inst.raw() <= ir_raw);
        let idx = pos.checked_sub(1)?;
        let entry = slice[idx];
        (entry.inst.raw() == ir_raw).then_some(entry.loc)
    }
}

/// Builds deduplicated [`LineEntry`] records for a compiled function from its
/// backend-reported `(ir_inst_raw, byte_offset)` anchors.
fn build_line_entries_for_func(
    dbg: &DebugUnitInfo,
    inst_loc_index: &ModuleInstLocIndex<'_>,
    file_id_map: &FxHashMap<u32, u32>,
    func: wz_ir::FuncId,
    code_len: u32,
    inst_offsets: &[(u32, u32)],
) -> Vec<LineEntry> {
    if inst_offsets.is_empty() {
        return Vec::new();
    }
    let mut line_entries = Vec::with_capacity(inst_offsets.len());
    let offsets_sorted = inst_offsets.windows(2).all(|w| w[0].1 <= w[1].1);
    if let Some(entries) = dbg.inst_locs_for(func) {
        let mut last_loc_id: Option<crate::repr::WzDebugLoc> = None;
        for &(ir_raw, code_offset) in inst_offsets {
            if code_offset > code_len {
                continue;
            }
            let Some(&loc_id) = entries.get(ir_raw as usize) else {
                continue;
            };
            if loc_id.0 == 0 {
                continue;
            }
            if offsets_sorted && last_loc_id == Some(loc_id) {
                continue;
            }
            if let Some(loc) = dbg.loc(loc_id) {
                let file_id = file_id_map.get(&loc.file_id).copied().unwrap_or(0);
                line_entries.push(LineEntry {
                    code_offset,
                    file_id,
                    line: loc.line.max(1),
                    column: loc.col,
                    is_stmt: true,
                });
                last_loc_id = Some(loc_id);
            }
        }
    } else {
        let slice = inst_loc_index.entries_for(func);
        if slice.is_empty() {
            return Vec::new();
        }
        let mut last_loc_id: Option<crate::repr::WzDebugLoc> = None;
        for &(ir_raw, code_offset) in inst_offsets {
            if code_offset > code_len {
                continue;
            }
            if let Some(wz_loc) = ModuleInstLocIndex::lookup_loc(slice, ir_raw) {
                if offsets_sorted && last_loc_id == Some(wz_loc) {
                    continue;
                }
                if let Some(loc) = dbg.loc(wz_loc) {
                    let file_id = file_id_map.get(&loc.file_id).copied().unwrap_or(0);
                    line_entries.push(LineEntry {
                        code_offset,
                        file_id,
                        line: loc.line.max(1),
                        column: loc.col,
                        is_stmt: true,
                    });
                    last_loc_id = Some(wz_loc);
                }
            }
        }
    }
    if !offsets_sorted && !line_entries.is_sorted_by_key(|e| e.code_offset) {
        line_entries.sort_by_key(|e| e.code_offset);
    }
    let mut write = 0usize;
    for read in 0..line_entries.len() {
        if write > 0 {
            let (prev_offset, prev_file, prev_line, prev_col) = {
                let p = &line_entries[write - 1];
                (p.code_offset, p.file_id, p.line, p.column)
            };
            let cur = &line_entries[read];
            if prev_offset == cur.code_offset {
                line_entries.swap(write - 1, read);
                continue;
            }
            if prev_file == cur.file_id && prev_line == cur.line && prev_col == cur.column {
                continue;
            }
        }
        if write != read {
            line_entries.swap(write, read);
        }
        write += 1;
    }
    line_entries.truncate(write);
    line_entries
}

/// Builds a compilation-unit [`ObjDebugInfo`] descriptor shared by `Arm64Emitter` and `X86_64Emitter`.
fn build_obj_debug_info(dbg: &DebugUnitInfo, target: &TargetSpec) -> ObjDebugInfo {
    let files: Vec<DebugFile> = dbg
        .files
        .iter()
        .map(|f| DebugFile {
            path: f.path.replace('\0', "_"),
            directory: None,
            md5: None,
        })
        .collect();
    let main_file = files[0].path.clone();
    ObjDebugInfo {
        producer: "whizzler-v2".to_owned(),
        comp_dir: ".".to_owned(),
        main_file,
        files,
        dwarf_version: DwarfVersion::V4,
        emit_codeview: target.os == Os::Windows && target.abi == Abi::Msvc,
        types: Vec::new(),
    }
}

/// The `wz-arm64` machine-code emitter (default for `aarch64-apple-darwin`,
/// `aarch64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`, and `aarch64-pc-windows-msvc`).
///
/// Shares symbol/data/extern mapping with [`WzIrObjectEmitter`] through
/// [`build_object_module_with_options`]; function bodies come from
/// [`wz_arm64::compile_module`]. Anything the backend does not implement yet
/// fails closed with `wz-arm64: unsupported <op> (planned)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Arm64Emitter;

impl Arm64Emitter {
    /// Whether `target` is supported (`aarch64` macOS, Linux ELF64, or Windows MSVC).
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::AArch64
            && (matches!(target.os, Os::MacOs | Os::Linux)
                || (target.os == Os::Windows && target.abi == Abi::Msvc))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_with_debug(
        &self,
        module: &IrModule,
        extern_data: &FxHashSet<DataId>,
        debug: Option<&DebugUnitInfo>,
        wz_meta: Option<&WzLinkMeta<'_>>,
        target: &TargetSpec,
        opts: &EmitOptions,
        threads: usize,
        wzir: Option<&[u8]>,
        mono_info: Option<&MonoEmitInfo>,
        already_demoted: bool,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        if !Self::supports(target) {
            return Err(format!(
                "wz-arm64: unsupported target `{target}` (planned); supported: \
                 aarch64-apple-darwin, aarch64-unknown-linux-gnu/musl, aarch64-pc-windows-msvc"
            ));
        }
        if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
            && let Err(errs) = verify_module(module)
        {
            let summary = errs
                .iter()
                .take(8)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            return Err(format!(
                "wz-ir verification failed ({} errors):\n  {summary}",
                errs.len()
            ));
        }
        let active_debug = if opts.emit_debug {
            debug.filter(|d| !d.files.is_empty())
        } else {
            None
        };
        let file_id_map: FxHashMap<u32, u32> = active_debug
            .map(|dbg| {
                dbg.files
                    .iter()
                    .enumerate()
                    .map(|(idx, f)| (f.id, idx as u32))
                    .collect()
            })
            .unwrap_or_default();

        let module = if already_demoted {
            debug_assert!(
                !module
                    .functions
                    .iter()
                    .any(|f| f.meta.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .aliases
                        .iter()
                        .any(|a| a.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .data_objects
                        .iter()
                        .any(|d| d.linkage == IrLinkage::AvailableExternally),
                "emit_with_debug called with already_demoted=true on undemoted module"
            );
            std::borrow::Cow::Borrowed(module)
        } else {
            demote_available_externally(module)
        };
        let module: &IrModule = &module;
        let mono_cache_handle = if mono_info.is_some() && is_mono_cache_enabled_for(opts.opt_level) {
            active_content_cache()
        } else {
            None
        };
        let mono_hook = mono_info
            .zip(mono_cache_handle.as_deref())
            .map(|(info, cache)| {
                let arm64_nounwind_by_fid = (!matches!(
                    opts.opt_level,
                    OptLevel::None | OptLevel::Less
                ))
                .then(|| wz_arm64::compute_nounwind_by_func_id(module, extern_nounwind));
                WzMonoBodyHook {
                    cache,
                    info,
                    target: *target,
                    opt_level: opts.opt_level,
                    min_insts: mono_cache_min_insts(opts.opt_level),
                    arm64_nounwind_by_fid,
                    local_hits: AtomicU64::new(0),
                    local_misses: AtomicU64::new(0),
                    local_stores: AtomicU64::new(0),
                    local_skips: AtomicU64::new(0),
                }
            });
        let inst_loc_index =
            active_debug.map(|dbg| ModuleInstLocIndex::build(dbg, module.func_index.len()));
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            let func_syms: Vec<wz_arm64::enc::SymRef> =
                map.func_syms.iter().map(|&s| wz_arm64::enc::SymRef(s)).collect();
            let data_syms: Vec<wz_arm64::enc::SymRef> =
                map.data_syms.iter().map(|&s| wz_arm64::enc::SymRef(s)).collect();
            let ctx = wz_arm64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &map.extern_data,
                first_free_sym: map.first_free_sym,
                pic: opts.pic,
                emit_debug: active_debug.is_some(),
                verify_regalloc: cfg!(debug_assertions),
                force_dwarf_unwind: false,
                patchable_min_prefix: if opts.opt_level == OptLevel::None && patchable_o0 {
                    4
                } else {
                    0
                },
                outline_size_opt: matches!(opts.opt_level, OptLevel::Size | OptLevel::MinSize),
            };
            let hook_ref = mono_hook
                .as_ref()
                .map(|h| h as &dyn wz_arm64::MonoBodyHook);
            let compiled = wz_arm64::compile_module_with_opt_mono_cache_threads_and_nounwind(
                module,
                &ctx,
                opts.opt_level,
                hook_ref,
                threads,
                extern_nounwind,
            )
            .map_err(|e| e.to_string())?;
            let mut functions: Vec<Option<MachineFunctionCode>> =
                vec![None; module.func_index.len()];
            for cf in compiled.functions {
                let line_entries = active_debug
                    .zip(inst_loc_index.as_ref())
                    .map(|(dbg, idx)| {
                        build_line_entries_for_func(
                            dbg,
                            idx,
                            &file_id_map,
                            cf.func,
                            cf.bytes.len() as u32,
                            &cf.inst_offsets,
                        )
                    })
                    .unwrap_or_default();
                functions[cf.func.index()] = Some(MachineFunctionCode {
                    bytes: cf.bytes,
                    align: cf.align,
                    relocs: cf.relocs,
                    unwind: Some(cf.unwind),
                    line_entries,
                    ..MachineFunctionCode::default()
                });
            }
            let mut extra_externs: Vec<SymbolDecl> = compiled
                .helper_externs
                .into_iter()
                .map(|h| {
                    let kind = if h.name == "_tls_index" {
                        SymbolKind::Data
                    } else {
                        SymbolKind::Function
                    };
                    SymbolDecl {
                        id: ObjSymbolId(h.sym.0),
                        name: h.name,
                        linkage: ObjLinkage::External,
                        visibility: ObjVisibility::Default,
                        kind,
                        weak_import: false,
                        verbatim_name: false,
                    }
                })
                .collect();
            for ge in compiled.global_asm_externs {
                extra_externs.push(SymbolDecl {
                    id: ObjSymbolId(ge.sym.0),
                    name: ge.name,
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: true,
                });
            }
            let extra_functions = compiled
                .outlined_functions
                .into_iter()
                .map(|of| {
                    let is_cold_stub = of.name.starts_with("__wz_out_")
                        || (!matches!(opts.opt_level, OptLevel::Size | OptLevel::MinSize)
                            && of.name.starts_with("__wz_epil_"));
                    ObjDefinedFunction {
                        symbol: SymbolDecl {
                            id: ObjSymbolId(of.sym.0),
                            name: of.name,
                            linkage: ObjLinkage::Local,
                            visibility: ObjVisibility::Default,
                            kind: SymbolKind::Function,
                            weak_import: false,
                            verbatim_name: false,
                        },
                        bytes: of.bytes,
                        align: of.align,
                        relocs: of.relocs,
                        unwind: Some(of.unwind),
                        cold: is_cold_stub,
                        address_significant: false,
                        comdat: None,
                        section_override: None,
                        line_entries: Vec::new(),
                        local_vars: Vec::new(),
                    }
                })
                .collect();
            let global_asm_functions = compiled
                .global_asm_functions
                .into_iter()
                .map(|gf| ObjDefinedFunction {
                    symbol: SymbolDecl {
                        id: ObjSymbolId(gf.sym.0),
                        name: gf.name,
                        linkage: gf.linkage,
                        visibility: gf.visibility,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: true,
                    },
                    bytes: gf.bytes,
                    align: gf.align,
                    relocs: gf.relocs,
                    unwind: None,
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                })
                .collect();
            Ok(MachineModuleCode {
                functions,
                extra_externs,
                extra_functions,
                global_asm_functions,
            })
        };
        let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
        let t_codegen = opt_time.then(std::time::Instant::now);
        let mut obj = build_object_module_with_meta(
            module,
            extern_data,
            target,
            opts,
            Some(&gen_code),
            wz_meta,
        )?;
        obj.embedded_wzir = wzir.filter(|b| !b.is_empty()).map(|b| b.to_vec());
        let codegen_ms = t_codegen.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        if let Some(dbg) = active_debug {
            obj.debug_info = Some(build_obj_debug_info(dbg, target));
        }
        let t_obj = opt_time.then(std::time::Instant::now);
        let out = if cfg!(test)
            || std::env::var("WHIZZLER_VERIFY_OBJ")
                .ok()
                .as_deref()
                .is_some_and(wz_runtime::keyword_flag_is_on)
        {
            wz_obj::write_object(target, &obj, &obj.options)
        } else {
            wz_obj::write_object_unchecked(&obj)
        }
        .map_err(|e| format!("wz-obj emission failed: {e}"));
        if let (Some(c_ms), Some(t_obj)) = (codegen_ms, t_obj) {
            let o_ms = t_obj.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  stage:arm64_codegen    {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
                c_ms,
                module.functions.len()
            );
            eprintln!(
                "  stage:wz_obj_write     {:8.3} ms      1 runs  unchanged:    0.000 ms      0 runs",
                o_ms
            );
        }
        if let Some(ref hook) = mono_hook
            && mono_stats_logging_enabled()
        {
            let h = hook.local_hits.load(AtomicOrdering::Relaxed);
            let m = hook.local_misses.load(AtomicOrdering::Relaxed);
            let st = hook.local_stores.load(AtomicOrdering::Relaxed);
            let sk = hook.local_skips.load(AtomicOrdering::Relaxed);
            let total = h + m;
            let rate = if total > 0 {
                (h as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "  mono_cache: hits={h} misses={m} stores={st} skips={sk} ({rate:.1}% hit rate)"
            );
        }
        out
    }
}

impl CodegenEmitter for Arm64Emitter {
    fn name(&self) -> &'static str {
        "wz-arm64"
    }

    fn identity(&self) -> String {
        format!("{}/v1", self.name())
    }

    fn consumes_debug_vars(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_with_debug(
            module,
            &FxHashSet::default(),
            None,
            None,
            target,
            opts,
            1,
            None,
            None,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, None, None, 1)
    }

    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, None, threads)
    }

    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_and_patchable(
            module, target, opts, wzir, mono, threads, true,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_and_patchable(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
            module,
            target,
            opts,
            wzir,
            mono,
            threads,
            patchable_o0,
            None,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            true,
            patchable_o0,
            extern_nounwind,
        )
    }
}

/// The `wz-x86_64` machine-code emitter (default for `x86_64-pc-windows-msvc`,
/// `x86_64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`, and `x86_64-apple-darwin`).
///
/// Shares symbol/data/extern mapping with [`WzIrObjectEmitter`] through
/// [`build_object_module_with_options`]; function bodies come from
/// [`wz_x86_64::compile_module`]. Anything the backend does not implement yet
/// fails closed with `wz-x86_64: unsupported <op> (planned)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct X86_64Emitter;

/// Session-level metadata forwarded into `X86_64Emitter` for post-opt `WFC6_NS_MONO_BODY`
/// cross-crate caching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoEmitInfo {
    pub build_id: [u8; 32],
    pub cpu_tune: String,
    pub reloc_model: String,
    pub unwind_model: String,
}

#[derive(Default)]
struct MonoStats {
    hits: AtomicU64,
    misses: AtomicU64,
    stores: AtomicU64,
    skips: AtomicU64,
}

static GLOBAL_MONO_STATS: MonoStats = MonoStats {
    hits: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    stores: AtomicU64::new(0),
    skips: AtomicU64::new(0),
};

/// Returns cumulative `(hits, misses, stores, skips)` for the post-opt `WFC6_NS_MONO_BODY` cache.
pub fn mono_cache_stats() -> (u64, u64, u64, u64) {
    (
        GLOBAL_MONO_STATS.hits.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.misses.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.stores.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.skips.load(AtomicOrdering::Relaxed),
    )
}

/// Resets cumulative process-wide `WFC6_NS_MONO_BODY` counters.
pub fn reset_mono_cache_stats() {
    GLOBAL_MONO_STATS.hits.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.misses.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.stores.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.skips.store(0, AtomicOrdering::Relaxed);
}

fn mono_stats_logging_enabled() -> bool {
    let flag_on = |name: &str| {
        std::env::var_os(name).is_some_and(|v| {
            wz_runtime::keyword_flag_is_on(&v.to_string_lossy())
        })
    };
    flag_on("WHIZZLER_MONO_STATS")
        || flag_on("WHIZZLER_GENERIC_CACHE_STATS")
        || flag_on("WHIZZLER_OPT_TIME")
}

fn is_mono_cache_enabled_with(
    disable: Option<&str>,
    generic_cache: Option<&str>,
    enable_mono: Option<&str>,
) -> bool {
    if disable.is_some_and(wz_runtime::keyword_flag_is_on) {
        return false;
    }
    if generic_cache.is_some_and(wz_runtime::keyword_flag_is_off) {
        return false;
    }
    match enable_mono {
        Some(v) => wz_runtime::keyword_flag_default_on(v),
        None => true,
    }
}

fn is_mono_cache_enabled() -> bool {
    let disable = std::env::var("WHIZZLER_DISABLE_CACHE").ok();
    let generic_cache = std::env::var("WHIZZLER_GENERIC_CACHE").ok();
    let enable_mono = std::env::var("WHIZZLER_ENABLE_MONO_CACHE").ok();
    is_mono_cache_enabled_with(
        disable.as_deref(),
        generic_cache.as_deref(),
        enable_mono.as_deref(),
    )
}

/// At `-O0`, disable `mono_cache` by default (avoiding canonicalize/BLAKE3/cache-lock
/// overhead on cold debug builds) unless `WHIZZLER_ENABLE_MONO_CACHE=1` is explicitly set.
fn is_mono_cache_enabled_for(opt_level: OptLevel) -> bool {
    if !is_mono_cache_enabled() {
        return false;
    }
    if opt_level == OptLevel::None {
        return std::env::var("WHIZZLER_ENABLE_MONO_CACHE")
            .ok()
            .as_deref()
            .is_some_and(wz_runtime::keyword_flag_is_on);
    }
    true
}

macro_rules! map_reloc_kinds {
    ($( $fam:ident => { $($variant:ident),+ $(,)? } ),+ $(,)?) => {
        fn reloc_kind_to_wire(kind: RelocKind) -> WireRelocKind {
            match kind {
                $($(RelocKind::$variant => WireRelocKind::$variant,)+)+
            }
        }

        fn wire_to_reloc_kind(kind: WireRelocKind) -> RelocKind {
            match kind {
                $($(WireRelocKind::$variant => RelocKind::$variant,)+)+
            }
        }
    };
}

map_reloc_kinds!(
    abs => { Subtractor64, Abs64, Abs32, Abs32Signed },
    x86_64 => {
        PcRel32, PcRel32Off1, PcRel32Off2, PcRel32Off3, PcRel32Off4, PcRel32Off5,
        CallRel32, GotPcRel32, GotPcRelX32, GotLoadPcRel32,
        TlsGdX86, TlsIeX86, TlsLeX86, TlsTlvX86,
    },
    arm64 => {
        Arm64Branch26, Arm64Call26, Arm64Page21, Arm64PageOff12,
        Arm64PageOff12LdSt1, Arm64PageOff12LdSt2, Arm64PageOff12LdSt4,
        Arm64PageOff12LdSt8, Arm64PageOff12LdSt16,
        Arm64GotLoadPage21, Arm64GotLoadPageOff12, Arm64PointerToGot,
        Arm64TlsGdPage21, Arm64TlsGdPageOff12, Arm64TlsGdAddLo12, Arm64TlsGdCall,
        Arm64TlsIePage21, Arm64TlsIePageOff12, Arm64TlsLeHi12, Arm64TlsLeLo12,
        Arm64TlvpLoadPage21, Arm64TlvpLoadPageOff12,
    },
    coff => {
        CoffRel32, CoffRel32Off1, CoffRel32Off2, CoffRel32Off3, CoffRel32Off4, CoffRel32Off5,
        CoffAddr64, CoffAddr32Nb, CoffSecRel, CoffSection,
        CoffArm64Branch26, CoffArm64PageBaseRel21,
        CoffArm64PageOffset12A, CoffArm64PageOffset12L,
    },
);

/// Minimum IR instruction count for `mono_cache` canonicalization/store at `-O0`
/// unless `WHIZZLER_ENABLE_MONO_CACHE=1` is explicitly set. Skipping tiny `-O0`
/// getters/drop-glue avoids `CfgInfo` + canonicalize + BLAKE3 + cache-lock overhead
/// while still caching large duplicated generics.
const MONO_CACHE_O0_MIN_INSTS: usize = 24;

fn mono_cache_min_insts(opt_level: OptLevel) -> usize {
    if opt_level != OptLevel::None {
        return 0;
    }
    if std::env::var("WHIZZLER_ENABLE_MONO_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return 0;
    }
    MONO_CACHE_O0_MIN_INSTS
}

struct WzMonoBodyHook<'a> {
    cache: &'a ContentCache,
    info: &'a MonoEmitInfo,
    target: TargetSpec,
    opt_level: OptLevel,
    min_insts: usize,
    /// Per-`FuncId` ARM64 `nounwind` bitvec matching `wz_arm64::compute_nounwind_by_func_id`
    /// (covering both transitively proved local callees and `extern_nounwind` with `_`-stripping).
    /// Folded per canonical `ConcreteSymbolKind::Func` binding (plus `func.id` itself) into
    /// `WFC6_NS_MONO_BODY` keys so cached LSDAs never go stale across callee unwind changes.
    arm64_nounwind_by_fid: Option<Vec<bool>>,
    local_hits: AtomicU64,
    local_misses: AtomicU64,
    local_stores: AtomicU64,
    local_skips: AtomicU64,
}

impl<'a> WzMonoBodyHook<'a> {
    fn canonicalize(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> Option<mono_cache::CanonicalFunction> {
        if func.insts.len() < self.min_insts {
            return None;
        }
        let debug_mode = if sym_ctx.emit_debug {
            DebugInfoMode::LineTablesOnly
        } else {
            DebugInfoMode::None
        };
        let ctx = MonoCacheContext {
            compiler_fingerprint: &self.info.build_id,
            target: self.target,
            cpu_tune: &self.info.cpu_tune,
            opt_level: self.opt_level,
            reloc_model: &self.info.reloc_model,
            unwind_model: &self.info.unwind_model,
            debug_mode,
            source_span_hash: None,
            post_opt: true,
            patchable_min_prefix: sym_ctx.patchable_min_prefix,
            pic: sym_ctx.pic,
            extern_data: sym_ctx.extern_data,
            fn_align_override: None,
        };
        let mut canon = mono_cache::canonicalize_defined_function(sym_ctx.module, func, &ctx)?;
        if let Some(nw_bits) = self.arm64_nounwind_by_fid.as_deref() {
            canon.cache_key =
                fold_arm64_nounwind_bits(canon.cache_key, func.id, &canon.bindings, nw_bits);
        }
        Some(canon)
    }

    fn classify_sym(
        sym_id: ObjSymbolId,
        self_sym: wz_x86_64::SymRef,
        is_funclet: bool,
        funclet_syms: &FxHashMap<u32, u32>,
        ext_sym_to_ord: &FxHashMap<u32, u32>,
        helper_sym_to_name: &FxHashMap<u32, &'static str>,
    ) -> Option<RelocTarget> {
        let is_helper = helper_sym_to_name.contains_key(&sym_id.0);
        if sym_id.0 == self_sym.0 {
            if is_helper {
                return None;
            }
            return Some(if is_funclet {
                RelocTarget::SelfParent
            } else {
                RelocTarget::SelfFunc
            });
        }
        if let Some(&fi) = funclet_syms.get(&sym_id.0) {
            return Some(RelocTarget::Funclet(fi));
        }
        if let Some(&ord) = ext_sym_to_ord.get(&sym_id.0) {
            // `ModuleInfo::new` assigns any IR symbol whose name matches a `RUNTIME_HELPERS`
            // entry the same `SymRef`; fail closed so an implicit helper reloc can never be
            // misclassified as `ExtRef(ord)` and rebound to a different callee across crates.
            if is_helper {
                return None;
            }
            return Some(RelocTarget::ExtRef(ord));
        }
        if let Some(&name) = helper_sym_to_name.get(&sym_id.0) {
            return Some(RelocTarget::RuntimeHelper(name.to_owned()));
        }
        None
    }

    fn resolve_target(
        target: &RelocTarget,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func_id: wz_ir::FuncId,
        bindings: &[mono_cache::ConcreteSymbol],
        funclet_syms: &[wz_x86_64::SymRef],
    ) -> Option<ObjSymbolId> {
        match target {
            RelocTarget::None | RelocTarget::ConstPool(_) => None,
            RelocTarget::SelfFunc | RelocTarget::SelfParent => {
                sym_ctx.func_syms.get(func_id.index()).map(|s| ObjSymbolId(s.0))
            }
            RelocTarget::Funclet(fi) => funclet_syms.get(*fi as usize).map(|s| ObjSymbolId(s.0)),
            RelocTarget::ExtRef(ord) => match bindings.get(*ord as usize)?.kind {
                ConcreteSymbolKind::Func(fid) => {
                    sym_ctx.func_syms.get(fid.index()).map(|s| ObjSymbolId(s.0))
                }
                ConcreteSymbolKind::Data(did) => {
                    sym_ctx.data_syms.get(did.index()).map(|s| ObjSymbolId(s.0))
                }
            },
            RelocTarget::RuntimeHelper(name) => sym_ctx
                .helpers
                .iter()
                .find(|h| h.name == name.as_str())
                .map(|h| ObjSymbolId(h.sym.0)),
        }
    }

    fn extract_unwind(
        unwind: &wz_obj::UnwindRecord,
        classify: &impl Fn(ObjSymbolId) -> Option<RelocTarget>,
    ) -> Option<CachedUnwind> {
        match unwind {
            wz_obj::UnwindRecord::Win64Unwind {
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
            } => {
                let c_codes = codes
                    .iter()
                    .map(|c| {
                        let (prolog_offset, op) = match *c {
                            wz_obj::Win64UnwindCode::PushNonVol { prolog_offset, reg } => {
                                (prolog_offset, CachedWin64UnwindOp::PushNonVol(reg))
                            }
                            wz_obj::Win64UnwindCode::AllocLarge { prolog_offset, size } => {
                                (prolog_offset, CachedWin64UnwindOp::AllocLarge(size))
                            }
                            wz_obj::Win64UnwindCode::AllocSmall { prolog_offset, size } => {
                                (prolog_offset, CachedWin64UnwindOp::AllocSmall(size))
                            }
                            wz_obj::Win64UnwindCode::SetFpReg { prolog_offset } => {
                                (prolog_offset, CachedWin64UnwindOp::SetFpReg)
                            }
                            wz_obj::Win64UnwindCode::SaveNonVol {
                                prolog_offset,
                                reg,
                                stack_offset,
                            } => (
                                prolog_offset,
                                CachedWin64UnwindOp::SaveNonVol { reg, stack_offset },
                            ),
                            wz_obj::Win64UnwindCode::SaveNonVolFar {
                                prolog_offset,
                                reg,
                                stack_offset,
                            } => (
                                prolog_offset,
                                CachedWin64UnwindOp::SaveNonVolFar { reg, stack_offset },
                            ),
                            wz_obj::Win64UnwindCode::SaveXmm128 {
                                prolog_offset,
                                reg,
                                stack_offset,
                            } => (
                                prolog_offset,
                                CachedWin64UnwindOp::SaveXmm128 { reg, stack_offset },
                            ),
                            wz_obj::Win64UnwindCode::SaveXmm128Far {
                                prolog_offset,
                                reg,
                                stack_offset,
                            } => (
                                prolog_offset,
                                CachedWin64UnwindOp::SaveXmm128Far { reg, stack_offset },
                            ),
                            wz_obj::Win64UnwindCode::PushMachFrame {
                                prolog_offset,
                                error_code,
                            } => (
                                prolog_offset,
                                CachedWin64UnwindOp::PushMachFrame(error_code),
                            ),
                        };
                        CachedWin64UnwindCode { prolog_offset, op }
                    })
                    .collect();
                let c_handler = match handler {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                };
                let c_chained = match chained_parent {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                };
                let c_seh = match seh_func_info {
                    None => None,
                    Some(info) => {
                        let mut unwind_map = Vec::with_capacity(info.unwind_map.len());
                        for u in &info.unwind_map {
                            let action = match u.action {
                                None => None,
                                Some(sym) => Some(classify(sym)?),
                            };
                            unwind_map.push(CachedMsvcUnwindMapEntry {
                                to_state: u.to_state,
                                action,
                            });
                        }
                        let mut try_blocks = Vec::with_capacity(info.try_blocks.len());
                        for tb in &info.try_blocks {
                            let mut handlers = Vec::with_capacity(tb.handlers.len());
                            for h in &tb.handlers {
                                let type_desc = match h.type_desc {
                                    None => None,
                                    Some(sym) => Some(classify(sym)?),
                                };
                                let catch_handler = classify(h.catch_handler)?;
                                handlers.push(CachedMsvcHandlerType {
                                    adjectives: h.adjectives,
                                    type_desc,
                                    catch_obj_disp: h.catch_obj_disp,
                                    catch_handler,
                                    disp_frame: h.disp_frame,
                                });
                            }
                            try_blocks.push(CachedMsvcTryBlockMapEntry {
                                try_low: tb.try_low,
                                try_high: tb.try_high,
                                catch_high: tb.catch_high,
                                handlers,
                            });
                        }
                        let ip_to_state = info
                            .ip_to_state
                            .iter()
                            .map(|ip| CachedMsvcIpToStateEntry {
                                ip_offset: ip.ip_offset,
                                state: ip.state,
                            })
                            .collect();
                        Some(CachedMsvcSehFuncInfo {
                            magic_number: info.magic_number,
                            max_state: info.max_state,
                            unwind_map,
                            try_blocks,
                            ip_to_state,
                            disp_unwind_help: info.disp_unwind_help,
                            eh_flags: info.eh_flags,
                        })
                    }
                };
                Some(CachedUnwind::Win64 {
                    prolog_size: *prolog_size,
                    frame_reg: *frame_reg,
                    frame_offset: *frame_offset,
                    codes: c_codes,
                    handler: c_handler,
                    eh_handler: *eh_handler,
                    unwind_handler: *unwind_handler,
                    seh_func_info: c_seh,
                    chained_parent: c_chained,
                })
            }
            wz_obj::UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            } => Some(CachedUnwind::DwarfCfi {
                cfi_ops: Self::extract_cfi_ops(cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::extract_itanium_lsda(l, classify)?),
                },
                personality: match personality {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
            }),
            wz_obj::UnwindRecord::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => Some(CachedUnwind::MachoCompact {
                encoding: *encoding,
                fallback_cfi: fallback_cfi.as_deref().map(Self::extract_cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::extract_itanium_lsda(l, classify)?),
                },
                personality: match personality {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
            }),
            wz_obj::UnwindRecord::WinArm64Unwind { .. } => None,
        }
    }

    fn extract_cfi_ops(ops: &[wz_obj::CfiOp]) -> Vec<CachedCfiOp> {
        ops.iter()
            .map(|op| match *op {
                wz_obj::CfiOp::AdvanceLoc(d) => CachedCfiOp::AdvanceLoc(d),
                wz_obj::CfiOp::DefCfa { reg, offset } => CachedCfiOp::DefCfa { reg, offset },
                wz_obj::CfiOp::DefCfaRegister(r) => CachedCfiOp::DefCfaRegister(r),
                wz_obj::CfiOp::DefCfaOffset(o) => CachedCfiOp::DefCfaOffset(o),
                wz_obj::CfiOp::Offset { reg, offset } => CachedCfiOp::Offset { reg, offset },
                wz_obj::CfiOp::Restore(r) => CachedCfiOp::Restore(r),
                wz_obj::CfiOp::RememberState => CachedCfiOp::RememberState,
                wz_obj::CfiOp::RestoreState => CachedCfiOp::RestoreState,
                wz_obj::CfiOp::SameValue(r) => CachedCfiOp::SameValue(r),
                wz_obj::CfiOp::Undefined(r) => CachedCfiOp::Undefined(r),
                wz_obj::CfiOp::Register { reg, target_reg } => {
                    CachedCfiOp::Register { reg, target_reg }
                }
                wz_obj::CfiOp::NegateRaState => CachedCfiOp::NegateRaState,
            })
            .collect()
    }

    fn rebuild_cfi_ops(ops: &[CachedCfiOp]) -> Vec<wz_obj::CfiOp> {
        ops.iter()
            .map(|op| match *op {
                CachedCfiOp::AdvanceLoc(d) => wz_obj::CfiOp::AdvanceLoc(d),
                CachedCfiOp::DefCfa { reg, offset } => wz_obj::CfiOp::DefCfa { reg, offset },
                CachedCfiOp::DefCfaRegister(r) => wz_obj::CfiOp::DefCfaRegister(r),
                CachedCfiOp::DefCfaOffset(o) => wz_obj::CfiOp::DefCfaOffset(o),
                CachedCfiOp::Offset { reg, offset } => wz_obj::CfiOp::Offset { reg, offset },
                CachedCfiOp::Restore(r) => wz_obj::CfiOp::Restore(r),
                CachedCfiOp::RememberState => wz_obj::CfiOp::RememberState,
                CachedCfiOp::RestoreState => wz_obj::CfiOp::RestoreState,
                CachedCfiOp::SameValue(r) => wz_obj::CfiOp::SameValue(r),
                CachedCfiOp::Undefined(r) => wz_obj::CfiOp::Undefined(r),
                CachedCfiOp::Register { reg, target_reg } => {
                    wz_obj::CfiOp::Register { reg, target_reg }
                }
                CachedCfiOp::NegateRaState => wz_obj::CfiOp::NegateRaState,
            })
            .collect()
    }

    fn extract_itanium_lsda(
        lsda: &wz_obj::ItaniumLsda,
        classify: &impl Fn(ObjSymbolId) -> Option<RelocTarget>,
    ) -> Option<CachedItaniumLsda> {
        let mut type_table = Vec::with_capacity(lsda.type_table.len());
        for entry in &lsda.type_table {
            type_table.push(match entry {
                None => None,
                Some(sym) => Some(classify(*sym)?),
            });
        }
        Some(CachedItaniumLsda {
            call_sites: lsda
                .call_sites
                .iter()
                .map(|cs| CachedItaniumCallSite {
                    start: cs.start,
                    length: cs.length,
                    landing_pad: cs.landing_pad,
                    action: cs.action,
                })
                .collect(),
            actions: lsda
                .actions
                .iter()
                .map(|a| CachedItaniumAction {
                    type_filter: a.type_filter,
                    next_disp: a.next_disp,
                })
                .collect(),
            type_table,
            filter_table: lsda.filter_table.clone(),
        })
    }

    fn rebuild_itanium_lsda(
        lsda: &CachedItaniumLsda,
        resolve: &impl Fn(&RelocTarget) -> Option<ObjSymbolId>,
    ) -> Option<wz_obj::ItaniumLsda> {
        let mut type_table = Vec::with_capacity(lsda.type_table.len());
        for entry in &lsda.type_table {
            type_table.push(match entry {
                None => None,
                Some(t) => Some(resolve(t)?),
            });
        }
        Some(wz_obj::ItaniumLsda {
            call_sites: lsda
                .call_sites
                .iter()
                .map(|cs| wz_obj::ItaniumCallSite {
                    start: cs.start,
                    length: cs.length,
                    landing_pad: cs.landing_pad,
                    action: cs.action,
                })
                .collect(),
            actions: lsda
                .actions
                .iter()
                .map(|a| wz_obj::ItaniumAction {
                    type_filter: a.type_filter,
                    next_disp: a.next_disp,
                })
                .collect(),
            type_table,
            filter_table: lsda.filter_table.clone(),
        })
    }

    fn rebuild_unwind(
        unwind: &CachedUnwind,
        resolve: &impl Fn(&RelocTarget) -> Option<ObjSymbolId>,
    ) -> Option<wz_obj::UnwindRecord> {
        match unwind {
            CachedUnwind::Win64 {
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
            } => {
                let r_codes = codes
                    .iter()
                    .map(|c| {
                        let prolog_offset = c.prolog_offset;
                        match c.op {
                            CachedWin64UnwindOp::PushNonVol(reg) => {
                                wz_obj::Win64UnwindCode::PushNonVol { prolog_offset, reg }
                            }
                            CachedWin64UnwindOp::AllocLarge(size) => {
                                wz_obj::Win64UnwindCode::AllocLarge { prolog_offset, size }
                            }
                            CachedWin64UnwindOp::AllocSmall(size) => {
                                wz_obj::Win64UnwindCode::AllocSmall { prolog_offset, size }
                            }
                            CachedWin64UnwindOp::SetFpReg => {
                                wz_obj::Win64UnwindCode::SetFpReg { prolog_offset }
                            }
                            CachedWin64UnwindOp::SaveNonVol { reg, stack_offset } => {
                                wz_obj::Win64UnwindCode::SaveNonVol {
                                    prolog_offset,
                                    reg,
                                    stack_offset,
                                }
                            }
                            CachedWin64UnwindOp::SaveNonVolFar { reg, stack_offset } => {
                                wz_obj::Win64UnwindCode::SaveNonVolFar {
                                    prolog_offset,
                                    reg,
                                    stack_offset,
                                }
                            }
                            CachedWin64UnwindOp::SaveXmm128 { reg, stack_offset } => {
                                wz_obj::Win64UnwindCode::SaveXmm128 {
                                    prolog_offset,
                                    reg,
                                    stack_offset,
                                }
                            }
                            CachedWin64UnwindOp::SaveXmm128Far { reg, stack_offset } => {
                                wz_obj::Win64UnwindCode::SaveXmm128Far {
                                    prolog_offset,
                                    reg,
                                    stack_offset,
                                }
                            }
                            CachedWin64UnwindOp::PushMachFrame(error_code) => {
                                wz_obj::Win64UnwindCode::PushMachFrame {
                                    prolog_offset,
                                    error_code,
                                }
                            }
                        }
                    })
                    .collect();
                let r_handler = match handler {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                };
                let r_chained = match chained_parent {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                };
                let r_seh = match seh_func_info {
                    None => None,
                    Some(info) => {
                        let mut unwind_map = Vec::with_capacity(info.unwind_map.len());
                        for u in &info.unwind_map {
                            let action = match &u.action {
                                None => None,
                                Some(t) => Some(resolve(t)?),
                            };
                            unwind_map.push(wz_obj::MsvcUnwindMapEntry {
                                to_state: u.to_state,
                                action,
                            });
                        }
                        let mut try_blocks = Vec::with_capacity(info.try_blocks.len());
                        for tb in &info.try_blocks {
                            let mut handlers = Vec::with_capacity(tb.handlers.len());
                            for h in &tb.handlers {
                                let type_desc = match &h.type_desc {
                                    None => None,
                                    Some(t) => Some(resolve(t)?),
                                };
                                let catch_handler = resolve(&h.catch_handler)?;
                                handlers.push(wz_obj::MsvcHandlerType {
                                    adjectives: h.adjectives,
                                    type_desc,
                                    catch_obj_disp: h.catch_obj_disp,
                                    catch_handler,
                                    disp_frame: h.disp_frame,
                                });
                            }
                            try_blocks.push(wz_obj::MsvcTryBlockMapEntry {
                                try_low: tb.try_low,
                                try_high: tb.try_high,
                                catch_high: tb.catch_high,
                                handlers,
                            });
                        }
                        let ip_to_state = info
                            .ip_to_state
                            .iter()
                            .map(|ip| wz_obj::MsvcIpToStateEntry {
                                ip_offset: ip.ip_offset,
                                state: ip.state,
                            })
                            .collect();
                        Some(wz_obj::MsvcSehFuncInfo {
                            magic_number: info.magic_number,
                            max_state: info.max_state,
                            unwind_map,
                            try_blocks,
                            ip_to_state,
                            disp_unwind_help: info.disp_unwind_help,
                            eh_flags: info.eh_flags,
                        })
                    }
                };
                Some(wz_obj::UnwindRecord::Win64Unwind {
                    prolog_size: *prolog_size,
                    frame_reg: *frame_reg,
                    frame_offset: *frame_offset,
                    codes: r_codes,
                    handler: r_handler,
                    eh_handler: *eh_handler,
                    unwind_handler: *unwind_handler,
                    seh_func_info: r_seh,
                    chained_parent: r_chained,
                })
            }
            CachedUnwind::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            } => Some(wz_obj::UnwindRecord::DwarfCfi {
                cfi_ops: Self::rebuild_cfi_ops(cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::rebuild_itanium_lsda(l, resolve)?),
                },
                personality: match personality {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
            }),
            CachedUnwind::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => Some(wz_obj::UnwindRecord::MachoCompact {
                encoding: *encoding,
                fallback_cfi: fallback_cfi.as_deref().map(Self::rebuild_cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::rebuild_itanium_lsda(l, resolve)?),
                },
                personality: match personality {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
            }),
            CachedUnwind::None | CachedUnwind::RawBytes(_) => None,
        }
    }
}

impl wz_x86_64::MonoBodyHook for WzMonoBodyHook<'_> {
    fn lookup(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        alloc_sym: &mut dyn FnMut() -> wz_x86_64::SymRef,
    ) -> wz_x86_64::MonoLookup<(wz_x86_64::CompiledFunction, Vec<wz_x86_64::CompiledFunclet>)> {
        let Some(canon) = self.canonicalize(sym_ctx, func) else {
            self.local_skips.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.skips.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_x86_64::MonoLookup::Miss(None);
        };
        let Some(body) = mono_cache::lookup_mono_body(self.cache, &canon.cache_key) else {
            self.local_misses.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.misses.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut funclet_syms = Vec::with_capacity(body.funclets.len());
        for _ in 0..body.funclets.len() {
            funclet_syms.push(alloc_sym());
        }
        let resolve = |t: &RelocTarget| {
            Self::resolve_target(t, sym_ctx, func.id, &canon.bindings, &funclet_syms)
        };

        let mut relocs = Vec::with_capacity(body.relocs.len());
        for r in &body.relocs {
            let Some(symbol) = resolve(&r.target) else {
                return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol,
                kind: wire_to_reloc_kind(r.kind),
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::rebuild_unwind(&body.unwind, &resolve) else {
            return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut inst_offsets = Vec::with_capacity(body.inst_offsets.len());
        if sym_ctx.emit_debug {
            for &(canon_idx, byte_off) in &body.inst_offsets {
                let Some(&raw_iid) = canon.canon_inst_ids.get(canon_idx as usize) else {
                    return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                inst_offsets.push((raw_iid, byte_off));
            }
        }

        let safe_fn_name = func.name.replace('\0', "_");
        let mut funclets = Vec::with_capacity(body.funclets.len());
        for (idx, fl) in body.funclets.iter().enumerate() {
            let mut fl_relocs = Vec::with_capacity(fl.relocs.len());
            for r in &fl.relocs {
                let Some(symbol) = resolve(&r.target) else {
                    return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                fl_relocs.push(ObjRelocation {
                    offset: r.offset,
                    symbol,
                    kind: wire_to_reloc_kind(r.kind),
                    addend: r.addend,
                });
            }
            let Some(fl_unwind) = Self::rebuild_unwind(&fl.unwind, &resolve) else {
                return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            let name = if fl.is_catch {
                format!("?catch${idx}@0@{safe_fn_name}")
            } else {
                format!("?dtor${idx}@0@{safe_fn_name}")
            };
            funclets.push(wz_x86_64::CompiledFunclet {
                sym: funclet_syms[idx],
                name,
                bytes: fl.code_bytes.clone(),
                relocs: fl_relocs,
                align: fl.align,
                unwind: fl_unwind,
                section_override: fl.section_override.clone(),
            });
        }

        self.local_hits.fetch_add(1, AtomicOrdering::Relaxed);
        GLOBAL_MONO_STATS.hits.fetch_add(1, AtomicOrdering::Relaxed);
        wz_x86_64::MonoLookup::Hit((
            wz_x86_64::CompiledFunction {
                func: func.id,
                bytes: body.code_bytes,
                relocs,
                align: body.align,
                unwind,
                inst_offsets,
            },
            funclets,
        ))
    }

    fn store(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_x86_64::CompiledFunction,
        funclets: &[wz_x86_64::CompiledFunclet],
        miss_token: Box<dyn std::any::Any>,
    ) {
        let Ok(canon) = miss_token.downcast::<mono_cache::CanonicalFunction>() else {
            return;
        };
        let Some(&self_sym) = sym_ctx.func_syms.get(func.id.index()) else {
            return;
        };

        let mut funclet_syms: FxHashMap<u32, u32> = FxHashMap::default();
        for (idx, fl) in funclets.iter().enumerate() {
            funclet_syms.insert(fl.sym.0, idx as u32);
        }
        let mut ext_sym_to_ord: FxHashMap<u32, u32> = FxHashMap::default();
        for (ord, b) in canon.bindings.iter().enumerate() {
            let sym_opt = match b.kind {
                ConcreteSymbolKind::Func(fid) if fid == func.id => None,
                ConcreteSymbolKind::Func(fid) => sym_ctx.func_syms.get(fid.index()),
                ConcreteSymbolKind::Data(did) => sym_ctx.data_syms.get(did.index()),
            };
            if let Some(s) = sym_opt {
                ext_sym_to_ord.entry(s.0).or_insert(ord as u32);
            }
        }
        let mut helper_sym_to_name: FxHashMap<u32, &'static str> = FxHashMap::default();
        for h in sym_ctx.helpers {
            helper_sym_to_name.entry(h.sym.0).or_insert(h.name);
        }

        let classify_parent = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                self_sym,
                false,
                &funclet_syms,
                &ext_sym_to_ord,
                &helper_sym_to_name,
            )
        };
        let classify_funclet = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                self_sym,
                true,
                &funclet_syms,
                &ext_sym_to_ord,
                &helper_sym_to_name,
            )
        };

        let mut relocs = Vec::with_capacity(compiled.relocs.len());
        for r in &compiled.relocs {
            let Some(target) = classify_parent(r.symbol) else {
                return;
            };
            relocs.push(RelocTemplate {
                offset: r.offset,
                kind: reloc_kind_to_wire(r.kind),
                target,
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::extract_unwind(&compiled.unwind, &classify_parent) else {
            return;
        };

        let mut c_funclets = Vec::with_capacity(funclets.len());
        for fl in funclets {
            let is_catch = fl.name.starts_with("?catch$");
            let mut fl_relocs = Vec::with_capacity(fl.relocs.len());
            for r in &fl.relocs {
                let Some(target) = classify_funclet(r.symbol) else {
                    return;
                };
                fl_relocs.push(RelocTemplate {
                    offset: r.offset,
                    kind: reloc_kind_to_wire(r.kind),
                    target,
                    addend: r.addend,
                });
            }
            let Some(fl_unwind) = Self::extract_unwind(&fl.unwind, &classify_funclet) else {
                return;
            };
            c_funclets.push(CachedFunclet {
                is_catch,
                code_bytes: fl.bytes.clone(),
                align: fl.align,
                relocs: fl_relocs,
                unwind: fl_unwind,
                section_override: fl.section_override.clone(),
            });
        }

        let mut inst_offsets = Vec::new();
        if sym_ctx.emit_debug {
            let mut raw_to_canon: FxHashMap<u32, u32> = FxHashMap::default();
            for (cidx, &raw) in canon.canon_inst_ids.iter().enumerate() {
                raw_to_canon.insert(raw, cidx as u32);
            }
            inst_offsets.reserve(compiled.inst_offsets.len());
            for &(raw_iid, byte_off) in &compiled.inst_offsets {
                let Some(&cidx) = raw_to_canon.get(&raw_iid) else {
                    return;
                };
                inst_offsets.push((cidx, byte_off));
            }
        }

        let body = CachedMachineBody {
            code_bytes: compiled.bytes.clone(),
            align: compiled.align,
            relocs,
            unwind,
            funclets: c_funclets,
            inst_offsets,
        };
        if mono_cache::store_mono_body(self.cache, &canon.cache_key, &body).is_ok() {
            self.local_stores.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.stores.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
}

impl WzMonoBodyHook<'_> {
    fn canonicalize_arm64(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> Option<mono_cache::CanonicalFunction> {
        if func.insts.len() < self.min_insts {
            return None;
        }
        let debug_mode = if sym_ctx.emit_debug {
            DebugInfoMode::LineTablesOnly
        } else {
            DebugInfoMode::None
        };
        let ctx = MonoCacheContext {
            compiler_fingerprint: &self.info.build_id,
            target: self.target,
            cpu_tune: &self.info.cpu_tune,
            opt_level: self.opt_level,
            reloc_model: &self.info.reloc_model,
            unwind_model: &self.info.unwind_model,
            debug_mode,
            source_span_hash: None,
            post_opt: true,
            patchable_min_prefix: sym_ctx.patchable_min_prefix,
            pic: sym_ctx.pic,
            extern_data: sym_ctx.extern_data,
            fn_align_override: None,
        };
        let mut canon = mono_cache::canonicalize_defined_function(sym_ctx.module, func, &ctx)?;
        if let Some(nw_bits) = self.arm64_nounwind_by_fid.as_deref() {
            canon.cache_key =
                fold_arm64_nounwind_bits(canon.cache_key, func.id, &canon.bindings, nw_bits);
        }
        Some(canon)
    }

    fn resolve_target_arm64(
        target: &RelocTarget,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func_id: wz_ir::FuncId,
        bindings: &[mono_cache::ConcreteSymbol],
    ) -> Option<ObjSymbolId> {
        match target {
            RelocTarget::None | RelocTarget::ConstPool(_) | RelocTarget::Funclet(_) => None,
            RelocTarget::SelfFunc | RelocTarget::SelfParent => {
                sym_ctx.func_syms.get(func_id.index()).map(|s| ObjSymbolId(s.0))
            }
            RelocTarget::ExtRef(ord) => match bindings.get(*ord as usize)?.kind {
                ConcreteSymbolKind::Func(fid) => {
                    sym_ctx.func_syms.get(fid.index()).map(|s| ObjSymbolId(s.0))
                }
                ConcreteSymbolKind::Data(did) => {
                    sym_ctx.data_syms.get(did.index()).map(|s| ObjSymbolId(s.0))
                }
            },
            RelocTarget::RuntimeHelper(name) => {
                if name.as_str() == "__wz_copy_dyn_32" {
                    sym_ctx.copy_dyn_32_sym.map(|s| ObjSymbolId(s.0))
                } else {
                    sym_ctx
                        .helpers
                        .iter()
                        .find(|h| h.name == name.as_str())
                        .map(|h| ObjSymbolId(h.sym.0))
                }
            }
        }
    }
}

impl wz_arm64::MonoBodyHook for WzMonoBodyHook<'_> {
    fn lookup(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> wz_arm64::MonoLookup<wz_arm64::CompiledFunction> {
        let Some(canon) = self.canonicalize_arm64(sym_ctx, func) else {
            self.local_skips.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.skips.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_arm64::MonoLookup::Miss(None);
        };
        let Some(body) = mono_cache::lookup_mono_body(self.cache, &canon.cache_key) else {
            self.local_misses.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.misses.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        };
        if !body.funclets.is_empty() {
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        }

        let resolve =
            |t: &RelocTarget| Self::resolve_target_arm64(t, sym_ctx, func.id, &canon.bindings);

        let mut relocs = Vec::with_capacity(body.relocs.len());
        for r in &body.relocs {
            let Some(symbol) = resolve(&r.target) else {
                return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol,
                kind: wire_to_reloc_kind(r.kind),
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::rebuild_unwind(&body.unwind, &resolve) else {
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut inst_offsets = Vec::with_capacity(body.inst_offsets.len());
        if sym_ctx.emit_debug {
            for &(canon_idx, byte_off) in &body.inst_offsets {
                let Some(&raw_iid) = canon.canon_inst_ids.get(canon_idx as usize) else {
                    return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                inst_offsets.push((raw_iid, byte_off));
            }
        }

        self.local_hits.fetch_add(1, AtomicOrdering::Relaxed);
        GLOBAL_MONO_STATS.hits.fetch_add(1, AtomicOrdering::Relaxed);
        wz_arm64::MonoLookup::Hit(wz_arm64::CompiledFunction {
            func: func.id,
            bytes: body.code_bytes,
            relocs,
            align: body.align,
            unwind,
            inst_offsets,
        })
    }

    fn store(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_arm64::CompiledFunction,
        miss_token: Box<dyn std::any::Any>,
    ) {
        let Ok(canon) = miss_token.downcast::<mono_cache::CanonicalFunction>() else {
            return;
        };
        let Some(&self_sym) = sym_ctx.func_syms.get(func.id.index()) else {
            return;
        };

        let empty_funclets: FxHashMap<u32, u32> = FxHashMap::default();
        let mut ext_sym_to_ord: FxHashMap<u32, u32> = FxHashMap::default();
        for (ord, b) in canon.bindings.iter().enumerate() {
            let sym_opt = match b.kind {
                ConcreteSymbolKind::Func(fid) if fid == func.id => None,
                ConcreteSymbolKind::Func(fid) => sym_ctx.func_syms.get(fid.index()),
                ConcreteSymbolKind::Data(did) => sym_ctx.data_syms.get(did.index()),
            };
            if let Some(s) = sym_opt {
                ext_sym_to_ord.entry(s.0).or_insert(ord as u32);
            }
        }
        let mut helper_sym_to_name: FxHashMap<u32, &'static str> = FxHashMap::default();
        for h in sym_ctx.helpers {
            helper_sym_to_name.entry(h.sym.0).or_insert(h.name);
        }
        if let Some(copy_sym) = sym_ctx.copy_dyn_32_sym {
            helper_sym_to_name
                .entry(copy_sym.0)
                .or_insert("__wz_copy_dyn_32");
        }

        let classify_parent = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                wz_x86_64::SymRef(self_sym.0),
                false,
                &empty_funclets,
                &ext_sym_to_ord,
                &helper_sym_to_name,
            )
        };

        let mut relocs = Vec::with_capacity(compiled.relocs.len());
        for r in &compiled.relocs {
            let Some(target) = classify_parent(r.symbol) else {
                return;
            };
            relocs.push(RelocTemplate {
                offset: r.offset,
                kind: reloc_kind_to_wire(r.kind),
                target,
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::extract_unwind(&compiled.unwind, &classify_parent) else {
            return;
        };

        let mut inst_offsets = Vec::new();
        if sym_ctx.emit_debug {
            let mut raw_to_canon: FxHashMap<u32, u32> = FxHashMap::default();
            for (cidx, &raw) in canon.canon_inst_ids.iter().enumerate() {
                raw_to_canon.insert(raw, cidx as u32);
            }
            inst_offsets.reserve(compiled.inst_offsets.len());
            for &(raw_iid, byte_off) in &compiled.inst_offsets {
                let Some(&cidx) = raw_to_canon.get(&raw_iid) else {
                    return;
                };
                inst_offsets.push((cidx, byte_off));
            }
        }

        let body = CachedMachineBody {
            code_bytes: compiled.bytes.clone(),
            align: compiled.align,
            relocs,
            unwind,
            funclets: Vec::new(),
            inst_offsets,
        };
        if mono_cache::store_mono_body(self.cache, &canon.cache_key, &body).is_ok() {
            self.local_stores.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.stores.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
}

impl X86_64Emitter {
    /// Whether `target` is supported (`x86_64` Windows MSVC, Linux ELF64, or Intel macOS Mach-O).
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::X86_64
            && (matches!(target.os, Os::Linux | Os::MacOs)
                || (target.os == Os::Windows && target.abi == Abi::Msvc))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_with_debug(
        &self,
        module: &IrModule,
        extern_data: &FxHashSet<DataId>,
        debug: Option<&DebugUnitInfo>,
        wz_meta: Option<&WzLinkMeta<'_>>,
        target: &TargetSpec,
        opts: &EmitOptions,
        threads: usize,
        wzir: Option<&[u8]>,
        mono_info: Option<&MonoEmitInfo>,
        already_demoted: bool,
        patchable_o0: bool,
        _extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        if !Self::supports(target) {
            return Err(format!(
                "wz-x86_64: unsupported target `{target}` (planned); supported: \
                 x86_64-pc-windows-msvc, x86_64-unknown-linux-gnu/musl, x86_64-apple-darwin"
            ));
        }
        if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
            && let Err(errs) = verify_module(module)
        {
            let summary = errs
                .iter()
                .take(8)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            return Err(format!(
                "wz-ir verification failed ({} errors):\n  {summary}",
                errs.len()
            ));
        }
        let active_debug = if opts.emit_debug {
            debug.filter(|d| !d.files.is_empty())
        } else {
            None
        };
        let file_id_map: FxHashMap<u32, u32> = active_debug
            .map(|dbg| {
                dbg.files
                    .iter()
                    .enumerate()
                    .map(|(idx, f)| (f.id, idx as u32))
                    .collect()
            })
            .unwrap_or_default();

        let module = if already_demoted {
            debug_assert!(
                !module
                    .functions
                    .iter()
                    .any(|f| f.meta.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .aliases
                        .iter()
                        .any(|a| a.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .data_objects
                        .iter()
                        .any(|d| d.linkage == IrLinkage::AvailableExternally),
                "emit_with_debug called with already_demoted=true on undemoted module"
            );
            std::borrow::Cow::Borrowed(module)
        } else {
            demote_available_externally(module)
        };
        let module: &IrModule = &module;
        let inst_loc_index =
            active_debug.map(|dbg| ModuleInstLocIndex::build(dbg, module.func_index.len()));
        let mono_cache_handle = if mono_info.is_some() && is_mono_cache_enabled_for(opts.opt_level) {
            active_content_cache()
        } else {
            None
        };
        let mono_hook = mono_info
            .zip(mono_cache_handle.as_deref())
            .map(|(info, cache)| WzMonoBodyHook {
                cache,
                info,
                target: *target,
                opt_level: opts.opt_level,
                min_insts: mono_cache_min_insts(opts.opt_level),
                arm64_nounwind_by_fid: None,
                local_hits: AtomicU64::new(0),
                local_misses: AtomicU64::new(0),
                local_stores: AtomicU64::new(0),
                local_skips: AtomicU64::new(0),
            });
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            let func_syms: Vec<wz_x86_64::SymRef> = map
                .func_syms
                .iter()
                .map(|&s| wz_x86_64::SymRef(s))
                .collect();
            let data_syms: Vec<wz_x86_64::SymRef> = map
                .data_syms
                .iter()
                .map(|&s| wz_x86_64::SymRef(s))
                .collect();
            // Keep `patchable_min_prefix = 5` at `-O0` on x86_64 because `wz-x86_64`
            // currently keys `RegallocOptions::fast_o0` off `patchable_min_prefix > 0`.
            let _ = patchable_o0;
            let ctx = wz_x86_64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &map.extern_data,
                first_free_sym: map.first_free_sym,
                pic: opts.pic,
                emit_debug: active_debug.is_some(),
                verify_regalloc: cfg!(debug_assertions),
                patchable_min_prefix: if opts.opt_level == OptLevel::None {
                    5
                } else {
                    0
                },
            };
            let hook_ref = mono_hook
                .as_ref()
                .map(|h| h as &dyn wz_x86_64::MonoBodyHook);
            let compiled = wz_x86_64::compile_module_with_mono_cache_and_threads(
                module, &ctx, hook_ref, threads,
            )
                .map_err(|e| e.to_string())?;
            let mut functions: Vec<Option<MachineFunctionCode>> =
                vec![None; module.func_index.len()];
            for cf in compiled.functions {
                let line_entries = active_debug
                    .zip(inst_loc_index.as_ref())
                    .map(|(dbg, idx)| {
                        build_line_entries_for_func(
                            dbg,
                            idx,
                            &file_id_map,
                            cf.func,
                            cf.bytes.len() as u32,
                            &cf.inst_offsets,
                        )
                    })
                    .unwrap_or_default();
                functions[cf.func.index()] = Some(MachineFunctionCode {
                    bytes: cf.bytes,
                    align: cf.align,
                    relocs: cf.relocs,
                    unwind: Some(cf.unwind),
                    line_entries,
                    ..MachineFunctionCode::default()
                });
            }
            let extra_externs = compiled
                .helper_externs
                .into_iter()
                .map(|h| {
                    let kind = if h.name == "_tls_index" {
                        SymbolKind::Data
                    } else {
                        SymbolKind::Function
                    };
                    SymbolDecl {
                        id: ObjSymbolId(h.sym.0),
                        name: h.name,
                        linkage: ObjLinkage::External,
                        visibility: ObjVisibility::Default,
                        kind,
                        weak_import: false,
                        verbatim_name: false,
                    }
                })
                .collect();
            let extra_functions = compiled
                .funclets
                .into_iter()
                .map(|f| ObjDefinedFunction {
                    symbol: SymbolDecl {
                        id: ObjSymbolId(f.sym.0),
                        name: f.name,
                        linkage: ObjLinkage::Local,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: f.bytes,
                    align: f.align,
                    relocs: f.relocs,
                    unwind: Some(f.unwind),
                    cold: false,
                    address_significant: false,
                    comdat: None,
                    section_override: f.section_override,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                })
                .collect();
            Ok(MachineModuleCode {
                functions,
                extra_externs,
                extra_functions,
                global_asm_functions: Vec::new(),
            })
        };
        let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
        let t_codegen = opt_time.then(std::time::Instant::now);
        let mut obj = build_object_module_with_meta(
            module,
            extern_data,
            target,
            opts,
            Some(&gen_code),
            wz_meta,
        )?;
        obj.embedded_wzir = wzir.filter(|b| !b.is_empty()).map(|b| b.to_vec());
        let codegen_ms = t_codegen.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        if let Some(dbg) = active_debug {
            obj.debug_info = Some(build_obj_debug_info(dbg, target));
        }
        let t_obj = opt_time.then(std::time::Instant::now);
        let out = if cfg!(test)
            || std::env::var("WHIZZLER_VERIFY_OBJ")
                .ok()
                .as_deref()
                .is_some_and(wz_runtime::keyword_flag_is_on)
        {
            wz_obj::write_object(target, &obj, &obj.options)
        } else {
            wz_obj::write_object_unchecked(&obj)
        }
        .map_err(|e| format!("wz-obj emission failed: {e}"));
        if let (Some(c_ms), Some(t_obj)) = (codegen_ms, t_obj) {
            let o_ms = t_obj.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  stage:x86_64_codegen   {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
                c_ms,
                module.functions.len()
            );
            eprintln!(
                "  stage:wz_obj_write     {:8.3} ms      1 runs  unchanged:    0.000 ms      0 runs",
                o_ms
            );
        }
        if let Some(ref hook) = mono_hook
            && mono_stats_logging_enabled()
        {
            let h = hook.local_hits.load(AtomicOrdering::Relaxed);
            let m = hook.local_misses.load(AtomicOrdering::Relaxed);
            let st = hook.local_stores.load(AtomicOrdering::Relaxed);
            let sk = hook.local_skips.load(AtomicOrdering::Relaxed);
            let total = h + m;
            let rate = if total > 0 {
                (h as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "  mono_cache: hits={h} misses={m} stores={st} skips={sk} ({rate:.1}% hit rate)"
            );
        }
        out
    }
}

impl CodegenEmitter for X86_64Emitter {
    fn name(&self) -> &'static str {
        "wz-x86_64"
    }

    fn identity(&self) -> String {
        format!("{}/v1", self.name())
    }

    fn consumes_debug_vars(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_with_debug(
            module,
            &FxHashSet::default(),
            None,
            None,
            target,
            opts,
            1,
            None,
            None,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, None, None, 1)
    }

    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, None, threads)
    }

    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_and_patchable(
            module, target, opts, wzir, mono, threads, true,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_and_patchable(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
            module,
            target,
            opts,
            wzir,
            mono,
            threads,
            patchable_o0,
            None,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            true,
            patchable_o0,
            extern_nounwind,
        )
    }
}

// ---------------------------------------------------------------------------
// Global Pipeline Registry & ContentCache (`WFC6`) Hooks
// ---------------------------------------------------------------------------

struct GlobalPipeline {
    optimizer: Arc<dyn ModuleOptimizer>,
    emitter: Arc<dyn CodegenEmitter>,
}

fn global_pipeline() -> &'static RwLock<GlobalPipeline> {
    static PIPELINE: OnceLock<RwLock<GlobalPipeline>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        RwLock::new(GlobalPipeline {
            optimizer: Arc::new(WzOptOptimizer),
            emitter: Arc::new(NoMachineBackendEmitter),
        })
    })
}

/// Replaces the process-wide optimizer and machine-code emitter picked up by
/// subsequently constructed [`WzCodegenBackend::new`] instances (used when
/// `wz-opt`, `wz-arm64`, or `wz-x86_64` attach). The default emitter is
/// [`NoMachineBackendEmitter`].
pub fn register_pipeline(optimizer: Arc<dyn ModuleOptimizer>, emitter: Arc<dyn CodegenEmitter>) {
    if let Ok(mut guard) = global_pipeline().write() {
        guard.optimizer = optimizer;
        guard.emitter = emitter;
    }
}

/// Returns the currently registered process-wide `(optimizer, emitter)` pair (the
/// defaults are [`NoopOptimizer`] and [`NoMachineBackendEmitter`]), so callers that
/// temporarily swap it with [`register_pipeline`] can restore exactly what was there.
pub fn registered_pipeline() -> (Arc<dyn ModuleOptimizer>, Arc<dyn CodegenEmitter>) {
    let guard = global_pipeline()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (Arc::clone(&guard.optimizer), Arc::clone(&guard.emitter))
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LatestPointerStamp {
    dev: u64,
    ino: u64,
    len: u64,
    modified: Option<std::time::SystemTime>,
}

#[cfg(unix)]
fn read_latest_stamp(dir: &std::path::Path) -> Option<LatestPointerStamp> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(dir.join("latest")).ok()?;
    Some(LatestPointerStamp {
        dev: meta.dev(),
        ino: meta.ino(),
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

#[derive(Default)]
struct GlobalCacheState {
    cache: Option<Arc<ContentCache>>,
    dir: Option<PathBuf>,
    ram_bytes: usize,
    #[cfg(unix)]
    latest_stamp: Option<Option<LatestPointerStamp>>,
}

fn global_content_cache() -> &'static RwLock<GlobalCacheState> {
    static CACHE: OnceLock<RwLock<GlobalCacheState>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let dir = parse_cache_dir_from_env();
        #[cfg(unix)]
        let latest_stamp = dir.as_deref().map(read_latest_stamp);
        let initial = dir.as_deref().and_then(|d| {
            open_mono_cache_at(d, DEFAULT_RAM_LRU_BYTES).map(Arc::new)
        });
        RwLock::new(GlobalCacheState {
            cache: initial,
            dir,
            ram_bytes: DEFAULT_RAM_LRU_BYTES,
            #[cfg(unix)]
            latest_stamp,
        })
    })
}

fn global_object_cache() -> &'static RwLock<Option<Arc<ContentCache>>> {
    static OBJ_CACHE: OnceLock<RwLock<Option<Arc<ContentCache>>>> = OnceLock::new();
    OBJ_CACHE.get_or_init(|| RwLock::new(None))
}

fn parse_cache_dir_from_env() -> Option<PathBuf> {
    let raw = std::env::var("WHIZZLER_CACHE_DIR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(raw))
}

fn open_mono_cache_at(path: &std::path::Path, ram_bytes: usize) -> Option<ContentCache> {
    if path.is_file() {
        ContentCache::open(wz_runtime::content_cache::ContentCacheConfig {
            snapshot_path: Some(path.to_path_buf()),
            ram_lru_bytes: ram_bytes,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
        })
        .ok()
    } else {
        ContentCache::open_dir(path, ram_bytes, MAX_SNAPSHOT_BYTES).ok()
    }
}

/// Ensures the process-wide `WFC6_NS_MONO_BODY` cache matches `cache_dir` without wiping an
/// already-open cache for the same directory (reloading any newer sibling snapshot instead).
pub fn sync_content_cache_dir(cache_dir: Option<&std::path::Path>) {
    let Some(dir) = cache_dir else {
        return;
    };
    #[cfg(unix)]
    let mut pending_stamp: Option<Option<LatestPointerStamp>> = None;
    let reload_existing = {
        let guard = global_content_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.dir.as_deref() == Some(dir)
            && let Some(ref c) = guard.cache
        {
            if c.store_dir().is_none() {
                return;
            }
            #[cfg(unix)]
            {
                let stamp = read_latest_stamp(dir);
                if guard.latest_stamp == Some(stamp) {
                    return;
                }
                pending_stamp = Some(stamp);
            }
            Some(Arc::clone(c))
        } else {
            None
        }
    };
    if let Some(c) = reload_existing {
        c.reload();
        #[cfg(unix)]
        if let Some(stamp) = pending_stamp
            && let Ok(mut guard) = global_content_cache().write()
            && guard.dir.as_deref() == Some(dir)
        {
            guard.latest_stamp = Some(stamp);
        }
        return;
    }
    let ram_bytes = {
        let guard = global_content_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.ram_bytes > 0 {
            guard.ram_bytes
        } else {
            DEFAULT_RAM_LRU_BYTES
        }
    };
    #[cfg(unix)]
    let stamp = read_latest_stamp(dir);
    let opened = open_mono_cache_at(dir, ram_bytes).map(Arc::new);
    if let Ok(mut guard) = global_content_cache().write() {
        if guard.dir.as_deref() != Some(dir) || guard.cache.is_none() {
            guard.dir = Some(dir.to_path_buf());
            guard.ram_bytes = ram_bytes;
            guard.cache = opened;
            #[cfg(unix)]
            {
                guard.latest_stamp = Some(stamp);
            }
        }
    }
}

/// Returns the process-wide `ContentCache` only if it is already open (never lazily
/// opens `WHIZZLER_CACHE_DIR` from disk).
fn opened_content_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    global_content_cache()
        .read()
        .ok()
        .and_then(|g| g.cache.as_ref().map(Arc::clone))
}

fn active_content_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    let current = global_content_cache()
        .read()
        .ok()
        .and_then(|g| g.cache.as_ref().map(Arc::clone));
    if current.is_some() {
        return current;
    }
    if let Some(dir) = parse_cache_dir_from_env() {
        sync_content_cache_dir(Some(&dir));
        return global_content_cache()
            .read()
            .ok()
            .and_then(|g| g.cache.as_ref().map(Arc::clone));
    }
    None
}

fn active_object_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    global_object_cache()
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(Arc::clone))
}

/// Set by `whizzlerd-v2` on startup so resident workers batch disk `WFC6` snapshot
/// publishes instead of rewriting the cumulative snapshot after every single small crate.
static DAEMON_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Marks whether this process is a long-lived `whizzlerd-v2` worker daemon.
pub fn set_daemon_mode(on: bool) {
    DAEMON_MODE.store(on, AtomicOrdering::Relaxed);
}

/// Publishes staged `WFC6_NS_MONO_BODY` entries to the configured directory/file store when
/// new entries have been written since the last publish. Resident daemon workers keep entries
/// hot in RAM and batch disk publishes (every 16384 new entries, or immediately if `latest` does
/// not exist yet) to avoid O(K²) lock-contended snapshot rewrites on large multi-crate builds.
pub fn publish_mono_cache() {
    let Some(cache) = opened_content_cache() else {
        return;
    };
    let dirty = cache.dirty_puts();
    if dirty == 0 {
        return;
    }
    if DAEMON_MODE.load(AtomicOrdering::Relaxed)
        && cache.is_dir_backed()
        && cache.has_latest_pointer()
        && dirty < 16384
    {
        return;
    }
    if cache.is_dir_backed() || cache.snapshot_path().is_some() {
        let _ = cache.publish_namespace(WFC6_NS_MONO_BODY);
    }
}

/// Callback invoked inside [`WzCodegenBackend::codegen_crate`] immediately after
/// `rustc_codegen_ssa::base::codegen_crate` has encoded/emitted `.rmeta` and dispatched
/// CGU compilation to background threads, while `TyCtxt` is still live.
type PostCodegenTcxHook = Box<dyn for<'tcx> FnOnce(TyCtxt<'tcx>) + Send>;

static POST_CODEGEN_TCX_HOOK: Mutex<Option<PostCodegenTcxHook>> = Mutex::new(None);

/// RAII guard that unconditionally clears any unconsumed post-`codegen_crate` hook on
/// entry and drop (covering analysis errors, early stops, metadata-only builds, and panics).
pub struct PostCodegenHookGuard {
    _private: (),
}

impl PostCodegenHookGuard {
    /// Arms a guard for the current compile invocation, clearing any stale hook first.
    pub fn new() -> Self {
        clear_post_codegen_tcx_hook();
        Self { _private: () }
    }
}

impl Default for PostCodegenHookGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PostCodegenHookGuard {
    fn drop(&mut self) {
        clear_post_codegen_tcx_hook();
    }
}

/// Registers a one-shot hook to run inside [`WzCodegenBackend::codegen_crate`] after
/// `.rmeta` emission and CGU dispatch, while `TyCtxt` is still live.
pub fn set_post_codegen_tcx_hook<F>(hook: F)
where
    F: for<'tcx> FnOnce(TyCtxt<'tcx>) + Send + 'static,
{
    *POST_CODEGEN_TCX_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Box::new(hook));
}

/// Clears any pending post-`codegen_crate` hook without running it.
pub fn clear_post_codegen_tcx_hook() {
    let _ = POST_CODEGEN_TCX_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
}

/// Unconditionally flushes any dirty staged `WFC6_NS_MONO_BODY` entries to disk (called on
/// `whizzlerd-v2` graceful shutdown).
pub fn publish_mono_cache_force() {
    let Some(cache) = opened_content_cache() else {
        return;
    };
    if cache.dirty_puts() == 0 {
        return;
    }
    if cache.is_dir_backed() || cache.snapshot_path().is_some() {
        let _ = cache.publish_namespace(WFC6_NS_MONO_BODY);
    }
}

/// Enables or resizes the in-RAM `WFC6` cache tier without wiping an existing process-wide
/// RAM+disk `ContentCache` (exported for `whizzlerd-v2`).
pub fn enable_ram_body_cache(max_bytes: usize) {
    let budget = if max_bytes == 0 {
        DEFAULT_RAM_LRU_BYTES
    } else {
        max_bytes
    };
    if let Ok(mut guard) = global_content_cache().write() {
        guard.ram_bytes = budget;
        if let Some(ref c) = guard.cache {
            c.set_ram_max_bytes(budget);
        } else if let Some(dir) = parse_cache_dir_from_env() {
            #[cfg(unix)]
            {
                guard.latest_stamp = Some(read_latest_stamp(&dir));
            }
            guard.cache = open_mono_cache_at(&dir, budget).map(Arc::new);
            guard.dir = Some(dir);
        } else {
            guard.cache = Some(Arc::new(ContentCache::in_memory(budget)));
        }
    }
    if let Ok(mut obj_guard) = global_object_cache().write() {
        if let Some(ref c) = *obj_guard {
            c.set_ram_max_bytes(budget);
        } else {
            *obj_guard = Some(Arc::new(ContentCache::in_memory(budget)));
        }
    }
}

/// Resets process-wide daemon caches between isolated daemon sessions while preserving any
/// disk-backed `WFC6` generation store and reloading sibling updates (exported for `whizzlerd-v2`).
pub fn reset_daemon_state() {
    clear_global_rmeta_cache();
    clear_prune_cache();
    if let Ok(obj_guard) = global_object_cache().read()
        && let Some(ref c) = *obj_guard
    {
        c.clear_ram();
    }
    let disk_cache = {
        let mut guard = global_content_cache()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.dir.is_some() {
            #[cfg(unix)]
            {
                guard.latest_stamp = None;
            }
            guard.cache.as_ref().map(Arc::clone)
        } else {
            if let Some(ref c) = guard.cache {
                c.clear_ram();
            }
            None
        }
    };
    if let Some(c) = disk_cache {
        c.reload();
    }
}

fn maybe_dump_ir_module(module_name: &str, ir: &IrModule) {
    let Ok(dir_str) = std::env::var("WZ_MIR_DUMP_IR_DIR") else {
        return;
    };
    if dir_str.is_empty() {
        return;
    }
    let dir = PathBuf::from(dir_str);
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let safe_name: String = module_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let bin_bytes = encode_module(ir);
    let _ = fs::write(dir.join(format!("{safe_name}.wzir.bin")), bin_bytes);
    let text = print_module(ir);
    let _ = fs::write(dir.join(format!("{safe_name}.wzir")), text);
}

pub fn opt_level_from_sess(sess: &Session) -> OptLevel {
    opt_level_from_rustc(sess.opts.optimize)
}

/// Returns the rustc target-feature names implied by an explicit `-C target-cpu` value
/// on x86-64 (`"x86-64-v2"`, `"x86-64-v3"`, `"x86-64-v4"`, or `"native"`).
pub fn expand_x86_64_target_cpu(target_cpu: &str) -> Vec<&'static str> {
    const V2: &[&str] = &["cmpxchg16b", "popcnt", "sse3", "ssse3", "sse4.1", "sse4.2"];
    const V3_EXTRA: &[&str] = &[
        "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "xsave",
    ];
    const V4_EXTRA: &[&str] = &[
        "avx512f",
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
    ];
    match target_cpu {
        "x86-64-v2" => V2.to_vec(),
        "x86-64-v3" => {
            let mut v = Vec::with_capacity(V2.len() + V3_EXTRA.len());
            v.extend_from_slice(V2);
            v.extend_from_slice(V3_EXTRA);
            v
        }
        "x86-64-v4" => {
            let mut v = Vec::with_capacity(V2.len() + V3_EXTRA.len() + V4_EXTRA.len());
            v.extend_from_slice(V2);
            v.extend_from_slice(V3_EXTRA);
            v.extend_from_slice(V4_EXTRA);
            v
        }
        "native" => {
            #[cfg(target_arch = "x86_64")]
            {
                let mut v = Vec::new();
                for &(feat, ok) in &[
                    ("cmpxchg16b", std::arch::is_x86_feature_detected!("cmpxchg16b")),
                    ("sse3", std::arch::is_x86_feature_detected!("sse3")),
                    ("ssse3", std::arch::is_x86_feature_detected!("ssse3")),
                    ("sse4.1", std::arch::is_x86_feature_detected!("sse4.1")),
                    ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
                    ("popcnt", std::arch::is_x86_feature_detected!("popcnt")),
                    ("bmi1", std::arch::is_x86_feature_detected!("bmi1")),
                    ("bmi2", std::arch::is_x86_feature_detected!("bmi2")),
                    ("lzcnt", std::arch::is_x86_feature_detected!("lzcnt")),
                    ("movbe", std::arch::is_x86_feature_detected!("movbe")),
                    ("f16c", std::arch::is_x86_feature_detected!("f16c")),
                    ("xsave", std::arch::is_x86_feature_detected!("xsave")),
                    ("avx", std::arch::is_x86_feature_detected!("avx")),
                    ("avx2", std::arch::is_x86_feature_detected!("avx2")),
                    ("fma", std::arch::is_x86_feature_detected!("fma")),
                    ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
                    ("avx512bw", std::arch::is_x86_feature_detected!("avx512bw")),
                    ("avx512cd", std::arch::is_x86_feature_detected!("avx512cd")),
                    ("avx512dq", std::arch::is_x86_feature_detected!("avx512dq")),
                    ("avx512vl", std::arch::is_x86_feature_detected!("avx512vl")),
                    ("avx512vbmi", std::arch::is_x86_feature_detected!("avx512vbmi")),
                    (
                        "avx512vpopcntdq",
                        std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
                    ),
                ] {
                    if ok {
                        v.push(feat);
                    }
                }
                v
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

/// Returns the rustc target-feature names implied by `-C target-cpu` (or the target's
/// default CPU, such as `"apple-m1"` on `aarch64-apple-darwin`) on AArch64.
pub fn expand_aarch64_target_cpu(target_cpu: &str) -> Vec<&'static str> {
    const APPLE_A7: &[&str] = &["aes", "neon", "pmuv3", "sha2"];
    const APPLE_A10: &[&str] = &[
        "aes", "crc", "lor", "neon", "pan", "pmuv3", "rdm", "sha2", "vh",
    ];
    const APPLE_A11: &[&str] = &[
        "aes", "crc", "dpb", "fp16", "lor", "lse", "neon", "pan", "pmuv3", "ras", "rdm", "sha2",
        "v8.1a", "v8.2a", "vh",
    ];
    const APPLE_A12: &[&str] = &[
        "aes", "crc", "dpb", "fcma", "fp16", "jsconv", "lor", "lse", "neon", "paca", "pacg", "pan",
        "pmuv3", "ras", "rcpc", "rdm", "sha2", "v8.1a", "v8.2a", "v8.3a", "vh",
    ];
    const APPLE_A13: &[&str] = &[
        "aes", "crc", "dit", "dotprod", "dpb", "fcma", "fhm", "flagm", "fp16", "jsconv", "lor",
        "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm",
        "sha2", "sha3", "v8.1a", "v8.2a", "v8.3a", "v8.4a", "vh",
    ];
    const APPLE_M1: &[&str] = &[
        "aes", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "flagm2", "fp16",
        "frintts", "jsconv", "lor", "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras",
        "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs", "v8.1a", "v8.2a", "v8.3a", "v8.4a",
        "vh",
    ];
    const APPLE_M2_EXTRA: &[&str] = &["bf16", "bti", "ecv", "i8mm", "v8.5a", "v8.6a"];
    const APPLE_M4_EXTRA: &[&str] = &["sme", "sme-f64f64", "sme-i16i64", "sme2", "v8.7a", "wfxt"];
    const APPLE_M5_EXTRA: &[&str] = &[
        "cssc",
        "hbc",
        "mte",
        "sme-b16b16",
        "sme-f16f16",
        "sme2p1",
        "sve-b16b16",
    ];

    const CORTEX_A53: &[&str] = &["aes", "crc", "neon", "pmuv3", "sha2"];
    const CORTEX_A55: &[&str] = &[
        "aes", "crc", "dotprod", "dpb", "fp16", "lor", "lse", "neon", "pan", "pmuv3", "ras",
        "rcpc", "rdm", "sha2", "v8.1a", "v8.2a", "vh",
    ];
    const NEOVERSE_V1: &[&str] = &[
        "aes", "bf16", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "fp16",
        "i8mm", "jsconv", "lor", "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "rand",
        "ras", "rcpc", "rcpc2", "rdm", "sha2", "sha3", "sm4", "spe", "ssbs", "sve", "v8.1a",
        "v8.2a", "v8.3a", "v8.4a", "vh",
    ];
    const NEOVERSE_N2: &[&str] = &[
        "bf16", "bti", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "flagm2",
        "fp16", "frintts", "i8mm", "jsconv", "lor", "lse", "lse2", "mte", "neon", "paca", "pacg",
        "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "ssbs", "sve", "sve2", "v8.1a",
        "v8.2a", "v8.3a", "v8.4a", "v8.5a", "v9a", "vh",
    ];

    match target_cpu {
        "generic" => Vec::new(),
        "apple-a7" | "apple-a8" | "apple-a9" => APPLE_A7.to_vec(),
        "apple-a10" => APPLE_A10.to_vec(),
        "apple-a11" => APPLE_A11.to_vec(),
        "apple-a12" => APPLE_A12.to_vec(),
        "apple-a13" => APPLE_A13.to_vec(),
        "apple-a14" | "apple-m1" => APPLE_M1.to_vec(),
        "apple-a15" | "apple-a16" | "apple-a17" | "apple-m2" | "apple-m3" => {
            let mut v = Vec::with_capacity(APPLE_M1.len() + APPLE_M2_EXTRA.len());
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v
        }
        "apple-m4" => {
            let mut v =
                Vec::with_capacity(APPLE_M1.len() + APPLE_M2_EXTRA.len() + APPLE_M4_EXTRA.len());
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v.extend_from_slice(APPLE_M4_EXTRA);
            v
        }
        "apple-m5" => {
            let mut v = Vec::with_capacity(
                APPLE_M1.len() + APPLE_M2_EXTRA.len() + APPLE_M4_EXTRA.len() + APPLE_M5_EXTRA.len(),
            );
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v.extend_from_slice(APPLE_M4_EXTRA);
            v.extend_from_slice(APPLE_M5_EXTRA);
            v
        }
        "cortex-a53" | "cortex-a57" | "cortex-a72" => CORTEX_A53.to_vec(),
        "cortex-a55" => CORTEX_A55.to_vec(),
        "cortex-a76" => {
            let mut v = Vec::with_capacity(CORTEX_A55.len() + 1);
            v.extend_from_slice(CORTEX_A55);
            v.push("ssbs");
            v
        }
        "neoverse-n1" => {
            let mut v = Vec::with_capacity(CORTEX_A55.len() + 2);
            v.extend_from_slice(CORTEX_A55);
            v.push("ssbs");
            v.push("spe");
            v
        }
        "neoverse-v1" => NEOVERSE_V1.to_vec(),
        "neoverse-n2" => NEOVERSE_N2.to_vec(),
        "native" => detect_native_aarch64_features(),
        _ => Vec::new(),
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_native_aarch64_features() -> Vec<&'static str> {
    #[cfg(target_os = "macos")]
    {
        if let Some(cpu) = detect_macos_apple_silicon_cpu() {
            return expand_aarch64_target_cpu(cpu);
        }
    }

    let mut v = Vec::new();
    for &(feat, ok) in &[
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("aes", std::arch::is_aarch64_feature_detected!("aes")),
        ("sha2", std::arch::is_aarch64_feature_detected!("sha2")),
        ("sha3", std::arch::is_aarch64_feature_detected!("sha3")),
        ("sm4", std::arch::is_aarch64_feature_detected!("sm4")),
        ("crc", std::arch::is_aarch64_feature_detected!("crc")),
        ("lse", std::arch::is_aarch64_feature_detected!("lse")),
        ("lse2", std::arch::is_aarch64_feature_detected!("lse2")),
        ("rdm", std::arch::is_aarch64_feature_detected!("rdm")),
        ("rcpc", std::arch::is_aarch64_feature_detected!("rcpc")),
        ("rcpc2", std::arch::is_aarch64_feature_detected!("rcpc2")),
        ("dotprod", std::arch::is_aarch64_feature_detected!("dotprod")),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
        ("fhm", std::arch::is_aarch64_feature_detected!("fhm")),
        ("dit", std::arch::is_aarch64_feature_detected!("dit")),
        ("flagm", std::arch::is_aarch64_feature_detected!("flagm")),
        ("ssbs", std::arch::is_aarch64_feature_detected!("ssbs")),
        ("sb", std::arch::is_aarch64_feature_detected!("sb")),
        ("paca", std::arch::is_aarch64_feature_detected!("paca")),
        ("pacg", std::arch::is_aarch64_feature_detected!("pacg")),
        ("dpb", std::arch::is_aarch64_feature_detected!("dpb")),
        ("dpb2", std::arch::is_aarch64_feature_detected!("dpb2")),
        ("frintts", std::arch::is_aarch64_feature_detected!("frintts")),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("f32mm", std::arch::is_aarch64_feature_detected!("f32mm")),
        ("f64mm", std::arch::is_aarch64_feature_detected!("f64mm")),
        ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
        ("rand", std::arch::is_aarch64_feature_detected!("rand")),
        ("bti", std::arch::is_aarch64_feature_detected!("bti")),
        ("mte", std::arch::is_aarch64_feature_detected!("mte")),
        ("jsconv", std::arch::is_aarch64_feature_detected!("jsconv")),
        ("fcma", std::arch::is_aarch64_feature_detected!("fcma")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ("sve2", std::arch::is_aarch64_feature_detected!("sve2")),
        ("sve2-aes", std::arch::is_aarch64_feature_detected!("sve2-aes")),
        ("sve2-sm4", std::arch::is_aarch64_feature_detected!("sve2-sm4")),
        ("sve2-sha3", std::arch::is_aarch64_feature_detected!("sve2-sha3")),
        (
            "sve2-bitperm",
            std::arch::is_aarch64_feature_detected!("sve2-bitperm"),
        ),
        ("tme", std::arch::is_aarch64_feature_detected!("tme")),
    ] {
        if ok {
            v.push(feat);
        }
    }
    #[cfg(target_os = "macos")]
    {
        // Unknown future Apple Silicon family: ensure at least the matching M-series
        // baseline ISA features (v8.1a..v8.7a, vh, lor, pan, etc.) are present alongside
        // dynamically probed features.
        let fallback_cpu = if sysctl_u32(c"hw.optional.arm.FEAT_SME").unwrap_or(0) != 0 {
            "apple-m4"
        } else if std::arch::is_aarch64_feature_detected!("bf16")
            && std::arch::is_aarch64_feature_detected!("i8mm")
        {
            "apple-m2"
        } else {
            "apple-m1"
        };
        for feat in expand_aarch64_target_cpu(fallback_cpu) {
            if !v.contains(&feat) {
                v.push(feat);
            }
        }
    }
    v
}

#[cfg(not(target_arch = "aarch64"))]
fn detect_native_aarch64_features() -> Vec<&'static str> {
    Vec::new()
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn sysctl_u32(name: &std::ffi::CStr) -> Option<u32> {
    let mut value: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `name` is a valid NUL-terminated C string and `value`/`size` point to valid stack storage.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u32).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<u32>() {
        Some(value)
    } else {
        None
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn detect_macos_apple_silicon_cpu() -> Option<&'static str> {
    // Values from Apple XNU <mach/machine.h> (CPUFAMILY_ARM_*), matching LLVM's Host.cpp.
    match sysctl_u32(c"hw.cpufamily")? {
        0x37a0_9642 => Some("apple-a7"),  // CPUFAMILY_ARM_CYCLONE
        0x2c91_a47e => Some("apple-a8"),  // CPUFAMILY_ARM_TYPHOON
        0x92fb_37c8 => Some("apple-a9"),  // CPUFAMILY_ARM_TWISTER
        0x67ce_ee93 => Some("apple-a10"), // CPUFAMILY_ARM_HURRICANE
        0xe81e_7ef6 => Some("apple-a11"), // CPUFAMILY_ARM_MONSOON_MISTRAL
        0x07d3_4b9f => Some("apple-a12"), // CPUFAMILY_ARM_VORTEX_TEMPEST
        0x4625_04d2 => Some("apple-a13"), // CPUFAMILY_ARM_LIGHTNING_THUNDER
        0x1b58_8bb3 => Some("apple-m1"),  // CPUFAMILY_ARM_FIRESTORM_ICESTORM
        0xda33_d83d => Some("apple-m2"),  // CPUFAMILY_ARM_BLIZZARD_AVALANCHE
        0x8765_edea => Some("apple-a16"), // CPUFAMILY_ARM_EVEREST_SAWTOOTH
        0x2876_f5b5 => Some("apple-a17"), // CPUFAMILY_ARM_COLL
        0xfa33_415e | 0x5f4d_ea93 | 0x7201_5832 => Some("apple-m3"), // IBIZA / LOBOS / PALMA
        0x6f51_29ac | 0x17d5_b93a | 0x1d5a_87e8 | 0x75d4_acb9 | 0x2045_26d0 => Some("apple-m4"), // DONAN / BRAVA / HIDRA / TAHITI / TUPAI
        0xf76c_5b1a | 0xab34_5f09 | 0x01d7_a72b | 0x6d0c_cb0c | 0x7db5_6df1 | 0x3765_2b0c => {
            Some("apple-m5") // SOTRA / THERA / TILOS / KOMODO / BORNEO / NEVIS
        }
        _ => None,
    }
}

fn remove_feature_and_dependents(enabled: &mut UnordSet<Symbol>, feat: &str) {
    let deps: &[&str] = match feat {
        "sse3" => &[
            "sse3",
            "ssse3",
            "sse4.1",
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "ssse3" => &[
            "ssse3",
            "sse4.1",
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "sse4.1" => &[
            "sse4.1",
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "sse4.2" => &[
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "xsave" => &[
            "xsave",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "avx" => &[
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "avx2" => &[
            "avx2",
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        "avx512f" => &[
            "avx512f",
            "avx512bw",
            "avx512cd",
            "avx512dq",
            "avx512vl",
            "avx512vbmi",
            "avx512vpopcntdq",
        ],
        other => {
            enabled.remove(&Symbol::intern(other));
            return;
        }
    };
    for &d in deps {
        enabled.remove(&Symbol::intern(d));
    }
}

fn compute_enabled_target_features(sess: &EarlySession) -> UnordSet<Symbol> {
    let features_map = sess.target.rust_target_features_map();
    let mut enabled: UnordSet<Symbol> = UnordSet::default();
    for &(feat, _, _) in sess.target.rust_target_features() {
        if target_base_has_feature(&sess.target, feat) {
            for implied in sess.target.implied_target_features(feat, &features_map) {
                enabled.insert(Symbol::intern(implied));
            }
        }
    }
    let spec = target_spec_from_rustc(&sess.target);
    let target_cpu = sess
        .opts
        .cg
        .target_cpu
        .as_deref()
        .unwrap_or(sess.target.cpu.as_ref());
    let cpu_features = match spec.arch {
        wz_target::Arch::X86_64 => expand_x86_64_target_cpu(target_cpu),
        wz_target::Arch::AArch64 => expand_aarch64_target_cpu(target_cpu),
    };
    for feat in cpu_features {
        if features_map.contains_key(feat) {
            for implied in sess.target.implied_target_features(feat, &features_map) {
                enabled.insert(Symbol::intern(implied));
            }
        }
    }
    for entry in sess.opts.cg.target_feature.split(',') {
        let entry = entry.trim();
        if let Some(feat) = entry.strip_prefix('+') {
            if features_map.contains_key(feat) {
                for implied in sess.target.implied_target_features(feat, &features_map) {
                    enabled.insert(Symbol::intern(implied));
                }
            }
        } else if let Some(feat) = entry.strip_prefix('-') {
            remove_feature_and_dependents(&mut enabled, feat);
            // Dynamically remove every enabled target feature whose transitive
            // implications include `feat` (e.g., `-lse` clears `v8.1a`..`v8.4a`,
            // `-fp16` clears `fhm`, `-sha2` clears `sha3`, `-neon` clears `aes`/`sha2`/`dotprod`/...).
            for &(candidate, _, _) in sess.target.rust_target_features() {
                let sym = Symbol::intern(candidate);
                if enabled.contains(&sym)
                    && sess
                        .target
                        .implied_target_features(candidate, &features_map)
                        .into_iter()
                        .any(|implied| implied == feat)
                {
                    enabled.remove(&sym);
                }
            }
        }
    }
    enabled
}

// ---------------------------------------------------------------------------
// Compiler build identity & object cache key
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn backend_image_path() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: `Dl_info` is a plain C struct for which all-zero is a valid value.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let addr = backend_image_path as fn() -> Option<PathBuf> as *const libc::c_void;
    // SAFETY: `dladdr` only reads loader tables and writes into `info`.
    let rc = unsafe { libc::dladdr(addr, &mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: on success `dli_fname` is a NUL-terminated path owned by the loader.
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(name.to_bytes())))
}

#[cfg(windows)]
fn backend_image_path() -> Option<PathBuf> {
    use std::ffi::{OsString, c_void};
    use std::os::windows::ffi::OsStringExt;

    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const MAX_WIN_PATH_U16: usize = 65_536;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const c_void,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameW(
            h_module: *mut c_void,
            lp_filename: *mut u16,
            n_size: u32,
        ) -> u32;
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    let addr = backend_image_path as fn() -> Option<PathBuf> as *const c_void;
    // SAFETY: `addr` points inside this currently loaded image; `UNCHANGED_REFCOUNT`
    // avoids taking a reference that would require `FreeLibrary`; `module` is a valid out-pointer.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }

    let mut cap: usize = 260;
    loop {
        let mut buf = vec![0u16; cap];
        let n_size = u32::try_from(buf.len()).ok()?;
        // SAFETY: `module` is a valid HMODULE for this image and `buf` holds `n_size` UTF-16 units.
        let written = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), n_size) } as usize;
        if written == 0 {
            return None;
        }
        if written < buf.len() {
            return Some(PathBuf::from(OsString::from_wide(&buf[..written])));
        }
        if cap >= MAX_WIN_PATH_U16 {
            return None;
        }
        cap = cap.saturating_mul(2).min(MAX_WIN_PATH_U16);
    }
}

#[cfg(not(any(unix, windows)))]
fn backend_image_path() -> Option<PathBuf> {
    None
}

fn plugin_image_override_slot() -> &'static RwLock<Option<PathBuf>> {
    static SLOT: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

/// Overrides the backend image path hashed into [`compiler_build_id`] (used by
/// `whizzlerd-v2` so pooled daemon workers hash the exact same plugin dylib as direct
/// `rustc -Zcodegen-backend=<plugin>` invocations).
pub fn set_canonical_backend_image(path: PathBuf) {
    if path.is_file()
        && let Ok(mut slot) = plugin_image_override_slot().write()
    {
        *slot = Some(path);
    }
}

fn companion_plugin_dylib_name() -> &'static str {
    if cfg!(windows) {
        "rustc_codegen_whizzler_v2.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else {
        "librustc_codegen_whizzler_v2.so"
    }
}

fn resolve_canonical_backend_image() -> Option<PathBuf> {
    if let Some(overridden) = plugin_image_override_slot()
        .read()
        .ok()
        .and_then(|g| g.clone())
        && overridden.is_file()
    {
        return Some(overridden);
    }
    let self_path = backend_image_path()?;
    let is_daemon = self_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.starts_with("whizzlerd"));
    if is_daemon && let Some(dir) = self_path.parent() {
        let leaf = companion_plugin_dylib_name();
        let sibling = dir.join(leaf);
        if sibling.is_file() {
            return Some(sibling);
        }
        if let Some(parent) = dir.parent() {
            let backend = parent.join("backend").join(leaf);
            if backend.is_file() {
                return Some(backend);
            }
        }
    }
    Some(self_path)
}

/// BLAKE3 of the canonical backend plugin image, cached per resolved file path so pooled
/// `whizzlerd-v2` workers and direct `rustc` invocations share the exact same digest.
fn backend_image_digest() -> Option<[u8; 32]> {
    if let Ok(hex) = std::env::var("__WHIZZLER_BACKEND_BLAKE3")
        && hex.len() == 64
        && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        let mut digest = [0u8; 32];
        let bytes = hex.as_bytes();
        for i in 0..32 {
            let hi = match bytes[2 * i] {
                b'0'..=b'9' => bytes[2 * i] - b'0',
                b => b - b'a' + 10,
            };
            let lo = match bytes[2 * i + 1] {
                b'0'..=b'9' => bytes[2 * i + 1] - b'0',
                b => b - b'a' + 10,
            };
            digest[i] = (hi << 4) | lo;
        }
        return Some(digest);
    }
    static DIGESTS: OnceLock<RwLock<FxHashMap<PathBuf, [u8; 32]>>> = OnceLock::new();
    let path = resolve_canonical_backend_image()?;
    let canon = fs::canonicalize(&path).unwrap_or(path);
    let cache = DIGESTS.get_or_init(|| RwLock::new(FxHashMap::default()));
    if let Ok(read) = cache.read()
        && let Some(&digest) = read.get(&canon)
    {
        return Some(digest);
    }
    let file = fs::File::open(&canon).ok()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(file).ok()?;
    let digest = *hasher.finalize().as_bytes();
    if let Ok(mut write) = cache.write() {
        write.insert(canon, digest);
    }
    Some(digest)
}

/// Compiler build id for cache keys: BLAKE3 over the rustc version string (which
/// embeds the rustc commit), the `wz-mir` package version, and the content digest of
/// the backend image itself. `None` (=> caching disabled, fail-closed) when the
/// backend image cannot be identified.
pub fn compiler_build_id(rustc_version: &str) -> Option<[u8; 32]> {
    let image = backend_image_digest()?;
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-mir-build-id-v1");
    hash_field(&mut h, rustc_version.as_bytes());
    hash_field(&mut h, env!("CARGO_PKG_VERSION").as_bytes());
    hash_field(&mut h, &image);
    Some(*h.finalize().as_bytes())
}

fn hash_field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Deterministic tag (`wz-<16hex>`) identifying the active backend plugin binary digest
/// and every `WzBackendEnv` mode flag that affects emitted object/bitcode artifacts.
///
/// Returns `None` (fail closed) when the backend image cannot be identified so
/// incremental `WorkProduct` reuse is never enabled without binary identity.
pub fn incremental_mode_tag(env: &WzBackendEnv) -> Option<String> {
    let image = backend_image_digest()?;
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-incr-mode-v1");
    hash_field(&mut h, &image);
    hash_field(&mut h, &[u8::from(env.dev_lazy)]);
    hash_field(&mut h, &[u8::from(env.lazy_libs)]);
    let lto_byte = match env.lto_mode {
        None => 0u8,
        Some(WzLtoMode::Off) => 1u8,
        Some(WzLtoMode::Auto) => 2u8,
        Some(WzLtoMode::Thin) => 3u8,
        Some(WzLtoMode::Fat) => 4u8,
    };
    hash_field(&mut h, &[lto_byte]);
    hash_field(&mut h, &[u8::from(env.ir_only_emitter)]);
    hash_field(&mut h, &[u8::from(env.arm64_emitter)]);
    hash_field(&mut h, &[u8::from(env.x86_64_emitter)]);
    let hex = h.finalize().to_hex();
    Some(format!("wz-{}", &hex[..16]))
}

/// Scopes an incremental compilation directory by [`incremental_mode_tag`] so toggling
/// backend modes (lazy/eager, LTO, emitter) or rebuilding the backend plugin never reuses
/// stale `.rcgu.o` / `WorkProduct` entries from another mode or binary.
///
/// Returns `dir` unchanged (without double-nesting) when its final path component already
/// equals the active mode tag, or `None` if [`incremental_mode_tag`] cannot identify the
/// backend image.
pub fn scope_incremental_dir(dir: &Path, env: &WzBackendEnv) -> Option<PathBuf> {
    let tag = incremental_mode_tag(env)?;
    if dir.file_name().and_then(|n| n.to_str()) == Some(tag.as_str()) {
        Some(dir.to_path_buf())
    } else {
        Some(dir.join(tag))
    }
}

/// Returns `true` iff `dir` is scoped to the active backend image digest and
/// `WzBackendEnv` mode tag.
pub fn incremental_dir_matches_mode(dir: &Path, env: &WzBackendEnv) -> bool {
    let Some(tag) = incremental_mode_tag(env) else {
        return false;
    };
    dir.file_name().and_then(|n| n.to_str()) == Some(tag.as_str())
}

/// Distinguishes emitted object file variants so `WFC6_NS_OBJECT` never serves
/// a native-only object when a `.wzir`-bearing or lazy stub object is requested.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ObjectArtifactKind {
    #[default]
    NativeOnly,
    NativeWithWzir,
    LazyStubWithWzir,
}

/// Content-addressed key for a whole-CGU object in the `WFC6` cache (namespace
/// `WFC6_NS_OBJECT`). Covers the compiler build id, every session codegen setting,
/// the target, the emitter's full identity and options, the canonical `WZIR` bytes,
/// all CGU side metadata that can influence an object, and (with `-g`) the
/// debuginfo side table.
pub fn object_cache_key(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
) -> [u8; 32] {
    object_cache_key_with_kind(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        ObjectArtifactKind::NativeOnly,
        None,
    )
}

#[inline]
fn hash_u8(h: &mut blake3::Hasher, v: u8) {
    h.update(&[v]);
}

#[inline]
fn hash_u32(h: &mut blake3::Hasher, v: u32) {
    h.update(&v.to_le_bytes());
}

#[inline]
fn hash_u64(h: &mut blake3::Hasher, v: u64) {
    h.update(&v.to_le_bytes());
}

#[inline]
fn hash_str(h: &mut blake3::Hasher, s: &str) {
    hash_field(h, s.as_bytes());
}

fn hash_opt_os_version(h: &mut blake3::Hasher, v: Option<(u16, u8, u8)>) {
    match v {
        None => hash_u8(h, 0),
        Some((maj, min, pat)) => {
            hash_u8(h, 1);
            h.update(&maj.to_le_bytes());
            h.update(&[min, pat]);
        }
    }
}

fn hash_session_settings(h: &mut blake3::Hasher, s: &SessionCodegenSettings) {
    hash_str(h, s.rustc_version);
    hash_str(h, &s.target_triple);
    hash_str(h, &s.target_cpu);
    hash_str(h, &s.target_features);
    hash_str(h, &s.reloc_model);
    hash_str(h, &s.code_model);
    hash_str(h, &s.debuginfo);
    hash_str(h, &s.panic_strategy);
}

fn hash_emit_options(h: &mut blake3::Hasher, opts: &EmitOptions) {
    let opt_byte = match opts.opt_level {
        OptLevel::None => 0u8,
        OptLevel::Less => 1,
        OptLevel::Default => 2,
        OptLevel::Aggressive => 3,
        OptLevel::Size => 4,
        OptLevel::MinSize => 5,
    };
    let dbg_fmt_byte = match opts.object_options.debug_format {
        DebugFormat::None => 0u8,
        DebugFormat::Dwarf => 1,
        DebugFormat::CodeView => 2,
        DebugFormat::Auto => 3,
    };
    h.update(&[
        opt_byte,
        u8::from(opts.pic),
        u8::from(opts.emit_debug),
        u8::from(opts.object_options.unwind_info),
        u8::from(opts.object_options.fold_identical),
        u8::from(opts.object_options.fold_rodata),
        u8::from(opts.object_options.fold_relro),
        u8::from(opts.object_options.cold_section_split),
        u8::from(opts.object_options.emit_addrsig),
        u8::from(opts.object_options.emit_per_symbol_comdats),
        u8::from(opts.object_options.strip_local_symbols),
        dbg_fmt_byte,
    ]);
    hash_opt_os_version(h, opts.object_options.macho_min_os);
    hash_opt_os_version(h, opts.object_options.macho_sdk);
}

fn hash_debug_unit_info(h: &mut blake3::Hasher, dbg: &DebugUnitInfo) {
    hash_u8(h, u8::from(dbg.ir_anchors_invalidated));
    hash_u8(h, u8::from(dbg.line_tables_only));

    hash_u64(h, dbg.files.len() as u64);
    for f in &dbg.files {
        hash_u32(h, f.id);
        hash_str(h, &f.path);
    }

    hash_u64(h, dbg.scopes.len() as u64);
    if !dbg.scopes.is_empty() {
        for s in &dbg.scopes {
            hash_u32(h, s.id.0);
            match s.parent {
                None => hash_u8(h, 0),
                Some(p) => {
                    hash_u8(h, 1);
                    hash_u32(h, p.0);
                }
            }
            match s.func {
                None => hash_u8(h, 0),
                Some(f) => {
                    hash_u8(h, 1);
                    hash_u32(h, f.raw());
                }
            }
            hash_str(h, &s.name);
            hash_u32(h, s.file_id);
            hash_u32(h, s.line);
        }
    }

    hash_u64(h, dbg.vtable_debug_names.len() as u64);
    if !dbg.vtable_debug_names.is_empty() {
        for name in &dbg.vtable_debug_names {
            hash_str(h, name);
        }
    }

    hash_u64(h, dbg.locs.len() as u64);
    for l in &dbg.locs {
        hash_u32(h, l.file_id);
        hash_u32(h, l.line);
        hash_u32(h, l.col);
        hash_u32(h, l.scope.0);
        match l.inlined_at {
            None => hash_u8(h, 0),
            Some(ia) => {
                hash_u8(h, 1);
                hash_u32(h, ia.0);
            }
        }
        hash_u32(h, l.discriminator);
    }

    let by_func = dbg.inst_locs_by_func();
    if !by_func.is_empty() {
        hash_u8(h, 1);
        hash_u64(h, by_func.len() as u64);
        for entries in by_func {
            hash_u64(h, entries.len() as u64);
            for &loc in entries {
                hash_u32(h, loc.0);
            }
        }
    } else {
        hash_u8(h, 0);
        hash_u64(h, dbg.inst_locs.len() as u64);
        for il in &dbg.inst_locs {
            hash_u32(h, il.func.raw());
            hash_u32(h, il.inst.raw());
            hash_u32(h, il.loc.0);
        }
    }

    hash_u64(h, dbg.vars.len() as u64);
    if !dbg.vars.is_empty() {
        for v in &dbg.vars {
            hash_u32(h, v.id.0);
            hash_str(h, &v.name);
            hash_str(h, &v.type_name);
            hash_u64(h, v.type_size);
            hash_u64(h, v.type_align);
            hash_u32(h, v.scope.0);
            hash_u8(h, u8::from(v.is_arg));
            hash_u32(h, v.arg_index);
            hash_u32(h, v.file_id);
            hash_u32(h, v.line);
            match v.slot {
                None => hash_u8(h, 0),
                Some(s) => {
                    hash_u8(h, 1);
                    hash_u32(h, s.raw());
                }
            }
        }
    }

    hash_u64(h, dbg.var_bindings.len() as u64);
    if !dbg.var_bindings.is_empty() {
        for b in &dbg.var_bindings {
            hash_u32(h, b.var.0);
            hash_u32(h, b.func.raw());
            hash_u32(h, b.loc.0);
            hash_u32(h, b.block.raw());
            match b.after_inst {
                None => hash_u8(h, 0),
                Some(i) => {
                    hash_u8(h, 1);
                    hash_u32(h, i.raw());
                }
            }
            match b.location {
                crate::debuginfo::DebugVarLocation::Slot(s) => {
                    hash_u8(h, 1);
                    hash_u32(h, s.raw());
                }
                crate::debuginfo::DebugVarLocation::Address(v) => {
                    hash_u8(h, 2);
                    hash_u32(h, v.raw());
                }
                crate::debuginfo::DebugVarLocation::Value(v) => {
                    hash_u8(h, 3);
                    hash_u32(h, v.raw());
                }
                crate::debuginfo::DebugVarLocation::Const(c) => {
                    hash_u8(h, 4);
                    hash_u32(h, c);
                }
                crate::debuginfo::DebugVarLocation::Unavailable => hash_u8(h, 5),
            }
            hash_u8(h, u8::from(b.is_address));
            hash_u64(h, b.direct_offset);
            hash_u64(h, b.indirect_offsets.len() as u64);
            for &off in &b.indirect_offsets {
                hash_u64(h, off);
            }
            match b.fragment {
                None => hash_u8(h, 0),
                Some((s, e)) => {
                    hash_u8(h, 1);
                    hash_u64(h, s);
                    hash_u64(h, e);
                }
            }
        }
    }
}

/// Returns the sorted, deduplicated subset of `extern_nounwind` symbols present in
/// `module` (covering every defined and declared function symbol in `module`, matching
/// `wz-arm64::is_extern_nounwind` with exact unprefixed IR symbol names).
fn relevant_extern_nounwind_for_module<'a>(
    module: &'a IrModule,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Vec<&'a str> {
    let Some(nw) = extern_nounwind else {
        return Vec::new();
    };
    if nw.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<&'a str> = module
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .chain(module.extern_funcs.iter().map(|e| e.name.as_str()))
        .filter(|name| nw.contains(*name))
        .collect();
    if hits.len() > 1 {
        hits.sort_unstable();
        hits.dedup();
    }
    hits
}

/// Folds the 1-bit ARM64 `nounwind` status of `func_id` and every canonicalized
/// `ConcreteSymbolKind::Func` binding into a `WFC6_NS_MONO_BODY` cache key so cached
/// LSDAs never go stale across direct or transitive callee unwind changes.
fn fold_arm64_nounwind_bits(
    cache_key: [u8; 32],
    func_id: FuncId,
    bindings: &[mono_cache::ConcreteSymbol],
    nw_bits: &[bool],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"WFC6-MONO-NW-BITS-v1");
    hash_field(&mut h, &cache_key);
    hash_u8(
        &mut h,
        u8::from(nw_bits.get(func_id.index()).copied().unwrap_or(false)),
    );
    for binding in bindings {
        if let ConcreteSymbolKind::Func(fid) = binding.kind {
            hash_u8(
                &mut h,
                u8::from(nw_bits.get(fid.index()).copied().unwrap_or(false)),
            );
        }
    }
    *h.finalize().as_bytes()
}

/// Content-addressed `WFC6_NS_OBJECT` key distinguishing native-only, native+`.wzir`,
/// and lazy stub+`.wzir` object artifacts.
#[allow(clippy::too_many_arguments)]
pub fn object_cache_key_with_kind(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
) -> [u8; 32] {
    object_cache_key_with_kind_inner(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        artifact_kind,
        wzir_bytes,
        false,
        None,
    )
}

/// Same as [`object_cache_key_with_kind`], additionally hashing any module-relevant
/// symbols in `extern_nounwind` so `WFC6_NS_OBJECT` never serves stale unwind metadata.
#[allow(clippy::too_many_arguments)]
pub fn object_cache_key_with_kind_and_nounwind(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> [u8; 32] {
    object_cache_key_with_kind_inner(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        artifact_kind,
        wzir_bytes,
        false,
        extern_nounwind,
    )
}

#[allow(clippy::too_many_arguments)]
fn object_cache_key_with_kind_inner(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    wzir_matches_module: bool,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"WFC6-OBJ-v3");
    hash_u8(&mut h, artifact_kind as u8);
    hash_field(&mut h, build_id);
    hash_session_settings(&mut h, settings);
    hash_field(&mut h, target.to_string().as_bytes());
    hash_field(&mut h, emitter.identity().as_bytes());
    hash_emit_options(&mut h, opts);
    if wzir_matches_module && wzir_bytes.is_some() {
        // Caller just encoded `wzir_bytes` directly from `module.ir`, so skip re-encoding.
        hash_u8(&mut h, 2);
    } else {
        hash_u8(&mut h, 0);
        hash_field(&mut h, &encode_module(&module.ir));
    }

    let mut ext_ids: Vec<u32> = module.extern_data.iter().map(|d| d.raw()).collect();
    ext_ids.sort_unstable();
    hash_u64(&mut h, ext_ids.len() as u64);
    for id in ext_ids {
        hash_u32(&mut h, id);
    }

    let mut data_sections: Vec<(u32, &str)> = module
        .data_link_sections
        .iter()
        .map(|(d, s)| (d.raw(), s.as_str()))
        .collect();
    data_sections.sort_unstable();
    hash_u64(&mut h, data_sections.len() as u64);
    for (id, sec) in data_sections {
        hash_u32(&mut h, id);
        hash_str(&mut h, sec);
    }

    let mut fn_sections: Vec<(u32, &str)> = module
        .fn_link_sections
        .iter()
        .map(|(f, s)| (f.raw(), s.as_str()))
        .collect();
    fn_sections.sort_unstable();
    hash_u64(&mut h, fn_sections.len() as u64);
    for (id, sec) in fn_sections {
        hash_u32(&mut h, id);
        hash_str(&mut h, sec);
    }

    let mut fn_aligns: Vec<(u32, u32)> = module
        .fn_aligns
        .iter()
        .map(|(f, a)| (f.raw(), *a))
        .collect();
    fn_aligns.sort_unstable();
    hash_u64(&mut h, fn_aligns.len() as u64);
    for (id, align) in fn_aligns {
        hash_u32(&mut h, id);
        hash_u32(&mut h, align);
    }

    hash_u64(&mut h, module.data_aliases.len() as u64);
    for &(alias, target_id, linkage, visibility) in &module.data_aliases {
        hash_u32(&mut h, alias.raw());
        hash_u32(&mut h, target_id.raw());
        hash_u8(&mut h, linkage as u8);
        hash_u8(&mut h, visibility as u8);
    }

    hash_u64(&mut h, module.used_symbols.len() as u64);
    for sym in &module.used_symbols {
        hash_str(&mut h, sym);
    }

    if let Some(wzir) = wzir_bytes {
        hash_u8(&mut h, 1);
        hash_field(&mut h, wzir);
    } else {
        hash_u8(&mut h, 0);
    }

    if opts.emit_debug {
        hash_u8(&mut h, 1);
        hash_debug_unit_info(&mut h, &module.debug);
    } else {
        hash_u8(&mut h, 0);
    }

    let relevant_nw = relevant_extern_nounwind_for_module(&module.ir, extern_nounwind);
    if relevant_nw.is_empty() {
        hash_u8(&mut h, 0);
    } else {
        hash_u8(&mut h, 1);
        hash_field(&mut h, b"WFC6-OBJ-EXT-NW-v1");
        hash_u64(&mut h, relevant_nw.len() as u64);
        for sym in relevant_nw {
            hash_str(&mut h, sym);
        }
    }
    *h.finalize().as_bytes()
}

// ---------------------------------------------------------------------------
// Backend environment (`WHIZZLER_*`) & session settings
// ---------------------------------------------------------------------------

/// Cross-crate LTO mode parsed from `WHIZZLER_LTO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WzLtoMode {
    /// `WHIZZLER_LTO=0`/`off`/`false`/`no`.
    Off,
    /// `WHIZZLER_LTO=auto`: FatLTO for small reachable graphs, parallel partitioned ThinLTO otherwise.
    Auto,
    /// `WHIZZLER_LTO=thin`: parallel partitioned cross-crate ThinLTO.
    Thin,
    /// `WHIZZLER_LTO=1`/`fat`/`true`: whole-program FatLTO merge + optimize + emit.
    Fat,
}

impl WzLtoMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "0" | "off" | "false" | "no" => Ok(Self::Off),
            "thin" => Ok(Self::Thin),
            "1" | "fat" | "true" => Ok(Self::Fat),
            other => Err(format!(
                "invalid WHIZZLER_LTO value `{other}` (expected `auto`, `thin`, `fat`, `1`, or `0`)"
            )),
        }
    }

    fn from_process_env() -> Option<Self> {
        std::env::var("WHIZZLER_LTO")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
    }
}

/// `WHIZZLER_*` environment configuration parsed (strictly) by `CodegenBackend::init`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzBackendEnv {
    /// `WHIZZLER_FAST_DEPS` (spec 04 §6.5; default enabled, `0` opts out).
    pub fast_deps: bool,
    /// `WHIZZLER_RMETA_CACHE_MB` (spec 04 §6.4; consumed by `wz_runtime::RmetaCache`).
    pub rmeta_cache_mb: Option<u64>,
    /// `WHIZZLER_CACHE_DIR` (persistent `WFC6` object cache snapshot directory).
    pub cache_dir: Option<PathBuf>,
    /// `WHIZZLER_V2_EMITTER=ir-only` (opt-in IR-only skeleton emitter for testing).
    pub ir_only_emitter: bool,
    /// `WHIZZLER_V2_EMITTER=arm64` (force the `wz-arm64` machine backend).
    pub arm64_emitter: bool,
    /// `WHIZZLER_V2_EMITTER=x86_64` (force the `wz-x86_64` machine backend).
    pub x86_64_emitter: bool,
    /// `WHIZZLER_LTO` mode override (`None` when unset).
    pub lto_mode: Option<WzLtoMode>,
    /// `WHIZZLER_LAZY_LIBS` (default enabled; `0` opts out to eager `.rlib`s;
    /// `deps` keeps transitive dependencies lazy while primary packages stay eager).
    pub lazy_libs: bool,
    /// `WHIZZLER_DEV_LAZY` (default disabled; `1` enables lazy `.rlib`s at `-O0`).
    pub dev_lazy: bool,
}

impl Default for WzBackendEnv {
    fn default() -> Self {
        Self {
            fast_deps: true,
            rmeta_cache_mb: None,
            cache_dir: None,
            ir_only_emitter: false,
            arm64_emitter: false,
            x86_64_emitter: false,
            lto_mode: None,
            lazy_libs: true,
            dev_lazy: false,
        }
    }
}

impl WzBackendEnv {
    /// Parses the configuration from `lookup(var_name)`; malformed values are errors.
    pub fn parse(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let fast_deps = parse_fast_deps_env(lookup("WHIZZLER_FAST_DEPS").as_deref())?;
        let rmeta_cache_mb = match lookup("WHIZZLER_RMETA_CACHE_MB") {
            None => None,
            Some(v) => match v.trim().parse::<u64>() {
                Ok(mb) if mb > 0 => Some(mb),
                _ => {
                    return Err(format!(
                        "invalid WHIZZLER_RMETA_CACHE_MB value `{v}` (expected a positive integer)"
                    ));
                }
            },
        };
        let cache_dir = match lookup("WHIZZLER_CACHE_DIR") {
            None => None,
            Some(v) if v.trim().is_empty() => {
                return Err("WHIZZLER_CACHE_DIR is set but empty".to_owned());
            }
            Some(v) => Some(PathBuf::from(v)),
        };
        let (ir_only_emitter, arm64_emitter, x86_64_emitter) = match lookup(EMITTER_ENV) {
            None => (false, false, false),
            Some(v) if v.trim().is_empty() => (false, false, false),
            Some(v) if v.trim() == EMITTER_IR_ONLY => (true, false, false),
            Some(v) if v.trim() == EMITTER_ARM64 => (false, true, false),
            Some(v) if v.trim() == EMITTER_X86_64 => (false, false, true),
            Some(v) => {
                return Err(format!(
                    "invalid {EMITTER_ENV} value `{v}` (accepted values: `{EMITTER_IR_ONLY}`, \
                     `{EMITTER_ARM64}`, `{EMITTER_X86_64}`; other machine backends attach via `register_pipeline`)"
                ));
            }
        };
        let lto_mode = match lookup("WHIZZLER_LTO") {
            None => None,
            Some(v) => Some(WzLtoMode::parse(&v)?),
        };
        let lazy_libs = match lookup("WHIZZLER_LAZY_LIBS") {
            None => true,
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "" | "1" | "true" => true,
                "0" | "false" => false,
                "deps" => lookup("CARGO_PRIMARY_PACKAGE").is_none(),
                other => {
                    return Err(format!(
                        "invalid WHIZZLER_LAZY_LIBS value `{other}` (expected `0`, `1`, `true`, `false`, or `deps`)"
                    ));
                }
            },
        };
        let dev_lazy = match lookup("WHIZZLER_DEV_LAZY") {
            None => false,
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "" | "0" | "false" => false,
                "1" | "true" => true,
                other => {
                    return Err(format!(
                        "invalid WHIZZLER_DEV_LAZY value `{other}` (expected `0`, `1`, `true`, or `false`)"
                    ));
                }
            },
        };
        Ok(Self {
            fast_deps,
            rmeta_cache_mb,
            cache_dir,
            ir_only_emitter,
            arm64_emitter,
            x86_64_emitter,
            lto_mode,
            lazy_libs,
            dev_lazy,
        })
    }

    /// Parses the configuration from the process environment.
    pub fn from_process_env() -> Result<Self, String> {
        Self::parse(|k| std::env::var(k).ok())
    }
}

/// Session codegen settings captured into every [`WzTargetMachine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionCodegenSettings {
    /// `rustc` version string, e.g. `1.102.0-nightly (8eb778d04 2026-11-12)`.
    pub rustc_version: &'static str,
    pub target_triple: String,
    pub target_cpu: String,
    pub target_features: String,
    pub reloc_model: String,
    pub code_model: String,
    pub debuginfo: String,
    pub panic_strategy: String,
}

impl SessionCodegenSettings {
    pub fn from_session(sess: &Session) -> Self {
        Self {
            rustc_version: sess.cfg_version,
            target_triple: sess.opts.target_triple.tuple().to_owned(),
            target_cpu: sess
                .opts
                .cg
                .target_cpu
                .clone()
                .unwrap_or_else(|| sess.target.cpu.to_string()),
            target_features: sess.opts.cg.target_feature.clone(),
            reloc_model: sess.relocation_model().desc().to_owned(),
            code_model: format!("{:?}", sess.code_model()),
            debuginfo: format!("{:?}", sess.opts.debuginfo),
            panic_strategy: format!("{:?}", sess.panic_strategy()),
        }
    }
}

// ---------------------------------------------------------------------------
// Target Machine Handle & `WzCodegenBackend`
// ---------------------------------------------------------------------------

/// Target-machine handle passed across `WriteBackendMethods`: the producing backend's
/// own pipeline plus the session's real codegen settings.
#[derive(Clone)]
pub struct WzTargetMachine {
    pub target: TargetSpec,
    pub opt_level: OptLevel,
    /// `-C relocation-model` != `static`.
    pub pic: bool,
    /// `-C debuginfo` != `0`.
    pub emit_debug: bool,
    /// `-C strip=symbols`.
    pub strip_local_symbols: bool,
    /// `sess.lto() != Lto::No` (ThinLocal, Thin, or Fat LTO active).
    pub is_lto: bool,
    /// Configured `-C codegen-units` count (`1` for solo CGUs, defaulting to `16`).
    pub codegen_units: usize,
    /// Remaining uncompiled regular CGUs in the active crate (decremented as each CGU
    /// finishes `codegen` or `serialize_module`) so tail stragglers burst onto idle cores
    /// without oversubscribing peer CGUs earlier in the build.
    pub remaining_cgus: Arc<AtomicUsize>,
    /// Cross-crate LTO mode active for this session (`WHIZZLER_LTO`).
    pub lto_mode: Option<WzLtoMode>,
    /// Emit lazy `.rcgu.o` stub + `.wzir` instead of native code for pure `.rlib` crates.
    pub lazy_rlib: bool,
    /// Embed lean pre-LTO `WZLT` bytes into `.wzir` even when emitting native code.
    pub embed_wzir: bool,
    /// Defer native codegen of local regular CGUs until `link()` runs cross-crate LTO.
    pub defer_local_codegen: bool,
    /// Whether `-O0` codegen emits patchable function-entry padding (`patchable_min_prefix = 4`
    /// on AArch64). Only external crates.io registry / git deps skip padding at `-O0`.
    pub patchable_o0: bool,
    pub optimizer: Arc<dyn ModuleOptimizer>,
    pub emitter: Arc<dyn CodegenEmitter>,
    pub settings: SessionCodegenSettings,
}

/// Returns `true` when `path` resides inside an external Cargo registry or git checkout.
pub(crate) fn is_external_cargo_dep_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let normalized = s.replace('\\', "/");
    normalized.contains("/.cargo/registry/src/")
        || normalized.contains("/cargo/registry/src/")
        || normalized.contains("/.cargo/git/checkouts/")
        || normalized.contains("/cargo/git/checkouts/")
}

/// Determines whether `-O0` codegen should emit patchable entry padding.
///
/// Only external Cargo registry / git dependencies skip padding at `-O0` (unless an
/// explicit hotpatch/delta env var is set). Workspace crates, path deps, executables,
/// and unknown inputs stay patchable so `hotedit` / `fast_edit_gate` can patch shared
/// workspace libraries without requiring `CARGO_PRIMARY_PACKAGE`.
pub(crate) fn should_emit_o0_patchable_for(
    input_path: Option<&Path>,
    is_executable: bool,
    explicit_hotpatch_env: bool,
) -> bool {
    if explicit_hotpatch_env || is_executable {
        return true;
    }
    !input_path.is_some_and(is_external_cargo_dep_path)
}

fn session_patchable_o0(sess: &Session) -> bool {
    let input_path = match &sess.io.input {
        rustc_session::config::Input::File(p) => Some(p.as_path()),
        rustc_session::config::Input::DocTestStr { file, .. } => Some(file.as_path()),
        rustc_session::config::Input::Str { .. } => None,
    };
    let is_executable = sess
        .opts
        .crate_types
        .contains(&rustc_structures::CrateType::Executable);
    let explicit_hotpatch_env = std::env::var_os("WHIZZLER_DELTA_OUT").is_some()
        || std::env::var_os("WHIZZLER_HOTPATCH_BASE").is_some()
        || std::env::var_os("WHIZZLER_PATCHABLE_FUNCS").is_some();
    should_emit_o0_patchable_for(input_path, is_executable, explicit_hotpatch_env)
}

impl fmt::Debug for WzTargetMachine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WzTargetMachine")
            .field("target", &self.target)
            .field("opt_level", &self.opt_level)
            .field("pic", &self.pic)
            .field("emit_debug", &self.emit_debug)
            .field("strip_local_symbols", &self.strip_local_symbols)
            .field("lto_mode", &self.lto_mode)
            .field("lazy_rlib", &self.lazy_rlib)
            .field("embed_wzir", &self.embed_wzir)
            .field("defer_local_codegen", &self.defer_local_codegen)
            .field("patchable_o0", &self.patchable_o0)
            .field("optimizer", &self.optimizer.name())
            .field("emitter", &self.emitter.identity())
            .field("settings", &self.settings)
            .finish()
    }
}

impl WzTargetMachine {
    pub fn from_session(
        sess: &Session,
        optimizer: Arc<dyn ModuleOptimizer>,
        emitter: Arc<dyn CodegenEmitter>,
    ) -> Self {
        let target = target_spec_from_sess(sess);
        let emitter = default_emitter_for(&target, emitter);
        let codegen_units = sess.opts.cg.codegen_units.unwrap_or(16).max(1);
        Self {
            target,
            opt_level: opt_level_from_sess(sess),
            pic: sess.relocation_model() != RelocModel::Static,
            emit_debug: sess.opts.debuginfo != DebugInfo::None,
            strip_local_symbols: sess.opts.cg.strip == rustc_session::config::Strip::Symbols,
            is_lto: sess.lto() != rustc_session::config::Lto::No,
            codegen_units,
            remaining_cgus: Arc::new(AtomicUsize::new(codegen_units)),
            lto_mode: None,
            lazy_rlib: false,
            embed_wzir: false,
            defer_local_codegen: false,
            patchable_o0: session_patchable_o0(sess),
            optimizer,
            emitter,
            settings: SessionCodegenSettings::from_session(sess),
        }
    }

    /// Returns the live count of remaining uncompiled regular CGUs (`>= 1`).
    #[inline]
    pub fn remaining_cgus(&self) -> usize {
        self.remaining_cgus.load(AtomicOrdering::Acquire).max(1)
    }

    #[inline]
    pub(crate) fn remaining_cgus_counter(&self) -> &AtomicUsize {
        self.remaining_cgus.as_ref()
    }

    #[inline]
    pub(crate) fn optimizer_name(&self) -> &str {
        self.optimizer.name()
    }

    /// Configures lazy `.rlib`, `.wzir` embedding, and deferred local codegen flags
    /// from the resolved crate types and backend environment.
    pub fn with_lto_policy(
        mut self,
        sess: &Session,
        env: &WzBackendEnv,
        is_pure_rlib: bool,
    ) -> Self {
        let opt_on = self.opt_level != OptLevel::None;
        let lto_active = matches!(
            env.lto_mode,
            Some(WzLtoMode::Auto | WzLtoMode::Thin | WzLtoMode::Fat)
        );
        let exec_emitter = self.emitter.produces_executable_code();
        let should_link = sess.opts.output_types.should_link();
        let explicit_obj = sess.opts.output_types.contains_key(&OutputType::Object);
        let save_temps = sess.opts.cg.save_temps;

        let cross_crate_lto = matches!(
            sess.lto(),
            rustc_session::config::Lto::Thin | rustc_session::config::Lto::Fat
        );
        let is_proc_macro = sess
            .opts
            .crate_types
            .contains(&rustc_structures::CrateType::ProcMacro);
        self.lto_mode = env.lto_mode;
        self.lazy_rlib =
            exec_emitter && is_pure_rlib && env.lazy_libs && ((opt_on && lto_active) || env.dev_lazy);
        self.embed_wzir = exec_emitter
            && is_pure_rlib
            && ((opt_on && lto_active) || env.dev_lazy || cross_crate_lto);
        self.defer_local_codegen = exec_emitter
            && !is_pure_rlib
            && !is_proc_macro
            && should_link
            && !explicit_obj
            && !save_temps
            && !cross_crate_lto
            && opt_on
            && lto_active;
        self
    }

    /// Emission options for a module optimized at `opt_level`.
    pub fn emit_options(&self, opt_level: OptLevel) -> EmitOptions {
        let object_options = ObjectOptions {
            fold_identical: opt_level != OptLevel::None,
            fold_rodata: opt_level != OptLevel::None,
            fold_relro: opt_level.is_optimized(),
            cold_section_split: matches!(
                opt_level,
                OptLevel::Default | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize
            ),
            emit_per_symbol_comdats: true,
            strip_local_symbols: self.strip_local_symbols,
            debug_format: if self.emit_debug {
                DebugFormat::Auto
            } else {
                DebugFormat::None
            },
            ..ObjectOptions::default()
        };
        EmitOptions {
            opt_level,
            pic: self.pic,
            emit_debug: self.emit_debug,
            object_options,
        }
    }

    /// Runs this machine's optimizer over `module` with an explicit optional `WFC6`
    /// cache, invalidating IR-anchored debuginfo if the optimizer does not preserve
    /// instruction numbering.
    pub fn optimize_module_with_cache(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize_module_with_cache_and_threads(module, opt_level, cache, 1)
    }

    /// Runs this machine's optimizer over `module` with an explicit optional `WFC6`
    /// cache and intra-module worker thread count.
    /// Runs an optimization closure over `module.ir` while pinning identity-sensitive
    /// functions (`used_symbols`, `fn_link_sections`, `fn_aligns`) against ICF deletion/merging
    /// and remapping `fn_link_sections` / `fn_aligns` if a pass (such as ICF) compacts `func_index`.
    fn run_opt_preserving_fn_meta(
        module: &mut WzModule,
        run: impl FnOnce(&mut wz_ir::Module) -> Result<(), String>,
    ) -> Result<(), String> {
        let has_meta = !module.used_symbols.is_empty()
            || !module.fn_link_sections.is_empty()
            || !module.fn_aligns.is_empty();
        let mut saved_sections: Vec<(String, String)> = Vec::new();
        let mut saved_aligns: Vec<(String, u32)> = Vec::new();
        if has_meta {
            let used_set: HashSet<&str> = module.used_symbols.iter().map(String::as_str).collect();
            for func in &mut module.ir.functions {
                let mut pin = used_set.contains(func.name.as_str());
                if let Some(sec) = module.fn_link_sections.get(&func.id) {
                    saved_sections.push((func.name.clone(), sec.clone()));
                    pin = true;
                }
                if let Some(&align) = module.fn_aligns.get(&func.id) {
                    saved_aligns.push((func.name.clone(), align));
                    pin = true;
                }
                if pin {
                    func.meta.pin_identity = true;
                }
            }
        }
        let res = run(&mut module.ir);
        if has_meta {
            let mut name_to_fid: FxHashMap<&str, wz_ir::FuncId> =
                FxHashMap::with_capacity_and_hasher(module.ir.functions.len(), Default::default());
            for func in &mut module.ir.functions {
                func.meta.pin_identity = false;
                name_to_fid.insert(func.name.as_str(), func.id);
            }
            if !saved_sections.is_empty() {
                module.fn_link_sections.clear();
                for (name, sec) in saved_sections {
                    if let Some(&fid) = name_to_fid.get(name.as_str()) {
                        module.fn_link_sections.insert(fid, sec);
                    }
                }
            }
            if !saved_aligns.is_empty() {
                module.fn_aligns.clear();
                for (name, align) in saved_aligns {
                    if let Some(&fid) = name_to_fid.get(name.as_str()) {
                        module.fn_aligns.insert(fid, align);
                    }
                }
            }
        }
        res
    }

    pub fn optimize_module_with_cache_and_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer
                .optimize_with_cache_and_threads(ir, opt_level, cache, threads.max(1))
        })?;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        Ok(())
    }

    /// Runs this machine's optimizer over `module`, invalidating IR-anchored
    /// debuginfo if the optimizer does not preserve instruction numbering.
    pub fn optimize_module(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
    ) -> Result<(), String> {
        self.optimize_module_with_threads(module, opt_level, 1)
    }

    /// Runs this machine's optimizer over `module` using up to `threads` intra-module threads.
    pub fn optimize_module_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        let cache = if opt_level == OptLevel::None {
            None
        } else {
            active_content_cache()
        };
        module.pre_lto_only = false;
        self.optimize_module_with_cache_and_threads(module, opt_level, cache.as_deref(), threads)
    }

    /// Runs the lean pre-LTO canonicalization pipeline on `module`.
    pub fn optimize_module_pre_lto(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
    ) -> Result<(), String> {
        self.optimize_module_pre_lto_with_threads(module, opt_level, 1)
    }

    /// Runs the lean pre-LTO canonicalization pipeline on `module` using up to `threads` threads.
    pub fn optimize_module_pre_lto_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        let cache = if opt_level == OptLevel::None {
            None
        } else {
            active_content_cache()
        };
        Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_pre_lto_with_threads(
                ir,
                opt_level,
                cache.as_deref(),
                threads.max(1),
            )
        })?;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        module.pre_lto_only = opt_level != OptLevel::None;
        Ok(())
    }

    /// Runs the post-LTO optimization pipeline on `module` using up to `threads` threads.
    pub fn optimize_module_post_lto_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_module_post_lto_with_extern_nounwind(module, opt_level, threads, None)
    }

    /// Runs the post-LTO optimization pipeline on `module` with cross-partition `extern_nounwind`.
    pub fn optimize_module_post_lto_with_extern_nounwind(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if opt_level == OptLevel::None {
            None
        } else {
            active_content_cache()
        };
        module.pre_lto_only = false;
        Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads.max(1),
                extern_nounwind,
            )
        })?;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        Ok(())
    }

    /// Runs the early half of post-LTO optimization (through final `InlinePass`).
    pub fn optimize_module_post_lto_early_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_module_post_lto_early_with_extern_nounwind(module, opt_level, threads, None)
    }

    /// Runs the early half of post-LTO optimization with cross-partition `extern_nounwind`.
    pub fn optimize_module_post_lto_early_with_extern_nounwind(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if opt_level == OptLevel::None {
            None
        } else {
            active_content_cache()
        };
        module.pre_lto_only = false;
        Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_early_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads.max(1),
                extern_nounwind,
            )
        })?;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        Ok(())
    }

    /// Runs the late half of post-LTO optimization (`HeapOpt` through `SinkColdDefs`).
    pub fn optimize_module_post_lto_late_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_module_post_lto_late_with_extern_nounwind(module, opt_level, threads, None)
    }

    /// Runs the late half of post-LTO optimization with cross-partition `extern_nounwind`.
    pub fn optimize_module_post_lto_late_with_extern_nounwind(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if opt_level == OptLevel::None {
            None
        } else {
            active_content_cache()
        };
        Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_late_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads.max(1),
                extern_nounwind,
            )
        })
    }
}

/// Top-level Clean-Room Whizzler v2 `rustc_codegen_ssa` backend.
#[derive(Clone)]
pub struct WzCodegenBackend {
    optimizer: IntoDynSyncSend<Arc<dyn ModuleOptimizer>>,
    emitter: IntoDynSyncSend<Arc<dyn CodegenEmitter>>,
    env: WzBackendEnv,
    remaining_cgus: IntoDynSyncSend<Arc<AtomicUsize>>,
    dispatched_cgus: IntoDynSyncSend<Arc<AtomicUsize>>,
}

impl Default for WzCodegenBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl WzCodegenBackend {
    /// Snapshots the process-wide pipeline registered via [`register_pipeline`].
    pub fn new() -> Self {
        let guard = global_pipeline().read().unwrap_or_else(|e| e.into_inner());
        Self::with_pipeline(Arc::clone(&guard.optimizer), Arc::clone(&guard.emitter))
    }

    /// Uses exactly `optimizer` + `emitter` for every module this backend compiles
    /// (including `optimize`, `codegen`, fat and thin LTO).
    pub fn with_pipeline(
        optimizer: Arc<dyn ModuleOptimizer>,
        emitter: Arc<dyn CodegenEmitter>,
    ) -> Self {
        Self {
            optimizer: IntoDynSyncSend(optimizer),
            emitter: IntoDynSyncSend(emitter),
            env: WzBackendEnv::default(),
            remaining_cgus: IntoDynSyncSend(Arc::new(AtomicUsize::new(1))),
            dispatched_cgus: IntoDynSyncSend(Arc::new(AtomicUsize::new(0))),
        }
    }

    /// The `WHIZZLER_*` configuration parsed by `init` (defaults before `init`).
    pub fn env(&self) -> &WzBackendEnv {
        &self.env
    }

    #[inline]
    pub(crate) fn record_dispatched_cgu(&self) {
        self.dispatched_cgus.0.fetch_add(1, AtomicOrdering::AcqRel);
    }

    /// Identity of the emitter this backend will use.
    pub fn emitter_identity(&self) -> String {
        self.emitter.0.identity()
    }

    /// Builds this backend's target machine for `sess`.
    pub fn make_target_machine(&self, sess: &Session) -> WzTargetMachine {
        WzTargetMachine::from_session(
            sess,
            Arc::clone(&self.optimizer.0),
            Arc::clone(&self.emitter.0),
        )
    }

    /// Builds this backend's target machine for `sess` configured with the crate's LTO/lazy policy.
    pub fn make_target_machine_for_crate(
        &self,
        sess: &Session,
        is_pure_rlib: bool,
    ) -> WzTargetMachine {
        let mut tm = self
            .make_target_machine(sess)
            .with_lto_policy(sess, &self.env, is_pure_rlib);
        tm.remaining_cgus = Arc::clone(&self.remaining_cgus.0);
        tm
    }
}

impl CodegenBackend for WzCodegenBackend {
    fn name(&self) -> &'static str {
        "whizzler_v2"
    }

    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        if sess.opts.cg.instrument_coverage() != InstrumentCoverage::No {
            sess.dcx().fatal(COVERAGE_UNSUPPORTED_MSG);
        }
        let env = WzBackendEnv::from_process_env()
            .unwrap_or_else(|e| sess.dcx().fatal(format!("wz-mir: {e}")));
        let target = target_spec_from_rustc(&sess.target);
        if is_mono_cache_enabled_for(opt_level_from_rustc(sess.opts.optimize)) {
            sync_content_cache_dir(env.cache_dir.as_deref());
        }
        if env.ir_only_emitter {
            self.emitter = IntoDynSyncSend(Arc::new(WzIrObjectEmitter));
        } else if env.arm64_emitter {
            if !Arm64Emitter::supports(&target) {
                sess.dcx().fatal(format!(
                    "wz-mir: {EMITTER_ENV}={EMITTER_ARM64} requires an aarch64 macOS, Linux, or \
                     Windows MSVC target (got `{target}`)"
                ));
            }
            self.emitter = IntoDynSyncSend(Arc::new(Arm64Emitter));
        } else if env.x86_64_emitter {
            if !X86_64Emitter::supports(&target) {
                sess.dcx().fatal(format!(
                    "wz-mir: {EMITTER_ENV}={EMITTER_X86_64} requires an x86_64 Windows MSVC, \
                     Linux, or macOS target (got `{target}`)"
                ));
            }
            self.emitter = IntoDynSyncSend(Arc::new(X86_64Emitter));
        } else {
            self.emitter = IntoDynSyncSend(default_emitter_for(&target, Arc::clone(&self.emitter.0)));
        }
        self.env = env;
        CodegenBackendInit::default()
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        TargetConfig {
            internal_target_features: compute_enabled_target_features(sess),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn metadata_loader(&self) -> Box<MetadataLoaderDyn> {
        if DAEMON_MODE.load(AtomicOrdering::Relaxed) {
            Box::new(CachingMetadataLoader::global())
        } else {
            Box::new(DefaultMetadataLoader)
        }
    }

    fn provide(&self, providers: &mut Providers) {
        install_fast_deps_providers(providers, self.env.fast_deps);
    }

    fn target_cpu(&self, sess: &Session) -> String {
        sess.opts
            .cg
            .target_cpu
            .clone()
            .unwrap_or_else(|| sess.target.cpu.to_string())
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        BACKEND_START_US.store(crate::timings::epoch_micros(), AtomicOrdering::Relaxed);
        *PENDING_DIRECT_DRIVER_BASELINE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let raw_cgu_count = tcx.collect_and_partition_mono_items(()).codegen_units.len();
        let actual_cgus = raw_cgu_count.max(1);
        let remaining_cgus = Arc::new(AtomicUsize::new(actual_cgus));
        let dispatched_cgus = Arc::new(AtomicUsize::new(0));
        let mut backend = self.clone();
        backend.remaining_cgus = IntoDynSyncSend(Arc::clone(&remaining_cgus));
        backend.dispatched_cgus = IntoDynSyncSend(Arc::clone(&dispatched_cgus));
        let ongoing_box: Box<dyn Any> =
            if crate::parallel_cgu::can_use_parallel_fused_o0(&backend, tcx, raw_cgu_count) {
                let parallel = crate::parallel_cgu::start_parallel_fused_codegen(backend, tcx);
                Box::new(WzOngoingCodegen::ParallelFused(parallel))
            } else {
                let ongoing = codegen_crate(backend, tcx);
                // Any CGUs skipped by incremental reuse (`WorkProduct` green hits) never run
                // `codegen`/`serialize_module`, so subtract them immediately so active red CGUs
                // can burst across idle cores without waiting on ghost peers.
                let dispatched = dispatched_cgus.load(AtomicOrdering::Acquire);
                let skipped = actual_cgus.saturating_sub(dispatched);
                saturating_sub_atomic(&remaining_cgus, skipped);
                Box::new(WzOngoingCodegen::Ssa(ongoing))
            };
        let hook = POST_CODEGEN_TCX_HOOK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(f) = hook {
            f(tcx);
        } else if !DAEMON_MODE.load(AtomicOrdering::Relaxed)
            && let Some(artifact) = direct_delta_baseline_path()
        {
            let pending = crate::delta_compile::PendingDriverBaseline::capture(tcx, artifact);
            *PENDING_DIRECT_DRIVER_BASELINE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pending);
        }
        ongoing_box
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let ongoing = ongoing_codegen
            .downcast::<WzOngoingCodegen>()
            .expect("ongoing_codegen must be WzOngoingCodegen");
        let result = match *ongoing {
            WzOngoingCodegen::Ssa(ongoing) => ongoing.join(sess, incr_comp_session, crate_info),
            WzOngoingCodegen::ParallelFused(parallel) => parallel.join(sess, outputs),
        };
        let end_us = crate::timings::epoch_micros();
        let start_us = BACKEND_START_US.swap(0, AtomicOrdering::Relaxed);
        let krate = crate_info.local_crate_name.as_str();
        crate::timings::record_phase(
            krate,
            "backend",
            if start_us > 0 { start_us } else { end_us },
            end_us,
        );
        crate::timings::record_snapshot(
            krate,
            "regular",
            crate::pruning_loader::snapshot_vault_stats(),
        );
        if is_mono_cache_enabled_for(opt_level_from_rustc(sess.opts.optimize)) {
            publish_mono_cache();
        }
        result
    }

    fn link(
        &self,
        sess: &Session,
        mut compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        if !self.emitter.0.produces_executable_code() && outputs.outputs.should_link() {
            let refused = non_rlib_crate_types(&crate_info.crate_types);
            if !refused.is_empty() {
                // The skeleton `*.rcgu.o` objects were only produced as linker inputs;
                // since nothing will be linked, don't leave them (trap stubs without
                // machine code) behind in the output directory.
                remove_refused_link_temps(sess, &compiled_modules);
                sess.dcx().fatal(format!(
                    "wz-mir: emitter `{}` writes IR-only skeleton objects without machine \
                     code; refusing to link {refused:?} output(s). Only `rlib` is permitted \
                     (use `--emit=obj` / `WZ_MIR_DUMP_IR_DIR` to inspect IR).",
                    self.emitter.0.name()
                ));
            }
        }
        let krate = crate_info.local_crate_name.as_str().to_owned();
        let lto_start_us = crate::timings::epoch_micros();
        let is_pure_rlib =
            !sess.opts.test && non_rlib_crate_types(&crate_info.crate_types).is_empty();
        let mut temp_archives: Vec<PathBuf> = Vec::new();
        if !is_pure_rlib && outputs.outputs.should_link() {
            let has_lazy_rlib = self.env.lto_mode == Some(WzLtoMode::Off)
                && crate_info.used_crates.iter().any(|&cnum| {
                    crate_info
                        .used_crate_source
                        .get(&cnum)
                        .and_then(|src| src.rlib.as_ref())
                        .is_some_and(|path| rlib_contains_lazy_stub(path))
                });
            if matches!(
                sess.lto(),
                rustc_session::config::Lto::Fat | rustc_session::config::Lto::Thin
            ) && !sess.opts.cg.linker_plugin_lto.enabled()
                && !has_lazy_rlib
            {
                // Upstream `.rlib`s without `.wzir` (prebuilt sysroot crates, native C libs,
                // LLVM-compiled crates) must stay in `is_no_builtins` so `add_static_crate`
                // preserves their object members; `.wzir`-bearing crates absorbed by LTO are
                // left out so `add_static_crate` strips their Rust objects while keeping any
                // bundled native `.lib`/C objects.
                let absorb_upstream = self.env.lto_mode != Some(WzLtoMode::Off);
                for &cnum in &crate_info.used_crates {
                    let absorbed = absorb_upstream
                        && crate_info
                            .used_crate_source
                            .get(&cnum)
                            .and_then(|src| src.rlib.as_ref())
                            .is_some_and(|path| rlib_contains_wzir(path));
                    if !absorbed {
                        crate_info.is_no_builtins.insert(cnum);
                    }
                }
            } else if (self.env.lto_mode.is_some() || self.env.dev_lazy)
                && (self.env.dev_lazy
                    || !crate_info
                        .crate_types
                        .contains(&rustc_structures::CrateType::ProcMacro))
            {
                let tm = self.make_target_machine(sess);
                if let Err(e) = materialize_cross_crate_lto(
                    sess,
                    &tm,
                    self.env.lto_mode,
                    &mut compiled_modules,
                    &mut crate_info,
                    outputs,
                    &mut temp_archives,
                ) {
                    if !sess.opts.cg.save_temps {
                        for p in &temp_archives {
                            let _ = fs::remove_file(p);
                        }
                    }
                    remove_refused_link_temps(sess, &compiled_modules);
                    sess.dcx().fatal(format!("wz-mir cross-crate LTO failed: {e}"));
                }
            }
        }
        struct TempArchiveGuard<'a> {
            paths: Vec<PathBuf>,
            save_temps: bool,
            _marker: std::marker::PhantomData<&'a ()>,
        }
        impl Drop for TempArchiveGuard<'_> {
            fn drop(&mut self) {
                if !self.save_temps {
                    for p in &self.paths {
                        let _ = fs::remove_file(p);
                    }
                }
            }
        }
        let _temp_archive_guard = TempArchiveGuard {
            paths: temp_archives,
            save_temps: sess.opts.cg.save_temps,
            _marker: std::marker::PhantomData,
        };
        let pending_direct_baseline = PENDING_DIRECT_DRIVER_BASELINE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(ref pending) = pending_direct_baseline {
            pending.invalidate_existing();
        }
        let link_start_us = crate::timings::epoch_micros();
        if link_start_us > lto_start_us && !is_pure_rlib {
            crate::timings::record_phase(&krate, "lto", lto_start_us, link_start_us);
        }
        link_binary(
            sess,
            &rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
        if let Some(pending) = pending_direct_baseline {
            if outputs.outputs.should_link() && sess.dcx().has_errors().is_none() {
                let _ = pending.persist();
            } else {
                pending.invalidate_existing();
            }
        }
        let link_end_us = crate::timings::epoch_micros();
        crate::timings::record_phase(&krate, "link", link_start_us, link_end_us);
    }
}

fn direct_delta_baseline_path() -> Option<PathBuf> {
    let val = std::env::var_os(DELTA_BASELINE_ENV)?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

static BACKEND_START_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

enum WzOngoingCodegen {
    Ssa(OngoingCodegen<WzCodegenBackend>),
    ParallelFused(crate::parallel_cgu::ParallelFusedCodegen),
}
static PENDING_DIRECT_DRIVER_BASELINE: std::sync::Mutex<
    Option<crate::delta_compile::PendingDriverBaseline>,
> = std::sync::Mutex::new(None);

/// Deletes the intermediate object files of a link that `link()` refused, mirroring
/// what `link_binary` does with its temporaries after a successful link (honouring
/// `-C save-temps`). Explicitly requested `--emit=obj` outputs were already copied
/// to their own paths by `join_codegen` and are not touched.
fn remove_refused_link_temps(sess: &Session, compiled_modules: &CompiledModules) {
    if sess.opts.cg.save_temps {
        return;
    }
    for module in compiled_modules
        .modules
        .iter()
        .chain(compiled_modules.allocator_module.iter())
    {
        for path in [
            &module.object,
            &module.global_asm_object,
            &module.dwarf_object,
        ]
        .into_iter()
        .flatten()
        {
            ensure_removed(sess.dcx(), path);
        }
    }
}

impl ExtraBackendMethods for WzCodegenBackend {
    type Module = WzModule;

    fn codegen_allocator<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        module_name: &str,
        methods: &[AllocatorMethod],
    ) -> Self::Module {
        codegen_allocator_module(tcx, module_name, methods)
            .with_target_machine(self.make_target_machine(tcx.sess))
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        self.dispatched_cgus.0.fetch_add(1, AtomicOrdering::AcqRel);
        let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
        let t_mir = opt_time.then(std::time::Instant::now);

        // Only wrap CGU lowering in a `CompileCodegenUnit` dep-graph task (enabling
        // rustc `-C incremental` `WorkProduct` reuse) when:
        // 1. `-C incremental=<dir>` is explicitly scoped to the active backend image
        //    digest and `WzBackendEnv` mode tag (so toggling lazy/eager, LTO, emitter,
        //    or rebuilding the backend plugin never reuses stale `.rcgu.o` artifacts), AND
        // 2. Thin/ThinLocal LTO with debuginfo is NOT active (since `WZLT` bitcode
        //    buffers do not serialize `WzModule::debug`, so `ThinLtoInput::Green` would
        //    silently drop debuginfo).
        let thin_lto_with_debug = tcx.sess.opts.debuginfo != DebugInfo::None
            && matches!(
                tcx.sess.lto(),
                rustc_session::config::Lto::Thin | rustc_session::config::Lto::ThinLocal
            );
        let allow_incr_work_product = !thin_lto_with_debug
            && tcx
                .sess
                .opts
                .incremental
                .as_deref()
                .is_some_and(|dir| incremental_dir_matches_mode(dir, &self.env));

        let module_codegen = if allow_incr_work_product {
            let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
            let (module_codegen, _) = tcx.dep_graph.with_task(
                dep_node,
                tcx,
                || module_codegen(self, tcx, cgu_name),
                Some(rustc_middle::dep_graph::hash_result),
            );
            module_codegen
        } else {
            module_codegen(self, tcx, cgu_name)
        };

        if let Some(t_mir) = t_mir {
            eprintln!(
                "  stage:mir_lower        {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
                t_mir.elapsed().as_secs_f64() * 1000.0,
                module_codegen.module_llvm.ir.functions.len()
            );
        }
        let cost = module_codegen
            .module_llvm
            .ir
            .functions
            .iter()
            .map(|f| f.insts.len() as u64 + 1)
            .sum::<u64>()
            .max(1);

        (module_codegen, cost)
    }
}

pub(crate) fn module_codegen(
    backend: &WzCodegenBackend,
    tcx: TyCtxt<'_>,
    cgu_name: Symbol,
) -> ModuleCodegen<WzModule> {
    let cgu = tcx.codegen_unit(cgu_name);
    let cgu_items = cgu.items_in_deterministic_order(tcx);

    let record_ir_dbg_anchors =
        tcx.sess.opts.debuginfo != DebugInfo::None
            && (opt_level_from_rustc(tcx.sess.opts.optimize) == OptLevel::None
                || backend.optimizer.0.preserves_inst_ids());
    let target = target_spec_from_sess(tcx.sess);
    let line_tables_only = !default_emitter_for(&target, Arc::clone(&backend.emitter.0))
        .consumes_debug_vars()
        || !matches!(
            tcx.sess.opts.debuginfo,
            DebugInfo::Full | DebugInfo::Limited
        );
    let record_var_dbg = record_ir_dbg_anchors && !line_tables_only;
    let mut cx = WzCodegenCx::new_with_dbg_mode(
        tcx,
        cgu_name.to_string(),
        record_ir_dbg_anchors,
        record_var_dbg,
    );
    cx.set_debug_line_tables_only(line_tables_only);

    for &(mono_item, data) in &cgu_items {
        predefine_mono_item(&mut cx, mono_item, data);
    }

    // Define statics before functions so same-CGU immutable `.rodata` statics (e.g.
    // `zmij::STATIC_DATA`) already have their concrete bytes populated during MIR/SIMD lowering.
    for &(mono_item, _) in &cgu_items {
        if matches!(mono_item, MonoItem::Static(_)) {
            define_mono_item(&mut cx, mono_item);
        }
    }
    for &(mono_item, _) in &cgu_items {
        if !matches!(mono_item, MonoItem::Static(_)) {
            define_mono_item(&mut cx, mono_item);
        }
    }

    // If this CGU holds the Rust entry point (or is the primary CGU for an
    // upstream `main`), synthesize the C `main` wrapper calling `lang_start`.
    maybe_create_entry_wrapper::<WzBuilder<'_, '_>>(&cx, cgu);

    let is_pure_rlib = !tcx.sess.opts.test
        && !tcx.crate_types().is_empty()
        && non_rlib_crate_types(tcx.crate_types()).is_empty();
    let module = cx
        .finalize()
        .with_target_machine(backend.make_target_machine_for_crate(tcx.sess, is_pure_rlib));

    ModuleCodegen::new_regular(cgu_name.to_string(), module)
}

fn predefine_mono_item<'tcx>(
    cx: &mut WzCodegenCx<'tcx>,
    mono_item: MonoItem<'tcx>,
    data: MonoItemData,
) {
    let symbol_name = mono_item.symbol_name(cx.tcx).name;
    match mono_item {
        MonoItem::Static(def_id) => {
            cx.predefine_static(def_id, data.linkage, data.visibility, symbol_name);
        }
        MonoItem::Fn(instance) => {
            cx.predefine_fn(instance, data.linkage, data.visibility, symbol_name);
        }
        MonoItem::GlobalAsm(_) => {}
    }
}

fn define_mono_item<'tcx>(cx: &mut WzCodegenCx<'tcx>, mono_item: MonoItem<'tcx>) {
    match mono_item {
        MonoItem::Static(def_id) => {
            use rustc_codegen_ssa::traits::StaticCodegenMethods;
            cx.codegen_static(def_id);
        }
        MonoItem::Fn(instance) => {
            codegen_mir::<WzBuilder<'_, 'tcx>>(cx, instance);
        }
        MonoItem::GlobalAsm(item_id) => {
            rustc_codegen_ssa::base::codegen_global_asm(cx, item_id);
        }
    }
}

/// Emits a lazy `.rcgu.o` stub containing a non-empty dummy read-only section
/// (avoiding MSVC `link.exe`'s 0-section COFF bug) with a unique `__wz_deferred_<hash>`
/// sentinel symbol and a non-alloc `.wzir` section holding `wzlt_bytes`.
///
/// No real Rust function or data symbol name is ever defined here, so passing the
/// untouched `.rlib` to the linker preserves all bundled native `.lib`/C objects
/// with zero duplicate-symbol errors.
pub fn emit_lazy_stub_object(
    module_name: &str,
    target: &TargetSpec,
    wzlt_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-lazy-stub-v1");
    hash_field(&mut h, module_name.as_bytes());
    if let Some(env_digest) = wz_runtime::lto_envelope::LtoEnvelopeRef::header_digest(wzlt_bytes) {
        hash_field(&mut h, &env_digest);
    } else {
        hash_field(&mut h, wzlt_bytes);
    }
    let digest = h.finalize();
    let hex = digest.to_hex();
    let sentinel = format!("{}{}", wz_runtime::DEFERRED_SYMBOL_PREFIX, &hex[..16]);

    let is_coff = target.object_format() == ObjectFormat::Coff;
    let mut obj = ObjectModule::new(*target);
    obj.options = ObjectOptions {
        unwind_info: false,
        fold_identical: false,
        fold_rodata: false,
        fold_relro: false,
        cold_section_split: false,
        emit_addrsig: false,
        emit_per_symbol_comdats: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    obj.data.push(ObjDataObject {
        symbol: SymbolDecl {
            id: ObjSymbolId(0),
            name: sentinel.clone(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: false,
        },
        section: SectionKind::Rodata,
        bytes: vec![0u8; 8],
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: is_coff.then_some(sentinel),
        section_override: is_coff.then(|| ".rdata$wzd".to_owned()),
    });
    obj.embedded_wzir = Some(wzlt_bytes.to_vec());
    wz_obj::write_object(target, &obj, &obj.options)
        .map_err(|e| format!("failed to emit lazy stub object for `{module_name}`: {e}"))
}

/// Minimal subset of `ModuleConfig` flags required by [`emit_module_artifacts_fallible`].
#[derive(Clone, Copy)]
pub(crate) struct EmitArtifactFlags {
    pub emit_ir: bool,
    pub emit_bc: bool,
    pub emit_asm: bool,
    pub emit_obj: EmitObj,
}

impl EmitArtifactFlags {
    fn from_module_config(config: &ModuleConfig) -> Self {
        Self {
            emit_ir: config.emit_ir,
            emit_bc: config.emit_bc,
            emit_asm: config.emit_asm,
            emit_obj: config.emit_obj,
        }
    }
}

pub(crate) fn resolve_artifact_kind(
    module: &ModuleCodegen<WzModule>,
    tm: &WzTargetMachine,
) -> ObjectArtifactKind {
    let regular_no_asm =
        module.kind == ModuleKind::Regular && module.module_llvm.ir.global_asm.is_empty();
    if regular_no_asm && (tm.lazy_rlib || tm.defer_local_codegen) {
        ObjectArtifactKind::LazyStubWithWzir
    } else if regular_no_asm && tm.embed_wzir {
        ObjectArtifactKind::NativeWithWzir
    } else {
        ObjectArtifactKind::NativeOnly
    }
}

fn emit_module_artifacts(
    cgcx: &CodegenContext,
    shared_emitter: &SharedEmitter,
    module: &mut WzModule,
    kind: ModuleKind,
    config: &ModuleConfig,
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    threads: usize,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> CompiledModule {
    emit_module_artifacts_fallible_with_nounwind(
        &cgcx.output_filenames,
        module,
        kind,
        EmitArtifactFlags::from_module_config(config),
        tm,
        opts,
        threads,
        artifact_kind,
        wzir_bytes,
        extern_nounwind,
    )
    .unwrap_or_else(|e| emit_shared_fatal(shared_emitter, e))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_module_artifacts_fallible(
    output_filenames: &OutputFilenames,
    module: &mut WzModule,
    kind: ModuleKind,
    flags: EmitArtifactFlags,
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    threads: usize,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
) -> Result<CompiledModule, String> {
    emit_module_artifacts_fallible_with_nounwind(
        output_filenames,
        module,
        kind,
        flags,
        tm,
        opts,
        threads,
        artifact_kind,
        wzir_bytes,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_module_artifacts_fallible_with_nounwind(
    output_filenames: &OutputFilenames,
    module: &mut WzModule,
    kind: ModuleKind,
    flags: EmitArtifactFlags,
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    threads: usize,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Result<CompiledModule, String> {
    let emitter = tm.emitter.as_ref();
    maybe_dump_ir_module(&module.name, &module.ir);

    let mut object_path = None;
    let mut assembly_path = None;
    let mut ir_path = None;
    let mut bytecode_path = None;

    if flags.emit_ir {
        let path = output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, &module.name);
        let text = print_module(&module.ir);
        fs::write(&path, text)
            .map_err(|e| format!("failed to write wz-ir `{}`: {e}", path.display()))?;
        ir_path = Some(path);
    }

    if flags.emit_bc || flags.emit_obj == EmitObj::Bitcode {
        let path = output_filenames.temp_path_for_cgu(OutputType::Bitcode, &module.name);
        let bytes = encode_wzlt_bundle_full(module, true)?;
        fs::write(&path, &bytes)
            .map_err(|e| format!("failed to write WZLT bitcode `{}`: {e}", path.display()))?;
        bytecode_path = Some(path);
    }

    if flags.emit_asm || matches!(flags.emit_obj, EmitObj::ObjectCode(_)) {
        // Demote `AvailableExternally` imports and GC unreachable ThinLTO clones in place
        // once before emission so backend emitters receive a clean module and avoid
        // cloning the entire `IrModule`.
        demote_available_externally_in_place(&mut module.ir);
    }

    if flags.emit_asm {
        let path = output_filenames.temp_path_for_cgu(OutputType::Assembly, &module.name);
        let asm = emitter.emit_assembly(&module.ir, &module.ir.target, opts)?;
        fs::write(&path, asm)
            .map_err(|e| format!("failed to write asm `{}`: {e}", path.display()))?;
        assembly_path = Some(path);
    }

    if matches!(flags.emit_obj, EmitObj::ObjectCode(_)) {
        let path = output_filenames.temp_path_for_cgu(OutputType::Object, &module.name);

        let computed_wzir: Option<Vec<u8>>;
        let wzir_from_current_module =
            wzir_bytes.is_none() && artifact_kind != ObjectArtifactKind::NativeOnly;
        let eff_wzir = if let Some(b) = wzir_bytes {
            Some(b)
        } else if artifact_kind != ObjectArtifactKind::NativeOnly {
            // Embedded `.rlib` `.wzir` bundles are consumed via `decode_wzlt_bundle_full`
            // and header-only `ReachSummary`, never `decode_wzlt_summary`, so omit the
            // duplicate JSON `ModuleSummary`.
            computed_wzir = Some(encode_wzlt_bundle_full(module, false)?);
            computed_wzir.as_deref()
        } else {
            None
        };

        // Whole-object `WFC6` tier (in-RAM): kept separate from `<depot>/ed1/mono` so large
        // `.obj` files never evict or slow publication of compact `WFC6_NS_MONO_BODY` entries.
        // Skip at `-O0` where cold-build reuse is negligible and hashing/copying adds overhead.
        let obj_cache = if opts.opt_level == OptLevel::None {
            None
        } else {
            active_object_cache()
        };
        let need_mono = artifact_kind != ObjectArtifactKind::LazyStubWithWzir
            && is_mono_cache_enabled_for(opts.opt_level)
            && active_content_cache().is_some();
        let build_id = if obj_cache.is_some() || need_mono {
            compiler_build_id(tm.settings.rustc_version)
        } else {
            None
        };
        let cache_key = obj_cache.as_ref().and_then(|_| {
            build_id.map(|bid| {
                let mut k = object_cache_key_with_kind_inner(
                    &bid,
                    &tm.settings,
                    &module.ir.target,
                    emitter,
                    opts,
                    module,
                    artifact_kind,
                    eff_wzir,
                    wzir_from_current_module,
                    extern_nounwind,
                );
                if opts.opt_level == OptLevel::None && !tm.patchable_o0 {
                    let mut kh = blake3::Hasher::new();
                    kh.update(&k);
                    kh.update(b":no_patchable_o0");
                    k = *kh.finalize().as_bytes();
                }
                k
            })
        });
        let cached = match (&obj_cache, cache_key) {
            (Some(c), Some(k)) => c.get(WFC6_NS_OBJECT, k),
            _ => None,
        };
        let mono_info = if need_mono {
            build_id.map(|bid| {
                let unwind_model = match module.ir.target.os {
                    Os::Windows => "win64_seh",
                    Os::MacOs => "macho_compact",
                    _ => "eh_frame",
                };
                MonoEmitInfo {
                    build_id: bid,
                    cpu_tune: tm.settings.target_cpu.clone(),
                    reloc_model: tm.settings.reloc_model.clone(),
                    unwind_model: unwind_model.to_owned(),
                }
            })
        } else {
            None
        };

        let write_res = if let Some(hit) = cached {
            fs::write(&path, hit.as_bytes())
        } else {
            let bytes = match artifact_kind {
                ObjectArtifactKind::LazyStubWithWzir => {
                    let payload = eff_wzir.expect("LazyStubWithWzir always carries WZLT bytes");
                    emit_lazy_stub_object(&module.name, &module.ir.target, payload)?
                }
                ObjectArtifactKind::NativeWithWzir => emitter
                    .emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
                        module,
                        &module.ir.target,
                        opts,
                        eff_wzir,
                        mono_info.as_ref(),
                        threads,
                        tm.patchable_o0,
                        extern_nounwind,
                    )?,
                ObjectArtifactKind::NativeOnly => emitter
                    .emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
                        module,
                        &module.ir.target,
                        opts,
                        None,
                        mono_info.as_ref(),
                        threads,
                        tm.patchable_o0,
                        extern_nounwind,
                    )?,
            };
            if let (Some(c), Some(k)) = (&obj_cache, cache_key) {
                let shared: Arc<[u8]> = bytes.into();
                c.put(WFC6_NS_OBJECT, k, Arc::clone(&shared));
                fs::write(&path, &*shared)
            } else {
                fs::write(&path, &bytes)
            }
        };

        write_res.map_err(|e| format!("failed to write object `{}`: {e}", path.display()))?;
        object_path = Some(path);
    }

    Ok(CompiledModule {
        name: module.name.clone(),
        kind,
        object: object_path,
        dwarf_object: None,
        bytecode: bytecode_path,
        assembly: assembly_path,
        llvm_ir: ir_path,
        global_asm_object: None,
    })
}

/// Streams `!<arch>\n` member headers using `BufReader` + `Seek`, skipping symbol tables
/// and non-object members (`lib.rmeta`, etc.) without reading their payloads, and invokes
/// `pred` on each `.o`/`.obj` member until one matches.
///
/// Handles SVR4/GNU/MSVC `//` long-name tables and BSD `#1/<len>` extended filenames with
/// strict bounds checks. Returns `false` on I/O errors or malformed archives.
fn rlib_any_object_member(path: &std::path::Path, mut pred: impl FnMut(&[u8]) -> bool) -> bool {
    use std::io::{BufReader, Read, Seek, SeekFrom};

    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let file_len = meta.len();
    const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
    if file_len < AR_MAGIC.len() as u64 {
        return false;
    }

    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    if reader.read_exact(&mut magic).is_err() || &magic != AR_MAGIC {
        return false;
    }

    let mut pos: u64 = AR_MAGIC.len() as u64;
    let mut long_names: Vec<u8> = Vec::new();
    let mut member_buf: Vec<u8> = Vec::new();
    let mut hdr = [0u8; 60];

    while pos < file_len {
        let Some(hdr_end) = pos.checked_add(60).filter(|&e| e <= file_len) else {
            return false;
        };
        if reader.read_exact(&mut hdr).is_err() || &hdr[58..60] != b"`\n" {
            return false;
        }
        let Ok(raw_name) = std::str::from_utf8(&hdr[0..16]) else {
            return false;
        };
        let Ok(size_str) = std::str::from_utf8(&hdr[48..58]) else {
            return false;
        };
        let Ok(size) = size_str.trim().parse::<u64>() else {
            return false;
        };
        let Some(body_end) = hdr_end.checked_add(size).filter(|&e| e <= file_len) else {
            return false;
        };
        let Some(next_pos) = body_end.checked_add(size & 1).map(|e| e.min(file_len)) else {
            return false;
        };
        let pad = next_pos - body_end;
        let trimmed = raw_name.trim_end();

        if trimmed == "/" || trimmed == "/SYM64/" {
            let Ok(delta) = i64::try_from(size.saturating_add(pad)) else {
                return false;
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return false;
            }
            pos = next_pos;
            continue;
        }
        if trimmed == "//" {
            let Ok(table_len) = usize::try_from(size) else {
                return false;
            };
            long_names.clear();
            if reader.by_ref().take(size).read_to_end(&mut long_names).is_err()
                || long_names.len() != table_len
            {
                return false;
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return false;
            }
            pos = next_pos;
            continue;
        }

        let (name, payload_size) = if let Some(len_str) = trimmed.strip_prefix("#1/") {
            let Ok(name_len) = len_str.trim().parse::<usize>() else {
                return false;
            };
            let name_len_u64 = name_len as u64;
            if name_len_u64 > size {
                return false;
            }
            let mut name_bytes = vec![0u8; name_len];
            if reader.read_exact(&mut name_bytes).is_err() {
                return false;
            }
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let Ok(name) = std::str::from_utf8(&name_bytes[..end]) else {
                return false;
            };
            (name.to_owned(), size - name_len_u64)
        } else if let Some(off_str) = trimmed.strip_prefix('/') {
            let Ok(off) = off_str.trim().parse::<usize>() else {
                return false;
            };
            let Some(tail) = long_names.get(off..) else {
                return false;
            };
            let end = tail
                .iter()
                .position(|&b| b == 0 || b == b'\n')
                .unwrap_or(tail.len());
            let slice = tail[..end].strip_suffix(b"/").unwrap_or(&tail[..end]);
            (String::from_utf8_lossy(slice).into_owned(), size)
        } else {
            (trimmed.trim_end_matches('/').to_owned(), size)
        };

        if !name.starts_with("__.SYMDEF") && is_object_member_name(&name) {
            let Ok(plen) = usize::try_from(payload_size) else {
                return false;
            };
            member_buf.clear();
            if reader
                .by_ref()
                .take(payload_size)
                .read_to_end(&mut member_buf)
                .is_err()
                || member_buf.len() != plen
            {
                return false;
            }
            if pred(&member_buf) {
                return true;
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return false;
            }
        } else {
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return false;
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return false;
            }
        }
        pos = next_pos;
    }
    false
}

/// Returns `true` if `rlib_path` is a static archive containing at least one object
/// member with an embedded non-alloc `.wzir` (`__WZIR,__wzir`) section.
fn rlib_contains_wzir(rlib_path: &std::path::Path) -> bool {
    rlib_any_object_member(rlib_path, |bytes| {
        wz_obj::read_embedded_wzir(bytes).is_some()
    })
}

fn rlib_contains_lazy_stub(path: &std::path::Path) -> bool {
    rlib_any_object_member(path, |bytes| {
        wz_obj::inspect_wzir_member(bytes)
            .is_ok_and(|info| info.wzir.is_some() && info.is_deferred)
    })
}

struct PendingWzirMember {
    member_name: String,
    bytes: Vec<u8>,
    summary: Option<WzSymbolSummary>,
}

struct ScannedLazyArchive {
    cnum: rustc_hir::def_id::CrateNum,
    crate_name: String,
    has_wzir: bool,
    all_wzir_lazy: bool,
    pending_wzir: Vec<PendingWzirMember>,
    native_members: Vec<(String, Vec<u8>)>,
    native_undefs: Vec<String>,
}

struct ScannedArchive {
    has_wzir: bool,
    wzir_modules: Vec<LtoInputModule>,
    native_undefs: Vec<String>,
}

fn scan_rlib_archive_lazy(
    cnum: rustc_hir::def_id::CrateNum,
    crate_name: String,
    rlib_path: PathBuf,
    parse_wzir: bool,
) -> Result<ScannedLazyArchive, String> {
    use std::io::{BufReader, Read, Seek, SeekFrom};

    let empty = || ScannedLazyArchive {
        cnum,
        crate_name: crate_name.clone(),
        has_wzir: false,
        all_wzir_lazy: false,
        pending_wzir: Vec::new(),
        native_members: Vec::new(),
        native_undefs: Vec::new(),
    };

    let file = fs::File::open(&rlib_path)
        .map_err(|e| format!("failed to read rlib `{}`: {e}", rlib_path.display()))?;
    let Ok(meta) = file.metadata() else {
        return Ok(empty());
    };
    let file_len = meta.len();
    const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
    if file_len < AR_MAGIC.len() as u64 {
        return Ok(empty());
    }

    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    if reader.read_exact(&mut magic).is_err() || &magic != AR_MAGIC {
        return Ok(empty());
    }

    let mut pos: u64 = AR_MAGIC.len() as u64;
    let mut long_names: Vec<u8> = Vec::new();
    let mut member_buf: Vec<u8> = Vec::new();
    let mut hdr = [0u8; 60];

    let mut has_wzir = false;
    let mut all_wzir_lazy = true;
    let mut raw_wzir_members: Vec<(String, Vec<u8>)> = Vec::new();
    let mut native_spans: Vec<(String, u64, u64)> = Vec::new();
    let mut native_undefs = Vec::new();

    while pos < file_len {
        let Some(hdr_end) = pos.checked_add(60).filter(|&e| e <= file_len) else {
            return Ok(empty());
        };
        if reader.read_exact(&mut hdr).is_err() || &hdr[58..60] != b"`\n" {
            return Ok(empty());
        }
        let Ok(raw_name) = std::str::from_utf8(&hdr[0..16]) else {
            return Ok(empty());
        };
        let Ok(size_str) = std::str::from_utf8(&hdr[48..58]) else {
            return Ok(empty());
        };
        let Ok(size) = size_str.trim().parse::<u64>() else {
            return Ok(empty());
        };
        let Some(body_end) = hdr_end.checked_add(size).filter(|&e| e <= file_len) else {
            return Ok(empty());
        };
        let Some(next_pos) = body_end.checked_add(size & 1).map(|e| e.min(file_len)) else {
            return Ok(empty());
        };
        let pad = next_pos - body_end;
        let trimmed = raw_name.trim_end();

        if trimmed == "/" || trimmed == "/SYM64/" {
            let Ok(delta) = i64::try_from(size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }
        if trimmed == "//" {
            let Ok(table_len) = usize::try_from(size) else {
                return Ok(empty());
            };
            long_names.clear();
            if reader.by_ref().take(size).read_to_end(&mut long_names).is_err()
                || long_names.len() != table_len
            {
                return Ok(empty());
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }

        let (name, payload_off, payload_size) = if let Some(len_str) = trimmed.strip_prefix("#1/") {
            let Ok(name_len) = len_str.trim().parse::<usize>() else {
                return Ok(empty());
            };
            let name_len_u64 = name_len as u64;
            if name_len_u64 > size {
                return Ok(empty());
            }
            let mut name_bytes = vec![0u8; name_len];
            if reader.read_exact(&mut name_bytes).is_err() {
                return Ok(empty());
            }
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let Ok(name) = std::str::from_utf8(&name_bytes[..end]) else {
                return Ok(empty());
            };
            (name.to_owned(), hdr_end + name_len_u64, size - name_len_u64)
        } else if let Some(off_str) = trimmed.strip_prefix('/') {
            let Ok(off) = off_str.trim().parse::<usize>() else {
                return Ok(empty());
            };
            let Some(tail) = long_names.get(off..) else {
                return Ok(empty());
            };
            let end = tail
                .iter()
                .position(|&b| b == 0 || b == b'\n')
                .unwrap_or(tail.len());
            let slice = tail[..end].strip_suffix(b"/").unwrap_or(&tail[..end]);
            (String::from_utf8_lossy(slice).into_owned(), hdr_end, size)
        } else {
            (trimmed.trim_end_matches('/').to_owned(), hdr_end, size)
        };

        // Skip symbol tables and `.rmeta` metadata blobs without reading payloads into RAM;
        // preserve all non-`.wzir` archive members (including Windows COFF short-import
        // `*.dll` entries and bundled native libs/objects) when rebuilding eager `.rlib`s.
        let lower_name = name.to_ascii_lowercase();
        if name.starts_with("__.SYMDEF")
            || lower_name == "lib.rmeta"
            || lower_name.ends_with(".rmeta")
        {
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }

        if is_object_member_name(&name) {
            let Ok(plen) = usize::try_from(payload_size) else {
                return Ok(empty());
            };
            member_buf.clear();
            if reader
                .by_ref()
                .take(payload_size)
                .read_to_end(&mut member_buf)
                .is_err()
                || member_buf.len() != plen
            {
                return Ok(empty());
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return Ok(empty());
            }
            match wz_obj::inspect_wzir_member(&member_buf) {
                Ok(info) => {
                    if let Some(wzir_bytes) = info.wzir {
                        has_wzir = true;
                        let is_lazy = info.is_deferred;
                        if !is_lazy {
                            all_wzir_lazy = false;
                            if !parse_wzir {
                                // Mixed `[lazy, eager, ...]` archive under lazy-only mode: discard
                                // earlier lazy payloads immediately since this archive will not be absorbed.
                                raw_wzir_members.clear();
                            }
                        }
                        if parse_wzir || all_wzir_lazy {
                            raw_wzir_members.push((name, wzir_bytes));
                        }
                    } else {
                        native_undefs.extend(info.undefined_symbols);
                        if parse_wzir {
                            native_spans.push((name, payload_off, payload_size));
                        }
                    }
                }
                Err(_) => {
                    if parse_wzir {
                        native_spans.push((name, payload_off, payload_size));
                    }
                }
            }
        } else {
            if parse_wzir {
                native_spans.push((name, payload_off, payload_size));
            }
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
        }
        pos = next_pos;
    }

    if !has_wzir {
        all_wzir_lazy = false;
    }
    // Only read back non-`.wzir` archive members when this `.rlib` will actually be
    // rebuilt into a native-only archive (eager `.rlib` absorbed by cross-crate LTO).
    let native_members = if has_wzir && !all_wzir_lazy && parse_wzir {
        let mut out = Vec::with_capacity(native_spans.len());
        for (name, offset, size) in native_spans {
            let Ok(plen) = usize::try_from(size) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Start(offset)).is_err() {
                return Ok(empty());
            }
            let mut buf = vec![0u8; plen];
            if reader.read_exact(&mut buf).is_err() {
                return Ok(empty());
            }
            out.push((name, buf));
        }
        out
    } else {
        Vec::new()
    };
    let pending_wzir = if parse_wzir || all_wzir_lazy {
        raw_wzir_members
            .into_iter()
            .map(|(member_name, wzir_bytes)| {
                let summary = decode_wzlt_reach_summary(&wzir_bytes);
                PendingWzirMember {
                    member_name,
                    bytes: wzir_bytes,
                    summary,
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(ScannedLazyArchive {
        cnum,
        crate_name,
        has_wzir,
        all_wzir_lazy,
        pending_wzir,
        native_members,
        native_undefs,
    })
}

fn scan_rlib_archive(
    cnum: rustc_hir::def_id::CrateNum,
    crate_name: String,
    rlib_path: PathBuf,
    parse_wzir: bool,
) -> Result<ScannedArchive, String> {
    let lazy = scan_rlib_archive_lazy(cnum, crate_name, rlib_path.clone(), parse_wzir)?;
    let mut wzir_modules = Vec::with_capacity(lazy.pending_wzir.len());
    for pending in lazy.pending_wzir {
        let (ir, mut meta) = decode_wzlt_bundle_full(&pending.bytes).map_err(|e| {
            format!(
                "failed to decode WZLT in `{}` member `{}`: {e}",
                rlib_path.display(),
                pending.member_name
            )
        })?;
        if meta.module_name.is_empty() {
            meta.module_name = format!("{}.{}", lazy.crate_name, pending.member_name);
        }
        wzir_modules.push(LtoInputModule {
            crate_name: lazy.crate_name.clone(),
            is_local: false,
            ir,
            meta,
        });
    }
    Ok(ScannedArchive {
        has_wzir: lazy.has_wzir,
        wzir_modules,
        native_undefs: lazy.native_undefs,
    })
}

fn symbol_name_variants(name: &str) -> impl Iterator<Item = &str> {
    let stripped_v = name.strip_prefix('\x01');
    let base = stripped_v.unwrap_or(name);
    let stripped_u = base.strip_prefix('_');
    let stripped_imp = base.strip_prefix("__imp_");
    [Some(name), stripped_v, stripped_u, stripped_imp]
        .into_iter()
        .flatten()
}

/// Fast conservative BFS reachability filter over compact [`WzSymbolSummary`] records.
///
/// `local_summaries` holds already-decoded modules (local lazy CGUs and any legacy `.rlib`
/// members lacking `ReachSummary`). Returns a `Vec<bool>` aligned with `pending_summaries`
/// marking every `.rlib` member that must be fully decoded for cross-crate LTO.
fn select_reachable_rlib_members<'a>(
    local_summaries: &'a [WzSymbolSummary],
    pending_summaries: &[&'a WzSymbolSummary],
    external_roots: &HashSet<String>,
) -> Vec<bool> {
    let n_local = local_summaries.len();
    let total = n_local + pending_summaries.len();
    if pending_summaries.is_empty() {
        return Vec::new();
    }

    let all_summaries: Vec<&'a WzSymbolSummary> = local_summaries
        .iter()
        .chain(pending_summaries.iter().copied())
        .collect();

    let mut sym_owners: FxHashMap<&'a str, Vec<usize>> = FxHashMap::default();
    let mut sym_g_edges: FxHashMap<&'a str, Vec<&'a [String]>> = FxHashMap::default();
    let mut sym_l_edges: FxHashMap<&'a str, Vec<(usize, &'a [u32])>> = FxHashMap::default();

    for (m, &s) in all_summaries.iter().enumerate() {
        for name in &s.defined_funcs {
            sym_owners.entry(name.as_str()).or_default().push(m);
        }
        for name in &s.defined_data {
            sym_owners.entry(name.as_str()).or_default().push(m);
        }
        for (alias_name, _) in &s.aliases {
            sym_owners.entry(alias_name.as_str()).or_default().push(m);
        }
        for (def_name, refs) in &s.def_refs {
            sym_g_edges
                .entry(def_name.as_str())
                .or_default()
                .push(refs.as_slice());
        }
        for (def_name, lrefs) in &s.def_local_refs {
            sym_l_edges
                .entry(def_name.as_str())
                .or_default()
                .push((m, lrefs.as_slice()));
        }
    }

    let mut live = vec![false; total];
    let mut visited_g: FxHashSet<&'a str> = FxHashSet::default();
    let mut visited_l: FxHashSet<(usize, u32)> = FxHashSet::default();
    let mut global_q: VecDeque<&'a str> = VecDeque::new();
    let mut local_q: VecDeque<(usize, u32)> = VecDeque::new();

    let enqueue_global =
        |name: &str, visited_g: &mut FxHashSet<&'a str>, global_q: &mut VecDeque<&'a str>| {
            for cand in symbol_name_variants(name) {
                if let Some((&k, _)) = sym_owners.get_key_value(cand)
                    && visited_g.insert(k)
                {
                    global_q.push_back(k);
                }
            }
        };
    let enqueue_local = |m: usize,
                         lid: u32,
                         visited_l: &mut FxHashSet<(usize, u32)>,
                         local_q: &mut VecDeque<(usize, u32)>| {
        if visited_l.insert((m, lid)) {
            local_q.push_back((m, lid));
        }
    };

    for root in external_roots {
        enqueue_global(root.as_str(), &mut visited_g, &mut global_q);
    }
    for (m, &s) in all_summaries.iter().enumerate() {
        if s.has_global_asm {
            live[m] = true;
        }
        for u in &s.used_symbols {
            live[m] = true;
            enqueue_global(u.as_str(), &mut visited_g, &mut global_q);
        }
        for r in &s.root_link_section_syms {
            live[m] = true;
            enqueue_global(r.as_str(), &mut visited_g, &mut global_q);
        }
        for &lid in &s.root_local_nodes {
            live[m] = true;
            enqueue_local(m, lid, &mut visited_l, &mut local_q);
        }
    }

    while !global_q.is_empty() || !local_q.is_empty() {
        while let Some(sym) = global_q.pop_front() {
            if let Some(owners) = sym_owners.get(sym) {
                for &m in owners {
                    live[m] = true;
                }
            }
            if let Some(g_lists) = sym_g_edges.get(sym) {
                for &gs in g_lists {
                    for g in gs {
                        enqueue_global(g.as_str(), &mut visited_g, &mut global_q);
                    }
                }
            }
            if let Some(l_lists) = sym_l_edges.get(sym) {
                for &(m, ls) in l_lists {
                    live[m] = true;
                    for &lid in ls {
                        enqueue_local(m, lid, &mut visited_l, &mut local_q);
                    }
                }
            }
        }
        while let Some((m, lid)) = local_q.pop_front() {
            live[m] = true;
            if let Some((gs, ls)) = all_summaries[m].local_nodes.get(lid as usize) {
                for g in gs {
                    enqueue_global(g.as_str(), &mut visited_g, &mut global_q);
                }
                for &nl in ls {
                    enqueue_local(m, nl, &mut visited_l, &mut local_q);
                }
            }
        }
    }

    live.split_off(n_local)
}

fn is_rust_mangled_symbol(name: &str) -> bool {
    let s = name.strip_prefix('\x01').unwrap_or(name);
    let s = s.strip_prefix("__").or_else(|| s.strip_prefix('_')).unwrap_or("");
    s.starts_with("ZN")
        || (s.starts_with('R')
            && matches!(
                s.as_bytes().get(1),
                Some(b'C' | b'M' | b'X' | b'Y' | b'N' | b'I' | b'B' | b'0'..=b'9')
            ))
}

fn collect_pure_exe_public_exports(
    crate_info: &CrateInfo,
    lto_inputs: &[LtoInputModule],
) -> HashSet<String> {
    let mut pub_exp = HashSet::new();
    add_standard_runtime_roots(&mut pub_exp);
    for name in &crate_info.exported_symbols_for_lto {
        if !is_rust_mangled_symbol(name) {
            pub_exp.insert(name.clone());
        }
    }
    for &ct in &crate_info.crate_types {
        if let Some(exports) = crate_info.exported_symbols.get(&ct) {
            for sym in exports {
                if !is_rust_mangled_symbol(&sym.name) {
                    pub_exp.insert(sym.name.clone());
                }
                if let Some(ref ln) = sym.link_name
                    && !is_rust_mangled_symbol(ln)
                {
                    pub_exp.insert(ln.clone());
                }
            }
        }
        if let Some(linked) = crate_info.linked_symbols.get(&ct) {
            for (name, _) in linked {
                if !is_rust_mangled_symbol(name) {
                    pub_exp.insert(name.clone());
                }
            }
        }
    }
    for im in lto_inputs {
        if !im.is_local {
            continue;
        }
        for f in &im.ir.functions {
            if f.meta.linkage == IrLinkage::External && !is_rust_mangled_symbol(&f.name) {
                pub_exp.insert(f.name.clone());
            }
        }
        for a in &im.ir.aliases {
            if a.linkage == IrLinkage::External && !is_rust_mangled_symbol(&a.name) {
                pub_exp.insert(a.name.clone());
            }
        }
        for (di, d) in im.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            if !im.meta.extern_data.contains(&did)
                && d.linkage == IrLinkage::External
                && !is_rust_mangled_symbol(&d.name)
            {
                pub_exp.insert(d.name.clone());
            }
        }
    }
    crate::lto::expand_root_name_variants(&mut pub_exp);
    pub_exp
}

fn add_standard_runtime_roots(roots: &mut HashSet<String>) {
    let mut keep = |name: &str| {
        roots.insert(name.to_owned());
    };
    keep("main");
    keep("wmain");
    keep("WinMain");
    keep("wWinMain");
    keep("DllMain");
    keep("_DllMainCRTStartup");
    keep("_start");
    keep("mainCRTStartup");
    keep("wmainCRTStartup");
    keep("_tls_used");
    keep("__CxxFrameHandler3");
    keep("rust_eh_personality");
    keep("rust_begin_unwind");
    keep("rust_panic");
    keep("__rust_start_panic");
    keep("__rust_panic_cleanup");
    keep("__rust_drop_panic");
    keep("__rust_foreign_exception");
    keep("__rust_probestack");
    keep("__rg_oom");
    keep("__rdl_oom");
    keep("__rust_alloc_error_handler");
    keep("__rust_alloc_error_handler_should_panic");
    keep("__rust_alloc_error_handler_should_panic_v2");
    keep("__rust_no_alloc_shim_is_unstable_v2");
    for prefix in ["__rust_", "__rg_", "__rdl_"] {
        for op in ["alloc", "dealloc", "realloc", "alloc_zeroed"] {
            roots.insert(format!("{prefix}{op}"));
        }
    }
}

/// Replaces an eager+`.wzir` `.rlib` path inside `crate_info.used_crate_source` with a
/// temp archive holding only its non-`.wzir` native object members (plus a 1-symbol dummy
/// `.obj` when empty so MSVC `link.exe` never sees a 0-member archive) without mutating the
/// original `.rlib` on disk.
#[allow(clippy::too_many_arguments)]
fn replace_rlib_with_native_only_archive(
    sess: &Session,
    target: &TargetSpec,
    outputs: &OutputFilenames,
    crate_info: &mut CrateInfo,
    cnum: rustc_hir::def_id::CrateNum,
    crate_name: &str,
    native_members: &[(String, Vec<u8>)],
    temp_archives: &mut Vec<PathBuf>,
) -> Result<(), String> {
    use rustc_codegen_ssa::back::archive::{
        ArArchiveBuilderBuilder, ArchiveBuilderBuilder, ArchiveEntryKind,
    };

    let stem = format!("{crate_name}.wz_native_only");
    let out_ext = if target.object_format() == ObjectFormat::Coff {
        "lib"
    } else {
        "a"
    };
    let tmp_base = outputs.temp_path_for_cgu(OutputType::Object, &stem);
    let archive_path = tmp_base.with_extension(out_ext);
    let staging_dir = tmp_base.with_extension("wz_native_tmp");
    let _ = fs::remove_dir_all(&staging_dir);
    fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("failed to create staging dir `{}`: {e}", staging_dir.display()))?;

    let mut staged_paths = Vec::new();
    if native_members.is_empty() {
        let dummy = emit_lazy_stub_object(&stem, target, &[])?;
        let obj_ext = if target.object_format() == ObjectFormat::Coff {
            "obj"
        } else {
            "o"
        };
        let p = staging_dir.join(format!("empty.{obj_ext}"));
        fs::write(&p, dummy)
            .map_err(|e| format!("failed to write dummy object `{}`: {e}", p.display()))?;
        staged_paths.push(p);
    } else {
        for (idx, (orig_name, bytes)) in native_members.iter().enumerate() {
            let safe_leaf = orig_name
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("member.o")
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect::<String>();
            let p = staging_dir.join(format!("{idx}_{safe_leaf}"));
            fs::write(&p, bytes)
                .map_err(|e| format!("failed to write native member `{}`: {e}", p.display()))?;
            staged_paths.push(p);
        }
    }

    let mut builder = ArArchiveBuilderBuilder.new_archive_builder(sess);
    for p in &staged_paths {
        builder.add_file(p, ArchiveEntryKind::Other);
    }
    if !builder.build(&archive_path, None) {
        return Err(format!(
            "failed to build filtered archive `{}`: empty archive",
            archive_path.display()
        ));
    }
    let _ = fs::remove_dir_all(&staging_dir);

    if let Some(src_arc) = crate_info.used_crate_source.get(&cnum) {
        let mut cloned = (**src_arc).clone();
        if let Some(ref mut path) = cloned.rlib {
            temp_archives.push(archive_path.clone());
            *path = archive_path;
        }
        crate_info
            .used_crate_source
            .insert(cnum, Arc::new(cloned));
    }
    Ok(())
}

/// Demand-driven cross-crate LTO and lazy `.rlib` materialization executed from `link()`
/// when `sess.lto()` is `No` or `ThinLocal` (including `WHIZZLER_LTO=auto` and
/// `WHIZZLER_DEV_LAZY=1`).
fn materialize_cross_crate_lto(
    sess: &Session,
    tm: &WzTargetMachine,
    lto_mode_opt: Option<WzLtoMode>,
    compiled_modules: &mut CompiledModules,
    crate_info: &mut CrateInfo,
    outputs: &OutputFilenames,
    temp_archives: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let absorb_eager = matches!(
        lto_mode_opt,
        Some(WzLtoMode::Auto | WzLtoMode::Thin | WzLtoMode::Fat)
    );
    let krate = crate_info.local_crate_name.as_str().to_owned();

    // 1. Inspect local regular `.rcgu.o` objects for embedded `.wzir` / lazy stubs in one pass.
    let mut local_lazy_indices: Vec<usize> = Vec::new();
    let mut local_has_wzir = false;
    let mut local_objs: Vec<(usize, Option<Vec<u8>>, bool, Vec<String>)> = Vec::new();
    for (idx, cm) in compiled_modules.modules.iter().enumerate() {
        if cm.kind != ModuleKind::Regular {
            continue;
        }
        let Some(ref path) = cm.object else {
            continue;
        };
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read local object `{}`: {e}", path.display()))?;
        let (wzir, is_lazy, undefs) = match wz_obj::inspect_wzir_member(&bytes) {
            Ok(info) => {
                let lazy = info.wzir.is_some() && info.is_deferred;
                (info.wzir, lazy, info.undefined_symbols)
            }
            Err(_) => (None, false, Vec::new()),
        };
        if wzir.is_some() {
            local_has_wzir = true;
        }
        if is_lazy {
            local_lazy_indices.push(idx);
        }
        local_objs.push((idx, wzir, is_lazy, undefs));
    }

    // 2. Scan linked non-sysroot `.rlib` archives in parallel (prebuilt sysroot `.rlib`s
    //    under `lib/rustlib/` never carry `.wzir`, and their runtime hook references are
    //    already rooted by `add_standard_runtime_roots`).
    let is_prebuilt_sysroot_rlib = |path: &std::path::Path| -> bool {
        let mut saw_lib = false;
        for comp in path.components() {
            let s = comp.as_os_str().to_string_lossy();
            if s.eq_ignore_ascii_case("rustlib") && saw_lib {
                return true;
            }
            saw_lib = s.eq_ignore_ascii_case("lib");
        }
        false
    };
    let rlib_jobs: Vec<(rustc_hir::def_id::CrateNum, String, PathBuf)> = crate_info
        .used_crates
        .iter()
        .filter_map(|&cnum| {
            let path = crate_info
                .used_crate_source
                .get(&cnum)?
                .rlib
                .as_ref()?
                .clone();
            if is_prebuilt_sysroot_rlib(&path) {
                return None;
            }
            let name = format!("c{}", cnum.as_u32());
            Some((cnum, name, path))
        })
        .collect();

    let num_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let scanned_res: Vec<Result<ScannedLazyArchive, String>> = if rlib_jobs.len() <= 4 {
        rlib_jobs
            .into_iter()
            .map(|(cnum, cname, path)| scan_rlib_archive_lazy(cnum, cname, path, absorb_eager))
            .collect()
    } else {
        let workers = num_cpus.min(rlib_jobs.len()).clamp(1, 16);
        let chunk_size = rlib_jobs.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in rlib_jobs.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|(cnum, cname, path)| {
                            scan_rlib_archive_lazy(
                                *cnum,
                                cname.clone(),
                                path.clone(),
                                absorb_eager,
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut out = Vec::new();
            for h in handles {
                out.extend(h.join().expect("rlib scan worker panicked"));
            }
            out
        })
    };

    let mut scanned = Vec::with_capacity(scanned_res.len());
    for r in scanned_res {
        scanned.push(r?);
    }

    let any_upstream_absorbed = scanned
        .iter()
        .any(|s| s.has_wzir && (s.all_wzir_lazy || absorb_eager));
    if local_lazy_indices.is_empty() && !any_upstream_absorbed {
        // Nothing lazy and no `.wzir`-bearing upstream crates to absorb.
        let _ = local_has_wzir;
        return Ok(());
    }

    // 3. Collect exact roots from allocator module, non-absorbed local objects,
    //    sysroot/native `.rlib`s, and bundled C `.lib`/`.o` members of absorbed `.rlib`s.
    let mut external_roots: HashSet<String> = HashSet::new();
    add_standard_runtime_roots(&mut external_roots);

    if let Some(ref alloc_mod) = compiled_modules.allocator_module
        && let Some(ref path) = alloc_mod.object
        && let Ok(bytes) = fs::read(path)
        && let Some(undefs) = wz_obj::read_undefined_symbols(&bytes)
    {
        external_roots.extend(undefs);
    }

    let mut lto_inputs: Vec<LtoInputModule> = Vec::new();
    let mut replaced_local_indices: HashSet<usize> = HashSet::new();

    for (idx, wzir_opt, is_lazy, undefs) in local_objs {
        if is_lazy {
            let wzir_bytes = wzir_opt.expect("lazy local object must carry .wzir");
            let (ir, mut meta) = decode_wzlt_bundle_full(&wzir_bytes)?;
            if meta.module_name.is_empty() {
                meta.module_name = compiled_modules.modules[idx].name.clone();
            }
            lto_inputs.push(LtoInputModule {
                crate_name: krate.clone(),
                is_local: true,
                ir,
                meta,
            });
            replaced_local_indices.insert(idx);
        } else {
            external_roots.extend(undefs);
        }
    }

    // Unconditionally preserve all crate-type exports (including `cdylib`/`dylib`/`staticlib`
    // re-exports of upstream `#[no_mangle]`/`#[export_name]` items) and LTO exports.
    let n_lto_exp = crate_info.exported_symbols_for_lto.len();
    external_roots.extend(crate_info.exported_symbols_for_lto.iter().cloned());
    let mut n_exports = 0usize;
    let mut n_linked = 0usize;
    for &ct in &crate_info.crate_types {
        if let Some(exports) = crate_info.exported_symbols.get(&ct) {
            n_exports += exports.len();
            for sym in exports {
                external_roots.insert(sym.name.clone());
                if let Some(ref ln) = sym.link_name {
                    external_roots.insert(ln.clone());
                }
            }
        }
        if let Some(linked) = crate_info.linked_symbols.get(&ct) {
            n_linked += linked.len();
            for (name, _) in linked {
                external_roots.insert(name.clone());
            }
        }
    }

    let is_pure_exe = !crate_info.crate_types.is_empty()
        && crate_info
            .crate_types
            .iter()
            .all(|ct| *ct == rustc_structures::CrateType::Executable);
    let public_exe_exports: Option<HashSet<String>> = if is_pure_exe {
        Some(collect_pure_exe_public_exports(crate_info, &lto_inputs))
    } else {
        None
    };

    if is_pure_exe {
        // Preserve any unmangled C-ABI local External definitions (`#[no_mangle]`/`#[export_name]`)
        // without rooting hundreds of internal Rust-mangled cross-CGU items.
        for im in &lto_inputs {
            if !im.is_local {
                continue;
            }
            for f in &im.ir.functions {
                if f.meta.linkage == IrLinkage::External && !is_rust_mangled_symbol(&f.name) {
                    external_roots.insert(f.name.clone());
                }
            }
            for a in &im.ir.aliases {
                if a.linkage == IrLinkage::External && !is_rust_mangled_symbol(&a.name) {
                    external_roots.insert(a.name.clone());
                }
            }
            for (di, d) in im.ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                if !im.meta.extern_data.contains(&did)
                    && d.linkage == IrLinkage::External
                    && !is_rust_mangled_symbol(&d.name)
                {
                    external_roots.insert(d.name.clone());
                }
            }
        }
    } else {
        // Non-executable outputs (`dylib`/`cdylib`/`staticlib`/`proc-macro`): keep all
        // `Linkage::External` definitions in local CGUs as roots.
        for im in &lto_inputs {
            if !im.is_local {
                continue;
            }
            for f in &im.ir.functions {
                if f.meta.linkage == IrLinkage::External {
                    external_roots.insert(f.name.clone());
                }
            }
            for a in &im.ir.aliases {
                if a.linkage == IrLinkage::External {
                    external_roots.insert(a.name.clone());
                }
            }
            for (di, d) in im.ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                if !im.meta.extern_data.contains(&did) && d.linkage == IrLinkage::External {
                    external_roots.insert(d.name.clone());
                }
            }
        }
    }

    let mut n_native_undefs = 0usize;
    let mut pending_rlib_members: Vec<(String, PendingWzirMember)> = Vec::new();
    for mut arch in scanned {
        n_native_undefs += arch.native_undefs.len();
        external_roots.extend(arch.native_undefs.drain(..));
        let absorb = arch.has_wzir && (arch.all_wzir_lazy || absorb_eager);
        if absorb {
            if !arch.all_wzir_lazy {
                replace_rlib_with_native_only_archive(
                    sess,
                    &tm.target,
                    outputs,
                    crate_info,
                    arch.cnum,
                    &arch.crate_name,
                    &arch.native_members,
                    temp_archives,
                )?;
            }
            for pm in arch.pending_wzir {
                pending_rlib_members.push((arch.crate_name.clone(), pm));
            }
        }
    }
    crate::lto::expand_root_name_variants(&mut external_roots);

    // 3b. Lazy `.rlib` symbol-summary pruning: decode `WZLT` payloads in parallel ONLY
    //     for members reachable from local/external/used/link-section/global-asm roots.
    //     Any legacy member lacking `ReachSummary` is decoded first so its outgoing edges
    //     still participate soundly in reachability before pruning summarized members.
    let rlib_total = pending_rlib_members.len();
    let mut rlib_pruned = 0usize;
    if !pending_rlib_members.is_empty() {
        let decode_member =
            |crate_name: String, pm: PendingWzirMember| -> Result<LtoInputModule, String> {
                let (ir, mut meta) = decode_wzlt_bundle_full(&pm.bytes).map_err(|e| {
                    format!(
                        "failed to decode WZLT in `{crate_name}` member `{}`: {e}",
                        pm.member_name
                    )
                })?;
                if meta.module_name.is_empty() {
                    meta.module_name = format!("{crate_name}.{}", pm.member_name);
                }
                Ok(LtoInputModule {
                    crate_name,
                    is_local: false,
                    ir,
                    meta,
                })
            };
        let decode_indexed_parallel =
            |jobs: Vec<(usize, String, PendingWzirMember)>| -> Result<Vec<(usize, LtoInputModule)>, String> {
                if jobs.is_empty() {
                    return Ok(Vec::new());
                }
                if jobs.len() <= 2 {
                    return jobs
                        .into_iter()
                        .map(|(i, cn, pm)| decode_member(cn, pm).map(|im| (i, im)))
                        .collect();
                }
                let workers = num_cpus.min(jobs.len()).clamp(1, 16);
                let first_err: Mutex<Option<String>> = Mutex::new(None);
                let queue: Mutex<VecDeque<(usize, String, PendingWzirMember)>> =
                    Mutex::new(jobs.into_iter().collect());
                let done: Mutex<Vec<(usize, LtoInputModule)>> = Mutex::new(Vec::new());
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(|| loop {
                            if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                break;
                            }
                            let next = queue
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pop_front();
                            let Some((orig_i, cn, pm)) = next else {
                                break;
                            };
                            match decode_member(cn, pm) {
                                Ok(im) => {
                                    done.lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push((orig_i, im));
                                }
                                Err(e) => {
                                    let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });
                if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }
                Ok(done.into_inner().unwrap_or_else(|e| e.into_inner()))
            };

        let mut decoded_slots: Vec<Option<LtoInputModule>> =
            (0..rlib_total).map(|_| None).collect();
        let mut legacy_jobs: Vec<(usize, String, PendingWzirMember)> = Vec::new();
        let mut summarized_jobs: Vec<(usize, String, PendingWzirMember)> = Vec::new();
        for (idx, (cn, pm)) in pending_rlib_members.into_iter().enumerate() {
            if pm.summary.is_some() {
                summarized_jobs.push((idx, cn, pm));
            } else {
                legacy_jobs.push((idx, cn, pm));
            }
        }

        let mut seed_summaries: Vec<WzSymbolSummary> = lto_inputs
            .iter()
            .map(|im| WzSymbolSummary::from_ir_and_meta(&im.ir, &im.meta))
            .collect();
        for (orig_i, im) in decode_indexed_parallel(legacy_jobs)? {
            seed_summaries.push(WzSymbolSummary::from_ir_and_meta(&im.ir, &im.meta));
            decoded_slots[orig_i] = Some(im);
        }

        if !summarized_jobs.is_empty() {
            let pending_summaries: Vec<&WzSymbolSummary> = summarized_jobs
                .iter()
                .map(|(_, _, pm)| pm.summary.as_ref().expect("filtered to summarized"))
                .collect();
            let live_mask = select_reachable_rlib_members(
                &seed_summaries,
                &pending_summaries,
                &external_roots,
            );
            drop(pending_summaries);
            let live_jobs: Vec<(usize, String, PendingWzirMember)> = summarized_jobs
                .into_iter()
                .zip(live_mask)
                .filter_map(|(job, is_live)| {
                    if is_live {
                        Some(job)
                    } else {
                        rlib_pruned += 1;
                        None
                    }
                })
                .collect();
            for (orig_i, im) in decode_indexed_parallel(live_jobs)? {
                decoded_slots[orig_i] = Some(im);
            }
        }

        // Append in original deterministic archive/member order so tie-breaking matches
        // eager archive decoding identically.
        for im in decoded_slots.into_iter().flatten() {
            lto_inputs.push(im);
        }
    }

    // 4. Demand-driven cross-crate reachability + dead-module pruning.
    let lto_log_path = std::env::var_os("WHIZZLER_LTO_LOG");
    let log_lto = |msg: String| {
        if let Some(ref p) = lto_log_path
            && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p)
        {
            use std::io::Write;
            let _ = writeln!(f, "{msg}");
        }
    };
    let t_reach = std::time::Instant::now();
    let input_mods = lto_inputs.len();
    let input_funcs: usize = lto_inputs.iter().map(|m| m.ir.functions.len()).sum();
    let mode = lto_mode_opt.unwrap_or(WzLtoMode::Auto);
    let opts = tm.emit_options(tm.opt_level);
    // At `-O0`, deduplicate identical generics immediately (no pre-LTO inlining).
    // At `-O1..O3`, keep local copies until after `optimize_pre_lto` so per-CGU inlining
    // and cross-partition co-location stay intact before post-pre-opt dedup runs.
    let mut reachable =
        select_reachable_modules_with_dedup(lto_inputs, &external_roots, tm.opt_level == OptLevel::None);
    let mut total_live_funcs: usize = reachable.iter().map(|m| m.ir.functions.len()).sum();
    let reach_ms = t_reach.elapsed().as_millis();
    // Lazy `.rlib`s and deferred local CGUs skip pre-LTO canonicalization so unreachable
    // upstream functions incur zero optimizer work. Run lean pre-LTO canonicalization in
    // parallel strictly over live unoptimized modules (skipping modules that already set
    // `WZLT_FLAG_PRE_LTO_DONE` during rlib compilation).
    let mut pre_opt_skipped = 0usize;
    let mut dedup_removed = 0usize;
    let mut dedup_ms = 0u128;
    if !reachable.is_empty() && tm.opt_level != OptLevel::None {
        let mut already_done: Vec<(usize, crate::lto::LtoInputModule)> = Vec::new();
        let mut need_pre_opt: Vec<(usize, crate::lto::LtoInputModule)> = Vec::new();
        for (orig_i, im) in reachable.into_iter().enumerate() {
            if im.meta.pre_lto_optimized {
                pre_opt_skipped += 1;
                already_done.push((orig_i, im));
            } else {
                need_pre_opt.push((orig_i, im));
            }
        }
        if !need_pre_opt.is_empty() {
            let pre_threads = num_cpus.clamp(1, 16).min(need_pre_opt.len());
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let opt_ref = tm.optimizer.as_ref();
            let level = tm.opt_level;
            // Sort largest modules first so work-stealing eliminates straggler tails.
            need_pre_opt.sort_by_key(|(_, im)| im.ir.functions.len());
            let queue: Mutex<Vec<(usize, crate::lto::LtoInputModule)>> = Mutex::new(need_pre_opt);
            let done: Mutex<Vec<(usize, crate::lto::LtoInputModule)>> =
                Mutex::new(Vec::with_capacity(already_done.len() + pre_threads));
            std::thread::scope(|scope| {
                for _ in 0..pre_threads {
                    scope.spawn(|| loop {
                        if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                        let Some((orig_i, mut im)) = next else {
                            break;
                        };
                        if let Err(e) =
                            opt_ref.optimize_pre_lto_with_threads(&mut im.ir, level, None, 1)
                        {
                            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if g.is_none() {
                                *g = Some(format!(
                                    "LTO pre-canonicalization failed for `{}`: {e}",
                                    im.meta.module_name
                                ));
                            }
                            break;
                        }
                        im.meta.pre_lto_optimized = true;
                        gc_dead_module_items(&mut im.ir, &mut im.meta, None);
                        done.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_i, im));
                    });
                }
            });
            if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(err);
            }
            already_done.extend(done.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        already_done.sort_by_key(|(i, _)| *i);
        reachable = already_done.into_iter().map(|(_, im)| im).collect();
        let t_dedup = std::time::Instant::now();
        let ext_roots_fx: FxHashSet<String> = external_roots.iter().cloned().collect();
        let _unnamed_marked =
            mark_non_addr_taken_functions_unnamed_addr(&mut reachable, &ext_roots_fx);
        dedup_removed = dedup_identical_functions(&mut reachable);
        dedup_ms = t_dedup.elapsed().as_millis();
        total_live_funcs = reachable.iter().map(|m| m.ir.functions.len()).sum();
    }
    let t_emit = std::time::Instant::now();
    log_lto(format!(
        "[wz-lto] krate={krate} pure_exe={is_pure_exe} mode={mode:?} rlib_total={rlib_total} rlib_pruned={rlib_pruned} pre_opt_skipped={pre_opt_skipped} input_mods={input_mods} input_funcs={input_funcs} live_mods={} live_funcs={total_live_funcs} dedup_removed={dedup_removed} dedup_ms={dedup_ms} roots={} (lto_exp={n_lto_exp} exports={n_exports} linked={n_linked} native_undefs={n_native_undefs}) reach_ms={reach_ms}",
        reachable.len(),
        external_roots.len(),
    ));

    // 5. Optimize and emit partitions in parallel across cores.
    let emitted_modules: Vec<CompiledModule> = if reachable.is_empty() {
        Vec::new()
    } else if tm.opt_level == OptLevel::None {
        // Debug lazy materialization: keep local CGUs untouched and emit reachable lazy
        // upstream code in balanced parallel partitions without optimization.
        let target_parts = (total_live_funcs / 250).clamp(1, num_cpus.clamp(1, 16));
        let parts = partition_modules_balanced_disambiguated(reachable, target_parts)?;
        emit_partitions_parallel(
            &krate,
            "wz_lazy_p",
            tm,
            &opts,
            outputs,
            parts,
            None,
            None,
            false,
            public_exe_exports.as_ref(),
        )?
    } else if should_use_whole_module_fat_lto(mode, total_live_funcs) {
        // Whole-program FatLTO for small-to-medium reachable graphs (e.g. serde_json).
        // Larger graphs (> 6_000 funcs in Fat, > 4_000 in Auto) automatically switch to
        // parallel partitioned cross-crate ThinLTO to saturate all cores, avoid single-module
        // cross-crate inlining bloat on `just`/`bat`/`helix`, and stay well below the 65,279
        // COFF section limit.
        let (merged_ir, merged_meta) =
            merge_lto_modules(reachable, Some(&external_roots))?;
        let mut wz_mod = WzModule::from_ir(format!("{krate}.wz_lto_p0"), merged_ir);
        let saved_name = wz_mod.name.clone();
        merged_meta.apply_to(&mut wz_mod);
        let fat_threads = num_cpus.clamp(1, 16);
        tm.optimize_module_post_lto_early_with_threads(&mut wz_mod, tm.opt_level, fat_threads)
            .map_err(|e| format!("FatLTO early optimization failed: {e}"))?;
        demote_available_externally_funcs_in_place(&mut wz_mod.ir);
        let mut mid_meta = WzModuleMeta::take_from_module(&mut wz_mod);
        gc_dead_module_items(&mut wz_mod.ir, &mut mid_meta, Some(&external_roots));
        // Refresh `unnamed_addr` after `early` opt removes dead vtable/address-taking refs
        // so `late` ICF can fold additional identical functions.
        let fat_ext_roots_fx: FxHashSet<String> = external_roots.iter().cloned().collect();
        let mut single_part = [(
            std::mem::replace(&mut wz_mod.ir, IrModule::new(tm.target)),
            mid_meta,
        )];
        let _unnamed_fat =
            mark_partition_non_addr_taken_unnamed_addr(&mut single_part, &fat_ext_roots_fx);
        let [(fat_ir, fat_meta)] = single_part;
        wz_mod.ir = fat_ir;
        fat_meta.apply_to(&mut wz_mod);
        tm.optimize_module_post_lto_late_with_threads(&mut wz_mod, tm.opt_level, fat_threads)
            .map_err(|e| format!("FatLTO late optimization failed: {e}"))?;
        let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
        gc_dead_module_items(&mut wz_mod.ir, &mut post_meta, Some(&external_roots));
        post_meta.apply_to(&mut wz_mod);

        demote_available_externally_in_place(&mut wz_mod.ir);
        if let Some(ref pub_exp) = public_exe_exports {
            let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
            hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
            vis_meta.apply_to(&mut wz_mod);
        }
        let path = outputs.temp_path_for_cgu(OutputType::Object, &saved_name);
        write_native_object_cached(tm, &opts, &wz_mod, fat_threads, &path, true, None)
            .map_err(|e| format!("FatLTO emission failed: {e}"))?;
        vec![CompiledModule {
            name: saved_name,
            kind: ModuleKind::Regular,
            object: Some(path),
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
            global_asm_object: None,
        }]
    } else {
        // Large reachable graph under Fat (codegen-units=1), Auto, or Thin: cross-crate
        // partitioned ThinLTO in parallel! Explicit `Fat` + `codegen-units = 1` scales
        // coarse fat partitions up to `num_cpus.clamp(4, 12)` to saturate all cores,
        // then merges post-late partitions on Mach-O/ELF for whole-program ICF/outlining/
        // codegen; Auto/Thin over-partitions (~2x cores) with largest-first work-stealing.
        let target_parts = if mode == WzLtoMode::Fat && tm.codegen_units == 1 {
            (total_live_funcs / 1200).clamp(2, num_cpus.clamp(4, 12))
        } else {
            (total_live_funcs / 800).clamp(2, num_cpus.clamp(4, 12))
        };
        let merge_post_late = mode == WzLtoMode::Fat
            && tm.codegen_units == 1
            && !matches!(tm.target.os, Os::Windows)
            && total_live_funcs <= 40_000;
        let t_part = std::time::Instant::now();
        let partitions = partition_modules_balanced_disambiguated(reachable, target_parts)?;
        let part_ms = t_part.elapsed().as_millis();
        let cross_refs = compute_cross_partition_refs(&partitions);
        let summaries: Vec<ModuleSymbolSummary> = if partitions.len() >= 4 {
            let part_refs = &partitions;
            let krate_ref = krate.as_str();
            let workers = num_cpus.min(part_refs.len()).clamp(1, 16);
            let chunk_size = part_refs.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (chunk_idx, chunk) in part_refs.chunks(chunk_size).enumerate() {
                    let base = chunk_idx * chunk_size;
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(offset, (ir, meta))| {
                                ModuleSymbolSummary::from_ir_with_used(
                                    &format!("{krate_ref}.wz_lto_p{}", base + offset),
                                    ir,
                                    &meta.used_symbols,
                                )
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                let mut out = Vec::with_capacity(part_refs.len());
                for h in handles {
                    out.extend(h.join().expect("summary build worker panicked"));
                }
                out
            })
        } else {
            partitions
                .iter()
                .enumerate()
                .map(|(i, (ir, meta))| {
                    ModuleSymbolSummary::from_ir_with_used(
                        &format!("{krate}.wz_lto_p{i}"),
                        ir,
                        &meta.used_symbols,
                    )
                })
                .collect()
        };
        let roots_vec: Vec<String> = external_roots.iter().cloned().collect();
        let import_budget = if mode == WzLtoMode::Fat && tm.codegen_units == 1 {
            ThinImportBudget::for_fat_cgu1(tm.opt_level)
        } else {
            ThinImportBudget::for_opt_level(tm.opt_level)
        };
        let thin_data = WzThinData::build_with_imports_budget(
            &roots_vec,
            summaries,
            |idx| {
                partitions
                    .get(idx)
                    .map(|(ir, meta)| (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections))
            },
            tm.opt_level,
            import_budget,
        );
        log_lto(format!(
            "[wz-lto] krate={krate} branch=thin-part parts={} merge_post_late={merge_post_late} part_ms={part_ms}",
            partitions.len(),
        ));
        emit_partitions_parallel(
            &krate,
            "wz_lto_p",
            tm,
            &opts,
            outputs,
            partitions,
            Some((&thin_data, &external_roots, &cross_refs)),
            None,
            merge_post_late,
            public_exe_exports.as_ref(),
        )?
    };
    log_lto(format!(
        "[wz-lto] krate={krate} done parts={} emit_ms={}",
        emitted_modules.len(),
        t_emit.elapsed().as_millis(),
    ));

    // 6. Replace deferred local lazy stub `.rcgu.o`s with emitted partition objects.
    if !replaced_local_indices.is_empty() {
        let mut kept = Vec::with_capacity(compiled_modules.modules.len() + emitted_modules.len());
        for (idx, cm) in compiled_modules.modules.drain(..).enumerate() {
            if replaced_local_indices.contains(&idx) {
                if !sess.opts.cg.save_temps
                    && let Some(ref p) = cm.object
                {
                    ensure_removed(sess.dcx(), p);
                }
            } else {
                kept.push(cm);
            }
        }
        kept.extend(emitted_modules);
        compiled_modules.modules = kept;
    } else {
        compiled_modules.modules.extend(emitted_modules);
    }

    Ok(())
}

/// Returns `true` when the reachable call graph fits within the whole-module FatLTO
/// budget for `mode`.
///
/// Graphs above `6_000` live functions in `Fat` (e.g. `just`, `bat`, `helix`) or `4_000`
/// in `Auto` use parallel partitioned cross-crate ThinLTO to keep multi-core scaling,
/// avoid cross-crate single-caller bloat, and stay below Windows' 65,279 COFF section limit.
fn should_use_whole_module_fat_lto(mode: WzLtoMode, total_live_funcs: usize) -> bool {
    match mode {
        WzLtoMode::Fat => total_live_funcs <= 6_000,
        WzLtoMode::Auto => total_live_funcs <= 4_000,
        WzLtoMode::Thin | WzLtoMode::Off => false,
    }
}

/// Emits or fetches from `WFC6_NS_OBJECT` a native-only object for an LTO partition
/// or FatLTO module, attaching `WFC6_NS_MONO_BODY` metadata when enabled (respecting
/// the ARM64 `-O0` guard) and passing `threads` into the backend emitter.
///
/// Skips `WFC6_NS_OBJECT` RAM caching at `-O0` or for post-LTO partitions where reuse
/// is near zero to avoid BLAKE3 hashing, full object `Arc<[u8]>` copies, and LRU contention.
fn write_native_object_cached(
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    wz_mod: &WzModule,
    threads: usize,
    out_path: &Path,
    is_post_lto_partition: bool,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Result<(), String> {
    let emitter = tm.emitter.as_ref();
    let obj_cache = if opts.opt_level == OptLevel::None || is_post_lto_partition {
        None
    } else {
        active_object_cache()
    };
    let need_mono = is_mono_cache_enabled_for(opts.opt_level) && active_content_cache().is_some();
    let build_id = if obj_cache.is_some() || need_mono {
        compiler_build_id(tm.settings.rustc_version)
    } else {
        None
    };
    let cache_key = obj_cache.as_ref().and_then(|_| {
        build_id.map(|bid| {
            let mut k = object_cache_key_with_kind_and_nounwind(
                &bid,
                &tm.settings,
                &wz_mod.ir.target,
                emitter,
                opts,
                wz_mod,
                ObjectArtifactKind::NativeOnly,
                None,
                extern_nounwind,
            );
            if opts.opt_level == OptLevel::None && !tm.patchable_o0 {
                let mut kh = blake3::Hasher::new();
                kh.update(&k);
                kh.update(b":no_patchable_o0");
                k = *kh.finalize().as_bytes();
            }
            k
        })
    });
    if let (Some(c), Some(k)) = (&obj_cache, cache_key)
        && let Some(hit) = c.get(WFC6_NS_OBJECT, k)
    {
        return fs::write(out_path, hit.as_bytes()).map_err(|e| {
            format!(
                "failed to write cached object `{}`: {e}",
                out_path.display()
            )
        });
    }
    let mono_info = if need_mono {
        build_id.map(|bid| {
            let unwind_model = match wz_mod.ir.target.os {
                Os::Windows => "win64_seh",
                Os::MacOs => "macho_compact",
                _ => "eh_frame",
            };
            MonoEmitInfo {
                build_id: bid,
                cpu_tune: tm.settings.target_cpu.clone(),
                reloc_model: tm.settings.reloc_model.clone(),
                unwind_model: unwind_model.to_owned(),
            }
        })
    } else {
        None
    };
    let obj_bytes = emitter.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        wz_mod,
        &wz_mod.ir.target,
        opts,
        None,
        mono_info.as_ref(),
        threads.max(1),
        tm.patchable_o0,
        extern_nounwind,
    )?;
    if let (Some(c), Some(k)) = (&obj_cache, cache_key) {
        let shared: Arc<[u8]> = obj_bytes.into();
        c.put(WFC6_NS_OBJECT, k, Arc::clone(&shared));
        fs::write(out_path, &*shared).map_err(|e| {
            format!("failed to write object `{}`: {e}", out_path.display())
        })
    } else {
        fs::write(out_path, &obj_bytes).map_err(|e| {
            format!("failed to write object `{}`: {e}", out_path.display())
        })
    }
}

/// Builds a compact immutable `IrModule` snapshot containing only the functions named in
/// `needed`, their transitively referenced `Internal`/`Private` helpers, referenced
/// private `Rodata` objects, and lightweight shells for referenced global items.
/// Allows Phase A of `emit_partitions_parallel` to run `import_thin_functions` in parallel
/// without deep-cloning every partition.
fn build_thin_export_snapshot(
    src_ir: &IrModule,
    src_ext_data: &FxHashSet<DataId>,
    needed: &FxHashSet<String>,
) -> (IrModule, FxHashSet<DataId>) {
    let mut snap = IrModule::new(src_ir.target);
    let mut snap_ext_data: FxHashSet<DataId> = FxHashSet::default();

    let mut fn_by_name: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(src_ir.functions.len(), Default::default());
    for (fi, f) in src_ir.functions.iter().enumerate() {
        if f.meta.linkage == IrLinkage::AvailableExternally {
            continue;
        }
        fn_by_name.entry(f.name.as_str()).or_insert(fi);
    }

    let mut cloned_fn_set: FxHashSet<usize> = FxHashSet::default();
    let mut fn_queue: VecDeque<usize> = VecDeque::new();
    let mut ext_fn_set: FxHashSet<FuncId> = FxHashSet::default();
    let mut cloned_data_set: FxHashSet<usize> = FxHashSet::default();
    let mut shell_data_set: FxHashSet<usize> = FxHashSet::default();
    let mut data_queue: VecDeque<(usize, usize)> = VecDeque::new();

    for name in needed {
        if let Some(&fi) = fn_by_name.get(name.as_str())
            && cloned_fn_set.insert(fi)
        {
            fn_queue.push_back(fi);
        }
    }

    let visit_func_ref = |sfid: FuncId,
                          cloned_fn_set: &mut FxHashSet<usize>,
                          fn_queue: &mut VecDeque<usize>,
                          ext_fn_set: &mut FxHashSet<FuncId>| {
        match src_ir.func_index.get(sfid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rfi_u = rfi as usize;
                let rf = &src_ir.functions[rfi_u];
                if cloned_fn_set.contains(&rfi_u) {
                    return;
                }
                if matches!(
                    rf.meta.linkage,
                    IrLinkage::External | IrLinkage::LinkOnceOdr | IrLinkage::WeakOdr
                ) {
                    ext_fn_set.insert(sfid);
                } else if cloned_fn_set.insert(rfi_u) {
                    fn_queue.push_back(rfi_u);
                }
            }
            Some(FuncEntry::Extern(_)) => {
                ext_fn_set.insert(sfid);
            }
            None => {}
        }
    };
    let visit_data_ref = |sdid: DataId,
                          depth: usize,
                          cloned_data_set: &mut FxHashSet<usize>,
                          shell_data_set: &mut FxHashSet<usize>,
                          data_queue: &mut VecDeque<(usize, usize)>| {
        let di = sdid.index();
        let Some(sd) = src_ir.data_objects.get(di) else {
            return;
        };
        let is_global_vis = src_ext_data.contains(&sdid)
            || matches!(
                sd.linkage,
                IrLinkage::External | IrLinkage::LinkOnceOdr | IrLinkage::WeakOdr
            );
        if is_global_vis || depth > 4 || sd.section != IrDataSection::Rodata || sd.writable {
            if !cloned_data_set.contains(&di) {
                shell_data_set.insert(di);
            }
        } else if cloned_data_set.insert(di) {
            shell_data_set.remove(&di);
            data_queue.push_back((di, depth));
        }
    };

    while !fn_queue.is_empty() || !data_queue.is_empty() {
        while let Some(fi) = fn_queue.pop_front() {
            let func = &src_ir.functions[fi];
            if let Some(pers) = func.meta.personality {
                visit_func_ref(pers, &mut cloned_fn_set, &mut fn_queue, &mut ext_fn_set);
            }
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    match inst.op {
                        Opcode::AddrOfGlobal if inst.ops_len == 1 => {
                            let raw = func.operand_pool[inst.ops_start as usize];
                            if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                                visit_func_ref(
                                    FuncId::new(raw),
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                            } else {
                                visit_data_ref(
                                    DataId::new(raw),
                                    0,
                                    &mut cloned_data_set,
                                    &mut shell_data_set,
                                    &mut data_queue,
                                );
                            }
                        }
                        Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke => {
                            if let Some(call) = func.aux_calls.get(inst.aux as usize)
                                && let CallTarget::Direct(fid) = call.target
                            {
                                visit_func_ref(
                                    fid,
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                            }
                        }
                        Opcode::LandingPad | Opcode::CatchSwitch => {
                            if let Some(EhAux::LandingPad {
                                personality,
                                clauses,
                                ..
                            }) = func.aux_eh.get(inst.aux as usize)
                            {
                                visit_func_ref(
                                    *personality,
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                                for clause in clauses {
                                    match *clause {
                                        EhClause::Catch(GlobalRef::Func(fid)) => visit_func_ref(
                                            fid,
                                            &mut cloned_fn_set,
                                            &mut fn_queue,
                                            &mut ext_fn_set,
                                        ),
                                        EhClause::Catch(GlobalRef::Data(did)) => visit_data_ref(
                                            did,
                                            0,
                                            &mut cloned_data_set,
                                            &mut shell_data_set,
                                            &mut data_queue,
                                        ),
                                        EhClause::CatchAll => {}
                                        EhClause::Filter(ref gs) => {
                                            for &g in gs {
                                                match g {
                                                    GlobalRef::Func(fid) => visit_func_ref(
                                                        fid,
                                                        &mut cloned_fn_set,
                                                        &mut fn_queue,
                                                        &mut ext_fn_set,
                                                    ),
                                                    GlobalRef::Data(did) => visit_data_ref(
                                                        did,
                                                        0,
                                                        &mut cloned_data_set,
                                                        &mut shell_data_set,
                                                        &mut data_queue,
                                                    ),
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::InlineAsm => {
                            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                                for op in &asm.operands {
                                    if let AsmOperandKind::Sym(g) = *op {
                                        match g {
                                            GlobalRef::Func(fid) => visit_func_ref(
                                                fid,
                                                &mut cloned_fn_set,
                                                &mut fn_queue,
                                                &mut ext_fn_set,
                                            ),
                                            GlobalRef::Data(did) => visit_data_ref(
                                                did,
                                                0,
                                                &mut cloned_data_set,
                                                &mut shell_data_set,
                                                &mut data_queue,
                                            ),
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        while let Some((di, depth)) = data_queue.pop_front() {
            for reloc in &src_ir.data_objects[di].relocs {
                match reloc.target {
                    GlobalRef::Data(tdid) => visit_data_ref(
                        tdid,
                        depth + 1,
                        &mut cloned_data_set,
                        &mut shell_data_set,
                        &mut data_queue,
                    ),
                    GlobalRef::Func(tfid) => {
                        visit_func_ref(tfid, &mut cloned_fn_set, &mut fn_queue, &mut ext_fn_set);
                    }
                }
            }
        }
    }

    let mut cloned_fn_vec: Vec<usize> = cloned_fn_set.into_iter().collect();
    cloned_fn_vec.sort_unstable();
    let mut ext_fn_vec: Vec<FuncId> = ext_fn_set.into_iter().collect();
    ext_fn_vec.sort_by_key(|f| f.raw());
    let mut all_data_vec: Vec<usize> = cloned_data_set
        .iter()
        .copied()
        .chain(shell_data_set.iter().copied())
        .collect();
    all_data_vec.sort_unstable();

    let mut f_remap: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    let mut d_remap: FxHashMap<DataId, DataId> = FxHashMap::default();

    for &fi in &cloned_fn_vec {
        let sf = &src_ir.functions[fi];
        let new_id = snap.define_function(
            String::new(),
            IrSignature::new(Vec::new(), Vec::new(), sf.sig.calling_conv),
            Some(IrFunctionMeta::new(src_ir.target.features)),
        );
        f_remap.insert(sf.id, new_id);
    }
    for sfid in ext_fn_vec {
        if f_remap.contains_key(&sfid) {
            continue;
        }
        let (name, sig, linkage, visibility) = match src_ir.func_index.get(sfid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rf = &src_ir.functions[rfi as usize];
                (&rf.name, &rf.sig, rf.meta.linkage, rf.meta.visibility)
            }
            Some(FuncEntry::Extern(rei)) => {
                let ext = &src_ir.extern_funcs[rei as usize];
                (&ext.name, &ext.sig, ext.linkage, ext.visibility)
            }
            None => continue,
        };
        let new_id = snap.declare_extern_func(name.clone(), sig.clone());
        if let FuncEntry::Extern(new_ei) = snap.func_index[new_id.index()] {
            snap.extern_funcs[new_ei as usize].linkage = linkage;
            snap.extern_funcs[new_ei as usize].visibility = visibility;
        }
        f_remap.insert(sfid, new_id);
    }
    for &di in &all_data_vec {
        let sd = &src_ir.data_objects[di];
        let new_did = DataId::from_usize(snap.data_objects.len());
        d_remap.insert(DataId::from_usize(di), new_did);
        if cloned_data_set.contains(&di) {
            let mut cloned = sd.clone();
            cloned.id = new_did;
            cloned.relocs.clear();
            snap.data_objects.push(cloned);
        } else {
            snap.data_objects.push(IrDataObject {
                id: new_did,
                name: sd.name.clone(),
                align: sd.align,
                section: sd.section,
                linkage: sd.linkage,
                visibility: sd.visibility,
                writable: sd.writable,
                bytes: Vec::new(),
                relocs: Vec::new(),
            });
            if src_ext_data.contains(&DataId::from_usize(di)) {
                snap_ext_data.insert(new_did);
            }
        }
    }

    let remap_gref = |g: GlobalRef| -> Option<GlobalRef> {
        match g {
            GlobalRef::Func(fid) => f_remap.get(&fid).copied().map(GlobalRef::Func),
            GlobalRef::Data(did) => d_remap.get(&did).copied().map(GlobalRef::Data),
        }
    };
    for &di in &all_data_vec {
        if !cloned_data_set.contains(&di) {
            continue;
        }
        let sd = &src_ir.data_objects[di];
        let target_did = d_remap[&DataId::from_usize(di)];
        snap.data_objects[target_did.index()].relocs = sd
            .relocs
            .iter()
            .filter_map(|r| {
                Some(IrDataReloc {
                    offset: r.offset,
                    target: remap_gref(r.target)?,
                    addend: r.addend,
                    kind: r.kind,
                })
            })
            .collect();
    }
    for &fi in &cloned_fn_vec {
        let mut remapped: IrFunction = src_ir.functions[fi].clone();
        let target_fid = f_remap[&remapped.id];
        remapped.compact_aux_tables();
        remapped.id = target_fid;
        if let Some(pers) = remapped.meta.personality {
            remapped.meta.personality = f_remap.get(&pers).copied();
        }
        for call in &mut remapped.aux_calls {
            if let CallTarget::Direct(fid) = &mut call.target
                && let Some(&mapped) = f_remap.get(fid)
            {
                *fid = mapped;
            }
        }
        for eh in &mut remapped.aux_eh {
            if let EhAux::LandingPad {
                personality,
                clauses,
                ..
            } = eh
            {
                if let Some(&mapped) = f_remap.get(personality) {
                    *personality = mapped;
                }
                for clause in clauses {
                    match clause {
                        EhClause::Catch(g) => {
                            if let Some(mapped) = remap_gref(*g) {
                                *g = mapped;
                            }
                        }
                        EhClause::CatchAll => {}
                        EhClause::Filter(gs) => {
                            for g in gs {
                                if let Some(mapped) = remap_gref(*g) {
                                    *g = mapped;
                                }
                            }
                        }
                    }
                }
            }
        }
        for asm in &mut remapped.aux_asm {
            for op in &mut asm.operands {
                if let AsmOperandKind::Sym(g) = op
                    && let Some(mapped) = remap_gref(*g)
                {
                    *g = mapped;
                }
            }
        }
        let mut addr_ops: Vec<(usize, bool)> = Vec::new();
        for bi in 0..remapped.blocks.len() {
            for iid in remapped.block_insts(BlockId::from_usize(bi)) {
                let inst = remapped.insts[iid.index()];
                if inst.op == Opcode::AddrOfGlobal && inst.ops_len == 1 {
                    addr_ops.push((
                        inst.ops_start as usize,
                        inst.flags.contains(InstFlags::GLOBAL_IS_FUNC),
                    ));
                }
            }
        }
        for (pool_idx, is_func) in addr_ops {
            let raw = remapped.operand_pool[pool_idx];
            if is_func {
                if let Some(&mapped) = f_remap.get(&FuncId::new(raw)) {
                    remapped.operand_pool[pool_idx] = mapped.raw();
                }
            } else if let Some(&mapped) = d_remap.get(&DataId::new(raw)) {
                remapped.operand_pool[pool_idx] = mapped.raw();
            }
        }
        if let Some(dst) = snap.defined_func_mut(target_fid) {
            *dst = remapped;
        }
    }

    (snap, snap_ext_data)
}

/// Distributes `total_budget` threads evenly across `active` concurrent partitions,
/// giving the first `total_budget % active` (largest-first) partitions `base + 1`
/// threads instead of stranding remainder cores.
#[inline]
fn balanced_intra_threads(total_budget: usize, active: usize, slot: usize) -> usize {
    let active = active.max(1);
    let base = total_budget / active;
    let rem = total_budget % active;
    let extra = usize::from((slot % active) < rem);
    base.saturating_add(extra).clamp(1, 8)
}

#[allow(clippy::too_many_arguments)]
fn emit_partitions_parallel(
    krate: &str,
    prefix: &str,
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    outputs: &OutputFilenames,
    mut partitions: Vec<(IrModule, WzModuleMeta)>,
    thin_ctx: Option<(&WzThinData, &HashSet<String>, &HashSet<String>)>,
    exact_roots_post_dce: Option<&HashSet<String>>,
    merge_post_late: bool,
    public_exe_exports: Option<&HashSet<String>>,
) -> Result<Vec<CompiledModule>, String> {
    let n = partitions.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let lease = if n > 1 {
        Some(wz_runtime::codegen_threads::acquire_module_threads(1))
    } else {
        None
    };
    let total_budget = lease.as_ref().map_or(1, |l| l.threads()).clamp(1, 16);
    let worker_count = total_budget.min(n).max(1);

    // Phase A: perform cross-partition ThinLTO imports. When only one partition has a
    // non-empty import plan, import directly in place via `split_at_mut` with zero clones.
    // When multiple partitions import concurrently, extract compact sparse read-only
    // export snapshots containing only planned functions/helpers/rodata and import in
    // parallel across workers.
    if let Some((thin_data, _, _)) = thin_ctx {
        let active_dsts: Vec<usize> = (0..n)
            .filter(|&idx| {
                thin_data
                    .import_plans
                    .get(idx)
                    .is_some_and(|p| !p.is_empty())
            })
            .collect();
        if active_dsts.len() == 1 {
            let idx = active_dsts[0];
            let plan = &thin_data.import_plans[idx];
            let (left, rest) = partitions.split_at_mut(idx);
            let (cur, right) = rest.split_first_mut().expect("valid partition index");
            let (ref mut dst_ir, ref mut dst_meta) = *cur;
            import_thin_functions(dst_ir, &mut dst_meta.extern_data, idx, plan, |src_idx| {
                if src_idx < idx {
                    left.get(src_idx).map(|(sir, sm)| (sir, &sm.extern_data))
                } else if src_idx > idx {
                    right
                        .get(src_idx - idx - 1)
                        .map(|(sir, sm)| (sir, &sm.extern_data))
                } else {
                    None
                }
            });
        } else if active_dsts.len() > 1 {
            let mut needed_by_src: Vec<FxHashSet<String>> = vec![FxHashSet::default(); n];
            let mut consumer_counts: Vec<usize> = vec![0; n];
            let mut seen_srcs_for_dst: FxHashSet<usize> = FxHashSet::default();
            for &dst_idx in &active_dsts {
                seen_srcs_for_dst.clear();
                for (src_idx, sym) in &thin_data.import_plans[dst_idx] {
                    if *src_idx < n && *src_idx != dst_idx {
                        needed_by_src[*src_idx].insert(sym.clone());
                        if seen_srcs_for_dst.insert(*src_idx) {
                            consumer_counts[*src_idx] += 1;
                        }
                    }
                }
            }
            type ThinExportSnap = (IrModule, FxHashSet<DataId>);
            let export_pool: Vec<Mutex<Option<Arc<ThinExportSnap>>>> =
                (0..n).map(|_| Mutex::new(None)).collect();
            let remaining_consumers: Vec<AtomicUsize> = consumer_counts
                .into_iter()
                .map(AtomicUsize::new)
                .collect();
            let active_srcs: Vec<usize> = (0..n)
                .filter(|&src_idx| !needed_by_src[src_idx].is_empty())
                .collect();
            if active_srcs.len() <= 1 || worker_count <= 1 {
                for src_idx in active_srcs {
                    let (sir, sm) = &partitions[src_idx];
                    *export_pool[src_idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(
                        Arc::new(build_thin_export_snapshot(
                            sir,
                            &sm.extern_data,
                            &needed_by_src[src_idx],
                        )),
                    );
                }
            } else {
                let snap_workers = worker_count.min(active_srcs.len());
                let next_pos = std::sync::atomic::AtomicUsize::new(0);
                let active_ref = active_srcs.as_slice();
                let parts_ref = partitions.as_slice();
                let needed_ref = needed_by_src.as_slice();
                let batches: Vec<Vec<(usize, ThinExportSnap)>> =
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(snap_workers.saturating_sub(1));
                        for _ in 0..snap_workers.saturating_sub(1) {
                            handles.push(scope.spawn(|| {
                                let mut local = Vec::new();
                                loop {
                                    let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                                    if pos >= active_ref.len() {
                                        break;
                                    }
                                    let src_idx = active_ref[pos];
                                    let (sir, sm) = &parts_ref[src_idx];
                                    local.push((
                                        src_idx,
                                        build_thin_export_snapshot(
                                            sir,
                                            &sm.extern_data,
                                            &needed_ref[src_idx],
                                        ),
                                    ));
                                }
                                local
                            }));
                        }
                        let mut local = Vec::new();
                        loop {
                            let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                            if pos >= active_ref.len() {
                                break;
                            }
                            let src_idx = active_ref[pos];
                            let (sir, sm) = &parts_ref[src_idx];
                            local.push((
                                src_idx,
                                build_thin_export_snapshot(
                                    sir,
                                    &sm.extern_data,
                                    &needed_ref[src_idx],
                                ),
                            ));
                        }
                        let mut out = Vec::with_capacity(snap_workers);
                        out.push(local);
                        for h in handles {
                            out.push(h.join().expect("thin export snapshot worker panicked"));
                        }
                        out
                    });
                for batch in batches {
                    for (src_idx, snap) in batch {
                        *export_pool[src_idx].lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(Arc::new(snap));
                    }
                }
            }
            let import_workers = worker_count.min(active_dsts.len());
            let targets: Mutex<VecDeque<(usize, &mut (IrModule, WzModuleMeta))>> = Mutex::new(
                partitions
                    .iter_mut()
                    .enumerate()
                    .filter(|(idx, _)| {
                        thin_data
                            .import_plans
                            .get(*idx)
                            .is_some_and(|p| !p.is_empty())
                    })
                    .collect(),
            );
            std::thread::scope(|scope| {
                let pool_ref = export_pool.as_slice();
                let rem_ref = remaining_consumers.as_slice();
                for _ in 0..import_workers {
                    scope.spawn(|| loop {
                        let next = targets.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                        let Some((idx, (dst_ir, dst_meta))) = next else {
                            break;
                        };
                        let plan = &thin_data.import_plans[idx];
                        let mut src_idxs: Vec<usize> = plan
                            .iter()
                            .filter_map(|(src_idx, _)| {
                                (*src_idx < n && *src_idx != idx).then_some(*src_idx)
                            })
                            .collect();
                        src_idxs.sort_unstable();
                        src_idxs.dedup();
                        let mut local_snaps: FxHashMap<usize, Arc<ThinExportSnap>> =
                            FxHashMap::with_capacity_and_hasher(src_idxs.len(), Default::default());
                        for &src_idx in &src_idxs {
                            if let Some(snap) = pool_ref[src_idx]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .as_ref()
                                .cloned()
                            {
                                local_snaps.insert(src_idx, snap);
                            }
                        }
                        import_thin_functions(
                            dst_ir,
                            &mut dst_meta.extern_data,
                            idx,
                            plan,
                            |src_idx| {
                                local_snaps
                                    .get(&src_idx)
                                    .map(|snap| (&snap.0, &snap.1))
                            },
                        );
                        // Release each snapshot as soon as its last importer finishes consuming it
                        // to minimize peak RSS during Phase A ThinLTO importing.
                        for src_idx in src_idxs {
                            if rem_ref[src_idx].fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                                let _ = pool_ref[src_idx]
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .take();
                            }
                        }
                        drop(local_snaps);
                    });
                }
            });
        }
    }

    // Phase A2: import small immutable reloc-free `.rodata` objects (e.g. 256-byte LUTs
    // such as `serde_json::ser::ESCAPE`) across partitions as `AvailableExternally` so
    // `ScanUnrollPass`, `InstCombinePass`, `ByteReductionsPass`, and `GvnPass` see their
    // constant bytes during post-LTO optimization (cleared back to empty `External`
    // declarations right before backend object emission).
    if thin_ctx.is_some() && tm.opt_level != OptLevel::None && n >= 2 {
        import_immutable_rodata_into_partitions(&mut partitions);
    }

    // Phase B: schedule owned partitions largest-first onto a dynamic work-stealing pool
    // leased through cross-process codegen tokens so heavy partitions start immediately
    // at t=0 without oversubscribing concurrent link steps. As workers retire when the
    // queue drains, remaining heavy tail partitions dynamically receive more intra-partition
    // threads (clamped to `1..=8`, bounded by `total_budget / active_workers`).
    //
    // When optimizing across multiple ThinLTO partitions, split Phase B into:
    //   B1: internalize + `early` opt + demote `AvailableExternally` funcs (keeping
    //       `.rodata` bytes intact for `late`) + mid-LTO GC,
    //   B1.5: recompute `extern_nounwind` over the actual post-`early` partitions so
    //       newly collapsed `Invoke`s propagate `nounwind` to callers in `late`,
    //   B2: `late` opt + post-LTO GC + full `AvailableExternally` demotion + object emit.
    struct ActiveWorkerGuard<'a>(&'a AtomicUsize);
    impl Drop for ActiveWorkerGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, AtomicOrdering::Release);
        }
    }

    let mut work_items: Vec<(usize, usize, IrModule, WzModuleMeta)> = partitions
        .into_iter()
        .enumerate()
        .map(|(orig_idx, (ir, meta))| {
            let weight = module_inst_weight(&ir);
            (weight, orig_idx, ir, meta)
        })
        .collect();
    work_items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let post_early_nounwind: Option<Arc<FxHashSet<String>>>;
    let (ready_for_emit, post_early_roots_owned, post_early_ext_roots): (
        Vec<(usize, usize, IrModule, WzModuleMeta)>,
        Option<std::collections::HashSet<String>>,
        Option<FxHashSet<String>>,
    ) = if tm.opt_level != OptLevel::None {
            let pre_early_nounwind = thin_ctx.and_then(|(td, _, _)| td.extern_nounwind.clone());
            let pending_early = Mutex::new(
                work_items
                    .into_iter()
                    .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                    .collect::<VecDeque<_>>(),
            );
            let active_workers = AtomicUsize::new(worker_count);
            let dispatch_early = AtomicUsize::new(0);
            let early_done: Mutex<Vec<(usize, Result<(IrModule, WzModuleMeta), String>)>> =
                Mutex::new(Vec::with_capacity(n));
            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    scope.spawn(|| {
                        let _guard = ActiveWorkerGuard(&active_workers);
                        loop {
                            let next_item = {
                                let mut q = pending_early
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                q.pop_front().map(|item| {
                                    let slot =
                                        dispatch_early.fetch_add(1, AtomicOrdering::Relaxed);
                                    (slot, item)
                                })
                            };
                            let Some((slot, (orig_idx, mut ir, meta))) = next_item else {
                                break;
                            };
                            let active = active_workers.load(AtomicOrdering::Acquire).max(1);
                            let intra_threads =
                                balanced_intra_threads(total_budget, active, slot);
                            let part_name = format!("{krate}.{prefix}{orig_idx}");
                            let res = (|| -> Result<(IrModule, WzModuleMeta), String> {
                                if let Some((thin_data, roots, cross_refs)) = thin_ctx {
                                    internalize_partition_module(
                                        &mut ir,
                                        &meta,
                                        roots,
                                        &thin_data.keep_external,
                                        cross_refs,
                                    );
                                }
                                let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                                meta.apply_to(&mut wz_mod);
                                tm.optimize_module_post_lto_early_with_extern_nounwind(
                                    &mut wz_mod,
                                    tm.opt_level,
                                    intra_threads,
                                    pre_early_nounwind.clone(),
                                )
                                .map_err(|e| {
                                    format!("partition `{part_name}` early optimization failed: {e}")
                                })?;
                                demote_available_externally_funcs_in_place(&mut wz_mod.ir);
                                let mut mid_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                gc_dead_module_items(
                                    &mut wz_mod.ir,
                                    &mut mid_meta,
                                    exact_roots_post_dce,
                                );
                                Ok((wz_mod.ir, mid_meta))
                            })();
                            early_done
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push((orig_idx, res));
                        }
                    });
                }
            });
            let mut early_pairs = early_done.into_inner().unwrap_or_else(|e| e.into_inner());
            early_pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
            let mut post_early: Vec<(IrModule, WzModuleMeta)> = Vec::with_capacity(n);
            for (_, res) in early_pairs {
                post_early.push(res?);
            }
            let mut post_early_roots_owned: Option<std::collections::HashSet<String>> =
                exact_roots_post_dce.cloned();
            let post_early_ext_roots: Option<FxHashSet<String>> =
                if let Some((_, roots, _)) = thin_ctx {
                    Some(roots.iter().cloned().collect())
                } else {
                    exact_roots_post_dce.map(|roots| roots.iter().cloned().collect())
                };
            if let Some(ref ext_roots_fx) = post_early_ext_roots {
                mark_partition_non_addr_taken_unnamed_addr(&mut post_early, ext_roots_fx);
            }
            post_early_nounwind = if let Some(ref ext_roots_fx) = post_early_ext_roots
                && n >= 2
            {
                let _dedup_f = dedup_identical_partition_functions_with_max_rounds(&mut post_early, 2);
                // Defer `dedup_cross_partition_rodata` to B2.5 (post-late) so late passes
                // keep direct access to immutable `.rodata` bytes for constant folding and
                // cross-partition BLAKE3 dedup runs once instead of twice.
                let (_gc_dropped, _gc_reint) =
                    gc_and_reinternalize_partitions(&mut post_early, ext_roots_fx);
                if let Some(ref mut roots_set) = post_early_roots_owned {
                    for (ir, meta) in &post_early {
                        for f in &ir.functions {
                            if f.meta.linkage == IrLinkage::External
                                && (f.name.starts_with("__wzdedup_")
                                    || f.name.starts_with("__wz_sfn_")
                                    || f.name.starts_with("__wzs_"))
                            {
                                roots_set.insert(f.name.clone());
                            }
                        }
                        for (di, d) in ir.data_objects.iter().enumerate() {
                            if d.linkage == IrLinkage::External
                                && !meta.extern_data.contains(&wz_ir::DataId::from_usize(di))
                                && (d.name.starts_with("__wz_shrod_")
                                    || d.name.starts_with("__wz_sro_")
                                    || d.name.starts_with("__wzs_"))
                            {
                                roots_set.insert(d.name.clone());
                            }
                        }
                    }
                }
                recompute_partitions_extern_nounwind(&post_early, &[], 6)
            } else {
                pre_early_nounwind
            };
            let mut items: Vec<(usize, usize, IrModule, WzModuleMeta)> = post_early
                .into_iter()
                .enumerate()
                .map(|(orig_idx, (ir, meta))| {
                    let weight = module_inst_weight(&ir);
                    (weight, orig_idx, ir, meta)
                })
                .collect();
            items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            (items, post_early_roots_owned, post_early_ext_roots)
        } else {
            post_early_nounwind = None;
            (work_items, exact_roots_post_dce.cloned(), None)
        };
    let effective_post_dce_roots = post_early_roots_owned.as_ref();

    let completed: Mutex<Vec<(usize, Result<CompiledModule, String>)>> =
        Mutex::new(Vec::with_capacity(n));

    if tm.opt_level != OptLevel::None
        && n > 1
        && let Some(ref ext_roots_fx) = post_early_ext_roots
    {
        // B2a: run `late` opt + post-LTO GC across partitions in parallel.
        let pending_late = Mutex::new(
            ready_for_emit
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_late = AtomicUsize::new(worker_count);
        let dispatch_late = AtomicUsize::new(0);
        let late_done: Mutex<Vec<(usize, Result<(IrModule, WzModuleMeta), String>)>> =
            Mutex::new(Vec::with_capacity(n));
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_late);
                    loop {
                        let next_item = {
                            let mut q = pending_late
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_late.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_late.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let res = (|| -> Result<(IrModule, WzModuleMeta), String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            tm.optimize_module_post_lto_late_with_extern_nounwind(
                                &mut wz_mod,
                                tm.opt_level,
                                intra_threads,
                                post_early_nounwind.clone(),
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` late optimization failed: {e}")
                            })?;
                            let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                            gc_dead_module_items(
                                &mut wz_mod.ir,
                                &mut post_meta,
                                effective_post_dce_roots,
                            );
                            Ok((wz_mod.ir, post_meta))
                        })();
                        late_done
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
        let mut late_pairs = late_done.into_inner().unwrap_or_else(|e| e.into_inner());
        late_pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
        let mut post_late: Vec<(IrModule, WzModuleMeta)> = Vec::with_capacity(n);
        for (_, res) in late_pairs {
            post_late.push(res?);
        }

        // B2.5: refresh unnamed-addr + cross-partition rodata dedup + GC/re-internalization.
        // When `merge_post_late` is true, whole-program `BisimulationIcfPass` runs right
        // after the merge, so skip the redundant serial cross-partition function dedup pass.
        mark_partition_non_addr_taken_unnamed_addr(&mut post_late, ext_roots_fx);
        if !merge_post_late {
            let _removed = dedup_identical_partition_functions_with_max_rounds(&mut post_late, 2);
        }
        let _post_late_rodata = dedup_cross_partition_rodata(&mut post_late);
        let (_post_late_dropped, _post_late_reint) =
            gc_and_reinternalize_partitions(&mut post_late, ext_roots_fx);

        // Unified post-late FatLTO merge (Mach-O/ELF, `Fat` + `cgu=1`, `<= 40_000` funcs):
        // collapse all parallel post-late partitions into one whole-program module so one
        // global `BisimulationIcfPass`, cold-tail outliner, and `wz-obj` rodata/ICF pass
        // cover the entire binary while saturating all leased threads.
        if merge_post_late {
            let all_empty = post_late.iter().all(|(ir, meta)| {
                ir.functions.is_empty()
                    && ir.aliases.is_empty()
                    && ir.data_objects.is_empty()
                    && ir.global_asm.is_empty()
                    && meta.used_symbols.is_empty()
            });
            if all_empty {
                drop(lease);
                return Ok(Vec::new());
            }
            let ext_roots_set: HashSet<String> = ext_roots_fx.iter().cloned().collect();
            let merged_name = format!("{krate}.{prefix}0");
            let (mut merged_ir, mut merged_meta) = merge_and_icf_post_late_partitions(
                post_late,
                &ext_roots_set,
                ext_roots_fx,
                tm.opt_level,
                total_budget,
            )?;
            demote_available_externally_in_place(&mut merged_ir);
            if let Some(pub_exp) = public_exe_exports {
                hide_non_exported_exe_symbols(&mut merged_ir, &mut merged_meta, pub_exp);
            }
            let mut wz_mod = WzModule::from_ir(merged_name.clone(), merged_ir);
            merged_meta.apply_to(&mut wz_mod);
            let out_path = outputs.temp_path_for_cgu(OutputType::Object, &merged_name);
            write_native_object_cached(
                tm,
                opts,
                &wz_mod,
                total_budget,
                &out_path,
                true,
                None,
            )
            .map_err(|e| format!("post-late FatLTO emission failed: {e}"))?;
            drop(wz_mod);
            drop(lease);
            return Ok(vec![CompiledModule {
                name: merged_name,
                kind: ModuleKind::Regular,
                object: Some(out_path),
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: None,
                global_asm_object: None,
            }]);
        }

        // Refresh `extern_nounwind` after `late` opt, cross-partition dedup, and GC so
        // `wz-arm64` sees every newly collapsed `Invoke -> Call` callee before emission.
        let post_late_nounwind: Option<Arc<FxHashSet<String>>> = if n >= 2 {
            recompute_partitions_extern_nounwind(&post_late, &[], 6)
        } else {
            post_early_nounwind
        };
        let post_late_nw_ref = post_late_nounwind.as_deref();

        // B2b: schedule post-dedup partitions largest-first for final demotion and emission.
        let mut emit_items: Vec<(usize, usize, IrModule, WzModuleMeta)> = post_late
            .into_iter()
            .enumerate()
            .map(|(orig_idx, (ir, meta))| {
                let weight = module_inst_weight(&ir);
                (weight, orig_idx, ir, meta)
            })
            .collect();
        emit_items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let pending_emit = Mutex::new(
            emit_items
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_emit = AtomicUsize::new(worker_count);
        let dispatch_emit = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_emit);
                    loop {
                        let next_item = {
                            let mut q = pending_emit
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_emit.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_emit.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let out_path = outputs.temp_path_for_cgu(OutputType::Object, &part_name);
                        let res = (|| -> Result<CompiledModule, String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            demote_available_externally_in_place(&mut wz_mod.ir);
                            if let Some(pub_exp) = public_exe_exports {
                                let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
                                vis_meta.apply_to(&mut wz_mod);
                            }
                            write_native_object_cached(
                                tm,
                                opts,
                                &wz_mod,
                                intra_threads,
                                &out_path,
                                true,
                                post_late_nw_ref,
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` emission failed: {e}")
                            })?;
                            drop(wz_mod);
                            Ok(CompiledModule {
                                name: part_name,
                                kind: ModuleKind::Regular,
                                object: Some(out_path),
                                dwarf_object: None,
                                bytecode: None,
                                assembly: None,
                                llvm_ir: None,
                                global_asm_object: None,
                            })
                        })();
                        completed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
    } else {
        let pending = Mutex::new(
            ready_for_emit
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_workers = AtomicUsize::new(worker_count);
        let dispatch_else = AtomicUsize::new(0);
        let post_early_nw_ref = post_early_nounwind.as_deref();

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_workers);
                    loop {
                        let next_item = {
                            let mut q = pending.lock().unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_else.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_workers.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let out_path = outputs.temp_path_for_cgu(OutputType::Object, &part_name);
                        let res = (|| -> Result<CompiledModule, String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            if tm.opt_level != OptLevel::None {
                                tm.optimize_module_post_lto_late_with_extern_nounwind(
                                    &mut wz_mod,
                                    tm.opt_level,
                                    intra_threads,
                                    post_early_nounwind.clone(),
                                )
                                .map_err(|e| {
                                    format!("partition `{part_name}` late optimization failed: {e}")
                                })?;
                                let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                gc_dead_module_items(
                                    &mut wz_mod.ir,
                                    &mut post_meta,
                                    effective_post_dce_roots,
                                );
                                post_meta.apply_to(&mut wz_mod);
                            }
                            demote_available_externally_in_place(&mut wz_mod.ir);
                            if let Some(pub_exp) = public_exe_exports {
                                let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
                                vis_meta.apply_to(&mut wz_mod);
                            }
                            write_native_object_cached(
                                tm,
                                opts,
                                &wz_mod,
                                intra_threads,
                                &out_path,
                                true,
                                post_early_nw_ref,
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` emission failed: {e}")
                            })?;
                            drop(wz_mod);
                            Ok(CompiledModule {
                                name: part_name,
                                kind: ModuleKind::Regular,
                                object: Some(out_path),
                                dwarf_object: None,
                                bytecode: None,
                                assembly: None,
                                llvm_ir: None,
                                global_asm_object: None,
                            })
                        })();
                        completed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
    }

    drop(lease);
    let mut pairs = completed.into_inner().unwrap_or_else(|e| e.into_inner());
    pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
    let mut out = Vec::with_capacity(n);
    for (_, res) in pairs {
        out.push(res?);
    }
    Ok(out)
}

/// Returns the pipeline attached to `module` by the producing backend.
fn module_target_machine(module: &WzModule, shared_emitter: &SharedEmitter) -> WzTargetMachine {
    match &module.target_machine {
        Some(tm) => tm.clone(),
        None => emit_shared_fatal(
            shared_emitter,
            format!(
                "wz-mir internal error: module `{}` carries no backend pipeline \
                 (it was not produced by `WzCodegenBackend`)",
                module.name
            ),
        ),
    }
}

fn config_opt_level(config: &ModuleConfig) -> OptLevel {
    config
        .opt_level
        .map(opt_level_from_rustc)
        .unwrap_or(OptLevel::None)
}

/// Returns `true` when `module` meets the minimum function/instruction thresholds used by
/// `wz-opt` (`32` funcs, `6144` insts) or `wz-arm64` (`16` funcs, `4096` insts) /
/// `wz-x86_64` (`16` funcs, `1024` insts) to spawn intra-module worker threads. Skipping
/// `cg-tokens` acquisition for tiny modules prevents them from holding cross-process tokens
/// that larger concurrent CGUs can use.
pub(crate) fn module_parallel_eligible(
    module: &IrModule,
    min_funcs: usize,
    min_insts: usize,
) -> bool {
    if module.functions.len() < min_funcs {
        return false;
    }
    let mut total = 0usize;
    for f in &module.functions {
        total += f.insts.len();
        if total >= min_insts {
            return true;
        }
    }
    false
}

fn saturating_sub_atomic(counter: &AtomicUsize, n: usize) {
    if n == 0 {
        return;
    }
    let mut cur = counter.load(AtomicOrdering::Acquire);
    loop {
        let next = cur.saturating_sub(n);
        match counter.compare_exchange_weak(
            cur,
            next,
            AtomicOrdering::AcqRel,
            AtomicOrdering::Acquire,
        ) {
            Ok(_) => break,
            Err(observed) => cur = observed,
        }
    }
}

/// RAII guard that decrements a crate's remaining-CGU counter when a CGU finishes
/// `codegen`, `serialize_module`, or `optimize_and_codegen_thin`.
pub(crate) struct RemainingCguGuard<'a> {
    counter: Option<&'a AtomicUsize>,
}

impl<'a> RemainingCguGuard<'a> {
    pub(crate) fn new(counter: Option<&'a AtomicUsize>) -> Self {
        Self { counter }
    }
}

impl Drop for RemainingCguGuard<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.counter {
            saturating_sub_atomic(counter, 1);
        }
    }
}

fn acquire_opt_lease(
    module: &IrModule,
    opt_level: OptLevel,
    remaining_cgus: usize,
) -> Option<wz_runtime::codegen_threads::ThreadLease> {
    if opt_level != OptLevel::None && module_parallel_eligible(module, 32, 6144) {
        Some(wz_runtime::codegen_threads::acquire_module_threads(
            remaining_cgus.max(1),
        ))
    } else {
        None
    }
}

fn acquire_codegen_lease(
    module: &IrModule,
    config: &ModuleConfig,
    remaining_cgus: usize,
) -> Option<wz_runtime::codegen_threads::ThreadLease> {
    let min_insts = if module.target.arch == Arch::AArch64 {
        4096
    } else {
        1024
    };
    if matches!(config.emit_obj, EmitObj::ObjectCode(_))
        && module_parallel_eligible(module, 16, min_insts)
    {
        Some(wz_runtime::codegen_threads::acquire_module_threads(
            remaining_cgus.max(1),
        ))
    } else {
        None
    }
}

impl WriteBackendMethods for WzCodegenBackend {
    type Module = WzModule;
    type TargetMachine = WzTargetMachine;
    type ModuleBuffer = WzModuleBuffer;
    type ThinData = WzThinData;

    fn target_machine_factory(&self, sess: &Session) -> TargetMachineFactoryFn<Self> {
        let is_pure_rlib = !sess.opts.test
            && !sess.opts.crate_types.is_empty()
            && non_rlib_crate_types(&sess.opts.crate_types).is_empty();
        let tm = self.make_target_machine_for_crate(sess, is_pure_rlib);
        Arc::new(move |_dcx: DiagCtxtHandle<'_>, _cfg: TargetMachineFactoryConfig| tm.clone())
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        module: &mut ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) {
        let tm = module_target_machine(&module.module_llvm, shared_emitter);
        let opt_level = config_opt_level(config);
        let is_lazy_stub = module.kind == ModuleKind::Regular
            && module.module_llvm.ir.global_asm.is_empty()
            && (tm.lazy_rlib || tm.defer_local_codegen);
        if is_lazy_stub {
            // Defer pre-LTO canonicalization until link-time reachability discards dead
            // upstream functions, avoiding wasted optimizer passes on unreachable `.rlib` code.
            module.module_llvm.pre_lto_only = true;
            return;
        }
        let lease = acquire_opt_lease(&module.module_llvm.ir, opt_level, tm.remaining_cgus());
        let threads = lease.as_ref().map_or(1, |l| l.threads());
        let use_pre_lto = opt_level != OptLevel::None
            && (tm.is_lto
                || (module.kind == ModuleKind::Regular
                    && module.module_llvm.ir.global_asm.is_empty()
                    && tm.embed_wzir));
        let res = if use_pre_lto {
            tm.optimize_module_pre_lto_with_threads(&mut module.module_llvm, opt_level, threads)
        } else {
            tm.optimize_module_with_threads(&mut module.module_llvm, opt_level, threads)
        };
        drop(lease);
        if let Err(e) = res {
            emit_shared_fatal(shared_emitter, format!("wz-mir optimization failed: {e}"));
        }
    }

    fn codegen(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        mut module: ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) -> CompiledModule {
        let tm = module_target_machine(&module.module_llvm, shared_emitter);
        let _cgu_done = RemainingCguGuard::new(
            (module.kind == ModuleKind::Regular).then_some(tm.remaining_cgus.as_ref()),
        );
        let opt_level = config_opt_level(config);
        let artifact_kind = resolve_artifact_kind(&module, &tm);

        let mut pre_lto_wzir: Option<Vec<u8>> = None;
        if artifact_kind == ObjectArtifactKind::NativeWithWzir {
            match encode_wzlt_bundle_full(&module.module_llvm, false) {
                Ok(b) => pre_lto_wzir = Some(b),
                Err(e) => emit_shared_fatal(shared_emitter, e),
            }
        }
        if artifact_kind != ObjectArtifactKind::LazyStubWithWzir
            && module.module_llvm.pre_lto_only
            && opt_level != OptLevel::None
        {
            let opt_lease =
                acquire_opt_lease(&module.module_llvm.ir, opt_level, tm.remaining_cgus());
            let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
            let res = tm.optimize_module_post_lto_with_threads(
                &mut module.module_llvm,
                opt_level,
                opt_threads,
            );
            drop(opt_lease);
            if let Err(e) = res {
                emit_shared_fatal(shared_emitter, format!("wz-mir optimization failed: {e}"));
            }
        }
        let cg_lease = if artifact_kind == ObjectArtifactKind::LazyStubWithWzir {
            None
        } else {
            acquire_codegen_lease(&module.module_llvm.ir, config, tm.remaining_cgus())
        };
        let cg_threads = cg_lease.as_ref().map_or(1, |l| l.threads());
        let opts = tm.emit_options(opt_level);
        let compiled = emit_module_artifacts(
            cgcx,
            shared_emitter,
            &mut module.module_llvm,
            module.kind,
            config,
            &tm,
            &opts,
            cg_threads,
            artifact_kind,
            pre_lto_wzir.as_deref(),
            None,
        );
        drop(cg_lease);
        compiled
    }

    fn serialize_module(module: Self::Module, is_thin: bool) -> Self::ModuleBuffer {
        let remaining = module
            .target_machine
            .as_ref()
            .map(|tm| Arc::clone(&tm.remaining_cgus));
        let _cgu_done = RemainingCguGuard::new(remaining.as_deref());
        WzModuleBuffer::from_module(module, is_thin)
    }

    fn optimize_and_codegen_fat_lto(
        sess: &Session,
        cgcx: &CodegenContext,
        shared_emitter: &SharedEmitter,
        tm_factory: TargetMachineFactoryFn<Self>,
        exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        let tm = tm_factory(sess.dcx(), TargetMachineFactoryConfig::new(cgcx, "fat-lto"));
        let mut lto_inputs: Vec<LtoInputModule> = Vec::with_capacity(modules.len());
        for input in modules {
            match input {
                FatLtoInput::InMemory(mc) => {
                    let meta = WzModuleMeta::from_module(&mc.module_llvm);
                    lto_inputs.push(LtoInputModule {
                        crate_name: mc.module_llvm.name.clone(),
                        is_local: true,
                        ir: mc.module_llvm.ir,
                        meta,
                    });
                }
                FatLtoInput::Serialized { bitcode_path, .. } => {
                    match fs::read(&bitcode_path)
                        .map_err(|e| e.to_string())
                        .and_then(|b| decode_wzlt_bundle_full(&b))
                    {
                        Ok((ir, meta)) => lto_inputs.push(LtoInputModule {
                            crate_name: meta.module_name.clone(),
                            is_local: true,
                            ir,
                            meta,
                        }),
                        Err(e) => emit_shared_fatal(
                            shared_emitter,
                            format!(
                                "failed to decode FatLTO bitcode `{}`: {e}",
                                bitcode_path.display()
                            ),
                        ),
                    }
                }
            }
        }

        let mut exported: HashSet<String> = exported_symbols_for_lto.iter().cloned().collect();
        add_standard_runtime_roots(&mut exported);
        let absorb_upstream = WzLtoMode::from_process_env() != Some(WzLtoMode::Off);
        let mut has_unabsorbed_rlib = false;
        for (idx, rlib_path) in each_linked_rlib_for_lto.iter().enumerate() {
            match scan_rlib_archive(
                rustc_hir::def_id::CrateNum::from_usize(idx + 1),
                format!("rlib{idx}"),
                rlib_path.clone(),
                absorb_upstream,
            ) {
                Ok(mut arch) => {
                    exported.extend(arch.native_undefs.drain(..));
                    if absorb_upstream && arch.has_wzir {
                        lto_inputs.append(&mut arch.wzir_modules);
                    } else {
                        has_unabsorbed_rlib = true;
                    }
                }
                Err(_) => {
                    has_unabsorbed_rlib = true;
                }
            }
        }
        if has_unabsorbed_rlib {
            for im in &lto_inputs {
                if !im.is_local {
                    continue;
                }
                for f in &im.ir.functions {
                    if f.meta.linkage == IrLinkage::External {
                        exported.insert(f.name.clone());
                    }
                }
                for a in &im.ir.aliases {
                    if a.linkage == IrLinkage::External {
                        exported.insert(a.name.clone());
                    }
                }
            }
        }
        crate::lto::expand_root_name_variants(&mut exported);

        let (merged_ir, merged_meta) = if lto_inputs.is_empty() {
            (
                IrModule::new(target_spec_from_cgcx(
                    &cgcx.target_arch,
                    cgcx.target_is_like_darwin,
                    cgcx.is_pe_coff,
                )),
                WzModuleMeta::default(),
            )
        } else {
            let selected = select_reachable_modules(lto_inputs, &exported);
            if selected.is_empty() {
                (
                    IrModule::new(target_spec_from_cgcx(
                        &cgcx.target_arch,
                        cgcx.target_is_like_darwin,
                        cgcx.is_pe_coff,
                    )),
                    WzModuleMeta::default(),
                )
            } else {
                match merge_lto_modules(selected, Some(&exported)) {
                    Ok(pair) => pair,
                    Err(e) => {
                        emit_shared_fatal(shared_emitter, format!("FatLTO module merge failed: {e}"))
                    }
                }
            }
        };
        let mut merged_mod = WzModule::from_ir("lto.fat".to_string(), merged_ir);
        merged_meta.apply_to(&mut merged_mod);
        let opt_lease = acquire_opt_lease(&merged_mod.ir, tm.opt_level, 1);
        let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
        let opt_res =
            tm.optimize_module_post_lto_with_threads(&mut merged_mod, tm.opt_level, opt_threads);
        drop(opt_lease);
        if let Err(e) = opt_res {
            emit_shared_fatal(shared_emitter, format!("FatLTO optimization failed: {e}"));
        }
        demote_available_externally_in_place(&mut merged_mod.ir);
        let mut post_meta = WzModuleMeta::from_module(&merged_mod);
        gc_dead_module_items(&mut merged_mod.ir, &mut post_meta, Some(&exported));
        post_meta.apply_to(&mut merged_mod);

        let cg_lease = acquire_codegen_lease(&merged_mod.ir, &cgcx.module_config, 1);
        let cg_threads = cg_lease.as_ref().map_or(1, |l| l.threads());
        let opts = tm.emit_options(tm.opt_level);
        let compiled = emit_module_artifacts(
            cgcx,
            shared_emitter,
            &mut merged_mod,
            ModuleKind::Regular,
            &cgcx.module_config,
            &tm,
            &opts,
            cg_threads,
            ObjectArtifactKind::NativeOnly,
            None,
            None,
        );
        drop(cg_lease);
        compiled
    }

    fn run_thin_lto(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _incr_comp_session: Option<&BorrowedIncrCompSession>,
        dcx: DiagCtxtHandle<'_>,
        exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        let mut serialized_modules = Vec::with_capacity(modules.len());
        let mut module_names = Vec::with_capacity(modules.len());
        let mut summaries = Vec::with_capacity(modules.len());
        let mut exported: HashSet<String> = exported_symbols_for_lto.iter().cloned().collect();
        add_standard_runtime_roots(&mut exported);

        for input in modules {
            let (name, sm) = match input {
                ThinLtoInput::Red { name, buffer } => (name, buffer),
                ThinLtoInput::Green { wp, bitcode_path } => {
                    (wp.cgu_name, SerializedModule::from_file(&bitcode_path))
                }
            };
            let summary = match &sm {
                SerializedModule::Local(buf) => {
                    if let Some(live) = buf.live_module() {
                        ModuleSymbolSummary::from_ir_with_used(&name, &live.ir, &live.used_symbols)
                    } else {
                        decode_wzlt_summary(buf.data()).unwrap_or_else(|e| {
                            dcx.fatal(format!("ThinLTO summary decode failed for `{name}`: {e}"))
                        })
                    }
                }
                _ => decode_wzlt_summary(sm.data()).unwrap_or_else(|e| {
                    dcx.fatal(format!("ThinLTO summary decode failed for `{name}`: {e}"))
                }),
            };
            summaries.push(summary);
            module_names.push(
                CString::new(name.as_bytes()).unwrap_or_else(|_| CString::new("cgu").unwrap()),
            );
            serialized_modules.push(sm);
        }

        // Also absorb `.wzir` upstream `.rlib` modules only for real cross-crate ThinLTO.
        let mut seen_mod_names: HashSet<String> = module_names
            .iter()
            .filter_map(|c| c.to_str().ok().map(str::to_owned))
            .collect();
        if cgcx.lto == rustc_session::config::Lto::Thin
            && WzLtoMode::from_process_env() != Some(WzLtoMode::Off)
        {
            for (r_idx, rlib_path) in each_linked_rlib_for_lto.iter().enumerate() {
                if let Ok(mut arch) = scan_rlib_archive(
                    rustc_hir::def_id::CrateNum::from_usize(r_idx + 1),
                    format!("rlib{r_idx}"),
                    rlib_path.clone(),
                    true,
                ) {
                    exported.extend(arch.native_undefs.drain(..));
                    if arch.has_wzir {
                        for im in arch.wzir_modules {
                            let base_name = if im.meta.module_name.is_empty() {
                                format!("rlib{r_idx}_cgu")
                            } else {
                                im.meta.module_name.clone()
                            };
                            let mut name = base_name.clone();
                            let mut seq = 1u32;
                            while !seen_mod_names.insert(name.clone()) {
                                name = format!("{base_name}.r{r_idx}_{seq}");
                                seq += 1;
                            }
                            let summary = ModuleSymbolSummary::from_ir_with_used(
                                &name,
                                &im.ir,
                                &im.meta.used_symbols,
                            );
                            let mut wz = WzModule::from_ir(name.clone(), im.ir);
                            im.meta.apply_to(&mut wz);
                            summaries.push(summary);
                            module_names.push(
                                CString::new(name.as_bytes())
                                    .unwrap_or_else(|_| CString::new("rlib_cgu").unwrap()),
                            );
                            serialized_modules
                                .push(SerializedModule::Local(WzModuleBuffer::from_module(wz, true)));
                        }
                    }
                }
            }
        }
        crate::lto::expand_root_name_variants(&mut exported);

        let exported_vec: Vec<String> = exported.into_iter().collect();
        let opt_level = config_opt_level(&cgcx.module_config);
        let thin_data = WzThinData::build_with_imports(
            &exported_vec,
            summaries,
            |idx| match serialized_modules.get(idx)? {
                SerializedModule::Local(buf) => buf.live_module().map(|live| {
                    (
                        &live.ir,
                        &live.extern_data,
                        &live.fn_link_sections,
                        &live.data_link_sections,
                    )
                }),
                _ => None,
            },
            opt_level,
        );
        let shared = Arc::new(ThinShared {
            data: thin_data,
            modules: serialized_modules,
            module_names,
        });

        let thin_modules = (0..shared.modules.len())
            .map(|idx| ThinModule {
                shared: Arc::clone(&shared),
                idx,
            })
            .collect();

        (thin_modules, Vec::new())
    }

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
        let _thin_done =
            RemainingCguGuard::new(Some(thin.shared.data.remaining_modules.as_ref()));
        let name = thin.name().to_string();
        let live_tm = match &thin.shared.modules[thin.idx] {
            SerializedModule::Local(buf) => {
                buf.live_module().and_then(|live| live.target_machine.clone())
            }
            _ => None,
        };
        let tm = live_tm.unwrap_or_else(|| {
            let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
            tm_factory(dcx.handle(), TargetMachineFactoryConfig::new(cgcx, &name))
        });
        let opt_level = config_opt_level(&cgcx.module_config);
        let keep_debug = opt_level == OptLevel::None || tm.optimizer.preserves_inst_ids();
        let (mut ir, mut meta, live_debug) = match &thin.shared.modules[thin.idx] {
            SerializedModule::Local(buf) => match buf.to_ir_and_meta() {
                Ok((m, meta)) => (
                    m,
                    meta,
                    buf.live_module().map(|live| {
                        if keep_debug {
                            live.debug.clone()
                        } else {
                            DebugUnitInfo::default()
                        }
                    }),
                ),
                Err(e) => emit_shared_fatal(
                    shared_emitter,
                    format!("ThinLTO local decode failed for `{name}`: {e}"),
                ),
            },
            other => match decode_wzlt_bundle_full(other.data()) {
                Ok((m, meta)) => (m, meta, None),
                Err(e) => emit_shared_fatal(
                    shared_emitter,
                    format!("ThinLTO wire decode failed for `{name}`: {e}"),
                ),
            },
        };

        let regular_no_asm = ir.global_asm.is_empty();
        let artifact_kind = if regular_no_asm && (tm.lazy_rlib || tm.defer_local_codegen) {
            ObjectArtifactKind::LazyStubWithWzir
        } else if regular_no_asm && tm.embed_wzir {
            ObjectArtifactKind::NativeWithWzir
        } else {
            ObjectArtifactKind::NativeOnly
        };
        let opt_level = config_opt_level(&cgcx.module_config);
        let opts = tm.emit_options(opt_level);

        if artifact_kind == ObjectArtifactKind::LazyStubWithWzir {
            let mut wz_mod = WzModule::from_ir(name, ir);
            meta.apply_to(&mut wz_mod);
            if let Some(dbg) = live_debug {
                wz_mod.debug = dbg;
            }
            return emit_module_artifacts(
                cgcx,
                shared_emitter,
                &mut wz_mod,
                ModuleKind::Regular,
                &cgcx.module_config,
                &tm,
                &opts,
                1,
                ObjectArtifactKind::LazyStubWithWzir,
                None,
                None,
            );
        }

        let pre_lto_wzir = if artifact_kind == ObjectArtifactKind::NativeWithWzir {
            let mut pre_meta = meta.clone();
            pre_meta.module_name = name.clone();
            match encode_wzlt_bundle_with_meta(&ir, &pre_meta, false) {
                Ok(b) => Some(b),
                Err(e) => emit_shared_fatal(shared_emitter, e),
            }
        } else {
            None
        };

        internalize_thin_module_with_keep(
            &mut ir,
            &thin.shared.data.exported_symbols,
            &thin.shared.data.keep_external,
        );
        if let Some(plan) = thin.shared.data.import_plans.get(thin.idx)
            && !plan.is_empty()
        {
            import_thin_functions(&mut ir, &mut meta.extern_data, thin.idx, plan, |src_idx| {
                match thin.shared.modules.get(src_idx)? {
                    SerializedModule::Local(buf) => buf
                        .live_module()
                        .map(|live| (&live.ir, &live.extern_data)),
                    _ => None,
                }
            });
        }

        let mut wz_mod = WzModule::from_ir(name, ir);
        meta.apply_to(&mut wz_mod);
        if let Some(dbg) = live_debug {
            wz_mod.debug = dbg;
        }
        let remaining_thin = thin
            .shared
            .data
            .remaining_modules
            .load(AtomicOrdering::Acquire)
            .max(1);
        let opt_lease = acquire_opt_lease(&wz_mod.ir, opt_level, remaining_thin);
        let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
        let opt_res = tm.optimize_module_post_lto_with_extern_nounwind(
            &mut wz_mod,
            opt_level,
            opt_threads,
            thin.shared.data.extern_nounwind.clone(),
        );
        drop(opt_lease);
        if let Err(e) = opt_res {
            emit_shared_fatal(
                shared_emitter,
                format!("ThinLTO optimization failed for `{}`: {e}", wz_mod.name),
            );
        }
        if opt_level != OptLevel::None {
            demote_available_externally_in_place(&mut wz_mod.ir);
            let mut post_meta = WzModuleMeta::from_module(&wz_mod);
            gc_dead_module_items(&mut wz_mod.ir, &mut post_meta, None);
            post_meta.apply_to(&mut wz_mod);
        }

        let remaining_thin = thin
            .shared
            .data
            .remaining_modules
            .load(AtomicOrdering::Acquire)
            .max(1);
        let cg_lease = acquire_codegen_lease(&wz_mod.ir, &cgcx.module_config, remaining_thin);
        let cg_threads = cg_lease.as_ref().map_or(1, |l| l.threads());
        let opts = tm.emit_options(opt_level);
        let compiled = emit_module_artifacts(
            cgcx,
            shared_emitter,
            &mut wz_mod,
            ModuleKind::Regular,
            &cgcx.module_config,
            &tm,
            &opts,
            cg_threads,
            artifact_kind,
            pre_lto_wzir.as_deref(),
            thin.shared.data.extern_nounwind.as_deref(),
        );
        drop(cg_lease);
        compiled
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WzCodegenBackend>();
    assert_send_sync::<WzTargetMachine>();
    assert_send_sync::<WzModuleBuffer>();
    assert_send_sync::<WzThinData>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::DataReloc;

    fn host_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").expect("parse target")
    }

    fn settings() -> SessionCodegenSettings {
        SessionCodegenSettings {
            rustc_version: "1.102.0-nightly (8eb778d04 2026-11-12)",
            target_triple: "aarch64-apple-darwin".to_owned(),
            target_cpu: "apple-m1".to_owned(),
            target_features: String::new(),
            reloc_model: "pic".to_owned(),
            code_model: "None".to_owned(),
            debuginfo: "None".to_owned(),
            panic_strategy: "Unwind".to_owned(),
        }
    }

    #[test]
    fn default_emitter_fails_closed_with_clear_message() {
        let target = host_target();
        let module = WzModule::from_ir("cgu".to_owned(), IrModule::new(target));
        let err = NoMachineBackendEmitter
            .emit_wz_object(&module, &target, &EmitOptions::default())
            .expect_err("default emitter must not produce objects");
        assert!(err.contains("no machine-code backend registered"), "{err}");
        assert!(err.contains("aarch64"), "{err}");
        assert!(err.contains("WHIZZLER_V2_EMITTER=ir-only"), "{err}");
        assert!(
            NoMachineBackendEmitter
                .emit_assembly(&module.ir, &target, &EmitOptions::default())
                .is_err()
        );
        let backend = WzCodegenBackend::new();
        assert_eq!(backend.emitter_identity(), "no-machine-backend");
    }

    #[test]
    fn default_emitter_resolves_for_supported_targets() {
        for triple in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
        ] {
            let t = TargetSpec::parse(triple).unwrap();
            let r = default_emitter_for(&t, Arc::new(NoMachineBackendEmitter));
            assert_eq!(r.name(), "wz-arm64", "{triple}");
            assert!(r.produces_executable_code(), "{triple}");
        }

        for triple in [
            "x86_64-pc-windows-msvc",
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "x86_64-apple-darwin",
        ] {
            let t = TargetSpec::parse(triple).unwrap();
            let r = default_emitter_for(&t, Arc::new(NoMachineBackendEmitter));
            assert_eq!(r.name(), "wz-x86_64", "{triple}");
            assert!(r.produces_executable_code(), "{triple}");
        }

        // Explicitly registered emitters are never replaced.
        let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let r = default_emitter_for(&darwin, Arc::new(WzIrObjectEmitter));
        assert_eq!(r.name(), "wz-ir-skeleton");
        let win64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let r_win = default_emitter_for(&win64, Arc::new(WzIrObjectEmitter));
        assert_eq!(r_win.name(), "wz-ir-skeleton");

        // Each emitter itself refuses foreign-arch targets.
        let arm_linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let module_x86 = WzModule::from_ir("cgu".to_owned(), IrModule::new(win64));
        let err = Arm64Emitter
            .emit_wz_object(&module_x86, &win64, &EmitOptions::default())
            .expect_err("foreign target for arm64");
        assert!(err.contains("unsupported target"), "{err}");
        let module_al = WzModule::from_ir("cgu".to_owned(), IrModule::new(arm_linux));
        let err_x86 = X86_64Emitter
            .emit_wz_object(&module_al, &arm_linux, &EmitOptions::default())
            .expect_err("foreign target for x86_64");
        assert!(err_x86.contains("unsupported target"), "{err_x86}");

        // Empty supported modules emit valid objects.
        for triple in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
        ] {
            let t = TargetSpec::parse(triple).unwrap();
            let m = WzModule::from_ir("cgu".to_owned(), IrModule::new(t));
            let obj = Arm64Emitter
                .emit_wz_object(&m, &t, &EmitOptions::default())
                .unwrap_or_else(|e| panic!("empty {triple} module failed: {e}"));
            assert!(!obj.is_empty(), "{triple}");
        }
        for triple in [
            "x86_64-pc-windows-msvc",
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "x86_64-apple-darwin",
        ] {
            let t = TargetSpec::parse(triple).unwrap();
            let m = WzModule::from_ir("cgu".to_owned(), IrModule::new(t));
            let obj_x = X86_64Emitter
                .emit_wz_object(&m, &t, &EmitOptions::default())
                .unwrap_or_else(|e| panic!("empty {triple} module failed: {e}"));
            assert!(!obj_x.is_empty(), "{triple}");
        }
    }

    #[test]
    fn skeleton_emitter_rejects_out_of_bounds_data_relocation() {
        let target = host_target();
        let mut ir = IrModule::new(target);
        let target_data = ir.add_data_object("target", 8, IrDataSection::Data, vec![0; 8]);
        let short = ir.add_data_object("short_ptr", 8, IrDataSection::Data, vec![0; 12]);
        ir.data_objects[short.index()].relocs.push(DataReloc {
            offset: 8,
            target: GlobalRef::Data(target_data),
            addend: 0,
            kind: IrDataRelocKind::AbsPtr,
        });
        let err = WzIrObjectEmitter::build_object_module(&ir, &target, &EmitOptions::default())
            .expect_err("relocation past the end must be rejected");
        assert!(
            err.contains("short_ptr") && err.contains("offset 8"),
            "{err}"
        );

        // In-bounds relocations are still accepted.
        ir.data_objects[short.index()].relocs[0].offset = 4;
        let obj = WzIrObjectEmitter::build_object_module(&ir, &target, &EmitOptions::default())
            .expect("in-bounds relocation");
        let short_obj = obj
            .data
            .iter()
            .find(|d| d.symbol.name == "short_ptr")
            .expect("short_ptr emitted");
        assert_eq!(short_obj.relocs.len(), 1);
        assert!(!WzIrObjectEmitter.produces_executable_code());
    }

    #[test]
    fn object_cache_key_covers_build_id_emitter_identity_and_options() {
        let target = host_target();
        let module = WzModule::from_ir("cgu".to_owned(), IrModule::new(target));
        let st = settings();
        let opts = EmitOptions::default();
        let base = object_cache_key(&[1; 32], &st, &target, &WzIrObjectEmitter, &opts, &module);
        assert_eq!(
            base,
            object_cache_key(&[1; 32], &st, &target, &WzIrObjectEmitter, &opts, &module),
            "key must be deterministic"
        );
        assert_ne!(
            base,
            object_cache_key(&[2; 32], &st, &target, &WzIrObjectEmitter, &opts, &module),
            "compiler build id must be part of the key"
        );
        assert_ne!(
            base,
            object_cache_key(
                &[1; 32],
                &st,
                &target,
                &NoMachineBackendEmitter,
                &opts,
                &module
            ),
            "emitter identity must be part of the key"
        );
        let pic_off = EmitOptions { pic: false, ..opts };
        assert_ne!(
            base,
            object_cache_key(
                &[1; 32],
                &st,
                &target,
                &WzIrObjectEmitter,
                &pic_off,
                &module
            )
        );
        let icf_on = EmitOptions {
            object_options: ObjectOptions {
                fold_identical: true,
                ..ObjectOptions::default()
            },
            ..opts
        };
        assert_ne!(
            base,
            object_cache_key(
                &[1; 32],
                &st,
                &target,
                &WzIrObjectEmitter,
                &icf_on,
                &module
            ),
            "ObjectOptions must be part of the cache key"
        );
        let mut st2 = st.clone();
        st2.rustc_version = "1.102.0-nightly (0000000 2026-11-12)";
        assert_ne!(
            base,
            object_cache_key(&[1; 32], &st2, &target, &WzIrObjectEmitter, &opts, &module),
            "rustc version/commit must be part of the key"
        );
    }

    #[test]
    fn backend_env_parsing_is_strict() {
        let parse = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            WzBackendEnv::parse(move |k| {
                owned.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone())
            })
        };
        assert_eq!(parse(&[]), Ok(WzBackendEnv::default()));
        let env = parse(&[
            ("WHIZZLER_V2_EMITTER", "ir-only"),
            ("WHIZZLER_FAST_DEPS", "0"),
            ("WHIZZLER_RMETA_CACHE_MB", "64"),
        ])
        .unwrap();
        assert!(env.ir_only_emitter && !env.fast_deps);
        assert_eq!(env.rmeta_cache_mb, Some(64));
        let arm = parse(&[("WHIZZLER_V2_EMITTER", "arm64")]).unwrap();
        assert!(arm.arm64_emitter && !arm.ir_only_emitter && !arm.x86_64_emitter);
        let x86 = parse(&[("WHIZZLER_V2_EMITTER", "x86_64")]).unwrap();
        assert!(x86.x86_64_emitter && !x86.ir_only_emitter && !x86.arm64_emitter);
        assert!(parse(&[("WHIZZLER_V2_EMITTER", "riscv64")]).is_err());
        assert!(parse(&[("WHIZZLER_RMETA_CACHE_MB", "lots")]).is_err());
        assert!(parse(&[("WHIZZLER_RMETA_CACHE_MB", "0")]).is_err());
        assert!(parse(&[("WHIZZLER_CACHE_DIR", " ")]).is_err());
        assert!(parse(&[("WHIZZLER_FAST_DEPS", "perhaps")]).is_err());
        let lto_auto = parse(&[("WHIZZLER_LTO", "auto")]).unwrap();
        assert_eq!(lto_auto.lto_mode, Some(WzLtoMode::Auto));
        let lto_off = parse(&[("WHIZZLER_LTO", "0"), ("WHIZZLER_LAZY_LIBS", "0"), ("WHIZZLER_DEV_LAZY", "1")]).unwrap();
        assert_eq!(lto_off.lto_mode, Some(WzLtoMode::Off));
        assert!(!lto_off.lazy_libs && lto_off.dev_lazy);
        assert!(parse(&[("WHIZZLER_LTO", "bogus")]).is_err());
        assert!(parse(&[("WHIZZLER_LAZY_LIBS", "maybe")]).is_err());
        assert!(parse(&[("WHIZZLER_DEV_LAZY", "maybe")]).is_err());
    }

    #[test]
    fn lazy_libs_deps_mode_keeps_primary_package_eager_and_deps_lazy() {
        let parse = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            WzBackendEnv::parse(move |k| {
                owned.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone())
            })
        };
        assert!(parse(&[]).unwrap().lazy_libs);
        assert!(parse(&[("WHIZZLER_LAZY_LIBS", "1")]).unwrap().lazy_libs);
        assert!(parse(&[("WHIZZLER_LAZY_LIBS", "true")]).unwrap().lazy_libs);
        assert!(!parse(&[("WHIZZLER_LAZY_LIBS", "0")]).unwrap().lazy_libs);
        assert!(!parse(&[("WHIZZLER_LAZY_LIBS", "false")]).unwrap().lazy_libs);
        for val in ["deps", "DEPS", "Deps"] {
            assert!(
                parse(&[("WHIZZLER_LAZY_LIBS", val)]).unwrap().lazy_libs,
                "transitive dep with WHIZZLER_LAZY_LIBS={val} must stay lazy"
            );
            assert!(
                !parse(&[("WHIZZLER_LAZY_LIBS", val), ("CARGO_PRIMARY_PACKAGE", "1")])
                    .unwrap()
                    .lazy_libs,
                "primary package with WHIZZLER_LAZY_LIBS={val} must stay eager"
            );
        }
        assert!(parse(&[("WHIZZLER_LAZY_LIBS", "invalid")]).is_err());
    }

    #[test]
    fn incremental_mode_tag_scopes_by_codegen_env_without_double_nesting() {
        let base = WzBackendEnv::default();
        let tag_base = incremental_mode_tag(&base).expect("test binary must have image digest");
        assert!(
            tag_base.starts_with("wz-") && tag_base.len() == 19,
            "unexpected tag format: {tag_base}"
        );
        assert!(
            tag_base[3..].bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "tag suffix must be 16 lowercase hex chars: {tag_base}"
        );

        // Non-codegen env fields must not churn the incremental mode tag.
        let mut non_codegen = base.clone();
        non_codegen.fast_deps = !base.fast_deps;
        non_codegen.rmeta_cache_mb = Some(128);
        non_codegen.cache_dir = Some(PathBuf::from("/tmp/wz-cache"));
        assert_eq!(incremental_mode_tag(&non_codegen), Some(tag_base.clone()));

        // Every codegen/object-affecting mode flag must produce a distinct tag.
        let mut variants = Vec::new();
        let mut v = base.clone();
        v.dev_lazy = true;
        variants.push(("dev_lazy", v));
        let mut v = base.clone();
        v.lazy_libs = false;
        variants.push(("lazy_libs=false", v));
        for lto in [
            WzLtoMode::Off,
            WzLtoMode::Auto,
            WzLtoMode::Thin,
            WzLtoMode::Fat,
        ] {
            let mut v = base.clone();
            v.lto_mode = Some(lto);
            variants.push(("lto_mode", v));
        }
        let mut v = base.clone();
        v.ir_only_emitter = true;
        variants.push(("ir_only_emitter", v));
        let mut v = base.clone();
        v.arm64_emitter = true;
        variants.push(("arm64_emitter", v));
        let mut v = base.clone();
        v.x86_64_emitter = true;
        variants.push(("x86_64_emitter", v));

        let mut seen = HashSet::new();
        seen.insert(tag_base.clone());
        for (label, env) in &variants {
            let tag = incremental_mode_tag(env).expect("tag must be Some");
            assert!(
                seen.insert(tag.clone()),
                "duplicate incremental mode tag `{tag}` for variant `{label}`"
            );
        }

        // `scope_incremental_dir` appends tag once and avoids double-nesting.
        let raw_dir = Path::new("/tmp/project/target/debug/incremental");
        let scoped = scope_incremental_dir(raw_dir, &base).expect("scoped dir");
        assert_eq!(scoped, raw_dir.join(&tag_base));
        assert_eq!(scope_incremental_dir(&scoped, &base), Some(scoped.clone()));

        // `incremental_dir_matches_mode` only matches the exact active mode tag.
        assert!(!incremental_dir_matches_mode(raw_dir, &base));
        assert!(incremental_dir_matches_mode(&scoped, &base));
        assert!(!incremental_dir_matches_mode(&scoped, &variants[0].1));
    }

    #[test]
    fn object_cache_key_distinguishes_native_wzir_and_lazy_stub() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let module = WzModule::from_ir("cgu".to_owned(), IrModule::new(target));
        let st = settings();
        let opts = EmitOptions::default();
        let wzir = b"WZLT\x01\x00\x00\x00dummy";
        let k_native = object_cache_key_with_kind(
            &[1; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        let k_with_wzir = object_cache_key_with_kind(
            &[1; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::NativeWithWzir,
            Some(wzir),
        );
        let k_lazy = object_cache_key_with_kind(
            &[1; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::LazyStubWithWzir,
            Some(wzir),
        );
        assert_ne!(k_native, k_with_wzir);
        assert_ne!(k_native, k_lazy);
        assert_ne!(k_with_wzir, k_lazy);
        let stub = emit_lazy_stub_object("demo.cgu0", &target, wzir).unwrap();
        assert_eq!(wz_obj::read_embedded_wzir(&stub).as_deref(), Some(wzir.as_slice()));
        assert!(
            wz_runtime::find_deferred_native_code_symbol(&stub)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn object_cache_key_is_deterministic_and_sensitive_to_debug_line_tables() {
        use crate::debuginfo::DebugSourceLoc;
        use crate::repr::WzDebugScope;

        let target = host_target();
        let st = SessionCodegenSettings {
            rustc_version: "1.99.0-nightly",
            target_triple: target.to_string(),
            target_cpu: "generic".to_owned(),
            target_features: String::new(),
            reloc_model: "pic".to_owned(),
            code_model: "None".to_owned(),
            debuginfo: "Full".to_owned(),
            panic_strategy: "Unwind".to_owned(),
        };
        let opts_dbg = EmitOptions {
            emit_debug: true,
            ..EmitOptions::default()
        };
        let opts_nodbg = EmitOptions {
            emit_debug: false,
            ..EmitOptions::default()
        };

        let mut m0 = WzModule::from_ir("dbg_key.cgu0".to_owned(), IrModule::new(target));
        let f0 = m0.debug.intern_file("src/a.rs");
        let l0 = m0.debug.add_loc(DebugSourceLoc {
            file_id: f0,
            line: 10,
            col: 5,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        m0.debug
            .record_inst_loc(wz_ir::FuncId::new(0), wz_ir::InstId::new(0), l0);

        let k0a = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m0,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        let k0b = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m0,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_eq!(k0a, k0b, "binary object cache key must be deterministic");

        // Changing `files` changes the key.
        let mut m_file = m0.clone();
        m_file.debug.files[0].path = "src/b.rs".to_owned();
        let k_file = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_file,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_file, "key must be sensitive to debug.files");

        // Changing `locs` changes the key.
        let mut m_loc = m0.clone();
        m_loc.debug.locs[0].line = 11;
        let k_loc = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_loc,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_loc, "key must be sensitive to debug.locs");

        // Changing `inst_locs` changes the key.
        let mut m_inst = m0.clone();
        m_inst.debug.record_inst_loc(wz_ir::FuncId::new(0), wz_ir::InstId::new(1), l0);
        let k_inst = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_inst,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_inst, "key must be sensitive to debug.inst_locs");

        // Changing dense `inst_locs_by_func` alone (line-tables-only mode) changes the key.
        let mut m_dense = m0.clone();
        m_dense
            .debug
            .record_inst_loc_indexed(wz_ir::FuncId::new(0), wz_ir::InstId::new(2), l0);
        let k_dense = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_dense,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_dense, "key must be sensitive to debug.inst_locs_by_func");

        // Changing `line_tables_only` changes the key.
        let mut m_lto = m0.clone();
        m_lto.debug.line_tables_only = true;
        let k_lto = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_lto,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_lto, "key must be sensitive to debug.line_tables_only");

        // Changing `scopes` changes the key.
        let mut m_scope = m0.clone();
        m_scope.debug.add_scope(crate::debuginfo::DebugScopeRecord {
            id: WzDebugScope::default(),
            parent: None,
            func: Some(wz_ir::FuncId::new(0)),
            name: "demo_fn".to_owned(),
            file_id: f0,
            line: 10,
        });
        let k_scope = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_scope,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(k0a, k_scope, "key must be sensitive to debug.scopes");

        // Changing `vtable_debug_names` changes the key.
        let mut m_vtable = m0.clone();
        m_vtable
            .debug
            .vtable_debug_names
            .push("vtable<Foo as Bar>".to_owned());
        let k_vtable = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_dbg,
            &m_vtable,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_ne!(
            k0a, k_vtable,
            "key must be sensitive to debug.vtable_debug_names"
        );

        // When `emit_debug == false`, debug table edits must not perturb the key.
        let k_no0 = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_nodbg,
            &m0,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        let k_no1 = object_cache_key_with_kind(
            &[7; 32],
            &st,
            &target,
            &Arm64Emitter,
            &opts_nodbg,
            &m_inst,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        assert_eq!(k_no0, k_no1);
    }

    #[test]
    fn compiler_build_id_is_available_and_version_sensitive() {
        let a = compiler_build_id("rustc A").expect("backend image must be identifiable");
        let b = compiler_build_id("rustc B").unwrap();
        assert_ne!(a, b);
        assert_eq!(a, compiler_build_id("rustc A").unwrap());
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn backend_image_path_resolves_to_existing_file() {
        let path = backend_image_path().expect("backend image path must resolve on unix/windows");
        assert!(
            path.is_file(),
            "resolved backend image path must exist on disk: {}",
            path.display()
        );
    }

    #[test]
    fn noop_optimizer_optimize_with_cache_delegates_cleanly() {
        let mut ir = IrModule::new(host_target());
        let cache = ContentCache::in_memory(64 * 1024);
        NoopOptimizer
            .optimize_with_cache(&mut ir, OptLevel::Default, Some(&cache))
            .expect("default optimize_with_cache must delegate to optimize");
    }

    #[test]
    fn target_cpu_expansion_and_negative_overrides() {
        let v2 = expand_x86_64_target_cpu("x86-64-v2");
        assert!(v2.contains(&"sse4.2") && v2.contains(&"popcnt") && v2.contains(&"ssse3"));
        assert!(!v2.contains(&"avx2"));

        let v3 = expand_x86_64_target_cpu("x86-64-v3");
        assert!(v3.contains(&"avx2") && v3.contains(&"bmi2") && v3.contains(&"fma") && v3.contains(&"xsave"));
        assert!(!v3.contains(&"avx512f"));

        let v4 = expand_x86_64_target_cpu("x86-64-v4");
        assert!(v4.contains(&"avx512f") && v4.contains(&"avx512bw") && v4.contains(&"avx512vl"));

        assert!(expand_x86_64_target_cpu("generic").is_empty());

        #[cfg(target_arch = "x86_64")]
        {
            let native = expand_x86_64_target_cpu("native");
            assert_eq!(native.contains(&"avx2"), std::arch::is_x86_feature_detected!("avx2"));
            assert_eq!(native.contains(&"sse4.1"), std::arch::is_x86_feature_detected!("sse4.1"));
        }

        rustc_span::create_default_session_globals_then(|| {
            let mut enabled: UnordSet<Symbol> = v3.iter().map(|s| Symbol::intern(s)).collect();
            remove_feature_and_dependents(&mut enabled, "xsave");
            assert!(!enabled.contains(&Symbol::intern("avx")));
            assert!(!enabled.contains(&Symbol::intern("avx2")));
            assert!(!enabled.contains(&Symbol::intern("fma")));
            assert!(enabled.contains(&Symbol::intern("sse4.2")));
        });

        let wz_target::CpuFeatures::X86_64(no_avx2_with_avx) =
            crate::rustc_compat::cpu_features_from_symbols(
                Arch::X86_64,
                ["+avx2", "-avx2", "+avx"],
            )
        else {
            panic!("expected X86_64 features");
        };
        assert!(no_avx2_with_avx.avx && !no_avx2_with_avx.avx2);

        let wz_target::CpuFeatures::X86_64(no_xsave) =
            crate::rustc_compat::cpu_features_from_symbols(Arch::X86_64, ["+avx2", "-xsave"])
        else {
            panic!("expected X86_64 features");
        };
        assert!(!no_xsave.avx && !no_xsave.avx2 && no_xsave.sse42);

        let wz_target::CpuFeatures::X86_64(no_sse41) =
            crate::rustc_compat::cpu_features_from_symbols(Arch::X86_64, ["+avx2", "-sse4.1"])
        else {
            panic!("expected X86_64 features");
        };
        assert!(!no_sse41.sse41 && !no_sse41.sse42 && !no_sse41.avx && !no_sse41.avx2 && no_sse41.ssse3);

        // Negative-then-positive overrides must obey strict left-to-right semantics.
        for (seq, expect_avx2, expect_avx512f) in [
            (["-avx", "+avx2"].as_slice(), true, false),
            (["-sse4.1", "+avx2"].as_slice(), true, false),
            (["-xsave", "+avx"].as_slice(), false, false),
            (["-avx2", "+avx512f"].as_slice(), true, true),
        ] {
            let wz_target::CpuFeatures::X86_64(res) =
                crate::rustc_compat::cpu_features_from_symbols(Arch::X86_64, seq.iter().copied())
            else {
                panic!("expected X86_64 features");
            };
            assert!(res.avx && res.xsave_xgetbv && res.sse41 && res.sse42, "seq={seq:?}");
            assert_eq!(res.avx2, expect_avx2, "seq={seq:?}");
            assert_eq!(res.avx512f, expect_avx512f, "seq={seq:?}");
        }
    }

    #[test]
    fn aarch64_target_cpu_expansion_matches_stock_rustc() {
        assert!(expand_aarch64_target_cpu("generic").is_empty());

        let m1 = expand_aarch64_target_cpu("apple-m1");
        assert_eq!(m1.len(), 34);
        for req in [
            "aes", "crc", "dotprod", "fp16", "lse", "neon", "rcpc", "rcpc2", "rdm", "sha2",
            "sha3", "v8.1a", "v8.2a", "v8.3a", "v8.4a",
        ] {
            assert!(m1.contains(&req), "apple-m1 missing {req}");
        }
        assert!(!m1.contains(&"bf16") && !m1.contains(&"i8mm") && !m1.contains(&"sme"));
        assert_eq!(m1, expand_aarch64_target_cpu("apple-a14"));

        let m2 = expand_aarch64_target_cpu("apple-m2");
        assert_eq!(m2.len(), 40);
        for req in ["bf16", "bti", "ecv", "i8mm", "v8.5a", "v8.6a"] {
            assert!(m2.contains(&req), "apple-m2 missing {req}");
        }
        assert!(!m2.contains(&"sme"));
        assert_eq!(m2, expand_aarch64_target_cpu("apple-m3"));
        assert_eq!(m2, expand_aarch64_target_cpu("apple-a15"));
        assert_eq!(m2, expand_aarch64_target_cpu("apple-a16"));
        assert_eq!(m2, expand_aarch64_target_cpu("apple-a17"));

        let m4 = expand_aarch64_target_cpu("apple-m4");
        assert_eq!(m4.len(), 46);
        for req in ["sme", "sme2", "sme-f64f64", "sme-i16i64", "v8.7a", "wfxt"] {
            assert!(m4.contains(&req), "apple-m4 missing {req}");
        }

        let a7 = expand_aarch64_target_cpu("apple-a7");
        assert_eq!(a7, vec!["aes", "neon", "pmuv3", "sha2"]);

        let a72 = expand_aarch64_target_cpu("cortex-a72");
        assert_eq!(a72, vec!["aes", "crc", "neon", "pmuv3", "sha2"]);
        assert_eq!(a72, expand_aarch64_target_cpu("cortex-a53"));
        assert_eq!(a72, expand_aarch64_target_cpu("cortex-a57"));

        let a55 = expand_aarch64_target_cpu("cortex-a55");
        assert_eq!(a55.len(), 17);
        assert!(a55.contains(&"lse") && a55.contains(&"dotprod") && a55.contains(&"rcpc"));
        assert!(!a55.contains(&"ssbs"));

        let a76 = expand_aarch64_target_cpu("cortex-a76");
        assert_eq!(a76.len(), 18);
        assert!(a76.contains(&"ssbs") && !a76.contains(&"spe"));

        let n1 = expand_aarch64_target_cpu("neoverse-n1");
        assert_eq!(n1.len(), 19);
        assert!(n1.contains(&"spe") && n1.contains(&"ssbs") && n1.contains(&"lse"));

        let v1 = expand_aarch64_target_cpu("neoverse-v1");
        assert_eq!(v1.len(), 37);
        assert!(v1.contains(&"sve") && v1.contains(&"i8mm") && v1.contains(&"bf16"));

        let n2 = expand_aarch64_target_cpu("neoverse-n2");
        assert_eq!(n2.len(), 39);
        assert!(n2.contains(&"sve2") && n2.contains(&"v9a") && n2.contains(&"mte"));
        assert!(!n2.contains(&"aes") && !n2.contains(&"sha2"));

        #[cfg(target_arch = "aarch64")]
        {
            let native = expand_aarch64_target_cpu("native");
            assert!(native.contains(&"neon"));
            assert_eq!(
                native.contains(&"aes"),
                std::arch::is_aarch64_feature_detected!("aes")
            );
            assert_eq!(
                native.contains(&"sha2"),
                std::arch::is_aarch64_feature_detected!("sha2")
            );
            assert_eq!(
                native.contains(&"sha3"),
                std::arch::is_aarch64_feature_detected!("sha3")
            );
            assert_eq!(
                native.contains(&"lse"),
                std::arch::is_aarch64_feature_detected!("lse")
            );
            assert_eq!(
                native.contains(&"dotprod"),
                std::arch::is_aarch64_feature_detected!("dotprod")
            );
            #[cfg(target_os = "macos")]
            {
                // Every Apple Silicon Mac supports at least the full M1 (34-feature) set.
                for req in &m1 {
                    assert!(
                        native.contains(req),
                        "macOS native AArch64 missing M1 feature {req}"
                    );
                }
            }
        }
    }

    #[test]
    fn daemon_cache_lifecycle_preserves_entries_and_reloads_sibling_snapshots() {
        let dir = std::env::temp_dir().join(format!(
            "wz-mir-daemon-cache-life-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        // `publish_mono_cache` / `publish_mono_cache_force` must never lazily open an
        // unopened disk cache (e.g. on `-O0` worker crates or shutdown).
        {
            let mut guard = global_content_cache().write().unwrap();
            guard.dir = None;
            guard.cache = None;
        }
        let unopened_dir = dir.join("unopened");
        let prev_cache_env = std::env::var_os("WHIZZLER_CACHE_DIR");
        // SAFETY: serialized within the sole test mutating `global_content_cache`.
        unsafe {
            std::env::set_var("WHIZZLER_CACHE_DIR", &unopened_dir);
        }
        publish_mono_cache();
        publish_mono_cache_force();
        assert!(
            opened_content_cache().is_none(),
            "publish_mono_cache must not lazily open WHIZZLER_CACHE_DIR"
        );
        assert!(
            !unopened_dir.exists(),
            "publish_mono_cache must not create/touch an unopened cache dir"
        );
        // SAFETY: restore previous env var state.
        unsafe {
            match prev_cache_env {
                Some(v) => std::env::set_var("WHIZZLER_CACHE_DIR", v),
                None => std::env::remove_var("WHIZZLER_CACHE_DIR"),
            }
        }

        sync_content_cache_dir(Some(&dir));
        let cache = active_content_cache().expect("dir-backed cache must activate");
        let k1 = [0xAA; 32];
        assert!(cache.put(WFC6_NS_MONO_BODY, k1, b"first-body".to_vec()));
        publish_mono_cache();

        // Repeated enable_ram_body_cache calls must NOT wipe existing RAM/disk entries.
        enable_ram_body_cache(32 * 1024 * 1024);
        enable_ram_body_cache(64 * 1024 * 1024);
        assert_eq!(
            active_content_cache()
                .unwrap()
                .get(WFC6_NS_MONO_BODY, k1)
                .as_deref(),
            Some(&b"first-body"[..])
        );

        // Publish a second entry from a sibling worker handle.
        let sibling = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES)
            .expect("sibling open_dir");
        let k2 = [0xBB; 32];
        assert!(sibling.put(WFC6_NS_MONO_BODY, k2, b"sibling-body".to_vec()));
        sibling.publish_namespace(WFC6_NS_MONO_BODY).unwrap();

        // reset_daemon_state must NOT permanently clear the disk-backed cache, and must reload k2.
        reset_daemon_state();
        let after = active_content_cache().expect("disk cache must survive reset_daemon_state");
        assert_eq!(
            after.get(WFC6_NS_MONO_BODY, k1).as_deref(),
            Some(&b"first-body"[..])
        );
        assert_eq!(
            after.get(WFC6_NS_MONO_BODY, k2).as_deref(),
            Some(&b"sibling-body"[..])
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mono_cache_hook_is_bit_exact_for_win64_seh_funclets_const_pools_and_debug_offsets() {
        use wz_ir::{CallingConv, DataSection, ModuleBuilder, TypeId};

        let win_target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let build_seh_module = |fn_name: &str, ro_bytes: Vec<u8>, extra_dead_inst: bool| {
            let mut mb = ModuleBuilder::new(win_target);
            let ext_sig = wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C);
            let ext_may_throw = mb.declare_extern("may_throw", ext_sig.clone());
            let ext_cleanup = mb.declare_extern("do_cleanup", wz_ir::Signature::new(vec![], vec![], CallingConv::C));
            let ro = mb.add_data("msg", 8, DataSection::Rodata, ro_bytes);
            let fid = mb.declare_function(fn_name, vec![TypeId::I32], vec![TypeId::I32], CallingConv::Win64);
            {
                let mut fb = mb.build_function(fid);
                let _s0 = fb.create_slot(8, 8);
                let entry = fb.create_block();
                let normal = fb.create_block();
                let cleanup = fb.create_block();
                let dead = extra_dead_inst.then(|| fb.create_block());
                let x = fb.param(0);

                if let Some(dead_bb) = dead {
                    fb.switch_to_block(dead_bb);
                    let z = fb.const_int(TypeId::I32, 0);
                    fb.ret(&[z]);
                }

                fb.switch_to_block(entry);
                let _r = fb.invoke(ext_may_throw, &[], TypeId::I32, normal, cleanup, None, None);

                fb.switch_to_block(normal);
                let _p = fb.addr_of_data(ro);
                let c = fb.const_int(TypeId::I32, 7);
                let sum = fb.add(x, c);
                fb.ret(&[sum]);

                fb.switch_to_block(cleanup);
                let (_pad_inst, tok) = fb.cleanup_pad(None, &[]);
                let _ = fb.call(ext_cleanup, &[], TypeId::VOID, None, Some(tok));
                fb.cleanup_ret(tok, None);
                fb.finish();
            }
            (mb.finish(), fid)
        };

        let (mod_a, _fa) = build_seh_module("crate_a_seh_fn", b"short".to_vec(), false);
        let (mod_b, _fb) = build_seh_module("crate_b_seh_fn", b"much-longer-rodata-msg".to_vec(), true);

        let cache = ContentCache::in_memory(4 * 1024 * 1024);
        let info = MonoEmitInfo {
            build_id: [0x42; 32],
            cpu_tune: "generic".to_owned(),
            reloc_model: "pic".to_owned(),
            unwind_model: "win64_seh".to_owned(),
        };
        let hook = WzMonoBodyHook {
            cache: &cache,
            info: &info,
            target: win_target,
            opt_level: OptLevel::None,
            min_insts: 0,
            arm64_nounwind_by_fid: None,
            local_hits: AtomicU64::new(0),
            local_misses: AtomicU64::new(0),
            local_stores: AtomicU64::new(0),
            local_skips: AtomicU64::new(0),
        };
        let compile_mod = |m: &IrModule, use_hook: bool| {
            let func_syms: Vec<wz_x86_64::SymRef> = (0..m.func_index.len())
                .map(|i| wz_x86_64::SymRef(1 + i as u32))
                .collect();
            let data_syms: Vec<wz_x86_64::SymRef> = (0..m.data_objects.len())
                .map(|i| wz_x86_64::SymRef(100 + i as u32))
                .collect();
            let extern_data = vec![false; m.data_objects.len()];
            let ctx = wz_x86_64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &extern_data,
                first_free_sym: 200,
                pic: true,
                emit_debug: true,
                verify_regalloc: true,
                patchable_min_prefix: 5,
            };
            wz_x86_64::compile_module_with_mono_cache(
                m,
                &ctx,
                use_hook.then_some(&hook as &dyn wz_x86_64::MonoBodyHook),
            )
            .unwrap()
        };

        let fresh_b = compile_mod(&mod_b, false);
        let compiled_a = compile_mod(&mod_a, true);
        assert_eq!(hook.local_misses.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(hook.local_stores.load(AtomicOrdering::Relaxed), 1);
        assert!(!compiled_a.funclets.is_empty());

        let cached_b = compile_mod(&mod_b, true);
        assert_eq!(hook.local_hits.load(AtomicOrdering::Relaxed), 1);

        // Bit-for-bit parity between fresh compile and cached hit for Crate B (including
        // SEH parent, outlined funclet, Win64Unwind, MsvcSehFuncInfo, and debug inst_offsets).
        assert_eq!(cached_b.functions.len(), fresh_b.functions.len());
        let cf_c = &cached_b.functions[0];
        let cf_f = &fresh_b.functions[0];
        assert_eq!(cf_c.bytes, cf_f.bytes);
        assert_eq!(cf_c.align, cf_f.align);
        assert_eq!(cf_c.relocs, cf_f.relocs);
        assert_eq!(cf_c.unwind, cf_f.unwind);
        assert!(!cf_c.inst_offsets.is_empty());
        assert_eq!(cf_c.inst_offsets, cf_f.inst_offsets);

        assert_eq!(cached_b.funclets.len(), fresh_b.funclets.len());
        for (fl_c, fl_f) in cached_b.funclets.iter().zip(&fresh_b.funclets) {
            assert_eq!(fl_c.name, fl_f.name, "funclet name must rebind to Crate B");
            assert!(fl_c.name.contains("crate_b_seh_fn"));
            assert_eq!(fl_c.bytes, fl_f.bytes);
            assert_eq!(fl_c.relocs, fl_f.relocs);
            assert_eq!(fl_c.align, fl_f.align);
            assert_eq!(fl_c.unwind, fl_f.unwind);
        }
        assert!(
            cached_b
                .helper_externs
                .iter()
                .any(|h| h.name == "__CxxFrameHandler3"),
            "helper_externs must retain __CxxFrameHandler3 on cache hit"
        );

        // Verify SIMD/FP constant-pool function caches identically with align >= 16 (32 for V256).
        let mut mb_fp = ModuleBuilder::new(win_target);
        let fp_fn = mb_fp.declare_function(
            "fp_const_pool",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb_fp.build_function(fp_fn);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let k = fb.const_f64(3.141592653589793);
            let y = fb.binop(wz_ir::Opcode::FAdd, wz_ir::InstFlags::NONE, x, k);
            fb.ret(&[y]);
            fb.finish();
        }
        let mod_fp = mb_fp.finish();
        let fp_fresh = compile_mod(&mod_fp, true);
        let fp_cached = compile_mod(&mod_fp, true);
        assert_eq!(fp_fresh.functions[0].bytes, fp_cached.functions[0].bytes);
        assert_eq!(fp_fresh.functions[0].align, fp_cached.functions[0].align);
        assert!(fp_cached.functions[0].align >= 16);
    }

    #[test]
    fn mono_cache_prevents_recursive_and_runtime_helper_aliasing_collisions() {
        use wz_ir::{CallingConv, ModuleBuilder, Opcode, InstFlags, Signature, TypeId};

        let win_target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let cache = ContentCache::in_memory(4 * 1024 * 1024);
        let info = MonoEmitInfo {
            build_id: [0x55; 32],
            cpu_tune: "generic".to_owned(),
            reloc_model: "pic".to_owned(),
            unwind_model: "win64_seh".to_owned(),
        };
        let hook = WzMonoBodyHook {
            cache: &cache,
            info: &info,
            target: win_target,
            opt_level: OptLevel::None,
            min_insts: 0,
            arm64_nounwind_by_fid: None,
            local_hits: AtomicU64::new(0),
            local_misses: AtomicU64::new(0),
            local_stores: AtomicU64::new(0),
            local_skips: AtomicU64::new(0),
        };
        let compile_mod = |m: &IrModule| {
            let func_syms: Vec<wz_x86_64::SymRef> = (0..m.func_index.len())
                .map(|i| wz_x86_64::SymRef(1 + i as u32))
                .collect();
            let data_syms: Vec<wz_x86_64::SymRef> = (0..m.data_objects.len())
                .map(|i| wz_x86_64::SymRef(100 + i as u32))
                .collect();
            let extern_data = vec![false; m.data_objects.len()];
            let ctx = wz_x86_64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &extern_data,
                first_free_sym: 200,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            };
            let out = wz_x86_64::compile_module_with_mono_cache(
                m,
                &ctx,
                Some(&hook as &dyn wz_x86_64::MonoBodyHook),
            )
            .unwrap();
            (func_syms, out)
        };

        // 1. Recursive `foo -> foo` must NOT collide with non-recursive `bar -> helper`.
        let i64_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let mut mb_rec = ModuleBuilder::new(win_target);
        let foo = mb_rec.declare_function_sig("foo_rec", i64_sig.clone());
        {
            let mut fb = mb_rec.build_function(foo);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let r = fb.call(foo, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mod_rec = mb_rec.finish();
        let (_rec_syms, _rec_out) = compile_mod(&mod_rec);

        let mut mb_nonrec = ModuleBuilder::new(win_target);
        let helper = mb_nonrec.declare_function_sig("helper_fn", i64_sig.clone());
        {
            let mut fb = mb_nonrec.build_function(helper);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let bar = mb_nonrec.declare_function_sig("bar_nonrec", i64_sig);
        {
            let mut fb = mb_nonrec.build_function(bar);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let r = fb.call(helper, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mod_nonrec = mb_nonrec.finish();
        let (nonrec_syms, nonrec_out) = compile_mod(&mod_nonrec);
        let bar_cf = nonrec_out
            .functions
            .iter()
            .find(|f| f.func == bar)
            .expect("bar compiled");
        let helper_sym = ObjSymbolId(nonrec_syms[helper.index()].0);
        let bar_sym = ObjSymbolId(nonrec_syms[bar.index()].0);
        assert!(
            bar_cf.relocs.iter().any(|r| r.symbol == helper_sym),
            "bar must call helper_sym, relocs={:?}",
            bar_cf.relocs
        );
        assert!(
            bar_cf.relocs.iter().all(|r| r.symbol != bar_sym),
            "bar must never recurse onto itself"
        );

        // 2. Module declaring `floor` (a RUNTIME_HELPER) + emitting Opcode::FFloor must NOT
        //    poison a distinct module declaring `sin` + emitting Opcode::FFloor.
        let build_math_mod = |ext_name: &str| {
            let f64_sig = Signature::new(vec![TypeId::F64], vec![TypeId::F64], CallingConv::Win64);
            let mut mb = ModuleBuilder::new(win_target);
            let ext_fn = mb.declare_extern(ext_name, f64_sig.clone());
            let caller = mb.declare_function_sig("caller_math", f64_sig);
            {
                let mut fb = mb.build_function(caller);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let x = fb.param(0);
                let y = fb.call(ext_fn, &[x], TypeId::F64, None, None).unwrap();
                let z = fb.unop(Opcode::FFloor, InstFlags::NONE, y);
                fb.ret(&[z]);
                fb.finish();
            }
            (mb.finish(), ext_fn)
        };
        let (mod_floor, _ext_floor) = build_math_mod("floor");
        let stores_before_floor = hook.local_stores.load(AtomicOrdering::Relaxed);
        let (_fl_syms, _fl_out) = compile_mod(&mod_floor);
        assert_eq!(
            hook.local_stores.load(AtomicOrdering::Relaxed),
            stores_before_floor,
            "module aliasing RUNTIME_HELPER `floor` must skip mono_cache store"
        );

        let (mod_sin, ext_sin) = build_math_mod("sin");
        let (sin_syms, sin_out) = compile_mod(&mod_sin);
        let sin_sym = ObjSymbolId(sin_syms[ext_sin.index()].0);
        let floor_helper_sym = sin_out
            .helper_externs
            .iter()
            .find(|h| h.name == "floor")
            .map(|h| ObjSymbolId(h.sym.0))
            .expect("floor runtime helper extern");
        assert_ne!(sin_sym, floor_helper_sym);
        let reloc_syms: Vec<ObjSymbolId> = sin_out.functions[0].relocs.iter().map(|r| r.symbol).collect();
        assert!(reloc_syms.contains(&sin_sym), "must retain call to sin: {reloc_syms:?}");
        assert!(
            reloc_syms.contains(&floor_helper_sym),
            "must retain implicit FFloor helper reloc: {reloc_syms:?}"
        );
    }

    #[test]
    fn build_line_entries_zero_copy_and_fallback_match_semantics() {
        use crate::debuginfo::{DebugInstLoc, DebugSourceLoc};
        use crate::repr::WzDebugScope;
        use wz_ir::{FuncId, InstId};

        let mut dbg = DebugUnitInfo::default();
        let f0_id = dbg.intern_file("src/lib.rs");
        let loc_a = dbg.add_loc(DebugSourceLoc {
            file_id: f0_id,
            line: 10,
            col: 1,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        let loc_b = dbg.add_loc(DebugSourceLoc {
            file_id: f0_id,
            line: 20,
            col: 5,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        let loc_c = dbg.add_loc(DebugSourceLoc {
            file_id: f0_id,
            line: 30,
            col: 2,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });

        let fn0 = FuncId::from_usize(0);
        let fn1 = FuncId::from_usize(1);

        // Normal grouped + sorted emission order (including duplicate InstId where last wins).
        dbg.inst_locs.push(DebugInstLoc { func: fn0, inst: InstId::from_usize(0), loc: loc_a });
        dbg.inst_locs.push(DebugInstLoc { func: fn0, inst: InstId::from_usize(1), loc: loc_a });
        dbg.inst_locs.push(DebugInstLoc { func: fn0, inst: InstId::from_usize(1), loc: loc_b });
        dbg.inst_locs.push(DebugInstLoc { func: fn1, inst: InstId::from_usize(0), loc: loc_c });

        let index = ModuleInstLocIndex::build(&dbg, 2);
        assert!(matches!(index.entries, std::borrow::Cow::Borrowed(_)));
        let mut file_id_map = FxHashMap::default();
        file_id_map.insert(f0_id, 0);

        // Two anchors at offset 4 -> later anchor wins; consecutive identical (file, line, col) deduped;
        // out-of-range offset 99 skipped.
        let entries = build_line_entries_for_func(
            &dbg,
            &index,
            &file_id_map,
            fn0,
            16,
            &[(0, 0), (0, 4), (1, 4), (1, 8), (0, 99)],
        );
        assert_eq!(entries.len(), 2);
        assert_eq!((entries[0].code_offset, entries[0].line), (0, 10));
        assert_eq!((entries[1].code_offset, entries[1].line), (4, 20));

        // Interleaved / unsorted fallback produces identical results.
        dbg.inst_locs.push(DebugInstLoc { func: fn0, inst: InstId::from_usize(5), loc: loc_c });
        let fallback_index = ModuleInstLocIndex::build(&dbg, 2);
        assert!(matches!(fallback_index.entries, std::borrow::Cow::Owned(_)));
        let entries2 = build_line_entries_for_func(
            &dbg,
            &fallback_index,
            &file_id_map,
            fn0,
            16,
            &[(5, 12), (0, 0), (1, 4)],
        );
        assert_eq!(entries2.len(), 3);
        assert_eq!((entries2[0].code_offset, entries2[0].line), (0, 10));
        assert_eq!((entries2[1].code_offset, entries2[1].line), (4, 20));
        assert_eq!((entries2[2].code_offset, entries2[2].line), (12, 30));

        // Dense per-function indexed fast path matches sorted and unsorted offset semantics.
        let mut dense_dbg = DebugUnitInfo::default();
        let df0 = dense_dbg.intern_file("src/lib.rs");
        let dl_a = dense_dbg.add_loc(DebugSourceLoc {
            file_id: df0,
            line: 10,
            col: 1,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        let dl_b = dense_dbg.add_loc(DebugSourceLoc {
            file_id: df0,
            line: 20,
            col: 5,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        dense_dbg.record_inst_loc_indexed(fn0, InstId::from_usize(0), dl_a);
        dense_dbg.record_inst_loc_indexed(fn0, InstId::from_usize(1), dl_a);
        dense_dbg.record_inst_loc_indexed(fn0, InstId::from_usize(3), dl_b);
        let empty_index = ModuleInstLocIndex::build(&dense_dbg, 2);
        let dense_sorted = build_line_entries_for_func(
            &dense_dbg,
            &empty_index,
            &file_id_map,
            fn0,
            16,
            &[(0, 0), (1, 4), (2, 8), (3, 12)],
        );
        // Inst 2 has no recorded loc (gap), inst 1 duplicates dl_a -> only (0, 10) and (12, 20).
        assert_eq!(dense_sorted.len(), 2);
        assert_eq!((dense_sorted[0].code_offset, dense_sorted[0].line), (0, 10));
        assert_eq!((dense_sorted[1].code_offset, dense_sorted[1].line), (12, 20));

        // Out-of-order offsets must retain both surrounding occurrences of dl_a around dl_b.
        let dense_unsorted = build_line_entries_for_func(
            &dense_dbg,
            &empty_index,
            &file_id_map,
            fn0,
            16,
            &[(0, 0), (1, 12), (3, 4)],
        );
        assert_eq!(dense_unsorted.len(), 3);
        assert_eq!((dense_unsorted[0].code_offset, dense_unsorted[0].line), (0, 10));
        assert_eq!((dense_unsorted[1].code_offset, dense_unsorted[1].line), (4, 20));
        assert_eq!((dense_unsorted[2].code_offset, dense_unsorted[2].line), (12, 10));
    }

    #[test]
    fn mono_cache_skips_tiny_o0_functions_below_min_insts() {
        use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId};

        let win_target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let mut mb = ModuleBuilder::new(win_target);
        let tiny = mb.declare_function_sig("tiny_getter", sig);
        {
            let mut fb = mb.build_function(tiny);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let m = mb.finish();
        let cache = ContentCache::in_memory(1024 * 1024);
        let info = MonoEmitInfo {
            build_id: [0x77; 32],
            cpu_tune: "generic".to_owned(),
            reloc_model: "pic".to_owned(),
            unwind_model: "win64_seh".to_owned(),
        };
        let hook = WzMonoBodyHook {
            cache: &cache,
            info: &info,
            target: win_target,
            opt_level: OptLevel::None,
            min_insts: MONO_CACHE_O0_MIN_INSTS,
            arm64_nounwind_by_fid: None,
            local_hits: AtomicU64::new(0),
            local_misses: AtomicU64::new(0),
            local_stores: AtomicU64::new(0),
            local_skips: AtomicU64::new(0),
        };
        let func_syms: Vec<wz_x86_64::SymRef> = (0..m.func_index.len())
            .map(|i| wz_x86_64::SymRef(1 + i as u32))
            .collect();
        let data_syms: Vec<wz_x86_64::SymRef> = Vec::new();
        let extern_data: Vec<bool> = Vec::new();
        let ctx = wz_x86_64::ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &extern_data,
            first_free_sym: 100,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let _ = wz_x86_64::compile_module_with_mono_cache(
            &m,
            &ctx,
            Some(&hook as &dyn wz_x86_64::MonoBodyHook),
        )
        .unwrap();
        assert_eq!(hook.local_skips.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(hook.local_misses.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(hook.local_stores.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(mono_cache_min_insts(OptLevel::Default), 0);
    }

    #[test]
    fn mono_cache_hook_is_bit_exact_for_arm64_o0_const_pools_calls_and_debug_offsets() {
        use wz_ir::{CallingConv, DataSection, ModuleBuilder, Opcode, Signature, TypeId};

        let arm_target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_arm64_module = |fn_name: &str, ro_bytes: Vec<u8>, extra_dead_bb: bool| {
            let mut mb = ModuleBuilder::new(arm_target);
            let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
            let ext_callee = mb.declare_extern("ext_callee", ext_sig);
            let ro = mb.add_data("msg", 8, DataSection::Rodata, ro_bytes);
            let fid = mb.declare_function(
                fn_name,
                vec![TypeId::I64, TypeId::F64],
                vec![TypeId::F64],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                let dead = extra_dead_bb.then(|| fb.create_block());
                let x = fb.param(0);
                let f = fb.param(1);

                if let Some(dead_bb) = dead {
                    fb.switch_to_block(dead_bb);
                    let z = fb.const_f64(0.0);
                    fb.ret(&[z]);
                }

                fb.switch_to_block(entry);
                let _p = fb.addr_of_data(ro);
                let r = fb.call(ext_callee, &[x], TypeId::I64, None, None).unwrap();
                let rf = fb.cast(Opcode::SIToFP, r, TypeId::F64);
                let k = fb.const_f64(3.141592653589793);
                let sum = fb.binop(Opcode::FAdd, wz_ir::InstFlags::NONE, f, k);
                let out = fb.binop(Opcode::FAdd, wz_ir::InstFlags::NONE, sum, rf);
                fb.ret(&[out]);
                fb.finish();
            }
            mb.finish()
        };

        let mod_a = build_arm64_module("crate_a_arm64_fn", b"short".to_vec(), false);
        let mod_b = build_arm64_module("crate_b_arm64_fn", b"much-longer-rodata-msg".to_vec(), true);

        let cache = ContentCache::in_memory(4 * 1024 * 1024);
        let info = MonoEmitInfo {
            build_id: [0x64; 32],
            cpu_tune: "apple-m1".to_owned(),
            reloc_model: "pic".to_owned(),
            unwind_model: "macho_compact".to_owned(),
        };
        let hook = WzMonoBodyHook {
            cache: &cache,
            info: &info,
            target: arm_target,
            opt_level: OptLevel::None,
            min_insts: 0,
            arm64_nounwind_by_fid: None,
            local_hits: AtomicU64::new(0),
            local_misses: AtomicU64::new(0),
            local_stores: AtomicU64::new(0),
            local_skips: AtomicU64::new(0),
        };
        let compile_mod = |m: &IrModule, use_hook: bool| {
            let func_syms: Vec<wz_arm64::enc::SymRef> = (0..m.func_index.len())
                .map(|i| wz_arm64::enc::SymRef(1 + i as u32))
                .collect();
            let data_syms: Vec<wz_arm64::enc::SymRef> = (0..m.data_objects.len())
                .map(|i| wz_arm64::enc::SymRef(100 + i as u32))
                .collect();
            let extern_data = vec![false; m.data_objects.len()];
            let ctx = wz_arm64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &extern_data,
                first_free_sym: 200,
                pic: true,
                emit_debug: true,
                verify_regalloc: true,
                force_dwarf_unwind: false,
                patchable_min_prefix: 4,
                outline_size_opt: false,
            };
            wz_arm64::compile_module_with_opt_mono_cache_and_threads(
                m,
                &ctx,
                OptLevel::None,
                use_hook.then_some(&hook as &dyn wz_arm64::MonoBodyHook),
                1,
            )
            .unwrap()
        };

        let fresh_b = compile_mod(&mod_b, false);
        let _compiled_a = compile_mod(&mod_a, true);
        assert_eq!(hook.local_misses.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(hook.local_stores.load(AtomicOrdering::Relaxed), 1);

        let cached_b = compile_mod(&mod_b, true);
        assert_eq!(hook.local_hits.load(AtomicOrdering::Relaxed), 1);

        assert_eq!(cached_b.functions.len(), fresh_b.functions.len());
        let cf_c = &cached_b.functions[0];
        let cf_f = &fresh_b.functions[0];
        assert_eq!(cf_c.bytes, cf_f.bytes);
        assert_eq!(cf_c.align, cf_f.align);
        assert_eq!(cf_c.relocs, cf_f.relocs);
        assert_eq!(cf_c.unwind, cf_f.unwind);
        assert!(!cf_c.inst_offsets.is_empty());
        assert_eq!(cf_c.inst_offsets, cf_f.inst_offsets);
    }

    #[test]
    fn select_reachable_rlib_members_prunes_dead_and_follows_transitive_edges() {
        let local = WzSymbolSummary {
            defined_funcs: vec!["main".to_owned()],
            def_refs: vec![("main".to_owned(), vec!["live_a".to_owned()])],
            ..WzSymbolSummary::default()
        };
        let rlib_live_a = WzSymbolSummary {
            defined_funcs: vec!["live_a".to_owned()],
            def_local_refs: vec![("live_a".to_owned(), vec![0])],
            local_nodes: vec![(vec!["live_b".to_owned()], Vec::new())],
            ..WzSymbolSummary::default()
        };
        let rlib_live_b = WzSymbolSummary {
            defined_funcs: vec!["live_b".to_owned()],
            ..WzSymbolSummary::default()
        };
        let rlib_dead = WzSymbolSummary {
            defined_funcs: vec!["unused_fn".to_owned()],
            def_local_refs: vec![("unused_fn".to_owned(), vec![0])],
            local_nodes: vec![(vec!["dead_dep".to_owned()], Vec::new())],
            ..WzSymbolSummary::default()
        };
        let rlib_dead_dep = WzSymbolSummary {
            defined_funcs: vec!["dead_dep".to_owned()],
            ..WzSymbolSummary::default()
        };
        let rlib_asm_root = WzSymbolSummary {
            defined_funcs: vec!["asm_helper".to_owned()],
            has_global_asm: true,
            ..WzSymbolSummary::default()
        };
        let rlib_sec_root = WzSymbolSummary {
            defined_funcs: vec!["ctor_fn".to_owned()],
            root_link_section_syms: vec!["ctor_fn".to_owned()],
            def_refs: vec![("ctor_fn".to_owned(), vec!["ctor_dep".to_owned()])],
            ..WzSymbolSummary::default()
        };
        let rlib_ctor_dep = WzSymbolSummary {
            defined_funcs: vec!["ctor_dep".to_owned()],
            ..WzSymbolSummary::default()
        };

        let mut roots = HashSet::new();
        roots.insert("_main".to_owned());
        crate::lto::expand_root_name_variants(&mut roots);

        let pending = vec![
            rlib_live_a,
            rlib_live_b,
            rlib_dead,
            rlib_dead_dep,
            rlib_asm_root,
            rlib_sec_root,
            rlib_ctor_dep,
        ];
        let pending_refs: Vec<&WzSymbolSummary> = pending.iter().collect();
        let live = select_reachable_rlib_members(&[local], &pending_refs, &roots);
        assert_eq!(live, vec![true, true, false, false, true, true, true]);
        assert!(select_reachable_rlib_members(&[], &[], &roots).is_empty());
    }

    #[test]
    fn lto_partition_object_cache_key_is_deterministic() {
        use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId};

        let target = host_target();
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let f = mb.declare_function_sig("part_fn", sig);
        {
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            fb.ret(&[p]);
            fb.finish();
        }
        let ir = mb.finish();

        let mod_a = WzModule::from_ir("crate.wz_lto_p0".to_owned(), ir.clone());
        let mod_b = WzModule::from_ir("crate.wz_lto_p7".to_owned(), ir);
        let mut mod_c = mod_a.clone();
        mod_c.used_symbols.push("part_fn".to_owned());

        let bid = [0x42; 32];
        let s = settings();
        let opts = EmitOptions::default();
        let emitter = WzIrObjectEmitter;

        let ka = object_cache_key_with_kind(
            &bid,
            &s,
            &target,
            &emitter,
            &opts,
            &mod_a,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        let kb = object_cache_key_with_kind(
            &bid,
            &s,
            &target,
            &emitter,
            &opts,
            &mod_b,
            ObjectArtifactKind::NativeOnly,
            None,
        );
        let kc = object_cache_key_with_kind(
            &bid,
            &s,
            &target,
            &emitter,
            &opts,
            &mod_c,
            ObjectArtifactKind::NativeOnly,
            None,
        );

        assert_eq!(ka, kb, "partition name must not perturb object cache key");
        assert_ne!(ka, kc, "metadata change must invalidate object cache key");
    }

    #[test]
    fn demote_available_externally_preserves_rodata_until_emit_and_clears_bytes() {
        use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId};

        let target = host_target();
        let sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::C);
        let mut mb = ModuleBuilder::new(target);

        let escape_bytes: Vec<u8> = (0u8..=255).collect();
        let esc_did = mb.add_data("ESCAPE", 16, IrDataSection::Rodata, escape_bytes.clone());
        mb.module_mut().data_objects[esc_did.index()].linkage = IrLinkage::AvailableExternally;

        let thin_clone_fid = mb.declare_function_sig(
            format!("{}0_1_0", crate::lto::THIN_CLONED_FN_PREFIX),
            sig.clone(),
        );
        mb.module_mut()
            .defined_func_mut(thin_clone_fid)
            .unwrap()
            .meta
            .linkage = IrLinkage::Internal;
        {
            let mut fb = mb.build_function(thin_clone_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c]);
            fb.finish();
        }

        let avail_fid = mb.declare_function_sig("avail_fn", sig.clone());
        mb.module_mut()
            .defined_func_mut(avail_fid)
            .unwrap()
            .meta
            .linkage = IrLinkage::AvailableExternally;
        {
            let mut fb = mb.build_function(avail_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(thin_clone_fid, &[], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let entry_fid = mb.declare_function_sig("entry", sig);
        {
            let mut fb = mb.build_function(entry_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(esc_did);
            let b = fb.load(p, TypeId::I8, 1);
            let ext = fb.cast(Opcode::ZExt, b, TypeId::I64);
            fb.ret(&[ext]);
            fb.finish();
        }
        mb.add_alias(
            "avail_alias",
            entry_fid,
            IrLinkage::AvailableExternally,
            IrVisibility::Default,
        );

        let mut ir = mb.finish();
        verify_module(&ir).expect("initial module must verify");

        // 1. Mid-LTO demotion drops AvailableExternally funcs/aliases + unreachable thin clones
        //    while retaining AvailableExternally `.rodata` bytes for late passes.
        demote_available_externally_funcs_in_place(&mut ir);
        verify_module(&ir).expect("post-func-demote module must verify");
        assert!(ir.functions.iter().all(|f| f.name != "avail_fn"));
        assert!(
            !ir.functions
                .iter()
                .any(|f| f.name.starts_with(crate::lto::THIN_CLONED_FN_PREFIX))
        );
        assert!(ir.aliases.is_empty());
        assert_eq!(
            ir.data_objects[esc_did.index()].linkage,
            IrLinkage::AvailableExternally
        );
        assert_eq!(ir.data_objects[esc_did.index()].bytes, escape_bytes);

        // 2. Non-mutating `demote_available_externally` detects `has_avail_data` and clears bytes
        //    only in the returned owned clone.
        let demoted_cow = demote_available_externally(&ir);
        assert!(matches!(demoted_cow, std::borrow::Cow::Owned(_)));
        assert!(demoted_cow.data_objects[esc_did.index()].bytes.is_empty());
        assert!(demoted_cow.data_objects[esc_did.index()].relocs.is_empty());
        assert_eq!(
            demoted_cow.data_objects[esc_did.index()].linkage,
            IrLinkage::External
        );
        assert_eq!(ir.data_objects[esc_did.index()].bytes.len(), 256);

        // 3. Pre-emission `demote_available_externally_in_place` clears bytes and emits ESCAPE
        //    strictly as an undefined external symbol (zero duplicate `.rodata`).
        demote_available_externally_in_place(&mut ir);
        verify_module(&ir).expect("post-full-demote module must verify");
        assert!(ir.data_objects[esc_did.index()].bytes.is_empty());
        assert!(ir.data_objects[esc_did.index()].relocs.is_empty());
        assert_eq!(
            ir.data_objects[esc_did.index()].linkage,
            IrLinkage::External
        );
        assert!(matches!(
            demote_available_externally(&ir),
            std::borrow::Cow::Borrowed(_)
        ));

        let mut ext_data = FxHashSet::default();
        ext_data.insert(esc_did);
        let obj = WzIrObjectEmitter::build_object_module_with_externs(
            &ir,
            &ext_data,
            &target,
            &EmitOptions::default(),
        )
        .expect("object build with demoted ESCAPE must succeed");
        assert!(obj.data.iter().all(|d| d.symbol.name != "ESCAPE"));
        assert!(obj.extern_symbols.iter().any(|s| s.name == "ESCAPE"));

        // 4. `WzModuleMeta::take_from_module` moves side tables out without cloning.
        let mut wz_mod = WzModule::from_ir("meta_take_test".to_owned(), ir);
        wz_mod.extern_data.insert(esc_did);
        wz_mod.used_symbols.push("entry".to_owned());
        let taken = WzModuleMeta::take_from_module(&mut wz_mod);
        assert!(wz_mod.extern_data.is_empty());
        assert!(wz_mod.used_symbols.is_empty());
        assert!(taken.extern_data.contains(&esc_did));
        assert_eq!(taken.used_symbols, vec!["entry".to_owned()]);
        taken.apply_to(&mut wz_mod);
        assert!(wz_mod.extern_data.contains(&esc_did));
        assert_eq!(wz_mod.used_symbols, vec!["entry".to_owned()]);
    }

    #[test]
    fn emit_options_disables_fold_rodata_at_o0_and_keeps_icf_opt_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let tm = WzTargetMachine {
            target,
            opt_level: OptLevel::None,
            pic: true,
            emit_debug: true,
            strip_local_symbols: false,
            is_lto: false,
            codegen_units: 16,
            remaining_cgus: Arc::new(AtomicUsize::new(16)),
            lto_mode: None,
            lazy_rlib: false,
            embed_wzir: false,
            defer_local_codegen: false,
            patchable_o0: true,
            optimizer: Arc::new(NoopOptimizer),
            emitter: Arc::new(WzIrObjectEmitter),
            settings: settings(),
        };
        let o0 = tm.emit_options(OptLevel::None);
        assert!(!o0.object_options.fold_rodata);
        assert!(!o0.object_options.fold_relro);
        assert!(!o0.object_options.fold_identical);
        let o2 = tm.emit_options(OptLevel::Default);
        assert!(o2.object_options.fold_rodata);
        assert!(o2.object_options.fold_relro);
        assert!(o2.object_options.fold_identical);
    }

    #[test]
    fn should_emit_o0_patchable_skips_registry_and_git_deps_only() {
        let reg = Path::new("/Users/dev/.cargo/registry/src/index.crates.io-123/serde/src/lib.rs");
        let reg_win =
            Path::new("C:\\Users\\dev\\.cargo\\registry\\src\\index\\syn\\src\\lib.rs");
        let git = Path::new("/Users/dev/.cargo/git/checkouts/foo-abc/deadbeef/src/lib.rs");
        let ws_lib = Path::new("/Users/dev/my_workspace/crates/gear/src/lib.rs");
        let path_dep = Path::new("/tmp/local_dep/src/lib.rs");

        assert!(is_external_cargo_dep_path(reg));
        assert!(is_external_cargo_dep_path(reg_win));
        assert!(is_external_cargo_dep_path(git));
        assert!(!is_external_cargo_dep_path(ws_lib));
        assert!(!is_external_cargo_dep_path(path_dep));

        assert!(!should_emit_o0_patchable_for(Some(reg), false, false));
        assert!(!should_emit_o0_patchable_for(Some(reg_win), false, false));
        assert!(!should_emit_o0_patchable_for(Some(git), false, false));
        // Executables and explicit hotpatch env vars remain patchable even under registry paths.
        assert!(should_emit_o0_patchable_for(Some(reg), true, false));
        assert!(should_emit_o0_patchable_for(Some(reg), false, true));
        // Workspace libs, path deps, and unknown inputs stay patchable without CARGO_PRIMARY_PACKAGE.
        assert!(should_emit_o0_patchable_for(Some(ws_lib), false, false));
        assert!(should_emit_o0_patchable_for(Some(path_dep), false, false));
        assert!(should_emit_o0_patchable_for(None, false, false));
    }

    #[test]
    fn build_object_module_emits_rodata_cstring_only_for_safe_nul_terminated_anon_strings() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut ir = IrModule::new(target);

        let add = |ir: &mut IrModule,
                   name: &str,
                   align: u32,
                   bytes: &[u8],
                   linkage: IrLinkage,
                   writable: bool|
         -> DataId {
            let did = ir.add_data_object(name, align, IrDataSection::Rodata, bytes.to_vec());
            let obj = &mut ir.data_objects[did.index()];
            obj.linkage = linkage;
            obj.writable = writable;
            did
        };

        let _ok_str = add(&mut ir, "__wz_str_ok", 1, b"hello\0", IrLinkage::Internal, false);
        let _ok_empty_cstr = add(&mut ir, "__wz_str_empty", 1, b"\0", IrLinkage::Internal, false);
        let _embedded_nul = add(
            &mut ir,
            "__wz_str_embedded",
            1,
            b"hi\0there\0",
            IrLinkage::Internal,
            false,
        );
        let _no_nul = add(&mut ir, "__wz_str_nonul", 1, b"hello", IrLinkage::Internal, false);
        let _empty_bytes = add(&mut ir, "__wz_str_zero_len", 1, b"", IrLinkage::Internal, false);
        let _align_4 = add(&mut ir, "__wz_str_align4", 4, b"hello\0", IrLinkage::Internal, false);
        let _writable = add(&mut ir, "__wz_str_writable", 1, b"hello\0", IrLinkage::Internal, true);
        let _ext_user = add(&mut ir, "USER_STATIC", 1, b"hello\0", IrLinkage::External, false);
        let _local_user = add(&mut ir, "my_static", 1, b"hello\0", IrLinkage::Internal, false);
        let _ext_wz = add(&mut ir, "__wz_str_ext", 1, b"hello\0", IrLinkage::External, false);
        let sec_did = add(&mut ir, "__wz_str_sec", 1, b"hello\0", IrLinkage::Internal, false);
        let _used_did = add(&mut ir, "__wz_str_used", 1, b"hello\0", IrLinkage::Internal, false);
        let subslice_did = add(
            &mut ir,
            "__wz_str_subslice",
            1,
            b"hello world\0",
            IrLinkage::Internal,
            false,
        );
        let ptr_range_end_did = add(
            &mut ir,
            "__wz_str_end_addend",
            1,
            b"hello\0",
            IrLinkage::Internal,
            false,
        );
        let neg_addend_did = add(
            &mut ir,
            "__wz_str_neg_addend",
            1,
            b"hello\0",
            IrLinkage::Internal,
            false,
        );
        let zero_addend_did = add(
            &mut ir,
            "__wz_str_zero_addend",
            1,
            b"hello\0",
            IrLinkage::Internal,
            false,
        );
        let aliased_target_did = add(
            &mut ir,
            "__wz_str_alias_target",
            1,
            b"hello\0",
            IrLinkage::Internal,
            false,
        );
        let alias_did = add(
            &mut ir,
            "PUBLIC_ALIAS",
            1,
            b"",
            IrLinkage::External,
            false,
        );
        let ptr_holder = add(
            &mut ir,
            "__wz_ptr_holder",
            8,
            &[0u8; 32],
            IrLinkage::Internal,
            false,
        );
        ir.data_objects[ptr_holder.index()].relocs.extend([
            wz_ir::DataReloc {
                offset: 0,
                target: GlobalRef::Data(subslice_did),
                addend: 6,
                kind: IrDataRelocKind::AbsPtr,
            },
            wz_ir::DataReloc {
                offset: 8,
                target: GlobalRef::Data(ptr_range_end_did),
                addend: 6,
                kind: IrDataRelocKind::AbsPtr,
            },
            wz_ir::DataReloc {
                offset: 16,
                target: GlobalRef::Data(neg_addend_did),
                addend: -1,
                kind: IrDataRelocKind::AbsPtr,
            },
            wz_ir::DataReloc {
                offset: 24,
                target: GlobalRef::Data(zero_addend_did),
                addend: 0,
                kind: IrDataRelocKind::AbsPtr,
            },
        ]);

        let mut data_link_sections = FxHashMap::default();
        data_link_sections.insert(sec_did, "__TEXT,__custom".to_owned());
        let fn_link_sections = FxHashMap::default();
        let fn_aligns = FxHashMap::default();
        let used_symbols = vec!["__wz_str_used".to_owned()];
        let data_aliases = vec![(
            alias_did,
            aliased_target_did,
            IrLinkage::External,
            IrVisibility::Default,
        )];
        let meta = WzLinkMeta {
            fn_link_sections: &fn_link_sections,
            data_link_sections: &data_link_sections,
            fn_aligns: &fn_aligns,
            data_aliases: &data_aliases,
            used_symbols: &used_symbols,
        };
        let extern_data = FxHashSet::default();
        let obj = build_object_module_with_meta(
            &ir,
            &extern_data,
            &target,
            &EmitOptions::default(),
            None,
            Some(&meta),
        )
        .expect("object build should succeed");

        let find = |name: &str| {
            obj.data
                .iter()
                .find(|d| d.symbol.name == name)
                .unwrap_or_else(|| panic!("missing data object `{name}`"))
        };

        for ok_name in ["__wz_str_ok", "__wz_str_empty", "__wz_str_zero_addend"] {
            let d = find(ok_name);
            assert_eq!(d.section, SectionKind::RodataCString, "{ok_name}");
            assert!(!d.address_significant, "{ok_name}");
        }
        for ro_name in [
            "__wz_str_embedded",
            "__wz_str_nonul",
            "__wz_str_zero_len",
            "__wz_str_align4",
            "__wz_str_writable",
            "USER_STATIC",
            "my_static",
            "__wz_str_ext",
            "__wz_str_sec",
            "__wz_str_used",
            "__wz_str_subslice",
            "__wz_str_end_addend",
            "__wz_str_neg_addend",
            "__wz_str_alias_target",
        ] {
            let d = find(ro_name);
            assert_eq!(d.section, SectionKind::Rodata, "{ro_name}");
        }
        for sig_name in ["USER_STATIC", "my_static", "__wz_str_ext", "__wz_str_sec", "__wz_str_used"]
        {
            assert!(find(sig_name).address_significant, "{sig_name}");
        }
    }

    #[test]
    fn balanced_intra_threads_distributes_remainder_cores() {
        let dist: Vec<usize> = (0..6)
            .map(|slot| balanced_intra_threads(10, 6, slot))
            .collect();
        assert_eq!(dist, vec![2, 2, 2, 2, 1, 1]);
        assert_eq!(dist.iter().sum::<usize>(), 10);
        assert_eq!(balanced_intra_threads(10, 1, 0), 8);
        assert_eq!(balanced_intra_threads(1, 4, 0), 1);
        assert_eq!(balanced_intra_threads(1, 4, 3), 1);
    }

    #[test]
    fn is_safe_anon_rodata_name_accepts_anon_and_dot_l_prefixes() {
        assert!(is_safe_anon_rodata_name("anon.0123456789abcdef.0.llvm.1"));
        assert!(is_safe_anon_rodata_name(".L__unnamed_1"));
        assert!(is_safe_anon_rodata_name("__wz_shrod_deadbeef"));
        assert!(!is_safe_anon_rodata_name("USER_STATIC"));
        assert!(!is_safe_anon_rodata_name("my_static"));
    }

    fn push_test_ar_entry(out: &mut Vec<u8>, name: &str, body: &[u8]) {
        let mut hdr = [b' '; 60];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        let sz = body.len().to_string();
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(b'\n');
        }
    }

    #[test]
    fn rlib_streaming_scan_handles_gnu_bsd_long_names_skips_non_objects_and_rejects_malformed() {
        let target = host_target();
        let make_obj = |with_wzir: bool, deferred: bool| {
            let mut m = ObjectModule::new(target);
            if with_wzir {
                m.embedded_wzir = Some(vec![1, 2, 3, 4]);
            }
            m.functions.push(ObjDefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(1),
                    name: if deferred {
                        "__wz_deferred_marker".to_owned()
                    } else {
                        "plain_fn".to_owned()
                    },
                    linkage: ObjLinkage::Global,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            let opts = ObjectOptions {
                fold_rodata: false,
                fold_identical: false,
                debug_format: DebugFormat::None,
                ..ObjectOptions::default()
            };
            wz_obj::write_object(&target, &m, &opts).expect("emit test object")
        };

        let plain_obj = make_obj(false, false);
        let wzir_obj = make_obj(true, false);
        let lazy_obj = make_obj(true, true);

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wz_rlib_scan_{}_{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let write_ar = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            p
        };

        // 1. Archive with `/`, `/SYM64/`, `//`, `lib.rmeta` (skipped), plain short `.o`,
        //    GNU long-name `.o` carrying `.wzir` (no deferred marker), and odd-size tail.
        let mut ar_wzir = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut ar_wzir, "/", b"\x00\x00\x00\x00");
        push_test_ar_entry(&mut ar_wzir, "/SYM64/", b"\x00\x00\x00\x00\x00\x00\x00\x00");
        push_test_ar_entry(&mut ar_wzir, "//", b"very_long_wzir_member_name.rcgu.o/\n");
        push_test_ar_entry(&mut ar_wzir, "lib.rmeta/", b"not-an-object-odd");
        push_test_ar_entry(&mut ar_wzir, "plain.o/", &plain_obj);
        push_test_ar_entry(&mut ar_wzir, "/0", &wzir_obj);
        let p_wzir = write_ar("wzir.rlib", &ar_wzir);
        assert!(rlib_contains_wzir(&p_wzir));
        assert!(!rlib_contains_lazy_stub(&p_wzir));

        // 2. BSD `#1/<len>` extended name carrying a lazy `.wzir` object after a skipped
        //    `__.SYMDEF` entry.
        let mut ar_lazy = b"!<arch>\n".to_vec();
        let symdef_name = b"__.SYMDEF SORTED\0\0\0\0";
        let mut symdef_body = symdef_name.to_vec();
        symdef_body.extend_from_slice(b"junk");
        push_test_ar_entry(&mut ar_lazy, &format!("#1/{}", symdef_name.len()), &symdef_body);
        let bsd_name = b"bsd_lazy_stub_member.rcgu.o\0";
        let mut bsd_body = bsd_name.to_vec();
        bsd_body.extend_from_slice(&lazy_obj);
        push_test_ar_entry(&mut ar_lazy, &format!("#1/{}", bsd_name.len()), &bsd_body);
        let p_lazy = write_ar("lazy.rlib", &ar_lazy);
        assert!(rlib_contains_wzir(&p_lazy));
        assert!(rlib_contains_lazy_stub(&p_lazy));

        // 3. Odd-length final member with missing trailing pad byte + plain object only.
        let mut ar_plain = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut ar_plain, "plain.o/", &plain_obj);
        push_test_ar_entry(&mut ar_plain, "notes.txt/", b"abc");
        ar_plain.pop(); // strip final pad newline
        let p_plain = write_ar("plain.rlib", &ar_plain);
        assert!(!rlib_contains_wzir(&p_plain));
        assert!(!rlib_contains_lazy_stub(&p_plain));

        // 4. Malformed archives must return `false` cleanly.
        let p_bad_magic = write_ar("bad_magic.rlib", b"not-an-archive");
        assert!(!rlib_contains_wzir(&p_bad_magic));
        assert!(!rlib_contains_lazy_stub(&p_bad_magic));

        let mut trunc = b"!<arch>\n".to_vec();
        trunc.extend_from_slice(b"short");
        let p_trunc = write_ar("trunc.rlib", &trunc);
        assert!(!rlib_contains_wzir(&p_trunc));

        let mut bad_gnu = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut bad_gnu, "/99", b"OBJ");
        let p_bad_gnu = write_ar("bad_gnu.rlib", &bad_gnu);
        assert!(!rlib_contains_wzir(&p_bad_gnu));

        let mut bad_bsd = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut bad_bsd, "#1/99", b"tiny");
        let p_bad_bsd = write_ar("bad_bsd.rlib", &bad_bsd);
        assert!(!rlib_contains_wzir(&p_bad_bsd));

        // 5. Predicate short-circuits on matching object member before trailing bad header.
        let mut ar_short = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut ar_short, "hit.o/", &wzir_obj);
        ar_short.extend_from_slice(b"corrupt-tail");
        let p_short = write_ar("short.rlib", &ar_short);
        let mut calls = 0usize;
        assert!(rlib_any_object_member(&p_short, |bytes| {
            calls += 1;
            wz_obj::read_embedded_wzir(bytes).is_some()
        }));
        assert_eq!(calls, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn make_unique_linker_name_matches_macho_verbatim_and_non_verbatim() {
        let mut seen: FxHashSet<LinkerNameKey<'_>> = FxHashSet::default();
        assert_eq!(
            make_unique_linker_name("foo", &mut seen, ObjectFormat::MachO, "__wz", 0),
            "foo"
        );
        // Verbatim `\x01_foo` resolves to Mach-O linker symbol `_foo`, colliding with `foo`.
        assert_eq!(
            make_unique_linker_name("\x01_foo", &mut seen, ObjectFormat::MachO, "__wz", 1),
            "\x01_foo__wzdup1"
        );
        // Empty and NUL-containing names fall back cleanly without panicking.
        assert_eq!(
            make_unique_linker_name("", &mut seen, ObjectFormat::MachO, "__wz", 2),
            "__wz_2"
        );
        assert_eq!(
            make_unique_linker_name("a\0b", &mut seen, ObjectFormat::Elf, "__wz", 3),
            "a_b"
        );
    }

    #[test]
    fn object_cache_key_skips_reencode_when_wzir_matches_module_and_hashes_fold_relro() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let st = settings();
        let mut module = WzModule::from_ir("ktest".to_owned(), IrModule::new(target));
        let opts = EmitOptions {
            opt_level: OptLevel::Default,
            object_options: ObjectOptions {
                fold_rodata: true,
                fold_relro: false,
                ..ObjectOptions::default()
            },
            ..EmitOptions::default()
        };
        let opts_relro = EmitOptions {
            object_options: ObjectOptions {
                fold_rodata: true,
                fold_relro: true,
                ..ObjectOptions::default()
            },
            ..opts
        };
        let k_no_relro = object_cache_key_with_kind_inner(
            &[3; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::NativeOnly,
            None,
            false,
            None,
        );
        let k_with_relro = object_cache_key_with_kind_inner(
            &[3; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts_relro,
            &module,
            ObjectArtifactKind::NativeOnly,
            None,
            false,
            None,
        );
        assert_ne!(k_no_relro, k_with_relro, "fold_relro must affect cache key");

        let wzir_a = encode_wzlt_bundle_full(&module, false).expect("encode wzir");
        module.used_symbols.push("changed".to_owned());
        let wzir_b = encode_wzlt_bundle_full(&module, false).expect("encode wzir b");
        let k_wzir_a = object_cache_key_with_kind_inner(
            &[3; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::NativeWithWzir,
            Some(&wzir_a),
            true,
            None,
        );
        let k_wzir_b = object_cache_key_with_kind_inner(
            &[3; 32],
            &st,
            &target,
            &WzIrObjectEmitter,
            &opts,
            &module,
            ObjectArtifactKind::NativeWithWzir,
            Some(&wzir_b),
            true,
            None,
        );
        assert_ne!(k_wzir_a, k_wzir_b, "distinct matching WZLT bytes must change cache key");
    }

    #[test]
    fn scan_rlib_archive_lazy_streams_skips_rmeta_and_reads_native_only_when_needed() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let make_obj = |with_wzir: bool, deferred: bool| -> Vec<u8> {
            let mut m = ObjectModule::new(target);
            if with_wzir {
                let mut ir = IrModule::new(target);
                ir.define_function("s_fn", IrSignature::new(vec![], vec![], wz_target::CallingConv::C), None);
                let wz = WzModule::from_ir("s_mod".to_owned(), ir);
                m.embedded_wzir = Some(encode_wzlt_bundle_full(&wz, false).unwrap());
            }
            if deferred {
                m.data.push(ObjDataObject {
                    symbol: SymbolDecl {
                        id: ObjSymbolId(1),
                        name: "__wz_deferred_s".to_owned(),
                        linkage: ObjLinkage::Global,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Data,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    section: SectionKind::Rodata,
                    bytes: vec![0u8; 8],
                    zero_fill_len: 0,
                    align: 8,
                    relocs: Vec::new(),
                    address_significant: false,
                    comdat: None,
                    section_override: None,
                });
            }
            m.functions.push(ObjDefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(2),
                    name: "f".to_owned(),
                    linkage: ObjLinkage::Global,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            let opts = ObjectOptions {
                fold_rodata: false,
                fold_relro: false,
                fold_identical: false,
                debug_format: DebugFormat::None,
                ..ObjectOptions::default()
            };
            wz_obj::write_object(&target, &m, &opts).unwrap()
        };

        let plain_obj = make_obj(false, false);
        let eager_wzir = make_obj(true, false);
        let lazy_wzir = make_obj(true, true);

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wz_lazy_scan_{}_{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let mut ar_eager = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut ar_eager, "/", b"\x00\x00\x00\x00");
        push_test_ar_entry(&mut ar_eager, "//", b"long_eager_member.rcgu.o/\n");
        push_test_ar_entry(&mut ar_eager, "lib.rmeta/", b"skipped-metadata-payload!");
        push_test_ar_entry(&mut ar_eager, "plain.o/", &plain_obj);
        push_test_ar_entry(&mut ar_eager, "extra.bin/", b"KEEP!");
        push_test_ar_entry(&mut ar_eager, "/0", &eager_wzir);
        let p_eager = dir.join("eager.rlib");
        fs::write(&p_eager, &ar_eager).unwrap();

        let cnum = rustc_hir::def_id::CrateNum::from_usize(1);
        let res_eager = scan_rlib_archive_lazy(cnum, "eager".to_owned(), p_eager.clone(), true)
            .expect("scan eager");
        assert!(res_eager.has_wzir);
        assert!(!res_eager.all_wzir_lazy);
        assert_eq!(res_eager.pending_wzir.len(), 1);
        assert_eq!(res_eager.pending_wzir[0].member_name, "long_eager_member.rcgu.o");
        assert_eq!(res_eager.native_members.len(), 2);
        assert!(res_eager.native_members.iter().any(|(n, b)| n == "extra.bin" && b == b"KEEP!"));
        assert!(res_eager.native_members.iter().any(|(n, _)| n == "plain.o"));

        // Under `parse_wzir = false`, eager archive discards wzir payloads and native members.
        let res_skip = scan_rlib_archive_lazy(cnum, "eager".to_owned(), p_eager, false)
            .expect("scan eager skip");
        assert!(res_skip.has_wzir);
        assert!(!res_skip.all_wzir_lazy);
        assert!(res_skip.pending_wzir.is_empty());
        assert!(res_skip.native_members.is_empty());

        // Lazy archive via BSD `#1/<len>` preserves `all_wzir_lazy` and skips native member copies.
        let mut ar_lazy = b"!<arch>\n".to_vec();
        push_test_ar_entry(&mut ar_lazy, "lib.rmeta/", b"ignored-rmeta");
        let bsd_name = b"bsd_lazy.rcgu.o\0";
        let mut bsd_body = bsd_name.to_vec();
        bsd_body.extend_from_slice(&lazy_wzir);
        push_test_ar_entry(&mut ar_lazy, &format!("#1/{}", bsd_name.len()), &bsd_body);
        let p_lazy = dir.join("lazy.rlib");
        fs::write(&p_lazy, &ar_lazy).unwrap();
        let res_lazy = scan_rlib_archive_lazy(cnum, "lazy".to_owned(), p_lazy, false)
            .expect("scan lazy");
        assert!(res_lazy.has_wzir);
        assert!(res_lazy.all_wzir_lazy);
        assert_eq!(res_lazy.pending_wzir.len(), 1);
        assert_eq!(res_lazy.pending_wzir[0].member_name, "bsd_lazy.rcgu.o");
        assert!(res_lazy.native_members.is_empty());

        // Malformed archive returns an empty `ScannedLazyArchive`.
        let p_bad = dir.join("bad.rlib");
        fs::write(&p_bad, b"not-an-archive").unwrap();
        let res_bad = scan_rlib_archive_lazy(cnum, "bad".to_owned(), p_bad, true)
            .expect("malformed returns empty");
        assert!(!res_bad.has_wzir);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn emit_lazy_stub_object_uses_wzlt_header_digest_without_rehashing() {
        use wz_runtime::lto_envelope::{LtoEnvelopeBuilder, RecordKind, WZLT_HEADER_SIZE, WZLT_RECORD_HEADER_SIZE};

        let target = TargetSpec::parse("aarch64-apple-darwin").expect("parse target");
        let mut builder = LtoEnvelopeBuilder::new();
        builder.add_record(RecordKind::WzirBitcode, 0, vec![0x33; 64]);
        let wzlt = builder.encode().expect("encode wzlt");
        let digest = wz_runtime::lto_envelope::LtoEnvelopeRef::header_digest(&wzlt)
            .expect("header digest");
        let mut h = blake3::Hasher::new();
        hash_field(&mut h, b"wz-lazy-stub-v1");
        hash_field(&mut h, b"demo_mod");
        hash_field(&mut h, &digest);
        let hex = h.finalize().to_hex();
        let expected_sentinel = format!("{}{}", wz_runtime::DEFERRED_SYMBOL_PREFIX, &hex[..16]);

        let obj_a = emit_lazy_stub_object("demo_mod", &target, &wzlt).expect("emit stub");
        assert!(
            obj_a
                .windows(expected_sentinel.len())
                .any(|w| w == expected_sentinel.as_bytes()),
            "stub object must contain sentinel derived from WZLT header digest"
        );

        // Mutating a payload byte without updating the header keeps the exact sentinel,
        // proving `emit_lazy_stub_object` did not re-hash `wzlt`.
        let mut mutated = wzlt;
        mutated[WZLT_HEADER_SIZE + WZLT_RECORD_HEADER_SIZE] ^= 0xFF;
        let obj_b = emit_lazy_stub_object("demo_mod", &target, &mutated).expect("emit mutated");
        assert!(
            obj_b
                .windows(expected_sentinel.len())
                .any(|w| w == expected_sentinel.as_bytes())
        );
    }

    #[test]
    fn map_defined_linkage_visibility_and_pure_exe_object_emission() {
        assert_eq!(
            map_defined_linkage_visibility(IrLinkage::External, IrVisibility::Hidden),
            (ObjLinkage::Global, ObjVisibility::Hidden)
        );
        assert_eq!(
            map_defined_linkage_visibility(IrLinkage::External, IrVisibility::Default),
            (ObjLinkage::Global, ObjVisibility::Default)
        );
        assert_eq!(
            map_defined_linkage_visibility(IrLinkage::LinkOnceOdr, IrVisibility::Hidden),
            (ObjLinkage::Weak, ObjVisibility::Hidden)
        );
        assert_eq!(
            map_defined_linkage_visibility(IrLinkage::Internal, IrVisibility::Hidden),
            (ObjLinkage::Local, ObjVisibility::Default)
        );

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut ir = IrModule::new(target);
        let sig = IrSignature::new(Vec::new(), Vec::new(), wz_target::CallingConv::C);
        let add_fn = |m: &mut IrModule, name: &str| {
            let fid = m.define_function(name, sig.clone(), None);
            let f = m.defined_func_mut(fid).unwrap();
            f.meta.linkage = IrLinkage::External;
            f.meta.visibility = IrVisibility::Default;
            let mut b = wz_ir::FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
            fid
        };
        let f_main = add_fn(&mut ir, "_main");
        let f_std = add_fn(&mut ir, "__RINvNtCs4core3fmt5write");
        let f_blake = add_fn(&mut ir, "_blake3_hash_many_neon");

        let mut meta = WzModuleMeta::default();
        let mut pub_exp = HashSet::new();
        pub_exp.insert("main".to_owned());
        pub_exp.insert("blake3_hash_many_neon".to_owned());

        let opts = EmitOptions::default();
        let extern_data = FxHashSet::default();
        let empty_fn_sec = FxHashMap::default();
        let empty_data_sec = FxHashMap::default();
        let empty_aligns = FxHashMap::default();
        let empty_aliases = Vec::new();
        let empty_used = Vec::new();
        let link_meta = WzLinkMeta {
            fn_link_sections: &empty_fn_sec,
            data_link_sections: &empty_data_sec,
            fn_aligns: &empty_aligns,
            data_aliases: &empty_aliases,
            used_symbols: &empty_used,
        };

        // Non-pure-exe (`dylib`/`cdylib`): leave all symbols Default.
        let dylib_obj = build_object_module_with_meta(
            &ir,
            &extern_data,
            &target,
            &opts,
            None,
            Some(&link_meta),
        )
        .unwrap();
        for f in &dylib_obj.functions {
            assert_eq!(f.symbol.linkage, ObjLinkage::Global);
            assert_eq!(f.symbol.visibility, ObjVisibility::Default);
        }

        // Pure executable: hide non-exported Rust-mangled symbol while keeping Global linkage.
        assert!(is_rust_mangled_symbol("__RINvNtCs4core3fmt5write"));
        assert!(!is_rust_mangled_symbol("_main"));
        assert!(!is_rust_mangled_symbol("_blake3_hash_many_neon"));
        assert!(!is_rust_mangled_symbol("__rust_alloc"));
        let hidden = hide_non_exported_exe_symbols(&mut ir, &mut meta, &pub_exp);
        assert_eq!(hidden, 1);
        assert_eq!(
            ir.defined_func(f_main).unwrap().meta.visibility,
            IrVisibility::Default
        );
        assert_eq!(
            ir.defined_func(f_blake).unwrap().meta.visibility,
            IrVisibility::Default
        );
        assert_eq!(
            ir.defined_func(f_std).unwrap().meta.visibility,
            IrVisibility::Hidden
        );

        let exe_obj = build_object_module_with_meta(
            &ir,
            &extern_data,
            &target,
            &opts,
            None,
            Some(&link_meta),
        )
        .unwrap();
        let find_sym = |needle: &str| {
            exe_obj
                .functions
                .iter()
                .find(|f| f.symbol.name.contains(needle))
                .expect("symbol emitted")
        };
        assert_eq!(find_sym("main").symbol.visibility, ObjVisibility::Default);
        assert_eq!(
            find_sym("blake3_hash_many_neon").symbol.visibility,
            ObjVisibility::Default
        );
        let std_sym = &find_sym("RINvNtCs4core3fmt5write").symbol;
        assert_eq!(std_sym.linkage, ObjLinkage::Global);
        assert_eq!(std_sym.visibility, ObjVisibility::Hidden);
    }

    #[test]
    fn whole_module_fat_lto_threshold_respects_mode_caps() {
        assert!(should_use_whole_module_fat_lto(WzLtoMode::Fat, 4_900));
        assert!(should_use_whole_module_fat_lto(WzLtoMode::Fat, 6_000));
        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Fat, 6_001));
        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Fat, 6_290));
        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Fat, 7_986));

        assert!(should_use_whole_module_fat_lto(WzLtoMode::Auto, 4_000));
        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Auto, 4_001));

        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Thin, 100));
        assert!(!should_use_whole_module_fat_lto(WzLtoMode::Off, 100));
    }

    #[test]
    fn mono_cache_enabled_honors_generic_cache_disable_keywords() {
        assert!(is_mono_cache_enabled_with(None, None, None));
        assert!(is_mono_cache_enabled_with(None, Some("1"), None));
        assert!(is_mono_cache_enabled_with(None, Some("/tmp/wz-generic"), None));
        assert!(!is_mono_cache_enabled_with(None, Some("0"), None));
        assert!(!is_mono_cache_enabled_with(None, Some("false"), None));
        assert!(!is_mono_cache_enabled_with(None, Some(" OFF "), None));
        assert!(!is_mono_cache_enabled_with(None, Some("no"), None));
        assert!(!is_mono_cache_enabled_with(None, Some("0"), Some("1")));
        assert!(!is_mono_cache_enabled_with(Some("1"), Some("1"), Some("1")));
        assert!(!is_mono_cache_enabled_with(None, None, Some("0")));
        assert!(is_mono_cache_enabled_with(None, Some(""), None));
    }

    #[test]
    fn extern_nounwind_hashes_relevant_subset_into_object_and_mono_keys() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let ext_a = mb.declare_extern(
            "ext_callee_a",
            IrSignature::new(vec![], vec![], wz_target::CallingConv::C),
        );
        let ext_b = mb.declare_extern(
            "ext_callee_b",
            IrSignature::new(vec![], vec![], wz_target::CallingConv::C),
        );
        let fid_local_wrap = mb.declare_function(
            "local_wrap",
            vec![],
            vec![],
            wz_target::CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid_local_wrap);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(ext_a, &[], wz_ir::TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let fid_caller = mb.declare_function(
            "caller_fn",
            vec![],
            vec![],
            wz_target::CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid_caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(fid_local_wrap, &[], wz_ir::TypeId::VOID, None, None);
            let _ = ext_b;
            fb.ret(&[]);
            fb.finish();
        }
        let ir = mb.finish();
        let wz_mod = WzModule::from_ir("nw_key_mod".to_owned(), ir);
        let st = settings();
        let opts = EmitOptions::default();

        let nw_empty: FxHashSet<String> = FxHashSet::default();
        let nw_unrelated: FxHashSet<String> = ["unrelated_sym".to_owned()].into_iter().collect();
        let nw_a: FxHashSet<String> = ["ext_callee_a".to_owned()].into_iter().collect();
        let nw_b: FxHashSet<String> = ["ext_callee_b".to_owned()].into_iter().collect();
        let nw_ab: FxHashSet<String> = ["ext_callee_a".to_owned(), "ext_callee_b".to_owned()]
            .into_iter()
            .collect();

        let obj_key = |nw: Option<&FxHashSet<String>>| {
            object_cache_key_with_kind_and_nounwind(
                &[9; 32],
                &st,
                &target,
                &Arm64Emitter,
                &opts,
                &wz_mod,
                ObjectArtifactKind::NativeOnly,
                None,
                nw,
            )
        };
        let k_none = obj_key(None);
        assert_eq!(k_none, obj_key(Some(&nw_empty)));
        assert_eq!(k_none, obj_key(Some(&nw_unrelated)));
        let k_a = obj_key(Some(&nw_a));
        let k_b = obj_key(Some(&nw_b));
        let k_ab = obj_key(Some(&nw_ab));
        assert_ne!(k_none, k_a);
        assert_ne!(k_none, k_b);
        assert_ne!(k_a, k_b);
        assert_ne!(k_a, k_ab);

        // Per-function mono key folds transitive ARM64 `nounwind` bits for `caller_fn`
        // and its bound callee `local_wrap` (whose nounwind status depends transitively
        // on `ext_callee_a` even though `caller_fn` never references `ext_callee_a` directly).
        let base_key = [0x42u8; 32];
        let bindings = [mono_cache::ConcreteSymbol {
            kind: ConcreteSymbolKind::Func(fid_local_wrap),
            abi_sig_hash: [0u8; 32],
            rodata_content_hash: None,
        }];
        let mono_key = |nw: Option<&FxHashSet<String>>| {
            let bits = wz_arm64::compute_nounwind_by_func_id(&wz_mod.ir, nw);
            fold_arm64_nounwind_bits(base_key, fid_caller, &bindings, &bits)
        };
        let mk_none = mono_key(None);
        assert_eq!(mk_none, mono_key(Some(&nw_empty)));
        assert_eq!(mk_none, mono_key(Some(&nw_unrelated)));
        assert_eq!(
            mk_none,
            mono_key(Some(&nw_b)),
            "uncalled `ext_callee_b` must not perturb caller's mono key"
        );
        let mk_a = mono_key(Some(&nw_a));
        let mk_ab = mono_key(Some(&nw_ab));
        assert_ne!(
            mk_none, mk_a,
            "transitive local callee becoming nounwind via `ext_callee_a` must change mono key"
        );
        assert_eq!(
            mk_a, mk_ab,
            "uncalled `ext_callee_b` must not perturb caller's mono key when `ext_callee_a` is nounwind"
        );
    }

    #[test]
    fn prune_or_reject_llvm_extern_symbols_prunes_dead_and_rejects_live() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut obj = ObjectModule::new(target);
        let dead_llvm = ObjSymbolId(0);
        let normal_ext = ObjSymbolId(1);
        obj.extern_symbols.push(SymbolDecl {
            id: dead_llvm,
            name: "llvm.aarch64.neon.st1x2.v16i8.p0".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        obj.extern_symbols.push(SymbolDecl {
            id: normal_ext,
            name: "my_c_helper".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        prune_or_reject_llvm_extern_symbols(&mut obj).expect("dead llvm extern must be pruned");
        assert_eq!(obj.extern_symbols.len(), 1);
        assert_eq!(obj.extern_symbols[0].name, "my_c_helper");

        let live_llvm = ObjSymbolId(2);
        obj.extern_symbols.push(SymbolDecl {
            id: live_llvm,
            name: "llvm.aarch64.neon.urhadd.v16i8".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(3),
                name: "caller".to_owned(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            align: 4,
            bytes: vec![0, 0, 0, 0],
            relocs: vec![ObjRelocation {
                offset: 0,
                symbol: live_llvm,
                kind: RelocKind::Arm64Branch26,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
            comdat: None,
            address_significant: true,
        });
        let err = prune_or_reject_llvm_extern_symbols(&mut obj)
            .expect_err("referenced llvm extern must fail closed");
        assert!(err.contains("llvm.aarch64.neon.urhadd.v16i8"), "unexpected err: {err}");
    }
}
