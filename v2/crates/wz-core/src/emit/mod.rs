//! Pluggable optimizer (`wz-opt`) and machine-code emitters (`wz-arm64`, `wz-x86_64`, `wz-wasm`).

pub mod arm64;
pub mod artifacts;
pub mod cache_state;
pub mod debug_map;
pub mod live_dispatch;
pub mod mono_hook;
pub mod obj_builder;
pub mod obj_checks;
pub mod x86_64;

pub use arm64::*;
pub use cache_state::*;
pub(crate) use debug_map::*;
pub use live_dispatch::*;
pub use mono_hook::*;
pub use obj_builder::*;
pub use obj_checks::*;
pub use x86_64::*;

pub const EMITTER_ENV: &str = "WHIZZLER_V2_EMITTER";
pub const EMITTER_IR_ONLY: &str = "ir-only";
pub const EMITTER_ARM64: &str = "arm64";
pub const EMITTER_X86_64: &str = "x86_64";
pub const EMITTER_WASM: &str = "wasm";
pub(crate) const WFC6_NS_OBJECT: u32 = 1;

#[inline]
pub fn zero_init_stack_slots_enabled() -> bool {
    std::env::var_os("WHIZZLER_V2_EMITTER").is_some_and(|v| v == "ir-only")
        || std::env::var_os("WHIZZLER_ZERO_INIT_SLOTS").is_some_and(|v| v == "1")
}

#[allow(unused_imports)]
use std::collections::{HashSet, VecDeque};
#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataRelocKind as IrDataRelocKind, DataSection as IrDataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function as IrFunction, FunctionMeta as IrFunctionMeta,
    GlobalRef, InstFlags, Linkage as IrLinkage, Module as IrModule, Opcode,
    Signature as IrSignature, Visibility as IrVisibility, encode_module, print_module,
    verify_module,
};
#[allow(unused_imports)]
use wz_obj::{
    DataObject as ObjDataObject, DebugFile, DebugFormat, DebugInfo as ObjDebugInfo, DebugVariable,
    DefinedFunction as ObjDefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation as ObjRelocation, SectionKind,
    SymbolAlias as ObjSymbolAlias, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
#[allow(unused_imports)]
use wz_opt::passes::mono_cache::{
    self, CachedCfiOp, CachedFunclet, CachedItaniumAction, CachedItaniumCallSite,
    CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode,
    MonoCacheContext, RelocTarget, RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
};
#[allow(unused_imports)]
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
#[allow(unused_imports)]
use wz_target::{Abi, Arch, ObjectFormat, OptLevel, Os, TargetSpec};

#[allow(unused_imports)]
use crate::module::{CoreDebugUnitInfo as DebugUnitInfo, CoreModule as WzModule, DebugInstLoc};
#[allow(unused_imports)]
use crate::lto::gc_unreachable_thin_clones;

/// Emission options forwarded to a pluggable [`CodegenEmitter`].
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

    /// Streams the relocatable object directly to `out_path` via a buffered file sink
    /// (`wz_obj::write_object_to` / `write_object_unchecked_to`) and drops lowered
    /// `Function` IR bodies from `module.ir` before object serialization to cut peak RSS.
    #[allow(clippy::too_many_arguments)]
    fn emit_wz_object_to_path_dropping_ir(
        &self,
        module: &mut WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
        out_path: &Path,
    ) -> Result<(), String> {
        let bytes = self.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
            module,
            target,
            opts,
            wzir,
            mono,
            threads,
            patchable_o0,
            extern_nounwind,
        )?;
        drop_ir_function_bodies(&mut module.ir);
        fs::write(out_path, &bytes)
            .map_err(|e| format!("failed to write object `{}`: {e}", out_path.display()))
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
#[derive(Debug, Default, Clone)]
pub struct WzOptOptimizer {
    pgo_mode: wz_opt::PgoMode,
    pgo_profile: Option<Arc<wz_runtime::WzPgoProfile>>,
}

impl WzOptOptimizer {
    /// Creates an optimizer configured with PGO mode and optional profile.
    pub fn with_pgo(
        pgo_mode: wz_opt::PgoMode,
        pgo_profile: Option<Arc<wz_runtime::WzPgoProfile>>,
    ) -> Self {
        Self {
            pgo_mode,
            pgo_profile,
        }
    }
}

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
        let mut pipe = wz_opt::OptPipeline::for_level(opt_level, module.target)
            .with_threads(threads)
            .with_pgo(self.pgo_mode, self.pgo_profile.clone());
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::emit::zero_init_stack_slots_enabled();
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
        let mut pipe = wz_opt::OptPipeline::for_pre_lto(opt_level, module.target)
            .with_threads(threads)
            .with_pgo(self.pgo_mode, self.pgo_profile.clone());
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::emit::zero_init_stack_slots_enabled();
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
        let mut pipe = wz_opt::OptPipeline::for_post_lto(opt_level, module.target)
            .with_threads(threads)
            .with_pgo(self.pgo_mode, self.pgo_profile.clone());
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::emit::zero_init_stack_slots_enabled();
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
        let mut pipe = wz_opt::OptPipeline::for_post_lto_early(opt_level, module.target)
            .with_threads(threads)
            .with_pgo(self.pgo_mode, self.pgo_profile.clone());
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::emit::zero_init_stack_slots_enabled();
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
        let mut pipe = wz_opt::OptPipeline::for_post_lto_late(opt_level, module.target)
            .with_threads(threads)
            .with_pgo(self.pgo_mode, self.pgo_profile.clone());
        pipe.config_mut().verify_each = cfg!(debug_assertions);
        pipe.config_mut().allow_uninit_memcpy_scalarize = !crate::emit::zero_init_stack_slots_enabled();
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
        if WasmEmitter::supports(target) {
            return Arc::new(WasmEmitter);
        }
    }
    emitter
}

/// Clean-room WebAssembly (`wasm32-wasip1` / `wasm32-unknown-unknown`) machine
/// emitter backed by `wz-wasm` (Linking v2 relocatable `.o`).
#[derive(Debug, Default, Clone, Copy)]
pub struct WasmEmitter;

impl WasmEmitter {
    /// Whether `target` is supported (`wasm32-wasip1` or `wasm32-unknown-unknown`).
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::Wasm32 && matches!(target.os, Os::Wasi | Os::Unknown)
    }

    fn emit_ir(
        &self,
        module: &IrModule,
        extern_data: &rustc_hash::FxHashSet<wz_ir::DataId>,
        target: &TargetSpec,
        opts: &EmitOptions,
        already_demoted: bool,
        sections: wz_wasm::emit::LinkSections,
    ) -> Result<Vec<u8>, String> {
        if !Self::supports(target) {
            return Err(format!(
                "wz-wasm: unsupported target `{target}`; supported: wasm32-wasip1, wasm32-unknown-unknown"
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
        if already_demoted {
            wz_wasm::emit::compile_module_impl(module, extern_data, opts.pic, opts.opt_level, sections)
                .map_err(|e| format!("wz-wasm emission failed: {e}"))
        } else {
            let mut all_extern = extern_data.clone();
            for obj in &module.data_objects {
                if obj.linkage == wz_ir::Linkage::AvailableExternally {
                    all_extern.insert(obj.id);
                }
            }
            let lowered = demote_available_externally(module);
            wz_wasm::emit::compile_module_impl(
                &lowered,
                &all_extern,
                opts.pic,
                opts.opt_level,
                sections,
            )
            .map_err(|e| format!("wz-wasm emission failed: {e}"))
        }
    }
}

impl CodegenEmitter for WasmEmitter {
    fn name(&self) -> &'static str {
        "wz-wasm"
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
        let empty = rustc_hash::FxHashSet::default();
        self.emit_ir(module, &empty, target, opts, false, Default::default())
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_ir(&module.ir, &module.extern_data, target, opts, false, wz_wasm::emit::LinkSections {
            functions: Some(&module.fn_link_sections),
            data: Some(&module.data_link_sections),
        })
    }

    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        _wzir: Option<&[u8]>,
        _threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_ir(&module.ir, &module.extern_data, target, opts, false, wz_wasm::emit::LinkSections {
            functions: Some(&module.fn_link_sections),
            data: Some(&module.data_link_sections),
        })
    }

    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        _wzir: Option<&[u8]>,
        _mono: Option<&MonoEmitInfo>,
        _threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_ir(&module.ir, &module.extern_data, target, opts, false, wz_wasm::emit::LinkSections {
            functions: Some(&module.fn_link_sections),
            data: Some(&module.data_link_sections),
        })
    }

    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        _wzir: Option<&[u8]>,
        _mono: Option<&MonoEmitInfo>,
        _threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_ir(&module.ir, &module.extern_data, target, opts, true, wz_wasm::emit::LinkSections {
            functions: Some(&module.fn_link_sections),
            data: Some(&module.data_link_sections),
        })
    }
}

/// Drops all lowered SSA function bodies from `ir` (blocks, insts, values, operand pools,
/// and aux tables) immediately after machine codegen so peak RSS stays bounded during
/// object serialization and multi-partition LTO.
pub(crate) fn drop_ir_function_bodies(ir: &mut IrModule) {
    ir.functions.clear();
    ir.functions.shrink_to_fit();
}

pub(crate) fn should_verify_obj() -> bool {
    cfg!(test)
        || std::env::var("WHIZZLER_VERIFY_OBJ")
            .ok()
            .as_deref()
            .is_some_and(wz_runtime::keyword_flag_is_on)
}

pub(crate) fn serialize_object_module_vec(target: &TargetSpec, obj: &ObjectModule) -> Result<Vec<u8>, String> {
    if should_verify_obj() {
        wz_obj::write_object(target, obj, &obj.options)
    } else {
        wz_obj::write_object_unchecked(obj)
    }
    .map_err(|e| format!("wz-obj emission failed: {e}"))
}

pub(crate) fn stream_object_module_to_path(
    target: &TargetSpec,
    obj: &ObjectModule,
    out_path: &Path,
) -> Result<(), String> {
    let file = fs::File::create(out_path)
        .map_err(|e| format!("failed to create object `{}`: {e}", out_path.display()))?;
    let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
    let res = if should_verify_obj() {
        wz_obj::write_object_to(target, obj, &obj.options, &mut writer)
    } else {
        wz_obj::write_object_unchecked_to(obj, &mut writer)
    };
    res.map_err(|e| format!("wz-obj streaming emission failed: {e}"))?;
    std::io::Write::flush(&mut writer)
        .map_err(|e| format!("failed to flush object `{}`: {e}", out_path.display()))
}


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

    if target.object_format() == ObjectFormat::Wasm {
        return Ok(wz_wasm::emit_lazy_stub_object(&sentinel, wzlt_bytes));
    }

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

