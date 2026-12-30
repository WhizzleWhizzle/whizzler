//! Thin multi-toolchain `WzCodegenBackend` driver implementing `CodegenBackend`,
//! `ExtraBackendMethods`, and `WriteBackendMethods`.
//!
//! All heavy compiler stages — SSA optimization (`wz-opt`), ThinLTO/FatLTO/cross-crate
//! LTO, native codegen (`wz-arm64`, `wz-x86_64`, `wz-wasm`), relocatable object emission
//! (`wz-obj`), and `WFC6` caches — execute inside the shared `libwhizzler_core` library
//! loaded dynamically through [`crate::core_ffi`].

use std::any::Any;
use std::collections::HashSet;
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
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
use rustc_errors::{DiagCtxt, DiagCtxtHandle};
use rustc_metadata::EncodedMetadata;
use rustc_metadata::creader::MetadataLoaderDyn;
use rustc_middle::dep_graph::{WorkProduct, WorkProductMap};
use rustc_middle::mono::{MonoItem, MonoItemData};
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_session::config::{DebugInfo, InstrumentCoverage, OutputFilenames, OutputType};
#[cfg(wz_has_codegen_backend_init)]
use rustc_session::CodegenBackendInit;
use rustc_session::{IncrCompSession, Session};
use rustc_span::Symbol;
use rustc_target::spec::RelocModel;

use wz_ir::{Module as IrModule, decode_module, encode_module};
use wz_runtime::content_cache::ContentCache;
use wz_target::{Abi, Arch, OptLevel, Os, TargetSpec};

use crate::allocator::codegen_allocator_module;
use crate::builder::WzBuilder;
use crate::core_ffi::{
    core_lib, encode_wz_module_wire, hex32, opt_level_str, parse_hex32,
};
use crate::cx::{WzCodegenCx, WzModule};
use crate::debuginfo::COVERAGE_UNSUPPORTED_MSG;
use crate::dev_cutoff::{install_dev_cutoff_providers, parse_dev_early_cutoff_env};
use crate::fast_deps::{install_fast_deps_providers, parse_fast_deps_env};
use crate::lto::WzThinData;
use crate::pgo::CorePgoMode;
use crate::pre_lto::WzModuleBuffer;
use crate::pruning_loader::clear_prune_cache;
use crate::rmeta_loader::{CachingMetadataLoader, clear_global_rmeta_cache};
use crate::rustc_compat::{
    BackendInitSession, CrateType, make_compiled_module, non_rlib_crate_types,
    honor_fixed_x18, opt_level_from_rustc, target_spec_from_cgcx, target_spec_from_rustc, target_spec_from_sess,
};
#[cfg(wz_rustc_1_101_plus)]
use crate::rustc_compat::ThinLtoIncrCompSession;

#[path = "driver_cpu.rs"]
mod driver_cpu;
pub use driver_cpu::{expand_aarch64_target_cpu, expand_x86_64_target_cpu};

pub const EMITTER_ENV: &str = "WHIZZLER_V2_EMITTER";
pub const DELTA_BASELINE_ENV: &str = "WHIZZLER_DELTA_BASELINE";
pub const EMITTER_IR_ONLY: &str = "ir-only";
pub const EMITTER_ARM64: &str = "arm64";
pub const EMITTER_X86_64: &str = "x86_64";
pub const EMITTER_WASM: &str = "wasm";

fn emit_shared_fatal(shared_emitter: &SharedEmitter, msg: impl Into<String>) -> ! {
    let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
    dcx.handle().fatal(msg.into())
}

// ---------------------------------------------------------------------------
// Toolchain-independent ObjectOptions / EmitOptions mirrors
// ---------------------------------------------------------------------------

/// Debug section format selection (mirrors `wz_obj::DebugFormat`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DebugFormat {
    #[default]
    Auto,
    None,
    Dwarf,
    CodeView,
}

impl DebugFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Dwarf => "dwarf",
            Self::CodeView => "codeview",
        }
    }
}

/// Object-emission options forwarded across the C ABI (mirrors `wz_obj::ObjectOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectOptions {
    pub unwind_info: bool,
    pub fold_identical: bool,
    pub fold_rodata: bool,
    pub fold_relro: bool,
    pub cold_section_split: bool,
    pub emit_addrsig: bool,
    pub emit_per_symbol_comdats: bool,
    pub strip_local_symbols: bool,
    pub debug_format: DebugFormat,
    pub macho_min_os: Option<(u16, u8, u8)>,
    pub macho_sdk: Option<(u16, u8, u8)>,
    pub macho_platform: Option<u32>,
}

impl Default for ObjectOptions {
    fn default() -> Self {
        Self {
            unwind_info: true,
            fold_identical: false,
            fold_rodata: false,
            fold_relro: true,
            cold_section_split: false,
            emit_addrsig: true,
            emit_per_symbol_comdats: false,
            strip_local_symbols: false,
            debug_format: DebugFormat::Auto,
            macho_min_os: None,
            macho_sdk: None,
            macho_platform: None,
        }
    }
}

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

impl EmitOptions {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        let oo = &self.object_options;
        serde_json::json!({
            "opt_level": opt_level_str(self.opt_level),
            "pic": self.pic,
            "emit_debug": self.emit_debug,
            "object_options": {
                "unwind_info": oo.unwind_info,
                "fold_identical": oo.fold_identical,
                "fold_rodata": oo.fold_rodata,
                "fold_relro": oo.fold_relro,
                "cold_section_split": oo.cold_section_split,
                "emit_addrsig": oo.emit_addrsig,
                "emit_per_symbol_comdats": oo.emit_per_symbol_comdats,
                "strip_local_symbols": oo.strip_local_symbols,
                "debug_format": oo.debug_format.as_str(),
                "macho_min_os": oo.macho_min_os.map(|(a, b, c)| vec![a as u64, b as u64, c as u64]),
                "macho_platform": oo.macho_platform,
                "macho_sdk": oo.macho_sdk.map(|(a, b, c)| vec![a as u64, b as u64, c as u64]),
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Pluggable Optimizer & Machine-Code Emitter Proxies (Backed by `libwhizzler_core`)
// ---------------------------------------------------------------------------

/// Pluggable SSA IR optimizer interface.
pub trait ModuleOptimizer: Send + Sync {
    fn name(&self) -> &'static str;
    fn optimize(&self, module: &mut IrModule, opt_level: OptLevel) -> Result<(), String>;

    fn optimize_with_cache(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        _cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize(module, opt_level)
    }

    fn optimize_pre_lto(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.optimize_with_cache(module, opt_level, cache)
    }

    fn optimize_with_cache_and_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        _threads: usize,
    ) -> Result<(), String> {
        self.optimize_with_cache(module, opt_level, cache)
    }

    fn optimize_pre_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        _threads: usize,
    ) -> Result<(), String> {
        self.optimize_pre_lto(module, opt_level, cache)
    }

    fn optimize_post_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_with_cache_and_threads(module, opt_level, cache, threads)
    }

    fn preserves_inst_ids(&self) -> bool {
        false
    }

    /// Optional PGO configuration carried by [`WzOptOptimizer`].
    fn pgo_info(&self) -> (CorePgoMode, Option<&Path>) {
        (CorePgoMode::Off, None)
    }
}

/// Pluggable target code generator interface.
pub trait CodegenEmitter: Send + Sync {
    fn name(&self) -> &'static str;

    fn identity(&self) -> String {
        self.name().to_owned()
    }

    fn produces_executable_code(&self) -> bool {
        true
    }

    fn consumes_debug_vars(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String>;

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_object(&module.ir, target, opts)
    }

    fn emit_assembly(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<String, String> {
        let _ = (module, target, opts);
        Err(format!(
            "wz-mir: emitter `{}` does not support `--emit=asm`",
            self.name()
        ))
    }
}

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

/// Thin proxy optimizer delegating SSA optimization + PGO to `libwhizzler_core`.
#[derive(Debug, Default, Clone)]
pub struct WzOptOptimizer {
    pgo_mode: CorePgoMode,
    pgo_profile_path: Option<PathBuf>,
}

impl WzOptOptimizer {
    pub fn with_pgo(pgo_mode: CorePgoMode, pgo_profile_path: Option<PathBuf>) -> Self {
        Self {
            pgo_mode,
            pgo_profile_path,
        }
    }

    fn run_stage(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        stage: &str,
        threads: usize,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let lib = core_lib()?;
        let raw_ir = encode_module(module);
        let opts = serde_json::json!({
            "optimizer": "wz-opt",
            "opt_level": opt_level_str(opt_level),
            "stage": stage,
            "threads": threads.max(1),
            "use_cache": true,
            "pgo_mode": self.pgo_mode as u8,
            "pgo_profile_path": self.pgo_profile_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        });
        let out = lib.optimize_ir(&raw_ir, &opts)?;
        *module = decode_module(&out).map_err(|e| format!("WZIR decode failed: {e}"))?;
        Ok(())
    }
}

impl ModuleOptimizer for WzOptOptimizer {
    fn name(&self) -> &'static str {
        "wz-opt"
    }

    fn optimize(&self, module: &mut IrModule, opt_level: OptLevel) -> Result<(), String> {
        self.run_stage(module, opt_level, "full", 1)
    }

    fn optimize_with_cache_and_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        _cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.run_stage(module, opt_level, "full", threads)
    }

    fn optimize_pre_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        _cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.run_stage(module, opt_level, "pre_lto", threads)
    }

    fn optimize_post_lto_with_threads(
        &self,
        module: &mut IrModule,
        opt_level: OptLevel,
        _cache: Option<&ContentCache>,
        threads: usize,
    ) -> Result<(), String> {
        self.run_stage(module, opt_level, "post_lto", threads)
    }

    fn pgo_info(&self) -> (CorePgoMode, Option<&Path>) {
        (self.pgo_mode, self.pgo_profile_path.as_deref())
    }
}

pub fn no_machine_backend_message(target: &TargetSpec) -> String {
    format!(
        "wz-mir: no machine-code backend is attached for target `{target}` \
         (register a backend via `register_pipeline` or set `{EMITTER_ENV}={EMITTER_IR_ONLY}` \
         for IR-only testing)"
    )
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoMachineBackendEmitter;

impl CodegenEmitter for NoMachineBackendEmitter {
    fn name(&self) -> &'static str {
        "no-machine-backend"
    }

    fn produces_executable_code(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        _module: &IrModule,
        target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        Err(no_machine_backend_message(target))
    }
}

fn core_emit_wz_bytes(
    emitter_name: &str,
    module: &WzModule,
    target: &TargetSpec,
    opts: &EmitOptions,
) -> Result<Vec<u8>, String> {
    let lib = core_lib()?;
    let mod_bytes = encode_wz_module_wire(module)?;
    let req = serde_json::json!({
        "mode": "bytes",
        "emitter": emitter_name,
        "target": target.to_string(),
        "emit_options": opts.to_json(),
        "threads": 1,
        "patchable_o0": false,
    });
    lib.emit_object(&mod_bytes, &req)
}

fn core_emit_asm(
    emitter_name: &str,
    module: &IrModule,
    target: &TargetSpec,
    opts: &EmitOptions,
) -> Result<String, String> {
    let lib = core_lib()?;
    let wz = WzModule::from_ir("asm".to_owned(), module.clone());
    let mod_bytes = encode_wz_module_wire(&wz)?;
    let req = serde_json::json!({
        "mode": "asm",
        "emitter": emitter_name,
        "target": target.to_string(),
        "emit_options": opts.to_json(),
    });
    let bytes = lib.emit_object(&mod_bytes, &req)?;
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 asm from libwhizzler_core: {e}"))
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WzIrObjectEmitter;

impl CodegenEmitter for WzIrObjectEmitter {
    fn name(&self) -> &'static str {
        "wz-ir-obj"
    }

    fn produces_executable_code(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        let wz = WzModule::from_ir("ir_obj".to_owned(), module.clone());
        core_emit_wz_bytes("ir-only", &wz, target, opts)
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        core_emit_wz_bytes("ir-only", module, target, opts)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Arm64Emitter;

impl Arm64Emitter {
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::AArch64
            && (matches!(target.os, Os::MacOs | Os::Linux)
                || (target.os == Os::Windows && matches!(target.abi, Abi::Msvc | Abi::Gnu)))
    }
}

impl CodegenEmitter for Arm64Emitter {
    fn name(&self) -> &'static str {
        "wz-arm64"
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        let wz = WzModule::from_ir("arm64".to_owned(), module.clone());
        core_emit_wz_bytes("arm64", &wz, target, opts)
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        core_emit_wz_bytes("arm64", module, target, opts)
    }

    fn emit_assembly(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<String, String> {
        core_emit_asm("arm64", module, target, opts)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct X86_64Emitter;

impl X86_64Emitter {
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::X86_64
            && (matches!(target.os, Os::Linux | Os::MacOs)
                || (target.os == Os::Windows && matches!(target.abi, Abi::Msvc | Abi::Gnu)))
    }
}

impl CodegenEmitter for X86_64Emitter {
    fn name(&self) -> &'static str {
        "wz-x86_64"
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        let wz = WzModule::from_ir("x86_64".to_owned(), module.clone());
        core_emit_wz_bytes("x86_64", &wz, target, opts)
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        core_emit_wz_bytes("x86_64", module, target, opts)
    }

    fn emit_assembly(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<String, String> {
        core_emit_asm("x86_64", module, target, opts)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WasmEmitter;

impl WasmEmitter {
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::Wasm32 && matches!(target.os, Os::Wasi | Os::Unknown)
    }
}

impl CodegenEmitter for WasmEmitter {
    fn name(&self) -> &'static str {
        "wz-wasm"
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        let wz = WzModule::from_ir("wasm".to_owned(), module.clone());
        core_emit_wz_bytes("wasm", &wz, target, opts)
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        core_emit_wz_bytes("wasm", module, target, opts)
    }
}

pub fn default_emitter_for(
    target: &TargetSpec,
    configured: Arc<dyn CodegenEmitter>,
) -> Arc<dyn CodegenEmitter> {
    if configured.name() != "no-machine-backend" {
        return configured;
    }
    if Arm64Emitter::supports(target) {
        Arc::new(Arm64Emitter)
    } else if X86_64Emitter::supports(target) {
        Arc::new(X86_64Emitter)
    } else if WasmEmitter::supports(target) {
        Arc::new(WasmEmitter)
    } else {
        configured
    }
}

fn core_emitter_tag(emitter: &dyn CodegenEmitter) -> &'static str {
    match emitter.name() {
        "wz-arm64" => "arm64",
        "wz-x86_64" => "x86_64",
        "wz-wasm" => "wasm",
        "wz-ir-obj" => "ir-only",
        "no-machine-backend" => "none",
        _ => "auto",
    }
}

// ---------------------------------------------------------------------------
// Global Pipeline Registry & Daemon Cache Control Bridges
// ---------------------------------------------------------------------------

struct GlobalPipeline {
    optimizer: Arc<dyn ModuleOptimizer>,
    emitter: Arc<dyn CodegenEmitter>,
}

fn global_pipeline() -> &'static RwLock<GlobalPipeline> {
    static PIPELINE: OnceLock<RwLock<GlobalPipeline>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        RwLock::new(GlobalPipeline {
            optimizer: Arc::new(WzOptOptimizer::default()),
            emitter: Arc::new(NoMachineBackendEmitter),
        })
    })
}

pub fn register_pipeline(optimizer: Arc<dyn ModuleOptimizer>, emitter: Arc<dyn CodegenEmitter>) {
    if let Ok(mut guard) = global_pipeline().write() {
        guard.optimizer = optimizer;
        guard.emitter = emitter;
    }
}

pub fn registered_pipeline() -> (Arc<dyn ModuleOptimizer>, Arc<dyn CodegenEmitter>) {
    let guard = global_pipeline()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (Arc::clone(&guard.optimizer), Arc::clone(&guard.emitter))
}

static DAEMON_MODE: AtomicBool = AtomicBool::new(false);
static BACKEND_START_US: AtomicU64 = AtomicU64::new(0);
static PENDING_DIRECT_DRIVER_BASELINE: Mutex<Option<crate::delta_compile::PendingDriverBaseline>> =
    Mutex::new(None);

fn cache_ctl(req: serde_json::Value) -> Option<serde_json::Value> {
    core_lib().ok()?.cache_control(&req).ok()
}

pub fn sync_content_cache_dir(cache_dir: Option<&Path>) {
    let _ = cache_ctl(serde_json::json!({
        "op": "sync_content_cache_dir",
        "dir": cache_dir.map(|p| p.to_string_lossy().into_owned()),
    }));
}

pub fn set_daemon_mode(on: bool) {
    DAEMON_MODE.store(on, AtomicOrdering::Relaxed);
    let _ = cache_ctl(serde_json::json!({ "op": "set_daemon_mode", "on": on }));
}

pub fn publish_mono_cache() {
    let _ = cache_ctl(serde_json::json!({ "op": "publish_mono_cache" }));
}

pub fn publish_mono_cache_force() {
    let _ = cache_ctl(serde_json::json!({ "op": "publish_mono_cache_force" }));
}

pub fn enable_ram_body_cache(max_bytes: usize) {
    let _ = cache_ctl(serde_json::json!({ "op": "enable_ram_body_cache", "max_bytes": max_bytes }));
}

pub fn reset_daemon_state() {
    clear_global_rmeta_cache();
    clear_prune_cache();
    let _ = cache_ctl(serde_json::json!({ "op": "reset_daemon_state" }));
}

pub fn mono_cache_stats() -> (u64, u64, u64, u64) {
    cache_ctl(serde_json::json!({ "op": "mono_cache_stats" }))
        .map(|v| {
            (
                v["hits"].as_u64().unwrap_or(0),
                v["misses"].as_u64().unwrap_or(0),
                v["stores"].as_u64().unwrap_or(0),
                v["skips"].as_u64().unwrap_or(0),
            )
        })
        .unwrap_or((0, 0, 0, 0))
}

pub fn reset_mono_cache_stats() {
    let _ = cache_ctl(serde_json::json!({ "op": "reset_mono_cache_stats" }));
}

pub fn set_canonical_backend_image(path: PathBuf) {
    let _ = cache_ctl(serde_json::json!({
        "op": "set_canonical_backend_image",
        "path": path.to_string_lossy().into_owned(),
    }));
}

type PostCodegenTcxHook = Box<dyn for<'tcx> FnOnce(TyCtxt<'tcx>) + Send>;
static POST_CODEGEN_TCX_HOOK: Mutex<Option<PostCodegenTcxHook>> = Mutex::new(None);

pub struct PostCodegenHookGuard {
    _private: (),
}

impl PostCodegenHookGuard {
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

pub fn set_post_codegen_tcx_hook<F>(hook: F)
where
    F: for<'tcx> FnOnce(TyCtxt<'tcx>) + Send + 'static,
{
    *POST_CODEGEN_TCX_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Box::new(hook));
}

pub fn clear_post_codegen_tcx_hook() {
    let _ = POST_CODEGEN_TCX_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
}

pub fn opt_level_from_sess(sess: &Session) -> OptLevel {
    opt_level_from_rustc(sess.opts.optimize)
}

fn is_mono_cache_enabled_for(opt_level: OptLevel) -> bool {
    let flag = |k| std::env::var(k).ok().as_deref().is_some_and(wz_runtime::keyword_flag_is_on);
    if flag("WHIZZLER_DISABLE_MONO_CACHE") {
        return false;
    }
    opt_level != OptLevel::None || flag("WHIZZLER_ENABLE_MONO_CACHE")
}

// ---------------------------------------------------------------------------
// Compiler Build Identity, Incremental Mode Tag (with PGO folding!), & Cache Keys
// ---------------------------------------------------------------------------

fn hash_field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn backend_image_digest() -> Option<[u8; 32]> {
    let v = cache_ctl(serde_json::json!({ "op": "backend_image_digest" }))?;
    parse_hex32(v["digest"].as_str()?)
}

pub fn compiler_build_id(rustc_version: &str) -> Option<[u8; 32]> {
    let v = cache_ctl(serde_json::json!({
        "op": "compiler_build_id",
        "rustc_version": rustc_version,
    }))?;
    parse_hex32(v["build_id"].as_str()?)
}

/// Deterministic tag (`wz-<16hex>`) identifying the active backend image digest and
/// EVERY `WzBackendEnv` mode flag that affects emitted artifacts — including PGO mode
/// and the BLAKE3 content digest of the active `.wzpgo` profile (`TS-1602`).
pub fn incremental_mode_tag(env: &WzBackendEnv) -> Option<String> {
    let image = backend_image_digest()?;
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-incr-mode-v4");
    hash_field(&mut h, &image);
    hash_field(&mut h, &[u8::from(env.dev_lazy)]);
    hash_field(&mut h, &[u8::from(env.live_dispatch)]);
    hash_field(&mut h, &[u8::from(env.lazy_libs)]);
    hash_field(&mut h, &[u8::from(env.dev_early_cutoff)]);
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
    hash_field(&mut h, &[u8::from(env.wasm_emitter)]);

    // Fold PGO mode tag and active `.wzpgo` content digest so `-C incremental` never
    // reuses stale `.rcgu.o` WorkProducts across PGO mode/profile changes.
    let pgo_mode_byte = match env.pgo_mode {
        wz_runtime::WzPgoMode::Off => 0u8,
        wz_runtime::WzPgoMode::Record => 1u8,
        wz_runtime::WzPgoMode::Sample => 2u8,
        wz_runtime::WzPgoMode::Use => 3u8,
        wz_runtime::WzPgoMode::Auto => 4u8,
    };
    hash_field(&mut h, &[pgo_mode_byte]);
    if let Some(ref prof_path) = env.pgo_profile {
        hash_field(&mut h, b"pgo-profile");
        if let Ok(raw) = fs::read(prof_path) {
            let digest = blake3::hash(&raw);
            hash_field(&mut h, digest.as_bytes());
        } else {
            // File absent/unreadable: fold its path string so missing vs present still differs.
            hash_field(&mut h, b"missing");
            hash_field(&mut h, prof_path.to_string_lossy().as_bytes());
        }
    } else {
        hash_field(&mut h, b"no-pgo-profile");
    }

    let hex = h.finalize().to_hex();
    Some(format!("wz-{}", &hex[..16]))
}

#[path = "driver_incremental.rs"]
mod driver_incremental;
pub use driver_incremental::{incremental_dir_matches_mode, scope_incremental_dir};

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ObjectArtifactKind {
    #[default]
    NativeOnly,
    NativeWithWzir,
    LazyStubWithWzir,
}

impl ObjectArtifactKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::NativeOnly => "native",
            Self::NativeWithWzir => "native_with_wzir",
            Self::LazyStubWithWzir => "lazy_stub_with_wzir",
        }
    }
}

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

#[allow(clippy::too_many_arguments)]
pub fn object_cache_key_with_kind(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    kind: ObjectArtifactKind,
    _wzir_bytes: Option<&[u8]>,
) -> [u8; 32] {
    let mod_bytes = encode_wz_module_wire(module).unwrap_or_default();
    let op = serde_json::json!({
        "op": "object_cache_key",
        "build_id": hex32(build_id),
        "settings": settings.to_json(),
        "target": target.to_string(),
        "emitter": core_emitter_tag(emitter),
        "emit_options": opts.to_json(),
        "artifact_kind": kind.as_str(),
    });
    core_lib()
        .ok()
        .and_then(|lib| lib.lto_helper(&op, &mod_bytes).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| parse_hex32(v["key"].as_str()?))
        .unwrap_or([0u8; 32])
}

// ---------------------------------------------------------------------------
// Environment & Session Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WzLtoMode {
    Off,
    Auto,
    Thin,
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

    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Thin => "thin",
            Self::Fat => "fat",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzBackendEnv {
    pub fast_deps: bool,
    pub dev_early_cutoff: bool,
    pub rmeta_cache_mb: Option<u64>,
    pub cache_dir: Option<PathBuf>,
    pub ir_only_emitter: bool,
    pub arm64_emitter: bool,
    pub x86_64_emitter: bool,
    pub wasm_emitter: bool,
    pub lto_mode: Option<WzLtoMode>,
    pub lazy_libs: bool,
    pub dev_lazy: bool,
    pub live_dispatch: bool,
    pub pgo_mode: wz_runtime::WzPgoMode,
    pub pgo_profile: Option<PathBuf>,
    pub pgo_out: Option<PathBuf>,
}

impl Default for WzBackendEnv {
    fn default() -> Self {
        Self {
            fast_deps: true,
            dev_early_cutoff: true,
            rmeta_cache_mb: None,
            cache_dir: None,
            ir_only_emitter: false,
            arm64_emitter: false,
            x86_64_emitter: false,
            wasm_emitter: false,
            lto_mode: None,
            lazy_libs: true,
            dev_lazy: false,
            live_dispatch: false,
            pgo_mode: wz_runtime::WzPgoMode::Off,
            pgo_profile: None,
            pgo_out: None,
        }
    }
}

impl WzBackendEnv {
    pub fn parse(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let fast_deps = parse_fast_deps_env(lookup("WHIZZLER_FAST_DEPS").as_deref())?;
        let dev_early_cutoff = parse_dev_early_cutoff_env(lookup("WHIZZLER_DEV_EARLY_CUTOFF").as_deref())?;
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
        let (ir_only_emitter, arm64_emitter, x86_64_emitter, wasm_emitter) =
            match lookup(EMITTER_ENV) {
                None => (false, false, false, false),
                Some(v) if v.trim().is_empty() => (false, false, false, false),
                Some(v) if v.trim() == EMITTER_IR_ONLY => (true, false, false, false),
                Some(v) if v.trim() == EMITTER_ARM64 => (false, true, false, false),
                Some(v) if v.trim() == EMITTER_X86_64 => (false, false, true, false),
                Some(v) if v.trim() == EMITTER_WASM => (false, false, false, true),
                Some(v) => {
                    return Err(format!(
                        "invalid {EMITTER_ENV} value `{v}` (accepted values: `{EMITTER_IR_ONLY}`, \
                         `{EMITTER_ARM64}`, `{EMITTER_X86_64}`, `{EMITTER_WASM}`)"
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
        let pgo_mode = match lookup("WHIZZLER_PGO") {
            None => wz_runtime::WzPgoMode::Off,
            Some(v) => wz_runtime::WzPgoMode::parse(&v).ok_or_else(|| {
                format!(
                    "invalid WHIZZLER_PGO value `{v}` (expected `off`, `record`, `sample`, `use`, or `auto`)"
                )
            })?,
        };
        let pgo_profile = lookup("WHIZZLER_PGO_PROFILE")
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from);
        let pgo_out = lookup("WHIZZLER_PGO_OUT")
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from);
        Ok(Self {
            fast_deps,
            dev_early_cutoff,
            rmeta_cache_mb,
            cache_dir,
            ir_only_emitter,
            arm64_emitter,
            x86_64_emitter,
            wasm_emitter,
            lto_mode,
            lazy_libs,
            dev_lazy,
            // Match wz-core's live_dispatch_enabled environment predicate.
            live_dispatch: lookup("WHIZZLER_LIVE_DISPATCH")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            pgo_mode,
            pgo_profile,
            pgo_out,
        })
    }

    pub fn from_process_env() -> Result<Self, String> {
        Self::parse(|k| std::env::var(k).ok())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionCodegenSettings {
    pub rustc_version: &'static str,
    pub target_triple: String,
    pub target_cpu: String,
    pub target_features: String,
    pub reloc_model: String,
    pub code_model: String,
    pub debuginfo: String,
    pub panic_strategy: String,
    pub pgo_mode_tag: u8,
    pub pgo_profile_digest: Option<[u8; 32]>,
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
            pgo_mode_tag: 0,
            pgo_profile_digest: None,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "rustc_version": self.rustc_version,
            "target_triple": self.target_triple,
            "target_cpu": self.target_cpu,
            "target_features": self.target_features,
            "reloc_model": self.reloc_model,
            "code_model": self.code_model,
            "debuginfo": self.debuginfo,
            "panic_strategy": self.panic_strategy,
            "pgo_mode_tag": self.pgo_mode_tag,
            "pgo_profile_digest": self.pgo_profile_digest.as_ref().map(hex32),
        })
    }
}

// ---------------------------------------------------------------------------
// WzTargetMachine & WzCodegenBackend
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct WzTargetMachine {
    pub target: TargetSpec,
    pub opt_level: OptLevel,
    pub pic: bool,
    pub emit_debug: bool,
    pub strip_local_symbols: bool,
    pub macho_platform: Option<u32>,
    pub macho_min_os: Option<(u16, u8, u8)>,
    pub is_lto: bool,
    pub codegen_units: usize,
    pub remaining_cgus: Arc<AtomicUsize>,
    pub lto_mode: Option<WzLtoMode>,
    pub lazy_rlib: bool,
    pub embed_wzir: bool,
    pub defer_local_codegen: bool,
    pub patchable_o0: bool,
    pub optimizer: Arc<dyn ModuleOptimizer>,
    pub emitter: Arc<dyn CodegenEmitter>,
    pub settings: SessionCodegenSettings,
}

pub(crate) fn is_external_cargo_dep_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let normalized = s.replace('\\', "/");
    normalized.contains("/.cargo/registry/src/")
        || normalized.contains("/cargo/registry/src/")
        || normalized.contains("/.cargo/git/checkouts/")
        || normalized.contains("/cargo/git/checkouts/")
}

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
        #[cfg(wz_rustc_1_101_plus)]
        rustc_session::config::Input::DocTestStr { file, .. } => Some(file.as_path()),
        rustc_session::config::Input::Str { .. } => None,
    };
    let is_executable = sess.opts.crate_types.contains(&CrateType::Executable);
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
            .field("optimizer", &self.optimizer.name())
            .field("emitter", &self.emitter.identity())
            .finish()
    }
}

mod emit_options;

impl WzTargetMachine {
    pub fn from_session(
        sess: &Session,
        optimizer: Arc<dyn ModuleOptimizer>,
        emitter: Arc<dyn CodegenEmitter>,
    ) -> Self {
        let target = target_spec_from_sess(sess);
        let macho_platform = match (&sess.target.os, &sess.target.env) {
            (rustc_target::spec::Os::IOs, rustc_target::spec::Env::Sim) => Some(7),
            (rustc_target::spec::Os::IOs, rustc_target::spec::Env::MacAbi) => Some(6),
            (rustc_target::spec::Os::IOs, _) => Some(2),
            _ => None,
        };
        let macho_min_os = macho_platform.map(|_| {
            let version = sess.apple_deployment_target();
            (version.major, version.minor, version.patch)
        });
        let emitter = default_emitter_for(&target, emitter);
        let codegen_units = sess.opts.cg.codegen_units.unwrap_or(16).max(1);
        Self {
            target,
            macho_platform,
            macho_min_os,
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

    pub fn with_lto_policy(
        mut self,
        sess: &Session,
        env: &WzBackendEnv,
        is_pure_rlib: bool,
        has_rlib: bool,
    ) -> Self {
        let opt_on = self.opt_level != OptLevel::None;
        let lto_active = matches!(env.lto_mode, Some(WzLtoMode::Auto | WzLtoMode::Thin | WzLtoMode::Fat));
        let exec_emitter = self.emitter.produces_executable_code();
        let should_link = sess.opts.output_types.should_link();
        let explicit_obj = sess.opts.output_types.contains_key(&OutputType::Object);
        let save_temps = sess.opts.cg.save_temps;
        let cross_crate_lto = matches!(sess.lto(), rustc_session::config::Lto::Thin | rustc_session::config::Lto::Fat);
        let is_proc_macro = sess.opts.crate_types.contains(&CrateType::ProcMacro);
        let dev_lazy = crate::lto::effective_dev_lazy(
            env.dev_lazy,
            env.lto_mode.is_none(),
            is_proc_macro,
            sess.opts.crate_name.as_deref().unwrap_or(""),
        );
        self.lto_mode = env.lto_mode;
        self.lazy_rlib = exec_emitter && is_pure_rlib && env.lazy_libs && ((opt_on && lto_active) || dev_lazy);
        self.embed_wzir = exec_emitter && (is_pure_rlib || has_rlib) && ((opt_on && lto_active) || dev_lazy || cross_crate_lto);
        self.defer_local_codegen = exec_emitter
            && !is_pure_rlib
            && !has_rlib
            && !is_proc_macro
            && should_link
            && !explicit_obj
            && !save_temps
            && !cross_crate_lto
            && opt_on
            && lto_active;
        self
    }

    fn to_core_json(&self) -> serde_json::Value {
        let (pgo_mode, pgo_path) = self.optimizer.pgo_info();
        serde_json::json!({
            "target": self.target.to_string(),
            "opt_level": opt_level_str(self.opt_level),
            "pic": self.pic,
            "emit_debug": self.emit_debug,
            "strip_local_symbols": self.strip_local_symbols,
            "macho_platform": self.macho_platform,
            "macho_min_os": self.macho_min_os,
            "is_lto": self.is_lto,
            "codegen_units": self.codegen_units,
            "embed_wzir": self.embed_wzir,
            "lazy_rlib": self.lazy_rlib,
            "defer_local_codegen": self.defer_local_codegen,
            "patchable_o0": self.patchable_o0,
            "optimizer": self.optimizer.name(),
            "emitter": core_emitter_tag(self.emitter.as_ref()),
            "pgo_mode": pgo_mode as u8,
            "pgo_profile_path": pgo_path.map(|p| p.to_string_lossy().into_owned()),
            "settings": self.settings.to_json(),
        })
    }

    pub fn optimize_module(&self, module: &mut WzModule, opt_level: OptLevel) -> Result<(), String> {
        self.optimize_module_with_threads(module, opt_level, 1)
    }

    pub fn optimize_module_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer
                .optimize_with_cache_and_threads(ir, opt_level, None, threads)
        });
        if !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    pub fn optimize_module_pre_lto_with_threads(
        &self,
        module: &mut WzModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        if opt_level == OptLevel::None {
            return Ok(());
        }
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer
                .optimize_pre_lto_with_threads(ir, opt_level, None, threads)
        });
        module.pre_lto_only = true;
        if !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    fn run_opt_preserving_fn_meta(
        module: &mut WzModule,
        run: impl FnOnce(&mut IrModule) -> Result<(), String>,
    ) -> Result<(), String> {
        crate::win_dll::run_opt_preserving_fn_meta(module, run)
    }
}

/// Top-level Clean-Room Whizzler v2 `rustc_codegen_ssa` backend.
#[derive(Clone)]
pub struct WzCodegenBackend {
    optimizer: IntoDynSyncSend<Arc<dyn ModuleOptimizer>>,
    emitter: IntoDynSyncSend<Arc<RwLock<Arc<dyn CodegenEmitter>>>>,
    env: IntoDynSyncSend<Arc<RwLock<WzBackendEnv>>>,
    remaining_cgus: IntoDynSyncSend<Arc<AtomicUsize>>,
    dispatched_cgus: IntoDynSyncSend<Arc<AtomicUsize>>,
}

impl Default for WzCodegenBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl WzCodegenBackend {
    pub fn new() -> Self {
        let guard = global_pipeline().read().unwrap_or_else(|e| e.into_inner());
        Self::with_pipeline(Arc::clone(&guard.optimizer), Arc::clone(&guard.emitter))
    }

    pub fn with_pipeline(
        optimizer: Arc<dyn ModuleOptimizer>,
        emitter: Arc<dyn CodegenEmitter>,
    ) -> Self {
        Self {
            optimizer: IntoDynSyncSend(optimizer),
            emitter: IntoDynSyncSend(Arc::new(RwLock::new(emitter))),
            env: IntoDynSyncSend(Arc::new(RwLock::new(WzBackendEnv::default()))),
            remaining_cgus: IntoDynSyncSend(Arc::new(AtomicUsize::new(1))),
            dispatched_cgus: IntoDynSyncSend(Arc::new(AtomicUsize::new(0))),
        }
    }

    pub fn env(&self) -> WzBackendEnv {
        self.env
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn current_emitter(&self) -> Arc<dyn CodegenEmitter> {
        Arc::clone(&self.emitter.0.read().unwrap_or_else(|e| e.into_inner()))
    }

    #[inline]
    pub(crate) fn record_dispatched_cgu(&self) {
        self.dispatched_cgus.0.fetch_add(1, AtomicOrdering::AcqRel);
    }

    pub fn emitter_identity(&self) -> String {
        self.current_emitter().identity()
    }

    pub fn make_target_machine(&self, sess: &Session) -> WzTargetMachine {
        let env = self.env();
        let opt_level = opt_level_from_sess(sess);
        let pgo = crate::pgo::resolve_pgo_from_session(
            sess,
            opt_level,
            env.pgo_mode,
            env.pgo_profile.as_ref(),
        )
        .unwrap_or_else(|e| sess.dcx().fatal(format!("wz-mir PGO: {e}")));
        let optimizer: Arc<dyn ModuleOptimizer> =
            if pgo.mode != CorePgoMode::Off && self.optimizer.0.name() == "wz-opt" {
                Arc::new(WzOptOptimizer::with_pgo(pgo.mode, pgo.profile_path.clone()))
            } else {
                Arc::clone(&self.optimizer.0)
            };
        let mut tm = WzTargetMachine::from_session(sess, optimizer, self.current_emitter());
        tm.settings.pgo_mode_tag = pgo.cache_key_mode_tag();
        tm.settings.pgo_profile_digest = pgo.profile_digest;
        tm
    }

    pub fn make_target_machine_for_crate(&self, sess: &Session, is_pure_rlib: bool, has_rlib: bool) -> WzTargetMachine {
        let env = self.env();
        let mut tm = self.make_target_machine(sess).with_lto_policy(sess, &env, is_pure_rlib, has_rlib);
        tm.remaining_cgus = Arc::clone(&self.remaining_cgus.0);
        tm
    }

    fn init_inner(&self, sess: &BackendInitSession) {
        if sess.opts.cg.instrument_coverage() != InstrumentCoverage::No {
            sess.dcx().fatal(COVERAGE_UNSUPPORTED_MSG);
        }
        // Fail closed eagerly if `libwhizzler_core` is missing or ABI-mismatched!
        if let Err(e) = core_lib() {
            sess.dcx().fatal(format!("wz-mir: {e}"));
        }
        let env = WzBackendEnv::from_process_env()
            .unwrap_or_else(|e| sess.dcx().fatal(format!("wz-mir: {e}")));
        let target = target_spec_from_rustc(&sess.target);
        if is_mono_cache_enabled_for(opt_level_from_rustc(sess.opts.optimize)) {
            sync_content_cache_dir(env.cache_dir.as_deref());
        }
        let chosen: Arc<dyn CodegenEmitter> = if env.ir_only_emitter {
            Arc::new(WzIrObjectEmitter)
        } else if env.arm64_emitter {
            if !Arm64Emitter::supports(&target) {
                sess.dcx().fatal(format!(
                    "wz-mir: {EMITTER_ENV}={EMITTER_ARM64} requires an aarch64 macOS, Linux, or Windows MSVC target (got `{target}`)"
                ));
            }
            Arc::new(Arm64Emitter)
        } else if env.x86_64_emitter {
            if !X86_64Emitter::supports(&target) {
                sess.dcx().fatal(format!(
                    "wz-mir: {EMITTER_ENV}={EMITTER_X86_64} requires an x86_64 Windows MSVC, Linux, or macOS target (got `{target}`)"
                ));
            }
            Arc::new(X86_64Emitter)
        } else if env.wasm_emitter {
            if !WasmEmitter::supports(&target) {
                sess.dcx().fatal(format!(
                    "wz-mir: {EMITTER_ENV}={EMITTER_WASM} requires a wasm32-wasip1 or wasm32-unknown-unknown target (got `{target}`)"
                ));
            }
            Arc::new(WasmEmitter)
        } else {
            default_emitter_for(&target, self.current_emitter())
        };
        *self.emitter.0.write().unwrap_or_else(|e| e.into_inner()) = chosen;
        *self.env.0.write().unwrap_or_else(|e| e.into_inner()) = env;
    }
}

impl CodegenBackend for WzCodegenBackend {
    fn name(&self) -> &'static str {
        "whizzler_v2"
    }

    #[cfg(wz_has_codegen_backend_init)]
    fn init(&mut self, sess: &BackendInitSession) -> CodegenBackendInit {
        self.init_inner(sess);
        CodegenBackendInit::default()
    }

    #[cfg(not(wz_has_codegen_backend_init))]
    fn init(&self, sess: &BackendInitSession) {
        self.init_inner(sess);
    }

    fn target_config(&self, sess: &BackendInitSession) -> TargetConfig {
        let target_spec = target_spec_from_rustc(&sess.target);
        let f16_f128 = matches!(target_spec.arch, wz_target::Arch::X86_64 | wz_target::Arch::AArch64 | wz_target::Arch::Wasm32);
        TargetConfig {
            internal_target_features: driver_cpu::compute_enabled_target_features(sess),
            has_reliable_f16: f16_f128,
            has_reliable_f16_math: f16_f128,
            #[cfg(wz_rustc_1_100_plus)]
            has_reliable_f16b: false,
            has_reliable_f128: f16_f128,
            has_reliable_f128_math: target_spec.has_reliable_f128_math(),
        }
    }

    fn metadata_loader(&self) -> Box<MetadataLoaderDyn> {
        if DAEMON_MODE.load(AtomicOrdering::Relaxed) { Box::new(CachingMetadataLoader::global()) } else { Box::new(DefaultMetadataLoader) }
    }

    fn provide(&self, providers: &mut Providers) {
        let env = self.env();
        install_fast_deps_providers(providers, env.fast_deps);
        install_dev_cutoff_providers(providers, env.dev_early_cutoff);
    }

    fn target_cpu(&self, sess: &Session) -> String {
        sess.opts.cg.target_cpu.clone().unwrap_or_else(|| sess.target.cpu.to_string())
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
        crate::test_graph::emit_test_graph_if_applicable(tcx);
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
        let emitter = self.current_emitter();
        let env = self.env();
        if !emitter.produces_executable_code() && outputs.outputs.should_link() {
            let refused = non_rlib_crate_types(&crate_info.crate_types);
            if !refused.is_empty() {
                remove_refused_link_temps(sess, &compiled_modules);
                sess.dcx().fatal(format!(
                    "wz-mir: emitter `{}` writes IR-only skeleton objects without machine \
                     code; refusing to link {refused:?} output(s). Only `rlib` is permitted.",
                    emitter.name()
                ));
            }
        }
        let krate = crate_info.local_crate_name.as_str().to_owned();
        let lto_start_us = crate::timings::epoch_micros();
        let is_pure_rlib = !sess.opts.test && non_rlib_crate_types(&crate_info.crate_types).is_empty();
        let mixed_rlib = crate::lto::mixed_rlib_needs_isolation(&crate_info.crate_types, sess.opts.test);
        let mut temp_archives: Vec<PathBuf> = Vec::new();
        if !is_pure_rlib && outputs.outputs.should_link() {
            let any_lazy_rlib = || {
                crate_info.used_crates.iter().any(|&cnum| {
                    crate_info
                        .used_crate_source
                        .get(&cnum)
                        .and_then(|src| src.rlib.as_ref())
                        .is_some_and(|path| crate::lto::rlib_contains_lazy_stub(path))
                })
            };
            let has_lazy_rlib = (mixed_rlib || env.lto_mode == Some(WzLtoMode::Off)) && any_lazy_rlib();
            if !mixed_rlib
                && matches!(sess.lto(), rustc_session::config::Lto::Fat | rustc_session::config::Lto::Thin)
                && !sess.opts.cg.linker_plugin_lto.enabled()
                && !has_lazy_rlib
            {
                let absorb_upstream = env.lto_mode != Some(WzLtoMode::Off);
                for &cnum in &crate_info.used_crates {
                    let absorbed = absorb_upstream
                        && crate_info
                            .used_crate_source
                            .get(&cnum)
                            .and_then(|src| src.rlib.as_ref())
                            .is_some_and(|path| crate::lto::rlib_contains_wzir(path));
                    if !absorbed {
                        crate_info.is_no_builtins.insert(cnum);
                    }
                }
            } else if (mixed_rlib && has_lazy_rlib)
                || (!mixed_rlib
                    && crate::lto::should_run_cross_crate_lto(
                        env.lto_mode.is_some(),
                        env.dev_lazy,
                        crate_info.crate_types.contains(&CrateType::ProcMacro),
                        &krate,
                        any_lazy_rlib,
                    ))
            {
                let tm = self.make_target_machine(sess);
                if let Err(e) = materialize_cross_crate_lto_ffi(
                    sess, &tm, env.lto_mode, mixed_rlib, &mut compiled_modules, &mut crate_info, outputs, &mut temp_archives,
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
        struct TempArchiveGuard {
            paths: Vec<PathBuf>,
            save_temps: bool,
        }
        impl Drop for TempArchiveGuard {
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

enum WzOngoingCodegen {
    Ssa(OngoingCodegen<WzCodegenBackend>),
    ParallelFused(crate::parallel_cgu::ParallelFusedCodegen),
}

fn remove_refused_link_temps(sess: &Session, compiled_modules: &CompiledModules) {
    if sess.opts.cg.save_temps {
        return;
    }
    for cm in &compiled_modules.modules {
        if let Some(ref p) = cm.object {
            ensure_removed(sess.dcx(), p);
        }
    }
    if let Some(ref alloc) = compiled_modules.allocator_module
        && let Some(ref p) = alloc.object
    {
        ensure_removed(sess.dcx(), p);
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

    #[cfg(wz_rustc_1_100_plus)]
    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        self.compile_codegen_unit_inner(tcx, cgu_name)
    }

    #[cfg(not(wz_rustc_1_100_plus))]
    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        self.compile_codegen_unit_inner(tcx, cgu_name)
    }
}

impl WzCodegenBackend {
    fn compile_codegen_unit_inner(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
    ) -> (ModuleCodegen<WzModule>, u64) {
        self.dispatched_cgus.0.fetch_add(1, AtomicOrdering::AcqRel);
        let t_mir = crate::timings::opt_time_enabled().then(std::time::Instant::now);
        let env = self.env();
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
                .is_some_and(|dir| incremental_dir_matches_mode(dir, &env));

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
            crate::timings::print_stage_time(
                "stage:mir_lower",
                t_mir.elapsed(),
                module_codegen.module_llvm.ir.functions.len(),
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

    let record_ir_dbg_anchors = tcx.sess.opts.debuginfo != DebugInfo::None
        && (opt_level_from_rustc(tcx.sess.opts.optimize) == OptLevel::None
            || backend.optimizer.0.preserves_inst_ids());
    let target = target_spec_from_sess(tcx.sess);
    let line_tables_only = !default_emitter_for(&target, backend.current_emitter())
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

    maybe_create_entry_wrapper::<WzBuilder<'_, '_>>(&cx, cgu);

    let is_pure_rlib = !tcx.sess.opts.test
        && !tcx.crate_types().is_empty()
        && non_rlib_crate_types(tcx.crate_types()).is_empty();
    let has_rlib = crate::lto::has_rlib_crate_type(tcx.crate_types(), tcx.sess.opts.test);
    let module = cx
        .finalize()
        .with_target_machine(backend.make_target_machine_for_crate(tcx.sess, is_pure_rlib, has_rlib));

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

pub fn emit_lazy_stub_object(
    module_name: &str,
    target: &TargetSpec,
    wzlt_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let lib = core_lib()?;
    let req = serde_json::json!({
        "mode": "lazy_stub",
        "module_name": module_name,
        "target": target.to_string(),
    });
    lib.emit_object(wzlt_bytes, &req)
}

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
    _wzir_bytes: Option<&[u8]>,
) -> Result<CompiledModule, String> {
    emit_module_artifacts_via_core(
        output_filenames,
        module,
        kind,
        flags,
        tm,
        opts,
        Some(threads),
        artifact_kind,
        false,
    )
}

fn is_builtin_core_emitter(name: &str) -> bool {
    matches!(
        name,
        "wz-arm64" | "wz-x86_64" | "wz-wasm" | "wz-ir-obj" | "no-machine-backend"
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_module_artifacts_via_core(
    output_filenames: &OutputFilenames,
    module: &mut WzModule,
    kind: ModuleKind,
    flags: EmitArtifactFlags,
    tm: &WzTargetMachine,
    opts: &EmitOptions,
    explicit_threads: Option<usize>,
    artifact_kind: ObjectArtifactKind,
    finish_post_lto: bool,
) -> Result<CompiledModule, String> {
    let ir_path = flags
        .emit_ir
        .then(|| output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, &module.name));
    let bc_path = (flags.emit_bc || flags.emit_obj == EmitObj::Bitcode)
        .then(|| output_filenames.temp_path_for_cgu(OutputType::Bitcode, &module.name));
    let asm_path = flags
        .emit_asm
        .then(|| output_filenames.temp_path_for_cgu(OutputType::Assembly, &module.name));
    let obj_path = matches!(flags.emit_obj, EmitObj::ObjectCode(_))
        .then(|| output_filenames.temp_path_for_cgu(OutputType::Object, &module.name));

    if !is_builtin_core_emitter(tm.emitter.name()) {
        if finish_post_lto
            && artifact_kind != ObjectArtifactKind::LazyStubWithWzir
            && opts.opt_level != OptLevel::None
        {
            tm.optimize_module_with_threads(module, opts.opt_level, explicit_threads.unwrap_or(1))?;
        }
        if let Some(ref p) = ir_path {
            fs::write(p, wz_ir::print_module(&module.ir))
                .map_err(|e| format!("failed to write IR `{}`: {e}", p.display()))?;
        }
        if let Some(ref p) = bc_path {
            let wzlt = crate::pre_lto::encode_wzlt_bundle_full(module, false)?;
            fs::write(p, wzlt)
                .map_err(|e| format!("failed to write bitcode `{}`: {e}", p.display()))?;
        }
        if let Some(ref p) = asm_path {
            let asm = tm.emitter.emit_assembly(&module.ir, &tm.target, opts)?;
            fs::write(p, asm)
                .map_err(|e| format!("failed to write asm `{}`: {e}", p.display()))?;
        }
        if let Some(ref p) = obj_path {
            let bytes = tm.emitter.emit_wz_object(module, &tm.target, opts)?;
            fs::write(p, bytes)
                .map_err(|e| format!("failed to write object `{}`: {e}", p.display()))?;
        }
        return Ok(make_compiled_module(
            module.name.clone(),
            kind,
            obj_path,
            None,
            bc_path,
            asm_path,
            ir_path,
        ));
    }

    let lib = core_lib()?;
    let mod_bytes = encode_wz_module_wire(module)?;
    let req = serde_json::json!({
        "mode": "artifacts",
        "tm": tm.to_core_json(),
        "emit_options": opts.to_json(),
        "artifact_kind": artifact_kind.as_str(),
        "remaining_cgus": tm.remaining_cgus(),
        "threads": explicit_threads,
        "finish_post_lto": finish_post_lto,
        "paths": {
            "ir_path": ir_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "bc_path": bc_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "asm_path": asm_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "obj_path": obj_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        }
    });
    let _ = lib.emit_object(&mod_bytes, &req)?;

    Ok(make_compiled_module(
        module.name.clone(),
        kind,
        obj_path,
        None,
        bc_path,
        asm_path,
        ir_path,
    ))
}

#[allow(clippy::too_many_arguments)]
fn materialize_cross_crate_lto_ffi(
    sess: &Session,
    tm: &WzTargetMachine,
    lto_mode_opt: Option<WzLtoMode>,
    preserve_rlib_isolation: bool,
    compiled_modules: &mut CompiledModules,
    crate_info: &mut CrateInfo,
    outputs: &OutputFilenames,
    temp_archives: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let lib = core_lib()?;
    let krate = crate_info.local_crate_name.as_str().to_owned();
    let local_objects: Vec<serde_json::Value> = compiled_modules
        .modules
        .iter()
        .enumerate()
        .filter_map(|(idx, cm)| {
            if cm.kind != ModuleKind::Regular {
                return None;
            }
            let path = cm.object.as_ref()?;
            Some(serde_json::json!({
                "idx": idx,
                "name": cm.name,
                "path": path.to_string_lossy().into_owned(),
            }))
        })
        .collect();

    let rlibs: Vec<serde_json::Value> = crate_info
        .used_crates
        .iter()
        .filter_map(|&cnum| {
            let path = crate_info.used_crate_source.get(&cnum)?.rlib.as_ref()?;
            Some(serde_json::json!({
                "cnum": cnum.as_u32(),
                "path": path.to_string_lossy().into_owned(),
            }))
        })
        .collect();

    let mut exported_symbols: Vec<String> = Vec::new();
    let mut linked_symbols: Vec<String> = Vec::new();
    for &ct in &crate_info.crate_types {
        if let Some(exports) = crate_info.exported_symbols.get(&ct) {
            for sym in exports {
                exported_symbols.push(sym.name.clone());
                if let Some(ref ln) = sym.link_name {
                    exported_symbols.push(ln.clone());
                }
            }
        }
        if let Some(linked) = crate_info.linked_symbols.get(&ct) {
            for (name, _) in linked {
                linked_symbols.push(name.clone());
            }
        }
    }

    let is_pure_exe = !crate_info.crate_types.is_empty()
        && crate_info
            .crate_types
            .iter()
            .all(|ct| *ct == CrateType::Executable);
    let obj_path_template = outputs
        .temp_path_for_cgu(OutputType::Object, "__WZ_PART__")
        .to_string_lossy()
        .into_owned();
    let rlib_path_template = outputs
        .temp_path_for_cgu(OutputType::Object, "__WZ_PART__")
        .with_extension("rlib")
        .to_string_lossy()
        .into_owned();

    let op = serde_json::json!({
        "op": "materialize_cross_crate_lto",
        "crate_name": krate,
        "is_pure_exe": is_pure_exe,
        "preserve_rlib_isolation": preserve_rlib_isolation,
        "lto_mode": lto_mode_opt.map(WzLtoMode::as_str),
        "tm": tm.to_core_json(),
        "local_objects": local_objects,
        "allocator_object": compiled_modules
            .allocator_module
            .as_ref()
            .and_then(|a| a.object.as_ref())
            .map(|p| p.to_string_lossy().into_owned()),
        "rlibs": rlibs,
        "exported_symbols_for_lto": crate_info.exported_symbols_for_lto,
        "exported_symbols": exported_symbols,
        "linked_symbols": linked_symbols,
        "obj_path_template": obj_path_template,
        "rlib_path_template": rlib_path_template,
    });

    let resp_bytes = lib.lto_helper(&op, &[])?;
    let resp: serde_json::Value = serde_json::from_slice(&resp_bytes)
        .map_err(|e| format!("invalid materialize_cross_crate_lto JSON: {e}"))?;

    if let Some(arr) = resp["temp_archives"].as_array() {
        for p in arr.iter().filter_map(|v| v.as_str()) {
            temp_archives.push(PathBuf::from(p));
        }
    }
    if let Some(arr) = resp["replaced_rlibs"].as_array() {
        for item in arr {
            let Some(cnum_u32) = item["cnum"].as_u64().map(|x| x as u32) else {
                continue;
            };
            let cnum = rustc_hir::def_id::CrateNum::from_u32(cnum_u32);
            if let Some(src) = crate_info.used_crate_source.get_mut(&cnum) {
                Arc::make_mut(src).rlib = item["path"].as_str().map(PathBuf::from);
            }
        }
    }

    let replaced_local: HashSet<usize> = resp["replaced_local_indices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_u64().map(|x| x as usize))
        .collect();
    let emitted: Vec<CompiledModule> = resp["emitted_partitions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| {
            Some(make_compiled_module(
                item["name"].as_str()?.to_owned(),
                ModuleKind::Regular,
                Some(PathBuf::from(item["object_path"].as_str()?)),
                None,
                None,
                None,
                None,
            ))
        })
        .collect();

    if !replaced_local.is_empty() {
        let mut kept = Vec::with_capacity(compiled_modules.modules.len() + emitted.len());
        for (idx, cm) in compiled_modules.modules.drain(..).enumerate() {
            if replaced_local.contains(&idx) {
                if !sess.opts.cg.save_temps
                    && let Some(ref p) = cm.object
                {
                    ensure_removed(sess.dcx(), p);
                }
            } else {
                kept.push(cm);
            }
        }
        kept.extend(emitted);
        compiled_modules.modules = kept;
    } else {
        compiled_modules.modules.extend(emitted);
    }

    Ok(())
}

fn module_target_machine(module: &WzModule, shared_emitter: &SharedEmitter) -> WzTargetMachine {
    match &module.target_machine {
        Some(tm) => tm.clone(),
        None => emit_shared_fatal(
            shared_emitter,
            "wz-mir internal error: WzModule missing target_machine",
        ),
    }
}

fn config_opt_level(config: &ModuleConfig) -> OptLevel {
    config
        .opt_level
        .map(opt_level_from_rustc)
        .unwrap_or(OptLevel::None)
}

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

fn append_framed_lto_entry(blob: &mut Vec<u8>, kind: u8, name: &str, data: &[u8]) {
    blob.push(kind);
    blob.extend_from_slice(&(name.len() as u32).to_le_bytes());
    blob.extend_from_slice(name.as_bytes());
    blob.extend_from_slice(&(data.len() as u32).to_le_bytes());
    blob.extend_from_slice(data);
}

impl WriteBackendMethods for WzCodegenBackend {
    type Module = WzModule;
    type TargetMachine = WzTargetMachine;
    type ModuleBuffer = WzModuleBuffer;
    type ThinData = WzThinData;

    #[cfg(wz_rustc_1_102_plus)]
    fn target_machine_factory(&self, sess: &Session) -> TargetMachineFactoryFn<Self> {
        self.make_tm_factory_inner(sess)
    }

    #[cfg(any(wz_rustc_1_100, wz_rustc_1_101))]
    fn target_machine_factory(
        &self,
        sess: &Session,
        _opt_level: rustc_session::config::OptLevel,
    ) -> TargetMachineFactoryFn<Self> {
        self.make_tm_factory_inner(sess)
    }

    #[cfg(wz_rustc_1_99)]
    fn target_machine_factory(
        &self,
        sess: &Session,
        _opt_level: rustc_session::config::OptLevel,
        _target_features: &[String],
    ) -> TargetMachineFactoryFn<Self> {
        self.make_tm_factory_inner(sess)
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
            module.module_llvm.pre_lto_only = true;
            return;
        }
        if opt_level == OptLevel::None {
            return;
        }
        let use_pre_lto = tm.is_lto
            || (module.kind == ModuleKind::Regular
                && module.module_llvm.ir.global_asm.is_empty()
                && tm.embed_wzir);
        let res = if use_pre_lto {
            tm.optimize_module_pre_lto_with_threads(&mut module.module_llvm, opt_level, 1)
        } else {
            tm.optimize_module_with_threads(&mut module.module_llvm, opt_level, 1)
        };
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
        let finish_post_lto = artifact_kind != ObjectArtifactKind::LazyStubWithWzir
            && module.module_llvm.pre_lto_only
            && opt_level != OptLevel::None;
        let opts = tm.emit_options(opt_level);
        emit_module_artifacts_via_core(
            &cgcx.output_filenames,
            &mut module.module_llvm,
            module.kind,
            EmitArtifactFlags::from_module_config(config),
            &tm,
            &opts,
            None,
            artifact_kind,
            finish_post_lto,
        )
        .unwrap_or_else(|e| emit_shared_fatal(shared_emitter, e))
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
        let target = honor_fixed_x18(target_spec_from_cgcx(
            &cgcx.target_arch, cgcx.target_is_like_darwin, cgcx.is_pe_coff, Some(sess.target.llvm_target.as_ref()),
        ), sess);
        let mut blob = Vec::new();
        blob.extend_from_slice(&(modules.len() as u32).to_le_bytes());
        for input in modules {
            match input {
                FatLtoInput::InMemory(mc) => {
                    let wire = encode_wz_module_wire(&mc.module_llvm)
                        .unwrap_or_else(|e| emit_shared_fatal(shared_emitter, e));
                    append_framed_lto_entry(&mut blob, 0, &mc.module_llvm.name, &wire);
                }
                FatLtoInput::Serialized { bitcode_path, .. } => {
                    let p = bitcode_path.to_string_lossy().into_owned();
                    append_framed_lto_entry(&mut blob, 1, "fat_bc", p.as_bytes());
                }
            }
        }
        let flags = EmitArtifactFlags::from_module_config(&cgcx.module_config);
        let name = "lto.fat".to_owned();
        let ir_path = flags
            .emit_ir
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, &name));
        let bc_path = (flags.emit_bc || flags.emit_obj == EmitObj::Bitcode)
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Bitcode, &name));
        let asm_path = flags
            .emit_asm
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Assembly, &name));
        let obj_path = matches!(flags.emit_obj, EmitObj::ObjectCode(_))
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Object, &name));

        let op = serde_json::json!({
            "op": "run_fat_lto",
            "target": target.to_string(),
            "tm": tm.to_core_json(),
            "exported_symbols_for_lto": exported_symbols_for_lto,
            "linked_rlibs": each_linked_rlib_for_lto.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
            "paths": {
                "ir_path": ir_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "bc_path": bc_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "asm_path": asm_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "obj_path": obj_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            }
        });
        let lib = core_lib().unwrap_or_else(|e| emit_shared_fatal(shared_emitter, e));
        if let Err(e) = lib.lto_helper(&op, &blob) {
            emit_shared_fatal(shared_emitter, format!("FatLTO failed: {e}"));
        }
        make_compiled_module(
            name,
            ModuleKind::Regular,
            obj_path,
            None,
            bc_path,
            asm_path,
            ir_path,
        )
    }

    #[cfg(wz_rustc_1_101_plus)]
    fn run_thin_lto(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        _incr_comp_session: Option<&ThinLtoIncrCompSession>,
        dcx: DiagCtxtHandle<'_>,
        exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        Self::run_thin_lto_inner(
            cgcx,
            prof,
            dcx,
            exported_symbols_for_lto,
            each_linked_rlib_for_lto,
            modules,
        )
    }

    #[cfg(not(wz_rustc_1_101_plus))]
    fn run_thin_lto(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        dcx: DiagCtxtHandle<'_>,
        exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        Self::run_thin_lto_inner(
            cgcx,
            prof,
            dcx,
            exported_symbols_for_lto,
            each_linked_rlib_for_lto,
            modules,
        )
    }

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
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
        let flags = EmitArtifactFlags::from_module_config(&cgcx.module_config);
        let ir_path = flags
            .emit_ir
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, &name));
        let bc_path = (flags.emit_bc || flags.emit_obj == EmitObj::Bitcode)
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Bitcode, &name));
        let asm_path = flags
            .emit_asm
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Assembly, &name));
        let obj_path = matches!(flags.emit_obj, EmitObj::ObjectCode(_))
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Object, &name));

        let opts = serde_json::json!({
            "opt_level": opt_level_str(opt_level),
            "tm": tm.to_core_json(),
            "paths": {
                "ir_path": ir_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "bc_path": bc_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "asm_path": asm_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "obj_path": obj_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            }
        });
        let lib = core_lib().unwrap_or_else(|e| emit_shared_fatal(shared_emitter, e));
        if let Err(e) = lib.thin_session_codegen(thin.shared.data.raw_handle(), thin.idx, &opts) {
            emit_shared_fatal(shared_emitter, format!("ThinLTO codegen failed for `{name}`: {e}"));
        }
        make_compiled_module(
            name,
            ModuleKind::Regular,
            obj_path,
            None,
            bc_path,
            asm_path,
            ir_path,
        )
    }
}

impl WzCodegenBackend {
    fn make_tm_factory_inner(&self, sess: &Session) -> TargetMachineFactoryFn<Self> {
        let is_pure_rlib = !sess.opts.test
            && !sess.opts.crate_types.is_empty()
            && non_rlib_crate_types(&sess.opts.crate_types).is_empty();
        let has_rlib = crate::lto::has_rlib_crate_type(&sess.opts.crate_types, sess.opts.test);
        let tm = self.make_target_machine_for_crate(sess, is_pure_rlib, has_rlib);
        Arc::new(move |_dcx: DiagCtxtHandle<'_>, _cfg: TargetMachineFactoryConfig| tm.clone())
    }

    fn run_thin_lto_inner(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        dcx: DiagCtxtHandle<'_>,
        exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        let mut serialized_modules = Vec::with_capacity(modules.len());
        let mut blob = Vec::new();
        blob.extend_from_slice(&(modules.len() as u32).to_le_bytes());

        for input in modules {
            let (name, sm) = match input {
                ThinLtoInput::Red { name, buffer } => (name, buffer),
                ThinLtoInput::Green { wp, bitcode_path } => {
                    (wp.cgu_name, SerializedModule::from_file(&bitcode_path))
                }
            };
            match &sm {
                SerializedModule::Local(buf) => {
                    if let Some(live) = buf.live_module() {
                        let wire = encode_wz_module_wire(live)
                            .unwrap_or_else(|e| dcx.fatal(format!("ThinLTO encode failed: {e}")));
                        append_framed_lto_entry(&mut blob, 0, &name, &wire);
                    } else {
                        append_framed_lto_entry(&mut blob, 2, &name, buf.data());
                    }
                }
                _ => {
                    append_framed_lto_entry(&mut blob, 2, &name, sm.data());
                }
            }
            serialized_modules.push(sm);
        }

        let absorb_rlibs = cgcx.lto == rustc_session::config::Lto::Thin;
        let opt_level = config_opt_level(&cgcx.module_config);
        let req = serde_json::json!({
            "exported_symbols_for_lto": exported_symbols_for_lto,
            "linked_rlibs": each_linked_rlib_for_lto.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
            "absorb_rlibs": absorb_rlibs,
            "opt_level": opt_level_str(opt_level),
        });
        let lib = core_lib().unwrap_or_else(|e| dcx.fatal(format!("wz-mir: {e}")));
        let (handle, info) = lib
            .thin_session_create(&req, &blob)
            .unwrap_or_else(|e| dcx.fatal(format!("ThinLTO plan failed: {e}")));
        let names: Vec<String> = info["module_names"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let total = names.len();
        while serialized_modules.len() < total {
            serialized_modules.push(SerializedModule::Local(WzModuleBuffer::from_bytes(
                Vec::new(),
            )));
        }
        let module_names: Vec<CString> = names
            .iter()
            .map(|n| CString::new(n.as_bytes()).unwrap_or_else(|_| CString::new("cgu").unwrap()))
            .collect();
        let shared = Arc::new(ThinShared {
            data: WzThinData::from_raw(handle),
            modules: serialized_modules,
            module_names,
        });
        let thin_modules = (0..total)
            .map(|idx| ThinModule {
                shared: Arc::clone(&shared),
                idx,
            })
            .collect();
        (thin_modules, Vec::new())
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
    use wz_target::TargetSpec;

    #[test]
    fn arm64_global_asm_pushsection_ctor_and_link_section_emit_objects_via_core() {
        let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut ir_mac = IrModule::new(darwin);
        let anchor_id =
            ir_mac.add_data_object("ctor_ap_1_0_15", 8, wz_ir::DataSection::Data, Vec::new());
        ir_mac.global_asm.push(
            concat!(
                ".pushsection __DATA,__ctor_force,regular,no_dead_strip\n",
                ".p2align 3\n",
                ".quad _ctor_ap_1_0_15\n",
                ".popsection\n",
            )
            .to_owned(),
        );
        let mut wz_mac = WzModule::from_ir("ctor_cgu".to_owned(), ir_mac);
        wz_mac.extern_data.insert(anchor_id);

        let mac_bytes = Arm64Emitter
            .emit_wz_object(&wz_mac, &darwin, &EmitOptions::default())
            .expect("Mach-O ctor .pushsection module must emit cleanly via libwhizzler_core");
        assert!(mac_bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]));
        assert!(
            mac_bytes
                .windows(b"__ctor_force".len())
                .any(|w| w == b"__ctor_force")
        );
    }

    #[test]
    fn fail_closed_on_missing_core_library_path() {
        let bad_path = Path::new("/nonexistent/path/to/libwhizzler_core.dylib");
        let err = crate::core_ffi::load_core_from_path(bad_path)
            .err()
            .expect("missing core library must fail closed");
        assert!(
            err.contains("dlopen") || err.contains("LoadLibrary"),
            "unexpected err: {err}"
        );
    }
}
