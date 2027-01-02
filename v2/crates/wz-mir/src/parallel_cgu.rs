//! Parallel CGU lowering and streaming optimization and codegen for non-LTO builds.
//!
//! `rustc_codegen_ssa::base::codegen_crate` only lowers the first `-Zthreads` CGUs in
//! parallel (`compile_first_CGU_batch`) and then lowers all remaining CGUs serially one
//! by one while waiting for coordinator signals. For large `-O0` crates (`aws_sdk_s3`,
//! `arrow_select`, `arrow_cast`, `objc2_app_kit`), Whizzler's fast `-O0` machine
//! backend finishes each CGU far faster than serial MIR lowering can feed it, leaving
//! cores idle.
//!
//! For eligible non-LTO builds with no reusable objects, this module replaces that
//! coordinator loop with a two-stage streaming pipeline:
//! 1. Sort CGUs largest-first (with deterministic name tie-breaking) and lower **all**
//!    CGUs in parallel via `rustc_data_structures::sync::par_for_each_in` when
//!    `is_dyn_thread_safe()` is true (or serially on the main thread when `-Zthreads=1`).
//! 2. Immediately push each lowered `WzModule` into a shared work queue drained by
//!    background codegen workers running `emit_module_artifacts_fallible` concurrently
//!    with remaining MIR lowering and post-codegen `tcx` teardown.
//!
//! Invariants preserved identically to `rustc_codegen_ssa`:
//! - `.rmeta` has already been emitted by `rustc_interface::passes` before `codegen_crate`.
//! - Allocator shims are lowered via `codegen_allocator`, emitted as
//!   `ModuleKind::Allocator`, and never decrement `remaining_cgus`.
//! - `CompiledModules.modules` are sorted deterministically by CGU name before calling
//!   `produce_final_output_artifacts`.
//! - Any worker error or panic aborts pending work cleanly and fails via `sess.dcx().fatal`.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rustc_codegen_ssa::back::write::{BitcodeSection, EmitObj, produce_final_output_artifacts};
use rustc_codegen_ssa::base::{allocator_kind_for_codegen, allocator_shim_contents};
use rustc_codegen_ssa::traits::ExtraBackendMethods;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, ModuleCodegen, ModuleKind};
use rustc_data_structures::sync::{IntoDynSyncSend, is_dyn_thread_safe, par_for_each_in};
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::mono::CodegenUnitNameBuilder;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{Lto, OutputFilenames, OutputType, SwitchWithOptPath};
use rustc_session::{IncrCompSession, Session};
use rustc_span::Symbol;
use wz_runtime::codegen_threads::{ThreadLease, WorkerToken, WorkerTokenPool};
use wz_target::{Arch, OptLevel};

use crate::cx::WzModule;
use crate::driver::{
    EmitArtifactFlags, ObjectArtifactKind, RemainingCguGuard, WzCodegenBackend, WzLtoMode,
    emit_module_artifacts_fallible, incremental_dir_matches_mode, module_codegen,
    module_parallel_eligible, resolve_artifact_kind,
};
use crate::rustc_compat::{CrateType, opt_level_from_rustc, recommended_stack_size};

/// Minimum stack size (8 MiB) for background codegen worker threads.
/// Windows defaults OS thread stacks to 1 MiB, which can overflow during deep IR/isel recursion.
const MIN_WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Environment kill-switch (`WHIZZLER_PARALLEL_CGU=0` or `false`) disabling the parallel path.
const PARALLEL_CGU_ENV: &str = "WHIZZLER_PARALLEL_CGU";

/// Returns `true` when `WHIZZLER_PARALLEL_CGU` explicitly disables parallel fused CGU compilation.
fn parse_parallel_cgu_disabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "0"
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("no")
    })
}

/// Returns `true` when `crate_types` consists exclusively of `CrateType::Rlib`.
fn is_rlib_only(crate_types: &[CrateType]) -> bool {
    !crate_types.is_empty() && crate_types.iter().all(|ct| *ct == CrateType::Rlib)
}

fn pipelining_reserve_for_crate_types(crate_types: &[CrateType], max_threads: usize) -> usize {
    let is_metadata_producer = crate_types.iter().any(|ct| {
        matches!(ct, CrateType::Rlib | CrateType::Dylib | CrateType::ProcMacro)
    });
    match (is_metadata_producer, max_threads) {
        (true, 6..) => 2,
        (true, 4..) => 1,
        _ => 0,
    }
}

/// Computes whether MSVC import-stub generation requires falling back to `rustc_codegen_ssa`.
///
/// `WzCodegenBackend` lowers Windows `dllimport`/`dllexport` metadata directly in `win_dll.rs`
/// and emits self-contained CodeView `.debug$S`/`.debug$T` inside each `.rcgu.o` (zero shared
/// PDB locking), so `-O0` Windows `rlib` crates compile safely in parallel without LLVM's
/// `create_msvc_imps` path. Keep the gate active for ThinLTO or mixed `rlib`+DLL crate types.
fn msvc_imps_blocks_parallel(
    is_like_windows: bool,
    lto_thin: bool,
    linker_plugin_lto: bool,
    crate_types: &[CrateType],
) -> bool {
    is_like_windows
        && (lto_thin || (crate_types.contains(&CrateType::Rlib) && !is_rlib_only(crate_types)))
        && !linker_plugin_lto
}

/// Ensures every background codegen worker receives at least [`MIN_WORKER_STACK_SIZE`] (8 MiB).
#[inline]
fn effective_worker_stack_size(recommended: usize) -> usize {
    recommended.max(MIN_WORKER_STACK_SIZE)
}

fn wz_lto_active(mode: Option<WzLtoMode>) -> bool {
    matches!(mode, Some(WzLtoMode::Auto | WzLtoMode::Thin | WzLtoMode::Fat))
}

/// Pure-data snapshot of parallel fused path preconditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParallelFusedEligibility {
    pub disabled_by_env: bool,
    pub opt_level: OptLevel,
    pub lto_none: bool,
    pub wz_lto_active: bool,
    pub dev_lazy: bool,
    pub pgo_active: bool,
    pub linker_plugin_lto: bool,
    pub target_requires_lto: bool,
    pub target_obj_is_bitcode: bool,
    pub needs_ssa_reuse: bool,
    pub query_dep_graph: bool,
    pub save_temps: bool,
    pub emit_llvm_ir: bool,
    pub emit_bitcode: bool,
    pub emit_asm: bool,
    pub emit_thin_link_bitcode: bool,
    pub should_codegen: bool,
    pub no_codegen: bool,
    pub msvc_imps_needed: bool,
    pub invalid_target_cpu: bool,
    pub cgu_count: usize,
}

impl ParallelFusedEligibility {
    /// Returns `true` iff every soundness and feature gate permits using the parallel
    /// fused pipeline instead of `rustc_codegen_ssa::base::codegen_crate`.
    pub(crate) fn is_eligible(&self) -> bool {
        !self.disabled_by_env
            && self.lto_none
            && !self.wz_lto_active
            && !self.dev_lazy
            && matches!(
                self.opt_level,
                OptLevel::None | OptLevel::Less | OptLevel::Default
                    | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize
            )
            && !self.pgo_active
            && !self.linker_plugin_lto
            && !self.target_requires_lto
            && !self.target_obj_is_bitcode
            && !self.needs_ssa_reuse
            && !self.query_dep_graph
            && !self.save_temps
            && !self.emit_llvm_ir
            && !self.emit_bitcode
            && !self.emit_asm
            && !self.emit_thin_link_bitcode
            && self.should_codegen
            && !self.no_codegen
            && !self.msvc_imps_needed
            && !self.invalid_target_cpu
            && self.cgu_count >= 1
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusedMode {
    Ordinary,
    SeedIncremental,
}

/// When the cold build omitted incremental state, the first edit has no
/// objects to reuse. As soon as any CGU has a prior product, leave the whole
/// crate to rustc so it can mark green nodes and reuse their objects.
fn can_seed_incremental(tcx: TyCtxt<'_>) -> bool {
    cfg!(wz_rustc_1_101_plus)
        && tcx.sess.opts.optimize == rustc_session::config::OptLevel::No
        && !tcx.sess.opts.test
        && is_rlib_only(tcx.crate_types())
        && std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some()
        && tcx.dep_graph.is_fully_enabled()
        && !tcx.sess.opts.unstable_opts.disable_incr_comp_backend_caching
        && tcx.collect_and_partition_mono_items(()).codegen_units.iter().all(|cgu| {
            tcx.dep_graph.previous_work_product(&cgu.work_product_id()).is_none()
        })
}

/// Evaluates whether `tcx` is eligible for the parallel fused CGU pipeline.
///
/// Any ineligible build falls back transparently to `rustc_codegen_ssa::base::codegen_crate`.
pub(crate) fn fused_mode(
    backend: &WzCodegenBackend,
    tcx: TyCtxt<'_>,
    cgu_count: usize,
) -> Option<FusedMode> {
    let sess = tcx.sess;
    let output_types = &sess.opts.output_types;
    let env = backend.env();
    let allow_incr_work_product = sess
        .opts
        .incremental
        .as_deref()
        .is_some_and(|dir| incremental_dir_matches_mode(dir, &env));

    let disabled_by_env = parse_parallel_cgu_disabled(std::env::var(PARALLEL_CGU_ENV).ok().as_deref());
    let pgo_active = env.pgo_mode != wz_runtime::WzPgoMode::Off
        || sess.opts.cg.profile_use.is_some()
        || !matches!(sess.opts.cg.profile_generate, SwitchWithOptPath::Disabled);

    let msvc_imps_needed = msvc_imps_blocks_parallel(
        sess.target.is_like_windows,
        sess.lto() == Lto::Thin,
        sess.opts.cg.linker_plugin_lto.enabled(),
        tcx.crate_types(),
    );

    // Defer target CPU validation diagnostics to `rustc_codegen_ssa::base::codegen_crate`.
    let invalid_target_cpu = (sess.target.need_explicit_cpu && sess.opts.cg.target_cpu.is_none())
        || sess
            .opts
            .cg
            .target_cpu
            .as_ref()
            .is_some_and(|cpu| sess.target.unsupported_cpus.contains(&cpu.into()));

    let eligibility = ParallelFusedEligibility {
        disabled_by_env,
        opt_level: opt_level_from_rustc(sess.opts.optimize),
        lto_none: sess.lto() == Lto::No,
        wz_lto_active: wz_lto_active(env.lto_mode),
        dev_lazy: env.dev_lazy,
        pgo_active,
        linker_plugin_lto: sess.opts.cg.linker_plugin_lto.enabled(),
        target_requires_lto: sess.target.requires_lto,
        target_obj_is_bitcode: sess.target.obj_is_bitcode,
        needs_ssa_reuse: allow_incr_work_product && !can_seed_incremental(tcx),
        query_dep_graph: sess.opts.unstable_opts.query_dep_graph,
        save_temps: sess.opts.cg.save_temps,
        emit_llvm_ir: output_types.contains_key(&OutputType::LlvmAssembly),
        emit_bitcode: output_types.contains_key(&OutputType::Bitcode),
        emit_asm: output_types.contains_key(&OutputType::Assembly),
        emit_thin_link_bitcode: output_types.contains_key(&OutputType::ThinLinkBitcode),
        should_codegen: output_types.should_codegen(),
        no_codegen: sess.opts.unstable_opts.no_codegen,
        msvc_imps_needed,
        invalid_target_cpu,
        cgu_count,
    };

    eligibility.is_eligible().then_some(if allow_incr_work_product {
        FusedMode::SeedIncremental
    } else {
        FusedMode::Ordinary
    })
}

fn emit_flags(sess: &Session, kind: ModuleKind) -> EmitArtifactFlags {
    let should_emit_obj = sess.opts.output_types.contains_key(&OutputType::Exe)
        || match kind {
            ModuleKind::Regular => sess.opts.output_types.contains_key(&OutputType::Object),
            ModuleKind::Allocator => false,
        };
    EmitArtifactFlags {
        emit_ir: false,
        emit_bc: false,
        emit_asm: false,
        emit_obj: if should_emit_obj {
            EmitObj::ObjectCode(BitcodeSection::None)
        } else {
            EmitObj::None
        },
    }
}

struct CodegenWorkItem {
    module: ModuleCodegen<WzModule>,
    flags: EmitArtifactFlags,
}

struct QueueState {
    pending: VecDeque<CodegenWorkItem>,
    closed: bool,
    aborted: bool,
    compiled_regular: Vec<CompiledModule>,
    compiled_allocator: Option<CompiledModule>,
    first_error: Option<String>,
}

impl QueueState {
    fn has_work(&self) -> bool {
        // An allocator is queued first. Don't take a token for it before Rayon
        // has lowered at least one regular CGU.
        !self.aborted
            && !self.pending.is_empty()
            && (self.closed
                || self.pending.len() > 1
                || self.pending[0].module.kind == ModuleKind::Regular)
    }

    fn needs_worker(&self, spawned: usize, in_flight: usize) -> bool {
        self.has_work() && spawned < in_flight + self.pending.len()
    }
}

// Cargo can release tokens without notifying our process.
const TOKEN_RETRY: Duration = Duration::from_millis(15);

struct SharedPool {
    queue: Mutex<QueueState>,
    available: Condvar,
    output_filenames: Arc<OutputFilenames>,
    lowering_done: AtomicBool,
    in_flight: AtomicUsize,
    pool: Arc<WorkerTokenPool>,
    /// True for cold `-O0` pure `rlib` crates whose `.rmeta` is already published so
    /// background codegen workers gently yield priority when a spine frontend is active.
    yield_to_spine: bool,
}

impl SharedPool {
    fn new(
        output_filenames: Arc<OutputFilenames>,
        expected_regular: usize,
        pool: Arc<WorkerTokenPool>,
    ) -> Self {
        Self {
            queue: Mutex::new(QueueState {
                pending: VecDeque::with_capacity(expected_regular + 1),
                closed: false,
                aborted: false,
                compiled_regular: Vec::with_capacity(expected_regular),
                compiled_allocator: None,
                first_error: None,
            }),
            available: Condvar::new(),
            output_filenames,
            lowering_done: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
            pool,
            yield_to_spine: false,
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, QueueState> {
        self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn mark_lowering_done_and_close(&self) {
        self.lowering_done.store(true, AtomicOrdering::Release);
        let mut state = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        self.available.notify_all();
    }

    fn abort(&self) {
        self.fail(None);
    }

    fn fail(&self, error: Option<String>) {
        let mut state = self.state();
        if state.first_error.is_none() {
            state.first_error = error;
        }
        state.aborted = true;
        state.closed = true;
        state.pending.clear();
        self.available.notify_all();
    }
}

/// Handle returned from `WzCodegenBackend::codegen_crate` for eligible crates.
///
/// Background codegen workers continue draining queued CGUs while `rustc_interface`
/// builds `CrateInfo` and drops `TyCtxt`, and are joined in `join_codegen`.
/// If dropped without calling `join` (e.g., unwinding on a post-monomorphization error),
/// pending work is aborted and all worker threads are cleanly joined.
pub(crate) struct ParallelFusedCodegen {
    mode: FusedMode,
    shared: Arc<SharedPool>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    stack_size: usize,
    max_bg_workers: usize,
}

impl Drop for ParallelFusedCodegen {
    fn drop(&mut self) {
        let handles = self
            .handles
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !handles.is_empty() {
            self.shared.abort();
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl ParallelFusedCodegen {
    #[cfg(test)]
    fn start(
        outputs: Arc<OutputFilenames>,
        cgu_count: usize,
        pool: Arc<WorkerTokenPool>,
        stack_size: usize,
    ) -> std::io::Result<Self> {
        Self::start_with_yield(outputs, cgu_count, pool, stack_size, false)
    }

    fn start_with_yield(
        outputs: Arc<OutputFilenames>,
        cgu_count: usize,
        pool: Arc<WorkerTokenPool>,
        stack_size: usize,
        yield_to_spine: bool,
    ) -> std::io::Result<Self> {
        // A single regular CGU must follow its allocator on the same worker.
        let max_bg_workers = cgu_count.min(pool.max_threads()).max(1);
        let mut shared = SharedPool::new(outputs, cgu_count, pool);
        shared.yield_to_spine = yield_to_spine;
        let shared = Arc::new(shared);
        let stack_size = effective_worker_stack_size(stack_size);
        let primary = spawn_worker(0, stack_size, Arc::clone(&shared), None)?;
        Ok(Self {
            mode: FusedMode::Ordinary,
            shared,
            handles: Mutex::new(vec![primary]),
            stack_size,
            max_bg_workers,
        })
    }

    fn push(&self, item: CodegenWorkItem) {
        let mut state = self.shared.state();
        if state.aborted {
            return;
        }
        state.pending.push_back(item);
        if state.has_work() {
            self.shared.available.notify_one();
            drop(state);
            self.scale_workers(false);
        }
    }

    // Serialize only the producers spawning workers. Workers never need the
    // handles lock, so they can pop and finish work even during thread creation.
    fn scale_workers(&self, joining: bool) {
        self.scale_workers_with(
            joining,
            || self.shared.pool.try_acquire_one(),
            |idx, token| spawn_worker(idx, self.stack_size, Arc::clone(&self.shared), Some(token)),
        );
    }

    fn scale_workers_with<T>(
        &self,
        joining: bool,
        mut acquire: impl FnMut() -> Option<T>,
        mut spawn: impl FnMut(usize, T) -> std::io::Result<JoinHandle<()>>,
    ) {
        let mut handles = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while handles.len() < self.max_bg_workers {
            let spawned = handles.len();
            let needed = |state: &QueueState| {
                state.needs_worker(spawned, self.shared.in_flight.load(AtomicOrdering::Acquire))
            };
            if !needed(&self.shared.state()) {
                return;
            }
            let Some(token) = acquire() else {
                if !joining {
                    return;
                }
                // During join the queue is closed and total work can only shrink.
                let state = self.shared.state();
                if !needed(&state) {
                    return;
                }
                drop(self.shared.available.wait_timeout(state, TOKEN_RETRY));
                continue;
            };
            if !needed(&self.shared.state()) {
                return;
            }
            let Ok(handle) = spawn(handles.len(), token) else {
                // The primary always makes progress after lowering.
                return;
            };
            handles.push(handle);
            if !joining {
                return;
            }
        }
    }

    fn join_workers(&mut self) -> Option<String> {
        self.scale_workers(true);
        let handles = self
            .handles
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut join_panic: Option<String> = None;
        for handle in handles.drain(..) {
            if let Err(payload) = handle.join()
                && join_panic.is_none()
            {
                join_panic = Some(format!(
                    "wz-mir parallel codegen worker panicked: {}",
                    panic_payload_message(&payload)
                ));
            }
        }
        join_panic
    }

    /// Waits for all background codegen workers, validates zero worker errors, sorts
    /// compiled modules deterministically, and produces final output artifacts.
    pub(crate) fn join(
        mut self,
        sess: &Session,
        outputs: &OutputFilenames,
        incr_comp_session: Option<&IncrCompSession>,
    ) -> (CompiledModules, WorkProductMap) {
        let join_panic = self.join_workers();

        let (mut regular, allocator_module, first_error) = {
            let mut state = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                std::mem::take(&mut state.compiled_regular),
                state.compiled_allocator.take(),
                state.first_error.take(),
            )
        };

        if let Some(err) = first_error.or(join_panic) {
            sess.dcx().fatal(err);
        }

        sess.dcx().abort_if_errors();

        sort_compiled_modules(&mut regular);
        let compiled_modules = CompiledModules {
            modules: regular,
            allocator_module,
        };
        let products = match self.mode {
            FusedMode::Ordinary => WorkProductMap::default(),
            FusedMode::SeedIncremental => save_objects(sess, incr_comp_session, &compiled_modules),
        };
        produce_final_output_artifacts(sess, &compiled_modules, outputs);

        (compiled_modules, products)
    }
}

/// Save the regular objects before final output handling removes temporaries.
/// The fused pipeline excludes IR, bitcode and assembly emission.
fn save_objects(
    sess: &Session,
    session: Option<&IncrCompSession>,
    modules: &CompiledModules,
) -> WorkProductMap {
    let mut products = WorkProductMap::default();
    #[cfg(wz_rustc_1_101_plus)]
    if let Some(session) = session {
        for module in &modules.modules {
            let mut files = Vec::new();
            if let Some(obj) = module.object.as_deref() {
                files.push((OutputType::Object.extension(), obj));
            }
            if let Some(asm) = module.global_asm_object.as_deref() {
                files.push(("asm.o", asm));
            }
            if let Some(dwo) = module.dwarf_object.as_deref() {
                files.push(("dwo", dwo));
            }
            let (id, product) = rustc_incremental::copy_cgu_workproduct_to_incr_comp_cache_dir(
                sess, session, &module.name, &files,
            );
            products.insert(id, product);
        }
    }
    products
}

fn sort_compiled_modules(modules: &mut [CompiledModule]) {
    modules.sort_by(|a, b| a.name.cmp(&b.name));
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn select_intra_module_threads(
    is_lazy_stub: bool,
    emit_obj: EmitObj,
    lowering_done: bool,
    remaining_cgus: usize,
    in_flight: usize,
    pool_threads: usize,
    module_eligible: bool,
) -> usize {
    if !is_lazy_stub
        && matches!(emit_obj, EmitObj::ObjectCode(_))
        && lowering_done
        && remaining_cgus <= 1
        && in_flight <= 1
        && pool_threads > 1
        && module_eligible
    {
        pool_threads
    } else {
        1
    }
}

fn spawn_worker(
    idx: usize,
    stack_size: usize,
    shared: Arc<SharedPool>,
    token: Option<WorkerToken>,
) -> std::io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name(format!("wz-cg-{idx}"))
        .stack_size(stack_size)
        .spawn(move || {
            if shared.yield_to_spine && crate::early_rlib::spine_frontend_active() {
                crate::early_rlib::lower_current_thread_priority_gently();
            }
            shared.run_worker(|| worker_loop(&shared, idx == 0, token));
        })
}

impl SharedPool {
    // Catch failures in the scheduler as well as codegen. Otherwise join could
    // keep polling for tokens after losing its only worker.
    fn run_worker(&self, run: impl FnOnce() -> Result<(), String>) {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => self.fail(Some(msg)),
            Err(payload) => self.fail(Some(format!(
                "wz-mir parallel codegen worker panicked: {}",
                panic_payload_message(&*payload)
            ))),
        }
    }

    fn next_work<T>(
        &self,
        primary: bool,
        mut token: Option<T>,
        mut acquire: impl FnMut() -> Option<T>,
    ) -> Option<(CodegenWorkItem, Option<T>)> {
        let mut state = self.state();
        loop {
            if state.aborted || (state.closed && state.pending.is_empty()) {
                return None;
            }
            if !state.has_work() {
                // A sibling may have taken the item while we were acquiring
                // a token or starting the thread.
                drop(token.take());
                state = self
                    .available
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            if primary && self.lowering_done.load(AtomicOrdering::Acquire) {
                // The rustc process's implicit Cargo slot is now available.
                drop(token.take());
            } else if token.is_none() {
                drop(state);
                token = acquire();
                state = self.state();
                if token.is_none()
                    && state.has_work()
                    && !(primary && self.lowering_done.load(AtomicOrdering::Acquire))
                {
                    (state, _) = self
                        .available
                        .wait_timeout(state, TOKEN_RETRY)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                continue;
            }

            let item = state.pending.pop_front().unwrap();
            self.in_flight.fetch_add(1, AtomicOrdering::AcqRel);
            if state.closed && state.pending.is_empty() {
                self.available.notify_all();
            }
            return Some((item, token));
        }
    }
}

struct InFlight<'a>(&'a AtomicUsize);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, AtomicOrdering::AcqRel);
    }
}

fn worker_loop(
    shared: &SharedPool,
    primary: bool,
    mut initial: Option<WorkerToken>,
) -> Result<(), String> {
    while let Some((work, token)) =
        shared.next_work(primary, initial.take(), || shared.pool.try_acquire_one())
    {
        let active = InFlight(&shared.in_flight);
        // The token is consumed by this call, including on error or unwind.
        let compiled = codegen_one_module(shared, work, token)?;
        drop(active);
        let mut state = shared.state();
        match compiled.kind {
            ModuleKind::Regular => state.compiled_regular.push(compiled),
            ModuleKind::Allocator => state.compiled_allocator = Some(compiled),
        }
        if state.closed && !state.pending.is_empty() {
            shared.available.notify_all();
        }
    }
    Ok(())
}

fn codegen_one_module(
    shared: &SharedPool,
    work: CodegenWorkItem,
    token: Option<WorkerToken>,
) -> Result<CompiledModule, String> {
    let CodegenWorkItem { mut module, flags } = work;
    let tm = module.module_llvm.target_machine.clone().ok_or_else(|| {
        format!(
            "wz-mir internal error: module `{}` reached parallel codegen without a target machine",
            module.name
        )
    })?;
    let _cgu_done = RemainingCguGuard::new(
        (module.kind == ModuleKind::Regular).then_some(tm.remaining_cgus_counter()),
    );

    let artifact_kind = resolve_artifact_kind(&module, &tm);
    let is_lazy_stub = artifact_kind == ObjectArtifactKind::LazyStubWithWzir;
    let mod_opt_level = if module.kind == ModuleKind::Allocator {
        OptLevel::None
    } else {
        tm.opt_level
    };
    // Older ABI v1 cores ignore unknown JSON fields. Never skip optimization on those cores.
    const WZ_CORE_FEAT_FUSED_OPT: u64 = 1 << 2;
    let can_fuse = !is_lazy_stub
        && artifact_kind == ObjectArtifactKind::NativeOnly
        && mod_opt_level != OptLevel::None
        && tm.optimizer_name() == "wz-opt"
        && crate::driver::is_builtin_core_emitter(tm.emitter.name())
        && crate::core_ffi::core_lib()?.features & WZ_CORE_FEAT_FUSED_OPT != 0;

    let min_insts = if module.module_llvm.ir.target.arch == Arch::AArch64 {
        4096
    } else {
        1024
    };
    let pool_threads = shared.pool.max_threads();
    let lowering_done = shared.lowering_done.load(AtomicOrdering::Acquire);
    let remaining_cgus = tm.remaining_cgus();
    let in_flight = shared.in_flight.load(AtomicOrdering::Acquire);
    let solo = module.kind == ModuleKind::Regular
        && lowering_done
        && remaining_cgus <= 1
        && in_flight <= 1
        && pool_threads > 1;
    let opt_eligible = solo
        && mod_opt_level != OptLevel::None
        && module_parallel_eligible(&module.module_llvm.ir, 32, 6144);
    let cg_eligible = solo && module_parallel_eligible(&module.module_llvm.ir, 16, min_insts);
    let tail_threads = select_intra_module_threads(
        is_lazy_stub,
        flags.emit_obj,
        lowering_done,
        remaining_cgus,
        in_flight,
        pool_threads,
        opt_eligible || cg_eligible,
    );

    let opts = tm.emit_options(mod_opt_level);
    // A solo tail can use the implicit slot even if an extra worker won it.
    // Give its token back first so the lease sees the entire available budget.
    let tail_lease = if tail_threads > 1 {
        drop(token);
        Some(shared.pool.acquire_tail_burst(tail_threads))
    } else {
        None
    };
    let lease_threads = tail_lease.as_ref().map_or(1, ThreadLease::threads);
    let opt_threads = if opt_eligible { lease_threads } else { 1 };
    let cg_threads = if cg_eligible { lease_threads } else { 1 };
    if is_lazy_stub {
        module.module_llvm.pre_lto_only = true;
    } else if !can_fuse
        && tm.optimizer_name() != "noop"
        && (mod_opt_level != OptLevel::None || tm.optimizer_name() != "wz-opt")
    {
        tm.optimize_module_with_threads(&mut module.module_llvm, mod_opt_level, opt_threads)
            .map_err(|e| format!("wz-mir optimization failed: {e}"))?;
    }
    emit_module_artifacts_fallible(
        &shared.output_filenames,
        &mut module.module_llvm,
        module.kind,
        flags,
        &tm,
        &opts,
        Some(cg_threads),
        can_fuse.then_some(opt_threads),
        artifact_kind,
        false,
    )
}

fn lower_and_enqueue_cgu(
    backend: &WzCodegenBackend,
    tcx: TyCtxt<'_>,
    ongoing: &IntoDynSyncSend<&ParallelFusedCodegen>,
    regular_flags: EmitArtifactFlags,
    opt_time: bool,
    single_cgu: bool,
    cgu_name: Symbol,
) {
    let t_mir = (opt_time && ongoing.0.mode == FusedMode::Ordinary).then(std::time::Instant::now);
    let module = if ongoing.0.mode == FusedMode::SeedIncremental {
        // Use the same dependency task as rustc's normal incremental path.
        backend.compile_codegen_unit_inner(tcx, cgu_name).0
    } else {
        backend.record_dispatched_cgu();
        module_codegen(backend, tcx, cgu_name)
    };
    if let Some(t_mir) = t_mir {
        eprintln!(
            "  stage:mir_lower        {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
            t_mir.elapsed().as_secs_f64() * 1000.0,
            module.module_llvm.ir.functions.len()
        );
    }
    if single_cgu {
        ongoing.shared.lowering_done.store(true, AtomicOrdering::Release);
    }
    ongoing.push(CodegenWorkItem {
        module,
        flags: regular_flags,
    });
}

/// Lowers all CGUs (in parallel when `is_dyn_thread_safe()`, sorted largest-first)
/// while streaming finished `WzModule`s to a background codegen worker pool.
pub(crate) fn start_parallel_fused_codegen(
    backend: WzCodegenBackend,
    tcx: TyCtxt<'_>,
    mode: FusedMode,
) -> ParallelFusedCodegen {
    let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
    let mut sorted_cgus: Vec<_> = cgus.iter().collect();
    sorted_cgus.sort_by(|a, b| {
        b.size_estimate()
            .cmp(&a.size_estimate())
            .then_with(|| a.name().as_str().cmp(b.name().as_str()))
    });
    let cgu_names: Vec<Symbol> = sorted_cgus.iter().map(|cgu| cgu.name()).collect();
    let cgu_count = cgu_names.len();

    let allocator_module = if let Some(kind) = allocator_kind_for_codegen(tcx) {
        let mut cgu_name_builder = CodegenUnitNameBuilder::new(tcx);
        let llmod_id = cgu_name_builder
            .build_cgu_name(LOCAL_CRATE, &["crate"], Some("allocator"))
            .to_string();
        let module = tcx.sess.time("write_allocator_module", || {
            backend.codegen_allocator(tcx, &llmod_id, &allocator_shim_contents(tcx, kind))
        });
        Some(ModuleCodegen::new_allocator(llmod_id, module))
    } else {
        None
    };

    let regular_flags = emit_flags(tcx.sess, ModuleKind::Regular);
    let allocator_flags = emit_flags(tcx.sess, ModuleKind::Allocator);

    let pool = Arc::new(WorkerTokenPool::for_process(0));
    pool.set_reserve_headroom(pipelining_reserve_for_crate_types(
        tcx.crate_types(),
        pool.max_threads(),
    ));
    // Construct the RAII handle before lowering. The primary starts parked
    // without borrowing any Cargo tokens from Rayon or downstream crates.
    let yield_to_spine = opt_level_from_rustc(tcx.sess.opts.optimize) == OptLevel::None
        && !tcx.sess.opts.test
        && is_rlib_only(tcx.crate_types())
        && std::env::var_os("__WHIZZLER_EARLY_RLIB_ATOMIC").as_deref() != Some(std::ffi::OsStr::new("1"));
    let mut ongoing = ParallelFusedCodegen::start_with_yield(
        Arc::clone(tcx.output_filenames(())),
        cgu_count,
        pool,
        recommended_stack_size(tcx.sess),
        yield_to_spine,
    )
    .unwrap_or_else(|e| {
        tcx.sess
            .dcx()
            .fatal(format!("wz-mir: failed to spawn codegen worker thread: {e}"))
    });

    ongoing.mode = mode;
    if let Some(allocator) = allocator_module {
        ongoing.push(CodegenWorkItem {
            module: allocator,
            flags: allocator_flags,
        });
    }

    let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
    let single_cgu = cgu_count == 1;
    // Wrap the reference so parallel lowering can enqueue through the same owner.
    let shared_dyn = IntoDynSyncSend(&ongoing);

    if cgu_count > 1 && is_dyn_thread_safe() {
        #[cfg(wz_rustc_1_101_plus)]
        par_for_each_in(&cgu_names[..], |&cgu_name| {
            lower_and_enqueue_cgu(
                &backend,
                tcx,
                &shared_dyn,
                regular_flags,
                opt_time,
                single_cgu,
                cgu_name,
            );
        });
        #[cfg(not(wz_rustc_1_101_plus))]
        par_for_each_in(&cgu_names[..], |cgu_name| {
            lower_and_enqueue_cgu(
                &backend,
                tcx,
                &shared_dyn,
                regular_flags,
                opt_time,
                single_cgu,
                **cgu_name,
            );
        });
    } else {
        for &cgu_name in &cgu_names {
            lower_and_enqueue_cgu(
                &backend,
                tcx,
                &shared_dyn,
                regular_flags,
                opt_time,
                single_cgu,
                cgu_name,
            );
        }
    }

    ongoing.shared.mark_lowering_done_and_close();
    tcx.dcx().abort_if_errors();

    ongoing
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_eligible() -> ParallelFusedEligibility {
        ParallelFusedEligibility {
            disabled_by_env: false,
            opt_level: OptLevel::None,
            lto_none: true,
            wz_lto_active: false,
            dev_lazy: false,
            pgo_active: false,
            linker_plugin_lto: false,
            target_requires_lto: false,
            target_obj_is_bitcode: false,
            needs_ssa_reuse: false,
            query_dep_graph: false,
            save_temps: false,
            emit_llvm_ir: false,
            emit_bitcode: false,
            emit_asm: false,
            emit_thin_link_bitcode: false,
            should_codegen: true,
            no_codegen: false,
            msvc_imps_needed: false,
            invalid_target_cpu: false,
            cgu_count: 16,
        }
    }

    #[test]
    fn all_levels_require_non_lto_and_eager_codegen() {
        for opt_level in [
            OptLevel::None, OptLevel::Less, OptLevel::Default,
            OptLevel::Aggressive, OptLevel::Size, OptLevel::MinSize,
        ] {
            let base = ParallelFusedEligibility { opt_level, ..base_eligible() };
            assert!(base.is_eligible());
            for mode in [WzLtoMode::Auto, WzLtoMode::Thin, WzLtoMode::Fat] {
                let mut gate = base;
                gate.wz_lto_active = wz_lto_active(Some(mode));
                assert!(!gate.is_eligible(), "{mode:?} at {opt_level:?}");
            }
            let mut lazy = base;
            lazy.dev_lazy = true;
            assert!(!lazy.is_eligible(), "WHIZZLER_DEV_LAZY=1 at {opt_level:?}");
        }
    }

    #[test]
    fn eligibility_gate_enforces_every_precondition() {
        let base = base_eligible();
        assert!(base.is_eligible());

        let mut single = base;
        single.cgu_count = 1;
        assert!(single.is_eligible());

        let cases: Vec<(&str, Box<dyn Fn(&mut ParallelFusedEligibility)>)> = vec![
            ("disabled_by_env", Box::new(|e| e.disabled_by_env = true)),
            ("lto_active", Box::new(|e| e.lto_none = false)),
            ("pgo_active", Box::new(|e| e.pgo_active = true)),
            ("linker_plugin_lto", Box::new(|e| e.linker_plugin_lto = true)),
            ("target_requires_lto", Box::new(|e| e.target_requires_lto = true)),
            (
                "target_obj_is_bitcode",
                Box::new(|e| e.target_obj_is_bitcode = true),
            ),
            (
                "needs_ssa_reuse",
                Box::new(|e| e.needs_ssa_reuse = true),
            ),
            ("query_dep_graph", Box::new(|e| e.query_dep_graph = true)),
            ("save_temps", Box::new(|e| e.save_temps = true)),
            ("emit_llvm_ir", Box::new(|e| e.emit_llvm_ir = true)),
            ("emit_bitcode", Box::new(|e| e.emit_bitcode = true)),
            ("emit_asm", Box::new(|e| e.emit_asm = true)),
            (
                "emit_thin_link_bitcode",
                Box::new(|e| e.emit_thin_link_bitcode = true),
            ),
            ("no_should_codegen", Box::new(|e| e.should_codegen = false)),
            ("no_codegen", Box::new(|e| e.no_codegen = true)),
            ("msvc_imps_needed", Box::new(|e| e.msvc_imps_needed = true)),
            (
                "invalid_target_cpu",
                Box::new(|e| e.invalid_target_cpu = true),
            ),
            ("zero_cgus", Box::new(|e| e.cgu_count = 0)),
        ];

        for (name, mutate) in cases {
            let mut e = base;
            mutate(&mut e);
            assert!(!e.is_eligible(), "gate `{name}` must reject parallel fused path");
        }
    }

    #[test]
    fn windows_o0_rlib_eligibility_and_crate_type_guards() {
        // Pure Windows `-O0` `rlib` crate: self-contained CodeView + `win_dll.rs` -> eligible!
        assert!(!msvc_imps_blocks_parallel(
            true,
            false,
            false,
            &[CrateType::Rlib],
        ));
        let mut win_rlib = base_eligible();
        win_rlib.msvc_imps_needed =
            msvc_imps_blocks_parallel(true, false, false, &[CrateType::Rlib]);
        assert!(win_rlib.is_eligible());

        // Windows pure executable remains eligible.
        assert!(!msvc_imps_blocks_parallel(
            true,
            false,
            false,
            &[CrateType::Executable],
        ));

        // Mixed `rlib` + `dylib` (or `cdylib`) stays fail-closed on Windows.
        assert!(msvc_imps_blocks_parallel(
            true,
            false,
            false,
            &[CrateType::Rlib, CrateType::Dylib],
        ));
        assert!(msvc_imps_blocks_parallel(
            true,
            false,
            false,
            &[CrateType::Rlib, CrateType::Cdylib],
        ));

        // Windows ThinLTO stays fail-closed.
        assert!(msvc_imps_blocks_parallel(
            true,
            true,
            false,
            &[CrateType::Rlib],
        ));

        // Non-Windows targets are never blocked by MSVC import stubs.
        assert!(!msvc_imps_blocks_parallel(
            false,
            false,
            false,
            &[CrateType::Rlib, CrateType::Dylib],
        ));
    }

    #[test]
    fn pipelining_reserve_tracks_crate_types_and_core_count() {
        use CrateType::*;
        for (cores, reserve) in [(1, 0), (3, 0), (4, 1), (5, 1), (6, 2), (14, 2)] {
            for ty in [Rlib, Dylib, ProcMacro] {
                assert_eq!(pipelining_reserve_for_crate_types(&[ty], cores), reserve);
                assert_eq!(pipelining_reserve_for_crate_types(&[Cdylib, ty], cores), reserve);
            }
            for ty in [Executable, Cdylib, StaticLib] {
                assert_eq!(pipelining_reserve_for_crate_types(&[ty], cores), 0);
            }
            assert_eq!(pipelining_reserve_for_crate_types(&[], cores), 0);
        }
    }

    #[test]
    fn parallel_cgu_env_kill_switch_and_worker_stack_floor() {
        assert!(!parse_parallel_cgu_disabled(None));
        assert!(!parse_parallel_cgu_disabled(Some("")));
        assert!(!parse_parallel_cgu_disabled(Some("1")));
        assert!(!parse_parallel_cgu_disabled(Some("true")));
        assert!(parse_parallel_cgu_disabled(Some("0")));
        assert!(parse_parallel_cgu_disabled(Some(" 0 ")));
        assert!(parse_parallel_cgu_disabled(Some("false")));
        assert!(parse_parallel_cgu_disabled(Some("FALSE")));
        assert!(parse_parallel_cgu_disabled(Some("off")));
        assert!(parse_parallel_cgu_disabled(Some("no")));

        // Windows OS default 1 MiB thread stack must be raised to at least 8 MiB.
        assert_eq!(effective_worker_stack_size(0), 8 * 1024 * 1024);
        assert_eq!(effective_worker_stack_size(1024 * 1024), 8 * 1024 * 1024);
        assert_eq!(effective_worker_stack_size(8 * 1024 * 1024), 8 * 1024 * 1024);
        assert_eq!(
            effective_worker_stack_size(16 * 1024 * 1024),
            16 * 1024 * 1024
        );
    }

    #[test]
    fn sort_compiled_modules_orders_deterministically_by_cgu_name() {
        let mk = |name: &str| CompiledModule {
            name: name.to_owned(),
            kind: ModuleKind::Regular,
            object: None,
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
            global_asm_object: None,
        };
        let mut mods = vec![mk("crate.07"), mk("crate.01"), mk("crate.16"), mk("crate.02")];
        sort_compiled_modules(&mut mods);
        let names: Vec<&str> = mods.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["crate.01", "crate.02", "crate.07", "crate.16"]);
    }

    #[test]
    fn select_intra_module_threads_only_bursts_solo_tail() {
        let obj = EmitObj::ObjectCode(BitcodeSection::None);
        // During MIR lowering -> always 1 thread.
        assert_eq!(select_intra_module_threads(false, obj, false, 1, 1, 14, true), 1);
        // Multiple CGUs remaining -> 1 thread per worker.
        assert_eq!(select_intra_module_threads(false, obj, true, 2, 1, 14, true), 1);
        // Sibling worker still in flight -> 1 thread.
        assert_eq!(select_intra_module_threads(false, obj, true, 1, 2, 14, true), 1);
        // Lazy stub -> 1 thread.
        assert_eq!(select_intra_module_threads(true, obj, true, 1, 1, 14, true), 1);
        // Not emitting object -> 1 thread.
        assert_eq!(
            select_intra_module_threads(false, EmitObj::None, true, 1, 1, 14, true),
            1
        );
        // Module too small -> 1 thread.
        assert_eq!(select_intra_module_threads(false, obj, true, 1, 1, 14, false), 1);
        assert_eq!(select_intra_module_threads(false, obj, true, 1, 1, 1, true), 1);
        // Final solo straggler / 1-CGU crate -> bursts to pool budget.
        assert_eq!(select_intra_module_threads(false, obj, true, 1, 1, 14, true), 14);
    }

    #[test]
    fn panic_payload_message_formats_str_string_and_unknown() {
        let s: Box<dyn Any + Send> = Box::new("boom");
        assert_eq!(panic_payload_message(&*s), "boom");
        let owned: Box<dyn Any + Send> = Box::new(String::from("owned boom"));
        assert_eq!(panic_payload_message(&*owned), "owned boom");
        let num: Box<dyn Any + Send> = Box::new(42u32);
        assert_eq!(panic_payload_message(&*num), "non-string panic payload");
    }

    fn test_output_filenames(dir: &std::path::Path) -> Arc<OutputFilenames> {
        Arc::new(OutputFilenames::new(
            dir.to_path_buf(),
            "parallel_test".to_owned(),
            "parallel_test".to_owned(),
            None,
            None,
            None,
            None,
            String::new(),
            rustc_session::config::OutputTypes::new(&[(OutputType::Exe, None)]),
        ))
    }

    fn test_empty_module(name: &str, tm: Option<crate::driver::WzTargetMachine>) -> WzModule {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ir = wz_ir::Module::new(target);
        let m = WzModule::from_ir(name.to_owned(), ir);
        match tm {
            Some(tm) => m.with_target_machine(tm),
            None => m,
        }
    }

    fn test_target_machine(remaining: Arc<AtomicUsize>) -> crate::driver::WzTargetMachine {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        crate::driver::WzTargetMachine {
            target,
            opt_level: OptLevel::None,
            pic: true,
            emit_debug: false,
            strip_local_symbols: false,
            is_lto: false,
            codegen_units: 4,
            remaining_cgus: remaining,
            lto_mode: None,
            lazy_rlib: false,
            embed_wzir: false,
            defer_local_codegen: false,
            patchable_o0: false,
            optimizer: Arc::new(crate::driver::NoopOptimizer),
            emitter: Arc::new(crate::driver::WzIrObjectEmitter),
            settings: crate::driver::SessionCodegenSettings {
                rustc_version: "rustc-test",
                target_triple: "aarch64-apple-darwin".to_owned(),
                target_cpu: "generic".to_owned(),
                target_features: String::new(),
                reloc_model: "pic".to_owned(),
                code_model: "default".to_owned(),
                debuginfo: "none".to_owned(),
                panic_strategy: "unwind".to_owned(),
                pgo_mode_tag: 0,
                pgo_profile_digest: None,
            },
        }
    }

    fn test_pool(dir: &std::path::Path, count: usize) -> ParallelFusedCodegen {
        ParallelFusedCodegen::start(
            test_output_filenames(dir),
            count,
            Arc::new(WorkerTokenPool::for_process(0)),
            1024 * 1024,
        )
        .unwrap()
    }

    fn queued_pool(count: usize) -> Arc<SharedPool> {
        let shared = Arc::new(SharedPool::new(
            test_output_filenames(&std::env::temp_dir()),
            count,
            Arc::new(WorkerTokenPool::for_process(0)),
        ));
        for i in 0..count {
            let name = format!("test.{i}");
            shared.state().pending.push_back(CodegenWorkItem {
                module: ModuleCodegen::new_regular(name.clone(), test_empty_module(&name, None)),
                flags: EmitArtifactFlags {
                    emit_ir: false,
                    emit_bc: false,
                    emit_asm: false,
                    emit_obj: EmitObj::None,
                },
            });
        }
        shared
    }

    #[test]
    fn join_retries_for_late_tokens_and_scales_beyond_four_workers() {
        // Stand in for busy workers so the pending count is deterministic.
        let shared = queued_pool(6);
        shared.mark_lowering_done_and_close();
        let mut ongoing = ParallelFusedCodegen {
            mode: FusedMode::Ordinary,
            shared: Arc::clone(&shared),
            handles: Mutex::new(vec![thread::spawn(|| {})]),
            stack_size: MIN_WORKER_STACK_SIZE,
            max_bg_workers: 8,
        };
        let mut attempts = 0usize;
        ongoing.scale_workers_with(
            true,
            || {
                assert!(shared.queue.try_lock().is_ok());
                attempts += 1;
                (attempts > 1).then_some(attempts)
            },
            |idx, token| {
                assert_eq!(token, idx + 1);
                Ok(thread::spawn(|| {}))
            },
        );
        assert_eq!(attempts, 6);
        assert_eq!(ongoing.handles.lock().unwrap().len(), 6);
        shared.abort();
        assert!(ongoing.join_workers().is_none());
        assert!(shared.state().pending.is_empty());
    }

    #[test]
    fn extra_renews_per_item_and_primary_can_finish_without_tokens() {
        let shared = queued_pool(3);
        let (first, token) = shared.next_work(false, Some(1), || unreachable!()).unwrap();
        assert_eq!(first.module.name, "test.0");
        assert_eq!(token, Some(1));
        drop(InFlight(&shared.in_flight));
        let (second, token) = shared.next_work(false, None, || Some(2)).unwrap();
        assert_eq!(second.module.name, "test.1");
        assert_eq!(token, Some(2));
        drop(InFlight(&shared.in_flight));
        let mut attempts = 0;
        let (last, token) = shared
            .next_work(true, None::<usize>, || {
                attempts += 1;
                shared.mark_lowering_done_and_close();
                None
            })
            .unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(last.module.name, "test.2");
        assert_eq!(token, None);
        drop(InFlight(&shared.in_flight));
        assert!(shared.next_work(false, None::<usize>, || unreachable!()).is_none());
        assert_eq!(shared.in_flight.load(AtomicOrdering::Acquire), 0);
    }

    #[test]
    fn worker_panic_aborts_queue_and_preserves_first_error() {
        let shared = queued_pool(2);
        shared.run_worker(|| {
            let _ = shared.next_work(false, None::<usize>, || panic!("token panic"));
            Ok(())
        });
        shared.fail(Some("later failure".into()));
        let state = shared.state();
        assert!(state.aborted && state.closed && state.pending.is_empty());
        assert!(state.first_error.as_deref().unwrap().contains("token panic"));
    }

    #[test]
    fn worker_pool_records_error_and_aborts_pending_items() {
        let tmp = std::env::temp_dir().join(format!(
            "wz-parallel-cgu-err-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let mut ongoing = test_pool(&tmp, 2);

        // Missing target_machine triggers a clean Err in `codegen_one_module`.
        let bad = ModuleCodegen::new_regular("bad.0".to_owned(), test_empty_module("bad.0", None));
        let skipped =
            ModuleCodegen::new_regular("skipped.1".to_owned(), test_empty_module("skipped.1", None));
        let flags = EmitArtifactFlags {
            emit_ir: false,
            emit_bc: false,
            emit_asm: false,
            emit_obj: EmitObj::None,
        };
        ongoing.push(CodegenWorkItem { module: bad, flags });
        ongoing.push(CodegenWorkItem {
            module: skipped,
            flags,
        });
        ongoing.shared.mark_lowering_done_and_close();

        assert!(ongoing.join_workers().is_none());
        let state = ongoing.shared.queue.lock().unwrap();
        assert!(state.aborted);
        assert!(state.pending.is_empty());
        assert!(
            state
                .first_error
                .as_deref()
                .is_some_and(|e| e.contains("without a target machine")),
            "expected missing target machine error, got {:?}",
            state.first_error
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn drop_without_join_aborts_and_joins_parked_workers_cleanly() {
        let tmp = std::env::temp_dir().join(format!(
            "wz-parallel-cgu-drop-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let ongoing = test_pool(&tmp, 1);
        let shared = Arc::clone(&ongoing.shared);
        assert_eq!(ongoing.max_bg_workers, 1);
        assert_eq!(ongoing.handles.lock().unwrap().len(), 1);
        // Drop without ever closing the queue or calling `join` — must not hang.
        drop(ongoing);
        assert!(shared.queue.lock().unwrap().aborted);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn worker_pool_compiles_regular_and_allocator_preserving_remaining_cgu_accounting() {
        let tmp = std::env::temp_dir().join(format!(
            "wz-parallel-cgu-ok-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let remaining = Arc::new(AtomicUsize::new(3));
        let tm = test_target_machine(Arc::clone(&remaining));
        let mut ongoing = test_pool(&tmp, 3);

        let flags = EmitArtifactFlags {
            emit_ir: false,
            emit_bc: false,
            emit_asm: false,
            emit_obj: EmitObj::ObjectCode(BitcodeSection::None),
        };
        ongoing.push(CodegenWorkItem {
            module: ModuleCodegen::new_allocator(
                "crate.allocator".to_owned(),
                test_empty_module("crate.allocator", Some(tm.clone())),
            ),
            flags,
        });
        assert_eq!(ongoing.handles.lock().unwrap().len(), 1);
        assert_eq!(ongoing.shared.state().pending.len(), 1);
        for name in ["crate.03", "crate.01", "crate.02"] {
            ongoing.push(CodegenWorkItem {
                module: ModuleCodegen::new_regular(
                    name.to_owned(),
                    test_empty_module(name, Some(tm.clone())),
                ),
                flags,
            });
        }
        ongoing.shared.mark_lowering_done_and_close();
        assert!(ongoing.join_workers().is_none());

        let mut state = ongoing.shared.queue.lock().unwrap();
        assert!(state.first_error.is_none(), "unexpected error: {:?}", state.first_error);
        // 3 regular CGUs decremented `remaining` from 3 to 0; allocator did not underflow or over-decrement.
        assert_eq!(remaining.load(AtomicOrdering::Acquire), 0);
        assert!(state.compiled_allocator.is_some());
        assert_eq!(state.compiled_regular.len(), 3);
        sort_compiled_modules(&mut state.compiled_regular);
        let names: Vec<&str> = state
            .compiled_regular
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(names, vec!["crate.01", "crate.02", "crate.03"]);
        for m in &state.compiled_regular {
            let obj_path = m.object.as_ref().expect("regular object must be written");
            assert!(obj_path.exists(), "missing emitted object {}", obj_path.display());
        }
        drop(state);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn windows_worker_pool_compiles_rlib_cgus_in_parallel_with_8mb_stack() {
        let tmp = std::env::temp_dir().join(format!(
            "wz-parallel-cgu-win-rlib-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let target = wz_target::TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let remaining = Arc::new(AtomicUsize::new(3));
        let mut tm = test_target_machine(Arc::clone(&remaining));
        tm.target = target;
        tm.settings.target_triple = "x86_64-pc-windows-msvc".to_owned();

        let mut ongoing = test_pool(&tmp, 3);
        assert_eq!(ongoing.stack_size, MIN_WORKER_STACK_SIZE);

        let flags = EmitArtifactFlags {
            emit_ir: false,
            emit_bc: false,
            emit_asm: false,
            emit_obj: EmitObj::ObjectCode(BitcodeSection::None),
        };
        for name in ["win_rlib.02", "win_rlib.00", "win_rlib.01"] {
            let ir = wz_ir::Module::new(target);
            let m = WzModule::from_ir(name.to_owned(), ir).with_target_machine(tm.clone());
            ongoing.push(CodegenWorkItem {
                module: ModuleCodegen::new_regular(name.to_owned(), m),
                flags,
            });
        }
        ongoing.shared.mark_lowering_done_and_close();
        assert!(ongoing.join_workers().is_none());

        let mut state = ongoing.shared.queue.lock().unwrap();
        assert!(state.first_error.is_none(), "unexpected error: {:?}", state.first_error);
        assert_eq!(remaining.load(AtomicOrdering::Acquire), 0);
        assert_eq!(state.compiled_regular.len(), 3);
        sort_compiled_modules(&mut state.compiled_regular);
        let names: Vec<&str> = state
            .compiled_regular
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(names, vec!["win_rlib.00", "win_rlib.01", "win_rlib.02"]);
        for m in &state.compiled_regular {
            let obj_path = m.object.as_ref().expect("COFF object must be written");
            assert!(
                obj_path.exists() && std::fs::metadata(obj_path).unwrap().len() > 0,
                "missing or empty Windows COFF object {}",
                obj_path.display()
            );
        }
        drop(state);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
