//! Compiler-assisted live patching for unmodified dev binaries.
//!
//! Lowers synchronous edits or proven closed groups, including their private
//! closures, coroutines, generic instances and drop/vtable shims, into a Mach-O
//! ARM64 or ELF64 (`x86_64`/`aarch64`) object with `live_dispatch: false` and
//! `force_dwarf_unwind: true`, validates the object against the running base binary's
//! dispatch tables and symbol table via `wz_core_verify_delta` (mode 2) strictly ahead
//! of any executable-slack checks, and persists the verified bytes + JSON manifest
//! atomically for streaming to the in-process loader agent.

use std::collections::HashSet;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rustc_hir::{
    self as hir,
    def::{DefKind, Res},
    def_id::{DefId, LocalDefId},
    intravisit::{self, Visitor},
};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::ty::{self, Instance, TyCtxt};
use wz_target::OptLevel;

use crate::core_ffi::{core_lib, encode_wz_module_wire};
use crate::delta_compile::{
    DRIVER_ABI_SUFFIX, DeltaAbiFingerprint, DeltaCompileReport, DeltaFallbackReason,
    DeltaFastContext, active_target_machine,
    clear_previous_delta_output, collect_changed_file_delta, collect_module_externs,
    driver_sidecar_path, lower_driver_delta_module, resolve_hotpatch_sidecar_path,
    save_sidecar_bytes_with,
};
use crate::driver::{EmitOptions, ObjectOptions};

mod closed_group;
pub(crate) use closed_group::record_indirect_clones;
mod base_symbols;
pub(crate) mod deps;
pub(crate) mod library;
mod revision;
#[cfg(test)]
mod deps_tests;

const MAX_BOUNDARIES: usize = 8;
const LARGE_IMAGE: u64 = 32 * 1024 * 1024;

/// Structural entries in the acknowledged snapshot require a full caller
/// proof, even on undo. This hint only schedules analysis. Selection still
/// validates the snapshot against the launch ABI and checks every caller.
pub fn needs_full_callers(live: bool, env: &std::collections::HashMap<String, String>) -> bool {
    live && env.get("WHIZZLER_LIVE_ACTIVE_BODIES").is_some_and(|json| {
        json != "{}" && serde_json::from_str::<revision::Bodies>(json)
            .is_ok_and(|map| map.keys().any(|key| key.starts_with('@')))
    })
}

/// Environment variable overriding the `.whizzler-abi` / `.wz-delta-abi.json` sidecar
/// path when `base_binary` is an immutable staged copy of the compiled executable.
pub const LIVE_ABI_SIDECAR_ENV: &str = "WHIZZLER_LIVE_ABI_SIDECAR";

/// Resolves the baseline ABI sidecar for a Phase 1 live-patch request.
pub fn resolve_live_patch_sidecar_path(
    base_binary: &Path,
    out_obj_path: &Path,
    explicit_sidecar: Option<&Path>,
) -> PathBuf {
    if let Some(p) = explicit_sidecar
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }
    if let Some(env_p) = std::env::var_os(LIVE_ABI_SIDECAR_ENV)
        && !env_p.is_empty()
    {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return p;
        }
    }
    let drv_abi = driver_sidecar_path(base_binary, DRIVER_ABI_SUFFIX);
    if drv_abi.is_file() {
        return drv_abi;
    }
    resolve_hotpatch_sidecar_path(base_binary, out_obj_path)
}

/// Returns `true` if a `DeltaFallbackReason` from live-patch mode is permanent and
/// should skip unpruned retries.
pub fn is_permanent_live_rejection(reason: Option<&DeltaFallbackReason>) -> bool {
    match reason {
        Some(DeltaFallbackReason::EmitFailed(msg)) => {
            msg.starts_with("live-patch ineligible:")
                || msg.starts_with("live-patch requires dev")
                || msg.starts_with("live-patch verification failed")
        }
        _ => false,
    }
}

/// Manifest path written alongside `out_obj_path` (`<out>.json`).
pub fn manifest_path_for(out_obj_path: &Path) -> PathBuf {
    let mut os = out_obj_path.as_os_str().to_os_string();
    os.push(".json");
    PathBuf::from(os)
}

// Bound concurrency to one additional worker for the lifetime of this read.
// Use BLAKE3's own root split and absolute input offset so the result is
// identical to the ordinary whole-file digest stored in the ABI sidecar.
fn image_digest(bytes: &[u8]) -> blake3::Hash {
    use blake3::hazmat::{HasherExt, Mode, left_subtree_len, merge_subtrees_root};

    if (bytes.len() as u64) < LARGE_IMAGE {
        return blake3::hash(bytes);
    }
    let split = left_subtree_len(bytes.len() as u64);
    let (left, right) = bytes.split_at(split as usize);
    if right.len() < left.len() / 4 {
        return blake3::hash(bytes);
    }
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().spawn_scoped(scope, || {
            blake3::Hasher::new().set_input_offset(split).update(right).finalize_non_root()
        });
        let Ok(worker) = worker else { return blake3::hash(bytes) };
        let lhs = blake3::Hasher::new().update(left).finalize_non_root();
        match worker.join() {
            Ok(rhs) => merge_subtrees_root(&lhs, &rhs, Mode::Hash),
            Err(_) => blake3::hash(bytes),
        }
    })
}

// A staged executable can have a different path and inode from the linked
// output. Validate the exact bytes used for dependency selection and verification.
fn verify_base_bytes_with_digest(
    artifacts: &[crate::delta_compile::BaselineArtifact],
    base_binary: &Path,
    base_size: u64,
    base_blake3: &str,
) -> Result<(), String> {
    if artifacts
        .iter()
        .any(|a| a.size == base_size && a.blake3 == base_blake3)
    {
        return Ok(());
    }
    Err(format!(
        "base binary `{}` (size={base_size}, blake3={}) does not match any artifact bound in baseline",
        base_binary.display(),
        &base_blake3[..base_blake3.len().min(12)]
    ))
}

fn verify_base_bytes(
    artifacts: &[crate::delta_compile::BaselineArtifact],
    base_binary: &Path,
    bytes: &[u8],
) -> Result<(), String> {
    let base_blake3 = image_digest(bytes).to_hex();
    verify_base_bytes_with_digest(artifacts, base_binary, bytes.len() as u64, base_blake3.as_str())
}

/// Pre-read live base binary bytes + BLAKE3 hex digest prefetched concurrently with rustc.
pub struct BasePrefetch {
    handle: Mutex<Option<std::thread::JoinHandle<Result<(Vec<u8>, String), String>>>>,
    ready: std::sync::OnceLock<Result<(Vec<u8>, String), String>>,
}

impl BasePrefetch {
    pub fn spawn(base_binary: &Path) -> Self {
        let path = base_binary.to_path_buf();
        let handle = std::thread::Builder::new()
            .name("wz-base-prefetch".into())
            .spawn(move || {
                let bytes = fs::read(&path).map_err(|e| {
                    format!("failed to read live base binary `{}`: {e}", path.display())
                })?;
                let blake3_hex = image_digest(&bytes).to_hex().to_string();
                Ok((bytes, blake3_hex))
            })
            .ok();
        Self {
            handle: Mutex::new(handle),
            ready: std::sync::OnceLock::new(),
        }
    }

    fn get(&self) -> Option<&Result<(Vec<u8>, String), String>> {
        if let Some(res) = self.ready.get() {
            return Some(res);
        }
        let handle = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let res = handle
            .join()
            .unwrap_or_else(|_| Err("live base prefetch worker panicked".to_string()));
        Some(self.ready.get_or_init(|| res))
    }
}

impl Drop for BasePrefetch {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

// The index borrows this exact allocation. On large executables the digest
// and symbol scan are independent, but neither result is usable by lowering
// until the digest matches. The worker holds no rustc state and joins here.
fn verified_symbols<'a>(
    artifacts: &[crate::delta_compile::BaselineArtifact],
    binary: &Path,
    bytes: &'a [u8],
    trace: &PatchTrace,
) -> Result<deps::BaseCodeSymbols<'a>, String> {
    let digest = || trace.timed("patch_base_digest", || verify_base_bytes(artifacts, binary, bytes));
    let index = || trace.timed("patch_base_symbols", || deps::BaseCodeSymbols::from_binary_bytes(bytes));
    if bytes.len() as u64 >= LARGE_IMAGE {
        return std::thread::scope(|scope| {
            let Ok(handle) = std::thread::Builder::new().spawn_scoped(scope, digest) else {
                digest()?;
                return Ok(index());
            };
            let symbols = index();
            handle.join().map_err(|_| "live image digest worker failed".to_string())??;
            Ok(symbols)
        });
    }
    digest()?;
    Ok(index())
}

/// Checks whether a signature type transfers raw pointers or async/coroutine state.
/// Safe custom ADTs, references, slices, tuples, arrays, and `std` types are allowed
/// (their layout/ABI continuity is independently enforced by `.wz-delta-abi.json`).
fn find_disallowed_sig_ty<'tcx>(ty: ty::Ty<'tcx>, depth: usize) -> Option<&'static str> {
    if depth > 24 {
        return None;
    }
    match ty.kind() {
        ty::RawPtr(..) => Some("raw pointer in function signature"),
        ty::Coroutine(..) | ty::CoroutineWitness(..) | ty::CoroutineClosure(..) => {
            Some("async/coroutine type in function signature")
        }
        ty::Ref(_, inner, _) => find_disallowed_sig_ty(*inner, depth + 1),
        ty::Slice(inner) | ty::Array(inner, _) => find_disallowed_sig_ty(*inner, depth + 1),
        ty::Tuple(elems) => elems
            .iter()
            .find_map(|elem| find_disallowed_sig_ty(elem, depth + 1)),
        ty::Adt(_, args) => args.types().find_map(|arg| find_disallowed_sig_ty(arg, depth + 1)),
        ty::FnPtr(poly_sig, _) => {
            let sig = poly_sig.skip_binder();
            sig.inputs_and_output
                .iter()
                .find_map(|t| find_disallowed_sig_ty(t, depth + 1))
        }
        _ => None,
    }
}

struct LocalBodySafetyScan<'tcx> {
    tcx: TyCtxt<'tcx>,
    owner_name: String,
    rejection: Option<String>,
}

impl<'tcx> Visitor<'tcx> for LocalBodySafetyScan<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self.rejection.is_some() {
            return;
        }
        match expr.kind {
            hir::ExprKind::Block(block, _)
                if matches!(
                    block.rules,
                    hir::BlockCheckMode::UnsafeBlock(hir::UnsafeSource::UserProvided)
                ) =>
            {
                self.rejection = Some(format!(
                    "live-patch ineligible: user `unsafe` block in `{}`",
                    self.owner_name
                ));
                return;
            }
            hir::ExprKind::InlineAsm(..) => {
                self.rejection = Some(format!(
                    "live-patch ineligible: inline assembly in `{}`",
                    self.owner_name
                ));
                return;
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr);
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _id: hir::HirId) {
        if self.rejection.is_some() {
            return;
        }
        if let Res::Def(DefKind::Static { .. }, sid) = path.res
            && self
                .tcx
                .codegen_fn_attrs(sid)
                .flags
                .contains(CodegenFnAttrFlags::THREAD_LOCAL)
        {
            self.rejection = Some(format!(
                "live-patch ineligible: thread-local static `{}` referenced by `{}`",
                self.tcx.def_path_str(sid),
                self.owner_name
            ));
            return;
        }
        intravisit::walk_path(self, path);
    }
}

fn check_group_def_safety<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
) -> Result<(), DeltaFallbackReason> {
    // By-move coroutine bodies have synthetic HIR. Inspect the source owner.
    let owner = if tcx.def_kind(def_id) == DefKind::SyntheticCoroutineBody {
        tcx.parent(def_id)
    } else {
        def_id
    };
    check_local_def_safety(tcx, owner, false)
}

fn check_local_def_safety<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    phase_one: bool,
) -> Result<(), DeltaFallbackReason> {
    let name = tcx.def_path_str(def_id);
    let kind = tcx.def_kind(def_id);
    if phase_one
        && (matches!(kind, DefKind::Closure | DefKind::SyntheticCoroutineBody)
            || tcx.coroutine_kind(def_id).is_some())
    {
        return Err(DeltaFallbackReason::NewMonoItem(name));
    }
    if matches!(kind, DefKind::Fn | DefKind::AssocFn) {
        let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
        if sig.safety() == hir::Safety::Unsafe {
            return Err(DeltaFallbackReason::EmitFailed(format!(
                "live-patch ineligible: `unsafe fn` `{name}`"
            )));
        }
        if phase_one {
            // An async constructor is an ordinary Fn returning an opaque type.
            // Only the group proof can classify its normalized concrete state.
            if matches!(sig.output().kind(), ty::Alias(..)) {
                return Err(DeltaFallbackReason::NewMonoItem(name));
            }
            for ty in sig.inputs().iter().chain(std::iter::once(&sig.output())) {
                if let Some(why) = find_disallowed_sig_ty(*ty, 0) {
                    return Err(DeltaFallbackReason::EmitFailed(format!(
                        "live-patch ineligible: {why} in `{name}`"
                    )));
                }
            }
        }
    }
    if let Some(local_def_id) = def_id.as_local()
        && let Some(body) = tcx.hir_maybe_body_owned_by(local_def_id)
    {
        let mut scan = LocalBodySafetyScan {
            tcx,
            owner_name: name,
            rejection: None,
        };
        scan.visit_body(body);
        if let Some(msg) = scan.rejection {
            return Err(DeltaFallbackReason::EmitFailed(msg));
        }
    } else {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "live-patch ineligible: missing HIR body for `{name}`"
        )));
    }
    Ok(())
}

/// Validates Phase 1 safe-Rust synchronous eligibility for all dirty roots and newly
/// added local helpers before lowering and object emission.
pub fn check_live_patch_eligibility<'tcx>(
    tcx: TyCtxt<'tcx>,
    root_instances: &[Instance<'tcx>],
    new_local_defs: &HashSet<LocalDefId>,
) -> Result<(), DeltaFallbackReason> {
    for &inst in root_instances {
        check_local_def_safety(tcx, inst.def_id(), true)?;
    }
    for &local_def_id in new_local_defs {
        check_local_def_safety(tcx, local_def_id.to_def_id(), true)?;
    }
    Ok(())
}

// A metadata-only rustc invocation can load standard library crates and their
// private sysroot dependencies (such as `hashbrown`) from `.rmeta` without
// selecting an `.rlib`. Require every reported artifact to live directly in
// the active target's prebuilt sysroot libdir, and require `.rmeta`-only loads
// to correspond to a prebuilt `.rlib` there (excluding compiler-internal
// `rustc-dev` `.rmeta`-only crates).
fn sysroot_runtime(
    dir: &Path,
    artifacts: impl IntoIterator<Item = impl AsRef<Path>>,
    has_rlib: impl Fn(&Path) -> bool,
) -> bool {
    let mut found = false;
    for artifact in artifacts {
        let path = artifact.as_ref();
        if path.parent() != Some(dir) || !crate::lto::is_prebuilt_sysroot_rlib(path) {
            return false;
        }
        match path.extension().and_then(std::ffi::OsStr::to_str) {
            Some("rlib") => found = true,
            Some("rmeta") if has_rlib(&path.with_extension("rlib")) => found = true,
            Some("rmeta") => return false,
            _ => {}
        }
    }
    found
}

// These are runtime implementations behind the operations accepted by the
// group proof. Identify prebuilt sysroot runtime crates by their active target
// metadata location rather than crate name alone, and never authorize a path
// dependency by matching name.
fn bundled_runtime(tcx: TyCtxt<'_>, id: DefId) -> bool {
    if id.is_local() {
        return false;
    }
    let source = tcx.used_crate_source(id.krate);
    if sysroot_runtime(&tcx.sess.target_tlib_path.dir, source.paths(), Path::is_file) {
        return true;
    }
    if tcx.crate_name(id.krate).as_str() == "tokio" {
        let span = tcx.def_span(id).source_callsite();
        let file = tcx.sess.source_map().lookup_source_file(span.lo());
        let rustc_span::FileName::Real(name) = &file.name else {
            return false;
        };
        let Some(path) = name.local_path() else {
            return false;
        };
        let path = path.to_string_lossy().replace('\\', "/");
        return path
            .split_once("/registry/src/index.crates.io-")
            .and_then(|(_, rest)| rest.split('/').nth(1))
            .is_some_and(|pkg| pkg.starts_with("tokio-1."));
    }
    false
}

#[derive(Clone, Copy)]
struct LiveImage<'a, 'tcx> {
    symbols: &'a deps::BaseCodeSymbols<'a>,
    abi: &'a DeltaAbiFingerprint,
    independent: &'a HashSet<Instance<'tcx>>,
}

#[derive(Clone, Copy)]
enum LiveLowerMode<'a, 'tcx> {
    Direct,
    Widened(Option<LiveImage<'a, 'tcx>>),
}

fn lower_live_module<'tcx>(
    tcx: TyCtxt<'tcx>,
    roots: &[Instance<'tcx>],
    private: &[Instance<'tcx>],
    new_defs: &HashSet<LocalDefId>,
    pruned_files: Option<&HashSet<PathBuf>>,
    mode: LiveLowerMode<'_, 'tcx>,
) -> Result<crate::cx::WzModule, DeltaFallbackReason> {
    // Only the exact instances visited by analyze have already passed the proof.
    let (mut checked, mut selector) = match mode {
        LiveLowerMode::Direct => (None, None),
        LiveLowerMode::Widened(image) => {
            let selector = deps::GroupDepSelector::new(tcx, roots, private, image.map(|i| i.symbols))
                .with_graph(
                    image.and_then(|i| i.abi.inline_dependents.get(deps::GRAPH)).map(Vec::as_slice),
                    image.map(|i| i.independent),
                );
            (Some(roots.iter().chain(private).copied().collect::<HashSet<_>>()), Some(selector))
        }
    };
    let mut extra = Vec::new();
    let module = lower_driver_delta_module(
        tcx,
        "wz_live_patch",
        roots,
        private,
        new_defs,
        pruned_files,
        |inst| {
            if let Some(selector) = &mut selector
                && selector.can_route_to_base(inst)
            {
                return Ok(false);
            }
            // Compiler-generated shims still get lowered. Their calls to user
            // code (including generic Drop impls) re-enter this callback.
            if let Some(checked) = &mut checked
                && let ty::InstanceKind::Item(id) = inst.def
                && checked.insert(inst)
                && (id.is_local() || !bundled_runtime(tcx, id))
            {
                closed_group::check_bundled_safety(tcx, inst).map_err(|err| match err {
                    DeltaFallbackReason::EmitFailed(msg) => {
                        DeltaFallbackReason::EmitFailed(format!("{msg} while bundling `{inst}`"))
                    }
                    other => other,
                })?;
                extra.push(inst);
            }
            Ok(true)
        },
    )?;
    // Scan constants once for all additional bodies, before object emission.
    closed_group::check_static_uses(tcx, &extra)?;
    Ok(module)
}

// Do not run mono collection on a successful synchronous edit. In particular,
// never treat the pruner's replacement loop bodies as evidence of non-use.
fn phase_one_or_widen<T>(
    first: Result<T, DeltaFallbackReason>,
    speculative: bool,
    widen: impl FnOnce() -> Result<T, DeltaFallbackReason>,
) -> Result<T, DeltaFallbackReason> {
    use DeltaFallbackReason::*;
    match first {
        Err(NewMonoItem(_) | SignatureChanged(_) | LayoutChanged(_) | InlineFanoutExceeded(_)) => {
            if speculative {
                return Err(InlineFanoutExceeded(
                    "live-patch widening requires unpruned callers".into(),
                ));
            }
            widen()
        }
        result => result,
    }
}

fn verified_manifest(
    path: &Path,
    object: &[u8],
    widened: bool,
    boundaries: &[String],
    private: &[String],
    edges: &[(String, String)],
    report: &serde_json::Value,
) -> Result<serde_json::Value, DeltaFallbackReason> {
    let reject = || {
        DeltaFallbackReason::EmitFailed(
            "live-patch verification failed: invalid symbol report or group mismatch".into(),
        )
    };
    let names = |key: &str| {
        let list = report[key].as_array()?;
        let set = list
            .iter()
            .map(serde_json::Value::as_str)
            .collect::<Option<HashSet<_>>>()?;
        (set.len() == list.len() && !set.contains("")).then_some(set)
    };
    let mut globals = names("defined_functions").ok_or_else(reject)?;
    let locals = names("private_definitions").ok_or_else(reject)?;
    if !(1..=MAX_BOUNDARIES).contains(&boundaries.len())
        || (!widened && (!private.is_empty() || !edges.is_empty()))
        || boundaries
            .iter()
            .any(|s| !globals.remove(s.as_str()) || locals.contains(s.as_str()))
        || !globals.is_empty()
        || private.iter().any(|s| !locals.contains(s.as_str()))
        || !report["has_eh_frame"].is_boolean()
        || report["required_externs"]
            .as_array()
            .is_none_or(|items| items.iter().any(|item| !item.is_string()))
    {
        return Err(reject());
    }
    let mut manifest = serde_json::json!({
        "format": if widened { "wz-live-patch-v2" } else { "wz-live-patch-v1" },
        "object_path": path.to_string_lossy(),
        "object_bytes": object.len(),
        "root_symbols": boundaries,
        "defined_functions": report["defined_functions"],
        "private_definitions": report["private_definitions"],
        "required_externs": report["required_externs"],
        "has_eh_frame": report["has_eh_frame"],
    });
    if widened {
        manifest["object_blake3"] = blake3::hash(object).to_hex().to_string().into();
        manifest["boundaries"] = serde_json::json!(boundaries);
        manifest["widened_inner"] = private.len().into();
        manifest["group_graph"] = serde_json::json!(edges);
    }
    Ok(manifest)
}

/// One request across all rustc attempts. Writing to captured stderr would
/// turn a successful speculative compile into an unpruned retry.
#[derive(Default)]
pub struct PatchTrace {
    revision: Option<usize>,
    lines: Mutex<Vec<u8>>,
}

impl PatchTrace {
    pub fn for_request(live: bool, env: &mut std::collections::HashMap<String, String>) -> Self {
        if !live {
            return Self::default();
        }
        // Consume the supervisor's opt-in before applying the compiler environment.
        let revision = env.remove("__WHIZZLER_LIVE_TRACE_REVISION").and_then(|s| s.parse().ok());
        Self { revision, ..Self::default() }
    }

    pub fn start(&self) -> Option<Instant> {
        self.revision.map(|_| Instant::now())
    }

    fn record(&self, phase: &str, start: Option<Instant>) {
        let (Some(rev), Some(start)) = (self.revision, start) else { return };
        let us = start.elapsed().as_micros();
        if let Ok(mut lines) = self.lines.lock() {
            if lines.is_empty() {
                lines.push(b'\n'); // Separate any unterminated compiler diagnostic.
            }
            let _ = writeln!(lines, "wz-live-trace rev={rev} phase={phase} us={us}");
        }
    }

    pub fn attempt(&self, start: Option<Instant>, paths: Option<&crate::pruning_loader::PrunedPathsSink>) {
        if start.is_none() {
            return;
        }
        let phase = match paths {
            None => "rustc_unpruned",
            Some(p) => match p.lock() {
                Ok(set) if set.is_empty() => "rustc_speculative_empty",
                Ok(_) => "rustc_pruned",
                Err(_) => "rustc_speculative_unknown",
            },
        };
        self.record(phase, start);
    }

    fn timed<T>(&self, phase: &str, work: impl FnOnce() -> T) -> T {
        let start = self.start();
        let result = work();
        self.record(phase, start);
        result
    }

    pub fn take_lines(&self) -> Vec<u8> {
        if self.revision.is_none() {
            return Vec::new();
        }
        self.lines.lock().map(|mut buf| std::mem::take(&mut *buf)).unwrap_or_default()
    }
}

/// Compiles a synchronous edit or proven closed group into an in-memory
/// Mach-O ARM64 or ELF64 (`x86_64`/`aarch64`) object, verifies it against `base_binary`
/// using the dedicated live-image verifier (`wz_core_verify_delta` mode 2) strictly ahead
/// of executable slack checks, and atomically writes `out_obj_path` + `<out>.json`.
pub fn compile_live_patch_in_memory<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
    fast_ctx: DeltaFastContext<'_>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    compile_live_patch_traced(tcx, base_binary, changed_files, out_obj_path, fast_ctx, &PatchTrace::default())
}

pub fn compile_live_patch_traced<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
    fast_ctx: DeltaFastContext<'_>,
    trace: &PatchTrace,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    compile_live_patch_traced_with_prefetch(
        tcx,
        base_binary,
        changed_files,
        out_obj_path,
        fast_ctx,
        trace,
        None,
    )
}

pub fn compile_live_patch_traced_with_prefetch<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
    fast_ctx: DeltaFastContext<'_>,
    trace: &PatchTrace,
    prefetch: Option<&BasePrefetch>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    clear_previous_delta_output(out_obj_path)?;
    let manifest_path = manifest_path_for(out_obj_path);
    clear_previous_delta_output(&manifest_path)?;

    let changed: HashSet<_> = changed_files.iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
        .collect();
    if changed.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }

    let tm = active_target_machine(tcx, Some(out_obj_path.to_path_buf()));
    if tm.opt_level != OptLevel::None
        || tcx.sess.opts.optimize != rustc_session::config::OptLevel::No
    {
        return Err(DeltaFallbackReason::EmitFailed(
            "live-patch requires dev (-O0) build; optimized profiles escalate to True Restart"
                .to_owned(),
        ));
    }
    if !tm.emitter.produces_executable_code() {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "active emitter `{}` does not produce executable machine code",
            tm.emitter.identity()
        )));
    }

    let sidecar_path = resolve_live_patch_sidecar_path(base_binary, out_obj_path, None);
    let loaded_baseline;
    let baseline = match fast_ctx.preloaded_baseline {
        Some(b) => b,
        None => {
            loaded_baseline = DeltaAbiFingerprint::load_from_path(&sidecar_path).map_err(|e| {
                DeltaFallbackReason::BaselineUnavailable(format!(
                    "live-patch ABI sidecar unavailable ({e})"
                ))
            })?;
            &loaded_baseline
        }
    };
    let json = match std::env::var("WHIZZLER_LIVE_ACTIVE_BODIES") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => "{}".into(),
        Err(_) => return Err(revision::invalid()),
    };
    // Keep exactly one request-local copy from index creation through
    // verification. A later save must independently validate its image.
    let bytes = std::sync::OnceLock::new();
    let prefetched_digest = std::sync::OnceLock::new();
    let read_base = || -> Result<&[u8], DeltaFallbackReason> {
        if let Some(pf) = prefetch
            && let Some(res) = pf.get()
        {
            return match res {
                Ok((b, digest)) => {
                    let _ = prefetched_digest.set(digest.as_str());
                    Ok(b.as_slice())
                }
                Err(e) => Err(DeltaFallbackReason::BaseBinaryUnreadable(e.clone())),
            };
        }
        bytes.get_or_init(|| trace.timed("patch_base_read", || fs::read(base_binary)))
            .as_deref().map_err(|e| {
                DeltaFallbackReason::BaseBinaryUnreadable(format!(
                    "failed to read live base binary `{}`: {e}", base_binary.display()
                ))
            })
    };
    let mismatch = |e: String| {
        DeltaFallbackReason::BaselineUnavailable(format!(
            "live-patch ABI sidecar `{}` does not match running image ({e})",
            sidecar_path.display()
        ))
    };
    // Full caller analysis can overlap image validation on large executables.
    // Library requests must first identify the separate consumer image. Avoid
    // any speculative read on the pruned pass, which might need a retry.
    let select = || trace.timed("patch_select", || {
        revision::select(tcx, baseline, &changed, fast_ctx, &json)
    });
    let overlap = fast_ctx.pruned_files.is_none()
        && tcx.crate_types() == [crate::rustc_compat::CrateType::Executable]
        && baseline.artifacts.iter().any(|a| a.size >= LARGE_IMAGE);
    let (selection, prepared) = if overlap {
        let artifacts = &baseline.artifacts;
        std::thread::scope(|scope| {
            let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                verified_symbols(artifacts, base_binary, read_base()?, trace).map_err(mismatch)
            });
            let selected = select();
            let prepared = worker.ok().map(|worker| worker.join().unwrap_or_else(|_| {
                Err(mismatch("live image verification worker failed".into()))
            }));
            (selected, prepared)
        })
    } else {
        (select(), None)
    };
    let revision::Selection {
        group, defs: new_local_defs, widened, symbols: root_syms,
    } = selection?;
    let closed_group::ClosedGroup {
        boundaries: root_instances, private, independent, edges, bodies,
    } = group;
    let symbol = |i: &Instance<'tcx>| tcx.symbol_name(*i).name.to_owned();
    if root_instances.len() > MAX_BOUNDARIES {
        return Err(DeltaFallbackReason::EmitFailed(
            "live-patch ineligible: more than 8 outer boundaries".into(),
        ));
    }

    let consumer = library::image(
        tcx, baseline, base_binary, &root_instances, widened, &new_local_defs,
    )?;
    let image = consumer.as_ref().unwrap_or(baseline);
    let base_symbols = match prepared {
        Some(result) => Some(result?),
        None if widened => Some(verified_symbols(&image.artifacts, base_binary, read_base()?, trace)
            .map_err(mismatch)?),
        None => None,
    };
    let lower_mode = if widened {
        LiveLowerMode::Widened(base_symbols.as_ref().map(|symbols| LiveImage {
            symbols, abi: image, independent: &independent,
        }))
    } else {
        LiveLowerMode::Direct
    };

    let wz_mod = trace.timed("patch_lower", || lower_live_module(
        tcx,
        &root_instances,
        &private,
        &new_local_defs,
        fast_ctx.pruned_files,
        lower_mode,
    ))?;

    let emit_opts = EmitOptions {
        opt_level: OptLevel::None,
        pic: true,
        emit_debug: false,
        object_options: ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: false,
            ..ObjectOptions::default()
        },
    };

    let lib = core_lib().map_err(DeltaFallbackReason::EmitFailed)?;
    let mod_bytes = encode_wz_module_wire(&wz_mod).map_err(DeltaFallbackReason::EmitFailed)?;
    let emit_req = serde_json::json!({
        "mode": "bytes",
        "emitter": tm.emitter.name(),
        "target": wz_mod.ir.target.to_string(),
        "emit_options": emit_opts.to_json(),
        "threads": 1,
        "patchable_o0": false,
        "live_dispatch": false,
        "force_dwarf_unwind": true,
    });
    let obj_bytes = trace.timed("patch_emit", || lib.emit_object(&mod_bytes, &emit_req))
        .map_err(|e| DeltaFallbackReason::EmitFailed(format!("live-patch emit failed: {e}")))?;

    // Verify the emitted bytes before publishing either output.
    let base_bytes = read_base()?;
    if base_symbols.is_none() {
        trace.timed("patch_base_digest", || {
            if let Some(&digest) = prefetched_digest.get() {
                verify_base_bytes_with_digest(&image.artifacts, base_binary, base_bytes.len() as u64, digest)
            } else {
                verify_base_bytes(&image.artifacts, base_binary, base_bytes)
            }
        }).map_err(mismatch)?;
    }
    drop(base_symbols);
    let verify_json = trace.timed("patch_verify", || lib.verify_live_patch(base_bytes, &obj_bytes, true))
        .map_err(|e| DeltaFallbackReason::EmitFailed(format!("live-patch verifier error: {e}")))?;
    if verify_json["ok"].as_bool() != Some(true) {
        let kind = verify_json["reject_kind"].as_str().unwrap_or("Rejected");
        let detail = verify_json["reject_detail"]
            .as_str()
            .unwrap_or("live-patch object rejected");
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "live-patch verification failed ({kind}): {detail}"
        )));
    }
    let inner: Vec<_> = private.iter().map(symbol).collect();
    let mut manifest = verified_manifest(
        out_obj_path, &obj_bytes, widened || consumer.is_some(), &root_syms, &inner, &edges, &verify_json,
    )?;
    manifest["active_bodies"] = serde_json::json!(bodies);

    if let Some(parent) = out_obj_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!(
                "failed to create live-patch output dir `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    save_sidecar_bytes_with(out_obj_path, &obj_bytes, |f, b| f.write_all(b))
        .map_err(DeltaFallbackReason::EmitFailed)?;
    let bytes = manifest.to_string();
    if let Err(e) =
        save_sidecar_bytes_with(&manifest_path, bytes.as_bytes(), |f, b| f.write_all(b))
    {
        clear_previous_delta_output(out_obj_path)?;
        return Err(DeltaFallbackReason::EmitFailed(e));
    }

    let required_externs = collect_module_externs(&wz_mod.ir, Some(&wz_mod.extern_data))
        .into_iter()
        .map(str::to_string)
        .collect();

    Ok(DeltaCompileReport {
        dirty_symbols: root_syms,
        required_externs,
        object_path: Some(out_obj_path.to_path_buf()),
        verify_report: None,
    })
}

#[cfg(test)]
mod tests {
    extern crate rustc_interface;

    use super::*;
    use crate::delta_compile::compute_crate_abi_fingerprint;
    use rustc_driver::{Callbacks, Compilation};
    use rustc_middle::mono::MonoItem;
    use rustc_session::config::OutputTypes;
    use std::process::{Command, ExitCode};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn only_acknowledged_structural_rows_predict_full_analysis() {
        let key = "WHIZZLER_LIVE_ACTIVE_BODIES".to_string();
        let mut env = std::collections::HashMap::new();
        assert!(!needs_full_callers(true, &env));
        for value in ["{}", "bad", r#"{"f":"@not_a_key"}"#] {
            env.insert(key.clone(), value.to_string());
            assert!(!needs_full_callers(true, &env));
        }
        env.insert(key, r#"{"f":"normal","@f::closure":"private"}"#.into());
        assert!(!needs_full_callers(false, &env));
        assert!(needs_full_callers(true, &env));
    }

    #[test]
    fn live_image_digest_matches_whole_file_for_uneven_and_aligned_images() {
        let threshold = LARGE_IMAGE as usize;
        let mut bytes = vec![0; threshold * 2];
        for (i, chunk) in bytes.chunks_mut(blake3::CHUNK_LEN).enumerate() {
            chunk[..8].copy_from_slice(&(i as u64).to_le_bytes());
        }
        for n in [0, threshold - 1, threshold, threshold + 1, threshold * 5 / 4,
                  threshold * 2 - 37, threshold * 2] {
            assert_eq!(image_digest(&bytes[..n]), blake3::hash(&bytes[..n]), "size {n}");
        }
    }

    #[test]
    fn verification_binds_the_bytes_consumed_by_the_verifier() {
        let staged = Path::new("/stage/app");
        let bound = crate::delta_compile::BaselineArtifact {
            path: "/build/app".into(),
            size: 3,
            blake3: blake3::hash(b"old").to_hex().to_string(),
        };
        let artifacts = [bound];
        verify_base_bytes(&artifacts, staged, b"old").unwrap();
        assert!(verify_base_bytes(&artifacts, staged, b"new").is_err());
        assert!(verify_base_bytes(&[], staged, b"old").is_err());
        let trace = PatchTrace::default();
        assert!(verified_symbols(&artifacts, staged, b"new", &trace).is_err());
        let large = vec![0; 32 * 1024 * 1024];
        assert!(verified_symbols(&artifacts, staged, &large, &trace).is_err());
    }

    #[test]
    fn patch_trace_keeps_attempts_and_verification_on_error() {
        let key = "__WHIZZLER_LIVE_TRACE_REVISION";
        let mut env = std::collections::HashMap::from([(key.into(), "23".into())]);
        let trace = PatchTrace::for_request(true, &mut env);
        assert!(!env.contains_key(key));
        let paths = crate::pruning_loader::PrunedPathsSink::default();
        trace.attempt(trace.start(), Some(&paths));
        paths.lock().unwrap().insert("other.rs".into());
        trace.attempt(trace.start(), Some(&paths));
        assert_eq!(trace.timed("patch_verify", || Err::<(), _>("reject")), Err("reject"));
        trace.attempt(trace.start(), None);
        let output = String::from_utf8(trace.take_lines()).unwrap();
        let mut lines = output.trim().lines();
        for phase in ["rustc_speculative_empty", "rustc_pruned", "patch_verify", "rustc_unpruned"] {
            let prefix = format!("wz-live-trace rev=23 phase={phase} us=");
            lines.next().unwrap().strip_prefix(&prefix).unwrap().parse::<u128>().unwrap();
        }
        assert!(lines.next().is_none());
        assert!(trace.take_lines().is_empty());
        for (live, value) in [(true, "bad"), (false, "7")] {
            env.insert(key.into(), value.into());
            let off = PatchTrace::for_request(live, &mut env);
            assert!(off.start().is_none());
            assert!(off.take_lines().is_empty());
        }
    }

    fn lower_edit(old: &str, new: &str) -> Result<(), DeltaFallbackReason> {
        closed_group::tests::edit_with(old, new, |tcx, group| {
            let module = lower_live_module(
                tcx,
                &group.boundaries,
                &group.private,
                &HashSet::new(),
                None,
                LiveLowerMode::Widened(None),
            )?;
            for &inst in &group.private {
                let name = tcx.symbol_name(inst).name;
                assert!(
                    module.ir.functions.iter().any(|f| {
                        f.name == name && f.meta.linkage == wz_ir::Linkage::Internal
                    }),
                    "missing private body {name}"
                );
            }
            Ok(())
        })
        .map(|_| ())
    }

    #[test]
    fn bundled_runtime_requires_matching_sysroot_artifacts() {
        let dir = Path::new("/toolchain/lib/rustlib/test-target/lib");
        let meta = dir.join("libhashbrown-abc.rmeta");
        let lib = dir.join("libhashbrown-abc.rlib");
        let dylib = dir.join("libstd-abc.dylib");
        let std_meta = dir.join("libstd-abc.rmeta");
        let std_lib = dir.join("libstd-abc.rlib");
        let dev_meta = dir.join("libhashbrown-dev.rmeta");
        let driver_dylib = dir.join("librustc_driver-dev.dylib");
        let driver_meta = dir.join("librustc_driver-dev.rmeta");
        let other = Path::new("/other/lib/rustlib/test-target/lib/libhashbrown-abc.rmeta");
        let non_sysroot = Path::new("/workspace/target/debug/deps");
        let dep_meta = non_sysroot.join("libhashbrown-abc.rmeta");
        let dep_lib = non_sysroot.join("libhashbrown-abc.rlib");
        let has_rlib = |p: &Path| {
            p == lib.as_path() || p == std_lib.as_path() || p == dep_lib.as_path()
        };
        assert!(sysroot_runtime(dir, [&meta], &has_rlib));
        assert!(sysroot_runtime(dir, [&lib], &has_rlib));
        assert!(sysroot_runtime(dir, [&meta, &lib], &has_rlib));
        assert!(sysroot_runtime(dir, [&std_meta, &dylib], &has_rlib));
        assert!(!sysroot_runtime(dir, [&dev_meta], &has_rlib));
        assert!(!sysroot_runtime(dir, [&driver_meta, &driver_dylib], &has_rlib));
        assert!(!sysroot_runtime(dir, [&dylib], &has_rlib));
        assert!(!sysroot_runtime(dir, [other], |_| true));
        assert!(!sysroot_runtime(dir, [lib.as_path(), other], &has_rlib));
        assert!(!sysroot_runtime(non_sysroot, [&dep_meta], &has_rlib));
        assert!(!sysroot_runtime(non_sysroot, [&dep_lib], &has_rlib));
        assert!(!sysroot_runtime(dir, std::iter::empty::<&Path>(), &has_rlib));
    }

    struct MetadataOnlyProbe {
        path: PathBuf,
        base: Option<DeltaAbiFingerprint>,
        result: Option<Result<Vec<String>, DeltaFallbackReason>>,
        expect_sysroot_hashbrown: bool,
    }

    impl Callbacks for MetadataOnlyProbe {
        fn config(&mut self, config: &mut rustc_interface::interface::Config) {
            config.opts.output_types = OutputTypes::new(&[]);
        }

        fn after_analysis<'tcx>(
            &mut self,
            _: &rustc_interface::interface::Compiler,
            tcx: TyCtxt<'tcx>,
        ) -> Compilation {
            if let Some(base) = &self.base {
                let files = HashSet::from([self.path.clone()]);
                let proof = closed_group::analyze(tcx, base, &files, &Default::default());
                self.result = Some(proof.and_then(|group| {
                    if self.expect_sysroot_hashbrown {
                        let hashbrown_id = tcx
                            .collect_and_partition_mono_items(())
                            .codegen_units
                            .iter()
                            .flat_map(|cgu| cgu.items().keys())
                            .find_map(|item| match *item {
                                MonoItem::Fn(inst)
                                    if !inst.def_id().is_local()
                                        && tcx.crate_name(inst.def_id().krate).as_str()
                                            == "hashbrown" =>
                                {
                                    Some(inst.def_id())
                                }
                                _ => None,
                            })
                            .expect("expected sysroot hashbrown mono item");
                        let source = tcx.used_crate_source(hashbrown_id.krate);
                        if source.rmeta.is_some() {
                            assert!(
                                source.rlib.is_none(),
                                "expected metadata-only load without rlib: {:?}",
                                (&source.rlib, &source.rmeta)
                            );
                        }
                        assert!(bundled_runtime(tcx, hashbrown_id));
                    }
                    let module = lower_live_module(
                        tcx,
                        &group.boundaries,
                        &group.private,
                        &HashSet::new(),
                        None,
                        LiveLowerMode::Widened(None),
                    )?;
                    Ok(module
                        .ir
                        .functions
                        .into_iter()
                        .filter(|f| f.meta.linkage == wz_ir::Linkage::Internal)
                        .map(|f| f.name)
                        .collect())
                }));
            } else {
                self.base = Some(compute_crate_abi_fingerprint(tcx));
            }
            Compilation::Stop
        }
    }

    fn lower_metadata_only(
        old: &str,
        new: &str,
        extern_dep: Option<(&str, &str)>,
        expect_sysroot_hashbrown: bool,
    ) -> Result<Vec<String>, DeltaFallbackReason> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "wz_live_sysroot_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let path = root.join("main.rs");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let sysroot = Command::new(&rustc)
            .args(["--print", "sysroot"])
            .output()
            .unwrap();
        assert!(sysroot.status.success());
        let mut args = vec![
            "rustc".into(),
            "--edition=2024".into(),
            "--crate-name=fixture".into(),
            "--crate-type=bin".into(),
            "-Copt-level=0".into(),
            "--sysroot".into(),
            String::from_utf8(sysroot.stdout).unwrap().trim().into(),
            path.to_str().unwrap().into(),
            "-o".into(),
            root.join("out").display().to_string(),
        ];
        if let Some((name, dep_src)) = extern_dep {
            let fake_sysroot_lib = root
                .join("lib")
                .join("rustlib")
                .join("fake-target")
                .join("lib");
            fs::create_dir_all(&fake_sysroot_lib).unwrap();
            let dep_rs = root.join(format!("{name}.rs"));
            fs::write(&dep_rs, dep_src).unwrap();
            let out = Command::new(&rustc)
                .args([
                    "--edition=2024",
                    "--crate-type=rlib",
                    "-Copt-level=0",
                    "--emit=metadata,link",
                ])
                .arg(&dep_rs)
                .arg("--out-dir")
                .arg(&fake_sysroot_lib)
                .arg("--crate-name")
                .arg(name)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let dep_rlib = fake_sysroot_lib.join(format!("lib{name}.rlib"));
            let dep_rmeta = fake_sysroot_lib.join(format!("lib{name}.rmeta"));
            assert!(dep_rlib.is_file() && dep_rmeta.is_file());
            args.push(format!("--extern={name}={}", dep_rmeta.display()));
        }
        let mut probe = MetadataOnlyProbe {
            path,
            base: None,
            result: None,
            expect_sysroot_hashbrown,
        };
        for src in [old, new] {
            fs::write(&probe.path, src).unwrap();
            let status = rustc_driver::catch_with_exit_code(|| {
                rustc_driver::compiler_entrypoint(&args, &mut probe);
            });
            assert_eq!(status, ExitCode::SUCCESS);
        }
        let _ = fs::remove_dir_all(root);
        probe.result.unwrap()
    }

    #[test]
    fn metadata_only_lowering_bundles_sysroot_hashbrown_and_rejects_spoofed_extern() {
        let std_map = r#"
            use std::{collections::HashMap, future::Future, pin::Pin};
            async fn work(n: usize) -> u64 {
                let mut map = HashMap::new();
                map.insert(n, 10_u64);
                map.remove(&n).unwrap_or(0)
            }
            fn boxed(n: usize) -> Pin<Box<dyn Future<Output = u64> + Send>> {
                Box::pin(work(n))
            }
            fn main() { drop(boxed(1)); }
        "#;
        let bundled =
            lower_metadata_only(std_map, &std_map.replace("10_u64", "11_u64"), None, true)
                .unwrap();
        assert!(
            bundled.iter().any(|name| name.contains("hashbrown")),
            "expected sysroot hashbrown helper in {bundled:?}"
        );

        let fake_hashbrown = r#"
            pub struct RawTable<T>(pub T);
            impl<T> Drop for RawTable<T> {
                fn drop(&mut self) {
                    let _ = std::hint::black_box(&self.0);
                }
            }
        "#;
        let spoofed = r#"
            use std::{future::Future, pin::Pin};
            async fn work(n: u64) -> u64 {
                let _table = hashbrown::RawTable(n);
                n + 10
            }
            fn boxed(n: u64) -> Pin<Box<dyn Future<Output = u64> + Send>> {
                Box::pin(work(n))
            }
            fn main() { drop(boxed(1)); }
        "#;
        let err = lower_metadata_only(
            spoofed,
            &spoofed.replace("+ 10", "+ 11"),
            Some(("hashbrown", fake_hashbrown)),
            false,
        )
        .unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("unproven bundled body"), "{msg}");
        assert!(msg.contains("hashbrown::RawTable"), "{msg}");
    }

    #[test]
    fn widened_lowering_bundles_core_conversion_in_async_poll() {
        let src = r#"
            use std::{future::Future, pin::Pin};
            async fn work(n: u16) -> u64 { u64::from(n) + 10 }
            fn boxed(n: u16) -> Pin<Box<dyn Future<Output = u64> + Send>> {
                Box::pin(work(n))
            }
            fn main() { drop(boxed(1)); }
        "#;
        lower_edit(src, &src.replace("+ 10", "+ 11")).unwrap();
    }

    #[test]
    fn widened_lowering_checks_helpers_reached_through_drop_glue() {
        let src = r#"
            fn extra<T: Copy>(x: T) -> T { x }
            struct Guard<T>(T);
            impl<T> Drop for Guard<T> {
                fn drop(&mut self) { extra(1_u8); }
            }
            fn h(x: u8) -> u8 { let _g = Guard(x); 1 }
            fn entry() -> u8 { h(1) }
            fn main() { entry(); }
        "#;
        let lower = |s: &str| lower_edit(s, &s.replace("h(x: u8)", "h(x: u16)"));
        lower(src).unwrap();
        let unsafe_body = src.replace("{ x }", "{ unsafe { std::ptr::read(&x) } }");
        let err = lower(&unsafe_body).unwrap_err();
        assert!(format!("{err:?}").contains("unsafe"), "{err:?}");
        assert!(format!("{err:?}").contains("while bundling `extra"), "{err:?}");
        let saved = format!("{src} #[allow(dead_code)] static SAVED: fn(u8) -> u8 = extra::<u8>;");
        let err = lower(&saved).unwrap_err();
        assert!(format!("{err:?}").contains("in a static or constant"), "{err:?}");
    }

    #[test]
    fn widened_lowering_keeps_closures_and_async_bodies_private() {
        let src = r#"
            use std::{future::Future, pin::Pin};
            async fn work() -> u32 { 10 }
            fn boxed() -> Pin<Box<dyn Future<Output = u32>>> { Box::pin(work()) }
            fn entry(n: u32) -> u32 { let f = |x| x + n; f(1) }
            fn main() { drop(boxed()); entry(2); }
        "#;
        let edited = src.replace("10", "11").replace("x + n", "x + n + 1");
        lower_edit(src, &edited).unwrap();
    }

    #[test]
    fn widening_is_lazy_and_never_uses_pruned_callers() {
        assert_eq!(phase_one_or_widen(Ok(7), true, || panic!()).unwrap(), 7);
        let miss = || Err(DeltaFallbackReason::SignatureChanged("private helper".into()));
        let retry = phase_one_or_widen::<usize>(miss(), true, || panic!()).unwrap_err();
        assert!(matches!(retry, DeltaFallbackReason::InlineFanoutExceeded(_)));
        assert!(!is_permanent_live_rejection(Some(&retry)));
        assert_eq!(phase_one_or_widen(miss(), false, || Ok(9)).unwrap(), 9);
        let unsafe_fn = DeltaFallbackReason::EmitFailed("live-patch ineligible: unsafe".into());
        assert!(phase_one_or_widen::<()>(Err(unsafe_fn), false, || panic!()).is_err());
    }

    #[test]
    fn manifest_binds_object_to_exact_exports_and_private_instances() {
        let path = Path::new("live.o");
        let mut report = serde_json::json!({
            "defined_functions": ["a", "b"],
            "private_definitions": ["inner", "drop_glue"],
            "required_externs": [],
            "has_eh_frame": true,
        });
        let roots = ["b".to_owned(), "a".to_owned()];
        let edges = [("b".to_owned(), "inner".to_owned())];
        let build = |report: &serde_json::Value, roots: &[String]| {
            verified_manifest(path, b"obj", true, roots, &["inner".into()], &edges, report)
        };
        let value = build(&report, &roots).unwrap();
        assert_eq!(value["format"], "wz-live-patch-v2");
        assert_eq!(value["object_blake3"], blake3::hash(b"obj").to_hex().to_string());
        assert_eq!(value["root_symbols"], value["boundaries"]);
        assert_eq!(value["widened_inner"], 1);
        assert_eq!(value["group_graph"], serde_json::json!([["b", "inner"]]));
        assert!(build(&report, &roots[..1]).is_err());
        assert!(build(&report, &["a".into(), "a".into()]).is_err());
        report["private_definitions"] = serde_json::json!(["inner", "a"]);
        assert!(build(&report, &roots).is_err());
        report["private_definitions"] = serde_json::json!([]);
        assert!(build(&report, &roots).is_err());
    }

    #[test]
    fn direct_manifest_keeps_verified_locals_without_widening_metadata() {
        let path = Path::new("p.o");
        let report = serde_json::json!({
            "defined_functions": ["entry"], "private_definitions": ["helper"],
            "required_externs": [], "has_eh_frame": true,
        });
        let roots = ["entry".to_owned()];
        let direct = verified_manifest(path, b"x", false, &roots, &[], &[], &report).unwrap();
        assert_eq!(direct["format"], "wz-live-patch-v1");
        assert_eq!(direct["root_symbols"], report["defined_functions"]);
        assert_eq!(direct["private_definitions"], report["private_definitions"]);
        for key in ["object_blake3", "boundaries", "widened_inner", "group_graph"] {
            assert!(direct.get(key).is_none());
        }
        let locals = ["helper".to_owned()];
        assert!(verified_manifest(path, b"x", false, &locals, &[], &[], &report).is_err());
        assert!(verified_manifest(path, b"x", false, &roots, &locals, &[], &report).is_err());

        // The analyzer can widen without retaining any private instances or trace edges.
        let group = verified_manifest(path, b"x", true, &roots, &[], &[], &report).unwrap();
        assert_eq!(group["format"], "wz-live-patch-v2");
        assert_eq!(group["widened_inner"], 0);
        assert_eq!(group["boundaries"], direct["root_symbols"]);
    }

    #[test]
    fn direct_and_widened_manifests_enforce_the_same_boundary_cap() {
        let roots: Vec<_> = (0..9).map(|n| format!("entry{n}")).collect();
        for count in [0, 1, 8, 9] {
            let names = &roots[..count];
            let report = serde_json::json!({
                "defined_functions": names, "private_definitions": [],
                "required_externs": [], "has_eh_frame": true,
            });
            for widened in [false, true] {
                let result =
                    verified_manifest(Path::new("p.o"), b"x", widened, names, &[], &[], &report);
                assert_eq!(result.is_ok(), count == 1 || count == 8);
            }
        }
    }

    #[test]
    fn permanent_rejection_classifies_ineligible_and_verifier_failures() {
        assert!(is_permanent_live_rejection(Some(
            &DeltaFallbackReason::EmitFailed("live-patch ineligible: unsafe block".into())
        )));
        assert!(is_permanent_live_rejection(Some(
            &DeltaFallbackReason::EmitFailed("live-patch verification failed (Tls): x".into())
        )));
        assert!(!is_permanent_live_rejection(Some(
            &DeltaFallbackReason::InlineFanoutExceeded("pruned".into())
        )));
    }

    #[test]
    fn manifest_path_appends_json_suffix() {
        assert_eq!(
            manifest_path_for(Path::new("/tmp/patch-rev2.o")),
            PathBuf::from("/tmp/patch-rev2.o.json")
        );
    }
}
