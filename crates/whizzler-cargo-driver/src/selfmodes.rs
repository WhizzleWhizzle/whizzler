//! The binary's own internal modes (§2.1 row 5): the build-script shim and the
//! whole-tree recorder run inside the depot; `__stage-base` stages the patchable base.

use std::ffi::{OsStr, OsString};
use std::path::Path;

use crate::seams::RunCode;
use crate::voice::{Voice, lines};

/// `--whizzler-build-script <real> <root> [args…]`; `args` is everything after the mode word.
pub fn run_build_script(args: &[OsString]) -> RunCode {
    RunCode(whizzler_depot::run_build_script_shim(args))
}

/// Symlinked build-script shim: reads `(real, root)` from `<argv0>.wz-shim` and forwards `rest`.
pub fn run_build_script_symlink(argv0: &OsStr, rest: &[OsString]) -> RunCode {
    let shim = crate::routing::resolve_build_script_shim_path(argv0)
        .unwrap_or_else(|| Path::new(argv0).to_path_buf());
    let Some((real, root)) = whizzler_depot::read_build_script_shim(&shim) else {
        return RunCode(2);
    };
    let mut full = Vec::with_capacity(rest.len() + 2);
    full.push(real.as_os_str().to_os_string());
    full.push(root.as_os_str().to_os_string());
    full.extend_from_slice(rest);
    let code = whizzler_depot::run_build_script_shim(&full);
    whizzler_depot::materialize_build_script_shim(&shim, &real, &root);
    RunCode(code)
}

/// `__record-replay <job>` consumes the job's private listing when supplied.
pub fn record_cast_job(args: &[OsString]) -> RunCode {
    match args {
        [job] => RunCode(whizzler_depot::run_cast_recorder(job)),
        _ => Voice::for_stderr().failure(&lines::record_job_missing()),
    }
}

/// `__stage-base <prev> <prepared>` (§2.9): builds the patchable base and its symbol
/// index next to the snapshot. Always exits 0: a failure only means the base is unused.
pub fn stage_base(args: Vec<OsString>) -> RunCode {
    if let [prev, prepared] = args.as_slice() {
        let prev_path = Path::new(prev);
        if let Some(dir) = prev_path.parent() {
            crate::splice::image::complete_pending_snapshot_in_dir(dir);
        }
        stage_now(prev_path, Path::new(prepared));
    }
    RunCode::OK
}

/// `__note-hotedit <job>` indexes the listing owned by the job. Keep the path in
/// the tokenized payload so the worker can clean it up even on supersession.
/// Always exits 0: a failure only means the next edit falls back to Cargo.
pub fn note_hotedit(args: &[OsString]) -> RunCode {
    if let [job] = args {
        crate::hotedit::run_note_build_job(Path::new(job));
    }
    RunCode::OK
}

/// `__prewarm-pool <job>`: boots warm `whizzlerd-v2` workers in the background right
/// after a cold build or whole-tree `cast` restore finishes so subsequent warm edits
/// hit resident workers without paying dyld startup. Always exits 0.
pub fn prewarm_pool(args: &[OsString]) -> RunCode {
    if let [job] = args {
        crate::pool::run_prewarm_pool_job(Path::new(job));
    }
    RunCode::OK
}

/// `__auto-trim <depot_root> <home>`: enforces the configured depot size cap in the
/// background under `LatchKind::Trim`. Always exits 0.
pub fn auto_trim(args: &[OsString]) -> RunCode {
    if let [depot_root, home] = args {
        crate::frontdesk::upkeep::run_auto_trim_job(Path::new(depot_root), Path::new(home));
    }
    RunCode::OK
}

/// `__sweep-target <shelf> [<home>]`: removes superseded hashed artifacts older than 1 hour from
/// a Cargo profile directory in the background. Always exits 0.
pub fn sweep_target(args: &[OsString]) -> RunCode {
    match args {
        [shelf, home] => crate::frontdesk::upkeep::run_sweep_target_job(Path::new(home), Path::new(shelf)),
        [shelf] => {
            let home = whizzler_depot::home_base();
            crate::frontdesk::upkeep::run_sweep_target_job(&home, Path::new(shelf));
        }
        _ => {}
    }
    RunCode::OK
}

/// `__shelve-staged <job>`: shelves a staged standalone unit into the depot in the
/// background without blocking the build's exit. Always exits 0.
pub fn shelve_staged(args: &[OsString]) -> RunCode {
    if let [job] = args {
        crate::frontdesk::shelf_worker::run_detached_shelve_job(Path::new(job));
    }
    RunCode::OK
}

/// Prepares `prepared` from `prev` unless it already matches, under a per-directory lock
/// so a background preparer and a fast edit never write the same files at once.
pub fn stage_now(prev: &Path, prepared: &Path) {
    let lock_path = prepared.with_extension("prepared.lock");
    let Ok(lock) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path) else { return };
    if lock.lock().is_err() {
        return;
    }
    if wz_patcher::prepared_base_matches_source(prev, prepared) {
        return;
    }
    ready_stage_copy(prev, prepared);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn ready_stage_copy(prev: &Path, prepared: &Path) {
    let _ = wz_patcher::arm64_macho::prepare_patchable_base(prev, prepared);
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn ready_stage_copy(prev: &Path, prepared: &Path) {
    let mut map = prev.as_os_str().to_owned();
    map.push(".map");
    let _ = wz_patcher::x86_64_pe::prepare_patchable_pe_base(prev, Path::new(&map), prepared);
}

#[cfg(all(windows, target_arch = "aarch64"))]
fn ready_stage_copy(prev: &Path, prepared: &Path) {
    let mut map = prev.as_os_str().to_owned();
    map.push(".map");
    let _ = wz_patcher::aarch64_pe::prepare_patchable_pe_arm64_base(prev, Path::new(&map), prepared);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn ready_stage_copy(prev: &Path, prepared: &Path) {
    let _ = wz_patcher::x86_64_elf::prepare_patchable_elf_base(prev, prepared);
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn ready_stage_copy(prev: &Path, prepared: &Path) {
    let _ = wz_patcher::aarch64_elf::prepare_patchable_elf_aarch64_base_sidecar(prev, prepared);
}

#[cfg(not(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64"),
    all(windows, target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
)))]
fn ready_stage_copy(_prev: &Path, _prepared: &Path) {}
