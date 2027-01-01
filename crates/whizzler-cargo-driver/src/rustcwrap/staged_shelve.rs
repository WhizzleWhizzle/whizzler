//! Staged and asynchronous unit shelving for the depot route (§2.4 step 6, TS-1574).
//!
//! Shared identically by synchronous [`shelve_unit`] and the persistent background
//! [`crate::frontdesk::shelf_worker`] so both paths produce bit-identical depot records.
//! Owned dock-staged files handed to [`shelve_owned_staged_unit`] use single-pass
//! move-in-place ingestion (`put_staged_file_digest*`) on non-CoW filesystems such as
//! Windows NTFS to eliminate 2x write amplification.

use std::fs::Metadata;
use std::path::{Component, Path, PathBuf};

use whizzler_depot::{Depot, HexKey, UnitOutput, UnitRecord, WriteOutcome};

use crate::rustcwrap::depot_route::{UnitKey, VariantFacts};
use crate::rustcwrap::UnitJob;

/// Joins a slash-separated relative path onto `base` using platform-native separators
/// (required for Windows verbatim `\\?\` paths, which reject embedded `/`).
pub(crate) fn join_rel_path(base: &Path, rel: &str) -> PathBuf {
    let mut out = base.to_path_buf();
    for comp in Path::new(rel).components() {
        if let Component::Normal(part) = comp {
            out.push(part);
        }
    }
    out
}

fn executable(meta: &Metadata) -> bool {
    const ANY_EXEC_BIT: u32 = 0o111;
    #[cfg(unix)]
    let mode = std::os::unix::fs::PermissionsExt::mode(&meta.permissions());
    #[cfg(not(unix))]
    let mode = {
        let _ = meta;
        0
    };
    mode & ANY_EXEC_BIT != 0
}

/// A fresh compile's result, ready for the depot.
pub struct Harvest<'a> {
    pub key: &'a UnitKey,
    pub variant: &'a VariantFacts,
    pub depinfo_path: &'a Path,
    pub depinfo_text: &'a str,
    pub stderr: &'a [u8],
    pub stdout: &'a [u8],
    pub outputs: &'a [PathBuf],
    pub compile_ms: u64,
}

/// Minimum combined output size (bytes) before `shelve_unit` fans output ingestion across
/// OS threads. Below this threshold, sequential ingestion avoids thread-spawn overhead.
const SHELVE_PARALLEL_MIN_BYTES: u64 = 512 * 1024;

fn should_parallel_shelve(output_count: usize, total_bytes: u64) -> bool {
    output_count >= 2 && total_bytes >= SHELVE_PARALLEL_MIN_BYTES
}

/// Output identities and total byte size of a newly stored unit.
pub struct ShelvedUnit {
    pub identities: Vec<(PathBuf, HexKey)>,
    pub bytes: u64,
}

/// One output file ready for depot ingestion (either from `out_dir` synchronously or from
/// a dock staging directory in the background shelf worker).
#[derive(Clone, Debug)]
pub struct StagedOutput {
    pub source_path: PathBuf,
    pub rel_path: String,
    pub executable: bool,
}

/// Validated, self-contained inputs for storing one compiled unit into a [`Depot`].
#[derive(Clone, Debug)]
pub struct StagedUnit {
    pub primary: HexKey,
    pub variant: HexKey,
    pub label: String,
    pub compile_ms: u64,
    pub inputs: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
    pub depinfo_name: String,
    pub depinfo_text: String,
    pub stderr_text: String,
    pub leak_needles: Vec<String>,
    pub outputs: Vec<StagedOutput>,
}

fn prepare_staged_unit(job: &UnitJob<'_>, harvest: &Harvest<'_>) -> Result<StagedUnit, String> {
    let t = &job.relocation.templates;
    let out_dir = job.line.out_dir.as_deref().ok_or("no --out-dir")?;
    if !harvest.variant.settled {
        return Err("an input changed during the compile".into());
    }
    if !harvest.stdout.is_empty() {
        return Err("the compiler wrote to stdout".into());
    }
    let stderr = std::str::from_utf8(harvest.stderr).map_err(|_| "stderr is not UTF-8".to_string())?;
    let stderr_text = t.apply(stderr);
    let depinfo_text = t.apply(harvest.depinfo_text);
    if job.relocation.relocated && (t.mentions_any(stderr_text.as_bytes()) || t.mentions_any(depinfo_text.as_bytes())) {
        return Err("diagnostics name a path that cannot be relocated".into());
    }
    let depinfo_name = harvest
        .depinfo_path
        .strip_prefix(out_dir)
        .ok()
        .and_then(Path::to_str)
        .ok_or("the dep-info file is outside the output directory")?
        .to_string();
    let leak_needles: Vec<String> = if job.relocation.relocated {
        job.relocation
            .leak_marks
            .iter()
            .filter(|m| !m.is_empty())
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let mut outputs = Vec::with_capacity(harvest.outputs.len());
    for path in harvest.outputs {
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        let rel_path = path
            .strip_prefix(out_dir)
            .ok()
            .and_then(Path::to_str)
            .ok_or("an output is outside the output directory")?;
        outputs.push(StagedOutput {
            source_path: path.clone(),
            rel_path: rel_path.replace('\\', "/"),
            executable: executable(&meta),
        });
    }
    Ok(StagedUnit {
        primary: harvest.key.primary,
        variant: harvest.variant.key(),
        label: job.krate.clone(),
        compile_ms: harvest.compile_ms,
        inputs: harvest.variant.inputs.clone(),
        env: harvest.variant.env.clone(),
        depinfo_name,
        depinfo_text,
        stderr_text,
        leak_needles,
        outputs,
    })
}

fn shelve_staged_unit_inner(
    depot: &Depot,
    unit: &StagedUnit,
    consume_staged: bool,
) -> Result<Option<ShelvedUnit>, String> {
    let leak_needles: Vec<&[u8]> = unit
        .leak_needles
        .iter()
        .map(String::as_bytes)
        .filter(|m| !m.is_empty())
        .collect();
    let output_metas: Vec<(&StagedOutput, Metadata)> = unit
        .outputs
        .iter()
        .map(|out| std::fs::metadata(&out.source_path).map(|meta| (out, meta)).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let total_bytes: u64 = output_metas.iter().fold(0u64, |acc, (_, meta)| acc.saturating_add(meta.len()));
    let ingest_one = |(out, _meta): (&StagedOutput, &Metadata)| -> Result<(UnitOutput, (PathBuf, HexKey), u64), String> {
        // MSVC `.pdb` symbol sidecars and macOS `.dSYM` DWARF debug bundles embed
        // debug path metadata by design; `.exe`/`.dll`/`.dylib`/`.rlib` outputs remain
        // strictly scanned for workspace leaks in the same single streaming pass.
        let is_pdb = out.source_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdb"));
        let is_dsym = out.rel_path.contains(".dSYM/");
        let receipt = if !leak_needles.is_empty() && !is_pdb && !is_dsym {
            let res = if consume_staged {
                depot.put_staged_file_digest_if_clean(&out.source_path, &leak_needles)
            } else {
                depot.put_file_digest_if_clean(&out.source_path, &leak_needles)
            };
            match res.map_err(|e| e.to_string())? {
                Some(r) => r,
                None => return Err(format!("{} embeds the workspace path", out.source_path.display())),
            }
        } else if consume_staged {
            depot.put_staged_file_digest(&out.source_path).map_err(|e| e.to_string())?
        } else {
            depot.put_file_digest(&out.source_path).map_err(|e| e.to_string())?
        };
        let rec_out = UnitOutput {
            rel_path: out.rel_path.clone(),
            key: receipt.key,
            size: receipt.size,
            executable: out.executable,
        };
        Ok((rec_out, (out.source_path.clone(), receipt.key), receipt.size))
    };
    let ingested: Vec<(UnitOutput, (PathBuf, HexKey), u64)> = if should_parallel_shelve(output_metas.len(), total_bytes) {
        std::thread::scope(|s| {
            let handles: Vec<_> = output_metas
                .iter()
                .map(|(out, meta)| s.spawn(move || ingest_one((out, meta))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "shelve worker panicked".to_string())?)
                .collect::<Result<Vec<_>, _>>()
        })?
    } else {
        output_metas
            .iter()
            .map(|(out, meta)| ingest_one((out, meta)))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut outputs = Vec::with_capacity(ingested.len());
    let mut identities = Vec::with_capacity(ingested.len());
    let mut bytes = 0u64;
    for (out, ident, size) in ingested {
        outputs.push(out);
        identities.push(ident);
        bytes += size;
    }
    let record = UnitRecord {
        label: unit.label.clone(),
        created_secs: whizzler_depot::unix_now(),
        compile_ms: unit.compile_ms,
        inputs: unit.inputs.clone(),
        env: unit.env.clone(),
        outputs,
        depinfo: Some((
            unit.depinfo_name.clone(),
            depot.payload_from(unit.depinfo_text.as_bytes()).map_err(|e| e.to_string())?,
        )),
        stderr: depot.payload_from(unit.stderr_text.as_bytes()).map_err(|e| e.to_string())?,
        stdout: whizzler_depot::Payload::Empty,
    };
    match depot
        .write_unit_unsynced(&unit.primary, &unit.variant, &record)
        .map_err(|e| e.to_string())?
    {
        WriteOutcome::Written => Ok(Some(ShelvedUnit { identities, bytes })),
        WriteOutcome::SkippedBusy => Ok(None),
    }
}

/// Core unit shelving for live `out_dir` outputs (non-consuming).
pub fn shelve_staged_unit(depot: &Depot, unit: &StagedUnit) -> Result<Option<ShelvedUnit>, String> {
    shelve_staged_unit_inner(depot, unit, false)
}

/// Core unit shelving for owned files already staged inside `<depot>/ed1/dock/stage-*`.
/// Moves staged files directly into `ed1/bare/<shard>/<key>` on non-CoW filesystems
/// (such as Windows NTFS) in a single read/hash pass with zero second file copy.
pub fn shelve_owned_staged_unit(depot: &Depot, unit: &StagedUnit) -> Result<Option<ShelvedUnit>, String> {
    shelve_staged_unit_inner(depot, unit, true)
}

/// Returns `true` when this unit may be staged into `$depot/ed1/dock/` (via CoW clone on
/// APFS/Btrfs/ReFS or single-write byte copy + move-in-place on NTFS/ext4) and shelved
/// asynchronously by the persistent frontdesk worker.
///
/// Build scripts (`build_script_*`), `.dylib` / frozen-exec outputs (which hard-link and
/// `chmod 0o555`), unsettled inputs, stdout-writing compiles, unsupported platforms, and
/// `WHIZZLER_ASYNC_SHELVE=0` remain strictly synchronous.
pub fn can_async_shelve(job: &UnitJob<'_>, harvest: &Harvest<'_>) -> bool {
    if !crate::frontdesk::shelf_worker::async_shelve_enabled(job.base_env) {
        return false;
    }
    if job
        .base_env
        .present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        .is_none()
    {
        return false;
    }
    if !harvest.variant.settled || !harvest.stdout.is_empty() {
        return false;
    }
    if crate::rustcwrap::postunit::requires_sync_shelve(job, harvest.outputs) {
        return false;
    }
    true
}

/// Synchronously stages compiled outputs into `$depot/ed1/dock/stage-<pid>-<seq>/` using
/// zero-copy CoW clone (`clonefile` on macOS, `FICLONE` on Linux, ReFS block clone on
/// Windows Dev Drive) or byte-copy fallback (moved in place by the shelf worker on NTFS),
/// and enqueues shelving with the persistent frontdesk worker.
///
/// Any path in `deferred_wzids` has its `<orig_path>.wzid` sidecar written by the shelf
/// worker right after single-pass `shelve_owned_staged_unit` finishes (avoiding
/// double-hashing large `.rlib` archives synchronously on the caller thread).
///
/// - `Ok(true)`: enqueued and ownership of `stage_dir` transferred to the shelf worker.
/// - `Ok(false)`: staging or socket enqueue failed (`stage_dir` already removed); caller
///   should fall back cleanly to synchronous [`shelve_unit`].
/// - `Err(why)`: unit failed static cacheability validation (no need to retry sync).
pub fn try_async_shelve(
    depot: &Depot,
    job: &UnitJob<'_>,
    harvest: &Harvest<'_>,
    unit_id: Option<&HexKey>,
    complete: bool,
    deferred_wzids: &[PathBuf],
) -> Result<bool, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

    let Some(sock_path) = job
        .base_env
        .present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        .map(PathBuf::from)
    else {
        return Ok(false);
    };
    let prepared = prepare_staged_unit(job, harvest)?;

    struct StageDirGuard {
        path: PathBuf,
        armed: bool,
    }
    impl Drop for StageDirGuard {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    let dock_root = depot.base().join("dock");
    if whizzler_depot::mint_owner_dirs(&dock_root).is_err() {
        return Ok(false);
    }
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = dock_root.join(format!("stage-{}-{seq}", std::process::id()));
    if whizzler_depot::mint_owner_dirs(&stage_dir).is_err() {
        return Ok(false);
    }
    let mut guard = StageDirGuard { path: stage_dir.clone(), armed: true };

    let mut staged_outputs = Vec::with_capacity(prepared.outputs.len());
    let mut wzid_targets = Vec::with_capacity(deferred_wzids.len());
    for out in &prepared.outputs {
        let dest = join_rel_path(&stage_dir, &out.rel_path);
        if let Some(parent) = dest.parent()
            && parent != stage_dir
            && whizzler_depot::mint_owner_dirs(parent).is_err()
        {
            return Ok(false);
        }
        if whizzler_depot::stage_for_shelve(&out.source_path, &dest, out.executable).is_err() {
            return Ok(false);
        }
        if deferred_wzids.iter().any(|p| p == &out.source_path) {
            wzid_targets.push((out.rel_path.clone(), out.source_path.clone()));
        }
        staged_outputs.push((out.rel_path.clone(), out.executable));
    }

    let payload = crate::frontdesk::shelf_worker::ShelvePayload {
        depot_root: depot.root().to_path_buf(),
        stage_dir,
        primary: prepared.primary,
        variant: prepared.variant,
        label: prepared.label,
        compile_ms: prepared.compile_ms,
        inputs: prepared.inputs,
        env: prepared.env,
        depinfo_name: prepared.depinfo_name,
        depinfo_text: prepared.depinfo_text,
        stderr_text: prepared.stderr_text,
        leak_needles: prepared.leak_needles,
        outputs: staged_outputs,
        wzid_targets,
        unit_id: unit_id.copied(),
        complete,
    };
    if crate::frontdesk::shelf_worker::enqueue_shelve(&sock_path, &payload) {
        guard.armed = false;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Stages compiled outputs into `$depot/ed1/dock/stage-<pid>-<seq>/` via CoW clone and
/// spawns a detached `whizzler __shelve-staged <job>` worker that stores the unit into
/// the depot after the current build exits (zero blocking on `ShelfWorker::drain`).
pub fn try_detached_shelve(
    depot: &Depot,
    job: &UnitJob<'_>,
    harvest: &Harvest<'_>,
    unit_id: Option<&HexKey>,
    complete: bool,
) -> Result<bool, String> {
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    static DETACHED_SEQ: AtomicU64 = AtomicU64::new(0);

    let Ok(self_exe) = std::env::current_exe() else { return Ok(false) };
    let prepared = prepare_staged_unit(job, harvest)?;

    struct StageDirGuard {
        path: PathBuf,
        armed: bool,
    }
    impl Drop for StageDirGuard {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    let dock_root = depot.base().join("dock");
    if whizzler_depot::mint_owner_dirs(&dock_root).is_err() {
        return Ok(false);
    }
    let seq = DETACHED_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = dock_root.join(format!("stage-bg-{}-{seq}", std::process::id()));
    if whizzler_depot::mint_owner_dirs(&stage_dir).is_err() {
        return Ok(false);
    }
    let mut guard = StageDirGuard { path: stage_dir.clone(), armed: true };

    let mut staged_outputs = Vec::with_capacity(prepared.outputs.len());
    for out in &prepared.outputs {
        let dest = join_rel_path(&stage_dir, &out.rel_path);
        if let Some(parent) = dest.parent()
            && parent != stage_dir
            && whizzler_depot::mint_owner_dirs(parent).is_err()
        {
            return Ok(false);
        }
        if whizzler_depot::stage_for_shelve(&out.source_path, &dest, out.executable).is_err() {
            return Ok(false);
        }
        staged_outputs.push((out.rel_path.clone(), out.executable));
    }

    let payload = crate::frontdesk::shelf_worker::ShelvePayload {
        depot_root: depot.root().to_path_buf(),
        stage_dir: stage_dir.clone(),
        primary: prepared.primary,
        variant: prepared.variant,
        label: prepared.label,
        compile_ms: prepared.compile_ms,
        inputs: prepared.inputs,
        env: prepared.env,
        depinfo_name: prepared.depinfo_name,
        depinfo_text: prepared.depinfo_text,
        stderr_text: prepared.stderr_text,
        leak_needles: prepared.leak_needles,
        outputs: staged_outputs,
        wzid_targets: Vec::new(),
        unit_id: unit_id.copied(),
        complete,
    };
    let Some(bytes) = crate::frontdesk::shelf_worker::encode_detached_shelve_payload(&payload) else {
        return Ok(false);
    };
    let job_file = stage_dir.join("wz-detached-shelve.json");
    if std::fs::write(&job_file, bytes).is_err() {
        return Ok(false);
    }
    let mut cmd = Command::new(&self_exe);
    cmd.arg(crate::routing::MODE_SHELVE_STAGED)
        .arg(&job_file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if cmd.spawn().is_ok() {
        guard.armed = false;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Stores a fresh compile. `Ok(None)` when another writer held the entry; `Err` says
/// why nothing may be stored. Returns the output identities and total byte size when stored.
pub fn shelve_unit(depot: &Depot, job: &UnitJob<'_>, harvest: &Harvest<'_>) -> Result<Option<ShelvedUnit>, String> {
    let prepared = prepare_staged_unit(job, harvest)?;
    shelve_staged_unit(depot, &prepared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::child::ConductorEnv;
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::route::read_handoff;
    use whizzler_depot::digest_file;

    #[test]
    fn shelve_unit_gates_thread_scope_on_output_bytes_threshold() {
        assert!(!should_parallel_shelve(0, 0));
        assert!(!should_parallel_shelve(1, SHELVE_PARALLEL_MIN_BYTES * 4));
        assert!(!should_parallel_shelve(2, 0));
        assert!(!should_parallel_shelve(2, SHELVE_PARALLEL_MIN_BYTES - 1));
        assert!(should_parallel_shelve(2, SHELVE_PARALLEL_MIN_BYTES));
        assert!(should_parallel_shelve(3, SHELVE_PARALLEL_MIN_BYTES + 1));

        // End-to-end shelve_unit works identically on both sides of the 512 KiB threshold.
        for (tag, payload_len) in [("small-seq", 2 * 1024usize), ("large-par", 300 * 1024usize)] {
            let base = crate::chores::burrow::scratch_den(&format!("shelve-thresh-{tag}"));
            let depot_root = base.join("depot");
            whizzler_depot::claim_root_dir(&depot_root).unwrap();
            let depot = Depot::at(depot_root);
            let out_dir = base.join("out");
            std::fs::create_dir_all(&out_dir).unwrap();
            let rlib = out_dir.join("libdemo-1.rlib");
            let rmeta = out_dir.join("libdemo-1.rmeta");
            let depinfo = out_dir.join("demo-1.d");
            std::fs::write(&rlib, vec![b'R'; payload_len]).unwrap();
            std::fs::write(&rmeta, vec![b'M'; payload_len]).unwrap();
            let depinfo_text = format!("{}: src/lib.rs\n", depinfo.display());
            std::fs::write(&depinfo, &depinfo_text).unwrap();

            let handoff = read_handoff(&ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "llvm".into())])).unwrap();
            let words = vec![
                "--crate-name".into(),
                "demo".into(),
                "src/lib.rs".into(),
                "--crate-type".into(),
                "lib".into(),
                "--emit=dep-info,metadata,link".into(),
                "--out-dir".into(),
                out_dir.to_string_lossy().into_owned(),
            ];
            let line = read_rustc_line(words).unwrap();
            let env = ConductorEnv::default();
            let programs = [PathBuf::from("/nonexistent-wz/rustc")];
            let job = UnitJob {
                handoff: &handoff,
                line: &line,
                programs: &programs,
                cwd: base.clone(),
                base_env: &env,
                dress: Default::default(),
                relocation: Default::default(),
                krate: "demo".into(),
                engine: crate::keys::LLVM_ENGINE.into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            let key = UnitKey { primary: whizzler_depot::hash_of_bytes(tag.as_bytes()), complete: true };
            let variant = VariantFacts { inputs: Vec::new(), env: Vec::new(), settled: true };
            let outputs = vec![rlib.clone(), rmeta.clone()];
            let harvest = Harvest {
                key: &key,
                variant: &variant,
                depinfo_path: &depinfo,
                depinfo_text: &depinfo_text,
                stderr: b"",
                stdout: b"",
                outputs: &outputs,
                compile_ms: 5,
            };
            let shelved = shelve_unit(&depot, &job, &harvest).unwrap().expect("unit stored");
            assert_eq!(shelved.bytes, (payload_len * 2) as u64);
            assert_eq!(shelved.identities.len(), 2);
            assert_eq!(shelved.identities[0], (rlib.clone(), digest_file(&rlib).unwrap().0));
            assert_eq!(shelved.identities[1], (rmeta.clone(), digest_file(&rmeta).unwrap().0));
            let _ = std::fs::remove_dir_all(&base);
        }
    }
}
