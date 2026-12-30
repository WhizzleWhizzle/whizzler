//! `after_expansion` fast-delta helpers and concurrent artifact BLAKE3 prefetching
//! shared by `whizzlerd-v2` so `.rlib` verification overlaps `rustc` frontend work.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;

use rustc_driver::Compilation;
use rustc_middle::ty::TyCtxt;
use rustc_span::source_map::FileLoader;

use crate::delta_compile::{
    DRIVER_ABI_SUFFIX, DeltaAbiFingerprint, DeltaFallbackReason, DeltaFastContext,
    compile_driver_rlib_delta_with_context, compile_hotpatch_direct_with_context,
    driver_sidecar_path, hash_file, try_compile_delta_with_context,
};
use crate::live_patch::{BasePrefetch, PatchTrace, compile_live_patch_traced_with_prefetch};
use crate::pruning_loader::{
    FileFingerprint, PrunedPathsSink, ReadDigestsSink, make_pruning_file_loader_with_digests,
    make_speculative_pruning_file_loader_with_digests,
};
use crate::targeted_check::{args_deny_pruning_sensitive_lint, verify_dirty_files_after_expansion};
use crate::targeted_prune::make_after_expansion_delta_file_loader;

/// Speculative pruning and `after_expansion` fast-delta plan for one daemon request.
pub struct SpeculativePlan {
    pub after_expansion_fast_delta: bool,
    pub skip_prune_files: HashSet<PathBuf>,
}

/// Computes whether `after_expansion` header-less fast delta applies and which
/// untouched files must remain unpruned verbatim.
pub fn plan_speculative_delta(
    speculative_pruning: bool,
    rustc_args: &[String],
    preloaded_baseline: Option<&DeltaAbiFingerprint>,
    crate_root_rs: Option<&Path>,
) -> SpeculativePlan {
    let after_expansion_fast_delta =
        speculative_pruning && args_deny_pruning_sensitive_lint(rustc_args).is_none();
    let mut skip_prune_files: HashSet<PathBuf> = if speculative_pruning
        && let Some(base) = preloaded_baseline
    {
        base.inline_callee_files.iter().map(PathBuf::from).collect()
    } else {
        HashSet::new()
    };
    if speculative_pruning
        && !after_expansion_fast_delta
        && let Some(root_rs) = crate_root_rs
    {
        if let Ok(canon) = fs::canonicalize(root_rs) {
            skip_prune_files.insert(canon);
        }
        skip_prune_files.insert(root_rs.to_path_buf());
    }
    SpeculativePlan { after_expansion_fast_delta, skip_prune_files }
}

/// Selects the appropriate `FileLoader` for a non-prewarm daemon compilation.
pub fn build_daemon_file_loader(
    after_expansion_fast_delta: bool,
    speculative_pruning: bool,
    prune_untouched: bool,
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    pruned_paths: Option<&PrunedPathsSink>,
    read_digests: &ReadDigestsSink,
) -> Option<Box<dyn FileLoader + Send + Sync>> {
    if after_expansion_fast_delta
        && let Some(sink) = pruned_paths
    {
        Some(make_after_expansion_delta_file_loader(
            changed_files,
            skip_prune_files,
            std::sync::Arc::clone(sink),
            std::sync::Arc::clone(read_digests),
        ))
    } else if speculative_pruning
        && let Some(sink) = pruned_paths
    {
        Some(make_speculative_pruning_file_loader_with_digests(
            changed_files,
            skip_prune_files,
            std::sync::Arc::clone(sink),
            std::sync::Arc::clone(read_digests),
        ))
    } else if prune_untouched || !changed_files.is_empty() {
        Some(make_pruning_file_loader_with_digests(
            changed_files,
            std::sync::Arc::clone(read_digests),
        ))
    } else {
        None
    }
}

struct PrefetchedArtifact {
    canonical: PathBuf,
    fp: FileFingerprint,
    size: u64,
    blake3: String,
}

/// Hashes a baseline `.rlib` (or its `.whizzler-base-rlib` backup) on a background
/// thread concurrently with `rustc` frontend execution, re-verifying its metadata
/// [`FileFingerprint`] before returning the digest.
pub struct ArtifactHashPrefetch {
    handle: Mutex<Option<JoinHandle<Option<PrefetchedArtifact>>>>,
    ready: OnceLock<Option<PrefetchedArtifact>>,
}

impl ArtifactHashPrefetch {
    /// Spawns background BLAKE3 hashing when `delta_rlib` is an `.rlib` path whose
    /// artifact or `.whizzler-base-rlib` backup currently exists on disk.
    pub fn spawn_for_delta_rlib(delta_rlib: &Path) -> Option<Self> {
        if delta_rlib.extension().is_none_or(|e| e != "rlib") {
            return None;
        }
        let target = if delta_rlib.exists() {
            delta_rlib.to_path_buf()
        } else {
            let backup = driver_sidecar_path(delta_rlib, "whizzler-base-rlib");
            if backup.exists() { backup } else { return None; }
        };
        let handle = std::thread::Builder::new()
            .name("wz-rlib-prefetch".into())
            .spawn(move || {
                let canonical = fs::canonicalize(&target).ok()?;
                let pre_fp = FileFingerprint::capture(&canonical)?;
                let (size, blake3) = hash_file(&canonical).ok()?;
                let post_fp = FileFingerprint::capture(&canonical)?;
                let meta_len = fs::metadata(&canonical).ok()?.len();
                if pre_fp != post_fp || size != meta_len {
                    return None;
                }
                Some(PrefetchedArtifact { canonical, fp: post_fp, size, blake3 })
            })
            .ok()?;
        Some(Self { handle: Mutex::new(Some(handle)), ready: OnceLock::new() })
    }

    /// Returns `(canonical_path, size, blake3_hex)` only if `target` resolves to the
    /// exact prefetched file and its on-disk [`FileFingerprint`] is still unchanged.
    pub fn verified_for(&self, target: &Path) -> Option<(&Path, u64, &str)> {
        let entry = self.ready.get_or_init(|| {
            let h = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take()?;
            h.join().ok().flatten()
        });
        let item = entry.as_ref()?;
        let canon = fs::canonicalize(target).ok()?;
        if canon != item.canonical || FileFingerprint::capture(&item.canonical)? != item.fp {
            return None;
        }
        Some((item.canonical.as_path(), item.size, item.blake3.as_str()))
    }
}

impl Drop for ArtifactHashPrefetch {
    fn drop(&mut self) {
        if let Some(h) = self.handle.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }
}

/// Verifies a `.rlib` artifact (or its `.whizzler-base-rlib` backup) against `baseline`,
/// reusing a fingerprint-verified concurrent prefetch when available.
pub(crate) fn verify_driver_rlib_artifact(
    delta_rlib: &Path,
    abi_path: &Path,
    baseline: &DeltaAbiFingerprint,
    prefetched: Option<(&Path, u64, &str)>,
) -> Result<(), DeltaFallbackReason> {
    if !delta_rlib.extension().is_some_and(|e| e == "rlib") {
        return Ok(());
    }
    let verified = if delta_rlib.exists() {
        if let [recorded] = baseline.artifacts.as_slice()
            && let Some((pf_path, pf_sz, pf_b3)) = prefetched
            && pf_path == recorded.path
            && pf_sz == recorded.size
            && pf_b3 == recorded.blake3
        {
            Ok(())
        } else {
            baseline.verify_artifacts()
        }
    } else {
        let base_copy = driver_sidecar_path(delta_rlib, "whizzler-base-rlib");
        match baseline.artifacts.as_slice() {
            [recorded] => {
                let digest_res = match prefetched {
                    Some((pf_path, pf_sz, pf_b3))
                        if fs::canonicalize(&base_copy).ok().as_deref() == Some(pf_path) =>
                    {
                        Ok((pf_sz, pf_b3.to_string()))
                    }
                    _ => hash_file(&base_copy),
                };
                digest_res.and_then(|(sz, digest)| {
                    if sz == recorded.size && digest == recorded.blake3 {
                        Ok(())
                    } else {
                        Err(format!(
                            "baseline copy `{}` does not match recorded rlib digest",
                            base_copy.display()
                        ))
                    }
                })
            }
            _ => Err("driver ABI baseline missing recorded rlib identity".to_string()),
        }
    };
    verified.map_err(|e| {
        DeltaFallbackReason::BaselineUnavailable(format!(
            "driver ABI sidecar `{}` is stale ({e})",
            abi_path.display()
        ))
    })
}

/// Inputs for [`dispatch_daemon_delta`].
pub struct DaemonDeltaRequest<'a> {
    pub preloaded_baseline: Option<&'a DeltaAbiFingerprint>,
    pub pruned_paths: Option<&'a PrunedPathsSink>,
    pub read_digests: &'a ReadDigestsSink,
    pub changed_files: &'a [PathBuf],
    pub delta_dir: Option<&'a Path>,
    pub delta_rlib: Option<&'a Path>,
    pub hotpatch_base: Option<&'a Path>,
    pub hotpatch_out: Option<&'a Path>,
    pub live_patch: bool,
    pub live_base_prefetch: Option<&'a BasePrefetch>,
    pub rlib_prefetch: Option<&'a ArtifactHashPrefetch>,
    pub patch_trace: &'a PatchTrace,
}

/// Dispatches the requested daemon delta path (live-patch, direct hotpatch,
/// resident delta object, or driver `.rlib` delta) with concurrent prefetch context.
pub fn dispatch_daemon_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    req: &DaemonDeltaRequest<'_>,
) -> Result<(), Option<DeltaFallbackReason>> {
    let pruned_snapshot = req
        .pruned_paths
        .map(|sink| sink.lock().unwrap_or_else(|e| e.into_inner()).clone());
    let read_digests_snapshot = req
        .read_digests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let rlib_target = req.delta_rlib.map(|p| {
        if p.exists() { p.to_path_buf() } else { driver_sidecar_path(p, "whizzler-base-rlib") }
    });
    let prefetched_artifact = req
        .rlib_prefetch
        .and_then(|pf| rlib_target.as_deref().and_then(|t| pf.verified_for(t)));
    let fast_ctx = DeltaFastContext {
        preloaded_baseline: req.preloaded_baseline,
        pruned_files: pruned_snapshot.as_ref(),
        read_digests: (!read_digests_snapshot.is_empty()).then_some(&read_digests_snapshot),
        prefetched_artifact,
    };
    if !req.changed_files.is_empty()
        && let (Some(base), Some(out_obj)) = (req.hotpatch_base, req.hotpatch_out)
    {
        if req.live_patch {
            return compile_live_patch_traced_with_prefetch(
                tcx, base, req.changed_files, out_obj, fast_ctx, req.patch_trace, req.live_base_prefetch,
            )
            .map(drop)
            .map_err(Some);
        }
        return compile_hotpatch_direct_with_context(tcx, base, req.changed_files, out_obj, fast_ctx)
            .map(drop)
            .map_err(Some);
    }
    if !req.changed_files.is_empty()
        && let Some(delta_dir) = req.delta_dir
    {
        return try_compile_delta_with_context(
            tcx, delta_dir, req.changed_files, req.hotpatch_base, fast_ctx,
        )
        .map(drop)
        .map_err(Some);
    }
    if let Some(artifact) = req.delta_rlib
        && req.delta_dir.is_none()
        && req.hotpatch_out.is_none()
        && req.hotpatch_base.is_none()
    {
        let warm_rlib = req.changed_files.is_empty()
            && artifact.extension().is_some_and(|e| e == "rlib")
            && driver_sidecar_path(artifact, DRIVER_ABI_SUFFIX).is_file();
        if !req.changed_files.is_empty() || warm_rlib {
            return compile_driver_rlib_delta_with_context(tcx, artifact, req.changed_files, fast_ctx)
                .map(drop)
                .map_err(Some);
        }
    }
    Err(None)
}

/// Runs dirty-file soundness verification, delta compilation, and monotonic test-graph
/// update inside `Callbacks::after_expansion`, stopping before full-crate analysis.
pub fn run_after_expansion_fast_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    cwd: Option<&Path>,
    changed_files: &[PathBuf],
    pruned_paths: Option<&PrunedPathsSink>,
    artifact_hint: Option<&Path>,
    delta_hit: &mut bool,
    delta_fallback: &mut Option<DeltaFallbackReason>,
    attempt_delta: impl FnOnce(TyCtxt<'tcx>) -> Result<(), Option<DeltaFallbackReason>>,
) -> Compilation {
    let pruned_set: HashSet<PathBuf> = pruned_paths
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default();
    let (mut checking_dirty, mut early_errors) = (false, false);
    match verify_dirty_files_after_expansion(
        tcx,
        cwd,
        changed_files,
        &pruned_set,
        &mut checking_dirty,
        &mut early_errors,
    ) {
        Ok(false) => {}
        Ok(true) | Err(_) => return Compilation::Stop,
    }
    match attempt_delta(tcx) {
        Ok(()) => {
            *delta_hit = true;
            crate::test_graph::update_test_graph_for_delta(tcx, artifact_hint, changed_files);
            Compilation::Stop
        }
        Err(reason) => {
            *delta_fallback = reason;
            Compilation::Stop
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_hash_prefetch_hits_unchanged_and_rejects_mutation() {
        let dir = std::env::temp_dir().join(format!("wz_rlib_prefetch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let non_rlib = dir.join("demo");
        fs::write(&non_rlib, b"abc").unwrap();
        assert!(ArtifactHashPrefetch::spawn_for_delta_rlib(&non_rlib).is_none());

        let rlib = dir.join("libdemo.rlib");
        fs::write(&rlib, b"rlib payload v1").unwrap();
        let pf = ArtifactHashPrefetch::spawn_for_delta_rlib(&rlib).expect("spawned");
        let (canon, size, digest) = pf.verified_for(&rlib).expect("prefetch hit");
        assert_eq!(canon, fs::canonicalize(&rlib).unwrap());
        assert_eq!(size, 15);
        assert_eq!(digest, hash_file(&rlib).unwrap().1);

        // Mutating the file invalidates the prefetched fingerprint fail-closed.
        fs::write(&rlib, b"rlib payload v2 longer").unwrap();
        assert!(pf.verified_for(&rlib).is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}
