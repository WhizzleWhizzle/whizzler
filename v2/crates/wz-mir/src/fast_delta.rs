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
use crate::targeted_check::{
    args_deny_pruning_sensitive_lint_for_delta, verify_dirty_files_after_expansion_with_mode,
};
use crate::targeted_prune::{
    make_after_expansion_delta_file_loader_with_flags, pack_prune_flags,
    prewarm_after_expansion_vault_with_flags,
};

/// Speculative pruning and `after_expansion` fast-delta plan for one daemon request.
pub struct SpeculativePlan {
    pub after_expansion_fast_delta: bool,
    pub strip_cfg_test: bool,
    pub prune_flags: u8,
    pub skip_prune_files: HashSet<PathBuf>,
}

/// Returns `true` when `rustc_args` guarantees MIR inlining is disabled (`-O0` dev
/// profile with no `-Zinline-mir=yes`, `+Inline`, or `-Zmir-opt-level >= 3`).
pub fn args_disable_mir_inlining(rustc_args: &[String]) -> bool {
    let mut opt_nonzero = false;
    let mut inline_mir_yes = false;
    let mut mir_opt_high = false;
    let mut i = 0usize;
    while i < rustc_args.len() {
        let arg = rustc_args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg.starts_with('@') {
            return false;
        }
        if arg == "-O" {
            opt_nonzero = true;
            i += 1;
            continue;
        }
        if let Some(cval) = if arg == "-C" {
            i += 1;
            rustc_args.get(i).map(String::as_str)
        } else {
            arg.strip_prefix("-C")
        } {
            if let Some(lvl) = cval.strip_prefix("opt-level=") {
                opt_nonzero = lvl != "0";
            }
            i += 1;
            continue;
        }
        if let Some(zval) = if arg == "-Z" {
            i += 1;
            rustc_args.get(i).map(String::as_str)
        } else {
            arg.strip_prefix("-Z")
        } {
            if let Some(v) = zval.strip_prefix("inline-mir=") {
                inline_mir_yes = matches!(v, "yes" | "y" | "on" | "true" | "1");
            } else if zval == "inline-mir" {
                inline_mir_yes = true;
            } else if let Some(passes) = zval.strip_prefix("mir-enable-passes=") {
                if passes.split(',').any(|p| p.trim() == "+Inline") {
                    return false;
                }
            } else if let Some(lvl) = zval.strip_prefix("mir-opt-level=") {
                mir_opt_high = lvl.parse::<u32>().map_or(true, |n| n >= 3);
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    !opt_nonzero && !inline_mir_yes && !mir_opt_high
}

/// Computes packed pruning flags from parsed rustc `Options` for `DaemonCallbacks::config`.
pub fn daemon_prune_flags(
    opts: &rustc_session::config::Options,
    cfg_test: bool,
    after_expansion_fast_delta: bool,
    is_driver_delta: bool,
) -> u8 {
    if !after_expansion_fast_delta {
        return 0;
    }
    let strip_cfg_test = !cfg_test;
    let mir_inline_on = opts
        .unstable_opts
        .mir_enable_passes
        .iter()
        .any(|(name, enabled)| *enabled && name == "Inline")
        || opts.unstable_opts.inline_mir == Some(true)
        || opts.optimize != rustc_session::config::OptLevel::No
        || opts.unstable_opts.mir_opt_level.is_some_and(|lvl| lvl >= 3);
    let prune_generic_and_inline = is_driver_delta && !cfg_test && !opts.actually_rustdoc && !mir_inline_on;
    pack_prune_flags(strip_cfg_test, prune_generic_and_inline)
}

/// Returns `true` when `rustc_args` enables `cfg(test)` (via `--test` or `--cfg test`).
pub fn args_enable_cfg_test(rustc_args: &[String]) -> bool {
    let mut i = 0usize;
    while i < rustc_args.len() {
        let arg = rustc_args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "--test" {
            return true;
        }
        let cfg_val = if arg == "--cfg" {
            let v = rustc_args.get(i + 1).map(String::as_str);
            i += 2;
            v
        } else {
            i += 1;
            arg.strip_prefix("--cfg=")
        };
        if let Some(val) = cfg_val {
            let name = val.split_once('=').map_or(val, |(k, _)| k).trim();
            if name == "test" {
                return true;
            }
        }
    }
    false
}

/// Computes whether `after_expansion` header-less fast delta applies and which
/// untouched files must remain unpruned verbatim.
pub fn plan_speculative_delta(
    speculative_pruning: bool,
    rustc_args: &[String],
    preloaded_baseline: Option<&DeltaAbiFingerprint>,
    crate_root_rs: Option<&Path>,
) -> SpeculativePlan {
    plan_speculative_delta_for_request(
        speculative_pruning,
        rustc_args,
        preloaded_baseline,
        crate_root_rs,
        false,
    )
}

/// Like [`plan_speculative_delta`], also taking `is_driver_delta` to enable `-O0`
/// generic/`#[inline]`/doc-comment pruning guarded by `lower_driver_delta_module`.
pub fn plan_speculative_delta_for_request(
    speculative_pruning: bool,
    rustc_args: &[String],
    preloaded_baseline: Option<&DeltaAbiFingerprint>,
    crate_root_rs: Option<&Path>,
    is_driver_delta: bool,
) -> SpeculativePlan {
    let after_expansion_fast_delta =
        speculative_pruning && args_deny_pruning_sensitive_lint_for_delta(rustc_args).is_none();
    let cfg_test = args_enable_cfg_test(rustc_args);
    let strip_cfg_test = after_expansion_fast_delta && !cfg_test;
    let prune_generic_and_inline =
        after_expansion_fast_delta && is_driver_delta && !cfg_test && args_disable_mir_inlining(rustc_args);
    let prune_flags = pack_prune_flags(strip_cfg_test, prune_generic_and_inline);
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
    SpeculativePlan { after_expansion_fast_delta, strip_cfg_test, prune_flags, skip_prune_files }
}

/// Pre-populates the targeted prune vault concurrently for cold untouched inputs in `baseline`.
pub fn prewarm_speculative_vault(
    plan: &SpeculativePlan,
    baseline: Option<&DeltaAbiFingerprint>,
    changed_files: &[PathBuf],
) {
    if !plan.after_expansion_fast_delta {
        return;
    }
    let Some(base) = baseline else { return };
    prewarm_after_expansion_vault_with_flags(
        &base.source_files,
        changed_files,
        &plan.skip_prune_files,
        plan.prune_flags,
    );
}

/// Selects the appropriate `FileLoader` for a non-prewarm daemon compilation.
pub fn build_daemon_file_loader(
    after_expansion_fast_delta: bool,
    speculative_pruning: bool,
    prune_untouched: bool,
    prune_flags: u8,
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    pruned_paths: Option<&PrunedPathsSink>,
    read_digests: &ReadDigestsSink,
) -> Option<Box<dyn FileLoader + Send + Sync>> {
    if after_expansion_fast_delta
        && let Some(sink) = pruned_paths
    {
        Some(make_after_expansion_delta_file_loader_with_flags(
            changed_files,
            skip_prune_files,
            prune_flags,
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
    pub require_unchanged_local_refs: bool,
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
        require_unchanged_local_refs: req.require_unchanged_local_refs,
        preloaded_baseline: req.preloaded_baseline,
        pruned_files: pruned_snapshot.as_ref(),
        read_digests: (!read_digests_snapshot.is_empty()).then_some(&read_digests_snapshot),
        prefetched_artifact,
    };
    if !req.changed_files.is_empty()
        && let (Some(base), Some(out_obj)) = (req.hotpatch_base, req.hotpatch_out)
    {
        if req.live_patch {
            // Active live revisions may differ from the launch fingerprint.
            if fast_ctx.require_unchanged_local_refs {
                return Err(None);
            }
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
    attempt_delta: impl FnOnce(TyCtxt<'tcx>, bool) -> Result<(), Option<DeltaFallbackReason>>,
) -> Compilation {
    let pruned_set: HashSet<PathBuf> = pruned_paths
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default();
    let (mut checking_dirty, mut early_errors) = (false, false);
    let require_refs = match verify_dirty_files_after_expansion_with_mode(
        tcx,
        cwd,
        changed_files,
        &pruned_set,
        &mut checking_dirty,
        &mut early_errors,
        true,
    ) {
        Ok((false, needs_unchanged_local_refs)) => needs_unchanged_local_refs,
        Ok((true, _)) | Err(_) => return Compilation::Stop,
    };
    match attempt_delta(tcx, require_refs) {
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
    use crate::targeted_prune::make_after_expansion_delta_file_loader;

    #[test]
    fn fast_delta_requires_matching_refs_for_a_pruned_sibling_field_expectation() {
        use crate::delta_compile::{compute_crate_abi_fingerprint, tests::{scratch_dir, test_rustc_sysroot}};
        use rustc_driver::Callbacks;
        use rustc_interface::interface;

        struct Probe {
            source: PathBuf,
            artifact: PathBuf,
            base: Option<DeltaAbiFingerprint>,
            pruned: PrunedPathsSink,
            reads: ReadDigestsSink,
            hit: bool,
            miss: Option<DeltaFallbackReason>,
        }

        impl Callbacks for Probe {
            fn config(&mut self, config: &mut interface::Config) {
                if self.base.is_some() {
                    self.pruned = Default::default();
                    self.reads = Default::default();
                    config.file_loader = Some(make_after_expansion_delta_file_loader(
                        std::slice::from_ref(&self.source), &HashSet::new(),
                        self.pruned.clone(), self.reads.clone(),
                    ));
                }
            }

            fn after_analysis<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
                assert!(self.base.is_none());
                let mut base = compute_crate_abi_fingerprint(tcx);
                base.bind_artifacts(std::slice::from_ref(&self.artifact)).unwrap();
                assert_eq!(base.body_hashes.len(), base.body_local_refs.len());
                self.base = Some(DeltaAbiFingerprint::from_json_str(&base.to_json_string().unwrap()).unwrap());
                Compilation::Stop
            }

            fn after_expansion<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
                let Some(base) = &self.base else { return Compilation::Continue };
                self.hit = false;
                self.miss = None;
                let files = std::slice::from_ref(&self.source);
                let sibling = self.source.with_file_name("sibling.rs").canonicalize().unwrap();
                assert!(self.pruned.lock().unwrap().contains(&sibling));
                run_after_expansion_fast_delta(
                    tcx, None, files, Some(&self.pruned), None, &mut self.hit, &mut self.miss,
                    |tcx, require_unchanged_local_refs| {
                        assert!(require_unchanged_local_refs);
                        dispatch_daemon_delta(tcx, &DaemonDeltaRequest {
                            require_unchanged_local_refs,
                            preloaded_baseline: Some(base),
                            pruned_paths: Some(&self.pruned),
                            read_digests: &self.reads,
                            changed_files: files,
                            delta_dir: None,
                            delta_rlib: Some(&self.artifact),
                            hotpatch_base: None,
                            hotpatch_out: None,
                            live_patch: false,
                            live_base_prefetch: None,
                            rlib_prefetch: None,
                            patch_trace: &PatchTrace::default(),
                        })
                    },
                )
            }
        }

        let dir = scratch_dir("field_expect");
        let source = dir.join("lib.rs");
        let artifact = dir.join("libfield_expect.rlib");
        fs::write(&artifact, b"baseline rlib").unwrap();
        fs::write(dir.join("sibling.rs"), r#"
            pub struct Host {
                #[expect(dead_code, reason = "held while running")]
                guard: i32,
            }
            pub fn value() -> i32 { 7 }
        "#).unwrap();
        let args = vec![
            "rustc".into(), "--crate-type=lib".into(), "--crate-name=field_expect".into(),
            "--edition=2024".into(), "--sysroot".into(), test_rustc_sysroot(),
            source.to_str().unwrap().into(), "-o".into(), artifact.to_str().unwrap().into(),
        ];
        let mut probe = Probe {
            source, artifact, base: None, pruned: Default::default(), reads: Default::default(),
            hit: false, miss: None,
        };
        let run = |p: &mut Probe, src: &str| {
            fs::write(&p.source, src).unwrap();
            let status = rustc_driver::catch_with_exit_code(|| {
                crate::rustc_compat::run_rustc_driver_with_callbacks(&args, p);
            });
            assert_eq!(status, std::process::ExitCode::SUCCESS);
        };
        let src = "pub mod sibling; pub fn f() -> i32 { sibling::value() + 1 }";
        run(&mut probe, src);
        run(&mut probe, &format!("{src}\n#[allow(dead_code)] fn leaf() -> i32 {{ 0 }}"));
        assert!(probe.hit, "{:?}", probe.miss);
        let changed = src.replace("+ 1", "+ 2");
        run(&mut probe, &changed);
        assert!(probe.hit, "{:?}", probe.miss);
        let outputs = [crate::delta_compile::DRIVER_DELTA_OBJ_SUFFIX, crate::delta_compile::DRIVER_DELTA_ROOTS_SUFFIX]
            .map(|suffix| driver_sidecar_path(&probe.artifact, suffix));
        let saved = outputs.each_ref().map(|path| fs::read(path).unwrap());
        run(&mut probe, &src.replace("sibling::value()", "7"));
        assert!(!probe.hit);
        assert!(matches!(probe.miss, Some(DeltaFallbackReason::LocalRefsUnverified(_))));
        run(&mut probe, &format!("{src}\n#[allow(dead_code)] fn leaf() -> i32 {{ sibling::value() }}"));
        assert!(!probe.hit);
        assert!(matches!(probe.miss, Some(DeltaFallbackReason::LocalRefsUnverified(_))));
        probe.base.as_mut().unwrap().body_local_refs.clear();
        run(&mut probe, &changed);
        assert!(!probe.hit);
        assert!(matches!(probe.miss, Some(DeltaFallbackReason::LocalRefsUnverified(_))));
        assert_eq!(outputs.each_ref().map(|path| fs::read(path).unwrap()), saved);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn delta_pruning_respects_cross_file_lints() {
        let args = ["-D", "unreachable_pub", "-Wmissing_docs"].map(String::from);
        assert!(plan_speculative_delta(true, &args, None, None).after_expansion_fast_delta);
        assert!(!plan_speculative_delta(false, &args, None, None).after_expansion_fast_delta);

        let args = ["-D", "dead_code"].map(String::from);
        assert_eq!(args_deny_pruning_sensitive_lint_for_delta(&args).as_deref(), Some("dead_code"));
        assert!(!plan_speculative_delta(true, &args, None, None).after_expansion_fast_delta);
    }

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
