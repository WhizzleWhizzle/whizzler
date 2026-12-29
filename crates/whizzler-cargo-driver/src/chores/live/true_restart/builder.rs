//! Background successor builder and immutable executable staging for True Restart.
//!
//! Runs `whizzler build <run-args>` on a dedicated worker thread so the active
//! child process stays untouched while candidates compile (including on compile
//! errors) and preserves Whizzler's zero-Cargo `hotedit` fast binary splicing.
//! Each built executable is copied to a fresh per-revision inode under the session
//! scratch tree so executing it never triggers Linux `ETXTBSY` or macOS ARM64
//! signed-binary overwrite `SIGKILL` (exit 137).

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{patch::PatchBase, trace};
use crate::chores::live::{TreeStamp, exe_path, is_executable_file};
use crate::hotedit::recipe::Recipe;

/// Request sent from the watch loop to the background builder thread.
#[derive(Clone, Debug)]
pub(super) struct BuildRequest {
    pub(super) revision: usize,
    pub(super) stamp: TreeStamp,
    pub(super) queued_at: Instant,
}

/// Immutable execution copy with the recipe found during this build.
#[derive(Debug)]
pub(super) struct BuiltArtifact {
    pub(super) prepared: Option<(Recipe, PatchBase)>,
    pub(super) staged_exe: PathBuf,
}

/// Completed build outcome returned by the background builder thread.
#[derive(Debug)]
pub(super) struct BuildOutcome {
    pub(super) revision: usize,
    pub(super) stamp: TreeStamp,
    pub(super) elapsed: Duration,
    finished_at: Instant,
    /// A successful build superseded before staging has no artifact to retire.
    pub(super) result: Result<Option<BuiltArtifact>, String>,
}

/// Resolved target binary path inside Cargo's target directory.
#[derive(Clone, Debug)]
pub(super) struct TargetExe {
    pub(super) built_path: PathBuf,
    #[allow(dead_code)]
    pub(super) bin_name: String,
}

/// Resolves the output binary path from `cargo metadata` and forwarded `run_args`
/// without disabling `hotedit` fast splicing.
pub(super) fn resolve_target_exe(
    meta: &Value,
    cwd: &Path,
    run_args: &[OsString],
) -> Option<TargetExe> {
    let words: Vec<String> = run_args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

    let target_dir = flag_value(&words, "--target-dir", None)
        .map(|d| {
            let p = PathBuf::from(d);
            if p.is_absolute() { p } else { cwd.join(p) }
        })
        .or_else(|| std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from))
        .or_else(|| meta["target_directory"].as_str().map(PathBuf::from))?;

    let target_triple = flag_value(&words, "--target", None);
    let profile_dir = if words.iter().any(|w| w == "--release" || w == "-r") {
        "release".to_string()
    } else if let Some(profile) = flag_value(&words, "--profile", None) {
        if profile == "dev" {
            "debug".to_string()
        } else {
            profile
        }
    } else {
        "debug".to_string()
    };

    let example = flag_value(&words, "--example", None);
    let explicit_bin = flag_value(&words, "--bin", None);
    let explicit_pkg = flag_value(&words, "--package", Some("-p"));

    let (bin_name, is_example) = if let Some(ex) = example {
        (ex, true)
    } else if let Some(bin) = explicit_bin {
        (bin, false)
    } else {
        (select_default_bin_name(meta, explicit_pkg.as_deref())?, false)
    };

    let mut dir = target_dir;
    if let Some(triple) = target_triple {
        dir = dir.join(triple);
    }
    dir = dir.join(profile_dir);
    if is_example {
        dir = dir.join("examples");
    }
    let built_path = exe_path(&dir, &bin_name);
    Some(TargetExe {
        built_path,
        bin_name,
    })
}

fn flag_value(words: &[String], long: &str, short: Option<&str>) -> Option<String> {
    let prefix = format!("{long}=");
    let mut i = 0;
    while i < words.len() {
        let w = &words[i];
        if let Some(v) = w.strip_prefix(&prefix) {
            return Some(v.to_string());
        }
        if w == long || short.is_some_and(|s| w == s) {
            return words.get(i + 1).cloned();
        }
        if let Some(s) = short
            && w.starts_with(s)
            && w.len() > s.len()
        {
            return Some(w[s.len()..].to_string());
        }
        i += 1;
    }
    None
}

fn select_default_bin_name(meta: &Value, pkg_name: Option<&str>) -> Option<String> {
    let packages = meta["packages"].as_array()?;
    let pkg = if let Some(wanted) = pkg_name {
        packages
            .iter()
            .find(|p| p["name"].as_str() == Some(wanted))?
    } else if let Some(root_id) = meta["resolve"]["root"].as_str() {
        packages
            .iter()
            .find(|p| p["id"].as_str() == Some(root_id))?
    } else {
        // Virtual workspace: pick the single package with a bin target if unambiguous.
        let mut bin_pkgs = packages.iter().filter(|p| {
            p["targets"]
                .as_array()
                .is_some_and(|ts| ts.iter().any(is_bin_target))
        });
        let first = bin_pkgs.next()?;
        if bin_pkgs.next().is_some() {
            return None;
        }
        first
    };

    if let Some(default_run) = pkg["default_run"].as_str() {
        return Some(default_run.to_string());
    }
    let bins: Vec<&str> = pkg["targets"]
        .as_array()?
        .iter()
        .filter(|t| is_bin_target(t))
        .filter_map(|t| t["name"].as_str())
        .collect();
    if bins.len() == 1 {
        return Some(bins[0].to_string());
    }
    let pkg_str = pkg["name"].as_str()?;
    bins.iter()
        .copied()
        .find(|b| *b == pkg_str)
        .map(str::to_string)
}

fn is_bin_target(target: &Value) -> bool {
    target["kind"]
        .as_array()
        .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some("bin")))
}

/// Copies a freshly built executable into a private per-revision path so running
/// it never holds an open execution mapping on Cargo's target binary.
fn copy_executable(
    built_exe: &Path,
    staging_root: &Path,
    revision: usize,
) -> io::Result<PathBuf> {
    let copy = trace::timer(revision, "stage_copy");
    let rev_dir = staging_root.join(format!("rev-{revision}"));
    fs::create_dir_all(&rev_dir)?;
    let leaf = built_exe
        .file_name()
        .ok_or_else(|| io::Error::other("built executable has no filename"))?;
    let dst = rev_dir.join(leaf);
    if let Err(err) = fs::remove_file(&dst)
        && err.kind() != io::ErrorKind::NotFound
    {
        return Err(err);
    }
    fs::copy(built_exe, &dst)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&dst)?.permissions().mode();
        if mode & 0o111 != 0o111 {
            fs::set_permissions(&dst, fs::Permissions::from_mode(mode | 0o111))?;
        }
    }
    drop(copy);
    Ok(dst)
}

fn verify_copy(dst: &Path, revision: usize) -> io::Result<()> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ensure_signature(revision, |args| {
        Command::new("/usr/bin/codesign")
            .args(args)
            .arg(dst)
            .stdout(Stdio::null())
            .output()
    })
    .inspect_err(|_| trace::event(revision, "signing_failed"))?;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let _ = (dst, revision);
    Ok(())
}

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(test, unix)))]
fn ensure_signature(
    revision: usize,
    mut codesign: impl FnMut(&[&str]) -> io::Result<std::process::Output>,
) -> io::Result<()> {
    let _signing = trace::timer(revision, "signing");
    let mut run = |phase, args: &[&str]| {
        let _timer = trace::timer(revision, phase);
        codesign(args).map_err(|e| io::Error::new(e.kind(), format!("{phase}: {e}")))
    };
    // Re-signing a valid Mach-O changes the digest bound by the live ABI sidecar.
    let verify = run("codesign_verify", &["--verify"])?;
    if verify.status.success() {
        return Ok(());
    }
    let detail = |out: &std::process::Output| {
        format!("{}: {}", out.status, String::from_utf8_lossy(&out.stderr).trim())
    };
    // Only a completed verification failure warrants modifying this copy.
    // A killed verifier or an invocation error tells us nothing about the signature.
    if verify.status.code() != Some(1) {
        return Err(io::Error::other(format!("codesign --verify: {}", detail(&verify))));
    }
    let sign = run("codesign_sign", &["-s", "-", "--force"])?;
    if !sign.status.success() {
        return Err(io::Error::other(format!(
            "codesign --verify: {}, ad hoc signing: {}",
            detail(&verify),
            detail(&sign)
        )));
    }
    Ok(())
}

/// Background build worker driving `whizzler build` without blocking the watch loop.
pub(super) struct BackgroundBuilder {
    latest: Arc<AtomicUsize>,
    tx: Option<Sender<BuildRequest>>,
    rx: Receiver<BuildOutcome>,
    handle: Option<JoinHandle<()>>,
    in_flight: Option<usize>,
    queued: Option<BuildRequest>,
}

impl BackgroundBuilder {
    pub(super) fn spawn(
        self_exe: PathBuf,
        toolchain_arg: Option<String>,
        cwd: PathBuf,
        run_args: Vec<OsString>,
        staging_root: PathBuf,
        predicted: Option<TargetExe>,
        extra_env: Vec<(String, String)>,
    ) -> io::Result<Self> {
        let (req_tx, req_rx) = mpsc::channel::<BuildRequest>();
        let (res_tx, res_rx) = mpsc::channel::<BuildOutcome>();
        let latest = Arc::new(AtomicUsize::new(0));
        let requested = Arc::clone(&latest);

        let handle = thread::Builder::new()
            .name("whizzler-live-builder".into())
            .spawn(move || {
                let mut known_exe = predicted.map(|t| t.built_path);
                while let Ok(req) = req_rx.recv() {
                    trace::span(req.revision, "queue", req.queued_at.elapsed());
                    let start = Instant::now();
                    let result = run_build_and_stage(
                        &self_exe,
                        toolchain_arg.as_deref(),
                        &cwd,
                        &run_args,
                        &staging_root,
                        req.revision,
                        &mut known_exe,
                        &extra_env,
                        &requested,
                    );
                    let outcome = BuildOutcome {
                        revision: req.revision,
                        stamp: req.stamp,
                        elapsed: start.elapsed(),
                        finished_at: Instant::now(),
                        result,
                    };
                    if res_tx.send(outcome).is_err() {
                        break;
                    }
                }
            })?;

        Ok(Self {
            latest,
            tx: Some(req_tx),
            rx: res_rx,
            handle: Some(handle),
            in_flight: None,
            queued: None,
        })
    }

    /// Submits a revision to build; if a build is already running, keeps only the newest queued save.
    pub(super) fn submit(&mut self, req: BuildRequest) {
        self.latest.store(req.revision, Ordering::Relaxed);
        if self.in_flight.is_some() {
            if let Some(old) = self.queued.replace(req) {
                trace::span(old.revision, "queue", old.queued_at.elapsed());
                trace::event(old.revision, "superseded");
            }
            return;
        }
        self.dispatch(req);
    }

    pub(super) fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Polls for a finished build and automatically dispatches any coalesced follow-up revision.
    pub(super) fn poll(&mut self) -> Option<BuildOutcome> {
        match self.rx.try_recv() {
            Ok(outcome) => {
                let waited = outcome.finished_at.elapsed();
                self.in_flight = None;
                if let Some(next) = self.queued.take() {
                    self.dispatch(next);
                }
                trace::span(outcome.revision, "result_wait", waited);
                Some(outcome)
            }
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }

    fn dispatch(&mut self, req: BuildRequest) {
        if let Some(tx) = &self.tx {
            let rev = req.revision;
            if tx.send(req).is_ok() {
                self.in_flight = Some(rev);
            } else {
                trace::event(rev, "dispatch_failed");
            }
        }
    }
}

impl Drop for BackgroundBuilder {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn build_command(
    self_exe: &Path,
    toolchain_arg: Option<&str>,
    cwd: &Path,
    extra_build_args: &[&str],
    run_args: &[OsString],
    extra_env: &[(String, String)],
) -> Command {
    let mut cmd = Command::new(self_exe);
    if let Some(tc) = toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("build")
        .args(extra_build_args)
        .args(run_args)
        .current_dir(cwd);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd
}

#[allow(clippy::too_many_arguments)]
fn run_build_and_stage(
    self_exe: &Path,
    toolchain_arg: Option<&str>,
    cwd: &Path,
    run_args: &[OsString],
    staging_root: &Path,
    revision: usize,
    known_exe: &mut Option<PathBuf>,
    extra_env: &[(String, String)],
    latest: &AtomicUsize,
) -> Result<Option<BuiltArtifact>, String> {
    let build = trace::timer(revision, "build");
    let mut cmd = build_command(self_exe, toolchain_arg, cwd, &[], run_args, extra_env);
    let status = cmd
        .status()
        .map_err(|e| format!("failed to launch whizzler build: {e}"))?;
    if !status.success() {
        return Err(format!("build exited with {status}"));
    }

    let exe = match known_exe.as_ref().filter(|p| is_executable_file(p)) {
        Some(path) => path.clone(),
        None => {
            // Fallback discovery only on the first build when metadata couldn't predict the path.
            let discovered =
                discover_exe_via_json(self_exe, toolchain_arg, cwd, run_args, extra_env)?;
            *known_exe = Some(discovered.clone());
            discovered
        }
    };

    drop(build);
    let patch = extra_env.iter().any(|(k, v)| k == "WHIZZLER_LIVE_DISPATCH" && v == "1");
    stage_current(&exe, staging_root, revision, latest, patch)
}

fn stage_current(
    exe: &Path,
    staging_root: &Path,
    revision: usize,
    latest: &AtomicUsize,
    patch: bool,
) -> Result<Option<BuiltArtifact>, String> {
    // Only skip a copy when a newer build is already guaranteed to follow.
    // A race after this point is covered by the watch loop's tree comparison.
    if latest.load(Ordering::Relaxed) > revision {
        trace::event(revision, "superseded_before_stage");
        return Ok(None);
    }
    let fail = |e: io::Error| {
        trace::event(revision, "stage_failed");
        format!("failed to stage executable {}: {e}", exe.display())
    };
    let staged_exe = copy_executable(exe, staging_root, revision).map_err(fail)?;
    // Pin the exact bytes and their sidecar while codesign reads the same
    // immutable copy. Re-signing or a concurrent write invalidates the pin.
    let discover = || {
        let recipe = {
            let _timer = trace::timer(revision, "recipe_lookup");
            Recipe::for_live_exe(exe)?
        };
        let _timer = trace::timer(revision, "patch_pin");
        let base = PatchBase::pin(&recipe, &staged_exe)?;
        Some((recipe, base))
    };
    let prepared = thread::scope(|scope| {
        let lookup = (patch && cfg!(all(target_os = "macos", target_arch = "aarch64")))
            .then(|| thread::Builder::new().spawn_scoped(scope, discover).ok())
            .flatten();
        let verified = verify_copy(&staged_exe, revision);
        let prepared = match lookup {
            Some(worker) => worker.join().ok().flatten(),
            None => (patch && verified.is_ok()).then(discover).flatten(),
        };
        verified.map(|()| prepared)
    }).inspect_err(|_| super::cleanup_staged(&staged_exe)).map_err(fail)?;
    Ok(Some(BuiltArtifact { prepared, staged_exe }))
}

fn discover_exe_via_json(
    self_exe: &Path,
    toolchain_arg: Option<&str>,
    cwd: &Path,
    run_args: &[OsString],
    extra_env: &[(String, String)],
) -> Result<PathBuf, String> {
    let mut cmd = build_command(
        self_exe,
        toolchain_arg,
        cwd,
        &["--message-format=json"],
        run_args,
        extra_env,
    );
    cmd.stderr(Stdio::null());
    let output = cmd
        .output()
        .map_err(|e| format!("failed to query built executable: {e}"))?;
    if !output.status.success() {
        return Err("failed to resolve built executable path".into());
    }
    let mut last_exe = None;
    for line in output.stdout.split(|&b| b == b'\n') {
        let Ok(v) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if v["reason"] == "compiler-artifact"
            && let Some(exe) = v["executable"].as_str()
        {
            last_exe = Some(PathBuf::from(exe));
        }
    }
    last_exe.ok_or_else(|| "build produced no runnable binary artifact (pass --bin <NAME>)".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_save_keeps_its_original_timestamp_through_dispatch() {
        let (tx, requests) = mpsc::channel();
        let (results, rx) = mpsc::channel();
        let mut builder = BackgroundBuilder {
            latest: Arc::new(AtomicUsize::new(1)),
            tx: Some(tx),
            rx,
            handle: None,
            in_flight: Some(1),
            queued: None,
        };
        let queued_at = Instant::now();
        for revision in [2, 3] {
            builder.submit(BuildRequest {
                revision,
                stamp: TreeStamp::new(),
                queued_at,
            });
        }
        assert!(requests.try_recv().is_err());
        let dir = crate::chores::burrow::scratch_den("skip-stage");
        let staging = dir.join("stage");
        assert!(stage_current(&dir.join("absent"), &staging, 1, &builder.latest, true).unwrap().is_none());
        assert!(!staging.exists());
        assert!(stage_current(&dir.join("absent"), &staging, 3, &builder.latest, true).is_err());
        fs::remove_dir_all(dir).unwrap();
        results
            .send(BuildOutcome {
                revision: 1,
                stamp: TreeStamp::new(),
                elapsed: Duration::ZERO,
                finished_at: Instant::now(),
                result: Err("test".into()),
            })
            .unwrap();
        assert_eq!(builder.poll().unwrap().revision, 1);
        let next = requests.try_recv().unwrap();
        assert_eq!(next.revision, 3);
        assert_eq!(next.queued_at, queued_at);
    }

    #[test]
    fn resolves_debug_release_and_custom_profile_executables() {
        let meta = serde_json::json!({
            "target_directory": "/work/target",
            "resolve": { "root": "srv 0.1.0" },
            "packages": [{
                "id": "srv 0.1.0",
                "name": "srv",
                "targets": [
                    { "name": "srv", "kind": ["bin"] },
                    { "name": "worker", "kind": ["bin"] }
                ]
            }]
        });
        let cwd = Path::new("/work");

        let dbg = resolve_target_exe(&meta, cwd, &[]).unwrap();
        assert_eq!(dbg.built_path, exe_path(Path::new("/work/target/debug"), "srv"));

        let rel = resolve_target_exe(&meta, cwd, &["--release".into(), "--bin".into(), "worker".into()]).unwrap();
        assert_eq!(rel.built_path, exe_path(Path::new("/work/target/release"), "worker"));

        let ex = resolve_target_exe(&meta, cwd, &["--example=demo".into(), "--profile=quick".into()]).unwrap();
        assert_eq!(ex.built_path, exe_path(Path::new("/work/target/quick/examples"), "demo"));
    }

    #[cfg(unix)]
    fn codesign_output(raw_status: i32) -> io::Result<std::process::Output> {
        use std::os::unix::process::ExitStatusExt;
        Ok(std::process::Output {
            status: std::process::ExitStatus::from_raw(raw_status),
            stdout: Vec::new(),
            stderr: b"test diagnostic".to_vec(),
        })
    }

    #[cfg(unix)]
    #[test]
    fn valid_signature_never_triggers_signing() {
        ensure_signature(1, |args| {
            assert_eq!(args, ["--verify"]);
            codesign_output(0)
        })
        .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn failed_verification_requires_successful_signing() {
        for sign_status in [0, 1] {
            let mut calls = 0;
            let result = ensure_signature(1, |args| {
                calls += 1;
                if calls == 1 {
                    assert_eq!(args, ["--verify"]);
                    codesign_output(1 << 8)
                } else {
                    assert_eq!(args, ["-s", "-", "--force"]);
                    codesign_output(sign_status << 8)
                }
            });
            assert_eq!(calls, 2);
            assert_eq!(result.is_ok(), sign_status == 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn verifier_errors_do_not_authorize_rewriting_the_image() {
        let killed = codesign_output(libc::SIGKILL);
        let usage = codesign_output(2 << 8);
        for reply in [killed, usage, Err(io::Error::other("spawn"))] {
            let mut once = Some(reply);
            assert!(ensure_signature(1, |_| once.take().unwrap()).is_err());
        }
    }

    #[test]
    fn stage_executable_copies_to_isolated_revision_inode() {
        let dir = crate::chores::burrow::scratch_den("stage-exe");
        let src = exe_path(&dir, "app");
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            fs::copy("/usr/bin/true", &src).unwrap();
            let status = Command::new("/usr/bin/codesign")
                .arg("--verify")
                .arg(&src)
                .status()
                .unwrap();
            assert!(status.success());
        } else {
            fs::write(&src, b"#!/bin/sh\necho ok\n").unwrap();
            #[cfg(unix)]
            crate::chores::burrow::chmod(&src, 0o755);
        }
        let original = fs::read(&src).unwrap();

        let stage = |revision| stage_current(&src, &dir.join("stage"), revision,
            &AtomicUsize::new(revision), true).unwrap().unwrap().staged_exe;
        let staged1 = stage(1);
        let staged2 = stage(2);
        assert_ne!(staged1, staged2);
        assert!(is_executable_file(&staged1));
        assert!(is_executable_file(&staged2));
        assert_eq!(fs::read(&src).unwrap(), original);
        assert_eq!(fs::read(&staged1).unwrap(), original);
        assert_eq!(fs::read(&staged2).unwrap(), original);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let inode = |path: &Path| fs::metadata(path).unwrap().ino();
            assert_ne!(inode(&staged1), inode(&src));
            assert_ne!(inode(&staged2), inode(&src));
            assert_ne!(inode(&staged1), inode(&staged2));
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
