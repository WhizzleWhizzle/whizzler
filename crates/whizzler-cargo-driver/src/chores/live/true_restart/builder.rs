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
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::chores::live::{TreeStamp, exe_path, is_executable_file};

/// Request sent from the watch loop to the background builder thread.
#[derive(Clone, Debug)]
pub(super) struct BuildRequest {
    pub(super) revision: usize,
    pub(super) stamp: TreeStamp,
}

/// Built target binary together with its immutable per-revision staged execution copy.
#[derive(Clone, Debug)]
pub(super) struct BuiltArtifact {
    pub(super) built_exe: PathBuf,
    pub(super) staged_exe: PathBuf,
}

/// Completed build outcome returned by the background builder thread.
#[derive(Debug)]
pub(super) struct BuildOutcome {
    pub(super) revision: usize,
    pub(super) stamp: TreeStamp,
    pub(super) elapsed: Duration,
    pub(super) result: Result<BuiltArtifact, String>,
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
pub(super) fn stage_executable(
    built_exe: &Path,
    staging_root: &Path,
    revision: usize,
) -> io::Result<PathBuf> {
    let rev_dir = staging_root.join(format!("rev-{revision}"));
    fs::create_dir_all(&rev_dir)?;
    let leaf = built_exe
        .file_name()
        .ok_or_else(|| io::Error::other("built executable has no filename"))?;
    let dst = rev_dir.join(leaf);
    if dst.exists() {
        let _ = fs::remove_file(&dst);
    }
    fs::copy(built_exe, &dst)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(built_exe)?.permissions().mode();
        fs::set_permissions(&dst, fs::Permissions::from_mode(mode | 0o111))?;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // Re-sign ad-hoc on Apple Silicon only if needed; `fs::copy` preserves the
        // Mach-O signature bytes, and fresh inode avoids kernel vnode cache mismatch.
        let _ = Command::new("codesign")
            .args(["-s", "-", "--force", "--quiet"])
            .arg(&dst)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    Ok(dst)
}

/// Background build worker driving `whizzler build` without blocking the watch loop.
pub(super) struct BackgroundBuilder {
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

        let handle = thread::Builder::new()
            .name("whizzler-live-builder".into())
            .spawn(move || {
                let mut known_exe = predicted.map(|t| t.built_path);
                while let Ok(req) = req_rx.recv() {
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
                    );
                    let outcome = BuildOutcome {
                        revision: req.revision,
                        stamp: req.stamp,
                        elapsed: start.elapsed(),
                        result,
                    };
                    if res_tx.send(outcome).is_err() {
                        break;
                    }
                }
            })?;

        Ok(Self {
            tx: Some(req_tx),
            rx: res_rx,
            handle: Some(handle),
            in_flight: None,
            queued: None,
        })
    }

    /// Submits a revision to build; if a build is already running, keeps only the newest queued save.
    pub(super) fn submit(&mut self, req: BuildRequest) {
        if self.in_flight.is_some() {
            self.queued = Some(req);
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
                self.in_flight = None;
                if let Some(next) = self.queued.take() {
                    self.dispatch(next);
                }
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
) -> Result<BuiltArtifact, String> {
    let mut cmd = Command::new(self_exe);
    if let Some(tc) = toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("build").args(run_args).current_dir(cwd);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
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
            let discovered = discover_exe_via_json(self_exe, toolchain_arg, cwd, run_args)?;
            *known_exe = Some(discovered.clone());
            discovered
        }
    };

    let staged_exe = stage_executable(&exe, staging_root, revision)
        .map_err(|e| format!("failed to stage executable {}: {e}", exe.display()))?;
    Ok(BuiltArtifact {
        built_exe: exe,
        staged_exe,
    })
}

fn discover_exe_via_json(
    self_exe: &Path,
    toolchain_arg: Option<&str>,
    cwd: &Path,
    run_args: &[OsString],
) -> Result<PathBuf, String> {
    let mut cmd = Command::new(self_exe);
    if let Some(tc) = toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("build")
        .arg("--message-format=json")
        .args(run_args)
        .current_dir(cwd)
        .stderr(Stdio::null());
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

    #[test]
    fn stage_executable_copies_to_isolated_revision_inode() {
        let dir = crate::chores::burrow::scratch_den("stage-exe");
        let src = exe_path(&dir, "app");
        fs::write(&src, b"#!/bin/sh\necho ok\n").unwrap();
        #[cfg(unix)]
        crate::chores::burrow::chmod(&src, 0o755);

        let staged1 = stage_executable(&src, &dir.join("stage"), 1).unwrap();
        let staged2 = stage_executable(&src, &dir.join("stage"), 2).unwrap();
        assert_ne!(staged1, staged2);
        assert!(is_executable_file(&staged1));
        assert!(is_executable_file(&staged2));
        let _ = fs::remove_dir_all(&dir);
    }
}
