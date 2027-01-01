//! The detached recorder (§11.8.8, D3.6): job file write and validation (§12.24),
//! the detached spawn (§12.7) and the `__record-replay` entry point.
//!
//! When `WHIZZLER_REPLAY_SYNC` is unset, `spawn_cast_recorder` snapshots the profile
//! directory and hands the listing command to the detached `__record-replay` worker so
//! the user's build exits without waiting for a second `cargo` process. Before invoking
//! `cargo`, `__record-replay` verifies that `HEAD`, work-tree cleanliness, `yard`/`shelf`
//! directories, and every snapshotted output are still untouched (so `rm -rf target` or a
//! new build bails out before touching the target tree).

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use super::codec::{leaf_is_safe, BUILD_DIR, DEPS_DIR, EXAMPLES_DIR, OUT_DIR};
use super::gitdir::{discover, index_mtime, read_head, tree_of};
use super::{
    list_artifacts_for, root_needles, status, trace, trace_on, write_head_mark, CaptureScene, CaptureStop, CastPlan,
    ListedArtifact, Lister, Stored,
};
use crate::edition::{inspect_root, RootState, EDITION_AREA};
use crate::fault::DepotError;
use crate::fsguard::{mint_owner_file, open_unfollowed, read_capped, InodeStamp};
use crate::hexkey::{hash_of_bytes, HexKey};
use crate::latch::LatchKind;
use crate::layout::{Depot, AREA_DOCK};
use crate::notices::{
    cast_not_recorded, cast_recorded, cast_recorder_aborted, cast_recorder_busy, cast_recorder_listing_failed,
    cast_recorder_spawned, say_job_refused,
};

/// The binary's internal mode that runs a recorder job (§2.8).
pub(crate) const RECORDER_MODE: &str = "__record-replay";
/// Environment flag instructing the rustc wrapper to fail instead of compiling during a listing.
pub const LISTING_ONLY_ENV: &str = "__WHIZZLER_LISTING";
const JOB_VERSION: u64 = 6;
const JOB_KIND: &str = "castjob";
const JOB_EXT: &str = ".json";
const JOB_LIMIT_BYTES: u64 = 16 << 20;
const LISTING_LIMIT: Duration = Duration::from_secs(300);
const LISTING_POLL: Duration = Duration::from_millis(20);
const LISTING_STDERR_CAP_BYTES: usize = 64 * 1024;
/// Role markers never handed to the recorder, on every platform (§12.7).
pub(crate) const STRIPPED_MARKERS: [&str; 5] =
    ["__WHIZZLER_WRAPPER", "__WHIZZLER_RUSTDOC", "__WHIZZLER_REAL_LINKER", "__WHIZZLER_NATIVE_WRAPPERS", "__WHIZZLER_SESSION"];
const SESSION_MARKER: &str = "__WHIZZLER_SESSION";

/// One regular file of the profile directory (or its tracked output subdirectories)
/// at the end of the build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShelfFile {
    pub rel: String,
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mod_ns: u64,
    pub chg_ns: u64,
}

/// Serialised listing command carried in the `0600` job file for the detached worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JobLister {
    pub program: String,
    pub args: Vec<String>,
    pub base_env: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
}

impl JobLister {
    fn from_lister(lister: &Lister) -> Result<Self, String> {
        let program = utf8(&lister.program)?;
        let mut args = Vec::with_capacity(lister.args.len());
        for arg in &lister.args {
            args.push(
                arg.to_str()
                    .ok_or_else(|| "a listing argument is not valid UTF-8".to_string())?
                    .to_string(),
            );
        }
        let base_env = lister
            .base_env
            .iter()
            .filter_map(|(k, v)| Some((k.to_str()?.to_string(), v.to_str()?.to_string())))
            .collect();
        let mut env = Vec::with_capacity(lister.env.len());
        for (k, v) in &lister.env {
            let key = k
                .to_str()
                .ok_or_else(|| "a listing environment key is not valid UTF-8".to_string())?
                .to_string();
            let val = match v {
                Some(s) => Some(
                    s.to_str()
                        .ok_or_else(|| "a listing environment value is not valid UTF-8".to_string())?
                        .to_string(),
                ),
                None => None,
            };
            env.push((key, val));
        }
        Ok(Self { program, args, base_env, env })
    }

    fn to_lister(&self, cwd: &Path) -> Lister {
        Lister {
            program: PathBuf::from(&self.program),
            args: self.args.iter().map(OsString::from).collect(),
            base_env: self
                .base_env
                .iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v)))
                .collect(),
            env: self
                .env
                .iter()
                .map(|(k, v)| (OsString::from(k), v.as_ref().map(OsString::from)))
                .collect(),
            cwd: cwd.to_path_buf(),
        }
    }
}

/// A recorder job (D3.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CastJob {
    pub portable: HexKey,
    pub bound: HexKey,
    pub root: String,
    pub checkout_top: String,
    pub tree_top: String,
    pub yard: String,
    pub shelf: String,
    pub profile: String,
    pub subcommand: String,
    pub test_mode: bool,
    pub head: String,
    pub git_dir: String,
    pub pre_build_index_mtime_ns: Option<u64>,
    pub done_ns: u64,
    pub seen: Vec<ShelfFile>,
    /// The directory the build (and its listing) ran in.
    pub dir: String,
    /// The listing command the detached worker runs after pre-flight checks pass.
    pub lister: JobLister,
    pub captured_listing: Option<PathBuf>,
    pub dirty_record: bool,
    pub dirty_started_ns: Option<u64>,
}

fn utf8(path: &Path) -> Result<String, String> {
    path.to_str().map(str::to_string).ok_or_else(|| format!("{} is not valid UTF-8", path.display()))
}

fn clamp_ns(ns: i128) -> u64 {
    ns.clamp(0, u64::MAX as i128) as u64
}

fn system_time_to_ns(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0).min(u64::MAX as u128) as u64
}

fn stamp_shelf_dir(dir: &Path, rel_prefix: &str, safe_leaf_only: bool, out: &mut Vec<ShelfFile>) {
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return;
    }
    let Ok(listing) = std::fs::read_dir(dir) else { return };
    for entry in listing.flatten() {
        let entry_path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&entry_path) else { continue };
        if !meta.is_file() {
            continue;
        }
        let Some(leaf) = entry.file_name().to_str().map(str::to_string) else { continue };
        if safe_leaf_only && !leaf_is_safe(&leaf) {
            continue;
        }
        let Ok(id) = InodeStamp::at(&entry_path) else { continue };
        let rel = if rel_prefix.is_empty() { leaf } else { format!("{rel_prefix}/{leaf}") };
        out.push(ShelfFile {
            rel,
            dev: id.dev,
            ino: id.ino,
            len: id.len,
            mod_ns: clamp_ns(id.mtime_ns),
            chg_ns: clamp_ns(id.ctime_ns),
        });
    }
}

/// Every regular file in the profile directory and its real `examples` directory,
/// plus `deps/` and Cargo 1.102+ `build/<pkg>/<hash>/out/` when `include_test_dirs`
/// is `true` (`test`/`t`). Symlinks are never followed at any level.
pub(crate) fn snapshot_shelf(shelf: &Path, include_test_dirs: bool) -> Vec<ShelfFile> {
    let mut out = Vec::new();
    stamp_shelf_dir(shelf, "", false, &mut out);
    stamp_shelf_dir(&shelf.join(EXAMPLES_DIR), EXAMPLES_DIR, false, &mut out);
    if include_test_dirs {
        stamp_shelf_dir(&shelf.join(DEPS_DIR), DEPS_DIR, true, &mut out);
        let build = shelf.join(BUILD_DIR);
        if std::fs::symlink_metadata(&build).is_ok_and(|m| m.is_dir())
            && let Ok(pkgs) = std::fs::read_dir(&build)
        {
            for pkg_entry in pkgs.flatten() {
                let pkg_path = pkg_entry.path();
                let Some(pkg) = pkg_entry.file_name().to_str().map(str::to_string) else { continue };
                if !leaf_is_safe(&pkg) || !std::fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let Ok(hashes) = std::fs::read_dir(&pkg_path) else { continue };
                for hash_entry in hashes.flatten() {
                    let hash_path = hash_entry.path();
                    let Some(hash) = hash_entry.file_name().to_str().map(str::to_string) else { continue };
                    if !leaf_is_safe(&hash) || !std::fs::symlink_metadata(&hash_path).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                    let out_dir = hash_path.join(OUT_DIR);
                    let prefix = format!("{BUILD_DIR}/{pkg}/{hash}/{OUT_DIR}");
                    stamp_shelf_dir(&out_dir, &prefix, true, &mut out);
                }
            }
        }
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    out
}

impl CastJob {
    pub(crate) fn from_plan(
        root: &Path,
        plan: &CastPlan,
        lister: &Lister,
        seen: Vec<ShelfFile>,
        done: SystemTime,
    ) -> Result<CastJob, String> {
        Ok(CastJob {
            portable: plan.portable,
            bound: plan.bound,
            root: utf8(root)?,
            checkout_top: utf8(&plan.checkout_top)?,
            tree_top: utf8(&plan.tree_top)?,
            yard: utf8(&plan.yard)?,
            shelf: utf8(&plan.shelf)?,
            profile: plan.profile.clone(),
            subcommand: plan.subcommand.clone(),
            test_mode: plan.test_mode,
            head: plan.head.clone(),
            git_dir: utf8(&plan.git_dir)?,
            pre_build_index_mtime_ns: plan.pre_build_index_mtime.map(system_time_to_ns),
            done_ns: system_time_to_ns(done),
            seen,
            dir: utf8(&lister.cwd)?,
            lister: JobLister::from_lister(lister)?,
            captured_listing: None,
            dirty_record: false,
            dirty_started_ns: None,
        })
    }

    pub(crate) fn encode(&self) -> String {
        let seen: Vec<Value> = self
            .seen
            .iter()
            .map(|f| {
                json!({"rel": f.rel, "dev": f.dev, "ino": f.ino, "len": f.len,
                       "mod_ns": f.mod_ns, "chg_ns": f.chg_ns})
            })
            .collect();
        let mut base_env = Vec::with_capacity(self.lister.base_env.len());
        for (key, val) in &self.lister.base_env {
            base_env.push(Value::Array(vec![Value::String(key.clone()), Value::String(val.clone())]));
        }
        let mut env_edits = Vec::with_capacity(self.lister.env.len());
        for (key, val) in &self.lister.env {
            let v = match val {
                Some(text) => Value::String(text.clone()),
                None => Value::Null,
            };
            env_edits.push(Value::Array(vec![Value::String(key.clone()), v]));
        }
        let value = json!({
            "wz_cast_job": JOB_VERSION,
            "portable": self.portable.as_str(), "bound": self.bound.as_str(),
            "root": self.root, "checkout_top": self.checkout_top, "tree_top": self.tree_top,
            "yard": self.yard, "shelf": self.shelf, "profile": self.profile, "subcommand": self.subcommand, "test_mode": self.test_mode, "head": self.head,
            "git_dir": self.git_dir,
            "pre_build_index_mtime_ns": self.pre_build_index_mtime_ns,
            "done_ns": self.done_ns,
            "seen": seen,
            "dir": self.dir,
            "captured_listing": self.captured_listing,
            "dirty_record": self.dirty_record,
            "dirty_started_ns": self.dirty_started_ns,
            "lister": {
                "program": self.lister.program,
                "args": self.lister.args,
                "base_env": base_env,
                "env": env_edits,
            },
        });
        value.to_string()
    }

    /// Strict: unknown version, a missing key or a wrong type → `None`.
    pub(crate) fn decode(bytes: &[u8]) -> Option<CastJob> {
        let value: Value = serde_json::from_slice(bytes).ok()?;
        let top = value.as_object()?;
        if top.get("wz_cast_job")?.as_u64()? != JOB_VERSION {
            return None;
        }
        let text = |map: &Map<String, Value>, key: &str| map.get(key)?.as_str().map(str::to_string);
        let number = |map: &Map<String, Value>, key: &str| map.get(key)?.as_u64();
        let pre_build_index_mtime_ns = match top.get("pre_build_index_mtime_ns")? {
            Value::Null => None,
            Value::Number(n) => Some(n.as_u64()?),
            _ => return None,
        };
        let mut seen = Vec::new();
        for item in top.get("seen")?.as_array()? {
            let item = item.as_object()?;
            let rel = text(item, "rel")?;
            if rel.is_empty() {
                return None;
            }
            seen.push(ShelfFile {
                rel,
                dev: number(item, "dev")?,
                ino: number(item, "ino")?,
                len: number(item, "len")?,
                mod_ns: number(item, "mod_ns")?,
                chg_ns: number(item, "chg_ns")?,
            });
        }
        let lister_obj = top.get("lister")?.as_object()?;
        let program = text(lister_obj, "program")?;
        let mut args = Vec::new();
        for a in lister_obj.get("args")?.as_array()? {
            args.push(a.as_str()?.to_string());
        }
        let mut base_env = Vec::new();
        for pair in lister_obj.get("base_env")?.as_array()? {
            let pair = pair.as_array()?;
            if pair.len() != 2 {
                return None;
            }
            base_env.push((pair[0].as_str()?.to_string(), pair[1].as_str()?.to_string()));
        }
        let mut env = Vec::new();
        for pair in lister_obj.get("env")?.as_array()? {
            let pair = pair.as_array()?;
            if pair.len() != 2 {
                return None;
            }
            let k = pair[0].as_str()?.to_string();
            let v = match &pair[1] {
                Value::Null => None,
                Value::String(s) => Some(s.clone()),
                _ => return None,
            };
            env.push((k, v));
        }
        Some(CastJob {
            portable: HexKey::parse(&text(top, "portable")?)?,
            bound: HexKey::parse(&text(top, "bound")?)?,
            root: text(top, "root")?,
            checkout_top: text(top, "checkout_top")?,
            tree_top: text(top, "tree_top")?,
            yard: text(top, "yard")?,
            shelf: text(top, "shelf")?,
            profile: text(top, "profile")?,
            subcommand: text(top, "subcommand").unwrap_or_else(|| "build".to_string()),
            test_mode: top.get("test_mode")?.as_bool()?,
            head: text(top, "head")?,
            git_dir: text(top, "git_dir")?,
            pre_build_index_mtime_ns,
            done_ns: number(top, "done_ns")?,
            seen,
            dir: text(top, "dir")?,
            captured_listing: match top.get("captured_listing") {
                None | Some(Value::Null) => None,
                Some(value) => Some(PathBuf::from(value.as_str()?)),
            },
            dirty_record: top.get("dirty_record").and_then(Value::as_bool).unwrap_or(false),
            dirty_started_ns: top.get("dirty_started_ns").and_then(Value::as_u64),
            lister: JobLister { program, args, base_env, env },
        })
    }

    fn index_mtime_changed(&self) -> bool {
        let Some(before_ns) = self.pre_build_index_mtime_ns else { return false };
        let Some(after) = index_mtime(Path::new(&self.git_dir)) else { return false };
        system_time_to_ns(after) != before_ns
    }

    fn verify_clean_head_tree(&self) -> Result<String, String> {
        let checkout_top = Path::new(&self.checkout_top);
        let yard = Path::new(&self.yard);
        let head = discover(checkout_top).and_then(|place| read_head(&place));
        if head.as_deref() != Some(self.head.as_str()) {
            return Err("HEAD changed".to_string());
        }
        if status::tree_is_clean(checkout_top, yard) != Some(true) {
            return Err("the work tree is dirty".to_string());
        }
        tree_of(checkout_top, &self.head).ok_or_else(|| "the tree id cannot be read".to_string())
    }

    pub(super) fn scene(&self) -> CaptureScene {
        let checkout_top = PathBuf::from(&self.checkout_top);
        let given = discover(Path::new(&self.dir)).map(|p| p.checkout_top).unwrap_or_else(|| checkout_top.clone());
        CaptureScene {
            portable: self.portable,
            bound: self.bound,
            needles: root_needles(&checkout_top, &given),
            checkout_top,
            tree_top: PathBuf::from(&self.tree_top),
            yard: PathBuf::from(&self.yard),
            shelf: PathBuf::from(&self.shelf),
            subcommand: self.subcommand.clone(),
            test_mode: self.test_mode,
            head: self.head.clone(),
            head_tree: Default::default(),
        }
    }
}

/// Builds the detached recorder command (§11.8.8 step 3, §12.7).
pub(crate) fn recorder_command(program: &Path, job: &Path, cargo_env: &[(OsString, OsString)], trace: bool) -> Command {
    let is_marker = |name: &OsStr| name.to_str().is_some_and(|n| STRIPPED_MARKERS.iter().any(|m| m.eq_ignore_ascii_case(n)));
    let kept_env = cargo_env.iter().filter(|(name, _)| !is_marker(name)).map(|(name, value)| (name, value));
    let mut cmd = Command::new(program);
    cmd.args([OsStr::new(RECORDER_MODE), job.as_os_str()]).env_clear().envs(kept_env);
    let errors = match trace {
        true => process::Stdio::inherit(),
        false => process::Stdio::null(),
    };
    cmd.stdout(process::Stdio::null()).stderr(errors).stdin(process::Stdio::null());
    cut_loose(&mut cmd);
    cmd
}

/// Collects open, inheritable descriptors in `3..cap` before `fork` so `pre_exec`
/// avoids sweeping up to 65,536 closed descriptors via `fcntl`. Returns `None` if
/// `/dev/fd` (macOS) or `/proc/self/fd` (Linux) is unavailable.
#[cfg(unix)]
fn collect_inheritable_fds(cap: libc::c_int) -> Option<Vec<libc::c_int>> {
    #[cfg(target_os = "macos")]
    let fd_dir = "/dev/fd";
    #[cfg(target_os = "linux")]
    let fd_dir = "/proc/self/fd";
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let fd_dir = "/dev/fd";

    let entries = std::fs::read_dir(fd_dir).ok()?;
    let mut fds = Vec::new();
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else { continue };
        let Ok(fd) = name.parse::<libc::c_int>() else { continue };
        if fd >= 3 && fd < cap {
            // SAFETY: `fcntl(F_GETFD)` on any descriptor number is safe; closed fds return -1.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            if flags >= 0 && (flags & libc::FD_CLOEXEC) == 0 {
                fds.push(fd);
            }
        }
    }
    Some(fds)
}

/// Makes the child outlive the build: its own session, and no inherited descriptors
/// beyond the standard three.
#[cfg(unix)]
fn cut_loose(cmd: &mut Command) {
    let cap = fd_sweep_cap();
    let open_fds = collect_inheritable_fds(cap);
    // SAFETY: the closure runs between fork and exec and calls only async-signal-safe
    // functions (setsid, fcntl) without heap allocation.
    unsafe {
        std::os::unix::process::CommandExt::pre_exec(cmd, move || match libc::setsid() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => {
                match &open_fds {
                    Some(fds) => {
                        for &fd in fds {
                            close_on_exec(fd);
                        }
                    }
                    None => (3..cap).for_each(close_on_exec),
                }
                Ok(())
            }
        });
    }
}

/// Sets `FD_CLOEXEC` on `fd` if it is open and lacks it (async-signal-safe: fcntl only).
#[cfg(unix)]
fn close_on_exec(fd: libc::c_int) {
    // SAFETY: fcntl on any descriptor number is safe; a closed one reports an error.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 || flags & libc::FD_CLOEXEC != 0 {
        return;
    }
    // SAFETY: as above.
    unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
}

/// The highest descriptor to mark close-on-exec (the soft limit, capped).
#[cfg(unix)]
fn fd_sweep_cap() -> libc::c_int {
    const SWEEP_CAP: u64 = 65_536;
    const SWEEP_FALLBACK: u64 = 1_024;
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit writes into the struct we own.
    let soft = match unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } {
        #[allow(clippy::unnecessary_cast)] // rlim_t is not u64 on every Unix
        0 => limit.rlim_cur as u64,
        _ => SWEEP_FALLBACK,
    };
    soft.min(SWEEP_CAP) as libc::c_int
}

#[cfg(windows)]
fn cut_loose(cmd: &mut Command) {
    std::os::windows::process::CommandExt::creation_flags(cmd, win::DETACHED_BREAKAWAY_FLAGS);
}

#[cfg(not(any(unix, windows)))]
fn cut_loose(_cmd: &mut Command) {}

pub(super) fn spawn_detached_pub(cmd: &mut Command, _tracing: bool) -> std::io::Result<process::Child> {
    #[cfg(windows)]
    let _std_guard = win::ScopedStdInherit::pause(_tracing);
    spawn_detached_best_effort(cmd)
}
fn spawn_detached_best_effort(cmd: &mut Command) -> std::io::Result<process::Child> {
    #[cfg(windows)]
    {
        std::os::windows::process::CommandExt::creation_flags(cmd, win::DETACHED_BREAKAWAY_FLAGS);
        match cmd.spawn() {
            Ok(child) => Ok(child),
            Err(err) if err.raw_os_error() == Some(win::ERROR_ACCESS_DENIED) => {
                std::os::windows::process::CommandExt::creation_flags(cmd, win::DETACHED_GROUP_FLAGS);
                cmd.spawn()
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(not(windows))]
    {
        cmd.spawn()
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::sync::{Mutex, MutexGuard};

    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    pub(super) const ERROR_ACCESS_DENIED: i32 = 5;
    /// No console window and its own process group (avoids combining mutually
    /// exclusive `DETACHED_PROCESS` and `CREATE_NO_WINDOW`).
    pub(super) const DETACHED_GROUP_FLAGS: u32 = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
    /// Preferred detached flags so `__record-replay` survives CI/IDE Job Object closure.
    pub(super) const DETACHED_BREAKAWAY_FLAGS: u32 = DETACHED_GROUP_FLAGS | CREATE_BREAKAWAY_FROM_JOB;
    const STD_HANDLES: [u32; 3] = [-10i32 as u32, -11i32 as u32, -12i32 as u32];
    const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;
    const INVALID_HANDLE: isize = -1;

    static INHERIT_GATE: Mutex<()> = Mutex::new(());

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn GetHandleInformation(handle: *mut c_void, flags: *mut u32) -> i32;
        fn SetHandleInformation(handle: *mut c_void, mask: u32, flags: u32) -> i32;
    }

    /// Temporarily clears `HANDLE_FLAG_INHERIT` on this process's standard handles
    /// around a detached spawn and restores their original flags on drop.
    pub(super) struct ScopedStdInherit {
        _gate: MutexGuard<'static, ()>,
        saved: [(*mut c_void, u32); 3],
        count: usize,
    }

    impl ScopedStdInherit {
        pub(super) fn pause(keep_stderr: bool) -> Self {
            let gate = INHERIT_GATE.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = [(std::ptr::null_mut(), 0u32); 3];
            let mut count = 0;
            for (idx, which) in STD_HANDLES.into_iter().enumerate() {
                if keep_stderr && idx == 2 {
                    continue;
                }
                // SAFETY: plain kernel32 calls on handles owned by this process.
                unsafe {
                    let handle = GetStdHandle(which);
                    if !handle.is_null() && handle as isize != INVALID_HANDLE {
                        let mut flags = 0u32;
                        if GetHandleInformation(handle, &mut flags) != 0 && (flags & HANDLE_FLAG_INHERIT) != 0 {
                            SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
                            saved[count] = (handle, flags);
                            count += 1;
                        }
                    }
                }
            }
            Self { _gate: gate, saved, count }
        }
    }

    impl Drop for ScopedStdInherit {
        fn drop(&mut self) {
            for &(handle, flags) in &self.saved[..self.count] {
                // SAFETY: handle and flags were captured from GetHandleInformation above.
                unsafe {
                    SetHandleInformation(handle, HANDLE_FLAG_INHERIT, flags & HANDLE_FLAG_INHERIT);
                }
            }
        }
    }
}

impl Depot {
    /// Writes head-seen marker + job file, spawns `<current_exe> __record-replay <job>` detached.
    /// Err = spawn failed (job file already deleted): the binary records synchronously.
    pub fn spawn_cast_recorder(&self, plan: &CastPlan, lister: &Lister, build_finished: std::time::SystemTime) -> Result<(), String> {
        let program = std::env::current_exe().map_err(|e| format!("the whizzler executable cannot be found ({e})"))?;
        self.spawn_recorder_with(&program, plan, lister, build_finished).map(|_| ())
    }

    /// [`Depot::spawn_cast_recorder`] with an explicit program. Snapshots the profile
    /// directory and hands the listing command to the detached `__record-replay` worker
    /// without blocking the build on a second `cargo` invocation. Returns the job path,
    /// `Ok(None)` when recording is suppressed, or `Err` if the job could not be written
    /// or spawned (so the caller may fall back to synchronous recording).
    pub(crate) fn spawn_recorder_with(&self, program: &Path, plan: &CastPlan, lister: &Lister, done: SystemTime) -> Result<Option<PathBuf>, String> {
        self.spawn_with_capture(program, plan, lister, done, None)
    }

    pub(super) fn spawn_with_capture(
        &self, program: &Path, plan: &CastPlan, lister: &Lister, done: SystemTime, captured: Option<&Path>,
    ) -> Result<Option<PathBuf>, String> {
        if plan.suppressed {
            trace(&cast_not_recorded("the configuration changed during the build"));
            return Ok(None);
        }
        if !plan.dirty_paths.is_empty() {
            trace(&cast_not_recorded("the work tree is dirty (seeded from ancestor cast)"));
            return Ok(None);
        }
        write_head_mark(&plan.shelf, &plan.head);
        let seen = if captured.is_some() {
            super::portable_snap::sealed_snapshot(plan).map_err(|stop| stop.why())?
        } else {
            snapshot_shelf(&plan.shelf, plan.test_mode)
        };
        let mut job = CastJob::from_plan(&self.real_root(), plan, lister, seen, done)?;
        let mut path = self.dock_flat_path(JOB_KIND).map_err(|e| e.to_string())?.into_os_string();
        path.push(JOB_EXT);
        let path = PathBuf::from(path);
        let mut listing = super::portable_snap::ListingCopy::new(captured, &path)?;
        job.captured_listing = listing.0.clone();
        let text = job.encode();
        if text.len() as u64 > JOB_LIMIT_BYTES {
            return Err("the recorder job is too large".to_string());
        }
        let written = (|| {
            let mut file = mint_owner_file(&path)?;
            file.write_all(text.as_bytes())?;
            file.flush()
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&path);
            return Err(format!("the recorder job cannot be written ({e})"));
        }
        let tracing = trace_on();
        let mut cmd = recorder_command(program, &path, &plan.cargo_env, tracing);
        #[cfg(windows)]
        let _std_guard = win::ScopedStdInherit::pause(tracing);
        match spawn_detached_best_effort(&mut cmd) {
            Ok(child) => {
                listing.0 = None; // The child now owns the private copy.
                self.announce_cast(&job.portable, child.id(), &path);
                drop(child); // never waited for
                trace(&cast_recorder_spawned(&job.yard));
                Ok(Some(path))
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                Err(format!("the recorder cannot be started ({e})"))
            }
        }
    }
}

/// Checks a job path before anything reads it (§12.24, D3.6). Returns the depot root.
pub(crate) fn vet_job(job: &Path) -> Result<PathBuf, &'static str> {
    const NOT_IN_DOCK: &str = "not in this depot's dock";
    let job = std::path::absolute(job).map_err(|_| NOT_IN_DOCK)?;
    let dock = job.parent().ok_or(NOT_IN_DOCK)?;
    let area = dock.parent().ok_or(NOT_IN_DOCK)?;
    let root = area.parent().ok_or(NOT_IN_DOCK)?;
    if dock.file_name() != Some(OsStr::new(AREA_DOCK)) || area.file_name() != Some(OsStr::new(EDITION_AREA)) {
        return Err(NOT_IN_DOCK);
    }
    if inspect_root(root) != RootState::Ready {
        return Err(NOT_IN_DOCK);
    }
    for dir in [area, dock] {
        if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
            return Err(NOT_IN_DOCK);
        }
    }
    let meta = std::fs::symlink_metadata(&job).map_err(|_| "not a regular file")?;
    if !meta.is_file() {
        return Err("not a regular file");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions.
        if meta.uid() != unsafe { libc::geteuid() } {
            return Err("not owned by you");
        }
        if meta.mode() & 0o077 != 0 {
            return Err("readable by others");
        }
    }
    Ok(root.to_path_buf())
}

/// Deletes the job file when the recorder exits (once vetting accepted it).
struct JobDisposal(PathBuf);

impl Drop for JobDisposal {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `__record-replay <job>` entry point. Returns the process exit code (0, or 1 for refusal/bad job).
pub fn run_cast_recorder(job: &OsStr) -> i32 {
    let path = PathBuf::from(job);
    let root = match vet_job(&path) {
        Ok(root) => root,
        Err(why) => {
            say_job_refused(&path, why);
            return 1;
        }
    };
    let _disposal = JobDisposal(path.clone());
    let Some(job) = open_unfollowed(&path).and_then(|mut f| read_capped(&mut f, JOB_LIMIT_BYTES)).ok().and_then(|b| CastJob::decode(&b)) else {
        return 1;
    };
    if Path::new(&job.root) != root {
        return 1;
    }
    let depot = Depot::at(&root);
    let _pending = if job.dirty_record {
        depot.pending_dirty_cast(&job.portable)
    } else {
        depot.pending_cast(&job.portable)
    };
    let _listing = job.captured_listing.as_ref().filter(|p| **p == path.with_extension("listing")).cloned().map(JobDisposal);
    let lock_name = hash_of_bytes(job.yard.as_bytes());
    let _latch = match depot.try_latch(LatchKind::Recorder, lock_name.as_str()) {
        Ok(latch) => latch,
        Err(DepotError::Busy) => { trace(&cast_recorder_busy(&job.yard)); return 0; }
        Err(e) => { trace(&cast_not_recorded(&e.to_string())); return 0; }
    };
    let started = Instant::now();
    let res = if job.dirty_record {
        depot.record_dirty_cast_from_job(&job, &|name| std::env::var_os(name))
    } else {
        depot.record_job(&job, &|name| std::env::var_os(name))
    };
    match res {
        Ok(artifacts) => trace(&cast_recorded(artifacts, started.elapsed().as_millis())),
        Err(CaptureStop::Aborted(what)) => trace(&cast_recorder_aborted(what)),
        Err(CaptureStop::NotRecorded(why)) => trace(&cast_not_recorded(&why)),
    }
    0
}

/// Directories of the profile directory a listing Cargo lays out before it compiles
/// anything (§11.8.8 step 5).
const LISTING_SCAFFOLD: [&str; 5] = ["build", "examples", "incremental", "deps", ".fingerprint"];

/// A pre-listing scaffold directory snapshot. On Unix, holding an open `O_DIRECTORY | O_NOFOLLOW`
/// handle prevents the filesystem (e.g. Linux ext4) from immediately recycling a removed
/// directory's inode number before [`sweep_listing_scaffold`] checks it.
struct ScaffoldNote {
    dir: PathBuf,
    before: Option<(u64, u64)>,
    #[cfg(unix)]
    _pin: Option<std::fs::File>,
}

/// Device and inode of a real directory (not followed through a symlink).
fn dir_identity(path: &Path) -> Option<(u64, u64)> {
    std::fs::symlink_metadata(path).ok().filter(std::fs::Metadata::is_dir)?;
    let stamp = InodeStamp::at(path).ok()?;
    Some((stamp.dev, stamp.ino))
}

#[cfg(unix)]
fn pin_dir(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .ok()
}

/// The scaffold directories, the profile directory and the target directory with their
/// identities before the listing, deepest first.
fn note_scaffold(scene: &CaptureScene) -> Vec<ScaffoldNote> {
    let mut dirs: Vec<PathBuf> = LISTING_SCAFFOLD
        .iter()
        .map(|leaf| scene.shelf.join(leaf))
        .chain([scene.shelf.clone(), scene.yard.clone()])
        .collect();
    dirs.dedup();
    dirs.into_iter()
        .map(|dir| {
            let before = dir_identity(&dir);
            #[cfg(unix)]
            let _pin = before.and_then(|_| pin_dir(&dir));
            ScaffoldNote {
                dir,
                before,
                #[cfg(unix)]
                _pin,
            }
        })
        .collect()
}

/// After a failed listing: removes each noted directory the listing created (absent
/// before, or another directory now) that is still empty. A directory that existed
/// before, or holds anything, is never touched.
fn sweep_listing_scaffold(noted: &[ScaffoldNote]) {
    for note in noted {
        let now = dir_identity(&note.dir);
        if now.is_some() && now != note.before {
            // remove_dir refuses a non-empty directory, so a concurrent build's files stay.
            let _ = std::fs::remove_dir(&note.dir);
        }
    }
}

/// The listing's own run, as wall-clock nanoseconds: from just before it was started to
/// just after it exited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ListingSpan {
    began_ns: i128,
    ended_ns: i128,
}

impl ListingSpan {
    const CAPTURED: Self = Self { began_ns: i128::MAX, ended_ns: i128::MAX };

    fn begin_ns() -> i128 {
        // On Windows, NTFS change/write timestamps come from the coarse system tick
        // (`GetSystemTimeAsFileTime`, ~15.6 ms). On Linux, pre-6.13 kernels and unqueried
        // inodes stamp `ctime` from `CLOCK_REALTIME_COARSE` (which lags `CLOCK_REALTIME`
        // by up to one jiffy), whereas Linux 6.13+ multigrain timestamps stamp fine
        // `CLOCK_REALTIME` (ahead of `CLOCK_REALTIME_COARSE`). Taking `CLOCK_REALTIME_COARSE`
        // at start and `CLOCK_REALTIME` at end brackets both coarse and multigrain inodes.
        #[cfg(windows)]
        {
            Self::win_coarse_ns()
        }
        #[cfg(target_os = "linux")]
        {
            let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            // SAFETY: `ts` is a valid writable `timespec`.
            if unsafe { libc::clock_gettime(libc::CLOCK_REALTIME_COARSE, &mut ts) } == 0 {
                return (ts.tv_sec as i128) * 1_000_000_000 + (ts.tv_nsec as i128);
            }
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i128)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i128)
        }
    }

    fn end_ns() -> i128 {
        #[cfg(windows)]
        {
            Self::win_coarse_ns()
        }
        #[cfg(not(windows))]
        {
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i128)
        }
    }

    #[cfg(windows)]
    fn win_coarse_ns() -> i128 {
        const FILETIME_UNIX_DIFF_100NS: i128 = 116_444_736_000_000_000;
        #[repr(C)]
        struct WinFileTime {
            low: u32,
            high: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetSystemTimeAsFileTime(out: *mut WinFileTime);
        }
        let mut ft = WinFileTime { low: 0, high: 0 };
        // SAFETY: `ft` is a valid writable FILETIME output struct.
        unsafe { GetSystemTimeAsFileTime(&mut ft) };
        let ticks = (i64::from(ft.high) << 32) | i64::from(ft.low);
        (i128::from(ticks) - FILETIME_UNIX_DIFF_100NS).saturating_mul(100)
    }
}

/// Every listed artifact's post-listing stamp agrees with the build's snapshot: same
/// device, size and modification time, and either the same inode and change time (the
/// listing left it alone) or a replacement whose sub-second change time falls inside the
/// listing's run (Cargo re-copies uplifted outputs on every run, keeping the mtime; on
/// Linux ext4 an unlink+write can immediately reuse the freed inode number).
/// Anything else (a write after the listing exited, or a change time too coarse to
/// place) fails the record.
fn outputs_match_build(listed: &[ListedArtifact], stamps: &[InodeStamp], snapshot: &[ShelfFile], span: ListingSpan) -> bool {
    if listed.len() != stamps.len() || (span == ListingSpan::CAPTURED && listed.len() != snapshot.len()) {
        return false;
    }
    let by_rel: HashMap<&str, &ShelfFile> = snapshot.iter().map(|s| (s.rel.as_str(), s)).collect();
    listed.iter().zip(stamps).all(|(item, now)| {
        let Some(snap) = by_rel.get(item.rel.as_str()) else { return false };
        if now.dev != snap.dev || now.len != snap.len || clamp_ns(now.mtime_ns) != snap.mod_ns {
            return false;
        }
        let untouched = now.ino == snap.ino && clamp_ns(now.ctime_ns) == snap.chg_ns;
        let fine = now.ctime_ns % 1_000_000_000 != 0;
        let replaced = now.ino != snap.ino || clamp_ns(now.ctime_ns) != snap.chg_ns;
        let recopied = replaced && fine && (span.began_ns..=span.ended_ns).contains(&now.ctime_ns);
        untouched || recopied
    })
}

/// Cargo reported every unit of the listing as fresh (nothing was rebuilt).
fn listing_is_fresh(listing: &[u8]) -> bool {
    listing.split(|b| *b == b'\n').all(|line| {
        let Ok(message) = serde_json::from_slice::<Value>(line.trim_ascii()) else { return true };
        message.get("reason").and_then(Value::as_str) != Some(super::ARTIFACT_REASON)
            || message.get("fresh").and_then(Value::as_bool) != Some(false)
    })
}

pub(super) fn stamp_outputs_pub(listed: &[ListedArtifact]) -> Result<Vec<InodeStamp>, CaptureStop> { stamp_outputs(listed) }
fn stamp_outputs(listed: &[ListedArtifact]) -> Result<Vec<InodeStamp>, CaptureStop> {
    listed.iter().map(|item| match std::fs::symlink_metadata(&item.path) {
        Ok(meta) if meta.is_file() => InodeStamp::at(&item.path).map_err(|_| CaptureStop::Aborted("outputs")),
        _ => Err(CaptureStop::Aborted("outputs")),
    }).collect()
}

/// Every listed output still carries the stamp taken after the listing.
pub(super) fn outputs_still(listed: &[ListedArtifact], stamps: &[InodeStamp]) -> bool {
    listed.len() == stamps.len()
        && listed.iter().zip(stamps).all(|(item, stamp)| {
            std::fs::symlink_metadata(&item.path).is_ok_and(|meta| meta.is_file())
                && InodeStamp::at(&item.path).is_ok_and(|now| now == *stamp)
        })
}

/// True when Cargo's listing stderr indicates that the wrapper blocked a compile.
pub fn listing_reports_compile(stderr: &[u8]) -> bool {
    String::from_utf8_lossy(stderr).contains("listing would compile")
}

fn is_error_line(line: &str) -> bool {
    line.contains("[wz error]") || line.starts_with("error:") || line.starts_with("error[")
}

fn join_head_capped(lines: &[&str], max_chars: usize) -> Option<String> {
    let mut parts = Vec::new();
    let mut len = 0usize;
    for &line in lines {
        let sep = if parts.is_empty() { 0 } else { 3 };
        if len + sep >= max_chars {
            break;
        }
        let room = max_chars - len - sep;
        let count = line.chars().count();
        let clipped: String = if count > room { line.chars().take(room).collect() } else { line.to_string() };
        len += sep + clipped.chars().count();
        parts.push(clipped);
        if count > room {
            break;
        }
    }
    (!parts.is_empty()).then(|| parts.join(" | "))
}

fn join_tail_capped(lines: &[&str], max_chars: usize) -> Option<String> {
    let mut parts = Vec::new();
    let mut len = 0usize;
    for &line in lines.iter().rev() {
        let sep = if parts.is_empty() { 0 } else { 3 };
        if len + sep >= max_chars {
            break;
        }
        let room = max_chars - len - sep;
        let count = line.chars().count();
        if count <= room {
            len += sep + count;
            parts.push(line.to_string());
        } else {
            if parts.is_empty() {
                parts.push(line.chars().skip(count - room).collect());
            }
            break;
        }
    }
    parts.reverse();
    (!parts.is_empty()).then(|| parts.join(" | "))
}

/// Condenses a listing child's stderr into a bounded single-line excerpt for trace
/// output, prioritizing `[wz error]`, `error:`, and `error[` lines over earlier Cargo
/// warnings and otherwise keeping the trailing non-empty lines within 240 chars.
pub fn listing_stderr_excerpt(stderr: &[u8]) -> Option<String> {
    const MAX_CHARS: usize = 240;
    let text = String::from_utf8_lossy(stderr);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return None;
    }
    let errors: Vec<&str> = lines.iter().copied().filter(|l| is_error_line(l)).collect();
    if !errors.is_empty() {
        join_head_capped(&errors, MAX_CHARS)
    } else {
        join_tail_capped(&lines, MAX_CHARS)
    }
}

fn format_listing_exit(status: process::ExitStatus, stderr: &[u8]) -> String {
    match listing_stderr_excerpt(stderr) {
        Some(detail) => format!("cargo exited with {status} ({detail})"),
        None => format!("cargo exited with {status}"),
    }
}

pub(crate) struct ListingFailure {
    pub message: String,
    pub would_compile: bool,
}

impl ListingFailure {
    fn other(message: String) -> ListingFailure {
        ListingFailure { message, would_compile: false }
    }
}

fn read_tail_capped(mut reader: impl std::io::Read, cap: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > cap.saturating_mul(2) {
                    let drop = buf.len() - cap;
                    buf.drain(..drop);
                }
            }
        }
    }
    if buf.len() > cap {
        let drop = buf.len() - cap;
        buf.drain(..drop);
    }
    buf
}

/// Runs the listing command (stdin closed; trailing stderr always captured up to 64 KiB
/// so `listing would compile` can be detected even when tracing is off), 300 s limit:
/// the build's Cargo environment (markers included, so the listing is a no-op) with the
/// lister's changes, never the session log.
pub(crate) fn run_listing(lister: &Lister) -> Result<Vec<u8>, ListingFailure> {
    let mut cmd = Command::new(&lister.program);
    cmd.args(&lister.args)
        .current_dir(&lister.cwd)
        .stdin(process::Stdio::null())
        .stderr(process::Stdio::piped())
        .stdout(process::Stdio::piped());
    if !lister.base_env.is_empty() {
        cmd.env_clear().envs(lister.base_env.iter().map(|(k, v)| (k, v)));
    }
    for (name, value) in &lister.env {
        match value {
            Some(value) => cmd.env(name, value),
            None => cmd.env_remove(name),
        };
    }
    cmd.env_remove(SESSION_MARKER);
    let mut child = cmd.spawn().map_err(|e| ListingFailure::other(e.to_string()))?;
    let mut stdout = child.stdout.take().ok_or_else(|| ListingFailure::other("no stdout".to_string()))?;
    let reader = std::thread::spawn(move || {
        let mut out = Vec::new();
        stdout.read_to_end(&mut out).map(|_| out)
    });
    let stderr_reader = child
        .stderr
        .take()
        .map(|err| std::thread::spawn(move || read_tail_capped(err, LISTING_STDERR_CAP_BYTES)));
    let deadline = Instant::now() + LISTING_LIMIT;
    let mut poll = Duration::from_millis(1);
    let status = loop {
        match child.try_wait().map_err(|e| ListingFailure::other(e.to_string()))? {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ListingFailure::other("it took longer than 300 s".to_string()));
            }
            None => {
                std::thread::sleep(poll);
                poll = (poll * 2).min(LISTING_POLL);
            }
        }
    };
    let out = reader
        .join()
        .map_err(|_| ListingFailure::other("the reader failed".to_string()))?
        .map_err(|e| ListingFailure::other(e.to_string()))?;
    let err_bytes = stderr_reader.and_then(|h| h.join().ok()).unwrap_or_default();
    if !status.success() {
        return Err(ListingFailure {
            message: format_listing_exit(status, &err_bytes),
            would_compile: listing_reports_compile(&err_bytes),
        });
    }
    Ok(out)
}

/// Verifies that the target and profile directories still exist as real directories
/// and their outputs still match the post-build snapshot before the detached worker
/// invokes Cargo (so `rm -rf target` or a concurrent build never gets touched by Cargo).
fn shelf_matches_snapshot(scene: &CaptureScene, job: &CastJob) -> Result<(), CaptureStop> {
    if !std::fs::symlink_metadata(&scene.yard).is_ok_and(|m| m.is_dir())
        || !std::fs::symlink_metadata(&scene.shelf).is_ok_and(|m| m.is_dir())
    {
        return Err(CaptureStop::Aborted("outputs"));
    }
    // A captured job carries only sealed artifacts. outputs_match_build checks the entire set.
    if job.captured_listing.is_none() && snapshot_shelf(&scene.shelf, scene.test_mode) != job.seen {
        return Err(CaptureStop::Aborted("outputs"));
    }
    Ok(())
}

impl Depot {
    /// Steps 4–10 of §11.8.8 "Running", with `run_listing` executing off the build's
    /// critical path after verifying that `HEAD`, work tree, and `target/` are unchanged.
    pub(crate) fn record_job(
        &self,
        job: &CastJob,
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
    ) -> Result<usize, CaptureStop> {
        let scene = job.scene();
        if job.captured_listing.is_none() {
            super::portable_snap::timed("check checkout", || self.still_same_fast(&scene))?;
        }
        shelf_matches_snapshot(&scene, job)?;

        if let Some(path) = &job.captured_listing {
            let listing = super::portable_snap::read_listing(path)?;
            // No second Cargo process ran, so no replacement can count as a recopy.
            return self.record_listed_job(&scene, &job.seen, job.done_ns, &listing, ListingSpan::CAPTURED, true, lookup);
        }

        let lister = job.lister.to_lister(Path::new(&job.dir));
        let scaffold = note_scaffold(&scene);
        let mut seen = job.seen.clone();
        let mut began_ns = ListingSpan::begin_ns();
        let mut allow_index_refresh = false;
        let listing = match run_listing(&lister) {
            Ok(listing) => listing,
            Err(fail) => {
                if !fail.would_compile || !job.index_mtime_changed() {
                    sweep_listing_scaffold(&scaffold);
                    trace(&cast_recorder_listing_failed(&fail.message));
                    return Err(CaptureStop::NotRecorded(format!("listing failed ({})", fail.message)));
                }
                let tree_before = match job.verify_clean_head_tree() {
                    Ok(tree) => tree,
                    Err(why) => {
                        sweep_listing_scaffold(&scaffold);
                        let msg = format!("{} (fallback skipped: {why})", fail.message);
                        trace(&cast_recorder_listing_failed(&msg));
                        return Err(CaptureStop::NotRecorded(format!("listing failed ({msg})")));
                    }
                };
                trace("recorder: .git/index changed mid-build; retrying listing once without LISTING_ONLY");
                let retry_lister = lister.without_listing_only();
                began_ns = ListingSpan::begin_ns();
                let listing = match run_listing(&retry_lister) {
                    Ok(listing) => listing,
                    Err(retry_fail) => {
                        sweep_listing_scaffold(&scaffold);
                        let msg = format!("retry after .git/index change failed: {}", retry_fail.message);
                        trace(&cast_recorder_listing_failed(&msg));
                        return Err(CaptureStop::NotRecorded(format!("listing failed ({msg})")));
                    }
                };
                match job.verify_clean_head_tree() {
                    Ok(tree_after) if tree_after == tree_before => {}
                    Ok(_) => {
                        sweep_listing_scaffold(&scaffold);
                        let msg = "tree changed during .git/index fallback listing";
                        trace(&cast_recorder_listing_failed(msg));
                        return Err(CaptureStop::NotRecorded(format!("listing failed ({msg})")));
                    }
                    Err(why) => {
                        sweep_listing_scaffold(&scaffold);
                        let msg = format!("fallback verification failed: {why}");
                        trace(&cast_recorder_listing_failed(&msg));
                        return Err(CaptureStop::NotRecorded(format!("listing failed ({msg})")));
                    }
                }
                seen = snapshot_shelf(&scene.shelf, scene.test_mode);
                allow_index_refresh = true;
                listing
            }
        };
        let span = ListingSpan { began_ns, ended_ns: ListingSpan::end_ns() };
        let result = self.record_listed_job(&scene, &seen, job.done_ns, &listing, span, allow_index_refresh, lookup);
        if result.is_err() {
            sweep_listing_scaffold(&scaffold);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn record_listed_job(
        &self,
        scene: &CaptureScene,
        seen: &[ShelfFile],
        done_ns: u64,
        listing: &[u8],
        span: ListingSpan,
        allow_index_refresh: bool,
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
    ) -> Result<usize, CaptureStop> {
        self.record_listed_job_at(scene, seen, done_ns, listing, span, allow_index_refresh, lookup, SystemTime::now())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_listed_job_at(
        &self,
        scene: &CaptureScene,
        seen: &[ShelfFile],
        done_ns: u64,
        listing: &[u8],
        span: ListingSpan,
        allow_index_refresh: bool,
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
        blob_cache_now: SystemTime,
    ) -> Result<usize, CaptureStop> {
        if !allow_index_refresh && !listing_is_fresh(listing) {
            return Err(CaptureStop::Aborted("outputs"));
        }
        let listed = list_artifacts_for(listing, &scene.shelf, scene.test_mode).map_err(CaptureStop::NotRecorded)?;
        let stamps = stamp_outputs(&listed)?;
        if !outputs_match_build(&listed, &stamps, seen, span) {
            return Err(CaptureStop::Aborted("outputs"));
        }
        let done = UNIX_EPOCH + Duration::from_nanos(done_ns);
        use super::portable_snap::timed;
        let (gathered, stored, tree) = std::thread::scope(|scope| {
            let tree = scope.spawn(|| scene.head_tree().map(str::to_owned)
                .ok_or_else(|| CaptureStop::NotRecorded("the tree id cannot be read".to_string())));
            let gather = scope.spawn(|| timed("gather inputs", || self.gather_for(scene, &listed, listing, lookup, Some(done))));
            let stored = timed("store artifacts", || self.store_artifacts(scene, &listed))?;
            timed("verify objects", || self.stored_intact(&listed, &stamps, &stored))?;
            Ok::<_, CaptureStop>((super::join_phase(gather, "gather")?, stored, super::join_phase(tree, "tree")?))
        })?;
        timed("recheck checkout", || self.still_same_fast(scene))?;
        if !outputs_still(&listed, &stamps) {
            return Err(CaptureStop::Aborted("outputs"));
        }
        self.publish_cast_with_tree(scene, tree, gathered, stored, blob_cache_now, span == ListingSpan::CAPTURED)
    }

    /// Each stored artifact's source still carries its post-listing stamp, and the
    /// stored object re-hashes to the key computed while storing it.
    pub(super) fn stored_intact(&self, listed: &[ListedArtifact], stamps: &[InodeStamp], stored: &Stored) -> Result<(), CaptureStop> {
        if !outputs_still(listed, stamps) || stored.artifacts.len() != listed.len() {
            return Err(CaptureStop::Aborted("outputs"));
        }
        if stored.artifacts.len() <= 1 {
            for artifact in &stored.artifacts {
                if self.check_bare(&artifact.key, Some(artifact.size)).is_err() {
                    return Err(CaptureStop::Aborted("outputs"));
                }
            }
            return Ok(());
        }
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(stored.artifacts.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    while !failed.load(std::sync::atomic::Ordering::Relaxed) {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= stored.artifacts.len() {
                            break;
                        }
                        let artifact = &stored.artifacts[i];
                        if self.check_bare(&artifact.key, Some(artifact.size)).is_err() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(CaptureStop::Aborted("outputs"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::cast::fixture::scene;
    #[cfg(unix)]
    use crate::testkit::EnvGuard;

    fn sample_job() -> CastJob {
        CastJob {
            portable: hash_of_bytes(b"p"), bound: hash_of_bytes(b"b"), root: "/d".into(),
            checkout_top: "/w".into(), tree_top: "/w".into(), yard: "/w/target".into(),
            shelf: "/w/target/debug".into(), profile: "dev".into(), subcommand: "build".into(),
            test_mode: false, head: "a".repeat(40), git_dir: "/w/.git".into(),
            pre_build_index_mtime_ns: Some(1_734_430_000_000_000_000), done_ns: 1_734_430_000_123_456_789,
            seen: vec![ShelfFile { rel: "app".into(), dev: 1, ino: 2, len: 3, mod_ns: 4, chg_ns: 5 }],
            dir: "/w".into(), captured_listing: None, dirty_record: false, dirty_started_ns: None,
            lister: JobLister {
                program: "/usr/bin/cargo".into(),
                args: vec!["build".into(), "--message-format=json-render-diagnostics".into()],
                base_env: vec![("PATH".into(), "/usr/bin".into())],
                env: vec![("__WHIZZLER_SESSION".into(), None), (LISTING_ONLY_ENV.into(), Some("1".into()))],
            },
        }
    }

    #[test]
    fn a_same_size_same_second_write_after_the_listing_is_never_recorded() {
        let dir = crate::testkit::scratch_dir("uplift");
        let app = dir.join("app");
        std::fs::write(&app, b"env=e1").unwrap();
        let built = std::fs::metadata(&app).unwrap().modified().unwrap();
        let snapshot = snapshot_shelf(&dir, false);
        let listed = vec![ListedArtifact { rel: "app".into(), path: app.clone(), executable: true }];
        let stamp = || stamp_outputs(&listed).ok().unwrap();
        let swap = |bytes: &[u8]| {
            std::fs::remove_file(&app).unwrap();
            std::fs::write(&app, bytes).unwrap();
            std::fs::File::options().write(true).open(&app).unwrap().set_modified(built).unwrap();
        };
        let pause = || std::thread::sleep(Duration::from_millis(if cfg!(windows) { 25 } else { 10 }));
        // The listing left the output alone: identical to the build's snapshot.
        let idle = ListingSpan { began_ns: ListingSpan::begin_ns(), ended_ns: ListingSpan::end_ns() };
        assert!(outputs_match_build(&listed, &stamp(), &snapshot, idle));
        // Cargo's re-uplift during the listing: same bytes and mtime, new inode, and a
        // change time inside the listing's run.
        pause();
        let began_ns = ListingSpan::begin_ns();
        swap(b"env=e1");
        pause();
        let span = ListingSpan { began_ns, ended_ns: ListingSpan::end_ns() };
        let fine = stamp()[0].ctime_ns % 1_000_000_000 != 0;
        assert_eq!(outputs_match_build(&listed, &stamp(), &snapshot, span), fine, "only a placeable change time is trusted");
        // Another build lands a same-size binary with the same mtime after the listing
        // exited, before the post-listing stamp: size and mtime match, identity does not.
        pause();
        swap(b"env=e2");
        assert!(!outputs_match_build(&listed, &stamp(), &snapshot, span));
        // An in-place rewrite keeps the inode but moves the change time.
        std::fs::write(&app, b"env=e3").unwrap();
        std::fs::File::options().write(true).open(&app).unwrap().set_modified(built).unwrap();
        assert!(!outputs_match_build(&listed, &stamp(), &snapshot, ListingSpan { began_ns: 0, ended_ns: 0 }));
        // A rebuild that moves the mtime fails even inside the window.
        std::fs::File::options().write(true).open(&app).unwrap().set_modified(built + Duration::from_secs(1)).unwrap();
        assert!(!outputs_match_build(&listed, &stamp(), &snapshot, ListingSpan { began_ns: 0, ended_ns: i128::MAX }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_listing_leaves_no_empty_directories_it_created() {
        let root = crate::testkit::scratch_dir("scaffold");
        let yard = root.join("target");
        let shelf = yard.join("debug");
        crate::testkit::sow_files(&shelf, &[("app", b"app")]);
        for kept in ["deps", "build"] {
            std::fs::create_dir(shelf.join(kept)).unwrap();
        }
        let scene = CaptureScene {
            portable: hash_of_bytes(b"p"),
            bound: hash_of_bytes(b"b"),
            needles: Vec::new(),
            checkout_top: root.clone(),
            tree_top: root.clone(),
            yard: yard.clone(),
            shelf: shelf.clone(),
            subcommand: "build".to_string(),
            test_mode: false,
            head: String::new(),
            head_tree: Default::default(),
        };
        // Untouched tree: a failed listing that created `incremental` and `examples`
        // removes only those (the empty one), never `deps` or `build`.
        let noted = note_scaffold(&scene);
        std::fs::create_dir_all(shelf.join("incremental")).unwrap();
        std::fs::create_dir_all(shelf.join("examples/kept")).unwrap();
        sweep_listing_scaffold(&noted);
        assert!(!shelf.join("incremental").exists());
        assert!(shelf.join("examples/kept").is_dir(), "a non-empty directory is never removed");
        assert!(shelf.join("deps").is_dir() && shelf.join("build").is_dir(), "existing directories stay");
        std::fs::remove_dir_all(shelf.join("examples")).unwrap();
        // The target is removed while the listing runs, and the listing re-creates an
        // empty layout: all of it goes, so the next build is cold again.
        let noted = note_scaffold(&scene);
        std::fs::remove_dir_all(&yard).unwrap();
        for leaf in ["build", "examples", "incremental", "deps"] {
            std::fs::create_dir_all(shelf.join(leaf)).unwrap();
        }
        sweep_listing_scaffold(&noted);
        assert!(!yard.exists(), "the re-created empty target is removed");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The build exits without running the listing Cargo; if the user removes `target`
    /// before the detached job runs, the pre-flight check aborts BEFORE invoking Cargo,
    /// leaving nothing behind and recording nothing.
    #[cfg(unix)]
    #[test]
    fn a_target_removed_mid_job_stays_removed() {
        let mut guard = EnvGuard::lock();
        guard.put(crate::cast::ENV_REPLAY_TRACE, None);
        let s = scene("cast-midjob");
        let plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app midjob");
        let listing_file = s.scratch.join("listing.jsonl");
        std::fs::write(&listing_file, &listing).unwrap();
        let runs = s.scratch.join("listing-runs");
        let fake_cargo = s.scratch.join("fake-cargo");
        std::fs::write(&fake_cargo, format!("#!/bin/sh\necho run >> '{}'\ncat '{}'\n", runs.display(), listing_file.display())).unwrap();
        crate::fsguard::chmod_path(&fake_cargo, 0o755).unwrap();
        let lister = Lister { program: fake_cargo, args: vec![OsString::from("build")], base_env: Vec::new(), env: Vec::new(), cwd: s.repo.clone() };
        let job = s.depot.spawn_recorder_with(Path::new("/usr/bin/true"), &plan, &lister, SystemTime::now()).unwrap().expect("a job");
        assert!(!runs.exists(), "spawn_recorder_with must not block the build on Cargo");
        std::fs::remove_dir_all(plan.yard()).unwrap();
        assert_eq!(run_cast_recorder(job.as_os_str()), 0);
        assert!(!plan.yard().exists(), "the job created nothing in the removed target");
        assert!(!runs.exists(), "the job aborted before running Cargo on the removed target");
        assert!(s.depot.load_cast(&plan.portable).is_none());
        drop(guard);
    }

    #[test]
    fn a_listing_that_rebuilt_anything_is_not_fresh() {
        let fresh = b"{\"reason\":\"compiler-artifact\",\"fresh\":true}\n{\"reason\":\"build-finished\"}\n";
        assert!(listing_is_fresh(fresh));
        let stale = b"{\"reason\":\"compiler-artifact\",\"fresh\":true}\n{\"reason\":\"compiler-artifact\",\"fresh\":false}\n";
        assert!(!listing_is_fresh(stale));
    }

    #[test]
    fn listing_stderr_excerpt_prioritizes_errors_and_tails() {
        assert_eq!(listing_stderr_excerpt(b"\n  \n"), None);
        let warning_flood = format!(
            "{}\n[wz error] the whole-tree listing would compile `bat`; nothing is compiled during a listing\n",
            "warning: package.homepage is redundant with package.repository\n".repeat(10),
        );
        assert_eq!(
            listing_stderr_excerpt(warning_flood.as_bytes()),
            Some("[wz error] the whole-tree listing would compile `bat`; nothing is compiled during a listing".to_string())
        );
        assert!(listing_reports_compile(warning_flood.as_bytes()));
        assert!(!listing_reports_compile(b"warning: unrelated\n"));
        assert_eq!(
            listing_stderr_excerpt(b"warning: one\nerror: failed to read manifest\n"),
            Some("error: failed to read manifest".to_string())
        );
        assert_eq!(
            listing_stderr_excerpt(b"warning: one\nerror[E0425]: cannot find value\n"),
            Some("error[E0425]: cannot find value".to_string())
        );
        let warning_only = format!(
            "warning: dropped early line\n{}\nfirst tail line\nlast tail line\n",
            "warning: verbose preamble line\n".repeat(20),
        );
        let tail_excerpt = listing_stderr_excerpt(warning_only.as_bytes()).unwrap();
        assert!(tail_excerpt.chars().count() <= 240);
        assert!(tail_excerpt.ends_with("first tail line | last tail line"), "got {tail_excerpt}");
        assert!(!tail_excerpt.contains("dropped early line"), "got {tail_excerpt}");
        let long = format!("{}TAIL", "z".repeat(400));
        let excerpt = listing_stderr_excerpt(long.as_bytes()).unwrap();
        assert_eq!(excerpt.chars().count(), 240);
        assert!(excerpt.ends_with("TAIL"), "expected tail of single long line, got {excerpt}");
        let tail_bytes = read_tail_capped(std::io::Cursor::new(vec![b'a'; 100].into_iter().chain(b"END".iter().copied()).collect::<Vec<_>>()), 16);
        assert_eq!(tail_bytes.len(), 16);
        assert!(tail_bytes.ends_with(b"END"));
    }

    #[test]
    fn record_job_relaxes_freshness_only_when_allow_index_refresh_is_set() {
        let s = crate::cast::fixture::scene("cast-index-refresh-job");
        let plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF bat refreshed");
        let stale_listing = format!(
            "{}{{\"reason\":\"compiler-artifact\",\"fresh\":false,\"filenames\":[]}}\n",
            String::from_utf8_lossy(&listing)
        )
        .into_bytes();
        let seen = snapshot_shelf(plan.shelf(), false);
        let now_ns = ListingSpan::begin_ns();
        let span = ListingSpan { began_ns: now_ns, ended_ns: now_ns };
        let scene = plan.capture_scene();
        let done_ns = system_time_to_ns(SystemTime::now());
        assert!(matches!(
            s.depot.record_listed_job(&scene, &seen, done_ns, &stale_listing, span, false, &|_| None),
            Err(CaptureStop::Aborted("outputs"))
        ));

        assert_eq!(
            s.depot.record_listed_job(&scene, &seen, done_ns, &stale_listing, span, true, &|_| None).ok(),
            Some(1)
        );
        assert!(s.depot.load_cast(&plan.portable).is_some());

        // Even with `allow_index_refresh: true`, a dirty tree still aborts.
        std::fs::write(s.repo.join("src/main.rs"), b"fn main() { let _ = 1; }\n").unwrap();
        assert!(matches!(
            s.depot.record_listed_job(&scene, &seen, done_ns, &stale_listing, span, true, &|_| None),
            Err(CaptureStop::Aborted("tree"))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn record_listed_job_prepopulates_index_blob_cache() {
        let s = scene("cast-async-prepop");
        let plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF async prepop");
        let seen = snapshot_shelf(plan.shelf(), false);
        let now_ns = ListingSpan::begin_ns();
        let span = ListingSpan { began_ns: now_ns, ended_ns: now_ns };
        let capture = plan.capture_scene();
        let done_ns = system_time_to_ns(SystemTime::now());
        let later = SystemTime::now() + Duration::from_secs(10);
        let stat_dir = s.depot.base().join(crate::layout::AREA_WZ).join("git-index-stat");
        assert!(!stat_dir.exists());

        assert_eq!(
            s.depot.record_listed_job_at(&capture, &seen, done_ns, &listing, span, false, &|_| None, later).ok(),
            Some(1)
        );
        let has_blobs = std::fs::read_dir(&stat_dir)
            .expect("git-index-stat dir")
            .flatten()
            .any(|e| e.path().extension().is_some_and(|ext| ext == "blobs"));
        assert!(has_blobs, "async recorder must prepopulate .blobs sidecar after publishing cast");
    }

    #[test]
    fn spawn_recorder_retries_once_only_when_git_index_changed_and_tree_is_clean() {
        let s = crate::cast::fixture::scene("cast-index-retry");
        let mut plan = s.plan().expect("plans");
        plan.refresh_git_index();
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app v1");
        let listing_file = s.scratch.join("listing.jsonl");
        std::fs::write(&listing_file, &listing).unwrap();
        let count_file = s.scratch.join("count.txt");
        let seen_listing_env = s.scratch.join("listing-env.txt");
        let fake_cargo = s.scratch.join(if cfg!(windows) { "fake-cargo.cmd" } else { "fake-cargo.sh" });
        #[cfg(windows)]
        let script = format!(
            "@echo off\r\necho run>>\"{}\"\r\nif defined {} (\r\n  echo {}>>\"{}\"\r\n  echo [wz error] the whole-tree listing would compile `app`; nothing is compiled during a listing 1>&2\r\n  exit /b 101\r\n)\r\necho none>>\"{}\"\r\ntype \"{}\"\r\n",
            count_file.display(),
            LISTING_ONLY_ENV,
            LISTING_ONLY_ENV,
            seen_listing_env.display(),
            seen_listing_env.display(),
            listing_file.display(),
        );
        #[cfg(unix)]
        let script = format!(
            "#!/bin/sh\necho run >> '{}'\nif [ -n \"${{{}:-}}\" ]; then\n  echo set >> '{}'\n  echo '[wz error] the whole-tree listing would compile `app`; nothing is compiled during a listing' >&2\n  exit 101\nfi\necho none >> '{}'\ncat '{}'\n",
            count_file.display(),
            LISTING_ONLY_ENV,
            seen_listing_env.display(),
            seen_listing_env.display(),
            listing_file.display(),
        );
        std::fs::write(&fake_cargo, script).unwrap();
        #[cfg(unix)]
        crate::fsguard::chmod_path(&fake_cargo, 0o755).unwrap();
        let noop_recorder = if cfg!(windows) {
            let p = s.scratch.join("noop.cmd");
            std::fs::write(&p, "@echo off\r\nexit /b 0\r\n").unwrap();
            p
        } else {
            PathBuf::from("/usr/bin/true")
        };
        let lister = Lister {
            program: fake_cargo,
            args: vec![OsString::from("build")],
            base_env: vec![(OsString::from("PATH"), std::env::var_os("PATH").unwrap_or_default())],
            env: vec![(OsString::from(LISTING_ONLY_ENV), Some(OsString::from("1")))],
            cwd: s.repo.clone(),
        };

        // Case 1: `.git/index` mtime unchanged -> strict failure in worker, no retry.
        let job1 = s.depot.spawn_recorder_with(&noop_recorder, &plan, &lister, SystemTime::now()).unwrap().expect("job 1");
        assert!(!count_file.exists(), "listing must not run synchronously");
        assert_eq!(run_cast_recorder(job1.as_os_str()), 0);
        assert_eq!(std::fs::read_to_string(&count_file).unwrap().lines().count(), 1);
        assert!(s.depot.load_cast(&plan.portable).is_none());

        // Case 2: `.git/index` mtime changed, tree dirty -> worker aborts before running Cargo.
        let index = s.repo.join(".git/index");
        let old_mtime = std::fs::metadata(&index).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&index)
            .unwrap()
            .set_modified(old_mtime + Duration::from_secs(2))
            .unwrap();
        std::fs::write(s.repo.join("src/main.rs"), b"fn main() { let _dirty = true; }\n").unwrap();
        let job2 = s.depot.spawn_recorder_with(&noop_recorder, &plan, &lister, SystemTime::now()).unwrap().expect("job 2");
        assert_eq!(run_cast_recorder(job2.as_os_str()), 0);
        assert_eq!(std::fs::read_to_string(&count_file).unwrap().lines().count(), 1);
        assert!(s.depot.load_cast(&plan.portable).is_none());

        // Case 3: `.git/index` mtime changed, tree clean -> worker retries once without LISTING_ONLY and records.
        std::fs::write(s.repo.join("src/main.rs"), crate::cast::fixture::MAIN_RS).unwrap();
        let job3 = s.depot.spawn_recorder_with(&noop_recorder, &plan, &lister, SystemTime::now()).unwrap().expect("job 3");
        assert_eq!(run_cast_recorder(job3.as_os_str()), 0);
        assert_eq!(std::fs::read_to_string(&count_file).unwrap().lines().count(), 3);
        assert!(s.depot.load_cast(&plan.portable).is_some());
    }

    #[cfg(unix)]
    #[test]
    fn stored_objects_are_rehashed_and_sources_restamped() {
        let s = scene("cast-intact");
        let plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app e1");
        let scene = plan.capture_scene();
        let listed = list_artifacts_for(&listing, &scene.shelf, false).ok().unwrap();
        let stamps = stamp_outputs(&listed).ok().unwrap();
        let stored = s.depot.store_artifacts(&scene, &listed).ok().unwrap();
        assert!(s.depot.stored_intact(&listed, &stamps, &stored).is_ok());
        // The source was replaced after the stamp (same size and mtime).
        let app = plan.shelf().join("app");
        let mtime = std::fs::metadata(&app).unwrap().modified().unwrap();
        std::fs::remove_file(&app).unwrap();
        std::fs::write(&app, b"\x7fELF app e2").unwrap();
        std::fs::File::options().write(true).open(&app).unwrap().set_modified(mtime).unwrap();
        assert!(matches!(s.depot.stored_intact(&listed, &stamps, &stored), Err(CaptureStop::Aborted("outputs"))));
        // The stored object no longer hashes to its key.
        let stamps = stamp_outputs(&listed).ok().unwrap();
        let object = s.depot.bare_path(&stored.artifacts[0].key);
        crate::fsguard::chmod_path(&object, 0o644).unwrap();
        std::fs::write(&object, b"\x7fELF app zz").unwrap();
        assert!(matches!(s.depot.stored_intact(&listed, &stamps, &stored), Err(CaptureStop::Aborted("outputs"))));
    }

    #[test]
    fn recorder_job_codec_is_strict() {
        let job = sample_job();
        let text = job.encode();
        assert_eq!(CastJob::decode(text.as_bytes()), Some(job.clone()));
        for old_v in [2u64, 3, 4, 5] {
            let mut value: Value = serde_json::from_str(&text).unwrap();
            value["wz_cast_job"] = json!(old_v);
            assert_eq!(CastJob::decode(value.to_string().as_bytes()), None, "old version {old_v} must be rejected");
        }
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("test_mode");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("lister");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("git_dir");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("head");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value["done_ns"] = json!("1");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value["pre_build_index_mtime_ns"] = json!(-1);
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value["portable"] = json!("XYZ");
        assert_eq!(CastJob::decode(value.to_string().as_bytes()), None);
        assert_eq!(CastJob::decode(b"not json"), None);
    }

    #[cfg(unix)]
    #[test]
    fn recorder_job_validation() {
        use std::os::unix::fs::PermissionsExt;
        let (root, depot) = crate::testkit::scratch_depot("job-vet");
        let dock = depot.ready_dir(&[AREA_DOCK]).unwrap();
        let good = dock.join("castjob.1.json");
        std::fs::write(&good, b"{}").unwrap();
        std::fs::set_permissions(&good, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(vet_job(&good), Ok(root.clone()));
        std::fs::set_permissions(&good, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert_eq!(vet_job(&good), Err("readable by others"));
        assert_eq!(run_cast_recorder(good.as_os_str()), 1);
        assert!(good.exists(), "a refused job is neither read nor deleted");
        std::fs::set_permissions(&good, std::fs::Permissions::from_mode(0o600)).unwrap();
        let link = dock.join("castjob.2.json");
        std::os::unix::fs::symlink(&good, &link).unwrap();
        assert_eq!(vet_job(&link), Err("not a regular file"));
        let outside = root.parent().unwrap().join("castjob.json");
        std::fs::write(&outside, b"{}").unwrap();
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(vet_job(&outside), Err("not in this depot's dock"));
        let foreign = root.parent().unwrap().join("foreign/ed1/dock");
        std::fs::create_dir_all(&foreign).unwrap();
        std::fs::write(foreign.join("j.json"), b"{}").unwrap();
        assert_eq!(vet_job(&foreign.join("j.json")), Err("not in this depot's dock"));
        // Accepted but malformed: exit 1 and the job is deleted.
        assert_eq!(run_cast_recorder(good.as_os_str()), 1);
        assert!(!good.exists());
    }

    /// The recorder child gets the Cargo environment minus the five role markers and
    /// null stdio; then the job records in-process like `__record-replay` would.
    #[cfg(unix)]
    #[test]
    fn recorder_spawn_strips_markers_and_records() {
        let mut guard = EnvGuard::lock();
        guard.put(crate::cast::ENV_REPLAY_TRACE, None);
        let mut s = scene("cast-spawn");
        let out = s.scratch.join("child-out");
        std::fs::create_dir_all(&out).unwrap();
        for marker in STRIPPED_MARKERS {
            s.env.push((OsString::from(marker), OsString::from("1")));
        }
        s.env.push((OsString::from("WZ_TEST_OUT"), out.clone().into_os_string()));
        let plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF async app");
        let listing_file = s.scratch.join("listing.jsonl");
        std::fs::write(&listing_file, &listing).unwrap();
        let fake_cargo = s.scratch.join("fake-cargo");
        let listing_env = s.scratch.join("listing-env.txt");
        std::fs::write(&fake_cargo, format!("#!/bin/sh\nenv > '{}'\ncat '{}'\n", listing_env.display(), listing_file.display())).unwrap();
        crate::fsguard::chmod_path(&fake_cargo, 0o755).unwrap();
        let probe = s.scratch.join("probe");
        let script = "#!/bin/sh\nenv > \"$WZ_TEST_OUT/env.txt\"\nexec 3> \"$WZ_TEST_OUT/stdio.txt\"\nfor n in 0 1 2; do if [ -c /dev/fd/$n ] && ! [ -t $n ]; then echo null >&3; else echo other >&3; fi; done\necho \"$1 $2\" > \"$WZ_TEST_OUT/args.txt\"\ntouch \"$WZ_TEST_OUT/done\"\n";
        std::fs::write(&probe, script).unwrap();
        crate::fsguard::chmod_path(&probe, 0o755).unwrap();
        let lister = Lister {
            program: fake_cargo.clone(),
            args: vec![OsString::from("build")],
            base_env: vec![
                (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
                (OsString::from("__WHIZZLER_WRAPPER"), OsString::from("1")),
                (OsString::from("CARGO_INCREMENTAL"), OsString::from("0")),
                (OsString::from("__WHIZZLER_SESSION"), OsString::from("s")),
            ],
            env: vec![(OsString::from("__WHIZZLER_SESSION"), Some(OsString::from("s")))],
            cwd: s.repo.clone(),
        };
        let job = s.depot.spawn_recorder_with(&probe, &plan, &lister, SystemTime::now()).expect("spawned").expect("a job");
        assert!(!listing_env.exists(), "listing must run in the detached recorder, not during spawn");
        let deadline = Instant::now() + Duration::from_secs(20);
        while !out.join("done").exists() {
            assert!(Instant::now() < deadline, "the probe child never finished");
            std::thread::sleep(Duration::from_millis(20));
        }
        let env = std::fs::read_to_string(out.join("env.txt")).unwrap();
        for marker in STRIPPED_MARKERS {
            assert!(!env.lines().any(|l| l.starts_with(&format!("{marker}="))), "{marker} leaked");
        }
        assert!(env.lines().any(|l| l == "MY_VAR=1"));
        assert_eq!(std::fs::read_to_string(out.join("stdio.txt")).unwrap(), "null\nnull\nnull\n");
        assert_eq!(std::fs::read_to_string(out.join("args.txt")).unwrap(), format!("{RECORDER_MODE} {}\n", job.display()));
        assert_eq!(vet_job(&job), Ok(s.depot.real_root()));
        let decoded = CastJob::decode(&std::fs::read(&job).unwrap()).unwrap();
        assert_eq!(Path::new(&decoded.dir), s.repo.as_path());
        assert_eq!(Path::new(&decoded.lister.program), fake_cargo.as_path());
        assert!(decoded.seen.iter().any(|f| f.rel == "app"));

        assert_eq!(run_cast_recorder(job.as_os_str()), 0);
        assert!(!job.exists(), "the job is deleted once accepted");
        // The listing child (run inside `__record-replay`) gets exactly the build's Cargo
        // environment (markers included), minus the session; the recorder process itself
        // never carries the markers.
        let listed = std::fs::read_to_string(&listing_env).unwrap();
        for line in ["__WHIZZLER_WRAPPER=1", "CARGO_INCREMENTAL=0", "PATH=/usr/bin:/bin"] {
            assert!(listed.lines().any(|l| l == line), "{line} missing from the listing env: {listed}");
        }
        assert!(!listed.lines().any(|l| l.starts_with("__WHIZZLER_SESSION=") || l == "MY_VAR=1"), "{listed}");
        let found = s.depot.load_cast(&plan.portable).expect("recorded by the job");
        assert_eq!(found.record.artifacts.len(), 1);

        // Outputs changed after the build: the job aborts and records nothing.
        let _ = std::fs::remove_file(plan.shelf().join(".wz-cast-head"));
        std::fs::remove_file(crate::layout::sharded_path(&s.depot.base(), crate::layout::AREA_CASTS, &plan.portable)).unwrap();
        let replan = s.plan().expect("plans");
        let job = s.depot.spawn_recorder_with(Path::new("/usr/bin/true"), &replan, &lister, SystemTime::now()).unwrap().expect("a job");
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(plan.shelf().join("app"), b"\x7fELF rebuilt app, longer").unwrap();
        assert_eq!(run_cast_recorder(job.as_os_str()), 0);
        assert!(s.depot.load_cast(&plan.portable).is_none());
        drop(guard);
    }

    #[test]
    fn snapshot_shelf_test_mode_captures_deps_and_build_out_and_skips_symlinks() {
        let dir = crate::testkit::scratch_dir("snap-test-dirs");
        let shelf = dir.join("debug");
        crate::testkit::sow_files(
            &shelf,
            &[
                ("app", b"bin"),
                ("examples/demo", b"ex"),
                ("deps/app-1111", b"deps harness"),
                ("deps/.hidden", b"skip"),
                ("build/app/48584d8f8555a092/out/app-48584d8f8555a092", b"out harness"),
                ("build/app/48584d8f8555a092/out/sub/nested", b"skip nested"),
                ("build/app-legacy/out/ignored", b"skip 3-level build script"),
            ],
        );
        #[cfg(unix)]
        {
            let outside = dir.join("outside");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("secret"), b"no").unwrap();
            std::os::unix::fs::symlink(&outside, shelf.join("build/evil")).unwrap();
            std::os::unix::fs::symlink(outside.join("secret"), shelf.join("deps/linked")).unwrap();
        }

        // Build mode: only `<shelf>` and `examples/`.
        let build_rels: Vec<String> = snapshot_shelf(&shelf, false).into_iter().map(|f| f.rel).collect();
        assert_eq!(build_rels, ["app", "examples/demo"]);

        // Test mode: adds `deps/` and `build/<pkg>/<hash>/out/`, skipping hidden/nested/symlinks.
        let test_rels: Vec<String> = snapshot_shelf(&shelf, true).into_iter().map(|f| f.rel).collect();
        assert_eq!(
            test_rels,
            [
                "app",
                "build/app/48584d8f8555a092/out/app-48584d8f8555a092",
                "deps/app-1111",
                "examples/demo",
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn recorder_job_records_test_no_run_harnesses_and_aborts_on_modification() {
        let mut guard = EnvGuard::lock();
        guard.put(crate::cast::ENV_REPLAY_TRACE, None);
        let s = scene("cast-test-recorder");
        let test_words = vec![OsString::from("test"), OsString::from("--no-run")];
        let plan = s
            .depot
            .plan_cast(&crate::cast::CastRequest {
                cargo_words: &test_words,
                subcommand: "test",
                profile: "test",
                ..s.request(&s.env)
            })
            .expect("test --no-run plans");
        let shelf = plan.shelf();
        let deps_harness = "deps/app-1111";
        let out_harness = "build/app/48584d8f8555a092/out/app-48584d8f8555a092";
        let dep_info = format!(
            "{}: {}\n",
            shelf.join(out_harness).display(),
            s.repo.join("src/main.rs").display(),
        );
        crate::testkit::sow_files(
            shelf,
            &[
                (deps_harness, b"\x7fELF deps test"),
                (out_harness, b"\x7fELF out test"),
                ("build/app/48584d8f8555a092/out/app-48584d8f8555a092.d", dep_info.as_bytes()),
            ],
        );
        crate::fsguard::chmod_path(&shelf.join(deps_harness), 0o755).unwrap();
        crate::fsguard::chmod_path(&shelf.join(out_harness), 0o755).unwrap();
        let listing = [
            serde_json::json!({
                "reason": "compiler-artifact",
                "fresh": true,
                "filenames": [shelf.join(deps_harness).display().to_string()],
                "executable": shelf.join(deps_harness).display().to_string(),
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "fresh": true,
                "filenames": [shelf.join(out_harness).display().to_string()],
                "executable": shelf.join(out_harness).display().to_string(),
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        let listing_file = s.scratch.join("test-listing.jsonl");
        std::fs::write(&listing_file, &listing).unwrap();
        let fake_cargo = s.scratch.join("fake-cargo-test");
        std::fs::write(&fake_cargo, format!("#!/bin/sh\ncat '{}'\n", listing_file.display())).unwrap();
        crate::fsguard::chmod_path(&fake_cargo, 0o755).unwrap();
        let lister = Lister {
            program: fake_cargo,
            args: vec![OsString::from("test"), OsString::from("--no-run")],
            base_env: vec![(OsString::from("PATH"), OsString::from("/usr/bin:/bin"))],
            env: Vec::new(),
            cwd: s.repo.clone(),
        };

        // Untouched harnesses record under the portable key.
        let job = s
            .depot
            .spawn_recorder_with(Path::new("/usr/bin/true"), &plan, &lister, SystemTime::now())
            .unwrap()
            .expect("job");
        assert_eq!(run_cast_recorder(job.as_os_str()), 0);
        let found = s.depot.load_cast(&plan.portable).expect("recorded test cast");
        assert_eq!(found.record.artifacts.len(), 2);

        // Mutating the `build/*/*/out/` harness before the recorder runs aborts recording.
        let _ = std::fs::remove_file(shelf.join(".wz-cast-head"));
        std::fs::remove_file(crate::layout::sharded_path(&s.depot.base(), crate::layout::AREA_CASTS, &plan.portable)).unwrap();
        let replan = s
            .depot
            .plan_cast(&crate::cast::CastRequest {
                cargo_words: &test_words,
                subcommand: "test",
                profile: "test",
                ..s.request(&s.env)
            })
            .expect("replans");
        let job2 = s
            .depot
            .spawn_recorder_with(Path::new("/usr/bin/true"), &replan, &lister, SystemTime::now())
            .unwrap()
            .expect("job2");
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(shelf.join(out_harness), b"\x7fELF tampered out test binary").unwrap();
        assert_eq!(run_cast_recorder(job2.as_os_str()), 0);
        assert!(s.depot.load_cast(&replan.portable).is_none(), "modified harness must abort recording");
        drop(guard);
    }
}
