//! Finding whizzlerd and starting a pool worker (§3.1, §3.3.1).

use std::{
    ffi::OsString,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};
#[cfg(windows)]
use std::time::Instant;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::toolfacts::plugin_file::{BACKEND_DIR, driver_tag_of, v2_dylib_leaf};
use crate::toolfacts::run::exe_leaf;

/// How long a fresh worker may take to say `READY` (or, on Windows, to accept).
/// Windows Defender cold-scans newly deployed `whizzlerd-v2.exe` + `rustc_driver.dll`
/// binaries on first launch, so allow extra startup headroom on Windows.
#[cfg(windows)]
pub const READY_WAIT: Duration = Duration::from_secs(30);
/// How long a fresh worker may take to say `READY`.
#[cfg(not(windows))]
pub const READY_WAIT: Duration = Duration::from_secs(10);
/// Pool workers exit after this many idle seconds.
pub const IDLE_SECS: u32 = 300;
/// Surplus cold-burst workers beyond the warm reserve exit faster when idle.
pub const SURPLUS_IDLE_SECS: u32 = 30;
/// The fd sweep never looks past this descriptor, whatever the limit says.
pub const FD_SWEEP_CEILING_COUNT: i64 = 4096;

/// Win32 `CREATE_NEW_PROCESS_GROUP`: a detached worker gets its own process group.
#[cfg(windows)]
const WORKER_OWN_GROUP_FLAG: u32 = 0x0000_0200;
/// Win32 `CREATE_NO_WINDOW`: and no console window.
#[cfg(windows)]
const WORKER_NO_CONSOLE_FLAG: u32 = 0x0800_0000;
/// Win32 `CREATE_BREAKAWAY_FROM_JOB`: detach from a parent Job Object (e.g. kill-on-close
/// task runners) when permitted; returns `ERROR_ACCESS_DENIED` (5) if the job forbids breakaway.
#[cfg(windows)]
const WORKER_BREAKAWAY_JOB_FLAG: u32 = 0x0100_0000;
/// Win32 `ERROR_ACCESS_DENIED`.
#[cfg(windows)]
const WIN_ERROR_ACCESS_DENIED: i32 = 5;

/// whizzlerd: `WHIZZLER_POOL_EXE`, next to the running whizzler, then `$WHIZZLER_HOME/bin`
/// (`whizzlerd-v2`).
pub fn seek_whizzlerd(explicit: Option<&Path>, self_exe: &Path, home: &Path) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }
    let leaf = exe_leaf("whizzlerd-v2");
    let beside = self_exe.parent().map(|dir| dir.join(&leaf));
    beside.into_iter().chain([home.join("bin").join(&leaf)]).find(|p| p.is_file())
}

/// Like [`seek_whizzlerd`], preferring a per-slot `<plugin_dir>/whizzlerd-v2[.exe]`
/// (for example `backend/<toolchain-tag>/whizzlerd-v2`) when present before falling
/// back to `<self_exe_dir>/whizzlerd-v2` and `$WHIZZLER_HOME/bin/whizzlerd-v2`.
pub fn seek_whizzlerd_for_plugin(
    explicit: Option<&Path>,
    self_exe: &Path,
    home: &Path,
    plugin: &Path,
) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }
    let leaf = exe_leaf("whizzlerd-v2");
    if let Some(dir) = plugin.parent() {
        let per_slot = dir.join(&leaf);
        if per_slot.is_file() {
            return Some(per_slot);
        }
    }
    seek_whizzlerd(None, self_exe, home)
}

/// The plugin a whizzlerd loads:
/// - If `whizzlerd` lives inside a named slot `backend/<tc>/whizzlerd-v2`, returns
///   the adapter beside it (`backend/<tc>/<leaf>`).
/// - If `whizzlerd` links against a specific `rustc_driver-<hash>`, inspects
///   `../backend/<leaf>` and every `../backend/<tc>/<leaf>` slot to return the
///   matching adapter slot.
/// - Otherwise falls back to `../backend/<leaf>`, then beside `whizzlerd`, then
///   the first `../backend/<tc>/<leaf>` slot.
pub fn plugin_loaded_by(whizzlerd: &Path) -> Option<PathBuf> {
    let dir = whizzlerd.parent()?;
    let leaf = v2_dylib_leaf();

    // Per-slot daemon inside `backend/<tc>/whizzlerd-v2`: its adapter sits right beside it.
    if dir.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some(BACKEND_DIR) {
        let beside = dir.join(leaf);
        if beside.is_file() {
            return Some(beside);
        }
    }

    let backend_dir = dir.parent().map(|up| up.join(BACKEND_DIR));
    let backend_default = backend_dir.as_ref().map(|b| b.join(leaf)).filter(|p| p.is_file());
    let beside = dir.join(leaf);
    let beside_opt = beside.is_file().then_some(beside);
    let named_slots: Vec<PathBuf> = backend_dir
        .as_deref()
        .and_then(|b| std::fs::read_dir(b).ok())
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path().join(leaf))
        .filter(|p| p.is_file())
        .collect();
    let mut named_slots = named_slots;
    named_slots.sort();

    if let Some(daemon_tag) = driver_tag_of(whizzlerd) {
        for candidate in backend_default.iter().chain(named_slots.iter()).chain(beside_opt.iter()) {
            if driver_tag_of(candidate).as_deref() == Some(daemon_tag.as_str()) {
                return Some(candidate.clone());
            }
        }
    }

    backend_default
        .or(beside_opt)
        .or_else(|| named_slots.into_iter().next())
}

/// Computes the worker [`super::berth::CrewIdentity::badge_mark`] for `(whizzlerd, plugin)`
/// using `toolchain::engine_id_of(plugin, home)`, which automatically incorporates the paired
/// `libwhizzler_core` BLAKE3 digest when present so pool workers auto-recycle whenever
/// `libwhizzler_core` changes.
pub fn crew_badge_for_loaded(
    whizzlerd: &Path,
    plugin: &Path,
    home: &Path,
    claimed_root: Option<&Path>,
    generic_cache: Option<&std::ffi::OsStr>,
    cache_dir: Option<&std::ffi::OsStr>,
) -> Option<String> {
    let engine_id = crate::toolchain::engine_id_of(plugin, home)?;
    let core_lib = std::env::var_os(names::CORE_LIB);
    Some(
        super::berth::CrewIdentity {
            whizzlerd,
            plugin,
            engine_id: &engine_id,
            claimed_root,
            generic_cache,
            cache_dir,
            core_lib: core_lib.as_deref(),
        }
        .badge_mark(),
    )
}

/// The descriptors the child marks close-on-exec: 3 up to the limit, capped.
pub fn fd_sweep_end(open_max: i64) -> i64 {
    if open_max <= 3 { FD_SWEEP_CEILING_COUNT } else { open_max.min(FD_SWEEP_CEILING_COUNT) }
}

/// Returns `true` when `dir` looks like a rustc sysroot library directory (contains
/// `rustlib/` or a `librustc_driver*` shared library).
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn dir_looks_like_rustc_lib(dir: &Path) -> bool {
    if dir.join("rustlib").is_dir() {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|entry| entry.file_name().to_str().is_some_and(|name| name.starts_with("librustc_driver")))
}

/// Returns `true` when `tc_bin` appears to be a rustup proxy bin directory (`~/.cargo/bin`
/// or `$CARGO_HOME/bin`, or containing `rustup`) so we never prepend `~/.cargo/lib`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn looks_like_cargo_bin(tc_bin: &Path, env: &ConductorEnv) -> bool {
    if let Some(cargo_home) = env.present_value(names::CARGO_HOME)
        && Path::new(cargo_home).join("bin") == tc_bin
    {
        return true;
    }
    if tc_bin.file_name().and_then(|n| n.to_str()) == Some("bin")
        && tc_bin.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some(".cargo")
    {
        return true;
    }
    tc_bin.join(exe_leaf("rustup")).is_file()
}

/// Picks the toolchain library directory for `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`:
/// prefers explicit `sysroot_lib`, then `<tc_bin>/../lib` when it holds rustc libs,
/// then any matching entry from `env`'s dynamic-library path variables, and never
/// prepends a rustup proxy dir such as `~/.cargo/lib`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn resolve_toolchain_lib(
    env: &ConductorEnv,
    toolchain_bin: Option<&Path>,
    sysroot_lib: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(lib) = sysroot_lib {
        return Some(lib.to_path_buf());
    }
    let candidate = toolchain_bin.and_then(Path::parent).map(|root| root.join("lib"));
    if let Some(lib) = &candidate
        && lib.is_dir()
        && dir_looks_like_rustc_lib(lib)
    {
        return Some(lib.clone());
    }
    let fallback_vars: &[&str] = if cfg!(target_os = "macos") {
        &["DYLD_FALLBACK_LIBRARY_PATH", "DYLD_LIBRARY_PATH"]
    } else {
        &["LD_LIBRARY_PATH"]
    };
    for fallback_var in fallback_vars {
        for (_, value) in env.pairs().into_iter().filter(|(k, _)| k.to_str() == Some(*fallback_var)) {
            for entry in std::env::split_paths(&value) {
                if dir_looks_like_rustc_lib(&entry) {
                    return Some(entry);
                }
            }
        }
    }
    match (candidate, toolchain_bin) {
        (Some(lib), Some(tc_bin)) if !lib.exists() && !looks_like_cargo_bin(tc_bin, env) => Some(lib),
        _ => None,
    }
}

/// The worker's process environment: only the baseline names, taken from `env`;
/// prepends the backend and toolchain library directories to `PATH` (Windows),
/// `LD_LIBRARY_PATH` (Linux), or `DYLD_LIBRARY_PATH` (macOS) when needed.
pub fn worker_birth_env(env: &ConductorEnv, home: &Path, toolchain_bin: Option<&Path>) -> Vec<(OsString, OsString)> {
    worker_birth_env_with_sysroot(env, home, toolchain_bin, None)
}

/// Like [`worker_birth_env`], accepting an explicit `<sysroot>/lib` directory so a
/// rustup proxy path (`~/.cargo/bin/rustc`) never causes `~/.cargo/lib` to be prepended.
pub fn worker_birth_env_with_sysroot(
    env: &ConductorEnv,
    home: &Path,
    toolchain_bin: Option<&Path>,
    sysroot_lib: Option<&Path>,
) -> Vec<(OsString, OsString)> {
    let mut out: Vec<(OsString, OsString)> = Vec::new();
    for (name, value) in env.pairs() {
        let Some(text) = name.to_str() else { continue };
        let kept = names::POOL_BASELINE_UNIX.iter().any(|b| crate::envplan::child::names_match(name.as_os_str(), std::ffi::OsStr::new(b)))
            || (cfg!(windows)
                && (names::POOL_BASELINE_WINDOWS.iter().any(|b| text.eq_ignore_ascii_case(b))
                    || text.to_ascii_lowercase().starts_with("programfiles")));
        if kept {
            out.push((name, value));
        }
    }
    if cfg!(windows) {
        let _ = sysroot_lib;
        let mut dirs = vec![home.join("backend")];
        dirs.extend(toolchain_bin.map(Path::to_path_buf));
        let rest = out.iter().find(|(k, _)| k.to_str().is_some_and(|k| k.eq_ignore_ascii_case("PATH"))).map(|(_, v)| v.clone());
        dirs.extend(rest.iter().flat_map(std::env::split_paths));
        if let Ok(joined) = std::env::join_paths(dirs) {
            out.retain(|(k, _)| !k.to_str().is_some_and(|k| k.eq_ignore_ascii_case("PATH")));
            out.push((OsString::from("PATH"), joined));
        }
    } else {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if sysroot_lib.is_some() || toolchain_bin.is_some() {
            let var = if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
            let mut dirs = vec![home.join("backend")];
            if let Some(tc_lib) = resolve_toolchain_lib(env, toolchain_bin, sysroot_lib) {
                dirs.push(tc_lib);
            }
            let rest = env.pairs().into_iter().find(|(k, _)| k.to_str() == Some(var)).map(|(_, v)| v);
            dirs.extend(rest.iter().flat_map(std::env::split_paths));
            if let Ok(joined) = std::env::join_paths(dirs) {
                out.retain(|(k, _)| k.to_str() != Some(var));
                out.push((OsString::from(var), joined));
            }
        }
    }
    out
}

/// A started worker.
pub struct Launched {
    pub pid: u32,
}

/// Maximum bytes read from a Windows daemon's startup diagnostic file on failure.
#[cfg(any(windows, test))]
const STARTUP_DIAG_READ_LIMIT: usize = 4096;
/// Maximum characters kept in a single-line startup diagnostic summary.
#[cfg(any(windows, test))]
const STARTUP_DIAG_SUMMARY_MAX_CHARS: usize = 512;

/// Extracts a concise startup error message from a daemon's captured startup output.
/// Prefers an explicit `ERROR <reason>` protocol line when present; otherwise joins
/// non-empty lines other than `READY` into a bounded single-line summary.
#[cfg(any(windows, test))]
fn format_startup_diagnostic(raw: &[u8]) -> Option<String> {
    let slice = &raw[..raw.len().min(STARTUP_DIAG_READ_LIMIT)];
    let text = String::from_utf8_lossy(slice);
    let mut lines = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "READY" {
            continue;
        }
        if let Some(reason) = trimmed.strip_prefix("ERROR ") {
            let reason = reason.trim();
            if !reason.is_empty() {
                return Some(truncate_diag(reason, STARTUP_DIAG_SUMMARY_MAX_CHARS));
            }
        }
        lines.push(trimmed);
    }
    if lines.is_empty() {
        return None;
    }
    Some(truncate_diag(&lines.join("; "), STARTUP_DIAG_SUMMARY_MAX_CHARS))
}

#[cfg(any(windows, test))]
fn truncate_diag(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

#[cfg(any(windows, test))]
fn format_early_exit_error(code: u32, diag: Option<&str>) -> String {
    match diag {
        Some(msg) => format!("whizzlerd exited with code {code} before listening: {msg}"),
        None if code >= 0x8000_0000 => {
            format!("whizzlerd exited with code {code} (0x{code:08x}) before listening")
        }
        None => format!("whizzlerd exited with code {code} before listening"),
    }
}

/// Stepped backoff for Windows readiness polling (`1 ms -> 2 ms -> 5 ms -> 10 ms`),
/// keeping detached `CreateProcessW` isolated from caller pipes.
#[cfg(any(windows, test))]
fn next_ready_poll_delay(current: Duration) -> Duration {
    if current <= Duration::from_millis(1) {
        Duration::from_millis(2)
    } else if current <= Duration::from_millis(2) {
        Duration::from_millis(5)
    } else {
        Duration::from_millis(10)
    }
}

/// Starts whizzlerd on `rendezvous` and waits for it to listen, using [`IDLE_SECS`].
pub fn launch_worker(whizzlerd: &Path, rendezvous: &Path, env: &[(OsString, OsString)]) -> Result<Launched, String> {
    launch_worker_with_idle(whizzlerd, rendezvous, env, IDLE_SECS)
}

/// Starts whizzlerd on `rendezvous` with an explicit idle timeout and waits for it to listen.
pub fn launch_worker_with_idle(
    whizzlerd: &Path,
    rendezvous: &Path,
    env: &[(OsString, OsString)],
    idle_secs: u32,
) -> Result<Launched, String> {
    let mut cmd = Command::new(whizzlerd);
    cmd.arg("--sock").arg(rendezvous).arg("--idle-secs").arg(idle_secs.to_string());
    cmd.env_clear().envs(env.iter().map(|(k, v)| (k, v)));
    cmd.stdin(Stdio::null()).stderr(Stdio::null());
    if let Some(dir) = rendezvous.parent() {
        cmd.current_dir(dir);
    }
    detach(&mut cmd);
    if cfg!(windows) {
        #[cfg(windows)]
        {
            let mut proc = win_spawn::spawn_detached_no_inherit(whizzlerd, rendezvous, env, idle_secs)?;
            let pid = proc.pid();
            let deadline = Instant::now() + READY_WAIT;
            let mut delay = Duration::from_millis(1);
            while Instant::now() < deadline {
                if super::wire::CrewLine::reach(rendezvous, Duration::from_millis(200)).is_ok() {
                    proc.discard_diag_log();
                    return Ok(Launched { pid });
                }
                if let Some(code) = proc.try_exit_code() {
                    let diag = proc.take_startup_diagnostic();
                    return Err(format_early_exit_error(code, diag.as_deref()));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(delay.min(remaining));
                delay = next_ready_poll_delay(delay);
            }
            proc.terminate();
            let diag = proc.take_startup_diagnostic();
            return Err(match diag {
                Some(msg) => format!("whizzlerd did not listen within {} s: {msg}", READY_WAIT.as_secs()),
                None => format!("whizzlerd did not listen within {} s", READY_WAIT.as_secs()),
            });
        }
    }
    cmd.stdout(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {} ({e})", whizzlerd.display()))?;
    let pid = child.id();
    let stdout = child.stdout.take().ok_or("whizzlerd has no stdout")?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        let _ = BufReader::new(stdout).take(64 * 1024).read_line(&mut first);
        let _ = tx.send(first);
    });
    match rx.recv_timeout(READY_WAIT).ok().as_deref().map(str::trim) {
        Some("READY") => Ok(Launched { pid }),
        Some(line) if line.starts_with("ERROR ") => {
            let _ = crate::toolfacts::run::wait_bounded(&mut child, Duration::from_secs(1));
            Err(line["ERROR ".len()..].to_string())
        }
        Some("") => {
            let status = crate::toolfacts::run::wait_bounded(&mut child, Duration::from_secs(1)).ok().flatten();
            Err(match status {
                Some(status) => format!("whizzlerd exited with {status} before saying READY"),
                None => "whizzlerd closed its output before saying READY".to_string(),
            })
        }
        Some(other) => {
            let _ = child.kill();
            Err(format!("whizzlerd printed {other:?} instead of READY"))
        }
        None => {
            let _ = child.kill();
            let _ = child.wait();
            Err(format!("whizzlerd did not say READY within {} s", READY_WAIT.as_secs()))
        }
    }
}

/// Collects currently open, inheritable file descriptors in `3..end` before `fork`,
/// avoiding a 4,093-syscall blind sweep in `pre_exec`. Returns `None` if `/dev/fd`
/// (macOS) or `/proc/self/fd` (Linux) is unavailable so `pre_exec` can fall back cleanly.
#[cfg(unix)]
fn collect_open_fds_to_seal(end: libc::c_int) -> Option<Vec<libc::c_int>> {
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
        if fd >= 3 && fd < end {
            // SAFETY: `fcntl(F_GETFD)` on any fd number is sound; closed fds return -1.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            if flags >= 0 && (flags & libc::FD_CLOEXEC) == 0 {
                fds.push(fd);
            }
        }
    }
    Some(fds)
}

/// Unix: a new session, and every inherited descriptor above 2 close-on-exec.
#[cfg(unix)]
pub(crate) fn detach(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    let open_max = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) } as i64;
    // The sweep end is capped at FD_SWEEP_CEILING_COUNT, far inside c_int.
    let end = libc::c_int::try_from(fd_sweep_end(open_max)).unwrap_or(libc::c_int::MAX);
    // Enumerate open inheritable fds BEFORE fork so `pre_exec` performs zero heap
    // allocations and zero `readdir` calls while avoiding 4,093 blind `fcntl` syscalls.
    let open_fds = collect_open_fds_to_seal(end);
    // SAFETY: only async-signal-safe calls (setsid, fcntl) run between fork and exec;
    // iterating the pre-allocated slice performs no allocations or locks.
    unsafe {
        cmd.pre_exec(move || {
            libc::setsid();
            match &open_fds {
                Some(fds) => {
                    for &fd in fds {
                        seal_from_exec(fd);
                    }
                }
                None => (3..end).for_each(seal_from_exec),
            }
            Ok(())
        });
    }
}

/// Marks `fd` close-on-exec when it is open and still inheritable. Async-signal-safe.
#[cfg(unix)]
fn seal_from_exec(fd: libc::c_int) {
    // SAFETY: fcntl on any descriptor number is sound; a closed one just fails.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        let inheritable = flags >= 0 && flags & libc::FD_CLOEXEC == 0;
        if inheritable {
            libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
    }
}

/// Windows: its own process group and no console window.
#[cfg(windows)]
pub(crate) fn detach(cmd: &mut Command) {
    std::os::windows::process::CommandExt::creation_flags(cmd, WORKER_OWN_GROUP_FLAG | WORKER_NO_CONSOLE_FLAG);
}

/// Spawns a detached helper meant to outlive the current process.
///
/// On Windows, tries `CREATE_BREAKAWAY_FROM_JOB` so the child escapes any parent Job Object
/// with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, and falls back to retrying without breakaway
/// when the host Job Object returns `ERROR_ACCESS_DENIED` (common in CI runners and VS Code
/// terminals) so callers like `hotedit::note_build_async` stay asynchronous instead of
/// stalling synchronously in the foreground.
pub(crate) fn spawn_detached_surviving_parent(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    spawn_detached_best_effort(cmd)
}

/// Spawns a detached helper, attempting `CREATE_BREAKAWAY_FROM_JOB` on Windows and falling
/// back without breakaway if the host Job Object returns `ERROR_ACCESS_DENIED`.
///
/// On Windows, temporarily clears `HANDLE_FLAG_INHERIT` on this process's standard handles
/// (`STD_INPUT_HANDLE`, `STD_OUTPUT_HANDLE`, `STD_ERROR_HANDLE`) across `cmd.spawn()` so
/// detached background helpers (`__prewarm-pool`, `__note-hotedit`, `__stage-base`,
/// `__auto-trim`, `__sweep-target`) never inherit a parent caller's or `rustc`'s stdout/stderr
/// pipes and block piped callers after the parent exits.
pub(crate) fn spawn_detached_best_effort(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    #[cfg(windows)]
    {
        let _std_guard = win_spawn::ScopedStdInherit::pause();
        std::os::windows::process::CommandExt::creation_flags(
            cmd,
            WORKER_OWN_GROUP_FLAG | WORKER_NO_CONSOLE_FLAG | WORKER_BREAKAWAY_JOB_FLAG,
        );
        match cmd.spawn() {
            Ok(child) => Ok(child),
            Err(err) if err.raw_os_error() == Some(WIN_ERROR_ACCESS_DENIED) => {
                detach(cmd);
                cmd.spawn()
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(not(windows))]
    {
        detach(cmd);
        cmd.spawn()
    }
}

#[cfg(windows)]
mod win_spawn {
    use std::ffi::{OsStr, OsString, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        WIN_ERROR_ACCESS_DENIED, WORKER_BREAKAWAY_JOB_FLAG, WORKER_NO_CONSOLE_FLAG, WORKER_OWN_GROUP_FLAG,
    };

    const CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
    const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x0008_0000;
    const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
    const PROC_THREAD_ATTRIBUTE_HANDLE_LIST: usize = 0x0002_0002;
    const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;
    const STD_HANDLES: [u32; 3] = [-10i32 as u32, -11i32 as u32, -12i32 as u32];
    const INVALID_HANDLE: isize = -1;
    const FILE_SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
    const WAIT_OBJECT_0: u32 = 0;

    static DIAG_SEQ: AtomicU64 = AtomicU64::new(0);
    static STD_INHERIT_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        reserved: *mut u16,
        desktop: *mut u16,
        title: *mut u16,
        x: u32,
        y: u32,
        x_size: u32,
        y_size: u32,
        x_count_chars: u32,
        y_count_chars: u32,
        fill_attribute: u32,
        flags: u32,
        show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        std_input: *mut c_void,
        std_output: *mut c_void,
        std_error: *mut c_void,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct StartupInfoExW {
        startup_info: StartupInfoW,
        attribute_list: *mut c_void,
    }

    #[repr(C)]
    struct ProcessInformation {
        process: *mut c_void,
        thread: *mut c_void,
        process_id: u32,
        thread_id: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateProcessW(
            application_name: *const u16,
            command_line: *mut u16,
            process_attrs: *mut c_void,
            thread_attrs: *mut c_void,
            inherit_handles: i32,
            creation_flags: u32,
            environment: *mut c_void,
            current_directory: *const u16,
            startup_info: *const StartupInfoW,
            process_info: *mut ProcessInformation,
        ) -> i32;
        fn InitializeProcThreadAttributeList(
            lp_attribute_list: *mut c_void,
            dw_attribute_count: u32,
            dw_flags: u32,
            lp_size: *mut usize,
        ) -> i32;
        fn UpdateProcThreadAttribute(
            lp_attribute_list: *mut c_void,
            dw_flags: u32,
            attribute: usize,
            lp_value: *const c_void,
            cb_size: usize,
            lp_previous_value: *mut c_void,
            lp_return_size: *mut usize,
        ) -> i32;
        fn DeleteProcThreadAttributeList(lp_attribute_list: *mut c_void);
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn GetHandleInformation(handle: *mut c_void, flags: *mut u32) -> i32;
        fn SetHandleInformation(handle: *mut c_void, mask: u32, flags: u32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
        fn TerminateProcess(handle: *mut c_void, code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    struct ProcThreadAttrList {
        // `usize` backing guarantees pointer alignment required by Win32 attribute lists.
        _buf: Vec<usize>,
        ptr: *mut c_void,
    }

    impl ProcThreadAttrList {
        fn new_single() -> Option<Self> {
            let mut byte_len: usize = 0;
            // SAFETY: passing null queries the required attribute-list byte count.
            unsafe {
                InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &raw mut byte_len);
            }
            if byte_len == 0 {
                return None;
            }
            let words = byte_len.div_ceil(std::mem::size_of::<usize>());
            let mut buf = vec![0usize; words];
            let ptr = buf.as_mut_ptr().cast::<c_void>();
            // SAFETY: `buf` is pointer-aligned with at least `byte_len` bytes.
            if unsafe { InitializeProcThreadAttributeList(ptr, 1, 0, &raw mut byte_len) } == 0 {
                return None;
            }
            Some(Self { _buf: buf, ptr })
        }

        fn as_mut_ptr(&mut self) -> *mut c_void {
            self.ptr
        }
    }

    impl Drop for ProcThreadAttrList {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was initialized by `InitializeProcThreadAttributeList`.
            unsafe {
                DeleteProcThreadAttributeList(self.ptr);
            }
        }
    }

    /// Temporarily clears `HANDLE_FLAG_INHERIT` on this process's standard handles
    /// around a detached `Command::spawn` and restores their original flags on drop.
    pub(super) struct ScopedStdInherit {
        _gate: std::sync::MutexGuard<'static, ()>,
        saved: [(*mut c_void, u32); 3],
        count: usize,
    }

    impl ScopedStdInherit {
        pub(super) fn pause() -> Self {
            let gate = STD_INHERIT_GATE.lock().unwrap_or_else(|e| e.into_inner());
            let mut handles = [std::ptr::null_mut(); 3];
            for (idx, which) in STD_HANDLES.into_iter().enumerate() {
                // SAFETY: `GetStdHandle` queries this process's standard handle slot.
                handles[idx] = unsafe { GetStdHandle(which) };
            }
            Self::pause_with_gate(gate, &handles)
        }

        #[cfg(test)]
        pub(super) fn pause_raw(handles: &[*mut c_void]) -> Self {
            let gate = STD_INHERIT_GATE.lock().unwrap_or_else(|e| e.into_inner());
            Self::pause_with_gate(gate, handles)
        }

        fn pause_with_gate(gate: std::sync::MutexGuard<'static, ()>, handles: &[*mut c_void]) -> Self {
            let mut saved = [(std::ptr::null_mut(), 0u32); 3];
            let mut count = 0;
            for &handle in handles {
                if count >= saved.len() || handle.is_null() || handle as isize == INVALID_HANDLE {
                    continue;
                }
                if saved[..count].iter().any(|&(h, _)| h == handle) {
                    continue;
                }
                // SAFETY: plain kernel32 calls on handles owned by this process.
                unsafe {
                    let mut flags = 0u32;
                    if GetHandleInformation(handle, &raw mut flags) != 0 && (flags & HANDLE_FLAG_INHERIT) != 0 {
                        SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
                        saved[count] = (handle, flags);
                        count += 1;
                    }
                }
            }
            Self { _gate: gate, saved, count }
        }
    }

    impl Drop for ScopedStdInherit {
        fn drop(&mut self) {
            for &(handle, flags) in &self.saved[..self.count] {
                // SAFETY: handle and flags were captured from `GetHandleInformation` above.
                unsafe {
                    SetHandleInformation(handle, HANDLE_FLAG_INHERIT, flags & HANDLE_FLAG_INHERIT);
                }
            }
        }
    }

    struct DiagStdio {
        path: PathBuf,
        _nul_in: std::fs::File,
        _err_out: std::fs::File,
        handles: [*mut c_void; 2],
    }

    fn diag_log_path(rendezvous: &Path) -> PathBuf {
        let seq = DIAG_SEQ.fetch_add(1, Ordering::Relaxed);
        let leaf = rendezvous
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "whizzlerd".to_string());
        let name = format!(".{leaf}.{}.{seq}.err", std::process::id());
        match rendezvous.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
            _ => std::env::temp_dir().join(name),
        }
    }

    fn open_diag_stdio(rendezvous: &Path) -> Option<DiagStdio> {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;

        let path = diag_log_path(rendezvous);
        let err_out = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .share_mode(FILE_SHARE_ALL)
            .open(&path)
            .ok()?;
        let nul_in = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_ALL)
            .open("NUL")
            .ok()?;
        let nul_raw = nul_in.as_raw_handle();
        let err_raw = err_out.as_raw_handle();
        // SAFETY: both handles are valid open file handles owned by `nul_in` and `err_out`.
        let ok_nul = unsafe { SetHandleInformation(nul_raw, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
        let ok_err = unsafe { SetHandleInformation(err_raw, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
        if ok_nul == 0 || ok_err == 0 {
            drop(err_out);
            let _ = std::fs::remove_file(&path);
            return None;
        }
        Some(DiagStdio {
            path,
            _nul_in: nul_in,
            _err_out: err_out,
            handles: [nul_raw, err_raw],
        })
    }

    fn read_bounded(path: &Path, limit: usize) -> Option<Vec<u8>> {
        use std::io::Read;
        use std::os::windows::fs::OpenOptionsExt;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_ALL)
            .open(path)
            .ok()?;
        let mut buf = Vec::new();
        file.take(limit as u64).read_to_end(&mut buf).ok()?;
        Some(buf)
    }

    /// Handle to a detached `whizzlerd` spawned so it never inherits Cargo's or a parent
    /// runner's stdout/stderr pipes (using `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` scoped only
    /// to `NUL` + a temporary startup log file, falling back to `bInheritHandles = FALSE`).
    pub(super) struct DetachedProc {
        handle: *mut c_void,
        pid: u32,
        diag_log: Option<PathBuf>,
    }

    impl DetachedProc {
        pub(super) fn pid(&self) -> u32 {
            self.pid
        }

        pub(super) fn try_exit_code(&self) -> Option<u32> {
            // SAFETY: `self.handle` is a live process handle owned by `Self`.
            if unsafe { WaitForSingleObject(self.handle, 0) } != WAIT_OBJECT_0 {
                return None;
            }
            let mut code = 0u32;
            unsafe { GetExitCodeProcess(self.handle, &mut code) };
            Some(code)
        }

        pub(super) fn terminate(&self) {
            // SAFETY: `self.handle` is a live process handle owned by `Self`.
            unsafe {
                TerminateProcess(self.handle, 1);
                WaitForSingleObject(self.handle, 200);
            }
        }

        pub(super) fn discard_diag_log(&mut self) {
            if let Some(path) = self.diag_log.take() {
                let _ = std::fs::remove_file(path);
            }
        }

        pub(super) fn take_startup_diagnostic(&mut self) -> Option<String> {
            let path = self.diag_log.take()?;
            let raw = read_bounded(&path, super::STARTUP_DIAG_READ_LIMIT);
            let _ = std::fs::remove_file(&path);
            raw.and_then(|bytes| super::format_startup_diagnostic(&bytes))
        }
    }

    impl Drop for DetachedProc {
        fn drop(&mut self) {
            self.discard_diag_log();
            // SAFETY: `self.handle` is closed exactly once on drop.
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }

    fn to_wide_nul(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn push_quoted_arg(out: &mut Vec<u16>, arg: &OsStr) {
        let wide: Vec<u16> = arg.encode_wide().collect();
        let needs_quotes = wide.is_empty() || wide.iter().any(|&c| c == b' ' as u16 || c == b'\t' as u16 || c == b'"' as u16);
        if !needs_quotes {
            out.extend_from_slice(&wide);
            return;
        }
        out.push(b'"' as u16);
        let mut backslashes = 0usize;
        for &c in &wide {
            if c == b'\\' as u16 {
                backslashes += 1;
            } else if c == b'"' as u16 {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push(b'\\' as u16);
                }
                out.push(b'"' as u16);
                backslashes = 0;
            } else {
                for _ in 0..backslashes {
                    out.push(b'\\' as u16);
                }
                backslashes = 0;
                out.push(c);
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push(b'\\' as u16);
        }
        out.push(b'"' as u16);
    }

    fn build_env_block(env: &[(OsString, OsString)]) -> Vec<u16> {
        let mut pairs: Vec<(Vec<u16>, Vec<u16>)> = env
            .iter()
            .map(|(k, v)| (k.encode_wide().collect(), v.encode_wide().collect()))
            .collect();
        // Windows CreateProcessW requires Unicode environment blocks to be sorted
        // case-insensitively by variable name.
        pairs.sort_by(|a, b| {
            let ua = a.0.iter().map(|&c| if c < 128 { (c as u8).to_ascii_uppercase() as u16 } else { c });
            let ub = b.0.iter().map(|&c| if c < 128 { (c as u8).to_ascii_uppercase() as u16 } else { c });
            ua.cmp(ub)
        });
        let mut block = Vec::new();
        for (k, v) in pairs {
            if k.is_empty() || k.contains(&0) || v.contains(&0) {
                continue;
            }
            block.extend_from_slice(&k);
            block.push(b'=' as u16);
            block.extend_from_slice(&v);
            block.push(0);
        }
        if block.is_empty() {
            block.push(0);
        }
        block.push(0);
        block
    }

    pub(super) fn spawn_detached_command(
        exe: &Path,
        args: &[&OsStr],
        cwd: Option<&Path>,
        env: &[(OsString, OsString)],
        rendezvous: &Path,
    ) -> Result<DetachedProc, String> {
        let app = to_wide_nul(exe.as_os_str());
        let mut cmdline = Vec::new();
        for (idx, arg) in std::iter::once(exe.as_os_str()).chain(args.iter().copied()).enumerate() {
            if idx > 0 {
                cmdline.push(b' ' as u16);
            }
            push_quoted_arg(&mut cmdline, arg);
        }
        cmdline.push(0);

        let mut env_block = build_env_block(env);
        let cwd_wide = cwd.map(|d| to_wide_nul(d.as_os_str()));
        let cwd_ptr = cwd_wide.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
        let base_flags = WORKER_OWN_GROUP_FLAG | WORKER_NO_CONSOLE_FLAG | CREATE_UNICODE_ENVIRONMENT;

        if let Some(diag) = open_diag_stdio(rendezvous) {
            if let Some(mut attr_list) = ProcThreadAttrList::new_single() {
                // SAFETY: `diag.handles` stays alive and stationary until after `attr_list` drops.
                let ok_attr = unsafe {
                    UpdateProcThreadAttribute(
                        attr_list.as_mut_ptr(),
                        0,
                        PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                        diag.handles.as_ptr().cast::<c_void>(),
                        std::mem::size_of_val(&diag.handles),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                if ok_attr != 0 {
                    // SAFETY: plain-old-data Win32 structs, zero-initialized with `cb` set.
                    let mut si_ex: StartupInfoExW = unsafe { std::mem::zeroed() };
                    si_ex.startup_info.cb = std::mem::size_of::<StartupInfoExW>() as u32;
                    si_ex.startup_info.flags = STARTF_USESTDHANDLES;
                    si_ex.startup_info.std_input = diag.handles[0];
                    si_ex.startup_info.std_output = diag.handles[1];
                    si_ex.startup_info.std_error = diag.handles[1];
                    si_ex.attribute_list = attr_list.as_mut_ptr();

                    let flags_ex = base_flags | EXTENDED_STARTUPINFO_PRESENT;
                    let mut pi: ProcessInformation = unsafe { std::mem::zeroed() };
                    let mut cmd_buf = cmdline.clone();
                    // SAFETY: `bInheritHandles = TRUE` is strictly scoped by
                    // `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` to `[nul_in, err_out]`.
                    let mut ok = unsafe {
                        CreateProcessW(
                            app.as_ptr(),
                            cmd_buf.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            1,
                            flags_ex | WORKER_BREAKAWAY_JOB_FLAG,
                            env_block.as_mut_ptr().cast(),
                            cwd_ptr,
                            (&raw const si_ex).cast::<StartupInfoW>(),
                            &raw mut pi,
                        )
                    };
                    if ok == 0 && std::io::Error::last_os_error().raw_os_error() == Some(WIN_ERROR_ACCESS_DENIED) {
                        pi = unsafe { std::mem::zeroed() };
                        cmd_buf = cmdline.clone();
                        ok = unsafe {
                            CreateProcessW(
                                app.as_ptr(),
                                cmd_buf.as_mut_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                1,
                                flags_ex,
                                env_block.as_mut_ptr().cast(),
                                cwd_ptr,
                                (&raw const si_ex).cast::<StartupInfoW>(),
                                &raw mut pi,
                            )
                        };
                    }
                    // Destroy attribute list BEFORE `diag` (which owns `diag.handles`) is dropped.
                    drop(attr_list);
                    let diag_path = diag.path.clone();
                    drop(diag);
                    if ok == 0 {
                        let err = std::io::Error::last_os_error();
                        let _ = std::fs::remove_file(&diag_path);
                        return Err(format!("cannot start {} ({err})", exe.display()));
                    }
                    // SAFETY: thread handle is not needed and closed immediately.
                    unsafe {
                        CloseHandle(pi.thread);
                    }
                    return Ok(DetachedProc {
                        handle: pi.process,
                        pid: pi.process_id,
                        diag_log: Some(diag_path),
                    });
                }
            }
            let path = diag.path.clone();
            drop(diag);
            let _ = std::fs::remove_file(path);
        }

        // Fallback: no diagnostic log file, spawn with `bInheritHandles = FALSE`.
        // SAFETY: plain-old-data Win32 structs, zero-initialised with `cb` set.
        let mut si: StartupInfoW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<StartupInfoW>() as u32;
        let mut pi: ProcessInformation = unsafe { std::mem::zeroed() };
        let mut try_create = |flags: u32, pi: &mut ProcessInformation| -> i32 {
            let mut cmd_buf = cmdline.clone();
            // SAFETY: null-terminated UTF-16 buffers, valid Win32 structs, `bInheritHandles = FALSE`.
            unsafe {
                CreateProcessW(
                    app.as_ptr(),
                    cmd_buf.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0, // bInheritHandles = FALSE
                    flags,
                    env_block.as_mut_ptr().cast(),
                    cwd_ptr,
                    &raw const si,
                    pi,
                )
            }
        };
        let mut ok = try_create(base_flags | WORKER_BREAKAWAY_JOB_FLAG, &mut pi);
        if ok == 0 && std::io::Error::last_os_error().raw_os_error() == Some(WIN_ERROR_ACCESS_DENIED) {
            pi = unsafe { std::mem::zeroed() };
            ok = try_create(base_flags, &mut pi);
        }
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("cannot start {} ({err})", exe.display()));
        }
        // SAFETY: thread handle is not needed and closed immediately.
        unsafe {
            CloseHandle(pi.thread);
        }
        Ok(DetachedProc { handle: pi.process, pid: pi.process_id, diag_log: None })
    }

    pub(super) fn spawn_detached_no_inherit(
        whizzlerd: &Path,
        rendezvous: &Path,
        env: &[(OsString, OsString)],
        idle_secs: u32,
    ) -> Result<DetachedProc, String> {
        let idle = idle_secs.to_string();
        let args = [
            OsStr::new("--sock"),
            rendezvous.as_os_str(),
            OsStr::new("--idle-secs"),
            OsStr::new(&idle),
        ];
        spawn_detached_command(whizzlerd, &args, rendezvous.parent(), env, rendezvous)
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn detach(_cmd: &mut Command) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_fd_sweep_is_capped() {
        // A container's huge limit is capped; an unknown (negative) or tiny one uses the cap.
        let cases = [(256, 256), (1 << 20, FD_SWEEP_CEILING_COUNT), (-1, FD_SWEEP_CEILING_COUNT), (3, FD_SWEEP_CEILING_COUNT)];
        for (open_max, end) in cases {
            assert_eq!(fd_sweep_end(open_max), end, "{open_max}");
        }
    }

    #[test]
    fn launch_environment_keeps_only_the_baseline() {
        let env = ConductorEnv::from_text_pairs(&[
            ("PATH", "/bin"),
            ("HOME", "/h"),
            ("WHIZZLER_HOME", "/wh"),
            ("WHIZZLER_STORE", "/d"),
            ("WHIZZLER_TIME", "1"),
            ("WHIZZLER_TIMINGS_LOG", "/t.tsv"),
            ("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4"),
            ("RUSTC_WRAPPER", "/w"),
            ("__WHIZZLER_SESSION", "/s"),
            ("CARGO_PKG_NAME", "x"),
        ]);
        let kept: Vec<String> = worker_birth_env(&env, Path::new("/wh"), None).into_iter().map(|(k, _)| k.into_string().unwrap()).collect();
        if cfg!(unix) {
            assert_eq!(kept, ["PATH", "HOME", "WHIZZLER_HOME", "WHIZZLER_STORE"]);
        }
        for diag in ["WHIZZLER_TIME", "WHIZZLER_TIMINGS_LOG", "CARGO_MAKEFLAGS", "RUSTC_WRAPPER", "__WHIZZLER_SESSION"] {
            assert!(!kept.iter().any(|k| k == diag), "{diag} is sent per request, never baked in");
        }
        let with_tc = worker_birth_env(&env, Path::new("/wh"), Some(Path::new("/tc/bin")));
        if cfg!(target_os = "linux") {
            let ld = with_tc.iter().find(|(k, _)| k == "LD_LIBRARY_PATH").map(|(_, v)| v.clone()).expect("LD_LIBRARY_PATH set on Linux");
            let dirs: Vec<PathBuf> = std::env::split_paths(&ld).collect();
            assert_eq!(dirs[0], PathBuf::from("/wh/backend"));
            assert_eq!(dirs[1], PathBuf::from("/tc/lib"));
        } else if cfg!(target_os = "macos") {
            let dyld = with_tc.iter().find(|(k, _)| k == "DYLD_LIBRARY_PATH").map(|(_, v)| v.clone()).expect("DYLD_LIBRARY_PATH set on macOS");
            let dirs: Vec<PathBuf> = std::env::split_paths(&dyld).collect();
            assert_eq!(dirs[0], PathBuf::from("/wh/backend"));
            assert_eq!(dirs[1], PathBuf::from("/tc/lib"));
        } else if cfg!(windows) {
            let path = with_tc.iter().find(|(k, _)| k.to_str().is_some_and(|s| s.eq_ignore_ascii_case("PATH"))).map(|(_, v)| v.clone()).expect("PATH set on Windows");
            let dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
            assert_eq!(dirs[0], PathBuf::from("/wh/backend"));
            assert_eq!(dirs[1], PathBuf::from("/tc/bin"));
        }
    }

    #[test]
    fn launch_finds_whizzlerd_and_its_plugin() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let dir = crate::chores::burrow::scratch_den_in(&base, "pool-seek");
        let daemon_rel = format!("home/bin/{}", exe_leaf("whizzlerd-v2"));
        crate::chores::burrow::plant_files(&dir, &[(daemon_rel.as_str(), b"")]);
        std::fs::create_dir(dir.join("home/backend")).unwrap();
        let daemon = dir.join(&daemon_rel);
        let me = dir.join("elsewhere/whizzler");
        assert_eq!(seek_whizzlerd(None, &me, &dir.join("home")), Some(daemon.clone()));
        assert_eq!(seek_whizzlerd(Some(&dir.join("missing")), &me, &dir.join("home")), None, "an explicit path is never second-guessed");
        assert_eq!(plugin_loaded_by(&daemon), None);
        std::fs::write(dir.join("home/bin").join(v2_dylib_leaf()), "").unwrap();
        assert_eq!(plugin_loaded_by(&daemon), Some(dir.join("home/bin").join(v2_dylib_leaf())));
        std::fs::write(dir.join("home/backend").join(v2_dylib_leaf()), "").unwrap();
        assert_eq!(plugin_loaded_by(&daemon), Some(dir.join("home/backend").join(v2_dylib_leaf())), "../backend wins");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ready_poll_delay_steps_up_to_ten_ms() {
        let d0 = Duration::from_millis(1);
        let d1 = next_ready_poll_delay(d0);
        let d2 = next_ready_poll_delay(d1);
        let d3 = next_ready_poll_delay(d2);
        let d4 = next_ready_poll_delay(d3);
        assert_eq!([d0, d1, d2, d3, d4].map(|d| d.as_millis()), [1, 2, 5, 10, 10]);
        if cfg!(windows) {
            assert!(READY_WAIT >= Duration::from_secs(30));
        } else {
            assert_eq!(READY_WAIT, Duration::from_secs(10));
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn launch_env_prefers_sysroot_lib_over_rustup_proxy_dir() {
        let base = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "pool-sysroot-lib");
        let proxy_bin = base.join(".cargo/bin");
        let proxy_lib = base.join(".cargo/lib");
        let sysroot_lib = base.join("rustup/toolchains/nightly/lib");
        std::fs::create_dir_all(&proxy_bin).unwrap();
        std::fs::create_dir_all(&proxy_lib).unwrap();
        std::fs::create_dir_all(sysroot_lib.join("rustlib")).unwrap();
        std::fs::write(proxy_bin.join("rustc"), b"").unwrap();
        std::fs::write(proxy_lib.join("unrelated.txt"), b"").unwrap();

        let var = if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
        let fallback_var = if cfg!(target_os = "macos") { "DYLD_FALLBACK_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
        let read_dirs = |pairs: &[(OsString, OsString)]| -> Vec<PathBuf> {
            pairs
                .iter()
                .find(|(k, _)| k == var)
                .map(|(_, v)| std::env::split_paths(v).collect())
                .unwrap_or_default()
        };

        // 1. Explicit sysroot_lib wins over ~/.cargo/bin proxy parent/lib.
        let bare_env = ConductorEnv::from_text_pairs(&[("PATH", "/bin"), ("HOME", "/h")]);
        let explicit = worker_birth_env_with_sysroot(&bare_env, Path::new("/wh"), Some(&proxy_bin), Some(&sysroot_lib));
        let dirs = read_dirs(&explicit);
        assert_eq!(dirs[0], PathBuf::from("/wh/backend"));
        assert_eq!(dirs[1], sysroot_lib);
        assert!(!dirs.contains(&proxy_lib), "must never prepend ~/.cargo/lib: {dirs:?}");

        // 2. Without explicit sysroot_lib, falls back to DYLD_FALLBACK_LIBRARY_PATH / LD_LIBRARY_PATH.
        let mut with_fallback = bare_env.clone();
        with_fallback.set(fallback_var, std::env::join_paths([PathBuf::from("/other/lib"), sysroot_lib.clone()]).unwrap());
        let resolved = worker_birth_env_with_sysroot(&with_fallback, Path::new("/wh"), Some(&proxy_bin), None);
        let dirs = read_dirs(&resolved);
        assert_eq!(dirs[0], PathBuf::from("/wh/backend"));
        assert_eq!(dirs[1], sysroot_lib);
        assert!(!dirs.contains(&proxy_lib), "must never prepend ~/.cargo/lib: {dirs:?}");

        // 3. Without explicit sysroot_lib or fallback, ~/.cargo/lib is never prepended (existing or missing).
        let none_found = worker_birth_env_with_sysroot(&bare_env, Path::new("/wh"), Some(&proxy_bin), None);
        let dirs = read_dirs(&none_found);
        assert_eq!(dirs, vec![PathBuf::from("/wh/backend")]);
        std::fs::remove_dir_all(&proxy_lib).unwrap();
        let none_missing = worker_birth_env_with_sysroot(&bare_env, Path::new("/wh"), Some(&proxy_bin), None);
        assert_eq!(read_dirs(&none_missing), vec![PathBuf::from("/wh/backend")]);

        // 4. Direct librustc_driver* file also qualifies as a rustc sysroot lib dir.
        let driver_lib = base.join("driver-only/lib");
        std::fs::create_dir_all(&driver_lib).unwrap();
        let driver_name = if cfg!(target_os = "macos") { "librustc_driver-abc.dylib" } else { "librustc_driver-abc.so" };
        std::fs::write(driver_lib.join(driver_name), b"").unwrap();
        assert!(dir_looks_like_rustc_lib(&driver_lib));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn startup_diagnostic_formatting_extracts_error_and_caps_length() {
        assert_eq!(format_startup_diagnostic(b"ERROR bind failed\n").as_deref(), Some("bind failed"));
        assert_eq!(format_startup_diagnostic(b"READY\nERROR late boom\n").as_deref(), Some("late boom"));
        assert_eq!(
            format_startup_diagnostic(b"whizzlerd-v2 fatal error: access denied\n").as_deref(),
            Some("whizzlerd-v2 fatal error: access denied")
        );
        assert_eq!(format_startup_diagnostic(b"READY\n"), None);
        assert_eq!(format_startup_diagnostic(b"   \r\n"), None);

        let long = format!("whizzlerd-v2: {}", "x".repeat(1000));
        let capped = format_startup_diagnostic(long.as_bytes()).unwrap();
        assert!(capped.chars().count() <= STARTUP_DIAG_SUMMARY_MAX_CHARS);
        assert!(capped.ends_with("..."));

        let nt = format_early_exit_error(0xC000_0135, None);
        assert!(nt.contains("0xc0000135"), "{nt}");
        let with_diag = format_early_exit_error(2, Some("missing --sock"));
        assert!(with_diag.contains("code 2") && with_diag.contains("missing --sock"), "{with_diag}");
    }

    #[cfg(windows)]
    #[test]
    fn windows_detached_spawn_captures_startup_error_and_never_leaks_pipes() {
        use std::ffi::{OsStr, c_void};
        use std::os::windows::io::FromRawHandle;

        let dir = crate::chores::burrow::scratch_den("win-launch-diag");
        let rendezvous = dir.join("one-00.rv");
        let cmd_exe = std::env::var_os("ComSpec")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows\System32\cmd.exe"));
        let base_env: Vec<(OsString, OsString)> = std::env::vars_os().collect();

        // 1. Failing daemon reports its `ERROR <reason>` startup stderr cleanly.
        let mut failing = win_spawn::spawn_detached_command(
            &cmd_exe,
            &[OsStr::new("/C"), OsStr::new("echo ERROR missing rustc_driver 1>&2 & exit /b 42")],
            Some(&dir),
            &base_env,
            &rendezvous,
        )
        .expect("spawn failing helper");
        let deadline = Instant::now() + Duration::from_secs(5);
        let code = loop {
            if let Some(c) = failing.try_exit_code() {
                break c;
            }
            assert!(Instant::now() < deadline, "failing helper did not exit in time");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(code, 42);
        assert_eq!(failing.take_startup_diagnostic().as_deref(), Some("missing rustc_driver"));
        drop(failing);

        // 2. An inheritable caller pipe is NEVER inherited by the detached child.
        #[allow(dead_code)]
        #[repr(C)]
        struct SecurityAttributes {
            n_length: u32,
            lp_security_descriptor: *mut c_void,
            b_inherit_handle: i32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreatePipe(
                read_pipe: *mut *mut c_void,
                write_pipe: *mut *mut c_void,
                attrs: *const SecurityAttributes,
                size: u32,
            ) -> i32;
        }
        let sa = SecurityAttributes {
            n_length: std::mem::size_of::<SecurityAttributes>() as u32,
            lp_security_descriptor: std::ptr::null_mut(),
            b_inherit_handle: 1,
        };
        let mut read_raw: *mut c_void = std::ptr::null_mut();
        let mut write_raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid stack out-pointers and initialized `SecurityAttributes`.
        assert_ne!(unsafe { CreatePipe(&raw mut read_raw, &raw mut write_raw, &raw const sa, 0) }, 0);
        // SAFETY: `CreatePipe` succeeded and returned two distinct owned handles.
        let mut reader = unsafe { std::fs::File::from_raw_handle(read_raw) };
        let writer = unsafe { std::fs::File::from_raw_handle(write_raw) };

        let sleeper = win_spawn::spawn_detached_command(
            &cmd_exe,
            &[OsStr::new("/C"), OsStr::new("ping -n 3 127.0.0.1 >nul")],
            Some(&dir),
            &base_env,
            &rendezvous,
        )
        .expect("spawn detached sleeper");
        drop(writer);
        let read_start = Instant::now();
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf).expect("pipe EOF");
        assert!(
            read_start.elapsed() < Duration::from_millis(800),
            "pipe read blocked for {:?}; detached child leaked caller pipe!",
            read_start.elapsed()
        );
        sleeper.terminate();
        drop(sleeper);

        // 3. `ScopedStdInherit` clears/restores `HANDLE_FLAG_INHERIT` so a detached sleeper
        // never holds an inheritable caller pipe open past drop.
        let mut read2: *mut c_void = std::ptr::null_mut();
        let mut write2: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid stack out-pointers and initialized `SecurityAttributes`.
        assert_ne!(unsafe { CreatePipe(&raw mut read2, &raw mut write2, &raw const sa, 0) }, 0);
        // SAFETY: `CreatePipe` succeeded and returned two distinct owned handles.
        let mut reader2 = unsafe { std::fs::File::from_raw_handle(read2) };
        let writer2 = unsafe { std::fs::File::from_raw_handle(write2) };
        let mut sleeper2 = {
            let _pause = win_spawn::ScopedStdInherit::pause_raw(&[write2]);
            let mut cmd = Command::new(&cmd_exe);
            cmd.args(["/C", "ping -n 3 127.0.0.1 >nul"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            detach(&mut cmd);
            cmd.spawn().expect("detached sleeper must spawn")
        };
        drop(writer2);
        let read2_start = Instant::now();
        let mut buf2 = Vec::new();
        reader2.read_to_end(&mut buf2).expect("pipe2 EOF");
        assert!(
            read2_start.elapsed() < Duration::from_millis(800),
            "pipe2 read blocked for {:?}; ScopedStdInherit leaked caller pipe!",
            read2_start.elapsed()
        );
        let _ = sleeper2.kill();
        let _ = sleeper2.wait();

        // 4. `spawn_detached_surviving_parent` succeeds even inside non-breakaway Job Objects.
        let mut cmd = Command::new(&cmd_exe);
        cmd.args(["/C", "exit 0"]);
        let mut child = spawn_detached_surviving_parent(&mut cmd).expect("detached helper must spawn");
        assert!(child.wait().unwrap().success());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
