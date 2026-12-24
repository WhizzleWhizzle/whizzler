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
use crate::toolfacts::plugin_file::v2_dylib_leaf;
use crate::toolfacts::run::exe_leaf;

/// How long a fresh worker may take to say `READY` (or, on Windows, to accept).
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

/// The plugin a whizzlerd loads: its rpath looks in `../backend` first, then beside it.
pub fn plugin_loaded_by(whizzlerd: &Path) -> Option<PathBuf> {
    let dir = whizzlerd.parent()?;
    let leaf = v2_dylib_leaf();
    let backend = dir.parent().map(|up| up.join("backend").join(leaf));
    backend.into_iter().chain([dir.join(leaf)]).find(|p| p.is_file())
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

/// Stepped backoff for Windows readiness polling (`1 ms -> 2 ms -> 5 ms -> 10 ms`),
/// keeping detached `CreateProcessW` with `bInheritHandles = FALSE` so no pipes leak.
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
            let proc = win_spawn::spawn_detached_no_inherit(whizzlerd, rendezvous, env, idle_secs)?;
            let pid = proc.pid();
            let deadline = Instant::now() + READY_WAIT;
            let mut delay = Duration::from_millis(1);
            while Instant::now() < deadline {
                if super::wire::CrewLine::reach(rendezvous, Duration::from_millis(200)).is_ok() {
                    return Ok(Launched { pid });
                }
                if let Some(code) = proc.try_exit_code() {
                    return Err(format!("whizzlerd exited with code {code} before listening"));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(delay.min(remaining));
                delay = next_ready_poll_delay(delay);
            }
            proc.terminate();
            return Err(format!("whizzlerd did not listen within {} s", READY_WAIT.as_secs()));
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

#[cfg(windows)]
mod win_spawn {
    use std::ffi::{OsStr, OsString, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use super::{WORKER_NO_CONSOLE_FLAG, WORKER_OWN_GROUP_FLAG};

    const CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
    const WAIT_OBJECT_0: u32 = 0;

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
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
        fn TerminateProcess(handle: *mut c_void, code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// Handle to a detached `whizzlerd` spawned with `bInheritHandles = FALSE` so it
    /// never inherits Cargo's or a parent runner's stdout/stderr pipes.
    pub(super) struct DetachedProc {
        handle: *mut c_void,
        pid: u32,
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
            }
        }
    }

    impl Drop for DetachedProc {
        fn drop(&mut self) {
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

    pub(super) fn spawn_detached_no_inherit(
        whizzlerd: &Path,
        rendezvous: &Path,
        env: &[(OsString, OsString)],
        idle_secs: u32,
    ) -> Result<DetachedProc, String> {
        let app = to_wide_nul(whizzlerd.as_os_str());
        let idle = idle_secs.to_string();
        let mut cmdline = Vec::new();
        for (idx, arg) in [
            whizzlerd.as_os_str(),
            OsStr::new("--sock"),
            rendezvous.as_os_str(),
            OsStr::new("--idle-secs"),
            OsStr::new(&idle),
        ]
        .into_iter()
        .enumerate()
        {
            if idx > 0 {
                cmdline.push(b' ' as u16);
            }
            push_quoted_arg(&mut cmdline, arg);
        }
        cmdline.push(0);

        let mut env_block = build_env_block(env);
        let cwd = rendezvous.parent().map(|d| to_wide_nul(d.as_os_str()));
        let cwd_ptr = cwd.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());

        // SAFETY: plain-old-data Win32 structs, zero-initialised with `cb` set.
        let mut si: StartupInfoW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<StartupInfoW>() as u32;
        let mut pi: ProcessInformation = unsafe { std::mem::zeroed() };
        let flags = WORKER_OWN_GROUP_FLAG | WORKER_NO_CONSOLE_FLAG | CREATE_UNICODE_ENVIRONMENT;
        let ok = unsafe {
            CreateProcessW(
                app.as_ptr(),
                cmdline.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0, // bInheritHandles = FALSE
                flags,
                env_block.as_mut_ptr().cast(),
                cwd_ptr,
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("cannot start {} ({err})", whizzlerd.display()));
        }
        // SAFETY: thread handle is not needed and closed immediately.
        unsafe {
            CloseHandle(pi.thread);
        }
        Ok(DetachedProc { handle: pi.process, pid: pi.process_id })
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
}
