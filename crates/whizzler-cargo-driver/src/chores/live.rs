//! `whizzler live`: rebuild (fast edit first, inside `whizzler build`) and restart
//! the app on every save, or opt into in-process native or portable reload.

#[cfg(any(unix, windows))]
mod hot;
#[cfg(any(unix, windows))]
mod ipc;
#[cfg(any(unix, windows))]
mod native;
#[cfg(any(unix, windows))]
mod true_restart;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
#[cfg(any(unix, windows))]
use crate::surface::values::spell_from_text;
use crate::voice::lines;

/// The scan interval of the watcher.
pub const POLL_INTERVAL: Duration = Duration::from_millis(200);
/// `--debounce` default for restart mode.
pub const LIVE_QUIET_SPELL: Duration = Duration::from_millis(150);
/// `--debounce` default for `--patch` (in-process live patching).
pub const LIVE_PATCH_DEBOUNCE: Duration = Duration::from_millis(15);
/// Directories the watcher never enters.
const SKIPPED_DIRS: [&str; 2] = ["target", ".git"];

/// What the watcher compares between scans: path → (modified, length).
pub type TreeStamp = std::collections::BTreeMap<PathBuf, (Option<SystemTime>, u64)>;

/// Stamps every file under `dirs` (skipping `target/` and `.git/`) and every file in `files`.
pub fn stamp_tree(dirs: &[PathBuf], files: &[PathBuf]) -> TreeStamp {
    let mut stamp = TreeStamp::new();
    let mut note = |path: PathBuf, meta: &std::fs::Metadata| {
        stamp.insert(path, (meta.modified().ok(), meta.len()));
    };
    for file in files {
        if let Ok(meta) = std::fs::metadata(file) {
            note(file.clone(), &meta);
        }
    }
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                if !SKIPPED_DIRS.iter().any(|skip| entry.file_name() == *skip) {
                    stack.push(path);
                }
            } else if kind.is_file()
                && let Ok(meta) = entry.metadata()
            {
                note(path, &meta);
            }
        }
    }
    stamp
}

/// Takes the lock files' stamps from `now` into `seen`: Cargo writes `Cargo.lock` during
/// a build, which is not an edit. Every other stamp keeps its value from before the
/// build, so a source saved while it ran still counts as a change.
pub fn settle_build_writes(seen: &mut TreeStamp, now: &TreeStamp) {
    let lock = |p: &PathBuf| p.file_name().is_some_and(|n| n == "Cargo.lock");
    seen.retain(|path, _| !lock(path) || now.contains_key(path));
    for (path, stamp) in now.iter().filter(|(p, _)| lock(p)) {
        seen.insert(path.clone(), *stamp);
    }
}

/// The label of the restarted app: `--bin <name>`, else the root package name.
pub fn app_label(meta: &serde_json::Value, run_args: &[OsString]) -> String {
    let words: Vec<String> = run_args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if let Some(bin) = picked_bin(&words) {
        return bin.to_string();
    }
    let root_name = meta["resolve"]["root"].as_str().and_then(|root| {
        let packages = meta["packages"].as_array()?;
        packages.iter().find(|p| p["id"].as_str() == Some(root))?["name"].as_str()
    });
    root_name.unwrap_or("the app").to_string()
}

/// The first `--bin NAME` / `--bin=NAME` among `words` (a `--bin` takes the next word,
/// whatever it is).
fn picked_bin(words: &[String]) -> Option<&str> {
    match words {
        [] => None,
        [flag, name, ..] if flag == "--bin" => Some(name),
        [first, rest @ ..] => first.strip_prefix("--bin=").or_else(|| picked_bin(rest)),
    }
}

/// Resolves the platform executable path for `bin_name` inside `dir`
/// (appending `.exe` on Windows when not already present).
pub fn exe_path(dir: &Path, bin_name: &str) -> PathBuf {
    let suffix = std::env::consts::EXE_SUFFIX;
    if !suffix.is_empty()
        && bin_name.len() >= suffix.len()
        && bin_name[bin_name.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
    {
        dir.join(bin_name)
    } else {
        dir.join(format!("{bin_name}{suffix}"))
    }
}

/// Returns `true` when `path` is a runnable file on the current OS (execute bit set on Unix;
/// regular `.exe`/`.cmd`/`.bat`/`.com` file on Windows).
pub fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.mode() & 0o111 != 0
    }
    #[cfg(windows)]
    {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                e.eq_ignore_ascii_case("exe")
                    || e.eq_ignore_ascii_case("cmd")
                    || e.eq_ignore_ascii_case("bat")
                    || e.eq_ignore_ascii_case("com")
            })
    }
    #[cfg(not(any(unix, windows)))]
    {
        true
    }
}

#[cfg(not(any(unix, windows)))]
pub fn run_live(ctx: &Ctx, _m: &Matches) -> RunCode {
    ctx.voice.failure(&lines::live_needs_unix())
}

#[cfg(any(unix, windows))]
pub fn run_live(ctx: &Ctx, m: &Matches) -> RunCode {
    use crate::envplan::names;
    use crate::surface::values::EXPECT_DURATION;
    use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata, layout_from_metadata, member_homes};

    let hot = m.has("--hot") || m.has("--hot-file") || m.has("--hot-crate");
    let debounce = match (m.text("--debounce"), ctx.knobs.live_debounce.as_deref()) {
        (Some(flag), _) => spell_from_text(flag).unwrap_or(LIVE_QUIET_SPELL),
        (None, Some(knob)) => match spell_from_text(knob) {
            Some(d) => d,
            None => return ctx.voice.usage(&lines::bad_value(knob, names::LIVE_DEBOUNCE, EXPECT_DURATION)),
        },
        (None, None) if hot || m.has("--whole-crate") => hot::DEBOUNCE,
        (None, None) if m.has("--patch") => LIVE_PATCH_DEBOUNCE,
        (None, None) => LIVE_QUIET_SPELL,
    };
    if m.has("--native") {
        return native::run(ctx, m, debounce);
    }
    if hot {
        return hot::run(ctx, m, debounce);
    }
    if m.has("--approve") {
        return true_restart::approve(ctx, m.text("--approve").unwrap_or_default());
    }
    if !m.has("--no-restart") {
        return true_restart::run(ctx, m, debounce);
    }
    let Some(meta) = cargo_metadata(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN) else {
        return ctx.voice.failure(&lines::live_no_project());
    };
    let Some(layout) = layout_from_metadata(&meta) else {
        return ctx.voice.failure(&lines::live_no_project());
    };
    let watched_dirs = member_homes(&meta);
    let watched_files = vec![layout.tree_top.join("Cargo.toml"), layout.tree_top.join("Cargo.lock")];
    let label = app_label(&meta, &m.forwarded);
    let restart = !m.has("--no-restart");

    // The pool is prewarmed for the root the builds claim (none when uncached), D10.1.
    let (kept, flags) = crate::surface::buildflags::strip_build_flags(&m.forwarded).unwrap_or_default();
    let claimed_root = (!flags.uncached)
        .then(|| whizzler_depot::claim_root(&ctx.cwd).ok().map(whizzler_depot::ClaimedRoot::into_real))
        .flatten();
    let prewarm_run = crate::seams::CargoRun { subcommand: "run".into(), args: kept, flags };
    let stop = watch::install_interrupt_flag();
    ctx.voice.status_pair(lines::status_watching(&layout.tree_top));
    let mut app: Option<watch::ManagedChild> = None;
    let mut first = true;
    let mut seen = stamp_tree(&watched_dirs, &watched_files);
    loop {
        let built = build_once(ctx, &m.forwarded);
        settle_build_writes(&mut seen, &stamp_tree(&watched_dirs, &watched_files));
        if !built {
            ctx.voice.say_warn(&lines::live_build_failed());
        } else if restart {
            if let Some(child) = app.take() {
                watch::end_group(child);
            }
            if !first {
                ctx.voice.status_pair(lines::status_restarting(&label));
            }
            app = spawn_app(ctx, &m.forwarded, &m.after_dashes, None);
        }
        first = false;
        crate::pool::prewarm(ctx, &prewarm_run, claimed_root.as_deref());
        // Wait for a change, then for `debounce` of quiet.
        let changed = loop {
            if watch::ctrl_c_seen(stop) {
                break false;
            }
            std::thread::sleep(POLL_INTERVAL);
            let now = stamp_tree(&watched_dirs, &watched_files);
            if now != seen {
                seen = now;
                break true;
            }
        };
        if !changed {
            break;
        }
        loop {
            std::thread::sleep(debounce.max(Duration::from_millis(1)));
            let now = stamp_tree(&watched_dirs, &watched_files);
            if now == seen {
                break;
            }
            seen = now;
        }
        if watch::ctrl_c_seen(stop) {
            break;
        }
    }
    if let Some(child) = app.take() {
        watch::end_group(child);
    }
    RunCode::OK
}

/// `whizzler [+tc] build <run-args>`; true on success.
#[cfg(any(unix, windows))]
fn build_once(ctx: &Ctx, run_args: &[OsString]) -> bool {
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("build").args(run_args);
    cmd.status().is_ok_and(|s| s.success())
}

/// `whizzler [+tc] run <run-args> -- <app-args>` in its own process group / Windows Job Object.
#[cfg(any(unix, windows))]
fn spawn_app(
    ctx: &Ctx,
    run_args: &[OsString],
    app_args: &[OsString],
    live: Option<(&Path, &hot::Target)>,
) -> Option<watch::ManagedChild> {
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("run").args(run_args);
    if let Some((path, target)) = live {
        cmd.env_remove("WHIZZLER_LIVE_MODULE").env_remove("WHIZZLER_LIVE_ROOT");
        cmd.env("WHIZZLER_LIVE_SOCKET", path).env(target.variable(), target.identity());
        cmd.env("CARGO_PROFILE_DEV_DEBUG_ASSERTIONS", "true");
        if !target.scalar() {
            // Pay for an optimized interpreter once. Parsing a fresh module and
            // running it on every frame are both expensive at opt-level 0.
            cmd.args([
                "--config=profile.dev.package.wasmi.opt-level=2",
                "--config=profile.dev.package.wasmparser.opt-level=2",
            ]);
        }
    }
    if !app_args.is_empty() {
        cmd.arg("--").args(app_args);
    }
    match watch::spawn_in_group(&mut cmd) {
        Ok(child) => Some(child),
        Err(e) => {
            ctx.voice.say_error(&lines::spawn_failed(&ctx.self_exe, &e.to_string()));
            None
        }
    }
}

#[cfg(any(unix, windows))]
mod watch {
    use std::io;
    use std::process::{Child, Command, ExitStatus};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    static CTRL_C_SEEN: AtomicBool = AtomicBool::new(false);

    /// Child process tracked alongside its OS process-tree guard (Unix process group or
    /// Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).
    pub struct ManagedChild {
        child: Child,
        #[cfg(windows)]
        job: Option<win::WinJob>,
        #[cfg(windows)]
        in_process_group: bool,
    }

    impl ManagedChild {
        #[allow(dead_code)]
        pub fn id(&self) -> u32 {
            self.child.id()
        }

        pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
            self.child.try_wait()
        }
    }

    impl From<Child> for ManagedChild {
        fn from(child: Child) -> Self {
            Self {
                child,
                #[cfg(windows)]
                job: None,
                #[cfg(windows)]
                in_process_group: false,
            }
        }
    }

    #[cfg(unix)]
    extern "C" fn on_interrupt(_signal: libc::c_int) {
        CTRL_C_SEEN.store(true, Ordering::SeqCst);
    }

    #[cfg(windows)]
    mod win {
        use super::{CTRL_C_SEEN, Child, Ordering};
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;
        use std::sync::Once;

        pub(super) const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        pub(super) const CTRL_BREAK_EVENT: u32 = 1;
        const CTRL_C_EVENT: u32 = 0;
        const CTRL_CLOSE_EVENT: u32 = 2;
        const CTRL_LOGOFF_EVENT: u32 = 5;
        const CTRL_SHUTDOWN_EVENT: u32 = 6;

        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

        type CtrlHandler = extern "system" fn(u32) -> i32;

        #[repr(C)]
        #[derive(Default)]
        struct IoCounters {
            read_operation_count: u64,
            write_operation_count: u64,
            other_operation_count: u64,
            read_transfer_count: u64,
            write_transfer_count: u64,
            other_transfer_count: u64,
        }

        #[repr(C)]
        #[derive(Default)]
        struct JobObjectBasicLimitInformation {
            per_process_user_time_limit: i64,
            per_job_user_time_limit: i64,
            limit_flags: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }

        #[repr(C)]
        #[derive(Default)]
        struct JobObjectExtendedLimitInformation {
            basic_limit_information: JobObjectBasicLimitInformation,
            io_info: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory_used: usize,
            peak_job_memory_used: usize,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler_routine: Option<CtrlHandler>, add: i32) -> i32;
            pub(super) fn GenerateConsoleCtrlEvent(dw_ctrl_event: u32, dw_process_group_id: u32) -> i32;
            fn CreateJobObjectW(security_attributes: *mut c_void, name: *const u16) -> *mut c_void;
            fn SetInformationJobObject(
                job: *mut c_void,
                info_class: u32,
                info: *const c_void,
                info_len: u32,
            ) -> i32;
            fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
            fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        extern "system" fn on_console_ctrl(ctrl_type: u32) -> i32 {
            match ctrl_type {
                CTRL_C_EVENT
                | CTRL_BREAK_EVENT
                | CTRL_CLOSE_EVENT
                | CTRL_LOGOFF_EVENT
                | CTRL_SHUTDOWN_EVENT => {
                    CTRL_C_SEEN.store(true, Ordering::SeqCst);
                    1
                }
                _ => 0,
            }
        }

        pub(super) fn install_console_handler() {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| {
                // SAFETY: `on_console_ctrl` matches Win32 `PHANDLER_ROUTINE` and only stores to an atomic.
                unsafe {
                    SetConsoleCtrlHandler(Some(on_console_ctrl), 1);
                }
            });
        }

        pub(super) struct WinJob(*mut c_void);

        // SAFETY: Win32 Job Object HANDLEs can be sent between threads; ownership is exclusive.
        unsafe impl Send for WinJob {}

        impl WinJob {
            pub(super) fn terminate(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` is an owned live Win32 Job Object handle.
                    unsafe {
                        TerminateJobObject(self.0, 1);
                    }
                }
            }
        }

        impl Drop for WinJob {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` is an owned Win32 Job Object handle created in `attach_kill_on_close`.
                    unsafe {
                        CloseHandle(self.0);
                    }
                    self.0 = std::ptr::null_mut();
                }
            }
        }

        pub(super) fn attach_kill_on_close(child: &Child) -> Option<WinJob> {
            // SAFETY: standard Win32 Job Object FFI calls with valid stack-allocated POD structs.
            let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
            if job.is_null() {
                return None;
            }
            let guard = WinJob(job);
            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok_set = unsafe {
                SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    std::ptr::addr_of!(info).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok_set == 0 {
                return None;
            }
            let ok_assign = unsafe { AssignProcessToJobObject(job, child.as_raw_handle().cast::<c_void>()) };
            if ok_assign == 0 {
                return None;
            }
            Some(guard)
        }
    }

    /// Spawns `cmd` isolated in its own process group (Unix) or process group + Job Object (Windows).
    pub fn spawn_in_group(cmd: &mut Command) -> io::Result<ManagedChild> {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
            Ok(ManagedChild { child: cmd.spawn()? })
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(win::CREATE_NEW_PROCESS_GROUP);
            let child = cmd.spawn()?;
            let job = win::attach_kill_on_close(&child);
            Ok(ManagedChild {
                child,
                job,
                in_process_group: true,
            })
        }
    }

    /// Routes SIGINT/SIGTERM/SIGHUP (Unix) or console Ctrl events (Windows) to a flag so
    /// the child process tree can be stopped cleanly.
    pub fn install_interrupt_flag() -> &'static AtomicBool {
        #[cfg(unix)]
        {
            // SAFETY: the handler only stores to an atomic, which is async-signal-safe;
            // the sigaction struct is fully initialised before the call.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = on_interrupt as *const () as libc::sighandler_t;
                libc::sigemptyset(&mut action.sa_mask);
                libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
                libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
                libc::sigaction(libc::SIGHUP, &action, std::ptr::null_mut());
            }
        }
        #[cfg(windows)]
        {
            win::install_console_handler();
        }
        &CTRL_C_SEEN
    }

    pub fn ctrl_c_seen(flag: &AtomicBool) -> bool {
        flag.load(Ordering::SeqCst)
    }

    /// Stops the child process tree gracefully, then force-terminates and reaps it.
    /// Unix: SIGTERM to `-pgid`, SIGKILL after 2 s, then `wait`.
    /// Windows: `CTRL_BREAK_EVENT` to the child's process group (up to 500 ms), then
    /// `TerminateJobObject` + `Child::kill` + `wait`.
    pub fn end_group(child: impl Into<ManagedChild>) {
        let mut managed = child.into();
        #[cfg(unix)]
        {
            let Ok(pgid) = libc::pid_t::try_from(managed.child.id()) else { return };
            // SAFETY: plain syscalls on a process group we created.
            unsafe {
                libc::kill(-pgid, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if matches!(managed.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            // SAFETY: as above.
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
            let _ = managed.child.wait();
        }
        #[cfg(windows)]
        {
            if matches!(managed.child.try_wait(), Ok(Some(_))) {
                drop(managed.job);
                return;
            }
            let signalled = if managed.in_process_group {
                // SAFETY: child was spawned with CREATE_NEW_PROCESS_GROUP, so Ctrl-Break
                // targets only the child's process group.
                unsafe { win::GenerateConsoleCtrlEvent(win::CTRL_BREAK_EVENT, managed.child.id()) != 0 }
            } else {
                false
            };
            if signalled {
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if matches!(managed.child.try_wait(), Ok(Some(_))) {
                        drop(managed.job);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
            if let Some(mut job) = managed.job.take() {
                job.terminate();
                drop(job);
            }
            let _ = managed.child.kill();
            let _ = managed.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_stamps_skip_target_and_git() {
        let dir = crate::chores::burrow::scratch_den("live");
        crate::chores::burrow::plant_files(
            &dir,
            &[("src/main.rs", b"fn main() {}"), ("target/debug/app", b"bin"), (".git/HEAD", b"ref")],
        );
        let stamp = stamp_tree(std::slice::from_ref(&dir), &[dir.join("Cargo.toml")]);
        assert_eq!(stamp.keys().cloned().collect::<Vec<_>>(), [dir.join("src/main.rs")]);
        std::fs::write(dir.join("src/main.rs"), b"fn main() { }").unwrap();
        assert_ne!(stamp, stamp_tree(std::slice::from_ref(&dir), &[]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_ignores_the_lock_file_a_build_writes() {
        let dir = crate::chores::burrow::scratch_den("live-lock");
        crate::chores::burrow::plant_files(&dir, &[("src/main.rs", b"fn main() {}")]);
        let files = [dir.join("Cargo.toml"), dir.join("Cargo.lock")];
        let mut seen = stamp_tree(std::slice::from_ref(&dir), &files);
        // The first build creates the lock file: no restart.
        std::fs::write(dir.join("Cargo.lock"), b"version = 4\n").unwrap();
        settle_build_writes(&mut seen, &stamp_tree(std::slice::from_ref(&dir), &files));
        assert_eq!(seen, stamp_tree(std::slice::from_ref(&dir), &files));
        // A source saved while the build ran still counts.
        let before = seen.clone();
        std::fs::write(dir.join("src/main.rs"), b"fn main() { }").unwrap();
        std::fs::write(dir.join("Cargo.lock"), b"version = 4\n\n").unwrap();
        settle_build_writes(&mut seen, &stamp_tree(std::slice::from_ref(&dir), &files));
        assert_ne!(seen, before);
        assert_ne!(seen, stamp_tree(std::slice::from_ref(&dir), &files), "the edit is still pending");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_app_label_prefers_bin_flag() {
        let meta = serde_json::json!({
            "packages": [{"id": "p 0.1.0", "name": "demo"}],
            "resolve": {"root": "p 0.1.0"},
        });
        assert_eq!(app_label(&meta, &["--bin".into(), "srv".into()]), "srv");
        assert_eq!(app_label(&meta, &["--bin=cli".into()]), "cli");
        assert_eq!(app_label(&meta, &[]), "demo");
        assert_eq!(app_label(&meta, &["-q".into(), "--bin".into()]), "demo");
        assert_eq!(app_label(&meta, &["--bin".into(), "--bin=x".into()]), "--bin=x");
        assert_eq!(app_label(&meta, &["--bin=a".into(), "--bin".into(), "b".into()]), "a");
        assert_eq!(app_label(&serde_json::json!({"resolve": {"root": "q"}, "packages": []}), &[]), "the app");
        assert_eq!(app_label(&serde_json::json!({}), &[]), "the app");
    }

    #[test]
    fn live_exe_path_and_executable_detection_follow_platform_rules() {
        let dir = crate::chores::burrow::scratch_den("live-exe");
        let built = exe_path(&dir, "demo");
        assert_eq!(built, dir.join(format!("demo{}", std::env::consts::EXE_SUFFIX)));
        // Does not double-append `.exe` on Windows.
        assert_eq!(exe_path(&dir, &format!("demo{}", std::env::consts::EXE_SUFFIX)), built);
        #[cfg(windows)]
        assert_eq!(exe_path(&dir, "DEMO.EXE"), dir.join("DEMO.EXE"));

        std::fs::write(&built, b"binary").unwrap();
        #[cfg(unix)]
        {
            assert!(!is_executable_file(&built), "non-executable file must be rejected on Unix");
            crate::chores::burrow::chmod(&built, 0o755);
            assert!(is_executable_file(&built));
        }
        #[cfg(windows)]
        {
            assert!(is_executable_file(&built));
            let non_exe = dir.join("readme.txt");
            std::fs::write(&non_exe, b"text").unwrap();
            assert!(!is_executable_file(&non_exe));
        }
        assert!(!is_executable_file(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn watch_managed_child_spawns_and_terminates_cleanly() {
        #[cfg(unix)]
        let mut cmd = {
            let mut c = std::process::Command::new("/bin/sh");
            c.args(["-c", "sleep 30"]);
            c
        };
        #[cfg(windows)]
        let mut cmd = {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "ping -n 30 127.0.0.1 >NUL"]);
            c
        };
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        let mut child = watch::spawn_in_group(&mut cmd).unwrap();
        assert!(child.id() != 0);
        assert!(matches!(child.try_wait(), Ok(None)));
        watch::end_group(child);
    }
}
