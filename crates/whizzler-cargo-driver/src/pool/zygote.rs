//! Early cold-pool Zygote launcher (`whizzlerd-v2 --zygote`) and in-flight lock probe.
//!
//! On cold debug builds on Unix, [`maybe_start_cold_zygote`] spawns a background thread
//! right after `SeatBoard` setup so a single `whizzlerd-v2 --zygote` pre-forks warm
//! workers concurrently with frontdesk prep and Cargo graph resolution. Wave-1
//! `rustcwrap` callers probe [`is_boot_in_flight`] and claim workers as each `OK` line
//! unlocks its berth.

#[cfg(any(unix, test))]
use std::ffi::OsString;
use std::path::Path;
#[cfg(any(unix, test))]
use std::path::PathBuf;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::thread::JoinHandle;
#[cfg(unix)]
use std::time::{Duration, Instant};

use crate::budget::CpuPlan;
#[cfg(any(unix, test))]
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
#[cfg(any(unix, test))]
use crate::poolmap::BerthFiles;
use crate::poolmap::Lane;
use crate::seams::{BuildPlan, Ctx};
use crate::toolchain::ToolchainPick;

#[cfg(unix)]
use super::berth::{self, BerthHold, CrewIdentity};
#[cfg(any(unix, test))]
use super::launch;

/// Maximum buffered bytes for one stdout line from `whizzlerd-v2 --zygote`.
#[cfg(unix)]
const MAX_ZYGOTE_LINE_BYTES: usize = 64 * 1024;
/// Poll interval on the Zygote stdout pipe so `Drop` cancellation wakes promptly.
#[cfg(unix)]
const ZYGOTE_POLL_SLICE: Duration = Duration::from_millis(50);

/// Parsed stdout protocol event emitted by `whizzlerd-v2 --zygote`.
#[cfg(any(unix, test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ZygoteEvent {
    Ok { idx: usize, pid: u32 },
    Err { idx: usize, reason: String },
    Done { ok_count: usize, err_count: usize },
}

/// Parses one line of the `whizzlerd-v2 --zygote` stdout wire protocol.
/// Malformed lines fail closed by returning `None`.
#[cfg(any(unix, test))]
pub(crate) fn parse_zygote_line(line: &str) -> Option<ZygoteEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("OK ") {
        let mut parts = rest.split_whitespace();
        let idx = parts.next()?.parse::<usize>().ok()?;
        let pid = parts.next()?.parse::<u32>().ok().filter(|&p| p > 1)?;
        if parts.next().is_some() {
            return None;
        }
        return Some(ZygoteEvent::Ok { idx, pid });
    }
    if let Some(rest) = trimmed.strip_prefix("ERR ") {
        let rest = rest.trim_start();
        let (idx_str, reason) = rest.split_once(char::is_whitespace)?;
        let idx = idx_str.parse::<usize>().ok()?;
        let reason = reason.trim();
        if reason.is_empty() {
            return None;
        }
        return Some(ZygoteEvent::Err { idx, reason: reason.to_string() });
    }
    if let Some(rest) = trimmed.strip_prefix("DONE ") {
        let mut parts = rest.split_whitespace();
        let ok_count = parts.next()?.parse::<usize>().ok()?;
        let err_count = parts.next()?.parse::<usize>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        return Some(ZygoteEvent::Done { ok_count, err_count });
    }
    None
}

/// Advisory lock file guarding a per-lane Zygote cold-pool boot (`<home>/crew/zygote-<lane>.lock`).
#[cfg(any(unix, test))]
pub(crate) fn zygote_lock_path(home: &Path, lane: Lane) -> PathBuf {
    crate::poolmap::crew_quarters(home).join(format!("zygote-{}.lock", lane.file_word()))
}

/// Returns `true` when an early cold-pool Zygote boot currently holds the exclusive
/// lock for `(home, lane)`. Uses a non-blocking shared-lock probe so concurrent
/// `rustcwrap` callers never contend with each other or create stale lock files.
pub(crate) fn is_boot_in_flight(home: &Path, lane: Lane) -> bool {
    #[cfg(not(unix))]
    {
        let _ = (home, lane);
        false
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let path = zygote_lock_path(home, lane);
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
        else {
            return false;
        };
        match file.try_lock_shared() {
            Ok(()) => {
                let _ = file.unlock();
                false
            }
            Err(std::fs::TryLockError::WouldBlock) => true,
            Err(_) => false,
        }
    }
}

#[cfg(unix)]
struct ZygoteLockGuard {
    file: std::fs::File,
}

#[cfg(unix)]
impl ZygoteLockGuard {
    fn try_acquire(home: &Path, lane: Lane) -> Option<Self> {
        let path = zygote_lock_path(home, lane);
        let file = crate::chores::burrow::kit_lock_handle(&path).ok()?;
        file.try_lock().ok()?;
        Some(Self { file })
    }
}

#[cfg(unix)]
impl Drop for ZygoteLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

#[cfg(any(unix, test))]
fn explicit_zthreads_override(env: &ConductorEnv) -> Option<u32> {
    env.text(crate::rustcwrap::inject::RUSTC_THREADS_ENV)
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .or_else(|| {
            env.text(names::CPU_FRONTEND)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&n| n > 0)
        })
}

#[cfg(any(unix, test))]
fn explicit_rustflags_zthreads(env: &ConductorEnv) -> Option<u32> {
    let words: Vec<&str> = if let Some(encoded) = env.text(names::CARGO_ENCODED_RUSTFLAGS) {
        encoded.split('\x1f').collect()
    } else {
        env.text("RUSTFLAGS")?.split_whitespace().collect()
    };
    let mut found = None;
    let mut i = 0;
    while i < words.len() {
        if let Some(rest) = words[i].strip_prefix("-Z") {
            if rest.is_empty() {
                if let Some(next) = words.get(i + 1) {
                    if let Some(n) = next.strip_prefix("threads=").and_then(|v| v.trim().parse::<u32>().ok()) {
                        found = Some(n);
                    }
                    i += 2;
                    continue;
                }
            } else if let Some(n) = rest.strip_prefix("threads=").and_then(|v| v.trim().parse::<u32>().ok()) {
                found = Some(n);
            }
        }
        i += 1;
    }
    found
}

/// Selects the cold-pool lane matching `rustcwrap::inject::resolve_pool_zthreads`,
/// honoring `RUSTC_BOOTSTRAP=-1`, explicit `RUSTFLAGS`/`CARGO_ENCODED_RUSTFLAGS`
/// `-Zthreads=N`, and `SeatBoard::export`'s clamped `CPU_ZTHREADS`.
#[cfg(any(unix, test))]
pub(crate) fn lane_for_cold_build(env: &ConductorEnv, cpu: &CpuPlan) -> Lane {
    if env.text(names::RUSTC_BOOTSTRAP).map(str::trim) == Some("-1") {
        return Lane::One;
    }
    let zthreads = explicit_rustflags_zthreads(env)
        .or_else(|| explicit_zthreads_override(env))
        .or_else(|| {
            env.text(names::CPU_ZTHREADS)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&n| n > 0)
        })
        .unwrap_or(cpu.frontend_threads);
    if zthreads > 1 { Lane::Many } else { Lane::One }
}

/// Resolves `<sysroot>/lib/rustlib/<host>/lib` when it exists as a directory.
#[cfg(any(unix, test))]
pub(crate) fn resolve_preload_dir(pick: &ToolchainPick) -> Option<PathBuf> {
    let dir = pick.sysroot.join("lib").join("rustlib").join(&pick.host).join("lib");
    dir.is_dir().then_some(dir)
}

/// Warm-reserve berths (`0..WARM_RESERVE_BERTHS`) use [`launch::IDLE_SECS`] (300 s);
/// surplus burst berths (`>= WARM_RESERVE_BERTHS`) use [`launch::SURPLUS_IDLE_SECS`] (30 s).
#[cfg(any(unix, test))]
pub(crate) fn idle_secs_for_berth(berth: u8) -> u32 {
    if usize::from(berth) < super::WARM_RESERVE_BERTHS {
        launch::IDLE_SECS
    } else {
        launch::SURPLUS_IDLE_SECS
    }
}

/// Constructs CLI arguments for `whizzlerd-v2 --zygote [--preload-dir <dir>] --spawn <rv> <idle>...`.
#[cfg(any(unix, test))]
pub(crate) fn build_zygote_args(preload_dir: Option<&Path>, targets: &[BerthFiles]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(1 + usize::from(preload_dir.is_some()) * 2 + targets.len() * 3);
    args.push(OsString::from("--zygote"));
    if let Some(dir) = preload_dir {
        args.push(OsString::from("--preload-dir"));
        args.push(dir.as_os_str().to_os_string());
    }
    for files in targets {
        args.push(OsString::from("--spawn"));
        args.push(files.rendezvous.as_os_str().to_os_string());
        args.push(OsString::from(idle_secs_for_berth(files.berth).to_string()));
    }
    args
}

/// Background handle for an early cold-pool Zygote worker pre-fork launch.
///
/// Dropping the handle cancels any still-running Zygote parent immediately so
/// fast-exiting builds never hang, while already-ready forked workers remain live.
pub struct ZygoteBootHandle {
    #[cfg(unix)]
    thread: Option<JoinHandle<()>>,
    #[cfg(unix)]
    cancel: Arc<AtomicBool>,
    #[cfg(unix)]
    child_pid: Arc<AtomicU32>,
    #[cfg(unix)]
    pid_gate: Arc<Mutex<()>>,
}

#[cfg(all(test, unix))]
impl ZygoteBootHandle {
    fn finish_for_test(mut self) {
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ZygoteBootHandle {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            self.cancel.store(true, Ordering::SeqCst);
            {
                let _guard = self.pid_gate.lock().unwrap_or_else(|e| e.into_inner());
                let pid = self.child_pid.swap(0, Ordering::SeqCst);
                if let Ok(raw) = libc::pid_t::try_from(pid)
                    && raw > 1
                {
                    // SAFETY: `pid_gate` guarantees the Zygote child has not been reaped yet,
                    // so its PID cannot have been recycled by the OS.
                    unsafe {
                        libc::kill(raw, libc::SIGKILL);
                    }
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }
}

fn zygote_gate_allows_on(
    ctx: &Ctx,
    plan: &BuildPlan,
    cold: bool,
    release: bool,
    allow_in_test: bool,
    is_linux: bool,
) -> bool {
    if !cfg!(unix) || (cfg!(test) && !allow_in_test) {
        return false;
    }
    if !cold || release || plan.plugin.is_none() || plan.env.present_value(names::GEN_DYLIB).is_none() {
        return false;
    }
    if ctx.knobs.pool_off || ctx.knobs.zygote_off {
        return false;
    }
    if plan.env.text(names::POOL_COLD).map(str::trim) == Some("0") {
        return false;
    }
    // Linux cold `-O0` builds default to direct `rustc` (zero cold Zygote boot stall
    // and lower peak RSS), so only boot a cold Zygote on Linux when explicitly opted in.
    if is_linux {
        let forced = wz_runtime::conductor::env_registry::flag_is_on(plan.env.get(names::POOL_COLD))
            || super::explicit_pool_workers(&plan.env, ctx.knobs.pool_size).is_some();
        if !forced {
            return false;
        }
    }
    true
}

fn zygote_gate_allows(ctx: &Ctx, plan: &BuildPlan, cold: bool, release: bool, allow_in_test: bool) -> bool {
    zygote_gate_allows_on(ctx, plan, cold, release, allow_in_test, cfg!(target_os = "linux"))
}

/// Starts an early background `whizzlerd-v2 --zygote` pre-fork wave for cold debug
/// builds on Unix so workers boot concurrently with frontdesk prep and Cargo graph
/// resolution. Returns `None` immediately when gated off or unavailable.
pub fn maybe_start_cold_zygote(
    ctx: &Ctx,
    plan: &BuildPlan,
    pick: &ToolchainPick,
    cold: bool,
    release: bool,
    cpu: &CpuPlan,
) -> Option<ZygoteBootHandle> {
    maybe_start_cold_zygote_inner(ctx, plan, pick, cold, release, cpu, false)
}

fn maybe_start_cold_zygote_inner(
    ctx: &Ctx,
    plan: &BuildPlan,
    pick: &ToolchainPick,
    cold: bool,
    release: bool,
    cpu: &CpuPlan,
    allow_in_test: bool,
) -> Option<ZygoteBootHandle> {
    if !zygote_gate_allows(ctx, plan, cold, release, allow_in_test) {
        return None;
    }
    let plugin = plan.plugin.as_deref()?;
    #[cfg(unix)]
    {
        let (whizzlerd, loaded) = super::muster_daemon_for_plugin(
            ctx.knobs.pool_exe.as_deref(),
            &ctx.self_exe,
            &ctx.home,
            plugin,
            plan.engine_id.as_str(),
        )?;
        let lane = lane_for_cold_build(&plan.env, cpu);
        let active_seats = plan.env.text(names::SLOT_COUNT).and_then(|raw| {
            let parsed = raw.trim().parse::<usize>().ok()?;
            (parsed > 0).then_some(parsed)
        });
        let berths = super::explicit_pool_workers(&plan.env, ctx.knobs.pool_size);
        let total_ram_mib = super::host_total_memory_mib();
        let cold_plan = super::resolve_cold_zygote_plan(
            berths,
            berth::host_berth_cpus(),
            active_seats,
            &plan.env,
        );
        let worker_cap = cold_plan.worker_cap;
        if worker_cap == 0 {
            return None;
        }
        let claimed_root = plan.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
        let cache_dir = super::effective_cache_dir(&plan.env, claimed_root.as_deref());
        let resolved_core_lib = plan.env.present_value(names::CORE_LIB).map(|raw| {
            let p = PathBuf::from(raw);
            let abs = if p.is_absolute() { p } else { ctx.cwd.join(p) };
            std::fs::canonicalize(&abs).unwrap_or(abs).into_os_string()
        });
        let mark = CrewIdentity {
            whizzlerd: &whizzlerd,
            plugin: &loaded,
            engine_id: &plan.engine_id,
            claimed_root: claimed_root.as_deref(),
            generic_cache: plan.env.present_value(names::GENERIC_CACHE),
            cache_dir: cache_dir.as_deref().map(Path::as_os_str),
            core_lib: resolved_core_lib.as_deref(),
        }
        .badge_mark();
        let mut worker_env = plan.env.clone();
        if let Some(dir) = &cache_dir {
            worker_env.set(names::CACHE_DIR, dir);
        }
        if let Some(core) = &resolved_core_lib {
            worker_env.set(names::CORE_LIB, core);
        }
        super::apply_zygote_plan_request_env(&mut worker_env, cold_plan);
        let mut birth_env = launch::worker_birth_env_with_sysroot(
            &worker_env,
            &ctx.home,
            plan.rustc.parent(),
            Some(&pick.lib_dir()),
        );
        super::apply_zygote_plan_birth_env(&mut birth_env, total_ram_mib, cold_plan);
        let Ok(rendezvous_dir) = berth::ready_quarters(&ctx.home) else {
            return None;
        };
        let boot_lock = ZygoteLockGuard::try_acquire(&ctx.home, lane)?;
        let preload_dir = resolve_preload_dir(pick);
        let task = ZygoteBootTask {
            home: ctx.home.clone(),
            rendezvous_dir,
            _boot_lock: boot_lock,
            lane,
            worker_cap,
            whizzlerd,
            mark,
            birth_env,
            preload_dir,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let child_pid = Arc::new(AtomicU32::new(0));
        let pid_gate = Arc::new(Mutex::new(()));
        let cancel_bg = Arc::clone(&cancel);
        let pid_bg = Arc::clone(&child_pid);
        let gate_bg = Arc::clone(&pid_gate);
        let thread = std::thread::Builder::new()
            .name("wz-zygote-boot".into())
            .spawn(move || run_zygote_boot(task, cancel_bg, pid_bg, gate_bg))
            .ok()?;
        Some(ZygoteBootHandle { thread: Some(thread), cancel, child_pid, pid_gate })
    }
    #[cfg(not(unix))]
    {
        let _ = (plugin, pick, cpu);
        None
    }
}

#[cfg(unix)]
struct ZygoteBootTask {
    home: PathBuf,
    rendezvous_dir: PathBuf,
    _boot_lock: ZygoteLockGuard,
    lane: Lane,
    worker_cap: u8,
    whizzlerd: PathBuf,
    mark: String,
    birth_env: Vec<(OsString, OsString)>,
    preload_dir: Option<PathBuf>,
}

#[cfg(unix)]
fn remove_stale_berth_files(files: &BerthFiles) {
    if files.rendezvous.exists() || files.badge.exists() {
        super::retire_worker(files);
    } else {
        let _ = std::fs::remove_file(super::warmed_marker_path(files));
    }
    let mut token = files.rendezvous.as_os_str().to_os_string();
    token.push(".token");
    let _ = std::fs::remove_file(PathBuf::from(token));
}

#[cfg(unix)]
fn run_zygote_boot(
    task: ZygoteBootTask,
    cancel: Arc<AtomicBool>,
    child_pid: Arc<AtomicU32>,
    pid_gate: Arc<Mutex<()>>,
) {
    if cancel.load(Ordering::Acquire) {
        return;
    }
    let rendezvous_dir = task.rendezvous_dir.clone();
    let order: Vec<u8> = (0..task.worker_cap).collect();
    let (live, cold) = berth::partition_berths(&task.home, task.lane, &order, &task.mark);
    let needed = usize::from(task.worker_cap).saturating_sub(live.len());
    if needed == 0 || cancel.load(Ordering::Acquire) {
        return;
    }
    let mut holds: Vec<(BerthFiles, Option<BerthHold>)> = Vec::with_capacity(needed);
    for berth_idx in cold {
        if holds.len() >= needed || cancel.load(Ordering::Acquire) {
            break;
        }
        if let Some(hold) = berth::take_berth(&task.home, task.lane, &[berth_idx]) {
            if berth::berth_has_live_worker(&hold.files, &task.mark) {
                drop(hold);
                continue;
            }
            remove_stale_berth_files(&hold.files);
            let files = hold.files.clone();
            holds.push((files, Some(hold)));
        }
    }
    if holds.is_empty() || cancel.load(Ordering::Acquire) {
        return;
    }

    let target_files: Vec<BerthFiles> = holds.iter().map(|(f, _)| f.clone()).collect();
    let args = build_zygote_args(task.preload_dir.as_deref(), &target_files);
    let mut cmd = std::process::Command::new(&task.whizzlerd);
    cmd.args(&args)
        .env_clear()
        .envs(task.birth_env.iter().map(|(k, v)| (k, v)))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .current_dir(&rendezvous_dir);
    launch::detach(&mut cmd);

    let Ok(mut child) = cmd.spawn() else {
        return;
    };
    let cancelled = {
        let _guard = pid_gate.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.load(Ordering::SeqCst) {
            true
        } else {
            child_pid.store(child.id(), Ordering::SeqCst);
            false
        }
    };
    if cancelled {
        let _ = child.kill();
        let _ = child.wait();
        return;
    }

    let done_cleanly = if let Some(stdout) = child.stdout.take() {
        stream_zygote_stdout(stdout, &task.mark, &mut holds, &cancel, launch::READY_WAIT)
    } else {
        false
    };

    if !done_cleanly {
        let _ = child.kill();
    }
    {
        let _guard = pid_gate.lock().unwrap_or_else(|e| e.into_inner());
        child_pid.store(0, Ordering::SeqCst);
    }
    if done_cleanly {
        if crate::toolfacts::run::wait_bounded(&mut child, Duration::from_millis(500))
            .ok()
            .flatten()
            .is_none()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    } else {
        let _ = child.wait();
    }
    drop(holds);
}

#[cfg(unix)]
fn stream_zygote_stdout(
    mut stdout: std::process::ChildStdout,
    mark: &str,
    holds: &mut [(BerthFiles, Option<BerthHold>)],
    cancel: &AtomicBool,
    timeout: Duration,
) -> bool {
    use std::io::Read;
    use std::os::unix::io::AsRawFd;

    let fd = stdout.as_raw_fd();
    // SAFETY: setting O_NONBLOCK on our own pipe read end is sound.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }

    let deadline = Instant::now() + timeout;
    let mut pending = Vec::with_capacity(256);
    let mut chunk = [0u8; 4096];

    while !cancel.load(Ordering::Acquire) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let wait_ms = libc::c_int::try_from(remaining.min(ZYGOTE_POLL_SLICE).as_millis().max(1)).unwrap_or(50);
        let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        // SAFETY: `pfd` points to one valid `pollfd` struct with our open pipe `fd`.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, wait_ms) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if rc == 0 {
            continue;
        }
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => {
                    if !pending.is_empty() {
                        let line = String::from_utf8_lossy(&pending);
                        if handle_zygote_line(&line, mark, holds) {
                            return true;
                        }
                    }
                    return false;
                }
                Ok(n) => {
                    if pending.len() + n > MAX_ZYGOTE_LINE_BYTES {
                        return false;
                    }
                    pending.extend_from_slice(&chunk[..n]);
                    while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                        let line_bytes: Vec<u8> = pending.drain(..=pos).collect();
                        let line = String::from_utf8_lossy(&line_bytes);
                        if handle_zygote_line(&line, mark, holds) {
                            return true;
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
            return false;
        }
    }
    false
}

#[cfg(unix)]
fn handle_zygote_line(
    line: &str,
    mark: &str,
    holds: &mut [(BerthFiles, Option<BerthHold>)],
) -> bool {
    match parse_zygote_line(line) {
        Some(ZygoteEvent::Ok { idx, pid }) => {
            if let Some((files, hold_slot)) = holds.get_mut(idx)
                && let Some(hold) = hold_slot.take()
            {
                let _ = whizzler_depot::swap_in_owner_note(
                    &files.badge,
                    berth::badge_text(mark, pid).as_bytes(),
                );
                drop(hold);
            }
            false
        }
        Some(ZygoteEvent::Err { idx, .. }) => {
            if let Some((_, hold_slot)) = holds.get_mut(idx) {
                let _ = hold_slot.take();
            }
            false
        }
        Some(ZygoteEvent::Done { .. }) => true,
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::knobs::Knobs;
    use crate::seams::CpuBudget;
    use crate::voice::Voice;

    fn test_ctx(home: &Path, knobs: Knobs) -> Ctx {
        Ctx {
            voice: Voice::new(false),
            knobs,
            home: home.to_path_buf(),
            cwd: home.to_path_buf(),
            self_exe: home.join("bin/whizzler"),
            toolchain_arg: None,
        }
    }

    fn test_plan(home: &Path, plugin: Option<PathBuf>, mut env: ConductorEnv) -> BuildPlan {
        if let Some(p) = &plugin {
            env.set(names::GEN_DYLIB, p);
        }
        BuildPlan {
            ctx_cwd: home.to_path_buf(),
            cargo: PathBuf::from("/tc/bin/cargo"),
            rustc: PathBuf::from("/tc/bin/rustc"),
            toolchain: "1.101.0".into(),
            compiler_banner: "rustc 1.101.0".into(),
            host: "aarch64-apple-darwin".into(),
            targets: vec!["aarch64-apple-darwin".into()],
            profile: "dev".into(),
            yard: home.join("target"),
            shelf: home.join("target/debug"),
            yard_is_scratch: false,
            setup_print: "setup".into(),
            engine_id: "whizzler-v2:test".into(),
            plugin,
            nightly_ok: false,
            cargo_words: vec![OsString::from("build")],
            subcommand: "build".into(),
            env,
            depot: None,
        }
    }

    fn test_pick(sysroot: &Path) -> ToolchainPick {
        ToolchainPick {
            name: Some("1.101.0".into()),
            source: "default".into(),
            toolchain_file: None,
            cargo: sysroot.join("bin/cargo"),
            rustc: sysroot.join("bin/rustc"),
            rustdoc: sysroot.join("bin/rustdoc"),
            sysroot: sysroot.to_path_buf(),
            compiler_banner: "rustc 1.101.0".into(),
            release: "1.101.0".into(),
            commit: None,
            host: "aarch64-apple-darwin".into(),
            nightly: false,
        }
    }

    fn test_cpu(frontend_threads: u32) -> CpuPlan {
        CpuPlan {
            budget: CpuBudget::Adaptive,
            logical_cores: 8,
            seats: 8,
            jobs: 8,
            frontend_threads,
            backend_threads: 0,
            qos_clamp: false,
            attended: true,
            on_battery: false,
        }
    }

    #[test]
    fn zygote_args_set_idle_tiers_and_optional_preload_dir() {
        let mk = |berth: u8| BerthFiles {
            lane: Lane::Many,
            berth,
            rendezvous: PathBuf::from(format!("/tmp/rv/many-{berth:02}.rv")),
            hold: PathBuf::from(format!("/tmp/crew/many-{berth:02}.hold")),
            badge: PathBuf::from(format!("/tmp/crew/many-{berth:02}.badge")),
        };
        let targets = [mk(0), mk(7), mk(8), mk(13)];
        assert_eq!(idle_secs_for_berth(0), launch::IDLE_SECS);
        assert_eq!(idle_secs_for_berth(7), launch::IDLE_SECS);
        assert_eq!(idle_secs_for_berth(8), launch::SURPLUS_IDLE_SECS);
        assert_eq!(idle_secs_for_berth(13), launch::SURPLUS_IDLE_SECS);

        let with_preload: Vec<String> = build_zygote_args(Some(Path::new("/sys/lib/rustlib/host/lib")), &targets)
            .into_iter()
            .map(|s| s.into_string().unwrap())
            .collect();
        assert_eq!(
            with_preload,
            vec![
                "--zygote",
                "--preload-dir",
                "/sys/lib/rustlib/host/lib",
                "--spawn", "/tmp/rv/many-00.rv", "300",
                "--spawn", "/tmp/rv/many-07.rv", "300",
                "--spawn", "/tmp/rv/many-08.rv", "30",
                "--spawn", "/tmp/rv/many-13.rv", "30",
            ]
        );

        let without_preload: Vec<String> = build_zygote_args(None, &targets[..1])
            .into_iter()
            .map(|s| s.into_string().unwrap())
            .collect();
        assert_eq!(without_preload, vec!["--zygote", "--spawn", "/tmp/rv/many-00.rv", "300"]);

        let scratch = crate::chores::burrow::scratch_den("zygote-preload");
        let pick = test_pick(&scratch);
        assert_eq!(resolve_preload_dir(&pick), None);
        let expected = scratch.join("lib/rustlib/aarch64-apple-darwin/lib");
        std::fs::create_dir_all(&expected).unwrap();
        assert_eq!(resolve_preload_dir(&pick), Some(expected));
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn zygote_parse_line_handles_ok_err_done_and_fails_closed() {
        assert_eq!(parse_zygote_line("OK 0 12345\n"), Some(ZygoteEvent::Ok { idx: 0, pid: 12345 }));
        assert_eq!(parse_zygote_line("OK 7 99999"), Some(ZygoteEvent::Ok { idx: 7, pid: 99999 }));
        assert_eq!(
            parse_zygote_line("ERR 2 bind failed: address in use\n"),
            Some(ZygoteEvent::Err { idx: 2, reason: "bind failed: address in use".into() })
        );
        assert_eq!(parse_zygote_line("DONE 6 2\n"), Some(ZygoteEvent::Done { ok_count: 6, err_count: 2 }));
        for bad in [
            "",
            "   ",
            "READY",
            "OK",
            "OK 0",
            "OK 0 0",
            "OK 0 1",
            "OK -1 42",
            "OK 0 42 extra",
            "ERR",
            "ERR 1",
            "ERR 1   ",
            "ERR x reason",
            "DONE",
            "DONE 1",
            "DONE 1 2 3",
            "DONE a b",
            "GARBAGE",
        ] {
            assert_eq!(parse_zygote_line(bad), None, "must fail closed on {bad:?}");
        }
    }

    #[test]
    fn zygote_lane_selection_matches_zthreads_overrides() {
        let empty = ConductorEnv::default();
        assert_eq!(lane_for_cold_build(&empty, &test_cpu(2)), Lane::Many);
        assert_eq!(lane_for_cold_build(&empty, &test_cpu(1)), Lane::One);
        let fe_one = ConductorEnv::from_text_pairs(&[(names::CPU_FRONTEND, "1")]);
        assert_eq!(lane_for_cold_build(&fe_one, &test_cpu(4)), Lane::One);
        let clamped_one = ConductorEnv::from_text_pairs(&[(names::CPU_ZTHREADS, "1")]);
        assert_eq!(lane_for_cold_build(&clamped_one, &test_cpu(4)), Lane::One);
        let bootstrap_off = ConductorEnv::from_text_pairs(&[(names::RUSTC_BOOTSTRAP, "-1")]);
        assert_eq!(lane_for_cold_build(&bootstrap_off, &test_cpu(4)), Lane::One);
        let rt_four = ConductorEnv::from_text_pairs(&[
            (names::CPU_FRONTEND, "1"),
            (crate::rustcwrap::inject::RUSTC_THREADS_ENV, "4"),
        ]);
        assert_eq!(lane_for_cold_build(&rt_four, &test_cpu(1)), Lane::Many);
        let rf_many = ConductorEnv::from_text_pairs(&[
            (names::CPU_ZTHREADS, "1"),
            ("RUSTFLAGS", "-C debuginfo=1 -Zthreads=3"),
        ]);
        assert_eq!(lane_for_cold_build(&rf_many, &test_cpu(1)), Lane::Many);
        let rf_one = ConductorEnv::from_text_pairs(&[
            (names::CPU_ZTHREADS, "3"),
            (names::CARGO_ENCODED_RUSTFLAGS, "-Z\x1fthreads=1"),
        ]);
        assert_eq!(lane_for_cold_build(&rf_one, &test_cpu(3)), Lane::One);
    }

    #[test]
    fn zygote_gating_respects_profile_knobs_and_env() {
        let home = PathBuf::from("/tmp/wz-zygote-gate-nonexistent");
        let plugin = Some(home.join("backend/plugin.so"));
        let pick = test_pick(&home);
        let cpu = test_cpu(2);
        let ctx = test_ctx(&home, Knobs::default());
        let plan = test_plan(&home, plugin.clone(), ConductorEnv::default());

        // Public entry point stays gated off during `cargo test`.
        assert!(maybe_start_cold_zygote(&ctx, &plan, &pick, true, false, &cpu).is_none());
        assert!(!zygote_gate_allows(&ctx, &plan, true, false, false));

        // On non-Linux Unix (macOS), cold debug passes by default; on Linux it requires explicit opt-in.
        assert_eq!(zygote_gate_allows_on(&ctx, &plan, true, false, true, false), cfg!(unix));
        assert!(!zygote_gate_allows_on(&ctx, &plan, true, false, true, true));
        let linux_forced = test_plan(&home, plugin.clone(), ConductorEnv::from_text_pairs(&[(names::POOL_COLD, "1")]));
        assert_eq!(zygote_gate_allows_on(&ctx, &linux_forced, true, false, true, true), cfg!(unix));
        // Non-codegen errand (`whizzler check` strips GEN_DYLIB even when plugin is present) -> None.
        let mut check_plan = test_plan(&home, plugin.clone(), ConductorEnv::default());
        check_plan.env.remove(names::GEN_DYLIB);
        assert!(!zygote_gate_allows(&ctx, &check_plan, true, false, true));
        // Empty WHIZZLER_CACHE_DIR="" must stay None in effective_cache_dir (matching pool/mod.rs).
        let empty_cache_env = ConductorEnv::from_text_pairs(&[(names::CACHE_DIR, "")]);
        assert_eq!(super::super::effective_cache_dir(&empty_cache_env, Some(&home)), None);
        assert!(super::super::effective_cache_dir(&ConductorEnv::default(), Some(&home)).is_some());

        // CrewIdentity::badge_mark canonicalizes WHIZZLER_CORE_LIB so symlinked/non-canonical
        // paths (e.g. /tmp vs /private/tmp on macOS) produce identical marks.
        #[cfg(unix)]
        {
            let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "zygote-core-canon");
            let real = dir.join("libwhizzler_core.dylib");
            let link = dir.join("link_core.dylib");
            std::fs::write(&real, b"core").unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let id_real = CrewIdentity {
                whizzlerd: &real,
                plugin: &real,
                engine_id: "eng",
                claimed_root: None,
                generic_cache: None,
                cache_dir: None,
                core_lib: Some(real.as_os_str()),
            };
            let id_link = CrewIdentity { core_lib: Some(link.as_os_str()), ..id_real };
            assert_eq!(id_real.badge_mark(), id_link.badge_mark());
            // Stale badge without socket must NOT count as a live worker (prevents skipping cleanup).
            let f = crate::poolmap::berth_files(&dir, Lane::Many, 0);
            std::fs::create_dir_all(f.badge.parent().unwrap()).unwrap();
            std::fs::write(&f.badge, berth::badge_text(&id_real.badge_mark(), std::process::id())).unwrap();
            assert!(!berth::berth_has_live_worker(&f, &id_real.badge_mark()));
            let _ = std::fs::remove_dir_all(&dir);
        }
        // Release -> None.
        assert!(!zygote_gate_allows(&ctx, &plan, true, true, true));
        assert!(maybe_start_cold_zygote_inner(&ctx, &plan, &pick, true, true, &cpu, true).is_none());
        // Warm (!cold) -> None.
        assert!(!zygote_gate_allows(&ctx, &plan, false, false, true));
        assert!(maybe_start_cold_zygote_inner(&ctx, &plan, &pick, false, false, &cpu, true).is_none());
        // Missing plugin -> None.
        let no_plugin = test_plan(&home, None, ConductorEnv::default());
        assert!(!zygote_gate_allows(&ctx, &no_plugin, true, false, true));
        assert!(maybe_start_cold_zygote_inner(&ctx, &no_plugin, &pick, true, false, &cpu, true).is_none());
        // WHIZZLER_POOL_OFF -> None.
        let pool_off = test_ctx(&home, Knobs { pool_off: true, ..Knobs::default() });
        assert!(!zygote_gate_allows(&pool_off, &plan, true, false, true));
        assert!(maybe_start_cold_zygote_inner(&pool_off, &plan, &pick, true, false, &cpu, true).is_none());
        // WHIZZLER_ZYGOTE_OFF -> None.
        let zygote_off = test_ctx(&home, Knobs { zygote_off: true, ..Knobs::default() });
        assert!(!zygote_gate_allows(&zygote_off, &plan, true, false, true));
        assert!(maybe_start_cold_zygote_inner(&zygote_off, &plan, &pick, true, false, &cpu, true).is_none());
        // WHIZZLER_POOL_COLD=0 -> None.
        let cold_off = test_plan(&home, plugin, ConductorEnv::from_text_pairs(&[(names::POOL_COLD, "0")]));
        assert!(!zygote_gate_allows(&ctx, &cold_off, true, false, true));
        assert!(maybe_start_cold_zygote_inner(&ctx, &cold_off, &pick, true, false, &cpu, true).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn zygote_boot_lock_tracks_in_flight_and_cold_claim_waits() {
        let home = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "zygote-lock");
        berth::ready_quarters(&home).unwrap();
        assert!(!is_boot_in_flight(&home, Lane::Many));
        assert!(!zygote_lock_path(&home, Lane::Many).exists(), "probe must not create lock file");

        let guard = ZygoteLockGuard::try_acquire(&home, Lane::Many).expect("acquire zygote lock");
        assert!(is_boot_in_flight(&home, Lane::Many));
        assert!(!is_boot_in_flight(&home, Lane::One));
        assert!(ZygoteLockGuard::try_acquire(&home, Lane::Many).is_none(), "lock is exclusive");

        // While the boot lock is held, `claim_cold_live_berth` waits and claims a worker
        // as soon as it becomes live instead of failing immediately.
        let mark = "a".repeat(64);
        let home_bg = home.clone();
        let mark_bg = mark.clone();
        let publisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            let f0 = crate::poolmap::berth_files(&home_bg, Lane::Many, 0);
            std::fs::write(&f0.rendezvous, b"").unwrap();
            std::fs::write(&f0.badge, berth::badge_text(&mark_bg, std::process::id())).unwrap();
        });
        let hold = super::super::claim_cold_live_berth(&home, Lane::Many, &[0, 1], &mark)
            .expect("claimed worker unlocked mid-boot");
        publisher.join().unwrap();
        assert_eq!(hold.files.berth, 0);
        assert!(hold.verified_live);

        drop(hold);
        drop(guard);
        assert!(!is_boot_in_flight(&home, Lane::Many));
        let _ = std::fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn zygote_stand_in_writes_badges_unlocks_berths_and_cancels_cleanly() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "zygote-e2e");
        let home = dir.join("home");
        let bin = home.join("bin");
        let backend = home.join("backend");
        let sysroot = dir.join("sysroot");
        let preload = sysroot.join("lib/rustlib/aarch64-apple-darwin/lib");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&backend).unwrap();
        std::fs::create_dir_all(&preload).unwrap();

        let plugin = backend.join(crate::toolfacts::plugin_file::v2_dylib_leaf());
        std::fs::write(&plugin, b"fake-plugin").unwrap();
        let args_file = dir.join("seen_args.txt");
        let whizzlerd = bin.join("whizzlerd-v2");
        let pid = std::process::id();
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nrv=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--spawn\" ] && [ $# -ge 3 ] && [ -z \"$rv\" ]; then\n    rv=\"$2\"\n    shift 3\n  else\n    shift\n  fi\ndone\n[ -n \"$rv\" ] && : > \"$rv\"\nprintf 'OK 0 {pid}\\nERR 1 simulated failure\\nDONE 1 1\\n'\n",
            args_file.display()
        );
        std::fs::write(&whizzlerd, script).unwrap();
        std::fs::set_permissions(&whizzlerd, std::fs::Permissions::from_mode(0o755)).unwrap();

        let ctx = test_ctx(&home, Knobs { pool_size: Some(2), ..Knobs::default() });
        let plan = test_plan(&home, Some(plugin.clone()), ConductorEnv::default());
        let pick = test_pick(&sysroot);
        let cpu = test_cpu(2);

        let handle = maybe_start_cold_zygote_inner(&ctx, &plan, &pick, true, false, &cpu, true)
            .expect("zygote boot started");
        handle.finish_for_test();
        assert!(!is_boot_in_flight(&home, Lane::Many));

        let seen: Vec<String> = std::fs::read_to_string(&args_file)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        let f0 = crate::poolmap::berth_files(&home, Lane::Many, 0);
        let f1 = crate::poolmap::berth_files(&home, Lane::Many, 1);
        assert_eq!(
            seen,
            vec![
                "--zygote".to_string(),
                "--preload-dir".to_string(),
                preload.to_string_lossy().into_owned(),
                "--spawn".to_string(),
                f0.rendezvous.to_string_lossy().into_owned(),
                "300".to_string(),
                "--spawn".to_string(),
                f1.rendezvous.to_string_lossy().into_owned(),
                "300".to_string(),
            ]
        );

        let expected_mark = CrewIdentity {
            whizzlerd: &whizzlerd,
            plugin: &plugin,
            engine_id: &plan.engine_id,
            claimed_root: None,
            generic_cache: None,
            cache_dir: None,
            core_lib: None,
        }
        .badge_mark();
        assert_eq!(berth::badge_fingerprint(&f0.badge).as_deref(), Some(expected_mark.as_str()));
        assert_eq!(crate::poolmap::badge_pid(&f0.badge), Some(pid));
        assert!(!f1.badge.exists(), "ERR berth must not receive a badge");
        let h0 = berth::try_claim_live_or_partition(&home, Lane::Many, &[0, 1], &expected_mark)
            .expect("OK berth must be unlocked and live");
        assert_eq!(h0.files.berth, 0);
        let h1 = berth::take_berth(&home, Lane::Many, &[1]).expect("ERR berth must be unlocked");
        drop((h0, h1));

        // Verify Drop cancels a slow Zygote promptly without hanging.
        std::fs::write(&whizzlerd, "#!/bin/sh\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&whizzlerd, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cpu_one = test_cpu(1);
        let slow = maybe_start_cold_zygote_inner(&ctx, &plan, &pick, true, false, &cpu_one, true)
            .expect("slow zygote started");
        let wait_started = Instant::now();
        while !is_boot_in_flight(&home, Lane::One) && wait_started.elapsed() < Duration::from_millis(500) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let drop_started = Instant::now();
        drop(slow);
        assert!(drop_started.elapsed() < Duration::from_secs(2), "Drop must cancel promptly");
        assert!(!is_boot_in_flight(&home, Lane::One));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
