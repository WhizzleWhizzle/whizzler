//! The whizzlerd compile pool client (§3.3): lanes, berths, crate affinity, worker
//! identity (including the claimed depot root, D10.1), spawning, framing and streaming.
//!
//! Every pool failure is `NotHandled`, so the caller runs rustc; output a failed worker
//! already streamed is never repeated into Cargo's JSON stream (see [`encore`]).

pub mod berth;
pub mod encore;
pub mod launch;
pub mod wire;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::{CargoRun, CompileAsk, Ctx, DiagSink, JournalEntry, PoolVerdict, RunJournal};
use berth::{
    CrewIdentity, affinity_key, badge_fingerprint, badge_text, berth_count, berth_order, lane_for,
    partition_berths, take_from_partition,
};
use wire::{CrewLine, CrewOrder, FrameVerdict};

/// Connect timeout for a running worker.
const REACH_TIMEOUT: Duration = Duration::from_secs(2);
/// Warm workers retained per lane when all builds finish (keeps single-edit and 4-way
/// parallel worktree edits hot with zero cold-spawn penalty while releasing burst workers).
pub const WARM_RESERVE_BERTHS: usize = 4;

/// What the pool did with the last compile of this process (the wrapper runs one unit).
#[derive(Clone, Debug, PartialEq)]
pub struct ServedUnit {
    pub delta_rlib: Option<PathBuf>,
    pub delta_hit: bool,
    pub exit: i32,
    pub started: SystemTime,
}

static LAST_SERVED: Mutex<Option<ServedUnit>> = Mutex::new(None);

/// The pool's record of the unit this process compiled, if the pool compiled it.
pub fn last_served() -> Option<ServedUnit> {
    LAST_SERVED.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

fn note_served(unit: ServedUnit) {
    *LAST_SERVED.lock().unwrap_or_else(|p| p.into_inner()) = Some(unit);
}

/// Everything one pool request needs besides the rustc arguments.
pub struct CrewJob<'a> {
    pub home: &'a Path,
    pub self_exe: &'a Path,
    pub explicit_exe: Option<&'a Path>,
    pub berths: Option<u32>,
    pub rustc: &'a Path,
    pub engine_id: &'a str,
    pub plugin: &'a Path,
    pub claimed_root: Option<&'a Path>,
    pub krate: &'a str,
    pub env: &'a ConductorEnv,
    pub order: CrewOrder,
}

/// Why a request was not served.
#[derive(Debug, PartialEq)]
pub enum CrewRefusal {
    /// Nothing reached the sink: the caller may compile some other way.
    Untouched(String),
    /// The daemon could not be started or reached (recorded as `nodaemon`).
    NoDaemon(String),
}

fn read_ram_cache_mb(env: &ConductorEnv) -> Option<usize> {
    let raw = env.text(names::RAM_CACHE_MB)?.trim();
    raw.parse::<usize>().ok().filter(|mb| *mb > 0)
}

/// Offers one compile to the pool; `NotHandled` means the caller spawns rustc.
pub fn compile(ask: &CompileAsk<'_>, sink: &mut dyn DiagSink) -> PoolVerdict {
    if !crew_permitted() {
        return PoolVerdict::NotHandled;
    }
    let home = whizzler_depot::home_base();
    let self_exe = std::env::current_exe().and_then(std::fs::canonicalize).unwrap_or_default();
    // The pool knobs are the binary's own: they never reach the compiler's environment
    // (§3.2.4), so they come from this process.
    let knobs = crate::envplan::knobs::Knobs::read(&ConductorEnv::inherit());
    if ask.changed_files.is_empty() {
        let started = SystemTime::now();
        if let Some((artifact, verdict)) = crate::hotedit::try_in_cargo_exe_splice(ask, &home, &self_exe, &knobs, sink) {
            note_served(ServedUnit { delta_rlib: Some(artifact), delta_hit: true, exit: 0, started });
            crate::hotedit::record_unit_activity(crate::hotedit::UnitActivity::Delta);
            return verdict;
        }
    }
    let shaped = crate::hotedit::shape_request(ask);
    let ram_cache_mb = read_ram_cache_mb(&shaped.env);
    let force_vault = std::env::var_os("WHIZZLER_FORCE_PRUNE_VAULT").is_some_and(|v| v == "1");
    let order = CrewOrder {
        cwd: ask.cwd.to_path_buf(),
        args: shaped.args,
        env: crew_env(&shaped.env),
        delta_rlib: shaped.delta_rlib.clone(),
        changed_files: ask.changed_files.to_vec(),
        prune_untouched: ask.prune_untouched && (!ask.changed_files.is_empty() || force_vault),
        strip_incremental: None,
        prewarm: false,
        ram_cache_mb,
    };
    let claimed = ask.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
    let job = CrewJob {
        home: &home,
        self_exe: &self_exe,
        explicit_exe: knobs.pool_exe.as_deref(),
        berths: knobs.pool_size,
        rustc: ask.rustc,
        engine_id: ask.engine_id,
        plugin: ask.plugin,
        claimed_root: claimed.as_deref(),
        krate: ask.affinity,
        env: &shaped.env,
        order,
    };
    let started = SystemTime::now();
    match run_job(&job, sink) {
        Ok(reply) => {
            if reply.delta_hit
                && reply.exit_code == 0
                && let Some(artifact) = shaped.delta_rlib.as_deref()
            {
                crate::hotedit::settle_delta_hit(artifact);
            }
            let activity = if reply.delta_hit && reply.exit_code == 0 {
                crate::hotedit::UnitActivity::Delta
            } else {
                crate::hotedit::UnitActivity::Full
            };
            crate::hotedit::record_unit_activity(activity);
            note_served(ServedUnit { delta_rlib: shaped.delta_rlib, delta_hit: reply.delta_hit, exit: reply.exit_code, started });
            PoolVerdict::Done { exit: reply.exit_code, compile_ms: reply.compile_ms, delta_hit: reply.delta_hit }
        }
        Err(Some(why)) => {
            if let Some(log) = RunJournal::read_from_env() {
                log.append(&JournalEntry::NoDaemon { reason: &why });
            }
            PoolVerdict::NotHandled
        }
        Err(None) => PoolVerdict::NotHandled,
    }
}

/// The reply of a served request, or why it was not served (`Some` = daemon unavailable).
///
/// An `Err` after output reached the sink means the worker failed part-way (a pool
/// failure, never a compile result): the caller compiles the unit again and must not
/// repeat what was already shown (see [`encore`]).
pub type CrewOutcome = Result<wire::CrewReply, Option<String>>;

/// Further attempts, each on a freshly started worker, for a unit whose worker failed
/// after an output file was announced to Cargo.
const REVIVAL_COUNT: usize = 4;

/// Whether this process may use the pool at all (`WHIZZLER_POOL_OFF` is not set).
/// [`run_job`] checks it, so every caller that would start or reach a worker does.
pub fn crew_permitted() -> bool {
    !crate::envplan::knobs::Knobs::read(&ConductorEnv::inherit()).pool_off
}

/// Runs one request on a berth of the right lane. A reply of 101 with nothing
/// streamed (lane mismatch, setup failure) counts as not served.
///
/// A worker that dies, closes the stream early or breaks the protocol never yields an
/// exit code: when nothing reached Cargo, or nothing announced an output file yet, the
/// result is `Err` and the caller compiles the unit directly with rustc. Once an
/// `artifact` notification went out, Cargo may already be compiling dependents against
/// that metadata; whizzlerd's in-process backend gives the crate another hash (SVH) than
/// `rustc -Zcodegen-backend` would, so the unit is first compiled again on a fresh
/// worker of the same backend (output already shown is not repeated), and only after
/// [`REVIVAL_COUNT`] more failures is it handed back for the direct run.
pub fn run_job(job: &CrewJob<'_>, sink: &mut dyn DiagSink) -> CrewOutcome {
    if !crew_permitted() {
        return Err(None);
    }
    let Some(mut daemon) = muster_daemon(job) else { return Err(None) };
    berth::ready_quarters(job.home).map_err(Some)?;
    let lane = lane_for(&job.order.args);
    let active_seats = job.env.text(names::SLOT_COUNT).and_then(|raw| {
        let parsed = raw.trim().parse::<usize>().ok()?;
        (parsed > 0).then_some(parsed)
    });
    let host_cpus = std::thread::available_parallelism().map(std::num::NonZeroUsize::get).ok();
    let count = berth_count(job.berths, host_cpus, active_seats);
    let key = affinity_key(job.krate, &job.order.args, job.order.delta_rlib.as_deref());
    let mark_for = |(whizzlerd, loaded): &(PathBuf, PathBuf)| {
        CrewIdentity {
            whizzlerd,
            plugin: loaded,
            engine_id: job.engine_id,
            claimed_root: job.claimed_root,
            generic_cache: job.env.present_value(names::GENERIC_CACHE),
            cache_dir: job.env.present_value(names::CACHE_DIR),
        }
        .badge_mark()
    };
    let mut mark = mark_for(&daemon);
    let order = berth_order(&key, count);
    let (live, cold) = partition_berths(job.home, lane, &order, &mark);
    let active_builds = crate::budget::SeatBoard::active_build_count(job.home).max(1);
    let live_wait = live_berth_wait_for(job, active_builds, live.len(), usize::from(count));
    let busy_wait = if job.order.prewarm { Duration::ZERO } else { Duration::from_millis(1000) };
    let Some(hold) = take_from_partition(job.home, lane, &order, &live, &cold, live_wait, busy_wait, active_builds) else {
        return Err(None);
    };
    let files = &hold.files;
    let request = job.order.render_line();
    let mut guard = encore::EncoreGuard::new(sink);
    let mut revivals = 0;
    loop {
        let (whizzlerd, _) = &daemon;
        let known = if revivals == 0 { reach_known_worker(files, &mark) } else { None };
        let reached = match known {
            Some(line) => Ok(line),
            None => {
                if files.rendezvous.exists() || files.badge.exists() {
                    retire_worker(files);
                }
                summon_worker(job, files, whizzlerd, &mark, count)
            }
        };
        let (line, verdict) = match reached {
            Ok(mut line) => {
                line.wait_cap(None);
                let verdict = match line.send_bytes(request.as_bytes()) {
                    Ok(()) => wire::pump_frames(&mut line, &mut guard),
                    Err(e) => FrameVerdict::Broken { streamed: false, closed: true, why: format!("the request could not be sent ({e})") },
                };
                (Some(line), verdict)
            }
            // Nothing has reached Cargo yet: the daemon is unavailable.
            Err(why) if revivals == 0 => return Err(why),
            // A replacement that could not start (or was killed at once) is one more failed attempt.
            Err(why) => (None, FrameVerdict::Broken { streamed: false, closed: true, why: why.unwrap_or_default() }),
        };
        let closed = match verdict {
            FrameVerdict::Replied { reply, .. } => {
                if !guard.shown_any() && (reply.exit_code == 101 || (reply.exit_code == 2 && !reply.ok)) {
                    return Err(None);
                }
                return Ok(reply);
            }
            FrameVerdict::Broken { closed, .. } => closed,
        };
        // A pool failure: make sure that worker is gone and the next request starts another.
        drop(line);
        quell_worker(files, closed);
        let _ = std::fs::remove_file(&files.rendezvous);
        if !guard.announced() || revivals == REVIVAL_COUNT {
            return Err(None);
        }
        revivals += 1;
        guard.rearm();
        // `kit deploy` may have replaced whizzlerd or the plugin meanwhile.
        daemon = muster_daemon(job).ok_or(None)?;
        mark = mark_for(&daemon);
    }
}

/// How long a request waits for a busy live worker before cold-spawning a new
/// `whizzlerd-v2` (~400-550 ms wall / ~2 s CPU per cold spawn). Only prewarm returns
/// `Duration::ZERO`; delta edits wait 150 ms; concurrent waves (`active_builds >= 2`)
/// wait 80 ms to avoid spawn storms. Single cold (`TREE_FRESH`) builds still reuse any
/// immediately free live worker (via `take_from_partition`), but return `Duration::ZERO`
/// while `live_count < cold_cap` so workers 2..N ramp up in parallel instead of
/// serializing 80 ms per worker; once `live_count >= cold_cap`, they wait 80 ms.
fn live_berth_wait_for(job: &CrewJob<'_>, active_builds: usize, live_count: usize, cold_cap: usize) -> Duration {
    if job.order.prewarm {
        return Duration::ZERO;
    }
    if !job.order.changed_files.is_empty() {
        return Duration::from_millis(150);
    }
    if active_builds >= 2 {
        return Duration::from_millis(80);
    }
    if job.env.get(names::TREE_FRESH).is_some() && live_count >= cold_cap {
        return Duration::from_millis(80);
    }
    Duration::ZERO
}

/// The whizzlerd to use and the plugin it loads, when that plugin is this build's
/// backend (same file, or the same backend ID).
fn muster_daemon(job: &CrewJob<'_>) -> Option<(PathBuf, PathBuf)> {
    let whizzlerd = launch::seek_whizzlerd(job.explicit_exe, job.self_exe, job.home)?;
    let loaded = launch::plugin_loaded_by(&whizzlerd)?;
    let same_file = loaded.as_path() == job.plugin
        || std::fs::canonicalize(&loaded).ok() == std::fs::canonicalize(job.plugin).ok();
    if !same_file && crate::toolchain::engine_id_of(&loaded, job.home).as_deref() != Some(job.engine_id) {
        return None;
    }
    Some((whizzlerd, loaded))
}

/// Per-worker `WHIZZLER_RMETA_CACHE_MB` budget (384 MiB shared across active berths,
/// clamped to `[16, 64]` MiB; always `>= 1` because `WzBackendEnv::parse` rejects `0`).
fn dynamic_rmeta_cache_mb(berth_count: u8) -> u32 {
    (384u32 / u32::from(berth_count.max(1))).clamp(16, 64)
}

/// Per-worker `WHIZZLER_WORKER_SOFT_RSS_MB` budget (2880 MiB aggregate soft target
/// across active berths, clamped to `[360, 640]` MiB) so workers keep `GLOBAL_RMETA_CACHE`
/// warm across normal compiles and rely on macOS `malloc_zone_pressure_relief` first.
fn dynamic_worker_soft_rss_mb(berth_count: u8) -> u32 {
    (2880u32 / u32::from(berth_count.max(1))).clamp(360, 640)
}

/// Per-worker `WHIZZLER_WORKER_MAX_RSS_MB` budget (4608 MiB aggregate hard ceiling
/// across active berths, clamped to `[576, 1024]` MiB) so single-crate working sets
/// never cause recycle thrashing while leaked/runaway workers still recycle cleanly.
fn dynamic_worker_max_rss_mb(berth_count: u8) -> u32 {
    (4608u32 / u32::from(berth_count.max(1))).clamp(576, 1024)
}

fn inject_default_env(env: &mut Vec<(std::ffi::OsString, std::ffi::OsString)>, name: &str, value: u32) {
    let has_value = env.iter().any(|(k, v)| {
        crate::envplan::child::names_match(k.as_os_str(), std::ffi::OsStr::new(name)) && !v.is_empty()
    });
    if !has_value {
        env.retain(|(k, _)| {
            !crate::envplan::child::names_match(k.as_os_str(), std::ffi::OsStr::new(name))
        });
        env.push((std::ffi::OsString::from(name), std::ffi::OsString::from(value.to_string())));
    }
}

/// Starts a worker on the held berth, writes its badge and connects.
fn summon_worker(
    job: &CrewJob<'_>,
    files: &crate::poolmap::BerthFiles,
    whizzlerd: &Path,
    mark: &str,
    berth_count: u8,
) -> Result<CrewLine, Option<String>> {
    let mut env = launch::worker_birth_env_with_sysroot(job.env, job.home, job.rustc.parent(), None);
    inject_default_env(&mut env, names::RMETA_CACHE_MB, dynamic_rmeta_cache_mb(berth_count));
    inject_default_env(&mut env, names::WORKER_SOFT_RSS_MB, dynamic_worker_soft_rss_mb(berth_count));
    inject_default_env(&mut env, names::WORKER_MAX_RSS_MB, dynamic_worker_max_rss_mb(berth_count));
    // Ensure mimalloc inside `whizzlerd-v2` reads arena/purge defaults during early
    // `mi_process_init()` so `mi_collect(true)` immediately `munmap()`s empty compile arenas.
    inject_default_env(&mut env, "MIMALLOC_ARENA_RESERVE", 0);
    inject_default_env(&mut env, "MIMALLOC_DISALLOW_ARENA_ALLOC", 1);
    inject_default_env(&mut env, "MIMALLOC_PURGE_DELAY", 500);
    let idle_secs = if usize::from(files.berth) >= WARM_RESERVE_BERTHS {
        launch::SURPLUS_IDLE_SECS
    } else {
        launch::IDLE_SECS
    };
    let launched = launch::launch_worker_with_idle(whizzlerd, &files.rendezvous, &env, idle_secs).map_err(Some)?;
    let _ = whizzler_depot::swap_in_owner_note(&files.badge, badge_text(mark, launched.pid).as_bytes());
    CrewLine::reach(&files.rendezvous, REACH_TIMEOUT).map_err(|e| Some(format!("cannot reach the new worker ({e})")))
}

/// Retires idle surplus cold-burst workers beyond `keep_per_lane` once no builds are active,
/// keeping up to `keep_per_lane` warm workers per lane ready for subsequent incremental or
/// parallel edits. Never blocks on or disturbs a busy worker or an active concurrent build.
pub fn trim_surplus_idle_workers(home: &Path, keep_per_lane: usize) -> usize {
    if crate::budget::SeatBoard::active_build_count(home) > 0 {
        return 0;
    }
    let sightings = crate::poolmap::sight_crew(home);
    if sightings.len() <= keep_per_lane {
        return 0;
    }
    let mut by_lane: std::collections::BTreeMap<crate::poolmap::Lane, Vec<crate::poolmap::CrewSighting>> =
        std::collections::BTreeMap::new();
    for s in sightings {
        by_lane.entry(s.lane).or_default().push(s);
    }
    let mut retired = 0usize;
    for (lane, entries) in by_lane {
        if entries.len() <= keep_per_lane {
            continue;
        }
        let excess = entries.len() - keep_per_lane;
        let mut lane_retired = 0usize;
        // Prefer retiring higher-numbered burst berths first; only touch berths whose
        // non-blocking lock succeeds while no other build is active.
        let mut to_close: Vec<(berth::BerthHold, CrewLine)> = Vec::new();
        for s in entries.into_iter().rev() {
            if lane_retired + to_close.len() >= excess {
                break;
            }
            if crate::budget::SeatBoard::active_build_count(home) > 0 {
                break;
            }
            let Some(hold) = berth::take_berth(home, lane, &[s.berth]) else {
                continue;
            };
            if crate::budget::SeatBoard::active_build_count(home) > 0 {
                break;
            }
            if let Ok(mut line) = CrewLine::reach(&hold.files.rendezvous, Duration::from_millis(200)) {
                line.wait_cap(Some(Duration::from_millis(500)));
                if line.send_bytes(b"SHUTDOWN\n").is_ok() {
                    let _ = line.take_reply();
                    to_close.push((hold, line));
                    continue;
                }
            }
            let _ = std::fs::remove_file(&hold.files.rendezvous);
            let _ = std::fs::remove_file(&hold.files.badge);
            lane_retired += 1;
        }
        for (hold, mut line) in to_close {
            line.await_close();
            let _ = std::fs::remove_file(&hold.files.rendezvous);
            let _ = std::fs::remove_file(&hold.files.badge);
            lane_retired += 1;
        }
        retired += lane_retired;
    }
    retired
}

/// How long a worker that sent something unreadable gets to stop on its own once the
/// connection is closed (whizzlerd stops when its client hangs up) before it is killed.
#[cfg(unix)]
const QUELL_GRACE: Duration = Duration::from_secs(2);

/// Makes sure the berth's worker is gone before its unit is compiled again, so two
/// compiles never write the same outputs. A worker that closed the connection has died
/// (it is only reaped, when this process started it); one that sent something unreadable
/// was alive a moment ago and is killed if it does not stop.
#[cfg(unix)]
fn quell_worker(files: &crate::poolmap::BerthFiles, closed: bool) {
    let Some(pid) = crate::poolmap::badge_pid(&files.badge).and_then(|p| libc::pid_t::try_from(p).ok()) else { return };
    if pid <= 1 {
        return;
    }
    let deadline = std::time::Instant::now() + QUELL_GRACE;
    loop {
        let mut status: libc::c_int = 0;
        // SAFETY: plain syscalls on the pid recorded in this berth's private badge.
        let gone = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) == pid || libc::kill(pid, 0) != 0 };
        if gone || closed {
            return;
        }
        if std::time::Instant::now() >= deadline {
            // SAFETY: as above. The wait returns at once for a process this one did not
            // start, and right after the kill for one it did.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, &mut status, 0);
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Windows: closing the connection makes whizzlerd stop itself.
#[cfg(not(unix))]
fn quell_worker(_files: &crate::poolmap::BerthFiles, _closed: bool) {}

/// Connects to the berth's worker when its badge matches this build's identity.
fn reach_known_worker(files: &crate::poolmap::BerthFiles, mark: &str) -> Option<CrewLine> {
    if badge_fingerprint(&files.badge).as_deref() != Some(mark) {
        return None;
    }
    match CrewLine::reach(&files.rendezvous, REACH_TIMEOUT) {
        Ok(line) => Some(line),
        Err(_) => {
            let _ = std::fs::remove_file(&files.rendezvous);
            None
        }
    }
}

/// Stops whatever runs on a berth (SHUTDOWN, then wait for EOF) and removes its files.
fn retire_worker(files: &crate::poolmap::BerthFiles) {
    if let Ok(mut line) = CrewLine::reach(&files.rendezvous, REACH_TIMEOUT) {
        line.wait_cap(Some(crate::poolmap::HAIL_TIMEOUT));
        if line.send_bytes(b"SHUTDOWN\n").is_ok() {
            let _ = line.take_reply();
            line.await_close();
        }
    }
    let _ = std::fs::remove_file(&files.rendezvous);
    let _ = std::fs::remove_file(&files.badge);
}

/// The per-request environment: everything, minus the wrapper markers and the
/// jobserver (whizzlerd runs no jobserver).
pub fn crew_env(env: &ConductorEnv) -> Vec<(String, String)> {
    const DROPPED: [&str; 6] =
        [names::ROLE_WRAPPER, names::ROLE_RUSTDOC, names::RUSTC_WRAPPER, names::RUSTC_WORKSPACE_WRAPPER, names::CARGO_MAKEFLAGS, names::MAKEFLAGS];
    env.pairs()
        .into_iter()
        .filter(|(k, _)| !DROPPED.iter().any(|d| crate::envplan::child::names_match(k, std::ffi::OsStr::new(d))))
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

fn prewarm_allowed(pool_off: bool, run: &CargoRun) -> bool {
    !pool_off && !run.flags.uncached && run.flags.codegen != Some(crate::seams::Backend::Llvm)
}

/// Starts or warms workers between `live` rebuilds (D10.8: only `live` calls this,
/// with the root its builds claimed). Best effort, in the background.
pub fn prewarm(ctx: &Ctx, run: &CargoRun, claimed_root: Option<&Path>) {
    if !prewarm_allowed(ctx.knobs.pool_off, run) {
        return;
    }
    let Some(layout) = crate::toolfacts::cargo_layout::cargo_layout(&ctx.cwd, ctx.toolchain_arg.as_deref(), Duration::from_secs(10)) else {
        return;
    };
    let recipes = crate::hotedit::exe_recipes(&layout.yard.join("debug"));
    if recipes.is_empty() {
        return;
    }
    let home = ctx.home.clone();
    let self_exe = ctx.self_exe.clone();
    let explicit = ctx.knobs.pool_exe.clone();
    let berths = ctx.knobs.pool_size;
    let root = claimed_root.map(Path::to_path_buf);
    let _ = std::thread::Builder::new().name("wz-prewarm".into()).spawn(move || {
        for recipe in recipes {
            let Some(order) = recipe.prewarm_order() else { continue };
            let (Some(plugin), Some(engine)) = (recipe.plugin(), recipe.engine_id()) else { continue };
            let env = recipe.replay_env();
            let job = CrewJob {
                home: &home,
                self_exe: &self_exe,
                explicit_exe: explicit.as_deref(),
                berths,
                rustc: &recipe.rustc,
                engine_id: &engine,
                plugin: &plugin,
                claimed_root: root.as_deref(),
                krate: &recipe.krate,
                env: &env,
                order,
            };
            let _ = run_job(&job, &mut QuietSink);
        }
    });
}

/// Swallows prewarm output.
struct QuietSink;

impl DiagSink for QuietSink {
    fn stderr_line(&mut self, _line: &[u8]) {}
    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod prewarm_tests {
    use super::*;
    use crate::seams::{Backend, BuildFlags};

    #[test]
    fn prewarm_allows_default_whizzler_and_v2_and_skips_llvm_or_disabled() {
        let run_with = |codegen: Option<Backend>, uncached: bool| CargoRun {
            subcommand: "build".into(),
            args: Vec::new(),
            flags: BuildFlags { codegen, uncached, ..BuildFlags::default() },
        };
        assert!(prewarm_allowed(false, &run_with(None, false)));
        assert!(prewarm_allowed(false, &run_with(Some(Backend::Whizzler), false)));
        assert!(prewarm_allowed(false, &run_with(Some(Backend::WhizzlerV2), false)));
        assert!(!prewarm_allowed(false, &run_with(Some(Backend::Llvm), false)));
        assert!(!prewarm_allowed(false, &run_with(Some(Backend::WhizzlerV2), true)));
        assert!(!prewarm_allowed(true, &run_with(Some(Backend::WhizzlerV2), false)));
    }

    #[test]
    fn dynamic_rmeta_cache_mb_scales_and_clamps_to_safe_bounds() {
        assert_eq!(dynamic_rmeta_cache_mb(0), 64);
        assert_eq!(dynamic_rmeta_cache_mb(1), 64);
        assert_eq!(dynamic_rmeta_cache_mb(2), 64);
        assert_eq!(dynamic_rmeta_cache_mb(6), 64);
        assert_eq!(dynamic_rmeta_cache_mb(8), 48);
        assert_eq!(dynamic_rmeta_cache_mb(14), 27);
        assert_eq!(dynamic_rmeta_cache_mb(16), 24);
        assert_eq!(dynamic_rmeta_cache_mb(32), 16);
    }

    #[test]
    fn dynamic_worker_rss_scales_with_berth_count() {
        assert_eq!(dynamic_worker_soft_rss_mb(1), 640);
        assert_eq!(dynamic_worker_soft_rss_mb(4), 640);
        assert_eq!(dynamic_worker_soft_rss_mb(6), 480);
        assert_eq!(dynamic_worker_soft_rss_mb(7), 411);
        assert_eq!(dynamic_worker_soft_rss_mb(8), 360);
        assert_eq!(dynamic_worker_soft_rss_mb(16), 360);
        assert_eq!(dynamic_worker_max_rss_mb(1), 1024);
        assert_eq!(dynamic_worker_max_rss_mb(4), 1024);
        assert_eq!(dynamic_worker_max_rss_mb(6), 768);
        assert_eq!(dynamic_worker_max_rss_mb(7), 658);
        assert_eq!(dynamic_worker_max_rss_mb(8), 576);
        assert_eq!(dynamic_worker_max_rss_mb(16), 576);
    }

    #[test]
    fn trim_surplus_idle_workers_retires_only_excess_idle_berths() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-trim");
        berth::ready_quarters(&home).unwrap();
        let mark = "d".repeat(64);
        let pid = std::process::id();
        for b in 0..6u8 {
            let f = crate::poolmap::berth_files(&home, crate::poolmap::Lane::Many, b);
            std::fs::write(&f.badge, berth::badge_text(&mark, pid)).unwrap();
            std::fs::write(&f.rendezvous, b"").unwrap();
        }
        // Hold berth 5 as busy: trimming to 4 must skip busy berth 5 and retire berths 4 and 3.
        let busy = berth::take_berth(&home, crate::poolmap::Lane::Many, &[5]).unwrap();
        assert_eq!(trim_surplus_idle_workers(&home, 4), 2);
        let remaining: Vec<u8> = crate::poolmap::sight_crew(&home).into_iter().map(|s| s.berth).collect();
        assert_eq!(remaining, vec![0, 1, 2, 5]);
        // Trimming again when <= 4 remain is a no-op.
        assert_eq!(trim_surplus_idle_workers(&home, 4), 0);
        drop(busy);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn live_berth_wait_reuses_workers_on_cold_and_concurrent_builds() {
        fn make_job<'a>(
            env: &'a ConductorEnv,
            prewarm: bool,
            changed_files: Vec<PathBuf>,
        ) -> CrewJob<'a> {
            CrewJob {
                home: Path::new("/wh"),
                self_exe: Path::new("/wh/bin/whizzler"),
                explicit_exe: None,
                berths: None,
                rustc: Path::new("/tc/bin/rustc"),
                engine_id: "whizzler-v2:aa",
                plugin: Path::new("/wh/backend/lib.dylib"),
                claimed_root: None,
                krate: "demo",
                env,
                order: CrewOrder { prewarm, changed_files, ..CrewOrder::default() },
            }
        }
        let plain = ConductorEnv::default();
        let fresh = ConductorEnv::from_text_pairs(&[(names::TREE_FRESH, "1")]);

        assert_eq!(live_berth_wait_for(&make_job(&fresh, true, vec![]), 4, 2, 12), Duration::ZERO, "prewarm never waits");
        assert_eq!(
            live_berth_wait_for(&make_job(&plain, false, vec![PathBuf::from("src/lib.rs")]), 1, 1, 12),
            Duration::from_millis(150),
            "delta edits wait for live worker"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 1, 1, 12),
            Duration::ZERO,
            "cold TREE_FRESH builds ramp up workers in parallel below cold_cap"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 1, 12, 12),
            Duration::from_millis(80),
            "cold TREE_FRESH builds reuse warm daemons once live workers reach cold_cap"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&plain, false, vec![]), 2, 2, 12),
            Duration::from_millis(80),
            "concurrent builds wait briefly for live workers"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 2, 1, 12),
            Duration::from_millis(80),
            "concurrent cold TREE_FRESH builds still wait to avoid spawn storms"
        );
        assert_eq!(live_berth_wait_for(&make_job(&plain, false, vec![]), 1, 1, 12), Duration::ZERO);
    }
}
