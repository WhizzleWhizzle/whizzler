//! The whizzlerd compile pool client (§3.3): lanes, berths, crate affinity, worker
//! identity (including the claimed depot root, D10.1), spawning, framing and streaming.
//!
//! Every pool failure is `NotHandled`, so the caller runs rustc; output a failed worker
//! already streamed is never repeated into Cargo's JSON stream (see [`encore`]).

pub mod berth;
pub mod encore;
pub mod launch;
pub mod wire;
pub mod zygote;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::{CargoRun, CompileAsk, Ctx, DiagSink, JournalEntry, PoolVerdict, RunJournal};
use berth::{
    CrewIdentity, acquire_berth_paced, affinity_key, badge_fingerprint, badge_text, berth_count,
    berth_order, effective_berth_count, lane_for, POOL_WORKERS_ENV,
};
use wire::{CrewLine, CrewOrder, FrameVerdict};

/// Connect timeout for a running worker.
const REACH_TIMEOUT: Duration = Duration::from_secs(2);
/// Upper bound on polling for a freed berth when all berths are busy (avoids burning
/// a full second under explicit `-j` oversubscription or >10-core hosts).
const BUSY_WAIT_TIMEOUT: Duration = Duration::from_millis(250);
/// Delta fast-edit compiles cannot fall back to standalone `rustc`, so give them a wider
/// busy-wait window under concurrent load before aborting fast-edit.
const DELTA_BUSY_WAIT_TIMEOUT: Duration = Duration::from_millis(1000);
/// Upper bound on waiting for an in-flight cold Zygote boot to unlock a live berth.
const COLD_ZYGOTE_CLAIM_CAP: Duration = Duration::from_millis(2000);
/// Poll interval while an in-flight cold Zygote boot is still starting workers.
const COLD_ZYGOTE_CLAIM_POLL: Duration = Duration::from_millis(15);
/// Upper bound for one background `prewarm: true` metadata-analysis request.
const PREWARM_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Warm workers retained per lane when all builds finish (keeps repeated cold and
/// parallel builds hot without killing and cold-spawning workers every run).
pub const WARM_RESERVE_BERTHS: usize = 8;
/// Target warm workers prewarmed in the background after a cold debug build or
/// whole-tree `cast` restore so `single_edit` and `parallel_4_edit` hit warm RAM workers.
pub const PREWARM_WARM_WORKERS: usize = 4;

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

/// Records a direct `rustc` compile that passed `WHIZZLER_DELTA_BASELINE` so
/// `hotedit::note_unit` records the crate's `Recipe` when `.whizzler-abi` is written.
pub(crate) fn note_direct_served(delta_rlib: Option<PathBuf>, exit: i32, started: SystemTime) {
    note_served(ServedUnit { delta_rlib, delta_hit: false, exit, started });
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

pub(crate) fn explicit_pool_workers(env: &ConductorEnv, knob_size: Option<u32>) -> Option<u32> {
    if let Some(n) = knob_size {
        return Some(n);
    }
    env.text(POOL_WORKERS_ENV)
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .map(|n| n.min(u32::from(crate::poolmap::BERTH_LIMIT_COUNT)))
}

fn is_cold_tree_env(env: &ConductorEnv) -> bool {
    env.get(names::TREE_FRESH).is_some() || env.get(names::TREE_COLD).is_some()
}

/// Computes per-request `(soft_rss_mb, max_rss_mb)` ceilings so `worker_cap * soft_rss_mb`
/// stays within ~40% of physical host RAM while keeping `>= 1024 MiB` soft RSS on `>= 24 GiB`
/// hosts (avoiding mid-build worker recycling on large cold builds).
pub(crate) fn dynamic_request_rss_budget_mb(total_ram_mib: Option<u64>, worker_cap: usize) -> (u32, u32) {
    let workers = worker_cap.max(1) as u64;
    let Some(ram_mib) = total_ram_mib.filter(|&r| r > 0) else {
        let fallback = worker_memory_budget_for_ram(None);
        return (fallback.soft_rss_mb, fallback.max_rss_mb);
    };
    let aggregate_budget_mib = (ram_mib.saturating_mul(40)) / 100;
    let per_worker_share = aggregate_budget_mib / workers;
    let floor = if ram_mib >= RAM_TIER_HIGH_MIB { 1024 } else { 256 };
    let soft = per_worker_share.clamp(floor, 1536) as u32;
    let max = ((u64::from(soft).saturating_mul(3)) / 2).clamp(u64::from(soft) + 256, 2048) as u32;
    (soft, max)
}

/// Injects dynamic per-request `WHIZZLER_WORKER_SOFT_RSS_MB` and `WHIZZLER_WORKER_MAX_RSS_MB`
/// into a pool request's environment unless explicitly set by the user (preserving `"0"`).
pub(crate) fn apply_request_rss_budget(
    env: &mut ConductorEnv,
    total_ram_mib: Option<u64>,
    worker_cap: usize,
) {
    let (soft, max) = dynamic_request_rss_budget_mb(total_ram_mib, worker_cap);
    if env.present_value(names::WORKER_SOFT_RSS_MB).is_none() {
        env.set(names::WORKER_SOFT_RSS_MB, soft.to_string());
    }
    if env.present_value(names::WORKER_MAX_RSS_MB).is_none() {
        env.set(names::WORKER_MAX_RSS_MB, max.to_string());
    }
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
    let proc_env = ConductorEnv::inherit();
    let knobs = crate::envplan::knobs::Knobs::read(&proc_env);
    let berths = explicit_pool_workers(&proc_env, knobs.pool_size);
    if ask.changed_files.is_empty() {
        let started = SystemTime::now();
        if let Some((artifact, verdict)) = crate::hotedit::try_in_cargo_exe_splice(ask, &home, &self_exe, &knobs, sink) {
            note_served(ServedUnit { delta_rlib: Some(artifact), delta_hit: true, exit: 0, started });
            crate::hotedit::record_unit_activity(crate::hotedit::UnitActivity::Delta);
            return verdict;
        }
    }
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let (mut shaped, archive) = crate::hotedit::standalone::shape(ask);
    #[cfg(not(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))))]
    let mut shaped = crate::hotedit::shape_request(ask);
    let active_seats = shaped.env.text(names::SLOT_COUNT).and_then(|raw| {
        let parsed = raw.trim().parse::<usize>().ok()?;
        (parsed > 0).then_some(parsed)
    });
    let total_ram_mib = host_total_memory_mib();
    let cold_tree = is_cold_tree_env(&shaped.env);
    if cold_tree {
        let worker_cap = usize::from(effective_berth_count(
            berths,
            berth::host_berth_cpus(),
            active_seats,
            true,
            total_ram_mib,
        ));
        apply_request_rss_budget(&mut shaped.env, total_ram_mib, worker_cap);
    }
    let ram_cache_mb = read_ram_cache_mb(&shaped.env);
    let force_vault = std::env::var_os("WHIZZLER_FORCE_PRUNE_VAULT").is_some_and(|v| v == "1");
    let changed_files = if ask.changed_files.is_empty() && ask.prune_untouched {
        crate::hotedit::rlib_changed_files_for_prune(ask, &shaped)
    } else {
        ask.changed_files.to_vec()
    };
    let order = CrewOrder {
        cwd: ask.cwd.to_path_buf(),
        args: shaped.args,
        env: crew_env(&shaped.env),
        delta_rlib: shaped.delta_rlib.clone(),
        // Cargo still needs a complete compile on a pruned rlib miss.
        delta_only: false,
        prune_untouched: ask.prune_untouched && (!changed_files.is_empty() || force_vault),
        changed_files,
        ram_cache_mb,
        ..CrewOrder::default()
    };
    let claimed = ask.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
    let job = CrewJob {
        home: &home,
        self_exe: &self_exe,
        explicit_exe: knobs.pool_exe.as_deref(),
        berths,
        rustc: ask.rustc,
        engine_id: ask.engine_id,
        plugin: ask.plugin,
        claimed_root: claimed.as_deref(),
        krate: ask.affinity,
        env: &shaped.env,
        order,
    };
    let started = SystemTime::now();
    let result = run_job(&job, sink);
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let mut job = job;
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let (result, published) = if let Some(candidate) = archive
        && result.as_ref().is_ok_and(|r| r.delta_hit && r.exit_code == 0)
    {
        if candidate.publish() {
            (result, true)
        } else {
            // The compiler could isolate the edit, but the archive could not.
            // Retry once through the pool so the regular compiler can seed its
            // scoped incremental directory. Never restore an old primary rlib.
            job.order.changed_files.clear();
            job.order.prune_untouched = false;
            let retry = run_job(&job, sink);
            if retry.as_ref().is_ok_and(|r| r.delta_hit) {
                return PoolVerdict::NotHandled;
            }
            (retry, false)
        }
    } else {
        (result, false)
    };
    #[cfg(not(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))))]
    let published = false;
    match result {
        Ok(reply) => {
            let hit = reply.delta_hit && reply.exit_code == 0;
            if hit && !published
                && let Some(artifact) = shaped.delta_rlib.as_deref()
                && !crate::hotedit::settle_delta_hit(artifact, &job.order.args, job.env)
            {
                return PoolVerdict::NotHandled;
            }
            let activity = if hit && !published {
                crate::hotedit::UnitActivity::Delta
            } else {
                crate::hotedit::UnitActivity::Full
            };
            crate::hotedit::record_unit_activity(activity);
            // A published edit is complete for Cargo, but must never become
            // the baseline for a later delta against the original compiler ABI.
            note_served(ServedUnit { delta_rlib: shaped.delta_rlib, delta_hit: reply.delta_hit, exit: reply.exit_code, started });
            PoolVerdict::Done { exit: reply.exit_code, compile_ms: reply.compile_ms, delta_hit: hit && !published, standalone_published: published }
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

/// Claims an immediately-live berth on a cold build, or polls briefly while an early
/// Zygote boot holds `zygote-<lane>.lock` so wave-1 crates grab forked workers as soon
/// as `OK` unlocks them (strictly capped at [`COLD_ZYGOTE_CLAIM_CAP`]).
fn claim_cold_live_berth(
    home: &Path,
    lane: crate::poolmap::Lane,
    order: &[u8],
    mark: &str,
) -> Option<berth::BerthHold> {
    if let Ok(hold) = berth::try_claim_live_or_partition(home, lane, order, mark) {
        return Some(hold);
    }
    if !zygote::is_boot_in_flight(home, lane) {
        return None;
    }
    let deadline = std::time::Instant::now() + COLD_ZYGOTE_CLAIM_CAP;
    loop {
        let now = std::time::Instant::now();
        if now >= deadline {
            return None;
        }
        std::thread::sleep(COLD_ZYGOTE_CLAIM_POLL.min(deadline - now));
        if let Ok(hold) = berth::try_claim_live_or_partition(home, lane, order, mark) {
            return Some(hold);
        }
        if !zygote::is_boot_in_flight(home, lane) {
            return berth::try_claim_live_or_partition(home, lane, order, mark).ok();
        }
    }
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
    run_job_with_detail(job, sink).map(|(reply, _)| reply)
}

/// Same as [`run_job`], also returning any `delta_fallback` or `error` detail from the `R` frame.
pub fn run_job_with_detail(job: &CrewJob<'_>, sink: &mut dyn DiagSink) -> Result<(wire::CrewReply, Option<String>), Option<String>> {
    if !crew_permitted() {
        return Err(None);
    }
    let cold_tree = is_cold_tree_env(job.env);
    let cold_forced = job.berths.is_some()
        || wz_runtime::conductor::env_registry::flag_is_on(job.env.get(names::POOL_COLD))
        || wz_runtime::conductor::env_registry::flag_is_on(std::env::var_os(names::POOL_COLD).as_deref());
    let cold_live_only = cold_tree && !job.order.prewarm && !cold_forced;
    if cold_live_only && !crate::poolmap::crew_quarters(job.home).is_dir() {
        return Err(None);
    }
    let Some(mut daemon) = muster_daemon(job) else { return Err(None) };
    berth::ready_quarters(job.home).map_err(Some)?;
    let lane = lane_for(&job.order.args);
    let active_seats = job.env.text(names::SLOT_COUNT).and_then(|raw| {
        let parsed = raw.trim().parse::<usize>().ok()?;
        (parsed > 0).then_some(parsed)
    });
    let host_cpus = berth::host_berth_cpus();
    let count = effective_berth_count(job.berths, host_cpus, active_seats, cold_tree, host_total_memory_mib());
    let key = affinity_key(job.krate, &job.order.args, job.order.delta_rlib.as_deref());
    let mark_for = |(whizzlerd, loaded): &(PathBuf, PathBuf)| {
        CrewIdentity {
            whizzlerd,
            plugin: loaded,
            engine_id: job.engine_id,
            claimed_root: job.claimed_root,
            generic_cache: job.env.present_value(names::GENERIC_CACHE),
            cache_dir: job.env.present_value(names::CACHE_DIR),
            core_lib: job.env.present_value(names::CORE_LIB),
        }
        .badge_mark()
    };
    let mut mark = mark_for(&daemon);
    let order = berth_order(&key, count);
    let busy_wait = if job.order.prewarm {
        Duration::ZERO
    } else if !job.order.changed_files.is_empty() {
        DELTA_BUSY_WAIT_TIMEOUT
    } else {
        BUSY_WAIT_TIMEOUT
    };
    let Some((hold, mut spawn_gate)) = (if cold_live_only {
        // Automatic cold pooling claims an already-live worker immediately, or briefly
        // waits (up to 2 s in 15 ms steps) while an early cold Zygote boot is in flight
        // so wave-1 crates grab forked workers as soon as `OK` unlocks them, failing
        // closed to direct `rustc` otherwise.
        claim_cold_live_berth(job.home, lane, &order, &mark).map(|h| (h, None))
    } else if cold_tree && !job.order.prewarm && zygote::is_boot_in_flight(job.home, lane) {
        // Forced cold pooling (`WHIZZLER_POOL_COLD=1` / `WHIZZLER_POOL_SIZE=N`) must
        // also wait for an in-flight Zygote boot before `acquire_berth_paced` so wave-1
        // crates claim forked workers instead of timing out at `BUSY_WAIT_TIMEOUT`.
        claim_cold_live_berth(job.home, lane, &order, &mark)
            .map(|h| (h, None))
            .or_else(|| {
                let mut active_builds_cache: Option<usize> = None;
                acquire_berth_paced(
                    job.home,
                    lane,
                    &order,
                    &mark,
                    job.order.prewarm,
                    busy_wait,
                    |live_count| {
                        let active_builds = *active_builds_cache
                            .get_or_insert_with(|| crate::budget::SeatBoard::active_build_count(job.home).max(1));
                        live_berth_wait_for(job, active_builds, live_count, usize::from(count))
                    },
                )
            })
    } else {
        let mut active_builds_cache: Option<usize> = None;
        acquire_berth_paced(
            job.home,
            lane,
            &order,
            &mark,
            job.order.prewarm,
            busy_wait,
            |live_count| {
                let active_builds = *active_builds_cache
                    .get_or_insert_with(|| crate::budget::SeatBoard::active_build_count(job.home).max(1));
                live_berth_wait_for(job, active_builds, live_count, usize::from(count))
            },
        )
    }) else {
        return Err(None);
    };
    let files = &hold.files;
    let request = job.order.render_line();
    let mut guard = encore::EncoreGuard::new(sink);
    let mut revivals = 0;
    loop {
        let (whizzlerd, _) = &daemon;
        let known = if revivals == 0 { reach_known_worker(files, &mark, hold.verified_live) } else { None };
        let reached = match known {
            Some(line) => {
                drop(spawn_gate.take());
                Ok(line)
            }
            None => {
                if files.rendezvous.exists() || files.badge.exists() {
                    retire_worker(files);
                }
                let res = summon_worker(job, files, whizzlerd, &mark);
                // Release the cold-spawn gate as soon as the worker announces READY
                // (never hold it across the compile itself).
                drop(spawn_gate.take());
                res
            }
        };
        let (line, verdict, detail) = match reached {
            Ok(mut line) => {
                line.wait_cap(None);
                let (verdict, detail) = match line.send_bytes(request.as_bytes()) {
                    Ok(()) => wire::pump_frames_with_detail(&mut line, &mut guard),
                    Err(e) => (FrameVerdict::Broken { streamed: false, closed: true, why: format!("the request could not be sent ({e})") }, None),
                };
                (Some(line), verdict, detail)
            }
            // Nothing has reached Cargo yet: the daemon is unavailable.
            Err(why) if revivals == 0 => return Err(why),
            // A replacement that could not start (or was killed at once) is one more failed attempt.
            Err(why) => (None, FrameVerdict::Broken { streamed: false, closed: true, why: why.unwrap_or_default() }, None),
        };
        let closed = match verdict {
            FrameVerdict::Replied { reply, .. } => {
                if !guard.shown_any() && (reply.exit_code == 101 || (reply.exit_code == 2 && !reply.ok)) {
                    return Err(detail);
                }
                return Ok((reply, detail));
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
/// `whizzlerd-v2` (~400-550 ms wall / ~2 s CPU / ~160 MB RSS per cold spawn).
/// - Prewarm returns `Duration::ZERO`.
/// - Warm / incremental builds (`TREE_FRESH` and `TREE_COLD` unset, including delta edits,
///   single-edit Cargo fallbacks, and `parallel_4_edit`) wait 300 ms for a resident warm
///   worker before ever paying a 500 ms / 2 s CPU cold spawn.
/// - Cold (`TREE_FRESH` or `TREE_COLD`) builds start their initial `COLD_SPAWN_CONCURRENCY`
///   workers immediately when `live_count == 0`, then wait 100 ms (`live_count < 4`) or
///   150 ms (`live_count >= 4` or `active_builds >= 2`) so small/medium workspaces reuse
///   warm workers while large workspaces (`helix`) ramp cleanly to full concurrency.
fn live_berth_wait_for(job: &CrewJob<'_>, active_builds: usize, live_count: usize, _cold_cap: usize) -> Duration {
    if job.order.prewarm {
        return Duration::ZERO;
    }
    let cold_tree = is_cold_tree_env(job.env);
    if !cold_tree || !job.order.changed_files.is_empty() {
        return Duration::from_millis(300);
    }
    if active_builds >= 2 {
        return Duration::from_millis(150);
    }
    if live_count == 0 {
        Duration::ZERO
    } else if live_count < 4 {
        Duration::from_millis(100)
    } else {
        Duration::from_millis(150)
    }
}

/// Resolves the whizzlerd daemon for `plugin` (preferring a per-slot
/// `backend/<tc>/whizzlerd-v2` over `bin/whizzlerd-v2`) and verifies the plugin it
/// loads matches `plugin` (same file, or the same `engine_id`).
pub fn muster_daemon_for_plugin(
    explicit_exe: Option<&Path>,
    self_exe: &Path,
    home: &Path,
    plugin: &Path,
    engine_id: &str,
) -> Option<(PathBuf, PathBuf)> {
    let whizzlerd = launch::seek_whizzlerd_for_plugin(explicit_exe, self_exe, home, plugin)?;
    let loaded = launch::plugin_loaded_by(&whizzlerd)?;
    let same_file = loaded.as_path() == plugin
        || matches!(
            (std::fs::canonicalize(&loaded), std::fs::canonicalize(plugin)),
            (Ok(a), Ok(b)) if a == b
        );
    if !same_file && crate::toolchain::engine_id_of(&loaded, home).as_deref() != Some(engine_id) {
        return None;
    }
    Some((whizzlerd, loaded))
}

/// The whizzlerd to use and the plugin it loads, when that plugin is this build's
/// backend (same file, or the same backend ID).
fn muster_daemon(job: &CrewJob<'_>) -> Option<(PathBuf, PathBuf)> {
    muster_daemon_for_plugin(job.explicit_exe, job.self_exe, job.home, job.plugin, job.engine_id)
}

/// Per-worker memory limits and allocator policy chosen from physical host RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerMemoryBudget {
    soft_rss_mb: u32,
    max_rss_mb: u32,
    rmeta_cache_mb: u32,
    disallow_mimalloc_arenas: bool,
}

const RAM_TIER_HIGH_MIB: u64 = 24 * 1024;
const RAM_TIER_MID_MIB: u64 = 16 * 1024;

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_total_mib(text: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    let mut parts = line.split_whitespace();
    let value = parts.next()?.parse::<u64>().ok().filter(|&v| v > 0)?;
    let mib = match parts.next() {
        Some("kB" | "KB") | None => value / 1024,
        Some("mB" | "MB") => value,
        Some("B") => value / (1024 * 1024),
        Some(_) => return None,
    };
    (mib > 0).then_some(mib)
}

/// Returns total physical host RAM in MiB when cheaply queryable from the OS.
fn total_memory_mib() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `hw.memsize` writes a 64-bit unsigned byte count into `memsize`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut memsize).cast::<libc::c_void>(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u64>() && memsize > 0 {
            let mib = memsize / (1024 * 1024);
            (mib > 0).then_some(mib)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| parse_meminfo_total_mib(&text))
    }

    #[cfg(windows)]
    {
        #[allow(dead_code)]
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        // SAFETY: plain-old-data Win32 struct zeroed with `dw_length` set.
        let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
        status.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if unsafe { GlobalMemoryStatusEx(&raw mut status) } != 0 && status.ull_total_phys > 0 {
            let mib = status.ull_total_phys / (1024 * 1024);
            (mib > 0).then_some(mib)
        } else {
            None
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

fn host_total_memory_mib() -> Option<u64> {
    static TOTAL_RAM_MIB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL_RAM_MIB.get_or_init(total_memory_mib)
}

/// Scales worker RSS ceilings, rmeta cache budget, and mimalloc arena policy by host RAM
/// so `>= 16 GiB` machines stop wiping warm caches at 360 MiB or thrashing OS mmap/munmap.
fn worker_memory_budget_for_ram(total_ram_mib: Option<u64>) -> WorkerMemoryBudget {
    match total_ram_mib {
        Some(ram) if ram >= RAM_TIER_HIGH_MIB => WorkerMemoryBudget {
            soft_rss_mb: 1024,
            max_rss_mb: 1536,
            rmeta_cache_mb: 128,
            disallow_mimalloc_arenas: false,
        },
        Some(ram) if ram >= RAM_TIER_MID_MIB => WorkerMemoryBudget {
            soft_rss_mb: 768,
            max_rss_mb: 1152,
            rmeta_cache_mb: 96,
            disallow_mimalloc_arenas: false,
        },
        _ => WorkerMemoryBudget {
            soft_rss_mb: 360,
            max_rss_mb: 576,
            rmeta_cache_mb: 32,
            disallow_mimalloc_arenas: true,
        },
    }
}

fn apply_worker_memory_env(
    env: &mut Vec<(std::ffi::OsString, std::ffi::OsString)>,
    budget: WorkerMemoryBudget,
) {
    inject_default_env(env, names::RMETA_CACHE_MB, budget.rmeta_cache_mb);
    inject_default_env(env, names::WORKER_SOFT_RSS_MB, budget.soft_rss_mb);
    inject_default_env(env, names::WORKER_MAX_RSS_MB, budget.max_rss_mb);
    if budget.disallow_mimalloc_arenas {
        // On constrained (< 16 GiB) or unknown-RAM hosts, keep strict arena limits so
        // `mi_collect(true)` immediately `munmap()`s empty compile arenas.
        inject_default_env(env, "MIMALLOC_ARENA_RESERVE", 0);
        inject_default_env(env, "MIMALLOC_DISALLOW_ARENA_ALLOC", 1);
        inject_default_env(env, "MIMALLOC_PURGE_DELAY", 500);
    }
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
) -> Result<CrewLine, Option<String>> {
    let mut env = launch::worker_birth_env_with_sysroot(job.env, job.home, job.rustc.parent(), None);
    apply_worker_memory_env(&mut env, worker_memory_budget_for_ram(host_total_memory_mib()));
    let idle_secs = if usize::from(files.berth) >= WARM_RESERVE_BERTHS {
        launch::SURPLUS_IDLE_SECS
    } else {
        launch::IDLE_SECS
    };
    let _ = std::fs::remove_file(warmed_marker_path(files));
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
            let _ = std::fs::remove_file(warmed_marker_path(&hold.files));
            lane_retired += 1;
        }
        for (hold, mut line) in to_close {
            line.await_close();
            let _ = std::fs::remove_file(&hold.files.rendezvous);
            let _ = std::fs::remove_file(&hold.files.badge);
            let _ = std::fs::remove_file(warmed_marker_path(&hold.files));
            lane_retired += 1;
        }
        retired += lane_retired;
    }
    retired
}

/// How long a worker that sent something unreadable gets to stop on its own once the
/// connection is closed (whizzlerd stops when its client hangs up) before it is killed.
#[cfg(any(unix, windows))]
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

/// Windows: waits up to [`QUELL_GRACE`] for a lingering worker to exit on its own after
/// hangup, then calls `TerminateProcess` + `WaitForSingleObject` so a wedged worker
/// cannot hold NTFS output file handles open during direct `rustc` fallback.
#[cfg(windows)]
fn quell_worker(files: &crate::poolmap::BerthFiles, closed: bool) {
    let Some(pid) = crate::poolmap::badge_pid(&files.badge) else { return };
    quell_pid_windows(pid, closed, QUELL_GRACE);
}

#[cfg(windows)]
fn quell_pid_windows(pid: u32, closed: bool, grace: Duration) {
    use std::ffi::c_void;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const TERMINATE_WAIT_MS: u32 = 500;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn TerminateProcess(handle: *mut c_void, exit_code: u32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    if pid == 0 || pid == std::process::id() {
        return;
    }
    if closed || !berth::pid_is_alive(pid) {
        return;
    }
    let deadline = std::time::Instant::now() + grace;
    while std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
        if !berth::pid_is_alive(pid) {
            return;
        }
    }
    // SAFETY: plain kernel32 calls on the worker pid recorded in this berth's private badge.
    let handle = unsafe { OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, 0, pid) };
    if handle.is_null() {
        return;
    }
    // SAFETY: `handle` is a valid process handle owned here and closed before returning.
    unsafe {
        TerminateProcess(handle, 1);
        WaitForSingleObject(handle, TERMINATE_WAIT_MS);
        CloseHandle(handle);
    }
}

#[cfg(not(any(unix, windows)))]
fn quell_worker(_files: &crate::poolmap::BerthFiles, _closed: bool) {}

/// Connects to the berth's worker when its badge matches this build's identity.
/// Skips re-reading the badge file when `verified_live` was already confirmed under the hold.
fn reach_known_worker(files: &crate::poolmap::BerthFiles, mark: &str, verified_live: bool) -> Option<CrewLine> {
    if !verified_live && badge_fingerprint(&files.badge).as_deref() != Some(mark) {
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
    let _ = std::fs::remove_file(warmed_marker_path(files));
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

/// Resolves the effective `WHIZZLER_CACHE_DIR` matching `rustcwrap::inject::dress_unit`
/// so prewarmed workers compute the exact same `CrewIdentity::badge_mark()` as compiles.
pub(crate) fn effective_cache_dir(env: &ConductorEnv, claimed_root: Option<&Path>) -> Option<PathBuf> {
    match env.get(names::CACHE_DIR) {
        Some(v) => (!v.is_empty()).then(|| PathBuf::from(v)),
        None => claimed_root.map(|r| whizzler_depot::Depot::at(r.to_path_buf()).mono_dir()),
    }
}

/// Sidecar recording the exact `(mark, pid)` of a worker that has already warmed
/// `rustc_driver`/Rayon/`libstd`+dep `.rmeta`s via `prewarm: true`, so repeated
/// `fresh_worktree` calls never waste CPU re-warming already-warm workers.
fn warmed_marker_path(files: &crate::poolmap::BerthFiles) -> PathBuf {
    files.badge.with_extension("warmed")
}

/// True when `files` hosts a worker whose `.warmed` sidecar matches `(mark, badge_pid)`.
fn berth_is_warmed(files: &crate::poolmap::BerthFiles, mark: &str) -> bool {
    let Some(pid) = crate::poolmap::badge_pid(&files.badge) else {
        return false;
    };
    std::fs::read_to_string(warmed_marker_path(files))
        .ok()
        .is_some_and(|text| text == badge_text(mark, pid))
}

/// Replaces or appends `-Zthreads=<N>` (`2` for `Lane::Many`, `1` for `Lane::One`) so a
/// prewarm request always initializes the worker's frontend in the target lane.
fn set_zthreads_for_lane(args: &mut Vec<String>, lane: crate::poolmap::Lane) {
    let target = match lane {
        crate::poolmap::Lane::Many => "-Zthreads=2",
        crate::poolmap::Lane::One => "-Zthreads=1",
    };
    let mut out = Vec::with_capacity(args.len() + 1);
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--" {
            out.push(target.to_string());
            out.extend_from_slice(&args[i..]);
            *args = out;
            return;
        }
        if args[i].starts_with("-Zthreads=") {
            i += 1;
            continue;
        }
        if args[i] == "-Z" && args.get(i + 1).is_some_and(|next| next.starts_with("threads=")) {
            i += 2;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out.push(target.to_string());
    *args = out;
}

/// Builds a rendered `prewarm: true` JSON wire request from the richest `exe` recipe in
/// `shelf` (most `--extern` deps so the widest set of `.rmeta`s is warmed in RAM),
/// refreshed with `-Zthreads` matching `lane`.
fn build_prewarm_request_line(shelf: &Path, lane: crate::poolmap::Lane) -> Option<String> {
    let mut recipes = crate::hotedit::exe_recipes(shelf);
    if recipes.is_empty() {
        return None;
    }
    recipes.sort_by(|a, b| {
        let externs = |r: &crate::hotedit::recipe::Recipe| {
            r.argv.iter().filter(|a| *a == "--extern" || a.starts_with("--extern=")).count()
        };
        externs(b).cmp(&externs(a)).then_with(|| a.rlib.cmp(&b.rlib))
    });
    let mut order = recipes.into_iter().find_map(|r| r.prewarm_order())?;
    set_zthreads_for_lane(&mut order.args, lane);
    Some(order.render_line())
}

/// Sends one `prewarm: true` request to an exclusively held worker berth and marks it
/// `.warmed` on a clean daemon reply. Never touches target outputs on disk.
fn send_prewarm_request(files: &crate::poolmap::BerthFiles, mark: &str, pid: u32, request_line: &str) {
    let Ok(mut line) = CrewLine::reach(&files.rendezvous, REACH_TIMEOUT) else {
        return;
    };
    line.wait_cap(Some(PREWARM_REQUEST_TIMEOUT));
    if line.send_bytes(request_line.as_bytes()).is_err() {
        return;
    }
    match wire::pump_frames(&mut line, &mut QuietSink) {
        FrameVerdict::Replied { reply, .. } => {
            if reply.exit_code != 101 && (reply.exit_code != 2 || reply.ok) {
                let _ = whizzler_depot::swap_in_owner_note(
                    &warmed_marker_path(files),
                    badge_text(mark, pid).as_bytes(),
                );
            }
        }
        FrameVerdict::Broken { closed, .. } => {
            drop(line);
            quell_worker(files, closed);
            let _ = std::fs::remove_file(&files.rendezvous);
            let _ = std::fs::remove_file(&files.badge);
            let _ = std::fs::remove_file(warmed_marker_path(files));
        }
    }
}

/// Spawns a lightweight detached `whizzler __prewarm-pool <job>` helper to boot and warm
/// up to [`PREWARM_WARM_WORKERS`] `whizzlerd-v2` workers in `lane` in the background at
/// zero wall-clock cost to the finished cold debug build or whole-tree `cast` restore.
pub(crate) fn spawn_detached_prewarm(
    ctx: &Ctx,
    plan: &crate::seams::BuildPlan,
    lane: crate::poolmap::Lane,
) {
    if cfg!(test) || ctx.knobs.pool_off {
        return;
    }
    let Some(plugin) = plan.plugin.as_deref() else { return };
    let Some((whizzlerd, loaded)) = muster_daemon_for_plugin(
        ctx.knobs.pool_exe.as_deref(),
        &ctx.self_exe,
        &ctx.home,
        plugin,
        plan.engine_id.as_str(),
    ) else {
        return;
    };
    let claimed_root = plan.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
    let cache_dir = effective_cache_dir(&plan.env, claimed_root.as_deref());
    let mark = CrewIdentity {
        whizzlerd: &whizzlerd,
        plugin: &loaded,
        engine_id: &plan.engine_id,
        claimed_root: claimed_root.as_deref(),
        generic_cache: plan.env.present_value(names::GENERIC_CACHE),
        cache_dir: cache_dir.as_deref().map(Path::as_os_str),
        core_lib: plan.env.present_value(names::CORE_LIB),
    }
    .badge_mark();
    let count = berth_count(ctx.knobs.pool_size, berth::host_berth_cpus(), None);
    let target = PREWARM_WARM_WORKERS.min(usize::from(count));
    if target == 0 {
        return;
    }
    let order: Vec<u8> = (0..count).collect();
    let (live, _) = berth::partition_berths(&ctx.home, lane, &order, &mark);
    if live.len() >= target {
        let any_unwarmed = live.iter().take(target).any(|&b| {
            let files = crate::poolmap::berth_files(&ctx.home, lane, b);
            !berth_is_warmed(&files, &mark)
        });
        if !any_unwarmed {
            return;
        }
        let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
        if !crate::hotedit::recipe::Recipe::has_any_exe(&delta_dir) {
            return;
        }
    }
    if berth::ready_quarters(&ctx.home).is_err() {
        return;
    }
    let mut prewarm_env = plan.env.clone();
    if let Some(dir) = &cache_dir {
        prewarm_env.set(names::CACHE_DIR, dir);
    }
    let mut birth_env = launch::worker_birth_env_with_sysroot(&prewarm_env, &ctx.home, plan.rustc.parent(), None);
    apply_worker_memory_env(&mut birth_env, worker_memory_budget_for_ram(host_total_memory_mib()));
    let birth_pairs: Option<Vec<(String, String)>> = birth_env
        .into_iter()
        .map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect();
    let Some(birth_pairs) = birth_pairs else { return };
    let lane_str = match lane {
        crate::poolmap::Lane::One => "one",
        crate::poolmap::Lane::Many => "many",
    };
    let job_json = serde_json::json!({
        "home": ctx.home.to_string_lossy(),
        "lane": lane_str,
        "whizzlerd": whizzlerd.to_string_lossy(),
        "mark": mark,
        "count": count,
        "target": target,
        "birth_env": birth_pairs,
        "shelf": plan.shelf.to_string_lossy(),
    });
    let Ok(bytes) = serde_json::to_vec(&job_json) else { return };
    let crew = crate::poolmap::crew_quarters(&ctx.home);
    let token = crate::session::mint_token_hex();
    let job_path = crew.join(format!("prewarm.{token}.json"));
    if std::fs::write(&job_path, bytes).is_err() {
        let _ = std::fs::remove_file(&job_path);
        return;
    }
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    cmd.arg(crate::routing::MODE_PREWARM_POOL).arg(&job_path);
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    for marker in [names::ROLE_LINK, names::REAL_LINKER, names::ROLE_WRAPPER, names::ROLE_RUSTDOC, names::ROLE_CC] {
        cmd.env_remove(marker);
    }
    if launch::spawn_detached_best_effort(&mut cmd).is_err() {
        let _ = std::fs::remove_file(&job_path);
    }
}

/// Entry point for detached `whizzler __prewarm-pool <job_path>`.
pub fn run_prewarm_pool_job(job_path: &Path) {
    struct RemoveFileOnDrop(PathBuf);
    impl Drop for RemoveFileOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = RemoveFileOnDrop(job_path.to_path_buf());
    let Ok(raw) = std::fs::read(job_path) else { return };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) else { return };
    let str_field = |k: &str| val.get(k).and_then(serde_json::Value::as_str).map(str::to_string);
    let (Some(home), Some(lane_str), Some(whizzlerd), Some(mark)) = (
        str_field("home").map(PathBuf::from),
        str_field("lane"),
        str_field("whizzlerd").map(PathBuf::from),
        str_field("mark"),
    ) else {
        return;
    };
    let shelf = str_field("shelf").map(PathBuf::from);
    let lane = match lane_str.as_str() {
        "one" => crate::poolmap::Lane::One,
        "many" => crate::poolmap::Lane::Many,
        _ => return,
    };
    let Some(count) = val.get("count").and_then(serde_json::Value::as_u64).and_then(|n| u8::try_from(n).ok()) else {
        return;
    };
    let Some(target) = val.get("target").and_then(serde_json::Value::as_u64).map(|n| n as usize) else {
        return;
    };
    let Some(birth_env) = val.get("birth_env").and_then(serde_json::Value::as_array).and_then(|arr| {
        arr.iter()
            .map(|pair| {
                let p = pair.as_array()?;
                Some((
                    std::ffi::OsString::from(p.first()?.as_str()?),
                    std::ffi::OsString::from(p.get(1)?.as_str()?),
                ))
            })
            .collect::<Option<Vec<_>>>()
    }) else {
        return;
    };
    if count == 0 || target == 0 || berth::ready_quarters(&home).is_err() {
        return;
    }
    let crew = crate::poolmap::crew_quarters(&home);
    let lock_path = crew.join(format!("prewarm-{lane_str}.lock"));
    let Ok(lock) = crate::chores::burrow::kit_lock_handle(&lock_path) else { return };
    if lock.try_lock().is_err() {
        return;
    }
    let order: Vec<u8> = (0..count).collect();
    let (live, cold) = berth::partition_berths(&home, lane, &order, &mark);
    let prewarm_line = shelf.as_deref().and_then(|s| build_prewarm_request_line(s, lane));

    let needed = target.saturating_sub(live.len());
    let mut spawn_holds = Vec::with_capacity(needed);
    for berth_idx in cold {
        if spawn_holds.len() >= needed {
            break;
        }
        // Non-blocking try_lock on each berth so prewarm never blocks a real build.
        if let Some(hold) = berth::take_berth(&home, lane, &[berth_idx]) {
            spawn_holds.push(hold);
        }
    }

    let whizzlerd_ref = &whizzlerd;
    let mark_ref = &mark;
    let birth_env_ref = &birth_env;
    // Phase 1: launch any missing worker processes immediately and release their holds so
    // an incoming build can claim them without waiting on optional metadata prewarming.
    if !spawn_holds.is_empty() {
        std::thread::scope(|s| {
            for hold in spawn_holds {
                s.spawn(move || {
                    let files = &hold.files;
                    if files.rendezvous.exists() || files.badge.exists() {
                        retire_worker(files);
                    } else {
                        let _ = std::fs::remove_file(warmed_marker_path(files));
                    }
                    if let Ok(launched) = launch::launch_worker_with_idle(
                        whizzlerd_ref,
                        &files.rendezvous,
                        birth_env_ref,
                        launch::IDLE_SECS,
                    ) {
                        let _ = whizzler_depot::swap_in_owner_note(
                            &files.badge,
                            badge_text(mark_ref, launched.pid).as_bytes(),
                        );
                    }
                    drop(hold);
                });
            }
        });
    }

    let Some(prewarm_line_ref) = prewarm_line.as_deref() else {
        return;
    };
    // Phase 2: yield briefly so an immediate back-to-back build or `fresh_worktree`
    // restore runs on uncontended cores before optional `prewarm: true` metadata warming.
    std::thread::sleep(Duration::from_millis(120));
    let yield_deadline = std::time::Instant::now() + Duration::from_millis(500);
    while crate::budget::SeatBoard::active_build_count(&home) > 0
        && std::time::Instant::now() < yield_deadline
    {
        std::thread::sleep(Duration::from_millis(40));
    }

    let (live_now, _) = berth::partition_berths(&home, lane, &order, &mark);
    let mut warm_only_holds = Vec::new();
    for &berth_idx in live_now.iter().take(target) {
        let probe = crate::poolmap::berth_files(&home, lane, berth_idx);
        if berth_is_warmed(&probe, &mark) {
            continue;
        }
        // Non-blocking try_lock: if a real compile grabbed this berth, skip immediately.
        let Some(hold) = berth::take_berth(&home, lane, &[berth_idx]) else {
            continue;
        };
        if !berth_is_warmed(&hold.files, &mark)
            && badge_fingerprint(&hold.files.badge).as_deref() == Some(mark.as_str())
            && let Some(pid) = crate::poolmap::badge_pid(&hold.files.badge)
        {
            warm_only_holds.push((hold, pid));
        }
    }
    if warm_only_holds.is_empty() {
        return;
    }
    std::thread::scope(|s| {
        for (hold, pid) in warm_only_holds {
            s.spawn(move || {
                send_prewarm_request(&hold.files, mark_ref, pid, prewarm_line_ref);
                drop(hold);
            });
        }
    });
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
    fn worker_memory_budget_scales_with_host_ram() {
        assert_eq!(WARM_RESERVE_BERTHS, 8);
        assert_eq!(
            worker_memory_budget_for_ram(None),
            WorkerMemoryBudget { soft_rss_mb: 360, max_rss_mb: 576, rmeta_cache_mb: 32, disallow_mimalloc_arenas: true }
        );
        assert_eq!(
            worker_memory_budget_for_ram(Some(8 * 1024)),
            WorkerMemoryBudget { soft_rss_mb: 360, max_rss_mb: 576, rmeta_cache_mb: 32, disallow_mimalloc_arenas: true }
        );
        assert_eq!(
            worker_memory_budget_for_ram(Some(16 * 1024)),
            WorkerMemoryBudget { soft_rss_mb: 768, max_rss_mb: 1152, rmeta_cache_mb: 96, disallow_mimalloc_arenas: false }
        );
        assert_eq!(
            worker_memory_budget_for_ram(Some(24 * 1024 - 1)),
            WorkerMemoryBudget { soft_rss_mb: 768, max_rss_mb: 1152, rmeta_cache_mb: 96, disallow_mimalloc_arenas: false }
        );
        assert_eq!(
            worker_memory_budget_for_ram(Some(24 * 1024)),
            WorkerMemoryBudget { soft_rss_mb: 1024, max_rss_mb: 1536, rmeta_cache_mb: 128, disallow_mimalloc_arenas: false }
        );
        assert_eq!(
            worker_memory_budget_for_ram(Some(64 * 1024)),
            WorkerMemoryBudget { soft_rss_mb: 1024, max_rss_mb: 1536, rmeta_cache_mb: 128, disallow_mimalloc_arenas: false }
        );

        let find = |env: &[(std::ffi::OsString, std::ffi::OsString)], key: &str| {
            env.iter().find(|(k, _)| k == key).map(|(_, v)| v.to_str().unwrap().to_string())
        };
        let mut high_env = Vec::new();
        apply_worker_memory_env(&mut high_env, worker_memory_budget_for_ram(Some(32 * 1024)));
        assert_eq!(find(&high_env, names::RMETA_CACHE_MB).as_deref(), Some("128"));
        assert_eq!(find(&high_env, names::WORKER_SOFT_RSS_MB).as_deref(), Some("1024"));
        assert_eq!(find(&high_env, names::WORKER_MAX_RSS_MB).as_deref(), Some("1536"));
        assert_eq!(find(&high_env, "MIMALLOC_DISALLOW_ARENA_ALLOC"), None);
        assert_eq!(find(&high_env, "MIMALLOC_ARENA_RESERVE"), None);
        assert_eq!(find(&high_env, "MIMALLOC_PURGE_DELAY"), None);

        let mut low_env = Vec::new();
        apply_worker_memory_env(&mut low_env, worker_memory_budget_for_ram(Some(8 * 1024)));
        assert_eq!(find(&low_env, names::RMETA_CACHE_MB).as_deref(), Some("32"));
        assert_eq!(find(&low_env, names::WORKER_SOFT_RSS_MB).as_deref(), Some("360"));
        assert_eq!(find(&low_env, names::WORKER_MAX_RSS_MB).as_deref(), Some("576"));
        assert_eq!(find(&low_env, "MIMALLOC_DISALLOW_ARENA_ALLOC").as_deref(), Some("1"));
        assert_eq!(find(&low_env, "MIMALLOC_ARENA_RESERVE").as_deref(), Some("0"));
        assert_eq!(find(&low_env, "MIMALLOC_PURGE_DELAY").as_deref(), Some("500"));

        assert_eq!(parse_meminfo_total_mib("MemTotal:       32768000 kB\nMemFree: 100 kB\n"), Some(32000));
        assert_eq!(parse_meminfo_total_mib("MemTotal: 0 kB\n"), None);
        assert_eq!(parse_meminfo_total_mib("MemFree: 100 kB\n"), None);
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

        assert_eq!(live_berth_wait_for(&make_job(&fresh, true, vec![]), 4, 2, 10), Duration::ZERO, "prewarm never waits");
        assert_eq!(
            live_berth_wait_for(&make_job(&plain, false, vec![PathBuf::from("src/lib.rs")]), 1, 1, 10),
            Duration::from_millis(300),
            "delta edits wait 300ms for a live warm worker"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&plain, false, vec![]), 1, 1, 10),
            Duration::from_millis(300),
            "warm single builds wait 300ms for a live worker instead of cold-spawning"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&plain, false, vec![]), 4, 2, 10),
            Duration::from_millis(300),
            "warm concurrent builds wait 300ms for live workers"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 1, 0, 10),
            Duration::ZERO,
            "cold TREE_FRESH builds boot initial workers immediately at live_count == 0"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 1, 2, 10),
            Duration::from_millis(100),
            "cold TREE_FRESH builds reuse warm daemons before scaling past initial burst"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 1, 4, 10),
            Duration::from_millis(150),
            "cold TREE_FRESH builds wait 150ms before spawning beyond 4 live workers"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&fresh, false, vec![]), 2, 1, 10),
            Duration::from_millis(150),
            "concurrent cold TREE_FRESH builds wait 150ms to avoid spawn storms"
        );

        // Cold builds with TREE_COLD alone (e.g. incremental=true in Cargo.toml) must follow
        // the exact same cold berth-wait policy as TREE_FRESH.
        let cold_only = ConductorEnv::from_text_pairs(&[(names::TREE_COLD, "1")]);
        assert_eq!(
            live_berth_wait_for(&make_job(&cold_only, false, vec![]), 1, 0, 14),
            Duration::ZERO,
            "cold TREE_COLD builds boot initial workers immediately at live_count == 0"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&cold_only, false, vec![]), 1, 2, 14),
            Duration::from_millis(100),
            "cold TREE_COLD builds wait 100ms when 1..3 live workers exist"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&cold_only, false, vec![]), 1, 4, 14),
            Duration::from_millis(150),
            "cold TREE_COLD builds wait 150ms when >= 4 live workers exist"
        );
        assert_eq!(
            live_berth_wait_for(&make_job(&cold_only, false, vec![]), 2, 1, 14),
            Duration::from_millis(150),
            "concurrent cold TREE_COLD builds wait 150ms"
        );
    }

    #[test]
    fn dynamic_request_rss_budget_scales_to_40_percent_host_ram_and_respects_overrides() {
        // 36 GiB M4 Pro with 14 workers: 40% = 14745 MiB -> 1053 soft / 1579 max.
        let (soft36, max36) = dynamic_request_rss_budget_mb(Some(36 * 1024), 14);
        assert!((1024..=1280).contains(&soft36), "36 GiB / 14w soft={soft36}");
        assert!(u64::from(soft36) * 14 <= (36 * 1024 * 40) / 100);
        assert!((1536..=2048).contains(&max36), "36 GiB / 14w max={max36}");

        // 24 GiB MBP with 10 workers: keeps >= 1024 MiB soft / 1536 MiB max to avoid mid-build recycles.
        let (soft24, max24) = dynamic_request_rss_budget_mb(Some(24 * 1024), 10);
        assert!(soft24 >= 1024 && max24 >= 1536, "24 GiB / 10w soft={soft24} max={max24}");

        // 16 GiB with 8 workers & 8 GiB with 8 workers scale cleanly.
        let (soft16, _) = dynamic_request_rss_budget_mb(Some(16 * 1024), 8);
        let (soft8, _) = dynamic_request_rss_budget_mb(Some(8 * 1024), 8);
        assert!(soft16 > soft8 && soft8 >= 360, "soft16={soft16} soft8={soft8}");

        // Unknown RAM falls back cleanly to conservative floor.
        assert_eq!(dynamic_request_rss_budget_mb(None, 10), (360, 576));

        // `apply_request_rss_budget` injects defaults without clobbering explicit user overrides.
        let mut auto_env = ConductorEnv::default();
        apply_request_rss_budget(&mut auto_env, Some(36 * 1024), 14);
        assert_eq!(auto_env.text(names::WORKER_SOFT_RSS_MB), Some(soft36.to_string().as_str()));
        assert_eq!(auto_env.text(names::WORKER_MAX_RSS_MB), Some(max36.to_string().as_str()));

        let mut pinned = ConductorEnv::from_text_pairs(&[
            (names::WORKER_SOFT_RSS_MB, "0"),
            (names::WORKER_MAX_RSS_MB, "4096"),
        ]);
        apply_request_rss_budget(&mut pinned, Some(36 * 1024), 14);
        assert_eq!(pinned.text(names::WORKER_SOFT_RSS_MB), Some("0"));
        assert_eq!(pinned.text(names::WORKER_MAX_RSS_MB), Some("4096"));
    }

    #[test]
    fn effective_cache_dir_matches_dress_unit_default_and_explicit_override() {
        let root = Path::new("/tmp/wz-depot-root");
        let empty = ConductorEnv::default();
        assert_eq!(
            effective_cache_dir(&empty, Some(root)),
            Some(whizzler_depot::Depot::at(root.to_path_buf()).mono_dir())
        );
        assert_eq!(effective_cache_dir(&empty, None), None);
        let explicit = ConductorEnv::from_text_pairs(&[(names::CACHE_DIR, "/custom/mono")]);
        assert_eq!(
            effective_cache_dir(&explicit, Some(root)),
            Some(PathBuf::from("/custom/mono"))
        );
    }

    #[test]
    fn prewarm_zthreads_and_warmed_marker_and_recipe_selection() {
        let mut args = vec!["--crate-name".into(), "rg".into(), "-Zthreads=6".into(), "src/main.rs".into()];
        set_zthreads_for_lane(&mut args, crate::poolmap::Lane::Many);
        assert_eq!(args, vec!["--crate-name", "rg", "src/main.rs", "-Zthreads=2"]);
        assert_eq!(lane_for(&args), crate::poolmap::Lane::Many);

        let mut split = vec!["--crate-name".into(), "rg".into(), "-Z".into(), "threads=4".into(), "--".into(), "extra".into()];
        set_zthreads_for_lane(&mut split, crate::poolmap::Lane::One);
        assert_eq!(split, vec!["--crate-name", "rg", "-Zthreads=1", "--", "extra"]);
        assert_eq!(lane_for(&split), crate::poolmap::Lane::One);

        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-warmed-marker");
        berth::ready_quarters(&home).unwrap();
        let files = crate::poolmap::berth_files(&home, crate::poolmap::Lane::Many, 0);
        let mark = "a".repeat(64);
        assert!(!berth_is_warmed(&files, &mark));
        std::fs::write(&files.badge, badge_text(&mark, 4242)).unwrap();
        assert!(!berth_is_warmed(&files, &mark));
        std::fs::write(warmed_marker_path(&files), badge_text(&mark, 9999)).unwrap();
        assert!(!berth_is_warmed(&files, &mark), "stale pid must not count as warmed");
        std::fs::write(warmed_marker_path(&files), badge_text(&mark, 4242)).unwrap();
        assert!(berth_is_warmed(&files, &mark));
        assert!(!berth_is_warmed(&files, &"b".repeat(64)), "different mark must not count as warmed");

        // Recipe selection picks the executable with the most --extern deps and strips delta env.
        let shelf = home.join("target/debug");
        let make_recipe = |name: &str, exe: bool, argv: Vec<String>| crate::hotedit::recipe::Recipe {
            rlib: shelf.join("deps").join(name),
            depinfo: None,
            cwd: home.clone(),
            rustc: PathBuf::from("/tc/bin/rustc"),
            argv,
            envs: vec![
                ("CARGO_PKG_NAME".into(), name.into()),
                (names::DELTA.into(), "1".into()),
                (names::DELTA_BASELINE.into(), "/tmp/base".into()),
            ],
            pkg_home: None,
            tree_top: None,
            setup_print: "s1".into(),
            base_stamps: std::collections::BTreeMap::new(),
            krate: name.into(),
            exe,
            rlib_stamp: "1".into(),
            abi_stamp: "2".into(),
            env_deps: Vec::new(),
            macro_hashes: std::collections::BTreeMap::new(),
            metadata_copy: None,
            extern_stamps: Default::default(), extern_digests: Default::default(),
        };
        make_recipe("libhelper.rlib", false, vec!["--emit=link".into(), "--extern".into(), "a=1".into(), "--extern".into(), "b=2".into()]).write().unwrap();
        make_recipe("small_bin", true, vec!["--emit=dep-info,link".into(), "-Zthreads=8".into()]).write().unwrap();
        make_recipe("big_bin", true, vec!["--emit=dep-info,metadata,link".into(), "--extern=a=1".into(), "--extern".into(), "b=2".into()]).write().unwrap();

        let line = build_prewarm_request_line(&shelf, crate::poolmap::Lane::Many).expect("prewarm request");
        let parsed: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["prewarm"], true);
        assert_eq!(parsed["strip_incremental"], true);
        assert!(parsed.get("delta_rlib").is_none());
        assert!(parsed.get("changed_files").is_none());
        assert!(parsed.get("prune_untouched").is_none());
        let parsed_args: Vec<String> = serde_json::from_value(parsed["args"].clone()).unwrap();
        assert!(parsed_args.contains(&"--extern=a=1".to_string()), "picked exe with most externs: {parsed_args:?}");
        assert!(parsed_args.contains(&"--emit=metadata".to_string()));
        assert!(parsed_args.contains(&"-Zthreads=2".to_string()));
        let parsed_env: Vec<Vec<String>> = serde_json::from_value(parsed["env"].clone()).unwrap();
        assert!(!parsed_env.iter().any(|kv| kv[0] == names::DELTA || kv[0] == names::DELTA_BASELINE));

        let _ = std::fs::remove_dir_all(&home);
    }

    #[cfg(windows)]
    #[test]
    fn quell_pid_windows_terminates_lingering_child_after_grace() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn lingering ping child");
        let pid = child.id();
        assert!(berth::pid_is_alive(pid), "child must be alive before quell");

        // `closed == true` mirrors Unix and leaves the process untouched.
        quell_pid_windows(pid, true, Duration::from_millis(20));
        assert!(berth::pid_is_alive(pid), "closed=true must not terminate child");

        // `closed == false` terminates a lingering worker once grace expires.
        quell_pid_windows(pid, false, Duration::from_millis(40));
        assert!(!berth::pid_is_alive(pid), "lingering child must be terminated after grace");
        let _ = child.wait();
    }
}
