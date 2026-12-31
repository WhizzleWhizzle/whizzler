//! Lanes, berth choice, berth holds and the worker identity badge (§3.3.6, D10.1).

use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use wz_runtime::conductor::driver_contract::{fnv1a64, wants_parallel_frontend};
use wz_runtime::conductor::sha256::Sha256;

use crate::poolmap::{BERTH_LIMIT_COUNT, BerthFiles, Lane, berth_files};

/// Bumped whenever the identity inputs change meaning.
const BADGE_TAG: &str = "whizzler-crew/k2";
const BADGE_HEADER: &str = "crew-badge 1";

/// The lane a compile needs: rustc's parallel frontend is process-global.
pub fn lane_for(args: &[String]) -> Lane {
    if wants_parallel_frontend(args) { Lane::Many } else { Lane::One }
}

/// Maximum automatic workers per lane on warm builds (matches `budget::plan_cpu`'s
/// unreserved logical-core ceiling on 10-core hosts like Apple M1 Max).
pub const MAX_AUTO_BERTHS: usize = 10;
/// Maximum automatic workers per lane on cold wide bursts when host RAM permits
/// (e.g. 14 workers on a 14-core 24-36+ GiB machine).
pub const MAX_COLD_AUTO_BERTHS: usize = 14;
/// Environment variable alias allowing explicit override of pool worker count.
pub const POOL_WORKERS_ENV: &str = "WHIZZLER_POOL_WORKERS";

/// Workers per lane: the knob (1–32), else the CPU count (capped by active build
/// seats when known) clamped to 2–10 so workers match Cargo's logical concurrency
/// without spawning excess daemons beyond 10 on larger hosts.
pub fn berth_count(knob: Option<u32>, cpus: Option<usize>, seats: Option<usize>) -> u8 {
    match knob {
        Some(n) => n.clamp(1, u32::from(BERTH_LIMIT_COUNT)) as u8,
        None => cpus.unwrap_or(2).min(seats.unwrap_or(usize::MAX)).clamp(2, MAX_AUTO_BERTHS) as u8,
    }
}

/// Effective workers per lane, allowing cold wide bursts to scale with `SeatBoard` /
/// host cores up to [`MAX_COLD_AUTO_BERTHS`] (14) when physical RAM permits (`>= 24 GiB`),
/// scaling conservatively on 8–16 GiB hosts, and always respecting explicit worker overrides.
pub fn effective_berth_count(
    knob: Option<u32>,
    cpus: Option<usize>,
    seats: Option<usize>,
    cold: bool,
    total_ram_mib: Option<u64>,
) -> u8 {
    if let Some(n) = knob {
        return n.clamp(1, u32::from(BERTH_LIMIT_COUNT)) as u8;
    }
    if !cold {
        return berth_count(None, cpus, seats);
    }
    let ram_cap = match total_ram_mib {
        Some(ram) if ram >= 32 * 1024 => MAX_COLD_AUTO_BERTHS,
        Some(ram) if ram >= 24 * 1024 => MAX_AUTO_BERTHS,
        Some(ram) if ram >= 16 * 1024 => 8,
        Some(ram) => {
            let agg_mib = (ram.saturating_mul(40)) / 100;
            usize::try_from(agg_mib / 360).unwrap_or(2).clamp(2, 6)
        }
        None => MAX_AUTO_BERTHS,
    };
    cpus.unwrap_or(2)
        .min(seats.unwrap_or(usize::MAX))
        .clamp(2, ram_cap) as u8
}

/// Effective CPU ceiling for automatic berth sizing: prefers `perf_cores` when
/// explicitly supplied and positive, capped to `available_parallelism`, falling back
/// to `available_parallelism` whenever `perf_cores` is absent or zero.
pub fn auto_berth_cpus(perf_cores: Option<usize>, available_parallelism: Option<usize>) -> Option<usize> {
    match (perf_cores.filter(|&c| c > 0), available_parallelism.filter(|&c| c > 0)) {
        (Some(p), Some(a)) => Some(p.min(a)),
        (Some(p), None) => Some(p),
        (None, a) => a,
    }
}

/// Cached host CPU ceiling for automatic berth sizing. Uses `available_parallelism()`
/// so berth counts match `budget::plan_cpu`'s Cargo `-j` concurrency (e.g. 10 on
/// Apple M1 Max), preventing excess Cargo jobs from stalling in `busy_wait`.
pub fn host_berth_cpus() -> Option<usize> {
    static HOST_BERTH_CPUS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *HOST_BERTH_CPUS.get_or_init(|| {
        let avail = std::thread::available_parallelism().map(std::num::NonZeroUsize::get).ok();
        auto_berth_cpus(None, avail)
    })
}

/// The crate-affine key: crate name plus `-C extra-filename` / `-C metadata`, or the
/// `delta_rlib` file name when the arguments carry neither.
pub fn affinity_key(krate: &str, args: &[String], delta_rlib: Option<&Path>) -> String {
    let mut extra = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let value = if args[i] == "-C" {
            i += 1;
            args.get(i).map(String::as_str)
        } else {
            args[i].strip_prefix("-C")
        };
        if let Some(v) = value
            && (v.starts_with("extra-filename=") || v.starts_with("metadata="))
        {
            extra.push(v.to_string());
        }
        i += 1;
    }
    if extra.is_empty()
        && let Some(leaf) = delta_rlib.and_then(Path::file_name)
    {
        return leaf.to_string_lossy().into_owned();
    }
    format!("{krate}{}", extra.join(","))
}

/// The berths of a lane in the order they are tried: the preferred one first.
pub fn berth_order(key: &str, count: u8) -> Vec<u8> {
    let count = count.max(1);
    let first = (fnv1a64(key.as_bytes()) % u64::from(count)) as u8;
    (0..count).map(|i| (first + i) % count).collect()
}

/// Maximum simultaneous cold `whizzlerd-v2` spawns allowed across processes in one home.
/// Allowing 4 concurrent spawns lets `parallel_4_edit` warm all 4 workers in one wave
/// instead of serializing into two waves while still capping excess spawn storms.
pub const COLD_SPAWN_CONCURRENCY: usize = 4;

/// Maximum time a caller waits for a busy cold-spawn slot before retrying / falling back.
const SPAWN_GATE_WAIT: Duration = Duration::from_millis(250);

/// An exclusive, non-blocking hold on one berth; released on drop.
pub struct BerthHold {
    pub files: BerthFiles,
    /// True when the berth's live badge and socket were already verified under this hold.
    pub verified_live: bool,
    _file: File,
}

impl Drop for BerthHold {
    fn drop(&mut self) {
        // Explicitly release the OS advisory lock before closing the handle so a concurrent
        // `fork()` child that inherited the open file description on Unix cannot keep the
        // berth locked after this hold drops.
        let _ = self._file.unlock();
    }
}

/// Exclusive non-blocking hold on one cold-spawn gate slot; dropped immediately after
/// the spawned worker announces `READY` (before the compile runs).
pub struct SpawnGateHold {
    _file: File,
}

impl Drop for SpawnGateHold {
    fn drop(&mut self) {
        let _ = self._file.unlock();
    }
}

/// Acquires one of `COLD_SPAWN_CONCURRENCY` non-blocking cold-spawn gate locks under
/// `$WHIZZLER_HOME/crew/spawn-<n>.lock`.
pub fn try_take_spawn_slot(home: &Path) -> Option<SpawnGateHold> {
    let crew = crate::poolmap::crew_quarters(home);
    for slot in 0..COLD_SPAWN_CONCURRENCY {
        let path = crew.join(format!("spawn-{slot}.lock"));
        let Ok(file) = open_hold(&path) else { continue };
        if file.try_lock().is_ok() {
            return Some(SpawnGateHold { _file: file });
        }
    }
    None
}

/// Tries to acquire the first free berth in `berths` without extra `badge.is_file()` probes.
fn try_lock_any(home: &Path, lane: Lane, berths: &[u8]) -> Option<BerthHold> {
    for &berth in berths {
        let files = berth_files(home, lane, berth);
        let Ok(file) = open_hold(&files.hold) else { continue };
        if file.try_lock().is_ok() {
            return Some(BerthHold { files, verified_live: false, _file: file });
        }
    }
    None
}

/// Takes the first free berth of `order`, preferring already-warm berths (with an
/// existing badge file, trying the crate's affinity berth first) before claiming a
/// cold berth. Returns `None` when every berth is busy.
pub fn take_berth(home: &Path, lane: Lane, order: &[u8]) -> Option<BerthHold> {
    // Pass 1: reuse an already-warm idle worker (affinity berth first) to avoid
    // cold-spawning extra daemons during parallel builds in a fresh depot.
    for &berth in order {
        let files = berth_files(home, lane, berth);
        if !files.badge.is_file() {
            continue;
        }
        let Ok(file) = open_hold(&files.hold) else { continue };
        if file.try_lock().is_ok() {
            return Some(BerthHold { files, verified_live: false, _file: file });
        }
    }
    // Pass 2: all warm berths are busy (or none exist yet); claim a cold berth.
    try_lock_any(home, lane, order)
}

/// True when `pid` refers to a currently running process.
/// On Windows uses `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` +
/// `GetExitCodeProcess == STILL_ACTIVE`, treating `ERROR_ACCESS_DENIED`
/// conservatively as alive (matching `EPERM` on Unix).
pub(super) fn pid_is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let Ok(raw) = libc::pid_t::try_from(pid) else {
            return false;
        };
        if raw <= 1 {
            return false;
        }
        // SAFETY: `kill(pid, 0)` only checks process liveness without delivering a signal.
        if unsafe { libc::kill(raw, 0) } == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_ACCESS_DENIED: i32 = 5;
        const STILL_ACTIVE: u32 = 259;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
            fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        if pid == 0 {
            return false;
        }
        // SAFETY: plain kernel32 call querying process liveness for a numeric pid.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
        }
        let mut exit_code: u32 = 0;
        // SAFETY: `handle` is valid and closed immediately after querying.
        let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        unsafe { CloseHandle(handle) };
        ok != 0 && exit_code == STILL_ACTIVE
    }
    #[cfg(not(any(unix, windows)))]
    {
        pid > 0
    }
}

/// Returns whether `files` appears to host a live worker whose badge matches `mark`
/// (caller already checked `files.rendezvous.exists()`).
fn berth_has_live_worker_with_sock(files: &BerthFiles, mark: &str) -> bool {
    let Some((found_mark, Some(pid))) = read_badge(&files.badge) else {
        return false;
    };
    found_mark == mark && pid_is_alive(pid)
}

/// Returns whether `files` appears to host a live worker whose badge matches `mark`.
pub(crate) fn berth_has_live_worker(files: &BerthFiles, mark: &str) -> bool {
    files.rendezvous.exists() && berth_has_live_worker_with_sock(files, mark)
}

/// Fast path: walks `order` (affinity berth first) and immediately claims the first free
/// berth whose live worker badge matches `mark` without scanning the remaining berths.
/// When no matching live berth is immediately free, returns `Err((live, cold))`.
pub fn try_claim_live_or_partition(
    home: &Path,
    lane: Lane,
    order: &[u8],
    mark: &str,
) -> Result<BerthHold, (Vec<u8>, Vec<u8>)> {
    let mut live = Vec::with_capacity(order.len());
    let mut cold = Vec::with_capacity(order.len());
    for &berth in order {
        let files = berth_files(home, lane, berth);
        if !files.rendezvous.exists() {
            cold.push(berth);
            continue;
        }
        if let Ok(file) = open_hold(&files.hold)
            && file.try_lock().is_ok()
        {
            if berth_has_live_worker_with_sock(&files, mark) {
                return Ok(BerthHold { files, verified_live: true, _file: file });
            }
            drop(file);
            cold.push(berth);
            continue;
        }
        if berth_has_live_worker_with_sock(&files, mark) {
            live.push(berth);
        } else {
            cold.push(berth);
        }
    }
    Err((live, cold))
}

/// Tries to claim any currently-free berth in `order` hosting a live worker matching `mark`.
fn try_claim_any_live(home: &Path, lane: Lane, order: &[u8], mark: &str) -> Option<BerthHold> {
    for &berth in order {
        let files = berth_files(home, lane, berth);
        if !files.rendezvous.exists() {
            continue;
        }
        let Ok(file) = open_hold(&files.hold) else { continue };
        if file.try_lock().is_ok() && berth_has_live_worker_with_sock(&files, mark) {
            return Some(BerthHold { files, verified_live: true, _file: file });
        }
    }
    None
}

/// Splits `order` into `(live, cold)` berth indices according to whether each berth
/// currently hosts a live worker whose badge matches `mark`.
pub fn partition_berths(home: &Path, lane: Lane, order: &[u8], mark: &str) -> (Vec<u8>, Vec<u8>) {
    let mut live = Vec::with_capacity(order.len());
    let mut cold = Vec::with_capacity(order.len());
    for &berth in order {
        let files = berth_files(home, lane, berth);
        if berth_has_live_worker(&files, mark) {
            live.push(berth);
        } else {
            cold.push(berth);
        }
    }
    (live, cold)
}

/// Acquires a berth with fast-path live claiming, demand-gated `live_wait` (never skipped
/// merely because `live.len() < active_builds`), and paced cold-spawn gating so bursty
/// cold builds ramp cleanly (`2 -> 4 -> 6 -> ...`) instead of spawning 10 daemons at once.
pub fn acquire_berth_paced(
    home: &Path,
    lane: Lane,
    order: &[u8],
    mark: &str,
    prewarm: bool,
    busy_wait: Duration,
    mut live_wait_for: impl FnMut(usize) -> Duration,
) -> Option<(BerthHold, Option<SpawnGateHold>)> {
    let (live, cold) = match try_claim_live_or_partition(home, lane, order, mark) {
        Ok(hold) => return Some((hold, None)),
        Err(parts) => parts,
    };

    let live_wait = live_wait_for(live.len());
    if !live.is_empty() && !live_wait.is_zero() {
        let deadline = Instant::now() + live_wait;
        let poll = Duration::from_millis(2);
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::sleep(poll.min(deadline - now));
            if let Some(hold) = try_claim_any_live(home, lane, order, mark) {
                return Some((hold, None));
            }
        }
    }

    if !cold.is_empty() {
        if prewarm {
            if let Some(hold) = try_lock_any(home, lane, &cold) {
                return Some((hold, None));
            }
        } else {
            // Pace concurrent cold spawns to `COLD_SPAWN_CONCURRENCY`: callers that hit
            // the spawn gate poll for newly-booted live workers to free up first, then
            // honor `live_wait_for(new_live_count)` once live workers appear.
            let gate_deadline = Instant::now() + SPAWN_GATE_WAIT;
            let poll = Duration::from_millis(4);
            let mut waited_on_gate = false;
            loop {
                if let Some(slot) = try_take_spawn_slot(home) {
                    if waited_on_gate {
                        // Other workers just finished booting while we waited on the gate:
                        // give newly-live workers a chance to serve this unit before paying
                        // for another cold spawn.
                        match try_claim_live_or_partition(home, lane, order, mark) {
                            Ok(hold) => return Some((hold, None)),
                            Err((now_live, now_cold)) => {
                                if !now_live.is_empty() {
                                    drop(slot);
                                    let extra_wait = live_wait_for(now_live.len());
                                    if !extra_wait.is_zero() {
                                        let extra_deadline = Instant::now() + extra_wait;
                                        loop {
                                            let now = Instant::now();
                                            if now >= extra_deadline {
                                                break;
                                            }
                                            std::thread::sleep(Duration::from_millis(2).min(extra_deadline - now));
                                            if let Some(hold) = try_claim_any_live(home, lane, order, mark) {
                                                return Some((hold, None));
                                            }
                                        }
                                    }
                                    if let Some(reacquired) = try_take_spawn_slot(home)
                                        && let Some(hold) = try_lock_any(home, lane, &now_cold)
                                    {
                                        return Some((hold, Some(reacquired)));
                                    }
                                    waited_on_gate = false;
                                    if Instant::now() >= gate_deadline {
                                        break;
                                    }
                                    continue;
                                }
                                if let Some(hold) = try_lock_any(home, lane, &now_cold) {
                                    return Some((hold, Some(slot)));
                                }
                                break;
                            }
                        }
                    }
                    if let Some(hold) = try_lock_any(home, lane, &cold) {
                        return Some((hold, Some(slot)));
                    }
                    break;
                }
                waited_on_gate = true;
                let now = Instant::now();
                if now >= gate_deadline {
                    break;
                }
                std::thread::sleep(poll.min(gate_deadline - now));
                if let Some(hold) = try_claim_any_live(home, lane, order, mark) {
                    return Some((hold, None));
                }
            }
            if let Some(hold) = try_claim_any_live(home, lane, order, mark) {
                return Some((hold, None));
            }
            if let Some(hold) = try_lock_any(home, lane, &cold) {
                return Some((hold, None));
            }
        }
    }

    if !busy_wait.is_zero() {
        let deadline = Instant::now() + busy_wait;
        let poll = Duration::from_millis(4);
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::sleep(poll.min(deadline - now));
            if let Some(hold) = try_claim_any_live(home, lane, order, mark) {
                return Some((hold, None));
            }
            if let Some(hold) = try_lock_any(home, lane, order) {
                return Some((hold, None));
            }
        }
    }
    None
}

/// Acquires a berth from a precomputed `(live, cold)` partition, preferring free live
/// berths, waiting up to `live_wait` whenever matching live workers exist (regardless of
/// `active_builds`, so warm concurrent builds reuse resident workers instead of
/// cold-spawn storming), then falling back to `cold`, and finally polling `order` for up
/// to `busy_wait`.
#[allow(clippy::too_many_arguments)]
pub fn take_from_partition(
    home: &Path,
    lane: Lane,
    order: &[u8],
    live: &[u8],
    cold: &[u8],
    live_wait: Duration,
    busy_wait: Duration,
    _active_builds: usize,
) -> Option<BerthHold> {
    if let Some(hold) = try_lock_any(home, lane, live) {
        return Some(hold);
    }
    if !live.is_empty() && !live_wait.is_zero() {
        let deadline = Instant::now() + live_wait;
        let poll = Duration::from_millis(2);
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::sleep(poll.min(deadline - now));
            if let Some(hold) = try_lock_any(home, lane, live) {
                return Some(hold);
            }
        }
    }
    if let Some(hold) = try_lock_any(home, lane, cold) {
        return Some(hold);
    }
    if !busy_wait.is_zero() {
        let deadline = Instant::now() + busy_wait;
        let poll = Duration::from_millis(4);
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::sleep(poll.min(deadline - now));
            if let Some(hold) = try_lock_any(home, lane, order) {
                return Some(hold);
            }
        }
    }
    None
}

/// Takes the first free berth in `order` that already hosts a live worker matching
/// `mark`, preserving relative affinity order; falls back to the first free cold or
/// mismatched berth in `order` only when every matching live berth is busy.
pub fn take_live_or_cold_berth(home: &Path, lane: Lane, order: &[u8], mark: &str) -> Option<BerthHold> {
    take_live_or_cold_berth_with_wait(home, lane, order, mark, Duration::ZERO)
}

/// Like [`take_live_or_cold_berth`], but when matching live workers exist and all of
/// them are momentarily busy, polls them for up to `live_wait` before falling back to
/// a cold berth (preventing bursty warm/delta compiles from triggering unnecessary
/// simultaneous cold daemon spawns). When no matching live worker exists, falls back
/// to a cold berth immediately without waiting.
pub fn take_live_or_cold_berth_with_wait(
    home: &Path,
    lane: Lane,
    order: &[u8],
    mark: &str,
    live_wait: Duration,
) -> Option<BerthHold> {
    take_live_or_cold_berth_with_busy_wait(home, lane, order, mark, live_wait, Duration::ZERO)
}

/// Like [`take_live_or_cold_berth_with_wait`], and when every berth in `order` (both
/// live and cold) is currently occupied, polls `order` for up to `busy_wait` before
/// returning `None`. This lets excess Cargo jobs (e.g. jobs 13–14 on a 12-berth pool)
/// reuse the next resident worker that finishes instead of spawning standalone `rustc`.
pub fn take_live_or_cold_berth_with_busy_wait(
    home: &Path,
    lane: Lane,
    order: &[u8],
    mark: &str,
    live_wait: Duration,
    busy_wait: Duration,
) -> Option<BerthHold> {
    take_live_or_cold_berth_for_builds(home, lane, order, mark, live_wait, busy_wait, 1)
}

/// Like [`take_live_or_cold_berth_with_busy_wait`], and skips `live_wait` whenever
/// fewer than `active_builds` live workers exist so concurrent builds (e.g.
/// `parallel_4_edit`) immediately claim free cold berths instead of sleeping on a
/// single busy live worker.
pub fn take_live_or_cold_berth_for_builds(
    home: &Path,
    lane: Lane,
    order: &[u8],
    mark: &str,
    live_wait: Duration,
    busy_wait: Duration,
    active_builds: usize,
) -> Option<BerthHold> {
    let (live, cold) = partition_berths(home, lane, order, mark);
    take_from_partition(home, lane, order, &live, &cold, live_wait, busy_wait, active_builds)
}

/// A berth's hold file is opened exactly like the kit lock: owner-only, never through
/// a symlink.
fn open_hold(path: &Path) -> std::io::Result<File> {
    crate::chores::burrow::kit_lock_handle(path)
}

/// What a worker is: the daemon and plugin files, the backend ID, the claimed root,
/// any explicit `WHIZZLER_CORE_LIB` override, and the generic-instance cache folder it was
/// born with (the pipeline picks those once per process, so a worker never serves a build
/// that names another one).
pub struct CrewIdentity<'a> {
    pub whizzlerd: &'a Path,
    pub plugin: &'a Path,
    pub engine_id: &'a str,
    pub claimed_root: Option<&'a Path>,
    pub generic_cache: Option<&'a OsStr>,
    pub cache_dir: Option<&'a OsStr>,
    pub core_lib: Option<&'a OsStr>,
}

impl CrewIdentity<'_> {
    /// The badge mark written into the badge (hex).
    pub fn badge_mark(&self) -> String {
        let mut h = Sha256::new();
        h.field(BADGE_TAG);
        for file in [self.whizzlerd, self.plugin] {
            let canonical = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
            h.field(canonical.as_os_str().as_encoded_bytes());
            h.field(inode_stamp(&canonical));
        }
        h.field(self.engine_id);
        match self.claimed_root {
            Some(root) => h.field(root.as_os_str().as_encoded_bytes()),
            None => h.field("none"),
        }
        match self.generic_cache {
            Some(folder) => h.field(folder.as_encoded_bytes()),
            None => h.field("unset"),
        }
        match self.cache_dir {
            Some(folder) => h.field(folder.as_encoded_bytes()),
            None => h.field("unset"),
        }
        match self.core_lib {
            Some(path) => {
                h.field("set");
                let p = Path::new(path);
                let canonical = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                h.field(canonical.as_os_str().as_encoded_bytes());
                h.field(inode_stamp(&canonical));
            }
            None => h.field("unset"),
        }
        h.hex()
    }
}

/// Hardlink-invariant artifact stamp (`dev ino len mtime`, omitting `ctime`).
pub use whizzler_depot::artifact_stamp;

/// `dev ino len mtime ctime` of a file (len and mtime only off Unix/Windows).
pub fn inode_stamp(path: &Path) -> String {
    #[cfg(unix)]
    {
        let Ok(meta) = std::fs::metadata(path) else { return "missing".to_string() };
        use std::os::unix::fs::MetadataExt;
        format!("{} {} {} {}.{} {}.{}", meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec(), meta.ctime(), meta.ctime_nsec())
    }
    #[cfg(windows)]
    {
        let ntfs = whizzler_depot::InodeStamp::at(path).and_then(|s| {
            if s.len == 0 && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
                let real = std::fs::canonicalize(path)?;
                whizzler_depot::InodeStamp::at(&real)
            } else {
                Ok(s)
            }
        });
        if let Ok(s) = ntfs {
            let fmt_ns = |ns: i128| format!("{}.{}", ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
            return format!("{} {} {} {} {}", s.dev, s.ino, s.len, fmt_ns(s.mtime_ns), fmt_ns(s.ctime_ns));
        }
        let Ok(meta) = std::fs::metadata(path) else { return "missing".to_string() };
        let mtime = meta.modified().map_or(0, |t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        format!("{} {mtime}", meta.len())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let Ok(meta) = std::fs::metadata(path) else { return "missing".to_string() };
        let mtime = meta.modified().map_or(0, |t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        format!("{} {mtime}", meta.len())
    }
}

/// The badge text for a worker with this badge mark and pid.
pub fn badge_text(mark: &str, pid: u32) -> String {
    format!("{BADGE_HEADER}\n{mark}\npid {pid}\n")
}

/// Reads the badge mark and optional `pid <n>` line in a single file read.
fn read_badge(badge: &Path) -> Option<(String, Option<u32>)> {
    let text = std::fs::read_to_string(badge).ok()?;
    let mut lines = text.lines();
    (lines.next()? == BADGE_HEADER).then_some(())?;
    let print = lines.next()?.trim();
    if !(print.len() == 64 && print.bytes().all(|b| b.is_ascii_hexdigit())) {
        return None;
    }
    let pid = lines.find_map(|line| line.strip_prefix("pid ")).and_then(|p| p.trim().parse::<u32>().ok());
    Some((print.to_string(), pid))
}

/// The badge mark a badge records, if it is well formed.
pub fn badge_fingerprint(badge: &Path) -> Option<String> {
    read_badge(badge).map(|(mark, _)| mark)
}

/// The rendezvous directory must be a real directory owned by us and private.
pub fn quarters_are_private(dir: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(dir).map_err(|e| format!("{} cannot be read ({e})", dir.display()))?;
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != crate::poolmap::berths::crew_owner_uid() {
            return Err(format!("{} belongs to another user", dir.display()));
        }
        if meta.mode() & 0o022 != 0 {
            return Err(format!("{} is writable by others", dir.display()));
        }
    }
    Ok(())
}

/// Creates the crew directory and the socket directory, both owner-only.
pub fn ready_quarters(home: &Path) -> Result<PathBuf, String> {
    let crew = crate::poolmap::crew_quarters(home);
    whizzler_depot::mint_owner_dirs(&crew).map_err(|e| format!("cannot create {} ({e})", crew.display()))?;
    quarters_are_private(&crew)?;
    let rendezvous = crate::poolmap::rendezvous_dir(home);
    if rendezvous != crew {
        whizzler_depot::mint_owner_dirs(&rendezvous).map_err(|e| format!("cannot create {} ({e})", rendezvous.display()))?;
        if let Some(parent) = rendezvous.parent() {
            quarters_are_private(parent)?;
        }
        quarters_are_private(&rendezvous)?;
    }
    if !crate::poolmap::socket_paths_fit(&rendezvous) {
        return Err(format!("socket paths under {} are too long", rendezvous.display()));
    }
    Ok(rendezvous)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().copied().map(String::from).collect()
    }

    #[test]
    fn berth_lanes_follow_the_shared_threads_rule() {
        assert_eq!(lane_for(&s(&["--crate-name", "a"])), Lane::One);
        assert_eq!(lane_for(&s(&["-Zthreads=1"])), Lane::One);
        assert_eq!(lane_for(&s(&["-Zthreads=4"])), Lane::Many);
        assert_eq!(lane_for(&s(&["-Zthreads=4", "-Zthreads=1"])), Lane::One, "the last flag wins");
        assert_eq!(lane_for(&s(&["-Z", "threads=8"])), Lane::Many);
    }

    #[test]
    fn berth_count_clamps_knob_and_cpus() {
        assert_eq!(berth_count(None, Some(1), None), 2);
        assert_eq!(berth_count(None, Some(6), None), 6);
        assert_eq!(berth_count(None, Some(7), None), 7);
        assert_eq!(berth_count(None, Some(8), None), 8);
        assert_eq!(berth_count(None, Some(10), None), 10);
        assert_eq!(berth_count(None, Some(12), None), 10);
        assert_eq!(berth_count(None, Some(14), None), 10);
        assert_eq!(berth_count(None, Some(20), None), 10);
        assert_eq!(berth_count(None, Some(64), None), 10);
        assert_eq!(berth_count(None, Some(16), Some(4)), 4);
        assert_eq!(berth_count(None, Some(16), Some(1)), 2);
        assert_eq!(berth_count(None, Some(16), Some(12)), 10);
        assert_eq!(berth_count(None, Some(16), Some(16)), 10);
        assert_eq!(berth_count(Some(99), Some(4), Some(2)), 32);
        assert_eq!(berth_count(Some(1), Some(4), Some(8)), 1);
    }

    #[test]
    fn effective_berth_count_scales_cold_wide_bursts_with_ram_and_respects_override() {
        // Cold wide bursts scale to 14 workers on >= 32 GiB hosts, 10 on 24 GiB (keeping
        // >= 1024 MiB soft RSS/worker within ~42% RAM), 8 on 16 GiB, and <= 6 on <= 8 GiB.
        assert_eq!(effective_berth_count(None, Some(14), Some(14), true, Some(36 * 1024)), 14);
        assert_eq!(effective_berth_count(None, Some(14), Some(14), true, Some(24 * 1024)), 10);
        assert_eq!(effective_berth_count(None, Some(20), Some(20), true, Some(64 * 1024)), 14);
        assert_eq!(effective_berth_count(None, Some(14), Some(14), true, Some(16 * 1024)), 8);
        assert_eq!(effective_berth_count(None, Some(14), Some(14), true, Some(8 * 1024)), 6);
        assert_eq!(effective_berth_count(None, Some(14), Some(14), true, Some(4 * 1024)), 4);
        // Warm builds keep the MAX_AUTO_BERTHS (10) ceiling.
        assert_eq!(effective_berth_count(None, Some(14), Some(14), false, Some(36 * 1024)), 10);
        // Explicit override always wins.
        assert_eq!(effective_berth_count(Some(6), Some(14), Some(14), true, Some(36 * 1024)), 6);
        assert_eq!(effective_berth_count(Some(16), Some(14), Some(14), true, Some(8 * 1024)), 16);
    }

    #[test]
    fn auto_berth_cpus_caps_to_perf_cores_and_respects_explicit_knob() {
        // Apple M1 Max: 8 P-cores, 10 logical cores -> auto berth_count = 8.
        let m1_max = auto_berth_cpus(Some(8), Some(10));
        assert_eq!(m1_max, Some(8));
        assert_eq!(berth_count(None, m1_max, Some(10)), 8);
        // Explicit env knob always bypasses the P-core cap.
        assert_eq!(berth_count(Some(12), m1_max, Some(8)), 12);
        assert_eq!(berth_count(Some(4), m1_max, Some(10)), 4);
        // Fallbacks when perf cores are unavailable, zero, or exceed available_parallelism.
        assert_eq!(auto_berth_cpus(Some(12), Some(10)), Some(10));
        assert_eq!(auto_berth_cpus(Some(0), Some(10)), Some(10));
        assert_eq!(auto_berth_cpus(None, Some(10)), Some(10));
        assert_eq!(auto_berth_cpus(None, None), None);
        let avail = std::thread::available_parallelism().map(std::num::NonZeroUsize::get).ok();
        assert_eq!(host_berth_cpus(), avail, "host_berth_cpus must match available_parallelism so berths match Cargo -j");
        if let Some(cpus) = avail {
            assert_eq!(
                berth_count(None, host_berth_cpus(), Some(cpus)),
                cpus.clamp(2, MAX_AUTO_BERTHS) as u8,
            );
        }
    }

    #[test]
    fn take_live_or_cold_berth_for_builds_waits_for_live_worker_even_under_concurrent_builds() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-live-wait-concurrent");
        ready_quarters(&home).unwrap();
        let mark = "c".repeat(64);
        let pid = std::process::id();

        let f0 = berth_files(&home, Lane::Many, 0);
        std::fs::write(&f0.badge, badge_text(&mark, pid)).unwrap();
        std::fs::write(&f0.rendezvous, b"").unwrap();
        let held = take_berth(&home, Lane::Many, &[0]).unwrap();

        // Even when `live.len() (1) < active_builds (4)`, must wait up to `live_wait` and
        // reuse the live warm worker when it frees up instead of immediately cold-spawning!
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            drop(held);
        });
        let hold = take_live_or_cold_berth_for_builds(
            &home,
            Lane::Many,
            &[0, 1],
            &mark,
            Duration::from_millis(300),
            Duration::ZERO,
            4,
        )
        .unwrap();
        releaser.join().unwrap();
        assert_eq!(hold.files.berth, 0, "must reuse live warm worker instead of cold-spawning berth 1");

        // When the live worker stays busy past `live_wait`, falls back to cold berth 1.
        let fallback = take_live_or_cold_berth_for_builds(
            &home,
            Lane::Many,
            &[0, 1],
            &mark,
            Duration::from_millis(20),
            Duration::ZERO,
            4,
        )
        .unwrap();
        assert_eq!(fallback.files.berth, 1);

        drop(fallback);
        drop(hold);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn acquire_berth_paced_fast_claims_live_and_gates_cold_spawns() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-paced");
        ready_quarters(&home).unwrap();
        let mark = "e".repeat(64);
        let pid = std::process::id();

        // Cold spawn gate caps simultaneous cold spawns at COLD_SPAWN_CONCURRENCY.
        let mut slots = Vec::new();
        for _ in 0..COLD_SPAWN_CONCURRENCY {
            slots.push(try_take_spawn_slot(&home).expect("spawn slot available"));
        }
        assert!(try_take_spawn_slot(&home).is_none(), "spawn gate must cap concurrent cold spawns");

        // While all cold-spawn slots are held, if a live worker becomes ready on berth 0,
        // `acquire_berth_paced` reuses it instead of cold-spawning berth 1.
        let home_bg = home.clone();
        let mark_bg = mark.clone();
        let booter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            let f0 = berth_files(&home_bg, Lane::One, 0);
            std::fs::write(&f0.badge, badge_text(&mark_bg, pid)).unwrap();
            std::fs::write(&f0.rendezvous, b"").unwrap();
        });
        let (hold, gate) = acquire_berth_paced(
            &home,
            Lane::One,
            &[1, 0],
            &mark,
            false,
            Duration::ZERO,
            |_| Duration::from_millis(100),
        )
        .expect("reused newly booted live worker");
        booter.join().unwrap();
        assert_eq!(hold.files.berth, 0);
        assert!(hold.verified_live);
        assert!(gate.is_none());

        drop((hold, slots));
        // Fast path: calling again with berth 0 free must NOT even invoke `live_wait_for`.
        let mut wait_called = false;
        let (fast, fast_gate) = acquire_berth_paced(
            &home,
            Lane::One,
            &[1, 0],
            &mark,
            false,
            Duration::ZERO,
            |_| {
                wait_called = true;
                Duration::from_millis(300)
            },
        )
        .unwrap();
        assert_eq!(fast.files.berth, 0);
        assert!(fast.verified_live);
        assert!(fast_gate.is_none());
        assert!(!wait_called, "fast-path live claim must skip live_wait_for and SeatBoard lookups");

        drop(fast);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn berth_affinity_is_stable_and_crate_specific() {
        let a = affinity_key("foo", &s(&["-C", "metadata=abc", "-Cextra-filename=-abc"]), None);
        assert_eq!(a, "foometadata=abc,extra-filename=-abc");
        assert_eq!(affinity_key("foo", &[], Some(Path::new("/t/libfoo-1.rlib"))), "libfoo-1.rlib");
        assert_eq!(affinity_key("foo", &[], None), "foo");
        let order = berth_order(&a, 6);
        assert_eq!(order.len(), 6);
        assert_eq!(order, berth_order(&a, 6), "deterministic");
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5], "every berth exactly once");
        assert_eq!(berth_order("x", 0), vec![0]);
    }

    #[test]
    fn berth_holds_are_exclusive_and_fall_through() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-hold");
        std::fs::create_dir_all(crate::poolmap::crew_quarters(&home)).unwrap();
        let first = take_berth(&home, Lane::One, &[1, 0]).unwrap();
        assert_eq!(first.files.berth, 1);
        let second = take_berth(&home, Lane::One, &[1, 0]).unwrap();
        assert_eq!(second.files.berth, 0, "a busy berth is skipped");
        assert!(take_berth(&home, Lane::One, &[1, 0]).is_none(), "all busy: the caller spawns rustc");
        drop(first);
        assert_eq!(take_berth(&home, Lane::One, &[1, 0]).unwrap().files.berth, 1);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn take_live_or_cold_berth_prefers_free_live_worker_over_cold_affinity() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-live-first");
        ready_quarters(&home).unwrap();
        let mark = "a".repeat(64);
        let pid = std::process::id();

        let (cold_affinity, live_other, live_held) = (0u8, 1u8, 2u8);
        for b in [live_other, live_held] {
            let f = berth_files(&home, Lane::One, b);
            std::fs::write(&f.badge, badge_text(&mark, pid)).unwrap();
            std::fs::write(&f.rendezvous, b"").unwrap();
        }
        // Hold `live_held` so it is busy.
        let held = take_berth(&home, Lane::One, &[live_held]).unwrap();

        // Order puts cold_affinity first, then live_other, then live_held:
        // must pick free `live_other` instead of spawning a cold worker on `cold_affinity`.
        let first = take_live_or_cold_berth(&home, Lane::One, &[cold_affinity, live_other, live_held], &mark).unwrap();
        assert_eq!(first.files.berth, live_other, "free matching live berth must beat cold affinity");

        // Now all live berths are busy: must fall back to `cold_affinity`.
        let second = take_live_or_cold_berth(&home, Lane::One, &[cold_affinity, live_other, live_held], &mark).unwrap();
        assert_eq!(second.files.berth, cold_affinity, "must fall back to cold affinity when all live berths are busy");

        drop(second);
        drop(first);
        drop(held);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn take_live_or_cold_berth_with_wait_reuses_released_live_berth_and_skips_wait_when_cold() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-live-wait");
        ready_quarters(&home).unwrap();
        let mark = "b".repeat(64);
        let pid = std::process::id();

        // With zero live workers, even a large live_wait returns a cold berth immediately.
        let started = Instant::now();
        let immediate = take_live_or_cold_berth_with_wait(&home, Lane::Many, &[0, 1], &mark, Duration::from_secs(2)).unwrap();
        assert_eq!(immediate.files.berth, 0);
        assert!(started.elapsed() < Duration::from_millis(200));
        drop(immediate);

        // With one live berth held and released after 25 ms, waiter reuses the live berth
        // instead of cold-spawning on berth 1.
        let live_files = berth_files(&home, Lane::Many, 0);
        std::fs::write(&live_files.badge, badge_text(&mark, pid)).unwrap();
        std::fs::write(&live_files.rendezvous, b"").unwrap();
        let held = take_berth(&home, Lane::Many, &[0]).unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            drop(held);
        });
        let reused = take_live_or_cold_berth_with_wait(&home, Lane::Many, &[1, 0], &mark, Duration::from_millis(300)).unwrap();
        releaser.join().unwrap();
        assert_eq!(reused.files.berth, 0, "must reuse freed live berth instead of cold berth 1");

        // When the live berth stays held past live_wait, falls back cleanly to cold berth 1.
        let fallback = take_live_or_cold_berth_with_wait(&home, Lane::Many, &[1, 0], &mark, Duration::from_millis(20)).unwrap();
        assert_eq!(fallback.files.berth, 1);

        // When ALL berths (0 and 1) are busy, busy_wait acquires the first berth released
        // instead of immediately returning None.
        let releaser2 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(fallback);
        });
        let waited = take_live_or_cold_berth_with_busy_wait(
            &home,
            Lane::Many,
            &[0, 1],
            &mark,
            Duration::ZERO,
            Duration::from_millis(300),
        )
        .unwrap();
        releaser2.join().unwrap();
        assert_eq!(waited.files.berth, 1, "busy_wait must acquire the released berth");

        drop(waited);
        drop(reused);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn berth_identity_covers_files_engine_and_root() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let dir = crate::chores::burrow::scratch_den_in(&base, "pool-id");
        crate::chores::burrow::plant_files(&dir, &[("whizzlerd", b"d"), ("plugin", b"p")]);
        let (d, p) = (dir.join("whizzlerd"), dir.join("plugin"));
        let root = dir.join("root");
        let id = |engine: &str, root: Option<&Path>| {
            CrewIdentity { whizzlerd: &d, plugin: &p, engine_id: engine, claimed_root: root, generic_cache: None, cache_dir: None, core_lib: None }.badge_mark()
        };
        let base = id("whizzler:1", Some(&root));
        assert_eq!(base, id("whizzler:1", Some(&root)));
        assert_ne!(base, id("whizzler:2", Some(&root)));
        assert_ne!(base, id("whizzler:1", None), "the claimed root is part of the identity");
        assert_ne!(base, id("whizzler:1", Some(&dir)));
        let with_cache = |folder: &str| {
            let folder = OsStr::new(folder);
            CrewIdentity { whizzlerd: &d, plugin: &p, engine_id: "whizzler:1", claimed_root: Some(&root), generic_cache: Some(folder), cache_dir: None, core_lib: None }
                .badge_mark()
        };
        assert_ne!(base, with_cache("/elsewhere/generics"), "a custom generic-cache folder is part of the identity");
        assert_ne!(with_cache("/a/generics"), with_cache("/b/generics"), "workers never cross generic-cache folders");
        assert_eq!(with_cache("/a/generics"), with_cache("/a/generics"));
        assert_ne!(with_cache("0"), base, "a turned-off cache is an identity of its own");
        let with_mono = |folder: &str| {
            let folder = OsStr::new(folder);
            CrewIdentity { whizzlerd: &d, plugin: &p, engine_id: "whizzler:1", claimed_root: Some(&root), generic_cache: None, cache_dir: Some(folder), core_lib: None }
                .badge_mark()
        };
        assert_ne!(base, with_mono("/depot/ed1/mono"), "cache_dir is part of worker identity");
        assert_ne!(with_mono("/a/ed1/mono"), with_mono("/b/ed1/mono"));
        let with_core = |core: &str| {
            let core = OsStr::new(core);
            CrewIdentity { whizzlerd: &d, plugin: &p, engine_id: "whizzler:1", claimed_root: Some(&root), generic_cache: None, cache_dir: None, core_lib: Some(core) }
                .badge_mark()
        };
        assert_ne!(base, with_core("/a/libwhizzler_core.dylib"), "WHIZZLER_CORE_LIB must recycle workers");
        assert_ne!(with_core("/a/libwhizzler_core.dylib"), with_core("/b/libwhizzler_core.dylib"));
        std::fs::write(&p, "p2").unwrap();
        assert_ne!(base, id("whizzler:1", Some(&root)), "a rebuilt plugin changes the identity");
        let badge = dir.join("one-00.badge");
        std::fs::write(&badge, badge_text(&base, 42)).unwrap();
        assert_eq!(badge_fingerprint(&badge).as_deref(), Some(base.as_str()));
        assert_eq!(crate::poolmap::badge_pid(&badge), Some(42));
        std::fs::write(&badge, "crew-badge 1\nshort\n").unwrap();
        assert_eq!(badge_fingerprint(&badge), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn pid_is_alive_distinguishes_running_process_from_exited_child() {
        assert!(pid_is_alive(std::process::id()), "current process must be alive");
        assert!(!pid_is_alive(0), "pid 0 must not count as a live worker");

        #[cfg(unix)]
        let mut child = std::process::Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd").args(["/C", "exit 0"]).spawn().unwrap();
        let dead_pid = child.id();
        child.wait().unwrap();
        assert!(!pid_is_alive(dead_pid), "exited child pid {dead_pid} must be reported dead");

        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let home = crate::chores::burrow::scratch_den_in(&base, "pool-pid-liveness");
        ready_quarters(&home).unwrap();
        let mark = "f".repeat(64);
        let f = berth_files(&home, Lane::One, 0);
        std::fs::write(&f.rendezvous, b"").unwrap();
        std::fs::write(&f.badge, badge_text(&mark, std::process::id())).unwrap();
        assert!(berth_has_live_worker(&f, &mark));
        std::fs::write(&f.badge, badge_text(&mark, dead_pid)).unwrap();
        assert!(!berth_has_live_worker(&f, &mark), "stale badge with dead pid must not count as live");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn inode_stamp_populates_dev_ino_ctime_and_catches_same_size_mtime_overwrite() {
        let dir = crate::chores::burrow::scratch_den("berth-inode-stamp");
        let file = dir.join("plugin.bin");
        assert_eq!(inode_stamp(&file), "missing");
        std::fs::write(&file, b"payload-v1").unwrap();
        let orig_mtime = std::fs::metadata(&file).unwrap().modified().unwrap();

        let before = inode_stamp(&file);
        let parts: Vec<&str> = before.split(' ').collect();
        assert_eq!(parts.len(), 5, "expected 5-field stamp (dev ino len mtime ctime), got {before:?}");
        assert_ne!(parts[0].parse::<u64>().unwrap(), 0, "dev must be non-zero: {before:?}");
        assert_ne!(parts[1].parse::<u64>().unwrap(), 0, "ino must be non-zero: {before:?}");
        assert_eq!(parts[2].parse::<u64>().unwrap(), 10);

        std::thread::sleep(Duration::from_millis(35));
        std::fs::write(&file, b"payload-v2").unwrap();
        std::fs::File::options().write(true).open(&file).unwrap().set_modified(orig_mtime).unwrap();
        let after = inode_stamp(&file);
        let after_parts: Vec<&str> = after.split(' ').collect();
        assert_eq!(after_parts.len(), 5);
        assert_eq!(after_parts[2], parts[2], "same byte length");
        assert_eq!(after_parts[3], parts[3], "same spoofed mtime");
        assert_ne!(after_parts[4], parts[4], "ctime must change on in-place overwrite");
        assert_ne!(after, before);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
