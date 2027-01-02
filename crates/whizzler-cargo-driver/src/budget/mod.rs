//! CPU budget policy and the cross-build scheduler (part B; §4.6, Appendix A §2).
//!
//! The policy (`plan_cpu`) is pure; the machine facts come from `read_host_load` with
//! bounded probes. The scheduler seats live in `seats`.

pub mod critpath;
pub mod seats;

use std::path::Path;
use std::time::Duration;

use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::envplan::names;
use crate::seams::CpuBudget;

pub use seats::{
    active_unit_count, clamp_child_qos, memory_capped_seats, probe_host_memory, register_active_unit, take_seat,
    ActiveUnitGuard, MemorySnapshot, SeatBoard, SeatHold, SeatWaitReason, DEFAULT_SEAT_MEMORY_BYTES,
    SCHEDULER_LEAF,
};

/// Most frontend threads the adaptive rule hands out on warm builds.
pub const FRONTEND_THREADS_LIMIT: u32 = 4;
/// Most frontend threads the adaptive rule hands out on solo cold direct-`rustc` builds.
pub const COLD_FRONTEND_THREADS_LIMIT: u32 = 6;
/// Upper bound for dynamic solo-tail direct-`rustc` `-Zthreads` scaling.
/// Capped at 8 (matching Apple Silicon / workstation P-core sweet spot and avoiding
/// the 5x `TyCtxt` `mir_lower` contention cliff seen at `-Zthreads=10`).
pub const DYNAMIC_SOLO_ZTHREADS_LIMIT: u32 = 8;
/// Upper bound for dynamic pair-tail (`active == 2`) direct-`rustc` `-Zthreads` scaling.
pub const DYNAMIC_PAIR_ZTHREADS_LIMIT: u32 = 6;
/// Fixed `-Zthreads` target for resident `whizzlerd-v2` `Lane::Many` workers on cold wide bursts
/// (matching prewarm so workers never initialize Rayon at 6..8 threads).
pub const POOL_WIDE_ZTHREADS: u32 = 2;
/// The battery probe (`pmset`) gets at most this long.
pub const BATTERY_PROBE_LIMIT: Duration = Duration::from_secs(2);

/// Dynamic `-Zthreads` selection for direct `rustc` invocations based on the number of
/// concurrently active compile units (`active_units >= 1`) and logical host CPUs.
///
/// - Solo tail (`active == 1`): `min(host_cpus.saturating_sub(2).max(4), 8)` (capped to `host_cpus`).
/// - Low/medium concurrency (`active == 2..=6`): `(host_cpus / 2).clamp(2, 6)` (keeping heavy
///   mid-build crates on the proven cold-direct `-Zthreads=6` sweet spot even when short-lived
///   leaf crates are still finishing at launch time).
/// - Wide burst (`active >= 7`): `(host_cpus / 3).clamp(2, 4)` (capped to `host_cpus`)
///   so `active * Zthreads` avoids 14×10 oversubscription without crippling crates to 2 threads.
pub fn dynamic_direct_zthreads(active_units: usize, host_cpus: usize) -> u32 {
    let cpus = host_cpus.max(1);
    if cpus < 4 {
        return 1;
    }
    let active = active_units.max(1);
    let raw = match active {
        1 => cpus.saturating_sub(2).max(4).min(DYNAMIC_SOLO_ZTHREADS_LIMIT as usize),
        2..=6 => (cpus / 2).clamp(2, DYNAMIC_PAIR_ZTHREADS_LIMIT as usize),
        _ => (cpus / 3).clamp(2, 4),
    };
    raw.min(cpus) as u32
}

/// Applies an explicit CLI `--jobs-frontend N` override onto a planned [`CpuPlan`].
pub fn apply_frontend_jobs_override(plan: &mut CpuPlan, cli_frontend: Option<u32>) {
    if let Some(n) = cli_frontend.filter(|n| *n > 0) {
        plan.frontend_threads = n;
    }
}

/// Scales a [`CpuPlan`]'s `seats` and `jobs` gently when live available host memory is
/// tighter than `seats * DEFAULT_SEAT_MEMORY_BYTES` (joint CPU+RAM concurrency ceiling).
pub fn apply_memory_ceiling(plan: &mut CpuPlan, mem: Option<MemorySnapshot>, explicit_jobs: bool) -> bool {
    let Some(mem) = mem else {
        return false;
    };
    let (capped, constrained) = memory_capped_seats(plan.seats, mem.available_bytes, DEFAULT_SEAT_MEMORY_BYTES);
    if constrained {
        plan.seats = capped;
        if !explicit_jobs {
            plan.jobs = plan.jobs.min(capped).max(1);
        }
    }
    constrained
}
/// The resolved budget for one build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPlan {
    pub budget: CpuBudget,
    pub logical_cores: u32,
    /// Cross-build seat count.
    pub seats: u32,
    /// `-j` value added when the user gave none.
    pub jobs: u32,
    /// `-Zthreads` value (1 = serial: the flag is never added).
    pub frontend_threads: u32,
    /// `__WHIZZLER_BACKEND_THREADS` (0 = no cap).
    pub backend_threads: u32,
    pub qos_clamp: bool,
    pub attended: bool,
    pub on_battery: bool,
}

impl CpuPlan {
    /// Sets `__WHIZZLER_CPU_ZTHREADS`, `__WHIZZLER_CPU_LLVM`, `__WHIZZLER_CPU_QOS` (when clamped)
    /// and `__WHIZZLER_BACKEND_THREADS`.
    pub fn export(&self, env: &mut ConductorEnv) {
        env.set(names::CPU_ZTHREADS, self.frontend_threads.to_string());
        let llvm = if self.backend_threads > 0 { self.backend_threads } else { self.logical_cores.max(1) };
        env.set(names::CPU_LLVM, llvm.to_string());
        if self.qos_clamp {
            env.set(names::CPU_QOS, "1");
        } else {
            env.remove(names::CPU_QOS);
        }
        env.set(names::CPU_BACKEND_LANES, self.backend_threads.to_string());
    }
}

/// `--cpu` wins, then `WHIZZLER_CPU_BUDGET`, then `adaptive`.
pub fn choose_budget(flag: Option<CpuBudget>, knobs: &Knobs) -> CpuBudget {
    if let Some(budget) = flag {
        return budget;
    }
    knobs
        .cpu_budget
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .and_then(|text| crate::surface::values::budget_from_text(text).ok())
        .unwrap_or(CpuBudget::Adaptive)
}

/// Facts about the machine and active build concurrency the budget depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLoad {
    pub logical_cores: u32,
    pub attended: bool,
    pub on_battery: bool,
    /// Concurrent active builds including this build (`>= 1`).
    pub active_builds: usize,
    /// Explicit `-j N` / `--jobs N` / `CARGO_BUILD_JOBS=N` requested by the user, if any.
    pub explicit_jobs: Option<u32>,
}

/// Extracts an explicit `-j N` / `-jN` / `--jobs N` / `--jobs=N` value from CLI words
/// (stopping at `--`; last valid positive value wins).
fn parse_explicit_jobs_from_args<'a>(args: impl IntoIterator<Item = &'a std::ffi::OsStr>) -> Option<u32> {
    let mut found = None;
    let mut iter = args.into_iter().skip(1);
    while let Some(raw) = iter.next() {
        let Some(word) = raw.to_str() else { continue };
        if word == "--" {
            break;
        }
        if word == "-j" || word == "--jobs" {
            if let Some(val) = iter.next().and_then(|v| v.to_str()).and_then(|s| s.parse::<u32>().ok()).filter(|n| *n > 0) {
                found = Some(val);
            }
            continue;
        }
        if let Some(rest) = word.strip_prefix("--jobs=") {
            if let Some(val) = rest.parse::<u32>().ok().filter(|n| *n > 0) {
                found = Some(val);
            }
            continue;
        }
        if let Some(rest) = word.strip_prefix("-j")
            && !rest.is_empty()
            && let Some(val) = rest.parse::<u32>().ok().filter(|n| *n > 0)
        {
            found = Some(val);
        }
    }
    found
}

/// Reads the machine facts (cores, attended session, battery, concurrent builds,
/// explicit `-j`) with bounded probes.
///
/// The battery is only probed for an attended session: an unattended one gets the full
/// machine whatever the power source.
pub fn read_host_load(env: &ConductorEnv) -> HostLoad {
    let home = env
        .present_value(names::HOME)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(whizzler_depot::home_base);
    read_host_load_in(env, &home)
}

/// Like [`read_host_load`], reusing a pre-resolved `$WHIZZLER_HOME` path.
pub fn read_host_load_in(env: &ConductorEnv, home: &Path) -> HostLoad {
    let logical_cores =
        std::thread::available_parallelism().map(|n| u32::try_from(n.get()).unwrap_or(u32::MAX)).unwrap_or(1);
    let attended = someone_watching(env, cfg!(any(target_os = "macos", windows)));
    let on_battery = attended && running_on_battery();
    let active_builds = if wz_runtime::conductor::env_registry::flag_is_on(env.get(names::CPU_SHARING_OFF)) {
        1
    } else {
        SeatBoard::active_build_count(home).saturating_add(1)
    };
    let cli_jobs = if cfg!(test) {
        None
    } else {
        let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
        parse_explicit_jobs_from_args(args.iter().map(std::ffi::OsString::as_os_str))
    };
    let explicit_jobs = cli_jobs.or_else(|| {
        env.text(names::CARGO_BUILD_JOBS)
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|n| *n > 0)
    });
    HostLoad { logical_cores, attended, on_battery, active_builds, explicit_jobs }
}

/// The attended-session rule: `CI` set → no; an SSH session → yes; a desktop OS → yes;
/// other Unix → only with a display (`DISPLAY` or `WAYLAND_DISPLAY`).
pub fn someone_watching(env: &ConductorEnv, desktop_os: bool) -> bool {
    if env.present_value(names::CI).is_some() {
        return false;
    }
    if env.get(names::SSH_CONNECTION).is_some() || env.get(names::SSH_TTY).is_some() {
        return true;
    }
    desktop_os
        || env.present_value(names::DISPLAY).is_some()
        || env.present_value(names::WAYLAND_DISPLAY).is_some()
}

/// True when the machine runs on battery power; false when unknown.
fn running_on_battery() -> bool {
    #[cfg(target_os = "macos")]
    {
        // IOKit answers in-process; `pmset` (a process per build) only when it cannot.
        match power_draw::providing_source() {
            Some(source) => battery_in_pmset_report(&format!("'{source}'")),
            None => {
                let mut cmd = std::process::Command::new("pmset");
                cmd.args(["-g", "batt"]);
                match crate::toolfacts::run::run_bounded(&mut cmd, BATTERY_PROBE_LIMIT) {
                    Ok(out) => battery_in_pmset_report(&String::from_utf8_lossy(&out.stdout)),
                    Err(_) => false,
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        battery_only_under(Path::new("/sys/class/power_supply"))
    }
    #[cfg(windows)]
    {
        win_power::on_battery()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        false
    }
}

/// Windows power-source probe via Win32 `GetSystemPowerStatus`.
#[cfg(windows)]
mod win_power {
    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Default)]
    pub(super) struct SystemPowerStatus {
        pub(super) ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    /// `ACLineStatus == 0` means offline (running on battery); `1` = AC, `255` = unknown.
    const AC_LINE_OFFLINE: u8 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
    }

    pub(super) fn ac_line_is_battery(ac_line_status: u8) -> bool {
        ac_line_status == AC_LINE_OFFLINE
    }

    pub(super) fn on_battery() -> bool {
        let mut status = SystemPowerStatus::default();
        // SAFETY: `status` is a valid, zero-initialized Win32 `SYSTEM_POWER_STATUS` out-buffer.
        if unsafe { GetSystemPowerStatus(&raw mut status) } == 0 {
            return false;
        }
        ac_line_is_battery(status.ac_line_status)
    }
}

/// `pmset -g batt` names the active source as `'Battery Power'` or `'AC Power'`.
pub fn battery_in_pmset_report(report: &str) -> bool {
    report.contains("'Battery Power'")
}

/// The power source macOS draws from, through IOKit's power-sources API.
#[cfg(target_os = "macos")]
mod power_draw {
    use std::ffi::c_char;

    /// A Core Foundation object, only ever handled by pointer.
    #[repr(C)]
    pub struct CfObject {
        _opaque: [u8; 0],
    }
    type CfRef = *const CfObject;
    const UTF8: u32 = 0x0800_0100;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> CfRef;
        fn IOPSGetProvidingPowerSourceType(snapshot: CfRef) -> CfRef;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringGetCString(text: CfRef, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
        fn CFRelease(object: CfRef);
    }

    /// `AC Power`, `Battery Power` or `UPS Power`; `None` when IOKit does not say.
    pub fn providing_source() -> Option<String> {
        // SAFETY: the snapshot is owned (Copy rule) and released once; the source type
        // follows the Get rule (borrowed from the snapshot) and is read before release.
        unsafe {
            let snapshot = IOPSCopyPowerSourcesInfo();
            if snapshot.is_null() {
                return None;
            }
            let kind = IOPSGetProvidingPowerSourceType(snapshot);
            let mut buffer = [0 as c_char; 64];
            let read = !kind.is_null() && CFStringGetCString(kind, buffer.as_mut_ptr(), buffer.len() as isize, UTF8) != 0;
            let text = read.then(|| std::ffi::CStr::from_ptr(buffer.as_ptr()).to_string_lossy().into_owned());
            CFRelease(snapshot);
            text.filter(|t| !t.is_empty())
        }
    }
}

/// Most `power_supply` entries read.
const POWER_SUPPLY_LIMIT_COUNT: usize = 64;

/// A Linux `power_supply` directory: a battery is present and no mains/USB supply is online.
pub fn battery_only_under(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let mut battery = false;
    for entry in entries.take(POWER_SUPPLY_LIMIT_COUNT).flatten() {
        let supply = entry.path();
        let read = |leaf: &str| std::fs::read_to_string(supply.join(leaf)).map(|t| t.trim().to_owned()).unwrap_or_default();
        match read("type").as_str() {
            "Battery" => battery = true,
            "Mains" | "USB" if read("online") == "1" => return false,
            _ => {}
        }
    }
    battery
}

/// The adaptive `-Zthreads` value: each unit's share of the budget's seats.
///
/// A unit that runs alone (`jobs` = 1) may use up to `FRONTEND_THREADS_LIMIT`; low-job
/// builds (`jobs` = 2..3) get `seats / 2` (up to `FRONTEND_THREADS_LIMIT`); concurrent
/// multi-crate builds (`jobs >= 4`) cap each unit's frontend threads at 2 so
/// `berths * frontend_threads` fits physical cores without thrashing while staying on
/// `Lane::Many` whenever `seats >= 4`.
pub fn frontend_share_of(seats: u32, jobs: u32) -> u32 {
    let share = if jobs <= 1 {
        seats
    } else if jobs >= 4 {
        (seats / 2).min(2)
    } else {
        seats / 2
    };
    share.clamp(1, FRONTEND_THREADS_LIMIT)
}

/// Concurrency-aware `-Zthreads` value: scales [`frontend_share_of`] down when multiple
/// `whizzler` builds run concurrently on the same host (`active_builds >= 2`), avoiding
/// frontend thread oversubscription while keeping `Lane::Many` (`>= 2`) whenever the
/// single-build baseline is already `Lane::Many` so concurrent builds never invalidate
/// warm workers by switching lanes.
pub fn frontend_share_for_builds(seats: u32, jobs: u32, active_builds: usize) -> u32 {
    let base = frontend_share_of(seats, jobs);
    let builds = u32::try_from(active_builds).unwrap_or(u32::MAX).max(1);
    if builds <= 1 || base <= 1 {
        return base;
    }
    let budget_cap = (seats / builds).max(2);
    let burst_cap = match builds {
        2 => 3,
        _ => 2,
    };
    base.min(budget_cap).min(burst_cap).max(2)
}

/// The pure policy: budget × knobs × machine facts (warm/default builds).
pub fn plan_cpu(budget: CpuBudget, knobs: &Knobs, load: &HostLoad) -> CpuPlan {
    plan_cpu_for_build(budget, knobs, load, false)
}

/// The pure policy for a cold (`cold = true`, direct `rustc`) or warm (`cold = false`,
/// resident `whizzlerd-v2` pool) build:
///
/// - **Warm builds (`cold = false`):** Keep `Lane::Many` (`frontend_threads >= 2`)
///   consistent between solo builds (`active_builds == 1`) and concurrent worktree builds
///   (`active_builds >= 2`) whenever `solo_seats >= 4` (e.g. `3` solo on `>= 12`-seat AC
///   hosts, `2` on `4..11` seats or under concurrency), so single-crate edits and
///   `parallel_4_edit` always share the same prewarmed `Lane::Many` workers.
/// - **Cold builds (`cold = true`):** Direct `rustc` runs without pool workers. On solo
///   unclamped (`!qos_clamp`) Adaptive builds, AC uses full logical cores (`seats = cores`)
///   and battery uses half of logical cores (`seats = (cores / 2).max(1)`) at normal
///   priority (no QoS clamp, honoring explicit `-j N`), scaling frontend threads by `seats`
///   and `jobs`: full parallelism (`seats.clamp(1, 6)`) when `jobs <= 1`,
///   `(seats / 2).clamp(2, 6)` when `jobs < 4`, `3` when `jobs >= 4 && seats >= 12`, and `2`
///   when `jobs >= 4 && seats < 12` (scaling down to `(seats / (active_builds * 2)).clamp(1, 2)`
///   when concurrent builds share the machine).
pub fn plan_cpu_for_build(budget: CpuBudget, knobs: &Knobs, load: &HostLoad, cold: bool) -> CpuPlan {
    let cores = load.logical_cores.max(1);
    let quarter = (cores / 4).max(1);
    let half = (cores / 2).max(1);
    // On attended AC with a single active build, leave <= 12-core hosts unreserved so
    // 8-10 core machines (e.g. Apple M1 Max) get full parallelism; monotonically reserve
    // up to 2 cores above 12 on warm builds, while solo cold direct-`rustc` builds use
    // all logical cores. Keep conservative reservation when multiple builds share the host.
    let solo_reserve = if cold || cores <= 12 { 0 } else { cores.saturating_sub(12).min(2) };
    let reserve = if load.active_builds <= 1 {
        solo_reserve
    } else {
        (cores / 4).clamp(1, 2)
    };
    let seats_for = |res: u32| match budget {
        CpuBudget::Full => (cores, false),
        CpuBudget::Quiet => (quarter, true),
        CpuBudget::Cores(n) => (n.get(), false),
        CpuBudget::Adaptive if !load.attended => (cores, false),
        CpuBudget::Adaptive if load.on_battery => (half, false),
        CpuBudget::Adaptive => (cores.saturating_sub(res).max(1), false),
    };
    let (mut seats, qos_clamp) = seats_for(reserve);
    let (mut solo_seats, _) = seats_for(solo_reserve);
    let explicit_jobs = knobs.cpu_concurrency.filter(|n| *n > 0).or(load.explicit_jobs.filter(|n| *n > 0));
    if let Some(requested) = explicit_jobs
        && !qos_clamp
        && !matches!(budget, CpuBudget::Cores(_))
    {
        seats = seats.max(requested.min(cores));
        solo_seats = solo_seats.max(requested.min(cores));
    }
    let jobs = explicit_jobs.unwrap_or(seats);
    let solo_jobs = explicit_jobs.unwrap_or(solo_seats);
    let frontend_threads = knobs.cpu_frontend.filter(|n| *n > 0).unwrap_or_else(|| {
        if cold && !qos_clamp && !matches!(budget, CpuBudget::Cores(_)) {
            if seats < 4 {
                1
            } else if load.active_builds <= 1 {
                if jobs <= 1 {
                    seats.clamp(1, COLD_FRONTEND_THREADS_LIMIT)
                } else if jobs < 4 {
                    (seats / 2).clamp(2, COLD_FRONTEND_THREADS_LIMIT)
                } else if seats >= 12 {
                    3
                } else {
                    2
                }
            } else {
                let builds = u32::try_from(load.active_builds).unwrap_or(u32::MAX).max(1);
                (seats / builds.saturating_mul(2)).clamp(1, 2)
            }
        } else if !qos_clamp && solo_seats >= 4 && !matches!(budget, CpuBudget::Cores(_)) {
            if load.active_builds <= 1 {
                if jobs <= 1 {
                    seats.clamp(1, FRONTEND_THREADS_LIMIT)
                } else if jobs < 4 {
                    (seats / 2).clamp(2, FRONTEND_THREADS_LIMIT)
                } else if seats >= 12 {
                    3
                } else {
                    2
                }
            } else {
                2
            }
        } else if jobs >= cores || (load.active_builds > 1 && solo_jobs >= cores) {
            1
        } else {
            let base = frontend_share_for_builds(seats, jobs, load.active_builds);
            if load.active_builds > 1 && frontend_share_of(solo_seats, solo_jobs) > 1 {
                base.max(2)
            } else {
                base
            }
        }
    });
    CpuPlan {
        budget,
        logical_cores: cores,
        seats,
        jobs,
        frontend_threads,
        backend_threads: if qos_clamp { 1 } else { 0 },
        qos_clamp,
        attended: load.attended,
        on_battery: load.on_battery,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::num::NonZeroU32;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    fn load(cores: u32, attended: bool, on_battery: bool) -> HostLoad {
        HostLoad { logical_cores: cores, attended, on_battery, active_builds: 1, explicit_jobs: None }
    }

    #[test]
    fn budget_flag_wins_over_knob_and_bad_knob_means_adaptive() {
        let knobs = Knobs { cpu_budget: Some("quiet".into()), ..Knobs::default() };
        assert_eq!(choose_budget(Some(CpuBudget::Full), &knobs), CpuBudget::Full);
        assert_eq!(choose_budget(None, &knobs), CpuBudget::Quiet);
        let bad = Knobs { cpu_budget: Some("lots".into()), ..Knobs::default() };
        assert_eq!(choose_budget(None, &bad), CpuBudget::Adaptive);
        let zero = Knobs { cpu_budget: Some("0".into()), ..Knobs::default() };
        assert_eq!(choose_budget(None, &zero), CpuBudget::Adaptive);
        assert_eq!(choose_budget(None, &Knobs::default()), CpuBudget::Adaptive);
    }

    #[test]
    fn budget_ci_counts_as_unattended_and_gets_every_core() {
        let env = env_of(&[(names::CI, "true"), (names::DISPLAY, ":0"), (names::SSH_TTY, "/dev/ttys001")]);
        let attended = someone_watching(&env, true);
        assert!(!attended);
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(16, attended, true));
        assert_eq!((plan.seats, plan.jobs, plan.qos_clamp), (16, 16, false));
        assert_eq!(plan.frontend_threads, 3);
        assert_eq!(plan.backend_threads, 0);
    }

    #[test]
    fn budget_no_display_counts_as_unattended_on_plain_unix() {
        assert!(!someone_watching(&env_of(&[]), false));
        assert!(!someone_watching(&env_of(&[(names::DISPLAY, "")]), false));
        assert!(someone_watching(&env_of(&[(names::WAYLAND_DISPLAY, "wayland-0")]), false));
        assert!(someone_watching(&env_of(&[]), true));
    }

    #[test]
    fn budget_ssh_session_counts_as_attended() {
        assert!(someone_watching(&env_of(&[(names::SSH_CONNECTION, "10.0.0.1 22 10.0.0.2 22")]), false));
        assert!(someone_watching(&env_of(&[(names::SSH_TTY, "/dev/pts/0")]), false));
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(16, true, false));
        assert_eq!((plan.seats, plan.jobs, plan.qos_clamp), (14, 14, false));
    }

    #[test]
    fn budget_battery_uses_half_cores_at_normal_priority_while_quiet_clamps() {
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(8, true, true));
        assert_eq!((plan.seats, plan.jobs, plan.qos_clamp, plan.backend_threads), (4, 4, false, 0));
        assert_eq!(plan.frontend_threads, 2);
        let quad = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(4, true, true));
        assert_eq!((quad.seats, quad.jobs, quad.qos_clamp, quad.backend_threads), (2, 2, false, 0));
        assert_eq!(quad.frontend_threads, 1);
        let quiet8 = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(8, true, false));
        assert_eq!((quiet8.seats, quiet8.jobs, quiet8.qos_clamp, quiet8.backend_threads), (2, 2, true, 1));
        assert_eq!(quiet8.frontend_threads, 1);
        let quiet = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(2, false, false));
        assert_eq!((quiet.seats, quiet.qos_clamp), (1, true));
    }

    #[test]
    fn budget_cores_and_knobs_override_the_counts() {
        let three = CpuBudget::Cores(NonZeroU32::new(3).unwrap());
        let plan = plan_cpu(three, &Knobs::default(), &load(12, true, false));
        assert_eq!((plan.seats, plan.jobs, plan.frontend_threads), (3, 3, 1));
        let knobs = Knobs { cpu_concurrency: Some(5), cpu_frontend: Some(2), ..Knobs::default() };
        let plan = plan_cpu(CpuBudget::Full, &knobs, &load(12, false, false));
        assert_eq!((plan.seats, plan.jobs, plan.frontend_threads), (12, 5, 2));
        let single = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(1, true, false));
        assert_eq!((single.seats, single.jobs, single.frontend_threads), (1, 1, 1));
    }

    #[test]
    fn budget_export_sets_the_thread_variables() {
        let mut env = env_of(&[(names::CPU_QOS, "1")]);
        plan_cpu(CpuBudget::Full, &Knobs::default(), &load(8, false, false)).export(&mut env);
        assert_eq!(env.text(names::CPU_ZTHREADS), Some("2"));
        assert_eq!(env.text(names::CPU_LLVM), Some("8"));
        assert_eq!(env.get(names::CPU_QOS), None);
        assert_eq!(env.text(names::CPU_BACKEND_LANES), Some("0"));
        plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(8, false, false)).export(&mut env);
        assert_eq!(env.text(names::CPU_LLVM), Some("1"));
        assert_eq!(env.text(names::CPU_QOS), Some("1"));
        assert_eq!(env.text(names::CPU_BACKEND_LANES), Some("1"));
    }

    /// `(budget, cores, attended, on_battery)` → `(seats, jobs, frontend_threads)`.
    #[test]
    fn budget_frontend_share_follows_the_seats_for_every_budget() {
        let four = CpuBudget::Cores(NonZeroU32::new(4).unwrap());
        let one = CpuBudget::Cores(NonZeroU32::new(1).unwrap());
        let twenty = CpuBudget::Cores(NonZeroU32::new(20).unwrap());
        let cases = [
            (CpuBudget::Adaptive, 14, true, false, (12, 12, 3)),
            (CpuBudget::Adaptive, 20, true, false, (18, 18, 3)),
            (CpuBudget::Adaptive, 32, true, false, (30, 30, 3)),
            (CpuBudget::Adaptive, 64, true, false, (62, 62, 3)),
            (CpuBudget::Adaptive, 8, true, false, (8, 8, 2)),
            (CpuBudget::Adaptive, 4, true, false, (4, 4, 2)),
            (CpuBudget::Adaptive, 14, false, false, (14, 14, 3)),
            (CpuBudget::Adaptive, 14, true, true, (7, 7, 2)),
            (CpuBudget::Adaptive, 8, true, true, (4, 4, 2)),
            (CpuBudget::Adaptive, 4, true, true, (2, 2, 1)),
            (CpuBudget::Quiet, 32, false, false, (8, 8, 2)),
            (CpuBudget::Quiet, 14, true, false, (3, 3, 1)),
            (CpuBudget::Full, 14, true, false, (14, 14, 3)),
            (CpuBudget::Full, 4, true, false, (4, 4, 2)),
            (four, 14, true, false, (4, 4, 2)),
            (one, 14, true, false, (1, 1, 1)),
            (twenty, 8, true, false, (20, 20, 1)),
        ];
        for (budget, cores, attended, on_battery, want) in cases {
            let plan = plan_cpu(budget, &Knobs::default(), &load(cores, attended, on_battery));
            assert_eq!((plan.seats, plan.jobs, plan.frontend_threads), want, "{budget:?} on {cores} cores");
        }
    }

    #[test]
    fn budget_busy_jobs_never_oversubscribe_cores() {
        // Warm builds on >= 4-core unclamped hosts stay on `Lane::Many` (`2..=3`) so
        // single-crate edits and `parallel_4_edit` share prewarmed `Lane::Many` workers.
        for cores in 4..=64 {
            let full = plan_cpu(CpuBudget::Full, &Knobs::default(), &load(cores, true, false));
            assert_eq!(full.jobs, cores);
            assert!(full.frontend_threads >= 2 && full.frontend_threads <= FRONTEND_THREADS_LIMIT, "Full on {cores} cores");

            let adaptive = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(cores, true, false));
            assert!(adaptive.frontend_threads >= 2 && adaptive.frontend_threads <= FRONTEND_THREADS_LIMIT, "Adaptive on {cores} cores");
        }
        let busy = Knobs { cpu_concurrency: Some(64), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Full, &busy, &load(16, true, false)).frontend_threads, 3);
        let four_on_ten = Knobs { cpu_concurrency: Some(4), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Adaptive, &four_on_ten, &load(10, true, false)).frontend_threads, 2);
        // A low-job build (e.g. -j 1 or -j 2) still gets up to FRONTEND_THREADS_LIMIT.
        let pair = Knobs { cpu_concurrency: Some(2), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Full, &pair, &load(16, true, false)).frontend_threads, FRONTEND_THREADS_LIMIT);
        // A lone unit may use the whole (small) budget.
        let lone = Knobs { cpu_concurrency: Some(1), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Cores(NonZeroU32::new(3).unwrap()), &lone, &load(16, true, false)).frontend_threads, 3);
        assert_eq!(plan_cpu(CpuBudget::Cores(NonZeroU32::new(3).unwrap()), &Knobs::default(), &load(16, true, false)).frontend_threads, 1);
        // The knob always wins, including an explicit serial or parallel frontend.
        let serial = Knobs { cpu_frontend: Some(1), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Full, &serial, &load(16, true, false)).frontend_threads, 1);
        let parallel = Knobs { cpu_frontend: Some(2), ..Knobs::default() };
        assert_eq!(plan_cpu(CpuBudget::Full, &parallel, &load(10, true, false)).frontend_threads, 2);
        assert_eq!(frontend_share_of(0, 0), 1);
        assert_eq!(frontend_share_of(u32::MAX, 1), FRONTEND_THREADS_LIMIT);
        assert_eq!(frontend_share_of(u32::MAX, u32::MAX), 2);
    }

    #[test]
    fn budget_frontend_share_selects_the_parallel_lane() {
        use wz_runtime::conductor::driver_contract::wants_parallel_frontend;
        let flag = |plan: CpuPlan| vec![format!("-Zthreads={}", plan.frontend_threads)];
        let adaptive = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(14, true, false));
        assert!(wants_parallel_frontend(&flag(adaptive)));
        let quiet = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(14, true, false));
        assert!(!wants_parallel_frontend(&flag(quiet)));
    }

    #[test]
    fn battery_reports_are_read_from_pmset_and_power_supply() {
        assert!(battery_in_pmset_report("Now drawing from 'Battery Power'\n -InternalBattery-0 80%"));
        #[cfg(target_os = "macos")]
        {
            // The in-process answer names the same source `pmset` reports.
            let source = power_draw::providing_source().expect("IOKit names the power source");
            let mut cmd = std::process::Command::new("pmset");
            cmd.args(["-g", "batt"]);
            let report = String::from_utf8_lossy(&cmd.output().unwrap().stdout).into_owned();
            assert!(report.contains(&format!("'{source}'")), "{source} vs {report}");
        }
        assert!(!battery_in_pmset_report("Now drawing from 'AC Power'\n"));
        let root = std::path::PathBuf::from("/tmp/partB-sb").join(format!("power-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let supply = |name: &str, kind: &str, online: &str| {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("type"), format!("{kind}\n")).unwrap();
            std::fs::write(dir.join("online"), format!("{online}\n")).unwrap();
        };
        supply("BAT0", "Battery", "");
        supply("AC", "Mains", "0");
        assert!(battery_only_under(&root));
        supply("AC", "Mains", "1");
        assert!(!battery_only_under(&root));
        assert!(!battery_only_under(&root.join("missing")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_explicit_jobs_raises_seats_capped_to_cores_and_scales_zthreads_by_concurrency() {
        // Explicit -j 14 on 14-core attended AC raises seats from 12 -> 14 (capped to logical cores)
        // and keeps `Lane::Many` (`3` solo, `2` under concurrency) for warm pool consistency.
        let with_j14 = HostLoad { explicit_jobs: Some(14), ..load(14, true, false) };
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &with_j14);
        assert_eq!((plan.seats, plan.jobs, plan.frontend_threads), (14, 14, 3));

        // Oversized -j 32 caps seats to 14 logical cores.
        let with_j32 = HostLoad { explicit_jobs: Some(32), ..load(14, true, false) };
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &with_j32);
        assert_eq!((plan.seats, plan.jobs), (14, 32));

        // On battery Adaptive, explicit -j lifts seats up to logical cores (normal priority).
        let battery_j14 = HostLoad { explicit_jobs: Some(14), ..load(14, true, true) };
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &battery_j14);
        assert_eq!((plan.seats, plan.jobs, plan.qos_clamp, plan.frontend_threads), (14, 14, false, 3));

        // On Quiet, explicit -j does not lift the quiet seat cap.
        let quiet_j14 = HostLoad { explicit_jobs: Some(14), ..load(14, true, false) };
        let plan = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &quiet_j14);
        assert_eq!((plan.seats, plan.qos_clamp), (3, true));

        // Concurrency scaling on 14-core Adaptive:
        // stays Lane::Many (`3` solo, `2` concurrent) so warm workers are never invalidated.
        let solo = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(14, true, false));
        assert_eq!(solo.frontend_threads, 3);
        for active_builds in [2, 3, 4, 6, 7, 12] {
            let concurrent = HostLoad { active_builds, ..load(14, true, false) };
            let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &concurrent);
            assert_eq!(plan.frontend_threads, 2, "active_builds={active_builds}");
        }

        // CLI -j parser handles all Cargo spellings and ignores args after `--`.
        let parse = |words: &[&str]| {
            let os: Vec<OsString> = words.iter().map(OsString::from).collect();
            parse_explicit_jobs_from_args(os.iter().map(OsString::as_os_str))
        };
        assert_eq!(parse(&["whizzler", "build", "-j", "14"]), Some(14));
        assert_eq!(parse(&["whizzler", "build", "-j12"]), Some(12));
        assert_eq!(parse(&["whizzler", "build", "--jobs=8"]), Some(8));
        assert_eq!(parse(&["whizzler", "build", "--jobs", "6"]), Some(6));
        assert_eq!(parse(&["whizzler", "test", "--", "-j", "14"]), None);
    }

    #[test]
    fn budget_m1_max_ten_core_ac_uses_all_cores_when_sole_build() {
        let plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(10, true, false));
        assert_eq!((plan.seats, plan.jobs, plan.qos_clamp), (10, 10, false));
        assert_eq!((plan.frontend_threads, plan.backend_threads), (2, 0));

        // Lower explicit `-j 4` on 10 cores keeps parallel frontend (`2`).
        let j4 = HostLoad { explicit_jobs: Some(4), ..load(10, true, false) };
        let j4_plan = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &j4);
        assert_eq!((j4_plan.seats, j4_plan.jobs, j4_plan.frontend_threads), (10, 4, 2));

        let twelve = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(12, true, false));
        assert_eq!((twelve.seats, twelve.jobs, twelve.qos_clamp, twelve.frontend_threads), (12, 12, false, 3));

        // Multiple concurrent builds keep conservative seat reservation on <= 12-core hosts
        // while keeping frontend_threads lane-stable (`2` / `Lane::Many`) so concurrent builds
        // reuse warm `Lane::Many` workers instead of cold-spawning mismatched lanes.
        for active_builds in [2, 3, 4] {
            let concurrent = HostLoad { active_builds, ..load(10, true, false) };
            let shared = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &concurrent);
            assert_eq!((shared.seats, shared.jobs, shared.qos_clamp, shared.frontend_threads), (8, 8, false, 2));
        }

        // Lane invariance across core counts: `active_builds >= 2` must never flip
        // between `Lane::One` (`frontend_threads == 1`) and `Lane::Many` (`> 1`).
        for cores in [1u32, 2, 3, 4, 6, 8, 10, 12, 14, 16, 24, 32] {
            for attended in [true, false] {
                for on_battery in [false, true] {
                    let solo = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(cores, attended, on_battery));
                    for active_builds in [2usize, 3, 4, 8] {
                        let conc = plan_cpu(
                            CpuBudget::Adaptive,
                            &Knobs::default(),
                            &HostLoad { active_builds, ..load(cores, attended, on_battery) },
                        );
                        assert_eq!(
                            solo.frontend_threads > 1,
                            conc.frontend_threads > 1,
                            "lane flipped on {cores} cores (attended={attended}, battery={on_battery}) at active_builds={active_builds}: solo={} conc={}",
                            solo.frontend_threads,
                            conc.frontend_threads,
                        );
                    }
                }
            }
        }

        // Battery uses half cores at normal priority; Quiet stays quarter-core + clamped.
        let battery = plan_cpu(CpuBudget::Adaptive, &Knobs::default(), &load(10, true, true));
        assert_eq!(
            (battery.seats, battery.jobs, battery.frontend_threads, battery.qos_clamp, battery.backend_threads),
            (5, 5, 2, false, 0)
        );
        let quiet = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(10, true, false));
        assert_eq!((quiet.seats, quiet.jobs, quiet.qos_clamp, quiet.backend_threads), (2, 2, true, 1));
        let quiet16 = plan_cpu(CpuBudget::Quiet, &Knobs::default(), &load(16, true, false));
        assert_eq!((quiet16.seats, quiet16.jobs, quiet16.frontend_threads, quiet16.qos_clamp), (4, 4, 2, true));
    }

    #[test]
    fn budget_cold_direct_rustc_uses_full_cores_and_scales_zthreads() {
        // Solo cold builds on 14-core macOS AC use all 14 logical cores and -Zthreads=3 at -j 14.
        let cold14 = plan_cpu_for_build(CpuBudget::Adaptive, &Knobs::default(), &load(14, true, false), true);
        assert_eq!((cold14.seats, cold14.jobs, cold14.frontend_threads), (14, 14, 3));

        // Job-scaled frontend threads across core counts when Cargo runs full parallelism.
        for (cores, want_z) in [(2, 1), (4, 2), (8, 2), (10, 2), (12, 3), (16, 3), (32, 3)] {
            let plan = plan_cpu_for_build(CpuBudget::Adaptive, &Knobs::default(), &load(cores, true, false), true);
            assert_eq!((plan.seats, plan.jobs, plan.frontend_threads), (cores, cores, want_z), "cold {cores} cores");
        }

        // Concurrent cold builds scale -Zthreads down to avoid oversubscription.
        let conc2 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { active_builds: 2, ..load(14, true, false) },
            true,
        );
        assert_eq!(conc2.frontend_threads, 2);
        let conc4 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { active_builds: 4, ..load(14, true, false) },
            true,
        );
        assert_eq!(conc4.frontend_threads, 1);

        // Battery cold builds use half cores at normal priority and honor explicit -j;
        // Quiet and explicit WHIZZLER_CPU_FRONTEND are still honored on cold builds.
        let battery = plan_cpu_for_build(CpuBudget::Adaptive, &Knobs::default(), &load(14, true, true), true);
        assert_eq!((battery.seats, battery.jobs, battery.frontend_threads, battery.qos_clamp), (7, 7, 2, false));
        let battery8_j8 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(8), ..load(8, true, true) },
            true,
        );
        assert_eq!((battery8_j8.seats, battery8_j8.jobs, battery8_j8.frontend_threads, battery8_j8.qos_clamp), (8, 8, 2, false));
        let quiet = plan_cpu_for_build(CpuBudget::Quiet, &Knobs::default(), &load(14, true, false), true);
        assert_eq!((quiet.seats, quiet.frontend_threads, quiet.qos_clamp), (3, 1, true));
        let explicit = Knobs { cpu_frontend: Some(2), ..Knobs::default() };
        let pinned = plan_cpu_for_build(CpuBudget::Adaptive, &explicit, &load(14, true, false), true);
        assert_eq!(pinned.frontend_threads, 2);
    }

    #[test]
    fn dynamic_direct_zthreads_scales_solo_pair_and_wide_bursts() {
        // 14-core Apple M4 Pro: solo=8, active 2..=6=6, wide burst >=7=4.
        assert_eq!(dynamic_direct_zthreads(1, 14), 8);
        assert_eq!(dynamic_direct_zthreads(2, 14), 6);
        assert_eq!(dynamic_direct_zthreads(3, 14), 6);
        assert_eq!(dynamic_direct_zthreads(6, 14), 6);
        assert_eq!(dynamic_direct_zthreads(7, 14), 4);
        assert_eq!(dynamic_direct_zthreads(14, 14), 4);

        // 10-core Apple M1 Max: solo=8, active 2..=6=5, wide burst >=7=3.
        assert_eq!(dynamic_direct_zthreads(1, 10), 8);
        assert_eq!(dynamic_direct_zthreads(2, 10), 5);
        assert_eq!(dynamic_direct_zthreads(4, 10), 5);
        assert_eq!(dynamic_direct_zthreads(10, 10), 3);

        // 8-core, 4-core, 32-core, and tiny <4-core hosts.
        assert_eq!(dynamic_direct_zthreads(1, 8), 6);
        assert_eq!(dynamic_direct_zthreads(2, 8), 4);
        assert_eq!(dynamic_direct_zthreads(4, 8), 4);
        assert_eq!(dynamic_direct_zthreads(8, 8), 2);
        assert_eq!(dynamic_direct_zthreads(1, 4), 4);
        assert_eq!(dynamic_direct_zthreads(2, 4), 2);
        assert_eq!(dynamic_direct_zthreads(8, 4), 2);
        assert_eq!(dynamic_direct_zthreads(1, 32), 8);
        assert_eq!(dynamic_direct_zthreads(2, 32), 6);
        assert_eq!(dynamic_direct_zthreads(4, 32), 6);
        assert_eq!(dynamic_direct_zthreads(8, 32), 4);
        assert_eq!(dynamic_direct_zthreads(1, 2), 1);
        assert_eq!(dynamic_direct_zthreads(0, 14), 8);
    }

    #[test]
    fn budget_cold_scales_frontend_threads_by_jobs() {
        let ten_j10 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(10), ..load(10, true, false) },
            true,
        );
        assert_eq!((ten_j10.seats, ten_j10.jobs, ten_j10.frontend_threads), (10, 10, 2));

        let fourteen_j14 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(14), ..load(14, true, false) },
            true,
        );
        assert_eq!((fourteen_j14.seats, fourteen_j14.jobs, fourteen_j14.frontend_threads), (14, 14, 3));

        // Solo job (`jobs == 1`) gets full frontend parallelism capped at COLD_FRONTEND_THREADS_LIMIT (6).
        let ten_j1 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(1), ..load(10, true, false) },
            true,
        );
        assert_eq!((ten_j1.seats, ten_j1.jobs, ten_j1.frontend_threads), (10, 1, COLD_FRONTEND_THREADS_LIMIT));

        // Low-job builds (`2..=3`) get `(cores / 2).clamp(2, COLD_FRONTEND_THREADS_LIMIT)`.
        let ten_j2 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(2), ..load(10, true, false) },
            true,
        );
        assert_eq!((ten_j2.seats, ten_j2.jobs, ten_j2.frontend_threads), (10, 2, 5));
        let fourteen_j3 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(3), ..load(14, true, false) },
            true,
        );
        assert_eq!((fourteen_j3.seats, fourteen_j3.jobs, fourteen_j3.frontend_threads), (14, 3, COLD_FRONTEND_THREADS_LIMIT));

        let four_j1 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(1), ..load(4, true, false) },
            true,
        );
        assert_eq!((four_j1.seats, four_j1.jobs, four_j1.frontend_threads), (4, 1, 4));
        let two_j1 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { explicit_jobs: Some(1), ..load(2, true, false) },
            true,
        );
        assert_eq!((two_j1.seats, two_j1.jobs, two_j1.frontend_threads), (2, 1, 1));

        // Concurrent cold builds cap at 2 and drop to 1 under higher contention.
        let ten_conc2 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { active_builds: 2, explicit_jobs: Some(1), ..load(10, true, false) },
            true,
        );
        assert_eq!((ten_conc2.seats, ten_conc2.jobs, ten_conc2.frontend_threads), (8, 1, 2));
        let ten_conc3 = plan_cpu_for_build(
            CpuBudget::Adaptive,
            &Knobs::default(),
            &HostLoad { active_builds: 3, ..load(10, true, false) },
            true,
        );
        assert_eq!((ten_conc3.seats, ten_conc3.jobs, ten_conc3.frontend_threads), (8, 8, 1));
    }

    #[cfg(windows)]
    #[test]
    fn windows_battery_status_probe_and_ac_line_decoding() {
        assert_eq!(std::mem::size_of::<win_power::SystemPowerStatus>(), 12);
        assert!(win_power::ac_line_is_battery(0), "0 = offline (battery)");
        assert!(!win_power::ac_line_is_battery(1), "1 = online (AC)");
        assert!(!win_power::ac_line_is_battery(255), "255 = unknown");
        // Live Win32 `GetSystemPowerStatus` smoke check (must never panic).
        let _ = running_on_battery();
    }
}
