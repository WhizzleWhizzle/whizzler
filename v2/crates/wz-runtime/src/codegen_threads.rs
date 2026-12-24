//! Dynamic intra-module thread-budget coordination for Whizzler v2.
//!
//! Coordinates per-module optimization and backend parallelism across concurrent
//! compiler processes without external dependencies:
//! - Explicit `WHIZZLER_CODEGEN_THREADS` override (`1` disables intra-module parallelism).
//! - Driver-enforced `__WHIZZLER_BACKEND_THREADS` cap (`1` on quiet/battery profiles; `0` = uncapped).
//! - Cross-process token leasing via non-blocking OS file locks (`std::fs::File::try_lock`)
//!   under `<__WHIZZLER_SLOT_DIR>/cg-tokens/<NN>.lock`, so concurrent Cargo jobs and multi-CGU
//!   workers stay bounded by `token_cap` while solo crates and tail CGUs can burst across all
//!   idle cores up to `base_budget`.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const ENV_CODEGEN_THREADS: &str = "WHIZZLER_CODEGEN_THREADS";
const ENV_BACKEND_THREADS: &str = "__WHIZZLER_BACKEND_THREADS";
const ENV_CPU_LLVM: &str = "__WHIZZLER_CPU_LLVM";
const ENV_SLOT_DIR: &str = "__WHIZZLER_SLOT_DIR";
const ENV_SLOT_COUNT: &str = "__WHIZZLER_SLOT_COUNT";

const TOKEN_SUBDIR: &str = "cg-tokens";
const LANES_SUBDIR: &str = "lanes";
/// Cap for multi-CGU direct `rustc` runs when no dynamic `cg-tokens` directory is configured.
const MAX_DIRECT_MULTI_CGU_THREADS: usize = 8;

/// Monotonic per-process counter mixed into the lock-scan seed so concurrent CGU threads
/// inside the same `rustc` process probe different `cg-tokens` indices first.
static ACQUIRE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Active thread budget lease for one codegen unit (optimization + machine codegen).
///
/// Any cross-process file-lock tokens acquired from `<__WHIZZLER_SLOT_DIR>/cg-tokens`
/// are held for the lifetime of this guard and automatically released by the OS on drop
/// (including on abnormal process termination).
#[derive(Debug)]
pub struct ThreadLease {
    threads: usize,
    _locks: Vec<File>,
}

impl ThreadLease {
    /// Returns the number of threads granted for this module (`>= 1`).
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    #[inline]
    fn unleased(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
            _locks: Vec::new(),
        }
    }
}

/// Acquires a dynamic intra-module thread budget for a crate using `cgu_count` codegen units.
///
/// Precedence:
/// 1. `WHIZZLER_CODEGEN_THREADS` (if set to an integer `>= 1`): exact thread count, no token locks.
/// 2. `__WHIZZLER_BACKEND_THREADS` (if set to an integer `> 0`): exact thread count, no token locks.
/// 3. Dynamic budget from `__WHIZZLER_CPU_LLVM` (falling back to `std::thread::available_parallelism`):
///    - When `<__WHIZZLER_SLOT_DIR>/cg-tokens` is configured, each CGU requests up to `base_budget`
///      bounded by non-blocking file-lock tokens (`token_cap`), so concurrent CGUs/jobs stay bounded
///      while solo crates and tail CGUs immediately burst across all idle cores.
///    - Without `__WHIZZLER_SLOT_DIR` (direct `rustc`), `cgu_count <= 1` uses `base_budget` and
///      `cgu_count > 1` scales by `(base_budget / cgu_count).clamp(1, 8)`.
pub fn acquire_module_threads(cgu_count: usize) -> ThreadLease {
    let env = BudgetEnv::from_process();
    let seq = ACQUIRE_SEQ.fetch_add(1, Ordering::Relaxed);
    let seed = (u64::from(std::process::id()) << 32) ^ seq;
    acquire_module_threads_with_env(cgu_count, &env, seed)
}

#[derive(Debug, Default)]
struct BudgetEnv {
    codegen_threads: Option<String>,
    backend_threads: Option<String>,
    cpu_llvm: Option<String>,
    slot_dir: Option<PathBuf>,
    slot_count: Option<String>,
    available_parallelism: Option<usize>,
}

impl BudgetEnv {
    fn from_process() -> Self {
        let slot_dir = std::env::var_os(ENV_SLOT_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self {
            codegen_threads: read_nonempty_var(ENV_CODEGEN_THREADS),
            backend_threads: read_nonempty_var(ENV_BACKEND_THREADS),
            cpu_llvm: read_nonempty_var(ENV_CPU_LLVM),
            slot_dir,
            slot_count: read_nonempty_var(ENV_SLOT_COUNT),
            available_parallelism: std::thread::available_parallelism().ok().map(|n| n.get()),
        }
    }
}

fn read_nonempty_var(name: &str) -> Option<String> {
    let raw: OsString = std::env::var_os(name)?;
    let s = raw.into_string().ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn parse_positive_usize(val: Option<&str>) -> Option<usize> {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

fn pid_start_offset(pid_seed: u64, modulo: usize) -> usize {
    if modulo <= 1 {
        return 0;
    }
    // SplitMix64 finalizer spreads sequential PIDs evenly across lock indices.
    let mut x = pid_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as usize) % modulo
}

fn acquire_module_threads_with_env(
    cgu_count: usize,
    env: &BudgetEnv,
    pid_seed: u64,
) -> ThreadLease {
    if let Some(explicit) = parse_positive_usize(env.codegen_threads.as_deref()) {
        return ThreadLease::unleased(explicit);
    }

    if let Some(backend_cap) = parse_positive_usize(env.backend_threads.as_deref()) {
        return ThreadLease::unleased(backend_cap);
    }

    let base_budget = parse_positive_usize(env.cpu_llvm.as_deref())
        .or(env.available_parallelism)
        .unwrap_or(1)
        .max(1);

    let slot_dir = env
        .slot_dir
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty());

    let Some(slot_dir) = slot_dir else {
        // Direct `rustc` invocation without a cross-process token directory:
        // solo CGUs use the full `base_budget`, while multi-CGU crates divide
        // `base_budget` across `cgu_count` to avoid oversubscription.
        let want = if cgu_count <= 1 {
            base_budget
        } else {
            (base_budget / cgu_count).clamp(1, MAX_DIRECT_MULTI_CGU_THREADS)
        };
        return ThreadLease::unleased(want);
    };

    // With dynamic `cg-tokens` leasing active, treat `cgu_count` (the caller's count of
    // currently remaining/concurrent CGUs in this crate, `>= 1`) as a lower bound on
    // effective active lanes:
    // - While `cgu_count >= token_cap`, peer CGUs already saturate the core budget, so
    //   short-circuit immediately to 1 thread without scanning `lanes/*.lock`.
    // - Once straggler CGUs drain below `token_cap`, bound extra tokens against
    //   `max(active_lanes, cgu_count)` so concurrent CGUs + compiler lanes never
    //   oversubscribe `token_cap`, while solo crates and final tail CGUs (`<= 1`) burst
    //   across all idle cores.
    let token_cap = parse_positive_usize(env.slot_count.as_deref())
        .unwrap_or(base_budget)
        .min(base_budget)
        .max(1);

    let cgu_floor = cgu_count.max(1);
    if cgu_floor >= token_cap {
        return ThreadLease::unleased(1);
    }

    let active_lanes = count_active_lanes(slot_dir, token_cap).max(cgu_floor);
    let headroom = if active_lanes <= 1 {
        token_cap
    } else {
        token_cap.saturating_sub(active_lanes)
    };
    let extra_needed = base_budget
        .min(token_cap)
        .saturating_sub(1)
        .min(headroom);
    if extra_needed == 0 || headroom == 0 {
        return ThreadLease::unleased(1);
    }

    acquire_slot_tokens(slot_dir, headroom, extra_needed, pid_seed)
}

/// Non-blocking count of currently held scheduler lane locks under `<slot_dir>/lanes/<n>.lock`.
/// Never creates files; returns at least `1` when any lane directory is absent or empty.
fn count_active_lanes(slot_dir: &Path, max_lanes: usize) -> usize {
    let lanes_dir = slot_dir.join(LANES_SUBDIR);
    let mut active = 0usize;
    for idx in 0..max_lanes {
        let path = lanes_dir.join(format!("{idx}.lock"));
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        if file.try_lock().is_err() {
            active += 1;
        }
    }
    active.max(1)
}

fn acquire_slot_tokens(
    slot_dir: &Path,
    token_cap: usize,
    extra_needed: usize,
    pid_seed: u64,
) -> ThreadLease {
    let token_dir = slot_dir.join(TOKEN_SUBDIR);
    if fs::create_dir_all(&token_dir).is_err() {
        return ThreadLease::unleased(1);
    }

    let start = pid_start_offset(pid_seed, token_cap);
    let mut locks = Vec::with_capacity(extra_needed);
    for step in 0..token_cap {
        let idx = (start + step) % token_cap;
        let path = token_dir.join(format!("{idx:02}.lock"));
        let Ok(file) = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
        else {
            continue;
        };
        if file.try_lock().is_ok() {
            locks.push(file);
            if locks.len() >= extra_needed {
                break;
            }
        }
    }

    ThreadLease {
        threads: 1 + locks.len(),
        _locks: locks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "wz-codegen-threads-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp slot dir");
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn explicit_codegen_threads_override() {
        let env_one = BudgetEnv {
            codegen_threads: Some("1".into()),
            backend_threads: Some("4".into()),
            cpu_llvm: Some("16".into()),
            available_parallelism: Some(16),
            ..Default::default()
        };
        let lease_one = acquire_module_threads_with_env(1, &env_one, 100);
        assert_eq!(lease_one.threads(), 1);
        assert!(lease_one._locks.is_empty());

        let env_four = BudgetEnv {
            codegen_threads: Some("4".into()),
            backend_threads: Some("1".into()),
            cpu_llvm: Some("2".into()),
            available_parallelism: Some(2),
            ..Default::default()
        };
        let lease_four = acquire_module_threads_with_env(16, &env_four, 101);
        assert_eq!(lease_four.threads(), 4);
        assert!(lease_four._locks.is_empty());
    }

    #[test]
    fn backend_threads_cap_for_quiet_or_battery() {
        let env = BudgetEnv {
            backend_threads: Some("1".into()),
            cpu_llvm: Some("12".into()),
            available_parallelism: Some(12),
            ..Default::default()
        };
        let lease = acquire_module_threads_with_env(1, &env, 200);
        assert_eq!(lease.threads(), 1);
        assert!(lease._locks.is_empty());

        // `0` means uncapped: falls through to dynamic budget.
        let env_uncapped = BudgetEnv {
            backend_threads: Some("0".into()),
            cpu_llvm: Some("12".into()),
            available_parallelism: Some(12),
            ..Default::default()
        };
        let lease_solo = acquire_module_threads_with_env(1, &env_uncapped, 201);
        assert_eq!(lease_solo.threads(), 12);
        let lease_multi = acquire_module_threads_with_env(4, &env_uncapped, 202);
        assert_eq!(lease_multi.threads(), 3);
    }

    #[test]
    fn direct_rustc_without_slot_dir_scales_by_cgu_count() {
        let env = BudgetEnv {
            cpu_llvm: Some("14".into()),
            available_parallelism: Some(14),
            ..Default::default()
        };
        assert_eq!(acquire_module_threads_with_env(1, &env, 1).threads(), 14);
        assert_eq!(acquire_module_threads_with_env(2, &env, 2).threads(), 7);
        assert_eq!(acquire_module_threads_with_env(8, &env, 3).threads(), 1);
        assert_eq!(acquire_module_threads_with_env(16, &env, 4).threads(), 1);
    }

    #[test]
    fn solo_cgu_scales_up_to_host_base_budget_with_slot_dir() {
        let dir = TempDirGuard::new("solo-14");
        let env = BudgetEnv {
            cpu_llvm: Some("14".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("14".into()),
            available_parallelism: Some(14),
            ..Default::default()
        };
        let lease = acquire_module_threads_with_env(1, &env, 3001);
        assert_eq!(lease.threads(), 14);
        assert_eq!(lease._locks.len(), 13);
    }

    #[test]
    fn multi_cgu_with_dynamic_leasing_avoids_oversubscription_and_bursts_tail() {
        let dir = TempDirGuard::new("cgu16-tail");
        let env = BudgetEnv {
            cpu_llvm: Some("14".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("14".into()),
            available_parallelism: Some(14),
            ..Default::default()
        };

        // While remaining CGUs >= token_cap (e.g. 16 or 14 on a 14-core host),
        // short-circuit immediately to 1 thread with zero lock churn and without creating
        // `<slot_dir>/cg-tokens`.
        for remaining in [16usize, 14] {
            let lease = acquire_module_threads_with_env(remaining, &env, 4000 + remaining as u64);
            assert_eq!(lease.threads(), 1);
            assert!(lease._locks.is_empty());
        }
        assert!(
            !dir.path.join(TOKEN_SUBDIR).exists(),
            "short-circuit path must not touch cg-tokens"
        );

        // Once straggler CGUs drain below token_cap (e.g. 3 remaining on 14 cores),
        // headroom is 14 - 3 = 11 extra tokens shared across all 3 stragglers combined
        // (3 base + 11 extra = 14 total threads, zero oversubscription).
        let straggler1 = acquire_module_threads_with_env(3, &env, 4001);
        assert_eq!(straggler1._locks.len(), 11);
        assert_eq!(straggler1.threads(), 12);

        let straggler2 = acquire_module_threads_with_env(3, &env, 4002);
        assert_eq!(straggler2._locks.len(), 0);
        assert_eq!(straggler2.threads(), 1);

        let straggler3 = acquire_module_threads_with_env(3, &env, 4003);
        assert_eq!(straggler3._locks.len(), 0);
        assert_eq!(straggler3.threads(), 1);

        assert_eq!(
            straggler1.threads() + straggler2.threads() + straggler3.threads(),
            14
        );

        drop(straggler1);
        drop(straggler2);
        drop(straggler3);

        // When only 1 final tail CGU remains, it bursts across all 14 idle cores.
        let solo_tail = acquire_module_threads_with_env(1, &env, 4004);
        assert_eq!(solo_tail.threads(), 14);
        assert_eq!(solo_tail._locks.len(), 13);
    }

    #[test]
    fn concurrent_slot_token_leasing_respects_token_cap_and_releases_on_drop() {
        let dir = TempDirGuard::new("cap");
        let env = BudgetEnv {
            cpu_llvm: Some("8".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("4".into()),
            available_parallelism: Some(8),
            ..Default::default()
        };

        // First solo cgu=1 job wants 8, clamped by token_cap=4 -> 1 base + 3 extra locks = 4 threads.
        let lease1 = acquire_module_threads_with_env(1, &env, 1001);
        assert_eq!(lease1.threads(), 4);
        assert_eq!(lease1._locks.len(), 3);

        // Second concurrent job while lease1 is held: only 1 of 4 lock files remains free -> 2 threads.
        let lease2 = acquire_module_threads_with_env(1, &env, 1002);
        assert_eq!(lease2.threads(), 2);
        assert_eq!(lease2._locks.len(), 1);

        // Third concurrent job while all 4 lock files are held -> falls back to 1 thread.
        let lease3 = acquire_module_threads_with_env(1, &env, 1003);
        assert_eq!(lease3.threads(), 1);
        assert_eq!(lease3._locks.len(), 0);

        // Total extra tokens held across all active leases never exceeds token_cap (4).
        let total_locks = lease1._locks.len() + lease2._locks.len() + lease3._locks.len();
        assert_eq!(total_locks, 4);

        // Dropping lease1 releases its 3 locks immediately so a subsequent job can reclaim them.
        drop(lease1);
        let lease4 = acquire_module_threads_with_env(1, &env, 1004);
        assert_eq!(lease4.threads(), 4);
        assert_eq!(lease4._locks.len(), 3);

        drop(lease2);
        drop(lease3);
        drop(lease4);
    }

    #[test]
    fn active_compiler_lanes_cap_extra_backend_tokens_without_blocking_solo_burst() {
        let dir = TempDirGuard::new("lanes-headroom");
        let lanes_dir = dir.path.join(LANES_SUBDIR);
        fs::create_dir_all(&lanes_dir).expect("create lanes dir");
        let env = BudgetEnv {
            cpu_llvm: Some("12".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("12".into()),
            available_parallelism: Some(12),
            ..Default::default()
        };

        // Hold 8 active compiler lane locks (simulating 8 concurrent workers).
        let mut held_lanes = Vec::new();
        for i in 0..8 {
            let f = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(lanes_dir.join(format!("{i}.lock")))
                .unwrap();
            f.try_lock().unwrap();
            held_lanes.push(f);
        }

        // Headroom is 12 - 8 = 4 extra tokens across ALL concurrent workers combined.
        let w1 = acquire_module_threads_with_env(1, &env, 5001);
        assert_eq!(w1._locks.len(), 4);
        assert_eq!(w1.threads(), 5);
        let w2 = acquire_module_threads_with_env(1, &env, 5002);
        assert_eq!(w2._locks.len(), 0);
        assert_eq!(w2.threads(), 1);
        drop(w1);
        drop(w2);

        // When 7 lanes drop (1 solo critical-path crate left), it bursts back to full 12 threads.
        held_lanes.truncate(1);
        let solo = acquire_module_threads_with_env(1, &env, 5003);
        assert_eq!(solo.threads(), 12);
        assert_eq!(solo._locks.len(), 11);
    }
}
