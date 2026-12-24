//! Clean-Room Whizzler v2 Resident Compilation Daemon (`whizzlerd-v2`).
//!
//! Speaks the authoritative v2 wire protocol (`01-outer-crates.md` §4.3 /
//! `04-wz-mir.md` §7.2):
//! - Transport: Unix domain socket (`0600` in a `0700` directory, bound under
//!   `umask(0o077)` with zero TOCTOU exposure) on Unix; loopback TCP
//!   (`127.0.0.1:0`) with 256-bit OS CSPRNG hex auth token file on Windows.
//! - Authentication: every connection must send `AUTH <token>` first. Without
//!   `--auth-token`, a 256-bit OS CSPRNG token is generated; on Unix it is published
//!   in a `0600` file `<socket>.token` next to the socket (written atomically before
//!   the socket is bound, removed on exit), on Windows in the `<port> <token>` endpoint file.
//! - Shutdown: `SHUTDOWN`, `--idle-secs`, SIGTERM/SIGINT (Unix), and console control
//!   events (Windows `SetConsoleCtrlHandler`) all take the same graceful path: no new
//!   compile starts, a running compile finishes, every admitted response is fully written
//!   (bounded wait), then the socket/endpoint and token files are removed.
//! - Concurrency: each connection is served on its own thread with a 30 s socket
//!   read/write timeout, so idle clients never block others; compile requests are
//!   serialized by a mutex (per-request state reset, §7.1), control lines are not.
//!   `--idle-secs` counts time since the last command with no compile in flight.
//! - Connection admission: an accepted connection must complete `AUTH` within a 5 s
//!   total deadline measured from accept (not per read), and may send at most 4 KiB
//!   per line before authenticating. At the 64-connection cap the oldest
//!   still-unauthenticated connection is evicted in favour of the new one, so
//!   unauthenticated connections can never starve authenticated clients.
//! - Control & Handshake lines (UTF-8 `\n`-delimited, bounded to 4 KiB before `AUTH`
//!   and 16 MiB after):
//!   - `AUTH <token>\n` -> `READY\n` or `ERROR <reason>\n`
//!   - `PING\n` -> `READY\n` (connection stays open)
//!   - `SHUTDOWN\n` -> `READY\n` (graceful daemon exit)
//!   - Any malformed control command / invalid JSON / unsupported `protocol_version`
//!     -> `ERROR <reason>\n` (plain UTF-8 line, never a binary `R` frame) and closes.
//! - Compile request: single UTF-8 JSON line (`DaemonRequest`).
//! - Framed response stream: 5-byte **BIG-ENDIAN** frame header `[tag: u8, len: u32 BE]`
//!   followed by `len` payload bytes (hard cap `67_108_864` bytes / 64 MiB):
//!   - `b'O'`: captured stdout chunk
//!   - `b'E'`: captured stderr chunk
//!   - `b'R'`: single unsplit terminal JSON result
//!     `{"ok":bool,"exit_code":i32,"compile_ms":u64,"delta_hit":bool,"error":...}`
//!     plus an optional `"warning"` string (e.g. the delta ABI baseline could not be
//!     persisted, so the next delta request will fall back to a full compile) and, when
//!     a requested delta missed, `"delta_fallback":{"kind":<DeltaFallbackReason>,"detail":...}`.
//!     `ok:false` always carries a non-zero `exit_code`.
//! - Source loading: `prune_untouched` attaches `PruningFileLoader`, a verbatim
//!   stat-validated read cache (`04-wz-mir.md` §7.3). It never rewrites source text,
//!   so every artifact, exported MIR/metadata and ABI baseline of a full compile is
//!   identical to an uncached compile.

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use rustc_data_structures::base_n::{CASE_INSENSITIVE, ToBaseN};
use rustc_driver::{Callbacks, Compilation};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;

use rustc_codegen_whizzler_v2::delta_compile::{
    DELTA_OBJECT_FILENAME, DRIVER_ABI_SUFFIX, DRIVER_DELTA_OBJ_SUFFIX, DRIVER_DELTA_ROOTS_SUFFIX,
    DRIVER_INPUTS_SUFFIX, DeltaAbiFingerprint, DeltaFallbackReason, DeltaFastContext,
    PendingDriverBaseline, compile_driver_rlib_delta_with_context,
    compile_hotpatch_direct_with_context, compute_crate_abi_fingerprint, delta_abi_sidecar_path,
    driver_sidecar_path, invalidate_delta_abi_baseline, invalidate_delta_abi_sidecar,
    resolve_hotpatch_sidecar_path, try_compile_delta_with_context,
};
use rustc_codegen_whizzler_v2::pruning_loader::{
    PrunedPathsSink, ReadDigestsSink, make_pruning_file_loader_with_digests,
    make_speculative_pruning_file_loader_with_digests,
};
use rustc_codegen_whizzler_v2::driver::{
    PostCodegenHookGuard, WzBackendEnv, clear_post_codegen_tcx_hook, publish_mono_cache_force,
    scope_incremental_dir, set_canonical_backend_image, set_daemon_mode, set_post_codegen_tcx_hook,
    sync_content_cache_dir,
};
use rustc_codegen_whizzler_v2::{
    WzCodegenBackend, enable_ram_body_cache, reset_daemon_state, reset_vault_stats,
};
use rustc_session::config::{OutFileName, OutputType, OutputTypes};
use rustc_session::output::out_filename;
use rustc_span::def_id::LOCAL_CRATE;
use wz_runtime::driver_contract::{hashed_delta_dir_for, pruned_incremental_dir};

/// Hard maximum payload length per framed daemon message (64 MiB).
const MAX_FRAME_BYTES: usize = 67_108_864;
/// Hard maximum UTF-8 request/control line length (16 MiB).
const MAX_REQUEST_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Supported daemon JSON wire protocol version (`01-outer-crates.md` §4.3).
const SUPPORTED_PROTOCOL_VERSION: u64 = 1;
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 1800;
/// Per-connection socket read/write timeout: a silent or stalled client is
/// disconnected instead of pinning its handler thread forever.
const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum number of concurrently served client connections.
const MAX_CONCURRENT_CLIENTS: usize = 64;
/// Hard ceiling on live handler threads, including evicted unauthenticated
/// connections whose threads are still unwinding after their socket was shut down.
const HARD_CLIENT_CEILING: usize = MAX_CONCURRENT_CLIENTS * 2;
/// Total time (from accept, NOT per read) a connection has to complete `AUTH`.
const AUTH_DEADLINE: Duration = Duration::from_secs(5);
/// Upper bound on how long shutdown waits for in-flight responses to finish writing
/// after the last compile completed (each write is itself bounded by `CLIENT_IO_TIMEOUT`).
const RESPONSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
/// Idle duration after the last command before releasing cached mimalloc pages kept warm
/// between back-to-back compiles below the soft RSS ceiling on `< 16 GiB` or unknown-RAM hosts.
const LOW_RAM_IDLE_MALLOC_PURGE_DELAY: Duration = Duration::from_secs(2);
/// Idle duration on `>= 16 GiB` hosts so warm workers keep mimalloc pages mapped across
/// 2–5s gaps between consecutive edit builds (Tier-1/Tier-2 RSS checks still enforce ceilings
/// immediately after every compile).
const HIGH_RAM_IDLE_MALLOC_PURGE_DELAY: Duration = Duration::from_secs(30);
/// Maximum line length accepted before a connection has authenticated.
const MAX_PREAUTH_LINE_BYTES: usize = 4096;
/// Default soft RSS ceiling (MiB) on >= 16 GiB hosts for clearing resident daemon caches
/// (`global_rmeta_cache`, `prune_cache`, `global_content_cache`) between compiles without
/// killing the warm worker process. Overridden by `WHIZZLER_WORKER_SOFT_RSS_MB`; `0` disables.
const DEFAULT_WORKER_SOFT_RSS_MB: u64 = 1024;
/// Default hard RSS ceiling (MiB) on >= 16 GiB hosts for recycling a resident worker between
/// compiles when RSS remains above this threshold after the soft cache reset.
/// Overridden by `WHIZZLER_WORKER_MAX_RSS_MB`; `0` disables RSS-based recycling.
const DEFAULT_WORKER_MAX_RSS_MB: u64 = 1536;
/// Conservative soft/hard RSS ceilings (MiB) used on constrained (< 16 GiB RAM) hosts.
const LOW_RAM_WORKER_SOFT_RSS_MB: u64 = 640;
const LOW_RAM_WORKER_MAX_RSS_MB: u64 = 768;
/// Physical RAM threshold (16 GiB) above which higher worker RSS ceilings are used by default.
const HIGH_RAM_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Returns total physical host RAM in bytes when cheaply queryable from the OS.
fn total_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `hw.memsize` writes a 64-bit unsigned byte count into `memsize`.
        let rc = unsafe {
            libc::sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<libc::c_char>(),
                (&mut memsize as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u64>() && memsize > 0 {
            Some(memsize)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    {
        // SAFETY: `sysconf` with `_SC_PHYS_PAGES` and `_SC_PAGESIZE` has no preconditions.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page_size > 0 {
            (pages as u64).checked_mul(page_size as u64)
        } else {
            None
        }
    }

    #[cfg(windows)]
    {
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
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ull_total_phys > 0 {
            Some(status.ull_total_phys)
        } else {
            None
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

/// Selects default `(soft_mb, max_mb)` worker RSS ceilings based on host physical RAM.
/// Falls back conservatively to `(640, 768)` when RAM is `< 16 GiB` or unavailable.
fn default_worker_rss_mb_for_host_ram(total_ram_bytes: Option<u64>) -> (u64, u64) {
    match total_ram_bytes {
        Some(ram) if ram >= HIGH_RAM_THRESHOLD_BYTES => {
            (DEFAULT_WORKER_SOFT_RSS_MB, DEFAULT_WORKER_MAX_RSS_MB)
        }
        _ => (LOW_RAM_WORKER_SOFT_RSS_MB, LOW_RAM_WORKER_MAX_RSS_MB),
    }
}

fn host_default_worker_rss_mb() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| default_worker_rss_mb_for_host_ram(total_host_ram_bytes()))
}

/// Selects the idle mimalloc purge delay based on host physical RAM (`30s` on `>= 16 GiB`
/// hosts, `2s` on `< 16 GiB` or unknown-RAM hosts).
fn idle_malloc_purge_delay_for_host_ram(total_ram_bytes: Option<u64>) -> Duration {
    if total_ram_bytes.is_some_and(|ram| ram >= HIGH_RAM_THRESHOLD_BYTES) {
        HIGH_RAM_IDLE_MALLOC_PURGE_DELAY
    } else {
        LOW_RAM_IDLE_MALLOC_PURGE_DELAY
    }
}

fn host_idle_malloc_purge_delay() -> Duration {
    static DELAY: OnceLock<Duration> = OnceLock::new();
    *DELAY.get_or_init(|| idle_malloc_purge_delay_for_host_ram(total_host_ram_bytes()))
}

/// Reads the current process resident set size (RSS) in bytes using cheap OS APIs.
fn current_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Prefer `ri_phys_footprint` via `proc_pid_rusage`: unlike `pti_resident_size`, it
        // excludes freed `MADV_FREE` allocator pages that macOS keeps lazily mapped until
        // system pressure, avoiding false cache wipes and worker kills mid-build.
        // SAFETY: `rusage_info_v2` is a plain C struct; `proc_pid_rusage` fills it on return 0.
        let mut rusage: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V2,
                (&mut rusage as *mut libc::rusage_info_v2).cast::<libc::rusage_info_t>(),
            )
        };
        if rc == 0 && rusage.ri_phys_footprint > 0 {
            return Some(rusage.ri_phys_footprint);
        }
        // Fallback to `proc_taskinfo` resident size.
        let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        let ret = unsafe {
            libc::proc_pidinfo(
                libc::getpid(),
                libc::PROC_PIDTASKINFO,
                0,
                (&mut info as *mut libc::proc_taskinfo).cast::<libc::c_void>(),
                size,
            )
        };
        if ret == size {
            Some(info.pti_resident_size)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    {
        let statm = fs::read_to_string("/proc/self/statm").ok()?;
        let rss_pages = statm.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return None;
        }
        rss_pages.checked_mul(page_size as u64)
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Resolves an RSS limit in bytes from an optional MiB string override. `0` disables
/// (`None`); unset or invalid falls back to `default_mb`.
fn resolve_rss_limit_bytes(raw: Option<&str>, default_mb: u64) -> Option<u64> {
    let default_bytes = default_mb.saturating_mul(1024 * 1024);
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(default_bytes);
    };
    match val.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => Some(mb.saturating_mul(1024 * 1024)),
        Err(_) => Some(default_bytes),
    }
}

/// Resolves the soft worker RSS ceiling in bytes from an optional `WHIZZLER_WORKER_SOFT_RSS_MB`
/// value. `0` disables the soft cache-reset tier (`None`); unset or invalid falls back to
/// the host-RAM-scaled default (`1024 MiB` on >= 16 GiB hosts, `640 MiB` on < 16 GiB hosts).
fn resolve_worker_soft_rss_bytes(raw: Option<&str>) -> Option<u64> {
    resolve_rss_limit_bytes(raw, host_default_worker_rss_mb().0)
}

/// Resolves the hard worker RSS ceiling in bytes from an optional `WHIZZLER_WORKER_MAX_RSS_MB`
/// value (or process environment fallback). `0` disables recycling (`None`); unset or invalid
/// falls back to the host-RAM-scaled default (`1536 MiB` on >= 16 GiB hosts, `768 MiB` on < 16 GiB hosts).
fn resolve_worker_max_rss_bytes(raw: Option<&str>) -> Option<u64> {
    resolve_rss_limit_bytes(raw, host_default_worker_rss_mb().1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RssAction {
    KeepWarm,
    ResetCachesOnly,
    RecycleWorker,
}

/// Evaluates the two-tier RSS policy:
/// 1. When both `soft_limit` and `hard_limit` are set, `effective_soft = soft.min(hard)`.
///    If `rss > effective_soft`, clears daemon caches and re-reads RSS.
/// 2. Only if RSS is STILL `> hard_limit` afterwards (or if soft reset is disabled),
///    returns `RssAction::RecycleWorker`.
fn evaluate_two_tier_rss(
    initial_rss: Option<u64>,
    soft_limit: Option<u64>,
    hard_limit: Option<u64>,
    mut reset_and_reread: impl FnMut() -> Option<u64>,
) -> RssAction {
    let Some(mut latest_rss) = initial_rss else {
        return RssAction::KeepWarm;
    };
    let effective_soft = match (soft_limit, hard_limit) {
        (Some(soft), Some(hard)) => Some(soft.min(hard)),
        (soft, _) => soft,
    };
    let mut reset_done = false;
    if effective_soft.is_some_and(|soft| latest_rss > soft) {
        reset_done = true;
        if let Some(after) = reset_and_reread() {
            latest_rss = after;
        }
    }
    if hard_limit.is_some_and(|hard| latest_rss > hard) {
        return RssAction::RecycleWorker;
    }
    if reset_done {
        RssAction::ResetCachesOnly
    } else {
        RssAction::KeepWarm
    }
}

/// Workaround for an upstream macOS `libmimalloc-sys` v0.1.49 bug: `mi_malloc_zone`
/// declares `version = 10`, which causes `libsystem_malloc`'s `_malloc_fork_child` to
/// invoke `zone->introspect->reinit_lock(zone)` on every `fork()` (e.g. when `rustc`
/// spawns `cc`), but `alloc-override-zone.c` leaves `reinit_lock` NULL.
#[cfg(target_os = "macos")]
fn patch_macos_mimalloc_fork_hook() {
    #[repr(C)]
    struct AppleMallocIntrospection {
        enumerator: *const libc::c_void,
        good_size: *const libc::c_void,
        check: *const libc::c_void,
        print: *const libc::c_void,
        log: *const libc::c_void,
        force_lock: *const libc::c_void,
        force_unlock: Option<unsafe extern "C" fn(*mut libc::c_void)>,
        statistics: *const libc::c_void,
        zone_locked: *const libc::c_void,
        enable_discharge_checking: *const libc::c_void,
        disable_discharge_checking: *const libc::c_void,
        discharge: *const libc::c_void,
        enumerate_discharged_pointers: *const libc::c_void,
        reinit_lock: Option<unsafe extern "C" fn(*mut libc::c_void)>,
    }

    #[repr(C)]
    struct AppleMallocZone {
        reserved1: *mut libc::c_void,
        reserved2: *mut libc::c_void,
        size: *const libc::c_void,
        malloc: *const libc::c_void,
        calloc: *const libc::c_void,
        valloc: *const libc::c_void,
        free: *const libc::c_void,
        realloc: *const libc::c_void,
        destroy: *const libc::c_void,
        zone_name: *const libc::c_char,
        batch_malloc: *const libc::c_void,
        batch_free: *const libc::c_void,
        introspect: *mut AppleMallocIntrospection,
        version: libc::c_uint,
    }

    unsafe extern "C" fn noop_reinit_lock(_zone: *mut libc::c_void) {}

    unsafe extern "C" {
        fn malloc_get_all_zones(
            task: libc::c_uint,
            reader: *const libc::c_void,
            addresses: *mut *mut *mut AppleMallocZone,
            count: *mut libc::c_uint,
        ) -> libc::c_int;
        fn malloc_get_zone_name(zone: *mut AppleMallocZone) -> *const libc::c_char;
    }

    // SAFETY: `malloc_get_all_zones(0, NULL, ...)` enumerates all registered zones in the
    // current process. For the `"mimalloc"` zone (version >= 9), we fill in its missing
    // `reinit_lock` callback inside mimalloc's writable `static mi_introspect`.
    unsafe {
        let mut zones: *mut *mut AppleMallocZone = std::ptr::null_mut();
        let mut count: libc::c_uint = 0;
        if malloc_get_all_zones(0, std::ptr::null(), &mut zones, &mut count) != 0
            || zones.is_null()
        {
            return;
        }
        for i in 0..(count as usize) {
            let zone = *zones.add(i);
            if zone.is_null() {
                continue;
            }
            let name_ptr = malloc_get_zone_name(zone);
            if name_ptr.is_null() {
                continue;
            }
            let name = std::ffi::CStr::from_ptr(name_ptr);
            if name.to_bytes() != b"mimalloc" || (*zone).version < 9 || (*zone).introspect.is_null()
            {
                continue;
            }
            if (*(*zone).introspect).reinit_lock.is_none() {
                (*(*zone).introspect).reinit_lock =
                    (*(*zone).introspect).force_unlock.or(Some(noop_reinit_lock));
            }
        }
    }
}

/// Returns `true` when mimalloc arenas should be disabled (`MIMALLOC_ARENA_RESERVE=0`
/// or truthy `MIMALLOC_DISALLOW_ARENA_ALLOC`), or on `< 16 GiB` / unknown-RAM hosts when
/// neither arena override is explicitly set. Leaves arenas enabled on `>= 16 GiB` hosts
/// when unset so allocation/deallocation avoids direct per-segment `mmap`/`munmap` churn.
#[cfg(any(target_os = "macos", target_os = "linux", test))]
fn should_disable_mimalloc_arenas(
    total_ram_bytes: Option<u64>,
    env_arena_reserve: Option<&str>,
    env_disallow_arena: Option<&str>,
) -> bool {
    if env_arena_reserve.is_some_and(|v| v.trim() == "0") {
        return true;
    }
    if env_disallow_arena.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    }) {
        return true;
    }
    if env_arena_reserve.is_some_and(|v| !v.trim().is_empty())
        || env_disallow_arena.is_some_and(|v| !v.trim().is_empty())
    {
        return false;
    }
    match total_ram_bytes {
        Some(ram) if ram >= HIGH_RAM_THRESHOLD_BYTES => false,
        _ => true,
    }
}

/// Configures mimalloc defaults for `whizzlerd-v2`, keeping arenas enabled on `>= 16 GiB`
/// hosts unless explicitly disabled via `MIMALLOC_ARENA_RESERVE=0` or
/// `MIMALLOC_DISALLOW_ARENA_ALLOC=1`, and disabling arenas on `< 16 GiB` hosts so empty
/// compile-time segments return immediately via `munmap()`.
fn configure_daemon_allocator() {
    #[cfg(target_os = "macos")]
    patch_macos_mimalloc_fork_hook();

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    unsafe {
        // Mimalloc v3 `mi_option_t` ordinals (verified against `libmimalloc-sys` v0.1.49 /
        // mimalloc 3.3.2 `include/mimalloc.h`):
        // - 15: `mi_option_purge_delay` (keep pages warm for 500 ms mid-compile; explicit
        //       `mi_collect(true)` still purges immediately between compiles)
        // - 23: `mi_option_arena_reserve` (0 = do not pin a persistent 1 GiB arena)
        // - 26: `mi_option_disallow_arena_alloc` (1 = allocate OS segments directly so
        //       `mi_collect(true)` immediately `munmap()`s empty segments)
        if libmimalloc_sys::mi_version() >= 30000 {
            const MI_OPTION_PURGE_DELAY: libc::c_int = 15;
            const MI_OPTION_ARENA_RESERVE: libc::c_int = 23;
            const MI_OPTION_DISALLOW_ARENA_ALLOC: libc::c_int = 26;
            libmimalloc_sys::mi_option_set_default(MI_OPTION_PURGE_DELAY, 500);
            let arena_reserve = std::env::var("MIMALLOC_ARENA_RESERVE").ok();
            let disallow_arena = std::env::var("MIMALLOC_DISALLOW_ARENA_ALLOC").ok();
            if should_disable_mimalloc_arenas(
                total_host_ram_bytes(),
                arena_reserve.as_deref(),
                disallow_arena.as_deref(),
            ) {
                libmimalloc_sys::mi_option_set_default(MI_OPTION_ARENA_RESERVE, 0);
                libmimalloc_sys::mi_option_set_default(MI_OPTION_DISALLOW_ARENA_ALLOC, 1);
            }
        }
    }
}

/// Advises the OS allocator to return freed pages (such as rustc compile arenas) back
/// to the kernel so resident worker RSS drops immediately between compiles.
fn release_malloc_pages() {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    // SAFETY: `mi_collect(true)` is thread-safe and force-collects empty pages/segments,
    // returning them to the kernel via `munmap()` when arena reservation is disabled.
    unsafe {
        libmimalloc_sys::mi_collect(true);
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(
                zone: *mut libc::c_void,
                goal: libc::size_t,
            ) -> libc::size_t;
        }
        // SAFETY: Passing NULL for `zone` and `0` for `goal` is Apple's documented
        // `<malloc/malloc.h>` API to purge unused pages across any remaining system zones.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

/// Returns `true` when the rustc arguments select `-O0` (no optimization level flag, or
/// the last `-C opt-level=` is `0`). Fails closed (`false`) on `@argfile` response files
/// and stops flag scanning at `--`.
fn args_are_opt_level_zero(args: &[String]) -> bool {
    fn parse_opt_level(kv: &str) -> Option<&str> {
        kv.strip_prefix("opt-level=")
            .or_else(|| kv.strip_prefix("opt_level="))
    }
    let mut opt_level: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg.starts_with('@') {
            return false;
        }
        if arg == "-O" {
            opt_level = Some("2");
        } else if arg == "-C" || arg == "--codegen" {
            if let Some(next) = args.get(i + 1).map(String::as_str)
                && let Some(val) = parse_opt_level(next)
            {
                opt_level = Some(val);
            }
            i += 1;
        } else if let Some(val) = arg
            .strip_prefix("-C")
            .or_else(|| arg.strip_prefix("--codegen="))
            .and_then(parse_opt_level)
        {
            opt_level = Some(val);
        }
        i += 1;
    }
    matches!(opt_level, None | Some("0"))
}

/// Returns `true` when the rustc arguments select `-O0` on the host aarch64 target
/// (no optimization level flag, or the last `-C opt-level=` is `0`). Fails closed (`false`)
/// on `@argfile` response files or explicit non-aarch64 `--target` flags, and stops flag
/// scanning at `--`.
#[cfg(test)]
fn args_are_o0(args: &[String]) -> bool {
    let mut opt_level: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg.starts_with('@') {
            return false;
        }
        if arg == "-O" {
            opt_level = Some("2");
        } else if arg == "--target" {
            let Some(triple) = args.get(i + 1).map(String::as_str) else {
                return false;
            };
            if !triple.starts_with("aarch64-") && !triple.starts_with("arm64") {
                return false;
            }
            i += 1;
        } else if let Some(triple) = arg.strip_prefix("--target=") {
            if !triple.starts_with("aarch64-") && !triple.starts_with("arm64") {
                return false;
            }
        } else if arg == "-C" {
            if let Some(next) = args.get(i + 1).map(String::as_str)
                && let Some(val) = next.strip_prefix("opt-level=")
            {
                opt_level = Some(val);
            }
            i += 1;
        } else if let Some(val) = arg.strip_prefix("-Copt-level=") {
            opt_level = Some(val);
        }
        i += 1;
    }
    matches!(opt_level, None | Some("0"))
}

/// Returns `true` when allocator pages should be purged immediately after a compile:
/// whenever RSS is unavailable (`None` / `0`), or exceeds the effective threshold
/// (`soft.min(hard)` when both are set, else whichever limit is set). Back-to-back
/// compiles safely below the soft ceiling keep mimalloc segments warm to avoid
/// `munmap` / page-fault churn; idle and shutdown paths purge when pending.
fn should_release_malloc_pages(
    initial_rss: Option<u64>,
    soft_rss_bytes: Option<u64>,
    hard_rss_bytes: Option<u64>,
) -> bool {
    let Some(rss) = initial_rss.filter(|&bytes| bytes > 0) else {
        return true;
    };
    let threshold = match (soft_rss_bytes, hard_rss_bytes) {
        (Some(soft), Some(hard)) => soft.min(hard),
        (Some(soft), None) => soft,
        (None, Some(hard)) => hard,
        (None, None) => return false,
    };
    rss > threshold
}

/// Evaluates whether to purge malloc pages immediately, clear daemon caches, or
/// recycle the worker after a compile completes. Returns `(purged_now, action)`.
fn evaluate_post_compile_rss(
    initial_rss: Option<u64>,
    soft_rss_bytes: Option<u64>,
    hard_rss_bytes: Option<u64>,
    mut purge_and_reread: impl FnMut() -> Option<u64>,
    mut reset_and_reread: impl FnMut() -> Option<u64>,
) -> (bool, RssAction) {
    let purged = should_release_malloc_pages(initial_rss, soft_rss_bytes, hard_rss_bytes);
    let rss_for_tiers = if purged {
        purge_and_reread().or(initial_rss)
    } else {
        initial_rss
    };
    let action = if soft_rss_bytes.is_none() && hard_rss_bytes.is_none() {
        RssAction::KeepWarm
    } else {
        evaluate_two_tier_rss(
            rss_for_tiers,
            soft_rss_bytes,
            hard_rss_bytes,
            &mut reset_and_reread,
        )
    };
    (purged, action)
}

/// Checks resident memory after a compile finishes (under `compile_lock`).
/// - Tier 0 (conditional purge): skips `release_malloc_pages()` between back-to-back
///   compiles when measured RSS is positive and at or below the effective RSS ceiling,
///   avoiding `munmap` + page-fault churn while marking `needs_idle_purge` so idle and
///   shutdown paths return pages to the OS. Purges immediately when RSS is unavailable
///   (`None` / `0`) or exceeds the effective ceiling, re-reading RSS before escalating.
/// - Tier 1 (soft): if RSS still exceeds `soft_rss_bytes` (clamped to `hard_rss_bytes` when
///   both are set), clears daemon caches (`global_rmeta_cache`, `prune_cache`,
///   `global_content_cache`) and purges malloc pages without killing the warm worker, then
///   re-reads RSS.
/// - Tier 2 (hard): only if RSS still exceeds `hard_rss_bytes` afterwards (or if soft
///   reset is disabled), requests a graceful daemon exit once the current terminal `b'R'`
///   frame has been written and flushed.
fn maybe_recycle_worker(
    shared: &DaemonShared,
    soft_rss_bytes: Option<u64>,
    hard_rss_bytes: Option<u64>,
    _skip_macos_trim: bool,
) {
    let initial_rss = current_rss_bytes();
    let (purged, action) = evaluate_post_compile_rss(
        initial_rss,
        soft_rss_bytes,
        hard_rss_bytes,
        || {
            release_malloc_pages();
            current_rss_bytes()
        },
        || {
            reset_daemon_state();
            clear_delta_abi_cache();
            release_malloc_pages();
            current_rss_bytes()
        },
    );
    shared.needs_idle_purge.store(!purged, Ordering::Release);
    if action == RssAction::RecycleWorker {
        shared.shutdown.store(true, Ordering::SeqCst);
    }
}

/// Forcibly shuts down an accepted connection from another thread (used to evict or
/// expire unauthenticated connections; wakes the handler's blocked read).
type ConnCloser = Box<dyn Fn() + Send>;

/// Big-endian 5-byte frame writer shared by stdout/stderr capture and terminal `R` frames.
///
/// Terminal `b'R'` frames are NEVER split across multiple frames; payloads exceeding
/// `MAX_FRAME_BYTES` (64 MiB) return `Err(InvalidInput)`.
fn write_be_frame<W: Write + ?Sized>(w: &mut W, tag: u8, payload: &[u8]) -> io::Result<()> {
    if tag == b'R' {
        if payload.len() > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "terminal R frame payload ({} bytes) exceeds 64 MiB limit ({MAX_FRAME_BYTES})",
                    payload.len()
                ),
            ));
        }
        let mut hdr = [0u8; 5];
        hdr[0] = b'R';
        hdr[1..5].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        w.write_all(&hdr)?;
        w.write_all(payload)?;
        return w.flush();
    }

    if payload.is_empty() {
        let mut hdr = [0u8; 5];
        hdr[0] = tag;
        w.write_all(&hdr)?;
        return w.flush();
    }

    let mut offset = 0usize;
    while offset < payload.len() {
        let end = offset.saturating_add(MAX_FRAME_BYTES).min(payload.len());
        let chunk = &payload[offset..end];
        let mut hdr = [0u8; 5];
        hdr[0] = tag;
        hdr[1..5].copy_from_slice(&(chunk.len() as u32).to_be_bytes());
        w.write_all(&hdr)?;
        w.write_all(chunk)?;
        offset = end;
    }
    w.flush()
}

/// Result of reading a single newline-delimited request/control line with a hard byte cap.
#[derive(Debug, PartialEq, Eq)]
enum ReadLineStatus {
    Eof,
    Line(String),
    TooLong,
}

/// Reads at most `max_bytes` up to and including `\n` without allocating unbounded memory
/// on newline-free input floods.
fn read_line_bounded<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<ReadLineStatus> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(ReadLineStatus::Eof);
            }
            let line = String::from_utf8(buf).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("invalid UTF-8: {e}"))
            })?;
            return Ok(ReadLineStatus::Line(line));
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if buf.len().saturating_add(take) > max_bytes {
                reader.consume(take);
                return Ok(ReadLineStatus::TooLong);
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            let line = String::from_utf8(buf).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("invalid UTF-8: {e}"))
            })?;
            return Ok(ReadLineStatus::Line(line));
        }
        let avail_len = available.len();
        if buf.len().saturating_add(avail_len) > max_bytes {
            reader.consume(avail_len);
            return Ok(ReadLineStatus::TooLong);
        }
        buf.extend_from_slice(available);
        reader.consume(avail_len);
    }
}

/// Fills `buf` with cryptographically secure random bytes from the OS CSPRNG.
fn fill_os_csprng(buf: &mut [u8]) -> io::Result<()> {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        unsafe extern "C" {
            fn arc4random_buf(buf: *mut libc::c_void, nbytes: libc::size_t);
        }
        // SAFETY: `buf.as_mut_ptr()` is valid for `buf.len()` writable bytes.
        unsafe {
            arc4random_buf(buf.as_mut_ptr().cast::<libc::c_void>(), buf.len());
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = unsafe {
                libc::getrandom(
                    buf[filled..].as_mut_ptr().cast::<libc::c_void>(),
                    buf.len() - filled,
                    0,
                )
            };
            if n > 0 {
                filled += n as usize;
                continue;
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if err.raw_os_error() == Some(libc::ENOSYS) {
                let mut f = fs::File::open("/dev/urandom")?;
                f.read_exact(&mut buf[filled..])?;
                return Ok(());
            }
            return Err(err);
        }
        Ok(())
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "linux",
            target_os = "android"
        ))
    ))]
    {
        let mut f = fs::File::open("/dev/urandom")?;
        f.read_exact(buf)?;
        Ok(())
    }

    #[cfg(windows)]
    {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        let len = u32::try_from(buf.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "CSPRNG buffer too large"))?;
        // SAFETY: `buf` is valid for `len` writable bytes; null algorithm handle is valid
        // when `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is set.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(io::Error::other(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                status as u32
            )));
        }
        Ok(())
    }
}

/// Generates a 256-bit (64 lowercase hex character) daemon auth token from the OS CSPRNG.
fn generate_csprng_token_hex() -> io::Result<String> {
    let mut raw = [0u8; 32];
    fill_os_csprng(&mut raw)?;
    Ok(wz_runtime::hash::hex_of(&raw))
}

#[derive(Debug)]
struct DaemonRequest {
    args: Vec<String>,
    cwd: Option<PathBuf>,
    env: HashMap<String, String>,
    incremental_dir: Option<PathBuf>,
    strip_incremental: Option<bool>,
    prewarm: bool,
    changed_files: Vec<PathBuf>,
    prune_untouched: bool,
    delta_base_dir: Option<PathBuf>,
    delta_rlib: Option<PathBuf>,
    hotpatch_base: Option<PathBuf>,
    hotpatch_out: Option<PathBuf>,
    ram_cache_mb: Option<usize>,
    reset_caches: bool,
    framed: bool,
}

impl DaemonRequest {
    fn from_json(line: &str) -> Result<Self, String> {
        let val: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("invalid request JSON: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| "daemon request must be a JSON object".to_string())?;

        if let Some(pv) = obj.get("protocol_version") {
            match pv.as_u64() {
                Some(v) if v == SUPPORTED_PROTOCOL_VERSION => {}
                _ => {
                    return Err("unsupported protocol_version".to_string());
                }
            }
        }

        if let Some(codegen) = obj.get("codegen") {
            let Some(cg) = codegen.as_str() else {
                return Err("request `codegen` must be a string".to_string());
            };
            if !cg.is_empty() && cg != "whizzler-v2" && cg != "whizzler" {
                return Err(format!("unsupported codegen `{cg}`"));
            }
        }

        let args_arr = obj
            .get("args")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "request missing `args` array".to_string())?;
        let mut args = Vec::with_capacity(args_arr.len());
        for entry in args_arr {
            let s = entry
                .as_str()
                .ok_or_else(|| "request `args` entries must be strings".to_string())?;
            args.push(s.to_string());
        }

        let cwd = match obj.get("cwd") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                Some(PathBuf::from(v.as_str().ok_or_else(|| {
                    "request `cwd` must be a string".to_string()
                })?))
            }
        };

        let mut env = HashMap::new();
        if let Some(env_val) = obj.get("env")
            && !env_val.is_null()
        {
            if let Some(env_obj) = env_val.as_object() {
                for (k, v) in env_obj {
                    let s = v
                        .as_str()
                        .ok_or_else(|| format!("request `env.{k}` must be a string"))?;
                    env.insert(k.clone(), s.to_string());
                }
            } else if let Some(env_arr) = env_val.as_array() {
                for entry in env_arr {
                    let pair = entry
                        .as_array()
                        .filter(|a| a.len() == 2)
                        .ok_or_else(|| "request `env` array entries must be [key, value] string pairs".to_string())?;
                    let k = pair[0]
                        .as_str()
                        .ok_or_else(|| "request `env` pair key must be a string".to_string())?;
                    let v = pair[1]
                        .as_str()
                        .ok_or_else(|| "request `env` pair value must be a string".to_string())?;
                    env.insert(k.to_string(), v.to_string());
                }
            } else {
                return Err("request `env` must be a JSON object or [key, value] array".to_string());
            }
        }

        let incremental_dir = match obj.get("incremental_dir") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "request `incremental_dir` must be a string".to_string())?;
                if s.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(s))
                }
            }
        };

        let strip_incremental = match obj.get("strip_incremental") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(
                v.as_bool()
                    .ok_or_else(|| "request `strip_incremental` must be a boolean".to_string())?,
            ),
        };

        let prewarm = match obj.get("prewarm") {
            None | Some(serde_json::Value::Null) => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "request `prewarm` must be a boolean".to_string())?,
        };

        let changed_files = obj
            .get("changed_files")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(PathBuf::from))
                    .collect()
            })
            .unwrap_or_default();

        let prune_untouched = obj
            .get("prune_untouched")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let delta_base_dir = obj
            .get("delta_base_dir")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let delta_rlib = obj
            .get("delta_rlib")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let hotpatch_base = obj
            .get("hotpatch_base")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let hotpatch_out = obj
            .get("hotpatch_out")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let ram_cache_mb = obj
            .get("ram_cache_mb")
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok());

        let reset_caches = obj
            .get("reset_caches")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let framed = match obj.get("framed") {
            None | Some(serde_json::Value::Null) => true,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "request `framed` must be a boolean".to_string())?,
        };

        Ok(Self {
            args,
            cwd,
            env,
            incremental_dir,
            strip_incremental,
            prewarm,
            changed_files,
            prune_untouched,
            delta_base_dir,
            delta_rlib,
            hotpatch_base,
            hotpatch_out,
            ram_cache_mb,
            reset_caches,
            framed,
        })
    }
}

/// Applies `prune_untouched`, `strip_incremental`, `prewarm`, and optional `incremental_dir`
/// cleanly to `rustc` args, replacing or removing `-C incremental=...` flags and respecting `--`.
fn prepare_rustc_args(
    raw_args: &[String],
    incremental_dir: Option<&Path>,
    prune_untouched: bool,
    strip_incremental: Option<bool>,
    prewarm: bool,
) -> Vec<String> {
    let strip = prewarm || strip_incremental.unwrap_or(prune_untouched);
    let mut rustc_args = if strip || incremental_dir.is_some() {
        pruned_incremental_dir(raw_args)
    } else {
        raw_args.to_vec()
    };

    if rustc_args.is_empty() || !rustc_args[0].contains("rustc") {
        rustc_args.insert(0, "rustc".to_string());
    }

    if !strip && let Some(inc_dir) = incremental_dir {
        let flag_val = format!("incremental={}", inc_dir.display());
        if let Some(dd_pos) = rustc_args.iter().position(|a| a == "--") {
            rustc_args.insert(dd_pos, flag_val);
            rustc_args.insert(dd_pos, "-C".to_string());
        } else {
            rustc_args.push("-C".to_string());
            rustc_args.push(flag_val);
        }
    }

    rustc_args
}

/// Returns `true` when `args` contain a non-empty `-C incremental=<dir>` or
/// `-Cincremental=<dir>` flag before `--`.
fn args_have_incremental(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "-C" {
            if args
                .get(i + 1)
                .and_then(|next| next.strip_prefix("incremental="))
                .is_some_and(|dir| !dir.is_empty())
            {
                return true;
            }
            i += 2;
            continue;
        }
        if arg
            .strip_prefix("-Cincremental=")
            .is_some_and(|dir| !dir.is_empty())
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Rewrites every active `-C incremental=<dir>` / `-Cincremental=<dir>` flag (before `--`)
/// through [`scope_incremental_dir`] so rustc incremental `WorkProduct` artifacts are
/// isolated by backend image digest and `WzBackendEnv` codegen mode.
fn scope_rustc_incremental_args(args: &mut [String], env: &WzBackendEnv) {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--" {
            break;
        }
        if args[i] == "-C" {
            if let Some(next) = args.get_mut(i + 1)
                && let Some(raw_dir) = next.strip_prefix("incremental=")
                && !raw_dir.is_empty()
                && let Some(scoped) = scope_incremental_dir(Path::new(raw_dir), env)
            {
                *next = format!("incremental={}", scoped.display());
            }
            i += 2;
            continue;
        }
        if let Some(raw_dir) = args[i].strip_prefix("-Cincremental=")
            && !raw_dir.is_empty()
            && let Some(scoped) = scope_incremental_dir(Path::new(raw_dir), env)
        {
            args[i] = format!("-Cincremental={}", scoped.display());
        }
        i += 1;
    }
}

/// Returns `false` if optimization flags could enable MIR inlining of plain functions
/// (non-zero `-C opt-level`, `-O`, or `-Z inline-mir`), keeping speculative body pruning
/// strictly limited to opt-level 0 builds.
fn args_allow_speculative_pruning(args: &[String]) -> bool {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--" {
            break;
        }
        if arg == "-O" {
            return false;
        }
        if arg == "-C" {
            if let Some(val) = iter.next()
                && let Some(level) = val.strip_prefix("opt-level=")
                && level != "0"
            {
                return false;
            }
            continue;
        }
        if let Some(val) = arg.strip_prefix("-C")
            && let Some(level) = val.strip_prefix("opt-level=")
            && level != "0"
        {
            return false;
        }
        if arg == "-Z" {
            if let Some(val) = iter.next()
                && val.starts_with("inline-mir")
                && !matches!(val.as_str(), "inline-mir=false" | "inline-mir=no" | "inline-mir=0")
            {
                return false;
            }
            continue;
        }
        if let Some(val) = arg.strip_prefix("-Z")
            && val.starts_with("inline-mir")
            && !matches!(val, "inline-mir=false" | "inline-mir=no" | "inline-mir=0")
        {
            return false;
        }
    }
    true
}

/// Extracts the crate-root `.rs` source path from normalized `rustc` args.
/// Returns `None` if `@argfile` response files are present or no `.rs` positional input
/// is found, so speculative body pruning fails closed.
fn extract_crate_root_rs(args: &[String]) -> Option<PathBuf> {
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        if arg == "--" {
            break;
        }
        if arg.starts_with('@') {
            return None;
        }
        if matches!(
            arg.as_str(),
            "-o" | "--out-dir"
                | "-L"
                | "-l"
                | "--cfg"
                | "--check-cfg"
                | "--crate-name"
                | "--crate-type"
                | "--edition"
                | "--extern"
                | "--sysroot"
                | "-C"
                | "-Z"
                | "-A"
                | "-W"
                | "-D"
                | "-F"
                | "--cap-lints"
                | "--target"
                | "--emit"
                | "--error-format"
                | "--json"
                | "--color"
                | "--remap-path-prefix"
                | "--diagnostic-width"
                | "--allow"
                | "--warn"
                | "--deny"
                | "--forbid"
                | "--force-warn"
                | "--print"
                | "--explain"
                | "--codegen"
                | "--extern-html-root-url"
        ) {
            let _ = iter.next();
            continue;
        }
        if arg.starts_with('-') {
            continue;
        }
        let path = PathBuf::from(arg);
        if path.extension().is_some_and(|e| e == "rs") {
            return Some(path);
        }
        return None;
    }
    None
}

/// Removes Cargo's automatic silent `--force-warn=unused_crate_dependencies` on a
/// speculative pruned compile when `--json=...unused-externs-silent...` is present and no
/// explicit `-W`/`-D`/`-F` `unused_crate_dependencies` lint flag was requested, so pruning
/// untouched files that reference external crates does not emit bogus silent `unused_extern`
/// JSON records.
fn strip_silent_unused_extern_force_warn(args: &[String]) -> Option<Vec<String>> {
    let has_silent_json = args.iter().any(|a| {
        a.starts_with("--json=") && a.contains("unused-externs-silent")
    }) || args
        .windows(2)
        .any(|w| w[0] == "--json" && w[1].contains("unused-externs-silent"));
    if !has_silent_json {
        return None;
    }
    let has_explicit_unused_dep_lint = args.iter().enumerate().any(|(i, a)| {
        let matches_lint = |s: &str| {
            let norm = s.replace('-', "_");
            norm == "unused_crate_dependencies"
        };
        if let Some(rest) = a
            .strip_prefix("-W")
            .or_else(|| a.strip_prefix("-D"))
            .or_else(|| a.strip_prefix("-F"))
            .or_else(|| a.strip_prefix("--warn="))
            .or_else(|| a.strip_prefix("--deny="))
            .or_else(|| a.strip_prefix("--forbid="))
        {
            if !rest.is_empty() && matches_lint(rest) {
                return true;
            }
        }
        matches!(a.as_str(), "-W" | "-D" | "-F" | "--warn" | "--deny" | "--forbid")
            && args.get(i + 1).is_some_and(|n| matches_lint(n))
    });
    if has_explicit_unused_dep_lint {
        return None;
    }
    let mut out = Vec::with_capacity(args.len());
    let mut removed = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(rest) = a.strip_prefix("--force-warn=")
            && rest.replace('-', "_") == "unused_crate_dependencies"
        {
            removed = true;
            i += 1;
            continue;
        }
        if a == "--force-warn"
            && args
                .get(i + 1)
                .is_some_and(|n| n.replace('-', "_") == "unused_crate_dependencies")
        {
            removed = true;
            i += 2;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    removed.then_some(out)
}

/// Lint codes that speculative body pruning can synthetically trigger on untouched
/// parent modules (e.g. `flags/mod.rs`) when child-module call sites are pruned to
/// `loop {}`.
fn is_pruning_artifact_lint(code: &str) -> bool {
    matches!(
        code,
        "dead_code"
            | "unused_imports"
            | "unused_variables"
            | "unused_mut"
            | "unused_assignments"
            | "unreachable_code"
            | "unreachable_patterns"
            | "unused_unsafe"
            | "unused_macros"
    )
}

/// Filters `stderr` from a speculative pruned compile that succeeded (`exit_code == 0`
/// and `delta_hit`). Returns `Some(filtered_bytes)` when every stderr line is either:
/// - a benign empty `unused_extern` JSON notification,
/// - a `level == "warning"` diagnostic for a [`is_pruning_artifact_lint`] whose spans all
///   point into untouched files (never in `changed_files`), or
/// - a `"N warning(s) emitted"` summary diagnostic accompanying suppressed warnings.
/// Returns `None` (fail closed -> retry unpruned) on any error, non-JSON line, diagnostic
/// touching a changed file, or non-pruning warning.
fn filter_speculative_pruned_stderr(
    stderr: &[u8],
    cwd: Option<&Path>,
    changed_files: &[PathBuf],
) -> Option<Vec<u8>> {
    if !spec_stderr_has_output(stderr) {
        return Some(stderr.to_vec());
    }
    let cwd_owned = cwd
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_default();
    let changed_canons: HashSet<PathBuf> = changed_files
        .iter()
        .flat_map(|p| {
            let abs = if p.is_absolute() {
                p.clone()
            } else {
                cwd_owned.join(p)
            };
            let canon = fs::canonicalize(&abs).ok();
            [Some(abs), canon].into_iter().flatten()
        })
        .collect();

    let mut kept = Vec::new();
    let mut suppressed_warnings = 0usize;
    let mut summary_warnings = 0usize;

    for raw_line in stderr.split_inclusive(|&b| b == b'\n') {
        let line = raw_line.trim_ascii();
        if line.is_empty() {
            continue;
        }
        if !line.starts_with(b"{") {
            return None;
        }
        let v: serde_json::Value = serde_json::from_slice(line).ok()?;
        let msg_type = v.get("$message_type").and_then(|t| t.as_str());
        if msg_type == Some("unused_extern") {
            if v.get("unused_extern_names")
                .and_then(|a| a.as_array())
                .is_some_and(Vec::is_empty)
            {
                kept.extend_from_slice(raw_line);
                continue;
            }
            return None;
        }
        if msg_type != Some("diagnostic") {
            return None;
        }
        let level = v.get("level").and_then(|l| l.as_str())?;
        if level != "warning" {
            return None;
        }
        let code = v
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(|c| c.as_str());
        let spans = v.get("spans").and_then(|s| s.as_array());
        if code.is_none()
            && spans.is_some_and(Vec::is_empty)
            && let Some(msg) = v.get("message").and_then(|m| m.as_str())
            && msg.contains("warning")
            && msg.contains("emitted")
        {
            summary_warnings += 1;
            continue;
        }
        let code = code?;
        if !is_pruning_artifact_lint(code) {
            return None;
        }
        let spans = spans?;
        if spans.is_empty() {
            return None;
        }
        let touches_changed = spans.iter().any(|sp| {
            let Some(file_name) = sp.get("file_name").and_then(|f| f.as_str()) else {
                return true;
            };
            let p = Path::new(file_name);
            let abs = if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd_owned.join(p)
            };
            changed_canons.contains(&abs)
                || fs::canonicalize(&abs).is_ok_and(|c| changed_canons.contains(&c))
        });
        if touches_changed {
            return None;
        }
        suppressed_warnings += 1;
    }

    if summary_warnings > 0 && suppressed_warnings == 0 {
        return None;
    }
    Some(kept)
}

/// Returns `true` when a speculative pruned compile emitted any stderr line other than
/// the benign empty `unused_extern` JSON notification (`"unused_extern_names":[]`).
fn spec_stderr_has_output(stderr: &[u8]) -> bool {
    for raw_line in stderr.split(|&b| b == b'\n') {
        let line = raw_line.trim_ascii();
        if line.is_empty() {
            continue;
        }
        let is_empty_unused_extern = line.starts_with(b"{")
            && serde_json::from_slice::<serde_json::Value>(line)
                .ok()
                .is_some_and(|v| {
                    v.get("$message_type").and_then(|t| t.as_str()) == Some("unused_extern")
                        && v.get("unused_extern_names")
                            .and_then(|a| a.as_array())
                            .is_some_and(Vec::is_empty)
                });
        if !is_empty_unused_extern {
            return true;
        }
    }
    false
}

/// Removes any delta output files written by a discarded speculative pruned compile
/// before retrying unpruned, so no stale speculative delta can survive on disk.
fn clear_speculative_delta_outputs(req: &DaemonRequest, delta_dir: Option<&Path>) {
    if let Some(artifact) = &req.delta_rlib {
        let _ = invalidate_delta_abi_sidecar(&driver_sidecar_path(
            artifact,
            DRIVER_DELTA_OBJ_SUFFIX,
        ));
        let _ = invalidate_delta_abi_sidecar(&driver_sidecar_path(
            artifact,
            DRIVER_DELTA_ROOTS_SUFFIX,
        ));
    }
    if let Some(dir) = delta_dir {
        let _ = invalidate_delta_abi_sidecar(&dir.join(DELTA_OBJECT_FILENAME));
    }
    if let Some(out_obj) = &req.hotpatch_out {
        let _ = invalidate_delta_abi_sidecar(out_obj);
    }
}

/// Returns `true` when a speculative delta fallback reason is structural or
/// baseline-level and therefore cannot turn into a delta hit on an unpruned retry.
///
/// For driver-orchestrated delta requests (`delta_rlib.is_some() && !changed_files.is_empty()`),
/// the caller discards any non-`delta_hit` response and falls back to Cargo incremental
/// compilation, so retrying an unpruned full compile inside `whizzlerd-v2` would compile
/// the crate twice back-to-back.
fn delta_fallback_never_hits_unpruned(reason: Option<&DeltaFallbackReason>) -> bool {
    matches!(
        reason,
        Some(
            DeltaFallbackReason::SignatureChanged(_)
                | DeltaFallbackReason::LayoutChanged(_)
                | DeltaFallbackReason::NoDirtyFunctions
                | DeltaFallbackReason::BaselineUnavailable(_)
                | DeltaFallbackReason::BaseBinaryMissing
                | DeltaFallbackReason::BaseBinaryUnreadable(_)
        )
    )
}

/// Maximum number of parsed [`DeltaAbiFingerprint`] sidecars retained in RAM.
const DELTA_ABI_CACHE_CAP: usize = 64;
/// Minimum age required for a sidecar's mtime before trusting or inserting a cached parse,
/// preventing stale reads across same-tick overwrites.
const DELTA_ABI_MTIME_QUIESCENCE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AbiFileFingerprint {
    len: u64,
    mtime_ns: i128,
    ctime_ns: i128,
    dev: u64,
    ino: u64,
}

impl AbiFileFingerprint {
    fn capture_with_quiescence(path: &Path, now: SystemTime) -> Option<(Self, bool)> {
        let meta = fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let modified = meta.modified().ok();
        let quiesced = modified
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age >= DELTA_ABI_MTIME_QUIESCENCE);
        #[cfg(unix)]
        let (mtime_ns, ctime_ns, dev, ino) = {
            use std::os::unix::fs::MetadataExt;
            (
                i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
                meta.dev(),
                meta.ino(),
            )
        };
        #[cfg(not(unix))]
        let (mtime_ns, ctime_ns, dev, ino) = {
            let Some(m) = modified else {
                return None;
            };
            let Ok(d) = m.duration_since(std::time::UNIX_EPOCH) else {
                return None;
            };
            (d.as_nanos() as i128, 0i128, 0u64, 0u64)
        };
        Some((
            Self {
                len: meta.len(),
                mtime_ns,
                ctime_ns,
                dev,
                ino,
            },
            quiesced,
        ))
    }
}

struct DeltaAbiCacheEntry {
    fingerprint: AbiFileFingerprint,
    value: Arc<DeltaAbiFingerprint>,
    last_used: u64,
}

struct DeltaAbiCache {
    cap: usize,
    next_ticket: u64,
    entries: HashMap<PathBuf, DeltaAbiCacheEntry>,
}

impl DeltaAbiCache {
    fn with_capacity(cap: usize) -> Self {
        Self {
            cap,
            next_ticket: 0,
            entries: HashMap::new(),
        }
    }

    fn alloc_ticket(&mut self) -> u64 {
        self.next_ticket = self.next_ticket.wrapping_add(1);
        self.next_ticket
    }

    fn get(&mut self, path: &Path, expected: AbiFileFingerprint) -> Option<Arc<DeltaAbiFingerprint>> {
        let matched = self
            .entries
            .get(path)
            .is_some_and(|e| e.fingerprint == expected);
        if !matched {
            return None;
        }
        let ticket = self.alloc_ticket();
        let entry = self.entries.get_mut(path)?;
        entry.last_used = ticket;
        Some(Arc::clone(&entry.value))
    }

    fn insert(&mut self, path: PathBuf, fingerprint: AbiFileFingerprint, value: Arc<DeltaAbiFingerprint>) {
        if self.cap == 0 {
            return;
        }
        if self.entries.len() >= self.cap
            && !self.entries.contains_key(&path)
            && let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest);
        }
        let ticket = self.alloc_ticket();
        self.entries.insert(
            path,
            DeltaAbiCacheEntry {
                fingerprint,
                value,
                last_used: ticket,
            },
        );
    }

    fn remove(&mut self, path: &Path) {
        self.entries.remove(path);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.next_ticket = 0;
    }
}

static DELTA_ABI_CACHE: OnceLock<Mutex<DeltaAbiCache>> = OnceLock::new();

fn shared_delta_abi_cache() -> &'static Mutex<DeltaAbiCache> {
    DELTA_ABI_CACHE.get_or_init(|| Mutex::new(DeltaAbiCache::with_capacity(DELTA_ABI_CACHE_CAP)))
}

fn clear_delta_abi_cache() {
    shared_delta_abi_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

fn load_delta_abi_cached_with_now(
    cache: &Mutex<DeltaAbiCache>,
    path: &Path,
    now: SystemTime,
) -> Result<Arc<DeltaAbiFingerprint>, String> {
    let canonical = match fs::canonicalize(path) {
        Ok(c) => c,
        Err(_) => {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
                && let Ok(canon_parent) = fs::canonicalize(parent)
            {
                guard.remove(&canon_parent.join(name));
            }
            guard.remove(path);
            drop(guard);
            return DeltaAbiFingerprint::load_from_path(path).map(Arc::new);
        }
    };
    let Some((pre_fp, pre_quiesced)) = AbiFileFingerprint::capture_with_quiescence(&canonical, now)
    else {
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&canonical);
        return Err(format!(
            "baseline sidecar `{}` is missing or unreadable",
            path.display()
        ));
    };
    if pre_quiesced
        && let Some(hit) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&canonical, pre_fp)
    {
        return Ok(hit);
    }

    let parsed = Arc::new(DeltaAbiFingerprint::load_from_path(&canonical)?);
    let post = AbiFileFingerprint::capture_with_quiescence(&canonical, now);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((post_fp, post_quiesced)) = post
        && pre_fp == post_fp
        && post_quiesced
    {
        guard.insert(canonical, post_fp, Arc::clone(&parsed));
    } else {
        guard.remove(&canonical);
    }
    Ok(parsed)
}

fn load_delta_abi_cached(path: &Path) -> Result<Arc<DeltaAbiFingerprint>, String> {
    load_delta_abi_cached_with_now(shared_delta_abi_cache(), path, SystemTime::now())
}

/// Resolves the baseline ABI sidecar path for a request that actively asks for a delta.
fn locate_baseline_sidecar(req: &DaemonRequest, delta_dir: Option<&Path>) -> Option<PathBuf> {
    if req.changed_files.is_empty() {
        return None;
    }
    if let (Some(base), Some(out_obj)) = (&req.hotpatch_base, &req.hotpatch_out) {
        return Some(resolve_hotpatch_sidecar_path(base, out_obj));
    }
    if let Some(dir) = delta_dir {
        return Some(delta_abi_sidecar_path(dir));
    }
    if let Some(artifact) = &req.delta_rlib
        && req.hotpatch_out.is_none()
        && req.hotpatch_base.is_none()
    {
        return Some(driver_sidecar_path(artifact, DRIVER_ABI_SUFFIX));
    }
    None
}

struct DaemonCallbacks<'a> {
    prewarm: bool,
    prune_untouched: bool,
    speculative_pruning: bool,
    preloaded_baseline: Option<&'a DeltaAbiFingerprint>,
    skip_prune_files: &'a HashSet<PathBuf>,
    pruned_paths: Option<PrunedPathsSink>,
    read_digests: ReadDigestsSink,
    changed_files: Vec<PathBuf>,
    delta_dir: Option<PathBuf>,
    delta_rlib: Option<PathBuf>,
    hotpatch_base: Option<PathBuf>,
    hotpatch_out: Option<PathBuf>,
    delta_hit: bool,
    /// Pending `(working_dir, finalized_dir)` Cargo incremental session to finalize once
    /// `compiler_entrypoint` finishes `tcx.finish()` after a `delta_hit` stops before codegen.
    pending_incr_finalize: Option<(PathBuf, PathBuf)>,
    /// Why the attempted delta fell back (reported as `delta_fallback`).
    delta_fallback: Option<DeltaFallbackReason>,
    delta_error: Option<String>,
    /// Baselines captured inside `WzCodegenBackend::codegen_crate` after `.rmeta` emission
    /// and CGU dispatch so baseline fingerprinting never blocks Cargo pipelining.
    captured_baselines: Arc<Mutex<CapturedBaselines>>,
}

#[derive(Default)]
struct CapturedBaselines {
    pending_abi_baseline: Option<PendingBaseline>,
    pending_driver_baseline: Option<PendingDriverBaseline>,
}

struct PendingBaseline {
    dir: PathBuf,
    fingerprint: DeltaAbiFingerprint,
    json_suffix: Vec<u8>,
    /// Every linked output of this compile; all must exist when the baseline is saved.
    outputs: Vec<PathBuf>,
}

impl PendingBaseline {
    /// Binds the baseline to its artifacts and saves it; on any failure the sidecar in
    /// `dir` is (again) invalidated so no stale baseline can remain.
    fn persist(mut self) -> Result<(), String> {
        // Bind ONLY what this compile itself wrote (its linked outputs). A request's
        // `hotpatch_base` is deliberately NOT bound, even if it exists: this compile did
        // not build it, so the baseline cannot vouch for its layout (e.g. the binary
        // relink after a library recompile was skipped or failed). Consequence: a delta
        // only passes the baseline check against a base this compile produced, i.e. a
        // bin crate's own output. A library whose final binary is linked by a separate
        // step always falls back (`BaselineUnavailable`) until the driver can supply
        // link provenance (which compiles' outputs a base binary was linked from).
        self.fingerprint
            .bind_artifacts(&self.outputs)
            .and_then(|()| {
                self.fingerprint
                    .save_to_dir_with_suffix(&self.dir, &self.json_suffix)
                    .map(drop)
            })
            .map_err(|e| match invalidate_delta_abi_baseline(&self.dir) {
                Ok(()) => e,
                Err(stale) => format!("{e}; additionally {stale}"),
            })
    }
}

/// Every file the link step of this compile writes (one per crate type).
fn crate_link_outputs(tcx: TyCtxt<'_>) -> Vec<PathBuf> {
    let outputs = tcx.output_filenames(());
    if !outputs.outputs.contains_key(&OutputType::Exe) {
        return Vec::new();
    }
    let crate_name = tcx.crate_name(LOCAL_CRATE);
    tcx.crate_types()
        .iter()
        .filter_map(
            |&ct| match out_filename(tcx.sess, ct, outputs, crate_name) {
                OutFileName::Real(p) => Some(p),
                OutFileName::Stdout => None,
            },
        )
        .collect()
}

impl DaemonCallbacks<'_> {
    fn stage_abi_baseline(&self) {
        let target_dir = self
            .delta_dir
            .clone()
            .or_else(|| {
                self.hotpatch_out
                    .as_ref()
                    .and_then(|p| p.parent().map(Path::to_path_buf))
            })
            .or_else(|| {
                self.hotpatch_base
                    .as_ref()
                    .and_then(|p| p.parent().map(Path::to_path_buf))
            });
        let slot = Arc::clone(&self.captured_baselines);
        if let Some(dir) = target_dir {
            set_post_codegen_tcx_hook(move |tcx: TyCtxt<'_>| {
                let fingerprint = compute_crate_abi_fingerprint(tcx);
                let json_suffix = fingerprint.to_json_suffix_bytes();
                let pending = PendingBaseline {
                    dir,
                    fingerprint,
                    json_suffix,
                    outputs: crate_link_outputs(tcx),
                };
                slot.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pending_abi_baseline = Some(pending);
            });
        } else if let Some(artifact) = self.delta_rlib.clone() {
            set_post_codegen_tcx_hook(move |tcx: TyCtxt<'_>| {
                let pending = PendingDriverBaseline::capture(tcx, artifact);
                slot.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pending_driver_baseline = Some(pending);
            });
        }
    }

    /// Every `.wz-delta-abi.json` a later delta for this request could verify against:
    /// the resident delta dir, plus both locations `compile_hotpatch_direct` resolves.
    /// (Baselines elsewhere, e.g. a delta dir named after another changed file, are
    /// retired by their artifact identity check instead.)
    fn superseded_baseline_sidecars(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .delta_dir
            .iter()
            .map(|d| delta_abi_sidecar_path(d))
            .chain(
                [&self.hotpatch_out, &self.hotpatch_base]
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.parent().map(delta_abi_sidecar_path)),
            )
            .collect();
        if let Some(artifact) = &self.delta_rlib
            && self.delta_dir.is_none()
            && self.hotpatch_out.is_none()
            && self.hotpatch_base.is_none()
        {
            paths.push(driver_sidecar_path(artifact, DRIVER_ABI_SUFFIX));
            paths.push(driver_sidecar_path(artifact, DRIVER_INPUTS_SUFFIX));
            paths.push(driver_sidecar_path(artifact, DRIVER_DELTA_OBJ_SUFFIX));
            paths.push(driver_sidecar_path(artifact, DRIVER_DELTA_ROOTS_SUFFIX));
        }
        paths.sort();
        paths.dedup();
        paths
    }

    /// Attempts the delta path this request asks for. `Ok` is a verified hit;
    /// `Err(None)` means the request asks for no delta (no changed files, or neither a
    /// delta dir nor both hot-patch paths); `Err(Some(reason))` is a fail-closed miss.
    fn attempt_delta<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Result<(), Option<DeltaFallbackReason>> {
        let pruned_snapshot = self
            .pruned_paths
            .as_ref()
            .map(|sink| sink.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let read_digests_snapshot = self
            .read_digests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let fast_ctx = DeltaFastContext {
            preloaded_baseline: self.preloaded_baseline,
            pruned_files: pruned_snapshot.as_ref(),
            read_digests: (!read_digests_snapshot.is_empty()).then_some(&read_digests_snapshot),
        };
        // Direct hot-patch mode when both base binary and output object path are supplied.
        if !self.changed_files.is_empty()
            && let (Some(base), Some(out_obj)) = (&self.hotpatch_base, &self.hotpatch_out)
        {
            return compile_hotpatch_direct_with_context(
                tcx,
                base,
                &self.changed_files,
                out_obj,
                fast_ctx,
            )
            .map(drop)
            .map_err(Some);
        }
        // Resident delta object mode.
        if !self.changed_files.is_empty()
            && let Some(delta_dir) = &self.delta_dir
        {
            return try_compile_delta_with_context(
                tcx,
                delta_dir,
                &self.changed_files,
                self.hotpatch_base.as_deref(),
                fast_ctx,
            )
            .map(drop)
            .map_err(Some);
        }
        // Driver-orchestrated `delta_rlib` mode (`hotedit` with explicit `changed_files`,
        // or warm Cargo incremental rlib rebuild with an existing `.whizzler-abi` sidecar).
        if let Some(artifact) = &self.delta_rlib
            && self.delta_dir.is_none()
            && self.hotpatch_out.is_none()
            && self.hotpatch_base.is_none()
        {
            let warm_rlib = self.changed_files.is_empty()
                && artifact.extension().is_some_and(|e| e == "rlib")
                && driver_sidecar_path(artifact, DRIVER_ABI_SUFFIX).is_file();
            if !self.changed_files.is_empty() || warm_rlib {
                return compile_driver_rlib_delta_with_context(
                    tcx,
                    artifact,
                    &self.changed_files,
                    fast_ctx,
                )
                .map(drop)
                .map_err(Some);
            }
        }
        Err(None)
    }

    /// The ONLY way `after_analysis` lets a full compile proceed. Invalidates each
    /// baseline sidecar BEFORE codegen starts rewriting the artifacts those baselines
    /// describe, then stages the new baseline (bound to this compile's outputs when it
    /// is saved). A crash, a failed codegen, or a failed save then leaves NO baseline
    /// rather than a stale one. If a stale sidecar cannot be removed, the full compile
    /// is refused (fail closed, explicit `error`, non-zero `exit_code`) so the on-disk
    /// artifacts keep matching the baseline that survives.
    fn begin_full_compile<'tcx>(&mut self, tcx: TyCtxt<'tcx>) -> Compilation {
        // Analysis errors: rustc stops before codegen, so no artifact changes.
        if tcx.dcx().has_errors().is_some() {
            return Compilation::Continue;
        }
        let failures: Vec<String> = self
            .superseded_baseline_sidecars()
            .iter()
            .filter_map(|p| invalidate_delta_abi_sidecar(p).err())
            .collect();
        if !failures.is_empty() {
            self.delta_error = Some(format!(
                "{}; refusing the full compile so the existing artifacts keep matching \
                 that baseline (fix the directory permissions and retry)",
                failures.join("; ")
            ));
            clear_post_codegen_tcx_hook();
            return Compilation::Stop;
        }
        self.stage_abi_baseline();
        Compilation::Continue
    }
}

impl Callbacks for DaemonCallbacks<'_> {
    fn config(&mut self, config: &mut interface::Config) {
        config.make_codegen_backend = Some(Box::new(|_sess| Box::new(WzCodegenBackend::new())));
        if self.prewarm || self.speculative_pruning {
            // Prewarm and speculative pruned delta runs never emit artifacts or `DepInfo`
            // (which rustc writes before `after_analysis` returns `Compilation::Stop`).
            config.opts.output_types = OutputTypes::new(&[]);
        }
        if self.prewarm || self.speculative_pruning {
            // Never write pruned query-cache/dep-graph state into `-C incremental=...`.
            config.opts.incremental = None;
        } else if config.opts.incremental.is_some() && config.opts.cg.codegen_units.is_none() {
            // Without an explicit `-C codegen-units`, rustc jumps from 16 to 256 CGUs
            // whenever `-C incremental` is active, inflating cold object emission, archive
            // writing, and `ld` input counts while keeping identical 16-CGU layout across
            // cold and warm incremental sessions.
            config.opts.cg.codegen_units = Some(16);
        }
        if !self.prewarm {
            if self.speculative_pruning
                && let Some(sink) = &self.pruned_paths
            {
                config.file_loader = Some(make_speculative_pruning_file_loader_with_digests(
                    &self.changed_files,
                    self.skip_prune_files,
                    Arc::clone(sink),
                    Arc::clone(&self.read_digests),
                ));
            } else if self.prune_untouched || !self.changed_files.is_empty() {
                // Attach `PruningFileLoader` lazily: only when `prune_untouched` or
                // `changed_files` is requested (hot-edit / delta workloads or unpruned
                // retries). Normal cold builds send neither, saving up to 32 MiB of
                // `SourceVault` RAM and `canonicalize`/`to_owned` overhead per worker
                // while keeping every artifact, metadata, and ABI baseline byte-identical.
                config.file_loader = Some(make_pruning_file_loader_with_digests(
                    &self.changed_files,
                    Arc::clone(&self.read_digests),
                ));
            }
        }
    }

    fn after_analysis<'tcx>(
        &mut self,
        _compiler: &interface::Compiler,
        tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        if self.prewarm {
            // Prewarm only warms frontend/analysis state: never touch baselines or run codegen.
            return Compilation::Stop;
        }
        if tcx.dcx().has_errors().is_some() {
            // Delayed lint errors (e.g. `-D warnings`) still reach `after_analysis`. Never
            // emit a delta object or report `delta_hit: true` for a failing compile.
            return Compilation::Stop;
        }
        match self.attempt_delta(tcx) {
            Ok(()) => {
                self.delta_hit = true;
                if !self.speculative_pruning
                    && tcx.sess.opts.incremental.is_some()
                    && tcx.sess.dcx().has_errors_or_delayed_bugs().is_none()
                    && let Some(incr_sess) = tcx.incr_comp_session
                {
                    let working_dir = incr_sess.new_session_directory.to_path_buf();
                    if let Some(name) = working_dir.file_name().and_then(|n| n.to_str())
                        && let Some(prefix) = name.strip_suffix("working")
                        && prefix.ends_with('-')
                        && let Some(parent) = working_dir.parent()
                    {
                        let stable_id = tcx.stable_crate_id(LOCAL_CRATE);
                        let finalized_dir = parent.join(format!(
                            "{prefix}{}",
                            stable_id.as_u64().to_base_fixed_len(CASE_INSENSITIVE)
                        ));
                        self.pending_incr_finalize = Some((working_dir, finalized_dir));
                    }
                }
                Compilation::Stop
            }
            Err(reason) => {
                if self.speculative_pruning {
                    // Fail closed: never allow a pruned invocation to continue into codegen
                    // or invalidate baselines. `execute_compile_request` will immediately
                    // retry unpruned with verbatim sources.
                    self.delta_fallback = reason;
                    return Compilation::Stop;
                }
                // Fail closed: every miss and every non-delta request takes the same
                // full-compile gate; no path may continue around it.
                if let Some(ref why) = reason
                    && wz_runtime::conductor::env_registry::flag_is_on(
                        std::env::var_os("WHIZZLER_DELTA_TRACE").as_deref(),
                    )
                {
                    eprintln!("[whizzler-delta] {why:?}");
                }
                self.delta_fallback = reason;
                self.begin_full_compile(tcx)
            }
        }
    }
}

/// Read buffer size for live stdio frame streaming (64 KiB, well below `MAX_FRAME_BYTES`).
#[cfg(any(unix, windows))]
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Shared socket writer + sticky failure flag for live-streaming `b'O'`/`b'E'` frames
/// while a compile is running, and the terminal `b'R'` frame once both capture threads
/// have been joined.
#[derive(Clone)]
struct LiveFrameSink {
    writer: Arc<Mutex<dyn Write + Send>>,
    broken: Arc<AtomicBool>,
}

impl LiveFrameSink {
    fn new<W: Write + Send + 'static>(writer: W) -> Self {
        Self {
            writer: Arc::new(Mutex::new(writer)),
            broken: Arc::new(AtomicBool::new(false)),
        }
    }

    fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Acquire)
    }

    /// Writes and flushes one complete big-endian frame atomically under the writer mutex.
    /// Returns `false` if the client socket is already broken or this write failed.
    fn emit_frame(&self, tag: u8, payload: &[u8]) -> bool {
        if self.is_broken() {
            return false;
        }
        let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check under the lock in case the sibling stream failed while we waited.
        if self.is_broken() {
            return false;
        }
        if write_be_frame(&mut *w, tag, payload).is_err() {
            self.broken.store(true, Ordering::Release);
            return false;
        }
        true
    }
}

/// Drains a capture pipe to EOF while bounding retained bytes to `max_bytes`.
/// Always drains to EOF even after the cap is reached so the writer (`rustc`)
/// can never deadlock on a full OS pipe buffer.
#[cfg(any(unix, windows))]
fn read_pipe_bounded(mut file: fs::File, max_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(buf.len());
                if remaining > 0 {
                    buf.extend_from_slice(&chunk[..n.min(remaining)]);
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    buf
}

/// Streams a capture pipe live as big-endian `tag` (`b'O'` or `b'E'`) frames to `sink`,
/// flushing each chunk immediately so Cargo observes metadata artifact lines as soon as
/// rustc emits them.
///
/// Always drains the pipe to EOF — even after `max_bytes` is reached or the client closes
/// the socket (`BrokenPipe` / write error) — so `rustc` never deadlocks on a full pipe or
/// receives `SIGPIPE` mid-compile.
#[cfg(any(unix, windows))]
fn stream_pipe_bounded(mut file: fs::File, tag: u8, sink: LiveFrameSink, max_bytes: usize) {
    let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
    let mut emitted = 0usize;
    let mut sending = true;
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if sending {
                    let remaining = max_bytes.saturating_sub(emitted);
                    if remaining == 0 {
                        sending = false;
                    } else {
                        let to_send = n.min(remaining);
                        if sink.emit_frame(tag, &chunk[..to_send]) {
                            emitted += to_send;
                        } else {
                            sending = false;
                        }
                    }
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Creates an immediately-unlinked temporary file for buffered Unix stdio capture,
/// avoiding spawning two reader threads and preventing pipe deadlocks on large output.
/// Falls back to `/tmp` if `TMPDIR` (which may come from `req.env`) is invalid or unwritable.
#[cfg(unix)]
fn create_unlinked_temp_file() -> io::Result<fs::File> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;

    let try_dir = |dir: &Path| -> io::Result<fs::File> {
        let path = dir.join("wz-cap-XXXXXX");
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut template = c_path.into_bytes_with_nul();
        // SAFETY: `template` is a mutable NUL-terminated buffer ending in `XXXXXX`.
        let raw = unsafe { libc::mkstemp(template.as_mut_ptr().cast::<libc::c_char>()) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // Unlink immediately so the OS reclaims the inode on close even across crashes.
        // SAFETY: `template` holds the NUL-terminated path created by `mkstemp`.
        unsafe {
            libc::unlink(template.as_ptr().cast::<libc::c_char>());
            let flags = libc::fcntl(raw, libc::F_GETFD);
            if flags >= 0 {
                let _ = libc::fcntl(raw, libc::F_SETFD, flags | libc::FD_CLOEXEC);
            }
        }
        // SAFETY: `raw` is a valid newly-owned descriptor returned by `mkstemp`.
        Ok(unsafe { fs::File::from_raw_fd(raw) })
    };

    let tmp_dir = std::env::temp_dir();
    match try_dir(&tmp_dir) {
        Ok(f) => Ok(f),
        Err(first_err) => {
            let fallback = Path::new("/tmp");
            if tmp_dir == fallback {
                Err(first_err)
            } else {
                try_dir(fallback)
            }
        }
    }
}

#[cfg(unix)]
fn read_temp_file_bounded(mut file: fs::File, max_bytes: usize) -> Vec<u8> {
    use std::io::Seek;

    let len = match file.metadata() {
        Ok(m) => usize::try_from(m.len()).unwrap_or(usize::MAX),
        Err(_) => return Vec::new(),
    };
    if len == 0 {
        return Vec::new();
    }
    if file.seek(io::SeekFrom::Start(0)).is_err() {
        return Vec::new();
    }
    let cap = len.min(max_bytes);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    let _ = (&mut file).take(cap as u64).read_to_end(&mut buf);
    buf
}

/// Captures process stdout and stderr during a single serialized in-process rustc invocation.
/// On Unix, buffered capture (`start`) redirects FDs 1 & 2 into unlinked temp files with zero
/// spawned threads, while live-streaming capture (`start_streaming`) uses pipes and bounded
/// reader threads. Panic-safe `Drop` always restores original FDs without leaking descriptors.
#[cfg(unix)]
struct CapturedStdio {
    saved_stdout: Option<std::os::fd::OwnedFd>,
    saved_stderr: Option<std::os::fd::OwnedFd>,
    out_reader: Option<std::thread::JoinHandle<Vec<u8>>>,
    err_reader: Option<std::thread::JoinHandle<Vec<u8>>>,
    out_file: Option<fs::File>,
    err_file: Option<fs::File>,
}

#[cfg(unix)]
impl CapturedStdio {
    fn dup_fd(fd: libc::c_int) -> io::Result<std::os::fd::OwnedFd> {
        use std::os::fd::FromRawFd;
        // SAFETY: `libc::dup` returns a newly allocated file descriptor or `-1` on error.
        let raw = unsafe { libc::dup(fd) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a valid newly-owned descriptor.
        Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(raw) })
    }

    fn create_pipe() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
        use std::os::fd::FromRawFd;
        let mut fds = [-1 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-element output array for `libc::pipe`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `pipe` succeeded and populated two distinct newly-owned descriptors.
        Ok(unsafe {
            (
                std::os::fd::OwnedFd::from_raw_fd(fds[0]),
                std::os::fd::OwnedFd::from_raw_fd(fds[1]),
            )
        })
    }

    fn start() -> io::Result<Self> {
        Self::start_inner(None)
    }

    fn start_streaming(sink: LiveFrameSink) -> io::Result<Self> {
        Self::start_inner(Some(sink))
    }

    fn start_inner(sink: Option<LiveFrameSink>) -> io::Result<Self> {
        use std::os::fd::AsRawFd;

        // Flush any buffered Rust and C stdio bytes BEFORE redirecting FDs 1 & 2.
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        // SAFETY: `fflush(NULL)` flushes all open C stdio output streams safely.
        unsafe {
            libc::fflush(std::ptr::null_mut());
        }

        // Wrap every descriptor in `OwnedFd`/`File` immediately so any error path closes
        // all previously opened descriptors automatically with zero FD leaks.
        let saved_stdout = Self::dup_fd(libc::STDOUT_FILENO)?;
        let saved_stderr = Self::dup_fd(libc::STDERR_FILENO)?;

        if sink.is_none()
            && let (Ok(out_file), Ok(err_file)) =
                (create_unlinked_temp_file(), create_unlinked_temp_file())
        {
            // SAFETY: `out_file` and `err_file` are valid open descriptors.
            if unsafe { libc::dup2(out_file.as_raw_fd(), libc::STDOUT_FILENO) } < 0 {
                return Err(io::Error::last_os_error());
            }
            if unsafe { libc::dup2(err_file.as_raw_fd(), libc::STDERR_FILENO) } < 0 {
                let err = io::Error::last_os_error();
                unsafe {
                    libc::dup2(saved_stdout.as_raw_fd(), libc::STDOUT_FILENO);
                }
                return Err(err);
            }
            return Ok(Self {
                saved_stdout: Some(saved_stdout),
                saved_stderr: Some(saved_stderr),
                out_reader: None,
                err_reader: None,
                out_file: Some(out_file),
                err_file: Some(err_file),
            });
        }

        let (out_read, out_write) = Self::create_pipe()?;
        let (err_read, err_write) = Self::create_pipe()?;

        // SAFETY: `out_write` and `err_write` are valid open pipe write-end FDs.
        if unsafe { libc::dup2(out_write.as_raw_fd(), libc::STDOUT_FILENO) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { libc::dup2(err_write.as_raw_fd(), libc::STDERR_FILENO) } < 0 {
            let err = io::Error::last_os_error();
            // Restore stdout immediately before returning error; OwnedFd drops close everything.
            unsafe {
                libc::dup2(saved_stdout.as_raw_fd(), libc::STDOUT_FILENO);
            }
            return Err(err);
        }

        // Close original pipe write ends so FDs 1 & 2 are the sole write references.
        drop(out_write);
        drop(err_write);

        // Construct the RAII guard BEFORE spawning threads so even a thread-spawn failure
        // restores FDs 1 & 2 and drains any already-spawned reader thread on Drop.
        let mut guard = Self {
            saved_stdout: Some(saved_stdout),
            saved_stderr: Some(saved_stderr),
            out_reader: None,
            err_reader: None,
            out_file: None,
            err_file: None,
        };

        let out_file = fs::File::from(out_read);
        let err_file = fs::File::from(err_read);
        let out_sink = sink.clone();

        let out_reader = std::thread::Builder::new()
            .name("wz-cap-stdout".to_string())
            .spawn(move || match out_sink {
                Some(s) => {
                    stream_pipe_bounded(out_file, b'O', s, MAX_FRAME_BYTES);
                    Vec::new()
                }
                None => read_pipe_bounded(out_file, MAX_FRAME_BYTES),
            })?;
        guard.out_reader = Some(out_reader);

        let err_reader = std::thread::Builder::new()
            .name("wz-cap-stderr".to_string())
            .spawn(move || match sink {
                Some(s) => {
                    stream_pipe_bounded(err_file, b'E', s, MAX_FRAME_BYTES);
                    Vec::new()
                }
                None => read_pipe_bounded(err_file, MAX_FRAME_BYTES),
            })?;
        guard.err_reader = Some(err_reader);

        Ok(guard)
    }

    fn restore_and_collect(&mut self, read_back: bool) -> (Vec<u8>, Vec<u8>) {
        use std::os::fd::AsRawFd;

        if self.saved_stdout.is_some() || self.saved_stderr.is_some() {
            let _ = io::stdout().flush();
            let _ = io::stderr().flush();
            // SAFETY: flush C stdio buffers before restoring FDs 1 & 2 so `_IOFBF`
            // regular-file buffered output never bleeds into the next request.
            unsafe {
                libc::fflush(std::ptr::null_mut());
            }
            if let Some(saved_out) = self.saved_stdout.take() {
                // SAFETY: `saved_out` is the valid duplicated original stdout FD.
                unsafe {
                    libc::dup2(saved_out.as_raw_fd(), libc::STDOUT_FILENO);
                }
                drop(saved_out);
            }
            if let Some(saved_err) = self.saved_stderr.take() {
                // SAFETY: `saved_err` is the valid duplicated original stderr FD.
                unsafe {
                    libc::dup2(saved_err.as_raw_fd(), libc::STDERR_FILENO);
                }
                drop(saved_err);
            }
        }

        let out = if let Some(h) = self.out_reader.take() {
            h.join().unwrap_or_default()
        } else if let Some(f) = self.out_file.take() {
            if read_back {
                read_temp_file_bounded(f, MAX_FRAME_BYTES)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let err = if let Some(h) = self.err_reader.take() {
            h.join().unwrap_or_default()
        } else if let Some(f) = self.err_file.take() {
            if read_back {
                read_temp_file_bounded(f, MAX_FRAME_BYTES)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        (out, err)
    }

    fn finish(mut self) -> (Vec<u8>, Vec<u8>) {
        self.restore_and_collect(true)
    }
}

#[cfg(unix)]
impl Drop for CapturedStdio {
    fn drop(&mut self) {
        let _ = self.restore_and_collect(false);
    }
}

#[cfg(windows)]
mod win32_stdio {
    use core::ffi::c_void;

    /// Win32 `(DWORD)-11` (`STD_OUTPUT_HANDLE`).
    pub const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5;
    /// Win32 `(DWORD)-12` (`STD_ERROR_HANDLE`).
    pub const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4;
    /// Suggested anonymous pipe buffer size (64 KiB) to minimize context switches.
    pub const PIPE_BUFFER_BYTES: u32 = 64 * 1024;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreatePipe(
            h_read_pipe: *mut *mut c_void,
            h_write_pipe: *mut *mut c_void,
            lp_pipe_attributes: *const c_void,
            n_size: u32,
        ) -> i32;
        pub fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        pub fn SetStdHandle(n_std_handle: u32, h_handle: *mut c_void) -> i32;
    }
}

/// Captures process stdout and stderr during a single serialized in-process rustc
/// invocation on Windows via non-inheritable anonymous pipes (`CreatePipe` +
/// `GetStdHandle` + `SetStdHandle`) and bounded reader threads, with panic-safe `Drop`
/// restoration so handles never leak and stdio is always restored even across panics.
#[cfg(windows)]
struct CapturedStdio {
    saved_stdout: Option<std::os::windows::io::RawHandle>,
    saved_stderr: Option<std::os::windows::io::RawHandle>,
    out_write: Option<std::os::windows::io::OwnedHandle>,
    err_write: Option<std::os::windows::io::OwnedHandle>,
    out_reader: Option<std::thread::JoinHandle<Vec<u8>>>,
    err_reader: Option<std::thread::JoinHandle<Vec<u8>>>,
}

#[cfg(windows)]
impl CapturedStdio {
    fn create_pipe() -> io::Result<(
        std::os::windows::io::OwnedHandle,
        std::os::windows::io::OwnedHandle,
    )> {
        use std::os::windows::io::FromRawHandle;

        let mut read_raw: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut write_raw: *mut core::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `read_raw` and `write_raw` are valid out-pointers; passing a null
        // `SECURITY_ATTRIBUTES` creates non-inheritable handles so child processes never
        // inherit the pipe read end.
        let ok = unsafe {
            win32_stdio::CreatePipe(
                &mut read_raw,
                &mut write_raw,
                std::ptr::null(),
                win32_stdio::PIPE_BUFFER_BYTES,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        let invalid = std::ptr::without_provenance_mut(usize::MAX);
        if read_raw.is_null()
            || read_raw == invalid
            || write_raw.is_null()
            || write_raw == invalid
        {
            return Err(io::Error::other(
                "CreatePipe succeeded but returned an invalid handle",
            ));
        }
        // SAFETY: `CreatePipe` succeeded and populated two distinct newly-owned handles.
        Ok(unsafe {
            (
                std::os::windows::io::OwnedHandle::from_raw_handle(read_raw),
                std::os::windows::io::OwnedHandle::from_raw_handle(write_raw),
            )
        })
    }

    fn start() -> io::Result<Self> {
        Self::start_inner(None)
    }

    fn start_streaming(sink: LiveFrameSink) -> io::Result<Self> {
        Self::start_inner(Some(sink))
    }

    fn start_inner(sink: Option<LiveFrameSink>) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;

        // Flush any buffered Rust stdio bytes BEFORE redirecting standard handles.
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();

        // SAFETY: `GetStdHandle` has no preconditions; null / `INVALID_HANDLE_VALUE` are
        // valid when detached or redirected to null and are preserved verbatim for restore.
        let saved_stdout = unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_OUTPUT_HANDLE) };
        let saved_stderr = unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_ERROR_HANDLE) };

        let (out_read, out_write) = Self::create_pipe()?;
        let (err_read, err_write) = Self::create_pipe()?;

        // SAFETY: `out_write` and `err_write` are valid open pipe write handles kept
        // alive in `Self` until `restore_and_collect` restores the original handles.
        if unsafe {
            win32_stdio::SetStdHandle(win32_stdio::STD_OUTPUT_HANDLE, out_write.as_raw_handle())
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        if unsafe {
            win32_stdio::SetStdHandle(win32_stdio::STD_ERROR_HANDLE, err_write.as_raw_handle())
        } == 0
        {
            let err = io::Error::last_os_error();
            // Restore stdout before `out_write` drops and closes its handle.
            unsafe {
                win32_stdio::SetStdHandle(win32_stdio::STD_OUTPUT_HANDLE, saved_stdout);
            }
            return Err(err);
        }

        // Construct the RAII guard BEFORE spawning threads so even a thread-spawn
        // failure restores standard handles, closes pipe write ends, and drains threads.
        let mut guard = Self {
            saved_stdout: Some(saved_stdout),
            saved_stderr: Some(saved_stderr),
            out_write: Some(out_write),
            err_write: Some(err_write),
            out_reader: None,
            err_reader: None,
        };

        let out_file = fs::File::from(out_read);
        let err_file = fs::File::from(err_read);

        let out_reader = match sink.clone() {
            Some(s) => std::thread::Builder::new()
                .name("wz-cap-stdout".to_string())
                .spawn(move || {
                    stream_pipe_bounded(out_file, b'O', s, MAX_FRAME_BYTES);
                    Vec::new()
                })?,
            None => std::thread::Builder::new()
                .name("wz-cap-stdout".to_string())
                .spawn(move || read_pipe_bounded(out_file, MAX_FRAME_BYTES))?,
        };
        guard.out_reader = Some(out_reader);

        let err_reader = match sink {
            Some(s) => std::thread::Builder::new()
                .name("wz-cap-stderr".to_string())
                .spawn(move || {
                    stream_pipe_bounded(err_file, b'E', s, MAX_FRAME_BYTES);
                    Vec::new()
                })?,
            None => std::thread::Builder::new()
                .name("wz-cap-stderr".to_string())
                .spawn(move || read_pipe_bounded(err_file, MAX_FRAME_BYTES))?,
        };
        guard.err_reader = Some(err_reader);

        Ok(guard)
    }

    fn restore_and_collect(&mut self) -> (Vec<u8>, Vec<u8>) {
        if self.saved_stdout.is_some() || self.saved_stderr.is_some() {
            let _ = io::stdout().flush();
            let _ = io::stderr().flush();
            if let Some(orig_out) = self.saved_stdout.take() {
                // SAFETY: restores the original process stdout handle captured in `start()`.
                unsafe {
                    win32_stdio::SetStdHandle(win32_stdio::STD_OUTPUT_HANDLE, orig_out);
                }
            }
            if let Some(orig_err) = self.saved_stderr.take() {
                // SAFETY: restores the original process stderr handle captured in `start()`.
                unsafe {
                    win32_stdio::SetStdHandle(win32_stdio::STD_ERROR_HANDLE, orig_err);
                }
            }
        }

        // Close pipe write ends AFTER restoring standard handles so the reader threads
        // see EOF immediately and no concurrent write touches a closed standard handle.
        drop(self.out_write.take());
        drop(self.err_write.take());

        let out = self
            .out_reader
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let err = self
            .err_reader
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        (out, err)
    }

    fn finish(mut self) -> (Vec<u8>, Vec<u8>) {
        self.restore_and_collect()
    }
}

#[cfg(windows)]
impl Drop for CapturedStdio {
    fn drop(&mut self) {
        let _ = self.restore_and_collect();
    }
}

/// Applies temporary request environment variables & working directory and restores
/// them on drop.
struct ScopedProcessEnv {
    prev_cwd: Option<PathBuf>,
    prev_env: Vec<(String, Option<String>)>,
}

impl ScopedProcessEnv {
    fn apply(cwd: Option<&Path>, env: &HashMap<String, String>) -> io::Result<Self> {
        let prev_cwd = if let Some(dir) = cwd {
            let old = std::env::current_dir().ok();
            std::env::set_current_dir(dir)?;
            old
        } else {
            None
        };
        let mut prev_env = Vec::with_capacity(env.len());
        for (k, v) in env {
            prev_env.push((k.clone(), std::env::var(k).ok()));
            // SAFETY: compile requests are serialized through `DaemonShared::compile_lock`;
            // concurrent handler threads only perform socket I/O and never read the environment.
            unsafe {
                std::env::set_var(k, v);
            }
        }
        Ok(Self { prev_cwd, prev_env })
    }
}

impl Drop for ScopedProcessEnv {
    fn drop(&mut self) {
        for (k, old) in self.prev_env.drain(..).rev() {
            // SAFETY: serialized under `DaemonShared::compile_lock`.
            unsafe {
                match old {
                    Some(v) => std::env::set_var(&k, v),
                    None => std::env::remove_var(&k),
                }
            }
        }
        if let Some(dir) = &self.prev_cwd {
            let _ = std::env::set_current_dir(dir);
        }
    }
}

fn execute_compile_request(
    req: DaemonRequest,
    stream_sink: Option<LiveFrameSink>,
) -> (Vec<u8>, Vec<u8>, serde_json::Value) {
    let start = Instant::now();
    reset_vault_stats();

    if req.reset_caches {
        reset_daemon_state();
        clear_delta_abi_cache();
    }
    if let Some(mb) = req.ram_cache_mb {
        enable_ram_body_cache(mb.saturating_mul(1024 * 1024));
    }

    // Normalize args using authoritative `wz_runtime::driver_contract` helpers
    // and honor `incremental_dir`, `strip_incremental`, and `prewarm` cleanly.
    let mut rustc_args = prepare_rustc_args(
        &req.args,
        req.incremental_dir.as_deref(),
        req.prune_untouched,
        req.strip_incremental,
        req.prewarm,
    );

    // Frontend parallelism (`-Zthreads=N`) is intentionally controlled solely by the
    // driver's CPU budget & `Lane::One`/`Lane::Many` berth routing (never overridden
    // inside resident workers, which would oversubscribe rustc's rayon pool against
    // Cargo's `-j` concurrency).

    let delta_dir = req.delta_base_dir.as_ref().map(|base| {
        let key = req
            .changed_files
            .first()
            .map(PathBuf::as_path)
            .or(req.cwd.as_deref())
            .unwrap_or_else(|| Path::new("."));
        hashed_delta_dir_for(base, key)
    });

    let _scoped_env = match ScopedProcessEnv::apply(req.cwd.as_deref(), &req.env) {
        Ok(s) => s,
        Err(e) => {
            let resp = serde_json::json!({
                "ok": false,
                "exit_code": 1,
                "compile_ms": start.elapsed().as_millis() as u64,
                "delta_hit": false,
                "error": format!("failed to apply request cwd/env: {e}"),
            });
            return (Vec::new(), Vec::new(), resp);
        }
    };

    if let Some(plugin_path) = extract_codegen_backend_path(&rustc_args) {
        set_canonical_backend_image(plugin_path);
    }
    if args_have_incremental(&rustc_args)
        && let Ok(backend_env) = WzBackendEnv::from_process_env()
    {
        scope_rustc_incremental_args(&mut rustc_args, &backend_env);
    }
    let mono_cache_enabled = std::env::var("WHIZZLER_ENABLE_MONO_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on);
    if !args_are_opt_level_zero(&rustc_args) || mono_cache_enabled {
        let cache_dir = std::env::var("WHIZZLER_CACHE_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        sync_content_cache_dir(cache_dir.as_deref());
    }

    let prune_off = wz_runtime::conductor::env_registry::flag_is_on(
        std::env::var_os("WHIZZLER_HOTEDIT_PRUNE_OFF").as_deref(),
    );
    let baseline_path = if req.changed_files.is_empty() && req.delta_rlib.is_none() {
        None
    } else {
        locate_baseline_sidecar(&req, delta_dir.as_deref())
    };
    let preloaded_baseline: Option<Arc<DeltaAbiFingerprint>> = baseline_path
        .as_deref()
        .and_then(|p| load_delta_abi_cached(p).ok());
    let crate_root_rs = extract_crate_root_rs(&rustc_args);
    let speculative_pruning = !req.prewarm
        && req.prune_untouched
        && !prune_off
        && !req.changed_files.is_empty()
        && preloaded_baseline.is_some()
        && crate_root_rs.is_some()
        && args_allow_speculative_pruning(&rustc_args);
    let mut skip_prune_files: HashSet<PathBuf> = if speculative_pruning
        && let Some(ref base) = preloaded_baseline
    {
        base.inline_callee_files.iter().map(PathBuf::from).collect()
    } else {
        HashSet::new()
    };
    if speculative_pruning
        && let Some(ref root_rs) = crate_root_rs
    {
        // Never inject file-wide `#![allow(...)]` into the crate root module.
        if let Ok(canon) = fs::canonicalize(root_rs) {
            skip_prune_files.insert(canon);
        }
        skip_prune_files.insert(root_rs.clone());
    }

    let preloaded_ref = preloaded_baseline.as_deref();
    let run_once = |speculative: bool, live_sink: Option<LiveFrameSink>| {
        let pruned_paths = speculative.then(|| Arc::new(Mutex::new(HashSet::new())));
        let read_digests: ReadDigestsSink = Arc::new(Mutex::new(HashMap::new()));
        let mut callbacks = DaemonCallbacks {
            prewarm: req.prewarm,
            prune_untouched: req.prune_untouched,
            speculative_pruning: speculative,
            preloaded_baseline: preloaded_ref,
            skip_prune_files: &skip_prune_files,
            pruned_paths,
            read_digests,
            changed_files: req.changed_files.clone(),
            delta_dir: delta_dir.clone(),
            delta_rlib: req.delta_rlib.clone(),
            hotpatch_base: req.hotpatch_base.clone(),
            hotpatch_out: req.hotpatch_out.clone(),
            delta_hit: false,
            pending_incr_finalize: None,
            delta_fallback: None,
            delta_error: None,
            captured_baselines: Arc::new(Mutex::new(CapturedBaselines::default())),
        };

        #[cfg(any(unix, windows))]
        let capture = match live_sink {
            Some(sink) => CapturedStdio::start_streaming(sink).ok(),
            None => CapturedStdio::start().ok(),
        };
        #[cfg(not(any(unix, windows)))]
        let _ = live_sink;

        let spec_args_owned = if speculative {
            strip_silent_unused_extern_force_warn(&rustc_args)
        } else {
            None
        };
        let run_args: &[String] = spec_args_owned.as_deref().unwrap_or(&rustc_args);

        let _post_codegen_guard = PostCodegenHookGuard::new();
        let exit_status = rustc_driver::catch_with_exit_code(|| {
            rustc_driver::compiler_entrypoint(run_args, &mut callbacks);
        });
        drop(_post_codegen_guard);
        let exit_code: i32 = if exit_status == std::process::ExitCode::SUCCESS {
            0
        } else {
            1
        };

        #[cfg(any(unix, windows))]
        let (stdout_bytes, stderr_bytes) =
            capture.map_or_else(|| (Vec::new(), Vec::new()), CapturedStdio::finish);
        #[cfg(not(any(unix, windows)))]
        let (stdout_bytes, stderr_bytes) = (Vec::new(), Vec::new());

        (stdout_bytes, stderr_bytes, exit_code, callbacks)
    };

    // Speculative pruned compiles buffer stdio rather than streaming live so that a
    // discarded speculative run never leaks spurious diagnostics onto a framed socket.
    let (mut stdout_bytes, mut stderr_bytes, mut exit_code, mut callbacks) = run_once(
        speculative_pruning,
        if speculative_pruning {
            None
        } else {
            stream_sink.clone()
        },
    );

    // Fail-closed retry: if speculative body pruning did not produce a verified delta hit
    // (signature/ABI change, inline dependent in a pruned file, or any compile error under
    // pruning), OR if pruning emitted any diagnostic/stderr output (JSON or human-format,
    // other than the benign empty `unused_extern` record), remove any speculative delta
    // outputs and re-run unpruned with verbatim sources.
    let spec_filtered_stderr = if speculative_pruning && exit_code == 0 && callbacks.delta_hit {
        filter_speculative_pruned_stderr(&stderr_bytes, req.cwd.as_deref(), &req.changed_files)
    } else {
        None
    };
    let spec_emitted_diag = speculative_pruning
        && if spec_filtered_stderr.is_some() {
            false
        } else {
            spec_stderr_has_output(&stderr_bytes)
        };
    if let Some(filtered) = spec_filtered_stderr {
        stderr_bytes = filtered;
    }
    if speculative_pruning && (!callbacks.delta_hit || spec_emitted_diag) {
        clear_speculative_delta_outputs(&req, delta_dir.as_deref());
        let trace = wz_runtime::conductor::env_registry::flag_is_on(
            std::env::var_os("WHIZZLER_DELTA_TRACE").as_deref(),
        );
        let spec_fallback = callbacks.delta_fallback.clone();
        let skip_unpruned_retry = req.delta_rlib.is_some()
            && !req.changed_files.is_empty()
            && !spec_emitted_diag
            && exit_code == 0
            && delta_fallback_never_hits_unpruned(callbacks.delta_fallback.as_ref());
        if skip_unpruned_retry {
            if let Some(ref sink) = stream_sink {
                if !stdout_bytes.is_empty() {
                    let _ = sink.emit_frame(b'O', &stdout_bytes);
                }
                if !stderr_bytes.is_empty() {
                    let _ = sink.emit_frame(b'E', &stderr_bytes);
                }
            }
            if trace {
                let line = format!(
                    "[whizzler-delta] skipping unpruned retry: fallback={spec_fallback:?}\n"
                );
                if let Some(ref sink) = stream_sink {
                    let _ = sink.emit_frame(b'E', line.as_bytes());
                } else {
                    stderr_bytes.extend_from_slice(line.as_bytes());
                }
            }
        } else {
            let spec_diag_snippet = if trace && spec_emitted_diag {
                let s = String::from_utf8_lossy(&stderr_bytes);
                let trimmed: String = s.chars().take(400).collect();
                format!(" diag_sample={trimmed:?}")
            } else {
                String::new()
            };
            reset_vault_stats();
            let retry = run_once(false, stream_sink.clone());
            stdout_bytes = retry.0;
            stderr_bytes = retry.1;
            if trace {
                let line = format!(
                    "[whizzler-delta] speculative pruned retry: exit_code={exit_code} diag={spec_emitted_diag} fallback={spec_fallback:?}{spec_diag_snippet}\n"
                );
                if let Some(ref sink) = stream_sink {
                    let _ = sink.emit_frame(b'E', line.as_bytes());
                } else {
                    stderr_bytes.extend_from_slice(line.as_bytes());
                }
            }
            exit_code = retry.2;
            callbacks = retry.3;
        }
    } else if speculative_pruning
        && let Some(ref sink) = stream_sink
    {
        if !stdout_bytes.is_empty() {
            let _ = sink.emit_frame(b'O', &stdout_bytes);
        }
        if !stderr_bytes.is_empty() {
            let _ = sink.emit_frame(b'E', &stderr_bytes);
        }
    }

    let ok = exit_code == 0 && callbacks.delta_error.is_none();
    if !ok && callbacks.delta_hit {
        clear_speculative_delta_outputs(&req, delta_dir.as_deref());
        callbacks.delta_hit = false;
    }
    if ok
        && callbacks.delta_hit
        && let Some((working_dir, finalized_dir)) = callbacks.pending_incr_finalize.take()
        && working_dir.join("dep-graph.bin").is_file()
        && working_dir.join("query-cache.bin").is_file()
        && fs::rename(&working_dir, &finalized_dir).is_ok()
    {
        let mut lock_name = working_dir.into_os_string();
        lock_name.push(".lock");
        let _ = fs::remove_file(PathBuf::from(lock_name));
    }
    // A refused or errored request never reports a zero exit code, even when rustc
    // itself stopped cleanly (e.g. a full compile refused before codegen).
    let exit_code = if ok || exit_code != 0 { exit_code } else { 1 };

    // Persist the baseline `.wz-delta-abi.json` sidecar ONLY after a clean full compile succeeds.
    // It is bound to the identity (size + BLAKE3) of the artifacts just produced, so it
    // retires itself as soon as any later build rewrites them. Any previous baseline was
    // already invalidated before codegen (`begin_full_compile`) and a failed bind/save
    // removes it again, so a failure leaves no baseline: the artifacts are still valid
    // and the next delta request falls back to a full compile.
    let (pending_abi_baseline, pending_driver_baseline) = {
        let mut guard = callbacks
            .captured_baselines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (
            guard.pending_abi_baseline.take(),
            guard.pending_driver_baseline.take(),
        )
    };
    let mut warning: Option<String> = None;
    if ok
        && !callbacks.delta_hit
        && let Some(pending) = pending_abi_baseline
        && let Err(e) = pending.persist()
    {
        let msg = format!(
            "delta ABI baseline not persisted: {e}; the next delta request \
             will fall back to a full compile"
        );
        eprintln!("whizzlerd-v2: warning: {msg}");
        warning = Some(msg);
    }
    if ok
        && !callbacks.delta_hit
        && let Some(pending) = pending_driver_baseline
        && let Err(e) = pending.persist()
    {
        let msg = format!(
            "driver delta baseline not persisted: {e}; the next fast edit \
             will fall back to a full compile"
        );
        eprintln!("whizzlerd-v2: warning: {msg}");
        warning = Some(msg);
    }

    let mut resp = serde_json::Map::new();
    resp.insert("ok".to_string(), serde_json::Value::Bool(ok));
    resp.insert("exit_code".to_string(), serde_json::Value::from(exit_code));
    resp.insert(
        "compile_ms".to_string(),
        serde_json::Value::from(start.elapsed().as_millis() as u64),
    );
    resp.insert(
        "delta_hit".to_string(),
        serde_json::Value::Bool(callbacks.delta_hit),
    );
    if let Some(reason) = &callbacks.delta_fallback {
        resp.insert(
            "delta_fallback".to_string(),
            serde_json::json!({ "kind": reason.kind(), "detail": format!("{reason:?}") }),
        );
    }
    if let Some(err) = callbacks.delta_error {
        resp.insert("error".to_string(), serde_json::Value::String(err));
    }
    if let Some(w) = warning {
        resp.insert("warning".to_string(), serde_json::Value::String(w));
    }
    (stdout_bytes, stderr_bytes, serde_json::Value::Object(resp))
}

fn extract_codegen_backend_path(args: &[String]) -> Option<PathBuf> {
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let candidate = if arg == "-Z" {
            it.next().and_then(|next| next.strip_prefix("codegen-backend="))
        } else {
            arg.strip_prefix("-Zcodegen-backend=")
        };
        if let Some(raw) = candidate
            && Path::new(raw).is_file()
        {
            return Some(PathBuf::from(raw));
        }
    }
    None
}

fn write_error_line<W: Write>(w: &mut W, reason: &str) {
    let clean: String = reason
        .chars()
        .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
        .collect();
    let _ = w.write_all(format!("ERROR {clean}\n").as_bytes());
    let _ = w.flush();
}

/// State shared by the accept loop and every per-connection handler thread.
struct DaemonShared {
    /// Per-instance secret every connection must present via `AUTH` before any other command.
    token: String,
    shutdown: AtomicBool,
    /// Serializes compile requests ONLY: they mutate process-global cwd/env/stdio FDs and
    /// rustc/session globals (`04-wz-mir.md` §7.1). Handshakes and `PING`s never take it.
    compile_lock: Mutex<()>,
    /// Last time any connection completed a command (drives `--idle-secs`).
    last_activity: Mutex<Instant>,
    /// Compile requests currently queued or executing; the daemon never idles out under one.
    compiles_in_flight: AtomicUsize,
    /// Compile requests admitted (from parse until their terminal frame is fully written
    /// and flushed). Shutdown drains this to zero so no client loses its result.
    responses_in_flight: AtomicUsize,
    /// Live client connections (bounded by `MAX_CONCURRENT_CLIENTS`).
    open_clients: AtomicUsize,
    /// True after a compile skipped `release_malloc_pages()` while safely below soft RSS.
    needs_idle_purge: AtomicBool,
    /// Accepted connections that have not yet authenticated, keyed by a monotonically
    /// increasing connection id (so the first entry is the oldest).
    pending_auth: Mutex<BTreeMap<u64, PendingAuth>>,
    next_conn_id: AtomicU64,
}

/// An accepted, not-yet-authenticated connection.
struct PendingAuth {
    accepted: Instant,
    close: ConnCloser,
}

impl DaemonShared {
    fn new(token: String) -> Self {
        Self {
            token,
            shutdown: AtomicBool::new(false),
            compile_lock: Mutex::new(()),
            last_activity: Mutex::new(Instant::now()),
            compiles_in_flight: AtomicUsize::new(0),
            responses_in_flight: AtomicUsize::new(0),
            open_clients: AtomicUsize::new(0),
            needs_idle_purge: AtomicBool::new(false),
            pending_auth: Mutex::new(BTreeMap::new()),
            next_conn_id: AtomicU64::new(0),
        }
    }

    fn pending(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, PendingAuth>> {
        self.pending_auth.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records a freshly accepted connection as unauthenticated; returns its id.
    fn register_pending(&self, close: ConnCloser) -> u64 {
        let id = self.next_conn_id.fetch_add(1, Ordering::SeqCst);
        self.pending().insert(
            id,
            PendingAuth {
                accepted: Instant::now(),
                close,
            },
        );
        id
    }

    /// Marks `id` authenticated. Returns `false` when the connection was already
    /// evicted or expired (its socket has been shut down and it must not proceed).
    fn complete_auth(&self, id: u64) -> bool {
        self.pending().remove(&id).is_some()
    }

    /// Drops the bookkeeping for `id` (connection finished) without shutting it down.
    fn forget_pending(&self, id: u64) {
        drop(self.pending().remove(&id));
    }

    /// Shuts down the oldest unauthenticated connection; `false` if there is none.
    fn evict_oldest_pending(&self) -> bool {
        let evicted = self.pending().pop_first();
        match evicted {
            Some((_, entry)) => {
                (entry.close)();
                true
            }
            None => false,
        }
    }

    /// Shuts down every unauthenticated connection older than `deadline`.
    fn expire_pending(&self, deadline: Duration) {
        let expired: Vec<PendingAuth> = {
            let mut map = self.pending();
            let ids: Vec<u64> = map
                .iter()
                .filter(|(_, e)| e.accepted.elapsed() >= deadline)
                .map(|(&id, _)| id)
                .collect();
            ids.into_iter().filter_map(|id| map.remove(&id)).collect()
        };
        for entry in expired {
            (entry.close)();
        }
    }

    fn touch(&self) {
        *self.last_activity.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }

    fn idle_for(&self) -> Duration {
        self.last_activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .elapsed()
    }

    fn should_idle_exit(&self, idle_timeout: Duration) -> bool {
        self.compiles_in_flight.load(Ordering::SeqCst) == 0 && self.idle_for() >= idle_timeout
    }
}

/// RAII counter guard (decrements on drop, including unwinding).
struct CountGuard<'a>(&'a AtomicUsize);

impl<'a> CountGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for CountGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn encode_terminal_r_payload(resp_json: &serde_json::Value) -> Vec<u8> {
    let r_bytes = resp_json.to_string().into_bytes();
    if r_bytes.len() > MAX_FRAME_BYTES {
        serde_json::json!({
            "ok": false,
            "exit_code": 1,
            "compile_ms": resp_json
                .get("compile_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            "delta_hit": false,
            "error": format!(
                "terminal R payload ({} bytes) exceeds 64 MiB frame limit",
                r_bytes.len()
            ),
        })
        .to_string()
        .into_bytes()
    } else {
        r_bytes
    }
}

/// Serves one client connection. Runs on its own thread so a silent client can never
/// block other clients; the socket carries `CLIENT_IO_TIMEOUT` read/write timeouts and,
/// until it authenticates, is registered in `DaemonShared::pending_auth` under
/// `conn_id` (the accept loop shuts it down once `AUTH_DEADLINE` has elapsed).
fn handle_client<S: Read + Write + Send + 'static>(stream: S, shared: &DaemonShared, conn_id: u64) {
    let mut reader = BufReader::new(stream);
    let mut authed = false;

    loop {
        let max_line = if authed {
            MAX_REQUEST_LINE_BYTES
        } else {
            MAX_PREAUTH_LINE_BYTES
        };
        let line = match read_line_bounded(&mut reader, max_line) {
            Ok(ReadLineStatus::Eof) => return,
            Ok(ReadLineStatus::TooLong) => {
                write_error_line(reader.get_mut(), "request line exceeds limit");
                return;
            }
            Ok(ReadLineStatus::Line(s)) => s,
            Err(ref e) if e.kind() == io::ErrorKind::InvalidData => {
                write_error_line(reader.get_mut(), "invalid UTF-8 request");
                return;
            }
            Err(_) => return,
        };

        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }

        // Handshake / Control verbs (`01-outer-crates.md` §4.3).
        if trimmed == "AUTH" {
            write_error_line(reader.get_mut(), "missing auth token");
            return;
        }
        if let Some(token) = trimmed.strip_prefix("AUTH ") {
            if token.is_empty() {
                write_error_line(reader.get_mut(), "missing auth token");
                return;
            }
            if shared.shutdown.load(Ordering::SeqCst) {
                write_error_line(reader.get_mut(), "daemon shutting down");
                return;
            }
            let valid = wz_runtime::hash::constant_time_eq(token.as_bytes(), shared.token.as_bytes());
            let w = reader.get_mut();
            if valid {
                if !authed && !shared.complete_auth(conn_id) {
                    // Evicted or past the AUTH deadline while this line was in flight.
                    write_error_line(w, "authentication deadline exceeded");
                    return;
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    write_error_line(w, "daemon shutting down");
                    return;
                }
                authed = true;
                shared.touch();
                let _ = w.write_all(b"READY\n");
                let _ = w.flush();
                continue;
            } else {
                write_error_line(w, "invalid auth token");
                return;
            }
        }

        if !authed {
            write_error_line(reader.get_mut(), "authentication required");
            return;
        }
        // Only authenticated commands count as activity for `--idle-secs`.
        shared.touch();

        if trimmed == "PING" {
            let w = reader.get_mut();
            let _ = w.write_all(b"READY\n");
            let _ = w.flush();
            continue;
        }

        if trimmed == "SHUTDOWN" {
            shared.shutdown.store(true, Ordering::SeqCst);
            let w = reader.get_mut();
            let _ = w.write_all(b"READY\n");
            let _ = w.flush();
            return;
        }

        // Non-JSON lines are malformed/unknown control commands -> newline text `ERROR <reason>\n`.
        if !trimmed.starts_with('{') {
            write_error_line(reader.get_mut(), "malformed control command");
            return;
        }

        // Compile request (single JSON object line). Invalid JSON / unsupported protocol_version
        // also responds with newline text `ERROR <reason>\n` and closes the connection.
        match DaemonRequest::from_json(trimmed) {
            Ok(req) => {
                // Registered BEFORE the shutdown check; the drain sets `shutdown` before it
                // waits on this counter, so every request is either refused here or
                // answered in full before the daemon exits. Held until return, i.e. until
                // every frame below has been written and flushed.
                let _responding = CountGuard::enter(&shared.responses_in_flight);
                if shared.shutdown.load(Ordering::SeqCst) {
                    write_error_line(reader.get_mut(), "daemon shutting down");
                    return;
                }
                // No further request lines are read after a compile request; unwrap the
                // underlying stream so framed requests can stream `b'O'`/`b'E'` live while
                // `compiler_entrypoint` executes.
                let mut stream = Some(reader.into_inner());
                let framed = req.framed;
                let mut live_sink: Option<LiveFrameSink> = None;

                let compiled = {
                    let _in_flight = CountGuard::enter(&shared.compiles_in_flight);
                    let _guard = shared
                        .compile_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    // Queued behind a compile while shutdown began: never start a new one.
                    if shared.shutdown.load(Ordering::SeqCst) {
                        None
                    } else {
                        let sink_arg = if framed {
                            let sink = LiveFrameSink::new(
                                stream.take().expect("stream present before compile"),
                            );
                            live_sink = Some(sink.clone());
                            Some(sink)
                        } else {
                            None
                        };
                        let req_soft_rss = req
                            .env
                            .get("WHIZZLER_WORKER_SOFT_RSS_MB")
                            .cloned()
                            .or_else(|| std::env::var("WHIZZLER_WORKER_SOFT_RSS_MB").ok());
                        let req_max_rss = req
                            .env
                            .get("WHIZZLER_WORKER_MAX_RSS_MB")
                            .cloned()
                            .or_else(|| std::env::var("WHIZZLER_WORKER_MAX_RSS_MB").ok());
                        let result = execute_compile_request(req, sink_arg);
                        let delta_hit = result
                            .2
                            .get("delta_hit")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        shared.touch();
                        // Two-tier RSS management while holding `compile_lock` (and while
                        // `_responding` is still held so `run_accept_loop` drains until
                        // `b'R'` is written and flushed below before exiting).
                        maybe_recycle_worker(
                            shared,
                            resolve_worker_soft_rss_bytes(req_soft_rss.as_deref()),
                            resolve_worker_max_rss_bytes(req_max_rss.as_deref()),
                            delta_hit,
                        );
                        Some(result)
                    }
                };
                let Some((stdout_bytes, stderr_bytes, resp_json)) = compiled else {
                    if let Some(mut s) = stream {
                        write_error_line(&mut s, "daemon shutting down");
                    }
                    return;
                };
                let r_bytes = encode_terminal_r_payload(&resp_json);
                if let Some(sink) = live_sink {
                    // Both `wz-cap-stdout` and `wz-cap-stderr` were joined inside
                    // `CapturedStdio::finish()` before `execute_compile_request` returned,
                    // so no `b'O'`/`b'E'` frame can interleave with or follow `b'R'`.
                    let _ = sink.emit_frame(b'R', &r_bytes);
                } else if let Some(mut w) = stream {
                    if !stdout_bytes.is_empty() {
                        let _ = write_be_frame(&mut w, b'O', &stdout_bytes);
                    }
                    if !stderr_bytes.is_empty() {
                        let _ = write_be_frame(&mut w, b'E', &stderr_bytes);
                    }
                    let _ = write_be_frame(&mut w, b'R', &r_bytes);
                }
                return;
            }
            Err(err) => {
                write_error_line(reader.get_mut(), &err);
                return;
            }
        }
    }
}

struct CliConfig {
    socket_path: PathBuf,
    auth_token: Option<String>,
    idle_timeout: Duration,
    parent_pid: Option<u32>,
}

fn parse_cli() -> Result<CliConfig, String> {
    parse_cli_from(std::env::args().skip(1))
}

fn parse_cli_from<I, S>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut args = args.into_iter();
    let mut socket_path: Option<PathBuf> = None;
    let mut auth_token: Option<String> = None;
    let mut idle_secs = DEFAULT_IDLE_TIMEOUT_SECS;
    let mut parent_pid: Option<u32> = None;

    while let Some(arg) = args.next() {
        match arg.as_ref() {
            "--socket" | "--sock" | "-s" => {
                let p = args
                    .next()
                    .ok_or_else(|| "--socket requires a path argument".to_string())?;
                socket_path = Some(PathBuf::from(p.as_ref()));
            }
            "--auth-token" => {
                let t = args
                    .next()
                    .ok_or_else(|| "--auth-token requires a hex token argument".to_string())?;
                auth_token = Some(t.as_ref().to_string());
            }
            "--idle-secs" => {
                let s = args
                    .next()
                    .ok_or_else(|| "--idle-secs requires an integer".to_string())?;
                let raw = s.as_ref();
                idle_secs = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --idle-secs `{raw}`: {e}"))?;
            }
            "--parent-pid" => {
                let s = args
                    .next()
                    .ok_or_else(|| "--parent-pid requires a PID".to_string())?;
                let raw = s.as_ref();
                let pid = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --parent-pid `{raw}`: {e}"))?;
                if pid == 0 {
                    return Err("invalid --parent-pid `0`: PID must be non-zero".to_string());
                }
                #[cfg(unix)]
                if libc::pid_t::try_from(pid).is_err() {
                    return Err(format!(
                        "invalid --parent-pid `{pid}`: PID exceeds maximum Unix pid_t ({})",
                        libc::pid_t::MAX
                    ));
                }
                parent_pid = Some(pid);
            }
            "--version" | "-V" => {
                println!("whizzlerd-v2 {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }

    let socket_path = socket_path
        .or_else(|| std::env::var_os("WHIZZLER_DAEMON_SOCKET").map(PathBuf::from))
        .ok_or_else(|| "missing --socket <path> (or WHIZZLER_DAEMON_SOCKET)".to_string())?;

    Ok(CliConfig {
        socket_path,
        auth_token,
        idle_timeout: Duration::from_secs(idle_secs),
        parent_pid,
    })
}

/// RAII guard for the `--parent-pid` watchdog thread.
///
/// Signals the watchdog loop to stop and joins the thread on drop so normal
/// daemon shutdown never leaks a background thread or OS process handle.
struct ParentWatchdogGuard {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for ParentWatchdogGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(windows)]
fn watch_parent_windows(pid: u32, shared: Arc<DaemonShared>, stop: Arc<AtomicBool>) {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const POLL_MS: u32 = 100;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut core::ffi::c_void;
        fn WaitForSingleObject(h_handle: *mut core::ffi::c_void, dw_milliseconds: u32) -> u32;
        fn GetLastError() -> u32;
    }

    let handle: OwnedHandle = loop {
        if stop.load(Ordering::SeqCst) || shared.shutdown.load(Ordering::SeqCst) {
            return;
        }
        // SAFETY: `OpenProcess` with `SYNCHRONIZE` and `bInheritHandle = 0` has no memory
        // preconditions and returns either null on failure or an owned process handle.
        let raw = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
        if !raw.is_null() {
            // SAFETY: `raw` is a valid newly-opened kernel handle returned by `OpenProcess`.
            break unsafe { OwnedHandle::from_raw_handle(raw) };
        }
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
        if unsafe { GetLastError() } != ERROR_ACCESS_DENIED {
            shared.shutdown.store(true, Ordering::SeqCst);
            return;
        }
        std::thread::sleep(Duration::from_millis(u64::from(POLL_MS)));
    };

    while !stop.load(Ordering::SeqCst) && !shared.shutdown.load(Ordering::SeqCst) {
        // SAFETY: `handle` is an open process handle with `SYNCHRONIZE` access.
        match unsafe { WaitForSingleObject(handle.as_raw_handle(), POLL_MS) } {
            WAIT_OBJECT_0 => {
                shared.shutdown.store(true, Ordering::SeqCst);
                break;
            }
            WAIT_TIMEOUT => continue,
            _ => break,
        }
    }
}

#[cfg(unix)]
fn unix_pid_gone(target_pid: libc::pid_t) -> bool {
    // SAFETY: `target_pid > 0` is enforced by callers; signal 0 probes process existence
    // without delivering a signal.
    let rc = unsafe { libc::kill(target_pid, 0) };
    rc == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(unix)]
fn watch_parent_unix(
    parent_pid: u32,
    initial_ppid: libc::pid_t,
    shared: Arc<DaemonShared>,
    stop: Arc<AtomicBool>,
) {
    let Ok(target_pid) = libc::pid_t::try_from(parent_pid) else {
        shared.shutdown.store(true, Ordering::SeqCst);
        return;
    };
    if target_pid <= 0 {
        shared.shutdown.store(true, Ordering::SeqCst);
        return;
    }
    while !stop.load(Ordering::SeqCst) && !shared.shutdown.load(Ordering::SeqCst) {
        // SAFETY: `libc::getppid` has no preconditions.
        let reparented = initial_ppid == target_pid && unsafe { libc::getppid() } != initial_ppid;
        if reparented || unix_pid_gone(target_pid) {
            shared.shutdown.store(true, Ordering::SeqCst);
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Spawns a watchdog thread monitoring `parent_pid`, if provided.
///
/// Triggers graceful shutdown via `shared.shutdown` (never touching global
/// `SHUTDOWN_SIGNALLED`) as soon as the watched process exits.
fn spawn_parent_watchdog(
    parent_pid: Option<u32>,
    shared: Arc<DaemonShared>,
) -> Option<ParentWatchdogGuard> {
    let pid = parent_pid?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    // SAFETY: `libc::getppid` has no preconditions.
    #[cfg(unix)]
    let initial_ppid = unsafe { libc::getppid() };

    #[cfg(any(unix, windows))]
    {
        let handle = std::thread::Builder::new()
            .name("wz-parent-watchdog".to_string())
            .spawn(move || {
                #[cfg(windows)]
                watch_parent_windows(pid, shared, stop_bg);
                #[cfg(unix)]
                watch_parent_unix(pid, initial_ppid, shared, stop_bg);
            })
            .ok()?;
        Some(ParentWatchdogGuard {
            stop,
            handle: Some(handle),
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pid, shared, stop, stop_bg);
        None
    }
}

/// RAII process `umask` guard ensuring restrictive permissions during Unix directory
/// creation and `UnixListener::bind`, always restoring the prior `umask` on drop.
#[cfg(unix)]
struct UmaskGuard {
    previous: libc::mode_t,
}

#[cfg(unix)]
impl UmaskGuard {
    fn set(mask: libc::mode_t) -> Self {
        // SAFETY: `libc::umask` is always safe and returns the previous process umask.
        let previous = unsafe { libc::umask(mask) };
        Self { previous }
    }
}

#[cfg(unix)]
impl Drop for UmaskGuard {
    fn drop(&mut self) {
        // SAFETY: restores the previous process umask.
        unsafe {
            libc::umask(self.previous);
        }
    }
}

/// Creates/tightens the Unix socket parent directory to `0700`, runs `before_bind`
/// inside it, and binds the Unix domain socket under `umask(0o077)` so there is zero
/// TOCTOU window where the socket or its directory is group/world-accessible.
#[cfg(unix)]
fn bind_secure_unix_socket(
    sock_path: &Path,
    before_bind: impl FnOnce() -> io::Result<()>,
) -> io::Result<std::os::unix::net::UnixListener> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::UnixListener;

    let _umask = UmaskGuard::set(0o077);

    if let Some(parent) = sock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let existed = parent.exists();
        if !existed {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(parent)?;
        }

        let meta = fs::symlink_metadata(parent)?;
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("socket parent `{}` is not a directory", parent.display()),
            ));
        }

        // SAFETY: `geteuid` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        let mode = meta.permissions().mode() & 0o7777;
        let is_sticky = (mode & 0o1000) != 0;

        if !existed || (meta.uid() == euid && !is_sticky) {
            if (mode & 0o777) != 0o700 {
                fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
            }
            let verified = fs::symlink_metadata(parent)?.permissions().mode() & 0o777;
            if verified != 0o700 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "socket parent `{}` mode is {:04o}, expected 0700",
                        parent.display(),
                        verified
                    ),
                ));
            }
        }
    }

    // Runs inside the secured directory, before the socket becomes connectable.
    before_bind()?;

    if fs::symlink_metadata(sock_path).is_ok() {
        let _ = fs::remove_file(sock_path);
    }

    let listener = {
        // Mask owner-execute as well during `bind(2)` so BSD/macOS creates the socket
        // atomically at 0600 rather than 0700 before `set_permissions`.
        let _bind_umask = UmaskGuard::set(0o177);
        UnixListener::bind(sock_path)?
    };
    fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600))?;
    let sock_mode = fs::symlink_metadata(sock_path)?.permissions().mode() & 0o777;
    if sock_mode != 0o600 {
        let _ = fs::remove_file(sock_path);
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "socket `{}` mode is {:04o}, expected 0600",
                sock_path.display(),
                sock_mode
            ),
        ));
    }

    Ok(listener)
}

/// Hands an accepted connection to its own handler thread (bounded by
/// `MAX_CONCURRENT_CLIENTS`). The caller has already applied socket I/O timeouts;
/// `close` shuts the connection down from another thread.
///
/// At capacity, the oldest unauthenticated connection is evicted to admit the new
/// one; only when every slot is held by an authenticated client is the new
/// connection refused.
fn spawn_client<S>(mut stream: S, close: ConnCloser, shared: &Arc<DaemonShared>)
where
    S: Read + Write + Send + 'static,
{
    let open = shared.open_clients.load(Ordering::SeqCst);
    if open >= MAX_CONCURRENT_CLIENTS
        && (open >= HARD_CLIENT_CEILING || !shared.evict_oldest_pending())
    {
        write_error_line(&mut stream, "too many concurrent connections");
        return;
    }
    let conn_id = shared.register_pending(close);
    let guard_shared = Arc::clone(shared);
    // Count the client before spawning so the limit check above stays accurate.
    shared.open_clients.fetch_add(1, Ordering::SeqCst);
    let spawned = std::thread::Builder::new()
        .name("wz-daemon-client".to_string())
        .spawn(move || {
            struct OpenClient(Arc<DaemonShared>, u64);
            impl Drop for OpenClient {
                fn drop(&mut self) {
                    self.0.forget_pending(self.1);
                    self.0.open_clients.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let open = OpenClient(guard_shared, conn_id);
            handle_client(stream, &open.0, conn_id);
        });
    if spawned.is_err() {
        shared.forget_pending(conn_id);
        shared.open_clients.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Accept loop shared by the Unix-socket and loopback-TCP transports.
///
/// Also expires unauthenticated connections past `AUTH_DEADLINE`. Exits on `SHUTDOWN`,
/// on SIGTERM/SIGINT (Unix) or console control events (Windows), or once no command has
/// been received for `idle_timeout` while no compile is queued or running; then drains
/// any in-flight compile and admitted responses before returning.
fn run_accept_loop<S>(
    shared: &Arc<DaemonShared>,
    idle_timeout: Duration,
    mut accept: impl FnMut() -> io::Result<(S, ConnCloser)>,
    mut wait_ready: impl FnMut(),
) where
    S: Read + Write + Send + 'static,
{
    while !shared.shutdown.load(Ordering::SeqCst) {
        if SHUTDOWN_SIGNALLED.load(Ordering::SeqCst) {
            // SIGTERM/SIGINT: same graceful path as `SHUTDOWN` (new compiles are refused,
            // a running compile finishes, then the caller removes socket + token file).
            shared.shutdown.store(true, Ordering::SeqCst);
            break;
        }
        // Enforce the total (not per-read) AUTH deadline, so a byte-trickling client
        // cannot hold a slot by keeping each individual read under the I/O timeout.
        shared.expire_pending(AUTH_DEADLINE);
        match accept() {
            Ok((stream, close)) => spawn_client(stream, close, shared),
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                if shared.should_idle_exit(idle_timeout) {
                    break;
                }
                let idle_purge_delay = host_idle_malloc_purge_delay();
                if shared.compiles_in_flight.load(Ordering::SeqCst) == 0
                    && shared.idle_for() >= idle_purge_delay
                    && shared.needs_idle_purge.load(Ordering::Acquire)
                    && let Ok(_guard) = shared.compile_lock.try_lock()
                    && shared.compiles_in_flight.load(Ordering::SeqCst) == 0
                    && shared.idle_for() >= idle_purge_delay
                    && shared.needs_idle_purge.swap(false, Ordering::AcqRel)
                {
                    release_malloc_pages();
                }
                wait_ready();
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    // Drain (every exit path: `SHUTDOWN`, signal, idle). No new compile may start from
    // here on; wait for a compile that is executing to finish, then (bounded) for every
    // admitted request's response to be fully written, so returning (and removing the
    // socket) can never cut a client off mid-result.
    shared.shutdown.store(true, Ordering::SeqCst);
    drop(
        shared
            .compile_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    publish_mono_cache_force();
    let deadline = Instant::now() + RESPONSE_DRAIN_TIMEOUT;
    while shared.responses_in_flight.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    if shared.needs_idle_purge.swap(false, Ordering::AcqRel) {
        release_malloc_pages();
    }
}

/// Set by the Unix SIGTERM/SIGINT handler or Windows `SetConsoleCtrlHandler` callback
/// and polled by [`run_accept_loop`].
static SHUTDOWN_SIGNALLED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_shutdown_signal(_signum: libc::c_int) {
    // An atomic store is async-signal-safe; all real work happens on the accept loop.
    SHUTDOWN_SIGNALLED.store(true, Ordering::SeqCst);
}

/// Routes SIGTERM and SIGINT to the graceful shutdown path (via `sigaction`, so the
/// handler stays installed) instead of the default immediate termination, which
/// would leave the socket and token file behind.
#[cfg(unix)]
fn install_shutdown_signal_handlers() -> io::Result<()> {
    for signum in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: an all-zero `sigaction` is a valid starting value; every field the
        // kernel reads is set below.
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction =
            on_shutdown_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        // SAFETY: `action.sa_mask` is a valid, owned signal set.
        unsafe {
            libc::sigemptyset(&mut action.sa_mask);
        }
        // SAFETY: `action` is fully initialized and the handler only performs an
        // async-signal-safe atomic store.
        if unsafe { libc::sigaction(signum, &action, std::ptr::null_mut()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(windows)]
const CTRL_C_EVENT: u32 = 0;
#[cfg(windows)]
const CTRL_BREAK_EVENT: u32 = 1;
#[cfg(windows)]
const CTRL_CLOSE_EVENT: u32 = 2;
#[cfg(windows)]
const CTRL_LOGOFF_EVENT: u32 = 5;
#[cfg(windows)]
const CTRL_SHUTDOWN_EVENT: u32 = 6;

/// Set once the Windows daemon accept loop has finished draining in-flight work and
/// removing the endpoint file, allowing `CTRL_CLOSE_EVENT`/`CTRL_LOGOFF_EVENT`/
/// `CTRL_SHUTDOWN_EVENT` handlers to hold off OS termination until cleanup completes.
#[cfg(windows)]
static DAEMON_EXITED: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
extern "system" fn on_console_ctrl_event(ctrl_type: u32) -> i32 {
    match ctrl_type {
        CTRL_C_EVENT | CTRL_BREAK_EVENT => {
            SHUTDOWN_SIGNALLED.store(true, Ordering::SeqCst);
            1
        }
        CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT => {
            SHUTDOWN_SIGNALLED.store(true, Ordering::SeqCst);
            // For close/logoff/shutdown, Windows terminates the process as soon as the
            // handler returns (bounded by the OS ~5 s grace window). Wait briefly for
            // `run_windows_daemon` to finish draining and cleaning up the endpoint file.
            let deadline = Instant::now() + Duration::from_millis(4500);
            while !DAEMON_EXITED.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            1
        }
        _ => 0,
    }
}

/// Routes Windows console control events (`Ctrl+C`, `Ctrl+Break`, console close,
/// logoff, and system shutdown) to the same graceful drain path as Unix
/// `SIGINT`/`SIGTERM`, so in-flight responses finish and the endpoint file is removed.
#[cfg(windows)]
fn install_shutdown_signal_handlers() -> io::Result<()> {
    type CtrlHandler = extern "system" fn(u32) -> i32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler_routine: Option<CtrlHandler>, add: i32) -> i32;
    }
    // SAFETY: `on_console_ctrl_event` matches Win32 `PHANDLER_ROUTINE`
    // (`BOOL WINAPI (DWORD)`) and only accesses lock-free atomics; `add = 1` registers it.
    if unsafe { SetConsoleCtrlHandler(Some(on_console_ctrl_event), 1) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Path of the `0600` token file written next to the Unix socket when the daemon
/// generated its own per-instance auth token (no `--auth-token` given).
#[cfg(unix)]
fn unix_token_file_path(sock_path: &Path) -> PathBuf {
    let mut name = sock_path.as_os_str().to_os_string();
    name.push(".token");
    PathBuf::from(name)
}

/// Publishes `token` at `path` atomically: a fresh `0600` temporary sibling inside the
/// already-secured `0700` socket directory is fully written and mode-checked,
/// then renamed over `path`, so a reader sees either no file, the previous file, or the
/// complete new token, never a partial one. The temporary file is removed on failure.
#[cfg(unix)]
fn write_unix_token_file(path: &Path, token: &str) -> io::Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    let _umask = UmaskGuard::set(0o077);
    let mut tmp_name = path.as_os_str().to_os_string();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = PathBuf::from(tmp_name);
    if fs::symlink_metadata(&tmp).is_ok() {
        fs::remove_file(&tmp)?;
    }
    let publish = || -> io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(format!("{token}\n").as_bytes())?;
        // Ephemeral per-process token file: skip fsync (`sync_all`) while preserving
        // strict `0600` permissions and atomic sibling rename.
        let mode = fs::symlink_metadata(&tmp)?.permissions().mode() & 0o777;
        if mode != 0o600 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "token file `{}` mode is {mode:04o}, expected 0600",
                    tmp.display()
                ),
            ));
        }
        fs::rename(&tmp, path)
    };
    let res = publish();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

#[cfg(unix)]
fn path_dev_ino(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

/// Removes `path` only if it still refers to the exact `(dev, ino)` created by this
/// daemon instance, so an exiting worker recycled under RSS pressure can never unlink a
/// replacement worker's freshly bound socket or `.token` file.
#[cfg(unix)]
fn remove_path_if_same_inode(path: &Path, expected_dev: u64, expected_ino: u64) {
    if path_dev_ino(path) == Some((expected_dev, expected_ino)) {
        let _ = fs::remove_file(path);
    }
}

#[cfg(unix)]
fn run_unix_daemon(cfg: CliConfig) -> io::Result<()> {
    install_shutdown_signal_handlers()?;

    // Every connection must authenticate. Without `--auth-token`, generate a 256-bit
    // per-instance token and publish it in a `0600` file next to the `0600` socket.
    // The token file is published BEFORE the socket is bound, so once a client sees
    // the socket it can never read a previous instance's (stale) token.
    let generated_token_file = if cfg.auth_token.is_none() {
        Some(unix_token_file_path(&cfg.socket_path))
    } else {
        None
    };
    let token = match cfg.auth_token {
        Some(t) => t,
        None => generate_csprng_token_hex()?,
    };
    let mut token_inode = None;
    let bound = bind_secure_unix_socket(&cfg.socket_path, || match &generated_token_file {
        Some(path) => {
            write_unix_token_file(path, &token)?;
            token_inode = path_dev_ino(path);
            Ok(())
        }
        None => Ok(()),
    });
    let sock_inode = bound.as_ref().ok().and_then(|_| path_dev_ino(&cfg.socket_path));
    let listener = match bound.and_then(|l| l.set_nonblocking(true).map(|()| l)) {
        Ok(l) => l,
        Err(e) => {
            if let Some((dev, ino)) = sock_inode {
                remove_path_if_same_inode(&cfg.socket_path, dev, ino);
            }
            if let (Some(path), Some((dev, ino))) = (&generated_token_file, token_inode) {
                remove_path_if_same_inode(path, dev, ino);
            }
            return Err(e);
        }
    };

    set_daemon_mode(true);
    let shared = Arc::new(DaemonShared::new(token));
    let _parent_watchdog = spawn_parent_watchdog(cfg.parent_pid, Arc::clone(&shared));
    // Announce readiness on stdout for callers (Unix `launch_worker`, `poolmap::trial_launch`).
    let _ = writeln!(io::stdout(), "READY");
    let _ = io::stdout().flush();
    use std::os::unix::io::AsRawFd;
    let listen_fd = listener.as_raw_fd();
    run_accept_loop(
        &shared,
        cfg.idle_timeout,
        || {
            let (stream, _) = listener.accept()?;
            stream.set_nonblocking(false)?;
            stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT))?;
            stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT))?;
            let handle = stream.try_clone()?;
            let close: ConnCloser = Box::new(move || {
                let _ = handle.shutdown(std::net::Shutdown::Both);
            });
            Ok((stream, close))
        },
        || {
            // Zero-latency event-driven wait on the listening socket (50 ms cap for
            // signal / AUTH-deadline / idle checks).
            let mut pfd = libc::pollfd {
                fd: listen_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a valid single-element stack struct referencing `listen_fd`.
            unsafe {
                libc::poll(&mut pfd, 1, 50);
            }
        },
    );

    if let Some((dev, ino)) = sock_inode {
        remove_path_if_same_inode(&cfg.socket_path, dev, ino);
    }
    if let (Some(path), Some((dev, ino))) = (&generated_token_file, token_inode) {
        remove_path_if_same_inode(path, dev, ino);
    }
    Ok(())
}

#[cfg(not(unix))]
fn run_windows_daemon(cfg: CliConfig) -> io::Result<()> {
    use std::net::TcpListener;

    #[cfg(windows)]
    struct ExitSignalGuard;
    #[cfg(windows)]
    impl Drop for ExitSignalGuard {
        fn drop(&mut self) {
            DAEMON_EXITED.store(true, Ordering::SeqCst);
        }
    }

    #[cfg(windows)]
    {
        DAEMON_EXITED.store(false, Ordering::SeqCst);
        install_shutdown_signal_handlers()?;
    }
    #[cfg(windows)]
    let _exit_guard = ExitSignalGuard;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    let token = match cfg.auth_token {
        Some(t) => t,
        None => generate_csprng_token_hex()?,
    };

    if let Some(parent) = cfg.socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    // Publish `{port} {token}\n` atomically via a sibling temp file so polling clients
    // never observe an empty or half-written endpoint file.
    let expected_rendezvous_line = format!("{port} {token}\n");
    let mut tmp_name = cfg.socket_path.as_os_str().to_os_string();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = PathBuf::from(tmp_name);
    fs::write(&tmp_path, &expected_rendezvous_line)?;
    if fs::rename(&tmp_path, &cfg.socket_path).is_err() {
        let _ = fs::remove_file(&cfg.socket_path);
        if let Err(e) = fs::rename(&tmp_path, &cfg.socket_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    }

    set_daemon_mode(true);
    let shared = Arc::new(DaemonShared::new(token));
    let _parent_watchdog = spawn_parent_watchdog(cfg.parent_pid, Arc::clone(&shared));
    // Announce readiness on stdout for callers (Unix `launch_worker`, `poolmap::trial_launch`).
    let _ = writeln!(io::stdout(), "READY");
    let _ = io::stdout().flush();
    run_accept_loop(
        &shared,
        cfg.idle_timeout,
        || {
            let (stream, _) = listener.accept()?;
            stream.set_nonblocking(false)?;
            stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT))?;
            stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT))?;
            let handle = stream.try_clone()?;
            let close: ConnCloser = Box::new(move || {
                let _ = handle.shutdown(std::net::Shutdown::Both);
            });
            Ok((stream, close))
        },
        || {
            std::thread::sleep(Duration::from_millis(2));
        },
    );

    if fs::read_to_string(&cfg.socket_path).ok().as_deref() == Some(expected_rendezvous_line.as_str()) {
        let _ = fs::remove_file(&cfg.socket_path);
    }
    Ok(())
}

fn main() {
    configure_daemon_allocator();
    let cfg = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("whizzlerd-v2: {e}");
            std::process::exit(2);
        }
    };

    #[cfg(unix)]
    let res = run_unix_daemon(cfg);
    #[cfg(not(unix))]
    let res = run_windows_daemon(cfg);

    if let Err(e) = res {
        eprintln!("whizzlerd-v2 fatal error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn csprng_token_is_64_hex_and_non_repeating() {
        let t1 = generate_csprng_token_hex().expect("OS CSPRNG token 1");
        let t2 = generate_csprng_token_hex().expect("OS CSPRNG token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(t2.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2, "two 256-bit OS CSPRNG tokens must differ");
    }

    #[test]
    fn idle_exit_never_fires_while_a_compile_is_in_flight() {
        let shared = DaemonShared::new("t".to_string());
        let long_ago = Instant::now()
            .checked_sub(Duration::from_secs(10))
            .unwrap_or_else(Instant::now);
        *shared.last_activity.lock().unwrap() = long_ago;
        let idle = Duration::from_millis(1);
        std::thread::sleep(Duration::from_millis(2));
        assert!(shared.should_idle_exit(idle));
        let in_flight = CountGuard::enter(&shared.compiles_in_flight);
        assert!(
            !shared.should_idle_exit(idle),
            "must not idle out mid-compile"
        );
        drop(in_flight);
        assert!(shared.should_idle_exit(idle));
        shared.touch();
        assert!(!shared.should_idle_exit(Duration::from_secs(60)));
    }

    #[test]
    fn pending_auth_eviction_is_oldest_first_and_expiry_spares_authenticated() {
        let shared = DaemonShared::new("t".to_string());
        let closed: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        let closer = |tag: u64| -> ConnCloser {
            let closed = Arc::clone(&closed);
            Box::new(move || closed.lock().unwrap().push(tag))
        };
        let a = shared.register_pending(closer(0));
        let b = shared.register_pending(closer(1));
        let c = shared.register_pending(closer(2));

        // `b` authenticates: it can never be evicted or expired afterwards.
        assert!(shared.complete_auth(b));
        assert!(
            shared.evict_oldest_pending(),
            "oldest pending connection is evicted"
        );
        assert_eq!(*closed.lock().unwrap(), vec![0]);
        assert!(
            !shared.complete_auth(a),
            "an evicted connection must not authenticate"
        );

        // Nothing has reached the deadline yet.
        shared.expire_pending(Duration::from_secs(60));
        assert_eq!(*closed.lock().unwrap(), vec![0]);
        // Zero deadline expires every still-pending connection (`c`) but not `b`.
        shared.expire_pending(Duration::ZERO);
        assert_eq!(*closed.lock().unwrap(), vec![0, 2]);
        assert!(!shared.complete_auth(c));
        assert!(
            !shared.evict_oldest_pending(),
            "no unauthenticated connection left"
        );
    }

    #[test]
    fn read_line_bounded_rejects_oversized_newline_free_stream() {
        let oversized = vec![b'A'; 4096];
        let mut reader = BufReader::new(Cursor::new(oversized));
        let status = read_line_bounded(&mut reader, 1024).expect("bounded read");
        assert_eq!(status, ReadLineStatus::TooLong);

        let exact = b"PING\n".to_vec();
        let mut reader2 = BufReader::new(Cursor::new(exact));
        let status2 = read_line_bounded(&mut reader2, 5).expect("exact fit");
        assert_eq!(status2, ReadLineStatus::Line("PING\n".to_string()));
    }

    #[test]
    fn write_be_frame_refuses_to_split_oversized_terminal_r_frame() {
        let mut sink = Vec::new();
        let oversized = vec![b'x'; MAX_FRAME_BYTES + 1];
        let err = write_be_frame(&mut sink, b'R', &oversized)
            .expect_err("oversized terminal R frame must be rejected rather than split");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            sink.is_empty(),
            "must not emit partial bytes for rejected R frame"
        );
    }

    #[test]
    fn prepare_rustc_args_honors_incremental_dir_and_prunes_conflicts() {
        let raw: Vec<String> = [
            "rustc",
            "-C",
            "incremental=/old/dir",
            "-Cincremental=/other/dir",
            "src/lib.rs",
            "--",
            "trailing",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let applied = prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, None, false);
        assert_eq!(
            applied,
            vec![
                "rustc",
                "src/lib.rs",
                "-C",
                "incremental=/new/inc",
                "--",
                "trailing",
            ]
        );

        let pruned = prepare_rustc_args(&raw, Some(Path::new("/new/inc")), true, None, false);
        assert_eq!(pruned, vec!["rustc", "src/lib.rs", "--", "trailing"]);

        let stripped = prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, Some(true), false);
        assert_eq!(stripped, vec!["rustc", "src/lib.rs", "--", "trailing"]);

        let kept = prepare_rustc_args(&raw, None, false, Some(false), false);
        assert_eq!(kept, raw);

        let prune_overridden_with_dir =
            prepare_rustc_args(&raw, Some(Path::new("/new/inc")), true, Some(false), false);
        assert_eq!(
            prune_overridden_with_dir,
            vec![
                "rustc",
                "src/lib.rs",
                "-C",
                "incremental=/new/inc",
                "--",
                "trailing",
            ]
        );

        let prune_overridden_keep_existing =
            prepare_rustc_args(&raw, None, true, Some(false), false);
        assert_eq!(prune_overridden_keep_existing, raw);

        let prewarm = prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, None, true);
        assert_eq!(prewarm, vec!["rustc", "src/lib.rs", "--", "trailing"]);

        let prewarm_overrides_strip_false =
            prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, Some(false), true);
        assert_eq!(
            prewarm_overrides_strip_false,
            vec!["rustc", "src/lib.rs", "--", "trailing"]
        );
    }

    #[test]
    fn scope_rustc_incremental_args_scopes_both_forms_without_double_nesting() {
        let base_env = WzBackendEnv::default();
        let mut lazy_env = WzBackendEnv::default();
        lazy_env.dev_lazy = true;

        let expected_old = scope_incremental_dir(Path::new("/old/dir"), &base_env).unwrap();
        let expected_other = scope_incremental_dir(Path::new("/other/dir"), &base_env).unwrap();
        let expected_lazy = scope_incremental_dir(Path::new("/new/inc"), &lazy_env).unwrap();
        let expected_eager = scope_incremental_dir(Path::new("/new/inc"), &base_env).unwrap();
        assert_ne!(expected_lazy, expected_eager);

        // Both `-C incremental=...` and `-Cincremental=...` before `--` are rewritten;
        // anything after `--` is untouched.
        let mut args: Vec<String> = [
            "rustc",
            "-C",
            "incremental=/old/dir",
            "-Cincremental=/other/dir",
            "src/lib.rs",
            "--",
            "-C",
            "incremental=/after/dd",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        scope_rustc_incremental_args(&mut args, &base_env);
        assert_eq!(
            args,
            vec![
                "rustc",
                "-C",
                &format!("incremental={}", expected_old.display()),
                &format!("-Cincremental={}", expected_other.display()),
                "src/lib.rs",
                "--",
                "-C",
                "incremental=/after/dd",
            ]
        );

        // Calling again with the same env does not double-nest.
        let once = args.clone();
        scope_rustc_incremental_args(&mut args, &base_env);
        assert_eq!(args, once);

        // `prepare_rustc_args` + `scope_rustc_incremental_args` isolates lazy vs eager modes.
        let raw = vec!["rustc".to_string(), "src/lib.rs".to_string()];
        let mut lazy_args =
            prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, None, false);
        scope_rustc_incremental_args(&mut lazy_args, &lazy_env);
        let mut eager_args =
            prepare_rustc_args(&raw, Some(Path::new("/new/inc")), false, None, false);
        scope_rustc_incremental_args(&mut eager_args, &base_env);
        assert_eq!(
            lazy_args,
            vec![
                "rustc",
                "src/lib.rs",
                "-C",
                &format!("incremental={}", expected_lazy.display()),
            ]
        );
        assert_eq!(
            eager_args,
            vec![
                "rustc",
                "src/lib.rs",
                "-C",
                &format!("incremental={}", expected_eager.display()),
            ]
        );
    }

    #[test]
    fn daemon_request_parses_strip_incremental_and_prewarm() {
        let defaults = DaemonRequest::from_json(r#"{"args":["src/lib.rs"]}"#).unwrap();
        assert_eq!(defaults.strip_incremental, None);
        assert!(!defaults.prewarm);

        let prewarm = DaemonRequest::from_json(
            r#"{"args":["--emit=metadata","src/lib.rs"],"strip_incremental":true,"prewarm":true}"#,
        )
        .unwrap();
        assert_eq!(prewarm.strip_incremental, Some(true));
        assert!(prewarm.prewarm);

        let keep = DaemonRequest::from_json(
            r#"{"args":["src/lib.rs"],"strip_incremental":false,"prewarm":false}"#,
        )
        .unwrap();
        assert_eq!(keep.strip_incremental, Some(false));
        assert!(!keep.prewarm);

        assert!(
            DaemonRequest::from_json(r#"{"args":["src/lib.rs"],"strip_incremental":"yes"}"#).is_err()
        );
        assert!(DaemonRequest::from_json(r#"{"args":["src/lib.rs"],"prewarm":1}"#).is_err());
    }

    #[test]
    fn daemon_request_parses_framed_flag() {
        let valid_cases = [
            (r#"{"args":["src/lib.rs"]}"#, true),
            (r#"{"args":["src/lib.rs"],"framed":true}"#, true),
            (r#"{"args":["src/lib.rs"],"framed":false}"#, false),
        ];
        for (raw, want) in valid_cases {
            let parsed = DaemonRequest::from_json(raw).expect("valid framed case");
            assert_eq!(parsed.framed, want, "case: {raw}");
        }
        for bad in [
            r#"{"args":["src/lib.rs"],"framed":"yes"}"#,
            r#"{"args":["src/lib.rs"],"framed":1}"#,
        ] {
            assert!(DaemonRequest::from_json(bad).is_err(), "expected err: {bad}");
        }
    }

    /// Serializes unit tests that redirect process-global stdout/stderr FDs via `CapturedStdio`.
    #[cfg(any(unix, windows))]
    static STDIO_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(any(unix, windows))]
    fn next_wire_frame<R: Read>(input: &mut R) -> io::Result<Option<(u8, Vec<u8>)>> {
        let mut prefix = [0u8; 5];
        if let Err(err) = input.read_exact(&mut prefix) {
            return if err.kind() == io::ErrorKind::UnexpectedEof {
                Ok(None)
            } else {
                Err(err)
            };
        }
        let [tag, b0, b1, b2, b3] = prefix;
        let body_len = u32::from_be_bytes([b0, b1, b2, b3]) as usize;
        let mut body = vec![0u8; body_len];
        input.read_exact(&mut body)?;
        Ok(Some((tag, body)))
    }

    #[cfg(unix)]
    #[test]
    fn captured_stdio_restores_fds_across_normal_finish_and_panic_unwind() {
        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        fn fd_identity(fd: libc::c_int) -> (u64, u64) {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::fstat(fd, &mut st) };
            assert_eq!(rc, 0, "fstat on fd {fd} must succeed");
            (st.st_dev as u64, st.st_ino as u64)
        }

        fn open_fd_count() -> usize {
            let mut count = 0usize;
            for fd in 0..256 {
                // SAFETY: `fcntl(fd, F_GETFD)` is safe to probe arbitrary fd integers.
                if unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0 {
                    count += 1;
                }
            }
            count
        }

        let orig_out_id = fd_identity(libc::STDOUT_FILENO);
        let orig_err_id = fd_identity(libc::STDERR_FILENO);
        let fds_before = open_fd_count();

        // 1. Normal capture + flush before start + clean finish.
        // Note: write directly to `io::stdout()`/`io::stderr()` so Rust's `libtest`
        // `print!`/`eprint!` thread-local interceptor doesn't bypass OS FDs 1 & 2.
        {
            let cap = CapturedStdio::start().expect("start capture");
            io::stdout().write_all(b"captured-out").unwrap();
            io::stderr().write_all(b"captured-err").unwrap();
            let (out, err) = cap.finish();
            // libtest may print other parallel tests' `test ... ok` lines to FD 1 while
            // it is redirected, so only require that our bytes were captured.
            assert!(
                String::from_utf8_lossy(&out).contains("captured-out"),
                "{out:?}"
            );
            assert_eq!(String::from_utf8_lossy(&err), "captured-err");
        }
        assert_eq!(fd_identity(libc::STDOUT_FILENO), orig_out_id);
        assert_eq!(fd_identity(libc::STDERR_FILENO), orig_err_id);

        // 2. Panic unwind between `start()` and `finish()` -> Drop MUST restore FDs and close pipes!
        let panic_res = std::panic::catch_unwind(|| {
            let _cap = CapturedStdio::start().expect("start capture before panic");
            let _ = io::stdout().write_all(b"stdout-during-panic\n");
            let _ = io::stderr().write_all(b"stderr-during-panic\n");
            panic!("simulated compiler panic while stdio captured");
        });
        assert!(panic_res.is_err(), "expected panic to be caught");
        assert_eq!(
            fd_identity(libc::STDOUT_FILENO),
            orig_out_id,
            "stdout FD must be restored after panic unwind"
        );
        assert_eq!(
            fd_identity(libc::STDERR_FILENO),
            orig_err_id,
            "stderr FD must be restored after panic unwind"
        );

        // 3. Repeated normal + panic cycles must not leak FDs (tolerates transient FDs
        //    opened concurrently by parallel unit tests while still catching any leak).
        for _ in 0..8 {
            let cap = CapturedStdio::start().expect("restart capture");
            io::stdout().write_all(b"after-panic-ok").unwrap();
            let (out, err) = cap.finish();
            assert!(
                String::from_utf8_lossy(&out).contains("after-panic-ok"),
                "{out:?}"
            );
            assert!(err.is_empty());
            let _ = std::panic::catch_unwind(|| {
                let _cap = CapturedStdio::start().expect("panic cycle capture");
                panic!("cycle panic");
            });
        }
        assert_eq!(fd_identity(libc::STDOUT_FILENO), orig_out_id);
        assert_eq!(fd_identity(libc::STDERR_FILENO), orig_err_id);
        let fds_after = open_fd_count();
        assert!(
            fds_after <= fds_before + 8,
            "repeated capture cycles leaked FDs (before={fds_before}, after={fds_after})"
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn read_pipe_bounded_caps_memory_and_drains_to_eof() {
        let path = std::env::temp_dir().join(format!(
            "wz_read_pipe_bounded_{}.tmp",
            std::process::id()
        ));
        let payload = vec![b'z'; 16_384];
        fs::write(&path, &payload).expect("write temp capture payload");
        let file = fs::File::open(&path).expect("open temp capture payload");
        let captured = read_pipe_bounded(file, 1024);
        let _ = fs::remove_file(&path);
        assert_eq!(captured.len(), 1024);
        assert!(captured.iter().all(|&b| b == b'z'));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn stream_pipe_bounded_enforces_byte_cap_and_drains_to_eof() {
        let path = std::env::temp_dir().join(format!(
            "wz_stream_pipe_bounded_{}.tmp",
            std::process::id()
        ));
        let payload = vec![b'q'; 16_384];
        fs::write(&path, &payload).expect("write temp stream payload");
        let file = fs::File::open(&path).expect("open temp stream payload");

        struct ChanWriter(std::sync::mpsc::Sender<Vec<u8>>);
        impl Write for ChanWriter {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                let _ = self.0.send(data.to_vec());
                Ok(data.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let sink = LiveFrameSink::new(ChanWriter(tx));
        stream_pipe_bounded(file, b'E', sink.clone(), 1024);
        let _ = fs::remove_file(&path);

        assert!(!sink.is_broken(), "cap hit must not mark the socket broken");
        drop(sink);
        let raw: Vec<u8> = rx.into_iter().flatten().collect();
        let mut cursor = Cursor::new(raw);
        let mut decoded = Vec::new();
        while let Some((tag, chunk)) = next_wire_frame(&mut cursor).unwrap() {
            assert_eq!(tag, b'E');
            decoded.extend_from_slice(&chunk);
        }
        assert_eq!(decoded.len(), 1024);
        assert!(decoded.iter().all(|&b| b == b'q'));
    }

    #[cfg(unix)]
    #[test]
    fn captured_stdio_streaming_delivers_stderr_artifact_line_before_compile_finishes() {
        use std::os::unix::net::UnixStream;
        use std::sync::mpsc;

        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut client, server) = UnixStream::pair().expect("UnixStream::pair");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let artifact_line =
            "{\"$message_type\":\"artifact\",\"artifact\":\"target/libfoo.rmeta\",\"emit\":\"metadata\"}\n";
        let compile_finished = Arc::new(AtomicBool::new(false));
        let compile_finished_reader = Arc::clone(&compile_finished);
        let (unblock_tx, unblock_rx) = mpsc::channel::<()>();

        let reader_handle = std::thread::spawn(move || {
            let mut saw_artifact_before_finish = false;
            let mut frames_before_r: Vec<(u8, Vec<u8>)> = Vec::new();
            let mut reply_payload: Option<Vec<u8>> = None;
            let mut frames_after_r = 0usize;

            while let Some((tag, payload)) = next_wire_frame(&mut client).expect("read frame") {
                if reply_payload.is_some() {
                    frames_after_r += 1;
                    continue;
                }
                match tag {
                    b'E' => {
                        if !saw_artifact_before_finish
                            && String::from_utf8_lossy(&payload).contains("\"emit\":\"metadata\"")
                        {
                            saw_artifact_before_finish =
                                !compile_finished_reader.load(Ordering::SeqCst);
                            let _ = unblock_tx.send(());
                        }
                        frames_before_r.push((tag, payload));
                    }
                    b'O' => frames_before_r.push((tag, payload)),
                    b'R' => reply_payload = Some(payload),
                    other => panic!("unexpected frame tag 0x{other:02x}"),
                }
            }
            (
                saw_artifact_before_finish,
                frames_before_r,
                reply_payload,
                frames_after_r,
            )
        });

        let sink = LiveFrameSink::new(server);
        let cap = CapturedStdio::start_streaming(sink.clone()).expect("start_streaming");

        // Emit Cargo's metadata artifact line on stderr and block until the client
        // confirms it has ALREADY received and decoded the `b'E'` frame over the socket.
        io::stderr().write_all(artifact_line.as_bytes()).unwrap();
        io::stderr().flush().unwrap();

        unblock_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("client must receive stderr artifact frame BEFORE compile finishes");

        // Emit additional interleaved stdout and stderr chunks while still compiling.
        for i in 0..8 {
            io::stdout()
                .write_all(format!("stdout-chunk-{i}\n").as_bytes())
                .unwrap();
            io::stdout().flush().unwrap();
            io::stderr()
                .write_all(format!("stderr-chunk-{i}\n").as_bytes())
                .unwrap();
            io::stderr().flush().unwrap();
        }

        compile_finished.store(true, Ordering::SeqCst);
        let (buffered_out, buffered_err) = cap.finish();
        assert!(
            buffered_out.is_empty() && buffered_err.is_empty(),
            "streaming mode must not retain buffered stdout/stderr"
        );

        let reply_json =
            br#"{"ok":true,"exit_code":0,"compile_ms":1,"delta_hit":false}"#;
        assert!(sink.emit_frame(b'R', reply_json));
        // Drop the sink so the client sees clean EOF after `b'R'`.
        drop(sink);

        let (saw_before_finish, frames_before_r, reply_payload, frames_after_r) =
            reader_handle.join().expect("reader thread");
        assert!(
            saw_before_finish,
            "metadata artifact `b'E'` frame must arrive while compile is still running"
        );
        assert_eq!(frames_after_r, 0, "no frames may follow terminal `b'R'`");
        assert_eq!(
            reply_payload.as_deref(),
            Some(reply_json.as_slice()),
            "terminal `b'R'` payload must match"
        );

        let mut all_out = Vec::new();
        let mut all_err = Vec::new();
        for (tag, payload) in frames_before_r {
            match tag {
                b'O' => all_out.extend_from_slice(&payload),
                b'E' => all_err.extend_from_slice(&payload),
                _ => unreachable!(),
            }
        }
        let out_str = String::from_utf8_lossy(&all_out);
        let err_str = String::from_utf8_lossy(&all_err);
        assert!(err_str.contains(artifact_line), "err={err_str:?}");
        for i in 0..8 {
            assert!(
                out_str.contains(&format!("stdout-chunk-{i}\n")),
                "missing stdout chunk {i} in {out_str:?}"
            );
            assert!(
                err_str.contains(&format!("stderr-chunk-{i}\n")),
                "missing stderr chunk {i} in {err_str:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn captured_stdio_streaming_interleaves_concurrent_stdout_stderr_cleanly_before_reply() {
        use std::os::unix::net::UnixStream;

        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut client, server) = UnixStream::pair().expect("UnixStream::pair");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let reader_handle = std::thread::spawn(move || {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let mut saw_r = false;
            let mut after_r = 0usize;
            while let Some((tag, payload)) = next_wire_frame(&mut client).expect("read frame") {
                if saw_r {
                    after_r += 1;
                    continue;
                }
                match tag {
                    b'O' => out.extend_from_slice(&payload),
                    b'E' => err.extend_from_slice(&payload),
                    b'R' => saw_r = true,
                    other => panic!("unexpected frame tag 0x{other:02x}"),
                }
            }
            (out, err, saw_r, after_r)
        });

        let sink = LiveFrameSink::new(server);
        let cap = CapturedStdio::start_streaming(sink.clone()).expect("start_streaming");

        let t_out = std::thread::spawn(|| {
            for i in 0..40 {
                let _ = io::stdout().write_all(format!("[OUT-{i:02}]\n").as_bytes());
                let _ = io::stdout().flush();
            }
        });
        let t_err = std::thread::spawn(|| {
            for i in 0..40 {
                let _ = io::stderr().write_all(format!("[ERR-{i:02}]\n").as_bytes());
                let _ = io::stderr().flush();
            }
        });
        t_out.join().unwrap();
        t_err.join().unwrap();

        let _ = cap.finish();
        assert!(sink.emit_frame(b'R', br#"{"ok":true,"exit_code":0}"#));
        drop(sink);

        let (out, err, saw_r, after_r) = reader_handle.join().expect("reader thread");
        assert!(saw_r, "expected terminal `b'R'` frame");
        assert_eq!(after_r, 0, "no frames may arrive after `b'R'`");
        let out_str = String::from_utf8_lossy(&out);
        let err_str = String::from_utf8_lossy(&err);
        for i in 0..40 {
            assert!(out_str.contains(&format!("[OUT-{i:02}]\n")), "missing OUT-{i:02}");
            assert!(err_str.contains(&format!("[ERR-{i:02}]\n")), "missing ERR-{i:02}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn captured_stdio_streaming_broken_pipe_drains_cleanly_without_panic_or_hang() {
        use std::os::unix::net::UnixStream;

        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut client, server) = UnixStream::pair().expect("UnixStream::pair");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let sink = LiveFrameSink::new(server);
        let cap = CapturedStdio::start_streaming(sink.clone()).expect("start_streaming");

        // Confirm our stderr frame streams live, then drop the client socket mid-stream.
        // Skip any `b'O'` frames produced by parallel `libtest` status lines on FD 1.
        io::stderr().write_all(b"first-line\n").unwrap();
        io::stderr().flush().unwrap();
        let mut seen_err = Vec::new();
        loop {
            let (tag, payload) = next_wire_frame(&mut client)
                .expect("read frame before disconnect")
                .expect("expected E frame before EOF");
            if tag == b'E' {
                seen_err.extend_from_slice(&payload);
                if String::from_utf8_lossy(&seen_err).contains("first-line\n") {
                    break;
                }
            } else {
                assert_eq!(tag, b'O', "unexpected non-stdio frame tag 0x{tag:02x}");
            }
        }
        drop(client);

        // Flood far more than the OS pipe buffer (~64 KiB) to both stdout and stderr.
        // The capture threads must absorb `BrokenPipe` and keep draining to EOF so the
        // writer (`rustc`) never stalls or receives `EPIPE`.
        let block = vec![b'x'; 8192];
        for _ in 0..64 {
            io::stderr()
                .write_all(&block)
                .expect("stderr write must not fail with EPIPE while draining");
            io::stdout()
                .write_all(&block)
                .expect("stdout write must not fail with EPIPE while draining");
        }
        let _ = io::stderr().flush();
        let _ = io::stdout().flush();

        let t0 = Instant::now();
        let (out, err) = cap.finish();
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "finish() must drain and join promptly after client disconnect"
        );
        assert!(out.is_empty() && err.is_empty());
        assert!(
            sink.is_broken(),
            "sink must record broken client socket after BrokenPipe"
        );
        assert!(
            !sink.emit_frame(b'R', br#"{"ok":true,"exit_code":0}"#),
            "terminal R write is skipped once sink is marked broken"
        );
    }

    #[cfg(windows)]
    #[test]
    fn captured_stdio_restores_handles_across_normal_finish_and_panic_unwind() {
        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let orig_out = unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_OUTPUT_HANDLE) };
        let orig_err = unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_ERROR_HANDLE) };

        // 1. Normal capture + flush + clean finish.
        {
            let cap = CapturedStdio::start().expect("start Windows capture");
            io::stdout().write_all(b"captured-win-out").unwrap();
            io::stderr().write_all(b"captured-win-err").unwrap();
            let (out, err) = cap.finish();
            assert!(
                String::from_utf8_lossy(&out).contains("captured-win-out"),
                "{out:?}"
            );
            assert_eq!(String::from_utf8_lossy(&err), "captured-win-err");
        }
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_OUTPUT_HANDLE) },
            orig_out
        );
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_ERROR_HANDLE) },
            orig_err
        );

        // 2. Panic unwind between `start()` and `finish()` -> Drop must restore handles.
        let panic_res = std::panic::catch_unwind(|| {
            let _cap = CapturedStdio::start().expect("start Windows capture before panic");
            let _ = io::stdout().write_all(b"stdout-during-panic\n");
            let _ = io::stderr().write_all(b"stderr-during-panic\n");
            panic!("simulated compiler panic while Windows stdio captured");
        });
        assert!(panic_res.is_err(), "expected panic to be caught");
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_OUTPUT_HANDLE) },
            orig_out,
            "stdout handle must be restored after panic unwind"
        );
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_ERROR_HANDLE) },
            orig_err,
            "stderr handle must be restored after panic unwind"
        );

        // 3. Subsequent capture after panic still works cleanly.
        {
            let cap = CapturedStdio::start().expect("restart Windows capture after panic");
            io::stdout().write_all(b"after-panic-ok").unwrap();
            let (out, err) = cap.finish();
            assert!(
                String::from_utf8_lossy(&out).contains("after-panic-ok"),
                "{out:?}"
            );
            assert!(err.is_empty());
        }
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_OUTPUT_HANDLE) },
            orig_out
        );
        assert_eq!(
            unsafe { win32_stdio::GetStdHandle(win32_stdio::STD_ERROR_HANDLE) },
            orig_err
        );
    }

    #[cfg(windows)]
    #[test]
    fn console_ctrl_handler_triggers_graceful_shutdown_drain() {
        type CtrlHandler = extern "system" fn(u32) -> i32;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler_routine: Option<CtrlHandler>, add: i32) -> i32;
        }

        struct CleanupGuard;
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                SHUTDOWN_SIGNALLED.store(false, Ordering::SeqCst);
                // SAFETY: unregisters the handler installed by this test.
                unsafe {
                    SetConsoleCtrlHandler(Some(on_console_ctrl_event), 0);
                }
            }
        }

        SHUTDOWN_SIGNALLED.store(false, Ordering::SeqCst);
        install_shutdown_signal_handlers().expect("SetConsoleCtrlHandler must succeed");
        let _cleanup = CleanupGuard;

        assert_eq!(on_console_ctrl_event(99), 0, "unknown ctrl event must not be claimed");
        assert!(!SHUTDOWN_SIGNALLED.load(Ordering::SeqCst));

        assert_eq!(on_console_ctrl_event(CTRL_C_EVENT), 1);
        assert!(SHUTDOWN_SIGNALLED.load(Ordering::SeqCst));

        SHUTDOWN_SIGNALLED.store(false, Ordering::SeqCst);
        assert_eq!(on_console_ctrl_event(CTRL_BREAK_EVENT), 1);
        assert!(SHUTDOWN_SIGNALLED.load(Ordering::SeqCst));

        // Verify `run_accept_loop` observes `SHUTDOWN_SIGNALLED`, marks `shared.shutdown`,
        // and drains an in-flight response before returning.
        let shared = Arc::new(DaemonShared::new("tok".to_string()));
        let shared_bg = Arc::clone(&shared);
        shared.responses_in_flight.fetch_add(1, Ordering::SeqCst);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            shared_bg.responses_in_flight.fetch_sub(1, Ordering::SeqCst);
        });
        let t0 = Instant::now();
        run_accept_loop::<Cursor<Vec<u8>>>(
            &shared,
            Duration::from_secs(60),
            || Err(io::Error::from(io::ErrorKind::WouldBlock)),
            || {},
        );
        releaser.join().unwrap();
        assert!(shared.shutdown.load(Ordering::SeqCst));
        assert_eq!(shared.responses_in_flight.load(Ordering::SeqCst), 0);
        assert!(
            t0.elapsed() >= Duration::from_millis(30),
            "shutdown drain must wait for in-flight response before returning"
        );
    }

    #[test]
    fn parse_cli_stores_parent_pid_and_rejects_invalid() {
        let ok_some = parse_cli_from(["--socket", "/tmp/wz.sock", "--parent-pid", "4242"])
            .expect("valid --parent-pid must parse");
        assert_eq!(ok_some.parent_pid, Some(4242));

        let ok_none =
            parse_cli_from(["--socket", "/tmp/wz.sock"]).expect("omitted --parent-pid must parse");
        assert_eq!(ok_none.parent_pid, None);

        let err_zero = parse_cli_from(["--socket", "/tmp/wz.sock", "--parent-pid", "0"])
            .err()
            .expect("--parent-pid 0 must be rejected");
        assert!(err_zero.contains("non-zero"), "{err_zero}");

        let err_alpha = parse_cli_from(["--socket", "/tmp/wz.sock", "--parent-pid", "not-a-pid"])
            .err()
            .expect("non-numeric --parent-pid must be rejected");
        assert!(err_alpha.contains("invalid --parent-pid"), "{err_alpha}");

        let err_missing = parse_cli_from(["--socket", "/tmp/wz.sock", "--parent-pid"])
            .err()
            .expect("missing --parent-pid value must be rejected");
        assert!(err_missing.contains("requires a PID"), "{err_missing}");

        #[cfg(unix)]
        {
            let too_big = (libc::pid_t::MAX as u64 + 1).to_string();
            let err_range =
                parse_cli_from(["--socket", "/tmp/wz.sock", "--parent-pid", too_big.as_str()])
                    .err()
                    .expect("Unix --parent-pid > pid_t::MAX must be rejected");
            assert!(err_range.contains("exceeds maximum Unix pid_t"), "{err_range}");
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn parent_watchdog_ignores_live_pid_and_exits_cleanly_on_shutdown() {
        let shared = Arc::new(DaemonShared::new("tok".to_string()));
        let guard = spawn_parent_watchdog(Some(std::process::id()), Arc::clone(&shared))
            .expect("watchdog thread must spawn");
        std::thread::sleep(Duration::from_millis(150));
        assert!(
            !shared.shutdown.load(Ordering::SeqCst),
            "watchdog must not trigger shutdown while parent PID is alive"
        );
        let t0 = Instant::now();
        shared.shutdown.store(true, Ordering::SeqCst);
        drop(guard);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "watchdog thread must exit promptly on shutdown (took {:?})",
            t0.elapsed()
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn parent_watchdog_triggers_shutdown_when_watched_process_exits() {
        use std::process::{Command, Stdio};

        #[cfg(windows)]
        let mut child = Command::new("ping")
            .args(["-n", "10", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn short-lived Windows child");
        #[cfg(unix)]
        let mut child = Command::new("sleep")
            .arg("10")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn short-lived Unix child");

        let pid = child.id();
        let shared = Arc::new(DaemonShared::new("tok".to_string()));
        let guard = spawn_parent_watchdog(Some(pid), Arc::clone(&shared))
            .expect("watchdog thread must spawn");

        std::thread::sleep(Duration::from_millis(120));
        assert!(
            !shared.shutdown.load(Ordering::SeqCst),
            "watchdog must remain quiet while watched child is still running"
        );

        let _ = child.kill();
        let _ = child.wait();

        let deadline = Instant::now() + Duration::from_secs(3);
        while !shared.shutdown.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            shared.shutdown.load(Ordering::SeqCst),
            "watchdog must trigger shutdown promptly after watched process exits"
        );
        drop(guard);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn current_rss_bytes_reports_positive_resident_size() {
        let rss = current_rss_bytes().expect("current_rss_bytes must return Some on macOS/Linux");
        assert!(rss > 0, "expected positive RSS bytes, got {rss}");
    }

    #[test]
    fn resolve_worker_max_rss_bytes_honors_default_override_and_zero_disable() {
        assert_eq!(DEFAULT_WORKER_SOFT_RSS_MB, 1024);
        assert_eq!(DEFAULT_WORKER_MAX_RSS_MB, 1536);
        assert_eq!(default_worker_rss_mb_for_host_ram(Some(8 * 1024 * 1024 * 1024)), (640, 768));
        assert_eq!(default_worker_rss_mb_for_host_ram(Some(15 * 1024 * 1024 * 1024)), (640, 768));
        assert_eq!(default_worker_rss_mb_for_host_ram(Some(16 * 1024 * 1024 * 1024)), (1024, 1536));
        assert_eq!(default_worker_rss_mb_for_host_ram(Some(64 * 1024 * 1024 * 1024)), (1024, 1536));
        assert_eq!(default_worker_rss_mb_for_host_ram(None), (640, 768));

        let (expected_soft_mb, expected_max_mb) = host_default_worker_rss_mb();
        let default_bytes = expected_max_mb * 1024 * 1024;
        assert_eq!(resolve_worker_max_rss_bytes(None), Some(default_bytes));
        assert_eq!(resolve_worker_max_rss_bytes(Some("")), Some(default_bytes));
        assert_eq!(resolve_worker_max_rss_bytes(Some("  ")), Some(default_bytes));
        assert_eq!(resolve_worker_max_rss_bytes(Some("not-a-number")), Some(default_bytes));
        assert_eq!(resolve_worker_max_rss_bytes(Some("0")), None);
        assert_eq!(resolve_worker_max_rss_bytes(Some(" 0 ")), None);
        assert_eq!(resolve_worker_max_rss_bytes(Some("256")), Some(256 * 1024 * 1024));

        let soft_default = expected_soft_mb * 1024 * 1024;
        assert_eq!(resolve_worker_soft_rss_bytes(None), Some(soft_default));
        assert_eq!(resolve_worker_soft_rss_bytes(Some("0")), None);
        assert_eq!(resolve_worker_soft_rss_bytes(Some("512")), Some(512 * 1024 * 1024));
    }

    #[test]
    fn two_tier_rss_resets_caches_at_soft_and_recycles_only_above_hard() {
        let soft = Some(640 * 1024 * 1024);
        let hard = Some(768 * 1024 * 1024);

        // Below soft: keep warm, never reset.
        let mut resets = 0;
        assert_eq!(
            evaluate_two_tier_rss(Some(500 * 1024 * 1024), soft, hard, || {
                resets += 1;
                Some(400 * 1024 * 1024)
            }),
            RssAction::KeepWarm
        );
        assert_eq!(resets, 0);

        // Between soft and hard: reset caches, stay warm.
        assert_eq!(
            evaluate_two_tier_rss(Some(700 * 1024 * 1024), soft, hard, || {
                resets += 1;
                Some(650 * 1024 * 1024)
            }),
            RssAction::ResetCachesOnly
        );
        assert_eq!(resets, 1);

        // Above hard initially, drops below hard after soft reset: stay warm.
        assert_eq!(
            evaluate_two_tier_rss(Some(820 * 1024 * 1024), soft, hard, || {
                resets += 1;
                Some(700 * 1024 * 1024)
            }),
            RssAction::ResetCachesOnly
        );
        assert_eq!(resets, 2);

        // Still above hard after soft reset: recycle worker.
        assert_eq!(
            evaluate_two_tier_rss(Some(850 * 1024 * 1024), soft, hard, || {
                resets += 1;
                Some(790 * 1024 * 1024)
            }),
            RssAction::RecycleWorker
        );
        assert_eq!(resets, 3);

        // Soft tier disabled, above hard: recycle directly without soft reset.
        assert_eq!(
            evaluate_two_tier_rss(Some(850 * 1024 * 1024), None, hard, || {
                resets += 1;
                Some(500 * 1024 * 1024)
            }),
            RssAction::RecycleWorker
        );
        assert_eq!(resets, 3);

        // Hard limit lowered below default soft (e.g. MAX=256 MiB, SOFT=640 MiB):
        // effective soft clamps to 256 MiB so reset_daemon_state() still runs before recycling.
        let low_hard = Some(256 * 1024 * 1024);
        assert_eq!(
            evaluate_two_tier_rss(Some(300 * 1024 * 1024), soft, low_hard, || {
                resets += 1;
                Some(200 * 1024 * 1024)
            }),
            RssAction::ResetCachesOnly
        );
        assert_eq!(resets, 4);

        assert_eq!(
            evaluate_two_tier_rss(Some(300 * 1024 * 1024), soft, low_hard, || {
                resets += 1;
                Some(270 * 1024 * 1024)
            }),
            RssAction::RecycleWorker
        );
        assert_eq!(resets, 5);
    }

    #[test]
    fn post_compile_rss_skips_purge_below_soft_and_purges_when_needed() {
        let soft = Some(1024 * 1024 * 1024);
        let hard = Some(1536 * 1024 * 1024);

        // Below and exactly at soft: keep malloc pages warm, zero purges or cache wipes.
        for rss in [500 * 1024 * 1024, 1024 * 1024 * 1024] {
            let (mut purges, mut resets) = (0, 0);
            let got = evaluate_post_compile_rss(
                Some(rss),
                soft,
                hard,
                || {
                    purges += 1;
                    Some(rss)
                },
                || {
                    resets += 1;
                    Some(rss)
                },
            );
            assert_eq!(got, (false, RssAction::KeepWarm), "rss={rss}");
            assert_eq!((purges, resets), (0, 0));
        }

        // Unavailable (`None`) or `0` RSS: purge defensively without wiping daemon caches.
        for rss in [None, Some(0)] {
            let (mut purges, mut resets) = (0, 0);
            let got = evaluate_post_compile_rss(
                rss,
                soft,
                hard,
                || {
                    purges += 1;
                    rss
                },
                || {
                    resets += 1;
                    rss
                },
            );
            assert_eq!(got, (true, RssAction::KeepWarm), "rss={rss:?}");
            assert_eq!((purges, resets), (1, 0));
        }

        // Above soft, drops below soft after purge: avoid wiping daemon caches.
        let (mut purges, mut resets) = (0, 0);
        let got = evaluate_post_compile_rss(
            Some(1100 * 1024 * 1024),
            soft,
            hard,
            || {
                purges += 1;
                Some(900 * 1024 * 1024)
            },
            || {
                resets += 1;
                Some(800 * 1024 * 1024)
            },
        );
        assert_eq!(got, (true, RssAction::KeepWarm));
        assert_eq!((purges, resets), (1, 0));

        // Above soft and still above soft after purge: wipe caches, keep worker warm.
        let (mut purges, mut resets) = (0, 0);
        let got = evaluate_post_compile_rss(
            Some(1200 * 1024 * 1024),
            soft,
            hard,
            || {
                purges += 1;
                Some(1150 * 1024 * 1024)
            },
            || {
                resets += 1;
                Some(950 * 1024 * 1024)
            },
        );
        assert_eq!(got, (true, RssAction::ResetCachesOnly));
        assert_eq!((purges, resets), (1, 1));

        // Still above hard after soft reset: recycle worker.
        let (mut purges, mut resets) = (0, 0);
        let got = evaluate_post_compile_rss(
            Some(1700 * 1024 * 1024),
            soft,
            hard,
            || {
                purges += 1;
                Some(1650 * 1024 * 1024)
            },
            || {
                resets += 1;
                Some(1600 * 1024 * 1024)
            },
        );
        assert_eq!(got, (true, RssAction::RecycleWorker));
        assert_eq!((purges, resets), (1, 1));

        // Soft disabled with hard set: purge first; recycle only if still above hard.
        let (mut purges, mut resets) = (0, 0);
        let got = evaluate_post_compile_rss(
            Some(1600 * 1024 * 1024),
            None,
            hard,
            || {
                purges += 1;
                Some(1400 * 1024 * 1024)
            },
            || {
                resets += 1;
                Some(1000 * 1024 * 1024)
            },
        );
        assert_eq!(got, (true, RssAction::KeepWarm));
        assert_eq!((purges, resets), (1, 0));

        // Both limits disabled with positive RSS: skip between-compile purge.
        let (mut purges, mut resets) = (0, 0);
        let got = evaluate_post_compile_rss(
            Some(900 * 1024 * 1024),
            None,
            None,
            || {
                purges += 1;
                Some(900 * 1024 * 1024)
            },
            || {
                resets += 1;
                Some(900 * 1024 * 1024)
            },
        );
        assert_eq!(got, (false, RssAction::KeepWarm));
        assert_eq!((purges, resets), (0, 0));

        // Hard limit below soft clamps effective threshold to hard.
        assert!(!should_release_malloc_pages(Some(256 * 1024 * 1024), soft, Some(256 * 1024 * 1024)));
        assert!(should_release_malloc_pages(Some(257 * 1024 * 1024), soft, Some(256 * 1024 * 1024)));

        // Idle purge delay scales with host RAM (`30s` on >= 16 GiB, `2s` on < 16 GiB or unknown).
        assert_eq!(
            idle_malloc_purge_delay_for_host_ram(None),
            Duration::from_secs(2)
        );
        assert_eq!(
            idle_malloc_purge_delay_for_host_ram(Some(8 * 1024 * 1024 * 1024)),
            Duration::from_secs(2)
        );
        assert_eq!(
            idle_malloc_purge_delay_for_host_ram(Some(HIGH_RAM_THRESHOLD_BYTES - 1)),
            Duration::from_secs(2)
        );
        assert_eq!(
            idle_malloc_purge_delay_for_host_ram(Some(HIGH_RAM_THRESHOLD_BYTES)),
            Duration::from_secs(30)
        );
        assert_eq!(
            idle_malloc_purge_delay_for_host_ram(Some(64 * 1024 * 1024 * 1024)),
            Duration::from_secs(30)
        );

        // Shutdown drain clears `needs_idle_purge`.
        let shared = Arc::new(DaemonShared::new("tok".to_string()));
        shared.needs_idle_purge.store(true, Ordering::Release);
        shared.shutdown.store(true, Ordering::SeqCst);
        run_accept_loop::<Cursor<Vec<u8>>>(
            &shared,
            Duration::from_secs(60),
            || Err(io::Error::from(io::ErrorKind::WouldBlock)),
            || {},
        );
        assert!(!shared.needs_idle_purge.load(Ordering::Acquire));
    }

    #[test]
    fn auth_is_rejected_immediately_when_daemon_is_shutting_down() {
        struct MockWire {
            rx: Cursor<Vec<u8>>,
            tx: std::sync::mpsc::Sender<Vec<u8>>,
        }
        impl Read for MockWire {
            fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
                self.rx.read(dst)
            }
        }
        impl Write for MockWire {
            fn write(&mut self, src: &[u8]) -> io::Result<usize> {
                let _ = self.tx.send(src.to_vec());
                Ok(src.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let shared = DaemonShared::new("secret-token".to_string());
        shared.shutdown.store(true, Ordering::SeqCst);
        let conn_id = shared.register_pending(Box::new(|| {}));
        let (tx, rx) = std::sync::mpsc::channel();
        handle_client(
            MockWire {
                rx: Cursor::new(b"AUTH secret-token\nPING\n".to_vec()),
                tx,
            },
            &shared,
            conn_id,
        );
        let bytes: Vec<u8> = rx.into_iter().flatten().collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), "ERROR daemon shutting down\n");
    }

    #[cfg(unix)]
    #[test]
    fn remove_path_if_same_inode_spares_replaced_file() {
        struct TempRoot(PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let tag = &generate_csprng_token_hex().unwrap()[..12];
        let root = TempRoot(std::env::temp_dir().join(format!("wz_inode_guard_{tag}")));
        fs::create_dir(&root.0).expect("temp dir");

        let tok = root.0.join("berth.sock.token");
        fs::File::create(&tok)
            .and_then(|mut f| f.write_all(b"first"))
            .unwrap();
        let (dev_a, ino_a) = path_dev_ino(&tok).unwrap();
        remove_path_if_same_inode(&tok, dev_a, ino_a);
        assert!(path_dev_ino(&tok).is_none());

        fs::File::create(&tok)
            .and_then(|mut f| f.write_all(b"old-worker"))
            .unwrap();
        let pinned_old = fs::File::open(&tok).unwrap();
        let (old_dev, old_ino) = path_dev_ino(&tok).unwrap();

        let fresh = root.0.join("berth.sock.token.fresh");
        fs::File::create(&fresh)
            .and_then(|mut f| f.write_all(b"new-worker"))
            .unwrap();
        fs::rename(&fresh, &tok).unwrap();
        let (new_dev, new_ino) = path_dev_ino(&tok).unwrap();
        assert_ne!((old_dev, old_ino), (new_dev, new_ino));

        remove_path_if_same_inode(&tok, old_dev, old_ino);
        assert_eq!(fs::read_to_string(&tok).unwrap(), "new-worker");

        drop(pinned_old);
        remove_path_if_same_inode(&tok, new_dev, new_ino);
        assert!(path_dev_ino(&tok).is_none());
    }

    #[test]
    fn extract_crate_root_rs_parses_flags_and_fails_closed_on_argfiles() {
        let args: Vec<String> = [
            "rustc",
            "--crate-name",
            "demo",
            "-C",
            "opt-level=0",
            "--extern",
            "foo=/tmp/libfoo.rlib",
            "-o",
            "/tmp/out.rlib",
            "--emit=link",
            "src/lib.rs",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(extract_crate_root_rs(&args), Some(PathBuf::from("src/lib.rs")));

        let with_argfile: Vec<String> = ["rustc", "@response.txt", "src/lib.rs"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(extract_crate_root_rs(&with_argfile), None);

        let no_rs: Vec<String> = ["rustc", "--crate-name", "demo", "--print", "cfg"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(extract_crate_root_rs(&no_rs), None);

        let non_rs_input: Vec<String> = ["rustc", "input.txt"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(extract_crate_root_rs(&non_rs_input), None);
    }

    #[test]
    fn spec_stderr_has_output_allows_only_empty_unused_extern() {
        assert!(!spec_stderr_has_output(b""));
        assert!(!spec_stderr_has_output(b"  \r\n\t\n"));
        assert!(!spec_stderr_has_output(
            br#"{"$message_type":"unused_extern","lint_level":"force-warn","unused_extern_names":[]}"#
        ));
        assert!(spec_stderr_has_output(
            br#"{"$message_type":"unused_extern","lint_level":"force-warn","unused_extern_names":["foo"]}"#
        ));
        assert!(spec_stderr_has_output(
            br#"{"$message_type":"diagnostic","message":"unused variable","level":"warning"}"#
        ));
        assert!(spec_stderr_has_output(b"warning: unused variable: `x`\n"));
        assert!(spec_stderr_has_output(b"error[E0425]: cannot find value\n"));
        assert!(spec_stderr_has_output(b"[whizzler-delta] trace\n"));
    }

    #[test]
    fn clear_speculative_delta_outputs_removes_all_sidecars() {
        let dir = std::env::temp_dir().join(format!(
            "wz_clear_spec_delta_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let delta_dir = dir.join("delta");
        fs::create_dir_all(&delta_dir).unwrap();
        let rlib = dir.join("libdemo.rlib");
        let hotpatch_out = dir.join("hot.o");
        let drv_obj = driver_sidecar_path(&rlib, DRIVER_DELTA_OBJ_SUFFIX);
        let drv_roots = driver_sidecar_path(&rlib, DRIVER_DELTA_ROOTS_SUFFIX);
        let dir_obj = delta_dir.join(DELTA_OBJECT_FILENAME);
        for p in [&drv_obj, &drv_roots, &dir_obj, &hotpatch_out] {
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, b"stale").unwrap();
            assert!(p.exists());
        }
        let req = DaemonRequest {
            args: Vec::new(),
            cwd: None,
            env: HashMap::new(),
            incremental_dir: None,
            strip_incremental: None,
            prewarm: false,
            changed_files: Vec::new(),
            prune_untouched: true,
            delta_base_dir: None,
            delta_rlib: Some(rlib),
            hotpatch_base: None,
            hotpatch_out: Some(hotpatch_out.clone()),
            ram_cache_mb: None,
            reset_caches: false,
            framed: false,
        };
        clear_speculative_delta_outputs(&req, Some(&delta_dir));
        for p in [&drv_obj, &drv_roots, &dir_obj, &hotpatch_out] {
            assert!(!p.exists(), "expected {} to be removed", p.display());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_fallback_never_hits_unpruned_classifies_permanent_vs_retryable() {
        let permanent = [
            DeltaFallbackReason::SignatureChanged("fn foo".into()),
            DeltaFallbackReason::LayoutChanged("struct Bar".into()),
            DeltaFallbackReason::NoDirtyFunctions,
            DeltaFallbackReason::BaselineUnavailable("missing".into()),
            DeltaFallbackReason::BaseBinaryMissing,
            DeltaFallbackReason::BaseBinaryUnreadable("io error".into()),
        ];
        for reason in &permanent {
            assert!(
                delta_fallback_never_hits_unpruned(Some(reason)),
                "expected permanent miss `{reason:?}` to skip unpruned retry"
            );
        }

        assert!(
            !delta_fallback_never_hits_unpruned(None),
            "missing fallback reason must still retry unpruned"
        );

        let retryable = [
            DeltaFallbackReason::NewMonoItem("fn added".into()),
            DeltaFallbackReason::InlineFanoutExceeded("too many callers".into()),
            DeltaFallbackReason::SymbolNotPatchable(wz_patcher::SymbolVerifyReport {
                has_slack_segment: false,
                slack_capacity: 0,
                present: Vec::new(),
                missing: vec!["foo".into()],
                unpatchable: Vec::new(),
                unresolved_externs: Vec::new(),
            }),
            DeltaFallbackReason::UnwindTableOverflow("overflow".into()),
            DeltaFallbackReason::IrVerificationFailed("bad ir".into()),
            DeltaFallbackReason::EmitFailed("emit failed".into()),
        ];
        for reason in &retryable {
            assert!(
                !delta_fallback_never_hits_unpruned(Some(reason)),
                "expected pruning-sensitive/retryable miss `{reason:?}` to allow unpruned retry"
            );
        }
    }

    #[test]
    fn args_are_o0_handles_opt_levels_argfiles_dash_dash_and_targets() {
        let s = |items: &[&str]| -> Vec<String> { items.iter().map(|v| (*v).to_string()).collect() };
        assert!(args_are_o0(&s(&["rustc", "src/lib.rs"])));
        assert!(args_are_o0(&s(&["rustc", "-C", "opt-level=0", "src/lib.rs"])));
        assert!(args_are_o0(&s(&["rustc", "-Copt-level=2", "-Copt-level=0"])));
        assert!(!args_are_o0(&s(&["rustc", "-O", "src/lib.rs"])));
        assert!(!args_are_o0(&s(&["rustc", "-C", "opt-level=2"])));
        assert!(!args_are_o0(&s(&["rustc", "-Copt-level=3"])));
        assert!(!args_are_o0(&s(&["rustc", "-Copt-level=s"])));
        assert!(!args_are_o0(&s(&["rustc", "-C", "opt-level=z"])));
        assert!(!args_are_o0(&s(&["rustc", "-Copt-level=0", "-O"])));
        // Fails closed on response files.
        assert!(!args_are_o0(&s(&["rustc", "@args.rsp"])));
        // Stops parsing options at `--`.
        assert!(!args_are_o0(&s(&["rustc", "-O", "--", "-Copt-level=0"])));
        // Cross-targets fail closed; aarch64/arm64 targets stay eligible.
        assert!(!args_are_o0(&s(&["rustc", "--target", "x86_64-unknown-linux-gnu"])));
        assert!(!args_are_o0(&s(&["rustc", "--target=x86_64-apple-darwin"])));
        assert!(args_are_o0(&s(&["rustc", "--target", "aarch64-apple-darwin"])));
        assert!(args_are_o0(&s(&["rustc", "--target=arm64e-apple-darwin"])));
        assert!(args_are_opt_level_zero(&s(&[
            "rustc",
            "--target",
            "x86_64-unknown-linux-gnu",
            "-Copt-level=0",
        ])));
        assert!(!args_are_opt_level_zero(&s(&["rustc", "-Copt-level=2"])));
        assert!(!args_are_opt_level_zero(&s(&["rustc", "@args.rsp"])));
    }

    #[cfg(unix)]
    #[test]
    fn captured_stdio_buffered_temp_file_handles_empty_large_and_panic_restore() {
        let _stdio_guard = STDIO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        fn fd_identity(fd: libc::c_int) -> (u64, u64) {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::fstat(fd, &mut st) };
            assert_eq!(rc, 0, "fstat on fd {fd} must succeed");
            (st.st_dev as u64, st.st_ino as u64)
        }

        let orig_out_id = fd_identity(libc::STDOUT_FILENO);
        let orig_err_id = fd_identity(libc::STDERR_FILENO);

        // 1. Empty capture uses unlinked temp files with zero reader threads.
        let cap = CapturedStdio::start().expect("start buffered capture");
        assert!(cap.out_reader.is_none());
        assert!(cap.err_reader.is_none());
        assert!(cap.out_file.is_some());
        assert!(cap.err_file.is_some());
        let (_out, err) = cap.finish();
        assert!(err.is_empty());

        // 2. Output larger than typical 64 KiB pipe buffers completes without deadlock.
        let big = vec![b'B'; 256 * 1024];
        let cap = CapturedStdio::start().expect("start large buffered capture");
        io::stderr().write_all(&big).expect("write 256 KiB to stderr");
        let (_out, err) = cap.finish();
        assert_eq!(err.len(), big.len());
        assert!(err.iter().all(|&b| b == b'B'));

        // 3. Panic unwind restores original stdout/stderr FDs cleanly.
        let panicked = std::panic::catch_unwind(|| {
            let _cap = CapturedStdio::start().expect("start capture before panic");
            let _ = io::stderr().write_all(b"discarded-on-panic");
            panic!("simulated panic in buffered capture");
        });
        assert!(panicked.is_err());
        assert_eq!(fd_identity(libc::STDOUT_FILENO), orig_out_id);
        assert_eq!(fd_identity(libc::STDERR_FILENO), orig_err_id);
    }

    #[test]
    fn delta_abi_cache_hits_when_quiesced_and_invalidates_on_change() {
        use rustc_codegen_whizzler_v2::delta_compile::{
            BaselineArtifact, DELTA_ABI_SCHEMA_VERSION,
        };

        fn make_fp(crate_name: &str, artifact_hash: &str) -> DeltaAbiFingerprint {
            let items = BTreeMap::new();
            let body_hashes = BTreeMap::new();
            let inline_dependents = BTreeMap::new();
            let source_files = BTreeMap::new();
            let inline_callee_files = std::collections::BTreeSet::new();
            let target_triple = "aarch64-apple-darwin".to_string();
            let crate_abi_hash = DeltaAbiFingerprint::compute_crate_abi_hash(
                DELTA_ABI_SCHEMA_VERSION,
                crate_name,
                &target_triple,
                &items,
            );
            let source_files_hash = DeltaAbiFingerprint::compute_source_files_hash(
                &source_files,
                &inline_callee_files,
            );
            DeltaAbiFingerprint {
                schema_version: DELTA_ABI_SCHEMA_VERSION,
                crate_name: crate_name.to_string(),
                target_triple,
                crate_abi_hash,
                items,
                body_hashes,
                inline_dependents,
                source_files,
                inline_callee_files,
                source_files_hash,
                artifacts: vec![BaselineArtifact {
                    path: PathBuf::from("/ws/target/libdemo.rlib"),
                    size: 42,
                    blake3: artifact_hash.to_string(),
                }],
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "wz_delta_abi_cache_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let p1 = dir.join("one.whizzler-abi");
        let p2 = dir.join("two.whizzler-abi");
        let p3 = dir.join("three.whizzler-abi");

        make_fp("crate_one", "aa11").save_to_path(&p1).expect("save p1");
        make_fp("crate_two", "bb22").save_to_path(&p2).expect("save p2");
        make_fp("crate_three", "cc33").save_to_path(&p3).expect("save p3");

        let cache = Mutex::new(DeltaAbiCache::with_capacity(2));
        let now = SystemTime::now();
        let quiesced_now = now + Duration::from_secs(10);

        // Non-quiesced file parses cleanly without populating cache.
        let unq = load_delta_abi_cached_with_now(&cache, &p1, now).expect("unquiesced load");
        assert_eq!(unq.crate_name, "crate_one");
        assert!(cache.lock().unwrap().entries.is_empty());

        // Quiesced load populates cache; second lookup returns the exact same `Arc`.
        let first = load_delta_abi_cached_with_now(&cache, &p1, quiesced_now).expect("load 1");
        let second = load_delta_abi_cached_with_now(&cache, &p1, quiesced_now).expect("load 2");
        assert!(Arc::ptr_eq(&first, &second));

        // Overwriting the file invalidates the cached `Arc` immediately.
        make_fp("crate_one", "dd44").save_to_path(&p1).expect("overwrite p1");
        let updated = load_delta_abi_cached_with_now(&cache, &p1, now).expect("reload p1");
        assert!(!Arc::ptr_eq(&first, &updated));
        assert_eq!(updated.artifacts[0].blake3, "dd44");
        assert!(cache.lock().unwrap().entries.is_empty());

        // Capacity eviction drops the least-recently-used entry.
        let _ = load_delta_abi_cached_with_now(&cache, &p1, quiesced_now).expect("cache p1");
        let _ = load_delta_abi_cached_with_now(&cache, &p2, quiesced_now).expect("cache p2");
        let _ = load_delta_abi_cached_with_now(&cache, &p1, quiesced_now).expect("touch p1");
        let _ = load_delta_abi_cached_with_now(&cache, &p3, quiesced_now).expect("cache p3");
        let canon1 = fs::canonicalize(&p1).expect("canon p1");
        let canon2 = fs::canonicalize(&p2).expect("canon p2");
        let canon3 = fs::canonicalize(&p3).expect("canon p3");
        {
            let guard = cache.lock().unwrap();
            assert_eq!(guard.entries.len(), 2);
            assert!(guard.entries.contains_key(&canon1));
            assert!(!guard.entries.contains_key(&canon2));
            assert!(guard.entries.contains_key(&canon3));
        }

        // Removing a file evicts it from the cache and fails closed.
        fs::remove_file(&p3).expect("remove p3");
        assert!(load_delta_abi_cached_with_now(&cache, &p3, quiesced_now).is_err());
        assert!(!cache.lock().unwrap().entries.contains_key(&canon3));

        // Clearing drops all remaining entries.
        cache.lock().unwrap().clear();
        assert!(cache.lock().unwrap().entries.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn should_disable_mimalloc_arenas_respects_ram_and_env() {
        let gib_16 = Some(16 * 1024 * 1024 * 1024);
        let gib_32 = Some(32 * 1024 * 1024 * 1024);
        let gib_8 = Some(8 * 1024 * 1024 * 1024);

        // Unset on >= 16 GiB keeps arenas enabled; < 16 GiB or unknown disables them.
        assert!(!should_disable_mimalloc_arenas(gib_16, None, None));
        assert!(!should_disable_mimalloc_arenas(gib_32, None, None));
        assert!(should_disable_mimalloc_arenas(gib_8, None, None));
        assert!(should_disable_mimalloc_arenas(None, None, None));

        // Explicit disable overrides >= 16 GiB RAM.
        assert!(should_disable_mimalloc_arenas(gib_32, Some("0"), None));
        assert!(should_disable_mimalloc_arenas(gib_32, Some(" 0 "), None));
        assert!(should_disable_mimalloc_arenas(gib_32, None, Some("1")));
        assert!(should_disable_mimalloc_arenas(gib_32, None, Some("true")));

        // Explicit enable overrides < 16 GiB RAM (lets mimalloc honor the user setting).
        assert!(!should_disable_mimalloc_arenas(
            gib_8,
            Some("1048576"),
            None
        ));
        assert!(!should_disable_mimalloc_arenas(gib_8, None, Some("0")));
    }

    #[test]
    fn args_have_incremental_detects_active_flags_before_double_dash() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        assert!(!args_have_incremental(&s(&["rustc", "src/lib.rs"])));
        assert!(!args_have_incremental(&s(&[
            "rustc",
            "-C",
            "incremental=",
            "src/lib.rs",
        ])));
        assert!(!args_have_incremental(&s(&[
            "rustc",
            "-Cincremental=",
            "src/lib.rs",
        ])));
        assert!(!args_have_incremental(&s(&[
            "rustc",
            "src/lib.rs",
            "--",
            "-C",
            "incremental=/tmp/inc",
        ])));
        assert!(args_have_incremental(&s(&[
            "rustc",
            "-C",
            "incremental=/tmp/inc",
            "src/lib.rs",
        ])));
        assert!(args_have_incremental(&s(&[
            "rustc",
            "-Cincremental=/tmp/inc",
            "src/lib.rs",
        ])));
    }
}
