//! Zero-dependency in-process hardware counter and peak RSS capture for Rust harnesses.
//!
//! Included via `#[path = ".../hw_counters.rs"] mod hw_counters;` so neither Cargo crates
//! (`bench/systems100`) nor standalone `rustc` drivers (`bench/assembly/driver.rs`) need extra
//! dependencies or `Cargo.lock` changes.
//!
//! Supported platforms:
//! - macOS: unprivileged `proc_pid_rusage(RUSAGE_INFO_V4)` for per-interval retired instructions
//!   and CPU cycles, plus `getrusage(RUSAGE_SELF)` for peak RSS (`ru_maxrss` in bytes).
//! - Linux: opportunistic `perf_event_open` (`PERF_TYPE_HARDWARE` instructions & cycles, user-space)
//!   with graceful `None` fallback when restricted, plus `getrusage(RUSAGE_SELF)` (`ru_maxrss * 1024`).
//! - Windows: `QueryProcessCycleTime` + `K32GetProcessMemoryInfo` (`PeakWorkingSetSize`);
//!   retired instructions are `None` unprivileged.

#![allow(dead_code)]

#[derive(Clone, Copy, Debug, Default)]
pub struct CounterSnapshot {
    pub instructions: Option<u64>,
    pub cycles: Option<u64>,
    pub peak_rss_bytes: Option<u64>,
    pub source: &'static str,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CounterAccumulator {
    instructions: Option<u64>,
    cycles: Option<u64>,
    peak_rss_bytes: Option<u64>,
    source: &'static str,
}

impl CounterAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulate additive counters (`instructions`, `cycles`) and take max `peak_rss_bytes`.
    pub fn add(&mut self, snap: CounterSnapshot) {
        if let Some(i) = snap.instructions {
            self.instructions = Some(self.instructions.unwrap_or(0).saturating_add(i));
        }
        if let Some(c) = snap.cycles {
            self.cycles = Some(self.cycles.unwrap_or(0).saturating_add(c));
        }
        if let Some(r) = snap.peak_rss_bytes {
            self.peak_rss_bytes = Some(self.peak_rss_bytes.map_or(r, |cur| cur.max(r)));
        }
        if !snap.source.is_empty() {
            self.source = snap.source;
        }
    }

    pub fn finish(self) -> CounterSnapshot {
        CounterSnapshot {
            instructions: self.instructions,
            cycles: self.cycles,
            peak_rss_bytes: self.peak_rss_bytes.or_else(current_peak_rss_bytes),
            source: if self.source.is_empty() {
                "unavailable"
            } else {
                self.source
            },
        }
    }
}

pub fn format_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

// ---------------------------------------------------------------------------
// macOS implementation (`proc_pid_rusage` + `getrusage`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod imp {
    use super::CounterSnapshot;

    const RUSAGE_SELF: i32 = 0;
    const RUSAGE_INFO_V4: i32 = 4;

    // Verified against macOS SDK `<sys/resource.h>`:
    // sizeof(struct rusage_info_v4) == 296; ri_instructions @ 248 (u[29]), ri_cycles @ 256 (u[30]).
    #[repr(C)]
    struct RusageInfoV4 {
        ri_uuid: [u8; 16],
        u: [u64; 35],
    }

    // Verified against macOS SDK `<sys/resource.h>`:
    // sizeof(struct rusage) == 144; ru_maxrss @ 32 (bytes on macOS).
    #[repr(C)]
    struct Rusage {
        ru_utime_sec: i64,
        ru_utime_usec: i64,
        ru_stime_sec: i64,
        ru_stime_usec: i64,
        ru_maxrss: i64,
        ru_rest: [i64; 13],
    }

    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    fn read_rusage_info() -> Option<(u64, u64)> {
        let mut buf = RusageInfoV4 {
            ri_uuid: [0; 16],
            u: [0; 35],
        };
        let rc = unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, &mut buf) };
        if rc == 0 {
            Some((buf.u[29], buf.u[30]))
        } else {
            None
        }
    }

    pub fn current_peak_rss_bytes() -> Option<u64> {
        let mut ru: Rusage = unsafe { std::mem::zeroed() };
        let rc = unsafe { getrusage(RUSAGE_SELF, &mut ru) };
        if rc == 0 && ru.ru_maxrss > 0 {
            Some(ru.ru_maxrss as u64)
        } else {
            None
        }
    }

    pub struct CounterGuard {
        start: Option<(u64, u64)>,
    }

    impl CounterGuard {
        pub fn start() -> Self {
            Self {
                start: read_rusage_info(),
            }
        }

        pub fn stop(self) -> CounterSnapshot {
            let end = read_rusage_info();
            let (instructions, cycles) = match (self.start, end) {
                (Some((si, sc)), Some((ei, ec))) => {
                    (Some(ei.saturating_sub(si)), Some(ec.saturating_sub(sc)))
                }
                _ => (None, None),
            };
            CounterSnapshot {
                instructions,
                cycles,
                peak_rss_bytes: current_peak_rss_bytes(),
                source: if instructions.is_some() || cycles.is_some() {
                    "in_process_macos"
                } else {
                    "in_process_macos_rusage"
                },
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linux implementation (`perf_event_open` + `getrusage`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod imp {
    use super::CounterSnapshot;

    const RUSAGE_SELF: i32 = 0;
    const PERF_EVENT_IOC_ENABLE: u64 = 0x2400;
    const PERF_EVENT_IOC_DISABLE: u64 = 0x2401;
    const PERF_EVENT_IOC_RESET: u64 = 0x2403;

    #[cfg(target_arch = "x86_64")]
    const SYS_PERF_EVENT_OPEN: i64 = 298;
    #[cfg(target_arch = "aarch64")]
    const SYS_PERF_EVENT_OPEN: i64 = 241;

    #[repr(C)]
    struct Rusage {
        ru_utime_sec: i64,
        ru_utime_usec: i64,
        ru_stime_sec: i64,
        ru_stime_usec: i64,
        ru_maxrss: i64,
        ru_rest: [i64; 13],
    }

    #[repr(C)]
    struct PerfEventAttr {
        ty: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        config1: u64,
        config2: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        reserved_2: u16,
        aux_sample_size: u32,
        reserved_3: u32,
        sig_data: u64,
        config3: u64,
    }

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        fn syscall(num: i64, ...) -> i64;
        fn ioctl(fd: i32, request: u64, ...) -> i32;
        fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn open_hw_counter(config: u64) -> Option<i32> {
        let mut attr: PerfEventAttr = unsafe { std::mem::zeroed() };
        attr.ty = 0; // PERF_TYPE_HARDWARE
        attr.size = std::mem::size_of::<PerfEventAttr>() as u32;
        attr.config = config;
        // disabled (0) | inherit (1) | exclude_kernel (5) | exclude_hv (6)
        attr.flags = (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6);
        let fd = unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                &attr as *const PerfEventAttr,
                0i64,
                -1i64,
                -1i64,
                0u64,
            )
        };
        if fd >= 0 {
            let fd = fd as i32;
            unsafe {
                ioctl(fd, PERF_EVENT_IOC_RESET, 0i32);
                ioctl(fd, PERF_EVENT_IOC_ENABLE, 0i32);
            }
            Some(fd)
        } else {
            None
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn open_hw_counter(_config: u64) -> Option<i32> {
        None
    }

    fn stop_and_read(fd: Option<i32>) -> Option<u64> {
        let fd = fd?;
        let mut val: u64 = 0;
        let n = unsafe {
            ioctl(fd, PERF_EVENT_IOC_DISABLE, 0i32);
            let n = read(fd, (&mut val as *mut u64).cast::<u8>(), 8);
            close(fd);
            n
        };
        if n == 8 { Some(val) } else { None }
    }

    pub fn current_peak_rss_bytes() -> Option<u64> {
        let mut ru: Rusage = unsafe { std::mem::zeroed() };
        let rc = unsafe { getrusage(RUSAGE_SELF, &mut ru) };
        if rc == 0 && ru.ru_maxrss > 0 {
            Some((ru.ru_maxrss as u64).saturating_mul(1024))
        } else {
            None
        }
    }

    pub struct CounterGuard {
        fd_insns: Option<i32>,
        fd_cycles: Option<i32>,
    }

    impl CounterGuard {
        pub fn start() -> Self {
            Self {
                fd_insns: open_hw_counter(1),  // PERF_COUNT_HW_INSTRUCTIONS
                fd_cycles: open_hw_counter(0), // PERF_COUNT_HW_CPU_CYCLES
            }
        }

        pub fn stop(self) -> CounterSnapshot {
            let instructions = stop_and_read(self.fd_insns);
            let cycles = stop_and_read(self.fd_cycles);
            CounterSnapshot {
                instructions,
                cycles,
                peak_rss_bytes: current_peak_rss_bytes(),
                source: if instructions.is_some() || cycles.is_some() {
                    "in_process_linux_perf"
                } else {
                    "in_process_linux_rusage"
                },
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Windows implementation (`QueryProcessCycleTime` + `K32GetProcessMemoryInfo`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod imp {
    use super::CounterSnapshot;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn QueryProcessCycleTime(process: *mut core::ffi::c_void, cycle_time: *mut u64) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            pmc: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    fn read_cycles() -> Option<u64> {
        let mut cyc = 0u64;
        let ok = unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut cyc) };
        if ok != 0 { Some(cyc) } else { None }
    }

    pub fn current_peak_rss_bytes() -> Option<u64> {
        let mut pmc: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok != 0 {
            Some(pmc.peak_working_set_size as u64)
        } else {
            None
        }
    }

    pub struct CounterGuard {
        start_cycles: Option<u64>,
    }

    impl CounterGuard {
        pub fn start() -> Self {
            Self {
                start_cycles: read_cycles(),
            }
        }

        pub fn stop(self) -> CounterSnapshot {
            let cycles = match (self.start_cycles, read_cycles()) {
                (Some(s), Some(e)) => Some(e.saturating_sub(s)),
                _ => None,
            };
            CounterSnapshot {
                instructions: None,
                cycles,
                peak_rss_bytes: current_peak_rss_bytes(),
                source: "in_process_win32",
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fallback implementation for other targets
// ---------------------------------------------------------------------------

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
mod imp {
    use super::CounterSnapshot;

    pub fn current_peak_rss_bytes() -> Option<u64> {
        None
    }

    pub struct CounterGuard;

    impl CounterGuard {
        pub fn start() -> Self {
            Self
        }

        pub fn stop(self) -> CounterSnapshot {
            CounterSnapshot {
                instructions: None,
                cycles: None,
                peak_rss_bytes: None,
                source: "unavailable",
            }
        }
    }
}

pub use imp::{CounterGuard, current_peak_rss_bytes};
