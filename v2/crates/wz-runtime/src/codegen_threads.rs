//! Dynamic intra-module thread-budget coordination for Whizzler v2.
//!
//! Coordinates per-module optimization and backend parallelism across concurrent
//! compiler processes without external dependencies:
//! - Explicit `WHIZZLER_CODEGEN_THREADS` override (`1` disables intra-module parallelism).
//! - Driver-enforced `__WHIZZLER_BACKEND_THREADS` cap (`1` on quiet/battery profiles; `0` = uncapped).
//! - POSIX jobserver tokens shared fairly across CGUs, with full solo bursts.
//! - Fallback token leasing via non-blocking OS file locks (`std::fs::File::try_lock`)
//!   under `<__WHIZZLER_SLOT_DIR>/cg-tokens/<NN>.lock`, so concurrent Cargo jobs and multi-CGU
//!   workers stay bounded by `token_cap` while solo crates and tail CGUs can burst across all
//!   idle cores up to `base_budget`.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd as OwnedFifoFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const ENV_CODEGEN_THREADS: &str = "WHIZZLER_CODEGEN_THREADS";
const ENV_BACKEND_THREADS: &str = "__WHIZZLER_BACKEND_THREADS";
const ENV_CPU_LLVM: &str = "__WHIZZLER_CPU_LLVM";
const ENV_SLOT_DIR: &str = "__WHIZZLER_SLOT_DIR";
const ENV_SLOT_COUNT: &str = "__WHIZZLER_SLOT_COUNT";
const ENV_CARGO_MAKEFLAGS: &str = "CARGO_MAKEFLAGS";
const ENV_MAKEFLAGS: &str = "MAKEFLAGS";

const TOKEN_SUBDIR: &str = "cg-tokens";
const LANES_SUBDIR: &str = "lanes";
/// Cap for multi-CGU direct `rustc` runs when no dynamic `cg-tokens` directory is configured.
const MAX_DIRECT_MULTI_CGU_THREADS: usize = 8;

/// Monotonic per-process counter mixed into the lock-scan seed so concurrent CGU threads
/// inside the same `rustc` process probe different `cg-tokens` indices first.
static ACQUIRE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Active thread budget lease for one codegen unit (optimization + machine codegen).
///
/// Any POSIX Cargo/GNU Make jobserver tokens or cross-process file-lock tokens
/// (`<__WHIZZLER_SLOT_DIR>/cg-tokens`) acquired for this module are held for the
/// lifetime of this guard and automatically released on drop.
#[derive(Debug)]
pub struct ThreadLease {
    threads: usize,
    _locks: Vec<File>,
    #[cfg(unix)]
    _jobserver: Option<PosixJobserverLease>,
    _permits: Option<PoolPermits>,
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
            #[cfg(unix)]
            _jobserver: None,
            _permits: None,
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Debug)]
struct PosixJobserver {
    read_fd: libc::c_int,
    write_fd: libc::c_int,
    // Inherited pipe descriptors are borrowed. Only the private FIFO is owned.
    fifo: Option<Arc<OwnedFifoFd>>,
    // Cross-process lock path used to serialize temporary O_NONBLOCK toggles on legacy pipes.
    pipe_lock_path: Option<PathBuf>,
}

#[cfg(unix)]
#[derive(Debug)]
struct PosixJobserverLease {
    server: PosixJobserver,
    tokens: Vec<u8>,
}

#[cfg(unix)]
impl Drop for PosixJobserverLease {
    fn drop(&mut self) {
        write_tokens_back(self.server.write_fd, &self.tokens);
    }
}

#[cfg(unix)]
fn write_tokens_back(fd: libc::c_int, mut tokens: &[u8]) {
    use std::io::Write;

    while !tokens.is_empty() {
        // SAFETY: the slice stays readable for the duration of the write.
        let n = unsafe { libc::write(fd, tokens.as_ptr().cast(), tokens.len()) };
        if n > 0 {
            tokens = &tokens[n as usize..];
            continue;
        }
        let err = if n == 0 {
            std::io::ErrorKind::WriteZero.into()
        } else {
            std::io::Error::last_os_error()
        };
        match err.kind() {
            std::io::ErrorKind::Interrupted => continue,
            std::io::ErrorKind::WouldBlock => {
                // Wait for pipe/FIFO write space instead of abandoning tokens.
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLOUT,
                    revents: 0,
                };
                // SAFETY: pfd is one valid pollfd struct.
                let ready = unsafe { libc::poll(&mut pfd, 1, 100) };
                if ready > 0
                    && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                {
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "whizzler: jobserver closed while returning {} token(s)",
                        tokens.len()
                    );
                    break;
                }
            }
            _ => {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "whizzler: failed to return {} jobserver token(s): {err}",
                    tokens.len()
                );
                break;
            }
        }
    }
}

#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq)]
enum PosixJobserverAuth {
    Pipe { read_fd: libc::c_int, write_fd: libc::c_int },
    Fifo(PathBuf),
}

#[cfg(unix)]
fn parse_jobserver_auth(makeflags: &str) -> Option<PosixJobserverAuth> {
    let mut found: Option<PosixJobserverAuth> = None;
    for part in makeflags.split_whitespace() {
        let value = part
            .strip_prefix("--jobserver-auth=")
            .or_else(|| part.strip_prefix("--jobserver-fds="));
        let Some(val) = value else {
            continue;
        };
        if let Some(fifo_path) = val.strip_prefix("fifo:") {
            if !fifo_path.is_empty() {
                found = Some(PosixJobserverAuth::Fifo(PathBuf::from(fifo_path)));
            }
            continue;
        }
        if let Some((r_str, w_str)) = val.split_once(',')
            && let (Ok(read_fd), Ok(write_fd)) =
                (r_str.parse::<libc::c_int>(), w_str.parse::<libc::c_int>())
            && read_fd >= 0
            && write_fd >= 0
        {
            found = Some(PosixJobserverAuth::Pipe { read_fd, write_fd });
        }
    }
    found
}

#[cfg(unix)]
fn open_jobserver(auth: PosixJobserverAuth, slot_dir: Option<&Path>) -> Option<PosixJobserver> {
    use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};

    match auth {
        PosixJobserverAuth::Fifo(path) => {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(path)
                .ok()?;
            if !file.metadata().ok()?.file_type().is_fifo() {
                return None;
            }
            let fd = file.as_raw_fd();
            Some(PosixJobserver {
                read_fd: fd,
                write_fd: fd,
                fifo: Some(Arc::new(file.into())),
                pipe_lock_path: None,
            })
        }
        PosixJobserverAuth::Pipe { read_fd, write_fd } => {
            // Validate both FDs are open and have compatible access modes before touching them.
            // SAFETY: `fcntl(F_GETFD / F_GETFL)` has no side effects on valid or invalid FDs.
            let r_fl = unsafe { libc::fcntl(read_fd, libc::F_GETFL) };
            let w_fl = unsafe { libc::fcntl(write_fd, libc::F_GETFL) };
            if r_fl < 0 || w_fl < 0 {
                return None;
            }
            let r_acc = r_fl & libc::O_ACCMODE;
            let w_acc = w_fl & libc::O_ACCMODE;
            if (r_acc != libc::O_RDONLY && r_acc != libc::O_RDWR)
                || (w_acc != libc::O_WRONLY && w_acc != libc::O_RDWR)
            {
                return None;
            }
            Some(PosixJobserver {
                read_fd,
                write_fd,
                fifo: None,
                pipe_lock_path: pipe_lock_path_for_fd(read_fd, slot_dir),
            })
        }
    }
}

#[cfg(unix)]
fn pipe_lock_path_for_fd(read_fd: libc::c_int, slot_dir: Option<&Path>) -> Option<PathBuf> {
    slot_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(|dir| dir.join("jobserver-pipe.lock"))
        .or_else(|| {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            // SAFETY: caller validated read_fd via F_GETFL.
            if unsafe { libc::fstat(read_fd, &mut st) } == 0 {
                Some(std::env::temp_dir().join(format!(
                    "whizzler-jobserver-pipe-{}-{}.lock",
                    st.st_dev, st.st_ino
                )))
            } else {
                None
            }
        })
}

#[cfg(unix)]
fn set_pipe_flags(fd: libc::c_int, flags: libc::c_int) -> std::io::Result<()> {
    loop {
        // SAFETY: F_SETFL takes integer flags on the inherited read descriptor.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags) } >= 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(unix)]
impl PosixJobserver {
    fn read_tokens(&self, limit: usize) -> Vec<u8> {
        use std::sync::Mutex;

        static PIPE_MUTEX: Mutex<()> = Mutex::new(());
        let fd = self.read_fd;
        // Bound allocation even for an arbitrarily large caller-supplied reserve.
        let mut tokens = Vec::with_capacity(limit.min(256));
        let read_available = |tokens: &mut Vec<u8>| {
            let mut buf = [0u8; 256];
            while tokens.len() < limit {
                let len = (limit - tokens.len()).min(buf.len());
                // SAFETY: buf has space for len bytes and fd is nonblocking.
                let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), len) };
                if n > 0 {
                    tokens.extend_from_slice(&buf[..n as usize]);
                    if (n as usize) < len {
                        break;
                    }
                } else if n == 0
                    || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
                {
                    break;
                }
            }
        };
        if self.fifo.is_some() {
            read_available(&mut tokens);
            return tokens;
        }

        let _guard = PIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // Always serialize inherited-pipe O_NONBLOCK queries/toggles across sibling
        // processes before reading flags; fail safe to 0 extra tokens if locking fails.
        let Some(lock_path) = self.pipe_lock_path.as_ref() else {
            return tokens;
        };
        let Ok(lock_file) = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)
        else {
            return tokens;
        };
        if lock_file.lock().is_err() {
            return tokens;
        }
        let _cross_proc_lock = lock_file;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: pfd is one valid pollfd. Avoid changing shared flags on an empty pipe.
        if unsafe { libc::poll(&mut pfd, 1, 0) } <= 0 || pfd.revents & libc::POLLIN == 0 {
            return tokens;
        }
        // SAFETY: F_GETFL only queries the inherited descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return tokens;
        }
        let need_restore = flags & libc::O_NONBLOCK == 0;
        if need_restore && set_pipe_flags(fd, flags | libc::O_NONBLOCK).is_err() {
            return tokens;
        }
        // Single-shot read (up to 256 bytes) prevents looping into a blocking second read
        // if an external non-Whizzler process toggles O_NONBLOCK concurrently.
        let mut buf = [0u8; 256];
        let want = limit.min(buf.len());
        loop {
            // SAFETY: buf has space for want bytes and fd is nonblocking.
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), want) };
            if n > 0 {
                tokens.extend_from_slice(&buf[..n as usize]);
                break;
            }
            if n == 0
                || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
            {
                break;
            }
        }
        if need_restore
            && let Err(err) = set_pipe_flags(fd, flags)
        {
            eprintln!("whizzler: cannot restore jobserver pipe flags: {err}");
        }
        tokens
    }

    fn acquire(&self, extra: usize, reserve: usize) -> ThreadLease {
        let mut tokens = self.read_tokens(extra.saturating_add(reserve));
        let keep = tokens.len().saturating_sub(reserve).min(extra);
        write_tokens_back(self.write_fd, &tokens[keep..]);
        if keep == 0 {
            return ThreadLease::unleased(1);
        }
        tokens.truncate(keep);
        ThreadLease {
            _jobserver: Some(PosixJobserverLease {
                server: self.clone(),
                tokens,
            }),
            ..ThreadLease::unleased(keep + 1)
        }
    }
}

/// Acquires a dynamic intra-module thread budget for a crate using `cgu_count` codegen units.
///
/// Precedence:
/// 1. `WHIZZLER_CODEGEN_THREADS` (if set to an integer `>= 1`): exact thread count, no token locks.
/// 2. `__WHIZZLER_BACKEND_THREADS` (if set to an integer `> 0`): exact thread count, no token locks.
/// 3. Dynamic budget from `__WHIZZLER_CPU_LLVM` (falling back to `std::thread::available_parallelism`):
///    - A POSIX jobserver divides its cap across CGUs, allowing a solo CGU the full cap.
///    - When `<__WHIZZLER_SLOT_DIR>/cg-tokens` is configured, each CGU can use `base_budget`
///      bounded by non-blocking file-lock tokens (`token_cap`), so concurrent CGUs/jobs stay bounded
///      while solo crates and tail CGUs immediately burst across all idle cores.
///    - Without `__WHIZZLER_SLOT_DIR` (direct `rustc`), `cgu_count <= 1` uses `base_budget` and
///      `cgu_count > 1` scales by `(base_budget / cgu_count).clamp(1, 8)`.
pub fn acquire_module_threads(cgu_count: usize) -> ThreadLease {
    acquire_module_threads_bounded(cgu_count, usize::MAX, 0)
}

/// Limit total threads (including the caller) and leave the requested number of
/// tokens available to other clients of the jobserver or file-lock pool.
pub fn acquire_module_threads_bounded(
    cgu_count: usize,
    max_threads: usize,
    reserve_headroom: usize,
) -> ThreadLease {
    if max_threads <= 1 {
        return ThreadLease::unleased(1);
    }
    Budget::resolve(&BudgetEnv::from_process(), cgu_count).acquire(
        max_threads,
        reserve_headroom,
        next_seed(),
    )
}

fn next_seed() -> u64 {
    let seq = ACQUIRE_SEQ.fetch_add(1, Ordering::Relaxed);
    (u64::from(std::process::id()) << 32) ^ seq
}

#[derive(Debug, Default)]
struct BudgetEnv {
    codegen_threads: Option<String>,
    backend_threads: Option<String>,
    cpu_llvm: Option<String>,
    slot_dir: Option<PathBuf>,
    slot_count: Option<String>,
    #[cfg_attr(not(unix), allow(dead_code))]
    makeflags: Option<String>,
    available_parallelism: Option<usize>,
}

impl BudgetEnv {
    fn from_process() -> Self {
        let slot_dir = std::env::var_os(ENV_SLOT_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let makeflags =
            read_nonempty_var(ENV_CARGO_MAKEFLAGS).or_else(|| read_nonempty_var(ENV_MAKEFLAGS));
        Self {
            codegen_threads: read_nonempty_var(ENV_CODEGEN_THREADS),
            backend_threads: read_nonempty_var(ENV_BACKEND_THREADS),
            cpu_llvm: read_nonempty_var(ENV_CPU_LLVM),
            slot_dir,
            slot_count: read_nonempty_var(ENV_SLOT_COUNT),
            makeflags,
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

#[cfg(test)]
fn acquire_module_threads_with_env(
    cgu_count: usize,
    env: &BudgetEnv,
    pid_seed: u64,
) -> ThreadLease {
    Budget::resolve(env, cgu_count).acquire(usize::MAX, 0, pid_seed)
}

#[derive(Debug)]
enum TokenSource {
    Local,
    #[cfg(unix)]
    Jobserver(PosixJobserver),
    Slots {
        dir: PathBuf,
        cgu_floor: usize,
    },
}

#[derive(Debug)]
struct Budget {
    max_threads: usize,
    source: TokenSource,
}

impl Budget {
    fn local(max_threads: usize) -> Self {
        Self {
            max_threads,
            source: TokenSource::Local,
        }
    }

    fn resolve(env: &BudgetEnv, cgu_count: usize) -> Self {
        if let Some(n) = parse_positive_usize(env.codegen_threads.as_deref())
            .or_else(|| parse_positive_usize(env.backend_threads.as_deref()))
        {
            return Self::local(n);
        }
        let base = parse_positive_usize(env.cpu_llvm.as_deref())
            .or(env.available_parallelism)
            .unwrap_or(1)
            .max(1);
        let cap = parse_positive_usize(env.slot_count.as_deref())
            .unwrap_or(base)
            .min(base);
        let cgu_floor = cgu_count.max(1);

        #[cfg(unix)]
        if let Some(auth) = env.makeflags.as_deref().and_then(parse_jobserver_auth) {
            // No descriptor opens, flag changes or token reads on a saturated crate.
            if cgu_floor >= cap {
                return Self::local(1);
            }
            if let Some(server) = open_jobserver(auth, env.slot_dir.as_deref()) {
                return Self {
                    max_threads: cap / cgu_floor,
                    source: TokenSource::Jobserver(server),
                };
            }
        }

        if let Some(dir) = env.slot_dir.as_ref().filter(|p| !p.as_os_str().is_empty()) {
            return Self {
                max_threads: cap,
                source: TokenSource::Slots {
                    dir: dir.clone(),
                    cgu_floor,
                },
            };
        }
        Self::local(if cgu_floor == 1 {
            base
        } else {
            (base / cgu_floor).clamp(1, MAX_DIRECT_MULTI_CGU_THREADS)
        })
    }

    fn acquire(&self, limit: usize, reserve: usize, seed: u64) -> ThreadLease {
        let extra = limit.min(self.max_threads).saturating_sub(1);
        if extra == 0 {
            return ThreadLease::unleased(1);
        }
        match &self.source {
            TokenSource::Local => ThreadLease::unleased(extra + 1),
            #[cfg(unix)]
            TokenSource::Jobserver(server) => server.acquire(extra, reserve),
            TokenSource::Slots { dir, cgu_floor } => {
                let cap = self.max_threads;
                if *cgu_floor >= cap {
                    return ThreadLease::unleased(1);
                }
                let active = count_active_lanes(dir, cap).max(*cgu_floor);
                // Preserve the full shared lock namespace for a solo lane.
                let headroom = if active == 1 { cap } else { cap - active };
                if headroom <= reserve {
                    return ThreadLease::unleased(1);
                }
                acquire_slot_tokens(dir, headroom, extra, reserve, seed)
            }
        }
    }
}

/// Reusable per-crate budget. The caller occupies one implicit thread.
#[derive(Debug)]
pub struct WorkerTokenPool {
    budget: Budget,
    reserve: AtomicUsize,
    available: Arc<AtomicUsize>,
}

/// Keeps one extra worker's permit and any cross-process token until drop.
#[derive(Debug)]
#[must_use]
pub struct WorkerToken {
    _lease: ThreadLease,
}

#[derive(Debug)]
struct PoolPermits {
    available: Arc<AtomicUsize>,
    count: usize,
}

impl Drop for PoolPermits {
    fn drop(&mut self) {
        self.available.fetch_add(self.count, Ordering::Release);
    }
}

impl WorkerTokenPool {
    /// Snapshot the process budget and open any private FIFO once.
    pub fn for_process(reserve_headroom: usize) -> Self {
        Self::from_env(&BudgetEnv::from_process(), reserve_headroom)
    }

    fn from_env(env: &BudgetEnv, reserve: usize) -> Self {
        let budget = Budget::resolve(env, 1);
        Self {
            available: Arc::new(AtomicUsize::new(budget.max_threads - 1)),
            budget,
            reserve: AtomicUsize::new(reserve),
        }
    }

    /// Total thread ceiling, including the caller.
    pub fn max_threads(&self) -> usize {
        self.budget.max_threads
    }

    /// Update the cross-process reserve for subsequent acquisitions.
    pub fn set_reserve_headroom(&self, reserve_headroom: usize) {
        self.reserve.store(reserve_headroom, Ordering::Release);
    }

    /// Try to lease one extra worker without waiting for capacity.
    pub fn try_acquire_one(&self) -> Option<WorkerToken> {
        let lease = self.acquire_tail_burst(2);
        (lease.threads() == 2).then_some(WorkerToken { _lease: lease })
    }

    /// Share the same ceiling with outstanding workers and other bursts.
    pub fn acquire_tail_burst(&self, max_threads: usize) -> ThreadLease {
        let wanted = max_threads.saturating_sub(1);
        let mut free = self.available.load(Ordering::Acquire);
        let claimed = loop {
            let n = free.min(wanted);
            if n == 0 {
                return ThreadLease::unleased(1);
            }
            match self.available.compare_exchange_weak(
                free,
                free - n,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break n,
                Err(current) => free = current,
            }
        };
        let mut permits = PoolPermits {
            available: Arc::clone(&self.available),
            count: claimed,
        };
        let reserve = self.reserve.load(Ordering::Acquire);
        let mut lease = self.budget.acquire(claimed + 1, reserve, next_seed());
        let granted = lease.threads() - 1;
        if granted == 0 {
            return lease;
        }
        if granted < claimed {
            self.available.fetch_add(claimed - granted, Ordering::Release);
            permits.count = granted;
        }
        lease._permits = Some(permits);
        lease
    }
}

/// Non-blocking count of currently held scheduler lane locks under `<slot_dir>/lanes/<n>.lock`.
/// Never creates files; returns at least `1` when any lane directory is absent or empty.
fn count_active_lanes(slot_dir: &Path, max_lanes: usize) -> usize {
    let lanes_dir = slot_dir.join(LANES_SUBDIR);
    let mut active = 0usize;
    for idx in 0..max_lanes {
        let path = lanes_dir.join(format!("{idx}.lock"));
        let file = match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            // claim_windows_lane holds an exclusive share_mode(0) handle.
            #[cfg(windows)]
            Err(e) if matches!(e.raw_os_error(), Some(32 | 33)) => {
                active += 1;
                continue;
            }
            Err(_) => continue,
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
    reserve: usize,
    pid_seed: u64,
) -> ThreadLease {
    let token_dir = slot_dir.join(TOKEN_SUBDIR);
    if fs::create_dir_all(&token_dir).is_err() {
        return ThreadLease::unleased(1);
    }

    let start = pid_start_offset(pid_seed, token_cap);
    let probe = extra_needed.saturating_add(reserve).min(token_cap);
    let mut locks = Vec::with_capacity(probe.min(64));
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
            if locks.len() == probe {
                break;
            }
        }
    }

    let keep = locks.len().saturating_sub(reserve).min(extra_needed);
    if keep == 0 {
        return ThreadLease::unleased(1);
    }
    locks.truncate(keep);
    ThreadLease {
        _locks: locks,
        ..ThreadLease::unleased(1 + keep)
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

    #[test]
    fn pool_overrides_and_direct_workers_share_a_local_limit() {
        fn pool_traits<T: Send + Sync + std::fmt::Debug>() {}
        fn token_traits<T: Send + 'static + std::fmt::Debug>() {}
        assert_eq!(acquire_module_threads_bounded(1, 0, 0).threads(), 1);
        pool_traits::<WorkerTokenPool>();
        token_traits::<WorkerToken>();

        let dir = TempDirGuard::new("pool-override");
        let mut env = BudgetEnv {
            codegen_threads: Some("4".into()),
            backend_threads: Some("1".into()),
            cpu_llvm: Some("6".into()),
            slot_dir: Some(dir.path.clone()),
            ..Default::default()
        };
        let pool = WorkerTokenPool::from_env(&env, 10);
        assert_eq!(pool.max_threads(), 4);
        let worker = pool.try_acquire_one().unwrap();
        let burst = pool.acquire_tail_burst(10);
        assert_eq!(burst.threads(), 3);
        assert!(pool.try_acquire_one().is_none());
        std::thread::spawn(move || drop(worker)).join().unwrap();
        assert_eq!(pool.acquire_tail_burst(10).threads(), 2);
        drop(burst);
        assert_eq!(pool.acquire_tail_burst(10).threads(), 4);

        env.codegen_threads = None;
        let quiet = WorkerTokenPool::from_env(&env, 0);
        assert_eq!(quiet.max_threads(), 1);
        assert!(quiet.try_acquire_one().is_none());
        assert_eq!(quiet.acquire_tail_burst(10).threads(), 1);
        assert!(!dir.path.join(TOKEN_SUBDIR).exists());

        env.backend_threads = Some("0".into());
        env.slot_dir = None;
        let direct = WorkerTokenPool::from_env(&env, 0);
        assert_eq!(direct.max_threads(), 6);
        assert_eq!(direct.acquire_tail_burst(0).threads(), 1);
        assert_eq!(direct.acquire_tail_burst(10).threads(), 6);
    }

    #[test]
    fn pool_reserves_free_file_locks_and_observes_active_lanes() {
        let dir = TempDirGuard::new("pool-slots");
        let env = BudgetEnv {
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("5".into()),
            cpu_llvm: Some("8".into()),
            ..Default::default()
        };
        let lanes = dir.path.join(LANES_SUBDIR);
        fs::create_dir_all(&lanes).unwrap();
        let mut held = Vec::new();
        for i in 0..2 {
            let mut opts = OpenOptions::new();
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                opts.share_mode(0);
            }
            let file = opts
                .create_new(true)
                .read(true)
                .write(true)
                .open(lanes.join(format!("{i}.lock")))
                .unwrap();
            #[cfg(not(windows))]
            file.try_lock().unwrap();
            held.push(file);
        }
        assert_eq!(count_active_lanes(&dir.path, 5), 2);
        let pool = WorkerTokenPool::from_env(&env, 2);
        assert_eq!(pool.max_threads(), 5);
        let token = pool.try_acquire_one().unwrap();
        assert!(pool.try_acquire_one().is_none());
        assert_eq!(pool.acquire_tail_burst(5).threads(), 1);
        let peer = WorkerTokenPool::from_env(&env, 0);
        assert_eq!(peer.acquire_tail_burst(5).threads(), 3);
        pool.set_reserve_headroom(1);
        assert_eq!(pool.acquire_tail_burst(5).threads(), 2);
        drop(token);
        assert_eq!(pool.acquire_tail_burst(5).threads(), 3);
        drop(held);
        assert_eq!(pool.acquire_tail_burst(5).threads(), 5);
    }

    #[cfg(unix)]
    fn check_jobserver_bounds(flags: &str, read_fd: libc::c_int, write_fd: libc::c_int) {
        let env = BudgetEnv {
            cpu_llvm: Some("16".into()),
            slot_count: Some("14".into()),
            makeflags: Some(flags.into()),
            ..Default::default()
        };
        let anchor = PosixJobserver {
            read_fd,
            write_fd,
            fifo: None,
            pipe_lock_path: pipe_lock_path_for_fd(read_fd, None),
        };
        let unlocked = PosixJobserver {
            read_fd,
            write_fd,
            fifo: None,
            pipe_lock_path: None,
        };
        // SAFETY: the test owns the anchor throughout this check.
        let original = unsafe { libc::fcntl(read_fd, libc::F_GETFL) };
        write_tokens_back(write_fd, b"abcdefghijklm");
        assert!(
            unlocked.read_tokens(1).is_empty(),
            "inherited pipe without cross-process lock must fail safe"
        );
        for n in [14, 16] {
            assert_eq!(acquire_module_threads_with_env(n, &env, 1).threads(), 1);
        }
        let share = acquire_module_threads_with_env(4, &env, 2);
        assert_eq!(share.threads(), 3);
        assert_eq!(anchor.read_tokens(14), b"cdefghijklm");
        drop(share);
        write_tokens_back(write_fd, b"cdefghijklm");
        let solo = acquire_module_threads_with_env(1, &env, 3);
        assert_eq!(solo.threads(), 14);
        assert!(anchor.read_tokens(1).is_empty());
        drop(solo);
        assert_eq!(anchor.read_tokens(14), b"abcdefghijklm");

        let budget = Budget::resolve(&env, 1);
        write_tokens_back(write_fd, b"ABCDE");
        let bounded = budget.acquire(3, 2, 4);
        assert_eq!(bounded.threads(), 3);
        // AB are held, CD returned immediately after E.
        assert_eq!(budget.acquire(14, 3, 5).threads(), 1);
        assert_eq!(budget.acquire(14, usize::MAX, 6).threads(), 1);
        drop(bounded);
        assert_eq!(anchor.read_tokens(6), b"ECDAB");
        drop(budget);

        write_tokens_back(write_fd, b"xyz");
        let pool = WorkerTokenPool::from_env(&env, 3);
        assert_eq!(pool.max_threads(), 14);
        assert!(pool.try_acquire_one().is_none());
        pool.set_reserve_headroom(1);
        let worker = pool.try_acquire_one().unwrap();
        let burst = pool.acquire_tail_burst(14);
        assert_eq!(burst.threads(), 2);
        assert!(pool.try_acquire_one().is_none());
        drop(burst);
        assert_eq!(anchor.read_tokens(4), b"yz");
        drop(pool);
        drop(worker);
        assert_eq!(anchor.read_tokens(2), b"x");
        // SAFETY: the inherited descriptor must still be open with its original flags.
        assert_eq!(unsafe { libc::fcntl(read_fd, libc::F_GETFL) }, original);
    }

    #[cfg(unix)]
    #[test]
    fn posix_pipe_jobserver_acquires_contention_bounds_and_releases_on_drop() {
        let mut fds = [0 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-element array for `pipe`.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (fds[0], fds[1]);

        // Seed 3 jobserver tokens (`+++`).
        let seed = b"+++";
        // SAFETY: `wfd` is a valid pipe write end.
        assert_eq!(
            unsafe { libc::write(wfd, seed.as_ptr().cast(), seed.len()) },
            3
        );

        let dir = TempDirGuard::new("pipe-fallback-unused");
        let env = BudgetEnv {
            cpu_llvm: Some("8".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("8".into()),
            makeflags: Some(format!("-j --jobserver-auth={rfd},{wfd}")),
            available_parallelism: Some(8),
            ..Default::default()
        };

        // First lease claims all 3 extra tokens (1 implicit + 3 = 4 threads) without touching cg-tokens.
        let lease1 = acquire_module_threads_with_env(1, &env, 6001);
        assert_eq!(lease1.threads(), 4);
        assert!(lease1._locks.is_empty());
        assert!(!dir.path.join(TOKEN_SUBDIR).exists());

        // Second concurrent lease sees 0 free tokens -> 1 thread.
        let lease2 = acquire_module_threads_with_env(1, &env, 6002);
        assert_eq!(lease2.threads(), 1);
        assert!(lease2._locks.is_empty());

        // Dropping lease1 returns all 3 tokens to the pipe so lease3 re-acquires them.
        drop(lease1);
        drop(lease2);
        let lease3 = acquire_module_threads_with_env(1, &env, 6003);
        assert_eq!(lease3.threads(), 4);
        drop(lease3);

        // Drain and verify all 3 exact token bytes were returned.
        let mut drained = [0u8; 3];
        // SAFETY: `rfd` is open and holds the 3 returned tokens.
        assert_eq!(
            unsafe { libc::read(rfd, drained.as_mut_ptr().cast(), 3) },
            3
        );
        assert_eq!(&drained, b"+++");

        check_jobserver_bounds(env.makeflags.as_deref().unwrap(), rfd, wfd);
        // SAFETY: close test pipe endpoints.
        unsafe {
            libc::close(rfd);
            libc::close(wfd);
        }
    }

    #[cfg(unix)]
    #[test]
    fn posix_fifo_jobserver_acquires_releases_and_invalid_auth_falls_back_to_cg_tokens() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = TempDirGuard::new("fifo-jobserver");
        let fifo_path = dir.path.join("jobserver.fifo");
        let cpath = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `cpath` is a valid NUL-terminated path in our temp directory.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);

        // Keep an anchor O_RDWR descriptor open on the FIFO while seeding 2 tokens.
        // SAFETY: `cpath` is the freshly created FIFO.
        let anchor_fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK) };
        assert!(anchor_fd >= 0);
        let seed = b"AB";
        // SAFETY: `anchor_fd` is valid and writable.
        assert_eq!(
            unsafe { libc::write(anchor_fd, seed.as_ptr().cast(), seed.len()) },
            2
        );

        let env = BudgetEnv {
            cpu_llvm: Some("6".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("6".into()),
            makeflags: Some(format!(
                "-j --jobserver-auth=fifo:{}",
                fifo_path.display()
            )),
            available_parallelism: Some(6),
            ..Default::default()
        };

        let l1 = acquire_module_threads_with_env(1, &env, 7001);
        assert_eq!(l1.threads(), 3);
        assert!(l1._locks.is_empty());

        let l2 = acquire_module_threads_with_env(1, &env, 7002);
        assert_eq!(l2.threads(), 1);
        drop(l2);
        drop(l1);

        // Tokens returned on drop can be re-acquired immediately.
        let l3 = acquire_module_threads_with_env(1, &env, 7003);
        assert_eq!(l3.threads(), 3);
        drop(l3);
        let mut drained = [0u8; 2];
        // SAFETY: anchor_fd is open and drained has room for both tokens.
        assert_eq!(
            unsafe { libc::read(anchor_fd, drained.as_mut_ptr().cast(), 2) },
            2
        );
        assert_eq!(&drained, b"AB");
        check_jobserver_bounds(env.makeflags.as_deref().unwrap(), anchor_fd, anchor_fd);

        // Invalid/missing FIFO path falls back cleanly to `cg-tokens` file locks.
        let fallback_env = BudgetEnv {
            cpu_llvm: Some("4".into()),
            slot_dir: Some(dir.path.clone()),
            slot_count: Some("4".into()),
            makeflags: Some(format!(
                "--jobserver-auth=fifo:{}",
                dir.path.join("does-not-exist.fifo").display()
            )),
            available_parallelism: Some(4),
            ..Default::default()
        };
        let fb = acquire_module_threads_with_env(1, &fallback_env, 7004);
        assert_eq!(fb.threads(), 4);
        assert_eq!(fb._locks.len(), 3);
        drop(fb);

        // SAFETY: close anchor descriptor.
        unsafe {
            libc::close(anchor_fd);
        }
    }
}
