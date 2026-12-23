//! Jobserver-aware bounded worker pool with RAII token accounting and panic safety.
//!
//! Cooperates strictly with Cargo and GNU Make jobservers:
//! - GNU Make named FIFO (`--jobserver-auth=fifo:<path>`)
//! - Inherited Unix pipe descriptors (`--jobserver-auth=<rfd>,<wfd>` or `--jobserver-fds=<rfd>,<wfd>`)
//! - Safe caller-only fallback (`limit() == 1`) for unknown, invalid, or unreachable jobservers.

use std::any::Any;
use std::collections::VecDeque;
#[cfg(unix)]
use std::ffi::CString;
use std::fmt;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Classification of the active jobserver backing a [`WorkerPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobserverKind {
    /// No external jobserver advertised; bounded by local runtime concurrency ceiling.
    Local,
    /// Connected to a GNU Make named FIFO (`fifo:<path>`).
    Fifo,
    /// Connected to inherited Unix pipe file descriptors (`<rfd>,<wfd>`).
    Pipe,
    /// A jobserver directive was present but invalid/unsupported/unreachable;
    /// safely restricted to caller-only execution (`limit() == 1`).
    CallerOnlyFallback,
}

#[derive(Debug)]
enum JobserverMode {
    Local,
    CallerOnlyFallback,
    #[cfg(unix)]
    External(UnixJobserver),
}

impl JobserverMode {
    fn kind(&self) -> JobserverKind {
        match self {
            Self::Local => JobserverKind::Local,
            Self::CallerOnlyFallback => JobserverKind::CallerOnlyFallback,
            #[cfg(unix)]
            Self::External(UnixJobserver::Fifo { .. }) => JobserverKind::Fifo,
            #[cfg(unix)]
            Self::External(UnixJobserver::Pipe { .. }) => JobserverKind::Pipe,
        }
    }
}

#[cfg(unix)]
#[derive(Debug)]
enum UnixJobserver {
    Fifo {
        fd: OwnedFd,
    },
    Pipe {
        read_fd: RawFd,
        write_fd: RawFd,
        read_lock: Mutex<()>,
    },
}

#[cfg(unix)]
impl UnixJobserver {
    fn open_fifo(path: &str) -> Option<Self> {
        if path.is_empty() {
            return None;
        }
        let c_path = CString::new(path).ok()?;
        // SAFETY: `c_path` is a valid NUL-terminated path; `O_RDWR | O_NONBLOCK | O_CLOEXEC`
        // opens a POSIX FIFO without blocking and creates an independent open file description.
        let raw_fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            return None;
        }
        // SAFETY: `raw_fd` is a newly opened descriptor owned exclusively here.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        // Verify the opened target is genuinely a FIFO (reject regular files/devices).
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `owned` is a valid open fd and `st` is valid writable storage.
        if unsafe { libc::fstat(owned.as_raw_fd(), &mut st) } != 0 {
            return None;
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFIFO {
            return None;
        }
        Some(Self::Fifo { fd: owned })
    }

    fn open_pipe(read_fd: RawFd, write_fd: RawFd) -> Option<Self> {
        if read_fd < 0 || write_fd < 0 {
            return None;
        }
        // Validate descriptors with `fcntl(fd, F_GETFD)` so stale/closed FDs never cause EBADF.
        // SAFETY: `fcntl(F_GETFD)` is safe to probe descriptor validity.
        if unsafe { libc::fcntl(read_fd, libc::F_GETFD) } == -1 {
            return None;
        }
        // SAFETY: `fcntl(F_GETFD)` is safe to probe descriptor validity.
        if unsafe { libc::fcntl(write_fd, libc::F_GETFD) } == -1 {
            return None;
        }

        // Validate access modes (`read_fd` readable, `write_fd` writable).
        // SAFETY: descriptors validated above.
        let r_flags = unsafe { libc::fcntl(read_fd, libc::F_GETFL) };
        let w_flags = unsafe { libc::fcntl(write_fd, libc::F_GETFL) };
        if r_flags == -1 || w_flags == -1 {
            return None;
        }
        if (r_flags & libc::O_ACCMODE) == libc::O_WRONLY {
            return None;
        }
        if (w_flags & libc::O_ACCMODE) == libc::O_RDONLY {
            return None;
        }

        Some(Self::Pipe {
            read_fd,
            write_fd,
            read_lock: Mutex::new(()),
        })
    }

    fn try_acquire(&self) -> Option<u8> {
        match self {
            Self::Fifo { fd } => {
                let mut byte = 0u8;
                loop {
                    // SAFETY: `fd` is open with `O_NONBLOCK`; reading 1 byte into stack variable.
                    let n = unsafe {
                        libc::read(
                            fd.as_raw_fd(),
                            std::ptr::addr_of_mut!(byte).cast::<libc::c_void>(),
                            1,
                        )
                    };
                    if n == 1 {
                        return Some(byte);
                    }
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                    }
                    return None;
                }
            }
            Self::Pipe {
                read_fd, read_lock, ..
            } => {
                // Serialize intra-process poll+read without mutating shared O_NONBLOCK flags
                // on inherited parent jobserver descriptors.
                let _guard = read_lock.lock().unwrap_or_else(|e| e.into_inner());
                let mut pfd = libc::pollfd {
                    fd: *read_fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                loop {
                    // SAFETY: `pfd` points to 1 valid `pollfd`; timeout=0 never blocks.
                    let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
                    if ready < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        return None;
                    }
                    if ready == 0 {
                        return None;
                    }
                    if (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0
                        || (pfd.revents & libc::POLLIN) == 0
                    {
                        return None;
                    }
                    break;
                }

                let mut byte = 0u8;
                loop {
                    // SAFETY: `poll` reported readable data on validated `read_fd`.
                    let n = unsafe {
                        libc::read(
                            *read_fd,
                            std::ptr::addr_of_mut!(byte).cast::<libc::c_void>(),
                            1,
                        )
                    };
                    if n == 1 {
                        return Some(byte);
                    }
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                    }
                    return None;
                }
            }
        }
    }

    fn release(&self, token: u8) {
        let write_fd = match self {
            Self::Fifo { fd } => fd.as_raw_fd(),
            Self::Pipe { write_fd, .. } => *write_fd,
        };
        let mut attempts = 0usize;
        loop {
            // SAFETY: writing 1 token byte back to the validated jobserver descriptor.
            let n = unsafe {
                libc::write(
                    write_fd,
                    std::ptr::addr_of!(token).cast::<libc::c_void>(),
                    1,
                )
            };
            if n == 1 {
                return;
            }
            if n < 0 {
                let err = std::io::Error::last_os_error();
                let code = err.raw_os_error();
                if code == Some(libc::EINTR) {
                    continue;
                }
                if (code == Some(libc::EAGAIN) || code == Some(libc::EWOULDBLOCK))
                    && attempts < 64
                {
                    attempts += 1;
                    thread::yield_now();
                    continue;
                }
            }
            return;
        }
    }
}

/// Splits `CARGO_MAKEFLAGS` / `MAKEFLAGS` into shell-style words, handling single/double
/// quotes and backslash escapes.
fn tokenize_makeflags(raw: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Bare,
        Single,
        Double,
    }

    let mut out = Vec::new();
    let mut buf = String::new();
    let mut started = false;
    let mut mode = Mode::Bare;
    let mut iter = raw.chars();

    while let Some(c) = iter.next() {
        match mode {
            Mode::Single => {
                if c == '\'' {
                    mode = Mode::Bare;
                } else {
                    buf.push(c);
                }
            }
            Mode::Double => match c {
                '"' => mode = Mode::Bare,
                '\\' => {
                    if let Some(next) = iter.next() {
                        buf.push(next);
                    }
                }
                _ => buf.push(c),
            },
            Mode::Bare if c.is_whitespace() => {
                if started {
                    out.push(std::mem::take(&mut buf));
                    started = false;
                }
            }
            Mode::Bare => {
                started = true;
                match c {
                    '\'' => mode = Mode::Single,
                    '"' => mode = Mode::Double,
                    '\\' => {
                        if let Some(next) = iter.next() {
                            buf.push(next);
                        }
                    }
                    _ => buf.push(c),
                }
            }
        }
    }
    if started {
        out.push(buf);
    }
    out
}

fn extract_last_jobserver_spec(makeflags: &str) -> Option<String> {
    let mut last: Option<String> = None;
    for tok in tokenize_makeflags(makeflags) {
        if let Some(spec) = tok
            .strip_prefix("--jobserver-auth=")
            .or_else(|| tok.strip_prefix("--jobserver-fds="))
        {
            last = Some(spec.to_owned());
        }
    }
    last
}

fn discover_jobserver_from_env() -> JobserverMode {
    if let Ok(cargo_flags) = std::env::var("CARGO_MAKEFLAGS")
        && let Some(spec) = extract_last_jobserver_spec(&cargo_flags)
    {
        return parse_jobserver_spec(&spec);
    }
    if let Ok(make_flags) = std::env::var("MAKEFLAGS")
        && let Some(spec) = extract_last_jobserver_spec(&make_flags)
    {
        return parse_jobserver_spec(&spec);
    }
    JobserverMode::Local
}

fn discover_jobserver_from_str(makeflags: Option<&str>) -> JobserverMode {
    match makeflags.and_then(extract_last_jobserver_spec) {
        Some(spec) => parse_jobserver_spec(&spec),
        None => JobserverMode::Local,
    }
}

fn parse_jobserver_spec(spec: &str) -> JobserverMode {
    let spec = spec.trim();
    if spec.is_empty() {
        return JobserverMode::CallerOnlyFallback;
    }

    #[cfg(unix)]
    {
        if let Some(fifo_path) = spec.strip_prefix("fifo:") {
            return match UnixJobserver::open_fifo(fifo_path) {
                Some(client) => JobserverMode::External(client),
                None => JobserverMode::CallerOnlyFallback,
            };
        }

        if let Some((r_str, w_str)) = spec.split_once(',')
            && !w_str.contains(',')
            && let (Ok(rfd), Ok(wfd)) = (r_str.parse::<RawFd>(), w_str.parse::<RawFd>())
        {
            return match UnixJobserver::open_pipe(rfd, wfd) {
                Some(client) => JobserverMode::External(client),
                None => JobserverMode::CallerOnlyFallback,
            };
        }
    }

    // Any unknown protocol (e.g. `sem:...`, `win32:...`, custom schemes) or invalid descriptor
    // falls back cleanly to caller-only execution (`limit() == 1`).
    JobserverMode::CallerOnlyFallback
}

fn default_runtime_cap() -> usize {
    for var in ["WHIZZLER_JOBS", "WHIZZLER_THREADS"] {
        if let Ok(raw) = std::env::var(var)
            && let Ok(parsed) = raw.trim().parse::<usize>()
        {
            return parsed.max(1);
        }
    }
    thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
}

type BoxedTask = Box<dyn FnOnce() + Send + 'static>;
type CapProvider = Box<dyn Fn() -> usize + Send + Sync>;

struct QueuedTask {
    func: BoxedTask,
    permit: TokenPermit,
}

#[derive(Default)]
struct QueueState {
    tasks: VecDeque<QueuedTask>,
    shutdown: bool,
    idle_workers: usize,
    spawned_workers: usize,
}

struct PoolShared {
    mode: JobserverMode,
    cap: AtomicUsize,
    explicit_cap: Option<usize>,
    cap_provider: Option<CapProvider>,
    active_extra: AtomicUsize,
    queue: Mutex<QueueState>,
    work_cv: Condvar,
    idle_cv: Condvar,
}

impl PoolShared {
    fn compute_cap(&self) -> usize {
        if matches!(self.mode, JobserverMode::CallerOnlyFallback) {
            return 1;
        }
        let raw = if let Some(ref provider) = self.cap_provider {
            provider()
        } else if let Some(explicit) = self.explicit_cap {
            explicit
        } else {
            default_runtime_cap()
        };
        raw.max(1)
    }

    fn limit(&self) -> usize {
        if matches!(self.mode, JobserverMode::CallerOnlyFallback) {
            return 1;
        }
        self.cap.load(Ordering::Acquire).max(1)
    }

    fn try_acquire_permit(self: &Arc<Self>) -> Option<TokenPermit> {
        let max_extra = self.limit().saturating_sub(1);
        if max_extra == 0 {
            return None;
        }

        // Reserve an extra concurrency slot atomically.
        let mut current = self.active_extra.load(Ordering::Acquire);
        loop {
            if current >= max_extra {
                return None;
            }
            match self.active_extra.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }

        match self.mode {
            JobserverMode::Local => Some(TokenPermit {
                shared: Arc::clone(self),
                token_byte: None,
            }),
            JobserverMode::CallerOnlyFallback => {
                self.release_extra_slot();
                None
            }
            #[cfg(unix)]
            JobserverMode::External(ref client) => match client.try_acquire() {
                Some(byte) => Some(TokenPermit {
                    shared: Arc::clone(self),
                    token_byte: Some(byte),
                }),
                None => {
                    self.release_extra_slot();
                    None
                }
            },
        }
    }

    fn release_extra_slot(&self) {
        if self.active_extra.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        // Synchronize with `wait_idle` under the queue mutex before broadcasting.
        let lock = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.idle_cv.notify_all();
        drop(lock);
    }
}

/// RAII guard guaranteeing every acquired jobserver token and extra concurrency slot is returned
/// on normal completion OR stack unwind via panic.
struct TokenPermit {
    shared: Arc<PoolShared>,
    token_byte: Option<u8>,
}

impl Drop for TokenPermit {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(byte) = self.token_byte
            && let JobserverMode::External(ref client) = self.shared.mode
        {
            client.release(byte);
        }
        #[cfg(not(unix))]
        let _ = self.token_byte;

        self.shared.release_extra_slot();
    }
}

struct PoolHandle {
    shared: Arc<PoolShared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Drop for PoolHandle {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        let task = {
            let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(task) = guard.tasks.pop_front() {
                    break Some(task);
                }
                if guard.shutdown {
                    break None;
                }
                guard.idle_workers += 1;
                guard = shared.work_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                guard.idle_workers = guard.idle_workers.saturating_sub(1);
            }
        };

        let Some(QueuedTask { func, permit }) = task else {
            return;
        };

        // Run task catching panics so worker threads stay healthy; drop `permit` strictly AFTER
        // execution to return the exact jobserver token before signaling idle.
        let _ = catch_unwind(AssertUnwindSafe(func));
        drop(permit);
    }
}

/// Jobserver-aware, deadlock-free bounded parallel worker pool.
#[derive(Clone)]
pub struct WorkerPool {
    handle: Arc<PoolHandle>,
}

impl fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerPool")
            .field("kind", &self.jobserver_kind())
            .field("limit", &self.limit())
            .finish()
    }
}

impl Default for WorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerPool {
    /// Creates a `WorkerPool` discovering jobserver settings from `CARGO_MAKEFLAGS` (falling
    /// back to `MAKEFLAGS`) and runtime concurrency ceilings from environment / CPU count.
    pub fn new() -> Self {
        let mode = discover_jobserver_from_env();
        Self::from_parts(mode, None, None)
    }

    /// Creates a purely local `WorkerPool` capped at `max_concurrency.max(1)` (ignoring ambient
    /// process `CARGO_MAKEFLAGS`/`MAKEFLAGS`).
    pub fn local(max_concurrency: usize) -> Self {
        Self::from_parts(JobserverMode::Local, Some(max_concurrency.max(1)), None)
    }

    /// Creates a `WorkerPool` from an explicit `MAKEFLAGS` string and optional local ceiling.
    ///
    /// Useful for deterministic configuration and testing without mutating process environment.
    pub fn from_makeflags(makeflags: Option<&str>, max_concurrency: Option<usize>) -> Self {
        let mode = discover_jobserver_from_str(makeflags);
        Self::from_parts(mode, max_concurrency.map(|c| c.max(1)), None)
    }

    /// Creates a `WorkerPool` with an explicit dynamic concurrency-cap provider evaluated on
    /// construction and every [`Self::refresh_runtime_cap`] call.
    pub fn with_cap_provider<P>(makeflags: Option<&str>, provider: P) -> Self
    where
        P: Fn() -> usize + Send + Sync + 'static,
    {
        let mode = discover_jobserver_from_str(makeflags);
        Self::from_parts(mode, None, Some(Box::new(provider)))
    }

    fn from_parts(
        mode: JobserverMode,
        explicit_cap: Option<usize>,
        cap_provider: Option<CapProvider>,
    ) -> Self {
        let shared = Arc::new(PoolShared {
            mode,
            cap: AtomicUsize::new(1),
            explicit_cap,
            cap_provider,
            active_extra: AtomicUsize::new(0),
            queue: Mutex::new(QueueState::default()),
            work_cv: Condvar::new(),
            idle_cv: Condvar::new(),
        });
        let initial_cap = shared.compute_cap();
        shared.cap.store(initial_cap, Ordering::Release);

        Self {
            handle: Arc::new(PoolHandle {
                shared,
                workers: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Returns the detected jobserver protocol kind.
    pub fn jobserver_kind(&self) -> JobserverKind {
        self.handle.shared.mode.kind()
    }

    /// Re-evaluates dynamic runtime concurrency ceilings without exceeding active jobserver
    /// constraints; returns the effective cap (`>= 1`).
    pub fn refresh_runtime_cap(&self) -> usize {
        let updated = self.handle.shared.compute_cap();
        self.handle.shared.cap.store(updated, Ordering::Release);
        updated
    }

    /// Returns the maximum number of tasks that may execute concurrently (including the caller
    /// thread; always `>= 1`).
    pub fn limit(&self) -> usize {
        self.handle.shared.limit()
    }

    /// Executes `f` inside the pool context, propagating panics deterministically back to the
    /// caller.
    pub fn run<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(value) => value,
            Err(payload) => resume_unwind(payload),
        }
    }

    /// Attempts to acquire a worker slot/jobserver token without blocking; dispatches `f` to a
    /// pool worker on success, or returns `Err(f)` so the caller can execute `f` inline.
    pub fn try_spawn<F>(&self, f: F) -> Result<(), F>
    where
        F: FnOnce() + Send + 'static,
    {
        let Some(permit) = self.handle.shared.try_acquire_permit() else {
            return Err(f);
        };

        let mut maybe_f = Some(f);
        let shared = &self.handle.shared;
        let max_workers = shared.limit().saturating_sub(1);

        let mut need_spawn_index: Option<usize> = None;
        {
            let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutdown {
                drop(guard);
                drop(permit);
                return Err(maybe_f.take().unwrap());
            }

            if guard.idle_workers == 0 && guard.spawned_workers < max_workers {
                need_spawn_index = Some(guard.spawned_workers);
                guard.spawned_workers += 1;
            }
        }

        if let Some(worker_id) = need_spawn_index {
            let worker_shared = Arc::clone(shared);
            match thread::Builder::new()
                .name(format!("wz-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_shared))
            {
                Ok(join_handle) => {
                    let mut workers = self
                        .handle
                        .workers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    workers.push(join_handle);
                }
                Err(_) => {
                    let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                    guard.spawned_workers = guard.spawned_workers.saturating_sub(1);
                    drop(guard);
                    drop(permit);
                    return Err(maybe_f.take().unwrap());
                }
            }
        }

        let func = Box::new(maybe_f.take().unwrap());
        {
            let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            guard.tasks.push_back(QueuedTask { func, permit });
            shared.work_cv.notify_one();
        }
        Ok(())
    }

    /// Blocks until all tasks previously dispatched via [`Self::try_spawn`] have finished and
    /// returned their jobserver tokens.
    pub fn wait_idle(&self) {
        let shared = &self.handle.shared;
        let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        while shared.active_extra.load(Ordering::Acquire) > 0 || !guard.tasks.is_empty() {
            guard = shared.idle_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Executes `f` for every element of `items` in parallel using available jobserver tokens,
    /// draining remaining work inline on the caller thread so progress is guaranteed even when
    /// 0 extra tokens are available.
    ///
    /// Output order strictly matches input index order. If any task panics, all acquired
    /// jobserver tokens are returned before resuming the panic on the caller thread.
    pub fn run_exactly<T, R, F>(&self, items: Vec<T>, f: F) -> Vec<R>
    where
        T: Send,
        R: Send,
        F: Fn(T) -> R + Sync,
    {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        if total == 1 || self.limit() <= 1 {
            return items.into_iter().map(f).collect();
        }

        let queue: Mutex<VecDeque<(usize, T)>> =
            Mutex::new(items.into_iter().enumerate().collect());
        let results: Mutex<Vec<Option<R>>> = Mutex::new((0..total).map(|_| None).collect());
        let first_panic: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
        let cancelled = AtomicBool::new(false);

        let max_extra = (total - 1).min(self.limit().saturating_sub(1));
        let f_ref = &f;
        let queue_ref = &queue;
        let results_ref = &results;
        let panic_ref = &first_panic;
        let cancelled_ref = &cancelled;

        let drain_work = || {
            loop {
                if cancelled_ref.load(Ordering::Acquire) {
                    break;
                }
                let next_item = {
                    let mut q = queue_ref.lock().unwrap_or_else(|e| e.into_inner());
                    q.pop_front()
                };
                let Some((idx, item)) = next_item else {
                    break;
                };
                match catch_unwind(AssertUnwindSafe(|| f_ref(item))) {
                    Ok(output) => {
                        let mut res = results_ref.lock().unwrap_or_else(|e| e.into_inner());
                        res[idx] = Some(output);
                    }
                    Err(payload) => {
                        cancelled_ref.store(true, Ordering::Release);
                        let mut p = panic_ref.lock().unwrap_or_else(|e| e.into_inner());
                        if p.is_none() {
                            *p = Some(payload);
                        }
                        break;
                    }
                }
            }
        };

        thread::scope(|scope| {
            for _ in 0..max_extra {
                let Some(permit) = self.handle.shared.try_acquire_permit() else {
                    break;
                };
                let spawn_res = thread::Builder::new().spawn_scoped(scope, move || {
                    let _permit = permit;
                    drain_work();
                    // `_permit` drops here, returning the exact jobserver token BEFORE thread exit.
                });
                if spawn_res.is_err() {
                    // `permit` was already moved into the closure and dropped on error.
                    break;
                }
            }

            // Caller thread always drains work inline using its 1 implicit jobserver token.
            drain_work();
        });

        // All scoped workers have exited and returned their jobserver tokens by this point.
        if let Some(payload) = first_panic.into_inner().unwrap_or_else(|e| e.into_inner()) {
            resume_unwind(payload);
        }

        results
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|slot| slot.expect("every item must produce a result when no task panicked"))
            .collect()
    }

    /// Fallible parallel map preserving input index order and returning all tokens before
    /// propagating any error or panic.
    pub fn try_run_exactly<T, R, E, F>(&self, items: Vec<T>, f: F) -> Result<Vec<R>, E>
    where
        T: Send,
        R: Send,
        E: Send,
        F: Fn(T) -> Result<R, E> + Sync,
    {
        let total = items.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        if total == 1 || self.limit() <= 1 {
            return items.into_iter().map(f).collect();
        }

        let queue: Mutex<VecDeque<(usize, T)>> =
            Mutex::new(items.into_iter().enumerate().collect());
        let results: Mutex<Vec<Option<R>>> = Mutex::new((0..total).map(|_| None).collect());
        let first_err: Mutex<Option<E>> = Mutex::new(None);
        let first_panic: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
        let cancelled = AtomicBool::new(false);

        let max_extra = (total - 1).min(self.limit().saturating_sub(1));
        let f_ref = &f;
        let queue_ref = &queue;
        let results_ref = &results;
        let err_ref = &first_err;
        let panic_ref = &first_panic;
        let cancelled_ref = &cancelled;

        let drain_work = || {
            loop {
                if cancelled_ref.load(Ordering::Acquire) {
                    break;
                }
                let next_item = {
                    let mut q = queue_ref.lock().unwrap_or_else(|e| e.into_inner());
                    q.pop_front()
                };
                let Some((idx, item)) = next_item else {
                    break;
                };
                match catch_unwind(AssertUnwindSafe(|| f_ref(item))) {
                    Ok(Ok(output)) => {
                        let mut res = results_ref.lock().unwrap_or_else(|e| e.into_inner());
                        res[idx] = Some(output);
                    }
                    Ok(Err(err)) => {
                        cancelled_ref.store(true, Ordering::Release);
                        let mut e = err_ref.lock().unwrap_or_else(|e| e.into_inner());
                        if e.is_none() {
                            *e = Some(err);
                        }
                        break;
                    }
                    Err(payload) => {
                        cancelled_ref.store(true, Ordering::Release);
                        let mut p = panic_ref.lock().unwrap_or_else(|e| e.into_inner());
                        if p.is_none() {
                            *p = Some(payload);
                        }
                        break;
                    }
                }
            }
        };

        thread::scope(|scope| {
            for _ in 0..max_extra {
                let Some(permit) = self.handle.shared.try_acquire_permit() else {
                    break;
                };
                let spawn_res = thread::Builder::new().spawn_scoped(scope, move || {
                    let _permit = permit;
                    drain_work();
                });
                if spawn_res.is_err() {
                    break;
                }
            }
            drain_work();
        });

        if let Some(payload) = first_panic.into_inner().unwrap_or_else(|e| e.into_inner()) {
            resume_unwind(payload);
        }
        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }

        Ok(results
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|slot| slot.expect("every item must produce a result when no error occurred"))
            .collect())
    }

    /// Executes `f` for every item in `items` in parallel, blocking until all items finish.
    pub fn for_each<T, F>(&self, items: Vec<T>, f: F)
    where
        T: Send,
        F: Fn(T) + Sync,
    {
        let _ = self.run_exactly(items, f);
    }

    /// Executes `a` and `b` potentially in parallel using 1 jobserver token for `b` when
    /// available, or runs both inline on the caller thread without blocking when no token is free.
    pub fn join<A, B, RA, RB>(&self, a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        let Some(permit) = self.handle.shared.try_acquire_permit() else {
            return (a(), b());
        };

        let mut res_b: Option<Result<RB, Box<dyn Any + Send>>> = None;
        let res_a = thread::scope(|scope| {
            let b_handle = scope.spawn(move || {
                let _permit = permit;
                catch_unwind(AssertUnwindSafe(b))
            });
            let out_a = catch_unwind(AssertUnwindSafe(a));
            res_b = Some(b_handle.join().unwrap_or_else(Err));
            out_a
        });

        // Both threads have finished and `permit` has dropped before propagating any panic.
        let val_a = match res_a {
            Ok(v) => v,
            Err(payload) => resume_unwind(payload),
        };
        let val_b = match res_b.expect("scoped task joined") {
            Ok(v) => v,
            Err(payload) => resume_unwind(payload),
        };
        (val_a, val_b)
    }

    /// Creates a blocking parallel scope for executing non-`'static` closures bounded by
    /// available jobserver tokens.
    pub fn scope<'env, F, R>(&self, f: F) -> R
    where
        F: for<'scope> FnOnce(&PoolScope<'scope, 'env>) -> R,
    {
        let first_panic: Arc<Mutex<Option<Box<dyn Any + Send>>>> = Arc::new(Mutex::new(None));
        let result = thread::scope(|inner| {
            let pool_scope = PoolScope {
                shared: Arc::clone(&self.handle.shared),
                inner,
                first_panic: Arc::clone(&first_panic),
            };
            catch_unwind(AssertUnwindSafe(|| f(&pool_scope)))
        });

        match result {
            Ok(value) => {
                let maybe_panic = first_panic
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(payload) = maybe_panic {
                    resume_unwind(payload);
                }
                value
            }
            Err(payload) => resume_unwind(payload),
        }
    }
}

/// Scoped task launcher created by [`WorkerPool::scope`].
pub struct PoolScope<'scope, 'env: 'scope> {
    shared: Arc<PoolShared>,
    inner: &'scope thread::Scope<'scope, 'env>,
    first_panic: Arc<Mutex<Option<Box<dyn Any + Send>>>>,
}

impl<'scope, 'env: 'scope> PoolScope<'scope, 'env> {
    /// Spawns `f` on a jobserver-permitted worker thread if capacity is immediately available,
    /// otherwise executes `f` inline on the calling thread to prevent deadlocks.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        if let Some(permit) = self.shared.try_acquire_permit() {
            let panic_slot = Arc::clone(&self.first_panic);
            let _ = self.inner.spawn(move || {
                let _permit = permit;
                if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
                    let mut slot = panic_slot.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                }
            });
        } else if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
            let mut slot = self.first_panic.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    #[cfg(unix)]
    use std::time::Duration;

    #[test]
    fn local_pool_run_exactly_preserves_order_and_handles_panics() {
        let pool = WorkerPool::local(4);
        assert_eq!(pool.jobserver_kind(), JobserverKind::Local);
        assert_eq!(pool.limit(), 4);

        let out = pool.run_exactly((0..64usize).collect(), |i| i * 3 + 1);
        let expected: Vec<usize> = (0..64usize).map(|i| i * 3 + 1).collect();
        assert_eq!(out, expected);

        assert_eq!(pool.run(|| 42), 42);

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            pool.run_exactly((0..16usize).collect(), |i| {
                if i == 7 {
                    panic!("boom at 7");
                }
                i
            })
        }));
        assert!(panicked.is_err());

        // Pool remains fully usable after a panic with zero leaked slots.
        let after = pool.run_exactly(vec![10, 20, 30], |x| x + 1);
        assert_eq!(after, vec![11, 21, 31]);
    }

    #[test]
    fn try_spawn_respects_limit_and_returns_err_when_saturated() {
        let pool = WorkerPool::local(2); // 1 caller + 1 extra worker slot
        let release = Arc::new(Barrier::new(2));
        let started = Arc::new(Barrier::new(2));

        let r1 = Arc::clone(&release);
        let s1 = Arc::clone(&started);
        assert!(
            pool.try_spawn(move || {
                s1.wait();
                r1.wait();
            })
            .is_ok()
        );

        // Wait until the single extra worker is actively executing.
        started.wait();

        // Second speculative spawn must return `Err(closure)` without blocking!
        let fallback_ran = Arc::new(AtomicBool::new(false));
        let f_flag = Arc::clone(&fallback_ran);
        let rejected = pool.try_spawn(move || {
            f_flag.store(true, Ordering::SeqCst);
        });
        let fallback_fn = rejected.expect_err("saturated pool must return Err(f)");
        fallback_fn();
        assert!(fallback_ran.load(Ordering::SeqCst));

        // Release worker and wait for idle.
        release.wait();
        pool.wait_idle();

        // Slot is now free again.
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = Arc::clone(&ran);
        assert!(
            pool.try_spawn(move || {
                ran_clone.store(true, Ordering::SeqCst);
            })
            .is_ok()
        );
        pool.wait_idle();
        assert!(ran.load(Ordering::SeqCst));
    }

    #[test]
    fn unknown_and_invalid_jobserver_protocols_fall_back_safely_to_caller_only() {
        for bad in [
            "--jobserver-auth=sem:my_semaphore",
            "--jobserver-auth=win32:handle",
            "--jobserver-auth=unknown:proto",
            "--jobserver-auth=fifo:/nonexistent/path/to/wz_jobserver_fifo",
            "--jobserver-auth=-2,-2",
            "--jobserver-auth=999998,999999",
            "--jobserver-fds=invalid",
            "--jobserver-auth=",
        ] {
            let pool = WorkerPool::from_makeflags(Some(bad), Some(8));
            assert_eq!(
                pool.jobserver_kind(),
                JobserverKind::CallerOnlyFallback,
                "failed fallback check for {bad}"
            );
            assert_eq!(pool.limit(), 1, "limit must be 1 for {bad}");
            assert_eq!(pool.refresh_runtime_cap(), 1);
            assert!(pool.try_spawn(|| {}).is_err());
            let out = pool.run_exactly(vec![1, 2, 3, 4], |x| x * 2);
            assert_eq!(out, vec![2, 4, 6, 8]);
        }
    }

    #[test]
    fn refresh_runtime_cap_updates_limit_dynamically() {
        let dynamic = Arc::new(AtomicUsize::new(2));
        let d_clone = Arc::clone(&dynamic);
        let pool = WorkerPool::with_cap_provider(None, move || d_clone.load(Ordering::SeqCst));
        assert_eq!(pool.limit(), 2);

        dynamic.store(6, Ordering::SeqCst);
        assert_eq!(pool.refresh_runtime_cap(), 6);
        assert_eq!(pool.limit(), 6);

        // Zero from provider is clamped to >= 1.
        dynamic.store(0, Ordering::SeqCst);
        assert_eq!(pool.refresh_runtime_cap(), 1);
        assert_eq!(pool.limit(), 1);
    }

    #[test]
    fn scoped_and_join_helpers_execute_cleanly() {
        let pool = WorkerPool::local(4);
        let (a, b) = pool.join(|| 10 + 5, || 20 + 7);
        assert_eq!((a, b), (15, 27));

        let sum = AtomicUsize::new(0);
        let data = [1usize, 2, 3, 4, 5, 6];
        pool.scope(|s| {
            for &val in &data {
                let sum_ref = &sum;
                s.spawn(move || {
                    sum_ref.fetch_add(val, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(sum.load(Ordering::SeqCst), 21);

        let err_res: Result<Vec<usize>, &'static str> =
            pool.try_run_exactly(vec![1, 2, 3, 4], |x| {
                if x == 3 { Err("bad-3") } else { Ok(x * 10) }
            });
        assert_eq!(err_res, Err("bad-3"));
    }

    #[cfg(unix)]
    fn drain_pipe_nonblocking(fd: RawFd) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
            if ready <= 0 || (pfd.revents & libc::POLLIN) == 0 {
                break;
            }
            let mut b = 0u8;
            let n = unsafe { libc::read(fd, std::ptr::addr_of_mut!(b).cast(), 1) };
            if n == 1 {
                out.push(b);
            } else {
                break;
            }
        }
        out
    }

    #[cfg(unix)]
    #[test]
    fn unix_pipe_jobserver_acquires_bounds_and_returns_exact_tokens_even_on_panic() {
        let mut fds = [0 as RawFd; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let rfd = fds[0];
        let wfd = fds[1];

        // Seed 2 distinct token bytes into the jobserver pipe (`'A'` and `'B'`).
        let initial_tokens = *b"AB";
        assert_eq!(
            unsafe { libc::write(wfd, initial_tokens.as_ptr().cast(), initial_tokens.len()) },
            2
        );

        // Include an earlier dummy directive to verify LAST directive wins!
        let makeflags = format!(
            "-j --jobserver-auth=unknown:old --jobserver-fds={rfd},{wfd}"
        );
        let pool = WorkerPool::from_makeflags(Some(&makeflags), Some(8));
        assert_eq!(pool.jobserver_kind(), JobserverKind::Pipe);
        assert_eq!(pool.limit(), 8);

        // Concurrent tasks can observe at most 3 concurrent threads (1 caller + 2 pipe tokens).
        let active = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        let out = pool.run_exactly((0..12usize).collect(), |i| {
            let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_seen.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(15));
            active.fetch_sub(1, Ordering::SeqCst);
            i * 2
        });
        assert_eq!(out, (0..12usize).map(|i| i * 2).collect::<Vec<_>>());
        assert!(
            max_seen.load(Ordering::SeqCst) <= 3,
            "exceeded 1 caller + 2 pipe tokens: {}",
            max_seen.load(Ordering::SeqCst)
        );

        // Trigger a panic mid-run and confirm BOTH exact tokens are still returned!
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            pool.run_exactly((0..8usize).collect(), |i| {
                thread::sleep(Duration::from_millis(10));
                if i == 2 {
                    panic!("intentional worker panic");
                }
                i
            })
        }));
        assert!(panic_res.is_err());

        // Drain pipe and verify exact token preservation (`'A'` and `'B'`).
        let mut returned = drain_pipe_nonblocking(rfd);
        returned.sort_unstable();
        assert_eq!(returned, vec![b'A', b'B']);

        // Now pipe has 0 tokens: `run_exactly` MUST still complete inline without blocking!
        let zero_token_out = pool.run_exactly(vec![5, 6, 7], |x| x + 100);
        assert_eq!(zero_token_out, vec![105, 106, 107]);
        assert!(pool.try_spawn(|| {}).is_err());

        drop(pool);
        unsafe {
            libc::close(rfd);
            libc::close(wfd);
        }
    }

    #[cfg(unix)]
    #[test]
    fn unix_fifo_jobserver_acquires_and_returns_exact_tokens() {
        static FIFO_SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = FIFO_SEQ.fetch_add(1, Ordering::Relaxed);
        let fifo_path = std::env::temp_dir().join(format!(
            "wz-runtime-jobserver-fifo-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&fifo_path);

        let c_path = CString::new(fifo_path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        // Open FIFO non-blocking RDWR to seed 2 token bytes.
        let seed_fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        assert!(seed_fd >= 0);
        let tokens = *b"+*";
        assert_eq!(unsafe { libc::write(seed_fd, tokens.as_ptr().cast(), 2) }, 2);

        let makeflags = format!("--jobserver-style=fifo --jobserver-auth=fifo:{}", fifo_path.display());
        let pool = WorkerPool::from_makeflags(Some(&makeflags), Some(6));
        assert_eq!(pool.jobserver_kind(), JobserverKind::Fifo);

        let results = pool.run_exactly((0..10usize).collect(), |i| {
            thread::sleep(Duration::from_millis(5));
            i * i
        });
        assert_eq!(results, (0..10usize).map(|i| i * i).collect::<Vec<_>>());

        // Exact token bytes must have been returned to the FIFO.
        let mut returned = drain_pipe_nonblocking(seed_fd);
        returned.sort_unstable();
        assert_eq!(returned, vec![b'*', b'+']);

        // Passing a regular file to `fifo:` must safely fall back to caller-only!
        let regular_path = std::env::temp_dir().join(format!(
            "wz-runtime-not-a-fifo-{}-{seq}",
            std::process::id()
        ));
        std::fs::write(&regular_path, b"not-a-fifo").unwrap();
        let bad_fifo = format!("--jobserver-auth=fifo:{}", regular_path.display());
        let fallback_pool = WorkerPool::from_makeflags(Some(&bad_fifo), Some(4));
        assert_eq!(
            fallback_pool.jobserver_kind(),
            JobserverKind::CallerOnlyFallback
        );
        assert_eq!(fallback_pool.limit(), 1);

        drop(pool);
        unsafe {
            libc::close(seed_fd);
        }
        let _ = std::fs::remove_file(&fifo_path);
        let _ = std::fs::remove_file(&regular_path);
    }
}
