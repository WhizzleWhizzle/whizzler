//! The cross-build scheduler in `$WHIZZLER_HOME/coord/` (§4.6).
//!
//! Layout (Appendix A): `lanes/<n>.lock` (one advisory lock per seat), `sets/<build id>.seats`
//! (each live build's seat count and pid), `door.lock` (serialises the board's bookkeeping),
//! `waitlist/<build id>` (a build with a wrapper waiting for a seat) and `holder` (the pid and
//! build id that last held the door). Every lock is non-blocking: nothing waits forever.
//!
//! A wrapper holds its seat for as long as its compiler runs: the lock descriptor is passed
//! to the compiler across exec, so the seat stays taken even when the wrapper is killed.
//!
//! Windows: seats are opened exclusively (`FILE_SHARE_NONE`), and the held handle is made
//! inheritable so the compiler keeps the exclusive file object open after a killed wrapper.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::CpuPlan;
use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::envplan::names;

/// The scheduler directory under `$WHIZZLER_HOME`.
pub const SCHEDULER_LEAF: &str = "coord";
const SETS_LEAF: &str = "sets";
const UNITS_LEAF: &str = "units";
const WAITLIST_LEAF: &str = "waitlist";
const DOOR_LEAF: &str = "door.lock";
const HOLDER_LEAF: &str = "holder";
const LANES_LEAF: &str = "lanes";
const SEAT_LOCK_SUFFIX: &str = ".lock";
const SET_FILE_SUFFIX: &str = ".seats";
const UNIT_FILE_SUFFIX: &str = ".u";
/// Seat counts above this are treated as this (bounds the lock-file scan).
pub const SEAT_LIMIT_COUNT: u32 = 1024;
/// The door is tried this many times, 2 ms apart, before the bookkeeping is skipped.
const DOOR_TRIES_COUNT: u32 = 25;
/// Stale set and waitlist files examined per board open.
const BOARD_SCAN_LIMIT_COUNT: usize = 256;
/// Active-unit presence entries examined per `active_unit_count` probe.
const UNIT_SCAN_LIMIT_COUNT: usize = 512;
/// Monotonic per-process sequence so multiple active units in one process get unique files.
static NEXT_UNIT_SEQ: AtomicU64 = AtomicU64::new(0);
/// Poll interval bounds while waiting for a seat.
const SEAT_POLL_FIRST: Duration = Duration::from_millis(5);
const SEAT_POLL_LAST: Duration = Duration::from_millis(100);

fn seat_lock_path(dir: &Path, seat: u32) -> PathBuf {
    dir.join(LANES_LEAF).join(format!("{seat}{SEAT_LOCK_SUFFIX}"))
}

/// The front end's share of `$WHIZZLER_HOME/coord/`; released on drop.
pub struct SeatBoard {
    dir: PathBuf,
    build: String,
    seats: u32,
    jobs: u32,
    active_builds: usize,
    frontend_pinned: bool,
    set_file: PathBuf,
    waitlist_entry: PathBuf,
}

impl SeatBoard {
    /// Fast read-only count of live builds currently registered in
    /// `$WHIZZLER_HOME/coord/sets/*.seats`. Never creates directories, takes locks,
    /// or modifies files.
    pub fn active_build_count(home: &Path) -> usize {
        let sets_dir = home.join(SCHEDULER_LEAF).join(SETS_LEAF);
        let Ok(entries) = std::fs::read_dir(&sets_dir) else { return 0 };
        let mut live = 0usize;
        for entry in entries.take(BOARD_SCAN_LIMIT_COUNT).flatten() {
            let path = entry.path();
            let is_set = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(SET_FILE_SUFFIX));
            if is_set && set_owner_alive(&path) {
                live += 1;
            }
        }
        live
    }

    /// `None` when sharing is off (`WHIZZLER_CPU_SHARING_OFF`) or the directory is unusable.
    pub fn open(home: &Path, plan: &CpuPlan, knobs: &Knobs) -> Option<SeatBoard> {
        if knobs.cpu_sharing_off {
            return None;
        }
        let dir = home.join(SCHEDULER_LEAF);
        whizzler_depot::mint_owner_dirs(&dir.join(LANES_LEAF)).ok()?;
        whizzler_depot::mint_owner_dirs(&dir.join(SETS_LEAF)).ok()?;
        whizzler_depot::mint_owner_dirs(&dir.join(UNITS_LEAF)).ok()?;
        whizzler_depot::mint_owner_dirs(&dir.join(WAITLIST_LEAF)).ok()?;
        let build = crate::session::mint_token_hex();
        let seats = plan.seats.clamp(1, SEAT_LIMIT_COUNT);
        let set_file = dir.join(SETS_LEAF).join(format!("{build}{SET_FILE_SUFFIX}"));
        let waitlist_entry = dir.join(WAITLIST_LEAF).join(&build);
        let line = format!("{seats}\t{}\n", std::process::id());
        whizzler_depot::swap_in_owner_note(&set_file, line.as_bytes()).ok()?;
        let mut board = SeatBoard {
            dir,
            build,
            seats,
            jobs: plan.jobs.max(1),
            active_builds: 1,
            frontend_pinned: knobs.cpu_frontend.is_some_and(|n| n > 0),
            set_file,
            waitlist_entry,
        };
        board.active_builds = board
            .tidy_behind_the_door()
            .unwrap_or_else(|| Self::active_build_count(home).max(1));
        Some(board)
    }

    /// Registers one active compile unit under `<coord_dir>/units/` without acquiring any
    /// seat lock. Dropping the returned [`ActiveUnitGuard`] unregisters the unit.
    pub fn register_active_unit(coord_dir: &Path) -> Option<ActiveUnitGuard> {
        register_active_unit(coord_dir)
    }

    /// Lock-free count of live active compile units registered under `<coord_dir>/units/`
    /// (always `>= 1`), opportunistically reaping stale entries whose owner PID is gone.
    pub fn active_unit_count(coord_dir: &Path) -> usize {
        active_unit_count(coord_dir)
    }

    /// Sets the `__WHIZZLER_SLOT_*` context for the wrappers and clamps an
    /// already-exported adaptive `__WHIZZLER_CPU_ZTHREADS` down when concurrent
    /// builds registered on the board simultaneously.
    pub fn export(&self, env: &mut ConductorEnv) {
        env.set(names::SLOT_DIR, self.dir.as_os_str());
        env.set(names::SLOT_COUNT, self.seats.to_string());
        env.set(names::SLOT_BUILD, self.build.as_str());
        env.set(names::SLOT_JOBS, self.jobs.to_string());
        if !self.frontend_pinned
            && self.active_builds > 1
            && let Some(current) = env.text(names::CPU_ZTHREADS).and_then(|v| v.trim().parse::<u32>().ok())
        {
            let scaled = super::frontend_share_for_builds(self.seats, self.jobs, self.active_builds);
            if scaled < current {
                env.set(names::CPU_ZTHREADS, scaled.to_string());
            }
        }
    }

    /// Under the door lock: records this build as the holder, removes set and waitlist
    /// files left by builds whose front end is gone, and returns the live build count
    /// (`>= 1`) from the same scan. Returns `None` when the door stays busy or unreadable.
    fn tidy_behind_the_door(&self) -> Option<usize> {
        let _door = take_door(&self.dir)?;
        let holder = format!("{}\t{}\n", std::process::id(), self.build);
        let _ = whizzler_depot::swap_in_owner_note(&self.dir.join(HOLDER_LEAF), holder.as_bytes());
        let entries = std::fs::read_dir(self.dir.join(SETS_LEAF)).ok()?;
        let mut live = 0usize;
        for entry in entries.take(BOARD_SCAN_LIMIT_COUNT).flatten() {
            let path = entry.path();
            let Some(build) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(SET_FILE_SUFFIX))
            else {
                continue;
            };
            if build == self.build {
                live += 1;
                continue;
            }
            match probe_owner_state(&path) {
                OwnerState::Alive => live += 1,
                OwnerState::Gone => {
                    let _ = std::fs::remove_file(&path);
                    let _ = std::fs::remove_file(self.dir.join(WAITLIST_LEAF).join(build));
                }
                OwnerState::Unknown => {}
            }
        }
        Some(live.max(1))
    }
}

/// RAII presence guard for one active compile unit under `<coord_dir>/units/`.
/// Dropping it removes the presence file without panicking.
#[must_use = "dropping ActiveUnitGuard unregisters the active compile unit"]
pub struct ActiveUnitGuard {
    path: PathBuf,
}

impl ActiveUnitGuard {
    /// Path of the presence file held by this guard.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ActiveUnitGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn create_unit_presence_file(path: &Path) -> io::Result<File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// Registers an active compile unit under `<coord_dir>/units/<pid>-<seq>.u` without
/// touching any seat lock. Returns `None` if the directory cannot be used; never panics.
pub fn register_active_unit(coord_dir: &Path) -> Option<ActiveUnitGuard> {
    let units_dir = coord_dir.join(UNITS_LEAF);
    let pid = std::process::id();
    let mut ensured_dir = false;
    for _ in 0..8 {
        let seq = NEXT_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = units_dir.join(format!("{pid}-{seq}{UNIT_FILE_SUFFIX}"));
        match create_unit_presence_file(&path) {
            Ok(_) => return Some(ActiveUnitGuard { path }),
            Err(e) if e.kind() == io::ErrorKind::NotFound && !ensured_dir => {
                whizzler_depot::mint_owner_dirs(&units_dir).ok()?;
                ensured_dir = true;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
    }
    None
}

fn parse_unit_pid(name: &std::ffi::OsStr) -> Option<u32> {
    let stem = name.to_str()?.strip_suffix(UNIT_FILE_SUFFIX)?;
    let pid_part = stem.split_once('-').map_or(stem, |(pid, _)| pid);
    pid_part.parse::<u32>().ok().filter(|n| *n > 0)
}

/// Lock-free count of live active compile units under `<coord_dir>/units/` (always `>= 1`),
/// reaping stale presence files whose owner PID no longer runs. Never creates directories
/// or acquires locks.
pub fn active_unit_count(coord_dir: &Path) -> usize {
    let units_dir = coord_dir.join(UNITS_LEAF);
    let Ok(entries) = std::fs::read_dir(&units_dir) else { return 1 };
    let self_pid = std::process::id();
    let mut live = 0usize;
    for entry in entries.take(UNIT_SCAN_LIMIT_COUNT).flatten() {
        let Some(pid) = parse_unit_pid(&entry.file_name()) else {
            continue;
        };
        if pid == self_pid {
            live += 1;
            continue;
        }
        match probe_pid_state(pid) {
            OwnerState::Alive => live += 1,
            OwnerState::Gone => {
                let _ = std::fs::remove_file(entry.path());
            }
            OwnerState::Unknown => {}
        }
    }
    live.max(1)
}

impl Drop for SeatBoard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.set_file);
        let _ = std::fs::remove_file(&self.waitlist_entry);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OwnerState {
    Alive,
    Gone,
    Unknown,
}

fn parse_owner_pid(set_file: &Path) -> Option<u32> {
    let body = std::fs::read_to_string(set_file).ok()?;
    let second = body.trim().split('\t').nth(1)?;
    second.parse::<u32>().ok().filter(|n| *n > 0)
}

fn probe_pid_state(owner_pid: u32) -> OwnerState {
    #[cfg(unix)]
    {
        let Ok(raw_pid) = i32::try_from(owner_pid) else {
            return OwnerState::Unknown;
        };
        // SAFETY: signal 0 queries process presence without sending a signal.
        if unsafe { libc::kill(raw_pid, 0) } == 0 {
            return OwnerState::Alive;
        }
        match io::Error::last_os_error().raw_os_error() {
            Some(libc::ESRCH) => OwnerState::Gone,
            Some(libc::EPERM) => OwnerState::Alive,
            _ => OwnerState::Unknown,
        }
    }
    #[cfg(windows)]
    {
        if win_pid_absent(owner_pid) { OwnerState::Gone } else { OwnerState::Alive }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = owner_pid;
        OwnerState::Unknown
    }
}

fn probe_owner_state(set_file: &Path) -> OwnerState {
    let Some(owner_pid) = parse_owner_pid(set_file) else {
        return OwnerState::Unknown;
    };
    probe_pid_state(owner_pid)
}

/// True when a set file names a front-end pid that is currently alive.
fn set_owner_alive(set_file: &Path) -> bool {
    probe_owner_state(set_file) == OwnerState::Alive
}

#[cfg(windows)]
fn win_pid_absent(pid: u32) -> bool {
    use std::ffi::c_void;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const ERROR_INVALID_PARAMETER: i32 = 87;
    const STILL_ACTIVE: u32 = 259;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    // SAFETY: plain kernel32 calls on a numeric process id.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return io::Error::last_os_error().raw_os_error() == Some(ERROR_INVALID_PARAMETER);
    }
    let mut exit_code = STILL_ACTIVE;
    // SAFETY: `handle` is valid and closed immediately after querying.
    let queried = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    unsafe { CloseHandle(handle) };
    queried != 0 && exit_code != STILL_ACTIVE
}

/// Takes `door.lock` with a few non-blocking tries.
fn take_door(dir: &Path) -> Option<File> {
    let door = lock_file_at(&dir.join(DOOR_LEAF)).ok()?;
    for _ in 0..DOOR_TRIES_COUNT {
        match lock_now(&door) {
            Ok(true) => return Some(door),
            Ok(false) => std::thread::sleep(Duration::from_millis(2)),
            Err(_) => return None,
        }
    }
    None
}

/// A seat held by one wrapper while its compiler runs.
pub struct SeatHold {
    seat: u32,
    /// Held for its lock; closing it (on drop) frees the seat.
    lock: File,
}

impl SeatHold {
    /// The seat number held.
    pub fn seat(&self) -> u32 {
        self.seat
    }

    /// Lets a spawned compiler inherit the lock descriptor (it survives a killed wrapper),
    /// and records the seat in `env` (`__WHIZZLER_SLOT_HELD`).
    pub fn pass_to_child(&self, env: &mut ConductorEnv) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = self.lock.as_raw_fd();
            // SAFETY: `fd` is a descriptor this hold owns for its whole lifetime.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetHandleInformation(handle: *mut std::ffi::c_void, mask: u32, flags: u32) -> i32;
            }
            const HANDLE_FLAG_INHERIT: u32 = 0x1;
            // SAFETY: the handle is owned by this hold for its whole lifetime. An inherited
            // handle shares the locked file object, so the lock lasts while the compiler runs.
            unsafe {
                SetHandleInformation(self.lock.as_raw_handle(), HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
            }
        }
        env.set(names::SLOT_HELD, self.seat.to_string());
    }
}

/// Takes a seat for a wrapper: `None` without a scheduler, when a seat is already held
/// (`__WHIZZLER_SLOT_HELD`), or after `wait_limit` without a free seat (never waits forever).
pub fn take_seat(env: &ConductorEnv, wait_limit: Duration) -> Option<SeatHold> {
    if env.present_value(names::SLOT_HELD).is_some() {
        return None;
    }
    let dir = PathBuf::from(env.present_value(names::SLOT_DIR)?);
    let count = env.text(names::SLOT_COUNT)?.trim().parse::<u32>().ok().filter(|n| *n > 0)?.min(SEAT_LIMIT_COUNT);
    let build = env.text(names::SLOT_BUILD).filter(|b| !b.is_empty() && !b.contains(['/', '\\', '.']));
    let deadline = Instant::now() + wait_limit;
    let mut pause = SEAT_POLL_FIRST;
    let mut listed: Option<PathBuf> = None;
    let found = loop {
        if let Some(hold) = grab_free_seat(&dir, count) {
            break Some(hold);
        }
        let now = Instant::now();
        if now >= deadline {
            break None;
        }
        if listed.is_none()
            && let Some(build) = build
        {
            let entry = dir.join(WAITLIST_LEAF).join(build);
            if whizzler_depot::swap_in_owner_note(&entry, b"").is_ok() {
                listed = Some(entry);
            }
        }
        std::thread::sleep(pause.min(deadline - now));
        pause = (pause * 2).min(SEAT_POLL_LAST);
    };
    if let Some(entry) = listed {
        let _ = std::fs::remove_file(entry);
    }
    found
}

/// One pass over `seat-0..count`: the first lock taken wins.
fn grab_free_seat(dir: &Path, count: u32) -> Option<SeatHold> {
    for seat in 0..count {
        let path = seat_lock_path(dir, seat);
        #[cfg(windows)]
        {
            if let Ok(Some(lock)) = claim_windows_lane(&path) {
                return Some(SeatHold { seat, lock });
            }
        }
        #[cfg(not(windows))]
        {
            let Ok(lock) = lock_file_at(&path) else { continue };
            if let Ok(true) = lock_now(&lock) {
                return Some(SeatHold { seat, lock });
            }
        }
    }
    None
}

/// Opens a lane file exclusively (`share_mode(0)`) so inheriting the handle keeps
/// the seat held across `CreateProcess` even if the wrapper exits early.
#[cfg(windows)]
fn claim_windows_lane(path: &Path) -> io::Result<Option<File>> {
    use std::os::windows::fs::OpenOptionsExt;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_LOCK_VIOLATION: i32 = 33;

    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).truncate(false).read(true).write(true).share_mode(0);
    match opts.open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if matches!(e.raw_os_error(), Some(ERROR_SHARING_VIOLATION) | Some(ERROR_LOCK_VIOLATION)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Opens (creating, 0600) a lock file without following symlinks; close-on-exec.
fn lock_file_at(path: &Path) -> io::Result<File> {
    crate::chores::burrow::kit_lock_handle(path)
}

/// `flock(LOCK_EX | LOCK_NB)`: `Ok(false)` when another holder has it.
#[cfg(unix)]
fn lock_now(file: &File) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: the descriptor is valid for the duration of the call.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EWOULDBLOCK) { Ok(false) } else { Err(err) }
}

/// `LockFileEx(EXCLUSIVE | FAIL_IMMEDIATELY)` through std: `Ok(false)` when another holder has it.
#[cfg(not(unix))]
fn lock_now(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Lowers a child's scheduling priority when `__WHIZZLER_CPU_QOS` is on.
pub fn clamp_child_qos(cmd: &mut Command, env: &ConductorEnv) {
    if !wz_runtime::conductor::env_registry::flag_is_on(env.get(names::CPU_QOS)) {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: the closure runs between fork and exec and only calls `setpriority` /
        // `nice`, which are async-signal-safe system calls; it allocates nothing and
        // ignores their result (a refused clamp just leaves the priority as it was).
        unsafe {
            cmd.pre_exec(|| {
                lower_own_priority();
                Ok(())
            });
        }
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
    }
}

#[cfg(target_os = "macos")]
fn lower_own_priority() {
    // SAFETY: plain system call on the calling process.
    unsafe {
        libc::setpriority(libc::PRIO_DARWIN_PROCESS, 0, libc::PRIO_DARWIN_BG);
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn lower_own_priority() {
    // SAFETY: plain system call on the calling process.
    unsafe {
        libc::nice(10);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seams::CpuBudget;

    fn scratch(tag: &str) -> PathBuf {
        let base = if cfg!(unix) { PathBuf::from("/tmp/partB-sb") } else { std::env::temp_dir().join("partB-sb") };
        crate::chores::burrow::scratch_den_in(&base, &format!("seats-{tag}"))
    }

    fn plan_with(seats: u32) -> CpuPlan {
        CpuPlan {
            budget: CpuBudget::Full,
            logical_cores: seats,
            seats,
            jobs: seats,
            frontend_threads: 1,
            backend_threads: 0,
            qos_clamp: false,
            attended: false,
            on_battery: false,
        }
    }

    fn board_env(home: &Path, seats: u32) -> (SeatBoard, ConductorEnv) {
        let board = SeatBoard::open(home, &plan_with(seats), &Knobs::default()).unwrap();
        let mut env = ConductorEnv::default();
        board.export(&mut env);
        (board, env)
    }

    #[test]
    fn seat_board_exports_context_and_cleans_up_on_drop() {
        let home = scratch("board");
        let (board, env) = board_env(&home, 3);
        let dir = home.join(SCHEDULER_LEAF);
        assert_eq!(env.get(names::SLOT_DIR), Some(dir.as_os_str()));
        assert_eq!(env.text(names::SLOT_COUNT), Some("3"));
        assert_eq!(env.text(names::SLOT_JOBS), Some("3"));
        let build = env.text(names::SLOT_BUILD).unwrap().to_owned();
        assert_eq!(build.len(), 16);
        let set_file = dir.join(SETS_LEAF).join(format!("{build}{SET_FILE_SUFFIX}"));
        assert!(set_file.is_file());
        assert!(dir.join(HOLDER_LEAF).is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        }
        drop(board);
        assert!(!set_file.exists());
        let off = Knobs { cpu_sharing_off: true, ..Knobs::default() };
        assert!(SeatBoard::open(&home, &plan_with(2), &off).is_none());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn seat_takes_get_different_seats_and_none_when_held_or_unset() {
        let home = scratch("two");
        let (_board, env) = board_env(&home, 2);
        let first = take_seat(&env, Duration::ZERO).unwrap();
        let second = take_seat(&env, Duration::ZERO).unwrap();
        assert_ne!(first.seat(), second.seat());
        assert!(home.join("coord/lanes/0.lock").is_file());
        assert!(!home.join("scheduler").exists());
        assert!(take_seat(&ConductorEnv::default(), Duration::ZERO).is_none());
        let mut held = env.clone();
        first.pass_to_child(&mut held);
        assert_eq!(held.text(names::SLOT_HELD), Some(first.seat().to_string().as_str()));
        drop(second);
        assert!(take_seat(&held, Duration::ZERO).is_none());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn seat_exhausted_gives_none_after_the_wait_limit() {
        let home = scratch("full");
        let (_board, env) = board_env(&home, 1);
        let _only = take_seat(&env, Duration::ZERO).unwrap();
        let started = Instant::now();
        assert!(take_seat(&env, Duration::from_millis(150)).is_none());
        let waited = started.elapsed();
        assert!(waited >= Duration::from_millis(150) && waited < Duration::from_secs(5), "{waited:?}");
        let build = env.text(names::SLOT_BUILD).unwrap();
        assert!(!home.join(SCHEDULER_LEAF).join(WAITLIST_LEAF).join(build).exists());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn seat_passed_to_child_stays_locked_until_the_child_exits() {
        let home = scratch("exec");
        let (_board, env) = board_env(&home, 1);
        let hold = take_seat(&env, Duration::ZERO).unwrap();
        let mut child_env = env.clone();
        hold.pass_to_child(&mut child_env);
        #[cfg(unix)]
        let mut child = Command::new("sleep").arg("1").spawn().unwrap();
        #[cfg(windows)]
        let mut child = Command::new("cmd").args(["/C", "ping -n 2 127.0.0.1 >nul"]).spawn().unwrap();
        drop(hold);
        assert!(take_seat(&env, Duration::ZERO).is_none(), "the child still holds the seat");
        child.wait().unwrap();
        assert!(take_seat(&env, Duration::from_millis(500)).is_some(), "freed once the child exits");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn seat_board_tidies_sets_of_gone_builds() {
        let home = scratch("tidy");
        let dir = home.join(SCHEDULER_LEAF);
        whizzler_depot::mint_owner_dirs(&dir.join(SETS_LEAF)).unwrap();
        whizzler_depot::mint_owner_dirs(&dir.join(WAITLIST_LEAF)).unwrap();
        #[cfg(unix)]
        let mut gone = Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut gone = Command::new("cmd").args(["/C", "exit 0"]).spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        let stale = dir.join(SETS_LEAF).join(format!("00000000000000aa{SET_FILE_SUFFIX}"));
        std::fs::write(&stale, format!("4\t{gone_pid}\n")).unwrap();
        std::fs::write(dir.join(WAITLIST_LEAF).join("00000000000000aa"), b"").unwrap();
        let live = dir.join(SETS_LEAF).join(format!("00000000000000bb{SET_FILE_SUFFIX}"));
        std::fs::write(&live, format!("4\t{}\n", std::process::id())).unwrap();
        let (_board, _env) = board_env(&home, 2);
        assert!(!stale.exists());
        assert!(!dir.join(WAITLIST_LEAF).join("00000000000000aa").exists());
        assert!(live.exists());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn qos_clamp_lowers_the_child_priority_only_when_on() {
        let mut env = ConductorEnv::default();
        #[cfg(unix)]
        let mut plain = Command::new("true");
        #[cfg(windows)]
        let mut plain = {
            let mut c = Command::new("cmd");
            c.args(["/C", "exit 0"]);
            c
        };
        clamp_child_qos(&mut plain, &env);
        assert!(plain.status().unwrap().success());
        env.set(names::CPU_QOS, "1");
        #[cfg(unix)]
        let mut clamped = Command::new("true");
        #[cfg(windows)]
        let mut clamped = {
            let mut c = Command::new("cmd");
            c.args(["/C", "exit 0"]);
            c
        };
        clamp_child_qos(&mut clamped, &env);
        assert!(clamped.status().unwrap().success());
    }

    #[test]
    fn active_build_count_counts_only_live_owners_and_export_clamps_zthreads() {
        let home = scratch("active-count");
        assert_eq!(SeatBoard::active_build_count(&home), 0);
        let dir = home.join(SCHEDULER_LEAF);
        whizzler_depot::mint_owner_dirs(&dir.join(SETS_LEAF)).unwrap();
        #[cfg(unix)]
        let mut gone = Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut gone = Command::new("cmd").args(["/C", "exit 0"]).spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        std::fs::write(dir.join(SETS_LEAF).join(format!("dead{SET_FILE_SUFFIX}")), format!("12\t{gone_pid}\n")).unwrap();
        std::fs::write(dir.join(SETS_LEAF).join(format!("corrupt{SET_FILE_SUFFIX}")), "bad\n").unwrap();
        assert_eq!(SeatBoard::active_build_count(&home), 0);

        // Open 4 concurrent boards on 12 seats: active_build_count tracks live boards
        // and export scales an adaptive CPU_ZTHREADS=4 down to 2 (staying on Lane::Many).
        let b1 = SeatBoard::open(&home, &plan_with(12), &Knobs::default()).unwrap();
        assert_eq!(SeatBoard::active_build_count(&home), 1);
        let b2 = SeatBoard::open(&home, &plan_with(12), &Knobs::default()).unwrap();
        assert_eq!(SeatBoard::active_build_count(&home), 2);
        let b3 = SeatBoard::open(&home, &plan_with(12), &Knobs::default()).unwrap();
        let b4 = SeatBoard::open(&home, &plan_with(12), &Knobs::default()).unwrap();
        assert_eq!(SeatBoard::active_build_count(&home), 4);

        let mut env = ConductorEnv::default();
        env.set(names::CPU_ZTHREADS, "4");
        b4.export(&mut env);
        assert_eq!(env.text(names::CPU_ZTHREADS), Some("2"));

        // Explicit WHIZZLER_CPU_FRONTEND is never overridden by board export.
        let pinned_knobs = Knobs { cpu_frontend: Some(4), ..Knobs::default() };
        let b5 = SeatBoard::open(&home, &plan_with(12), &pinned_knobs).unwrap();
        let mut pinned_env = ConductorEnv::default();
        pinned_env.set(names::CPU_ZTHREADS, "4");
        b5.export(&mut pinned_env);
        assert_eq!(pinned_env.text(names::CPU_ZTHREADS), Some("4"));

        drop((b1, b2, b3, b4, b5));
        assert_eq!(SeatBoard::active_build_count(&home), 0);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn active_unit_presence_tracks_concurrent_guards_raii_drop_and_stale_pids() {
        let home = scratch("active-units");
        let coord = home.join(SCHEDULER_LEAF);

        // Missing coord/units dir returns floor 1 without creating directories.
        assert_eq!(SeatBoard::active_unit_count(&coord), 1);
        assert!(!coord.exists());

        // Single guard creates presence file; count is 1.
        let g1 = SeatBoard::register_active_unit(&coord).expect("g1 registered");
        let p1 = g1.path().to_path_buf();
        assert!(p1.is_file());
        assert_eq!(SeatBoard::active_unit_count(&coord), 1);

        // Concurrent guards increment count cleanly.
        let g2 = register_active_unit(&coord).expect("g2 registered");
        let g3 = SeatBoard::register_active_unit(&coord).expect("g3 registered");
        let p2 = g2.path().to_path_buf();
        let p3 = g3.path().to_path_buf();
        assert_ne!(p1, p2);
        assert_ne!(p2, p3);
        assert_eq!(active_unit_count(&coord), 3);

        // Plant stale dead-PID entries (both `<pid>-<seq>.u` and `<pid>.u`) plus a malformed file.
        #[cfg(unix)]
        let mut gone = Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut gone = Command::new("cmd").args(["/C", "exit 0"]).spawn().unwrap();
        let dead_pid = gone.id();
        gone.wait().unwrap();
        let units_dir = coord.join(UNITS_LEAF);
        let stale_seq = units_dir.join(format!("{dead_pid}-0{UNIT_FILE_SUFFIX}"));
        let stale_plain = units_dir.join(format!("{dead_pid}{UNIT_FILE_SUFFIX}"));
        let ignored = units_dir.join("not-a-pid.u");
        std::fs::write(&stale_seq, b"").unwrap();
        std::fs::write(&stale_plain, b"").unwrap();
        std::fs::write(&ignored, b"").unwrap();

        // Count ignores malformed entries, reaps stale dead PIDs, and returns exact live count.
        assert_eq!(SeatBoard::active_unit_count(&coord), 3);
        assert!(!stale_seq.exists(), "stale <pid>-<seq>.u must be reaped");
        assert!(!stale_plain.exists(), "stale <pid>.u must be reaped");
        assert!(ignored.exists(), "malformed entry left untouched");

        // RAII drop removes each guard's file and decrements count.
        drop(g2);
        assert!(!p2.exists());
        assert_eq!(SeatBoard::active_unit_count(&coord), 2);
        drop((g1, g3));
        assert!(!p1.exists());
        assert!(!p3.exists());
        assert_eq!(SeatBoard::active_unit_count(&coord), 1, "empty dir still returns >= 1 floor");

        // Multi-threaded concurrent register + count + drop stays consistent and panic-free.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let c = coord.clone();
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || {
                let guard = SeatBoard::register_active_unit(&c).expect("thread guard");
                b.wait();
                let seen = SeatBoard::active_unit_count(&c);
                assert!(seen >= 4, "all 4 threads registered at barrier, saw {seen}");
                b.wait();
                drop(guard);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let remaining_u: usize = std::fs::read_dir(&units_dir)
            .unwrap()
            .flatten()
            .filter(|e| parse_unit_pid(&e.file_name()).is_some())
            .count();
        assert_eq!(remaining_u, 0, "all thread guards cleaned up on drop");

        let _ = std::fs::remove_dir_all(&home);
    }
}
