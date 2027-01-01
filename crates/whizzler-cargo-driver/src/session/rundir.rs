//! The private per-build session directory (§3.5 "Outside the home directory", D5).

use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::{
    envplan::{child::ConductorEnv, names},
    seams::RunDirLayout,
};

/// Every session directory's name starts with this.
pub const RUN_DIR_PREFIX: &str = "wz-run-";
/// The session log inside a session directory.
pub const EVENTS_LEAF: &str = "events.tsv";
/// Per-build memos.
pub const MEMOS_LEAF: &str = "memos";
/// Cached `xcrun` answers for the linker role (`<cc>\n<sdk>\n`).
pub const LINKER_ANSWERS_LEAF: &str = "xcrun-answers";
/// Paths of rlibs dropped by a fail-closed delta link (§2.5).
pub const DELTA_DROPPED_LEAF: &str = "delta-dropped";
/// Deferred toolchain content fingerprint published once background `compiler-id` finishes.
pub const TC_FINGERPRINT_LEAF: &str = "tc-fingerprint";

/// A session directory `$TMPDIR/wz-run-<16 random hex>/` (0700); removed on drop.
pub struct RunDir {
    pub layout: RunDirLayout,
}

impl RunDir {
    /// Creates the directory, an empty `events.tsv` (0600), `memos/`, and an owner record.
    pub fn open(tmp: &Path) -> io::Result<RunDir> {
        std::fs::create_dir_all(tmp)?;
        let dir = mint_fresh_dir(tmp)?;
        let made = RunDir { layout: RunDirLayout::under(&dir) };
        whizzler_depot::mint_owner_file(&made.layout.events)?;
        whizzler_depot::mint_owner_dirs(&made.layout.memos)?;
        let mut owner = whizzler_depot::mint_owner_file(&dir.join(OWNER_LEAF))?;
        io::Write::write_all(&mut owner, format!("{}\n", std::process::id()).as_bytes())?;
        Ok(made)
    }

    /// Sets `__WHIZZLER_SESSION` to the events file.
    pub fn export(&self, env: &mut ConductorEnv) {
        env.set(names::SESSION, self.layout.events.as_os_str());
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.layout.dir);
    }
}

/// Creates a new, owner-only directory with a random name (never reuses an existing one).
fn mint_fresh_dir(tmp: &Path) -> io::Result<PathBuf> {
    let builder = crate::chores::burrow::owner_dir_builder();
    let mut collision = io::Error::other("no attempt");
    for _ in 0..16 {
        let dir = tmp.join(format!("{RUN_DIR_PREFIX}{}", super::mint_token_hex()));
        match builder.create(&dir) {
            // A name clash: draw another token.
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => collision = e,
            made => return made.map(|()| dir),
        }
    }
    Err(collision)
}

/// Where session directories live: `TMPDIR` from `env`, else the system temp dir.
pub fn session_tmp_dir(env: &ConductorEnv) -> PathBuf {
    if !cfg!(windows)
        && let Some(dir) = env.present_value(names::TMPDIR).map(PathBuf::from)
        && dir.is_absolute()
    {
        return dir;
    }
    std::env::temp_dir()
}

/// The pid of the front end that owns the directory (written by `RunDir::open`, read
/// by the crash sweep).
pub const OWNER_LEAF: &str = "owner";
/// A leftover must be at least this old before the sweep considers it.
pub const LEFTOVER_AGE_SECS: u64 = 60;
/// The sweep looks at no more than this many directory entries…
pub const SWEEP_SCAN_LIMIT_COUNT: usize = 4096;
/// …and removes no more than this many leftovers per run.
pub const SWEEP_REMOVE_LIMIT_COUNT: usize = 64;
/// Minimum interval between automatic `$TMPDIR` crash-leftover sweeps.
pub const SWEEP_INTERVAL_SECS: u64 = 600;
/// Rate-limit stamp file under `$WHIZZLER_HOME/cache/`.
const SWEEP_STAMP_LEAF: &str = "tmp-sweep.stamp";
/// Without a liveness check (neither Unix nor Windows) a leftover must be this old.
#[cfg(not(any(unix, windows)))]
const LEFTOVER_AGE_NO_PID_SECS: u64 = 24 * 3600;

fn sweep_stamp_path(home: &Path) -> PathBuf {
    home.join("cache").join(SWEEP_STAMP_LEAF)
}

/// True when the last `$TMPDIR` leftover sweep is missing or older than [`SWEEP_INTERVAL_SECS`].
pub fn sweep_is_due(home: &Path, now: SystemTime) -> bool {
    let stamp = sweep_stamp_path(home);
    std::fs::metadata(stamp)
        .ok()
        .and_then(|meta| meta.modified().ok())
        .and_then(|mtime| now.duration_since(mtime).ok())
        .is_none_or(|age| age >= Duration::from_secs(SWEEP_INTERVAL_SECS))
}

/// Updates the rate-limit stamp under `<home>/cache/tmp-sweep.stamp`.
fn touch_sweep_stamp(home: &Path) {
    let stamp = sweep_stamp_path(home);
    if let Some(parent) = stamp.parent()
        && whizzler_depot::mint_owner_dirs(parent).is_ok()
    {
        let _ = whizzler_depot::swap_in_owner_note(&stamp, b"");
    }
}

/// Runs [`sweep_crash_leftovers`] off the startup critical path on a lightweight background
/// thread, rate-limited to at most once every [`SWEEP_INTERVAL_SECS`] (10 minutes) via
/// `<home>/cache/tmp-sweep.stamp`. Returns `None` when skipped or thread spawn fails.
pub fn spawn_crash_leftover_sweep(tmp: PathBuf, home: PathBuf) -> Option<std::thread::JoinHandle<()>> {
    if !sweep_is_due(&home, SystemTime::now()) {
        return None;
    }
    std::thread::Builder::new()
        .name("wz-tmp-sweep".into())
        .spawn(move || {
            touch_sweep_stamp(&home);
            sweep_crash_leftovers(&tmp);
        })
        .ok()
}

/// Removes `wz-run-*` directories left by crashed builds of this user (owner gone).
pub fn sweep_crash_leftovers(tmp: &Path) {
    let Ok(entries) = std::fs::read_dir(tmp) else { return };
    let now = SystemTime::now();
    let mut removed = 0;
    for entry in entries.take(SWEEP_SCAN_LIMIT_COUNT).flatten() {
        if removed >= SWEEP_REMOVE_LIMIT_COUNT {
            break;
        }
        let name = entry.file_name();
        if !name.to_str().is_some_and(|n| n.starts_with(RUN_DIR_PREFIX)) {
            continue;
        }
        let path = entry.path();
        if leftover_is_abandoned(&path, now) && std::fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
}

/// True for a real directory (not a symlink) of this user, older than the leftover age,
/// whose recorded owner process is gone.
fn leftover_is_abandoned(path: &Path, now: SystemTime) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return false };
    if !meta.file_type().is_dir() {
        return false;
    }
    let age = meta.modified().ok().and_then(|m| now.duration_since(m).ok()).unwrap_or(Duration::ZERO);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions and cannot fail.
        if meta.uid() != unsafe { libc::geteuid() } || age < Duration::from_secs(LEFTOVER_AGE_SECS) {
            return false;
        }
        match recorded_owner(path) {
            Some(pid) => !pid_still_runs(pid),
            // No readable owner record: only an old enough directory is treated as abandoned.
            None => age >= Duration::from_secs(10 * LEFTOVER_AGE_SECS),
        }
    }
    #[cfg(windows)]
    {
        if age < Duration::from_secs(LEFTOVER_AGE_SECS) {
            return false;
        }
        match recorded_owner(path) {
            Some(pid) => !pid_still_runs(pid),
            // No readable owner record: only an old enough directory is treated as abandoned.
            None => age >= Duration::from_secs(10 * LEFTOVER_AGE_SECS),
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        age >= Duration::from_secs(LEFTOVER_AGE_NO_PID_SECS)
    }
}

#[cfg(any(unix, windows))]
fn recorded_owner(dir: &Path) -> Option<u32> {
    let record = dir.join(OWNER_LEAF);
    if !std::fs::symlink_metadata(&record).ok()?.file_type().is_file() {
        return None;
    }
    std::fs::read_to_string(record).ok()?.trim().parse::<u32>().ok().filter(|pid| *pid > 0)
}

/// `kill(pid, 0)`: alive unless the process does not exist (ESRCH).
#[cfg(unix)]
fn pid_still_runs(pid: u32) -> bool {
    let Ok(raw) = libc::pid_t::try_from(pid) else {
        return false;
    };
    // SAFETY: signal 0 only checks for existence and permission; it delivers nothing.
    match unsafe { libc::kill(raw, 0) } {
        0 => true,
        _ => io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH),
    }
}

/// Windows: `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetExitCodeProcess == STILL_ACTIVE`.
/// Treats `ERROR_ACCESS_DENIED` (and other non-`ERROR_INVALID_PARAMETER` failures) conservatively
/// as alive so directories owned by another/elevated process are never swept.
#[cfg(windows)]
fn pid_still_runs(pid: u32) -> bool {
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

    if pid == 0 {
        return false;
    }
    // SAFETY: plain kernel32 calls querying process liveness for a numeric pid.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return io::Error::last_os_error().raw_os_error() != Some(ERROR_INVALID_PARAMETER);
    }
    let mut exit_code = STILL_ACTIVE;
    // SAFETY: `handle` is valid and closed immediately after querying.
    let queried = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    unsafe { CloseHandle(handle) };
    queried == 0 || exit_code == STILL_ACTIVE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let base = if cfg!(unix) { PathBuf::from("/tmp/partB-sb") } else { std::env::temp_dir() };
        crate::chores::burrow::scratch_den_in(&base, &format!("rundir-{tag}"))
    }

    #[test]
    fn rundir_creates_private_layout_and_removes_it_on_drop() {
        let tmp = scratch("open");
        let run = RunDir::open(&tmp).unwrap();
        let dir = run.layout.dir.clone();
        assert!(dir.file_name().unwrap().to_str().unwrap().starts_with(RUN_DIR_PREFIX));
        assert_eq!(dir.file_name().unwrap().len(), RUN_DIR_PREFIX.len() + 16);
        assert!(run.layout.events.is_file());
        assert_eq!(std::fs::metadata(&run.layout.events).unwrap().len(), 0);
        assert!(run.layout.memos.is_dir());
        assert_eq!(run.layout.linker_answers, dir.join("xcrun-answers"));
        assert_eq!(run.layout.delta_dropped, dir.join("delta-dropped"));
        #[cfg(unix)]
        {
            let modes = [&dir, &run.layout.events].map(|p| crate::chores::burrow::perm_bits(p));
            assert_eq!(modes, [0o700, 0o600]);
        }
        let mut env = ConductorEnv::default();
        run.export(&mut env);
        assert_eq!(env.get(names::SESSION), Some(run.layout.events.as_os_str()));
        drop(run);
        assert!(!dir.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rundir_tmp_dir_prefers_an_absolute_tmpdir() {
        let env = ConductorEnv::seeded_with([(names::TMPDIR.into(), "/x/tmp".into())]);
        if cfg!(windows) {
            assert_eq!(session_tmp_dir(&env), std::env::temp_dir());
        } else {
            assert_eq!(session_tmp_dir(&env), PathBuf::from("/x/tmp"));
        }
        let relative = ConductorEnv::seeded_with([(names::TMPDIR.into(), "rel".into())]);
        assert_eq!(session_tmp_dir(&relative), std::env::temp_dir());
    }

    #[cfg(unix)]
    #[test]
    fn rundir_sweep_removes_only_dead_owner_dirs() {
        use std::process::Command;
        let tmp = scratch("sweep");
        let old = std::time::SystemTime::now() - Duration::from_secs(2 * LEFTOVER_AGE_SECS);
        let age = |dir: &Path| {
            let f = std::fs::File::open(dir).unwrap();
            f.set_modified(old).unwrap();
        };
        // A finished child gives a pid that no longer exists.
        let mut child = Command::new("true").spawn().unwrap();
        let dead_pid = child.id();
        child.wait().unwrap();
        let dead = tmp.join("wz-run-dead0000000000000");
        std::fs::create_dir(&dead).unwrap();
        std::fs::write(dead.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();
        age(&dead);
        let alive = tmp.join("wz-run-live0000000000000");
        std::fs::create_dir(&alive).unwrap();
        std::fs::write(alive.join(OWNER_LEAF), format!("{}\n", std::process::id())).unwrap();
        age(&alive);
        let young = tmp.join("wz-run-young000000000000");
        std::fs::create_dir(&young).unwrap();
        std::fs::write(young.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();
        let other = tmp.join("not-ours");
        std::fs::create_dir(&other).unwrap();
        std::fs::write(other.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();
        age(&other);
        let target = tmp.join("elsewhere");
        std::fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, tmp.join("wz-run-link000000000000")).unwrap();
        sweep_crash_leftovers(&tmp);
        assert!(!dead.exists(), "dead owner swept");
        assert!(alive.exists(), "live owner kept");
        assert!(young.exists(), "young dir kept");
        assert!(other.exists(), "foreign name kept");
        assert!(target.exists() && tmp.join("wz-run-link000000000000").symlink_metadata().is_ok(), "symlink not followed");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn windows_rundir_sweep_removes_only_dead_owner_dirs() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::process::Command;

        const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

        let tmp = scratch("win-sweep");
        let old = SystemTime::now() - Duration::from_secs(2 * LEFTOVER_AGE_SECS);
        let age = |dir: &Path, when: SystemTime| {
            let f = std::fs::OpenOptions::new()
                .access_mode(FILE_WRITE_ATTRIBUTES)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .open(dir)
                .unwrap();
            f.set_modified(when).unwrap();
        };

        // A finished child gives a pid that no longer exists.
        let mut child = Command::new("cmd").args(["/C", "exit 0"]).spawn().unwrap();
        let dead_pid = child.id();
        child.wait().unwrap();

        assert!(pid_still_runs(std::process::id()), "current process must be alive");
        assert!(!pid_still_runs(dead_pid), "reaped child must not be alive");
        assert!(!pid_still_runs(0), "pid 0 is not a live build owner");

        let dead = tmp.join("wz-run-dead0000000000000");
        std::fs::create_dir(&dead).unwrap();
        std::fs::write(dead.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();
        age(&dead, old);

        let alive = tmp.join("wz-run-live0000000000000");
        std::fs::create_dir(&alive).unwrap();
        std::fs::write(alive.join(OWNER_LEAF), format!("{}\n", std::process::id())).unwrap();
        age(&alive, old);

        let young = tmp.join("wz-run-young000000000000");
        std::fs::create_dir(&young).unwrap();
        std::fs::write(young.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();

        let other = tmp.join("not-ours");
        std::fs::create_dir(&other).unwrap();
        std::fs::write(other.join(OWNER_LEAF), format!("{dead_pid}\n")).unwrap();
        age(&other, old);

        // Missing owner file stays protected until 10 * LEFTOVER_AGE_SECS.
        let missing_owner_recent = tmp.join("wz-run-noown00000000000");
        std::fs::create_dir(&missing_owner_recent).unwrap();
        age(&missing_owner_recent, old);

        let missing_owner_ancient = tmp.join("wz-run-old0000000000000");
        std::fs::create_dir(&missing_owner_ancient).unwrap();
        age(&missing_owner_ancient, SystemTime::now() - Duration::from_secs(11 * LEFTOVER_AGE_SECS));

        sweep_crash_leftovers(&tmp);
        assert!(!dead.exists(), "dead owner swept after LEFTOVER_AGE_SECS (60s)");
        assert!(alive.exists(), "live owner kept");
        assert!(young.exists(), "young dir kept");
        assert!(other.exists(), "foreign name kept");
        assert!(missing_owner_recent.exists(), "ownerless dir younger than 10*60s kept");
        assert!(!missing_owner_ancient.exists(), "ownerless dir older than 10*60s swept");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rundir_background_sweep_is_throttled_by_stamp_file() {
        let base = scratch("sweep-throttle");
        let tmp = base.join("tmp");
        let home = base.join("home");
        std::fs::create_dir_all(&tmp).unwrap();
        let now = SystemTime::now();
        assert!(sweep_is_due(&home, now), "missing stamp means sweep is due");

        // First call spawns a background sweep and writes the stamp file.
        let handle = spawn_crash_leftover_sweep(tmp.clone(), home.clone()).expect("first sweep spawns");
        handle.join().unwrap();
        let stamp = sweep_stamp_path(&home);
        assert!(stamp.is_file(), "stamp file written under <home>/cache/");
        assert!(!sweep_is_due(&home, SystemTime::now()), "recent stamp suppresses immediate re-sweep");
        assert!(
            spawn_crash_leftover_sweep(tmp.clone(), home.clone()).is_none(),
            "second call within SWEEP_INTERVAL_SECS skips spawning a thread"
        );

        // Once the stamp ages past SWEEP_INTERVAL_SECS, sweep becomes due again.
        let future = SystemTime::now() + Duration::from_secs(SWEEP_INTERVAL_SECS + 5);
        assert!(sweep_is_due(&home, future), "expired stamp makes sweep due again");

        let _ = std::fs::remove_dir_all(&base);
    }
}
