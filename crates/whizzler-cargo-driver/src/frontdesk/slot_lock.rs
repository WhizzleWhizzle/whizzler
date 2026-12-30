//! Lock-free concurrent target-directory slot isolation.
//!
//! When another Cargo or Whizzler process already holds Cargo's lock on `target/`
//! (`.cargo-lock`, `.cargo-build-lock`, or `.cargo-artifact-lock`), concurrent
//! `test`, `check`, and `clippy` invocations automatically lease an unlocked,
//! depot-backed slot directory under `<home>/slots/<ws-hash>/<idx>` instead of
//! stalling on `"Blocking waiting for file lock on build directory"`.
//!
//! Placing slots under `$WHIZZLER_HOME/slots/` keeps them on the same filesystem
//! as `$WHIZZLER_HOME/depot` (guaranteeing APFS/reflink CoW clones succeed without
//! `EXDEV`), immune to `cargo clean` on `target/`, and invisible to `git status`.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// Maximum concurrent lock-free slots per workspace before falling back to waiting.
const MAX_SLOTS: u32 = 16;

/// Lockfile names Cargo uses across versions (classic `<target>/.cargo-lock` and
/// Cargo 1.91+/1.101+ `<shelf>/.cargo-{lock,build-lock,artifact-lock}`).
const CARGO_LOCK_FILES: [&str; 3] = [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"];

/// Whizzler's own per-slot lease file held for the entire `frontdesk` invocation
/// (eliminating pre-Cargo `sync_shelf_config_id` / `try_cast` / `hotedit` races).
const SLOT_LEASE_LEAF: &str = ".wz-slot.lock";

/// Timestamp marker updated whenever a slot is leased, used by idle slot GC.
const SLOT_USED_LEAF: &str = ".wz-slot.used";

/// Default idle age after which unlocked slots are reclaimed during upkeep (24 hours).
pub const SLOT_GC_MAX_AGE: Duration = Duration::from_secs(24 * 3600);

/// Policy controlling automatic lock-free slot fallback (`WHIZZLER_LOCK_SLOTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPolicy {
    /// Disabled (`WHIZZLER_LOCK_SLOTS=0` / `off` / `false`).
    Off,
    /// Enabled for commands whose users do not expect binaries at `target/<profile>/<bin>`
    /// (`test`, `t`, `check`, `c`, `clippy`). This is the default.
    NonArtifact,
    /// Enabled for all Cargo build-class commands (`WHIZZLER_LOCK_SLOTS=all`).
    All,
}

impl SlotPolicy {
    pub fn from_env(env: &ConductorEnv) -> Self {
        match env.text("WHIZZLER_LOCK_SLOTS").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false" | "no") => Self::Off,
            Some("all") => Self::All,
            _ => Self::NonArtifact,
        }
    }

    pub fn applies_to(self, subcommand: &str) -> bool {
        match self {
            Self::Off => false,
            Self::NonArtifact => matches!(subcommand, "test" | "t" | "check" | "c" | "clippy"),
            Self::All => true,
        }
    }
}

/// Active exclusive lease on a lock-free target slot directory.
/// Kept alive for the full duration of `BuildErrand::carry_out` so no second
/// concurrent Whizzler process picks the same slot before Cargo creates `.cargo-lock`.
pub struct SlotLease {
    pub slot_index: u32,
    pub yard: PathBuf,
    _lease_file: File,
}

/// Returns `true` when any existing Cargo lock file in `shelf` or `yard` is currently
/// exclusively locked by another process. Never creates, truncates, or unlinks any file.
pub fn is_target_locked(yard: &Path, shelf: &Path) -> bool {
    let mut dirs = Vec::with_capacity(2);
    dirs.push(shelf);
    if yard != shelf {
        dirs.push(yard);
    }
    for dir in dirs {
        for leaf in CARGO_LOCK_FILES {
            let path = dir.join(leaf);
            if probe_file_is_locked(&path) {
                return true;
            }
        }
    }
    false
}

/// Non-blocking lock probe on an existing file. Returns `true` ONLY when the file exists
/// and another process currently holds an exclusive lock on it. Drops any acquired lock
/// immediately before returning.
fn probe_file_is_locked(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let file = open_lock_existing(path);
    let Ok(file) = file else {
        return false;
    };
    match file.try_lock() {
        Ok(()) => {
            // Immediately release the probe lock so Cargo can acquire it cleanly.
            drop(file);
            false
        }
        Err(std::fs::TryLockError::WouldBlock) => true,
        Err(std::fs::TryLockError::Error(_)) => false,
    }
}

#[cfg(unix)]
fn open_lock_existing(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
}

#[cfg(not(unix))]
fn open_lock_existing(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().read(true).write(true).open(path)
}

#[cfg(unix)]
fn open_lease_create(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

#[cfg(not(unix))]
fn open_lease_create(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().create(true).read(true).write(true).truncate(false).open(path)
}

/// Stable 16-hex workspace hash keying the per-workspace slot pool under `<home>/slots/`.
fn workspace_slot_key(anchor: &Path) -> String {
    let canon = std::fs::canonicalize(anchor).unwrap_or_else(|_| anchor.to_path_buf());
    let hash = blake3::hash(canon.as_os_str().as_encoded_bytes());
    let hex = hash.to_hex();
    hex[..16].to_string()
}

/// Attempts to acquire a lock-free slot target directory when `yard`/`shelf` is currently
/// locked by another build process.
///
/// Returns `None` (no redirection) when:
/// - slot isolation is disabled for `subcommand`,
/// - `--target-dir` or `CARGO_TARGET_DIR` was explicitly set by the caller,
/// - `yard_is_scratch` is already true,
/// - `yard`/`shelf` is not currently locked, or
/// - all slots `0..MAX_SLOTS` are busy.
#[allow(clippy::too_many_arguments)]
pub fn maybe_lease_slot(
    home: &Path,
    subcommand: &str,
    explicit_yard: bool,
    yard_is_scratch: bool,
    yard: &Path,
    shelf: &Path,
    workspace_anchor: &Path,
    profile_folder: &str,
    target_triple: Option<&str>,
    env: &ConductorEnv,
) -> Option<SlotLease> {
    if yard_is_scratch
        || explicit_yard
        || env.present_value(names::CARGO_TARGET_DIR).is_some()
        || !SlotPolicy::from_env(env).applies_to(subcommand)
    {
        return None;
    }
    if !is_target_locked(yard, shelf) {
        return None;
    }
    lease_free_slot(home, workspace_anchor, profile_folder, target_triple)
}

/// Picks and exclusively leases the lowest unlocked slot `0..MAX_SLOTS` under
/// `<home>/slots/<ws-hash>/<idx>`, also verifying Cargo is not holding any lock inside it.
pub fn lease_free_slot(
    home: &Path,
    workspace_anchor: &Path,
    profile_folder: &str,
    target_triple: Option<&str>,
) -> Option<SlotLease> {
    let ws_root = home.join("slots").join(workspace_slot_key(workspace_anchor));
    if whizzler_depot::mint_owner_dirs(&ws_root).is_err() {
        return None;
    }
    for idx in 0..MAX_SLOTS {
        let slot_yard = ws_root.join(idx.to_string());
        if whizzler_depot::mint_owner_dirs(&slot_yard).is_err() {
            continue;
        }
        let lease_path = slot_yard.join(SLOT_LEASE_LEAF);
        let Ok(file) = open_lease_create(&lease_path) else {
            continue;
        };
        if file.try_lock().is_err() {
            continue;
        }
        let mut slot_shelf = slot_yard.clone();
        if let Some(triple) = target_triple {
            slot_shelf.push(triple);
        }
        slot_shelf.push(profile_folder);
        // Guard against a detached Cargo process (e.g. background cast/hotedit lister)
        // still holding Cargo's lock inside this slot after the previous frontdesk exited.
        if is_target_locked(&slot_yard, &slot_shelf) {
            drop(file);
            continue;
        }
        let _ = std::fs::write(slot_yard.join(SLOT_USED_LEAF), b"1");
        return Some(SlotLease {
            slot_index: idx,
            yard: slot_yard,
            _lease_file: file,
        });
    }
    None
}

/// Best-effort garbage collection of idle unlocked slot directories older than `max_age`.
/// Never removes a slot whose `.wz-slot.lock` or Cargo lock is currently held.
pub fn gc_idle_slots(home: &Path, max_age: Duration) -> usize {
    let slots_root = home.join("slots");
    let Ok(ws_entries) = std::fs::read_dir(&slots_root) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for ws_entry in ws_entries.flatten() {
        let ws_path = ws_entry.path();
        if !std::fs::symlink_metadata(&ws_path).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        let Ok(slot_entries) = std::fs::read_dir(&ws_path) else {
            continue;
        };
        let mut remaining = 0usize;
        for slot_entry in slot_entries.flatten() {
            let slot_path = slot_entry.path();
            if !std::fs::symlink_metadata(&slot_path).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            if try_remove_idle_slot(&slot_path, now, max_age) {
                removed += 1;
            } else {
                remaining += 1;
            }
        }
        if remaining == 0 {
            let _ = std::fs::remove_dir(&ws_path);
        }
    }
    removed
}

fn try_remove_idle_slot(slot_path: &Path, now: SystemTime, max_age: Duration) -> bool {
    let stamp_path = slot_path.join(SLOT_USED_LEAF);
    let mtime = std::fs::metadata(&stamp_path)
        .or_else(|_| std::fs::metadata(slot_path))
        .and_then(|m| m.modified())
        .ok();
    let Some(mtime) = mtime else {
        return false;
    };
    if now.duration_since(mtime).unwrap_or_default() < max_age {
        return false;
    }
    let lease_path = slot_path.join(SLOT_LEASE_LEAF);
    let Ok(file) = open_lease_create(&lease_path) else {
        return false;
    };
    if file.try_lock().is_err() {
        return false;
    }
    let debug_shelf = slot_path.join("debug");
    let release_shelf = slot_path.join("release");
    if is_target_locked(slot_path, &debug_shelf) || is_target_locked(slot_path, &release_shelf) {
        return false;
    }
    // Rename aside atomically before removing so concurrent readers never see half-deleted trees.
    let parent = slot_path.parent().unwrap_or(slot_path);
    let leaf = slot_path.file_name().and_then(OsStr::to_str).unwrap_or("slot");
    let tomb = parent.join(format!(".gc-{leaf}-{}", std::process::id()));
    let target = if std::fs::rename(slot_path, &tomb).is_ok() { tomb } else { slot_path.to_path_buf() };
    drop(file);
    std::fs::remove_dir_all(&target).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wz-slot-lock-{tag}-{}-{}",
            std::process::id(),
            crate::session::epoch_micros()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn probes_shelf_and_yard_lockfiles_without_creating_them() {
        let root = scratch_dir("probe");
        let yard = root.join("target");
        let shelf = yard.join("debug");
        std::fs::create_dir_all(&shelf).unwrap();

        assert!(!is_target_locked(&yard, &shelf));
        assert!(!shelf.join(".cargo-lock").exists());
        assert!(!yard.join(".cargo-lock").exists());

        // Hold an exclusive lock on Cargo 1.101's `<shelf>/.cargo-build-lock`.
        let lock_path = shelf.join(".cargo-build-lock");
        let held = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(&lock_path).unwrap();
        held.try_lock().unwrap();
        assert!(is_target_locked(&yard, &shelf));

        drop(held);
        assert!(!is_target_locked(&yard, &shelf));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn leases_distinct_slots_under_contention_and_respects_policy() {
        let root = scratch_dir("lease");
        let home = root.join("home");
        let ws = root.join("ws");
        let yard = ws.join("target");
        let shelf = yard.join("debug");
        std::fs::create_dir_all(&shelf).unwrap();

        let held = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(shelf.join(".cargo-lock"))
            .unwrap();
        held.try_lock().unwrap();

        let env = ConductorEnv::from_text_pairs(&[]);
        // Default policy skips `build` (users expect binaries in target/debug) and isolates `test`.
        assert!(maybe_lease_slot(&home, "build", false, false, &yard, &shelf, &ws, "debug", None, &env).is_none());

        let lease0 = maybe_lease_slot(&home, "test", false, false, &yard, &shelf, &ws, "debug", None, &env)
            .expect("slot 0 leased while target locked");
        assert_eq!(lease0.slot_index, 0);

        let lease1 = maybe_lease_slot(&home, "test", false, false, &yard, &shelf, &ws, "debug", None, &env)
            .expect("slot 1 leased while slot 0 held");
        assert_eq!(lease1.slot_index, 1);
        assert_ne!(lease0.yard, lease1.yard);

        // Explicit --target-dir or WHIZZLER_LOCK_SLOTS=0 disables slot redirection.
        assert!(maybe_lease_slot(&home, "test", true, false, &yard, &shelf, &ws, "debug", None, &env).is_none());
        let mut off_env = ConductorEnv::from_text_pairs(&[]);
        off_env.set("WHIZZLER_LOCK_SLOTS", "0");
        assert!(maybe_lease_slot(&home, "test", false, false, &yard, &shelf, &ws, "debug", None, &off_env).is_none());

        // Dropping lease0 allows immediate reuse of slot 0 (keeping warm slot warm).
        drop(lease0);
        let reused0 = maybe_lease_slot(&home, "check", false, false, &yard, &shelf, &ws, "debug", None, &env)
            .expect("slot 0 reused");
        assert_eq!(reused0.slot_index, 0);

        drop(reused0);
        drop(lease1);
        drop(held);
        assert_eq!(gc_idle_slots(&home, Duration::ZERO), 2);

        let _ = std::fs::remove_dir_all(&root);
    }
}
