//! Lock-aware, `hotedit`/`cast`-pinned sweeping of superseded Cargo hashed artifacts
//! inside a profile directory (`target/<profile>/`).
//!
//! Removes strictly superseded `<prefix>-<16hex>` binaries, libraries, companion files
//! (`.d`, `.wzid`, `.pdb`, `.o`, `.dSYM`), and orphaned `.fingerprint/<pkg>-<16hex>/`
//! directories older than `SweepPlan::grace` while always retaining:
//! - the newest hash group for every crate/binary prefix,
//! - every file or hash referenced by `.whizzler-delta/hot-state.json` or `.wz-noop-seal`,
//! - top-level uplifted executables, `.whizzler-delta/`, `.whizzler-check/`, `incremental/`,
//!   `build/`, `.wz-*` state files, `.cargo-lock`, and all symlinks.

use std::collections::{BTreeMap, HashSet};
use std::fs::{File, Metadata};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::tally::{age_of, allocated_of, dir_footprint, list_entries, mtime_of};
use crate::fsguard::{erase_path, open_unfollowed, swap_in_owner_note, unix_now};

/// `WHIZZLER_TARGET_SWEEP`: default-on switch for background target/ sweeping (`0` disables).
pub const ENV_TARGET_SWEEP: &str = "WHIZZLER_TARGET_SWEEP";

/// Default grace window protecting older superseded artifacts in `target/<profile>/` (1 hour).
pub const SWEEP_GRACE: Duration = Duration::from_secs(3600);
/// Minimum interval between detached background sweeps per profile shelf (15 minutes).
pub const SWEEP_COOLDOWN: Duration = Duration::from_secs(900);

const CARGO_LOCK_LEAVES: [&str; 2] = [".cargo-lock", ".cargo-build-lock"];
const DELTA_DIR_LEAF: &str = ".whizzler-delta";
const HOT_STATE_LEAVES: [&str; 2] = ["hot-state.json", "hot-state-test.json"];
const HOT_PENDING_LEAVES: [&str; 2] = ["hot-state.pending", "hot-state-test.pending"];
const NOOP_SEAL_LEAF: &str = ".wz-noop-seal";
const PENDING_BUSY_MAX_AGE: Duration = Duration::from_secs(600);
const PIN_JSON_LIMIT_BYTES: u64 = 16 << 20;

/// What `sweep_profile_dir` should remove.
#[derive(Clone, Copy, Debug)]
pub struct SweepPlan {
    pub grace: Duration,
    pub dry_run: bool,
}

impl Default for SweepPlan {
    fn default() -> Self {
        Self { grace: SWEEP_GRACE, dry_run: false }
    }
}

/// Summary of one `sweep_profile_dir` pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SweepReport {
    pub groups_removed: u64,
    pub files_removed: u64,
    pub bytes_freed: u64,
    pub grace_spared: u64,
    pub pinned_spared: u64,
    pub skipped_busy: bool,
    pub dry_run: bool,
}

/// Non-blocking exclusive lock guard on Cargo's `<target>/.cargo-lock` (never deletes or truncates).
struct CargoLockGuard {
    _file: Option<File>,
}

enum LockAttempt {
    Acquired(CargoLockGuard),
    Busy,
}

fn find_cargo_lock(shelf: &Path) -> Option<PathBuf> {
    let mut cursor = Some(shelf);
    for _ in 0..4 {
        let Some(dir) = cursor else { break };
        for leaf in CARGO_LOCK_LEAVES {
            let cand = dir.join(leaf);
            if let Ok(meta) = std::fs::symlink_metadata(&cand)
                && meta.is_file()
            {
                return Some(cand);
            }
        }
        cursor = dir.parent();
    }
    None
}

#[cfg(unix)]
fn try_lock_cargo_target(shelf: &Path) -> LockAttempt {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    let Some(lock_path) = find_cargo_lock(shelf) else {
        return LockAttempt::Acquired(CargoLockGuard { _file: None });
    };
    let Ok(file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(&lock_path)
    else {
        return LockAttempt::Busy;
    };
    // SAFETY: valid file descriptor owned by `file`.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return LockAttempt::Busy;
    }
    LockAttempt::Acquired(CargoLockGuard { _file: Some(file) })
}

#[cfg(windows)]
fn try_lock_cargo_target(shelf: &Path) -> LockAttempt {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut std::ffi::c_void,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut std::ffi::c_void,
            flags: u32,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;

    let Some(lock_path) = find_cargo_lock(shelf) else {
        return LockAttempt::Acquired(CargoLockGuard { _file: None });
    };
    let Ok(file) = std::fs::OpenOptions::new().read(true).write(true).open(&lock_path) else {
        return LockAttempt::Busy;
    };
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    // SAFETY: valid handle and zeroed OVERLAPPED.
    let ok = unsafe {
        LockFileEx(
            file.as_raw_handle().cast(),
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            u32::MAX,
            u32::MAX,
            &mut overlapped,
        )
    };
    if ok == 0 {
        return LockAttempt::Busy;
    }
    LockAttempt::Acquired(CargoLockGuard { _file: Some(file) })
}

#[cfg(not(any(unix, windows)))]
fn try_lock_cargo_target(_shelf: &Path) -> LockAttempt {
    LockAttempt::Acquired(CargoLockGuard { _file: None })
}

fn hot_state_pending_busy(shelf: &Path, now: SystemTime) -> bool {
    let delta = shelf.join(DELTA_DIR_LEAF);
    HOT_PENDING_LEAVES.iter().any(|leaf| {
        std::fs::symlink_metadata(delta.join(leaf))
            .is_ok_and(|meta| age_of(&meta, now) < PENDING_BUSY_MAX_AGE)
    })
}

#[derive(Default)]
struct PinSet {
    names: HashSet<String>,
    hashes: HashSet<String>,
}

impl PinSet {
    fn pin_path_str(&mut self, raw: &str) {
        let p = Path::new(raw);
        if let Some(leaf) = p.file_name().and_then(|n| n.to_str()) {
            self.names.insert(leaf.to_string());
            if let Some((_, hash)) = parse_hashed_stem(leaf) {
                self.hashes.insert(hash);
            }
        }
    }
}

fn read_json_capped(path: &Path) -> io::Result<Option<serde_json::Value>> {
    let file = match open_unfollowed(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > PIN_JSON_LIMIT_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unreadable pin metadata"));
    }
    let mut buf = Vec::new();
    file.take(PIN_JSON_LIMIT_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > PIN_JSON_LIMIT_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "pin metadata too large"));
    }
    let val = serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

/// Collects pinned filenames and 16-hex hashes from `.whizzler-delta/hot-state.json` and
/// `.wz-noop-seal`. Fails closed (`None`) if either exists on disk but cannot be parsed.
fn collect_pins(shelf: &Path) -> Option<PinSet> {
    let mut pins = PinSet::default();
    let delta = shelf.join(DELTA_DIR_LEAF);
    for leaf in HOT_STATE_LEAVES {
        let hot_path = delta.join(leaf);
        match read_json_capped(&hot_path) {
            Ok(Some(doc)) => {
                if let Some(gears) = doc.get("gears").and_then(|v| v.as_array()) {
                    for gear in gears {
                        if let Some(outputs) = gear.get("outputs").and_then(|v| v.as_array()) {
                            for out in outputs.iter().filter_map(|v| v.as_str()) {
                                pins.pin_path_str(out);
                            }
                        }
                    }
                }
                if let Some(scripts) = doc.get("open_scripts").and_then(|v| v.as_array()) {
                    for script in scripts {
                        if let Some(exe) = script.get("exe").and_then(|v| v.as_str()) {
                            pins.pin_path_str(exe);
                        }
                    }
                }
                if let Some(harnesses) = doc.get("test_harnesses").and_then(|v| v.as_array()) {
                    for h in harnesses {
                        if let Some(exe) = h.get("exe").and_then(|v| v.as_str()) {
                            pins.pin_path_str(exe);
                        }
                    }
                }
            }
            Ok(None) => {}
            Err(_) => return None,
        }
    }
    let seal_path = shelf.join(NOOP_SEAL_LEAF);
    match read_json_capped(&seal_path) {
        Ok(Some(doc)) => {
            if let Some(outputs) = doc.get("outputs").and_then(|v| v.as_array()) {
                for row in outputs {
                    if let Some(rel) = row.get(0).and_then(|v| v.as_str()) {
                        pins.pin_path_str(rel);
                    }
                }
            }
        }
        Ok(None) => {}
        Err(_) => return None,
    }
    Some(pins)
}

/// Parses a Cargo hashed artifact entry name `<prefix>-<16hex>[.<ext>...]` into `(prefix, hash16)`.
/// Rejects dotfiles (such as `.wz~*`) and non-hex suffixes.
pub(crate) fn parse_hashed_stem(name: &str) -> Option<(String, String)> {
    if name.is_empty() || name.starts_with('.') {
        return None;
    }
    let dash = name.rfind('-')?;
    let prefix = &name[..dash];
    if prefix.is_empty() {
        return None;
    }
    let after_dash = &name[dash + 1..];
    let hash_part = match after_dash.find('.') {
        Some(dot) => &after_dash[..dot],
        None => after_dash,
    };
    if hash_part.len() != 16 || !hash_part.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    Some((prefix.to_string(), hash_part.to_string()))
}

struct HashGroup {
    entries: Vec<(PathBuf, Metadata)>,
    max_mtime: SystemTime,
    pinned: bool,
}

fn entry_bytes(path: &Path, meta: &Metadata) -> (u64, u64) {
    if meta.file_type().is_dir() {
        let (_, alloc) = dir_footprint(path);
        (1, alloc)
    } else {
        (1, allocated_of(meta))
    }
}

fn remove_entry(path: &Path, meta: &Metadata, dry_run: bool) -> Option<(u64, u64)> {
    let (files, bytes) = entry_bytes(path, meta);
    if dry_run {
        return Some((files, bytes));
    }
    #[cfg(not(unix))]
    if !meta.file_type().is_dir() && meta.permissions().readonly() {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(path, perms);
    }
    erase_path(path).ok().map(|()| (files, bytes))
}

/// Sweeps strictly superseded hashed artifacts in `<shelf>/deps/`, `<shelf>/examples/`,
/// and orphaned `<shelf>/.fingerprint/<pkg>-<16hex>/` entries older than `plan.grace`.
pub fn sweep_profile_dir(shelf: &Path, plan: &SweepPlan) -> io::Result<SweepReport> {
    let now = SystemTime::now();
    sweep_profile_dir_at(shelf, plan, now)
}

fn sweep_profile_dir_at(shelf: &Path, plan: &SweepPlan, now: SystemTime) -> io::Result<SweepReport> {
    let mut report = SweepReport { dry_run: plan.dry_run, ..SweepReport::default() };
    let Ok(shelf_meta) = std::fs::symlink_metadata(shelf) else {
        return Ok(report);
    };
    if !shelf_meta.is_dir() || shelf_meta.file_type().is_symlink() {
        return Ok(report);
    }
    let _lock = match try_lock_cargo_target(shelf) {
        LockAttempt::Acquired(guard) => guard,
        LockAttempt::Busy => {
            report.skipped_busy = true;
            return Ok(report);
        }
    };
    if hot_state_pending_busy(shelf, now) {
        report.skipped_busy = true;
        return Ok(report);
    }
    let Some(pins) = collect_pins(shelf) else {
        report.skipped_busy = true;
        return Ok(report);
    };

    let mut kept_hashes: HashSet<String> = pins.hashes.clone();
    let mut removed_hashes: HashSet<String> = HashSet::new();
    let fp_variants = load_fingerprint_variants(&shelf.join(".fingerprint"));

    for subdir in ["deps", "examples"] {
        let dir = shelf.join(subdir);
        let Ok(meta) = std::fs::symlink_metadata(&dir) else { continue };
        if !meta.is_dir() || meta.file_type().is_symlink() {
            continue;
        }
        let Ok(entries) = list_entries(&dir) else { continue };
        let mut by_prefix: BTreeMap<(String, String), BTreeMap<String, HashGroup>> = BTreeMap::new();
        for entry in entries {
            // Never follow or remove symlinks.
            if entry.meta.file_type().is_symlink() {
                continue;
            }
            let Some((prefix, hash)) = parse_hashed_stem(entry.text()) else {
                continue;
            };
            let is_pinned = pins.names.contains(entry.text()) || pins.hashes.contains(&hash);
            let mtime = mtime_of(&entry.meta);
            let variant = fp_variants.get(&hash).cloned().unwrap_or_default();
            let group = by_prefix
                .entry((prefix, variant))
                .or_default()
                .entry(hash)
                .or_insert_with(|| HashGroup {
                    entries: Vec::new(),
                    max_mtime: UNIX_EPOCH,
                    pinned: false,
                });
            if mtime > group.max_mtime {
                group.max_mtime = mtime;
            }
            group.pinned |= is_pinned;
            group.entries.push((entry.path, entry.meta));
        }

        for (_prefix, hashes) in by_prefix {
            let newest = hashes.values().map(|g| g.max_mtime).max().unwrap_or(UNIX_EPOCH);
            for (hash, group) in hashes {
                if group.max_mtime >= newest {
                    kept_hashes.insert(hash);
                    continue;
                }
                if group.pinned {
                    kept_hashes.insert(hash);
                    report.pinned_spared += 1;
                    continue;
                }
                let age = now.duration_since(group.max_mtime).unwrap_or(Duration::ZERO);
                if age < plan.grace {
                    kept_hashes.insert(hash);
                    report.grace_spared += 1;
                    continue;
                }
                let mut removed_any = false;
                for (path, meta) in &group.entries {
                    if let Some((files, bytes)) = remove_entry(path, meta, plan.dry_run) {
                        report.files_removed += files;
                        report.bytes_freed += bytes;
                        removed_any = true;
                    }
                }
                if removed_any {
                    report.groups_removed += 1;
                    removed_hashes.insert(hash);
                }
            }
        }
    }

    // Preserve any hash referenced by `<shelf>/build/<pkg>-<16hex>`.
    let build_dir = shelf.join("build");
    if let Ok(meta) = std::fs::symlink_metadata(&build_dir)
        && meta.is_dir()
        && !meta.file_type().is_symlink()
        && let Ok(entries) = list_entries(&build_dir)
    {
        for entry in entries {
            if let Some((_, hash)) = parse_hashed_stem(entry.text()) {
                kept_hashes.insert(hash);
            }
        }
    }

    // Remove orphaned `.fingerprint/<pkg>-<16hex>` dirs whose hash was swept and is not kept elsewhere.
    let fp_dir = shelf.join(".fingerprint");
    if !removed_hashes.is_empty()
        && let Ok(meta) = std::fs::symlink_metadata(&fp_dir)
        && meta.is_dir()
        && !meta.file_type().is_symlink()
        && let Ok(entries) = list_entries(&fp_dir)
    {
        for entry in entries {
            if entry.meta.file_type().is_symlink() || !entry.meta.is_dir() {
                continue;
            }
            let Some((_, hash)) = parse_hashed_stem(entry.text()) else {
                continue;
            };
            if !removed_hashes.contains(&hash) || kept_hashes.contains(&hash) {
                continue;
            }
            if age_of(&entry.meta, now) < plan.grace {
                continue;
            }
            if let Some((files, bytes)) = remove_entry(&entry.path, &entry.meta, plan.dry_run) {
                report.files_removed += files;
                report.bytes_freed += bytes;
            }
        }
    }

    Ok(report)
}

/// Path to the out-of-tree cooldown stamp for `shelf` under `<home>/cache/sweep/`.
/// Kept outside `target/` so background sweeps never create files inside `target/` or
/// race with `rm -rf target`, `cargo clean`, or whole-tree cast recording.
pub fn sweep_stamp_path(home: &Path, shelf: &Path) -> PathBuf {
    let key_src = std::fs::canonicalize(shelf).unwrap_or_else(|_| shelf.to_path_buf());
    let key = crate::hexkey::hash_of_bytes(key_src.as_os_str().as_encoded_bytes());
    home.join("cache").join("sweep").join(format!("{key}.stamp"))
}

/// Reads Cargo's `.fingerprint/<pkg>-<16hex>/<unit-kind>.json` markers to build a
/// `hash16 -> variant_tag` map (`<marker>|<features>|<compile_kind>`). Distinct unit kinds
/// (`lib-*` vs `test-lib-*` vs `bin-*`), feature sets, and host/target `compile_kind`s get
/// separate variant tags so concurrent live Cargo variants never supersede each other.
fn load_fingerprint_variants(fp_dir: &Path) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    let Ok(meta) = std::fs::symlink_metadata(fp_dir) else {
        return out;
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return out;
    }
    let Ok(entries) = list_entries(fp_dir) else {
        return out;
    };
    for entry in entries {
        if entry.meta.file_type().is_symlink() || !entry.meta.is_dir() {
            continue;
        }
        let Some((_, hash)) = parse_hashed_stem(entry.text()) else {
            continue;
        };
        let Ok(children) = list_entries(&entry.path) else {
            continue;
        };
        let mut marker_json: Option<(String, PathBuf)> = None;
        for child in children {
            if child.meta.file_type().is_symlink() || !child.meta.is_file() {
                continue;
            }
            if let Some(stem) = child.text().strip_suffix(".json")
                && marker_json.as_ref().is_none_or(|(prev, _)| stem < prev.as_str())
            {
                marker_json = Some((stem.to_string(), child.path));
            }
        }
        if let Some((stem, path)) = marker_json {
            let tag = match read_json_capped(&path) {
                Ok(Some(doc)) => {
                    let features = doc.get("features").and_then(|v| v.as_str()).unwrap_or("");
                    let compile_kind = doc.get("compile_kind").map(|v| v.to_string()).unwrap_or_default();
                    format!("{stem}|{features}|{compile_kind}")
                }
                _ => stem,
            };
            out.insert(hash, tag);
        }
    }
    out
}

/// Fast filename-only scan of `<shelf>/deps` and `<shelf>/examples` checking whether at least one
/// `<prefix>-<16hex>` prefix has two or more distinct hashes. Runs zero file opens or
/// locks so cold/fresh builds skip spawning `__sweep-target` completely.
pub fn sweep_has_candidates(shelf: &Path) -> bool {
    let mut first_hash: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for dir in [shelf.join("deps"), shelf.join("examples")] {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let name = entry.file_name();
            let Some(text) = name.to_str() else { continue };
            let Some((prefix, hash)) = parse_hashed_stem(text) else { continue };
            match first_hash.get(&prefix) {
                Some(prev) if prev != &hash => return true,
                Some(_) => {}
                None => {
                    first_hash.insert(prefix, hash);
                }
            }
        }
    }
    false
}

/// Returns `true` when `<shelf>/deps` exists and its out-of-tree stamp under
/// `<home>/cache/sweep/` is absent or older than `cooldown`. Purely read-only.
pub fn sweep_due(home: &Path, shelf: &Path, cooldown: Duration) -> bool {
    let deps = shelf.join("deps");
    if !std::fs::symlink_metadata(&deps).is_ok_and(|m| m.is_dir()) {
        return false;
    }
    let stamp = sweep_stamp_path(home, shelf);
    let Ok(meta) = std::fs::symlink_metadata(&stamp) else {
        return true;
    };
    if !meta.is_file() {
        return false;
    }
    age_of(&meta, SystemTime::now()) >= cooldown
}

/// Atomically updates `<home>/cache/sweep/<hash>.stamp` after a sweep completes.
/// Never writes any file inside `target/`.
pub fn mark_sweep_ran(home: &Path, shelf: &Path) {
    let stamp = sweep_stamp_path(home, shelf);
    if let Some(parent) = stamp.parent()
        && crate::fsguard::mint_owner_dirs(parent).is_ok()
    {
        let body = format!("{}\n", unix_now());
        let _ = swap_in_owner_note(&stamp, body.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsguard::set_mtime_unfollowed;
    use crate::testkit::scratch_dir;

    #[test]
    fn parse_hashed_stem_accepts_cargo_artifacts_and_rejects_non_hashes() {
        assert_eq!(
            parse_hashed_stem("libserde-0123456789abcdef.rlib"),
            Some(("libserde".into(), "0123456789abcdef".into()))
        );
        assert_eq!(
            parse_hashed_stem("libserde-0123456789abcdef.rlib.wzid"),
            Some(("libserde".into(), "0123456789abcdef".into()))
        );
        assert_eq!(
            parse_hashed_stem("my_test-fedcba9876543210"),
            Some(("my_test".into(), "fedcba9876543210".into()))
        );
        assert_eq!(
            parse_hashed_stem("my_test-fedcba9876543210.dSYM"),
            Some(("my_test".into(), "fedcba9876543210".into()))
        );
        assert_eq!(parse_hashed_stem(".wz~foo-0123456789abcdef.rlib"), None);
        assert_eq!(parse_hashed_stem("demo"), None);
        assert_eq!(parse_hashed_stem("demo-012345"), None);
        assert_eq!(parse_hashed_stem("demo-0123456789ABCDEF"), None);
    }

    #[test]
    fn sweep_prunes_old_superseded_groups_and_preserves_newest_grace_pins_and_top_level() {
        let root = scratch_dir("sweep-basic");
        let shelf = root.join("target/debug");
        let deps = shelf.join("deps");
        let fp_old = shelf.join(".fingerprint/demo-1111111111111111");
        let fp_new = shelf.join(".fingerprint/demo-2222222222222222");
        let delta = shelf.join(".whizzler-delta");
        std::fs::create_dir_all(&deps).unwrap();
        std::fs::create_dir_all(&fp_old).unwrap();
        std::fs::create_dir_all(&fp_new).unwrap();
        std::fs::create_dir_all(&delta).unwrap();

        let now = SystemTime::now();
        let old = now - Duration::from_secs(7200);
        let recent = now - Duration::from_secs(600);

        // Top-level uplifted binary must never be touched.
        let top_bin = shelf.join("demo");
        std::fs::write(&top_bin, b"top binary").unwrap();
        set_mtime_unfollowed(&top_bin, old).unwrap();

        // Superseded old test binary + companions (age 2h -> should be swept).
        let old_bin = deps.join("demo_test-1111111111111111");
        let old_d = deps.join("demo_test-1111111111111111.d");
        let old_wzid = deps.join("demo_test-1111111111111111.wzid");
        std::fs::write(&old_bin, vec![b'A'; 4096]).unwrap();
        std::fs::write(&old_d, b"depinfo").unwrap();
        std::fs::write(&old_wzid, b"wzid").unwrap();
        std::fs::write(fp_old.join("invoked.timestamp"), b"old").unwrap();
        for p in [&old_bin, &old_d, &old_wzid, &fp_old] {
            set_mtime_unfollowed(p, old).unwrap();
        }

        // Superseded recent test binary (age 10m < 1h grace -> spared by grace).
        let mid_bin = deps.join("demo_test-3333333333333333");
        std::fs::write(&mid_bin, vec![b'M'; 2048]).unwrap();
        set_mtime_unfollowed(&mid_bin, recent).unwrap();

        // Superseded old binary pinned by hot-state.json -> spared by pin.
        let pin_bin = deps.join("demo_test-4444444444444444");
        std::fs::write(&pin_bin, vec![b'P'; 2048]).unwrap();
        set_mtime_unfollowed(&pin_bin, old).unwrap();
        let hot_json = serde_json::json!({
            "hot_state": 2,
            "gears": [{ "role": "bin", "name": "demo_test", "outputs": [pin_bin.to_string_lossy()], "inputs": [] }],
            "open_scripts": []
        });
        std::fs::write(delta.join("hot-state.json"), hot_json.to_string()).unwrap();

        // Newest test binary -> always kept.
        let new_bin = deps.join("demo_test-2222222222222222");
        std::fs::write(&new_bin, vec![b'N'; 2048]).unwrap();
        std::fs::write(fp_new.join("invoked.timestamp"), b"new").unwrap();

        // Dry run reports removal without deleting anything.
        let dry = sweep_profile_dir_at(&shelf, &SweepPlan { grace: SWEEP_GRACE, dry_run: true }, now).unwrap();
        assert!(!dry.skipped_busy);
        assert_eq!(dry.groups_removed, 1);
        assert_eq!(dry.grace_spared, 1);
        assert_eq!(dry.pinned_spared, 1);
        assert!(old_bin.exists() && fp_old.exists());

        // Real sweep removes only the unpinned >1h superseded group and its .fingerprint dir.
        let real = sweep_profile_dir_at(&shelf, &SweepPlan { grace: SWEEP_GRACE, dry_run: false }, now).unwrap();
        assert!(!real.skipped_busy);
        assert_eq!(real.groups_removed, 1);
        assert_eq!(real.grace_spared, 1);
        assert_eq!(real.pinned_spared, 1);
        assert!(!old_bin.exists() && !old_d.exists() && !old_wzid.exists() && !fp_old.exists());
        assert!(top_bin.exists() && mid_bin.exists() && pin_bin.exists() && new_bin.exists() && fp_new.exists());
    }

    #[cfg(unix)]
    #[test]
    fn sweep_skips_when_cargo_lock_is_held() {
        use std::os::fd::AsRawFd;
        let root = scratch_dir("sweep-busy");
        let target = root.join("target");
        let shelf = target.join("debug");
        let deps = shelf.join("deps");
        std::fs::create_dir_all(&deps).unwrap();

        let lock_path = target.join(".cargo-lock");
        let lock_file = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&lock_path).unwrap();
        assert_eq!(unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);

        let now = SystemTime::now();
        let old = now - Duration::from_secs(7200);
        let old_a = deps.join("demo-aaaaaaaaaaaaaaaa");
        let new_b = deps.join("demo-bbbbbbbbbbbbbbbb");
        std::fs::write(&old_a, b"old").unwrap();
        std::fs::write(&new_b, b"new").unwrap();
        set_mtime_unfollowed(&old_a, old).unwrap();

        let busy = sweep_profile_dir_at(&shelf, &SweepPlan::default(), now).unwrap();
        assert!(busy.skipped_busy);
        assert!(old_a.exists());

        drop(lock_file);
        let clear = sweep_profile_dir_at(&shelf, &SweepPlan::default(), now).unwrap();
        assert!(!clear.skipped_busy);
        assert_eq!(clear.groups_removed, 1);
        assert!(!old_a.exists() && new_b.exists());
    }

    #[test]
    fn sweep_candidates_and_out_of_tree_stamp_never_touch_target() {
        let root = scratch_dir("sweep-stamp-out-of-tree");
        let home = root.join("home");
        let shelf = root.join("target/debug");
        let deps = shelf.join("deps");
        std::fs::create_dir_all(&deps).unwrap();

        // Single hash per prefix -> no sweep candidates.
        std::fs::write(deps.join("libfoo-1111111111111111.rlib"), b"v1").unwrap();
        assert!(!sweep_has_candidates(&shelf));

        // Examples-only duplicate prefix -> candidate detected.
        let examples = shelf.join("examples");
        std::fs::create_dir_all(&examples).unwrap();
        std::fs::write(examples.join("demo-aaaaaaaaaaaaaaaa"), b"e1").unwrap();
        std::fs::write(examples.join("demo-bbbbbbbbbbbbbbbb"), b"e2").unwrap();
        assert!(sweep_has_candidates(&shelf));

        assert!(sweep_due(&home, &shelf, SWEEP_COOLDOWN));
        mark_sweep_ran(&home, &shelf);
        assert!(!sweep_due(&home, &shelf, SWEEP_COOLDOWN));
        assert!(sweep_due(&home, &shelf, Duration::ZERO));
        assert!(sweep_stamp_path(&home, &shelf).is_file());
        assert!(!shelf.join(".wz-sweep.stamp").exists(), "stamp must live outside target/");
    }

    #[test]
    fn sweep_preserves_distinct_fingerprint_variants_for_same_prefix() {
        let root = scratch_dir("sweep-dual-variant");
        let shelf = root.join("target/debug");
        let deps = shelf.join("deps");
        let fp_host = shelf.join(".fingerprint/serde-1111111111111111");
        let fp_target = shelf.join(".fingerprint/serde-2222222222222222");
        let fp_old_target = shelf.join(".fingerprint/serde-3333333333333333");
        for d in [&deps, &fp_host, &fp_target, &fp_old_target] {
            std::fs::create_dir_all(d).unwrap();
        }
        // Distinct feature set / compile_kind -> must NOT supersede each other.
        std::fs::write(
            fp_host.join("lib-serde.json"),
            r#"{"features":"[\"derive\"]","compile_kind":0}"#,
        )
        .unwrap();
        std::fs::write(
            fp_target.join("lib-serde.json"),
            r#"{"features":"[]","compile_kind":1}"#,
        )
        .unwrap();
        // Same variant as `fp_target`, but older -> MUST be swept.
        std::fs::write(
            fp_old_target.join("lib-serde.json"),
            r#"{"features":"[]","compile_kind":1}"#,
        )
        .unwrap();

        let now = SystemTime::now();
        let old = now - Duration::from_secs(7200);
        let host_rlib = deps.join("libserde-1111111111111111.rlib");
        let target_rlib = deps.join("libserde-2222222222222222.rlib");
        let old_target_rlib = deps.join("libserde-3333333333333333.rlib");
        std::fs::write(&host_rlib, b"host").unwrap();
        std::fs::write(&target_rlib, b"target-new").unwrap();
        std::fs::write(&old_target_rlib, b"target-old").unwrap();
        for p in [&host_rlib, &old_target_rlib, &fp_host, &fp_old_target] {
            set_mtime_unfollowed(p, old).unwrap();
        }

        let report = sweep_profile_dir_at(&shelf, &SweepPlan::default(), now).unwrap();
        assert_eq!(report.groups_removed, 1);
        assert!(host_rlib.exists(), "distinct feature/compile_kind variant must be preserved");
        assert!(target_rlib.exists(), "newest target variant must be preserved");
        assert!(!old_target_rlib.exists(), "superseded same-variant hash must be swept");
        assert!(!fp_old_target.exists(), "orphaned same-variant fingerprint must be swept");
        assert!(fp_host.exists() && fp_target.exists());
    }
}
