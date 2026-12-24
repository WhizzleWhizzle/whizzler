//! Clone-or-copy (§11.4.7): copy-on-write clones where the platform has them, the
//! macOS hard-link rule, byte copies, and the per-instance capability cache.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Mutex;

use wz_runtime::conductor::env_registry::flag_is_on;

use crate::fsguard::open_unfollowed;
use crate::hexkey::STREAM_CHUNK_BYTES;

/// `WHIZZLER_STORE_NO_CLONE`: disables clones and hard links everywhere.
pub(crate) const ENV_STORE_NO_CLONE: &str = "WHIZZLER_STORE_NO_CLONE";

/// How a file reached its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duplication {
    Cloned,
    HardLinked,
    Copied,
}

/// Copies `src` to the **new** path `dst`: a copy-on-write clone where supported,
/// otherwise a byte copy that keeps the source's permission bits. Fails if `dst`
/// exists; a failed byte copy removes the partial destination.
pub fn duplicate_into(src: &Path, dst: &Path) -> io::Result<Duplication> {
    if !clones_switched_off() {
        match reflink_or_fail(src, dst) {
            Ok(()) => return Ok(Duplication::Cloned),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
            Err(_) => {}
        }
    }
    bytecopy_into(src, dst).map(|_| Duplication::Copied)
}

/// The byte-copy half of [`duplicate_into`]: creates `dst` exclusively with the
/// source's permission bits and copies every byte. Returns the bytes copied.
pub fn bytecopy_into(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut input = open_unfollowed(src)?;
    let meta = input.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular file"));
    }
    let mut output = create_exclusive_like(dst, &meta)?;
    let result = pump(&mut input, &mut output).and_then(|n| output.flush().map(|_| n));
    if result.is_err() {
        drop(output);
        let _ = std::fs::remove_file(dst);
    }
    result
}

/// Creates `dst` exclusively, without following a symlink, with `meta`'s mode bits.
pub(crate) fn create_exclusive_like(dst: &Path, meta: &std::fs::Metadata) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        opts.mode(meta.permissions().mode() & 0o7777).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    #[cfg(not(unix))]
    let _ = meta;
    let file = opts.open(dst)?;
    #[cfg(unix)]
    {
        // The umask may have narrowed the mode; restore the source's bits exactly.
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(meta.permissions().mode() & 0o7777))?;
    }
    Ok(file)
}

/// Copies a reader into a writer in fixed chunks (never via clone-capable syscalls).
pub(crate) fn pump(input: &mut dyn Read, output: &mut dyn Write) -> io::Result<u64> {
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) => return Ok(total),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        output.write_all(&buf[..n])?;
        total += n as u64;
    }
}

/// `WHIZZLER_STORE_NO_CLONE` with the default-off rule, read live on every call.
pub fn clones_switched_off() -> bool {
    flag_is_on(std::env::var_os(ENV_STORE_NO_CLONE).as_deref())
}

/// Build-script executables and dynamic libraries: hard-linked on macOS (§11.4.7).
pub fn frozen_exec_leaf(leaf: &OsStr) -> bool {
    let Some(name) = leaf.to_str() else { return false };
    name.starts_with("build-script-") || name.starts_with("build_script_") || name.ends_with(".dylib")
}

/// True when the macOS hard-link rule applies to a regular executable named `leaf`.
pub(crate) fn wants_hard_link(leaf: &OsStr, executable: bool) -> bool {
    cfg!(target_os = "macos") && executable && frozen_exec_leaf(leaf) && !clones_switched_off()
}

/// A raw copy-on-write clone of `src` (final symlink never followed) to the new `dst`.
#[cfg(target_os = "macos")]
pub(crate) fn reflink_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    let c_src = std::ffi::CString::new(src.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    let c_dst = std::ffi::CString::new(dst.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    // SAFETY: two valid C strings.
    if unsafe { libc::clonefile(c_src.as_ptr(), c_dst.as_ptr(), CLONE_NOFOLLOW) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn reflink_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let input = open_unfollowed(src)?;
    let meta = input.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular file"));
    }
    let output = create_exclusive_like(dst, &meta)?;
    // SAFETY: two valid descriptors.
    let rc = unsafe { libc::ioctl(output.as_raw_fd(), libc::FICLONE as _, input.as_raw_fd()) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        drop(output);
        let _ = std::fs::remove_file(dst);
        return Err(err);
    }
    if let Ok(modified) = meta.modified() {
        let _ = output.set_modified(modified);
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn reflink_or_fail(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "no copy-on-write clones on this platform"))
}

/// Zero-cost copy-on-write directory tree clone (`clonefile(2)` on macOS APFS).
/// Never follows a symlink at `src`; fails if `dst` already exists, `WHIZZLER_STORE_NO_CLONE`
/// is on, `src` is not a real directory, or the platform/filesystem does not support it.
#[cfg(target_os = "macos")]
pub(crate) fn clone_dir_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    if !std::fs::symlink_metadata(src)?.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    reflink_or_fail(src, dst)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn clone_dir_or_fail(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "directory clonefile is only supported on macOS"))
}

/// Parallel copy-on-write directory tree clone on macOS APFS.
/// Rejects top-level symlinks via `symlink_metadata`. When `src` has fewer than 3
/// immediate entries or fewer than 2 immediate subdirectories (such as Cargo's
/// `[bin, build/]` layout), uses a single kernel-side recursive
/// `clonefile(CLONE_NOFOLLOW)` so APFS clones the tree without parent-directory
/// vnode lock contention. When `src` has 3+ top-level entries including 2+ disjoint
/// subdirectories (e.g. `deps/`, `.fingerprint/`, `build/`), clones each immediate
/// top-level entry into a hidden sibling staging directory in parallel (never fanning
/// out children inside a shared parent directory), applies the root mode after
/// workers finish, and atomically publishes `dst` via `renamex_np(RENAME_EXCL)`.
/// Never modifies or erases an already-existing `dst`.
#[cfg(all(target_os = "macos", test))]
enum CloneDirPlan {
    Sequential,
    Parallel {
        src_mode: u32,
        tasks: Vec<(std::path::PathBuf, std::path::PathBuf)>,
    },
}

#[cfg(all(target_os = "macos", test))]
fn plan_clone_dir_tasks(src: &Path, src_meta: &std::fs::Metadata, staging: &Path) -> io::Result<CloneDirPlan> {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    let src_mode = src_meta.permissions().mode() & 0o7777;
    let mut top_dirs = 0usize;
    let mut tasks: Vec<(PathBuf, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() || !(meta.is_dir() || meta.is_file()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing symlink or special entry in snapshot"));
        }
        if meta.is_dir() {
            top_dirs += 1;
        }
        tasks.push((path, staging.join(entry.file_name())));
    }
    // Fanning out hundreds of sibling entries inside one directory (`build/*` or
    // `deps/*`) contends on APFS's parent-directory vnode lock (3x-4x slower than
    // a single recursive `clonefile(2)`). Only parallelize disjoint top-level trees.
    if tasks.len() < 3 || top_dirs < 2 {
        return Ok(CloneDirPlan::Sequential);
    }
    tasks.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(CloneDirPlan::Parallel { src_mode, tasks })
}

#[cfg(all(target_os = "macos", test))]
pub(crate) fn clone_dir_parallel_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    // Fail fast if `dst` already exists so we never do wasted parallel clone work.
    if std::fs::symlink_metadata(dst).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "destination already exists"));
    }
    let staging = crate::fsguard::scratch_twin(dst);
    let (src_mode, tasks) = match plan_clone_dir_tasks(src, &src_meta, &staging)? {
        CloneDirPlan::Sequential => return reflink_or_fail(src, dst),
        CloneDirPlan::Parallel { src_mode, tasks } => (src_mode, tasks),
    };

    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700);
    builder.create(&staging)?;

    let run = (|| -> io::Result<()> {
        crate::fsguard::chmod_path(&staging, 0o700)?;
        // Every top-level entry was verified non-symlink via `symlink_metadata`, and
        // `reflink_or_fail` passes `CLONE_NOFOLLOW`.
        let clone_one = |task_src: &Path, task_dst: &Path| -> io::Result<()> { reflink_or_fail(task_src, task_dst) };
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let workers = tasks.len().min(4).min(cpus.max(1));
        if workers <= 1 {
            for (task_src, task_dst) in &tasks {
                clone_one(task_src, task_dst)?;
            }
        } else {
            let cursor = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
            let mut panicked = false;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            while !failed.load(Ordering::Relaxed) {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                let Some((task_src, task_dst)) = tasks.get(idx) else {
                                    break;
                                };
                                if let Err(err) = clone_one(task_src, task_dst) {
                                    failed.store(true, Ordering::Relaxed);
                                    if let Ok(mut slot) = first_err.lock()
                                        && slot.is_none()
                                    {
                                        *slot = Some(err);
                                    }
                                    break;
                                }
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    if handle.join().is_err() {
                        failed.store(true, Ordering::Relaxed);
                        panicked = true;
                    }
                }
            });
            if failed.load(Ordering::Relaxed) {
                let err = first_err
                    .into_inner()
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| {
                        let msg = if panicked { "parallel snapshot clone worker panicked" } else { "parallel snapshot clone failed" };
                        io::Error::other(msg)
                    });
                return Err(err);
            }
        }
        // Apply final root directory mode only after all parallel clones succeed (supports `0o555`).
        crate::fsguard::chmod_path(&staging, src_mode)?;
        crate::sickbay::shift_into_ward(&staging, dst)
    })();
    if run.is_err() {
        let _ = crate::fsguard::chmod_path(&staging, 0o700);
        let _ = crate::fsguard::erase_path(&staging);
    }
    run
}

/// True for the error a clone gives when source and destination are on different
/// filesystems.
pub(crate) fn is_cross_device(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::EXDEV)
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

/// What one (source device, depot device) pair can do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CloneCapability {
    Works,
    Unsupported,
    CrossDevice,
}

/// Per-instance memory of clone capability per device pair (§11.4.7).
#[derive(Default)]
pub(crate) struct CloneMemo {
    pairs: Mutex<HashMap<(u64, u64), CloneCapability>>,
}

impl CloneMemo {
    pub(crate) fn recall(&self, pair: (u64, u64)) -> Option<CloneCapability> {
        self.pairs.lock().ok().and_then(|map| map.get(&pair).copied())
    }

    pub(crate) fn remember(&self, pair: (u64, u64), capability: CloneCapability) {
        if let Ok(mut map) = self.pairs.lock() {
            map.insert(pair, capability);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_dir, EnvGuard};

    #[test]
    fn cow_duplicate_keeps_mode_and_refuses_existing_destination() {
        let dir = scratch_dir("cow-dup");
        let src = dir.join("src");
        std::fs::write(&src, b"payload bytes").unwrap();
        crate::fsguard::chmod_path(&src, 0o751).unwrap();
        let dst = dir.join("dst");
        let how = duplicate_into(&src, &dst).unwrap();
        assert!(matches!(how, Duplication::Cloned | Duplication::Copied));
        assert_eq!(std::fs::read(&dst).unwrap(), b"payload bytes");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&dst).unwrap().permissions().mode() & 0o777, 0o751);
        }
        assert!(duplicate_into(&src, &dst).is_err());
        assert!(bytecopy_into(&src, &dst).is_err());
    }

    #[test]
    fn cow_bytecopy_removes_partial_copy_on_failure() {
        let dir = scratch_dir("cow-partial");
        // A directory as source fails before anything is created.
        assert!(bytecopy_into(&dir, &dir.join("out")).is_err());
        assert!(!dir.join("out").exists());
        let src = dir.join("src");
        std::fs::write(&src, b"abc").unwrap();
        assert_eq!(bytecopy_into(&src, &dir.join("out")).unwrap(), 3);
    }

    #[test]
    fn cow_no_clone_switch_is_read_live() {
        let mut guard = EnvGuard::set(ENV_STORE_NO_CLONE, Some("1"));
        assert!(clones_switched_off());
        let dir = scratch_dir("cow-live");
        let src = dir.join("src");
        std::fs::write(&src, b"abc").unwrap();
        assert_eq!(duplicate_into(&src, &dir.join("a")).unwrap(), Duplication::Copied);
        guard.put(ENV_STORE_NO_CLONE, Some("0"));
        assert!(!clones_switched_off());
        guard.put(ENV_STORE_NO_CLONE, Some(""));
        assert!(!clones_switched_off());
    }

    #[test]
    fn cow_frozen_exec_leaf_matches_build_scripts_and_dylibs() {
        assert!(frozen_exec_leaf(OsStr::new("build-script-build")));
        assert!(frozen_exec_leaf(OsStr::new("build_script_build-0123")));
        assert!(frozen_exec_leaf(OsStr::new("libfoo.dylib")));
        assert!(!frozen_exec_leaf(OsStr::new("libfoo.rlib")));
        assert!(!frozen_exec_leaf(OsStr::new("app")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cow_parallel_clone_avoids_single_subdir_fanout_and_parallelizes_disjoint_top_dirs() {
        if clones_switched_off() {
            return;
        }
        use std::os::unix::fs::PermissionsExt;

        // 2-entry `[bin, build/<4>]` stays on the single kernel recursive `clonefile(2)`
        // path to avoid APFS parent-directory vnode lock contention.
        let dir = scratch_dir("cow-top-dir-plan");
        let src = dir.join("release");
        std::fs::create_dir_all(src.join("build")).unwrap();
        std::fs::write(src.join("bat"), b"\x7fELFbat").unwrap();
        crate::fsguard::chmod_path(&src.join("bat"), 0o755).unwrap();
        for i in 0..4 {
            let crate_dir = src.join(format!("build/pkg-{i}"));
            std::fs::create_dir_all(&crate_dir).unwrap();
            std::fs::write(crate_dir.join("out.rs"), format!("const V: usize = {i};")).unwrap();
        }
        let staging = dir.join("staging-check");
        let src_meta = std::fs::symlink_metadata(&src).unwrap();
        assert!(matches!(plan_clone_dir_tasks(&src, &src_meta, &staging).unwrap(), CloneDirPlan::Sequential));

        let seq_dst = dir.join("seq");
        clone_dir_parallel_or_fail(&src, &seq_dst).expect("single recursive clone");
        assert_eq!(std::fs::read(seq_dst.join("bat")).unwrap(), b"\x7fELFbat");
        for i in 0..4 {
            assert_eq!(
                std::fs::read(seq_dst.join(format!("build/pkg-{i}/out.rs"))).unwrap(),
                format!("const V: usize = {i};").as_bytes()
            );
        }

        // 3+ top-level entries with 2+ disjoint subdirectories parallelize at top level
        // only (no child fan-out) and preserve read-only root modes and symlink checks.
        let multi = dir.join("multi");
        std::fs::create_dir_all(multi.join("deps")).unwrap();
        std::fs::create_dir_all(multi.join("build")).unwrap();
        std::fs::write(multi.join("app"), b"bin").unwrap();
        std::fs::write(multi.join("deps/liba.rlib"), b"rlib").unwrap();
        std::fs::write(multi.join("build/out.rs"), b"out").unwrap();
        crate::fsguard::chmod_path(&multi, 0o555).unwrap();

        let multi_meta = std::fs::symlink_metadata(&multi).unwrap();
        match plan_clone_dir_tasks(&multi, &multi_meta, &staging).expect("multi plan") {
            CloneDirPlan::Parallel { src_mode, tasks } => {
                assert_eq!(src_mode, 0o555);
                assert_eq!(tasks.len(), 3, "only top-level entries are scheduled");
            }
            CloneDirPlan::Sequential => panic!("3-entry multi-subdir snapshot must parallelize top-level trees"),
        }
        let multi_dst = dir.join("multi-dst");
        clone_dir_parallel_or_fail(&multi, &multi_dst).expect("parallel top-level clone");
        assert_eq!(std::fs::symlink_metadata(&multi_dst).unwrap().permissions().mode() & 0o777, 0o555);
        assert_eq!(std::fs::read(multi_dst.join("deps/liba.rlib")).unwrap(), b"rlib");
        assert_eq!(std::fs::read(multi_dst.join("build/out.rs")).unwrap(), b"out");
        crate::fsguard::chmod_path(&multi, 0o755).unwrap();
        crate::fsguard::chmod_path(&multi_dst, 0o755).unwrap();

        // Top-level symlink is rejected without leaving `dst`.
        std::os::unix::fs::symlink(multi.join("app"), multi.join("evil-link")).unwrap();
        let bad_dst = dir.join("bad-dst");
        assert!(clone_dir_parallel_or_fail(&multi, &bad_dst).is_err());
        assert!(!bad_dst.exists());
    }
}
