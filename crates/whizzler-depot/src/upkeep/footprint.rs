//! `whizzler footprint` (§8, §11.10.4): apparent size next to the real on-disk cost
//! of a directory tree, plus the read-only clone-capability answer for `checkup`.

use std::collections::HashSet;
use std::path::Path;

use super::tally::{allocated_of, inode_of, walk_tree};
use super::Footprint;
use crate::cow::clones_switched_off;
use crate::fsguard::{reclaimable_bytes, straddles_devices};
use crate::layout::Depot;

/// Measures `dir` without following symlinks. Every regular file counts toward
/// `apparent` and `files`; each unique inode counts once toward `on_disk`, at the
/// bytes deleting it would free; blocks shared with clones or other hard links of an
/// inode already counted go to `shared`.
pub fn measure_footprint(dir: &Path) -> std::io::Result<Footprint> {
    let top = std::fs::symlink_metadata(dir)?;
    let mut figures = Footprint::default();
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let mut add_file = |path: &Path, meta: &std::fs::Metadata| {
        if !meta.is_file() {
            return;
        }
        figures.files += 1;
        figures.apparent += meta.len();
        let allocated = allocated_of(meta);
        if inode_of(meta).is_some_and(|id| !seen.insert(id)) {
            figures.shared += allocated;
            return;
        }
        let private = reclaimable_bytes(path).map_or(allocated, |p| p.min(allocated));
        figures.on_disk += private;
        figures.shared += allocated - private;
    };
    if top.file_type().is_dir() {
        walk_tree(dir, &mut |entry| {
            add_file(&entry.path, &entry.meta);
            true
        });
    } else {
        add_file(dir, &top);
    }
    Ok(figures)
}

/// What the filesystem holding `path` says about clones.
#[cfg(target_os = "macos")]
fn clone_capable_fs(path: &Path) -> Option<bool> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: plain-old-data struct, zero-initialised, filled by statfs.
    let mut stats: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid NUL-terminated path and a valid out pointer.
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stats) } != 0 {
        return None;
    }
    // SAFETY: f_fstypename is a NUL-terminated array inside the struct.
    let name = unsafe { std::ffi::CStr::from_ptr(stats.f_fstypename.as_ptr()) };
    Some(name.to_bytes() == b"apfs")
}

#[cfg(target_os = "linux")]
fn clone_capable_fs(path: &Path) -> Option<bool> {
    use std::os::unix::ffi::OsStrExt;
    const BTRFS_MAGIC: i64 = 0x9123_683E;
    const BCACHEFS_MAGIC: i64 = 0xCA45_1A4E;
    const XFS_MAGIC: i64 = 0x5846_5342;
    const OVERLAY_MAGIC: i64 = 0x794C_7630;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: plain-old-data struct, zero-initialised, filled by statfs.
    let mut stats: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid NUL-terminated path and a valid out pointer.
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stats) } != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)]
    match stats.f_type as i64 {
        BTRFS_MAGIC | BCACHEFS_MAGIC => Some(true),
        // XFS reflink and overlay backing stores depend on mount-time features
        // that statfs does not show.
        XFS_MAGIC | OVERLAY_MAGIC => None,
        _ => Some(false),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn clone_capable_fs(_path: &Path) -> Option<bool> {
    Some(false)
}

impl Depot {
    /// Whether files can be cloned between this depot and `probe_dir`. Read-only:
    /// answers from the clone switch, device ids and the filesystem type; no probe
    /// file is written. None when the filesystem type alone cannot tell.
    pub fn clones_supported(&self, probe_dir: &Path) -> Option<bool> {
        if clones_switched_off() {
            return Some(false);
        }
        if straddles_devices(self.root(), probe_dir) {
            return Some(false);
        }
        let mut cursor = Some(probe_dir);
        while let Some(path) = cursor {
            if std::fs::metadata(path).is_ok() {
                return clone_capable_fs(path);
            }
            cursor = path.parent();
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_depot, scratch_dir};

    #[test]
    fn upkeep_footprint_counts_files_once_per_inode() {
        let dir = scratch_dir("upkeep-footprint");
        std::fs::write(dir.join("a"), vec![7u8; 10_000]).unwrap();
        std::fs::create_dir(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub").join("b"), b"hello").unwrap();
        let one = measure_footprint(&dir).unwrap();
        assert_eq!(one.files, 2);
        assert_eq!(one.apparent, 10_005);
        assert!(one.on_disk > 0);
        #[cfg(unix)]
        {
            std::fs::hard_link(dir.join("a"), dir.join("sub").join("a2")).unwrap();
            std::os::unix::fs::symlink("/", dir.join("escape")).unwrap();
            let two = measure_footprint(&dir).unwrap();
            assert_eq!(two.files, 3);
            assert_eq!(two.apparent, 20_005);
            assert_eq!(two.on_disk, one.on_disk, "a hard link costs nothing more");
            assert!(two.shared >= one.shared + 10_000);
        }
        let single = measure_footprint(&dir.join("sub").join("b")).unwrap();
        assert_eq!((single.files, single.apparent), (1, 5));
        assert_eq!(measure_footprint(&dir.join("missing")).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn upkeep_clones_supported_writes_nothing() {
        let (root, depot) = scratch_depot("upkeep-clones");
        let probe = root.parent().unwrap().join("target");
        let answer = depot.clones_supported(&probe);
        assert!(!probe.exists(), "no probe file or directory is created");
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        assert_eq!(answer, Some(false));
        let _ = answer;
        let _guard = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, Some("1"));
        assert_eq!(depot.clones_supported(&probe), Some(false));
    }
}
