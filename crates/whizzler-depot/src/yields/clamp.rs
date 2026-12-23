//! The modification-time clamp (§11.9.8): rerun-if-changed paths inside `OUT_DIR`
//! must not look newer than Cargo's invocation timestamp.

use std::path::Path;
use std::time::{Duration, SystemTime};

use crate::fsguard::set_mtime_unfollowed;

/// Clamped paths are set this long before the shim started.
pub(super) const CLAMP_BACKDATE: Duration = Duration::from_secs(2);

/// Slack for coarse filesystem mtime clocks (Linux VFS coarse timer tick ~4 ms,
/// Windows ~15.6 ms) that can stamp a freshly written file slightly behind `SystemTime::now()`.
const FS_CLOCK_SLACK: Duration = Duration::from_millis(50);

/// Every file and directory at or below each path whose modification time is at or
/// after `started` (within coarse filesystem clock slack) is set to `started - 2 s`,
/// never following a symlink. Failures are ignored: the clamp only avoids needless reruns.
pub(super) fn clamp_paths<'a>(paths: impl IntoIterator<Item = &'a Path>, started: SystemTime) {
    let threshold = started.checked_sub(FS_CLOCK_SLACK).unwrap_or(SystemTime::UNIX_EPOCH);
    let to = started.checked_sub(CLAMP_BACKDATE).unwrap_or(SystemTime::UNIX_EPOCH);
    for path in paths {
        clamp_tree(path, threshold, to);
    }
}

fn clamp_tree(path: &Path, threshold: SystemTime, to: SystemTime) {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return };
    if meta.is_dir()
        && let Ok(listing) = std::fs::read_dir(path)
    {
        for entry in listing.flatten() {
            clamp_tree(&entry.path(), threshold, to);
        }
    }
    if meta.modified().is_ok_and(|when| when >= threshold) {
        let _ = set_mtime_unfollowed(path, to);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    fn mtime(path: &Path) -> SystemTime {
        std::fs::symlink_metadata(path).unwrap().modified().unwrap()
    }

    #[test]
    fn yields_clamp_backdates_new_paths_only() {
        let dir = scratch_dir("yields-clamp");
        let started = SystemTime::now() - Duration::from_secs(60);
        let tree = dir.join("gen");
        std::fs::create_dir_all(tree.join("nested")).unwrap();
        std::fs::write(tree.join("nested/new.rs"), b"new").unwrap();
        let coarse = tree.join("nested/coarse.rs");
        std::fs::write(&coarse, b"coarse").unwrap();
        set_mtime_unfollowed(&coarse, started - Duration::from_millis(10)).unwrap();
        let old = tree.join("old.rs");
        std::fs::write(&old, b"old").unwrap();
        let long_ago = started - Duration::from_secs(3600);
        set_mtime_unfollowed(&old, long_ago).unwrap();
        let outside = dir.join("outside.rs");
        std::fs::write(&outside, b"target of a link").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, tree.join("link.rs")).unwrap();
        let outside_before = mtime(&outside);

        clamp_paths([tree.as_path()], started);
        let expected = started - CLAMP_BACKDATE;
        assert_eq!(mtime(&tree.join("nested/new.rs")), expected);
        assert_eq!(mtime(&coarse), expected);
        assert_eq!(mtime(&tree.join("nested")), expected);
        assert_eq!(mtime(&tree), expected);
        assert_eq!(mtime(&old), long_ago);
        assert_eq!(mtime(&outside), outside_before, "a symlink target must not be touched");
        #[cfg(unix)]
        assert_eq!(mtime(&tree.join("link.rs")), expected);
        clamp_paths([dir.join("missing").as_path()], started);
    }
}
