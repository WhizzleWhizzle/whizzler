//! Quarantine (§11.4.6): move entries aside under unique names, never overwrite,
//! never copy or delete; plus the on-read quarantine of damaged objects.

use std::io;
use std::path::{Path, PathBuf};

use crate::fault::DepotError;
use crate::fsguard::{next_seq, unix_now};
use crate::hexkey::HexKey;
use crate::layout::{Depot, AREA_BARE, AREA_SICKBAY, AREA_SQUEEZED};
use crate::notices::{say_object_unchecked, say_quarantined};

/// Renames `from` to `to` only when `to` does not exist: an existing destination is
/// never replaced (`AlreadyExists`). macOS uses `renamex_np(RENAME_EXCL)`, Linux
/// `renameat2(RENAME_NOREPLACE)`, Windows `MoveFileExW` without
/// `MOVEFILE_REPLACE_EXISTING`; elsewhere (or where the file system lacks the call)
/// a file is hard-linked and then unlinked, and a directory is not moved.
pub(crate) fn shift_into_ward(from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::ffi::OsStrExt;
        let c_from = std::ffi::CString::new(from.as_os_str().as_bytes())?;
        let c_to = std::ffi::CString::new(to.as_os_str().as_bytes())?;
        // SAFETY: two valid NUL-terminated paths.
        if unsafe { libc::renamex_np(c_from.as_ptr(), c_to.as_ptr(), libc::RENAME_EXCL) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if !matches!(err.raw_os_error(), Some(libc::ENOTSUP) | Some(libc::EINVAL)) {
            return Err(err);
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        let c_from = std::ffi::CString::new(from.as_os_str().as_bytes())?;
        let c_to = std::ffi::CString::new(to.as_os_str().as_bytes())?;
        // SAFETY: renameat2 with two valid NUL-terminated paths relative to the cwd.
        let done = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                c_from.as_ptr(),
                libc::AT_FDCWD,
                c_to.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        if done == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if !matches!(err.raw_os_error(), Some(libc::ENOSYS) | Some(libc::EINVAL)) {
            return Err(err);
        }
    }
    shift_fallback(from, to)
}

#[cfg(windows)]
fn shift_fallback(from: &Path, to: &Path) -> io::Result<()> {
    ward_win::move_no_replace(from, to)
}

/// Hard link, then unlink: `link` never replaces an existing name.
#[cfg(not(windows))]
fn shift_fallback(from: &Path, to: &Path) -> io::Result<()> {
    if std::fs::symlink_metadata(from)?.is_dir() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "no rename that refuses to replace"));
    }
    std::fs::hard_link(from, to)?;
    std::fs::remove_file(from)
}

#[cfg(windows)]
mod ward_win {
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }

    fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    }

    /// `MoveFileExW` with no flags: fails when the destination exists.
    pub(super) fn move_no_replace(from: &Path, to: &Path) -> io::Result<()> {
        let (w_from, w_to) = (wide(from), wide(to));
        // SAFETY: two valid NUL-terminated UTF-16 paths.
        if unsafe { MoveFileExW(w_from.as_ptr(), w_to.as_ptr(), 0) } != 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

impl Depot {
    /// Moves `path` (a file or directory inside this instance) into `sickbay/` as
    /// `<area>-<leaf>~<epoch secs>-<pid>-<seq>`. Returns the new path.
    pub(crate) fn send_to_sickbay(&self, path: &Path, area: &str) -> io::Result<PathBuf> {
        let base = self.base();
        if !path.starts_with(&base) || path == base {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "outside the depot"));
        }
        std::fs::symlink_metadata(path)?;
        let leaf = path.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
        let ward = self.ready_dir(&[AREA_SICKBAY]).map_err(|e| io::Error::other(e.to_string()))?;
        loop {
            let dest = ward.join(format!("{area}-{leaf}~{}-{}-{}", unix_now(), std::process::id(), next_seq()));
            let outcome = shift_into_ward(path, &dest);
            // A name taken by a concurrent move: draw the next sequence number.
            if !outcome.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::AlreadyExists) {
                return outcome.map(|()| dest);
            }
        }
    }

    /// After an integrity failure with verification on: re-checks both forms of
    /// `key` and quarantines each one whose check reports an integrity fault (bad
    /// hash, header or length), one warning per move. An I/O error while checking is
    /// reported and leaves the object where it is.
    pub(crate) fn quarantine_damaged(&self, key: &HexKey) {
        for (form, area, path) in [
            ("bare", AREA_BARE, self.bare_path(key)),
            ("squeezed", AREA_SQUEEZED, self.squeezed_path(key)),
        ] {
            if std::fs::symlink_metadata(&path).is_err() {
                continue;
            }
            let checked = match area {
                AREA_BARE => self.check_bare(key, None).map(|_| ()),
                _ => self.check_squeezed(key, None).map(|_| ()),
            };
            match checked {
                Err(DepotError::Integrity { .. }) => {
                    if let Ok(moved) = self.send_to_sickbay(&path, area) {
                        say_quarantined(key.as_str(), form, &moved);
                    }
                }
                Ok(()) | Err(DepotError::Absent) => {}
                Err(other) => say_object_unchecked(key.as_str(), form, &other),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_depot;

    /// Regression: the move into sickbay never replaces an existing destination.
    #[test]
    fn sickbay_move_refuses_to_replace_an_existing_destination() {
        let (_root, depot) = scratch_depot("sickbay-noclobber");
        let dir = depot.ready_dir(&["bare", "abc"]).unwrap();
        let ward = depot.ready_dir(&[AREA_SICKBAY]).unwrap();
        let victim = dir.join("victim");
        std::fs::write(&victim, b"new").unwrap();
        let taken = ward.join("taken");
        std::fs::write(&taken, b"old").unwrap();
        let err = shift_into_ward(&victim, &taken).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&taken).unwrap(), b"old");
        assert_eq!(std::fs::read(&victim).unwrap(), b"new");
        // A directory that already exists is not replaced either.
        let sub = dir.join("subdir");
        std::fs::create_dir(&sub).unwrap();
        let busy = ward.join("busy");
        std::fs::create_dir(&busy).unwrap();
        std::fs::write(busy.join("keep"), b"k").unwrap();
        assert!(shift_into_ward(&sub, &busy).is_err());
        assert!(busy.join("keep").exists() && sub.is_dir());
        shift_into_ward(&victim, &ward.join("free")).unwrap();
        assert!(!victim.exists());
        assert_eq!(std::fs::read(ward.join("free")).unwrap(), b"new");
    }

    /// Regression: only a real integrity fault quarantines; an object that cannot be
    /// read (here: its shard directory is unreadable) stays where it is.
    #[cfg(unix)]
    #[test]
    fn sickbay_io_error_leaves_the_object_in_place() {
        use std::os::unix::fs::PermissionsExt;
        let (_root, depot) = scratch_depot("sickbay-io");
        let key = depot.put_bytes(b"precious object bytes").unwrap();
        let object = depot.bare_path(&key);
        let shard = object.parent().unwrap().to_path_buf();
        std::fs::set_permissions(&object, std::fs::Permissions::from_mode(0o000)).unwrap();
        let readable = std::fs::File::open(&object).is_ok(); // root ignores modes
        depot.quarantine_damaged(&key);
        std::fs::set_permissions(&object, std::fs::Permissions::from_mode(0o444)).unwrap();
        if !readable {
            assert!(object.exists(), "an unreadable object is not quarantined");
        }
        assert!(depot.seek_dir(&[AREA_SICKBAY]).unwrap().is_none_or(|w| std::fs::read_dir(w).unwrap().next().is_none()));
        // A real hash mismatch is quarantined.
        let damaged = depot.bare_path(&key);
        std::fs::set_permissions(&damaged, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::write(&damaged, b"precious object bytez").unwrap();
        depot.quarantine_damaged(&key);
        assert!(!damaged.exists());
        assert_eq!(std::fs::read_dir(shard).unwrap().count(), 0);
    }

    #[test]
    fn sickbay_names_are_unique_and_never_overwrite() {
        let (_root, depot) = scratch_depot("sickbay-unique");
        let dir = depot.ready_dir(&["bare", "abc"]).unwrap();
        let mut moved = Vec::new();
        for _ in 0..3 {
            let victim = dir.join("victim");
            std::fs::write(&victim, b"x").unwrap();
            moved.push(depot.send_to_sickbay(&victim, "bare").unwrap());
            assert!(!victim.exists());
        }
        moved.sort();
        moved.dedup();
        assert_eq!(moved.len(), 3);
        for path in &moved {
            let leaf = path.file_name().unwrap().to_string_lossy().into_owned();
            assert!(leaf.starts_with("bare-victim~"), "{leaf}");
            assert!(path.parent().unwrap().ends_with("ed1/sickbay"));
        }
        let outside = depot.root().join("outside");
        std::fs::write(&outside, b"x").unwrap();
        assert!(depot.send_to_sickbay(&outside, "bare").is_err());
        assert!(outside.exists());
    }
}
