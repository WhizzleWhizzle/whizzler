//! Per-entry exclusive, non-blocking OS locks (§12.26, D3.10) with the stale-file
//! protocol: a latch whose path no longer names the locked inode is `Busy`.

use std::fs::File;
use std::io;
use std::path::PathBuf;

use crate::fault::{DepotError, DepotResult};
use crate::layout::{Depot, AREA_LATCHES};

/// A held latch. Dropping it unlinks the lock file while still holding the lock,
/// then closes it.
pub struct Latch {
    file: Option<File>,
    path: PathBuf,
    #[cfg_attr(not(unix), allow(dead_code))]
    inode: (u64, u64),
}

/// What a latch protects; decides the lock-file prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatchKind {
    Unit,
    Cast,
    Yield,
    Recorder,
    Trim,
}

impl LatchKind {
    fn prefix(self) -> &'static str {
        match self {
            LatchKind::Unit => "unit",
            LatchKind::Cast => "cast",
            LatchKind::Yield => "yield",
            LatchKind::Recorder => "recorder",
            LatchKind::Trim => "trim",
        }
    }
}

impl Latch {
    /// Path of the lock file.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Depot {
    /// Exclusive, non-blocking. Err(Busy) when held. Used internally by every writer; public for the binary's tests.
    pub fn try_latch(&self, kind: LatchKind, name: &str) -> DepotResult<Latch> {
        if name.is_empty() || !name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f' | b'-')) {
            return Err(DepotError::BadName(name.to_string()));
        }
        let shard = (name.len() >= 2
            && name.as_bytes()[..2]
                .iter()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .then(|| &name[..2]);
        let file_name = format!("{}-{name}", kind.prefix());
        for attempt in 0..3 {
            let dir = match shard {
                Some(prefix) => self.ready_dir(&[AREA_LATCHES, prefix]),
                None => self.ready_dir(&[AREA_LATCHES]),
            };
            let res = dir.and_then(|d| acquire(d.join(&file_name)));
            match res {
                Err(DepotError::Io { ref source, .. })
                    if source.kind() == io::ErrorKind::NotFound && attempt < 2 =>
                {
                    continue;
                }
                other => return other,
            }
        }
        unreachable!("loop always returns on final attempt")
    }
}

#[cfg(unix)]
fn acquire(path: PathBuf) -> DepotResult<Latch> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(&path)
        .map_err(|e| DepotError::io("open the latch", &path, e))?;
    // SAFETY: valid descriptor owned by `file`.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
            return Err(DepotError::Busy);
        }
        return Err(DepotError::io("lock", &path, err));
    }
    let held = file.metadata().map_err(|e| DepotError::io("inspect the latch", &path, e))?;
    let inode = (held.dev(), held.ino());
    match std::fs::symlink_metadata(&path) {
        Ok(now) if (now.dev(), now.ino()) == inode => Ok(Latch { file: Some(file), path, inode }),
        // The previous holder unlinked the file after we opened it: stale.
        _ => Err(DepotError::Busy),
    }
}

#[cfg(windows)]
fn acquire(path: PathBuf) -> DepotResult<Latch> {
    use std::os::windows::fs::OpenOptionsExt;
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
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_LOCK_VIOLATION: i32 = 33;

    if let Ok(meta) = std::fs::symlink_metadata(&path)
        && meta.file_type().is_symlink()
    {
        return Err(DepotError::io(
            "open the latch",
            &path,
            io::Error::new(io::ErrorKind::InvalidInput, "refusing to follow a symbolic link"),
        ));
    }

    let busy = |e: &io::Error| matches!(e.raw_os_error(), Some(ERROR_SHARING_VIOLATION) | Some(ERROR_LOCK_VIOLATION));
    let delete_pending = |e: &io::Error| {
        if e.raw_os_error() != Some(ERROR_ACCESS_DENIED) {
            return false;
        }
        match std::fs::symlink_metadata(&path) {
            Err(me) => me.kind() == io::ErrorKind::NotFound || me.raw_os_error() == Some(ERROR_ACCESS_DENIED),
            Ok(meta) => !meta.is_dir() && !meta.permissions().readonly(),
        }
    };
    let file = match std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).share_mode(0).open(&path) {
        Ok(file) => file,
        Err(e) if busy(&e) || delete_pending(&e) => return Err(DepotError::Busy),
        Err(e) => return Err(DepotError::io("open the latch", &path, e)),
    };
    let mut overlapped = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: std::ptr::null_mut() };
    // SAFETY: valid handle owned by `file` and a zeroed OVERLAPPED.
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
        let err = io::Error::last_os_error();
        if busy(&err) {
            return Err(DepotError::Busy);
        }
        return Err(DepotError::io("lock", &path, err));
    }
    Ok(Latch { file: Some(file), path, inode: (0, 0) })
}

#[cfg(not(any(unix, windows)))]
fn acquire(path: PathBuf) -> DepotResult<Latch> {
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(file) => Ok(Latch { file: Some(file), path, inode: (0, 0) }),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(DepotError::Busy),
        Err(e) => Err(DepotError::io("open the latch", &path, e)),
    }
}

impl Drop for Latch {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // Unlink while still holding the lock, but only our own inode.
            if let Ok(now) = std::fs::symlink_metadata(&self.path)
                && (now.dev(), now.ino()) == self.inode
            {
                let _ = std::fs::remove_file(&self.path);
            }
            drop(self.file.take());
        }
        #[cfg(not(unix))]
        {
            // Share mode 0 forbids deleting an open file: close first, then remove.
            drop(self.file.take());
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_depot;

    #[test]
    fn latch_second_taker_is_busy_and_release_unlinks() {
        let (_root, depot) = scratch_depot("latch-busy");
        let held = depot.try_latch(LatchKind::Unit, "aa-bb").unwrap();
        assert!(held.path().exists());
        assert!(held.path().ends_with("ed1/latches/aa/unit-aa-bb"));
        assert!(matches!(depot.try_latch(LatchKind::Unit, "aa-bb"), Err(DepotError::Busy)));
        let other = depot.try_latch(LatchKind::Cast, "aa-bb").unwrap();
        let trim_latch = depot.try_latch(LatchKind::Trim, "0").unwrap();
        assert!(trim_latch.path().ends_with("ed1/latches/trim-0"));
        assert!(matches!(depot.try_latch(LatchKind::Trim, "0"), Err(DepotError::Busy)));
        drop(trim_latch);
        let path = held.path().to_path_buf();
        drop(held);
        assert!(!path.exists());
        drop(other);
        let again = depot.try_latch(LatchKind::Unit, "aa-bb").unwrap();
        drop(again);
        let short = depot.try_latch(LatchKind::Unit, "a").unwrap();
        assert!(short.path().ends_with("ed1/latches/unit-a"));
        let short_path = short.path().to_path_buf();
        drop(short);
        assert!(!short_path.exists());
        assert!(matches!(depot.try_latch(LatchKind::Unit, "../x"), Err(DepotError::BadName(_))));
    }

    #[cfg(unix)]
    #[test]
    fn latch_stale_inode_protocol() {
        let (_root, depot) = scratch_depot("latch-stale");
        let held = depot.try_latch(LatchKind::Yield, "cc").unwrap();
        let path = held.path().to_path_buf();
        // Someone unlinks and recreates the path behind our back.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"").unwrap();
        drop(held);
        assert!(path.exists(), "release never removes another holder's file");
        // Crash leftover: an unlocked file at the path is simply re-locked.
        let fresh = depot.try_latch(LatchKind::Yield, "cc").unwrap();
        drop(fresh);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn latch_windows_second_opener_is_busy() {
        let (_root, depot) = scratch_depot("latch-win");
        let held = depot.try_latch(LatchKind::Unit, "ab").unwrap();
        assert!(matches!(depot.try_latch(LatchKind::Unit, "ab"), Err(DepotError::Busy)));
        drop(held);
        assert!(depot.try_latch(LatchKind::Unit, "ab").is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn latch_windows_other_open_errors_are_io() {
        let (root, depot) = scratch_depot("latch-win-io");
        // A directory where the lock file should be cannot be opened as a file.
        std::fs::create_dir_all(root.join("ed1/latches/cd/unit-cd")).unwrap();
        assert!(matches!(depot.try_latch(LatchKind::Unit, "cd"), Err(DepotError::Io { .. })));
    }
}
