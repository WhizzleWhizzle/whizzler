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
}
