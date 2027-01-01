//! Clone-or-copy (§11.4.7): copy-on-write clones where the platform has them, the
//! macOS hard-link rule, byte copies, and the per-instance capability cache.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Mutex;

use wz_runtime::conductor::env_registry::{default_on_flag_is_on, flag_is_on};

use crate::fsguard::{chmod_path, open_unfollowed};
use crate::hexkey::STREAM_CHUNK_BYTES;

/// `WHIZZLER_STORE_NO_CLONE`: disables clones and hard links everywhere.
pub(crate) const ENV_STORE_NO_CLONE: &str = "WHIZZLER_STORE_NO_CLONE";
/// `WHIZZLER_STORE_HARDLINK`: default-on switch for hard-linking read-only library deps
/// (`.rlib`, `.rmeta`, `.a`) on same-device non-CoW Unix filesystems (e.g. `ext4`).
pub(crate) const ENV_STORE_HARDLINK: &str = "WHIZZLER_STORE_HARDLINK";

/// How a file reached its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duplication {
    Cloned,
    HardLinked,
    Copied,
}

/// Attempts a copy-on-write clone of `src` to the new path `dst` without falling back
/// to a byte copy. Returns `Err` when clones are switched off or unsupported (e.g. `ext4`,
/// NTFS), leaving `dst` absent on failure.
pub fn try_reflink_into(src: &Path, dst: &Path) -> io::Result<()> {
    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    reflink_or_fail(src, dst)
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
    // Use 1 MiB streaming chunks on Windows to cut NTFS ReadFile/WriteFile syscall overhead
    // when copying large `.rlib` and `.exe` artifacts.
    let chunk_len = if cfg!(windows) { 1024 * 1024 } else { STREAM_CHUNK_BYTES };
    let mut buf = vec![0u8; chunk_len];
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

/// True when read-only library hard-linking is enabled on non-CoW Unix filesystems.
/// Disabled on Windows NTFS (where `FILE_ATTRIBUTE_READONLY` breaks `cargo clean`/`rustc`),
/// when `WHIZZLER_STORE_NO_CLONE=1`, or when `WHIZZLER_STORE_HARDLINK=0`.
pub fn hardlink_deps_enabled() -> bool {
    cfg!(unix)
        && !clones_switched_off()
        && default_on_flag_is_on(std::env::var_os(ENV_STORE_HARDLINK).as_deref())
}

/// Immutable compiled library artifacts safe to hard-link read-only (`0o444`) on non-CoW
/// Unix filesystems when `rustcwrap` unlinks shared outputs prior to recompiling.
pub fn readonly_dep_leaf(leaf: &OsStr) -> bool {
    let Some(name) = leaf.to_str() else { return false };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".rlib") || lower.ends_with(".rmeta") || lower.ends_with(".a")
}

/// True when `leaf` qualifies for read-only `0o444` hard-linking on non-CoW Unix.
pub(crate) fn wants_readonly_dep_hard_link(leaf: &OsStr, executable: bool) -> bool {
    cfg!(unix) && !executable && readonly_dep_leaf(leaf) && hardlink_deps_enabled()
}

/// Stages a newly built output into `ed1/dock/` for async shelving: tries CoW reflink first,
/// then hard-links read-only library deps on same-device non-CoW Unix (zero extra disk or
/// SSD writes on `ext4`), falling back to a byte copy.
pub fn stage_for_shelve(src: &Path, dst: &Path, executable: bool) -> io::Result<Duplication> {
    if !clones_switched_off() {
        match reflink_or_fail(src, dst) {
            Ok(()) => return Ok(Duplication::Cloned),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
            Err(e) if !is_cross_device(&e) => {
                let leaf = src.file_name().unwrap_or_default();
                if wants_readonly_dep_hard_link(leaf, executable) && std::fs::hard_link(src, dst).is_ok() {
                    return Ok(Duplication::HardLinked);
                }
            }
            Err(_) => {}
        }
    }
    bytecopy_into(src, dst).map(|_| Duplication::Copied)
}

/// Restores one cast or companion artifact from `ed1/bare/` into a staging sibling `dst`:
/// tries CoW reflink first (setting `0o755`/`0o644`), then on same-device non-CoW Unix
/// hard-links immutable `0o444` library deps (`.rlib`, `.rmeta`, `.a`) and `0o555` frozen
/// execs without loosening permissions, else byte-copies and sets `0o755`/`0o644`.
pub(crate) fn place_cast_artifact(src: &Path, dst: &Path, leaf: &OsStr, executable: bool) -> io::Result<Duplication> {
    place_cast_artifact_with(src, dst, leaf, executable, reflink_or_fail)
}

fn place_cast_artifact_with<F>(
    src: &Path,
    dst: &Path,
    leaf: &OsStr,
    executable: bool,
    reflink: F,
) -> io::Result<Duplication>
where
    F: FnOnce(&Path, &Path) -> io::Result<()>,
{
    let target_mode = if executable { 0o755 } else { 0o644 };
    if !clones_switched_off() {
        match reflink(src, dst) {
            Ok(()) => {
                chmod_path(dst, target_mode)?;
                return Ok(Duplication::Cloned);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
            Err(e) if !is_cross_device(&e) => {
                let allow_hl = wants_readonly_dep_hard_link(leaf, executable) || wants_hard_link(leaf, executable);
                if allow_hl && std::fs::hard_link(src, dst).is_ok() {
                    return Ok(Duplication::HardLinked);
                }
            }
            Err(_) => {}
        }
    }
    bytecopy_into(src, dst)?;
    chmod_path(dst, target_mode)?;
    Ok(Duplication::Copied)
}

/// Build-script executables and dynamic libraries: hard-linked across worktrees (§11.4.7).
pub fn frozen_exec_leaf(leaf: &OsStr) -> bool {
    let Some(name) = leaf.to_str() else { return false };
    name.starts_with("build-script-")
        || name.starts_with("build_script_")
        || name.ends_with(".dylib")
        || name.ends_with(".so")
        || (name.len() >= 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".dll"))
}

#[cfg(windows)]
fn win_exec_ext(leaf: &OsStr) -> bool {
    let Some(name) = leaf.to_str() else { return false };
    name.len() >= 4
        && (name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".exe")
            || name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".dll"))
}

/// True when the frozen-executable hard-link rule applies to a regular file named `leaf`.
/// On Unix the executable bit must be set; on Windows NTFS has no POSIX exec bit so `.exe`/`.dll`
/// (or explicit `executable = true`) qualifies alongside [`frozen_exec_leaf`].
pub(crate) fn wants_hard_link(leaf: &OsStr, executable: bool) -> bool {
    #[cfg(windows)]
    let exec_ok = executable || win_exec_ext(leaf);
    #[cfg(not(windows))]
    let exec_ok = executable;
    cfg!(any(target_os = "macos", target_os = "linux", target_os = "windows"))
        && exec_ok
        && frozen_exec_leaf(leaf)
        && !clones_switched_off()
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

/// Windows ReFS / Dev Drive copy-on-write block cloning via `FSCTL_DUPLICATE_EXTENTS_TO_FILE`.
/// On NTFS volumes (where `FILE_SUPPORTS_BLOCK_REFCOUNTING` is unset), fails immediately with
/// `ErrorKind::Unsupported` before creating `dst`, keeping NTFS safe against in-place overwrite
/// aliasing (`rustc` opens outputs with `CREATE_ALWAYS`) without wasted metadata traffic.
#[cfg(windows)]
pub(crate) fn reflink_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    const FSCTL_GET_INTEGRITY_INFORMATION: u32 = 0x0009_027C;
    const FSCTL_SET_INTEGRITY_INFORMATION: u32 = 0x0009_C280;
    const FSCTL_DUPLICATE_EXTENTS_TO_FILE: u32 = 0x0009_8344;
    const DEFAULT_REFS_CLUSTER_BYTES: u64 = 64 * 1024;
    const MAX_EXTENT_CHUNK_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB (< 4 GiB ReFS per-call cap)

    #[repr(C)]
    #[derive(Default)]
    struct IntegrityInfo {
        checksum_algorithm: u16,
        reserved: u16,
        flags: u32,
        checksum_chunk_size_in_bytes: u32,
        cluster_size_in_bytes: u32,
    }

    #[repr(C)]
    struct SetIntegrityInfo {
        checksum_algorithm: u16,
        reserved: u16,
        flags: u32,
    }

    #[repr(C)]
    struct DuplicateExtentsData {
        file_handle: *mut c_void,
        source_file_offset: i64,
        target_file_offset: i64,
        byte_count: i64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            device: *mut c_void,
            control_code: u32,
            in_buf: *const c_void,
            in_buf_size: u32,
            out_buf: *mut c_void,
            out_buf_size: u32,
            bytes_returned: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
    }

    let input = open_unfollowed(src)?;
    let meta = input.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular file"));
    }
    if crate::fsguard::win_handle_supports_block_refcounting(input.as_raw_handle().cast()) != Some(true) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "volume does not support block cloning"));
    }
    let output = OpenOptions::new().read(true).write(true).create_new(true).open(dst)?;
    let res = (|| -> io::Result<()> {
        let len = meta.len();
        if len > 0 {
            let mut integrity = IntegrityInfo::default();
            let mut returned: u32 = 0;
            // SAFETY: valid file handle and POD output struct for FSCTL_GET_INTEGRITY_INFORMATION.
            let got_integrity = unsafe {
                DeviceIoControl(
                    input.as_raw_handle().cast(),
                    FSCTL_GET_INTEGRITY_INFORMATION,
                    std::ptr::null(),
                    0,
                    (&mut integrity as *mut IntegrityInfo).cast(),
                    std::mem::size_of::<IntegrityInfo>() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            } != 0;
            if got_integrity && integrity.checksum_algorithm != 0 {
                let set = SetIntegrityInfo {
                    checksum_algorithm: integrity.checksum_algorithm,
                    reserved: integrity.reserved,
                    flags: integrity.flags,
                };
                // SAFETY: valid output handle and POD input struct for FSCTL_SET_INTEGRITY_INFORMATION.
                let _ = unsafe {
                    DeviceIoControl(
                        output.as_raw_handle().cast(),
                        FSCTL_SET_INTEGRITY_INFORMATION,
                        (&set as *const SetIntegrityInfo).cast(),
                        std::mem::size_of::<SetIntegrityInfo>() as u32,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                    )
                };
            }
            let cluster = if got_integrity && integrity.cluster_size_in_bytes > 0 {
                u64::from(integrity.cluster_size_in_bytes)
            } else {
                DEFAULT_REFS_CLUSTER_BYTES
            };
            output.set_len(len)?;
            let total_aligned = len
                .checked_add(cluster - 1)
                .map(|v| (v / cluster) * cluster)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "file size overflow"))?;
            let chunk_cap = (MAX_EXTENT_CHUNK_BYTES / cluster).max(1) * cluster;
            let mut offset = 0u64;
            while offset < total_aligned {
                let count = (total_aligned - offset).min(chunk_cap);
                let data = DuplicateExtentsData {
                    file_handle: input.as_raw_handle().cast(),
                    source_file_offset: i64::try_from(offset)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "offset overflow"))?,
                    target_file_offset: i64::try_from(offset)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "offset overflow"))?,
                    byte_count: i64::try_from(count)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "count overflow"))?,
                };
                // SAFETY: valid handles and POD DuplicateExtentsData struct for ReFS extent duplication.
                let ok = unsafe {
                    DeviceIoControl(
                        output.as_raw_handle().cast(),
                        FSCTL_DUPLICATE_EXTENTS_TO_FILE,
                        (&data as *const DuplicateExtentsData).cast(),
                        std::mem::size_of::<DuplicateExtentsData>() as u32,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                offset += count;
            }
        }
        if let Ok(modified) = meta.modified() {
            let _ = output.set_modified(modified);
        }
        Ok(())
    })();
    if let Err(err) = res {
        drop(output);
        let _ = std::fs::remove_file(dst);
        return Err(err);
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
pub(crate) fn reflink_or_fail(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "no copy-on-write clones on this platform"))
}

pub(crate) use crate::cow_dir::{
    clone_dir_or_fail, clone_dir_parallel_or_fail, supports_dir_cow_pair,
};

/// True for the error a clone gives when source and destination are on different
/// filesystems.
pub(crate) fn is_cross_device(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::EXDEV)
    }
    #[cfg(windows)]
    {
        // ERROR_NOT_SAME_DEVICE (17)
        err.raw_os_error() == Some(17)
    }
    #[cfg(not(any(unix, windows)))]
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
        assert!(frozen_exec_leaf(OsStr::new("build-script-build.exe")));
        assert!(frozen_exec_leaf(OsStr::new("build_script_build-0123")));
        assert!(frozen_exec_leaf(OsStr::new("build_script_build-0123.exe")));
        assert!(frozen_exec_leaf(OsStr::new("libfoo.dylib")));
        assert!(frozen_exec_leaf(OsStr::new("libfoo.so")));
        assert!(frozen_exec_leaf(OsStr::new("proc_macro.dll")));
        assert!(frozen_exec_leaf(OsStr::new("PROC_MACRO.DLL")));
        assert!(!frozen_exec_leaf(OsStr::new("libfoo.rlib")));
        assert!(!frozen_exec_leaf(OsStr::new("app")));
        assert!(!frozen_exec_leaf(OsStr::new("app.exe")));
        #[cfg(windows)]
        {
            assert!(wants_hard_link(OsStr::new("proc_macro.dll"), false));
            assert!(wants_hard_link(OsStr::new("build_script_build-0123.exe"), false));
            assert!(!wants_hard_link(OsStr::new("build_script_build-0123.pdb"), false));
            assert!(!wants_hard_link(OsStr::new("build_script_build-0123.d"), false));
        }
    }

    #[cfg(unix)]
    #[test]
    fn cow_readonly_dep_hardlink_on_non_cow_keeps_0444_and_copies_executables() {
        use std::os::unix::fs::PermissionsExt;
        let mut env = EnvGuard::set(ENV_STORE_NO_CLONE, None);
        env.put(ENV_STORE_HARDLINK, None);
        assert!(readonly_dep_leaf(OsStr::new("libserde-0123.rlib")));
        assert!(readonly_dep_leaf(OsStr::new("libserde-0123.rmeta")));
        assert!(readonly_dep_leaf(OsStr::new("libfoo.a")));
        assert!(!readonly_dep_leaf(OsStr::new("app")));
        assert!(!readonly_dep_leaf(OsStr::new("libfoo.so")));

        let dir = scratch_dir("cow-ro-hl");
        let bare = dir.join("bare-blob");
        std::fs::write(&bare, b"rlib bytes").unwrap();
        chmod_path(&bare, 0o444).unwrap();

        let unsupported = |_: &Path, _: &Path| Err(io::Error::new(io::ErrorKind::Unsupported, "ext4"));
        let rlib_dst = dir.join("libdemo-1.rlib");
        let how = place_cast_artifact_with(&bare, &rlib_dst, OsStr::new("libdemo-1.rlib"), false, unsupported).unwrap();
        assert_eq!(how, Duplication::HardLinked);
        assert!(crate::fsguard::same_file_identity(&bare, &rlib_dst));
        assert_eq!(std::fs::metadata(&rlib_dst).unwrap().permissions().mode() & 0o777, 0o444);

        // Executables must stay copied (never hard-linked) so hotedit/splice can patch them safely.
        let bin_dst = dir.join("demo-bin");
        let how_bin = place_cast_artifact_with(&bare, &bin_dst, OsStr::new("demo-bin"), true, unsupported).unwrap();
        assert_eq!(how_bin, Duplication::Copied);
        assert!(!crate::fsguard::same_file_identity(&bare, &bin_dst));
        assert_eq!(std::fs::metadata(&bin_dst).unwrap().permissions().mode() & 0o777, 0o755);

        // WHIZZLER_STORE_HARDLINK=0 disables read-only dep hard-linking.
        env.put(ENV_STORE_HARDLINK, Some("0"));
        let rlib_copy = dir.join("libdemo-2.rlib");
        let how_off = place_cast_artifact_with(&bare, &rlib_copy, OsStr::new("libdemo-2.rlib"), false, unsupported).unwrap();
        assert_eq!(how_off, Duplication::Copied);
        assert!(!crate::fsguard::same_file_identity(&bare, &rlib_copy));
    }
}
