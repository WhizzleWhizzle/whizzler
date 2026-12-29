//! Filesystem safety helpers (§11.3): private directories and files, temp siblings,
//! lazy parents, no-follow opens, descriptor-anchored walks, settled check,
//! different-filesystem check, private size, time and byte formatting.

use std::ffi::OsString;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use wz_runtime::conductor::env_registry::flag_is_on;

use crate::fault::{DepotError, DepotResult};

/// `WHIZZLER_STORE_VERIFY`: full hash check of every object read (§12.2).
pub(crate) const ENV_STORE_VERIFY: &str = "WHIZZLER_STORE_VERIFY";

/// Settled-check guard for timestamps without a sub-second part.
const COARSE_GUARD_MS: u64 = 2_000;
/// Settled-check guard on fine-grained filesystems other than macOS.
#[cfg(not(target_os = "macos"))]
const FINE_GUARD_MS: u64 = 20;

static TWIN_SEQ: AtomicU64 = AtomicU64::new(0);

/// A per-process sequence number for unique temp names.
pub(crate) fn next_seq() -> u64 {
    TWIN_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Nanoseconds since the epoch (0 if the clock is before it).
pub(crate) fn nanos_now() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}

/// `<kind>.<pid>.<seq>.<nanos>`: the leaf of a dock staging file (D3.10).
pub(crate) fn dock_leaf(kind: &str) -> String {
    format!("{kind}.{}.{}.{}", std::process::id(), next_seq(), nanos_now())
}

/// Creates every missing directory as owner-only (0700); existing directories keep
/// their permissions.
pub fn mint_owner_dirs(path: &Path) -> io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

/// Creates a **new** directory exclusively as owner-only (0700); fails if `path` exists.
pub(crate) fn mint_owner_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir(path)
    }
}

/// Creates a **new** file exclusively (a symlink at the path also fails), 0600.
pub fn mint_owner_file(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    opts.open(path)
}

/// Adds owner-only creation (0600), no following of a final symlink and close-on-exec
/// to `opts` (Unix; unchanged elsewhere).
pub(crate) fn guard_private(opts: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW).mode(0o600);
    }
    opts
}

/// A unique hidden path in the same directory as `path`: `.wz~<leaf>.<pid>.<seq>`.
pub fn scratch_twin(path: &Path) -> PathBuf {
    let leaf = path.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
    let name = format!(".wz~{leaf}.{}.{}", std::process::id(), next_seq());
    match path.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

/// Runs `op`; if it fails because a parent directory is missing, creates the parents
/// (normal permissions) and retries once.
pub fn after_mkparents<T, F>(path: &Path, mut op: F) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
{
    let first = op();
    let parent_gone = first.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::NotFound);
    if !parent_gone {
        return first;
    }
    let parent = path.parent().unwrap_or(Path::new(""));
    if parent.components().next().is_some() {
        std::fs::DirBuilder::new().recursive(true).create(parent)?;
    }
    op()
}

/// Writes `bytes` to a fresh owner-private temp sibling and renames it over `path`.
pub fn swap_in_owner_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    swap_in_owner(path, bytes, true)
}

/// [`swap_in_owner_file`] without flushing the data to disk first. Readers still never
/// see a partly written file after a process crash (the rename is atomic); after a
/// power loss the file may be empty. Only for notes the binary rebuilds when they do
/// not parse (unit sidecars, memos, fast-edit records), never for depot data:
/// `sync_all` is a full device flush on macOS and costs milliseconds per call.
pub fn swap_in_owner_note(path: &Path, bytes: &[u8]) -> io::Result<()> {
    swap_in_owner(path, bytes, false)
}

fn swap_in_owner(path: &Path, bytes: &[u8], flush: bool) -> io::Result<()> {
    let twin = scratch_twin(path);
    let result = (|| {
        let mut file = after_mkparents(&twin, || mint_owner_file(&twin))?;
        file.write_all(bytes)?;
        if flush {
            file.sync_all()?;
        }
        drop(file);
        replace_file_moving_locked_aside(&twin, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&twin);
    }
    result
}

/// Removes a file on Windows, clearing `FILE_ATTRIBUTE_READONLY` first if needed.
#[cfg(windows)]
pub(crate) fn remove_file_clearing_readonly(path: &Path) {
    if std::fs::remove_file(path).is_err()
        && let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.permissions().readonly()
    {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(path, perms);
        let _ = std::fs::remove_file(path);
    }
}

/// Returns the hard-link count of `path` without following a final symlink.
pub fn hard_link_count(path: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::symlink_metadata(path).ok()?;
        u32::try_from(meta.nlink()).ok()
    }
    #[cfg(windows)]
    {
        win_stamp_and_links(path).ok().map(|(_, links)| links)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        None
    }
}

/// Unlinks `path` even when marked read-only, preserving `FILE_ATTRIBUTE_READONLY`
/// on any surviving hard links (such as immutable depot objects) on Windows NTFS.
pub fn unlink_readonly_preserving_links(path: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        std::fs::remove_file(path)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;

        const DELETE: u32 = 0x0001_0000;
        const FILE_SHARE_ALL: u32 = 0x0000_0007;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_DISPOSITION_INFO_EX_CLASS: i32 = 21;
        const FILE_DISPOSITION_DELETE: u32 = 0x0000_0001;
        const FILE_DISPOSITION_POSIX_SEMANTICS: u32 = 0x0000_0002;
        const FILE_DISPOSITION_IGNORE_READONLY_ATTRIBUTE: u32 = 0x0000_0010;

        #[repr(C)]
        struct FileDispositionInfoEx {
            flags: u32,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetFileInformationByHandle(
                handle: *mut std::ffi::c_void,
                class: i32,
                info: *const std::ffi::c_void,
                size: u32,
            ) -> i32;
        }

        if let Ok(file) = OpenOptions::new()
            .access_mode(DELETE)
            .share_mode(FILE_SHARE_ALL)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
        {
            for flags in [
                FILE_DISPOSITION_DELETE | FILE_DISPOSITION_POSIX_SEMANTICS | FILE_DISPOSITION_IGNORE_READONLY_ATTRIBUTE,
                FILE_DISPOSITION_DELETE | FILE_DISPOSITION_IGNORE_READONLY_ATTRIBUTE,
            ] {
                let info = FileDispositionInfoEx { flags };
                // SAFETY: valid handle and properly sized FileDispositionInfoEx buffer.
                let ok = unsafe {
                    SetFileInformationByHandle(
                        file.as_raw_handle().cast(),
                        FILE_DISPOSITION_INFO_EX_CLASS,
                        (&info as *const FileDispositionInfoEx).cast(),
                        std::mem::size_of::<FileDispositionInfoEx>() as u32,
                    )
                };
                if ok != 0 {
                    return Ok(());
                }
            }
        }
        // Fallback for non-NTFS volumes or older Windows releases.
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) => {
                if let Ok(meta) = std::fs::symlink_metadata(path)
                    && meta.permissions().readonly()
                {
                    let mut perms = meta.permissions();
                    #[allow(clippy::permissions_set_readonly_false)]
                    perms.set_readonly(false);
                    let _ = std::fs::set_permissions(path, perms);
                    return std::fs::remove_file(path);
                }
                Err(err)
            }
        }
    }
}

/// Atomically replaces `dest` with `src`. On Windows, when `dest` is locked, mapped, or
/// read-only and direct rename fails with access/sharing/exists errors, moves `dest`
/// aside to a unique sibling `.wz-old-<pid>-<seq>` first, renames `src` into `dest`
/// (rolling back `aside -> dest` on failure), and best-effort removes the aside file.
pub(crate) fn replace_file_moving_locked_aside(src: &Path, dest: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        std::fs::rename(src, dest)
    }
    #[cfg(windows)]
    {
        const ERROR_ACCESS_DENIED: i32 = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_ALREADY_EXISTS: i32 = 183;

        match std::fs::rename(src, dest) {
            Ok(()) => Ok(()),
            Err(err)
                if (err.kind() == io::ErrorKind::PermissionDenied
                    || matches!(
                        err.raw_os_error(),
                        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION | ERROR_ALREADY_EXISTS)
                    ))
                    && std::fs::symlink_metadata(dest).is_ok() =>
            {
                let name = format!(".wz-old-{}-{}", std::process::id(), next_seq());
                let aside = match dest.parent() {
                    Some(parent) => parent.join(name),
                    None => PathBuf::from(name),
                };
                if std::fs::rename(dest, &aside).is_err() {
                    return Err(err);
                }
                match std::fs::rename(src, dest) {
                    Ok(()) => {
                        remove_file_clearing_readonly(&aside);
                        Ok(())
                    }
                    Err(place_err) => {
                        let _ = std::fs::rename(&aside, dest);
                        Err(place_err)
                    }
                }
            }
            Err(err) => Err(err),
        }
    }
}

/// Opens for reading without following a final symlink and without blocking on a
/// FIFO, then switches the descriptor back to blocking mode.
pub fn open_unfollowed(path: &Path) -> io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(path)?;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid descriptor owned by `file`.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            if flags >= 0 {
                libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK);
            }
        }
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing to follow a symbolic link"));
        }
        File::open(path)
    }
}

/// Opens a regular file for reading without following a final symlink and without
/// blocking on a FIFO. Unlike [`open_unfollowed`], skips the two `fcntl(F_GETFL/F_SETFL)`
/// syscalls on Unix because regular files never return `EAGAIN` and `fstat().is_file()`
/// rejects FIFOs, devices, sockets, and directories before any read occurs.
pub(crate) fn open_regular_unfollowed(path: &Path) -> io::Result<(File, Metadata)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
        }
        Ok((file, meta))
    }
    #[cfg(not(unix))]
    {
        let file = open_unfollowed(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
        }
        Ok((file, meta))
    }
}

/// True when `meta`'s change time (modification time where change time is
/// unavailable) plus the settled guard lies strictly before `reference`.
pub fn has_quiesced(meta: &Metadata, reference: SystemTime) -> bool {
    let (stamp, nanos) = change_stamp(meta);
    let guard = if nanos == 0 { Duration::from_millis(COARSE_GUARD_MS) } else { fine_guard() };
    match stamp.checked_add(guard) {
        Some(settled_at) => settled_at < reference,
        None => false,
    }
}

/// True when both `stamp.mtime_ns` and `stamp.ctime_ns` plus the settled guard lie
/// strictly before `reference`. Uses [`fine_guard`] whenever a timestamp has a non-zero
/// sub-second part (macOS APFS, Linux ext4/btrfs/xfs, Windows NTFS/ReFS) and falls back
/// to the 2-second coarse guard only when `subsec == 0` (FAT32/HFS+/coarse clocks).
pub(crate) fn stamp_has_quiesced(stamp: InodeStamp, reference: SystemTime) -> bool {
    let settled = |ns_since_epoch: i128| -> bool {
        if ns_since_epoch < 0 {
            return false;
        }
        let Ok(secs) = u64::try_from(ns_since_epoch / 1_000_000_000) else {
            return false;
        };
        let subsec = (ns_since_epoch % 1_000_000_000) as u32;
        let guard = if subsec == 0 { Duration::from_millis(COARSE_GUARD_MS) } else { fine_guard() };
        UNIX_EPOCH
            .checked_add(Duration::new(secs, subsec))
            .and_then(|t| t.checked_add(guard))
            .is_some_and(|settled_at| settled_at < reference)
    };
    settled(stamp.mtime_ns) && settled(stamp.ctime_ns)
}

#[cfg(target_os = "macos")]
pub(crate) fn fine_guard() -> Duration {
    Duration::ZERO
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn fine_guard() -> Duration {
    Duration::from_millis(FINE_GUARD_MS)
}

#[cfg(unix)]
fn change_stamp(meta: &Metadata) -> (SystemTime, u32) {
    use std::os::unix::fs::MetadataExt;
    let secs = meta.ctime();
    let nanos = meta.ctime_nsec().clamp(0, 999_999_999) as u32;
    let stamp = if secs >= 0 {
        UNIX_EPOCH + Duration::new(secs as u64, nanos)
    } else {
        UNIX_EPOCH - Duration::from_secs(secs.unsigned_abs()) + Duration::from_nanos(nanos as u64)
    };
    (stamp, nanos)
}

#[cfg(not(unix))]
fn change_stamp(meta: &Metadata) -> (SystemTime, u32) {
    let stamp = meta.modified().unwrap_or(UNIX_EPOCH);
    let nanos = stamp.duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
    (stamp, nanos)
}

/// True when the nearest existing ancestors of `a` and `b` are on different devices/volumes.
pub fn straddles_devices(a: &Path, b: &Path) -> bool {
    #[cfg(any(unix, windows))]
    {
        match (device_of_nearest(a), device_of_nearest(b)) {
            (Some(x), Some(y)) => x != y,
            _ => false,
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (a, b);
        false
    }
}

/// Device/volume id of the nearest existing ancestor of `path` (itself included).
#[cfg(unix)]
pub(crate) fn device_of_nearest(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    let mut cursor = Some(path);
    while let Some(p) = cursor {
        let probe = if p.as_os_str().is_empty() { Path::new(".") } else { p };
        if let Ok(meta) = std::fs::metadata(probe) {
            return Some(meta.dev());
        }
        cursor = p.parent();
    }
    None
}

/// Volume serial number of the nearest existing ancestor of `path` (itself included).
#[cfg(windows)]
pub(crate) fn device_of_nearest(path: &Path) -> Option<u64> {
    let mut cursor = Some(path);
    while let Some(p) = cursor {
        let probe = if p.as_os_str().is_empty() { Path::new(".") } else { p };
        if let Ok(stamp) = win_ntfs_stamp_followed(probe)
            && stamp.dev != 0
        {
            return Some(stamp.dev);
        }
        cursor = p.parent();
    }
    None
}

/// Bytes that deleting `path` would really free (blocks shared with clones do not
/// count). `None` where the platform cannot say.
pub fn reclaimable_bytes(path: &Path) -> Option<u64> {
    private_size_of(path)
}

#[cfg(target_os = "macos")]
fn private_size_of(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    #[repr(C, packed(4))]
    struct Reply {
        length: u32,
        private_size: libc::off_t,
    }
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: plain-old-data structs, zero-initialised.
    let mut request: libc::attrlist = unsafe { std::mem::zeroed() };
    request.bitmapcount = libc::ATTR_BIT_MAP_COUNT;
    request.forkattr = libc::ATTR_CMNEXT_PRIVATESIZE;
    let mut reply = Reply { length: 0, private_size: 0 };
    // SAFETY: the pointers are valid for the sizes given.
    let rc = unsafe {
        libc::getattrlist(
            c_path.as_ptr(),
            (&mut request as *mut libc::attrlist).cast(),
            (&mut reply as *mut Reply).cast(),
            std::mem::size_of::<Reply>(),
            libc::FSOPT_NOFOLLOW | libc::FSOPT_ATTR_CMN_EXTENDED,
        )
    };
    if rc != 0 || (reply.length as usize) < std::mem::size_of::<Reply>() {
        return None;
    }
    let size = reply.private_size;
    u64::try_from(size).ok()
}

#[cfg(target_os = "linux")]
fn private_size_of(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    const FS_IOC_FIEMAP: libc::c_ulong = 0xC020_660B;
    const FIEMAP_FLAG_SYNC: u32 = 0x1;
    const FIEMAP_EXTENT_LAST: u32 = 0x1;
    const FIEMAP_EXTENT_SHARED: u32 = 0x2000;
    const EXTENTS_PER_CALL_COUNT: usize = 64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Extent {
        logical: u64,
        physical: u64,
        length: u64,
        reserved64: [u64; 2],
        flags: u32,
        reserved: [u32; 3],
    }
    #[repr(C)]
    struct Map {
        start: u64,
        length: u64,
        flags: u32,
        mapped: u32,
        count: u32,
        reserved: u32,
        extents: [Extent; EXTENTS_PER_CALL_COUNT],
    }

    let file = open_unfollowed(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let allocated = meta.blocks().saturating_mul(512);
    if allocated == 0 {
        return Some(0);
    }
    let (mut shared, mut unshared) = (0u64, 0u64);
    let mut start = 0u64;
    let mut first = true;
    loop {
        // SAFETY: plain-old-data, zero-initialised.
        let mut map: Map = unsafe { std::mem::zeroed() };
        map.start = start;
        map.length = u64::MAX - start;
        map.flags = if first { FIEMAP_FLAG_SYNC } else { 0 };
        map.count = EXTENTS_PER_CALL_COUNT as u32;
        first = false;
        // SAFETY: `map` is a valid fiemap buffer for the declared extent count.
        let rc = unsafe { libc::ioctl(file.as_raw_fd(), FS_IOC_FIEMAP as _, &mut map as *mut Map) };
        if rc != 0 {
            return None;
        }
        if map.mapped == 0 {
            break;
        }
        let mut last = false;
        for extent in &map.extents[..map.mapped as usize] {
            if extent.flags & FIEMAP_EXTENT_SHARED != 0 {
                shared += extent.length;
            } else {
                unshared += extent.length;
            }
            start = extent.logical.saturating_add(extent.length);
            last |= extent.flags & FIEMAP_EXTENT_LAST != 0;
        }
        if last {
            break;
        }
    }
    let total = shared + unshared;
    if total == 0 {
        return Some(0);
    }
    Some(((allocated as u128 * unshared as u128) / total as u128) as u64)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn private_size_of(_path: &Path) -> Option<u64> {
    None
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `WHIZZLER_STORE_VERIFY` read with the default-off flag rule.
pub fn verify_on_read_requested() -> bool {
    flag_is_on(std::env::var_os(ENV_STORE_VERIFY).as_deref())
}

/// Human-readable size in binary units with one decimal: `512 B`, `118.4 MiB`.
pub fn iec_size(n: u64) -> String {
    const UNITS: [&str; 6] = ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut value = n as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// Reads at most `cap` bytes; a longer stream is an `InvalidData` error.
pub(crate) fn read_capped(reader: &mut dyn Read, cap: u64) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    reader.take(cap.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > cap {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "larger than allowed"));
    }
    Ok(out)
}

/// Sets the modification time of a regular file to now through a no-follow,
/// non-blocking descriptor. Returns false (and does nothing) for anything else.
pub fn refresh_mtime(path: &Path) -> io::Result<bool> {
    #[cfg(unix)]
    {
        let file = open_unfollowed(path)?;
        if !file.metadata()?.is_file() {
            return Ok(false);
        }
        stamp_file_now(&file)?;
        Ok(true)
    }
    #[cfg(windows)]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Ok(false);
        }
        open_for_attrs_windows(path)?.set_modified(SystemTime::now())?;
        Ok(true)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Ok(false);
        }
        OpenOptions::new().write(true).open(path)?.set_modified(SystemTime::now())?;
        Ok(true)
    }
}

/// Like [`refresh_mtime`], but leaves the file untouched and returns `Ok(false)` when
/// it shares an inode/file-id with another hard link (`nlink > 1` on Unix,
/// `nNumberOfLinks > 1` on Windows), preventing LRU or restore touches from mutating
/// `mtime`/`ctime` on live hard-linked build artifacts.
pub(crate) fn refresh_mtime_if_unshared(path: &Path) -> io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let file = open_unfollowed(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() > 1 {
            return Ok(false);
        }
        stamp_file_now(&file)?;
        Ok(true)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        use std::os::windows::io::AsRawHandle;
        const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        const FILE_SHARE_ALL: u32 = 0x0000_0007;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || !meta.is_file()
        {
            return Ok(false);
        }
        let file = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES)
            .share_mode(FILE_SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let info = win_handle_info(file.as_raw_handle().cast())?;
        if (info.attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0 || info.links > 1 {
            return Ok(false);
        }
        file.set_modified(SystemTime::now())?;
        Ok(true)
    }
    #[cfg(not(any(unix, windows)))]
    {
        refresh_mtime(path)
    }
}

#[cfg(windows)]
pub(crate) fn open_for_attrs_windows(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    OpenOptions::new().access_mode(FILE_WRITE_ATTRIBUTES).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(path)
}

/// Sets an open file's modification time to now (access time untouched).
#[cfg(unix)]
pub(crate) fn stamp_file_now(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_NOW },
    ];
    // SAFETY: valid descriptor and a two-element timespec array.
    if unsafe { libc::futimens(file.as_raw_fd(), times.as_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Builds the `[atime=OMIT, mtime=when]` timespec pair for `utimensat(2)`.
#[cfg(unix)]
pub(crate) fn mtime_timespec(when: SystemTime) -> [libc::timespec; 2] {
    let since = when.duration_since(UNIX_EPOCH).unwrap_or_default();
    [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        libc::timespec { tv_sec: since.as_secs() as _, tv_nsec: since.subsec_nanos() as _ },
    ]
}

/// Sets the modification time of `path` without following a final symlink, reusing
/// `c_buf` to avoid per-file `CString` heap allocations in bulk sweeps.
#[cfg(unix)]
pub(crate) fn set_mtime_unfollowed_timespec_buf(
    path: &Path,
    times: &[libc::timespec; 2],
    c_buf: &mut Vec<u8>,
) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    if bytes.contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"));
    }
    c_buf.clear();
    c_buf.extend_from_slice(bytes);
    c_buf.push(0);
    // SAFETY: `c_buf` is NUL-terminated with no interior NULs and `times` has 2 elements.
    match unsafe {
        libc::utimensat(
            libc::AT_FDCWD,
            c_buf.as_ptr().cast(),
            times.as_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// Sets the modification time of `path` without following a final symlink.
pub(crate) fn set_mtime_unfollowed(path: &Path, when: SystemTime) -> io::Result<()> {
    #[cfg(unix)]
    {
        let times = mtime_timespec(when);
        let mut c_buf = Vec::new();
        set_mtime_unfollowed_timespec_buf(path, &times, &mut c_buf)
    }
    #[cfg(windows)]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Ok(());
        }
        open_for_attrs_windows(path)?.set_modified(when)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || meta.is_dir() {
            return Ok(());
        }
        OpenOptions::new().write(true).open(path)?.set_modified(when)
    }
}

/// Checks (and with `create`, makes as 0700) every directory component of `rel`
/// below the canonical `root`, never following a symlink. On Unix the walk descends
/// with `openat(O_NOFOLLOW|O_DIRECTORY)` from the root descriptor.
/// Returns `Ok(false)` when a component is missing and `create` is off.
pub(crate) fn anchor_walk(root: &Path, rel: &Path, create: bool) -> DepotResult<bool> {
    let mut names: Vec<OsString> = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(name) => names.push(name.to_os_string()),
            Component::CurDir => {}
            _ => return Err(DepotError::BadName(rel.display().to_string())),
        }
    }
    walk_names(root, &names, create)
}

#[cfg(unix)]
fn walk_names(root: &Path, names: &[OsString], create: bool) -> DepotResult<bool> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;

    let open_dir_at = |dirfd: libc::c_int, name: &std::ffi::CStr, nofollow: bool| -> io::Result<OwnedFd> {
        let mut flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
        if nofollow {
            flags |= libc::O_NOFOLLOW;
        }
        // SAFETY: valid directory descriptor (or AT_FDCWD) and C string.
        let fd = unsafe { libc::openat(dirfd, name.as_ptr(), flags) };
        if fd < 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: `fd` was just returned by openat and is owned here.
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    };
    let c_root = std::ffi::CString::new(root.as_os_str().as_bytes())
        .map_err(|_| DepotError::BadName(root.display().to_string()))?;
    let mut current = match open_dir_at(libc::AT_FDCWD, &c_root, false) {
        Ok(fd) => fd,
        Err(e) if e.kind() == io::ErrorKind::NotFound && !create => return Ok(false),
        Err(e) if e.raw_os_error() == Some(libc::ENOTDIR) => return Err(DepotError::UnsafePath(root.to_path_buf())),
        Err(e) => return Err(DepotError::io("open", root, e)),
    };
    let mut walked = root.to_path_buf();
    for name in names {
        walked.push(name);
        let c_name = std::ffi::CString::new(name.as_bytes())
            .map_err(|_| DepotError::BadName(walked.display().to_string()))?;
        let mut attempt = open_dir_at(current.as_raw_fd(), &c_name, true);
        for _ in 0..3 {
            let Err(e) = &attempt else { break };
            if e.kind() != io::ErrorKind::NotFound {
                break;
            }
            if !create {
                return Ok(false);
            }
            // SAFETY: valid descriptor and C string.
            let rc = unsafe { libc::mkdirat(current.as_raw_fd(), c_name.as_ptr(), 0o700) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::AlreadyExists {
                    return Err(DepotError::io("create directory", &walked, err));
                }
            }
            attempt = open_dir_at(current.as_raw_fd(), &c_name, true);
        }
        current = match attempt {
            Ok(fd) => fd,
            Err(e) if matches!(e.raw_os_error(), Some(libc::ELOOP) | Some(libc::ENOTDIR)) => {
                return Err(DepotError::UnsafePath(walked));
            }
            Err(e) => return Err(DepotError::io("open directory", &walked, e)),
        };
    }
    Ok(true)
}

#[cfg(not(unix))]
fn walk_names(root: &Path, names: &[OsString], create: bool) -> DepotResult<bool> {
    match std::fs::metadata(root) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(DepotError::UnsafePath(root.to_path_buf())),
        Err(e) if e.kind() == io::ErrorKind::NotFound && !create => return Ok(false),
        Err(e) => return Err(DepotError::io("open", root, e)),
    }
    let mut walked = root.to_path_buf();
    for name in names {
        walked.push(name);
        let mut attempt = std::fs::symlink_metadata(&walked);
        for _ in 0..3 {
            let Err(e) = &attempt else { break };
            if e.kind() != io::ErrorKind::NotFound {
                break;
            }
            if !create {
                return Ok(false);
            }
            if let Err(e) = std::fs::create_dir(&walked)
                && e.kind() != io::ErrorKind::AlreadyExists
            {
                return Err(DepotError::io("create directory", &walked, e));
            }
            attempt = std::fs::symlink_metadata(&walked);
        }
        let meta = attempt.map_err(|e| DepotError::io("inspect", &walked, e))?;
        #[cfg(windows)]
        let is_reparse = {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        };
        #[cfg(not(windows))]
        let is_reparse = false;
        if meta.file_type().is_symlink() || is_reparse || !meta.is_dir() {
            return Err(DepotError::UnsafePath(walked));
        }
    }
    Ok(true)
}

/// Lexical normalisation: drops `.`, pops on `..` (never above the root).
pub(crate) fn lexical_normalise(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let mut depth = 0usize;
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if depth > 0 {
                    out.pop();
                    depth -= 1;
                } else if !path.has_root() {
                    out.push("..");
                }
            }
            Component::Normal(name) => {
                out.push(name);
                depth += 1;
            }
        }
    }
    out
}

/// Identity of a file used to detect changes between two observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InodeStamp {
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl InodeStamp {
    pub fn of(meta: &Metadata) -> InodeStamp {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let whole_ns = |secs: i64, frac: i64| i128::from(secs) * 1_000_000_000 + i128::from(frac);
            InodeStamp {
                mtime_ns: whole_ns(meta.mtime(), meta.mtime_nsec()),
                ctime_ns: whole_ns(meta.ctime(), meta.ctime_nsec()),
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
            }
        }
        #[cfg(not(unix))]
        {
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as i128)
                .unwrap_or(0);
            InodeStamp { dev: 0, ino: 0, len: meta.len(), mtime_ns, ctime_ns: mtime_ns }
        }
    }

    /// Reads file/directory identity and timestamps at `path` without following a final symlink.
    pub fn at(path: &Path) -> io::Result<InodeStamp> {
        #[cfg(windows)]
        {
            win_ntfs_stamp(path)
        }
        #[cfg(not(windows))]
        {
            let meta = std::fs::symlink_metadata(path)?;
            Ok(InodeStamp::of(&meta))
        }
    }

    /// Reads file identity and timestamps from an already-open `File` handle without
    /// issuing an additional path lookup.
    #[cfg(windows)]
    pub(crate) fn of_file(file: &File) -> io::Result<InodeStamp> {
        use std::os::windows::io::AsRawHandle;
        win_stamp_from_handle(file.as_raw_handle().cast()).map(|(stamp, _, _)| stamp)
    }
}

/// Returns a full platform [`InodeStamp`] for a non-symlink regular file without redundant
/// `lstat` on Unix while reading real NTFS `(dev, ino, len, mtime_ns, ctime_ns)` on Windows.
pub(crate) fn regular_stamp_from_meta(path: &Path, meta: &Metadata) -> Option<InodeStamp> {
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        let _ = path;
        Some(InodeStamp::of(meta))
    }
    #[cfg(windows)]
    {
        InodeStamp::at(path).ok().filter(|s| s.dev != 0 || s.ino != 0)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        None
    }
}

/// Returns a full platform [`InodeStamp`] for an already-open regular `File` handle.
pub(crate) fn regular_stamp_of_file(file: &File, meta: &Metadata) -> Option<InodeStamp> {
    if !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        let _ = file;
        Some(InodeStamp::of(meta))
    }
    #[cfg(windows)]
    {
        InodeStamp::of_file(file).ok().filter(|s| s.dev != 0 || s.ino != 0)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        None
    }
}

/// True when `a` and `b` refer to the exact same underlying file on disk (e.g., hard links).
pub fn same_file_identity(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let node = |p: &Path| std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino()));
        matches!((node(a), node(b)), (Some(x), Some(y)) if x == y)
    }
    #[cfg(windows)]
    {
        let node = |p: &Path| win_ntfs_stamp_followed(p).ok().map(|s| (s.dev, s.ino));
        matches!((node(a), node(b)), (Some(x), Some(y)) if x == y && x != (0, 0))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (a, b);
        false
    }
}

/// Hardlink-invariant file identity (`dev ino len mtime`, omitting `ctime`) for
/// compiled and linked artifacts.
///
/// Cargo uplifts `.rlib`, `.exe`, `.dll`, and `.lib` outputs via `hard_link` on
/// Windows NTFS (`CreateHardLinkW`) and Linux (`link(2)`), and whizzler itself
/// hard-links alias shims, frozen executables, and patched twins. Creating a hard
/// link bumps `ctime` (`ChangeTime`) without changing file contents, `(dev, ino)`,
/// byte length, or `mtime`.
pub fn artifact_stamp(path: &Path) -> String {
    #[cfg(unix)]
    {
        let Ok(meta) = std::fs::metadata(path) else {
            return "missing".to_string();
        };
        use std::os::unix::fs::MetadataExt;
        format!("{} {} {} {}.{}", meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec())
    }
    #[cfg(windows)]
    {
        if let Ok(s) = win_ntfs_stamp_followed(path) {
            let fmt_ns = |ns: i128| format!("{}.{}", ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
            return format!("{} {} {} {}", s.dev, s.ino, s.len, fmt_ns(s.mtime_ns));
        }
        let Ok(meta) = std::fs::metadata(path) else {
            return "missing".to_string();
        };
        let mtime = meta.modified().map_or(0, |t| t.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos());
        format!("{} {mtime}", meta.len())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let Ok(meta) = std::fs::metadata(path) else {
            return "missing".to_string();
        };
        let mtime = meta.modified().map_or(0, |t| t.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos());
        format!("{} {mtime}", meta.len())
    }
}

/// Single-lookup variant of `if path.is_file() { Some(artifact_stamp(path)) } else { None }`.
pub fn artifact_stamp_if_file(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        use std::os::unix::fs::MetadataExt;
        Some(format!("{} {} {} {}.{}", meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec()))
    }
    #[cfg(windows)]
    {
        const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
        if let Ok((s, _, attrs)) = win_ntfs_stamp_inner(path, true) {
            if (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 {
                return None;
            }
            let fmt_ns = |ns: i128| format!("{}.{}", ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
            return Some(format!("{} {} {} {}", s.dev, s.ino, s.len, fmt_ns(s.mtime_ns)));
        }
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let mtime = meta.modified().map_or(0, |t| t.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos());
        Some(format!("{} {mtime}", meta.len()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let mtime = meta.modified().map_or(0, |t| t.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos());
        Some(format!("{} {mtime}", meta.len()))
    }
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct NtfsFileTime {
    low: u32,
    high: u32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct NtfsHandleInfo {
    attrs: u32,
    _creation: NtfsFileTime,
    _access: NtfsFileTime,
    write: NtfsFileTime,
    volume_serial: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
}

#[cfg(windows)]
fn win_handle_info(handle: *mut std::ffi::c_void) -> io::Result<NtfsHandleInfo> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(handle: *mut std::ffi::c_void, info: *mut NtfsHandleInfo) -> i32;
    }
    let mut info = NtfsHandleInfo::default();
    // SAFETY: valid handle and zeroed output buffer.
    if unsafe { GetFileInformationByHandle(handle, &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

#[cfg(windows)]
fn win_ntfs_stamp(path: &Path) -> io::Result<InodeStamp> {
    win_ntfs_stamp_inner(path, false).map(|(stamp, _, _)| stamp)
}

#[cfg(windows)]
fn win_ntfs_stamp_followed(path: &Path) -> io::Result<InodeStamp> {
    win_ntfs_stamp_inner(path, true).map(|(stamp, _, _)| stamp)
}

/// Reads NTFS/ReFS identity, timestamps, and hard-link count without following a final reparse point.
#[cfg(windows)]
pub(crate) fn win_stamp_and_links(path: &Path) -> io::Result<(InodeStamp, u32)> {
    win_ntfs_stamp_inner(path, false).map(|(stamp, links, _)| (stamp, links))
}

/// Reads NTFS/ReFS identity, timestamps, and `(is_file, is_dir, is_reparse)` in a single
/// handle open without following a final reparse point.
#[cfg(windows)]
pub(crate) fn win_stamp_and_kind(path: &Path) -> io::Result<(InodeStamp, bool, bool, bool)> {
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    let (stamp, _, attrs) = win_ntfs_stamp_inner(path, false)?;
    let is_reparse = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
    let is_dir = !is_reparse && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
    let is_file = !is_reparse && !is_dir;
    Ok((stamp, is_file, is_dir, is_reparse))
}

#[cfg(windows)]
fn win_stamp_from_handle(handle: *mut std::ffi::c_void) -> io::Result<(InodeStamp, u32, u32)> {
    use std::ffi::c_void;

    const FILE_BASIC_INFO_CLASS: i32 = 0;
    const FILETIME_UNIX_DIFF_100NS: i128 = 116_444_736_000_000_000;

    #[repr(C)]
    #[derive(Default)]
    struct NtfsBasicInfo {
        creation: i64,
        access: i64,
        write: i64,
        change: i64,
        attrs: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(handle: *mut c_void, class: i32, info: *mut c_void, size: u32) -> i32;
    }

    let handle_info = win_handle_info(handle)?;
    let mut basic = NtfsBasicInfo::default();
    // SAFETY: valid handle and sized output buffer for FileBasicInfo.
    let got_basic = unsafe {
        GetFileInformationByHandleEx(
            handle,
            FILE_BASIC_INFO_CLASS,
            (&mut basic as *mut NtfsBasicInfo).cast(),
            std::mem::size_of::<NtfsBasicInfo>() as u32,
        )
    } != 0;
    let to_unix_ns = |ft: i64| -> i128 { (i128::from(ft) - FILETIME_UNIX_DIFF_100NS).saturating_mul(100) };
    let write_ft = ((handle_info.write.high as i64) << 32) | (handle_info.write.low as i64);
    let mtime_ns = to_unix_ns(if got_basic { basic.write } else { write_ft });
    let ctime_ns = to_unix_ns(if got_basic { basic.change } else { write_ft });
    let len = ((handle_info.size_high as u64) << 32) | (handle_info.size_low as u64);
    let ino = ((handle_info.index_high as u64) << 32) | (handle_info.index_low as u64);
    Ok((
        InodeStamp { dev: u64::from(handle_info.volume_serial), ino, len, mtime_ns, ctime_ns },
        handle_info.links,
        handle_info.attrs,
    ))
}

#[cfg(windows)]
fn win_ntfs_stamp_inner(path: &Path, follow_links: bool) -> io::Result<(InodeStamp, u32, u32)> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const FILE_SHARE_ALL: u32 = 0x0000_0007;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    let flags = if follow_links {
        FILE_FLAG_BACKUP_SEMANTICS
    } else {
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    };
    let file = OpenOptions::new().access_mode(FILE_READ_ATTRIBUTES).share_mode(FILE_SHARE_ALL).custom_flags(flags).open(path)?;
    win_stamp_from_handle(file.as_raw_handle().cast())
}

/// Returns whether the volume backing `handle` advertises `FILE_SUPPORTS_BLOCK_REFCOUNTING`
/// (true on Windows ReFS / Dev Drive volumes, false on NTFS/FAT).
#[cfg(windows)]
pub(crate) fn win_handle_supports_block_refcounting(handle: *mut std::ffi::c_void) -> Option<bool> {
    const FILE_SUPPORTS_BLOCK_REFCOUNTING: u32 = 0x0800_0000;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetVolumeInformationByHandleW(
            file: *mut std::ffi::c_void,
            vol_name_buf: *mut u16,
            vol_name_size: u32,
            vol_serial: *mut u32,
            max_comp_len: *mut u32,
            fs_flags: *mut u32,
            fs_name_buf: *mut u16,
            fs_name_size: u32,
        ) -> i32;
    }
    let mut fs_flags: u32 = 0;
    // SAFETY: valid file/dir handle and out pointer for `fs_flags`; optional buffers are null/0.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            handle,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut fs_flags,
            std::ptr::null_mut(),
            0,
        )
    };
    (ok != 0).then_some((fs_flags & FILE_SUPPORTS_BLOCK_REFCOUNTING) != 0)
}

/// Returns whether the volume holding `path` supports ReFS / Dev Drive block cloning.
#[cfg(windows)]
pub(crate) fn win_path_supports_block_refcounting(path: &Path) -> Option<bool> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const FILE_SHARE_ALL: u32 = 0x0000_0007;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
        .ok()?;
    win_handle_supports_block_refcounting(file.as_raw_handle().cast())
}

/// Sets Unix permission bits (no-op elsewhere).
#[cfg(unix)]
pub(crate) fn chmod_path(path: &Path, mode: u32) -> io::Result<()> {
    let bits = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(mode);
    std::fs::set_permissions(path, bits)
}

/// Sets Unix permission bits (no-op elsewhere).
#[cfg(not(unix))]
pub(crate) fn chmod_path(_: &Path, _: u32) -> io::Result<()> {
    Ok(())
}

/// True when the metadata has any executable bit (always false off Unix).
#[cfg(unix)]
pub(crate) fn has_exec_bit(meta: &Metadata) -> bool {
    const ANY_EXEC: u32 = 0o111;
    std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & ANY_EXEC != 0
}

/// True when the metadata has any executable bit (always false off Unix).
#[cfg(not(unix))]
pub(crate) fn has_exec_bit(_: &Metadata) -> bool {
    false
}

/// Removes a file or a whole directory tree without following symlinks.
pub(crate) fn erase_path(path: &Path) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_dir() { std::fs::remove_dir_all(path) } else { std::fs::remove_file(path) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn fsguard_owner_dirs_and_files_are_private() {
        let dir = scratch_dir("fsguard-private");
        let nested = dir.join("a/b/c");
        mint_owner_dirs(&nested).unwrap();
        let file = nested.join("f");
        mint_owner_file(&file).unwrap().write_all(b"x").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(dir.join("a")).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(std::fs::metadata(&nested).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(mint_owner_file(&file).is_err(), "exclusive create must refuse an existing file");
    }

    #[cfg(unix)]
    #[test]
    fn fsguard_exclusive_create_refuses_symlinks() {
        let dir = scratch_dir("fsguard-symlink");
        let target = dir.join("target");
        let link = dir.join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(mint_owner_file(&link).is_err());
        assert!(!target.exists(), "must never create through a dangling symlink");
        std::fs::write(&target, b"x").unwrap();
        assert!(open_unfollowed(&link).is_err());
    }

    #[test]
    fn fsguard_scratch_twin_is_unique_hidden_sibling() {
        let path = Path::new("/some/dir/out.rlib");
        let a = scratch_twin(path);
        let b = scratch_twin(path);
        assert_ne!(a, b);
        assert_ne!(a, path);
        assert_eq!(a.parent(), path.parent());
        let leaf = a.file_name().unwrap().to_string_lossy().into_owned();
        assert!(leaf.starts_with(".wz~out.rlib."), "{leaf}");
        assert!(leaf.contains(&format!(".{}.", std::process::id())));
    }

    #[test]
    fn fsguard_after_mkparents_creates_and_retries_once() {
        let dir = scratch_dir("fsguard-lazy");
        let path = dir.join("x/y/z.txt");
        after_mkparents(&path, || std::fs::write(&path, b"hi")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"hi");
        swap_in_owner_file(&dir.join("q/r.txt"), b"swap").unwrap();
        assert_eq!(std::fs::read(dir.join("q/r.txt")).unwrap(), b"swap");
    }

    #[test]
    fn fsguard_owner_notes_replace_whole_files_and_leave_no_twins() {
        let dir = scratch_dir("fsguard-note");
        let path = dir.join("n/note.txt");
        swap_in_owner_note(&path, b"first").unwrap();
        swap_in_owner_note(&path, b"second, longer").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second, longer");
        let left: Vec<_> = std::fs::read_dir(dir.join("n")).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("note.txt")], "the temp sibling is renamed away");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0, "owner-only like every owner file");
        }
    }

    #[cfg(unix)]
    #[test]
    fn fsguard_settled_guard_coarse_and_fine() {
        let dir = scratch_dir("fsguard-settled");
        let file = dir.join("f");
        std::fs::write(&file, b"x").unwrap();
        let meta = std::fs::metadata(&file).unwrap();
        let (stamp, nanos) = change_stamp(&meta);
        assert!(!has_quiesced(&meta, stamp), "a file is never settled at its own change time");
        assert!(has_quiesced(&meta, stamp + Duration::from_secs(3)));
        if nanos != 0 {
            let guard = fine_guard();
            assert!(has_quiesced(&meta, stamp + guard + Duration::from_millis(1)));
            assert!(!has_quiesced(&meta, stamp + guard));
        }
    }

    #[test]
    fn fsguard_iec_size_uses_binary_units() {
        assert_eq!(iec_size(0), "0 B");
        assert_eq!(iec_size(512), "512 B");
        assert_eq!(iec_size(1024), "1.0 KiB");
        assert_eq!(iec_size(118 * 1024 * 1024 + 400 * 1024), "118.4 MiB");
        assert_eq!(iec_size(3 << 30), "3.0 GiB");
    }

    #[test]
    fn fsguard_lexical_normalise_never_climbs_above_root() {
        assert_eq!(lexical_normalise(Path::new("/a/./b/../c")), PathBuf::from("/a/c"));
        assert_eq!(lexical_normalise(Path::new("/../../x")), PathBuf::from("/x"));
    }

    #[cfg(unix)]
    #[test]
    fn fsguard_anchor_walk_refuses_symlinked_components() {
        let dir = scratch_dir("fsguard-walk");
        let real = std::fs::canonicalize(&dir).unwrap();
        assert!(!anchor_walk(&real, Path::new("a/b"), false).unwrap());
        assert!(anchor_walk(&real, Path::new("a/b"), true).unwrap());
        assert!(real.join("a/b").is_dir());
        std::fs::create_dir(real.join("elsewhere")).unwrap();
        std::os::unix::fs::symlink(real.join("elsewhere"), real.join("a/link")).unwrap();
        assert!(matches!(anchor_walk(&real, Path::new("a/link/c"), true), Err(DepotError::UnsafePath(_))));
        assert!(!real.join("elsewhere/c").exists());
        std::fs::write(real.join("a/file"), b"x").unwrap();
        assert!(matches!(anchor_walk(&real, Path::new("a/file"), false), Err(DepotError::UnsafePath(_))));
    }

    #[test]
    fn fsguard_straddles_devices_is_false_for_one_dir() {
        let dir = scratch_dir("fsguard-dev");
        assert!(!straddles_devices(&dir, &dir.join("missing/child")));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn fsguard_refresh_mtime_if_unshared_skips_hard_linked_files() {
        let dir = scratch_dir("fsguard-mtime-unshared");
        let file = dir.join("libproc.dylib");
        std::fs::write(&file, b"payload").unwrap();
        chmod_path(&file, 0o555).unwrap();
        let old = SystemTime::now() - Duration::from_secs(3600);
        set_mtime_unfollowed(&file, old).unwrap();

        // nlink == 1: advances mtime and returns Ok(true).
        let before = InodeStamp::at(&file).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert!(refresh_mtime_if_unshared(&file).unwrap());
        let after = InodeStamp::at(&file).unwrap();
        assert!(after.mtime_ns > before.mtime_ns, "unshared file mtime must advance");

        // nlink > 1: returns Ok(false) and leaves mtime & ctime untouched on both links.
        set_mtime_unfollowed(&file, old).unwrap();
        let sibling = dir.join("sibling.dylib");
        std::fs::hard_link(&file, &sibling).unwrap();
        let before_file = InodeStamp::at(&file).unwrap();
        let before_sibling = InodeStamp::at(&sibling).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert!(!refresh_mtime_if_unshared(&file).unwrap());
        assert_eq!(InodeStamp::at(&file).unwrap(), before_file);
        assert_eq!(InodeStamp::at(&sibling).unwrap(), before_sibling);

        // Once the extra link is removed, nlink returns to 1 and refresh succeeds again.
        std::fs::remove_file(&sibling).unwrap();
        assert!(refresh_mtime_if_unshared(&file).unwrap());
        assert!(InodeStamp::at(&file).unwrap().mtime_ns > before_file.mtime_ns);
    }

    #[cfg(windows)]
    #[test]
    fn fsguard_replace_file_moving_locked_aside_replaces_readonly_and_mapped_files() {
        use std::ffi::c_void;
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;

        const FILE_READ_DATA: u32 = 0x0000_0001;
        const FILE_EXECUTE: u32 = 0x0000_0020;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_DELETE: u32 = 0x0000_0004;
        const PAGE_READONLY: u32 = 0x02;
        const SEC_IMAGE: u32 = 0x0100_0000;
        const FILE_MAP_READ: u32 = 0x0004;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateFileMappingW(
                file: *mut c_void,
                attrs: *mut c_void,
                protect: u32,
                max_high: u32,
                max_low: u32,
                name: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                mapping: *mut c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn UnmapViewOfFile(addr: *const c_void) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        let dir = scratch_dir("fsguard-move-aside");

        // 1. Read-only destination is moved aside and cleanly removed after replacement.
        let ro_dest = dir.join("readonly.bin");
        let ro_src = dir.join("readonly.new");
        std::fs::write(&ro_dest, b"old-ro").unwrap();
        let mut perms = std::fs::metadata(&ro_dest).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&ro_dest, perms).unwrap();
        std::fs::write(&ro_src, b"new-ro").unwrap();
        replace_file_moving_locked_aside(&ro_src, &ro_dest).unwrap();
        assert_eq!(std::fs::read(&ro_dest).unwrap(), b"new-ro");
        assert!(!ro_src.exists());
        let has_aside = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with(".wz-old-"));
        assert!(!has_aside, "unlocked read-only aside file must be cleaned up");

        // 2. Open reader without FILE_SHARE_DELETE fails cleanly and preserves both files.
        let lock_dest = dir.join("exclusive.bin");
        let lock_src = dir.join("exclusive.new");
        std::fs::write(&lock_dest, b"locked-old").unwrap();
        std::fs::write(&lock_src, b"locked-new").unwrap();
        let hold = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(&lock_dest)
            .unwrap();
        assert!(replace_file_moving_locked_aside(&lock_src, &lock_dest).is_err());
        assert_eq!(std::fs::read(&lock_dest).unwrap(), b"locked-old");
        assert_eq!(std::fs::read(&lock_src).unwrap(), b"locked-new");
        drop(hold);
        replace_file_moving_locked_aside(&lock_src, &lock_dest).unwrap();
        assert_eq!(std::fs::read(&lock_dest).unwrap(), b"locked-new");

        // 3. Open reader with FILE_SHARE_READ | FILE_SHARE_DELETE (and mapped PE image when
        //    available) is moved aside and replaced while the active handle keeps old bytes.
        let mapped_dest = dir.join("mapped.exe");
        let mapped_src = dir.join("mapped.new");
        let pe_bytes = std::env::current_exe().ok().and_then(|p| std::fs::read(p).ok());
        if let Some(exe_bytes) = pe_bytes {
            std::fs::write(&mapped_dest, &exe_bytes).unwrap();
            std::fs::write(&mapped_src, b"replacement-exe-bytes").unwrap();
            let img_file = OpenOptions::new()
                .access_mode(FILE_READ_DATA | FILE_EXECUTE)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
                .open(&mapped_dest)
                .unwrap();
            // SAFETY: valid file handle; null security attributes and name.
            let mapping = unsafe {
                CreateFileMappingW(
                    img_file.as_raw_handle().cast(),
                    std::ptr::null_mut(),
                    PAGE_READONLY | SEC_IMAGE,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            let view = if !mapping.is_null() {
                // SAFETY: valid section mapping handle.
                unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) }
            } else {
                std::ptr::null_mut()
            };
            if !view.is_null() {
                // Direct rename must fail while the PE image section is mapped.
                assert!(std::fs::rename(&mapped_src, &mapped_dest).is_err());
            }
            let replaced = replace_file_moving_locked_aside(&mapped_src, &mapped_dest);
            if !view.is_null() {
                // SAFETY: `view` came from `MapViewOfFile`.
                unsafe { UnmapViewOfFile(view) };
            }
            if !mapping.is_null() {
                // SAFETY: `mapping` came from `CreateFileMappingW`.
                unsafe { CloseHandle(mapping) };
            }
            drop(img_file);
            replaced.expect("replace_file_moving_locked_aside must replace mapped executable");
            assert_eq!(std::fs::read(&mapped_dest).unwrap(), b"replacement-exe-bytes");
            assert!(!mapped_src.exists());
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                if entry.file_name().to_string_lossy().starts_with(".wz-old-") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn fsguard_walk_names_rejects_ntfs_junction() {
        let dir = scratch_dir("fsguard-junction");
        let real = std::fs::canonicalize(&dir).unwrap();
        let outside = real.join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::fs::create_dir(real.join("a")).unwrap();
        let junction = real.join("a").join("junc");
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&outside)
            .status();
        if status.is_ok_and(|s| s.success()) {
            assert!(matches!(
                anchor_walk(&real, Path::new("a/junc/c"), true),
                Err(DepotError::UnsafePath(_))
            ));
            assert!(!outside.join("c").exists());
            let _ = std::fs::remove_dir(&junction);
        }
    }

    #[cfg(windows)]
    #[test]
    fn fsguard_refresh_mtime_advances_readonly_file_on_windows() {
        let dir = scratch_dir("fsguard-mtime-win");
        let file = dir.join("obj.bin");
        std::fs::write(&file, b"payload").unwrap();
        let old = SystemTime::now() - Duration::from_secs(3600);
        set_mtime_unfollowed(&file, old).unwrap();
        let mut perms = std::fs::metadata(&file).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&file, perms).unwrap();
        let before = std::fs::metadata(&file).unwrap().modified().unwrap();
        assert!(refresh_mtime(&file).unwrap());
        let after = std::fs::metadata(&file).unwrap().modified().unwrap();
        assert!(after > before, "refresh_mtime must advance mtime on read-only Windows files");
        // Restore writable so cleanup succeeds.
        let mut perms = std::fs::metadata(&file).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&file, perms).unwrap();
    }

    #[test]
    fn fsguard_artifact_stamp_survives_hard_link_and_catches_replace() {
        let dir = scratch_dir("fsguard-artifact-stamp");
        let file = dir.join("libdemo.rlib");
        let link = dir.join("uplifted.rlib");
        assert_eq!(artifact_stamp(&file), "missing");
        assert_eq!(artifact_stamp_if_file(&file), None);
        assert_eq!(artifact_stamp_if_file(&dir), None);

        std::fs::write(&file, b"rlib-payload-v1").unwrap();
        let before = artifact_stamp(&file);
        assert_eq!(artifact_stamp_if_file(&file).as_deref(), Some(before.as_str()));

        // Sleep past one OS timestamp tick so hard_link visibly bumps ctime/ChangeTime.
        std::thread::sleep(Duration::from_millis(35));
        std::fs::hard_link(&file, &link).unwrap();
        assert_eq!(artifact_stamp(&file), before, "hard-link uplift must not invalidate artifact_stamp");
        assert_eq!(artifact_stamp(&link), before, "hard-linked twin must share the same artifact_stamp");

        std::thread::sleep(Duration::from_millis(35));
        std::fs::write(&file, b"rlib-payload-v2-longer").unwrap();
        assert_ne!(artifact_stamp(&file), before, "content rewrite must change artifact_stamp");
    }
}
