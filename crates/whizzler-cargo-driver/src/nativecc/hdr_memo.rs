//! On-disk binary header scan/hash memoization (`<cc_objdir>/hdr-memo/`).
//!
//! Caches `(sha256, tainted, include_probes)` keyed by `(dev, ino, len, mtime, ctime)`
//! for regular quiesced headers so repeated C translation units and warm cache hits
//! avoid re-reading and re-hashing unchanged project headers.

use std::collections::HashSet;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use whizzler_depot::hash_of_bytes;

use crate::nativecc::screen::IncludeProbe;

/// On-disk header scan/hash memo directory under `<cc_objdir>`.
pub(crate) const HDR_MEMO_DIR: &str = "hdr-memo";
/// Magic header + format version of a binary header memo record.
const HDR_MEMO_MAGIC: &[u8; 8] = b"WZHM\x01\0\0\0";
/// Minimum age on both `mtime` and `ctime` before a header may be memoized or recalled.
const HDR_MEMO_QUIESCE_SECS: u64 = 2;
/// Maximum serialized byte size of one header memo record.
const HDR_MEMO_MAX_BYTES: u64 = 1024 * 1024;
/// Headers at or below this byte length are read, tainted, and hashed directly in memory
/// instead of touching `depot/hdr-memo` on disk. Set low enough (1 KiB) that repeated
/// crate headers such as `oniguruma`'s 4-30 KiB headers hit the memo across TUs.
pub(crate) const HDR_MEMO_MIN_BYTES: u64 = 1024;

/// Full Unix inode stamp used to validate a memoized header scan without re-reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HeaderInodeStamp {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) len: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
}

impl HeaderInodeStamp {
    pub(crate) fn from_meta(meta: &std::fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeaderMemo {
    pub(crate) stamp: HeaderInodeStamp,
    pub(crate) sha256: [u8; 32],
    pub(crate) tainted: bool,
    pub(crate) probes: Vec<String>,
}

fn stamp_time(sec: i64, nsec: i64) -> Option<SystemTime> {
    let nsec = u32::try_from(nsec).ok().filter(|&n| n < 1_000_000_000)?;
    if sec >= 0 {
        SystemTime::UNIX_EPOCH.checked_add(Duration::new(sec as u64, nsec))
    } else {
        SystemTime::UNIX_EPOCH
            .checked_sub(Duration::from_secs(sec.unsigned_abs()))?
            .checked_add(Duration::from_nanos(u64::from(nsec)))
    }
}

pub(crate) fn stamp_quiesced(stamp: HeaderInodeStamp, reference: SystemTime) -> bool {
    let guard = Duration::from_secs(HDR_MEMO_QUIESCE_SECS);
    let mtime_ok = stamp_time(stamp.mtime_sec, stamp.mtime_nsec)
        .and_then(|t| t.checked_add(guard))
        .is_some_and(|settled| settled < reference);
    let ctime_ok = stamp_time(stamp.ctime_sec, stamp.ctime_nsec)
        .and_then(|t| t.checked_add(guard))
        .is_some_and(|settled| settled < reference);
    mtime_ok && ctime_ok
}

pub(crate) fn encode_probe(probe: &IncludeProbe) -> String {
    let tag = if probe.quoted { 'q' } else { 'a' };
    let mut out = String::with_capacity(1 + probe.name.len());
    out.push(tag);
    out.push_str(&probe.name);
    out
}

pub(crate) fn decode_probe(raw: &str) -> Option<IncludeProbe> {
    let (quoted, name) = if let Some(name) = raw.strip_prefix('q') {
        (true, name)
    } else {
        let name = raw.strip_prefix('a')?;
        (false, name)
    };
    (!name.is_empty()).then(|| IncludeProbe { name: name.to_string(), quoted })
}

fn take_slice<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = pos.checked_add(len)?;
    let slice = buf.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let raw: [u8; 4] = take_slice(buf, pos, 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let raw: [u8; 8] = take_slice(buf, pos, 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(raw))
}

fn read_i64_le(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let raw: [u8; 8] = take_slice(buf, pos, 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(raw))
}

pub(crate) fn encode_hdr_memo(memo: &HeaderMemo) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(HDR_MEMO_MAGIC.len() + 56 + 32 + 1 + 4);
    out.extend_from_slice(HDR_MEMO_MAGIC);
    out.extend_from_slice(&memo.stamp.dev.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ino.to_le_bytes());
    out.extend_from_slice(&memo.stamp.len.to_le_bytes());
    out.extend_from_slice(&memo.stamp.mtime_sec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.mtime_nsec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ctime_sec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ctime_nsec.to_le_bytes());
    out.extend_from_slice(&memo.sha256);
    out.push(u8::from(memo.tainted));
    out.extend_from_slice(&u32::try_from(memo.probes.len()).ok()?.to_le_bytes());
    for probe in &memo.probes {
        decode_probe(probe)?;
        out.extend_from_slice(&u32::try_from(probe.len()).ok()?.to_le_bytes());
        out.extend_from_slice(probe.as_bytes());
        if u64::try_from(out.len()).ok()? > HDR_MEMO_MAX_BYTES {
            return None;
        }
    }
    (u64::try_from(out.len()).ok()? <= HDR_MEMO_MAX_BYTES).then_some(out)
}

pub(crate) fn decode_hdr_memo(bytes: &[u8]) -> Option<HeaderMemo> {
    if u64::try_from(bytes.len()).ok()? > HDR_MEMO_MAX_BYTES {
        return None;
    }
    let mut pos = 0usize;
    if take_slice(bytes, &mut pos, HDR_MEMO_MAGIC.len())? != HDR_MEMO_MAGIC {
        return None;
    }
    let stamp = HeaderInodeStamp {
        dev: read_u64_le(bytes, &mut pos)?,
        ino: read_u64_le(bytes, &mut pos)?,
        len: read_u64_le(bytes, &mut pos)?,
        mtime_sec: read_i64_le(bytes, &mut pos)?,
        mtime_nsec: read_i64_le(bytes, &mut pos)?,
        ctime_sec: read_i64_le(bytes, &mut pos)?,
        ctime_nsec: read_i64_le(bytes, &mut pos)?,
    };
    let sha256: [u8; 32] = take_slice(bytes, &mut pos, 32)?.try_into().ok()?;
    let tainted = match *take_slice(bytes, &mut pos, 1)?.first()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let probe_count = read_u32_le(bytes, &mut pos)? as usize;
    let remaining = bytes.len().saturating_sub(pos);
    let mut probes = Vec::with_capacity(probe_count.min(remaining / 5));
    for _ in 0..probe_count {
        let len = read_u32_le(bytes, &mut pos)? as usize;
        let raw = std::str::from_utf8(take_slice(bytes, &mut pos, len)?).ok()?;
        decode_probe(raw)?;
        probes.push(raw.to_string());
    }
    (pos == bytes.len()).then_some(HeaderMemo { stamp, sha256, tainted, probes })
}

pub(crate) fn hdr_memo_path(memo_root: &Path, header_path: &Path) -> PathBuf {
    let key = hash_of_bytes(header_path.as_os_str().as_encoded_bytes());
    memo_root.join(&key.as_str()[..2]).join(key.as_str())
}

/// Opens a regular file without following a final symlink or blocking on a FIFO,
/// skipping the two `fcntl(F_GETFL/F_SETFL)` syscalls of `open_unfollowed` since
/// regular files never return `EAGAIN` and `fstat().is_file()` rejects non-regular files.
pub(crate) fn open_regular_unfollowed(path: &Path) -> std::io::Result<(std::fs::File, std::fs::Metadata)> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file"));
    }
    Ok((file, meta))
}

pub(crate) fn read_hdr_memo_at(path: &Path, expected: HeaderInodeStamp) -> Option<HeaderMemo> {
    let (file, meta) = open_regular_unfollowed(path).ok()?;
    // SAFETY: `geteuid` has no preconditions.
    if meta.uid() != unsafe { libc::geteuid() }
        || meta.mode() & 0o077 != 0
        || meta.len() > HDR_MEMO_MAX_BYTES
    {
        return None;
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(HDR_MEMO_MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
    let memo = decode_hdr_memo(&bytes)?;
    (memo.stamp == expected).then_some(memo)
}

#[cfg(test)]
pub(crate) fn read_hdr_memo(memo_root: &Path, header_path: &Path, expected: HeaderInodeStamp) -> Option<HeaderMemo> {
    read_hdr_memo_at(&hdr_memo_path(memo_root, header_path), expected)
}

fn existing_memo_matches(path: &Path, expected_bytes: &[u8]) -> bool {
    let Ok((file, meta)) = open_regular_unfollowed(path) else { return false };
    // SAFETY: `geteuid` has no preconditions.
    if meta.uid() != unsafe { libc::geteuid() }
        || meta.mode() & 0o077 != 0
        || meta.len() != expected_bytes.len() as u64
    {
        return false;
    }
    let mut existing = Vec::with_capacity(expected_bytes.len());
    file.take(expected_bytes.len() as u64 + 1).read_to_end(&mut existing).is_ok()
        && existing == expected_bytes
}

/// Writes `memo` to `path`, creating its shard parent only once per `ensured_dirs`
/// set. When `check_existing` is true, skips rewriting if an owner-only regular file
/// with identical bytes already exists at `path`. Returns `true` if the file was written.
pub(crate) fn write_hdr_memo_cached(
    path: &Path,
    memo: &HeaderMemo,
    ensured_dirs: &mut HashSet<PathBuf>,
    check_existing: bool,
) -> bool {
    let Some(bytes) = encode_hdr_memo(memo) else { return false };
    if check_existing && existing_memo_matches(path, &bytes) {
        return false;
    }
    let Some(parent) = path.parent() else { return false };
    if !ensured_dirs.contains(parent) {
        if whizzler_depot::mint_owner_dirs(parent).is_err() {
            return false;
        }
        ensured_dirs.insert(parent.to_path_buf());
    }
    whizzler_depot::swap_in_owner_note(path, &bytes).is_ok()
}

#[cfg(test)]
pub(crate) fn write_hdr_memo(memo_root: &Path, header_path: &Path, memo: &HeaderMemo) {
    let mut ensured = HashSet::new();
    let _ = write_hdr_memo_cached(&hdr_memo_path(memo_root, header_path), memo, &mut ensured, false);
}

pub(crate) fn regular_quiesced_stamp(path: &Path, epoch: SystemTime) -> Option<HeaderInodeStamp> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return None;
    }
    let stamp = HeaderInodeStamp::from_meta(&meta);
    stamp_quiesced(stamp, epoch).then_some(stamp)
}
