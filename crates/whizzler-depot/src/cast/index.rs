//! Git index v2/v3/v4 fast cleanliness check (§11.8.3, Unix only). Answers *clean*,
//! *unknown* (run `git status`) or *never* (do not restore).

use std::borrow::Cow;
use std::collections::HashSet;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::sha256::Sha256;

use super::gitdir::{GitPlace, ObjectFormat};
use super::{read_i128_le, read_u64_le};
use crate::fsguard::{open_unfollowed, read_capped, swap_in_owner_note, InodeStamp};
use crate::layout::AREA_WZ;

const INDEX_SIGNATURE: &[u8; 4] = b"DIRC";
const INDEX_LIMIT_BYTES: u64 = 1 << 30;
const MODE_FILE: u32 = 0o100644;
const MODE_EXEC: u32 = 0o100755;
const MODE_LINK: u32 = 0o120000;
const FLAG_ASSUME_VALID: u16 = 1 << 15;
const FLAG_EXTENDED: u16 = 1 << 14;
const EXT_SKIP_WORKTREE: u16 = 1 << 14;
const EXT_INTENT_TO_ADD: u16 = 1 << 13;
const PARALLEL_FROM_COUNT: usize = 1024;
const SMALL_PARALLEL_UNTIL_COUNT: usize = 4096;
const SMALL_HASH_THREADS_COUNT: usize = 4;
const HASH_THREADS_COUNT: usize = 16;
const HASH_BATCH_COUNT: usize = 32;
const INDEX_STAT_CACHE_DIR: &str = "git-index-stat";
const INDEX_STAT_CACHE_MAGIC: &[u8; 8] = b"WZIS\x01\0\0\0";
const INDEX_STAT_CACHE_BYTES: usize = 136;
const INDEX_QUIESCENCE: Duration = Duration::from_secs(2);

/// The answer of the fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexVerdict {
    Clean { hashed: usize },
    Unknown,
    Never,
}

/// One stage-0 index entry borrowing `id` (and `name` for v2/v3) from the raw index buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagedRow<'a> {
    pub ctime_s: u32,
    pub ctime_ns: u32,
    pub mtime_s: u32,
    pub mtime_ns: u32,
    pub ino: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub size: u32,
    pub id: &'a [u8],
    pub name: Cow<'a, [u8]>,
}

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    let b = bytes.get(at..at + 2)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn path_is_safe(name: &[u8]) -> bool {
    !name.is_empty()
        && name.split(|b| *b == b'/').all(|seg| !seg.is_empty() && seg != b"." && seg != b".." && !seg.eq_ignore_ascii_case(b".git"))
}

/// Parses an index. `Err` carries `Unknown` (structural problems) or `Never`
/// (entries that hide work-tree state).
#[cfg(test)]
pub(crate) fn decode_git_index(bytes: &[u8], format: ObjectFormat) -> Result<Vec<StagedRow<'_>>, IndexVerdict> {
    decode_git_index_inner(bytes, format, true)
}

fn decode_git_index_inner(bytes: &[u8], format: ObjectFormat, verify_checksum: bool) -> Result<Vec<StagedRow<'_>>, IndexVerdict> {
    use IndexVerdict::{Never, Unknown};
    let id_len = format.id_bytes();
    if bytes.len() < 12 + id_len || &bytes[..4] != INDEX_SIGNATURE {
        return Err(Unknown);
    }
    let body_end = bytes.len() - id_len;
    if verify_checksum {
        let checksum = &bytes[body_end..];
        if checksum.iter().all(|b| *b == 0) || format.hash(&[&bytes[..body_end]]) != checksum {
            return Err(Unknown);
        }
    }
    let version = be32(bytes, 4).ok_or(Unknown)?;
    if !(2..=4).contains(&version) {
        return Err(Unknown);
    }
    let count = be32(bytes, 8).ok_or(Unknown)? as usize;
    let mut at = 12usize;
    let mut entries: Vec<StagedRow<'_>> = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count {
        let start = at;
        let field = |i: usize| be32(bytes, start + 4 * i).ok_or(Unknown);
        let (ctime_s, ctime_ns, mtime_s, mtime_ns) = (field(0)?, field(1)?, field(2)?, field(3)?);
        let (ino, mode, uid, gid, size) = (field(5)?, field(6)?, field(7)?, field(8)?, field(9)?);
        let id = bytes.get(start + 40..start + 40 + id_len).ok_or(Unknown)?;
        at = start + 40 + id_len;
        let flags = be16(bytes, at).ok_or(Unknown)?;
        at += 2;
        let mut skip_worktree = false;
        let mut intent_to_add = false;
        if flags & FLAG_EXTENDED != 0 {
            if version < 3 {
                return Err(Unknown);
            }
            let ext = be16(bytes, at).ok_or(Unknown)?;
            at += 2;
            if ext & !(EXT_SKIP_WORKTREE | EXT_INTENT_TO_ADD) != 0 {
                return Err(Unknown);
            }
            skip_worktree = ext & EXT_SKIP_WORKTREE != 0;
            intent_to_add = ext & EXT_INTENT_TO_ADD != 0;
        }
        let stage = (flags >> 12) & 0x3;
        if flags & FLAG_ASSUME_VALID != 0 || stage != 0 || skip_worktree || intent_to_add {
            return Err(Never);
        }
        let prev: &[u8] = entries.last().map_or(&[], |e| e.name.as_ref());
        let name: Cow<'_, [u8]> = if version == 4 {
            // Prefix compression: varint (bytes to strip from the previous name), then NUL-terminated suffix.
            let mut c = *bytes.get(at).ok_or(Unknown)?;
            at += 1;
            let mut strip = (c & 0x7f) as usize;
            while c & 0x80 != 0 {
                c = *bytes.get(at).ok_or(Unknown)?;
                at += 1;
                strip = strip.checked_add(1).ok_or(Unknown)?.checked_mul(128).ok_or(Unknown)? + (c & 0x7f) as usize;
            }
            if strip > prev.len() {
                return Err(Unknown);
            }
            let nul = bytes.get(at..body_end).ok_or(Unknown)?.iter().position(|b| *b == 0).ok_or(Unknown)?;
            let mut name = Vec::with_capacity((prev.len() - strip) + nul);
            name.extend_from_slice(&prev[..prev.len() - strip]);
            name.extend_from_slice(&bytes[at..at + nul]);
            at += nul + 1;
            Cow::Owned(name)
        } else {
            let nul = bytes.get(at..body_end).ok_or(Unknown)?.iter().position(|b| *b == 0).ok_or(Unknown)?;
            let name = Cow::Borrowed(&bytes[at..at + nul]);
            let fixed = at - start;
            let padded = (fixed + nul + 8) & !7;
            let pad = bytes.get(at + nul..start + padded).ok_or(Unknown)?;
            if pad.iter().any(|b| *b != 0) {
                return Err(Unknown);
            }
            at = start + padded;
            name
        };
        let declared = (flags & 0x0fff) as usize;
        if (declared < 0x0fff && declared != name.len()) || (declared == 0x0fff && name.len() < 0x0fff) {
            return Err(Unknown);
        }
        if !matches!(mode, MODE_FILE | MODE_EXEC | MODE_LINK) || !path_is_safe(&name) {
            return Err(Unknown);
        }
        if !entries.is_empty() && name.as_ref() <= prev {
            return Err(Unknown);
        }
        entries.push(StagedRow { ctime_s, ctime_ns, mtime_s, mtime_ns, ino, mode, uid, gid, size, id, name });
    }
    // Extensions: optional ones (uppercase first byte) are skipped, mandatory ones are unknown.
    while at < body_end {
        let sig = bytes.get(at..at + 4).ok_or(Unknown)?;
        let len = be32(bytes, at + 4).ok_or(Unknown)? as usize;
        if !sig[0].is_ascii_uppercase() {
            return Err(Unknown);
        }
        at = at.checked_add(8 + len).ok_or(Unknown)?;
        if at > body_end {
            return Err(Unknown);
        }
    }
    Ok(entries)
}

struct TreeFrame<'a> {
    name: &'a [u8],
    body: Vec<u8>,
    prefix_blobs: Vec<&'a [u8]>,
}

fn push_blob_entry(body: &mut Vec<u8>, mode: u32, name: &[u8], id: &[u8]) {
    match mode {
        MODE_FILE => body.extend_from_slice(b"100644 "),
        MODE_EXEC => body.extend_from_slice(b"100755 "),
        MODE_LINK => body.extend_from_slice(b"120000 "),
        other => {
            body.extend_from_slice(format!("{other:o}").as_bytes());
            body.push(b' ');
        }
    }
    body.extend_from_slice(name);
    body.push(0);
    body.extend_from_slice(id);
}

fn finish_tree_frame(body: &[u8], format: ObjectFormat) -> Vec<u8> {
    let header = format!("tree {}\0", body.len());
    format.hash(&[header.as_bytes(), body])
}

fn pop_and_hash_tree(stack: &mut Vec<TreeFrame<'_>>, format: ObjectFormat) -> Option<()> {
    let closed = stack.pop()?;
    let id = finish_tree_frame(&closed.body, format);
    let parent = stack.last_mut()?;
    parent.body.extend_from_slice(b"40000 ");
    parent.body.extend_from_slice(closed.name);
    parent.body.push(0);
    parent.body.extend_from_slice(&id);
    Some(())
}

/// Checks `seg` against prefix-active blobs in the current directory frame.
/// Because entries arrive in strictly increasing raw byte order, any blob `p`
/// that collides with a later directory `s` satisfies `p < m < p/` for every
/// intervening entry `m`, so `p` stays on `prefix_blobs` until `s` arrives.
fn check_and_prune_prefix_blobs<'a>(prefix_blobs: &mut Vec<&'a [u8]>, seg: &'a [u8], is_blob: bool) -> bool {
    while let Some(&top) = prefix_blobs.last() {
        if seg.starts_with(top) {
            if seg == top {
                return false;
            }
            break;
        }
        prefix_blobs.pop();
    }
    if is_blob {
        prefix_blobs.push(seg);
    }
    true
}

/// The root tree id Git would write for these strictly byte-sorted entries.
/// Single-pass O(N) builder: raw Git-index byte order matches Git tree order
/// because directories sort as if their name had a trailing `'/'`.
pub(crate) fn tree_id_of(entries: &[StagedRow<'_>], format: ObjectFormat) -> Option<Vec<u8>> {
    let mut stack: Vec<TreeFrame<'_>> = vec![TreeFrame {
        name: &[],
        body: Vec::new(),
        prefix_blobs: Vec::new(),
    }];
    let mut prev_name: Option<&[u8]> = None;
    for entry in entries {
        let name = entry.name.as_ref();
        if name.is_empty() {
            return None;
        }
        if let Some(prev) = prev_name
            && name <= prev
        {
            return None;
        }
        prev_name = Some(name);

        let (dir_part, leaf) = match name.iter().rposition(|&b| b == b'/') {
            Some(slash) => (Some(&name[..slash]), &name[slash + 1..]),
            None => (None, name),
        };
        if leaf.is_empty() {
            return None;
        }

        let mut common = 0usize;
        let mut pending_dirs = dir_part.into_iter().flat_map(|d| d.split(|&b| b == b'/'));
        let mut next_seg = pending_dirs.next();
        while let Some(seg) = next_seg {
            if seg.is_empty() {
                return None;
            }
            if let Some(frame) = stack.get(common + 1)
                && frame.name == seg
            {
                common += 1;
                next_seg = pending_dirs.next();
            } else {
                break;
            }
        }

        while stack.len() > common + 1 {
            pop_and_hash_tree(&mut stack, format)?;
        }

        while let Some(seg) = next_seg {
            if seg.is_empty() {
                return None;
            }
            let parent = stack.last_mut()?;
            if !check_and_prune_prefix_blobs(&mut parent.prefix_blobs, seg, false) {
                return None;
            }
            stack.push(TreeFrame {
                name: seg,
                body: Vec::new(),
                prefix_blobs: Vec::new(),
            });
            next_seg = pending_dirs.next();
        }

        let current = stack.last_mut()?;
        if !check_and_prune_prefix_blobs(&mut current.prefix_blobs, leaf, true) {
            return None;
        }
        push_blob_entry(&mut current.body, entry.mode, leaf, entry.id);
    }

    while stack.len() > 1 {
        pop_and_hash_tree(&mut stack, format)?;
    }
    let root = stack.pop()?;
    Some(finish_tree_frame(&root.body, format))
}

fn hex_of(bytes: &[u8]) -> String {
    wz_runtime::conductor::sha256::hex(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexStatSidecar {
    git_dir_hash: [u8; 32],
    format: ObjectFormat,
    stamp: InodeStamp,
    tree_oid: [u8; 32],
}

impl IndexStatSidecar {
    fn encode(&self) -> [u8; INDEX_STAT_CACHE_BYTES] {
        let mut out = [0u8; INDEX_STAT_CACHE_BYTES];
        let (format_tag, oid_len) = match self.format {
            ObjectFormat::Sha1 => (1u8, 20usize),
            ObjectFormat::Sha256 => (2u8, 32usize),
        };
        out[..8].copy_from_slice(INDEX_STAT_CACHE_MAGIC);
        out[8] = format_tag;
        out[9] = oid_len as u8;
        // out[10..16] stay zero.
        out[16..48].copy_from_slice(&self.git_dir_hash);
        out[48..56].copy_from_slice(&self.stamp.dev.to_le_bytes());
        out[56..64].copy_from_slice(&self.stamp.ino.to_le_bytes());
        out[64..72].copy_from_slice(&self.stamp.len.to_le_bytes());
        out[72..88].copy_from_slice(&self.stamp.mtime_ns.to_le_bytes());
        out[88..104].copy_from_slice(&self.stamp.ctime_ns.to_le_bytes());
        out[104..104 + oid_len].copy_from_slice(&self.tree_oid[..oid_len]);
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != INDEX_STAT_CACHE_BYTES || &bytes[..8] != INDEX_STAT_CACHE_MAGIC {
            return None;
        }
        let format = match bytes[8] {
            1 => ObjectFormat::Sha1,
            2 => ObjectFormat::Sha256,
            _ => return None,
        };
        let oid_len = format.id_bytes();
        if bytes[9] as usize != oid_len || bytes[10..16].iter().any(|&b| b != 0) {
            return None;
        }
        let git_dir_hash: [u8; 32] = bytes[16..48].try_into().ok()?;
        let mut at = 48usize;
        let dev = read_u64_le(bytes, &mut at)?;
        let ino = read_u64_le(bytes, &mut at)?;
        let len = read_u64_le(bytes, &mut at)?;
        let mtime_ns = read_i128_le(bytes, &mut at)?;
        let ctime_ns = read_i128_le(bytes, &mut at)?;
        let tree_oid: [u8; 32] = bytes[104..136].try_into().ok()?;
        if tree_oid[oid_len..].iter().any(|&b| b != 0) {
            return None;
        }
        Some(Self {
            git_dir_hash,
            format,
            stamp: InodeStamp { dev, ino, len, mtime_ns, ctime_ns },
            tree_oid,
        })
    }
}

fn index_sidecar_path(depot_base: &Path, git_dir: &Path) -> (PathBuf, [u8; 32]) {
    let canonical = std::fs::canonicalize(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
    let mut sha = Sha256::new();
    sha.update(canonical.as_os_str().as_encoded_bytes());
    let hash = sha.finish();
    let hex = wz_runtime::conductor::sha256::hex(&hash);
    let path = depot_base.join(AREA_WZ).join(INDEX_STAT_CACHE_DIR).join(format!("{}.idx", &hex[..32]));
    (path, hash)
}

fn load_index_sidecar(path: &Path) -> Option<IndexStatSidecar> {
    let mut file = open_unfollowed(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != INDEX_STAT_CACHE_BYTES as u64 {
        return None;
    }
    let bytes = read_capped(&mut file, INDEX_STAT_CACHE_BYTES as u64).ok()?;
    IndexStatSidecar::decode(&bytes)
}

fn meta_is_quiesced_2s(meta: &std::fs::Metadata, now: SystemTime) -> bool {
    let since_epoch = |secs: i64, nsec: i64| -> Option<SystemTime> {
        let ns = u32::try_from(nsec).ok()?;
        if secs < 0 || ns >= 1_000_000_000 {
            return None;
        }
        SystemTime::UNIX_EPOCH.checked_add(Duration::new(secs as u64, ns))
    };
    let settled = |t: SystemTime| t.checked_add(INDEX_QUIESCENCE).is_some_and(|ready| ready <= now);
    let Some(mtime) = since_epoch(meta.mtime(), meta.mtime_nsec()) else { return false };
    let Some(ctime) = since_epoch(meta.ctime(), meta.ctime_nsec()) else { return false };
    settled(mtime) && settled(ctime)
}

/// The whole fast path: parse, compare the tree, check every entry, walk the tree.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_index(place: &GitPlace, yard: &Path, expected_tree: &str) -> IndexVerdict {
    check_index_inner(None, place, yard, expected_tree, true, SystemTime::now()).0
}

/// Like [`check_index`], reusing a 2-second-quiesced depot sidecar keyed by canonical
/// `git_dir` and `.git/index` stat identity to skip the trailing SHA-1 checksum pass and
/// `tree_id_of` directory hashing. Always reads index entries (checking flags/safety) and
/// always runs the full live worktree walk and racy-file check.
pub(crate) fn check_index_cached(
    depot_base: &Path,
    place: &GitPlace,
    yard: &Path,
    expected_tree: &str,
    verify_reads: bool,
) -> IndexVerdict {
    check_index_inner(Some(depot_base), place, yard, expected_tree, verify_reads, SystemTime::now()).0
}

fn check_index_inner(
    depot_base: Option<&Path>,
    place: &GitPlace,
    yard: &Path,
    expected_tree: &str,
    verify_reads: bool,
    now: SystemTime,
) -> (IndexVerdict, bool) {
    let index_path = place.git_dir.join("index");
    let Ok(mut file) = open_unfollowed(&index_path) else { return (IndexVerdict::Unknown, false) };
    let Ok(meta) = file.metadata() else { return (IndexVerdict::Unknown, false) };
    if !meta.is_file() {
        return (IndexVerdict::Unknown, false);
    }
    let format = super::gitdir::object_format(place);
    let stamp = InodeStamp::of(&meta);
    let quiesced = meta_is_quiesced_2s(&meta, now);
    let sidecar_target = if !verify_reads {
        depot_base.map(|base| index_sidecar_path(base, &place.git_dir))
    } else {
        None
    };
    let cache_hit = if quiesced
        && let Some((path, git_dir_hash)) = &sidecar_target
        && let Some(cached) = load_index_sidecar(path)
        && cached.git_dir_hash == *git_dir_hash
        && cached.format == format
        && cached.stamp == stamp
    {
        if hex_of(&cached.tree_oid[..format.id_bytes()]) != expected_tree {
            return (IndexVerdict::Unknown, true);
        }
        true
    } else {
        false
    };
    let Ok(bytes) = read_capped(&mut file, INDEX_LIMIT_BYTES) else { return (IndexVerdict::Unknown, cache_hit) };
    let after_same = bytes.len() as u64 == stamp.len
        && file.metadata().ok().is_some_and(|m| m.is_file() && InodeStamp::of(&m) == stamp);
    if cache_hit && !after_same {
        return (IndexVerdict::Unknown, false);
    }
    let entries = match decode_git_index_inner(&bytes, format, !cache_hit) {
        Ok(entries) => entries,
        Err(verdict) => return (verdict, cache_hit),
    };
    if !cache_hit {
        let Some(id) = tree_id_of(&entries, format) else { return (IndexVerdict::Unknown, false) };
        if hex_of(&id) != expected_tree {
            return (IndexVerdict::Unknown, false);
        }
        if quiesced
            && after_same
            && let Some((path, git_dir_hash)) = &sidecar_target
            && id.len() == format.id_bytes()
        {
            let mut tree_oid = [0u8; 32];
            tree_oid[..id.len()].copy_from_slice(&id);
            let sidecar = IndexStatSidecar { git_dir_hash: *git_dir_hash, format, stamp, tree_oid };
            let _ = swap_in_owner_note(path, &sidecar.encode());
        }
    }
    let index_mtime = meta.mtime();
    let failed = AtomicBool::new(false);
    if entries.len() < PARALLEL_FROM_COUNT {
        let mut tracked: HashSet<&[u8]> = HashSet::with_capacity(entries.len());
        for e in &entries {
            tracked.insert(e.name.as_ref());
        }
        if !walk_is_clean(&place.checkout_top, yard, &tracked, &failed) {
            return (IndexVerdict::Unknown, cache_hit);
        }
        let verdict = match check_entries(&place.checkout_top, &entries, index_mtime, format, &failed) {
            Some(hashed) => IndexVerdict::Clean { hashed },
            None => IndexVerdict::Unknown,
        };
        return (verdict, cache_hit);
    }
    let (walk_ok, checked) = std::thread::scope(|scope| {
        let walk_handle = scope.spawn(|| {
            let mut tracked: HashSet<&[u8]> = HashSet::with_capacity(entries.len());
            for e in &entries {
                tracked.insert(e.name.as_ref());
            }
            let ok = walk_is_clean(&place.checkout_top, yard, &tracked, &failed);
            if !ok {
                failed.store(true, Ordering::Relaxed);
            }
            ok
        });
        let checked = check_entries(&place.checkout_top, &entries, index_mtime, format, &failed);
        if checked.is_none() {
            failed.store(true, Ordering::Relaxed);
        }
        let walk_ok = walk_handle.join().unwrap_or(false);
        (walk_ok, checked)
    });
    if !walk_ok {
        return (IndexVerdict::Unknown, cache_hit);
    }
    let verdict = match checked {
        Some(hashed) => IndexVerdict::Clean { hashed },
        None => IndexVerdict::Unknown,
    };
    (verdict, cache_hit)
}

fn worker_thread_count(entry_count: usize, cpus: usize) -> usize {
    let cap = if entry_count < SMALL_PARALLEL_UNTIL_COUNT {
        SMALL_HASH_THREADS_COUNT
    } else {
        HASH_THREADS_COUNT
    };
    cpus.max(1).min(cap)
}

/// Checks every entry against the work tree; `None` on the first mismatch.
fn check_entries(top: &Path, entries: &[StagedRow<'_>], index_mtime: i64, format: ObjectFormat, failed: &AtomicBool) -> Option<usize> {
    let hashed = AtomicUsize::new(0);
    let check = |entry: &StagedRow<'_>| match entry_matches(top, entry, index_mtime, format) {
        Some(true) => {
            hashed.fetch_add(1, Ordering::Relaxed);
        }
        Some(false) => {}
        None => failed.store(true, Ordering::Relaxed),
    };
    if entries.len() < PARALLEL_FROM_COUNT {
        for entry in entries {
            if failed.load(Ordering::Relaxed) {
                return None;
            }
            check(entry);
            if failed.load(Ordering::Relaxed) {
                return None;
            }
        }
    } else {
        let cursor = AtomicUsize::new(0);
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = worker_thread_count(entries.len(), cpus);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    while !failed.load(Ordering::Relaxed) {
                        let start = cursor.fetch_add(HASH_BATCH_COUNT, Ordering::Relaxed);
                        if start >= entries.len() {
                            break;
                        }
                        for entry in &entries[start..(start + HASH_BATCH_COUNT).min(entries.len())] {
                            if failed.load(Ordering::Relaxed) {
                                break;
                            }
                            check(entry);
                        }
                    }
                });
            }
        });
    }
    (!failed.load(Ordering::Relaxed)).then(|| hashed.load(Ordering::Relaxed))
}

/// `Some(hashed?)` when the entry matches, `None` on any mismatch or error.
fn entry_matches(top: &Path, entry: &StagedRow<'_>, index_mtime: i64, format: ObjectFormat) -> Option<bool> {
    let path = top.join(std::ffi::OsStr::from_bytes(entry.name.as_ref()));
    let meta = std::fs::symlink_metadata(&path).ok()?;
    let kind_ok = match entry.mode {
        MODE_LINK => meta.file_type().is_symlink(),
        MODE_EXEC => meta.is_file() && meta.mode() & 0o100 != 0,
        _ => meta.is_file() && meta.mode() & 0o100 == 0,
    };
    if !kind_ok {
        return None;
    }
    let stat_same = meta.ctime() as u32 == entry.ctime_s
        && meta.ctime_nsec() as u32 == entry.ctime_ns
        && meta.mtime() as u32 == entry.mtime_s
        && meta.mtime_nsec() as u32 == entry.mtime_ns
        && meta.ino() as u32 == entry.ino
        && meta.uid() == entry.uid
        && meta.gid() == entry.gid
        && meta.len() as u32 == entry.size
        && meta.mtime() < index_mtime;
    if stat_same {
        return Some(false);
    }
    let content = if entry.mode == MODE_LINK {
        std::fs::read_link(&path).ok()?.as_os_str().as_bytes().to_vec()
    } else {
        let mut file = crate::fsguard::open_unfollowed(&path).ok()?;
        read_capped(&mut file, meta.len()).ok()?
    };
    let header = format!("blob {}\0", content.len());
    (format.hash(&[header.as_bytes(), &content]) == entry.id).then_some(true)
}

/// True when every file and symlink outside the yard is tracked, nothing is
/// non-regular, there is no nested `.git`, and every directory is readable.
fn walk_is_clean(top: &Path, yard: &Path, tracked: &HashSet<&[u8]>, failed: &AtomicBool) -> bool {
    let mut stack: Vec<(std::path::PathBuf, Vec<u8>)> = vec![(top.to_path_buf(), Vec::new())];
    let mut child: Vec<u8> = Vec::new();
    while let Some((dir, rel)) = stack.pop() {
        if failed.load(Ordering::Relaxed) {
            return false;
        }
        let check_yard = yard.starts_with(&dir);
        let Ok(listing) = std::fs::read_dir(&dir) else { return false };
        let base_len = rel.len();
        child.clear();
        child.extend_from_slice(&rel);
        if base_len > 0 {
            child.push(b'/');
        }
        let prefix_len = child.len();
        for entry in listing {
            if failed.load(Ordering::Relaxed) {
                return false;
            }
            let Ok(entry) = entry else { return false };
            let name = entry.file_name();
            let name_bytes = name.as_bytes();
            if base_len == 0 && name_bytes == b".git" {
                continue;
            }
            if name_bytes.eq_ignore_ascii_case(b".git") {
                return false;
            }
            if check_yard && dir.join(&name) == yard {
                continue;
            }
            child.truncate(prefix_len);
            child.extend_from_slice(name_bytes);
            let Ok(kind) = entry.file_type() else { return false };
            if kind.is_dir() {
                stack.push((dir.join(&name), child.clone()));
            } else if kind.is_file() || kind.is_symlink() {
                if !tracked.contains(child.as_slice()) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    pub(crate) struct OwnedEntry {
        pub ctime_s: u32,
        pub ctime_ns: u32,
        pub mtime_s: u32,
        pub mtime_ns: u32,
        pub ino: u32,
        pub mode: u32,
        pub uid: u32,
        pub gid: u32,
        pub size: u32,
        pub id: Vec<u8>,
        pub name: Vec<u8>,
    }

    impl OwnedEntry {
        fn as_row(&self) -> StagedRow<'_> {
            StagedRow {
                ctime_s: self.ctime_s,
                ctime_ns: self.ctime_ns,
                mtime_s: self.mtime_s,
                mtime_ns: self.mtime_ns,
                ino: self.ino,
                mode: self.mode,
                uid: self.uid,
                gid: self.gid,
                size: self.size,
                id: &self.id,
                name: Cow::Borrowed(&self.name),
            }
        }
    }

    fn as_rows(entries: &[OwnedEntry]) -> Vec<StagedRow<'_>> {
        entries.iter().map(OwnedEntry::as_row).collect()
    }

    /// Builds a v2/v3/v4 index for tests from (name, mode, id, stat) tuples.
    pub(crate) fn build_index(version: u32, entries: &[StagedRow<'_>], flags_for: &dyn Fn(usize) -> (u16, Option<u16>), extensions: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = b"DIRC".to_vec();
        out.extend_from_slice(&version.to_be_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        let mut previous: Vec<u8> = Vec::new();
        for (i, e) in entries.iter().enumerate() {
            let start = out.len();
            for v in [e.ctime_s, e.ctime_ns, e.mtime_s, e.mtime_ns, 0, e.ino, e.mode, e.uid, e.gid, e.size] {
                out.extend_from_slice(&v.to_be_bytes());
            }
            out.extend_from_slice(e.id);
            let (extra_flags, ext) = flags_for(i);
            let mut flags = (e.name.len().min(0xfff) as u16) | extra_flags;
            if ext.is_some() {
                flags |= FLAG_EXTENDED;
            }
            out.extend_from_slice(&flags.to_be_bytes());
            if let Some(ext) = ext {
                out.extend_from_slice(&ext.to_be_bytes());
            }
            if version == 4 {
                let common = previous.iter().zip(e.name.iter()).take_while(|(a, b)| a == b).count();
                let strip = previous.len() - common;
                assert!(strip < 128);
                out.push(strip as u8);
                out.extend_from_slice(&e.name[common..]);
                out.push(0);
            } else {
                out.extend_from_slice(&e.name);
                let fixed = out.len() - start;
                let padded = (fixed + 8) & !7;
                out.extend(std::iter::repeat_n(0u8, padded - fixed));
            }
            previous = e.name.to_vec();
        }
        for (sig, body) in extensions {
            out.extend_from_slice(*sig);
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(body);
        }
        let sum = ObjectFormat::Sha1.hash(&[&out]);
        out.extend_from_slice(&sum);
        out
    }

    pub(crate) fn entry(name: &str, mode: u32, content: &[u8]) -> OwnedEntry {
        let header = format!("blob {}\0", content.len());
        OwnedEntry {
            ctime_s: 0,
            ctime_ns: 0,
            mtime_s: 0,
            mtime_ns: 0,
            ino: 0,
            mode,
            uid: 0,
            gid: 0,
            size: content.len() as u32,
            id: ObjectFormat::Sha1.hash(&[header.as_bytes(), content]),
            name: name.as_bytes().to_vec(),
        }
    }

    fn plain(_: usize) -> (u16, Option<u16>) {
        (0, None)
    }

    #[test]
    fn index_parses_v2_v3_v4_and_verifies_checksum() {
        let entries = vec![entry("Cargo.toml", MODE_FILE, b"[package]"), entry("src/lib.rs", MODE_FILE, b"fn x(){}"), entry("src/main.rs", MODE_EXEC, b"fn main(){}")];
        let rows = as_rows(&entries);
        for version in [2, 3, 4] {
            let bytes = build_index(version, &rows, &plain, &[(b"TREE", vec![1, 2, 3])]);
            let parsed = decode_git_index(&bytes, ObjectFormat::Sha1).unwrap();
            assert_eq!(parsed, rows, "v{version}");
            let range = bytes.as_ptr_range();
            for row in &parsed {
                assert!(range.contains(&row.id.as_ptr()), "v{version} id must borrow from input bytes");
                if version == 4 {
                    assert!(matches!(row.name, Cow::Owned(_)), "v4 prefix-compressed name allocates Cow::Owned");
                } else {
                    assert!(matches!(row.name, Cow::Borrowed(_)), "v{version} name must borrow zero-copy");
                    assert!(range.contains(&row.name.as_ptr()), "v{version} name must point into input bytes");
                }
            }
            let mut broken = bytes.clone();
            broken[20] ^= 1;
            assert_eq!(decode_git_index(&broken, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
            let mut zeroed = bytes.clone();
            let n = zeroed.len();
            zeroed[n - 20..].fill(0);
            assert_eq!(decode_git_index(&zeroed, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        }
    }

    #[test]
    fn index_worker_pool_caps_threads_by_entry_count() {
        assert_eq!(worker_thread_count(1024, 16), 4);
        assert_eq!(worker_thread_count(1024, 2), 2);
        assert_eq!(worker_thread_count(4095, 16), 4);
        assert_eq!(worker_thread_count(4096, 16), 16);
        assert_eq!(worker_thread_count(4096, 32), 16);
        assert_eq!(worker_thread_count(4096, 0), 1);
    }

    #[test]
    fn index_flags_never_and_mandatory_extensions_unknown() {
        let entries = vec![entry("a", MODE_FILE, b"a"), entry("b", MODE_FILE, b"b")];
        let rows = as_rows(&entries);
        let assume = build_index(2, &rows, &|i| if i == 1 { (FLAG_ASSUME_VALID, None) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&assume, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let staged = build_index(2, &rows, &|i| if i == 0 { (0x1000, None) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&staged, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let skip = build_index(3, &rows, &|i| if i == 0 { (0, Some(EXT_SKIP_WORKTREE)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&skip, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let ita = build_index(3, &rows, &|i| if i == 0 { (0, Some(EXT_INTENT_TO_ADD)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&ita, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let odd_ext = build_index(3, &rows, &|i| if i == 0 { (0, Some(0x0001)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&odd_ext, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        let split = build_index(2, &rows, &plain, &[(b"link", vec![0; 20])]);
        assert_eq!(decode_git_index(&split, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        let sparse = build_index(2, &rows, &plain, &[(b"sdir", vec![])]);
        assert_eq!(decode_git_index(&sparse, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
    }

    #[test]
    fn index_rejects_unsorted_unsafe_and_gitlinks() {
        let unsorted = vec![entry("b", MODE_FILE, b"b"), entry("a", MODE_FILE, b"a")];
        assert_eq!(decode_git_index(&build_index(2, &as_rows(&unsorted), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        for bad in ["a/../b", "./a", "a//b", ".git/config", "x/.GIT/y"] {
            let e = vec![entry(bad, MODE_FILE, b"x")];
            assert_eq!(decode_git_index(&build_index(2, &as_rows(&e), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown), "{bad}");
        }
        let gitlink = vec![entry("sub", 0o160000, b"")];
        assert_eq!(decode_git_index(&build_index(2, &as_rows(&gitlink), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        // Declared name length that disagrees with the name.
        let one = vec![entry("abc", MODE_FILE, b"x")];
        let mut bytes = build_index(2, &as_rows(&one), &plain, &[]);
        let flags_at = 12 + 40 + 20;
        bytes[flags_at + 1] = 2;
        let body_end = bytes.len() - 20;
        let sum = ObjectFormat::Sha1.hash(&[&bytes[..body_end]]);
        bytes[body_end..].copy_from_slice(&sum);
        assert_eq!(decode_git_index(&bytes, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
    }

    fn entry_fmt(name: &str, mode: u32, content: &[u8], format: ObjectFormat) -> OwnedEntry {
        let header = format!("blob {}\0", content.len());
        OwnedEntry {
            ctime_s: 0,
            ctime_ns: 0,
            mtime_s: 0,
            mtime_ns: 0,
            ino: 0,
            mode,
            uid: 0,
            gid: 0,
            size: content.len() as u32,
            id: format.hash(&[header.as_bytes(), content]),
            name: name.as_bytes().to_vec(),
        }
    }

    /// Reference recursive tree-id builder using Git's trailing-`'/'` sort rule.
    fn reference_tree_id_of(entries: &[StagedRow<'_>], format: ObjectFormat) -> Option<Vec<u8>> {
        enum RefNode {
            Blob { mode: u32, id: Vec<u8> },
            Tree(Vec<(Vec<u8>, RefNode)>),
        }
        fn hash_ref(children: &mut [(Vec<u8>, RefNode)], format: ObjectFormat) -> Vec<u8> {
            children.sort_by_key(|(name, node)| {
                let mut k = name.clone();
                if matches!(node, RefNode::Tree(_)) {
                    k.push(b'/');
                }
                k
            });
            let mut body = Vec::new();
            for (name, node) in children.iter_mut() {
                let (mode, id) = match node {
                    RefNode::Blob { mode, id } => (format!("{mode:o}"), id.clone()),
                    RefNode::Tree(grand) => ("40000".to_string(), hash_ref(grand, format)),
                };
                body.extend_from_slice(mode.as_bytes());
                body.push(b' ');
                body.extend_from_slice(name);
                body.push(0);
                body.extend_from_slice(&id);
            }
            let header = format!("tree {}\0", body.len());
            format.hash(&[header.as_bytes(), &body])
        }
        let mut root: Vec<(Vec<u8>, RefNode)> = Vec::new();
        for e in entries {
            let parts: Vec<&[u8]> = e.name.split(|b| *b == b'/').collect();
            let mut level = &mut root;
            for (i, part) in parts.iter().enumerate() {
                let last = i + 1 == parts.len();
                let pos = level.iter().position(|(n, _)| n.as_slice() == *part);
                if last {
                    if pos.is_some() {
                        return None;
                    }
                    level.push((part.to_vec(), RefNode::Blob { mode: e.mode, id: e.id.to_vec() }));
                } else {
                    let idx = match pos {
                        Some(idx) => idx,
                        None => {
                            level.push((part.to_vec(), RefNode::Tree(Vec::new())));
                            level.len() - 1
                        }
                    };
                    level = match &mut level[idx].1 {
                        RefNode::Tree(children) => children,
                        RefNode::Blob { .. } => return None,
                    };
                }
            }
        }
        Some(hash_ref(&mut root, format))
    }

    #[test]
    fn index_tree_id_matches_git_for_known_trees() {
        // A one-file tree, checked against `git write-tree`.
        let one = vec![entry("a", MODE_FILE, b"hello\n")];
        assert_eq!(hex_of(&tree_id_of(&as_rows(&one), ObjectFormat::Sha1).unwrap()), "0976950c1fdbcb52435a433913017bf044b3a58f");
        // An empty index is the empty tree.
        assert_eq!(hex_of(&tree_id_of(&[], ObjectFormat::Sha1).unwrap()), "4b825dc642cb6eb9a060e54bf8d69288fbee4904");
        let clash = vec![entry("a", MODE_FILE, b"x"), entry("a/b", MODE_FILE, b"y")];
        assert!(tree_id_of(&as_rows(&clash), ObjectFormat::Sha1).is_none());
    }

    #[test]
    fn index_tree_id_single_pass_matches_reference_across_edge_cases() {
        for format in [ObjectFormat::Sha1, ObjectFormat::Sha256] {
            let cases: Vec<Vec<OwnedEntry>> = vec![
                // Empty tree.
                vec![],
                // Flat tree with mixed modes (file, exec, symlink).
                vec![
                    entry_fmt("alpha", MODE_FILE, b"1", format),
                    entry_fmt("beta", MODE_EXEC, b"2", format),
                    entry_fmt("gamma", MODE_LINK, b"alpha", format),
                ],
                // Prefix collisions around '/' (47): '-' (45) < '.' (46) < '/' (47) < '0' (48) < '_' (95).
                vec![
                    entry_fmt("a-b", MODE_FILE, b"dash", format),
                    entry_fmt("a.b", MODE_FILE, b"dot", format),
                    entry_fmt("a/x", MODE_FILE, b"inside", format),
                    entry_fmt("a/y", MODE_EXEC, b"exec", format),
                    entry_fmt("a0", MODE_FILE, b"digit", format),
                    entry_fmt("a_b", MODE_FILE, b"under", format),
                ],
                // Nested & deeply nested directory-vs-directory and blob-vs-directory prefix collisions.
                vec![
                    entry_fmt("a-b/file", MODE_FILE, b"d1", format),
                    entry_fmt("a.b/file", MODE_FILE, b"d2", format),
                    entry_fmt("a/b-c/deep/1", MODE_FILE, b"d3", format),
                    entry_fmt("a/b-file", MODE_FILE, b"f1", format),
                    entry_fmt("a/b.c/1", MODE_FILE, b"d4", format),
                    entry_fmt("a/b/c/d/e/f.rs", MODE_FILE, b"deep", format),
                    entry_fmt("a/b/c/d/e/g.rs", MODE_LINK, b"f.rs", format),
                    entry_fmt("a/b0/1", MODE_FILE, b"d5", format),
                    entry_fmt("a/b_c/1", MODE_FILE, b"d6", format),
                    entry_fmt("a/b_file", MODE_FILE, b"f2", format),
                    entry_fmt("a0/file", MODE_FILE, b"d7", format),
                    entry_fmt("a_b/file", MODE_FILE, b"d8", format),
                ],
                // Sibling files sharing prefixes without directory clashes.
                vec![
                    entry_fmt("a", MODE_FILE, b"a", format),
                    entry_fmt("a-!", MODE_FILE, b"bang", format),
                    entry_fmt("a-/x", MODE_FILE, b"dir-dash", format),
                    entry_fmt("a-b", MODE_FILE, b"ab", format),
                ],
            ];
            for (idx, entries) in cases.iter().enumerate() {
                let mut sorted = entries.clone();
                sorted.sort_by(|a, b| a.name.cmp(&b.name));
                let rows = as_rows(&sorted);
                assert_eq!(
                    tree_id_of(&rows, format),
                    reference_tree_id_of(&rows, format),
                    "case {idx} format {format:?}"
                );
            }

            // Blob/dir clash separated by intervening '-' / '.' entries must still return None.
            let separated_clash = vec![
                entry_fmt("a", MODE_FILE, b"blob", format),
                entry_fmt("a-!", MODE_FILE, b"intervening1", format),
                entry_fmt("a-b", MODE_FILE, b"intervening2", format),
                entry_fmt("a.c", MODE_FILE, b"intervening3", format),
                entry_fmt("a/x", MODE_FILE, b"dir", format),
            ];
            assert!(tree_id_of(&as_rows(&separated_clash), format).is_none(), "separated root clash");

            let nested_clash = vec![
                entry_fmt("p/a", MODE_FILE, b"blob", format),
                entry_fmt("p/a-", MODE_FILE, b"blob2", format),
                entry_fmt("p/a-!", MODE_FILE, b"blob3", format),
                entry_fmt("p/a-/x", MODE_FILE, b"dir", format),
            ];
            assert!(tree_id_of(&as_rows(&nested_clash), format).is_none(), "nested separated clash");

            // Unsorted input is rejected.
            let unsorted = vec![
                entry_fmt("b", MODE_FILE, b"b", format),
                entry_fmt("a", MODE_FILE, b"a", format),
            ];
            assert!(tree_id_of(&as_rows(&unsorted), format).is_none(), "unsorted input must fail closed");
        }
    }

    #[test]
    fn index_fast_path_on_a_real_checkout_follows_the_racy_rule() {
        use std::time::{Duration, SystemTime};
        let top = crate::testkit::scratch_dir("index-real");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::fs::write(top.join("run.sh"), b"#!/bin/sh\n").unwrap();
        crate::fsguard::chmod_path(&top.join("run.sh"), 0o755).unwrap();
        std::os::unix::fs::symlink("src/lib.rs", top.join("link")).unwrap();
        let past = SystemTime::now() - Duration::from_secs(3600);
        for f in ["src/lib.rs", "run.sh"] {
            crate::fsguard::set_mtime_unfollowed(&top.join(f), past).unwrap();
        }
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "one"]);
        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");
        std::fs::create_dir_all(yard.join("debug")).unwrap();
        std::fs::write(yard.join("debug/junk"), b"x").unwrap();
        // Old files, fresh index: stat-trusted except the symlink (its mtime is recent).
        let IndexVerdict::Clean { hashed } = check_index(&place, &yard, &tree) else { panic!("not clean") };
        assert!(hashed <= 1, "hashed {hashed}");
        // Index older than the files: every entry is racy and hashed.
        crate::fsguard::set_mtime_unfollowed(&place.git_dir.join("index"), past - Duration::from_secs(60)).unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Clean { hashed: 3 });
        assert_eq!(check_index(&place, &yard, &"0".repeat(40)), IndexVerdict::Unknown);
        // Same size, different content: unknown.
        std::fs::write(top.join("src/lib.rs"), b"pub fn y() {}\n").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        assert!(matches!(check_index(&place, &yard, &tree), IndexVerdict::Clean { .. }));
        // An untracked file outside the target directory: unknown.
        std::fs::write(top.join("new.txt"), b"n").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
        std::fs::remove_file(top.join("new.txt")).unwrap();
        // A lost executable bit: unknown.
        crate::fsguard::chmod_path(&top.join("run.sh"), 0o644).unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
    }

    #[test]
    fn index_stat_sidecar_caches_quiesced_index_and_invalidates_on_stat_or_worktree_change() {
        let top = crate::testkit::scratch_dir("index-sidecar");
        let depot_base = crate::testkit::scratch_dir("index-sidecar-depot");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        let past = SystemTime::now() - Duration::from_secs(60);
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "one"]);
        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");
        let index_path = place.git_dir.join("index");
        let (sidecar_path, _) = index_sidecar_path(&depot_base, &place.git_dir);

        // Fresh index (< 2s quiescence): never writes or hits sidecar.
        let now = SystemTime::now();
        let (v0, hit0) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, now);
        assert!(matches!(v0, IndexVerdict::Clean { .. }));
        assert!(!hit0);
        assert!(!sidecar_path.exists());

        // Quiesced (>= 2s): first call populates sidecar, second hits it without rehashing.
        let later = now + Duration::from_secs(10);
        let (v1, hit1) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(v1, IndexVerdict::Clean { .. }));
        assert!(!hit1);
        assert!(sidecar_path.is_file());

        let (v2, hit2) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(v2, IndexVerdict::Clean { .. }));
        assert!(hit2);

        // `verify_reads == true` bypasses the sidecar.
        let (v_ver, hit_ver) = check_index_inner(Some(&depot_base), &place, &yard, &tree, true, later);
        assert!(matches!(v_ver, IndexVerdict::Clean { .. }));
        assert!(!hit_ver);

        // Different expected tree fails closed immediately even on cache hit.
        let (v_bad_tree, hit_bad_tree) = check_index_inner(Some(&depot_base), &place, &yard, &"0".repeat(40), false, later);
        assert_eq!(v_bad_tree, IndexVerdict::Unknown);
        assert!(hit_bad_tree);

        // Same-size worktree modification is STILL caught even when the index sidecar hits!
        std::fs::write(top.join("src/lib.rs"), b"pub fn y() {}\n").unwrap();
        let (v_dirty, hit_dirty) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(v_dirty, IndexVerdict::Unknown);
        assert!(hit_dirty);
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();

        // Untracked file is STILL caught even when the index sidecar hits!
        std::fs::write(top.join("untracked.txt"), b"u").unwrap();
        let (v_untracked, hit_untracked) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(v_untracked, IndexVerdict::Unknown);
        assert!(hit_untracked);
        std::fs::remove_file(top.join("untracked.txt")).unwrap();

        // Changing `.git/index` mtime/ctime invalidates the sidecar.
        crate::fsguard::set_mtime_unfollowed(&index_path, past).unwrap();
        let (v_after_touch, hit_after_touch) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(v_after_touch, IndexVerdict::Clean { .. }));
        assert!(!hit_after_touch);

        // `decode_git_index_inner` with `verify_checksum = false` still enforces safety flags.
        let entries = vec![entry("a", MODE_FILE, b"a")];
        let assume = build_index(2, &as_rows(&entries), &|_| (FLAG_ASSUME_VALID, None), &[]);
        assert_eq!(decode_git_index_inner(&assume, ObjectFormat::Sha1, false), Err(IndexVerdict::Never));
        let bad_path = vec![entry("../escape", MODE_FILE, b"a")];
        assert_eq!(decode_git_index_inner(&build_index(2, &as_rows(&bad_path), &plain, &[]), ObjectFormat::Sha1, false), Err(IndexVerdict::Unknown));
    }
}
