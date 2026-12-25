//! Git index v2/v3/v4 fast cleanliness check (§11.8.3, Unix only). Answers *clean*,
//! *unknown* (run `git status`) or *never* (do not restore).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::sha256::Sha256;

use super::gitdir::{GitPlace, ObjectFormat};
use super::{read_i128_le, read_u32_le, read_u64_le};
use crate::fsguard::{open_regular_unfollowed, read_capped, swap_in_owner_note, InodeStamp};
use crate::layout::AREA_WZ;

const INDEX_SIGNATURE: &[u8; 4] = b"DIRC";
const INDEX_LIMIT_BYTES: u64 = 1 << 30;
const MODE_FILE: u32 = 0o100644;
const MODE_EXEC: u32 = 0o100755;
const MODE_LINK: u32 = 0o120000;
const MODE_GITLINK: u32 = 0o160000;
const GITIGNORE_LIMIT_BYTES: u64 = 64 << 10;
const FLAG_ASSUME_VALID: u16 = 1 << 15;
const FLAG_EXTENDED: u16 = 1 << 14;
const EXT_SKIP_WORKTREE: u16 = 1 << 14;
const EXT_INTENT_TO_ADD: u16 = 1 << 13;
const PARALLEL_FROM_COUNT: usize = 384;
const OVERLAP_WALK_FROM_COUNT: usize = 200;
const SYMLINK_DIR_MAX_ENTRIES: usize = 64;
const SYMLINK_DIR_MAX_DEPTH: usize = 8;
const SMALL_PARALLEL_UNTIL_COUNT: usize = 4096;
const SMALL_HASH_THREADS_COUNT: usize = 4;
const HASH_THREADS_COUNT: usize = 16;
const HASH_BATCH_COUNT: usize = 32;
const INDEX_STAT_CACHE_DIR: &str = "git-index-stat";
const INDEX_STAT_CACHE_MAGIC: &[u8; 8] = b"WZIS\x02\0\0\0";
const INDEX_STAT_CACHE_BYTES: usize = 136;
const INDEX_BLOB_CACHE_MAGIC: &[u8; 8] = b"WZIB\x01\0\0\0";
const INDEX_BLOB_CACHE_LIMIT_BYTES: u64 = 32 << 20;
const INDEX_BLOB_CACHE_MAX_ENTRIES: usize = 100_000;
const INDEX_QUIESCENCE: Duration = Duration::from_secs(2);

/// The answer of the fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexVerdict {
    Clean { hashed: usize },
    Unknown,
    Never,
}

/// Verdict plus the maximum tracked entry `mtime` (ns since Unix epoch) observed
/// during the live `symlink_metadata` sweep (zero extra syscalls).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndexCheckOutcome {
    pub verdict: IndexVerdict,
    pub max_tracked_mtime_ns: Option<i128>,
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
        if !matches!(mode, MODE_FILE | MODE_EXEC | MODE_LINK | MODE_GITLINK) || !path_is_safe(&name) {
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
        MODE_GITLINK => body.extend_from_slice(b"160000 "),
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

fn index_sidecar_paths_from_canonical(depot_base: &Path, canonical: &Path) -> (PathBuf, PathBuf, [u8; 32]) {
    let mut sha = Sha256::new();
    sha.update(canonical.as_os_str().as_encoded_bytes());
    let hash = sha.finish();
    let hex = wz_runtime::conductor::sha256::hex(&hash);
    let dir = depot_base.join(AREA_WZ).join(INDEX_STAT_CACHE_DIR);
    let stem = &hex[..32];
    (dir.join(format!("{stem}.idx")), dir.join(format!("{stem}.blobs")), hash)
}

fn index_sidecar_paths_for_place(
    depot_base: &Path,
    place: &GitPlace,
    checkout_top_canonical: bool,
) -> (PathBuf, PathBuf, [u8; 32]) {
    let canonical = if checkout_top_canonical
        && place.git_dir.as_os_str() == place.checkout_top.join(".git").as_os_str()
        && std::fs::symlink_metadata(&place.git_dir)
            .is_ok_and(|meta| meta.is_dir() && !meta.file_type().is_symlink())
    {
        Cow::Borrowed(place.git_dir.as_path())
    } else {
        Cow::Owned(std::fs::canonicalize(&place.git_dir).unwrap_or_else(|_| place.git_dir.clone()))
    };
    index_sidecar_paths_from_canonical(depot_base, &canonical)
}

#[cfg(test)]
fn index_sidecar_paths(depot_base: &Path, git_dir: &Path) -> (PathBuf, PathBuf, [u8; 32]) {
    let canonical = std::fs::canonicalize(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
    index_sidecar_paths_from_canonical(depot_base, &canonical)
}

#[cfg(test)]
fn index_sidecar_path(depot_base: &Path, git_dir: &Path) -> (PathBuf, [u8; 32]) {
    let (idx_path, _, hash) = index_sidecar_paths(depot_base, git_dir);
    (idx_path, hash)
}

fn load_index_sidecar(path: &Path) -> Option<IndexStatSidecar> {
    let (mut file, meta) = open_regular_unfollowed(path).ok()?;
    if meta.len() != INDEX_STAT_CACHE_BYTES as u64 {
        return None;
    }
    let bytes = read_capped(&mut file, INDEX_STAT_CACHE_BYTES as u64).ok()?;
    IndexStatSidecar::decode(&bytes)
}

/// Depot-local binary sidecar mapping `repo_rel_path` -> `(blob_oid, mode, InodeStamp)`
/// for 2-second-quiesced non-symlink regular files verified against the Git index.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BlobCacheEntry {
    oid: [u8; 32],
    oid_len: u8,
    mode: u32,
    stamp: InodeStamp,
}

impl BlobCacheEntry {
    fn from_row(entry: &StagedRow<'_>, stamp: InodeStamp) -> Option<Self> {
        if matches!(entry.mode, MODE_LINK | MODE_GITLINK) || entry.id.len() > 32 {
            return None;
        }
        let mut oid = [0u8; 32];
        oid[..entry.id.len()].copy_from_slice(entry.id);
        Some(Self { oid, oid_len: entry.id.len() as u8, mode: entry.mode, stamp })
    }

    fn matches(&self, entry: &StagedRow<'_>, stamp: InodeStamp) -> bool {
        self.mode == entry.mode
            && self.oid_len as usize == entry.id.len()
            && &self.oid[..entry.id.len()] == entry.id
            && self.stamp == stamp
    }
}

struct IndexBlobCache {
    git_dir_hash: [u8; 32],
    format: ObjectFormat,
    entries: HashMap<Vec<u8>, BlobCacheEntry>,
}

impl IndexBlobCache {
    fn empty(git_dir_hash: [u8; 32], format: ObjectFormat) -> Self {
        Self { git_dir_hash, format, entries: HashMap::new() }
    }

    fn decode(bytes: &[u8], expected_hash: &[u8; 32], expected_format: ObjectFormat) -> Option<Self> {
        if bytes.len() < 48 || &bytes[..8] != INDEX_BLOB_CACHE_MAGIC {
            return None;
        }
        let format = match bytes[8] {
            1 => ObjectFormat::Sha1,
            2 => ObjectFormat::Sha256,
            _ => return None,
        };
        let oid_len = format.id_bytes();
        if format != expected_format || bytes[9] as usize != oid_len || bytes[10] != 0 || bytes[11] != 0 {
            return None;
        }
        let git_dir_hash: [u8; 32] = bytes[12..44].try_into().ok()?;
        if &git_dir_hash != expected_hash {
            return None;
        }
        let mut at = 44usize;
        let count = read_u32_le(bytes, &mut at)? as usize;
        if count > INDEX_BLOB_CACHE_MAX_ENTRIES {
            return None;
        }
        let row_min = 4 + 1 + oid_len + 4 + 8 + 8 + 8 + 16 + 16;
        let cap = count.min(bytes.len().saturating_sub(at) / row_min);
        let mut entries = HashMap::with_capacity(cap);
        for _ in 0..count {
            let path_len = read_u32_le(bytes, &mut at)? as usize;
            let path_end = at.checked_add(path_len)?;
            let rel_path = bytes.get(at..path_end)?;
            if !path_is_safe(rel_path) {
                return None;
            }
            at = path_end;
            let oid_end = at.checked_add(oid_len)?;
            let oid_slice = bytes.get(at..oid_end)?;
            at = oid_end;
            let mut oid = [0u8; 32];
            oid[..oid_len].copy_from_slice(oid_slice);
            let mode = read_u32_le(bytes, &mut at)?;
            if !matches!(mode, MODE_FILE | MODE_EXEC) {
                return None;
            }
            let dev = read_u64_le(bytes, &mut at)?;
            let ino = read_u64_le(bytes, &mut at)?;
            let len = read_u64_le(bytes, &mut at)?;
            let mtime_ns = read_i128_le(bytes, &mut at)?;
            let ctime_ns = read_i128_le(bytes, &mut at)?;
            entries.insert(
                rel_path.to_vec(),
                BlobCacheEntry { oid, oid_len: oid_len as u8, mode, stamp: InodeStamp { dev, ino, len, mtime_ns, ctime_ns } },
            );
        }
        (at == bytes.len()).then_some(Self { git_dir_hash, format, entries })
    }

    fn encode(&self) -> Vec<u8> {
        self.encode_capped(INDEX_BLOB_CACHE_LIMIT_BYTES as usize)
    }

    fn encode_capped(&self, max_bytes: usize) -> Vec<u8> {
        let oid_len = self.format.id_bytes();
        let format_tag = match self.format {
            ObjectFormat::Sha1 => 1u8,
            ObjectFormat::Sha256 => 2u8,
        };
        let mut rows: Vec<(&Vec<u8>, &BlobCacheEntry)> = self
            .entries
            .iter()
            .filter(|(p, e)| path_is_safe(p) && matches!(e.mode, MODE_FILE | MODE_EXEC) && e.oid_len as usize == oid_len)
            .collect();
        if rows.len() > INDEX_BLOB_CACHE_MAX_ENTRIES {
            rows.sort_by_key(|(_, e)| std::cmp::Reverse(e.stamp.ctime_ns));
            rows.truncate(INDEX_BLOB_CACHE_MAX_ENTRIES);
        }
        let header_bytes = 48usize;
        let fixed_row_bytes = 4 + oid_len + 4 + 8 + 8 + 8 + 16 + 16;
        let min_row_bytes = fixed_row_bytes + 1;
        let est = header_bytes.saturating_add(rows.len().saturating_mul(oid_len + 96));
        let mut out = Vec::with_capacity(est.min(max_bytes.max(header_bytes)));
        out.extend_from_slice(INDEX_BLOB_CACHE_MAGIC);
        out.push(format_tag);
        out.push(oid_len as u8);
        out.extend_from_slice(&[0u8; 2]);
        out.extend_from_slice(&self.git_dir_hash);
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut written = 0u32;
        for (path, entry) in rows {
            if out.len().saturating_add(min_row_bytes) > max_bytes {
                break;
            }
            let Ok(path_len) = u32::try_from(path.len()) else { continue };
            let Some(row_bytes) = fixed_row_bytes.checked_add(path.len()) else { continue };
            if out.len().saturating_add(row_bytes) > max_bytes {
                continue;
            }
            out.extend_from_slice(&path_len.to_le_bytes());
            out.extend_from_slice(path);
            out.extend_from_slice(&entry.oid[..oid_len]);
            out.extend_from_slice(&entry.mode.to_le_bytes());
            out.extend_from_slice(&entry.stamp.dev.to_le_bytes());
            out.extend_from_slice(&entry.stamp.ino.to_le_bytes());
            out.extend_from_slice(&entry.stamp.len.to_le_bytes());
            out.extend_from_slice(&entry.stamp.mtime_ns.to_le_bytes());
            out.extend_from_slice(&entry.stamp.ctime_ns.to_le_bytes());
            written += 1;
        }
        out[44..48].copy_from_slice(&written.to_le_bytes());
        out
    }
}

fn load_index_blob_sidecar(path: &Path, expected_hash: &[u8; 32], expected_format: ObjectFormat) -> Option<IndexBlobCache> {
    let (mut file, meta) = open_regular_unfollowed(path).ok()?;
    if meta.len() > INDEX_BLOB_CACHE_LIMIT_BYTES {
        return None;
    }
    let bytes = read_capped(&mut file, INDEX_BLOB_CACHE_LIMIT_BYTES).ok()?;
    IndexBlobCache::decode(&bytes, expected_hash, expected_format)
}

fn save_merged_blob_cache(
    path: &Path,
    git_dir_hash: [u8; 32],
    format: ObjectFormat,
    prev: Option<IndexBlobCache>,
    seeds: Vec<(Vec<u8>, BlobCacheEntry)>,
    current_entries: &[StagedRow<'_>],
) {
    if seeds.is_empty() {
        return;
    }
    let mut cache = prev.unwrap_or_else(|| IndexBlobCache::empty(git_dir_hash, format));
    let mut dirty = false;
    for (rel, entry) in seeds {
        if cache.entries.get(&rel) != Some(&entry) {
            cache.entries.insert(rel, entry);
            dirty = true;
        }
    }
    if cache.entries.len() > current_entries.len().saturating_add(256) {
        let live: HashSet<&[u8]> = current_entries.iter().map(|e| e.name.as_ref()).collect();
        let before = cache.entries.len();
        cache.entries.retain(|k, _| live.contains(k.as_slice()));
        dirty |= cache.entries.len() != before;
    }
    if dirty {
        let _ = swap_in_owner_note(path, &cache.encode());
    }
}

fn meta_is_quiesced_2s(meta: &std::fs::Metadata, now: SystemTime) -> bool {
    let since_epoch = |secs: i64, nsec: i64| -> Option<(SystemTime, u32)> {
        let ns = u32::try_from(nsec).ok()?;
        if secs < 0 || ns >= 1_000_000_000 {
            return None;
        }
        Some((SystemTime::UNIX_EPOCH.checked_add(Duration::new(secs as u64, ns))?, ns))
    };
    let settled = |(t, ns): (SystemTime, u32)| {
        let guard = if cfg!(target_os = "macos") && ns != 0 {
            crate::fsguard::fine_guard()
        } else {
            INDEX_QUIESCENCE
        };
        t.checked_add(guard).is_some_and(|ready| ready < now)
    };
    let Some(mtime) = since_epoch(meta.mtime(), meta.mtime_nsec()) else { return false };
    let Some(ctime) = since_epoch(meta.ctime(), meta.ctime_nsec()) else { return false };
    settled(mtime) && settled(ctime)
}

fn meta_mtime_ns(meta: &std::fs::Metadata) -> i128 {
    i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec())
}

fn read_capped_into(file: &mut std::fs::File, cap: u64, buf: &mut Vec<u8>) -> std::io::Result<()> {
    buf.clear();
    file.take(cap.saturating_add(1)).read_to_end(buf)?;
    if buf.len() as u64 > cap {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "larger than allowed"));
    }
    Ok(())
}

fn blob_hash_header(len: usize, buf: &mut [u8; 32]) -> &[u8] {
    use std::io::Write;
    let mut cur = std::io::Cursor::new(&mut buf[..]);
    let _ = write!(cur, "blob {len}\0");
    let n = cur.position() as usize;
    &buf[..n]
}

/// The whole fast path: parse, compare the tree, check every entry, walk the tree.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_index(place: &GitPlace, yard: &Path, expected_tree: &str) -> IndexVerdict {
    check_index_inner(None, place, yard, expected_tree, true, SystemTime::now()).0.verdict
}

/// Like [`check_index`], reusing 2-second-quiesced depot sidecars keyed by canonical
/// `git_dir` (`.idx` caches `object_format` + `.git/index` checksum/tree id; `.blobs`
/// caches verified non-symlink regular file `(rel_path, blob_oid, mode) -> InodeStamp`).
/// Always reads index entries (checking flags/safety), always runs live `symlink_metadata`
/// on every tracked entry, and always runs the full live worktree walk.
/// Callers must pass a canonical `place.checkout_top`.
pub(crate) fn check_index_cached(
    depot_base: &Path,
    place: &GitPlace,
    yard: &Path,
    expected_tree: &str,
    verify_reads: bool,
) -> IndexCheckOutcome {
    check_index_inner(Some(depot_base), place, yard, expected_tree, verify_reads, SystemTime::now()).0
}

fn check_index_inner(
    depot_base: Option<&Path>,
    place: &GitPlace,
    yard: &Path,
    expected_tree: &str,
    verify_reads: bool,
    now: SystemTime,
) -> (IndexCheckOutcome, bool, usize) {
    let unknown = |hit: bool, blob_hits: usize| {
        (IndexCheckOutcome { verdict: IndexVerdict::Unknown, max_tracked_mtime_ns: None }, hit, blob_hits)
    };
    let index_path = place.git_dir.join("index");
    let Ok((mut file, meta)) = open_regular_unfollowed(&index_path) else { return unknown(false, 0) };
    let stamp = InodeStamp::of(&meta);
    let quiesced = meta_is_quiesced_2s(&meta, now);
    let sidecar_target = if !verify_reads {
        depot_base.map(|base| index_sidecar_paths_for_place(base, place, true))
    } else {
        None
    };
    let cached_idx = if quiesced
        && let Some((idx_path, _, git_dir_hash)) = &sidecar_target
        && let Some(cached) = load_index_sidecar(idx_path)
        && cached.git_dir_hash == *git_dir_hash
        && cached.stamp == stamp
    {
        Some(cached)
    } else {
        None
    };
    let (format, cache_hit) = match cached_idx {
        Some(cached) => {
            if hex_of(&cached.tree_oid[..cached.format.id_bytes()]) != expected_tree {
                return unknown(true, 0);
            }
            (cached.format, true)
        }
        None => (super::gitdir::object_format(place), false),
    };
    let Ok(bytes) = read_capped(&mut file, INDEX_LIMIT_BYTES) else { return unknown(cache_hit, 0) };
    let after_same = bytes.len() as u64 == stamp.len
        && file.metadata().ok().is_some_and(|m| m.is_file() && InodeStamp::of(&m) == stamp);
    if cache_hit && !after_same {
        return unknown(false, 0);
    }
    let entries = match decode_git_index_inner(&bytes, format, !cache_hit) {
        Ok(entries) => entries,
        Err(verdict) => return (IndexCheckOutcome { verdict, max_tracked_mtime_ns: None }, cache_hit, 0),
    };
    if !cache_hit {
        let Some(id) = tree_id_of(&entries, format) else { return unknown(false, 0) };
        if hex_of(&id) != expected_tree {
            return unknown(false, 0);
        }
        if quiesced
            && after_same
            && let Some((idx_path, _, git_dir_hash)) = &sidecar_target
            && id.len() == format.id_bytes()
        {
            let mut tree_oid = [0u8; 32];
            tree_oid[..id.len()].copy_from_slice(&id);
            let sidecar = IndexStatSidecar { git_dir_hash: *git_dir_hash, format, stamp, tree_oid };
            let _ = swap_in_owner_note(idx_path, &sidecar.encode());
        }
    }
    let ctx = BlobCheckCtx {
        top: &place.checkout_top,
        index_mtime: meta.mtime(),
        format,
        verify_reads,
        now,
        blobs_source: sidecar_target
            .as_ref()
            .map(|(_, blobs_path, git_dir_hash)| (blobs_path.as_path(), git_dir_hash)),
        prev_blobs: OnceLock::new(),
        failed: AtomicBool::new(false),
    };
    let (walk_ok, check_res) = if entries.len() < OVERLAP_WALK_FROM_COUNT {
        let (tracked, gitlinks) = build_tracked_sets(&entries);
        if !walk_is_clean(&place.checkout_top, &place.git_dir, &place.common_dir, yard, &tracked, &gitlinks, &ctx.failed) {
            return unknown(cache_hit, 0);
        }
        (true, check_entries(&ctx, &entries))
    } else {
        std::thread::scope(|scope| {
            let walk_handle = scope.spawn(|| {
                let (tracked, gitlinks) = build_tracked_sets(&entries);
                let ok = walk_is_clean(&place.checkout_top, &place.git_dir, &place.common_dir, yard, &tracked, &gitlinks, &ctx.failed);
                if !ok {
                    ctx.failed.store(true, Ordering::Relaxed);
                }
                ok
            });
            let res = check_entries(&ctx, &entries);
            if res.is_none() {
                ctx.failed.store(true, Ordering::Relaxed);
            }
            let walk_ok = walk_handle.join().unwrap_or(false);
            (walk_ok, res)
        })
    };
    if !walk_ok {
        return unknown(cache_hit, 0);
    }
    let Some(checked) = check_res else {
        return unknown(cache_hit, 0);
    };
    let BlobCheckCtx { prev_blobs, .. } = ctx;
    let loaded_prev_blobs = prev_blobs.into_inner();
    if !checked.new_seeds.is_empty()
        && let Some((_, blobs_path, git_dir_hash)) = sidecar_target
    {
        let prev_blobs = loaded_prev_blobs
            .unwrap_or_else(|| load_index_blob_sidecar(&blobs_path, &git_dir_hash, format));
        save_merged_blob_cache(&blobs_path, git_dir_hash, format, prev_blobs, checked.new_seeds, &entries);
    }
    (
        IndexCheckOutcome {
            verdict: IndexVerdict::Clean { hashed: checked.hashed },
            max_tracked_mtime_ns: checked.max_mtime_ns,
        },
        cache_hit,
        checked.blob_hits,
    )
}

/// Pre-populates `<hash>.idx` and `<hash>.blobs` during `record_cast` (after
/// `verify_clean_head_tree` succeeded) so even the first replay after a cold build
/// hits the stat cache without re-hashing unchanged 2-second-quiesced regular files.
/// Callers must pass a canonical `place.checkout_top`.
pub(crate) fn prepopulate_blob_cache(depot_base: &Path, place: &GitPlace, now: SystemTime) {
    let index_path = place.git_dir.join("index");
    let Ok((mut file, meta)) = open_regular_unfollowed(&index_path) else { return };
    let stamp = InodeStamp::of(&meta);
    let format = super::gitdir::object_format(place);
    let Ok(bytes) = read_capped(&mut file, INDEX_LIMIT_BYTES) else { return };
    let after_same = bytes.len() as u64 == stamp.len
        && file.metadata().ok().is_some_and(|m| m.is_file() && InodeStamp::of(&m) == stamp);
    if !after_same {
        return;
    }
    let Ok(entries) = decode_git_index_inner(&bytes, format, true) else { return };
    let Some(id) = tree_id_of(&entries, format) else { return };
    let (idx_path, blobs_path, git_dir_hash) = index_sidecar_paths_for_place(depot_base, place, true);
    if meta_is_quiesced_2s(&meta, now) && id.len() == format.id_bytes() {
        let mut tree_oid = [0u8; 32];
        tree_oid[..id.len()].copy_from_slice(&id);
        let sidecar = IndexStatSidecar { git_dir_hash, format, stamp, tree_oid };
        let _ = swap_in_owner_note(&idx_path, &sidecar.encode());
    }
    let prev_blobs = load_index_blob_sidecar(&blobs_path, &git_dir_hash, format);
    let index_mtime = meta.mtime();
    let collect_one = |entry: &StagedRow<'_>, scratch: &mut Vec<u8>| -> Option<(Vec<u8>, BlobCacheEntry)> {
        if matches!(entry.mode, MODE_LINK | MODE_GITLINK) {
            return None;
        }
        let path = place.checkout_top.join(std::ffi::OsStr::from_bytes(entry.name.as_ref()));
        let fmeta = std::fs::symlink_metadata(&path).ok()?;
        if fmeta.file_type().is_symlink() || !fmeta.is_file() || !kind_matches(entry.mode, &fmeta) {
            return None;
        }
        if !meta_is_quiesced_2s(&fmeta, now) {
            return None;
        }
        let fstamp = InodeStamp::of(&fmeta);
        if prev_blobs
            .as_ref()
            .and_then(|c| c.entries.get(entry.name.as_ref()))
            .is_some_and(|e| e.matches(entry, fstamp))
        {
            return None;
        }
        if entry_stat_matches(&fmeta, entry, index_mtime) {
            return BlobCacheEntry::from_row(entry, fstamp).map(|e| (entry.name.to_vec(), e));
        }
        let (mut f, open_meta) = open_regular_unfollowed(&path).ok()?;
        if InodeStamp::of(&open_meta) != fstamp || !meta_is_quiesced_2s(&open_meta, now) {
            return None;
        }
        if read_capped_into(&mut f, open_meta.len(), scratch).is_err() {
            return None;
        }
        let mut hbuf = [0u8; 32];
        let header = blob_hash_header(scratch.len(), &mut hbuf);
        if format.hash(&[header, scratch]) != entry.id {
            return None;
        }
        let after = f.metadata().ok()?;
        if !after.is_file() || InodeStamp::of(&after) != fstamp || !meta_is_quiesced_2s(&after, now) {
            return None;
        }
        BlobCacheEntry::from_row(entry, fstamp).map(|e| (entry.name.to_vec(), e))
    };
    let seeds: Vec<(Vec<u8>, BlobCacheEntry)> = if entries.len() < PARALLEL_FROM_COUNT {
        let mut scratch = Vec::new();
        entries.iter().filter_map(|e| collect_one(e, &mut scratch)).collect()
    } else {
        let cursor = AtomicUsize::new(0);
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = worker_thread_count(entries.len(), cpus);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut scratch = Vec::new();
                        let mut local = Vec::new();
                        loop {
                            let start = cursor.fetch_add(HASH_BATCH_COUNT, Ordering::Relaxed);
                            if start >= entries.len() {
                                break;
                            }
                            for entry in &entries[start..(start + HASH_BATCH_COUNT).min(entries.len())] {
                                if let Some(seed) = collect_one(entry, &mut scratch) {
                                    local.push(seed);
                                }
                            }
                        }
                        local
                    })
                })
                .collect();
            let mut all = Vec::new();
            for h in handles {
                if let Ok(local) = h.join() {
                    all.extend(local);
                }
            }
            all
        })
    };
    save_merged_blob_cache(&blobs_path, git_dir_hash, format, prev_blobs, seeds, &entries);
}

fn worker_thread_count(entry_count: usize, cpus: usize) -> usize {
    let cap = if entry_count < SMALL_PARALLEL_UNTIL_COUNT {
        SMALL_HASH_THREADS_COUNT
    } else {
        HASH_THREADS_COUNT
    };
    cpus.max(1).min(cap)
}

struct BlobCheckCtx<'a> {
    top: &'a Path,
    index_mtime: i64,
    format: ObjectFormat,
    verify_reads: bool,
    now: SystemTime,
    blobs_source: Option<(&'a Path, &'a [u8; 32])>,
    prev_blobs: OnceLock<Option<IndexBlobCache>>,
    failed: AtomicBool,
}

impl BlobCheckCtx<'_> {
    fn prev_blobs(&self) -> Option<&IndexBlobCache> {
        let (path, git_dir_hash) = self.blobs_source?;
        self.prev_blobs
            .get_or_init(|| load_index_blob_sidecar(path, git_dir_hash, self.format))
            .as_ref()
    }
}

struct EntriesChecked {
    hashed: usize,
    blob_hits: usize,
    max_mtime_ns: Option<i128>,
    new_seeds: Vec<(Vec<u8>, BlobCacheEntry)>,
}

enum EntryOutcome {
    StatMatched,
    BlobCacheHit,
    Hashed,
}

struct EntryCheck {
    outcome: EntryOutcome,
    mtime_ns: Option<i128>,
    seed: Option<(Vec<u8>, BlobCacheEntry)>,
}

fn fold_optional_max_mtime(acc: Option<i128>, val: Option<i128>) -> Option<i128> {
    match (acc, val) {
        (Some(cur), Some(next)) => Some(cur.max(next)),
        _ => None,
    }
}

fn collect_worker_results<T>(handles: Vec<std::thread::ScopedJoinHandle<'_, T>>, failed: &AtomicBool) -> Vec<T> {
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        match h.join() {
            Ok(local) => out.push(local),
            Err(_) => failed.store(true, Ordering::Relaxed),
        }
    }
    out
}

fn kind_matches(mode: u32, meta: &std::fs::Metadata) -> bool {
    match mode {
        MODE_LINK => meta.file_type().is_symlink(),
        MODE_GITLINK => meta.is_dir(),
        MODE_EXEC => meta.is_file() && meta.mode() & 0o100 != 0,
        _ => meta.is_file() && meta.mode() & 0o100 == 0,
    }
}

fn entry_stat_matches(meta: &std::fs::Metadata, entry: &StagedRow<'_>, index_mtime: i64) -> bool {
    meta.ctime() as u32 == entry.ctime_s
        && meta.ctime_nsec() as u32 == entry.ctime_ns
        && meta.mtime() as u32 == entry.mtime_s
        && meta.mtime_nsec() as u32 == entry.mtime_ns
        && meta.ino() as u32 == entry.ino
        && meta.uid() == entry.uid
        && meta.gid() == entry.gid
        && meta.len() as u32 == entry.size
        && meta.mtime() < index_mtime
}

/// Checks every entry against the work tree; `None` on the first mismatch.
fn check_entries(ctx: &BlobCheckCtx<'_>, entries: &[StagedRow<'_>]) -> Option<EntriesChecked> {
    let run_one = |entry: &StagedRow<'_>, scratch: &mut Vec<u8>, acc: &mut EntriesChecked| -> bool {
        let Some(res) = entry_matches_with_buf(ctx, entry, scratch) else {
            ctx.failed.store(true, Ordering::Relaxed);
            return false;
        };
        acc.max_mtime_ns = fold_optional_max_mtime(acc.max_mtime_ns, res.mtime_ns);
        match res.outcome {
            EntryOutcome::StatMatched => {}
            EntryOutcome::BlobCacheHit => acc.blob_hits += 1,
            EntryOutcome::Hashed => acc.hashed += 1,
        }
        if let Some(seed) = res.seed {
            acc.new_seeds.push(seed);
        }
        true
    };
    if entries.len() < PARALLEL_FROM_COUNT {
        let mut scratch = Vec::new();
        let mut acc = EntriesChecked { hashed: 0, blob_hits: 0, max_mtime_ns: Some(i128::MIN), new_seeds: Vec::new() };
        for entry in entries {
            if ctx.failed.load(Ordering::Relaxed) || !run_one(entry, &mut scratch, &mut acc) {
                return None;
            }
        }
        return Some(acc);
    }
    // Probe `entries[0]` before spawning workers: warm/stat-matched repos never open
    // `.blobs`, while a racy/stale index loads `.blobs` once on this thread before the
    // remaining workers start (and fails fast before spawning if entry 0 is dirty).
    let mut merged = EntriesChecked { hashed: 0, blob_hits: 0, max_mtime_ns: Some(i128::MIN), new_seeds: Vec::new() };
    let mut probe_scratch = Vec::new();
    if ctx.failed.load(Ordering::Relaxed) || !run_one(&entries[0], &mut probe_scratch, &mut merged) {
        return None;
    }
    let cursor = AtomicUsize::new(1);
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let threads = worker_thread_count(entries.len(), cpus);
    let locals: Vec<EntriesChecked> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut scratch = Vec::new();
                    let mut local = EntriesChecked { hashed: 0, blob_hits: 0, max_mtime_ns: Some(i128::MIN), new_seeds: Vec::new() };
                    while !ctx.failed.load(Ordering::Relaxed) {
                        let start = cursor.fetch_add(HASH_BATCH_COUNT, Ordering::Relaxed);
                        if start >= entries.len() {
                            break;
                        }
                        for entry in &entries[start..(start + HASH_BATCH_COUNT).min(entries.len())] {
                            if ctx.failed.load(Ordering::Relaxed) || !run_one(entry, &mut scratch, &mut local) {
                                break;
                            }
                        }
                    }
                    local
                })
            })
            .collect();
        collect_worker_results(handles, &ctx.failed)
    });
    if ctx.failed.load(Ordering::Relaxed) {
        return None;
    }
    for local in locals {
        merged.hashed += local.hashed;
        merged.blob_hits += local.blob_hits;
        merged.max_mtime_ns = fold_optional_max_mtime(merged.max_mtime_ns, local.max_mtime_ns);
        merged.new_seeds.extend(local.new_seeds);
    }
    Some(merged)
}

fn symlink_mtime_ns(top: &Path, path: &Path, lstat_meta: &std::fs::Metadata) -> Option<i128> {
    let target_meta = std::fs::metadata(path).ok()?;
    let mut max_ns = meta_mtime_ns(lstat_meta).max(meta_mtime_ns(&target_meta));
    if target_meta.is_file() {
        return Some(max_ns);
    }
    if !target_meta.is_dir() {
        return None;
    }
    let target_canon = std::fs::canonicalize(path).ok()?;
    if !target_canon.starts_with(top) {
        return None;
    }
    let target_canon_meta = std::fs::symlink_metadata(&target_canon).ok()?;
    if !target_canon_meta.is_dir() {
        return None;
    }
    max_ns = max_ns.max(meta_mtime_ns(&target_canon_meta));
    // Bounded recursive walk using `symlink_metadata`: conservatively bail out on any
    // nested symlink, special file, unreadable entry, depth > SYMLINK_DIR_MAX_DEPTH,
    // or > SYMLINK_DIR_MAX_ENTRIES entries.
    let mut seen = 0usize;
    let mut stack = vec![(target_canon, 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let rd = std::fs::read_dir(&dir).ok()?;
        for entry in rd {
            let entry = entry.ok()?;
            seen += 1;
            if seen > SYMLINK_DIR_MAX_ENTRIES {
                return None;
            }
            let entry_path = entry.path();
            let entry_meta = std::fs::symlink_metadata(&entry_path).ok()?;
            let ft = entry_meta.file_type();
            if ft.is_symlink() {
                return None;
            }
            max_ns = max_ns.max(meta_mtime_ns(&entry_meta));
            if ft.is_dir() {
                if depth >= SYMLINK_DIR_MAX_DEPTH {
                    return None;
                }
                stack.push((entry_path, depth + 1));
            } else if !ft.is_file() {
                return None;
            }
        }
    }
    Some(max_ns)
}

/// Checks one tracked index entry against disk, consulting `IndexBlobCache` for
/// 2-second-quiesced non-symlink regular files when `!verify_reads`.
fn entry_matches_with_buf(ctx: &BlobCheckCtx<'_>, entry: &StagedRow<'_>, scratch: &mut Vec<u8>) -> Option<EntryCheck> {
    let path = ctx.top.join(std::ffi::OsStr::from_bytes(entry.name.as_ref()));
    let meta = std::fs::symlink_metadata(&path).ok()?;
    if !kind_matches(entry.mode, &meta) {
        return None;
    }
    if entry.mode == MODE_GITLINK {
        // Never trust stat metadata alone for gitlinks; only an empty directory
        // matches Git's clean uninitialized submodule state.
        let mut listing = std::fs::read_dir(&path).ok()?;
        if listing.next().is_some() {
            return None;
        }
        return Some(EntryCheck {
            outcome: EntryOutcome::StatMatched,
            mtime_ns: Some(meta_mtime_ns(&meta)),
            seed: None,
        });
    }
    if entry_stat_matches(&meta, entry, ctx.index_mtime) {
        let mtime_ns = if entry.mode == MODE_LINK { symlink_mtime_ns(ctx.top, &path, &meta) } else { Some(meta_mtime_ns(&meta)) };
        return Some(EntryCheck { outcome: EntryOutcome::StatMatched, mtime_ns, seed: None });
    }
    if entry.mode == MODE_LINK {
        let target = std::fs::read_link(&path).ok()?;
        let bytes = target.as_os_str().as_bytes();
        let mut hbuf = [0u8; 32];
        let header = blob_hash_header(bytes.len(), &mut hbuf);
        return (ctx.format.hash(&[header, bytes]) == entry.id).then(|| EntryCheck {
            outcome: EntryOutcome::Hashed,
            mtime_ns: symlink_mtime_ns(ctx.top, &path, &meta),
            seed: None,
        });
    }
    let mtime_ns = Some(meta_mtime_ns(&meta));
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let fstamp = InodeStamp::of(&meta);
    let quiesced = !ctx.verify_reads && meta_is_quiesced_2s(&meta, ctx.now);
    if quiesced
        && let Some(cache) = ctx.prev_blobs()
        && let Some(cached) = cache.entries.get(entry.name.as_ref())
        && cached.matches(entry, fstamp)
    {
        return Some(EntryCheck { outcome: EntryOutcome::BlobCacheHit, mtime_ns, seed: None });
    }
    let (mut file, open_meta) = open_regular_unfollowed(&path).ok()?;
    read_capped_into(&mut file, open_meta.len(), scratch).ok()?;
    let mut hbuf = [0u8; 32];
    let header = blob_hash_header(scratch.len(), &mut hbuf);
    if ctx.format.hash(&[header, scratch]) != entry.id {
        return None;
    }
    let seed = if quiesced
        && InodeStamp::of(&open_meta) == fstamp
        && file
            .metadata()
            .ok()
            .is_some_and(|after| after.is_file() && InodeStamp::of(&after) == fstamp && meta_is_quiesced_2s(&after, ctx.now))
    {
        BlobCacheEntry::from_row(entry, fstamp).map(|e| (entry.name.to_vec(), e))
    } else {
        None
    };
    Some(EntryCheck { outcome: EntryOutcome::Hashed, mtime_ns, seed })
}

fn build_tracked_sets<'a>(entries: &'a [StagedRow<'a>]) -> (HashSet<&'a [u8]>, HashSet<&'a [u8]>) {
    let mut tracked = HashSet::with_capacity(entries.len());
    let mut gitlinks = HashSet::new();
    for e in entries {
        let name = e.name.as_ref();
        tracked.insert(name);
        if e.mode == MODE_GITLINK {
            gitlinks.insert(name);
        }
    }
    (tracked, gitlinks)
}

enum RootIgnoreRule {
    Literal { path: Vec<u8>, dir_only: bool },
    RootGlob { prefix: Vec<u8>, suffix: Vec<u8>, dir_only: bool },
    BasenameLiteral { name: Vec<u8>, dir_only: bool },
    BasenameGlob { prefix: Vec<u8>, suffix: Vec<u8>, dir_only: bool },
}

impl RootIgnoreRule {
    fn matches(&self, rel_path: &[u8], is_dir: bool) -> bool {
        let (is_top_level, basename) = match rel_path.iter().rposition(|&b| b == b'/') {
            Some(pos) => (false, &rel_path[pos + 1..]),
            None => (true, rel_path),
        };
        match self {
            RootIgnoreRule::Literal { path, dir_only } => {
                (!*dir_only || is_dir) && rel_path == path.as_slice()
            }
            RootIgnoreRule::RootGlob { prefix, suffix, dir_only } => {
                (!*dir_only || is_dir)
                    && is_top_level
                    && rel_path.len() >= prefix.len() + suffix.len()
                    && rel_path.starts_with(prefix)
                    && rel_path.ends_with(suffix)
            }
            RootIgnoreRule::BasenameLiteral { name, dir_only } => {
                (!*dir_only || is_dir) && basename == name.as_slice()
            }
            RootIgnoreRule::BasenameGlob { prefix, suffix, dir_only } => {
                (!*dir_only || is_dir)
                    && basename.len() >= prefix.len() + suffix.len()
                    && basename.starts_with(prefix)
                    && basename.ends_with(suffix)
            }
        }
    }
}

enum LazyIgnore {
    Unloaded,
    Unavailable,
    Loaded(Vec<RootIgnoreRule>),
}

impl LazyIgnore {
    fn load_if_needed<'a>(
        &'a mut self,
        top: &Path,
        git_dir: &Path,
        common_dir: &Path,
        tracked: &HashSet<&[u8]>,
    ) -> Option<&'a [RootIgnoreRule]> {
        if matches!(self, LazyIgnore::Unloaded) {
            *self = match load_root_gitignore(top, git_dir, common_dir, tracked) {
                Some(rules) => LazyIgnore::Loaded(rules),
                None => LazyIgnore::Unavailable,
            };
        }
        match self {
            LazyIgnore::Loaded(rules) => Some(rules.as_slice()),
            LazyIgnore::Unloaded | LazyIgnore::Unavailable => None,
        }
    }

    fn loaded_rules(&self) -> Option<&[RootIgnoreRule]> {
        match self {
            LazyIgnore::Loaded(rules) => Some(rules.as_slice()),
            LazyIgnore::Unloaded | LazyIgnore::Unavailable => None,
        }
    }
}

fn rules_match(rules: &[RootIgnoreRule], rel_path: &[u8], is_dir: bool) -> bool {
    rules.iter().any(|rule| rule.matches(rel_path, is_dir))
}

fn is_strictly_inside(path: &[u8], dir: &[u8]) -> bool {
    path.len() > dir.len() && path.starts_with(dir) && path[dir.len()] == b'/'
}

fn record_nested_gitignore_dir(
    nested_gitignore_dirs: &mut Vec<Vec<u8>>,
    ignored_by_root: &[Vec<u8>],
    ignored_prefixes: &[Vec<u8>],
    dir: &[u8],
) -> bool {
    if nested_gitignore_dirs.iter().any(|d| d.as_slice() == dir) {
        return true;
    }
    if ignored_by_root.iter().chain(ignored_prefixes.iter()).any(|p| is_strictly_inside(p, dir)) {
        return false;
    }
    nested_gitignore_dirs.push(dir.to_vec());
    true
}

fn record_root_ignored(
    nested_gitignore_dirs: &[Vec<u8>],
    dest: &mut Vec<Vec<u8>>,
    path: Vec<u8>,
) -> bool {
    if nested_gitignore_dirs.iter().any(|d| is_strictly_inside(&path, d)) {
        return false;
    }
    dest.push(path);
    true
}

fn parse_root_gitignore(text: &str) -> Option<Vec<RootIgnoreRule>> {
    if text.starts_with('\u{feff}') {
        return None;
    }
    let mut rules = Vec::new();
    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Per gitignore(5), unescaped trailing ASCII spaces are ignored.
        // Any `\` line is rejected below, so trimming trailing `' '` is exact.
        let line = line.trim_end_matches(' ');
        if line.is_empty() {
            continue;
        }
        if line.starts_with('!') || line.contains(['[', '?', '\\']) {
            return None;
        }
        let (body, dir_only) = match line.strip_suffix('/') {
            Some(stripped) => (stripped, true),
            None => (line, false),
        };
        let (body, had_leading_globstar) = match body.strip_prefix("**/") {
            Some(rest) => (rest, true),
            None => (body, false),
        };
        if body.contains("**") || (had_leading_globstar && body.contains('/')) {
            return None;
        }
        let anchored = !had_leading_globstar && (body.starts_with('/') || body.contains('/'));
        let pattern = if had_leading_globstar {
            body
        } else {
            body.strip_prefix('/').unwrap_or(body)
        };
        if pattern.is_empty()
            || pattern
                .split('/')
                .any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg.eq_ignore_ascii_case(".git"))
        {
            return None;
        }
        if let Some(star_pos) = pattern.find('*') {
            if pattern.contains('/') || pattern[star_pos + 1..].contains('*') {
                return None;
            }
            let prefix = pattern.as_bytes()[..star_pos].to_vec();
            let suffix = pattern.as_bytes()[star_pos + 1..].to_vec();
            if anchored {
                rules.push(RootIgnoreRule::RootGlob { prefix, suffix, dir_only });
            } else {
                rules.push(RootIgnoreRule::BasenameGlob { prefix, suffix, dir_only });
            }
        } else if anchored {
            rules.push(RootIgnoreRule::Literal {
                path: pattern.as_bytes().to_vec(),
                dir_only,
            });
        } else {
            rules.push(RootIgnoreRule::BasenameLiteral {
                name: pattern.as_bytes().to_vec(),
                dir_only,
            });
        }
    }
    Some(rules)
}

fn exclude_file_is_empty_or_absent(path: &Path) -> bool {
    let (mut file, meta) = match open_regular_unfollowed(path) {
        Ok(pair) => pair,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return true,
        Err(_) => return false,
    };
    if meta.len() > GITIGNORE_LIMIT_BYTES {
        return false;
    }
    let Ok(bytes) = read_capped(&mut file, GITIGNORE_LIMIT_BYTES) else { return false };
    let Ok(text) = std::str::from_utf8(&bytes) else { return false };
    text.split('\n').all(|raw| {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        line.trim_end_matches(' ').is_empty() || line.starts_with('#')
    })
}

fn load_root_gitignore(
    top: &Path,
    git_dir: &Path,
    common_dir: &Path,
    tracked: &HashSet<&[u8]>,
) -> Option<Vec<RootIgnoreRule>> {
    if !tracked.contains(b".gitignore".as_slice()) {
        return None;
    }
    if !exclude_file_is_empty_or_absent(&common_dir.join("info").join("exclude")) {
        return None;
    }
    if git_dir != common_dir && !exclude_file_is_empty_or_absent(&git_dir.join("info").join("exclude")) {
        return None;
    }
    let (mut file, meta) = open_regular_unfollowed(&top.join(".gitignore")).ok()?;
    if meta.len() > GITIGNORE_LIMIT_BYTES {
        return None;
    }
    let bytes = read_capped(&mut file, GITIGNORE_LIMIT_BYTES).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?;
    parse_root_gitignore(text)
}

fn build_tracked_dirs<'a>(tracked: &HashSet<&'a [u8]>) -> HashSet<&'a [u8]> {
    let mut dirs = HashSet::new();
    for &path in tracked {
        let mut end = path.len();
        while let Some(slash) = path[..end].iter().rposition(|&b| b == b'/') {
            if !dirs.insert(&path[..slash]) {
                break;
            }
            end = slash;
        }
    }
    dirs
}

/// True when every file and symlink outside the yard (and outside safely matched
/// root `.gitignore` rules without a covering nested `.gitignore`) is tracked, nothing
/// is non-regular, there is no nested `.git`, and every directory is readable.
fn walk_is_clean(
    top: &Path,
    git_dir: &Path,
    common_dir: &Path,
    yard: &Path,
    tracked: &HashSet<&[u8]>,
    gitlinks: &HashSet<&[u8]>,
    failed: &AtomicBool,
) -> bool {
    struct WalkFrame {
        rel_len: usize,
        pending_lens: Vec<usize>,
    }
    // Reusable path/relative/name buffers avoid per-subdir `PathBuf` and `Vec<u8>` allocations.
    // Only one `ReadDir` descriptor is held open at a time (bounded FD usage at any depth).
    let mut dir_buf: PathBuf = top.to_path_buf();
    let mut rel_buf: Vec<u8> = Vec::new();
    let mut names_buf: Vec<u8> = Vec::new();
    let mut frames: Vec<WalkFrame> = Vec::new();
    let mut ignore_state = LazyIgnore::Unloaded;
    let mut nested_gitignore_dirs: Vec<Vec<u8>> = Vec::new();
    let mut ignored_by_root: Vec<Vec<u8>> = Vec::new();
    let mut tracked_dirs: Option<HashSet<&[u8]>> = None;
    let mut ignored_prefixes: Vec<Vec<u8>> = Vec::new();
    let yard_direct_leaf = (yard.parent() == Some(top)).then(|| yard.file_name()).flatten();
    let yard_inside_top = yard_direct_leaf.is_none() && yard.starts_with(top);
    loop {
        if failed.load(Ordering::Relaxed) {
            return false;
        }
        let base_len = rel_buf.len();
        let mut pushed = false;
        if ignored_prefixes.is_empty()
            || !ignored_prefixes.iter().any(|p| {
                rel_buf.starts_with(p.as_slice()) && (base_len == p.len() || rel_buf[p.len()] == b'/')
            })
        {
            let Ok(listing) = std::fs::read_dir(&dir_buf) else { return false };
            let check_yard_leaf = if base_len == 0 { yard_direct_leaf } else { None };
            let check_yard_nested = yard_inside_top && yard.starts_with(&dir_buf);
            let names_base = names_buf.len();
            let mut pending_lens: Vec<usize> = Vec::new();
            if base_len > 0 {
                rel_buf.push(b'/');
            }
            let prefix_len = rel_buf.len();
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
                if check_yard_leaf == Some(name.as_os_str()) {
                    continue;
                }
                if check_yard_nested {
                    dir_buf.push(&name);
                    let is_yard = dir_buf == yard;
                    dir_buf.pop();
                    if is_yard {
                        continue;
                    }
                }
                if base_len > 0
                    && name_bytes.eq_ignore_ascii_case(b".gitignore")
                    && !record_nested_gitignore_dir(
                        &mut nested_gitignore_dirs,
                        &ignored_by_root,
                        &ignored_prefixes,
                        &rel_buf[..base_len],
                    )
                {
                    return false;
                }
                rel_buf.truncate(prefix_len);
                rel_buf.extend_from_slice(name_bytes);
                let Ok(kind) = entry.file_type() else { return false };
                if kind.is_dir() {
                    if !gitlinks.is_empty() && gitlinks.contains(rel_buf.as_slice()) {
                        continue;
                    }
                    if let Some(rules) = ignore_state.loaded_rules()
                        && !tracked_dirs
                            .get_or_insert_with(|| build_tracked_dirs(tracked))
                            .contains(rel_buf.as_slice())
                        && rules_match(rules, rel_buf.as_slice(), true)
                    {
                        if !record_root_ignored(&nested_gitignore_dirs, &mut ignored_by_root, rel_buf.clone()) {
                            return false;
                        }
                        continue;
                    }
                    names_buf.extend_from_slice(name_bytes);
                    pending_lens.push(name_bytes.len());
                } else if kind.is_file() || kind.is_symlink() {
                    if !tracked.contains(rel_buf.as_slice()) {
                        if tracked_dirs
                            .get_or_insert_with(|| build_tracked_dirs(tracked))
                            .contains(rel_buf.as_slice())
                        {
                            return false;
                        }
                        let Some(rules) = ignore_state.load_if_needed(top, git_dir, common_dir, tracked) else {
                            return false;
                        };
                        if rules_match(rules, rel_buf.as_slice(), false) {
                            if !record_root_ignored(&nested_gitignore_dirs, &mut ignored_by_root, rel_buf.clone()) {
                                return false;
                            }
                            continue;
                        }
                        let mut ignored_anc: Option<Vec<u8>> = None;
                        let mut end = base_len;
                        while end > 0 {
                            let anc = &rel_buf[..end];
                            let anc_base = anc.iter().rposition(|&b| b == b'/').map_or(0, |p| p + 1);
                            if rules_match(rules, anc, true) {
                                if !tracked_dirs
                                    .get_or_insert_with(|| build_tracked_dirs(tracked))
                                    .contains(anc)
                                {
                                    ignored_anc = Some(anc.to_vec());
                                }
                                break;
                            }
                            end = anc_base.saturating_sub(1);
                        }
                        if let Some(anc) = ignored_anc {
                            if !record_root_ignored(&nested_gitignore_dirs, &mut ignored_prefixes, anc) {
                                return false;
                            }
                            names_buf.truncate(names_base);
                            pending_lens.clear();
                            break;
                        }
                        return false;
                    }
                } else {
                    return false;
                }
            }
            rel_buf.truncate(base_len);
            if !pending_lens.is_empty() {
                frames.push(WalkFrame { rel_len: base_len, pending_lens });
                pushed = true;
            }
        }
        if !pushed && !frames.is_empty() {
            dir_buf.pop();
        }
        loop {
            let Some(top_frame) = frames.last_mut() else {
                return true;
            };
            if let Some(name_len) = top_frame.pending_lens.pop() {
                let parent_rel_len = top_frame.rel_len;
                let start = names_buf.len() - name_len;
                let name_bytes = &names_buf[start..];
                dir_buf.push(std::ffi::OsStr::from_bytes(name_bytes));
                rel_buf.truncate(parent_rel_len);
                if parent_rel_len > 0 {
                    rel_buf.push(b'/');
                }
                rel_buf.extend_from_slice(name_bytes);
                names_buf.truncate(start);
                break;
            }
            frames.pop();
            if !frames.is_empty() {
                dir_buf.pop();
            }
        }
    }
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
        assert_eq!(PARALLEL_FROM_COUNT, 384);
        assert_eq!(OVERLAP_WALK_FROM_COUNT, 200);
        assert_eq!(worker_thread_count(384, 16), 4);
        assert_eq!(worker_thread_count(384, 2), 2);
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
    fn index_rejects_unsorted_unsafe_and_unknown_modes_and_parses_gitlinks() {
        let unsorted = vec![entry("b", MODE_FILE, b"b"), entry("a", MODE_FILE, b"a")];
        assert_eq!(decode_git_index(&build_index(2, &as_rows(&unsorted), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        for bad in ["a/../b", "./a", "a//b", ".git/config", "x/.GIT/y"] {
            let e = vec![entry(bad, MODE_FILE, b"x")];
            assert_eq!(decode_git_index(&build_index(2, &as_rows(&e), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown), "{bad}");
        }
        let bad_mode = vec![entry("dir", 0o040000, b"")];
        assert_eq!(decode_git_index(&build_index(2, &as_rows(&bad_mode), &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        let gitlink = vec![entry("sub", MODE_GITLINK, b"")];
        let gitlink_bytes = build_index(2, &as_rows(&gitlink), &plain, &[]);
        let parsed = decode_git_index(&gitlink_bytes, ObjectFormat::Sha1).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].mode, MODE_GITLINK);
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

        // Unsettled reference instant (before index timestamp): never writes or hits sidecar.
        let now = SystemTime::now();
        let (o0, hit0, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, SystemTime::UNIX_EPOCH);
        assert!(matches!(o0.verdict, IndexVerdict::Clean { .. }));
        assert!(!hit0);
        assert!(!sidecar_path.exists());

        // Coarse (nsec == 0) index younger than 2s stays unsettled even on macOS.
        let coarse_time = SystemTime::UNIX_EPOCH + Duration::from_secs(now.duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs());
        crate::fsguard::set_mtime_unfollowed(&index_path, coarse_time).unwrap();
        let coarse_meta = std::fs::symlink_metadata(&index_path).unwrap();
        if coarse_meta.mtime_nsec() == 0 {
            assert!(!meta_is_quiesced_2s(&coarse_meta, coarse_time + Duration::from_millis(500)));
        }
        #[cfg(target_os = "macos")]
        {
            let fine_file = top.join("fine-ts-check");
            std::fs::write(&fine_file, b"ok").unwrap();
            let fine_meta = std::fs::symlink_metadata(&fine_file).unwrap();
            let max_ns = meta_mtime_ns(&fine_meta)
                .max(i128::from(fine_meta.ctime()) * 1_000_000_000 + i128::from(fine_meta.ctime_nsec()));
            let just_after = SystemTime::UNIX_EPOCH + Duration::from_nanos(u64::try_from(max_ns).unwrap() + 1);
            if fine_meta.mtime_nsec() != 0 && fine_meta.ctime_nsec() != 0 {
                assert!(meta_is_quiesced_2s(&fine_meta, just_after), "macOS nanosecond timestamps quiesce without a 2s wait");
                let at_stamp = SystemTime::UNIX_EPOCH + Duration::from_nanos(u64::try_from(max_ns).unwrap());
                assert!(!meta_is_quiesced_2s(&fine_meta, at_stamp), "timestamp equal to now is not yet quiesced");
            }
            std::fs::remove_file(&fine_file).unwrap();
        }

        // Legacy v1 magic (`WZIS\x01\0\0\0`) misses cleanly without error.
        let mut legacy = [0u8; INDEX_STAT_CACHE_BYTES];
        legacy[..8].copy_from_slice(b"WZIS\x01\0\0\0");
        assert_eq!(IndexStatSidecar::decode(&legacy), None);

        // Quiesced (>= 2s): first call populates v2 sidecar, second hits it without rehashing.
        let later = now + Duration::from_secs(10);
        let (o1, hit1, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(o1.verdict, IndexVerdict::Clean { .. }));
        assert!(!hit1);
        assert!(sidecar_path.is_file());
        assert_eq!(&std::fs::read(&sidecar_path).unwrap()[..8], INDEX_STAT_CACHE_MAGIC);

        let (o2, hit2, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(o2.verdict, IndexVerdict::Clean { .. }));
        assert!(hit2);

        // `verify_reads == true` bypasses the sidecar.
        let (o_ver, hit_ver, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, true, later);
        assert!(matches!(o_ver.verdict, IndexVerdict::Clean { .. }));
        assert!(!hit_ver);

        // Different expected tree fails closed immediately even on cache hit.
        let (o_bad_tree, hit_bad_tree, _) = check_index_inner(Some(&depot_base), &place, &yard, &"0".repeat(40), false, later);
        assert_eq!(o_bad_tree.verdict, IndexVerdict::Unknown);
        assert!(hit_bad_tree);

        // Same-size worktree modification is STILL caught even when the index sidecar hits!
        std::fs::write(top.join("src/lib.rs"), b"pub fn y() {}\n").unwrap();
        let (o_dirty, hit_dirty, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_dirty.verdict, IndexVerdict::Unknown);
        assert!(hit_dirty);
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();

        // Untracked file is STILL caught even when the index sidecar hits!
        std::fs::write(top.join("untracked.txt"), b"u").unwrap();
        let (o_untracked, hit_untracked, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_untracked.verdict, IndexVerdict::Unknown);
        assert!(hit_untracked);
        std::fs::remove_file(top.join("untracked.txt")).unwrap();

        // Changing `.git/index` mtime/ctime invalidates the sidecar.
        crate::fsguard::set_mtime_unfollowed(&index_path, past).unwrap();
        let (o_after_touch, hit_after_touch, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(o_after_touch.verdict, IndexVerdict::Clean { .. }));
        assert!(!hit_after_touch);

        // `decode_git_index_inner` with `verify_checksum = false` still enforces safety flags.
        let entries = vec![entry("a", MODE_FILE, b"a")];
        let assume = build_index(2, &as_rows(&entries), &|_| (FLAG_ASSUME_VALID, None), &[]);
        assert_eq!(decode_git_index_inner(&assume, ObjectFormat::Sha1, false), Err(IndexVerdict::Never));
        let bad_path = vec![entry("../escape", MODE_FILE, b"a")];
        assert_eq!(decode_git_index_inner(&build_index(2, &as_rows(&bad_path), &plain, &[]), ObjectFormat::Sha1, false), Err(IndexVerdict::Unknown));
    }

    #[test]
    fn index_blob_stat_cache_hits_quiesces_invalidates_excludes_symlinks_and_respects_verify() {
        let top = crate::testkit::scratch_dir("index-blobs");
        let depot_base = crate::testkit::scratch_dir("index-blobs-depot");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::os::unix::fs::symlink("src/lib.rs", top.join("link")).unwrap();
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
        let (_, blobs_path, git_dir_hash) = index_sidecar_paths(&depot_base, &place.git_dir);

        // Force racy `.git/index` (index older than tracked file) so stat_same is false,
        // mimicking copied checkouts where `.git/index` has stale ino/ctime.
        crate::fsguard::set_mtime_unfollowed(&index_path, past - Duration::from_secs(60)).unwrap();

        // Unsettled reference instant (before file timestamps): never writes or hits `.blobs`.
        let now = SystemTime::now();
        let (o_young, _, hits_young) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, SystemTime::UNIX_EPOCH);
        assert_eq!(o_young.verdict, IndexVerdict::Clean { hashed: 2 });
        assert_eq!(hits_young, 0);
        assert!(!blobs_path.exists());

        // Quiesced (>= 2s): first call populates `.blobs` with ONLY the regular file (never the symlink).
        let later = now + Duration::from_secs(10);
        let (o_seed, _, hits_seed) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_seed.verdict, IndexVerdict::Clean { hashed: 2 });
        assert_eq!(hits_seed, 0);
        assert!(blobs_path.is_file());
        let decoded = load_index_blob_sidecar(&blobs_path, &git_dir_hash, ObjectFormat::Sha1).expect("decoded blobs");
        assert!(decoded.entries.contains_key(&b"src/lib.rs"[..]));
        assert!(!decoded.entries.contains_key(&b"link"[..]), "symlinks must never be cached in .blobs");

        // Second quiesced call hits `.blobs` for `src/lib.rs`; only the symlink is hashed.
        let (o_hit, _, hits_hit) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_hit.verdict, IndexVerdict::Clean { hashed: 1 });
        assert_eq!(hits_hit, 1);

        // `verify_reads == true` bypasses `.blobs` and hashes both entries.
        let (o_verify, _, hits_verify) = check_index_inner(Some(&depot_base), &place, &yard, &tree, true, later);
        assert_eq!(o_verify.verdict, IndexVerdict::Clean { hashed: 2 });
        assert_eq!(hits_verify, 0);

        // Replacing `.blobs` via `prepopulate_blob_cache` warms the very first replay.
        std::fs::remove_file(&blobs_path).unwrap();
        prepopulate_blob_cache(&depot_base, &place, later);
        let (o_pre, _, hits_pre) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_pre.verdict, IndexVerdict::Clean { hashed: 1 });
        assert_eq!(hits_pre, 1);

        // Same-size dirty edit invalidates `.blobs` via `InodeStamp` mismatch and returns Unknown.
        std::fs::write(top.join("src/lib.rs"), b"pub fn y() {}\n").unwrap();
        let (o_dirty, _, hits_dirty) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(o_dirty.verdict, IndexVerdict::Unknown);
        assert_eq!(hits_dirty, 0);
    }

    #[test]
    fn index_tracked_symlink_reports_regular_target_mtime_and_poisons_dir_or_dangling() {
        let top = crate::testkit::scratch_dir("index-symlink-mtime");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        let past = SystemTime::now() - Duration::from_secs(3600);
        let newer = past + Duration::from_secs(600);
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "plain"]);
        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");

        // Plain tracked files yield `Some(max_tracked_mtime_ns)`.
        let (plain_out, _, _) = check_index_inner(None, &place, &yard, &tree, false, SystemTime::now());
        assert!(matches!(plain_out.verdict, IndexVerdict::Clean { .. }));
        assert!(plain_out.max_tracked_mtime_ns.is_some());

        // Tracked regular-file symlink yields `Some(max(lstat_ns, target_ns))`, both
        // when stat-matched and when racy/hashed.
        std::os::unix::fs::symlink("src/lib.rs", top.join("link")).unwrap();
        crate::fsguard::set_mtime_unfollowed(&top.join("link"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), newer).unwrap();
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "with-file-link"]);
        let head2 = super::super::gitdir::read_head(&place).unwrap();
        let tree2 = super::super::gitdir::tree_of(&top, &head2).unwrap();
        let link_ns = meta_mtime_ns(&std::fs::symlink_metadata(top.join("link")).unwrap());
        let target_ns = meta_mtime_ns(&std::fs::metadata(top.join("src/lib.rs")).unwrap());
        assert!(target_ns > link_ns);
        let (stat_out, _, _) = check_index_inner(None, &place, &yard, &tree2, false, SystemTime::now());
        assert!(matches!(stat_out.verdict, IndexVerdict::Clean { .. }));
        assert_eq!(stat_out.max_tracked_mtime_ns, Some(target_ns), "stat-matched regular-file symlink uses max(lstat, target)");

        crate::fsguard::set_mtime_unfollowed(&place.git_dir.join("index"), past - Duration::from_secs(60)).unwrap();
        let (racy_out, _, _) = check_index_inner(None, &place, &yard, &tree2, false, SystemTime::now());
        assert!(matches!(racy_out.verdict, IndexVerdict::Clean { .. }));
        assert_eq!(racy_out.max_tracked_mtime_ns, Some(target_ns), "racy hashed regular-file symlink uses max(lstat, target)");

        // When lstat is newer than target, lstat wins.
        let link_newer = newer + Duration::from_secs(600);
        crate::fsguard::set_mtime_unfollowed(&top.join("link"), link_newer).unwrap();
        let link_newer_ns = meta_mtime_ns(&std::fs::symlink_metadata(top.join("link")).unwrap());
        let (lstat_wins, _, _) = check_index_inner(None, &place, &yard, &tree2, false, SystemTime::now());
        assert!(matches!(lstat_wins.verdict, IndexVerdict::Clean { .. }));
        assert_eq!(lstat_wins.max_tracked_mtime_ns, Some(link_newer_ns));

        // Tracked intra-checkout directory symlink folds nested file mtimes instead of poisoning.
        std::os::unix::fs::symlink("src", top.join("dir_link")).unwrap();
        super::super::fixture::git(&top, &["add", "dir_link"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "with-dir-link"]);
        let head3 = super::super::gitdir::read_head(&place).unwrap();
        let tree3 = super::super::gitdir::tree_of(&top, &head3).unwrap();
        let (dir_out, _, _) = check_index_inner(None, &place, &yard, &tree3, false, SystemTime::now());
        assert!(matches!(dir_out.verdict, IndexVerdict::Clean { .. }));
        assert!(
            dir_out.max_tracked_mtime_ns.is_some(),
            "intra-checkout directory symlink should fold nested mtimes instead of poisoning"
        );

        // Tracked escaping directory symlink poisons `max_tracked_mtime_ns` to `None`.
        let outside_dir = crate::testkit::scratch_dir("idx-sym-outside-dir");
        std::fs::write(outside_dir.join("ext.txt"), "ext\n").unwrap();
        super::super::fixture::git(&top, &["rm", "-q", "dir_link"]);
        std::os::unix::fs::symlink(&outside_dir, top.join("escape_dir_link")).unwrap();
        super::super::fixture::git(&top, &["add", "escape_dir_link"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "with-escape-dir-link"]);
        let head3b = super::super::gitdir::read_head(&place).unwrap();
        let tree3b = super::super::gitdir::tree_of(&top, &head3b).unwrap();
        let (escape_dir_out, _, _) = check_index_inner(None, &place, &yard, &tree3b, false, SystemTime::now());
        assert!(matches!(escape_dir_out.verdict, IndexVerdict::Clean { .. }));
        assert_eq!(escape_dir_out.max_tracked_mtime_ns, None, "escaping directory symlink must poison max_tracked_mtime_ns");
        let _ = std::fs::remove_dir_all(&outside_dir);

        // Tracked dangling symlink poisons `max_tracked_mtime_ns` to `None`.
        super::super::fixture::git(&top, &["rm", "-q", "escape_dir_link"]);
        std::os::unix::fs::symlink("does-not-exist", top.join("dangling_link")).unwrap();
        super::super::fixture::git(&top, &["add", "dangling_link"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "with-dangling-link"]);
        let head4 = super::super::gitdir::read_head(&place).unwrap();
        let tree4 = super::super::gitdir::tree_of(&top, &head4).unwrap();
        let (dangling_out, _, _) = check_index_inner(None, &place, &yard, &tree4, false, SystemTime::now());
        assert!(matches!(dangling_out.verdict, IndexVerdict::Clean { .. }));
        assert_eq!(dangling_out.max_tracked_mtime_ns, None, "dangling symlink must poison max_tracked_mtime_ns");
    }

    #[test]
    fn check_entries_worker_panic_sets_failed_flag() {
        let failed = AtomicBool::new(false);
        let results: Vec<usize> = std::thread::scope(|scope| {
            let ok_handle = scope.spawn(|| 42usize);
            let panic_handle = scope.spawn(|| -> usize { panic!("simulated worker panic") });
            collect_worker_results(vec![ok_handle, panic_handle], &failed)
        });
        assert!(failed.load(Ordering::Relaxed), "worker panic must mark check failed");
        assert_eq!(results, vec![42]);
    }

    #[test]
    fn index_blob_cache_encode_caps_serialized_byte_length() {
        let hash = [0xabu8; 32];
        let mut cache = IndexBlobCache::empty(hash, ObjectFormat::Sha1);
        for i in 0..20u32 {
            let rel = format!("src/dir_{i:02}/file_{i:02}.rs").into_bytes();
            let entry = BlobCacheEntry {
                oid: [i as u8; 32],
                oid_len: 20,
                mode: MODE_FILE,
                stamp: InodeStamp { dev: 1, ino: u64::from(i), len: 10, mtime_ns: 100, ctime_ns: i128::from(i) },
            };
            cache.entries.insert(rel, entry);
        }
        let full = cache.encode();
        assert!(full.len() > 300);
        assert!(full.len() <= INDEX_BLOB_CACHE_LIMIT_BYTES as usize);

        // Cap below full size: output strictly obeys the byte limit and decodes cleanly.
        let cap = 300usize;
        let capped = cache.encode_capped(cap);
        assert!(capped.len() <= cap, "encoded {} bytes > cap {cap}", capped.len());
        let decoded = IndexBlobCache::decode(&capped, &hash, ObjectFormat::Sha1).expect("capped cache decodes");
        assert!(!decoded.entries.is_empty());
        assert!(decoded.entries.len() < cache.entries.len());
    }

    fn init_repo_with_gitignore(tag: &str, gitignore_body: &[u8], track_gitignore: bool) -> (PathBuf, GitPlace, String, PathBuf) {
        let top = crate::testkit::scratch_dir(tag);
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::fs::write(top.join(".gitignore"), gitignore_body).unwrap();
        let past = SystemTime::now() - Duration::from_secs(60);
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&top.join(".gitignore"), past).unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        if track_gitignore {
            super::super::fixture::git(&top, &["add", "-f", "src/lib.rs", ".gitignore"]);
        } else {
            super::super::fixture::git(&top, &["add", "-f", "src/lib.rs"]);
        }
        super::super::fixture::git(&top, &["commit", "-q", "-m", "init"]);
        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");
        (top, place, tree, yard)
    }

    #[test]
    fn index_root_gitignore_handles_literal_and_simple_glob_and_fails_closed() {
        // Literal `/Cargo.lock` and simple glob `/*.perf` match cleanly; ignored dir is skipped.
        let (top, place, tree, yard) = init_repo_with_gitignore(
            "index-gitignore-clean",
            b"# comment\n\n/Cargo.lock   \n/*.perf\n/cache/\n",
            true,
        );
        std::fs::write(top.join("Cargo.lock"), b"lock\n").unwrap();
        std::fs::write(top.join("run.perf"), b"perf\n").unwrap();
        std::fs::create_dir_all(top.join("cache/deep")).unwrap();
        std::fs::write(top.join("cache/deep/ignored.bin"), b"cached\n").unwrap();
        assert!(matches!(check_index(&place, &yard, &tree), IndexVerdict::Clean { .. }));

        // Non-ignored untracked file returns Unknown.
        std::fs::write(top.join("extra.txt"), b"x").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
        std::fs::remove_file(top.join("extra.txt")).unwrap();

        // Simple root glob does NOT match files inside subdirectories.
        std::fs::write(top.join("src/nested.perf"), b"x").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
        std::fs::remove_file(top.join("src/nested.perf")).unwrap();

        // Non-empty `.git/info/exclude` fails closed cleanly.
        let exclude_path = place.common_dir.join("info").join("exclude");
        std::fs::create_dir_all(exclude_path.parent().unwrap()).unwrap();
        std::fs::write(&exclude_path, b"# comment\n\n*.tmp\n").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
        std::fs::write(&exclude_path, b"# only comment\n\n").unwrap();
        assert!(matches!(check_index(&place, &yard, &tree), IndexVerdict::Clean { .. }));

        // Untracked `.gitignore` fails closed.
        let (ut_top, ut_place, ut_tree, ut_yard) = init_repo_with_gitignore(
            "index-gitignore-untracked",
            b"/Cargo.lock\n",
            false,
        );
        std::fs::write(ut_top.join("Cargo.lock"), b"lock\n").unwrap();
        assert_eq!(check_index(&ut_place, &ut_yard, &ut_tree), IndexVerdict::Unknown);

        // Nested `.gitignore` fails closed when untracked; tracked nested `.gitignore`
        // outside the ignored path still allows root `/Cargo.lock`.
        let (nest_top, nest_place, nest_tree, nest_yard) = init_repo_with_gitignore(
            "index-gitignore-nested",
            b"/Cargo.lock\n*.log\n",
            true,
        );
        std::fs::create_dir_all(nest_top.join("cpp")).unwrap();
        std::fs::write(nest_top.join("cpp/.gitignore"), b"!foo.log\n").unwrap();
        std::fs::write(nest_top.join("Cargo.lock"), b"lock\n").unwrap();
        // Untracked `cpp/.gitignore` fails closed.
        assert_eq!(check_index(&nest_place, &nest_yard, &nest_tree), IndexVerdict::Unknown);

        // Once tracked, `cpp/.gitignore` does NOT block root `/Cargo.lock` and preserves
        // `Some(max_tracked_mtime_ns)`.
        super::super::fixture::git(&nest_top, &["add", "cpp/.gitignore"]);
        super::super::fixture::git(&nest_top, &["commit", "-q", "-m", "track-cpp-gitignore"]);
        let nest_head = super::super::gitdir::read_head(&nest_place).unwrap();
        let nest_tree2 = super::super::gitdir::tree_of(&nest_top, &nest_head).unwrap();
        let (nest_clean, _, _) = check_index_inner(None, &nest_place, &nest_yard, &nest_tree2, false, SystemTime::now());
        assert!(matches!(nest_clean.verdict, IndexVerdict::Clean { .. }));
        assert!(nest_clean.max_tracked_mtime_ns.is_some());

        // Untracked `cpp/foo.log` matching root `*.log` IS strictly inside `cpp/`, so
        // nested `cpp/.gitignore` forces fail-closed `Unknown`.
        std::fs::write(nest_top.join("cpp/foo.log"), b"log\n").unwrap();
        assert_eq!(check_index(&nest_place, &nest_yard, &nest_tree2), IndexVerdict::Unknown);
        std::fs::remove_file(nest_top.join("cpp/foo.log")).unwrap();

        // Verify both directory visit orders deterministically on the scoping helpers.
        let mut nested_first = Vec::new();
        let mut ignored_first = Vec::new();
        assert!(record_nested_gitignore_dir(&mut nested_first, &[], &[], b"cpp"));
        assert!(record_root_ignored(&nested_first, &mut ignored_first, b"Cargo.lock".to_vec()));
        assert!(!record_root_ignored(&nested_first, &mut ignored_first, b"cpp/foo.log".to_vec()));
        assert!(!record_root_ignored(&nested_first, &mut ignored_first, b"cpp/sub/dir".to_vec()));
        assert!(record_root_ignored(&nested_first, &mut ignored_first, b"cpp2/foo.log".to_vec()));

        let mut nested_second = Vec::new();
        let mut ignored_second = Vec::new();
        assert!(record_root_ignored(&nested_second, &mut ignored_second, b"Cargo.lock".to_vec()));
        assert!(record_nested_gitignore_dir(&mut nested_second, &ignored_second, &[], b"cpp"));
        let mut nested_conflict = Vec::new();
        let mut ignored_conflict = Vec::new();
        assert!(record_root_ignored(&nested_conflict, &mut ignored_conflict, b"cpp/foo.log".to_vec()));
        assert!(!record_nested_gitignore_dir(&mut nested_conflict, &ignored_conflict, &[], b"cpp"));
        assert!(!record_nested_gitignore_dir(&mut nested_conflict, &[], &ignored_conflict, b"cpp"));

        // Negation (`!`) fails closed.
        let (neg_top, neg_place, neg_tree, neg_yard) = init_repo_with_gitignore(
            "index-gitignore-negation",
            b"/Cargo.lock\n!/Cargo.lock\n",
            true,
        );
        std::fs::write(neg_top.join("Cargo.lock"), b"lock\n").unwrap();
        assert_eq!(check_index(&neg_place, &neg_yard, &neg_tree), IndexVerdict::Unknown);

        // Unrooted patterns (`Cargo.lock`, `target/`, `*.swp`) match at depth 0 and depth > 0,
        // enforce `dir_only`, never skip tracked files, and keep tracked-dir symlink rejection.
        let (unr_top, unr_place, unr_tree, unr_yard) = init_repo_with_gitignore(
            "index-gitignore-unrooted",
            b"Cargo.lock\nout/\n*.swp\n",
            true,
        );
        std::fs::write(unr_top.join("Cargo.lock"), b"root lock\n").unwrap();
        std::fs::write(unr_top.join("src/Cargo.lock"), b"nested lock\n").unwrap();
        std::fs::write(unr_top.join("root.swp"), b"s\n").unwrap();
        std::fs::write(unr_top.join("src/nested.swp"), b"s\n").unwrap();
        std::fs::create_dir_all(unr_top.join("out")).unwrap();
        std::fs::write(unr_top.join("out/a.bin"), b"a\n").unwrap();
        std::fs::create_dir_all(unr_top.join("src/out/deep")).unwrap();
        std::fs::write(unr_top.join("src/out/deep/b.bin"), b"b\n").unwrap();
        assert!(matches!(check_index(&unr_place, &unr_yard, &unr_tree), IndexVerdict::Clean { .. }));

        // `out/` (`dir_only = true`) must NOT ignore a regular file or symlink named `out`.
        std::fs::remove_dir_all(unr_top.join("src/out")).unwrap();
        std::fs::write(unr_top.join("src/out"), b"not a dir\n").unwrap();
        assert_eq!(check_index(&unr_place, &unr_yard, &unr_tree), IndexVerdict::Unknown);
        std::fs::remove_file(unr_top.join("src/out")).unwrap();
        assert!(matches!(check_index(&unr_place, &unr_yard, &unr_tree), IndexVerdict::Clean { .. }));

        // Tracked file matching an unrooted rule is never ignored when modified, and
        // a symlink shadowing a tracked dir is still rejected.
        let (tr_top, tr_place, tr_tree, tr_yard) = init_repo_with_gitignore(
            "index-gitignore-tracked-and-shadow",
            b"lib.rs\nsrc\n",
            true,
        );
        let (tr_clean, _, _) = check_index_inner(None, &tr_place, &tr_yard, &tr_tree, false, SystemTime::now());
        assert!(matches!(tr_clean.verdict, IndexVerdict::Clean { .. }));
        std::fs::write(tr_top.join("src/lib.rs"), b"pub fn dirty() {}\n").unwrap();
        assert_eq!(check_index(&tr_place, &tr_yard, &tr_tree), IndexVerdict::Unknown);
        std::fs::write(tr_top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::fs::remove_dir_all(tr_top.join("src")).unwrap();
        std::fs::create_dir_all(tr_top.join("real_src")).unwrap();
        std::fs::write(tr_top.join("real_src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::os::unix::fs::symlink("real_src", tr_top.join("src")).unwrap();
        assert_eq!(check_index(&tr_place, &tr_yard, &tr_tree), IndexVerdict::Unknown);

        // Interior `/` anchors the pattern (per gitignore(5)), so `a/b` matches only `a/b`, not `x/a/b`.
        let anchored_rules = parse_root_gitignore("a/b\n").expect("interior slash parses");
        assert!(rules_match(&anchored_rules, b"a/b", false));
        assert!(!rules_match(&anchored_rules, b"x/a/b", false));

        // Safe single leading `**/` lowers to unrooted basename literal/glob (gitignore(5)).
        let globstar_rules = parse_root_gitignore("**/*.rs.bk\n**/out/\n**/foo\n").expect("leading **/ parses");
        assert!(rules_match(&globstar_rules, b"main.rs.bk", false));
        assert!(rules_match(&globstar_rules, b"src/deep/main.rs.bk", false));
        assert!(!rules_match(&globstar_rules, b"src/main.rs", false));
        assert!(rules_match(&globstar_rules, b"out", true));
        assert!(rules_match(&globstar_rules, b"src/out", true));
        assert!(!rules_match(&globstar_rules, b"out", false));
        assert!(!rules_match(&globstar_rules, b"src/out", false));
        assert!(rules_match(&globstar_rules, b"foo", false));
        assert!(rules_match(&globstar_rules, b"a/b/foo", true));

        let (gs_top, gs_place, gs_tree, gs_yard) = init_repo_with_gitignore(
            "index-gitignore-leading-globstar",
            b"**/*.rs.bk\n**/out/\n",
            true,
        );
        std::fs::write(gs_top.join("root.rs.bk"), b"bak\n").unwrap();
        std::fs::write(gs_top.join("src/nested.rs.bk"), b"bak\n").unwrap();
        std::fs::create_dir_all(gs_top.join("src/out/deep")).unwrap();
        std::fs::write(gs_top.join("src/out/deep/gen.bin"), b"gen\n").unwrap();
        assert!(matches!(check_index(&gs_place, &gs_yard, &gs_tree), IndexVerdict::Clean { .. }));
        std::fs::remove_dir_all(gs_top.join("src/out")).unwrap();
        std::fs::write(gs_top.join("src/out"), b"file-not-dir\n").unwrap();
        assert_eq!(check_index(&gs_place, &gs_yard, &gs_tree), IndexVerdict::Unknown);

        // Parser rejects unsupported constructs (`!`, unsafe `**`, `[`, `?`, `\`, BOM, interior `*`, >1 `*`).
        for bad in [
            "!Cargo.lock",
            "/**/*.perf",
            "/**/",
            "/**",
            "**",
            "**/",
            "**/**",
            "**/a/b",
            "**/a/b/",
            "a/**/b",
            "**//foo",
            "**/.git",
            "**/.GIT/",
            "**/.",
            "**/..",
            "**/*a*b",
            "/a[b]",
            "/a?b",
            r"/a\ b",
            "/a/*/b",
            "build/*.o",
            "/a*b*c",
            "*.a.*",
            "/",
            ".git",
            "a/.GIT/b",
            "\u{feff}Cargo.lock",
        ] {
            assert!(parse_root_gitignore(bad).is_none(), "must reject {bad:?}");
        }
    }

    #[test]
    fn index_blob_sidecar_lazy_load_skips_disk_when_all_entries_stat_match() {
        let top = crate::testkit::scratch_dir("index-lazy-blobs");
        let depot_base = crate::testkit::scratch_dir("index-lazy-blobs-depot");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn lazy() {}\n").unwrap();
        let past = SystemTime::now() - Duration::from_secs(60);
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "one"]);
        let place = super::super::gitdir::discover(&top).unwrap();
        let (_, blobs_path, git_dir_hash) = index_sidecar_paths(&depot_base, &place.git_dir);
        let index_bytes = std::fs::read(place.git_dir.join("index")).unwrap();
        let index_meta = std::fs::symlink_metadata(place.git_dir.join("index")).unwrap();
        let entries = decode_git_index(&index_bytes, ObjectFormat::Sha1).expect("index decodes");

        // Write a valid `.blobs` sidecar and confirm stat-matched checks never initialize `prev_blobs`.
        let empty = IndexBlobCache::empty(git_dir_hash, ObjectFormat::Sha1);
        swap_in_owner_note(&blobs_path, &empty.encode()).unwrap();
        let now = SystemTime::now() + Duration::from_secs(10);
        let ctx = BlobCheckCtx {
            top: &place.checkout_top,
            index_mtime: index_meta.mtime(),
            format: ObjectFormat::Sha1,
            verify_reads: false,
            now,
            blobs_source: Some((blobs_path.as_path(), &git_dir_hash)),
            prev_blobs: OnceLock::new(),
            failed: AtomicBool::new(false),
        };
        let checked = check_entries(&ctx, &entries).expect("stat-matched entries are clean");
        assert_eq!(checked.hashed, 0);
        assert_eq!(checked.blob_hits, 0);
        assert!(ctx.prev_blobs.get().is_none(), "stat-matched check must not load .blobs");

        // Forcing racy `.git/index` mtime triggers lazy load once on the first non-stat-matched entry.
        let racy_ctx = BlobCheckCtx {
            top: &place.checkout_top,
            index_mtime: past.duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs() as i64 - 60,
            format: ObjectFormat::Sha1,
            verify_reads: false,
            now,
            blobs_source: Some((blobs_path.as_path(), &git_dir_hash)),
            prev_blobs: OnceLock::new(),
            failed: AtomicBool::new(false),
        };
        let racy_checked = check_entries(&racy_ctx, &entries).expect("racy entries hash cleanly");
        assert_eq!(racy_checked.hashed, 1);
        assert!(racy_ctx.prev_blobs.get().is_some(), "non-stat-matched quiesced entry must lazy-load .blobs");
    }

    #[test]
    fn index_gitlink_empty_is_clean_and_matches_git_tree_while_non_empty_is_unknown() {
        let top = crate::testkit::scratch_dir("index-gitlink-real");
        let depot_base = crate::testkit::scratch_dir("index-gitlink-depot");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        std::fs::create_dir_all(top.join("sub")).unwrap();
        let past = SystemTime::now() - Duration::from_secs(60);
        crate::fsguard::set_mtime_unfollowed(&top.join("src/lib.rs"), past).unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "src/lib.rs"]);
        let oid = "1111111111111111111111111111111111111111";
        super::super::fixture::git(&top, &["update-index", "--add", "--cacheinfo", &format!("160000,{oid},sub")]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "with-gitlink"]);

        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");

        // Verify `tree_id_of` matches `git write-tree` with a 160000 gitlink entry.
        let index_bytes = std::fs::read(place.git_dir.join("index")).unwrap();
        let parsed = decode_git_index(&index_bytes, ObjectFormat::Sha1).expect("gitlink index decodes");
        assert_eq!(hex_of(&tree_id_of(&parsed, ObjectFormat::Sha1).unwrap()), tree);

        // Empty uninitialized submodule dir is Clean and never inserted into `.blobs`.
        let later = SystemTime::now() + Duration::from_secs(10);
        let (clean_out, _, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(clean_out.verdict, IndexVerdict::Clean { .. }));
        assert!(clean_out.max_tracked_mtime_ns.is_some());
        let (_, blobs_path, git_dir_hash) = index_sidecar_paths(&depot_base, &place.git_dir);
        if let Some(cache) = load_index_blob_sidecar(&blobs_path, &git_dir_hash, ObjectFormat::Sha1) {
            assert!(!cache.entries.contains_key(&b"sub"[..]), "gitlinks must never enter .blobs");
        }

        // Non-empty (initialized) submodule dir returns Unknown.
        std::fs::write(top.join("sub/README.md"), b"initialized\n").unwrap();
        assert_eq!(check_index(&place, &yard, &tree), IndexVerdict::Unknown);
    }

    #[test]
    fn index_sidecar_paths_for_place_matches_canonical_across_git_dir_shapes() {
        let root = crate::testkit::scratch_dir("index-sidecar-shapes");
        let depot_base = crate::testkit::scratch_dir("index-sidecar-shapes-depot");

        // 1. Direct real `.git` directory with canonical `checkout_top`.
        let direct = root.join("direct");
        std::fs::create_dir_all(direct.join(".git")).unwrap();
        let direct_place = GitPlace {
            checkout_top: direct.clone(),
            git_dir: direct.join(".git"),
            common_dir: direct.join(".git"),
        };
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &direct_place, true),
            index_sidecar_paths(&depot_base, &direct_place.git_dir)
        );

        // 2. Symlinked `.git` directory must still canonicalize to the target.
        let sym_repo = root.join("sym-repo");
        let real_git = root.join("real-git-dir");
        std::fs::create_dir_all(&sym_repo).unwrap();
        std::fs::create_dir_all(&real_git).unwrap();
        std::os::unix::fs::symlink(&real_git, sym_repo.join(".git")).unwrap();
        let sym_place = GitPlace {
            checkout_top: sym_repo.clone(),
            git_dir: sym_repo.join(".git"),
            common_dir: sym_repo.join(".git"),
        };
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &sym_place, true),
            index_sidecar_paths(&depot_base, &sym_place.git_dir)
        );
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &sym_place, true),
            index_sidecar_paths(&depot_base, &real_git)
        );

        // 3. Worktree gitfile pointing outside `checkout_top/.git`.
        let wt_repo = root.join("wt-repo");
        let wt_git = root.join("main/.git/worktrees/wt");
        std::fs::create_dir_all(&wt_repo).unwrap();
        std::fs::create_dir_all(&wt_git).unwrap();
        std::fs::write(wt_repo.join(".git"), format!("gitdir: {}\n", wt_git.display())).unwrap();
        let wt_place = GitPlace {
            checkout_top: wt_repo.clone(),
            git_dir: wt_git.clone(),
            common_dir: root.join("main/.git"),
        };
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &wt_place, true),
            index_sidecar_paths(&depot_base, &wt_git)
        );

        // 4. Trailing slash on `place.git_dir` falls back to canonicalization and matches.
        let trailing_place = GitPlace {
            checkout_top: direct.clone(),
            git_dir: PathBuf::from(format!("{}/", direct.join(".git").display())),
            common_dir: direct.join(".git"),
        };
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &trailing_place, true),
            index_sidecar_paths(&depot_base, &trailing_place.git_dir)
        );

        // 5. Non-canonical parent with `checkout_top_canonical = false` matches canonical path.
        let alias_parent = root.join("alias-parent");
        std::os::unix::fs::symlink(&direct, &alias_parent).unwrap();
        let alias_place = GitPlace {
            checkout_top: alias_parent.clone(),
            git_dir: alias_parent.join(".git"),
            common_dir: alias_parent.join(".git"),
        };
        assert_eq!(
            index_sidecar_paths_for_place(&depot_base, &alias_place, false),
            index_sidecar_paths(&depot_base, &direct_place.git_dir)
        );
    }

    #[test]
    fn symlink_mtime_ns_handles_intra_checkout_dir_and_rejects_escape_or_nested_symlink() {
        let root = crate::testkit::scratch_dir("symlink-dir-mtime");
        let repo = root.join("repo");
        let outside = root.join("outside");
        let brew = repo.join("pkg/brew");
        let nested_dir = brew.join("sub");
        std::fs::create_dir_all(&nested_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let top = std::fs::canonicalize(&repo).unwrap();

        let formula = brew.join("ripgrep-bin.rb");
        let nested_file = nested_dir.join("notes.txt");
        std::fs::write(&formula, b"class Ripgrep\n").unwrap();
        std::fs::write(&nested_file, b"nested\n").unwrap();
        std::fs::write(outside.join("ext.txt"), b"external\n").unwrap();

        let link = top.join("HomebrewFormula");
        std::os::unix::fs::symlink("pkg/brew", &link).unwrap();
        let escape_link = top.join("EscapeDir");
        std::os::unix::fs::symlink(&outside, &escape_link).unwrap();

        let old = SystemTime::now() - Duration::from_secs(120);
        let newer = SystemTime::now() + Duration::from_secs(30);
        let newest = SystemTime::now() + Duration::from_secs(90);
        crate::fsguard::set_mtime_unfollowed(&link, old).unwrap();
        crate::fsguard::set_mtime_unfollowed(&formula, newer).unwrap();
        crate::fsguard::set_mtime_unfollowed(&nested_file, old).unwrap();
        crate::fsguard::set_mtime_unfollowed(&nested_dir, old).unwrap();
        crate::fsguard::set_mtime_unfollowed(&brew, old).unwrap();

        let link_lstat = std::fs::symlink_metadata(&link).unwrap();
        let formula_ns = meta_mtime_ns(&std::fs::symlink_metadata(&formula).unwrap());
        assert_eq!(symlink_mtime_ns(&top, &link, &link_lstat), Some(formula_ns));

        // Nested file mtime inside target dir is folded in.
        crate::fsguard::set_mtime_unfollowed(&nested_file, newest).unwrap();
        let nested_ns = meta_mtime_ns(&std::fs::symlink_metadata(&nested_file).unwrap());
        assert_eq!(symlink_mtime_ns(&top, &link, &link_lstat), Some(nested_ns));

        // Out-of-checkout directory symlink falls back to None.
        let escape_lstat = std::fs::symlink_metadata(&escape_link).unwrap();
        assert_eq!(symlink_mtime_ns(&top, &escape_link, &escape_lstat), None);

        // Nested symlink inside target directory falls back to None.
        let inner_sym = brew.join("inner-sym");
        std::os::unix::fs::symlink("ripgrep-bin.rb", &inner_sym).unwrap();
        assert_eq!(symlink_mtime_ns(&top, &link, &link_lstat), None);
        std::fs::remove_file(&inner_sym).unwrap();

        // Exceeding SYMLINK_DIR_MAX_ENTRIES (64) falls back to None.
        for i in 0..SYMLINK_DIR_MAX_ENTRIES {
            std::fs::write(brew.join(format!("extra-{i}")), b"x").unwrap();
        }
        assert_eq!(symlink_mtime_ns(&top, &link, &link_lstat), None);

        // Exceeding SYMLINK_DIR_MAX_DEPTH (8) falls back to None.
        let mut deep = top.join("deep");
        for i in 0..=SYMLINK_DIR_MAX_DEPTH {
            deep = deep.join(format!("d{i}"));
        }
        std::fs::create_dir_all(&deep).unwrap();
        let deep_link = top.join("DeepLink");
        std::os::unix::fs::symlink("deep", &deep_link).unwrap();
        let deep_lstat = std::fs::symlink_metadata(&deep_link).unwrap();
        assert_eq!(symlink_mtime_ns(&top, &deep_link, &deep_lstat), None);
    }

    #[test]
    fn check_index_overlaps_walk_for_medium_repo_and_detects_untracked() {
        let top = crate::testkit::scratch_dir("index-overlap-medium");
        let depot_base = crate::testkit::scratch_dir("index-overlap-medium-depot");
        let src = top.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let count = OVERLAP_WALK_FROM_COUNT + 5;
        assert!(count < PARALLEL_FROM_COUNT);
        let past = SystemTime::now() - Duration::from_secs(60);
        for i in 0..count {
            let f = src.join(format!("f_{i:03}.rs"));
            std::fs::write(&f, format!("pub const V{i}: usize = {i};\n")).unwrap();
            crate::fsguard::set_mtime_unfollowed(&f, past).unwrap();
        }
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["add", "."]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "medium"]);

        let place = super::super::gitdir::discover(&top).unwrap();
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree = super::super::gitdir::tree_of(&top, &head).unwrap();
        let yard = top.join("target");
        let later = SystemTime::now() + Duration::from_secs(10);

        let (clean_out, _, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert!(matches!(clean_out.verdict, IndexVerdict::Clean { .. }));
        assert!(clean_out.max_tracked_mtime_ns.is_some());

        std::fs::write(top.join("untracked.tmp"), b"dirty\n").unwrap();
        let (dirty_out, _, _) = check_index_inner(Some(&depot_base), &place, &yard, &tree, false, later);
        assert_eq!(dirty_out.verdict, IndexVerdict::Unknown);
    }

    #[test]
    fn walk_is_clean_handles_deep_siblings_empty_dirs_nested_yard_and_ignored_ancestor() {
        let (top, place, _, _) = init_repo_with_gitignore(
            "index-walk-reuse-bufs",
            b"ignored_dir/\n",
            true,
        );
        // Deep tracked branch + sibling tracked branch + empty leaf/mid directories.
        let deep_file = top.join("a/b/c/d/deep.rs");
        let sib_file = top.join("z/mid/sib.rs");
        std::fs::create_dir_all(deep_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(sib_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(top.join("a/empty_mid")).unwrap();
        std::fs::create_dir_all(top.join("empty_top")).unwrap();
        std::fs::write(&deep_file, b"pub fn deep() {}\n").unwrap();
        std::fs::write(&sib_file, b"pub fn sib() {}\n").unwrap();
        super::super::fixture::git(&top, &["add", "a/b/c/d/deep.rs", "z/mid/sib.rs"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "branches"]);
        let head = super::super::gitdir::read_head(&place).unwrap();
        let tree2 = super::super::gitdir::tree_of(&top, &head).unwrap();

        // Nested yard (not a direct child of `top`) with untracked build output is skipped cleanly.
        let nested_yard = top.join("out/nested-target");
        std::fs::create_dir_all(&nested_yard).unwrap();
        std::fs::write(nested_yard.join("artifact.bin"), b"ok\n").unwrap();
        assert!(matches!(check_index(&place, &nested_yard, &tree2), IndexVerdict::Clean { .. }));

        // Ignored ancestor directory with both a subdir and an untracked file is skipped cleanly
        // without corrupting `dir_buf` / `rel_buf` when advancing to sibling branches.
        let ign_sub = top.join("ignored_dir/sub/deeper");
        std::fs::create_dir_all(&ign_sub).unwrap();
        std::fs::write(top.join("ignored_dir/trigger.tmp"), b"ignored\n").unwrap();
        std::fs::write(ign_sub.join("more.tmp"), b"ignored\n").unwrap();
        assert!(matches!(check_index(&place, &nested_yard, &tree2), IndexVerdict::Clean { .. }));

        // Dirty file in sibling branch after popping deep/ignored branches is still caught.
        let dirty_sib = top.join("z/mid/untracked.rs");
        std::fs::write(&dirty_sib, b"dirty\n").unwrap();
        assert_eq!(check_index(&place, &nested_yard, &tree2), IndexVerdict::Unknown);
        std::fs::remove_file(&dirty_sib).unwrap();

        // Dirty file next to nested yard (same parent dir `out/`) is still caught.
        let dirty_beside_yard = top.join("out/stray.txt");
        std::fs::write(&dirty_beside_yard, b"stray\n").unwrap();
        assert_eq!(check_index(&place, &nested_yard, &tree2), IndexVerdict::Unknown);
        std::fs::remove_file(&dirty_beside_yard).unwrap();

        // External yard outside `top` catches untracked `out/nested-target/artifact.bin`, and
        // returns `Clean` once `out/` is removed.
        let ext_yard = crate::testkit::scratch_dir("index-walk-ext-yard");
        assert_eq!(check_index(&place, &ext_yard, &tree2), IndexVerdict::Unknown);
        std::fs::remove_dir_all(top.join("out")).unwrap();
        assert!(matches!(check_index(&place, &ext_yard, &tree2), IndexVerdict::Clean { .. }));
        let _ = std::fs::remove_dir_all(&ext_yard);
    }
}
