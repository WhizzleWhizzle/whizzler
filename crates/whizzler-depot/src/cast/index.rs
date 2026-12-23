//! Git index v2/v3/v4 fast cleanliness check (§11.8.3, Unix only). Answers *clean*,
//! *unknown* (run `git status`) or *never* (do not restore).

use std::collections::HashSet;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::gitdir::{GitPlace, ObjectFormat};
use crate::fsguard::read_capped;

const INDEX_SIGNATURE: &[u8; 4] = b"DIRC";
const INDEX_LIMIT_BYTES: u64 = 1 << 30;
const MODE_FILE: u32 = 0o100644;
const MODE_EXEC: u32 = 0o100755;
const MODE_LINK: u32 = 0o120000;
const FLAG_ASSUME_VALID: u16 = 1 << 15;
const FLAG_EXTENDED: u16 = 1 << 14;
const EXT_SKIP_WORKTREE: u16 = 1 << 14;
const EXT_INTENT_TO_ADD: u16 = 1 << 13;
const PARALLEL_FROM_COUNT: usize = 256;
const HASH_THREADS_COUNT: usize = 16;
const HASH_BATCH_COUNT: usize = 32;

/// The answer of the fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexVerdict {
    Clean { hashed: usize },
    Unknown,
    Never,
}

/// One stage-0 index entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagedRow {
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
pub(crate) fn decode_git_index(bytes: &[u8], format: ObjectFormat) -> Result<Vec<StagedRow>, IndexVerdict> {
    use IndexVerdict::{Never, Unknown};
    let id_len = format.id_bytes();
    if bytes.len() < 12 + id_len || &bytes[..4] != INDEX_SIGNATURE {
        return Err(Unknown);
    }
    let body_end = bytes.len() - id_len;
    let checksum = &bytes[body_end..];
    if checksum.iter().all(|b| *b == 0) || format.hash(&[&bytes[..body_end]]) != checksum {
        return Err(Unknown);
    }
    let version = be32(bytes, 4).ok_or(Unknown)?;
    if !(2..=4).contains(&version) {
        return Err(Unknown);
    }
    let count = be32(bytes, 8).ok_or(Unknown)? as usize;
    let mut at = 12usize;
    let mut entries: Vec<StagedRow> = Vec::with_capacity(count.min(1 << 20));
    let mut previous: Vec<u8> = Vec::new();
    for _ in 0..count {
        let start = at;
        let field = |i: usize| be32(bytes, start + 4 * i).ok_or(Unknown);
        let (ctime_s, ctime_ns, mtime_s, mtime_ns) = (field(0)?, field(1)?, field(2)?, field(3)?);
        let (ino, mode, uid, gid, size) = (field(5)?, field(6)?, field(7)?, field(8)?, field(9)?);
        let id = bytes.get(start + 40..start + 40 + id_len).ok_or(Unknown)?.to_vec();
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
        let name = if version == 4 {
            // Prefix compression: varint (bytes to strip from the previous name), then NUL-terminated suffix.
            let mut c = *bytes.get(at).ok_or(Unknown)?;
            at += 1;
            let mut strip = (c & 0x7f) as usize;
            while c & 0x80 != 0 {
                c = *bytes.get(at).ok_or(Unknown)?;
                at += 1;
                strip = strip.checked_add(1).ok_or(Unknown)?.checked_mul(128).ok_or(Unknown)? + (c & 0x7f) as usize;
            }
            if strip > previous.len() {
                return Err(Unknown);
            }
            let nul = bytes.get(at..body_end).ok_or(Unknown)?.iter().position(|b| *b == 0).ok_or(Unknown)?;
            let mut name = previous[..previous.len() - strip].to_vec();
            name.extend_from_slice(&bytes[at..at + nul]);
            at += nul + 1;
            name
        } else {
            let nul = bytes.get(at..body_end).ok_or(Unknown)?.iter().position(|b| *b == 0).ok_or(Unknown)?;
            let name = bytes[at..at + nul].to_vec();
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
        if !entries.is_empty() && name <= previous {
            return Err(Unknown);
        }
        previous = name.clone();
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

enum Node {
    Blob { mode: u32, id: Vec<u8> },
    Tree(Vec<(Vec<u8>, Node)>),
}

/// The root tree id Git would write for these entries.
pub(crate) fn tree_id_of(entries: &[StagedRow], format: ObjectFormat) -> Option<Vec<u8>> {
    let mut root: Vec<(Vec<u8>, Node)> = Vec::new();
    for entry in entries {
        let parts: Vec<&[u8]> = entry.name.split(|b| *b == b'/').collect();
        let mut level = &mut root;
        for (i, part) in parts.iter().enumerate() {
            let last = i + 1 == parts.len();
            let pos = level.iter().position(|(n, _)| n.as_slice() == *part);
            if last {
                if pos.is_some() {
                    return None;
                }
                level.push((part.to_vec(), Node::Blob { mode: entry.mode, id: entry.id.clone() }));
            } else {
                let idx = match pos {
                    Some(idx) => idx,
                    None => {
                        level.push((part.to_vec(), Node::Tree(Vec::new())));
                        level.len() - 1
                    }
                };
                level = match &mut level[idx].1 {
                    Node::Tree(children) => children,
                    Node::Blob { .. } => return None,
                };
            }
        }
    }
    Some(hash_tree(&mut root, format))
}

fn hash_tree(children: &mut [(Vec<u8>, Node)], format: ObjectFormat) -> Vec<u8> {
    // Git orders tree entries as if directory names ended with '/'.
    let sort_key = |(name, node): &(Vec<u8>, Node)| {
        let mut k = name.clone();
        if matches!(node, Node::Tree(_)) {
            k.push(b'/');
        }
        k
    };
    children.sort_by_key(sort_key);
    let mut body = Vec::new();
    for (name, node) in children.iter_mut() {
        let (mode, id) = match node {
            Node::Blob { mode, id } => (format!("{mode:o}"), id.clone()),
            Node::Tree(grand) => ("40000".to_string(), hash_tree(grand, format)),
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

fn hex_of(bytes: &[u8]) -> String {
    wz_runtime::conductor::sha256::hex(bytes)
}

/// The whole fast path: parse, compare the tree, check every entry, walk the tree.
pub(crate) fn check_index(place: &GitPlace, yard: &Path, expected_tree: &str) -> IndexVerdict {
    let index_path = place.git_dir.join("index");
    let Ok(mut file) = crate::fsguard::open_unfollowed(&index_path) else { return IndexVerdict::Unknown };
    let Ok(meta) = file.metadata() else { return IndexVerdict::Unknown };
    if !meta.is_file() {
        return IndexVerdict::Unknown;
    }
    let Ok(bytes) = read_capped(&mut file, INDEX_LIMIT_BYTES) else { return IndexVerdict::Unknown };
    let format = super::gitdir::object_format(place);
    let entries = match decode_git_index(&bytes, format) {
        Ok(entries) => entries,
        Err(verdict) => return verdict,
    };
    match tree_id_of(&entries, format) {
        Some(id) if hex_of(&id) == expected_tree => {}
        _ => return IndexVerdict::Unknown,
    }
    let index_mtime = meta.mtime();
    let tracked: HashSet<&[u8]> = entries.iter().map(|e| e.name.as_slice()).collect();
    if !walk_is_clean(&place.checkout_top, yard, &tracked) {
        return IndexVerdict::Unknown;
    }
    match check_entries(&place.checkout_top, &entries, index_mtime, format) {
        Some(hashed) => IndexVerdict::Clean { hashed },
        None => IndexVerdict::Unknown,
    }
}

/// Checks every entry against the work tree; `None` on the first mismatch.
fn check_entries(top: &Path, entries: &[StagedRow], index_mtime: i64, format: ObjectFormat) -> Option<usize> {
    let hashed = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let check = |entry: &StagedRow| match entry_matches(top, entry, index_mtime, format) {
        Some(true) => {
            hashed.fetch_add(1, Ordering::Relaxed);
        }
        Some(false) => {}
        None => failed.store(true, Ordering::Relaxed),
    };
    if entries.len() < PARALLEL_FROM_COUNT {
        for entry in entries {
            check(entry);
            if failed.load(Ordering::Relaxed) {
                return None;
            }
        }
    } else {
        let cursor = AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(HASH_THREADS_COUNT);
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
fn entry_matches(top: &Path, entry: &StagedRow, index_mtime: i64, format: ObjectFormat) -> Option<bool> {
    let path = top.join(std::ffi::OsStr::from_bytes(&entry.name));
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
fn walk_is_clean(top: &Path, yard: &Path, tracked: &HashSet<&[u8]>) -> bool {
    let mut stack: Vec<(std::path::PathBuf, Vec<u8>)> = vec![(top.to_path_buf(), Vec::new())];
    while let Some((dir, rel)) = stack.pop() {
        let Ok(listing) = std::fs::read_dir(&dir) else { return false };
        for entry in listing {
            let Ok(entry) = entry else { return false };
            let name = entry.file_name();
            let path = entry.path();
            if rel.is_empty() && name == ".git" {
                continue;
            }
            if name.as_bytes().eq_ignore_ascii_case(b".git") {
                return false;
            }
            if path == yard {
                continue;
            }
            let mut child = rel.clone();
            if !child.is_empty() {
                child.push(b'/');
            }
            child.extend_from_slice(name.as_bytes());
            let Ok(kind) = entry.file_type() else { return false };
            if kind.is_dir() {
                stack.push((path, child));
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

    /// Builds a v2/v3/v4 index for tests from (name, mode, id, stat) tuples.
    pub(crate) fn build_index(version: u32, entries: &[StagedRow], flags_for: &dyn Fn(usize) -> (u16, Option<u16>), extensions: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = b"DIRC".to_vec();
        out.extend_from_slice(&version.to_be_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        let mut previous: Vec<u8> = Vec::new();
        for (i, e) in entries.iter().enumerate() {
            let start = out.len();
            for v in [e.ctime_s, e.ctime_ns, e.mtime_s, e.mtime_ns, 0, e.ino, e.mode, e.uid, e.gid, e.size] {
                out.extend_from_slice(&v.to_be_bytes());
            }
            out.extend_from_slice(&e.id);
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
                let common = previous.iter().zip(&e.name).take_while(|(a, b)| a == b).count();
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
            previous = e.name.clone();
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

    pub(crate) fn entry(name: &str, mode: u32, content: &[u8]) -> StagedRow {
        let header = format!("blob {}\0", content.len());
        StagedRow {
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
        for version in [2, 3, 4] {
            let bytes = build_index(version, &entries, &plain, &[(b"TREE", vec![1, 2, 3])]);
            assert_eq!(decode_git_index(&bytes, ObjectFormat::Sha1).unwrap(), entries, "v{version}");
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
    fn index_flags_never_and_mandatory_extensions_unknown() {
        let entries = vec![entry("a", MODE_FILE, b"a"), entry("b", MODE_FILE, b"b")];
        let assume = build_index(2, &entries, &|i| if i == 1 { (FLAG_ASSUME_VALID, None) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&assume, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let staged = build_index(2, &entries, &|i| if i == 0 { (0x1000, None) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&staged, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let skip = build_index(3, &entries, &|i| if i == 0 { (0, Some(EXT_SKIP_WORKTREE)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&skip, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let ita = build_index(3, &entries, &|i| if i == 0 { (0, Some(EXT_INTENT_TO_ADD)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&ita, ObjectFormat::Sha1), Err(IndexVerdict::Never));
        let odd_ext = build_index(3, &entries, &|i| if i == 0 { (0, Some(0x0001)) } else { (0, None) }, &[]);
        assert_eq!(decode_git_index(&odd_ext, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        let split = build_index(2, &entries, &plain, &[(b"link", vec![0; 20])]);
        assert_eq!(decode_git_index(&split, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        let sparse = build_index(2, &entries, &plain, &[(b"sdir", vec![])]);
        assert_eq!(decode_git_index(&sparse, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
    }

    #[test]
    fn index_rejects_unsorted_unsafe_and_gitlinks() {
        let unsorted = vec![entry("b", MODE_FILE, b"b"), entry("a", MODE_FILE, b"a")];
        assert_eq!(decode_git_index(&build_index(2, &unsorted, &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        for bad in ["a/../b", "./a", "a//b", ".git/config", "x/.GIT/y"] {
            let e = vec![entry(bad, MODE_FILE, b"x")];
            assert_eq!(decode_git_index(&build_index(2, &e, &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown), "{bad}");
        }
        let gitlink = vec![entry("sub", 0o160000, b"")];
        assert_eq!(decode_git_index(&build_index(2, &gitlink, &plain, &[]), ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
        // Declared name length that disagrees with the name.
        let mut bytes = build_index(2, &[entry("abc", MODE_FILE, b"x")], &plain, &[]);
        let flags_at = 12 + 40 + 20;
        bytes[flags_at + 1] = 2;
        let body_end = bytes.len() - 20;
        let sum = ObjectFormat::Sha1.hash(&[&bytes[..body_end]]);
        bytes[body_end..].copy_from_slice(&sum);
        assert_eq!(decode_git_index(&bytes, ObjectFormat::Sha1), Err(IndexVerdict::Unknown));
    }

    #[test]
    fn index_tree_id_matches_git_for_known_trees() {
        // A one-file tree, checked against `git write-tree`.
        let one = vec![entry("a", MODE_FILE, b"hello\n")];
        assert_eq!(hex_of(&tree_id_of(&one, ObjectFormat::Sha1).unwrap()), "0976950c1fdbcb52435a433913017bf044b3a58f");
        // An empty index is the empty tree.
        assert_eq!(hex_of(&tree_id_of(&[], ObjectFormat::Sha1).unwrap()), "4b825dc642cb6eb9a060e54bf8d69288fbee4904");
        let clash = vec![entry("a", MODE_FILE, b"x"), entry("a/b", MODE_FILE, b"y")];
        assert!(tree_id_of(&clash, ObjectFormat::Sha1).is_none());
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
}
