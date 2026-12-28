//! Objects (§11.4, D3.3, D3.4): put a file, bytes or a plugin-facing file; read with
//! the lookup order bare → squeezed → upstream; upstream read-through.

use std::fs::Metadata;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;
use wz_runtime::conductor::sha256::Sha256;

use crate::cow::{
    clones_switched_off, is_cross_device, reflink_or_fail, wants_hard_link, wants_readonly_dep_hard_link,
    CloneCapability, Duplication,
};
use crate::fault::{DepotError, DepotResult, IntegrityFault};
use crate::fsguard::{
    chmod_path, has_exec_bit, mint_owner_file, open_regular_unfollowed, open_unfollowed, read_capped,
    refresh_mtime_if_unshared, replace_file_moving_locked_aside,
};
use crate::hexkey::{digest_file, digest_reader, hash_of_bytes, HexKey, STREAM_CHUNK_BYTES};
use crate::layout::{sharded_path, Depot, AREA_BARE, AREA_SQUEEZED};
use crate::notices::note_exdev;
use crate::relay::{routes, Fetched, Upstream, OBJECT_FETCH_CAP_BYTES};
use crate::squeeze::{
    squeeze_bytes, unsqueeze_bytes, OBJECT_DECODE_LIMIT_BYTES, PACK_MIN_BYTES, PACK_SAVING_MIN_BYTES,
    SQUEEZE_HEADER_BYTES,
};

/// `WHIZZLER_STORE_PACK`: default-on LZ4 packing switch (Unix and Windows).
pub(crate) const ENV_STORE_PACK: &str = "WHIZZLER_STORE_PACK";

const OBJECT_MODE: u32 = 0o444;
const OBJECT_EXEC_MODE: u32 = 0o555;

/// The form an object was found or stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectForm {
    Bare,
    Squeezed,
}

/// What `put_file` did.
#[derive(Clone, Debug)]
pub struct PutReceipt {
    pub key: HexKey,
    pub size: u64,
    pub form: ObjectForm,
    pub method: Duplication,
    pub reused: bool,
}

/// Packing is on by default on Unix and Windows (non-CoW filesystems such as ext4 and NTFS).
pub(crate) fn packing_enabled() -> bool {
    cfg!(any(unix, windows)) && default_on_flag_is_on(std::env::var_os(ENV_STORE_PACK).as_deref())
}

/// Streaming multi-needle substring detector that preserves matches straddling chunk
/// boundaries without buffering the whole file in memory.
struct NeedleScanner<'a> {
    finders: Vec<memchr::memmem::Finder<'a>>,
    overlap: usize,
    tail: Vec<u8>,
    boundary: Vec<u8>,
}

impl<'a> NeedleScanner<'a> {
    fn new(needles: &'a [&'a [u8]]) -> Self {
        let finders: Vec<_> = needles
            .iter()
            .copied()
            .filter(|n| !n.is_empty())
            .map(memchr::memmem::Finder::new)
            .collect();
        let max_len = needles
            .iter()
            .map(|n| n.len())
            .max()
            .unwrap_or(0);
        let overlap = max_len.saturating_sub(1);
        Self {
            finders,
            overlap,
            tail: Vec::with_capacity(overlap),
            boundary: Vec::with_capacity(overlap.saturating_mul(2)),
        }
    }

    /// Returns `true` if any needle matches within `chunk` or across the previous chunk's tail.
    fn feed(&mut self, chunk: &[u8]) -> bool {
        if self.finders.is_empty() || chunk.is_empty() {
            return false;
        }
        if !self.tail.is_empty() {
            let take = chunk.len().min(self.overlap);
            self.boundary.clear();
            self.boundary.extend_from_slice(&self.tail);
            self.boundary.extend_from_slice(&chunk[..take]);
            if self.finders.iter().any(|f| f.find(&self.boundary).is_some()) {
                return true;
            }
        }
        if self.finders.iter().any(|f| f.find(chunk).is_some()) {
            return true;
        }
        if self.overlap > 0 {
            if chunk.len() >= self.overlap {
                self.tail.clear();
                self.tail.extend_from_slice(&chunk[chunk.len() - self.overlap..]);
            } else {
                let total = self.tail.len() + chunk.len();
                if total > self.overlap {
                    self.tail.drain(..total - self.overlap);
                }
                self.tail.extend_from_slice(chunk);
            }
        }
        false
    }
}

/// Sets permission bits directly on an open file descriptor (no-op off Unix),
/// avoiding a redundant path-walk `chmod` syscall after staging.
#[cfg(unix)]
fn fchmod_file(file: &std::fs::File, mode: u32) -> io::Result<()> {
    let bits = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(mode);
    file.set_permissions(bits)
}

#[cfg(not(unix))]
fn fchmod_file(_file: &std::fs::File, _mode: u32) -> io::Result<()> {
    Ok(())
}

/// Streams a regular file (unfollowed) once through SHA-256 and an optional needle check.
/// Returns the still-open file descriptor so callers can `fchmod` without a path walk.
/// When `reject_if_dirty` is true, returns `Ok(None)` immediately on the first match.
/// Otherwise continues hashing to completion and returns `Ok(Some((file, key, size, clean)))`.
fn digest_file_checked(
    path: &Path,
    forbidden: &[&[u8]],
    reject_if_dirty: bool,
) -> io::Result<Option<(std::fs::File, HexKey, u64, bool)>> {
    let (mut file, _meta) = open_regular_unfollowed(path)?;
    let mut hasher = Sha256::new();
    let mut scanner = NeedleScanner::new(forbidden);
    let mut dirty = false;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let chunk = &buf[..n];
        if !dirty && scanner.feed(chunk) {
            if reject_if_dirty {
                return Ok(None);
            }
            dirty = true;
        }
        hasher.update(chunk);
        total += n as u64;
    }
    Ok(Some((file, HexKey::from_digest(&hasher.finish()), total, !dirty)))
}

/// Copies `input` into `output` in a single streaming pass while hashing and scanning for
/// forbidden needles. When `reject_if_dirty` is true, returns `Ok(None)` immediately on
/// the first match; otherwise finishes copying/hashing and returns `Ok(Some((key, size, clean)))`.
fn pump_and_hash_checked(
    input: &mut dyn Read,
    output: &mut dyn Write,
    forbidden: &[&[u8]],
    reject_if_dirty: bool,
) -> io::Result<Option<(HexKey, u64, bool)>> {
    let mut hasher = Sha256::new();
    let mut scanner = NeedleScanner::new(forbidden);
    let mut dirty = false;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let chunk = &buf[..n];
        if !dirty && scanner.feed(chunk) {
            if reject_if_dirty {
                return Ok(None);
            }
            dirty = true;
        }
        hasher.update(chunk);
        output.write_all(chunk)?;
        total += n as u64;
    }
    output.flush()?;
    Ok(Some((HexKey::from_digest(&hasher.finish()), total, !dirty)))
}

impl Depot {
    /// §11.4.2. The caller's hash is checked; a mismatch publishes nothing.
    pub fn put_file(&self, path: &Path, expected: &HexKey) -> DepotResult<PutReceipt> {
        self.absorb_path(path, expected, false)
    }

    /// Single-pass file ingest that computes the SHA-256 digest while storing (avoiding
    /// double-hashing on store). Preserves `O_NOFOLLOW`, regular-file checks, reflinks /
    /// macOS hard-links, packing, permissions (`0o444`/`0o555`), and cleanup on error.
    pub fn put_file_digest(&self, path: &Path) -> DepotResult<PutReceipt> {
        match self.absorb_path_digest(path, &[], true, false)? {
            Some((receipt, _)) => Ok(receipt),
            None => unreachable!("empty forbidden needle list never rejects"),
        }
    }

    /// Like [`Depot::put_file_digest`], but also rejects the file during the same single
    /// read/hash pass if any non-empty slice in `forbidden` appears in its bytes.
    /// Returns `Ok(None)` without publishing anything when a forbidden needle matches.
    pub fn put_file_digest_if_clean(&self, path: &Path, forbidden: &[&[u8]]) -> DepotResult<Option<PutReceipt>> {
        self.absorb_path_digest(path, forbidden, true, false).map(|opt| opt.map(|(receipt, _)| receipt))
    }

    /// Like [`Depot::put_file_digest`], but takes ownership of an already-staged regular
    /// file inside `<depot>/ed1/dock/` so bare ingestion (such as Windows NTFS async
    /// shelving) hashes it once and renames it directly into `ed1/bare/<shard>/<key>`
    /// with zero second file write.
    ///
    /// On success, the file at `path` is moved into `bare/` (or removed on dedup hit).
    /// Preserves ReFS/APFS/Btrfs reflink, hard-link, and Unix LZ4-pack paths cleanly, and
    /// falls back to non-consuming copy if `path` is outside `<depot>/ed1/dock/`.
    pub fn put_staged_file_digest(&self, path: &Path) -> DepotResult<PutReceipt> {
        match self.absorb_path_digest(path, &[], true, true)? {
            Some((receipt, _)) => Ok(receipt),
            None => unreachable!("empty forbidden needle list never rejects"),
        }
    }

    /// Like [`Depot::put_staged_file_digest`], but also rejects the file during the same
    /// single read/hash pass if any non-empty slice in `forbidden` appears in its bytes.
    /// Returns `Ok(None)` without publishing anything when a forbidden needle matches.
    pub fn put_staged_file_digest_if_clean(&self, path: &Path, forbidden: &[&[u8]]) -> DepotResult<Option<PutReceipt>> {
        self.absorb_path_digest(path, forbidden, true, true).map(|opt| opt.map(|(receipt, _)| receipt))
    }

    /// Like [`Depot::put_file_digest`], but also checks whether any non-empty slice in
    /// `forbidden` appears in the file during the same single clone/read/hash pass.
    /// Always stores the file and returns `(receipt, clean)` where `clean` is `true`
    /// when no forbidden needle matched.
    pub fn put_file_digest_with_clean_check(&self, path: &Path, forbidden: &[&[u8]]) -> DepotResult<(PutReceipt, bool)> {
        match self.absorb_path_digest(path, forbidden, false, false)? {
            Some(pair) => Ok(pair),
            None => unreachable!("reject_if_dirty=false never rejects"),
        }
    }

    /// Single-pass byte-slice ingest that hashes `bytes` once, reuses any existing intact
    /// bare/packed object, or stages and publishes a new object with `0o555`/`0o444` mode.
    pub fn put_bytes_digest(&self, bytes: &[u8], executable: bool) -> DepotResult<PutReceipt> {
        let pack_when_no_clone = packing_enabled() && clones_switched_off();
        self.ingest_bytes_digest(bytes, executable, pack_when_no_clone)
    }

    /// §12.10 dedicated path: always leaves a bare copy (decodes an existing squeezed one if needed).
    pub fn put_file_for_plugin(&self, path: &Path, expected: &HexKey) -> DepotResult<PutReceipt> {
        self.absorb_path(path, expected, true)
    }

    /// §11.4.3 bytes: skip the write when an identical bare object exists.
    pub fn put_bytes(&self, bytes: &[u8]) -> DepotResult<HexKey> {
        let key = hash_of_bytes(bytes);
        self.ready_dir(&[AREA_BARE, key.shard()])?;
        let bare = self.bare_path(&key);
        if self.check_bare(&key, Some(bytes.len() as u64)).is_ok() {
            let _ = refresh_mtime_if_unshared(&bare);
            return Ok(key);
        }
        self.publish_bytes(bytes, &key, "ingest")?;
        Ok(key)
    }

    /// Whole-object read: bare → squeezed → upstream; full SHA-256 always.
    pub fn read_object(&self, key: &HexKey, size: Option<u64>) -> DepotResult<Vec<u8>> {
        match self.read_local_object(key, size) {
            Err(DepotError::Absent) => {}
            Err(e) => {
                if matches!(e, DepotError::Integrity { .. }) && self.verify_reads() {
                    self.quarantine_damaged(key);
                }
                return Err(e);
            }
            Ok(bytes) => return Ok(bytes),
        }
        let bytes = self.fetch_upstream_object(key, size)?;
        // A failed local write never fails the read.
        let _ = self.publish_bytes(&bytes, key, "fetch");
        Ok(bytes)
    }

    pub fn bare_path(&self, key: &HexKey) -> PathBuf {
        sharded_path(&self.base(), AREA_BARE, key)
    }

    pub fn squeezed_path(&self, key: &HexKey) -> PathBuf {
        sharded_path(&self.base(), AREA_SQUEEZED, key)
    }

    /// Regular file of that size, no-follow.
    pub fn holds_bare(&self, key: &HexKey, size: u64) -> bool {
        matches!(self.seek_dir(&[AREA_BARE, key.shard()]), Ok(Some(_)))
            && std::fs::symlink_metadata(self.bare_path(key)).is_ok_and(|m| m.is_file() && m.len() == size)
    }

    // ----- reading ---------------------------------------------------------------------

    /// Local plain, then local squeezed. Never consults the upstream, never quarantines.
    pub(crate) fn read_local_object(&self, key: &HexKey, size: Option<u64>) -> DepotResult<Vec<u8>> {
        match self.read_bare(key, size) {
            Err(DepotError::Absent) => {}
            other => return other,
        }
        self.check_squeezed(key, size)
    }

    /// Reads and verifies the bare object.
    pub(crate) fn read_bare(&self, key: &HexKey, size: Option<u64>) -> DepotResult<Vec<u8>> {
        let (mut file, path, len) = self.open_object(AREA_BARE, key, size)?;
        let bytes = read_capped(&mut file, len).map_err(|e| DepotError::io("read", &path, e))?;
        if bytes.len() as u64 != len {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongSize { expected: len, found: bytes.len() as u64 }));
        }
        if hash_of_bytes(&bytes) != *key {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongHash));
        }
        Ok(bytes)
    }

    /// Streams the bare object through SHA-256 without keeping it. Returns its size.
    pub(crate) fn check_bare(&self, key: &HexKey, size: Option<u64>) -> DepotResult<u64> {
        let (file, path, len) = self.open_object(AREA_BARE, key, size)?;
        let (found, n) = digest_reader(&mut file.take(len.saturating_add(1))).map_err(|e| DepotError::io("read", &path, e))?;
        if n != len {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongSize { expected: len, found: n }));
        }
        if found != *key {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongHash));
        }
        Ok(len)
    }

    /// Reads, decodes and verifies the squeezed object.
    pub(crate) fn check_squeezed(&self, key: &HexKey, size: Option<u64>) -> DepotResult<Vec<u8>> {
        let (mut file, path, len) = self.open_object(AREA_SQUEEZED, key, None)?;
        if len > OBJECT_DECODE_LIMIT_BYTES + SQUEEZE_HEADER_BYTES as u64 {
            return Err(DepotError::integrity(&path, IntegrityFault::Undecodable("packed file too large")));
        }
        let packed = read_capped(&mut file, len).map_err(|e| DepotError::io("read", &path, e))?;
        unsqueeze_bytes(&packed, size, key).map_err(|fault| DepotError::integrity(&path, fault))
    }

    /// Opens an object slot: missing → `Absent`; symlink/FIFO/device/dir → `NotRegular`;
    /// a known size that differs → `WrongSize`.
    fn open_object(&self, area: &str, key: &HexKey, size: Option<u64>) -> DepotResult<(std::fs::File, PathBuf, u64)> {
        if self.seek_dir(&[area, key.shard()])?.is_none() {
            return Err(DepotError::Absent);
        }
        let path = sharded_path(&self.base(), area, key);
        let file = match open_unfollowed(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(DepotError::Absent),
            #[cfg(unix)]
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
            }
            Err(e) => return Err(DepotError::io("open", &path, e)),
        };
        let meta = file.metadata().map_err(|e| DepotError::io("inspect", &path, e))?;
        if !meta.is_file() {
            return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
        }
        if let Some(expected) = size
            && expected != meta.len()
        {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongSize { expected, found: meta.len() }));
        }
        Ok((file, path, meta.len()))
    }

    /// Fetches from the configured upstream and verifies by size and SHA-256.
    fn fetch_upstream_object(&self, key: &HexKey, size: Option<u64>) -> DepotResult<Vec<u8>> {
        let bytes = match self.upstream() {
            None => return Err(DepotError::Absent),
            Some(Upstream::Depot(other)) => match other.read_local_object(key, size) {
                Ok(bytes) => bytes,
                Err(DepotError::Absent) => return Err(DepotError::Absent),
                Err(e) => return Err(DepotError::Upstream(e.to_string())),
            },
            Some(Upstream::Http(mirror)) => {
                match mirror.get(&routes::object_route(AREA_BARE, key), OBJECT_FETCH_CAP_BYTES) {
                    Ok(Fetched::Body(body)) => body,
                    Ok(Fetched::NotFound) => {
                        match mirror.get(&routes::object_route(AREA_SQUEEZED, key), OBJECT_FETCH_CAP_BYTES) {
                            Ok(Fetched::Body(packed)) => unsqueeze_bytes(&packed, size, key)
                                .map_err(|fault| DepotError::Upstream(format!("object {key}: {fault}")))?,
                            Ok(Fetched::NotFound) => return Err(DepotError::Absent),
                            Err(e) => return Err(DepotError::Upstream(e)),
                        }
                    }
                    Err(e) => return Err(DepotError::Upstream(e)),
                }
            }
        };
        if let Some(expected) = size
            && expected != bytes.len() as u64
        {
            return Err(DepotError::Upstream(format!("object {key} has the wrong size")));
        }
        if hash_of_bytes(&bytes) != *key {
            return Err(DepotError::Upstream(format!("object {key} does not match its name")));
        }
        Ok(bytes)
    }

    // ----- writing ---------------------------------------------------------------------

    fn absorb_path(&self, path: &Path, expected: &HexKey, plugin: bool) -> DepotResult<PutReceipt> {
        let src_meta = std::fs::symlink_metadata(path).map_err(|e| DepotError::io("inspect", path, e))?;
        if !src_meta.is_file() {
            return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
        }
        let size = src_meta.len();
        self.ready_dir(&[AREA_BARE, expected.shard()])?;
        let bare = self.bare_path(expected);
        let receipt = |form, method, reused| PutReceipt { key: *expected, size, form, method, reused };

        // The caller's hash is never trusted (§11.4.2): before anything is reused or
        // re-cloned over the caller's file, its bytes must hash to `expected`. Writing a
        // new object verifies the staged copy instead (step 3).
        let holds_bare = std::fs::symlink_metadata(&bare).is_ok_and(|m| m.is_file());
        let holds_packed = !plugin && std::fs::symlink_metadata(self.squeezed_path(expected)).is_ok_and(|m| m.is_file());
        if holds_bare || holds_packed {
            self.vouch_for_caller(path, expected, size)?;
        }
        // 1. Reuse an existing plain object.
        if holds_bare {
            if self.reclone_caller(path, &src_meta, expected) {
                let _ = refresh_mtime_if_unshared(&bare);
                return Ok(receipt(ObjectForm::Bare, Duplication::Cloned, true));
            }
            match self.check_bare(expected, Some(size)) {
                Ok(_) => {
                    let _ = refresh_mtime_if_unshared(&bare);
                    return Ok(receipt(ObjectForm::Bare, Duplication::Copied, true));
                }
                Err(DepotError::Integrity { .. }) | Err(DepotError::Absent) => {} // self-heal below
                Err(e) => return Err(e),
            }
        }
        // 2. Reuse an existing packed object (never for the plugin).
        if !plugin && self.check_squeezed(expected, Some(size)).is_ok() {
            let _ = refresh_mtime_if_unshared(&self.squeezed_path(expected));
            return Ok(receipt(ObjectForm::Squeezed, Duplication::Copied, true));
        }
        // 3. Write a new object.
        let (depot_dev, known_cap) = self.depot_dev_and_clone_cap(path, &src_meta);
        let leaf = path.file_name().unwrap_or_default();
        let executable = has_exec_bit(&src_meta);
        let wants_hl = wants_hard_link(leaf, executable);
        let wants_ro_hl = wants_readonly_dep_hard_link(leaf, executable);
        let packable = (PACK_MIN_BYTES..=OBJECT_DECODE_LIMIT_BYTES).contains(&size);
        let pack_ro_skip = wants_ro_hl && known_cap == Some(CloneCapability::Unsupported);
        if !plugin && !wants_hl && !pack_ro_skip && packing_enabled() && packable && matches!(known_cap, Some(cap) if cap != CloneCapability::Works) {
            return self.ingest_packed(path, expected, size);
        }
        let staging = self.dock_path("ingest")?;
        let mut method = None;
        if wants_hl && std::fs::hard_link(path, &staging).is_ok() {
            method = Some(Duplication::HardLinked);
        }
        let method = match method {
            Some(m) => m,
            None => {
                let (cap, cloned) = match known_cap {
                    Some(cap) => (cap, false),
                    None => self.probe_or_clone_into_dock(path, &src_meta, &staging, depot_dev),
                };
                if cloned {
                    Duplication::Cloned
                } else if wants_ro_hl && cap == CloneCapability::Unsupported && std::fs::hard_link(path, &staging).is_ok() {
                    Duplication::HardLinked
                } else if !plugin && packing_enabled() && packable && cap != CloneCapability::Works {
                    let _ = std::fs::remove_file(&staging);
                    return self.ingest_packed(path, expected, size);
                } else {
                    match self.copy_into_dock(path, &staging, cap) {
                        Ok(m) => m,
                        Err(e) => {
                            let _ = std::fs::remove_file(&staging);
                            return Err(DepotError::io("stage", path, e));
                        }
                    }
                }
            }
        };
        let verified = digest_file(&staging);
        match verified {
            Ok((found, _)) if found == *expected => {}
            Ok(_) => {
                let _ = std::fs::remove_file(&staging);
                return Err(DepotError::integrity(path, IntegrityFault::WrongHash));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&staging);
                return Err(DepotError::io("verify", path, e));
            }
        }
        let mode = if executable || (method == Duplication::HardLinked && wants_hl) { OBJECT_EXEC_MODE } else { OBJECT_MODE };
        if let Err(e) = chmod_path(&staging, mode) {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("protect", &staging, e));
        }
        let reused = self.publish_staged(&staging, expected, AREA_BARE)?;
        Ok(receipt(ObjectForm::Bare, method, reused))
    }

    /// Hashes the caller's file and refuses it unless it is exactly `expected`
    /// (`size` bytes). Nothing is written either way.
    fn vouch_for_caller(&self, path: &Path, expected: &HexKey, size: u64) -> DepotResult<()> {
        let (found, len) = digest_file(path).map_err(|e| DepotError::io("verify", path, e))?;
        if len != size {
            return Err(DepotError::integrity(path, IntegrityFault::WrongSize { expected: size, found: len }));
        }
        if found != *expected {
            return Err(DepotError::integrity(path, IntegrityFault::WrongHash));
        }
        Ok(())
    }

    /// Packs a file (re-hashed while read); kept only if it saves ≥ 4 KiB, else plain.
    fn ingest_packed(&self, path: &Path, expected: &HexKey, size: u64) -> DepotResult<PutReceipt> {
        let mut file = open_unfollowed(path).map_err(|e| DepotError::io("open", path, e))?;
        let raw = read_capped(&mut file, size).map_err(|e| DepotError::io("read", path, e))?;
        if hash_of_bytes(&raw) != *expected {
            return Err(DepotError::integrity(path, IntegrityFault::WrongHash));
        }
        let packed = squeeze_bytes(&raw);
        let saved = (raw.len() as u64).saturating_sub(packed.len() as u64);
        if saved < PACK_SAVING_MIN_BYTES {
            let reused = self.publish_bytes(&raw, expected, "ingest")?;
            return Ok(PutReceipt { key: *expected, size, form: ObjectForm::Bare, method: Duplication::Copied, reused });
        }
        self.ready_dir(&[AREA_SQUEEZED, expected.shard()])?;
        let staging = self.dock_path("squeeze")?;
        self.write_staging(&staging, &packed)?;
        let reused = self.publish_staged(&staging, expected, AREA_SQUEEZED)?;
        Ok(PutReceipt { key: *expected, size, form: ObjectForm::Squeezed, method: Duplication::Copied, reused })
    }

    fn absorb_packed_digest(
        &self,
        path: &Path,
        executable: bool,
        forbidden: &[&[u8]],
        reject_if_dirty: bool,
    ) -> DepotResult<Option<(PutReceipt, bool)>> {
        let (mut file, meta) = open_regular_unfollowed(path).map_err(|e| match e {
            #[cfg(unix)]
            e if e.raw_os_error() == Some(libc::ELOOP) => DepotError::integrity(path, IntegrityFault::NotRegular),
            e if e.kind() == io::ErrorKind::InvalidInput => DepotError::integrity(path, IntegrityFault::NotRegular),
            e => DepotError::io("open", path, e),
        })?;
        let raw = read_capped(&mut file, meta.len()).map_err(|e| DepotError::io("read", path, e))?;
        let clean = if !forbidden.is_empty() {
            let mut scanner = NeedleScanner::new(forbidden);
            !scanner.feed(&raw)
        } else {
            true
        };
        if !clean && reject_if_dirty {
            return Ok(None);
        }
        self.ingest_bytes_digest(&raw, executable, true).map(|receipt| Some((receipt, clean)))
    }

    /// True when `path` is an unshared regular file residing inside `<depot>/ed1/dock/` on
    /// the same filesystem/volume as the depot, so bare ingestion may publish it directly
    /// into `ed1/bare/<shard>/<key>` without writing a second temporary copy.
    fn can_consume_staged(&self, path: &Path, src_meta: &Metadata) -> bool {
        if !src_meta.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if src_meta.nlink() != 1 {
                return false;
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            if src_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return false;
            }
        }
        let dock = self.base().join(crate::layout::AREA_DOCK);
        let in_dock = match path.strip_prefix(&dock) {
            Ok(rest) => {
                rest.components().next().is_some()
                    && rest.components().all(|c| matches!(c, std::path::Component::Normal(_)))
            }
            Err(_) => std::fs::canonicalize(&dock)
                .ok()
                .zip(path.parent().and_then(|p| std::fs::canonicalize(p).ok()))
                .is_some_and(|(canon_dock, canon_parent)| canon_parent.starts_with(&canon_dock)),
        };
        if !in_dock {
            return false;
        }
        #[cfg(any(unix, windows))]
        {
            let Some(depot_dev) = self.cached_depot_dev() else {
                return false;
            };
            #[cfg(unix)]
            let src_dev = {
                use std::os::unix::fs::MetadataExt;
                src_meta.dev()
            };
            #[cfg(windows)]
            let src_dev = match crate::fsguard::device_of_nearest(path) {
                Some(dev) => dev,
                None => return false,
            };
            src_dev == depot_dev
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    /// Single-pass move-in-place ingest for an owned file already staged inside `<depot>/ed1/dock/`.
    /// Streams SHA-256 + needle check once, applies mode bits on the open descriptor (Unix),
    /// drops the handle before rename (required on Windows), and publishes `path` directly
    /// into `ed1/bare/<shard>/<key>` with zero second file write.
    fn consume_staged_bare(
        &self,
        path: &Path,
        executable: bool,
        forbidden: &[&[u8]],
        reject_if_dirty: bool,
    ) -> DepotResult<Option<(PutReceipt, bool)>> {
        self.ensure_claimed()?;
        let mode = if executable { OBJECT_EXEC_MODE } else { OBJECT_MODE };
        let (key, actual_size, clean) = match digest_file_checked(path, forbidden, reject_if_dirty) {
            Ok(Some((file, key, actual_size, clean))) => {
                if let Err(e) = fchmod_file(&file, mode) {
                    return Err(DepotError::io("protect", path, e));
                }
                drop(file);
                (key, actual_size, clean)
            }
            Ok(None) => return Ok(None),
            Err(e) => {
                if matches!(e.kind(), io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput) {
                    return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
                }
                #[cfg(unix)]
                if e.raw_os_error() == Some(libc::ELOOP) {
                    return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
                }
                return Err(DepotError::io("verify", path, e));
            }
        };
        self.ready_dir(&[AREA_BARE, key.shard()])?;
        let reused = self.publish_staged(path, &key, AREA_BARE)?;
        Ok(Some((
            PutReceipt {
                key,
                size: actual_size,
                form: ObjectForm::Bare,
                method: Duplication::Copied,
                reused,
            },
            clean,
        )))
    }

    fn absorb_path_digest(
        &self,
        path: &Path,
        forbidden: &[&[u8]],
        reject_if_dirty: bool,
        consume_staged: bool,
    ) -> DepotResult<Option<(PutReceipt, bool)>> {
        let src_meta = std::fs::symlink_metadata(path).map_err(|e| DepotError::io("inspect", path, e))?;
        if !src_meta.is_file() {
            return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
        }
        let size = src_meta.len();
        let executable = has_exec_bit(&src_meta);
        let leaf = path.file_name().unwrap_or_default();
        let wants_hl = wants_hard_link(leaf, executable);
        let wants_ro_hl = wants_readonly_dep_hard_link(leaf, executable);
        let (depot_dev, known_cap) = self.depot_dev_and_clone_cap(path, &src_meta);
        let packable = (PACK_MIN_BYTES..=OBJECT_DECODE_LIMIT_BYTES).contains(&size);
        let pack_ro_skip = wants_ro_hl && known_cap == Some(CloneCapability::Unsupported);

        // Packed path: read once, check needles, hash once, reuse or LZ4-pack.
        if !wants_hl && !pack_ro_skip && packing_enabled() && packable && matches!(known_cap, Some(cap) if cap != CloneCapability::Works) {
            return self.absorb_packed_digest(path, executable, forbidden, reject_if_dirty);
        }
        // Fast move-in-place for owned dock-staged files when cloning, hard-linking, and
        // LZ4 packing do not apply (e.g. Windows NTFS bare ingest): skips creating a second
        // dock temp file and eliminates 2x write amplification.
        if consume_staged
            && !wants_hl
            && !wants_ro_hl
            && !(packing_enabled() && packable)
            && matches!(known_cap, Some(CloneCapability::Unsupported))
            && self.can_consume_staged(path, &src_meta)
        {
            return self.consume_staged_bare(path, executable, forbidden, reject_if_dirty);
        }

        let staging = self.dock_path("ingest")?;
        let mut linked_method = None;
        if wants_hl && std::fs::hard_link(path, &staging).is_ok() {
            linked_method = Some(Duplication::HardLinked);
        } else {
            let (capability, cloned) = match known_cap {
                Some(cap) => (cap, false),
                None => self.probe_or_clone_into_dock(path, &src_meta, &staging, depot_dev),
            };
            if cloned {
                linked_method = Some(Duplication::Cloned);
            } else if wants_ro_hl && capability == CloneCapability::Unsupported && std::fs::hard_link(path, &staging).is_ok() {
                linked_method = Some(Duplication::HardLinked);
            } else if packing_enabled() && packable && capability != CloneCapability::Works {
                let _ = std::fs::remove_file(&staging);
                return self.absorb_packed_digest(path, executable, forbidden, reject_if_dirty);
            } else if capability == CloneCapability::Works {
                match reflink_or_fail(path, &staging) {
                    Ok(()) => linked_method = Some(Duplication::Cloned),
                    Err(e) => {
                        if is_cross_device(&e) {
                            note_exdev(self);
                        }
                        let _ = std::fs::remove_file(&staging);
                    }
                }
            } else if capability == CloneCapability::CrossDevice {
                note_exdev(self);
            }
        }

        let (key, actual_size, clean, method) = if let Some(method) = linked_method {
            let mode = if executable || (method == Duplication::HardLinked && wants_hl) { OBJECT_EXEC_MODE } else { OBJECT_MODE };
            match digest_file_checked(&staging, forbidden, reject_if_dirty) {
                Ok(Some((file, key, actual_size, clean))) => {
                    if let Err(e) = fchmod_file(&file, mode) {
                        drop(file);
                        let _ = std::fs::remove_file(&staging);
                        return Err(DepotError::io("protect", &staging, e));
                    }
                    drop(file);
                    (key, actual_size, clean, method)
                }
                Ok(None) => {
                    let _ = std::fs::remove_file(&staging);
                    return Ok(None);
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&staging);
                    if matches!(e.kind(), io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput) {
                        return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
                    }
                    #[cfg(unix)]
                    if e.raw_os_error() == Some(libc::ELOOP) {
                        return Err(DepotError::integrity(path, IntegrityFault::NotRegular));
                    }
                    return Err(DepotError::io("verify", path, e));
                }
            }
        } else if consume_staged && self.can_consume_staged(path, &src_meta) {
            let _ = std::fs::remove_file(&staging);
            return self.consume_staged_bare(path, executable, forbidden, reject_if_dirty);
        } else {
            // Single-pass copy + hash + needle check into staging, skipping `fcntl`
            // flags toggling on the source and redundant `fchmod` + path `chmod` on staging.
            let (mut input, _meta) = open_regular_unfollowed(path).map_err(|e| {
                let _ = std::fs::remove_file(&staging);
                match e {
                    #[cfg(unix)]
                    e if e.raw_os_error() == Some(libc::ELOOP) => DepotError::integrity(path, IntegrityFault::NotRegular),
                    e if e.kind() == io::ErrorKind::InvalidInput => DepotError::integrity(path, IntegrityFault::NotRegular),
                    e => DepotError::io("open", path, e),
                }
            })?;
            let mut output = mint_owner_file(&staging).map_err(|e| {
                let _ = std::fs::remove_file(&staging);
                DepotError::io("stage", path, e)
            })?;
            let mode = if executable { OBJECT_EXEC_MODE } else { OBJECT_MODE };
            match pump_and_hash_checked(&mut input, &mut output, forbidden, reject_if_dirty) {
                Ok(Some((key, actual_size, clean))) => {
                    if let Err(e) = fchmod_file(&output, mode) {
                        drop(output);
                        let _ = std::fs::remove_file(&staging);
                        return Err(DepotError::io("protect", &staging, e));
                    }
                    drop(output);
                    (key, actual_size, clean, Duplication::Copied)
                }
                Ok(None) => {
                    drop(output);
                    let _ = std::fs::remove_file(&staging);
                    return Ok(None);
                }
                Err(e) => {
                    drop(output);
                    let _ = std::fs::remove_file(&staging);
                    return Err(DepotError::io("stage", path, e));
                }
            }
        };

        if let Err(e) = self.ready_dir(&[AREA_BARE, key.shard()]) {
            let _ = std::fs::remove_file(&staging);
            return Err(e);
        }
        let reused = self.publish_staged(&staging, &key, AREA_BARE)?;
        Ok(Some((
            PutReceipt {
                key,
                size: actual_size,
                form: ObjectForm::Bare,
                method,
                reused,
            },
            clean,
        )))
    }

    fn ingest_bytes_digest(&self, bytes: &[u8], executable: bool, allow_pack: bool) -> DepotResult<PutReceipt> {
        let size = bytes.len() as u64;
        let key = hash_of_bytes(bytes);
        self.ready_dir(&[AREA_BARE, key.shard()])?;
        let bare = self.bare_path(&key);
        if std::fs::symlink_metadata(&bare).is_ok_and(|m| m.is_file()) {
            match self.check_bare(&key, Some(size)) {
                Ok(_) => {
                    let _ = refresh_mtime_if_unshared(&bare);
                    return Ok(PutReceipt {
                        key,
                        size,
                        form: ObjectForm::Bare,
                        method: Duplication::Copied,
                        reused: true,
                    });
                }
                Err(DepotError::Integrity { .. }) | Err(DepotError::Absent) => {}
                Err(e) => return Err(e),
            }
        }
        let squeezed = self.squeezed_path(&key);
        if std::fs::symlink_metadata(&squeezed).is_ok_and(|m| m.is_file())
            && self.check_squeezed(&key, Some(size)).is_ok()
        {
            let _ = refresh_mtime_if_unshared(&squeezed);
            return Ok(PutReceipt {
                key,
                size,
                form: ObjectForm::Squeezed,
                method: Duplication::Copied,
                reused: true,
            });
        }
        if allow_pack && (PACK_MIN_BYTES..=OBJECT_DECODE_LIMIT_BYTES).contains(&size) {
            let packed = squeeze_bytes(bytes);
            if size.saturating_sub(packed.len() as u64) >= PACK_SAVING_MIN_BYTES {
                self.ready_dir(&[AREA_SQUEEZED, key.shard()])?;
                let staging = self.dock_path("squeeze")?;
                self.write_staging_mode(&staging, &packed, OBJECT_MODE)?;
                let reused = self.publish_staged(&staging, &key, AREA_SQUEEZED)?;
                return Ok(PutReceipt {
                    key,
                    size,
                    form: ObjectForm::Squeezed,
                    method: Duplication::Copied,
                    reused,
                });
            }
        }
        let staging = self.dock_path("ingest")?;
        let mode = if executable { OBJECT_EXEC_MODE } else { OBJECT_MODE };
        self.write_staging_mode(&staging, bytes, mode)?;
        let reused = self.publish_staged(&staging, &key, AREA_BARE)?;
        Ok(PutReceipt {
            key,
            size,
            form: ObjectForm::Bare,
            method: Duplication::Copied,
            reused,
        })
    }

    /// Writes verified bytes as a bare object through a dock file of `kind`.
    /// Returns true when an intact object already existed.
    pub(crate) fn publish_bytes(&self, bytes: &[u8], key: &HexKey, kind: &str) -> DepotResult<bool> {
        self.ready_dir(&[AREA_BARE, key.shard()])?;
        let staging = self.dock_path(kind)?;
        self.write_staging(&staging, bytes)?;
        self.publish_staged(&staging, key, AREA_BARE)
    }

    fn write_staging(&self, staging: &Path, bytes: &[u8]) -> DepotResult<()> {
        self.write_staging_mode(staging, bytes, OBJECT_MODE)
    }

    fn write_staging_mode(&self, staging: &Path, bytes: &[u8], mode: u32) -> DepotResult<()> {
        let written = (|| {
            let mut file = mint_owner_file(staging)?;
            file.write_all(bytes)?;
            drop(file);
            chmod_path(staging, mode)
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(staging);
            return Err(DepotError::io("stage", staging, e));
        }
        Ok(())
    }

    /// Publishes a verified staging file without overwriting a sound object; a
    /// damaged existing object is replaced by rename. The staging file is always gone
    /// afterwards. Returns true when an intact object was already there.
    pub(crate) fn publish_staged(&self, staging: &Path, key: &HexKey, area: &str) -> DepotResult<bool> {
        let dest = sharded_path(&self.base(), area, key);
        let sound = |depot: &Depot| match area {
            AREA_BARE => depot.check_bare(key, None).is_ok(),
            _ => depot.check_squeezed(key, None).is_ok(),
        };
        let result = (|| {
            #[cfg(unix)]
            {
                match std::fs::hard_link(staging, &dest) {
                    Ok(()) => return Ok(false),
                    Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(DepotError::io("publish", &dest, e)),
                    Err(_) => {}
                }
            }
            #[cfg(not(unix))]
            {
                if std::fs::symlink_metadata(&dest).is_err() {
                    match std::fs::rename(staging, &dest) {
                        Ok(()) => return Ok(false),
                        Err(_) if std::fs::symlink_metadata(&dest).is_ok() => {
                            // Another writer raced to publish `dest`; fall through to verify/reuse.
                        }
                        Err(e) => return Err(DepotError::io("publish", &dest, e)),
                    }
                }
            }
            if sound(self) {
                let _ = refresh_mtime_if_unshared(&dest);
                return Ok(true);
            }
            replace_file_moving_locked_aside(staging, &dest)
                .map(|_| false)
                .map_err(|e| DepotError::io("replace", &dest, e))
        })();
        let _ = std::fs::remove_file(staging);
        result
    }

    /// Cast-specific bare object publication: avoids a second full-file read/re-hash
    /// when `dest` already exists with matching `size` and `verify_reads()` is off.
    ///
    /// On Unix `AlreadyExists` with `!verify_reads()` and regular `dest` of `size` bytes:
    /// - `nlink == 1 && cloned`: atomically renames the freshly cloned `staging` over `dest`;
    /// - `nlink == 1 && !cloned`: refreshes `dest`'s mtime in place;
    /// - `nlink > 1`: leaves `dest` untouched so hard-linked live artifacts keep their timestamps.
    ///
    /// Falls back to `check_bare` when `verify_reads()` is enabled or `dest` does not match `size`.
    pub(crate) fn publish_cast_staged(&self, staging: &Path, key: &HexKey, size: u64, cloned: bool) -> DepotResult<bool> {
        let dest = sharded_path(&self.base(), AREA_BARE, key);
        let result = (|| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                match std::fs::hard_link(staging, &dest) {
                    Ok(()) => return Ok(false),
                    Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(DepotError::io("publish", &dest, e)),
                    Err(_) => {}
                }
                if !self.verify_reads()
                    && let Ok(meta) = std::fs::symlink_metadata(&dest)
                    && meta.is_file()
                    && meta.len() == size
                {
                    if meta.nlink() == 1 {
                        if cloned {
                            return std::fs::rename(staging, &dest)
                                .map(|()| {
                                    let _ = refresh_mtime_if_unshared(&dest);
                                    true
                                })
                                .map_err(|e| DepotError::io("replace", &dest, e));
                        }
                        let _ = refresh_mtime_if_unshared(&dest);
                    }
                    return Ok(true);
                }
            }
            #[cfg(not(unix))]
            {
                let _ = cloned;
                match std::fs::symlink_metadata(&dest) {
                    Err(_) => match std::fs::rename(staging, &dest) {
                        Ok(()) => return Ok(false),
                        Err(_) if std::fs::symlink_metadata(&dest).is_ok() => {
                            if !self.verify_reads()
                                && let Ok(meta) = std::fs::symlink_metadata(&dest)
                                && meta.is_file()
                                && meta.len() == size
                            {
                                let _ = refresh_mtime_if_unshared(&dest);
                                return Ok(true);
                            }
                        }
                        Err(e) => return Err(DepotError::io("publish", &dest, e)),
                    },
                    Ok(meta) if !self.verify_reads() && meta.is_file() && meta.len() == size => {
                        let _ = refresh_mtime_if_unshared(&dest);
                        return Ok(true);
                    }
                    Ok(_) => {}
                }
            }
            if self.check_bare(key, Some(size)).is_ok() {
                let _ = refresh_mtime_if_unshared(&dest);
                return Ok(true);
            }
            replace_file_moving_locked_aside(staging, &dest)
                .map(|_| false)
                .map_err(|e| DepotError::io("replace", &dest, e))
        })();
        let _ = std::fs::remove_file(staging);
        result
    }

    /// Memoised `(depot_dev, clone_capability)` so repeated puts avoid re-statting
    /// `<depot>/ed1[/natives]` once the base directory exists.
    fn depot_dev_and_clone_cap(&self, src: &Path, src_meta: &Metadata) -> (Option<u64>, Option<CloneCapability>) {
        if clones_switched_off() {
            return (None, Some(CloneCapability::Unsupported));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let _ = src;
            let Some(depot_dev) = self.cached_depot_dev() else {
                return (None, Some(CloneCapability::Unsupported));
            };
            let pair = (src_meta.dev(), depot_dev);
            if pair.0 != pair.1 {
                self.inner.clone_memo.remember(pair, CloneCapability::CrossDevice);
                return (Some(depot_dev), Some(CloneCapability::CrossDevice));
            }
            (Some(depot_dev), self.inner.clone_memo.recall(pair))
        }
        #[cfg(windows)]
        {
            let _ = src_meta;
            let Some(depot_dev) = self.cached_depot_dev() else {
                return (None, Some(CloneCapability::Unsupported));
            };
            let Some(src_dev) = crate::fsguard::device_of_nearest(src) else {
                return (Some(depot_dev), Some(CloneCapability::Unsupported));
            };
            let pair = (src_dev, depot_dev);
            if pair.0 != pair.1 {
                self.inner.clone_memo.remember(pair, CloneCapability::CrossDevice);
                return (Some(depot_dev), Some(CloneCapability::CrossDevice));
            }
            if let Some(cap) = self.inner.clone_memo.recall(pair) {
                return (Some(depot_dev), Some(cap));
            }
            if crate::fsguard::win_path_supports_block_refcounting(src) == Some(false) {
                self.inner.clone_memo.remember(pair, CloneCapability::Unsupported);
                return (Some(depot_dev), Some(CloneCapability::Unsupported));
            }
            (Some(depot_dev), None)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (src, src_meta);
            (None, Some(CloneCapability::Unsupported))
        }
    }

    /// Probes same-device reflink support by attempting the real staging clone directly
    /// into `staging`, memoising the outcome and avoiding a throwaway `cowtest` file.
    /// Returns `(capability, staged_via_clone)`.
    fn probe_or_clone_into_dock(
        &self,
        src: &Path,
        src_meta: &Metadata,
        staging: &Path,
        depot_dev: Option<u64>,
    ) -> (CloneCapability, bool) {
        #[cfg(any(unix, windows))]
        {
            let Some(depot_dev) = depot_dev else {
                return (CloneCapability::Unsupported, false);
            };
            #[cfg(unix)]
            let src_dev = {
                use std::os::unix::fs::MetadataExt;
                src_meta.dev()
            };
            #[cfg(windows)]
            let src_dev = {
                let _ = src_meta;
                match crate::fsguard::device_of_nearest(src) {
                    Some(dev) => dev,
                    None => return (CloneCapability::Unsupported, false),
                }
            };
            let pair = (src_dev, depot_dev);
            let mut res = reflink_or_fail(src, staging);
            if let Err(ref e) = res
                && e.kind() == io::ErrorKind::NotFound
                && staging.parent().is_some_and(|p| !p.exists())
                && self
                    .ready_dir(&[crate::layout::AREA_DOCK, crate::layout::dock_shard()])
                    .is_ok()
            {
                res = reflink_or_fail(src, staging);
            }
            match res {
                Ok(()) => {
                    self.inner.clone_memo.remember(pair, CloneCapability::Works);
                    (CloneCapability::Works, true)
                }
                Err(e) if is_cross_device(&e) => {
                    let _ = std::fs::remove_file(staging);
                    self.inner.clone_memo.remember(pair, CloneCapability::CrossDevice);
                    (CloneCapability::CrossDevice, false)
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    let _ = std::fs::remove_file(staging);
                    // Never poison `clone_memo` on transient ENOENT.
                    (CloneCapability::Unsupported, false)
                }
                Err(_) => {
                    let _ = std::fs::remove_file(staging);
                    self.inner.clone_memo.remember(pair, CloneCapability::Unsupported);
                    (CloneCapability::Unsupported, false)
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (src, src_meta, staging, depot_dev);
            (CloneCapability::Unsupported, false)
        }
    }

    /// Clone-or-copy into the dock according to the capability; notes `exdev`.
    fn copy_into_dock(&self, src: &Path, staging: &Path, capability: CloneCapability) -> io::Result<Duplication> {
        if capability == CloneCapability::CrossDevice {
            note_exdev(self);
        }
        if capability == CloneCapability::Works {
            match reflink_or_fail(src, staging) {
                Ok(()) => return Ok(Duplication::Cloned),
                Err(e) => {
                    if is_cross_device(&e) {
                        note_exdev(self);
                    }
                    let _ = std::fs::remove_file(staging);
                }
            }
        }
        crate::cow::bytecopy_into(src, staging).map(|_| Duplication::Copied)
    }

    /// §11.4.2 step 1 on macOS, Linux, and Windows ReFS: replace the caller's file with a
    /// fresh clone of the stored object so both share blocks. True only if the replacement happened.
    fn reclone_caller(&self, path: &Path, caller: &Metadata, key: &HexKey) -> bool {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let bare = self.bare_path(key);
            let object = match std::fs::symlink_metadata(&bare) {
                Ok(meta) if !clones_switched_off() && meta.is_file() => meta,
                _ => return false,
            };
            // Same size on the same device and owner, and the caller's file has no
            // other names: only then may it become a clone.
            let fingerprint = |m: &Metadata| (m.len(), m.dev(), m.uid(), m.gid());
            if fingerprint(&object) != fingerprint(caller)
                || caller.nlink() != 1
                || carries_extras(path, caller)
                || carries_extras(&bare, &object)
            {
                return false;
            }
            let twin = crate::fsguard::scratch_twin(path);
            let replaced = (|| -> io::Result<bool> {
                reflink_or_fail(&bare, &twin)?;
                std::fs::set_permissions(&twin, std::fs::Permissions::from_mode(caller.permissions().mode() & 0o7777))?;
                let times = std::fs::FileTimes::new().set_accessed(caller.accessed()?).set_modified(caller.modified()?);
                open_unfollowed(&twin)?.set_times(times)?;
                let (found, _) = digest_file(&twin)?;
                if found != *key {
                    return Ok(false);
                }
                let now = std::fs::symlink_metadata(path)?;
                if now.ino() != caller.ino() || now.ctime() != caller.ctime() || now.ctime_nsec() != caller.ctime_nsec() || now.nlink() != caller.nlink() {
                    return Ok(false);
                }
                std::fs::rename(&twin, path)?;
                Ok(true)
            })();
            match replaced {
                Ok(true) => true,
                _ => {
                    let _ = std::fs::remove_file(&twin);
                    false
                }
            }
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            let bare = self.bare_path(key);
            let object = match std::fs::symlink_metadata(&bare) {
                Ok(meta) if !clones_switched_off() && meta.is_file() => meta,
                _ => return false,
            };
            if object.len() != caller.len()
                || (caller.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                || (object.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                || crate::fsguard::win_path_supports_block_refcounting(&bare) != Some(true)
            {
                return false;
            }
            let (Ok((caller_stamp, caller_links)), Ok((obj_stamp, _))) =
                (crate::fsguard::win_stamp_and_links(path), crate::fsguard::win_stamp_and_links(&bare))
            else {
                return false;
            };
            if caller_links != 1 || obj_stamp.dev == 0 || obj_stamp.dev != caller_stamp.dev {
                return false;
            }
            let twin = crate::fsguard::scratch_twin(path);
            let replaced = (|| -> io::Result<bool> {
                reflink_or_fail(&bare, &twin)?;
                let times = std::fs::FileTimes::new().set_accessed(caller.accessed()?).set_modified(caller.modified()?);
                crate::fsguard::open_for_attrs_windows(&twin)?.set_times(times)?;
                let (found, _) = digest_file(&twin)?;
                if found != *key {
                    return Ok(false);
                }
                let (now_stamp, now_links) = crate::fsguard::win_stamp_and_links(path)?;
                if now_stamp != caller_stamp || now_links != caller_links {
                    return Ok(false);
                }
                if caller.permissions().readonly() {
                    std::fs::set_permissions(&twin, caller.permissions())?;
                }
                replace_file_moving_locked_aside(&twin, path)?;
                Ok(true)
            })();
            match replaced {
                Ok(true) => true,
                _ => {
                    crate::fsguard::remove_file_clearing_readonly(&twin);
                    false
                }
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            let _ = (path, caller, key);
            false
        }
    }
    /// Lock-free, per-handle cache of `device_id` for `<real_root>/ed1[/natives]`.
    /// Only caches once `symlink_metadata(base)` proves `base` is a real directory
    /// (not a symlink), avoiding symlink-target poisoning and cross-instance staleness.
    #[cfg(any(unix, windows))]
    fn cached_depot_dev(&self) -> Option<u64> {
        if let Some(&dev) = self.inner.depot_dev.get() {
            return Some(dev);
        }
        let base = self.base();
        if let Ok(meta) = std::fs::symlink_metadata(&base)
            && !meta.file_type().is_symlink()
            && meta.is_dir()
            && let Some(dev) = crate::fsguard::device_of_nearest(&base)
        {
            let _ = self.inner.depot_dev.set(dev);
            return Some(dev);
        }
        crate::fsguard::device_of_nearest(&base)
    }
}

/// True when a file carries flags or extended attributes (ACLs included), which
/// rule out the re-clone of §11.4.2.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn carries_extras(path: &Path, meta: &Metadata) -> bool {
    use std::os::unix::ffi::OsStrExt;
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt;
        if meta.st_flags() != 0 {
            return true;
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = meta;
    let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else { return true };
    // SAFETY: a valid C string and a null buffer of size 0 (size query).
    #[cfg(target_os = "macos")]
    let listed = unsafe { libc::listxattr(c_path.as_ptr(), std::ptr::null_mut(), 0, libc::XATTR_NOFOLLOW) };
    // SAFETY: as above.
    #[cfg(target_os = "linux")]
    let listed = unsafe { libc::llistxattr(c_path.as_ptr(), std::ptr::null_mut(), 0) };
    listed != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_depot, scratch_dir, EnvGuard};

    fn plant_file(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, HexKey) {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        (path, hash_of_bytes(bytes))
    }

    fn dock_is_empty(depot: &Depot) -> bool {
        match depot.seek_dir(&["dock"]).unwrap() {
            None => true,
            Some(dock) => std::fs::read_dir(dock).unwrap().all(|entry| {
                let entry = entry.unwrap();
                let meta = std::fs::symlink_metadata(entry.path()).unwrap();
                meta.file_type().is_dir() && std::fs::read_dir(entry.path()).unwrap().next().is_none()
            }),
        }
    }

    #[test]
    fn hoard_put_dedupes_and_marks_objects_read_only() {
        let (_root, depot) = scratch_depot("hoard-dedupe");
        let work = scratch_dir("hoard-dedupe-work");
        let (a, key) = plant_file(&work, "a.rlib", b"some compiler output");
        let first = depot.put_file(&a, &key).unwrap();
        assert!(!first.reused);
        assert_eq!(first.form, ObjectForm::Bare);
        assert_eq!(std::fs::read(depot.bare_path(&key)).unwrap(), b"some compiler output");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(depot.bare_path(&key)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o444);
        }
        let (b, _) = plant_file(&work, "b.rlib", b"some compiler output");
        let second = depot.put_file(&b, &key).unwrap();
        assert!(second.reused);
        assert_eq!(std::fs::read(&b).unwrap(), b"some compiler output");
        assert_eq!(depot.put_bytes(b"some compiler output").unwrap(), key);
        assert!(depot.holds_bare(&key, 20));
        assert!(!depot.holds_bare(&key, 21));
        assert!(dock_is_empty(&depot));
    }

    /// Regression: an existing object of the claimed hash and the same size must never
    /// vouch for a caller whose bytes differ (with clones on and off, and when packed).
    #[test]
    fn hoard_existing_object_never_vouches_for_a_wrong_caller() {
        for clones_off in [None, Some("1")] {
            let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, clones_off);
            env.put(ENV_STORE_PACK, Some("0"));
            let (_root, depot) = scratch_depot("hoard-vouch");
            let work = scratch_dir("hoard-vouch-work");
            let y = [b'y'; 48];
            let x = [b'x'; 48];
            let (good, key) = plant_file(&work, "good.rlib", &y);
            depot.put_file(&good, &key).unwrap();
            let (caller, _) = plant_file(&work, "caller.rlib", &x);
            let before = std::fs::symlink_metadata(&caller).unwrap();
            let err = depot.put_file(&caller, &key).unwrap_err();
            assert!(matches!(err, DepotError::Integrity { fault: IntegrityFault::WrongHash, .. }), "{err:?}");
            assert_eq!(std::fs::read(&caller).unwrap(), x, "the caller's file is untouched");
            let after = std::fs::symlink_metadata(&caller).unwrap();
            assert_eq!(crate::fsguard::InodeStamp::of(&before), crate::fsguard::InodeStamp::of(&after));
            let err = depot.put_file_for_plugin(&caller, &key).unwrap_err();
            assert!(matches!(err, DepotError::Integrity { fault: IntegrityFault::WrongHash, .. }), "{err:?}");
            assert_eq!(std::fs::read(depot.bare_path(&key)).unwrap(), y);
            assert!(dock_is_empty(&depot));
            // A packed copy of the claimed hash does not vouch either.
            let big_y = vec![b'y'; 64 * 1024];
            let mut big_x = big_y.clone();
            big_x[100] = b'x';
            let packed_key = hash_of_bytes(&big_y);
            depot.ready_dir(&[AREA_SQUEEZED, packed_key.shard()]).unwrap();
            std::fs::write(depot.squeezed_path(&packed_key), squeeze_bytes(&big_y)).unwrap();
            let (big_caller, _) = plant_file(&work, "big.rlib", &big_x);
            let err = depot.put_file(&big_caller, &packed_key).unwrap_err();
            assert!(matches!(err, DepotError::Integrity { fault: IntegrityFault::WrongHash, .. }), "{err:?}");
            assert!(!depot.bare_path(&packed_key).exists());
            drop(env);
        }
    }

    #[test]
    fn hoard_hash_mismatch_publishes_nothing() {
        let (_root, depot) = scratch_depot("hoard-mismatch");
        let work = scratch_dir("hoard-mismatch-work");
        let (a, _) = plant_file(&work, "a", b"actual content");
        let wrong = hash_of_bytes(b"claimed content");
        let err = depot.put_file(&a, &wrong).unwrap_err();
        assert!(matches!(err, DepotError::Integrity { fault: IntegrityFault::WrongHash, .. }), "{err:?}");
        assert!(!depot.bare_path(&wrong).exists());
        assert!(!depot.squeezed_path(&wrong).exists());
        assert!(dock_is_empty(&depot));
    }

    #[test]
    fn hoard_concurrent_writers_of_one_hash_all_succeed() {
        let (_root, depot) = scratch_depot("hoard-race");
        let work = scratch_dir("hoard-race-work");
        let content = vec![42u8; 10_000];
        let key = hash_of_bytes(&content);
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let depot = depot.clone();
                let (path, _) = plant_file(&work, &format!("f{i}"), &content);
                std::thread::spawn(move || depot.put_file(&path, &key).map(|r| r.key))
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap().unwrap(), key);
        }
        assert_eq!(depot.read_object(&key, Some(10_000)).unwrap(), content);
        assert!(dock_is_empty(&depot));
    }

    #[test]
    fn hoard_damaged_object_is_self_healed() {
        let _env = EnvGuard::set(ENV_STORE_PACK, Some("0"));
        let (_root, depot) = scratch_depot("hoard-heal");
        let work = scratch_dir("hoard-heal-work");
        let (a, key) = plant_file(&work, "a", b"healthy bytes here");
        depot.put_file(&a, &key).unwrap();
        let bare = depot.bare_path(&key);
        chmod_path(&bare, 0o644).unwrap();
        std::fs::write(&bare, b"damaged bytes here").unwrap();
        assert!(matches!(depot.read_object(&key, None), Err(DepotError::Integrity { .. })));
        let (b, _) = plant_file(&work, "b", b"healthy bytes here");
        let receipt = depot.put_file(&b, &key).unwrap();
        assert!(!receipt.reused);
        assert_eq!(std::fs::read(&bare).unwrap(), b"healthy bytes here");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn hoard_packs_when_clones_are_unavailable_and_plugin_path_stays_bare() {
        let mut env = EnvGuard::set(ENV_STORE_PACK, None);
        env.put(crate::cow::ENV_STORE_NO_CLONE, Some("1"));
        assert!(packing_enabled(), "LZ4 packing must be enabled by default on Unix and Windows");
        let (_root, depot) = scratch_depot("hoard-pack");
        let work = scratch_dir("hoard-pack-work");
        let content: Vec<u8> = (0..64 * 1024).map(|i| (i % 7) as u8).collect();
        let (a, key) = plant_file(&work, "big", &content);
        let receipt = depot.put_file(&a, &key).unwrap();
        assert_eq!(receipt.form, ObjectForm::Squeezed);
        assert!(depot.squeezed_path(&key).exists());
        assert!(!depot.bare_path(&key).exists());
        assert_eq!(depot.read_object(&key, Some(content.len() as u64)).unwrap(), content);
        let again = depot.put_file(&a, &key).unwrap();
        assert_eq!((again.form, again.reused), (ObjectForm::Squeezed, true));
        // The plugin path never accepts the squeezed copy.
        let plugin = depot.put_file_for_plugin(&a, &key).unwrap();
        assert_eq!(plugin.form, ObjectForm::Bare);
        assert_eq!(std::fs::read(depot.bare_path(&key)).unwrap(), content);
        assert_eq!(depot.bare_path(&key), crate::plugin_object_path(&depot.fusion_dir(), &key));
        // Small files are never packed.
        let (small, small_key) = plant_file(&work, "small", b"tiny");
        assert_eq!(depot.put_file(&small, &small_key).unwrap().form, ObjectForm::Bare);
    }

    #[cfg(unix)]
    #[test]
    fn hoard_lookup_order_stops_on_integrity_errors() {
        let mut env = EnvGuard::set(ENV_STORE_PACK, Some("0"));
        env.put(crate::fsguard::ENV_STORE_VERIFY, None);
        let (_root, depot) = scratch_depot("hoard-order");
        let content: Vec<u8> = (0..20_000).map(|i| (i % 13) as u8).collect();
        let key = depot.put_bytes(&content).unwrap();
        // A healthy squeezed copy must not mask a damaged bare one.
        let squeezed_dir = depot.ready_dir(&["squeezed", key.shard()]).unwrap();
        std::fs::write(squeezed_dir.join(key.as_str()), squeeze_bytes(&content)).unwrap();
        let bare = depot.bare_path(&key);
        chmod_path(&bare, 0o644).unwrap();
        std::fs::write(&bare, vec![0u8; content.len()]).unwrap();
        assert!(matches!(depot.read_object(&key, None), Err(DepotError::Integrity { fault: IntegrityFault::WrongHash, .. })));
        // A FIFO in the slot is an integrity error, never a hang.
        std::fs::remove_file(&bare).unwrap();
        let c_path = std::ffi::CString::new(bare.to_str().unwrap()).unwrap();
        // SAFETY: valid C string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert!(matches!(depot.read_object(&key, None), Err(DepotError::Integrity { fault: IntegrityFault::NotRegular, .. })));
        std::fs::remove_file(&bare).unwrap();
        // With the bare slot empty the squeezed copy answers.
        assert_eq!(depot.read_object(&key, Some(content.len() as u64)).unwrap(), content);
        assert!(matches!(depot.read_object(&hash_of_bytes(b"nothing"), None), Err(DepotError::Absent)));
    }

    #[test]
    fn hoard_verified_read_quarantines_damaged_copies() {
        let mut env = EnvGuard::set(crate::fsguard::ENV_STORE_VERIFY, Some("1"));
        env.put(ENV_STORE_PACK, Some("0"));
        let (_root, depot) = scratch_depot("hoard-quarantine");
        let key = depot.put_bytes(b"precious").unwrap();
        let bare = depot.bare_path(&key);
        chmod_path(&bare, 0o644).unwrap();
        std::fs::write(&bare, b"tampered").unwrap();
        assert!(depot.read_object(&key, None).is_err());
        assert!(!bare.exists());
        let ward = depot.base().join("sickbay");
        let moved: Vec<_> = std::fs::read_dir(ward).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(moved.len(), 1);
        assert!(moved[0].to_string_lossy().starts_with(&format!("bare-{key}~")));
    }

    #[test]
    fn hoard_path_upstream_read_through_caches_locally() {
        let (up_root, upstream) = scratch_depot("hoard-up-src");
        let key = upstream.put_bytes(b"from upstream").unwrap();
        let mut env = EnvGuard::set(crate::relay::ENV_UPSTREAM_STORE, Some(up_root.to_str().unwrap()));
        env.put(ENV_STORE_PACK, Some("0"));
        let (_root, local) = scratch_depot("hoard-up-dst");
        assert!(!local.bare_path(&key).exists());
        assert_eq!(local.read_object(&key, Some(13)).unwrap(), b"from upstream");
        assert!(local.bare_path(&key).exists(), "verified bytes are cached locally");
        assert!(matches!(local.read_object(&hash_of_bytes(b"absent"), None), Err(DepotError::Absent)));
        // The natives instance never consults the upstream.
        assert!(matches!(local.natives().read_object(&upstream.put_bytes(b"other").unwrap(), None), Err(DepotError::Absent)));
    }

    #[test]
    fn hoard_unclaimed_root_is_never_written() {
        let work = scratch_dir("hoard-unclaimed");
        std::fs::write(work.join("foreign"), b"x").unwrap();
        let depot = Depot::at(&work);
        assert!(matches!(depot.put_bytes(b"x"), Err(DepotError::NotADepot { .. })));
        assert!(!work.join("ed1").exists());
    }

    #[test]
    fn hoard_put_file_digest_stores_dedups_and_rejects_symlinks_and_missing() {
        for clones_off in [None, Some("1")] {
            let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, clones_off);
            env.put(ENV_STORE_PACK, Some("0"));
            let (_root, depot) = scratch_depot("hoard-put-file-digest");
            let work = scratch_dir("hoard-put-file-digest-work");
            let (a, expected) = plant_file(&work, "a.rlib", b"single-pass file digest payload");
            let first = depot.put_file_digest(&a).unwrap();
            assert_eq!(first.key, expected);
            assert_eq!(first.size, b"single-pass file digest payload".len() as u64);
            assert_eq!(first.form, ObjectForm::Bare);
            assert!(!first.reused);
            assert_eq!(depot.read_object(&expected, Some(first.size)).unwrap(), b"single-pass file digest payload");

            let (b, _) = plant_file(&work, "b.rlib", b"single-pass file digest payload");
            let second = depot.put_file_digest(&b).unwrap();
            assert_eq!(second.key, expected);
            assert_eq!(second.size, first.size);
            assert!(second.reused);

            // Missing file returns an IO error and publishes nothing.
            let missing = work.join("does-not-exist.rlib");
            assert!(matches!(depot.put_file_digest(&missing), Err(DepotError::Io { .. })));

            // Symlink is rejected as NotRegular.
            #[cfg(unix)]
            {
                let link = work.join("sym.rlib");
                std::os::unix::fs::symlink(&a, &link).unwrap();
                assert!(matches!(
                    depot.put_file_digest(&link),
                    Err(DepotError::Integrity { fault: IntegrityFault::NotRegular, .. })
                ));
            }
            assert!(dock_is_empty(&depot));
            drop(env);
        }
    }

    #[test]
    fn hoard_put_file_digest_if_clean_catches_chunk_boundary_needles() {
        for clones_off in [None, Some("1")] {
            let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, clones_off);
            env.put(ENV_STORE_PACK, Some("0"));
            let (_root, depot) = scratch_depot("hoard-boundary-needle");
            let work = scratch_dir("hoard-boundary-needle-work");

            // Place the forbidden needle straddling the 256 KiB streaming chunk boundary.
            let needle = b"/Users/alice/secret-workspace";
            let mut data = vec![b'A'; STREAM_CHUNK_BYTES + 64];
            let start = STREAM_CHUNK_BYTES - 7;
            data[start..start + needle.len()].copy_from_slice(needle);
            let (leaked, leaked_key) = plant_file(&work, "leaked.rlib", &data);
            let res = depot.put_file_digest_if_clean(&leaked, &[needle]).unwrap();
            assert!(res.is_none(), "needle straddling chunk boundary must be rejected");
            assert!(!depot.bare_path(&leaked_key).exists());
            assert!(dock_is_empty(&depot));

            // Clean file of the same size is accepted and stored in a single pass.
            let clean_data = vec![b'B'; STREAM_CHUNK_BYTES + 64];
            let (clean, clean_key) = plant_file(&work, "clean.rlib", &clean_data);
            let receipt = depot.put_file_digest_if_clean(&clean, &[needle]).unwrap().expect("clean file stored");
            assert_eq!(receipt.key, clean_key);
            assert_eq!(receipt.size, clean_data.len() as u64);
            assert!(!receipt.reused);
            assert!(dock_is_empty(&depot));
            drop(env);
        }
    }

    #[test]
    fn hoard_put_file_digest_with_clean_check_stores_both_and_matches_put_file_digest() {
        for clones_off in [None, Some("1")] {
            let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, clones_off);
            env.put(ENV_STORE_PACK, Some("0"));
            let (_root, depot) = scratch_depot("hoard-with-clean-check");
            let work = scratch_dir("hoard-with-clean-check-work");

            let needle = b"/Users/alice/secret-workspace";
            let mut masked = vec![b'M'; STREAM_CHUNK_BYTES + 32];
            let start = STREAM_CHUNK_BYTES - 5;
            masked[start..start + needle.len()].copy_from_slice(needle);
            let (masked_path, masked_key) = plant_file(&work, "masked.o", &masked);
            let (rec_masked, is_clean) = depot.put_file_digest_with_clean_check(&masked_path, &[needle]).unwrap();
            assert!(!is_clean, "needle straddling chunk boundary must report clean=false");
            assert_eq!(rec_masked.key, masked_key);
            assert_eq!(rec_masked.size, masked.len() as u64);
            assert_eq!(depot.read_object(&masked_key, Some(rec_masked.size)).unwrap(), masked);
            assert_eq!(depot.put_file_digest(&masked_path).unwrap().key, rec_masked.key);

            let clean = vec![b'C'; STREAM_CHUNK_BYTES + 32];
            let (clean_path, clean_key) = plant_file(&work, "clean.o", &clean);
            let (rec_clean, is_clean) = depot.put_file_digest_with_clean_check(&clean_path, &[needle]).unwrap();
            assert!(is_clean, "clean bytes must report clean=true");
            assert_eq!(rec_clean.key, clean_key);
            assert_eq!(rec_clean.size, clean.len() as u64);
            assert_eq!(depot.put_file_digest(&clean_path).unwrap().key, rec_clean.key);
            assert!(dock_is_empty(&depot));
            drop(env);
        }
    }

    #[test]
    fn hoard_put_file_digest_sets_modes_and_uses_sharded_dock() {
        let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, Some("1"));
        env.put(ENV_STORE_PACK, Some("0"));
        let (_root, depot) = scratch_depot("hoard-digest-dock");
        let work = scratch_dir("hoard-digest-dock-work");
        let staging = depot.dock_path("ingest").unwrap();
        assert_eq!(staging.parent(), Some(depot.base().join("dock").join(crate::layout::dock_shard()).as_path()));
        let (plain, plain_key) = plant_file(&work, "plain.o", b"non-exec payload");
        let plain_rec = depot.put_file_digest(&plain).unwrap();
        assert_eq!(plain_rec.key, plain_key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(depot.bare_path(&plain_key)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, OBJECT_MODE);
        }
        let (exec, exec_key) = plant_file(&work, "exec.bin", b"exec payload");
        chmod_path(&exec, 0o755).unwrap();
        let exec_rec = depot.put_file_digest(&exec).unwrap();
        assert_eq!(exec_rec.key, exec_key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(depot.bare_path(&exec_key)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, OBJECT_EXEC_MODE);
        }
        assert!(dock_is_empty(&depot));
        drop(env);
    }

    #[test]
    fn hoard_put_bytes_digest_stores_dedups_and_sets_mode() {
        let mut env = EnvGuard::set(ENV_STORE_PACK, Some("0"));
        env.put(crate::cow::ENV_STORE_NO_CLONE, None);
        let (_root, depot) = scratch_depot("hoard-put-bytes-digest");
        let payload = b"compiled native object bytes";
        let expected = hash_of_bytes(payload);

        let first = depot.put_bytes_digest(payload, false).unwrap();
        assert_eq!(first.key, expected);
        assert_eq!(first.size, payload.len() as u64);
        assert_eq!(first.form, ObjectForm::Bare);
        assert!(!first.reused);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(depot.bare_path(&expected)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o444);
        }

        let second = depot.put_bytes_digest(payload, false).unwrap();
        assert_eq!(second.key, expected);
        assert_eq!(second.size, payload.len() as u64);
        assert!(second.reused);

        let exec_bytes = b"executable binary bytes";
        let exec_rec = depot.put_bytes_digest(exec_bytes, true).unwrap();
        assert!(!exec_rec.reused);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(depot.bare_path(&exec_rec.key)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o555);
        }
        assert!(dock_is_empty(&depot));
    }

    #[cfg(unix)]
    #[test]
    fn hoard_republish_preserves_hard_linked_dylib_timestamps() {
        use std::time::{Duration, SystemTime};
        use crate::fsguard::{same_file_identity, set_mtime_unfollowed, InodeStamp};

        let mut env = EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        env.put(ENV_STORE_PACK, Some("0"));
        let (_root, depot) = scratch_depot("hoard-hardlink-mtime");
        let work = scratch_dir("hoard-hardlink-mtime-work");
        let payload = b"proc-macro dylib binary payload";
        let (dylib, key) = plant_file(&work, "librustversion-test.dylib", payload);
        chmod_path(&dylib, 0o755).unwrap();

        let first = depot.put_file(&dylib, &key).unwrap();
        let bare = depot.bare_path(&key);
        let live = if cfg!(any(target_os = "macos", target_os = "linux")) {
            assert_eq!(first.method, Duplication::HardLinked);
            assert!(same_file_identity(&dylib, &bare));
            dylib
        } else {
            let sibling = work.join("sibling.dylib");
            std::fs::hard_link(&bare, &sibling).unwrap();
            sibling
        };

        let old = SystemTime::now() - Duration::from_secs(3600);
        set_mtime_unfollowed(&bare, old).unwrap();
        let before = InodeStamp::at(&live).unwrap();
        std::thread::sleep(Duration::from_millis(20));

        // 1. put_bytes reuse
        assert_eq!(depot.put_bytes(payload).unwrap(), key);
        assert_eq!(InodeStamp::at(&live).unwrap(), before, "put_bytes must not mutate hard-linked sibling");

        // 2. put_bytes_digest reuse
        let rec = depot.put_bytes_digest(payload, true).unwrap();
        assert!(rec.reused);
        assert_eq!(InodeStamp::at(&live).unwrap(), before, "put_bytes_digest must not mutate hard-linked sibling");

        // 3. put_file (absorb_path) reuse from another copy
        let (other, _) = plant_file(&work, "other.dylib", payload);
        let rec = depot.put_file(&other, &key).unwrap();
        assert!(rec.reused);
        assert_eq!(InodeStamp::at(&live).unwrap(), before, "put_file must not mutate hard-linked sibling");

        // 4. publish_staged reuse (as invoked by detached cast recording)
        let staging = depot.dock_path("castcopy").unwrap();
        std::fs::write(&staging, payload).unwrap();
        assert!(depot.publish_staged(&staging, &key, AREA_BARE).unwrap());
        assert_eq!(InodeStamp::at(&live).unwrap(), before, "publish_staged must not mutate hard-linked sibling");

        // 5. publish_cast_staged reuse (both cloned and copied paths preserve hard-linked sibling)
        for cloned in [false, true] {
            let staging = depot.dock_path("castcopy").unwrap();
            std::fs::write(&staging, payload).unwrap();
            assert!(depot.publish_cast_staged(&staging, &key, payload.len() as u64, cloned).unwrap());
            assert_eq!(InodeStamp::at(&live).unwrap(), before, "publish_cast_staged(cloned={cloned}) must not mutate hard-linked sibling");
        }
        assert!(dock_is_empty(&depot));
    }

    #[test]
    fn hoard_publish_cast_staged_handles_unshared_mismatch_and_verify_reads() {
        let (_root, depot) = scratch_depot("hoard-cast-staged");
        let payload = b"cast-staged-object-bytes";
        let key = hash_of_bytes(payload);
        let size = payload.len() as u64;
        depot.ready_dir(&[AREA_BARE, key.shard()]).unwrap();
        let bare = depot.bare_path(&key);

        // Fresh publish.
        let s1 = depot.dock_path("castcopy").unwrap();
        std::fs::write(&s1, payload).unwrap();
        assert!(!depot.publish_cast_staged(&s1, &key, size, false).unwrap());
        assert_eq!(std::fs::read(&bare).unwrap(), payload);

        // Existing unshared object: copied & cloned both succeed without leaving staging behind.
        for cloned in [false, true] {
            let s = depot.dock_path("castcopy").unwrap();
            std::fs::write(&s, payload).unwrap();
            assert!(depot.publish_cast_staged(&s, &key, size, cloned).unwrap());
            assert_eq!(std::fs::read(&bare).unwrap(), payload);
        }

        // Size mismatch triggers fallback check_bare and heals the damaged slot.
        chmod_path(&bare, 0o644).unwrap();
        std::fs::write(&bare, b"short").unwrap();
        let s_heal_size = depot.dock_path("castcopy").unwrap();
        std::fs::write(&s_heal_size, payload).unwrap();
        assert!(!depot.publish_cast_staged(&s_heal_size, &key, size, false).unwrap());
        assert_eq!(std::fs::read(&bare).unwrap(), payload);

        // Same-size corruption is caught and healed when verify_reads is enabled.
        let verified = depot.clone().with_options(crate::layout::DepotOptions {
            verify_reads: Some(true),
            ..Default::default()
        });
        chmod_path(&bare, 0o644).unwrap();
        std::fs::write(&bare, vec![b'X'; payload.len()]).unwrap();
        let s_heal_hash = verified.dock_path("castcopy").unwrap();
        std::fs::write(&s_heal_hash, payload).unwrap();
        assert!(!verified.publish_cast_staged(&s_heal_hash, &key, size, true).unwrap());
        assert_eq!(std::fs::read(&bare).unwrap(), payload);
        assert!(dock_is_empty(&depot));
    }

    #[test]
    fn hoard_put_staged_file_digest_moves_in_place_dedups_and_checks_needles() {
        use crate::fsguard::InodeStamp;

        let mut env = EnvGuard::set(ENV_STORE_PACK, Some("0"));
        env.put(crate::cow::ENV_STORE_NO_CLONE, Some("1"));
        let (_root, depot) = scratch_depot("hoard-consume-staged");
        let work = scratch_dir("hoard-consume-staged-work");

        // 1. Fresh dock-staged file is moved directly into `ed1/bare/<shard>/<key>` with
        //    the exact same `(dev, ino)` inode / NTFS file ID (zero second file write).
        let stage1 = depot.base().join("dock").join("stage-1-0");
        std::fs::create_dir_all(&stage1).unwrap();
        let payload = vec![b'S'; STREAM_CHUNK_BYTES + 128];
        let expected_key = hash_of_bytes(&payload);
        let staged1 = stage1.join("libdemo-1.rlib");
        std::fs::write(&staged1, &payload).unwrap();
        let before_stamp = InodeStamp::at(&staged1).unwrap();

        let rec1 = depot
            .put_staged_file_digest_if_clean(&staged1, &[b"/forbidden/workspace"])
            .unwrap()
            .expect("clean staged file must be stored");
        assert_eq!(rec1.key, expected_key);
        assert_eq!(rec1.size, payload.len() as u64);
        assert_eq!(rec1.form, ObjectForm::Bare);
        assert!(!rec1.reused);
        assert!(!staged1.exists(), "staged file must be moved away on publish");
        let bare = depot.bare_path(&expected_key);
        assert!(bare.is_file());
        assert_eq!(std::fs::read(&bare).unwrap(), payload);
        let after_stamp = InodeStamp::at(&bare).unwrap();
        assert_eq!(
            (after_stamp.dev, after_stamp.ino),
            (before_stamp.dev, before_stamp.ino),
            "move-in-place must preserve exact inode/NTFS file ID without a second copy"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&bare).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, OBJECT_MODE);
        }

        // 2. Dedup hit removes the second staged file and preserves the existing bare inode.
        let stage2 = depot.base().join("dock").join("stage-2-0");
        std::fs::create_dir_all(&stage2).unwrap();
        let staged2 = stage2.join("libdemo-2.rlib");
        std::fs::write(&staged2, &payload).unwrap();
        let rec2 = depot.put_staged_file_digest(&staged2).unwrap();
        assert!(rec2.reused, "duplicate staged file must hit existing bare object");
        assert_eq!(rec2.key, expected_key);
        assert!(!staged2.exists(), "deduped staged file must be removed");
        let after_dedup = InodeStamp::at(&bare).unwrap();
        assert_eq!((after_dedup.dev, after_dedup.ino), (before_stamp.dev, before_stamp.ino));

        // 3. Forbidden needle straddling chunk boundary rejects without publishing.
        let needle = b"/Users/alice/secret-workspace";
        let mut dirty_bytes = vec![b'D'; STREAM_CHUNK_BYTES + 64];
        dirty_bytes[STREAM_CHUNK_BYTES - 6..STREAM_CHUNK_BYTES - 6 + needle.len()].copy_from_slice(needle);
        let dirty_key = hash_of_bytes(&dirty_bytes);
        let staged_dirty = stage2.join("dirty.rlib");
        std::fs::write(&staged_dirty, &dirty_bytes).unwrap();
        assert!(
            depot.put_staged_file_digest_if_clean(&staged_dirty, &[needle]).unwrap().is_none(),
            "dirty staged file must be rejected"
        );
        assert!(!depot.bare_path(&dirty_key).exists());

        // 4. File outside `ed1/dock/` falls back safely to copy without moving caller's file.
        let (outside, out_key) = plant_file(&work, "outside.rlib", b"caller owned outside dock");
        let out_stamp = InodeStamp::at(&outside).unwrap();
        let out_rec = depot.put_staged_file_digest(&outside).unwrap();
        assert_eq!(out_rec.key, out_key);
        assert!(outside.is_file(), "outside-dock file must never be moved or deleted");
        let bare_out_stamp = InodeStamp::at(&depot.bare_path(&out_key)).unwrap();
        assert_ne!(bare_out_stamp.ino, out_stamp.ino, "outside-dock file must be copied, not moved");

        let _ = std::fs::remove_dir_all(&stage1);
        let _ = std::fs::remove_dir_all(&stage2);
        assert!(dock_is_empty(&depot));
        drop(env);
    }

    #[cfg(windows)]
    #[test]
    fn hoard_put_staged_file_digest_moves_in_place_on_ntfs_with_default_env() {
        use crate::fsguard::{win_path_supports_block_refcounting, InodeStamp};

        let mut env = EnvGuard::set(ENV_STORE_PACK, None);
        assert!(packing_enabled());
        let (_root, depot) = scratch_depot("hoard-ntfs-move");
        let stage = depot.base().join("dock").join("stage-ntfs-0");
        std::fs::create_dir_all(&stage).unwrap();

        if win_path_supports_block_refcounting(&stage) == Some(true) {
            let staged = stage.join("librefs-1.rlib");
            let payload = vec![b'N'; 128 * 1024];
            std::fs::write(&staged, &payload).unwrap();
            let rec = depot.put_staged_file_digest(&staged).unwrap();
            assert_eq!(rec.key, hash_of_bytes(&payload));
            return;
        }
        // Default env on NTFS: compressible >= 4 KiB files LZ4-pack into squeezed/, while
        // sub-4 KiB files move straight into bare/ preserving exact NTFS file identity.
        let staged_big = stage.join("libntfs-big.rlib");
        let big = vec![b'N'; 128 * 1024];
        std::fs::write(&staged_big, &big).unwrap();
        let rec_big = depot.put_staged_file_digest(&staged_big).unwrap();
        assert_eq!(rec_big.key, hash_of_bytes(&big));
        assert_eq!(rec_big.form, ObjectForm::Squeezed);
        assert_eq!(depot.read_object(&rec_big.key, Some(rec_big.size)).unwrap(), big);

        let staged_small = stage.join("libntfs-small.rlib");
        let small = vec![b's'; 2 * 1024];
        std::fs::write(&staged_small, &small).unwrap();
        let before_small = InodeStamp::at(&staged_small).unwrap();
        let rec_small = depot.put_staged_file_digest(&staged_small).unwrap();
        assert_eq!(rec_small.form, ObjectForm::Bare);
        assert!(!staged_small.exists());
        let after_small = InodeStamp::at(&depot.bare_path(&rec_small.key)).unwrap();
        assert_eq!((after_small.dev, after_small.ino), (before_small.dev, before_small.ino));

        // With packing disabled, large NTFS staged files move in place with zero second write.
        env.put(ENV_STORE_PACK, Some("0"));
        let staged_bare = stage.join("libntfs-bare.rlib");
        let bare_payload = vec![b'B'; 128 * 1024];
        std::fs::write(&staged_bare, &bare_payload).unwrap();
        let before = InodeStamp::at(&staged_bare).unwrap();
        let rec = depot.put_staged_file_digest(&staged_bare).unwrap();
        assert_eq!((rec.key, rec.form, rec.reused), (hash_of_bytes(&bare_payload), ObjectForm::Bare, false));
        assert!(!staged_bare.exists());
        let after = InodeStamp::at(&depot.bare_path(&rec.key)).unwrap();
        assert_eq!((after.dev, after.ino), (before.dev, before.ino));
    }
}
