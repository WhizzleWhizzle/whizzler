//! `WFC6` immutable `MAP_SHARED` snapshot cache + optional bounded RAM LRU tier.
//!
//! ## Binary Layout (Little-Endian)
//! - **Header (44 bytes)**:
//!   - `0..4`: `magic` = `b"WFC6"`
//!   - `4..8`: `version_flags: u32` = `1`
//!   - `8..40`: `digest: [u8; 32]` = BLAKE3 hash of `bytes[40..file_len]`
//!   - `40..44`: `entry_count: u32`
//! - **Index Table (`entry_count * 44` bytes at offset `44`)**:
//!   Sorted strictly ascending by `(id, key)`. Each record is 44 bytes:
//!   - `+0..+4`: `id: u32`
//!   - `+4..+36`: `key: [u8; 32]`
//!   - `+36..+40`: `offset: u32` (byte offset from start of file)
//!   - `+40..+44`: `length: u32` (payload byte length)
//! - **Payload Blob**: remaining bytes from `44 + entry_count * 44` to `file_len`.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use crate::hash::{self, Digest};
use crate::mmap::MappedFile;
pub use crate::ram_lru::{RamLruStats, RamLruTier};

/// 4-byte `WFC6` snapshot magic.
pub const WFC6_MAGIC: [u8; 4] = *b"WFC6";
/// Current `WFC6` header `version_flags` value (`1`; upper flag bits reserved = `0`).
pub const WFC6_VERSION_FLAGS: u32 = 1;
/// Size of the `WFC6` file header in bytes (`4 + 4 + 32 + 4 = 44`).
pub const WFC6_HEADER_SIZE: usize = 44;
/// Size of a single sorted index record in bytes (`4 + 32 + 4 + 4 = 44`).
pub const WFC6_RECORD_SIZE: usize = 44;
/// Byte offset where the BLAKE3 integrity digest begins hashing (`entry_count` + index + payloads).
pub const WFC6_DIGEST_START: usize = 40;
/// Hard 256 MiB snapshot size ceiling (`268_435_456` bytes).
pub const MAX_SNAPSHOT_BYTES: usize = 256 * 1024 * 1024;
/// Default in-RAM LRU staging tier budget (64 MiB).
pub const DEFAULT_RAM_LRU_BYTES: usize = 64 * 1024 * 1024;

/// Computes the maximum safe `WFC6` index entry decode budget dynamically scaled to
/// `snapshot_bytes` (capped by [`MAX_SNAPSHOT_BYTES`]).
#[inline]
pub const fn max_index_entries_for_snapshot(snapshot_bytes: usize) -> usize {
    let bounded = if snapshot_bytes > MAX_SNAPSHOT_BYTES {
        MAX_SNAPSHOT_BYTES
    } else {
        snapshot_bytes
    };
    bounded.saturating_sub(WFC6_HEADER_SIZE) / WFC6_RECORD_SIZE
}

/// Composite lookup key `(namespace/kind id, 32-byte digest key)`.
pub type CacheKey = (u32, Digest);

/// Summary statistics returned by atomic `WFC6` snapshot publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishStats {
    pub entries_written: u32,
    pub entries_evicted: u32,
    pub total_bytes: u64,
    pub publish_ms: u64,
    pub digest: Digest,
}

/// Typed errors returned when opening, validating, or publishing `WFC6` snapshots.
#[derive(Debug)]
pub enum ContentCacheError {
    Io(io::Error),
    TooShort {
        actual: usize,
        min: usize,
    },
    TooLarge {
        actual: u64,
        max: usize,
    },
    NotRegularFile(PathBuf),
    InvalidMagic([u8; 4]),
    UnsupportedVersionFlags(u32),
    TruncatedIndex {
        entry_count: u32,
        required: u64,
        actual: usize,
    },
    UnsortedOrDuplicateKey {
        index: usize,
    },
    OutOfBoundsPayload {
        index: usize,
        offset: u32,
        length: u32,
        payload_start: u64,
        file_len: usize,
    },
    DigestMismatch {
        expected: Digest,
        actual: Digest,
    },
    NoSnapshotPath,
    InvalidMaxSnapshotBytes(usize),
}

impl fmt::Display for ContentCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "WFC6 I/O error: {err}"),
            Self::TooShort { actual, min } => {
                write!(f, "WFC6 snapshot too short: {actual} bytes (minimum {min})")
            }
            Self::TooLarge { actual, max } => {
                write!(
                    f,
                    "WFC6 snapshot exceeds size limit: {actual} bytes (max {max})"
                )
            }
            Self::NotRegularFile(path) => {
                write!(f, "WFC6 snapshot path is not a regular file: {}", path.display())
            }
            Self::InvalidMagic(magic) => write!(f, "invalid WFC6 magic bytes: {magic:02x?}"),
            Self::UnsupportedVersionFlags(ver) => {
                write!(
                    f,
                    "unsupported WFC6 version_flags 0x{ver:08x} (expected {WFC6_VERSION_FLAGS})"
                )
            }
            Self::TruncatedIndex {
                entry_count,
                required,
                actual,
            } => write!(
                f,
                "WFC6 index truncated for {entry_count} entries: need {required} bytes, have {actual}"
            ),
            Self::UnsortedOrDuplicateKey { index } => {
                write!(
                    f,
                    "WFC6 index is not strictly ascending at record {index}"
                )
            }
            Self::OutOfBoundsPayload {
                index,
                offset,
                length,
                payload_start,
                file_len,
            } => write!(
                f,
                "WFC6 record {index} payload [{offset}..+{length}] outside valid range [{payload_start}..{file_len}]"
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "WFC6 BLAKE3 integrity check failed: expected {}, got {}",
                hash::hex_of(expected),
                hash::hex_of(actual)
            ),
            Self::NoSnapshotPath => {
                write!(f, "ContentCache has no configured snapshot file path")
            }
            Self::InvalidMaxSnapshotBytes(bytes) => {
                write!(
                    f,
                    "invalid max_snapshot_bytes {bytes} (must be between {WFC6_HEADER_SIZE} and {MAX_SNAPSHOT_BYTES})"
                )
            }
        }
    }
}

impl std::error::Error for ContentCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ContentCacheError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Clone, Copy)]
struct IndexRecord {
    id: u32,
    key: Digest,
    offset: u32,
    length: u32,
}

#[inline]
fn read_record_at(bytes: &[u8], index: usize) -> IndexRecord {
    let base = WFC6_HEADER_SIZE + index * WFC6_RECORD_SIZE;
    let rec = &bytes[base..base + WFC6_RECORD_SIZE];
    let id = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
    let mut key = [0u8; 32];
    key.copy_from_slice(&rec[4..36]);
    let offset = u32::from_le_bytes([rec[36], rec[37], rec[38], rec[39]]);
    let length = u32::from_le_bytes([rec[40], rec[41], rec[42], rec[43]]);
    IndexRecord {
        id,
        key,
        offset,
        length,
    }
}

/// Immutable, validated `MAP_SHARED` `WFC6` snapshot offering zero-copy borrowed lookups.
#[derive(Debug)]
pub struct Wfc6Snapshot {
    mapping: MappedFile,
    entry_count: u32,
    digest: Digest,
}

impl Wfc6Snapshot {
    /// Opens, maps read-only (`MAP_SHARED`), and fully validates a `WFC6` snapshot including
    /// BLAKE3 checksum verification of `bytes[40..file_len]`.
    pub fn open(path: &Path) -> Result<Self, ContentCacheError> {
        Self::open_internal(path, true)
    }

    /// Opens and validates structure/bounds/ordering of a `WFC6` snapshot without recomputing
    /// the full-file BLAKE3 checksum (for explicitly pre-verified trusted snapshots).
    pub fn open_trusted_without_checksum(path: &Path) -> Result<Self, ContentCacheError> {
        Self::open_internal(path, false)
    }

    fn open_internal(path: &Path, verify_checksum: bool) -> Result<Self, ContentCacheError> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(ContentCacheError::NotRegularFile(path.to_path_buf()));
        }
        let file_len_u64 = meta.len();
        if file_len_u64 > MAX_SNAPSHOT_BYTES as u64 {
            return Err(ContentCacheError::TooLarge {
                actual: file_len_u64,
                max: MAX_SNAPSHOT_BYTES,
            });
        }
        let file_len = file_len_u64 as usize;
        if file_len < WFC6_HEADER_SIZE {
            return Err(ContentCacheError::TooShort {
                actual: file_len,
                min: WFC6_HEADER_SIZE,
            });
        }

        let mapping = MappedFile::map_file(&file, file_len)?;
        let bytes = mapping.as_slice();

        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != WFC6_MAGIC {
            return Err(ContentCacheError::InvalidMagic(magic));
        }

        let version_flags = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version_flags != WFC6_VERSION_FLAGS {
            return Err(ContentCacheError::UnsupportedVersionFlags(version_flags));
        }

        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&bytes[8..40]);

        let entry_count = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        let max_entries = max_index_entries_for_snapshot(file_len);
        if (entry_count as usize) > max_entries {
            let required = (WFC6_HEADER_SIZE as u64).saturating_add(
                (entry_count as u64).saturating_mul(WFC6_RECORD_SIZE as u64),
            );
            return Err(ContentCacheError::TruncatedIndex {
                entry_count,
                required,
                actual: file_len,
            });
        }
        let index_bytes = (entry_count as u64)
            .checked_mul(WFC6_RECORD_SIZE as u64)
            .ok_or(ContentCacheError::TruncatedIndex {
                entry_count,
                required: u64::MAX,
                actual: file_len,
            })?;
        let payload_start = (WFC6_HEADER_SIZE as u64)
            .checked_add(index_bytes)
            .ok_or(ContentCacheError::TruncatedIndex {
                entry_count,
                required: u64::MAX,
                actual: file_len,
            })?;
        if payload_start > file_len as u64 {
            return Err(ContentCacheError::TruncatedIndex {
                entry_count,
                required: payload_start,
                actual: file_len,
            });
        }

        if verify_checksum {
            let actual_digest = hash::blake3_bytes(&bytes[WFC6_DIGEST_START..]);
            if !hash::matches(&expected_digest, &actual_digest) {
                return Err(ContentCacheError::DigestMismatch {
                    expected: expected_digest,
                    actual: actual_digest,
                });
            }
        }

        // Verify strict ascending order of `(id, key)` and payload bounds for every record.
        let mut prev_key: Option<CacheKey> = None;
        for idx in 0..(entry_count as usize) {
            let rec = read_record_at(bytes, idx);
            let cur_key = (rec.id, rec.key);
            if let Some(prev) = prev_key
                && cur_key <= prev
            {
                return Err(ContentCacheError::UnsortedOrDuplicateKey { index: idx });
            }
            prev_key = Some(cur_key);

            let off_u64 = u64::from(rec.offset);
            let len_u64 = u64::from(rec.length);
            let end_u64 = off_u64.checked_add(len_u64);
            if off_u64 < payload_start || end_u64.is_none_or(|end| end > file_len as u64) {
                return Err(ContentCacheError::OutOfBoundsPayload {
                    index: idx,
                    offset: rec.offset,
                    length: rec.length,
                    payload_start,
                    file_len,
                });
            }
        }

        Ok(Self {
            mapping,
            entry_count,
            digest: expected_digest,
        })
    }

    /// Zero-copy binary-search lookup directly into the read-only `MAP_SHARED` mapping.
    pub fn get(&self, id: u32, key: Digest) -> Option<&[u8]> {
        let (start, end) = self.find_range(id, key)?;
        Some(&self.mapping.as_slice()[start..end])
    }

    fn find_range(&self, id: u32, key: Digest) -> Option<(usize, usize)> {
        let bytes = self.mapping.as_slice();
        let mut lo = 0usize;
        let mut hi = self.entry_count as usize;
        let target = (id, key);

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = read_record_at(bytes, mid);
            match (rec.id, rec.key).cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    let start = rec.offset as usize;
                    let end = start + rec.length as usize;
                    return Some((start, end));
                }
            }
        }
        None
    }

    /// Returns `true` if `(id, key)` exists in this snapshot.
    pub fn contains(&self, id: u32, key: Digest) -> bool {
        self.find_range(id, key).is_some()
    }

    /// Returns the number of entries in this snapshot.
    pub fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Returns the total byte length of the mapped snapshot file.
    pub fn byte_len(&self) -> usize {
        self.mapping.len()
    }

    /// Returns the header's verified BLAKE3 digest of `bytes[40..file_len]`.
    pub fn digest(&self) -> Digest {
        self.digest
    }

    /// Returns an iterator yielding `(id, key, payload_slice)` in strictly ascending key order.
    pub fn iter(&self) -> Wfc6Iter<'_> {
        Wfc6Iter {
            snapshot: self,
            index: 0,
        }
    }
}

/// Zero-copy iterator over all entries in a [`Wfc6Snapshot`].
pub struct Wfc6Iter<'a> {
    snapshot: &'a Wfc6Snapshot,
    index: usize,
}

impl<'a> Iterator for Wfc6Iter<'a> {
    type Item = (u32, Digest, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.snapshot.entry_count as usize {
            return None;
        }
        let bytes = self.snapshot.mapping.as_slice();
        let rec = read_record_at(bytes, self.index);
        self.index += 1;
        let start = rec.offset as usize;
        let end = start + rec.length as usize;
        Some((rec.id, rec.key, &bytes[start..end]))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.snapshot.entry_count as usize).saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for Wfc6Iter<'_> {}

/// Zero-copy handle to a value served from either the RAM LRU tier or the `MAP_SHARED` snapshot.
#[derive(Clone)]
pub enum CacheValue {
    Ram(Arc<[u8]>),
    Mapped {
        snapshot: Arc<Wfc6Snapshot>,
        start: usize,
        end: usize,
    },
}

impl CacheValue {
    /// Returns the underlying value bytes without copying.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Ram(buf) => buf,
            Self::Mapped {
                snapshot,
                start,
                end,
            } => &snapshot.mapping.as_slice()[*start..*end],
        }
    }
}

impl Deref for CacheValue {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for CacheValue {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Debug for CacheValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CacheValue")
            .field("len", &self.as_bytes().len())
            .finish()
    }
}

/// Configuration for [`ContentCache`].
#[derive(Debug, Clone)]
pub struct ContentCacheConfig {
    /// Optional target path for the immutable `WFC6` snapshot file.
    pub snapshot_path: Option<PathBuf>,
    /// Maximum RAM LRU staging tier size in bytes (`0` disables RAM staging).
    pub ram_lru_bytes: usize,
    /// Maximum published `WFC6` snapshot file size in bytes (clamped to [`MAX_SNAPSHOT_BYTES`]).
    pub max_snapshot_bytes: usize,
}

impl Default for ContentCacheConfig {
    fn default() -> Self {
        Self {
            snapshot_path: None,
            ram_lru_bytes: DEFAULT_RAM_LRU_BYTES,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
        }
    }
}

/// Unified two-tier cache combining an optional bounded RAM LRU tier with either an immutable
/// single-file `WFC6` snapshot or a Windows-safe generation-based directory store (`snap.*.wfc6`
/// + atomic `latest` pointer file read via `fs::read`, never mapped).
#[derive(Debug)]
pub struct ContentCache {
    snapshot_path: Option<PathBuf>,
    store_dir: Option<PathBuf>,
    max_snapshot_bytes: usize,
    snapshot: RwLock<Option<Arc<Wfc6Snapshot>>>,
    has_snapshot: AtomicBool,
    active_gen_file: RwLock<Option<String>>,
    ram: Option<RamLruTier>,
    dirty_puts: AtomicU64,
    publish_lock: Mutex<()>,
}

const LATEST_POINTER_NAME: &str = "latest";
const PUBLISH_LOCK_NAME: &str = "publish.lock";
const KEEP_GENERATIONS: usize = 2;

impl ContentCache {
    /// Opens or initializes a `ContentCache` according to `config`.
    ///
    /// If `snapshot_path` exists on disk as a directory, this opens a multi-worker generation
    /// store in that directory. If it exists as a regular file, it is opened and fully validated
    /// immediately (failing closed on corruption). If it does not yet exist, the cache starts
    /// empty ready to publish as a single file.
    pub fn open(config: ContentCacheConfig) -> Result<Self, ContentCacheError> {
        let max_snapshot_bytes = config.max_snapshot_bytes;
        if !(WFC6_HEADER_SIZE..=MAX_SNAPSHOT_BYTES).contains(&max_snapshot_bytes) {
            return Err(ContentCacheError::InvalidMaxSnapshotBytes(
                max_snapshot_bytes,
            ));
        }

        if let Some(ref path) = config.snapshot_path
            && path.is_dir()
        {
            return Self::open_dir(path.clone(), config.ram_lru_bytes, max_snapshot_bytes);
        }

        let initial_snapshot = if let Some(ref path) = config.snapshot_path {
            match Wfc6Snapshot::open(path) {
                Ok(snap) => Some(Arc::new(snap)),
                Err(ContentCacheError::Io(ref err)) if err.kind() == io::ErrorKind::NotFound => {
                    None
                }
                Err(err) => return Err(err),
            }
        } else {
            None
        };

        let ram = if config.ram_lru_bytes > 0 {
            Some(RamLruTier::new(config.ram_lru_bytes))
        } else {
            None
        };

        Ok(Self {
            snapshot_path: config.snapshot_path,
            store_dir: None,
            max_snapshot_bytes,
            has_snapshot: AtomicBool::new(initial_snapshot.is_some()),
            snapshot: RwLock::new(initial_snapshot),
            active_gen_file: RwLock::new(None),
            ram,
            dirty_puts: AtomicU64::new(0),
            publish_lock: Mutex::new(()),
        })
    }

    /// Opens or initializes a multi-worker, Windows-safe generation-based `WFC6` store in `dir`.
    ///
    /// Snapshots are written as immutable `snap.<gen>.<pid>.<seq>.wfc6` files (never renamed over
    /// a file with an active `MapViewOfFile` view) and referenced by a small `latest` text file
    /// read strictly via `fs::read_to_string`.
    pub fn open_dir(
        dir: impl Into<PathBuf>,
        ram_lru_bytes: usize,
        max_snapshot_bytes: usize,
    ) -> Result<Self, ContentCacheError> {
        if !(WFC6_HEADER_SIZE..=MAX_SNAPSHOT_BYTES).contains(&max_snapshot_bytes) {
            return Err(ContentCacheError::InvalidMaxSnapshotBytes(
                max_snapshot_bytes,
            ));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir)?;

        let (initial_snap, active_name) = match load_latest_dir_snapshot(&dir) {
            Some((_gen, name, snap)) => (Some(Arc::new(snap)), Some(name)),
            None => (None, None),
        };

        let ram = if ram_lru_bytes > 0 {
            Some(RamLruTier::new(ram_lru_bytes))
        } else {
            None
        };

        Ok(Self {
            snapshot_path: None,
            store_dir: Some(dir),
            max_snapshot_bytes,
            has_snapshot: AtomicBool::new(initial_snap.is_some()),
            snapshot: RwLock::new(initial_snap),
            active_gen_file: RwLock::new(active_name),
            ram,
            dirty_puts: AtomicU64::new(0),
            publish_lock: Mutex::new(()),
        })
    }

    /// Opens or initializes a `ContentCache` at `path` with default 64 MiB RAM LRU and 256 MiB
    /// snapshot cap.
    pub fn open_at(path: impl Into<PathBuf>) -> Result<Self, ContentCacheError> {
        Self::open(ContentCacheConfig {
            snapshot_path: Some(path.into()),
            ..ContentCacheConfig::default()
        })
    }

    /// Creates a RAM-only cache (no backing snapshot path).
    pub fn in_memory(ram_lru_bytes: usize) -> Self {
        Self {
            snapshot_path: None,
            store_dir: None,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
            has_snapshot: AtomicBool::new(false),
            snapshot: RwLock::new(None),
            active_gen_file: RwLock::new(None),
            ram: if ram_lru_bytes > 0 {
                Some(RamLruTier::new(ram_lru_bytes))
            } else {
                None
            },
            dirty_puts: AtomicU64::new(0),
            publish_lock: Mutex::new(()),
        }
    }

    /// Creates a disabled no-op cache (0 RAM budget, no snapshot file).
    pub fn disabled() -> Self {
        Self::in_memory(0)
    }

    /// Looks up `(id, key)` checking the RAM LRU tier first, then the `WFC6` `MAP_SHARED` snapshot.
    pub fn get(&self, id: u32, key: Digest) -> Option<CacheValue> {
        if let Some(ref ram) = self.ram
            && let Some(buf) = ram.get(id, key)
        {
            return Some(CacheValue::Ram(buf));
        }
        if !self.has_snapshot.load(AtomicOrdering::Acquire) {
            return None;
        }
        let snap_guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        let snap = snap_guard.as_ref()?;
        let (start, end) = snap.find_range(id, key)?;
        Some(CacheValue::Mapped {
            snapshot: Arc::clone(snap),
            start,
            end,
        })
    }

    /// Stages `(id, key) -> value` in the optional RAM LRU tier prior to snapshot publication.
    ///
    /// Returns `true` if the entry was stored in RAM, or `false` if RAM staging is disabled or
    /// the entry exceeds the RAM tier budget.
    pub fn put(&self, id: u32, key: Digest, value: impl Into<Arc<[u8]>>) -> bool {
        match self.ram {
            Some(ref ram) => {
                let inserted = ram.put(id, key, value);
                if inserted {
                    self.dirty_puts.fetch_add(1, AtomicOrdering::Release);
                }
                inserted
            }
            None => false,
        }
    }

    /// Returns the number of RAM-staged insertions recorded since the last successful publish.
    #[inline]
    pub fn dirty_puts(&self) -> u64 {
        self.dirty_puts.load(AtomicOrdering::Acquire)
    }

    /// Clears staged RAM entries without dropping any active disk-backed snapshot mapping.
    pub fn clear_ram(&self) {
        if let Some(ref ram) = self.ram {
            ram.clear();
        }
        self.dirty_puts.store(0, AtomicOrdering::Release);
    }

    /// Adjusts the RAM LRU byte ceiling without wiping existing entries.
    pub fn set_ram_max_bytes(&self, max_bytes: usize) {
        if let Some(ref ram) = self.ram {
            ram.set_max_bytes(max_bytes);
        }
    }

    /// Returns `true` if this cache is backed by a multi-worker generation directory store.
    #[inline]
    pub fn is_dir_backed(&self) -> bool {
        self.store_dir.is_some()
    }

    /// Returns the backing directory path if this cache is directory-backed.
    pub fn store_dir(&self) -> Option<&Path> {
        self.store_dir.as_deref()
    }

    /// Reloads the newest immutable generation snapshot from the backing directory store if a
    /// sibling worker has published a newer `latest` pointer.
    ///
    /// Returns `true` if a newer snapshot was mapped and installed.
    pub fn reload(&self) -> bool {
        let Some(ref dir) = self.store_dir else {
            return false;
        };
        let Some((latest_gen, name)) = read_latest_pointer(dir) else {
            return false;
        };
        {
            let active = self.active_gen_file.read().unwrap_or_else(|e| e.into_inner());
            if active.as_deref() == Some(name.as_str())
                || active
                    .as_deref()
                    .and_then(parse_gen_filename_generation)
                    .is_some_and(|cur_gen| cur_gen > latest_gen)
            {
                return false;
            }
        }
        let Ok(new_snap) = open_dir_snapshot(&dir.join(&name)) else {
            return false;
        };
        let new_arc = Arc::new(new_snap);
        {
            let mut snap_guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            let mut active = self.active_gen_file.write().unwrap_or_else(|e| e.into_inner());
            if active.as_deref() == Some(name.as_str())
                || active
                    .as_deref()
                    .and_then(parse_gen_filename_generation)
                    .is_some_and(|cur_gen| cur_gen > latest_gen)
            {
                return false;
            }
            *snap_guard = Some(new_arc);
            self.has_snapshot.store(true, AtomicOrdering::Release);
            *active = Some(name);
        }
        true
    }

    /// Returns `true` when this directory-backed cache already has a published `latest` pointer.
    pub fn has_latest_pointer(&self) -> bool {
        self.store_dir
            .as_deref()
            .is_some_and(|dir| dir.join(LATEST_POINTER_NAME).is_file())
    }

    /// Returns a cloned `Arc` handle to the currently active immutable `Wfc6Snapshot`, if any.
    pub fn snapshot(&self) -> Option<Arc<Wfc6Snapshot>> {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the configured snapshot path, if any.
    pub fn snapshot_path(&self) -> Option<&Path> {
        self.snapshot_path.as_deref()
    }

    /// Returns statistics for the RAM LRU tier (or zeroes if disabled).
    pub fn ram_stats(&self) -> RamLruStats {
        self.ram
            .as_ref()
            .map(RamLruTier::stats)
            .unwrap_or_default()
    }

    /// Returns the byte length of the currently mapped snapshot, or `0` if none is active.
    pub fn active_snapshot_bytes(&self) -> usize {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |s| s.byte_len())
    }

    /// Atomically publishes merged RAM LRU + existing snapshot entries to the configured file or
    /// generation directory store and swaps the newly verified snapshot into this cache.
    pub fn publish(&self) -> Result<PublishStats, ContentCacheError> {
        self.publish_filtered(None, true)
    }

    /// Atomically publishes entries belonging to `namespace_id` (plus existing snapshot entries)
    /// to the configured file or generation directory store.
    pub fn publish_namespace(&self, namespace_id: u32) -> Result<PublishStats, ContentCacheError> {
        self.publish_filtered(Some(namespace_id), true)
    }

    /// Non-blocking variant of [`Self::publish_namespace`] for directory-backed stores: returns
    /// immediately with `io::ErrorKind::WouldBlock` if another process currently holds
    /// `publish.lock`, avoiding multi-second lock stalls during concurrent cold builds.
    pub fn try_publish_namespace(
        &self,
        namespace_id: u32,
    ) -> Result<PublishStats, ContentCacheError> {
        self.publish_filtered(Some(namespace_id), false)
    }

    fn publish_filtered(
        &self,
        only_namespace: Option<u32>,
        blocking: bool,
    ) -> Result<PublishStats, ContentCacheError> {
        if let Some(ref dir) = self.store_dir {
            return self.publish_to_dir(dir, self.max_snapshot_bytes, only_namespace, blocking);
        }
        let Some(ref path) = self.snapshot_path else {
            return Err(ContentCacheError::NoSnapshotPath);
        };
        self.publish_to_internal(path, self.max_snapshot_bytes, only_namespace)
    }

    /// Atomically publishes merged RAM LRU + existing snapshot entries to `target_path` obeying
    /// `max_snapshot_bytes`, then reloads the published snapshot into this cache.
    pub fn publish_to(
        &self,
        target_path: &Path,
        max_snapshot_bytes: usize,
    ) -> Result<PublishStats, ContentCacheError> {
        self.publish_to_internal(target_path, max_snapshot_bytes, None)
    }

    fn publish_to_dir(
        &self,
        dir: &Path,
        max_snapshot_bytes: usize,
        only_namespace: Option<u32>,
        blocking: bool,
    ) -> Result<PublishStats, ContentCacheError> {
        if !(WFC6_HEADER_SIZE..=MAX_SNAPSHOT_BYTES).contains(&max_snapshot_bytes) {
            return Err(ContentCacheError::InvalidMaxSnapshotBytes(
                max_snapshot_bytes,
            ));
        }

        let _publish_guard = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_time = Instant::now();
        fs::create_dir_all(dir)?;

        let _file_lock = acquire_dir_publish_lock(dir, blocking)?;
        let put_epoch = self.dirty_puts.load(AtomicOrdering::Acquire);

        let staged = self.snapshot_ram_filtered(only_namespace);
        let latest = read_latest_pointer(dir);
        let (cur_gen, cur_name) = match latest {
            Some((g, n)) => (g, Some(n)),
            None => (0, None),
        };
        let base_snapshot: Option<Arc<Wfc6Snapshot>> = cur_name
            .as_deref()
            .and_then(|name| {
                // Hold snapshot + active_gen_file read locks together in canonical lock order
                // so a concurrent reload() cannot swap snapshot between the check and clone.
                {
                    let snap_guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
                    let active = self
                        .active_gen_file
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    if active.as_deref() == Some(name) {
                        return snap_guard.clone();
                    }
                }
                open_dir_snapshot(&dir.join(name)).ok().map(Arc::new)
            })
            .or_else(|| self.snapshot());

        let (retained, evicted) =
            merge_snapshot_entries(staged, base_snapshot.as_ref(), max_snapshot_bytes);

        let next_gen = cur_gen.saturating_add(1);
        let (gen_name, gen_path, stats) =
            write_wfc6_generation(dir, next_gen, &retained, evicted, start_time)?;

        write_latest_pointer_atomic(dir, next_gen, &gen_name)?;

        let new_snap = Arc::new(Wfc6Snapshot::open_trusted_without_checksum(&gen_path)?);
        {
            let mut guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            let mut active = self.active_gen_file.write().unwrap_or_else(|e| e.into_inner());
            *guard = Some(new_snap);
            self.has_snapshot.store(true, AtomicOrdering::Release);
            *active = Some(gen_name.clone());
        }
        let _ = self.dirty_puts.compare_exchange(
            put_epoch,
            0,
            AtomicOrdering::Release,
            AtomicOrdering::Relaxed,
        );

        gc_old_generations(dir, &gen_name, cur_name.as_deref());
        Ok(stats)
    }

    fn snapshot_ram_filtered(&self, only_namespace: Option<u32>) -> Vec<(CacheKey, Arc<[u8]>)> {
        self.ram
            .as_ref()
            .map(|ram| ram.snapshot_mru_order(only_namespace))
            .unwrap_or_default()
    }

    fn publish_to_internal(
        &self,
        target_path: &Path,
        max_snapshot_bytes: usize,
        only_namespace: Option<u32>,
    ) -> Result<PublishStats, ContentCacheError> {
        if !(WFC6_HEADER_SIZE..=MAX_SNAPSHOT_BYTES).contains(&max_snapshot_bytes) {
            return Err(ContentCacheError::InvalidMaxSnapshotBytes(
                max_snapshot_bytes,
            ));
        }

        let _publish_guard = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_time = Instant::now();
        let put_epoch = self.dirty_puts.load(AtomicOrdering::Acquire);

        let staged = self.snapshot_ram_filtered(only_namespace);

        // Reload the latest on-disk snapshot if present so concurrent publishers' entries are
        // retained cleanly when merging, falling back to our active in-memory snapshot handle.
        let base_snapshot: Option<Arc<Wfc6Snapshot>> = match Wfc6Snapshot::open(target_path) {
            Ok(snap) => Some(Arc::new(snap)),
            Err(_) => self.snapshot(),
        };

        let (retained, evicted) =
            merge_snapshot_entries(staged, base_snapshot.as_ref(), max_snapshot_bytes);

        let stats = write_wfc6_atomic(target_path, &retained, evicted, start_time)?;

        // Reload and atomically swap the newly published immutable snapshot.
        let new_snap = Arc::new(Wfc6Snapshot::open(target_path)?);
        {
            let mut guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            *guard = Some(new_snap);
            self.has_snapshot.store(true, AtomicOrdering::Release);
        }
        let _ = self.dirty_puts.compare_exchange(
            put_epoch,
            0,
            AtomicOrdering::Release,
            AtomicOrdering::Relaxed,
        );

        Ok(stats)
    }
}

fn merge_snapshot_entries(
    staged: Vec<(CacheKey, Arc<[u8]>)>,
    base_snapshot: Option<&Arc<Wfc6Snapshot>>,
    max_snapshot_bytes: usize,
) -> (Vec<(u32, Digest, MergedPayload)>, u32) {
    // Merge with priority: newer RAM LRU entries first (already filtered by caller when
    // publishing a single namespace), then ALL existing on-disk snapshot entries across
    // namespaces. Deduplicate by `(id, key)` while enforcing `max_snapshot_bytes`.
    let mut seen: HashSet<CacheKey> = HashSet::new();
    let mut retained: Vec<(u32, Digest, MergedPayload)> = Vec::new();
    let mut total_bytes = WFC6_HEADER_SIZE;
    let mut evicted: u32 = 0;

    for (key, value) in staged {
        if !seen.insert(key) {
            continue;
        }
        let delta = WFC6_RECORD_SIZE.saturating_add(value.len());
        if total_bytes.saturating_add(delta) <= max_snapshot_bytes {
            total_bytes += delta;
            retained.push((key.0, key.1, MergedPayload::Ram(value)));
        } else {
            evicted = evicted.saturating_add(1);
        }
    }

    if let Some(snap) = base_snapshot {
        for (id, key, slice) in snap.iter() {
            if !seen.insert((id, key)) {
                continue;
            }
            let delta = WFC6_RECORD_SIZE.saturating_add(slice.len());
            if total_bytes.saturating_add(delta) <= max_snapshot_bytes {
                total_bytes += delta;
                let start = slice.as_ptr() as usize - snap.mapping.as_slice().as_ptr() as usize;
                let end = start + slice.len();
                retained.push((
                    id,
                    key,
                    MergedPayload::Mapped {
                        snapshot: Arc::clone(snap),
                        start,
                        end,
                    },
                ));
            } else {
                evicted = evicted.saturating_add(1);
            }
        }
    }

    // Sort strictly ascending by `(id, key)` as required by WFC6 binary search invariant.
    retained.sort_unstable_by_key(|a| (a.0, a.1));
    (retained, evicted)
}

fn acquire_dir_publish_lock(dir: &Path, blocking: bool) -> io::Result<File> {
    let lock_path = dir.join(PUBLISH_LOCK_NAME);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    if !blocking {
        return match file.try_lock() {
            Ok(()) => Ok(file),
            Err(fs::TryLockError::WouldBlock) => Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "WFC6 publish.lock is busy",
            )),
            Err(fs::TryLockError::Error(err)) => Err(err),
        };
    }
    let deadline = Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "timed out waiting for WFC6 publish.lock",
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(fs::TryLockError::Error(err)) => return Err(err),
        }
    }
}

fn is_valid_gen_filename(name: &str) -> bool {
    name.starts_with("snap.")
        && name.ends_with(".wfc6")
        && !name.contains(['/', '\\', '\0'])
        && !name.contains("..")
}

fn read_latest_pointer(dir: &Path) -> Option<(u64, String)> {
    let path = dir.join(LATEST_POINTER_NAME);
    let mut text = None;
    for attempt in 0..20u32 {
        match fs::read_to_string(&path) {
            Ok(s) => {
                text = Some(s);
                break;
            }
            Err(err) if is_transient_windows_sharing_err(&err) && attempt < 19 => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(_) => return None,
        }
    }
    let text = text?;
    let mut parts = text.split_whitespace();
    let generation = parts.next()?.parse::<u64>().ok()?;
    let name = parts.next()?;
    if parts.next().is_some() || !is_valid_gen_filename(name) {
        return None;
    }
    Some((generation, name.to_owned()))
}

fn parse_gen_filename_generation(name: &str) -> Option<u64> {
    name.strip_prefix("snap.")?
        .split('.')
        .next()?
        .parse::<u64>()
        .ok()
}

fn open_dir_snapshot(path: &Path) -> Result<Wfc6Snapshot, ContentCacheError> {
    let verify = crate::conductor::env_registry::flag_is_on(
        std::env::var_os("WHIZZLER_STORE_VERIFY").as_deref(),
    );
    if verify {
        Wfc6Snapshot::open(path)
    } else {
        Wfc6Snapshot::open_trusted_without_checksum(path)
    }
}

fn load_latest_dir_snapshot(dir: &Path) -> Option<(u64, String, Wfc6Snapshot)> {
    let (generation, name) = read_latest_pointer(dir)?;
    let snap = open_dir_snapshot(&dir.join(&name)).ok()?;
    Some((generation, name, snap))
}

fn write_latest_pointer_atomic(dir: &Path, generation: u64, gen_name: &str) -> io::Result<()> {
    let target = dir.join(LATEST_POINTER_NAME);
    let content = format!("{generation} {gen_name}\n");
    let (tmp_path, mut tmp_file) = create_unique_temp_sibling(dir, &target)?;
    // Rebuildable content cache: atomic rename prevents torn reads without per-crate fsync.
    let write_res = tmp_file.write_all(content.as_bytes());
    drop(tmp_file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = rename_with_retry(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn rename_with_retry(src: &Path, dst: &Path) -> io::Result<()> {
    for attempt in 0..20u32 {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_windows_sharing_err(&err) && attempt < 19 => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(err) => return Err(err),
        }
    }
    fs::rename(src, dst)
}

#[inline]
fn is_transient_windows_sharing_err(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32 | 33 | 1224))
}

fn gc_old_generations(dir: &Path, newest: &str, previous: Option<&str>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut gens: Vec<String> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| is_valid_gen_filename(name))
        .collect();
    gens.sort_unstable_by(|a, b| b.cmp(a));
    for name in gens.into_iter().skip(KEEP_GENERATIONS) {
        if name == newest || previous == Some(name.as_str()) {
            continue;
        }
        // Ignore SharingViolation / UserMappedFile for generations still mapped by sibling workers.
        if let Err(err) = fs::remove_file(dir.join(&name))
            && err.kind() != io::ErrorKind::NotFound
            && !is_transient_windows_sharing_err(&err)
        {
            let _ = err;
        }
    }
}

/// Streams a `WFC6` snapshot directly into `writer` (computing BLAKE3 incrementally and
/// backpatching bytes `8..40` on finish) without allocating a contiguous full-snapshot `Vec<u8>`.
fn stream_wfc6_to<W: Write + Seek>(
    mut writer: W,
    sorted_entries: &[(u32, Digest, MergedPayload)],
) -> io::Result<(u64, u32, Digest)> {
    let start_pos = writer.stream_position()?;
    let entry_count = u32::try_from(sorted_entries.len()).unwrap_or(u32::MAX);
    let payload_start = WFC6_HEADER_SIZE + sorted_entries.len() * WFC6_RECORD_SIZE;

    let mut header = [0u8; WFC6_HEADER_SIZE];
    header[0..4].copy_from_slice(&WFC6_MAGIC);
    header[4..8].copy_from_slice(&WFC6_VERSION_FLAGS.to_le_bytes());
    // 8..40: digest placeholder backpatched after streaming.
    header[40..44].copy_from_slice(&entry_count.to_le_bytes());

    let mut hasher = blake3::Hasher::new();
    hasher.update(&header[WFC6_DIGEST_START..]);
    writer.write_all(&header)?;

    let mut cur_offset = payload_start;
    let mut rec = [0u8; WFC6_RECORD_SIZE];
    for (id, key, payload) in sorted_entries {
        let len = payload.as_bytes().len();
        rec[0..4].copy_from_slice(&id.to_le_bytes());
        rec[4..36].copy_from_slice(key);
        rec[36..40].copy_from_slice(&(cur_offset as u32).to_le_bytes());
        rec[40..44].copy_from_slice(&(len as u32).to_le_bytes());
        hasher.update(&rec);
        writer.write_all(&rec)?;
        cur_offset += len;
    }

    for (_, _, payload) in sorted_entries {
        let bytes = payload.as_bytes();
        hasher.update(bytes);
        writer.write_all(bytes)?;
    }

    let end_pos = writer.stream_position()?;
    let digest = *hasher.finalize().as_bytes();
    writer.seek(SeekFrom::Start(start_pos + 8))?;
    writer.write_all(&digest)?;
    writer.seek(SeekFrom::Start(end_pos))?;
    writer.flush()?;

    Ok((cur_offset as u64, entry_count, digest))
}

fn write_wfc6_generation(
    dir: &Path,
    generation: u64,
    sorted_entries: &[(u32, Digest, MergedPayload)],
    entries_evicted: u32,
    start_time: Instant,
) -> Result<(String, PathBuf, PublishStats), ContentCacheError> {
    static GEN_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();

    let (gen_name, gen_path, file) = (|| -> io::Result<(String, PathBuf, File)> {
        for _ in 0..1024 {
            let seq = GEN_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let name = format!("snap.{generation:016}.{pid}.{seq}.wfc6");
            let path = dir.join(&name);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((name, path, file)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to allocate unique WFC6 generation snapshot file",
        ))
    })()?;

    // Rebuildable content cache: atomic generation file + latest pointer rename avoid fsync stalls.
    let write_res = stream_wfc6_to(BufWriter::with_capacity(64 * 1024, file), sorted_entries);
    let (total_bytes, entry_count, digest) = match write_res {
        Ok(res) => res,
        Err(err) => {
            let _ = fs::remove_file(&gen_path);
            return Err(ContentCacheError::Io(err));
        }
    };

    Ok((
        gen_name,
        gen_path,
        PublishStats {
            entries_written: entry_count,
            entries_evicted,
            total_bytes,
            publish_ms: start_time.elapsed().as_millis() as u64,
            digest,
        },
    ))
}

enum MergedPayload {
    Ram(Arc<[u8]>),
    Mapped {
        snapshot: Arc<Wfc6Snapshot>,
        start: usize,
        end: usize,
    },
}

impl MergedPayload {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Ram(buf) => buf,
            Self::Mapped {
                snapshot,
                start,
                end,
            } => &snapshot.mapping.as_slice()[*start..*end],
        }
    }
}

/// Directly publishes a batch of `(id, key, payload)` entries to `target_path` as an atomic
/// `WFC6` snapshot (deduplicating last-write-wins and enforcing `max_snapshot_bytes`).
pub fn publish_entries<B: AsRef<[u8]>>(
    target_path: &Path,
    entries: &[(u32, Digest, B)],
    max_snapshot_bytes: usize,
) -> Result<PublishStats, ContentCacheError> {
    if !(WFC6_HEADER_SIZE..=MAX_SNAPSHOT_BYTES).contains(&max_snapshot_bytes) {
        return Err(ContentCacheError::InvalidMaxSnapshotBytes(
            max_snapshot_bytes,
        ));
    }

    let start_time = Instant::now();
    let mut seen: HashSet<CacheKey> = HashSet::new();
    let mut retained: Vec<(u32, Digest, MergedPayload)> = Vec::new();
    let mut total_bytes = WFC6_HEADER_SIZE;
    let mut evicted: u32 = 0;

    // Iterate in reverse so later entries win on duplicate keys and get retention priority.
    for (id, key, payload) in entries.iter().rev() {
        if !seen.insert((*id, *key)) {
            continue;
        }
        let slice = payload.as_ref();
        let delta = WFC6_RECORD_SIZE.saturating_add(slice.len());
        if total_bytes.saturating_add(delta) <= max_snapshot_bytes {
            total_bytes += delta;
            retained.push((*id, *key, MergedPayload::Ram(Arc::from(slice))));
        } else {
            evicted = evicted.saturating_add(1);
        }
    }

    retained.sort_unstable_by_key(|a| (a.0, a.1));
    write_wfc6_atomic(target_path, &retained, evicted, start_time)
}

fn write_wfc6_atomic(
    target_path: &Path,
    sorted_entries: &[(u32, Digest, MergedPayload)],
    entries_evicted: u32,
    start_time: Instant,
) -> Result<PublishStats, ContentCacheError> {
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let (tmp_path, tmp_file) = create_unique_temp_sibling(parent, target_path)?;
    let write_res = (|| -> io::Result<(u64, u32, Digest)> {
        let mut bw = BufWriter::with_capacity(64 * 1024, tmp_file);
        let res = stream_wfc6_to(&mut bw, sorted_entries)?;
        let inner = bw.into_inner().map_err(|e| e.into_error())?;
        inner.sync_all()?;
        Ok(res)
    })();

    let (total_bytes, entry_count, digest) = match write_res {
        Ok(res) => res,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(ContentCacheError::Io(err));
        }
    };

    if let Err(err) = rename_with_retry(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ContentCacheError::Io(err));
    }

    let publish_ms = start_time.elapsed().as_millis() as u64;
    Ok(PublishStats {
        entries_written: entry_count,
        entries_evicted,
        total_bytes,
        publish_ms,
        digest,
    })
}

fn create_unique_temp_sibling(parent: &Path, target_path: &Path) -> io::Result<(PathBuf, File)> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let base_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot");

    for _ in 0..1024 {
        let seq = TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp_path = parent.join(format!(".{base_name}.wfc6.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "unable to allocate unique temporary WFC6 sibling file",
    ))
}

/// Returns the process-wide `WFC6` function cache configured from `WHIZZLER_FUNCTION_CACHE`
/// and `WHIZZLER_FUNCTION_CACHE_RAM_MB` (or an empty disabled cache if unconfigured).
pub fn global_function_cache() -> &'static ContentCache {
    static GLOBAL: OnceLock<ContentCache> = OnceLock::new();
    GLOBAL.get_or_init(|| {
        let path = std::env::var_os("WHIZZLER_FUNCTION_CACHE").and_then(|raw| {
            let s = raw.to_string_lossy();
            let trimmed = s.trim();
            if trimmed.is_empty()
                || matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "none"
                )
            {
                None
            } else {
                Some(PathBuf::from(raw))
            }
        });

        let ram_bytes = std::env::var("WHIZZLER_FUNCTION_CACHE_RAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .and_then(|mb| mb.checked_mul(1024 * 1024))
            .unwrap_or(DEFAULT_RAM_LRU_BYTES);

        match path {
            Some(p) => ContentCache::open(ContentCacheConfig {
                snapshot_path: Some(p),
                ram_lru_bytes: ram_bytes,
                max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
            })
            .unwrap_or_else(|_| ContentCache::disabled()),
            None => ContentCache::disabled(),
        }
    })
}

/// Ergonomic helper executing `f` against the process-wide `WFC6` function cache.
pub fn with_function_cache<R>(f: impl FnOnce(&ContentCache) -> R) -> R {
    f(global_function_cache())
}

/// Ergonomic helper opening a `WFC6` function cache at `path` and executing `f` against it.
pub fn with_function_cache_at<R>(
    path: impl AsRef<Path>,
    f: impl FnOnce(&ContentCache) -> R,
) -> Result<R, ContentCacheError> {
    let cache = ContentCache::open_at(path.as_ref().to_path_buf())?;
    Ok(f(&cache))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn temp_dir(name: &str) -> PathBuf {
        static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wz-runtime-wfc6-{name}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn publish_open_and_zero_copy_lookup_roundtrip() {
        let dir = temp_dir("roundtrip");
        let snap_path = dir.join("funcs.wfc6");

        let k1 = hash::blake3_bytes(b"fn_alpha");
        let k2 = hash::blake3_bytes(b"fn_beta");
        let k3 = hash::blake3_bytes(b"fn_gamma");

        let cache = ContentCache::open_at(&snap_path).unwrap();
        assert!(cache.get(1, k1).is_none());
        assert!(cache.put(1, k1, b"machine-code-alpha".to_vec()));
        assert!(cache.put(2, k2, b"machine-code-beta".to_vec()));
        assert!(cache.put(1, k3, b"machine-code-gamma".to_vec()));

        let stats = cache.publish().unwrap();
        assert_eq!(stats.entries_written, 3);
        cache.clear_ram();
        assert_eq!(cache.get(1, k1).as_deref(), Some(&b"machine-code-alpha"[..]));
        assert_eq!(stats.entries_evicted, 0);
        assert_eq!(
            stats.total_bytes as usize,
            WFC6_HEADER_SIZE
                + 3 * WFC6_RECORD_SIZE
                + "machine-code-alpha".len()
                + "machine-code-beta".len()
                + "machine-code-gamma".len()
        );

        let snap = Wfc6Snapshot::open(&snap_path).unwrap();
        assert_eq!(snap.entry_count(), 3);
        assert_eq!(snap.digest(), stats.digest);
        assert_eq!(snap.get(1, k1), Some(&b"machine-code-alpha"[..]));
        assert_eq!(snap.get(2, k2), Some(&b"machine-code-beta"[..]));
        assert_eq!(snap.get(1, k3), Some(&b"machine-code-gamma"[..]));
        assert_eq!(snap.get(99, k1), None);
        assert_eq!(snap.get(1, hash::blake3_bytes(b"missing")), None);

        // Borrowed slice points directly into the mmap region (zero copy).
        let mapped_base = snap.mapping.as_slice().as_ptr() as usize;
        let mapped_end = mapped_base + snap.byte_len();
        let val_ptr = snap.get(1, k1).unwrap().as_ptr() as usize;
        assert!(val_ptr >= mapped_base && val_ptr < mapped_end);

        // Ergonomic helper works against the published snapshot.
        let hit = with_function_cache_at(&snap_path, |c| {
            c.get(2, k2).map(|v| v.as_bytes().to_vec())
        })
        .unwrap();
        assert_eq!(hit, Some(b"machine-code-beta".to_vec()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_corrupt_header_checksum_unsorted_and_oversized_snapshots() {
        let dir = temp_dir("corrupt");
        let path = dir.join("bad.wfc6");

        // Too short.
        fs::write(&path, b"WFC6short").unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::TooShort { .. })
        ));

        // Publish a valid 2-entry snapshot to mutate.
        let k1 = [0x01; 32];
        let k2 = [0x02; 32];
        publish_entries(
            &path,
            &[(1, k1, b"aaa".as_slice()), (1, k2, b"bbb".as_slice())],
            MAX_SNAPSHOT_BYTES,
        )
        .unwrap();
        let valid_bytes = fs::read(&path).unwrap();

        // Bad magic.
        let mut bad = valid_bytes.clone();
        bad[0] = b'Z';
        fs::write(&path, &bad).unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::InvalidMagic(_))
        ));

        // Bad version flags.
        let mut bad = valid_bytes.clone();
        bad[4..8].copy_from_slice(&2u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::UnsupportedVersionFlags(2))
        ));

        // Checksum mismatch on single flipped payload bit.
        let mut bad = valid_bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        fs::write(&path, &bad).unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::DigestMismatch { .. })
        ));

        // Unsorted records with recomputed digest -> rejected!
        let mut bad = valid_bytes.clone();
        let r0 = bad[WFC6_HEADER_SIZE..WFC6_HEADER_SIZE + WFC6_RECORD_SIZE].to_vec();
        let r1 = bad[WFC6_HEADER_SIZE + WFC6_RECORD_SIZE..WFC6_HEADER_SIZE + 2 * WFC6_RECORD_SIZE]
            .to_vec();
        bad[WFC6_HEADER_SIZE..WFC6_HEADER_SIZE + WFC6_RECORD_SIZE].copy_from_slice(&r1);
        bad[WFC6_HEADER_SIZE + WFC6_RECORD_SIZE..WFC6_HEADER_SIZE + 2 * WFC6_RECORD_SIZE]
            .copy_from_slice(&r0);
        let new_digest = hash::blake3_bytes(&bad[WFC6_DIGEST_START..]);
        bad[8..40].copy_from_slice(&new_digest);
        fs::write(&path, &bad).unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::UnsortedOrDuplicateKey { index: 1 })
        ));

        // Out-of-bounds payload offset with recomputed digest -> rejected!
        let mut bad = valid_bytes.clone();
        bad[WFC6_HEADER_SIZE + 36..WFC6_HEADER_SIZE + 40]
            .copy_from_slice(&9999u32.to_le_bytes());
        let new_digest = hash::blake3_bytes(&bad[WFC6_DIGEST_START..]);
        bad[8..40].copy_from_slice(&new_digest);
        fs::write(&path, &bad).unwrap();
        assert!(matches!(
            Wfc6Snapshot::open(&path),
            Err(ContentCacheError::OutOfBoundsPayload { .. })
        ));

        // Oversized (> 256 MiB) file rejected cleanly using a sparse file.
        let big_path = dir.join("too_big.wfc6");
        let big_file = File::create(&big_path).unwrap();
        big_file
            .set_len((MAX_SNAPSHOT_BYTES as u64) + 1)
            .unwrap();
        drop(big_file);
        assert!(matches!(
            Wfc6Snapshot::open(&big_path),
            Err(ContentCacheError::TooLarge { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforces_snapshot_cap_and_ram_lru_eviction() {
        let dir = temp_dir("eviction");
        let path = dir.join("capped.wfc6");

        // RAM LRU budget of 20 bytes: inserting three 10-byte entries evicts the oldest.
        let ram = RamLruTier::new(20);
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        let k3 = [3u8; 32];
        assert!(ram.put(0, k1, vec![b'a'; 10]));
        assert!(ram.put(0, k2, vec![b'b'; 10]));
        // Touch k1 so k2 becomes least-recently-used.
        assert_eq!(ram.get(0, k1).as_deref(), Some(&[b'a'; 10][..]));
        assert!(ram.put(0, k3, vec![b'c'; 10]));
        assert!(ram.get(0, k2).is_none());
        assert!(ram.get(0, k1).is_some());
        assert!(ram.get(0, k3).is_some());
        assert_eq!(ram.stats().evictions, 1);
        // Oversized single entry returns false without thrashing.
        assert!(!ram.put(0, [4u8; 32], vec![b'd'; 25]));
        assert!(ram.get(0, k1).is_some());

        // Publish cap: header(44) + 2*(44 + 16) = 164 bytes; cap at 170 allows 2 of 3 entries.
        let entries = [
            (1, k1, vec![1u8; 16]),
            (1, k2, vec![2u8; 16]),
            (1, k3, vec![3u8; 16]),
        ];
        let stats = publish_entries(&path, &entries, 170).unwrap();
        assert_eq!(stats.entries_written, 2);
        assert_eq!(stats.entries_evicted, 1);
        assert!(stats.total_bytes <= 170);

        // Newest entries (k3, k2) retained; oldest (k1) evicted.
        let snap = Wfc6Snapshot::open(&path).unwrap();
        assert!(snap.get(1, k3).is_some());
        assert!(snap.get(1, k2).is_some());
        assert!(snap.get(1, k1).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_atomic_publish_keeps_existing_mmap_readers_safe() {
        let dir = temp_dir("concurrent");
        let path = dir.join("shared.wfc6");

        let k_init = hash::blake3_bytes(b"initial");
        publish_entries(&path, &[(1, k_init, b"v0".as_slice())], MAX_SNAPSHOT_BYTES).unwrap();
        let old_reader = Wfc6Snapshot::open(&path).unwrap();

        let threads: Vec<_> = (0..4)
            .map(|tid| {
                let path = path.clone();
                std::thread::spawn(move || {
                    for iter in 0..8u32 {
                        let key = hash::blake3_bytes(format!("t{tid}-i{iter}").as_bytes());
                        let cache = ContentCache::open_at(&path).unwrap();
                        cache.put(tid, key, format!("payload-{tid}-{iter}").into_bytes());
                        let stats = cache.publish().unwrap();
                        assert!(stats.entries_written >= 1);
                    }
                })
            })
            .collect();

        for handle in threads {
            handle.join().unwrap();
        }

        // Old MAP_SHARED reader must still observe its original immutable bytes cleanly!
        assert_eq!(old_reader.get(1, k_init), Some(&b"v0"[..]));

        // Final file on disk must be a valid verified WFC6 snapshot.
        let final_snap = Wfc6Snapshot::open(&path).unwrap();
        assert!(final_snap.entry_count() >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_store_multi_worker_concurrent_publish_reload_and_gc() {
        let dir = temp_dir("dir-multi");
        let seed = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        let k_seed = hash::blake3_bytes(b"seed");
        assert!(seed.put(2, k_seed, b"v0-seed".to_vec()));
        seed.publish().unwrap();
        let pinned_reader = seed.snapshot().expect("initial generation snapshot");

        let observer =
            ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(observer.get(2, k_seed).as_deref(), Some(&b"v0-seed"[..]));

        let threads: Vec<_> = (0..16u32)
            .map(|tid| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    let cache =
                        ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES)
                            .unwrap();
                    let k = hash::blake3_bytes(format!("worker-{tid}").as_bytes());
                    assert!(cache.put(2, k, format!("body-{tid}").into_bytes()));
                    assert_eq!(cache.dirty_puts(), 1);
                    cache.publish_namespace(2).unwrap();
                    assert_eq!(cache.dirty_puts(), 0);
                })
            })
            .collect();
        for h in threads {
            h.join().unwrap();
        }

        // Pinned view from generation 1 remains valid and immutable on Windows & Unix.
        assert_eq!(pinned_reader.get(2, k_seed), Some(&b"v0-seed"[..]));

        // Sibling observer reloads `latest` cleanly and sees all 16 workers' entries!
        assert!(observer.reload());
        assert!(!observer.reload());
        for tid in 0..16u32 {
            let k = hash::blake3_bytes(format!("worker-{tid}").as_bytes());
            let expected = format!("body-{tid}");
            assert_eq!(
                observer.get(2, k).as_deref(),
                Some(expected.as_bytes()),
                "missing entry from worker {tid}"
            );
        }

        // Release pinned reader and verify old generation count stays bounded after publish.
        drop(pinned_reader);
        observer.put(2, hash::blake3_bytes(b"final"), b"ok".to_vec());
        observer.publish_namespace(2).unwrap();
        let snap_count = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| is_valid_gen_filename(n))
            .count();
        assert!(
            snap_count <= KEEP_GENERATIONS,
            "expected GC to bound generations to <= {KEEP_GENERATIONS}, found {snap_count}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_store_publish_namespace_filters_other_namespaces_and_preserves_ram() {
        let dir = temp_dir("dir-ns");
        let cache = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        let k_obj = hash::blake3_bytes(b"obj");
        let k_mono = hash::blake3_bytes(b"mono");
        assert!(cache.put(1, k_obj, b"big-object-bytes".to_vec()));
        assert!(cache.put(2, k_mono, b"small-mono-body".to_vec()));

        let stats = cache.publish_namespace(2).unwrap();
        assert_eq!(stats.entries_written, 1);
        assert_eq!(cache.get(1, k_obj).as_deref(), Some(&b"big-object-bytes"[..]));

        let reader = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        assert!(reader.get(1, k_obj).is_none());
        assert_eq!(reader.get(2, k_mono).as_deref(), Some(&b"small-mono-body"[..]));

        // set_ram_max_bytes shrinks without clearing entries that still fit.
        cache.set_ram_max_bytes(1024);
        assert!(cache.get(2, k_mono).is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_store_publish_namespace_preserves_other_namespaces_already_on_disk() {
        let dir = temp_dir("dir-ns-preserve");
        let cache = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        let k_ns1 = hash::blake3_bytes(b"existing-ns1");
        let k_ns2 = hash::blake3_bytes(b"new-ns2");
        let k_ns3_ram = hash::blake3_bytes(b"unstaged-ns3");

        assert!(cache.put(1, k_ns1, b"ns1-on-disk".to_vec()));
        cache.publish_namespace(1).unwrap();

        assert!(cache.put(2, k_ns2, b"ns2-published".to_vec()));
        assert!(cache.put(3, k_ns3_ram, b"ns3-ram-only".to_vec()));
        cache.publish_namespace(2).unwrap();

        let reader = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(reader.get(1, k_ns1).as_deref(), Some(&b"ns1-on-disk"[..]));
        assert_eq!(reader.get(2, k_ns2).as_deref(), Some(&b"ns2-published"[..]));
        assert!(reader.get(3, k_ns3_ram).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn try_publish_namespace_returns_would_block_immediately_when_locked() {
        let dir = temp_dir("dir-try-lock");
        let cache = ContentCache::open_dir(&dir, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES).unwrap();
        let k = hash::blake3_bytes(b"contended");
        assert!(cache.put(2, k, b"payload".to_vec()));

        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(PUBLISH_LOCK_NAME))
            .unwrap();
        lock_file.try_lock().unwrap();

        let started = Instant::now();
        let err = cache.try_publish_namespace(2).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(matches!(err, ContentCacheError::Io(ref e) if e.kind() == io::ErrorKind::WouldBlock));

        let _ = lock_file.unlock();
        drop(lock_file);
        assert!(cache.try_publish_namespace(2).is_ok());
        assert!(cache.active_snapshot_bytes() > WFC6_HEADER_SIZE);

        let _ = fs::remove_dir_all(&dir);
    }
}
