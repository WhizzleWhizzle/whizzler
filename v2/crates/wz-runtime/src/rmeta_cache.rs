//! Validated `mmap` + bounded RAM LRU metadata cache (`RmetaCache`).
//!
//! Serves immutable `.rmeta` / `.rlib` files with zero heap copying while validating
//! canonical path, `(mtime, byte_len)`, and platform file identity (`dev`, `ino` on Unix)
//! on every lookup so mutations, atomic replacements, or deletions always fail closed.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File, Metadata};
use std::io;
use std::ops::Deref;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
#[cfg(not(unix))]
use std::time::SystemTime;

#[cfg(not(windows))]
use crate::mmap::MappedFile;

enum RmetaBacking {
    #[cfg(not(windows))]
    Mapped(MappedFile),
    // On Windows NTFS, keeping a `MapViewOfFile` section open on mutable `.rlib`/`.rmeta`
    // files blocks `rustc` in-place overwrites with `ERROR_USER_MAPPED_FILE` (1224).
    // Immutable `WFC6` snapshots in `content_cache` still use genuine Win32 `MapViewOfFile`.
    #[cfg(windows)]
    Owned(Box<[u8]>),
}

impl RmetaBacking {
    fn load(file: &File, len: usize) -> io::Result<Self> {
        #[cfg(not(windows))]
        {
            Ok(Self::Mapped(MappedFile::map_file(file, len)?))
        }
        #[cfg(windows)]
        {
            use std::io::Read;
            let mut buf = vec![0u8; len];
            let mut reader = file;
            reader.read_exact(&mut buf)?;
            Ok(Self::Owned(buf.into_boxed_slice()))
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(not(windows))]
            Self::Mapped(m) => m.as_slice(),
            #[cfg(windows)]
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            #[cfg(not(windows))]
            Self::Mapped(m) => m.len(),
            #[cfg(windows)]
            Self::Owned(b) => b.len(),
        }
    }
}

/// Default maximum mapped bytes retained in `RmetaCache` (256 MiB).
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Zero-copy, reference-counted slice backed by an immutable read-only `mmap` mapping.
///
/// Active readers holding an `RmetaSlice` stay memory-safe even if the backing entry is later
/// evicted or invalidated from [`RmetaCache`] by another thread.
#[derive(Clone)]
pub struct RmetaSlice {
    mapping: Arc<RmetaBacking>,
}

impl RmetaSlice {
    /// Returns the mapped file bytes with zero copying.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.mapping.as_slice()
    }

    /// Returns the byte length of the mapped file.
    #[inline]
    pub fn len(&self) -> usize {
        self.mapping.len()
    }

    /// Returns `true` if the mapped file is 0 bytes long.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mapping.len() == 0
    }
}

impl Deref for RmetaSlice {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for RmetaSlice {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Debug for RmetaSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RmetaSlice")
            .field("len", &self.len())
            .finish()
    }
}

/// Typed errors returned by [`RmetaCache`].
#[derive(Debug)]
pub enum RmetaCacheError {
    Io(io::Error),
    NotRegularFile(PathBuf),
    FileTooLarge { path: PathBuf, byte_len: u64 },
}

impl fmt::Display for RmetaCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "RmetaCache I/O error: {err}"),
            Self::NotRegularFile(path) => {
                write!(f, "RmetaCache path is not a regular file: {}", path.display())
            }
            Self::FileTooLarge { path, byte_len } => write!(
                f,
                "RmetaCache file {} ({byte_len} bytes) exceeds platform addressable size",
                path.display()
            ),
        }
    }
}

impl std::error::Error for RmetaCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for RmetaCacheError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Telemetry counters for [`RmetaCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmetaCacheStats {
    pub entries: usize,
    pub mapped_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub stale_invalidations: u64,
}

/// Stat identity of a file: a rewrite, an atomic replacement or a restore changes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStamp {
    byte_len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_sec: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(not(unix))]
    modified: Option<SystemTime>,
    #[cfg(not(unix))]
    created: Option<SystemTime>,
}

impl FileStamp {
    /// The identity of the file at `path` now; `None` when it cannot be read.
    pub fn of(path: &Path) -> Option<Self> {
        fs::metadata(path).ok().map(|meta| Self::from_metadata(&meta))
    }

    fn from_metadata(meta: &Metadata) -> Self {
        #[cfg(unix)]
        {
            Self {
                byte_len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime_sec: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                byte_len: meta.len(),
                modified: meta.modified().ok(),
                created: meta.created().ok(),
            }
        }
    }
}

struct CachedEntry {
    stamp: FileStamp,
    slice: RmetaSlice,
    lru_seq: u64,
}

struct CacheState {
    max_bytes: usize,
    mapped_bytes: usize,
    next_seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    stale_invalidations: u64,
    entries: HashMap<PathBuf, CachedEntry>,
    recency: BTreeMap<u64, PathBuf>,
}

impl CacheState {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            mapped_bytes: 0,
            next_seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            stale_invalidations: 0,
            entries: HashMap::new(),
            recency: BTreeMap::new(),
        }
    }

    fn remove_entry(&mut self, key: &Path) -> bool {
        if let Some(entry) = self.entries.remove(key) {
            self.recency.remove(&entry.lru_seq);
            self.mapped_bytes = self.mapped_bytes.saturating_sub(entry.slice.len());
            true
        } else {
            false
        }
    }

    fn lookup_validated(&mut self, canonical: &Path, stamp: FileStamp) -> Option<RmetaSlice> {
        let matches = self
            .entries
            .get(canonical)
            .map(|entry| entry.stamp == stamp);
        match matches {
            Some(true) => {
                let entry = self.entries.get_mut(canonical)?;
                self.recency.remove(&entry.lru_seq);
                self.next_seq = self.next_seq.wrapping_add(1);
                entry.lru_seq = self.next_seq;
                self.recency.insert(entry.lru_seq, canonical.to_path_buf());
                self.hits += 1;
                Some(entry.slice.clone())
            }
            Some(false) => {
                self.remove_entry(canonical);
                self.stale_invalidations += 1;
                None
            }
            None => None,
        }
    }

    fn insert(&mut self, canonical: PathBuf, stamp: FileStamp, slice: RmetaSlice) {
        let entry_len = slice.len();
        // Entries larger than max_bytes bypass cache cleanly rather than thrashing or failing.
        if entry_len > self.max_bytes {
            self.remove_entry(&canonical);
            return;
        }

        // Remove any prior entry for the same canonical path before budgeting.
        self.remove_entry(&canonical);

        while self.mapped_bytes.saturating_add(entry_len) > self.max_bytes {
            let Some((&oldest_seq, oldest_key)) = self.recency.iter().next() else {
                break;
            };
            let oldest_key = oldest_key.clone();
            self.recency.remove(&oldest_seq);
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.mapped_bytes = self.mapped_bytes.saturating_sub(evicted.slice.len());
                self.evictions += 1;
            }
        }

        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.mapped_bytes += entry_len;
        self.recency.insert(seq, canonical.clone());
        self.entries.insert(
            canonical,
            CachedEntry {
                stamp,
                slice,
                lru_seq: seq,
            },
        );
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.recency.clear();
        self.mapped_bytes = 0;
    }

    fn stats(&self) -> RmetaCacheStats {
        RmetaCacheStats {
            entries: self.entries.len(),
            mapped_bytes: self.mapped_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            stale_invalidations: self.stale_invalidations,
        }
    }
}

/// Thread-safe, stat-validated `mmap` + bounded RAM LRU metadata cache.
pub struct RmetaCache {
    state: Mutex<CacheState>,
}

impl fmt::Debug for RmetaCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RmetaCache")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for RmetaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Best-effort canonicalization for a path whose leaf (or ancestor) may have been deleted.
///
/// Walks upward to the deepest existing ancestor, canonicalizes it, and re-appends the
/// remaining trailing components (e.g. mapping `/var/folders/.../deleted.rmeta` to
/// `/private/var/folders/.../deleted.rmeta` on macOS).
fn canonicalize_missing_path(path: &Path) -> Option<PathBuf> {
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let parent = cur.parent()?;
        if parent.as_os_str().is_empty() {
            let mut base = fs::canonicalize(".").ok()?;
            for comp in tail.into_iter().rev() {
                base.push(comp);
            }
            return Some(base);
        }
        if let Ok(mut base) = fs::canonicalize(parent) {
            for comp in tail.into_iter().rev() {
                base.push(comp);
            }
            return Some(base);
        }
        cur = parent;
    }
    None
}

impl RmetaCache {
    /// Creates an `RmetaCache` with the default 256 MiB ceiling, or `WHIZZLER_RMETA_CACHE_MB`
    /// if set to a valid non-negative integer MiB value.
    pub fn new() -> Self {
        let max_bytes = std::env::var("WHIZZLER_RMETA_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .and_then(|mb| mb.checked_mul(1024 * 1024))
            .unwrap_or(DEFAULT_MAX_BYTES);
        Self::with_max_bytes(max_bytes)
    }

    /// Creates an `RmetaCache` bounded to at most `max_bytes` of mapped memory.
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState::new(max_bytes)),
        }
    }

    fn invalidate_missing(&self, path: &Path, count_stale: bool) {
        let fallback = canonicalize_missing_path(path);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = guard.remove_entry(path);
        if let Some(ref resolved) = fallback {
            removed |= guard.remove_entry(resolved);
        }
        if removed && count_stale {
            guard.stale_invalidations += 1;
        }
    }

    /// Returns a validated zero-copy [`RmetaSlice`] for `path`, mapping from disk on cache miss
    /// or after fail-closed invalidation on any file modification/replacement.
    pub fn get_or_load(&self, path: &Path) -> Result<RmetaSlice, RmetaCacheError> {
        let canonical = match fs::canonicalize(path) {
            Ok(p) => p,
            Err(err) => {
                // File may have been deleted; drop any stale entry matching its canonical path.
                self.invalidate_missing(path, true);
                return Err(RmetaCacheError::Io(err));
            }
        };

        let meta = match fs::metadata(&canonical) {
            Ok(m) => m,
            Err(err) => {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.remove_entry(&canonical) {
                    guard.stale_invalidations += 1;
                }
                return Err(RmetaCacheError::Io(err));
            }
        };
        if !meta.is_file() {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.remove_entry(&canonical) {
                guard.stale_invalidations += 1;
            }
            return Err(RmetaCacheError::NotRegularFile(canonical));
        }

        let current_stamp = FileStamp::from_metadata(&meta);
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slice) = guard.lookup_validated(&canonical, current_stamp) {
                return Ok(slice);
            }
            guard.misses += 1;
        }

        // Perform open + fstat + mmap outside the cache lock to avoid blocking concurrent hits.
        let file = File::open(&canonical)?;
        let fmeta = file.metadata()?;
        if !fmeta.is_file() {
            return Err(RmetaCacheError::NotRegularFile(canonical));
        }
        let len = usize::try_from(fmeta.len()).map_err(|_| RmetaCacheError::FileTooLarge {
            path: canonical.clone(),
            byte_len: fmeta.len(),
        })?;
        let mapped = Arc::new(RmetaBacking::load(&file, len)?);
        let fd_stamp = FileStamp::from_metadata(&fmeta);
        let slice = RmetaSlice { mapping: mapped };

        // Re-check path stat so an atomic replacement mid-open does not cache a stale inode.
        let still_current = fs::metadata(&canonical)
            .map(|m| m.is_file() && FileStamp::from_metadata(&m) == fd_stamp)
            .unwrap_or(false);
        if still_current {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(canonical, fd_stamp, slice.clone());
        }

        Ok(slice)
    }

    /// Returns a cached [`RmetaSlice`] ONLY if `path` is already cached AND passes mandatory
    /// `stat` validation (`(mtime, byte_len)` + platform file identity).
    ///
    /// Never loads from disk on miss; immediately invalidates any stale entry.
    pub fn get_cached(&self, path: &Path) -> Option<RmetaSlice> {
        let canonical = match fs::canonicalize(path) {
            Ok(p) => p,
            Err(_) => {
                self.invalidate_missing(path, true);
                return None;
            }
        };

        let meta = match fs::metadata(&canonical) {
            Ok(m) if m.is_file() => m,
            _ => {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.remove_entry(&canonical) {
                    guard.stale_invalidations += 1;
                }
                return None;
            }
        };

        let stamp = FileStamp::from_metadata(&meta);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.lookup_validated(&canonical, stamp)
    }

    /// Explicitly removes any cached mapping for `path` (best-effort canonicalization).
    pub fn invalidate(&self, path: &Path) {
        let canonical = fs::canonicalize(path)
            .ok()
            .or_else(|| canonicalize_missing_path(path));
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref c) = canonical {
            guard.remove_entry(c);
        }
        guard.remove_entry(path);
    }

    /// Clears all cached mappings while keeping existing caller-held [`RmetaSlice`]s valid.
    pub fn clear(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    /// Returns a snapshot of current cache metrics.
    pub fn stats(&self) -> RmetaCacheStats {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(name: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wz-runtime-rmeta-{name}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn canonical_path_hit_and_zero_copy_slice_lifetime() {
        let dir = temp_dir("hit");
        let path = dir.join("libfoo.rmeta");
        fs::write(&path, b"rmeta-payload-v1").unwrap();

        let cache = RmetaCache::with_max_bytes(1024 * 1024);
        assert!(cache.get_cached(&path).is_none());

        let s1 = cache.get_or_load(&path).unwrap();
        assert_eq!(s1.as_bytes(), b"rmeta-payload-v1");
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);

        // Non-canonical path with `./` resolves to the exact same canonical cache entry.
        let alias = dir.join(".").join("libfoo.rmeta");
        let s2 = cache.get_or_load(&alias).unwrap();
        assert_eq!(s2.as_bytes(), b"rmeta-payload-v1");
        assert_eq!(s1.as_bytes().as_ptr(), s2.as_bytes().as_ptr());
        assert_eq!(cache.stats().hits, 1);

        // Clearing cache keeps existing `RmetaSlice` handles valid and readable!
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(s1.as_bytes(), b"rmeta-payload-v1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_on_modification_atomic_replacement_and_deletion() {
        let dir = temp_dir("stale");
        let path = dir.join("libbar.rmeta");
        fs::write(&path, b"version-1").unwrap();

        let cache = RmetaCache::with_max_bytes(1024 * 1024);
        let old_slice = cache.get_or_load(&path).unwrap();
        assert_eq!(old_slice.as_bytes(), b"version-1");
        assert!(cache.get_cached(&path).is_some());

        // 1. Atomic replacement via rename (new inode, even with identical length!).
        let tmp = dir.join("libbar.rmeta.new");
        fs::write(&tmp, b"version-2").unwrap();
        fs::rename(&tmp, &path).unwrap();

        assert!(cache.get_cached(&path).is_none());
        assert_eq!(cache.stats().stale_invalidations, 1);

        let new_slice = cache.get_or_load(&path).unwrap();
        assert_eq!(new_slice.as_bytes(), b"version-2");
        // Old handle still safely reads its original immutable inode bytes.
        assert_eq!(old_slice.as_bytes(), b"version-1");

        // 2. In-place length modification.
        fs::write(&path, b"version-3-longer").unwrap();
        let v3 = cache.get_or_load(&path).unwrap();
        assert_eq!(v3.as_bytes(), b"version-3-longer");
        assert_eq!(cache.stats().stale_invalidations, 2);

        // 3. File deletion fails closed and invalidates cached entry.
        fs::remove_file(&path).unwrap();
        assert!(cache.get_cached(&path).is_none());
        assert!(cache.get_or_load(&path).is_err());
        assert_eq!(cache.stats().entries, 0);

        // 4. Directory rejected with NotRegularFile.
        assert!(matches!(
            cache.get_or_load(&dir),
            Err(RmetaCacheError::NotRegularFile(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_lru_eviction_and_oversized_bypass() {
        let dir = temp_dir("lru");
        let p1 = dir.join("a.rmeta");
        let p2 = dir.join("b.rmeta");
        let p3 = dir.join("c.rmeta");
        let big = dir.join("huge.rmeta");

        fs::write(&p1, vec![1u8; 40]).unwrap();
        fs::write(&p2, vec![2u8; 40]).unwrap();
        fs::write(&p3, vec![3u8; 40]).unwrap();
        fs::write(&big, vec![9u8; 120]).unwrap();

        // Ceiling of 80 bytes holds 2 x 40-byte entries.
        let cache = RmetaCache::with_max_bytes(80);
        let _ = cache.get_or_load(&p1).unwrap();
        let _ = cache.get_or_load(&p2).unwrap();
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().mapped_bytes, 80);

        // Touch p1 so p2 becomes least-recently-used.
        assert!(cache.get_cached(&p1).is_some());

        // Loading p3 evicts p2.
        let _ = cache.get_or_load(&p3).unwrap();
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get_cached(&p2).is_none());
        assert!(cache.get_cached(&p1).is_some());
        assert!(cache.get_cached(&p3).is_some());

        // Oversized file bypasses cache cleanly without evicting p1 or p3.
        let big_slice = cache.get_or_load(&big).unwrap();
        assert_eq!(big_slice.len(), 120);
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.get_cached(&big).is_none());
        assert!(cache.get_cached(&p1).is_some());
        assert!(cache.get_cached(&p3).is_some());

        let _ = fs::remove_dir_all(&dir);
    }
}
