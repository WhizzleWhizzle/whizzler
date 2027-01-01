//! In-memory source cache and fail-closed untouched-body pruner implementing
//! rustc's [`FileLoader`].
//!
//! Files with a `.rs` extension that are not flagged in the loader's dirty set
//! are served straight from a bounded process-wide RAM vault when their on-disk
//! metadata fingerprint still matches. Verbatim and speculatively pruned text
//! are stored in separate slots inside each cache entry so a verbatim read can
//! never receive pruned source. Non-`.rs` paths and dirty paths always read from
//! disk and drop any previously cached entry for their canonical path.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};
use std::{fs, io};

use rustc_span::source_map::{FileLoader, RealFileLoader};

/// Per-compile RAM source-vault telemetry counters (`WHIZZLER_TIMINGS_LOG` `snapshot` row).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VaultStats {
    pub publishes: u64,
    pub changed: u64,
    pub copied: u64,
    pub copied_bytes: u64,
    pub publish_ns: u64,
    pub ram_opens: u64,
}

pub(crate) static STAT_PUBLISHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_CHANGED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_COPIED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_COPIED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_PUBLISH_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_RAM_OPENS: AtomicU64 = AtomicU64::new(0);

/// Resets per-compile RAM source-vault counters before starting a daemon compile request.
pub fn reset_vault_stats() {
    STAT_PUBLISHES.store(0, Ordering::Relaxed);
    STAT_CHANGED.store(0, Ordering::Relaxed);
    STAT_COPIED.store(0, Ordering::Relaxed);
    STAT_COPIED_BYTES.store(0, Ordering::Relaxed);
    STAT_PUBLISH_NS.store(0, Ordering::Relaxed);
    STAT_RAM_OPENS.store(0, Ordering::Relaxed);
}

/// Captures the current per-compile RAM source-vault counters.
pub fn snapshot_vault_stats() -> VaultStats {
    VaultStats {
        publishes: STAT_PUBLISHES.load(Ordering::Relaxed),
        changed: STAT_CHANGED.load(Ordering::Relaxed),
        copied: STAT_COPIED.load(Ordering::Relaxed),
        copied_bytes: STAT_COPIED_BYTES.load(Ordering::Relaxed),
        publish_ns: STAT_PUBLISH_NS.load(Ordering::Relaxed),
        ram_opens: STAT_RAM_OPENS.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_vault_publish(bytes: u64, t0: Instant) {
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    STAT_PUBLISHES.fetch_add(1, Ordering::Relaxed);
    STAT_CHANGED.fetch_add(1, Ordering::Relaxed);
    STAT_COPIED.fetch_add(1, Ordering::Relaxed);
    STAT_COPIED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    STAT_PUBLISH_NS.fetch_add(ns, Ordering::Relaxed);
}

/// Upper bound on total UTF-8 byte weight held in the process-wide source vault (32 MiB).
const MAX_VAULT_BYTES: usize = 32 * 1024 * 1024;

/// Minimum age required for a file's mtime before caching or trusting a cached BLAKE3
/// digest, protecting against same-tick overwrites on filesystems with coarse timestamps.
const BLAKE3_MTIME_QUIESCENCE: std::time::Duration = std::time::Duration::from_secs(2);

/// Metadata snapshot used to confirm that a cached source file still matches disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileFingerprint {
    modified: Option<SystemTime>,
    byte_len: u64,
    /// On Unix and Windows NTFS/ReFS, `(dev, ino, mtime_ns, ctime_ns)` detects cross-device
    /// replacements, rename-over replacements, and same-size/same-mtime updates.
    unix_identity: (u64, u64, i128, i128),
}

impl FileFingerprint {
    pub fn capture(path: &Path) -> Option<Self> {
        #[cfg(windows)]
        {
            let id = crate::win_fs::query_file_identity(path)?;
            Some(Self {
                modified: id.modified,
                byte_len: id.len,
                unix_identity: (id.dev, id.ino, id.mtime_ns, id.ctime_ns),
            })
        }
        #[cfg(not(windows))]
        {
            let meta = fs::metadata(path).ok()?;
            #[cfg(unix)]
            let unix_identity = {
                use std::os::unix::fs::MetadataExt;
                let to_ns = |s: i64, ns: i64| i128::from(s) * 1_000_000_000 + i128::from(ns);
                (meta.dev(), meta.ino(), to_ns(meta.mtime(), meta.mtime_nsec()), to_ns(meta.ctime(), meta.ctime_nsec()))
            };
            #[cfg(not(unix))]
            let unix_identity = (0, 0, 0, 0);
            Some(Self { modified: meta.modified().ok(), byte_len: meta.len(), unix_identity })
        }
    }

    fn is_quiesced(&self, now: SystemTime) -> bool {
        self.modified
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age >= BLAKE3_MTIME_QUIESCENCE)
    }
}

struct VaultEntry {
    fingerprint: FileFingerprint,
    verbatim: Option<sync::Arc<str>>,
    pruned: Option<sync::Arc<str>>,
    /// Lazily cached raw BLAKE3 digest for a quiesced `fingerprint`.
    blake3: Option<[u8; 32]>,
    /// `true` once `prune_rust_bodies` ran on this fingerprint (`pruned: None` then means
    /// the file had no eligible bodies to prune, so callers should use `verbatim`).
    prune_computed: bool,
    weight: usize,
    /// Updated monotonically on read-lock hits so concurrent readers avoid taking a write lock.
    ticket: sync::atomic::AtomicU64,
    /// Exact key currently stored for this path in `SourceVault::recency` (mutated under write lock).
    indexed_ticket: u64,
}

impl VaultEntry {
    fn compute_weight(
        verbatim: &Option<sync::Arc<str>>,
        pruned: &Option<sync::Arc<str>>,
        blake3: &Option<[u8; 32]>,
    ) -> usize {
        let v = verbatim.as_ref().map_or(0, |s| s.len());
        let p = pruned.as_ref().map_or(0, |s| s.len());
        let b = if blake3.is_some() { 32 } else { 0 };
        v.saturating_add(p).saturating_add(b).max(1)
    }
}

/// Result of querying the pruned slot of [`SourceVault`] under a read lock.
enum PrunedSlot {
    /// Cached pruned text (actually modified from verbatim).
    Pruned(sync::Arc<str>),
    /// Pruning already ran and determined no bodies were eligible; verbatim text returned.
    Unchanged(sync::Arc<str>),
    /// Verbatim text is cached, pruning has not run yet.
    NeedPrune(sync::Arc<str>),
    /// Fingerprint mismatch or path missing.
    Miss,
}

/// Byte-bounded LRU cache keyed by canonical file path.
///
/// Cache hits run under a shared read lock, updating an atomic recency ticket and
/// cloning only an `Arc<str>` (copying the owned `String` outside the lock). Eviction
/// reconciles `recency` entries lazily under the write lock with zero unsafe code.
struct SourceVault {
    cap_bytes: usize,
    used_bytes: usize,
    next_ticket: sync::atomic::AtomicU64,
    by_path: HashMap<PathBuf, VaultEntry>,
    recency: BTreeMap<u64, PathBuf>,
}

impl SourceVault {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            next_ticket: sync::atomic::AtomicU64::new(0),
            by_path: HashMap::new(),
            recency: BTreeMap::new(),
        }
    }

    fn alloc_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, sync::atomic::Ordering::Relaxed) + 1
    }

    fn clear(&mut self) {
        self.by_path.clear();
        self.recency.clear();
        self.used_bytes = 0;
        self.next_ticket.store(0, sync::atomic::Ordering::Relaxed);
    }

    fn evict_path(&mut self, path: &Path) {
        if let Some(removed) = self.by_path.remove(path) {
            self.recency.remove(&removed.indexed_ticket);
            self.used_bytes = self.used_bytes.saturating_sub(removed.weight);
        }
    }

    fn evict_if_stale(&mut self, path: &Path, current: &FileFingerprint) {
        if self
            .by_path
            .get(path)
            .is_some_and(|entry| &entry.fingerprint != current)
        {
            self.evict_path(path);
        }
    }

    fn evict_for_weight(&mut self, weight: usize) {
        while self.used_bytes.saturating_add(weight) > self.cap_bytes {
            let Some((queued_ticket, oldest_path)) = self.recency.pop_first() else {
                break;
            };
            let latest_ticket = match self.by_path.get(&oldest_path) {
                Some(entry) => entry.ticket.load(sync::atomic::Ordering::Relaxed),
                None => continue,
            };
            if latest_ticket > queued_ticket {
                if let Some(entry) = self.by_path.get_mut(&oldest_path) {
                    entry.indexed_ticket = latest_ticket;
                }
                self.recency.insert(latest_ticket, oldest_path);
                continue;
            }
            if let Some(evicted) = self.by_path.remove(&oldest_path) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
            }
        }
    }

    /// Read-lock fast path for verbatim text: never returns pruned source.
    fn get_arc_with_blake3(
        &self,
        path: &Path,
        expected: &FileFingerprint,
    ) -> Option<(sync::Arc<str>, Option<[u8; 32]>)> {
        let entry = self.by_path.get(path)?;
        if &entry.fingerprint != expected {
            return None;
        }
        let text = entry.verbatim.as_ref()?;
        let ticket = self.alloc_ticket();
        entry.ticket.fetch_max(ticket, sync::atomic::Ordering::Relaxed);
        Some((sync::Arc::clone(text), entry.blake3))
    }

    #[cfg(test)]
    fn get_arc(&self, path: &Path, expected: &FileFingerprint) -> Option<sync::Arc<str>> {
        self.get_arc_with_blake3(path, expected).map(|(arc, _)| arc)
    }

    /// Read-lock fast path for speculatively pruned text plus any cached BLAKE3 digest.
    fn get_pruned(&self, path: &Path, expected: &FileFingerprint) -> (PrunedSlot, Option<[u8; 32]>) {
        let Some(entry) = self.by_path.get(path) else {
            return (PrunedSlot::Miss, None);
        };
        if &entry.fingerprint != expected {
            return (PrunedSlot::Miss, None);
        }
        if entry.prune_computed {
            let ticket = self.alloc_ticket();
            entry.ticket.fetch_max(ticket, sync::atomic::Ordering::Relaxed);
            if let Some(pruned) = &entry.pruned {
                return (PrunedSlot::Pruned(sync::Arc::clone(pruned)), entry.blake3);
            }
            if let Some(verbatim) = &entry.verbatim {
                return (
                    PrunedSlot::Unchanged(sync::Arc::clone(verbatim)),
                    entry.blake3,
                );
            }
            return (PrunedSlot::Miss, None);
        }
        if let Some(verbatim) = &entry.verbatim {
            let ticket = self.alloc_ticket();
            entry.ticket.fetch_max(ticket, sync::atomic::Ordering::Relaxed);
            return (
                PrunedSlot::NeedPrune(sync::Arc::clone(verbatim)),
                entry.blake3,
            );
        }
        (PrunedSlot::Miss, None)
    }

    /// Read-lock fast path for a cached BLAKE3 digest matching `expected`.
    fn get_blake3(&self, path: &Path, expected: &FileFingerprint) -> Option<(u64, String)> {
        let entry = self.by_path.get(path)?;
        if &entry.fingerprint != expected {
            return None;
        }
        let digest = entry.blake3?;
        let ticket = self.alloc_ticket();
        entry.ticket.fetch_max(ticket, sync::atomic::Ordering::Relaxed);
        Some((expected.byte_len, blake3::Hash::from(digest).to_hex().to_string()))
    }

    #[cfg(test)]
    fn retrieve(&mut self, path: &Path, expected: &FileFingerprint) -> Option<sync::Arc<str>> {
        if let Some(arc) = self.get_arc(path, expected) {
            return Some(arc);
        }
        self.evict_path(path);
        None
    }

    #[cfg(test)]
    fn record(&mut self, path: PathBuf, fingerprint: FileFingerprint, text: impl Into<sync::Arc<str>>) {
        self.record_with_blake3(path, fingerprint, text, None);
    }

    fn record_with_blake3(
        &mut self,
        path: PathBuf,
        fingerprint: FileFingerprint,
        text: impl Into<sync::Arc<str>>,
        new_blake3: Option<[u8; 32]>,
    ) {
        let text: sync::Arc<str> = text.into();
        // Preserve matching pruned/blake3 slots if already cached for the same fingerprint.
        let (preserved_pruned, preserved_blake3) = match self.by_path.get(&path) {
            Some(entry) if entry.fingerprint == fingerprint => (
                (entry.prune_computed, entry.pruned.clone()),
                new_blake3.or(entry.blake3),
            ),
            _ => ((false, None), new_blake3),
        };
        self.evict_path(&path);

        let verbatim = Some(text);
        let (prune_computed, pruned) = {
            let total = VaultEntry::compute_weight(&verbatim, &preserved_pruned.1, &None);
            if total <= self.cap_bytes {
                preserved_pruned
            } else {
                (false, None)
            }
        };
        let blake3 = if VaultEntry::compute_weight(&verbatim, &pruned, &preserved_blake3)
            <= self.cap_bytes
        {
            preserved_blake3
        } else {
            None
        };
        let weight = VaultEntry::compute_weight(&verbatim, &pruned, &blake3);
        if weight > self.cap_bytes {
            return;
        }

        self.evict_for_weight(weight);

        let ticket = self.alloc_ticket();
        self.recency.insert(ticket, path.clone());
        self.used_bytes = self.used_bytes.saturating_add(weight);
        self.by_path.insert(
            path,
            VaultEntry {
                fingerprint,
                verbatim,
                pruned,
                blake3,
                prune_computed,
                weight,
                ticket: sync::atomic::AtomicU64::new(ticket),
                indexed_ticket: ticket,
            },
        );
    }

    fn record_pruned(
        &mut self,
        path: PathBuf,
        fingerprint: FileFingerprint,
        verbatim: sync::Arc<str>,
        pruned: Option<sync::Arc<str>>,
        new_blake3: Option<[u8; 32]>,
    ) {
        let preserved_blake3 = match self.by_path.get(&path) {
            Some(entry) if entry.fingerprint == fingerprint => new_blake3.or(entry.blake3),
            _ => new_blake3,
        };
        self.evict_path(&path);

        let verbatim_opt = Some(verbatim);
        let (keep_verbatim, mut weight) = {
            let both = VaultEntry::compute_weight(&verbatim_opt, &pruned, &None);
            if both <= self.cap_bytes {
                (verbatim_opt, both)
            } else if let Some(ref p) = pruned {
                let p_only = p.len().max(1);
                if p_only <= self.cap_bytes {
                    (None, p_only)
                } else {
                    return;
                }
            } else {
                return;
            }
        };
        let blake3 = if VaultEntry::compute_weight(&keep_verbatim, &pruned, &preserved_blake3)
            <= self.cap_bytes
        {
            weight = VaultEntry::compute_weight(&keep_verbatim, &pruned, &preserved_blake3);
            preserved_blake3
        } else {
            None
        };

        self.evict_for_weight(weight);

        let ticket = self.alloc_ticket();
        self.recency.insert(ticket, path.clone());
        self.used_bytes = self.used_bytes.saturating_add(weight);
        self.by_path.insert(
            path,
            VaultEntry {
                fingerprint,
                verbatim: keep_verbatim,
                pruned,
                blake3,
                prune_computed: true,
                weight,
                ticket: sync::atomic::AtomicU64::new(ticket),
                indexed_ticket: ticket,
            },
        );
    }

    fn record_blake3(&mut self, path: PathBuf, fingerprint: FileFingerprint, blake3_bytes: [u8; 32]) {
        let blake3_opt = Some(blake3_bytes);

        let (verbatim, pruned, prune_computed) = match self.by_path.get(&path) {
            Some(entry) if entry.fingerprint == fingerprint => {
                if entry.blake3.is_some() {
                    let ticket = self.alloc_ticket();
                    entry.ticket.fetch_max(ticket, sync::atomic::Ordering::Relaxed);
                    return;
                }
                let combined =
                    VaultEntry::compute_weight(&entry.verbatim, &entry.pruned, &blake3_opt);
                if combined > self.cap_bytes {
                    // Keep existing verbatim/pruned slots intact rather than evicting them.
                    return;
                }
                (entry.verbatim.clone(), entry.pruned.clone(), entry.prune_computed)
            }
            _ => (None, None, false),
        };
        self.evict_path(&path);

        let weight = VaultEntry::compute_weight(&verbatim, &pruned, &blake3_opt);
        if weight > self.cap_bytes {
            return;
        }
        self.evict_for_weight(weight);

        let ticket = self.alloc_ticket();
        self.recency.insert(ticket, path.clone());
        self.used_bytes = self.used_bytes.saturating_add(weight);
        self.by_path.insert(
            path,
            VaultEntry {
                fingerprint,
                verbatim,
                pruned,
                blake3: blake3_opt,
                prune_computed,
                weight,
                ticket: sync::atomic::AtomicU64::new(ticket),
                indexed_ticket: ticket,
            },
        );
    }
}

static PROCESS_VAULT: sync::OnceLock<sync::RwLock<SourceVault>> = sync::OnceLock::new();

fn shared_vault() -> &'static sync::RwLock<SourceVault> {
    PROCESS_VAULT.get_or_init(|| sync::RwLock::new(SourceVault::with_capacity(MAX_VAULT_BYTES)))
}

fn read_unpoisoned(lock: &sync::RwLock<SourceVault>) -> sync::RwLockReadGuard<'_, SourceVault> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

fn write_unpoisoned(lock: &sync::RwLock<SourceVault>) -> sync::RwLockWriteGuard<'_, SourceVault> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

/// Drops every entry from the process-wide source vault.
pub fn clear_prune_cache() {
    write_unpoisoned(shared_vault()).clear();
    crate::targeted_prune::clear_targeted_prune_cache();
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
        && let Ok(canon_parent) = fs::canonicalize(parent)
    {
        return canon_parent.join(name);
    }
    path.to_path_buf()
}

fn cached_file_blake3_with_now(
    vault: &sync::RwLock<SourceVault>,
    path: &Path,
    now: SystemTime,
) -> Option<(u64, String)> {
    let canonical = canonicalize_best_effort(path);
    let fp = FileFingerprint::capture(&canonical)?;
    if !fp.is_quiesced(now) {
        return None;
    }
    read_unpoisoned(vault).get_blake3(&canonical, &fp)
}

/// Returns the cached `(size, blake3_hex)` for `path` if the process-wide vault holds a
/// quiesced entry whose exact metadata fingerprint `(len, mtime_ns, ctime_ns, dev, ino)`
/// still matches disk. Returns `None` fail-closed on any miss, mismatch, or recent mtime.
pub fn cached_file_blake3(path: &Path) -> Option<(u64, String)> {
    cached_file_blake3_with_now(shared_vault(), path, SystemTime::now())
}

fn cached_file_blake3_or_hash_with_now(
    vault: &sync::RwLock<SourceVault>,
    path: &Path,
    now: SystemTime,
) -> Result<(u64, String), String> {
    let canonical = canonicalize_best_effort(path);
    let pre_fp = match FileFingerprint::capture(&canonical) {
        Some(fp) => fp,
        None => {
            let mut guard = write_unpoisoned(vault);
            guard.evict_path(&canonical);
            if canonical != path {
                guard.evict_path(path);
            }
            return Err(format!(
                "failed to stat baseline artifact `{}`",
                path.display()
            ));
        }
    };
    let pre_quiesced = pre_fp.is_quiesced(now);
    if pre_quiesced
        && let Some(hit) = read_unpoisoned(vault).get_blake3(&canonical, &pre_fp)
    {
        return Ok(hit);
    }

    let mut f = match fs::File::open(&canonical) {
        Ok(file) => file,
        Err(e) => {
            write_unpoisoned(vault).evict_path(&canonical);
            return Err(format!(
                "failed to open baseline artifact `{}`: {e}",
                path.display()
            ));
        }
    };
    let mut hasher = blake3::Hasher::new();
    let size = io::copy(&mut f, &mut hasher).map_err(|e| {
        format!(
            "failed to hash baseline artifact `{}`: {e}",
            path.display()
        )
    })?;
    let hash = hasher.finalize();
    let digest_bytes = *hash.as_bytes();
    let digest = hash.to_hex().to_string();

    let post_fp = FileFingerprint::capture(&canonical);
    if let Some(after) = post_fp
        && pre_fp == after
        && size == after.byte_len
    {
        if after.is_quiesced(now) {
            write_unpoisoned(vault).record_blake3(canonical, after, digest_bytes);
        } else {
            write_unpoisoned(vault).evict_if_stale(&canonical, &after);
        }
    } else {
        write_unpoisoned(vault).evict_path(&canonical);
    }

    Ok((size, digest))
}

/// Returns `(size, blake3_hex)` for `path`, serving a verified quiesced entry from the
/// process-wide [`SourceVault`] when possible and falling back fail-closed to a streaming
/// BLAKE3 read otherwise.
pub fn cached_file_blake3_or_hash(path: &Path) -> Result<(u64, String), String> {
    cached_file_blake3_or_hash_with_now(shared_vault(), path, SystemTime::now())
}

/// Verifies and returns `(size, blake3_hex)` for `path`, first consulting a per-request
/// digest map populated by [`PruningFileLoader`] during the active compile request.
/// Re-stats `path` and requires an exact [`FileFingerprint`] match before trusting the
/// cached `[u8; 32]` digest, falling back fail-closed to [`cached_file_blake3_or_hash`]
/// on any miss or mismatch.
pub fn verify_or_hash_file_blake3(
    path: &Path,
    read_digests: Option<&HashMap<PathBuf, (FileFingerprint, [u8; 32])>>,
) -> Result<(u64, String), String> {
    if let Some(digests) = read_digests
        && let Some(&(recorded_fp, digest_bytes)) = digests.get(path)
        && let Some(cur_fp) = FileFingerprint::capture(path)
        && cur_fp == recorded_fp
    {
        return Ok((
            cur_fp.byte_len,
            blake3::Hash::from(digest_bytes).to_hex().to_string(),
        ));
    }
    cached_file_blake3_or_hash(path)
}

pub(crate) const PRUNED_FILE_ALLOW_ATTR: &str = "#![allow(dead_code,unused_variables,unused_imports,unused_mut,unused_assignments,unreachable_code,unreachable_patterns,unused_unsafe,unused_macros)]\n";
pub(crate) const PRUNED_BODY_STUB: &str = "{ loop {} }";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokKind {
    Ident,
    RawIdent,
    Literal,
    Punct,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Tok {
    pub(crate) kind: TokKind,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl Tok {
    pub(crate) fn text<'a>(&self, src: &'a str) -> &'a str {
        &src[self.start..self.end]
    }

    pub(crate) fn is_kw(&self, src: &str, kw: &str) -> bool {
        self.kind == TokKind::Ident && self.text(src) == kw
    }

    pub(crate) fn is_punct(&self, src: &str, p: &str) -> bool {
        self.kind == TokKind::Punct && self.text(src) == p
    }
}

/// Zero-copy slice-based scanner over Rust source text.
struct SourceScanner<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> SourceScanner<'a> {
    fn new(src: &'a str) -> Self {
        let mut pos = if src.starts_with('\u{feff}') { 3 } else { 0 };
        let head = &src[pos..];
        if head.starts_with("#!") && !head.starts_with("#![") {
            pos += head.find('\n').map_or(head.len(), |nl| nl + 1);
        }
        Self { src, pos }
    }

    fn tail(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        let trimmed = self.tail().trim_start();
        self.pos = self.src.len() - trimmed.len();
    }

    fn skip_line_comment(&mut self) -> bool {
        if let Some(after) = self.tail().strip_prefix("//") {
            let advance = after.find('\n').map_or(after.len(), |nl| nl + 1);
            self.pos += 2 + advance;
            return true;
        }
        false
    }

    fn skip_nested_comment(&mut self) -> bool {
        let Some(after) = self.tail().strip_prefix("/*") else {
            return false;
        };
        let mut rest = after;
        let mut nesting = 1usize;
        while nesting > 0 {
            match (rest.find("/*"), rest.find("*/")) {
                (Some(open), Some(close)) if open < close => {
                    nesting += 1;
                    rest = &rest[open + 2..];
                }
                (_, Some(close)) => {
                    nesting -= 1;
                    rest = &rest[close + 2..];
                }
                _ => {
                    self.pos = self.src.len();
                    return true;
                }
            }
        }
        self.pos = self.src.len() - rest.len();
        true
    }

    fn consume_escaped_delimited(&mut self, quote: u8) {
        let start_tail = self.tail();
        let mut bytes = start_tail.bytes().enumerate();
        let _ = bytes.next(); // consume opening delimiter
        while let Some((offset, ch)) = bytes.next() {
            match ch {
                b'\\' => {
                    let _ = bytes.next();
                }
                c if c == quote => {
                    self.pos += offset + 1;
                    return;
                }
                _ => {}
            }
        }
        self.pos = self.src.len();
    }

    fn consume_raw_literal(&mut self, hash_count: usize, quote_offset: usize) {
        let body = &self.tail()[quote_offset + 1..];
        let mut offset = 0usize;
        let raw_bytes = body.as_bytes();
        while let Some(rel) = body[offset..].find('"') {
            let q = offset + rel;
            let hashes_after = raw_bytes[q + 1..]
                .iter()
                .take(hash_count)
                .take_while(|&&c| c == b'#')
                .count();
            if hashes_after == hash_count {
                self.pos += quote_offset + 1 + q + 1 + hash_count;
                return;
            }
            offset = q + 1;
        }
        self.pos = self.src.len();
    }

    fn try_consume_prefixed_literal(&mut self, prefix_len: usize) -> Option<TokKind> {
        let rest = &self.tail()[prefix_len..];
        if rest.starts_with('"') {
            let start = self.pos;
            self.pos += prefix_len;
            self.consume_escaped_delimited(b'"');
            let _ = start;
            return Some(TokKind::Literal);
        }
        if prefix_len == 1 && self.tail().starts_with("b'") {
            self.pos += 1;
            self.consume_escaped_delimited(b'\'');
            return Some(TokKind::Literal);
        }
        None
    }

    fn try_raw_prefix(&mut self) -> Option<TokKind> {
        let tail = self.tail();
        let (lead, after_r) = if let Some(s) = tail.strip_prefix("br") {
            (2usize, s)
        } else if let Some(s) = tail.strip_prefix("cr") {
            (2usize, s)
        } else if let Some(s) = tail.strip_prefix('r') {
            (1usize, s)
        } else {
            return None;
        };
        let hashes = after_r.bytes().take_while(|&c| c == b'#').count();
        let after_hashes = &after_r[hashes..];
        if after_hashes.starts_with('"') {
            self.consume_raw_literal(hashes, lead + hashes);
            return Some(TokKind::Literal);
        }
        if lead == 1 && hashes == 1 {
            let mut chars = after_hashes.chars();
            if let Some(first) = chars.next()
                && (first.is_alphabetic() || first == '_')
            {
                let rest = chars.as_str();
                let tail_len = rest
                    .find(|c: char| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(rest.len());
                self.pos += 2 + first.len_utf8() + tail_len;
                return Some(TokKind::RawIdent);
            }
        }
        None
    }

    fn next_token(&mut self) -> Option<Tok> {
        loop {
            self.skip_ws();
            if self.tail().is_empty() {
                return None;
            }
            if self.skip_line_comment() || self.skip_nested_comment() {
                continue;
            }
            break;
        }
        let start = self.pos;
        let tail = self.tail();
        if tail.starts_with('"') {
            self.consume_escaped_delimited(b'"');
            return Some(Tok { kind: TokKind::Literal, start, end: self.pos });
        }
        if let Some(kind) = self.try_raw_prefix() {
            return Some(Tok { kind, start, end: self.pos });
        }
        if (tail.starts_with('b') || tail.starts_with('c'))
            && let Some(kind) = self.try_consume_prefixed_literal(1)
        {
            return Some(Tok { kind, start, end: self.pos });
        }
        if let Some(after_tick) = tail.strip_prefix('\'') {
            if after_tick.starts_with('\\') {
                self.consume_escaped_delimited(b'\'');
                return Some(Tok { kind: TokKind::Literal, start, end: self.pos });
            }
            if let Some(ch) = after_tick.chars().next()
                && after_tick[ch.len_utf8()..].starts_with('\'')
            {
                self.pos += 1 + ch.len_utf8() + 1;
                return Some(Tok { kind: TokKind::Literal, start, end: self.pos });
            }
            self.pos += 1;
            return Some(Tok { kind: TokKind::Punct, start, end: self.pos });
        }
        let first = tail.chars().next()?;
        if first.is_alphabetic() || first == '_' {
            let word_len = tail
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(tail.len());
            self.pos += word_len;
            return Some(Tok { kind: TokKind::Ident, start, end: self.pos });
        }
        if first.is_ascii_digit() {
            let num_len = tail
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(tail.len());
            self.pos += num_len;
            return Some(Tok { kind: TokKind::Literal, start, end: self.pos });
        }
        self.pos += if tail.starts_with("->") { 2 } else { first.len_utf8() };
        Some(Tok { kind: TokKind::Punct, start, end: self.pos })
    }
}

/// Tokenizes Rust source text into non-whitespace, non-comment tokens with byte spans.
pub(crate) fn lex_tokens(src: &str) -> Vec<Tok> {
    let mut scanner = SourceScanner::new(src);
    let mut tokens = Vec::with_capacity(src.len() / 5 + 8);
    while let Some(tok) = scanner.next_token() {
        tokens.push(tok);
    }
    tokens
}

/// Finds the token index of the delimiter matching `tokens[open_idx]`.
pub(crate) fn find_matching_delim(src: &str, tokens: &[Tok], open_idx: usize, open: &str, close: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
        if tok.is_punct(src, open) {
            depth += 1;
        } else if tok.is_punct(src, close) {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Returns `true` if `#[ ... ]` is safe for speculative body pruning.
fn is_safe_item_attr(src: &str, inner: &[Tok], allow_inline_hint: bool) -> bool {
    let Some(first) = inner.first() else {
        return false;
    };
    if first.kind != TokKind::Ident {
        return false;
    }
    let name = first.text(src);
    if name == "test" {
        return inner.len() == 1;
    }
    if matches!(
        name,
        "doc" | "allow" | "warn" | "expect" | "cold" | "must_use" | "cfg" | "ignore"
            | "should_panic" | "track_caller" | "deprecated"
    ) {
        if inner.len() == 1 {
            return true;
        }
        return inner[1].is_punct(src, "(") || inner[1].is_punct(src, "=");
    }
    if name == "inline" {
        if allow_inline_hint && inner.len() == 1 {
            return true;
        }
        if inner.len() == 4 && inner[1].is_punct(src, "(") && inner[3].is_punct(src, ")") {
            return inner[2].is_kw(src, "never")
                || (allow_inline_hint && inner[2].is_kw(src, "always"));
        }
    }
    false
}

/// Returns `true` if a `fn` body contains tokens that could define items, macros,
/// includes, statics, nested types/impls, or `async`/`const`/`fn` items. When
/// `allow_body_mono` is true (header-less `after_expansion` pruning), `|` and body-internal
/// `[x; N]` array repeats (classified as `ITEM_CLASS_MONO`) are allowed.
fn body_contains_sensitive_token(src: &str, body_inner: &[Tok], allow_body_mono: bool) -> bool {
    let mut bracket_depth = 0usize;
    for (idx, tok) in body_inner.iter().enumerate() {
        if tok.kind == TokKind::Punct {
            match tok.text(src) {
                "[" => bracket_depth += 1,
                "]" => bracket_depth = bracket_depth.saturating_sub(1),
                ";" if bracket_depth > 0 && !allow_body_mono => return true,
                "|" if !allow_body_mono => return true,
                _ => {}
            }
            continue;
        }
        if tok.kind != TokKind::Ident { continue; }
        let hit = match tok.text(src) {
            "macro_rules" | "macro" | "include" | "include_str" | "include_bytes" | "global_asm"
            | "mod" | "pub" | "extern" | "async" | "struct" | "enum" | "union" | "trait"
            | "impl" | "type" => true,
            "no_mangle" | "export_name" | "used" | "link_section" => bracket_depth > 0,
            "static" => !(idx > 0 && body_inner[idx - 1].is_punct(src, "'")),
            "const" => !(idx > 0 && body_inner[idx - 1].is_punct(src, "*")),
            "fn" => !body_inner.get(idx + 1).is_some_and(|t| t.is_punct(src, "(")),
            _ => false,
        };
        if hit { return true; }
    }
    false
}

/// Result of scanning an `impl` / `fn` header until a top-level `{` or `;`.
struct HeaderScan {
    term_idx: usize,
    is_brace: bool,
    has_where: bool,
    has_rpit: bool,
    ambiguous: bool,
}

/// Scans forward from `start` tracking `()`, `[]`, `{}`, and `<...>` nesting so
/// const-generic braces like `Foo<{ 1 + 1 }>` are never mistaken for item bodies.
fn scan_header_until_delim(src: &str, tokens: &[Tok], start: usize) -> Option<HeaderScan> {
    let mut j = start;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut angle = 0usize;
    let mut has_where = false;
    let mut has_rpit = false;
    let mut in_ret = false;
    let mut ambiguous = false;

    while j < tokens.len() {
        let tok = tokens[j];
        let top = paren == 0 && bracket == 0 && brace == 0 && angle == 0;
        if top && tok.is_punct(src, "{") {
            return Some(HeaderScan {
                term_idx: j,
                is_brace: true,
                has_where,
                has_rpit,
                ambiguous,
            });
        }
        if top && tok.is_punct(src, ";") {
            return Some(HeaderScan {
                term_idx: j,
                is_brace: false,
                has_where,
                has_rpit,
                ambiguous,
            });
        }
        if tok.kind == TokKind::Punct {
            match tok.text(src) {
                "(" => paren += 1,
                ")" => paren = paren.saturating_sub(1),
                "[" => bracket += 1,
                "]" => bracket = bracket.saturating_sub(1),
                "{" => brace += 1,
                "}" => {
                    if brace == 0 {
                        break;
                    }
                    brace -= 1;
                }
                "<" if brace == 0 => angle += 1,
                ">" if brace == 0 => {
                    let after_eq = j > start && tokens[j - 1].is_punct(src, "=");
                    if !after_eq {
                        if angle == 0 {
                            ambiguous = true;
                        } else {
                            angle -= 1;
                        }
                    }
                }
                "->" if top => in_ret = true,
                _ => {}
            }
        } else if top && tok.is_kw(src, "where") {
            has_where = true;
        } else if in_ret && tok.is_kw(src, "impl") {
            has_rpit = true;
        }
        j += 1;
    }
    None
}

/// Returns the byte offset immediately after any leading UTF-8 BOM and `#!...` shebang
/// line, where an inner `#![allow(...)]` attribute is guaranteed to be syntactically valid.
fn inner_attr_insert_offset(src: &str) -> usize {
    let bytes = src.as_bytes();
    let mut off = if bytes.starts_with(b"\xEF\xBB\xBF") {
        3
    } else {
        0
    };
    if bytes[off..].starts_with(b"#!") && !bytes[off..].starts_with(b"#![") {
        while off < bytes.len() && bytes[off] != b'\n' {
            off += 1;
        }
        if off < bytes.len() {
            off += 1;
        }
    }
    off
}

/// Conservative Rust function-body pruner for untouched `.rs` files during speculative
/// delta compilation (prepends `#![allow(...)]` and skips parent modules with `mod child;`).
pub fn prune_rust_bodies(src: &str) -> Option<String> {
    prune_rust_bodies_core(src, false, false)
}

/// Shared pruner core for speculative delta (`no_lint_header = false`) and targeted check
/// (`no_lint_header = true`) modes. When `strip_cfg_test` is true (non-`--test` builds),
/// untouched `#[cfg(test)]` inline `mod`/`impl`/`fn` blocks are emptied to `{}`.
pub(crate) fn prune_rust_bodies_core(
    src: &str,
    no_lint_header: bool,
    strip_cfg_test: bool,
) -> Option<String> {
    prune_rust_bodies_core_with_flags(src, no_lint_header, strip_cfg_test, false)
}

/// Extended pruner core that also prunes generic/`where`/`#[inline]` bodies and strips
/// safe item doc comments on `-O0` driver deltas (guarded fail-closed by `pruned_files`).
pub(crate) fn prune_rust_bodies_core_with_flags(
    src: &str,
    no_lint_header: bool,
    strip_cfg_test: bool,
    prune_generic_and_inline: bool,
) -> Option<String> {
    let tokens = lex_tokens(src);
    if tokens.is_empty() { return None; }

    // Bail out on `forbid(...)`, `define_opaque(...)`, or TAIT (`type X = impl ...;`).
    for pair in tokens.windows(2) {
        if (pair[0].is_kw(src, "forbid") || pair[0].is_kw(src, "define_opaque")) && pair[1].is_punct(src, "(") {
            return None;
        }
    }
    if crate::targeted_prune::contains_tait_alias(src, &tokens) { return None; }

    let mut replacements: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut scopes: Vec<bool> = vec![true]; // `true` = prunable container scope
    let (mut attrs_safe, mut has_cfg_test, mut mod_const, mut mod_async, mut mod_extern) = (true, false, false, false, false);
    let mut item_gaps: Vec<(usize, usize)> = Vec::new();
    let mut prev_tok_end: usize = 0;

    let reset_item_state = |attrs_safe: &mut bool, has_cfg_test: &mut bool, mod_const: &mut bool, mod_async: &mut bool, mod_extern: &mut bool, item_gaps: &mut Vec<(usize, usize)>| {
        (*attrs_safe, *has_cfg_test, *mod_const, *mod_async, *mod_extern) = (true, false, false, false, false);
        item_gaps.clear();
    };

    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        let in_prunable = scopes.last().copied().unwrap_or(false);
        if in_prunable && prune_generic_and_inline && tok.start > prev_tok_end {
            item_gaps.push((prev_tok_end, tok.start));
        }

        if tok.is_punct(src, "}") {
            if scopes.len() > 1 { scopes.pop(); }
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            prev_tok_end = tok.end;
            i += 1;
            continue;
        }
        if tok.is_punct(src, "{") {
            scopes.push(false);
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            prev_tok_end = tok.end;
            i += 1;
            continue;
        }
        if !in_prunable {
            // With `#![allow(...)]` enabled, out-of-line child modules inherit the header.
            if !no_lint_header && tok.is_kw(src, "mod") && i + 2 < tokens.len()
                && matches!(tokens[i + 1].kind, TokKind::Ident | TokKind::RawIdent) && tokens[i + 2].is_punct(src, ";")
            {
                return None;
            }
            prev_tok_end = tok.end;
            i += 1;
            continue;
        }
        if tok.is_punct(src, ";") {
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            prev_tok_end = tok.end;
            i += 1;
            continue;
        }

        // Inner or outer attributes `#![...]` / `#[...]`.
        if tok.is_punct(src, "#") {
            let is_inner = i + 1 < tokens.len() && tokens[i + 1].is_punct(src, "!");
            let bracket_idx = if is_inner { i + 2 } else { i + 1 };
            if bracket_idx < tokens.len() && tokens[bracket_idx].is_punct(src, "[")
                && let Some(close_idx) = find_matching_delim(src, &tokens, bracket_idx, "[", "]")
            {
                if !is_inner {
                    let inner = &tokens[bracket_idx + 1..close_idx];
                    if strip_cfg_test && crate::targeted_prune::is_cfg_test_attr(src, inner) {
                        has_cfg_test = true;
                    }
                    if !is_safe_item_attr(src, inner, prune_generic_and_inline) { attrs_safe = false; }
                } else {
                    item_gaps.clear();
                }
                prev_tok_end = tokens[close_idx].end;
                i = close_idx + 1;
                continue;
            }
            attrs_safe = false;
            prev_tok_end = tok.end;
            i += 1;
            continue;
        }

        // Visibility qualifier `pub` / `pub(...)`.
        if tok.is_kw(src, "pub") {
            prev_tok_end = tok.end;
            i += 1;
            if i < tokens.len() && tokens[i].is_punct(src, "(")
                && let Some(close_idx) = find_matching_delim(src, &tokens, i, "(", ")")
            {
                prev_tok_end = tokens[close_idx].end;
                i = close_idx + 1;
            }
            continue;
        }

        // Item modifiers.
        if tok.is_kw(src, "unsafe") || tok.is_kw(src, "default") { prev_tok_end = tok.end; i += 1; continue; }
        if tok.is_kw(src, "const") { mod_const = true; prev_tok_end = tok.end; i += 1; continue; }
        if tok.is_kw(src, "async") { mod_async = true; prev_tok_end = tok.end; i += 1; continue; }
        if tok.is_kw(src, "extern") {
            mod_extern = true;
            prev_tok_end = tok.end;
            i += 1;
            if i < tokens.len() && tokens[i].kind == TokKind::Literal { prev_tok_end = tokens[i].end; i += 1; }
            if i < tokens.len() && tokens[i].is_punct(src, "{") {
                scopes.push(false);
                reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
                prev_tok_end = tokens[i].end;
                i += 1;
            }
            continue;
        }

        // Module declaration `mod name { ... }` or out-of-line `mod name;`.
        if tok.is_kw(src, "mod") {
            let safe_mod = attrs_safe && !mod_const && !mod_async && !mod_extern;
            let drop_test = strip_cfg_test && has_cfg_test;
            if prune_generic_and_inline && attrs_safe {
                crate::targeted_prune::push_safe_doc_strips(src, &item_gaps, &mut replacements);
            }
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            let mut j = i + 1;
            while j < tokens.len() && !tokens[j].is_punct(src, "{") && !tokens[j].is_punct(src, ";") { j += 1; }
            if j < tokens.len() && tokens[j].is_punct(src, "{") {
                if drop_test && let Some(close_idx) = find_matching_delim(src, &tokens, j, "{", "}") {
                    replacements.push((tokens[j].start, tokens[close_idx].end, "{}"));
                    prev_tok_end = tokens[close_idx].end;
                    i = close_idx + 1;
                    continue;
                }
                scopes.push(safe_mod);
                prev_tok_end = tokens[j].end;
                i = j + 1;
            } else if j < tokens.len() {
                if no_lint_header { prev_tok_end = tokens[j].end; i = j + 1; } else { return None; }
            } else { break; }
            continue;
        }

        // `impl` block (respects const-generic `{ ... }` and lifetime-only `<'a>`).
        if tok.is_kw(src, "impl") {
            let safe_hdr = attrs_safe && !mod_const && !mod_async && !mod_extern;
            let drop_test = strip_cfg_test && has_cfg_test;
            if prune_generic_and_inline && attrs_safe {
                crate::targeted_prune::push_safe_doc_strips(src, &item_gaps, &mut replacements);
            }
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            let (after_gen, is_generic) = if i + 1 < tokens.len() && tokens[i + 1].is_punct(src, "<") {
                match crate::targeted_prune::scan_angle_generics(src, &tokens, i + 1) {
                    Some((close_gt, lt_only)) => (close_gt + 1, !lt_only),
                    None => (i + 1, true),
                }
            } else { (i + 1, false) };
            let Some(hdr) = scan_header_until_delim(src, &tokens, after_gen) else { break; };
            if hdr.is_brace {
                if drop_test && let Some(close_idx) = find_matching_delim(src, &tokens, hdr.term_idx, "{", "}") {
                    replacements.push((tokens[hdr.term_idx].start, tokens[close_idx].end, "{}"));
                    prev_tok_end = tokens[close_idx].end;
                    i = close_idx + 1;
                    continue;
                }
                let gen_ok = !is_generic || prune_generic_and_inline;
                let where_ok = !hdr.has_where || prune_generic_and_inline;
                scopes.push(safe_hdr && gen_ok && where_ok && !hdr.ambiguous);
                prev_tok_end = tokens[hdr.term_idx].end;
                i = hdr.term_idx + 1;
            } else { prev_tok_end = tokens[hdr.term_idx].end; i = hdr.term_idx + 1; }
            continue;
        }

        // `macro_rules!`, `macro`, `trait`, `struct`, `enum`, `union`: skip entire body.
        if tok.is_kw(src, "macro_rules") || tok.is_kw(src, "macro") {
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            let mut j = i + 1;
            while j < tokens.len() && !tokens[j].is_punct(src, "{") && !tokens[j].is_punct(src, "(") && !tokens[j].is_punct(src, "[") && !tokens[j].is_punct(src, ";") { j += 1; }
            if j >= tokens.len() { break; }
            if let Some((open, close)) = match tokens[j].text(src) { "{" => Some(("{", "}")), "(" => Some(("(", ")")), "[" => Some(("[", "]")), _ => None } {
                if let Some(close_idx) = find_matching_delim(src, &tokens, j, open, close) {
                    prev_tok_end = tokens[close_idx].end;
                    i = close_idx + 1;
                    continue;
                }
                break;
            }
            prev_tok_end = tokens[j].end;
            i = j + 1;
            continue;
        }

        if tok.is_kw(src, "trait") || tok.is_kw(src, "struct") || tok.is_kw(src, "enum") || tok.is_kw(src, "union") {
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            let mut j = i + 1;
            while j < tokens.len() && !tokens[j].is_punct(src, "{") && !tokens[j].is_punct(src, ";") { j += 1; }
            if j < tokens.len() && tokens[j].is_punct(src, "{") { scopes.push(false); prev_tok_end = tokens[j].end; i = j + 1; }
            else if j < tokens.len() { prev_tok_end = tokens[j].end; i = j + 1; } else { break; }
            continue;
        }

        // Function definition.
        if tok.is_kw(src, "fn") {
            let eligible_prefix = attrs_safe && !mod_const && !mod_async && !mod_extern;
            let drop_test = strip_cfg_test && has_cfg_test;
            if prune_generic_and_inline && attrs_safe {
                crate::targeted_prune::push_safe_doc_strips(src, &item_gaps, &mut replacements);
            }
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);

            let name_idx = i + 1;
            if name_idx >= tokens.len() { break; }
            let name_ok = matches!(tokens[name_idx].kind, TokKind::Ident | TokKind::RawIdent);
            let (lparen_idx, is_generic) = if name_ok && name_idx + 1 < tokens.len() && tokens[name_idx + 1].is_punct(src, "<") {
                match crate::targeted_prune::scan_angle_generics(src, &tokens, name_idx + 1) {
                    Some((close_gt, lt_only)) => (close_gt + 1, !lt_only),
                    None => (name_idx + 1, true),
                }
            } else { (name_idx + 1, false) };
            let paren_ok = name_ok && lparen_idx < tokens.len() && tokens[lparen_idx].is_punct(src, "(");

            let mut has_apit = false;
            let hdr_start = if paren_ok {
                match find_matching_delim(src, &tokens, lparen_idx, "(", ")") {
                    Some(close_paren) => {
                        has_apit = tokens[lparen_idx + 1..close_paren].iter().any(|t| t.is_kw(src, "impl"));
                        close_paren + 1
                    }
                    None => break,
                }
            } else { lparen_idx };

            let Some(hdr) = scan_header_until_delim(src, &tokens, hdr_start) else { break; };
            if !hdr.is_brace { prev_tok_end = tokens[hdr.term_idx].end; i = hdr.term_idx + 1; continue; }
            let body_open = hdr.term_idx;
            let Some(body_close) = find_matching_delim(src, &tokens, body_open, "{", "}") else { break; };
            let gen_ok = paren_ok && (!is_generic || prune_generic_and_inline);
            let apit_ok = !has_apit || prune_generic_and_inline;
            let where_ok = !hdr.has_where || prune_generic_and_inline;
            if drop_test {
                replacements.push((tokens[body_open].start, tokens[body_close].end, "{}"));
            } else if eligible_prefix && gen_ok && apit_ok && where_ok && !hdr.has_rpit
                && !hdr.ambiguous && !body_contains_sensitive_token(src, &tokens[body_open + 1..body_close], no_lint_header)
            {
                replacements.push((tokens[body_open].start, tokens[body_close].end, PRUNED_BODY_STUB));
            }
            prev_tok_end = tokens[body_close].end;
            i = body_close + 1;
            continue;
        }

        // Skip macro invocations (`foo!(...)`, `foo![...]`, `foo!{...}`) wholesale.
        if matches!(tok.kind, TokKind::Ident | TokKind::RawIdent) && i + 2 < tokens.len() && tokens[i + 1].is_punct(src, "!")
            && let Some((open, close)) = match tokens[i + 2].text(src) { "{" => Some(("{", "}")), "(" => Some(("(", ")")), "[" => Some(("[", "]")), _ => None }
        {
            reset_item_state(&mut attrs_safe, &mut has_cfg_test, &mut mod_const, &mut mod_async, &mut mod_extern, &mut item_gaps);
            if let Some(close_idx) = find_matching_delim(src, &tokens, i + 2, open, close) {
                prev_tok_end = tokens[close_idx].end;
                i = close_idx + 1;
                continue;
            }
            break;
        }
        if tok.is_punct(src, "(") && let Some(close_idx) = find_matching_delim(src, &tokens, i, "(", ")") { prev_tok_end = tokens[close_idx].end; i = close_idx + 1; continue; }
        if tok.is_punct(src, "[") && let Some(close_idx) = find_matching_delim(src, &tokens, i, "[", "]") { prev_tok_end = tokens[close_idx].end; i = close_idx + 1; continue; }
        prev_tok_end = tok.end;
        i += 1;
    }

    if replacements.is_empty() { return None; }

    let insert_at = if no_lint_header { 0 } else { inner_attr_insert_offset(src) };
    let extra = if no_lint_header { 64 } else { PRUNED_FILE_ALLOW_ATTR.len() + 64 };
    let mut out = String::with_capacity(src.len() / 2 + extra);
    if !no_lint_header {
        out.push_str(&src[..insert_at]);
        out.push_str(PRUNED_FILE_ALLOW_ATTR);
    }
    let mut cursor = insert_at;
    for (start, end, stub) in replacements {
        if start < cursor { continue; }
        out.push_str(&src[cursor..start]);
        out.push_str(stub);
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    Some(out)
}

/// Optional shared sink recording canonical paths whose bodies were pruned in the
/// active speculative compile request.
pub type PrunedPathsSink = sync::Arc<sync::Mutex<HashSet<PathBuf>>>;

/// Optional shared per-request sink recording `(FileFingerprint, [u8; 32])` BLAKE3
/// digests of untouched `.rs` files loaded by [`PruningFileLoader`], keyed by canonical
/// path, so `verify_untouched_sources_and_deps` can avoid re-canonicalizing and re-reading
/// files that were just read milliseconds earlier.
pub type ReadDigestsSink = sync::Arc<sync::Mutex<HashMap<PathBuf, (FileFingerprint, [u8; 32])>>>;

/// Read-through [`FileLoader`] backed by a bounded RAM cache with explicit bypass
/// for changed paths and non-`.rs` inputs, plus optional fail-closed body pruning
/// of untouched `.rs` files during speculative delta compilation.
#[derive(Debug, Clone)]
pub struct PruningFileLoader {
    bypassed: HashSet<PathBuf>,
    prune_bodies: bool,
    skip_prune: HashSet<PathBuf>,
    pruned_paths: Option<PrunedPathsSink>,
    read_digests: Option<ReadDigestsSink>,
}

impl PruningFileLoader {
    /// Creates a verbatim loader that always bypasses the cache for every path in
    /// `changed_files` as well as its canonicalized form when available.
    pub fn new(changed_files: &[PathBuf]) -> Self {
        let mut bypassed = HashSet::with_capacity(changed_files.len().saturating_mul(2));
        for item in changed_files {
            if let Ok(canonical) = fs::canonicalize(item) {
                bypassed.insert(canonical);
            }
            bypassed.insert(item.clone());
        }
        Self {
            bypassed,
            prune_bodies: false,
            skip_prune: HashSet::new(),
            pruned_paths: None,
            read_digests: None,
        }
    }

    /// Attaches a per-request digest sink to record BLAKE3 digests of untouched `.rs`
    /// files as they are loaded.
    pub fn with_read_digests(mut self, read_digests: ReadDigestsSink) -> Self {
        self.read_digests = Some(read_digests);
        self
    }

    /// Creates a loader that speculatively prunes eligible untouched `.rs` function
    /// bodies while keeping `changed_files` bypassed and `skip_prune_files` verbatim.
    pub fn new_speculative(
        changed_files: &[PathBuf],
        skip_prune_files: &HashSet<PathBuf>,
        pruned_paths: PrunedPathsSink,
    ) -> Self {
        let mut loader = Self::new(changed_files);
        loader.prune_bodies = true;
        for path in skip_prune_files {
            if let Ok(canonical) = fs::canonicalize(path) {
                loader.skip_prune.insert(canonical);
            }
            loader.skip_prune.insert(path.clone());
        }
        loader.pruned_paths = Some(pruned_paths);
        loader
    }

    fn is_bypassed(&self, raw: &Path, canonical: &Path) -> bool {
        if raw.extension().and_then(OsStr::to_str) != Some("rs") {
            return true;
        }
        self.bypassed.contains(raw) || self.bypassed.contains(canonical)
    }

    fn should_prune_path(&self, raw: &Path, canonical: &Path) -> bool {
        self.prune_bodies
            && !self.skip_prune.contains(raw)
            && !self.skip_prune.contains(canonical)
    }

    fn note_pruned(&self, canonical: &Path) {
        if let Some(sink) = &self.pruned_paths {
            sink.lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(canonical.to_path_buf());
        }
    }

    fn note_read_digest(&self, canonical: &Path, fp: FileFingerprint, digest: [u8; 32]) {
        if let Some(sink) = &self.read_digests {
            sink.lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(canonical.to_path_buf(), (fp, digest));
        }
    }

    fn note_quiesced_digest(&self, canonical: &Path, fp: FileFingerprint, blake3: Option<[u8; 32]>) {
        if let Some(bytes) = blake3 && fp.is_quiesced(SystemTime::now()) {
            self.note_read_digest(canonical, fp, bytes);
        }
    }

    fn load_source(&self, path: &Path) -> io::Result<String> {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

        if self.is_bypassed(path, &canonical) {
            let contents = RealFileLoader.read_file(path)?;
            write_unpoisoned(shared_vault()).evict_path(&canonical);
            return Ok(contents);
        }

        let want_prune = self.should_prune_path(path, &canonical);
        let pre_fp = FileFingerprint::capture(&canonical);
        if let Some(fp) = pre_fp {
            if want_prune {
                let (slot, cached_blake3) =
                    read_unpoisoned(shared_vault()).get_pruned(&canonical, &fp);
                match slot {
                    PrunedSlot::Pruned(arc) => {
                        self.note_quiesced_digest(&canonical, fp, cached_blake3);
                        STAT_RAM_OPENS.fetch_add(1, Ordering::Relaxed);
                        self.note_pruned(&canonical);
                        return Ok(arc.as_ref().to_owned());
                    }
                    PrunedSlot::Unchanged(arc) => {
                        self.note_quiesced_digest(&canonical, fp, cached_blake3);
                        STAT_RAM_OPENS.fetch_add(1, Ordering::Relaxed);
                        return Ok(arc.as_ref().to_owned());
                    }
                    PrunedSlot::NeedPrune(verbatim) => {
                        self.note_quiesced_digest(&canonical, fp, cached_blake3);
                        let pruned = prune_rust_bodies(verbatim.as_ref()).map(sync::Arc::<str>::from);
                        let out = match &pruned {
                            Some(p) => {
                                self.note_pruned(&canonical);
                                p.as_ref().to_owned()
                            }
                            None => verbatim.as_ref().to_owned(),
                        };
                        write_unpoisoned(shared_vault()).record_pruned(
                            canonical,
                            fp,
                            verbatim,
                            pruned,
                            cached_blake3,
                        );
                        STAT_RAM_OPENS.fetch_add(1, Ordering::Relaxed);
                        return Ok(out);
                    }
                    PrunedSlot::Miss => {}
                }
            } else {
                let cached = read_unpoisoned(shared_vault()).get_arc_with_blake3(&canonical, &fp);
                if let Some((arc, cached_blake3)) = cached {
                    self.note_quiesced_digest(&canonical, fp, cached_blake3);
                    STAT_RAM_OPENS.fetch_add(1, Ordering::Relaxed);
                    // Copy out of the shared `Arc<str>` only after releasing the read lock.
                    return Ok(arc.as_ref().to_owned());
                }
            }
        }

        let contents = match RealFileLoader.read_file(path) {
            Ok(text) => text,
            Err(err) => {
                write_unpoisoned(shared_vault()).evict_path(&canonical);
                return Err(err);
            }
        };
        let post_fp = FileFingerprint::capture(&canonical);
        if let (Some(before), Some(after)) = (pre_fp, post_fp)
            && before == after
        {
            let t0 = Instant::now();
            let quiesced = after.is_quiesced(SystemTime::now());
            let digest_bytes = ((self.read_digests.is_some() || quiesced)
                && contents.len() as u64 == after.byte_len)
                .then(|| *blake3::hash(contents.as_bytes()).as_bytes());
            if let Some(bytes) = digest_bytes {
                self.note_read_digest(&canonical, after, bytes);
            }
            let vault_blake3 = if quiesced { digest_bytes } else { None };
            if want_prune {
                let verbatim: sync::Arc<str> = sync::Arc::from(contents.as_str());
                let pruned = prune_rust_bodies(&contents).map(sync::Arc::<str>::from);
                let out = match &pruned {
                    Some(p) => {
                        self.note_pruned(&canonical);
                        p.as_ref().to_owned()
                    }
                    None => contents,
                };
                write_unpoisoned(shared_vault()).record_pruned(
                    canonical,
                    after,
                    verbatim,
                    pruned,
                    vault_blake3,
                );
                record_vault_publish(out.len() as u64, t0);
                return Ok(out);
            }
            write_unpoisoned(shared_vault()).record_with_blake3(
                canonical,
                after,
                contents.as_str(),
                vault_blake3,
            );
            record_vault_publish(contents.len() as u64, t0);
        } else {
            write_unpoisoned(shared_vault()).evict_path(&canonical);
            if want_prune && let Some(pruned) = prune_rust_bodies(&contents) {
                self.note_pruned(&canonical);
                return Ok(pruned);
            }
        }

        Ok(contents)
    }
}

/// Builds a boxed verbatim [`PruningFileLoader`] for rustc session config.
pub fn make_pruning_file_loader(changed_files: &[PathBuf]) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(PruningFileLoader::new(changed_files))
}

/// Builds a boxed verbatim [`PruningFileLoader`] that records untouched `.rs` BLAKE3 digests.
pub fn make_pruning_file_loader_with_digests(
    changed_files: &[PathBuf],
    read_digests: ReadDigestsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(PruningFileLoader::new(changed_files).with_read_digests(read_digests))
}

/// Builds a boxed speculative body-pruning [`PruningFileLoader`] for delta compilation.
pub fn make_speculative_pruning_file_loader(
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    pruned_paths: PrunedPathsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(PruningFileLoader::new_speculative(changed_files, skip_prune_files, pruned_paths))
}

/// Builds a boxed speculative body-pruning [`PruningFileLoader`] with digest recording.
pub fn make_speculative_pruning_file_loader_with_digests(
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    pruned_paths: PrunedPathsSink,
    read_digests: ReadDigestsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(PruningFileLoader::new_speculative(changed_files, skip_prune_files, pruned_paths).with_read_digests(read_digests))
}

impl FileLoader for PruningFileLoader {
    fn file_exists(&self, path: &Path) -> bool { RealFileLoader.file_exists(path) }
    fn current_directory(&self) -> io::Result<PathBuf> { RealFileLoader.current_directory() }
    fn read_binary_file(&self, path: &Path) -> io::Result<sync::Arc<[u8]>> { RealFileLoader.read_binary_file(path) }
    fn read_file(&self, path: &Path) -> io::Result<String> { self.load_source(path) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex, RwLock};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, UNIX_EPOCH};

    static GLOBAL_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct EphemeralDir(PathBuf);

    impl EphemeralDir {
        fn new(label: &str) -> Self {
            let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "wz_pruning_loader_{label}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create scratch directory");
            Self(dir)
        }
    }

    impl Drop for EphemeralDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn synthetic_fp(secs: u64, byte_len: u64, ino: u64) -> FileFingerprint {
        let ns = i128::from(secs) * 1_000_000_000;
        FileFingerprint {
            modified: Some(UNIX_EPOCH + Duration::from_secs(secs)),
            byte_len,
            unix_identity: (0, ino, ns, ns),
        }
    }

    #[test]
    fn vault_hit_updates_and_replaces_stale_fingerprint() {
        let mut vault = SourceVault::with_capacity(64);
        let alpha = PathBuf::from("/workspace/pkg/alpha.rs");
        let empty = PathBuf::from("/workspace/pkg/empty.rs");

        let fp_v1 = synthetic_fp(100, 14, 1);
        vault.record(alpha.clone(), fp_v1, "pub fn one(){}".to_string());
        assert_eq!(vault.used_bytes, 14);
        assert_eq!(
            vault.retrieve(&alpha, &fp_v1).as_deref(),
            Some("pub fn one(){}")
        );

        let fp_v2 = synthetic_fp(101, 14, 1);
        assert_eq!(vault.retrieve(&alpha, &fp_v2), None);
        assert_eq!(vault.used_bytes, 0);
        assert!(vault.by_path.is_empty());
        assert!(vault.recency.is_empty());

        vault.record(alpha.clone(), fp_v2, "pub fn two(){}".to_string());
        assert_eq!(
            vault.retrieve(&alpha, &fp_v2).as_deref(),
            Some("pub fn two(){}")
        );

        let fp_empty = synthetic_fp(102, 0, 2);
        vault.record(empty.clone(), fp_empty, String::new());
        assert_eq!(vault.used_bytes, 15);
        assert_eq!(vault.retrieve(&empty, &fp_empty).as_deref(), Some(""));
    }

    #[test]
    fn vault_evicts_least_recently_used_entry_when_cap_is_reached() {
        let mut vault = SourceVault::with_capacity(30);
        let p1 = PathBuf::from("/proj/first.rs");
        let p2 = PathBuf::from("/proj/second.rs");
        let p3 = PathBuf::from("/proj/third.rs");
        let p4 = PathBuf::from("/proj/fourth.rs");

        let f1 = synthetic_fp(1, 10, 11);
        let f2 = synthetic_fp(2, 10, 12);
        let f3 = synthetic_fp(3, 10, 13);
        let f4 = synthetic_fp(4, 10, 14);

        vault.record(p1.clone(), f1, "0123456789".to_string());
        vault.record(p2.clone(), f2, "abcdefghij".to_string());
        vault.record(p3.clone(), f3, "klmnopqrst".to_string());
        assert_eq!(vault.used_bytes, 30);

        // Touch p1 so p2 becomes the least-recently-used entry.
        assert_eq!(vault.retrieve(&p1, &f1).as_deref(), Some("0123456789"));

        vault.record(p4.clone(), f4, "uvwxyz0123".to_string());
        assert_eq!(vault.used_bytes, 30);
        assert!(vault.retrieve(&p2, &f2).is_none());
        assert_eq!(vault.retrieve(&p1, &f1).as_deref(), Some("0123456789"));
        assert_eq!(vault.retrieve(&p3, &f3).as_deref(), Some("klmnopqrst"));
        assert_eq!(vault.retrieve(&p4, &f4).as_deref(), Some("uvwxyz0123"));
    }

    #[test]
    fn vault_rejects_oversized_entry_and_drops_previous_version() {
        let mut vault = SourceVault::with_capacity(18);
        let big = PathBuf::from("/proj/grow.rs");
        let small = PathBuf::from("/proj/stay.rs");

        let f_big_old = synthetic_fp(5, 8, 21);
        let f_small = synthetic_fp(6, 6, 22);
        let f_big_new = synthetic_fp(7, 24, 21);

        vault.record(big.clone(), f_big_old, "fn s(){}".to_string());
        vault.record(small.clone(), f_small, "fn k()".to_string());
        assert_eq!(vault.used_bytes, 14);

        vault.record(big.clone(), f_big_new, "x".repeat(24));
        assert_eq!(vault.used_bytes, 6);
        assert!(vault.retrieve(&big, &f_big_old).is_none());
        assert!(vault.retrieve(&big, &f_big_new).is_none());
        assert_eq!(vault.retrieve(&small, &f_small).as_deref(), Some("fn k()"));

        let mut zero_cap = SourceVault::with_capacity(0);
        zero_cap.record(small, f_small, String::new());
        assert_eq!(zero_cap.used_bytes, 0);
        assert!(zero_cap.by_path.is_empty());
    }

    #[test]
    fn vault_replacement_recomputes_bytes_before_eviction() {
        let mut vault = SourceVault::with_capacity(24);
        let one = PathBuf::from("/proj/one.rs");
        let two = PathBuf::from("/proj/two.rs");

        let f_one = synthetic_fp(10, 12, 31);
        let f_two = synthetic_fp(11, 12, 32);

        vault.record(one.clone(), f_one, "block_one_12".to_string());
        vault.record(two.clone(), f_two, "block_two_12".to_string());
        assert_eq!(vault.used_bytes, 24);

        let f_one_shrunk = synthetic_fp(12, 10, 31);
        vault.record(one.clone(), f_one_shrunk, "shrunk_ten".to_string());
        assert_eq!(vault.used_bytes, 22);
        assert_eq!(vault.retrieve(&two, &f_two).as_deref(), Some("block_two_12"));

        let f_one_grown = synthetic_fp(13, 15, 31);
        vault.record(one.clone(), f_one_grown, "grown_block_015".to_string());
        assert_eq!(vault.used_bytes, 15);
        assert!(vault.retrieve(&two, &f_two).is_none());
        assert_eq!(
            vault.retrieve(&one, &f_one_grown).as_deref(),
            Some("grown_block_015")
        );
    }

    #[test]
    fn loader_bypasses_and_evicts_dirty_and_non_rs_paths() {
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();

        let dir = EphemeralDir::new("bypass");
        let rs_file = dir.0.join("unit.rs");
        let txt_file = dir.0.join("notes.toml");
        let initial = "pub fn answer() -> i32 { 7 }\n";
        let updated = "pub fn answer() -> i32 { 9 }\n";
        let toml_text = "[meta]\nkey = \"val\"\n";

        fs::write(&rs_file, initial).expect("write initial rs");
        fs::write(&txt_file, toml_text).expect("write toml");

        let clean = PruningFileLoader::new(&[]);
        assert_eq!(clean.read_file(&rs_file).expect("cache rs"), initial);
        let rs_canon = fs::canonicalize(&rs_file).expect("canon rs");
        assert!(
            read_unpoisoned(shared_vault())
                .by_path
                .contains_key(&rs_canon)
        );

        // Non-.rs file is returned verbatim and never stored in the vault.
        assert_eq!(clean.read_file(&txt_file).expect("read toml"), toml_text);
        let txt_canon = fs::canonicalize(&txt_file).expect("canon toml");
        assert!(
            !read_unpoisoned(shared_vault())
                .by_path
                .contains_key(&txt_canon)
        );

        // Seed a synthetic entry for the non-.rs path and confirm bypass evicts it.
        if let Some(fp) = FileFingerprint::capture(&txt_canon) {
            write_unpoisoned(shared_vault()).record(txt_canon.clone(), fp, "stale".to_string());
        }
        assert_eq!(clean.read_file(&txt_file).expect("bypass toml"), toml_text);
        assert!(
            !read_unpoisoned(shared_vault())
                .by_path
                .contains_key(&txt_canon)
        );

        // Dirty .rs path bypasses the vault, returns disk text, and evicts the cached copy.
        fs::write(&rs_file, updated).expect("overwrite rs");
        let dirty = PruningFileLoader::new(std::slice::from_ref(&rs_file));
        assert_eq!(dirty.read_file(&rs_file).expect("read dirty rs"), updated);
        assert!(
            !read_unpoisoned(shared_vault())
                .by_path
                .contains_key(&rs_canon)
        );

        clear_prune_cache();
    }

    #[test]
    fn loader_revalidates_modified_rs_and_clears_cache() {
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();

        let dir = EphemeralDir::new("revalidate");
        let mod_file = dir.0.join("sample.rs");
        let v1 = "pub fn value() -> u32 { 11 }\n";
        let v2 = "pub fn value() -> u32 { 1100 }\npub fn more() -> bool { true }\n";

        fs::write(&mod_file, v1).expect("write v1");
        let loader = make_pruning_file_loader(&[]);
        assert_eq!(loader.read_file(&mod_file).expect("read v1"), v1);
        assert_eq!(loader.read_file(&mod_file).expect("read v1 cached"), v1);

        fs::write(&mod_file, v2).expect("write v2");
        assert_eq!(loader.read_file(&mod_file).expect("read v2"), v2);

        clear_prune_cache();
        let vault = read_unpoisoned(shared_vault());
        assert!(vault.by_path.is_empty());
        assert_eq!(vault.used_bytes, 0);
    }

    #[test]
    fn vault_recovers_from_poisoned_rwlock() {
        let lock = Arc::new(RwLock::new(SourceVault::with_capacity(64)));
        let path = PathBuf::from("/proj/poisoned.rs");
        let fp = synthetic_fp(20, 12, 99);
        write_unpoisoned(&lock).record(path.clone(), fp, "fn ok() -> 1");

        let lock_bg = Arc::clone(&lock);
        let panicked = std::thread::spawn(move || {
            let _guard = lock_bg.write().expect("acquire write guard");
            panic!("simulated panic while holding vault write lock");
        })
        .join();
        assert!(panicked.is_err());
        assert!(lock.is_poisoned());

        assert_eq!(
            read_unpoisoned(&lock).get_arc(&path, &fp).as_deref(),
            Some("fn ok() -> 1")
        );
        let path2 = PathBuf::from("/proj/after.rs");
        let fp2 = synthetic_fp(21, 9, 100);
        write_unpoisoned(&lock).record(path2.clone(), fp2, "fn two()");
        assert_eq!(
            read_unpoisoned(&lock).get_arc(&path2, &fp2).as_deref(),
            Some("fn two()")
        );
        write_unpoisoned(&lock).clear();
        assert!(read_unpoisoned(&lock).by_path.is_empty());
    }

    #[test]
    fn loader_serves_concurrent_reads_from_arc_vault() {
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();

        let dir = EphemeralDir::new("concurrent");
        let rs_file = dir.0.join("shared.rs");
        let body = "pub fn shared() -> &'static str { \"ok\" }\n".repeat(64);
        fs::write(&rs_file, &body).expect("write shared rs");

        let loader = Arc::new(PruningFileLoader::new(&[]));
        assert_eq!(loader.read_file(&rs_file).expect("prime cache"), body);

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let loader = Arc::clone(&loader);
                let rs_file = rs_file.clone();
                let expected = body.clone();
                std::thread::spawn(move || {
                    for _ in 0..32 {
                        assert_eq!(loader.read_file(&rs_file).expect("concurrent hit"), expected);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("reader thread succeeded");
        }
        clear_prune_cache();
    }

    #[test]
    fn loader_delegates_exists_binary_and_cwd() {
        let dir = EphemeralDir::new("delegate");
        let bin_file = dir.0.join("blob.bin");
        let payload = [0xDE, 0xAD, 0xBE, 0xEF];
        fs::write(&bin_file, payload).expect("write bin");

        let loader = PruningFileLoader::new(&[]);
        assert!(loader.file_exists(&bin_file));
        assert!(!loader.file_exists(&dir.0.join("absent.bin")));
        assert_eq!(
            &*loader.read_binary_file(&bin_file).expect("read binary"),
            &payload
        );
        assert_eq!(
            loader.current_directory().expect("loader cwd"),
            std::env::current_dir().expect("std cwd")
        );
    }

    #[test]
    fn pruner_rewrites_plain_bodies_and_skips_unsafe_forms() {
        let src = r##"//! module doc
#[inline(never)]
pub fn plain(x: u64) -> u64 {
    let s = "not } a { brace fn skip() { 1 } forbid(";
    let r = r#"raw "string" } /* not comment */"#;
    let c = '}';
    /* outer /* nested */ comment */
    let _ = (s, r, c);
    x + 42
}

pub fn rpit() -> impl Iterator<Item = u32> {
    0..3
}

pub fn apit(x: impl Into<i32>) -> i32 {
    x.into()
}

pub const fn konst() -> u32 {
    7
}

pub async fn asynk() -> u32 {
    8
}

#[inline]
pub fn hinted() -> u32 {
    9
}

#[inline(always)]
pub fn always_inlined() -> u32 {
    10
}

#[unsafe(naked)]
pub fn naked_fn() {}

#[no_mangle]
pub fn exported() -> u32 {
    11
}

#[my_proc_attr]
pub fn attr_macro_fn() -> u32 {
    12
}

pub fn generic<T>(x: T) -> T {
    x
}

pub struct S;
impl S {
    pub fn inherent(&self) -> u32 {
        13
    }
}

impl<T> From<T> for S {
    fn from(_: T) -> S {
        S
    }
}

pub trait Tr {
    fn default_method(&self) -> u32 {
        14
    }
}

macro_rules! mk {
    () => {
        pub fn from_macro() -> u32 {
            15
        }
    };
}

pub fn has_include() -> &'static str {
    include_str!("data.txt")
}

pub fn has_nested_pub() -> u32 {
    pub struct Inner;
    let _ = Inner;
    16
}

pub mod nested {
    pub fn inside_mod() -> u32 {
        17
    }
}
"##;
        let pruned = prune_rust_bodies(src).expect("plain bodies should be pruned");
        assert!(pruned.starts_with("#![allow("), "header injected: {pruned}");
        assert!(
            pruned.contains("pub fn plain(x: u64) -> u64 { loop {} }"),
            "{pruned}"
        );
        assert!(pruned.contains("pub fn inherent(&self) -> u32 { loop {} }"), "{pruned}");
        assert!(pruned.contains("pub fn inside_mod() -> u32 { loop {} }"), "{pruned}");
        // Every skipped form keeps its original body intact.
        for kept in [
            "0..3",
            "x.into()",
            "    7\n",
            "    8\n",
            "    9\n",
            "    10\n",
            "    11\n",
            "    12\n",
            "    x\n",
            "        S\n",
            "        14\n",
            "            15\n",
            "include_str!(\"data.txt\")",
            "pub struct Inner;",
        ] {
            assert!(pruned.contains(kept), "missing skipped body `{kept}` in:\n{pruned}");
        }
    }

    #[test]
    fn pruner_bails_out_on_forbid_and_keeps_verbatim_vault_isolated() {
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();

        let forbid_src = "#![forbid(dead_code)]\npub fn f() -> u32 { 1 }\n";
        assert_eq!(prune_rust_bodies(forbid_src), None);

        let dir = EphemeralDir::new("vault_isolation");
        let rs_file = dir.0.join("stable.rs");
        let orig = "pub fn compute(x: u64) -> u64 { x.wrapping_mul(3) }\n";
        fs::write(&rs_file, orig).expect("write stable.rs");

        // Speculative read serves pruned source and records the canonical path.
        let sink = Arc::new(Mutex::new(HashSet::new()));
        let spec_loader =
            make_speculative_pruning_file_loader(&[], &HashSet::new(), Arc::clone(&sink));
        let pruned_text = spec_loader.read_file(&rs_file).expect("speculative read");
        assert!(pruned_text.contains("{ loop {} }"), "{pruned_text}");
        let canon = fs::canonicalize(&rs_file).expect("canon");
        assert!(sink.lock().unwrap().contains(&canon));

        // Second speculative read hits RAM pruned slot and still records the path.
        let sink2 = Arc::new(Mutex::new(HashSet::new()));
        let spec_loader2 =
            make_speculative_pruning_file_loader(&[], &HashSet::new(), Arc::clone(&sink2));
        assert_eq!(
            spec_loader2.read_file(&rs_file).expect("speculative cache hit"),
            pruned_text
        );
        assert!(sink2.lock().unwrap().contains(&canon));

        // Verbatim read MUST NEVER return pruned source!
        let verbatim_loader = make_pruning_file_loader(&[]);
        assert_eq!(
            verbatim_loader.read_file(&rs_file).expect("verbatim read"),
            orig
        );

        // `skip_prune_files` forces verbatim read even through a speculative loader.
        let mut skip = HashSet::new();
        skip.insert(rs_file.clone());
        let sink3 = Arc::new(Mutex::new(HashSet::new()));
        let skip_loader = make_speculative_pruning_file_loader(&[], &skip, Arc::clone(&sink3));
        assert_eq!(skip_loader.read_file(&rs_file).expect("skip prune read"), orig);
        assert!(sink3.lock().unwrap().is_empty());

        clear_prune_cache();
    }

    #[test]
    fn pruner_skips_const_generic_headers_nested_defs_and_parent_modules() {
        // Parent module with out-of-line `mod child;` must never receive `#![allow(...)]`.
        let parent = "pub mod child;\npub fn parent_fn() -> u32 { 1 }\n";
        assert_eq!(prune_rust_bodies(parent), None);

        // Even inside a skipped `#[cfg(...)]` inline module, an out-of-line child module
        // inherits file-wide `#![allow(...)]`, so the file must remain unpruned.
        let nested_parent = "#[cfg(unix)]\nmod inner {\n    pub mod child;\n}\npub fn parent_fn() -> u32 { 1 }\n";
        assert_eq!(prune_rust_bodies(nested_parent), None);

        // Const-generic `{ 1 + 1 }` in return type must not be mistaken for the function body,
        // and nested `LocalDefId` bodies (closures, `const`, `fn`, `[T; N]`, `async`) are skipped.
        let tricky = r#"pub struct Foo<const N: usize>;
pub fn make() -> Foo<{ 1 + 1 }> {
    Foo
}
pub fn with_closure(x: i32) -> i32 {
    let f = |y: i32| y + 1;
    f(x)
}
pub fn with_nested_fn() -> i32 {
    fn inner() -> i32 { 9 }
    inner()
}
pub fn with_local_const() -> usize {
    const K: usize = 5;
    K
}
pub fn with_array_len() -> [u8; 4] {
    [0u8; 4]
}
pub fn with_async_block() -> usize {
    let _fut = async { 42usize };
    7
}
pub fn plain_ok(x: u64) -> u64 {
    x.wrapping_add(1)
}
"#;
        let pruned = prune_rust_bodies(tricky).expect("plain_ok should be pruned");
        assert!(
            pruned.contains("pub fn make() -> Foo<{ 1 + 1 }> { loop {} }"),
            "const-generic braces must stay intact:\n{pruned}"
        );
        assert!(
            pruned.contains("pub fn plain_ok(x: u64) -> u64 { loop {} }"),
            "{pruned}"
        );
        for kept in [
            "|y: i32| y + 1",
            "fn inner() -> i32 { 9 }",
            "const K: usize = 5;",
            "[0u8; 4]",
            "async { 42usize }",
        ] {
            assert!(
                pruned.contains(kept),
                "nested LocalDefId body `{kept}` must stay unpruned:\n{pruned}"
            );
        }
    }

    #[test]
    fn cached_file_blake3_hits_when_quiesced_and_invalidates_on_change() {
        let dir = EphemeralDir::new("blake3_cache");
        let file = dir.0.join("stable.rs");
        let v1 = "pub fn stable(x: u64) -> u64 { x.wrapping_add(1) }\n";
        let v2 = "pub fn stable(x: u64) -> u64 { x.wrapping_add(2) }\n";
        fs::write(&file, v1).expect("write v1");
        let canon = fs::canonicalize(&file).expect("canonicalize stable.rs");
        let expected_v1 = (v1.len() as u64, blake3::hash(v1.as_bytes()).to_hex().to_string());
        let expected_v2 = (v2.len() as u64, blake3::hash(v2.as_bytes()).to_hex().to_string());

        let vault = RwLock::new(SourceVault::with_capacity(64 * 1024));
        let now = SystemTime::now();
        let quiesced_now = now + Duration::from_secs(10);

        // Non-quiesced mtime fails closed: neither reads from nor populates the cache.
        assert_eq!(cached_file_blake3_with_now(&vault, &file, now), None);
        assert_eq!(
            cached_file_blake3_or_hash_with_now(&vault, &file, now).expect("unquiesced hash"),
            expected_v1
        );
        assert!(read_unpoisoned(&vault).by_path.is_empty());

        // Seed verbatim text for the same fingerprint and confirm blake3 coexists with it.
        let fp_v1 = FileFingerprint::capture(&canon).expect("fp v1");
        write_unpoisoned(&vault).record(canon.clone(), fp_v1, v1);

        // Quiesced miss computes and caches BLAKE3 while preserving verbatim text.
        assert_eq!(cached_file_blake3_with_now(&vault, &file, quiesced_now), None);
        assert_eq!(
            cached_file_blake3_or_hash_with_now(&vault, &file, quiesced_now).expect("quiesced hash"),
            expected_v1
        );
        assert_eq!(
            cached_file_blake3_with_now(&vault, &file, quiesced_now),
            Some(expected_v1.clone())
        );
        assert_eq!(
            read_unpoisoned(&vault).get_arc(&canon, &fp_v1).as_deref(),
            Some(v1)
        );

        // Re-recording verbatim for the same fingerprint preserves the cached BLAKE3 digest.
        write_unpoisoned(&vault).record(canon.clone(), fp_v1, v1);
        assert_eq!(
            cached_file_blake3_with_now(&vault, &file, quiesced_now),
            Some(expected_v1)
        );

        // Same-length overwrite invalidates the cached digest immediately (mtime/ctime changed).
        fs::write(&file, v2).expect("write v2");
        assert_eq!(cached_file_blake3_with_now(&vault, &file, quiesced_now), None);
        assert_eq!(
            cached_file_blake3_or_hash_with_now(&vault, &file, now).expect("rehash v2"),
            expected_v2
        );
        assert!(
            !read_unpoisoned(&vault).by_path.contains_key(&canon),
            "stale entry must be evicted after overwrite"
        );

        // Public helpers against the process-wide vault with a backdated quiesced file.
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();
        let f = fs::File::options().write(true).open(&file).expect("open for set_modified");
        f.set_modified(SystemTime::now() - Duration::from_secs(10))
            .expect("backdate mtime");
        drop(f);
        assert_eq!(cached_file_blake3(&file), None);
        assert_eq!(cached_file_blake3_or_hash(&file).expect("global hash"), expected_v2);
        assert_eq!(cached_file_blake3(&file), Some(expected_v2));

        // Deletion fails closed and evicts the entry.
        fs::remove_file(&file).expect("remove file");
        assert_eq!(cached_file_blake3(&file), None);
        assert!(cached_file_blake3_or_hash(&file).is_err());
        assert!(!read_unpoisoned(shared_vault()).by_path.contains_key(&canon));
        clear_prune_cache();
    }

    #[test]
    fn pruning_loader_records_per_request_digests_and_fails_closed_on_modification() {
        let _guard = GLOBAL_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();

        let dir = EphemeralDir::new("per_request_digests");
        let file = dir.0.join("untouched.rs");
        let v1 = "pub fn untouched(x: u64) -> u64 { x.wrapping_add(10) }\n";
        let v2 = "pub fn untouched(x: u64) -> u64 { x.wrapping_add(20) }\n";
        fs::write(&file, v1).expect("write v1");
        let canon = fs::canonicalize(&file).expect("canonicalize untouched.rs");
        let expected_v1 = (v1.len() as u64, blake3::hash(v1.as_bytes()).to_hex().to_string());
        let expected_v2 = (v2.len() as u64, blake3::hash(v2.as_bytes()).to_hex().to_string());

        let pruned_sink: PrunedPathsSink = Arc::new(Mutex::new(HashSet::new()));
        let digest_sink: ReadDigestsSink = Arc::new(Mutex::new(HashMap::new()));
        let loader = make_speculative_pruning_file_loader_with_digests(
            &[],
            &HashSet::new(),
            Arc::clone(&pruned_sink),
            Arc::clone(&digest_sink),
        );
        let pruned_src = loader.read_file(&file).expect("speculative read");
        assert!(pruned_src.contains(PRUNED_BODY_STUB));

        // Even for a freshly written (non-quiesced) file, the per-request sink captured
        // the exact raw-bytes BLAKE3 digest (NOT the pruned text digest!).
        let snapshot = digest_sink.lock().unwrap().clone();
        assert!(snapshot.contains_key(&canon));
        assert_eq!(
            verify_or_hash_file_blake3(&canon, Some(&snapshot)).expect("digest hit"),
            expected_v1
        );

        // Overwriting the file with same-length v2 invalidates the fingerprint check and
        // falls back fail-closed to hashing disk.
        fs::write(&file, v2).expect("write v2");
        assert_eq!(
            verify_or_hash_file_blake3(&canon, Some(&snapshot)).expect("fail-closed rehash"),
            expected_v2
        );

        // Removing the file fails closed.
        fs::remove_file(&file).expect("remove file");
        assert!(verify_or_hash_file_blake3(&canon, Some(&snapshot)).is_err());

        clear_prune_cache();
    }
}
