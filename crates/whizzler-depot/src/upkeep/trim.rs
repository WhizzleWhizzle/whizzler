//! Trim (§11.10.2, §12.9, §12.15, §12.22, D3.14): age / `--all` expiry across every
//! area, one `--shrink-to` LRU across every evictable area of the main and natives
//! instances, the object reference sweep, housekeeping, and `--all` extras.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::tally::{
    age_of, allocated_of, area_dir, census_inodes, census_keyed, census_ledger, gate, inode_of, is_fusion_object,
    keyed_entries, ledger_files, list_entries, mtime_of, dir_footprint, vet_areas, walk_tree, Blind, Entry,
};
use super::{Survey, TrimPlan, TrimReport};
use crate::cast::codec::{unescape_text, CastRecord, CAST_RECORD_LIMIT_BYTES};
use crate::cast::companion::{companion_blob_refs, COMPANION_STATE_DIGEST_DIR};
use crate::cast::{cast_snapshot_meta_owner, CAST_SNAPSHOTS_DIR, CAST_SNAPSHOT_META_BYTES};
use crate::edition::EDITION_MARKER;
use crate::fault::DepotResult;
use crate::fsguard::open_unfollowed;
use crate::notices::say_sweep_withheld;
use crate::hexkey::HexKey;
use crate::layout::{
    Depot, AREA_BARE, AREA_CASTS, AREA_CAST_COMPANIONS, AREA_DOCK, AREA_FUSION, AREA_LATCHES, AREA_LEDGER, AREA_MONO,
    AREA_PGO, AREA_SICKBAY, AREA_SQUEEZED, AREA_VETO, AREA_WHOLELIBS, AREA_WZ, AREA_YIELDS, ROSTER_LEAF,
};
use crate::pgo::{parse_pgo_filename, PGO_INDEX_LEAF};
use crate::yields::codec::{YieldCard, CARD_LEAF, CARD_LIMIT_BYTES};

/// Crash leftovers (temp siblings, marker temps, stale latches) older than this go.
const LEFTOVER_AGE_SECS: u64 = 3600;
const WHOLELIB_HEADER: &str = "whizzler-wholelib 1";
const TEMP_PREFIX: &str = ".wz~";

/// What an LRU item is.
enum Evictable {
    Unit { inst: usize, refs: Vec<HexKey> },
    Cast { refs: Vec<HexKey> },
    Plain,
    Object { inst: usize, key: HexKey },
}

struct QueueItem {
    path: PathBuf,
    mtime: SystemTime,
    /// True when deleting this item immediately reclaims disk blocks (not externally hard-linked).
    reclaimable: bool,
    alloc: u64,
    kind: Evictable,
}

fn is_unshared_link(meta: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.nlink() <= 1
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        true
    }
}

/// A kept entry with the objects it references.
struct Kept {
    inst: usize,
    path: PathBuf,
    meta: std::fs::Metadata,
    refs: Vec<HexKey>,
    is_cast: bool,
    cast_digest: Option<HexKey>,
}

struct TrimJob<'a> {
    instances: Vec<Depot>,
    plan: &'a TrimPlan,
    now: SystemTime,
    report: TrimReport,
    kept: Vec<Kept>,
    kept_yields: Vec<(PathBuf, std::fs::Metadata)>,
    gone: HashSet<PathBuf>,
    /// Paths kept only because they are younger than the grace (`grace_spared`).
    spared: HashSet<PathBuf>,
    /// Referrer places (ledger, casts, yields) that could not be fully read: while
    /// any exist, no object is deleted for lack of a referrer.
    blind: Vec<Blind>,
    /// BLAKE3 digests of `.wzpgo` blobs removed during expiry so `ed1/pgo/index.json` stays synced.
    removed_pgo_digests: HashSet<String>,
}

impl Depot {
    /// Trims this main instance and its natives instance in one LRU (D3.14).
    pub fn trim(&self, plan: &TrimPlan) -> DepotResult<Survey<TrimReport>> {
        if !gate(self)? {
            return Ok(Survey::NoDepot);
        }
        let mut instances = vec![self.clone()];
        if !self.is_natives() {
            instances.push(self.natives());
        }
        for instance in &instances {
            vet_areas(instance)?;
        }
        let mut job = TrimJob {
            instances,
            plan,
            now: SystemTime::now(),
            report: TrimReport { dry_run: plan.dry_run, ..TrimReport::default() },
            kept: Vec::new(),
            kept_yields: Vec::new(),
            gone: HashSet::new(),
            spared: HashSet::new(),
            blind: Vec::new(),
            removed_pgo_digests: HashSet::new(),
        };
        job.expire();
        if let Some(target) = plan.shrink_to {
            job.shrink(target);
        }
        job.sweep_objects();
        job.housekeep();
        if plan.everything {
            job.everything_extras();
        }
        job.sync_pgo_index();
        job.finish_counts();
        Ok(Survey::Found(job.report))
    }
}

/// Removes a file, symlink or directory tree (unless `dry_run` is true); read-only files
/// are made writable first off Unix. Returns the allocated bytes freed, or None when it failed.
fn remove_counted_mode(path: &Path, dry_run: bool) -> Option<u64> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    let freed = if meta.file_type().is_dir() { dir_footprint(path).1 } else { allocated_of(&meta) };
    if dry_run {
        return Some(freed);
    }
    #[cfg(not(unix))]
    if !meta.file_type().is_dir() && meta.permissions().readonly() {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)] // only compiled off Unix
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(path, perms);
    }
    crate::fsguard::erase_path(path).ok().map(|_| freed)
}

/// Reads a small regular file for a keep-or-delete decision: `Err` is a load error
/// (never a reason to delete), `Ok(None)` a damaged file (symlink, non-regular,
/// oversized).
fn weigh_small(path: &Path, cap: u64) -> std::io::Result<Option<Vec<u8>>> {
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Ok(None);
    }
    let file = open_unfollowed(path)?;
    if !file.metadata()?.is_file() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    file.take(cap + 1).read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= cap).then_some(bytes))
}

/// Removes `path` (a file or a whole tree) unless `dry_run` is true, and returns the
/// bytes really released: an inode's allocated size counts only when its last name inside
/// the root goes.
fn remove_released_mode(path: &Path, names: &mut HashMap<(u64, u64), u32>, dry_run: bool) -> Option<u64> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    let mut members: Vec<(Option<(u64, u64)>, u64)> = Vec::new();
    if meta.file_type().is_dir() {
        walk_tree(path, &mut |entry| {
            if !entry.names_plain_dir() {
                members.push((inode_of(&entry.path, &entry.meta), allocated_of(&entry.meta)));
            }
            true
        });
    } else {
        members.push((inode_of(path, &meta), allocated_of(&meta)));
    }
    remove_counted_mode(path, dry_run)?;
    let mut released = 0u64;
    for (inode, alloc) in members {
        let last = match inode.and_then(|id| names.get_mut(&id)) {
            Some(count) => {
                *count = count.saturating_sub(1);
                *count == 0
            }
            None => true,
        };
        if last {
            released += alloc;
        }
    }
    Some(released)
}

fn read_small(path: &Path, cap: u64) -> Option<Vec<u8>> {
    let file = open_unfollowed(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(cap + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 <= cap).then_some(bytes)
}

/// A wholelib note decodes when its name is a key and its content is the two-line format.
fn note_decodes(entry: &Entry) -> bool {
    if HexKey::parse(entry.text()).is_none() || !entry.meta.is_file() {
        return false;
    }
    let Some(bytes) = read_small(&entry.path, 64 * 1024) else { return false };
    let Ok(text) = String::from_utf8(bytes) else { return false };
    let Some(body) = text.strip_suffix('\n') else { return false };
    match body.split_once('\n') {
        Some((header, top)) => header == WHOLELIB_HEADER && !top.contains('\n') && unescape_text(top).is_some_and(|t| !t.is_empty()),
        None => false,
    }
}

/// Removes a lock file that nobody holds (non-blocking flock), never a held one.
/// In `dry_run` mode, checks lockability without unlinking the file.
#[cfg(unix)]
fn remove_unheld_latch(path: &Path, dry_run: bool) -> Option<u64> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return remove_counted_mode(path, dry_run);
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .ok()?;
    // SAFETY: valid descriptor owned by `file`.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return None;
    }
    let held = file.metadata().ok()?;
    let now = std::fs::symlink_metadata(path).ok()?;
    if (held.dev(), held.ino()) != (now.dev(), now.ino()) {
        return None;
    }
    let freed = allocated_of(&now);
    if !dry_run {
        std::fs::remove_file(path).ok()?;
    }
    drop(file);
    Some(freed)
}

#[cfg(not(unix))]
fn remove_unheld_latch(path: &Path, dry_run: bool) -> Option<u64> {
    // A held latch is open with share mode 0, so removal fails while it is held.
    remove_counted_mode(path, dry_run)
}

impl TrimJob<'_> {
    fn expired(&self, meta: &std::fs::Metadata) -> bool {
        let age = age_of(meta, self.now);
        age >= self.plan.grace && (self.plan.unused_for.is_some_and(|u| age >= u) || self.plan.everything)
    }

    fn graced(&self, meta: &std::fs::Metadata) -> bool {
        age_of(meta, self.now) >= self.plan.grace
    }

    /// The age selectors pick this item, but it is younger than the grace.
    fn selected_but_young(&self, meta: &std::fs::Metadata) -> bool {
        let age = age_of(meta, self.now);
        age < self.plan.grace && (self.plan.unused_for.is_some_and(|u| age >= u) || self.plan.everything)
    }

    /// Records a path the grace period kept.
    fn spare(&mut self, path: &Path) {
        self.spared.insert(path.to_path_buf());
    }

    /// An empty directory may go once it is older than the grace, or at once when
    /// this run removed something from it.
    fn settled(&self, dir: &Path, meta: &std::fs::Metadata) -> bool {
        self.graced(meta) || self.gone.iter().any(|g| g.parent() == Some(dir))
    }

    /// Removes an empty directory; remembers it so its parent counts as emptied.
    fn drop_empty_dir(&mut self, dir: &Path) {
        if self.plan.dry_run {
            self.gone.insert(dir.to_path_buf());
            return;
        }
        if std::fs::remove_dir(dir).is_ok() {
            self.gone.insert(dir.to_path_buf());
        }
    }

    fn old_leftover(&self, meta: &std::fs::Metadata) -> bool {
        age_of(meta, self.now) >= Duration::from_secs(LEFTOVER_AGE_SECS)
    }

    fn drop_path(&mut self, path: &Path) -> bool {
        if self.gone.contains(path) {
            return false;
        }
        match remove_counted_mode(path, self.plan.dry_run) {
            Some(freed) => {
                self.report.bytes_freed += freed;
                self.gone.insert(path.to_path_buf());
                true
            }
            None => false,
        }
    }

    /// Atomically moves an orphaned snapshot entry to a `.wz~trim.*` sibling before
    /// erasing it so a racing `clonefile(2)` never clones a half-deleted directory.
    fn drop_snapshot_dir(&mut self, shard: &Path, stem: &str, path: &Path) -> bool {
        if self.gone.contains(path) {
            return false;
        }
        if self.plan.dry_run {
            return self.drop_path(path);
        }
        let trash = shard.join(format!(
            "{TEMP_PREFIX}trim.{stem}.{}.{}",
            std::process::id(),
            crate::fsguard::next_seq(),
        ));
        if std::fs::rename(path, &trash).is_err() {
            return false;
        }
        self.gone.insert(path.to_path_buf());
        match remove_counted_mode(&trash, false) {
            Some(freed) => {
                self.report.bytes_freed += freed;
                self.gone.insert(trash);
                true
            }
            None => false,
        }
    }

    // ----- phase 1: age / --all expiry ------------------------------------------------

    fn expire(&mut self) {
        for inst in 0..self.instances.len() {
            let depot = self.instances[inst].clone();
            let (ledger, blind) = census_ledger(&depot);
            self.blind.extend(blind);
            for file in ledger {
                if !file.entry.meta.is_file() {
                    continue;
                }
                match Depot::weigh_unit_file(&file.entry.path) {
                    Ok(Some(record)) if !self.expired(&file.entry.meta) => {
                        if self.selected_but_young(&file.entry.meta) {
                            self.spare(&file.entry.path);
                        }
                        let refs = record.object_refs().into_iter().map(|(k, _)| k).collect();
                        self.kept.push(Kept {
                            inst,
                            path: file.entry.path,
                            meta: file.entry.meta,
                            refs,
                            is_cast: false,
                            cast_digest: None,
                        });
                    }
                    Ok(_) => {
                        if self.drop_path(&file.entry.path) {
                            self.report.units_removed += 1;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => self.blind.push(Blind::at(&file.entry.path, e)),
                }
            }
            if depot.is_natives() {
                continue;
            }
            let (casts, blind) = census_keyed(&depot, AREA_CASTS);
            self.blind.extend(blind);
            for keyed in casts {
                if !keyed.entry.meta.is_file() {
                    continue;
                }
                let record = weigh_small(&keyed.entry.path, CAST_RECORD_LIMIT_BYTES).map(|b| {
                    b.and_then(|b| {
                        let digest = crate::hexkey::hash_of_bytes(&b);
                        CastRecord::decode(&b).map(|r| (r, digest))
                    })
                });
                match record {
                    Ok(Some((record, digest))) if !self.expired(&keyed.entry.meta) => {
                        if self.selected_but_young(&keyed.entry.meta) {
                            self.spare(&keyed.entry.path);
                        }
                        let refs = record.object_refs().into_iter().map(|(k, _)| k).collect();
                        self.kept.push(Kept {
                            inst,
                            path: keyed.entry.path,
                            meta: keyed.entry.meta,
                            refs,
                            is_cast: true,
                            cast_digest: Some(digest),
                        });
                    }
                    Ok(_) => {
                        if self.drop_path(&keyed.entry.path) {
                            self.report.units_removed += 1;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => self.blind.push(Blind::at(&keyed.entry.path, e)),
                }
            }
            let (yields, blind) = census_keyed(&depot, AREA_YIELDS);
            self.blind.extend(blind);
            for keyed in yields {
                if !keyed.entry.names_plain_dir() {
                    continue;
                }
                let card_path = keyed.entry.path.join(CARD_LEAF);
                let card_meta = std::fs::symlink_metadata(&card_path).ok();
                let card = match weigh_small(&card_path, CARD_LIMIT_BYTES) {
                    Ok(card) => card,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => {
                        self.blind.push(Blind::at(&card_path, e));
                        continue;
                    }
                };
                let decodes = card.and_then(|b| YieldCard::decode(&b)).is_some();
                let used = card_meta.unwrap_or_else(|| keyed.entry.meta.clone());
                if decodes && !self.expired(&used) {
                    if self.selected_but_young(&used) {
                        self.spare(&keyed.entry.path);
                    }
                    self.kept_yields.push((keyed.entry.path, used));
                } else if !decodes && !self.graced(&keyed.entry.meta) {
                    // A damaged yield goes, but only once it is older than the grace.
                    self.spare(&keyed.entry.path);
                } else if self.drop_path(&keyed.entry.path) {
                    self.report.units_removed += 1;
                }
            }
            if let Some(fusion) = area_dir(&depot, &[AREA_FUSION]) {
                for (path, meta) in self.files_below(&fusion) {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if is_fusion_object(name) && self.selected_but_young(&meta) {
                        self.spare(&path);
                    } else if is_fusion_object(name) && self.expired(&meta) && self.drop_path(&path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
            if self.plan.everything
                && let Some(mono) = area_dir(&depot, &[AREA_MONO])
            {
                for (path, meta) in self.files_below(&mono) {
                    if !self.graced(&meta) {
                        self.spare(&path);
                    } else if self.drop_path(&path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
            if let Some(pgo_dir) = area_dir(&depot, &[AREA_PGO]) {
                for shard in list_entries(&pgo_dir).unwrap_or_default() {
                    if !shard.names_plain_dir() {
                        continue;
                    }
                    for entry in list_entries(&shard.path).unwrap_or_default() {
                        if !entry.meta.is_file() {
                            continue;
                        }
                        let Some(key) = parse_pgo_filename(entry.text()) else {
                            continue;
                        };
                        if self.selected_but_young(&entry.meta) {
                            self.spare(&entry.path);
                        } else if self.expired(&entry.meta) && self.drop_path(&entry.path) {
                            self.report.objects_removed += 1;
                            self.removed_pgo_digests.insert(key.as_str().to_owned());
                        }
                    }
                }
            }
        }
    }

    /// Every non-directory below `dir` (symlinks included, never followed).
    fn files_below(&self, dir: &Path) -> Vec<(PathBuf, std::fs::Metadata)> {
        let mut out = Vec::new();
        walk_tree(dir, &mut |entry| {
            if !entry.names_plain_dir() {
                out.push((entry.path.clone(), entry.meta.clone()));
            }
            true
        });
        out
    }

    // ----- phase 2: --shrink-to LRU ---------------------------------------------------------

    fn shrink(&mut self, target: u64) {
        let (mut total, mut names) = census_inodes(&self.instances[0].real_root());
        if self.plan.dry_run {
            total = total.saturating_sub(self.report.bytes_freed);
        }
        let sighted = self.blind.is_empty();
        if total <= target {
            return;
        }
        // Reference counts per (instance, object) from every kept referrer.
        let mut refcount: HashMap<(usize, HexKey), u32> = HashMap::new();
        for kept in &self.kept {
            for key in &kept.refs {
                *refcount.entry((kept.inst, *key)).or_default() += 1;
            }
        }
        let mut objects: HashMap<(usize, HexKey), Vec<(PathBuf, std::fs::Metadata)>> = HashMap::new();
        for (inst, depot) in self.instances.iter().enumerate() {
            for area in [AREA_BARE, AREA_SQUEEZED] {
                for keyed in keyed_entries(depot, area) {
                    if keyed.entry.meta.is_file() {
                        objects.entry((inst, keyed.key)).or_default().push((keyed.entry.path, keyed.entry.meta));
                    }
                }
            }
        }
        let mut queue: Vec<QueueItem> = Vec::new();
        // Too young to evict: kept by the grace if the target is still not reached.
        let mut young: Vec<PathBuf> = Vec::new();
        for kept in &self.kept {
            if !self.graced(&kept.meta) {
                young.push(kept.path.clone());
                continue;
            }
            let kind = if kept.is_cast {
                Evictable::Cast { refs: kept.refs.clone() }
            } else {
                Evictable::Unit { inst: kept.inst, refs: kept.refs.clone() }
            };
            let reclaimable = kept.refs.is_empty()
                || kept.refs.iter().any(|k| {
                    objects
                        .get(&(kept.inst, *k))
                        .is_some_and(|forms| forms.iter().any(|(_, m)| is_unshared_link(m)))
                });
            queue.push(QueueItem {
                path: kept.path.clone(),
                mtime: mtime_of(&kept.meta),
                reclaimable,
                alloc: allocated_of(&kept.meta),
                kind,
            });
        }
        for (path, meta) in &self.kept_yields {
            if self.graced(meta) {
                queue.push(QueueItem {
                    path: path.clone(),
                    mtime: mtime_of(meta),
                    reclaimable: true,
                    alloc: dir_footprint(path).1,
                    kind: Evictable::Plain,
                });
            } else {
                young.push(path.clone());
            }
        }
        for ((inst, key), forms) in &objects {
            // With a referrer area unread, "unreferenced" is unknown: keep objects.
            if !sighted || refcount.contains_key(&(*inst, *key)) {
                continue;
            }
            let newest = forms.iter().map(|(_, m)| mtime_of(m)).max().unwrap_or(self.now);
            if self.now.duration_since(newest).unwrap_or(Duration::ZERO) < self.plan.grace {
                young.extend(forms.iter().map(|(p, _)| p.clone()));
                continue;
            }
            let alloc = forms.iter().map(|(_, m)| allocated_of(m)).sum();
            let reclaimable = forms.iter().all(|(_, m)| is_unshared_link(m));
            let path = forms[0].0.clone();
            queue.push(QueueItem {
                path,
                mtime: newest,
                reclaimable,
                alloc,
                kind: Evictable::Object { inst: *inst, key: *key },
            });
        }
        let main = self.instances[0].clone();
        for area in [AREA_FUSION, AREA_MONO] {
            if let Some(dir) = area_dir(&main, &[area]) {
                for (path, meta) in self.files_below(&dir) {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let eligible = area == AREA_MONO || is_fusion_object(name);
                    if eligible && meta.is_file() && self.graced(&meta) {
                        queue.push(QueueItem {
                            path,
                            mtime: mtime_of(&meta),
                            reclaimable: is_unshared_link(&meta),
                            alloc: allocated_of(&meta),
                            kind: Evictable::Plain,
                        });
                    } else if eligible && meta.is_file() {
                        young.push(path);
                    }
                }
            }
        }
        queue.sort_by(|a, b| {
            b.reclaimable
                .cmp(&a.reclaimable)
                .then(a.mtime.cmp(&b.mtime))
                .then(b.alloc.cmp(&a.alloc))
        });

        let mut evicted: HashSet<PathBuf> = HashSet::new();
        for item in queue {
            if total <= target {
                break;
            }
            if self.gone.contains(&item.path) {
                continue;
            }
            let Some(freed) = remove_released_mode(&item.path, &mut names, self.plan.dry_run) else { continue };
            self.report.bytes_freed += freed;
            total = total.saturating_sub(freed);
            evicted.insert(item.path.clone());
            self.gone.insert(item.path.clone());
            let released: Vec<(usize, HexKey)> = match item.kind {
                Evictable::Unit { inst, refs } => {
                    self.report.units_removed += 1;
                    refs.into_iter().map(|k| (inst, k)).collect()
                }
                Evictable::Cast { refs } => {
                    self.report.units_removed += 1;
                    refs.into_iter().map(|k| (0, k)).collect()
                }
                Evictable::Plain => {
                    if item.path.starts_with(main.base().join(AREA_YIELDS)) {
                        self.report.units_removed += 1;
                    } else {
                        self.report.objects_removed += 1;
                    }
                    Vec::new()
                }
                Evictable::Object { inst, key } => {
                    // The first form is gone; take the other form too.
                    self.report.objects_removed += 1;
                    for (path, _) in objects.get(&(inst, key)).into_iter().flatten().skip(1) {
                        if !self.gone.contains(path)
                            && let Some(freed) = remove_released_mode(path, &mut names, self.plan.dry_run)
                        {
                            self.report.bytes_freed += freed;
                            self.gone.insert(path.clone());
                            total = total.saturating_sub(freed);
                        }
                    }
                    Vec::new()
                }
            };
            for slot in released {
                if !sighted {
                    break;
                }
                let Some(count) = refcount.get_mut(&slot) else { continue };
                *count = count.saturating_sub(1);
                if *count > 0 {
                    continue;
                }
                for (path, meta) in objects.get(&slot).into_iter().flatten() {
                    if age_of(meta, self.now) < self.plan.grace || self.gone.contains(path) {
                        continue;
                    }
                    if let Some(freed) = remove_released_mode(path, &mut names, self.plan.dry_run) {
                        self.report.bytes_freed += freed;
                        self.report.objects_removed += 1;
                        self.gone.insert(path.clone());
                        total = total.saturating_sub(freed);
                    }
                }
            }
        }
        self.kept.retain(|k| !evicted.contains(&k.path));
        self.kept_yields.retain(|(p, _)| !evicted.contains(p));
        if total > target {
            self.report.shortfall = Some(total - target);
            self.spared.extend(young);
        }
    }

    // ----- phase 3: object reference sweep ----------------------------------------------------

    fn sweep_objects(&mut self) {
        if let Some(first) = self.blind.first() {
            say_sweep_withheld(&first.path, &first.why, self.blind.len() - 1);
            return;
        }
        let mut referenced: HashSet<(usize, HexKey)> = HashSet::new();
        for kept in &self.kept {
            for key in &kept.refs {
                referenced.insert((kept.inst, *key));
            }
        }
        for inst in 0..self.instances.len() {
            let depot = self.instances[inst].clone();
            for area in [AREA_BARE, AREA_SQUEEZED] {
                for keyed in keyed_entries(&depot, area) {
                    if !keyed.entry.meta.is_file() || referenced.contains(&(inst, keyed.key)) {
                        continue;
                    }
                    if !self.graced(&keyed.entry.meta) {
                        self.spare(&keyed.entry.path);
                    } else if self.drop_path(&keyed.entry.path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
            if !depot.is_natives() {
                self.sweep_cast_companions(inst, &depot);
            }
        }
    }

    fn sweep_cast_companions(&mut self, inst: usize, depot: &Depot) {
        let kept_casts: HashMap<HexKey, HexKey> = self
            .kept
            .iter()
            .filter(|k| k.inst == inst && k.is_cast)
            .filter_map(|k| {
                let key = k.path.file_name().and_then(|n| n.to_str()).and_then(HexKey::parse)?;
                let digest = k.cast_digest?;
                Some((key, digest))
            })
            .collect();
        let mut kept_blobs: HashSet<HexKey> = HashSet::new();
        for keyed in keyed_entries(depot, AREA_CAST_COMPANIONS) {
            if !keyed.entry.meta.is_file() {
                continue;
            }
            if kept_casts.contains_key(&keyed.key) {
                if let Ok(Some(bytes)) = weigh_small(&keyed.entry.path, CAST_RECORD_LIMIT_BYTES)
                    && let Some(refs) = companion_blob_refs(&bytes)
                {
                    kept_blobs.extend(refs);
                }
            } else if !self.graced(&keyed.entry.meta) {
                self.spare(&keyed.entry.path);
            } else {
                self.drop_path(&keyed.entry.path);
            }
        }
        if let Some(blobs_dir) = area_dir(depot, &[AREA_CAST_COMPANIONS, "blobs"]) {
            for shard in list_entries(&blobs_dir).unwrap_or_default() {
                if !shard.names_plain_dir() {
                    continue;
                }
                for entry in list_entries(&shard.path).unwrap_or_default() {
                    if !entry.meta.is_file() {
                        continue;
                    }
                    let referenced = entry
                        .text()
                        .parse::<String>()
                        .ok()
                        .and_then(|s| HexKey::parse(&s))
                        .is_some_and(|k| kept_blobs.contains(&k));
                    if referenced {
                        continue;
                    }
                    if !self.graced(&entry.meta) {
                        self.spare(&entry.path);
                    } else if self.drop_path(&entry.path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
        }
        if let Some(trees_dir) = area_dir(depot, &[AREA_CAST_COMPANIONS, "trees"]) {
            for shard in list_entries(&trees_dir).unwrap_or_default() {
                if !shard.names_plain_dir() {
                    continue;
                }
                for entry in list_entries(&shard.path).unwrap_or_default() {
                    let kept = HexKey::parse(entry.text()).is_some_and(|k| kept_casts.contains_key(&k));
                    if kept {
                        continue;
                    }
                    if !self.graced(&entry.meta) {
                        self.spare(&entry.path);
                    } else if self.drop_path(&entry.path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
        }
        if let Some(snaps_dir) = area_dir(depot, &[AREA_WZ, CAST_SNAPSHOTS_DIR]) {
            #[derive(Default)]
            struct SnapPair {
                dir: Option<Entry>,
                meta: Option<Entry>,
            }
            for shard in list_entries(&snaps_dir).unwrap_or_default() {
                if !shard.names_plain_dir() {
                    continue;
                }
                let mut pairs: HashMap<String, SnapPair> = HashMap::new();
                let mut extras: Vec<Entry> = Vec::new();
                for entry in list_entries(&shard.path).unwrap_or_default() {
                    let name = entry.text().to_string();
                    // Temp staging/trash/swap entries belong to `housekeep()` after `LEFTOVER_AGE_SECS`.
                    if name.starts_with(TEMP_PREFIX) || name.contains(".old.wz~") {
                        continue;
                    }
                    if let Some(stem) = name.strip_suffix(".meta")
                        && HexKey::parse(stem).is_some()
                    {
                        pairs.entry(stem.to_string()).or_default().meta = Some(entry);
                    } else if HexKey::parse(&name).is_some() {
                        pairs.entry(name).or_default().dir = Some(entry);
                    } else {
                        extras.push(entry);
                    }
                }
                for (stem, pair) in pairs {
                    match (pair.meta, pair.dir) {
                        (Some(meta_entry), dir_entry) => {
                            let kept = if !meta_entry.meta.is_file() {
                                false
                            } else {
                                match weigh_small(&meta_entry.path, CAST_SNAPSHOT_META_BYTES as u64) {
                                    Ok(Some(bytes)) => cast_snapshot_meta_owner(&bytes)
                                        .is_some_and(|(cast_key, digest)| kept_casts.get(&cast_key) == Some(&digest)),
                                    Ok(None) => false,
                                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                                    Err(_) => {
                                        // Load errors are never a reason to delete a snapshot.
                                        true
                                    }
                                }
                            };
                            if kept {
                                continue;
                            }
                            let graced = self.graced(&meta_entry.meta)
                                && dir_entry.as_ref().is_none_or(|d| self.graced(&d.meta));
                            if !graced {
                                self.spare(&meta_entry.path);
                                if let Some(d) = &dir_entry {
                                    self.spare(&d.path);
                                }
                                continue;
                            }
                            // Unlink `.meta` first, then rename `<stem>` to a temp trash name
                            // before erasing so a racing `clonefile(2)` never clones partial state.
                            let meta_dropped = self.drop_path(&meta_entry.path);
                            if meta_dropped {
                                self.report.objects_removed += 1;
                            }
                            if (meta_dropped || std::fs::symlink_metadata(&meta_entry.path).is_err())
                                && let Some(d) = dir_entry
                                && self.drop_snapshot_dir(&shard.path, &stem, &d.path)
                            {
                                self.report.objects_removed += 1;
                            }
                        }
                        (None, Some(dir_entry)) => {
                            // Bare `<stem>` dir without `.meta` may be mid-publish; require
                            // `LEFTOVER_AGE_SECS` instead of `plan.grace`.
                            if self.old_leftover(&dir_entry.meta)
                                && self.drop_snapshot_dir(&shard.path, &stem, &dir_entry.path)
                            {
                                self.report.objects_removed += 1;
                            }
                        }
                        (None, None) => {}
                    }
                }
                for entry in extras {
                    if !self.graced(&entry.meta) {
                        self.spare(&entry.path);
                    } else if self.drop_path(&entry.path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
        }
        if let Some(digests_dir) = area_dir(depot, &[AREA_WZ, COMPANION_STATE_DIGEST_DIR]) {
            for shard in list_entries(&digests_dir).unwrap_or_default() {
                if !shard.names_plain_dir() {
                    continue;
                }
                for entry in list_entries(&shard.path).unwrap_or_default() {
                    let name = entry.name.to_str().unwrap_or("");
                    if name.starts_with(TEMP_PREFIX) {
                        continue;
                    }
                    let kept = entry.meta.is_file()
                        && name
                            .strip_suffix(".state-digest.bin")
                            .and_then(HexKey::parse)
                            .is_some_and(|key| kept_casts.contains_key(&key));
                    if kept {
                        continue;
                    }
                    if !self.graced(&entry.meta) {
                        self.spare(&entry.path);
                    } else if self.drop_path(&entry.path) {
                        self.report.objects_removed += 1;
                    }
                }
            }
        }
    }

    // ----- phase 4: housekeeping ----------------------------------------------------------------

    fn housekeep(&mut self) {
        let root = self.instances[0].real_root();
        // Abandoned temp siblings and marker temps anywhere inside the depot.
        let marker_temp = format!("{EDITION_MARKER}~");
        let mut temps: Vec<(PathBuf, std::fs::Metadata)> = Vec::new();
        walk_tree(&root, &mut |entry| {
            let name = entry.text();
            if (name.starts_with(TEMP_PREFIX) || name.starts_with(&marker_temp) || name.contains(".old.wz~"))
                && !temps.iter().any(|(t, _)| entry.path.starts_with(t))
            {
                temps.push((entry.path.clone(), entry.meta.clone()));
            }
            true
        });
        for (path, meta) in temps {
            if self.old_leftover(&meta) {
                self.drop_path(&path);
            }
        }
        let prune_empty_shards = self.plan.everything && self.plan.grace.is_zero();
        for inst in 0..self.instances.len() {
            let depot = self.instances[inst].clone();
            if let Some(dock) = area_dir(&depot, &[AREA_DOCK]) {
                for entry in list_entries(&dock).unwrap_or_default() {
                    if entry.names_plain_dir() {
                        for child in list_entries(&entry.path).unwrap_or_default() {
                            if self.graced(&child.meta) {
                                self.drop_path(&child.path);
                            }
                        }
                        if prune_empty_shards {
                            self.drop_empty_dir(&entry.path);
                        }
                    } else if self.graced(&entry.meta) {
                        self.drop_path(&entry.path);
                    }
                }
            }
            if let Some(latches) = area_dir(&depot, &[AREA_LATCHES]) {
                for entry in list_entries(&latches).unwrap_or_default() {
                    if entry.names_plain_dir() {
                        for child in list_entries(&entry.path).unwrap_or_default() {
                            if self.old_leftover(&child.meta)
                                && let Some(freed) = remove_unheld_latch(&child.path, self.plan.dry_run)
                            {
                                self.report.bytes_freed += freed;
                                self.gone.insert(child.path.clone());
                            }
                        }
                        if prune_empty_shards {
                            self.drop_empty_dir(&entry.path);
                        }
                    } else if self.old_leftover(&entry.meta)
                        && let Some(freed) = remove_unheld_latch(&entry.path, self.plan.dry_run)
                    {
                        self.report.bytes_freed += freed;
                        self.gone.insert(entry.path.clone());
                    }
                }
            }
            self.prune_ledger_dirs(&depot);
            let mut areas = vec![AREA_BARE, AREA_SQUEEZED];
            if !depot.is_natives() {
                areas.extend([AREA_CASTS, AREA_CAST_COMPANIONS, AREA_YIELDS]);
            }
            for area in areas {
                self.prune_empty_shards(&depot, area);
            }
            if !depot.is_natives()
                && let Some(comp_blobs) = area_dir(&depot, &[AREA_CAST_COMPANIONS, "blobs"])
            {
                self.prune_empty_dirs(&comp_blobs);
            }
            if !depot.is_natives()
                && let Some(comp_trees) = area_dir(&depot, &[AREA_CAST_COMPANIONS, "trees"])
            {
                self.prune_empty_dirs(&comp_trees);
            }
            if !depot.is_natives()
                && let Some(snaps_dir) = area_dir(&depot, &[AREA_WZ, CAST_SNAPSHOTS_DIR])
            {
                for shard in list_entries(&snaps_dir).unwrap_or_default() {
                    if shard.names_plain_dir() && self.settled(&shard.path, &shard.meta) {
                        self.drop_empty_dir(&shard.path);
                    }
                }
            }
            if !depot.is_natives()
                && let Some(digests_dir) = area_dir(&depot, &[AREA_WZ, COMPANION_STATE_DIGEST_DIR])
            {
                for shard in list_entries(&digests_dir).unwrap_or_default() {
                    if shard.names_plain_dir() && self.settled(&shard.path, &shard.meta) {
                        self.drop_empty_dir(&shard.path);
                    }
                }
            }
            if let Some(ward) = area_dir(&depot, &[AREA_SICKBAY]) {
                for entry in list_entries(&ward).unwrap_or_default() {
                    if self.expired(&entry.meta) {
                        self.drop_path(&entry.path);
                    }
                }
            }
        }
        let main = self.instances[0].clone();
        self.prune_empty_shards(&main, AREA_PGO);
        if let Some(fusion) = area_dir(&main, &[AREA_FUSION]) {
            for (path, meta) in self.files_below(&fusion) {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !is_fusion_object(name) && self.expired(&meta) {
                    self.drop_path(&path);
                }
            }
            self.prune_empty_dirs(&fusion);
        }
        if let Some(notes) = area_dir(&main, &[AREA_WZ, AREA_WHOLELIBS]) {
            for entry in list_entries(&notes).unwrap_or_default() {
                let orphan = self.graced(&entry.meta)
                    && super::doctor::wholelib_note_checkout(&entry.path)
                        .is_some_and(|checkout| crate::cast::gitdir::checkout_path_is_orphan(&checkout));
                if (!note_decodes(&entry) || self.expired(&entry.meta) || orphan) && self.drop_path(&entry.path) {
                    self.report.notes_removed += 1;
                    if orphan {
                        self.report.orphan_worktrees_removed += 1;
                    }
                }
            }
        }
    }

    /// Removes empty `<pk>/` directories (and a `roster` left alone in one).
    fn prune_ledger_dirs(&mut self, depot: &Depot) {
        for pk_dir in keyed_entries(depot, AREA_LEDGER) {
            if !pk_dir.entry.names_plain_dir() || !self.settled(&pk_dir.entry.path, &pk_dir.entry.meta) {
                continue;
            }
            let entries = list_entries(&pk_dir.entry.path).unwrap_or_default();
            let only_roster = entries.len() == 1 && entries[0].text() == ROSTER_LEAF;
            if only_roster {
                self.drop_path(&entries[0].path);
            }
            if entries.is_empty() || only_roster {
                self.drop_empty_dir(&pk_dir.entry.path);
            }
        }
        self.prune_empty_shards(depot, AREA_LEDGER);
    }

    fn prune_empty_shards(&mut self, depot: &Depot, area: &str) {
        let Some(dir) = area_dir(depot, &[area]) else { return };
        for shard in list_entries(&dir).unwrap_or_default() {
            if shard.names_plain_dir() && self.settled(&shard.path, &shard.meta) {
                self.drop_empty_dir(&shard.path);
            }
        }
    }

    /// Removes empty sub-directories below `top` (never `top` itself), deepest first.
    fn prune_empty_dirs(&mut self, top: &Path) {
        let mut dirs: Vec<(PathBuf, std::fs::Metadata)> = Vec::new();
        walk_tree(top, &mut |entry| {
            if entry.names_plain_dir() {
                dirs.push((entry.path.clone(), entry.meta.clone()));
            }
            true
        });
        dirs.sort_by_key(|(p, _)| std::cmp::Reverse(p.components().count()));
        for (dir, meta) in dirs {
            let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with(TEMP_PREFIX) || name.contains(".old.wz~") {
                continue;
            }
            if self.settled(&dir, &meta) {
                self.drop_empty_dir(&dir);
            }
        }
    }

    // ----- phase 5: --all extras ---------------------------------------------------------------

    fn everything_extras(&mut self) {
        let main = self.instances[0].clone();
        if let Some(veto) = area_dir(&main, &[AREA_WZ, AREA_VETO]) {
            for entry in list_entries(&veto).unwrap_or_default() {
                if self.graced(&entry.meta) {
                    self.drop_path(&entry.path);
                }
            }
            if !self.plan.dry_run {
                let _ = std::fs::remove_dir(&veto);
            }
        }
        if let Some(pgo_dir) = area_dir(&main, &[AREA_PGO]) {
            let entries = list_entries(&pgo_dir).unwrap_or_default();
            let has_remaining_profiles = entries.iter().any(|e| {
                e.names_plain_dir()
                    && list_entries(&e.path)
                        .unwrap_or_default()
                        .iter()
                        .any(|child| !self.gone.contains(&child.path))
            });
            if !has_remaining_profiles {
                for entry in entries {
                    if entry.text() == PGO_INDEX_LEAF && self.graced(&entry.meta) {
                        self.drop_path(&entry.path);
                    }
                }
            }
        }
        if !self.plan.dry_run {
            for depot in self.instances.clone() {
                if let Some(ward) = area_dir(&depot, &[AREA_SICKBAY]) {
                    let _ = std::fs::remove_dir(&ward);
                }
            }
        }
    }

    fn sync_pgo_index(&self) {
        if self.removed_pgo_digests.is_empty() || self.plan.dry_run {
            return;
        }
        let main = &self.instances[0];
        if self.gone.contains(&main.pgo_dir().join(PGO_INDEX_LEAF)) {
            return;
        }
        main.prune_pgo_index_digests(&self.removed_pgo_digests);
    }

    // ----- report -----------------------------------------------------------------------------------

    fn finish_counts(&mut self) {
        let mut kept_units = 0u64;
        let mut logical = 0u64;
        for depot in &self.instances {
            for file in ledger_files(depot) {
                if file.entry.meta.is_file() && !self.gone.contains(&file.entry.path) {
                    kept_units += 1;
                    logical += file.entry.meta.len();
                }
            }
            for area in [AREA_BARE, AREA_SQUEEZED] {
                for keyed in keyed_entries(depot, area) {
                    if keyed.entry.meta.is_file() && !self.gone.contains(&keyed.entry.path) {
                        logical += keyed.entry.meta.len();
                    }
                }
            }
            if depot.is_natives() {
                continue;
            }
            for keyed in keyed_entries(depot, AREA_CASTS) {
                if keyed.entry.meta.is_file() && !self.gone.contains(&keyed.entry.path) {
                    kept_units += 1;
                    logical += keyed.entry.meta.len();
                }
            }
            for keyed in keyed_entries(depot, AREA_YIELDS) {
                if keyed.entry.names_plain_dir() && !self.gone.contains(&keyed.entry.path) {
                    kept_units += 1;
                    logical += dir_footprint(&keyed.entry.path).0;
                }
            }
            if let Some(fusion) = area_dir(depot, &[AREA_FUSION]) {
                for (path, meta) in self.files_below(&fusion) {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if meta.is_file() && is_fusion_object(name) && !self.gone.contains(&path) {
                        logical += meta.len();
                    }
                }
            }
            if let Some(pgo_dir) = area_dir(depot, &[AREA_PGO]) {
                for (path, meta) in self.files_below(&pgo_dir) {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if meta.is_file() && parse_pgo_filename(name).is_some() && !self.gone.contains(&path) {
                        logical += meta.len();
                    }
                }
            }
        }
        self.report.units_kept = kept_units;
        self.report.logical_left = logical;
        // A spared path that is gone by now (another phase removed it) is not kept.
        self.report.grace_spared = self
            .spared
            .iter()
            .filter(|p| !self.gone.contains(*p) && std::fs::symlink_metadata(p).is_ok())
            .count() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::codec::{CastArtifact, CastRecord};
    use crate::fault::DepotError;
    use crate::fsguard::set_mtime_unfollowed;
    use crate::hexkey::hash_of_bytes;
    use crate::ledger::{Payload, UnitOutput, UnitRecord};
    use crate::testkit::{scratch_depot, scratch_dir};
    #[cfg(unix)]
    use super::super::tally::measure_depot;

    const HOUR: Duration = Duration::from_secs(3600);
    const DAY: Duration = Duration::from_secs(86_400);

    fn age(path: &Path, by: Duration) {
        set_mtime_unfollowed(path, SystemTime::now() - by).unwrap();
    }

    fn plan() -> TrimPlan {
        TrimPlan { unused_for: None, shrink_to: None, everything: false, grace: HOUR, dry_run: false }
    }

    fn report(depot: &Depot, plan: &TrimPlan) -> TrimReport {
        match depot.trim(plan).unwrap() {
            Survey::Found(r) => r,
            Survey::NoDepot => panic!("no depot"),
        }
    }

    /// Writes a unit entry referencing one fresh object; returns (entry path, object key).
    fn unit_with_object(depot: &Depot, tag: &str, bytes: &[u8]) -> (PathBuf, HexKey) {
        let key = depot.put_bytes(bytes).unwrap();
        let rec = UnitRecord {
            label: tag.into(),
            created_secs: 0,
            compile_ms: 0,
            inputs: vec![],
            env: vec![],
            outputs: vec![UnitOutput { rel_path: format!("deps/{tag}"), key, size: bytes.len() as u64, executable: false }],
            depinfo: None,
            stderr: Payload::Empty,
            stdout: Payload::Empty,
        };
        let pk = hash_of_bytes(tag.as_bytes());
        let vk = hash_of_bytes(b"variant");
        depot.write_unit(&pk, &vk, &rec).unwrap();
        (depot.base().join("ledger").join(pk.shard()).join(pk.as_str()).join(vk.as_str()), key)
    }

    fn write_cast(depot: &Depot, tag: &str, artifact: HexKey, size: u64) -> PathBuf {
        let rec = CastRecord {
            tree: "b".repeat(40),
            artifacts: vec![CastArtifact { rel: "app".into(), key: artifact, size, executable: true }],
            seen: vec![],
            env: vec![],
            external: vec![],
        };
        let key = hash_of_bytes(tag.as_bytes());
        let dir = depot.ready_dir(&["casts", key.shard()]).unwrap();
        let path = dir.join(key.as_str());
        std::fs::write(&path, rec.encode()).unwrap();
        path
    }

    #[test]
    fn upkeep_trim_by_age_keeps_young_entries_and_sweeps_orphans() {
        let (_root, depot) = scratch_depot("upkeep-trim-age");
        let (old_unit, old_obj) = unit_with_object(&depot, "old", b"old object bytes");
        let (new_unit, new_obj) = unit_with_object(&depot, "new", b"new object bytes");
        let orphan = depot.put_bytes(b"orphan").unwrap();
        let young_orphan = depot.put_bytes(b"young orphan").unwrap();
        age(&old_unit, 10 * DAY);
        for key in [old_obj, new_obj, orphan] {
            age(&depot.bare_path(&key), 10 * DAY);
        }
        let r = report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        assert!(!old_unit.exists());
        assert!(new_unit.exists());
        assert!(!depot.bare_path(&old_obj).exists(), "its object became unreferenced");
        assert!(depot.bare_path(&new_obj).exists(), "a referenced object stays however old");
        assert!(!depot.bare_path(&orphan).exists());
        assert!(depot.bare_path(&young_orphan).exists(), "grace protects young objects");
        assert_eq!(r.units_removed, 1);
        assert_eq!(r.units_kept, 1);
        assert_eq!(r.objects_removed, 2);
        assert!(r.bytes_freed > 0);
        assert!(r.shortfall.is_none());
    }

    #[test]
    fn upkeep_trim_all_respects_grace() {
        let (root, depot) = scratch_depot("upkeep-trim-all");
        let (old_unit, _) = unit_with_object(&depot, "old", b"old");
        let (young_unit, _) = unit_with_object(&depot, "young", b"young");
        age(&old_unit, 2 * HOUR);
        let cast = write_cast(&depot, "c", hash_of_bytes(b"x"), 1);
        age(&cast, 2 * HOUR);
        let r = report(&depot, &TrimPlan { everything: true, ..plan() });
        assert!(!old_unit.exists());
        assert!(!cast.exists());
        assert!(young_unit.exists(), "younger than the grace survives --all");
        assert_eq!(r.units_removed, 2);
        assert!(root.join(EDITION_MARKER).exists(), "the marker is never removed");
        // Zero grace makes --all a complete wipe.
        report(&depot, &TrimPlan { everything: true, grace: Duration::ZERO, ..plan() });
        assert!(!young_unit.exists());
        assert!(keyed_entries(&depot, AREA_BARE).is_empty());
    }

    #[test]
    fn upkeep_trim_all_reports_what_the_grace_kept() {
        let (_root, depot) = scratch_depot("upkeep-trim-spared");
        let old_obj = depot.put_bytes(b"old object").unwrap();
        let young_obj = depot.put_bytes(b"young object").unwrap();
        age(&depot.bare_path(&old_obj), 2 * HOUR);
        let r = report(&depot, &TrimPlan { everything: true, ..plan() });
        assert!(!depot.bare_path(&old_obj).exists());
        assert!(depot.bare_path(&young_obj).exists());
        assert_eq!(r.objects_removed, 1);
        assert_eq!(r.grace_spared, 1);
        assert!(r.bytes_freed > 0);

        // Units, casts and natives count too; nothing is counted twice.
        let (young_unit, young_ref) = unit_with_object(&depot, "young", b"young unit");
        let cast = write_cast(&depot, "c", hash_of_bytes(b"x"), 1);
        let native = depot.natives().put_bytes(b"native object").unwrap();
        let r = report(&depot, &TrimPlan { everything: true, ..plan() });
        assert!(young_unit.exists() && cast.exists() && depot.natives().bare_path(&native).exists());
        assert!(depot.bare_path(&young_ref).exists(), "referenced by a kept unit: not spared, just kept");
        // young_obj, the unit entry, the cast and the natives object.
        assert_eq!(r.grace_spared, 4);
        assert_eq!(r.units_removed + r.objects_removed, 0);

        // Without a selector, a young referenced entry is simply kept, not spared.
        let r = report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        assert_eq!(r.grace_spared, 2, "only the unreferenced young objects");
    }

    #[test]
    fn upkeep_trim_shrink_to_lru_across_areas_including_mono() {
        let (_root, depot) = scratch_depot("upkeep-trim-lru");
        let mono = depot.ready_dir(&["mono", "x"]).unwrap();
        let mono_file = mono.join("generic.bin");
        std::fs::write(&mono_file, vec![1u8; 64 * 1024]).unwrap();
        age(&mono_file, 30 * DAY);
        let fusion = depot.ready_dir(&["fusion"]).unwrap();
        let lto = fusion.join("lib.o");
        std::fs::write(&lto, vec![2u8; 64 * 1024]).unwrap();
        age(&lto, 20 * DAY);
        let (unit, obj) = unit_with_object(&depot, "u", &vec![3u8; 64 * 1024]);
        age(&unit, 10 * DAY);
        age(&depot.bare_path(&obj), 10 * DAY);
        let (fresh_unit, _) = unit_with_object(&depot, "fresh", &vec![4u8; 64 * 1024]);
        age(&fresh_unit, Duration::from_secs(600));
        let Survey::Found(t) = depot.tally(Duration::from_secs(30)).unwrap() else { panic!() };
        // Room for everything but about two 64 KiB items.
        let target = t.depot_bytes - 100 * 1024;
        let r = report(&depot, &TrimPlan { shrink_to: Some(target), ..plan() });
        assert!(!mono_file.exists(), "oldest first: mono");
        assert!(!lto.exists(), "then the LTO object");
        assert!(unit.exists() && fresh_unit.exists());
        assert!(r.shortfall.is_none());
        // An unreachable target evicts everything evictable and reports the shortfall.
        let r = report(&depot, &TrimPlan { shrink_to: Some(1), ..plan() });
        assert!(!unit.exists());
        assert!(!depot.bare_path(&obj).exists(), "its object went with its last referrer");
        assert!(fresh_unit.exists(), "younger than the grace is never evicted");
        assert!(r.shortfall.is_some_and(|s| s > 0));
    }

    #[test]
    fn upkeep_trim_prunes_wholelib_notes_and_veto_only_on_all() {
        let (_root, depot) = scratch_depot("upkeep-trim-notes");
        let notes = depot.ready_dir(&["wz", "wholelibs"]).unwrap();
        let good = notes.join(hash_of_bytes(b"g").as_str());
        std::fs::write(&good, "whizzler-wholelib 1\n/src/app\n").unwrap();
        let stale = notes.join(hash_of_bytes(b"s").as_str());
        std::fs::write(&stale, "whizzler-wholelib 1\n/src/old\n").unwrap();
        age(&stale, 30 * DAY);
        let junk = notes.join(hash_of_bytes(b"j").as_str());
        std::fs::write(&junk, "something else\n").unwrap();
        let veto = depot.ready_dir(&["wz", "veto"]).unwrap();
        let marker = veto.join(hash_of_bytes(b"v").as_str());
        std::fs::write(&marker, b"").unwrap();
        age(&marker, 30 * DAY);
        let r = report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        assert!(good.exists());
        assert!(!stale.exists() && !junk.exists());
        assert_eq!(r.notes_removed, 2);
        assert!(marker.exists(), "veto markers go only with --all");
        report(&depot, &TrimPlan { everything: true, ..plan() });
        assert!(!marker.exists());
        assert!(!veto.exists());
    }

    #[test]
    fn upkeep_trim_removes_leftovers_and_spares_held_latches() {
        let (root, depot) = scratch_depot("upkeep-trim-leftovers");
        let dock = depot.ready_dir(&["dock"]).unwrap();
        let old_stage = dock.join("ingest.1.2.3");
        std::fs::write(&old_stage, b"x").unwrap();
        age(&old_stage, 2 * HOUR);
        let new_stage = dock.join("ingest.1.2.4");
        std::fs::write(&new_stage, b"x").unwrap();
        let dock_shard_dir = depot.ready_dir(&["dock", "ab"]).unwrap();
        let old_sharded_stage = dock_shard_dir.join("ingest.1.2.5");
        std::fs::write(&old_sharded_stage, b"x").unwrap();
        age(&old_sharded_stage, 2 * HOUR);
        let new_sharded_stage = dock_shard_dir.join("ingest.1.2.6");
        std::fs::write(&new_sharded_stage, b"x").unwrap();
        let empty_dock_shard = depot.ready_dir(&["dock", "ef"]).unwrap();
        age(&empty_dock_shard, 2 * HOUR);
        let shard = depot.ready_dir(&["bare", "abc"]).unwrap();
        let twin = shard.join(".wz~thing.1.1");
        std::fs::write(&twin, b"x").unwrap();
        age(&twin, 2 * HOUR);
        let marker_temp = root.join(".depot-edition~9.9");
        std::fs::write(&marker_temp, b"x").unwrap();
        age(&marker_temp, 2 * HOUR);
        let held = depot.try_latch(crate::latch::LatchKind::Unit, "aa-bb").unwrap();
        age(held.path(), 2 * HOUR);
        let latches = depot.base().join("latches");
        let crashed = latches.join("cast-cc");
        std::fs::write(&crashed, b"").unwrap();
        age(&crashed, 2 * HOUR);
        let latch_shard = depot.ready_dir(&["latches", "dd"]).unwrap();
        let crashed_sharded = latch_shard.join("cast-dd-ee");
        std::fs::write(&crashed_sharded, b"").unwrap();
        age(&crashed_sharded, 2 * HOUR);
        report(&depot, &plan());
        assert!(!old_stage.exists() && new_stage.exists());
        assert!(!old_sharded_stage.exists() && new_sharded_stage.exists() && dock_shard_dir.exists());
        assert!(
            empty_dock_shard.exists(),
            "normal trim keeps empty dock shard dirs to avoid concurrent writer ENOENT races"
        );
        assert!(!twin.exists() && !marker_temp.exists());
        assert!(!crashed.exists());
        assert!(!crashed_sharded.exists() && latch_shard.exists());
        assert!(held.path().exists(), "a held latch is never removed");
        assert!(held.path().ends_with("ed1/latches/aa/unit-aa-bb"));
        drop(held);
        let all = TrimPlan { everything: true, grace: Duration::ZERO, shrink_to: Some(0), unused_for: None, dry_run: false };
        report(&depot, &all);
        assert!(!empty_dock_shard.exists(), "--all --grace 0 prunes empty dock shard dirs");
        assert!(!latch_shard.exists(), "--all --grace 0 prunes empty latch shard dirs");
    }

    #[cfg(unix)]
    #[test]
    fn upkeep_trim_never_follows_symlinked_dirs() {
        let (root, depot) = scratch_depot("upkeep-trim-link");
        let outside = root.parent().unwrap().join("precious");
        std::fs::create_dir_all(&outside).unwrap();
        let victim = outside.join(hash_of_bytes(b"v").as_str());
        std::fs::write(&victim, b"keep me").unwrap();
        age(&victim, 30 * DAY);
        std::fs::create_dir_all(depot.base().join("bare")).unwrap();
        std::os::unix::fs::symlink(&outside, depot.base().join("bare").join("abc")).unwrap();
        let all = TrimPlan { everything: true, grace: Duration::ZERO, shrink_to: Some(0), unused_for: None, dry_run: false };
        report(&depot, &all);
        assert!(victim.exists(), "a symlinked shard is never entered");
        // A symlinked area directory is an error, not an empty area.
        std::os::unix::fs::symlink(&outside, depot.base().join("mono")).unwrap();
        assert!(matches!(depot.trim(&all), Err(DepotError::UnsafePath(_))));
        std::fs::remove_file(depot.base().join("mono")).unwrap();
        std::os::unix::fs::symlink(&outside, depot.base().join("sickbay")).unwrap();
        assert!(matches!(depot.trim(&all), Err(DepotError::UnsafePath(_))));
        assert!(victim.exists());
    }

    /// Regression: a symlinked `ed1/` or area directory makes trim and audit fail
    /// instead of reporting a depot with nothing in it.
    #[cfg(unix)]
    #[test]
    fn upkeep_symlinked_edition_or_area_dir_is_an_error() {
        let (root, depot) = scratch_depot("upkeep-link-area");
        let (unit, obj) = unit_with_object(&depot, "u", b"object behind a link");
        let moved = root.parent().unwrap().join("real-ed1");
        std::fs::rename(depot.base(), &moved).unwrap();
        std::os::unix::fs::symlink(&moved, depot.base()).unwrap();
        let all = TrimPlan { everything: true, grace: Duration::ZERO, shrink_to: None, unused_for: None, dry_run: false };
        assert!(matches!(depot.trim(&all), Err(DepotError::UnsafePath(_))));
        assert!(matches!(depot.audit(crate::upkeep::AuditMode::Quarantine), Err(DepotError::UnsafePath(_))));
        std::fs::remove_file(depot.base()).unwrap();
        std::fs::rename(&moved, depot.base()).unwrap();
        let ledger = depot.base().join("ledger");
        let elsewhere = root.parent().unwrap().join("real-ledger");
        std::fs::rename(&ledger, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &ledger).unwrap();
        assert!(matches!(depot.trim(&all), Err(DepotError::UnsafePath(_))));
        assert!(matches!(depot.audit(crate::upkeep::AuditMode::ReportOnly), Err(DepotError::UnsafePath(_))));
        assert!(depot.bare_path(&obj).exists(), "nothing was swept");
        assert!(elsewhere.join(unit.strip_prefix(&ledger).unwrap()).exists());
    }

    #[cfg(unix)]
    fn perms_lock_us_out(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::read_dir(path).is_err() && std::fs::File::open(path).is_err()
    }

    #[cfg(unix)]
    fn readable_again(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// Regression: an unreadable ledger shard hides its entries, so the object sweep
    /// is withheld for the run (other evictions still happen).
    #[cfg(unix)]
    #[test]
    fn upkeep_trim_unreadable_ledger_shard_withholds_the_sweep() {
        let (_root, depot) = scratch_depot("upkeep-trim-blind");
        let (unit, obj) = unit_with_object(&depot, "hidden", b"object of a hidden entry");
        let orphan = depot.put_bytes(b"true orphan").unwrap();
        let expired_cast = write_cast(&depot, "old-cast", orphan, 11);
        for path in [depot.bare_path(&obj), depot.bare_path(&orphan), expired_cast.clone()] {
            age(&path, 10 * DAY);
        }
        let shard = unit.parent().unwrap().parent().unwrap().to_path_buf();
        if !perms_lock_us_out(&shard) {
            readable_again(&shard, 0o700);
            return; // running as root: permissions are not enforced
        }
        let r = report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        readable_again(&shard, 0o700);
        assert!(depot.bare_path(&obj).exists(), "the hidden entry's object is kept");
        assert!(depot.bare_path(&orphan).exists(), "the sweep is withheld entirely");
        assert!(!expired_cast.exists(), "other evictions still happen");
        assert_eq!(r.units_removed, 1);
        assert!(unit.exists());
        // Readable again: the next run sweeps the real orphan only.
        report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        assert!(!depot.bare_path(&orphan).exists());
        assert!(depot.bare_path(&obj).exists());
    }

    /// Regression: an entry that cannot be read (EACCES) is never deleted as corrupt.
    #[cfg(unix)]
    #[test]
    fn upkeep_trim_load_error_never_deletes_an_entry() {
        let (_root, depot) = scratch_depot("upkeep-trim-eacces");
        let (unit, obj) = unit_with_object(&depot, "locked", b"object of a locked entry");
        let cast = write_cast(&depot, "locked-cast", obj, 24);
        age(&depot.bare_path(&obj), 10 * DAY);
        if !perms_lock_us_out(&unit) {
            readable_again(&unit, 0o600);
            return;
        }
        assert!(perms_lock_us_out(&cast));
        let r = report(&depot, &plan());
        readable_again(&unit, 0o600);
        readable_again(&cast, 0o600);
        assert!(unit.exists() && cast.exists(), "load errors are not corruption");
        assert!(depot.bare_path(&obj).exists());
        assert_eq!(r.units_removed, 0);
    }

    /// Regression: `--shrink-to` frees an inode's bytes only with its last name, so a
    /// hard-linked file is not counted twice and the shortfall is real.
    #[cfg(unix)]
    #[test]
    fn upkeep_trim_shrink_counts_shared_inodes_once() {
        let (root, depot) = scratch_depot("upkeep-trim-links");
        let mono = depot.ready_dir(&["mono"]).unwrap().join("generic.bin");
        let fusion = depot.ready_dir(&["fusion"]).unwrap().join("shared.o");
        std::fs::write(&mono, vec![7u8; 1 << 20]).unwrap();
        std::fs::hard_link(&mono, &fusion).unwrap();
        age(&mono, 3 * DAY);
        let (before, _) = measure_depot(&root, None);
        let target = before - 4096;
        let r = report(&depot, &TrimPlan { shrink_to: Some(target), ..plan() });
        assert!(!mono.exists() && !fusion.exists(), "both names had to go to free the inode");
        assert_eq!(r.shortfall, None);
        let (after, _) = measure_depot(&root, None);
        assert!(after <= target, "{after} > {target}");
        assert!(r.bytes_freed >= 1 << 20 && r.bytes_freed < 2 << 20, "freed {}", r.bytes_freed);
    }

    #[test]
    fn upkeep_trim_covers_natives_and_removes_empty_dirs() {
        let (_root, depot) = scratch_depot("upkeep-trim-natives");
        let natives = depot.natives();
        let (unit, obj) = unit_with_object(&natives, "cc", b"object file");
        age(&unit, 30 * DAY);
        age(&natives.bare_path(&obj), 30 * DAY);
        for dir in [unit.parent().unwrap(), unit.parent().unwrap().parent().unwrap()] {
            age(dir, 2 * HOUR);
        }
        report(&depot, &TrimPlan { unused_for: Some(7 * DAY), ..plan() });
        assert!(!unit.exists());
        assert!(!natives.bare_path(&obj).exists());
        assert!(!unit.parent().unwrap().exists(), "empty <pk>/ directories are removed");
    }

    #[test]
    fn upkeep_trim_missing_empty_and_foreign_roots() {
        let dir = scratch_dir("upkeep-trim-roots");
        let p = plan();
        assert!(matches!(Depot::at(dir.join("missing")).trim(&p), Ok(Survey::NoDepot)));
        assert!(!dir.join("missing").exists());
        assert!(matches!(Depot::at(&dir).trim(&p), Ok(Survey::NoDepot)));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::write(dir.join("stray"), b"x").unwrap();
        assert!(matches!(Depot::at(&dir).trim(&p), Err(DepotError::NotADepot { .. })));
    }

    #[test]
    fn upkeep_trim_sweeps_orphan_cast_snapshots_and_keeps_live_ones() {
        let (_root, depot) = scratch_depot("upkeep-trim-snapshots");
        let obj = depot.put_bytes(b"bin").unwrap();
        let kept_cast_path = write_cast(&depot, "kept", obj, 3);
        let kept_key = HexKey::parse(kept_cast_path.file_name().unwrap().to_str().unwrap()).unwrap();
        let kept_digest = hash_of_bytes(&std::fs::read(&kept_cast_path).unwrap());
        let dead_key = hash_of_bytes(b"dead");
        let stale_digest = hash_of_bytes(b"stale-digest");

        let make_meta = |cast_key: &HexKey, record_digest: &HexKey| -> Vec<u8> {
            let mut out = vec![0u8; CAST_SNAPSHOT_META_BYTES];
            out[..8].copy_from_slice(b"WZSS\x01\0\0\0");
            out[8..40].copy_from_slice(&cast_key.digest());
            out[40..72].copy_from_slice(&record_digest.digest());
            out
        };
        let live_snap = hash_of_bytes(b"live-snap");
        let dead_snap = hash_of_bytes(b"dead-snap");
        let stale_snap = hash_of_bytes(b"stale-digest-snap");
        let young_dir_snap = hash_of_bytes(b"young-dir-snap");
        let bare_young_snap = hash_of_bytes(b"bare-young-snap");
        let bare_old_snap = hash_of_bytes(b"bare-old-snap");

        let mk_snap = |snap: &HexKey| {
            let shard = depot.ready_dir(&[AREA_WZ, CAST_SNAPSHOTS_DIR, snap.shard()]).unwrap();
            let dir = shard.join(snap.as_str());
            let meta = shard.join(format!("{}.meta", snap.as_str()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("app"), b"bin").unwrap();
            (shard, dir, meta)
        };
        let (live_shard, live_snap_dir, live_snap_meta) = mk_snap(&live_snap);
        std::fs::write(&live_snap_meta, make_meta(&kept_key, &kept_digest)).unwrap();
        let (_, dead_snap_dir, dead_snap_meta) = mk_snap(&dead_snap);
        std::fs::write(&dead_snap_meta, make_meta(&dead_key, &kept_digest)).unwrap();
        let (_, stale_snap_dir, stale_snap_meta) = mk_snap(&stale_snap);
        std::fs::write(&stale_snap_meta, make_meta(&kept_key, &stale_digest)).unwrap();
        let (_, young_dir_dir, young_dir_meta) = mk_snap(&young_dir_snap);
        std::fs::write(&young_dir_meta, make_meta(&dead_key, &stale_digest)).unwrap();
        let (_, bare_young_dir, _) = mk_snap(&bare_young_snap);
        let (_, bare_old_dir, _) = mk_snap(&bare_old_snap);

        // Temp staging & legacy `.old.wz~` leftovers younger than LEFTOVER_AGE_SECS must be skipped.
        let young_temp = live_shard.join(format!("{TEMP_PREFIX}staging.1.1"));
        std::fs::create_dir_all(&young_temp).unwrap();
        let old_temp = live_shard.join(format!("{TEMP_PREFIX}staging.old.1.2"));
        std::fs::create_dir_all(&old_temp).unwrap();
        let young_legacy = live_shard.join(".snap.old.wz~1.1");
        std::fs::create_dir_all(&young_legacy).unwrap();

        for p in [
            &live_snap_dir,
            &live_snap_meta,
            &dead_snap_dir,
            &dead_snap_meta,
            &stale_snap_dir,
            &stale_snap_meta,
            &young_dir_meta,
            &bare_old_dir,
            &old_temp,
        ] {
            age(p, 10 * DAY);
        }
        // Young bare dir (10 min old) and young temp (10 min old) are older than a 5 min grace,
        // yet younger than LEFTOVER_AGE_SECS (3600s), so both must survive!
        for p in [&bare_young_dir, &young_temp, &young_legacy] {
            age(p, Duration::from_secs(600));
        }

        report(&depot, &TrimPlan { unused_for: Some(7 * DAY), grace: Duration::from_secs(300), ..plan() });
        assert!(live_snap_dir.exists() && live_snap_meta.exists(), "snapshot owned by kept cast with matching digest must survive");
        assert!(!dead_snap_dir.exists() && !dead_snap_meta.exists(), "orphaned snapshot must be removed");
        assert!(!stale_snap_dir.exists() && !stale_snap_meta.exists(), "snapshot with mismatched record_digest must be swept");
        assert!(young_dir_dir.exists() && young_dir_meta.exists(), "young snapshot dir must protect paired old .meta");
        assert!(bare_young_dir.exists(), "bare snapshot dir younger than LEFTOVER_AGE_SECS must survive");
        assert!(!bare_old_dir.exists(), "bare snapshot dir older than LEFTOVER_AGE_SECS must be removed");
        assert!(young_temp.exists() && young_legacy.exists(), "young temp entries must not be swept before LEFTOVER_AGE_SECS");
        assert!(!old_temp.exists(), "old temp entries must be cleaned by housekeep");
    }

    #[test]
    fn upkeep_trim_dry_run_matches_real_trim_without_deleting_anything() {
        let (_root, depot) = scratch_depot("upkeep-trim-dry-run");
        let (old_unit, old_obj) = unit_with_object(&depot, "old-dry", &vec![b'a'; 32 * 1024]);
        let (new_unit, new_obj) = unit_with_object(&depot, "new-dry", &vec![b'b'; 32 * 1024]);
        age(&old_unit, 10 * DAY);
        age(&depot.bare_path(&old_obj), 10 * DAY);
        age(&new_unit, 2 * HOUR);
        age(&depot.bare_path(&new_obj), 2 * HOUR);

        let dry_plan = TrimPlan {
            unused_for: Some(7 * DAY),
            shrink_to: Some(1),
            everything: false,
            grace: HOUR,
            dry_run: true,
        };
        let dry = report(&depot, &dry_plan);
        assert!(dry.dry_run);
        assert_eq!(dry.units_removed, 2);
        assert_eq!(dry.objects_removed, 2);
        assert!(dry.bytes_freed > 0);
        // Every single file must still exist on disk after dry-run!
        assert!(old_unit.exists() && new_unit.exists());
        assert!(depot.bare_path(&old_obj).exists() && depot.bare_path(&new_obj).exists());

        let real = report(&depot, &TrimPlan { dry_run: false, ..dry_plan });
        assert!(!real.dry_run);
        assert_eq!(real.units_removed, dry.units_removed);
        assert_eq!(real.objects_removed, dry.objects_removed);
        assert_eq!(real.bytes_freed, dry.bytes_freed);
        assert!(!old_unit.exists() && !new_unit.exists());
    }

    #[cfg(unix)]
    #[test]
    fn upkeep_trim_shrink_prefers_unshared_objects_over_older_hardlinked_objects() {
        let (root, depot) = scratch_depot("upkeep-trim-reclaimable");
        let worktree = root.join("wt");
        std::fs::create_dir_all(&worktree).unwrap();

        // Older unit's object is externally hard-linked (`nlink == 2`), so unlinking it frees 0 blocks.
        let (shared_unit, shared_key) = unit_with_object(&depot, "shared-lru", &vec![b'S'; 64 * 1024]);
        let shared_bare = depot.bare_path(&shared_key);
        std::fs::hard_link(&shared_bare, worktree.join("libshared.rlib")).unwrap();
        age(&shared_unit, 10 * DAY);
        age(&shared_bare, 10 * DAY);

        // Slightly newer unit's object is unshared (`nlink == 1`), so unlinking it immediately frees disk blocks.
        let (unshared_unit, unshared_key) = unit_with_object(&depot, "unshared-lru", &vec![b'U'; 64 * 1024]);
        let unshared_bare = depot.bare_path(&unshared_key);
        age(&unshared_unit, 5 * DAY);
        age(&unshared_bare, 5 * DAY);

        let before_total = census_inodes(&depot.real_root()).0;
        let unshared_alloc = allocated_of(&std::fs::symlink_metadata(&unshared_bare).unwrap());
        let target = before_total.saturating_sub(unshared_alloc / 2).max(1);
        let r = report(
            &depot,
            &TrimPlan { unused_for: None, shrink_to: Some(target), everything: false, grace: HOUR, dry_run: false },
        );
        assert!(r.units_removed >= 1 && r.objects_removed >= 1);
        assert!(!unshared_unit.exists() && !unshared_bare.exists(), "unshared reclaimable unit/object must be evicted first");
        assert!(shared_unit.exists() && shared_bare.exists(), "older externally hard-linked unit/object must be spared while unshared meets target");
    }
}
