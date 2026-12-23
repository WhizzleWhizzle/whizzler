//! Inventory with a time budget (§11.10.1) and the depot size figure of §12.22
//! (everything under the root, unique inodes, allocated blocks). Also the read-only
//! walking helpers shared by trim and audit: they never follow a symlinked directory.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{Count, Survey, Tally};
use crate::edition::{inspect_root, RootState};
use crate::fault::{DepotError, DepotResult};
use crate::hexkey::HexKey;
use crate::layout::{
    Depot, AREA_BARE, AREA_CASTS, AREA_CAST_COMPANIONS, AREA_DOCK, AREA_FUSION, AREA_LATCHES, AREA_LEDGER, AREA_MONO,
    AREA_SICKBAY, AREA_SQUEEZED, AREA_WZ, AREA_YIELDS,
};

/// One directory entry, never followed.
pub(super) struct Entry {
    pub name: OsString,
    pub path: PathBuf,
    pub meta: Metadata,
}

impl Entry {
    pub(super) fn text(&self) -> &str {
        self.name.to_str().unwrap_or("")
    }

    pub(super) fn names_plain_dir(&self) -> bool {
        self.meta.file_type().is_dir()
    }
}

/// Lists `dir` with `symlink_metadata` per entry. Entries that vanish are skipped;
/// any other error fails the whole listing.
pub(super) fn list_entries(dir: &Path) -> std::io::Result<Vec<Entry>> {
    let mut out = Vec::new();
    for item in std::fs::read_dir(dir)? {
        let item = item?;
        let path = item.path();
        match std::fs::symlink_metadata(&path) {
            Ok(meta) => out.push(Entry { name: item.file_name(), path, meta }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Modification time (epoch if unknown).
pub(super) fn mtime_of(meta: &Metadata) -> SystemTime {
    meta.modified().unwrap_or(UNIX_EPOCH)
}

/// Age relative to `now` (zero for files from the future).
pub(super) fn age_of(meta: &Metadata, now: SystemTime) -> Duration {
    now.duration_since(mtime_of(meta)).unwrap_or(Duration::ZERO)
}

/// Allocated bytes on disk (logical length off Unix).
pub(super) fn allocated_of(meta: &Metadata) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

/// (device, inode) where the platform has them.
pub(super) fn inode_of(meta: &Metadata) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some((meta.dev(), meta.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        None
    }
}

/// A shard directory name: exactly three lowercase hex characters.
pub(super) fn is_shard_name(name: &str) -> bool {
    name.len() == 3 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A validly named entry of a sharded area (`<area>/<sss>/<hex>`), any file type.
pub(super) struct Keyed {
    pub key: HexKey,
    pub entry: Entry,
}

/// The validated area directory, or None when missing or unsafe.
pub(super) fn area_dir(depot: &Depot, rel: &[&str]) -> Option<PathBuf> {
    depot.seek_dir(rel).ok().flatten()
}

/// A directory a walk could not fully list, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Blind {
    pub path: PathBuf,
    pub why: String,
}

impl Blind {
    pub(super) fn at(path: &Path, why: impl std::fmt::Display) -> Blind {
        Blind { path: path.to_path_buf(), why: why.to_string() }
    }
}

/// Every validly named entry of `<base>/<area>/<sss>/<hex>`, plus every place that
/// could not be listed (an unsafe area path, an unreadable area or shard). Junk
/// names are skipped.
pub(super) fn census_keyed(depot: &Depot, area: &str) -> (Vec<Keyed>, Vec<Blind>) {
    let mut blind = Vec::new();
    let dir = match depot.seek_dir(&[area]) {
        Ok(Some(dir)) => dir,
        Ok(None) => return (Vec::new(), blind),
        Err(e) => {
            blind.push(Blind::at(&depot.base().join(area), e));
            return (Vec::new(), blind);
        }
    };
    let shards = match list_entries(&dir) {
        Ok(shards) => shards,
        Err(e) => {
            blind.push(Blind::at(&dir, e));
            return (Vec::new(), blind);
        }
    };
    let mut out = Vec::new();
    for shard in shards {
        if !shard.names_plain_dir() || !is_shard_name(shard.text()) {
            continue;
        }
        match list_entries(&shard.path) {
            Ok(entries) => {
                for entry in entries {
                    if let Some(key) = HexKey::parse(entry.text()).filter(|k| k.shard() == shard.text()) {
                        out.push(Keyed { key, entry });
                    }
                }
            }
            Err(e) => blind.push(Blind::at(&shard.path, e)),
        }
    }
    (out, blind)
}

/// [`census_keyed`] without the blind spots (inventory only, never for deciding deletes).
pub(super) fn keyed_entries(depot: &Depot, area: &str) -> Vec<Keyed> {
    census_keyed(depot, area).0
}

/// A unit entry file: `ledger/<sss>/<pk>/<vk>`.
pub(super) struct LedgerFile {
    pub entry: Entry,
}

/// Every validly named regular-or-not entry file of the ledger, plus every place
/// that could not be listed.
pub(super) fn census_ledger(depot: &Depot) -> (Vec<LedgerFile>, Vec<Blind>) {
    let (pk_dirs, mut blind) = census_keyed(depot, AREA_LEDGER);
    let mut out = Vec::new();
    for pk_dir in pk_dirs {
        if !pk_dir.entry.names_plain_dir() {
            continue;
        }
        match list_entries(&pk_dir.entry.path) {
            Ok(entries) => {
                for entry in entries {
                    if HexKey::parse(entry.text()).is_some() {
                        out.push(LedgerFile { entry });
                    }
                }
            }
            Err(e) => blind.push(Blind::at(&pk_dir.entry.path, e)),
        }
    }
    (out, blind)
}

/// [`census_ledger`] without the blind spots (inventory only).
pub(super) fn ledger_files(depot: &Depot) -> Vec<LedgerFile> {
    census_ledger(depot).0
}

/// Areas whose directory must be a real directory (never a symlink) for trim and
/// audit to act on this instance.
const VETTED_AREAS: [&str; 12] = [
    AREA_LEDGER, AREA_CASTS, AREA_CAST_COMPANIONS, AREA_YIELDS, AREA_BARE, AREA_SQUEEZED, AREA_FUSION, AREA_MONO,
    AREA_DOCK, AREA_LATCHES, AREA_SICKBAY, AREA_WZ,
];

/// Fails when the instance's base (`ed1/`, or the natives base) or any area directory
/// is a symlink or otherwise unsafe; missing ones are fine.
pub(super) fn vet_areas(depot: &Depot) -> DepotResult<()> {
    depot.seek_dir(&[])?;
    for area in VETTED_AREAS {
        depot.seek_dir(&[area])?;
    }
    Ok(())
}

/// Counts, per (device, inode), how many names of every non-directory below `root`
/// there are, with the allocated size of each; plus the unique-inode total. Used so
/// `--shrink-to` frees an inode's bytes only with its last name.
pub(super) fn census_inodes(root: &Path) -> (u64, HashMap<(u64, u64), u32>) {
    let mut names: HashMap<(u64, u64), u32> = HashMap::new();
    let mut total = 0u64;
    walk_tree(root, &mut |entry| {
        if !entry.names_plain_dir() {
            match inode_of(&entry.meta) {
                Some(id) => {
                    let count = names.entry(id).or_default();
                    if *count == 0 {
                        total += allocated_of(&entry.meta);
                    }
                    *count += 1;
                }
                None => total += allocated_of(&entry.meta),
            }
        }
        true
    });
    (total, names)
}

/// Fusion classification (D3.8): object and record files are counted and LRU-evictable.
pub(super) fn is_fusion_object(name: &str) -> bool {
    !name.contains(".tmp")
        && [".o", ".library", ".pruned", ".bodies"].iter().any(|suffix| name.ends_with(suffix))
}

/// Walks every entry below `dir` (never following symlinks), depth first.
/// `visit` returns false to stop; the result says whether the walk completed.
pub(super) fn walk_tree(dir: &Path, visit: &mut dyn FnMut(&Entry) -> bool) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(next) = stack.pop() {
        for entry in list_entries(&next).unwrap_or_default() {
            if !visit(&entry) {
                return false;
            }
            if entry.names_plain_dir() {
                stack.push(entry.path.clone());
            }
        }
    }
    true
}

/// Total of every file below a yield entry directory.
pub(super) fn dir_footprint(dir: &Path) -> (u64, u64) {
    let (mut logical, mut allocated) = (0u64, 0u64);
    walk_tree(dir, &mut |entry| {
        if !entry.names_plain_dir() {
            logical += entry.meta.len();
            allocated += allocated_of(&entry.meta);
        }
        true
    });
    (logical, allocated)
}

/// The §12.22 figure: every non-directory below `root`, unique inodes, allocated
/// blocks. Returns (bytes, finished).
pub(super) fn measure_depot(root: &Path, deadline: Option<Instant>) -> (u64, bool) {
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let mut total = 0u64;
    let finished = walk_tree(root, &mut |entry| {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return false;
        }
        if !entry.names_plain_dir() && inode_of(&entry.meta).is_none_or(|id| seen.insert(id)) {
            total += allocated_of(&entry.meta);
        }
        true
    });
    (total, finished)
}

/// The inspect_root gate of D3.15.
pub(super) fn gate(depot: &Depot) -> DepotResult<bool> {
    match inspect_root(depot.root()) {
        RootState::Ready => Ok(true),
        RootState::Missing | RootState::Empty => Ok(false),
        RootState::Foreign { why } => Err(DepotError::NotADepot { root: depot.root().to_path_buf(), why }),
    }
}

fn count_keyed(depot: &Depot, area: &str, out_of_time: &mut dyn FnMut() -> bool) -> (Count, bool) {
    let mut count = Count::default();
    let (keyed_all, blind) = census_keyed(depot, area);
    if !blind.is_empty() {
        return (count, false);
    }
    for keyed in keyed_all {
        if out_of_time() {
            return (count, false);
        }
        if keyed.entry.meta.is_file() {
            count.files += 1;
            count.bytes += keyed.entry.meta.len();
        }
    }
    (count, true)
}

fn tally_instance(depot: &Depot, deadline: Instant) -> Tally {
    let mut finished = true;
    let mut out_of_time = || Instant::now() >= deadline;
    let mut tally = Tally::default();
    let mut units = Count::default();
    let (ledger, blind) = census_ledger(depot);
    finished &= blind.is_empty();
    for file in ledger {
        if out_of_time() {
            finished = false;
            break;
        }
        if file.entry.meta.is_file() {
            units.files += 1;
            units.bytes += file.entry.meta.len();
        }
    }
    tally.units = units;
    let (bare, done) = count_keyed(depot, AREA_BARE, &mut out_of_time);
    tally.bare = bare;
    finished &= done;
    let (squeezed, done) = count_keyed(depot, AREA_SQUEEZED, &mut out_of_time);
    tally.squeezed = squeezed;
    finished &= done;
    if let Some(dir) = area_dir(depot, &[AREA_SICKBAY]) {
        tally.sickbay_items = list_entries(&dir).map(|e| e.len() as u64).unwrap_or(0);
    }
    if !depot.is_natives() {
        let (casts, done) = count_keyed(depot, AREA_CASTS, &mut out_of_time);
        tally.casts = casts;
        finished &= done;
        for keyed in keyed_entries(depot, AREA_YIELDS) {
            if out_of_time() {
                finished = false;
                break;
            }
            if keyed.entry.names_plain_dir() {
                tally.yields.files += 1;
                tally.yields.bytes += dir_footprint(&keyed.entry.path).0;
            }
        }
        if let Some(dir) = area_dir(depot, &[AREA_FUSION]) {
            let mut fusion = Count::default();
            finished &= walk_tree(&dir, &mut |entry| {
                if out_of_time() {
                    return false;
                }
                if entry.meta.is_file() && is_fusion_object(entry.text()) {
                    fusion.files += 1;
                    fusion.bytes += entry.meta.len();
                }
                true
            });
            tally.fusion = fusion;
        }
    }
    tally.finished = finished;
    tally
}

impl Depot {
    /// Inventory of this instance (and, for the main instance, its natives instance).
    /// Missing/empty root → `NoDepot` having touched nothing; foreign → `NotADepot`.
    pub fn tally(&self, budget: Duration) -> DepotResult<Survey<Tally>> {
        if !gate(self)? {
            return Ok(Survey::NoDepot);
        }
        let deadline = Instant::now() + budget;
        let mut tally = tally_instance(self, deadline);
        if !self.is_natives() {
            let natives = tally_instance(&self.natives(), deadline);
            tally.finished &= natives.finished;
            tally.natives = Some(Box::new(natives));
        }
        let (bytes, done) = measure_depot(&self.real_root(), Some(deadline));
        tally.depot_bytes = bytes;
        tally.finished &= done;
        Ok(Survey::Found(tally))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_depot, scratch_dir};

    #[test]
    fn upkeep_tally_counts_areas_and_unique_inode_size() {
        let (root, depot) = scratch_depot("upkeep-tally");
        let a = depot.put_bytes(&vec![1u8; 10_000]).unwrap();
        depot.put_bytes(b"small").unwrap();
        depot.natives().put_bytes(b"native object").unwrap();
        let fusion = depot.ready_dir(&["fusion", "sub"]).unwrap();
        crate::testkit::sow_files(&fusion, &[("x.o", &[0u8; 300]), ("lib.library", b"rec"), ("hint.txt", b"aux"), ("y.o.tmp123", b"tmp")]);
        let Survey::Found(before) = depot.tally(Duration::from_secs(30)).unwrap() else { panic!() };
        assert_eq!(before.bare, Count { files: 2, bytes: 10_005 });
        assert_eq!(before.fusion, Count { files: 2, bytes: 303 });
        assert_eq!(before.natives.as_ref().unwrap().bare.files, 1);
        assert!(before.finished);
        // A hard link to an object does not count twice.
        let mono = depot.ready_dir(&["mono"]).unwrap();
        std::fs::hard_link(depot.bare_path(&a), mono.join("same-inode")).unwrap();
        let Survey::Found(after) = depot.tally(Duration::from_secs(30)).unwrap() else { panic!() };
        #[cfg(unix)]
        assert_eq!(after.depot_bytes, before.depot_bytes);
        assert!(after.depot_bytes >= 10_000);
        assert!(root.join(".depot-edition").exists());
        // An exhausted budget reports an unfinished walk.
        let Survey::Found(rushed) = depot.tally(Duration::ZERO).unwrap() else { panic!() };
        assert!(!rushed.finished);
    }

    #[test]
    fn upkeep_tally_missing_empty_and_foreign_roots() {
        let dir = scratch_dir("upkeep-tally-roots");
        let missing = Depot::at(dir.join("missing"));
        assert!(matches!(missing.tally(Duration::from_secs(1)), Ok(Survey::NoDepot)));
        assert!(!dir.join("missing").exists());
        let empty = Depot::at(&dir);
        assert!(matches!(empty.tally(Duration::from_secs(1)), Ok(Survey::NoDepot)));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing was created");
        std::fs::write(dir.join("stray"), b"x").unwrap();
        assert!(matches!(empty.tally(Duration::from_secs(1)), Err(DepotError::NotADepot { .. })));
    }

    #[cfg(unix)]
    #[test]
    fn upkeep_tally_never_follows_symlinked_dirs() {
        let (root, depot) = scratch_depot("upkeep-tally-link");
        let outside = root.parent().unwrap().join("outside");
        std::fs::create_dir_all(outside.join("abc")).unwrap();
        let key = crate::hexkey::hash_of_bytes(b"outside");
        std::fs::write(outside.join(key.shard()), b"").ok();
        std::fs::create_dir_all(depot.base()).unwrap();
        std::os::unix::fs::symlink(&outside, depot.base().join("bare")).unwrap();
        let Survey::Found(t) = depot.tally(Duration::from_secs(5)).unwrap() else { panic!() };
        assert_eq!(t.bare, Count::default());
    }
}
