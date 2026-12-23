//! Audit (§11.10.3, D3.13, D3.15): re-hash every object, check every unit entry,
//! cast and yield of the main and natives instances, and quarantine (or only
//! report) what is wrong. Directories that cannot be listed are reported, never moved.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::tally::{gate, is_shard_name, list_entries, vet_areas, Entry};
use super::{AreaCheck, AuditMode, AuditProblem, AuditReason, AuditReport, AuditResult, Survey};
use crate::cast::codec::{CastRecord, CAST_RECORD_LIMIT_BYTES};
use crate::cast::companion::companion_blob_refs;
use crate::fault::{DepotError, DepotResult, IntegrityFault};
use crate::fsguard::{open_unfollowed, read_capped};
use crate::hexkey::{digest_reader, HexKey};
use crate::layout::{Depot, AREA_BARE, AREA_CASTS, AREA_CAST_COMPANIONS, AREA_LEDGER, AREA_SQUEEZED, AREA_YIELDS, ROSTER_LEAF};
use crate::ledger::{rel_path_is_safe, Payload, UnitRecord, UNIT_RECORD_LIMIT_BYTES};
use crate::squeeze::unpack_inline;
use crate::yields::codec::{SnapItem, YieldCard, CARD_LEAF, CARD_LIMIT_BYTES, OUTDIR_LEAF, PRINTOUT_LEAF};

/// Prefix of a yield entry still being built (D3.7 publication); never audited.
const BUILD_DIR_PREFIX: &str = ".wz~";

/// Which counter a check lands in.
#[derive(Clone, Copy)]
enum Tier {
    Units,
    Casts,
    Yields,
    Objects,
}

/// Verified objects of one instance: the size of each intact form.
#[derive(Default)]
struct Verified {
    bare: HashMap<HexKey, u64>,
    squeezed: HashMap<HexKey, u64>,
    present: std::collections::HashSet<HexKey>,
}

impl Verified {
    fn holds(&self, key: &HexKey, size: u64) -> bool {
        self.bare.get(key) == Some(&size) || self.squeezed.get(key) == Some(&size)
    }
}

struct AuditJob {
    mode: AuditMode,
    report: AuditReport,
}

impl Depot {
    /// Audits this main instance and its natives instance (natives figures go to
    /// `cc_units` / `cc_objects`).
    pub fn audit(&self, mode: AuditMode) -> DepotResult<Survey<AuditReport>> {
        if !gate(self)? {
            return Ok(Survey::NoDepot);
        }
        vet_areas(self)?;
        if !self.is_natives() {
            vet_areas(&self.natives())?;
        }
        let mut job = AuditJob { mode, report: AuditReport::default() };
        job.audit_instance(self);
        if !self.is_natives() {
            job.audit_instance(&self.natives());
        }
        Ok(Survey::Found(job.report))
    }
}

/// Why a file could not be read or decoded.
enum Unread {
    Gone,
    Fault(AuditReason),
}

/// Reads a regular file without following a symlink, capped.
fn read_regular(path: &Path, cap: u64) -> Result<Vec<u8>, Unread> {
    let mut file = match open_unfollowed(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(Unread::Gone),
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(Unread::Fault(AuditReason::NotRegular)),
        Err(e) => return Err(Unread::Fault(AuditReason::Unreadable(e.to_string()))),
    };
    match file.metadata() {
        Ok(meta) if !meta.is_file() => return Err(Unread::Fault(AuditReason::NotRegular)),
        Ok(meta) if meta.len() > cap => return Err(Unread::Fault(AuditReason::Undecodable)),
        Ok(_) => {}
        Err(e) => return Err(Unread::Fault(AuditReason::Unreadable(e.to_string()))),
    }
    read_capped(&mut file, cap).map_err(|e| match e.kind() {
        std::io::ErrorKind::InvalidData => Unread::Fault(AuditReason::Undecodable),
        _ => Unread::Fault(AuditReason::Unreadable(e.to_string())),
    })
}

/// A roster is zero or more `<64 hex>\n` lines, strictly sorted.
fn roster_is_well_formed(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else { return false };
    if text.is_empty() {
        return true;
    }
    let Some(body) = text.strip_suffix('\n') else { return false };
    let mut previous: Option<&str> = None;
    for line in body.split('\n') {
        if HexKey::parse(line).is_none() || previous.is_some_and(|p| p >= line) {
            return false;
        }
        previous = Some(line);
    }
    true
}

/// True when the stored payload is intact (embedded, or a verified object).
fn payload_intact(payload: &Payload, objects: &Verified) -> bool {
    match payload {
        Payload::Empty => true,
        Payload::Inline { raw_len, sha, packed } => unpack_inline(packed, *raw_len, sha).is_ok(),
        Payload::Object { key, len } => objects.holds(key, *len),
    }
}

/// Hashes `<dir>/<rel>` when every component below `dir` is a real directory and the
/// leaf a regular file. Returns (hash, length).
fn hash_inside(dir: &Path, rel: &str) -> Option<(HexKey, u64)> {
    if !rel_path_is_safe(rel) {
        return None;
    }
    let mut cursor = dir.to_path_buf();
    let parts: Vec<&str> = rel.split('/').collect();
    for (i, part) in parts.iter().enumerate() {
        cursor.push(part);
        let meta = std::fs::symlink_metadata(&cursor).ok()?;
        let last = i + 1 == parts.len();
        if (last && !meta.is_file()) || (!last && !meta.file_type().is_dir()) {
            return None;
        }
    }
    let mut file = open_unfollowed(&cursor).ok()?;
    digest_reader(&mut file).ok()
}

impl AuditJob {
    fn tally(&mut self, natives: bool, tier: Tier) -> &mut AreaCheck {
        match (tier, natives) {
            (Tier::Units, false) => &mut self.report.units,
            (Tier::Units, true) => &mut self.report.cc_units,
            (Tier::Objects, false) => &mut self.report.objects,
            (Tier::Objects, true) => &mut self.report.cc_objects,
            (Tier::Casts, _) => &mut self.report.casts,
            (Tier::Yields, _) => &mut self.report.yields,
        }
    }

    /// Records one checked item.
    fn checked(&mut self, depot: &Depot, tier: Tier) {
        self.tally(depot.is_natives(), tier).checked += 1;
    }

    /// Records a flagged item and moves it aside unless report-only.
    fn flag(&mut self, depot: &Depot, tier: Tier, area: &str, path: &Path, reason: AuditReason) {
        self.tally(depot.is_natives(), tier).corrupt += 1;
        let result = match self.mode {
            AuditMode::ReportOnly => AuditResult::Found,
            AuditMode::Quarantine => match depot.send_to_sickbay(path, area) {
                Ok(moved) => {
                    self.report.quarantined += 1;
                    AuditResult::Quarantined(moved)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    self.report.vanished += 1;
                    AuditResult::AlreadyGone
                }
                Err(e) => {
                    self.report.not_moved += 1;
                    AuditResult::NotMoved(e.to_string())
                }
            },
        };
        self.report.problems.push(AuditProblem { path: path.to_path_buf(), reason, result });
    }

    /// A directory that cannot be listed: reported as unreadable, never moved.
    fn unlistable(&mut self, depot: &Depot, tier: Tier, path: &Path, err: &std::io::Error) {
        self.tally(depot.is_natives(), tier).corrupt += 1;
        self.report.problems.push(AuditProblem {
            path: path.to_path_buf(),
            reason: AuditReason::Unreadable(err.to_string()),
            result: AuditResult::Found,
        });
    }

    fn audit_instance(&mut self, depot: &Depot) {
        let base = depot.base();
        match depot.seek_dir(&[]) {
            Ok(None) => return,
            Ok(Some(_)) => {}
            Err(e) => {
                self.tally(depot.is_natives(), Tier::Objects).corrupt += 1;
                self.report.problems.push(AuditProblem {
                    path: base,
                    reason: AuditReason::Unreadable(e.to_string()),
                    result: AuditResult::Found,
                });
                return;
            }
        }
        let mut objects = Verified::default();
        self.audit_objects(depot, AREA_BARE, &mut objects);
        self.audit_objects(depot, AREA_SQUEEZED, &mut objects);
        self.audit_ledger(depot, &objects);
        if !depot.is_natives() {
            self.audit_casts(depot, &objects);
            self.audit_yields(depot);
        }
    }

    /// The shard directories of a sharded area; junk at shard level is flagged.
    fn shards(&mut self, depot: &Depot, tier: Tier, area: &str) -> Vec<Entry> {
        let path = depot.base().join(area);
        let dir = match depot.seek_dir(&[area]) {
            Ok(Some(dir)) => dir,
            Ok(None) => return Vec::new(),
            Err(_) => {
                self.checked(depot, tier);
                self.flag(depot, tier, area, &path, AuditReason::NotADirectory);
                return Vec::new();
            }
        };
        let entries = match list_entries(&dir) {
            Ok(entries) => entries,
            Err(e) => {
                self.unlistable(depot, tier, &dir, &e);
                return Vec::new();
            }
        };
        let mut shards = Vec::new();
        for entry in entries {
            if !is_shard_name(entry.text()) {
                if area == AREA_YIELDS && entry.text().starts_with(BUILD_DIR_PREFIX) {
                    continue;
                }
                self.checked(depot, tier);
                self.flag(depot, tier, area, &entry.path, AuditReason::BadShard);
            } else if !entry.names_plain_dir() {
                self.checked(depot, tier);
                self.flag(depot, tier, area, &entry.path, AuditReason::NotADirectory);
            } else {
                shards.push(entry);
            }
        }
        shards
    }

    /// Lists a shard; an unlistable one is reported and skipped.
    fn list_shard(&mut self, depot: &Depot, tier: Tier, shard: &Entry) -> Vec<Entry> {
        match list_entries(&shard.path) {
            Ok(entries) => entries,
            Err(e) => {
                self.unlistable(depot, tier, &shard.path, &e);
                Vec::new()
            }
        }
    }

    /// The key of `<shard>/<name>` when the name is valid hex of that shard.
    fn key_in_shard(shard: &Entry, entry: &Entry) -> Option<HexKey> {
        HexKey::parse(entry.text()).filter(|k| k.shard() == shard.text())
    }

    fn audit_objects(&mut self, depot: &Depot, area: &str, objects: &mut Verified) {
        for shard in self.shards(depot, Tier::Objects, area) {
            for entry in self.list_shard(depot, Tier::Objects, &shard) {
                let Some(key) = Self::key_in_shard(&shard, &entry) else {
                    self.checked(depot, Tier::Objects);
                    self.flag(depot, Tier::Objects, area, &entry.path, AuditReason::BadName);
                    continue;
                };
                if !entry.meta.is_file() {
                    self.checked(depot, Tier::Objects);
                    objects.present.insert(key);
                    self.flag(depot, Tier::Objects, area, &entry.path, AuditReason::NotRegular);
                    continue;
                }
                let verdict = if area == AREA_BARE {
                    depot.check_bare(&key, None)
                } else {
                    depot.check_squeezed(&key, None).map(|bytes| bytes.len() as u64)
                };
                let reason = match verdict {
                    Ok(size) => {
                        self.checked(depot, Tier::Objects);
                        objects.present.insert(key);
                        if area == AREA_BARE {
                            objects.bare.insert(key, size);
                        } else {
                            objects.squeezed.insert(key, size);
                        }
                        continue;
                    }
                    // Vanished during the audit: skipped.
                    Err(DepotError::Absent) => continue,
                    Err(DepotError::Integrity { fault: IntegrityFault::Undecodable(_), .. }) => AuditReason::Undecodable,
                    Err(DepotError::Integrity { fault: IntegrityFault::NotRegular, .. }) => AuditReason::NotRegular,
                    Err(DepotError::Integrity { .. }) => AuditReason::ContentMismatch,
                    Err(DepotError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(other) => AuditReason::Unreadable(other.to_string()),
                };
                self.checked(depot, Tier::Objects);
                objects.present.insert(key);
                self.flag(depot, Tier::Objects, area, &entry.path, reason);
            }
        }
    }

    fn audit_ledger(&mut self, depot: &Depot, objects: &Verified) {
        for shard in self.shards(depot, Tier::Units, AREA_LEDGER) {
            for pk_dir in self.list_shard(depot, Tier::Units, &shard) {
                if Self::key_in_shard(&shard, &pk_dir).is_none() {
                    self.checked(depot, Tier::Units);
                    self.flag(depot, Tier::Units, AREA_LEDGER, &pk_dir.path, AuditReason::BadName);
                    continue;
                }
                if !pk_dir.names_plain_dir() {
                    self.checked(depot, Tier::Units);
                    self.flag(depot, Tier::Units, AREA_LEDGER, &pk_dir.path, AuditReason::NotADirectory);
                    continue;
                }
                for entry in self.list_shard(depot, Tier::Units, &pk_dir) {
                    if entry.text() == ROSTER_LEAF {
                        self.audit_roster(depot, &entry);
                        continue;
                    }
                    self.checked(depot, Tier::Units);
                    if HexKey::parse(entry.text()).is_none() {
                        self.flag(depot, Tier::Units, AREA_LEDGER, &entry.path, AuditReason::BadName);
                        continue;
                    }
                    if let Some(reason) = Self::unit_fault(&entry, objects) {
                        self.flag(depot, Tier::Units, AREA_LEDGER, &entry.path, reason);
                    }
                }
            }
        }
    }

    /// `roster` is the only legal non-hex name: fine when regular and well formed.
    fn audit_roster(&mut self, depot: &Depot, entry: &Entry) {
        let well_formed = entry.meta.is_file()
            && read_regular(&entry.path, UNIT_RECORD_LIMIT_BYTES).is_ok_and(|bytes| roster_is_well_formed(&bytes));
        if !well_formed && std::fs::symlink_metadata(&entry.path).is_ok() {
            self.checked(depot, Tier::Units);
            self.flag(depot, Tier::Units, AREA_LEDGER, &entry.path, AuditReason::RosterMalformed);
        }
    }

    /// The first thing wrong with one unit entry file, if any.
    fn unit_fault(entry: &Entry, objects: &Verified) -> Option<AuditReason> {
        if !entry.meta.is_file() {
            return Some(AuditReason::NotRegular);
        }
        let bytes = match read_regular(&entry.path, UNIT_RECORD_LIMIT_BYTES) {
            Ok(bytes) => bytes,
            Err(Unread::Gone) => return None,
            Err(Unread::Fault(reason)) => return Some(reason),
        };
        let Some(record) = UnitRecord::decode(&bytes) else { return Some(AuditReason::Undecodable) };
        for output in &record.outputs {
            if !objects.holds(&output.key, output.size) {
                return Some(if objects.present.contains(&output.key) {
                    AuditReason::OutputDamaged(output.rel_path.clone())
                } else {
                    AuditReason::OutputMissing(output.rel_path.clone())
                });
            }
        }
        if ![&record.stderr, &record.stdout].iter().all(|p| payload_intact(p, objects)) {
            return Some(AuditReason::DiagnosticsBad);
        }
        if let Some((_, payload)) = &record.depinfo
            && !payload_intact(payload, objects)
        {
            return Some(AuditReason::DepinfoBad);
        }
        None
    }

    fn audit_casts(&mut self, depot: &Depot, objects: &Verified) {
        for shard in self.shards(depot, Tier::Casts, AREA_CASTS) {
            for entry in self.list_shard(depot, Tier::Casts, &shard) {
                self.checked(depot, Tier::Casts);
                if Self::key_in_shard(&shard, &entry).is_none() {
                    self.flag(depot, Tier::Casts, AREA_CASTS, &entry.path, AuditReason::BadName);
                    continue;
                }
                if !entry.meta.is_file() {
                    self.flag(depot, Tier::Casts, AREA_CASTS, &entry.path, AuditReason::NotRegular);
                    continue;
                }
                let bytes = match read_regular(&entry.path, CAST_RECORD_LIMIT_BYTES) {
                    Ok(bytes) => bytes,
                    Err(Unread::Gone) => continue,
                    Err(Unread::Fault(reason)) => {
                        self.flag(depot, Tier::Casts, AREA_CASTS, &entry.path, reason);
                        continue;
                    }
                };
                let Some(record) = CastRecord::decode(&bytes) else {
                    self.flag(depot, Tier::Casts, AREA_CASTS, &entry.path, AuditReason::Undecodable);
                    continue;
                };
                if let Some(bad) = record.artifacts.iter().find(|a| !objects.holds(&a.key, a.size)) {
                    let reason = AuditReason::CastObjectBad(bad.key.as_str().to_string());
                    self.flag(depot, Tier::Casts, AREA_CASTS, &entry.path, reason);
                }
                if let Some(key) = Self::key_in_shard(&shard, &entry) {
                    match depot.seek_dir(&[AREA_CAST_COMPANIONS, key.shard()]) {
                        Ok(Some(comp_shard)) => {
                            let comp_path = comp_shard.join(key.as_str());
                            if let Ok(meta) = std::fs::symlink_metadata(&comp_path) {
                                if !meta.is_file() {
                                    self.flag(depot, Tier::Casts, AREA_CAST_COMPANIONS, &comp_path, AuditReason::NotRegular);
                                } else if let Ok(cbytes) = read_regular(&comp_path, CAST_RECORD_LIMIT_BYTES) {
                                    match companion_blob_refs(&cbytes) {
                                        None => {
                                            self.flag(depot, Tier::Casts, AREA_CAST_COMPANIONS, &comp_path, AuditReason::Undecodable);
                                        }
                                        Some(blobs) => {
                                            for blob_key in blobs {
                                                let ok = match depot.seek_dir(&[AREA_CAST_COMPANIONS, "blobs", blob_key.shard()]) {
                                                    Ok(Some(bdir)) => std::fs::symlink_metadata(bdir.join(blob_key.as_str()))
                                                        .is_ok_and(|m| m.is_file()),
                                                    _ => false,
                                                };
                                                if !ok {
                                                    self.flag(
                                                        depot,
                                                        Tier::Casts,
                                                        AREA_CAST_COMPANIONS,
                                                        &comp_path,
                                                        AuditReason::CastObjectBad(blob_key.as_str().to_string()),
                                                    );
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(DepotError::UnsafePath(bad)) => {
                            self.flag(depot, Tier::Casts, AREA_CAST_COMPANIONS, &bad, AuditReason::NotADirectory);
                        }
                        Err(err) => {
                            let path = depot.base().join(AREA_CAST_COMPANIONS).join(key.shard());
                            self.unlistable(depot, Tier::Casts, &path, &std::io::Error::other(err.to_string()));
                        }
                    }
                    match depot.seek_dir(&[AREA_CAST_COMPANIONS, "trees", key.shard()]) {
                        Ok(Some(tdir)) => {
                            let tree_path = tdir.join(key.as_str());
                            if let Ok(meta) = std::fs::symlink_metadata(&tree_path)
                                && !meta.file_type().is_dir()
                            {
                                self.flag(depot, Tier::Casts, AREA_CAST_COMPANIONS, &tree_path, AuditReason::NotADirectory);
                            }
                        }
                        Ok(None) => {}
                        Err(DepotError::UnsafePath(bad)) => {
                            self.flag(depot, Tier::Casts, AREA_CAST_COMPANIONS, &bad, AuditReason::NotADirectory);
                        }
                        Err(err) => {
                            let path = depot.base().join(AREA_CAST_COMPANIONS).join("trees").join(key.shard());
                            self.unlistable(depot, Tier::Casts, &path, &std::io::Error::other(err.to_string()));
                        }
                    }
                }
            }
        }
    }

    fn audit_yields(&mut self, depot: &Depot) {
        for shard in self.shards(depot, Tier::Yields, AREA_YIELDS) {
            for entry in self.list_shard(depot, Tier::Yields, &shard) {
                if entry.text().starts_with(BUILD_DIR_PREFIX) {
                    continue;
                }
                self.checked(depot, Tier::Yields);
                if Self::key_in_shard(&shard, &entry).is_none() {
                    self.flag(depot, Tier::Yields, AREA_YIELDS, &entry.path, AuditReason::BadName);
                    continue;
                }
                if !entry.names_plain_dir() {
                    self.flag(depot, Tier::Yields, AREA_YIELDS, &entry.path, AuditReason::NotADirectory);
                    continue;
                }
                if let Some(reason) = Self::yield_fault(&entry.path) {
                    self.flag(depot, Tier::Yields, AREA_YIELDS, &entry.path, reason);
                }
            }
        }
    }

    /// The first thing wrong with one yield entry directory, if any.
    fn yield_fault(dir: &Path) -> Option<AuditReason> {
        let card = match read_regular(&dir.join(CARD_LEAF), CARD_LIMIT_BYTES) {
            Ok(bytes) => YieldCard::decode(&bytes),
            Err(Unread::Gone) => None,
            Err(Unread::Fault(AuditReason::Unreadable(why))) => return Some(AuditReason::Unreadable(why)),
            Err(Unread::Fault(_)) => None,
        };
        let Some(card) = card else { return Some(AuditReason::Undecodable) };
        if hash_inside(dir, PRINTOUT_LEAF) != Some((card.printout_sha, card.printout_size)) {
            return Some(AuditReason::YieldFileBad(PRINTOUT_LEAF.to_string()));
        }
        let outdir: PathBuf = dir.join(OUTDIR_LEAF);
        for item in &card.items {
            if let SnapItem::File { rel, size, sha, .. } = item {
                let intact = std::fs::symlink_metadata(&outdir).is_ok_and(|m| m.file_type().is_dir())
                    && hash_inside(&outdir, rel) == Some((*sha, *size));
                if !intact {
                    return Some(AuditReason::YieldFileBad(rel.clone()));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::codec::CastArtifact;
    use crate::hexkey::hash_of_bytes;
    use crate::ledger::UnitOutput;
    use crate::testkit::{scratch_depot, scratch_dir};

    fn audit(depot: &Depot, mode: AuditMode) -> AuditReport {
        match depot.audit(mode).unwrap() {
            Survey::Found(r) => r,
            Survey::NoDepot => panic!("no depot"),
        }
    }

    fn unit(tag: &str, outputs: Vec<UnitOutput>) -> UnitRecord {
        UnitRecord {
            label: tag.into(),
            created_secs: 0,
            compile_ms: 0,
            inputs: vec![],
            env: vec![],
            outputs,
            depinfo: None,
            stderr: Payload::Empty,
            stdout: Payload::Empty,
        }
    }

    fn output(key: HexKey, size: u64) -> UnitOutput {
        UnitOutput { rel_path: "deps/libx.rlib".into(), key, size, executable: false }
    }

    /// Writes a unit entry; returns its path.
    fn put_unit(depot: &Depot, tag: &str, rec: &UnitRecord) -> PathBuf {
        let pk = hash_of_bytes(tag.as_bytes());
        let vk = hash_of_bytes(b"v");
        depot.write_unit(&pk, &vk, rec).unwrap();
        depot.base().join("ledger").join(pk.shard()).join(pk.as_str()).join(vk.as_str())
    }

    fn put_cast(depot: &Depot, tag: &str, key: HexKey, size: u64) -> PathBuf {
        let rec = CastRecord {
            tree: "c".repeat(40),
            artifacts: vec![CastArtifact { rel: "app".into(), key, size, executable: true }],
            seen: vec![],
            env: vec![],
            external: vec![],
        };
        let name = hash_of_bytes(tag.as_bytes());
        let path = depot.ready_dir(&["casts", name.shard()]).unwrap().join(name.as_str());
        std::fs::write(&path, rec.encode()).unwrap();
        path
    }

    /// Writes a yield entry with one snapshot file; returns its directory.
    fn put_yield(depot: &Depot, tag: &str) -> PathBuf {
        let name = hash_of_bytes(tag.as_bytes());
        let dir = depot.ready_dir(&["yields", name.shard(), name.as_str(), "outdir", "gen"]).unwrap();
        let dir = dir.parent().unwrap().parent().unwrap().to_path_buf();
        std::fs::write(dir.join("printout"), b"cargo:rerun-if-changed=build.rs\n").unwrap();
        std::fs::write(dir.join("outdir/gen/bindings.rs"), b"pub fn f() {}\n").unwrap();
        let card = YieldCard {
            package: "demo".into(),
            watches: vec![],
            watch_all: None,
            env_watches: vec![],
            printout_size: 32,
            printout_sha: hash_of_bytes(b"cargo:rerun-if-changed=build.rs\n"),
            items: vec![
                SnapItem::Dir { rel: "gen".into(), mode: 0o755 },
                SnapItem::File {
                    rel: "gen/bindings.rs".into(),
                    mode: 0o644,
                    size: 14,
                    sha: hash_of_bytes(b"pub fn f() {}\n"),
                    tokens: false,
                },
            ],
        };
        std::fs::write(dir.join("card"), card.encode()).unwrap();
        dir
    }

    /// Objects are published read-only; make one writable and replace its bytes.
    fn overwrite(path: &Path, bytes: &[u8]) {
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(path, perms).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn reasons(report: &AuditReport) -> Vec<AuditReason> {
        report.problems.iter().map(|p| p.reason.clone()).collect()
    }

    #[test]
    fn upkeep_audit_counts_clean_areas_and_moves_nothing() {
        let (_root, depot) = scratch_depot("upkeep-audit-clean");
        let key = depot.put_bytes(b"library bytes").unwrap();
        put_unit(&depot, "a", &unit("a", vec![output(key, 13)]));
        put_cast(&depot, "c", key, 13);
        put_yield(&depot, "y");
        let natives = depot.natives();
        let cc = natives.put_bytes(b"object code").unwrap();
        put_unit(&natives, "n", &unit("n", vec![output(cc, 11)]));
        let r = audit(&depot, AuditMode::Quarantine);
        assert!(r.problems.is_empty(), "{:?}", reasons(&r));
        assert_eq!(r.units, AreaCheck { checked: 1, corrupt: 0 });
        assert_eq!(r.casts, AreaCheck { checked: 1, corrupt: 0 });
        assert_eq!(r.yields, AreaCheck { checked: 1, corrupt: 0 });
        assert!(r.objects.checked >= 1 && r.objects.corrupt == 0);
        assert_eq!(r.cc_units, AreaCheck { checked: 1, corrupt: 0 });
        assert!(r.cc_objects.checked >= 1);
        assert!(!depot.base().join("sickbay").exists(), "nothing quarantined, nothing created");
    }

    #[test]
    fn upkeep_audit_flags_every_corruption_kind() {
        let (_root, depot) = scratch_depot("upkeep-audit-bad");
        let base = depot.base();
        // Object-area junk.
        std::fs::create_dir_all(base.join("bare/zzz")).unwrap();
        std::fs::write(base.join("bare/abc"), b"x").unwrap();
        let good = depot.put_bytes(b"good object").unwrap();
        std::fs::write(base.join("bare").join(good.shard()).join("junk"), b"x").unwrap();
        let damaged = depot.put_bytes(b"soon damaged").unwrap();
        overwrite(&depot.bare_path(&damaged), b"tampered!!!!");
        let garbled = hash_of_bytes(b"garbled");
        std::fs::create_dir_all(depot.squeezed_path(&garbled).parent().unwrap()).unwrap();
        std::fs::write(depot.squeezed_path(&garbled), b"not a squeezed object").unwrap();
        #[cfg(unix)]
        {
            let linked = hash_of_bytes(b"linked");
            std::fs::create_dir_all(depot.bare_path(&linked).parent().unwrap()).unwrap();
            std::os::unix::fs::symlink("/etc/hosts", depot.bare_path(&linked)).unwrap();
        }
        // Units, one fault each.
        put_unit(&depot, "missing", &unit("missing", vec![output(hash_of_bytes(b"nowhere"), 3)]));
        put_unit(&depot, "damaged", &unit("damaged", vec![output(damaged, 12)]));
        let mut diag = unit("diag", vec![output(good, 11)]);
        diag.stderr = Payload::Object { key: hash_of_bytes(b"gone"), len: 4 };
        put_unit(&depot, "diag", &diag);
        let mut dep = unit("dep", vec![output(good, 11)]);
        dep.depinfo = Some(("x.d".into(), Payload::Object { key: hash_of_bytes(b"gone d"), len: 6 }));
        put_unit(&depot, "dep", &dep);
        let undecodable = put_unit(&depot, "garbage", &unit("garbage", vec![]));
        std::fs::write(&undecodable, b"WZU garbage").unwrap();
        let pk_dir = undecodable.parent().unwrap().to_path_buf();
        std::fs::write(pk_dir.join("not-hex"), b"x").unwrap();
        std::fs::write(pk_dir.join("roster"), b"zz\n").unwrap();
        // Cast and yield.
        put_cast(&depot, "c", damaged, 12);
        let y = put_yield(&depot, "y");
        std::fs::write(y.join("outdir/gen/bindings.rs"), b"pub fn g() {}\n").unwrap();
        let y2 = put_yield(&depot, "y2");
        std::fs::write(y2.join("card"), b"nonsense\n").unwrap();

        let r = audit(&depot, AuditMode::ReportOnly);
        let found = reasons(&r);
        for expected in [
            AuditReason::BadShard,
            AuditReason::NotADirectory,
            AuditReason::BadName,
            AuditReason::ContentMismatch,
            AuditReason::Undecodable,
            AuditReason::OutputMissing("deps/libx.rlib".into()),
            AuditReason::OutputDamaged("deps/libx.rlib".into()),
            AuditReason::DiagnosticsBad,
            AuditReason::DepinfoBad,
            AuditReason::RosterMalformed,
            AuditReason::CastObjectBad(damaged.as_str().to_string()),
            AuditReason::YieldFileBad("gen/bindings.rs".into()),
        ] {
            assert!(found.contains(&expected), "missing {expected:?} in {found:?}");
        }
        #[cfg(unix)]
        assert!(found.contains(&AuditReason::NotRegular));
        assert!(r.problems.iter().all(|p| p.result == AuditResult::Found));
        assert!(!base.join("sickbay").exists(), "report-only moves nothing");
        assert!(r.units.corrupt >= 6 && r.casts.corrupt == 1 && r.yields.corrupt == 2);

        let q = audit(&depot, AuditMode::Quarantine);
        assert_eq!(q.problems.len(), r.problems.len());
        assert!(q.problems.iter().all(|p| matches!(p.result, AuditResult::Quarantined(_))), "{:?}", q.problems);
        assert_eq!(q.quarantined as usize, q.problems.len());
        assert!(!depot.bare_path(&damaged).exists());
        assert!(depot.bare_path(&good).exists());
        assert!(base.join("sickbay").read_dir().unwrap().count() > 0);
        // A second pass finds what quarantine left behind clean, apart from the
        // entries whose objects are now gone.
        let again = audit(&depot, AuditMode::ReportOnly);
        assert!(again.objects.corrupt == 0, "{:?}", reasons(&again));
    }

    #[cfg(unix)]
    #[test]
    fn upkeep_audit_reports_unreadable_entries() {
        use std::os::unix::fs::PermissionsExt;
        // SAFETY: plain libc call without arguments.
        if unsafe { libc::geteuid() } == 0 {
            return; // root reads everything
        }
        let (_root, depot) = scratch_depot("upkeep-audit-unreadable");
        let path = put_unit(&depot, "locked", &unit("locked", vec![]));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        let shard_dir = depot.ready_dir(&["casts", "abc"]).unwrap();
        std::fs::set_permissions(&shard_dir, std::fs::Permissions::from_mode(0o000)).unwrap();
        let r = audit(&depot, AuditMode::ReportOnly);
        std::fs::set_permissions(&shard_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let unreadable: Vec<&AuditProblem> =
            r.problems.iter().filter(|p| matches!(p.reason, AuditReason::Unreadable(_))).collect();
        assert_eq!(unreadable.len(), 2, "{:?}", r.problems);
        let q = audit(&depot, AuditMode::Quarantine);
        std::fs::set_permissions(&shard_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(q.problems.iter().any(|p| p.path == path && matches!(p.result, AuditResult::Quarantined(_))));
        assert!(shard_dir.exists(), "an unlistable directory is never moved");
    }

    #[test]
    fn upkeep_audit_accepts_well_formed_roster_and_flags_bad_ones() {
        let (_root, depot) = scratch_depot("upkeep-audit-roster");
        let path = put_unit(&depot, "r", &unit("r", vec![]));
        let roster = path.parent().unwrap().join("roster");
        let mut keys = [hash_of_bytes(b"1"), hash_of_bytes(b"2")];
        keys.sort();
        std::fs::write(&roster, format!("{}\n{}\n", keys[0], keys[1])).unwrap();
        assert!(audit(&depot, AuditMode::ReportOnly).problems.is_empty());
        std::fs::write(&roster, b"").unwrap();
        assert!(audit(&depot, AuditMode::ReportOnly).problems.is_empty());
        std::fs::write(&roster, format!("{}\n{}\n", keys[1], keys[0])).unwrap();
        let r = audit(&depot, AuditMode::ReportOnly);
        assert_eq!(reasons(&r), vec![AuditReason::RosterMalformed]);
        std::fs::remove_file(&roster).unwrap();
        std::fs::create_dir(&roster).unwrap();
        assert_eq!(reasons(&audit(&depot, AuditMode::ReportOnly)), vec![AuditReason::RosterMalformed]);
    }

    #[test]
    fn upkeep_audit_missing_empty_and_foreign_roots() {
        let dir = scratch_dir("upkeep-audit-roots");
        assert!(matches!(Depot::at(dir.join("missing")).audit(AuditMode::Quarantine), Ok(Survey::NoDepot)));
        assert!(!dir.join("missing").exists());
        assert!(matches!(Depot::at(&dir).audit(AuditMode::Quarantine), Ok(Survey::NoDepot)));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::write(dir.join("stray"), b"x").unwrap();
        assert!(matches!(Depot::at(&dir).audit(AuditMode::Quarantine), Err(DepotError::NotADepot { .. })));
    }
}
