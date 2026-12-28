//! `whizzler depot doctor` and orphan Git worktree GC:
//! combines CoW-deduped footprint, read-only integrity audit, filesystem disk budgets,
//! and orphan Git worktree / stale checkout detection & pruning.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::footprint::measure_footprint;
use super::tally::{allocated_of, area_dir, gate, list_entries, vet_areas};
use super::{AuditMode, AuditReport, Footprint, Survey, Tally};
use crate::cast::codec::unescape_text;
use crate::cast::gitdir::{checkout_path_is_orphan, detect_orphan_worktrees};
use crate::fault::DepotResult;
use crate::fsguard::open_unfollowed;
use crate::hexkey::HexKey;
use crate::layout::{Depot, AREA_WHOLELIBS, AREA_WZ};
use std::io::Read;

const WHOLELIB_HEADER: &str = "whizzler-wholelib 1";

/// Filesystem capacity and depot share for the volume holding the depot root.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskBudget {
    pub volume_total_bytes: Option<u64>,
    pub volume_available_bytes: Option<u64>,
    pub depot_on_disk_bytes: u64,
}

/// Orphan worktree references detected in the depot and the current Git repository.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OrphanWorktreeSummary {
    /// Stale `wholelibs` note files pointing at removed/broken worktree checkouts.
    pub depot_note_paths: Vec<PathBuf>,
    /// Stale Git `<common_dir>/worktrees/<name>` admin entries whose checkout disappeared.
    pub git_admin_dirs: Vec<PathBuf>,
    /// Reclaimable on-disk bytes across prunable orphan depot entries.
    pub reclaimable_bytes: u64,
}

impl OrphanWorktreeSummary {
    pub fn total_prunable(&self) -> usize {
        self.depot_note_paths.len() + self.git_admin_dirs.len()
    }
}

/// Complete diagnostic snapshot produced by `Depot::doctor`.
#[derive(Clone, Debug)]
pub struct DoctorReport {
    pub root: PathBuf,
    pub footprint: Footprint,
    pub clones_supported: Option<bool>,
    pub tally: Tally,
    pub audit: AuditReport,
    pub disk: DiskBudget,
    pub orphan_worktrees: OrphanWorktreeSummary,
    pub recommendations: Vec<String>,
}

impl DoctorReport {
    /// True when the integrity audit found zero corrupt entries across all areas.
    pub fn healthy(&self) -> bool {
        self.audit.problems.is_empty()
    }
}

/// Parses a `wholelibs` note and returns its target checkout path, if well-formed.
pub(crate) fn wholelib_note_checkout(path: &Path) -> Option<PathBuf> {
    let file = open_unfollowed(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(64 * 1024 + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 64 * 1024 {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    let body = text.strip_suffix('\n')?;
    let (header, escaped) = body.split_once('\n')?;
    if header != WHOLELIB_HEADER || escaped.contains('\n') {
        return None;
    }
    let decoded = unescape_text(escaped)?;
    (!decoded.is_empty()).then(|| PathBuf::from(decoded))
}

/// Queries total and available filesystem bytes for `path` (Unix `statvfs`, Windows `GetDiskFreeSpaceExW`).
pub(super) fn probe_disk_budget(
    #[cfg_attr(not(any(unix, windows)), allow(unused_variables))] path: &Path,
    depot_on_disk_bytes: u64,
) -> DiskBudget {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let Some(c_path) = CString::new(path.as_os_str().as_bytes()).ok() else {
            return DiskBudget { volume_total_bytes: None, volume_available_bytes: None, depot_on_disk_bytes };
        };
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `c_path` is a valid NUL-terminated path and `st` is valid writable storage.
        if unsafe { libc::statvfs(c_path.as_ptr(), &mut st) } == 0 {
            #[allow(clippy::unnecessary_cast)]
            let frag = st.f_frsize as u64;
            #[allow(clippy::unnecessary_cast)]
            let total = (st.f_blocks as u64).saturating_mul(frag);
            #[allow(clippy::unnecessary_cast)]
            let avail = (st.f_bavail as u64).saturating_mul(frag);
            return DiskBudget {
                volume_total_bytes: Some(total),
                volume_available_bytes: Some(avail),
                depot_on_disk_bytes,
            };
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                directory_name: *const u16,
                free_bytes_available: *mut u64,
                total_number_of_bytes: *mut u64,
                total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        if !wide[..wide.len() - 1].contains(&0) {
            let mut avail: u64 = 0;
            let mut total: u64 = 0;
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 path and `avail`/`total` are writable u64s.
            if unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, std::ptr::null_mut()) } != 0 {
                return DiskBudget {
                    volume_total_bytes: Some(total),
                    volume_available_bytes: Some(avail),
                    depot_on_disk_bytes,
                };
            }
        }
    }
    DiskBudget { volume_total_bytes: None, volume_available_bytes: None, depot_on_disk_bytes }
}

impl Depot {
    /// Scans the depot (and optional Git repository containing `cwd`) for orphan worktree
    /// records without modifying anything on disk.
    pub fn scan_orphan_worktrees(&self, cwd: Option<&Path>) -> OrphanWorktreeSummary {
        let mut summary = OrphanWorktreeSummary::default();
        if let Some(notes_dir) = area_dir(self, &[AREA_WZ, AREA_WHOLELIBS]) {
            for entry in list_entries(&notes_dir).unwrap_or_default() {
                if HexKey::parse(entry.text()).is_none() || !entry.meta.is_file() {
                    continue;
                }
                if let Some(checkout) = wholelib_note_checkout(&entry.path)
                    && checkout_path_is_orphan(&checkout)
                {
                    summary.reclaimable_bytes += allocated_of(&entry.meta);
                    summary.depot_note_paths.push(entry.path);
                }
            }
        }
        if let Some(dir) = cwd {
            for orphan in detect_orphan_worktrees(dir) {
                summary.git_admin_dirs.push(orphan.admin_dir);
            }
        }
        summary.depot_note_paths.sort();
        summary.git_admin_dirs.sort();
        summary
    }

    /// Prunes orphan depot worktree notes (and returns the summary). When `dry_run` is
    /// `true`, computes the exact prunable items without deleting anything.
    pub fn prune_orphan_worktrees(&self, cwd: Option<&Path>, dry_run: bool) -> OrphanWorktreeSummary {
        let summary = self.scan_orphan_worktrees(cwd);
        if !dry_run {
            for note in &summary.depot_note_paths {
                let _ = crate::fsguard::erase_path(note);
            }
        }
        summary
    }

    /// Read-only depot health check combining CoW-deduped footprint, integrity audit,
    /// volume disk budget, and prunable orphan Git worktree count.
    pub fn doctor(&self, cwd: &Path, tally_budget: Duration) -> DepotResult<Survey<DoctorReport>> {
        if !gate(self)? {
            return Ok(Survey::NoDepot);
        }
        vet_areas(self)?;
        if !self.is_natives() {
            vet_areas(&self.natives())?;
        }
        let real = self.real_root();
        let footprint = measure_footprint(&real).unwrap_or_default();
        let clones_supported = self.clones_supported(cwd);
        let tally = match self.tally(tally_budget)? {
            Survey::Found(t) => t,
            Survey::NoDepot => return Ok(Survey::NoDepot),
        };
        let audit = match self.audit(AuditMode::ReportOnly)? {
            Survey::Found(a) => a,
            Survey::NoDepot => return Ok(Survey::NoDepot),
        };
        let disk = probe_disk_budget(&real, footprint.on_disk);
        let orphan_worktrees = self.scan_orphan_worktrees(Some(cwd));
        let mut recommendations = Vec::new();
        if !audit.problems.is_empty() {
            recommendations.push(format!(
                "run `whizzler depot audit` to quarantine {} corrupt item(s)",
                audit.problems.len()
            ));
        }
        if tally.sickbay_items > 0 {
            recommendations.push(format!(
                "run `whizzler depot trim --unused-for 7d` to clear {} sickbay item(s)",
                tally.sickbay_items
            ));
        }
        if orphan_worktrees.total_prunable() > 0 {
            recommendations.push(format!(
                "prune {} orphan worktree record(s) (`whizzler depot trim --unused-for 7d` / `git worktree prune`)",
                orphan_worktrees.total_prunable()
            ));
        }
        if let Some(avail) = disk.volume_available_bytes
            && avail < 2 * (1 << 30)
        {
            recommendations.push(
                "low free disk space (< 2 GiB): preview reclaimable space with `whizzler depot trim --shrink-to 10G --dry-run`"
                    .to_string(),
            );
        }
        Ok(Survey::Found(DoctorReport {
            root: real,
            footprint,
            clones_supported,
            tally,
            audit,
            disk,
            orphan_worktrees,
            recommendations,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;
    use crate::testkit::{scratch_depot, scratch_dir};

    #[test]
    fn doctor_reports_footprint_audit_disk_and_orphan_worktrees() {
        let (_root, depot) = scratch_depot("upkeep-doctor");
        let _ = depot.put_bytes(b"doctor payload bytes").unwrap();

        // Plant one orphan wholelib note pointing at a non-existent worktree and one live note.
        let live_wt = scratch_dir("doctor-live-wt");
        let missing_wt = live_wt.join("removed-worktree");
        let notes_dir = depot.ready_dir(&[AREA_WZ, AREA_WHOLELIBS]).unwrap();
        let orphan_key = hash_of_bytes(b"orphan-wt");
        let live_key = hash_of_bytes(b"live-wt");
        std::fs::write(
            notes_dir.join(orphan_key.as_str()),
            format!("{WHOLELIB_HEADER}\n{}\n", missing_wt.display()),
        )
        .unwrap();
        std::fs::write(
            notes_dir.join(live_key.as_str()),
            format!("{WHOLELIB_HEADER}\n{}\n", live_wt.display()),
        )
        .unwrap();

        // Plant a fake Git repo with one orphan linked worktree and one locked orphan worktree.
        let git_repo = scratch_dir("doctor-git-wt");
        let wt_admin = git_repo.join(".git/worktrees/stale-wt");
        let locked_admin = git_repo.join(".git/worktrees/locked-wt");
        std::fs::create_dir_all(&wt_admin).unwrap();
        std::fs::create_dir_all(&locked_admin).unwrap();
        std::fs::write(wt_admin.join("gitdir"), format!("{}/.git\n", missing_wt.display())).unwrap();
        std::fs::write(locked_admin.join("gitdir"), format!("{}/.git\n", missing_wt.display())).unwrap();
        std::fs::write(locked_admin.join("locked"), "keep\n").unwrap();

        let Survey::Found(report) = depot.doctor(&git_repo, Duration::from_secs(5)).unwrap() else {
            panic!("expected ready depot");
        };
        assert!(report.healthy());
        assert!(report.footprint.files >= 1);
        #[cfg(any(unix, windows))]
        {
            let total = report.disk.volume_total_bytes.expect("volume_total_bytes must be reported");
            let avail = report.disk.volume_available_bytes.expect("volume_available_bytes must be reported");
            assert!(total > 0, "expected positive volume total bytes");
            assert!(avail <= total, "available bytes ({avail}) must not exceed total ({total})");
        }
        assert_eq!(report.orphan_worktrees.depot_note_paths.len(), 1);
        assert_eq!(report.orphan_worktrees.git_admin_dirs, vec![wt_admin]);
        assert_eq!(report.orphan_worktrees.total_prunable(), 2);
        assert!(!report.recommendations.is_empty());

        // Dry-run prune leaves orphan note on disk; real prune removes it and keeps live note.
        let dry = depot.prune_orphan_worktrees(Some(&git_repo), true);
        assert_eq!(dry.depot_note_paths.len(), 1);
        assert!(notes_dir.join(orphan_key.as_str()).exists());

        let pruned = depot.prune_orphan_worktrees(Some(&git_repo), false);
        assert_eq!(pruned.depot_note_paths.len(), 1);
        assert!(!notes_dir.join(orphan_key.as_str()).exists());
        assert!(notes_dir.join(live_key.as_str()).exists());
    }

    #[test]
    fn doctor_and_upkeep_handle_pgo_area_cleanly_and_detect_corruption() {
        use crate::upkeep::{TrimPlan};
        use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoProfile};

        let (_root, depot) = scratch_depot("upkeep-doctor-pgo");
        let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
        prof.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "hot_loop".into(),
            cfg_hash: 7,
            entry_count: 500,
            block_counts: vec![(0, 500)],
            edge_counts: vec![],
        });
        let entry = depot.write_pgo("/ws/demo", "aarch64-apple-darwin", &prof).unwrap();

        // Healthy depot with PGO profiles passes doctor, tally, and audit with 0 corruptions.
        let Survey::Found(report) = depot.doctor(depot.root(), Duration::from_secs(5)).unwrap() else {
            panic!("expected ready depot");
        };
        assert!(report.healthy(), "unexpected audit problems: {:?}", report.audit.problems);
        assert!(report.tally.depot_bytes >= entry.bytes);
        assert!(report.audit.objects.checked >= 2, "expected index.json + .wzpgo audited");

        // Dry-run trim --all with 0 grace matches real trim accounting (both blob + index.json).
        let trim_plan_dry = TrimPlan {
            unused_for: None,
            shrink_to: None,
            everything: true,
            grace: Duration::ZERO,
            dry_run: true,
        };
        let Survey::Found(dry) = depot.trim(&trim_plan_dry).unwrap() else {
            panic!("expected trim report");
        };
        assert_eq!(dry.objects_removed, 1);
        assert!(entry.path.is_file());
        let Survey::Found(real) = depot
            .trim(&TrimPlan { dry_run: false, ..trim_plan_dry })
            .unwrap()
        else {
            panic!("expected real trim report");
        };
        assert_eq!(dry.objects_removed, real.objects_removed);
        assert_eq!(dry.bytes_freed, real.bytes_freed, "dry-run and real trim bytes_freed must match");
        assert!(!entry.path.exists());
        assert!(!depot.pgo_dir().join(crate::pgo::PGO_INDEX_LEAF).exists());

        // Re-write, corrupt the .wzpgo blob, and verify doctor flags it as unhealthy.
        let entry = depot.write_pgo("/ws/demo", "aarch64-apple-darwin", &prof).unwrap();
        let mut bytes = std::fs::read(&entry.path).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&entry.path, &bytes).unwrap();
        let Survey::Found(bad) = depot.doctor(depot.root(), Duration::from_secs(5)).unwrap() else {
            panic!("expected ready depot");
        };
        assert!(!bad.healthy());
        assert_eq!(bad.audit.objects.corrupt, 1);
    }
}
