//! Maintenance (§11.10, D3.14, D3.15): inventory, trim, audit and footprint.
//! Every entry point starts with `inspect_root` and never claims or creates a root.

mod audit;
mod cap;
mod doctor;
mod footprint;
mod sweep;
mod tally;
mod trim;

pub use cap::{
    auto_cap_bytes_for_volume, auto_trim_due, format_cap_policy, mark_auto_trim_ran, parse_cap_spec,
    resolve_depot_cap, serialize_cap_policy, CapOrigin, DepotCapPolicy, ResolvedCap, AUTO_CAP_FALLBACK_BYTES,
    AUTO_CAP_MAX_BYTES, AUTO_CAP_MIN_BYTES, AUTO_TRIM_COOLDOWN, ENV_STORE_MAX_SIZE,
};
pub use doctor::{DiskBudget, DoctorReport, OrphanWorktreeSummary};
pub use footprint::measure_footprint;
pub use sweep::{
    mark_sweep_ran, sweep_due, sweep_has_candidates, sweep_profile_dir, sweep_stamp_path, SweepPlan, SweepReport,
    ENV_TARGET_SWEEP, SWEEP_COOLDOWN, SWEEP_GRACE,
};

use std::fmt;
use std::path::PathBuf;

/// Files and bytes of one area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub files: u64,
    pub bytes: u64,
}

/// Inventory of one instance (`depot info`).
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub units: Count,
    pub bare: Count,
    pub squeezed: Count,
    pub fusion: Count,
    pub casts: Count,
    pub yields: Count,
    pub sickbay_items: u64,
    pub natives: Option<Box<Tally>>, // set for the main instance
    pub depot_bytes: u64,            // §12.22 figure: everything under the root, unique inodes, allocated size
    pub finished: bool,              // false = time budget ran out ("unknown")
}

/// What `depot trim` should do.
#[derive(Clone, Debug)]
pub struct TrimPlan {
    pub unused_for: Option<std::time::Duration>,
    pub shrink_to: Option<u64>,
    pub everything: bool,
    pub grace: std::time::Duration,
    /// When `true`, compute exact reclaimable counts/bytes without deleting anything on disk.
    pub dry_run: bool,
}

/// What `depot trim` did.
#[derive(Clone, Debug, Default)]
pub struct TrimReport {
    pub units_removed: u64,
    pub units_kept: u64,
    pub objects_removed: u64,
    pub bytes_freed: u64,
    pub logical_left: u64,
    pub notes_removed: u64,     // wholelib notes pruned (D3.14)
    pub orphan_worktrees_removed: u64,
    pub shortfall: Option<u64>, // --shrink-to could not be reached: bytes still over target
    /// Items the selectors (or an unreferenced-object sweep, or a short `--shrink-to`)
    /// would have removed but the grace period kept, across unit entries, casts,
    /// yields, objects (bare, squeezed, fusion), mono and the natives instance; each
    /// path is counted once.
    pub grace_spared: u64,
    pub dry_run: bool,
}

/// Maintenance on a root that may not be a depot (D3.15).
pub enum Survey<T> {
    NoDepot,
    Found(T),
} // NoDepot = root missing or empty; nothing was created

/// Whether audit moves damaged items aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditMode {
    Quarantine,
    ReportOnly,
}

/// Why audit flagged an item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditReason {
    BadShard,
    NotADirectory,
    BadName,
    NotRegular,
    ContentMismatch,
    OutputMissing(String),
    OutputDamaged(String),
    DiagnosticsBad,
    DepinfoBad,
    Unreadable(String),
    Undecodable,
    CastObjectBad(String),
    YieldFileBad(String),
    /// A ledger `roster` file that is not a regular, well-formed listing (D3.13).
    RosterMalformed,
}

/// What happened to a flagged item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditResult {
    Found,
    Quarantined(PathBuf),
    AlreadyGone,
    NotMoved(String),
}

/// One flagged item.
#[derive(Clone, Debug)]
pub struct AuditProblem {
    pub path: PathBuf,
    pub reason: AuditReason,
    pub result: AuditResult,
}

/// Checked and corrupt counts of one area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AreaCheck {
    pub checked: u64,
    pub corrupt: u64,
}

/// What `depot audit` found.
#[derive(Clone, Debug, Default)]
pub struct AuditReport {
    pub units: AreaCheck,
    pub casts: AreaCheck,
    pub yields: AreaCheck,
    pub objects: AreaCheck,
    pub cc_units: AreaCheck,
    pub cc_objects: AreaCheck,
    pub quarantined: u64,
    pub vanished: u64,
    pub not_moved: u64,
    pub problems: Vec<AuditProblem>,
}

/// `whizzler footprint` figures for one directory tree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    pub apparent: u64,
    pub on_disk: u64,
    pub shared: u64,
    pub files: u64,
}

impl fmt::Display for AuditReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditReason::BadShard => f.write_str("wrong shard"),
            AuditReason::NotADirectory => f.write_str("not a directory"),
            AuditReason::BadName => f.write_str("invalid name"),
            AuditReason::NotRegular => f.write_str("not a regular file"),
            AuditReason::ContentMismatch => f.write_str("content does not match its name"),
            AuditReason::OutputMissing(rel) => write!(f, "output {rel} is missing"),
            AuditReason::OutputDamaged(rel) => write!(f, "output {rel} is damaged"),
            AuditReason::DiagnosticsBad => f.write_str("diagnostics are missing or damaged"),
            AuditReason::DepinfoBad => f.write_str("dep-info is missing or damaged"),
            AuditReason::Unreadable(err) => write!(f, "cannot be read ({err})"),
            AuditReason::Undecodable => f.write_str("does not decode"),
            AuditReason::CastObjectBad(hex) => write!(f, "references a bad object {hex}"),
            AuditReason::YieldFileBad(rel) => write!(f, "snapshot file {rel} is damaged"),
            AuditReason::RosterMalformed => f.write_str("roster is malformed"),
        }
    }
}

impl fmt::Display for AuditResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditResult::Found => f.write_str("found"),
            AuditResult::Quarantined(_) => f.write_str("quarantined"),
            AuditResult::AlreadyGone => f.write_str("already gone"),
            AuditResult::NotMoved(why) => write!(f, "not moved ({why})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upkeep_reason_and_result_texts() {
        assert_eq!(AuditReason::OutputMissing("deps/a.rlib".into()).to_string(), "output deps/a.rlib is missing");
        assert_eq!(AuditReason::Unreadable("denied".into()).to_string(), "cannot be read (denied)");
        assert_eq!(AuditReason::RosterMalformed.to_string(), "roster is malformed");
        assert_eq!(AuditResult::NotMoved("busy".into()).to_string(), "not moved (busy)");
        assert_eq!(AuditResult::Quarantined(PathBuf::from("/x")).to_string(), "quarantined");
    }
}
