//! The after-build lines (§2.6 "Session summary"): the restore count, marker-forced LLVM
//! units, the daemon and cross-filesystem notes, and replayed linker output.

use std::path::PathBuf;

use crate::session::JournalRecord;
use crate::voice::lines;
use crate::voice::Voice;

/// What one build's session log adds up to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildDigest {
    pub hits: u64,
    pub units: u64,
    pub restored_bytes: u64,
    pub marked: Vec<(String, String)>,
    pub no_daemon: Option<String>,
    pub exdev: Option<PathBuf>,
    pub echoes: Vec<String>,
}

pub fn digest_records(records: &[JournalRecord]) -> BuildDigest {
    let mut digest = BuildDigest::default();
    for record in records {
        match record {
            JournalRecord::Hit { bytes, .. } => {
                digest.hits += 1;
                digest.units += 1;
                digest.restored_bytes += bytes;
            }
            JournalRecord::Miss { .. } => digest.units += 1,
            JournalRecord::Llvm { krate, reason } => {
                if !digest.marked.iter().any(|(k, _)| k == krate) {
                    digest.marked.push((krate.clone(), reason.clone()));
                }
            }
            JournalRecord::NoDaemon { reason } => {
                digest.no_daemon.get_or_insert_with(|| reason.clone());
            }
            JournalRecord::Exdev { dir } => {
                digest.exdev.get_or_insert_with(|| dir.clone());
            }
            JournalRecord::Echo { line } => digest.echoes.push(line.clone()),
            _ => {}
        }
    }
    digest
}

/// Prints the digest; crates already warned about in this build are not repeated.
pub fn speak_digest(voice: &Voice, digest: &BuildDigest, quiet: bool, already_warned: &[String]) {
    for line in &digest.echoes {
        eprintln!("{line}");
    }
    for (krate, reason) in &digest.marked {
        if !already_warned.contains(krate) && voice.once(&format!("marked:{krate}")) {
            voice.say_warn(&lines::fallback_marked(krate, reason));
        }
    }
    if let Some(reason) = &digest.no_daemon
        && voice.once("nodaemon")
    {
        voice.say_note(&lines::daemon_unavailable(reason));
    }
    if let Some(dir) = &digest.exdev
        && voice.once("exdev")
    {
        voice.say_note(&lines::depot_other_filesystem(dir));
    }
    if !quiet && digest.hits > 0 {
        voice.status_pair(lines::status_restored(digest.hits, digest.units, &whizzler_depot::iec_size(digest.restored_bytes)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_counts_hits_of_depot_units_and_dedups_notes() {
        let records = vec![
            JournalRecord::Hit { krate: "a".into(), bytes: 100, ms: 1, method: "clone".into() },
            JournalRecord::Miss { krate: "b".into(), bytes: 5, ms: 9, stored: true },
            JournalRecord::Hit { krate: "c".into(), bytes: 20, ms: 1, method: "copy".into() },
            JournalRecord::Llvm { krate: "d".into(), reason: "panicked".into() },
            JournalRecord::Llvm { krate: "d".into(), reason: "panicked".into() },
            JournalRecord::NoDaemon { reason: "x".into() },
            JournalRecord::NoDaemon { reason: "y".into() },
            JournalRecord::Repair,
        ];
        let digest = digest_records(&records);
        assert_eq!((digest.hits, digest.units, digest.restored_bytes), (2, 3, 120));
        assert_eq!(digest.marked, vec![("d".to_string(), "panicked".to_string())]);
        assert_eq!(digest.no_daemon.as_deref(), Some("x"));
        let (verb, rest) = lines::status_restored(digest.hits, digest.units, "120 B");
        assert_eq!(verb, "Restored");
        assert_eq!(rest, "2 of 3 units from the whizzler depot (120 B)");
    }
}
