//! Why a failed Cargo run is retried (§2.6 "Running Cargo, with retries"), bounded.

use crate::session::JournalRecord;

/// Cargo runs after the first one, at most.
pub const RETRY_LIMIT_COUNT: u32 = 4;

/// What the next attempt changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RetryCause {
    /// LLVM-only markers were written for these crates: the rerun compiles them with LLVM.
    Fallback(Vec<String>),
    /// An LLVM link needs whole libraries: `WHIZZLER_LAZY_LIBS=0`.
    Eager(String),
    /// A delta patch was abandoned: `WHIZZLER_DELTA=refresh`.
    Delta,
    /// A host-side unit failed in the plugin: host macros go to LLVM.
    HostMacro(String),
}

/// What earlier attempts already changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetryLedger {
    pub attempts: u32,
    pub eager: bool,
    pub macros_off: bool,
    pub delta_refreshed: bool,
    pub fallen_back: Vec<String>,
}

/// The crates whose plugin compile failed in this run, in order, without repeats.
pub fn failed_crates(records: &[JournalRecord]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for record in records {
        if let JournalRecord::Fail { krate, reason } = record
            && !out.iter().any(|(k, _)| k == krate)
        {
            out.push((krate.clone(), reason.clone()));
        }
    }
    out
}

/// Decides the next attempt after a failed Cargo run; `None` means report the failure.
/// Strict mode never retries a backend failure (the wrappers refused instead).
pub fn next_retry(records: &[JournalRecord], delta_dropped: bool, ledger: &RetryLedger, strict: bool) -> Option<RetryCause> {
    if ledger.attempts >= RETRY_LIMIT_COUNT {
        return None;
    }
    if !strict && !ledger.macros_off {
        let host = records.iter().find_map(|r| match r {
            JournalRecord::HostMacro { what, krate } if what == "fallback" => Some(krate.clone()),
            _ => None,
        });
        if let Some(krate) = host {
            return Some(RetryCause::HostMacro(krate));
        }
    }
    let failed = failed_crates(records);
    if !failed.is_empty() {
        if strict {
            return None;
        }
        let fresh: Vec<String> = failed.into_iter().map(|(k, _)| k).filter(|k| !ledger.fallen_back.contains(k)).collect();
        return (!fresh.is_empty()).then_some(RetryCause::Fallback(fresh));
    }
    if !ledger.eager {
        let eager = records.iter().find_map(|r| match r {
            JournalRecord::Eager { krate } => Some(krate.clone()),
            JournalRecord::Repair => Some("a deferred library".to_string()),
            _ => None,
        });
        if let Some(krate) = eager {
            return Some(RetryCause::Eager(krate));
        }
    }
    if delta_dropped && !ledger.delta_refreshed {
        return Some(RetryCause::Delta);
    }
    None
}

/// Records what an attempt changed.
pub fn note_retry(ledger: &mut RetryLedger, cause: &RetryCause) {
    ledger.attempts += 1;
    match cause {
        RetryCause::Fallback(crates) => ledger.fallen_back.extend(crates.iter().cloned()),
        RetryCause::Eager(_) => ledger.eager = true,
        RetryCause::Delta => ledger.delta_refreshed = true,
        RetryCause::HostMacro(_) => ledger.macros_off = true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fail(k: &str) -> JournalRecord {
        JournalRecord::Fail { krate: k.into(), reason: "panicked".into() }
    }

    #[test]
    fn each_cause_retries_once_and_the_loop_is_bounded() {
        let mut ledger = RetryLedger::default();
        let records = vec![fail("a"), fail("a"), fail("b")];
        let cause = next_retry(&records, false, &ledger, false).unwrap();
        assert_eq!(cause, RetryCause::Fallback(vec!["a".into(), "b".into()]));
        note_retry(&mut ledger, &cause);
        assert_eq!(next_retry(&records, false, &ledger, false), None, "the same crates are not retried twice");

        let eager = vec![JournalRecord::Eager { krate: "app".into() }];
        let cause = next_retry(&eager, false, &ledger, false).unwrap();
        assert_eq!(cause, RetryCause::Eager("app".into()));
        note_retry(&mut ledger, &cause);
        assert_eq!(next_retry(&[JournalRecord::Repair], false, &ledger, false), None);

        assert_eq!(next_retry(&[], true, &ledger, false), Some(RetryCause::Delta));
        note_retry(&mut ledger, &RetryCause::Delta);
        assert_eq!(next_retry(&[], true, &ledger, false), None);

        let host = vec![JournalRecord::HostMacro { what: "fallback".into(), krate: "m".into() }];
        assert_eq!(next_retry(&host, false, &ledger, false), Some(RetryCause::HostMacro("m".into())));
        note_retry(&mut ledger, &RetryCause::HostMacro("m".into()));
        assert_eq!(ledger.attempts, RETRY_LIMIT_COUNT);
        assert_eq!(next_retry(&[fail("z")], true, &ledger, false), None, "bounded");
    }

    #[test]
    fn strict_mode_never_retries_a_backend_failure() {
        let ledger = RetryLedger::default();
        assert_eq!(next_retry(&[fail("a")], false, &ledger, true), None);
        let host = vec![JournalRecord::HostMacro { what: "fallback".into(), krate: "m".into() }];
        assert_eq!(next_retry(&host, false, &ledger, true), None);
        assert_eq!(next_retry(&[JournalRecord::Repair], false, &ledger, true), Some(RetryCause::Eager("a deferred library".into())));
    }
}
