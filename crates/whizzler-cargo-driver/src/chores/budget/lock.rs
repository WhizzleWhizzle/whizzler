//! Sorted, Git-merge-friendly budget lockfile enforcement (`whizzler budget lock`).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::seams::{Ctx, RunCode};
use crate::surface::values::ReportFormat;
use crate::voice::lines::Said;

use super::BudgetReport;

const LOCK_HEADER: &str = "# whizzler budget lockfile (sorted, 1 entry per line, zero line numbers)\n";

/// Parses a lockfile into its set of allowed finding keys.
pub fn parse_lockfile(text: &str) -> BTreeSet<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// Formats a sorted lockfile from `keys`.
pub fn format_lockfile(keys: &BTreeSet<String>) -> String {
    let mut out = String::from(LOCK_HEADER);
    for k in keys {
        out.push_str(k);
        out.push('\n');
    }
    out
}

/// Updates or creates the lockfile (automatically removing resolved findings).
pub fn run_update(ctx: &Ctx, lock_path: &Path, rep: &BudgetReport, format: ReportFormat) -> RunCode {
    let prev = fs::read_to_string(lock_path)
        .ok()
        .map(|s| parse_lockfile(&s))
        .unwrap_or_default();
    let current: BTreeSet<String> = rep.findings.iter().map(|f| f.lock_key()).collect();
    let added: Vec<String> = current.difference(&prev).cloned().collect();
    let removed: Vec<String> = prev.difference(&current).cloned().collect();

    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = fs::create_dir_all(parent)
    {
        return ctx.voice.failure(&Said {
            text: format!("could not create `{}`: {e}", parent.display()),
            hint: None,
        });
    }
    if let Err(e) = fs::write(lock_path, format_lockfile(&current)) {
        return ctx.voice.failure(&Said {
            text: format!("could not write `{}`: {e}", lock_path.display()),
            hint: None,
        });
    }

    match format {
        ReportFormat::Json => {
            let v = serde_json::json!({
                "mode": "update",
                "ok": true,
                "lockfile": lock_path.display().to_string(),
                "entries": current.len(),
                "added": added,
                "removed": removed,
            });
            crate::voice::put_out(&format!("{}\n", serde_json::to_string_pretty(&v).unwrap_or_default()));
        }
        ReportFormat::Text | ReportFormat::Html => {
            crate::voice::put_line(&format!(
                "budget lock updated: {} ({} entries, +{} added, -{} tightened)",
                lock_path.display(),
                current.len(),
                added.len(),
                removed.len()
            ));
        }
    }
    RunCode::OK
}

/// Checks current findings against an existing lockfile; fails on any new entry.
pub fn run_check(ctx: &Ctx, lock_path: &Path, rep: &BudgetReport, format: ReportFormat) -> RunCode {
    let raw = match fs::read_to_string(lock_path) {
        Ok(s) => s,
        Err(e) => {
            return ctx.voice.failure(&Said {
                text: format!("could not read budget lockfile `{}`: {e}", lock_path.display()),
                hint: Some("run `whizzler budget lock` to create it".into()),
            });
        }
    };
    let allowed = parse_lockfile(&raw);
    let current: BTreeSet<String> = rep.findings.iter().map(|f| f.lock_key()).collect();
    let regressions: Vec<String> = current.difference(&allowed).cloned().collect();
    let tightenable: Vec<String> = allowed.difference(&current).cloned().collect();
    let ok = regressions.is_empty();

    match format {
        ReportFormat::Json => {
            let v = serde_json::json!({
                "mode": "check",
                "ok": ok,
                "lockfile": lock_path.display().to_string(),
                "entries": current.len(),
                "regressions": regressions,
                "tightenable": tightenable,
            });
            crate::voice::put_out(&format!("{}\n", serde_json::to_string_pretty(&v).unwrap_or_default()));
        }
        ReportFormat::Text | ReportFormat::Html => {
            if ok {
                let note = if tightenable.is_empty() {
                    String::new()
                } else {
                    format!(", {} resolved (run `whizzler budget lock` to tighten)", tightenable.len())
                };
                crate::voice::put_line(&format!(
                    "budget lock ok: {} ({} active entries{note})",
                    lock_path.display(),
                    current.len()
                ));
            } else {
                let mut detail = format!(
                    "{} new budget finding(s) not in `{}`:",
                    regressions.len(),
                    lock_path.display()
                );
                for key in &regressions {
                    detail.push_str(&format!("\n  + {key}"));
                }
                return ctx.voice.failure(&Said {
                    text: detail,
                    hint: Some("fix the new hotspot(s) or run `whizzler budget lock` to accept them".into()),
                });
            }
        }
    }

    if ok { RunCode::OK } else { RunCode::FAILED }
}
