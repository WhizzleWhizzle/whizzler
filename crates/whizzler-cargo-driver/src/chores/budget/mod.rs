//! `whizzler budget`: rank compile-speed hotspots and enforce CI compile budgets.

pub mod ast;
mod cache;
pub mod graph;
pub mod lock;
pub mod report;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::chores::timeline::{self, report::CrateTime};
use crate::seams::{Ctx, RunCode};
use crate::surface::grammar::{TEXT_JSON, TEXT_JSON_HTML};
use crate::surface::parse::Matches;
use crate::surface::values::{ReportFormat, parse_count, parse_format};
use crate::voice::lines::{self, Said};

/// Default `--limit` for `whizzler budget`.
pub const BUDGET_TOP_COUNT: usize = 20;

/// Default lockfile path segments relative to workspace root.
pub const DEFAULT_LOCK_DIR: &str = ".whizzler";
pub const DEFAULT_LOCK_FILE: &str = "budget.lock";

/// One static or timing-enriched finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub kind: &'static str,
    pub krate: String,
    pub rel_path: String,
    pub item: String,
    pub detail: String,
}

impl Finding {
    /// Stable, line-number-free lockfile key (`<kind> <target>`).
    pub fn lock_key(&self) -> String {
        if self.rel_path.is_empty() && self.item.is_empty() {
            format!("{} {}", self.kind, self.krate)
        } else if self.item.is_empty() {
            format!("{} {}::{}", self.kind, self.krate, self.rel_path)
        } else {
            format!("{} {}::{}::{}", self.kind, self.krate, self.rel_path, self.item)
        }
    }
}

/// Per-crate budget metrics, optionally enriched with `--timeline <LOG>`.
#[derive(Clone, Debug)]
pub struct CrateBudget {
    pub name: String,
    pub rel_dir: String,
    pub rs_files: usize,
    pub loc: usize,
    pub pub_items: usize,
    pub direct_rdeps: usize,
    pub transitive_rdeps: usize,
    pub pub_fanout: usize,
    pub rmeta_leaks: usize,
    pub alloc_in_loop: usize,
    pub unfinished: usize,
    pub proc_macro: bool,
    pub timing: Option<CrateTime>,
    pub on_critical_path: bool,
    pub score: u64,
}

/// Full analysis result for a workspace.
#[derive(Clone, Debug)]
pub struct BudgetReport {
    pub root: PathBuf,
    pub crates: Vec<CrateBudget>,
    pub crates_total: usize,
    pub findings: Vec<Finding>,
    pub timeline_loaded: bool,
}

fn resolve_base_dir(ctx: &Ctx, m: &Matches) -> PathBuf {
    match m.value("--dir") {
        Some(dir) => {
            let p = PathBuf::from(dir);
            if p.is_absolute() { p } else { ctx.cwd.join(p) }
        }
        None => ctx.cwd.clone(),
    }
}

fn resolve_optional_path(ctx: &Ctx, raw: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    raw.map(|v| {
        let p = PathBuf::from(v);
        if p.is_absolute() { p } else { ctx.cwd.join(p) }
    })
}

/// Builds a full [`BudgetReport`] for `dir`, optionally joining a `--timeline` log.
pub fn analyze_workspace(
    dir: &Path,
    toolchain: Option<&str>,
    timeline_path: Option<&Path>,
    limit: usize,
) -> Result<BudgetReport, String> {
    analyze_workspace_with_cache(dir, toolchain, timeline_path, limit, None)
}

/// Builds a [`BudgetReport`], reusing a stat-stamped per-file AST cache under `cache_home`.
pub fn analyze_workspace_with_cache(
    dir: &Path,
    toolchain: Option<&str>,
    timeline_path: Option<&Path>,
    limit: usize,
    cache_home: Option<&Path>,
) -> Result<BudgetReport, String> {
    let ws = graph::discover_workspace(dir, toolchain)?;
    let (timing_map, critical_set, timeline_loaded) = match timeline_path {
        Some(path) => {
            let clock = timeline::load_report(path)
                .map_err(|e| format!("could not read timeline `{}`: {e}", path.display()))?;
            let crit: BTreeSet<String> = clock.critical_path.into_iter().collect();
            let mut by_crate = BTreeMap::new();
            for c in clock.crates {
                by_crate.insert(c.krate.clone(), c);
            }
            (by_crate, crit, true)
        }
        None => (BTreeMap::new(), BTreeSet::new(), false),
    };

    let scanned = ast::scan_workspace_crates_cached(&ws.crates, &ws.root, cache_home);
    let mut findings = Vec::new();
    let mut crates = Vec::with_capacity(ws.crates.len());

    for (cinfo, scan) in ws.crates.iter().zip(scanned) {
        let rdeps = cinfo.transitive_rdeps;
        let pub_fanout = scan.pub_items.saturating_mul(rdeps);

        if scan.rs_files >= ast::MONOLITH_FILES_THRESHOLD || scan.loc >= ast::MONOLITH_LOC_THRESHOLD {
            findings.push(Finding {
                kind: "monolith",
                krate: cinfo.name.clone(),
                rel_path: String::new(),
                item: String::new(),
                detail: format!("{} .rs files, {} LOC", scan.rs_files, scan.loc),
            });
        }
        if pub_fanout >= ast::PUB_FANOUT_THRESHOLD {
            findings.push(Finding {
                kind: "pub_fanout",
                krate: cinfo.name.clone(),
                rel_path: String::new(),
                item: String::new(),
                detail: format!("{} pub items x {} rdeps = {pub_fanout}", scan.pub_items, rdeps),
            });
        }

        let mut rmeta_leaks = 0usize;
        let mut alloc_in_loop = 0usize;
        let mut unfinished = 0usize;
        for f in scan.findings {
            match f.kind {
                "rmeta_leak" => {
                    if rdeps >= 1 {
                        rmeta_leaks += 1;
                        findings.push(f);
                    }
                }
                "alloc_in_loop" => {
                    alloc_in_loop += 1;
                    findings.push(f);
                }
                "unfinished" => {
                    unfinished += 1;
                    findings.push(f);
                }
                _ => findings.push(f),
            }
        }

        let norm_name = cinfo.name.replace('-', "_");
        let timing = timing_map
            .get(&cinfo.name)
            .or_else(|| timing_map.get(&norm_name))
            .cloned();
        let on_critical_path =
            critical_set.contains(&cinfo.name) || critical_set.contains(&norm_name);

        let static_score = (pub_fanout as u64)
            .saturating_add((rmeta_leaks as u64).saturating_mul(25))
            .saturating_add((scan.rs_files as u64).saturating_mul(2))
            .saturating_add((scan.loc as u64) / 250);
        let score = match &timing {
            Some(t) => {
                let weight = (rdeps as u64).saturating_add(1).saturating_mul(if on_critical_path { 2 } else { 1 });
                t.ms.saturating_mul(weight).saturating_add(static_score)
            }
            None => static_score,
        };

        crates.push(CrateBudget {
            name: cinfo.name.clone(),
            rel_dir: cinfo.rel_dir.clone(),
            rs_files: scan.rs_files,
            loc: scan.loc,
            pub_items: scan.pub_items,
            direct_rdeps: cinfo.direct_rdeps,
            transitive_rdeps: rdeps,
            pub_fanout,
            rmeta_leaks,
            alloc_in_loop,
            unfinished,
            proc_macro: cinfo.proc_macro,
            timing,
            on_critical_path,
            score,
        });
    }

    crates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.name.cmp(&b.name)));
    let crates_total = crates.len();
    if limit > 0 {
        crates.truncate(limit);
    }
    findings.sort_by_key(|a| a.lock_key());
    findings.dedup_by(|a, b| a.lock_key() == b.lock_key());

    Ok(BudgetReport { root: ws.root, crates, crates_total, findings, timeline_loaded })
}

pub fn run_report(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = m
        .text("--format")
        .and_then(|f| parse_format(f, TEXT_JSON_HTML))
        .unwrap_or(ReportFormat::Text);
    let limit = m.text("--limit").and_then(parse_count).map_or(BUDGET_TOP_COUNT, |n| n as usize);
    let dir = resolve_base_dir(ctx, m);
    let timeline_path = resolve_optional_path(ctx, m.value("--timeline"));
    let output = resolve_optional_path(ctx, m.value("--output"));

    let rep = match analyze_workspace_with_cache(
        &dir,
        ctx.toolchain_arg.as_deref(),
        timeline_path.as_deref(),
        limit,
        Some(&ctx.home),
    ) {
        Ok(rep) => rep,
        Err(why) => {
            return ctx.voice.failure(&Said {
                text: format!("budget analysis failed: {why}"),
                hint: Some("pass `--dir <DIR>` pointing at a Cargo workspace or package".into()),
            });
        }
    };

    let rendered = match format {
        ReportFormat::Text => report::render_text(&rep),
        ReportFormat::Json => {
            format!("{}\n", serde_json::to_string_pretty(&report::render_json(&rep)).unwrap_or_default())
        }
        ReportFormat::Html => report::render_html(&rep),
    };
    match output {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, rendered) {
                return ctx.voice.failure(&lines::report_write_failed(&path, &e.to_string()));
            }
        }
        None => crate::voice::put_out(&rendered),
    }
    RunCode::OK
}

pub fn run_lock(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = m
        .text("--format")
        .and_then(|f| parse_format(f, TEXT_JSON))
        .unwrap_or(ReportFormat::Text);
    let dir = resolve_base_dir(ctx, m);
    let timeline_path = resolve_optional_path(ctx, m.value("--timeline"));
    let check_only = m.has("--check");

    let rep = match analyze_workspace_with_cache(
        &dir,
        ctx.toolchain_arg.as_deref(),
        timeline_path.as_deref(),
        0,
        Some(&ctx.home),
    ) {
        Ok(rep) => rep,
        Err(why) => {
            return ctx.voice.failure(&Said {
                text: format!("budget lock failed: {why}"),
                hint: Some("pass `--dir <DIR>` pointing at a Cargo workspace or package".into()),
            });
        }
    };

    let lock_path = match m.value("--file") {
        Some(file) => {
            let p = PathBuf::from(file);
            if p.is_absolute() { p } else { ctx.cwd.join(p) }
        }
        None => rep.root.join(DEFAULT_LOCK_DIR).join(DEFAULT_LOCK_FILE),
    };

    if check_only {
        lock::run_check(ctx, &lock_path, &rep, format)
    } else {
        lock::run_update(ctx, &lock_path, &rep, format)
    }
}
