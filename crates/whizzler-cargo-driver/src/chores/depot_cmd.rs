//! `whizzler depot info|where|trim|audit|share|pin|unpin` (Appendix A, D6.2, D3.15).
//!
//! Every subcommand resolves the root with `locate_root` and never creates it.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use whizzler_depot::{
    AuditMode, CapOrigin, Count, Depot, DepotCapPolicy, DepotError, PinBook, PinFault, RootChoice, RootOrigin,
    RootState, Survey, SweepPlan, Tally, TrimPlan, format_cap_policy, iec_size, inspect_root, load_pins_strict,
    locate_root, locate_root_with, mark_sweep_ran, parse_cap_spec, pin_book_path, resolve_depot_cap, save_pins,
    serialize_cap_policy, sweep_profile_dir, SWEEP_GRACE,
};

use super::{print_json, pin_project_home, text_or_json};
use crate::envplan::names;
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::{ReportFormat, age_from_text, size_from_text};
use crate::voice::lines;

/// `depot info` stops walking after this long and reports the size as unknown.
pub const TALLY_BUDGET: Duration = Duration::from_secs(5);
/// Anything younger than this survives every trim, `--all` included (§11.10.2).
pub const TRIM_GRACE: Duration = Duration::from_secs(3600);
/// `depot audit` prints at most this many problem lines.
pub const AUDIT_LINE_LIMIT: usize = 50;
/// The home-level scratch area trimmed by age and by `--all` (never for `--shrink-to`).
pub const HOME_CACHE_DIR: &str = "cache";

pub fn origin_label(origin: &RootOrigin) -> String {
    match origin {
        RootOrigin::Env => names::STORE.to_string(),
        RootOrigin::ProjectPin { project } => format!("project pin for {}", project.display()),
        RootOrigin::GlobalPin => "global pin".to_string(),
        RootOrigin::Default => "default".to_string(),
    }
}

fn origin_word(origin: &RootOrigin) -> &'static str {
    match origin {
        RootOrigin::Env => "env",
        RootOrigin::ProjectPin { .. } => "project-pin",
        RootOrigin::GlobalPin => "global-pin",
        RootOrigin::Default => "default",
    }
}

/// The D3.15 answer for a root that is not a depot: error + hint, exit 1.
fn refuse_foreign(ctx: &Ctx, root: &Path, why: &str) -> RunCode {
    ctx.voice.failure(&lines::not_a_depot(root, why))
}

fn depot_error(ctx: &Ctx, what: &str, err: DepotError) -> RunCode {
    match err {
        DepotError::NotADepot { root, why } => refuse_foreign(ctx, &root, &why),
        other => ctx.voice.failure(&lines::depot_failed(what, &other.to_string())),
    }
}

// ---- info ----------------------------------------------------------------------

pub fn depot_info(ctx: &Ctx, m: &Matches) -> RunCode {
    let choice = locate_root(&ctx.cwd);
    let format = text_or_json(m);
    let state = inspect_root(&choice.path);
    let tally = match &state {
        RootState::Foreign { why } => return refuse_foreign(ctx, &choice.path, why),
        RootState::Missing | RootState::Empty => None,
        RootState::Ready => {
            let depot = Depot::at(&choice.path);
            match depot.tally(TALLY_BUDGET) {
                Ok(Survey::Found(tally)) => Some((tally, depot.clones_supported(&ctx.cwd))),
                Ok(Survey::NoDepot) => None,
                Err(e) => return depot_error(ctx, "info", e),
            }
        }
    };
    match format {
        ReportFormat::Json => print_json(&info_json(&choice, &state, tally.as_ref())),
        _ => crate::voice::put_out(&info_text(&choice, tally.as_ref())),
    }
    RunCode::OK
}

fn natives_figures(tally: &Tally) -> Count {
    tally.natives.as_deref().map_or_else(Count::default, |n| Count {
        files: n.units.files,
        bytes: n.units.bytes + n.bare.bytes + n.squeezed.bytes,
    })
}

fn clones_word(clones: Option<bool>) -> &'static str {
    match clones {
        Some(true) => "supported",
        Some(false) => "not supported",
        None => "unknown",
    }
}

pub fn info_text(choice: &RootChoice, tally: Option<&(Tally, Option<bool>)>) -> String {
    let row = |label: &str, value: String| format!("{label:<10} {value}\n");
    let origin = origin_label(&choice.origin);
    let Some((t, clones)) = tally else {
        return row("root", format!("{} ({origin}; created by the first build)", choice.path.display()));
    };
    let mut out = row("root", format!("{} ({origin})", choice.path.display()));
    out += &row(
        "size",
        if t.finished { iec_size(t.depot_bytes) } else { "unknown (walk took longer than 5 s)".to_string() },
    );
    out += &row("units", format!("{} entries, {}", t.units.files, iec_size(t.units.bytes)));
    out += &row(
        "objects",
        format!(
            "{} bare ({}), {} squeezed ({})",
            t.bare.files,
            iec_size(t.bare.bytes),
            t.squeezed.files,
            iec_size(t.squeezed.bytes)
        ),
    );
    out += &row("fusion", format!("{} plugin files ({})", t.fusion.files, iec_size(t.fusion.bytes)));
    out += &row("casts", format!("{} whole-tree records ({})", t.casts.files, iec_size(t.casts.bytes)));
    out += &row("yields", format!("{} build-script entries ({})", t.yields.files, iec_size(t.yields.bytes)));
    let natives = natives_figures(t);
    out += &row("c/c++", format!("{} entries, {}", natives.files, iec_size(natives.bytes)));
    out += &row("sickbay", format!("{} item(s)", t.sickbay_items));
    out += &row("clones", clones_word(*clones).to_string());
    out
}

fn count_json(c: Count) -> serde_json::Value {
    serde_json::json!({ "files": c.files, "bytes": c.bytes })
}

pub fn info_json(choice: &RootChoice, state: &RootState, tally: Option<&(Tally, Option<bool>)>) -> serde_json::Value {
    let state_word = match state {
        RootState::Ready => "ready",
        RootState::Missing => "missing",
        RootState::Empty => "empty",
        RootState::Foreign { .. } => "foreign",
    };
    let mut out = serde_json::json!({
        "root": choice.path.to_string_lossy(),
        "origin": origin_word(&choice.origin),
        "state": state_word,
    });
    if let RootOrigin::ProjectPin { project } = &choice.origin {
        out["project"] = serde_json::Value::from(project.to_string_lossy().into_owned());
    }
    if let Some((t, clones)) = tally {
        out["size_bytes"] = serde_json::Value::from(t.depot_bytes);
        out["complete"] = serde_json::Value::from(t.finished);
        out["units"] = count_json(t.units);
        out["bare"] = count_json(t.bare);
        out["squeezed"] = count_json(t.squeezed);
        out["fusion"] = count_json(t.fusion);
        out["casts"] = count_json(t.casts);
        out["yields"] = count_json(t.yields);
        out["natives"] = count_json(natives_figures(t));
        out["sickbay_items"] = serde_json::Value::from(t.sickbay_items);
        out["clones"] = serde_json::Value::from(clones_word(*clones));
    } else {
        out["size_bytes"] = serde_json::Value::from(0);
        out["complete"] = serde_json::Value::from(true);
    }
    out
}

// ---- where ---------------------------------------------------------------------------

/// Resolves exactly as builds do: from the working directory (or `--dir`), never
/// from the workspace root, so `where`, `info`, `trim`, `audit` and `share` agree (D9.13).
pub fn depot_where(ctx: &Ctx, m: &Matches) -> RunCode {
    let dir = m.value("--dir").map_or_else(|| ctx.cwd.clone(), |d| whizzler_depot::absolutise_cli_path(d, &ctx.cwd));
    crate::voice::put_line(&locate_root(&dir).path.display().to_string());
    RunCode::OK
}

// ---- trim ------------------------------------------------------------------------------

pub fn depot_trim(ctx: &Ctx, m: &Matches) -> RunCode {
    // The parser validated every value and the selector combinations.
    let unused_for = m.text("--unused-for").and_then(age_from_text);
    let shrink_to = m.text("--shrink-to").and_then(size_from_text);
    let everything = m.has("--all");
    let dry_run = m.has("--dry-run");
    let plan = TrimPlan { unused_for, shrink_to, everything, grace: TRIM_GRACE, dry_run };
    let choice = locate_root(&ctx.cwd);
    let depot = Depot::at(&choice.path);
    let outcome = match depot.trim(&plan) {
        Ok(Survey::NoDepot) => None,
        Ok(Survey::Found(report)) => Some(report),
        Err(e) => return depot_error(ctx, "trim", e),
    };
    // `cache/` is trimmed by age and by --all, never for --shrink-to (D4.4).
    let cache_dir = ctx.home.join(HOME_CACHE_DIR);
    let cache = if unused_for.is_some() || everything {
        sweep_home_cache_mode(
            &cache_dir,
            if everything { None } else { unused_for },
            TRIM_GRACE,
            SystemTime::now(),
            dry_run,
        )
    } else {
        CacheSweep::default()
    };
    for link in &cache.symlinks {
        ctx.voice.say_warn(&lines::trim_skipped_symlink(link));
    }
    match &outcome {
        Some(report) => {
            // Appendix A shape: removed unit entries, objects and notes as "entries", the
            // bytes freed, and (D6.2 addition) what the grace kept, all from the depot's
            // report; the home `cache/` sweep is the binary's own area and adds its counts.
            let entries = report.units_removed + report.objects_removed + report.notes_removed + cache.removed.files;
            let bytes = report.bytes_freed + cache.removed.bytes;
            let kept = report.grace_spared + cache.grace_kept;
            let summary = lines::trim_summary(entries, &iec_size(bytes), &choice.path, kept);
            if dry_run {
                crate::voice::put_line(&format!("dry-run: would {}", summary.replacen("trimmed ", "trim ", 1)));
            } else {
                crate::voice::put_line(&summary);
            }
        }
        None => {
            crate::voice::put_line(&lines::no_depot(&choice.path));
            if cache.removed.files > 0 || cache.grace_kept > 0 {
                let summary = lines::trim_summary(
                    cache.removed.files,
                    &iec_size(cache.removed.bytes),
                    &cache_dir,
                    cache.grace_kept,
                );
                if dry_run {
                    crate::voice::put_line(&format!("dry-run: would {}", summary.replacen("trimmed ", "trim ", 1)));
                } else {
                    crate::voice::put_line(&summary);
                }
            }
        }
    }
    if let (Some(report), Some(target)) = (&outcome, shrink_to)
        && let Some(excess) = report.shortfall
    {
        ctx.voice.say_warn(&lines::trim_shortfall(&choice.path, &iec_size(excess), &iec_size(target)));
    }
    RunCode::OK
}

// ---- cap -------------------------------------------------------------------------------

fn cap_origin_word(origin: CapOrigin) -> &'static str {
    match origin {
        CapOrigin::Env => "env",
        CapOrigin::PinBook => "pinbook",
        CapOrigin::Default => "default",
    }
}

fn cap_origin_label(origin: CapOrigin) -> &'static str {
    match origin {
        CapOrigin::Env => names::STORE_MAX_SIZE,
        CapOrigin::PinBook => "depot-pins.json",
        CapOrigin::Default => "default (5% of volume, 5-50 GiB)",
    }
}

pub fn depot_cap(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = text_or_json(m);
    let choice = locate_root(&ctx.cwd);
    let env_val = std::env::var_os(names::STORE_MAX_SIZE);
    if let Some(raw_spec) = m.positionals.first() {
        let Some(spec_text) = raw_spec.to_str() else {
            return ctx.voice.usage(&lines::bad_value(
                &raw_spec.to_string_lossy(),
                "<SPEC>",
                "a size such as 20G, auto, or off",
            ));
        };
        let Some(policy) = parse_cap_spec(spec_text) else {
            return ctx.voice.usage(&lines::bad_value(
                spec_text,
                "<SPEC>",
                "a size such as 20G, auto, or off",
            ));
        };
        let saved = (|| -> Result<(), RunCode> {
            let mut book = load_book(ctx)?;
            book.max_size = match policy {
                DepotCapPolicy::Auto => None,
                other => Some(serialize_cap_policy(other)),
            };
            store_book(ctx, &book)
        })();
        if let Err(code) = saved {
            return code;
        }
    }
    let resolved = resolve_depot_cap(&choice.path, &ctx.home, env_val.as_deref());
    if let Some(raw_env) = env_val.as_deref().filter(|v| !v.is_empty()) {
        if resolved.origin == CapOrigin::Env {
            if m.positionals.first().is_some() {
                ctx.voice.say_note(&lines::Said {
                    text: format!(
                        "{} is set in the environment and overrides the saved depot cap",
                        names::STORE_MAX_SIZE
                    ),
                    hint: None,
                });
            }
        } else {
            ctx.voice.say_warn(&lines::Said {
                text: format!(
                    "ignoring invalid {} value `{}` (expected a size such as 20G, auto, or off)",
                    names::STORE_MAX_SIZE,
                    raw_env.to_string_lossy()
                ),
                hint: None,
            });
        }
    }
    match format {
        ReportFormat::Json => print_json(&serde_json::json!({
            "root": choice.path.to_string_lossy(),
            "policy": serialize_cap_policy(resolved.policy),
            "limit_bytes": resolved.limit_bytes,
            "origin": cap_origin_word(resolved.origin),
        })),
        _ => {
            let effective = match resolved.limit_bytes {
                Some(bytes) => iec_size(bytes),
                None => "unlimited".to_string(),
            };
            crate::voice::put_line(&format!(
                "depot cap: {} (effective {}, source: {})",
                format_cap_policy(resolved.policy),
                effective,
                cap_origin_label(resolved.origin),
            ));
        }
    }
    RunCode::OK
}

// ---- sweep -----------------------------------------------------------------------------

fn resolve_sweep_shelf(ctx: &Ctx, m: &Matches) -> PathBuf {
    let profile = m.text("--profile").unwrap_or("dev");
    let folder = crate::frontdesk::plan::profile_folder(profile);
    if let Some(dir_arg) = m.value("--dir") {
        let dir = whizzler_depot::absolutise_cli_path(dir_arg, &ctx.cwd);
        if dir.join("deps").is_dir() && m.text("--profile").is_none() {
            return dir;
        }
        if dir.join(".cargo-lock").is_file() || dir.join(folder).is_dir() {
            return dir.join(folder);
        }
        return dir.join("target").join(folder);
    }
    if let Some(target_dir) = std::env::var_os(names::CARGO_TARGET_DIR)
        .or_else(|| std::env::var_os(names::CARGO_BUILD_TARGET_DIR))
        .filter(|v| !v.is_empty())
    {
        let target = whizzler_depot::absolutise_cli_path(&target_dir, &ctx.cwd);
        return target.join(folder);
    }
    pin_project_home(ctx, m).join("target").join(folder)
}

pub fn depot_sweep(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = text_or_json(m);
    let grace = m.text("--unused-for").and_then(age_from_text).unwrap_or(SWEEP_GRACE);
    let dry_run = m.has("--dry-run");
    let shelf = resolve_sweep_shelf(ctx, m);
    let report = match sweep_profile_dir(&shelf, &SweepPlan { grace, dry_run }) {
        Ok(report) => report,
        Err(e) => return ctx.voice.failure(&lines::depot_failed("sweep", &e.to_string())),
    };
    if !dry_run && !report.skipped_busy {
        mark_sweep_ran(&ctx.home, &shelf);
    }
    match format {
        ReportFormat::Json => print_json(&serde_json::json!({
            "shelf": shelf.to_string_lossy(),
            "groups_removed": report.groups_removed,
            "files_removed": report.files_removed,
            "bytes_freed": report.bytes_freed,
            "grace_spared": report.grace_spared,
            "pinned_spared": report.pinned_spared,
            "skipped_busy": report.skipped_busy,
            "dry_run": report.dry_run,
        })),
        _ => {
            if report.skipped_busy {
                crate::voice::put_line(&format!("skipped sweep of {} (build lock active)", shelf.display()));
            } else {
                let verb = if dry_run { "dry-run: would sweep" } else { "swept" };
                let mut msg = format!(
                    "{verb} {} superseded group(s), {} file(s) ({}) from {}",
                    report.groups_removed,
                    report.files_removed,
                    iec_size(report.bytes_freed),
                    shelf.display(),
                );
                if report.grace_spared > 0 || report.pinned_spared > 0 {
                    msg.push_str(&format!(
                        " ({} spared by grace, {} pinned)",
                        report.grace_spared, report.pinned_spared
                    ));
                }
                crate::voice::put_line(&msg);
            }
        }
    }
    RunCode::OK
}

/// What the `cache/` sweep did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheSweep {
    pub removed: Count,
    /// Files old enough for the selector but younger than the grace period.
    pub grace_kept: u64,
    /// Symlinks met on the walk: never followed, never removed (§12.23).
    pub symlinks: Vec<PathBuf>,
}

/// Removes files under `cache` older than `unused_for` (`None` = everything), never
/// anything younger than `grace`; then removes directories left empty. A symlink,
/// the cache dir itself included, is never followed or removed; it is reported.
pub fn sweep_home_cache(cache: &Path, unused_for: Option<Duration>, grace: Duration, now: SystemTime) -> CacheSweep {
    sweep_home_cache_mode(cache, unused_for, grace, now, false)
}

pub fn sweep_home_cache_mode(
    cache: &Path,
    unused_for: Option<Duration>,
    grace: Duration,
    now: SystemTime,
    dry_run: bool,
) -> CacheSweep {
    let mut sweep = CacheSweep::default();
    match std::fs::symlink_metadata(cache) {
        Ok(meta) if meta.file_type().is_symlink() => sweep.symlinks.push(cache.to_path_buf()),
        Ok(meta) if meta.is_dir() => {
            sweep_dir(cache, unused_for, grace, now, dry_run, &mut sweep);
        }
        _ => {}
    }
    sweep
}

fn sweep_dir(
    dir: &Path,
    unused_for: Option<Duration>,
    grace: Duration,
    now: SystemTime,
    dry_run: bool,
    sweep: &mut CacheSweep,
) -> bool {
    // Re-check right before reading: the directory must still be a real directory.
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let mut emptied = true;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            emptied = false;
            continue;
        };
        if meta.file_type().is_symlink() {
            sweep.symlinks.push(path);
            emptied = false;
            continue;
        }
        if meta.is_dir() {
            if sweep_dir(&path, unused_for, grace, now, dry_run, sweep) {
                if !dry_run {
                    let _ = std::fs::remove_dir(&path);
                }
            } else {
                emptied = false;
            }
            continue;
        }
        let age = meta.modified().ok().and_then(|t| now.duration_since(t).ok()).unwrap_or_default();
        let selected = unused_for.is_none_or(|wanted| age >= wanted);
        if selected && age < grace {
            sweep.grace_kept += 1;
            emptied = false;
        } else if selected && (dry_run || std::fs::remove_file(&path).is_ok()) {
            sweep.removed.files += 1;
            sweep.removed.bytes += meta.len();
        } else {
            emptied = false;
        }
    }
    emptied
}

// ---- audit -------------------------------------------------------------------------------

pub fn depot_audit(ctx: &Ctx, m: &Matches) -> RunCode {
    let report_only = m.has("--report-only");
    let mode = if report_only { AuditMode::ReportOnly } else { AuditMode::Quarantine };
    let choice = locate_root(&ctx.cwd);
    let report = match Depot::at(&choice.path).audit(mode) {
        Ok(Survey::NoDepot) => {
            crate::voice::put_line(&lines::no_depot(&choice.path));
            return RunCode::OK;
        }
        Ok(Survey::Found(report)) => report,
        Err(e) => return depot_error(ctx, "audit", e),
    };
    for problem in report.problems.iter().take(AUDIT_LINE_LIMIT) {
        crate::voice::put_line(&lines::audit_problem(&problem.result.to_string(), &problem.path, &problem.reason.to_string()));
    }
    if report.problems.len() > AUDIT_LINE_LIMIT {
        crate::voice::put_line(&lines::audit_more_problems(report.problems.len() - AUDIT_LINE_LIMIT));
    }
    let areas = [
        ("unit entries", report.units),
        ("casts", report.casts),
        ("yields", report.yields),
        ("objects", report.objects),
        ("c/c++ entries", report.cc_units),
        ("c/c++ objects", report.cc_objects),
    ];
    let (mut checked, mut bad) = (0, 0);
    for (label, area) in areas {
        crate::voice::put_line(&lines::audit_area(label, area.checked, area.corrupt));
        checked += area.checked;
        bad += area.corrupt;
    }
    crate::voice::put_line(&lines::audit_moves(report.quarantined, report.vanished, report.not_moved));
    crate::voice::put_line(&lines::audit_result(checked, bad, report_only));
    RunCode::failed_if(bad > 0)
}

// ---- doctor ------------------------------------------------------------------------------

pub fn depot_doctor(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = text_or_json(m);
    let choice = locate_root(&ctx.cwd);
    let report = match Depot::at(&choice.path).doctor(&ctx.cwd, TALLY_BUDGET) {
        Ok(Survey::NoDepot) => {
            match format {
                ReportFormat::Json => print_json(&serde_json::json!({
                    "root": choice.path.to_string_lossy(),
                    "state": "missing",
                    "healthy": true,
                    "orphan_worktrees": 0,
                    "recommendations": [],
                })),
                _ => crate::voice::put_line(&lines::no_depot(&choice.path)),
            }
            return RunCode::OK;
        }
        Ok(Survey::Found(report)) => report,
        Err(e) => return depot_error(ctx, "doctor", e),
    };
    let healthy = report.healthy();
    match format {
        ReportFormat::Json => {
            let doc = serde_json::json!({
                "root": report.root.to_string_lossy(),
                "healthy": healthy,
                "clones": clones_word(report.clones_supported),
                "footprint": {
                    "on_disk_bytes": report.footprint.on_disk,
                    "apparent_bytes": report.footprint.apparent,
                    "shared_bytes": report.footprint.shared,
                    "files": report.footprint.files,
                },
                "disk": {
                    "volume_total_bytes": report.disk.volume_total_bytes,
                    "volume_available_bytes": report.disk.volume_available_bytes,
                    "depot_on_disk_bytes": report.disk.depot_on_disk_bytes,
                },
                "audit": {
                    "problems": report.audit.problems.len(),
                    "units_corrupt": report.audit.units.corrupt,
                    "casts_corrupt": report.audit.casts.corrupt,
                    "yields_corrupt": report.audit.yields.corrupt,
                    "objects_corrupt": report.audit.objects.corrupt,
                    "cc_units_corrupt": report.audit.cc_units.corrupt,
                    "cc_objects_corrupt": report.audit.cc_objects.corrupt,
                },
                "sickbay_items": report.tally.sickbay_items,
                "orphan_worktrees": {
                    "prunable": report.orphan_worktrees.total_prunable(),
                    "depot_notes": report.orphan_worktrees.depot_note_paths.len(),
                    "git_worktrees": report.orphan_worktrees.git_admin_dirs.len(),
                    "reclaimable_bytes": report.orphan_worktrees.reclaimable_bytes,
                },
                "recommendations": report.recommendations,
            });
            print_json(&doc);
        }
        _ => {
            let row = |label: &str, value: String| format!("{label:<14} {value}\n");
            let mut out = String::new();
            out += &row("root", report.root.display().to_string());
            out += &row(
                "health",
                if healthy {
                    "ok (0 corrupt items)".to_string()
                } else {
                    format!("{} corrupt item(s) found", report.audit.problems.len())
                },
            );
            out += &row(
                "footprint",
                format!(
                    "{} on disk ({} apparent, {} shared across {} files)",
                    iec_size(report.footprint.on_disk),
                    iec_size(report.footprint.apparent),
                    iec_size(report.footprint.shared),
                    report.footprint.files
                ),
            );
            out += &row("clones", clones_word(report.clones_supported).to_string());
            let disk_text = match (report.disk.volume_available_bytes, report.disk.volume_total_bytes) {
                (Some(avail), Some(total)) => format!("{} free of {}", iec_size(avail), iec_size(total)),
                _ => "unknown".to_string(),
            };
            out += &row("disk", disk_text);
            out += &row("sickbay", format!("{} item(s)", report.tally.sickbay_items));
            out += &row(
                "worktrees",
                format!(
                    "{} prunable orphan(s) ({} depot note(s), {} git worktree(s))",
                    report.orphan_worktrees.total_prunable(),
                    report.orphan_worktrees.depot_note_paths.len(),
                    report.orphan_worktrees.git_admin_dirs.len(),
                ),
            );
            if !report.recommendations.is_empty() {
                out.push_str("\nRecommendations:\n");
                for rec in &report.recommendations {
                    out.push_str(&format!("  - {rec}\n"));
                }
            }
            crate::voice::put_out(&out);
        }
    }
    RunCode::failed_if(!healthy)
}

// ---- explain -----------------------------------------------------------------------------

pub fn depot_explain(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = text_or_json(m);
    let reports: Vec<crate::keys::KeyDiffReport> = if let (Some(before), Some(after)) = (m.value("--before"), m.value("--after")) {
        let before_path = whizzler_depot::absolutise_cli_path(before, &ctx.cwd);
        let after_path = whizzler_depot::absolutise_cli_path(after, &ctx.cwd);
        let Ok(before_text) = std::fs::read_to_string(&before_path) else {
            return ctx.voice.failure(&lines::depot_failed("explain", &format!("cannot read {}", before_path.display())));
        };
        let Ok(after_text) = std::fs::read_to_string(&after_path) else {
            return ctx.voice.failure(&lines::depot_failed("explain", &format!("cannot read {}", after_path.display())));
        };
        let krate = after_path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit_once('-').map(|(k, _)| k))
            .unwrap_or("unit");
        let (Some(b), Some(a)) = (crate::keys::parse_keylog(krate, &before_text), crate::keys::parse_keylog(krate, &after_text)) else {
            return ctx.voice.failure(&lines::depot_failed("explain", "invalid .keylog file format"));
        };
        if b.key == a.key {
            Vec::new()
        } else {
            vec![crate::keys::diff_keylogs(&b, &a)]
        }
    } else {
        let base_dir = m
            .value("--dir")
            .map(|d| whizzler_depot::absolutise_cli_path(d, &ctx.cwd))
            .or_else(|| ctx.knobs.keylog_dir.clone())
            .unwrap_or_else(|| {
                let debug_logs = ctx.cwd.join("target/debug/.wz-keylogs");
                if debug_logs.is_dir() {
                    debug_logs
                } else {
                    ctx.cwd.join("target/release/.wz-keylogs")
                }
            });
        let prev = base_dir.join("previous");
        let curr = base_dir.join("current");
        if prev.is_dir() && curr.is_dir() {
            crate::keys::diff_keylog_dirs(&prev, &curr)
        } else {
            diff_same_dir_keylogs(&base_dir)
        }
    };

    match format {
        ReportFormat::Json => {
            let items: Vec<serde_json::Value> = reports
                .iter()
                .map(|r| {
                    serde_json::json!({
                        "crate": r.krate,
                        "reason": r.primary_reason.as_str(),
                        "categories": r.categories.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
                        "before_key": r.before_key,
                        "after_key": r.after_key,
                        "diffs": r.diffs.iter().map(|d| serde_json::json!({
                            "category": d.category.as_str(),
                            "field": d.label,
                            "before": d.before,
                            "after": d.after,
                        })).collect::<Vec<_>>(),
                    })
                })
                .collect();
            print_json(&serde_json::json!({ "misses": items }));
        }
        _ => {
            if reports.is_empty() {
                crate::voice::put_line("no keylog differences found (run a build with `--explain-misses` or `WHIZZLER_KEYLOG_DIR`)");
            } else {
                for r in &reports {
                    let cats: Vec<&str> = r.categories.iter().map(|c| c.as_str()).collect();
                    crate::voice::put_line(&format!(
                        "{}: {} ({} field diff(s))",
                        r.krate,
                        cats.join(", "),
                        r.diffs.len()
                    ));
                    for d in r.diffs.iter().take(5) {
                        crate::voice::put_line(&format!(
                            "  [{}] {}: {} -> {}",
                            d.category.as_str(),
                            d.label,
                            d.before.as_deref().unwrap_or("<none>"),
                            d.after.as_deref().unwrap_or("<none>"),
                        ));
                    }
                }
            }
        }
    }
    RunCode::OK
}

/// When a flat `WHIZZLER_KEYLOG_DIR` holds multiple `.keylog` files for the same crate
/// (different key hashes), diffs the two most recently modified logs per crate.
fn diff_same_dir_keylogs(dir: &Path) -> Vec<crate::keys::KeyDiffReport> {
    let mut by_crate: std::collections::BTreeMap<String, Vec<(SystemTime, crate::keys::KeylogFile)>> =
        std::collections::BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(stem) = name.strip_suffix(".keylog") else { continue };
        let Some((krate, _hex)) = stem.rsplit_once('-') else { continue };
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Some(parsed) = crate::keys::parse_keylog(krate, &text) else { continue };
        let mtime = entry.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        by_crate.entry(krate.to_string()).or_default().push((mtime, parsed));
    }
    let mut out = Vec::new();
    for (_krate, mut logs) in by_crate {
        if logs.len() < 2 {
            continue;
        }
        logs.sort_by_key(|(t, _)| *t);
        let after = &logs[logs.len() - 1].1;
        let before = &logs[logs.len() - 2].1;
        if before.key != after.key {
            out.push(crate::keys::diff_keylogs(before, after));
        }
    }
    out
}

// ---- share ----------------------------------------------------------------------------------

pub fn depot_share(ctx: &Ctx, m: &Matches) -> RunCode {
    let addr = m.text("--bind").unwrap_or(whizzler_depot::SHARE_DEFAULT_BIND).to_string();
    let choice = locate_root(&ctx.cwd);
    match Depot::at(&choice.path).bind_share(&addr, whizzler_depot::RELAY_SLOT_LIMIT) {
        Ok(Survey::NoDepot) => {
            crate::voice::put_line(&lines::no_depot(&choice.path));
            RunCode::OK
        }
        Ok(Survey::Found(server)) => {
            let err = server.serve_forever();
            ctx.voice.failure(&lines::share_stopped(&err.to_string()))
        }
        Err(DepotError::Io { op: "bind", source, .. }) => {
            ctx.voice.failure(&lines::share_bind_failed(&addr, &source.to_string()))
        }
        Err(e) => depot_error(ctx, "share", e),
    }
}

// ---- pin / unpin ------------------------------------------------------------------------------

/// Where a pin applies.
enum PinScope {
    Everywhere,
    Project(PathBuf),
}

fn pin_scope(ctx: &Ctx, m: &Matches) -> PinScope {
    if m.has("--global") { PinScope::Everywhere } else { PinScope::Project(pin_project_home(ctx, m)) }
}

fn scope_words(scope: &PinScope) -> String {
    match scope {
        PinScope::Everywhere => lines::PIN_SCOPE_ALL.to_string(),
        PinScope::Project(dir) => lines::pin_scope_project(dir),
    }
}

fn load_book(ctx: &Ctx) -> Result<PinBook, RunCode> {
    load_pins_strict(&ctx.home).map(Option::unwrap_or_default).map_err(|fault| {
        ctx.voice.failure(&lines::pin_book_unusable(fault.file(), &fault.to_string(), fault.fix()))
    })
}

fn store_book(ctx: &Ctx, book: &PinBook) -> Result<(), RunCode> {
    save_pins(&ctx.home, book).map_err(|fault| {
        let file = pin_book_path(&ctx.home);
        match fault {
            PinFault::Write { .. } | PinFault::HomeNotAbsolute { .. } | PinFault::HomeNotPrivate { .. } => {
                ctx.voice.failure(&lines::pin_cannot_save(&file, &fault.to_string(), fault.fix()))
            }
            _ => ctx.voice.failure(&lines::pin_saved_but_refused(&file, &fault.to_string(), fault.fix())),
        }
    })
}

fn utf8_of(ctx: &Ctx, path: &Path) -> Result<String, RunCode> {
    path.to_str().map(str::to_string).ok_or_else(|| ctx.voice.failure(&lines::pin_not_utf8(path)))
}

fn remind_env_override(ctx: &Ctx) {
    if std::env::var_os(names::STORE).is_some_and(|v| !v.is_empty()) {
        ctx.voice.say_note(&lines::pin_env_overrides());
    }
}

pub fn depot_pin(ctx: &Ctx, m: &Matches) -> RunCode {
    let Some(target) = m.positionals.first() else {
        return ctx.voice.usage(&lines::missing_argument("PATH", "depot pin"));
    };
    let target = whizzler_depot::absolutise_cli_path(target, &ctx.cwd);
    let scope = pin_scope(ctx, m);
    let run = || -> Result<(), RunCode> {
        let value = utf8_of(ctx, &target)?;
        let mut book = load_book(ctx)?;
        match &scope {
            PinScope::Everywhere => book.everywhere = Some(value),
            PinScope::Project(dir) => {
                book.by_project.insert(utf8_of(ctx, dir)?, value);
            }
        }
        store_book(ctx, &book)
    };
    if let Err(code) = run() {
        return code;
    }
    crate::voice::put_line(&lines::pin_set(&scope_words(&scope), &target));
    remind_env_override(ctx);
    RunCode::OK
}

pub fn depot_unpin(ctx: &Ctx, m: &Matches) -> RunCode {
    let scope = pin_scope(ctx, m);
    let run = || -> Result<(), RunCode> {
        let mut book = load_book(ctx)?;
        let changed = match &scope {
            PinScope::Everywhere => book.everywhere.take().is_some(),
            PinScope::Project(dir) => {
                let key = utf8_of(ctx, dir)?;
                book.by_project.remove(&key).is_some()
            }
        };
        if changed { store_book(ctx, &book) } else { Ok(()) }
    };
    if let Err(code) = run() {
        return code;
    }
    let probe = match &scope {
        PinScope::Everywhere => ctx.cwd.clone(),
        PinScope::Project(dir) => dir.clone(),
    };
    let effective = locate_root_with(&probe, &ctx.home, std::env::var_os(names::STORE).as_deref()).path;
    crate::voice::put_line(&lines::pin_unset(&scope_words(&scope), &effective));
    remind_env_override(ctx);
    RunCode::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depot_info_text_for_a_root_not_created_yet() {
        let choice = RootChoice { path: "/d".into(), origin: RootOrigin::GlobalPin, pin_fault: None };
        assert_eq!(info_text(&choice, None), "root       /d (global pin; created by the first build)\n");
        let json = info_json(&choice, &RootState::Missing, None);
        assert_eq!(json["origin"], "global-pin");
        assert_eq!(json["state"], "missing");
    }

    #[test]
    fn depot_info_text_rows() {
        let choice = RootChoice { path: "/d".into(), origin: RootOrigin::Env, pin_fault: None };
        let tally = Tally { finished: false, ..Tally::default() };
        let text = info_text(&choice, Some(&(tally, None)));
        let rows: Vec<_> = text.lines().collect();
        assert_eq!(rows[0], "root       /d (WHIZZLER_STORE)");
        assert_eq!(rows[1], "size       unknown (walk took longer than 5 s)");
        assert_eq!(rows[2], "units      0 entries, 0 B");
        assert_eq!(rows[9], "clones     unknown");
        assert_eq!(rows.len(), 10);
    }

    #[test]
    fn depot_cache_sweep_honours_age_and_grace() {
        let dir = crate::chores::burrow::scratch_den("sweep");
        crate::chores::burrow::plant_files(&dir, &[("probes/a.answer", b"12345"), ("b.memo", b"1")]);
        let now = SystemTime::now();
        // Fresh files survive even --all.
        let fresh = sweep_home_cache(&dir, None, TRIM_GRACE, now);
        assert_eq!((fresh.removed.files, fresh.grace_kept), (0, 2));
        // Two hours later, --all takes everything and removes the emptied directory.
        let later = now + Duration::from_secs(7200);
        let swept = sweep_home_cache(&dir, Some(Duration::from_secs(86_400)), TRIM_GRACE, later);
        assert_eq!((swept.removed.files, swept.grace_kept), (0, 0), "younger than --unused-for");
        let swept = sweep_home_cache(&dir, None, TRIM_GRACE, later);
        assert_eq!((swept.removed.files, swept.removed.bytes), (2, 6));
        assert!(!dir.join("probes").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn depot_cache_sweep_never_follows_symlinks() {
        let dir = crate::chores::burrow::scratch_den("sweep-link");
        crate::chores::burrow::plant_files(&dir, &[("victim/precious", b"keep me"), ("home/cache/sub/old", b"x")]);
        let (victim, home) = (dir.join("victim"), dir.join("home"));
        std::os::unix::fs::symlink(&victim, home.join("cache/sub/link")).unwrap();
        let later = SystemTime::now() + Duration::from_secs(7200);
        let sweep = sweep_home_cache(&home.join("cache"), None, TRIM_GRACE, later);
        assert_eq!(sweep.removed.files, 1);
        assert_eq!(sweep.symlinks, [home.join("cache/sub/link")]);
        assert!(victim.join("precious").exists());
        assert!(home.join("cache/sub/link").exists(), "the link itself is left alone");
        // The cache dir itself as a symlink: nothing is walked.
        std::fs::remove_dir_all(home.join("cache")).unwrap();
        std::os::unix::fs::symlink(&victim, home.join("cache")).unwrap();
        let sweep = sweep_home_cache(&home.join("cache"), None, TRIM_GRACE, later);
        assert_eq!(sweep.removed.files, 0);
        assert_eq!(sweep.symlinks, [home.join("cache")]);
        assert!(victim.join("precious").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
