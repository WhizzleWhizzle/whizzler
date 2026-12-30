//! `whizzler timeline`: run a build with a timing log, or render a kept log.

pub mod html;
pub mod report;
pub mod tsv;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::envplan::names;
use crate::seams::{Ctx, RunCode};
use crate::surface::grammar::TEXT_JSON_HTML;
use crate::surface::parse::Matches;
use crate::surface::values::{ReportFormat, parse_count, parse_format};
use crate::voice::lines;

/// `--limit` default.
pub const TIMELINE_TOP_COUNT: usize = 20;

/// Loads a TSV timing log from `path` and builds an untruncated [`report::ClockReport`]
/// (all crates included) so `whizzler budget --timeline` can join real build timings.
pub fn load_report(path: &Path) -> std::io::Result<report::ClockReport> {
    let text = std::fs::read_to_string(path)?;
    let tape = tsv::read_tape(&text);
    Ok(report::build_report(&tape, 0))
}

pub fn run_timeline(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = m.text("--format").and_then(|f| parse_format(f, TEXT_JSON_HTML)).unwrap_or(ReportFormat::Text);
    let limit = m.text("--limit").and_then(parse_count).map_or(TIMELINE_TOP_COUNT, |n| n as usize);
    let output = m.value("--output").map(|o| ctx.cwd.join(o));

    let (log, build_code) = if let Some(kept) = m.value("--render") {
        (ctx.cwd.join(kept), RunCode::OK)
    } else {
        let keep = m.value("--keep-log").map(|k| ctx.cwd.join(k));
        // A kept log is the user's file; the scratch log is created new and private (0600).
        let (log, made) = match keep.clone() {
            Some(kept) => (kept.clone(), std::fs::write(&kept, b"")),
            None => {
                let scratch = scratch_log();
                let made = super::burrow::sealed_scratch_file(&scratch).map(drop);
                (scratch, made)
            }
        };
        if let Err(e) = made {
            return ctx.voice.failure(&lines::timeline_log_failed(&log, &e.to_string()));
        }
        let code = run_logged_build(ctx, &m.forwarded, &log);
        let code = match code {
            Ok(code) => code,
            Err(code) => return code,
        };
        (log, code)
    };

    let text = std::fs::read_to_string(&log);
    if m.value("--render").is_none() && m.value("--keep-log").is_none() {
        let _ = std::fs::remove_file(&log);
    }
    let text = match text {
        Ok(text) => text,
        Err(e) => return ctx.voice.failure(&lines::timeline_log_failed(&log, &e.to_string())),
    };
    let tape = tsv::read_tape(&text);
    if tape.marks.is_empty() && build_code != RunCode::OK {
        return build_code;
    }
    let report = report::build_report(&tape, limit);
    let rendered = match format {
        ReportFormat::Json => {
            format!("{}\n", serde_json::to_string_pretty(&report::render_json(&report)).unwrap_or_default())
        }
        ReportFormat::Html => html::timeline_html_page(&report),
        ReportFormat::Text => report::render_text(&report),
    };
    match output {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, rendered) {
                return ctx.voice.failure(&lines::report_write_failed(&path, &e.to_string()));
            }
        }
        None => crate::voice::put_out(&rendered),
    }
    build_code
}

fn scratch_log() -> PathBuf {
    let jitter = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.subsec_nanos());
    let mut path = std::env::temp_dir();
    path.push(format!("wz-timeline-{}-{jitter:08x}.tsv", std::process::id()));
    path
}

/// Runs `whizzler [+tc] <cmd> <args…>` (default `build`) with `WHIZZLER_TIMINGS_LOG` set.
fn run_logged_build(ctx: &Ctx, forwarded: &[OsString], log: &Path) -> Result<RunCode, RunCode> {
    let mut cmd = Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    if forwarded.is_empty() {
        cmd.arg("build");
    } else {
        cmd.args(forwarded);
    }
    cmd.env(names::TIMINGS_LOG, log);
    match cmd.status() {
        Ok(status) => Ok(RunCode::from_child_exit(status)),
        Err(e) => Err(ctx.voice.failure(&lines::spawn_failed(&ctx.self_exe, &e.to_string()))),
    }
}
