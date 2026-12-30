//! The utility commands ("chores"): everything that is not a Cargo command.

pub mod budget;
pub mod burrow;
pub mod checkup;
pub mod deploy;
pub mod depot_cmd;
pub mod footprint;
pub mod help_cmd;
pub mod kit;
pub mod live;
pub mod pgo_cmd;
pub mod pool_cmd;
pub mod timeline;
pub mod upgrade;
pub mod version;

use std::path::{Path, PathBuf};

use crate::seams::{Ctx, RunCode};
use crate::surface::grammar::TEXT_JSON;
use crate::surface::parse::Matches;
use crate::surface::values::{ReportFormat, parse_format};

/// Runs one parsed utility command.
pub fn run_chore(ctx: &Ctx, m: &Matches) -> RunCode {
    match m.spec.path {
        ["kit"] => kit::show_kit(ctx, m),
        ["kit", "deploy"] => deploy::deploy_kit(ctx, m),
        ["kit", "upgrade"] => upgrade::upgrade_kit(ctx, m),
        ["checkup"] => checkup::run_checkup(ctx, m),
        ["depot"] | ["depot", "info"] => depot_cmd::depot_info(ctx, m),
        ["depot", "where"] => depot_cmd::depot_where(ctx, m),
        ["depot", "trim"] => depot_cmd::depot_trim(ctx, m),
        ["depot", "cap"] => depot_cmd::depot_cap(ctx, m),
        ["depot", "sweep"] => depot_cmd::depot_sweep(ctx, m),
        ["depot", "audit"] => depot_cmd::depot_audit(ctx, m),
        ["depot", "doctor"] => depot_cmd::depot_doctor(ctx, m),
        ["depot", "explain"] => depot_cmd::depot_explain(ctx, m),
        ["depot", "share"] => depot_cmd::depot_share(ctx, m),
        ["depot", "pin"] => depot_cmd::depot_pin(ctx, m),
        ["depot", "unpin"] => depot_cmd::depot_unpin(ctx, m),
        ["footprint"] => footprint::show_footprint(ctx, m),
        ["timeline"] => timeline::run_timeline(ctx, m),
        ["budget"] | ["budget", "report"] => budget::run_report(ctx, m),
        ["budget", "lock"] => budget::run_lock(ctx, m),
        ["pool"] | ["pool", "list"] => pool_cmd::list_pool(ctx, m),
        ["pool", "shutdown"] => pool_cmd::shutdown_pool(ctx),
        ["live"] => live::run_live(ctx, m),
        ["pgo"] | ["pgo", "info"] => pgo_cmd::pgo_info(ctx, m),
        ["pgo", "record"] => pgo_cmd::pgo_record(ctx, m),
        ["pgo", "sample"] => pgo_cmd::pgo_sample(ctx, m),
        ["pgo", "import"] => pgo_cmd::pgo_import(ctx, m),
        ["pgo", "clear"] => pgo_cmd::pgo_clear(ctx, m),
        _ => {
            // `help` is answered by the parser; any other path is a grammar/dispatch mismatch.
            ctx.voice.say_error(&crate::voice::lines::internal_crash(&format!(
                "no handler for `whizzler {}`",
                m.command_words()
            )));
            RunCode::FAILED
        }
    }
}

/// The `--format` of a text/json command (the parser already validated it).
pub(crate) fn text_or_json(m: &Matches) -> ReportFormat {
    m.text("--format").and_then(|f| parse_format(f, TEXT_JSON)).unwrap_or(ReportFormat::Text)
}

/// Prints a JSON value on stdout, pretty and newline-terminated.
pub(crate) fn print_json(value: &serde_json::Value) {
    crate::voice::put_line(&serde_json::to_string_pretty(value).unwrap_or_else(|_| "null".to_string()));
}

/// The directory `depot where|pin|unpin` act for: `--dir`, else the Cargo workspace root, else cwd.
pub(crate) fn pin_project_home(ctx: &Ctx, m: &Matches) -> PathBuf {
    if let Some(dir) = m.value("--dir") {
        return whizzler_depot::absolutise_cli_path(dir, &ctx.cwd);
    }
    let top = crate::toolfacts::cargo_layout(
        &ctx.cwd,
        ctx.toolchain_arg.as_deref(),
        crate::toolfacts::cargo_layout::LAYOUT_PROBE_SPAN,
    )
    .map(|layout| layout.tree_top);
    whizzler_depot::absolutise_cli_path(top.as_deref().unwrap_or(&ctx.cwd).as_os_str(), &ctx.cwd)
}

/// `<home>/bin`.
pub(crate) fn kit_bin_dir(home: &Path) -> PathBuf {
    home.join("bin")
}

/// True when `dir` is one of the PATH entries (compared after canonicalisation where possible).
pub(crate) fn bin_dir_reachable(dir: &Path) -> bool {
    let Some(path) = std::env::var_os(crate::envplan::names::PATH) else { return false };
    let wanted = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    std::env::split_paths(&path).any(|entry| {
        !entry.as_os_str().is_empty() && std::fs::canonicalize(&entry).unwrap_or(entry) == wanted
    })
}
