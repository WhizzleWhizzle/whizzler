//! `whizzler checkup`: read-only health checks (Appendix A §6 check IDs, D6.2 wording).
//! It creates no directories; the depot write probe makes and removes one file (§12.21).

use std::path::Path;

use whizzler_depot::{Depot, RootState, inspect_root, legacy_settings_file, load_pins_strict, locate_root_with, pin_book_path};

use super::kit::{installed_whizzlerd, seek_installed_whizzlerd};
use super::{bin_dir_reachable, kit_bin_dir, text_or_json};
use crate::envplan::names;
use crate::poolmap::{TRIAL_TIMEOUT, rendezvous_dir, socket_paths_fit, trial_launch};
use crate::seams::{Ctx, RunCode, ToolchainView};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::toolfacts::cargo_layout::LAYOUT_PROBE_SPAN;
use crate::toolfacts::plugin_file::seek_plugin;
use crate::toolfacts::run::{exe_leaf, find_program};
use crate::toolfacts::{Trust, cargo_layout, host_loads_plugin, host_triple, trust_verdict};
use crate::voice::lines;

/// Every check ID, in report order.
pub const CHECK_IDS: [&str; 16] = [
    "home",
    "path",
    "host",
    "toolchain",
    "toolchain-file",
    "plugin",
    "plugin-trust",
    "plugin-match",
    "version-skew",
    "whizzlerd",
    "socket-dir",
    "linker",
    "cc-cache",
    "config",
    "depot-write",
    "depot-fs",
];

/// Detail of a check part A cannot run until the build path lands.
pub const NEEDS_BUILD_PATH: &str = "needs the build path";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Ok,
    Warn,
    Fail,
    Skip,
}

impl Verdict {
    /// The lowercase column word, indexed by declaration order.
    pub fn word(self) -> &'static str {
        const WORDS: [&str; 4] = ["ok", "warn", "fail", "skip"];
        WORDS[self as usize]
    }
}

/// One checkup row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub check: &'static str,
    pub verdict: Verdict,
    pub detail: String,
    pub hint: Option<String>,
}

fn row(check: &'static str, verdict: Verdict, detail: impl Into<String>) -> Finding {
    Finding { check, verdict, detail: detail.into(), hint: None }
}

fn hinted(check: &'static str, verdict: Verdict, detail: impl Into<String>, hint: impl Into<String>) -> Finding {
    Finding { check, verdict, detail: detail.into(), hint: Some(hint.into()) }
}

pub fn run_checkup(ctx: &Ctx, m: &Matches) -> RunCode {
    let findings = examine(ctx);
    match text_or_json(m) {
        ReportFormat::Json => crate::voice::put_line(&findings_json(&findings)),
        _ => crate::voice::put_out(&findings_text(&findings)),
    }
    RunCode::failed_if(findings.iter().any(|f| f.verdict == Verdict::Fail))
}

pub fn findings_text(findings: &[Finding]) -> String {
    let mut out = String::new();
    for f in findings {
        out += &lines::checkup_row(f.verdict.word(), f.check, &f.detail);
        out.push('\n');
        if let Some(hint) = &f.hint {
            out += &lines::checkup_hint(hint);
            out.push('\n');
        }
    }
    let count = |v| findings.iter().filter(|f| f.verdict == v).count();
    out += &lines::checkup_summary(count(Verdict::Ok), count(Verdict::Warn), count(Verdict::Fail));
    out.push('\n');
    out
}

/// `[{"check","status","detail","hint"}]`.
pub fn findings_json(findings: &[Finding]) -> String {
    let rows: Vec<_> = findings
        .iter()
        .map(|f| serde_json::json!({ "check": f.check, "status": f.verdict.word(), "detail": f.detail, "hint": f.hint }))
        .collect();
    serde_json::to_string_pretty(&rows).unwrap_or_else(|_| "[]".to_string())
}

/// Runs every check in `CHECK_IDS` order.
pub fn examine(ctx: &Ctx) -> Vec<Finding> {
    let view = crate::toolchain::checkup_view(ctx);
    let plugin_host = host_loads_plugin(host_triple());
    let mut out = vec![probe_home_row(&ctx.home), probe_bin_on_path_row(&ctx.home), check_host(plugin_host)];
    out.extend(check_toolchain(view.as_ref()));
    let plugin = check_plugin(ctx, plugin_host);
    out.push(plugin.0);
    out.push(check_plugin_trust(ctx, plugin.1.as_deref()));
    out.extend(check_match_and_skew(view.as_ref()));
    out.push(check_whizzlerd(ctx, plugin_host));
    out.push(probe_rendezvous_row(&ctx.home));
    out.push(probe_linker_row(view.as_ref()));
    out.push(check_cc_cache(ctx));
    out.extend(probe_pin_book_rows(&ctx.home));
    let root = locate_root_with(&ctx.cwd, &ctx.home, std::env::var_os(names::STORE).as_deref()).path;
    out.push(check_depot_write(&root));
    out.push(check_depot_fs(ctx, &root));
    out
}

fn probe_home_row(home: &Path) -> Finding {
    if !home.is_absolute() {
        return hinted("home", Verdict::Fail, format!("{} is not an absolute path", home.display()), "set WHIZZLER_HOME to an absolute path");
    }
    if home.is_dir() {
        row("home", Verdict::Ok, home.display().to_string())
    } else {
        hinted("home", Verdict::Warn, format!("{} does not exist yet", home.display()), "run whizzler kit deploy")
    }
}

fn probe_bin_on_path_row(home: &Path) -> Finding {
    let bin = kit_bin_dir(home);
    if bin_dir_reachable(&bin) {
        row("path", Verdict::Ok, format!("{} is on PATH", bin.display()))
    } else {
        let said = lines::kit_path_warning(&bin);
        Finding { check: "path", verdict: Verdict::Warn, detail: said.text, hint: said.hint }
    }
}

fn check_host(plugin_host: bool) -> Finding {
    let triple = host_triple();
    if plugin_host {
        row("host", Verdict::Ok, format!("{triple} can load the plugin"))
    } else {
        row("host", Verdict::Warn, format!("{triple} cannot load the plugin; everything compiles with LLVM"))
    }
}

fn check_toolchain(view: Option<&ToolchainView>) -> [Finding; 2] {
    let Some(view) = view else {
        return [row("toolchain", Verdict::Skip, NEEDS_BUILD_PATH), row("toolchain-file", Verdict::Skip, NEEDS_BUILD_PATH)];
    };
    let file = match &view.toolchain_file {
        Some(path) => row("toolchain-file", Verdict::Ok, path.display().to_string()),
        None => row("toolchain-file", Verdict::Skip, "no rust-toolchain file"),
    };
    [row("toolchain", Verdict::Ok, format!("{} ({})", view.active, view.source)), file]
}

fn check_plugin(ctx: &Ctx, plugin_host: bool) -> (Finding, Option<std::path::PathBuf>) {
    if !plugin_host {
        return (row("plugin", Verdict::Skip, "this host cannot load the plugin"), None);
    }
    let search = seek_plugin(ctx.knobs.plugin.as_deref(), &ctx.self_exe, &ctx.home);
    match search.found {
        Some((path, _)) => (row("plugin", Verdict::Ok, path.display().to_string()), Some(path)),
        None => {
            let searched: Vec<_> = search.searched.iter().map(|p| p.display().to_string()).collect();
            let finding = hinted(
                "plugin",
                Verdict::Fail,
                format!("no plugin found (searched {})", searched.join(", ")),
                "install one with whizzler kit deploy",
            );
            (finding, None)
        }
    }
}

fn check_plugin_trust(ctx: &Ctx, plugin: Option<&Path>) -> Finding {
    let Some(plugin) = plugin else { return row("plugin-trust", Verdict::Skip, "no plugin") };
    match trust_verdict(plugin) {
        Trust::Trusted => row("plugin-trust", Verdict::Ok, "trusted"),
        Trust::Untrusted(why) if ctx.knobs.plugin_allow_untrusted => {
            row("plugin-trust", Verdict::Warn, format!("{why} (allowed by {})", names::PLUGIN_ALLOW_UNTRUSTED))
        }
        Trust::Untrusted(why) => hinted(
            "plugin-trust",
            Verdict::Fail,
            why,
            format!("fix its permissions or set {}=1", names::PLUGIN_ALLOW_UNTRUSTED),
        ),
    }
}

fn check_match_and_skew(view: Option<&ToolchainView>) -> [Finding; 2] {
    let Some(view) = view else {
        return [row("plugin-match", Verdict::Skip, NEEDS_BUILD_PATH), row("version-skew", Verdict::Skip, NEEDS_BUILD_PATH)];
    };
    let matched = match &view.plugin_match {
        Ok(detail) => row("plugin-match", Verdict::Ok, detail.clone()),
        Err(why) => hinted("plugin-match", Verdict::Fail, why.clone(), "run whizzler kit upgrade"),
    };
    let skew = match &view.skew {
        None => row("version-skew", Verdict::Ok, "none"),
        Some(skew) => hinted("version-skew", Verdict::Warn, skew.clone(), "run whizzler kit upgrade"),
    };
    [matched, skew]
}

fn check_whizzlerd(ctx: &Ctx, plugin_host: bool) -> Finding {
    if !plugin_host {
        return row("whizzlerd", Verdict::Skip, "this host cannot load the plugin");
    }
    if ctx.knobs.pool_off {
        return row("whizzlerd", Verdict::Skip, format!("{} is set", names::POOL_OFF));
    }
    let candidates = [
        ctx.knobs.pool_exe.clone(),
        seek_installed_whizzlerd(&ctx.home),
        ctx.self_exe.parent().map(|d| d.join(exe_leaf("whizzlerd-v2"))),
    ];
    let daemon = candidates.iter().flatten().find(|p| p.is_file()).cloned();
    let Some(daemon) = daemon else {
        let expected = ctx.knobs.pool_exe.clone().unwrap_or_else(|| installed_whizzlerd(&ctx.home));
        return hinted(
            "whizzlerd",
            Verdict::Fail,
            format!("{}: not installed", expected.display()),
            "reinstall with whizzler kit deploy",
        );
    };
    match trial_launch(&daemon, TRIAL_TIMEOUT) {
        Ok(()) => row("whizzlerd", Verdict::Ok, format!("{} answers", daemon.display())),
        Err(why) => hinted(
            "whizzlerd",
            Verdict::Fail,
            format!("{}: {why}", daemon.display()),
            "reinstall with whizzler kit deploy",
        ),
    }
}

fn probe_rendezvous_row(home: &Path) -> Finding {
    let dir = rendezvous_dir(home);
    if !socket_paths_fit(&dir) {
        return row(
            "socket-dir",
            Verdict::Fail,
            format!("{}: socket paths would not fit in {} bytes", dir.display(), crate::poolmap::berths::SOCKET_PATH_LIMIT_BYTES),
        );
    }
    match std::fs::symlink_metadata(&dir) {
        Ok(meta) if meta.is_dir() => match trust_verdict(&dir) {
            Trust::Trusted => row("socket-dir", Verdict::Ok, dir.display().to_string()),
            Trust::Untrusted(why) => row("socket-dir", Verdict::Fail, format!("{}: {why}", dir.display())),
        },
        Ok(_) => row("socket-dir", Verdict::Fail, format!("{}: it is not a directory", dir.display())),
        Err(_) => row("socket-dir", Verdict::Ok, dir.display().to_string()),
    }
}

fn probe_linker_row(view: Option<&ToolchainView>) -> Finding {
    if view.is_none() {
        return row("linker", Verdict::Skip, NEEDS_BUILD_PATH);
    }
    if !host_triple().ends_with("-linux-gnu") {
        return row("linker", Verdict::Skip, "not a Linux glibc host");
    }
    match find_program("cc") {
        Some(cc) => row("linker", Verdict::Ok, cc.display().to_string()),
        None => hinted("linker", Verdict::Fail, "no cc on PATH", "install a C toolchain (for example build-essential)"),
    }
}

fn check_cc_cache(ctx: &Ctx) -> Finding {
    if ctx.knobs.cc_off {
        return row("cc-cache", Verdict::Skip, format!("turned off by {}", names::CC_OFF));
    }
    let compiler = if cfg!(windows) { "cl" } else { "cc" };
    match find_program(compiler) {
        Some(path) => row("cc-cache", Verdict::Ok, format!("{} is cached", path.display())),
        None => row("cc-cache", Verdict::Skip, format!("no {compiler} on PATH")),
    }
}

fn probe_pin_book_rows(home: &Path) -> Vec<Finding> {
    let file = pin_book_path(home);
    let mut out = vec![match load_pins_strict(home) {
        Ok(Some(book)) => {
            let global = if book.everywhere.is_some() { ", global pin" } else { "" };
            row("config", Verdict::Ok, format!("{}: {} project pin(s){global}", file.display(), book.by_project.len()))
        }
        Ok(None) => row("config", Verdict::Skip, format!("no pin book ({})", file.display())),
        Err(fault) => Finding {
            check: "config",
            verdict: Verdict::Fail,
            detail: format!("{}: {fault}", fault.file().display()),
            hint: fault.fix().map(str::to_string),
        },
    }];
    if legacy_settings_file(home).is_some() {
        out.push(hinted(
            "config",
            Verdict::Warn,
            format!("{}/config.toml is from an older whizzler and is ignored", home.display()),
            "set pins again with whizzler depot pin",
        ));
    }
    out
}

fn check_depot_write(root: &Path) -> Finding {
    match inspect_root(root) {
        RootState::Ready => match Depot::at(root).probe_writable() {
            Ok(()) => row("depot-write", Verdict::Ok, format!("{} is a whizzler depot (edition 1) and writable", root.display())),
            Err(e) => row("depot-write", Verdict::Fail, format!("{} is not writable ({e})", root.display())),
        },
        RootState::Missing | RootState::Empty => {
            row("depot-write", Verdict::Warn, format!("no depot at {} yet; the first build creates it", root.display()))
        }
        RootState::Foreign { why } => {
            let said = lines::not_a_depot(root, &why);
            Finding { check: "depot-write", verdict: Verdict::Fail, detail: said.text, hint: said.hint }
        }
    }
}

fn check_depot_fs(ctx: &Ctx, root: &Path) -> Finding {
    let Some(layout) = cargo_layout(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN) else {
        return row("depot-fs", Verdict::Skip, "not in a Cargo project");
    };
    let target = layout.yard;
    if whizzler_depot::straddles_devices(root, &target) {
        return hinted(
            "depot-fs",
            Verdict::Warn,
            format!("{} is on a different filesystem from {}; outputs are copied", root.display(), target.display()),
            "move the depot with whizzler depot pin <dir>",
        );
    }
    let clones = match Depot::at(root).clones_supported(&target) {
        Some(true) => "supported",
        Some(false) => "not supported",
        None => "unknown",
    };
    row("depot-fs", Verdict::Ok, format!("{} and {} are on one filesystem; clones {clones}", root.display(), target.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkup_verdict_words() {
        let words = [Verdict::Ok, Verdict::Warn, Verdict::Fail, Verdict::Skip].map(Verdict::word);
        assert_eq!(words, ["ok", "warn", "fail", "skip"]);
    }

    #[test]
    fn checkup_json_shape_and_text_layout() {
        let findings = vec![
            row("home", Verdict::Ok, "/h"),
            hinted("whizzlerd", Verdict::Fail, "/h/bin/whizzlerd: not installed", "reinstall with whizzler kit deploy"),
            row("linker", Verdict::Skip, NEEDS_BUILD_PATH),
        ];
        let json: serde_json::Value = serde_json::from_str(&findings_json(&findings)).unwrap();
        let rows = json.as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for r in rows {
            let mut keys: Vec<_> = r.as_object().unwrap().keys().cloned().collect();
            keys.sort();
            assert_eq!(keys, ["check", "detail", "hint", "status"]);
        }
        assert_eq!(rows[1]["status"], "fail");
        assert_eq!(rows[1]["hint"], "reinstall with whizzler kit deploy");
        assert!(rows[0]["hint"].is_null());

        let text = findings_text(&findings);
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines[0], "  ok    home           /h");
        assert_eq!(lines[2], "        [wz hint] reinstall with whizzler kit deploy");
        assert_eq!(lines[3], "  skip  linker         needs the build path");
        assert_eq!(lines[4], "checkup: 1 ok, 0 warning(s), 1 failure(s)");
    }

    #[test]
    fn checkup_ids_are_the_appendix_list() {
        assert_eq!(CHECK_IDS.len(), 16);
        assert!(CHECK_IDS.iter().all(|id| id.len() <= 14));
    }
}
