//! `whizzler checkup`: read-only health checks (Appendix A §6 check IDs, D6.2 wording).
//! It creates no directories; the depot write probe makes and removes one file (§12.21).

use std::ffi::OsStr;
use std::path::Path;

use whizzler_depot::{Depot, RootState, inspect_root, legacy_settings_file, load_pins_strict, locate_root_with, pin_book_path};

use super::kit::{installed_whizzlerd, seek_installed_whizzlerd};
use super::{bin_dir_reachable, kit_bin_dir, text_or_json};
use crate::envplan::names;
use crate::poolmap::{TRIAL_TIMEOUT, rendezvous_dir, socket_paths_fit, trial_launch};
use crate::seams::{Ctx, LinkerChoice, RunCode, ToolchainView};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::toolfacts::cargo_layout::LAYOUT_PROBE_SPAN;
use crate::toolfacts::plugin_file::{
    core_lib_beside_or_in_home, core_lib_name, plugin_requires_core_lib, seek_plugin,
};
use crate::toolfacts::run::{exe_leaf, find_on_path};
use crate::toolfacts::{Trust, cargo_layout, host_loads_plugin, host_triple, trust_verdict};
use crate::voice::lines;

/// Every check ID, in report order.
pub const CHECK_IDS: [&str; 17] = [
    "home",
    "path",
    "host",
    "toolchain",
    "toolchain-file",
    "plugin",
    "core",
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
    out.push(check_core_lib(ctx, plugin.1.as_deref()));
    out.push(check_plugin_trust(ctx, plugin.1.as_deref()));
    out.extend(check_match_and_skew(view.as_ref()));
    out.push(check_whizzlerd(ctx, plugin_host));
    out.push(probe_rendezvous_row(&ctx.home));
    out.push(probe_linker_row(ctx, view.as_ref()));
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

fn check_core_lib(ctx: &Ctx, plugin: Option<&Path>) -> Finding {
    check_core_lib_with_env(plugin, &ctx.home, std::env::var_os(names::CORE_LIB).as_deref())
}

fn check_core_lib_with_env(plugin: Option<&Path>, home: &Path, explicit_core_env: Option<&OsStr>) -> Finding {
    let Some(plugin) = plugin else {
        return row("core", Verdict::Skip, "no plugin");
    };
    let leaf = core_lib_name();
    if let Some(explicit) = explicit_core_env {
        if explicit.is_empty() {
            return hinted(
                "core",
                Verdict::Fail,
                format!("{} is set but empty", names::CORE_LIB),
                format!("unset {} or set it to the path of {leaf}", names::CORE_LIB),
            );
        }
        let path = Path::new(explicit);
        if path.is_file() {
            return row("core", Verdict::Ok, format!("{} (via {})", path.display(), names::CORE_LIB));
        }
        return hinted(
            "core",
            Verdict::Fail,
            format!("{} points to {} which does not exist", names::CORE_LIB, path.display()),
            format!("build wz-core and point {} to {leaf}, or re-run whizzler kit deploy", names::CORE_LIB),
        );
    }
    if let Some(found) = core_lib_beside_or_in_home(plugin, home) {
        return row("core", Verdict::Ok, found.display().to_string());
    }
    if plugin_requires_core_lib(plugin) {
        return hinted(
            "core",
            Verdict::Fail,
            format!("missing {leaf} required by {}", plugin.display()),
            format!(
                "build wz-core (cargo build --release --locked -p wz-core), place {leaf} beside the plugin or run target/release/whizzler kit deploy, or set {}",
                names::CORE_LIB
            ),
        );
    }
    row("core", Verdict::Skip, "standalone plugin (no core library required)")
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

fn probe_linker_row(ctx: &Ctx, view: Option<&ToolchainView>) -> Finding {
    if view.is_none() {
        return row("linker", Verdict::Skip, NEEDS_BUILD_PATH);
    }
    let choice = ctx.knobs.linker.as_deref().and_then(LinkerChoice::parse).unwrap_or(LinkerChoice::Auto);
    let path_var = std::env::var_os(names::PATH);
    let pathext = std::env::var_os("PATHEXT");
    let resolved = crate::frontdesk::plan::resolve_fast_linker(
        choice,
        host_triple(),
        &[],
        path_var.as_deref(),
        pathext.as_deref(),
    );
    probe_linker_finding(host_triple(), choice, resolved, path_var.as_deref(), pathext.as_deref())
}

fn probe_linker_finding(
    host: &str,
    choice: LinkerChoice,
    resolved: Option<&str>,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> Finding {
    if host.ends_with("-linux-gnu") || host.ends_with("-linux-musl") {
        return match find_on_path("cc", path_var, pathext) {
            Some(cc) => match resolved.map(|v| v.strip_prefix("auto:").unwrap_or(v)) {
                Some(fast @ ("wild" | "mold" | "lld")) => {
                    row("linker", Verdict::Ok, format!("{} (fast linker: {fast})", cc.display()))
                }
                _ => row("linker", Verdict::Ok, cc.display().to_string()),
            },
            None => {
                let hint = if host.ends_with("-linux-musl") {
                    "install a C toolchain (for example musl-dev / gcc or clang)"
                } else {
                    "install a C toolchain (for example build-essential)"
                };
                hinted("linker", Verdict::Fail, "no cc on PATH", hint)
            }
        };
    }
    if host.ends_with("-windows-msvc") {
        let lld_link = find_on_path("lld-link", path_var, pathext);
        let msvc_link = find_on_path("link", path_var, pathext);
        return match resolved {
            Some("lld-link") => match lld_link {
                Some(path) => row("linker", Verdict::Ok, format!("{} (lld-link)", path.display())),
                None => row("linker", Verdict::Ok, "lld-link"),
            },
            Some(val) if val == names::FAST_LINKER_AUTO_LLD_LINK => match (lld_link, msvc_link) {
                (Some(lld), Some(msvc)) => row(
                    "linker",
                    Verdict::Ok,
                    format!("{} (auto: lld-link; link.exe: {})", lld.display(), msvc.display()),
                ),
                (Some(lld), None) => row(
                    "linker",
                    Verdict::Ok,
                    format!("{} (auto: lld-link; link.exe via MSVC toolchain)", lld.display()),
                ),
                _ => row("linker", Verdict::Ok, "lld-link (auto)"),
            },
            _ => {
                if choice == LinkerChoice::Lld && lld_link.is_none() {
                    hinted(
                        "linker",
                        Verdict::Warn,
                        "lld-link not found on PATH; using MSVC link.exe",
                        "install LLVM (lld-link) or unset WHIZZLER_LINKER",
                    )
                } else if let Some(msvc) = msvc_link {
                    row(
                        "linker",
                        Verdict::Ok,
                        format!("{} (MSVC link.exe; install lld-link for faster linking)", msvc.display()),
                    )
                } else {
                    row(
                        "linker",
                        Verdict::Ok,
                        "MSVC link.exe (resolved by rustc; install lld-link for faster linking)",
                    )
                }
            }
        };
    }
    row("linker", Verdict::Skip, format!("not a Linux or Windows MSVC host ({host})"))
}

fn check_cc_cache(ctx: &Ctx) -> Finding {
    let raw_path = std::env::var_os(names::PATH);
    let native_wrappers = std::env::var_os(names::NATIVE_WRAPPERS);
    let clean_path = crate::nativecc::alias::path_past_shim_dens_in(raw_path.as_deref(), native_wrappers.as_deref())
        .or(raw_path);
    let pathext = std::env::var_os("PATHEXT");
    check_cc_cache_for(ctx.knobs.cc_off, cfg!(windows), clean_path.as_deref(), pathext.as_deref())
}

fn find_windows_cc_on_path(path_var: Option<&OsStr>, pathext: Option<&OsStr>) -> Option<(&'static str, std::path::PathBuf)> {
    const WIN_TOOLS: [&str; 4] = ["cl", "clang-cl", "clang", "gcc"];
    for tool in WIN_TOOLS {
        if let Some(found) = find_on_path(tool, path_var, pathext) {
            return Some((tool, found));
        }
        if !cfg!(windows) {
            let with_exe = format!("{tool}.exe");
            if let Some(found) = find_on_path(&with_exe, path_var, pathext) {
                return Some((tool, found));
            }
        }
    }
    None
}

fn check_cc_cache_for(
    cc_off: bool,
    is_windows: bool,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> Finding {
    if cc_off {
        return row("cc-cache", Verdict::Skip, format!("turned off by {}", names::CC_OFF));
    }
    if is_windows {
        return match find_windows_cc_on_path(path_var, pathext) {
            Some((tool @ ("cl" | "clang-cl"), path)) => row(
                "cc-cache",
                Verdict::Ok,
                format!("{} is cached ({tool} /showIncludes shadow cache)", path.display()),
            ),
            Some((_, path)) => row(
                "cc-cache",
                Verdict::Ok,
                format!("{} is cached (Windows shadow interception ready)", path.display()),
            ),
            None => row(
                "cc-cache",
                Verdict::Skip,
                "no C/C++ compiler on PATH (checked cl.exe, clang-cl.exe, clang.exe, gcc.exe)",
            ),
        };
    }
    match find_on_path("cc", path_var, pathext) {
        Some(path) => row("cc-cache", Verdict::Ok, format!("{} is cached", path.display())),
        None => row("cc-cache", Verdict::Skip, "no cc on PATH"),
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
        assert_eq!(CHECK_IDS.len(), 17);
        assert!(CHECK_IDS.iter().all(|id| id.len() <= 14));
    }

    #[test]
    fn checkup_core_row_fails_when_required_core_is_missing_and_honors_env() {
        let dir = super::super::burrow::scratch_den("checkup-core");
        let home = dir.join("home");
        let backend = home.join("backend");
        std::fs::create_dir_all(&backend).unwrap();

        // Synthetic plugin requiring libwhizzler_core (embeds wz_core_abi_version).
        let adapter_plugin = backend.join(crate::toolfacts::plugin_file::v2_dylib_leaf());
        std::fs::write(&adapter_plugin, b"elf-header-wz_core_abi_version-tail").unwrap();

        let missing = check_core_lib_with_env(Some(&adapter_plugin), &home, None);
        assert_eq!(missing.check, "core");
        assert_eq!(missing.verdict, Verdict::Fail);
        assert!(missing.detail.contains(core_lib_name()));

        // Broken WHIZZLER_CORE_LIB fails closed.
        let bad_env = check_core_lib_with_env(
            Some(&adapter_plugin),
            &home,
            Some(OsStr::new("/nonexistent/libwhizzler_core.dylib")),
        );
        assert_eq!(bad_env.verdict, Verdict::Fail);

        // Valid WHIZZLER_CORE_LIB override passes.
        let alt_core = dir.join(core_lib_name());
        std::fs::write(&alt_core, b"core").unwrap();
        let via_env = check_core_lib_with_env(Some(&adapter_plugin), &home, Some(alt_core.as_os_str()));
        assert_eq!(via_env.verdict, Verdict::Ok);
        assert!(via_env.detail.contains(names::CORE_LIB));

        // Installed beside plugin passes without env override.
        std::fs::write(backend.join(core_lib_name()), b"core").unwrap();
        let installed = check_core_lib_with_env(Some(&adapter_plugin), &home, None);
        assert_eq!(installed.verdict, Verdict::Ok);

        // Standalone synthetic plugin without wz_core_abi_version skips cleanly when no core lib is nearby.
        let isolated = dir.join("isolated").join("nested");
        std::fs::create_dir_all(&isolated).unwrap();
        let standalone = isolated.join("standalone.dylib");
        std::fs::write(&standalone, b"plain-standalone-plugin").unwrap();
        let skip = check_core_lib_with_env(Some(&standalone), &home, None);
        assert_eq!(skip.verdict, Verdict::Skip);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn plant_tool(dir: &Path, name: &str) -> std::path::PathBuf {
        let p = dir.join(exe_leaf(name));
        std::fs::write(&p, b"").unwrap();
        #[cfg(unix)]
        super::super::burrow::chmod(&p, 0o755);
        p
    }

    #[test]
    fn checkup_cc_cache_skips_on_windows_and_respects_cc_off() {
        let dir = super::super::burrow::scratch_den("checkup-cc");
        let cl_dir = dir.join("cl-only");
        let clang_cl_dir = dir.join("clang-cl-only");
        let gcc_dir = dir.join("gcc-only");
        let empty = dir.join("empty");
        for d in [&cl_dir, &clang_cl_dir, &gcc_dir, &empty] {
            std::fs::create_dir(d).unwrap();
        }
        let cl_path = plant_tool(&cl_dir, "cl");
        let clang_cl_path = plant_tool(&clang_cl_dir, "clang-cl");
        let gcc_path = plant_tool(&gcc_dir, "gcc");
        let cc_path = plant_tool(&dir, "cc");

        // On Windows, cc-cache actively detects cl.exe, clang-cl.exe, clang.exe, and gcc.exe.
        let win_cl = check_cc_cache_for(false, true, Some(cl_dir.as_os_str()), None);
        assert_eq!(win_cl.check, "cc-cache");
        assert_eq!(win_cl.verdict, Verdict::Ok);
        assert!(win_cl.detail.contains(&cl_path.display().to_string()), "{}", win_cl.detail);
        assert!(win_cl.detail.contains("/showIncludes"), "{}", win_cl.detail);

        let win_clang_cl = check_cc_cache_for(false, true, Some(clang_cl_dir.as_os_str()), None);
        assert_eq!(win_clang_cl.verdict, Verdict::Ok);
        assert!(win_clang_cl.detail.contains(&clang_cl_path.display().to_string()), "{}", win_clang_cl.detail);

        let win_gcc = check_cc_cache_for(false, true, Some(gcc_dir.as_os_str()), None);
        assert_eq!(win_gcc.verdict, Verdict::Ok);
        assert!(win_gcc.detail.contains(&gcc_path.display().to_string()), "{}", win_gcc.detail);

        // Windows skips gracefully when no C compiler is on PATH.
        let win_missing = check_cc_cache_for(false, true, Some(empty.as_os_str()), None);
        assert_eq!(win_missing.verdict, Verdict::Skip);
        assert!(win_missing.detail.contains("cl.exe"), "{}", win_missing.detail);

        // Explicit `WHIZZLER_CC_OFF` takes precedence everywhere.
        let off = check_cc_cache_for(true, true, Some(cl_dir.as_os_str()), None);
        assert_eq!(off.verdict, Verdict::Skip);
        assert!(off.detail.contains(names::CC_OFF));

        // Non-Windows reports Ok when `cc` is present and Skip when missing.
        let unix_ok = check_cc_cache_for(false, false, Some(dir.as_os_str()), None);
        assert_eq!(unix_ok.verdict, Verdict::Ok);
        assert_eq!(unix_ok.detail, format!("{} is cached", cc_path.display()));

        let unix_missing = check_cc_cache_for(false, false, Some(empty.as_os_str()), None);
        assert_eq!(unix_missing.verdict, Verdict::Skip);
        assert_eq!(unix_missing.detail, "no cc on PATH");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkup_linker_row_supports_linux_musl_and_windows_msvc() {
        use crate::frontdesk::plan::resolve_fast_linker_with_probe;

        let dir = super::super::burrow::scratch_den("checkup-linker");
        let empty = dir.join("empty");
        std::fs::create_dir(&empty).unwrap();

        // Linux musl + glibc with `cc` and a fast linker (`mold` / `wild`).
        let linux_bin = dir.join("linux-bin");
        std::fs::create_dir(&linux_bin).unwrap();
        let cc = plant_tool(&linux_bin, "cc");
        plant_tool(&linux_bin, "mold");
        for host in ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            let resolved = resolve_fast_linker_with_probe(
                LinkerChoice::Auto,
                host,
                &[],
                Some(linux_bin.as_os_str()),
                None,
                |_| true,
            );
            let f = probe_linker_finding(host, LinkerChoice::Auto, resolved, Some(linux_bin.as_os_str()), None);
            assert_eq!(f.verdict, Verdict::Ok, "{host}: {f:?}");
            assert_eq!(f.detail, format!("{} (fast linker: mold)", cc.display()));

            let missing = probe_linker_finding(host, LinkerChoice::Auto, Some("system"), Some(empty.as_os_str()), None);
            assert_eq!(missing.verdict, Verdict::Fail);
            assert!(missing.hint.as_deref().is_some_and(|h| h.contains("musl")));
        }

        // Windows MSVC (x86_64 and aarch64): lld-link + link.exe, lld-link only, link.exe only, neither, explicit lld missing.
        let win_both = dir.join("win-both");
        std::fs::create_dir(&win_both).unwrap();
        let lld_both = plant_tool(&win_both, "lld-link");
        let link_both = plant_tool(&win_both, "link");

        let win_lld_only = dir.join("win-lld");
        std::fs::create_dir(&win_lld_only).unwrap();
        let lld_only = plant_tool(&win_lld_only, "lld-link");

        let win_link_only = dir.join("win-link");
        std::fs::create_dir(&win_link_only).unwrap();
        let link_only = plant_tool(&win_link_only, "link");

        for host in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
            let res_both = resolve_fast_linker_with_probe(
                LinkerChoice::Auto,
                host,
                &[],
                Some(win_both.as_os_str()),
                None,
                |_| false,
            );
            let f_both = probe_linker_finding(host, LinkerChoice::Auto, res_both, Some(win_both.as_os_str()), None);
            assert_eq!(f_both.verdict, Verdict::Ok);
            assert!(f_both.detail.contains(&lld_both.display().to_string()), "{}", f_both.detail);
            assert!(f_both.detail.contains(&link_both.display().to_string()), "{}", f_both.detail);

            let res_lld = resolve_fast_linker_with_probe(
                LinkerChoice::Auto,
                host,
                &[],
                Some(win_lld_only.as_os_str()),
                None,
                |_| false,
            );
            let f_lld = probe_linker_finding(host, LinkerChoice::Auto, res_lld, Some(win_lld_only.as_os_str()), None);
            assert_eq!(f_lld.verdict, Verdict::Ok);
            assert!(f_lld.detail.contains(&lld_only.display().to_string()));
            assert!(f_lld.detail.contains("MSVC toolchain"));

            let res_link = resolve_fast_linker_with_probe(
                LinkerChoice::Auto,
                host,
                &[],
                Some(win_link_only.as_os_str()),
                None,
                |_| false,
            );
            let f_link = probe_linker_finding(host, LinkerChoice::Auto, res_link, Some(win_link_only.as_os_str()), None);
            assert_eq!(f_link.verdict, Verdict::Ok);
            assert!(f_link.detail.contains(&link_only.display().to_string()));
            assert!(f_link.detail.contains("MSVC link.exe"));

            let res_none = resolve_fast_linker_with_probe(
                LinkerChoice::Auto,
                host,
                &[],
                Some(empty.as_os_str()),
                None,
                |_| false,
            );
            let f_none = probe_linker_finding(host, LinkerChoice::Auto, res_none, Some(empty.as_os_str()), None);
            assert_eq!(f_none.verdict, Verdict::Ok);
            assert!(f_none.detail.contains("MSVC link.exe"));

            let res_explicit_missing = resolve_fast_linker_with_probe(
                LinkerChoice::Lld,
                host,
                &[],
                Some(empty.as_os_str()),
                None,
                |_| false,
            );
            let f_warn = probe_linker_finding(host, LinkerChoice::Lld, res_explicit_missing, Some(empty.as_os_str()), None);
            assert_eq!(f_warn.verdict, Verdict::Warn);
            assert!(f_warn.detail.contains("lld-link not found"));
        }

        // macOS stays Skip.
        let mac = probe_linker_finding("aarch64-apple-darwin", LinkerChoice::Auto, Some("ld64"), Some(empty.as_os_str()), None);
        assert_eq!(mac.verdict, Verdict::Skip);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
