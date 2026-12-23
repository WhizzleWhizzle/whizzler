//! `whizzler kit`: the read-only installation summary.

use std::path::{Path, PathBuf};

use super::version::BuildStamp;
use super::{bin_dir_reachable, kit_bin_dir, print_json, text_or_json};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::toolfacts::plugin_file::home_plugin_slots;
use crate::toolfacts::read_vv_marker;
use crate::toolfacts::run::exe_leaf;
use crate::voice::lines::kit_line;

/// The canonical installed daemon path: `<home>/bin/whizzlerd-v2[.exe]`.
pub fn installed_whizzlerd(home: &Path) -> PathBuf {
    kit_bin_dir(home).join(exe_leaf("whizzlerd-v2"))
}

/// Finds an installed daemon in `<home>/bin` (`whizzlerd-v2`).
pub fn seek_installed_whizzlerd(home: &Path) -> Option<PathBuf> {
    let path = installed_whizzlerd(home);
    path.is_file().then_some(path)
}

/// One installed plugin slot.
pub struct SlotView {
    pub slot: String,
    pub plugin: PathBuf,
    pub toolchain: Option<String>,
}

pub fn plugin_slots(home: &Path) -> Vec<SlotView> {
    home_plugin_slots(home)
        .into_iter()
        .map(|(slot, plugin)| {
            let toolchain = read_vv_marker(&plugin).map(|m| m.toolchain);
            SlotView { slot, plugin, toolchain }
        })
        .collect()
}

pub fn show_kit(ctx: &Ctx, m: &Matches) -> RunCode {
    let stamp = BuildStamp::of_this_build(&ctx.self_exe);
    let daemon = seek_installed_whizzlerd(&ctx.home);
    let slots = plugin_slots(&ctx.home);
    let bin_dir = kit_bin_dir(&ctx.home);
    let on_path = bin_dir_reachable(&bin_dir);
    match text_or_json(m) {
        ReportFormat::Json => {
            let plugins: Vec<_> = slots
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "slot": s.slot,
                        "path": s.plugin.to_string_lossy(),
                        "toolchain": s.toolchain,
                    })
                })
                .collect();
            print_json(&serde_json::json!({
                "version": stamp.version,
                "channel": stamp.channel,
                "home": ctx.home.to_string_lossy(),
                "whizzlerd": daemon.as_ref().map(|d| d.to_string_lossy().into_owned()),
                "plugins": plugins,
                "on_path": on_path,
                "bin_dir": bin_dir.to_string_lossy(),
            }));
        }
        _ => {
            crate::voice::put_line(&kit_line("whizzler", format!("{} ({})", stamp.version, stamp.channel)));
            crate::voice::put_line(&kit_line("home", ctx.home.display()));
            let daemon_text = daemon.as_ref().map_or_else(|| "missing".to_string(), |d| d.display().to_string());
            crate::voice::put_line(&kit_line("whizzlerd", &daemon_text));
            if slots.is_empty() {
                crate::voice::put_line(&kit_line("plugin", "none"));
            }
            for s in &slots {
                let tc = s.toolchain.as_deref().unwrap_or("unknown");
                crate::voice::put_line(&kit_line("plugin", format!("{} -> {tc}", s.slot)));
            }
            let path_text = if on_path { "yes".to_string() } else { format!("no ({})", bin_dir.display()) };
            crate::voice::put_line(&kit_line("on PATH", &path_text));
        }
    }
    RunCode::OK
}
