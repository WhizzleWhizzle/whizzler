//! `whizzler kit`: the read-only installation summary.

use std::path::{Path, PathBuf};

use super::version::BuildStamp;
use super::{bin_dir_reachable, kit_bin_dir, print_json, text_or_json};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::toolfacts::plugin_file::{
    core_lib_path, home_plugin_slots, plugin_requires_core_lib, read_adapter_manifest,
    read_core_manifest, seek_whizzlerd_for_plugin,
};
use crate::toolfacts::{driver_tag_of, read_vv_marker};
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

/// Shared `libwhizzler_core` status under `<home>/backend/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreView {
    pub path: PathBuf,
    pub present: bool,
    pub core_abi_version: Option<u32>,
    pub core_blake3: Option<String>,
}

/// Inspects `<home>/backend/libwhizzler_core.*` and `<home>/backend/core.manifest.json`.
pub fn core_status(home: &Path) -> CoreView {
    let path = core_lib_path(home);
    let present = path.is_file();
    let manifest = read_core_manifest(home);
    let core_abi_version = manifest.as_ref().map(|m| m.core_abi_version);
    let core_blake3 = manifest.map(|m| m.core_blake3).or_else(|| {
        present.then(|| hash_file_blake3(&path)).flatten()
    });
    CoreView { path, present, core_abi_version, core_blake3 }
}

fn hash_file_blake3(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = wz_runtime::hash::Blake3Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finalize_hex())
}

/// One installed plugin slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotView {
    pub slot: String,
    pub plugin: PathBuf,
    pub toolchain: Option<String>,
    pub driver_tag: Option<String>,
    pub core_abi_version: Option<u32>,
    pub daemon: Option<PathBuf>,
}

pub fn plugin_slots(home: &Path) -> Vec<SlotView> {
    home_plugin_slots(home)
        .into_iter()
        .map(|(slot, plugin)| {
            let marker = read_vv_marker(&plugin);
            let adapter_manifest = read_adapter_manifest(&plugin);
            let toolchain = marker
                .map(|m| m.toolchain)
                .or_else(|| adapter_manifest.as_ref().and_then(|a| a.toolchain.clone()));
            let driver_tag = driver_tag_of(&plugin)
                .or_else(|| adapter_manifest.as_ref().and_then(|a| a.driver_tag.clone()));
            let core_abi_version = adapter_manifest.map(|a| a.core_abi_version);
            let daemon = seek_whizzlerd_for_plugin(home, &plugin);
            SlotView { slot, plugin, toolchain, driver_tag, core_abi_version, daemon }
        })
        .collect()
}

pub fn show_kit(ctx: &Ctx, m: &Matches) -> RunCode {
    let stamp = BuildStamp::of_this_build(&ctx.self_exe);
    let daemon = seek_installed_whizzlerd(&ctx.home);
    let core = core_status(&ctx.home);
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
                        "driver_tag": s.driver_tag,
                        "core_abi_version": s.core_abi_version,
                        "whizzlerd": s.daemon.as_ref().map(|d| d.to_string_lossy().into_owned()),
                    })
                })
                .collect();
            print_json(&serde_json::json!({
                "version": stamp.version,
                "channel": stamp.channel,
                "home": ctx.home.to_string_lossy(),
                "whizzlerd": daemon.as_ref().map(|d| d.to_string_lossy().into_owned()),
                "core": {
                    "present": core.present,
                    "path": core.path.to_string_lossy(),
                    "core_abi_version": core.core_abi_version,
                    "core_blake3": core.core_blake3,
                },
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
            let core_text = if core.present {
                let abi = core
                    .core_abi_version
                    .map_or_else(|| "unknown".to_string(), |v| format!("v{v}"));
                let hash = core
                    .core_blake3
                    .as_deref()
                    .map(|h| &h[..h.len().min(12)])
                    .unwrap_or("unhashed");
                format!("ABI {abi} (blake3:{hash}) at {}", core.path.display())
            } else if let Some(explicit) = std::env::var_os(crate::envplan::names::CORE_LIB) {
                let p = PathBuf::from(&explicit);
                if !explicit.is_empty() && p.is_file() {
                    format!("{} (via {})", p.display(), crate::envplan::names::CORE_LIB)
                } else {
                    format!("missing ({} points to invalid path `{}`)", crate::envplan::names::CORE_LIB, p.display())
                }
            } else if slots.iter().any(|s| s.core_abi_version.is_some() || plugin_requires_core_lib(&s.plugin)) {
                "missing (required by installed plugin — build wz-core and re-run whizzler kit deploy)".to_string()
            } else {
                "none (standalone plugin mode)".to_string()
            };
            crate::voice::put_line(&kit_line("core", &core_text));
            if slots.is_empty() {
                crate::voice::put_line(&kit_line("plugin", "none"));
            }
            for s in &slots {
                let tc = s.toolchain.as_deref().unwrap_or("unknown");
                let mut detail = format!("{} -> {tc}", s.slot);
                if let Some(abi) = s.core_abi_version {
                    detail.push_str(&format!(" [abi v{abi}]"));
                }
                crate::voice::put_line(&kit_line("plugin", detail));
            }
            let path_text = if on_path { "yes".to_string() } else { format!("no ({})", bin_dir.display()) };
            crate::voice::put_line(&kit_line("on PATH", &path_text));
        }
    }
    RunCode::OK
}
