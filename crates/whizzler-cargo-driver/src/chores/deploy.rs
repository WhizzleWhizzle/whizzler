//! `whizzler kit deploy`: install whizzler, whizzlerd and the plugin(s) into `$WHIZZLER_HOME`.
//!
//! Slot plan: the plugin whose `rustc_driver` hash matches the daemon's goes to the
//! default slot `backend/<PLUGIN>`, which is where the daemon's `@executable_path/../backend`
//! rpath finds it, so the daemon never needs relinking; every other plugin goes to
//! `backend/<toolchain>/<PLUGIN>`. Each plugin gets its `.rustc-version` marker.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use super::kit::installed_whizzlerd;
use super::version::BuildStamp;
use super::{bin_dir_reachable, kit_bin_dir};
use crate::poolmap::{HAIL_TIMEOUT, TRIAL_TIMEOUT, dismiss_crew, trial_launch};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::toolfacts::plugin_file::{
    AdapterManifest, BACKEND_DIR, CoreManifest, DEFAULT_CORE_ABI_VERSION, adapter_manifest_beside,
    core_lib_name, core_lib_path, core_manifest_path, plugin_requires_core_lib,
    read_adapter_manifest, slot_whizzlerd_path, sysroot_driver_tags, v2_dylib_leaf,
    vv_marker_beside, vv_marker_text,
};
use crate::toolfacts::run::{exe_leaf, run_bounded};
use crate::toolfacts::rustup::{RUSTUP_ASK_SPAN, compiler_banner, installed_rustc, toolchain_for_driver, toolchain_sysroot};
use crate::toolfacts::{VersionMarker, driver_tag_of, host_loads_plugin, host_triple, read_vv_marker};
use crate::voice::lines;

/// The lock every `kit deploy` / `kit upgrade` holds on the home.
pub const KIT_LOCK_LEAF: &str = ".kit.lock";

/// An exclusive hold on `<home>/.kit.lock`, released when dropped.
pub struct KitHold {
    _file: File,
}

/// Takes the kit lock without waiting.
pub fn hold_kit_lock(home: &Path) -> Result<KitHold, io::Error> {
    let path = home.join(KIT_LOCK_LEAF);
    let file = super::burrow::kit_lock_handle(&path)?;
    match file.try_lock() {
        Ok(()) => Ok(KitHold { _file: file }),
        Err(std::fs::TryLockError::WouldBlock) => Err(io::Error::new(io::ErrorKind::WouldBlock, "held")),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Copies `src` over `dest` (inside `home`) atomically (temp sibling + rename).
/// Executables get mode 0755, other files 0644; new directories are 0700; nothing
/// below the home is reached through a symlink.
pub fn place_file(home: &Path, src: &Path, dest: &Path, executable: bool) -> io::Result<()> {
    let mut staged = Staged::default();
    staged.copy(home, src, dest, executable)?;
    staged.commit()
}

/// Renames `new` onto `dest`; on Windows a running executable is moved aside first.
pub fn swap_into_place(new: &Path, dest: &Path) -> io::Result<()> {
    match std::fs::rename(new, dest) {
        Ok(()) => Ok(()),
        Err(e) if cfg!(windows) && dest.exists() => {
            let aside = whizzler_depot::scratch_twin(dest);
            std::fs::rename(dest, &aside).map_err(|_| e)?;
            let placed = std::fs::rename(new, dest);
            if placed.is_err() {
                let _ = std::fs::rename(&aside, dest);
            } else {
                let _ = std::fs::remove_file(&aside);
            }
            placed
        }
        Err(e) => Err(e),
    }
}

/// Prefix used by [`whizzler_depot::scratch_twin`] for staged twins and Windows
/// moved-aside executables/DLLs (`.wz~<leaf>.<pid>.<seq>`).
const MOVED_ASIDE_PREFIX: &str = ".wz~";

/// Best-effort removes stale `.wz~*` moved-aside files in `dir` left behind by prior
/// Windows self-replacements (or crashed installs). Still-locked files, directories,
/// and symlinks are ignored cleanly. Returns the number of files removed.
pub fn sweep_moved_aside_binaries(dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(|n| n.starts_with(MOVED_ASIDE_PREFIX)) {
            continue;
        }
        // Only remove plain files (never follow symlinks or remove directories).
        if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
            continue;
        }
        if remove_stale_aside_file(&entry.path()) {
            removed += 1;
        }
    }
    removed
}

fn remove_stale_aside_file(path: &Path) -> bool {
    if std::fs::remove_file(path).is_ok() {
        return true;
    }
    #[cfg(windows)]
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.permissions().readonly()
    {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(path, perms);
        return std::fs::remove_file(path).is_ok();
    }
    false
}

/// Best-effort sweeps stale `.wz~*` moved-aside binaries across `<home>/bin`,
/// `<home>/backend`, and any per-toolchain subdirectories under `<home>/backend/*`.
pub(crate) fn sweep_home_moved_aside_binaries(home: &Path) -> usize {
    let mut removed = sweep_moved_aside_binaries(&kit_bin_dir(home));
    let backend = home.join(BACKEND_DIR);
    removed += sweep_moved_aside_binaries(&backend);
    if let Ok(entries) = std::fs::read_dir(&backend) {
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                removed += sweep_moved_aside_binaries(&entry.path());
            }
        }
    }
    removed
}

/// Ad-hoc re-signs a copied Mach-O so the kernel accepts it (macOS only; best effort).
pub fn adhoc_resign(file: &Path) {
    if cfg!(target_os = "macos") {
        let mut cmd = std::process::Command::new("codesign");
        cmd.arg("--force").arg("--sign").arg("-").arg(file);
        let _ = run_bounded(&mut cmd, RUSTUP_ASK_SPAN);
    }
}

/// Files staged as temp twins next to their destinations, renamed into place by
/// `commit`; any twin still pending is removed when dropped.
#[derive(Default)]
pub(crate) struct Staged {
    pub(crate) items: Vec<(PathBuf, PathBuf)>,
}

impl Staged {
    /// Stages a copy of `src` for `dest` (0755 executables, 0644 otherwise; new
    /// directories 0700). Copying a file onto itself stages nothing.
    pub(crate) fn copy(&mut self, home: &Path, src: &Path, dest: &Path, executable: bool) -> io::Result<()> {
        if let (Ok(a), Ok(b)) = (std::fs::canonicalize(src), std::fs::canonicalize(dest))
            && a == b
        {
            return Ok(());
        }
        let (twin, file) = self.twin_for(home, dest)?;
        drop(file);
        std::fs::copy(src, &twin)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = if executable { 0o755 } else { 0o644 };
            std::fs::set_permissions(&twin, std::fs::Permissions::from_mode(mode))?;
        }
        #[cfg(not(unix))]
        let _ = executable;
        Ok(())
    }

    /// Stages an owner-only (0600) file holding `text` for `dest`.
    pub(crate) fn text(&mut self, home: &Path, text: &str, dest: &Path) -> io::Result<()> {
        let (_, mut file) = self.twin_for(home, dest)?;
        io::Write::write_all(&mut file, text.as_bytes())?;
        file.sync_all()
    }

    /// Creates a new 0600 twin inside `dest`'s directory (made 0700 when missing).
    fn twin_for(&mut self, home: &Path, dest: &Path) -> io::Result<(PathBuf, File)> {
        super::burrow::vet_destination(home, dest)?;
        if let Some(parent) = dest.parent() {
            super::burrow::mint_private_dirs_below(home, parent)?;
        }
        let twin = whizzler_depot::scratch_twin(dest);
        let file = super::burrow::sealed_scratch_file(&twin)?;
        self.items.push((twin.clone(), dest.to_path_buf()));
        Ok((twin, file))
    }

    /// Renames every twin onto its destination, in staging order; twins not yet
    /// renamed when one fails are removed on drop.
    pub(crate) fn commit(&mut self) -> io::Result<()> {
        while !self.items.is_empty() {
            let (twin, dest) = self.items.remove(0);
            if let Err(e) = swap_into_place(&twin, &dest) {
                let _ = std::fs::remove_file(&twin);
                return Err(io::Error::other(format!("cannot install {} ({e})", dest.display())));
            }
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for (twin, _) in &self.items {
            let _ = std::fs::remove_file(twin);
        }
    }
}

/// The toolchain a plugin goes with, and its `rustc -vV` banner (D10.9): a toolchain
/// named by `--toolchain` or the plugin's marker must be installed (rustup); without a
/// name, the rustup toolchain whose driver the plugin links; failing that, the `rustc`
/// on PATH, whose slot name comes from its banner.
fn plugin_toolchain(
    asked: Option<&str>,
    marker: Option<VersionMarker>,
    driver_tag: Option<&str>,
    source: &Path,
) -> Result<(String, String), lines::Said> {
    let named = asked.map(str::to_string).or_else(|| marker.as_ref().map(|mk| mk.toolchain.clone()));
    if let Some(name) = named {
        if installed_rustc(&name).is_none() {
            return Err(lines::toolchain_not_installed(&name));
        }
        let banner = compiler_banner(Some(&name), RUSTUP_ASK_SPAN).or_else(|| marker.map(|mk| mk.banner));
        return banner
            .map(|banner| (name.clone(), banner))
            .ok_or_else(|| lines::deploy_failed(&format!("cannot run rustc -vV for toolchain {name}")));
    }
    if let Some(name) = driver_tag.and_then(|t| toolchain_for_driver(t, RUSTUP_ASK_SPAN)) {
        let banner = compiler_banner(Some(&name), RUSTUP_ASK_SPAN)
            .ok_or_else(|| lines::deploy_failed(&format!("cannot run rustc -vV for toolchain {name}")))?;
        return Ok((name, banner));
    }
    let banner = compiler_banner(None, RUSTUP_ASK_SPAN).ok_or_else(|| lines::deploy_unknown_toolchain(source))?;
    if let Some(tag) = driver_tag
        && let Some(sysroot) = toolchain_sysroot(None, RUSTUP_ASK_SPAN)
        && !sysroot_driver_tags(&sysroot).iter().any(|t| t == tag)
    {
        let first = banner.lines().next().unwrap_or_default();
        return Err(lines::deploy_failed(&format!("{} was not built for the rustc on PATH ({first})", source.display())));
    }
    Ok((banner_slot(&banner), banner))
}

/// The slot of a toolchain nobody named: `rustc-<release>-<9 hex of the commit>` from
/// its `rustc -vV` banner, so it never collides with a rustup toolchain name.
pub fn banner_slot(banner: &str) -> String {
    let field = |key: &str| banner.lines().find_map(|l| l.strip_prefix(key)).map(str::trim);
    let release = field("release:")
        .or_else(|| banner.lines().next().and_then(|l| l.split_whitespace().nth(1)))
        .unwrap_or("unknown");
    let mut slot = format!("rustc-{release}");
    if let Some(hash) = field("commit-hash:").filter(|h| h.len() >= 9 && h.bytes().all(|b| b.is_ascii_hexdigit())) {
        slot.push('-');
        slot.push_str(&hash[..9]);
    }
    slot.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-') { c } else { '-' }).collect()
}

/// One plugin to install and where it goes.
struct PluginPlan {
    source: PathBuf,
    toolchain: String,
    banner: String,
    driver_tag: Option<String>,
    dest: PathBuf,
    slot_daemon: Option<(PathBuf, PathBuf)>,
    adapter_abi: Option<u32>,
}

/// Finds a built `libwhizzler_core.*` from `WHIZZLER_CORE_LIB`, alongside/above the
/// plugin(s), in a sibling workspace `target/{release,debug}/` (when deploying from
/// `v2/crates/wz-mir/target/{release,debug}/`), or alongside the running `whizzler` binary.
fn resolve_core_source(plugin_sources: &[PathBuf], here: &Path) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(crate::envplan::names::CORE_LIB)
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let leaf = core_lib_name();
    for plugin in plugin_sources {
        if let Some(dir) = plugin.parent() {
            let beside = dir.join(leaf);
            if beside.is_file() {
                return Some(beside);
            }
            if let Some(parent) = dir.parent() {
                let up = parent.join(leaf);
                if up.is_file() {
                    return Some(up);
                }
            }
            // Source checkout layout: `<repo>/v2/crates/wz-mir/target/<profile>/<plugin>`
            // pairs with `<repo>/target/<profile>/<core_lib>`.
            if let Some(profile) = dir.file_name()
                && dir.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("target")
                && let Some(repo_root) = dir.ancestors().nth(5)
            {
                let workspace_core = repo_root.join("target").join(profile).join(leaf);
                if workspace_core.is_file() {
                    return Some(workspace_core);
                }
            }
        }
    }
    let beside_here = here.join(leaf);
    if beside_here.is_file() {
        return Some(beside_here);
    }
    None
}

fn core_blake3_of(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = wz_runtime::hash::Blake3Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = io::Read::read(&mut file, &mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

fn read_source_core_abi(core_source: &Path) -> u32 {
    core_source
        .parent()
        .and_then(|dir| std::fs::read_to_string(dir.join(crate::toolfacts::plugin_file::CORE_MANIFEST_LEAF)).ok())
        .and_then(|text| CoreManifest::parse(&text))
        .map_or(DEFAULT_CORE_ABI_VERSION, |m| m.core_abi_version)
}

fn resolve_daemon_source(
    daemon_explicit: Option<&Path>,
    first_plugin_dir: Option<&Path>,
    here: &Path,
) -> PathBuf {
    if let Some(explicit) = daemon_explicit {
        return explicit.to_path_buf();
    }
    let mut probe_dirs = Vec::new();
    if let Some(dir) = first_plugin_dir {
        probe_dirs.push(dir);
    }
    if first_plugin_dir != Some(here) {
        probe_dirs.push(here);
    }
    let leaf = exe_leaf("whizzlerd-v2");
    for dir in &probe_dirs {
        let candidate = dir.join(&leaf);
        if candidate.is_file() {
            return candidate;
        }
    }
    here.join(leaf)
}

fn resolve_metal_tscc_source(here: &Path) -> Option<PathBuf> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return None;
    }
    let beside = here.join("metal-tscc");
    if beside.is_file() {
        return Some(beside);
    }
    // Source checkout layout: `<repo>/target/<profile>/whizzler` -> `<repo>/tools/metal-tscc/build/metal-tscc`.
    if here.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("target")
        && let Some(repo_root) = here.ancestors().nth(2)
    {
        let built = repo_root.join("tools/metal-tscc/build/metal-tscc");
        if built.is_file() {
            return Some(built);
        }
    }
    None
}

pub fn deploy_kit(ctx: &Ctx, m: &Matches) -> RunCode {
    let here = ctx.self_exe.parent().map(Path::to_path_buf).unwrap_or_else(|| ctx.cwd.clone());
    let absolute = |p: &std::ffi::OsStr| whizzler_depot::absolutise_cli_path(p, &ctx.cwd);

    // Sources.
    let explicit_plugins: Vec<PathBuf> = m.values("--plugin").into_iter().map(absolute).collect();
    let first_plugin_dir = explicit_plugins.first().and_then(|p| p.parent());
    let daemon_explicit = m.value("--whizzlerd").map(absolute);
    let daemon_source = resolve_daemon_source(daemon_explicit.as_deref(), first_plugin_dir, &here);
    let mut daemon_skip: Option<String> = None;
    if !daemon_source.is_file() {
        if daemon_explicit.is_some() {
            return ctx.voice.failure(&lines::deploy_missing_source("whizzlerd", &daemon_source, "--whizzlerd <FILE>"));
        }
        daemon_skip = Some(format!("{} does not exist", daemon_source.display()));
    }
    let plugin_sources = if explicit_plugins.is_empty() {
        let beside = here.join(v2_dylib_leaf());
        if beside.is_file() {
            vec![beside]
        } else if host_loads_plugin(host_triple()) {
            return ctx.voice.failure(&lines::deploy_missing_source("plugin", &beside, "--plugin <FILE>"));
        } else {
            Vec::new()
        }
    } else {
        for plugin in &explicit_plugins {
            if !plugin.is_file() {
                return ctx.voice.failure(&lines::deploy_missing_source("plugin", plugin, "--plugin <FILE>"));
            }
        }
        explicit_plugins
    };

    // Plan shared core library (when built alongside the plugin) and every plugin before
    // touching the home.
    let core_source = resolve_core_source(&plugin_sources, &here);
    let core_abi_version = core_source.as_deref().map(read_source_core_abi);
    let daemon_tag = daemon_skip.is_none().then(|| driver_tag_of(&daemon_source)).flatten();
    let backend = ctx.home.join(BACKEND_DIR);
    let daemon_leaf = exe_leaf("whizzlerd-v2");
    let mut plans: Vec<PluginPlan> = Vec::new();
    let mut default_taken = false;
    for source in &plugin_sources {
        let marker = read_vv_marker(source);
        let tag = driver_tag_of(source);
        let (toolchain, banner) = match plugin_toolchain(m.text("--toolchain"), marker, tag.as_deref(), source) {
            Ok(found) => found,
            Err(said) => return ctx.voice.failure(&said),
        };
        let matches_daemon = match (&daemon_tag, &tag) {
            (Some(d), Some(p)) => d == p,
            (None, _) => true,
            _ => false,
        };
        let is_default = matches_daemon && !default_taken;
        let dest = if is_default {
            default_taken = true;
            backend.join(v2_dylib_leaf())
        } else {
            backend.join(&toolchain).join(v2_dylib_leaf())
        };
        let slot_daemon = if !is_default {
            source
                .parent()
                .map(|dir| dir.join(&daemon_leaf))
                .filter(|p| p.is_file())
                .map(|src| (src, slot_whizzlerd_path(&ctx.home, &toolchain)))
        } else {
            None
        };
        let adapter_abi = read_adapter_manifest(source)
            .map(|am| am.core_abi_version)
            .or(core_abi_version);
        plans.push(PluginPlan {
            source: source.clone(),
            toolchain,
            banner,
            driver_tag: tag,
            dest,
            slot_daemon,
            adapter_abi,
        });
    }

    // Pre-flight every destination: nothing is written unless all of them pass.
    let bin_dir = kit_bin_dir(&ctx.home);
    let whizzler_dest = bin_dir.join(exe_leaf("whizzler"));
    let whizzler_cc_source = {
        let cand = here.join(exe_leaf("whizzler-cc"));
        cand.is_file().then_some(cand)
    };
    let whizzler_cc_dest = bin_dir.join(exe_leaf("whizzler-cc"));
    let metal_tscc_source = resolve_metal_tscc_source(&here);
    let metal_tscc_dest = bin_dir.join("metal-tscc");
    let daemon_dest = installed_whizzlerd(&ctx.home);
    let core_dest = core_lib_path(&ctx.home);
    let core_manifest_dest = core_manifest_path(&ctx.home);
    let mut dests = vec![ctx.home.join(KIT_LOCK_LEAF), whizzler_dest.clone()];
    if whizzler_cc_source.is_some() {
        dests.push(whizzler_cc_dest.clone());
    }
    if metal_tscc_source.is_some() {
        dests.push(metal_tscc_dest.clone());
    }
    if daemon_skip.is_none() {
        dests.push(daemon_dest.clone());
    }
    if core_source.is_some() {
        dests.push(core_dest.clone());
        dests.push(core_manifest_dest.clone());
    }
    for plan in &plans {
        dests.push(plan.dest.clone());
        dests.push(vv_marker_beside(&plan.dest));
        if plan.adapter_abi.is_some() {
            dests.push(adapter_manifest_beside(&plan.dest));
        }
        if let Some((_, slot_daemon_dest)) = &plan.slot_daemon {
            dests.push(slot_daemon_dest.clone());
        }
    }
    for dest in &dests {
        if let Err(e) = super::burrow::vet_destination(&ctx.home, dest) {
            return ctx.voice.failure(&lines::deploy_failed(&format!("cannot install {} ({e})", dest.display())));
        }
    }

    if let Err(e) = whizzler_depot::mint_owner_dirs(&ctx.home) {
        return ctx.voice.failure(&lines::deploy_failed(&format!("cannot create {} ({e})", ctx.home.display())));
    }
    let _hold = match hold_kit_lock(&ctx.home) {
        Ok(hold) => hold,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            return ctx.voice.failure(&lines::kit_busy(&ctx.home.join(KIT_LOCK_LEAF)));
        }
        Err(e) => return ctx.voice.failure(&lines::deploy_failed(&format!("cannot lock {} ({e})", ctx.home.display()))),
    };
    sweep_home_moved_aside_binaries(&ctx.home);

    // Stage every file as a temp twin inside its destination directory, then rename
    // them all into place; a staging failure leaves the installed files untouched.
    let mut staged = Staged::default();
    let staging = (|| -> io::Result<()> {
        let before_whizzler = staged.items.len();
        staged.copy(&ctx.home, &ctx.self_exe, &whizzler_dest, true)?;
        if let Some((twin, _)) = staged.items.get(before_whizzler) {
            adhoc_resign(twin);
        }
        if let Some(cc_src) = &whizzler_cc_source {
            let before_cc = staged.items.len();
            staged.copy(&ctx.home, cc_src, &whizzler_cc_dest, true)?;
            if let Some((twin, _)) = staged.items.get(before_cc) {
                adhoc_resign(twin);
            }
        }
        if let Some(mts_src) = &metal_tscc_source {
            let before_mts = staged.items.len();
            staged.copy(&ctx.home, mts_src, &metal_tscc_dest, true)?;
            if let Some((twin, _)) = staged.items.get(before_mts) {
                adhoc_resign(twin);
            }
        }
        if let Some(core_src) = &core_source {
            let before = staged.items.len();
            staged.copy(&ctx.home, core_src, &core_dest, false)?;
            let core_hash_target = if let Some((twin, _)) = staged.items.get(before) {
                adhoc_resign(twin);
                twin.as_path()
            } else {
                core_src.as_path()
            };
            let manifest = CoreManifest {
                core_abi_version: core_abi_version.unwrap_or(DEFAULT_CORE_ABI_VERSION),
                core_blake3: core_blake3_of(core_hash_target)?,
            };
            staged.text(&ctx.home, &manifest.render(), &core_manifest_dest)?;
        }
        for plan in &plans {
            let before = staged.items.len();
            staged.copy(&ctx.home, &plan.source, &plan.dest, false)?;
            if let Some((twin, _)) = staged.items.get(before) {
                adhoc_resign(twin);
            }
            staged.text(&ctx.home, &vv_marker_text(&plan.banner, &plan.toolchain)?, &vv_marker_beside(&plan.dest))?;
            if let Some(abi) = plan.adapter_abi {
                let am = AdapterManifest {
                    core_abi_version: abi,
                    toolchain: Some(plan.toolchain.clone()),
                    driver_tag: plan.driver_tag.clone(),
                };
                staged.text(&ctx.home, &am.render(), &adapter_manifest_beside(&plan.dest))?;
            }
            if let Some((slot_daemon_src, slot_daemon_dest)) = &plan.slot_daemon {
                let before_daemon = staged.items.len();
                staged.copy(&ctx.home, slot_daemon_src, slot_daemon_dest, true)?;
                if let Some((twin, _)) = staged.items.get(before_daemon) {
                    adhoc_resign(twin);
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = staging {
        return ctx.voice.failure(&lines::deploy_failed(&format!("cannot stage the install ({e})")));
    }
    if daemon_skip.is_none() {
        let before = staged.items.len();
        match staged.copy(&ctx.home, &daemon_source, &daemon_dest, true) {
            Ok(()) => {
                if let Some((twin, _)) = staged.items.get(before) {
                    adhoc_resign(twin);
                }
            }
            Err(e) => daemon_skip = Some(format!("cannot copy it to {} ({e})", daemon_dest.display())),
        }
    }
    if let Err(e) = staged.commit() {
        return ctx.voice.failure(&lines::deploy_failed(&e.to_string()));
    }

    let stamp = BuildStamp::of_this_build(&ctx.self_exe);
    ctx.voice.status_pair(lines::status_installed_whizzler(&stamp.version, &ctx.home));
    for plan in &plans {
        ctx.voice.status_pair(lines::status_installed_plugin(&plan.toolchain));
    }

    #[cfg(unix)]
    let metal_halted = crate::nativecc::metal_tscc::shutdown_daemons(&ctx.home);
    #[cfg(not(unix))]
    let metal_halted = 0;
    let halted = dismiss_crew(&ctx.home, HAIL_TIMEOUT) + metal_halted;
    if halted > 0 {
        ctx.voice.status_pair(lines::status_halted(halted));
    }
    sweep_home_moved_aside_binaries(&ctx.home);

    if daemon_skip.is_none()
        && let Err(why) = trial_launch(&daemon_dest, TRIAL_TIMEOUT)
    {
        let _ = std::fs::remove_file(&daemon_dest);
        daemon_skip = Some(why);
    }
    if let Some(why) = daemon_skip {
        ctx.voice.say_warn(&lines::whizzlerd_not_installed(&why));
    }

    if core_source.is_none()
        && !core_dest.is_file()
        && plans.iter().any(|p| plugin_requires_core_lib(&p.source))
    {
        ctx.voice.say_warn(&lines::core_lib_not_installed(core_lib_name()));
    }

    if !bin_dir_reachable(&bin_dir) {
        ctx.voice.say_warn(&lines::kit_path_warning(&bin_dir));
    }
    RunCode::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deploy_banner_slot_names_unnamed_toolchains() {
        let banner = "rustc 1.102.0-nightly (0123456789abcdef 2026-11-12)\nbinary: rustc\n\
                      commit-hash: 0123456789abcdef0123456789abcdef01234567\ncommit-date: 2026-11-12\n\
                      host: aarch64-apple-darwin\nrelease: 1.102.0-nightly\n";
        assert_eq!(banner_slot(banner), "rustc-1.102.0-nightly-012345678");
        assert_eq!(banner_slot("rustc 1.99.0 (abc 2026-01-01)\ncommit-hash: unknown\nrelease: 1.99.0\n"), "rustc-1.99.0");
        assert_eq!(banner_slot("rustc 1.99.0/x\n"), "rustc-1.99.0-x");
    }

    #[test]
    fn deploy_staging_commits_all_or_leaves_nothing() {
        let dir = super::super::burrow::scratch_den("stage");
        let src = dir.join("src");
        std::fs::write(&src, b"payload").unwrap();
        let home = dir.join("home");
        std::fs::create_dir_all(&home).unwrap();
        {
            let mut staged = Staged::default();
            staged.copy(&home, &src, &home.join("bin/a"), true).unwrap();
            staged.text(&home, "marker", &home.join("backend/m")).unwrap();
            assert!(!home.join("bin/a").exists(), "nothing in place before commit");
            // Dropped without commit: every twin is removed.
        }
        assert_eq!(std::fs::read_dir(home.join("bin")).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(home.join("backend")).unwrap().count(), 0);
        let mut staged = Staged::default();
        staged.copy(&home, &src, &home.join("bin/a"), true).unwrap();
        staged.text(&home, "marker", &home.join("backend/m")).unwrap();
        staged.commit().unwrap();
        assert_eq!(std::fs::read(home.join("bin/a")).unwrap(), b"payload");
        assert_eq!(std::fs::read_to_string(home.join("backend/m")).unwrap(), "marker");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = super::super::burrow::perm_bits;
            assert_eq!([mode(&home.join("backend/m")), mode(&home.join("bin/a"))], [0o600, 0o755]);
            // Pre-flight refuses a symlinked area, a group-writable directory, and a
            // directory where a file should go.
            std::os::unix::fs::symlink(&dir, home.join("lib")).unwrap();
            assert!(super::super::burrow::vet_destination(&home, &home.join("lib/x")).is_err());
            std::fs::set_permissions(home.join("bin"), std::fs::Permissions::from_mode(0o770)).unwrap();
            assert!(super::super::burrow::vet_destination(&home, &home.join("bin/a")).is_err());
            std::fs::set_permissions(home.join("bin"), std::fs::Permissions::from_mode(0o700)).unwrap();
            assert!(super::super::burrow::vet_destination(&home, &home.join("bin/a")).is_ok());
            assert!(super::super::burrow::vet_destination(&home, &home.join("backend")).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deploy_place_file_replaces_atomically_and_lock_is_exclusive() {
        let dir = super::super::burrow::scratch_den("deploy");
        let src = dir.join("src");
        std::fs::write(&src, b"new").unwrap();
        let dest = dir.join("bin/tool");
        place_file(&dir, &src, &dest, true).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"new");
        std::fs::write(&src, b"newer").unwrap();
        place_file(&dir, &src, &dest, true).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"newer");
        place_file(&dir, &dest, &dest, true).unwrap();
        let leftovers = std::fs::read_dir(dir.join("bin")).unwrap().count();
        assert_eq!(leftovers, 1, "no temp siblings left behind");

        #[cfg(unix)]
        {
            assert_eq!(super::super::burrow::perm_bits(&dir.join("bin")), 0o700);
            let elsewhere = dir.join("elsewhere");
            std::fs::create_dir_all(&elsewhere).unwrap();
            let other_home = dir.join("home2");
            std::fs::create_dir_all(&other_home).unwrap();
            std::os::unix::fs::symlink(&elsewhere, other_home.join("bin")).unwrap();
            assert!(place_file(&other_home, &src, &other_home.join("bin/tool"), true).is_err());
            assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0, "nothing written through the link");
        }
        let hold = hold_kit_lock(&dir).unwrap();
        #[cfg(unix)]
        assert_eq!(super::super::burrow::perm_bits(&dir.join(KIT_LOCK_LEAF)), 0o600);
        assert_eq!(hold_kit_lock(&dir).err().map(|e| e.kind()), Some(io::ErrorKind::WouldBlock));
        drop(hold);
        // A test thread that forks a child may briefly share the descriptor until exec.
        let mut again = hold_kit_lock(&dir);
        for _ in 0..50 {
            if again.is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            again = hold_kit_lock(&dir);
        }
        assert!(again.is_ok(), "{:?}", again.err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deploy_prefers_daemon_beside_explicit_plugin_over_here() {
        let dir = super::super::burrow::scratch_den("daemon-probe");
        let here = dir.join("installed-bin");
        let new_dir = dir.join("new-build");
        std::fs::create_dir_all(&here).unwrap();
        std::fs::create_dir_all(&new_dir).unwrap();
        let leaf = exe_leaf("whizzlerd-v2");
        let old_daemon = here.join(&leaf);
        let new_daemon = new_dir.join(&leaf);
        std::fs::write(&old_daemon, b"old").unwrap();
        std::fs::write(&new_daemon, b"new").unwrap();

        assert_eq!(resolve_daemon_source(None, Some(&new_dir), &here), new_daemon);
        assert_eq!(resolve_daemon_source(None, None, &here), old_daemon);
        let explicit = dir.join("custom-daemon");
        assert_eq!(resolve_daemon_source(Some(&explicit), Some(&new_dir), &here), explicit);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deploy_sweep_moved_aside_binaries_removes_stale_twins_and_ignores_locked_or_unrelated() {
        let dir = super::super::burrow::scratch_den("sweep-aside");
        let home = dir.join("home");
        super::super::burrow::plant_files(
            &home,
            &[
                ("bin/whizzler.exe", b"live"),
                ("bin/.wz~whizzler.exe.1001.0", b"stale1"),
                ("bin/.wz~whizzlerd-v2.exe.1001.1", b"stale2"),
                ("backend/rustc_codegen_whizzler_v2.dll", b"dll"),
                ("backend/.wz~rustc_codegen_whizzler_v2.dll.1001.2", b"stale-dll"),
                ("backend/nightly-2026/.wz~whizzlerd-v2.exe.1001.3", b"stale-slot"),
                ("backend/nightly-2026/keep.txt", b"keep"),
            ],
        );
        // A directory starting with `.wz~` must never be removed.
        let aside_dir = home.join("bin/.wz~subdir");
        std::fs::create_dir(&aside_dir).unwrap();

        #[cfg(windows)]
        let locked_path = home.join("bin/.wz~locked.exe.9999.0");
        #[cfg(windows)]
        let locked_handle = {
            use std::os::windows::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .share_mode(0)
                .open(&locked_path)
                .unwrap()
        };

        let removed = sweep_home_moved_aside_binaries(&home);
        assert_eq!(removed, 4, "all four unlocked stale .wz~* files must be swept");
        assert!(home.join("bin/whizzler.exe").is_file());
        assert!(home.join("backend/rustc_codegen_whizzler_v2.dll").is_file());
        assert!(home.join("backend/nightly-2026/keep.txt").is_file());
        assert!(aside_dir.is_dir(), "directories starting with .wz~ must be preserved");
        assert!(!home.join("bin/.wz~whizzler.exe.1001.0").exists());
        assert!(!home.join("bin/.wz~whizzlerd-v2.exe.1001.1").exists());
        assert!(!home.join("backend/.wz~rustc_codegen_whizzler_v2.dll.1001.2").exists());
        assert!(!home.join("backend/nightly-2026/.wz~whizzlerd-v2.exe.1001.3").exists());

        #[cfg(windows)]
        {
            assert!(locked_path.exists(), "still-locked .wz~* binary must be skipped cleanly");
            drop(locked_handle);
            assert_eq!(sweep_moved_aside_binaries(&home.join("bin")), 1);
            assert!(!locked_path.exists(), "unlocked .wz~* binary swept on subsequent run");
        }

        assert_eq!(sweep_moved_aside_binaries(&dir.join("missing")), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
