//! Choosing the toolchain (§2.6, §4.2).
//!
//! Order: `WHIZZLER_PIN_RUSTC`, then `+toolchain`, then `RUSTUP_TOOLCHAIN`, then the
//! nearest `rust-toolchain` / `rust-toolchain.toml` from the working directory up,
//! then the toolchain the plugin's marker names (when installed), then the `rustc`
//! on `PATH`. A floating selector (`stable`, `nightly`, `beta`) becomes the plugin's
//! pinned toolchain when that one is installed and of the same channel.

use std::cell::OnceCell;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::banner::{banner_facts, banner_of};
use super::ToolchainPick;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::Ctx;
use crate::toolfacts::plugin_file::{read_vv_marker, VersionMarker};
use crate::toolfacts::run::{exe_leaf, find_on_path, find_program, run_bounded};
use crate::toolfacts::rustup::{list_toolchains, sysroot_bin, InstalledToolchain, RUSTUP_ASK_SPAN};
use crate::toolfacts::host_triple;
use crate::voice::lines::{self, Said};

/// Whether answers may be written to the caches under `$WHIZZLER_HOME/cache/`
/// (`checkup` never writes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Remember {
    Yes,
    No,
}

/// The legacy file is looked at before the TOML one, as rustup does.
const TOOLCHAIN_FILE_LEAVES: [&str; 2] = ["rust-toolchain", "rust-toolchain.toml"];
const TOOLCHAIN_FILE_LIMIT_BYTES: u64 = 64 << 10;
const FLOATING_CHANNELS: [&str; 3] = ["stable", "nightly", "beta"];
const SOURCE_FILE: &str = "rust-toolchain file";
const SOURCE_MARKER: &str = "plugin marker";
const SOURCE_PATH_RUSTC: &str = "default";
const RUSTUP_TOOLCHAINS_DIR: &str = "toolchains";

/// A requested toolchain: a rustup name, or a toolchain directory (`path = …`, or an
/// absolute `RUSTUP_TOOLCHAIN`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Want {
    Named(String),
    Dir(PathBuf),
}

struct Wish {
    want: Want,
    source: String,
}

/// The nearest toolchain file from `cwd` upward, with what it asks for (`None` when unreadable).
pub(super) fn toolchain_file_near(cwd: &Path) -> Option<(PathBuf, Option<Want>)> {
    for dir in cwd.ancestors() {
        for leaf in TOOLCHAIN_FILE_LEAVES {
            let path = dir.join(leaf);
            let Ok(meta) = std::fs::metadata(&path) else { continue };
            if !meta.is_file() {
                continue;
            }
            let want = (meta.len() <= TOOLCHAIN_FILE_LIMIT_BYTES)
                .then(|| std::fs::read_to_string(&path).ok())
                .flatten()
                .and_then(|text| file_wish(&path, &text));
            return Some((path, want));
        }
    }
    None
}

/// What a toolchain file asks for: TOML `[toolchain] channel` or `path` (relative to
/// the file's directory), or the legacy one-line name.
pub(super) fn file_wish(path: &Path, text: &str) -> Option<Want> {
    let toml_shaped = path.extension().is_some_and(|e| e == "toml") || text.trim_start().starts_with('[');
    if !toml_shaped {
        let name = text.lines().map(str::trim).find(|l| !l.is_empty())?;
        return Some(Want::Named(name.to_string()));
    }
    let doc = text.parse::<toml_edit::DocumentMut>().ok()?;
    let table = doc.get("toolchain")?;
    if let Some(dir) = table.get("path").and_then(|v| v.as_str()).filter(|v| !v.trim().is_empty()) {
        let base = path.parent().unwrap_or(Path::new("."));
        return Some(Want::Dir(base.join(dir.trim())));
    }
    let channel = table.get("channel").and_then(|v| v.as_str()).map(str::trim).filter(|v| !v.is_empty())?;
    Some(Want::Named(channel.to_string()))
}

/// The plugin's pinned toolchain when it should replace the request: a floating
/// selector of the same channel, or no request at all, and the pinned one installed.
pub(super) fn marker_steer(asked: Option<&str>, marker: Option<&str>, installed: &dyn Fn(&str) -> bool) -> Option<String> {
    let marker = marker?;
    let fits = match asked {
        None => true,
        Some(word) if FLOATING_CHANNELS.contains(&word) => {
            let same_channel = marker.strip_prefix(word).is_some_and(|rest| rest.is_empty() || rest.starts_with('-'));
            same_channel || (word == "stable" && marker.starts_with(|c: char| c.is_ascii_digit()))
        }
        Some(_) => false,
    };
    (fits && installed(marker)).then(|| marker.to_string())
}

/// True when rustup's listed name is `wanted`, or `wanted` with this host's suffix.
pub(super) fn listed_as(listed: &str, wanted: &str, host: &str) -> bool {
    listed == wanted || listed.strip_prefix(wanted).and_then(|rest| rest.strip_prefix('-')) == Some(host)
}

/// rustup's installed toolchains: its toolchains directory first (no process), else
/// `rustup toolchain list -v`, asked at most once.
struct Shelf {
    toolchains_dir: Option<PathBuf>,
    listed: OnceCell<Vec<InstalledToolchain>>,
}

impl Shelf {
    fn of(env: &ConductorEnv) -> Shelf {
        let rustup_home = env.present_value(names::RUSTUP_HOME).map(PathBuf::from).or_else(|| {
            env.present_value(names::USER_HOME).or_else(|| env.present_value(names::USERPROFILE)).map(|h| PathBuf::from(h).join(".rustup"))
        });
        Shelf { toolchains_dir: rustup_home.map(|h| h.join(RUSTUP_TOOLCHAINS_DIR)), listed: OnceCell::new() }
    }

    fn unpacked(&self, name: &str) -> Option<InstalledToolchain> {
        self.toolchains_dir.as_deref().and_then(|dir| unpacked_toolchain(dir, name, host_triple()))
    }

    fn holding(&self, name: &str) -> Option<InstalledToolchain> {
        if let Some(found) = self.unpacked(name) {
            return Some(found);
        }
        let listed = self.listed.get_or_init(|| list_toolchains(RUSTUP_ASK_SPAN));
        listed.iter().find(|tc| listed_as(&tc.name, name, host_triple())).cloned()
    }
}

/// The toolchain `name` (or `name-<host>`) in rustup's toolchains directory, when its
/// rustc is there: what `rustup toolchain list -v` would print for it.
pub(super) fn unpacked_toolchain(toolchains: &Path, name: &str, host: &str) -> Option<InstalledToolchain> {
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return None;
    }
    [name.to_string(), format!("{name}-{host}")].into_iter().find_map(|leaf| {
        let dir = toolchains.join(&leaf);
        sysroot_bin(&dir).join(exe_leaf("rustc")).is_file().then_some(InstalledToolchain { name: leaf, dir: Some(dir) })
    })
}

pub(super) fn resolve(ctx: &Ctx, env: &ConductorEnv, plugin: Option<&Path>, remember: Remember) -> Result<ToolchainPick, Said> {
    let file_hit = toolchain_file_near(&ctx.cwd);
    let toolchain_file = file_hit.as_ref().map(|(path, _)| path.clone());
    let mut pick = match &ctx.knobs.pin_rustc {
        Some(pin) => pinned(ctx, env, pin, remember)?,
        None => chosen(ctx, env, plugin, file_hit.and_then(|(_, want)| want), remember)?,
    };
    pick.toolchain_file = toolchain_file;
    Ok(pick)
}

/// True when `chosen` actually needs to read the plugin's `.rustc-version` marker.
fn pick_reads_marker(word: Option<&str>, rustup_here: bool) -> bool {
    rustup_here && word.is_none_or(|w| FLOATING_CHANNELS.contains(&w))
}

/// Fast path when a named toolchain is requested, `rustup` is present on `env`'s
/// `PATH`, and the toolchain is already unpacked under `$RUSTUP_HOME/toolchains/`,
/// avoiding a `rustup toolchain list -v` subprocess.
fn fast_named_pick(
    wish: Option<&(String, String)>,
    marker_once: &OnceCell<Option<VersionMarker>>,
    plugin: Option<&Path>,
    shelf: &Shelf,
    env: &ConductorEnv,
) -> Option<(String, String, InstalledToolchain)> {
    let (word, source) = wish?;
    find_on_path("rustup", env.get(names::PATH), env.get(names::PATHEXT))?;
    if !FLOATING_CHANNELS.contains(&word.as_str()) {
        let listed = shelf.unpacked(word)?;
        return Some((word.clone(), source.clone(), listed));
    }
    if let Some(marker) = marker_once
        .get_or_init(|| plugin.and_then(read_vv_marker))
        .as_ref()
        .map(|m| m.toolchain.as_str())
    {
        let same_channel = marker.strip_prefix(word.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('-'));
        let fits = same_channel || (word == "stable" && marker.starts_with(|c: char| c.is_ascii_digit()));
        if fits {
            let listed = shelf.unpacked(marker)?;
            return Some((marker.to_string(), format!("{source} via {SOURCE_MARKER}"), listed));
        }
    }
    let listed = shelf.unpacked(word)?;
    Some((word.clone(), source.clone(), listed))
}

fn chosen(ctx: &Ctx, env: &ConductorEnv, plugin: Option<&Path>, file_want: Option<Want>, remember: Remember) -> Result<ToolchainPick, Said> {
    let wish = match wish_of(ctx, env, file_want) {
        Some(Wish { want: Want::Dir(dir), source }) => return dir_toolchain(ctx, env, &dir, source, remember),
        Some(Wish { want: Want::Named(word), source }) => Some((word, source)),
        None => None,
    };
    let shelf = Shelf::of(env);
    let marker_once: OnceCell<Option<VersionMarker>> = OnceCell::new();
    let (name, source, listed) = if let Some(hit) = fast_named_pick(wish.as_ref(), &marker_once, plugin, &shelf, env) {
        hit
    } else {
        let rustup_here = find_on_path("rustup", env.get(names::PATH), env.get(names::PATHEXT)).or_else(|| find_program("rustup")).is_some();
        let installed = |name: &str| rustup_here && shelf.holding(name).is_some();
        let (name, source) = match wish {
            Some((word, source)) => {
                let marker = pick_reads_marker(Some(&word), rustup_here)
                    .then(|| marker_once.get_or_init(|| plugin.and_then(read_vv_marker)).as_ref().map(|m| m.toolchain.as_str()))
                    .flatten();
                match marker_steer(Some(&word), marker, &installed) {
                    Some(pinned) => (pinned, format!("{source} via {SOURCE_MARKER}")),
                    None if !rustup_here && !source.starts_with('+') => return from_path_rustc(ctx, env, SOURCE_PATH_RUSTC.to_string(), remember),
                    None => (word, source),
                }
            }
            None => {
                let marker = pick_reads_marker(None, rustup_here)
                    .then(|| marker_once.get_or_init(|| plugin.and_then(read_vv_marker)).as_ref().map(|m| m.toolchain.as_str()))
                    .flatten();
                match marker_steer(None, marker, &installed) {
                    Some(pinned) => (pinned, SOURCE_MARKER.to_string()),
                    None => return from_path_rustc(ctx, env, SOURCE_PATH_RUSTC.to_string(), remember),
                }
            }
        };
        if !rustup_here {
            return Err(lines::toolchain_unusable(&name, "rustup is not installed, so a named toolchain cannot be found"));
        }
        let Some(listed) = shelf.holding(&name) else {
            return Err(lines::toolchain_unusable(&name, &format!("it is not installed (rustup toolchain install {name})")));
        };
        (name, source, listed)
    };
    let mut named_env = env.clone();
    named_env.set(names::RUSTUP_TOOLCHAIN, &name);
    let sysroot = match listed.dir {
        Some(dir) => dir,
        None => {
            let proxy = find_on_path("rustc", env.get(names::PATH), env.get(names::PATHEXT)).unwrap_or_else(|| PathBuf::from("rustc"));
            sysroot_answer(&proxy, &named_env, &ctx.cwd).ok_or_else(|| lines::toolchain_unusable(&name, "rustc --print sysroot did not answer"))?
        }
    };
    let rustc = sysroot_bin(&sysroot).join(exe_leaf("rustc"));
    if !rustc.is_file() {
        return Err(lines::toolchain_unusable(&name, &format!("{} does not exist", rustc.display())));
    }
    assemble(ctx, &named_env, Some(name), source, rustc, sysroot, remember)
}

fn wish_of(ctx: &Ctx, env: &ConductorEnv, file_want: Option<Want>) -> Option<Wish> {
    if let Some(word) = ctx.toolchain_arg.as_deref().map(str::trim).filter(|w| !w.is_empty()) {
        return Some(Wish { want: Want::Named(word.to_string()), source: format!("+{word}") });
    }
    if let Some(word) = env.text(names::RUSTUP_TOOLCHAIN).map(str::trim).filter(|w| !w.is_empty()) {
        let dir = Path::new(word);
        let want = if dir.is_absolute() && dir.is_dir() { Want::Dir(dir.to_path_buf()) } else { Want::Named(word.to_string()) };
        return Some(Wish { want, source: names::RUSTUP_TOOLCHAIN.to_string() });
    }
    file_want.map(|want| Wish { want, source: SOURCE_FILE.to_string() })
}

fn dir_toolchain(ctx: &Ctx, env: &ConductorEnv, dir: &Path, source: String, remember: Remember) -> Result<ToolchainPick, Said> {
    let what = dir.display().to_string();
    let rustc = sysroot_bin(dir).join(exe_leaf("rustc"));
    if !rustc.is_file() {
        return Err(lines::toolchain_unusable(&what, &format!("{} does not exist", rustc.display())));
    }
    let mut dir_env = env.clone();
    dir_env.set(names::RUSTUP_TOOLCHAIN, dir.as_os_str());
    let sysroot = sysroot_answer(&rustc, &dir_env, &ctx.cwd).unwrap_or_else(|| dir.to_path_buf());
    assemble(ctx, &dir_env, Some(what), source, rustc, sysroot, remember)
}

fn resolve_sysroot_rustc(fallback: PathBuf, sysroot: &Path) -> PathBuf {
    let real = sysroot_bin(sysroot).join(exe_leaf("rustc"));
    if real.is_file() { real } else { fallback }
}

fn from_path_rustc(ctx: &Ctx, env: &ConductorEnv, source: String, remember: Remember) -> Result<ToolchainPick, Said> {
    let Some(on_path) = find_on_path("rustc", env.get(names::PATH), env.get(names::PATHEXT)) else {
        return Err(lines::toolchain_unusable("rustc", "there is no rustc on PATH"));
    };
    let sysroot = sysroot_answer(&on_path, env, &ctx.cwd)
        .ok_or_else(|| lines::toolchain_unusable(&on_path.display().to_string(), "rustc --print sysroot did not answer"))?;
    let rustc = resolve_sysroot_rustc(on_path, &sysroot);
    let rustup_dir = sysroot.parent().and_then(Path::file_name).is_some_and(|leaf| leaf == RUSTUP_TOOLCHAINS_DIR);
    let name = rustup_dir.then(|| sysroot.file_name().map(|leaf| leaf.to_string_lossy().into_owned())).flatten();
    let mut named_env = env.clone();
    if let Some(name) = &name {
        named_env.set(names::RUSTUP_TOOLCHAIN, name);
    }
    assemble(ctx, &named_env, name, source, rustc, sysroot, remember)
}

fn pinned(ctx: &Ctx, env: &ConductorEnv, pin: &Path, remember: Remember) -> Result<ToolchainPick, Said> {
    let what = pin.display().to_string();
    if !pin.is_file() {
        return Err(lines::toolchain_unusable(&what, "the file does not exist"));
    }
    let sysroot = sysroot_answer(pin, env, &ctx.cwd).ok_or_else(|| lines::toolchain_unusable(&what, "rustc --print sysroot did not answer"))?;
    assemble(ctx, env, None, names::PIN_RUSTC.to_string(), pin.to_path_buf(), sysroot, remember)
}

/// `<rustc> --print sysroot`, bounded, run from `cwd`.
fn sysroot_answer(rustc: &Path, env: &ConductorEnv, cwd: &Path) -> Option<PathBuf> {
    let mut cmd = Command::new(rustc);
    cmd.args(["--print", "sysroot"]);
    env.apply(&mut cmd);
    if cwd.is_dir() {
        cmd.current_dir(cwd);
    }
    let out = run_bounded(&mut cmd, RUSTUP_ASK_SPAN).ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !text.is_empty()).then(|| PathBuf::from(text))
}

/// Fills in cargo, rustdoc and the `-vV` facts for a chosen rustc.
fn assemble(
    ctx: &Ctx,
    env: &ConductorEnv,
    name: Option<String>,
    source: String,
    rustc: PathBuf,
    sysroot: PathBuf,
    remember: Remember,
) -> Result<ToolchainPick, Said> {
    let what = name.clone().unwrap_or_else(|| rustc.display().to_string());
    let compiler_banner =
        banner_of(&rustc, env, &ctx.home, remember).ok_or_else(|| lines::toolchain_unusable(&what, "rustc -vV did not answer"))?;
    let super::banner::BannerFacts { release, commit, host, nightly } =
        banner_facts(&compiler_banner).ok_or_else(|| lines::toolchain_unusable(&what, "rustc -vV gave no release"))?;
    let beside = |stem: &str| {
        let path = sysroot_bin(&sysroot).join(exe_leaf(stem));
        if path.is_file() {
            path
        } else {
            find_on_path(stem, env.get(names::PATH), env.get(names::PATHEXT)).unwrap_or_else(|| PathBuf::from(exe_leaf(stem)))
        }
    };
    let cargo = ctx.knobs.pin_cargo.clone().unwrap_or_else(|| beside("cargo"));
    let rustdoc = beside("rustdoc");
    // A file-named toolchain is recorded by the caller.
    let toolchain_file = None;
    Ok(ToolchainPick { name, source, compiler_banner, release, commit, host, nightly, rustc, cargo, rustdoc, sysroot, toolchain_file })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let base = if cfg!(unix) { PathBuf::from("/tmp/partB-tc/scratch") } else { std::env::temp_dir().join("partB-tc").join("scratch") };
        crate::chores::burrow::scratch_den_in(&base, tag)
    }

    #[test]
    fn file_wish_reads_legacy_one_line_name() {
        let want = file_wish(Path::new("/p/rust-toolchain"), "\n  nightly-2026-11-13  \n");
        assert_eq!(want, Some(Want::Named("nightly-2026-11-13".into())));
    }

    #[test]
    fn file_wish_reads_toml_channel() {
        let text = "[toolchain]\nchannel = \"1.92.0\"\ncomponents = [\"rustfmt\"]\n";
        assert_eq!(file_wish(Path::new("/p/rust-toolchain.toml"), text), Some(Want::Named("1.92.0".into())));
    }

    #[test]
    fn file_wish_resolves_toml_path_against_the_file_directory() {
        let text = "[toolchain]\npath = \"tools/rust\"\n";
        assert_eq!(file_wish(Path::new("/p/rust-toolchain.toml"), text), Some(Want::Dir(PathBuf::from("/p/tools/rust"))));
    }

    #[test]
    fn file_wish_accepts_toml_inside_the_legacy_file_name() {
        let text = "[toolchain]\nchannel = \"beta\"\n";
        assert_eq!(file_wish(Path::new("/p/rust-toolchain"), text), Some(Want::Named("beta".into())));
    }

    #[test]
    fn file_wish_rejects_toml_without_a_toolchain() {
        assert_eq!(file_wish(Path::new("/p/rust-toolchain.toml"), "[other]\nx = 1\n"), None);
        assert_eq!(file_wish(Path::new("/p/rust-toolchain.toml"), "not = [toml"), None);
        assert_eq!(file_wish(Path::new("/p/rust-toolchain"), "  \n"), None);
    }

    #[test]
    fn toolchain_file_near_finds_the_nearest_and_prefers_the_legacy_name() {
        let root = scratch("near");
        let deep = root.join("a/b");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(root.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"stable\"\n").unwrap();
        let (path, want) = toolchain_file_near(&deep).unwrap();
        assert_eq!(path, root.join("rust-toolchain.toml"));
        assert_eq!(want, Some(Want::Named("stable".into())));
        std::fs::write(root.join("a/rust-toolchain.toml"), "[toolchain]\nchannel = \"beta\"\n").unwrap();
        std::fs::write(root.join("a/rust-toolchain"), "nightly\n").unwrap();
        let (path, want) = toolchain_file_near(&deep).unwrap();
        assert_eq!(path, root.join("a/rust-toolchain"));
        assert_eq!(want, Some(Want::Named("nightly".into())));
    }

    #[test]
    fn pick_reads_marker_skips_exact_channels_and_missing_rustup() {
        assert!(pick_reads_marker(None, true));
        assert!(pick_reads_marker(Some("stable"), true));
        assert!(pick_reads_marker(Some("nightly"), true));
        assert!(pick_reads_marker(Some("beta"), true));
        assert!(!pick_reads_marker(Some("1.92.0"), true));
        assert!(!pick_reads_marker(Some("nightly-2026-11-13"), true));
        assert!(!pick_reads_marker(None, false));
        assert!(!pick_reads_marker(Some("nightly"), false));
    }

    #[test]
    fn marker_steer_replaces_a_floating_selector_of_the_same_channel() {
        let all = |_: &str| true;
        assert_eq!(marker_steer(Some("nightly"), Some("nightly-2026-11-13"), &all).as_deref(), Some("nightly-2026-11-13"));
        assert_eq!(marker_steer(Some("stable"), Some("1.92.0"), &all).as_deref(), Some("1.92.0"));
        assert_eq!(marker_steer(Some("beta"), Some("beta-2026-11-01"), &all).as_deref(), Some("beta-2026-11-01"));
    }

    #[test]
    fn marker_steer_keeps_other_channels_and_exact_names() {
        let all = |_: &str| true;
        assert_eq!(marker_steer(Some("stable"), Some("nightly-2026-11-13"), &all), None);
        assert_eq!(marker_steer(Some("nightly"), Some("nightlyish"), &all), None);
        assert_eq!(marker_steer(Some("1.91.0"), Some("1.92.0"), &all), None);
        assert_eq!(marker_steer(Some("nightly"), None, &all), None);
    }

    #[test]
    fn marker_steer_needs_the_pinned_toolchain_installed() {
        let none = |_: &str| false;
        assert_eq!(marker_steer(Some("nightly"), Some("nightly-2026-11-13"), &none), None);
        assert_eq!(marker_steer(None, Some("nightly-2026-11-13"), &none), None);
        let all = |_: &str| true;
        assert_eq!(marker_steer(None, Some("nightly-2026-11-13"), &all).as_deref(), Some("nightly-2026-11-13"));
    }

    #[test]
    fn unpacked_toolchains_are_found_without_asking_rustup() {
        let dir = scratch("unpacked");
        let rustc = sysroot_bin(&dir.join("nightly-2026-11-13-aarch64-apple-darwin")).join(exe_leaf("rustc"));
        std::fs::create_dir_all(rustc.parent().unwrap()).unwrap();
        std::fs::write(&rustc, b"").unwrap();
        std::fs::create_dir_all(dir.join("half-installed")).unwrap();
        let host = "aarch64-apple-darwin";
        let found = unpacked_toolchain(&dir, "nightly-2026-11-13", host).expect("host-suffixed name");
        assert_eq!(found.name, "nightly-2026-11-13-aarch64-apple-darwin");
        assert_eq!(found.dir.as_deref(), Some(dir.join("nightly-2026-11-13-aarch64-apple-darwin").as_path()));
        assert!(unpacked_toolchain(&dir, "nightly-2026-11-13-aarch64-apple-darwin", host).is_some(), "full name");
        assert!(unpacked_toolchain(&dir, "half-installed", host).is_none(), "no rustc: ask rustup");
        assert!(unpacked_toolchain(&dir, "stable", host).is_none());
        assert!(unpacked_toolchain(&dir, "../x", host).is_none());
    }

    #[test]
    fn listed_as_matches_exact_or_host_suffixed_names_only() {
        let host = "aarch64-apple-darwin";
        assert!(listed_as("nightly-2026-11-13", "nightly-2026-11-13", host));
        assert!(listed_as("stable-aarch64-apple-darwin", "stable", host));
        assert!(!listed_as("nightly-2026-11-13-aarch64-apple-darwin", "nightly", host));
        assert!(!listed_as("stable-x86_64-apple-darwin", "stable", host));
    }

    #[test]
    fn resolve_sysroot_rustc_prefers_real_sysroot_binary_over_proxy() {
        let dir = scratch("sysroot-rustc");
        let proxy = dir.join(".cargo/bin").join(exe_leaf("rustc"));
        let sysroot = dir.join("sysroot");
        let real = sysroot_bin(&sysroot).join(exe_leaf("rustc"));
        assert_eq!(resolve_sysroot_rustc(proxy.clone(), &sysroot), proxy);
        std::fs::create_dir_all(real.parent().unwrap()).unwrap();
        std::fs::write(&real, b"").unwrap();
        assert_eq!(resolve_sysroot_rustc(proxy, &sysroot), real);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_named_pick_requires_rustup_on_env_path_and_resolves_unpacked_toolchain() {
        let dir = scratch("fast-pick");
        let host = host_triple();
        let exact = format!("nightly-2026-11-13-{host}");
        let rustc = sysroot_bin(&dir.join(&exact)).join(exe_leaf("rustc"));
        std::fs::create_dir_all(rustc.parent().unwrap()).unwrap();
        std::fs::write(&rustc, b"").unwrap();
        let shelf = Shelf { toolchains_dir: Some(dir.clone()), listed: OnceCell::new() };

        let bin_dir = dir.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let fake_rustup = bin_dir.join(exe_leaf("rustup"));
        std::fs::write(&fake_rustup, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fake_rustup, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let env_with_rustup = ConductorEnv::seeded_with([(names::PATH.into(), bin_dir.clone().into_os_string())]);
        let env_without_rustup = ConductorEnv::seeded_with([(names::PATH.into(), dir.join("empty-bin").into_os_string())]);

        // Without `rustup` on `env`'s `PATH`, fast_named_pick must decline so callers fail
        // closed on `+toolchain` or stay on hermetic PATH `rustc`.
        let wish = ("nightly-2026-11-13".to_string(), "+nightly-2026-11-13".to_string());
        assert!(fast_named_pick(Some(&wish), &OnceCell::new(), None, &shelf, &env_without_rustup).is_none());

        // Exact named wish resolves directly from `$RUSTUP_HOME/toolchains` when `rustup` is on PATH.
        let (name, source, tc) = fast_named_pick(Some(&wish), &OnceCell::new(), None, &shelf, &env_with_rustup).expect("fast hit");
        assert_eq!(name, "nightly-2026-11-13");
        assert_eq!(source, "+nightly-2026-11-13");
        assert_eq!(tc.name, exact);

        // Floating wish with matching plugin marker steers directly to the unpacked pinned toolchain.
        let plugin = dir.join("plugin.dylib");
        crate::toolfacts::plugin_file::write_vv_marker(&plugin, "rustc 1.99.0-nightly\n", "nightly-2026-11-13").unwrap();
        let float_wish = ("nightly".to_string(), "rust-toolchain file".to_string());
        assert!(fast_named_pick(Some(&float_wish), &OnceCell::new(), Some(&plugin), &shelf, &env_without_rustup).is_none());
        let marker_cell = OnceCell::new();
        let (name, source, tc) = fast_named_pick(Some(&float_wish), &marker_cell, Some(&plugin), &shelf, &env_with_rustup).expect("steered hit");
        assert_eq!(name, "nightly-2026-11-13");
        assert_eq!(source, "rust-toolchain file via plugin marker");
        assert_eq!(tc.name, exact);
        assert!(marker_cell.get().is_some(), "floating wish populates shared marker cell");

        // Uninstalled exact name returns None so caller falls back to rustup check.
        let missing = ("1.70.0".to_string(), "+1.70.0".to_string());
        assert!(fast_named_pick(Some(&missing), &OnceCell::new(), None, &shelf, &env_with_rustup).is_none());
        // No wish returns None (leaves PATH rustc / marker-only behavior unchanged).
        assert!(fast_named_pick(None, &OnceCell::new(), Some(&plugin), &shelf, &env_with_rustup).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
