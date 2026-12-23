//! Ruling f: the one helper for "where are this project's target dir and workspace
//! root". Resolves directly from `Cargo.toml` and Cargo config layers when unambiguous,
//! falling back to `cargo metadata --no-deps --format-version 1` with a timeout.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use toml_edit::{DocumentMut, Item};

use super::run::{find_program, run_bounded};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::envplan::user_child_env;
use crate::frontdesk::aliases::cargo_home_of;
use crate::frontdesk::plan::option_values;

/// How long `cargo metadata` may take.
pub const LAYOUT_PROBE_SPAN: Duration = Duration::from_secs(30);

const CONFIG_LEAVES: [&str; 2] = ["config.toml", "config"];

/// A project's target dir (`yard`) and workspace root (`tree_top`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CargoLayout {
    pub yard: PathBuf,
    pub tree_top: PathBuf,
}

/// None outside a Cargo project or on any failure.
pub fn cargo_layout(dir: &Path, toolchain: Option<&str>, timeout: Duration) -> Option<CargoLayout> {
    let env = user_child_env();
    cargo_layout_for_build(dir, dir, &[], &env, toolchain, timeout)
}

/// Resolves the Cargo layout for a build command, respecting `--manifest-path`,
/// `--target-dir`, `--config`, `CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR`, and
/// `.cargo/config[.toml]` layers directly before falling back to `cargo metadata`.
pub fn cargo_layout_for_build(
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    toolchain: Option<&str>,
    timeout: Duration,
) -> Option<CargoLayout> {
    match fast_cargo_layout(dir, cwd, words, env) {
        FastLayout::Resolved(layout) => Some(layout),
        FastLayout::NotAProject => None,
        FastLayout::Ambiguous => {
            let meta = cargo_metadata(dir, toolchain, timeout)?;
            layout_from_metadata(&meta)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum FastLayout {
    Resolved(CargoLayout),
    NotAProject,
    Ambiguous,
}

/// Strips a Windows verbatim prefix (`\\?\X:\...` -> `X:\...`,
/// `\\?\UNC\server\share\...` -> `\\server\share\...`). No-op on other platforms
/// and non-verbatim paths.
pub(crate) fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::path::Prefix;

        let mut comps = path.components();
        let Some(Component::Prefix(prefix)) = comps.next() else {
            return path;
        };
        let mut raw = match prefix.kind() {
            Prefix::VerbatimDisk(drive) => OsString::from(format!("{}:", drive as char)),
            Prefix::VerbatimUNC(server, share) => {
                let mut unc = OsString::from(r"\\");
                unc.push(server);
                unc.push(r"\");
                unc.push(share);
                unc
            }
            _ => return path,
        };
        if matches!(comps.clone().next(), Some(Component::RootDir)) {
            comps.next();
            raw.push(r"\");
        }
        let mut out = PathBuf::from(raw);
        for comp in comps {
            out.push(comp.as_os_str());
        }
        out
    }
    #[cfg(not(windows))]
    {
        path
    }
}

/// Canonicalizes `path` (or its longest existing ancestor when `path` does not exist yet)
/// and strips any Windows verbatim (`\\?\`) prefix. Resolves 8.3 short paths on Windows.
pub(crate) fn canonical_clean(path: &Path) -> PathBuf {
    if let Ok(real) = std::fs::canonicalize(path) {
        return strip_verbatim_prefix(real);
    }
    for anc in path.ancestors().skip(1) {
        if anc.as_os_str().is_empty() {
            break;
        }
        if let Ok(real) = std::fs::canonicalize(anc) {
            let base = strip_verbatim_prefix(real);
            return match path.strip_prefix(anc) {
                Ok(rest) if !rest.as_os_str().is_empty() => base.join(rest),
                _ => base,
            };
        }
    }
    strip_verbatim_prefix(path.to_path_buf())
}

/// Prefix check tolerant of Windows `\\?\` verbatim prefixes and 8.3 short vs long paths.
pub(crate) fn path_starts_with(path: &Path, base: &Path) -> bool {
    path.starts_with(base) || canonical_clean(path).starts_with(canonical_clean(base))
}

fn fast_cargo_layout(dir: &Path, cwd: &Path, words: &[OsString], env: &ConductorEnv) -> FastLayout {
    // Custom manifest filenames (anything other than Cargo.toml) defer to `cargo metadata`.
    if let Some(mp) = option_values(words, "--manifest-path", None).pop()
        && Path::new(&mp).file_name().and_then(|n| n.to_str()) != Some("Cargo.toml")
    {
        return FastLayout::Ambiguous;
    }

    let Ok(start_dir) = std::fs::canonicalize(dir).map(strip_verbatim_prefix) else {
        return FastLayout::NotAProject;
    };
    if !start_dir.is_dir() {
        return FastLayout::NotAProject;
    }

    let Some(manifest_dir) = start_dir.ancestors().find(|a| a.join("Cargo.toml").is_file()).map(Path::to_path_buf) else {
        return FastLayout::NotAProject;
    };

    let tree_top = match locate_tree_top(&manifest_dir) {
        Some(root) => strip_verbatim_prefix(root),
        None => return FastLayout::Ambiguous,
    };

    let canon_cwd = std::fs::canonicalize(cwd).map(strip_verbatim_prefix).unwrap_or_else(|_| strip_verbatim_prefix(cwd.to_path_buf()));
    let yard = match resolve_target_dir(&tree_top, &canon_cwd, words, env) {
        Some(yard) => strip_verbatim_prefix(yard),
        None => return FastLayout::Ambiguous,
    };

    FastLayout::Resolved(CargoLayout { yard, tree_top })
}

fn load_toml_doc(file: &Path) -> Option<DocumentMut> {
    let raw = std::fs::read_to_string(file).ok()?;
    raw.parse::<DocumentMut>().ok()
}

/// Resolves the workspace root for `leaf_dir`, returning `None` when ambiguous.
fn locate_tree_top(leaf_dir: &Path) -> Option<PathBuf> {
    let leaf_doc = load_toml_doc(&leaf_dir.join("Cargo.toml"))?;
    if leaf_doc.contains_key("workspace") {
        return Some(leaf_dir.to_path_buf());
    }
    let pkg_table = leaf_doc.get("package")?.as_table_like()?;
    if let Some(ws_item) = pkg_table.get("workspace") {
        let explicit_ws = ws_item.as_str()?;
        let resolved = strip_verbatim_prefix(std::fs::canonicalize(leaf_dir.join(explicit_ws)).ok()?);
        let parent_doc = load_toml_doc(&resolved.join("Cargo.toml"))?;
        return parent_doc.contains_key("workspace").then_some(resolved);
    }

    // Search parent directories for an enclosing `[workspace]` manifest.
    for ancestor in leaf_dir.ancestors().skip(1) {
        let toml_path = ancestor.join("Cargo.toml");
        if !toml_path.is_file() {
            continue;
        }
        let anc_doc = load_toml_doc(&toml_path)?;
        let Some(ws_item) = anc_doc.get("workspace") else {
            continue;
        };
        let rel_path = leaf_dir.strip_prefix(ancestor).ok()?;
        return match check_workspace_membership(ws_item, rel_path) {
            Membership::Excluded => Some(leaf_dir.to_path_buf()),
            Membership::Member => Some(ancestor.to_path_buf()),
            Membership::Ambiguous => None,
        };
    }

    Some(leaf_dir.to_path_buf())
}

enum Membership {
    Member,
    Excluded,
    Ambiguous,
}

fn check_workspace_membership(ws: &Item, rel: &Path) -> Membership {
    // Check `exclude` first.
    if let Some(excludes) = ws.get("exclude").and_then(Item::as_array) {
        for item in excludes.iter() {
            let Some(pat) = item.as_str() else {
                return Membership::Ambiguous;
            };
            match match_pattern(pat, rel, true) {
                PatternMatch::Matched => return Membership::Excluded,
                PatternMatch::NotMatched => {}
                PatternMatch::Ambiguous => return Membership::Ambiguous,
            }
        }
    }

    // Check `members`.
    let Some(members) = ws.get("members").and_then(Item::as_array) else {
        return Membership::Ambiguous;
    };
    let mut saw_ambiguous = false;
    for item in members.iter() {
        let Some(pat) = item.as_str() else {
            return Membership::Ambiguous;
        };
        match match_pattern(pat, rel, false) {
            PatternMatch::Matched => return Membership::Member,
            PatternMatch::NotMatched => {}
            PatternMatch::Ambiguous => saw_ambiguous = true,
        }
    }
    if saw_ambiguous {
        Membership::Ambiguous
    } else {
        // Not listed in `members` (could be an implicit path-dep member or a Cargo error):
        // defer to `cargo metadata` for exact semantics.
        Membership::Ambiguous
    }
}

enum PatternMatch {
    Matched,
    NotMatched,
    Ambiguous,
}

fn normalize_rel(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(c) => out.push(c),
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir | Component::Prefix(_) => out.push(comp.as_os_str()),
        }
    }
    out
}

/// Matches a workspace member/exclude pattern against `rel` (relative to workspace root).
/// Handles exact paths and single-level `<prefix>/*` (or `*`) globs; complex globs
/// return `PatternMatch::Ambiguous` to trigger the `cargo metadata` fallback.
fn match_pattern(raw_pat: &str, rel: &Path, match_prefix_dir: bool) -> PatternMatch {
    let pat = raw_pat.trim().trim_start_matches("./").trim_end_matches('/');
    if !pat.contains(['*', '?', '[']) {
        let pat_path = normalize_rel(Path::new(pat));
        let rel_norm = normalize_rel(rel);
        if rel_norm == pat_path || (match_prefix_dir && rel_norm.starts_with(&pat_path)) {
            return PatternMatch::Matched;
        }
        return PatternMatch::NotMatched;
    }
    if pat == "*" {
        let rel_norm = normalize_rel(rel);
        let count = rel_norm.components().count();
        if count == 1 || (match_prefix_dir && count >= 1) {
            return PatternMatch::Matched;
        }
        return PatternMatch::NotMatched;
    }
    if let Some(prefix) = pat.strip_suffix("/*")
        && !prefix.contains(['*', '?', '['])
    {
        let prefix_path = normalize_rel(Path::new(prefix));
        let rel_norm = normalize_rel(rel);
        if let Ok(rest) = rel_norm.strip_prefix(&prefix_path) {
            let count = rest.components().count();
            if count == 1 || (match_prefix_dir && count >= 1) {
                return PatternMatch::Matched;
            }
        }
        return PatternMatch::NotMatched;
    }
    PatternMatch::Ambiguous
}

enum TargetDirEntry<'a> {
    Absent,
    Value(&'a str),
    Invalid,
}

fn target_dir_in(doc: &DocumentMut) -> TargetDirEntry<'_> {
    match doc.get("build").and_then(|b| b.get("target-dir")) {
        None => TargetDirEntry::Absent,
        Some(item) => match item.as_str() {
            Some(s) => TargetDirEntry::Value(s),
            None => TargetDirEntry::Invalid,
        },
    }
}

fn resolve_target_dir(tree_top: &Path, canon_cwd: &Path, words: &[OsString], env: &ConductorEnv) -> Option<PathBuf> {
    // 1. CLI `--target-dir`
    if let Some(td) = option_values(words, "--target-dir", None).pop() {
        return Some(resolve_path_against(canon_cwd, Path::new(&td)));
    }
    // 2. `CARGO_TARGET_DIR`
    if let Some(td) = env.present_value(names::CARGO_TARGET_DIR) {
        return Some(resolve_path_against(canon_cwd, Path::new(td)));
    }
    // 3. `--config` CLI flags (higher priority than `CARGO_BUILD_TARGET_DIR`; later overrides earlier)
    let config_args = option_values(words, "--config", None);
    for value in config_args.into_iter().rev() {
        let file = resolve_path_against(canon_cwd, Path::new(&value));
        let (doc, base_dir) = if file.is_file() {
            let doc = load_toml_doc(&file)?;
            // Cargo `ConfigRelativePath` for a config file resolves relative to its
            // grandparent directory (the parent of `.cargo/config.toml`).
            let grandparent = file.parent().and_then(Path::parent);
            (doc, grandparent)
        } else {
            let doc = value.parse::<DocumentMut>().ok()?;
            (doc, Some(canon_cwd))
        };
        match target_dir_in(&doc) {
            TargetDirEntry::Value(td) => {
                let td_path = Path::new(td);
                if td_path.is_absolute() {
                    return Some(normalize_abs_or_rel(td_path));
                }
                let base = base_dir?;
                return Some(resolve_path_against(base, td_path));
            }
            TargetDirEntry::Invalid => return None,
            TargetDirEntry::Absent => {}
        }
    }
    // 4. `CARGO_BUILD_TARGET_DIR`
    if let Some(td) = env.present_value(names::CARGO_BUILD_TARGET_DIR) {
        return Some(resolve_path_against(canon_cwd, Path::new(td)));
    }
    // 5. `.cargo/config.toml` / `.cargo/config` walking up from `cwd`
    for anc in canon_cwd.ancestors() {
        for leaf in CONFIG_LEAVES {
            let cfg = anc.join(".cargo").join(leaf);
            if cfg.is_file() {
                let doc = load_toml_doc(&cfg)?;
                match target_dir_in(&doc) {
                    TargetDirEntry::Value(td) => return Some(resolve_path_against(anc, Path::new(td))),
                    TargetDirEntry::Invalid => return None,
                    TargetDirEntry::Absent => {}
                }
            }
        }
    }
    // 6. `$CARGO_HOME/config.toml` / `$CARGO_HOME/config`
    if let Some(home) = cargo_home_of(env) {
        for leaf in CONFIG_LEAVES {
            let cfg = home.join(leaf);
            if cfg.is_file() {
                let doc = load_toml_doc(&cfg)?;
                match target_dir_in(&doc) {
                    TargetDirEntry::Value(td) => {
                        let td_path = Path::new(td);
                        if td_path.is_absolute() {
                            return Some(normalize_abs_or_rel(td_path));
                        }
                        let base = home.parent()?;
                        return Some(resolve_path_against(base, td_path));
                    }
                    TargetDirEntry::Invalid => return None,
                    TargetDirEntry::Absent => {}
                }
            }
        }
    }
    // 7. Default `<workspace_root>/target`
    Some(tree_top.join("target"))
}

fn resolve_path_against(base: &Path, path: &Path) -> PathBuf {
    let joined = if path.is_absolute() { path.to_path_buf() } else { base.join(path) };
    normalize_abs_or_rel(&joined)
}

fn normalize_abs_or_rel(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(comp.as_os_str()),
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The parsed `cargo metadata --no-deps --format-version 1` of `dir`.
/// Cargo is `WHIZZLER_PIN_CARGO`, else `cargo` on `PATH`, with `+toolchain` as `RUSTUP_TOOLCHAIN`.
pub fn cargo_metadata(dir: &Path, toolchain: Option<&str>, timeout: Duration) -> Option<serde_json::Value> {
    let mut env = user_child_env();
    let cargo = env
        .present_value(names::PIN_CARGO)
        .map(PathBuf::from)
        .or_else(|| find_program("cargo"))
        .unwrap_or_else(|| PathBuf::from("cargo"));
    if let Some(name) = toolchain {
        env.set(names::RUSTUP_TOOLCHAIN, name);
    }
    let mut cmd = Command::new(cargo);
    cmd.args(["metadata", "--no-deps", "--format-version", "1"]).current_dir(dir);
    env.apply(&mut cmd);
    let out = run_bounded(&mut cmd, timeout).ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

/// `target_directory` and `workspace_root` of a metadata document.
pub fn layout_from_metadata(meta: &serde_json::Value) -> Option<CargoLayout> {
    let yard = meta.get("target_directory")?.as_str()?;
    let tree_top = meta.get("workspace_root")?.as_str()?;
    Some(CargoLayout { yard: PathBuf::from(yard), tree_top: PathBuf::from(tree_top) })
}

/// The manifest directories of the workspace members (for `live`'s watcher).
pub fn member_homes(meta: &serde_json::Value) -> Vec<PathBuf> {
    meta.get("packages")
        .and_then(|p| p.as_array())
        .map(|packages| {
            packages
                .iter()
                .filter_map(|p| p.get("manifest_path")?.as_str())
                .filter_map(|m| Path::new(m).parent().map(Path::to_path_buf))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cargo_layout_reads_target_dir_and_workspace_root() {
        let meta = serde_json::json!({
            "target_directory": "/w/target",
            "workspace_root": "/w",
            "packages": [{"manifest_path": "/w/app/Cargo.toml"}, {"manifest_path": "/w/lib/Cargo.toml"}]
        });
        let layout = layout_from_metadata(&meta).unwrap();
        assert_eq!(layout.yard, PathBuf::from("/w/target"));
        assert_eq!(layout.tree_top, PathBuf::from("/w"));
        assert_eq!(member_homes(&meta), vec![PathBuf::from("/w/app"), PathBuf::from("/w/lib")]);
        assert_eq!(layout_from_metadata(&serde_json::json!({})), None);
    }

    #[test]
    fn cargo_layout_is_none_outside_a_project() {
        let dir = std::env::temp_dir().join(format!("wz-layout-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(cargo_layout(&dir, None, LAYOUT_PROBE_SPAN), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_cargo_layout_resolves_standalone_workspace_member_excluded_and_target_dirs() {
        let base = crate::chores::burrow::scratch_den("fast-layout");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/Cargo.toml", b"[workspace]\nmembers = [\"crates/*\", \"app\"]\nexclude = [\"crates/excluded\"]\n"),
                ("ws/crates/foo/Cargo.toml", b"[package]\nname = \"foo\"\nversion = \"0.1.0\"\n"),
                ("ws/crates/excluded/Cargo.toml", b"[package]\nname = \"excluded\"\nversion = \"0.1.0\"\n"),
                ("ws/app/Cargo.toml", b"[package]\nname = \"app\"\nversion = \"0.1.0\"\n"),
                ("solo/Cargo.toml", b"[package]\nname = \"solo\"\nversion = \"0.1.0\"\n"),
                ("solo/.cargo/config.toml", b"[build]\ntarget-dir = \"custom-target\"\n"),
                ("ambig/Cargo.toml", b"[workspace]\nmembers = [\"a/**/b\"]\n"),
                ("ambig/a/x/b/Cargo.toml", b"[package]\nname = \"b\"\nversion = \"0.1.0\"\n"),
            ],
        );
        let canon_base = strip_verbatim_prefix(std::fs::canonicalize(&base).unwrap());
        let empty_env = ConductorEnv::seeded_with([]);

        // Workspace member via glob (`crates/*`)
        assert_eq!(
            fast_cargo_layout(&base.join("ws/crates/foo"), &base.join("ws/crates/foo"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("ws/target"),
                tree_top: canon_base.join("ws"),
            })
        );

        // Excluded sub-crate resolves to itself
        assert_eq!(
            fast_cargo_layout(&base.join("ws/crates/excluded"), &base.join("ws/crates/excluded"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("ws/crates/excluded/target"),
                tree_top: canon_base.join("ws/crates/excluded"),
            })
        );

        // `.cargo/config.toml` `[build] target-dir`
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/custom-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // `CARGO_TARGET_DIR` overrides `.cargo/config.toml`
        let env_td = ConductorEnv::seeded_with([(OsString::from(names::CARGO_TARGET_DIR), OsString::from("env-target"))]);
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &[], &env_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/env-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // `--target-dir` overrides `CARGO_TARGET_DIR`
        let cli_words = vec![OsString::from("--target-dir"), OsString::from("cli-target")];
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &cli_words, &env_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/cli-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // Complex `**` glob returns Ambiguous (triggers `cargo metadata` fallback)
        assert_eq!(
            fast_cargo_layout(&base.join("ambig/a/x/b"), &base.join("ambig/a/x/b"), &[], &empty_env),
            FastLayout::Ambiguous
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn fast_cargo_layout_config_precedence_relative_bases_and_hardening() {
        let base = crate::chores::burrow::scratch_den("fast-layout-prec");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("proj/Cargo.toml", b"[package]\nname = \"proj\"\nversion = \"0.1.0\"\n"),
                ("proj/sub/cfg.toml", b"[build]\ntarget-dir = \"from-file\"\n"),
                ("home/cargo/config.toml", b"[build]\ntarget-dir = \"from-home\"\n"),
                ("bad_ws/Cargo.toml", b"[package]\nname = \"bad\"\nversion = \"0.1.0\"\nworkspace = 123\n"),
                ("bad_td/Cargo.toml", b"[package]\nname = \"badtd\"\nversion = \"0.1.0\"\n"),
                ("bad_td/.cargo/config.toml", b"[build]\ntarget-dir = 42\n"),
            ],
        );
        let canon_base = strip_verbatim_prefix(std::fs::canonicalize(&base).unwrap());
        let proj = base.join("proj");

        // `--config` beats `CARGO_BUILD_TARGET_DIR` (inline resolves against cwd).
        let env_build_td = ConductorEnv::seeded_with([
            (OsString::from(names::CARGO_BUILD_TARGET_DIR), OsString::from("from-build-env")),
            (OsString::from(names::CARGO_HOME), canon_base.join("home/cargo").into_os_string()),
        ]);
        let inline_cfg = vec![OsString::from("--config"), OsString::from("build.target-dir=\"from-inline\"")];
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &inline_cfg, &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-inline"),
                tree_top: canon_base.join("proj"),
            })
        );

        // `--config <file>` resolves relative `build.target-dir` against file's grandparent (`proj`).
        let file_cfg = vec![OsString::from("--config"), OsString::from("sub/cfg.toml")];
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &file_cfg, &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-file"),
                tree_top: canon_base.join("proj"),
            })
        );

        // Without `--config`, `CARGO_BUILD_TARGET_DIR` beats `$CARGO_HOME/config.toml`.
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &[], &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-build-env"),
                tree_top: canon_base.join("proj"),
            })
        );

        // `$CARGO_HOME/config.toml` resolves relative `build.target-dir` against `CARGO_HOME.parent()`.
        let env_home_only = ConductorEnv::seeded_with([(OsString::from(names::CARGO_HOME), canon_base.join("home/cargo").into_os_string())]);
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &[], &env_home_only),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("home/from-home"),
                tree_top: canon_base.join("proj"),
            })
        );

        // Non-string `package.workspace` and non-string `build.target-dir` return Ambiguous.
        let empty_env = ConductorEnv::seeded_with([]);
        assert_eq!(fast_cargo_layout(&base.join("bad_ws"), &base.join("bad_ws"), &[], &empty_env), FastLayout::Ambiguous);
        assert_eq!(fast_cargo_layout(&base.join("bad_td"), &base.join("bad_td"), &[], &empty_env), FastLayout::Ambiguous);

        // `normalize_abs_or_rel` never pops `RootDir` on `/..`.
        assert_eq!(normalize_abs_or_rel(Path::new("/../../tmp/x")), PathBuf::from("/tmp/x"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(windows)]
    #[test]
    fn windows_strip_verbatim_and_metadata_consistency() {
        let cases = [
            (r"\\?\D:\Repos\whizzler", r"D:\Repos\whizzler"),
            (r"\\?\D:\", r"D:\"),
            (r"\\?\UNC\server\share\dir\file.rs", r"\\server\share\dir\file.rs"),
            (r"\\?\UNC\server\share\", r"\\server\share\"),
            (r"D:\plain\path", r"D:\plain\path"),
        ];
        for (input, wanted) in cases {
            assert_eq!(strip_verbatim_prefix(PathBuf::from(input)), PathBuf::from(wanted), "input={input}");
        }

        let base = crate::chores::burrow::scratch_den("fast-layout-win-meta");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/Cargo.toml", b"[workspace]\nmembers = [\"app\"]\n"),
                ("ws/app/Cargo.toml", b"[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
                ("ws/app/src/main.rs", b"fn main() {}\n"),
            ],
        );
        let app_dir = base.join("ws/app");
        let empty_env = ConductorEnv::seeded_with([]);
        let FastLayout::Resolved(fast) = fast_cargo_layout(&app_dir, &app_dir, &[], &empty_env) else {
            panic!("expected fast_cargo_layout to resolve");
        };
        assert!(!fast.tree_top.to_string_lossy().starts_with(r"\\?\"), "tree_top kept verbatim prefix: {:?}", fast.tree_top);
        assert!(!fast.yard.to_string_lossy().starts_with(r"\\?\"), "yard kept verbatim prefix: {:?}", fast.yard);

        if let Some(meta) = cargo_metadata(&app_dir, None, LAYOUT_PROBE_SPAN).and_then(|m| layout_from_metadata(&m)) {
            assert_eq!(canonical_clean(&fast.tree_top), canonical_clean(&meta.tree_top));
            assert_eq!(canonical_clean(&fast.yard), canonical_clean(&meta.yard));
        }

        // Non-existent child under an existing directory still resolves 8.3/verbatim ancestors.
        let missing = base.join("ws/target/debug/deps");
        assert!(path_starts_with(&missing, &fast.yard));
        assert!(path_starts_with(&app_dir, &fast.tree_top));

        let _ = std::fs::remove_dir_all(&base);
    }
}
