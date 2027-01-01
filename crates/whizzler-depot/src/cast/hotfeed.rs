//! What a fast edit (§3.10) must find unchanged since the last successful build,
//! read with the whole-tree restore's own collectors: the shaping print (the §11.8.2
//! key fields without Git), the units Cargo's listing names with their dep-info, the
//! build-script watches and feeds, and the environment the build read.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::inputs::{dep_info_paths, frozen_prefixes, gather_env_names};
use super::key::{cargo_config_files, config_arg_contents, portable_key, registry_class, shaping_env, ExeIdentity, RigProfile, KeyFacts};
use super::scriptfeeds::{collect_script_feed_paths, FeedScope};
use super::{env_of, ENV_CARGO_HOME, LOCK_LEAF};
use crate::fsguard::{open_unfollowed, read_capped};

/// Stands in for the Git `HEAD` field: fast edit compares working files directly.
const HOT_HEAD_TAG: &str = "fast-edit/k1";
const ARTIFACT_REASON: &str = "compiler-artifact";
const PATH_SOURCE_PREFIX: &str = "path+";
const DEP_INFO_LIMIT_BYTES: u64 = 64 << 20;

/// Foreground no-op seal result with settled `(InodeStamp, HexKey)` file digests so
/// subsequent post-build steps (`hotedit`, `mtime_guard`) avoid re-hashing workspace inputs.
pub struct NoopSealCapture {
    pub env_names: BTreeSet<String>,
    pub settled_digests: Vec<(crate::fsguard::InodeStamp, crate::hexkey::HexKey)>,
}

/// The inputs of the shaping print.
pub struct HotShapeFacts<'a> {
    pub cargo_words: &'a [OsString],
    pub cwd: &'a Path,
    pub tree_top: &'a Path,
    pub profile: &'a str,
    pub targets: &'a [String],
    pub compiler_banner: &'a str,
    pub setup_print: &'a str,
    /// The environment Cargo receives.
    pub handed_env: &'a [(OsString, OsString)],
    /// Files the build's flags name, as (spelling, content SHA).
    pub flag_files: &'a [(String, String)],
}

/// One hex print over everything the whole-tree key covers except Git: the lock file,
/// Cargo words and `--config` files, profile and targets, compiler banner and
/// configuration ID, whizzler itself, the build-shaping environment (registry
/// classes), every Cargo config layer, the files the flags name, and the host.
pub fn hot_shape_print(facts: &HotShapeFacts<'_>) -> String {
    let lookup = |name: &str| env_of(facts.handed_env, name);
    let cargo_home = lookup(ENV_CARGO_HOME)
        .map(PathBuf::from)
        .or_else(|| crate::whereabouts::user_home_with(&lookup).map(|h| h.join(".cargo")));
    let lock_bytes = std::fs::read(facts.tree_top.join(LOCK_LEAF)).unwrap_or_default();
    let rel_cwd = match facts.cwd.strip_prefix(facts.tree_top) {
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => facts.cwd.to_string_lossy().into_owned(),
    };
    let key = KeyFacts {
        head: HOT_HEAD_TAG,
        rel_cwd: &rel_cwd,
        lock_bytes: &lock_bytes,
        cargo_words: facts.cargo_words,
        config_args: config_arg_contents(facts.cargo_words, facts.cwd),
        profile: facts.profile,
        targets: facts.targets,
        compiler_banner: facts.compiler_banner,
        setup_print: facts.setup_print,
        exe: ExeIdentity::current(),
        shaping: shaping_env(facts.handed_env, &registry_class),
        cargo_configs: cargo_config_files(facts.cwd, facts.tree_top, cargo_home.as_deref()),
        flag_files: facts.flag_files,
        host: RigProfile::current(),
    };
    portable_key(&key).as_str().to_string()
}

/// What a listed unit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitRole {
    Lib,
    ProcMacro,
    Bin,
    Example,
    /// A test or bench harness (including a library's unit tests).
    Harness,
    BuildScript,
    Other,
}

/// One unit of Cargo's listing (`compiler-artifact`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedUnit {
    pub role: UnitRole,
    /// The target name.
    pub name: String,
    pub package_dir: PathBuf,
    /// A path package (a workspace member or a path dependency).
    pub local: bool,
    pub filenames: Vec<PathBuf>,
    pub executable: Option<PathBuf>,
    /// The unit's dep-info file, when it can be found next to its outputs.
    pub dep_info: Option<PathBuf>,
}

fn role_of(kinds: &[&str], test: bool) -> UnitRole {
    let has = |k: &str| kinds.contains(&k);
    if has("custom-build") {
        UnitRole::BuildScript
    } else if test || has("test") || has("bench") {
        UnitRole::Harness
    } else if has("proc-macro") {
        UnitRole::ProcMacro
    } else if has("bin") {
        UnitRole::Bin
    } else if has("example") {
        UnitRole::Example
    } else if ["lib", "rlib", "dylib", "cdylib", "staticlib"].iter().any(|k| has(k)) {
        UnitRole::Lib
    } else {
        UnitRole::Other
    }
}

/// The dep-info file of a unit: `<exe>.d` beside an uplifted executable, else
/// `<stem>.d` (without a `lib` prefix) beside the first output.
fn dep_info_beside(executable: Option<&Path>, filenames: &[PathBuf]) -> Option<PathBuf> {
    let is_file = |p: &Path| std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file());
    if let Some(exe) = executable {
        let stem = exe.file_stem()?.to_string_lossy().into_owned();
        let candidate = exe.with_file_name(format!("{stem}.d"));
        if is_file(&candidate) {
            return Some(candidate);
        }
    }
    for file in filenames {
        let stem = file.file_stem()?.to_string_lossy().into_owned();
        let dir = file.parent()?;
        let bare = stem.strip_prefix("lib").unwrap_or(&stem).to_string();
        for candidate in [bare, stem] {
            let path = dir.join(format!("{candidate}.d"));
            if is_file(&path) {
                return Some(path);
            }
        }
    }
    None
}

/// Every unit Cargo's listing names, in listing order.
pub fn listed_units(listing: &[u8]) -> Vec<ListedUnit> {
    let artifact_finder = memchr::memmem::Finder::new(ARTIFACT_REASON.as_bytes());
    let mut out = Vec::new();
    for line in listing.split(|b| *b == b'\n') {
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() || artifact_finder.find(trimmed).is_none() {
            continue;
        }
        let Ok(message) = serde_json::from_slice::<Value>(trimmed) else { continue };
        if message.get("reason").and_then(Value::as_str) != Some(ARTIFACT_REASON) {
            continue;
        }
        let Some(manifest) = message.get("manifest_path").and_then(Value::as_str) else { continue };
        let package_dir = Path::new(manifest).parent().map(Path::to_path_buf).unwrap_or_default();
        let local = message.get("package_id").and_then(Value::as_str).is_some_and(|id| id.starts_with(PATH_SOURCE_PREFIX));
        let target = message.get("target");
        let kinds: Vec<&str> = target
            .and_then(|t| t.get("kind"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let test = message.get("profile").and_then(|p| p.get("test")).and_then(Value::as_bool).unwrap_or(false);
        let name = target.and_then(|t| t.get("name")).and_then(Value::as_str).unwrap_or_default().to_string();
        let filenames: Vec<PathBuf> = message
            .get("filenames")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(PathBuf::from).collect())
            .unwrap_or_default();
        let executable = message.get("executable").and_then(Value::as_str).map(PathBuf::from);
        let dep_info = if local {
            dep_info_beside(executable.as_deref(), &filenames)
        } else {
            None
        };
        out.push(ListedUnit { role: role_of(&kinds, test), name, package_dir, local, filenames, executable, dep_info });
    }
    out
}

/// Per-harness metadata extracted from Cargo's JSON listing for direct test execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedHarness {
    pub exe: PathBuf,
    pub name: String,
    /// Primary Cargo target kind (`"lib"`, `"bin"`, `"test"`, `"example"`, `"bench"`).
    pub kind: String,
    pub src_path: Option<PathBuf>,
    pub package_dir: PathBuf,
    pub package_id: String,
    /// Whether this target uses Cargo's built-in test harness (`target.test == true`
    /// and `profile.test == true`). Custom harnesses (`harness = false`) are marked false.
    pub uses_builtin_harness: bool,
}

/// Build-script runtime metadata (`build-script-executed`) keyed by `package_id`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListedBuildScript {
    pub out_dir: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    pub linked_paths: Vec<PathBuf>,
}

/// Supplemental test-execution metadata parsed from Cargo's JSON listing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListedTestMeta {
    pub harnesses: Vec<ListedHarness>,
    pub has_doctests: bool,
    pub build_scripts: std::collections::BTreeMap<String, ListedBuildScript>,
}

/// Extracts runnable test harness metadata, doctest presence, and build-script
/// runtime env/link paths from Cargo's `--message-format=json` listing.
pub fn listed_test_metadata(listing: &[u8]) -> ListedTestMeta {
    let artifact_finder = memchr::memmem::Finder::new(ARTIFACT_REASON.as_bytes());
    let script_finder = memchr::memmem::Finder::new(b"build-script-executed");
    let mut meta = ListedTestMeta::default();

    for line in listing.split(|b| *b == b'\n') {
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() {
            continue;
        }
        let is_artifact = artifact_finder.find(trimmed).is_some();
        let is_script = !is_artifact && script_finder.find(trimmed).is_some();
        if !is_artifact && !is_script {
            continue;
        }
        let Ok(message) = serde_json::from_slice::<Value>(trimmed) else {
            continue;
        };
        match message.get("reason").and_then(Value::as_str) {
            Some("build-script-executed") => {
                let Some(pkg_id) = message.get("package_id").and_then(Value::as_str) else {
                    continue;
                };
                let mut entry = ListedBuildScript {
                    out_dir: message
                        .get("out_dir")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from),
                    ..ListedBuildScript::default()
                };
                if let Some(env_arr) = message.get("env").and_then(Value::as_array) {
                    for pair in env_arr {
                        if let Some(arr) = pair.as_array()
                            && let (Some(k), Some(v)) =
                                (arr.first().and_then(Value::as_str), arr.get(1).and_then(Value::as_str))
                        {
                            entry.env.push((k.to_string(), v.to_string()));
                        }
                    }
                }
                if let Some(paths) = message.get("linked_paths").and_then(Value::as_array) {
                    for p in paths.iter().filter_map(Value::as_str) {
                        // Strip Cargo's `native=`, `all=`, `dependency=`, `framework=` kind prefix.
                        let cleaned = match p.split_once('=') {
                            Some(("native" | "all" | "dependency" | "crate", rest)) => rest,
                            Some(("framework", _)) => continue,
                            _ => p,
                        };
                        if !cleaned.is_empty() {
                            entry.linked_paths.push(PathBuf::from(cleaned));
                        }
                    }
                }
                meta.build_scripts.insert(pkg_id.to_string(), entry);
            }
            Some(r) if r == ARTIFACT_REASON => {
                let local = message
                    .get("package_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.starts_with(PATH_SOURCE_PREFIX));
                if !local {
                    continue;
                }
                let pkg_id = message
                    .get("package_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let Some(manifest) = message.get("manifest_path").and_then(Value::as_str) else {
                    continue;
                };
                let package_dir = Path::new(manifest).parent().map(Path::to_path_buf).unwrap_or_default();
                let target = message.get("target");
                let kinds: Vec<&str> = target
                    .and_then(|t| t.get("kind"))
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let is_lib_like = kinds.iter().any(|k| matches!(*k, "lib" | "rlib" | "proc-macro"));
                if is_lib_like
                    && target.and_then(|t| t.get("doctest")).and_then(Value::as_bool).unwrap_or(false)
                {
                    meta.has_doctests = true;
                }
                let profile_test = message
                    .get("profile")
                    .and_then(|p| p.get("test"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !profile_test {
                    continue;
                }
                let Some(exe) = message.get("executable").and_then(Value::as_str).map(PathBuf::from) else {
                    continue;
                };
                let name = target
                    .and_then(|t| t.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let src_path = target
                    .and_then(|t| t.get("src_path"))
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let kind = if kinds.contains(&"test") {
                    "test"
                } else if kinds.contains(&"bench") {
                    "bench"
                } else if kinds.contains(&"example") {
                    "example"
                } else if kinds.contains(&"bin") {
                    "bin"
                } else {
                    "lib"
                }
                .to_string();
                let target_test = target.and_then(|t| t.get("test")).and_then(Value::as_bool).unwrap_or(true);
                meta.harnesses.push(ListedHarness {
                    exe,
                    name,
                    kind,
                    src_path,
                    package_dir,
                    package_id: pkg_id,
                    uses_builtin_harness: target_test,
                });
            }
            _ => {}
        }
    }
    meta
}

/// The right-hand side paths of a dep-info file, as written.
pub fn dep_info_inputs(path: &Path) -> Result<Vec<String>, String> {
    let bytes = open_unfollowed(path)
        .and_then(|mut f| read_capped(&mut f, DEP_INFO_LIMIT_BYTES))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(dep_info_paths(&String::from_utf8_lossy(&bytes)))
}

/// Every environment variable the build read (`# env-dep:` lines and
/// `rerun-if-env-changed`), below the profile directory.
pub fn build_env_names(shelf: &Path) -> Result<BTreeSet<String>, String> {
    gather_env_names(shelf)
}

/// `CARGO_HOME`'s registry and Git checkouts and the rustup toolchains (immutable inputs).
pub fn frozen_roots(handed_env: &[(OsString, OsString)]) -> Vec<PathBuf> {
    frozen_prefixes(&|name: &str| env_of(handed_env, name))
}

/// The files outside the work tree that build scripts name (link inputs, watched
/// paths, resolved libraries), discovered without hashing them.
pub fn script_link_feeds(listing: &[u8], tree_top: &Path, yard: &Path, skip_roots: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let scope = FeedScope::new(tree_top, yard, skip_roots);
    Ok(collect_script_feed_paths(listing, &scope)?.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testkit::scratch_dir as scratch;

    #[test]
    fn hotfeed_units_carry_roles_locality_and_dep_info() {
        let dir = scratch("units");
        let deps = dir.join("target/debug/deps");
        std::fs::create_dir_all(&deps).unwrap();
        std::fs::write(deps.join("core_lib-1a.d"), "x: src/lib.rs\n").unwrap();
        std::fs::write(dir.join("target/debug/app.d"), "x: src/main.rs\n").unwrap();
        let lib = deps.join("libcore_lib-1a.rlib");
        let app = dir.join("target/debug/app");
        let manifest = dir.join("core/Cargo.toml");
        let lines = [
            serde_json::json!({"reason": "compiler-artifact", "package_id": "path+file:///w/core#0.1.0", "manifest_path": manifest,
                "target": {"kind": ["lib"], "name": "core_lib"}, "profile": {"test": false}, "filenames": [lib], "executable": null}),
            serde_json::json!({"reason": "compiler-artifact", "package_id": "path+file:///w/app#0.1.0", "manifest_path": dir.join("Cargo.toml"),
                "target": {"kind": ["bin"], "name": "app"}, "profile": {"test": false}, "filenames": [app], "executable": app}),
            serde_json::json!({"reason": "compiler-artifact", "package_id": "registry+https://x#serde@1.0.0", "manifest_path": "/r/serde/Cargo.toml",
                "target": {"kind": ["lib"], "name": "serde"}, "profile": {"test": false}, "filenames": ["/r/libserde.rlib"], "executable": null}),
            serde_json::json!({"reason": "compiler-artifact", "package_id": "path+file:///w/core#0.1.0", "manifest_path": manifest,
                "target": {"kind": ["lib"], "name": "core_lib"}, "profile": {"test": true}, "filenames": [deps.join("core_lib-2b")], "executable": deps.join("core_lib-2b")}),
        ];
        let listing: Vec<u8> = lines.iter().flat_map(|l| format!("{l}\n").into_bytes()).chain(b"not json\n".to_vec()).collect();
        let units = listed_units(&listing);
        assert_eq!(units.len(), 4);
        assert_eq!((units[0].role, units[0].local, units[0].dep_info.clone()), (UnitRole::Lib, true, Some(deps.join("core_lib-1a.d"))));
        assert_eq!((units[1].role, units[1].dep_info.clone()), (UnitRole::Bin, Some(dir.join("target/debug/app.d"))));
        assert!(!units[2].local);
        assert_eq!(units[3].role, UnitRole::Harness, "a library's unit tests are a harness");
        assert_eq!(dep_info_inputs(&deps.join("core_lib-1a.d")).unwrap(), vec!["src/lib.rs".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hotfeed_shape_print_follows_shaping_env_configs_and_flag_files() {
        let dir = scratch("shape");
        std::fs::write(dir.join("Cargo.lock"), "lock\n").unwrap();
        let words = [OsString::from("build")];
        let env = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).chain([(OsString::from("CARGO_HOME"), dir.join("ch").into_os_string())]).collect()
        };
        let print = |handed: &[(OsString, OsString)], flag_files: &[(String, String)]| {
            hot_shape_print(&HotShapeFacts {
                cargo_words: &words,
                cwd: &dir,
                tree_top: &dir,
                profile: "dev",
                targets: &[],
                compiler_banner: "rustc x",
                setup_print: "cfg",
                handed_env: handed,
                flag_files,
            })
        };
        let base = print(&env(&[]), &[]);
        assert_eq!(base, print(&env(&[("RUST_LOG", "debug")]), &[]), "fixed exclusions stay out");
        assert_ne!(base, print(&env(&[("RUSTFLAGS", "--cfg gear")]), &[]));
        assert_ne!(base, print(&env(&[("CARGO_PROFILE_DEV_DEBUG", "0")]), &[]));
        assert_ne!(base, print(&env(&[]), &[("@flags".into(), "ab".into())]));
        std::fs::create_dir_all(dir.join(".cargo")).unwrap();
        std::fs::write(dir.join(".cargo/config.toml"), "[build]\n").unwrap();
        assert_ne!(base, print(&env(&[]), &[]), "a config layer counts");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
