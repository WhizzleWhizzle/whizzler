//! Planning a build (§2.6, §4.2): reading the Cargo words, profiles and the LTO
//! mapping, and handing the depot and the codegen policy to every child.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// Target-selection flags that leave the library out unless `--lib` or `--all-targets` is given.
const NON_LIB_SELECTORS: [&str; 8] = ["--bin", "--bins", "--example", "--examples", "--test", "--tests", "--bench", "--benches"];

/// §4.2: whether this command publishes an rlib (Cargo copies a selected package's library
/// rlib into the profile directory, where code outside whizzler may link it). Read from the
/// manifests; anything unclear counts as publishing, since the eager answer is always safe.
pub fn hands_out_rlib(sub: &str, words: &[OsString], project: &Path) -> bool {
    if sub != "build" && sub != "rustc" {
        return false;
    }
    let only_others = NON_LIB_SELECTORS.iter().any(|f| has_flag(words, &[f]) || words.iter().any(|w| w.to_string_lossy().starts_with(&format!("{f}="))));
    if only_others && !has_flag(words, &["--lib", "--all-targets"]) {
        return false;
    }
    let Some(root) = load_cargo_toml(project) else { return false };
    let picked: Vec<String> = option_values(words, "--package", Some("-p"))
        .into_iter()
        .map(|p| p.split('@').next().unwrap_or_default().to_string())
        .collect();
    let everything = has_flag(words, &["--workspace", "--all"]);
    let has_package = root.get("package").is_some();
    let mut dirs = Vec::new();
    if has_package {
        dirs.push(project.to_path_buf());
    }
    if everything || !picked.is_empty() || !has_package {
        let key = if !everything && picked.is_empty() && root.get("workspace").and_then(|w| w.get("default-members")).is_some() {
            "default-members"
        } else {
            "members"
        };
        let entries = root.get("workspace").and_then(|w| w.get(key)).and_then(|m| m.as_array());
        for entry in entries.into_iter().flatten() {
            let Some(entry) = entry.as_str() else { return true };
            match expand_member(project, entry) {
                Some(found) => dirs.extend(found),
                None => return true,
            }
        }
    }
    dirs.iter().any(|dir| match load_cargo_toml(dir) {
        None => true,
        Some(doc) => {
            let name = doc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()).unwrap_or_default();
            (picked.is_empty() || picked.iter().any(|p| p == name)) && library_is_rlib(&doc, dir)
        }
    })
}

fn load_cargo_toml(dir: &Path) -> Option<toml_edit::DocumentMut> {
    std::fs::read_to_string(dir.join("Cargo.toml")).ok()?.parse().ok()
}

/// A member entry: a plain path, or `<dir>/*`; other patterns are `None` (unclear).
fn expand_member(project: &Path, entry: &str) -> Option<Vec<PathBuf>> {
    if !entry.contains(['*', '?', '[']) {
        return Some(vec![project.join(entry)]);
    }
    let parent = entry.strip_suffix("/*")?;
    if parent.contains(['*', '?', '[']) {
        return None;
    }
    let listing = std::fs::read_dir(project.join(parent)).ok()?;
    Some(listing.flatten().map(|e| e.path()).filter(|p| p.join("Cargo.toml").is_file()).collect())
}

/// The package has a library target whose crate types include `lib` or `rlib`.
fn library_is_rlib(doc: &toml_edit::DocumentMut, dir: &Path) -> bool {
    let lib = doc.get("lib");
    let auto_off = doc.get("package").and_then(|p| p.get("autolib")).and_then(|v| v.as_bool()) == Some(false);
    let present = lib.is_some() || (!auto_off && dir.join("src/lib.rs").is_file());
    if !present {
        return false;
    }
    let types = lib.and_then(|l| l.get("crate-type").or_else(|| l.get("crate_type"))).and_then(|t| t.as_array());
    match types {
        None => true,
        Some(types) => types.iter().any(|t| matches!(t.as_str(), Some("lib" | "rlib"))),
    }
}

/// The value of a Cargo option (`--opt v` or `--opt=v`), every occurrence before `--`.
pub fn option_values(words: &[OsString], long: &str, short: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = words.iter();
    while let Some(word) = it.next() {
        let Some(text) = word.to_str() else { continue };
        if text == "--" {
            break;
        }
        if text == long || short.is_some_and(|s| s == text) {
            if let Some(v) = it.next().and_then(|v| v.to_str()) {
                out.push(v.to_string());
            }
        } else if let Some(v) = text.strip_prefix(long).and_then(|r| r.strip_prefix('=')) {
            out.push(v.to_string());
        } else if let Some(v) = short.and_then(|s| text.strip_prefix(s)).filter(|v| !v.is_empty() && !text.starts_with("--")) {
            out.push(v.trim_start_matches('=').to_string());
        }
    }
    out
}

/// True when a flag appears before `--`.
pub fn has_flag(words: &[OsString], flags: &[&str]) -> bool {
    words.iter().map(|w| w.as_os_str()).take_while(|w| *w != OsStr::new("--")).any(|w| flags.iter().any(|f| w == OsStr::new(f)))
}

/// True for compile-only `cargo test --no-run` invocations: `--no-run` is present
/// before any `--`, `--doc` is absent before any `--`, and there is no `--`
/// test-runner argument separator.
pub fn is_no_run_test_build(words: &[OsString]) -> bool {
    !words.iter().any(|w| w == OsStr::new("--"))
        && has_flag(words, &["--no-run"])
        && !has_flag(words, &["--doc"])
}

/// §4.2: the `WHIZZLER_LAZY_LIBS` value to export when the user did not set one.
///
/// Unwinding-sensitive targets and projects carrying a whole-library fallback note
/// stay fully eager (`"0"`). When a build publishes a library `.rlib`, only primary
/// package `.rlib`s need eager native code (`"deps"`), keeping transitive dependencies
/// lazy.
pub fn lazy_libs_policy(unwinding_target: bool, noted: bool, published: bool) -> Option<&'static str> {
    if unwinding_target || noted {
        Some("0")
    } else if published {
        Some("deps")
    } else {
        None
    }
}

/// Whether a build should enable `WHIZZLER_DEV_LAZY=1` by default.
///
/// Eager `-O0` (with fast register allocation and zero-label debug offsets) beats
/// automatic lazy mode across all tiers, cuts disk footprint, and avoids lazy
/// re-materialization overhead. Explicit `--on-demand` and user `WHIZZLER_DEV_LAZY=1`
/// opt-ins are handled separately by the front end.
#[allow(clippy::too_many_arguments)]
pub fn default_dev_lazy(
    _is_v2_engine: bool,
    _has_plugin: bool,
    _codegen_class: bool,
    _release: bool,
    _user_dev_lazy: bool,
    _user_lazy_libs: bool,
    _publishes_rlib: bool,
    _wasm_target: bool,
    _wholelib_noted: bool,
) -> bool {
    false
}

/// The Cargo profile of a command.
pub fn profile_of(subcommand: &str, words: &[OsString]) -> String {
    if let Some(p) = option_values(words, "--profile", None).pop() {
        return p;
    }
    if has_flag(words, &["--release", "-r"]) {
        return "release".into();
    }
    if subcommand == "install" && !has_flag(words, &["--debug"]) {
        return "release".into();
    }
    match subcommand {
        "test" | "t" => "test".into(),
        "bench" => "bench".into(),
        _ => "dev".into(),
    }
}

/// The directory a profile builds into.
pub fn profile_folder(profile: &str) -> &str {
    // Cargo's built-in profiles share two folders; a custom profile gets its own.
    const BUILTIN_FOLDERS: [(&str, &str); 4] = [("dev", "debug"), ("test", "debug"), ("release", "release"), ("bench", "release")];
    BUILTIN_FOLDERS.iter().find(|(name, _)| *name == profile).map_or(profile, |&(_, folder)| folder)
}

/// The `--target` values.
pub fn targets_of(words: &[OsString]) -> Vec<String> {
    option_values(words, "--target", None)
}

pub fn jobs_given(words: &[OsString]) -> bool {
    !option_values(words, "--jobs", Some("-j")).is_empty()
}

pub fn quiet_of(words: &[OsString]) -> bool {
    has_flag(words, &["-q", "--quiet"])
}

/// Where Cargo looks for the project: `--manifest-path`'s directory, else `-C <dir>`, else cwd.
pub fn manifest_home(words: &[OsString], cwd: &Path) -> PathBuf {
    if let Some(manifest) = option_values(words, "--manifest-path", None).pop() {
        let path = cwd.join(manifest);
        return path.parent().map(Path::to_path_buf).unwrap_or_else(|| cwd.to_path_buf());
    }
    match option_values(words, "-C", None).pop() {
        Some(dir) => cwd.join(dir),
        None => cwd.to_path_buf(),
    }
}

/// Inserts `-j N` before `--` (Cargo's own words stay in order).
pub fn with_jobs(words: &[OsString], jobs: u32) -> Vec<OsString> {
    let at = words.iter().position(|w| w == "--").unwrap_or(words.len());
    let mut out = words[..at].to_vec();
    out.push(OsString::from("-j"));
    out.push(OsString::from(jobs.to_string()));
    out.extend_from_slice(&words[at..]);
    out
}

/// A profile's `lto` setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtoSetting {
    Unset,
    Thin,
    Fat,
    Off,
}

fn lto_from_text(value: &str) -> LtoSetting {
    match value.trim().trim_matches('"') {
        "thin" => LtoSetting::Thin,
        "true" | "fat" => LtoSetting::Fat,
        "false" | "off" | "no" => LtoSetting::Off,
        _ => LtoSetting::Unset,
    }
}

/// `CARGO_PROFILE_<P>_` for a profile name.
pub fn profile_env_prefix(profile: &str) -> String {
    format!("CARGO_PROFILE_{}_", profile.to_ascii_uppercase().replace('-', "_"))
}

/// Reads and parses `<tree_top>/Cargo.toml` once for reuse across profile queries.
pub(crate) fn load_root_manifest(tree_top: Option<&Path>) -> Option<toml_edit::DocumentMut> {
    load_cargo_toml(tree_top?)
}

/// The profile's `lto`: env first, then the workspace manifest (following `inherits`).
pub fn profile_lto(env: &ConductorEnv, tree_top: Option<&Path>, profile: &str) -> LtoSetting {
    if let Some(value) = env.text(&format!("{}LTO", profile_env_prefix(profile))) {
        return lto_from_text(value);
    }
    let doc = load_root_manifest(tree_top);
    profile_lto_in(env, doc.as_ref(), profile)
}

/// Like [`profile_lto`], reusing an already-parsed root `Cargo.toml`.
pub(crate) fn profile_lto_in(env: &ConductorEnv, doc: Option<&toml_edit::DocumentMut>, profile: &str) -> LtoSetting {
    let mut name = profile.to_string();
    for _ in 0..8 {
        if let Some(value) = env.text(&format!("{}LTO", profile_env_prefix(&name))) {
            return lto_from_text(value);
        }
        let table = doc.and_then(|d| d.get("profile")).and_then(|p| p.get(&name));
        if let Some(lto) = table.and_then(|t| t.get("lto")) {
            if let Some(b) = lto.as_bool() {
                return if b { LtoSetting::Fat } else { LtoSetting::Off };
            }
            if let Some(s) = lto.as_str() {
                return lto_from_text(s);
            }
        }
        let inherited = table.and_then(|t| t.get("inherits")).and_then(|i| i.as_str()).map(str::to_string);
        name = match (inherited, name.as_str()) {
            (Some(parent), _) => parent,
            (None, "test") => "dev".into(),
            (None, "bench") => "release".into(),
            _ => break,
        };
    }
    LtoSetting::Unset
}

/// True for `release` and profiles that inherit it.
pub fn release_like(tree_top: Option<&Path>, profile: &str) -> bool {
    if matches!(profile, "release" | "bench") {
        return true;
    }
    if matches!(profile, "dev" | "test") {
        return false;
    }
    let doc = load_root_manifest(tree_top);
    release_like_in(doc.as_ref(), profile)
}

/// Like [`release_like`], reusing an already-parsed root `Cargo.toml`.
pub(crate) fn release_like_in(doc: Option<&toml_edit::DocumentMut>, profile: &str) -> bool {
    let mut name = profile.to_string();
    for _ in 0..8 {
        match name.as_str() {
            "release" | "bench" => return true,
            "dev" | "test" => return false,
            _ => {}
        }
        let parent = doc
            .and_then(|d| d.get("profile"))
            .and_then(|p| p.get(&name))
            .and_then(|t| t.get("inherits"))
            .and_then(|i| i.as_str())
            .map(str::to_string);
        match parent {
            Some(p) => name = p,
            None => return false,
        }
    }
    false
}

/// §4.2: the profile's `lto` mapped to `WHIZZLER_LTO`.
pub fn lto_mapping(setting: LtoSetting, release: bool, on_demand: bool) -> Option<&'static str> {
    match setting {
        LtoSetting::Thin => Some("auto"),
        LtoSetting::Fat => Some("1"),
        LtoSetting::Off => None,
        LtoSetting::Unset if release || on_demand => Some("auto"),
        LtoSetting::Unset => None,
    }
}

/// Turns Cargo's own LTO off for the profile and its test/bench variant.
pub fn silence_cargo_lto(env: &mut ConductorEnv, profile: &str) {
    let mut profiles = vec![profile.to_string()];
    match profile {
        "release" => profiles.push("bench".into()),
        "dev" => profiles.push("test".into()),
        "bench" => profiles.push("release".into()),
        "test" => profiles.push("dev".into()),
        _ => {}
    }
    for p in profiles {
        env.set(format!("{}LTO", profile_env_prefix(&p)), "false");
    }
}

/// D2.2 / D10.3: with a depot, both handoff names carry its real root; without one,
/// neither is set and the generic cache is off unless the user chose otherwise.
pub fn hand_depot(env: &mut ConductorEnv, real_root: Option<&Path>, user_generic_cache: bool) {
    match real_root {
        Some(root) => {
            env.set(names::CACHE_ROOT, root);
            env.set(names::STORE, root);
            if env.get(names::CACHE_DIR).is_none() {
                env.set(names::CACHE_DIR, whizzler_depot::Depot::at(root.to_path_buf()).mono_dir());
            }
        }
        None => {
            env.remove(names::CACHE_ROOT);
            env.remove(names::STORE);
            if !user_generic_cache {
                env.set(names::GENERIC_CACHE, "0");
            }
        }
    }
}

/// Hosts where host macros default to whizzler (Appendix A §2).
pub fn host_macros_by_default(host: &str) -> bool {
    host == "aarch64-apple-darwin" || host.ends_with("-unknown-linux-gnu")
}

/// `PATH` with `dir` first.
pub fn path_with_first(dir: &Path, current: Option<&OsStr>) -> Option<OsString> {
    let mut parts = vec![dir.to_path_buf()];
    if let Some(cur) = current {
        parts.extend(std::env::split_paths(cur).filter(|p| p != dir));
    }
    std::env::join_paths(parts).ok()
}

/// The eager-libraries note of a project (D3.14 format).
pub fn wholelib_note_text(tree_top: &Path) -> String {
    let escaped = tree_top.to_string_lossy().replace('\\', "\\\\").replace('\n', "\\n");
    format!("whizzler-wholelib 1\n{escaped}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> Vec<OsString> {
        s.split_whitespace().map(OsString::from).collect()
    }

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    #[test]
    fn profiles_targets_and_jobs_are_read_before_the_separator() {
        assert_eq!(profile_of("build", &words("--release")), "release");
        assert_eq!(profile_of("build", &words("-r")), "release");
        assert_eq!(profile_of("build", &words("--profile=fast")), "fast");
        assert_eq!(profile_of("test", &words("")), "test");
        assert_eq!(profile_of("bench", &words("")), "bench");
        assert_eq!(profile_of("install", &words("foo")), "release");
        assert_eq!(profile_of("install", &words("foo --debug")), "dev");
        assert_eq!(profile_of("run", &words("-- --release")), "dev");
        assert_eq!(profile_folder("test"), "debug");
        assert_eq!(profile_folder("fast"), "fast");
        assert_eq!(["dev", "release", "bench", ""].map(profile_folder), ["debug", "release", "release", ""]);
        assert_eq!(targets_of(&words("--target a --target=b -- --target c")), vec!["a", "b"]);
        assert!(jobs_given(&words("-j4")) && jobs_given(&words("--jobs 2")) && jobs_given(&words("-j 3")));
        assert!(!jobs_given(&words("-- -j4")));
        assert_eq!(with_jobs(&words("--release -- --x"), 6), words("--release -j 6 -- --x"));
        assert_eq!(manifest_home(&words("--manifest-path sub/Cargo.toml"), Path::new("/w")), PathBuf::from("/w/sub"));
        assert_eq!(manifest_home(&words("-C other"), Path::new("/w")), PathBuf::from("/w/other"));
    }

    #[test]
    fn lto_mapping_table_of_section_4_2() {
        assert_eq!(lto_mapping(LtoSetting::Thin, false, false), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Fat, false, false), Some("1"));
        assert_eq!(lto_mapping(LtoSetting::Unset, true, false), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Unset, false, true), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Unset, false, false), None);
        assert_eq!(lto_mapping(LtoSetting::Off, true, true), None);
    }

    #[test]
    fn profile_lto_reads_env_then_manifest_with_inherits() {
        let dir = crate::chores::burrow::scratch_den("lto");
        let manifest = "[package]\nname='x'\n[profile.release]\nlto = 'thin'\n[profile.dist]\ninherits = 'release'\n[profile.fat]\nlto = true\n[profile.none]\nlto = false\n";
        crate::chores::burrow::plant_files(&dir, &[("Cargo.toml", manifest.as_bytes())]);
        let none = env_of(&[]);
        assert_eq!(profile_lto(&none, Some(&dir), "release"), LtoSetting::Thin);
        assert_eq!(profile_lto(&none, Some(&dir), "dist"), LtoSetting::Thin);
        assert_eq!(profile_lto(&none, Some(&dir), "fat"), LtoSetting::Fat);
        assert_eq!(profile_lto(&none, Some(&dir), "none"), LtoSetting::Off);
        assert_eq!(profile_lto(&none, Some(&dir), "dev"), LtoSetting::Unset);
        assert_eq!(profile_lto(&env_of(&[("CARGO_PROFILE_RELEASE_LTO", "false")]), Some(&dir), "release"), LtoSetting::Off);
        assert!(release_like(Some(&dir), "dist") && !release_like(Some(&dir), "dev"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cargo_lto_is_silenced_for_the_profile_and_its_variant() {
        let mut env = env_of(&[]);
        silence_cargo_lto(&mut env, "release");
        assert_eq!(env.text("CARGO_PROFILE_RELEASE_LTO"), Some("false"));
        assert_eq!(env.text("CARGO_PROFILE_BENCH_LTO"), Some("false"));
        let mut env = env_of(&[]);
        silence_cargo_lto(&mut env, "my-prof");
        assert_eq!(env.text("CARGO_PROFILE_MY_PROF_LTO"), Some("false"));
    }

    #[test]
    fn front_end_hands_the_same_real_root_under_both_names() {
        let base = std::env::temp_dir().join(format!("wz-hand-{}", std::process::id()));
        std::fs::create_dir_all(base.join("real")).unwrap();
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(base.join("real"), base.join("link"));
        let claimed = whizzler_depot::claim_root_dir(&base.join("link")).ok().map(|_| std::fs::canonicalize(base.join("link")).unwrap());
        let real = claimed.unwrap_or_else(|| std::fs::canonicalize(base.join("real")).unwrap());
        let mut env = env_of(&[("WHIZZLER_STORE", "/somewhere/else")]);
        hand_depot(&mut env, Some(&real), false);
        assert_eq!(env.get("__WHIZZLER_CACHE_ROOT"), Some(real.as_os_str()));
        assert_eq!(env.get("WHIZZLER_STORE"), env.get("__WHIZZLER_CACHE_ROOT"));
        assert_eq!(
            env.get("WHIZZLER_CACHE_DIR"),
            Some(whizzler_depot::Depot::at(real.clone()).mono_dir().as_os_str())
        );
        assert!(Path::new(env.get("WHIZZLER_STORE").unwrap()).is_absolute());
        assert_eq!(env.get("WHIZZLER_GENERIC_CACHE"), None);
        let mut custom = env_of(&[("WHIZZLER_CACHE_DIR", "/custom/mono")]);
        hand_depot(&mut custom, Some(&real), false);
        assert_eq!(custom.text("WHIZZLER_CACHE_DIR"), Some("/custom/mono"), "user override preserved");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn without_a_depot_children_get_no_store_and_no_generic_cache() {
        let mut env = env_of(&[("WHIZZLER_STORE", "/x"), ("__WHIZZLER_CACHE_ROOT", "/x")]);
        hand_depot(&mut env, None, false);
        assert_eq!(env.get("WHIZZLER_STORE"), None);
        assert_eq!(env.get("__WHIZZLER_CACHE_ROOT"), None);
        assert_eq!(env.text("WHIZZLER_GENERIC_CACHE"), Some("0"));
        let mut user = env_of(&[("WHIZZLER_GENERIC_CACHE", "1")]);
        hand_depot(&mut user, None, true);
        assert_eq!(user.text("WHIZZLER_GENERIC_CACHE"), Some("1"), "the user's choice is respected");
    }

    #[test]
    fn published_rlibs_follow_the_selected_packages() {
        let base = std::env::temp_dir().join(format!("wz-publish-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let write = |rel: &str, text: &str| {
            let path = base.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write("lib/Cargo.toml", "[package]\nname = \"l\"\n");
        write("lib/src/lib.rs", "");
        write("bin/Cargo.toml", "[package]\nname = \"b\"\n");
        write("bin/src/main.rs", "");
        write("cdy/Cargo.toml", "[package]\nname = \"c\"\n[lib]\ncrate-type = [\"cdylib\"]\n");
        write("ws/Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\n");
        write("ws/crates/a/Cargo.toml", "[package]\nname = \"a\"\n");
        write("ws/crates/a/src/main.rs", "");
        write("ws/crates/z/Cargo.toml", "[package]\nname = \"z\"\n");
        write("ws/crates/z/src/lib.rs", "");
        let at = |rel: &str| base.join(rel);
        assert!(hands_out_rlib("build", &words(""), &at("lib")));
        assert!(hands_out_rlib("rustc", &words(""), &at("lib")));
        assert!(!hands_out_rlib("test", &words(""), &at("lib")), "tests publish no rlib");
        assert!(!hands_out_rlib("build", &words("--bin x"), &at("lib")));
        assert!(hands_out_rlib("build", &words("--bin x --lib"), &at("lib")));
        assert!(!hands_out_rlib("build", &words(""), &at("bin")));
        assert!(!hands_out_rlib("build", &words(""), &at("cdy")), "a cdylib only");
        assert!(hands_out_rlib("build", &words(""), &at("ws")), "a virtual workspace builds every member");
        assert!(!hands_out_rlib("build", &words("-p a"), &at("ws")));
        assert!(hands_out_rlib("build", &words("-p z"), &at("ws")));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn host_macro_defaults() {
        assert!(host_macros_by_default("aarch64-apple-darwin"));
        assert!(host_macros_by_default("x86_64-unknown-linux-gnu"));
        assert!(!host_macros_by_default("x86_64-apple-darwin"));
        assert!(!host_macros_by_default("x86_64-unknown-linux-musl"));
    }

    #[test]
    fn no_run_test_build_requires_no_run_without_doc_or_separator() {
        assert!(is_no_run_test_build(&words("--no-run")));
        assert!(is_no_run_test_build(&words("--test integration --no-run")));
        assert!(is_no_run_test_build(&words("-p foo --lib --no-run")));
        assert!(!is_no_run_test_build(&words("")));
        assert!(!is_no_run_test_build(&words("--doc --no-run")));
        assert!(!is_no_run_test_build(&words("--no-run --doc")));
        assert!(!is_no_run_test_build(&words("--no-run -- --nocapture")));
        assert!(!is_no_run_test_build(&words("--no-run --")));
        assert!(!is_no_run_test_build(&words("-- --no-run")));
    }

    #[test]
    fn default_dev_lazy_is_disabled_by_default() {
        // Automatic WHIZZLER_DEV_LAZY=1 is off by default; --on-demand and explicit
        // user WHIZZLER_DEV_LAZY=1 remain opt-in at the front end.
        assert!(!default_dev_lazy(true, true, true, false, false, false, false, false, false));
        assert!(!default_dev_lazy(false, true, true, false, false, false, false, false, false));
        assert!(!default_dev_lazy(true, false, true, false, false, false, false, false, false));
        assert!(!default_dev_lazy(true, true, false, false, false, false, false, false, false));
        assert!(!default_dev_lazy(true, true, true, true, false, false, false, false, false));
        assert!(!default_dev_lazy(true, true, true, false, true, false, false, false, false));
        assert!(!default_dev_lazy(true, true, true, false, false, true, false, false, false));
        assert!(!default_dev_lazy(true, true, true, false, false, false, true, false, false));
        assert!(!default_dev_lazy(true, true, true, false, false, false, false, true, false));
        assert!(!default_dev_lazy(true, true, true, false, false, false, false, false, true));
    }

    #[test]
    fn lazy_libs_policy_scopes_published_rlibs_to_deps() {
        assert_eq!(lazy_libs_policy(false, false, false), None);
        assert_eq!(lazy_libs_policy(false, false, true), Some("deps"));
        assert_eq!(lazy_libs_policy(true, false, false), Some("0"));
        assert_eq!(lazy_libs_policy(true, false, true), Some("0"));
        assert_eq!(lazy_libs_policy(false, true, false), Some("0"));
        assert_eq!(lazy_libs_policy(false, true, true), Some("0"));
    }
}
