//! Planning a build (§2.6, §4.2): reading the Cargo words, profiles and the LTO
//! mapping, and handing the depot and the codegen policy to every child.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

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

/// True when a Cargo command sets `--release` or `-r` (including inside grouped
/// single-dash short flags such as `-qr` or `-vvr`) before any `--` separator.
/// Value-taking short (`-p`, `-F`, `-j`, `-Z`, `-C`) and long options skip their
/// attached or following value so `-pr`, `-p -r`, `--package -r`, or `-Zrustdoc-map`
/// never false-positives as release.
fn has_release_flag(words: &[OsString]) -> bool {
    const LONG_VALUE_FLAGS: &[&str] = &[
        "--package",
        "--bin",
        "--example",
        "--test",
        "--bench",
        "--features",
        "--jobs",
        "--target",
        "--profile",
        "--manifest-path",
        "--target-dir",
        "--message-format",
        "--color",
        "--config",
        "--artifact-dir",
        "--out-dir",
        "--lockfile-path",
        "--cargo-profile",
        "--build-jobs",
    ];
    let mut skip_next = false;
    for word in words {
        if word == OsStr::new("--") {
            break;
        }
        if skip_next {
            skip_next = false;
            continue;
        }
        let Some(text) = word.to_str() else {
            continue;
        };
        if text == "--release" {
            return true;
        }
        if text.starts_with("--") {
            if !text.contains('=') && LONG_VALUE_FLAGS.contains(&text) {
                skip_next = true;
            }
            continue;
        }
        let Some(cluster) = text.strip_prefix('-').filter(|s| !s.is_empty()) else {
            continue;
        };
        let bytes = cluster.as_bytes();
        for (idx, &b) in bytes.iter().enumerate() {
            match b {
                b'r' => return true,
                b'p' | b'F' | b'j' | b'Z' | b'C' => {
                    if idx + 1 == bytes.len() {
                        skip_next = true;
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    false
}

/// The Cargo profile of a command.
pub fn profile_of(subcommand: &str, words: &[OsString]) -> String {
    // Nextest's own `--profile` picks a set of test settings.
    let option = if subcommand == "nextest" { "--cargo-profile" } else { "--profile" };
    if let Some(p) = option_values(words, option, None).pop() {
        return p;
    }
    if has_release_flag(words) {
        return "release".into();
    }
    if subcommand == "install" && !has_flag(words, &["--debug"]) {
        return "release".into();
    }
    match subcommand {
        "test" | "t" | "nextest" => "test".into(),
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

/// The option that limits build jobs. Nextest's own `-j` limits how many tests run at once.
fn jobs_option(subcommand: &str) -> &'static str {
    if subcommand == "nextest" { "--build-jobs" } else { "-j" }
}

pub fn jobs_given(subcommand: &str, words: &[OsString]) -> bool {
    match jobs_option(subcommand) {
        "-j" => !option_values(words, "--jobs", Some("-j")).is_empty(),
        long => !option_values(words, long, None).is_empty(),
    }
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

/// Inserts the build job limit before `--` (Cargo's own words stay in order).
pub fn with_jobs(subcommand: &str, words: &[OsString], jobs: u32) -> Vec<OsString> {
    let at = words.iter().position(|w| w == "--").unwrap_or(words.len());
    let mut out = words[..at].to_vec();
    out.push(OsString::from(jobs_option(subcommand)));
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
    Local,
    Off,
}

fn lto_from_text(value: &str) -> LtoSetting {
    match value.trim().trim_matches('"').to_ascii_lowercase().as_str() {
        "thin" => LtoSetting::Thin,
        "true" | "fat" => LtoSetting::Fat,
        "local" => LtoSetting::Local,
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
        LtoSetting::Local => Some("local"),
        LtoSetting::Off => None,
        LtoSetting::Unset if release || on_demand => Some("auto"),
        LtoSetting::Unset => None,
    }
}

/// Evaluates whether an explicit user `WHIZZLER_LTO` value (including `"local"`,
/// `"thin"`, `"fat"`, `"auto"`, `"1"`) actively enables Whizzler LTO (as opposed
/// to being unset or explicitly turned off with `"0"`/`"off"`/`"false"`/`"no"`).
pub fn user_lto_is_active(value: Option<&str>) -> bool {
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return false;
    };
    !matches!(raw.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

/// Probes whether the active C compiler driver (`$CC`, defaulting to `cc`) accepts
/// `-fuse-ld=<linker_name>` by running `<cc> -fuse-ld=<linker_name> -Wl,--version`.
/// Results are cached in memory per `(cc, PATH, linker_name)`.
pub fn cc_supports_fuse_ld(linker_name: &str) -> bool {
    let cc_env = std::env::var_os("CC");
    let path_var = std::env::var_os(names::PATH);
    let pathext = std::env::var_os(names::PATHEXT);
    cc_supports_fuse_ld_in(linker_name, cc_env.as_deref(), path_var.as_deref(), pathext.as_deref())
}

fn cc_supports_fuse_ld_in(
    linker_name: &str,
    cc_env: Option<&OsStr>,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> bool {
    use crate::toolfacts::run::{find_on_path, run_bounded};

    type FuseLdCacheKey = (OsString, Option<OsString>, String);
    static CACHE: OnceLock<Mutex<HashMap<FuseLdCacheKey, bool>>> = OnceLock::new();

    let cc = cc_env
        .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
        .unwrap_or(OsStr::new("cc"));
    let key = (cc.to_os_string(), path_var.map(OsStr::to_os_string), linker_name.to_string());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(&cached) = guard.get(&key)
    {
        return cached;
    }

    let cc_path = Path::new(cc);
    let program = if cc_path.components().count() <= 1 {
        if let Some(p) = path_var {
            let Some(found) = cc.to_str().and_then(|name| find_on_path(name, Some(p), pathext)) else {
                if let Ok(mut guard) = cache.lock() {
                    guard.insert(key, false);
                }
                return false;
            };
            found
        } else {
            cc_path.to_path_buf()
        }
    } else {
        cc_path.to_path_buf()
    };

    let mut cmd = std::process::Command::new(&program);
    cmd.arg(format!("-fuse-ld={linker_name}")).arg("-Wl,--version");
    if let Some(p) = path_var {
        cmd.env(names::PATH, p);
    }
    let supported = run_bounded(&mut cmd, Duration::from_secs(3)).is_ok_and(|out| out.status.success());
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, supported);
    }
    supported
}

/// Resolves the fastest available linker for the requested [`crate::seams::LinkerChoice`]
/// on `host` (only for native host builds; cross-targets stay untouched).
///
/// - macOS: `"ld64"` (`auto`/`ld64`), `"lld"` (if `ld64.lld` found), or `"system"`
/// - Linux: `"auto:wild"` -> `"auto:mold"` -> `"auto:lld"` (`auto`, keeping ELF `splice` active for dev exes) or explicit `"wild"`/`"mold"`/`"lld"`, each verified via `cc -fuse-ld=<ld>`, -> `"system"`
/// - Windows MSVC (`*-windows-msvc`): `"auto:lld-link"` (`auto`) / `"lld-link"` (explicit `lld`) -> `"system"` (`link.exe`)
/// - Windows GNU / `gnullvm` (`*-windows-gnu`, `*-windows-gnullvm`): `"system"` (`auto`) or `"lld"` (explicit `lld` when `ld.lld`/`rust-lld` found; never forces MSVC `lld-link`)
pub fn resolve_fast_linker(
    choice: crate::seams::LinkerChoice,
    host: &str,
    targets: &[String],
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> Option<&'static str> {
    let cc_env = std::env::var_os("CC");
    resolve_fast_linker_with_probe(choice, host, targets, path_var, pathext, |linker| {
        cc_supports_fuse_ld_in(linker, cc_env.as_deref(), path_var, pathext)
    })
}

pub fn resolve_fast_linker_with_probe<F>(
    choice: crate::seams::LinkerChoice,
    host: &str,
    targets: &[String],
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
    mut driver_supports_fuse_ld: F,
) -> Option<&'static str>
where
    F: FnMut(&str) -> bool,
{
    use crate::seams::LinkerChoice;
    use crate::toolfacts::run::find_on_path;

    // Never override cross-compilation linkers automatically.
    if targets.iter().any(|t| t != host) {
        return None;
    }
    let effective_target = targets.first().map_or(host, String::as_str);
    match choice {
        LinkerChoice::System => Some("system"),
        LinkerChoice::Ld64 => effective_target.contains("-apple-darwin").then_some("ld64"),
        LinkerChoice::Wild => find_on_path("wild", path_var, pathext).map(|_| "wild"),
        LinkerChoice::Mold => find_on_path("mold", path_var, pathext).map(|_| "mold"),
        LinkerChoice::Lld => {
            if effective_target.ends_with("-windows-msvc") {
                find_on_path("lld-link", path_var, pathext).map(|_| "lld-link")
            } else if effective_target.contains("-apple-darwin") {
                find_on_path("ld64.lld", path_var, pathext).map(|_| "lld")
            } else if effective_target.ends_with("-windows-gnu")
                || effective_target.ends_with("-windows-gnullvm")
            {
                find_on_path("ld.lld", path_var, pathext)
                    .or_else(|| find_on_path("rust-lld", path_var, pathext))
                    .map(|_| "lld")
            } else if !effective_target.contains("-windows-") {
                find_on_path("ld.lld", path_var, pathext)
                    .or_else(|| find_on_path("lld", path_var, pathext))
                    .map(|_| "lld")
            } else {
                None
            }
        }
        LinkerChoice::Auto => {
            if effective_target.contains("-apple-darwin") {
                Some("ld64")
            } else if effective_target.contains("-linux-") {
                if find_on_path("wild", path_var, pathext).is_some() && driver_supports_fuse_ld("wild") {
                    Some(names::FAST_LINKER_AUTO_WILD)
                } else if find_on_path("mold", path_var, pathext).is_some() && driver_supports_fuse_ld("mold") {
                    Some(names::FAST_LINKER_AUTO_MOLD)
                } else if (find_on_path("ld.lld", path_var, pathext).is_some()
                    || find_on_path("lld", path_var, pathext).is_some())
                    && driver_supports_fuse_ld("lld")
                {
                    Some(names::FAST_LINKER_AUTO_LLD)
                } else {
                    Some("system")
                }
            } else if effective_target.ends_with("-windows-msvc") {
                if find_on_path("lld-link", path_var, pathext).is_some() {
                    Some(names::FAST_LINKER_AUTO_LLD_LINK)
                } else {
                    Some("system")
                }
            } else {
                Some("system")
            }
        }
    }
}

/// Build-level inputs deciding conservative, fail-closed auto dev-dylib eligibility.
#[derive(Clone, Debug)]
pub struct DevDylibBuildInputs<'a> {
    pub host: &'a str,
    pub targets: &'a [String],
    pub release: bool,
    pub no_dev_dylib_flag: bool,
    pub env_dev_dylib: Option<bool>,
    pub has_custom_linker: bool,
    pub publishes_rlib: bool,
}

/// Returns `true` only when build-level auto dev-dylib eligibility is explicitly enabled
/// and passes every native `-O0` safety invariant; fails closed (`false`) otherwise.
pub fn dev_dylib_eligible_for_build(inputs: &DevDylibBuildInputs<'_>) -> bool {
    if inputs.no_dev_dylib_flag || inputs.release || inputs.has_custom_linker || inputs.publishes_rlib {
        return false;
    }
    // Fail closed unless opted in (`WHIZZLER_DEV_DYLIB=1`) or explicitly enabled without opt-out.
    if inputs.env_dev_dylib != Some(true) {
        return false;
    }
    // Native macOS, Linux (glibc/musl), or Windows MSVC only (never wasm, MinGW, or cross-compilation).
    let native_os_ok = inputs.host.contains("-apple-darwin")
        || inputs.host.ends_with("-unknown-linux-gnu")
        || inputs.host.ends_with("-unknown-linux-musl")
        || inputs.host.ends_with("-windows-msvc");
    native_os_ok && inputs.targets.iter().all(|target| target == inputs.host)
}

/// Layer-2 frontdesk release/LTO/PGO isolation gate for dev-only `.rmeta` early cutoff.
///
/// Never activates for `--release` / `bench` / release-like profiles, or when LTO or PGO is active.
pub fn dev_early_cutoff_eligible_for_build(release: bool, lto_active: bool, pgo_active: bool, env_enabled: bool) -> bool {
    !release && !lto_active && !pgo_active && env_enabled
}

/// Frontdesk release/LTO/PGO isolation gate for opt-in `-O0` registry-dependency
/// redundant-check skipping (`--fast-deps` / `WHIZZLER_FAST_DEPS_SKIP`).
///
/// Never activates unless explicitly opted in, and never for `--release` / `bench` /
/// release-like profiles, or when LTO or PGO is active.
pub fn fast_deps_skip_eligible_for_build(release: bool, lto_active: bool, pgo_active: bool, enabled: bool) -> bool {
    enabled && !release && !lto_active && !pgo_active
}

/// Per-unit fail-closed check for third-party registry `-O0` dev-dylib linking:
/// returns `false` (falling back to static `rlib`) for workspace crates, proc-macros,
/// build scripts, `cdylib`/`staticlib`, optimized crates, or custom linkers.
pub fn dev_dylib_eligible_for_unit(
    manifest_dir: Option<&Path>,
    cargo_home: Option<&Path>,
    opt_level: Option<&str>,
    crate_types: &[String],
    is_build_script: bool,
    has_user_linker: bool,
) -> bool {
    if is_build_script || has_user_linker {
        return false;
    }
    if opt_level.is_some_and(|o| o != "0") {
        return false;
    }
    // Only pure `lib`/`rlib` third-party registry crates (never proc-macro, cdylib, staticlib, bin).
    let types_ok = !crate_types.is_empty()
        && crate_types.iter().all(|t| matches!(t.as_str(), "lib" | "rlib"));
    if !types_ok {
        return false;
    }
    let (Some(manifest), Some(home)) = (manifest_dir, cargo_home) else {
        return false;
    };
    let registry_src = home.join("registry").join("src");
    manifest.starts_with(&registry_src)
}

pub(super) const SHELF_CONFIG_ID_LEAF: &str = ".wz-config-id";

/// Match the explicit opt-outs in splice::redirect_for_with_ld64. In particular,
/// an auto-selected ELF linker ("auto:lld", etc.) still runs through splice.
fn ordinary_link(env: &ConductorEnv) -> bool {
    use crate::seams::LinkerChoice;
    use wz_runtime::conductor::env_registry::flag_is_on;

    flag_is_on(env.get(names::SPLICE_OFF))
        || [names::LINKER, names::FAST_LINKER].iter().any(|key| {
            matches!(
                env.text(key).and_then(LinkerChoice::parse),
                Some(LinkerChoice::Wild | LinkerChoice::Mold | LinkerChoice::Lld)
            )
        })
}

/// Finish setup before replay, fast edit or Cargo can reuse a previous build.
pub(super) fn finish_setup(plan: &mut crate::seams::BuildPlan, mut print: String, mut shelf_id: String) -> String {
    if plan.plugin.is_some()
        && matches!(plan.profile.as_str(), "dev" | "test")
        && matches!(plan.host.as_str(), "aarch64-apple-darwin" | "x86_64-unknown-linux-gnu")
        && plan.targets.iter().all(|t| t == &plan.host)
        && ordinary_link(&plan.env)
    {
        // A delta can leave the old archive in place. Only splice reads the
        // replacement object. Force full archives even for an explicit DELTA=1.
        plan.env.set(names::DELTA, "0");

        // SPLICE_OFF and DELTA are driver-only and absent from setup_print.
        // Change the Cargo env-dep / replay key and the incremental stamp on
        // transitions, including from older drivers with unmarked archives.
        // The normal post-unit path retires each rebuilt unit's old sidecars.
        let full = |id: &str| whizzler_depot::hash_of_bytes(format!("full-rlib/v1:{id}").as_bytes()).as_str().to_owned();
        print = full(&print);
        shelf_id = full(&shelf_id);
    }
    plan.env.set(names::SETUP_PRINT_ID, &print);
    plan.setup_print = print;
    shelf_id
}

/// Computes the shelf-level configuration ID written to `<shelf>/.wz-config-id` for
/// [`sync_shelf_config_id`].
///
/// Normalizes profiles that share a Cargo output folder (`dev` and `test` -> `"debug"`,
/// `release` and `bench` -> `"release"`) and ignores the implicit `eh` (`GEN_EH`)
/// toggle enabled automatically for `whizzler test`, so alternating `whizzler build`
/// and `whizzler test` does not wipe `<shelf>/incremental`. Explicit `--landing-pads`,
/// engine/backend changes, relocation, host-macro settings, cross-target flags, and
/// codegen-shaping environment variables still change the ID and invalidate stale
/// incremental sessions.
pub fn shelf_config_id(facts: &crate::keys::SetupFacts<'_>, explicit_landing_pads: bool) -> String {
    let normalized_tier = facts.tier.map(profile_folder);
    let shelf_facts = crate::keys::SetupFacts {
        engine_id: facts.engine_id,
        landing_pads: explicit_landing_pads,
        landing_pads_msvc: explicit_landing_pads && facts.landing_pads_msvc,
        foreign: facts.foreign,
        macro_epoch: facts.macro_epoch,
        macro_opt: facts.macro_opt,
        tier: normalized_tier,
        relocate: facts.relocate,
        env: facts.env,
    };
    crate::keys::setup_print(&shelf_facts)
}

/// Stamps `<shelf>/.wz-config-id` with `config_id`. If a previous stamp exists and differs
/// from `config_id`, purges stale `<shelf>/incremental` sessions so Cargo/rustc never reuse
/// incremental artifacts compiled under a different Whizzler config.
/// Returns `true` if `<shelf>/incremental` was purged.
pub fn sync_shelf_config_id(shelf: &Path, config_id: &str) -> std::io::Result<bool> {
    if config_id.is_empty() {
        return Ok(false);
    }
    let stamp_path = shelf.join(SHELF_CONFIG_ID_LEAF);
    let purged = match std::fs::read_to_string(&stamp_path) {
        Ok(prev) if prev.trim() == config_id => return Ok(false),
        Ok(_) => {
            let inc = shelf.join("incremental");
            if inc.try_exists()? {
                std::fs::remove_dir_all(&inc)?;
                true
            } else {
                false
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !shelf.try_exists()? {
                return Ok(false);
            }
            false
        }
        Err(e) => return Err(e),
    };
    whizzler_depot::swap_in_owner_note(&stamp_path, format!("{config_id}\n").as_bytes())?;
    Ok(purged)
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

/// Hosts where host macros default to whizzler (Appendix A §2): every engine-capable host.
pub fn host_macros_by_default(host: &str) -> bool {
    crate::toolfacts::host_loads_plugin(host)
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

/// Inputs for non-fatal pre-build performance advisories (printed at most once per process
/// when a build misses fast-path replay and is neither quiet nor JSON-formatted).
pub struct BuildAdvisoryInputs<'a> {
    pub codegen: Option<crate::seams::Backend>,
    pub codegen_class: bool,
    pub has_depot: bool,
    pub plugin_available: bool,
    pub subcommand: &'a str,
    pub words: &'a [OsString],
    pub env: &'a ConductorEnv,
    pub logical_cores: u32,
    pub quiet: bool,
}

/// Returns `(warn_llvm_cache, warn_serial_jobs)` for [`emit_build_advisories`].
pub fn build_advisories(inputs: &BuildAdvisoryInputs<'_>) -> (bool, bool) {
    if inputs.quiet || inputs.words.iter().any(|w| w.to_string_lossy().contains("json")) {
        return (false, false);
    }
    let warn_llvm_cache = inputs.codegen == Some(crate::seams::Backend::Llvm)
        && inputs.codegen_class
        && inputs.has_depot
        && inputs.plugin_available;
    let warn_serial_jobs = inputs.logical_cores >= 4
        && !jobs_given(inputs.subcommand, inputs.words)
        && inputs.env.text(names::CARGO_BUILD_JOBS).map(str::trim) == Some("1");
    (warn_llvm_cache, warn_serial_jobs)
}

/// Emits one-time performance advisories when `--codegen llvm` switches out of the whizzler
/// depot namespace or `CARGO_BUILD_JOBS=1` in the environment serializes a multi-core build.
pub fn emit_build_advisories(voice: &crate::voice::Voice, inputs: &BuildAdvisoryInputs<'_>) {
    let (warn_llvm_cache, warn_serial_jobs) = build_advisories(inputs);
    if warn_llvm_cache && voice.once("codegen-llvm-cache") {
        voice.say_note(&crate::voice::lines::codegen_llvm_cache_note());
    }
    if warn_serial_jobs && voice.once("cargo-build-jobs-1") {
        voice.say_note(&crate::voice::lines::serial_cargo_jobs_note(inputs.logical_cores));
    }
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
    fn ordinary_link_respects_auto_selection_and_explicit_overrides() {
        assert!(!ordinary_link(&env_of(&[])));
        assert!(!ordinary_link(&env_of(&[(names::SPLICE_OFF, "0"), (names::FAST_LINKER, "auto:lld")])));
        assert!(ordinary_link(&env_of(&[(names::SPLICE_OFF, "1"), (names::DELTA, "1")])));
        assert!(ordinary_link(&env_of(&[(names::LINKER, " LLD ")])));
        assert!(ordinary_link(&env_of(&[(names::FAST_LINKER, "mold")])));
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
        assert_eq!(profile_of("nextest", &words("run --cargo-profile release --profile ci")), "release");
        assert_eq!(profile_of("nextest", &words("run --profile ci")), "test");
        assert_eq!(profile_folder("test"), "debug");
        assert_eq!(profile_folder("fast"), "fast");
        assert_eq!(["dev", "release", "bench", ""].map(profile_folder), ["debug", "release", "release", ""]);
        assert_eq!(targets_of(&words("--target a --target=b -- --target c")), vec!["a", "b"]);
        assert!(["-j4", "--jobs 2", "-j 3"].iter().all(|given| jobs_given("build", &words(given))));
        assert!(!jobs_given("build", &words("-- -j4")));
        assert_eq!(with_jobs("build", &words("--release -- --x"), 6), words("--release -j 6 -- --x"));
        assert!(jobs_given("nextest", &words("run --build-jobs 2")) && !jobs_given("nextest", &words("run -j4")));
        assert_eq!(
            with_jobs("nextest", &words("archive --archive-file a.tar.zst"), 6),
            words("archive --archive-file a.tar.zst --build-jobs 6")
        );
        assert_eq!(manifest_home(&words("--manifest-path sub/Cargo.toml"), Path::new("/w")), PathBuf::from("/w/sub"));
        assert_eq!(manifest_home(&words("-C other"), Path::new("/w")), PathBuf::from("/w/other"));
    }

    #[test]
    fn lto_mapping_table_of_section_4_2() {
        assert_eq!(lto_mapping(LtoSetting::Thin, false, false), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Fat, false, false), Some("1"));
        assert_eq!(lto_mapping(LtoSetting::Local, false, false), Some("local"));
        assert_eq!(lto_mapping(LtoSetting::Local, true, false), Some("local"));
        assert_eq!(lto_mapping(LtoSetting::Unset, true, false), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Unset, false, true), Some("auto"));
        assert_eq!(lto_mapping(LtoSetting::Unset, false, false), None);
        assert_eq!(lto_mapping(LtoSetting::Off, true, true), None);
        assert!(user_lto_is_active(Some("local")));
        assert!(user_lto_is_active(Some("thin")));
        assert!(!user_lto_is_active(Some("off")));
        assert!(!user_lto_is_active(Some("0")));
        assert!(!user_lto_is_active(None));
    }

    #[test]
    fn auto_fast_linker_and_dev_dylib_eligibility_fail_closed() {
        use crate::seams::LinkerChoice;

        // macOS defaults to ld64; cross-compilation returns None.
        assert_eq!(
            resolve_fast_linker(LinkerChoice::Auto, "aarch64-apple-darwin", &[], None, None),
            Some("ld64")
        );
        assert_eq!(
            resolve_fast_linker(
                LinkerChoice::Auto,
                "aarch64-apple-darwin",
                &["x86_64-unknown-linux-gnu".into()],
                None,
                None
            ),
            None
        );
        assert_eq!(
            resolve_fast_linker(LinkerChoice::System, "x86_64-unknown-linux-gnu", &[], None, None),
            Some("system")
        );

        // Dev-dylib build-level eligibility allows native macOS, Linux (glibc/musl), and Windows MSVC,
        // while failing closed on release, --no-dev-dylib, custom linker, cross, MinGW, wasm, or opt-out.
        let ok_build = DevDylibBuildInputs {
            host: "aarch64-apple-darwin",
            targets: &[],
            release: false,
            no_dev_dylib_flag: false,
            env_dev_dylib: Some(true),
            has_custom_linker: false,
            publishes_rlib: false,
        };
        assert!(dev_dylib_eligible_for_build(&ok_build));
        for host in [
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
            "x86_64-pc-windows-msvc",
            "aarch64-pc-windows-msvc",
        ] {
            assert!(
                dev_dylib_eligible_for_build(&DevDylibBuildInputs { host, ..ok_build.clone() }),
                "expected dev-dylib eligible on {host}"
            );
        }
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { no_dev_dylib_flag: true, ..ok_build.clone() }));
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { release: true, ..ok_build.clone() }));
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { has_custom_linker: true, ..ok_build.clone() }));
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { host: "x86_64-pc-windows-gnu", ..ok_build.clone() }));
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { host: "wasm32-unknown-unknown", ..ok_build.clone() }));
        let cross = vec!["x86_64-unknown-linux-gnu".to_string()];
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { targets: &cross, ..ok_build.clone() }));
        assert!(!dev_dylib_eligible_for_build(&DevDylibBuildInputs { env_dev_dylib: Some(false), ..ok_build }));

        // Unit-level eligibility allows only -O0 third-party registry lib/rlib crates.
        let home = Path::new("/home/u/.cargo");
        let reg_crate = Path::new("/home/u/.cargo/registry/src/index/serde-1.0.0");
        let ws_crate = Path::new("/work/app/crates/core");
        assert!(dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["lib".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(ws_crate), Some(home), Some("0"), &["lib".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("2"), &["lib".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["proc-macro".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["cdylib".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["staticlib".into()], false, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["lib".into()], true, false));
        assert!(!dev_dylib_eligible_for_unit(Some(reg_crate), Some(home), Some("0"), &["lib".into()], false, true));
    }

    #[test]
    fn sync_shelf_config_id_purges_incremental_only_on_change() {
        let dir = crate::chores::burrow::scratch_den("config-id-purge");
        let shelf = dir.join("target/debug");
        let inc = shelf.join("incremental/crate-a");
        std::fs::create_dir_all(&inc).unwrap();
        std::fs::write(inc.join("s.bin"), b"data").unwrap();

        // First stamp records config A without purging.
        assert!(!sync_shelf_config_id(&shelf, "cfg-aaa").unwrap());
        assert!(inc.is_dir());

        // Matching config A keeps incremental intact.
        assert!(!sync_shelf_config_id(&shelf, "cfg-aaa").unwrap());
        assert!(inc.is_dir());

        // Changing config to B purges `<shelf>/incremental`.
        assert!(sync_shelf_config_id(&shelf, "cfg-bbb").unwrap());
        assert!(!shelf.join("incremental").exists());
        assert_eq!(std::fs::read_to_string(shelf.join(SHELF_CONFIG_ID_LEAF)).unwrap().trim(), "cfg-bbb");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_shelf_config_id_retries_failed_invalidation() {
        let shelf = crate::chores::burrow::scratch_den("config-id-retry");
        std::fs::create_dir_all(&shelf).unwrap();
        let stamp = shelf.join(SHELF_CONFIG_ID_LEAF);
        let inc = shelf.join("incremental");
        std::fs::write(&stamp, "ordinary\n").unwrap();
        std::fs::write(&inc, "not a directory").unwrap();
        assert!(sync_shelf_config_id(&shelf, "live").is_err());
        assert_eq!(std::fs::read_to_string(&stamp).unwrap(), "ordinary\n");

        std::fs::remove_file(&inc).unwrap();
        std::fs::create_dir(&inc).unwrap();
        assert!(sync_shelf_config_id(&shelf, "live").unwrap());
        assert!(!inc.exists());
        assert_eq!(std::fs::read_to_string(&stamp).unwrap(), "live\n");

        std::fs::write(&stamp, [0xff]).unwrap();
        assert!(sync_shelf_config_id(&shelf, "ordinary").is_err());
        assert_eq!(std::fs::read(&stamp).unwrap(), [0xff]);
        std::fs::remove_dir_all(&shelf).unwrap();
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
        for host in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "x86_64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
            "x86_64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            assert!(host_macros_by_default(host), "expected host_macros_by_default({host})");
        }
        assert!(!host_macros_by_default("riscv64gc-unknown-linux-gnu"));
        assert!(!host_macros_by_default("wasm32-unknown-unknown"));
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

    #[test]
    fn windows_linker_resolution_skips_mingw_and_marks_auto_lld_link() {
        use crate::seams::LinkerChoice;

        let dir = crate::chores::burrow::scratch_den("win-fast-linker");
        let lld_leaf = if cfg!(windows) { "lld-link.exe" } else { "lld-link" };
        crate::chores::burrow::plant_files(&dir, &[(lld_leaf, b"stub")]);
        #[cfg(unix)]
        crate::chores::burrow::chmod(&dir.join(lld_leaf), 0o755);
        let path_var = dir.clone().into_os_string();
        let pathext = OsStr::new(".EXE;.CMD;.BAT");

        // MSVC Auto marks auto-selected lld-link so PE64 splice stays enabled for dev exes.
        assert_eq!(
            resolve_fast_linker(LinkerChoice::Auto, "x86_64-pc-windows-msvc", &[], Some(&path_var), Some(pathext)),
            Some(names::FAST_LINKER_AUTO_LLD_LINK)
        );
        // Explicit `--linker lld` / `--linker lld-link` resolves to explicit `"lld-link"`.
        assert_eq!(
            resolve_fast_linker(LinkerChoice::Lld, "x86_64-pc-windows-msvc", &[], Some(&path_var), Some(pathext)),
            Some("lld-link")
        );
        assert_eq!(LinkerChoice::parse("lld-link"), Some(LinkerChoice::Lld));
        // MinGW (`windows-gnu`) and `windows-gnullvm` NEVER select MSVC `lld-link`, even when `lld-link` is on PATH.
        for gnu_host in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            assert_eq!(
                resolve_fast_linker(LinkerChoice::Auto, gnu_host, &[], Some(&path_var), Some(pathext)),
                Some("system"),
                "{gnu_host}"
            );
            assert_eq!(
                resolve_fast_linker(LinkerChoice::Lld, gnu_host, &[], Some(&path_var), Some(pathext)),
                None,
                "{gnu_host} must not pick lld-link"
            );
        }
        // Explicit `--linker lld` on Windows GNU / gnullvm selects GNU `"lld"` when `ld.lld` is on PATH.
        let gnu_lld_dir = dir.join("gnu-lld");
        let ld_lld_leaf = if cfg!(windows) { "ld.lld.exe" } else { "ld.lld" };
        crate::chores::burrow::plant_files(&gnu_lld_dir, &[(ld_lld_leaf, b"stub")]);
        #[cfg(unix)]
        crate::chores::burrow::chmod(&gnu_lld_dir.join(ld_lld_leaf), 0o755);
        for gnu_host in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            assert_eq!(
                resolve_fast_linker(LinkerChoice::Lld, gnu_host, &[], Some(gnu_lld_dir.as_os_str()), Some(pathext)),
                Some("lld"),
                "{gnu_host}"
            );
            assert_eq!(
                resolve_fast_linker(LinkerChoice::Auto, gnu_host, &[], Some(gnu_lld_dir.as_os_str()), Some(pathext)),
                Some("system"),
                "{gnu_host} auto keeps default linker"
            );
        }
        // Cross-compiling from MSVC to MinGW stays untouched (`None`).
        assert_eq!(
            resolve_fast_linker(
                LinkerChoice::Auto,
                "x86_64-pc-windows-msvc",
                &["x86_64-pc-windows-gnu".into()],
                Some(&path_var),
                Some(pathext),
            ),
            None
        );
        // Without `lld-link` on PATH, MSVC Auto falls back to `"system"`.
        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(
            resolve_fast_linker(
                LinkerChoice::Auto,
                "x86_64-pc-windows-msvc",
                &[],
                Some(empty.as_os_str()),
                Some(pathext),
            ),
            Some("system")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn linux_auto_linker_falls_back_when_cc_driver_rejects_fuse_ld() {
        use crate::seams::LinkerChoice;

        let dir = crate::chores::burrow::scratch_den("linux-fuse-ld");
        let tools = ["wild", "mold", "ld.lld"];
        for tool in tools {
            crate::chores::burrow::plant_files(&dir, &[(tool, b"stub")]);
            #[cfg(unix)]
            crate::chores::burrow::chmod(&dir.join(tool), 0o755);
        }
        let path_var = dir.clone().into_os_string();
        let pathext = OsStr::new(".EXE");

        // All three on PATH: driver accepts only `lld` -> skips `wild` and `mold`, selects `lld`.
        let mut probed = Vec::new();
        let picked = resolve_fast_linker_with_probe(
            LinkerChoice::Auto,
            "x86_64-unknown-linux-gnu",
            &[],
            Some(&path_var),
            Some(pathext),
            |name| {
                probed.push(name.to_string());
                name == "lld"
            },
        );
        assert_eq!(picked, Some(names::FAST_LINKER_AUTO_LLD));
        assert_eq!(probed, vec!["wild", "mold", "lld"]);

        // Driver rejects `wild` (e.g. GCC) but accepts `mold` -> picks `mold` without probing `lld`.
        let mut probed = Vec::new();
        let picked = resolve_fast_linker_with_probe(
            LinkerChoice::Auto,
            "x86_64-unknown-linux-gnu",
            &[],
            Some(&path_var),
            Some(pathext),
            |name| {
                probed.push(name.to_string());
                name == "mold"
            },
        );
        assert_eq!(picked, Some(names::FAST_LINKER_AUTO_MOLD));
        assert_eq!(probed, vec!["wild", "mold"]);

        // Driver rejects all three -> falls back to `"system"`.
        let picked = resolve_fast_linker_with_probe(
            LinkerChoice::Auto,
            "x86_64-unknown-linux-gnu",
            &[],
            Some(&path_var),
            Some(pathext),
            |_| false,
        );
        assert_eq!(picked, Some("system"));

        // Missing `cc` on PATH fails the real probe cleanly without spawning.
        assert!(!cc_supports_fuse_ld_in("mold", None, Some(&path_var), Some(pathext)));
        assert!(!cc_supports_fuse_ld_in("mold", Some(OsStr::new("/no/such/cc-binary")), Some(&path_var), Some(pathext)));

        #[cfg(unix)]
        {
            let count_file = dir.join("cc-count");
            let fake_cc = dir.join("fake-cc");
            let script = format!(
                "#!/bin/sh\necho x >> '{}'\nfor a in \"$@\"; do\n  case \"$a\" in\n    -fuse-ld=mold) exit 0 ;;\n  esac\ndone\nexit 1\n",
                count_file.display()
            );
            std::fs::write(&fake_cc, script).unwrap();
            crate::chores::burrow::chmod(&fake_cc, 0o755);
            assert!(cc_supports_fuse_ld_in("mold", Some(fake_cc.as_os_str()), Some(&path_var), None));
            assert!(cc_supports_fuse_ld_in("mold", Some(fake_cc.as_os_str()), Some(&path_var), None));
            assert!(!cc_supports_fuse_ld_in("wild", Some(fake_cc.as_os_str()), Some(&path_var), None));
            // `mold` was probed once (second call hit the cache) + `wild` once = 2 total runs.
            let runs = std::fs::read_to_string(&count_file).unwrap().lines().count();
            assert_eq!(runs, 2);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dev_early_cutoff_build_gate_isolates_release_lto_and_pgo() {
        assert!(dev_early_cutoff_eligible_for_build(false, false, false, true));
        assert!(!dev_early_cutoff_eligible_for_build(true, false, false, true));
        assert!(!dev_early_cutoff_eligible_for_build(false, true, false, true));
        assert!(!dev_early_cutoff_eligible_for_build(false, false, true, true));
        assert!(!dev_early_cutoff_eligible_for_build(false, false, false, false));
    }

    #[test]
    fn fast_deps_skip_build_gate_is_opt_in_and_isolates_release_lto_and_pgo() {
        assert!(fast_deps_skip_eligible_for_build(false, false, false, true));
        assert!(!fast_deps_skip_eligible_for_build(false, false, false, false));
        assert!(!fast_deps_skip_eligible_for_build(true, false, false, true));
        assert!(!fast_deps_skip_eligible_for_build(false, true, false, true));
        assert!(!fast_deps_skip_eligible_for_build(false, false, true, true));
    }

    #[test]
    fn profile_of_detects_grouped_short_release_flags_without_value_false_positives() {
        assert_eq!(profile_of("build", &words("-r")), "release");
        assert_eq!(profile_of("build", &words("-qr")), "release");
        assert_eq!(profile_of("build", &words("-vvr")), "release");
        assert_eq!(profile_of("build", &words("-rq")), "release");
        assert_eq!(profile_of("build", &words("-pr")), "dev");
        assert_eq!(profile_of("build", &words("-Fr")), "dev");
        assert_eq!(profile_of("build", &words("-Zrustdoc-map")), "dev");
        assert_eq!(profile_of("build", &words("-p -r")), "dev");
        assert_eq!(profile_of("build", &words("--package -r")), "dev");
        assert_eq!(profile_of("build", &words("-- -qr")), "dev");
    }

    #[test]
    fn build_advisories_flag_llvm_cache_switch_and_env_single_job_cap() {
        let env_one = env_of(&[(names::CARGO_BUILD_JOBS, "1")]);
        let env_multi = env_of(&[(names::CARGO_BUILD_JOBS, "4")]);
        let base = BuildAdvisoryInputs {
            codegen: Some(crate::seams::Backend::Llvm),
            codegen_class: true,
            has_depot: true,
            plugin_available: true,
            subcommand: "test",
            words: &[],
            env: &env_one,
            logical_cores: 14,
            quiet: false,
        };
        assert_eq!(build_advisories(&base), (true, true));
        // Explicit `-j 1` on the command line suppresses the inherited-env job note.
        let cli_j1 = words("-j 1");
        assert_eq!(build_advisories(&BuildAdvisoryInputs { words: &cli_j1, ..base }), (true, false));
        // Multi-job env or small host suppresses the single-job note.
        assert_eq!(build_advisories(&BuildAdvisoryInputs { env: &env_multi, ..base }), (true, false));
        assert_eq!(build_advisories(&BuildAdvisoryInputs { logical_cores: 2, ..base }), (true, false));
        // Default whizzler backend, uncached builds, check-only, or no installed plugin suppress LLVM cache note.
        assert_eq!(build_advisories(&BuildAdvisoryInputs { codegen: None, ..base }), (false, true));
        assert_eq!(build_advisories(&BuildAdvisoryInputs { has_depot: false, ..base }), (false, true));
        assert_eq!(build_advisories(&BuildAdvisoryInputs { codegen_class: false, ..base }), (false, true));
        assert_eq!(build_advisories(&BuildAdvisoryInputs { plugin_available: false, ..base }), (false, true));
        // Quiet and JSON output modes suppress both advisories.
        assert_eq!(build_advisories(&BuildAdvisoryInputs { quiet: true, ..base }), (false, false));
        let json_words = words("--message-format=json");
        assert_eq!(build_advisories(&BuildAdvisoryInputs { words: &json_words, ..base }), (false, false));
    }
}
