//! The Cargo front end (§2.6): plan → whole-tree restore → fast edit → Cargo with
//! bounded retries → summary → cast recording → fast-edit state.

pub mod aliases;
mod analysis;
pub mod cargo_facts;
mod cast_helpers;
mod check_fast;
mod cold;
pub mod config_layers;
pub mod inflight;
pub mod install_fast;
mod json_tee;
mod mtime_guard;
pub mod plan;
pub mod retry;
pub mod shelf_worker;
pub mod slot_lock;
pub mod summary;
pub(crate) mod upkeep;

use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime},
};

use wz_runtime::conductor::env_registry::flag_is_on;
use whizzler_depot::{CastRequest, CastTry, Depot, DepotError};

use crate::budget::{
    apply_frontend_jobs_override, apply_memory_ceiling, choose_budget, plan_cpu, plan_cpu_for_build,
    probe_host_memory, read_host_load_in, SeatBoard,
};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::aliases::{cargo_home_of, classify_subcommand, untangle_alias, ErrandKind, ResolvedCommand};
use crate::frontdesk::cast_helpers::{
    apply_cast_pgo_state, capture_cast_listing, clock_build, clock_frontend_phase, ensure_git_optional_locks,
};
use crate::frontdesk::config_layers::{build_flag_words, profile_chooses_incremental, ConfigLayers};
use crate::keys::flagfiles::files_in_flags;
use crate::frontdesk::install_fast::FastInstall;
use crate::frontdesk::plan::{
    dev_dylib_eligible_for_build, dev_early_cutoff_eligible_for_build, fast_deps_skip_eligible_for_build, hand_depot, hands_out_rlib, has_flag,
    host_macros_by_default, is_no_run_test_build, jobs_given, lazy_libs_policy, load_root_manifest, lto_mapping, manifest_home, option_values, path_with_first,
    profile_env_prefix, profile_folder, profile_lto_in, profile_of, quiet_of, release_like_in,
    shelf_config_id, silence_cargo_lto, sync_shelf_config_id, targets_of, user_lto_is_active, wholelib_note_text, with_jobs,
    DevDylibBuildInputs,
};
use crate::frontdesk::retry::{failed_crates, next_retry, note_retry, RetryCause, RetryLedger, RETRY_LIMIT_COUNT};
use crate::keys::{setup_print, wholelib_name, SetupFacts, LLVM_ENGINE};
use crate::rustcwrap::route::{nightly_gate_value, NightlyGate};
use crate::seams::{Backend, BuildFlags, BuildPlan, CargoRun, Ctx, HotOutcome, LinkerChoice, RunCode};
use crate::session::{read_journal, session_tmp_dir, spawn_crash_leftover_sweep, InterruptGuard, RunDir};
use crate::toolchain::{EngineVerdict, ToolchainPick};
use crate::voice::lines;

/// How long `cargo metadata` may take while planning.
const LAYOUT_WAIT: Duration = Duration::from_secs(60);
/// How long a synchronous cast recording may take.
const LISTING_WAIT: Duration = Duration::from_secs(300);
/// The host-macro generation exported while host macros are on.
const MACRO_EPOCH: &str = "1";
/// The host-macro optimisation level for release-like profiles (matches stock Cargo's
/// `[profile.release.build-override] opt-level = 0`).
const MACRO_OPT: &str = "0";
/// The host-macro optimisation level for debug/dev profiles.
const MACRO_OPT_DEBUG: &str = "0";

fn macro_opt_for_profile(release: bool) -> &'static str {
    if release { MACRO_OPT } else { MACRO_OPT_DEBUG }
}

/// Fast check whether any ancestor of `start` holds a `.git` entry (directory or gitfile),
/// letting non-Git crates skip `ConfigLayers` / `plan_cast` work immediately.
fn has_git_ancestor(start: &Path) -> bool {
    let mut cursor = Some(start);
    while let Some(dir) = cursor {
        if std::fs::symlink_metadata(dir.join(".git")).is_ok() {
            return true;
        }
        cursor = dir.parent();
    }
    false
}

#[cfg(target_os = "macos")]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_absolute()
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

#[cfg(target_os = "macos")]
fn xcode_clang_cache_key(env: &ConductorEnv, xcode_select_link: &Path, xcode_default_clang: &Path) -> Option<String> {
    if env.present_value("TOOLCHAINS").is_some() {
        return None;
    }
    let devdir = env.get(names::DEVELOPER_DIR).map(OsString::from).unwrap_or_default();
    let mut h = wz_runtime::conductor::sha256::Sha256::new();
    h.field(b"whizzler-xcode-clang/v1");
    h.field(devdir.as_encoded_bytes());
    if devdir.is_empty() {
        match std::fs::read_link(xcode_select_link) {
            Ok(target) => h.field(target.as_os_str().as_encoded_bytes()),
            Err(_) => h.field(b"no-xcode-select-link"),
        }
        h.field(crate::pool::berth::inode_stamp(xcode_select_link));
        h.field(crate::pool::berth::inode_stamp(xcode_default_clang));
    }
    Some(h.hex())
}

/// Resolves and caches the real Xcode/CLT `clang` binary on macOS under
/// `<home>/cache/xcode-clang.v1` so Rust link invocations bypass both `whizzler cc-alias`
/// and `/usr/bin/cc` (`xcrun`). Returns `None` when a custom `cc` sits ahead of `/usr/bin/cc`
/// on `PATH` or when resolution fails, letting `rustc` fall back cleanly to default `cc`.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_macos_linker_cached(home: &Path, env: &ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
    let real_cc = crate::nativecc::alias::seek_real_tool("cc", env, self_exe)?;
    if real_cc != Path::new("/usr/bin/cc") {
        return None;
    }
    let cache_key = xcode_clang_cache_key(
        env,
        Path::new("/var/db/xcode_select_link"),
        Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"),
    );
    let reprobe = flag_is_on(env.get(names::REPROBE));
    let cache_path = home.join("cache").join("xcode-clang.v1");
    if !reprobe
        && let Some(expected_key) = cache_key.as_deref()
        && let Ok(text) = std::fs::read_to_string(&cache_path)
        && let Some((cached_key, cached_clang)) = text.split_once('\n')
    {
        let candidate = Path::new(cached_clang.trim());
        if cached_key == expected_key && is_executable_file(candidate) {
            return Some(candidate.to_path_buf());
        }
    }
    let mut cmd = Command::new("/usr/bin/xcrun");
    cmd.args(["--find", "clang"]);
    env.apply(&mut cmd);
    let out = crate::toolfacts::run::run_bounded(&mut cmd, Duration::from_secs(10)).ok()?;
    let clang = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let candidate = Path::new(&clang);
    if !out.status.success() || !is_executable_file(candidate) {
        return None;
    }
    if let Some(cache_key) = cache_key {
        let payload = format!("{cache_key}\n{clang}\n");
        if let Some(parent) = cache_path.parent() {
            let _ = whizzler_depot::mint_owner_dirs(parent);
            let _ = whizzler_depot::swap_in_owner_note(&cache_path, payload.as_bytes());
        }
    }
    Some(candidate.to_path_buf())
}

#[cfg(target_os = "macos")]
fn xcode_ld_cache_key(env: &ConductorEnv, xcode_select_link: &Path, xcode_default_ld: &Path) -> Option<String> {
    if env.present_value("TOOLCHAINS").is_some() {
        return None;
    }
    let devdir = env.get(names::DEVELOPER_DIR).map(OsString::from).unwrap_or_default();
    let mut h = wz_runtime::conductor::sha256::Sha256::new();
    h.field(b"whizzler-xcode-ld/v1");
    h.field(devdir.as_encoded_bytes());
    if devdir.is_empty() {
        match std::fs::read_link(xcode_select_link) {
            Ok(target) => h.field(target.as_os_str().as_encoded_bytes()),
            Err(_) => h.field(b"no-xcode-select-link"),
        }
        h.field(crate::pool::berth::inode_stamp(xcode_select_link));
        h.field(crate::pool::berth::inode_stamp(xcode_default_ld));
    }
    Some(h.hex())
}

/// Resolves and caches the real Xcode/CLT `ld` (`ld64`) binary on macOS under
/// `<home>/cache/xcode-ld.v1` so eligible Rust link invocations bypass the clang driver
/// completely. Returns `None` when `TOOLCHAINS` is set, a custom `cc` sits ahead of
/// `/usr/bin/cc` on `PATH`, or resolution fails.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_macos_ld_cached(home: &Path, env: &ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
    if env.present_value("TOOLCHAINS").is_some() {
        return None;
    }
    let real_cc = crate::nativecc::alias::seek_real_tool("cc", env, self_exe)?;
    if real_cc != Path::new("/usr/bin/cc") {
        return None;
    }
    let cache_key = xcode_ld_cache_key(
        env,
        Path::new("/var/db/xcode_select_link"),
        Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld"),
    );
    let reprobe = flag_is_on(env.get(names::REPROBE));
    let cache_path = home.join("cache").join("xcode-ld.v1");
    if !reprobe
        && let Some(expected_key) = cache_key.as_deref()
        && let Ok(text) = std::fs::read_to_string(&cache_path)
        && let Some((cached_key, cached_ld)) = text.split_once('\n')
    {
        let candidate = Path::new(cached_ld.trim());
        if cached_key == expected_key && is_executable_file(candidate) {
            return Some(candidate.to_path_buf());
        }
    }
    let mut cmd = Command::new("/usr/bin/xcrun");
    cmd.args(["--find", "ld"]);
    env.apply(&mut cmd);
    let out = crate::toolfacts::run::run_bounded(&mut cmd, Duration::from_secs(10)).ok()?;
    let ld = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let candidate = Path::new(&ld);
    if !out.status.success() || !is_executable_file(candidate) {
        return None;
    }
    if let Some(cache_key) = cache_key {
        let payload = format!("{cache_key}\n{ld}\n");
        if let Some(parent) = cache_path.parent() {
            let _ = whizzler_depot::mint_owner_dirs(parent);
            let _ = whizzler_depot::swap_in_owner_note(&cache_path, payload.as_bytes());
        }
    }
    Some(candidate.to_path_buf())
}

/// Prepends whizzler's native C/C++ alias dir to `PATH` without touching disk,
/// matching `nativecc::prepare`'s `PATH` shaping so the early whole-tree replay key
/// matches recordings captured after `nativecc::prepare`.
fn apply_native_alias_path(
    env: &mut ConductorEnv,
    ctx: &Ctx,
    depot: Option<&Depot>,
    layers: Option<&ConfigLayers>,
) {
    #[cfg(any(unix, windows))]
    {
        if ctx.knobs.cc_off
            || depot.is_none()
            || (!(ctx.knobs.cc_builtin || ctx.knobs.cc_metal_explicit)
                && crate::nativecc::external_cc_wrapper_configured_with_layers(env, layers))
        {
            return;
        }
        let aliases = crate::nativecc::alias::shim_den_path(&ctx.home, &ctx.self_exe);
        let mut dirs = vec![aliases.clone()];
        if let Some(path) = env.get(names::PATH) {
            dirs.extend(std::env::split_paths(path).filter(|d| *d != aliases));
        }
        if let Ok(path) = std::env::join_paths(dirs) {
            env.set(names::PATH, path);
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (env, ctx, depot, layers);
    }
}

/// Classification of non-internal (`!__WHIZZLER_*`) environment differences between the
/// early `plan_cast` snapshot and the post-`nativecc::prepare` environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CastEnvDiff {
    /// Every non-internal environment entry is identical.
    Unchanged,
    /// Only `nativecc::prepare`'s ccache hook variables (`CCACHE_NODIRECT`,
    /// `CCACHE_COMPILERCHECK`) changed, which do not enter the cast portable/bound key.
    CcacheOnly,
    /// At least one other non-internal environment entry changed.
    Other,
}

fn is_ccache_hook_var(name: &OsStr) -> bool {
    let bytes = name.as_encoded_bytes();
    if cfg!(windows) {
        bytes.eq_ignore_ascii_case(b"CCACHE_NODIRECT") || bytes.eq_ignore_ascii_case(b"CCACHE_COMPILERCHECK")
    } else {
        bytes == b"CCACHE_NODIRECT" || bytes == b"CCACHE_COMPILERCHECK"
    }
}

fn cast_env_diff(before: &[(OsString, OsString)], after: &[(OsString, OsString)]) -> CastEnvDiff {
    fn collect_visible(pairs: &[(OsString, OsString)]) -> Vec<(&OsStr, &OsStr)> {
        let prefix = names::HANDOFF_FAMILY.as_bytes();
        let mut visible: Vec<(&OsStr, &OsStr)> = pairs
            .iter()
            .filter_map(|(name, value)| {
                let bytes = name.as_encoded_bytes();
                let internal = bytes.len() >= prefix.len()
                    && if cfg!(windows) {
                        bytes[..prefix.len()].eq_ignore_ascii_case(prefix)
                    } else {
                        &bytes[..prefix.len()] == prefix
                    };
                (!internal).then_some((name.as_os_str(), value.as_os_str()))
            })
            .collect();
        visible.sort_unstable();
        visible
    }
    let a = collect_visible(before);
    let b = collect_visible(after);
    if a == b {
        return CastEnvDiff::Unchanged;
    }
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else if a[i].0 == b[j].0 {
            if !is_ccache_hook_var(a[i].0) {
                return CastEnvDiff::Other;
            }
            i += 1;
            j += 1;
        } else if a[i].0 < b[j].0 {
            if !is_ccache_hook_var(a[i].0) {
                return CastEnvDiff::Other;
            }
            i += 1;
        } else {
            if !is_ccache_hook_var(b[j].0) {
                return CastEnvDiff::Other;
            }
            j += 1;
        }
    }
    while i < a.len() {
        if !is_ccache_hook_var(a[i].0) {
            return CastEnvDiff::Other;
        }
        i += 1;
    }
    while j < b.len() {
        if !is_ccache_hook_var(b[j].0) {
            return CastEnvDiff::Other;
        }
        j += 1;
    }
    CastEnvDiff::CcacheOnly
}

/// Returns `true` when every non-internal (`__WHIZZLER_*`) environment entry matches
/// between two `ConductorEnv::pairs()` snapshots, ignoring order.
#[cfg(test)]
fn cast_env_unchanged(before: &[(OsString, OsString)], after: &[(OsString, OsString)]) -> bool {
    cast_env_diff(before, after) == CastEnvDiff::Unchanged
}

fn builtin_subcommand_name(word: &str) -> Option<&'static str> {
    Some(match word {
        "build" | "b" => "build",
        "check" | "c" => "check",
        "test" | "t" => "test",
        "run" | "r" => "run",
        "bench" => "bench",
        "clippy" => "clippy",
        "doc" | "d" => "doc",
        "rustc" => "rustc",
        "rustdoc" => "rustdoc",
        "install" => "install",
        "fix" => "fix",
        "package" => "package",
        "publish" => "publish",
        "remove" | "rm" => "remove",
        _ => return None,
    })
}

/// Resolves Cargo subcommands without walking ancestor `.cargo/config*` paths for
/// built-in verbs and Cargo shorthands (which Cargo forbids aliases from shadowing).
fn resolve_subcommand(sub: &OsStr, args: &[OsString], cwd: &Path, env: &ConductorEnv) -> ResolvedCommand {
    if let Some(word) = sub.to_str()
        && let Some(canonical) = builtin_subcommand_name(word)
    {
        return ResolvedCommand { subcommand: canonical.to_string(), args: args.to_vec() };
    }
    untangle_alias(sub, args, cwd, env)
}

/// Memoizes `ProjectFacts` across repeated `depot.plan_cast` calls within a single
/// front-end invocation, avoiding duplicate `.cargo/config*` and `Cargo.toml` walks.
struct CachedCargoFacts<'a> {
    inner: &'a cargo_facts::ProjectFacts,
    moves_yard: RefCell<HashMap<PathBuf, bool>>,
    tops: RefCell<HashMap<PathBuf, Option<PathBuf>>>,
}

impl<'a> CachedCargoFacts<'a> {
    fn new(inner: &'a cargo_facts::ProjectFacts) -> Self {
        Self {
            inner,
            moves_yard: RefCell::new(HashMap::new()),
            tops: RefCell::new(HashMap::new()),
        }
    }
}

impl whizzler_depot::CargoFacts for CachedCargoFacts<'_> {
    fn config_moves_yard(&self, dir: &Path) -> bool {
        if let Some(&cached) = self.moves_yard.borrow().get(dir) {
            return cached;
        }
        let ans = self.inner.config_moves_yard(dir);
        self.moves_yard.borrow_mut().insert(dir.to_path_buf(), ans);
        ans
    }

    fn tree_top(&self, dir: &Path) -> Option<PathBuf> {
        if let Some(cached) = self.tops.borrow().get(dir) {
            return cached.clone();
        }
        let ans = self.inner.tree_top(dir);
        self.tops.borrow_mut().insert(dir.to_path_buf(), ans.clone());
        ans
    }
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while let Some(&b) = bytes.get(*i) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        } else {
            break;
        }
    }
}

fn scan_plain_json_str<'a>(bytes: &'a [u8], i: &mut usize) -> Option<&'a str> {
    if bytes.get(*i) != Some(&b'"') {
        return None;
    }
    *i += 1;
    let start = *i;
    while let Some(&b) = bytes.get(*i) {
        match b {
            b'"' => {
                let out = std::str::from_utf8(&bytes[start..*i]).ok()?;
                *i += 1;
                return Some(out);
            }
            // Escaped strings fall back to full JSON parsing in `adopt_restored_hot_shape`.
            b'\\' => return None,
            _ => *i += 1,
        }
    }
    None
}

fn skip_json_string(bytes: &[u8], i: &mut usize) -> bool {
    if bytes.get(*i) != Some(&b'"') {
        return false;
    }
    *i += 1;
    while let Some(&b) = bytes.get(*i) {
        match b {
            b'"' => {
                *i += 1;
                return true;
            }
            b'\\' => {
                *i += 1;
                if *i >= bytes.len() {
                    return false;
                }
                *i += 1;
            }
            _ => *i += 1,
        }
    }
    false
}

fn skip_json_value(bytes: &[u8], i: &mut usize) -> bool {
    skip_ws(bytes, i);
    let Some(&first) = bytes.get(*i) else { return false };
    match first {
        b'"' => skip_json_string(bytes, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            while let Some(&b) = bytes.get(*i) {
                match b {
                    b'"' => {
                        if !skip_json_string(bytes, i) {
                            return false;
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        *i += 1;
                        if depth == 0 {
                            return true;
                        }
                    }
                    _ => *i += 1,
                }
            }
            false
        }
        _ => {
            let start = *i;
            while let Some(&b) = bytes.get(*i) {
                if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    break;
                }
                *i += 1;
            }
            *i > start
        }
    }
}

/// Extracts the top-level `"shape"` string from `hot-state.json` without allocating
/// a `serde_json::Value` tree. Returns `None` on missing, escaped, or malformed input
/// so callers fall back to `adopt_restored_hot_shape`.
fn hot_state_top_level_shape(bytes: &[u8]) -> Option<&str> {
    let mut i = 0;
    skip_ws(bytes, &mut i);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut found = None;
    loop {
        skip_ws(bytes, &mut i);
        if bytes.get(i) == Some(&b'}') {
            return found;
        }
        let key = scan_plain_json_str(bytes, &mut i)?;
        skip_ws(bytes, &mut i);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i += 1;
        skip_ws(bytes, &mut i);
        if key == "shape" {
            found = Some(scan_plain_json_str(bytes, &mut i)?);
        } else if !skip_json_value(bytes, &mut i) {
            return None;
        }
        skip_ws(bytes, &mut i);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b'}') => return found,
            _ => return None,
        }
    }
}

/// Checks whether the built profile sets `incremental` while reusing an already-read
/// and parsed root manifest, avoiding a second read/parse of `<tree_top>/Cargo.toml`.
/// Falls back to `profile_chooses_incremental` with `tree_top` only when cross-layer
/// `inherits` between the manifest and `layers` could affect the answer.
fn profile_chooses_incremental_with_manifest(
    env: &ConductorEnv,
    tree_top: Option<&Path>,
    root_manifest: &mut Option<toml_edit::DocumentMut>,
    manifest_loaded: &mut bool,
    layers: &ConfigLayers,
    profile: &str,
) -> bool {
    if !*manifest_loaded {
        *root_manifest = load_root_manifest(tree_top);
        *manifest_loaded = true;
    }
    let Some(doc) = root_manifest.as_ref() else {
        return profile_chooses_incremental(env, None, layers, profile);
    };
    let mut name = profile.to_string();
    let mut saw_manifest_inherits = false;
    for _ in 0..8 {
        if env.get(&format!("{}INCREMENTAL", profile_env_prefix(&name))).is_some() {
            return true;
        }
        let table = doc.get("profile").and_then(|p| p.get(&name));
        if table.is_some_and(|t| t.get("incremental").is_some()) {
            return true;
        }
        let inherited = table
            .and_then(|t| t.get("inherits"))
            .and_then(toml_edit::Item::as_str)
            .map(str::to_string);
        if inherited.is_some() {
            saw_manifest_inherits = true;
        }
        name = match (inherited, name.as_str()) {
            (Some(parent), _) => parent,
            (None, "test") => "dev".into(),
            (None, "bench") => "release".into(),
            _ => break,
        };
    }
    let any_manifest_incremental_or_inherits = doc
        .get("profile")
        .and_then(toml_edit::Item::as_table_like)
        .is_some_and(|profiles| {
            profiles
                .iter()
                .any(|(_, table)| table.get("incremental").is_some() || table.get("inherits").is_some())
        });
    if saw_manifest_inherits || any_manifest_incremental_or_inherits {
        return profile_chooses_incremental(env, tree_top, layers, profile);
    }
    profile_chooses_incremental(env, None, layers, profile)
}

#[cfg(test)]
fn maybe_adopt_restored_hot_shape(shelf: &Path, restored_shape: Option<&str>, shape_fn: impl FnOnce() -> Option<String>) {
    maybe_adopt_restored_hot_shape_for(shelf, false, restored_shape, shape_fn);
}

fn maybe_adopt_restored_hot_shape_for(shelf: &Path, is_test: bool, restored_shape: Option<&str>, shape_fn: impl FnOnce() -> Option<String>) {
    if let Some(known) = restored_shape {
        if let Some(shape) = shape_fn() && known != shape {
            crate::hotedit::state::adopt_restored_hot_shape_for(shelf, &shape, is_test);
        }
        return;
    }
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let state_path = crate::hotedit::state::hot_state_file_for(&delta_dir, is_test);
    if !state_path.is_file() { return; }
    let Some(shape) = shape_fn() else { return };
    if let Ok(bytes) = std::fs::read(&state_path) && hot_state_top_level_shape(&bytes) != Some(shape.as_str()) {
        crate::hotedit::state::adopt_restored_hot_shape_for(shelf, &shape, is_test);
    }
}

/// Computes optional config-path and canonical-cwd overrides from pre-discovered
/// [`crate::toolfacts::cargo_layout::DiscoveredConfigs`].
///
/// Only reuses `discovered.all_files` when `cwd == discovered.canon_cwd` so symlinked
/// lexical `cwd`s fall back to walking lexical ancestors.
type CastConfigOverrides = (Option<Vec<PathBuf>>, Option<Vec<(PathBuf, Vec<u8>)>>, Option<PathBuf>);

fn cast_request_config_overrides(
    cwd: &Path,
    ctx_configs: Option<&crate::toolfacts::cargo_layout::DiscoveredConfigs>,
) -> CastConfigOverrides {
    let matching = ctx_configs.filter(|d| cwd == d.canon_cwd);
    let config_paths_for_cast = matching.map(|d| d.all_files.clone());
    let config_contents_for_cast = matching.and_then(|d| d.raw_config_contents());
    let canon_cwd_for_cast = ctx_configs.map(|d| d.canon_cwd.clone());
    (config_paths_for_cast, config_contents_for_cast, canon_cwd_for_cast)
}

/// Runs a Cargo-driving command end to end.
pub fn drive(ctx: &Ctx, run: CargoRun) -> RunCode {
    drive_with_env(ctx, run, crate::envplan::user_child_env())
}

/// Like [`drive`], reusing the `ConductorEnv` already collected by `run_user_command`
/// so the process environment is not cloned twice.
pub(crate) fn drive_with_env(ctx: &Ctx, run: CargoRun, base: ConductorEnv) -> RunCode {
    let resolved = resolve_subcommand(&run.subcommand, &run.args, &ctx.cwd, &base);
    let class = classify_subcommand(&resolved.subcommand);
    let v2 = run.flags.codegen == Some(Backend::WhizzlerV2);
    let (found, searched) = crate::toolchain::seek_engine(ctx, v2);
    if v2 && class != ErrandKind::Other && found.is_none() {
        let reason = match &ctx.knobs.v2_plugin {
            Some(path) => format!("WHIZZLER_V2_PLUGIN={} is not a file", path.display()),
            None => lines::reason_no_plugin(&searched),
        };
        return ctx.voice.failure(&lines::v2_unavailable(&reason, Some("set WHIZZLER_V2_PLUGIN to the v2 plugin file".into())));
    }
    let pick = match crate::toolchain::pick_toolchain(ctx, &base, found.as_deref()) {
        Ok(pick) => pick,
        Err(said) => return ctx.voice.failure(&said),
    };
    let mut env = base;
    pin_toolchain(&mut env, &pick);
    if class == ErrandKind::Other {
        let mut words = vec![OsString::from(&resolved.subcommand)];
        words.extend(resolved.args.iter().cloned());
        return hand_to_cargo(ctx, &pick.cargo, &words, &env);
    }
    if resolved.subcommand == "install" {
        let flags = run.flags.clone();
        let mut build = |words: &[OsString]| drive(ctx, CargoRun { subcommand: "build".into(), args: words.to_vec(), flags: flags.clone() });
        if let FastInstall::Done(code) = install_fast::try_fast_install(ctx, &resolved.args, &pick.cargo, &env, &mut build) {
            return code;
        }
    }
    let errand = BuildErrand { flags: &run.flags, subcommand: resolved.subcommand, words: resolved.args, class, pick, found, searched };
    cold::drive(errand, ctx, env)
}

/// `RUSTC`, `RUSTDOC`, `RUSTUP_TOOLCHAIN`, `PATH` and the dynamic-library path of the toolchain.
fn pin_toolchain(env: &mut ConductorEnv, pick: &ToolchainPick) {
    env.set(names::RUSTC, &pick.rustc);
    env.set(names::RUSTDOC, &pick.rustdoc);
    if let Some(name) = &pick.name {
        env.set(names::RUSTUP_TOOLCHAIN, name);
    }
    if cfg!(windows)
        && let Some(path) = path_with_first(&pick.lib_dir(), env.get(names::PATH))
    {
        env.set(names::PATH, path);
    }
    if let Some(path) = path_with_first(&pick.tools_dir(), env.get(names::PATH)) {
        env.set(names::PATH, path);
    }
    if cfg!(target_os = "macos")
        && let Some(path) = path_with_first(&pick.lib_dir(), env.get(names::DYLD_FALLBACK_LIBRARY_PATH))
    {
        env.set(names::DYLD_FALLBACK_LIBRARY_PATH, path);
    }
}

/// Runs Cargo with inherited streams.
fn hand_to_cargo(ctx: &Ctx, cargo: &Path, words: &[OsString], env: &ConductorEnv) -> RunCode {
    let mut cmd = Command::new(cargo);
    cmd.args(words);
    env.apply(&mut cmd);
    match cmd.status() {
        Ok(status) => RunCode::from_child_exit(status),
        Err(e) => {
            ctx.voice.say_error(&lines::spawn_failed(cargo, &e.to_string()));
            RunCode::TOOL_MISSING
        }
    }
}

/// One build-class command after alias resolution and toolchain choice.
struct BuildErrand<'a> {
    flags: &'a BuildFlags,
    subcommand: String,
    words: Vec<OsString>,
    class: ErrandKind,
    pick: ToolchainPick,
    found: Option<PathBuf>,
    searched: Vec<PathBuf>,
}

/// The codegen policy that enters the configuration ID.
struct Policy {
    eh: bool,
    explicit_eh: bool,
    eh_msvc: bool,
    foreign: bool,
    relocate: bool,
    profile: String,
}

fn refresh_setup(plan: &mut BuildPlan, policy: &Policy) -> String {
    let epoch = plan.env.text(names::GEN_MACRO_EPOCH).map(str::to_string);
    let opt = plan.env.text(names::GEN_MACRO_OPT).map(str::to_string);
    let facts = SetupFacts {
        engine_id: &plan.engine_id, landing_pads: policy.eh, landing_pads_msvc: policy.eh_msvc,
        foreign: policy.foreign, macro_epoch: epoch.as_deref(), macro_opt: opt.as_deref(),
        tier: Some(&policy.profile), relocate: policy.relocate, env: &plan.env,
    };
    let print = setup_print(&facts);
    let shelf_id = shelf_config_id(&facts, policy.explicit_eh);
    plan::finish_setup(plan, print, shelf_id)
}

fn put_switch(env: &mut ConductorEnv, name: &str, on: bool) {
    if on {
        env.set(name, "1");
    } else {
        env.remove(name);
    }
}

/// §3.2.2: a cold build runs without Cargo incremental (so workspace units take the
/// depot route), unless `WHIZZLER_COLD_INCREMENTAL` keeps it or the user chose a setting
/// (`CARGO_INCREMENTAL`, `CARGO_BUILD_INCREMENTAL`, `build.incremental` in a config layer,
/// or the built profile's `incremental` in the manifest, a config layer or the environment).
fn cold_drops_incremental(cold: bool, keep: bool, env: &ConductorEnv, config_chooses: bool) -> bool {
    cold && !keep && !config_chooses && env.get(names::CARGO_INCREMENTAL).is_none() && env.get(names::CARGO_BUILD_INCREMENTAL).is_none()
}

/// The yard is cold when it does not exist yet or is empty.
fn yard_is_cold(yard: &Path) -> bool {
    std::fs::read_dir(yard).map_or(true, |mut entries| entries.next().is_none())
}

/// The shelf is cold when the yard is empty, the shelf does not exist yet, or Cargo
/// has no fingerprint/incremental state in the shelf (for example right after a
/// portable `cast` restore that only places build outputs and `.whizzler-cast-head`).
#[cfg(test)]
fn shelf_is_cold(yard: &Path, shelf: &Path) -> bool {
    if !shelf.is_dir() {
        return true;
    }
    shelf_is_cold_existing(yard, shelf)
}

/// Like [`shelf_is_cold`] when the caller already verified `shelf.is_dir()`.
fn shelf_is_cold_existing(yard: &Path, shelf: &Path) -> bool {
    if !shelf.starts_with(yard) && yard_is_cold(yard) {
        return true;
    }
    // A detached Cargo listing can recreate empty directories, invoked.timestamp
    // and a diagnostic after target was deleted. None is a completed unit.
    let incremental = shelf.join("incremental");
    let legacy = shelf.join(".fingerprint");
    if (shelf.join(plan::SHELF_CONFIG_ID_LEAF).is_file() && (incremental.is_dir() || legacy.is_dir()))
        || !yard_is_cold(&incremental)
        || std::fs::read_dir(legacy).is_ok_and(|mut units| units.any(|unit| unit.is_ok_and(|u| has_fingerprint(&u.path()))))
    {
        return false;
    }
    if let Ok(pkgs) = std::fs::read_dir(shelf.join("build")) {
        for pkg in pkgs.flatten() {
            if !pkg.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            if let Ok(hashes) = std::fs::read_dir(pkg.path()) {
                for hash in hashes.flatten() {
                    if hash.file_type().is_ok_and(|t| t.is_dir()) && has_fingerprint(&hash.path().join("fingerprint")) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn has_fingerprint(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|mut entries| {
        entries.any(|entry| entry.is_ok_and(|e| e.path().extension().is_some_and(|s| s == "json")))
    })
}

impl BuildErrand<'_> {
    fn carry_out(self, ctx: &Ctx, mut env: ConductorEnv, mut cold_prep: Option<cold::ColdPrep<'_>>) -> RunCode {
        let voice = &ctx.voice;
        let knobs = &ctx.knobs;
        let build_started_us = crate::session::epoch_micros();
        let tests = self.class == ErrandKind::Tests;
        let codegen_class = matches!(self.class, ErrandKind::Codegen | ErrandKind::Tests);

        let v2 = self.flags.codegen == Some(Backend::WhizzlerV2);
        let mut plugin = None;
        let mut plugin_blake3 = None;
        let mut engine_id = LLVM_ENGINE.to_string();
        if self.flags.codegen != Some(Backend::Llvm) {
            match crate::toolchain::judge_engine(ctx, v2, &env, &self.pick, self.found.as_deref(), &self.searched) {
                EngineVerdict::Ready { plugin: path, engine_id: id, blake3_hex, untrusted } => {
                    if let Some(why) = untrusted
                        && voice.once("untrusted-plugin")
                    {
                        voice.say_warn(&lines::untrusted_plugin_allowed(&path, &why));
                    }
                    plugin = Some(path);
                    plugin_blake3 = Some(blake3_hex);
                    engine_id = id;
                }
                EngineVerdict::Unavailable { reason, hint } if v2 => {
                    return voice.failure(&lines::v2_unavailable(&reason, hint));
                }
                EngineVerdict::Unavailable { reason, hint } if codegen_class => {
                    if knobs.strict || knobs.fallback.forbids_all() {
                        let said = if knobs.strict { lines::fallback_refused(lines::ENTIRE_TREE_WORDS, &reason) } else { lines::fallback_refused_forbid(lines::ENTIRE_TREE_WORDS, &reason) };
                        return voice.failure(&said);
                    }
                    voice.say_warn(&lines::fallback_whole_build(&reason, hint.as_deref()));
                }
                EngineVerdict::Unavailable { .. } => {}
            }
        }

        let user_generic_cache = env.get(names::GENERIC_CACHE).is_some();
        let mut depot = None;
        if self.flags.uncached {
            env.set(names::CACHE_BYPASS, "1");
        } else {
            match whizzler_depot::claim_root(&ctx.cwd) {
                Ok(claimed) => depot = Some(Depot::from_claimed(claimed)),
                Err((_, DepotError::NotADepot { root, why })) => {
                    if voice.once("not-a-depot") {
                        voice.say_warn(&lines::build_without_depot(&root, &why));
                    }
                    env.set(names::CACHE_BYPASS, "1");
                }
                Err((choice, e)) => {
                    // D10.4: a dangling root is announced once, by the depot itself.
                    if !e.is_dangling_root() && voice.once("depot-unusable") {
                        voice.say_warn(&lines::depot_unusable(&choice.path, &e.to_string()));
                    }
                    env.set(names::CACHE_BYPASS, "1");
                }
            }
        }
        hand_depot(&mut env, depot.as_ref().map(Depot::root), user_generic_cache);

        let words = self.words.clone();
        let sub = self.subcommand.clone();
        let effective_cwd = match option_values(&words, "-C", None).pop() {
            Some(dir) => ctx.cwd.join(dir),
            None => ctx.cwd.clone(),
        };
        let project = manifest_home(&words, &ctx.cwd);
        let cargo_home = cargo_home_of(&env);
        let layout_started_us = crate::session::epoch_micros();
        let (layout, mut root_manifest, layout_configs) =
            crate::toolfacts::cargo_layout::cargo_layout_for_build_full(
                &project,
                &effective_cwd,
                &words,
                &env,
                cargo_home.as_deref(),
                crate::toolfacts::cargo_layout::ProbeCargo {
                    toolchain: self.pick.name.as_deref(),
                    cargo_bin: Some(self.pick.cargo.as_path()),
                },
                LAYOUT_WAIT,
            );
        clock_frontend_phase("cargo-layout", layout_started_us);
        let tree_top = layout.as_ref().map(|l| l.tree_top.clone());
        let same_cwd = effective_cwd == ctx.cwd;
        let mut ctx_configs = layout_configs.filter(|_| same_cwd);
        let targets = targets_of(&words);
        let profile = profile_of(&sub, &words);
        let explicit_yard = option_values(&words, "--target-dir", None).pop().map(|d| effective_cwd.join(d));
        let has_explicit_yard = explicit_yard.is_some();
        let scratch = sub == "install"
            && explicit_yard.is_none()
            && env.present_value(names::CARGO_TARGET_DIR).is_none()
            && !has_flag(&words, &["--path"]);
        let (yard, yard_is_scratch) = if scratch {
            let tmp = session_tmp_dir(&env);
            let token = crate::session::mint_token_hex();
            (tmp.join(format!("wz-install-{}", &token[..token.len().min(16)])), true)
        } else {
            let yard = explicit_yard.or_else(|| layout.as_ref().map(|l| l.yard.clone())).unwrap_or_else(|| project.join("target"));
            (yard, false)
        };
        if yard_is_scratch {
            env.set(names::CARGO_TARGET_DIR, &yard);
        }
        let mut shelf = yard.clone();
        if let Some(target) = targets.first() {
            shelf.push(target);
        }
        shelf.push(profile_folder(&profile));

        let _slot_lease = slot_lock::maybe_lease_slot(
            &ctx.home, &sub, has_explicit_yard, yard_is_scratch, &yard, &shelf,
            tree_top.as_deref().unwrap_or(&project), profile_folder(&profile), targets.first().map(String::as_str), &env,
        );
        let (yard, shelf) = match &_slot_lease {
            Some(lease) => {
                env.set(names::CARGO_TARGET_DIR, &lease.yard);
                let mut s = lease.yard.clone();
                if let Some(target) = targets.first() { s.push(target); }
                s.push(profile_folder(&profile));
                (lease.yard.clone(), s)
            }
            None => (yard, shelf),
        };
        let host = self.pick.host.clone();
        let policy = Policy {
            eh: self.flags.landing_pads || tests,
            explicit_eh: self.flags.landing_pads,
            eh_msvc: (self.flags.landing_pads || tests) && (host.ends_with("-windows-msvc") || targets.iter().any(|t| t.ends_with("-windows-msvc"))),
            foreign: targets.iter().any(|t| *t != host),
            relocate: !knobs.remap_off && tree_top.is_some(),
            profile: profile.clone(),
        };
        let macros_on = match self.flags.macros {
            Some(Backend::Whizzler | Backend::WhizzlerV2) => true,
            Some(Backend::Llvm) => false,
            None if knobs.macro_off => false,
            None if knobs.macro_force => true,
            None => host_macros_by_default(&host),
        };

        if let Some(previous) = env.text(names::RUSTC_WRAPPER)
            && Path::new(previous) != ctx.self_exe
            && voice.once("wrapper-replaced")
        {
            voice.say_note(&lines::wrapper_replaced(previous));
        }
        env.set(names::RUSTC_WRAPPER, &ctx.self_exe);
        env.remove(names::CARGO_BUILD_RUSTC_WRAPPER);
        env.set(names::ROLE_WRAPPER, "1");
        if let Some(prep) = cold_prep.as_mut() {
            prep.try_set_ready_identity(&mut env);
        } else {
            env.set(names::TC_FINGERPRINT, self.pick.tc_print_cached(&ctx.home));
        }
        env.set(names::TC_HOST, &host);
        if !self.pick.release.is_empty() {
            env.set(names::TC_RELEASE, &self.pick.release);
        }
        if let Some(commit) = &self.pick.commit {
            env.set(names::TC_COMMIT, commit);
        }
        let gate = if env.text(names::RUSTC_BOOTSTRAP) == Some("-1") {
            NightlyGate::Closed
        } else if self.pick.nightly {
            NightlyGate::Open
        } else {
            NightlyGate::PluginUnits
        };
        match nightly_gate_value(gate) {
            Some(v) => env.set(names::TC_BOOTSTRAP, v),
            None => env.remove(names::TC_BOOTSTRAP),
        }
        env.set(names::GEN_ENGINE, &engine_id);
        if v2 {
            env.set(names::STRICT, "1");
        }
        match (&plugin, codegen_class) {
            (Some(p), true) => {
                env.set(names::GEN_DYLIB, p);
                if let Some(b3) = plugin_blake3.as_deref().filter(|s| !s.is_empty()) {
                    env.set(names::BACKEND_BLAKE3, b3);
                } else {
                    env.remove(names::BACKEND_BLAKE3);
                }
                if cfg!(windows)
                    && let Some(dir) = p.parent()
                    && !dir.as_os_str().is_empty()
                    && let Some(path) = path_with_first(dir, env.get(names::PATH))
                {
                    env.set(names::PATH, path);
                }
            }
            _ => {
                env.remove(names::GEN_DYLIB);
                env.remove(names::BACKEND_BLAKE3);
            }
        }
        put_switch(&mut env, names::GEN_EH, policy.eh);
        put_switch(&mut env, names::GEN_EH_MSVC, policy.eh_msvc);
        put_switch(&mut env, names::GEN_FOREIGN, policy.foreign);
        let mut manifest_loaded = root_manifest.is_some();
        let release = if matches!(profile.as_str(), "release" | "bench") {
            true
        } else if matches!(profile.as_str(), "dev" | "test") {
            false
        } else {
            if !manifest_loaded {
                root_manifest = load_root_manifest(tree_top.as_deref());
                manifest_loaded = true;
            }
            release_like_in(root_manifest.as_ref(), &profile)
        };
        if macros_on {
            env.set(names::GEN_MACRO_EPOCH, MACRO_EPOCH);
        }
        env.set(names::GEN_MACRO_OPT, macro_opt_for_profile(release));
        env.set(names::GEN_TIER, &profile);
        put_switch(&mut env, names::TREE_REMAP, policy.relocate);
        if let Some(top) = &tree_top {
            env.set(names::TREE_TOP, top);
        }
        env.set(names::TREE_YARD, &yard);
        let in_git_tree = has_git_ancestor(tree_top.as_deref().unwrap_or(&ctx.cwd))
            || (tree_top.as_deref() != Some(ctx.cwd.as_path()) && has_git_ancestor(&ctx.cwd))
            || ctx_configs
                .as_ref()
                .is_some_and(|d| d.canon_cwd != ctx.cwd && has_git_ancestor(&d.canon_cwd));
        let cast_eligible = (self.class == ErrandKind::Codegen
            || matches!(sub.as_str(), "check" | "c")
            || (self.class == ErrandKind::Tests && is_no_run_test_build(&words)))
            && (in_git_tree || flag_is_on(env.get(names::REPLAY_TRACE)));
        let mut layers = if cast_eligible && depot.is_some() {
            let discovered = ctx_configs.get_or_insert_with(|| {
                let canon_cwd = crate::toolfacts::cargo_layout::canonical_clean(&ctx.cwd);
                crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&canon_cwd, cargo_home.as_deref())
            });
            if ctx.cwd == discovered.canon_cwd {
                Some(ConfigLayers::from_discovered(&ctx.cwd, discovered, &words))
            } else {
                Some(ConfigLayers::gather(&ctx.cwd, cargo_home.as_deref(), &words))
            }
        } else {
            None
        };

        let is_v2_engine = v2 || engine_id.starts_with(crate::toolchain::V2_PREFIX);

        // Zero-knob auto fast linker resolution (`--linker` > `WHIZZLER_LINKER` > `auto`).
        let linker_choice = self
            .flags
            .linker
            .or_else(|| knobs.linker.as_deref().and_then(LinkerChoice::parse))
            .unwrap_or(LinkerChoice::Auto);
        if let Some(choice_flag) = self.flags.linker {
            env.set(names::LINKER, choice_flag.as_str());
        }
        if let Some(resolved_linker) = crate::toolfacts::linker_probe::resolve_fast_linker_cached(
            &ctx.home, linker_choice, &host, &targets, env.get("CC"), env.get(names::PATH), env.get(names::PATHEXT),
        ) {
            env.set(names::FAST_LINKER, resolved_linker);
        } else {
            env.remove(names::FAST_LINKER);
        }

        // Fail-closed auto dev-dylib eligibility for third-party `-O0` registry crates.
        if self.flags.no_dev_dylib {
            env.remove(names::DEV_DYLIB);
        }
        let dev_dylib_ok = dev_dylib_eligible_for_build(&DevDylibBuildInputs {
            host: &host,
            targets: &targets,
            release,
            no_dev_dylib_flag: self.flags.no_dev_dylib,
            env_dev_dylib: knobs.dev_dylib,
            has_custom_linker: linker_choice != LinkerChoice::Auto && linker_choice != LinkerChoice::Ld64,
            publishes_rlib: hands_out_rlib(&sub, &words, &project),
        });
        put_switch(&mut env, names::DEV_DYLIB_ACTIVE, dev_dylib_ok);

        if plugin.is_some() {
            let user_lto = env.text(names::LTO).is_some_and(|v| !v.trim().is_empty());
            let lto_setting = if env.text(&format!("{}LTO", profile_env_prefix(&profile))).is_some() {
                profile_lto_in(&env, None, &profile)
            } else {
                if !manifest_loaded {
                    root_manifest = load_root_manifest(tree_top.as_deref());
                    manifest_loaded = true;
                }
                profile_lto_in(&env, root_manifest.as_ref(), &profile)
            };
            let mapped = lto_mapping(lto_setting, release, self.flags.on_demand);
            if !user_lto && let Some(value) = mapped {
                env.set(names::LTO, value);
            }
            // Whizzler links across crates itself or, with `WHIZZLER_LTO=off`, not at all. Cargo's
            // own LTO would drop the native code of the dependencies either way.
            if user_lto || mapped.is_some() {
                silence_cargo_lto(&mut env, &profile);
            }
        }
        let lto_active = user_lto_is_active(env.text(names::LTO));
        let pgo_active = env
            .text(names::PGO)
            .and_then(wz_runtime::WzPgoMode::parse)
            .is_some_and(|m| m != wz_runtime::WzPgoMode::Off);
        if !dev_early_cutoff_eligible_for_build(release, lto_active, pgo_active, true) {
            env.set(names::DEV_EARLY_CUTOFF, "0");
        }
        let fast_deps_wanted = self.flags.fast_deps || knobs.fast_deps_skip;
        let _fast_deps_auth = if fast_deps_skip_eligible_for_build(release, lto_active, pgo_active, fast_deps_wanted)
            && let Some((token, guard)) = crate::rustcwrap::fast_deps::issue_fast_deps_auth(&ctx.home, &engine_id)
        {
            env.set(names::FAST_DEPS_SKIP, "1");
            env.set(names::FAST_DEPS_SKIP_ACTIVE, token);
            Some(guard)
        } else {
            env.remove(names::FAST_DEPS_SKIP);
            env.remove(names::FAST_DEPS_SKIP_ACTIVE);
            None
        };
        let user_lazy = env.get(names::LAZY_LIBS).is_some();
        if self.flags.on_demand {
            env.set(names::DEV_LAZY, "1");
        }
        let wholelib_note = match (&depot, &tree_top) {
            (Some(d), Some(top)) => Some(d.wholelib_dir().join(wholelib_name(&engine_id, top).as_str())),
            _ => None,
        };
        let auto_dev_lazy = false;
        let mut wholelib_noted = false;
        if !user_lazy {
            let wasm_target = targets.iter().any(|t| t.starts_with("wasm32-"));
            let unwinding_target = wasm_target || targets.iter().any(|t| t.ends_with("-windows-msvc") && !is_v2_engine && !policy.eh);
            let noted = wholelib_note.as_deref().is_some_and(|n| n.is_file());
            wholelib_noted = noted;
            // §4.2: an rlib published by a build in lazy/LTO mode must carry its native code.
            let lazy_mode = plugin.is_some()
                && (env
                    .text(names::LTO)
                    .is_some_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
                    || env.text(names::DEV_LAZY) == Some("1"));
            let published = lazy_mode && !unwinding_target && !noted && hands_out_rlib(&sub, &words, &project);
            if let Some(val) = lazy_libs_policy(unwinding_target, noted, published) {
                env.set(names::LAZY_LIBS, val);
            }
        }

        let mut cargo_words = vec![OsString::from(&sub)];
        cargo_words.extend(words.iter().cloned());
        ensure_git_optional_locks(&mut env);
        if let Some(raw) = env.present_value(names::CORE_LIB).map(PathBuf::from) && raw.is_relative() {
            let abs = ctx.cwd.join(raw);
            env.set(names::CORE_LIB, std::fs::canonicalize(&abs).unwrap_or(abs));
        }

        let mut plan = BuildPlan {
            ctx_cwd: ctx.cwd.clone(),
            cargo: self.pick.cargo.clone(),
            rustc: self.pick.rustc.clone(),
            toolchain: self.pick.display_name(),
            compiler_banner: self.pick.compiler_banner.clone(),
            host,
            targets: targets.clone(),
            profile: profile.clone(),
            yard: yard.clone(),
            shelf,
            yard_is_scratch,
            setup_print: String::new(),
            engine_id,
            plugin: plugin.clone(),
            nightly_ok: gate == NightlyGate::Open,
            cargo_words,
            subcommand: sub.clone(),
            env,
            depot,
        };
        if tests {
            let mut doc_env = plan.env.clone();
            let carried = crate::doctool::prepare(ctx, &plan, &mut doc_env);
            plan.env = doc_env;
            if !carried && !user_lazy && plugin.is_some() {
                plan.env.set(names::LAZY_LIBS, "0");
                if auto_dev_lazy {
                    plan.env.remove(names::DEV_LAZY);
                }
            }
        }
        let separate_analysis = same_cwd
            && tree_top.is_some()
            && !self.flags.uncached
            && knobs.pin_cargo.is_none()
            && self.pick.cargo.parent() == Some(self.pick.tools_dir().as_path())
            && analysis::supports_build_dir(&self.pick.release)
            && analysis::isolate(&mut plan, &mut ctx_configs, cargo_home.as_deref());
        let mut shelf_cfg_id = refresh_setup(&mut plan, &policy);
        let is_test_sub = crate::hotedit::state::is_test_subcommand(&sub);
        clock_frontend_phase("plan", build_started_us);

        let quiet = quiet_of(&words);
        let (config_paths_for_cast, config_contents_for_cast, canon_cwd_for_cast) =
            cast_request_config_overrides(&ctx.cwd, ctx_configs.as_ref());
        let raw_facts = cargo_facts::ProjectFacts::with_configs(
            cargo_home.clone(),
            tree_top.clone(),
            ctx_configs.take(),
        );
        let facts = CachedCargoFacts::new(&raw_facts);
        let mut cast = None;
        let fast_edit_eligible = (matches!(sub.as_str(), "build" | "b")
            || (matches!(sub.as_str(), "test" | "t") && crate::test_fast::parse_test_invocation(&words, false).is_some()))
            && !self.flags.uncached
            && crate::hotedit::fast_edit_applies(&plan);
        let analysis_eligible = separate_analysis && crate::hotedit::analysis::eligible(ctx, &plan);
        if layers.is_none() && (fast_edit_eligible || analysis_eligible) && plan.depot.is_some() {
            layers = Some(match raw_facts.discovered_for(&ctx.cwd) {
                Some(discovered) => ConfigLayers::from_discovered(&ctx.cwd, discovered, &words),
                None => ConfigLayers::gather(&ctx.cwd, cargo_home.as_deref(), &words),
            });
        }
        // Files named by the build's flags are keyed by content; one that cannot be read
        // makes whole-tree restore not applicable (never keyed around).
        let mut flag_files = if let Some(layers) = layers.as_ref()
            && (cast_eligible || fast_edit_eligible || analysis_eligible)
            && plan.depot.is_some()
        {
            let bases: Vec<PathBuf> = tree_top.iter().cloned().chain([ctx.cwd.clone()]).collect();
            match files_in_flags(&build_flag_words(&plan.env, layers), &bases) {
                Ok(found) => Some(found.into_iter().map(|f| (f.spelling, f.sha)).collect::<Vec<_>>()),
                Err(why) => {
                    if flag_is_on(plan.env.get(names::REPLAY_TRACE)) {
                        voice.say_note(&lines::cast_flags_unreadable(&why));
                    }
                    None
                }
            }
        } else {
            None
        };
        let pgo_cast_bypass = if let (Some(layers), Some(depot)) = (layers.as_ref(), plan.depot.as_ref()) {
            !apply_cast_pgo_state(&plan, depot, tree_top.as_deref(), &ctx.cwd, layers, &mut flag_files)
        } else {
            false
        };
        let cast_eligible = cast_eligible && !pgo_cast_bypass;
        // Fast edit compares this print with the one of the last successful build (§3.10);
        // it is taken again after the build (Cargo may have written the lock file).
        let hot_shape = |plan: &BuildPlan, shape_env: &ConductorEnv, inc_hinted: bool| match (&flag_files, &tree_top) {
            (Some(flag_files), Some(top)) if fast_edit_eligible || analysis_eligible => {
                let mut handed = shape_env.pairs();
                handed.retain(|(name, _)| name != names::DELTA && !(inc_hinted && name == names::CARGO_INCREMENTAL));
                let words: Vec<OsString> = crate::test_fast::hot_compile_words(&plan.subcommand, &plan.cargo_words).into_iter().map(OsString::from).collect();
                Some(whizzler_depot::hot_shape_print(&whizzler_depot::HotShapeFacts {
                    cargo_words: &words,
                    cwd: &ctx.cwd,
                    tree_top: top,
                    profile: &profile,
                    targets: &targets,
                    compiler_banner: &plan.compiler_banner,
                    setup_print: &plan.setup_print,
                    handed_env: &handed,
                    flag_files,
                }))
            }
            _ => None,
        };
        let analysis = if analysis_eligible {
            hot_shape(&plan, &plan.env, false).map(|shape| crate::hotedit::analysis::Analysis::new(&plan, shape))
        } else { None };
        if let Some(trial) = &analysis {
            if let Some(code) = check_fast::try_fast_check(ctx, &plan, trial) {
                clock_build(build_started_us, code.0);
                return code;
            }
            if trial.can_verify {
                plan.env.set(crate::hotedit::analysis::SHELF, plan.shelf.clone());
            }
        }
        // Fast whole-tree replay runs BEFORE scanning `build/` for cold-shelf detection,
        // creating a session directory, sweeping tmp leftovers, querying host battery/seat
        // load, opening the seat board, or setting up native C/C++ alias symlinks / ccache.
        let replay_enabled = wz_runtime::conductor::env_registry::default_on_flag_is_on(plan.env.get(names::REPLAY));
        let mut early_cast_planned = false;
        let mut dirty_seeded = false;
        let mut early_cast_env: Option<Vec<(OsString, OsString)>> = None;
        let mut replay_env_path: Option<Option<OsString>> = None;
        let mut deferred_ccache_cast = false;
        if cast_eligible
            && replay_enabled
            && let Some(depot) = &plan.depot
            && let Some(flag_files) = &flag_files
        {
            let started = Instant::now();
            let saved_path = plan.env.get(names::PATH).map(OsString::from);
            apply_native_alias_path(&mut plan.env, ctx, Some(depot), layers.as_ref());
            let request = CastRequest {
                cargo_words: &plan.cargo_words,
                subcommand: &sub,
                profile: &profile,
                targets: &targets,
                quiet,
                uncached: self.flags.uncached,
                timings_active: plan.env.present_value(names::TIMINGS_LOG).is_some(),
                compiler_banner: &plan.compiler_banner,
                setup_print: &plan.setup_print,
                handed_env: plan.env.as_pairs(),
                flag_files,
                cwd: &ctx.cwd,
                facts: &facts,
                cargo_config_paths: config_paths_for_cast.as_deref(),
                cargo_config_contents: config_contents_for_cast.as_deref(),
                canonical_cwd: canon_cwd_for_cast.as_deref(),
            };
            let cast_plan_us = crate::session::epoch_micros();
            cast = depot.plan_cast(&request);
            clock_frontend_phase("cast-plan", cast_plan_us);
            early_cast_planned = true;
            // A foreground seal may be present before the detached record. In either
            // case verify ccache watches against the final environment before waiting for hot state.
            deferred_ccache_cast = cast.as_ref().is_some_and(|c| c.record_watches_ccache() || c.seal_watches_ccache());
            if let Some(found) = cast.as_ref().filter(|c| !deferred_ccache_cast && (c.holds_record() || c.holds_noop_seal())) {
                let cast_restore_us = crate::session::epoch_micros();
                let outcome = depot.try_cast(found, started, quiet);
                clock_frontend_phase("cast-restore", cast_restore_us);
                match outcome {
                    CastTry::NoOpSealed { .. } => {
                        clock_build(build_started_us, 0);
                        return RunCode::OK;
                    }
                    CastTry::Restored { hot_state_restored, hot_shape: restored_hot_shape, .. } => {
                        if hot_state_restored {
                            maybe_adopt_restored_hot_shape_for(&plan.shelf, is_test_sub, restored_hot_shape.as_deref(), || hot_shape(&plan, &plan.env, false));
                        }
                        clock_build(build_started_us, 0);
                        if !release && !cfg!(test) && !knobs.pool_off && plan.plugin.is_some() {
                            let mut warm_cpu = plan_cpu(choose_budget(self.flags.cpu, knobs), knobs, &read_host_load_in(&plan.env, &ctx.home));
                            apply_frontend_jobs_override(&mut warm_cpu, self.flags.jobs_frontend);
                            let warm_lane = if warm_cpu.frontend_threads > 1 {
                                crate::poolmap::Lane::Many
                            } else {
                                crate::poolmap::Lane::One
                            };
                            crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
                        }
                        return RunCode::OK;
                    }
                    CastTry::DirtySeeded { hot_state_restored, dirty_paths, .. } => {
                        dirty_seeded = true;
                        let adopted = hot_state_restored
                            && hot_shape(&plan, &plan.env, false).is_some_and(|shape| {
                                crate::hotedit::state::adopt_ancestor_hot_state_for(&plan.shelf, found.checkout_top(), &shape, &dirty_paths, is_test_sub)
                            });
                        if !adopted {
                            let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
                            let _ = std::fs::remove_file(crate::hotedit::state::hot_state_file_for(&delta_dir, is_test_sub));
                        }
                    }
                    CastTry::NotRestored => {}
                }
            }
            // Only snapshot the shaped replay env and PATH once early replay misses and a plan exists.
            let shaped_path = plan.env.get(names::PATH).map(OsString::from);
            if cast.is_some() {
                early_cast_env = Some(plan.env.pairs());
            }
            if shaped_path != saved_path {
                match saved_path {
                    Some(p) => plan.env.set(names::PATH, p),
                    None => plan.env.remove(names::PATH),
                }
            }
            replay_env_path = Some(shaped_path);
        }

        // Deferred until after early whole-tree replay so warm replays skip the metadata write.
        if wholelib_noted
            && let Some(n) = wholelib_note.as_deref()
        {
            let _ = std::fs::File::options().append(true).open(n).and_then(|f| f.set_modified(SystemTime::now()));
        }

        // Deferred until early replay misses so warm replays skip the `build/` scan.
        let shelf_exists = plan.shelf.is_dir();
        let cold = !shelf_exists || shelf_is_cold_existing(&plan.yard, &plan.shelf);
        // Preserve Cargo's incremental state for the first edit in the analysis directory.
        let keep_incremental = knobs.cold_incremental || separate_analysis;
        let need_incremental_check = cold
            && !keep_incremental
            && plan.env.get(names::CARGO_INCREMENTAL).is_none()
            && plan.env.get(names::CARGO_BUILD_INCREMENTAL).is_none();
        if need_incremental_check && layers.is_none() {
            layers = Some(match raw_facts.discovered_for(&ctx.cwd) {
                Some(discovered) => ConfigLayers::from_discovered(&ctx.cwd, discovered, &words),
                None => ConfigLayers::gather(&ctx.cwd, cargo_home.as_deref(), &words),
            });
        }
        let config_chooses = need_incremental_check
            && layers.as_ref().is_some_and(|layers| {
                layers.chooses_incremental()
                    || profile_chooses_incremental_with_manifest(
                        &plan.env,
                        tree_top.as_deref(),
                        &mut root_manifest,
                        &mut manifest_loaded,
                        layers,
                        &profile,
                    )
            });
        let cold_deps = cold && self.flags.jobs_frontend.is_none() && cold::eligible(self.flags, &sub, &profile)
            && is_v2_engine && !policy.foreign && !lto_active && !pgo_active && plan.plugin.is_some();
        put_switch(&mut plan.env, names::COLD_DEV_DEPS, cold_deps);
        if cold {
            plan.env.set(names::TREE_COLD, "1");
        }
        let incremental_hinted = cold_drops_incremental(cold, keep_incremental, &plan.env, config_chooses);
        if incremental_hinted {
            // The rustc wrapper drops Cargo's `-C incremental` from every unit. Cargo
            // itself must not see CARGO_INCREMENTAL=0: it hashes the setting into every
            // unit's metadata, so the first warm build would rebuild the whole tree.
            plan.env.set(names::TREE_FRESH, "1");
        }

        // Plan CPU budget early (fast sysctl/env check) so both early fast-patch and normal
        // builds share consistent `CPU_ZTHREADS` / `--cpu` / `--jobs-frontend` scaling.
        let budget = choose_budget(self.flags.cpu, knobs);
        let host_load = read_host_load_in(&plan.env, &ctx.home);
        let mut warm_cpu = plan_cpu(budget, knobs, &host_load);
        apply_frontend_jobs_override(&mut warm_cpu, self.flags.jobs_frontend);
        let warm_lane = if warm_cpu.frontend_threads > 1 {
            crate::poolmap::Lane::Many
        } else {
            crate::poolmap::Lane::One
        };
        let mut cpu = plan_cpu_for_build(budget, knobs, &host_load, cold);
        apply_frontend_jobs_override(&mut cpu, self.flags.jobs_frontend);
        let explicit_jobs = jobs_given(&sub, &words) || plan.env.present_value(names::CARGO_BUILD_JOBS).is_some();
        let host_mem = probe_host_memory();
        let _ = apply_memory_ceiling(&mut cpu, host_mem, explicit_jobs);
        if self.flags.full_throttle || knobs.zygote_full_throttle {
            plan.env.set(names::ZYGOTE_FULL_THROTTLE, "1");
        }
        if cold && let Some(mem) = host_mem {
            plan.env.set(names::ZYGOTE_AVAIL_MB, (mem.available_bytes / (1024 * 1024)).max(1).to_string());
        }
        cpu.export(&mut plan.env);

        // Fast-patch runs before session setup, SeatBoard, native C/C++ alias creation, or the
        // post-nativecc cast re-plan: on a hit, return immediately.
        // Skip early attempt if a deferred ccache-watching whole-tree cast is pending or if the
        // recorded hot state watches `CCACHE_*` variables (which `nativecc::prepare` sets later).
        let early_hot_ready = fast_edit_eligible
            && !cold
            && !deferred_ccache_cast
            && !knobs.hotedit_off
            && !knobs.pool_off
            && !plan.yard_is_scratch
            && !matches!(plan.env.text(names::DELTA), Some("0" | "refresh"));
        let mut early_hot: Option<(HotOutcome, crate::hotedit::HotCue, Option<crate::hotedit::state::HotState>)> = None;
        let mut deferred_hot_state: Option<crate::hotedit::state::HotState> = None;
        if early_hot_ready {
            let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
            crate::hotedit::wait_for_pending_hot_state_for(&delta_dir, is_test_sub);
            let preloaded = crate::hotedit::state::HotState::read_for(&delta_dir, is_test_sub);
            let watches_ccache = preloaded.as_ref().is_some_and(|st| {
                st.env_seen
                    .iter()
                    .any(|(k, _)| k.starts_with("CCACHE_") || k == names::CC_CCACHE)
            });
            if watches_ccache {
                deferred_hot_state = preloaded;
            } else {
                let saved_path = plan.env.get(names::PATH).map(OsString::from);
                if let Some(ref path) = replay_env_path {
                    match path {
                        Some(p) => plan.env.set(names::PATH, p),
                        None => plan.env.remove(names::PATH),
                    }
                } else {
                    apply_native_alias_path(&mut plan.env, ctx, plan.depot.as_ref(), layers.as_ref());
                }
                let early_cue = crate::hotedit::HotCue { shape: hot_shape(&plan, &plan.env, incremental_hinted), started: SystemTime::now() };
                let pre_changes = is_test_sub.then(|| preloaded.as_ref().map(|st| crate::hotedit::test_scope::PrePatchChanges::capture(st, &delta_dir))).flatten();
                let hot_started_us = crate::session::epoch_micros();
                let (outcome, kept_candidate, unchanged_clean) = crate::hotedit::attempt_and_capture_fast(ctx, &plan, &early_cue, preloaded);
                clock_frontend_phase("hotedit", hot_started_us);
                if (outcome == HotOutcome::Patched || unchanged_clean)
                    && let Some(run_code) = crate::hotedit::test_scope::finish_hot_hit_scoped(&plan, kept_candidate.as_ref(), layers.as_ref(), &self.pick.lib_dir(), self.flags.all_tests, pre_changes.as_ref())
                {
                    clock_build(build_started_us, run_code.0);
                    return run_code;
                }
                // Restore original unshaped PATH before `nativecc::prepare` runs.
                match saved_path {
                    Some(p) => plan.env.set(names::PATH, p),
                    None => plan.env.remove(names::PATH),
                }
                early_hot = Some((outcome, early_cue, kept_candidate));
            }
        }
        if tests
            && let Some(test_inv) = crate::test_fast::parse_test_invocation(&plan.cargo_words, true)
            && let crate::test_slice::SliceOutcome::Handled(run_code) = crate::test_slice::try_sliced_test(
                ctx, &test_inv, &plan.cargo, &self.pick.lib_dir(), &plan.env, self.flags.codegen, self.flags.uncached,
            )
        {
            clock_build(build_started_us, run_code.0);
            return run_code;
        }
        if let Some(lease) = &_slot_lease
            && !quiet && !words.iter().any(|w| w.to_string_lossy().contains("json"))
        {
            voice.note(&format!("target directory busy; using lock-free slot {} (depot-backed)", lease.slot_index));
        }
        plan::emit_build_advisories(voice, &plan::BuildAdvisoryInputs {
            codegen: self.flags.codegen, codegen_class, has_depot: plan.depot.is_some(), plugin_available: self.found.is_some(),
            subcommand: &sub, words: &words, env: &plan.env, logical_cores: host_load.logical_cores, quiet,
        });

        let tmp = session_tmp_dir(&plan.env);
        // Run the $TMPDIR crash-leftover scan off the startup critical path (background
        // thread, rate-limited to once per 10 minutes via `<home>/cache/tmp-sweep.stamp`).
        let _ = spawn_crash_leftover_sweep(tmp.clone(), ctx.home.clone());
        let rundir = match RunDir::open(&tmp) {
            Ok(dir) => Some(dir),
            Err(e) => {
                voice.say_warn(&lines::session_unavailable(&e.to_string()));
                None
            }
        };
        let _guard = InterruptGuard::arm();
        if let Some(dir) = &rundir {
            dir.export(&mut plan.env);
        }
        cold::attach_for_cargo(&mut cold_prep, &mut plan.env, rundir.as_ref().map(|d| d.layout.tc_fingerprint.as_path()), || self.pick.tc_print_cached(&ctx.home));
        let board = SeatBoard::open(&ctx.home, &cpu, knobs);
        if let Some(board) = &board {
            board.export(&mut plan.env);
        }
        let zygote_boot = crate::pool::zygote::maybe_start_cold_zygote(ctx, &plan, &self.pick, cold && !inflight::cold_bypasses_pool(&plan.env, release, lto_active), release, &cpu);
        let user_words = plan.cargo_words.clone();
        if !jobs_given(&sub, &words) && plan.env.present_value(names::CARGO_BUILD_JOBS).is_none() {
            plan.cargo_words = with_jobs(&sub, &plan.cargo_words, cpu.jobs);
        }
        #[cfg(target_os = "macos")]
        if plan.env.present_value("TOOLCHAINS").is_none() {
            if let Some(clang) = resolve_macos_linker_cached(&ctx.home, &plan.env, &ctx.self_exe) {
                plan.env.set(names::MACOS_LINKER, clang);
            }
            if let Some(ld) = resolve_macos_ld_cached(&ctx.home, &plan.env, &ctx.self_exe) {
                plan.env.set(names::MACOS_LD, ld);
            }
        }
        if layers.is_none() && plan.depot.is_some() && !ctx.knobs.cc_off && !ctx.knobs.cc_builtin {
            layers = Some(match raw_facts.discovered_for(&ctx.cwd) {
                Some(discovered) => ConfigLayers::from_discovered(&ctx.cwd, discovered, &words),
                None => ConfigLayers::gather(&ctx.cwd, cargo_home.as_deref(), &words),
            });
        }
        crate::nativecc::prepare_with_layers(ctx, plan.depot.as_ref(), &mut plan.env, layers.as_ref());

        // Refresh the cast plan with the final environment Cargo will receive only when
        // a deferred ccache-watching record is pending, `nativecc::prepare` altered `PATH`,
        // or a non-internal environment variable outside ccache's hook pair changed.
        // When only `CCACHE_NODIRECT`/`CCACHE_COMPILERCHECK` changed and no deferred
        // ccache-watching record exists, skip the pre-build `plan_cast`/`try_cast` (those
        // variables do not enter the cast key) and only refresh after a successful build if
        // a build script actually watched a `CCACHE_*` variable.
        let mut ccache_only_cast_env_diff = false;
        if early_cast_planned
            && cast.is_some()
            && let Some(depot) = &plan.depot
            && let Some(flag_files) = &flag_files
        {
            let path_changed = replay_env_path
                .as_ref()
                .is_some_and(|before| plan.env.get(names::PATH).map(OsString::from) != *before);
            let filtered_handed = (incremental_hinted && plan.env.get(names::CARGO_INCREMENTAL).is_some()).then(|| {
                let mut pairs = plan.env.pairs();
                pairs.retain(|(name, _)| name != names::CARGO_INCREMENTAL);
                pairs
            });
            let handed_slice = filtered_handed.as_deref().unwrap_or_else(|| plan.env.as_pairs());
            let env_diff = early_cast_env
                .as_deref()
                .map_or(CastEnvDiff::Other, |before| cast_env_diff(before, handed_slice));
            if deferred_ccache_cast || path_changed || env_diff == CastEnvDiff::Other {
                let started = Instant::now();
                let request = CastRequest {
                    cargo_words: &user_words,
                    subcommand: &sub,
                    profile: &profile,
                    targets: &targets,
                    quiet,
                    uncached: self.flags.uncached,
                    timings_active: plan.env.present_value(names::TIMINGS_LOG).is_some(),
                    compiler_banner: &plan.compiler_banner,
                    setup_print: &plan.setup_print,
                    handed_env: handed_slice,
                    flag_files,
                    cwd: &ctx.cwd,
                    facts: &facts,
                    cargo_config_paths: config_paths_for_cast.as_deref(),
                    cargo_config_contents: config_contents_for_cast.as_deref(),
                    canonical_cwd: canon_cwd_for_cast.as_deref(),
                };
                cast = depot.plan_cast(&request);
                if let Some(found) = cast.as_ref().filter(|c| c.holds_record() || c.holds_noop_seal()) {
                    match depot.try_cast(found, started, quiet) {
                        CastTry::NoOpSealed { .. } => {
                            clock_build(build_started_us, 0);
                            return RunCode::OK;
                        }
                        CastTry::Restored { hot_state_restored, hot_shape: restored_hot_shape, .. } => {
                            if hot_state_restored {
                                maybe_adopt_restored_hot_shape_for(&plan.shelf, is_test_sub, restored_hot_shape.as_deref(), || hot_shape(&plan, &plan.env, incremental_hinted));
                            }
                            clock_build(build_started_us, 0);
                            if !release {
                                crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
                            }
                            return RunCode::OK;
                        }
                        CastTry::DirtySeeded { hot_state_restored, dirty_paths, .. } => {
                            dirty_seeded = true;
                            let adopted = hot_state_restored
                                && hot_shape(&plan, &plan.env, incremental_hinted).is_some_and(|shape| {
                                    crate::hotedit::state::adopt_ancestor_hot_state_for(&plan.shelf, found.checkout_top(), &shape, &dirty_paths, is_test_sub)
                                });
                            if !adopted {
                                let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
                                let _ = std::fs::remove_file(crate::hotedit::state::hot_state_file_for(&delta_dir, is_test_sub));
                            }
                        }
                        CastTry::NotRestored => {}
                    }
                }
            } else if env_diff == CastEnvDiff::CcacheOnly {
                ccache_only_cast_env_diff = true;
            }
        }

        let (hot_cue, mut refresh_candidate, hot_outcome) = match early_hot {
            Some((outcome, cue, candidate)) => {
                if outcome == HotOutcome::NeedsRefresh {
                    plan.env.set(names::DELTA, "refresh");
                }
                (cue, candidate, outcome)
            }
            None if !shelf_exists && !knobs.hotedit_explain => {
                (crate::hotedit::HotCue { shape: None, started: SystemTime::now() }, None, HotOutcome::Skipped)
            }
            None => {
                let cue = crate::hotedit::HotCue { shape: hot_shape(&plan, &plan.env, incremental_hinted), started: SystemTime::now() };
                let mut candidate = None;
                let mut outcome = HotOutcome::Skipped;
                if fast_edit_eligible {
                    let d = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
                    let preloaded = deferred_hot_state.take().or_else(|| {
                        crate::hotedit::wait_for_pending_hot_state_for(&d, is_test_sub);
                        crate::hotedit::state::HotState::read_for(&d, is_test_sub)
                    });
                    let pre_changes = is_test_sub.then(|| preloaded.as_ref().map(|st| crate::hotedit::test_scope::PrePatchChanges::capture(st, &d))).flatten();
                    let (out, kept, unchanged_clean) = crate::hotedit::attempt_and_capture_fast(ctx, &plan, &cue, preloaded);
                    outcome = out;
                    match outcome {
                        HotOutcome::Patched => {
                            if let Some(run_code) = crate::hotedit::test_scope::finish_hot_hit_scoped(&plan, kept.as_ref(), layers.as_ref(), &self.pick.lib_dir(), self.flags.all_tests, pre_changes.as_ref()) {
                                clock_build(build_started_us, run_code.0);
                                return run_code;
                            }
                        }
                        HotOutcome::Unchanged if unchanged_clean => {
                            if let Some(run_code) = crate::hotedit::test_scope::finish_hot_hit_scoped(&plan, kept.as_ref(), layers.as_ref(), &self.pick.lib_dir(), self.flags.all_tests, pre_changes.as_ref()) {
                                clock_build(build_started_us, run_code.0);
                                return run_code;
                            }
                        }
                        HotOutcome::NeedsRefresh => {
                            plan.env.set(names::DELTA, "refresh");
                        }
                        HotOutcome::Unchanged | HotOutcome::Skipped => {
                            candidate = kept;
                        }
                    }
                } else if !cold {
                    crate::hotedit::invalidate_spoofed_fingerprints_if_present(&plan.shelf);
                }
                (cue, candidate, outcome)
            }
        };
        if plan.shelf.is_dir() {
            mtime_guard::invalidate_spoofed_fingerprints(&plan.shelf);
        }
        if dirty_seeded
            && !keep_incremental
            && !plan.shelf.join("incremental").is_dir()
            && plan.env.get(names::CARGO_INCREMENTAL).is_none()
            && plan.env.get(names::CARGO_BUILD_INCREMENTAL).is_none()
        {
            plan.env.set(names::TREE_FRESH, "1");
        }

        if let Some(c) = cast.as_mut() {
            c.snapshot_git_index_mtime();
        }

        // When `--explain-misses` is active, rotate `<shelf>/.wz-keylogs/{previous,current}`
        // so every unit records a key log and misses are diffed field-by-field after Cargo exits.
        let explain_keylog_dirs = if self.flags.explain_misses {
            let root = plan.shelf.join(".wz-keylogs");
            let prev = root.join("previous");
            let curr = root.join("current");
            if curr.is_dir() {
                let _ = std::fs::remove_dir_all(&prev);
                let _ = std::fs::rename(&curr, &prev);
            }
            if std::fs::create_dir_all(&curr).is_ok() {
                plan.env.set(names::KEYLOG_DIR, &curr);
                Some((prev, curr))
            } else {
                None
            }
        } else {
            None
        };

        let events = rundir.as_ref().map(|d| d.layout.events.clone());
        let hot_units_log = rundir.as_ref().map(|d| crate::hotedit::hot_units_log(&d.layout));
        let hot_units_failed = rundir.as_ref().map(|d| crate::hotedit::hot_units_failed_marker(&d.layout));
        let delta_dropped = rundir.as_ref().map(|d| d.layout.delta_dropped.clone());
        let mut shelf_worker = match (plan.depot.as_ref(), rundir.as_ref()) {
            (Some(depot), Some(dir)) if shelf_worker::async_shelve_enabled(&plan.env) => {
                shelf_worker::ShelfWorker::start_for_depot(&dir.layout.dir, depot.root())
            }
            _ => None,
        };
        if let Some(worker) = &shelf_worker {
            plan.env.set(shelf_worker::SHELF_SOCK_ENV, worker.sock_path());
        }
        let cold_assist = inflight::ColdRunAssist::start(rundir.as_ref().map(|d| d.layout.dir.as_path()), cold, release, lto_active, tree_top.as_deref(), cargo_home.as_deref(), &ctx.home, plan.depot.as_ref().map(Depot::root), &sub, &user_words, cpu.jobs, explicit_jobs, &mut plan.cargo_words, &mut plan.env);
        let mut ledger = RetryLedger::default();
        let mut warned: Vec<String> = Vec::new();
        let capture_listing = (fast_edit_eligible || cast.is_some())
            && json_tee::compile_only(&plan.subcommand, &plan.cargo_words);
        let (mut code, records, capture) = loop {
            // A retry may have changed setup_print since the previous attempt.
            if let Err(e) = sync_shelf_config_id(&plan.shelf, &shelf_cfg_id) {
                voice.error(&format!("cannot sync incremental state in {}: {e}", plan.shelf.display()), None);
                break (RunCode::FAILED, Vec::new(), json_tee::Capture::Skipped);
            }
            if let Some(events) = &events {
                let _ = std::fs::write(events, b"");
            }
            if let Some(marker) = &hot_units_failed {
                let _ = std::fs::remove_file(marker);
            }
            if let Some(log) = &hot_units_log {
                let _ = std::fs::write(log, b"");
            }
            let (code, capture) = json_tee::run(ctx, &plan, &tmp, capture_listing);
            let records = events.as_deref().map(read_journal).unwrap_or_default();
            if code == RunCode::OK || code == RunCode::TOOL_MISSING || InterruptGuard::was_broken_off() {
                break (code, records, capture);
            }
            let fail_closed = knobs.strict || v2 || knobs.fallback.forbids_all();
            if fail_closed && !failed_crates(&records).is_empty() {
                break (RunCode::FAILED, records, capture);
            }
            let dropped = delta_dropped.as_deref().is_some_and(Path::exists);
            let Some(cause) = next_retry(&records, dropped, &ledger, fail_closed) else {
                let fresh = RetryLedger { attempts: 0, ..ledger.clone() };
                if ledger.attempts >= RETRY_LIMIT_COUNT && next_retry(&records, dropped, &fresh, fail_closed).is_some() {
                    voice.say_error(&lines::retries_exhausted(RETRY_LIMIT_COUNT));
                }
                break (code, records, capture);
            };
            note_retry(&mut ledger, &cause);
            let attempt = ledger.attempts;
            if matches!(cause, RetryCause::Eager(_) | RetryCause::Fallback { eager: true, .. }) {
                plan.env.set(names::LAZY_LIBS, "0");
                if auto_dev_lazy {
                    plan.env.remove(names::DEV_LAZY);
                }
                if let (Some(note), Some(top)) = (&wholelib_note, &tree_top)
                    && whizzler_depot::mint_owner_dirs(note.parent().unwrap_or(Path::new("."))).is_ok()
                {
                    let _ = whizzler_depot::swap_in_owner_file(note, wholelib_note_text(top).as_bytes());
                }
                shelf_cfg_id = refresh_setup(&mut plan, &policy);
                if let Some(c) = cast.as_mut() {
                    c.suppress();
                }
            }
            match &cause {
                RetryCause::Fallback { crates, .. } => {
                    for (krate, reason) in failed_crates(&records) {
                        if crates.contains(&krate) && voice.once(&format!("crashed:{krate}")) {
                            let said = if crate::rustcwrap::veto::is_opt_in_fallback_reason(&reason) {
                                lines::fallback_unsupported(&krate, &reason)
                            } else {
                                lines::fallback_crashed(&krate, &reason)
                            };
                            voice.say_warn(&said);
                            warned.push(krate);
                        }
                    }
                    voice.say_note(&lines::retry_fallback(attempt, RETRY_LIMIT_COUNT, crates.len()));
                }
                RetryCause::Eager(krate) => {
                    voice.say_note(&lines::retry_eager(attempt, RETRY_LIMIT_COUNT, krate));
                }
                RetryCause::Delta => {
                    plan.env.set(names::DELTA, "refresh");
                    if let Some(file) = &delta_dropped {
                        let _ = std::fs::remove_file(file);
                    }
                    voice.say_note(&lines::retry_delta(attempt, RETRY_LIMIT_COUNT));
                }
                RetryCause::HostMacro(krate) => {
                    plan.env.remove(names::GEN_MACRO_EPOCH);
                    shelf_cfg_id = refresh_setup(&mut plan, &policy);
                    if let Some(c) = cast.as_mut() {
                        c.suppress();
                    }
                    if voice.once(&format!("host-library:{krate}")) {
                        voice.say_warn(&lines::fallback_host_library(krate, "the plugin failed on host code"));
                        warned.push(krate.clone());
                    }
                    voice.say_note(&lines::retry_host_macro(attempt, RETRY_LIMIT_COUNT, krate));
                }
            }
        };

        // Drain in-flight background compiles then async shelf worker before cast/rundir drop.
        cold_assist.finish(&ctx.home, &mut code, &mut plan.cargo_words, &mut plan.env, &records);
        if let Some(worker) = shelf_worker.take() {
            worker.drain();
        }
        plan.env.remove(shelf_worker::SHELF_SOCK_ENV);
        cold::finish_into_env(&mut cold_prep, &mut plan.env, || self.pick.tc_print_cached(&ctx.home));
        if code == RunCode::OK && let Err(e) = sync_shelf_config_id(&plan.shelf, &shelf_cfg_id) {
            voice.error(&format!("cannot sync incremental state in {}: {e}", plan.shelf.display()), None);
            code = RunCode::FAILED;
        }
        if code == RunCode::OK && let Some(trial) = &analysis {
            trial.record(ctx, &plan);
        }
        if code == RunCode::OK {
            if let Some(c) = cast.as_mut()
                && (!ledger.fallen_back.is_empty()
                    || records.iter().any(|r| matches!(r, crate::session::JournalRecord::Llvm { reason, .. } if crate::rustcwrap::veto::is_opt_in_fallback_reason(reason))))
            {
                c.suppress();
            }
            summary::speak_digest(voice, &summary::digest_records(&records), quiet, &warned);
        }
        if let Some((prev_dir, curr_dir)) = &explain_keylog_dirs {
            for report in crate::keys::diff_keylog_dirs(prev_dir, curr_dir).iter().take(20) {
                let cats: Vec<&str> = report.categories.iter().map(|c| c.as_str()).collect();
                voice.note(&format!(
                    "miss-explain `{}`: {} ({} field diff(s))",
                    report.krate,
                    cats.join(", "),
                    report.diffs.len()
                ));
            }
        }
        clock_build(build_started_us, code.0);
        let hot_units = rundir.as_ref().and_then(|d| crate::hotedit::read_unit_activity(&d.layout));
        drop(board);
        drop(rundir);
        drop(zygote_boot);
        // Do not block foreground exit scanning/shutting down surplus idle workers:
        // auto `berth_count` matches logical concurrency up to `MAX_AUTO_BERTHS` (10),
        // and any surplus workers (`berth >= WARM_RESERVE_BERTHS`) self-exit after `SURPLUS_IDLE_SECS`.

        if code != RunCode::OK && hot_outcome == HotOutcome::Unchanged {
            let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
            let _ = std::fs::remove_file(crate::hotedit::state::hot_state_file_for(&delta_dir, is_test_sub));
        }
        let test_compiled_then_failed = is_test_sub && code == RunCode(101) && ledger.attempts == 0 && failed_crates(&records).is_empty();
        if test_compiled_then_failed && !release {
            crate::hotedit::test_scope::note_cargo_test_failure(&plan.shelf);
        }
        let hot_cue_post = if (code == RunCode::OK || test_compiled_then_failed) && fast_edit_eligible {
            let cue = crate::hotedit::HotCue { shape: hot_shape(&plan, &plan.env, incremental_hinted), started: hot_cue.started };
            let unchanged_noop = hot_outcome == HotOutcome::Unchanged
                && ledger.attempts == 0
                && records.is_empty()
                && hot_units.as_ref().is_some_and(Vec::is_empty)
                && cue.shape.is_some()
                && cue.shape == hot_cue.shape;
            let delta_only_refreshed = !unchanged_noop
                && hot_outcome == HotOutcome::Skipped
                && ledger.attempts == 0
                && records.is_empty()
                && hot_units
                    .as_ref()
                    .is_some_and(|u| !u.is_empty() && u.iter().all(|a| *a == crate::hotedit::UnitActivity::Delta))
                && refresh_candidate
                    .take()
                    .is_some_and(|candidate| crate::hotedit::refresh_stamps_only(&plan, &cue, candidate));
            (!unchanged_noop && !delta_only_refreshed).then_some(cue)
        } else {
            None
        };
        let make_req = |handed: &[(OsString, OsString)], ff: &[(String, String)], f: &mut dyn FnMut(&CastRequest<'_>)| {
            f(&CastRequest {
                cargo_words: &user_words, subcommand: &sub, profile: &profile, targets: &targets, quiet,
                uncached: self.flags.uncached, timings_active: plan.env.present_value(names::TIMINGS_LOG).is_some(),
                compiler_banner: &plan.compiler_banner, setup_print: &plan.setup_print, handed_env: handed,
                flag_files: ff, cwd: &ctx.cwd, facts: &facts, cargo_config_paths: config_paths_for_cast.as_deref(),
                cargo_config_contents: config_contents_for_cast.as_deref(), canonical_cwd: canon_cwd_for_cast.as_deref(),
            });
        };
        if code == RunCode::OK && ccache_only_cast_env_diff && cast.as_ref().is_some_and(|c| !c.is_suppressed())
            && let (Some(depot), Some(ff)) = (&plan.depot, &flag_files)
            && whizzler_depot::build_env_names(&plan.shelf).ok().is_some_and(|ns| ns.iter().any(|n| n.starts_with("CCACHE_")))
        {
            let filtered = (incremental_hinted && plan.env.get(names::CARGO_INCREMENTAL).is_some()).then(|| {
                let mut p = plan.env.pairs(); p.retain(|(n, _)| n != names::CARGO_INCREMENTAL); p
            });
            make_req(filtered.as_deref().unwrap_or_else(|| plan.env.as_pairs()), ff, &mut |req| cast = depot.plan_cast(req));
        }
        let cast_recorder_spawned = if code == RunCode::OK && let (Some(depot), Some(found)) = (&plan.depot, &cast) {
            upkeep::finish_post_build_cast(ctx, &plan, depot, found, &user_words, hot_cue_post, &capture)
        } else {
            upkeep::finish_hot_build(ctx, &plan, hot_cue_post, &capture);
            let mut spawned = false;
            if code == RunCode::OK && cast.is_none() && cast_eligible && replay_enabled && ledger.fallen_back.is_empty()
                && let (Some(depot), Some(ff)) = (&plan.depot, &flag_files)
            {
                let filtered = (incremental_hinted && plan.env.get(names::CARGO_INCREMENTAL).is_some()).then(|| {
                    let mut p = plan.env.pairs(); p.retain(|(n, _)| n != names::CARGO_INCREMENTAL); p
                });
                make_req(filtered.as_deref().unwrap_or_else(|| plan.env.as_pairs()), ff, &mut |req| {
                    spawned = upkeep::maybe_record_dirty_cast(ctx, &plan, depot, req, &user_words, &capture);
                });
            }
            spawned
        };
        if code == RunCode::OK && cold && !release {
            crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
        }
        if code == RunCode::OK && !yard_is_scratch {
            mtime_guard::record(&plan.shelf, tree_top.as_deref(), &plan.yard, &plan.env, capture.listing_bytes());
            upkeep::maybe_spawn_post_build_upkeep(ctx, plan.depot.as_ref(), &plan.shelf, &plan.env, cast_recorder_spawned);
        }
        if yard_is_scratch {
            let _ = std::fs::remove_dir_all(&yard);
        }
        code
    }
}

#[cfg(test)]
mod tests;
