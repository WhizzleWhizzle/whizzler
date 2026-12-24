//! The Cargo front end (§2.6): plan → whole-tree restore → fast edit → Cargo with
//! bounded retries → summary → cast recording → fast-edit state.

pub mod aliases;
pub mod cargo_facts;
pub mod config_layers;
pub mod install_fast;
pub mod plan;
pub mod retry;
pub mod summary;

use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime},
};

use wz_runtime::conductor::env_registry::flag_is_on;
use whizzler_depot::{CastRequest, CastTry, Depot, DepotError, Lister};

use crate::budget::{choose_budget, plan_cpu, plan_cpu_for_build, read_host_load, SeatBoard};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::aliases::{cargo_home_of, classify_subcommand, untangle_alias, ErrandKind, ResolvedCommand};
use crate::frontdesk::config_layers::{build_flag_words, profile_chooses_incremental, ConfigLayers};
use crate::keys::flagfiles::files_in_flags;
use crate::frontdesk::install_fast::FastInstall;
use crate::frontdesk::plan::{
    has_flag, hand_depot, host_macros_by_default, is_no_run_test_build, jobs_given, lazy_libs_policy, load_root_manifest, lto_mapping, option_values,
    path_with_first, profile_env_prefix, profile_folder, profile_lto_in, profile_of, manifest_home, hands_out_rlib, quiet_of,
    release_like_in, silence_cargo_lto, targets_of, wholelib_note_text, with_jobs,
};
use crate::frontdesk::retry::{failed_crates, next_retry, note_retry, RetryCause, RetryLedger, RETRY_LIMIT_COUNT};
use crate::keys::{setup_print, wholelib_name, SetupFacts, LLVM_ENGINE};
use crate::rustcwrap::route::{nightly_gate_value, NightlyGate};
use crate::seams::{Backend, BuildFlags, BuildPlan, CargoRun, ClockLog, ClockRow, Ctx, HotOutcome, RunCode};
use crate::session::{read_journal, session_tmp_dir, sweep_crash_leftovers, InterruptGuard, RunDir};
use crate::toolchain::{EngineVerdict, ToolchainPick};
use crate::voice::lines;

/// How long `cargo metadata` may take while planning.
const LAYOUT_WAIT: Duration = Duration::from_secs(60);
/// How long a synchronous cast recording may take.
const LISTING_WAIT: Duration = Duration::from_secs(300);
/// The host-macro generation exported while host macros are on.
const MACRO_EPOCH: &str = "1";
/// The host-macro optimisation level for release-like profiles.
const MACRO_OPT: &str = "1";
/// The host-macro optimisation level for debug/dev profiles.
const MACRO_OPT_DEBUG: &str = "0";

fn macro_opt_for_profile(release: bool) -> &'static str {
    if release { MACRO_OPT } else { MACRO_OPT_DEBUG }
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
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

/// Resolves the 64-char lowercase hex BLAKE3 digest of `plugin` from `engine_id` (x86-64)
/// or from `<home>/cache/engine-memo/<key>.memo` written by `judge_engine`, falling back
/// to hashing the file once if the memo was skipped for an unsettled plugin binary.
fn plugin_blake3_hex(plugin: &Path, engine_id: &str, home: &Path) -> Option<String> {
    if let Some(hex) = engine_id
        .strip_prefix(crate::toolchain::V2_PREFIX)
        .and_then(|rest| rest.strip_prefix("blake3-"))
        && is_lower_hex_64(hex)
    {
        return Some(hex.to_string());
    }
    let canonical = std::fs::canonicalize(plugin).ok()?;
    let meta = std::fs::metadata(&canonical).ok()?;
    let slot = {
        let mut sha = wz_runtime::conductor::sha256::Sha256::new();
        sha.update(canonical.as_os_str().as_encoded_bytes());
        home.join("cache").join("engine-memo").join(format!("{}.memo", &sha.hex()[..32]))
    };
    if let Ok(text) = std::fs::read_to_string(&slot)
        && let Some(hex) = read_memo_blake3(&text, &canonical, &meta)
    {
        return Some(hex);
    }
    wz_runtime::hash::blake3_file(&canonical)
        .ok()
        .map(|digest| wz_runtime::hash::hex_of(&digest))
}

fn memo_escape_path(path: &Path) -> String {
    let mut out = String::new();
    for &byte in path.as_os_str().as_encoded_bytes() {
        if byte == b'%' || !(0x20..0x7f).contains(&byte) {
            out.push_str(&format!("%{byte:02X}"));
        } else {
            out.push(byte as char);
        }
    }
    out
}

fn read_memo_blake3(text: &str, canonical: &Path, meta: &std::fs::Metadata) -> Option<String> {
    let mut lines = text.lines();
    if lines.next()? != "wz-engine-memo 3" {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    const EXPECTED_ALGO: &str = "blake3";
    #[cfg(not(target_arch = "x86_64"))]
    const EXPECTED_ALGO: &str = "sha256";
    #[cfg(unix)]
    let (dev, ino, len, mod_ns, chg_ns) = {
        use std::os::unix::fs::MetadataExt;
        (
            meta.dev(),
            meta.ino(),
            meta.len(),
            i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
            i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
        )
    };
    #[cfg(not(unix))]
    let (dev, ino, len, mod_ns, chg_ns) = {
        let since = |t: std::io::Result<SystemTime>| {
            t.ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as i128)
        };
        let m = since(meta.modified());
        (0u64, 0u64, meta.len(), m, m)
    };
    let mut next_val = |key: &str| lines.next()?.strip_prefix(key)?.strip_prefix(' ');
    if next_val("algo")? != EXPECTED_ALGO || next_val("path")? != memo_escape_path(canonical) {
        return None;
    }
    if next_val("dev")?.parse::<u64>().ok()? != dev
        || next_val("ino")?.parse::<u64>().ok()? != ino
        || next_val("len")?.parse::<u64>().ok()? != len
        || next_val("mod_ns")?.parse::<i128>().ok()? != mod_ns
        || next_val("chg_ns")?.parse::<i128>().ok()? != chg_ns
    {
        return None;
    }
    let _digest = next_val("digest")?;
    let blake3 = next_val("blake3")?.trim();
    is_lower_hex_64(blake3).then(|| blake3.to_string())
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
fn resolve_macos_linker_cached(home: &Path, env: &ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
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

/// Prepends whizzler's native C/C++ alias dir to `PATH` without touching disk,
/// matching `nativecc::prepare`'s `PATH` shaping so the early whole-tree replay key
/// matches recordings captured after `nativecc::prepare`.
fn apply_native_alias_path(env: &mut ConductorEnv, ctx: &Ctx, depot: Option<&Depot>) {
    #[cfg(unix)]
    {
        if ctx.knobs.cc_off || depot.is_none() {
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
    #[cfg(not(unix))]
    {
        let _ = (env, ctx, depot);
    }
}

/// Returns `true` when every non-internal (`__WHIZZLER_*`) environment entry matches
/// between two `ConductorEnv::pairs()` snapshots, ignoring order. Used to avoid a
/// redundant second `depot.plan_cast` when only internal handoff markers changed.
fn cast_env_unchanged(before: &[(OsString, OsString)], after: &[(OsString, OsString)]) -> bool {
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
    collect_visible(before) == collect_visible(after)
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

/// Calls `adopt_restored_hot_shape` only when `hot-state.json` exists and its
/// recorded top-level `"shape"` differs from the current worktree's shape.
/// When `restored_shape` is supplied by `CastTry::Restored`, skips re-reading
/// `hot-state.json` from disk.
fn maybe_adopt_restored_hot_shape(
    shelf: &Path,
    restored_shape: Option<&str>,
    shape_fn: impl FnOnce() -> Option<String>,
) {
    if let Some(known) = restored_shape {
        let Some(shape) = shape_fn() else {
            return;
        };
        if known != shape {
            crate::hotedit::adopt_restored_hot_shape(shelf, &shape);
        }
        return;
    }
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let state_path = crate::hotedit::state::hot_state_file(&delta_dir);
    if !state_path.is_file() {
        return;
    }
    let Some(shape) = shape_fn() else {
        return;
    };
    let Ok(bytes) = std::fs::read(&state_path) else {
        return;
    };
    if hot_state_top_level_shape(&bytes) == Some(shape.as_str()) {
        return;
    }
    crate::hotedit::adopt_restored_hot_shape(shelf, &shape);
}

/// Computes optional config-path and canonical-cwd overrides from pre-discovered
/// [`crate::toolfacts::cargo_layout::DiscoveredConfigs`].
///
/// - Only reuses `discovered.all_files` when `cwd == discovered.canon_cwd` so symlinked
///   lexical `cwd`s fall back to walking lexical ancestors.
/// - On Windows, returns `None` for all three `CastRequest` overrides so `CastPlan` uses raw
///   `std::fs::canonicalize` (`\\?\`) paths consistently across `cwd`, `checkout_top`,
///   `yard`, and `cargo_config_paths`.
type CastConfigOverrides = (Option<Vec<PathBuf>>, Option<Vec<(PathBuf, Vec<u8>)>>, Option<PathBuf>);

fn cast_request_config_overrides(
    cwd: &Path,
    ctx_configs: Option<&crate::toolfacts::cargo_layout::DiscoveredConfigs>,
) -> CastConfigOverrides {
    #[cfg(windows)]
    {
        let _ = (cwd, ctx_configs);
        (None, None, None)
    }
    #[cfg(not(windows))]
    {
        let matching = ctx_configs.filter(|d| cwd == d.canon_cwd);
        let config_paths_for_cast = matching.map(|d| d.all_files.clone());
        let config_contents_for_cast = matching.and_then(|d| d.raw_config_contents());
        let canon_cwd_for_cast = ctx_configs.map(|d| d.canon_cwd.clone());
        (config_paths_for_cast, config_contents_for_cast, canon_cwd_for_cast)
    }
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
    errand.carry_out(ctx, env)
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
    eh_msvc: bool,
    foreign: bool,
    relocate: bool,
    profile: String,
}

fn refresh_setup(plan: &mut BuildPlan, policy: &Policy) {
    let epoch = plan.env.text(names::GEN_MACRO_EPOCH).map(str::to_string);
    let opt = plan.env.text(names::GEN_MACRO_OPT).map(str::to_string);
    let print = setup_print(&SetupFacts {
        engine_id: &plan.engine_id,
        landing_pads: policy.eh,
        landing_pads_msvc: policy.eh_msvc,
        foreign: policy.foreign,
        macro_epoch: epoch.as_deref(),
        macro_opt: opt.as_deref(),
        tier: Some(&policy.profile),
        relocate: policy.relocate,
        env: &plan.env,
    });
    plan.env.set(names::SETUP_PRINT_ID, &print);
    plan.setup_print = print;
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
fn shelf_is_cold(yard: &Path, shelf: &Path) -> bool {
    if yard_is_cold(yard) || !shelf.is_dir() {
        return true;
    }
    if shelf.join(".fingerprint").is_dir() || shelf.join("incremental").is_dir() {
        return false;
    }
    if let Ok(pkgs) = std::fs::read_dir(shelf.join("build")) {
        for pkg in pkgs.flatten() {
            if let Ok(hashes) = std::fs::read_dir(pkg.path()) {
                for hash in hashes.flatten() {
                    if hash.path().join("fingerprint").is_dir() {
                        return false;
                    }
                }
            }
        }
    }
    true
}

impl BuildErrand<'_> {
    fn carry_out(self, ctx: &Ctx, mut env: ConductorEnv) -> RunCode {
        let voice = &ctx.voice;
        let knobs = &ctx.knobs;
        let build_started_us = crate::session::epoch_micros();
        let tests = self.class == ErrandKind::Tests;
        let codegen_class = matches!(self.class, ErrandKind::Codegen | ErrandKind::Tests);

        let v2 = self.flags.codegen == Some(Backend::WhizzlerV2);
        let mut plugin = None;
        let mut engine_id = LLVM_ENGINE.to_string();
        if self.flags.codegen != Some(Backend::Llvm) {
            match crate::toolchain::judge_engine(ctx, v2, &env, &self.pick, self.found.as_deref(), &self.searched) {
                EngineVerdict::Ready { plugin: path, engine_id: id, untrusted } => {
                    if let Some(why) = untrusted
                        && voice.once("untrusted-plugin")
                    {
                        voice.say_warn(&lines::untrusted_plugin_allowed(&path, &why));
                    }
                    plugin = Some(path);
                    engine_id = id;
                }
                EngineVerdict::Unavailable { reason, hint } if v2 => {
                    return voice.failure(&lines::v2_unavailable(&reason, hint));
                }
                EngineVerdict::Unavailable { reason, hint } if codegen_class => {
                    if knobs.strict {
                        return voice.failure(&lines::fallback_refused(lines::ENTIRE_TREE_WORDS, &reason));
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
        let (layout, mut root_manifest, layout_configs) =
            crate::toolfacts::cargo_layout::cargo_layout_for_build_full(
                &project,
                &effective_cwd,
                &words,
                &env,
                cargo_home.as_deref(),
                self.pick.name.as_deref(),
                LAYOUT_WAIT,
            );
        let tree_top = layout.as_ref().map(|l| l.tree_top.clone());
        let same_cwd = effective_cwd == ctx.cwd;
        let mut ctx_configs = layout_configs.filter(|_| same_cwd);
        let targets = targets_of(&words);
        let profile = profile_of(&sub, &words);
        let explicit_yard = option_values(&words, "--target-dir", None).pop().map(|d| effective_cwd.join(d));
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

        let host = self.pick.host.clone();
        let policy = Policy {
            eh: self.flags.landing_pads || tests,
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
        env.set(names::TC_FINGERPRINT, self.pick.tc_print());
        env.set(names::TC_HOST, &host);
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
                if let Some(b3) = plugin_blake3_hex(p, &engine_id, &ctx.home) {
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

        if plugin.is_some() {
            let user_lto = env.present_value(names::LTO).is_some();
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
            if user_lto || mapped.is_some() {
                silence_cargo_lto(&mut env, &profile);
            }
        }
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
        refresh_setup(&mut plan, &policy);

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
            || (matches!(sub.as_str(), "test" | "t") && is_no_run_test_build(&words)))
            && !self.flags.uncached
            && crate::hotedit::fast_edit_applies(&plan);
        if layers.is_none() && fast_edit_eligible && plan.depot.is_some() {
            layers = Some(match raw_facts.discovered_for(&ctx.cwd) {
                Some(discovered) => ConfigLayers::from_discovered(&ctx.cwd, discovered, &words),
                None => ConfigLayers::gather(&ctx.cwd, cargo_home.as_deref(), &words),
            });
        }
        // Files named by the build's flags are keyed by content; one that cannot be read
        // makes whole-tree restore not applicable (never keyed around).
        let flag_files = if let Some(layers) = layers.as_ref()
            && (cast_eligible || fast_edit_eligible)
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
        // Fast edit compares this print with the one of the last successful build (§3.10);
        // it is taken again after the build (Cargo may have written the lock file).
        let hot_shape = |plan: &BuildPlan, shape_env: &ConductorEnv, inc_hinted: bool| match (&flag_files, &tree_top) {
            (Some(flag_files), Some(top)) if fast_edit_eligible => {
                let mut handed = shape_env.pairs();
                handed.retain(|(name, _)| name != names::DELTA && !(inc_hinted && name == names::CARGO_INCREMENTAL));
                let words: Vec<OsString> = crate::hotedit::state::words_without_jobs(&plan.cargo_words).into_iter().map(OsString::from).collect();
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
        // Fast whole-tree replay runs BEFORE scanning `build/` for cold-shelf detection,
        // creating a session directory, sweeping tmp leftovers, querying host battery/seat
        // load, opening the seat board, or setting up native C/C++ alias symlinks / ccache.
        let replay_enabled = wz_runtime::conductor::env_registry::default_on_flag_is_on(plan.env.get(names::REPLAY));
        let mut early_cast_planned = false;
        let mut early_cast_env: Option<Vec<(OsString, OsString)>> = None;
        let mut replay_env_path: Option<Option<OsString>> = None;
        if cast_eligible
            && replay_enabled
            && let Some(depot) = &plan.depot
            && let Some(flag_files) = &flag_files
        {
            let started = Instant::now();
            let saved_path = plan.env.get(names::PATH).map(OsString::from);
            apply_native_alias_path(&mut plan.env, ctx, Some(depot));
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
            cast = depot.plan_cast(&request);
            early_cast_planned = true;
            if let Some(found) = cast.as_ref().filter(|c| c.holds_record() && !c.record_watches_ccache())
                && let CastTry::Restored { hot_state_restored, hot_shape: restored_hot_shape, .. } =
                    depot.try_cast(found, started, quiet)
            {
                if hot_state_restored {
                    maybe_adopt_restored_hot_shape(
                        &plan.shelf,
                        restored_hot_shape.as_deref(),
                        || hot_shape(&plan, &plan.env, false),
                    );
                }
                clock_build(build_started_us, 0);
                if !release && !cfg!(test) && !knobs.pool_off && plan.plugin.is_some() {
                    let warm_cpu = plan_cpu(choose_budget(self.flags.cpu, knobs), knobs, &read_host_load(&plan.env));
                    let warm_lane = if warm_cpu.frontend_threads > 1 {
                        crate::poolmap::Lane::Many
                    } else {
                        crate::poolmap::Lane::One
                    };
                    crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
                }
                return RunCode::OK;
            }
            // Only snapshot the shaped replay env and PATH once early replay misses.
            let shaped_path = plan.env.get(names::PATH).map(OsString::from);
            early_cast_env = Some(plan.env.pairs());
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
        let cold = shelf_is_cold(&plan.yard, &plan.shelf);
        let need_incremental_check = cold
            && !knobs.cold_incremental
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
        if cold {
            plan.env.set(names::TREE_COLD, "1");
        }
        let incremental_hinted = cold_drops_incremental(cold, knobs.cold_incremental, &plan.env, config_chooses);
        if incremental_hinted {
            // The rustc wrapper drops Cargo's `-C incremental` from every unit. Cargo
            // itself must not see CARGO_INCREMENTAL=0: it hashes the setting into every
            // unit's metadata, so the first warm build would rebuild the whole tree.
            plan.env.set(names::TREE_FRESH, "1");
        }

        // Plan CPU budget early (fast sysctl/env check) so both early fast-patch and normal
        // builds share consistent `CPU_ZTHREADS` / `--cpu` scaling.
        let budget = choose_budget(self.flags.cpu, knobs);
        let host_load = read_host_load(&plan.env);
        let warm_cpu = plan_cpu(budget, knobs, &host_load);
        let warm_lane = if warm_cpu.frontend_threads > 1 {
            crate::poolmap::Lane::Many
        } else {
            crate::poolmap::Lane::One
        };
        let cpu = plan_cpu_for_build(budget, knobs, &host_load, cold);
        cpu.export(&mut plan.env);

        // Fast-patch runs before session setup, SeatBoard, native C/C++ alias creation, or the
        // post-nativecc cast re-plan: on a hit, return immediately.
        // Skip early attempt if a deferred ccache-watching whole-tree cast is pending or if the
        // recorded hot state watches `CCACHE_*` variables (which `nativecc::prepare` sets later).
        let deferred_ccache_cast = cast
            .as_ref()
            .is_some_and(|c| c.holds_record() && c.record_watches_ccache());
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
            crate::hotedit::wait_for_pending_hot_state(&delta_dir);
            let preloaded = crate::hotedit::state::HotState::read(&delta_dir);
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
                    apply_native_alias_path(&mut plan.env, ctx, plan.depot.as_ref());
                }
                let early_cue = crate::hotedit::HotCue { shape: hot_shape(&plan, &plan.env, incremental_hinted), started: SystemTime::now() };
                let (outcome, kept_candidate, unchanged_clean) = crate::hotedit::attempt_and_capture_fast(ctx, &plan, &early_cue, preloaded);
                if outcome == HotOutcome::Patched || unchanged_clean {
                    clock_build(build_started_us, 0);
                    return RunCode::OK;
                }
                // Restore original unshaped PATH before `nativecc::prepare` runs.
                match saved_path {
                    Some(p) => plan.env.set(names::PATH, p),
                    None => plan.env.remove(names::PATH),
                }
                early_hot = Some((outcome, early_cue, kept_candidate));
            }
        }

        let tmp = session_tmp_dir(&plan.env);
        sweep_crash_leftovers(&tmp);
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
        let board = SeatBoard::open(&ctx.home, &cpu, knobs);
        if let Some(board) = &board {
            board.export(&mut plan.env);
        }
        let user_words = plan.cargo_words.clone();
        if !jobs_given(&words) && plan.env.present_value(names::CARGO_BUILD_JOBS).is_none() {
            plan.cargo_words = with_jobs(&plan.cargo_words, cpu.jobs);
        }
        #[cfg(target_os = "macos")]
        if plan.env.present_value("TOOLCHAINS").is_none()
            && let Some(clang) = resolve_macos_linker_cached(&ctx.home, &plan.env, &ctx.self_exe)
        {
            plan.env.set(names::MACOS_LINKER, clang);
        }
        crate::nativecc::prepare(ctx, plan.depot.as_ref(), &mut plan.env);

        // Refresh the cast plan with the final environment Cargo will receive only when
        // a deferred ccache-watching record is pending, `nativecc::prepare` altered `PATH`
        // or enabled ccache mode, or any non-internal (`__WHIZZLER_*`) environment entry
        // changed since the early `plan_cast` call.
        if early_cast_planned
            && cast.is_some()
            && let Some(depot) = &plan.depot
            && let Some(flag_files) = &flag_files
        {
            let path_changed = replay_env_path
                .as_ref()
                .is_some_and(|before| plan.env.get(names::PATH).map(OsString::from) != *before);
            let ccache_active = plan.env.get(names::CC_CCACHE).is_some();
            let mut handed = plan.env.pairs();
            if incremental_hinted {
                handed.retain(|(name, _)| name != names::CARGO_INCREMENTAL);
            }
            let env_unchanged = early_cast_env
                .as_deref()
                .is_some_and(|before| cast_env_unchanged(before, &handed));
            if deferred_ccache_cast || path_changed || ccache_active || !env_unchanged {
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
                    handed_env: &handed,
                    flag_files,
                    cwd: &ctx.cwd,
                    facts: &facts,
                    cargo_config_paths: config_paths_for_cast.as_deref(),
                    cargo_config_contents: config_contents_for_cast.as_deref(),
                    canonical_cwd: canon_cwd_for_cast.as_deref(),
                };
                cast = depot.plan_cast(&request);
                if let Some(found) = cast.as_ref().filter(|c| c.holds_record())
                    && let CastTry::Restored { hot_state_restored, hot_shape: restored_hot_shape, .. } =
                        depot.try_cast(found, started, quiet)
                {
                    if hot_state_restored {
                        maybe_adopt_restored_hot_shape(
                            &plan.shelf,
                            restored_hot_shape.as_deref(),
                            || hot_shape(&plan, &plan.env, incremental_hinted),
                        );
                    }
                    clock_build(build_started_us, 0);
                    if !release {
                        crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
                    }
                    return RunCode::OK;
                }
            }
        }

        let (hot_cue, mut refresh_candidate, hot_outcome) = match early_hot {
            Some((outcome, cue, candidate)) => {
                if outcome == HotOutcome::NeedsRefresh {
                    plan.env.set(names::DELTA, "refresh");
                }
                (cue, candidate, outcome)
            }
            None => {
                let cue = crate::hotedit::HotCue { shape: hot_shape(&plan, &plan.env, incremental_hinted), started: SystemTime::now() };
                let mut candidate = None;
                let mut outcome = HotOutcome::Skipped;
                if fast_edit_eligible {
                    let (out, kept, unchanged_clean) = match deferred_hot_state.take() {
                        Some(state) => crate::hotedit::attempt_and_capture_fast(ctx, &plan, &cue, Some(state)),
                        None => {
                            let (o, k) = crate::hotedit::attempt_and_capture_loading(ctx, &plan, &cue);
                            (o, k, false)
                        }
                    };
                    outcome = out;
                    match outcome {
                        HotOutcome::Patched => {
                            clock_build(build_started_us, 0);
                            return RunCode::OK;
                        }
                        HotOutcome::Unchanged if unchanged_clean => {
                            clock_build(build_started_us, 0);
                            return RunCode::OK;
                        }
                        HotOutcome::NeedsRefresh => {
                            plan.env.set(names::DELTA, "refresh");
                        }
                        HotOutcome::Unchanged | HotOutcome::Skipped => {
                            candidate = kept;
                        }
                    }
                } else {
                    crate::hotedit::invalidate_spoofed_fingerprints_if_present(&plan.shelf);
                }
                (cue, candidate, outcome)
            }
        };

        if let Some(c) = cast.as_mut() {
            c.snapshot_git_index_mtime();
        }

        let events = rundir.as_ref().map(|d| d.layout.events.clone());
        let hot_units_log = rundir.as_ref().map(|d| crate::hotedit::hot_units_log(&d.layout));
        let hot_units_failed = rundir.as_ref().map(|d| crate::hotedit::hot_units_failed_marker(&d.layout));
        let delta_dropped = rundir.as_ref().map(|d| d.layout.delta_dropped.clone());
        let mut ledger = RetryLedger::default();
        let mut warned: Vec<String> = Vec::new();
        let (code, records) = loop {
            if let Some(events) = &events {
                let _ = std::fs::write(events, b"");
            }
            if let Some(marker) = &hot_units_failed {
                let _ = std::fs::remove_file(marker);
            }
            if let Some(log) = &hot_units_log {
                let _ = std::fs::write(log, b"");
            }
            let code = hand_to_cargo(ctx, &plan.cargo, &plan.cargo_words, &plan.env);
            let records = events.as_deref().map(read_journal).unwrap_or_default();
            if code == RunCode::OK || code == RunCode::TOOL_MISSING || InterruptGuard::was_broken_off() {
                break (code, records);
            }
            let fail_closed = knobs.strict || v2;
            if fail_closed && !failed_crates(&records).is_empty() {
                break (RunCode::FAILED, records);
            }
            let dropped = delta_dropped.as_deref().is_some_and(Path::exists);
            let Some(cause) = next_retry(&records, dropped, &ledger, fail_closed) else {
                let fresh = RetryLedger { attempts: 0, ..ledger.clone() };
                if ledger.attempts >= RETRY_LIMIT_COUNT && next_retry(&records, dropped, &fresh, fail_closed).is_some() {
                    voice.say_error(&lines::retries_exhausted(RETRY_LIMIT_COUNT));
                }
                break (code, records);
            };
            note_retry(&mut ledger, &cause);
            let attempt = ledger.attempts;
            match &cause {
                RetryCause::Fallback(crates) => {
                    for (krate, reason) in failed_crates(&records) {
                        if crates.contains(&krate) && voice.once(&format!("crashed:{krate}")) {
                            voice.say_warn(&lines::fallback_crashed(&krate, &reason));
                            warned.push(krate);
                        }
                    }
                    voice.say_note(&lines::retry_fallback(attempt, RETRY_LIMIT_COUNT, crates.len()));
                }
                RetryCause::Eager(krate) => {
                    plan.env.set(names::LAZY_LIBS, "0");
                    if auto_dev_lazy {
                        plan.env.remove(names::DEV_LAZY);
                    }
                    if let (Some(note), Some(top)) = (&wholelib_note, &tree_top)
                        && whizzler_depot::mint_owner_dirs(note.parent().unwrap_or(Path::new("."))).is_ok()
                    {
                        let _ = whizzler_depot::swap_in_owner_file(note, wholelib_note_text(top).as_bytes());
                    }
                    refresh_setup(&mut plan, &policy);
                    if let Some(c) = cast.as_mut() {
                        c.suppress();
                    }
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
                    refresh_setup(&mut plan, &policy);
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

        if code == RunCode::OK {
            summary::speak_digest(voice, &summary::digest_records(&records), quiet, &warned);
        }
        clock_build(build_started_us, code.0);
        let hot_units = rundir.as_ref().and_then(|d| crate::hotedit::read_unit_activity(&d.layout));
        drop(board);
        drop(rundir);
        // Do not block foreground exit scanning/shutting down surplus idle workers:
        // auto `berth_count` matches logical concurrency up to `MAX_AUTO_BERTHS` (10),
        // and any surplus workers (`berth >= WARM_RESERVE_BERTHS`) self-exit after `SURPLUS_IDLE_SECS`.

        if code != RunCode::OK && hot_outcome == HotOutcome::Unchanged {
            let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
            let _ = std::fs::remove_file(crate::hotedit::state::hot_state_file(&delta_dir));
        }
        // Fast edit's listing runs first: Cargo re-uplifts every executable even when
        // nothing is rebuilt, and the whole-tree recorder snapshots the outputs it checks.
        // On synchronous cast recording (or spawn fallback), capture one Cargo JSON
        // listing and one `build_env_names` pass and feed both consumers; on the async
        // path keep both detached workers (`spawn_cast_recorder` and `note_build_async`).
        let hot_cue_post = if code == RunCode::OK && fast_edit_eligible {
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
        if code == RunCode::OK
            && let (Some(depot), Some(found)) = (&plan.depot, &cast)
        {
            let synchronous = flag_is_on(plan.env.get(names::REPLAY_SYNC));
            let hot_sync = cfg!(test)
                || flag_is_on(plan.env.get(names::HOTEDIT_SYNC))
                || flag_is_on(std::env::var_os(names::HOTEDIT_SYNC).as_deref());
            let lister = Lister {
                program: plan.cargo.clone(),
                args: found.lister_words(&user_words),
                // Exactly what the build's Cargo received (wrapper routing variables and any
                // injected CARGO_INCREMENTAL included), so the listing is a true no-op.
                // Synchronous capture reads `&plan.env` directly and skips cloning `base_env`.
                base_env: if synchronous { Vec::new() } else { plan.env.pairs() },
                // The listing never compiles: a stale unit fails it instead (§11.8.8).
                env: vec![(OsString::from(names::SESSION), None), (OsString::from(crate::rustcwrap::LISTING_ONLY), Some(OsString::from("1")))],
                cwd: ctx.cwd.clone(),
            };
            if synchronous {
                let hot_pending = hot_cue_post
                    .and_then(|cue| crate::hotedit::prepare_note_build(&plan, &cue).map(|prepared| (cue, prepared)));
                if found.is_suppressed() {
                    if let Some((cue, prepared)) = hot_pending
                        && let Some(listing) = crate::hotedit::list_gears(ctx, &plan)
                    {
                        crate::hotedit::note_build_with_listing(ctx, &plan, &cue, prepared, &listing, None);
                    }
                    let _ = depot.record_cast(found, &[]);
                } else if let Some(listing) = capture_cast_listing(found, &lister, &plan.env, voice) {
                    if let Some((cue, prepared)) = hot_pending {
                        let env_names = whizzler_depot::build_env_names(&plan.shelf).ok();
                        crate::hotedit::note_build_with_listing(ctx, &plan, &cue, prepared, &listing, env_names.as_ref());
                        let _ = depot.record_cast_with_env_names(found, &listing, env_names.as_ref());
                    } else {
                        let _ = depot.record_cast(found, &listing);
                    }
                }
            } else if hot_sync {
                let mut hot_listing = None;
                let mut hot_env_names = None;
                let hot_pending = hot_cue_post
                    .and_then(|cue| crate::hotedit::prepare_note_build(&plan, &cue).map(|prepared| (cue, prepared)));
                if let Some((cue, prepared)) = hot_pending
                    && let Some(listing) = crate::hotedit::list_gears(ctx, &plan)
                {
                    let env_names = whizzler_depot::build_env_names(&plan.shelf).ok();
                    crate::hotedit::note_build_with_listing(ctx, &plan, &cue, prepared, &listing, env_names.as_ref());
                    hot_listing = Some(listing);
                    hot_env_names = env_names;
                }
                if depot.spawn_cast_recorder(found, &lister, SystemTime::now()).is_err() {
                    if found.is_suppressed() {
                        let _ = depot.record_cast(found, &[]);
                    } else if let Some(listing) = hot_listing {
                        let _ = depot.record_cast_with_env_names(found, &listing, hot_env_names.as_ref());
                    } else if let Some(listing) = capture_cast_listing(found, &lister, &plan.env, voice) {
                        let _ = depot.record_cast(found, &listing);
                    }
                }
            } else {
                // Spawn `note_build_async` BEFORE `spawn_cast_recorder` so `hot-state.pending`
                // exists before the cast recorder starts: `__note-hotedit` wins Cargo's target
                // lock first and the cast recorder waits for `hot-state.json` to snapshot it.
                if let Some(cue) = hot_cue_post {
                    crate::hotedit::note_build_async(ctx, &plan, &cue);
                }
                if depot.spawn_cast_recorder(found, &lister, SystemTime::now()).is_err() {
                    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
                    crate::hotedit::wait_for_pending_hot_state(&delta_dir);
                    if found.is_suppressed() {
                        let _ = depot.record_cast(found, &[]);
                    } else if let Some(listing) = capture_cast_listing(found, &lister, &plan.env, voice) {
                        let _ = depot.record_cast(found, &listing);
                    }
                }
            }
        } else if let Some(cue) = hot_cue_post {
            crate::hotedit::note_build_async(ctx, &plan, &cue);
        }
        if code == RunCode::OK && cold && !release {
            crate::pool::spawn_detached_prewarm(ctx, &plan, warm_lane);
        }
        if yard_is_scratch {
            let _ = std::fs::remove_dir_all(&yard);
        }
        code
    }
}

/// Default `GIT_OPTIONAL_LOCKS=0` when the user did not set it, so read-only Git probes
/// inside build scripts or proc-macros (such as `git-version`) do not rewrite `.git/index`
/// mid-build and make the post-build listing look stale.
fn ensure_git_optional_locks(env: &mut ConductorEnv) {
    const GIT_OPTIONAL_LOCKS: &str = "GIT_OPTIONAL_LOCKS";
    if env.get(GIT_OPTIONAL_LOCKS).is_none() {
        env.set(GIT_OPTIONAL_LOCKS, "0");
    }
}

/// Formats a failed listing command exit with the prioritised stderr excerpt.
fn format_lister_exit(status: std::process::ExitStatus, stderr: &[u8]) -> String {
    match whizzler_depot::listing_stderr_excerpt(stderr) {
        Some(detail) => format!("cargo exited with {status} ({detail})"),
        None => format!("cargo exited with {status}"),
    }
}

fn run_lister_cmd(lister: &Lister, env: &ConductorEnv) -> std::io::Result<std::process::Output> {
    let mut listing_env = env.clone();
    for (name, value) in &lister.env {
        match (name.to_str(), value) {
            (Some(n), Some(v)) => listing_env.set(n, v),
            (Some(n), None) => listing_env.remove(n),
            _ => {}
        }
    }
    let mut cmd = Command::new(&lister.program);
    cmd.args(&lister.args).current_dir(&lister.cwd);
    listing_env.apply(&mut cmd);
    crate::toolfacts::run::run_bounded(&mut cmd, LISTING_WAIT)
}

/// Runs the listing command for a synchronous whole-tree cast recording, including
/// the single `.git/index` fallback retry when a mid-build Git probe invalidated
/// Cargo's freshness check on an otherwise clean HEAD tree.
fn capture_cast_listing(
    plan: &whizzler_depot::CastPlan,
    lister: &Lister,
    env: &ConductorEnv,
    voice: &crate::voice::Voice,
) -> Option<Vec<u8>> {
    let tracing = flag_is_on(env.get(names::REPLAY_TRACE));
    match run_lister_cmd(lister, env) {
        Ok(out) if out.status.success() => Some(out.stdout),
        Ok(out) => {
            let why = format_lister_exit(out.status, &out.stderr);
            if whizzler_depot::listing_reports_compile(&out.stderr) && plan.index_mtime_changed() {
                match plan.verify_clean_head_tree() {
                    Ok(tree_before) => {
                        if tracing {
                            voice.note("depot cast: recorder: .git/index changed mid-build; retrying listing once without LISTING_ONLY");
                        }
                        let retry_lister = lister.without_listing_only();
                        match run_lister_cmd(&retry_lister, env) {
                            Ok(retry) if retry.status.success() => match plan.verify_clean_head_tree() {
                                Ok(tree_after) if tree_after == tree_before => Some(retry.stdout),
                                Ok(_) => {
                                    if tracing {
                                        voice.note("depot cast: recorder: listing failed (tree changed during .git/index fallback listing)");
                                    }
                                    None
                                }
                                Err(err) => {
                                    if tracing {
                                        voice.note(&format!("depot cast: recorder: listing failed (fallback verification failed: {err})"));
                                    }
                                    None
                                }
                            },
                            Ok(retry) => {
                                if tracing {
                                    voice.note(&format!(
                                        "depot cast: recorder: listing failed (retry after .git/index change: {})",
                                        format_lister_exit(retry.status, &retry.stderr)
                                    ));
                                }
                                None
                            }
                            Err(e) => {
                                if tracing {
                                    voice.note(&format!("depot cast: recorder: listing failed (retry after .git/index change: {e})"));
                                }
                                None
                            }
                        }
                    }
                    Err(err) => {
                        if tracing {
                            voice.note(&format!("depot cast: recorder: listing failed ({why}; fallback skipped: {err})"));
                        }
                        None
                    }
                }
            } else {
                if tracing {
                    voice.note(&format!("depot cast: recorder: listing failed ({why})"));
                }
                None
            }
        }
        Err(e) => {
            if tracing {
                voice.note(&format!("depot cast: recorder: listing failed ({e})"));
            }
            None
        }
    }
}

/// The per-build timing row.
fn clock_build(start_us: u64, exit: i32) {
    if let Some(log) = ClockLog::read_from_env() {
        log.append(&ClockRow::Build { start_us, end_us: crate::session::epoch_micros(), exit });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_builds_drop_incremental_unless_kept_or_chosen() {
        let none = ConductorEnv::seeded_with([]);
        assert!(cold_drops_incremental(true, false, &none, false));
        assert!(!cold_drops_incremental(false, false, &none, false), "warm builds keep Cargo's choice");
        assert!(!cold_drops_incremental(true, true, &none, false), "WHIZZLER_COLD_INCREMENTAL keeps it");
        assert!(!cold_drops_incremental(true, false, &none, true), "build.incremental in a config is honoured");
        for name in [names::CARGO_INCREMENTAL, names::CARGO_BUILD_INCREMENTAL] {
            let chosen = ConductorEnv::seeded_with([(OsString::from(name), OsString::from("1"))]);
            assert!(!cold_drops_incremental(true, false, &chosen, false), "{name} is honoured");
        }
    }

    #[test]
    fn git_optional_locks_defaults_to_zero_without_overriding_user() {
        let mut unset = ConductorEnv::seeded_with([]);
        ensure_git_optional_locks(&mut unset);
        assert_eq!(unset.text("GIT_OPTIONAL_LOCKS"), Some("0"));

        let mut user_one = ConductorEnv::seeded_with([(OsString::from("GIT_OPTIONAL_LOCKS"), OsString::from("1"))]);
        ensure_git_optional_locks(&mut user_one);
        assert_eq!(user_one.text("GIT_OPTIONAL_LOCKS"), Some("1"));

        let mut user_empty = ConductorEnv::seeded_with([(OsString::from("GIT_OPTIONAL_LOCKS"), OsString::from(""))]);
        ensure_git_optional_locks(&mut user_empty);
        assert_eq!(user_empty.get("GIT_OPTIONAL_LOCKS"), Some(std::ffi::OsStr::new("")));
    }

    #[test]
    fn listing_stderr_excerpt_prioritizes_errors_over_warnings() {
        assert_eq!(whizzler_depot::listing_stderr_excerpt(b"\n   \n\t"), None);
        let warnings_then_error = format!(
            "{}\n[wz error] second line\n",
            "warning: package.homepage is redundant with package.repository\n".repeat(10),
        );
        assert_eq!(
            whizzler_depot::listing_stderr_excerpt(warnings_then_error.as_bytes()),
            Some("[wz error] second line".to_string())
        );
        assert_eq!(
            whizzler_depot::listing_stderr_excerpt(b"warning: one\nerror: boom\n"),
            Some("error: boom".to_string())
        );
        assert_eq!(
            whizzler_depot::listing_stderr_excerpt(b"warning: one\nerror[E0001]: bad\n"),
            Some("error[E0001]: bad".to_string())
        );
        let long = "x".repeat(400);
        let excerpt = whizzler_depot::listing_stderr_excerpt(long.as_bytes()).expect("non-empty excerpt");
        assert_eq!(excerpt.chars().count(), 240);
    }

    #[test]
    fn shelf_is_cold_distinguishes_cast_restores_from_warm_cargo_state() {
        let root = std::env::temp_dir().join(format!("wz-shelf-cold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let cases: &[(&str, &[&str], &[&str], bool)] = &[
            ("missing", &[], &[], true),
            ("empty", &[""], &[], true),
            ("cast", &["debug/build/ripgrep/hash/out"], &["debug/build/ripgrep/hash/out/rg-hash", "debug/.whizzler-cast-head"], true),
            ("dot-fingerprint", &["debug/.fingerprint"], &[], false),
            ("incremental", &["debug/incremental"], &[], false),
            ("per-unit-fingerprint", &["debug/build/ripgrep/hash/fingerprint"], &[], false),
        ];

        for &(label, dirs, files, expect_cold) in cases {
            let yard = root.join(label);
            for rel in dirs {
                let target = if rel.is_empty() { yard.clone() } else { yard.join(rel) };
                std::fs::create_dir_all(&target).expect(label);
            }
            for rel in files {
                std::fs::write(yard.join(rel), b"x").expect(label);
            }
            assert_eq!(shelf_is_cold(&yard, &yard.join("debug")), expect_cold, "case {label}");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn macro_opt_for_profile_isolates_debug_and_release_setup_prints() {
        assert_eq!(macro_opt_for_profile(false), "0");
        assert_eq!(macro_opt_for_profile(true), "1");
        let env = ConductorEnv::default();
        let dev = setup_print(&SetupFacts {
            engine_id: "whizzler-v2:aa",
            landing_pads: false,
            landing_pads_msvc: false,
            foreign: false,
            macro_epoch: Some(MACRO_EPOCH),
            macro_opt: Some(macro_opt_for_profile(false)),
            tier: Some("dev"),
            relocate: true,
            env: &env,
        });
        let rel = setup_print(&SetupFacts {
            engine_id: "whizzler-v2:aa",
            landing_pads: false,
            landing_pads_msvc: false,
            foreign: false,
            macro_epoch: Some(MACRO_EPOCH),
            macro_opt: Some(macro_opt_for_profile(true)),
            tier: Some("dev"),
            relocate: true,
            env: &env,
        });
        assert_ne!(dev, rel, "setup_print must isolate macro_opt=0 from macro_opt=1");
    }

    #[cfg(unix)]
    #[test]
    fn apply_native_alias_path_prepends_and_dedups_without_touching_disk() {
        let base = crate::chores::burrow::scratch_den("early-alias-path");
        let home = base.join("home");
        let self_exe = base.join("whizzler");
        std::fs::write(&self_exe, b"").unwrap();
        let depot = Depot::at(base.join("depot"));
        let ctx = Ctx {
            cwd: base.clone(),
            home: home.clone(),
            self_exe: self_exe.clone(),
            toolchain_arg: None,
            knobs: crate::envplan::knobs::Knobs::default(),
            voice: crate::voice::Voice::for_stderr(),
        };
        let expected = crate::nativecc::alias::shim_den_path(&home, &self_exe);
        let initial = std::env::join_paths([PathBuf::from("/usr/bin"), expected.clone(), PathBuf::from("/bin")]).unwrap();
        let mut env = ConductorEnv::seeded_with([(OsString::from(names::PATH), initial)]);
        apply_native_alias_path(&mut env, &ctx, Some(&depot));
        let dirs: Vec<PathBuf> = std::env::split_paths(env.get(names::PATH).unwrap()).collect();
        assert_eq!(dirs, vec![expected.clone(), PathBuf::from("/usr/bin"), PathBuf::from("/bin")]);
        assert!(!expected.exists(), "early alias PATH shaping must not create alias dirs on disk");

        // No-op without a depot or when cc_off is enabled.
        let mut no_depot = ConductorEnv::seeded_with([(OsString::from(names::PATH), OsString::from("/usr/bin"))]);
        apply_native_alias_path(&mut no_depot, &ctx, None);
        assert_eq!(no_depot.text(names::PATH), Some("/usr/bin"));
        let off_ctx = Ctx { knobs: crate::envplan::knobs::Knobs { cc_off: true, ..crate::envplan::knobs::Knobs::default() }, ..ctx };
        apply_native_alias_path(&mut no_depot, &off_ctx, Some(&depot));
        assert_eq!(no_depot.text(names::PATH), Some("/usr/bin"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_subcommand_fast_paths_builtins_and_shorthands() {
        let env = ConductorEnv::seeded_with([]);
        let cwd = Path::new("/nonexistent-wz-alias-dir");
        for (input, want) in [
            ("build", "build"),
            ("b", "build"),
            ("check", "check"),
            ("c", "check"),
            ("test", "test"),
            ("t", "test"),
            ("run", "run"),
            ("r", "run"),
            ("bench", "bench"),
            ("clippy", "clippy"),
            ("doc", "doc"),
            ("d", "doc"),
            ("rustc", "rustc"),
            ("rustdoc", "rustdoc"),
            ("install", "install"),
            ("fix", "fix"),
            ("package", "package"),
            ("publish", "publish"),
            ("remove", "remove"),
            ("rm", "remove"),
        ] {
            let got = resolve_subcommand(OsStr::new(input), &[OsString::from("--release")], cwd, &env);
            assert_eq!(got.subcommand, want, "input={input}");
            assert_eq!(got.args, [OsString::from("--release")]);
        }

        // Custom alias still delegates to `untangle_alias` and reads `CARGO_ALIAS_*`.
        let alias_env = ConductorEnv::seeded_with([(OsString::from("CARGO_ALIAS_FASTBUILD"), OsString::from("build --release"))]);
        let got = resolve_subcommand(OsStr::new("fastbuild"), &[OsString::from("-p"), OsString::from("app")], cwd, &alias_env);
        assert_eq!(got.subcommand, "build");
        assert_eq!(got.args, [OsString::from("--release"), OsString::from("-p"), OsString::from("app")]);
    }

    #[test]
    fn hot_state_top_level_shape_handles_nesting_duplicates_and_escapes() {
        let sample = br#"{"cargo_words":["build"],"env_seen":[["FAKE","\"shape\":\"wrong\""]],"nested":{"shape":"inner"},"shape":"abc123","sources":[]}"#;
        assert_eq!(hot_state_top_level_shape(sample), Some("abc123"));
        let dup = br#"{"shape":"first","other":[1,2,{"x":"a}b"}],"shape":"second"}"#;
        assert_eq!(hot_state_top_level_shape(dup), Some("second"));
        assert_eq!(hot_state_top_level_shape(br#"{"shape":"a\"b"}"#), None);
        assert_eq!(hot_state_top_level_shape(br#"{"other":1}"#), None);
        assert_eq!(hot_state_top_level_shape(br#"{"shape":"#), None);

        // `maybe_adopt_restored_hot_shape` skips calling `shape_fn` when `hot-state.json` is absent
        // and skips rewriting when `"shape"` already matches.
        let base = crate::chores::burrow::scratch_den("adopt-hot-shape");
        let shelf = base.join("debug");
        let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
        let mut called = false;
        maybe_adopt_restored_hot_shape(&shelf, None, || {
            called = true;
            Some("abc123".into())
        });
        assert!(!called, "shape_fn must not run when hot-state.json is absent");

        // When `restored_shape` is supplied by `CastTry::Restored`, matching shape skips disk reads.
        maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("abc123".into()));
        assert!(!delta_dir.exists(), "matching restored_shape must not touch disk");

        let state = crate::hotedit::state::HotState {
            shape: "abc123".into(),
            cwd: base.clone(),
            cargo_words: vec!["build".into()],
            sources: Vec::new(),
            pinned: Vec::new(),
            gears: Vec::new(),
            open_packages: Vec::new(),
            open_scripts: Vec::new(),
            env_seen: Vec::new(),
        };
        std::fs::create_dir_all(&delta_dir).unwrap();
        state.write(&delta_dir).unwrap();
        let state_path = crate::hotedit::state::hot_state_file(&delta_dir);
        let before = std::fs::read(&state_path).unwrap();
        maybe_adopt_restored_hot_shape(&shelf, None, || Some("abc123".into()));
        assert_eq!(std::fs::read(&state_path).unwrap(), before);
        maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("abc123".into()));
        assert_eq!(std::fs::read(&state_path).unwrap(), before);
        maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("def456".into()));
        assert_eq!(crate::hotedit::state::HotState::read(&delta_dir).unwrap().shape, "def456");
        maybe_adopt_restored_hot_shape(&shelf, None, || Some("ghi789".into()));
        assert_eq!(crate::hotedit::state::HotState::read(&delta_dir).unwrap().shape, "ghi789");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn profile_chooses_incremental_with_manifest_reuses_parsed_document() {
        let base = crate::chores::burrow::scratch_den("reuse-manifest-inc");
        let manifest_path = base.join("Cargo.toml");
        std::fs::write(&manifest_path, "[package]\nname = \"p\"\n[profile.release]\nlto = true\n").unwrap();
        let mut parsed = load_root_manifest(Some(&base));
        let mut loaded = true;
        // Mutate Cargo.toml after initial parse: reusing `parsed` must not re-read disk.
        std::fs::write(&manifest_path, "[package]\nname = \"p\"\n[profile.dev]\nincremental = true\n").unwrap();
        let env = ConductorEnv::default();
        let layers = ConfigLayers::gather(&base.join("nonexistent-dir"), None, &[]);
        assert!(!profile_chooses_incremental_with_manifest(
            &env,
            Some(&base),
            &mut parsed,
            &mut loaded,
            &layers,
            "dev",
        ));

        // When the pre-parsed manifest itself specifies `[profile.dev].incremental`, return true directly.
        let mut parsed_inc = "[package]\nname = \"p\"\n[profile.dev]\nincremental = true\n"
            .parse::<toml_edit::DocumentMut>()
            .ok();
        assert!(profile_chooses_incremental_with_manifest(
            &env,
            Some(&base),
            &mut parsed_inc,
            &mut loaded,
            &layers,
            "test",
        ));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cached_cargo_facts_memoizes_queries_within_one_build() {
        let base = crate::chores::burrow::scratch_den("cached-facts");
        let project = base.join("p");
        std::fs::create_dir_all(project.join(".cargo")).unwrap();
        std::fs::write(project.join("Cargo.toml"), "[package]\nname = \"p\"\n").unwrap();
        let env = ConductorEnv::seeded_with([(OsString::from("CARGO_HOME"), base.join("home").into_os_string())]);
        let raw = cargo_facts::ProjectFacts::new(&env, Some(project.clone()));
        let cached = CachedCargoFacts::new(&raw);
        use whizzler_depot::CargoFacts;
        assert!(!cached.config_moves_yard(&project));
        // Mutate config on disk after caching: cached wrapper returns the memoized answer.
        std::fs::write(project.join(".cargo/config.toml"), "[build]\ntarget-dir = \"other\"\n").unwrap();
        assert!(!cached.config_moves_yard(&project));
        let canon = std::fs::canonicalize(&project).unwrap();
        assert_eq!(cached.tree_top(&project), Some(canon.clone()));
        assert_eq!(cached.tree_top(&project), Some(canon));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cast_request_config_overrides_guards_lexical_cwd_and_windows_verbatim_paths() {
        let base = crate::chores::burrow::scratch_den("cast-req-overrides");
        let dot_cargo = base.join(".cargo");
        std::fs::create_dir_all(&dot_cargo).unwrap();
        let cfg_path = dot_cargo.join("config.toml");
        let raw_cfg = b"[build]\njobs = 2\r\n";
        std::fs::write(&cfg_path, raw_cfg).unwrap();
        let canon = crate::toolfacts::cargo_layout::canonical_clean(&base);
        let discovered = crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&canon, None);

        // Before `parsed_docs()` populates the OnceCell, `raw_config_contents()` returns `None` (no extra IO).
        let (cast_cfg_unloaded, cast_contents_unloaded, _) =
            cast_request_config_overrides(&canon, Some(&discovered));
        assert!(cast_contents_unloaded.is_none());
        if !cfg!(windows) {
            assert!(cast_cfg_unloaded.is_some());
        }

        // Once loaded, matching canonical cwd reuses exact raw bytes off Windows.
        // Ancestor dirs above `temp_dir()` (e.g. `%USERPROFILE%\.cargo\config.toml`) may also exist.
        assert!(!discovered.parsed_docs().is_empty());
        let (cast_cfg, cast_contents, cast_cwd) = cast_request_config_overrides(&canon, Some(&discovered));
        if cfg!(windows) {
            assert!(cast_cfg.is_none(), "Windows must not pass stripped paths into CastRequest::cargo_config_paths");
            assert!(cast_contents.is_none(), "Windows must not pass stripped paths into CastRequest::cargo_config_contents");
            assert!(cast_cwd.is_none(), "Windows must not pass stripped paths into CastRequest::canonical_cwd");
        } else {
            assert!(cast_cfg.is_some());
            let expected_cfg = canon.join(".cargo").join("config.toml");
            let contents = cast_contents.expect("loaded Parsed config provides raw bytes");
            assert_eq!(contents.first(), Some(&(expected_cfg, raw_cfg.to_vec())));
            assert_eq!(cast_cwd.as_deref(), Some(canon.as_path()));
        }

        // Invalid TOML forces fallback (`raw_config_contents() == None`).
        std::fs::write(&cfg_path, b"not valid toml {{{").unwrap();
        let bad_discovered = crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&canon, None);
        let _ = bad_discovered.parsed_docs();
        assert!(bad_discovered.raw_config_contents().is_none());

        // Lexical cwd differing from canonical cwd must not reuse `discovered.all_files` or raw bytes.
        let non_canon = base.join("other");
        let (cast_cfg2, cast_contents2, _) = cast_request_config_overrides(&non_canon, Some(&discovered));
        assert!(cast_cfg2.is_none());
        assert!(cast_contents2.is_none());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cast_env_unchanged_ignores_internal_handoff_markers_only() {
        let pairs = |items: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            items.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect()
        };
        let base = pairs(&[("PATH", "/wz:/usr/bin"), ("CC", "cc"), ("RUSTFLAGS", "-Copt-level=3")]);
        let with_internal = pairs(&[
            ("RUSTFLAGS", "-Copt-level=3"),
            (names::TREE_FRESH, "1"),
            (names::CPU_ZTHREADS, "1"),
            (names::SESSION, "/tmp/session/events"),
            (names::SLOT_COUNT, "10"),
            (names::NATIVE_WRAPPERS, "/wz"),
            (names::ROLE_CC, "1"),
            (names::CC_OBJDIR, "/depot"),
            ("PATH", "/wz:/usr/bin"),
            ("CC", "cc"),
        ]);
        assert!(cast_env_unchanged(&base, &with_internal));

        for changed in [
            pairs(&[("PATH", "/usr/bin"), ("CC", "cc"), ("RUSTFLAGS", "-Copt-level=3")]),
            pairs(&[("PATH", "/wz:/usr/bin"), ("CC", "clang"), ("RUSTFLAGS", "-Copt-level=3")]),
            pairs(&[
                ("PATH", "/wz:/usr/bin"),
                ("CC", "cc"),
                ("RUSTFLAGS", "-Copt-level=3"),
                ("CCACHE_NODIRECT", "1"),
            ]),
            pairs(&[
                ("PATH", "/wz:/usr/bin"),
                ("CC", "cc"),
                ("RUSTFLAGS", "-Copt-level=3"),
                (names::TIMINGS_LOG, "/tmp/clock.tsv"),
            ]),
            pairs(&[
                ("PATH", "/wz:/usr/bin"),
                ("CC", "cc"),
                ("RUSTFLAGS", "-Copt-level=3"),
                (names::CARGO_INCREMENTAL, "0"),
            ]),
        ] {
            assert!(!cast_env_unchanged(&base, &changed), "expected change detected for {changed:?}");
        }
    }

    #[test]
    fn has_git_ancestor_detects_git_dir_and_gitfile_and_skips_non_git() {
        let base = crate::chores::burrow::scratch_den("git-ancestor");
        let plain = base.join("plain/sub");
        std::fs::create_dir_all(&plain).unwrap();
        assert!(!has_git_ancestor(&plain), "scratch dir under /tmp must not have .git");

        let repo = base.join("repo/nested/pkg");
        std::fs::create_dir_all(base.join("repo/.git")).unwrap();
        std::fs::create_dir_all(&repo).unwrap();
        assert!(has_git_ancestor(&repo));

        let wt = base.join("wt/sub");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(base.join("wt/.git"), b"gitdir: ../repo/.git/worktrees/wt\n").unwrap();
        assert!(has_git_ancestor(&wt));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn plugin_blake3_hex_reuses_x86_engine_id_or_engine_memo() {
        let base = crate::chores::burrow::scratch_den("plugin-b3");
        let home = base.join("home");
        let plugin = base.join("libplugin.dylib");
        std::fs::write(&plugin, b"fake plugin binary").unwrap();
        let expected = wz_runtime::hash::blake3_hex(b"fake plugin binary");

        // Fast path: x86-64 `whizzler-v2:blake3-<hex>` extracts directly without reading disk.
        let fake_hex = "a".repeat(64);
        assert_eq!(
            plugin_blake3_hex(Path::new("/nonexistent"), &format!("whizzler-v2:blake3-{fake_hex}"), &home),
            Some(fake_hex),
        );

        // Fallback when memo is absent hashes once and matches BLAKE3 of file bytes.
        assert_eq!(plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home), Some(expected));

        // Settled memo v3 hit returns the memoized BLAKE3 without re-hashing the file.
        let canonical = std::fs::canonicalize(&plugin).unwrap();
        let meta = std::fs::metadata(&canonical).unwrap();
        #[cfg(unix)]
        let (dev, ino, mod_ns, chg_ns) = {
            use std::os::unix::fs::MetadataExt;
            (
                meta.dev(),
                meta.ino(),
                i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
            )
        };
        #[cfg(not(unix))]
        let (dev, ino, mod_ns, chg_ns) = (0u64, 0u64, 0i128, 0i128);
        let sentinel = "b".repeat(64);
        let mut sha = wz_runtime::conductor::sha256::Sha256::new();
        sha.update(canonical.as_os_str().as_encoded_bytes());
        let slot = home.join("cache/engine-memo").join(format!("{}.memo", &sha.hex()[..32]));
        let algo = if cfg!(target_arch = "x86_64") { "blake3" } else { "sha256" };
        let esc_path = memo_escape_path(&canonical);
        let body = format!(
            "wz-engine-memo 3\nalgo {algo}\npath {esc_path}\ndev {dev}\nino {ino}\nlen {}\nmod_ns {mod_ns}\nchg_ns {chg_ns}\ndigest {}\nblake3 {sentinel}\ndriver -\n",
            meta.len(),
            "0".repeat(64),
        );
        whizzler_depot::swap_in_owner_note(&slot, body.as_bytes()).unwrap();
        #[cfg(unix)]
        {
            assert_eq!(plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home), Some(sentinel));
            // Mismatched path or algo must reject the memo and fall back to hashing the file.
            let bad_path = body.replace(&format!("path {esc_path}\n"), "path /wrong/plugin.dylib\n");
            whizzler_depot::swap_in_owner_note(&slot, bad_path.as_bytes()).unwrap();
            assert_eq!(
                plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home),
                Some(wz_runtime::hash::blake3_hex(b"fake plugin binary")),
            );
            let bad_algo = body.replace(&format!("algo {algo}\n"), "algo md5\n");
            whizzler_depot::swap_in_owner_note(&slot, bad_algo.as_bytes()).unwrap();
            assert_eq!(
                plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home),
                Some(wz_runtime::hash::blake3_hex(b"fake plugin binary")),
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_linker_cache_reuses_valid_entry_and_respects_custom_cc() {
        use std::os::unix::fs::PermissionsExt;

        let base = crate::chores::burrow::scratch_den("macos-linker-cache");
        let home = base.join("home");
        let fake_bin = base.join("bin");
        std::fs::create_dir_all(&fake_bin).unwrap();
        let fake_clang = base.join("clang");
        std::fs::write(&fake_clang, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake_clang, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Custom `cc` ahead of `/usr/bin/cc` on PATH must not be bypassed.
        let custom_cc = fake_bin.join("cc");
        std::fs::write(&custom_cc, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&custom_cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        let custom_env = ConductorEnv::seeded_with([(
            OsString::from(names::PATH),
            OsString::from(format!("{}:/usr/bin:/bin", fake_bin.display())),
        )]);
        assert_eq!(resolve_macos_linker_cached(&home, &custom_env, Path::new("/nonexistent/whizzler")), None);

        // Pre-populated `xcode-clang.v1` with matching key returns cached clang without spawning xcrun.
        let std_env = ConductorEnv::seeded_with([
            (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
            (OsString::from(names::DEVELOPER_DIR), OsString::from("/fake/dev/dir")),
        ]);
        let key = xcode_clang_cache_key(
            &std_env,
            Path::new("/var/db/xcode_select_link"),
            Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"),
        )
        .unwrap();
        let cache_path = home.join("cache/xcode-clang.v1");
        whizzler_depot::mint_owner_dirs(cache_path.parent().unwrap()).unwrap();
        whizzler_depot::swap_in_owner_note(&cache_path, format!("{key}\n{}\n", fake_clang.display()).as_bytes()).unwrap();
        assert_eq!(
            resolve_macos_linker_cached(&home, &std_env, Path::new("/nonexistent/whizzler")),
            Some(fake_clang),
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
