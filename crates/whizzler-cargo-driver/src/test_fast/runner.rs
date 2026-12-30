//! Cargo-faithful direct test harness executor for zero-Cargo `whizzler test`.
//!
//! Runs recorded (or freshly in-place patched) test harness binaries directly
//! without spawning Cargo or acquiring `.cargo-lock`, preserving Cargo's working
//! directory, dynamic library paths, `CARGO_*` / `build.rs` environment variables,
//! stderr `Running ...` headers, `--no-fail-fast`, and exit code `101` on failure.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::config_layers::ConfigLayers;
use crate::frontdesk::plan::path_with_first;
use crate::hotedit::state::{HotHarness, HotState};
use crate::seams::{BuildPlan, RunCode};

use super::parse::TestInvocation;

/// Environment variables Cargo sets on test harnesses that we may carry from a
/// compiled `Recipe` or `build-script-executed` listing.
const RUNTIME_CARGO_ENV_PREFIXES: &[&str] = &["CARGO_PKG_", "CARGO_BIN_EXE_"];
const RUNTIME_CARGO_ENV_EXACT: &[&str] = &[
    "CARGO_MANIFEST_DIR",
    "CARGO_MANIFEST_PATH",
    "CARGO_TARGET_TMPDIR",
    "OUT_DIR",
];

/// Returns `true` when `key` is a Cargo-owned runtime env var suitable for saving
/// on a `HotHarness` from `Recipe::envs`.
pub fn is_harness_runtime_env(key: &str) -> bool {
    RUNTIME_CARGO_ENV_EXACT.contains(&key)
        || RUNTIME_CARGO_ENV_PREFIXES.iter().any(|p| key.starts_with(p))
}

/// Checks whether direct execution of `state.test_harnesses` is 100% sound for
/// `test_inv` (fail-closed: returns `Err(reason)` to delegate to Cargo).
pub fn can_direct_run_tests(
    plan: &BuildPlan,
    test_inv: &TestInvocation,
    state: &HotState,
    layers: Option<&ConfigLayers>,
) -> Result<(), String> {
    if test_inv.no_run {
        return Ok(());
    }
    if state.test_harnesses.is_empty() {
        return Err("no recorded test harnesses".to_string());
    }
    if !test_inv.has_target_selector && state.has_doctests {
        return Err("package has doctests; pass --lib or a target selector to skip doctests".to_string());
    }
    if has_configured_target_runner(plan, layers) {
        return Err("target runner is configured".to_string());
    }
    for harness in &state.test_harnesses {
        if harness.custom_harness {
            return Err(format!("target `{}` uses harness = false", harness.name));
        }
        if !harness.exe.is_file() {
            return Err(format!("test harness binary missing: {}", harness.exe.display()));
        }
        if !harness.package_dir.is_dir() {
            return Err(format!("package directory missing: {}", harness.package_dir.display()));
        }
    }
    Ok(())
}

/// Returns `true` when `CARGO_TARGET_<TRIPLE>_RUNNER` or `target.*.runner` is configured.
fn has_configured_target_runner(plan: &BuildPlan, layers: Option<&ConfigLayers>) -> bool {
    let target = plan.targets.first().map(String::as_str).unwrap_or(&plan.host);
    let upper = target.to_ascii_uppercase().replace('-', "_");
    let env_key = format!("CARGO_TARGET_{upper}_RUNNER");
    if plan.env.present_value(&env_key).is_some() {
        return true;
    }
    let Some(layers) = layers else {
        return false;
    };
    for doc in layers.documents() {
        let Some(target_tbl) = doc.get("target").and_then(|t| t.as_table_like()) else {
            continue;
        };
        for (k, v) in target_tbl.iter() {
            if v.as_table_like().and_then(|t| t.get("runner")).is_some()
                && (k == target || k.starts_with("cfg("))
            {
                return true;
            }
        }
    }
    false
}

/// Executes all recorded `test_harnesses` in deterministic Cargo order (lib unit tests
/// -> bin unit tests -> integration tests -> examples -> benches), returning `RunCode::OK`
/// or `RunCode(101)` (matching Cargo's normalized test-failure exit status).
pub fn execute_harnesses(
    plan: &BuildPlan,
    test_inv: &TestInvocation,
    harnesses: &[HotHarness],
    toolchain_lib_dir: &Path,
) -> RunCode {
    let mut ordered: Vec<&HotHarness> = harnesses.iter().collect();
    ordered.sort_by_key(|h| (kind_rank(&h.kind), h.name.as_str(), h.exe.as_os_str()));

    let mut any_failed = false;
    let tree_top = plan.env.present_value(names::TREE_TOP).map(PathBuf::from);
    for harness in ordered {
        if let Some(tmp_dir) = &harness.tmp_dir {
            let _ = std::fs::create_dir_all(tmp_dir);
        }
        if !test_inv.quiet {
            print_running_header(harness, tree_top.as_deref(), &plan.ctx_cwd);
        }
        let status = run_single_harness(plan, test_inv, harness, toolchain_lib_dir);
        if !status {
            any_failed = true;
            if !test_inv.no_fail_fast {
                return RunCode(101);
            }
        }
    }
    if any_failed {
        RunCode(101)
    } else {
        RunCode::OK
    }
}

fn kind_rank(kind: &str) -> u8 {
    match kind {
        "lib" => 0,
        "bin" => 1,
        "test" => 2,
        "example" => 3,
        "bench" => 4,
        _ => 5,
    }
}

fn print_running_header(harness: &HotHarness, tree_top: Option<&Path>, cwd: &Path) {
    let base = tree_top.unwrap_or(cwd);
    let rel_exe = harness
        .exe
        .strip_prefix(base)
        .or_else(|_| harness.exe.strip_prefix(cwd))
        .unwrap_or(&harness.exe);
    let rel_src = harness
        .src_path
        .as_deref()
        .map(|p| p.strip_prefix(base).or_else(|_| p.strip_prefix(cwd)).unwrap_or(p));
    match (harness.kind.as_str(), rel_src) {
        ("lib" | "bin", Some(src)) => {
            eprintln!("     Running unittests {} ({})", src.display(), rel_exe.display());
        }
        (_, Some(src)) => {
            eprintln!("     Running {} ({})", src.display(), rel_exe.display());
        }
        ("lib" | "bin", None) => {
            eprintln!("     Running unittests {} ({})", harness.name, rel_exe.display());
        }
        _ => {
            eprintln!("     Running {} ({})", harness.name, rel_exe.display());
        }
    }
}

fn run_single_harness(
    plan: &BuildPlan,
    test_inv: &TestInvocation,
    harness: &HotHarness,
    toolchain_lib_dir: &Path,
) -> bool {
    let mut cmd = Command::new(&harness.exe);
    cmd.current_dir(&harness.package_dir);
    if let Some(filter) = &test_inv.test_filter {
        cmd.arg(filter);
    }
    cmd.args(&test_inv.runner_args);

    // Inherit live user environment while stripping Whizzler's internal compiler wrapper markers.
    for (k, _) in std::env::vars_os() {
        if let Some(name) = k.to_str()
            && (name.starts_with(names::HANDOFF_FAMILY)
                || name == names::RUSTC_WRAPPER
                || name == names::RUSTC_WORKSPACE_WRAPPER
                || name == names::RUSTDOC_WRAPPER)
        {
            cmd.env_remove(&k);
        }
    }

    cmd.env(names::CARGO, &plan.cargo);
    cmd.env(names::CARGO_MANIFEST_DIR, &harness.package_dir);
    cmd.env("CARGO_MANIFEST_PATH", harness.package_dir.join("Cargo.toml"));
    for (k, v) in &harness.env {
        cmd.env(k, v);
    }

    // Build dynamic library search path matching Cargo's test runner.
    let dylib_var = dylib_env_var();
    let mut dylib_val = std::env::var_os(dylib_var);
    let mut search_dirs: Vec<PathBuf> = vec![
        plan.shelf.join("deps"),
        plan.shelf.clone(),
    ];
    search_dirs.extend(harness.dylib_paths.iter().cloned());
    if toolchain_lib_dir.is_dir() {
        search_dirs.push(toolchain_lib_dir.to_path_buf());
    }
    // Prepend in reverse so `<shelf>/deps` ends up first.
    for dir in search_dirs.into_iter().rev() {
        if let Some(joined) = path_with_first(&dir, dylib_val.as_deref()) {
            dylib_val = Some(joined);
        }
    }
    if let Some(val) = dylib_val {
        cmd.env(dylib_var, val);
    }

    cmd.status().is_ok_and(|s| s.success())
}

fn dylib_env_var() -> &'static str {
    if cfg!(target_os = "macos") {
        "DYLD_FALLBACK_LIBRARY_PATH"
    } else if cfg!(windows) {
        "PATH"
    } else {
        "LD_LIBRARY_PATH"
    }
}

/// Parameters for executing a standalone test binary directly (shared with `test_slice`).
pub struct StandaloneHarness<'a> {
    pub exe: &'a Path,
    pub package_dir: &'a Path,
    pub package_name: &'a str,
    pub cargo: &'a Path,
    pub shelf: &'a Path,
    pub toolchain_lib_dir: &'a Path,
    pub filter: Option<&'a OsString>,
    pub runner_args: &'a [OsString],
}

/// Helper to execute a single test binary directly with explicit manifest/cwd and args
/// (shared with `test_slice`).
pub fn execute_standalone_harness(spec: &StandaloneHarness<'_>) -> RunCode {
    let StandaloneHarness {
        exe,
        package_dir,
        package_name,
        cargo,
        shelf,
        toolchain_lib_dir,
        filter,
        runner_args,
    } = *spec;
    let mut cmd = Command::new(exe);
    cmd.current_dir(package_dir);
    if let Some(f) = filter {
        cmd.arg(f);
    }
    cmd.args(runner_args);

    for (k, _) in std::env::vars_os() {
        if let Some(name) = k.to_str()
            && (name.starts_with(names::HANDOFF_FAMILY)
                || name == names::RUSTC_WRAPPER
                || name == names::RUSTC_WORKSPACE_WRAPPER
                || name == names::RUSTDOC_WRAPPER)
        {
            cmd.env_remove(&k);
        }
    }
    cmd.env(names::CARGO, cargo);
    cmd.env(names::CARGO_MANIFEST_DIR, package_dir);
    cmd.env("CARGO_MANIFEST_PATH", package_dir.join("Cargo.toml"));
    cmd.env(names::CARGO_PKG_NAME, package_name);

    let dylib_var = dylib_env_var();
    let mut dylib_val = std::env::var_os(dylib_var);
    for dir in [toolchain_lib_dir, shelf, &shelf.join("deps")] {
        if dir.is_dir()
            && let Some(joined) = path_with_first(dir, dylib_val.as_deref())
        {
            dylib_val = Some(joined);
        }
    }
    if let Some(val) = dylib_val {
        cmd.env(dylib_var, val);
    }

    match cmd.status() {
        Ok(s) if s.success() => RunCode::OK,
        Ok(_) => RunCode(101),
        Err(_) => RunCode::FAILED,
    }
}

/// Checks whether the caller opted out of zero-Cargo direct test execution.
pub fn fast_test_disabled(env: &ConductorEnv) -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(env.get("WHIZZLER_FAST_TEST_OFF"))
}

/// Returns `true` when `plan` is a plain `test`/`t` run (without `--no-run`) that cannot
/// execute `state.test_harnesses` directly (checked BEFORE patching so we never patch and
/// then fall back to Cargo).
pub fn direct_test_blocked(plan: &BuildPlan, state: &HotState, layers: Option<&ConfigLayers>) -> bool {
    if !matches!(plan.subcommand.as_str(), "test" | "t") {
        return false;
    }
    let Some(inv) = super::parse::parse_test_invocation(&plan.cargo_words, true) else {
        return true;
    };
    !inv.no_run && (fast_test_disabled(&plan.env) || can_direct_run_tests(plan, &inv, state, layers).is_err())
}

/// Executes recorded/patched test harnesses on a `HotOutcome::Patched` or `unchanged_clean`
/// hit. Returns `Some(RunCode)` when handled directly (`RunCode::OK` for `build` / `test --no-run`,
/// or the harness exit code for `whizzler test`), or `None` to fall back to Cargo.
pub fn finish_hot_hit(
    plan: &BuildPlan,
    state: Option<&HotState>,
    layers: Option<&ConfigLayers>,
    toolchain_lib_dir: &Path,
) -> Option<RunCode> {
    if !matches!(plan.subcommand.as_str(), "test" | "t") {
        return Some(RunCode::OK);
    }
    let inv = super::parse::parse_test_invocation(&plan.cargo_words, true)?;
    if inv.no_run {
        return Some(RunCode::OK);
    }
    if fast_test_disabled(&plan.env) {
        return None;
    }
    let state = state?;
    if can_direct_run_tests(plan, &inv, state, layers).is_err() {
        return None;
    }
    Some(execute_harnesses(plan, &inv, &state.test_harnesses, toolchain_lib_dir))
}

/// Builds `HotHarness` entries and `has_doctests` from Cargo's JSON listing,
/// recorded `Recipe`s, and `SpliceTicket`s (used inside `hotedit::gather_state_with`).
pub fn build_hot_harnesses(
    listing: &[u8],
    recipes: &[crate::hotedit::recipe::Recipe],
    tickets: &[crate::splice::image::SpliceTicket],
    setup_print: &str,
) -> (Vec<HotHarness>, bool) {
    let meta = whizzler_depot::listed_test_metadata(listing);
    let mut harnesses = Vec::with_capacity(meta.harnesses.len());
    for h in meta.harnesses {
        let mut env_map = std::collections::BTreeMap::<String, String>::new();
        let mut dylib_paths = Vec::new();
        let mut tmp_dir = None;

        // First collect Cargo-owned runtime env vars captured in the harness's compile Recipe.
        if let Some(recipe) = recipes
            .iter()
            .find(|r| r.exe && r.setup_print == setup_print && paths_equal(&r.rlib, &h.exe))
        {
            for (k, v) in &recipe.envs {
                if is_harness_runtime_env(k) {
                    if k == "CARGO_TARGET_TMPDIR" {
                        tmp_dir = Some(PathBuf::from(v));
                    }
                    env_map.insert(k.clone(), v.clone());
                }
            }
        }
        // Overlay `build-script-executed` outputs (`OUT_DIR`, `cargo:rustc-env`, `linked_paths`).
        if let Some(bs) = meta.build_scripts.get(&h.package_id) {
            if let Some(out_dir) = &bs.out_dir {
                env_map
                    .entry("OUT_DIR".to_string())
                    .or_insert_with(|| out_dir.to_string_lossy().into_owned());
            }
            for (k, v) in &bs.env {
                env_map.insert(k.clone(), v.clone());
            }
            dylib_paths.extend(bs.linked_paths.iter().cloned());
        }
        // Detect `harness = false`: either Cargo reported `target.test == false`, OR
        // a matching SpliceTicket exists without the `test:` harness prefix.
        let ticket_non_harness = tickets
            .iter()
            .find(|t| t.setup == setup_print && paths_equal(&t.output, &h.exe))
            .is_some_and(|t| {
                !t.target
                    .as_deref()
                    .is_some_and(|name| name.starts_with(crate::hotedit::HARNESS_TARGET_PREFIX))
            });
        let custom_harness = !h.uses_builtin_harness || ticket_non_harness;

        harnesses.push(HotHarness {
            exe: h.exe,
            name: h.name,
            kind: h.kind,
            src_path: h.src_path,
            package_dir: h.package_dir,
            env: env_map.into_iter().collect(),
            dylib_paths,
            tmp_dir,
            custom_harness,
        });
    }
    (harnesses, meta.has_doctests)
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}
