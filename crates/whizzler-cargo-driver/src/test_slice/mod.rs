//! Cold <30s isolated single-module test slicer (`test_slice`).
//!
//! When running targeted unit tests inside a heavy/monolithic crate (such as a large
//! desktop app with hundreds of files and heavy native/GUI dependencies), `test_slice`
//! extracts only the AST items reachable from the matched `#[test]` functions (crossing
//! heavy workspace crate re-exports as needed), materializes a tiny pure-Rust synthetic
//! workspace reusing the repo's exact `Cargo.lock`, `[patch.*]`, and `~/.whizzler/depot`,
//! compiles it in an isolated lock-free slot, and executes the test binary directly with
//! the original package's `cwd` and `CARGO_MANIFEST_DIR`.
//!
//! Any soundness guard violation or compile error fails closed transparently to normal
//! `whizzler test`.

pub mod emit;
pub mod locate;
pub mod slicer;
pub mod workspace;

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::seams::{Backend, Ctx, RunCode};
use crate::test_fast::TestInvocation;

/// Policy controlling single-module test slicing (`WHIZZLER_TEST_SLICE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlicePolicy {
    /// Disabled (`WHIZZLER_TEST_SLICE=0` / `off` / `false`).
    Off,
    /// Automatically slices targeted unit tests in heavy crates (`build.rs`, >=20 deps, or >=25 files).
    Auto,
    /// Force-enabled even on small crates (`WHIZZLER_TEST_SLICE=1` / `force` / `always`).
    Force,
}

impl SlicePolicy {
    pub fn from_env(env: &ConductorEnv) -> Self {
        match env
            .text("WHIZZLER_TEST_SLICE")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false" | "no") => Self::Off,
            Some("1" | "on" | "true" | "force" | "always") => Self::Force,
            _ => Self::Auto,
        }
    }
}

/// Outcome of attempting an isolated single-module test slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceOutcome {
    /// Slicing succeeded, compiled, and ran the tests; return this exit code.
    Handled(RunCode),
    /// Slicing declined or failed closed; continue with standard `whizzler test`.
    Declined,
}

/// Attempts to run targeted unit tests via workspace-aware AST slicing.
///
/// Called for `whizzler test` when `HotState` fast-patch did not already handle the run
/// (e.g. cold crate, locked/stale target dir, or new test added).
#[allow(clippy::too_many_arguments)]
pub fn try_sliced_test(
    ctx: &Ctx,
    test_inv: &TestInvocation,
    cargo: &Path,
    toolchain_lib_dir: &Path,
    env: &ConductorEnv,
    codegen: Option<Backend>,
    uncached: bool,
) -> SliceOutcome {
    let policy = SlicePolicy::from_env(env);
    if policy == SlicePolicy::Off || uncached {
        return SliceOutcome::Declined;
    }
    // Only slice targeted unit-test runs (not `--workspace`, integration tests, or unfiltered full suites).
    if test_inv.workspace || test_inv.has_non_lib_selector {
        return SliceOutcome::Declined;
    }
    if test_inv.no_run && policy != SlicePolicy::Force {
        return SliceOutcome::Declined;
    }
    let Some(filter_os) = &test_inv.test_filter else {
        return SliceOutcome::Declined;
    };
    let Some(filter) = filter_os.to_str().filter(|s| !s.is_empty()) else {
        return SliceOutcome::Declined;
    };
    let exact = test_inv.runner_args.iter().any(|a| a == "--exact");
    let explain = wz_runtime::conductor::env_registry::flag_is_on(env.get("WHIZZLER_TEST_SLICE_EXPLAIN"))
        || policy == SlicePolicy::Force;

    let manifest_path = test_inv.manifest_path.as_deref().map(PathBuf::from);
    let (ws, target_crate) = match workspace::WorkspaceInfo::discover(
        &ctx.cwd,
        manifest_path.as_deref(),
        test_inv.package.as_deref(),
    ) {
        Ok(found) => found,
        Err(why) => {
            if explain {
                ctx.voice.note(&format!("slice declined: {why}"));
            }
            return SliceOutcome::Declined;
        }
    };

    let Some(pkg) = ws.members.get(&target_crate) else {
        return SliceOutcome::Declined;
    };
    let Some(lib_root) = pkg.lib_root.as_deref() else {
        return SliceOutcome::Declined;
    };
    let layout = match locate::discover_crate_layout(lib_root) {
        Ok(l) => l,
        Err(why) => {
            if explain {
                ctx.voice.note(&format!("slice declined: {why}"));
            }
            return SliceOutcome::Declined;
        }
    };
    if policy == SlicePolicy::Auto && !ws.should_auto_slice(&target_crate, layout.src_file_count) {
        return SliceOutcome::Declined;
    }

    let matched = match locate::locate_matching_tests(&layout, filter, exact) {
        Ok(m) => m,
        Err(why) => {
            if explain {
                ctx.voice.note(&format!("slice declined: {why}"));
            }
            return SliceOutcome::Declined;
        }
    };
    if matched.is_empty() {
        return SliceOutcome::Declined;
    }

    let plan = match slicer::build_slice_plan(&ws, &target_crate, layout, matched) {
        Ok(p) => p,
        Err(why) => {
            if explain {
                ctx.voice.note(&format!("slice declined: {why}"));
            }
            return SliceOutcome::Declined;
        }
    };

    match emit::build_and_run_slice(
        ctx,
        &ws,
        &plan,
        cargo,
        toolchain_lib_dir,
        env,
        codegen,
        filter,
        &test_inv.runner_args,
        test_inv.quiet,
        test_inv.offline,
        test_inv.no_run,
    ) {
        Ok(code) => SliceOutcome::Handled(code),
        Err(why) => {
            if explain || !test_inv.quiet {
                ctx.voice.note(&format!("slice fallback to full test build: {why}"));
            }
            SliceOutcome::Declined
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::slicer::{build_slice_plan, render_crate_lib_rs, SliceDecline};

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wz-test-slice-{tag}-{}-{}",
            std::process::id(),
            crate::session::epoch_micros()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn slices_across_heavy_workspace_crate_and_drops_unused_heavy_deps() {
        let root = scratch("cross-ws");
        std::fs::create_dir_all(root.join("crates/host/src")).unwrap();
        std::fs::create_dir_all(root.join("crates/commands/src")).unwrap();
        std::fs::create_dir_all(root.join("crates/app/src/sub")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/*\"]\n").unwrap();
        std::fs::write(
            root.join("crates/host/Cargo.toml"),
            "[package]\nname = \"my-host\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [features]\ndefault = []\ntauri-host = [\"dep:tauri\"]\n\
             [dependencies]\ntauri = { version = \"2\", optional = true }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/host/src/lib.rs"),
            "pub mod scope { #[derive(Clone, Debug, PartialEq, Eq)] pub struct Nav { pub id: u32 } }\n",
        )
        .unwrap();
        // Heavy sibling workspace crate (has build.rs and heavy dep tauri).
        std::fs::write(
            root.join("crates/commands/Cargo.toml"),
            "[package]\nname = \"my-commands\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [dependencies]\nmy-host = { path = \"../host\", features = [\"tauri-host\"] }\ntauri = \"2\"\n",
        )
        .unwrap();
        std::fs::write(root.join("crates/commands/build.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            root.join("crates/commands/src/lib.rs"),
            "pub use my_host::scope;\npub mod shared;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/commands/src/shared.rs"),
            "#[cfg(feature = \"tauri-host\")]\nuse tauri::Manager as _;\n\
             pub fn publish(val: u32) -> u32 { helper(val) }\n\
             fn helper(v: u32) -> u32 { v + 1 }\n\
             pub fn heavy_ui(_m: tauri::App) {}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/app/Cargo.toml"),
            "[package]\nname = \"my-app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [dependencies]\nmy-commands = { path = \"../commands\" }\ntauri = \"2\"\n",
        )
        .unwrap();
        std::fs::write(root.join("crates/app/data.txt"), "hello-slice").unwrap();
        std::fs::write(
            root.join("crates/app/src/lib.rs"),
            "pub(crate) use my_commands::scope;\npub(crate) use my_commands::shared;\nmod sub;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/app/src/sub.rs"),
            "use crate::scope::Nav;\npub mod cache;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/app/src/sub/cache.rs"),
            "use tauri::Manager;\nuse crate::sub::Nav;\n\
             const DATA: &str = include_str!(\"../../data.txt\");\n\
             pub fn compute(n: &Nav) -> u32 { crate::shared::publish(n.id) }\n\
             pub fn unused_tauri_fn(_: Manager) {}\n\
             #[cfg(test)]\nmod tests {\n\
                 use super::*;\n\
                 #[test]\n\
                 fn works() { assert_eq!(compute(&Nav { id: 41 }), 42); assert_eq!(DATA, \"hello-slice\"); }\n\
             }\n",
        )
        .unwrap();

        let (ws, target) = workspace::WorkspaceInfo::discover(&root, None, Some("my-app")).unwrap();
        let layout = locate::discover_crate_layout(ws.members[&target].lib_root.as_deref().unwrap()).unwrap();
        let matched = locate::locate_matching_tests(&layout, "cache", false).unwrap();
        assert_eq!(matched.len(), 1);

        let plan = build_slice_plan(&ws, &target, layout, matched).unwrap();
        assert!(plan.crates.contains_key("my_app"));
        assert!(plan.crates.contains_key("my_commands"), "heavy sibling crate should be recursively sliced");
        assert!(!plan.crates["my_app"].external_deps.contains_key("tauri"));
        assert!(!plan.crates["my_commands"].external_deps.contains_key("tauri"));
        let host_dep = plan.crates["my_commands"].external_deps.get("my_host").expect("light host dep kept");
        assert!(host_dep.features.is_empty(), "heavy tauri-host feature stripped");

        let app_rs = render_crate_lib_rs(&plan.crates["my_app"]);
        assert!(app_rs.contains("fn compute"), "{app_rs}");
        assert!(!app_rs.contains("unused_tauri_fn"), "unreached tauri fn must be pruned:\n{app_rs}");
        assert!(!app_rs.contains("use tauri::Manager"), "unused tauri import must be pruned:\n{app_rs}");
        assert!(!app_rs.contains("../../data.txt"), "relative include_str! must be rewritten:\n{app_rs}");
        let cmd_rs = render_crate_lib_rs(&plan.crates["my_commands"]);
        assert!(cmd_rs.contains("pub fn publish") && cmd_rs.contains("fn helper"), "{cmd_rs}");
        assert!(!cmd_rs.contains("heavy_ui"), "unreached heavy fn in sibling crate must be pruned:\n{cmd_rs}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fails_closed_on_out_dir_and_extern_ffi() {
        let root = scratch("hazards");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"haz\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn gen_path() -> &'static str { env!(\"OUT_DIR\") }\n\
             #[cfg(test)]\nmod tests {\n    #[test]\n    fn reads_out_dir() { assert!(!super::gen_path().is_empty()); }\n}\n",
        )
        .unwrap();
        let (ws, target) = workspace::WorkspaceInfo::discover(&root, None, None).unwrap();
        let layout = locate::discover_crate_layout(ws.members[&target].lib_root.as_deref().unwrap()).unwrap();
        let matched = locate::locate_matching_tests(&layout, "reads_out_dir", false).unwrap();
        let err = build_slice_plan(&ws, &target, layout, matched).unwrap_err();
        assert!(matches!(err, SliceDecline::SoundnessHazard(_)), "expected SoundnessHazard, got {err:?}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
