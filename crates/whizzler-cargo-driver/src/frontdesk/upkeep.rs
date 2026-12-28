//! Detached post-build upkeep orchestration: cooldown-gated `__auto-trim` and
//! `__sweep-target` chores spawned off the critical path of `whizzler build` / `test`.

use std::path::Path;
use std::process::{Command, Stdio};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;
use whizzler_depot::{
    auto_trim_due, mark_auto_trim_ran, mark_sweep_ran, resolve_depot_cap, sweep_due, sweep_has_candidates,
    sweep_profile_dir, Depot, SweepPlan, AUTO_TRIM_COOLDOWN, SWEEP_COOLDOWN, SWEEP_GRACE,
};

use crate::chores::depot_cmd::TRIM_GRACE;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::Ctx;

/// Checks lightweight cooldown stamps (single `stat` per chore) and spawns detached
/// `__auto-trim` and/or `__sweep-target` helpers in the background with zero foreground wait.
pub(crate) fn maybe_spawn_post_build_upkeep(
    ctx: &Ctx,
    depot: Option<&Depot>,
    shelf: &Path,
    env: &ConductorEnv,
    cast_recorder_spawned: bool,
) {
    if cfg!(test) {
        return;
    }
    if let Some(depot) = depot {
        let cap = resolve_depot_cap(depot.root(), &ctx.home, env.get(names::STORE_MAX_SIZE));
        if cap.limit_bytes.is_some() && auto_trim_due(depot, AUTO_TRIM_COOLDOWN) {
            spawn_detached_self(
                ctx,
                crate::routing::MODE_AUTO_TRIM,
                &[depot.root().as_os_str(), ctx.home.as_os_str()],
                env.get(names::STORE_MAX_SIZE),
            );
        }
    }
    if !cast_recorder_spawned
        && default_on_flag_is_on(env.get(names::TARGET_SWEEP))
        && sweep_due(&ctx.home, shelf, SWEEP_COOLDOWN)
        && sweep_has_candidates(shelf)
    {
        spawn_detached_self(
            ctx,
            crate::routing::MODE_SWEEP_TARGET,
            &[shelf.as_os_str(), ctx.home.as_os_str()],
            None,
        );
    }
}

fn spawn_detached_self(
    ctx: &Ctx,
    mode: &str,
    args: &[&std::ffi::OsStr],
    cap_env: Option<&std::ffi::OsStr>,
) {
    let mut cmd = Command::new(&ctx.self_exe);
    cmd.arg(mode).args(args);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    for marker in [
        names::ROLE_LINK,
        names::REAL_LINKER,
        names::ROLE_WRAPPER,
        names::ROLE_RUSTDOC,
        names::ROLE_CC,
        names::SESSION,
    ] {
        cmd.env_remove(marker);
    }
    if let Some(val) = cap_env {
        cmd.env(names::STORE_MAX_SIZE, val);
    }
    let _ = crate::pool::launch::spawn_detached_best_effort(&mut cmd);
}

/// Entry point for detached `whizzler __auto-trim <depot_root> <home>`.
/// Always best-effort; failures exit 0 silently so background upkeep never breaks builds.
pub(crate) fn run_auto_trim_job(depot_root: &Path, home: &Path) {
    let depot = Depot::at(depot_root);
    let env_val = std::env::var_os(names::STORE_MAX_SIZE);
    let cap = resolve_depot_cap(depot_root, home, env_val.as_deref());
    let Some(limit_bytes) = cap.limit_bytes else {
        mark_auto_trim_ran(&depot);
        return;
    };
    let _ = depot.auto_trim_if_needed(limit_bytes, TRIM_GRACE);
}

/// Entry point for detached `whizzler __sweep-target <shelf> [<home>]`.
/// Skips silently if Cargo holds `.cargo-lock` or a hot-state update is pending.
pub(crate) fn run_sweep_target_job(home: &Path, shelf: &Path) {
    let plan = SweepPlan { grace: SWEEP_GRACE, dry_run: false };
    if let Ok(report) = sweep_profile_dir(shelf, &plan)
        && !report.skipped_busy
    {
        mark_sweep_ran(home, shelf);
    }
}
