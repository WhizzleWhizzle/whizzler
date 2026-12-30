//! Detached post-build upkeep orchestration: cooldown-gated `__auto-trim` and
//! `__sweep-target` chores spawned off the critical path of `whizzler build` / `test`.

use std::ffi::OsString;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::SystemTime;

use wz_runtime::conductor::env_registry::{default_on_flag_is_on, flag_is_on};
use whizzler_depot::{
    auto_trim_due, mark_auto_trim_ran, mark_sweep_ran, resolve_depot_cap, sweep_due, sweep_has_candidates,
    sweep_profile_dir, CastPlan, Depot, Lister, SweepPlan, AUTO_TRIM_COOLDOWN, SWEEP_COOLDOWN, SWEEP_GRACE,
};

use crate::chores::depot_cmd::TRIM_GRACE;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::{BuildPlan, Ctx};
use crate::voice::Voice;

/// Runs post-build cast recording and hot-edit indexing; returns `true` when a detached
/// background cast recorder was spawned (so post-build target sweeping skips this build).
pub(super) fn finish_post_build_cast(
    ctx: &Ctx,
    plan: &BuildPlan,
    depot: &Depot,
    found: &CastPlan,
    user_words: &[OsString],
    hot_cue_post: Option<crate::hotedit::HotCue>,
    voice: &Voice,
) -> bool {
    if found.is_check() {
        let _ = depot.seal_check_noop(found);
        return false;
    }
    if found.is_dirty_seed() {
        return false;
    }
    let synchronous = flag_is_on(plan.env.get(names::REPLAY_SYNC));
    let hot_sync = cfg!(test)
        || flag_is_on(plan.env.get(names::HOTEDIT_SYNC))
        || flag_is_on(std::env::var_os(names::HOTEDIT_SYNC).as_deref());
    let lister = Lister {
        program: plan.cargo.clone(),
        args: found.lister_words(user_words),
        base_env: if synchronous { Vec::new() } else { plan.env.pairs() },
        env: vec![
            (OsString::from(names::SESSION), None),
            (OsString::from(crate::rustcwrap::LISTING_ONLY), Some(OsString::from("1"))),
        ],
        cwd: ctx.cwd.clone(),
    };
    if synchronous {
        let hot_pending = hot_cue_post
            .and_then(|cue| crate::hotedit::prepare_note_build(plan, &cue).map(|prepared| (cue, prepared)));
        if found.is_suppressed() {
            if let Some((cue, prepared)) = hot_pending
                && let Some(listing) = crate::hotedit::list_gears(ctx, plan)
            {
                crate::hotedit::note_build_with_listing(ctx, plan, &cue, prepared, &listing, None);
            }
            let _ = depot.record_cast(found, &[]);
        } else if let Some(listing) = super::capture_cast_listing(found, &lister, &plan.env, voice, super::LISTING_WAIT) {
            if let Some((cue, prepared)) = hot_pending {
                let env_names = whizzler_depot::build_env_names(&plan.shelf).ok();
                crate::hotedit::note_build_with_listing(ctx, plan, &cue, prepared, &listing, env_names.as_ref());
                let _ = depot.record_cast_with_env_names(found, &listing, env_names.as_ref());
            } else {
                let _ = depot.record_cast(found, &listing);
            }
        }
        return false;
    }
    if hot_sync {
        let mut hot_listing = None;
        let mut hot_env_names = None;
        let hot_pending = hot_cue_post
            .and_then(|cue| crate::hotedit::prepare_note_build(plan, &cue).map(|prepared| (cue, prepared)));
        if let Some((cue, prepared)) = hot_pending
            && let Some(listing) = crate::hotedit::list_gears(ctx, plan)
        {
            let env_names = whizzler_depot::build_env_names(&plan.shelf).ok();
            crate::hotedit::note_build_with_listing(ctx, plan, &cue, prepared, &listing, env_names.as_ref());
            hot_listing = Some(listing);
            hot_env_names = env_names;
        }
        let spawned = depot.spawn_cast_recorder(found, &lister, SystemTime::now()).is_ok();
        if !spawned {
            if found.is_suppressed() {
                let _ = depot.record_cast(found, &[]);
            } else if let Some(listing) = hot_listing {
                let _ = depot.record_cast_with_env_names(found, &listing, hot_env_names.as_ref());
            } else if let Some(listing) =
                super::capture_cast_listing(found, &lister, &plan.env, voice, super::LISTING_WAIT)
            {
                let _ = depot.record_cast(found, &listing);
            }
        }
        return spawned;
    }
    if let Some(cue) = hot_cue_post {
        crate::hotedit::note_build_async(ctx, plan, &cue);
    }
    let spawned = depot.spawn_cast_recorder(found, &lister, SystemTime::now()).is_ok();
    if !spawned {
        let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
        crate::hotedit::wait_for_pending_hot_state_for(
            &delta_dir,
            crate::hotedit::state::is_test_subcommand(&plan.subcommand),
        );
        if found.is_suppressed() {
            let _ = depot.record_cast(found, &[]);
        } else if let Some(listing) =
            super::capture_cast_listing(found, &lister, &plan.env, voice, super::LISTING_WAIT)
        {
            let _ = depot.record_cast(found, &listing);
        }
    }
    spawned
}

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
    let _ = crate::frontdesk::slot_lock::gc_idle_slots(home, crate::frontdesk::slot_lock::SLOT_GC_MAX_AGE);
    let plan = SweepPlan { grace: SWEEP_GRACE, dry_run: false };
    if let Ok(report) = sweep_profile_dir(shelf, &plan)
        && !report.skipped_busy
    {
        mark_sweep_ran(home, shelf);
    }
}
