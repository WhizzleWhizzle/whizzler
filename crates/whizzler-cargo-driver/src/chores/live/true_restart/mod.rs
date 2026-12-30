//! Phase 0 True Restart engine for `whizzler live`.
//!
//! Works on any unmodified Rust workspace:
//! - Builds successor binaries in the background while keeping the running app live.
//! - Preserves the running process untouched whenever a save fails to compile or fails readiness.
//! - Stages immutable per-revision executable copies (avoiding Linux `ETXTBSY` and macOS
//!   ARM64 signed-binary overwrite `SIGKILL`).
//! - Defaults to automatic cutover on valid builds, with opt-in `--ask-restart` tickets
//!   approved via `whizzler live --approve <TICKET>`.
//! - Supports zero-drop server cutover via `--listen <ADDR>` (`LISTEN_FDS` / `whizzler-live`)
//!   and `--proxy <ADDR>` (opt-in local TCP proxy for unmodified servers), plus fail-closed
//!   versioned checkpoints (`WZC1`).

pub(super) mod builder;
pub(super) mod handoff;
pub(super) mod patch;
pub(super) mod proxy;
pub(super) mod ticket;
mod trace;

use std::fs;
use std::io;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;

use crate::chores::live::ipc::LiveListener;
use crate::chores::live::watch::{self, ManagedChild};
use crate::chores::live::{TreeStamp, app_label, settle_build_writes, stamp_tree};
use crate::seams::{CargoRun, Ctx, RunCode};
use crate::surface::buildflags::strip_build_flags;
use crate::surface::parse::Matches;
use crate::toolfacts::cargo_layout::{
    LAYOUT_PROBE_SPAN, cargo_metadata, layout_from_metadata, member_homes,
};
use crate::voice::lines;

use builder::{BackgroundBuilder, BuildOutcome, BuildRequest, BuiltArtifact, resolve_target_exe};
use handoff::{Cutover, HandoffPeer, SpawnSpec, spawn_revision, wait_for_ready};
use patch::{LivePatchAttempt, PatchChannel, changed_paths, try_live_patch};
use proxy::{BackendTarget, DevProxy};
use ticket::{RestartTicket, finish_approval};

pub(crate) use ticket::approve;

const WATCH_POLL_MIN: Duration = Duration::from_millis(25);
const WATCH_POLL_PATCH_MIN: Duration = Duration::from_millis(5);
const WATCH_POLL_MAX: Duration = Duration::from_millis(150);
const READY_TIMEOUT: Duration = Duration::from_secs(15);
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

struct SessionScratch(PathBuf);

impl SessionScratch {
    fn create() -> io::Result<Self> {
        let name = format!("wz-tr-{}", crate::session::mint_token_hex());
        #[cfg(unix)]
        let path = Path::new("/tmp").join(&name);
        #[cfg(not(unix))]
        let path = std::env::temp_dir().join(&name);
        #[cfg(unix)]
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        #[cfg(not(unix))]
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}

impl Drop for SessionScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RunningApp {
    child: ManagedChild,
    revision: usize,
    staged_exe: PathBuf,
    handoff: Option<HandoffPeer>,
    proxy_target: Option<Arc<BackendTarget>>,
    patch_channel: Option<PatchChannel>,
}

impl RunningApp {
    fn retire(mut self, proxy_prev: Option<Arc<BackendTarget>>) {
        if let Some(prev) = proxy_prev {
            let _ = prev.wait_for_drain(DRAIN_TIMEOUT);
        }
        if let Some(peer) = &mut self.handoff {
            peer.request_drain(DRAIN_TIMEOUT);
        }
        watch::end_group(self.child);
        if let Some(dir) = self.staged_exe.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

struct PendingApproval {
    ticket: RestartTicket,
    artifact: BuiltArtifact,
    stamp: TreeStamp,
}

// During startup the applied stamp is the input of revision 1. A temporary
// file can appear and disappear within one debounce interval. Cancel that
// pending save only while the initial build can still supply this exact tree.
fn observe_scan(
    seen: &mut TreeStamp,
    now: TreeStamp,
    initial: Option<&TreeStamp>,
    dirty_since: &mut Option<Instant>,
) -> bool {
    if now == *seen {
        return false;
    }
    *dirty_since = (initial != Some(&now)).then(Instant::now);
    *seen = now;
    true
}

/// Entrypoint for ordinary `whizzler live` (True Restart + optional `--ask-restart`,
/// `--proxy`, `--listen`, and `--patch`).
pub(super) fn run(ctx: &Ctx, m: &Matches, debounce: Duration) -> RunCode {
    if let Some(code) = m.text("--approve") {
        return ticket::approve(ctx, code);
    }
    match run_inner(ctx, m, debounce) {
        Ok(code) => code,
        Err(err) => {
            ctx.voice.error(&format!("live session failed ({err})"), None);
            RunCode::FAILED
        }
    }
}

fn run_inner(ctx: &Ctx, m: &Matches, debounce: Duration) -> io::Result<RunCode> {
    let Some(meta) = cargo_metadata(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN) else {
        return Ok(ctx.voice.failure(&lines::live_no_project()));
    };
    let Some(layout) = layout_from_metadata(&meta) else {
        return Ok(ctx.voice.failure(&lines::live_no_project()));
    };

    let ask_restart = m.has("--ask-restart");
    let patch_mode = m.has("--patch")
        && crate::frontdesk::plan::profile_of("build", &m.forwarded) == "dev";
    if m.has("--patch") && !patch_mode {
        ctx.voice.note("--patch requires a dev build, using True Restart");
    }
    let label = app_label(&meta, &m.forwarded);
    let watched_dirs = member_homes(&meta);
    let watched_files = vec![
        layout.tree_top.join("Cargo.toml"),
        layout.tree_top.join("Cargo.lock"),
    ];

    let proxy = match m.text("--proxy") {
        Some(addr) => {
            let p = DevProxy::start(addr).map_err(|e| {
                io::Error::other(format!("failed to bind --proxy {addr}: {e}"))
            })?;
            ctx.voice
                .status("Proxy", &format!("listening on {}", p.public_addr()));
            Some(p)
        }
        None => None,
    };

    let mut inherited_listeners: Vec<TcpListener> = Vec::new();
    for addr_os in m.values("--listen") {
        let addr = addr_os.to_string_lossy();
        let l = TcpListener::bind(addr.as_ref()).map_err(|e| {
            io::Error::other(format!("failed to bind --listen {addr}: {e}"))
        })?;
        let bound = l.local_addr()?;
        ctx.voice
            .status("Listening", &format!("{bound} (passed via LISTEN_FDS)"));
        inherited_listeners.push(l);
    }

    let scratch = SessionScratch::create()?;
    let staging_root = scratch.0.join("stage");
    fs::create_dir_all(&staging_root)?;
    let session_id = crate::session::mint_token_hex();

    // Prewarm the daemon pool before the initial build.
    let (kept, flags) = strip_build_flags(&m.forwarded).unwrap_or_default();
    let claimed_root = (!flags.uncached)
        .then(|| {
            whizzler_depot::claim_root(&ctx.cwd)
                .ok()
                .map(whizzler_depot::ClaimedRoot::into_real)
        })
        .flatten();
    let prewarm_run = CargoRun {
        subcommand: "build".into(),
        args: kept,
        flags,
    };
    crate::pool::prewarm(ctx, &prewarm_run, claimed_root.as_deref());

    let mut build_env: Vec<(String, String)> = Vec::new();
    if patch_mode {
        // Opt in to dev-only frameless stubs and writable dispatch tables.
        build_env.push(("WHIZZLER_LIVE_DISPATCH".into(), "1".into()));
    }

    let predicted = resolve_target_exe(&meta, &ctx.cwd, &m.forwarded);
    let mut builder = BackgroundBuilder::spawn(
        ctx.self_exe.clone(),
        ctx.toolchain_arg.clone(),
        ctx.cwd.clone(),
        m.forwarded.clone(),
        staging_root.clone(),
        predicted,
        build_env,
    )?;

    let stop = watch::install_interrupt_flag();
    ctx.voice.status_pair(lines::status_watching(&layout.tree_top));

    let mut seen = stamp_tree(&watched_dirs, &watched_files);
    let mut applied_stamp = seen.clone();
    let mut revision: usize = 1;
    let mut running: Option<RunningApp> = None;
    let mut pending_approval: Option<PendingApproval> = None;
    let mut dirty_since: Option<Instant> = None;
    let mut changed_scan = Duration::ZERO;

    // Kick off initial revision 1 immediately.
    ctx.voice
        .status("Building", &format!("{label} (revision {revision})"));
    builder.submit(BuildRequest {
        revision,
        stamp: seen.clone(),
        queued_at: Instant::now(),
    });

    loop {
        if watch::ctrl_c_seen(stop) {
            break;
        }

        // Check if the running app exited on its own, and accept pending live-patch agent handshake.
        if let Some(app) = &mut running {
            if let Some(ch) = app.patch_channel.as_mut() {
                ch.poll_accept();
            }
            if let Ok(Some(status)) = app.child.try_wait() {
                ctx.voice.note(&format!(
                    "{label} (revision {}) exited ({status}); still watching for edits",
                    app.revision
                ));
                let old = running.take().unwrap();
                if let Some(dir) = old.staged_exe.parent() {
                    let _ = fs::remove_dir_all(dir);
                }
            }
        }

        // Poll completed background builds.
        if let Some(outcome) = builder.poll() {
            let now_tree = stamp_tree(&watched_dirs, &watched_files);
            settle_build_writes(&mut seen, &now_tree);
            settle_build_writes(&mut applied_stamp, &now_tree);
            let outcome_stamp = outcome.stamp.clone();
            let switched = handle_build_outcome(
                ctx,
                &label,
                &session_id,
                &scratch.0,
                &m.after_dashes,
                ask_restart,
                patch_mode,
                proxy.as_ref(),
                &inherited_listeners,
                &seen,
                outcome,
                &mut running,
                &mut pending_approval,
            );
            if switched {
                applied_stamp = outcome_stamp;
            }
            crate::pool::prewarm(ctx, &prewarm_run, claimed_root.as_deref());
        }

        // Poll pending approval ticket when `--ask-restart` is active.
        if let Some(pending) = &pending_approval {
            if pending.ticket.expired() {
                trace::event(pending.ticket.revision, "approval_expired");
                ctx.voice.warn(
                    &format!("restart ticket for revision {} expired", pending.ticket.revision),
                    Some("save again to stage a new revision"),
                );
                discard_pending(&mut pending_approval);
            } else if let Ok(Some(client)) = pending.ticket.poll_approved() {
                let staged = pending_approval.take().unwrap();
                let ok = if staged.stamp != seen {
                    trace::event(staged.ticket.revision, "superseded");
                    ctx.voice.warn(
                        "staged revision was superseded by newer edits; declining approval",
                        None,
                    );
                    cleanup_staged(&staged.artifact.staged_exe);
                    false
                } else {
                    let switched = perform_cutover(
                        ctx,
                        &label,
                        &scratch.0,
                        &m.after_dashes,
                        staged.ticket.revision,
                        staged.artifact,
                        patch_mode,
                        proxy.as_ref(),
                        &inherited_listeners,
                        &mut running,
                    );
                    if switched {
                        applied_stamp = staged.stamp;
                    }
                    switched
                };
                finish_approval(client, ok);
            }
        }

        // Scan workspace for file edits.
        let scan_start = Instant::now();
        let now = stamp_tree(&watched_dirs, &watched_files);
        let scan_elapsed = scan_start.elapsed();
        let poll_min = if patch_mode { WATCH_POLL_PATCH_MIN } else { WATCH_POLL_MIN };
        let pause = (scan_elapsed * 6).clamp(poll_min, WATCH_POLL_MAX);
        let initial = (patch_mode && revision == 1 && (builder.is_busy() || running.is_some()))
            .then_some(&applied_stamp);
        if observe_scan(&mut seen, now, initial, &mut dirty_since) {
            // Retain only the scan for the edit that survives debounce.
            changed_scan = scan_elapsed;
            // A newer save invalidates any stale waiting approval ticket.
            if let Some(pending) = &pending_approval {
                trace::event(pending.ticket.revision, "superseded");
                discard_pending(&mut pending_approval);
            }
        }

        if let Some(since) = dirty_since
            && since.elapsed() >= debounce
            && (builder.is_busy() || !running.as_ref().and_then(|app| app.patch_channel.as_ref())
                .is_some_and(|ch| ch.awaiting_agent(&applied_stamp, &seen)))
        {
            dirty_since = None;
            revision += 1;
            let waited = since.elapsed();
            trace::span(revision, "scan", changed_scan);
            trace::span(revision, "debounce", waited);

            // The daemon tries a direct edit before widening to stable outer boundaries.
            // A refusal at either end falls through to True Restart.
            let routing = trace::timer(revision, "routing");
            let mut patched_in_place = false;
            if patch_mode
                && !builder.is_busy()
                && let Some(app) = running.as_mut()
                && let Some(ch) = app.patch_channel.as_mut()
            {
                let edited = changed_paths(&applied_stamp, &seen);
                drop(routing);
                match try_live_patch(ctx, &scratch.0, revision, &edited, ch) {
                    LivePatchAttempt::Patched {
                        pid,
                        generation,
                        patched_count,
                        widened_inner,
                        elapsed,
                        ..
                    } => {
                        ctx.voice.status(
                            "Patched",
                            &format!(
                                "{label} ({patched_count} boundaries, {widened_inner} widened, \
                                 gen {generation}, PID {pid} kept, {} ms)",
                                elapsed.as_millis()
                            ),
                        );
                        applied_stamp = seen.clone();
                        patched_in_place = true;
                    }
                    LivePatchAttempt::Escalate(reason) => {
                        trace::event(revision, "escalated");
                        ctx.voice.note(&format!(
                            "Escalating to True Restart: {}",
                            restart_reason(&reason)
                        ));
                    }
                }
            } else {
                drop(routing);
            }

            if !patched_in_place {
                let mut progress = format!("{label} revision {revision} in background");
                // The process may have exited while the synchronous patch attempt ran.
                if let Some(app) = &mut running
                    && matches!(app.child.try_wait(), Ok(None))
                {
                    progress.push_str(&format!(" — PID {} still running", app.child.id()));
                }
                ctx.voice.status(if running.is_some() { "Rebuilding" } else { "Building" }, &progress);
                builder.submit(BuildRequest {
                    revision,
                    stamp: seen.clone(),
                    queued_at: Instant::now(),
                });
            }
        }

        std::thread::sleep(if builder.is_busy() || dirty_since.is_some() {
            poll_min
        } else {
            pause
        });
    }

    discard_pending(&mut pending_approval);
    if let Some(app) = running.take() {
        app.retire(None);
    }
    Ok(RunCode::OK)
}

#[allow(clippy::too_many_arguments)]
fn handle_build_outcome(
    ctx: &Ctx,
    label: &str,
    session_id: &str,
    scratch_root: &Path,
    app_args: &[std::ffi::OsString],
    ask_restart: bool,
    patch_mode: bool,
    proxy: Option<&DevProxy>,
    inherited_listeners: &[TcpListener],
    latest_stamp: &TreeStamp,
    outcome: BuildOutcome,
    running: &mut Option<RunningApp>,
    pending_approval: &mut Option<PendingApproval>,
) -> bool {
    let ms = outcome.elapsed.as_millis();
    let artifact = match outcome.result {
        Ok(Some(artifact)) => artifact,
        Ok(None) => return false,
        Err(why) => {
            trace::event(outcome.revision, "build_failed");
            if running.is_some() {
                ctx.voice.warn(
                    &format!("revision {} build failed ({why}); keeping active {label} running", outcome.revision),
                    None,
                );
            } else {
                ctx.voice.say_warn(&lines::live_build_failed());
            }
            return false;
        }
    };

    // Discard builds superseded by a newer edit while compiling.
    if &outcome.stamp != latest_stamp {
        trace::event(outcome.revision, "superseded");
        cleanup_staged(&artifact.staged_exe);
        return false;
    }

    // First launch always starts immediately; subsequent saves respect `--ask-restart`.
    if running.is_some() && ask_restart {
        discard_pending(pending_approval);
        match RestartTicket::issue(session_id, outcome.revision, label, &ctx.voice) {
            Ok(ticket) => {
                *pending_approval = Some(PendingApproval {
                    ticket,
                    artifact,
                    stamp: outcome.stamp,
                });
            }
            Err(err) => {
                trace::event(outcome.revision, "approval_failed");
                ctx.voice.warn(
                    &format!("failed to create restart approval ticket ({err})"),
                    None,
                );
                cleanup_staged(&artifact.staged_exe);
            }
        }
        return false;
    }

    ctx.voice.status(
        if running.is_some() { "Built" } else { "Starting" },
        &format!("{label} revision {} ({ms} ms)", outcome.revision),
    );
    perform_cutover(
        ctx,
        label,
        scratch_root,
        app_args,
        outcome.revision,
        artifact,
        patch_mode,
        proxy,
        inherited_listeners,
        running,
    )
}

#[allow(clippy::too_many_arguments)]
fn perform_cutover(
    ctx: &Ctx,
    label: &str,
    scratch_root: &Path,
    app_args: &[std::ffi::OsString],
    revision: usize,
    artifact: BuiltArtifact,
    patch_mode: bool,
    proxy: Option<&DevProxy>,
    inherited_listeners: &[TcpListener],
    running: &mut Option<RunningApp>,
) -> bool {
    let prepare = trace::timer(revision, "prepare");
    let BuiltArtifact { prepared, staged_exe } = artifact;
    let ckpt_target = scratch_root.join(format!("ckpt-rev-{revision}.wzc1"));
    let _ = fs::remove_file(&ckpt_target);

    // Step 1: If the active app supports cooperative handoff, request a versioned checkpoint.
    let checkpoint_file = if let Some(active) = running.as_mut()
        && let Some(peer) = active.handoff.as_mut()
    {
        match peer.request_checkpoint(&ckpt_target) {
            Ok(path) => path,
            Err(why) => {
                trace::event(revision, "checkpoint_failed");
                ctx.voice.warn(
                    &format!("checkpoint failed ({why}); keeping {label} revision {} active", active.revision),
                    None,
                );
                cleanup_staged(&staged_exe);
                return false;
            }
        }
    } else {
        None
    };

    // Step 2: Prepare per-revision handoff control socket, optional live-patch socket, and proxy port.
    let sock_path = scratch_root.join(format!("handoff-rev-{revision}.sock"));
    let _ = fs::remove_file(&sock_path);
    let handoff_listener = match LiveListener::bind(&sock_path).and_then(|listener| {
        listener.set_nonblocking(true)?;
        Ok(listener)
    }) {
        Ok(listener) => listener,
        Err(err) => {
            trace::event(revision, "handoff_failed");
            ctx.voice.warn(&format!("handoff socket error ({err})"), None);
            cleanup_staged(&staged_exe);
            return false;
        }
    };

    let mut extra_env: Vec<(String, String)> = Vec::new();
    let mut patch_channel = if patch_mode {
        let patch_sock = scratch_root.join(format!("patch-rev-{revision}.sock"));
        match PatchChannel::bind(patch_sock, prepared) {
            Ok(ch) => {
                extra_env.push((
                    "WHIZZLER_PATCH_SOCK".into(),
                    ch.sock_path().to_string_lossy().into_owned(),
                ));
                Some(ch)
            }
            Err(err) => {
                trace::event(revision, "patch_socket_failed");
                ctx.voice.warn(
                    &format!("live-patch socket error ({err}); falling back to True Restart only"),
                    None,
                );
                None
            }
        }
    } else {
        None
    };

    let backend_addr: Option<SocketAddr> = if proxy.is_some() {
        match DevProxy::reserve_ephemeral_addr() {
            Ok(addr) => Some(addr),
            Err(err) => {
                trace::event(revision, "backend_failed");
                ctx.voice
                    .warn(&format!("failed to reserve backend port ({err})"), None);
                cleanup_staged(&staged_exe);
                return false;
            }
        }
    } else {
        None
    };

    // Step 3: Spawn successor directly from its immutable staged copy.
    let spec = SpawnSpec {
        cwd: &ctx.cwd,
        exe: &staged_exe,
        app_args,
        generation: revision as u64,
        handoff_sock: &sock_path,
        checkpoint_path: checkpoint_file.as_deref(),
        proxy_backend: backend_addr,
        inherited_listeners,
        extra_env: &extra_env,
    };
    let on_failure = if running.is_some() {
        format!("keeping active {label} running")
    } else {
        "no active app, still watching for edits".to_string()
    };
    drop(prepare);
    let spawn_start = Instant::now();
    let mut next_child = match spawn_revision(&spec) {
        Ok(child) => child,
        Err(err) => {
            trace::span(revision, "spawn_failed", spawn_start.elapsed());
            ctx.voice.warn(
                &format!("failed to start {label} revision {revision} ({err}); {on_failure}"),
                None,
            );
            cleanup_staged(&staged_exe);
            return false;
        }
    };

    // Step 4: Classify startup before routing traffic or retiring the active app.
    let ready_start = Instant::now();
    let ready = wait_for_ready(
        handoff_listener,
        &mut next_child,
        backend_addr,
        checkpoint_file.is_some(),
        READY_TIMEOUT,
        |pid| {
            if let Some(ch) = patch_channel.as_mut() {
                ch.initialize(pid, &staged_exe);
            }
        },
    );
    let allow_one_shot = running.is_none() && inherited_listeners.is_empty();
    let cutover = ready.into_cutover(&mut next_child, spec.generation, allow_one_shot);
    // Keep stderr I/O out of the gap between the final liveness check and switch.
    let switch_start = Instant::now();
    let report_startup = || {
        trace::span(revision, "spawn", ready_start.duration_since(spawn_start));
        trace::span(revision, "readiness", switch_start.duration_since(ready_start));
    };
    let (next_peer, readiness) = match cutover {
        Ok(Cutover::Running(peer, message)) => (peer, message),
        Ok(Cutover::Completed) => {
            report_startup();
            trace::event(revision, "completed");
            cleanup_staged(&staged_exe);
            ctx.voice.note(&format!(
                "{label} (revision {revision}) completed successfully, still watching for edits"
            ));
            return true;
        }
        Err(why) => {
            watch::end_group(next_child);
            cleanup_staged(&staged_exe);
            let _ = fs::remove_file(&ckpt_target);
            report_startup();
            trace::event(revision, "readiness_failed");
            ctx.voice.warn(
                &format!("revision {revision} rejected cutover ({why}); {on_failure}"),
                None,
            );
            return false;
        }
    };

    // Step 5: Atomically switch proxy upstream (if enabled) and gracefully retire old revision.
    let (next_proxy_target, prev_proxy_target) = match (proxy, backend_addr) {
        (Some(p), Some(addr)) => {
            let target = BackendTarget::new(addr, revision as u64);
            let prev = p.switch_upstream(target.clone());
            (Some(target), prev)
        }
        _ => (None, None),
    };

    let old = running.replace(RunningApp {
        child: next_child,
        revision,
        staged_exe,
        handoff: next_peer,
        proxy_target: next_proxy_target,
        patch_channel,
    });
    let switched = switch_start.elapsed();
    report_startup();
    trace::span(revision, "switch", switched);
    let _ = fs::remove_file(&ckpt_target);

    if let Some(old_app) = old {
        ctx.voice.status(
            "Switched",
            &format!(
                "{label} to revision {revision} (draining revision {}) — {readiness}",
                old_app.revision
            ),
        );
        // Drain and retire the old process cleanly.
        let _retirement = trace::timer(revision, "retirement");
        let prev = prev_proxy_target.or(old_app.proxy_target.clone());
        old_app.retire(prev);
    } else {
        ctx.voice.status(
            "Running",
            &format!("{label} (revision {revision}) — {readiness}"),
        );
    }
    true
}

// The pool returns a kind followed by the daemon's Debug representation.
// Only simplify known messages for display. Keep unfamiliar details intact.
fn restart_reason(reason: &str) -> &str {
    match reason {
        "NoDirtyFunctions: NoDirtyFunctions" => "no changed function could be patched in place",
        "BaseBinaryMissing: BaseBinaryMissing" => "the original executable is missing",
        _ => {
            let Some(detail) = reason
                .strip_prefix("EmitFailed: EmitFailed(\"")
                .and_then(|s| s.strip_suffix("\")"))
                .filter(|s| !s.is_empty())
            else {
                return reason;
            };
            detail.strip_prefix("live-patch ineligible: widening: ")
                .or_else(|| detail.strip_prefix("live-patch ineligible: "))
                .unwrap_or(detail)
        }
    }
}

fn cleanup_staged(exe: &Path) {
    if let Some(dir) = exe.parent() {
        let _ = fs::remove_dir_all(dir);
    }
}

fn discard_pending(pending: &mut Option<PendingApproval>) {
    if let Some(p) = pending.take() {
        cleanup_staged(&p.artifact.staged_exe);
    }
}

#[cfg(test)]
mod startup_tests {
    use super::*;

    #[test]
    fn restart_explains_the_edit_without_repeating_the_daemon_error() {
        assert_eq!(
            restart_reason(r#"EmitFailed: EmitFailed("live-patch ineligible: widening: raw pointer in handler")"#),
            "raw pointer in handler"
        );
        assert_eq!(
            restart_reason(r#"EmitFailed: EmitFailed("live-patch ineligible: more than 8 outer boundaries")"#),
            "more than 8 outer boundaries"
        );
        assert_eq!(
            restart_reason("NoDirtyFunctions: NoDirtyFunctions"),
            "no changed function could be patched in place"
        );
        for other in ["non-patchable file", "EmitFailed: EmitFailed(\"truncated", "unknown: why"] {
            assert_eq!(restart_reason(other), other);
        }
    }

    #[test]
    fn transient_file_during_initial_build_does_not_request_revision_two() {
        let initial = TreeStamp::from([(PathBuf::from("src/main.rs"), (None, 100))]);
        let mut seen = initial.clone();
        let mut transient = initial.clone();
        transient.insert("build.temp".into(), (None, 3));
        let mut dirty = None;
        assert!(observe_scan(&mut seen, transient.clone(), Some(&initial), &mut dirty));
        assert!(dirty.is_some());
        assert!(!observe_scan(&mut seen, transient.clone(), Some(&initial), &mut dirty));
        assert!(observe_scan(&mut seen, initial.clone(), Some(&initial), &mut dirty));
        assert!(dirty.is_none());

        // A real edit made while the temporary file existed still needs a build.
        observe_scan(&mut seen, transient.clone(), Some(&initial), &mut dirty);
        let edited = TreeStamp::from([(PathBuf::from("src/main.rs"), (None, 101))]);
        observe_scan(&mut seen, edited, Some(&initial), &mut dirty);
        assert!(dirty.is_some());

        // If the initial build was discarded while transient, we have no app.
        observe_scan(&mut seen, transient, None, &mut dirty);
        observe_scan(&mut seen, initial, None, &mut dirty);
        assert!(dirty.is_some());
    }
}
