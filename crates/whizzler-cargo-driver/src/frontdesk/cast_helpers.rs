//! Front-end whole-tree cast listing helpers and timeline phase spans.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use whizzler_depot::{Depot, Lister};
use wz_runtime::conductor::env_registry::flag_is_on;
use wz_runtime::hash::{Blake3Hasher, hex as blake3_hex};
use wz_runtime::pgo::{WzPgoMode, WzPgoProfile};

use crate::chores::pgo_cmd::canonical_workspace_key;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::config_layers::{ConfigLayers, build_flag_words};
use crate::seams::{BuildPlan, ClockLog, ClockRow};

/// Default `GIT_OPTIONAL_LOCKS=0` when the user did not set it, so read-only Git probes
/// inside build scripts or proc-macros (such as `git-version`) do not rewrite `.git/index`
/// mid-build and make the post-build listing look stale.
pub(crate) fn ensure_git_optional_locks(env: &mut ConductorEnv) {
    const GIT_OPTIONAL_LOCKS: &str = "GIT_OPTIONAL_LOCKS";
    if env.get(GIT_OPTIONAL_LOCKS).is_none() {
        env.set(GIT_OPTIONAL_LOCKS, "0");
    }
}

/// Both recording paths require the environment names from a successful foreground
/// seal, even when the set is empty. If spawning fails, keep the same seal and bytes.
pub(super) fn record_captured(
    depot: &Depot,
    plan: &whizzler_depot::CastPlan,
    lister: &Lister,
    listing: &super::json_tee::Listing,
    synchronous: bool,
    env_names: &std::collections::BTreeSet<String>,
) -> bool {
    if !synchronous
        && depot.spawn_cast_recorder_with_listing(plan, lister, listing.finished, Some(&listing.path)).is_ok()
    {
        return true;
    }
    let _ = depot.record_cast_with_env_names(plan, &listing.bytes, Some(env_names));
    false
}

/// Spawns detached (or synchronous when `synchronous` is true) dirty-overlay whole-tree
/// cast recording from a captured foreground listing.
pub(super) fn record_dirty_captured(
    depot: &Depot,
    plan: &whizzler_depot::CastPlan,
    lister: &Lister,
    listing: &super::json_tee::Listing,
    synchronous: bool,
) -> bool {
    if !synchronous
        && depot
            .spawn_dirty_cast_recorder(plan, lister, listing.started, listing.finished, &listing.path)
            .is_ok()
    {
        return true;
    }
    let _ = depot.record_dirty_cast_sync(plan, &listing.bytes, listing.started, listing.finished);
    false
}

/// Formats a failed listing command exit with the prioritised stderr excerpt.
fn format_lister_exit(status: std::process::ExitStatus, stderr: &[u8]) -> String {
    match whizzler_depot::listing_stderr_excerpt(stderr) {
        Some(detail) => format!("cargo exited with {status} ({detail})"),
        None => format!("cargo exited with {status}"),
    }
}

fn run_lister_cmd(lister: &Lister, env: &ConductorEnv, wait: Duration) -> std::io::Result<std::process::Output> {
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
    crate::toolfacts::run::run_bounded(&mut cmd, wait)
}

/// Runs the listing command for a synchronous whole-tree cast recording, including
/// the single `.git/index` fallback retry when a mid-build Git probe invalidated
/// Cargo's freshness check on an otherwise clean HEAD tree.
pub(crate) fn capture_cast_listing(
    plan: &whizzler_depot::CastPlan,
    lister: &Lister,
    env: &ConductorEnv,
    voice: &crate::voice::Voice,
    wait: Duration,
) -> Option<Vec<u8>> {
    let tracing = flag_is_on(env.get(names::REPLAY_TRACE));
    match run_lister_cmd(lister, env, wait) {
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
                        match run_lister_cmd(&retry_lister, env, wait) {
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
pub(crate) fn clock_build(start_us: u64, exit: i32) {
    if let Some(log) = ClockLog::read_from_env() {
        log.append(&ClockRow::Build { start_us, end_us: crate::session::epoch_micros(), exit });
    }
}

/// Emits a front-end span (`plan`, `cargo-layout`, `cast-plan`, `cast-restore`, `hotedit`)
/// into `WHIZZLER_TIMINGS_LOG` when active.
pub(crate) fn clock_frontend_phase(phase: &'static str, start_us: u64) {
    if let Some(log) = ClockLog::read_from_env() {
        log.append(&ClockRow::Phase {
            krate: "whizzler-frontend",
            phase,
            start_us,
            end_us: crate::session::epoch_micros(),
        });
    }
}

/// Extracts `(-C profile-generate, -C profile-use=<path>)` from aggregated rustc flag words.
pub(crate) fn extract_rustc_pgo_flags(words: &[String]) -> (bool, Option<String>) {
    let mut profile_gen = false;
    let mut profile_use: Option<String> = None;
    let mut i = 0usize;
    while i < words.len() {
        let w = words[i].as_str();
        let cg_val: Option<&str> = if w == "-C" || w == "--codegen" {
            i += 1;
            words.get(i).map(String::as_str)
        } else if let Some(rest) = w.strip_prefix("-C") {
            (!rest.is_empty()).then_some(rest)
        } else {
            w.strip_prefix("--codegen=")
        };
        if let Some(val) = cg_val {
            let (raw_k, raw_v) = match val.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (val, None),
            };
            let key = raw_k.replace('_', "-");
            if key == "profile-generate" {
                profile_gen = true;
            } else if key == "profile-use"
                && let Some(path) = raw_v.filter(|p| !p.trim().is_empty())
            {
                profile_use = Some(path.to_owned());
            }
        }
        i += 1;
    }
    (profile_gen, profile_use)
}

fn hash_profile_file_blake3(raw: &OsStr, bases: &[PathBuf]) -> Option<String> {
    let candidate = Path::new(raw);
    let resolved = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        bases
            .iter()
            .map(|b| b.join(candidate))
            .find(|p| p.is_file())
            .or_else(|| bases.last().map(|b| b.join(candidate)))
            .unwrap_or_else(|| candidate.to_path_buf())
    };
    let bytes = std::fs::read(&resolved).ok()?;
    if let Ok(prof) = WzPgoProfile::decode_multi(&bytes) {
        return Some(prof.blake3_hex());
    }
    let mut hasher = Blake3Hasher::new();
    hasher.update(&bytes);
    Some(blake3_hex(&hasher.finalize()))
}

/// Resolves active PGO state for whole-tree Cast planning/recording (`TS-1602`).
///
/// - Returns `false` when Cast MUST be bypassed (`WHIZZLER_PGO=record`, `-C profile-generate`,
///   or explicit `WHIZZLER_PGO=use` / `-C profile-use=<path>` whose profile cannot be read).
/// - Returns `true` otherwise and appends deterministic `("__wz_pgo_resolved_sha:<target>", sha)`
///   entries into `flag_files` whenever any PGO mode or explicit profile is active so storing,
///   updating, or overwriting a `.wzpgo` profile immediately invalidates stale Cast keys.
pub(crate) fn apply_cast_pgo_state(
    plan: &BuildPlan,
    depot: &Depot,
    tree_top: Option<&Path>,
    cwd: &Path,
    layers: &ConfigLayers,
    flag_files: &mut Option<Vec<(String, String)>>,
) -> bool {
    let env_mode = plan
        .env
        .text(names::PGO)
        .and_then(WzPgoMode::parse)
        .unwrap_or(WzPgoMode::Off);
    let (rustc_gen, rustc_use) = extract_rustc_pgo_flags(&build_flag_words(&plan.env, layers));
    if env_mode == WzPgoMode::Record || (env_mode == WzPgoMode::Off && rustc_gen) {
        return false;
    }
    let explicit_env_profile = plan.env.present_value(names::PGO_PROFILE);
    if env_mode == WzPgoMode::Off && rustc_use.is_none() && explicit_env_profile.is_none() {
        return true;
    }

    let mut targets: Vec<&str> = if plan.targets.is_empty() {
        vec![plan.host.as_str()]
    } else {
        plan.targets.iter().map(String::as_str).collect()
    };
    targets.sort_unstable();
    targets.dedup();

    let ws_key = canonical_workspace_key(tree_top.unwrap_or(cwd));
    let bases: Vec<PathBuf> = tree_top
        .into_iter()
        .map(Path::to_path_buf)
        .chain([cwd.to_path_buf()])
        .collect();

    let mut resolved_entries: Vec<(String, String)> = Vec::with_capacity(targets.len());
    for target in targets {
        let key = format!("__wz_pgo_resolved_sha:{target}");
        if env_mode == WzPgoMode::Use || rustc_use.is_some() {
            let explicit = explicit_env_profile.or_else(|| rustc_use.as_deref().map(OsStr::new));
            if let Some(raw) = explicit {
                let Some(sha) = hash_profile_file_blake3(raw, &bases) else {
                    return false;
                };
                resolved_entries.push((key, sha));
            } else if let Some(entry) = depot.latest_pgo(&ws_key, target) {
                resolved_entries.push((key, entry.digest));
            } else {
                return false;
            }
        } else if env_mode == WzPgoMode::Auto {
            let sha = explicit_env_profile
                .and_then(|raw| hash_profile_file_blake3(raw, &bases))
                .or_else(|| depot.latest_pgo(&ws_key, target).map(|e| e.digest))
                .unwrap_or_else(|| "none".to_owned());
            resolved_entries.push((key, sha));
        } else if let Some(raw) = explicit_env_profile {
            let sha = hash_profile_file_blake3(raw, &bases).unwrap_or_else(|| "unreadable".to_owned());
            resolved_entries.push((key, sha));
        }
    }

    if let Some(entries) = flag_files.as_mut() {
        entries.extend(resolved_entries);
    }
    true
}
