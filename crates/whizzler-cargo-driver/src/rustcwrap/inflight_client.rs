//! `rustcwrap` client for critical-path scheduling decisions and frontdesk in-flight
//! background `.rlib` handoff.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::budget::critpath::{
    active_bg_rlibs, active_spine_frontends, lookup_crate_rank, CrateRank, CritPathTier,
};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::compile::{CompileLine, CompileVerdict, DiagRelay};
use crate::rustcwrap::depot_route::{
    collect_link_unit_deps, dev_cutoff_keying_eligible, template_depinfo_inputs_and_env, UnitKey,
};
use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::staged_shelve::DeferredVariant;
use crate::rustcwrap::UnitJob;
use crate::seams::DiagSink;

/// Resolved cold debug scheduling policy for one compile unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ColdSchedDecision {
    pub tier: CritPathTier,
    /// Bypass the fixed-width `whizzlerd-v2` pool so spine units never get trapped on
    /// narrow prewarmed worker thread counts.
    pub bypass_pool: bool,
    /// Explicit cold `-Zthreads` width when critical-path steering is active.
    pub zthreads: Option<u32>,
    /// Gently lower process priority (`nice +10`) on off-path leaf direct compiles while
    /// spine frontends are running.
    pub lower_priority: bool,
    /// Export `__WHIZZLER_SPINE_UNIT=1` so `wz-mir` tracks active spine frontends
    /// synchronously and activates lowered `early_rmeta` floors on spine libraries.
    pub mark_spine: bool,
    /// True when a downstream linker (binary or proc-macro) depends on this library.
    pub blocks_linker: bool,
    /// True when this crate is a high-fanout hub (>8 dependents) that must retain
    /// `exported_generic_symbols` (`share_generics`) instead of running `early_rmeta`.
    pub high_fanout: bool,
}

impl ColdSchedDecision {
    /// Encodes critical-path membership into `__WHIZZLER_SPINE_UNIT` for `wz-mir`:
    /// - `"1"`: low-fanout critical-path spine unit (enables `early_rmeta` + `parallel_mono`
    ///   + `sched.shm` spine tracking).
    /// - `"spine_hub"`: high-fanout spine hub (>8 dependents in a large workspace, e.g. `syn`,
    ///   `serde`, `tokio`) — keeps `parallel_mono` and `sched.shm` spine tracking, but skips
    ///   `early_rmeta` so `share_generics` avoids re-monomorphizing generics across dependents.
    /// - `"off_spine"`: skips `early_rmeta` and off-spine `parallel_mono`.
    pub fn spine_unit_tag(self) -> Option<&'static str> {
        if self.mark_spine {
            if self.high_fanout {
                Some("spine_hub")
            } else {
                Some("1")
            }
        } else {
            Some("off_spine")
        }
    }
}

/// Looks up a unit's [`CrateRank`] once from `RunDir/critpath.tsv` (using `CARGO_PKG_NAME`
/// for `build_script_build` units).
pub(super) fn lookup_unit_rank(
    base_env: &ConductorEnv,
    line: &RustcLine,
    krate: &str,
) -> Option<CrateRank> {
    let table = base_env.present_value(names::CRITPATH_FILE)?;
    let lookup_name = if line.is_setup_script() {
        base_env.text(names::CARGO_PKG_NAME).unwrap_or(krate)
    } else {
        krate
    };
    lookup_crate_rank(Path::new(table), lookup_name)
}

/// Returns `true` when an immutable external registry/git leaf library in a large
/// cold `-O0` workspace should deterministically use `-Ccodegen-units=1` (eliminating
/// per-CGU extern/rodata/object/ar/linker duplication on single-threaded leaves while
/// staying 100% deterministic from `Cargo.lock` topology for 2nd-worktree depot hits).
pub(super) fn should_inject_cold_leaf_cgu1(
    line: &RustcLine,
    base_env: &ConductorEnv,
    plugin_unit: bool,
) -> bool {
    if !plugin_unit
        || line.incremental()
        || line.test_harness
        || line.is_setup_script()
        || line.makes_macro_lib()
        || !line.only_rlib()
        || !line.emits_link()
        || line.has_knob("codegen-units")
        || line.opt_level().is_some_and(|o| o != "0")
    {
        return false;
    }
    let is_cold =
        base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
    if !is_cold || !super::fast_deps::is_immutable_dep_checkout(line, base_env) {
        return false;
    }
    let Some(krate) = line.crate_name.as_deref() else {
        return false;
    };
    lookup_unit_rank(base_env, line, krate).is_some_and(|r| r.static_cgu1)
}

/// Computes the critical-path scheduling decision for a cold `-O0` unit.
/// Returns `None` on warm builds, optimized builds, quiet/QoS builds, or when
/// `WHIZZLER_CRITPATH=0` / no `critpath.tsv` is exported.
pub(super) fn resolve_cold_sched(
    base_env: &ConductorEnv,
    line: &RustcLine,
    rank: Option<CrateRank>,
    host_cpus: usize,
    active_units: usize,
) -> Option<ColdSchedDecision> {
    let is_cold =
        base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
    if !is_cold || line.opt_level().is_some_and(|o| o != "0") {
        return None;
    }
    if base_env.get(names::CPU_QOS).is_some() || host_cpus < 4 {
        return None;
    }
    if line.is_setup_script() {
        // Build scripts are tiny; running them serial direct avoids spawning 8 Rayon
        // threads per build.rs during launch bursts.
        return Some(ColdSchedDecision {
            tier: CritPathTier::Leaf,
            bypass_pool: true,
            zthreads: Some(1),
            lower_priority: false,
            mark_spine: false,
            blocks_linker: false,
            high_fanout: false,
        });
    }
    base_env.present_value(names::CRITPATH_FILE)?;
    // Final binaries, tests, and proc-macros are always critical-path linking bottlenecks.
    let tier = if line.yields_exe() || line.makes_macro_lib() {
        CritPathTier::Spine
    } else {
        rank.map_or(CritPathTier::Leaf, |r| r.tier)
    };
    let seats = base_env
        .text(names::SLOT_COUNT)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(host_cpus);
    let solo_cap = crate::budget::DYNAMIC_SOLO_ZTHREADS_LIMIT as usize;
    let max_z = host_cpus.min(seats).min(solo_cap) as u32;
    let spine_active = active_spine_frontends(base_env);

    let explicit_pool_forced = base_env.present_value(names::POOL_SIZE).is_some()
        || base_env
            .present_value(crate::pool::berth::POOL_WORKERS_ENV)
            .is_some()
        || matches!(
            base_env.get(names::POOL_COLD).and_then(|v| v.to_str()).map(str::trim),
            Some(v) if !v.is_empty() && v != "0"
        );
    let bypass_cold_pool = !explicit_pool_forced;
    let blocks_linker = rank.is_some_and(|r| r.blocks_linker);
    let high_fanout = rank.is_some_and(|r| r.high_fanout);
    // Bimodal `-Zthreads`: `Z=2` pays ~55% of rustc's `is_dyn_thread_safe()` lock and
    // Rayon spin-wait tax (~10+ CPU-s on helix) for almost zero throughput gain when many
    // crates already run in parallel. Keep off-path Leaves and saturated Mids at lock-free
    // `Z=1` so critical-path Spine units get uncontended P-cores at full `max_z`.
    let decision = match tier {
        CritPathTier::Spine => ColdSchedDecision {
            tier,
            bypass_pool: true,
            zthreads: Some(match spine_active {
                0 | 1 => max_z,
                2 => max_z.min(6),
                _ => 4.min(max_z),
            }),
            lower_priority: false,
            mark_spine: true,
            blocks_linker,
            high_fanout,
        },
        CritPathTier::Mid => ColdSchedDecision {
            tier,
            bypass_pool: bypass_cold_pool,
            zthreads: if bypass_cold_pool {
                Some(if active_units <= 2 {
                    max_z.min(6)
                } else if active_units <= 3 && spine_active == 0 {
                    4.min(max_z)
                } else {
                    1
                })
            } else {
                None
            },
            lower_priority: cfg!(target_os = "linux") && spine_active > 0,
            mark_spine: false,
            blocks_linker,
            high_fanout,
        },
        CritPathTier::Leaf => ColdSchedDecision {
            tier,
            bypass_pool: bypass_cold_pool,
            zthreads: if bypass_cold_pool {
                Some(if active_units <= 2 && spine_active == 0 {
                    4.min(max_z)
                } else {
                    1
                })
            } else {
                None
            },
            lower_priority: cfg!(target_os = "linux") && spine_active > 0,
            mark_spine: false,
            blocks_linker,
            high_fanout,
        },
    };
    Some(decision)
}

/// RAII guard holding one compute seat from `frontdesk::InflightCoordinator`'s
/// `PrioritySeatGate` (admitting highest-`b_level` crates first while keeping active
/// compilers capped to `cpu.jobs`).
pub(super) struct PrioritySeatGuard {
    #[cfg(unix)]
    sock: PathBuf,
    #[cfg(unix)]
    token: u64,
}

#[cfg(unix)]
impl Drop for PrioritySeatGuard {
    fn drop(&mut self) {
        if self.token == 0 {
            return;
        }
        if let Ok(mut stream) = std::os::unix::net::UnixStream::connect(&self.sock) {
            let _ = crate::frontdesk::inflight::write_len_json(
                &mut stream,
                &serde_json::json!({ "op": "release_seat", "token": self.token }),
            );
        }
    }
}

/// Acquires a priority-ordered compute seat from `InflightCoordinator` before registering
/// an active unit or spawning `rustc`. Returns `None` when not in a gated cold build.
pub(super) fn acquire_priority_seat(
    base_env: &ConductorEnv,
    line: &RustcLine,
    rank: Option<CrateRank>,
) -> Option<PrioritySeatGuard> {
    #[cfg(unix)]
    {
        use std::time::Duration;
        let is_cold =
            base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
        // Never seat-gate tiny `Z=1` (~35 ms) `build.rs` compile prerequisites so root
        // macro chains (`proc_macro2/build.rs`) never stall behind launch bursts.
        if !is_cold || line.opt_level().is_some_and(|o| o != "0") || line.is_setup_script() {
            return None;
        }
        let sock = base_env.present_value(names::INFLIGHT_SOCK)?;
        base_env.present_value(names::CRITPATH_FILE)?;
        let (tier, b_level) = if line.yields_exe() || line.makes_macro_lib() {
            let base_bl = rank.map_or(10_000, |r| r.b_level.max(10_000));
            (CritPathTier::Spine.as_u8(), base_bl)
        } else {
            match rank {
                Some(r) => (r.tier.as_u8(), r.b_level),
                None => (CritPathTier::Leaf.as_u8(), 0),
            }
        };
        let sock_path = PathBuf::from(sock);
        let mut stream = std::os::unix::net::UnixStream::connect(&sock_path).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let req = serde_json::json!({
            "op": "acquire_seat",
            "tier": tier,
            "b_level": b_level,
            "pid": std::process::id(),
        });
        crate::frontdesk::inflight::write_len_json(&mut stream, &req).ok()?;
        let resp = crate::frontdesk::inflight::read_len_json(&mut stream).ok()?;
        let token = resp.get("token").and_then(|v| v.as_u64()).unwrap_or(0);
        (token > 0).then_some(PrioritySeatGuard {
            sock: sock_path,
            token,
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (base_env, line, rank);
        None
    }
}

/// Computes the optional Cargo-uplifted library path (`target/<profile>/lib<crate>.rlib`)
/// corresponding to `out_dir` so `InflightCoordinator` refreshes any hard-link Cargo creates.
fn guess_uplift_rlib_path(out_dir: &Path, krate: &str) -> Option<PathBuf> {
    let fname = format!("lib{}.rlib", krate.replace('-', "_"));
    if out_dir.file_name().is_some_and(|n| n == "deps") {
        return Some(out_dir.parent()?.join(fname));
    }
    if out_dir.file_name().is_some_and(|n| n == "out") {
        // Cargo build-dir layout: target/<profile>/build/<pkg>/<hash>/out -> target/<profile>/lib<crate>.rlib
        let profile_dir = out_dir.parent()?.parent()?.parent()?.parent()?;
        return Some(profile_dir.join(fname));
    }
    None
}

/// Strict fail-closed gate for background `.rlib` handoff via `frontdesk::InflightCoordinator`.
pub(super) fn can_early_handoff(
    job: &UnitJob<'_>,
    line: &RustcLine,
    env: &ConductorEnv,
    sched: Option<ColdSchedDecision>,
) -> bool {
    if !cfg!(unix) || !job.plugin_unit || job.programs.len() != 1 {
        return false;
    }
    if env.present_value(names::INFLIGHT_SOCK).is_none() {
        return false;
    }
    let is_cold =
        job.base_env.get(names::TREE_COLD).is_some() || job.base_env.get(names::TREE_FRESH).is_some();
    if !is_cold || line.opt_level().is_some_and(|o| o != "0") {
        return false;
    }
    if line.incremental()
        || line.test_harness
        || line.is_setup_script()
        || !line.only_rlib()
        || !line.emits_link()
        || !line.emits.iter().any(|e| e == "metadata")
        || line.depinfo_path().is_none()
        || line.rlib_target().is_none()
        || line.has_knob("save-temps")
        || line.wants_whole_lto()
        || job.handoff.lto_auto
        || !line.words.iter().any(|w| w.contains("artifacts"))
    {
        return false;
    }
    // Only hand off libraries that actually block a linking target (proc-macro or binary)
    // and bound concurrent background compilers (<= 4) so Cargo never oversubscribes the host.
    let eligible_by_graph = sched.is_some_and(|s| s.blocks_linker);
    eligible_by_graph && active_bg_rlibs(job.base_env) < 4
}

/// Outcome of attempting to run a compile through `frontdesk::InflightCoordinator`.
pub(super) enum HandoffOutcome {
    /// Coordinator handed off the compile after `.rmeta` + placeholder `.rlib` were written;
    /// `rustcwrap` should immediately return exit `0` to Cargo.
    HandedOff {
        published_rmeta: Option<(PathBuf, whizzler_depot::HexKey)>,
    },
    /// Compile finished synchronously (e.g. failed before `.rmeta` or finished fast).
    Finished(CompileVerdict),
    /// Coordinator unavailable; caller should fall back to normal direct `spawn_compiler`.
    Fallback,
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_via_inflight(
    job: &UnitJob<'_>,
    compile_line: &CompileLine<'_>,
    rustc_line: &RustcLine,
    env: &ConductorEnv,
    relay: &mut DiagRelay<'_>,
    depot: Option<&whizzler_depot::Depot>,
    key: Option<&UnitKey>,
    started: SystemTime,
    lower_priority: bool,
    on_handoff: impl FnOnce(),
) -> HandoffOutcome {
    use std::os::unix::net::UnixStream;
    use serde_json::{json, Value};
    use crate::frontdesk::inflight::{
        encode_shelve_spec, read_tagged_frame, write_len_json, write_tagged_frame,
        TAG_FINISHED, TAG_HANDED_OFF, TAG_SHELVE_ATTACH, TAG_SHELVE_NONE, TAG_STDERR, TAG_STDOUT,
    };

    let Some(sock) = env.present_value(names::INFLIGHT_SOCK) else {
        return HandoffOutcome::Fallback;
    };
    let Some(out_dir) = rustc_line.out_dir.as_deref() else {
        return HandoffOutcome::Fallback;
    };
    let abs_out_dir = if out_dir.is_absolute() {
        out_dir.to_path_buf()
    } else {
        job.cwd.join(out_dir)
    };
    let Some(rlib_rel) = rustc_line.rlib_target() else {
        return HandoffOutcome::Fallback;
    };
    let rlib_path = if rlib_rel.is_absolute() {
        rlib_rel
    } else {
        job.cwd.join(rlib_rel)
    };
    let Some(rmeta_path) = super::expected_rmeta_path(rustc_line, &job.cwd) else {
        return HandoffOutcome::Fallback;
    };
    let Some(depinfo_rel) = rustc_line.depinfo_path() else {
        return HandoffOutcome::Fallback;
    };
    let depinfo_path = if depinfo_rel.is_absolute() {
        depinfo_rel
    } else {
        job.cwd.join(depinfo_rel)
    };

    let Some(program) = compile_line.programs.first().and_then(|p| p.to_str()) else {
        return HandoffOutcome::Fallback;
    };
    let mut args = Vec::with_capacity(
        compile_line.words.len() + compile_line.extra.len() + compile_line.extra_os.len(),
    );
    for w in compile_line.words {
        let Some(s) = w.to_str() else {
            return HandoffOutcome::Fallback;
        };
        args.push(s.to_owned());
    }
    args.extend(compile_line.extra.iter().cloned());
    for w in compile_line.extra_os {
        let Some(s) = w.to_str() else {
            return HandoffOutcome::Fallback;
        };
        args.push(s.to_owned());
    }

    let mut env_pairs = Vec::new();
    for (k, v) in env.as_pairs() {
        if let (Some(ks), Some(vs)) = (k.to_str(), v.to_str()) {
            env_pairs.push(json!([ks, vs]));
        }
    }

    let uplift = guess_uplift_rlib_path(&abs_out_dir, &job.krate);
    let Ok(mut stream) = UnixStream::connect(Path::new(sock)) else {
        return HandoffOutcome::Fallback;
    };
    let req = json!({
        "op": "spawn",
        "program": program,
        "args": args,
        "cwd": job.cwd.to_string_lossy(),
        "env": env_pairs,
        "krate": job.krate,
        "rmeta_path": rmeta_path.to_string_lossy(),
        "rlib_path": rlib_path.to_string_lossy(),
        "depinfo_path": depinfo_path.to_string_lossy(),
        "out_dir": abs_out_dir.to_string_lossy(),
        "uplift_rlib": uplift.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "lower_priority": lower_priority,
    });
    if write_len_json(&mut stream, &req).is_err() {
        return HandoffOutcome::Fallback;
    }

    while let Ok(Some((tag, payload))) = read_tagged_frame(&mut stream) {
        match tag {
            TAG_STDERR => {
                relay.stderr_line(&payload);
            }
            TAG_STDOUT => {
                relay.stdout_bytes(&payload);
            }
            TAG_HANDED_OFF => {
                on_handoff();
                // Attach deferred background depot shelving context if cacheable and ShelfWorker is live.
                let published_rmeta = super::depot_route::digest_file_process_memoized(&rmeta_path)
                    .ok()
                    .map(|(sha, _)| {
                        let iface = super::wzid::read_iface_sidecar(&rmeta_path);
                        super::wzid::write_wzid_with_iface(
                            &rmeta_path,
                            &sha,
                            None,
                            false,
                            iface.as_ref(),
                        );
                        (rmeta_path.clone(), sha)
                    });
                let attached = prepare_bg_shelve_spec(
                    job,
                    depot,
                    key,
                    started,
                    &abs_out_dir,
                    &depinfo_path,
                    &rmeta_path,
                    &rlib_path,
                    published_rmeta.as_ref().map(|(_, s)| s.as_str().to_owned()),
                )
                .and_then(|spec| encode_shelve_spec(&spec))
                .and_then(|v| serde_json::to_vec(&v).ok());
                if let Some(bytes) = attached {
                    let _ = write_tagged_frame(&mut stream, TAG_SHELVE_ATTACH, &bytes);
                } else {
                    let _ = write_tagged_frame(&mut stream, TAG_SHELVE_NONE, &[]);
                }
                return HandoffOutcome::HandedOff { published_rmeta };
            }
            TAG_FINISHED => {
                let v: Value = serde_json::from_slice(&payload).unwrap_or(Value::Null);
                let exit = v.get("exit").and_then(Value::as_i64).unwrap_or(1) as i32;
                let signalled = v.get("signalled").and_then(Value::as_bool).unwrap_or(false);
                let millis = v.get("millis").and_then(Value::as_u64).unwrap_or(0);
                let spawn_error = v
                    .get("spawn_error")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                return HandoffOutcome::Finished(CompileVerdict {
                    exit,
                    signalled,
                    stderr: std::mem::take(&mut relay.stderr),
                    stdout: std::mem::take(&mut relay.stdout),
                    millis,
                    spawn_error,
                    standalone_published: false,
                });
            }
            _ => break,
        }
    }
    HandoffOutcome::Fallback
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn prepare_bg_shelve_spec(
    job: &UnitJob<'_>,
    depot: Option<&whizzler_depot::Depot>,
    key: Option<&UnitKey>,
    started: SystemTime,
    abs_out_dir: &Path,
    depinfo_path: &Path,
    rmeta_path: &Path,
    rlib_path: &Path,
    rmeta_sha_hex: Option<String>,
) -> Option<crate::frontdesk::inflight::DeferredBackgroundShelve> {
    let depot = depot?;
    let key = key?;
    let shelf_sock = job
        .base_env
        .present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        .map(PathBuf::from)?;
    let depinfo_text_raw = std::fs::read_to_string(depinfo_path).ok()?;
    let depinfo_name = depinfo_path
        .strip_prefix(abs_out_dir)
        .ok()
        .and_then(Path::to_str)?
        .to_owned();
    let t = &job.relocation.templates;
    let depinfo_text = t.apply(&depinfo_text_raw);
    if job.relocation.relocated && t.mentions_any(depinfo_text.as_bytes()) {
        return None;
    }
    let (inputs, env_tracked) = template_depinfo_inputs_and_env(job, &depinfo_text_raw).ok()?;
    let started_unix_ns = started.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    let deferred_variant = DeferredVariant {
        started_unix_ns,
        inputs,
        key_complete: key.complete,
        links_artifact: false,
        dev_cutoff: dev_cutoff_keying_eligible(job),
        link_deps: collect_link_unit_deps(job),
    };
    let leak_needles = if job.relocation.relocated {
        job.relocation.leak_marks.clone()
    } else {
        Vec::new()
    };
    let template_pairs = t.raw_pairs();
    Some(crate::frontdesk::inflight::DeferredBackgroundShelve {
        depot_root: depot.root().to_path_buf(),
        shelf_sock,
        out_dir: abs_out_dir.to_path_buf(),
        primary_hex: key.primary.as_str().to_owned(),
        label: job.krate.clone(),
        depinfo_name,
        depinfo_text,
        env_tracked,
        leak_needles,
        template_pairs,
        relocated: job.relocation.relocated,
        deferred_variant,
        rmeta_path: rmeta_path.to_path_buf(),
        rlib_path: rlib_path.to_path_buf(),
        rmeta_sha_hex,
    })
}

#[cfg(not(unix))]
pub(super) fn spawn_via_inflight(
    _job: &UnitJob<'_>,
    _compile_line: &CompileLine<'_>,
    _rustc_line: &RustcLine,
    _env: &ConductorEnv,
    _relay: &mut DiagRelay<'_>,
    _depot: Option<&whizzler_depot::Depot>,
    _key: Option<&UnitKey>,
    _started: SystemTime,
    _lower_priority: bool,
    _on_handoff: impl FnOnce(),
) -> HandoffOutcome {
    HandoffOutcome::Fallback
}

/// Resolves direct `rustc` execution (with optional `hotedit::shape_request`, delta baseline,
/// early in-flight handoff, and gentle priority lowering for off-path cold crates).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_direct_plugin_compile(
    job: &UnitJob<'_>,
    compile_line: &RustcLine,
    words: &[std::ffi::OsString],
    direct_flags: &[String],
    route: super::UnitRoute,
    env: &ConductorEnv,
    relay: &mut DiagRelay<'_>,
    cold_sched: Option<ColdSchedDecision>,
    depot: Option<&whizzler_depot::Depot>,
    key: Option<&UnitKey>,
    started: SystemTime,
    handed_off_rmeta: &mut Option<Option<(PathBuf, whizzler_depot::HexKey)>>,
) -> Option<(CompileVerdict, bool)> {
    let plugin = job.handoff.plugin.as_deref()?;
    if !job.plugin_unit || job.programs.len() != 1 {
        return None;
    }
    let lower_offpath = cold_sched.is_some_and(|s| s.lower_priority);
    let args: Vec<String> = compile_line.words.iter().cloned().chain(direct_flags.iter().cloned()).collect();
    let delta_rlib = (route == super::UnitRoute::Direct)
        .then(|| compile_line.rlib_target())
        .flatten()
        .filter(|p| p.exists());
    let ask = crate::seams::CompileAsk {
        rustc: &job.programs[0],
        args: &args,
        cwd: &job.cwd,
        env,
        engine_id: &job.handoff.engine_id,
        plugin,
        affinity: &job.krate,
        delta_rlib: delta_rlib.as_deref(),
        changed_files: &[],
        prune_untouched: !job.handoff.prune_off,
    };
    let mut shaped = crate::hotedit::shape_request(&ask);
    if let Some(artifact) = shaped.delta_rlib.as_deref() {
        shaped.env.set(names::DELTA_BASELINE, artifact);
    } else {
        shaped.env.remove(names::DELTA_BASELINE);
    }
    let extra_appended: Vec<String>;
    let replaced_words: Vec<std::ffi::OsString>;
    let (spawn_words, spawn_extra): (&[std::ffi::OsString], &[String]) = if shaped.args == args {
        (words, direct_flags)
    } else if shaped.args.len() > args.len() && shaped.args[..args.len()] == args[..] {
        extra_appended = direct_flags.iter().chain(&shaped.args[args.len()..]).cloned().collect();
        (words, &extra_appended)
    } else {
        replaced_words = shaped.args.iter().map(std::ffi::OsString::from).collect();
        (&replaced_words, &[])
    };
    let direct_started = SystemTime::now();
    let line = CompileLine {
        programs: job.programs,
        words: spawn_words,
        extra: spawn_extra,
        extra_os: &job.dress.os_flags,
        cwd: None,
    };
    let has_existing_delta_baseline = shaped.delta_rlib.as_deref().is_some_and(Path::exists);
    if !has_existing_delta_baseline && can_early_handoff(job, compile_line, &shaped.env, cold_sched) {
        match spawn_via_inflight(
            job,
            &line,
            compile_line,
            &shaped.env,
            relay,
            depot,
            key,
            started,
            lower_offpath,
            || {},
        ) {
            HandoffOutcome::HandedOff { published_rmeta } => {
                *handed_off_rmeta = Some(published_rmeta);
                return Some((CompileVerdict::default(), false));
            }
            HandoffOutcome::Finished(outcome) => return Some((outcome, false)),
            HandoffOutcome::Fallback => {}
        }
    }
    let outcome = super::compile::spawn_compiler_with_priority(&line, &shaped.env, relay, None, lower_offpath);
    if outcome.succeeded() && shaped.delta_rlib.is_some() {
        crate::pool::note_direct_served(shaped.delta_rlib, outcome.exit, direct_started);
    }
    Some((outcome, false))
}

/// Records hotedit & timing metadata for a library handed off to `InflightCoordinator`.
pub(super) fn finish_handed_off_unit(
    job: &UnitJob<'_>,
    line: &RustcLine,
    start_us: u64,
    route_label: &str,
    tag: &str,
) {
    let mut handed_outputs = Vec::with_capacity(2);
    if let Some(rlib) = job.line.rlib_target().map(|p| super::resolve_path(&job.cwd, &p)) {
        handed_outputs.push(rlib);
    }
    if let Some(rmeta) = super::expected_rmeta_path(job.line, &job.cwd) {
        handed_outputs.push(rmeta);
    }
    let depinfo_text = line
        .depinfo_path()
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok());
    super::postunit::note_for_hotedit(job, &handed_outputs, depinfo_text.as_deref());
    super::postunit::clock_unit(job, start_us, false, route_label, tag);
}

/// Returns `true` when any `--extern` `.rlib` path is currently pending in `InflightCoordinator`
/// (or holds a `__wz_pending` placeholder on disk).
pub(super) fn any_extern_rlib_pending(env: &ConductorEnv, line: &RustcLine, cwd: &Path) -> bool {
    let rlib_paths: Vec<PathBuf> = line
        .externs
        .iter()
        .filter_map(|(_, p)| p.as_deref())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib")))
        .map(|p| if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) })
        .collect();
    if rlib_paths.is_empty() {
        return false;
    }
    if rlib_paths
        .iter()
        .any(|p| crate::frontdesk::inflight::is_placeholder_rlib(p))
    {
        return true;
    }
    #[cfg(unix)]
    if let Some(sock) = env.present_value(names::INFLIGHT_SOCK)
        && let Ok(mut stream) = std::os::unix::net::UnixStream::connect(Path::new(sock))
    {
        let paths: Vec<String> = rlib_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let req = serde_json::json!({ "op": "has_pending", "paths": paths });
        if crate::frontdesk::inflight::write_len_json(&mut stream, &req).is_ok()
            && let Ok(resp) = crate::frontdesk::inflight::read_len_json(&mut stream)
        {
            return resp.get("pending").and_then(|v| v.as_bool()).unwrap_or(false);
        }
    }
    #[cfg(not(unix))]
    let _ = env;
    false
}

/// Blocks until in-flight background `.rlib`s finish ONLY when a non-Whizzler linking unit
/// actually links against `.rlib` dependencies (so zero-dep `build.rs` scripts never stall).
pub(super) fn wait_extern_rlibs_if_needed(
    env: &ConductorEnv,
    line: &RustcLine,
) -> Result<(), String> {
    let has_rlib_extern = line.externs.iter().any(|(_, p)| {
        p.as_deref()
            .is_some_and(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib")))
    });
    if !has_rlib_extern {
        return Ok(());
    }
    wait_all_inflight(env)
}

/// Blocks until all in-flight background `.rlib`s finish (used before spawning non-Whizzler
/// LLVM linkers with `.rlib` dependencies so LLVM never links against a placeholder `.rlib`).
pub(super) fn wait_all_inflight(env: &ConductorEnv) -> Result<(), String> {
    #[cfg(unix)]
    {
        let Some(sock) = env.present_value(names::INFLIGHT_SOCK) else {
            return Ok(());
        };
        let Ok(mut stream) = std::os::unix::net::UnixStream::connect(Path::new(sock)) else {
            return Ok(());
        };
        let req = serde_json::json!({ "op": "wait_all" });
        crate::frontdesk::inflight::write_len_json(&mut stream, &req)
            .map_err(|e| format!("inflight wait_all write failed: {e}"))?;
        let resp = crate::frontdesk::inflight::read_len_json(&mut stream)
            .map_err(|e| format!("inflight wait_all read failed: {e}"))?;
        if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(())
        } else {
            Err(resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("a background library compilation failed")
                .to_owned())
        }
    }
    #[cfg(not(unix))]
    {
        let _ = env;
        Ok(())
    }
}
