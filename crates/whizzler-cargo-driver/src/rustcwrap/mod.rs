//! The `rustc` / `clippy-driver` wrapper role (§2.4). Cargo calls
//! `whizzler <rustc|clippy-driver> [rustc] <args…>`; without the front end's context, or
//! with anything unreadable, rustc runs unchanged.

use std::{
    ffi::OsString,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

use wz_runtime::conductor::env_registry::flag_is_on;
use whizzler_depot::Depot;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::LLVM_ENGINE;
use crate::rustcwrap::backend_choice::{host_side, pick_backend, unit_target, UnitPlace};
use crate::rustcwrap::compile::{run_verbatim, spawn_compiler, spawn_compiler_with_priority, CompileLine, CompileVerdict, DiagRelay};
use crate::rustcwrap::depot_route::{reap_outputs, gather_variant, key_unit, resolve_link_unit_or_pending, restore_hit, seek_hit, shelve_unit, Harvest};
use crate::rustcwrap::inject::{
    dress_unit, resolve_direct_zthreads, resolve_pool_zthreads, set_injected_zthreads, DressInputs, UnitDress,
};
use crate::rustcwrap::invocation::{drop_incremental, read_rustc_line, split_programs, unfold_response_files, ProgramWords, RustcLine};
use crate::rustcwrap::remap::{plan_relocation, UnitRelocation, UnitRoots};
use crate::rustcwrap::route::{choose_route, read_handoff, Handoff, UnitRoute};
use crate::routing::names_rustc;
use crate::seams::{CompileAsk, DiagSink, JournalEntry, PoolVerdict, RunCode, RunDirLayout, RunJournal};
use crate::voice::lines;
use crate::voice::Voice;

pub mod backend_choice;
mod cold;
pub mod compile;
pub mod depinfo;
pub mod depot_route;
pub mod fast_deps;
mod incr_guard;
mod inflight_client;
pub mod inject;
pub mod invocation;
pub mod macronote;
pub mod postunit;
pub mod probe_cache;
pub mod remap;
pub mod route;
pub mod staged_shelve;
pub mod veto;
pub mod wzid;

/// Set only on the whole-tree recorder's listing Cargo: that run must find every unit
/// fresh, so any compile it asks for is refused instead of writing into a target
/// directory another command may be removing or building in.
pub const LISTING_ONLY: &str = "__WHIZZLER_LISTING";

/// How long a compile waits for a cross-build CPU seat before running anyway.
const SEAT_WAIT_LIMIT: Duration = Duration::from_secs(300);

/// One unit on its way through the wrapper.
pub struct UnitJob<'a> {
    pub handoff: &'a Handoff,
    pub line: &'a RustcLine,
    pub programs: &'a [PathBuf],
    pub cwd: PathBuf,
    /// The environment Cargo gave the wrapper.
    pub base_env: &'a ConductorEnv,
    pub dress: UnitDress,
    pub relocation: UnitRelocation,
    pub krate: String,
    /// The backend ID of this unit, including the plugin generation and digest when applicable.
    pub engine: String,
    pub rustc_id: String,
    pub target: String,
    pub plugin_unit: bool,
}

impl UnitJob<'_> {
    fn backend_name(&self) -> &'static str {
        if !self.plugin_unit {
            "llvm"
        } else if self.engine.starts_with(crate::toolchain::V2_PREFIX) {
            "whizzler-v2"
        } else {
            "whizzler"
        }
    }
}

/// Runs one rustc invocation Cargo handed to the wrapper.
pub fn run(args: Vec<OsString>) -> RunCode {
    let Some(split) = split_programs(args) else {
        return RunCode(1);
    };
    if let Some(code) = run_user_layer(&split) {
        return code;
    }
    let env = ConductorEnv::inherit();
    if env.present_value(LISTING_ONLY).is_some_and(|v| !v.is_empty()) {
        let line = unfold_response_files(&split.rest).and_then(read_rustc_line);
        if !line.as_ref().is_some_and(RustcLine::asks_only) {
            let krate = line.and_then(|l| l.crate_name).unwrap_or_else(|| "unknown".to_string());
            Voice::for_stderr().say_error(&lines::listing_would_compile(&krate));
            return RunCode(1);
        }
    }
    let Some(handoff) = read_handoff(&env) else {
        return RunCode(run_verbatim(&split.programs, &split.rest));
    };
    let has_response_file = split.rest.iter().any(|w| w.to_string_lossy().starts_with('@'));
    let Some(mut line) = unfold_response_files(&split.rest).and_then(read_rustc_line) else {
        crate::hotedit::record_unit_activity(crate::hotedit::UnitActivity::Full);
        return RunCode(run_verbatim(&split.programs, &split.rest));
    };
    line.has_response_file = has_response_file;
    // A cold build runs without incremental (§3.2.2). The front end hints it rather
    // than setting CARGO_INCREMENTAL=0, which would change every unit's metadata hash.
    let mut split = split;
    if route::should_strip_cold_incremental(&line, &env)
        && !crate::hotedit::rlib_has_valid_delta_baseline(&line, &std::env::current_dir().unwrap_or_default())
    {
        let words = drop_incremental(&line.words);
        split.rest = words.iter().map(OsString::from).collect();
        match read_rustc_line(words) {
            Some(cold) => line = cold,
            None => {
                crate::hotedit::record_unit_activity(crate::hotedit::UnitActivity::Full);
                return RunCode(run_verbatim(&split.programs, &split.rest));
            }
        }
    }
    if line.asks_only() {
        return answer_probe(&split, &line, &env);
    }
    if !line.emits_link() {
        let cwd = std::env::current_dir().unwrap_or_default();
        if is_build_script_metadata_probe(&line, &env, &cwd) {
            return RunCode(run_verbatim(&split.programs, &split.rest));
        }
    }
    RunCode(drive_unit(&split, &line, &handoff, &env))
}

/// True when `line` is a metadata-only / check-only `build.rs` `$RUSTC` probe (no `link`
/// emit, and either lacking `CARGO_PKG_NAME` without `dep-info` or reading/writing inside
/// `OUT_DIR`, including `proc-macro2`'s `--emit=dep-info,metadata --out-dir $OUT_DIR/probe`),
/// so stock `rustc` runs directly without depot shelving or background `.wzid` writes.
fn is_build_script_metadata_probe(line: &RustcLine, env: &ConductorEnv, cwd: &Path) -> bool {
    if line.emits_link() {
        return false;
    }
    if env.present_value(names::CARGO_PKG_NAME).is_none() {
        return line.depinfo_path().is_none();
    }
    postunit::targets_build_script_out_dir(line, env, cwd, &[])
}

/// Cargo put a user workspace wrapper first (`<wrapper> <rustc> args…`): run it as the
/// outermost layer, with this wrapper role standing in for rustc inside it, so both apply.
fn run_user_layer(split: &ProgramWords) -> Option<RunCode> {
    let outer = split.programs.first()?;
    if names_rustc(outer.as_os_str()) || !split.rest.first().is_some_and(|w| names_rustc(w)) {
        return None;
    }
    let me = match std::env::current_exe() {
        Ok(me) => me,
        Err(e) => {
            Voice::for_stderr().say_error(&lines::rustc_spawn_failed(outer, &e.to_string()));
            return Some(RunCode(1));
        }
    };
    let mut words = vec![me.into_os_string()];
    words.extend(split.rest.iter().cloned());
    Some(RunCode(run_verbatim(std::slice::from_ref(outer), &words)))
}

/// §2.4 step 1: probes answer from the probe cache when they can.
fn answer_probe(split: &ProgramWords, line: &RustcLine, env: &ConductorEnv) -> RunCode {
    let stdin = (line.input.as_deref() == Some("-")).then(|| {
        let mut buf = Vec::new();
        let _ = std::io::stdin().read_to_end(&mut buf);
        buf
    });
    let cwd = std::env::current_dir().unwrap_or_default();
    let home = whizzler_depot::home_base();
    let key = if flag_is_on(env.get(names::REPROBE)) {
        None
    } else {
        probe_cache::probe_memo_key(&split.programs, &split.rest, stdin.as_deref().unwrap_or_default(), &cwd, env)
    };
    if let Some(key) = &key
        && let Some(answer) = probe_cache::recall_probe(&home, key)
    {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(&answer.stdout);
        let _ = out.flush();
        return RunCode(answer.exit);
    }
    let compile_line = CompileLine { programs: &split.programs, words: &split.rest, extra: &[], extra_os: &[], cwd: None };
    let outcome = spawn_compiler(&compile_line, env, &mut DiagRelay::new(true), stdin.as_deref());
    if let Some(err) = &outcome.spawn_error {
        Voice::for_stderr().say_error(&lines::rustc_spawn_failed(&split.programs[0], err));
        return RunCode(1);
    }
    if let Some(key) = key
        && outcome.succeeded()
        && outcome.stderr.is_empty()
    {
        probe_cache::keep_probe(&home, &key, &probe_cache::ProbeAnswer { exit: 0, stdout: outcome.stdout });
    }
    RunCode(outcome.exit)
}

/// Cargo's package-version variable for the compiler (read here only).
const PKG_VERSION_VAR: &str = "CARGO_PKG_VERSION";

/// The stable identity of a unit for its LLVM-only marker and host-macro note: package
/// name and version, its source (the templated manifest directory), crate name, crate
/// types and target triple. Never `-C metadata`, `extra-filename`, `--extern` paths or
/// any other argument: Cargo changes those between cold and warm builds, and a marker
/// that covers more units only sends more code to LLVM. The rustc and backend identity
/// are hashed in by the callers.
fn marker_identity(line: &RustcLine, env: &ConductorEnv, relocation: &UnitRelocation, target: &str) -> Vec<String> {
    let text = |name: &str| env.present_value(name).map(|v| v.to_string_lossy().into_owned()).unwrap_or_default();
    let source = env
        .present_value(names::CARGO_MANIFEST_DIR)
        .map(|dir| relocation.templates.apply(&dir.to_string_lossy()))
        .unwrap_or_default();
    let mut types = line.crate_types.clone();
    types.sort();
    vec![
        format!("package={}", text(names::CARGO_PKG_NAME)),
        format!("version={}", text(PKG_VERSION_VAR)),
        format!("source={source}"),
        format!("crate={}", line.crate_name.as_deref().unwrap_or_default()),
        format!("types={}", types.join(",")),
        format!("target={target}"),
    ]
}

/// The marker area: the depot's, else this build's session memos.
fn veto_area(depot: Option<&Depot>) -> Option<PathBuf> {
    match depot {
        Some(depot) => Some(depot.veto_dir()),
        None => RunDirLayout::read_from_env().map(|layout| layout.memos.join("veto")),
    }
}

fn say_explain(job: &UnitJob<'_>, said: lines::Said) {
    if job.handoff.explain {
        Voice::for_stderr().say_note(&said);
    }
}

fn journal(entry: &JournalEntry<'_>) {
    if let Some(log) = RunJournal::read_from_env() {
        log.append(entry);
    }
}

/// Minimum `--extern` count at which a narrow-neck or tail (`active <= 4`) cold debug unit
/// bypasses the fixed-2-thread cold pool for wide direct `-Zthreads`.
const COLD_TAIL_DIRECT_MIN_EXTERNS: usize = 2;
/// Minimum active concurrent units to treat a cold build phase as a wide burst suited to
/// fixed-2-thread cold pool workers.
const COLD_WIDE_BURST_MIN_ACTIVE: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColdPoolKnob {
    Disabled,
    Forced,
    Auto,
}

fn cold_pool_knob(base_env: &ConductorEnv) -> ColdPoolKnob {
    match base_env.get(names::POOL_COLD).and_then(|v| v.to_str()).map(str::trim) {
        None | Some("") => ColdPoolKnob::Auto,
        Some("0") => ColdPoolKnob::Disabled,
        Some(_) => ColdPoolKnob::Forced,
    }
}

fn resolve_coord_dir(env: &ConductorEnv) -> Option<PathBuf> {
    // Only join active-unit coordination when frontdesk handed off `SeatBoard`'s
    // `SLOT_DIR`; standalone `rustcwrap` invocations must never create directories
    // under `WHIZZLER_HOME` or the default home base.
    env.present_value(names::SLOT_DIR).map(PathBuf::from)
}

fn host_logical_cpus() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Hybrid cold-pool routing decision for cold (`TREE_COLD` or `TREE_FRESH`) builds:
/// - Respects explicit `WHIZZLER_POOL_COLD=0` (skip pool) and `WHIZZLER_POOL_COLD=1` /
///   `WHIZZLER_POOL_SIZE` / `WHIZZLER_POOL_WORKERS` (use pool).
/// - On Linux, cold `-O0` debug builds bypass the cold pool by default so direct `rustc`
///   runs immediately without cold Zygote boot latency, berth caps, or resident RAM growth
///   (while warm edits keep the pool and Linux dev-tier `opt-level != 0` stays pooled).
/// - Cold release/optimized units (`opt-level != 0`) bypass the pool for direct `rustc`
///   with dynamic `-Zthreads`.
/// - On non-Linux hosts (e.g. macOS where `dyld` spawn overhead is larger), cold debug
///   wide bursts (`active_units >= 5`) route into the cold pool while narrow necks/tails
///   (`active_units <= 4`, `extern >= 2` or bin/proc-macro) run direct `rustc`.
fn should_skip_pool_for_cold_on(
    base_env: &ConductorEnv,
    line: &RustcLine,
    active_units: usize,
    is_linux: bool,
) -> bool {
    let is_cold = base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
    if !is_cold {
        return false;
    }
    match cold_pool_knob(base_env) {
        ColdPoolKnob::Disabled => return true,
        ColdPoolKnob::Forced => return false,
        ColdPoolKnob::Auto => {}
    }
    if base_env.present_value(names::POOL_SIZE).is_some()
        || base_env.present_value(crate::pool::berth::POOL_WORKERS_ENV).is_some()
    {
        return false;
    }
    let opt_is_zero = line.opt_level().is_none_or(|o| o == "0");
    if is_linux && opt_is_zero {
        return true;
    }
    let is_dev_tier = matches!(base_env.text(names::GEN_TIER), Some("dev" | "test"));
    if !is_dev_tier && !opt_is_zero {
        return true;
    }
    if active_units >= COLD_WIDE_BURST_MIN_ACTIVE || line.has_unstable("threads") {
        return false;
    }
    let extern_count = line.externs.len();
    extern_count >= COLD_TAIL_DIRECT_MIN_EXTERNS
        || ((line.yields_exe() || line.makes_macro_lib()) && extern_count > 0)
}

fn should_skip_pool_for_cold(base_env: &ConductorEnv, line: &RustcLine, active_units: usize) -> bool {
    should_skip_pool_for_cold_on(base_env, line, active_units, cfg!(target_os = "linux"))
}

/// Publish the metadata identity before Cargo can launch a consumer. The
/// transitive link ID is only known after successful compilation.
fn publish_metadata_into(
    job: &UnitJob<'_>,
    line: &[u8],
    published: &mut Option<(PathBuf, whizzler_depot::HexKey)>,
) -> bool {
    if memchr::memmem::find(line, b"artifact").is_none() {
        return false;
    }
    let Some(path) = expected_rmeta_path(job.line, &job.cwd) else { return false };
    if !compile::metadata_ready(line, &job.cwd, &path) {
        return false;
    }
    let iface = compiled_unit_iface(job, std::slice::from_ref(&path)).map(|(_, id)| id);
    if let Ok((sha, _)) = depot_route::digest_file_process_memoized(&path) {
        wzid::write_wzid_with_iface(&path, &sha, None, false, iface.as_ref());
        *published = Some((path, sha));
    }
    true
}

#[cfg(test)]
fn publish_metadata(job: &UnitJob<'_>, line: &[u8]) -> bool {
    let mut ignored = None;
    publish_metadata_into(job, line, &mut ignored)
}

#[derive(Clone, Copy)]
struct FrontendSchedule {
    active_units: usize,
    direct: bool,
    wide_threads: Option<u32>,
    cold_sched: Option<inflight_client::ColdSchedDecision>,
}

enum CompileRunOutcome {
    Done(CompileVerdict, bool, Option<(PathBuf, whizzler_depot::HexKey)>),
    HandedOff,
}

/// Runs one compile: the pool when it takes the unit, else a spawned compiler (or
/// frontdesk in-flight handoff for eligible cold `-O0` libraries).
#[allow(clippy::too_many_arguments)]
fn run_compile(
    job: &UnitJob<'_>,
    compile_line: &RustcLine,
    words: &[OsString],
    route: UnitRoute,
    env: &ConductorEnv,
    keep: bool,
    active_units: usize,
    cold_sched: Option<inflight_client::ColdSchedDecision>,
    depot: Option<&Depot>,
    key: Option<&depot_route::UnitKey>,
    started: SystemTime,
) -> CompileRunOutcome {
    let direct = cold_sched.map_or_else(
        || should_skip_pool_for_cold(job.base_env, compile_line, active_units),
        |s| s.bypass_pool,
    );
    let mut wide = if direct { None } else { cold::wide_frontend(job) };
    let schedule = FrontendSchedule {
        active_units,
        direct,
        wide_threads: wide.as_ref().map(|(_, n)| *n),
        cold_sched,
    };
    let mut published_rmeta: Option<(PathBuf, whizzler_depot::HexKey)> = None;
    let mut handed_off_rmeta: Option<Option<(PathBuf, whizzler_depot::HexKey)>> = None;
    // This callback runs before Cargo receives the artifact. A dependent can
    // start a wide frontend while its producer is still emitting object code.
    let mut publish = |line: &[u8]| {
        if publish_metadata_into(job, line, &mut published_rmeta) {
            drop(wide.take());
        }
    };
    let mut relay = DiagRelay::new(keep);
    relay.on_line = Some(&mut publish);
    let mut attempt = |line: &RustcLine, args: &[OsString], relay: &mut DiagRelay<'_>| {
        run_attempt(job, line, args, route, env, relay, schedule, depot, key, started, &mut handed_off_rmeta)
    };
    let (outcome, pooled) = if compile_line.incremental() {
        incr_guard::run(job, words, &mut relay, attempt)
    } else {
        attempt(compile_line, words, &mut relay)
    };
    drop(relay);
    if handed_off_rmeta.is_some() {
        CompileRunOutcome::HandedOff
    } else {
        CompileRunOutcome::Done(outcome, pooled, published_rmeta)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_attempt(
    job: &UnitJob<'_>,
    compile_line: &RustcLine,
    words: &[OsString],
    route: UnitRoute,
    env: &ConductorEnv,
    relay: &mut DiagRelay<'_>,
    schedule: FrontendSchedule,
    depot: Option<&Depot>,
    key: Option<&depot_route::UnitKey>,
    started: SystemTime,
    handed_off_rmeta: &mut Option<Option<(PathBuf, whizzler_depot::HexKey)>>,
) -> (CompileVerdict, bool) {
    let FrontendSchedule { active_units, direct, wide_threads, cold_sched } = schedule;
    let skip_pool_for_cold = (direct || wide_threads.is_some())
        && !crate::hotedit::rlib_has_valid_delta_baseline(compile_line, &job.cwd);
    if job.dress.tags.contains(&cold::STOCK_METADATA)
        && let Some(log) = crate::seams::ClockLog::read_from_env()
    {
        let now = crate::session::epoch_micros();
        log.append(&crate::seams::ClockRow::Phase {
            krate: &job.krate,
            phase: if wide_threads.is_some() && skip_pool_for_cold { "cold-wide" } else { "cold-metadata" },
            start_us: now,
            end_us: now,
        });
    }
    let poolable = job.plugin_unit
        && job.programs.len() == 1
        && !compile_line.wants_whole_lto()
        && !job.handoff.pool_off
        && !skip_pool_for_cold;
    if poolable && let Some(plugin) = job.handoff.plugin.as_deref() {
        let mut pool_flags = job.dress.flags.clone();
        if let Some(pool_z) = resolve_pool_zthreads(job.handoff, compile_line, job.base_env, job.plugin_unit) {
            let effective_z = cold_sched.and_then(|s| s.zthreads).map_or(pool_z, |cz| cz.min(pool_z));
            set_injected_zthreads(&mut pool_flags, effective_z);
        }
        let args: Vec<String> = compile_line.words.iter().cloned().chain(pool_flags.iter().cloned()).collect();
        let delta_rlib = (route == UnitRoute::Direct).then(|| compile_line.rlib_target()).flatten().filter(|p| p.exists());
        let ask = CompileAsk {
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
        let started = Instant::now();
        let verdict = crate::pool::compile(&ask, relay);
        let served = match verdict {
            PoolVerdict::Done { exit, compile_ms, standalone_published, .. } => Some((exit, compile_ms, standalone_published)),
            // A worker can die while printing the ICE. Reset the session before
            // rerunning, just as for a worker returning exit code 101.
            _ if compile_line.incremental() && veto::incremental_ice(&relay.stderr) => Some((101, 0.0, false)),
            _ => None,
        };
        if let Some((exit, compile_ms, standalone_published)) = served {
            let millis = if compile_ms > 0.0 { compile_ms as u64 } else { started.elapsed().as_millis() as u64 };
            let outcome = CompileVerdict {
                exit,
                signalled: false,
                stderr: std::mem::take(&mut relay.stderr),
                stdout: std::mem::take(&mut relay.stdout),
                millis,
                spawn_error: None,
                standalone_published,
            };
            return (outcome, true);
        }
        // A worker that failed part-way is a pool failure: the unit is compiled below
        // with the same backend, without repeating what Cargo already saw.
        relay.rerun_after_pool();
    }
    let mut direct_flags = job.dress.flags.clone();
    if let Some(direct_z) = resolve_direct_zthreads(
        job.handoff,
        compile_line,
        job.base_env,
        job.plugin_unit,
        active_units,
        host_logical_cpus(),
    ) {
        let steered = cold_sched
            .and_then(|s| s.zthreads)
            .filter(|_| {
                job.base_env.text(inject::RUSTC_THREADS_ENV).is_none()
                    && job.base_env.text(names::CPU_FRONTEND).is_none()
            })
            .unwrap_or(direct_z);
        set_injected_zthreads(&mut direct_flags, wide_threads.map_or(steered, |w| w.max(steered)));
    }
    let lower_offpath = cold_sched.is_some_and(|s| s.lower_priority);
    if let Some(res) = inflight_client::run_direct_plugin_compile(job, compile_line, words, &direct_flags, route, env, relay, cold_sched, depot, key, started, handed_off_rmeta) {
        return res;
    }
    let record = crate::hotedit::analysis::prepare(job, &mut direct_flags);
    let line = CompileLine { programs: job.programs, words, extra: &direct_flags, extra_os: &job.dress.os_flags, cwd: None };
    let outcome = spawn_compiler_with_priority(&line, env, relay, None, lower_offpath);
    if outcome.succeeded() && let Some(path) = record {
        crate::hotedit::analysis::record_unit(job, &direct_flags, &path);
    }
    (outcome, false)
}

fn drive_unit(split: &ProgramWords, line: &RustcLine, handoff: &Handoff, env: &ConductorEnv) -> i32 {
    let voice = Voice::for_stderr();
    let cwd = std::env::current_dir().unwrap_or_default();
    let rustc = split.programs.last().cloned().unwrap_or_default();
    let pinned = env.get(names::RUSTC).is_some_and(|r| Path::new(r) == rustc);
    let rustc_id = route::resolve_rustc_id(handoff, env, pinned);
    let krate = line.crate_name.clone().unwrap_or_else(|| "unknown".to_string());
    let depot = if handoff.bypass || rustc_id.is_none() { None } else { Depot::from_handoff() };
    let target = unit_target(handoff, line).to_string();
    let place = UnitPlace { target: &target, host_side: host_side(handoff, line) };
    let mut plugin_unit = rustc_id.is_some() && pick_backend(handoff, line, &place).is_ok();
    let roots = UnitRoots::gather(handoff, env, &rustc);
    let relocation = plan_relocation(handoff, line, env, &roots);
    let rustc_id_text = rustc_id.clone().unwrap_or_default();

    let veto_file = if plugin_unit {
        veto_area(depot.as_ref()).map(|area| veto::veto_file(&area, &rustc_id_text, &handoff.engine_id, &marker_identity(line, env, &relocation, &target)))
    } else {
        None
    };
    if let Some(reason) = veto_file.as_deref().and_then(veto::read_veto) {
        let opt_in = veto::is_opt_in_fallback_reason(&reason);
        if !opt_in || handoff.fallback.allows_unsupported() {
            if handoff.strict || handoff.fallback.forbids_all() {
                let refused = if handoff.strict {
                    lines::fallback_refused(&lines::crate_in_ticks(&krate), &reason)
                } else {
                    lines::fallback_refused_forbid(&lines::crate_in_ticks(&krate), &reason)
                };
                voice.say_error(&refused);
                journal(&JournalEntry::Fail { krate: &krate, reason: &reason });
                return 1;
            }
            plugin_unit = false;
            journal(&JournalEntry::Llvm { krate: &krate, reason: &reason });
        }
    }
    let macro_note = if plugin_unit && place.host_side {
        line.out_dir.as_deref().map(|dir| {
            let home = macronote::profile_home(&cwd.join(dir));
            macronote::macro_note_file(&home, &krate, &rustc_id_text, &marker_identity(line, env, &relocation, &target))
        })
    } else {
        None
    };
    let mut macro_retry = false;
    if let Some(note) = macro_note.as_deref().and_then(macronote::read_macro_note) {
        if note.engine == handoff.engine_id {
            let opt_in = veto::is_opt_in_fallback_reason(&note.reason);
            if !opt_in || handoff.fallback.allows_unsupported() {
                if handoff.strict || handoff.fallback.forbids_all() {
                    let refused = if handoff.strict {
                        lines::fallback_refused(&lines::crate_in_ticks(&krate), &note.reason)
                    } else {
                        lines::fallback_refused_forbid(&lines::crate_in_ticks(&krate), &note.reason)
                    };
                    voice.say_error(&refused);
                    journal(&JournalEntry::Fail { krate: &krate, reason: &note.reason });
                    return 1;
                }
                plugin_unit = false;
                journal(&JournalEntry::HostMacro { what: "note", krate: &krate });
            }
        } else {
            macro_retry = true;
            journal(&JournalEntry::HostMacro { what: "retry", krate: &krate });
        }
    }
    let engine = if plugin_unit { handoff.engine_id.clone() } else { LLVM_ENGINE.to_string() };
    let timings_tag = env.present_value(names::TIMINGS_LOG).map(|_| format!("{}-{}", std::process::id(), crate::session::epoch_micros()));
    let inputs = DressInputs {
        handoff,
        line,
        place: &place,
        plugin_unit,
        relocation: &relocation,
        timings_tag: timings_tag.as_deref(),
    };
    let dress = dress_unit(&inputs, env);
    let mut route = choose_route(handoff, line, depot.is_some());
    let job = UnitJob {
        handoff,
        line,
        programs: &split.programs,
        cwd,
        base_env: env,
        dress,
        relocation,
        krate,
        engine,
        rustc_id: rustc_id_text,
        target: target.clone(),
        plugin_unit,
    };
    // Pending .rlib IDs matter for promotion too. A stale ID from a
    // previous build is equivalent to a missing one. Skip flushing when the
    // linker is redirected (uncacheable executables never key against deps),
    // and for non-linking dev-cutoff units only flush when a sibling `.wz-iface`
    // sidecar actually exists (so cold registry crates without `.wz-iface` never
    // stall downstream libraries behind the whole `ShelfWorker` queue).
    // Non-Whizzler linking units with `.rlib` externs wait for in-flight `.rlib`s before spawning.
    if !job.plugin_unit
        && job.line.links_artifact()
        && let Err(err) = inflight_client::wait_extern_rlibs_if_needed(env, line)
    {
        voice.error(&err, None);
        return 101;
    }
    let depot_empty_at_start = env.get(names::DEPOT_EMPTY).is_some();
    let extern_rlib_pending =
        job.plugin_unit && job.line.links_artifact() && inflight_client::any_extern_rlib_pending(env, line, &job.cwd);
    let links_depot_unit = route == UnitRoute::Depot && job.line.links_artifact() && !job.dress.redirected && !extern_rlib_pending;
    let needs_dev_cutoff_wzids = depot_route::dev_cutoff_keying_eligible(&job);
    if depot.is_some()
        && !depot_empty_at_start
        && (links_depot_unit || needs_dev_cutoff_wzids)
        && let Some(sock) = env.present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        && line.externs.iter().any(|(_, path)| {
            path.as_deref().is_some_and(|p| {
                if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib")) {
                    return false;
                }
                let rlib_abs = job.cwd.join(p);
                let has_iface_sidecar = || {
                    wzid::iface_sidecar_path(&rlib_abs.with_extension("rmeta")).is_file()
                };
                match wzid::read_wzid(&rlib_abs) {
                    None => links_depot_unit || has_iface_sidecar(),
                    // Linking units need complete transitive unit IDs, so a pipelined
                    // pending recipe still warrants a flush; non-linking dev-cutoff units
                    // only wait when a sibling `.wz-iface` sidecar can actually populate `iface`.
                    Some(id) => {
                        id.pending.is_some()
                            && (links_depot_unit || (id.iface.is_none() && has_iface_sidecar()))
                    }
                }
            })
        })
    {
        crate::frontdesk::shelf_worker::flush_pending(Path::new(sock));
    }
    let promoted_incremental = route == UnitRoute::Direct
        && depot.is_some()
        && depot_route::can_promote_incremental_to_depot(&job);
    if promoted_incremental {
        route = UnitRoute::Depot;
    }
    let backend = job.backend_name();
    let tag = timings_tag.unwrap_or_default();
    let start_us = crate::session::epoch_micros();

    let uses_proc_macro_extern = line.externs.iter().any(|(_, path)| {
        path.as_deref().is_some_and(|p| {
            Path::new(p)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dylib") || ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dll"))
        })
    });
    let impure_note = if uses_proc_macro_extern {
        line.out_dir.as_deref().map(|dir| {
            let home = macronote::profile_home(&job.cwd.join(dir));
            macronote::impure_note_file(
                &home,
                &job.krate,
                &job.rustc_id,
                &marker_identity(line, env, &job.relocation, &job.target),
            )
        })
    } else {
        None
    };
    let isolated_impure = impure_note.as_deref().and_then(macronote::read_impure_note);

    let defer_key_until_post_link = (extern_rlib_pending || (depot_empty_at_start && job.line.links_artifact()))
        && route == UnitRoute::Depot
        && depot.is_some()
        && !job.dress.redirected;
    let key = match (route, depot.as_ref()) {
        (UnitRoute::Depot, Some(_)) if defer_key_until_post_link => None,
        (UnitRoute::Depot, Some(_)) if isolated_impure.is_some() => {
            if let Some(note) = &isolated_impure {
                say_explain(
                    &job,
                    lines::explain_depot(&job.krate, &format!("isolated impure proc-macro consumer ({})", note.reason)),
                );
            }
            None
        }
        (UnitRoute::Depot, Some(_)) => match key_unit(&job) {
            Ok(key) => Some(key),
            Err(why) => {
                say_explain(&job, lines::explain_depot(&job.krate, &format!("uncacheable ({why})")));
                None
            }
        },
        _ => None,
    };
    if !depot_empty_at_start
        && let (Some(depot), Some(key)) = (depot.as_ref(), key.as_ref())
    {
        let restoring = Instant::now();
        if let Some(found) = seek_hit(depot, key, &job) {
            match restore_hit(depot, &found, &job) {
                Ok(restored) => {
                    say_explain(&job, lines::explain_route(&job.krate, backend, route.label(), ""));
                    say_explain(&job, lines::explain_depot(&job.krate, "hit"));
                    let (unit, complete, pending) = resolve_link_unit_or_pending(&job, key, &found.spot.variant);
                    let restored_iface = restored_unit_iface(&job, &restored.outputs);
                    record_output_ids_with_pending(&restored.outputs, unit.as_ref(), complete, restored_iface.as_ref(), pending.as_ref());
                    let settled_depinfo = restored
                        .depinfo
                        .as_ref()
                        .map(|(path, text)| postunit::settle_depinfo(&job, path, text));
                    let mut relay = DiagRelay::new(false);
                    for piece in restored.stderr.split_inclusive(|b| *b == b'\n') {
                        relay.stderr_line(piece);
                    }
                    if !restored.stdout.is_empty() {
                        relay.stdout_bytes(&restored.stdout);
                    }
                    journal(&JournalEntry::Hit {
                        krate: &job.krate,
                        bytes: restored.bytes,
                        ms: restoring.elapsed().as_millis() as u64,
                        method: restored.method,
                    });
                    postunit::shim_build_script(&job, Some(depot.root()));
                    let paths: Vec<PathBuf> = restored
                        .outputs
                        .iter()
                        .map(|(p, _)| p.clone())
                        .filter(|p| !wzid::is_iface_sidecar(p))
                        .collect();
                    // Purge any stale `.whizzler-testgraph` left on disk from an earlier
                    // commit/profile so restored test binaries fail closed to full suite.
                    for p in &paths {
                        let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::testgraph_path(p));
                        let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::sidecar_testgraph_path(p));
                    }
                    postunit::note_for_hotedit(&job, &paths, settled_depinfo.as_deref());
                    postunit::clock_unit(&job, start_us, true, route.label(), &tag);
                    return 0;
                }
                Err(why) => say_explain(&job, lines::explain_depot(&job.krate, &format!("restore failed ({why}), compiling"))),
            }
        }
    }

    // A promoted unit with a valid baseline can keep Cargo's incremental
    // arguments and try the direct rlib delta after a depot miss.
    let keep_direct_delta = promoted_incremental
        && job.plugin_unit
        && crate::hotedit::rlib_has_valid_delta_baseline(job.line, &job.cwd);
    let compile_route = if keep_direct_delta { UnitRoute::Direct } else { route };
    let strip_inc = promoted_incremental && !keep_direct_delta;
    // Even a full fallback with incremental arguments must stay out of the depot,
    // except a standalone-published archive rebuilt from the clean cold base.
    let standalone_key = keep_direct_delta.then(|| key.clone()).flatten();
    let key = key.filter(|_| !keep_direct_delta);

    // Acquire priority-ordered compute seat BEFORE registering active unit or taking a
    // SeatBoard slot so Spine crates jump ahead of queued Leaves without FIFO inversion.
    let unit_rank = inflight_client::lookup_unit_rank(env, line, &job.krate);
    let priority_seat = inflight_client::acquire_priority_seat(env, line, unit_rank);
    let coord_dir = resolve_coord_dir(env);
    let active_guard = coord_dir.as_deref().and_then(crate::budget::register_active_unit);
    let active_units = coord_dir.as_deref().map(crate::budget::active_unit_count).unwrap_or(1);
    let seat_wait = if priority_seat.is_some()
        && (unit_rank.is_some_and(|r| r.tier == crate::budget::critpath::CritPathTier::Spine)
            || line.yields_exe()
            || line.makes_macro_lib())
    {
        Duration::ZERO
    } else {
        SEAT_WAIT_LIMIT
    };
    let seat = crate::budget::take_seat(env, seat_wait);
    let cold_sched = inflight_client::resolve_cold_sched(env, line, unit_rank, host_logical_cpus(), active_units);
    let mut child_env = job.dress.env.clone();
    if let Some(tag) = cold_sched.and_then(inflight_client::ColdSchedDecision::spine_unit_tag) {
        child_env.set(names::SPINE_UNIT, tag);
    }
    if let Some(seat) = &seat {
        seat.pass_to_child(&mut child_env);
    }
    let started = SystemTime::now();
    // Always capture stderr for linking units when lazy `.rlib`s may be active so LLVM fallback
    // link failures against `__wz_deferred_` stubs trigger eager recovery even when uncached.
    let capture_diag =
        key.is_some() || job.plugin_unit || (job.line.links_artifact() && !job.handoff.lazy_libs_off);
    // Unlink any pre-existing read-only or hard-linked depot outputs (such as `0o555`
    // proc-macro `.dylib`s / `build_script_*` executables or `0o444` `ext4` `.rlib`/`.rmeta`/`.a`
    // hard links) before rustc runs so it neither fails with `EACCES` nor writes through a hard
    // link into the depot.
    unlink_readonly_or_hardlinked_outputs(job.line, &job.cwd);
    if let Some(rmeta) = expected_rmeta_path(job.line, &job.cwd) {
        let _ = std::fs::remove_file(wzid::iface_sidecar_path(&rmeta));
    }
    if !job.plugin_unit || matches!(job.dress.env.text(names::DELTA), Some("0" | "refresh")) {
        purge_stale_testgraph_for_line(job.line, &job.cwd);
    }
    let stripped_line = strip_inc.then(|| strip_incremental_line(job.line));
    let compile_line = stripped_line.as_ref().unwrap_or(job.line);
    let stripped_rest = strip_inc.then(|| strip_incremental_args(&split.rest));
    let compile_args = stripped_rest.as_deref().unwrap_or(&split.rest);
    let (outcome, pooled, published_rmeta) = match run_compile(&job, compile_line, compile_args, compile_route, &child_env, capture_diag, active_units, cold_sched, depot.as_ref(), key.as_ref(), started) {
        CompileRunOutcome::HandedOff => {
            drop(seat);
            drop(active_guard);
            drop(priority_seat);
            inflight_client::finish_handed_off_unit(&job, line, start_us, compile_route.label(), &tag);
            return 0;
        }
        CompileRunOutcome::Done(o, p, r) => (o, p, r),
    };
    drop(seat);
    drop(active_guard);
    drop(priority_seat);
    say_explain(&job, lines::explain_route(&job.krate, backend, compile_route.label(), if pooled { " (pool)" } else { "" }));
    if let Some(err) = &outcome.spawn_error {
        voice.say_error(&lines::rustc_spawn_failed(&split.programs[0], err));
        return 1;
    }
    if !outcome.succeeded() {
        report_failure(&job, &outcome, veto_file.as_deref(), macro_note.as_deref(), &place);
        postunit::clock_unit(&job, start_us, false, compile_route.label(), &tag);
        return outcome.exit;
    }
    if macro_retry && let Some(note) = macro_note.as_deref() && macronote::drop_macro_note(note) {
        journal(&JournalEntry::HostMacro { what: "clear", krate: &job.krate });
    }
    let key = if defer_key_until_post_link {
        let needs_wzid_flush = line.externs.iter().any(|(_, path)| {
            path.as_deref().is_some_and(|p| {
                p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib"))
                    && wzid::read_wzid(&job.cwd.join(p)).is_none_or(|id| id.pending.is_some())
            })
        });
        if needs_wzid_flush
            && let Some(sock) = env.present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        {
            crate::frontdesk::shelf_worker::flush_pending(Path::new(sock));
        }
        key_unit(&job).ok()
    } else {
        key
    };

    let depinfo_path = line.depinfo_path();
    let depinfo_text = depinfo_path.as_deref().and_then(|p| std::fs::read_to_string(p).ok());
    let mut produced: Vec<PathBuf> = Vec::new();
    if let (Some(depot), Some(key)) = (depot.as_ref(), key.as_ref()) {
        let mut stored = false;
        let mut bytes = 0;
        let harvested = (|| -> Result<(), String> {
            let text = depinfo_text.as_deref().ok_or("the dep-info file is missing")?;
            let path = depinfo_path.as_deref().ok_or("no dep-info")?;
            produced = reap_outputs(&job, started)?;
            let (iface_sidecar, unit_iface) = match compiled_unit_iface(&job, &produced) {
                Some((sidecar, iface)) => (Some(sidecar), Some(iface)),
                None => (None, None),
            };
            // Off-path cold/warm shelving: defer level-2 `.rs` hashing (`gather_variant`),
            // transitive link-unit resolution, depot ingestion, and post-unlink `.wzid`
            // stamping into `ShelfWorker` so `rustcwrap` returns to Cargo immediately.
            if depot_route::can_async_shelve_deferred(
                &job,
                &produced,
                outcome.stdout.is_empty(),
                uses_proc_macro_extern,
            ) && !(active_units <= 2 && job.line.links_artifact())
                && let Some(total_len) = depot_route::try_async_shelve_deferred(
                    depot,
                    &job,
                    key,
                    started,
                    path,
                    text,
                    &outcome.stderr,
                    &outcome.stdout,
                    &produced,
                    iface_sidecar.as_deref(),
                    unit_iface.as_ref(),
                    published_rmeta.as_ref(),
                    outcome.millis,
                )?
            {
                stored = true;
                bytes = total_len;
                return Ok(());
            }
            let variant = gather_variant(&job, text, Some(started))?;
            let variant_key = variant.key();
            if uses_proc_macro_extern
                && let Some(out_dir) = job.line.out_dir.as_deref()
            {
                let (out_hashes, _) = raw_ids(&produced);
                let rel_hashes: Vec<(String, whizzler_depot::HexKey)> = out_hashes
                    .iter()
                    .filter_map(|(p, k)| {
                        let rel = p.strip_prefix(out_dir).ok()?.to_str()?.replace('\\', "/");
                        Some((rel, *k))
                    })
                    .collect();
                if let Some((reason, churn)) = macronote::detect_impure_macro_behavior(
                    depot,
                    &key.primary,
                    &variant_key,
                    true,
                    &rel_hashes,
                ) {
                    if let Some(note_path) = impure_note.as_deref() {
                        macronote::write_impure_note(note_path, &reason, churn);
                    }
                    say_explain(
                        &job,
                        lines::explain_depot(&job.krate, &format!("auto-isolated impure proc-macro ({reason})")),
                    );
                    let (unit, complete, pending) = resolve_link_unit_or_pending(&job, key, &variant_key);
                    record_output_ids_with_pending(&out_hashes, unit.as_ref(), complete, unit_iface.as_ref(), pending.as_ref());
                    return Ok(());
                }
            }
            let mut shelve_outputs = produced.clone();
            if let Some(sidecar) = &iface_sidecar {
                shelve_outputs.push(sidecar.clone());
            }
            let harvest = Harvest {
                key,
                variant: &variant,
                depinfo_path: path,
                depinfo_text: text,
                stderr: &outcome.stderr,
                stdout: &outcome.stdout,
                outputs: &shelve_outputs,
                compile_ms: outcome.millis,
            };
            let (unit, complete, pending) = resolve_link_unit_or_pending(&job, key, &variant_key);
            if depot_route::can_async_shelve(&job, &harvest)
                // Async .rlib IDs inherit their interface via matching complete
                // unit IDs; deferred pipelined link units write `wzid 3` synchronously.
                && pending.is_none()
                && (complete || unit_iface.is_none())
                && !(active_units <= 2 && job.line.links_artifact())
            {
                // Synchronously hash & write `.wzid` ONLY for tiny `.rmeta` outputs (needed
                // immediately by pipelined downstream libraries). Defer heavy `.rlib` hashing
                // and `.rlib.wzid` writes to the shelf worker so `.rlib` is hashed ONCE off
                // the critical path; linking units flush the shelf worker if a `.rlib.wzid`
                // has not landed yet.
                let (sync_wzids, deferred_wzids): (Vec<PathBuf>, Vec<PathBuf>) = produced
                    .iter()
                    .cloned()
                    .partition(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta")));
                let (rmeta_ids, _) = raw_ids(&sync_wzids);
                record_output_ids(&rmeta_ids, unit.as_ref(), complete, unit_iface.as_ref());
                let total_len: u64 = produced
                    .iter()
                    .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
                    .sum();
                match depot_route::try_async_shelve(
                    depot,
                    &job,
                    &harvest,
                    unit.as_ref(),
                    complete,
                    &deferred_wzids,
                ) {
                    Ok(true) => {
                        stored = true;
                        bytes = total_len;
                        return Ok(());
                    }
                    Ok(false) => {
                        // Fall through to synchronous single-pass shelving + remaining `.wzid`s.
                        match shelve_unit(depot, &job, &harvest) {
                            Ok(Some(shelved)) => {
                                stored = true;
                                bytes = shelved.bytes;
                                record_output_ids(&shelved.identities, unit.as_ref(), complete, unit_iface.as_ref());
                            }
                            Ok(None) => {
                                let (ids, harvested_bytes) = raw_ids(&deferred_wzids);
                                record_output_ids(&ids, unit.as_ref(), complete, unit_iface.as_ref());
                                bytes = harvested_bytes;
                            }
                            Err(why) => {
                                say_explain(&job, lines::explain_depot(&job.krate, &format!("not stored ({why})")));
                                let (ids, harvested_bytes) = raw_ids(&deferred_wzids);
                                record_output_ids(&ids, unit.as_ref(), complete, unit_iface.as_ref());
                                bytes = harvested_bytes;
                            }
                        }
                        return Ok(());
                    }
                    Err(why) => {
                        say_explain(&job, lines::explain_depot(&job.krate, &format!("not stored ({why})")));
                        let (ids, harvested_bytes) = raw_ids(&deferred_wzids);
                        record_output_ids(&ids, unit.as_ref(), complete, unit_iface.as_ref());
                        bytes = harvested_bytes;
                        return Ok(());
                    }
                }
            }
            let stored_ids = shelve_unit(depot, &job, &harvest);
            let (ids, harvested_bytes) = match stored_ids {
                Ok(Some(shelved)) => {
                    stored = true;
                    (shelved.identities, shelved.bytes)
                }
                Ok(None) => raw_ids(&produced),
                Err(why) => {
                    say_explain(&job, lines::explain_depot(&job.krate, &format!("not stored ({why})")));
                    raw_ids(&produced)
                }
            };
            bytes = harvested_bytes;
            record_output_ids_with_pending(&ids, unit.as_ref(), complete, unit_iface.as_ref(), pending.as_ref());
            Ok(())
        })();
        if let Err(why) = harvested {
            say_explain(&job, lines::explain_depot(&job.krate, &format!("not stored ({why})")));
        } else if stored {
            say_explain(&job, lines::explain_depot(&job.krate, "miss, stored"));
        }
        journal(&JournalEntry::Miss { krate: &job.krate, bytes, ms: outcome.millis, stored });
    } else if outcome.standalone_published
        && let (Some(depot), Some(key)) = (depot.as_ref(), standalone_key.as_ref())
        && let (Some(path), Some(text)) = (depinfo_path.as_deref(), depinfo_text.as_deref())
    {
        if let Ok(variant) = gather_variant(&job, text, Some(started)) {
            let mut outputs = Vec::with_capacity(3);
            if let Some(rlib) = job.line.rlib_target().map(|p| resolve_path(&job.cwd, &p)).filter(|p| p.is_file()) {
                outputs.push(rlib);
            }
            if let Some(rmeta) = expected_rmeta_path(job.line, &job.cwd).filter(|p| p.is_file()) {
                outputs.push(rmeta);
            }
            if outputs.len() == 2 {
                let (iface_sidecar, _) = match compiled_unit_iface(&job, &outputs) {
                    Some((sidecar, iface)) => (Some(sidecar), Some(iface)),
                    None => (None, None),
                };
                if let Some(sidecar) = iface_sidecar {
                    outputs.push(sidecar);
                }
                let variant_key = variant.key();
                let (unit, complete, _) = resolve_link_unit_or_pending(&job, key, &variant_key);
                let harvest = Harvest {
                    key,
                    variant: &variant,
                    depinfo_path: path,
                    depinfo_text: text,
                    stderr: &outcome.stderr,
                    stdout: &outcome.stdout,
                    outputs: &outputs,
                    compile_ms: outcome.millis,
                };
                let _ = crate::rustcwrap::staged_shelve::try_detached_shelve(
                    depot,
                    &job,
                    &harvest,
                    unit.as_ref(),
                    complete,
                );
            }
        }
    } else if job.plugin_unit
        && depot_route::dev_cutoff_keying_eligible(&job)
        && job.dress.flags.iter().any(|f| f == inject::DEV_EARLY_CUTOFF_FLAG)
        && let Some(rmeta) = expected_rmeta_path(job.line, &job.cwd)
        && rmeta.is_file()
        && let Some(iface) = wzid::read_iface_sidecar(&rmeta)
    {
        let mut direct_outputs = vec![rmeta];
        if let Some(rlib) = job.line.rlib_target().map(|p| resolve_path(&job.cwd, &p)).filter(|p| p.is_file()) {
            direct_outputs.push(rlib);
        }
        let (ids, _) = raw_ids(&direct_outputs);
        record_output_ids(&ids, None, false, Some(&iface));
    }
    let settled_depinfo = match (depinfo_path.as_deref(), depinfo_text.as_deref()) {
        (Some(path), Some(text)) => Some(postunit::settle_depinfo(&job, path, text)),
        _ => None,
    };
    postunit::shim_build_script(&job, depot.as_ref().map(Depot::root));
    postunit::note_for_hotedit(&job, &produced, settled_depinfo.as_deref());
    postunit::clock_unit(&job, start_us, false, compile_route.label(), &tag);
    outcome.exit
}

fn expected_rmeta_path(line: &RustcLine, cwd: &Path) -> Option<PathBuf> {
    if let Some(explicit) = line.emits.iter().find_map(|e| e.strip_prefix("metadata=")) {
        return Some(resolve_path(cwd, Path::new(explicit)));
    }
    if !line.only_rlib() {
        return None;
    }
    let out_dir = line.out_dir.as_deref()?;
    let stem = line.artifact_stem()?;
    Some(resolve_path(cwd, out_dir).join(format!("lib{stem}.rmeta")))
}

fn purge_stale_testgraph_for_line(line: &RustcLine, cwd: &Path) {
    let remove_pair = |exe: &Path| {
        let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::testgraph_path(exe));
        let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::sidecar_testgraph_path(exe));
    };
    if let Some(out_file) = line.out_file.as_deref() {
        remove_pair(&resolve_path(cwd, out_file));
    }
    if let (Some(out_dir), Some(stem)) = (line.out_dir.as_deref(), line.artifact_stem()) {
        let abs_out = resolve_path(cwd, out_dir);
        remove_pair(&abs_out.join(&stem));
        if !std::env::consts::EXE_SUFFIX.is_empty() {
            remove_pair(&abs_out.join(format!("{stem}{}", std::env::consts::EXE_SUFFIX)));
        }
    }
}

fn compiled_unit_iface(job: &UnitJob<'_>, outputs: &[PathBuf]) -> Option<(PathBuf, whizzler_depot::HexKey)> {
    if !job.plugin_unit
        || !depot_route::dev_cutoff_keying_eligible(job)
        || !job.dress.flags.iter().any(|f| f == inject::DEV_EARLY_CUTOFF_FLAG)
    {
        return None;
    }
    for path in outputs {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta"))
            && let Some(iface) = wzid::read_iface_sidecar(path)
        {
            return Some((wzid::iface_sidecar_path(path), iface));
        }
    }
    None
}

fn strip_incremental_args(args: &[OsString]) -> Vec<OsString> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let s = args[i].to_string_lossy();
        if matches!(s.as_ref(), "-C" | "--codegen")
            && args
                .get(i + 1)
                .is_some_and(|v| v.to_string_lossy().starts_with("incremental="))
        {
            i += 2;
            continue;
        }
        if s.starts_with("-Cincremental=") || s.starts_with("--codegen=incremental=") {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn strip_incremental_line(line: &RustcLine) -> RustcLine {
    let mut stripped = line.clone();
    let mut words = Vec::with_capacity(line.words.len());
    let mut i = 0usize;
    while i < line.words.len() {
        let w = &line.words[i];
        if matches!(w.as_str(), "-C" | "--codegen")
            && line.words.get(i + 1).is_some_and(|v| v.starts_with("incremental="))
        {
            i += 2;
            continue;
        }
        if w.starts_with("-Cincremental=") || w.starts_with("--codegen=incremental=") {
            i += 1;
            continue;
        }
        words.push(w.clone());
        i += 1;
    }
    stripped.words = words;
    stripped.codegen.retain(|(k, _)| k != "incremental");
    stripped
}

fn restored_unit_iface(
    job: &UnitJob<'_>,
    outputs: &[(PathBuf, whizzler_depot::HexKey)],
) -> Option<whizzler_depot::HexKey> {
    let mut found = None;
    for (path, _) in outputs {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta")) {
            let sidecar = wzid::iface_sidecar_path(path);
            let sidecar_restored = outputs.iter().any(|(p, _)| p == &sidecar);
            if !sidecar_restored {
                // Purge any stale `<rmeta>.wz-iface` left from an earlier build so a
                // restored non-cutoff unit never poisons downstream depot keys.
                let _ = std::fs::remove_file(&sidecar);
                continue;
            }
            if depot_route::dev_cutoff_keying_eligible(job)
                && found.is_none()
                && let Some(iface) = wzid::read_iface_sidecar(path)
            {
                found = Some(iface);
            }
        }
    }
    found
}

fn record_output_ids(
    outputs: &[(PathBuf, whizzler_depot::HexKey)],
    unit: Option<&whizzler_depot::HexKey>,
    complete: bool,
    iface: Option<&whizzler_depot::HexKey>,
) {
    record_output_ids_with_pending(outputs, unit, complete, iface, None);
}

fn record_output_ids_with_pending(
    outputs: &[(PathBuf, whizzler_depot::HexKey)],
    unit: Option<&whizzler_depot::HexKey>,
    complete: bool,
    iface: Option<&whizzler_depot::HexKey>,
    pending: Option<&wzid::PendingLinkUnit>,
) {
    for (path, sha) in outputs {
        if wzid::is_iface_sidecar(path) {
            continue;
        }
        let is_lib = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("rmeta") || e.eq_ignore_ascii_case("rlib"));
        if is_lib && (iface.is_some() || pending.is_some()) {
            wzid::write_wzid_with_pending(path, sha, unit, complete, iface, pending);
        } else {
            wzid::write_wzid(path, sha, unit, complete);
        }
    }
}

fn resolve_path(cwd: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() { path.to_path_buf() } else { cwd.join(path) }
}

fn is_readonly_or_shared_frozen(path: &Path, meta: &std::fs::Metadata, leaf: &std::ffi::OsStr) -> bool {
    if meta.permissions().readonly() {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (meta.mode() & 0o200) == 0 {
            return true;
        }
    }
    (whizzler_depot::frozen_exec_leaf(leaf) || whizzler_depot::readonly_dep_leaf(leaf))
        && whizzler_depot::hard_link_count(path).is_some_and(|n| n > 1)
}

fn unlink_if_protected_output(path: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return };
    if !meta.is_file() {
        return;
    }
    let leaf = path.file_name().unwrap_or_default();
    if !is_readonly_or_shared_frozen(path, &meta, leaf) {
        return;
    }
    // Unlink the directory entry rather than chmod'ing in place so a hard-linked depot
    // object keeps its immutable mode and contents intact.
    let _ = whizzler_depot::unlink_readonly_preserving_links(path);
}

/// Removes any pre-existing read-only or hard-linked frozen output belonging to `line`
/// before `rustc` runs (GitHub issue #22). Writable `.rlib`/`.rmeta` baselines used by
/// delta compilation are never touched.
fn unlink_readonly_or_hardlinked_outputs(line: &RustcLine, cwd: &Path) {
    if let Some(out_file) = line.out_file.as_deref() {
        unlink_if_protected_output(&resolve_path(cwd, out_file));
    }
    let (Some(out_dir), Some(stem)) = (line.out_dir.as_deref(), line.artifact_stem()) else {
        return;
    };
    let dir = resolve_path(cwd, out_dir);
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    let lib_stem = format!("lib{stem}");
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else { continue };
        let ours = [stem.as_str(), lib_stem.as_str()]
            .iter()
            .any(|s| name.strip_prefix(s).is_some_and(|rest| rest.is_empty() || rest.starts_with('.')));
        if !ours
            || name.ends_with(".d")
            || name.ends_with(".wzid")
            || name.ends_with(wzid::IFACE_SIDECAR_SUFFIX)
            || name.ends_with(".whizzler-abi")
            || name.ends_with(".whizzler-inputs")
            || name.ends_with(".whizzler-testgraph")
            || name.contains(".whizzler-native")
            || name.ends_with(".wz-inner")
            || name.ends_with(".wz-shim")
            || name.starts_with(".wz~")
        {
            continue;
        }
        unlink_if_protected_output(&entry.path());
    }
}

fn raw_ids(paths: &[PathBuf]) -> (Vec<(PathBuf, whizzler_depot::HexKey)>, u64) {
    let mut ids = Vec::with_capacity(paths.len());
    let mut bytes = 0u64;
    for p in paths {
        if let Ok((sha, len)) = depot_route::digest_file_process_memoized(p) {
            ids.push((p.clone(), sha));
            bytes += len;
        }
    }
    (ids, bytes)
}

/// §2.4 step 9: a plugin failure writes an LLVM-only marker (or refuses in strict mode).
/// When an LLVM link fails against a lazy `.rlib` carrying `__wz_deferred_` stubs,
/// journals `JournalEntry::Eager` so the front end retries cleanly with `WHIZZLER_LAZY_LIBS=0`.
fn report_failure(job: &UnitJob<'_>, outcome: &CompileVerdict, veto_file: Option<&Path>, macro_note: Option<&Path>, place: &UnitPlace<'_>) {
    if !job.plugin_unit {
        if job.line.links_artifact()
            && !job.handoff.lazy_libs_off
            && failed_link_references_lazy_rlib(job, &outcome.stderr)
        {
            journal(&JournalEntry::Eager { krate: &job.krate });
        }
        return;
    }
    let reason = match veto::backend_failure_with_policy(
        Some(outcome.exit),
        outcome.signalled,
        &outcome.stderr,
        job.handoff.fallback,
    ) {
        Some(reason) => reason,
        None => {
            if !job.handoff.strict && !job.handoff.fallback.forbids_all() {
                let stderr_text = String::from_utf8_lossy(&outcome.stderr);
                if let Some(opt_in_reason) = veto::detect_whizzler_backend_error(&stderr_text)
                    && !stderr_text.contains("WHIZZLER_FALLBACK=llvm")
                {
                    Voice::for_stderr().say_note(&lines::fallback_opt_in_hint(&job.krate, opt_in_reason));
                }
            }
            return;
        }
    };
    if job.handoff.strict || job.handoff.fallback.forbids_all() {
        let refused = if job.handoff.strict {
            lines::fallback_refused(&lines::crate_in_ticks(&job.krate), reason)
        } else {
            lines::fallback_refused_forbid(&lines::crate_in_ticks(&job.krate), reason)
        };
        Voice::for_stderr().say_error(&refused);
        journal(&JournalEntry::Fail { krate: &job.krate, reason });
        return;
    }
    if place.host_side {
        if let Some(note) = macro_note {
            macronote::write_macro_note(note, &job.handoff.engine_id, reason);
        }
        journal(&JournalEntry::HostMacro { what: "fallback", krate: &job.krate });
        return;
    }
    if let Some(file) = veto_file {
        veto::write_veto(file, &job.krate, reason);
    }
    journal(&JournalEntry::Fail { krate: &job.krate, reason });
    // A linking artifact falling back to LLVM cannot link against lazy Whizzler `.rlib`s
    // carrying `__wz_deferred_` stubs; request eager rebuilds on the same retry.
    if job.line.links_artifact() && !job.handoff.lazy_libs_off && has_lazy_rlib_dependency(job) {
        journal(&JournalEntry::Eager { krate: &job.krate });
    }
}

fn failed_link_references_lazy_rlib(job: &UnitJob<'_>, stderr: &[u8]) -> bool {
    let prefix = wz_runtime::DEFERRED_SYMBOL_PREFIX.as_bytes();
    if stderr.windows(prefix.len()).any(|w| w == prefix) {
        return true;
    }
    let text = String::from_utf8_lossy(stderr);
    let is_link_failure = [
        "linking with",
        "LNK2001",
        "LNK2019",
        "LNK2005",
        "LNK1120",
        "undefined reference",
        "Undefined symbols",
        "symbol(s) not found",
    ]
    .iter()
    .any(|marker| text.contains(marker));
    if !is_link_failure {
        return false;
    }
    has_lazy_rlib_dependency(job)
}

/// Returns `true` if any direct `--extern` `.rlib` or transitive `.rlib` in a build `-L`
/// dependency search directory contains a Whizzler deferred-codegen stub symbol.
fn has_lazy_rlib_dependency(job: &UnitJob<'_>) -> bool {
    let prefix = wz_runtime::DEFERRED_SYMBOL_PREFIX.as_bytes();
    let mut seen = std::collections::HashSet::new();
    for (_, path_opt) in &job.line.externs {
        let Some(path) = path_opt else { continue };
        let abs = job.cwd.join(path);
        if !is_rlib_path(&abs) || !seen.insert(abs.clone()) {
            continue;
        }
        if file_contains_bytes(&abs, prefix) {
            return true;
        }
    }
    for (kind, dir) in &job.line.search {
        if !matches!(kind.as_str(), "dependency" | "crate" | "all") {
            continue;
        }
        let abs_dir = job.cwd.join(dir);
        if is_sysroot_rustlib_dir(&abs_dir) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&abs_dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if !is_rlib_path(&path) || !seen.insert(path.clone()) {
                continue;
            }
            if file_contains_bytes(&path, prefix) {
                return true;
            }
        }
    }
    false
}

fn is_rlib_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib"))
}

fn is_sysroot_rustlib_dir(dir: &Path) -> bool {
    let comps: Vec<&std::ffi::OsStr> = dir.components().map(|c| c.as_os_str()).collect();
    comps.len() >= 3
        && comps[comps.len() - 1] == "lib"
        && comps[comps.len() - 3] == "rustlib"
}

fn file_contains_bytes(path: &Path, needle: &[u8]) -> bool {
    use std::io::Read;
    if needle.is_empty() {
        return true;
    }
    let Ok(mut file) = std::fs::File::open(path) else { return false };
    let overlap = needle.len() - 1;
    let mut buf = vec![0u8; 64 * 1024 + overlap];
    let mut carry = 0usize;
    loop {
        let Ok(n) = file.read(&mut buf[carry..]) else { return false };
        if n == 0 {
            return false;
        }
        let total = carry + n;
        if buf[..total].windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        if total > overlap {
            buf.copy_within(total - overlap..total, 0);
            carry = overlap;
        } else {
            carry = total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_names_follow_stable_unit_identity_only() {
        let line = |s: &str| read_rustc_line(s.split_whitespace().map(str::to_string).collect()).unwrap();
        let none = UnitRelocation::default();
        let env = |dir: &str| {
            let mut env = ConductorEnv::default();
            env.set(names::CARGO_PKG_NAME, "mylib");
            env.set(PKG_VERSION_VAR, "0.1.0");
            env.set(names::CARGO_MANIFEST_DIR, dir);
            env
        };
        let here = env("/w/mylib");
        // Cold (CARGO_INCREMENTAL=0) and warm builds: other metadata, extra-filename,
        // --extern paths, out dirs, incremental and reporting options.
        let warm = line("--crate-name m m.rs --crate-type proc-macro -C metadata=1 -C extra-filename=-1 --extern dep=/t/debug/deps/libdep-1.rlib --out-dir /t/debug/deps -C incremental=/t/debug/incremental --error-format=json -Zthreads=8 --remap-path-prefix /w=/x");
        let cold = line("--crate-name m m.rs --crate-type proc-macro -C metadata=2 -C extra-filename=-2 --extern dep=/t/debug/deps/libdep-2.rlib --out-dir=/u/debug/deps --error-format json");
        let host = "aarch64-apple-darwin";
        assert_eq!(marker_identity(&warm, &here, &none, host), marker_identity(&cold, &here, &none, host));
        assert_eq!(
            marker_identity(&cold, &here, &none, host),
            ["package=mylib", "version=0.1.0", "source=/w/mylib", "crate=m", "types=proc-macro", "target=aarch64-apple-darwin"]
        );
        assert_ne!(marker_identity(&cold, &here, &none, host), marker_identity(&cold, &here, &none, "x86_64-unknown-linux-gnu"));
        assert_ne!(marker_identity(&cold, &here, &none, host), marker_identity(&cold, &env("/w/other"), &none, host));
        assert_ne!(marker_identity(&cold, &here, &none, host), marker_identity(&line("--crate-name m m.rs --crate-type lib"), &here, &none, host));
    }

    #[test]
    fn v2_engine_allows_llvm_fallback_unless_strict_is_set() {
        let dir = crate::chores::burrow::scratch_den("v2-fallback");
        let line = read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into(), "--crate-type".into(), "lib".into()]).unwrap();
        let place = UnitPlace { target: "aarch64-apple-darwin", host_side: false };
        let crash = CompileVerdict {
            exit: 101,
            signalled: false,
            stderr: b"thread 'rustc' panicked at 'internal compiler error'".to_vec(),
            stdout: Vec::new(),
            millis: 1,
            spawn_error: None,
            standalone_published: false,
        };
        let env_relaxed = ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into())]);
        let h_relaxed = read_handoff(&env_relaxed).unwrap();
        let veto_relaxed = dir.join("relaxed.veto");
        let job_relaxed = UnitJob {
            handoff: &h_relaxed,
            line: &line,
            programs: &[],
            cwd: dir.clone(),
            base_env: &env_relaxed,
            dress: UnitDress::default(),
            relocation: UnitRelocation::default(),
            krate: "demo".into(),
            engine: "whizzler-v2:ab".into(),
            rustc_id: "r1".into(),
            target: "aarch64-apple-darwin".into(),
            plugin_unit: true,
        };
        report_failure(&job_relaxed, &crash, Some(&veto_relaxed), None, &place);
        assert!(veto_relaxed.is_file(), "default v2 build must record veto for LLVM fallback when strict is unset");

        let env_strict = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into()),
            (names::STRICT.into(), "1".into()),
        ]);
        let h_strict = read_handoff(&env_strict).unwrap();
        let veto_strict = dir.join("strict.veto");
        let job_strict = UnitJob { handoff: &h_strict, base_env: &env_strict, ..job_relaxed };
        report_failure(&job_strict, &crash, Some(&veto_strict), None, &place);
        assert!(!veto_strict.exists(), "strict v2 build must refuse LLVM fallback and write no veto");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_cold_pool_routes_bursts_tails_tiny_leaves_and_overrides() {
        let line = |s: &str| read_rustc_line(s.split_whitespace().map(str::to_string).collect()).unwrap();
        let tiny_leaf = line("--crate-name bitflags src/lib.rs --crate-type lib");
        let heavy_tail = line(
            "--crate-name aws_sdk_s3 src/lib.rs --crate-type lib \
             --extern a=a.rlib --extern b=b.rlib --extern c=c.rlib --extern d=d.rlib",
        );
        let bin_with_dep = line("--crate-name app src/main.rs --crate-type bin --extern dep=dep.rlib");
        let release_unit = line("--crate-name helix src/lib.rs --crate-type lib -C opt-level=3");

        // Warm builds always allow the pool regardless of active count or externs.
        let warm = ConductorEnv::seeded_with([]);
        assert!(!should_skip_pool_for_cold(&warm, &heavy_tail, 1));
        assert!(!should_skip_pool_for_cold(&warm, &release_unit, 1));

        // Cold debug builds on non-Linux hosts: wide bursts (`active >= 5`) route to the hybrid cold pool.
        let cold = ConductorEnv::seeded_with([(names::TREE_COLD.into(), "1".into())]);
        assert!(!should_skip_pool_for_cold_on(&cold, &heavy_tail, 5, false));
        assert!(!should_skip_pool_for_cold_on(&cold, &heavy_tail, 12, false));
        assert!(!should_skip_pool_for_cold_on(&cold, &bin_with_dep, 5, false));

        // Cold debug builds on Linux bypass the cold pool by default for `-O0` units
        // (avoiding cold Zygote stall & berth caps) while honoring explicit overrides.
        assert!(should_skip_pool_for_cold_on(&cold, &heavy_tail, 8, true));
        assert!(should_skip_pool_for_cold_on(&cold, &tiny_leaf, 8, true));
        assert!(should_skip_pool_for_cold_on(&cold, &bin_with_dep, 8, true));

        // Cold debug narrow neck & tails (`active <= 4`): heavy crates (`extern >= 2`) bypass
        // the pool for wide direct `-Zthreads`.
        assert!(should_skip_pool_for_cold_on(&cold, &heavy_tail, 1, false));
        assert!(should_skip_pool_for_cold_on(&cold, &heavy_tail, 2, false));
        assert!(should_skip_pool_for_cold_on(&cold, &heavy_tail, 4, false));
        assert!(should_skip_pool_for_cold_on(&cold, &bin_with_dep, 1, false));

        // Cold debug tiny leaf crates (`extern_count < 2`, e.g. `bitflags`) reuse the warm pool on non-Linux.
        assert!(!should_skip_pool_for_cold_on(&cold, &tiny_leaf, 1, false));
        assert!(!should_skip_pool_for_cold_on(&cold, &tiny_leaf, 2, false));
        assert!(!should_skip_pool_for_cold_on(&cold, &tiny_leaf, 4, false));

        // Dev-tier `[profile.dev.package.*] opt-level = 3` crates stay in the live Zygote pool
        // (`mimalloc` + warm `RmetaCache`/mono cache), while release/unknown-tier opt units skip it.
        let cold_dev = ConductorEnv::seeded_with([
            (names::TREE_COLD.into(), "1".into()),
            (names::GEN_TIER.into(), "dev".into()),
        ]);
        assert!(!should_skip_pool_for_cold_on(&cold_dev, &release_unit, 8, false));
        assert!(!should_skip_pool_for_cold_on(&cold_dev, &release_unit, 8, true));
        assert!(should_skip_pool_for_cold_on(&cold, &release_unit, 8, false));
        assert!(should_skip_pool_for_cold_on(&cold, &release_unit, 1, false));

        // Tail units with user-pinned `-Zthreads=N` cannot boost threads via direct `rustc`,
        // so they stay in the warm Zygote pool on non-Linux hosts instead of paying cold `rustc` startup.
        let pinned_tail = line(
            "--crate-name nsh_cli src/main.rs --crate-type bin -Zthreads=3 --extern a=a.rlib --extern b=b.rlib",
        );
        assert!(!should_skip_pool_for_cold_on(&cold_dev, &pinned_tail, 1, false));

        // Explicit `WHIZZLER_POOL_COLD=0` disables cold pooling even for wide bursts & tiny leaves.
        let cold_opt_out = ConductorEnv::seeded_with([
            (names::TREE_FRESH.into(), "1".into()),
            (names::POOL_COLD.into(), "0".into()),
        ]);
        assert!(should_skip_pool_for_cold(&cold_opt_out, &heavy_tail, 8));
        assert!(should_skip_pool_for_cold(&cold_opt_out, &tiny_leaf, 1));

        // Explicit `WHIZZLER_POOL_COLD=1`, `WHIZZLER_POOL_SIZE`, or `WHIZZLER_POOL_WORKERS` force cold pooling.
        for forced_pair in [
            (names::POOL_COLD, "1"),
            (names::POOL_SIZE, "4"),
            (crate::pool::berth::POOL_WORKERS_ENV, "8"),
        ] {
            let env = ConductorEnv::seeded_with([
                (names::TREE_COLD.into(), "1".into()),
                (forced_pair.0.into(), forced_pair.1.into()),
            ]);
            assert!(!should_skip_pool_for_cold(&env, &heavy_tail, 1), "override {forced_pair:?}");
            assert!(!should_skip_pool_for_cold(&env, &release_unit, 1), "override {forced_pair:?}");
        }
    }

    #[test]
    fn metadata_probe_detection_handles_out_dir_pkgless_and_preserves_check_builds() {
        let parse = |s: &str| read_rustc_line(s.split_whitespace().map(str::to_string).collect()).unwrap();
        let cwd = Path::new("/w/pkg");
        let with_pkg = ConductorEnv::seeded_with([
            (names::CARGO_PKG_NAME.into(), "anyhow".into()),
            (names::OUT_DIR.into(), "/t/build/anyhow-1/out".into()),
        ]);
        let pkgless = ConductorEnv::seeded_with([]);

        assert!(is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --emit=metadata --out-dir /t/build/anyhow-1/out /t/build/anyhow-1/out/probe.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --emit=metadata /t/build/anyhow-1/out/probe.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(is_build_script_metadata_probe(
            &parse("--crate-name proc_macro2 --crate-type lib --emit=dep-info,metadata --out-dir /t/build/anyhow-1/out/probe src/probe/span.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --emit=metadata probe.rs"),
            &pkgless,
            cwd,
        ));
        assert!(!is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --emit=dep-info,metadata --out-dir /t/deps probe.rs"),
            &pkgless,
            cwd,
        ));
        // Component-wise OUT_DIR check, cargo check/clippy (`dep-info`), unrelated out-dir, and linking builds stay on `drive_unit`.
        assert!(!is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --emit=metadata --out-dir /t/build/anyhow-1/out_extra probe.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(!is_build_script_metadata_probe(
            &parse("--crate-name anyhow --crate-type lib --emit=dep-info,metadata --out-dir /t/deps src/lib.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(!is_build_script_metadata_probe(
            &parse("--crate-name anyhow --crate-type lib --emit=metadata --out-dir /t/deps src/lib.rs"),
            &with_pkg,
            cwd,
        ));
        assert!(!is_build_script_metadata_probe(
            &parse("--crate-name probe --crate-type lib --out-dir /t/build/anyhow-1/out /t/build/anyhow-1/out/probe.rs"),
            &with_pkg,
            cwd,
        ));

        let plugin_env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:aa".into()),
            ("__WHIZZLER_GEN_DYLIB".into(), "/p/plugin".into()),
            ("__WHIZZLER_TC_HOST".into(), "aarch64-apple-darwin".into()),
            ("__WHIZZLER_GEN_MACRO_EPOCH".into(), "1".into()),
        ]);
        let h = read_handoff(&plugin_env).unwrap();
        let meta_line = parse("--crate-name probe --crate-type lib --emit=metadata --out-dir /t/out /t/out/probe.rs");
        let place = UnitPlace { target: unit_target(&h, &meta_line), host_side: host_side(&h, &meta_line) };
        assert_eq!(pick_backend(&h, &meta_line, &place), Err(crate::rustcwrap::backend_choice::LlvmWhy::NoLink));
    }

    #[test]
    fn lazy_rlib_detection_covers_direct_transitive_chunk_boundary_and_skips_sysroot() {
        let dir = crate::chores::burrow::scratch_den("lazy-rlib-scan");
        let deps_dir = dir.join("deps");
        let sysroot_dir = dir.join("lib").join("rustlib").join("aarch64-apple-darwin").join("lib");
        std::fs::create_dir_all(&deps_dir).unwrap();
        std::fs::create_dir_all(&sysroot_dir).unwrap();

        let eager_rlib = deps_dir.join("libeager.rlib");
        std::fs::write(&eager_rlib, b"normal native object bytes").unwrap();

        // Write a transitive `.rlib` whose `__wz_deferred_` marker straddles the 64 KiB read chunk boundary.
        let transitive_lazy = deps_dir.join("libtransitive.rlib");
        let mut payload = vec![b'x'; 64 * 1024 - 4];
        payload.extend_from_slice(wz_runtime::DEFERRED_SYMBOL_PREFIX.as_bytes());
        payload.extend_from_slice(b"dep_b_cgu0");
        std::fs::write(&transitive_lazy, &payload).unwrap();

        // A fake lazy marker under `<sysroot>/lib/rustlib/<triple>/lib` must be ignored.
        std::fs::write(sysroot_dir.join("libstd.rlib"), wz_runtime::DEFERRED_SYMBOL_PREFIX.as_bytes()).unwrap();

        let env = ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into())]);
        let handoff = read_handoff(&env).unwrap();
        fn make_job<'a>(handoff: &'a Handoff, env: &'a ConductorEnv, dir: &Path, line: &'a RustcLine) -> UnitJob<'a> {
            UnitJob {
                handoff,
                line,
                programs: &[],
                cwd: dir.to_path_buf(),
                base_env: env,
                dress: UnitDress::default(),
                relocation: UnitRelocation::default(),
                krate: "app".into(),
                engine: "llvm".into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            }
        }

        let only_sysroot = read_rustc_line(vec![
            "--crate-name".into(), "app".into(), "src/main.rs".into(),
            "--crate-type".into(), "bin".into(),
            "--extern".into(), format!("eager={}", eager_rlib.display()),
            "-L".into(), format!("dependency={}", sysroot_dir.display()),
        ])
        .unwrap();
        assert!(
            !has_lazy_rlib_dependency(&make_job(&handoff, &env, &dir, &only_sysroot)),
            "sysroot rustlib dirs must be skipped"
        );

        let transitive_line = read_rustc_line(vec![
            "--crate-name".into(), "app".into(), "src/main.rs".into(),
            "--crate-type".into(), "bin".into(),
            "--extern".into(), format!("eager={}", eager_rlib.display()),
            "-L".into(), format!("dependency={}", deps_dir.display()),
        ])
        .unwrap();
        let job = make_job(&handoff, &env, &dir, &transitive_line);
        assert!(
            has_lazy_rlib_dependency(&job),
            "must detect transitive lazy rlib in -L dependency dir across 64 KiB chunk boundary"
        );
        assert!(
            failed_link_references_lazy_rlib(&job, b"Undefined symbols for architecture arm64:\n  \"__RNvfoo\"\nld: symbol(s) not found"),
            "LLVM link error against transitive lazy rlib must trigger eager detection"
        );
        assert!(
            !failed_link_references_lazy_rlib(&job, b"error[E0308]: mismatched types"),
            "non-link compiler errors must not trigger eager detection"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn issue_22_unlinks_readonly_hardlinked_dylib_and_build_script_without_touching_depot_or_rlib() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::chores::burrow::scratch_den("issue22-unlink");
        let depot_dir = dir.join("depot");
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&depot_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        // Simulate a 0o555 proc-macro dylib hard-linked into the depot.
        let depot_dylib = depot_dir.join("mac_blob");
        std::fs::write(&depot_dylib, b"frozen-dylib-v1").unwrap();
        std::fs::set_permissions(&depot_dylib, std::fs::Permissions::from_mode(0o555)).unwrap();
        let target_dylib = out_dir.join("libmac-abc123.dylib");
        std::fs::hard_link(&depot_dylib, &target_dylib).unwrap();

        // Simulate a 0o555 unshimmed build-script binary hard-linked into the depot.
        let depot_bs = depot_dir.join("bs_blob");
        std::fs::write(&depot_bs, b"frozen-bs-v1").unwrap();
        std::fs::set_permissions(&depot_bs, std::fs::Permissions::from_mode(0o555)).unwrap();
        let target_bs = out_dir.join("build_script_build-def456");
        std::fs::hard_link(&depot_bs, &target_bs).unwrap();

        // Simulate a writable `.rlib` baseline that must be preserved for delta compile.
        let target_rlib = out_dir.join("libmac-abc123.rlib");
        std::fs::write(&target_rlib, b"writable-rlib").unwrap();
        std::fs::set_permissions(&target_rlib, std::fs::Permissions::from_mode(0o644)).unwrap();

        let mac_line = read_rustc_line(vec![
            "--crate-name".into(), "mac".into(), "mac/src/lib.rs".into(),
            "--crate-type".into(), "proc-macro".into(),
            "-C".into(), "extra-filename=-abc123".into(),
            "--out-dir".into(), out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        unlink_readonly_or_hardlinked_outputs(&mac_line, &dir);
        assert!(!target_dylib.exists(), "0o555 hard-linked dylib must be unlinked before rustc runs");
        assert!(target_rlib.exists(), "writable rlib baseline must not be unlinked");
        assert_eq!(std::fs::read(&depot_dylib).unwrap(), b"frozen-dylib-v1");
        assert_eq!(
            std::fs::metadata(&depot_dylib).unwrap().permissions().mode() & 0o777,
            0o555,
            "depot object must remain 0o555 and untouched"
        );

        let bs_line = read_rustc_line(vec![
            "--crate-name".into(), "build_script_build".into(), "build.rs".into(),
            "--crate-type".into(), "bin".into(),
            "-C".into(), "extra-filename=-def456".into(),
            "--out-dir".into(), out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        unlink_readonly_or_hardlinked_outputs(&bs_line, &dir);
        assert!(!target_bs.exists(), "0o555 hard-linked build script must be unlinked before rustc runs");
        assert_eq!(std::fs::read(&depot_bs).unwrap(), b"frozen-bs-v1");
        assert_eq!(std::fs::metadata(&depot_bs).unwrap().permissions().mode() & 0o777, 0o555);

        // Simulate a 0o444 hard-linked `.rlib` and a 0o644 shared `.rmeta` (mid-async-shelve).
        let depot_rlib = depot_dir.join("rlib_blob");
        std::fs::write(&depot_rlib, b"rlib-v1").unwrap();
        std::fs::set_permissions(&depot_rlib, std::fs::Permissions::from_mode(0o444)).unwrap();
        let ro_rlib = out_dir.join("libdep-7777.rlib");
        std::fs::hard_link(&depot_rlib, &ro_rlib).unwrap();

        let shelve_rmeta = depot_dir.join("shelve_rmeta");
        std::fs::write(&shelve_rmeta, b"rmeta-v1").unwrap();
        let shared_rmeta = out_dir.join("libdep-7777.rmeta");
        std::fs::hard_link(&shelve_rmeta, &shared_rmeta).unwrap();

        let dep_line = read_rustc_line(vec![
            "--crate-name".into(), "dep".into(), "dep/src/lib.rs".into(),
            "--crate-type".into(), "rlib".into(),
            "-C".into(), "extra-filename=-7777".into(),
            "--out-dir".into(), out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        unlink_readonly_or_hardlinked_outputs(&dep_line, &dir);
        assert!(!ro_rlib.exists(), "0o444 hard-linked .rlib must be unlinked");
        assert!(!shared_rmeta.exists(), "shared nlink>1 .rmeta must be unlinked");
        assert_eq!(std::fs::read(&depot_rlib).unwrap(), b"rlib-v1");
        assert_eq!(std::fs::read(&shelve_rmeta).unwrap(), b"rmeta-v1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn issue_22_windows_unlinks_readonly_hardlinked_dll_and_build_script_preserving_depot_readonly() {
        let dir = crate::chores::burrow::scratch_den("issue22-win-unlink");
        let depot_dir = dir.join("depot");
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&depot_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        let make_readonly = |p: &Path| {
            let mut perms = std::fs::metadata(p).unwrap().permissions();
            perms.set_readonly(true);
            std::fs::set_permissions(p, perms).unwrap();
        };

        let depot_dll = depot_dir.join("mac_blob");
        std::fs::write(&depot_dll, b"frozen-dll-v1").unwrap();
        make_readonly(&depot_dll);
        let target_dll = out_dir.join("mac-abc123.dll");
        std::fs::hard_link(&depot_dll, &target_dll).unwrap();

        let depot_bs = depot_dir.join("bs_blob");
        std::fs::write(&depot_bs, b"frozen-bs-v1").unwrap();
        make_readonly(&depot_bs);
        let target_bs = out_dir.join("build_script_build-def456.exe");
        std::fs::hard_link(&depot_bs, &target_bs).unwrap();

        let target_rlib = out_dir.join("libmac-abc123.rlib");
        std::fs::write(&target_rlib, b"writable-rlib").unwrap();

        let mac_line = read_rustc_line(vec![
            "--crate-name".into(), "mac".into(), "mac/src/lib.rs".into(),
            "--crate-type".into(), "proc-macro".into(),
            "-C".into(), "extra-filename=-abc123".into(),
            "--out-dir".into(), out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        unlink_readonly_or_hardlinked_outputs(&mac_line, &dir);
        assert!(!target_dll.exists(), "read-only hard-linked proc-macro DLL must be unlinked before rustc runs");
        assert!(target_rlib.exists(), "writable rlib baseline must not be unlinked");
        assert_eq!(std::fs::read(&depot_dll).unwrap(), b"frozen-dll-v1");
        assert!(
            std::fs::metadata(&depot_dll).unwrap().permissions().readonly(),
            "depot bare object must stay read-only after unlinking target hard link"
        );

        let bs_line = read_rustc_line(vec![
            "--crate-name".into(), "build_script_build".into(), "build.rs".into(),
            "--crate-type".into(), "bin".into(),
            "-C".into(), "extra-filename=-def456".into(),
            "--out-dir".into(), out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        unlink_readonly_or_hardlinked_outputs(&bs_line, &dir);
        assert!(!target_bs.exists(), "read-only hard-linked build script must be unlinked before rustc runs");
        assert_eq!(std::fs::read(&depot_bs).unwrap(), b"frozen-bs-v1");
        assert!(
            std::fs::metadata(&depot_bs).unwrap().permissions().readonly(),
            "depot build-script object must stay read-only after unlinking target hard link"
        );

        // Clean up read-only depot fixtures cleanly before remove_dir_all.
        let _ = whizzler_depot::unlink_readonly_preserving_links(&depot_dll);
        let _ = whizzler_depot::unlink_readonly_preserving_links(&depot_bs);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
