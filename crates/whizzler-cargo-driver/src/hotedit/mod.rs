//! Fast edit (§3.10): patch the last build's executables in place, without Cargo, when
//! only `.rs` bodies of 1–4 workspace crates changed.
//!
//! Baselines: the plugin writes a crate's ABI baseline during a full compile that was
//! sent with `delta_rlib`; the binary then records the crate's recipe (with the stamps
//! of every source at that moment) and copies the baseline outputs. A compile that did
//! not refresh the baseline invalidates it. A fast edit compiles each dirty crate as a
//! pruned delta against its baseline and patches a private copy of the pristine base of
//! each executable with every pending delta, so each patch carries all changes since
//! the base. Any doubt means Cargo builds normally.

pub mod leaf;
pub mod modweb;
pub mod recipe;
pub mod state;

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use wz_runtime::conductor::driver_contract::delta_dir_for;
use wz_runtime::conductor::env_registry::flag_is_on;

use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::envplan::names;
use crate::pool::berth::inode_stamp;
use crate::pool::wire::CrewOrder;
use crate::pool::{CrewJob, crew_env, run_job};
use crate::rustcwrap::invocation::{RustcLine, drop_incremental, read_rustc_line};
use modweb::{ModuleWeb, NotDiffable};
use crate::seams::{BuildPlan, ClockLog, ClockRow, CompileAsk, Ctx, DiagSink, HotOutcome, PoolVerdict, RunDirLayout, UnitFacts};
use crate::splice::image::{self, SpliceTicket, GraftVerdict, ImageDir, ImageLinks, drop_sidecars, graft, pending_delta, publish_copy, sidecar};
use crate::toolfacts::cargo_layout::{canonical_clean, path_starts_with};
use crate::voice::lines;
use recipe::{Recipe, SourceStamp, StampCheck, read_depinfo, recordable_env, recipe_path};
use state::{GearRole, HotGear, HotState, delta_dir_has_live_delta, words_without_jobs};

/// Sidecar recording the `(path, inode_stamp)` fingerprint of dirty sources whose
/// fast-edit delta compile / splice already failed, preventing Cargo's subsequent
/// `try_in_cargo_exe_splice` from repeating the exact same failing delta compile + graft.
const SPLICE_SKIP_SUFFIX: &str = "whizzler-splice-skip";

fn splice_skip_fingerprint(files: &[PathBuf]) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let mut sorted: Vec<PathBuf> = files.iter().map(|p| canonical_or_same(p)).collect();
    sorted.sort();
    sorted.dedup();
    let mut h = wz_runtime::conductor::sha256::Sha256::new();
    h.field("wz-splice-skip/1");
    for path in &sorted {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(inode_stamp(path));
    }
    Some(h.hex())
}

fn note_splice_skip(artifact: &Path, files: &[PathBuf]) {
    if let Some(fp) = splice_skip_fingerprint(files) {
        let _ = whizzler_depot::swap_in_owner_note(&sidecar(artifact, SPLICE_SKIP_SUFFIX), fp.as_bytes());
    }
}

fn splice_skip_matches(artifact: &Path, files: &[PathBuf]) -> bool {
    let path = sidecar(artifact, SPLICE_SKIP_SUFFIX);
    let Ok(recorded) = std::fs::read_to_string(&path) else {
        return false;
    };
    let matches = splice_skip_fingerprint(files).as_deref() == Some(recorded.trim());
    if !matches {
        // The user edited the source file again: expire the stale skip sentinel.
        let _ = std::fs::remove_file(&path);
    }
    matches
}

fn clear_splice_skip(artifact: &Path) {
    let _ = std::fs::remove_file(sidecar(artifact, SPLICE_SKIP_SUFFIX));
}

/// True when `meta` shows the file was modified OR its inode metadata (`ctime` on Unix)
/// changed at or after `started`. Checking `ctime` alongside `mtime` prevents a
/// mid-build same-size, same-mtime edit from being misrecorded as clean.
fn meta_changed_at_or_after(meta: &std::fs::Metadata, started: SystemTime) -> bool {
    let modified_after = meta.modified().map_or(true, |m| m >= started);
    #[cfg(unix)]
    {
        if modified_after {
            return true;
        }
        use std::os::unix::fs::MetadataExt;
        if let (Ok(secs), Ok(nsecs)) = (u64::try_from(meta.ctime()), u32::try_from(meta.ctime_nsec())) {
            let ctime = std::time::UNIX_EPOCH + std::time::Duration::new(secs, nsecs);
            return ctime >= started;
        }
        false
    }
    #[cfg(not(unix))]
    {
        modified_after
    }
}

/// At most this many crates may be dirty (exactly one on the x86-64 leaf path).
pub const DIRTY_CRATE_LIMIT_COUNT: usize = 4;

/// Internal handoff env set on workspace `--test` harness compiles so the patch-linker
/// marks the resulting `SpliceTicket` as a harness (no `<P>/<name>` uplift copy).
pub const SPLICE_HARNESS_ENV: &str = "__WHIZZLER_SPLICE_HARNESS";

/// Prefix on `SpliceTicket.target` identifying a test harness binary whose output
/// (`deps/<crate>-<hash>` or Cargo 1.102+ `build/*/*/out/<name>`) is already final.
pub const HARNESS_TARGET_PREFIX: &str = "test:";

/// Human-readable target name for diagnostics (strips any internal harness prefix).
fn display_ticket_target(target: Option<&str>) -> &str {
    let Some(t) = target else { return "" };
    t.strip_prefix(HARNESS_TARGET_PREFIX).unwrap_or(t)
}

/// How fast edit patches on a host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchRoute {
    /// The patch-linker hosts: Apple Silicon and Windows x86-64.
    Splice,
    /// x86-64 Linux and macOS: one executable, leaf functions only.
    Leaf,
}

pub fn patch_route(triple: &str) -> Option<PatchRoute> {
    match triple {
        "aarch64-apple-darwin" | "x86_64-pc-windows-msvc" => Some(PatchRoute::Splice),
        "x86_64-unknown-linux-gnu" | "x86_64-apple-darwin" => Some(PatchRoute::Leaf),
        _ => None,
    }
}

/// A pool request after the baseline policy (see [`shape_request`]).
pub struct ShapedRequest {
    pub args: Vec<String>,
    pub env: ConductorEnv,
    pub delta_rlib: Option<PathBuf>,
}

/// The unit's absolute output paths and workspace facts, when fast edit tracks it.
struct TrackedUnit {
    line: RustcLine,
    artifact: PathBuf,
    exe: bool,
}

/// A dev, target-side unit of a workspace member, built into the yard on a host where
/// fast edit works.
fn tracked_unit(args: &[String], cwd: &Path, env: &ConductorEnv) -> Option<TrackedUnit> {
    let line = read_rustc_line(args.to_vec())?;
    if line.is_setup_script() || line.makes_macro_lib() || line.opt_level().is_some_and(|o| o != "0") || line.asks_only() {
        return None;
    }
    let host = env.text(names::TC_HOST)?;
    let target = line.target.as_deref().unwrap_or(host);
    patch_route(target)?;
    if target != host {
        return None;
    }
    let top = env.present_value(names::TREE_TOP).map(PathBuf::from)?;
    let home = env.present_value(names::CARGO_MANIFEST_DIR).map(PathBuf::from)?;
    let cargo_home = env.present_value(names::CARGO_HOME).map(PathBuf::from);
    if !path_starts_with(&home, &top) || cargo_home.is_some_and(|c| path_starts_with(&home, &c)) {
        return None;
    }
    let yard = env.present_value(names::TREE_YARD).map(PathBuf::from)?;
    let out_dir = cwd.join(line.out_dir.as_ref()?);
    if !path_starts_with(&out_dir, &yard) {
        return None;
    }
    if let Some(rlib) = line.rlib_target() {
        return Some(TrackedUnit { artifact: cwd.join(rlib), exe: false, line });
    }
    if line.yields_exe() && line.links_artifact() {
        let stem = line.artifact_stem()?;
        let artifact = out_dir.join(format!("{stem}{}", std::env::consts::EXE_SUFFIX));
        return Some(TrackedUnit { artifact, exe: true, line });
    }
    None
}


/// The baseline policy for a pool compile from the rustc wrapper:
/// - a workspace rlib always sends `delta_rlib`, so a full compile writes a baseline;
///   cold builds (`TREE_FRESH`) do not re-inject `-Cincremental` (avoiding rustc
///   dep-graph hashing/writes on a 0%-hit cold build while `hotedit::attempt` still
///   fast-patches via zero-Cargo delta compile), while warm incremental compiles keep
///   Cargo's `-Cincremental`;
/// - an executable always gets a fresh baseline (its old one is removed first, so the
///   plugin never stops early and skips the link); when its snapshot came from a cold
///   compile and a dependency has a live delta, Cargo's incremental flag is dropped so
///   its objects match the snapshot (§3.10);
/// - `WHIZZLER_DELTA=0` never sends `delta_rlib`.
pub fn shape_request(ask: &CompileAsk<'_>) -> ShapedRequest {
    let mut shaped = ShapedRequest { args: ask.args.to_vec(), env: ask.env.clone(), delta_rlib: ask.delta_rlib.map(Path::to_path_buf) };
    if !ask.changed_files.is_empty() {
        return shaped;
    }
    if ask.env.text(names::DELTA) == Some("0") {
        shaped.delta_rlib = None;
        return shaped;
    }
    let Some(unit) = tracked_unit(ask.args, ask.cwd, ask.env) else { return shaped };
    let incremental = unit.line.incremental();
    let cold = (ask.env.get(names::TREE_FRESH).is_some() || ask.env.get(names::TREE_COLD).is_some()) && !incremental;
    if !unit.exe {
        if cold || incremental {
            let missing_base_copy = sidecar(&unit.artifact, "whizzler-abi").is_file()
                && !unit.artifact.is_file()
                && (!sidecar(&unit.artifact, "whizzler-base-rlib").is_file()
                    || (unit.line.emits.iter().any(|e| e == "metadata")
                        && !unit.artifact.with_extension("rmeta").is_file()
                        && !sidecar(&unit.artifact, "whizzler-base-rmeta").is_file()));
            if missing_base_copy || baseline_inputs_moved(&unit.artifact, ask.args, ask.env) {
                // The plugin compares code with the baseline's; an input that is not a
                // source file (an `env!` value, a build script's `--cfg`) can change
                // constants and items without any edited file, a restored baseline may
                // lack `.whizzler-base-{rlib,rmeta}` needed by `settle_delta_hit`, or a
                // fast-edit delta for these exact sources already failed. Compile in full.
                forget_baseline(&unit.artifact, false);
            }
            shaped.delta_rlib = Some(unit.artifact);
        }
        return shaped;
    }
    let _ = std::fs::remove_file(sidecar(&unit.artifact, "whizzler-abi"));
    shaped.delta_rlib = Some(unit.artifact.clone());
    if unit.line.test_harness {
        shaped.env.set(SPLICE_HARNESS_ENV, "1");
    } else {
        shaped.env.remove(SPLICE_HARNESS_ENV);
    }
    let snapshot_cold = ImageLinks::read(&ImageDir::of(&unit.artifact)).is_some_and(|links| {
        links.cold_compile && links.rlibs.iter().any(|r| image::live_delta(&r.path).is_some())
    });
    if incremental && snapshot_cold {
        shaped.args = drop_incremental(&shaped.args);
    }
    if !incremental || snapshot_cold {
        shaped.env.set(names::SPLICE_COLD, "1");
    } else {
        shaped.env.remove(names::SPLICE_COLD);
    }
    shaped
}

/// Records one successful plugin unit for the next fast edit.
pub fn note_unit(facts: &UnitFacts<'_>) {
    let served = crate::pool::last_served();
    if !served.as_ref().is_some_and(|s| s.exit == 0 && s.delta_hit) {
        record_unit_activity(UnitActivity::Full);
    }
    let Some(unit) = tracked_unit(facts.args, facts.cwd, facts.env) else { return };
    match served {
        Some(served) if served.exit == 0 && served.delta_rlib.as_deref() == Some(unit.artifact.as_path()) => {
            if served.delta_hit {
                return;
            }
            if record_baseline(facts, &unit, served.started).is_none() {
                forget_baseline(&unit.artifact, unit.exe);
            }
        }
        _ => forget_baseline(&unit.artifact, unit.exe),
    }
}

/// Whether a unit's inputs differ from those its baseline was compiled with in a way the
/// plugin's per-file diff does not handle: the `# env-dep:` values rustc recorded, the
/// `--cfg` flags, or any file its dep-info lists, changed or gone, that is not a module
/// file the plugin diffs (`include!`, `include_str!`, `include_bytes!`, a tracked
/// proc-macro read, a file that defines macros).
fn baseline_inputs_moved(artifact: &Path, args: &[String], env: &ConductorEnv) -> bool {
    let started = crate::session::epoch_micros();
    let Some(recipe) = Recipe::read(&recipe_path(artifact)) else { return false };
    let moved_now = match recipe_changed_and_check(&recipe, args, env) {
        Err(()) => true,
        Ok(changed) => !changed.is_empty() && splice_skip_matches(artifact, &changed),
    };
    clock_inputs(&recipe.krate, started);
    moved_now
}

/// A `whizzler timeline` row for the time spent checking a unit's inputs: phase `inputs`.
fn clock_inputs(krate: &str, start_us: u64) {
    if let Some(log) = crate::seams::ClockLog::read_from_env() {
        log.append(&crate::seams::ClockRow::Phase { krate, phase: "inputs", start_us, end_us: crate::session::epoch_micros() });
    }
}

/// Single-pass check of `recipe`'s inputs, `env_deps`, and `--cfg` flags using real
/// `has_live_delta` detection and baseline macro-definition digests.
/// Returns `Err(())` if any non-diffable input, `env_dep`, or `--cfg` moved; otherwise
/// returns `Ok(changed_diffable_files)`.
fn recipe_changed_and_check(recipe: &Recipe, args: &[String], env: &ConductorEnv) -> Result<Vec<PathBuf>, ()> {
    let delta_dir = delta_dir_for(&recipe.rlib);
    let mut live_delta_cache: Option<bool> = None;
    let moved: Vec<PathBuf> = recipe
        .base_stamps
        .iter()
        .filter(|(path, then)| {
            !then.matches_allowing_revert(path, || {
                *live_delta_cache.get_or_insert_with(|| delta_dir_has_live_delta(&delta_dir))
            })
        })
        .map(|(path, _)| path.clone())
        .collect();
    if !moved.is_empty() {
        let web = module_web_of(recipe);
        if moved.iter().any(|path| {
            let macro_hash = recipe.macro_hashes.get(path).copied();
            web.as_ref().is_none_or(|w| w.diffable_with_baseline(path, macro_hash).is_err())
        }) {
            return Err(());
        }
    }
    let cfgs = |words: &[String]| {
        let mut found: Vec<String> = Vec::new();
        let mut words = words.iter();
        while let Some(word) = words.next() {
            if word == "--cfg" {
                found.extend(words.next().cloned());
            } else if let Some(value) = word.strip_prefix("--cfg=") {
                found.push(value.to_string());
            }
        }
        found.sort();
        found
    };
    if recipe.env_deps.iter().any(|(name, was)| env.get(name).map(|v| v.to_string_lossy().into_owned()) != *was)
        || cfgs(&recipe.argv) != cfgs(args)
    {
        return Err(());
    }
    Ok(moved)
}

#[cfg(test)]
#[allow(dead_code)]
fn recipe_inputs_moved(recipe: &Recipe, args: &[String], env: &ConductorEnv) -> bool {
    recipe_changed_and_check(recipe, args, env).is_err()
}

/// rustc's record of a recorded crate's baseline inputs (written by the plugin).
fn module_web_of(recipe: &Recipe) -> Option<ModuleWeb> {
    ModuleWeb::of_baseline(&recipe.rlib)
}

/// A compile that did not refresh the baseline makes the old one unusable.
fn forget_baseline(artifact: &Path, exe: bool) {
    drop_sidecars(artifact);
    clear_splice_skip(artifact);
    let _ = std::fs::remove_file(recipe_path(artifact));
    if exe && leaf::leaf_host() {
        leaf::forget_snapshot(artifact);
    }
}

fn hash_source_file(path: &Path, meta: &std::fs::Metadata) -> Option<[u8; 32]> {
    // Only reuse the in-process (dev, ino, len, mtime, ctime) digest memo for quiesced
    // files so files just hashed by `gather_variant` aren't re-read and re-hashed, while
    // never inserting unquiesced files into cross-process memos.
    if whizzler_depot::has_quiesced(meta, SystemTime::now()) {
        match crate::rustcwrap::depot_route::digest_file_process_memoized(path) {
            Ok((sha, _)) => return Some(sha.digest()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(_) => {}
        }
    }
    // Unquiesced edits and symlinked source files hash directly from disk (`digest_file_process_memoized` uses `O_NOFOLLOW`).
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = wz_runtime::conductor::sha256::Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finish())
}

fn stamp_fields_from_meta(meta: &std::fs::Metadata, modified: SystemTime) -> Option<(u64, u128, u64, u64, u128)> {
    let len = meta.len();
    let mod_ns = modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    #[cfg(unix)]
    let (dev, ino, ctime_ns) = {
        use std::os::unix::fs::MetadataExt;
        let secs = u128::try_from(meta.ctime()).unwrap_or(0);
        let nsecs = u128::try_from(meta.ctime_nsec()).unwrap_or(0);
        (meta.dev(), meta.ino(), secs.saturating_mul(1_000_000_000).saturating_add(nsecs))
    };
    #[cfg(not(unix))]
    let (dev, ino, ctime_ns) = (0u64, 0u64, 0u128);
    Some((len, mod_ns, dev, ino, ctime_ns))
}

/// Builds a [`SourceStamp`] from an already-fetched `std::fs::Metadata` and `modified`
/// time so callers checking mtime avoid a redundant `stat` syscall. When `prior` matches
/// all Unix inode fields and already carries a `content_hash`, reuses it without re-reading.
fn source_stamp_from_meta(
    path: &Path,
    meta: &std::fs::Metadata,
    modified: SystemTime,
    prior: Option<SourceStamp>,
) -> Option<SourceStamp> {
    let (len, mod_ns, dev, ino, ctime_ns) = stamp_fields_from_meta(meta, modified)?;
    if let Some(prev) = prior {
        let has_inode_meta = prev.dev != 0 || prev.ino != 0 || prev.ctime_ns != 0;
        if has_inode_meta
            && len == prev.len
            && mod_ns == prev.mod_ns
            && dev == prev.dev
            && ino == prev.ino
            && ctime_ns == prev.ctime_ns
            && prev.content_hash.is_some()
        {
            return Some(prev);
        }
    }
    let content_hash = hash_source_file(path, meta);
    Some(SourceStamp { len, mod_ns, dev, ino, ctime_ns, content_hash })
}

/// Computes `(SourceStamp, macro_definitions_digest)` for `record_baseline`.
/// `.rs` inputs are read once into memory so SHA-256 and `modweb::macro_definitions_digest`
/// share the same bytes (matching raw-byte hashing even for non-UTF-8 `.rs` files).
/// Non-`.rs` inputs keep `source_stamp_from_meta` and its in-process memo fast-path.
fn source_stamp_and_macro_digest(
    path: &Path,
    meta: &std::fs::Metadata,
    modified: SystemTime,
) -> Option<(SourceStamp, Option<u64>)> {
    if !path.extension().is_some_and(|e| e == "rs") {
        let stamp = source_stamp_from_meta(path, meta, modified, None)?;
        return Some((stamp, None));
    }
    let (len, mod_ns, dev, ino, ctime_ns) = stamp_fields_from_meta(meta, modified)?;
    let (content_hash, macro_digest) = match std::fs::read(path) {
        Ok(bytes) => {
            let mut hasher = wz_runtime::conductor::sha256::Sha256::new();
            hasher.update(&bytes);
            let content_hash = Some(hasher.finish());
            let macro_digest = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|src| modweb::macro_definitions_digest(src).ok().flatten());
            (content_hash, macro_digest)
        }
        Err(_) => (None, None),
    };
    Some((SourceStamp { len, mod_ns, dev, ino, ctime_ns, content_hash }, macro_digest))
}

/// Records one unit's baseline recipe after its full compile finishes.
fn record_baseline(facts: &UnitFacts<'_>, unit: &TrackedUnit, started: SystemTime) -> Option<()> {
    let abi = sidecar(&unit.artifact, "whizzler-abi");
    let abi_stamp = inode_stamp(&abi);
    (abi_stamp != "missing").then_some(())?;
    let depinfo_path = facts.depinfo.map(|d| facts.cwd.join(d))?;
    let owned_text;
    let text = match facts.depinfo_text {
        Some(t) => t,
        None => {
            owned_text = std::fs::read_to_string(&depinfo_path).ok()?;
            &owned_text
        }
    };
    let (inputs, env_deps) = read_depinfo(text);
    let mut base_stamps = std::collections::BTreeMap::new();
    let mut macro_hashes = std::collections::BTreeMap::new();
    for input in inputs {
        let path = facts.cwd.join(&input);
        let meta = std::fs::metadata(&path).ok()?;
        let modified = meta.modified().ok()?;
        // A source saved during the compile may not be what the baseline saw.
        if modified > started {
            return None;
        }
        let (stamp, macro_digest) = source_stamp_and_macro_digest(&path, &meta, modified)?;
        if let Some(digest) = macro_digest {
            macro_hashes.insert(path.clone(), digest);
        }
        base_stamps.insert(path, stamp);
    }
    if !unit.exe {
        copy_baseline_outputs(&unit.artifact, Some(&depinfo_path))?;
    }
    let recipe = Recipe {
        rlib: unit.artifact.clone(),
        depinfo: Some(depinfo_path),
        cwd: facts.cwd.to_path_buf(),
        rustc: facts.rustc.to_path_buf(),
        argv: facts.args.to_vec(),
        envs: recordable_env(facts.env),
        pkg_home: facts.pkg_home.map(Path::to_path_buf),
        tree_top: facts.tree_top.map(Path::to_path_buf),
        setup_print: facts.setup_print.to_string(),
        base_stamps,
        krate: facts.crate_name.to_string(),
        exe: unit.exe,
        rlib_stamp: inode_stamp(&unit.artifact),
        abi_stamp,
        env_deps,
        macro_hashes,
    };
    recipe.write().ok()?;
    clear_splice_skip(&unit.artifact);
    if unit.exe && leaf::leaf_host() {
        leaf::keep_snapshot(&unit.artifact, &unit.line, facts);
    }
    Some(())
}

/// `.whizzler-base-{rlib,rmeta,d}`: copies of the outputs the baseline describes.
fn copy_baseline_outputs(rlib: &Path, depinfo: Option<&Path>) -> Option<()> {
    let rmeta = rlib.with_extension("rmeta");
    let pairs = [(Some(rlib.to_path_buf()), "whizzler-base-rlib"), (rmeta.is_file().then_some(rmeta), "whizzler-base-rmeta"), (depinfo.map(Path::to_path_buf), "whizzler-base-d")];
    for (source, suffix) in pairs {
        let Some(source) = source else { continue };
        let dest = sidecar(rlib, suffix);
        whizzler_depot::mint_owner_dirs(dest.parent()?).ok()?;
        publish_copy(&source, &dest).ok()?;
    }
    Some(())
}

/// After a delta hit the compiler stopped before writing the rlib, and Cargo may have
/// emptied the unit's output directory first: put the baseline outputs back. Their
/// time is the delta's, so the delta stays live and Cargo sees fresh outputs.
/// Returns `true` when all expected `.rlib`/`.rmeta` outputs exist on disk afterward;
/// returns `false` (and drops the stale baseline) if a required output could not be
/// restored, so the caller can fall back to a clean full compile.
pub fn settle_delta_hit(artifact: &Path, args: &[String]) -> bool {
    if artifact.extension().is_none_or(|e| e != "rlib") {
        return true;
    }
    let emits_metadata = read_rustc_line(args.to_vec())
        .is_some_and(|line| line.emits.iter().any(|e| e == "metadata"));
    let stamp_time = std::fs::metadata(image::delta_sidecars(artifact).object)
        .and_then(|m| m.modified())
        .unwrap_or_else(|_| SystemTime::now());
    let original = Recipe::read(&recipe_path(artifact)).map(|r| r.rlib_stamp);
    for (suffix, dest) in [("whizzler-base-rlib", artifact.to_path_buf()), ("whizzler-base-rmeta", artifact.with_extension("rmeta"))] {
        let base = sidecar(artifact, suffix);
        if dest.exists() || !base.is_file() {
            continue;
        }
        let twin = whizzler_depot::scratch_twin(&dest);
        let placed = whizzler_depot::duplicate_into(&base, &twin)
            .and_then(|_| std::fs::File::options().write(true).open(&twin))
            .and_then(|f| f.set_modified(stamp_time))
            .and_then(|()| crate::chores::deploy::swap_into_place(&twin, &dest));
        if placed.is_err() {
            let _ = std::fs::remove_file(&twin);
        } else if dest == artifact
            && let Some(original) = &original
        {
            image::note_restored(artifact, original);
        }
    }
    let rlib_ok = artifact.is_file();
    let rmeta_ok = !emits_metadata || artifact.with_extension("rmeta").is_file();
    if rlib_ok && rmeta_ok {
        true
    } else {
        forget_baseline(artifact, false);
        false
    }
}

/// What the front end hands fast edit about this invocation.
pub struct HotCue {
    /// The shaping print (`None`: a file the build's flags name cannot be read).
    pub shape: Option<String>,
    /// When the build began (a source saved later may not be what the build saw).
    pub started: SystemTime,
}

/// How long the listing that records a build may take.
const GEAR_LISTING_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Whether a `test` / `t` invocation is compile-only (`--no-run`), without `--doc`
/// or `--` test-runner arguments.
fn is_no_run_test_build(words: &[std::ffi::OsString]) -> bool {
    let mut has_no_run = false;
    for w in words {
        let s = w.to_string_lossy();
        if s == "--" || s == "--doc" {
            return false;
        }
        if s == "--no-run" {
            has_no_run = true;
        }
    }
    has_no_run
}

/// Whether this subcommand + Cargo arguments can be served by fast edit:
/// `build`/`b`, or `test`/`t` with `--no-run` (excluding `--doc` and `--` runner args).
fn hotedit_subcommand_eligible(plan: &BuildPlan) -> bool {
    match plan.subcommand.as_str() {
        "build" | "b" => true,
        "test" | "t" => is_no_run_test_build(&plan.cargo_words),
        _ => false,
    }
}

/// Cargo words that select harness targets on `build`: those are not patched by `build`
/// fast edit (only `test --no-run` tracks harnesses), so recording `build --tests` is skipped.
fn selects_harnesses(words: &[std::ffi::OsString]) -> bool {
    let split = words.iter().position(|w| w == "--").unwrap_or(words.len());
    words[..split].iter().any(|w| {
        let w = w.to_string_lossy();
        ["--tests", "--benches", "--all-targets", "--test", "--bench"].contains(&w.as_ref()) || w.starts_with("--test=") || w.starts_with("--bench=")
    })
}

/// Marker file present while a detached `__note-hotedit` worker is indexing `hot-state.json`.
/// Format: `<generation-token>\n<worker-pid>\n`.
const HOT_STATE_PENDING_LEAF: &str = "hot-state.pending";
/// Lock file serializing detached `__note-hotedit` workers in the same delta directory.
const HOT_STATE_LOCK_LEAF: &str = "hot-state.lock";
/// Maximum time a subsequent build waits for an in-flight detached `__note-hotedit` worker.
/// Kept tight (600 ms) so an immediate back-to-back edit after a build never stalls for 2 s
/// if the background listing contends on Cargo's target lock.
const HOT_STATE_PENDING_WAIT: std::time::Duration = std::time::Duration::from_millis(600);
/// Pending markers older than this are treated as stale (crashed worker) and removed.
const HOT_STATE_PENDING_STALE: std::time::Duration = std::time::Duration::from_secs(30);

fn hot_state_pending_file(delta_dir: &Path) -> PathBuf {
    delta_dir.join(HOT_STATE_PENDING_LEAF)
}

fn write_pending_marker(path: &Path, token: &str, pid: u32) -> std::io::Result<()> {
    let body = format!("{token}\n{pid}\n");
    whizzler_depot::swap_in_owner_note(path, body.as_bytes()).map_err(std::io::Error::other)
}

fn read_pending_marker(path: &Path) -> Option<(String, u32)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let token = lines.next()?.trim().to_string();
    let pid = lines.next()?.trim().parse::<u32>().ok()?;
    (!token.is_empty()).then_some((token, pid))
}

fn pending_marker_matches(path: &Path, token: &str) -> bool {
    read_pending_marker(path).is_some_and(|(found, _)| found == token)
}

fn pending_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let Ok(raw) = libc::pid_t::try_from(pid) else { return false };
        if raw <= 1 {
            return false;
        }
        // SAFETY: `kill(pid, 0)` only checks process liveness without delivering a signal.
        unsafe { libc::kill(raw, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM) }
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_ACCESS_DENIED: i32 = 5;
        const STILL_ACTIVE: u32 = 259;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
            fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        if pid == 0 {
            return false;
        }
        // SAFETY: plain kernel32 calls on a numeric process id.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
        }
        let mut exit_code = 0u32;
        // SAFETY: `handle` is valid and closed immediately after querying.
        let queried = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        unsafe { CloseHandle(handle) };
        queried != 0 && exit_code == STILL_ACTIVE
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        true
    }
}

/// If a detached `__note-hotedit` worker from the previous build is still finishing
/// `hot-state.json`, waits briefly so back-to-back fast edits hit reliably.
/// Returns immediately when no background indexer is active or if the recorded worker
/// PID has already exited/crashed.
pub(crate) fn wait_for_pending_hot_state(delta_dir: &Path) {
    let pending = hot_state_pending_file(delta_dir);
    if !pending.exists() {
        return;
    }
    let deadline = Instant::now() + HOT_STATE_PENDING_WAIT;
    loop {
        let Some((_, pid)) = read_pending_marker(&pending) else {
            let _ = std::fs::remove_file(&pending);
            return;
        };
        let stale = std::fs::metadata(&pending)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|m| m.elapsed().ok())
            .is_some_and(|age| age > HOT_STATE_PENDING_STALE);
        if stale || !pending_pid_alive(pid) {
            let _ = std::fs::remove_file(&pending);
            return;
        }
        if Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Verified preconditions for recording a finished build in fast-edit state.
pub(crate) struct PreparedNoteBuild {
    delta_dir: PathBuf,
    shape: String,
    recipes: Vec<Recipe>,
}

/// Clears any stale `hot-state.json` (and any pending detached marker) and checks
/// whether fast edit should record this finished build, loading `recipes` once for
/// reuse by [`note_build_with_listing`].
pub(crate) fn prepare_note_build(plan: &BuildPlan, cue: &HotCue) -> Option<PreparedNoteBuild> {
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
    let _ = std::fs::remove_file(hot_state_pending_file(&delta_dir));
    let is_test_build = matches!(plan.subcommand.as_str(), "test" | "t");
    if !fast_edit_applies(plan) || !hotedit_subcommand_eligible(plan) || (!is_test_build && selects_harnesses(&plan.cargo_words)) {
        return None;
    }
    let shape = cue.shape.clone()?;
    let recipes = Recipe::read_all(&delta_dir);
    if !recipes.iter().any(|r| r.exe) {
        return None;
    }
    Some(PreparedNoteBuild { delta_dir, shape, recipes })
}

/// Records a finished build using an already-captured Cargo JSON listing (and
/// optionally precomputed `build_env_names`), avoiding a duplicate Cargo listing.
pub(crate) fn note_build_with_listing(
    ctx: &Ctx,
    plan: &BuildPlan,
    cue: &HotCue,
    prepared: PreparedNoteBuild,
    listing_stdout: &[u8],
    precomputed_env_names: Option<&std::collections::BTreeSet<String>>,
) {
    if let Some(state) = gather_state_with(
        ctx,
        plan,
        prepared.shape,
        listing_stdout,
        cue.started,
        &prepared.recipes,
        precomputed_env_names,
    ) {
        let _ = state.write(&prepared.delta_dir);
    }
}

/// Records a finished `build` or `test --no-run` for the next fast edit: a no-op listing
/// of the same build names every unit; each local unit's dep-info names its sources (§3.10).
pub fn note_build(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) {
    let Some(prepared) = prepare_note_build(plan, cue) else { return };
    let Some(listing) = list_gears(ctx, plan) else { return };
    note_build_with_listing(ctx, plan, cue, prepared, &listing, None);
}

/// Detached variant of [`note_build`]: writes a tokenized `<delta_dir>/hot-state.pending`
/// before returning and spawns `whizzler __note-hotedit <job>` in the background so cold
/// builds exit immediately without paying a synchronous second `cargo` run or
/// `target/debug` walk. Falls back to synchronous [`note_build`] when
/// `WHIZZLER_REPLAY_SYNC=1`, `WHIZZLER_HOTEDIT_SYNC=1`, in unit tests, or if detached
/// spawn fails.
pub fn note_build_async(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) {
    if cfg!(test)
        || flag_is_on(plan.env.get(names::REPLAY_SYNC))
        || flag_is_on(plan.env.get(names::HOTEDIT_SYNC))
        || flag_is_on(std::env::var_os(names::HOTEDIT_SYNC).as_deref())
    {
        note_build(ctx, plan, cue);
        return;
    }
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let is_test_build = matches!(plan.subcommand.as_str(), "test" | "t");
    if !fast_edit_applies(plan) || !hotedit_subcommand_eligible(plan) || (!is_test_build && selects_harnesses(&plan.cargo_words)) {
        let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
        let _ = std::fs::remove_file(hot_state_pending_file(&delta_dir));
        return;
    }
    let Some(shape) = cue.shape.clone() else {
        let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
        let _ = std::fs::remove_file(hot_state_pending_file(&delta_dir));
        return;
    };
    if !Recipe::has_any_exe(&delta_dir) {
        let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
        let _ = std::fs::remove_file(hot_state_pending_file(&delta_dir));
        return;
    }
    if whizzler_depot::mint_owner_dirs(&delta_dir).is_err() {
        note_build(ctx, plan, cue);
        return;
    }
    let since_epoch = cue.started.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let cargo_words: Option<Vec<String>> = plan.cargo_words.iter().map(|w| w.to_str().map(str::to_string)).collect();
    let env_pairs: Option<Vec<(String, String)>> = plan
        .env
        .pairs()
        .into_iter()
        .map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect();
    let (Some(cargo_words), Some(env_pairs)) = (cargo_words, env_pairs) else {
        note_build(ctx, plan, cue);
        return;
    };
    let token = crate::session::mint_token_hex();
    let job_json = serde_json::json!({
        "token": token,
        "cwd": ctx.cwd.to_string_lossy(),
        "cargo": plan.cargo.to_string_lossy(),
        "cargo_words": cargo_words,
        "subcommand": plan.subcommand,
        "profile": plan.profile,
        "targets": plan.targets,
        "host": plan.host,
        "yard": plan.yard.to_string_lossy(),
        "shelf": plan.shelf.to_string_lossy(),
        "setup_print": plan.setup_print,
        "env": env_pairs,
        "shape": shape,
        "started_secs": since_epoch.as_secs(),
        "started_nanos": since_epoch.subsec_nanos(),
    });
    let Ok(bytes) = serde_json::to_vec(&job_json) else {
        note_build(ctx, plan, cue);
        return;
    };
    let pending = hot_state_pending_file(&delta_dir);
    let job_path = delta_dir.join(format!("hot-state.job.{token}.json"));
    if write_pending_marker(&pending, &token, std::process::id()).is_err()
        || std::fs::write(&job_path, bytes).is_err()
    {
        if pending_marker_matches(&pending, &token) {
            let _ = std::fs::remove_file(&pending);
        }
        let _ = std::fs::remove_file(&job_path);
        note_build(ctx, plan, cue);
        return;
    }
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    cmd.arg(crate::routing::MODE_NOTE_HOTEDIT).arg(&job_path);
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    for marker in [names::ROLE_LINK, names::REAL_LINKER, names::ROLE_WRAPPER, names::ROLE_RUSTDOC, names::ROLE_CC] {
        cmd.env_remove(marker);
    }
    crate::pool::launch::detach(&mut cmd);
    match cmd.spawn() {
        Ok(child) => {
            if pending_marker_matches(&pending, &token) {
                let _ = write_pending_marker(&pending, &token, child.id());
            }
        }
        Err(_) => {
            if pending_marker_matches(&pending, &token) {
                let _ = std::fs::remove_file(&pending);
            }
            let _ = std::fs::remove_file(&job_path);
            note_build(ctx, plan, cue);
        }
    }
}

/// Entry point for detached `whizzler __note-hotedit <job_path>`.
pub fn run_note_build_job(job_path: &Path) {
    struct RemoveFileOnDrop(PathBuf);
    impl Drop for RemoveFileOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    struct RemovePendingIfTokenMatches {
        path: PathBuf,
        token: String,
    }
    impl Drop for RemovePendingIfTokenMatches {
        fn drop(&mut self) {
            if pending_marker_matches(&self.path, &self.token) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
    let _job_cleanup = RemoveFileOnDrop(job_path.to_path_buf());
    let Ok(raw) = std::fs::read(job_path) else { return };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) else { return };
    let str_field = |key: &str| val.get(key).and_then(|v| v.as_str()).map(str::to_string);
    let (Some(token), Some(cwd), Some(cargo), Some(subcommand), Some(profile), Some(host), Some(yard), Some(shelf), Some(setup_print), Some(shape)) = (
        str_field("token"),
        str_field("cwd").map(PathBuf::from),
        str_field("cargo").map(PathBuf::from),
        str_field("subcommand"),
        str_field("profile"),
        str_field("host"),
        str_field("yard").map(PathBuf::from),
        str_field("shelf").map(PathBuf::from),
        str_field("setup_print"),
        str_field("shape"),
    ) else {
        return;
    };
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let pending = hot_state_pending_file(&delta_dir);
    let _pending_cleanup = RemovePendingIfTokenMatches { path: pending.clone(), token: token.clone() };
    let Ok(lock) = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(delta_dir.join(HOT_STATE_LOCK_LEAF))
    else {
        return;
    };
    if lock.lock().is_err() {
        return;
    }
    if !pending_marker_matches(&pending, &token) {
        return;
    }
    let Some(cargo_words) = val.get("cargo_words").and_then(|v| v.as_array()).and_then(|arr| {
        arr.iter().map(|item| item.as_str().map(std::ffi::OsString::from)).collect::<Option<Vec<_>>>()
    }) else {
        return;
    };
    let Some(targets) = val.get("targets").and_then(|v| v.as_array()).and_then(|arr| {
        arr.iter().map(|item| item.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()
    }) else {
        return;
    };
    let Some(env_pairs) = val.get("env").and_then(|v| v.as_array()).and_then(|arr| {
        arr.iter()
            .map(|pair| {
                let p = pair.as_array()?;
                Some((std::ffi::OsString::from(p.first()?.as_str()?), std::ffi::OsString::from(p.get(1)?.as_str()?)))
            })
            .collect::<Option<Vec<_>>>()
    }) else {
        return;
    };
    let started_secs = val.get("started_secs").and_then(|v| v.as_u64()).unwrap_or(0);
    let started_nanos = val.get("started_nanos").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let started = std::time::UNIX_EPOCH + std::time::Duration::new(started_secs, started_nanos);

    let env = ConductorEnv::seeded_with(env_pairs);
    let plan = BuildPlan {
        ctx_cwd: cwd.clone(),
        cargo,
        rustc: PathBuf::new(),
        toolchain: String::new(),
        compiler_banner: String::new(),
        host,
        targets,
        profile,
        yard,
        shelf,
        yard_is_scratch: false,
        setup_print,
        engine_id: String::new(),
        plugin: None,
        nightly_ok: false,
        cargo_words,
        subcommand,
        env,
        depot: None,
    };
    let ctx = Ctx {
        voice: crate::voice::Voice::for_stderr(),
        knobs: Knobs::default(),
        home: whizzler_depot::home_base(),
        cwd,
        self_exe: PathBuf::new(),
        toolchain_arg: None,
    };
    let Some(listing) = list_gears(&ctx, &plan) else {
        if pending_marker_matches(&pending, &token) {
            let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
        }
        return;
    };
    if !pending_marker_matches(&pending, &token) {
        return;
    }
    let recipes = Recipe::read_all(&delta_dir);
    if let Some(state) = gather_state_with(&ctx, &plan, shape, &listing, started, &recipes, None) {
        if pending_marker_matches(&pending, &token) {
            let _ = state.write(&delta_dir);
        }
    } else if pending_marker_matches(&pending, &token) {
        let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
    }
}

/// Runs the build again as a listing (`--message-format=json`); it never compiles: a
/// stale unit fails it instead (`__WHIZZLER_LISTING`).
pub(crate) fn list_gears(ctx: &Ctx, plan: &BuildPlan) -> Option<Vec<u8>> {
    let split = plan.cargo_words.iter().position(|w| w == "--").unwrap_or(plan.cargo_words.len());
    let (head, tail) = plan.cargo_words.split_at(split);
    if head.iter().any(|w| w.to_string_lossy().starts_with("--message-format")) {
        return None;
    }
    let mut words = head.to_vec();
    words.push("--message-format=json".into());
    words.push("--quiet".into());
    words.extend_from_slice(tail);
    let mut env = plan.env.clone();
    env.remove(names::SESSION);
    env.set(crate::rustcwrap::LISTING_ONLY, "1");
    let mut cmd = std::process::Command::new(&plan.cargo);
    cmd.args(&words).current_dir(&ctx.cwd);
    env.apply(&mut cmd);
    let out = crate::toolfacts::run::run_bounded(&mut cmd, GEAR_LISTING_WAIT).ok()?;
    out.status.success().then_some(out.stdout)
}

#[cfg(test)]
fn gather_state(ctx: &Ctx, plan: &BuildPlan, shape: String, listing: &[u8], started: SystemTime) -> Option<HotState> {
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let recipes = Recipe::read_all(&delta_dir);
    gather_state_with(ctx, plan, shape, listing, started, &recipes, None)
}

/// The hot-state of a listed build, or `None` when any part cannot be pinned down.
fn gather_state_with(
    ctx: &Ctx,
    plan: &BuildPlan,
    shape: String,
    listing: &[u8],
    started: SystemTime,
    recipes: &[Recipe],
    precomputed_env_names: Option<&std::collections::BTreeSet<String>>,
) -> Option<HotState> {
    use whizzler_depot::UnitRole;
    let tree_top = plan.env.present_value(names::TREE_TOP).map(PathBuf::from)?;
    let handed = plan.env.pairs();
    let frozen = whizzler_depot::frozen_roots(&handed);
    let yard = canonical_or_same(&plan.yard);
    let outside = |p: &Path| {
        if p.starts_with(&plan.yard) || p.starts_with(&yard) || frozen.iter().any(|f| p.starts_with(f)) {
            return true;
        }
        let canonical = canonical_or_same(p);
        canonical.starts_with(&plan.yard) || canonical.starts_with(&yard) || frozen.iter().any(|f| canonical.starts_with(f))
    };
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let recorded_bins = SpliceTicket::read_all(&delta_dir);
    let mut sources: Vec<(PathBuf, Option<SourceStamp>)> = Vec::new();
    let mut index: std::collections::HashMap<PathBuf, usize> = std::collections::HashMap::new();
    let mut gears = Vec::new();
    let mut manifests = std::collections::BTreeSet::new();
    let allow_harnesses = matches!(plan.subcommand.as_str(), "test" | "t") && is_no_run_test_build(&plan.cargo_words);
    for unit in whizzler_depot::listed_units(listing) {
        if !unit.local {
            continue;
        }
        manifests.insert(unit.package_dir.join("Cargo.toml"));
        let role = match unit.role {
            UnitRole::Lib => GearRole::Lib,
            UnitRole::Bin | UnitRole::Example => GearRole::Bin,
            UnitRole::Harness if allow_harnesses => GearRole::Bin,
            // A harness in a plain `build`: its relink needs Cargo.
            UnitRole::Harness => return None,
            _ => GearRole::Fixed,
        };
        let outputs = match role {
            GearRole::Bin => vec![unit.executable.clone()?],
            _ => unit.filenames.clone(),
        };
        let dep_info = match unit.dep_info.as_deref() {
            Some(path) => path,
            None if role == GearRole::Bin => {
                let exe = unit.executable.as_deref()?;
                recipes
                    .iter()
                    .find(|r| {
                        r.exe
                            && r.setup_print == plan.setup_print
                            && recorded_bins.iter().any(|b| {
                                b.setup == plan.setup_print
                                    && paths_match(&b.output, &r.rlib)
                                    && uplift_path(b).is_some_and(|u| paths_match(&u, exe))
                            })
                    })
                    .or_else(|| recipes.iter().find(|r| r.exe && r.setup_print == plan.setup_print && paths_match(&r.rlib, exe)))
                    .and_then(|r| r.depinfo.as_deref())?
            }
            None => return None,
        };
        let mut inputs = Vec::new();
        for given in whizzler_depot::dep_info_inputs(dep_info).ok()? {
            let path = tree_top.join(&given);
            if outside(&path) {
                continue;
            }
            let at = match index.get(&path) {
                Some(&at) => at,
                None => {
                    // Single metadata lookup checks both mid-build modification (mtime OR ctime)
                    // and SourceStamp so same-size, same-mtime edits racing the build fail closed.
                    let meta = std::fs::metadata(&path).ok()?;
                    let modified = meta.modified().ok()?;
                    if meta_changed_at_or_after(&meta, started) {
                        return None;
                    }
                    let stamp = source_stamp_from_meta(&path, &meta, modified, None);
                    let at = sources.len();
                    sources.push((path.clone(), stamp));
                    index.insert(path, at);
                    at
                }
            };
            inputs.push(at);
        }
        inputs.sort_unstable();
        inputs.dedup();
        gears.push(HotGear { role, name: unit.name, outputs, inputs });
    }
    let mut pinned: Vec<PathBuf> = vec![tree_top.join("Cargo.lock")];
    pinned.extend(manifests);
    let mut open_packages = Vec::new();
    let mut open_scripts = Vec::new();
    let (watches, feeds) = whizzler_depot::ScriptWatch::collect_with_feeds(listing, &tree_top, &plan.yard, &frozen).ok()?;
    for watch in watches {
        match watch.watched {
            Some(paths) => pinned.extend(paths),
            None if !outside(&watch.package_dir) => {
                if let Some(script) = read_open_script_receipt(&watch.package_dir, &watch.out_dir) {
                    let build_rs = watch.package_dir.join("build.rs");
                    if build_rs.is_file() {
                        pinned.push(build_rs);
                    }
                    open_scripts.push(script);
                }
                open_packages.push(watch.package_dir);
            }
            None => {}
        }
    }
    if let Ok(feeds) = feeds {
        pinned.extend(feeds);
    }
    pinned.sort();
    pinned.dedup();
    let env_seen = match precomputed_env_names {
        Some(names) => names
            .iter()
            .map(|n| (n.clone(), plan.env.text(n).map(str::to_string)))
            .collect(),
        None => whizzler_depot::build_env_names(&plan.shelf)
            .ok()?
            .into_iter()
            .map(|n| {
                let value = plan.env.text(&n).map(str::to_string);
                (n, value)
            })
            .collect(),
    };
    Some(HotState {
        shape,
        cwd: ctx.cwd.clone(),
        cargo_words: words_without_jobs(&plan.cargo_words),
        sources,
        pinned: pinned.into_iter().map(|p| {
            let stamp = SourceStamp::of(&p);
            (p, stamp)
        }).collect(),
        gears,
        open_packages,
        open_scripts,
        env_seen,
    })
}

fn read_open_script_receipt(package_dir: &Path, out_dir: &Path) -> Option<state::OpenScript> {
    let unit_dir = out_dir.parent()?;
    let raw = std::fs::read_to_string(unit_dir.join(".wz-open-script.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let env = v
        .get("env")?
        .as_array()?
        .iter()
        .map(|pair| Some((pair.get(0)?.as_str()?.to_string(), pair.get(1)?.as_str()?.to_string())))
        .collect::<Option<Vec<_>>>()?;
    Some(state::OpenScript {
        package_dir: package_dir.to_path_buf(),
        exe: PathBuf::from(v.get("exe")?.as_str()?),
        cwd: PathBuf::from(v.get("cwd")?.as_str()?),
        out_dir: PathBuf::from(v.get("out_dir")?.as_str()?),
        env,
        stdout: v.get("stdout")?.as_str()?.to_string(),
    })
}

/// Fail-closed direct verification of an open-package build script: runs the compiled
/// `build_script_build` binary directly with its exact recorded `cwd` & `env`, and returns
/// `true` ONLY when it exits 0, produces byte-identical `stdout`, and leaves `out_dir` empty.
fn verify_open_package_script(state: &HotState, package_dir: &Path) -> bool {
    let Some(script) = state.open_scripts.iter().find(|s| paths_match(&s.package_dir, package_dir)) else {
        return false;
    };
    if !script.exe.is_file() || !script.cwd.is_dir() || !script.out_dir.is_dir() {
        return false;
    }
    let Ok(mut before_entries) = std::fs::read_dir(&script.out_dir) else {
        return false;
    };
    if before_entries.next().is_some() {
        return false;
    }
    let Ok(out) = std::process::Command::new(&script.exe)
        .current_dir(&script.cwd)
        .env_clear()
        .envs(script.env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .output()
    else {
        return false;
    };
    if !out.status.success() || out.stdout != script.stdout.as_bytes() {
        return false;
    }
    let Ok(mut after_entries) = std::fs::read_dir(&script.out_dir) else {
        return false;
    };
    after_entries.next().is_none()
}

/// The executables' recipes of a profile directory (what `live` prewarms).
pub fn exe_recipes(shelf: &Path) -> Vec<Recipe> {
    Recipe::read_all(&shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME)).into_iter().filter(|r| r.exe).collect()
}

/// The build is one fast edit could stand in for: dev (or test for `test --no-run`)
/// profile, host target, a supported host.
pub(crate) fn fast_edit_applies(plan: &BuildPlan) -> bool {
    let profile_ok = match plan.subcommand.as_str() {
        "test" | "t" => matches!(plan.profile.as_str(), "test" | "dev"),
        _ => plan.profile == "dev",
    };
    profile_ok
        && plan.targets.iter().all(|t| *t == plan.host)
        && patch_route(&plan.host).is_some()
        && plan.plugin.is_some()
}

/// Why fast edit stands aside; Cargo then builds normally.
#[derive(Debug, PartialEq, Eq)]
pub enum Holdback {
    /// Fast edit does not apply to this command (explained as "skipped").
    Skip(String),
    /// It applied but cannot patch this time (explained as "miss").
    Miss(String),
    /// Nothing to say (another profile or host, or no source changed).
    Quiet,
}

/// Says one explain line when `WHIZZLER_HOTEDIT_EXPLAIN` is on.
fn explain(ctx: &Ctx, holdback: &Holdback) {
    if !ctx.knobs.hotedit_explain {
        return;
    }
    match holdback {
        Holdback::Skip(why) => ctx.voice.say_note(&lines::hotedit_skipped(why)),
        Holdback::Miss(why) => ctx.voice.say_note(&lines::hotedit_miss(why)),
        Holdback::Quiet => {}
    }
}

/// One dirty crate.
#[derive(Debug)]
pub struct DirtyCrate {
    pub recipe: Recipe,
    pub files: Vec<PathBuf>,
}

/// One executable to patch and Cargo's copy of it (`<P>/<name>` or `<P>/examples/<name>`).
#[derive(Debug)]
pub struct PatchTarget {
    pub bin: SpliceTicket,
    pub uplift: PathBuf,
}

/// What a fast edit will do: compile these crates, patch these executables.
#[derive(Debug)]
pub struct Preflight {
    pub route: PatchRoute,
    pub dirty: Vec<DirtyCrate>,
    pub affected: Vec<PatchTarget>,
}

enum PreflightStop {
    Holdback(Holdback),
    Unchanged,
}

/// Adopts the current worktree's `shape` into a restored `hot-state.json` after a
/// whole-tree `cast` restore so the next warm edit in this worktree hits fast edit
/// instead of missing on the seed worktree's `shape` hash.
pub fn adopt_restored_hot_shape(shelf: &Path, new_shape: &str) {
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let Some(mut state) = HotState::read(&delta_dir) else {
        return;
    };
    if state.shape == new_shape {
        return;
    }
    state.shape = new_shape.to_string();
    let _ = state.write(&delta_dir);
}

/// Removes stale Cargo `.fingerprint/<crate>-*` cache directories inside `shelf` when
/// fast edit falls back to Cargo after detecting a spoofed same-size, same-mtime edit
/// (identical `(len, mod_ns)` with changed bytes / bumped `ctime`, or a same-size/mtime
/// revert while a live delta is present). Never touches user source files.
fn invalidate_spoofed_fingerprints_with(shelf: &Path, delta_dir: &Path, preloaded: Option<&HotState>) {
    let owned;
    let state = match preloaded {
        Some(s) => s,
        None => {
            owned = HotState::read(delta_dir);
            let Some(s) = owned.as_ref() else {
                return;
            };
            s
        }
    };
    let spoofed = state.spoofed_same_size_mtime_sources_in(delta_dir);
    let pinned_spoofed = state.has_spoofed_pinned();
    if spoofed.is_empty() && !pinned_spoofed {
        return;
    }

    let mut target_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut all_gear_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for gear in &state.gears {
        all_gear_names.insert(gear.name.clone());
        if pinned_spoofed || gear.inputs.iter().any(|i| spoofed.contains(i)) {
            target_names.insert(gear.name.clone());
        }
    }

    let spoofed_paths: Vec<PathBuf> = spoofed.iter().map(|&i| canonical_or_same(&state.sources[i].0)).collect();
    let mut pkg_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for recipe in Recipe::read_all(delta_dir) {
        let touches_spoofed = pinned_spoofed
            || recipe.base_stamps.keys().any(|k| spoofed_paths.contains(&canonical_or_same(k)))
            || target_names.contains(&recipe.krate);
        if touches_spoofed {
            pkg_names.insert(recipe.krate.clone());
            if let Some((_, pkg)) = recipe.envs.iter().find(|(k, _)| k == "CARGO_PKG_NAME") {
                pkg_names.insert(pkg.clone());
            }
        }
    }

    let mut prefixes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let push_variants = |set: &mut std::collections::BTreeSet<String>, name: &str| {
        if !name.is_empty() {
            set.insert(name.to_string());
            set.insert(name.replace('-', "_"));
            set.insert(name.replace('_', "-"));
        }
    };
    let effective_targets = if target_names.is_empty() { &all_gear_names } else { &target_names };
    for name in effective_targets {
        push_variants(&mut prefixes, name);
    }
    for name in &pkg_names {
        push_variants(&mut prefixes, name);
    }
    if prefixes.is_empty() {
        return;
    }

    let matches_dir = |leaf: &str, dir: &Path, names: &std::collections::BTreeSet<String>| -> bool {
        if names.iter().any(|p| leaf == p || leaf.starts_with(&format!("{p}-"))) {
            return true;
        }
        let Ok(children) = std::fs::read_dir(dir) else {
            return false;
        };
        for child in children.flatten() {
            let Some(name) = child.file_name().to_str().map(str::to_string) else { continue };
            for stem in ["bin-", "lib-", "test-", "example-", "dep-bin-", "dep-lib-", "dep-test-", "dep-example-"] {
                if let Some(rest) = name.strip_prefix(stem) {
                    let bare = rest.strip_suffix(".json").unwrap_or(rest);
                    if names.contains(bare) {
                        return true;
                    }
                }
            }
        }
        false
    };

    let fp_root = shelf.join(".fingerprint");
    if let Ok(entries) = std::fs::read_dir(&fp_root) {
        let fp_dirs: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let leaf = e.file_name().to_str()?.to_string();
                let path = e.path();
                std::fs::symlink_metadata(&path).ok()?.is_dir().then_some((leaf, path))
            })
            .collect();

        let mut removed_any = false;
        for (leaf, path) in &fp_dirs {
            if matches_dir(leaf, path, &prefixes) {
                let _ = std::fs::remove_dir_all(path);
                removed_any = true;
            }
        }
        if !removed_any && !all_gear_names.is_empty() {
            let mut fallback = std::collections::BTreeSet::new();
            for name in &all_gear_names {
                push_variants(&mut fallback, name);
            }
            for (leaf, path) in &fp_dirs {
                if matches_dir(leaf, path, &fallback) {
                    let _ = std::fs::remove_dir_all(path);
                }
            }
        }
    }

    // Also invalidate Cargo 1.102+ per-unit `<shelf>/build/<pkg>/<hash>/fingerprint/` if present.
    let build_root = shelf.join("build");
    if let Ok(pkgs) = std::fs::read_dir(&build_root) {
        for pkg in pkgs.flatten() {
            let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
            let pkg_path = pkg.path();
            if !std::fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            let Ok(hashes) = std::fs::read_dir(&pkg_path) else { continue };
            for hash in hashes.flatten() {
                let fp_dir = hash.path().join("fingerprint");
                if std::fs::symlink_metadata(&fp_dir).is_ok_and(|m| m.is_dir())
                    && matches_dir(&pkg_name, &fp_dir, &prefixes)
                {
                    let _ = std::fs::remove_dir_all(&fp_dir);
                }
            }
        }
    }
}

/// Always invalidates Cargo `.fingerprint` entries for any spoofed same-size, same-mtime
/// edits recorded in `hot-state.json`, even when fast edit is bypassed (`pool_off`,
/// `hotedit_off`, or non-fast-edit Cargo subcommands).
pub(crate) fn invalidate_spoofed_fingerprints_if_present(shelf: &Path) {
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    if !hot_state_pending_file(&delta_dir).exists() && !state::hot_state_file(&delta_dir).is_file() {
        return;
    }
    wait_for_pending_hot_state(&delta_dir);
    invalidate_spoofed_fingerprints_with(shelf, &delta_dir, None);
}

/// Tries to patch the last build in place before Cargo runs.
pub fn attempt(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) -> HotOutcome {
    attempt_and_capture_loading(ctx, plan, cue).0
}

/// Like [`attempt`], waiting for and loading `hot-state.json` once and also returning
/// a refresh candidate when eligible (avoiding duplicate `HotState::read` and hashing).
pub(crate) fn attempt_and_capture_loading(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) -> (HotOutcome, Option<HotState>) {
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let route = match check_pre_state(ctx, plan) {
        Ok(route) => route,
        Err(stop) => {
            let outcome = match stop {
                PreflightStop::Unchanged => HotOutcome::Unchanged,
                PreflightStop::Holdback(holdback) => {
                    explain(ctx, &holdback);
                    HotOutcome::Skipped
                }
            };
            if !matches!(outcome, HotOutcome::Patched | HotOutcome::Unchanged) {
                wait_for_pending_hot_state(&delta_dir);
                invalidate_spoofed_fingerprints_with(&plan.shelf, &delta_dir, None);
                let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
            }
            return (outcome, None);
        }
    };
    wait_for_pending_hot_state(&delta_dir);
    let preloaded = HotState::read(&delta_dir);
    attempt_and_capture_with_route(ctx, plan, cue, &delta_dir, route, preloaded)
}

/// Runs [`attempt`] against an already-loaded `HotState` (skipping redundant waits and
/// parses), returning `(outcome, refresh_candidate, unchanged_clean)` where
/// `unchanged_clean` reports whether an `Unchanged` build is clean enough to exit `0`
/// directly without spawning Cargo.
pub(crate) fn attempt_and_capture_fast(
    ctx: &Ctx,
    plan: &BuildPlan,
    cue: &HotCue,
    preloaded: Option<HotState>,
) -> (HotOutcome, Option<HotState>, bool) {
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let route = match check_pre_state(ctx, plan) {
        Ok(route) => route,
        Err(stop) => {
            let outcome = match stop {
                PreflightStop::Unchanged => HotOutcome::Unchanged,
                PreflightStop::Holdback(holdback) => {
                    explain(ctx, &holdback);
                    HotOutcome::Skipped
                }
            };
            if !matches!(outcome, HotOutcome::Patched | HotOutcome::Unchanged) {
                invalidate_spoofed_fingerprints_with(&plan.shelf, &delta_dir, preloaded.as_ref());
                let _ = std::fs::remove_file(state::hot_state_file(&delta_dir));
            }
            return (outcome, None, false);
        }
    };
    attempt_and_capture_with_route_fast(ctx, plan, cue, &delta_dir, route, preloaded)
}

fn cargo_wants_structured_output(words: &[std::ffi::OsString]) -> bool {
    let mut i = 0;
    while i < words.len() {
        let w = words[i].to_string_lossy();
        if w == "--" {
            break;
        }
        if w == "--unit-graph" || w == "--timings" || w.starts_with("--timings=") || w == "--dry-run" {
            return true;
        }
        if w == "--message-format" {
            let next = words.get(i + 1).map(|v| v.to_string_lossy());
            if !matches!(next.as_deref(), Some("human" | "short")) {
                return true;
            }
            i += 2;
            continue;
        }
        if let Some(val) = w.strip_prefix("--message-format=")
            && !matches!(val, "human" | "short")
        {
            return true;
        }
        i += 1;
    }
    false
}

/// True when an already-validated `HotOutcome::Unchanged` build can safely exit `0`
/// without spawning Cargo: no structured stdout requested, every recorded build output
/// still exists on disk, and every open-package build script passes direct verification.
fn can_short_circuit_unchanged(plan: &BuildPlan, state: &HotState) -> bool {
    if cargo_wants_structured_output(&plan.cargo_words) || state.gears.is_empty() {
        return false;
    }
    if !state.gears.iter().any(|g| !g.outputs.is_empty())
        || !state.gears.iter().all(|g| g.outputs.iter().all(|p| p.is_file()))
    {
        return false;
    }
    state.open_packages.iter().all(|pkg| verify_open_package_script(state, pkg))
}

fn attempt_and_capture_with_route(
    ctx: &Ctx,
    plan: &BuildPlan,
    cue: &HotCue,
    delta_dir: &Path,
    route: PatchRoute,
    preloaded: Option<HotState>,
) -> (HotOutcome, Option<HotState>) {
    let (outcome, kept, _) = attempt_and_capture_with_route_fast(ctx, plan, cue, delta_dir, route, preloaded);
    (outcome, kept)
}

fn attempt_and_capture_with_route_fast(
    ctx: &Ctx,
    plan: &BuildPlan,
    cue: &HotCue,
    delta_dir: &Path,
    route: PatchRoute,
    preloaded: Option<HotState>,
) -> (HotOutcome, Option<HotState>, bool) {
    let started = Instant::now();
    let Some(state) = preloaded else {
        explain(ctx, &Holdback::Miss("no previous build to patch".to_string()));
        let _ = std::fs::remove_file(state::hot_state_file(delta_dir));
        return (HotOutcome::Skipped, None, false);
    };
    let (outcome, can_refresh) = match validate_hot_state(ctx, plan, cue, delta_dir, &state) {
        Ok((changed, can_refresh)) => {
            let outcome = match preflight_from_validated_state(ctx, plan, delta_dir, route, &state, &changed) {
                Ok(ready) => apply(ctx, plan, delta_dir, &state, &changed, ready, started),
                Err(PreflightStop::Unchanged) => HotOutcome::Unchanged,
                Err(PreflightStop::Holdback(holdback)) => {
                    explain(ctx, &holdback);
                    HotOutcome::Skipped
                }
            };
            (outcome, can_refresh)
        }
        Err(PreflightStop::Unchanged) => (HotOutcome::Unchanged, false),
        Err(PreflightStop::Holdback(holdback)) => {
            explain(ctx, &holdback);
            (HotOutcome::Skipped, false)
        }
    };
    if !matches!(outcome, HotOutcome::Patched | HotOutcome::Unchanged) {
        invalidate_spoofed_fingerprints_with(&plan.shelf, delta_dir, Some(&state));
        // Cargo runs now; the next fast edit needs a fresh record of a successful build.
        let _ = std::fs::remove_file(state::hot_state_file(delta_dir));
    }
    let unchanged_clean = outcome == HotOutcome::Unchanged && can_short_circuit_unchanged(plan, &state);
    let kept = (can_refresh && outcome == HotOutcome::Skipped).then_some(state);
    (outcome, kept, unchanged_clean)
}

/// Every check that needs no compile: the command, the knobs, the recorded build,
/// the changed sources and the snapshots of the executables to patch.
pub fn preflight(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue, delta_dir: &Path) -> Result<Preflight, Holdback> {
    preflight_inner(ctx, plan, cue, delta_dir).map_err(|stop| match stop {
        PreflightStop::Holdback(holdback) => holdback,
        PreflightStop::Unchanged => Holdback::Quiet,
    })
}

fn check_pre_state(ctx: &Ctx, plan: &BuildPlan) -> Result<PatchRoute, PreflightStop> {
    let skip = |why: &str| Err(PreflightStop::Holdback(Holdback::Skip(why.to_string())));
    if ctx.knobs.hotedit_off {
        return skip("turned off");
    }
    // Every delta compile runs on a pool worker; with the pool off none may start.
    if ctx.knobs.pool_off {
        return skip(&format!("{} is set", names::POOL_OFF));
    }
    if !hotedit_subcommand_eligible(plan) {
        return skip("not a build");
    }
    if plan.depot.is_none() {
        return skip("depot off");
    }
    if plan.yard_is_scratch {
        return skip("temporary target dir");
    }
    if let Some(v) = plan.env.text(names::DELTA).filter(|v| *v == "0" || *v == "refresh") {
        return skip(&format!("{}={v}", names::DELTA));
    }
    if !fast_edit_applies(plan) {
        return Err(PreflightStop::Holdback(Holdback::Quiet));
    }
    let route = patch_route(&plan.host).unwrap_or(PatchRoute::Splice);
    if route == PatchRoute::Leaf && ctx.knobs.splice_off {
        return skip("turned off");
    }
    Ok(route)
}

/// Validates `state` against `plan`/`cue`, hashes changed sources once, and returns
/// `(changed_indices, can_refresh_stamps_only)`.
fn validate_hot_state(
    ctx: &Ctx,
    plan: &BuildPlan,
    cue: &HotCue,
    delta_dir: &Path,
    state: &HotState,
) -> Result<(Vec<usize>, bool), PreflightStop> {
    let miss = |why: String| Err(PreflightStop::Holdback(Holdback::Miss(why)));
    if cue.shape.as_deref() != Some(state.shape.as_str()) {
        return miss("configuration changed".to_string());
    }
    if state.cwd != ctx.cwd || state.cargo_words != words_without_jobs(&plan.cargo_words) {
        return miss("cargo arguments changed".to_string());
    }
    if let Some(changed) = state.first_pinned_change() {
        return miss(format!("{} changed", shown(ctx, changed)));
    }
    // Every variable the build read (`env!`, `rerun-if-env-changed`) must be as it was.
    for (name, then) in &state.env_seen {
        if plan.env.text(name) != then.as_deref() {
            return miss(format!("environment variable {name} changed"));
        }
    }
    let changed = state.changed_sources_in(delta_dir);
    if changed.is_empty() {
        return Err(PreflightStop::Unchanged);
    }
    let is_test_build = matches!(plan.subcommand.as_str(), "test" | "t");
    let mut can_refresh = !(!is_test_build && selects_harnesses(&plan.cargo_words));
    let mut verified_open: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for at in &changed {
        let path = &state.sources[*at].0;
        if state.sources[*at].1.is_none() || std::fs::metadata(path).is_err() {
            return miss(format!("{} changed", shown(ctx, path)));
        }
        if path.extension().is_none_or(|e| e != "rs") {
            return miss(format!("non-Rust input changed: {}", shown(ctx, path)));
        }
        if let Some(package) = state.open_packages.iter().find(|p| path.starts_with(p))
            && !verified_open.contains(package)
        {
            if !verify_open_package_script(state, package) {
                return miss(format!("{} changed and the build script of {} reruns on any change", shown(ctx, path), shown(ctx, package)));
            }
            verified_open.insert(package.clone());
        }
        if can_refresh && state.open_packages.iter().any(|pkg| path_starts_with(path, pkg)) {
            can_refresh = false;
        }
    }
    Ok((changed, can_refresh))
}

fn preflight_inner(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue, delta_dir: &Path) -> Result<Preflight, PreflightStop> {
    let route = check_pre_state(ctx, plan)?;
    wait_for_pending_hot_state(delta_dir);
    let Some(state) = HotState::read(delta_dir) else {
        return Err(PreflightStop::Holdback(Holdback::Miss("no previous build to patch".to_string())));
    };
    let (changed, _) = validate_hot_state(ctx, plan, cue, delta_dir, &state)?;
    preflight_from_validated_state(ctx, plan, delta_dir, route, &state, &changed)
}

fn preflight_from_validated_state(
    ctx: &Ctx,
    _plan: &BuildPlan,
    delta_dir: &Path,
    route: PatchRoute,
    state: &HotState,
    changed: &[usize],
) -> Result<Preflight, PreflightStop> {
    let miss = |why: String| Err(PreflightStop::Holdback(Holdback::Miss(why)));

    // The changed set must be exactly what the dirty crates recompile: every unit of the
    // build that reads a changed source is a recorded library (recompiled as a delta) or
    // an executable (patched); anything else is Cargo's.
    // A recipe that is empty, truncated or unreadable is not read: no baseline.
    let recipes: Vec<Recipe> = Recipe::read_all(delta_dir);
    let recorded_bins: Vec<SpliceTicket> = SpliceTicket::read_all(delta_dir);
    let mut canon_cache: std::collections::HashMap<PathBuf, PathBuf> = std::collections::HashMap::new();
    let mut canon = |p: &Path| -> PathBuf {
        if let Some(hit) = canon_cache.get(p) {
            return hit.clone();
        }
        let resolved = canonical_or_same(p);
        canon_cache.insert(p.to_path_buf(), resolved.clone());
        resolved
    };
    let mut uplift_cache: std::collections::HashMap<(PathBuf, Option<String>), Option<PathBuf>> =
        std::collections::HashMap::new();
    let mut cached_uplift = |bin: &SpliceTicket| -> Option<PathBuf> {
        let key = (bin.output.clone(), bin.target.clone());
        if let Some(hit) = uplift_cache.get(&key) {
            return hit.clone();
        }
        let found = uplift_path(bin);
        uplift_cache.insert(key, found.clone());
        found
    };
    let mut lib_outputs: Vec<PathBuf> = Vec::new();
    for g in state.gears.iter().filter(|g| g.role == GearRole::Lib) {
        for p in &g.outputs {
            lib_outputs.push(canon(p));
        }
    }
    let mut required_bins: Vec<PathBuf> = Vec::new();
    let mut current_libs: Vec<PathBuf> = Vec::new();
    let mut current_exes: Vec<PathBuf> = Vec::new();
    for gear in &state.gears {
        match gear.role {
            GearRole::Lib => {
                for p in &gear.outputs {
                    current_libs.push(canon(p));
                }
            }
            GearRole::Bin => {
                for p in &gear.outputs {
                    current_exes.push(canon(p));
                }
            }
            GearRole::Fixed => {}
        }
        let outputs: Vec<PathBuf> = gear.outputs.iter().map(|o| canon(o)).collect();
        // The unit's own artifact: an rlib for a library, the executable Cargo uplifted
        // from for a binary (found through its link record).
        let owns = |r: &Recipe, canon: &mut dyn FnMut(&Path) -> PathBuf, cached_uplift: &mut dyn FnMut(&SpliceTicket) -> Option<PathBuf>| {
            if r.exe {
                gear.role == GearRole::Bin
                    && recorded_bins
                        .iter()
                        .any(|b| paths_match(&b.output, &r.rlib) && cached_uplift(b).is_some_and(|u| outputs.contains(&canon(&u))))
            } else {
                gear.role == GearRole::Lib && outputs.contains(&canon(&r.rlib))
            }
        };
        // Every changed input of the unit must be recompiled by a recorded baseline: a
        // library's own; for an executable (whose dep-info lists its dependencies' files
        // too) its own or that of a library of the build. Without its own baseline an
        // executable's sources cannot be told from its dependencies', so any change it
        // reads goes to Cargo.
        let own: Vec<&Recipe> = recipes.iter().filter(|r| owns(r, &mut canon, &mut cached_uplift)).collect();
        for at in gear.inputs.iter().filter(|i| changed.contains(i)) {
            let source = canon(&state.sources[*at].0);
            let path = shown(ctx, &state.sources[*at].0);
            if gear.role == GearRole::Fixed {
                return miss(format!("{path} is an input of {}, which fast edit cannot patch", gear.name));
            }
            let reads = |r: &Recipe, canon: &mut dyn FnMut(&Path) -> PathBuf| r.base_stamps.keys().any(|k| canon(k) == source);
            let recorded = own.iter().any(|r| reads(r, &mut canon))
                || (gear.role == GearRole::Bin && !own.is_empty() && recipes.iter().any(|r| !r.exe && lib_outputs.contains(&canon(&r.rlib)) && reads(r, &mut canon)));
            if !recorded {
                return miss(format!("{path} changed in {}, which has no fast-edit baseline", gear.name));
            }
        }
        if gear.role == GearRole::Bin && gear.inputs.iter().any(|i| changed.contains(i)) {
            required_bins.extend(gear.outputs.iter().cloned());
        }
    }

    // Dirty crates: the recorded crates of this build whose sources changed.
    let changed_canon: std::collections::HashSet<PathBuf> =
        changed.iter().map(|&at| canon(&state.sources[at].0)).collect();
    let mut live_delta_cache: Option<bool> = None;
    let mut dirty: Vec<DirtyCrate> = Vec::new();
    for recipe in recipes {
        let current = if recipe.exe {
            recorded_bins.iter().any(|b| {
                paths_match(&b.output, &recipe.rlib) && cached_uplift(b).is_some_and(|u| current_exes.contains(&canon(&u)))
            })
        } else {
            current_libs.contains(&canon(&recipe.rlib))
        };
        if !current {
            continue;
        }
        let mut files = Vec::new();
        let mut web: Option<Option<ModuleWeb>> = None;
        let started = crate::session::epoch_micros();
        let mut crate_has_delta: Option<bool> = None;
        for (path, base) in &recipe.base_stamps {
            let status = base.check_allowing_revert(path, || {
                *live_delta_cache.get_or_insert_with(|| delta_dir_has_live_delta(delta_dir))
            });
            let force_revert = status == StampCheck::Match
                && changed_canon.contains(&canon(path))
                && *crate_has_delta.get_or_insert_with(|| {
                    image::pending_delta(&recipe.rlib, (!recipe.exe).then_some(recipe.rlib.as_path())).is_some()
                });
            if status == StampCheck::Match && !force_revert {
                continue;
            }
            if status == StampCheck::Missing {
                return miss(format!("{} changed", shown(ctx, path)));
            }
            if path.extension().is_some_and(|e| e == "rs") {
                // Only module files the plugin diffs may skip a full compile.
                let web = web.get_or_insert_with(|| module_web_of(&recipe));
                let macro_hash = recipe.macro_hashes.get(path).copied();
                match web.as_ref().map_or(Err(NotDiffable::NotAModule), |w| w.diffable_with_baseline(path, macro_hash)) {
                    Ok(()) => files.push(path.clone()),
                    Err(NotDiffable::DefinesMacros) => return miss(format!("{} changed and defines macros", shown(ctx, path))),
                    Err(NotDiffable::Included) => {
                        return miss(format!("{} changed and is read by an include macro in {}", shown(ctx, path), recipe.krate));
                    }
                    Err(_) => return miss(format!("{} changed and is not a module file of {}", shown(ctx, path), recipe.krate)),
                }
            } else {
                return miss(format!("non-Rust input changed: {}", shown(ctx, path)));
            }
        }
        if web.is_some() {
            clock_inputs(&recipe.krate, started);
        }
        if !files.is_empty() {
            dirty.push(DirtyCrate { recipe, files });
        }
    }
    if dirty.is_empty() {
        return Err(PreflightStop::Holdback(Holdback::Quiet));
    }
    let limit = if route == PatchRoute::Leaf { 1 } else { DIRTY_CRATE_LIMIT_COUNT };
    if dirty.len() > limit {
        return miss(format!("{} crates changed (limit {limit})", dirty.len()));
    }

    // Every dirty crate's baseline must be the one its recipe recorded, and linked.
    let mut bins = recorded_bins;
    if route == PatchRoute::Leaf {
        bins.retain(|b| b.prev_bin.extension().is_some_and(|e| e == leaf::SNAPSHOT_EXT));
    }
    // Test harnesses and build scripts are not published by `build`; Cargo relinks them
    // (with a full compile of the dirty crate) the next time they are built.
    bins.retain(|bin| {
        bin.target.is_some()
            && bin_is_current(bin, route)
            && cached_uplift(bin).is_some_and(|u| current_exes.contains(&canon(&u)))
    });
    let mut affected: Vec<SpliceTicket> = Vec::new();
    for crate_ in &dirty {
        let r = &crate_.recipe;
        if inode_stamp(&sidecar(&r.rlib, "whizzler-abi")) != r.abi_stamp || (!r.exe && image::rlib_identity(&r.rlib) != r.rlib_stamp) {
            return miss(format!("delta refused: the baseline of {} is out of date", r.krate));
        }
        let linking: Vec<&SpliceTicket> =
            bins.iter().filter(|b| paths_match(&b.output, &r.rlib) || b.rlibs.iter().any(|p| paths_match(p, &r.rlib))).collect();
        if linking.is_empty() {
            return miss(format!("{} is not linked by a recorded executable", r.krate));
        }
        for bin in linking {
            if !affected.iter().any(|a| paths_match(&a.output, &bin.output)) {
                affected.push(bin.clone());
            }
        }
    }
    if route == PatchRoute::Leaf && affected.len() != 1 {
        return miss(format!("{} executables link the change (the x86-64 path patches one)", affected.len()));
    }
    let mut targets = Vec::with_capacity(affected.len());
    for bin in affected {
        let name = display_ticket_target(bin.target.as_deref()).to_string();
        let intact = match route {
            PatchRoute::Splice => {
                let dir = ImageDir::of(&bin.output);
                if dir.has_strayed() {
                    release_stale_rlibs(&bin);
                    return miss(format!("snapshot of {name} is stale or damaged"));
                }
                // `bin_is_current` already verified `ImageLinks::read(&dir)` is `Some`.
                inode_stamp(&bin.output) == bin.stamp
            }
            PatchRoute::Leaf => leaf::snapshot_is_intact(&bin),
        };
        if !intact {
            return miss(format!("snapshot of {name} is stale or damaged"));
        }
        let Some(uplift) = cached_uplift(&bin) else {
            return miss(format!("Cargo's copy of {name} is missing or differs"));
        };
        targets.push(PatchTarget { bin, uplift });
    }
    // Every executable of the build that reads a changed source must be patched here.
    if let Some(left) = required_bins.iter().find(|r| !targets.iter().any(|t| canon(&t.uplift) == canon(r))) {
        return miss(format!("{} reads the change but has no snapshot to patch", shown(ctx, left)));
    }
    Ok(Preflight { route, dirty, affected: targets })
}

/// An executable whose published image strayed from its snapshot must be relinked for
/// real by the Cargo run that follows. Its rlibs that a live delta stands in for are
/// stale: they are removed (with their sidecars) and Cargo compiles them in full,
/// otherwise that link would fail closed and the whole build run again. The other
/// libraries lose their baselines, so a change to them compiles in full too instead of
/// producing a delta that would keep the image off its snapshot.
fn release_stale_rlibs(bin: &SpliceTicket) {
    for rlib in &bin.rlibs {
        let stale = image::live_delta(rlib).is_some();
        drop_sidecars(rlib);
        if stale {
            let _ = std::fs::remove_file(rlib);
        }
    }
}

fn canonical_or_same(path: &Path) -> PathBuf {
    canonical_clean(path)
}

fn paths_match(a: &Path, b: &Path) -> bool {
    a == b || canonical_or_same(a) == canonical_or_same(b)
}

/// True when every source file of `recipe` currently on disk is byte-for-byte identical
/// to the baseline `content_hash` recorded in `recipe.base_stamps` (an exact revert back
/// to the pristine snapshot, requiring zero compilation).
fn crate_reverted_to_baseline(recipe: &Recipe) -> bool {
    !recipe.base_stamps.is_empty()
        && recipe
            .base_stamps
            .iter()
            .all(|(path, stamp)| stamp.content_matches_file(path))
}

/// Updates `hot-state.json`'s `sources` stamps for `changed` indices after a successful
/// `HotOutcome::Patched` (edit or pristine revert), so a subsequent unchanged build hits
/// `HotOutcome::Unchanged` and a subsequent revert back to baseline always detects the
/// hash change from the patched state.
fn advance_hot_state_after_patch(delta_dir: &Path, state: &HotState, changed: &[usize]) {
    let mut updated = state.clone();
    for &idx in changed {
        let Some((path, slot)) = updated.sources.get_mut(idx) else { continue };
        let Some(stamp) = SourceStamp::of(path) else { return };
        *slot = Some(stamp);
    }
    let _ = updated.write(delta_dir);
}

/// Compiles the deltas (or drops deltas on exact revert to baseline) and publishes the
/// patched executables.
fn apply(
    ctx: &Ctx,
    plan: &BuildPlan,
    delta_dir: &Path,
    state: &HotState,
    changed: &[usize],
    ready: Preflight,
    started: Instant,
) -> HotOutcome {
    let Preflight { route, dirty, affected } = ready;
    let compile_started = Instant::now();
    let mut compiled_indices: Vec<usize> = Vec::new();
    for (idx, crate_) in dirty.iter().enumerate() {
        if crate_reverted_to_baseline(&crate_.recipe) {
            // Exact revert back to pristine baseline bytes: drop this crate's delta
            // sidecars so `graft` restores the pristine snapshot with zero compilation.
            let delta = image::delta_sidecars(&crate_.recipe.rlib);
            let _ = std::fs::remove_file(delta.object);
            let _ = std::fs::remove_file(delta.roots);
            clear_splice_skip(&crate_.recipe.rlib);
            continue;
        }
        if let Err(why) = compile_delta(ctx, plan, crate_) {
            // Clean up any partial deltas written by earlier crates in this attempt and
            // plant a skip sentinel so Cargo's `try_in_cargo_exe_splice` does not pay
            // for a second doomed delta compile + graft on these exact sources.
            for done_idx in compiled_indices {
                let delta = image::delta_sidecars(&dirty[done_idx].recipe.rlib);
                let _ = std::fs::remove_file(delta.object);
                let _ = std::fs::remove_file(delta.roots);
            }
            note_splice_skip(&crate_.recipe.rlib, &crate_.files);
            explain(ctx, &Holdback::Miss(format!("delta refused: {why}")));
            return HotOutcome::Skipped;
        }
        compiled_indices.push(idx);
    }
    let compile_us = compile_started.elapsed().as_micros() as u64;
    let compile_ms = compile_us / 1000;

    // Patch every affected executable from its pristine base with all pending deltas.
    let patch_started = Instant::now();
    let mut roots_total = 0usize;
    let mut published: Vec<String> = Vec::new();
    for PatchTarget { bin, uplift } in &affected {
        let mut objects = Vec::new();
        let mut roots = Vec::new();
        for rlib in &bin.rlibs {
            if let Some((obj, r)) = pending_delta(rlib, Some(rlib)) {
                objects.push(obj);
                roots.extend(r);
            }
        }
        if let Some((obj, r)) = pending_delta(&bin.output, None) {
            objects.push(obj);
            roots.extend(r);
        }
        let verdict = match route {
            PatchRoute::Splice => graft(&ImageDir::of(&bin.output), &bin.output, &objects, &roots),
            PatchRoute::Leaf => leaf::graft_leaf(bin, &objects, &roots),
        };
        let image = match verdict {
            GraftVerdict::Patched { image, roots } => {
                roots_total += roots;
                image
            }
            GraftVerdict::Refused(why) => {
                for crate_ in &dirty {
                    let delta = image::delta_sidecars(&crate_.recipe.rlib);
                    let _ = std::fs::remove_file(delta.object);
                    let _ = std::fs::remove_file(delta.roots);
                    note_splice_skip(&crate_.recipe.rlib, &crate_.files);
                }
                explain(ctx, &Holdback::Miss(format!("patch fell back: {why}")));
                return HotOutcome::NeedsRefresh;
            }
        };
        let publish = crate::chores::deploy::swap_into_place(&image, &bin.output).and_then(|()| {
            // Test harnesses are already patched in place (`uplift == bin.output`);
            // skip the separate `<P>/<name>` hard-link twin to avoid a no-op rename.
            if paths_match(&bin.output, uplift) {
                Ok(())
            } else {
                publish_twin(&bin.output, uplift)
            }
        });
        if let Err(e) = publish {
            let _ = std::fs::remove_file(&image);
            explain(ctx, &Holdback::Miss(format!("patch fell back: cannot publish {} ({e})", bin.output.display())));
            return HotOutcome::NeedsRefresh;
        }
        let mut record = bin.clone();
        record.stamp = inode_stamp(&bin.output);
        match route {
            PatchRoute::Splice => {
                let _ = record.write();
            }
            PatchRoute::Leaf => leaf::rewrite_record(&record),
        }
        published.push(shown(ctx, uplift));
    }
    advance_hot_state_after_patch(delta_dir, state, changed);
    let patch_us = patch_started.elapsed().as_micros() as u64;
    let patch_ms = patch_us / 1000;
    if let Some(path) = plan.env.present_value(names::TIMINGS_LOG) {
        let log = ClockLog { path: PathBuf::from(path) };
        log.append(&ClockRow::Patch { compile_us, patch_us, roots: roots_total as u32 });
    }
    let total_ms = started.elapsed().as_millis() as u64;
    for bin in &published {
        if ctx.knobs.hotedit_explain {
            ctx.voice.say_note(&lines::hotedit_patched(bin));
        }
        ctx.voice.status_pair(lines::status_fast_patched(bin, total_ms, compile_ms, patch_ms, roots_total));
    }
    HotOutcome::Patched
}

/// A recorded executable still describes what is published and linked.
fn bin_is_current(bin: &SpliceTicket, route: PatchRoute) -> bool {
    if route == PatchRoute::Leaf {
        return true;
    }
    let Some(links) = ImageLinks::read(&ImageDir::of(&bin.output)) else { return false };
    let current = links.rlibs.iter().all(|r| image::rlib_identity(&r.path) == r.stamp);
    if !current {
        // An rlib was rebuilt without relinking this executable: it is not part of the
        // last build, and its record is stale for good.
        let _ = std::fs::remove_file(image::fast_bin_path(&bin.output));
        ImageDir::of(&bin.output).forget();
    }
    current
}

/// Cargo's copy of an executable: `<P>/<name>`, or `<P>/examples/<name>` for examples
/// (the one that is the same file via hard link, else the only one holding the same bytes;
/// two look-alikes are ambiguous). For test harnesses (`target` prefixed with `"test:"`),
/// the patched output binary (`deps/<crate>-<hash>` or `build/*/*/out/<name>`) IS already
/// the final executable, so it is returned directly without an uplift copy.
pub fn uplift_path(bin: &SpliceTicket) -> Option<PathBuf> {
    let target = bin.target.as_deref()?;
    if target.starts_with(HARNESS_TARGET_PREFIX) {
        return bin.output.is_file().then(|| bin.output.clone());
    }
    let name = format!("{target}{}", std::env::consts::EXE_SUFFIX);
    let profile_dir = crate::splice::image::shelf_of(&bin.output);
    let candidates = [profile_dir.join(&name), profile_dir.join("examples").join(&name)];
    if let Some(linked) = candidates.iter().find(|c| same_inode(c, &bin.output)) {
        return Some(linked.clone());
    }
    let mut alike = candidates.into_iter().filter(|c| same_bytes(c, &bin.output));
    let first = alike.next()?;
    alike.next().is_none().then_some(first)
}

/// Hard links of one file (uses NTFS volume/file index on Windows and dev/ino on Unix).
fn same_inode(a: &Path, b: &Path) -> bool {
    whizzler_depot::same_file_identity(a, b)
}

fn same_bytes(a: &Path, b: &Path) -> bool {
    let comparable = match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.is_file() && x.len() == y.len(),
        _ => false,
    };
    comparable && matches!((whizzler_depot::digest_file(a), whizzler_depot::digest_file(b)), (Ok(p), Ok(q)) if p == q)
}

/// Makes `dest` another name of `published` (a hard link swapped in atomically), or a
/// copy where links are not possible.
fn publish_twin(published: &Path, dest: &Path) -> std::io::Result<()> {
    let twin = whizzler_depot::scratch_twin(dest);
    match std::fs::hard_link(published, &twin).and_then(|()| crate::chores::deploy::swap_into_place(&twin, dest)) {
        Ok(()) => Ok(()),
        Err(_) => {
            let _ = std::fs::remove_file(&twin);
            publish_copy(published, dest)
        }
    }
}

fn shown(ctx: &Ctx, path: &Path) -> String {
    path.strip_prefix(&ctx.cwd).unwrap_or(path).display().to_string()
}

/// Collects the compile's diagnostics; non-error warnings, notes, and internal
/// `[whizzler*]` / `[wz-*]` trace lines never falsely abort a splice, while compiler
/// errors and unexpected malformed stderr still fail closed.
struct DeltaSink {
    diagnostics: usize,
    last_trace: Option<String>,
    artifact_lines: Vec<Vec<u8>>,
    echo_trace: bool,
}

impl DiagSink for DeltaSink {
    fn stderr_line(&mut self, line: &[u8]) {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with("[whizzler-delta]") {
            self.last_trace = Some(trimmed.trim_start_matches("[whizzler-delta]").trim().to_string());
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if trimmed.starts_with("[whizzler") || trimmed.starts_with("[wz-") {
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let msg_type = obj.get("$message_type").and_then(serde_json::Value::as_str);
            if msg_type == Some("artifact") {
                self.artifact_lines.push(line.to_vec());
                return;
            }
            if msg_type == Some("future_incompat") {
                return;
            }
            if matches!(msg_type, None | Some("unused_extern"))
                && obj.get("unused_extern_names").and_then(serde_json::Value::as_array).is_some_and(Vec::is_empty)
            {
                return;
            }
            if msg_type == Some("diagnostic") {
                let non_error = matches!(
                    obj.get("level").and_then(serde_json::Value::as_str),
                    Some("warning" | "note" | "help" | "failure-note")
                );
                if !non_error {
                    self.diagnostics += 1;
                }
                return;
            }
            if !self.echo_trace {
                self.diagnostics += 1;
            }
            return;
        }
        let plain_non_error = trimmed.starts_with("warning:")
            || trimmed.starts_with("note:")
            || trimmed.starts_with("help:");
        if plain_non_error {
            return;
        }
        let plain_error = trimmed.starts_with("error:") || trimmed.starts_with("error[");
        if plain_error || !self.echo_trace {
            self.diagnostics += 1;
        } else if self.echo_trace {
            eprintln!("{trimmed}");
        }
    }

    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

/// Updates an existing parallel `-Zthreads=<N>` (`N > 1`) flag in a recorded recipe's
/// `argv` to match the current build's concurrency-scaled `CPU_ZTHREADS` (clamped to `>= 2`
/// so a `Lane::Many` recipe stays on warm `Lane::Many` workers instead of thrashing `Lane::One`).
fn refresh_zthreads_in_args(args: &mut [String], target_threads: u32) {
    let clamped = target_threads.max(2);
    let mut i = 0;
    while i < args.len() {
        if let Some(rest) = args[i].strip_prefix("-Zthreads=") {
            if rest.parse::<u32>().is_ok_and(|old| old > 1) {
                args[i] = format!("-Zthreads={clamped}");
            }
        } else if args[i] == "-Z"
            && let Some(next) = args.get_mut(i + 1)
            && let Some(rest) = next.strip_prefix("threads=")
        {
            if rest.parse::<u32>().is_ok_and(|old| old > 1) {
                *next = format!("threads={clamped}");
            }
            i += 1;
        }
        i += 1;
    }
}

/// One pruned delta compile through the pool.
fn compile_delta(ctx: &Ctx, plan: &BuildPlan, crate_: &DirtyCrate) -> Result<(), String> {
    let r = &crate_.recipe;
    let (Some(plugin), Some(recorded_plugin)) = (plan.plugin.as_deref(), r.plugin()) else {
        return Err("no plugin".to_string());
    };
    if r.engine_id().as_deref() != Some(plan.engine_id.as_str())
        || (plugin != recorded_plugin.as_path()
            && std::fs::canonicalize(plugin).ok() != std::fs::canonicalize(&recorded_plugin).ok())
    {
        return Err("the plugin changed".to_string());
    }
    let mut env = r.replay_env();
    for name in [names::TIME, names::TIMINGS_LOG, names::GENERIC_CACHE_STATS, "WHIZZLER_DELTA_TRACE", names::SESSION, names::STORE, names::CACHE_ROOT, names::GENERIC_CACHE] {
        match plan.env.get(name) {
            Some(v) => env.set(name, v),
            None => env.remove(name),
        }
    }
    env.remove(names::DELTA);
    let mut args = r.argv.clone();
    if !ctx.knobs.hotedit_prune_off && ctx.knobs.cpu_frontend.is_none() {
        // Pruned deltas compile only the edited file(s) with untouched bodies stubbed;
        // capping `-Zthreads=2` keeps them on warm `Lane::Many` workers while letting
        // 4 concurrent worktrees (`4 * 2 = 8` threads) fit cleanly on performance cores.
        refresh_zthreads_in_args(&mut args, 2);
    } else if let Some(target_threads) = plan.env.text(names::CPU_ZTHREADS).and_then(|v| v.trim().parse::<u32>().ok()) {
        refresh_zthreads_in_args(&mut args, target_threads);
    }
    let claimed = plan.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
    let order = CrewOrder {
        cwd: r.cwd.clone(),
        args,
        env: crew_env(&env),
        delta_rlib: Some(r.rlib.clone()),
        changed_files: crate_.files.clone(),
        prune_untouched: !ctx.knobs.hotedit_prune_off,
        strip_incremental: None,
        prewarm: false,
        ram_cache_mb: None,
    };
    let job = CrewJob {
        home: &ctx.home,
        self_exe: &ctx.self_exe,
        explicit_exe: ctx.knobs.pool_exe.as_deref(),
        berths: ctx.knobs.pool_size,
        rustc: &r.rustc,
        engine_id: &plan.engine_id,
        plugin,
        claimed_root: claimed.as_deref(),
        krate: &r.krate,
        env: &env,
        order,
    };
    // rustc rewrites the dep-info before analysis; keep Cargo's copy as it was.
    let kept_depinfo = r.depinfo.as_ref().and_then(|d| std::fs::read(d).ok().map(|bytes| (d.clone(), bytes)));
    let mut sink = DeltaSink { diagnostics: 0, last_trace: None, artifact_lines: Vec::new(), echo_trace: true };
    if ctx.knobs.pool_off {
        return Err("the compile pool is off".to_string());
    }
    let outcome = run_job(&job, &mut sink);
    if let Some((path, bytes)) = kept_depinfo
        && std::fs::read(&path).ok().as_deref() != Some(bytes.as_slice())
    {
        let _ = whizzler_depot::swap_in_owner_note(&path, &bytes);
    }
    match outcome {
        Ok(reply) if reply.exit_code == 0 && reply.delta_hit && sink.diagnostics == 0 => Ok(()),
        Ok(_) if sink.diagnostics > 0 => Err(format!("{} reported diagnostics", r.krate)),
        Ok(_) => Err(sink.last_trace.unwrap_or_else(|| format!("{} did not compile as a delta", r.krate))),
        Err(_) => Err("the compile pool is unavailable".to_string()),
    }
}

/// Whether `WHIZZLER_DELTA_TRACE`-style flags are on in an environment.
pub fn knob_in(env: &ConductorEnv, name: &str) -> bool {
    flag_is_on(env.get(name))
}

/// The delta directory of a shelf (for callers outside this module).
pub fn delta_dir_of(artifact: &Path) -> PathBuf {
    delta_dir_for(artifact)
}

const HOT_UNITS_LEAF: &str = "hot-units.tsv";
const HOT_UNITS_FAILED_LEAF: &str = "hot-units.failed";

/// Per-unit compilation outcome logged to the build's session directory so the front end
/// can prove when Cargo compiled zero units or only `delta_hit` units (including `Direct`
/// incremental units that bypass the depot journal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitActivity {
    Delta,
    Full,
}

/// Session-dir file recording each compiled unit's delta vs full outcome.
pub fn hot_units_log(layout: &RunDirLayout) -> PathBuf {
    layout.dir.join(HOT_UNITS_LEAF)
}

/// Sticky failure marker created if any child fails to append to `hot-units.tsv`.
pub fn hot_units_failed_marker(layout: &RunDirLayout) -> PathBuf {
    layout.dir.join(HOT_UNITS_FAILED_LEAF)
}

fn append_unit_activity_to(layout: &RunDirLayout, activity: UnitActivity) {
    use std::io::Write;
    let log = hot_units_log(layout);
    let line = match activity {
        UnitActivity::Delta => b"delta\n" as &[u8],
        UnitActivity::Full => b"full\n" as &[u8],
    };
    let mut options = std::fs::OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let wrote = options
        .create(true)
        .append(true)
        .open(&log)
        .and_then(|mut f| f.write_all(line));
    if wrote.is_err() {
        let _ = std::fs::remove_file(&log);
        let _ = std::fs::write(hot_units_failed_marker(layout), b"1\n");
    }
}

/// Appends one unit activity row to the active build's session directory (fail-closed on I/O errors).
pub fn record_unit_activity(activity: UnitActivity) {
    let Some(layout) = RunDirLayout::read_from_env() else { return };
    append_unit_activity_to(&layout, activity);
}

/// Reads all unit activity rows recorded during the last Cargo run; returns `None`
/// (fail-closed) if the session dir or log is missing, the write-failure marker exists,
/// or any line is malformed.
pub fn read_unit_activity(layout: &RunDirLayout) -> Option<Vec<UnitActivity>> {
    if !layout.dir.is_dir() || hot_units_failed_marker(layout).exists() {
        return None;
    }
    let text = std::fs::read_to_string(hot_units_log(layout)).ok()?;
    let mut out = Vec::new();
    for line in text.lines() {
        match line.trim() {
            "" => {}
            "delta" => out.push(UnitActivity::Delta),
            "full" => out.push(UnitActivity::Full),
            _ => return None,
        }
    }
    Some(out)
}

/// Captures a valid `HotState` before [`attempt`] removes `hot-state.json`, when only
/// existing `.rs` sources outside `open_packages` changed. If the subsequent Cargo run
/// compiles units solely via `delta_hit`, [`refresh_stamps_only`] updates `sources`
/// stamps in place instead of running `list_gears`.
pub fn capture_refresh_candidate(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) -> Option<HotState> {
    if ctx.knobs.hotedit_off || ctx.knobs.pool_off || plan.depot.is_none() || plan.yard_is_scratch {
        return None;
    }
    if matches!(plan.env.text(names::DELTA), Some("0" | "refresh")) {
        return None;
    }
    let is_test_build = matches!(plan.subcommand.as_str(), "test" | "t");
    if !fast_edit_applies(plan) || !hotedit_subcommand_eligible(plan) || (!is_test_build && selects_harnesses(&plan.cargo_words)) {
        return None;
    }
    if patch_route(&plan.host) == Some(PatchRoute::Leaf) && ctx.knobs.splice_off {
        return None;
    }
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    wait_for_pending_hot_state(&delta_dir);
    let state = HotState::read(&delta_dir)?;
    if cue.shape.as_deref() != Some(state.shape.as_str()) {
        return None;
    }
    if state.cwd != ctx.cwd || state.cargo_words != words_without_jobs(&plan.cargo_words) {
        return None;
    }
    if state.first_pinned_change().is_some() {
        return None;
    }
    if state.env_seen.iter().any(|(name, then)| plan.env.text(name) != then.as_deref()) {
        return None;
    }
    let changed = state.changed_sources_in(&delta_dir);
    if changed.is_empty() {
        return None;
    }
    for at in &changed {
        let (path, prev) = &state.sources[*at];
        if prev.is_none() || std::fs::metadata(path).is_err() || path.extension().is_none_or(|e| e != "rs") {
            return None;
        }
        if state.open_packages.iter().any(|pkg| path.starts_with(pkg) || path_starts_with(path, pkg)) {
            return None;
        }
    }
    Some(state)
}

/// Refreshes `sources` stamps on a previously captured `HotState` after a delta-only
/// Cargo run, avoiding a redundant `list_gears` Cargo invocation.
pub fn refresh_stamps_only(plan: &BuildPlan, post_cue: &HotCue, mut state: HotState) -> bool {
    if post_cue.shape.as_deref() != Some(state.shape.as_str()) {
        return false;
    }
    if state.first_pinned_change().is_some() {
        return false;
    }
    if state.env_seen.iter().any(|(name, then)| plan.env.text(name) != then.as_deref()) {
        return false;
    }
    for (path, stamp) in &mut state.sources {
        let (now, changed_after_start) = match std::fs::metadata(&*path) {
            Ok(meta) => {
                let modified = meta.modified().ok();
                let stamp_now = modified.and_then(|m| source_stamp_from_meta(path, &meta, m, *stamp));
                (stamp_now, meta_changed_at_or_after(&meta, post_cue.started))
            }
            Err(_) => (None, false),
        };
        if stamp.is_some() != now.is_some() {
            return false;
        }
        if now != *stamp {
            if path.extension().is_none_or(|e| e != "rs") {
                return false;
            }
            if state.open_packages.iter().any(|pkg| path.starts_with(pkg) || path_starts_with(path, pkg)) {
                return false;
            }
        }
        if now.is_some() && changed_after_start {
            return false;
        }
        *stamp = now;
    }
    let delta_dir = plan.shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    state.write(&delta_dir).is_ok()
}

/// Strips only `-C incremental=...` / `-Cincremental=...` and `-Z threads=...` /
/// `-Zthreads=...` so executable argv comparison ignores incremental/thread tuning
/// while rejecting any change to `--extern`, `-L`, `-l`, `--cfg`, or other flags.
fn normalize_exe_argv(args: &[String]) -> Vec<std::borrow::Cow<'_, str>> {
    let mut kept = Vec::with_capacity(args.len());
    let mut iter = args.iter().map(String::as_str).peekable();
    while let Some(word) = iter.next() {
        let drop_pair = match (word, iter.peek().copied()) {
            ("-C", Some(val)) => val.starts_with("incremental="),
            ("-Z", Some(val)) => val.starts_with("threads="),
            _ => false,
        };
        if drop_pair {
            let _ = iter.next();
            continue;
        }
        if word.starts_with("-Cincremental=") || word.starts_with("-Zthreads=") {
            continue;
        }
        #[cfg(target_os = "macos")]
        {
            if word.contains("/private/var/") || word.contains("/private/tmp/") {
                kept.push(std::borrow::Cow::Owned(
                    word.replace("/private/var/", "/var/").replace("/private/tmp/", "/tmp/"),
                ));
                continue;
            }
        }
        kept.push(std::borrow::Cow::Borrowed(word));
    }
    kept
}

/// Verified inputs for an in-Cargo executable delta-splice compile.
struct InCargoExeSplice {
    artifact: PathBuf,
    depinfo: Option<PathBuf>,
    bin: SpliceTicket,
    uplift: PathBuf,
    changed_files: Vec<PathBuf>,
    exact_revert: bool,
}

fn trace_exe_splice(ask: &CompileAsk<'_>, why: &str) {
    if knob_in(ask.env, "WHIZZLER_DELTA_TRACE") {
        eprintln!("[whizzler-delta] in-cargo exe splice skipped ({}): {why}", ask.affinity);
    }
}

fn args_request_json_artifacts(args: &[String]) -> bool {
    let mut iter = args.iter().map(String::as_str);
    while let Some(word) = iter.next() {
        let val = if word == "--json" {
            iter.next()
        } else {
            word.strip_prefix("--json=")
        };
        if let Some(v) = val
            && v.split(',').any(|tok| tok == "artifacts")
        {
            return true;
        }
    }
    false
}

fn prepare_in_cargo_exe_splice(ask: &CompileAsk<'_>, knobs: &Knobs) -> Option<InCargoExeSplice> {
    if knobs.hotedit_off || knobs.splice_off || knobs.pool_off {
        return None;
    }
    if matches!(ask.env.text(names::DELTA), Some("0" | "refresh")) {
        return None;
    }
    if ask.env.get(names::TREE_FRESH).is_some() || ask.env.get(names::TREE_COLD).is_some() {
        return None;
    }
    let unit = tracked_unit(ask.args, ask.cwd, ask.env)?;
    if !unit.exe {
        return None;
    }
    let host = ask.env.text(names::TC_HOST)?;
    let target = unit.line.target.as_deref().unwrap_or(host);
    if patch_route(target) != Some(PatchRoute::Splice) {
        trace_exe_splice(ask, "host does not use Mach-O/PE splice route");
        return None;
    }
    let Some(recipe) = Recipe::read(&recipe_path(&unit.artifact)) else {
        trace_exe_splice(ask, "missing baseline recipe");
        return None;
    };
    if !recipe.exe || !paths_match(&recipe.rlib, &unit.artifact) || !paths_match(&recipe.cwd, ask.cwd) {
        trace_exe_splice(ask, "recipe artifact or cwd mismatch");
        return None;
    }
    let Some(setup) = ask.env.text(names::SETUP_PRINT_ID) else {
        trace_exe_splice(ask, "missing setup print");
        return None;
    };
    if setup.is_empty() || setup != recipe.setup_print {
        trace_exe_splice(ask, "setup print mismatch");
        return None;
    }
    if recipe.engine_id().as_deref() != Some(ask.engine_id) {
        trace_exe_splice(ask, "engine_id mismatch");
        return None;
    }
    let Some(rec_plugin) = recipe.plugin() else {
        trace_exe_splice(ask, "recipe missing plugin");
        return None;
    };
    if !ask.plugin.is_file() {
        trace_exe_splice(ask, "plugin path missing on disk");
        return None;
    }
    if rec_plugin.as_path() != ask.plugin
        && std::fs::canonicalize(&rec_plugin).ok()? != std::fs::canonicalize(ask.plugin).ok()?
    {
        trace_exe_splice(ask, "plugin path mismatch");
        return None;
    }
    let abi_stamp = inode_stamp(&sidecar(&unit.artifact, "whizzler-abi"));
    if abi_stamp == "missing" || abi_stamp != recipe.abi_stamp {
        trace_exe_splice(ask, "missing or stale whizzler-abi sidecar");
        return None;
    }
    let ticket_path = image::fast_bin_path(&unit.artifact);
    let Some(bin) = std::fs::read_to_string(&ticket_path).ok().and_then(|s| SpliceTicket::parse(&s)) else {
        trace_exe_splice(ask, "missing splice ticket");
        return None;
    };
    if bin.setup != setup || !paths_match(&bin.output, &unit.artifact) || !bin_is_current(&bin, PatchRoute::Splice) {
        trace_exe_splice(ask, "splice ticket stale or rlib changed");
        return None;
    }
    let dir = ImageDir::of(&bin.output);
    // `bin_is_current` already verified `ImageLinks::read(&dir)` is `Some` (pristine
    // `dir.snap` is intact). Cargo commonly unlinks `bin.output` before invoking `rustc`
    // for a dirty executable target, so accept either a missing `bin.output` (about to be
    // recreated from `dir.snap`) or an untouched `bin.output` matching `bin.stamp`.
    let output_stamp = inode_stamp(&bin.output);
    if dir.has_strayed() || (output_stamp != "missing" && output_stamp != bin.stamp) {
        trace_exe_splice(ask, "snapshot strayed or output stamp changed");
        return None;
    }
    let is_harness = bin.target.as_deref().is_some_and(|t| t.starts_with(HARNESS_TARGET_PREFIX));
    let uplift = if is_harness {
        bin.output.clone()
    } else {
        uplift_path(&bin).unwrap_or_else(|| bin.output.clone())
    };
    if normalize_exe_argv(ask.args) != normalize_exe_argv(&recipe.argv) {
        trace_exe_splice(ask, "normalized rustc argv changed");
        return None;
    }
    let Ok(changed_files) = recipe_changed_and_check(&recipe, ask.args, ask.env) else {
        trace_exe_splice(ask, "non-diffable input, env-dep, or --cfg changed");
        return None;
    };
    if changed_files.is_empty() || changed_files.iter().any(|p| p.extension().is_none_or(|e| e != "rs")) {
        trace_exe_splice(ask, "no changed .rs files or non-.rs file changed");
        return None;
    }
    if splice_skip_matches(&unit.artifact, &changed_files) {
        trace_exe_splice(ask, "matched prior splice-skip sentinel");
        return None;
    }
    let exact_revert = !recipe.base_stamps.is_empty()
        && recipe
            .base_stamps
            .iter()
            .all(|(path, stamp)| stamp.content_matches_file(path));
    let depinfo = unit.line.depinfo_path().map(|d| ask.cwd.join(d)).or(recipe.depinfo);
    Some(InCargoExeSplice { artifact: unit.artifact, depinfo, bin, uplift, changed_files, exact_revert })
}

/// Attempts an in-Cargo executable delta compile + patch-link splice before falling back
/// to a full compile. Returns `Some((artifact, verdict))` only when the pruned delta
/// compiled cleanly with zero diagnostics (or an exact revert restored pristine base
/// bytes with zero compilation) and the patched executable was published.
pub fn try_in_cargo_exe_splice(
    ask: &CompileAsk<'_>,
    home: &Path,
    self_exe: &Path,
    knobs: &Knobs,
    sink: &mut dyn DiagSink,
) -> Option<(PathBuf, PoolVerdict)> {
    let ready = prepare_in_cargo_exe_splice(ask, knobs)?;
    let kept_depinfo = ready
        .depinfo
        .as_ref()
        .and_then(|d| std::fs::read(d).ok().map(|bytes| (d.clone(), bytes)));
    let restore_depinfo = |touch_fresh: bool| {
        if let Some((path, bytes)) = &kept_depinfo {
            if std::fs::read(path).ok().as_deref() != Some(bytes.as_slice()) {
                let _ = whizzler_depot::swap_in_owner_note(path, bytes);
            } else if touch_fresh {
                let _ = std::fs::File::options().write(true).open(path).and_then(|f| f.set_modified(SystemTime::now()));
            }
        }
    };
    let drop_exe_delta = |artifact: &Path| {
        let delta = image::delta_sidecars(artifact);
        let _ = std::fs::remove_file(delta.object);
        let _ = std::fs::remove_file(delta.roots);
    };

    // Clear any stale exe delta sidecars so an old object can never be reused.
    drop_exe_delta(&ready.artifact);

    let mut objects = Vec::new();
    let mut roots = Vec::new();
    for rlib in &ready.bin.rlibs {
        if let Some((obj, r)) = pending_delta(rlib, Some(rlib)) {
            objects.push(obj);
            roots.extend(r);
        }
    }

    let (compile_ms, artifact_lines) = if ready.exact_revert {
        let mut synthetic = Vec::new();
        if args_request_json_artifacts(ask.args) {
            if let Some(dep) = &ready.depinfo {
                let line = format!(
                    "{}\n",
                    serde_json::json!({"$message_type": "artifact", "artifact": dep.to_string_lossy(), "emit": "dep-info"})
                );
                synthetic.push(line.into_bytes());
            }
            let line = format!(
                "{}\n",
                serde_json::json!({"$message_type": "artifact", "artifact": ready.bin.output.to_string_lossy(), "emit": "link"})
            );
            synthetic.push(line.into_bytes());
        }
        (0.0, synthetic)
    } else {
        let mut env = ask.env.clone();
        env.remove(names::DELTA);
        env.remove(names::SPLICE_COLD);
        let ram_cache_mb = env
            .text(names::RAM_CACHE_MB)
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|mb| *mb > 0);
        let args = drop_incremental(ask.args);
        let claimed = ask.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
        let order = CrewOrder {
            cwd: ask.cwd.to_path_buf(),
            args,
            env: crew_env(&env),
            delta_rlib: Some(ready.artifact.clone()),
            changed_files: ready.changed_files,
            prune_untouched: !knobs.hotedit_prune_off,
            strip_incremental: None,
            prewarm: false,
            ram_cache_mb,
        };
        let job = CrewJob {
            home,
            self_exe,
            explicit_exe: knobs.pool_exe.as_deref(),
            berths: knobs.pool_size,
            rustc: ask.rustc,
            engine_id: ask.engine_id,
            plugin: ask.plugin,
            claimed_root: claimed.as_deref(),
            krate: ask.affinity,
            env: &env,
            order,
        };

        let mut delta_sink = DeltaSink {
            diagnostics: 0,
            last_trace: None,
            artifact_lines: Vec::new(),
            echo_trace: knob_in(ask.env, "WHIZZLER_DELTA_TRACE"),
        };
        let outcome = run_job(&job, &mut delta_sink);
        let Ok(reply) = outcome else {
            trace_exe_splice(ask, "pool run_job unavailable");
            drop_exe_delta(&ready.artifact);
            restore_depinfo(false);
            return None;
        };
        if reply.exit_code != 0 || !reply.delta_hit || delta_sink.diagnostics > 0 {
            trace_exe_splice(
                ask,
                delta_sink
                    .last_trace
                    .as_deref()
                    .unwrap_or("delta compile did not produce a clean delta hit"),
            );
            drop_exe_delta(&ready.artifact);
            restore_depinfo(false);
            return None;
        }
        if let Some((exe_obj, exe_roots)) = pending_delta(&ready.bin.output, None) {
            objects.push(exe_obj);
            roots.extend(exe_roots);
        }
        let mut lines = delta_sink.artifact_lines;
        if args_request_json_artifacts(ask.args) {
            let has_link = lines.iter().any(|l| {
                std::str::from_utf8(l).is_ok_and(|s| s.contains("\"emit\":\"link\""))
            });
            if !has_link {
                let line = format!(
                    "{}\n",
                    serde_json::json!({"$message_type": "artifact", "artifact": ready.bin.output.to_string_lossy(), "emit": "link"})
                );
                lines.push(line.into_bytes());
            }
        }
        (reply.compile_ms, lines)
    };

    let image = match graft(&ImageDir::of(&ready.bin.output), &ready.bin.output, &objects, &roots) {
        GraftVerdict::Patched { image, .. } => image,
        GraftVerdict::Refused(why) => {
            trace_exe_splice(ask, &format!("graft refused: {why}"));
            drop_exe_delta(&ready.artifact);
            restore_depinfo(false);
            return None;
        }
    };
    let publish = crate::chores::deploy::swap_into_place(&image, &ready.bin.output).and_then(|()| {
        if paths_match(&ready.bin.output, &ready.uplift) {
            Ok(())
        } else {
            publish_twin(&ready.bin.output, &ready.uplift)
        }
    });
    if publish.is_err() {
        trace_exe_splice(ask, "failed to publish patched executable");
        let _ = std::fs::remove_file(&image);
        drop_exe_delta(&ready.artifact);
        restore_depinfo(false);
        return None;
    }
    let mut record = ready.bin;
    record.stamp = inode_stamp(&record.output);
    let _ = record.write();
    restore_depinfo(true);
    for line in &artifact_lines {
        sink.stderr_line(line);
    }
    Some((ready.artifact, PoolVerdict::Done { exit: 0, compile_ms, delta_hit: true }))
}

#[cfg(test)]
mod tests;
