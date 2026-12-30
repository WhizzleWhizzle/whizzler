//! Whole-tree restore (§11.8): plan before Cargo, try instead of Cargo, record after
//! a successful build, and the detached recorder.

pub(crate) mod codec;
pub(crate) mod companion;
pub(crate) mod gitdir;
mod hotfeed;
mod gitsha1;
mod index;
mod index_plat;
pub(crate) mod inputs;
mod key;
mod noop_seal;
mod pack;
mod recorder;
mod scriptfeeds;
mod status;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime};

use wz_runtime::conductor::env_registry::{default_on_flag_is_on, env_flag};
use wz_runtime::conductor::sha256::Sha256;

pub use recorder::{listing_reports_compile, listing_stderr_excerpt, run_cast_recorder, LISTING_ONLY_ENV};
pub use hotfeed::{build_env_names, dep_info_inputs, frozen_roots, hot_shape_print, listed_test_metadata, listed_units, script_link_feeds, HotShapeFacts, ListedBuildScript, ListedHarness, ListedTestMeta, ListedUnit, UnitRole};
pub use scriptfeeds::{script_watches, ScriptWatch};

use self::codec::{
    artifact_rel_is_safe, leaf_is_safe, unescape_text, CastArtifact, CastRecord, SeenInput,
    SeenPrint, BUILD_DIR, CAST_RECORD_LIMIT_BYTES, DEPS_DIR, EXAMPLES_DIR, OUT_DIR,
};
use self::gitdir::{discover, read_head, tracked_paths, tree_of, GitPlace, GIT_REDIRECT_VARS};
use self::inputs::{env_inputs, gather_env_names, gather_seen_with_seeds, frozen_prefixes, print_of, seen_path, SeenScope, SeenStop, StatSeed};
use self::inputs::{print_of_with_max_mtime_cached, DirStatCacheCtx};
use self::scriptfeeds::{script_feeds_with_seeds, FeedScope};
use self::key::{
    bound_key, cargo_config_files, cargo_config_files_from, cargo_config_files_from_contents, config_arg_contents,
    portable_key, registry_class, shaping_env, ExeIdentity, KeyFacts, RigProfile,
};
use self::noop_seal::{
    read_noop_seal, scrub_dirty_seed_shelf, shelf_is_cold_for_dirty_seed, target_dir_from_words,
    verify_noop_seal, write_noop_seal_from_record, write_noop_seal_from_scene,
};
use crate::cow::{reflink_or_fail, clones_switched_off, duplicate_into};
use crate::fault::DepotError;
use crate::fsguard::{
    dock_leaf, has_exec_bit, has_quiesced, mint_owner_file, next_seq, open_regular_unfollowed, open_unfollowed, read_capped,
    refresh_mtime, replace_file_moving_locked_aside, swap_in_owner_note, chmod_path, InodeStamp,
};
use crate::hexkey::{HexKey, STREAM_CHUNK_BYTES};
use crate::latch::LatchKind;
use crate::layout::{dock_shard, sharded_path, Depot, AREA_BARE, AREA_CASTS, AREA_DOCK, AREA_WZ};
use crate::notices::{
    cast_not_applicable, cast_not_recorded, cast_planned_by_index, cast_planned_by_status, cast_recorded, cast_refused_env,
    cast_refused_input, cast_refused_object, cast_refused_symlink, say_cast_restored, say_cast_trace,
};

const ENV_REPLAY: &str = "WHIZZLER_REPLAY";
pub(crate) const ENV_REPLAY_TRACE: &str = "WHIZZLER_REPLAY_TRACE";
const ENV_TIMINGS_LOG: &str = "WHIZZLER_TIMINGS_LOG";
const ENV_CARGO_HOME: &str = "CARGO_HOME";
const TARGET_DIR_VARS: [&str; 2] = ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR"];
const HEAD_MARK_LEAF: &str = ".wz-cast-head";
const NOOP_SEAL_LEAF: &str = ".wz-noop-seal";
const NOOP_SEAL_FORMAT: u64 = 2;
const NOOP_SEAL_LIMIT_BYTES: u64 = 16 << 20;
const CAST_STAT_CACHE_LEAF: &str = "cast-seen-stat.v1";
const CAST_STAT_CACHE_DIR: &str = "cast-seen-stat";
const CAST_STAT_CACHE_HEADER: &str = "whizzler-cast-stat 1";
const CAST_STAT_CACHE_MAGIC: &[u8; 8] = b"WZCS\x02\0\0\0";
const CAST_STAT_CACHE_LIMIT_BYTES: u64 = 16 << 20;
const CAST_STAT_CACHE_MAX_ENTRIES: usize = 50_000;
const CAST_MTIME_REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);
pub(crate) const CAST_SNAPSHOTS_DIR: &str = "cast-snapshots";
const CAST_SNAPSHOT_META_MAGIC: &[u8; 8] = b"WZSS\x01\0\0\0";
pub(crate) const CAST_SNAPSHOT_META_BYTES: usize = 96;
const RESTORE_PARALLEL_FROM_COUNT: usize = 16;
const RESTORE_THREADS_COUNT: usize = 8;
const ARTIFACT_CHECK_PARALLEL_FROM_COUNT: usize = 48;
const ARTIFACT_CHECK_THREADS_COUNT: usize = 8;
const ARTIFACT_CHECK_MIN_PER_THREAD: usize = 16;
const INPUT_CHECK_PARALLEL_FROM_COUNT: usize = 128;
const INPUT_CHECK_THREADS_COUNT: usize = 8;
const LOCK_LEAF: &str = "Cargo.lock";
const DEFAULT_YARD_LEAF: &str = "target";
const BUILD_WORDS: [&str; 2] = ["build", "b"];
const CHECK_WORDS: [&str; 2] = ["check", "c"];
const TEST_WORDS: [&str; 2] = ["test", "t"];
const NO_RUN_WORD: &str = "--no-run";
const DOC_WORD: &str = "--doc";
const REFUSED_WORDS: [&str; 6] = ["--help", "-h", "--verbose", "-v", "-vv", "-Z"];
const REFUSED_PREFIXES: [&str; 8] = [
    "--artifact-dir", "--build-plan", "--manifest-path", "--message-format", "--out-dir", "--timings", "--unit-graph", "-Z",
];
const LISTING_FORMAT_WORD: &str = "--message-format=json-render-diagnostics";
const LISTING_FORMAT_PREFIX: &str = "--message-format";
const QUIET_WORDS: [&str; 2] = ["--quiet", "-q"];
const WORDS_END: &str = "--";
const ARTIFACT_REASON: &str = "compiler-artifact";
const CUSTOM_BUILD_KIND: &str = "custom-build";
const DEP_INFO_EXT: &str = "d";
const RESTORED_EXEC_MODE: u32 = 0o755;
const RESTORED_FILE_MODE: u32 = 0o644;
const OBJECT_EXEC_MODE: u32 = 0o555;
const OBJECT_FILE_MODE: u32 = 0o444;
const INDEX_REFRESH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Facts only Cargo knows, supplied by the binary.
pub trait CargoFacts {
    /// Does a Cargo config reachable from `dir` set a target directory?
    fn config_moves_yard(&self, dir: &Path) -> bool;
    /// The canonical workspace root of `dir`.
    fn tree_top(&self, dir: &Path) -> Option<PathBuf>;
}

/// Everything planning needs (§11.8.1).
pub struct CastRequest<'a> {
    pub cargo_words: &'a [OsString],      // original order, whizzler flags removed
    pub subcommand: &'a str,
    pub profile: &'a str,
    pub targets: &'a [String],
    pub quiet: bool,
    pub uncached: bool,
    pub timings_active: bool,
    pub compiler_banner: &'a str,          // `rustc -vV` text
    pub setup_print: &'a str,              // §3.9.3
    pub handed_env: &'a [(OsString, OsString)], // the complete environment Cargo will receive (ConductorEnv::pairs); ruling a
    /// Files the build's compiler flags name (RUSTFLAGS and friends, `@argfiles`, config
    /// `rustflags`), as (spelling, content SHA). Keyed like the unit key keys them.
    pub flag_files: &'a [(String, String)],
    pub cwd: &'a Path,
    pub facts: &'a dyn CargoFacts,
    /// Pre-discovered existing `.cargo/config{,.toml}` and `$CARGO_HOME/config{,.toml}`
    /// paths (in Cargo's precedence order). When `Some`, avoids re-walking ancestor dirs.
    pub cargo_config_paths: Option<&'a [PathBuf]>,
    /// Pre-discovered and already-read `.cargo/config{,.toml}` and `$CARGO_HOME/config{,.toml}`
    /// raw contents (in Cargo's precedence order). When `Some`, hashes these bytes directly
    /// without re-reading the filesystem; when `None`, falls back to `cargo_config_paths`
    /// or walking ancestor dirs.
    pub cargo_config_contents: Option<&'a [(PathBuf, Vec<u8>)]>,
    /// Pre-canonicalized `cwd` when the caller already resolved it.
    pub canonical_cwd: Option<&'a Path>,
}

/// A record found while planning.
#[derive(Clone, Debug)]
struct FoundCast {
    key: HexKey,
    path: PathBuf,
    record: CastRecord,
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    record_digest: HexKey,
    mtime: Option<SystemTime>,
}

/// The outcome of planning: keys, directories, `HEAD`, the found record (if any)
/// and whether recording is suppressed.
#[derive(Clone, Debug)]
pub struct CastPlan {
    portable: HexKey,
    bound: HexKey,
    checkout_top: PathBuf,
    checkout_given: PathBuf,
    tree_top: PathBuf,
    yard: PathBuf,
    shelf: PathBuf,
    profile: String,
    subcommand: String,
    test_mode: bool,
    head: String,
    git_dir: PathBuf,
    common_dir: PathBuf,
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux", target_os = "windows")), allow(dead_code))]
    max_tracked_mtime_ns: Option<i128>,
    pre_build_index_mtime: Option<SystemTime>,
    found: Option<FoundCast>,
    /// True when `<shelf>/.wz-noop-seal` matches `(bound, head)` on a clean tree.
    noop_sealed: bool,
    /// Non-empty when a fresh/cold dirty worktree is being seeded from its matching `HEAD` ancestor cast.
    dirty_paths: Vec<String>,
    suppressed: bool,
    cargo_env: Vec<(OsString, OsString)>,
}

impl CastPlan {
    /// The profile directory.
    pub fn shelf(&self) -> &Path {
        &self.shelf
    }

    /// The target directory.
    pub fn yard(&self) -> &Path {
        &self.yard
    }

    /// The Git worktree root (base for `dirty_paths`).
    pub fn checkout_top(&self) -> &Path {
        &self.checkout_top
    }

    pub fn holds_record(&self) -> bool {
        self.found.is_some()
    }

    /// True when a verified no-op seal candidate matched during planning.
    pub fn holds_noop_seal(&self) -> bool {
        self.noop_sealed
    }

    /// True when this plan seeds a cold dirty worktree from its matching `HEAD` ancestor cast.
    pub fn is_dirty_seed(&self) -> bool {
        !self.dirty_paths.is_empty()
    }

    /// Dirty relative paths detected when seeding from an ancestor cast (empty for clean trees).
    pub fn dirty_paths(&self) -> &[String] {
        &self.dirty_paths
    }

    /// True when this plan targets `cargo check` / `c`.
    pub fn is_check(&self) -> bool {
        CHECK_WORDS.contains(&self.subcommand.as_str())
    }

    /// Returns `true` if the matched replay record depends on any `CCACHE_*` environment
    /// variable (so early replay defers until `nativecc::prepare` populates them).
    pub fn record_watches_ccache(&self) -> bool {
        self.found.as_ref().is_some_and(|found| {
            found.record.env.iter().any(|(name, _)| name.starts_with("CCACHE_"))
        })
    }

    /// Config changed during retries (§2.6): never record under this plan.
    pub fn suppress(&mut self) {
        self.suppressed = true;
    }

    /// Returns `true` when recording was suppressed (e.g. configuration changed during retries).
    pub fn is_suppressed(&self) -> bool {
        self.suppressed
    }

    /// Refreshes `.git/index` stat-cache entries quietly before Cargo starts (non-fatal,
    /// bounded timeout) and snapshots `<git_dir>/index`'s mtime so a mid-build rewrite by
    /// tools such as `git describe --dirty` can be detected during post-build listing.
    pub fn refresh_git_index(&mut self) {
        let _ = gitdir::refresh_index(&self.checkout_top, INDEX_REFRESH_TIMEOUT);
        self.pre_build_index_mtime = gitdir::index_mtime(&self.git_dir);
    }

    /// Snapshots `<git_dir>/index`'s mtime via a single `stat` without spawning `git`.
    /// Used on cold builds where `GIT_OPTIONAL_LOCKS=0` already prevents read-only Git
    /// probes from rewriting the index.
    pub fn snapshot_git_index_mtime(&mut self) {
        self.pre_build_index_mtime = gitdir::index_mtime(&self.git_dir);
    }

    /// True when `<git_dir>/index` existed before Cargo ran and its mtime changed.
    pub fn index_mtime_changed(&self) -> bool {
        matches!(
            (self.pre_build_index_mtime, gitdir::index_mtime(&self.git_dir)),
            (Some(before), Some(after)) if after != before
        )
    }

    /// Verifies that `HEAD` is unchanged and the work tree is still clean, returning
    /// `HEAD`'s tree object id.
    pub fn verify_clean_head_tree(&self) -> Result<String, String> {
        let head = discover(&self.checkout_top).and_then(|place| read_head(&place));
        if head.as_deref() != Some(self.head.as_str()) {
            return Err("HEAD changed".to_string());
        }
        if status::tree_is_clean(&self.checkout_top, &self.yard) != Some(true) {
            return Err("the work tree is dirty".to_string());
        }
        tree_of(&self.checkout_top, &self.head).ok_or_else(|| "the tree id cannot be read".to_string())
    }

    /// The listing re-run: build args + `--message-format=json-render-diagnostics` + `--quiet`, each added only if absent (§12.8).
    pub fn lister_words(&self, invocation_words: &[OsString]) -> Vec<OsString> {
        let split = invocation_words.iter().position(|w| w == WORDS_END).unwrap_or(invocation_words.len());
        let (head, tail) = invocation_words.split_at(split);
        let mut out = head.to_vec();
        if !head.iter().any(|w| w.to_str().is_some_and(|s| s.starts_with(LISTING_FORMAT_PREFIX))) {
            out.push(OsString::from(LISTING_FORMAT_WORD));
        }
        if !head.iter().any(|w| QUIET_WORDS.iter().any(|q| w == q)) {
            out.push(OsString::from(QUIET_WORDS[0]));
        }
        out.extend_from_slice(tail);
        out
    }

    fn capture_scene(&self) -> CaptureScene {
        CaptureScene {
            portable: self.portable,
            bound: self.bound,
            needles: root_needles(&self.checkout_top, &self.checkout_given),
            checkout_top: self.checkout_top.clone(),
            tree_top: self.tree_top.clone(),
            yard: self.yard.clone(),
            shelf: self.shelf.clone(),
            subcommand: self.subcommand.clone(),
            test_mode: self.test_mode,
            head: self.head.clone(),
        }
    }
}

pub enum CastTry {
    /// Verified content-hashed no-op seal matched in place: zero Cargo, zero re-cloning.
    NoOpSealed { artifacts: usize },
    /// Clean worktree restored from a cached cast.
    Restored { artifacts: usize, hot_state_restored: bool, hot_shape: Option<String> },
    /// Fresh/cold dirty worktree seeded via CoW from its matching `HEAD` ancestor cast;
    /// caller should proceed to `hotedit` or Cargo to rebuild only the dirty delta.
    DirtySeeded {
        artifacts: usize,
        hot_state_restored: bool,
        hot_shape: Option<String>,
        dirty_paths: Vec<String>,
    },
    NotRestored,
}

pub enum CastRecording {
    Recorded { artifacts: usize },
    NotRecorded(String),
}

/// The listing command: re-run by the build's own process before it exits, never by
/// the detached recorder.
pub struct Lister {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    /// The complete environment of the listing child: the environment the build's Cargo
    /// received, role markers included, so the listing is a true no-op. The recorder
    /// process itself never carries the markers (§12.7).
    /// Empty means "inherit the caller's environment".
    pub base_env: Vec<(OsString, OsString)>,
    /// Changes applied on top of `base_env` (`None` removes the variable).
    pub env: Vec<(OsString, Option<OsString>)>,
    pub cwd: PathBuf,
}

impl Lister {
    /// Returns a copy of this listing command with `__WHIZZLER_LISTING` explicitly removed.
    pub fn without_listing_only(&self) -> Lister {
        let mut env: Vec<(OsString, Option<OsString>)> = self
            .env
            .iter()
            .filter(|(name, _)| !name.to_str().is_some_and(|n| n.eq_ignore_ascii_case(LISTING_ONLY_ENV)))
            .cloned()
            .collect();
        env.push((OsString::from(LISTING_ONLY_ENV), None));
        Lister {
            program: self.program.clone(),
            args: self.args.clone(),
            base_env: self.base_env.clone(),
            env,
            cwd: self.cwd.clone(),
        }
    }
}

/// Is cast tracing on (`WHIZZLER_REPLAY_TRACE`)?
pub(crate) fn trace_on() -> bool {
    env_flag(ENV_REPLAY_TRACE)
}

fn trace(text: &str) {
    if trace_on() {
        say_cast_trace(text);
    }
}

/// Caches `ExeIdentity::current()` for the lifetime of the process so repeated
/// `plan_cast` calls avoid redundant `current_exe()` and `stat` syscalls.
fn current_exe_identity() -> ExeIdentity {
    static EXE_IDENTITY: std::sync::OnceLock<ExeIdentity> = std::sync::OnceLock::new();
    EXE_IDENTITY.get_or_init(ExeIdentity::current).clone()
}

/// A value from a Cargo environment (the last setting wins; names are
/// case-insensitive on Windows).
pub(crate) fn env_of(env: &[(OsString, OsString)], name: &str) -> Option<OsString> {
    env.iter()
        .rev()
        .find(|(n, _)| if cfg!(windows) { n.to_str().is_some_and(|n| n.eq_ignore_ascii_case(name)) } else { n == name })
        .map(|(_, v)| v.clone())
}

/// `dev`/`test` → `debug`, `bench` → `release`, anything else → itself.
fn profile_folder(profile: &str) -> &str {
    match profile {
        "dev" | "test" => "debug",
        "bench" => "release",
        other => other,
    }
}

/// The work-tree root as it may appear inside artifacts (canonical and as given).
fn root_needles(canonical: &Path, given: &Path) -> Vec<Vec<u8>> {
    let mut needles = Vec::new();
    let mut push = |bytes: Vec<u8>| {
        if !bytes.is_empty() && !needles.contains(&bytes) {
            needles.push(bytes);
        }
    };
    push(key::os_bytes(canonical.as_os_str()));
    push(key::os_bytes(given.as_os_str()));
    #[cfg(windows)]
    {
        // Rust PE binaries embed UTF-8 paths without the `\\?\` verbatim prefix.
        for path in [canonical, given] {
            if let Some(text) = path.to_str() {
                push(text.as_bytes().to_vec());
                if let Some(stripped) = text.strip_prefix(r"\\?\") {
                    push(stripped.as_bytes().to_vec());
                }
            }
        }
    }
    needles
}

fn is_test_subcommand(subcommand: &str) -> bool {
    TEST_WORDS.contains(&subcommand)
}

fn is_check_subcommand(subcommand: &str) -> bool {
    CHECK_WORDS.contains(&subcommand)
}

fn subcommand_allowed(subcommand: &str, cargo_words: &[OsString]) -> Result<(), String> {
    if BUILD_WORDS.contains(&subcommand) || is_check_subcommand(subcommand) {
        return Ok(());
    }
    if is_test_subcommand(subcommand) {
        if cargo_words.iter().any(|w| w == WORDS_END) {
            return Err("test-runner arguments (`--`) are used".to_string());
        }
        if !cargo_words.iter().any(|w| w == NO_RUN_WORD) {
            return Err(format!("`{subcommand}` without `{NO_RUN_WORD}` runs tests"));
        }
        if cargo_words.iter().any(|w| w == DOC_WORD) {
            return Err(format!("`{DOC_WORD}` is used"));
        }
        return Ok(());
    }
    Err(format!("`{subcommand}` is not a build"))
}

fn word_is_refused(word: &OsStr) -> Option<String> {
    let text = word.to_string_lossy();
    let refused = REFUSED_WORDS.contains(&text.as_ref()) || REFUSED_PREFIXES.iter().any(|p| text.starts_with(p));
    refused.then(|| format!("{text} is used"))
}

fn write_head_mark(shelf: &Path, head: &str) {
    let path = shelf.join(HEAD_MARK_LEAF);
    let body = format!("{head}\n");
    match std::fs::write(&path, &body) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let _ = std::fs::create_dir_all(shelf);
            let _ = std::fs::write(&path, &body);
        }
        Err(_) => {}
    }
}

/// How cleanliness was decided.
enum Cleanliness {
    #[cfg_attr(not(unix), allow(dead_code))]
    ByIndex { hashed: usize },
    ByStatus { ms: u128 },
    /// Cold dirty worktree eligible for ancestor `HEAD` cast seeding.
    DirtySeed { dirty_count: usize },
    /// No cast record exists in the depot yet: skip pre-build `git status` and let
    /// post-build recording verify cleanliness.
    Deferred,
}

impl Depot {
    /// Creates a handle for a root already verified `Ready` and canonicalized by
    /// [`crate::claim_root`], avoiding redundant `inspect_root` and `canonicalize`.
    pub fn from_claimed(claimed: crate::ClaimedRoot) -> Depot {
        let depot = Depot::at(claimed.into_real());
        let _ = depot.inner.real_root.set(depot.inner.root.clone());
        let _ = depot.inner.claimed.set(());
        depot
    }

    pub fn plan_cast(&self, req: &CastRequest<'_>) -> Option<CastPlan> {
        let started = Instant::now();
        match self.plan_inner(req) {
            Ok((plan, how)) => {
                let ms = started.elapsed().as_millis();
                trace(&match how {
                    Cleanliness::ByIndex { hashed } => cast_planned_by_index(ms, hashed),
                    Cleanliness::ByStatus { ms: status_ms } => cast_planned_by_status(ms, status_ms),
                    Cleanliness::DirtySeed { dirty_count } => {
                        format!("planned dirty-worktree ancestor seed in {ms} ms ({dirty_count} dirty path(s))")
                    }
                    Cleanliness::Deferred => format!("planned in {ms} ms (no cached cast; cleanliness deferred to recorder)"),
                });
                Some(plan)
            }
            Err(why) => {
                trace(&cast_not_applicable(&why));
                None
            }
        }
    }

    fn plan_inner(&self, req: &CastRequest<'_>) -> Result<(CastPlan, Cleanliness), String> {
        let env = req.handed_env;
        if !default_on_flag_is_on(env_of(env, ENV_REPLAY).as_deref()) {
            return Err(format!("{ENV_REPLAY} is off"));
        }
        if req.uncached {
            return Err("the build is uncached".to_string());
        }
        if req.timings_active || env_of(env, ENV_TIMINGS_LOG).is_some_and(|v| !v.is_empty()) {
            return Err("a timing log is active".to_string());
        }
        subcommand_allowed(req.subcommand, req.cargo_words)?;
        if let Some(why) = req.cargo_words.iter().find_map(|w| word_is_refused(w)) {
            return Err(why);
        }
        if req.targets.len() > 1 {
            return Err("more than one --target".to_string());
        }
        if req.facts.config_moves_yard(req.cwd) {
            return Err("a Cargo config sets the target directory".to_string());
        }
        // Safer choice: Git redirected away from the discovered repository is never trusted.
        if let Some(var) = GIT_REDIRECT_VARS.iter().find(|v| env_of(env, v).is_some() || std::env::var_os(v).is_some()) {
            return Err(format!("{var} is set"));
        }
        self.ensure_claimed().map_err(|e| format!("the depot is not ready ({e})"))?;
        let cwd = match req.canonical_cwd {
            Some(canon) => canon.to_path_buf(),
            None => std::fs::canonicalize(req.cwd).map_err(|e| format!("the working directory cannot be resolved ({e})"))?,
        };
        let cwd_was_canonical = cwd == req.cwd;
        let tree_top = req.facts.tree_top(&cwd).ok_or("there is no workspace root")?;
        let lock_bytes = std::fs::read(tree_top.join(LOCK_LEAF)).map_err(|_| "there is no readable Cargo.lock".to_string())?;
        let place = discover(&cwd).ok_or("there is no Git work tree")?;
        let head = read_head(&place).ok_or("HEAD cannot be resolved")?;
        let checkout_top = place.checkout_top.clone();
        let checkout_given = if cwd_was_canonical {
            checkout_top.clone()
        } else {
            discover(req.cwd).map(|p| p.checkout_top).unwrap_or_else(|| checkout_top.clone())
        };
        let rel_cwd = cwd.strip_prefix(&checkout_top).map_err(|_| "the working directory is outside the work tree")?;
        let rel_cwd = rel_cwd.to_str().ok_or("a path is not valid UTF-8")?.replace('\\', "/");

        let cli_target_dir = target_dir_from_words(req.cargo_words);
        let yard = match cli_target_dir.or_else(|| TARGET_DIR_VARS.iter().find_map(|v| env_of(env, v).filter(|x| !x.is_empty()))) {
            Some(dir) => {
                let raw = crate::fsguard::lexical_normalise(&cwd.join(dir));
                std::fs::canonicalize(&raw).unwrap_or_else(|_| canonical_longest_existing(&raw))
            }
            None => {
                let raw = tree_top.join(DEFAULT_YARD_LEAF);
                match std::fs::canonicalize(&raw) {
                    Ok(real) => real,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound
                            && matches!(
                                std::fs::symlink_metadata(&raw),
                                Err(m) if m.kind() == std::io::ErrorKind::NotFound
                            ) =>
                    {
                        raw
                    }
                    Err(_) => canonical_longest_existing(&raw),
                }
            }
        };
        let mut shelf = yard.clone();
        if let Some(target) = req.targets.first() {
            shelf.push(target);
        }
        shelf.push(profile_folder(req.profile));
        let real_root = self.real_root();
        let paths = [&cwd, &tree_top, &checkout_top, &checkout_given, &yard, &shelf, &real_root];
        if paths.iter().any(|p| p.to_str().is_none()) {
            return Err("a path is not valid UTF-8".to_string());
        }

        let lookup = |name: &str| env_of(env, name);
        let cargo_configs = match (req.cargo_config_contents, req.cargo_config_paths) {
            (Some(contents), _) => cargo_config_files_from_contents(contents, &checkout_top),
            (None, Some(paths)) => cargo_config_files_from(paths, &checkout_top),
            (None, None) => {
                let cargo_home = lookup(ENV_CARGO_HOME)
                    .map(PathBuf::from)
                    .or_else(|| crate::whereabouts::user_home_with(&lookup).map(|h| h.join(".cargo")));
                cargo_config_files(&cwd, &checkout_top, cargo_home.as_deref())
            }
        };
        let facts = KeyFacts {
            head: &head,
            rel_cwd: &rel_cwd,
            lock_bytes: &lock_bytes,
            cargo_words: req.cargo_words,
            config_args: config_arg_contents(req.cargo_words, &cwd),
            profile: req.profile,
            targets: req.targets,
            compiler_banner: req.compiler_banner,
            setup_print: req.setup_print,
            exe: current_exe_identity(),
            shaping: shaping_env(env, &registry_class),
            cargo_configs,
            flag_files: req.flag_files,
            host: RigProfile::current(),
        };
        let portable = portable_key(&facts);
        let bound = bound_key(&portable, &checkout_top);
        let found = self.load_cast(&portable).or_else(|| self.load_cast(&bound));
        let noop_seal_candidate = read_noop_seal(&shelf)
            .is_some_and(|s| s.bound == bound && s.head == head && s.subcommand == req.subcommand);

        let place = GitPlace { checkout_top: checkout_top.clone(), ..place };
        let (how, max_tracked_mtime_ns, dirty_paths) = if found.is_some() || noop_seal_candidate {
            self.judge_cleanliness_or_dirty_seed(&place, &yard, &shelf, found.as_ref())?
        } else {
            (Cleanliness::Deferred, None, Vec::new())
        };
        let noop_sealed = noop_seal_candidate && dirty_paths.is_empty();
        let plan = CastPlan {
            portable,
            bound,
            checkout_top,
            checkout_given,
            tree_top,
            yard,
            shelf,
            profile: req.profile.to_string(),
            subcommand: req.subcommand.to_string(),
            test_mode: is_test_subcommand(req.subcommand),
            head,
            git_dir: place.git_dir,
            common_dir: place.common_dir,
            max_tracked_mtime_ns,
            pre_build_index_mtime: None,
            found,
            noop_sealed,
            dirty_paths,
            suppressed: false,
            cargo_env: env.to_vec(),
        };
        Ok((plan, how))
    }

    /// Index fast path (Unix, record found), then `git status` with dirty-delta extraction
    /// so fresh/cold dirty worktrees can seed from their matching `HEAD` ancestor cast.
    fn judge_cleanliness_or_dirty_seed(
        &self,
        place: &GitPlace,
        yard: &Path,
        shelf: &Path,
        found: Option<&FoundCast>,
    ) -> Result<(Cleanliness, Option<i128>, Vec<String>), String> {
        let mut index_saw_dirty = false;
        if let Some(found) = found {
            let outcome = index::check_index_cached(&self.base(), place, yard, &found.record.tree, self.verify_reads());
            match outcome.verdict {
                index::IndexVerdict::Clean { hashed } => {
                    return Ok((Cleanliness::ByIndex { hashed }, outcome.max_tracked_mtime_ns, Vec::new()));
                }
                index::IndexVerdict::Never => {
                    index_saw_dirty = true;
                }
                index::IndexVerdict::Unknown => {}
            }
        }
        let can_dirty_seed = found.is_some() && shelf_is_cold_for_dirty_seed(shelf);
        if index_saw_dirty && !can_dirty_seed {
            return Err("the work tree is dirty".to_string());
        }
        let started = Instant::now();
        match status::tree_status(&place.checkout_top, yard) {
            Some(status::WorktreeStatus::Clean) => {
                Ok((Cleanliness::ByStatus { ms: started.elapsed().as_millis() }, None, Vec::new()))
            }
            Some(status::WorktreeStatus::Dirty(Some(dirty_paths))) if can_dirty_seed && !dirty_paths.is_empty() => {
                let count = dirty_paths.len();
                Ok((Cleanliness::DirtySeed { dirty_count: count }, None, dirty_paths))
            }
            Some(status::WorktreeStatus::Dirty(_)) => Err("the work tree is dirty".to_string()),
            None => Err("git status failed".to_string()),
        }
    }

    fn load_cast(&self, key: &HexKey) -> Option<FoundCast> {
        self.seek_dir(&[AREA_CASTS, key.shard()]).ok()??;
        let path = sharded_path(&self.base(), AREA_CASTS, key);
        let (mut file, meta) = open_regular_unfollowed(&path).ok()?;
        let mtime = meta.modified().ok();
        let bytes = read_capped(&mut file, CAST_RECORD_LIMIT_BYTES).ok()?;
        #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
        let record_digest = crate::hexkey::hash_of_bytes(&bytes);
        let record = CastRecord::decode(&bytes)?;
        Some(FoundCast {
            key: *key,
            path,
            record,
            #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
            record_digest,
            mtime,
        })
    }

    pub fn try_cast(&self, plan: &CastPlan, started: std::time::Instant, quiet: bool) -> CastTry {
        // 1. Universal verified direct no-op seal (dev build, release build, check, test --no-run).
        if plan.noop_sealed {
            if let Some(artifacts) = verify_noop_seal(plan) {
                if trace_on() {
                    say_cast_trace(&format!(
                        "verified no-op seal matched ({artifacts} output(s)) in {} ms",
                        started.elapsed().as_millis()
                    ));
                }
                if !quiet {
                    say_cast_restored(&plan.profile, started.elapsed().as_secs_f64(), artifacts);
                }
                return CastTry::NoOpSealed { artifacts };
            }
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
        }

        let Some(found) = &plan.found else { return CastTry::NotRestored };
        let dirty_seed = !plan.dirty_paths.is_empty();
        let finish = |artifacts: usize, hot_state_restored: bool, hot_shape: Option<String>| {
            if dirty_seed {
                scrub_dirty_seed_shelf(plan, &found.record);
                if trace_on() {
                    say_cast_trace(&format!(
                        "seeded dirty worktree with {artifacts} ancestor artifact(s) in {} ms ({} dirty path(s))",
                        started.elapsed().as_millis(),
                        plan.dirty_paths.len(),
                    ));
                }
                return CastTry::DirtySeeded {
                    artifacts,
                    hot_state_restored,
                    hot_shape,
                    dirty_paths: plan.dirty_paths.clone(),
                };
            }
            write_head_mark(&plan.shelf, &plan.head);
            write_noop_seal_from_record(plan, &found.record);
            let needs_touch = found
                .mtime
                .is_none_or(|t| SystemTime::now().duration_since(t).unwrap_or(std::time::Duration::ZERO) >= CAST_MTIME_REFRESH_INTERVAL);
            if needs_touch {
                let _ = refresh_mtime(&found.path);
            }
            if trace_on() {
                say_cast_trace(&format!("restored {artifacts} artifact(s) in {} ms", started.elapsed().as_millis()));
            }
            if !quiet {
                say_cast_restored(&plan.profile, started.elapsed().as_secs_f64(), artifacts);
            }
            CastTry::Restored { artifacts, hot_state_restored, hot_shape }
        };
        #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
        let snapshot_missing = if dirty_seed {
            false
        } else {
            match self.try_restore_cast_snapshot(plan, found) {
                SnapshotOutcome::Restored { artifacts, mtimes_refreshed } => {
                    if trace_on() {
                        say_cast_trace(&format!(
                            "whole-shelf CoW restored {artifacts} artifact(s) (mtimes_refreshed={mtimes_refreshed})"
                        ));
                    }
                    return finish(artifacts, false, None);
                }
                SnapshotOutcome::Refused(why) => {
                    trace(&why);
                    return CastTry::NotRestored;
                }
                SnapshotOutcome::Missing => true,
                SnapshotOutcome::Fallback => false,
            }
        };
        match self.restore_cast(plan, &found.key, &found.record) {
            Ok((artifacts, hot_state_restored, hot_shape)) => {
                #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
                if snapshot_missing
                    && !dirty_seed
                    && !hot_state_restored
                    && !self.verify_reads()
                    && crate::cow::supports_dir_cow_pair(&self.base(), &plan.shelf)
                    && let Ok(_latch) = self.try_latch(LatchKind::Cast, found.key.as_str())
                {
                    let _ = self.record_cast_snapshot(&found.key, &found.record, &found.record_digest, plan, false);
                }
                finish(artifacts, hot_state_restored, hot_shape)
            }
            Err(why) => {
                trace(&why);
                CastTry::NotRestored
            }
        }
    }
}

/// Inline single-or-many slot per path so one path can hold multiple expected digests
/// without allocating a `Vec` in the common single-digest case or allocating on lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
enum StatCacheSlot {
    One([u8; 32], InodeStamp),
    Many(Vec<([u8; 32], InodeStamp)>),
}

impl StatCacheSlot {
    fn get(&self, digest: &[u8; 32]) -> Option<InodeStamp> {
        match self {
            StatCacheSlot::One(d, stamp) => (d == digest).then_some(*stamp),
            StatCacheSlot::Many(list) => list.iter().find_map(|(d, stamp)| (d == digest).then_some(*stamp)),
        }
    }

    fn get_by_stamp(&self, stamp: InodeStamp) -> Option<[u8; 32]> {
        match self {
            StatCacheSlot::One(d, cur) => (*cur == stamp).then_some(*d),
            StatCacheSlot::Many(list) => {
                let mut found: Option<[u8; 32]> = None;
                for (d, cur) in list {
                    if *cur == stamp {
                        match found {
                            None => found = Some(*d),
                            Some(prev) if prev == *d => {}
                            Some(_) => return None,
                        }
                    }
                }
                found
            }
        }
    }

    /// Inserts `(digest, stamp)` and returns `true` if the cache changed, plus `true`
    /// in the second element if a brand-new `(path, digest)` pair was added.
    fn insert(&mut self, digest: [u8; 32], stamp: InodeStamp) -> (bool, bool) {
        match self {
            StatCacheSlot::One(d, cur) => {
                if *d == digest {
                    if *cur == stamp {
                        (false, false)
                    } else {
                        *cur = stamp;
                        (true, false)
                    }
                } else {
                    *self = StatCacheSlot::Many(vec![(*d, *cur), (digest, stamp)]);
                    (true, true)
                }
            }
            StatCacheSlot::Many(list) => {
                if let Some((_, cur)) = list.iter_mut().find(|(d, _)| *d == digest) {
                    if *cur == stamp {
                        (false, false)
                    } else {
                        *cur = stamp;
                        (true, false)
                    }
                } else {
                    list.push((digest, stamp));
                    (true, true)
                }
            }
        }
    }
}

/// Depot-local (non-portable) stat cache mapping `(absolute path, expected file digest)`
/// to `(dev, ino, len, mtime_ns, ctime_ns)` so repeat whole-tree restores avoid reopening
/// and SHA-256 hashing unchanged, quiesced regular files in `record.seen` / `record.external`.
#[derive(Default)]
struct CastStatCache {
    entries: HashMap<PathBuf, StatCacheSlot>,
}

/// Returns `(stamp, quiesced)` for a non-symlink regular file without issuing
/// a redundant `lstat` on Unix (while preserving NTFS handle metadata on Windows).
fn regular_inode_stamp(path: &Path, now: SystemTime) -> Option<(InodeStamp, bool)> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    let stamp = InodeStamp::at(path).ok()?;
    #[cfg(not(windows))]
    let stamp = InodeStamp::of(&meta);
    Some((stamp, has_quiesced(&meta, now)))
}

pub(super) fn read_u32_le(bytes: &[u8], at: &mut usize) -> Option<u32> {
    let slice = bytes.get(*at..at.checked_add(4)?)?;
    *at += 4;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(super) fn read_u64_le(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let slice = bytes.get(*at..at.checked_add(8)?)?;
    *at += 8;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

pub(super) fn read_i128_le(bytes: &[u8], at: &mut usize) -> Option<i128> {
    let slice = bytes.get(*at..at.checked_add(16)?)?;
    *at += 16;
    let arr: [u8; 16] = slice.try_into().ok()?;
    Some(i128::from_le_bytes(arr))
}

impl CastStatCache {
    fn get(&self, path: &Path, digest: &[u8; 32]) -> Option<InodeStamp> {
        self.entries.get(path)?.get(digest)
    }

    fn get_by_stamp(&self, path: &Path, stamp: InodeStamp) -> Option<[u8; 32]> {
        self.entries.get(path)?.get_by_stamp(stamp)
    }

    fn insert(&mut self, path: PathBuf, digest: [u8; 32], stamp: InodeStamp) -> bool {
        self.insert_tracked(path, digest, stamp).0
    }

    fn insert_tracked(&mut self, path: PathBuf, digest: [u8; 32], stamp: InodeStamp) -> (bool, bool) {
        match self.entries.get_mut(&path) {
            Some(slot) => slot.insert(digest, stamp),
            None => {
                self.entries.insert(path, StatCacheSlot::One(digest, stamp));
                (true, true)
            }
        }
    }

    fn decode(bytes: &[u8]) -> CastStatCache {
        if bytes.starts_with(CAST_STAT_CACHE_MAGIC) {
            Self::decode_binary(bytes)
        } else {
            Self::decode_text(bytes)
        }
    }

    fn decode_binary(bytes: &[u8]) -> CastStatCache {
        let mut at = CAST_STAT_CACHE_MAGIC.len();
        let Some(count) = read_u32_le(bytes, &mut at) else {
            return CastStatCache::default();
        };
        let cap = (count as usize).min(CAST_STAT_CACHE_MAX_ENTRIES).min(bytes.len() / 92);
        let mut cache = CastStatCache { entries: HashMap::with_capacity(cap) };
        for _ in 0..count.min(CAST_STAT_CACHE_MAX_ENTRIES as u32) {
            let Some(path_len) = read_u32_le(bytes, &mut at) else {
                return CastStatCache::default();
            };
            let Some(path_end) = at.checked_add(path_len as usize) else {
                return CastStatCache::default();
            };
            let Some(path_bytes) = bytes.get(at..path_end) else {
                return CastStatCache::default();
            };
            at = path_end;
            let Ok(path) = std::str::from_utf8(path_bytes) else {
                return CastStatCache::default();
            };
            let Some(digest_end) = at.checked_add(32) else {
                return CastStatCache::default();
            };
            let Some(digest_slice) = bytes.get(at..digest_end) else {
                return CastStatCache::default();
            };
            at = digest_end;
            let Ok(digest): Result<[u8; 32], _> = digest_slice.try_into() else {
                return CastStatCache::default();
            };
            let (Some(dev), Some(ino), Some(len), Some(mtime_ns), Some(ctime_ns)) = (
                read_u64_le(bytes, &mut at),
                read_u64_le(bytes, &mut at),
                read_u64_le(bytes, &mut at),
                read_i128_le(bytes, &mut at),
                read_i128_le(bytes, &mut at),
            ) else {
                return CastStatCache::default();
            };
            cache.insert(PathBuf::from(path), digest, InodeStamp { dev, ino, len, mtime_ns, ctime_ns });
        }
        cache
    }

    fn decode_text(bytes: &[u8]) -> CastStatCache {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return CastStatCache::default();
        };
        let mut lines = text.lines();
        if lines.next() != Some(CAST_STAT_CACHE_HEADER) {
            return CastStatCache::default();
        }
        let mut cache = CastStatCache::default();
        let mut pair_count = 0usize;
        for line in lines {
            if pair_count >= CAST_STAT_CACHE_MAX_ENTRIES {
                break;
            }
            let fields: Vec<&str> = line.split(' ').collect();
            let [path_esc, hex, dev, ino, len, mtime_ns, ctime_ns] = fields.as_slice() else {
                continue;
            };
            let Some(path) = unescape_text(path_esc) else { continue };
            let Some(key) = HexKey::parse(hex) else { continue };
            let (Ok(dev), Ok(ino), Ok(len), Ok(mtime_ns), Ok(ctime_ns)) = (
                dev.parse::<u64>(),
                ino.parse::<u64>(),
                len.parse::<u64>(),
                mtime_ns.parse::<i128>(),
                ctime_ns.parse::<i128>(),
            ) else {
                continue;
            };
            let (_, added) = cache.insert_tracked(PathBuf::from(path), key.digest(), InodeStamp { dev, ino, len, mtime_ns, ctime_ns });
            if added {
                pair_count += 1;
            }
        }
        cache
    }

    fn encode_binary(&self) -> Vec<u8> {
        let mut rows: Vec<(&Path, &[u8; 32], &InodeStamp)> = Vec::with_capacity(self.entries.len());
        for (path, slot) in &self.entries {
            match slot {
                StatCacheSlot::One(digest, stamp) => rows.push((path.as_path(), digest, stamp)),
                StatCacheSlot::Many(list) => {
                    for (digest, stamp) in list {
                        rows.push((path.as_path(), digest, stamp));
                    }
                }
            }
        }
        if rows.len() > CAST_STAT_CACHE_MAX_ENTRIES {
            rows.sort_by_key(|(_, _, stamp)| std::cmp::Reverse(stamp.ctime_ns));
            rows.truncate(CAST_STAT_CACHE_MAX_ENTRIES);
        }
        let mut out = Vec::with_capacity(12 + rows.len() * 128);
        out.extend_from_slice(CAST_STAT_CACHE_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut written = 0u32;
        for (path, digest, stamp) in rows {
            let Some(path_str) = path.to_str() else { continue };
            let path_bytes = path_str.as_bytes();
            let Ok(path_len) = u32::try_from(path_bytes.len()) else { continue };
            out.extend_from_slice(&path_len.to_le_bytes());
            out.extend_from_slice(path_bytes);
            out.extend_from_slice(digest);
            out.extend_from_slice(&stamp.dev.to_le_bytes());
            out.extend_from_slice(&stamp.ino.to_le_bytes());
            out.extend_from_slice(&stamp.len.to_le_bytes());
            out.extend_from_slice(&stamp.mtime_ns.to_le_bytes());
            out.extend_from_slice(&stamp.ctime_ns.to_le_bytes());
            written += 1;
        }
        out[CAST_STAT_CACHE_MAGIC.len()..CAST_STAT_CACHE_MAGIC.len() + 4].copy_from_slice(&written.to_le_bytes());
        out
    }
}

/// Counts how `restore_cast` checked regular-file entries in `seen` and `external`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StatCheckTally {
    stat_hits: usize,
    hashed: usize,
}

impl Depot {
    fn cast_stat_cache_path(&self) -> PathBuf {
        self.base().join(AREA_WZ).join(CAST_STAT_CACHE_LEAF)
    }

    fn cast_stat_sidecar_path(&self, cast_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_WZ)
            .join(CAST_STAT_CACHE_DIR)
            .join(cast_key.shard())
            .join(cast_key.as_str())
    }

    fn load_stat_cache_file(path: &Path) -> Option<CastStatCache> {
        let (mut file, _meta) = open_regular_unfollowed(path).ok()?;
        let bytes = read_capped(&mut file, CAST_STAT_CACHE_LIMIT_BYTES).ok()?;
        Some(CastStatCache::decode(&bytes))
    }

    fn load_cast_stat_cache(&self) -> CastStatCache {
        Self::load_stat_cache_file(&self.cast_stat_cache_path()).unwrap_or_default()
    }

    fn load_cast_stat_sidecar(&self, cast_key: &HexKey) -> Option<CastStatCache> {
        Self::load_stat_cache_file(&self.cast_stat_sidecar_path(cast_key))
    }

    fn save_cast_stat_sidecar(&self, cast_key: &HexKey, cache: &CastStatCache) {
        let path = self.cast_stat_sidecar_path(cast_key);
        let _ = swap_in_owner_note(&path, &cache.encode_binary());
    }

    fn merge_cast_stat_cache(&self, cast_key: &HexKey, seeds: Vec<StatSeed>) {
        if seeds.is_empty() || self.verify_reads() {
            return;
        }
        let mut cache = self.load_cast_stat_sidecar(cast_key).unwrap_or_default();
        let mut dirty = false;
        for ((path, hex), stamp) in seeds {
            let Some(key) = HexKey::parse(&hex) else { continue };
            if cache.insert(PathBuf::from(path), key.digest(), stamp) {
                dirty = true;
            }
        }
        if dirty {
            self.save_cast_stat_sidecar(cast_key, &cache);
        }
    }

    /// Validates `AREA_BARE` once and each unique shard directory at most once,
    /// returning `(bare_root, unique_shards_checked)`. Fail-closed on symlinks or missing/wrong-size objects.
    fn check_cast_artifacts(&self, artifacts: &[CastArtifact], verify: bool) -> Result<(PathBuf, usize), String> {
        if artifacts.is_empty() {
            return Ok((self.base().join(AREA_BARE), 0));
        }
        let bare_root = match self.seek_dir(&[AREA_BARE]) {
            Ok(Some(dir)) => dir,
            Ok(None) | Err(_) => return Err(cast_refused_object(artifacts[0].key.as_str())),
        };
        let workers = if artifacts.len() >= ARTIFACT_CHECK_PARALLEL_FROM_COUNT {
            let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
            cpus.min(ARTIFACT_CHECK_THREADS_COUNT)
                .min(artifacts.len().div_ceil(ARTIFACT_CHECK_MIN_PER_THREAD))
        } else {
            1
        };
        if workers <= 1 {
            let mut bare_shards: HashMap<&str, Option<PathBuf>> = HashMap::with_capacity(artifacts.len().min(4096));
            for artifact in artifacts {
                let shard = artifact.key.shard();
                let shard_dir = bare_shards
                    .entry(shard)
                    .or_insert_with(|| {
                        let candidate = bare_root.join(shard);
                        std::fs::symlink_metadata(&candidate)
                            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
                            .then_some(candidate)
                    })
                    .as_ref();
                let sound = shard_dir.is_some_and(|dir| {
                    std::fs::symlink_metadata(dir.join(artifact.key.as_str()))
                        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file() && m.len() == artifact.size)
                }) && (!verify || self.check_bare(&artifact.key, Some(artifact.size)).is_ok());
                if !sound {
                    return Err(cast_refused_object(artifact.key.as_str()));
                }
            }
            return Ok((bare_root, bare_shards.len()));
        }
        let mut shard_indices: HashMap<&str, usize> = HashMap::with_capacity(artifacts.len().min(4096));
        for artifact in artifacts {
            let next_idx = shard_indices.len();
            shard_indices.entry(artifact.key.shard()).or_insert(next_idx);
        }
        let shard_count = shard_indices.len();
        let shard_states: Vec<OnceLock<bool>> = (0..shard_count).map(|_| OnceLock::new()).collect();
        let chunk_size = artifacts.len().div_ceil(workers);
        let min_failed_idx = AtomicUsize::new(usize::MAX);
        let mut panicked = false;
        let errs = std::thread::scope(|scope| {
            let handles: Vec<_> = artifacts
                .chunks(chunk_size)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    let base_idx = chunk_idx * chunk_size;
                    let bare_root = &bare_root;
                    let shard_indices = &shard_indices;
                    let shard_states = &shard_states;
                    let min_failed_idx = &min_failed_idx;
                    scope.spawn(move || -> Option<(usize, String)> {
                        let mut path_buf = bare_root.clone();
                        for (offset, artifact) in chunk.iter().enumerate() {
                            let idx = base_idx + offset;
                            if idx >= min_failed_idx.load(Ordering::Relaxed) {
                                return None;
                            }
                            let shard = artifact.key.shard();
                            let shard_idx = shard_indices[shard];
                            let shard_ok = *shard_states[shard_idx].get_or_init(|| {
                                let candidate = bare_root.join(shard);
                                std::fs::symlink_metadata(&candidate)
                                    .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
                            });
                            let sound = if shard_ok {
                                path_buf.push(shard);
                                path_buf.push(artifact.key.as_str());
                                let meta_ok = std::fs::symlink_metadata(&path_buf).is_ok_and(|m| {
                                    !m.file_type().is_symlink() && m.is_file() && m.len() == artifact.size
                                });
                                path_buf.pop();
                                path_buf.pop();
                                meta_ok && (!verify || self.check_bare(&artifact.key, Some(artifact.size)).is_ok())
                            } else {
                                false
                            };
                            if !sound {
                                min_failed_idx.fetch_min(idx, Ordering::Relaxed);
                                return Some((idx, cast_refused_object(artifact.key.as_str())));
                            }
                        }
                        None
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(err) => out.push(err),
                    Err(_) => {
                        min_failed_idx.store(0, Ordering::Relaxed);
                        panicked = true;
                    }
                }
            }
            out
        });
        if let Some((_, msg)) = errs.into_iter().flatten().min_by_key(|(idx, _)| *idx) {
            return Err(msg);
        }
        if panicked || min_failed_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(cast_refused_object(artifacts[0].key.as_str()));
        }
        Ok((bare_root, shard_count))
    }

    /// Every check of §11.8.5 first, then publication. `Err` carries the trace text.
    fn restore_cast(&self, plan: &CastPlan, cast_key: &HexKey, record: &CastRecord) -> Result<(usize, bool, Option<String>), String> {
        self.restore_cast_with_tally(plan, cast_key, record)
            .map(|(artifacts, hot_state_restored, hot_shape, _)| (artifacts, hot_state_restored, hot_shape))
    }

    /// Validates recorded environment inputs against `plan.cargo_env`.
    fn check_cast_env(&self, plan: &CastPlan, record: &CastRecord) -> Result<(), String> {
        if record.env.is_empty() {
            return Ok(());
        }
        let matches_recorded = |now: Option<&OsStr>, recorded: &Option<String>| match (now, recorded) {
            (None, None) => true,
            (Some(val), Some(recorded)) => val.to_str() == Some(recorded.as_str()),
            _ => false,
        };
        if record.env.len() <= 16 {
            for (name, recorded) in &record.env {
                let now = plan.cargo_env.iter().rev().find_map(|(k, v)| {
                    #[cfg(not(windows))]
                    let hit = k.as_os_str() == OsStr::new(name.as_str());
                    #[cfg(windows)]
                    let hit = k.to_str().is_some_and(|key| key.eq_ignore_ascii_case(name));
                    hit.then_some(v.as_os_str())
                });
                if !matches_recorded(now, recorded) {
                    return Err(cast_refused_env(name));
                }
            }
            return Ok(());
        }
        #[cfg(not(windows))]
        let env_map: HashMap<&str, &OsStr> = plan
            .cargo_env
            .iter()
            .filter_map(|(k, v)| k.to_str().map(|name| (name, v.as_os_str())))
            .collect();
        #[cfg(windows)]
        let env_map: HashMap<String, &OsStr> = plan
            .cargo_env
            .iter()
            .filter_map(|(k, v)| k.to_str().map(|name| (name.to_ascii_uppercase(), v.as_os_str())))
            .collect();
        for (name, recorded) in &record.env {
            #[cfg(not(windows))]
            let now = env_map.get(name.as_str()).copied();
            #[cfg(windows)]
            let now = env_map.get(&name.to_ascii_uppercase()).copied();
            if !matches_recorded(now, recorded) {
                return Err(cast_refused_env(name));
            }
        }
        Ok(())
    }

    /// Validates `record.seen` and `record.external`, using `CastStatCache` when
    /// `!verify` and returning `(tally, max_seen_mtime_ns)` (`Some(i128::MIN)` when empty;
    /// `None` if any input is a symlink, contains a symlinked/unreadable directory entry,
    /// or is verified with `verify == true`).
    fn check_cast_inputs_with_max_mtime(
        &self,
        plan: &CastPlan,
        cast_key: &HexKey,
        record: &CastRecord,
        verify: bool,
    ) -> Result<(StatCheckTally, Option<i128>), String> {
        self.check_cast_inputs_with_max_mtime_covering(plan, cast_key, record, verify, None)
            .map(|(tally, max_mtime, _)| (tally, max_mtime))
    }

    /// Validates `record.seen` and `record.external`, using `CastStatCache` when
    /// `!verify` (including child regular files inside `SeenPrint::Dir` on Unix) and
    /// returning `(tally, max_seen_mtime_ns, covered_mask)` where `covered_mask` marks
    /// any path in `mtime_cover_paths` already verified as a non-symlink regular file.
    fn check_cast_inputs_with_max_mtime_covering(
        &self,
        plan: &CastPlan,
        cast_key: &HexKey,
        record: &CastRecord,
        verify: bool,
        mtime_cover_paths: Option<&[PathBuf; 4]>,
    ) -> Result<(StatCheckTally, Option<i128>, u8), String> {
        struct OneCheck {
            stat_hit: bool,
            hashed: bool,
            mtime_ns: Option<i128>,
            covered_mask: u8,
            seed: Option<(PathBuf, [u8; 32], InodeStamp)>,
            dir_seeds: Vec<(PathBuf, [u8; 32], InodeStamp)>,
        }
        let seen_len = record.seen.len();
        let total = seen_len + record.external.len();
        if total == 0 {
            return Ok((StatCheckTally::default(), Some(i128::MIN), 0));
        }
        let now = SystemTime::now();
        let sidecar = if !verify { self.load_cast_stat_sidecar(cast_key) } else { None };
        let sidecar_present = sidecar.is_some();
        let mut stat_cache = sidecar.unwrap_or_default();
        let legacy_cache: OnceLock<CastStatCache> = OnceLock::new();
        let fold_mtime = |acc: Option<i128>, next: Option<i128>| match (acc, next) {
            (Some(cur), Some(val)) => Some(cur.max(val)),
            _ => None,
        };
        let check_one = |idx: usize| -> Result<OneCheck, String> {
            let (path, expected, label): (Cow<'_, Path>, &SeenPrint, &str) = if idx < seen_len {
                let input = &record.seen[idx];
                if !plan.dirty_paths.is_empty() && plan.dirty_paths.iter().any(|d| d == &input.path) {
                    return Ok(OneCheck {
                        stat_hit: true,
                        hashed: false,
                        mtime_ns: Some(i128::MIN),
                        covered_mask: 0,
                        seed: None,
                        dir_seeds: Vec::new(),
                    });
                }
                (Cow::Owned(seen_path(&plan.checkout_top, &input.path)), &input.print, input.path.as_str())
            } else {
                let input = &record.external[idx - seen_len];
                (Cow::Borrowed(Path::new(&input.path)), &input.print, input.path.as_str())
            };
            if !verify && let SeenPrint::File(expected_key) = expected {
                let expected_digest = expected_key.digest();
                // Only non-symlink regular files may hit the stat cache; symlinks fall back
                // to `print_of`, matching compiler symlink-following semantics. Reuse the
                // single `symlink_metadata` call on Unix; keep `InodeStamp::at` on Windows.
                let regular_stamp = regular_inode_stamp(&path, now);
                let mtime_ns = regular_stamp.map(|(stamp, _)| stamp.mtime_ns);
                let mut covered_mask = 0u8;
                if regular_stamp.is_some()
                    && let Some(targets) = mtime_cover_paths
                {
                    for (bit, target) in targets.iter().enumerate() {
                        if path.as_ref() == target.as_path() {
                            covered_mask |= 1u8 << bit;
                        }
                    }
                }
                if let Some((stamp, true)) = regular_stamp {
                    if stat_cache.get(&path, &expected_digest) == Some(stamp) {
                        return Ok(OneCheck {
                            stat_hit: true,
                            hashed: false,
                            mtime_ns,
                            covered_mask,
                            seed: None,
                            dir_seeds: Vec::new(),
                        });
                    }
                    if !sidecar_present
                        && legacy_cache
                            .get_or_init(|| self.load_cast_stat_cache())
                            .get(&path, &expected_digest)
                            == Some(stamp)
                    {
                        return Ok(OneCheck {
                            stat_hit: true,
                            hashed: false,
                            mtime_ns,
                            covered_mask,
                            seed: Some((path.into_owned(), expected_digest, stamp)),
                            dir_seeds: Vec::new(),
                        });
                    }
                }
                if print_of(&path, &plan.yard).ok().as_ref() != Some(expected) {
                    return Err(cast_refused_input(label));
                }
                let seed = if let Some((stamp, true)) = regular_stamp
                    && stat_cache.get(&path, &expected_digest) != Some(stamp)
                    && regular_inode_stamp(&path, now).map(|(s, _)| s) == Some(stamp)
                {
                    Some((path.into_owned(), expected_digest, stamp))
                } else {
                    None
                };
                return Ok(OneCheck {
                    stat_hit: false,
                    hashed: true,
                    mtime_ns,
                    covered_mask,
                    seed,
                    dir_seeds: Vec::new(),
                });
            }
            if !verify && matches!(expected, SeenPrint::Dir(_)) {
                let lookup_dir = |child_path: &Path, stamp: InodeStamp| stat_cache.get_by_stamp(child_path, stamp);
                let dir_ctx = DirStatCacheCtx { lookup: &lookup_dir, now };
                let (actual, dir_max_mtime, dir_seeds) =
                    print_of_with_max_mtime_cached(&path, &plan.yard, Some(&dir_ctx))
                        .map_err(|_| cast_refused_input(label))?;
                if &actual != expected {
                    return Err(cast_refused_input(label));
                }
                return Ok(OneCheck {
                    stat_hit: false,
                    hashed: false,
                    mtime_ns: dir_max_mtime,
                    covered_mask: 0,
                    seed: None,
                    dir_seeds,
                });
            }
            let mtime_ns = if verify { None } else { Some(i128::MIN) };
            let hashed = matches!(expected, SeenPrint::File(_));
            if print_of(&path, &plan.yard).ok().as_ref() != Some(expected) {
                return Err(cast_refused_input(label));
            }
            Ok(OneCheck {
                stat_hit: false,
                hashed,
                mtime_ns,
                covered_mask: 0,
                seed: None,
                dir_seeds: Vec::new(),
            })
        };

        type IndexedSeed = (usize, (PathBuf, [u8; 32], InodeStamp));
        let mut tally = StatCheckTally::default();
        let mut max_mtime_ns: Option<i128> = if verify { None } else { Some(i128::MIN) };
        let mut covered_mask = 0u8;
        let mut pending_seeds: Vec<IndexedSeed> = Vec::new();
        let workers = if total >= INPUT_CHECK_PARALLEL_FROM_COUNT {
            let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(4);
            total.min(INPUT_CHECK_THREADS_COUNT).min(cpus.max(1))
        } else {
            1
        };
        if workers <= 1 {
            for idx in 0..total {
                let one = check_one(idx)?;
                if one.stat_hit {
                    tally.stat_hits += 1;
                }
                if one.hashed {
                    tally.hashed += 1;
                }
                max_mtime_ns = fold_mtime(max_mtime_ns, one.mtime_ns);
                covered_mask |= one.covered_mask;
                if let Some(seed) = one.seed {
                    pending_seeds.push((idx, seed));
                }
                for seed in one.dir_seeds {
                    pending_seeds.push((idx, seed));
                }
            }
        } else {
            let cursor = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let mut panicked = false;
            let locals = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut local_tally = StatCheckTally::default();
                            let mut local_max: Option<i128> = if verify { None } else { Some(i128::MIN) };
                            let mut local_mask = 0u8;
                            let mut local_seeds: Vec<IndexedSeed> = Vec::new();
                            let mut local_err: Option<(usize, String)> = None;
                            while !failed.load(Ordering::Relaxed) {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    break;
                                }
                                match check_one(idx) {
                                    Ok(one) => {
                                        if one.stat_hit {
                                            local_tally.stat_hits += 1;
                                        }
                                        if one.hashed {
                                            local_tally.hashed += 1;
                                        }
                                        local_max = fold_mtime(local_max, one.mtime_ns);
                                        local_mask |= one.covered_mask;
                                        if let Some(seed) = one.seed {
                                            local_seeds.push((idx, seed));
                                        }
                                        for seed in one.dir_seeds {
                                            local_seeds.push((idx, seed));
                                        }
                                    }
                                    Err(msg) => {
                                        failed.store(true, Ordering::Relaxed);
                                        local_err = Some((idx, msg));
                                        break;
                                    }
                                }
                            }
                            (local_tally, local_max, local_mask, local_seeds, local_err)
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle.join() {
                        Ok(local) => out.push(local),
                        Err(_) => {
                            failed.store(true, Ordering::Relaxed);
                            panicked = true;
                        }
                    }
                }
                out
            });
            let mut first_err: Option<(usize, String)> = None;
            for (local_tally, local_max, local_mask, local_seeds, local_err) in locals {
                if let Some(err) = local_err
                    && first_err.as_ref().is_none_or(|(best, _)| err.0 < *best)
                {
                    first_err = Some(err);
                }
                tally.stat_hits += local_tally.stat_hits;
                tally.hashed += local_tally.hashed;
                max_mtime_ns = fold_mtime(max_mtime_ns, local_max);
                covered_mask |= local_mask;
                pending_seeds.extend(local_seeds);
            }
            if let Some((_, msg)) = first_err {
                return Err(msg);
            }
            if panicked || failed.load(Ordering::Relaxed) {
                return Err("input check worker panicked".to_string());
            }
            // Merge seeds in deterministic index order before saving.
            pending_seeds.sort_by_key(|(idx, _)| *idx);
        }
        let mut stat_dirty = false;
        for (_, (path, digest, stamp)) in pending_seeds {
            if stat_cache.insert(path, digest, stamp) {
                stat_dirty = true;
            }
        }
        if stat_dirty {
            self.save_cast_stat_sidecar(cast_key, &stat_cache);
        }
        Ok((tally, max_mtime_ns, covered_mask))
    }

    fn restore_cast_with_tally(
        &self,
        plan: &CastPlan,
        cast_key: &HexKey,
        record: &CastRecord,
    ) -> Result<(usize, bool, Option<String>, StatCheckTally), String> {
        self.check_cast_env(plan, record)?;
        let verify = self.verify_reads();
        let (tally, _) = self.check_cast_inputs_with_max_mtime(plan, cast_key, record, verify)?;
        let (bare_root, _) = self.check_cast_artifacts(&record.artifacts, verify)?;
        let mut rel_dirs: BTreeSet<(usize, String)> = BTreeSet::new();
        let mut seen_rels: HashSet<&str> = HashSet::with_capacity(record.artifacts.len());
        let mut has_dup_rel = false;
        for artifact in &record.artifacts {
            if !artifact_rel_is_safe(&artifact.rel) {
                return Err(format!("restore failed: unsafe artifact path {}", artifact.rel));
            }
            if !seen_rels.insert(artifact.rel.as_str()) {
                has_dup_rel = true;
            }
            if let Some((parent, _)) = artifact.rel.rsplit_once('/') {
                let mut prefix = String::new();
                for (depth, part) in parent.split('/').enumerate() {
                    if !prefix.is_empty() {
                        prefix.push('/');
                    }
                    prefix.push_str(part);
                    rel_dirs.insert((depth + 1, prefix.clone()));
                }
            }
        }
        let mut dirs = Vec::with_capacity(1 + rel_dirs.len());
        dirs.push(plan.shelf.clone());
        for (_, rel_dir) in rel_dirs {
            dirs.push(plan.shelf.join(rel_dir));
        }
        let mut dir_exists = Vec::with_capacity(dirs.len());
        for dir in &dirs {
            match std::fs::symlink_metadata(dir) {
                Ok(meta) if !meta.is_dir() => return Err(cast_refused_symlink(&dir.to_string_lossy())),
                Ok(_) => dir_exists.push(true),
                Err(_) => dir_exists.push(false),
            }
        }
        if !dir_exists[0] {
            std::fs::create_dir_all(&plan.shelf).map_err(|e| format!("restore failed: {} ({e})", plan.shelf.display()))?;
            if !std::fs::symlink_metadata(&plan.shelf).is_ok_and(|m| m.is_dir()) {
                return Err(cast_refused_symlink(&plan.shelf.to_string_lossy()));
            }
        }
        for (dir, existed) in dirs[1..].iter().zip(&dir_exists[1..]) {
            if *existed {
                continue;
            }
            match std::fs::create_dir(dir) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
                        return Err(cast_refused_symlink(&dir.to_string_lossy()));
                    }
                }
                Err(e) => return Err(format!("restore failed: {} ({e})", dir.display())),
            }
        }
        let pid = std::process::id();
        let restore_one = |artifact: &CastArtifact| -> Result<(), String> {
            let (dir, leaf) = match artifact.rel.rsplit_once('/') {
                Some((parent, leaf)) => (plan.shelf.join(parent), leaf),
                None => (plan.shelf.clone(), artifact.rel.as_str()),
            };
            let src = bare_root.join(artifact.key.shard()).join(artifact.key.as_str());
            let temp = dir.join(format!(".{leaf}.wz~{pid}.{}", next_seq()));
            let placed = (|| {
                crate::cow::place_cast_artifact(&src, &temp, OsStr::new(leaf), artifact.executable)?;
                replace_file_moving_locked_aside(&temp, &dir.join(leaf))
            })();
            if let Err(e) = placed {
                let _ = std::fs::remove_file(&temp);
                return Err(format!("restore failed: {} ({e})", dir.join(leaf).display()));
            }
            Ok(())
        };
        if record.artifacts.len() < RESTORE_PARALLEL_FROM_COUNT || has_dup_rel {
            for artifact in &record.artifacts {
                restore_one(artifact)?;
            }
        } else {
            let workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .min(RESTORE_THREADS_COUNT)
                .min(record.artifacts.len());
            let next = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        while !failed.load(Ordering::Relaxed) {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= record.artifacts.len() {
                                break;
                            }
                            if let Err(msg) = restore_one(&record.artifacts[i]) {
                                failed.store(true, Ordering::Relaxed);
                                if let Ok(mut slot) = first_err.lock()
                                    && slot.is_none()
                                {
                                    *slot = Some(msg);
                                }
                            }
                        }
                    });
                }
            });
            if let Ok(mut slot) = first_err.lock()
                && let Some(err) = slot.take()
            {
                return Err(err);
            }
        }
        let (hot_state_restored, hot_shape) = match self.restore_companion(cast_key, plan) {
            Ok(done) => (done.hot_state_restored, done.hot_shape),
            Err(why) => {
                trace(&format!("companion restore skipped: {why}"));
                (false, None)
            }
        };
        if !hot_state_restored {
            let _ = std::fs::remove_file(plan.shelf.join(".whizzler-delta").join(if plan.test_mode { "hot-state-test.json" } else { "hot-state.json" }));
        }
        Ok((record.artifacts.len(), hot_state_restored, hot_shape, tally))
    }

    /// Synchronous recording: `listing_stdout` is the output of the listing command the binary ran (300 s limit).
    pub fn record_cast(&self, plan: &CastPlan, listing_stdout: &[u8]) -> CastRecording {
        self.record_cast_with_env_names(plan, listing_stdout, None)
    }

    /// Synchronous recording reusing `precomputed_env_names` when the caller already
    /// collected `build_env_names(&plan.shelf)` (for example, shared with fast edit).
    pub fn record_cast_with_env_names(
        &self,
        plan: &CastPlan,
        listing_stdout: &[u8],
        precomputed_env_names: Option<&BTreeSet<String>>,
    ) -> CastRecording {
        let started = Instant::now();
        if plan.suppressed {
            let why = "the configuration changed during the build".to_string();
            trace(&cast_not_recorded(&why));
            return CastRecording::NotRecorded(why);
        }
        if !plan.dirty_paths.is_empty() {
            let why = "the work tree is dirty (seeded from ancestor cast)".to_string();
            trace(&cast_not_recorded(&why));
            return CastRecording::NotRecorded(why);
        }
        if let Err(why) = plan.verify_clean_head_tree() {
            trace(&cast_not_recorded(&why));
            return CastRecording::NotRecorded(why);
        }
        write_head_mark(&plan.shelf, &plan.head);
        let scene = plan.capture_scene();
        let lookup = |name: &str| env_of(&plan.cargo_env, name);
        let now = SystemTime::now();
        let outcome = (|| {
            let listed = list_artifacts_for(listing_stdout, &scene.shelf, scene.test_mode).map_err(CaptureStop::NotRecorded)?;
            let skip_roots = frozen_prefixes(&lookup);
            let rels: Vec<String> = listed.iter().map(|l| l.rel.clone()).collect();
            let (stored_res, seen_res, env_res, external_res, tree_res) = std::thread::scope(|s| {
                let stored_h = s.spawn(|| self.store_artifacts(&scene, &listed));
                let seen_h = s.spawn(|| {
                    let tracked = tracked_paths(&scene.checkout_top)
                        .ok_or_else(|| CaptureStop::NotRecorded("git ls-files failed".to_string()))?;
                    let scope = SeenScope {
                        checkout_top: &scene.checkout_top,
                        tree_top: &scene.tree_top,
                        yard: &scene.yard,
                        skip_roots: &skip_roots,
                        tracked: &tracked,
                        done: None,
                    };
                    gather_seen_with_seeds(&scene.shelf, &rels, &scope, now).map_err(|stop| match stop {
                        SeenStop::Refused(why) => CaptureStop::NotRecorded(why),
                        SeenStop::Changed(_) => CaptureStop::Aborted("tree"),
                    })
                });
                let env_h = s.spawn(|| match precomputed_env_names {
                    Some(names) => env_inputs(names, &lookup).map_err(CaptureStop::NotRecorded),
                    None => {
                        let names = gather_env_names(&scene.shelf).map_err(CaptureStop::NotRecorded)?;
                        env_inputs(&names, &lookup).map_err(CaptureStop::NotRecorded)
                    }
                });
                let external_h = s.spawn(|| {
                    let feeds = FeedScope::new(&scene.checkout_top, &scene.yard, &skip_roots);
                    script_feeds_with_seeds(listing_stdout, &feeds, now)
                        .map_err(|why| CaptureStop::NotRecorded(format!("not castable: {why}")))
                });
                let tree_res = tree_of(&scene.checkout_top, &scene.head)
                    .ok_or_else(|| CaptureStop::NotRecorded("the tree id cannot be read".to_string()));
                (
                    join_phase(stored_h, "store_artifacts"),
                    join_phase(seen_h, "gather_seen"),
                    join_phase(env_h, "gather_env"),
                    join_phase(external_h, "script_feeds"),
                    tree_res,
                )
            });
            // Deterministic error priority: gathered (seen -> env -> external) -> stored -> tree.
            let (seen, mut stat_seeds) = seen_res?;
            let env = env_res?;
            let (external, ext_seeds) = external_res?;
            stat_seeds.extend(ext_seeds);
            let stored = stored_res?;
            let tree = tree_res?;
            self.publish_cast_with_tree(&scene, tree, Gathered { seen, env, external, stat_seeds }, stored)
        })();
        match outcome {
            Ok(artifacts) => {
                if !self.verify_reads() {
                    let place = GitPlace {
                        checkout_top: plan.checkout_top.clone(),
                        git_dir: plan.git_dir.clone(),
                        common_dir: plan.common_dir.clone(),
                    };
                    index::prepopulate_blob_cache(&self.base(), &place, SystemTime::now());
                }
                trace(&cast_recorded(artifacts, started.elapsed().as_millis()));
                CastRecording::Recorded { artifacts }
            }
            Err(stop) => {
                let why = stop.why();
                trace(&cast_not_recorded(&why));
                CastRecording::NotRecorded(why)
            }
        }
    }

    /// Unseen inputs and environment inputs (§11.8.6).
    fn gather_for(
        &self,
        scene: &CaptureScene,
        listed: &[ListedArtifact],
        listing: &[u8],
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
        done: Option<SystemTime>,
    ) -> Result<Gathered, CaptureStop> {
        let now = SystemTime::now();
        let skip_roots = frozen_prefixes(&|name| lookup(name));
        let rels: Vec<String> = listed.iter().map(|l| l.rel.clone()).collect();
        let (seen_res, env_res, external_res) = std::thread::scope(|s| {
            let seen_h = s.spawn(|| {
                let tracked: HashSet<String> = tracked_paths(&scene.checkout_top)
                    .ok_or_else(|| CaptureStop::NotRecorded("git ls-files failed".to_string()))?;
                let scope = SeenScope {
                    checkout_top: &scene.checkout_top,
                    tree_top: &scene.tree_top,
                    yard: &scene.yard,
                    skip_roots: &skip_roots,
                    tracked: &tracked,
                    done,
                };
                gather_seen_with_seeds(&scene.shelf, &rels, &scope, now).map_err(|stop| match stop {
                    SeenStop::Refused(why) => CaptureStop::NotRecorded(why),
                    SeenStop::Changed(_) => CaptureStop::Aborted("tree"),
                })
            });
            let env_h = s.spawn(|| {
                let names = gather_env_names(&scene.shelf).map_err(CaptureStop::NotRecorded)?;
                env_inputs(&names, &|name| lookup(name)).map_err(CaptureStop::NotRecorded)
            });
            let feeds = FeedScope::new(&scene.checkout_top, &scene.yard, &skip_roots);
            let external_res = script_feeds_with_seeds(listing, &feeds, now)
                .map_err(|why| CaptureStop::NotRecorded(format!("not castable: {why}")));
            let seen_res = join_phase(seen_h, "gather_seen");
            let env_res = join_phase(env_h, "gather_env");
            (seen_res, env_res, external_res)
        });
        let (seen, mut stat_seeds) = seen_res?;
        let env = env_res?;
        let (external, ext_seeds) = external_res?;
        stat_seeds.extend(ext_seeds);
        Ok(Gathered { seen, env, external, stat_seeds })
    }

    fn store_one_artifact(
        &self,
        scene: &CaptureScene,
        item: &ListedArtifact,
        dock_dir: &Path,
        bare_root: &Path,
        readied_shards: &mut HashSet<String>,
        buf: &mut Vec<u8>,
    ) -> Result<(CastArtifact, bool), CaptureStop> {
        let meta = std::fs::symlink_metadata(&item.path)
            .map_err(|e| CaptureStop::NotRecorded(format!("{}: {e}", item.path.display())))?;
        if !meta.is_file() {
            return Err(CaptureStop::NotRecorded(format!("{} is not a regular file", item.path.display())));
        }
        let executable = if cfg!(unix) { has_exec_bit(&meta) } else { item.executable };
        if !self.verify_reads()
            && let Some((key, size, holds_root)) =
                try_reuse_wzid_object(&item.path, &meta, &scene.needles, bare_root, readied_shards, buf)
        {
            return Ok((CastArtifact { rel: item.rel.clone(), key, size, executable }, holds_root));
        }
        let (key, size, holds_root) = self
            .stage_object(&item.path, executable, &scene.needles, dock_dir, readied_shards, buf)
            .map_err(CaptureStop::NotRecorded)?;
        Ok((CastArtifact { rel: item.rel.clone(), key, size, executable }, holds_root))
    }

    /// Hashes every artifact into a plain read-only object (§11.8.6 "Objects").
    fn store_artifacts(&self, scene: &CaptureScene, listed: &[ListedArtifact]) -> Result<Stored, CaptureStop> {
        if listed.is_empty() {
            return Ok(Stored { artifacts: Vec::new(), bound: false });
        }
        let dock_dir = self
            .ready_dir(&[AREA_DOCK, dock_shard()])
            .map_err(|e| CaptureStop::NotRecorded(e.to_string()))?;
        let bare_root = self
            .ready_dir(&[AREA_BARE])
            .map_err(|e| CaptureStop::NotRecorded(e.to_string()))?;
        if listed.len() <= 1 {
            let mut artifacts = Vec::with_capacity(listed.len());
            let mut bound = false;
            let mut readied_shards = HashSet::new();
            let mut buf = Vec::new();
            for item in listed {
                let (artifact, holds_root) =
                    self.store_one_artifact(scene, item, &dock_dir, &bare_root, &mut readied_shards, &mut buf)?;
                bound |= holds_root;
                artifacts.push(artifact);
            }
            return Ok(Stored { artifacts, bound });
        }
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(listed.len());
        let next = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let mut results: Vec<_> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    let mut readied_shards = HashSet::new();
                    let mut buf = Vec::new();
                    while !aborted.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= listed.len() {
                            break;
                        }
                        let res = self.store_one_artifact(
                            scene,
                            &listed[i],
                            &dock_dir,
                            &bare_root,
                            &mut readied_shards,
                            &mut buf,
                        );
                        if res.is_err() {
                            aborted.store(true, Ordering::Relaxed);
                        }
                        local.push((i, res));
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(listed.len());
            for handle in handles {
                let local = handle
                    .join()
                    .map_err(|_| CaptureStop::NotRecorded("store_artifacts worker panicked".to_string()))?;
                all.extend(local);
            }
            Ok::<_, CaptureStop>(all)
        })?;
        results.sort_by_key(|(idx, _)| *idx);
        let mut artifacts = Vec::with_capacity(listed.len());
        let mut bound = false;
        for (_, res) in results {
            let (artifact, holds_root) = res?;
            bound |= holds_root;
            artifacts.push(artifact);
        }
        Ok(Stored { artifacts, bound })
    }

    /// Copies (or, on macOS/Linux/Windows ReFS, clones) `src` into `dock/<xx>/castcopy.*` while hashing it and
    /// looking for the work-tree root, then publishes it as a bare object.
    fn stage_object(
        &self,
        src: &Path,
        executable: bool,
        needles: &[Vec<u8>],
        dock_dir: &Path,
        readied_shards: &mut HashSet<String>,
        buf: &mut Vec<u8>,
    ) -> Result<(HexKey, u64, bool), String> {
        let staging = dock_dir.join(dock_leaf("castcopy"));
        if buf.is_empty() {
            buf.resize(STREAM_CHUNK_BYTES, 0);
        }
        let staged = (|| -> Result<(HexKey, u64, bool, bool), String> {
            let mut scan = NeedleScan::new(needles);
            let mut hasher = Sha256::new();
            let mut size = 0u64;
            let cloned = cfg!(any(target_os = "macos", target_os = "linux", target_os = "windows"))
                && !clones_switched_off()
                && reflink_or_fail(src, &staging).is_ok();
            let fail = |e: std::io::Error| format!("{}: {e}", src.display());
            if cloned {
                let mut input = open_unfollowed(&staging).map_err(fail)?;
                loop {
                    let n = input.read(buf).map_err(fail)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    scan.feed(&buf[..n]);
                    size += n as u64;
                }
            } else {
                let mut input = open_unfollowed(src).map_err(fail)?;
                let mut output = mint_owner_file(&staging).map_err(fail)?;
                loop {
                    let n = input.read(buf).map_err(fail)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    scan.feed(&buf[..n]);
                    output.write_all(&buf[..n]).map_err(fail)?;
                    size += n as u64;
                }
                output.flush().map_err(fail)?;
            }
            chmod_path(&staging, if executable { OBJECT_EXEC_MODE } else { OBJECT_FILE_MODE }).map_err(fail)?;
            Ok((HexKey::from_digest(&hasher.finish()), size, scan.found, cloned))
        })();
        let (key, size, holds_root, cloned) = match staged {
            Ok(done) => done,
            Err(why) => {
                let _ = std::fs::remove_file(&staging);
                return Err(why);
            }
        };
        let shard = key.shard();
        if !readied_shards.contains(shard) {
            if let Err(e) = self.ready_dir(&[AREA_BARE, shard]) {
                let _ = std::fs::remove_file(&staging);
                return Err(e.to_string());
            }
            readied_shards.insert(shard.to_string());
        }
        self.publish_cast_staged(&staging, &key, size, cloned).map_err(|e| e.to_string())?;
        Ok((key, size, holds_root))
    }

    /// Writes the record under the bound key when an artifact holds the work-tree
    /// root, otherwise under the portable key; skips silently when the latch is held.
    fn publish_cast(&self, scene: &CaptureScene, gathered: Gathered, stored: Stored) -> Result<usize, CaptureStop> {
        let tree = tree_of(&scene.checkout_top, &scene.head).ok_or_else(|| CaptureStop::NotRecorded("the tree id cannot be read".to_string()))?;
        self.publish_cast_with_tree(scene, tree, gathered, stored)
    }

    fn publish_cast_with_tree(&self, scene: &CaptureScene, tree: String, gathered: Gathered, stored: Stored) -> Result<usize, CaptureStop> {
        let primary_rels: BTreeSet<String> = stored.artifacts.iter().map(|a| a.rel.clone()).collect();
        let stat_seeds = gathered.stat_seeds;
        let record = CastRecord { tree, artifacts: stored.artifacts, seen: gathered.seen, env: gathered.env, external: gathered.external };
        let key = if stored.bound { scene.bound } else { scene.portable };
        self.write_cast_with_companion(&key, &record, Some((scene, &primary_rels))).map_err(|e| match e {
            DepotError::Busy => CaptureStop::NotRecorded("another process is writing this record".to_string()),
            other => CaptureStop::NotRecorded(other.to_string()),
        })?;
        self.merge_cast_stat_cache(&key, stat_seeds);
        write_noop_seal_from_scene(scene, &record);
        Ok(record.artifacts.len())
    }

    /// Writes a cast record under `LatchKind::Cast`, staging the record first, capturing
    /// its companion bundle and whole-`<shelf>` macOS snapshot while holding the latch,
    /// and atomically renaming the cast record into place last so no reader can ever
    /// observe a cast record before its companion and snapshot are ready for replay 1.
    fn write_cast_with_companion(
        &self,
        key: &HexKey,
        record: &CastRecord,
        companion: Option<(&CaptureScene, &BTreeSet<String>)>,
    ) -> Result<(), DepotError> {
        let text = record.encode();
        if text.len() as u64 > CAST_RECORD_LIMIT_BYTES {
            return Err(DepotError::BadName("the record exceeds the size limit".to_string()));
        }
        #[cfg(debug_assertions)]
        if CastRecord::decode(text.as_bytes()).as_ref() != Some(record) {
            return Err(DepotError::BadName("the record does not round-trip".to_string()));
        }
        let _latch = self.try_latch(LatchKind::Cast, key.as_str())?;
        self.ready_dir(&[AREA_CASTS, key.shard()])?;
        let staging = self.dock_path("cast")?;
        let dest = sharded_path(&self.base(), AREA_CASTS, key);
        let staged = (|| {
            let mut file = mint_owner_file(&staging)?;
            file.write_all(text.as_bytes())?;
            file.flush()
        })();
        if let Err(e) = staged {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("publish", &dest, e));
        }
        if let Some((scene, primary_rels)) = companion {
            if let Err(why) = self.record_companion(key, scene, primary_rels) {
                trace(&format!("companion capture skipped: {why}"));
            }
            #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
            if !self.verify_reads() && crate::cow::supports_dir_cow_pair(&self.base(), &scene.shelf) {
                let record_digest = crate::hexkey::hash_of_bytes(text.as_bytes());
                let scene_plan = CastPlan {
                    portable: scene.portable,
                    bound: scene.bound,
                    checkout_top: scene.checkout_top.clone(),
                    checkout_given: scene.checkout_top.clone(),
                    tree_top: scene.tree_top.clone(),
                    yard: scene.yard.clone(),
                    shelf: scene.shelf.clone(),
                    profile: String::new(),
                    subcommand: String::new(),
                    test_mode: scene.test_mode,
                    head: scene.head.clone(),
                    git_dir: PathBuf::new(),
                    common_dir: PathBuf::new(),
                    max_tracked_mtime_ns: None,
                    pre_build_index_mtime: None,
                    found: None,
                    noop_sealed: false,
                    dirty_paths: Vec::new(),
                    suppressed: false,
                    cargo_env: Vec::new(),
                };
                let _ = self.record_cast_snapshot(key, record, &record_digest, &scene_plan, true);
            }
        }
        if let Err(e) = std::fs::rename(&staging, &dest) {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("publish", &dest, e));
        }
        Ok(())
    }
}

/// Extracts `(cast_key, record_digest)` from a whole-`<shelf>` snapshot `.meta` file
/// header (used by `upkeep::trim` across all platforms).
pub(crate) fn cast_snapshot_meta_owner(bytes: &[u8]) -> Option<(HexKey, HexKey)> {
    if bytes.len() != CAST_SNAPSHOT_META_BYTES || &bytes[..8] != CAST_SNAPSHOT_META_MAGIC {
        return None;
    }
    if bytes[88] > 1 || bytes[89..96].iter().any(|&b| b != 0) {
        return None;
    }
    let cast_key: [u8; 32] = bytes[8..40].try_into().ok()?;
    let record_digest: [u8; 32] = bytes[40..72].try_into().ok()?;
    Some((HexKey::from_digest(&cast_key), HexKey::from_digest(&record_digest)))
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotMeta {
    cast_key: HexKey,
    record_digest: HexKey,
    snapshot_stamp_ns: i128,
    has_delta_dir: bool,
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
impl SnapshotMeta {
    fn encode(&self) -> [u8; CAST_SNAPSHOT_META_BYTES] {
        let mut out = [0u8; CAST_SNAPSHOT_META_BYTES];
        out[..8].copy_from_slice(CAST_SNAPSHOT_META_MAGIC);
        out[8..40].copy_from_slice(&self.cast_key.digest());
        out[40..72].copy_from_slice(&self.record_digest.digest());
        out[72..88].copy_from_slice(&self.snapshot_stamp_ns.to_le_bytes());
        out[88] = u8::from(self.has_delta_dir);
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != CAST_SNAPSHOT_META_BYTES || &bytes[..8] != CAST_SNAPSHOT_META_MAGIC {
            return None;
        }
        if bytes[88] > 1 || bytes[89..96].iter().any(|&b| b != 0) {
            return None;
        }
        let cast_key: [u8; 32] = bytes[8..40].try_into().ok()?;
        let record_digest: [u8; 32] = bytes[40..72].try_into().ok()?;
        let mut at = 72usize;
        let snapshot_stamp_ns = read_i128_le(bytes, &mut at)?;
        Some(Self {
            cast_key: HexKey::from_digest(&cast_key),
            record_digest: HexKey::from_digest(&record_digest),
            snapshot_stamp_ns,
            has_delta_dir: bytes[88] != 0,
        })
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[derive(Debug)]
enum SnapshotOutcome {
    Restored { artifacts: usize, mtimes_refreshed: bool },
    Refused(String),
    Missing,
    Fallback,
}

fn canonical_longest_existing(path: &Path) -> PathBuf {
    if let Ok(real) = std::fs::canonicalize(path) {
        return real;
    }
    for anc in path.ancestors().skip(1) {
        if anc.as_os_str().is_empty() {
            break;
        }
        if let Ok(real) = std::fs::canonicalize(anc) {
            return match path.strip_prefix(anc) {
                Ok(rest) if !rest.as_os_str().is_empty() => real.join(rest),
                _ => real,
            };
        }
    }
    path.to_path_buf()
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn cast_snapshot_key(
    cast_key: &HexKey,
    record_digest: &HexKey,
    companion_digest: &HexKey,
    canonical_shelf: &Path,
    canonical_checkout: &Path,
    canonical_tree: &Path,
    exe: &ExeIdentity,
) -> HexKey {
    let mut h = Sha256::new();
    h.field("whizzler-cast-snapshot/k2");
    h.field(cast_key.as_str());
    h.field(record_digest.as_str());
    h.field(companion_digest.as_str());
    h.field(key::os_bytes(canonical_shelf.as_os_str()));
    h.field(key::os_bytes(canonical_checkout.as_os_str()));
    h.field(key::os_bytes(canonical_tree.as_os_str()));
    h.field(exe.version.as_bytes());
    h.field(exe.digest.as_slice());
    HexKey::from_digest(&h.finish())
}

pub(crate) fn system_time_to_ns(t: SystemTime) -> Option<i128> {
    match t.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(d) => i128::try_from(d.as_nanos()).ok(),
        Err(e) => i128::try_from(e.duration().as_nanos()).ok().map(|n| -n),
    }
}

/// Folds the mtime of a regular file (when present) into `acc`. Missing files leave `acc`
/// untouched; symlinks, non-files, or any non-`NotFound` stat error conservatively clear
/// `acc` to `None` so callers fall back to refreshing companion mtimes.
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn fold_stat_mtime_ns(path: &Path, acc: &mut Option<i128>) {
    if acc.is_none() {
        return;
    }
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Ok(meta) if meta.is_file() => {
            if let Some(ns) = meta.modified().ok().and_then(system_time_to_ns) {
                *acc = acc.map(|cur| cur.max(ns));
            } else {
                *acc = None;
            }
        }
        _ => {
            *acc = None;
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn shelf_has_delta_or_splice(shelf: &Path) -> bool {
    std::fs::symlink_metadata(shelf.join(".whizzler-delta")).is_ok()
        || std::fs::symlink_metadata(shelf.join(".wz-splice")).is_ok()
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
const SNAPSHOT_PARALLEL_FROM_COUNT: usize = 64;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
const SNAPSHOT_THREADS_COUNT: usize = 8;

/// Places `artifacts` from `bare_root` into freshly created `staging`, pre-creating
/// unique parent directories sequentially and cloning artifacts in parallel when
/// `artifacts.len() >= SNAPSHOT_PARALLEL_FROM_COUNT` with no duplicate relative paths.
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn place_snapshot_artifacts(staging: &Path, bare_root: &Path, artifacts: &[CastArtifact]) -> bool {
    let mut parents: BTreeSet<PathBuf> = BTreeSet::new();
    let mut seen_rels: HashSet<String> = HashSet::with_capacity(artifacts.len());
    let mut has_dup_rel = false;
    for artifact in artifacts {
        if !artifact_rel_is_safe(&artifact.rel) {
            return false;
        }
        if !seen_rels.insert(artifact.rel.to_ascii_lowercase()) {
            has_dup_rel = true;
        }
        if let Some((parent, _)) = artifact.rel.rsplit_once('/') {
            parents.insert(staging.join(parent));
        }
    }
    for parent in parents {
        if std::fs::create_dir_all(parent).is_err() {
            return false;
        }
    }
    let place_one = |artifact: &CastArtifact, check_existing: bool| -> bool {
        let dst = staging.join(&artifact.rel);
        if check_existing && std::fs::symlink_metadata(&dst).is_ok() {
            let _ = std::fs::remove_file(&dst);
        }
        let src = bare_root.join(artifact.key.shard()).join(artifact.key.as_str());
        duplicate_into(&src, &dst).is_ok()
            && chmod_path(&dst, if artifact.executable { RESTORED_EXEC_MODE } else { RESTORED_FILE_MODE }).is_ok()
    };
    if artifacts.len() < SNAPSHOT_PARALLEL_FROM_COUNT || has_dup_rel {
        return artifacts.iter().all(|a| place_one(a, true));
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .clamp(1, SNAPSHOT_THREADS_COUNT)
        .min(artifacts.len());
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut worker_panicked = false;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= artifacts.len() {
                        break;
                    }
                    if !place_one(&artifacts[i], false) {
                        failed.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }));
        }
        for h in handles {
            if h.join().is_err() {
                worker_panicked = true;
            }
        }
    });
    !worker_panicked && !failed.load(Ordering::Relaxed)
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
impl Depot {
    fn snapshot_key_for_plan(
        &self,
        cast_key: &HexKey,
        record_digest: &HexKey,
        plan: &CastPlan,
    ) -> Option<(HexKey, bool, Option<Vec<u8>>)> {
        self.snapshot_key_for_plan_with(cast_key, record_digest, plan, false)
    }

    fn snapshot_key_for_plan_with(
        &self,
        cast_key: &HexKey,
        record_digest: &HexKey,
        plan: &CastPlan,
        shelf_missing_yard_checked: bool,
    ) -> Option<(HexKey, bool, Option<Vec<u8>>)> {
        let (companion_digest, snapshot_safe, tree_mtimes_bytes) =
            self.snapshot_companion_state_digest(cast_key, self.verify_reads())?;
        let direct_child_of_yard = plan.shelf.parent() == Some(plan.yard.as_path());
        // When the caller already verified `plan.shelf` is missing and `plan.yard` is either
        // a real directory or `NotFound`, `plan.yard` is already canonical (or longest-existing
        // canonical from `plan_inner`), so a direct child matches `canonical_longest_existing`.
        let canonical_shelf = if shelf_missing_yard_checked
            && direct_child_of_yard
            && let Ok(rel) = plan.shelf.strip_prefix(&plan.yard)
        {
            plan.yard.join(rel)
        } else {
            match std::fs::canonicalize(&plan.shelf) {
                Ok(real) => real,
                Err(_) => match plan.shelf.strip_prefix(&plan.yard) {
                    Ok(rel)
                        if direct_child_of_yard
                            && std::fs::symlink_metadata(&plan.yard)
                                .is_ok_and(|m| m.is_dir()) =>
                    {
                        plan.yard.join(rel)
                    }
                    _ => canonical_longest_existing(&plan.shelf),
                },
            }
        };
        // `plan.checkout_top` and `plan.tree_top` are already canonicalized by `plan_inner`.
        let snap_key = cast_snapshot_key(
            cast_key,
            record_digest,
            &companion_digest,
            &canonical_shelf,
            &plan.checkout_top,
            &plan.tree_top,
            &current_exe_identity(),
        );
        Some((snap_key, snapshot_safe, tree_mtimes_bytes))
    }

    fn snapshot_paths(&self, snap_key: &HexKey) -> (PathBuf, PathBuf) {
        let dir = self.base().join(AREA_WZ).join(CAST_SNAPSHOTS_DIR).join(snap_key.shard());
        (dir.join(snap_key.as_str()), dir.join(format!("{}.meta", snap_key.as_str())))
    }

    fn snapshot_is_valid(&self, snap_key: &HexKey, cast_key: &HexKey, record_digest: &HexKey) -> bool {
        let Ok(Some(_)) = self.seek_dir(&[AREA_WZ, CAST_SNAPSHOTS_DIR, snap_key.shard(), snap_key.as_str()]) else {
            return false;
        };
        let (_, meta_path) = self.snapshot_paths(snap_key);
        let Ok((mut meta_file, meta_stat)) = open_regular_unfollowed(&meta_path) else {
            return false;
        };
        if meta_stat.len() != CAST_SNAPSHOT_META_BYTES as u64 {
            return false;
        }
        let Ok(meta_bytes) = read_capped(&mut meta_file, CAST_SNAPSHOT_META_BYTES as u64) else {
            return false;
        };
        SnapshotMeta::decode(&meta_bytes).is_some_and(|meta| {
            !meta.has_delta_dir && meta.cast_key == *cast_key && meta.record_digest == *record_digest
        })
    }

    /// Assembles a depot-local whole-`<shelf>` APFS snapshot strictly from `CastRecord`
    /// artifacts, expanded `*.trim-paths.json` companions, and snapshotted companion trees
    /// (never `.wz-cast-head`, lock files, or stray shelf entries). Write-once per `snap_key`
    /// so a live snapshot is never mutated in-place. Skips when delta/splice state is present
    /// so dev fast-edit stays on the companion path.
    fn record_cast_snapshot(
        &self,
        cast_key: &HexKey,
        record: &CastRecord,
        record_digest: &HexKey,
        plan: &CastPlan,
        check_live_shelf_for_delta: bool,
    ) -> bool {
        if self.verify_reads() || !crate::cow::supports_dir_cow_pair(&self.base(), &plan.shelf) {
            return false;
        }
        if check_live_shelf_for_delta && shelf_has_delta_or_splice(&plan.shelf) {
            trace("whole-shelf snapshot skipped: shelf contains delta/splice state");
            return false;
        }
        let Some((snap_key, snapshot_safe, _)) = self.snapshot_key_for_plan(cast_key, record_digest, plan) else {
            trace("whole-shelf snapshot skipped: companion state digest unavailable");
            return false;
        };
        if !snapshot_safe {
            trace("whole-shelf snapshot skipped: companion state is not snapshot-safe");
            return false;
        }
        // Write-once: if this key already has a valid directory and `.meta`, do not touch it.
        if self.snapshot_is_valid(&snap_key, cast_key, record_digest) {
            return true;
        }
        let (dest, meta_path) = self.snapshot_paths(&snap_key);
        if std::fs::symlink_metadata(&dest).is_ok() {
            return self.snapshot_is_valid(&snap_key, cast_key, record_digest);
        }
        let Some(trim_paths) = self.snapshot_companion_trim_paths(cast_key, plan) else {
            trace("whole-shelf snapshot skipped: companion trim-paths unavailable");
            return false;
        };
        let has_trees = self.companion_trees_present(cast_key);
        if record.artifacts.is_empty() && trim_paths.is_empty() && !has_trees {
            trace("whole-shelf snapshot skipped: no artifacts, trim-paths, or trees");
            return false;
        }
        let Ok((bare_root, _)) = self.check_cast_artifacts(&record.artifacts, false) else {
            trace("whole-shelf snapshot skipped: bare artifacts check failed");
            return false;
        };
        let Ok(shard_dir) = self.ready_dir(&[AREA_WZ, CAST_SNAPSHOTS_DIR, snap_key.shard()]) else {
            return false;
        };
        let staging = shard_dir.join(format!(".wz~{}.{}.{}", snap_key.as_str(), std::process::id(), next_seq()));
        if crate::fsguard::mint_owner_dir(&staging).is_err() {
            return false;
        }
        let assembled = (|| -> Option<SystemTime> {
            if !place_snapshot_artifacts(&staging, &bare_root, &record.artifacts) {
                return None;
            }
            for (rel, body) in &trim_paths {
                if !artifact_rel_is_safe(rel) {
                    return None;
                }
                let dst = staging.join(rel);
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent).ok()?;
                }
                if std::fs::symlink_metadata(&dst).is_ok() {
                    let _ = std::fs::remove_file(&dst);
                }
                let mut f = mint_owner_file(&dst).ok()?;
                f.write_all(body.as_bytes()).ok()?;
                drop(f);
                chmod_path(&dst, RESTORED_FILE_MODE).ok()?;
            }
            if has_trees {
                let (restored, stamp_now) = self.restore_companion_trees_for_snapshot(cast_key, plan, &staging);
                if restored == 0 {
                    return None;
                }
                Some(stamp_now)
            } else {
                Some(SystemTime::now())
            }
        })();
        let Some(stamp_now) = assembled else {
            let _ = crate::fsguard::erase_path(&staging);
            return false;
        };
        let Some(snapshot_stamp_ns) = system_time_to_ns(stamp_now) else {
            let _ = crate::fsguard::erase_path(&staging);
            return false;
        };
        if std::fs::symlink_metadata(&dest).is_ok() {
            let _ = crate::fsguard::erase_path(&staging);
            return self.snapshot_is_valid(&snap_key, cast_key, record_digest);
        }
        if std::fs::rename(&staging, &dest).is_err() {
            let _ = crate::fsguard::erase_path(&staging);
            return self.snapshot_is_valid(&snap_key, cast_key, record_digest);
        }
        let meta = SnapshotMeta {
            cast_key: *cast_key,
            record_digest: *record_digest,
            snapshot_stamp_ns,
            has_delta_dir: false,
        };
        if swap_in_owner_note(&meta_path, &meta.encode()).is_err() {
            let trash = shard_dir.join(format!(".wz~abort.{}.{}.{}", snap_key.as_str(), std::process::id(), next_seq()));
            if std::fs::rename(&dest, &trash).is_ok() {
                let _ = crate::fsguard::erase_path(&trash);
            }
            return false;
        }
        true
    }

    fn try_restore_cast_snapshot(&self, plan: &CastPlan, found: &FoundCast) -> SnapshotOutcome {
        if self.verify_reads() || !crate::cow::supports_dir_cow_pair(&self.base(), &plan.shelf) {
            return SnapshotOutcome::Fallback;
        }
        let tracing = trace_on();
        let t_start = tracing.then(Instant::now);
        match std::fs::symlink_metadata(&plan.shelf) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            _ => return SnapshotOutcome::Fallback,
        }
        // Refuse symlinked yard or intermediate target/<triple> directories before hashing or writing.
        let (yard_checked_missing_or_dir, yard_existed_as_dir) = match std::fs::symlink_metadata(&plan.yard) {
            Ok(m) if !m.is_dir() => {
                return SnapshotOutcome::Refused(cast_refused_symlink(&plan.yard.to_string_lossy()));
            }
            Ok(_) => (true, true),
            Err(e) => (e.kind() == std::io::ErrorKind::NotFound, false),
        };
        if let Some(parent) = plan.shelf.parent()
            && parent != plan.yard
            && let Ok(m) = std::fs::symlink_metadata(parent)
            && !m.is_dir()
        {
            return SnapshotOutcome::Refused(cast_refused_symlink(&parent.to_string_lossy()));
        }
        let Some((snap_key, snapshot_safe, tree_mtimes_bytes)) =
            self.snapshot_key_for_plan_with(&found.key, &found.record_digest, plan, yard_checked_missing_or_dir)
        else {
            return SnapshotOutcome::Fallback;
        };
        if !snapshot_safe {
            return SnapshotOutcome::Fallback;
        }
        let (_snap_path, meta_path) = self.snapshot_paths(&snap_key);
        let (mut meta_file, meta_stat) = match open_regular_unfollowed(&meta_path) {
            Ok(pair) => pair,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return SnapshotOutcome::Missing,
            Err(_) => return SnapshotOutcome::Fallback,
        };
        if meta_stat.len() != CAST_SNAPSHOT_META_BYTES as u64 {
            return SnapshotOutcome::Fallback;
        }
        let Ok(meta_bytes) = read_capped(&mut meta_file, CAST_SNAPSHOT_META_BYTES as u64) else {
            return SnapshotOutcome::Fallback;
        };
        let Some(meta) = SnapshotMeta::decode(&meta_bytes) else {
            return SnapshotOutcome::Fallback;
        };
        if meta.has_delta_dir || meta.cast_key != found.key || meta.record_digest != found.record_digest {
            return SnapshotOutcome::Fallback;
        }
        let snapshot_dir = match self.seek_dir(&[AREA_WZ, CAST_SNAPSHOTS_DIR, snap_key.shard(), snap_key.as_str()]) {
            Ok(Some(dir)) => dir,
            Ok(None) => return SnapshotOutcome::Missing,
            Err(_) => return SnapshotOutcome::Fallback,
        };
        let t_after_key = tracing.then(Instant::now);
        if let Err(why) = self.check_cast_env(plan, &found.record) {
            return SnapshotOutcome::Refused(why);
        }
        let t_after_env = tracing.then(Instant::now);
        let cover_paths = (plan.tree_top == plan.checkout_top
            && !plan.git_dir.as_os_str().is_empty()
            && plan.max_tracked_mtime_ns.is_some())
        .then(|| {
            [
                plan.git_dir.join("HEAD"),
                plan.git_dir.join("index"),
                plan.tree_top.join("Cargo.toml"),
                plan.tree_top.join(LOCK_LEAF),
            ]
        });
        let (max_seen_mtime_ns, covered_mask) = match self.check_cast_inputs_with_max_mtime_covering(
            plan,
            &found.key,
            &found.record,
            false,
            cover_paths.as_ref(),
        ) {
            Ok((_, max_seen, mask)) => (max_seen, mask),
            Err(why) => return SnapshotOutcome::Refused(why),
        };
        let t_after_inputs = tracing.then(Instant::now);
        // `!self.verify_reads()` already holds and `snapshot_dir` is a write-once APFS
        // snapshot assembled from verified bare objects and sealed with matching
        // `(cast_key, record_digest)` metadata; restoring clones `snapshot_dir` directly
        // without reading `AREA_BARE`, so avoid redundant `lstat`s on bare objects here.
        if let Some(parent) = plan.shelf.parent() {
            if !(yard_existed_as_dir && parent == plan.yard)
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                return SnapshotOutcome::Refused(format!("restore failed: {} ({e})", parent.display()));
            }
            if !std::fs::symlink_metadata(&plan.yard).is_ok_and(|m| m.is_dir()) {
                return SnapshotOutcome::Refused(cast_refused_symlink(&plan.yard.to_string_lossy()));
            }
            if parent != plan.yard && !std::fs::symlink_metadata(parent).is_ok_and(|m| m.is_dir()) {
                return SnapshotOutcome::Refused(cast_refused_symlink(&parent.to_string_lossy()));
            }
        }
        if crate::cow::clone_dir_parallel_or_fail(&snapshot_dir, &plan.shelf).is_err() {
            return SnapshotOutcome::Fallback;
        }
        let t_after_clone = tracing.then(Instant::now);
        let mut max_input_mtime = if let Some(tracked) = plan.max_tracked_mtime_ns
            && cover_paths.is_some()
        {
            max_seen_mtime_ns.map(|seen| tracked.max(seen))
        } else {
            None
        };
        if max_input_mtime.is_some()
            && let Some(ref paths) = cover_paths
        {
            for (bit, p) in paths.iter().enumerate() {
                if covered_mask & (1u8 << bit) == 0 {
                    fold_stat_mtime_ns(p, &mut max_input_mtime);
                }
            }
        }
        let stamp_valid = meta.snapshot_stamp_ns >= 0
            && system_time_to_ns(SystemTime::now()).is_some_and(|now_ns| meta.snapshot_stamp_ns < now_ns);
        let mtimes_refreshed = if stamp_valid && max_input_mtime.is_some_and(|m| m < meta.snapshot_stamp_ns) {
            false
        } else {
            self.refresh_companion_tree_mtimes(&found.key, &plan.shelf, tree_mtimes_bytes.as_deref());
            true
        };
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) =
            (t_start, t_after_key, t_after_env, t_after_inputs, t_after_clone)
        {
            let t5 = Instant::now();
            say_cast_trace(&format!(
                "snapshot phases: key={:.2}ms env={:.2}ms inputs={:.2}ms clone={:.2}ms mtime={:.2}ms (mtimes_refreshed={mtimes_refreshed})",
                t1.duration_since(t0).as_secs_f64() * 1000.0,
                t2.duration_since(t1).as_secs_f64() * 1000.0,
                t3.duration_since(t2).as_secs_f64() * 1000.0,
                t4.duration_since(t3).as_secs_f64() * 1000.0,
                t5.duration_since(t4).as_secs_f64() * 1000.0,
            ));
        }
        SnapshotOutcome::Restored { artifacts: found.record.artifacts.len(), mtimes_refreshed }
    }
}

fn join_phase<T>(
    handle: std::thread::ScopedJoinHandle<'_, Result<T, CaptureStop>>,
    label: &str,
) -> Result<T, CaptureStop> {
    handle
        .join()
        .unwrap_or_else(|_| Err(CaptureStop::NotRecorded(format!("{label} worker panicked"))))
}

/// What a capture needs (from a plan or a recorder job).
pub(crate) struct CaptureScene {
    pub portable: HexKey,
    pub bound: HexKey,
    pub needles: Vec<Vec<u8>>,
    pub checkout_top: PathBuf,
    pub tree_top: PathBuf,
    pub yard: PathBuf,
    pub shelf: PathBuf,
    pub subcommand: String,
    pub test_mode: bool,
    pub head: String,
}

/// Why a capture stopped.
pub(crate) enum CaptureStop {
    NotRecorded(String),
    /// `HEAD`, `tree` or `outputs` changed (recorder only).
    Aborted(&'static str),
}

impl CaptureStop {
    fn why(&self) -> String {
        match self {
            CaptureStop::NotRecorded(why) => why.clone(),
            CaptureStop::Aborted(what) => format!("{what} changed"),
        }
    }
}

pub(crate) struct Gathered {
    seen: Vec<SeenInput>,
    env: Vec<(String, Option<String>)>,
    external: Vec<SeenInput>,
    stat_seeds: Vec<StatSeed>,
}

pub(crate) struct Stored {
    artifacts: Vec<CastArtifact>,
    bound: bool,
}

/// One artifact Cargo listed for the profile directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ListedArtifact {
    pub rel: String,
    pub path: PathBuf,
    pub executable: bool,
}

/// Verifies that every component in `parts` below `shelf` is a real directory
/// (never a symlink) and that the resolved path matches `expected_real`.
fn real_subdir(shelf: &Path, parts: &[&str], expected_real: &Path) -> Option<PathBuf> {
    let mut cur = shelf.to_path_buf();
    for part in parts {
        cur.push(part);
        if !std::fs::symlink_metadata(&cur).is_ok_and(|m| m.is_dir()) {
            return None;
        }
    }
    (std::fs::canonicalize(&cur).ok().as_deref() == Some(expected_real)).then_some(cur)
}

fn resolve_listed_parent(
    shelf: &Path,
    shelf_real: &Path,
    parent: &Path,
    include_test_dirs: bool,
) -> Option<(String, PathBuf)> {
    let parent_real = std::fs::canonicalize(parent).ok()?;
    let rel_parent = parent_real.strip_prefix(shelf_real).ok()?;
    let mut parts: Vec<&str> = Vec::new();
    for comp in rel_parent.components() {
        match comp {
            std::path::Component::Normal(seg) => parts.push(seg.to_str()?),
            _ => return None,
        }
    }
    match parts.as_slice() {
        [] => Some((String::new(), shelf.to_path_buf())),
        [dir] if *dir == EXAMPLES_DIR || (include_test_dirs && *dir == DEPS_DIR) => {
            let local_dir = real_subdir(shelf, &[*dir], &parent_real)?;
            Some(((*dir).to_string(), local_dir))
        }
        [build, pkg, hash, out]
            if include_test_dirs
                && *build == BUILD_DIR
                && leaf_is_safe(pkg)
                && leaf_is_safe(hash)
                && *out == OUT_DIR =>
        {
            let local_dir = real_subdir(shelf, &[build, pkg, hash, out], &parent_real)?;
            Some((format!("{BUILD_DIR}/{pkg}/{hash}/{OUT_DIR}"), local_dir))
        }
        _ => None,
    }
}

/// Reads compiler-artifact messages and keeps each regular file whose parent is the
/// profile directory or its (real) `examples` directory, with a safe leaf. Dep-info
/// files and directories are skipped; duplicates dropped. Empty → error.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn list_artifacts(listing: &[u8], shelf: &Path) -> Result<Vec<ListedArtifact>, String> {
    list_artifacts_for(listing, shelf, false)
}

/// Reads compiler-artifact messages. When `include_test_dirs` is `false` (`build`/`b`),
/// keeps only regular files in `<shelf>/` and `<shelf>/examples/`. When `true`
/// (`test`/`t`), additionally keeps regular files in `<shelf>/deps/` and Cargo 1.102+
/// `<shelf>/build/<pkg>/<hash>/out/` (test harness executables and `.rlib`/`.rmeta`
/// artifacts), strictly verifying every directory component is a real directory under
/// `shelf` and skipping `.d` dep-info files, `custom-build` targets (build-script
/// binaries/wrappers), and non-regular entries.
pub(crate) fn list_artifacts_for(listing: &[u8], shelf: &Path, include_test_dirs: bool) -> Result<Vec<ListedArtifact>, String> {
    let shelf_real = std::fs::canonicalize(shelf).map_err(|e| format!("{}: {e}", shelf.display()))?;
    let artifact_finder = memchr::memmem::Finder::new(ARTIFACT_REASON.as_bytes());
    let mut parent_cache: HashMap<PathBuf, Option<(String, PathBuf)>> = HashMap::new();
    let mut found: BTreeMap<String, ListedArtifact> = BTreeMap::new();
    for line in listing.split(|b| *b == b'\n') {
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() || artifact_finder.find(trimmed).is_none() {
            continue;
        }
        let Ok(message) = serde_json::from_slice::<serde_json::Value>(trimmed) else { continue };
        if message.get("reason").and_then(|r| r.as_str()) != Some(ARTIFACT_REASON) {
            continue;
        }
        if message
            .get("target")
            .and_then(|t| t.get("kind"))
            .and_then(|k| k.as_array())
            .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some(CUSTOM_BUILD_KIND)))
        {
            continue;
        }
        let executable = message.get("executable").and_then(|e| e.as_str()).map(PathBuf::from);
        let Some(files) = message.get("filenames").and_then(|f| f.as_array()) else { continue };
        for file in files.iter().filter_map(|f| f.as_str()) {
            let path = PathBuf::from(file);
            let Some(leaf) = path.file_name().and_then(|l| l.to_str()) else { continue };
            if !leaf_is_safe(leaf)
                || path.extension().is_some_and(|e| e == DEP_INFO_EXT)
                || companion::is_trim_paths_sidecar(leaf)
            {
                continue;
            }
            let Some(parent) = path.parent() else { continue };
            let resolved = if let Some(cached) = parent_cache.get(parent) {
                cached.as_ref()
            } else {
                let entry = resolve_listed_parent(shelf, &shelf_real, parent, include_test_dirs);
                parent_cache.entry(parent.to_path_buf()).or_insert(entry).as_ref()
            };
            let Some((rel_prefix, local_dir)) = resolved else {
                continue;
            };
            let rel = if rel_prefix.is_empty() {
                leaf.to_string()
            } else {
                format!("{rel_prefix}/{leaf}")
            };
            let local = local_dir.join(leaf);
            if !artifact_rel_is_safe(&rel) || !std::fs::symlink_metadata(&local).is_ok_and(|m| m.is_file()) {
                continue;
            }
            let is_exec = executable.as_deref() == Some(path.as_path());
            found.entry(rel.clone()).or_insert(ListedArtifact { rel, path: local, executable: is_exec });
        }
    }
    if found.is_empty() {
        return Err("Cargo listed no artifacts in the profile directory".to_string());
    }
    Ok(found.into_values().collect())
}

fn read_wzid_sha_if_matching(artifact: &Path, expected: &InodeStamp) -> Option<HexKey> {
    let mut wzid_name = artifact.as_os_str().to_os_string();
    wzid_name.push(".wzid");
    let (mut file, meta) = open_regular_unfollowed(&PathBuf::from(wzid_name)).ok()?;
    if meta.len() > 1024 {
        return None;
    }
    let bytes = read_capped(&mut file, 1024).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?;
    let mut lines = text.lines();
    if lines.next()? != "wzid 1" {
        return None;
    }
    let sha = HexKey::parse(lines.next()?.strip_prefix("sha ")?)?;
    let _unit = lines.next()?.strip_prefix("unit ")?;
    let _complete = lines.next()?.strip_prefix("complete ")?;
    let mut fields = lines.next()?.strip_prefix("stamp ")?.split(' ');
    if lines.next().is_some() {
        return None;
    }
    let dev: u64 = fields.next()?.parse().ok()?;
    let ino: u64 = fields.next()?.parse().ok()?;
    let len: u64 = fields.next()?.parse().ok()?;
    let mod_ns: i128 = fields.next()?.parse().ok()?;
    let chg_ns: i128 = fields.next()?.parse().ok()?;
    if fields.next().is_some() {
        return None;
    }
    (dev == expected.dev
        && ino == expected.ino
        && len == expected.len
        && mod_ns == expected.mtime_ns
        && chg_ns == expected.ctime_ns)
        .then_some(sha)
}

/// Reuses a matching `<artifact>.wzid` bare content SHA-256 when the bare object
/// already exists, avoiding SHA-256 hashing and `clonefile`/hard-link staging while
/// still running the full streaming `NeedleScan` for `holds_root`.
fn try_reuse_wzid_object(
    src: &Path,
    meta: &std::fs::Metadata,
    needles: &[Vec<u8>],
    bare_root: &Path,
    readied_shards: &HashSet<String>,
    buf: &mut Vec<u8>,
) -> Option<(HexKey, u64, bool)> {
    let expected = crate::fsguard::regular_stamp_from_meta(src, meta)?;
    let key = read_wzid_sha_if_matching(src, &expected)?;
    let shard = key.shard();
    let shard_dir = bare_root.join(shard);
    if !readied_shards.contains(shard)
        && !std::fs::symlink_metadata(&shard_dir)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
    {
        return None;
    }
    let dest = shard_dir.join(key.as_str());
    let dest_meta = std::fs::symlink_metadata(&dest).ok()?;
    if dest_meta.file_type().is_symlink() || !dest_meta.is_file() || dest_meta.len() != expected.len {
        return None;
    }
    // Refresh mtime when `nlink == 1` before streaming `src` so a concurrent `depot trim`
    // cannot unlink `dest` mid-scan; returns `Ok(false)` untouched when `nlink > 1`.
    let refreshed = crate::fsguard::refresh_mtime_if_unshared(&dest).ok()?;
    let (mut input, open_meta) = open_regular_unfollowed(src).ok()?;
    if crate::fsguard::regular_stamp_of_file(&input, &open_meta) != Some(expected) {
        return None;
    }
    if buf.is_empty() {
        buf.resize(STREAM_CHUNK_BYTES, 0);
    }
    let mut scan = NeedleScan::new(needles);
    let mut total = 0u64;
    loop {
        let n = input.read(buf).ok()?;
        if n == 0 {
            break;
        }
        scan.feed(&buf[..n]);
        total += n as u64;
    }
    let after_meta = input.metadata().ok()?;
    if total != expected.len || crate::fsguard::regular_stamp_of_file(&input, &after_meta) != Some(expected) {
        return None;
    }
    if !refreshed {
        let still = std::fs::symlink_metadata(&dest).ok()?;
        if still.file_type().is_symlink() || !still.is_file() || still.len() != expected.len {
            return None;
        }
    }
    Some((key, expected.len, scan.found))
}

/// Zero-allocation streaming multi-needle detector using precompiled `memchr::memmem::Finder`
/// that catches matches across chunk boundaries.
pub(super) struct NeedleScan<'a> {
    finders: Vec<memchr::memmem::Finder<'a>>,
    overlap: usize,
    tail: Vec<u8>,
    boundary: Vec<u8>,
    pub(super) found: bool,
}

impl<'a> NeedleScan<'a> {
    pub(super) fn new(needles: &'a [Vec<u8>]) -> NeedleScan<'a> {
        let finders: Vec<_> = needles
            .iter()
            .filter(|n| !n.is_empty())
            .map(|n| memchr::memmem::Finder::new(n.as_slice()))
            .collect();
        let max_len = needles.iter().map(Vec::len).max().unwrap_or(0);
        let overlap = max_len.saturating_sub(1);
        NeedleScan {
            finders,
            overlap,
            tail: Vec::with_capacity(overlap),
            boundary: Vec::with_capacity(overlap.saturating_mul(2)),
            found: false,
        }
    }

    pub(super) fn feed(&mut self, chunk: &[u8]) {
        if self.found || self.finders.is_empty() || chunk.is_empty() {
            return;
        }
        if !self.tail.is_empty() {
            let take = chunk.len().min(self.overlap);
            self.boundary.clear();
            self.boundary.extend_from_slice(&self.tail);
            self.boundary.extend_from_slice(&chunk[..take]);
            if self.finders.iter().any(|f| f.find(&self.boundary).is_some()) {
                self.found = true;
                return;
            }
        }
        if self.finders.iter().any(|f| f.find(chunk).is_some()) {
            self.found = true;
            return;
        }
        if self.overlap > 0 {
            if chunk.len() >= self.overlap {
                self.tail.clear();
                self.tail.extend_from_slice(&chunk[chunk.len() - self.overlap..]);
            } else {
                let total = self.tail.len() + chunk.len();
                if total > self.overlap {
                    self.tail.drain(..total - self.overlap);
                }
                self.tail.extend_from_slice(chunk);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    use std::{
        ffi::OsString,
        path::{Path, PathBuf},
        process::{Command, Stdio},
    };

    use super::{CargoFacts, CastPlan, CastRequest};
    use crate::layout::Depot;
    use crate::testkit::scratch_dir;

    pub(crate) struct FakeFacts {
        pub top: PathBuf,
        pub moves: bool,
    }

    impl CargoFacts for FakeFacts {
        fn config_moves_yard(&self, _dir: &Path) -> bool {
            self.moves
        }
        fn tree_top(&self, _dir: &Path) -> Option<PathBuf> {
            Some(self.top.clone())
        }
    }

    /// Runs `git` quietly with a fixed identity; panics on failure.
    pub(crate) fn git(dir: &Path, args: &[&str]) {
        // Git on Windows rejects `\\?\` verbatim prefixes produced by `fs::canonicalize`
        // (e.g. `git worktree add \\?\C:\...`). Strip the local-drive verbatim prefix.
        let clean_args: Vec<&str> = args
            .iter()
            .map(|&a| {
                if cfg!(windows) && !a.starts_with(r"\\?\UNC\") {
                    a.strip_prefix(r"\\?\").unwrap_or(a)
                } else {
                    a
                }
            })
            .collect();
        let status = Command::new("git")
            .args(["-c", "user.name=wz", "-c", "user.email=wz@example.invalid", "-c", "commit.gpgsign=false"])
            .args(["-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false"])
            .args(&clean_args)
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("git runs");
        assert!(status.success(), "git {clean_args:?}");
    }

    pub(crate) const MAIN_RS: &[u8] = b"fn main() {}\n";

    pub(crate) struct Scene {
        pub scratch: PathBuf,
        pub repo: PathBuf,
        pub depot: Depot,
        pub env: Vec<(OsString, OsString)>,
        pub facts: FakeFacts,
        pub words: Vec<OsString>,
        pub outside: PathBuf,
    }

    /// A committed one-crate repository, a claimed depot and an input outside the tree.
    pub(crate) fn scene(tag: &str) -> Scene {
        let scratch = scratch_dir(tag);
        let repo = scratch.join("repo");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::write(repo.join("Cargo.toml"), b"[package]\nname = \"app\"\n").unwrap();
        std::fs::write(repo.join("Cargo.lock"), b"version = 4\n").unwrap();
        std::fs::write(repo.join("src/main.rs"), MAIN_RS).unwrap();
        git(&repo, &["init", "-q"]);
        git(&repo, &["add", "-A"]);
        git(&repo, &["commit", "-q", "-m", "init"]);
        let root = scratch.join("depot");
        crate::edition::claim_root_dir(&root).unwrap();
        let outside = scratch.join("outside/input.txt");
        std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
        std::fs::write(&outside, b"v1").unwrap();
        let env = vec![
            (OsString::from("PATH"), std::env::var_os("PATH").unwrap_or_default()),
            (OsString::from("HOME"), scratch.join("home").into_os_string()),
            (OsString::from("MY_VAR"), OsString::from("1")),
        ];
        Scene {
            depot: Depot::at(&root).with_options(crate::DepotOptions { verify_reads: Some(false), ..crate::DepotOptions::default() }),
            facts: FakeFacts { top: repo.clone(), moves: false },
            words: vec![OsString::from("build")],
            scratch,
            repo,
            env,
            outside,
        }
    }

    impl Scene {
        pub(crate) fn request<'a>(&'a self, env: &'a [(OsString, OsString)]) -> CastRequest<'a> {
            CastRequest {
                cargo_words: &self.words,
                subcommand: "build",
                profile: "dev",
                targets: &[],
                quiet: true,
                uncached: false,
                timings_active: false,
                compiler_banner: "rustc 1.99.0",
                setup_print: "setup",
                handed_env: env,
                flag_files: &[],
                cwd: &self.repo,
                facts: &self.facts,
                cargo_config_paths: None,
                cargo_config_contents: None,
                canonical_cwd: None,
            }
        }

        pub(crate) fn plan(&self) -> Option<CastPlan> {
            self.depot.plan_cast(&self.request(&self.env))
        }

        /// Writes a fake build into `shelf` and returns Cargo's listing for it.
        pub(crate) fn fake_build(&self, shelf: &Path, app: &[u8]) -> Vec<u8> {
            let dep_info = format!(
                "{}: {} {}\n\n{}:\n",
                shelf.join("app").display(),
                self.repo.join("src/main.rs").display(),
                self.outside.display(),
                self.repo.join("src/main.rs").display()
            );
            crate::testkit::sow_files(
                shelf,
                &[
                    ("app", app),
                    ("app.d", dep_info.as_bytes()),
                    ("deps/app-1.d", b"# env-dep:MY_VAR=1\n# env-dep:CARGO_PKG_NAME=app\n"),
                    ("build/app-1/output", b"cargo:rerun-if-env-changed=OTHER_VAR\n"),
                    ("incremental/x.d", b"# env-dep:IGNORED_VAR\n"),
                ],
            );
            crate::fsguard::chmod_path(&shelf.join("app"), 0o755).unwrap();
            let app_path = shelf.join("app").display().to_string();
            let dep_path = shelf.join("app.d").display().to_string();
            let artifact = serde_json::json!({
                "reason": "compiler-artifact", "filenames": [app_path, dep_path], "executable": app_path,
            });
            format!("not json\n{artifact}\n{{\"reason\":\"build-finished\",\"success\":true}}\n").into_bytes()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    #[cfg(windows)]
    use std::time::Duration;
    use std::time::Instant;

    use super::fixture::{git, scene, MAIN_RS};
    use super::*;

    fn clear_mark(plan: &CastPlan) {
        let _ = std::fs::remove_file(plan.shelf().join(HEAD_MARK_LEAF));
        let _ = std::fs::remove_file(plan.shelf().join(NOOP_SEAL_LEAF));
    }

    #[test]
    fn cast_plan_record_try_end_to_end() {
        let s = scene("cast-e2e");
        let plan = s.plan().expect("a clean tree plans");
        assert!(!plan.holds_record());
        assert_eq!(plan.shelf(), s.repo.join("target/debug"));
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        match s.depot.record_cast(&plan, &listing) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 1),
            CastRecording::NotRecorded(why) => panic!("not recorded: {why}"),
        }
        let found = s.depot.load_cast(&plan.portable).expect("stored under the portable key");
        assert!(s.depot.load_cast(&plan.bound).is_none());
        assert_eq!(found.record.env, vec![("MY_VAR".to_string(), Some("1".to_string())), ("OTHER_VAR".to_string(), None)]);
        assert_eq!(found.record.seen.len(), 1, "main.rs is tracked, the outside input is not");
        assert_eq!(found.record.seen[0].path, s.outside.to_str().unwrap());
        assert_eq!(found.record.artifacts[0].rel, "app");
        assert!(found.record.artifacts[0].executable);

        // Recording wrote the verified no-op seal: the same HEAD on an unchanged tree hits NoOpSealed.
        let sealed = s.plan().expect("plans with verified no-op seal");
        assert!(sealed.holds_noop_seal());
        assert!(matches!(s.depot.try_cast(&sealed, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));
        clear_mark(&plan);

        let again = s.plan().expect("plans with a record");
        assert!(again.holds_record());
        std::fs::remove_file(plan.shelf().join("app")).unwrap();
        match s.depot.try_cast(&again, Instant::now(), true) {
            CastTry::Restored { artifacts, .. } => assert_eq!(artifacts, 1),
            _ => panic!("not restored"),
        }
        assert_eq!(std::fs::read(plan.shelf().join("app")).unwrap(), b"\x7fELF app body");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(plan.shelf().join("app")).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o755);
        }
        let sealed2 = s.plan().expect("a restore writes the verified no-op seal");
        assert!(sealed2.holds_noop_seal());
        assert!(matches!(s.depot.try_cast(&sealed2, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));
        clear_mark(&plan);

        // A recorded environment input that differs refuses the restore.
        let mut env = s.env.clone();
        env.retain(|(n, _)| n != "MY_VAR");
        env.push((OsString::from("MY_VAR"), OsString::from("2")));
        let changed_env = s.depot.plan_cast(&s.request(&env)).expect("MY_VAR does not shape the key");
        assert!(changed_env.holds_record());
        assert!(matches!(s.depot.try_cast(&changed_env, Instant::now(), true), CastTry::NotRestored));

        // A changed unseen input refuses the restore.
        std::fs::write(&s.outside, b"v2").unwrap();
        let changed_input = s.plan().expect("plans");
        assert!(matches!(s.depot.try_cast(&changed_input, Instant::now(), true), CastTry::NotRestored));
        std::fs::write(&s.outside, b"v1").unwrap();

        // A missing object refuses the restore.
        let object = s.depot.bare_path(&found.record.artifacts[0].key);
        let held = s.scratch.join("held-object");
        std::fs::rename(&object, &held).unwrap();
        let no_object = s.plan().expect("plans");
        assert!(matches!(s.depot.try_cast(&no_object, Instant::now(), true), CastTry::NotRestored));
        std::fs::rename(&held, &object).unwrap();

        // A symlinked profile directory is never written through.
        #[cfg(unix)]
        {
            let real = s.scratch.join("elsewhere");
            std::fs::create_dir_all(&real).unwrap();
            std::fs::rename(plan.shelf(), s.scratch.join("moved-debug")).unwrap();
            std::os::unix::fs::symlink(&real, plan.shelf()).unwrap();
            let linked = s.plan().expect("plans");
            assert!(matches!(s.depot.try_cast(&linked, Instant::now(), true), CastTry::NotRestored));
            assert!(std::fs::read_dir(&real).unwrap().next().is_none());
            std::fs::remove_file(plan.shelf()).unwrap();
            std::fs::rename(s.scratch.join("moved-debug"), plan.shelf()).unwrap();
        }

        // A dirty tree is not applicable and leaves no marker.
        std::fs::write(s.repo.join("src/main.rs"), b"fn main() { }\n").unwrap();
        assert!(s.plan().is_none());
        assert!(!plan.shelf().join(HEAD_MARK_LEAF).exists());
        std::fs::write(s.repo.join("src/main.rs"), MAIN_RS).unwrap();
        std::fs::write(s.repo.join("notes.txt"), b"untracked").unwrap();
        assert!(s.plan().is_none());
        std::fs::remove_file(s.repo.join("notes.txt")).unwrap();
        assert!(s.plan().is_some());

        // A new commit gives a new key.
        std::fs::write(s.repo.join("README"), b"x").unwrap();
        git(&s.repo, &["add", "-A"]);
        git(&s.repo, &["commit", "-q", "-m", "two"]);
        let next = s.plan().expect("plans");
        assert!(!next.holds_record());
        assert_ne!(next.portable, plan.portable);
    }

    #[test]
    fn cast_records_under_the_bound_key_when_an_artifact_holds_the_root() {
        let s = scene("cast-bound");
        let plan = s.plan().expect("plans");
        let mut body = vec![0u8; STREAM_CHUNK_BYTES - 3];
        body.extend_from_slice(s.repo.to_str().unwrap().as_bytes());
        body.extend_from_slice(b"/src/main.rs");
        let listing = s.fake_build(plan.shelf(), &body);
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        assert!(s.depot.load_cast(&plan.bound).is_some());
        assert!(s.depot.load_cast(&plan.portable).is_none());
        clear_mark(&plan);
        assert!(s.plan().expect("plans").holds_record(), "lookup falls back to the bound key");
    }

    #[test]
    fn cast_not_applicable_cases() {
        let s = scene("cast-na");
        let base = s.request(&s.env);
        let check = |req: &CastRequest<'_>| s.depot.plan_cast(req).is_none();
        assert!(check(&CastRequest { subcommand: "run", ..s.request(&s.env) }));
        // `check` / `c` are now supported for universal direct no-op sealing.
        let check_plan = s
            .depot
            .plan_cast(&CastRequest { subcommand: "check", ..s.request(&s.env) })
            .expect("check is cast/seal eligible");
        assert!(check_plan.is_check());
        assert!(check(&CastRequest { uncached: true, ..s.request(&s.env) }));
        assert!(check(&CastRequest { timings_active: true, ..s.request(&s.env) }));
        let two = ["a".to_string(), "b".to_string()];
        assert!(check(&CastRequest { targets: &two, ..s.request(&s.env) }));
        for word in ["--message-format=json", "-v", "-Zunstable", "--manifest-path", "--timings"] {
            let words = vec![OsString::from("build"), OsString::from(word)];
            assert!(check(&CastRequest { cargo_words: &words, ..s.request(&s.env) }), "{word}");
        }
        // `--target-dir` is accepted and resolved cleanly into `yard`.
        let td_words = vec![OsString::from("build"), OsString::from("--target-dir=custom-yard")];
        let td_plan = s
            .depot
            .plan_cast(&CastRequest { cargo_words: &td_words, ..s.request(&s.env) })
            .expect("--target-dir plans cleanly");
        assert_eq!(td_plan.yard(), s.repo.join("custom-yard"));
        let moved = fixture::FakeFacts { top: s.repo.clone(), moves: true };
        assert!(check(&CastRequest { facts: &moved, ..s.request(&s.env) }));
        let mut off = s.env.clone();
        off.push((OsString::from("WHIZZLER_REPLAY"), OsString::from("0")));
        assert!(check(&s.request(&off)));
        let mut timings = s.env.clone();
        timings.push((OsString::from("WHIZZLER_TIMINGS_LOG"), OsString::from("/tmp/t.tsv")));
        assert!(check(&s.request(&timings)));
        let mut redirected = s.env.clone();
        redirected.push((OsString::from("GIT_DIR"), OsString::from("/elsewhere")));
        assert!(check(&s.request(&redirected)));
        std::fs::remove_file(s.repo.join("Cargo.lock")).unwrap();
        assert!(check(&base));
        std::fs::write(s.repo.join("Cargo.lock"), b"version = 4\n").unwrap();
        let foreign = Depot::at(s.scratch.join("repo/src"));
        assert!(foreign.plan_cast(&base).is_none(), "a foreign root never plans");
        let with_target = ["x86_64-unknown-linux-gnu".to_string()];
        let plan = s.depot.plan_cast(&CastRequest { targets: &with_target, profile: "bench", ..s.request(&s.env) }).unwrap();
        assert_eq!(plan.shelf(), s.repo.join("target/x86_64-unknown-linux-gnu/release"));
        let mut moved_env = s.env.clone();
        moved_env.push((OsString::from("CARGO_TARGET_DIR"), OsString::from("out/t")));
        let plan = s.depot.plan_cast(&s.request(&moved_env)).unwrap();
        assert_eq!(plan.yard(), s.repo.join("out/t"));
    }

    #[test]
    fn cast_listing_skips_custom_build_targets() {
        let dir = crate::testkit::scratch_dir("cast-list-custom-build");
        let shelf = dir.join("debug");
        let build_script_out = "build/app/1111aaaa/out/build_script_build";
        let build_script_deps = "deps/build_script_build-1111aaaa";
        let out_test = "build/app/2222bbbb/out/app-2222bbbb";
        let out_bin = "build/app/3333cccc/out/cli-3333cccc";
        let out_lib = "build/app/4444dddd/out/libapp-4444dddd.rlib";
        let deps_lib = "deps/libdep-5555eeee.rlib";
        let deps_test = "deps/unit-6666ffff";

        crate::testkit::sow_files(
            &shelf,
            &[
                (build_script_out, b"#!/bin/sh\nexec /abs/worktree/build_script_build.wz-inner\n"),
                (build_script_deps, b"#!/bin/sh\nexec /abs/worktree/build_script_build.wz-inner\n"),
                (out_test, b"\x7fELF test harness"),
                (out_bin, b"\x7fELF bin"),
                (out_lib, b"!<arch>\nlib"),
                (deps_lib, b"!<arch>\ndep"),
                (deps_test, b"\x7fELF deps test harness"),
            ],
        );

        let p = |rel: &str| shelf.join(rel).display().to_string();
        let msg = |kinds: &[&str], files: &[&str], exec: Option<&str>| {
            let filenames: Vec<String> = files.iter().map(|f| p(f)).collect();
            let executable = exec.map(p);
            serde_json::json!({
                "reason": "compiler-artifact",
                "target": { "kind": kinds },
                "filenames": filenames,
                "executable": executable,
            })
            .to_string()
        };

        let listing = [
            msg(&["custom-build"], &[build_script_out], Some(build_script_out)),
            msg(&["custom-build"], &[build_script_deps], Some(build_script_deps)),
            msg(&["test"], &[out_test], Some(out_test)),
            msg(&["bin"], &[out_bin], Some(out_bin)),
            msg(&["lib"], &[out_lib], None),
            msg(&["lib"], &[deps_lib], None),
            msg(&["test"], &[deps_test], Some(deps_test)),
        ]
        .join("\n");

        let listed = list_artifacts_for(listing.as_bytes(), &shelf, true).expect("keeps non-custom-build artifacts");
        let summary: Vec<(&str, bool)> = listed.iter().map(|a| (a.rel.as_str(), a.executable)).collect();
        assert_eq!(
            summary,
            [
                (out_test, true),
                (out_bin, true),
                (out_lib, false),
                (deps_lib, false),
                (deps_test, true),
            ]
        );

        // A listing with only `custom-build` targets produces no castable artifacts.
        let only_custom = msg(&["custom-build"], &[build_script_out], Some(build_script_out));
        assert!(list_artifacts_for(only_custom.as_bytes(), &shelf, true).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn needle_scan_matches_across_chunks() {
        let needles = vec![b"/work/tree".to_vec()];
        let mut scan = NeedleScan::new(&needles);
        scan.feed(b"xxxx/wor");
        assert!(!scan.found);
        scan.feed(b"k/tr");
        scan.feed(b"ee/yy");
        assert!(scan.found);
        let mut miss = NeedleScan::new(&needles);
        miss.feed(b"/work/");
        miss.feed(b"tre");
        assert!(!miss.found);
    }

    #[test]
    fn cast_restores_across_volatile_git_index_and_reflog_changes() {
        let s = scene("cast-git-volatile");
        let plan = s.plan().expect("clean tree plans");
        let index = s.repo.join(".git/index");
        let reflog = s.repo.join(".git/logs/HEAD");
        std::fs::create_dir_all(reflog.parent().unwrap()).unwrap();
        let initial_index = std::fs::read(&index).unwrap();
        std::fs::write(&reflog, b"0000 1111 commit: init\n").unwrap();

        let listing = s.fake_build(plan.shelf(), b"\x7fELF bat-like");
        let dep_info = format!(
            "{}: {} {} {} {}\n",
            plan.shelf().join("app").display(),
            s.repo.join("src/main.rs").display(),
            index.display(),
            reflog.display(),
            s.outside.display(),
        );
        std::fs::write(plan.shelf().join("app.d"), dep_info).unwrap();
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        assert_eq!(found.record.seen.len(), 1, "only the non-git external input is recorded");
        assert_eq!(found.record.seen[0].path, s.outside.to_str().unwrap());

        // Simulate `git describe --dirty` refreshing `.git/index` stat metadata and a branch round-trip appending reflog.
        let main_rs = s.repo.join("src/main.rs");
        let mtime = std::fs::metadata(&main_rs).unwrap().modified().unwrap();
        std::fs::File::options().write(true).open(&main_rs).unwrap().set_modified(mtime + std::time::Duration::from_secs(2)).unwrap();
        git(&s.repo, &["update-index", "--refresh"]);
        let refreshed_index = std::fs::read(&index).unwrap();
        assert_ne!(refreshed_index, initial_index, "git update-index --refresh rewrote .git/index");
        std::fs::write(&reflog, b"0000 1111 commit: init\n1111 1111 checkout: roundtrip\n").unwrap();
        clear_mark(&plan);
        let replay = s.plan().expect("plans");
        assert!(replay.holds_record());
        std::fs::remove_file(plan.shelf().join("app")).unwrap();
        assert!(matches!(s.depot.try_cast(&replay, Instant::now(), true), CastTry::Restored { artifacts: 1, .. }));
    }

    #[test]
    fn cast_test_subcommand_gate_accepts_only_clean_no_run() {
        let s = scene("cast-test-gate");
        let words = |list: &[&str]| list.iter().map(OsString::from).collect::<Vec<_>>();
        let try_plan = |sub: &str, w: &[&str]| {
            let cargo_words = words(w);
            s.depot.plan_cast(&CastRequest {
                subcommand: sub,
                profile: "test",
                cargo_words: &cargo_words,
                ..s.request(&s.env)
            })
        };

        // Accepted: `test --no-run` and alias `t --no-run` (with normal test filters).
        let plan = try_plan("test", &["test", "--no-run"]).expect("test --no-run plans");
        assert!(plan.test_mode);
        assert_eq!(plan.shelf(), s.repo.join("target/debug"));
        let alias_plan = try_plan("t", &["t", "--no-run", "--workspace"]).expect("t --no-run plans");
        assert!(alias_plan.test_mode);

        // Rejected fail-closed: missing `--no-run`, `--doc`, or `--` test-runner args.
        assert!(try_plan("test", &["test"]).is_none(), "test without --no-run must be rejected");
        assert!(try_plan("t", &["t"]).is_none(), "t without --no-run must be rejected");
        assert!(try_plan("test", &["test", "--no-run", "--doc"]).is_none(), "test --no-run --doc must be rejected");
        assert!(try_plan("t", &["t", "--no-run", "--doc"]).is_none(), "t --no-run --doc must be rejected");
        assert!(
            try_plan("test", &["test", "--no-run", "--", "--nocapture"]).is_none(),
            "test --no-run -- --nocapture must be rejected"
        );
        assert!(
            try_plan("test", &["test", "--", "--no-run"]).is_none(),
            "--no-run after -- must be rejected"
        );
    }

    #[test]
    fn cast_test_no_run_records_and_restores_deps_and_build_out_harnesses_portably() {
        let s = scene("cast-test-e2e");
        let test_words = vec![OsString::from("test"), OsString::from("--no-run")];
        let plan = s
            .depot
            .plan_cast(&CastRequest {
                cargo_words: &test_words,
                subcommand: "test",
                profile: "test",
                ..s.request(&s.env)
            })
            .expect("test --no-run plans");
        assert!(plan.test_mode);

        let shelf = plan.shelf();
        let deps_harness = "deps/app-1111aaaa";
        let deps_rlib = "deps/libapp-2222bbbb.rlib";
        let out_harness = "build/app/48584d8f8555a092/out/app-48584d8f8555a092";
        let out_integ = "build/app/ae9df1e2365a62d2/out/integ-ae9df1e2365a62d2";
        let out_rlib = "build/app/45e298ea1afd29f7/out/libapp-45e298ea1afd29f7.rlib";

        let dep_info_for = |out_rel: &str| {
            format!(
                "{}: {}\n\n{}:\n",
                shelf.join(out_rel).display(),
                s.repo.join("src/main.rs").display(),
                s.repo.join("src/main.rs").display(),
            )
        };
        crate::testkit::sow_files(
            shelf,
            &[
                (deps_harness, b"\x7fELF deps harness"),
                ("deps/app-1111aaaa.d", dep_info_for(deps_harness).as_bytes()),
                (deps_rlib, b"!<arch>\ndeps rlib"),
                ("deps/app-2222bbbb.d", dep_info_for(deps_rlib).as_bytes()),
                (out_harness, b"\x7fELF build-out unit harness"),
                ("build/app/48584d8f8555a092/out/app-48584d8f8555a092.d", dep_info_for(out_harness).as_bytes()),
                (out_integ, b"\x7fELF build-out integ harness"),
                ("build/app/ae9df1e2365a62d2/out/integ-ae9df1e2365a62d2.d", dep_info_for(out_integ).as_bytes()),
                (out_rlib, b"!<arch>\nbuild-out rlib"),
                ("build/app/45e298ea1afd29f7/out/app-45e298ea1afd29f7.d", dep_info_for(out_rlib).as_bytes()),
            ],
        );
        for exe in [deps_harness, out_harness, out_integ] {
            crate::fsguard::chmod_path(&shelf.join(exe), 0o755).unwrap();
        }
        // Create a .dSYM directory beside the harness to ensure directories are skipped.
        std::fs::create_dir_all(shelf.join("build/app/48584d8f8555a092/out/app-48584d8f8555a092.dSYM")).unwrap();

        let p = |rel: &str| shelf.join(rel).display().to_string();
        let listing = [
            serde_json::json!({
                "reason": "compiler-artifact",
                "filenames": [p(deps_harness), p("deps/app-1111aaaa.d")],
                "executable": p(deps_harness),
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "filenames": [p(deps_rlib)],
                "executable": null,
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "filenames": [p(out_harness), p("build/app/48584d8f8555a092/out/app-48584d8f8555a092.dSYM")],
                "executable": p(out_harness),
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "filenames": [p(out_integ)],
                "executable": p(out_integ),
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "filenames": [p(out_rlib)],
                "executable": null,
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        // `build` mode still ignores `deps/` and `build/*/*/out/` (returns empty error).
        assert!(list_artifacts(listing.as_bytes(), shelf).is_err());

        // `test` mode records all 5 artifacts under the portable key (no workspace path leak!).
        match s.depot.record_cast(&plan, listing.as_bytes()) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 5),
            CastRecording::NotRecorded(why) => panic!("test --no-run not recorded: {why}"),
        }
        let found = s.depot.load_cast(&plan.portable).expect("stored under portable key");
        assert!(s.depot.load_cast(&plan.bound).is_none(), "must not fall back to bound key");
        let recorded_rels: Vec<&str> = found.record.artifacts.iter().map(|a| a.rel.as_str()).collect();
        assert_eq!(recorded_rels, [out_rlib, out_harness, out_integ, deps_harness, deps_rlib]);

        // Restore into a completely fresh worktree checkout (different path, fresh target dir)
        // to prove portable keying works across worktrees without leaking the seed path.
        let fresh_repo = s.scratch.join("worktree-fresh");
        let fresh_str = fresh_repo.to_str().unwrap();
        let fresh_arg = fresh_str.strip_prefix(r"\\?\").unwrap_or(fresh_str);
        git(&s.repo, &["worktree", "add", "--detach", fresh_arg, "HEAD"]);
        let fresh_facts = fixture::FakeFacts { top: fresh_repo.clone(), moves: false };
        let replay = s
            .depot
            .plan_cast(&CastRequest {
                cargo_words: &test_words,
                subcommand: "test",
                profile: "test",
                cwd: &fresh_repo,
                facts: &fresh_facts,
                ..s.request(&s.env)
            })
            .expect("fresh worktree plans");
        assert_eq!(replay.portable, plan.portable, "fresh worktree computes the same portable key");
        assert_ne!(replay.bound, plan.bound, "fresh worktree has a distinct bound key");
        assert!(replay.holds_record(), "fresh worktree hits portable cast record");
        assert_eq!(replay.shelf(), fresh_repo.join("target/debug"));
        match s.depot.try_cast(&replay, Instant::now(), true) {
            CastTry::Restored { artifacts, .. } => assert_eq!(artifacts, 5),
            _ => panic!("fresh worktree not restored"),
        }
        let fresh_shelf = replay.shelf();
        assert_eq!(std::fs::read(fresh_shelf.join(deps_harness)).unwrap(), b"\x7fELF deps harness");
        assert_eq!(std::fs::read(fresh_shelf.join(deps_rlib)).unwrap(), b"!<arch>\ndeps rlib");
        assert_eq!(std::fs::read(fresh_shelf.join(out_harness)).unwrap(), b"\x7fELF build-out unit harness");
        assert_eq!(std::fs::read(fresh_shelf.join(out_integ)).unwrap(), b"\x7fELF build-out integ harness");
        assert_eq!(std::fs::read(fresh_shelf.join(out_rlib)).unwrap(), b"!<arch>\nbuild-out rlib");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for exe in [deps_harness, out_harness, out_integ] {
                let mode = std::fs::metadata(fresh_shelf.join(exe)).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o755, "{exe} must be executable");
            }
            for lib in [deps_rlib, out_rlib] {
                let mode = std::fs::metadata(fresh_shelf.join(lib)).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o644, "{lib} must be non-executable");
            }

            // Symlinked `build` or `deps` directory in a fresh target is refused without writing through it.
            let poison_yard = s.scratch.join("poison-target");
            let poison_shelf = poison_yard.join("debug");
            let escape_dir = s.scratch.join("escape-dir");
            std::fs::create_dir_all(&poison_shelf).unwrap();
            std::fs::create_dir_all(&escape_dir).unwrap();
            std::os::unix::fs::symlink(&escape_dir, poison_shelf.join("build")).unwrap();
            std::fs::remove_dir_all(fresh_repo.join("target")).unwrap();
            let mut poison_env = s.env.clone();
            poison_env.push((OsString::from("CARGO_TARGET_DIR"), poison_yard.into_os_string()));
            let poison_plan = s
                .depot
                .plan_cast(&CastRequest {
                    cargo_words: &test_words,
                    subcommand: "test",
                    profile: "test",
                    cwd: &fresh_repo,
                    facts: &fresh_facts,
                    ..s.request(&poison_env)
                })
                .expect("plans");
            assert!(matches!(s.depot.try_cast(&poison_plan, Instant::now(), true), CastTry::NotRestored));
            assert!(std::fs::read_dir(&escape_dir).unwrap().next().is_none(), "must never write through symlinked build/");
        }
    }

    #[test]
    fn cast_record_refuses_dirty_tree_when_cleanliness_was_deferred() {
        let s = scene("cast-dirty-deferred");
        // Dirty the tracked file before planning on an empty depot (`found.is_none()`):
        // `plan_cast` defers `git status` to avoid pre-build subprocesses on cold builds.
        std::fs::write(s.repo.join("src/main.rs"), b"fn main() { println!(\"dirty\"); }\n").unwrap();
        let plan = s.plan().expect("cold depot defers cleanliness check");
        assert!(!plan.holds_record());
        let listing = s.fake_build(plan.shelf(), b"dirty-app");
        assert!(
            matches!(s.depot.record_cast(&plan, &listing), CastRecording::NotRecorded(_)),
            "synchronous record_cast must refuse to publish a dirty working tree"
        );
        assert!(s.depot.load_cast(&plan.portable).is_none());
        assert!(s.depot.load_cast(&plan.bound).is_none());
        assert!(!plan.shelf().join(HEAD_MARK_LEAF).exists());
    }

    #[test]
    fn cast_stat_cache_hits_on_repeat_restore_and_invalidates_on_same_size_edit() {
        let s = scene("cast-stat-cache");
        let plan = s.plan().expect("clean tree plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        #[cfg(windows)]
        {
            let past = SystemTime::now() - Duration::from_secs(10);
            let _ = crate::fsguard::set_mtime_unfollowed(&s.outside, past);
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        clear_mark(&plan);
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let stat_path = s.depot.cast_stat_sidecar_path(&found.key);
        assert!(stat_path.is_file(), "stat cache must be pre-populated at {}", stat_path.display());
        assert!(stat_path.starts_with(s.depot.base().join(AREA_WZ)), "stat cache must stay outside AREA_CASTS");

        // 1st restore after recording already hits the pre-populated stat cache.
        let (_, _, _, first_tally) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("first restore");
        assert_eq!(first_tally, StatCheckTally { stat_hits: 1, hashed: 0 });

        // Removing the stat cache verifies restore-time warming still works cleanly.
        std::fs::remove_file(&stat_path).unwrap();
        let (_, _, _, cold_tally) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("cold restore");
        assert_eq!(cold_tally, StatCheckTally { stat_hits: 0, hashed: 1 });
        assert!(stat_path.is_file(), "stat cache must be persisted at {}", stat_path.display());

        // Repeat restore hits the stat cache and skips SHA-256 hashing.
        let (_, _, _, second_tally) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("second restore");
        assert_eq!(second_tally, StatCheckTally { stat_hits: 1, hashed: 0 });

        // CRITICAL SOUNDNESS: modifying a `seen` file with the exact same byte length invalidates
        // the stat cache, forces full SHA-256, and refuses replay.
        assert_eq!(std::fs::read(&s.outside).unwrap().len(), 2);
        std::fs::write(&s.outside, b"v2").unwrap();
        let err = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).unwrap_err();
        assert!(err.contains(s.outside.to_str().unwrap()), "unexpected error: {err}");
    }

    #[test]
    fn cast_record_prepopulates_stat_cache_for_seen_and_external_files() {
        let s = scene("cast-stat-prepopulate");
        let ext_file = s.scratch.join("outside/build_feed.bin");
        std::fs::write(&ext_file, b"e1").unwrap();
        let plan = s.plan().expect("clean tree plans");
        let mut listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        let out_dir = plan.shelf().join("build/app-1/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let script_output = format!(
            "cargo:rerun-if-env-changed=OTHER_VAR\ncargo:rerun-if-changed={}\n",
            ext_file.display()
        );
        std::fs::write(out_dir.parent().unwrap().join("output"), script_output).unwrap();
        let pkg_artifact = serde_json::json!({
            "reason": "compiler-artifact",
            "package_id": "app 0.1.0",
            "manifest_path": s.repo.join("Cargo.toml"),
        });
        let script_exec = serde_json::json!({
            "reason": "build-script-executed",
            "package_id": "app 0.1.0",
            "out_dir": out_dir,
        });
        listing.extend_from_slice(format!("{pkg_artifact}\n{script_exec}\n").as_bytes());
        #[cfg(windows)]
        {
            let past = SystemTime::now() - Duration::from_secs(10);
            let _ = crate::fsguard::set_mtime_unfollowed(&s.outside, past);
            let _ = crate::fsguard::set_mtime_unfollowed(&ext_file, past);
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));

        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        assert!(s.depot.cast_stat_sidecar_path(&plan.portable).is_file());
        clear_mark(&plan);
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        assert_eq!(found.record.seen.len(), 1);
        assert_eq!(found.record.external.len(), 1);

        // Very first replay hits both `seen` and `external` in CastStatCache with zero hashes.
        let (_, _, _, first) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("first replay");
        assert_eq!(first, StatCheckTally { stat_hits: 2, hashed: 0 });

        // Replacing `s.outside` with a different inode carrying edited bytes invalidates the cache.
        let replacement = s.scratch.join("outside/input.new");
        std::fs::write(&replacement, b"v9").unwrap();
        std::fs::rename(&replacement, &s.outside).unwrap();
        let err = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).unwrap_err();
        assert!(err.contains(s.outside.to_str().unwrap()), "unexpected error: {err}");

        // Restore `s.outside` to valid bytes and verify same-size edit to `ext_file` is also caught.
        std::fs::write(&s.outside, b"v1").unwrap();
        std::fs::write(&ext_file, b"e2").unwrap();
        let err = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).unwrap_err();
        assert!(err.contains("build_feed.bin"), "unexpected error: {err}");
    }

    #[test]
    fn cast_stat_cache_is_bypassed_when_verify_reads_is_enabled() {
        let s = scene("cast-stat-verify");
        let plan = s.plan().expect("clean tree plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        #[cfg(windows)]
        {
            let past = SystemTime::now() - Duration::from_secs(10);
            let _ = crate::fsguard::set_mtime_unfollowed(&s.outside, past);
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        clear_mark(&plan);
        let found = s.depot.load_cast(&plan.portable).expect("stored");

        // Recording already warmed the stat cache.
        let (_, _, _, warm) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("warm restore");
        assert_eq!(warm, StatCheckTally { stat_hits: 1, hashed: 0 });

        // Enabling `verify_reads` (backing WHIZZLER_STORE_VERIFY=1) bypasses the stat cache and re-hashes.
        let verifying = s.depot.clone().with_options(crate::layout::DepotOptions {
            verify_reads: Some(true),
            ..crate::layout::DepotOptions::default()
        });
        let (_, _, _, verified) = verifying.restore_cast_with_tally(&plan, &found.key, &found.record).expect("verified restore");
        assert_eq!(verified, StatCheckTally { stat_hits: 0, hashed: 1 });

        // Normal reads still hit the warm stat cache.
        let (_, _, _, hit) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("cached restore");
        assert_eq!(hit, StatCheckTally { stat_hits: 1, hashed: 0 });
    }

    #[test]
    fn cast_stat_cache_covers_external_files_and_rejects_same_size_edit() {
        let s = scene("cast-stat-external");
        let ext_file = s.scratch.join("outside/ext with space%.bin");
        std::fs::write(&ext_file, b"aa").unwrap();
        let plan = s.plan().expect("clean tree plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        #[cfg(windows)]
        {
            let past = SystemTime::now() - Duration::from_secs(10);
            let _ = crate::fsguard::set_mtime_unfollowed(&s.outside, past);
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let mut record = s.depot.load_cast(&plan.portable).expect("stored").record;
        record.external.push(SeenInput {
            path: ext_file.to_str().unwrap().to_string(),
            print: SeenPrint::File(crate::hexkey::hash_of_bytes(b"aa")),
        });

        // `s.outside` was pre-seeded during recording; manually appended `ext_file` is warmed here.
        let (_, _, _, first) = s.depot.restore_cast_with_tally(&plan, &plan.portable, &record).expect("first restore");
        assert_eq!(first, StatCheckTally { stat_hits: 1, hashed: 1 });
        let (_, _, _, second) = s.depot.restore_cast_with_tally(&plan, &plan.portable, &record).expect("second restore");
        assert_eq!(second, StatCheckTally { stat_hits: 2, hashed: 0 });

        std::fs::write(&ext_file, b"bb").unwrap();
        let err = s.depot.restore_cast_with_tally(&plan, &plan.portable, &record).unwrap_err();
        assert!(err.contains("ext with space%.bin"), "unexpected error: {err}");
    }

    #[test]
    fn cast_stat_cache_falls_back_from_legacy_text_and_roundtrips_binary() {
        let s = scene("cast-stat-legacy-bin");
        let plan = s.plan().expect("clean tree plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF app body");
        #[cfg(windows)]
        {
            let past = SystemTime::now() - Duration::from_secs(10);
            let _ = crate::fsguard::set_mtime_unfollowed(&s.outside, past);
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        clear_mark(&plan);
        let found = s.depot.load_cast(&plan.portable).expect("stored");

        // Remove the new per-cast sidecar and seed a legacy text `cast-seen-stat.v1`.
        let sidecar_path = s.depot.cast_stat_sidecar_path(&found.key);
        let _ = std::fs::remove_file(&sidecar_path);
        let SeenPrint::File(expected_key) = &found.record.seen[0].print else {
            panic!("expected file print");
        };
        let stamp = regular_inode_stamp(&s.outside, SystemTime::now()).expect("outside stamp").0;
        let legacy_text = format!(
            "{CAST_STAT_CACHE_HEADER}\n{} {} {} {} {} {} {}\n",
            self::codec::escape_field(s.outside.to_string_lossy().as_bytes()),
            expected_key.as_str(),
            stamp.dev,
            stamp.ino,
            stamp.len,
            stamp.mtime_ns,
            stamp.ctime_ns
        );
        let legacy_path = s.depot.cast_stat_cache_path();
        std::fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        std::fs::write(&legacy_path, legacy_text.as_bytes()).unwrap();

        // Replay hits the legacy text cache and promotes it into the binary per-cast sidecar.
        let (_, _, _, promoted) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("legacy hit");
        assert_eq!(promoted, StatCheckTally { stat_hits: 1, hashed: 0 });
        assert!(sidecar_path.is_file(), "sidecar must be materialized after legacy promotion");
        let sidecar_bytes = std::fs::read(&sidecar_path).unwrap();
        assert!(sidecar_bytes.starts_with(CAST_STAT_CACHE_MAGIC), "sidecar must use binary format");
        assert_eq!(CastStatCache::decode(&sidecar_bytes).entries.len(), 1);

        // Removing the legacy global file keeps the promoted binary sidecar working.
        std::fs::remove_file(&legacy_path).unwrap();
        let (_, _, _, warm) = s.depot.restore_cast_with_tally(&plan, &found.key, &found.record).expect("binary hit");
        assert_eq!(warm, StatCheckTally { stat_hits: 1, hashed: 0 });
    }

    #[test]
    fn cast_check_artifacts_caches_shards_and_refuses_symlinks() {
        let s = scene("cast-shard-cache");
        let b1 = b"artifact-one";
        let b2 = b"artifact-two";
        let b3 = b"artifact-three";
        let k1 = HexKey::parse(&format!("aaa{}", "1".repeat(61))).unwrap();
        let k2 = HexKey::parse(&format!("aaa{}", "2".repeat(61))).unwrap();
        let k3 = HexKey::parse(&format!("bbb{}", "3".repeat(61))).unwrap();
        let base = s.depot.base();
        for (k, body) in [(k1, b1.as_slice()), (k2, b2.as_slice()), (k3, b3.as_slice())] {
            let dir = base.join(AREA_BARE).join(k.shard());
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(k.as_str()), body).unwrap();
        }
        let artifacts = vec![
            CastArtifact { rel: "a1".into(), key: k1, size: b1.len() as u64, executable: false },
            CastArtifact { rel: "a2".into(), key: k2, size: b2.len() as u64, executable: false },
            CastArtifact { rel: "a3".into(), key: k3, size: b3.len() as u64, executable: false },
        ];
        // Three artifacts across two unique shards (`aaa`, `bbb`) probe each shard once.
        let (root, probed) = s.depot.check_cast_artifacts(&artifacts, false).expect("valid artifacts");
        assert_eq!(root, base.join(AREA_BARE));
        assert_eq!(probed, 2);

        // Wrong size fails closed.
        let mut wrong_size = artifacts.clone();
        wrong_size[1].size += 1;
        assert!(s.depot.check_cast_artifacts(&wrong_size, false).is_err());

        // Symlinked shard directory fails closed even when target holds valid files.
        #[cfg(unix)]
        {
            let real_bbb = s.scratch.join("real-bbb");
            let orig_bbb = base.join(AREA_BARE).join("bbb");
            std::fs::rename(&orig_bbb, &real_bbb).unwrap();
            std::os::unix::fs::symlink(&real_bbb, &orig_bbb).unwrap();
            let err = s.depot.check_cast_artifacts(&artifacts, false).unwrap_err();
            assert!(err.contains(k3.as_str()), "unexpected error: {err}");
            std::fs::remove_file(&orig_bbb).unwrap();
            std::fs::rename(&real_bbb, &orig_bbb).unwrap();
        }
    }

    #[test]
    fn cast_check_artifacts_parallel_passes_and_fails_closed() {
        let s = scene("cast-check-artifacts-parallel");
        let base = s.depot.base();
        let count = 64usize;
        assert!(count >= ARTIFACT_CHECK_PARALLEL_FROM_COUNT);
        let mut artifacts = Vec::with_capacity(count);
        let mut expected_shards = HashSet::new();
        for i in 0..count {
            let body = format!("parallel-artifact-{i:03}");
            let key = crate::hexkey::hash_of_bytes(body.as_bytes());
            expected_shards.insert(key.shard().to_string());
            let dir = base.join(AREA_BARE).join(key.shard());
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(key.as_str()), body.as_bytes()).unwrap();
            artifacts.push(CastArtifact {
                rel: format!("deps/art-{i:03}"),
                key,
                size: body.len() as u64,
                executable: i % 2 == 0,
            });
        }
        // All valid artifacts pass for both fast metadata check and full verify mode.
        let (root, probed) = s.depot.check_cast_artifacts(&artifacts, false).expect("parallel valid");
        assert_eq!(root, base.join(AREA_BARE));
        assert_eq!(probed, expected_shards.len());
        let (_, verified_probed) = s.depot.check_cast_artifacts(&artifacts, true).expect("parallel verified");
        assert_eq!(verified_probed, expected_shards.len());

        // Single size mismatch fails closed and names the offending artifact.
        let mut wrong_size = artifacts.clone();
        wrong_size[19].size += 1;
        let err = s.depot.check_cast_artifacts(&wrong_size, false).unwrap_err();
        assert!(err.contains(wrong_size[19].key.as_str()), "unexpected error: {err}");

        // Single missing object fails closed and names the missing artifact.
        let missing_key = artifacts[47].key;
        let missing_path = base.join(AREA_BARE).join(missing_key.shard()).join(missing_key.as_str());
        let saved_body = std::fs::read(&missing_path).unwrap();
        std::fs::remove_file(&missing_path).unwrap();
        let err = s.depot.check_cast_artifacts(&artifacts, false).unwrap_err();
        assert!(err.contains(missing_key.as_str()), "unexpected error: {err}");

        // Multiple bad artifacts deterministically report the lowest-index failure.
        let mut both_bad = artifacts.clone();
        both_bad[5].size += 1;
        let err = s.depot.check_cast_artifacts(&both_bad, false).unwrap_err();
        assert!(err.contains(both_bad[5].key.as_str()), "unexpected error: {err}");
        std::fs::write(&missing_path, saved_body).unwrap();

        // Symlinked shard directory in the parallel path fails closed.
        #[cfg(unix)]
        {
            let target_shard = artifacts[50].key.shard().to_string();
            let orig_shard = base.join(AREA_BARE).join(&target_shard);
            let real_shard = s.scratch.join("real-parallel-shard");
            std::fs::rename(&orig_shard, &real_shard).unwrap();
            std::os::unix::fs::symlink(&real_shard, &orig_shard).unwrap();
            let first_in_shard = artifacts
                .iter()
                .find(|a| a.key.shard() == target_shard)
                .expect("artifact in target shard");
            let err = s.depot.check_cast_artifacts(&artifacts, false).unwrap_err();
            assert!(err.contains(first_in_shard.key.as_str()), "unexpected error: {err}");
            std::fs::remove_file(&orig_shard).unwrap();
            std::fs::rename(&real_shard, &orig_shard).unwrap();
        }
    }

    #[test]
    fn cast_restore_env_map_handles_duplicates_and_non_utf8() {
        let s = scene("cast-env-map");
        let mut plan = s.plan().expect("clean tree plans");
        let empty_record = CastRecord {
            tree: "0".repeat(40),
            artifacts: Vec::new(),
            seen: Vec::new(),
            env: vec![
                ("DUP_VAR".into(), Some("new".into())),
                ("MISSING_VAR".into(), None),
            ],
            external: Vec::new(),
        };
        plan.cargo_env.push((OsString::from("DUP_VAR"), OsString::from("old")));
        plan.cargo_env.push((OsString::from("DUP_VAR"), OsString::from("new")));
        assert!(s.depot.restore_cast_with_tally(&plan, &plan.portable, &empty_record).is_ok());

        let stale_record = CastRecord {
            env: vec![("DUP_VAR".into(), Some("old".into()))],
            ..empty_record.clone()
        };
        assert!(s.depot.restore_cast_with_tally(&plan, &plan.portable, &stale_record).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            plan.cargo_env.push((OsString::from("MISSING_VAR"), OsString::from_vec(vec![0xff, 0xfe])));
            assert!(
                s.depot.restore_cast_with_tally(&plan, &plan.portable, &empty_record).is_err(),
                "present non-UTF-8 value must not match recorded None"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_whole_shelf_snapshot_restores_equivalently_rejects_symlinks_and_refreshes_mtimes() {
        let _env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        let s = scene("cast-snapshot-macos");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF snapshot body");
        // Seed a minimal Cargo 1.102+ per-unit fingerprint and stray file in shelf.
        crate::testkit::sow_files(
            shelf,
            &[
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
                ("stray-never-snapshotted.tmp", b"stray"),
                (".cargo-lock", b"lock"),
            ],
        );
        // Age inputs so snapshot_stamp_ns is strictly newer than max_input_mtime.
        let past = SystemTime::now() - std::time::Duration::from_secs(30);
        crate::fsguard::set_mtime_unfollowed(&s.repo.join("src/main.rs"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.repo.join("Cargo.toml"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.repo.join("Cargo.lock"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.outside, past).unwrap();
        git(&s.repo, &["update-index", "--refresh"]);

        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let (snap_key, snap_safe, _) = s.depot.snapshot_key_for_plan(&found.key, &found.record_digest, &plan).expect("snap key");
        assert!(snap_safe);
        let (snap_dir, meta_path) = s.depot.snapshot_paths(&snap_key);
        assert!(snap_dir.is_dir(), "snapshot dir must exist");
        assert!(meta_path.is_file(), "snapshot meta must exist");
        assert!(!snap_dir.join(HEAD_MARK_LEAF).exists(), "snapshot must never hold .wz-cast-head");
        assert!(!snap_dir.join("stray-never-snapshotted.tmp").exists(), "stray files must never leak into snapshot");
        assert!(!snap_dir.join(".cargo-lock").exists(), ".cargo-lock must never leak into snapshot");

        let meta = SnapshotMeta::decode(&std::fs::read(&meta_path).unwrap()).expect("valid meta");
        assert_eq!(meta.cast_key, found.key);
        assert_eq!(meta.record_digest, found.record_digest);
        assert!(!meta.has_delta_dir);
        assert_eq!(
            cast_snapshot_meta_owner(&std::fs::read(&meta_path).unwrap()),
            Some((found.key, found.record_digest))
        );

        let snap_invoked = snap_dir.join("build/app/1111aaaa/fingerprint/invoked.timestamp");
        let snap_invoked_mtime = std::fs::metadata(&snap_invoked).unwrap().modified().unwrap();

        // Remove shelf completely so warm replay hits whole-shelf clonefile(2).
        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        assert!(replay.holds_record());
        match s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()) {
            SnapshotOutcome::Restored { artifacts, mtimes_refreshed } => {
                assert_eq!(artifacts, 1);
                assert!(!mtimes_refreshed, "max_input_mtime < snapshot_stamp_ns must skip utimensat fanout");
            }
            SnapshotOutcome::Refused(why) => panic!("refused: {why}"),
            SnapshotOutcome::Missing => panic!("snapshot missing"),
            SnapshotOutcome::Fallback => panic!("unexpected fallback"),
        }
        assert_eq!(std::fs::read(shelf.join("app")).unwrap(), b"\x7fELF snapshot body");
        assert!(!shelf.join("stray-never-snapshotted.tmp").exists());
        assert_eq!(
            std::fs::metadata(shelf.join("build/app/1111aaaa/fingerprint/invoked.timestamp"))
                .unwrap()
                .modified()
                .unwrap(),
            snap_invoked_mtime,
            "skipped mtime refresh must preserve snapshot's exact timestamp"
        );

        // When an input file has mtime >= snapshot_stamp_ns, fallback refreshes mtimes via TreeMtimesManifest.
        std::thread::sleep(std::time::Duration::from_millis(25));
        let touched = SystemTime::now() + std::time::Duration::from_secs(5);
        crate::fsguard::set_mtime_unfollowed(&s.outside, touched).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        let replay2 = s.plan().expect("plans");
        match s.depot.try_restore_cast_snapshot(&replay2, replay2.found.as_ref().unwrap()) {
            SnapshotOutcome::Restored { artifacts, mtimes_refreshed } => {
                assert_eq!(artifacts, 1);
                assert!(mtimes_refreshed, "max_input_mtime >= snapshot_stamp_ns must trigger mtime refresh");
            }
            _ => panic!("expected refreshed snapshot restore"),
        }
        let refreshed_mtime = std::fs::metadata(shelf.join("build/app/1111aaaa/fingerprint/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        assert!(refreshed_mtime > snap_invoked_mtime, "invoked.timestamp must be refreshed");

        // Symlinked shelf falls back cleanly (and try_cast refuses it without writing through).
        std::fs::remove_dir_all(shelf).unwrap();
        let escape = s.scratch.join("snap-escape");
        std::fs::create_dir_all(&escape).unwrap();
        std::os::unix::fs::symlink(&escape, shelf).unwrap();
        let linked_plan = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&linked_plan, linked_plan.found.as_ref().unwrap()),
            SnapshotOutcome::Fallback
        ));
        assert!(matches!(s.depot.try_cast(&linked_plan, Instant::now(), true), CastTry::NotRestored));
        assert!(std::fs::read_dir(&escape).unwrap().next().is_none());
        std::fs::remove_file(shelf).unwrap();

        // Symlinked yard is refused immediately (pass symlink path directly without plan_inner canonicalizing it).
        let real_yard = s.scratch.join("snap-yard-real");
        std::fs::create_dir_all(&real_yard).unwrap();
        std::fs::rename(plan.yard(), s.scratch.join("snap-yard-old")).unwrap();
        std::os::unix::fs::symlink(&real_yard, plan.yard()).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay2, replay2.found.as_ref().unwrap()),
            SnapshotOutcome::Refused(_)
        ));
        assert!(std::fs::read_dir(&real_yard).unwrap().next().is_none());
        std::fs::remove_file(plan.yard()).unwrap();
        std::fs::rename(s.scratch.join("snap-yard-old"), plan.yard()).unwrap();

        // Symlinked snapshot_dir is rejected (never followed).
        let fake_snap = s.scratch.join("fake-snap");
        std::fs::create_dir_all(&fake_snap).unwrap();
        std::fs::rename(&snap_dir, s.scratch.join("real-snap")).unwrap();
        std::os::unix::fs::symlink(&fake_snap, &snap_dir).unwrap();
        assert!(!shelf.exists());
        let poisoned = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&poisoned, poisoned.found.as_ref().unwrap()),
            SnapshotOutcome::Fallback
        ));
        std::fs::remove_file(&snap_dir).unwrap();
        std::fs::rename(s.scratch.join("real-snap"), &snap_dir).unwrap();

        // First replay after `record_cast` hits whole-shelf clonefile immediately (no fallback).
        let s_first = scene("cast-snapshot-first-replay");
        let plan_first = s_first.plan().expect("plans");
        let listing_first = s_first.fake_build(plan_first.shelf(), b"\x7fELF first-replay");
        crate::testkit::sow_files(
            plan_first.shelf(),
            &[
                (".fingerprint/app-1111/invoked.timestamp", b""),
                (".fingerprint/app-1111/bin-app", b"fp"),
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
            ],
        );
        assert!(matches!(s_first.depot.record_cast(&plan_first, &listing_first), CastRecording::Recorded { artifacts: 1 }));
        std::fs::remove_dir_all(plan_first.shelf()).unwrap();
        let replay_first = s_first.plan().expect("first replay plans");
        assert!(matches!(
            s_first.depot.try_restore_cast_snapshot(&replay_first, replay_first.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, .. }
        ));
        assert_eq!(std::fs::read(plan_first.shelf().join("app")).unwrap(), b"\x7fELF first-replay");
        assert!(plan_first.shelf().join(".fingerprint/app-1111/bin-app").is_file());
        assert!(plan_first.shelf().join("build/app/1111aaaa/fingerprint/bin-app").is_file());

        // Presence of `.whizzler-delta/` disables snapshot creation for that build.
        let s_delta = scene("cast-snapshot-delta");
        let plan_delta = s_delta.plan().expect("plans");
        let listing_delta = s_delta.fake_build(plan_delta.shelf(), b"delta-app");
        std::fs::create_dir_all(plan_delta.shelf().join(".whizzler-delta")).unwrap();
        assert!(matches!(s_delta.depot.record_cast(&plan_delta, &listing_delta), CastRecording::Recorded { artifacts: 1 }));
        let delta_found = s_delta.depot.load_cast(&plan_delta.portable).expect("stored");
        let (delta_snap_key, _, _) = s_delta
            .depot
            .snapshot_key_for_plan(&delta_found.key, &delta_found.record_digest, &plan_delta)
            .expect("delta snap key");
        let (delta_snap_dir, delta_meta_path) = s_delta.depot.snapshot_paths(&delta_snap_key);
        assert!(!delta_snap_dir.exists() && !delta_meta_path.exists(), "delta builds must not create whole-shelf snapshots");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_snapshot_key_is_write_once_and_folds_record_and_companion_digests() {
        use std::os::unix::fs::MetadataExt;

        let s = scene("cast-snapshot-write-once");
        let plan = s.plan().expect("plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF write-once");
        crate::testkit::sow_files(
            shelf,
            &[
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
            ],
        );
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let (snap_key, safe, _) = s.depot.snapshot_key_for_plan(&found.key, &found.record_digest, &plan).expect("snap key");
        assert!(safe);
        let (snap_dir, meta_path) = s.depot.snapshot_paths(&snap_key);
        let orig_ino = std::fs::symlink_metadata(&snap_dir).unwrap().ino();
        let orig_meta = std::fs::read(&meta_path).unwrap();

        // Calling record_cast_snapshot again for the same snap_key is write-once (does not replace snap_dir).
        assert!(s.depot.record_cast_snapshot(&found.key, &found.record, &found.record_digest, &plan, false));
        assert_eq!(std::fs::symlink_metadata(&snap_dir).unwrap().ino(), orig_ino, "write-once must never mutate live snap_dir");
        assert_eq!(std::fs::read(&meta_path).unwrap(), orig_meta);

        // Changing record_digest changes snap_key.
        let other_digest = crate::hexkey::hash_of_bytes(b"different-record");
        let (other_key, _, _) = s.depot.snapshot_key_for_plan(&found.key, &other_digest, &plan).expect("other key");
        assert_ne!(other_key, snap_key, "record_digest must enter snap_key");

        // Pre-existing bare dir at other_key without .meta is never overwritten in place.
        let (bare_dir, bare_meta) = s.depot.snapshot_paths(&other_key);
        std::fs::create_dir_all(&bare_dir).unwrap();
        std::fs::write(bare_dir.join("sentinel"), b"keep").unwrap();
        let bare_ino = std::fs::symlink_metadata(&bare_dir).unwrap().ino();
        assert!(!s.depot.record_cast_snapshot(&found.key, &found.record, &other_digest, &plan, false));
        assert_eq!(std::fs::symlink_metadata(&bare_dir).unwrap().ino(), bare_ino);
        assert!(bare_dir.join("sentinel").is_file());
        assert!(!bare_meta.exists());

        // Changing tree-mtimes.bin changes snap_key.
        let tree_mtimes = s
            .depot
            .base()
            .join(crate::layout::AREA_CAST_COMPANIONS)
            .join("trees")
            .join(found.key.shard())
            .join(found.key.as_str())
            .join("tree-mtimes.bin");
        let orig_mtimes_bytes = std::fs::read(&tree_mtimes).unwrap();
        std::fs::write(&tree_mtimes, [orig_mtimes_bytes.as_slice(), b"x"].concat()).unwrap();
        let (mtimes_changed_key, _, _) = s.depot.snapshot_key_for_plan(&found.key, &found.record_digest, &plan).expect("key");
        assert_ne!(mtimes_changed_key, snap_key, "tree-mtimes.bin change must change snap_key");
        std::fs::write(&tree_mtimes, &orig_mtimes_bytes).unwrap();

        // Adding a companion manifest with `.whizzler-delta/` changes snap_key and makes snapshot_safe == false.
        let comp_path = s
            .depot
            .base()
            .join(crate::layout::AREA_CAST_COMPANIONS)
            .join(found.key.shard())
            .join(found.key.as_str());
        std::fs::create_dir_all(comp_path.parent().unwrap()).unwrap();
        let delta_manifest = serde_json::json!({
            "wz_cast_companion": 2,
            "splices": [],
            "blobs": [],
            "texts": [{"rel": ".whizzler-delta/hot-state.json", "kind": "json", "body": "{}"}],
        })
        .to_string();
        std::fs::write(&comp_path, delta_manifest).unwrap();
        let (delta_comp_key, delta_safe, _) = s.depot.snapshot_key_for_plan(&found.key, &found.record_digest, &plan).expect("key");
        assert_ne!(delta_comp_key, snap_key, "companion manifest change must change snap_key");
        assert!(!delta_safe, "companion manifest with .whizzler-delta must disallow whole-shelf snapshot");
        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Fallback
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_snapshot_refreshes_mtimes_on_clock_skew_git_or_manifest_touch_and_subworkspace() {
        let s = scene("cast-snapshot-mtime-sound");
        let plan = s.plan().expect("plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF mtime-sound");
        crate::testkit::sow_files(
            shelf,
            &[
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
            ],
        );
        let past = SystemTime::now() - std::time::Duration::from_secs(30);
        for p in [
            s.repo.join("src/main.rs"),
            s.repo.join("Cargo.toml"),
            s.repo.join("Cargo.lock"),
            s.outside.clone(),
        ] {
            crate::fsguard::set_mtime_unfollowed(&p, past).unwrap();
        }
        git(&s.repo, &["update-index", "--refresh"]);
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/HEAD"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/index"), past).unwrap();

        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let (snap_key, _, _) = s.depot.snapshot_key_for_plan(&found.key, &found.record_digest, &plan).expect("snap key");
        let (_, meta_path) = s.depot.snapshot_paths(&snap_key);
        let orig_meta_bytes = std::fs::read(&meta_path).unwrap();
        let orig_meta = SnapshotMeta::decode(&orig_meta_bytes).unwrap();

        // 1. Baseline: clean older inputs and valid past stamp -> skips refresh.
        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: false }
        ));

        // 2. Backward clock skew (snapshot_stamp_ns in the future) -> forces refresh.
        let future_meta = SnapshotMeta {
            snapshot_stamp_ns: system_time_to_ns(SystemTime::now() + std::time::Duration::from_secs(60)).unwrap(),
            ..orig_meta
        };
        std::fs::write(&meta_path, future_meta.encode()).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));

        // 3. Negative snapshot_stamp_ns -> forces refresh.
        let neg_meta = SnapshotMeta { snapshot_stamp_ns: -1, ..orig_meta };
        std::fs::write(&meta_path, neg_meta.encode()).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));
        std::fs::write(&meta_path, &orig_meta_bytes).unwrap();

        // 4. Touching `.git/HEAD` newer than snapshot_stamp_ns -> forces refresh.
        let future = SystemTime::now() + std::time::Duration::from_secs(5);
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/HEAD"), future).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/HEAD"), past).unwrap();

        // 5. Touching `.git/index` newer than snapshot_stamp_ns -> forces refresh.
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/index"), future).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/index"), past).unwrap();

        // 5b. Touching `Cargo.lock` newer than snapshot_stamp_ns -> forces refresh.
        crate::fsguard::set_mtime_unfollowed(&s.repo.join("Cargo.lock"), future).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));
        crate::fsguard::set_mtime_unfollowed(&s.repo.join("Cargo.lock"), past).unwrap();

        // 6. `plan.tree_top != plan.checkout_top` -> conservatively forces refresh.
        let mut sub_plan = replay.clone();
        sub_plan.tree_top = s.repo.join("sub");
        std::fs::create_dir_all(&sub_plan.tree_top).unwrap();
        // Record a snapshot specifically for this sub_plan so snapshot_key matches.
        assert!(s.depot.record_cast_snapshot(&found.key, &found.record, &found.record_digest, &sub_plan, false));
        std::fs::remove_dir_all(shelf).unwrap();
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&sub_plan, sub_plan.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));
    }

    #[test]
    fn store_artifacts_preserves_deterministic_order_and_fails_closed_for_many_artifacts() {
        let s = scene("cast-store-many");
        let plan = s.plan().expect("clean tree plans");
        let scene = plan.capture_scene();
        let count = 72usize;
        let mut listed = Vec::with_capacity(count);
        let mut expected_keys = Vec::with_capacity(count);
        for i in 0..count {
            let rel = if i % 3 == 0 {
                format!("examples/ex_{i:03}")
            } else {
                format!("bin_{i:03}")
            };
            let body = format!("artifact-payload-{i:03}").into_bytes();
            let path = plan.shelf().join(&rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &body).unwrap();
            let exec = i % 2 == 0;
            crate::fsguard::chmod_path(&path, if exec { 0o755 } else { 0o644 }).unwrap();
            expected_keys.push((rel.clone(), crate::hexkey::hash_of_bytes(&body), body.len() as u64, exec));
            listed.push(ListedArtifact { rel, path, executable: exec });
        }
        let stored = s.depot.store_artifacts(&scene, &listed).ok().expect("many artifacts store");
        assert!(!stored.bound);
        assert_eq!(stored.artifacts.len(), count);
        for (art, (rel, key, size, exec)) in stored.artifacts.iter().zip(expected_keys.iter()) {
            assert_eq!(&art.rel, rel);
            assert_eq!(&art.key, key);
            assert_eq!(art.size, *size);
            #[cfg(unix)]
            assert_eq!(art.executable, *exec);
            #[cfg(not(unix))]
            let _ = exec;
        }
        // Fail-closed if one artifact is missing.
        let mut broken = listed;
        broken[41].path = plan.shelf().join("does-not-exist");
        assert!(s.depot.store_artifacts(&scene, &broken).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn record_cast_snapshot_parallel_matches_sequential_for_many_artifacts() {
        let s = scene("cast-snapshot-many");
        let plan = s.plan().expect("clean tree plans");
        let scene = plan.capture_scene();
        let count = 72usize;
        let mut listed = Vec::with_capacity(count);
        let mut expected = Vec::with_capacity(count);
        for i in 0..count {
            let rel = match i % 4 {
                0 => format!("examples/ex_{i:03}"),
                1 => format!("deps/lib_{i:03}.rlib"),
                2 => format!("build/pkg_{i:03}/abcd/out/gen_{i:03}.bin"),
                _ => format!("top_{i:03}"),
            };
            let body = format!("snap-artifact-{i:03}").into_bytes();
            let path = plan.shelf().join(&rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &body).unwrap();
            let exec = i % 2 == 0;
            crate::fsguard::chmod_path(&path, if exec { 0o755 } else { 0o644 }).unwrap();
            expected.push((rel.clone(), body, exec));
            listed.push(ListedArtifact { rel, path, executable: exec });
        }
        let stored = s.depot.store_artifacts(&scene, &listed).ok().expect("stored");
        let record = CastRecord {
            tree: tree_of(&s.repo, &plan.head).unwrap(),
            artifacts: stored.artifacts,
            seen: Vec::new(),
            env: Vec::new(),
            external: Vec::new(),
        };
        let record_digest = crate::hexkey::hash_of_bytes(record.encode().as_bytes());
        assert!(s.depot.record_cast_snapshot(&plan.portable, &record, &record_digest, &plan, false));
        let (snap_key, safe, _) = s
            .depot
            .snapshot_key_for_plan(&plan.portable, &record_digest, &plan)
            .expect("snap key");
        assert!(safe);
        let (snap_dir, meta_path) = s.depot.snapshot_paths(&snap_key);
        assert!(snap_dir.is_dir());
        assert!(meta_path.is_file());

        // Verify every artifact matches bytes and mode, and compare against sequential placement.
        let seq_dir = s.scratch.join("seq-artifacts");
        std::fs::create_dir_all(&seq_dir).unwrap();
        let bare_root = s.depot.base().join(AREA_BARE);
        assert!(place_snapshot_artifacts(&seq_dir, &bare_root, &record.artifacts[..60]));
        use std::os::unix::fs::PermissionsExt;
        for (idx, (rel, body, exec)) in expected.iter().enumerate() {
            let par_path = snap_dir.join(rel);
            assert_eq!(std::fs::read(&par_path).unwrap(), *body, "mismatch at {rel}");
            let expected_mode = if *exec { RESTORED_EXEC_MODE } else { RESTORED_FILE_MODE };
            assert_eq!(std::fs::metadata(&par_path).unwrap().permissions().mode() & 0o777, expected_mode, "mode at {rel}");
            if idx < 60 {
                let seq_path = seq_dir.join(rel);
                assert_eq!(std::fs::read(&seq_path).unwrap(), *body, "seq mismatch at {rel}");
                assert_eq!(std::fs::metadata(&seq_path).unwrap().permissions().mode() & 0o777, expected_mode);
            }
        }
        // Fail-closed when an artifact path is unsafe or missing.
        let fail_dir = s.scratch.join("fail-artifacts");
        std::fs::create_dir_all(&fail_dir).unwrap();
        let mut bad = record.artifacts.clone();
        bad[50].key = HexKey::parse(&"f".repeat(64)).unwrap();
        assert!(!place_snapshot_artifacts(&fail_dir, &bare_root, &bad));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn store_artifacts_wzid_reuse_preserves_holds_root_and_rejects_stale_stamp() {
        let s = scene("cast-store-wzid");
        let plan = s.plan().expect("clean tree plans");
        let scene = plan.capture_scene();
        let shelf = plan.shelf();
        std::fs::create_dir_all(shelf).unwrap();

        let body = format!("prefix {} suffix", s.repo.display()).into_bytes();
        let art_path = shelf.join("libfoo.rlib");
        std::fs::write(&art_path, &body).unwrap();
        let meta = std::fs::symlink_metadata(&art_path).unwrap();
        let stamp = InodeStamp::at(&art_path).unwrap();
        let key = crate::hexkey::hash_of_bytes(&body);
        let bare_dir = s.depot.ready_dir(&[AREA_BARE, key.shard()]).unwrap();
        let bare_path = bare_dir.join(key.as_str());
        std::fs::write(&bare_path, &body).unwrap();

        let wzid_path = shelf.join("libfoo.rlib.wzid");
        let wzid_text = format!(
            "wzid 1\nsha {key}\nunit -\ncomplete 0\nstamp {} {} {} {} {}\n",
            stamp.dev, stamp.ino, stamp.len, stamp.mtime_ns, stamp.ctime_ns
        );
        std::fs::write(&wzid_path, wzid_text).unwrap();

        // Direct reuse check proves `.wzid` fast-path actually fires and detects `holds_root`.
        let bare_root = s.depot.base().join(AREA_BARE);
        let mut scratch_buf = Vec::new();
        let direct = try_reuse_wzid_object(
            &art_path,
            &meta,
            &scene.needles,
            &bare_root,
            &HashSet::new(),
            &mut scratch_buf,
        );
        assert_eq!(direct, Some((key, body.len() as u64, true)));

        // Matching `.wzid` + existing bare object still detects `holds_root` needle -> bound.
        let listed = vec![ListedArtifact {
            rel: "libfoo.rlib".to_string(),
            path: art_path.clone(),
            executable: false,
        }];
        let stored = s.depot.store_artifacts(&scene, &listed).ok().expect("wzid reuse");
        assert!(stored.bound, "holds_root must remain true when reusing .wzid sha");
        assert_eq!(stored.artifacts[0].key, key);

        // `verify_reads = true` must bypass `.wzid` reuse and heal a same-size corrupted bare object.
        let corrupt = vec![b'X'; body.len()];
        std::fs::write(&bare_path, &corrupt).unwrap();
        let verifying_depot = Depot::at(s.depot.root())
            .with_options(crate::DepotOptions { verify_reads: Some(true), ..crate::DepotOptions::default() });
        let healed = verifying_depot.store_artifacts(&scene, &listed).ok().expect("verify_reads heal");
        assert!(healed.bound);
        assert_eq!(healed.artifacts[0].key, key);
        assert_eq!(std::fs::read(&bare_path).unwrap(), body, "verify_reads must heal corrupted bare object");

        // Stale `.wzid` (wrong len/sha) falls back to full re-hash and stores real content.
        let updated = b"clean updated bytes without repo path";
        std::fs::write(&art_path, updated).unwrap();
        let real_key = crate::hexkey::hash_of_bytes(updated);
        let stored2 = s.depot.store_artifacts(&scene, &listed).ok().expect("stale wzid fallback");
        assert!(!stored2.bound);
        assert_eq!(stored2.artifacts[0].key, real_key);
        assert!(s.depot.holds_bare(&real_key, updated.len() as u64));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn clone_dir_parallel_matches_sequential_and_rejects_symlinks() {
        use std::os::unix::fs::PermissionsExt;

        fn assert_trees_equal(a: &Path, b: &Path) {
            let read_sorted = |dir: &Path| {
                let mut rows: Vec<_> = std::fs::read_dir(dir)
                    .unwrap()
                    .map(|e| {
                        let e = e.unwrap();
                        (e.file_name(), e.path())
                    })
                    .collect();
                rows.sort_by(|x, y| x.0.cmp(&y.0));
                rows
            };
            let am = std::fs::symlink_metadata(a).unwrap();
            let bm = std::fs::symlink_metadata(b).unwrap();
            assert_eq!(am.is_dir(), bm.is_dir());
            assert_eq!(am.permissions().mode() & 0o777, bm.permissions().mode() & 0o777);
            if am.is_dir() {
                let ae = read_sorted(a);
                let be = read_sorted(b);
                assert_eq!(ae.len(), be.len(), "entry count mismatch at {}", a.display());
                for ((an, ap), (bn, bp)) in ae.iter().zip(be.iter()) {
                    assert_eq!(an, bn);
                    assert_trees_equal(ap, bp);
                }
            } else {
                assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "bytes mismatch at {}", a.display());
            }
        }

        if clones_switched_off() {
            return;
        }
        let dir = crate::testkit::scratch_dir("cow-parallel-clone");
        let src = dir.join("snap");
        std::fs::create_dir_all(src.join("deps")).unwrap();
        std::fs::create_dir_all(src.join("incremental/inc-0")).unwrap();
        for i in 0..8 {
            std::fs::write(src.join(format!("deps/libfoo-{i}.rlib")), format!("rlib-{i}")).unwrap();
            let b_fp = src.join(format!("build/pkg-{i:02}/h{i:02}/fingerprint"));
            let b_out = src.join(format!("build/pkg-{i:02}/h{i:02}/out"));
            std::fs::create_dir_all(&b_fp).unwrap();
            std::fs::create_dir_all(&b_out).unwrap();
            std::fs::write(b_fp.join("invoked.timestamp"), b"").unwrap();
            std::fs::write(b_out.join("cfg.rs"), format!("const N: usize = {i};\n")).unwrap();
            let fp = src.join(format!(".fingerprint/pkg-{i:02}"));
            std::fs::create_dir_all(&fp).unwrap();
            std::fs::write(fp.join("invoked.timestamp"), b"").unwrap();
            std::fs::write(fp.join("lib.json"), format!("{{\"i\":{i}}}")).unwrap();
        }
        std::fs::write(src.join("incremental/inc-0/state.bin"), b"inc").unwrap();
        let app = src.join("app");
        std::fs::write(&app, b"\x7fELFapp").unwrap();
        chmod_path(&app, RESTORED_EXEC_MODE).unwrap();
        chmod_path(&src, 0o755).unwrap();
        chmod_path(&src.join("build"), 0o755).unwrap();
        chmod_path(&src.join(".fingerprint"), 0o755).unwrap();

        let seq_dst = dir.join("seq");
        let par_dst = dir.join("par");
        crate::cow::clone_dir_or_fail(&src, &seq_dst).expect("seq clone");
        crate::cow::clone_dir_parallel_or_fail(&src, &par_dst).expect("par clone");
        assert_trees_equal(&seq_dst, &par_dst);

        // Existing destination is refused without erasing its sentinel.
        let existing = dir.join("existing");
        std::fs::create_dir_all(&existing).unwrap();
        std::fs::write(existing.join("keep"), b"safe").unwrap();
        assert!(crate::cow::clone_dir_parallel_or_fail(&src, &existing).is_err());
        assert_eq!(std::fs::read(existing.join("keep")).unwrap(), b"safe");

        // Top-level symlink is rejected without creating destination.
        let outside = dir.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, src.join("top-link")).unwrap();
        let top_sym_dst = dir.join("top-sym-dst");
        assert!(crate::cow::clone_dir_parallel_or_fail(&src, &top_sym_dst).is_err());
        assert!(!top_sym_dst.exists());
        std::fs::remove_file(src.join("top-link")).unwrap();

        // Fewer than 3 top-level entries still matches sequential clone.
        let small_src = dir.join("small");
        std::fs::create_dir_all(&small_src).unwrap();
        std::fs::write(small_src.join("a"), b"1").unwrap();
        std::fs::write(small_src.join("b"), b"2").unwrap();
        let small_seq = dir.join("small-seq");
        let small_par = dir.join("small-par");
        crate::cow::clone_dir_or_fail(&small_src, &small_seq).expect("small seq");
        crate::cow::clone_dir_parallel_or_fail(&small_src, &small_par).expect("small par");
        assert_trees_equal(&small_seq, &small_par);

        // Cargo 1.102 2-entry `[bin, build/<3+ crates>]` matches sequential clone and keeps modes.
        let two_src = dir.join("two-entry-build");
        std::fs::create_dir_all(two_src.join("build")).unwrap();
        std::fs::write(two_src.join("app"), b"\x7fELFtwo").unwrap();
        chmod_path(&two_src.join("app"), RESTORED_EXEC_MODE).unwrap();
        for i in 0..4 {
            let sub = two_src.join(format!("build/dep-{i}"));
            std::fs::create_dir_all(&sub).unwrap();
            std::fs::write(sub.join("stamp"), format!("{i}")).unwrap();
        }
        let two_seq = dir.join("two-seq");
        let two_par = dir.join("two-par");
        crate::cow::clone_dir_or_fail(&two_src, &two_seq).expect("two seq");
        crate::cow::clone_dir_parallel_or_fail(&two_src, &two_par).expect("two par");
        assert_trees_equal(&two_seq, &two_par);
    }

    #[test]
    fn cast_stat_cache_parallel_check_and_multi_key_roundtrip() {
        let s = scene("cast-stat-parallel");
        let plan = s.plan().expect("clean tree plans");
        let ext_dir = s.scratch.join("outside/many");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let past = SystemTime::now() - std::time::Duration::from_secs(60);

        let mut record = CastRecord {
            tree: String::new(),
            seen: Vec::new(),
            external: Vec::new(),
            env: Vec::new(),
            artifacts: Vec::new(),
        };
        // 390 entries exercises the parallel path (`>= INPUT_CHECK_PARALLEL_FROM_COUNT`).
        let count = 390usize;
        assert!(count >= INPUT_CHECK_PARALLEL_FROM_COUNT);
        let mut expected_max_mtime: Option<i128> = None;
        for i in 0..count {
            let file = ext_dir.join(format!("in-{i:03}.rs"));
            let body = format!("pub const V: usize = {i};\n");
            std::fs::write(&file, body.as_bytes()).unwrap();
            let mtime = past + std::time::Duration::from_secs((i % 30) as u64);
            let _ = crate::fsguard::set_mtime_unfollowed(&file, mtime);
            let stamp = regular_inode_stamp(&file, SystemTime::now()).expect("stamp").0;
            expected_max_mtime = Some(expected_max_mtime.map_or(stamp.mtime_ns, |cur| cur.max(stamp.mtime_ns)));
            record.external.push(SeenInput {
                path: file.to_string_lossy().into_owned(),
                print: SeenPrint::File(crate::hexkey::hash_of_bytes(body.as_bytes())),
            });
        }
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));

        // First parallel pass hashes all 390 quiesced files and persists the binary sidecar.
        let (first_tally, first_max) = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &record, false)
            .expect("first parallel check");
        assert_eq!(first_tally, StatCheckTally { stat_hits: 0, hashed: count });
        assert_eq!(first_max, expected_max_mtime);

        // Second parallel pass hits every entry from the binary sidecar with zero hashes.
        let (warm_tally, warm_max) = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &record, false)
            .expect("warm parallel check");
        assert_eq!(warm_tally, StatCheckTally { stat_hits: count, hashed: 0 });
        assert_eq!(warm_max, expected_max_mtime);

        // Small subset (< INPUT_CHECK_PARALLEL_FROM_COUNT) takes the sequential path identically.
        let mut small_record = record.clone();
        small_record.external.truncate(20);
        assert!(small_record.external.len() < INPUT_CHECK_PARALLEL_FROM_COUNT);
        let (seq_tally, seq_max) = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &small_record, false)
            .expect("sequential subset check");
        assert_eq!(seq_tally, StatCheckTally { stat_hits: 20, hashed: 0 });
        assert_eq!(seq_max, Some(
            small_record
                .external
                .iter()
                .map(|e| regular_inode_stamp(Path::new(&e.path), SystemTime::now()).unwrap().0.mtime_ns)
                .max()
                .unwrap()
        ));

        // `verify == true` bypasses the stat cache and clears `max_mtime_ns`.
        let (ver_tally, ver_max) = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &record, true)
            .expect("verified parallel check");
        assert_eq!(ver_tally, StatCheckTally { stat_hits: 0, hashed: count });
        assert_eq!(ver_max, None);

        // A plain `SeenPrint::Dir` input preserves `Some(max_mtime_ns)` instead of poisoning.
        let dir_in = ext_dir.join("dir-input");
        std::fs::create_dir_all(&dir_in).unwrap();
        let dir_file = dir_in.join("asset.txt");
        std::fs::write(&dir_file, b"asset").unwrap();
        let _ = crate::fsguard::set_mtime_unfollowed(&dir_file, past);
        let _ = crate::fsguard::set_mtime_unfollowed(&dir_in, past);
        #[cfg(not(target_os = "macos"))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        let expected_dir_mtime = system_time_to_ns(std::fs::metadata(&dir_in).unwrap().modified().unwrap()).unwrap();
        let SeenPrint::Dir(dir_key) = print_of(&dir_in, &plan.yard).expect("dir print") else {
            panic!("expected dir print");
        };
        let mut with_dir = record.clone();
        with_dir.external.push(SeenInput {
            path: dir_in.to_string_lossy().into_owned(),
            print: SeenPrint::Dir(dir_key),
        });
        let (dir_tally, dir_max) = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &with_dir, false)
            .expect("dir check");
        assert_eq!(dir_tally, StatCheckTally { stat_hits: count, hashed: 0 });
        assert_eq!(dir_max, expected_max_mtime.map(|m| m.max(expected_dir_mtime)));
        {
            let dir_file_stamp = regular_inode_stamp(&dir_file, SystemTime::now()).expect("dir file stamp").0;
            let cached_after_dir = s
                .depot
                .load_cast_stat_sidecar(&plan.portable)
                .expect("sidecar saved");
            assert_eq!(
                cached_after_dir.get_by_stamp(&dir_file, dir_file_stamp),
                Some(crate::hexkey::hash_of_bytes(b"asset").digest()),
                "quiesced child file inside SeenPrint::Dir must be seeded into stat cache"
            );
        }

        // `covered_mask` marks regular files already stat'd during the same input check.
        let cover = [
            ext_dir.join("in-000.rs"),
            ext_dir.join("missing.rs"),
            ext_dir.join("in-001.rs"),
            plan.tree_top.join(LOCK_LEAF),
        ];
        let (cover_tally, cover_max, cover_mask) = s
            .depot
            .check_cast_inputs_with_max_mtime_covering(&plan, &plan.portable, &record, false, Some(&cover))
            .expect("cover check");
        assert_eq!(cover_tally, StatCheckTally { stat_hits: count, hashed: 0 });
        assert_eq!(cover_max, expected_max_mtime);
        assert_eq!(cover_mask, 0b0101);

        // A same-size mtime-preserved edit inside `SeenPrint::Dir` is still caught via ctime mismatch.
        std::fs::write(&dir_file, b"ASSET").unwrap();
        let _ = crate::fsguard::set_mtime_unfollowed(&dir_file, past);
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            s.depot
                .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &with_dir, false)
                .is_err(),
            "same-size edit inside SeenPrint::Dir must invalidate cached child digest"
        );
        std::fs::write(&dir_file, b"asset").unwrap();
        let _ = crate::fsguard::set_mtime_unfollowed(&dir_file, past);

        // A `SeenPrint::Dir` containing a symlink fails closed and poisons `max_mtime_ns` to `None`.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("asset.txt", dir_in.join("sym")).unwrap();
            let SeenPrint::Dir(sym_dir_key) = print_of(&dir_in, &plan.yard).expect("sym dir print") else {
                panic!("expected dir print");
            };
            let mut with_sym_dir = record.clone();
            with_sym_dir.external.push(SeenInput {
                path: dir_in.to_string_lossy().into_owned(),
                print: SeenPrint::Dir(sym_dir_key),
            });
            let (sym_dir_tally, sym_dir_max) = s
                .depot
                .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &with_sym_dir, false)
                .expect("sym dir check");
            assert_eq!(sym_dir_tally, StatCheckTally { stat_hits: count, hashed: 0 });
            assert_eq!(sym_dir_max, None);
            std::fs::remove_file(dir_in.join("sym")).unwrap();
        }

        // A symlink input forces `max_mtime_ns` to `None`.
        #[cfg(unix)]
        {
            let link_in = ext_dir.join("link-input.rs");
            std::os::unix::fs::symlink(ext_dir.join("in-000.rs"), &link_in).unwrap();
            let link_print = print_of(&link_in, &plan.yard).expect("link print");
            let mut with_link = record.clone();
            with_link.external.push(SeenInput {
                path: link_in.to_string_lossy().into_owned(),
                print: link_print,
            });
            let (link_tally, link_max) = s
                .depot
                .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &with_link, false)
                .expect("link check");
            assert_eq!(link_tally, StatCheckTally { stat_hits: count, hashed: 1 });
            assert_eq!(link_max, None);
        }

        // Same-size edit with preserved mtime on one file is caught and fails closed.
        let edited = ext_dir.join("in-007.rs");
        let orig_mtime = past + std::time::Duration::from_secs(7);
        std::fs::write(&edited, b"pub const V: usize = 9;\n").unwrap();
        let _ = crate::fsguard::set_mtime_unfollowed(&edited, orig_mtime);
        let err = s
            .depot
            .check_cast_inputs_with_max_mtime(&plan, &plan.portable, &record, false)
            .unwrap_err();
        assert!(err.contains("in-007.rs"), "unexpected error: {err}");

        // Multiple expected digests for the same path survive binary encode/decode.
        let mut multi = CastStatCache::default();
        let shared = PathBuf::from("/tmp/shared-path.rs");
        let d1 = crate::hexkey::hash_of_bytes(b"one").digest();
        let d2 = crate::hexkey::hash_of_bytes(b"two").digest();
        let s1 = InodeStamp { dev: 1, ino: 2, len: 3, mtime_ns: 4, ctime_ns: 5 };
        let s2 = InodeStamp { dev: 1, ino: 2, len: 3, mtime_ns: 6, ctime_ns: 7 };
        assert!(multi.insert(shared.clone(), d1, s1));
        assert!(multi.insert(shared.clone(), d2, s2));
        assert!(!multi.insert(shared.clone(), d1, s1));
        let round = CastStatCache::decode(&multi.encode_binary());
        assert_eq!(round.get(&shared, &d1), Some(s1));
        assert_eq!(round.get(&shared, &d2), Some(s2));
        assert_eq!(round.get(&shared, &crate::hexkey::hash_of_bytes(b"three").digest()), None);
    }
}
