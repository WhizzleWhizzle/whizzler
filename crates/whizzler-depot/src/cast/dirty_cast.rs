//! Portable dirty-overlay whole-tree casts for small dirty working trees.
//!
//! Keys a dirty build by `(base_portable, sorted (rel_path, Absent | (len, sha256)))`
//! so a fresh worktree with the exact same `HEAD` + edit set restores the finished
//! outputs and portable `build/` dependency tree directly via CoW/hard-link without
//! re-running Cargo, while never writing clean `.wz-cast-head` or `.wz-noop-seal` marks.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wz_runtime::conductor::sha256::Sha256;

use super::codec::CastRecord;
use super::gitdir::{discover, read_head, tree_of};
use super::key::{
    bound_key, cargo_config_files, cargo_config_files_from, cargo_config_files_from_contents,
    config_arg_contents, portable_key, registry_class, shaping_env, KeyFacts, RigProfile,
};
use super::noop_seal::{shelf_is_cold_for_dirty_seed, target_dir_from_words};
use super::portable_snap::{self, timed, Pending};
use super::recorder::{
    outputs_still, recorder_command, snapshot_shelf, spawn_detached_pub, stamp_outputs_pub,
    CastJob, ShelfFile,
};
use super::{
    canonical_longest_existing, current_exe_identity, env_of, is_test_subcommand,
    list_artifacts_for, profile_folder, status, subcommand_allowed, trace, trace_on,
    word_is_refused, CaptureScene, CaptureStop, CastPlan, CastRecording, CastRequest, FoundCast,
    Lister, Stored, DEFAULT_YARD_LEAF, ENV_CARGO_HOME, ENV_REPLAY, ENV_TIMINGS_LOG, LOCK_LEAF,
    TARGET_DIR_VARS,
};
use crate::fault::DepotError;
use crate::fsguard::{
    erase_path, mint_owner_file, open_regular_unfollowed, swap_in_owner_note,
};
use crate::hexkey::{hash_of_bytes, HexKey};
use crate::latch::LatchKind;
use crate::layout::{sharded_path, Depot, AREA_CASTS, AREA_CAST_COMPANIONS, AREA_WZ};
use crate::notices::{cast_not_recorded, cast_recorded, cast_recorder_spawned, say_cast_trace};
use wz_runtime::conductor::env_registry::default_on_flag_is_on;

const DIRTY_OVERLAY_TAG: &str = "whizzler-dirty-overlay/k1";
const DIRTY_PORTABLE_TAG: &str = "whizzler-dirty-portable/k1";
const DIRTY_PENDING_DIR: &str = "dirty-cast-pending";
const DIRTY_WAIT_LIMIT: Duration = Duration::from_secs(3);
/// Maximum number of dirty paths eligible for a dirty-overlay whole-tree cast.
pub(crate) const DIRTY_CAST_MAX_PATHS: usize = 32;
/// Maximum byte length of any single dirty file in a dirty-overlay cast (4 MiB).
const DIRTY_CAST_MAX_FILE_BYTES: u64 = 4 << 20;
/// Maximum combined byte length across all dirty files in a dirty-overlay cast (8 MiB).
const DIRTY_CAST_MAX_TOTAL_BYTES: u64 = 8 << 20;

/// Verified cryptographic identity of a small dirty working tree over a clean `HEAD`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirtyOverlay {
    pub(crate) portable: HexKey,
    pub(crate) bound: HexKey,
    pub(crate) sig: HexKey,
    pub(crate) ancestor_portable: HexKey,
    pub(crate) paths: Vec<String>,
}

/// Dirty-worktree replay / recording state attached to a [`CastPlan`].
#[derive(Clone, Debug, Default)]
pub(crate) enum DirtyCastMode {
    #[default]
    Clean,
    /// Cold worktree matched an exact dirty-overlay cast (restore as `Restored`, no clean seal).
    OverlayHit(DirtyOverlay),
    /// Cold dirty worktree seeded from ancestor cast; may record its dirty overlay post-build.
    Seeded(Option<DirtyOverlay>),
    /// Warm dirty worktree with an existing clean ancestor cast; record dirty overlay detached.
    DeferredRecord { ancestor_portable: HexKey },
}

fn dirty_rel_is_safe(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.ends_with('/')
        && !rel.contains(['\\', '\0'])
        && rel
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != ".." && !seg.eq_ignore_ascii_case(".git"))
}

/// Computes the cryptographic overlay identity for `dirty_paths` relative to `checkout_top`.
/// Fails closed (`None`) if the dirty set is empty, exceeds limits, contains symlinks,
/// directories, or unreadable entries, or (when `max_mtime` is `Some`) any dirty file was
/// modified after `max_mtime` (preventing mid-build edit races).
pub(crate) fn compute_dirty_overlay(
    base_portable: &HexKey,
    checkout_top: &Path,
    dirty_paths: &[String],
    max_mtime: Option<SystemTime>,
) -> Option<DirtyOverlay> {
    if dirty_paths.is_empty() || dirty_paths.len() > DIRTY_CAST_MAX_PATHS {
        return None;
    }
    let mut sorted: Vec<String> = dirty_paths.to_vec();
    sorted.sort();
    sorted.dedup();
    if sorted.len() > DIRTY_CAST_MAX_PATHS {
        return None;
    }
    let mut h = Sha256::new();
    h.field(DIRTY_OVERLAY_TAG);
    h.update(&(sorted.len() as u64).to_le_bytes());
    let mut total_bytes = 0u64;
    let mut buf = [0u8; 32 * 1024];
    for rel in &sorted {
        if !dirty_rel_is_safe(rel) {
            return None;
        }
        let path = checkout_top.join(rel);
        match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                h.field("D");
                h.field(rel);
            }
            Ok(meta) if meta.is_file() && !meta.file_type().is_symlink() => {
                let len = meta.len();
                if len > DIRTY_CAST_MAX_FILE_BYTES {
                    return None;
                }
                total_bytes = total_bytes.checked_add(len)?;
                if total_bytes > DIRTY_CAST_MAX_TOTAL_BYTES {
                    return None;
                }
                if let Some(limit) = max_mtime {
                    let modified = meta.modified().ok()?;
                    if modified > limit {
                        return None;
                    }
                }
                let (mut file, open_meta) = open_regular_unfollowed(&path).ok()?;
                let open_stamp = crate::fsguard::regular_stamp_of_file(&file, &open_meta)?;
                if open_stamp.len != len {
                    return None;
                }
                let mut fh = Sha256::new();
                let mut read_total = 0u64;
                loop {
                    let n = file.read(&mut buf).ok()?;
                    if n == 0 {
                        break;
                    }
                    fh.update(&buf[..n]);
                    read_total = read_total.checked_add(n as u64)?;
                }
                let after_meta = file.metadata().ok()?;
                if read_total != len
                    || crate::fsguard::regular_stamp_of_file(&file, &after_meta) != Some(open_stamp)
                {
                    return None;
                }
                h.field("F");
                h.field(rel);
                h.update(&len.to_le_bytes());
                h.update(&fh.finish());
            }
            _ => return None,
        }
    }
    let sig = HexKey::from_digest(&h.finish());
    let mut ph = Sha256::new();
    ph.field(DIRTY_PORTABLE_TAG);
    ph.field(base_portable.as_str());
    ph.field(sig.as_str());
    let portable = HexKey::from_digest(&ph.finish());
    let bound = bound_key(&portable, checkout_top);
    Some(DirtyOverlay {
        portable,
        bound,
        sig,
        ancestor_portable: *base_portable,
        paths: sorted,
    })
}

fn dirty_outputs_match_snapshot(
    listed: &[super::ListedArtifact],
    stamps: &[crate::fsguard::InodeStamp],
    snapshot: &[ShelfFile],
) -> bool {
    if listed.len() != stamps.len() {
        return false;
    }
    let by_rel: std::collections::HashMap<&str, &ShelfFile> =
        snapshot.iter().map(|s| (s.rel.as_str(), s)).collect();
    listed.iter().zip(stamps).all(|(item, now)| {
        let Some(snap) = by_rel.get(item.rel.as_str()) else { return false };
        let mod_ns = now.mtime_ns.clamp(0, u64::MAX as i128) as u64;
        let chg_ns = now.ctime_ns.clamp(0, u64::MAX as i128) as u64;
        now.dev == snap.dev
            && now.ino == snap.ino
            && now.len == snap.len
            && mod_ns == snap.mod_ns
            && chg_ns == snap.chg_ns
    })
}

fn live_dirty_overlay(
    base_portable: &HexKey,
    checkout_top: &Path,
    yard: &Path,
    expected_head: &str,
    max_mtime: Option<SystemTime>,
) -> Result<DirtyOverlay, CaptureStop> {
    let place = discover(checkout_top).ok_or(CaptureStop::Aborted("HEAD"))?;
    if read_head(&place).as_deref() != Some(expected_head) {
        return Err(CaptureStop::Aborted("HEAD"));
    }
    let paths = match status::tree_status(checkout_top, yard) {
        Some(status::WorktreeStatus::Dirty(Some(paths))) if !paths.is_empty() => paths,
        _ => return Err(CaptureStop::NotRecorded("worktree is not eligible for dirty overlay cast".into())),
    };
    compute_dirty_overlay(base_portable, checkout_top, &paths, max_mtime)
        .ok_or_else(|| CaptureStop::NotRecorded("dirty overlay exceeded limits or changed mid-build".into()))
}

impl Depot {
    fn dirty_marker_path(&self, ancestor_portable: &HexKey, pid: u32) -> Option<PathBuf> {
        let dir = self.ready_dir(&[AREA_WZ, DIRTY_PENDING_DIR, ancestor_portable.as_str()]).ok()?;
        Some(dir.join(format!("{pid}.pid")))
    }

    pub(super) fn announce_dirty_cast(&self, ancestor_portable: &HexKey, pid: u32, job: &Path) {
        let Some(name) = job.file_name().and_then(std::ffi::OsStr::to_str) else { return };
        let Some(path) = self.dirty_marker_path(ancestor_portable, pid) else { return };
        let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) else { return };
        let note = format!("{pid} {} {name}", now.as_millis());
        if swap_in_owner_note(&path, note.as_bytes()).is_ok() && !job.exists() {
            drop(Pending::from_path(path));
        }
    }

    pub(super) fn pending_dirty_cast(&self, ancestor_portable: &HexKey) -> Option<Pending> {
        self.dirty_marker_path(ancestor_portable, std::process::id()).map(Pending::from_path)
    }

    /// Looks up a cached dirty-overlay cast, waiting briefly if a detached recorder for
    /// the same `ancestor_portable` is still finishing publication.
    pub(super) fn lookup_dirty_cast(&self, overlay: &DirtyOverlay, shelf: &Path) -> Option<FoundCast> {
        let load = || self.load_cast(&overlay.portable).or_else(|| self.load_cast(&overlay.bound));
        let found = load();
        if found.is_some() || !shelf_is_cold_for_dirty_seed(shelf) {
            return found;
        }
        let started = Instant::now();
        while started.elapsed() < DIRTY_WAIT_LIMIT {
            let active = self
                .seek_dir(&[AREA_WZ, DIRTY_PENDING_DIR, overlay.ancestor_portable.as_str()])
                .ok()
                .flatten()
                .and_then(|p| std::fs::read_dir(p).ok())
                .is_some_and(|mut entries| {
                    entries.any(|e| {
                        e.is_ok_and(|e| {
                            e.path().extension() == Some(std::ffi::OsStr::new("pid"))
                                && self.live_marker(&e.path()) == Some(true)
                        })
                    })
                });
            let found = load();
            if !active || found.is_some() {
                if trace_on() && started.elapsed() >= Duration::from_millis(10) {
                    say_cast_trace(&format!("waited {} ms for pending dirty cast", started.elapsed().as_millis()));
                }
                return found;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        load()
    }

    /// Plans a lightweight post-build dirty-overlay cast recording for a warm dirty
    /// worktree without running `git status` in the foreground (only checks that a
    /// clean ancestor cast exists for `HEAD`). The detached worker verifies cleanliness
    /// and hashes the dirty overlay off the critical path.
    pub fn plan_dirty_record(&self, req: &CastRequest<'_>) -> Option<CastPlan> {
        let env = req.handed_env;
        if !default_on_flag_is_on(env_of(env, ENV_REPLAY).as_deref())
            || req.uncached
            || req.timings_active
            || env_of(env, ENV_TIMINGS_LOG).is_some_and(|v| !v.is_empty())
            || subcommand_allowed(req.subcommand, req.cargo_words).is_err()
            || req.cargo_words.iter().any(|w| word_is_refused(w).is_some())
            || req.targets.len() > 1
            || req.facts.config_moves_yard(req.cwd)
            || super::gitdir::GIT_REDIRECT_VARS
                .iter()
                .any(|v| env_of(env, v).is_some() || std::env::var_os(v).is_some())
            || self.ensure_claimed().is_err()
        {
            return None;
        }
        let cwd = match req.canonical_cwd {
            Some(canon) => canon.to_path_buf(),
            None => std::fs::canonicalize(req.cwd).ok()?,
        };
        let cwd_was_canonical = cwd == req.cwd;
        let tree_top = req.facts.tree_top(&cwd)?;
        let lock_bytes = std::fs::read(tree_top.join(LOCK_LEAF)).ok()?;
        let place = discover(&cwd)?;
        let head = read_head(&place)?;
        let checkout_top = place.checkout_top.clone();
        let checkout_given = if cwd_was_canonical {
            checkout_top.clone()
        } else {
            discover(req.cwd).map(|p| p.checkout_top).unwrap_or_else(|| checkout_top.clone())
        };
        let rel_cwd = cwd.strip_prefix(&checkout_top).ok()?.to_str()?.replace('\\', "/");
        let cli_target_dir = target_dir_from_words(req.cargo_words);
        let yard = match cli_target_dir.or_else(|| {
            TARGET_DIR_VARS
                .iter()
                .find_map(|v| env_of(env, v).filter(|x| !x.is_empty()))
        }) {
            Some(dir) => {
                let raw = crate::fsguard::lexical_normalise(&cwd.join(dir));
                std::fs::canonicalize(&raw).unwrap_or_else(|_| canonical_longest_existing(&raw))
            }
            None => {
                let raw = tree_top.join(DEFAULT_YARD_LEAF);
                std::fs::canonicalize(&raw).unwrap_or_else(|_| canonical_longest_existing(&raw))
            }
        };
        let mut shelf = yard.clone();
        if let Some(target) = req.targets.first() {
            shelf.push(target);
        }
        shelf.push(profile_folder(req.profile));
        let real_root = self.real_root();
        if [&cwd, &tree_top, &checkout_top, &checkout_given, &yard, &shelf, &real_root]
            .iter()
            .any(|p| p.to_str().is_none())
        {
            return None;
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
        // Only record dirty overlays when a clean portable ancestor cast already exists.
        self.load_cast(&portable)?;
        Some(CastPlan {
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
            max_tracked_mtime_ns: None,
            pre_build_index_mtime: None,
            found: None,
            noop_sealed: false,
            dirty_paths: Vec::new(),
            dirty_mode: DirtyCastMode::DeferredRecord { ancestor_portable: portable },
            suppressed: false,
            cargo_env: env.to_vec(),
        })
    }

    /// Spawns a detached `__record-replay` job to record a dirty-overlay whole-tree cast
    /// from the foreground build's captured JSON listing (zero critical-path overhead).
    pub fn spawn_dirty_cast_recorder(
        &self,
        plan: &CastPlan,
        lister: &Lister,
        build_started: SystemTime,
        build_finished: SystemTime,
        captured_listing: &Path,
    ) -> Result<(), String> {
        let program = std::env::current_exe().map_err(|e| e.to_string())?;
        self.spawn_dirty_with_capture(&program, plan, lister, build_started, build_finished, captured_listing)
            .map(|_| ())
    }

    fn spawn_dirty_with_capture(
        &self,
        program: &Path,
        plan: &CastPlan,
        lister: &Lister,
        build_started: SystemTime,
        build_finished: SystemTime,
        captured: &Path,
    ) -> Result<Option<PathBuf>, String> {
        if plan.suppressed || !plan.can_record_dirty_cast() {
            return Ok(None);
        }
        let ancestor = plan.dirty_ancestor_portable();
        let seen = snapshot_shelf(&plan.shelf, plan.test_mode);
        let mut job = CastJob::from_plan(&self.real_root(), plan, lister, seen, build_finished)?;
        job.portable = ancestor;
        job.dirty_record = true;
        job.dirty_started_ns = Some(
            build_started
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
                .min(u64::MAX as u128) as u64,
        );
        let mut path = self.dock_flat_path("castjob").map_err(|e| e.to_string())?.into_os_string();
        path.push(".json");
        let path = PathBuf::from(path);
        let mut listing = portable_snap::ListingCopy::new(Some(captured), &path)?;
        job.captured_listing = listing.0.clone();
        let text = job.encode();
        let written = (|| {
            let mut file = mint_owner_file(&path)?;
            std::io::Write::write_all(&mut file, text.as_bytes())?;
            std::io::Write::flush(&mut file)
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&path);
            return Err(format!("the dirty recorder job cannot be written ({e})"));
        }
        let tracing = trace_on();
        let mut cmd = recorder_command(program, &path, &plan.cargo_env, tracing);
        match spawn_detached_pub(&mut cmd, tracing) {
            Ok(child) => {
                listing.0 = None;
                self.announce_dirty_cast(&ancestor, child.id(), &path);
                drop(child);
                trace(&cast_recorder_spawned(&job.yard));
                Ok(Some(path))
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                Err(format!("the dirty recorder cannot be started ({e})"))
            }
        }
    }

    /// Synchronous dirty-overlay cast recording (used when `WHIZZLER_REPLAY_SYNC=1` or in tests).
    pub fn record_dirty_cast_sync(
        &self,
        plan: &CastPlan,
        listing_bytes: &[u8],
        build_started: SystemTime,
        build_finished: SystemTime,
    ) -> CastRecording {
        let started = Instant::now();
        if plan.suppressed || !plan.can_record_dirty_cast() {
            let why = "dirty cast recording is not eligible".to_string();
            trace(&cast_not_recorded(&why));
            return CastRecording::NotRecorded(why);
        }
        let scene = plan.capture_scene();
        let seen = snapshot_shelf(&plan.shelf, plan.test_mode);
        let lookup = |name: &str| super::env_of(&plan.cargo_env, name);
        let done_ns = build_finished
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
            .min(u64::MAX as u128) as u64;
        let started_ns = build_started
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
            .min(u64::MAX as u128) as u64;
        let ancestor = plan.dirty_ancestor_portable();
        match self.record_dirty_listed(&scene, &ancestor, &seen, started_ns, done_ns, listing_bytes, &lookup) {
            Ok(artifacts) => {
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

    /// Detached worker entry point for `job.dirty_record == true`.
    pub(super) fn record_dirty_cast_from_job(
        &self,
        job: &CastJob,
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
    ) -> Result<usize, CaptureStop> {
        let scene = job.scene();
        if !std::fs::symlink_metadata(&scene.yard).is_ok_and(|m| m.is_dir())
            || !std::fs::symlink_metadata(&scene.shelf).is_ok_and(|m| m.is_dir())
        {
            return Err(CaptureStop::Aborted("outputs"));
        }
        let listing_path = job
            .captured_listing
            .as_deref()
            .ok_or_else(|| CaptureStop::NotRecorded("dirty cast requires captured foreground listing".into()))?;
        let listing = portable_snap::read_listing(listing_path)?;
        let started_ns = job.dirty_started_ns.unwrap_or(job.done_ns);
        self.record_dirty_listed(&scene, &job.portable, &job.seen, started_ns, job.done_ns, &listing, lookup)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dirty_listed(
        &self,
        base_scene: &CaptureScene,
        ancestor_portable: &HexKey,
        seen: &[ShelfFile],
        started_ns: u64,
        done_ns: u64,
        listing: &[u8],
        lookup: &(dyn Fn(&str) -> Option<OsString> + Sync),
    ) -> Result<usize, CaptureStop> {
        let build_started = UNIX_EPOCH + Duration::from_nanos(started_ns);
        let done = UNIX_EPOCH + Duration::from_nanos(done_ns);
        let overlay = timed("dirty overlay precheck", || {
            live_dirty_overlay(
                ancestor_portable,
                &base_scene.checkout_top,
                &base_scene.yard,
                &base_scene.head,
                Some(build_started),
            )
        })?;
        let listed = list_artifacts_for(listing, &base_scene.shelf, base_scene.test_mode)
            .map_err(CaptureStop::NotRecorded)?;
        let stamps = stamp_outputs_pub(&listed)?;
        if !dirty_outputs_match_snapshot(&listed, &stamps, seen) {
            return Err(CaptureStop::Aborted("outputs"));
        }
        // Library-only builds require the ancestor's portable `build/` tree with clean
        // workspace-member deps so external linkers find `-L dependency=<shelf>/build/*/*/out`.
        let only_libs = listed
            .iter()
            .all(|a| !a.executable && a.rel.ends_with(".rlib"));
        let ancestor_tree_dir = self.companion_tree_dir(ancestor_portable);
        let has_ancestor_trees = self.companion_trees_present(ancestor_portable)
            && super::seed_tree::ancestor_ws_deps_clean(&ancestor_tree_dir, &overlay.paths);
        if only_libs && !has_ancestor_trees {
            return Err(CaptureStop::NotRecorded(
                "ancestor portable build tree unavailable for library dirty cast".into(),
            ));
        }

        let dirty_scene = CaptureScene {
            portable: overlay.portable,
            bound: overlay.bound,
            needles: base_scene.needles.clone(),
            checkout_top: base_scene.checkout_top.clone(),
            tree_top: base_scene.tree_top.clone(),
            yard: base_scene.yard.clone(),
            shelf: base_scene.shelf.clone(),
            subcommand: base_scene.subcommand.clone(),
            test_mode: base_scene.test_mode,
            head: base_scene.head.clone(),
            head_tree: Default::default(),
        };
        let (gathered, stored, tree) = std::thread::scope(|scope| {
            let tree_h = scope.spawn(|| {
                tree_of(&dirty_scene.checkout_top, &dirty_scene.head)
                    .ok_or_else(|| CaptureStop::NotRecorded("the tree id cannot be read".into()))
            });
            let gather_h = scope.spawn(|| {
                timed("dirty gather inputs", || {
                    self.gather_for(&dirty_scene, &listed, listing, lookup, Some(done))
                })
            });
            let stored = timed("dirty store artifacts", || self.store_artifacts(&dirty_scene, &listed))?;
            timed("dirty verify objects", || self.stored_intact(&listed, &stamps, &stored))?;
            Ok::<_, CaptureStop>((
                super::join_phase(gather_h, "gather")?,
                stored,
                super::join_phase(tree_h, "tree")?,
            ))
        })?;

        // Re-verify HEAD, dirty overlay bytes, and outputs after hashing (TOCTOU-proof).
        let after = live_dirty_overlay(
            ancestor_portable,
            &dirty_scene.checkout_top,
            &dirty_scene.yard,
            &dirty_scene.head,
            Some(build_started),
        )?;
        if after.sig != overlay.sig || !outputs_still(&listed, &stamps) {
            return Err(CaptureStop::Aborted("tree"));
        }

        self.publish_dirty_cast(&dirty_scene, ancestor_portable, tree, gathered, stored, has_ancestor_trees)
    }

    fn publish_dirty_cast(
        &self,
        scene: &CaptureScene,
        ancestor_portable: &HexKey,
        tree: String,
        gathered: super::Gathered,
        stored: Stored,
        has_ancestor_trees: bool,
    ) -> Result<usize, CaptureStop> {
        let primary_rels: BTreeSet<String> = stored.artifacts.iter().map(|a| a.rel.clone()).collect();
        let stat_seeds = gathered.stat_seeds;
        let record = CastRecord {
            tree,
            artifacts: stored.artifacts,
            seen: gathered.seen,
            env: gathered.env,
            external: gathered.external,
        };
        let key = if stored.bound { scene.bound } else { scene.portable };
        let text = record.encode();
        if text.len() as u64 > super::codec::CAST_RECORD_LIMIT_BYTES {
            return Err(CaptureStop::NotRecorded("the record exceeds the size limit".into()));
        }
        let latch = self.try_latch(LatchKind::Cast, key.as_str()).map_err(|e| match e {
            DepotError::Busy => CaptureStop::NotRecorded("another process is writing this record".into()),
            other => CaptureStop::NotRecorded(other.to_string()),
        })?;
        self.ready_dir(&[AREA_CASTS, key.shard()])
            .map_err(|e| CaptureStop::NotRecorded(e.to_string()))?;
        let retired = self
            .prepare_companions(&key, scene, &primary_rels)
            .map_err(|e| CaptureStop::NotRecorded(e.to_string()))?;
        // Clone the ancestor's portable `build/` seed tree BEFORE publishing the cast record
        // so an immediately following fresh worktree sees both the cast and its `build/` tree.
        if has_ancestor_trees && !stored.bound {
            self.clone_ancestor_companion_trees(ancestor_portable, &key);
        }
        #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
        let record_digest = hash_of_bytes(text.as_bytes());
        #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
        timed("assemble dirty portable primary", || {
            self.record_portable_snapshot(scene, &key, &record, &record_digest)
        });
        let staging = self
            .dock_path("cast")
            .map_err(|e| CaptureStop::NotRecorded(e.to_string()))?;
        let dest = sharded_path(&self.base(), AREA_CASTS, &key);
        let staged = (|| {
            let mut file = mint_owner_file(&staging)?;
            std::io::Write::write_all(&mut file, text.as_bytes())?;
            std::io::Write::flush(&mut file)
        })();
        if let Err(e) = staged {
            let _ = std::fs::remove_file(&staging);
            return Err(CaptureStop::NotRecorded(format!("publish {}: {e}", dest.display())));
        }
        self.merge_cast_stat_cache(&key, stat_seeds);
        if let Err(e) = std::fs::rename(&staging, &dest) {
            let _ = std::fs::remove_file(&staging);
            return Err(CaptureStop::NotRecorded(format!("publish {}: {e}", dest.display())));
        }
        drop(retired);
        drop(latch);
        Ok(record.artifacts.len())
    }

    fn clone_ancestor_companion_trees(&self, ancestor_key: &HexKey, dst_key: &HexKey) {
        let src = self
            .base()
            .join(AREA_CAST_COMPANIONS)
            .join("trees")
            .join(ancestor_key.shard())
            .join(ancestor_key.as_str());
        if !std::fs::symlink_metadata(&src).is_ok_and(|m| m.is_dir()) {
            return;
        }
        let Ok(shard_dir) = self.ready_dir(&[AREA_CAST_COMPANIONS, "trees", dst_key.shard()]) else {
            return;
        };
        let dst = shard_dir.join(dst_key.as_str());
        let temp = shard_dir.join(format!(
            ".wz~{}.{}.{}",
            dst_key.as_str(),
            std::process::id(),
            crate::fsguard::next_seq()
        ));
        if super::seed_tree::clone_or_link_dir(&src, &temp, true).is_err() {
            let _ = erase_path(&temp);
            return;
        }
        if super::companion::swap_dir_into_place(&temp, &dst).is_err() {
            let _ = erase_path(&temp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn dirty_overlay_changes_key_on_content_and_rejects_mid_build_edit() {
        let dir = scratch_dir("dirty-overlay");
        let file = dir.join("src").join("lib.rs");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"v1").unwrap();
        let base = hash_of_bytes(b"base");
        let paths = vec!["src/lib.rs".to_string()];

        let ov1 = compute_dirty_overlay(&base, &dir, &paths, None).unwrap();
        std::fs::write(&file, b"v2").unwrap();
        let ov2 = compute_dirty_overlay(&base, &dir, &paths, None).unwrap();
        assert_ne!(ov1.sig, ov2.sig);
        assert_ne!(ov1.portable, ov2.portable);

        // Deleted tracked file gets a distinct digest from a regular file.
        std::fs::remove_file(&file).unwrap();
        let ov_del = compute_dirty_overlay(&base, &dir, &paths, None).unwrap();
        assert_ne!(ov_del.sig, ov2.sig);

        // Reject file modified after `max_mtime` (mid-build edit protection).
        std::fs::write(&file, b"v3").unwrap();
        let before = SystemTime::now().checked_sub(Duration::from_secs(60)).unwrap();
        assert!(compute_dirty_overlay(&base, &dir, &paths, Some(before)).is_none());
    }
}
