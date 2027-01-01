//! A detached recorder owns a private listing and advertises only its portable key.
//! The cold snapshot contains exactly the verified primary objects. Path expansion
//! happens after the clone, so identical records can share one tree across checkouts.

use std::fs;
use std::time::Duration;

use super::*;
use crate::layout::AREA_CAST_COMPANIONS;

const LISTING_CAP: u64 = 128 << 20;
const WAIT_LIMIT: Duration = Duration::from_secs(3);

pub(super) fn timed<T>(label: &str, work: impl FnOnce() -> T) -> T {
    if !trace_on() {
        return work();
    }
    let started = Instant::now();
    let result = work();
    say_cast_trace(&format!("{label} in {} ms", started.elapsed().as_millis()));
    result
}

pub(super) struct ListingCopy(pub(super) Option<PathBuf>);

impl ListingCopy {
    pub(super) fn new(source: Option<&Path>, job: &Path) -> Result<Self, String> {
        let Some(source) = source else { return Ok(Self(None)) };
        let path = job.with_extension("listing");
        let (input, meta) = open_regular_unfollowed(source).map_err(|e| e.to_string())?;
        if meta.len() > LISTING_CAP {
            return Err("captured listing too large".into());
        }
        let mut out = mint_owner_file(&path).map_err(|e| e.to_string())?;
        let guard = Self(Some(path));
        let count = std::io::copy(&mut input.take(LISTING_CAP + 1), &mut out).map_err(|e| e.to_string())?;
        if count != meta.len() {
            return Err("captured listing changed".into());
        }
        Ok(guard)
    }
}

impl Drop for ListingCopy {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

pub(super) fn read_listing(path: &Path) -> Result<Vec<u8>, CaptureStop> {
    let bytes = open_regular_unfollowed(path)
        .and_then(|(mut file, _)| read_capped(&mut file, LISTING_CAP))
        .map_err(|e| CaptureStop::NotRecorded(format!("captured listing: {e}")))?;
    let last = bytes.rsplit(|&b| b == b'\n').map(<[u8]>::trim_ascii).find(|s| !s.is_empty());
    if !last.and_then(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .is_some_and(|v| v["reason"] == "build-finished" && v["success"].as_bool() == Some(true))
    {
        return Err(CaptureStop::Aborted("incomplete foreground listing"));
    }
    Ok(bytes)
}

pub(super) struct Pending(PathBuf);

impl Pending {
    pub(super) fn from_path(path: PathBuf) -> Self {
        Self(path)
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    let Ok(pid) = i32::try_from(pid) else { return false };
    // SAFETY: signal zero only tests existence. Never query a process group.
    pid > 0 && unsafe { libc::kill(pid, 0) == 0 }
}

#[cfg(windows)]
fn alive(pid: u32) -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, timeout_ms: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    // SAFETY: request SYNCHRONIZE only and close the valid handle once.
    unsafe {
        let handle = OpenProcess(0x0010_0000, 0, pid);
        if handle.is_null() {
            return false;
        }
        let running = WaitForSingleObject(handle, 0) == 258; // WAIT_TIMEOUT
        CloseHandle(handle);
        running
    }
}

#[cfg(not(any(unix, windows)))]
fn alive(_: u32) -> bool {
    false
}

fn sealed_outputs(plan: &CastPlan) -> Result<Vec<(String, InodeStamp)>, CaptureStop> {
    let seal = read_noop_seal(&plan.shelf)
        .filter(|seal| {
            seal.bound == plan.bound && seal.head == plan.head && seal.subcommand == plan.subcommand
                && !seal.outputs.is_empty() && seal.artifacts == seal.outputs.len()
                && seal.outputs.iter().all(|(rel, _)| artifact_rel_is_safe(rel))
        })
        .ok_or(CaptureStop::Aborted("foreground seal"))?;
    Ok(seal.outputs)
}

/// Never use a later survey of the shelf as proof of what the build produced.
pub(super) fn sealed_snapshot(plan: &CastPlan) -> Result<Vec<recorder::ShelfFile>, CaptureStop> {
    sealed_outputs(plan)?.into_iter().map(|(rel, stamp)| {
        Ok(recorder::ShelfFile {
            rel,
            dev: stamp.dev,
            ino: stamp.ino,
            len: stamp.len,
            mod_ns: u64::try_from(stamp.mtime_ns).map_err(|_| CaptureStop::Aborted("outputs"))?,
            chg_ns: u64::try_from(stamp.ctime_ns).map_err(|_| CaptureStop::Aborted("outputs"))?,
        })
    }).collect()
}

pub(super) fn sealed_stamps(plan: &CastPlan, listed: &[ListedArtifact]) -> Result<Vec<InodeStamp>, CaptureStop> {
    let outputs = sealed_outputs(plan)?;
    // Both lists come from list_artifacts_for in relative path order. The
    // second listing can omit an output that has disappeared since sealing.
    if !outputs.iter().map(|(rel, _)| rel).eq(listed.iter().map(|item| &item.rel)) {
        return Err(CaptureStop::Aborted("outputs"));
    }
    let stamps: Vec<_> = outputs.into_iter().map(|(_, stamp)| stamp).collect();
    if !recorder::outputs_still(listed, &stamps) {
        return Err(CaptureStop::Aborted("outputs"));
    }
    Ok(stamps)
}

impl CaptureScene {
    // Share the immutable commit's tree ID with the recorder's publication step.
    pub(super) fn head_tree(&self) -> Option<&str> {
        self.head_tree.get_or_init(|| tree_of(&self.checkout_top, &self.head)).as_deref()
    }
}

impl Depot {
    pub(super) fn still_same_fast(&self, scene: &CaptureScene) -> Result<(), CaptureStop> {
        let place = discover(&scene.checkout_top).ok_or(CaptureStop::Aborted("HEAD"))?;
        if read_head(&place).as_deref() != Some(scene.head.as_str()) {
            return Err(CaptureStop::Aborted("HEAD"));
        }
        if !self.verify_reads() && let Some(tree) = scene.head_tree() {
            match index::check_index_cached(&self.base(), &place, &scene.yard, tree, false).verdict {
                index::IndexVerdict::Clean { .. } => return Ok(()),
                index::IndexVerdict::Never => return Err(CaptureStop::Aborted("tree")),
                index::IndexVerdict::Unknown => {}
            }
        }
        if status::tree_is_clean(&scene.checkout_top, &scene.yard) != Some(true) {
            return Err(CaptureStop::Aborted("tree"));
        }
        Ok(())
    }

    pub(super) fn warm_local_cast(&self, scene: &CaptureScene, record: &CastRecord, now: SystemTime) {
        timed("local no-op seal", || write_noop_seal_from_scene(scene, record));
        if !self.verify_reads() && let Some(place) = discover(&scene.checkout_top) {
            timed("prime index cache", || index::prepopulate_blob_cache(&self.base(), &place, now));
        }
    }

    /// The caller can unlink its foreground listing as soon as this returns.
    pub fn spawn_cast_recorder_with_listing(
        &self, plan: &CastPlan, lister: &Lister, build_finished: SystemTime, captured_listing: Option<&Path>,
    ) -> Result<(), String> {
        let program = std::env::current_exe().map_err(|e| e.to_string())?;
        self.spawn_with_capture(&program, plan, lister, build_finished, captured_listing).map(|_| ())
    }

    // One slot per PID so a busy recorder exiting cannot clear another producer.
    fn marker_path(&self, key: &HexKey, pid: u32) -> Option<PathBuf> {
        let dir = self.ready_dir(&[AREA_WZ, "cast-pending", key.as_str()]).ok()?;
        Some(dir.join(format!("{pid}.pid")))
    }

    pub(super) fn announce_cast(&self, key: &HexKey, pid: u32, job: &Path) {
        let Some(name) = job.file_name().and_then(OsStr::to_str) else { return };
        let Some(path) = self.marker_path(key, pid) else { return };
        let Ok(now) = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) else { return };
        let note = format!("{pid} {} {name}", now.as_millis());
        if swap_in_owner_note(&path, note.as_bytes()).is_ok() && !job.exists() {
            drop(Pending(path));
        }
    }

    pub(super) fn pending_cast(&self, key: &HexKey) -> Option<Pending> {
        self.marker_path(key, std::process::id()).map(Pending)
    }

    pub(super) fn live_marker(&self, path: &Path) -> Option<bool> {
        let (mut file, _) = open_regular_unfollowed(path).ok()?;
        let bytes = read_capped(&mut file, 256).ok()?;
        let mut fields = std::str::from_utf8(&bytes).ok()?.split_whitespace();
        let pid = fields.next()?.parse::<u32>().ok()?;
        let start = fields.next()?.parse::<u128>().ok()?;
        let job = fields.next()?;
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).ok()?.as_millis();
        Some(fields.next().is_none() && leaf_is_safe(job) && job.starts_with("castjob.")
            && now.checked_sub(start)? < 300_000 && alive(pid)
            && fs::symlink_metadata(self.base().join(AREA_DOCK).join(job)).is_ok_and(|m| m.is_file()))
    }

    pub(super) fn lookup_cast(&self, portable: &HexKey, bound: &HexKey, shelf: &Path) -> Option<FoundCast> {
        let load = || self.load_cast(portable).or_else(|| self.load_cast(bound));
        let found = load();
        if found.is_some() || !shelf_is_cold_for_dirty_seed(shelf) {
            return found;
        }
        let started = Instant::now();
        while started.elapsed() < WAIT_LIMIT {
            let active = self.seek_dir(&[AREA_WZ, "cast-pending", portable.as_str()]).ok().flatten()
                .and_then(|p| fs::read_dir(p).ok())
                .is_some_and(|mut entries| entries.any(|e| e.is_ok_and(|e| {
                    e.path().extension() == Some(OsStr::new("pid")) && self.live_marker(&e.path()) == Some(true)
                })));
            // Publication precedes marker removal. Retry even on the transition to absent.
            let found = load();
            if !active || found.is_some() {
                if trace_on() && started.elapsed() >= Duration::from_millis(10) {
                    say_cast_trace(&format!("waited {} ms for pending cast", started.elapsed().as_millis()));
                }
                return found;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        load()
    }
}

pub(super) fn trim_template(
    path: &Path, rel: String, rules: &[(String, &'static str)],
) -> Option<companion::CompanionText> {
    if !artifact_rel_is_safe(&rel) || !companion::is_trim_paths_sidecar(&rel) {
        return None;
    }
    let (mut file, _) = open_regular_unfollowed(path).ok()?;
    let bytes = read_capped(&mut file, 2 << 20).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?;
    let body = companion::template_json_text_checked(text, rules)?;
    if rules.iter().any(|(root, _)| body.contains(root)) {
        return None;
    }
    Some(companion::CompanionText { rel, kind: "json".into(), body })
}

pub(super) struct Retired(PathBuf);

impl Drop for Retired {
    fn drop(&mut self) {
        let _ = crate::fsguard::erase_path(&self.0);
    }
}

impl Depot {
    // Called with the writer latch. Displace the last generation before the primary
    // rename. Leave recursive deletion and hot-state capture until after that rename.
    pub(super) fn prepare_companions(
        &self, key: &HexKey, scene: &CaptureScene, primary: &BTreeSet<String>,
    ) -> Result<Option<Retired>, DepotError> {
        let mut early = companion::CompanionBundle {
            splices: Vec::new(), blobs: Vec::new(), texts: Vec::new(), pack_key: None, pack_items: Vec::new(),
        };
        let rules = companion::template_rules(scene);
        for rel in primary {
            let sidecar = format!("{rel}.trim-paths.json");
            if let Some(text) = trim_template(&scene.shelf.join(&sidecar), sidecar, &rules) {
                early.texts.push(text);
            }
        }
        let retired = if let Some(dir) = self.seek_dir(&[AREA_CAST_COMPANIONS, "trees", key.shard(), key.as_str()])? {
            let temp = self.dock_path("old-cast-trees")?;
            fs::rename(&dir, &temp).map_err(|e| DepotError::io("retire", &dir, e))?;
            Some(Retired(temp))
        } else {
            None
        };
        let dir = self.ready_dir(&[AREA_CAST_COMPANIONS, key.shard()])?;
        let dest = dir.join(key.as_str());
        swap_in_owner_note(&dest, &early.encode_packed()).map_err(|e| DepotError::io("publish", &dest, e))?;
        Ok(retired)
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(super) fn scene_plan(scene: &CaptureScene) -> CastPlan {
    CastPlan {
        portable: scene.portable, bound: scene.bound, checkout_top: scene.checkout_top.clone(),
        checkout_given: scene.checkout_top.clone(), tree_top: scene.tree_top.clone(),
        yard: scene.yard.clone(), shelf: scene.shelf.clone(), profile: String::new(),
        subcommand: scene.subcommand.clone(), test_mode: scene.test_mode, head: scene.head.clone(),
        git_dir: PathBuf::new(), common_dir: PathBuf::new(), max_tracked_mtime_ns: None,
        pre_build_index_mtime: None, found: None, noop_sealed: false, dirty_paths: Vec::new(),
        dirty_mode: Default::default(), suppressed: false, cargo_env: Vec::new(),
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn portable_snapshot_key(key: &HexKey, digest: &HexKey) -> HexKey {
    let mut hash = Sha256::new();
    hash.field("whizzler-portable-primary/k1");
    hash.field(key.as_str());
    hash.field(digest.as_str());
    HexKey::from_digest(&hash.finish())
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
impl Depot {
    pub(super) fn record_portable_snapshot(
        &self, scene: &CaptureScene, key: &HexKey, record: &CastRecord, digest: &HexKey,
    ) {
        // store_artifacts selected the bound key on any embedded checkout spelling.
        if *key == scene.portable && !self.verify_reads() && crate::cow::supports_dir_cow_pair(&self.base(), &scene.shelf) {
            let snap = portable_snapshot_key(key, digest);
            if self.assemble_snapshot(key, record, digest, snap, &[], None) {
                trace("portable primary CoW snapshot ready");
            }
        }
    }

    pub(super) fn restore_portable_snapshot(&self, plan: &CastPlan, found: &FoundCast) -> Result<bool, String> {
        if self.verify_reads() || found.key != plan.portable || plan.is_dirty_seed()
            || !matches!(fs::symlink_metadata(&plan.shelf), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
            || !crate::cow::supports_dir_cow_pair(&self.base(), &plan.shelf)
        {
            return Ok(false);
        }
        let snap = portable_snapshot_key(&found.key, &found.record_digest);
        if !self.snapshot_is_valid(&snap, &found.key, &found.record_digest) {
            return Ok(false);
        }
        // Do not attach trees in the interval between their installation and
        // the final manifest rename, or after a different writer won the key.
        let guard = self.try_latch(LatchKind::Cast, found.key.as_str()).ok();
        let manifest = self.companion_manifest_path(&found.key);
        let Some(bundle) = timed("decode portable companion", || {
            open_regular_unfollowed(&manifest)
                .and_then(|(mut f, _)| read_capped(&mut f, companion::COMPANION_LIMIT_BYTES))
                .ok().and_then(|bytes| companion::CompanionBundle::decode(&bytes))
        })
        else {
            return Ok(false);
        };
        // Never transplant scratch state or install fingerprints relying on omitted
        // dependencies. Standalone ABI and recipe bundles use their normal validator.
        let scratch = !bundle.splices.is_empty()
            || bundle.texts.iter().any(|t| matches!(t.kind.as_str(), "hot-state" | "fast-bin"))
            || bundle.blobs.iter().any(|b| b.rel.starts_with(".whizzler-delta/"))
            || bundle.pack_items.iter().any(|b| b.rel.starts_with(".whizzler-delta/"));
        if !scratch && (!bundle.blobs.is_empty() || bundle.pack_key.is_some()
            || bundle.texts.iter().any(|t| !companion::is_trim_paths_sidecar(&t.rel)))
        {
            return Ok(false);
        }
        self.check_cast_env(plan, &found.record)?;
        let (tally, _) = timed("portable inputs", || {
            self.check_cast_inputs_with_max_mtime(plan, &found.key, &found.record, false)
        })?;
        if trace_on() {
            say_cast_trace(&format!("portable inputs ({} seen, {} external, {} stat hits, {} hashed)",
                found.record.seen.len(), found.record.external.len(), tally.stat_hits, tally.hashed));
        }
        let Some(parent) = plan.shelf.parent() else { return Ok(false) };
        if parent != plan.yard && parent.parent() != Some(plan.yard.as_path()) {
            return Ok(false);
        }
        for dir in [plan.yard.as_path(), parent] {
            match fs::symlink_metadata(dir) {
                Ok(m) if m.is_dir() => continue,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    if fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                }
                _ => {}
            }
            return Err(cast_refused_symlink(&dir.to_string_lossy()));
        }
        let (src, _) = self.snapshot_paths(&snap);
        if timed("clone portable primary", || crate::cow::clone_dir_or_fail(&src, &plan.shelf)).is_err() {
            return Ok(false);
        }
        for item in &found.record.artifacts {
            let path = companion::ensure_safe_parent_dirs(&plan.shelf, &item.rel)?;
            if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() == item.size)
                || !refresh_mtime(&path).unwrap_or(false)
            {
                return Err(cast_refused_object(item.key.as_str()));
            }
        }
        if !scratch && guard.is_some() && self.companion_trees_present(&found.key)
            && self.load_cast(&found.key).is_some_and(|current| current.record_digest == found.record_digest)
        {
            // Fingerprints and templated build units are portable. Incremental
            // sessions stay with their checkout even when there is no hot state.
            timed("restore portable companion trees", || {
                self.restore_companion_trees_into(&found.key, plan, &plan.shelf, false);
            });
        }
        for text in bundle.texts {
            if artifact_rel_is_safe(&text.rel) && companion::is_trim_paths_sidecar(&text.rel)
                && let Some(doc) = companion::expand_json_value(&text.body, plan)
            {
                let dst = companion::ensure_safe_parent_dirs(&plan.shelf, &text.rel)?;
                companion::write_atomic_bytes(&dst, doc.to_string().as_bytes()).map_err(|e| e.to_string())?;
            }
        }
        trace("portable primary CoW snapshot restored");
        Ok(true)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use super::super::fixture::scene;

    #[test]
    fn captured_listing_is_private_complete_and_stamp_checked() {
        for (fresh, changed) in [(false, false), (true, false), (false, true)] {
            let s = scene("captured-build");
            let plan = s.plan().unwrap();
            let listing = String::from_utf8(s.fake_build(plan.shelf(), b"app")).unwrap()
                .replace("\"compiler-artifact\"", &format!("\"compiler-artifact\",\"fresh\":{fresh}"));
            let source = s.scratch.join("shared");
            fs::write(&source, &listing).unwrap();
            let lister = Lister {
                program: s.scratch.join("must-not-run"), cwd: s.repo.clone(),
                args: vec![], base_env: vec![], env: vec![],
            };
            let done = SystemTime::now() + Duration::from_secs(3);
            s.depot.seal_captured_noop(&plan, listing.as_bytes(), done, done).unwrap();
            let path = s.depot.spawn_with_capture(Path::new("/usr/bin/true"), &plan, &lister, done, Some(&source))
                .unwrap().unwrap();
            let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            value.as_object_mut().unwrap().remove("captured_listing");
            assert!(recorder::CastJob::decode(value.to_string().as_bytes()).unwrap().captured_listing.is_none());
            let private = path.with_extension("listing");
            assert_eq!(fs::read_to_string(&private).unwrap(), listing);
            if changed {
                fs::write(plan.shelf().join("app"), b"modified").unwrap();
            }
            assert_eq!(run_cast_recorder(path.as_os_str()), 0);
            assert_eq!(s.depot.load_cast(&plan.portable).is_some(), !changed);
            assert!(!private.exists());
            assert_eq!(fs::read_to_string(&source).unwrap(), listing);
            fs::write(&source, br#"{"reason":"build-finished","success":false}"#).unwrap();
            assert!(read_listing(&source).is_err());
        }
    }

    #[test]
    fn captured_recorders_reject_replaced_or_missing_sealed_outputs() {
        for missing in [false, true] {
            let s = scene("sealed-output-race");
            let plan = s.plan().unwrap();
            let shelf = plan.shelf();
            let _ = s.fake_build(shelf, b"app");
            let app = shelf.join("app");
            let other = shelf.join("other");
            fs::write(&other, b"other").unwrap();
            fs::copy(shelf.join("app.d"), shelf.join("other.d")).unwrap();
            let artifact = serde_json::json!({
                "reason": "compiler-artifact", "package_id": "app", "fresh": false,
                "manifest_path": s.repo.join("Cargo.toml"), "filenames": [app, other],
            });
            let listing = format!("{artifact}\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
            let source = s.scratch.join("listing");
            fs::write(&source, &listing).unwrap();
            let lister = Lister {
                program: s.scratch.join("must-not-run"), cwd: s.repo.clone(),
                args: vec![], base_env: vec![], env: vec![],
            };
            let done = SystemTime::now() + Duration::from_secs(3);
            let spawn = || s.depot.spawn_with_capture(Path::new("/usr/bin/true"), &plan, &lister, done, Some(&source));
            assert!(spawn().is_err());
            let names = s.depot.seal_captured_noop(&plan, listing.as_bytes(), done, done).unwrap();
            let original = sealed_snapshot(&plan).ok().unwrap();
            if missing {
                fs::remove_file(&app).unwrap();
            } else {
                let replacement = shelf.join("new-app");
                fs::write(&replacement, b"bad").unwrap();
                crate::fsguard::set_mtime_unfollowed(&replacement, fs::metadata(&app).unwrap().modified().unwrap()).unwrap();
                fs::rename(&replacement, &app).unwrap();
            }
            let path = spawn().unwrap().unwrap();
            let job = recorder::CastJob::decode(&fs::read(&path).unwrap()).unwrap();
            assert_eq!(job.seen, original);
            assert_eq!(run_cast_recorder(path.as_os_str()), 0);
            assert!(matches!(
                s.depot.record_cast_with_env_names(&plan, listing.as_bytes(), Some(&names)),
                CastRecording::NotRecorded(_)
            ));
            assert!(s.depot.load_cast(&plan.portable).is_none());
            assert!(s.depot.load_cast(&plan.bound).is_none());
        }
    }

    #[test]
    fn restored_artifact_must_match_the_record_before_sealing() {
        let s = scene("seal-restored-artifact");
        let plan = s.plan().unwrap();
        let listing = s.fake_build(plan.shelf(), b"old");
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { .. }));
        let found = s.depot.load_cast(&plan.portable).unwrap();
        let app = plan.shelf().join("app");
        plan.discard_noop_seal();
        fs::remove_file(&app).unwrap();
        s.depot.restore_cast(&plan, &found.key, &found.record).unwrap();
        write_noop_seal_from_record(&plan, &found.record);
        assert_eq!(verify_noop_seal(&plan), Some(1));

        let replacement = plan.shelf().join("replacement");
        fs::write(&replacement, b"new").unwrap();
        fs::rename(replacement, app).unwrap();
        write_noop_seal_from_record(&plan, &found.record);
        assert!(!plan.shelf().join(NOOP_SEAL_LEAF).exists());
    }

    fn refs_watch_build() -> (fixture::Scene, CastPlan, String) {
        let mut s = scene("cast-watch-refs");
        s.words.push("--offline".into());
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let _ = s.fake_build(shelf, b"app");
        let build = shelf.join("build/app-1");
        fs::write(build.join("output"), b"cargo:rerun-if-changed=.git/refs\n").unwrap();
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app", "manifest_path": s.repo.join("Cargo.toml"),
            "filenames": [shelf.join("app")], "fresh": false,
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": build.join("out"),
        });
        let listing = format!("{artifact}\n{script}\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
        (s, plan, listing)
    }

    #[test]
    fn captured_recorders_reject_refs_changed_after_foreground_seal() {
        check_refs_watch_race(false);
    }

    #[test]
    fn captured_recorders_reject_dropped_refs_watch_after_foreground_seal() {
        check_refs_watch_race(true);
    }

    fn check_refs_watch_race(drop_watch: bool) {
        let (s, plan, listing) = refs_watch_build();
        let done = SystemTime::now() + Duration::from_secs(5);
        let names = s.depot.seal_captured_noop(&plan, listing.as_bytes(), done, done).unwrap();
        let (pending, how) = s.depot.plan_inner(&s.request(&s.env)).unwrap();
        assert!(pending.holds_noop_seal() && !pending.holds_record());
        assert!(matches!(how, Cleanliness::ByIndex { .. }));

        let source = s.scratch.join("listing");
        fs::write(&source, &listing).unwrap();
        let lister = Lister {
            program: s.scratch.join("must-not-run"), cwd: s.repo.clone(),
            args: vec![], base_env: vec![], env: vec![],
        };
        let seen = sealed_snapshot(&plan).ok().unwrap();
        let mut job = recorder::CastJob::from_plan(&s.depot.real_root(), &plan, &lister, seen, done).unwrap();
        job.captured_listing = Some(source);
        if drop_watch {
            fs::write(plan.shelf().join("build/app-1/output"), b"").unwrap();
        }
        fs::write(s.repo.join(".git/refs/tags/example"), format!("{}\n", plan.head)).unwrap();
        assert!(matches!(
            s.depot.record_job(&job, &|name| env_of(&s.env, name)),
            Err(CaptureStop::Aborted("inputs"))
        ));
        assert!(s.depot.load_cast(&plan.portable).is_none());
        assert!(s.depot.load_cast(&plan.bound).is_none());
        assert!(matches!(
            s.depot.record_cast_with_env_names(&plan, listing.as_bytes(), Some(&names)),
            CastRecording::NotRecorded(why) if why == "inputs changed"
        ));
        assert!(s.depot.load_cast(&plan.portable).is_none());
        assert!(s.depot.load_cast(&plan.bound).is_none());
    }

    #[test]
    fn checkout_script_watch_invalidates_both_seal_and_cast() {
        let (s, plan, listing) = refs_watch_build();
        let shelf = plan.shelf();
        let done = SystemTime::now() + Duration::from_secs(3);
        let names = s.depot.seal_captured_noop(&plan, listing.as_bytes(), done, done).unwrap();
        assert!(matches!(
            s.depot.record_cast_with_env_names(&plan, listing.as_bytes(), Some(&names)),
            CastRecording::Recorded { .. }
        ));
        assert_eq!(verify_noop_seal(&plan), Some(1));

        fs::write(s.repo.join(".git/refs/tags/example"), format!("{}\n", plan.head)).unwrap();
        let again = s.plan().unwrap();
        assert!(again.holds_noop_seal() && again.holds_record());
        assert_eq!(verify_noop_seal(&again), None);
        fs::remove_file(shelf.join("app")).unwrap();
        assert!(matches!(s.depot.try_cast(&again, Instant::now(), true), CastTry::NotRestored));
        assert!(!shelf.join("app").exists());
    }

    #[test]
    fn warm_index_distinguishes_edits_from_possible_git_conversions() {
        use index::IndexVerdict::{Never, Unknown};

        let s = scene("warm-index-edits");
        let place = discover(&s.repo).unwrap();
        let tree = tree_of(&s.repo, &read_head(&place).unwrap()).unwrap();
        let yard = s.repo.join("target");
        let check = || index::check_index_cached(&s.depot.base(), &place, &yard, &tree, false);
        let file = s.repo.join("src/main.rs");
        let attrs = place.common_dir.join("info/attributes");
        fs::create_dir_all(attrs.parent().unwrap()).unwrap();
        fs::write(&attrs, b"*.rs text eol=lf\n").unwrap();
        fs::write(&file, b"fn main() {}\r\n").unwrap();
        assert_eq!(check().warm_verdict(&s.repo), Unknown);

        fs::write(&file, b"fn edit() {}\n").unwrap();
        assert_eq!(check().warm_verdict(&s.repo), Never);
        fs::write(&attrs, b"*.rs filter=custom\n").unwrap();
        assert_eq!(check().warm_verdict(&s.repo), Unknown);
        fs::remove_file(file).unwrap();
        assert_eq!(check().verdict, Never);
    }

    #[test]
    fn fine_index_time_does_not_trust_equal_or_mismatched_stamps() {
        use std::os::unix::fs::MetadataExt;

        let s = scene("index-ns");
        let stat = index_plat::stat_entry(&s.repo.join("Cargo.toml")).unwrap();
        let m = &stat.meta;
        let mut row = index::StagedRow {
            ctime_s: m.ctime() as u32, ctime_ns: m.ctime_nsec() as u32,
            mtime_s: m.mtime() as u32, mtime_ns: m.mtime_nsec() as u32,
            ino: m.ino() as u32, mode: 0o100644, uid: m.uid(), gid: m.gid(),
            size: m.len() as u32, id: &[1; 20], name: Cow::Borrowed(b"Cargo.toml"),
        };
        let ns = stat.stamp.mtime_ns;
        assert!(!inputs::index_stat_matches(&stat, &row, ns, false));
        let next_second = (ns.div_euclid(1_000_000_000) + 1) * 1_000_000_000;
        let same_second = next_second - 1;
        let precise = cfg!(target_os = "macos") && m.mtime_nsec() > 0 && m.ctime_nsec() > 0
            && ns < same_second && stat.stamp.ctime_ns < same_second;
        assert_eq!(inputs::index_stat_matches(&stat, &row, same_second, false), precise);
        assert!(!inputs::index_stat_matches(&stat, &row, same_second, true));
        assert!(inputs::index_stat_matches(&stat, &row, next_second, false));
        row.ino ^= 1;
        assert!(!inputs::index_stat_matches(&stat, &row, next_second, false));
    }

    #[test]
    fn pending_wait_tracks_only_the_matching_live_recorder() {
        let s = scene("pending-key");
        let plan = s.plan().unwrap();
        let listing = s.fake_build(plan.shelf(), b"app");
        let job = s.depot.dock_flat_path("castjob").unwrap();
        fs::write(&job, b"job").unwrap();
        let pid = std::process::id();
        s.depot.announce_cast(&plan.portable, pid, &job);
        let slot = s.depot.marker_path(&plan.portable, pid).unwrap();
        assert_eq!(s.depot.live_marker(&slot), Some(true));
        let cold = s.scratch.join("cold");
        let other = crate::hexkey::hash_of_bytes(b"other");
        let start = Instant::now();
        assert!(s.depot.lookup_cast(&other, &plan.bound, &cold).is_none());
        assert!(start.elapsed() < Duration::from_secs(1));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(25));
                assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { .. }));
            });
            assert!(s.depot.lookup_cast(&plan.portable, &plan.bound, &cold).is_some());
        });
        assert!(!slot.exists());
        s.depot.announce_cast(&other, 0, &job);
        assert_eq!(s.depot.live_marker(&s.depot.marker_path(&other, 0).unwrap()), Some(false));
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn portable_clone_omits_scratch_and_expands_trim_paths() {
        check_portable_clone(true, false);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn portable_clone_omits_incremental_without_hot_state() {
        check_portable_clone(false, false);
        check_portable_clone(false, true);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn check_portable_clone(hot: bool, legacy: bool) {
        use super::super::fixture::{git, FakeFacts};

        let s = scene("portable-primary");
        let plan = s.plan().unwrap();
        let listing = s.fake_build(plan.shelf(), b"clean");
        if !crate::cow::supports_dir_cow_pair(&s.depot.base(), plan.shelf()) {
            return;
        }
        let trim = serde_json::json!({"root": plan.checkout_top}).to_string();
        crate::testkit::sow_files(plan.shelf(), &[
            ("app.trim-paths.json", trim.as_bytes()),
            ("incremental/stray", b"bound"),
        ]);
        if hot {
            crate::testkit::sow_files(plan.shelf(), &[
                (".whizzler-delta/hot-state.json", b"{}"),
                (".wz-splice/tmp/stray", b"scratch"),
            ]);
        }
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { .. }));
        if !hot {
            assert!(!plan.shelf().join(".whizzler-delta/hot-state.json").exists());
            let trees = s.depot.base().join(AREA_CAST_COMPANIONS).join("trees")
                .join(plan.portable.shard()).join(plan.portable.as_str());
            assert!(trees.join("incremental/stray").is_file());
            if legacy {
                fs::remove_file(trees.join("tree-mtimes.bin")).unwrap();
            }
        }
        let wt = s.scratch.join("wt2");
        git(&s.repo, &["worktree", "add", "--detach", wt.to_str().unwrap(), "HEAD"]);
        let facts = FakeFacts { top: wt.clone(), moves: false };
        let replay = s.depot.plan_cast(&CastRequest { cwd: &wt, facts: &facts, ..s.request(&s.env) }).unwrap();
        let found = replay.found.as_ref().unwrap();
        assert_eq!(found.key, plan.portable);
        assert_ne!(replay.bound, plan.bound);
        let snap = portable_snapshot_key(&found.key, &found.record_digest);
        let (dir, _) = s.depot.snapshot_paths(&snap);
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
        assert!(matches!(s.depot.try_cast(&replay, Instant::now(), true), CastTry::Restored { hot_state_restored: false, .. }));
        assert_eq!(fs::read(replay.shelf().join("app")).unwrap(), b"clean");
        assert!(!replay.shelf().join("incremental/stray").exists());
        assert!(!replay.shelf().join(NOOP_SEAL_LEAF).exists());
        for name in [".whizzler-delta", ".wz-splice", "incremental"] {
            assert!(!replay.shelf().join(name).exists());
        }
        let restored: serde_json::Value = serde_json::from_slice(&fs::read(replay.shelf().join("app.trim-paths.json")).unwrap()).unwrap();
        assert_eq!(restored["root"], replay.checkout_top.to_str().unwrap());

        // The second replay uses the ordinary restore path into an existing shelf.
        fs::remove_file(replay.shelf().join("app")).unwrap();
        let again = s.depot.plan_cast(&CastRequest { cwd: &wt, facts: &facts, ..s.request(&s.env) }).unwrap();
        assert!(matches!(s.depot.try_cast(&again, Instant::now(), true), CastTry::Restored { .. }));
        assert_eq!(fs::read(again.shelf().join("app")).unwrap(), b"clean");
        assert!(!again.shelf().join("incremental/stray").exists());

        if !hot {
            fs::remove_dir_all(plan.shelf().join("incremental")).unwrap();
            fs::remove_file(plan.shelf().join("app")).unwrap();
            let local = s.plan().unwrap();
            assert!(matches!(s.depot.try_cast(&local, Instant::now(), true), CastTry::Restored { .. }));
            assert_eq!(fs::read(local.shelf().join("incremental/stray")).unwrap(), b"bound");
        }
    }
}
