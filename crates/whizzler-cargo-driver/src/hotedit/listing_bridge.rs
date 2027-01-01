//! Reuse the foreground Cargo stream without racing a second Cargo process.
use super::{
    BuildPlan, CompileAsk, Ctx, GearRole, HotCue, HotGear, HotState, Path, PathBuf, Recipe,
    ShapedRequest, SpliceTicket, TrackedUnit, cargo_wants_structured_output, list_gears,
    note_build_with_listing, paths_match, prepare_note_build, same_inode, schedule_note_build, uplift_path,
};
use super::recipe::{SourceStamp, meta_changed_at_or_after};
use serde_json::Value;
use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, fs, time::SystemTime};
use whizzler_depot::{ListedUnit, ScriptWatch, UnitRole};

/// The caller owns the file. An unavailable capture is a miss, never a relist.
pub(crate) fn record_hot_state_from_captured_listing(
    ctx: &Ctx, plan: &BuildPlan, cue: &HotCue, captured_listing: Option<&Path>,
) -> bool {
    let Some(prepared) = prepare_note_build(plan, cue) else { return false };
    let Some(bytes) = captured_listing.and_then(|p| fs::read(p).ok()) else { return false };
    note_build_with_listing(ctx, plan, cue, prepared, &bytes, None)
}

/// Takes ownership of a private capture. The detached job embeds the bytes, so
/// even a late worker never needs the foreground session directory.
#[cfg(test)]
pub(crate) fn note_build_async_with_listing(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue, path: &Path) {
    schedule_note_build(ctx, plan, cue, Some(path));
    let _ = fs::remove_file(path);
}

/// Legacy path for commands for which the front end cannot capture JSON.
pub fn note_build_async(ctx: &Ctx, plan: &BuildPlan, cue: &HotCue) {
    schedule_note_build(ctx, plan, cue, None);
}

pub(super) fn job_listing<'a>(job: &'a Value, ctx: &Ctx, plan: &BuildPlan) -> Option<Cow<'a, [u8]>> {
    let bytes = match job.get("listing") {
        Some(Value::String(text)) => Cow::Borrowed(text.as_bytes()),
        None | Some(Value::Null) => Cow::Owned(list_gears(ctx, plan)?),
        _ => return None,
    };
    complete(&bytes).then_some(bytes)
}

/// Unlike a no-op listing, a successful foreground build can have fresh=false.
/// Reject torn streams before the depot's best-effort JSON readers skip a unit.
pub(super) fn complete(bytes: &[u8]) -> bool {
    let mut finished = false;
    let mut executable = false;
    for line in bytes.split(|&b| b == b'\n').map(<[u8]>::trim_ascii).filter(|l| !l.is_empty()) {
        if finished { return false; }
        let Ok(row) = serde_json::from_slice::<Value>(line) else { return false };
        match row["reason"].as_str() {
            Some("build-finished") => {
                if row["success"].as_bool() != Some(true) { return false; }
                finished = true;
            }
            Some("compiler-artifact") => {
                let Some(id) = row["package_id"].as_str() else { return false };
                if id.starts_with("path+") {
                    if !row["manifest_path"].is_string() || !row["target"]["kind"].is_array() {
                        return false;
                    }
                    executable |= row["executable"].is_string();
                }
            }
            Some(_) => {}
            None => return false,
        }
    }
    finished && executable
}

/// The old linker diagnostics still apply to a graft onto that linked image.
/// Source diagnostics can become stale on edit, so leave those builds to Cargo.
pub(super) fn link_warnings(plan: &BuildPlan, listing: &[u8]) -> Option<Vec<HotGear>> {
    let mut warnings = Vec::new();
    let mut pending = BTreeMap::new();
    let finder = memchr::memmem::Finder::new(b"compiler-message");
    for line in listing.split(|&b| b == b'\n').filter(|l| finder.find(l).is_some()) {
        let row: Value = serde_json::from_slice(line).ok()?;
        if row["reason"] != "compiler-message" { continue; }
        if cargo_wants_structured_output(&plan.cargo_words) {
            return None;
        }
        let unit = (row["package_id"].as_str().map(str::to_owned), row["target"].to_string());
        let msg = &row["message"];
        super::diagnostics::link_warning(msg, pending.entry(unit).or_default())?;
        let rendered = msg["rendered"].as_str().filter(|s| !s.trim().is_empty())?;
        warnings.push(link_gear(rendered.to_owned()));
    }
    Some(warnings)
}

fn link_gear(name: String) -> HotGear {
    HotGear { role: GearRole::LinkWarning, name, inputs: Vec::new(), outputs: Vec::new() }
}

// Compare the original linker text even if Cargo rendered it with color.
fn warning_key(rendered: &str) -> String {
    let mut plain = String::new();
    let mut chars = rendered.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.next_if_eq(&'[').is_some() {
            for end in chars.by_ref() {
                if ('@'..='~').contains(&end) {
                    break;
                }
            }
        } else {
            plain.push(c);
        }
    }
    let text = plain.trim();
    text.strip_prefix("warning: linker stderr:").unwrap_or(text).trim().to_owned()
}

/// Called only after all executables have been published.
pub(super) fn merge_link_warnings(gears: &mut Vec<HotGear>, warnings: Vec<String>) {
    if warnings.is_empty() {
        return;
    }
    let mut seen: BTreeSet<_> = gears.iter().filter(|g| g.role == GearRole::LinkWarning)
        .map(|g| warning_key(&g.name)).collect();
    for warning in warnings {
        if seen.insert(warning_key(&warning)) {
            gears.push(link_gear(warning));
        }
    }
}

pub(super) fn replay_link_warnings(state: &HotState) {
    for gear in state.gears.iter().filter(|g| g.role == GearRole::LinkWarning) {
        eprintln!("{}", gear.name.trim_end_matches('\n'));
    }
}

// Cargo can unlink the output before calling the wrapper. Only a missing archive
// can use the backup. The daemon verifies its size and BLAKE3 against the ABI.
pub(super) fn rlib_matches(rlib: &Path, stamp: &str) -> bool {
    if stamp == "missing" {
        return false;
    }
    match fs::symlink_metadata(rlib) {
        Ok(meta) => meta.is_file() && super::image::rlib_identity(rlib) == stamp,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => super::sidecar(rlib, "whizzler-base-rlib").is_file(),
        Err(_) => false,
    }
}

pub(super) fn metadata_matches(rlib: &Path, recipe: &Recipe) -> bool {
    let rmeta = rlib.with_extension("rmeta");
    let base = super::sidecar(rlib, "whizzler-base-rmeta");
    match &recipe.metadata_copy {
        Some((original, copy)) => {
            (rmeta.is_file() && super::image::rlib_identity(&rmeta) == *original)
                || whizzler_depot::artifact_stamp_if_file(&base).as_ref() == Some(copy)
        }
        None => false,
    }
}

/// Cryptographically verifies a staged baseline archive copy against the recorded
/// `.whizzler-abi` artifact digest before `settle_delta_hit` swaps it into place.
/// Opens `.whizzler-abi` once and validates `abi_stamp` on that same file descriptor
/// to prevent a path-swap race between stamp verification and reading the digest.
pub(super) fn verify_rlib_copy_against_abi(artifact: &Path, candidate: &Path, abi_stamp: &str) -> bool {
    use std::io::Read;
    let abi = super::sidecar(artifact, "whizzler-abi");
    let Ok(mut abi_file) = fs::File::open(&abi) else { return false };
    let stamp_matches = |file: &fs::File| -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(meta) = file.metadata() else { return false };
            if !meta.is_file() { return false; }
            format!("{} {} {} {}.{}", meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec()) == abi_stamp
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            whizzler_depot::artifact_stamp_if_file(&abi).as_deref() == Some(abi_stamp)
        }
    };
    if !stamp_matches(&abi_file) {
        return false;
    }
    let mut raw = Vec::new();
    if abi_file.read_to_end(&mut raw).is_err() || !stamp_matches(&abi_file) {
        return false;
    }
    let Ok(doc) = serde_json::from_slice::<Value>(&raw) else { return false };
    let Some([entry]) = doc.get("artifacts").and_then(Value::as_array).map(Vec::as_slice) else {
        return false;
    };
    let Some(want_size) = entry.get("size").and_then(Value::as_u64) else { return false };
    let Some(want_hash) = entry.get("blake3").and_then(Value::as_str) else { return false };
    let Ok(mut file) = fs::File::open(candidate) else { return false };
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut size = 0u64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                size = size.saturating_add(n as u64);
            }
            Err(_) => return false,
        }
    }
    size == want_size && hasher.finalize().to_hex().as_str() == want_hash
}

pub(super) struct RlibChanges {
    files: Vec<PathBuf>,
    abi_stamp: String,
    rlib_stamp: String,
}

/// Reuse the baseline validation pass for pruning. An error invalidates the
/// baseline, while Ok(None) leaves normal unpruned compilation available.
pub(super) fn check_rlib_inputs(unit: &TrackedUnit, shaped: &ShapedRequest) -> Result<Option<RlibChanges>, ()> {
    let started = crate::session::epoch_micros();
    let abi = super::sidecar(&unit.artifact, "whizzler-abi");
    let Some(stamp) = whizzler_depot::artifact_stamp_if_file(&abi) else { return Ok(None) };
    let recipe = Recipe::read(&super::recipe_path(&unit.artifact)).ok_or(())?;
    if recipe.exe || !paths_match(&recipe.rlib, &unit.artifact) || stamp != recipe.abi_stamp
        || !rlib_matches(&unit.artifact, &recipe.rlib_stamp)
        || (unit.line.emits.iter().any(|e| e == "metadata")
            && (recipe.metadata_copy.is_some() || !unit.artifact.is_file())
            && !metadata_matches(&unit.artifact, &recipe))
        || !super::recipe::extern_stamps_match(&unit.line, &recipe)
    {
        return Err(());
    }
    let changed = super::recipe_changed_and_check(&recipe, &shaped.args, &shaped.env);
    super::clock_inputs(&recipe.krate, started);
    let files = changed?;
    if files.is_empty() {
        return Ok(None);
    }
    if super::splice_skip_matches(&unit.artifact, &files) {
        return Err(());
    }
    if !unit.line.only_rlib() || unit.line.test_harness {
        return Ok(None);
    }
    Ok(Some(RlibChanges { files, abi_stamp: recipe.abi_stamp, rlib_stamp: recipe.rlib_stamp }))
}

pub(crate) fn rlib_changed_files_for_prune(ask: &CompileAsk<'_>, shaped: &ShapedRequest) -> Vec<PathBuf> {
    let (Some(artifact), Some(changes)) = (&shaped.delta_rlib, &shaped.rlib_changes) else {
        return Vec::new();
    };
    if !ask.prune_untouched || !ask.changed_files.is_empty()
        || changes.files.iter().any(|p| p.extension().is_none_or(|e| e != "rs"))
        || whizzler_depot::artifact_stamp_if_file(&super::sidecar(artifact, "whizzler-abi")).as_ref() != Some(&changes.abi_stamp)
        || !rlib_matches(artifact, &changes.rlib_stamp)
    {
        return Vec::new();
    }
    changes.files.clone()
}

pub(super) fn unit_dep_info(
    unit: &ListedUnit, role: GearRole, recipes: &[Recipe], bins: &[SpliceTicket], setup: &str,
) -> Option<PathBuf> {
    if let Some(path) = &unit.dep_info {
        return Some(path.clone());
    }
    if unit.role == UnitRole::BuildScript {
        return script_dep_info(unit);
    }
    if role != GearRole::Bin { return None; }
    let exe = unit.executable.as_deref()?;
    recipes.iter().find(|r| {
        r.exe && r.setup_print == setup && bins.iter().any(|b| {
            b.setup == setup && paths_match(&b.output, &r.rlib)
                && uplift_path(b).is_some_and(|u| paths_match(&u, exe))
        })
    }).or_else(|| recipes.iter().find(|r| r.exe && r.setup_print == setup && paths_match(&r.rlib, exe)))
        .and_then(|r| r.depinfo.clone())
}

// Cargo can list the build-script-build hard link, while rustc named the
// original build_script_build[-<hash>]. Bind the .d to that exact executable.
fn script_dep_info(unit: &ListedUnit) -> Option<PathBuf> {
    let stem = unit.name.replace('-', "_");
    if !stem.starts_with("build_script_") || Path::new(&stem).file_name()?.to_str()? != stem {
        return None;
    }
    for alias in &unit.filenames {
        let dir = alias.parent()?;
        let folder = if dir.ends_with("out") { dir.parent()? } else { dir };
        let hash = folder.file_name()?.to_str()?.rsplit('-').next()?;
        for candidate in [stem.clone(), format!("{stem}-{hash}")] {
            let original = dir.join(format!("{candidate}{}", std::env::consts::EXE_SUFFIX));
            let dep = dir.join(format!("{candidate}.d"));
            if dep.is_file() && same_inode(alias, &original) {
                return Some(dep);
            }
        }
    }
    None
}

// Cargo can watch directories outside the checkout. Pin both the directory
// entries (in-place writes) and their parents (additions and removals).
pub(super) fn watch_paths(
    watches: &[ScriptWatch], outside: &impl Fn(&Path) -> bool,
) -> Option<BTreeSet<PathBuf>> {
    let mut pins = BTreeSet::new();
    let mut dirs = Vec::new();
    for path in watches.iter().filter_map(|w| w.watched.as_ref()).flatten() {
        if !pins.insert(path.clone()) { continue; }
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.is_dir() => dirs.push(path.clone()),
            Ok(meta) if meta.is_file() => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            _ => return None,
        }
    }
    while let Some(dir) = dirs.pop() {
        if outside(&dir) { continue; }
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            let kind = entry.file_type().ok()?;
            let path = entry.path();
            if !kind.is_dir() && !kind.is_file() { return None; }
            if pins.insert(path.clone()) && kind.is_dir() {
                dirs.push(path);
            }
        }
    }
    Some(pins)
}

/// For a missing watch, deletion would change the closest existing parent.
/// Save absence only when that directory also predates the build.
fn watched_stamp(path: &Path, started: SystemTime) -> Option<Option<SourceStamp>> {
    for candidate in path.ancestors() {
        let meta = match fs::symlink_metadata(candidate) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        if (!meta.is_file() && !meta.is_dir()) || meta_changed_at_or_after(candidate, &meta, started) {
            return None;
        }
        if candidate != path {
            return meta.is_dir().then_some(None);
        }
        let fields = super::stat_path_with_meta(path, &meta, meta.modified().ok()?)?;
        let (len, mod_ns, dev, ino, ctime_ns) = fields;
        let content_hash = if meta.is_file() {
            // The depot opens without following symlinks or blocking on a FIFO.
            let (hash, size) = whizzler_depot::digest_file(path).ok()?;
            let after = fs::symlink_metadata(path).ok()?;
            if !after.is_file() || size != len || meta_changed_at_or_after(path, &after, started)
                || super::stat_path_with_meta(path, &after, after.modified().ok()?)? != fields
            {
                return None;
            }
            Some(hash.digest())
        } else {
            None
        };
        return Some(Some(SourceStamp { len, mod_ns, dev, ino, ctime_ns, content_hash }));
    }
    None
}

pub(super) fn pin_inputs(
    paths: Vec<PathBuf>, watched: BTreeSet<PathBuf>, started: SystemTime,
) -> Option<Vec<(PathBuf, Option<SourceStamp>)>> {
    let mut pins = BTreeMap::new();
    for path in watched {
        let stamp = watched_stamp(&path, started)?;
        pins.insert(path, stamp);
    }
    for path in paths {
        pins.entry(path).or_insert_with_key(|p| SourceStamp::of(p));
    }
    Some(pins.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::{child::ConductorEnv, knobs::Knobs, names};
    use crate::hotedit::{modweb, preflight, state, write_pending_marker};
    use crate::pool::berth::artifact_stamp;
    use crate::splice::image::{ImageDir, ImageLinks, keep_snapshot, sidecar};
    use serde_json::json;
    use std::time::Duration;

    fn library(root: &Path, name: &str) -> Recipe {
        let deps = root.join("target/debug/deps");
        let rlib = deps.join(format!("lib{name}.rlib"));
        let rmeta = rlib.with_extension("rmeta");
        let abi = sidecar(&rlib, "whizzler-abi");
        let src = root.join(format!("{name}.rs"));
        fs::create_dir_all(&deps).unwrap();
        fs::create_dir_all(abi.parent().unwrap()).unwrap();
        fs::write(&src, "pub fn value() -> u32 { 1 }").unwrap();
        fs::write(&rlib, b"archive").unwrap();
        fs::write(&rmeta, b"metadata").unwrap();
        let abi_json = serde_json::json!({
            "artifacts": [{
                "path": rlib.to_string_lossy(),
                "size": 7u64,
                "blake3": blake3::hash(b"archive").to_hex().as_str(),
            }]
        });
        fs::write(&abi, abi_json.to_string()).unwrap();
        fs::write(sidecar(&rlib, modweb::INPUTS_SUFFIX), modweb::sealed(&[&src], &[])).unwrap();
        crate::hotedit::copy_baseline_outputs(&rlib, None).unwrap();
        Recipe {
            rlib: rlib.clone(), cwd: root.into(), krate: name.into(), exe: false,
            rustc: "rustc".into(), depinfo: None, pkg_home: None, tree_top: None, setup_print: String::new(),
            argv: vec!["--crate-name".into(), name.into(), "--crate-type=rlib".into(), format!("{name}.rs"),
                "--emit=metadata,link".into(), "--out-dir=target/debug/deps".into()],
            rlib_stamp: artifact_stamp(&rlib), abi_stamp: artifact_stamp(&abi),
            metadata_copy: Some((artifact_stamp(&rmeta), artifact_stamp(&sidecar(&rlib, "whizzler-base-rmeta")))),
            base_stamps: [(src.clone(), SourceStamp::of(&src).unwrap())].into(),
            macro_hashes: Default::default(), extern_stamps: Default::default(), extern_digests: Default::default(), envs: vec![], env_deps: vec![],
        }
    }

    #[test]
    fn cargo_unlinked_rlib_keeps_direct_delta_and_pruning() {
        use crate::hotedit::{rlib_has_valid_delta_baseline, settle_delta_hit, shape_request};
        use crate::rustcwrap::invocation::read_rustc_line;

        let root = crate::chores::burrow::scratch_den("unlinked-rlib");
        let recipe = library(&root, "gear");
        let mut env = ConductorEnv::from_text_pairs(&[(names::TC_HOST, "aarch64-apple-darwin")]);
        env.set(names::TREE_TOP, root.as_os_str());
        env.set(names::TREE_YARD, root.join("target").as_os_str());
        env.set(names::CARGO_MANIFEST_DIR, root.as_os_str());
        let depot = CompileAsk {
            args: &recipe.argv, env: &env, cwd: &root, rustc: Path::new("rustc"), engine_id: "whizzler-v2:test",
            plugin: Path::new("plugin"), affinity: "gear", delta_rlib: None, changed_files: &[], prune_untouched: true,
        };
        let rlib = &recipe.rlib;
        let rmeta = rlib.with_extension("rmeta");
        let src = root.join("gear.rs");
        recipe.write().unwrap();
        let mut args = recipe.argv.clone();
        args.push("-Cincremental=inc".into());
        let line = read_rustc_line(args.clone()).unwrap();
        let valid = || rlib_has_valid_delta_baseline(&line, &root);
        let warm = CompileAsk { args: &args, ..depot };
        fs::write(&src, "pub fn value() -> u32 { 222 }").unwrap();
        fs::remove_file(rlib).unwrap();
        fs::remove_file(&rmeta).unwrap();
        let backup = sidecar(rlib, "whizzler-base-rlib");
        fs::remove_file(&backup).unwrap();
        assert!(!valid(), "neither archive exists");
        fs::write(backup, b"archive").unwrap();
        assert!(valid());
        let shaped = shape_request(&warm);
        assert_eq!(shaped.delta_rlib.as_ref(), Some(rlib));
        assert_eq!(rlib_changed_files_for_prune(&warm, &shaped), [src]);
        fs::write(&rmeta, b"stale").unwrap();
        assert!(valid(), "a verified metadata copy can replace a stale output");
        assert!(settle_delta_hit(rlib, &args, &env));
        assert_eq!(fs::read(&rmeta).unwrap(), b"metadata");
        assert!(valid(), "restored identities match");
        // Replacing the backup archive before settlement must fail closed.
        fs::remove_file(rlib).unwrap();
        fs::write(sidecar(rlib, "whizzler-base-rlib"), b"tampered").unwrap();
        assert!(!settle_delta_hit(rlib, &args, &env), "tampered backup must be rejected");
        // Re-seed clean baseline to test stale metadata rejection and cleanup.
        let mut recipe2 = library(&root, "gear");
        recipe2.write().unwrap();
        fs::remove_file(&rmeta).unwrap();
        crate::hotedit::copy_baseline_outputs(rlib, None).unwrap();
        assert!(!sidecar(rlib, "whizzler-base-rmeta").exists(), "stale metadata backup must be removed");
        fs::write(sidecar(rlib, "whizzler-base-rmeta"), b"stale backup").unwrap();
        recipe2.metadata_copy = None;
        recipe2.write().unwrap();
        assert!(!valid(), "metadata_copy=None must reject an unvalidated backup");
        let recipe = library(&root, "gear");
        recipe.write().unwrap();
        fs::write(rlib, b"different archive").unwrap();
        assert!(!valid(), "a present replacement cannot use the backup");
        fs::remove_file(rlib).unwrap();
        fs::write(sidecar(rlib, "whizzler-base-rmeta"), b"truncated copy").unwrap();
        assert!(valid(), "the restored metadata is still current");
        fs::remove_file(&rmeta).unwrap();
        assert!(!valid());
        assert!(shape_request(&warm).rlib_changes.is_none());
        assert_eq!(shape_request(&depot).delta_rlib.as_ref(), Some(rlib), "a warm depot miss seeds the next baseline");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn refused_batch_drops_only_successful_writers() {
        use crate::hotedit::{DirtyCrate, finish_delta_batch, splice_skip_matches};
        use crate::splice::image::delta_sidecars;

        let root = crate::chores::burrow::scratch_den("refused-delta-batch");
        let dirty = ["earlier", "refused", "later"].map(|name| {
            let recipe = library(&root, name);
            let paths = delta_sidecars(&recipe.rlib);
            fs::write(paths.object, name).unwrap();
            fs::write(paths.roots, "_Rbody").unwrap();
            DirtyCrate { recipe, files: vec![root.join(format!("{name}.rs"))] }
        });
        let results = vec![Ok(vec![]), Err("refusal".into()), Ok(vec![])];
        assert_eq!(finish_delta_batch(&dirty, results), Err("refusal".into()));
        let saved = delta_sidecars(&dirty[1].recipe.rlib);
        assert_eq!(fs::read_to_string(saved.object).unwrap(), "refused");
        assert_eq!(fs::read_to_string(saved.roots).unwrap(), "_Rbody");
        assert!(splice_skip_matches(&dirty[1].recipe.rlib, &dirty[1].files));
        for i in [0, 2] {
            let discarded = delta_sidecars(&dirty[i].recipe.rlib);
            assert!(!discarded.object.exists() && !discarded.roots.exists());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn successive_rlib_edits_prune_against_the_original_full_compile() {
        use crate::chores::burrow::{plant_files, scratch_den};
        use crate::hotedit::{note_served_unit, recipe_path, shape_request};
        use crate::pool::ServedUnit;
        use crate::seams::UnitFacts;

        let root = scratch_den("prune-rlib");
        let yard = root.join("target");
        let deps = yard.join("debug/deps");
        let rlib = deps.join("libnsh_core-1.rlib");
        let depinfo = deps.join("nsh_core-1.d");
        let src = root.join("src/byte_size.rs");
        let abi = sidecar(&rlib, "whizzler-abi");
        plant_files(&root, &[
            ("src/lib.rs", b"mod byte_size;"),
            ("src/byte_size.rs", b"pub fn size() -> u32 { 0 }"),
            ("target/debug/deps/libnsh_core-1.rlib", b"rlib"),
            ("target/debug/deps/nsh_core-1.d", b"libnsh_core-1.rlib: src/lib.rs src/byte_size.rs\n"),
        ]);
        let mut env = ConductorEnv::from_text_pairs(&[
            (names::TC_HOST, "aarch64-apple-darwin"), (names::TREE_FRESH, "1"),
        ]);
        env.set(names::TREE_TOP, root.as_os_str());
        env.set(names::TREE_YARD, yard.as_os_str());
        env.set(names::CARGO_MANIFEST_DIR, root.as_os_str());
        let args = [
            "--crate-name", "nsh_core", "--crate-type", "lib", "src/lib.rs",
            "--emit=dep-info,link", "-Cextra-filename=-1", "--out-dir", "target/debug/deps",
        ].map(String::from);
        let cold = CompileAsk {
            args: &args, env: &env, cwd: &root, rustc: Path::new("rustc"), engine_id: "whizzler-v2:test",
            plugin: Path::new("plugin"), affinity: "nsh_core", delta_rlib: None,
            changed_files: &[], prune_untouched: true,
        };
        let shaped = shape_request(&cold);
        assert_eq!(shaped.delta_rlib.as_ref(), Some(&rlib));
        fs::create_dir_all(abi.parent().unwrap()).unwrap();
        fs::write(&abi, "abi").unwrap();
        fs::write(sidecar(&rlib, modweb::INPUTS_SUFFIX), modweb::sealed(&[&root.join("src/lib.rs"), &src], &[])).unwrap();
        let facts = UnitFacts {
            rlib: Some(&rlib), depinfo: Some(&depinfo), depinfo_text: None, cwd: &root, rustc: cold.rustc,
            args: &args, env: &env, pkg_home: Some(&root), tree_top: Some(&root), setup_print: "cfg",
            crate_name: "nsh_core", yields_exe: false, outputs: &[],
        };
        let served = |delta_hit| Some(ServedUnit {
            delta_rlib: Some(rlib.clone()), delta_hit, exit: 0, started: SystemTime::now() + Duration::from_secs(5),
        });
        note_served_unit(&facts, served(false));
        let recipe = recipe_path(&rlib);
        let baseline = Recipe::read(&recipe).unwrap().base_stamps;
        assert!(baseline.contains_key(&src));

        let mut warm_env = env.clone();
        warm_env.remove(names::TREE_FRESH);
        let mut warm_args = args.to_vec();
        warm_args.push("-Cincremental=inc".into());
        let warm = CompileAsk { args: &warm_args, env: &warm_env, ..cold };
        let changes = || rlib_changed_files_for_prune(&warm, &shape_request(&warm));
        assert!(changes().is_empty());
        for value in [11, 222] {
            fs::write(&src, format!("pub fn size() -> u32 {{ {value} }}")).unwrap();
            assert_eq!(changes(), std::slice::from_ref(&src));
            note_served_unit(&facts, served(true));
            assert_eq!(Recipe::read(&recipe).unwrap().base_stamps, baseline);
        }
        // The files can also change between shaping and constructing the pool order.
        let pending = shape_request(&warm);
        let changes = || rlib_changed_files_for_prune(&warm, &pending);
        let saved = abi.with_extension("saved");
        fs::rename(&abi, &saved).unwrap();
        assert!(changes().is_empty());
        fs::write(&abi, "different ABI").unwrap();
        assert!(changes().is_empty());
        fs::remove_file(&abi).unwrap();
        fs::rename(saved, &abi).unwrap();
        fs::write(&rlib, "different rlib").unwrap();
        assert!(changes().is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn capture_requires_successful_completion() {
        let artifact = json!({"reason":"compiler-artifact", "package_id":"path+file:///app",
            "manifest_path":"/app/Cargo.toml", "target":{"kind":["bin"]}, "executable":"/app/target/debug/app"});
        let done = json!({"reason":"build-finished","success":true});
        let failed = json!({"reason":"build-finished","success":false});
        assert!(!complete(artifact.to_string().as_bytes()));
        assert!(!complete(format!("{artifact}\n{failed}\n").as_bytes()));
        assert!(!complete(format!("{artifact}\n{{\n{done}").as_bytes()));
        assert!(!complete(format!("{artifact}\n{done}\n{artifact}").as_bytes()));
        assert!(complete(format!("{artifact}\n{done}\n").as_bytes()));
    }

    #[test]
    fn watched_files_directories_and_absences_must_predate_the_build() {
        let root = std::env::temp_dir().join(format!("wz-refs-{}", crate::session::mint_token_hex()));
        let refs = root.join(".git/refs");
        let tags = refs.join("tags");
        let tag = tags.join("example");
        let absent = root.join(".git/missing/packed-refs");
        fs::create_dir_all(&tags).unwrap();
        fs::write(&tag, "old").unwrap();
        let watches = [ScriptWatch {
            package_dir: root.clone(), out_dir: root.join("out"), env_names: vec![],
            watched: Some(vec![refs, absent.clone()]),
        }];
        let paths = watch_paths(&watches, &|_| false).unwrap();
        assert!(paths.contains(&tag) && paths.contains(&tags));
        let started = SystemTime::now() + Duration::from_secs(60);
        let pins = pin_inputs(vec![], paths.clone(), started).unwrap();
        assert!(pins.contains(&(absent.clone(), None)));
        let changed = |p: &Path| fs::metadata(p).unwrap().modified().unwrap();
        assert!(watched_stamp(&tags, changed(&tags)).is_none());
        assert!(watched_stamp(&absent, changed(&root.join(".git"))).is_none());
        fs::write(&tag, "new").unwrap();
        fs::File::options().write(true).open(&tag).unwrap().set_modified(started + Duration::from_secs(5)).unwrap();
        assert!(pin_inputs(vec![tag], paths, started).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn external_watch_rejects_in_place_writes_during_the_build() {
        let root = crate::chores::burrow::scratch_den("external-watch");
        crate::chores::burrow::plant_files(&root, &[
            ("app/target/build/output", b"cargo:rerun-if-changed=../shared\n"),
            ("shared/version", b"v1"),
        ]);
        let app = root.join("app");
        let yard = app.join("target");
        let artifact = json!({"reason":"compiler-artifact","package_id":"app","manifest_path":app.join("Cargo.toml")});
        let script = json!({"reason":"build-script-executed","package_id":"app","out_dir":yard.join("build/out")});
        let watches = whizzler_depot::script_watches(format!("{artifact}\n{script}\n").as_bytes()).unwrap();
        let shared = root.join("shared");
        let version = shared.join("version");
        let started = SystemTime::now() + Duration::from_secs(60);
        let paths = || watch_paths(&watches, &|p| p.starts_with(&yard)).unwrap();
        assert!(paths().contains(&version));
        assert!(pin_inputs(vec![], paths(), started).is_some());
        let before = fs::metadata(&shared).unwrap().modified().unwrap();
        fs::write(&version, "v2").unwrap();
        fs::File::options().write(true).open(&version).unwrap().set_modified(started + Duration::from_secs(5)).unwrap();
        assert_eq!(fs::metadata(&shared).unwrap().modified().unwrap(), before);
        assert!(pin_inputs(vec![], paths(), started).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn directory_watches_refuse_symlinks_and_sockets() {
        use std::os::unix::{fs::symlink, net::UnixListener};
        let root = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "watch-types");
        let watch = |path: &Path| ScriptWatch {
            package_dir: root.clone(), out_dir: root.join("out"), env_names: vec![],
            watched: Some(vec![path.to_path_buf()]),
        };
        let link = root.join("loop");
        symlink(&root, &link).unwrap();
        assert!(watch_paths(&[watch(&link)], &|_| false).is_none());
        assert!(watch_paths(&[watch(&root)], &|_| false).is_none());
        fs::remove_file(link).unwrap();
        let _socket = UnixListener::bind(root.join("socket")).unwrap();
        assert!(watch_paths(&[watch(&root)], &|_| false).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_captured_linker_warning_is_replayed_only_once() {
        let mut gears = vec![link_gear("\x1b[33mwarning\x1b[0m: linker stderr: ld: warning: x\n".into())];
        merge_link_warnings(&mut gears, vec!["ld: warning: x".into(), "clang: warning: y".into()]);
        assert_eq!(gears.len(), 2);
        assert_eq!(gears[1].name, "clang: warning: y");
    }

    #[test]
    fn captured_offline_build_reaches_splice_preflight_and_pins_nested_refs() {
        let root = std::env::temp_dir().join(format!("wz-note-{}", crate::session::mint_token_hex()));
        let yard = root.join("target");
        let shelf = yard.join("debug");
        let delta = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
        let script = shelf.join("build/cli-abcd");
        let run = shelf.join("build/cli-ef01");
        for dir in [root.join("src"), root.join(".git/refs/heads"), script.clone(), run.join("out"), shelf.join("deps"), delta.clone()] {
            fs::create_dir_all(dir).unwrap();
        }
        let main = root.join("src/main.rs");
        let branch = root.join(".git/refs/heads/main");
        fs::write(&main, "fn stale() -> bool { false }\nfn main() {}").unwrap();
        fs::write(&branch, "one").unwrap();
        fs::write(root.join("Cargo.toml"), "[package]\nname='cli'\nedition='2024'\n").unwrap();
        fs::write(root.join("build.rs"), "fn main() {}").unwrap();
        let suffix = std::env::consts::EXE_SUFFIX;
        let original = script.join(format!("build_script_build-abcd{suffix}"));
        let alias = script.join(format!("build-script-build{suffix}"));
        fs::write(&original, "script").unwrap();
        fs::hard_link(&original, &alias).unwrap();
        fs::write(script.join("build_script_build-abcd.d"), "script: build.rs\n").unwrap();
        fs::write(run.join("output"), "cargo:rerun-if-changed=.git/refs\ncargo:rerun-if-changed=.git/packed-refs\n").unwrap();
        let exe = shelf.join(format!("deps/tool-12{suffix}"));
        let uplift = shelf.join(format!("tool{suffix}"));
        fs::write(&exe, "image").unwrap();
        fs::hard_link(&exe, &uplift).unwrap();
        fs::write(shelf.join("tool.d"), "tool: src/main.rs .git/packed-refs\n").unwrap();
        let abi = sidecar(&exe, "whizzler-abi");
        fs::write(&abi, "abi").unwrap();
        fs::write(sidecar(&exe, modweb::INPUTS_SUFFIX), modweb::sealed(&[&main], &[])).unwrap();
        Recipe {
            exe: true, krate: "tool".into(), cwd: root.clone(), rustc: "rustc".into(),
            rlib: exe.clone(), rlib_stamp: artifact_stamp(&exe), abi_stamp: artifact_stamp(&abi),
            depinfo: None, pkg_home: Some(root.clone()), tree_top: Some(root.clone()), setup_print: "cfg".into(),
            argv: vec![], envs: vec![], env_deps: vec![], metadata_copy: None,
            base_stamps: [(main.clone(), SourceStamp::of(&main).unwrap())].into(),
            macro_hashes: Default::default(), extern_stamps: Default::default(), extern_digests: Default::default(),
        }.write().unwrap();
        let dir = ImageDir::of(&exe);
        keep_snapshot(&dir, &exe, ImageLinks {
            output: exe.clone(), statics: "s".into(), objects: vec![], rlibs: vec![],
            cold_compile: false, snap_stamp: String::new(),
        }).unwrap();
        SpliceTicket {
            output: exe.clone(), target: Some("tool".into()), setup: "cfg".into(), stamp: artifact_stamp(&exe),
            prev_bin: dir.snap, prep_bin: None, rlibs: vec![],
        }.write().unwrap();

        let ctx = Ctx {
            voice: crate::voice::Voice::for_stderr(), knobs: Knobs::default(), home: root.join("home"),
            cwd: root.clone(), self_exe: root.join("no-driver"), toolchain_arg: None,
        };
        let mut env = ConductorEnv::seeded_with([]);
        env.set(names::TREE_TOP, root.as_os_str());
        let plan = BuildPlan {
            ctx_cwd: root.clone(), cargo: root.join("no-cargo"), rustc: "rustc".into(),
            toolchain: String::new(), compiler_banner: String::new(), host: "aarch64-apple-darwin".into(),
            targets: vec![], profile: "dev".into(), yard, shelf, yard_is_scratch: false, setup_print: "cfg".into(),
            engine_id: "whizzler-v2:test".into(), plugin: Some(root.join("plugin")), nightly_ok: true,
            cargo_words: vec!["build".into(), "--offline".into(), "-p".into(), "cli".into()],
            subcommand: "build".into(), env, depot: Some(whizzler_depot::Depot::at(root.join("depot"))),
        };
        let cue = HotCue { shape: Some("shape".into()), started: SystemTime::now() + Duration::from_secs(5) };
        let id = "path+file:///cli#0.1.0";
        let rows = [
            json!({"reason":"compiler-artifact","package_id":id,"manifest_path":root.join("Cargo.toml"),
                "target":{"kind":["custom-build"],"name":"build-script-build"},"filenames":[alias],"fresh":true}),
            json!({"reason":"build-script-executed","package_id":id,"out_dir":run.join("out")}),
            json!({"reason":"compiler-message","message":{"level":"warning","spans":[],
                "message":"linker stderr: ld: __eh_frame section too large","rendered":"warning: linker stderr: ld: __eh_frame section too large\n"}}),
            json!({"reason":"compiler-artifact","package_id":id,"manifest_path":root.join("Cargo.toml"),
                "target":{"kind":["bin"],"name":"tool","edition":"2024"},"filenames":[uplift],"executable":uplift,"fresh":false}),
            json!({"reason":"build-finished","success":true}),
        ];
        let listing = rows.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
        let capture = root.join("capture.jsonl");
        fs::write(&capture, &listing).unwrap();
        let pending = state::hot_state_pending_file_for(&delta, false);
        write_pending_marker(&pending, "old", std::process::id()).unwrap();
        assert!(record_hot_state_from_captured_listing(&ctx, &plan, &cue, Some(&capture)));
        assert!(!pending.exists());
        let saved = HotState::read(&delta).unwrap();
        assert!(saved.gears.iter().any(|g| g.role == GearRole::LinkWarning));
        assert_eq!(saved.first_pinned_change(), None);
        assert!(job_listing(&json!({"listing":listing}), &ctx, &plan).is_some());
        assert!(job_listing(&json!({"listing":"broken"}), &ctx, &plan).is_none());
        assert!(link_warnings(&plan, listing.replace("linker stderr:", "unused:").as_bytes()).is_none());
        assert!(link_warnings(&plan, listing.replace("\"warning\"", "\"error\"").as_bytes()).is_none());
        let warning = &rows[2];
        let mut summary = warning.clone();
        summary["message"]["message"] = json!("1 warning emitted");
        summary["message"]["rendered"] = json!("warning: 1 warning emitted\n");
        let accepts = |row: &Value| link_warnings(&plan, format!("{warning}\n{row}").as_bytes()).is_some();
        assert!(accepts(&summary));
        summary["package_id"] = json!("other");
        assert!(!accepts(&summary));
        let mut source = warning.clone();
        source["message"]["spans"] = json!([{"file_name":"src/main.rs"}]);
        assert!(!accepts(&source));
        source["message"]["spans"] = json!([]);
        source["message"]["code"] = json!({"code":"unused_variables"});
        assert!(!accepts(&source));
        note_build_async_with_listing(&ctx, &plan, &cue, &capture);
        assert!(!capture.exists());
        fs::write(&main, "fn stale() -> bool { true }\nfn main() {}").unwrap();
        let ready = preflight(&ctx, &plan, &cue, &delta).unwrap();
        assert_eq!(ready.dirty[0].files, [main]);
        assert_eq!(ready.affected[0].uplift, uplift);
        fs::write(&branch, "another commit").unwrap();
        assert_eq!(saved.first_pinned_change(), Some(branch.as_path()));
        assert!(!record_hot_state_from_captured_listing(&ctx, &plan, &cue, Some(&capture)));
        assert!(HotState::read(&delta).is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
