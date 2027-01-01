//! The patch directory of one executable (D5): `<P>/.wz-splice/<16 hex>/` holding the
//! snapshot (`image.snap`), the link manifest (`image.links`) and the prepared base
//! (`image.prepared`, plus the patcher's `.prepared.symidx` / `.prepared.src`), and the
//! `fast-bins/<bin>.json` record the plugin reads.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use wz_runtime::conductor::driver_contract::delta_dir_for;
use wz_runtime::conductor::sha256::hex_of;

use crate::pool::berth::artifact_stamp;

pub const SPLICE_DIR: &str = ".wz-splice";
const SNAP_LEAF: &str = "image.snap";
const LINKS_LEAF: &str = "image.links";
const PENDING_LINKS_LEAF: &str = "image.links.pending";
const SNAP_LOCK_LEAF: &str = "image.snap.lock";
const PREPARED_LEAF: &str = "image.prepared";
const MAP_LEAF: &str = "image.snap.map";
const STRAYED_LEAF: &str = "image.strayed";
pub const FAST_BINS_DIR: &str = "fast-bins";
const LINKS_FORMAT: u64 = 1;

/// The profile output directory an artifact belongs to (`<P>`).
pub fn shelf_of(artifact: &Path) -> PathBuf {
    delta_dir_for(artifact).parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
}

/// The files of one executable's patch directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageDir {
    pub dir: PathBuf,
    pub snap: PathBuf,
    pub links: PathBuf,
    pub prepared: PathBuf,
    pub map: PathBuf,
    /// Present while the published executable carries the executable's own recompiled
    /// objects patched over the snapshot: the snapshot no longer matches the crate's
    /// fast-edit baseline, so fast edit must not patch it until the next real link.
    pub strayed: PathBuf,
}

impl ImageDir {
    /// The patch directory of `output` (made absolute against the current directory).
    pub fn of(output: &Path) -> ImageDir {
        let output = absolute(output);
        let tag = &hex_of(output.as_os_str().as_encoded_bytes())[..16];
        let dir = shelf_of(&output).join(SPLICE_DIR).join(tag);
        ImageDir {
            snap: dir.join(SNAP_LEAF),
            links: dir.join(LINKS_LEAF),
            prepared: dir.join(PREPARED_LEAF),
            map: dir.join(MAP_LEAF),
            strayed: dir.join(STRAYED_LEAF),
            dir,
        }
    }

    pub fn symidx(&self) -> PathBuf {
        self.prepared.with_extension("prepared.symidx")
    }

    pub fn pending_links(&self) -> PathBuf {
        self.dir.join(PENDING_LINKS_LEAF)
    }

    pub fn snap_lock(&self) -> PathBuf {
        self.dir.join(SNAP_LOCK_LEAF)
    }

    /// Removes the snapshot and the manifest (the pair goes together).
    pub fn forget(&self) {
        let pending = self.pending_links();
        let _lock = pending.exists().then(|| {
            std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(self.snap_lock())
                .ok()
                .inspect(|f| {
                    let _ = f.lock();
                })
        });
        let _ = std::fs::remove_file(&pending);
        let _ = std::fs::remove_file(&self.links);
        let _ = std::fs::remove_file(&self.snap);
        let _ = std::fs::remove_file(&self.strayed);
    }

    /// Whether the published executable strayed from the snapshot (see [`ImageDir::strayed`]).
    pub fn has_strayed(&self) -> bool {
        self.strayed.exists()
    }

    /// Records whether the patch just published carried the executable's own objects.
    pub fn note_strayed(&self, strayed: bool) {
        if strayed {
            let _ = std::fs::write(&self.strayed, b"");
        } else {
            let _ = std::fs::remove_file(&self.strayed);
        }
    }
}

pub fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf())
    }
}

/// One rlib as linked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedRlib {
    pub path: PathBuf,
    pub stamp: String,
    pub digest: Option<whizzler_depot::HexKey>,
}

impl LinkedRlib {
    pub fn capture(path: PathBuf) -> Self {
        let stamp = rlib_identity(&path);
        let digest = crate::rustcwrap::wzid::read_wzid(&path).map(|id| id.sha);
        Self { path, stamp, digest }
    }

    // Cargo can replace a transitive dependency with identical depot bytes.
    // Only accept the full archive digest, never an interface-only match.
    pub fn is_current(&self) -> bool {
        rlib_identity(&self.path) == self.stamp || self.digest.as_ref().is_some_and(|expected| {
            crate::rustcwrap::wzid::read_wzid(&self.path).is_some_and(|id| &id.sha == expected)
        })
    }

    pub fn matches(&self, other: &Self) -> bool {
        self.path == other.path && (self.stamp == other.stamp
            || (self.digest.is_some() && self.digest == other.digest))
    }
}

/// The link manifest (`image.links`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLinks {
    pub output: PathBuf,
    pub statics: String,
    pub objects: Vec<(String, String)>,
    pub rlibs: Vec<LinkedRlib>,
    /// The executable's own crate was compiled without Cargo incremental.
    pub cold_compile: bool,
    pub snap_stamp: String,
}

impl ImageLinks {
    pub fn render(&self) -> String {
        let objects: Vec<Value> = self.objects.iter().map(|(k, sha)| json!({"path": k, "sha": sha})).collect();
        let rlibs: Vec<Value> = self.rlibs.iter().map(|r| json!({
            "path": r.path.to_string_lossy(),
            "stamp": r.stamp,
            "digest": r.digest.as_ref().map(|key| key.as_str()),
        })).collect();
        json!({
            "links": LINKS_FORMAT,
            "output": self.output.to_string_lossy(),
            "statics": self.statics,
            "objects": objects,
            "rlibs": rlibs,
            "cold_compile": self.cold_compile,
            "snap_stamp": self.snap_stamp,
        })
        .to_string()
    }

    pub fn parse(text: &str) -> Option<ImageLinks> {
        let v: Value = serde_json::from_str(text).ok()?;
        (v.get("links")?.as_u64()? == LINKS_FORMAT).then_some(())?;
        let objects = v
            .get("objects")?
            .as_array()?
            .iter()
            .map(|o| Some((o.get("path")?.as_str()?.to_string(), o.get("sha")?.as_str()?.to_string())))
            .collect::<Option<Vec<_>>>()?;
        let rlibs = v
            .get("rlibs")?
            .as_array()?
            .iter()
            .map(|r| Some(LinkedRlib {
                path: PathBuf::from(r.get("path")?.as_str()?),
                stamp: r.get("stamp")?.as_str()?.to_string(),
                digest: r.get("digest").and_then(Value::as_str).and_then(whizzler_depot::HexKey::parse),
            }))
            .collect::<Option<Vec<_>>>()?;
        Some(ImageLinks {
            output: PathBuf::from(v.get("output")?.as_str()?),
            statics: v.get("statics")?.as_str()?.to_string(),
            objects,
            rlibs,
            cold_compile: v.get("cold_compile")?.as_bool()?,
            snap_stamp: v.get("snap_stamp")?.as_str()?.to_string(),
        })
    }

    pub fn read(dir: &ImageDir) -> Option<ImageLinks> {
        if dir.pending_links().exists() {
            complete_pending_snapshot(dir);
        }
        let links = ImageLinks::parse(&std::fs::read_to_string(&dir.links).ok()?)?;
        // The snapshot must be the very file the manifest was written with.
        (artifact_stamp(&dir.snap) == links.snap_stamp).then_some(links)
    }
}

fn render_pending_snapshot(output_stamp: &str, links: &ImageLinks) -> String {
    let links_val: Value = serde_json::from_str(&links.render()).unwrap_or(Value::Null);
    json!({
        "format": LINKS_FORMAT,
        "output_stamp": output_stamp,
        "links": links_val,
    })
    .to_string()
}

fn parse_pending_snapshot(text: &str) -> Option<(String, ImageLinks)> {
    let v: Value = serde_json::from_str(text).ok()?;
    if v.get("format")?.as_u64()? != LINKS_FORMAT {
        return None;
    }
    let output_stamp = v.get("output_stamp")?.as_str()?.to_string();
    let links_text = v.get("links")?.to_string();
    let links = ImageLinks::parse(&links_text)?;
    Some((output_stamp, links))
}

/// Fast path for `link_cold`: tries zero-copy CoW reflink first (instant on APFS/Btrfs/XFS).
/// On non-CoW Unix filesystems (`ext4`), defers the synchronous multi-megabyte byte copy
/// to the detached `__stage-base` worker via a lock-coordinated `image.links.pending` note
/// so linking returns immediately while any immediate warm edit completes or awaits it safely.
/// Returns `Ok(true)` when deferred, `Ok(false)` when completed synchronously.
pub fn defer_snapshot_if_non_cow(dir: &ImageDir, output: &Path, mut links: ImageLinks) -> std::io::Result<bool> {
    if cfg!(test) || !cfg!(unix) {
        keep_snapshot(dir, output, links)?;
        return Ok(false);
    }
    whizzler_depot::mint_owner_dirs(&dir.dir)?;
    dir.forget();
    let snap_twin = whizzler_depot::scratch_twin(&dir.snap);
    if whizzler_depot::try_reflink_into(output, &snap_twin).is_ok() {
        let links_twin = whizzler_depot::scratch_twin(&dir.links);
        let res = (|| {
            std::fs::rename(&snap_twin, &dir.snap)?;
            links.snap_stamp = artifact_stamp(&dir.snap);
            std::fs::write(&links_twin, links.render())?;
            std::fs::rename(&links_twin, &dir.links)
        })();
        if let Err(e) = res {
            let _ = std::fs::remove_file(&snap_twin);
            let _ = std::fs::remove_file(&links_twin);
            dir.forget();
            return Err(e);
        }
        return Ok(false);
    }
    let _ = std::fs::remove_file(&snap_twin);
    let output_stamp = artifact_stamp(output);
    if output_stamp == "missing" {
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound, "linked executable is missing"));
    }
    let body = render_pending_snapshot(&output_stamp, &links);
    whizzler_depot::swap_in_owner_note(&dir.pending_links(), body.as_bytes())?;
    Ok(true)
}

/// Idempotently completes a deferred non-CoW snapshot under `image.snap.lock`.
/// Called both by detached `whizzler __stage-base` and on-demand by `ImageLinks::read` /
/// `graft_with_demand` so instant back-to-back edits never race the background copy.
pub fn complete_pending_snapshot(dir: &ImageDir) -> bool {
    complete_pending_snapshot_in_dir(&dir.dir)
}

/// Like [`complete_pending_snapshot`], given only the `.wz-splice/<tag>` directory path.
pub fn complete_pending_snapshot_in_dir(dir_path: &Path) -> bool {
    let pending_path = dir_path.join(PENDING_LINKS_LEAF);
    if !pending_path.exists() {
        return false;
    }
    let lock_path = dir_path.join(SNAP_LOCK_LEAF);
    let Ok(lock) = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
    else {
        return false;
    };
    if lock.lock().is_err() {
        return false;
    }
    let Ok(raw) = std::fs::read_to_string(&pending_path) else {
        return false;
    };
    let Some((expected_stamp, mut links)) = parse_pending_snapshot(&raw) else {
        let _ = std::fs::remove_file(&pending_path);
        return false;
    };
    if artifact_stamp(&links.output) != expected_stamp {
        let _ = std::fs::remove_file(&pending_path);
        return false;
    }
    let snap_path = dir_path.join(SNAP_LEAF);
    let links_path = dir_path.join(LINKS_LEAF);
    let snap_twin = whizzler_depot::scratch_twin(&snap_path);
    let links_twin = whizzler_depot::scratch_twin(&links_path);
    let res = (|| -> std::io::Result<()> {
        whizzler_depot::duplicate_into(&links.output, &snap_twin)?;
        std::fs::rename(&snap_twin, &snap_path)?;
        links.snap_stamp = artifact_stamp(&snap_path);
        std::fs::write(&links_twin, links.render())?;
        std::fs::rename(&links_twin, &links_path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&snap_twin);
        let _ = std::fs::remove_file(&links_twin);
        let _ = std::fs::remove_file(&links_path);
        let _ = std::fs::remove_file(&snap_path);
        let _ = std::fs::remove_file(&pending_path);
        return false;
    }
    let _ = std::fs::remove_file(&pending_path);
    true
}

/// Stores a fresh snapshot of `output` and its manifest as a pair: both temps are
/// written, the snapshot is renamed, then the manifest last. Any failure removes both.
/// On Windows, retries transient `PermissionDenied` / sharing-violation errors briefly
/// in case Windows Defender or an antivirus filter holds a fresh `.exe` right after link.
pub fn keep_snapshot(dir: &ImageDir, output: &Path, mut links: ImageLinks) -> std::io::Result<()> {
    whizzler_depot::mint_owner_dirs(&dir.dir)?;
    let max_attempts = if cfg!(windows) { 6 } else { 1 };
    let mut last_err = None;
    for attempt in 0..max_attempts {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(25 * attempt as u64));
        }
        dir.forget();
        let snap_twin = whizzler_depot::scratch_twin(&dir.snap);
        let links_twin = whizzler_depot::scratch_twin(&dir.links);
        let result = (|| {
            whizzler_depot::duplicate_into(output, &snap_twin)?;
            std::fs::rename(&snap_twin, &dir.snap)?;
            links.snap_stamp = artifact_stamp(&dir.snap);
            std::fs::write(&links_twin, links.render())?;
            std::fs::rename(&links_twin, &dir.links)
        })();
        match result {
            Ok(()) => return Ok(()),
            Err(e) => {
                let _ = std::fs::remove_file(&snap_twin);
                let _ = std::fs::remove_file(&links_twin);
                dir.forget();
                let transient = cfg!(windows)
                    && (e.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(e.raw_os_error(), Some(5 | 32 | 33)));
                last_err = Some(e);
                if !transient {
                    break;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("keep_snapshot failed")))
}

/// The `fast-bins/<bin>.json` record of an executable (contract keys `output`, `rlibs`,
/// `prev_bin`, `prep_bin`; binary-owned `wz_target`, `wz_setup`, `wz_stamp`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceTicket {
    pub output: PathBuf,
    pub rlibs: Vec<PathBuf>,
    pub prev_bin: PathBuf,
    pub prep_bin: Option<PathBuf>,
    pub target: Option<String>,
    pub setup: String,
    /// The stamp of the executable as whizzler last published it.
    pub stamp: String,
}

pub fn fast_bin_path(output: &Path) -> PathBuf {
    let leaf = output.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
    delta_dir_for(output).join(FAST_BINS_DIR).join(format!("{leaf}.json"))
}

impl SpliceTicket {
    pub fn render(&self) -> String {
        let rlibs: Vec<String> = self.rlibs.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        let mut v = json!({
            "output": self.output.to_string_lossy(),
            "rlibs": rlibs,
            "prev_bin": self.prev_bin.to_string_lossy(),
            "wz_setup": self.setup,
            "wz_stamp": self.stamp,
        });
        if let Some(prep) = &self.prep_bin {
            v["prep_bin"] = json!(prep.to_string_lossy());
        }
        if let Some(target) = &self.target {
            v["wz_target"] = json!(target);
        }
        v.to_string()
    }

    pub fn parse(text: &str) -> Option<SpliceTicket> {
        let doc: Value = serde_json::from_str(text).ok()?;
        let text_at = |key: &str| doc.get(key).and_then(Value::as_str);
        let mut rlibs = Vec::new();
        for entry in doc.get("rlibs")?.as_array()? {
            rlibs.push(PathBuf::from(entry.as_str()?));
        }
        Some(SpliceTicket {
            output: text_at("output")?.into(),
            prev_bin: text_at("prev_bin")?.into(),
            rlibs,
            prep_bin: text_at("prep_bin").map(PathBuf::from),
            target: text_at("wz_target").map(String::from),
            setup: text_at("wz_setup").map(String::from).unwrap_or_default(),
            stamp: text_at("wz_stamp").map(String::from).unwrap_or_default(),
        })
    }

    pub fn write(&self) -> std::io::Result<()> {
        whizzler_depot::swap_in_owner_note(&fast_bin_path(&self.output), self.render().as_bytes())
    }

    /// Every record in a `fast-bins` directory.
    pub fn read_all(delta_dir: &Path) -> Vec<SpliceTicket> {
        let Ok(entries) = std::fs::read_dir(delta_dir.join(FAST_BINS_DIR)) else { return Vec::new() };
        let mut out: Vec<SpliceTicket> = entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| SpliceTicket::parse(&std::fs::read_to_string(e.path()).ok()?))
            .collect();
        out.sort_by(|a, b| a.output.cmp(&b.output));
        out
    }
}

/// The delta sidecars of an rlib (or an executable compiled with `delta_rlib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaSidecars {
    pub object: PathBuf,
    pub roots: PathBuf,
}

/// `<delta dir>/<leaf>.<suffix>`, as the plugin names its sidecars.
pub fn sidecar(artifact: &Path, suffix: &str) -> PathBuf {
    let leaf = artifact.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
    delta_dir_for(artifact).join(format!("{leaf}.{suffix}"))
}

pub fn delta_sidecars(artifact: &Path) -> DeltaSidecars {
    DeltaSidecars { object: sidecar(artifact, "whizzler-delta.o"), roots: sidecar(artifact, "whizzler-delta.roots") }
}

/// The baseline sidecars the binary deletes to force a fresh baseline.
pub const BASELINE_SUFFIXES: [&str; 7] =
    ["whizzler-abi", "whizzler-base-rlib", "whizzler-base-rmeta", "whizzler-base-d", "whizzler-base-abi", "whizzler-source-pack", crate::hotedit::modweb::INPUTS_SUFFIX];

pub(crate) fn drop_delta(artifact: &Path) {
    let delta = delta_sidecars(artifact);
    let _ = std::fs::remove_file(&delta.object);
    let _ = std::fs::remove_file(&delta.roots);
}

/// Deletes the delta and baseline sidecars of an artifact (including v2 `.wz-delta-abi.json` / `delta.o`).
pub fn drop_sidecars(artifact: &Path) {
    drop_delta(artifact);
    for suffix in BASELINE_SUFFIXES.into_iter().chain([RESTORED_SUFFIX]) {
        let _ = std::fs::remove_file(sidecar(artifact, suffix));
    }
    let dir = delta_dir_for(artifact);
    let _ = std::fs::remove_file(dir.join(".wz-delta-abi.json"));
    let _ = std::fs::remove_file(dir.join("delta.o"));
    let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::testgraph_path(artifact));
    let _ = std::fs::remove_file(crate::hotedit::test_scope::graph::sidecar_testgraph_path(artifact));
}

/// Marks an rlib or rmeta put back from its baseline after a delta hit. The restored file
/// has the recorded contents, so it keeps that identity.
const RESTORED_SUFFIX: &str = "whizzler-restored";

/// Records that `rlib` (as it is now) holds the bytes of the rlib stamped `original`.
pub fn note_restored(rlib: &Path, original: &str) {
    let text = format!("{}\n{original}\n", artifact_stamp(rlib));
    let _ = whizzler_depot::swap_in_owner_note(&sidecar(rlib, RESTORED_SUFFIX), text.as_bytes());
}

/// The identity of an rlib for link manifests and recipes: its stamp, or the stamp of
/// the rlib it was restored from.
pub fn rlib_identity(rlib: &Path) -> String {
    let now = artifact_stamp(rlib);
    if let Ok(text) = std::fs::read_to_string(sidecar(rlib, RESTORED_SUFFIX)) {
        let mut lines = text.lines();
        if lines.next() == Some(now.as_str())
            && let Some(original) = lines.next().filter(|o| !o.is_empty())
        {
            return original.to_string();
        }
    }
    now
}

/// A delta that stands in for a stale rlib: its object and roots exist and are not
/// older than the rlib (a later full compile rewrote the rlib and left them stale).
pub fn live_delta(artifact: &Path) -> Option<(PathBuf, Vec<String>)> {
    pending_delta(artifact, Some(artifact))
}

/// The delta of `artifact`; with `older_than`, one older than that file is stale and removed.
pub fn pending_delta(artifact: &Path, older_than: Option<&Path>) -> Option<(PathBuf, Vec<String>)> {
    let delta = delta_sidecars(artifact);
    let obj_time = std::fs::metadata(&delta.object).and_then(|m| m.modified()).ok()?;
    let roots_text = std::fs::read_to_string(&delta.roots).ok()?;
    if let Some(reference) = older_than
        && let Ok(ref_time) = std::fs::metadata(reference).and_then(|m| m.modified())
        && obj_time < ref_time
    {
        let _ = std::fs::remove_file(&delta.object);
        let _ = std::fs::remove_file(&delta.roots);
        return None;
    }
    let mut lines = roots_text.lines().map(str::trim).filter(|l| !l.is_empty()).peekable();
    if let Some(first) = lines.peek().copied()
        && first.starts_with('#')
    {
        lines.next();
        let header = first.strip_prefix("# wz-obj-blake3=")?;
        if header.len() != 64 || !header.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let obj_bytes = std::fs::read(&delta.object).ok()?;
        if blake3::hash(&obj_bytes).to_hex().as_str() != header {
            return None;
        }
    }
    let mut roots = Vec::new();
    for line in lines {
        if line.starts_with('#') {
            return None;
        }
        roots.push(line.to_string());
    }
    Some((delta.object, roots))
}

/// Keep archive provenance until roots have been checked for this particular image.
pub(super) fn library_inputs(
    output: &Path,
    deltas: Vec<super::LiveDelta>,
    peer_objects: &[PathBuf],
) -> (Vec<PathBuf>, Vec<String>) {
    #[cfg(unix)]
    let deltas = super::unlinked::active(output, deltas, peer_objects);
    #[cfg(not(unix))]
    let _ = (output, peer_objects);

    let mut objects = Vec::with_capacity(deltas.len());
    let mut roots = Vec::new();
    for (_, object, names) in deltas {
        objects.push(object);
        roots.extend(names);
    }
    (objects, roots)
}

pub(crate) fn pending_inputs(bin: &SpliceTicket, include_exe: bool) -> (Vec<PathBuf>, Vec<String>) {
    let exe_delta = include_exe.then(|| pending_delta(&bin.output, None)).flatten();
    let peer_objects: Vec<PathBuf> = exe_delta.as_ref().map(|(obj, _)| obj.clone()).into_iter().collect();
    let libraries = bin.rlibs.iter().filter_map(|r| live_delta(r).map(|(obj, names)| (r.clone(), obj, names))).collect();
    let (mut objects, mut roots) = library_inputs(&bin.output, libraries, &peer_objects);
    // An executable's own roots are always mandatory.
    if let Some((obj, names)) = exe_delta {
        objects.push(obj);
        roots.extend(names);
    }
    (objects, roots)
}

pub use super::archive_pull::graft_with_rlibs;

/// What applying objects to an image produced.
#[derive(Debug)]
pub enum GraftVerdict {
    /// The patched private copy, ready to publish.
    Patched { image: PathBuf, roots: usize },
    /// The patcher refused (or failed); nothing was published.
    Refused(String),
}

/// Patches a private copy of the prepared base (prepared on the spot when the
/// background preparer has not finished) with `objects`. With no objects at all the
/// copy is the snapshot itself.
pub fn graft(dir: &ImageDir, publish_next_to: &Path, objects: &[PathBuf], roots: &[String], require_unwind: bool) -> GraftVerdict {
    graft_with_demand(dir, publish_next_to, objects, &[], roots, require_unwind)
}

/// Internal variant of [`graft`] that also threads on-demand `.rlib` member
/// subgraphs (`demand`) through the platform binary patcher.
pub(super) fn graft_with_demand(
    dir: &ImageDir,
    publish_next_to: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    if dir.pending_links().exists() {
        complete_pending_snapshot(dir);
    }
    let twin = whizzler_depot::scratch_twin(publish_next_to);
    let ensure_exec = |path: &Path| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755));
        }
        #[cfg(not(unix))]
        let _ = path;
    };
    if objects.is_empty() && demand.is_empty() {
        return match whizzler_depot::duplicate_into(&dir.snap, &twin)
            .and_then(|_| whizzler_depot::refresh_mtime(&twin).map(|_| ()))
        {
            Ok(()) => {
                ensure_exec(&twin);
                GraftVerdict::Patched { image: twin, roots: 0 }
            }
            Err(e) => {
                let _ = std::fs::remove_file(&twin);
                GraftVerdict::Refused(format!("cannot copy the snapshot ({e})"))
            }
        };
    }
    let verdict = graft_objects(dir, &twin, objects, demand, roots, require_unwind);
    if matches!(verdict, GraftVerdict::Patched { .. }) {
        ensure_exec(&twin);
    } else {
        let _ = std::fs::remove_file(&twin);
    }
    verdict
}

/// Builds [`wz_patcher::x86_64_elf::ElfPatchOptions`] (shared by both Linux x86-64
/// and Linux AArch64 ELF patchers) with `require_unwind` forwarded verbatim.
pub fn elf_patch_options(require_unwind: bool) -> wz_patcher::x86_64_elf::ElfPatchOptions {
    wz_patcher::x86_64_elf::ElfPatchOptions {
        require_unwind,
        ..wz_patcher::x86_64_elf::ElfPatchOptions::default()
    }
}

#[cfg(target_os = "macos")]
fn graft_objects(
    dir: &ImageDir,
    twin: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    use wz_patcher::arm64_macho::{PatchOutcome, patch_driver_delta_with_demand, prepared_base_matches_source};
    if !cfg!(target_arch = "aarch64") {
        return GraftVerdict::Refused("no patcher for this host".to_string());
    }
    let mut matched = prepared_base_matches_source(&dir.snap, &dir.prepared);
    if !matched {
        crate::selfmodes::stage_now(&dir.snap, &dir.prepared);
        matched = prepared_base_matches_source(&dir.snap, &dir.prepared);
    }
    let (base, symidx) = if matched {
        (dir.prepared.clone(), Some(dir.symidx()))
    } else {
        (dir.snap.clone(), None)
    };
    if let Err(e) = whizzler_depot::duplicate_into(&base, twin) {
        return GraftVerdict::Refused(format!("cannot copy the base ({e})"));
    }
    let objs: Vec<&Path> = objects.iter().map(PathBuf::as_path).collect();
    let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
    match patch_driver_delta_with_demand(twin, &objs, demand, &root_refs, symidx.as_deref(), require_unwind) {
        Ok(PatchOutcome::Patched(_)) => GraftVerdict::Patched { image: twin.to_path_buf(), roots: roots.len() },
        Ok(PatchOutcome::Fallback(why)) => GraftVerdict::Refused(why),
        Err(e) => GraftVerdict::Refused(e.to_string()),
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn graft_objects(
    dir: &ImageDir,
    twin: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    use wz_patcher::arm64_macho::{PatchOutcome, prepared_base_matches_source};
    use wz_patcher::x86_64_pe::{PePatchOptions, patch_pe_amd64_with_options};
    if !demand.is_empty() {
        return GraftVerdict::Refused("on-demand archive pulling is not yet supported on PE64".to_string());
    }
    if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
        crate::selfmodes::stage_now(&dir.snap, &dir.prepared);
        if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
            return GraftVerdict::Refused("the patchable base is not ready".to_string());
        }
    }
    if let Err(e) = whizzler_depot::duplicate_into(&dir.prepared, twin) {
        return GraftVerdict::Refused(format!("cannot copy the base ({e})"));
    }
    let objs: Vec<&Path> = objects.iter().map(PathBuf::as_path).collect();
    let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
    let opts = PePatchOptions { allow_dead_stripped_roots: true, require_unwind, ..PePatchOptions::default() };
    match patch_pe_amd64_with_options(twin, &objs, &root_refs, &dir.symidx(), opts) {
        Ok(PatchOutcome::Patched(rep)) => {
            let patched = rep.functions_trampolined + rep.functions_patched_in_place;
            if patched == 0 {
                let _ = whizzler_depot::refresh_mtime(twin);
            }
            GraftVerdict::Patched { image: twin.to_path_buf(), roots: patched }
        }
        Ok(PatchOutcome::Fallback(why)) => GraftVerdict::Refused(why),
        Err(e) => GraftVerdict::Refused(e.to_string()),
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn graft_objects(
    dir: &ImageDir,
    twin: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    use wz_patcher::arm64_macho::{PatchOutcome, prepared_base_matches_source};
    use wz_patcher::x86_64_elf::patch_elf_x86_64_with_demand;
    if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
        crate::selfmodes::stage_now(&dir.snap, &dir.prepared);
        if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
            return GraftVerdict::Refused("the patchable base is not ready".to_string());
        }
    }
    if let Err(e) = whizzler_depot::duplicate_into(&dir.prepared, twin) {
        return GraftVerdict::Refused(format!("cannot copy the base ({e})"));
    }
    let objs: Vec<&Path> = objects.iter().map(PathBuf::as_path).collect();
    let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
    match patch_elf_x86_64_with_demand(twin, &objs, demand, &root_refs, elf_patch_options(require_unwind)) {
        Ok(PatchOutcome::Patched(rep)) => {
            let patched = rep.functions_trampolined + rep.functions_patched_in_place;
            if patched == 0 {
                let _ = whizzler_depot::refresh_mtime(twin);
            }
            GraftVerdict::Patched { image: twin.to_path_buf(), roots: patched }
        }
        Ok(PatchOutcome::Fallback(why)) => GraftVerdict::Refused(why),
        Err(e) => GraftVerdict::Refused(e.to_string()),
    }
}

#[cfg(any(
    all(windows, target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "aarch64"),
))]
fn stage_with_lock(prev: &Path, prepared: &Path, prepare: impl FnOnce()) {
    let lock_path = prepared.with_extension("prepared.lock");
    let Ok(lock) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path) else {
        return;
    };
    if lock.lock().is_err() {
        return;
    }
    if wz_patcher::prepared_base_matches_source(prev, prepared) {
        return;
    }
    prepare();
}

#[cfg(all(windows, target_arch = "aarch64"))]
fn graft_objects(
    dir: &ImageDir,
    twin: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    use wz_patcher::aarch64_pe::{PePatchOptions, patch_pe_arm64_with_options, prepare_patchable_pe_arm64_base};
    use wz_patcher::arm64_macho::{PatchOutcome, prepared_base_matches_source};
    if !demand.is_empty() {
        return GraftVerdict::Refused("on-demand archive pulling is not yet supported on PE64 ARM64".to_string());
    }
    if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
        crate::selfmodes::stage_now(&dir.snap, &dir.prepared);
        if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
            stage_with_lock(&dir.snap, &dir.prepared, || {
                let _ = prepare_patchable_pe_arm64_base(&dir.snap, &dir.map, &dir.prepared);
            });
            if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
                return GraftVerdict::Refused("the patchable base is not ready".to_string());
            }
        }
    }
    if let Err(e) = whizzler_depot::duplicate_into(&dir.prepared, twin) {
        return GraftVerdict::Refused(format!("cannot copy the base ({e})"));
    }
    let objs: Vec<&Path> = objects.iter().map(PathBuf::as_path).collect();
    let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
    let opts = PePatchOptions { allow_dead_stripped_roots: true, require_unwind, ..PePatchOptions::default() };
    match patch_pe_arm64_with_options(twin, &objs, &root_refs, &dir.symidx(), opts) {
        Ok(PatchOutcome::Patched(rep)) => {
            let patched = rep.functions_trampolined + rep.functions_patched_in_place;
            if patched == 0 {
                let _ = whizzler_depot::refresh_mtime(twin);
            }
            GraftVerdict::Patched { image: twin.to_path_buf(), roots: patched }
        }
        Ok(PatchOutcome::Fallback(why)) => GraftVerdict::Refused(why),
        Err(e) => GraftVerdict::Refused(e.to_string()),
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn graft_objects(
    dir: &ImageDir,
    twin: &Path,
    objects: &[PathBuf],
    demand: &[wz_patcher::DemandObject<'_>],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    use wz_patcher::aarch64_elf::{patch_elf_aarch64_into_with_demand, prepare_patchable_elf_aarch64_base_sidecar};
    use wz_patcher::arm64_macho::{PatchOutcome, prepared_base_matches_source};
    if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
        crate::selfmodes::stage_now(&dir.snap, &dir.prepared);
        if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
            stage_with_lock(&dir.snap, &dir.prepared, || {
                let _ = prepare_patchable_elf_aarch64_base_sidecar(&dir.snap, &dir.prepared);
            });
            if !prepared_base_matches_source(&dir.snap, &dir.prepared) {
                return GraftVerdict::Refused("the patchable base is not ready".to_string());
            }
        }
    }
    let objs: Vec<&Path> = objects.iter().map(PathBuf::as_path).collect();
    let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
    let symidx = dir.symidx();
    match patch_elf_aarch64_into_with_demand(
        &dir.prepared,
        twin,
        &objs,
        demand,
        &root_refs,
        symidx.is_file().then_some(symidx.as_path()),
        elf_patch_options(require_unwind),
    ) {
        Ok(PatchOutcome::Patched(rep)) => {
            let patched = rep.functions_trampolined + rep.functions_patched_in_place;
            GraftVerdict::Patched { image: twin.to_path_buf(), roots: patched }
        }
        Ok(PatchOutcome::Fallback(why)) => GraftVerdict::Refused(why),
        Err(e) => GraftVerdict::Refused(e.to_string()),
    }
}

#[cfg(not(any(
    target_os = "macos",
    all(windows, target_arch = "x86_64"),
    all(windows, target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
)))]
fn graft_objects(
    _dir: &ImageDir,
    _twin: &Path,
    _objects: &[PathBuf],
    _demand: &[wz_patcher::DemandObject<'_>],
    _roots: &[String],
    _require_unwind: bool,
) -> GraftVerdict {
    GraftVerdict::Refused("no patcher for this host".to_string())
}

/// Atomically replaces `dest` with a fresh clone of `image` (a new inode every time).
pub fn publish_copy(image: &Path, dest: &Path) -> std::io::Result<()> {
    let twin = whizzler_depot::scratch_twin(dest);
    let result = whizzler_depot::duplicate_into(image, &twin).and_then(|_| crate::chores::deploy::swap_into_place(&twin, dest));
    if result.is_err() {
        let _ = std::fs::remove_file(&twin);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `<tmp>/wzsplice-<pid>-<tag>/target/debug/deps`, created empty.
    fn scratch(tag: &str) -> PathBuf {
        let mut top = std::env::temp_dir();
        top.push(format!("wzsplice-{}-{tag}", std::process::id()));
        if top.exists() {
            std::fs::remove_dir_all(&top).ok();
        }
        let deps: PathBuf = [top.as_path(), "target".as_ref(), "debug".as_ref(), "deps".as_ref()].iter().collect();
        std::fs::create_dir_all(&deps).expect("splice scratch deps dir");
        deps
    }

    #[test]
    fn rlib_has_valid_delta_baseline_checks_relative_paths_and_externs() {
        use crate::hotedit::{recipe::{Recipe, extern_stamps}, rlib_has_valid_delta_baseline};
        use crate::rustcwrap::invocation::RustcLine;

        let deps = scratch("delta-baseline");
        let cwd = deps.parent().unwrap();
        let mut line = RustcLine {
            crate_name: Some("gear".into()),
            crate_types: vec!["rlib".into()],
            out_dir: Some("deps".into()),
            externs: vec![("dep".into(), Some("deps/libdep.rmeta".into()))],
            ..Default::default()
        };
        let rlib = deps.join("libgear.rlib");
        let abi = sidecar(&rlib, "whizzler-abi");
        let dep = deps.join("libdep.rmeta");
        std::fs::create_dir_all(abi.parent().unwrap()).unwrap();
        std::fs::write(&rlib, b"baseline").unwrap();
        std::fs::write(&abi, b"abi").unwrap();
        std::fs::write(&dep, b"dep").unwrap();
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
        let mut recipe = Recipe {
            rlib: rlib.clone(), depinfo: None, cwd: cwd.into(), rustc: "rustc".into(),
            argv: vec![], envs: vec![], pkg_home: None, tree_top: None, setup_print: String::new(),
            base_stamps: Default::default(), krate: "gear".into(), exe: false,
            rlib_stamp: rlib_identity(&rlib), abi_stamp: artifact_stamp(&abi), env_deps: vec![],
            macro_hashes: Default::default(), extern_stamps: extern_stamps(&line, cwd).unwrap(), extern_digests: Default::default(),
            metadata_copy: None,
        };
        recipe.write().unwrap();
        assert!(rlib_has_valid_delta_baseline(&line, cwd));
        line.test_harness = true;
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
        line.test_harness = false;
        recipe.exe = true;
        recipe.write().unwrap();
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
        recipe.exe = false;
        recipe.write().unwrap();
        std::fs::write(&dep, b"new dep").unwrap();
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
        recipe.extern_stamps = extern_stamps(&line, cwd).unwrap();
        recipe.write().unwrap();
        assert!(rlib_has_valid_delta_baseline(&line, cwd));
        std::fs::write(&abi, b"new ABI").unwrap();
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
        recipe.abi_stamp = artifact_stamp(&abi);
        recipe.write().unwrap();
        std::fs::write(&rlib, b"replacement").unwrap();
        assert!(!rlib_has_valid_delta_baseline(&line, cwd));
    }

    #[cfg(unix)]
    mod unlinked {
        use super::*;
        use crate::hotedit::recipe::{Recipe, recipe_path};
        use crate::splice::unlinked::link_stamp;
        use object::write::{Object, StandardSection, Symbol, SymbolSection};
        use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope};
        use std::fs;

        // One ranlib entry pointing to the second member. Darwin uses an
        // extended ar name, little-endian ranlib pairs and a string table.
        fn archive(index: &str, symbol: &str) -> Vec<u8> {
            let header = |name: &str, len: usize| {
                format!("{name:<16}{:<12}{:<6}{:<6}{:<8}{len:<10}\x60\n", 0, 0, 0, 0)
            };
            let bsd = index != "/";
            let names = format!("{symbol}\0");
            let size = if bsd { 20 + 16 } else { 8 } + names.len();
            let offset = (68 + size.next_multiple_of(2)) as u32;
            let mut bytes = b"!<arch>\n".to_vec();
            bytes.extend(header(if bsd { "#1/20" } else { "/" }, size).as_bytes());
            if bsd {
                bytes.extend(index.as_bytes());
                bytes.resize(68 + 20, 0);
                for word in [8, 0, offset, names.len() as u32] {
                    bytes.extend(word.to_le_bytes());
                }
            } else {
                bytes.extend(1u32.to_be_bytes());
                bytes.extend(offset.to_be_bytes());
            }
            bytes.extend(names.as_bytes());
            bytes.resize(offset as usize, b'\n');
            bytes.extend(header("unit.o/", 4).as_bytes());
            bytes.extend(b"unit");
            bytes
        }

        fn executable(format: BinaryFormat, local: bool) -> Vec<u8> {
            let mut file = Object::new(format, Architecture::Aarch64, Endianness::Little);
            let text = file.section_id(StandardSection::Text);
            let data = file.section_id(StandardSection::Data);
            file.append_section_data(text, &[0; 8], 4);
            file.append_section_data(data, &[0; 4], 4);
            for (name, section, kind) in [("_Rlive", text, SymbolKind::Text), ("_Rdata", data, SymbolKind::Data)] {
                file.add_symbol(Symbol {
                    name: name.as_bytes().to_vec(), value: 0, size: 4, kind,
                    scope: if local { SymbolScope::Compilation } else { SymbolScope::Dynamic },
                    weak: false, section: SymbolSection::Section(section), flags: SymbolFlags::None,
                });
            }
            let mut bytes = file.write().unwrap();
            // Mark the fixture MH_EXECUTE / ET_EXEC.
            if format == BinaryFormat::MachO {
                bytes[12..16].copy_from_slice(&2u32.to_le_bytes());
            } else {
                bytes[16..18].copy_from_slice(&2u16.to_le_bytes());
            }
            bytes
        }

        fn fixture(tag: &str, index: &str, symbol: &str, local: bool) -> SpliceTicket {
            let deps = scratch(tag);
            let output = deps.join("app");
            let dir = ImageDir::of(&output);
            let rlib = deps.join("libgear.rlib");
            let format = if index == "/" { BinaryFormat::Elf } else { BinaryFormat::MachO };
            fs::write(&rlib, archive(index, symbol)).unwrap();
            fs::write(&output, executable(format, local)).unwrap();
            let links = ImageLinks {
                output: output.clone(), statics: link_stamp("hash".into(), &["-dead_strip".into()]), objects: vec![],
                rlibs: vec![LinkedRlib { path: rlib.clone(), stamp: rlib_identity(&rlib), digest: None }],
                cold_compile: true, snap_stamp: String::new(),
            };
            keep_snapshot(&dir, &output, links).unwrap();
            Recipe {
                rlib: output.clone(), exe: true, krate: "app".into(), cwd: deps, rustc: "rustc".into(),
                argv: ["--crate-name", "app", "--crate-type=bin", "main.rs", "-Cstrip=none"].map(String::from).into(),
                rlib_stamp: artifact_stamp(&output), abi_stamp: String::new(), depinfo: None, metadata_copy: None,
                pkg_home: None, tree_top: None, setup_print: String::new(), envs: vec![], env_deps: vec![],
                base_stamps: Default::default(), macro_hashes: Default::default(), extern_stamps: Default::default(), extern_digests: Default::default(),
            }.write().unwrap();
            SpliceTicket {
                output, rlibs: vec![rlib], prev_bin: dir.snap, prep_bin: None,
                target: None, setup: String::new(), stamp: String::new(),
            }
        }

        fn delta(path: &Path, roots: &str) -> PathBuf {
            let files = delta_sidecars(path);
            fs::create_dir_all(files.object.parent().unwrap()).unwrap();
            fs::write(&files.object, b"object").unwrap();
            fs::write(files.roots, roots).unwrap();
            files.object
        }

        #[test]
        fn elf_with_surviving_local_text_keeps_all_roots() {
            let bin = fixture("gnu", "/", "_Rdead", true);
            let obj = delta(&bin.rlibs[0], "_Rdead\n_Rlive\n");
            assert_eq!(pending_inputs(&bin, true), (vec![obj], vec!["_Rdead".into(), "_Rlive".into()]));
        }

        #[test]
        fn macho_requires_unfiltered_link_and_executable_recipe() {
            let bin = fixture("filters", "__.SYMDEF", "__Rdead", true);
            let obj = delta(&bin.rlibs[0], "_Rdead");
            let mandatory = || assert_eq!(pending_inputs(&bin, true), (vec![obj.clone()], vec!["_Rdead".into()]));
            let path = recipe_path(&bin.output);
            let mut recipe = Recipe::read(&path).unwrap();
            let clean = recipe.argv.clone();
            assert!(pending_inputs(&bin, true).0.is_empty());
            for flags in [
                &["-C", "strip=symbols"][..], &["-Cstrip=debuginfo"], &["--codegen=strip=symbols"],
                &["-Clink-arg=-Wl,-exported_symbols_list,allow"], &["-C", "link-arg=-unexported_symbols_list"],
                &["-Clink-arg=-Wl,-no_exported_symbols"],
                &["-C", "link-args=-Xlinker -x"], &["-Wl,-s"], &["-S"], &["--strip-debug"],
                &["--version-script=script"], &["--retain-symbols-file=list"], &["-Copt-level=2"],
            ] {
                recipe.argv.clone_from(&clean);
                recipe.argv.extend(flags.iter().map(|s| s.to_string()));
                recipe.write().unwrap();
                mandatory();
            }
            fs::remove_file(path).unwrap();
            mandatory();
            recipe.argv = clean;
            recipe.write().unwrap();
            let dir = ImageDir::of(&bin.output);
            let mut links = ImageLinks::read(&dir).unwrap();
            links.statics = link_stamp("hash".into(), &["-Wl,-x".into()]);
            fs::write(&dir.links, links.render()).unwrap();
            mandatory();

            // Torn delta pair: new object paired with old roots header fails closed.
            let files = delta_sidecars(&bin.rlibs[0]);
            let old_hash = blake3::hash(b"old obj").to_hex();
            fs::write(&files.object, b"new obj").unwrap();
            fs::write(&files.roots, format!("# wz-obj-blake3={old_hash}\n_Rlive\n")).unwrap();
            assert!(pending_delta(&bin.rlibs[0], None).is_none());
            fs::write(&files.roots, "# wz-obj-blake3\n_Rlive\n").unwrap();
            assert!(pending_delta(&bin.rlibs[0], None).is_none());
            let new_hash = blake3::hash(b"new obj").to_hex();
            fs::write(&files.roots, format!("# wz-obj-blake3={new_hash}\n_Rlive\n")).unwrap();
            assert_eq!(pending_delta(&bin.rlibs[0], None), Some((files.object, vec!["_Rlive".into()])));
        }

        #[test]
        fn archive_indexes_and_mixed_roots() {
            for (tag, index, symbol) in [
                ("bsd", "__.SYMDEF", "_Rdead"),
                ("sorted", "__.SYMDEF SORTED", "__Rdead"),
            ] {
                let bin = fixture(tag, index, symbol, true);
                let obj = delta(&bin.rlibs[0], "_Rdead\n_Rlive\n");
                assert_eq!(pending_inputs(&bin, true), (vec![obj], vec!["_Rlive".into()]));
            }
        }

        #[test]
        fn only_dead_roots_restore_snapshot_without_consuming_sidecars() {
            let bin = fixture("all-dead", "__.SYMDEF", "__Rdead", true);
            let dir = ImageDir::of(&bin.output);
            let obj = delta(&bin.rlibs[0], "_Rdead");
            let (objects, roots) = pending_inputs(&bin, true);
            assert!(objects.is_empty() && roots.is_empty());
            let GraftVerdict::Patched { image, roots: 0 } = graft(&dir, &bin.output, &objects, &roots, true) else {
                panic!("expected a pristine copy");
            };
            assert_eq!(fs::read(&image).unwrap(), fs::read(&dir.snap).unwrap());
            fs::remove_file(image).unwrap();
            assert_eq!(live_delta(&bin.rlibs[0]), Some((obj, vec!["_Rdead".into()])));
            let own = delta(&bin.output, "_Rdead");
            assert_eq!(pending_inputs(&bin, true), (vec![own], vec!["_Rdead".into()]));
        }

        #[test]
        fn unproved_roots_stay_mandatory() {
            for (tag, symbol, root, local) in [
                ("mismatch", "__Rother", "_Rdead", true),
                ("stripped", "__Rdead", "_Rdead", false),
                ("data", "__Rdata", "_Rdata", true),
                ("linked", "__Rlive", "_Rlive", true),
            ] {
                let bin = fixture(tag, "__.SYMDEF", symbol, local);
                let obj = delta(&bin.rlibs[0], root);
                assert_eq!(pending_inputs(&bin, true), (vec![obj], vec![root.into()]));
            }
            let bin = fixture("replaced", "__.SYMDEF", "__Rdead", true);
            let mut replacement = archive("__.SYMDEF", "__Rdead");
            replacement.extend(b"extra");
            fs::write(&bin.rlibs[0], replacement).unwrap();
            let obj = delta(&bin.rlibs[0], "_Rdead");
            assert_eq!(pending_inputs(&bin, true), (vec![obj], vec!["_Rdead".into()]));
        }

        fn peer_obj_calling(format: BinaryFormat, undef_sym: &str) -> Vec<u8> {
            let mut obj = Object::new(format, Architecture::Aarch64, Endianness::Little);
            let text = obj.section_id(StandardSection::Text);
            obj.append_section_data(text, &[0; 4], 4);
            obj.add_symbol(Symbol {
                name: b"_Rmain".to_vec(), value: 0, size: 4, kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic, weak: false,
                section: SymbolSection::Section(text), flags: SymbolFlags::None,
            });
            obj.add_symbol(Symbol {
                name: undef_sym.as_bytes().to_vec(), value: 0, size: 0, kind: SymbolKind::Text,
                scope: SymbolScope::Unknown, weak: false,
                section: SymbolSection::Undefined, flags: SymbolFlags::None,
            });
            obj.write().unwrap()
        }

        #[test]
        fn unlinked_dead_root_retained_when_referenced_by_peer_exe_delta_on_macho_and_elf() {
            // 1. Mach-O ARM64: peer exe delta references `_Rdead` (emitted as `__Rdead`
            //    by `object::write` on Mach-O) -> library `.o` retained, `_Rdead` dropped
            //    from required roots so patcher places it in slack.
            let bin = fixture("macho-peer", "__.SYMDEF", "__Rdead", true);
            let lib_obj = delta(&bin.rlibs[0], "_Rdead");
            let exe_files = delta_sidecars(&bin.output);
            fs::write(&exe_files.object, peer_obj_calling(BinaryFormat::MachO, "_Rdead")).unwrap();
            fs::write(&exe_files.roots, "_Rmain\n").unwrap();
            assert_eq!(
                pending_inputs(&bin, true),
                (vec![lib_obj, exe_files.object], vec!["_Rmain".into()]),
            );

            // 2. Linux ELF64 PIE (`ET_DYN`) with both local and global `.text` symbols.
            let deps = scratch("elf-pie-peer");
            let output = deps.join("app");
            let dir = ImageDir::of(&output);
            let rlib = deps.join("libgear.rlib");
            fs::write(&rlib, archive("/", "_Rdead")).unwrap();
            let mut elf_file = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
            let text = elf_file.section_id(StandardSection::Text);
            elf_file.append_section_data(text, &[0; 16], 4);
            elf_file.add_symbol(Symbol {
                name: b"_Rlocal".to_vec(), value: 0, size: 4, kind: SymbolKind::Text,
                scope: SymbolScope::Compilation, weak: false,
                section: SymbolSection::Section(text), flags: SymbolFlags::None,
            });
            elf_file.add_symbol(Symbol {
                name: b"_Rmain".to_vec(), value: 4, size: 4, kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic, weak: false,
                section: SymbolSection::Section(text), flags: SymbolFlags::None,
            });
            let mut elf_bytes = elf_file.write().unwrap();
            elf_bytes[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN (PIE)
            fs::write(&output, elf_bytes).unwrap();
            let links = ImageLinks {
                output: output.clone(), statics: link_stamp("hash".into(), &["-Wl,--gc-sections".into()]),
                objects: vec![], rlibs: vec![LinkedRlib { path: rlib.clone(), stamp: rlib_identity(&rlib), digest: None }],
                cold_compile: true, snap_stamp: String::new(),
            };
            keep_snapshot(&dir, &output, links).unwrap();
            Recipe {
                rlib: output.clone(), exe: true, krate: "app".into(), cwd: deps, rustc: "rustc".into(),
                argv: ["--crate-name", "app", "--crate-type=bin", "--target=aarch64-unknown-linux-gnu", "main.rs", "-Cstrip=none"].map(String::from).into(),
                rlib_stamp: artifact_stamp(&output), abi_stamp: String::new(), depinfo: None, metadata_copy: None,
                pkg_home: None, tree_top: None, setup_print: String::new(), envs: vec![], env_deps: vec![],
                base_stamps: Default::default(), macro_hashes: Default::default(), extern_stamps: Default::default(), extern_digests: Default::default(),
            }.write().unwrap();
            let elf_bin = SpliceTicket {
                output: output.clone(), rlibs: vec![rlib], prev_bin: dir.snap, prep_bin: None,
                target: None, setup: String::new(), stamp: String::new(),
            };
            let elf_lib_obj = delta(&elf_bin.rlibs[0], "_Rdead");
            // Without exe reference, unlinked dead root is omitted.
            assert!(pending_inputs(&elf_bin, true).0.is_empty());
            // With exe delta calling `_Rdead`, library `.o` is retained with empty library roots.
            let elf_exe_files = delta_sidecars(&elf_bin.output);
            fs::write(&elf_exe_files.object, peer_obj_calling(BinaryFormat::Elf, "_Rdead")).unwrap();
            fs::write(&elf_exe_files.roots, "_Rmain\n").unwrap();
            assert_eq!(
                pending_inputs(&elf_bin, true),
                (vec![elf_lib_obj, elf_exe_files.object], vec!["_Rmain".into()]),
            );
        }
    }

    #[test]
    fn splice_image_dir_lives_under_the_profile() {
        let base = if cfg!(windows) { PathBuf::from(r"C:\w") } else { PathBuf::from("/w") };
        let app1 = base.join("target/debug/deps/app-1");
        let app2 = base.join("target/debug/deps/app-2");
        let demo = base.join("target/debug/examples/demo-1");
        let d = ImageDir::of(&app1);
        assert!(d.dir.starts_with(base.join("target/debug/.wz-splice")));
        assert_eq!(d.dir.file_name().unwrap().len(), 16);
        assert_eq!(d.snap.file_name().unwrap(), "image.snap");
        assert!(d.prepared.to_string_lossy().ends_with(".prepared"));
        assert!(d.symidx().to_string_lossy().ends_with("image.prepared.symidx"));
        assert_ne!(ImageDir::of(&app2).dir, d.dir);
        assert_eq!(fast_bin_path(&demo), base.join("target/debug/.whizzler-delta/fast-bins/demo-1.json"));
    }

    #[test]
    fn replaced_rlib_needs_a_current_matching_archive_digest() {
        use crate::rustcwrap::wzid::write_wzid;
        use std::fs;

        let deps = scratch("rlib-digest");
        let path = deps.join("libbridge.rlib");
        let record = || write_wzid(&path, &whizzler_depot::digest_file(&path).unwrap().0, None, false);
        fs::write(&path, b"first").unwrap();
        record();
        let linked = LinkedRlib::capture(path.clone());
        fs::rename(&path, deps.join("previous")).unwrap();
        fs::write(&path, b"first").unwrap();
        assert!(!linked.is_current(), "the old identity record is stale");
        record();
        assert!(linked.is_current());
        assert!(linked.matches(&LinkedRlib::capture(path.clone())));
        fs::write(&path, b"other").unwrap();
        record();
        assert!(!linked.is_current());
        assert!(!linked.matches(&LinkedRlib::capture(path)));
    }

    #[test]
    fn splice_snapshot_and_manifest_are_a_pair() {
        let deps = scratch("pair");
        let out = deps.join("app-1");
        std::fs::write(&out, b"exe v1").unwrap();
        let dir = ImageDir::of(&out);
        let links = ImageLinks {
            output: out.clone(),
            statics: "s".into(),
            objects: vec![("a.o".into(), "00".into())],
            rlibs: vec![LinkedRlib { path: deps.join("liba.rlib"), stamp: "1 2".into(), digest: None }],
            cold_compile: true,
            snap_stamp: String::new(),
        };
        keep_snapshot(&dir, &out, links.clone()).unwrap();
        let read = ImageLinks::read(&dir).unwrap();
        assert_eq!(read.objects, links.objects);
        assert!(read.cold_compile);
        assert_eq!(std::fs::read(&dir.snap).unwrap(), b"exe v1");
        // A snapshot replaced behind the manifest's back is not trusted.
        std::fs::remove_file(&dir.snap).unwrap();
        std::fs::write(&dir.snap, b"other").unwrap();
        assert!(ImageLinks::read(&dir).is_none());
        // A failed write leaves neither file.
        let missing = deps.join("missing-exe");
        assert!(keep_snapshot(&dir, &missing, links).is_err());
        assert!(!dir.snap.exists() && !dir.links.exists());
        assert!(std::fs::read_dir(&dir.dir).unwrap().count() == 0, "no temp leftovers");
    }

    #[test]
    fn splice_fast_bin_record_keeps_the_plugin_contract_keys() {
        let bin = SpliceTicket {
            output: PathBuf::from("/t/debug/deps/app-1"),
            rlibs: vec![PathBuf::from("/t/debug/deps/liba-1.rlib")],
            prev_bin: PathBuf::from("/t/debug/.wz-splice/x/image.snap"),
            prep_bin: Some(PathBuf::from("/t/debug/.wz-splice/x/image.prepared")),
            target: Some("app".into()),
            setup: "cfg".into(),
            stamp: "1 2 3".into(),
        };
        let v: Value = serde_json::from_str(&bin.render()).unwrap();
        for key in ["output", "rlibs", "prev_bin", "prep_bin", "wz_target", "wz_setup"] {
            assert!(v.get(key).is_some(), "{key}");
        }
        assert_eq!(SpliceTicket::parse(&bin.render()).unwrap(), bin);
    }

    #[test]
    fn splice_stale_deltas_are_dropped() {
        let deps = scratch("delta");
        let rlib = deps.join("liba-1.rlib");
        let sidecars = delta_sidecars(&rlib);
        std::fs::create_dir_all(sidecars.object.parent().unwrap()).unwrap();
        std::fs::write(&rlib, b"rlib").unwrap();
        std::fs::write(&sidecars.object, b"obj").unwrap();
        std::fs::write(&sidecars.roots, b"_a\n\n_b\n").unwrap();
        let (obj, roots) = live_delta(&rlib).unwrap();
        assert_eq!(obj, sidecars.object);
        assert_eq!(roots, vec!["_a".to_string(), "_b".to_string()]);
        // A full compile rewrites the rlib after the delta: the delta is stale.
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&rlib).unwrap().set_modified(later).unwrap();
        assert!(live_delta(&rlib).is_none());
        assert!(!sidecars.object.exists() && !sidecars.roots.exists());
    }

    #[test]
    fn splice_empty_graft_advances_mtime() {
        let deps = scratch("empty-mtime");
        let out = deps.join("app-1");
        std::fs::write(&out, b"exe v1").unwrap();
        let dir = ImageDir::of(&out);
        let links = ImageLinks {
            output: out.clone(),
            statics: "s".into(),
            objects: Vec::new(),
            rlibs: Vec::new(),
            cold_compile: true,
            snap_stamp: String::new(),
        };
        keep_snapshot(&dir, &out, links).unwrap();
        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(&dir.snap).unwrap().set_modified(past).unwrap();
        let snap_mtime = std::fs::metadata(&dir.snap).unwrap().modified().unwrap();

        let GraftVerdict::Patched { image, roots } = graft(&dir, &out, &[], &[], false) else {
            panic!("empty graft should succeed");
        };
        assert_eq!(roots, 0);
        let twin_mtime = std::fs::metadata(&image).unwrap().modified().unwrap();
        assert!(twin_mtime > snap_mtime, "expected twin mtime ({twin_mtime:?}) > snap mtime ({snap_mtime:?})");
        let _ = std::fs::remove_file(&image);
    }

    #[test]
    fn pending_snapshot_completes_on_demand_and_fails_closed_if_output_changed() {
        let deps = scratch("pending-snap");
        let out = deps.join("app-pending");
        std::fs::write(&out, b"linked-exe-v1").unwrap();
        let dir = ImageDir::of(&out);
        whizzler_depot::mint_owner_dirs(&dir.dir).unwrap();
        let links = ImageLinks {
            output: out.clone(),
            statics: "stat-1".into(),
            objects: vec![("main.o".into(), "aa".repeat(32))],
            rlibs: Vec::new(),
            cold_compile: true,
            snap_stamp: String::new(),
        };
        let stamp = artifact_stamp(&out);
        whizzler_depot::swap_in_owner_note(
            &dir.pending_links(),
            render_pending_snapshot(&stamp, &links).as_bytes(),
        )
        .unwrap();
        assert!(dir.pending_links().exists() && !dir.links.exists() && !dir.snap.exists());

        // `ImageLinks::read` completes the deferred snapshot on demand and cleans up pending file.
        let read = ImageLinks::read(&dir).expect("pending snapshot must complete on read");
        assert_eq!(read.statics, "stat-1");
        assert!(dir.snap.exists() && dir.links.exists() && !dir.pending_links().exists());
        assert_eq!(std::fs::read(&dir.snap).unwrap(), b"linked-exe-v1");

        // If `output` changed before completion, pending snapshot must fail closed.
        dir.forget();
        whizzler_depot::swap_in_owner_note(
            &dir.pending_links(),
            render_pending_snapshot(&stamp, &links).as_bytes(),
        )
        .unwrap();
        std::fs::write(&out, b"overwritten-exe-v2-longer").unwrap();
        assert!(ImageLinks::read(&dir).is_none(), "mutated output must fail closed");
        assert!(!dir.pending_links().exists() && !dir.links.exists());
    }
}
