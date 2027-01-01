//! Verified content-hashed no-op seal (`<shelf>/.wz-noop-seal`), `--target-dir`
//! extraction, and dirty-worktree ancestor seeding helpers for whole-tree casts.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::sha256::Sha256;

use crate::fsguard::{
    open_regular_unfollowed, read_capped, regular_stamp_of_file, set_mtime_unfollowed, stamp_has_quiesced,
    swap_in_owner_note, InodeStamp,
};
use crate::hexkey::HexKey;
use crate::layout::Depot;

use super::codec::{artifact_rel_is_safe, CastRecord, SeenInput, SeenPrint};
use super::gitdir::{empty_gitlink, tracked_entries, tracked_paths};
use super::inputs::{
    env_inputs, frozen_prefixes, gather_check_outputs_and_env, gather_seen_with_seeds, print_of, seen_path,
    SeenScope, StatSeed,
};
use super::{
    env_of, CaptureScene, CastPlan, HEAD_MARK_LEAF, NOOP_SEAL_FORMAT, NOOP_SEAL_LEAF,
    NOOP_SEAL_LIMIT_BYTES, WORDS_END,
};

/// Maximum tracked file count eligible for sealing. Repositories above this threshold
/// fail closed (skip sealing) rather than silently omitting tracked files.
const NOOP_SEAL_MAX_TRACKED_FILES: usize = 20_000;

/// Extracts the last `--target-dir <DIR>` / `--target-dir=<DIR>` value before `--`.
pub(super) fn target_dir_from_words(cargo_words: &[OsString]) -> Option<OsString> {
    let mut found = None;
    let mut i = 0usize;
    while i < cargo_words.len() {
        let word = &cargo_words[i];
        if word == WORDS_END {
            break;
        }
        if word == "--target-dir" {
            if let Some(val) = cargo_words.get(i + 1).filter(|v| !v.is_empty()) {
                found = Some(val.clone());
                i += 2;
                continue;
            }
        } else if let Some(val) = word.to_str().and_then(|s| s.strip_prefix("--target-dir=")).filter(|v| !v.is_empty()) {
            found = Some(OsString::from(val));
        }
        i += 1;
    }
    found
}

/// Non-regular watched input stored inside [`NoopSeal`] so directory listings, missing
/// files (negative watches), and symlinks are strictly verified on no-op seal hits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum SealedWatch {
    EmptyGitlink { path: String },
    Dir { path: String, key: HexKey },
    Missing { path: String },
    Link { path: String, target: String },
}

/// Verified content-hashed no-op seal stored at `<shelf>/.wz-noop-seal`.
/// Replaces blind `.wz-cast-head` bailouts with cryptographic verification of:
/// - `bound` key (exact command, profile, target, toolchain, flags, configs, Cargo.lock, HEAD)
/// - watched environment values
/// - shelf output `InodeStamp`s
/// - tracked/seen/external regular input SHA-256 + `InodeStamp`s (sound on same-size/mtime edits)
/// - non-regular watches (`Dir`, `Missing`, `Link`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NoopSeal {
    pub(super) bound: HexKey,
    pub(super) head: String,
    pub(super) tree: String,
    pub(super) subcommand: String,
    pub(super) artifacts: usize,
    pub(super) outputs: Vec<(String, InodeStamp)>,
    seen_digest: HexKey,
    pub(super) inputs: Vec<(String, HexKey, InodeStamp)>,
    pub(super) watches: Vec<SealedWatch>,
    pub(super) env: Vec<(String, Option<String>)>,
}

impl NoopSeal {
    fn encode(&self) -> Vec<u8> {
        let stamp_json = |s: &InodeStamp| {
            serde_json::json!([
                s.dev,
                s.ino,
                s.len,
                s.mtime_ns.to_string(),
                s.ctime_ns.to_string(),
            ])
        };
        let outputs: Vec<serde_json::Value> = self
            .outputs
            .iter()
            .map(|(rel, s)| serde_json::json!([rel, stamp_json(s)]))
            .collect();
        let inputs: Vec<serde_json::Value> = self
            .inputs
            .iter()
            .map(|(path, sha, s)| serde_json::json!([path, sha.as_str(), stamp_json(s)]))
            .collect();
        let watches: Vec<serde_json::Value> = self
            .watches
            .iter()
            .map(|w| match w {
                SealedWatch::EmptyGitlink { path } => serde_json::json!(["gitlink", path]),
                SealedWatch::Dir { path, key } => serde_json::json!(["dir", path, key.as_str()]),
                SealedWatch::Missing { path } => serde_json::json!(["missing", path]),
                SealedWatch::Link { path, target } => serde_json::json!(["link", path, target]),
            })
            .collect();
        let env: Vec<serde_json::Value> = self
            .env
            .iter()
            .map(|(k, v)| serde_json::json!([k, v]))
            .collect();
        let mut doc = serde_json::json!({
            "wz_noop_seal": NOOP_SEAL_FORMAT,
            "bound": self.bound.as_str(),
            "head": self.head,
            "subcommand": self.subcommand,
            "artifacts": self.artifacts,
            "outputs": outputs,
            "seen_digest": self.seen_digest.as_str(),
            "inputs": inputs,
            "watches": watches,
            "env": env,
        });
        if !self.tree.is_empty() {
            doc["tree"] = serde_json::Value::String(self.tree.clone());
        }
        doc.to_string().into_bytes()
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let doc: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if doc.get("wz_noop_seal")?.as_u64()? != NOOP_SEAL_FORMAT {
            return None;
        }
        let parse_stamp = |v: &serde_json::Value| -> Option<InodeStamp> {
            Some(InodeStamp {
                dev: v.get(0)?.as_u64()?,
                ino: v.get(1)?.as_u64()?,
                len: v.get(2)?.as_u64()?,
                mtime_ns: v.get(3)?.as_str()?.parse().ok()?,
                ctime_ns: v.get(4)?.as_str()?.parse().ok()?,
            })
        };
        let mut outputs = Vec::new();
        for row in doc.get("outputs")?.as_array()? {
            outputs.push((row.get(0)?.as_str()?.to_string(), parse_stamp(row.get(1)?)?));
        }
        let mut inputs = Vec::new();
        for row in doc.get("inputs")?.as_array()? {
            inputs.push((
                row.get(0)?.as_str()?.to_string(),
                HexKey::parse(row.get(1)?.as_str()?)?,
                parse_stamp(row.get(2)?)?,
            ));
        }
        let mut watches = Vec::new();
        for row in doc.get("watches")?.as_array()? {
            let kind = row.get(0)?.as_str()?;
            let path = row.get(1)?.as_str()?.to_string();
            match kind {
                "gitlink" => watches.push(SealedWatch::EmptyGitlink { path }),
                "dir" => watches.push(SealedWatch::Dir {
                    path,
                    key: HexKey::parse(row.get(2)?.as_str()?)?,
                }),
                "missing" => watches.push(SealedWatch::Missing { path }),
                "link" => watches.push(SealedWatch::Link {
                    path,
                    target: row.get(2)?.as_str()?.to_string(),
                }),
                _ => return None,
            }
        }
        let mut env = Vec::new();
        for row in doc.get("env")?.as_array()? {
            let k = row.get(0)?.as_str()?.to_string();
            let v = match row.get(1)? {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Null => None,
                _ => return None,
            };
            env.push((k, v));
        }
        let tree = doc.get("tree").map_or(Some(""), serde_json::Value::as_str)?;
        if !tree.is_empty() && !super::codec::is_tree_id(tree) {
            return None;
        }
        Some(NoopSeal {
            bound: HexKey::parse(doc.get("bound")?.as_str()?)?,
            head: doc.get("head")?.as_str()?.to_string(),
            tree: tree.to_owned(),
            subcommand: doc.get("subcommand")?.as_str()?.to_string(),
            artifacts: doc.get("artifacts")?.as_u64()? as usize,
            outputs,
            seen_digest: HexKey::parse(doc.get("seen_digest")?.as_str()?)?,
            inputs,
            watches,
            env,
        })
    }

    fn matches_scene(&self, scene: &CaptureScene) -> bool {
        self.bound == scene.bound && self.head == scene.head && self.subcommand == scene.subcommand
    }

    // Tracked files and links can be present in addition to the recorder's inputs.
    fn covers_inputs(&self, inputs: &SealInputs) -> bool {
        let files: HashMap<_, _> = self.inputs.iter().map(|(path, key, _)| (Path::new(path), key)).collect();
        let watches: HashSet<_> = self.watches.iter().collect();
        inputs.files.iter().all(|(path, key)| {
            key.as_ref().is_some_and(|key| files.get(path.as_path()).copied() == Some(key))
        }) && inputs.watches.iter().all(|watch| watches.contains(watch))
    }
}

pub(super) fn read_noop_seal(shelf: &Path) -> Option<NoopSeal> {
    let path = shelf.join(NOOP_SEAL_LEAF);
    let (mut file, _meta) = open_regular_unfollowed(&path).ok()?;
    let bytes = read_capped(&mut file, NOOP_SEAL_LIMIT_BYTES).ok()?;
    NoopSeal::decode(&bytes)
}

pub(super) fn sealed_tree(shelf: &Path, bound: &HexKey, head: &str) -> Option<String> {
    let seal = read_noop_seal(shelf)?;
    (seal.bound == *bound && seal.head == head && !seal.tree.is_empty()).then_some(seal.tree)
}

pub(super) fn seal_matches_record_watches(scene: &CaptureScene, record: &CastRecord) -> bool {
    let Some(seal) = read_noop_seal(&scene.shelf) else { return false };
    seal.matches_scene(scene)
        && classify_seen_inputs(&scene.checkout_top, &record.seen, &record.external)
            .is_some_and(|inputs| seal.seen_digest == inputs.digest() && seal.covers_inputs(&inputs))
}

fn stamp_regular_file(path: &Path) -> Option<InodeStamp> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    {
        InodeStamp::at(path).ok()
    }
    #[cfg(not(windows))]
    {
        Some(InodeStamp::of(&meta))
    }
}

struct SealInputs {
    files: BTreeMap<PathBuf, Option<HexKey>>,
    watches: Vec<SealedWatch>,
}

impl SealInputs {
    // Bind the exact recorder inputs before tracked files and links augment the seal.
    fn digest(&self) -> HexKey {
        let mut hash = Sha256::new();
        hash.field("whizzler-noop-seen/k1");
        for (path, key) in &self.files {
            hash.field("file");
            hash.field(path.as_os_str().as_encoded_bytes());
            // The empty field denotes None. A present key always has 64 digits.
            hash.field(key.as_ref().map_or("", HexKey::as_str));
        }
        let mut watches: Vec<_> = self.watches.iter().map(|watch| match watch {
            SealedWatch::EmptyGitlink { path } => (path, "gitlink", ""),
            SealedWatch::Dir { path, key } => (path, "dir", key.as_str()),
            SealedWatch::Missing { path } => (path, "missing", ""),
            SealedWatch::Link { path, target } => (path, "link", target.as_str()),
        }).collect();
        watches.sort_unstable();
        for (path, kind, payload) in watches {
            hash.field(kind);
            hash.field(path);
            hash.field(payload);
        }
        HexKey::from_digest(&hash.finish())
    }
}

// Keep the path order deterministic even when the last chunk finishes first.
fn map_inputs<T: Sync, R: Send>(
    inputs: &[T],
    visit: impl Fn(&T) -> Option<R> + Sync,
) -> Option<Vec<R>> {
    let run = |chunk: &[T]| chunk.iter().map(&visit).collect::<Option<Vec<_>>>();
    let workers = if inputs.len() >= 16 {
        std::thread::available_parallelism().map_or(1, usize::from).min(inputs.len())
    } else {
        1
    };
    if workers == 1 {
        return run(inputs);
    }
    std::thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(workers);
        for chunk in inputs.chunks(inputs.len().div_ceil(workers)) {
            jobs.push(std::thread::Builder::new().spawn_scoped(scope, move || run(chunk)).ok()?);
        }
        let mut rows = Vec::with_capacity(inputs.len());
        for job in jobs {
            rows.extend(job.join().ok()??);
        }
        Some(rows)
    })
}

// Bind the digest to the file we statted, including across a concurrent replacement.
fn stable_digest(path: &Path, stamp: InodeStamp) -> Option<HexKey> {
    let (mut file, meta) = open_regular_unfollowed(path).ok()?;
    if regular_stamp_of_file(&file, &meta)? != stamp {
        return None;
    }
    let (sha, len) = crate::hexkey::digest_reader(&mut file).ok()?;
    (len == stamp.len && stamp_regular_file(path)? == stamp).then_some(sha)
}

/// Strictly builds and writes `<shelf>/.wz-noop-seal`. Fails closed (removing any stale
/// seal and returning `false`) if:
/// - `output_rels` is empty or contains any unsafe/missing/non-regular path
/// - tracked file enumeration fails or exceeds [`NOOP_SEAL_MAX_TRACKED_FILES`]
/// - any tracked or extra regular input is non-UTF-8, missing, a symlink, or unreadable
/// - any non-regular watch has a non-UTF-8 path.
#[allow(clippy::too_many_arguments)]
fn write_noop_seal_strict<'a>(
    shelf: &Path,
    checkout_top: &Path,
    bound: HexKey,
    head: &str,
    tree: &str,
    subcommand: &str,
    output_rels: impl Iterator<Item = (&'a str, Option<HexKey>)>,
    mut extra: SealInputs,
    seeds: &[StatSeed],
    env_checks: &[(String, Option<String>)],
    finished: Option<SystemTime>,
) -> Option<Vec<(InodeStamp, HexKey)>> {
    let seal_path = shelf.join(NOOP_SEAL_LEAF);
    let fail_closed = || {
        let _ = std::fs::remove_file(&seal_path);
        None
    };
    if subcommand.is_empty() {
        return fail_closed();
    }
    let cutoff = finished.and_then(super::system_time_to_ns);
    let changed = |stamp: &InodeStamp| cutoff.is_some_and(|ns| stamp.mtime_ns >= ns || stamp.ctime_ns >= ns);
    let mut outputs = Vec::with_capacity(output_rels.size_hint().0);
    for (rel, expected) in output_rels {
        if !artifact_rel_is_safe(rel) {
            return fail_closed();
        }
        let path = shelf.join(rel);
        let Some(stamp) = stamp_regular_file(&path) else {
            return fail_closed();
        };
        // A restore or recorder rewrite must seal the very stamp whose content matched the stored object.
        if changed(&stamp) || expected.is_some_and(|key| stable_digest(&path, stamp) != Some(key)) {
            return fail_closed();
        }
        outputs.push((rel.to_owned(), stamp));
    }
    if outputs.is_empty() {
        return fail_closed();
    }

    let Some(tracked) = tracked_entries(checkout_top) else {
        return fail_closed();
    };
    if tracked.len() > NOOP_SEAL_MAX_TRACKED_FILES {
        return fail_closed();
    }

    let seen_digest = extra.digest();
    for (rel, gitlink) in tracked {
        let abs = checkout_top.join(rel);
        if gitlink {
            let Some(path) = abs.to_str().filter(|_| empty_gitlink(&abs)) else {
                return fail_closed();
            };
            extra.watches.push(SealedWatch::EmptyGitlink { path: path.to_owned() });
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&abs) else {
            return fail_closed();
        };
        if meta.file_type().is_symlink() {
            let Some(path_str) = abs.to_str().map(str::to_string) else {
                return fail_closed();
            };
            let Ok(target) = std::fs::read_link(&abs) else {
                return fail_closed();
            };
            let Some(target_str) = target.to_str().map(str::to_string) else {
                return fail_closed();
            };
            extra.watches.push(SealedWatch::Link { path: path_str, target: target_str });
        } else if meta.is_file() {
            extra.files.entry(abs).or_default();
        } else {
            return fail_closed();
        }
    }
    // Only a seed from this gather binds a seen digest to the exact before/after
    // stamp. Unsettled inputs, tracked-only files and restored records still hash.
    let seeds: HashMap<_, _> = seeds.iter()
        .map(|((path, sha), stamp)| (path.as_str(), (sha.as_str(), *stamp)))
        .collect();
    let paths: Vec<_> = extra.files.into_iter().collect();
    let now = SystemTime::now();
    let Some(rows) = map_inputs(&paths, |(path, expected)| {
        let name = path.to_str()?;
        let (stamp, settled) = super::regular_inode_stamp(path, now)?;
        if changed(&stamp) {
            return None;
        }
        let sha = if let Some(key) = expected
            && settled && seeds.get(name) == Some(&(key.as_str(), stamp))
        {
            *key
        } else {
            let key = stable_digest(path, stamp)?;
            if expected.is_some_and(|sha| sha != key) {
                return None;
            }
            key
        };
        Some((name.to_owned(), sha, stamp, settled))
    }) else {
        return fail_closed();
    };
    let mut inputs = Vec::with_capacity(rows.len());
    let mut settled_digests = Vec::with_capacity(rows.len());
    for (name, sha, stamp, settled) in rows {
        if settled && stamp.ino != 0 { settled_digests.push((stamp, sha)); }
        inputs.push((name, sha, stamp));
    }
    if outputs.iter().any(|(rel, stamp)| stamp_regular_file(&shelf.join(rel)) != Some(*stamp)) {
        return fail_closed();
    }

    let seal = NoopSeal {
        bound,
        head: head.to_string(),
        tree: tree.to_owned(),
        subcommand: subcommand.to_string(),
        artifacts: outputs.len(),
        outputs,
        seen_digest,
        inputs,
        watches: extra.watches,
        env: env_checks.to_vec(),
    };
    if !shelf.is_dir() && std::fs::create_dir_all(shelf).is_err() {
        return fail_closed();
    }
    let encoded = seal.encode();
    if encoded.len() as u64 > NOOP_SEAL_LIMIT_BYTES {
        return fail_closed();
    }
    swap_in_owner_note(&seal_path, &encoded).is_ok().then_some(settled_digests)
}

/// Splits recorded `seen` + `external` inputs into regular file paths and non-regular watches
/// (`Dir`, `Missing`, `Link`) without dropping any entry. Returns `None` if any path is non-UTF-8.
fn classify_seen_inputs(
    checkout_top: &Path,
    seen: &[SeenInput],
    external: &[SeenInput],
) -> Option<SealInputs> {
    let mut files = BTreeMap::new();
    let mut watches = Vec::new();
    let mut push_one = |abs: PathBuf, print: &SeenPrint| -> Option<()> {
        match print {
            SeenPrint::File(key) => {
                if let Some(old) = files.insert(abs, Some(*key)) && old != Some(*key) {
                    return None;
                }
            }
            SeenPrint::Dir(key) => {
                let path = abs.to_str()?.to_string();
                watches.push(SealedWatch::Dir { path, key: *key });
            }
            SeenPrint::Gone => {
                let path = abs.to_str()?.to_string();
                watches.push(SealedWatch::Missing { path });
            }
        }
        Some(())
    };
    for s in seen {
        push_one(seen_path(checkout_top, &s.path), &s.print)?;
    }
    for e in external {
        push_one(PathBuf::from(&e.path), &e.print)?;
    }
    Some(SealInputs { files, watches })
}

impl CastPlan {
    /// Retire the local proof when Cargo's diagnostics could not be captured.
    pub fn discard_noop_seal(&self) {
        let _ = std::fs::remove_file(self.shelf.join(NOOP_SEAL_LEAF));
    }

    /// The local seal can be the only record available while shelving is still in flight.
    pub fn seal_watches_ccache(&self) -> bool {
        self.noop_sealed && read_noop_seal(&self.shelf)
            .is_some_and(|s| s.env.iter().any(|(name, _)| name.starts_with("CCACHE_")))
    }
}

impl Depot {
    /// Driver entry point. Retire an old seal on a failed capture, and return
    /// the environment names for synchronous hot-state indexing on success.
    pub fn seal_captured_noop(&self, plan: &CastPlan, listing: &[u8], started: SystemTime, finished: SystemTime) -> Option<BTreeSet<String>> {
        self.seal_captured_noop_with_digests(plan, listing, started, finished).map(|c| c.env_names)
    }

    /// Like [`Self::seal_captured_noop`], also returning settled `(InodeStamp, HexKey)` digests.
    pub fn seal_captured_noop_with_digests(&self, plan: &CastPlan, listing: &[u8], started: SystemTime, finished: SystemTime) -> Option<super::NoopSealCapture> {
        let result = publish_immediate_noop_seal_with_digests(self, plan, listing, started, finished);
        if result.is_none() && !plan.suppressed && !plan.is_dirty_seed() && !plan.is_check() {
            plan.discard_noop_seal();
            super::trace("foreground no-op seal unavailable");
        }
        result
    }
}

// As in hotedit::diagnostics, a summary consumes only the linker warnings
// from this Cargo unit. Any other diagnostic needs Cargo to replay it.
fn accept_linker_warning(msg: &serde_json::Value, pending: &mut usize) -> Option<()> {
    let code = &msg["code"];
    if msg["level"] != "warning" || !msg["spans"].as_array()?.is_empty()
        || (!code.is_null() && code != "linker_messages" && code["code"] != "linker_messages")
    {
        return None;
    }
    if let Some(children) = msg.get("children") {
        for child in children.as_array()? {
            if !matches!(child["level"].as_str(), Some("note" | "help"))
                || !child["spans"].as_array()?.is_empty()
                || child.get("children").is_some_and(|c| !c.as_array().is_some_and(Vec::is_empty))
            {
                return None;
            }
        }
    }
    let text = msg["message"].as_str()?;
    if text.starts_with("linker stderr:") {
        *pending += 1;
    } else {
        let (n, tail) = text.split_once(' ')?;
        let expected = if *pending == 1 { "warning emitted" } else { "warnings emitted" };
        if *pending == 0 || tail != expected || n.parse::<usize>().ok()? != *pending {
            return None;
        }
        *pending = 0;
    }
    Some(())
}

// list_artifacts_for intentionally omits missing files. Require coverage of the
// original names too, even if an entire examples/ or test output directory vanished.
fn require_replayable_listing<'a>(
    plan: &CastPlan,
    listing: &[u8],
    outputs: impl Iterator<Item = &'a str>,
) -> Option<()> {
    let last = listing.rsplit(|b| *b == b'\n').find(|line| !line.trim_ascii().is_empty())?;
    let end: serde_json::Value = serde_json::from_slice(last).ok()?;
    if end["reason"] != "build-finished" || end["success"].as_bool() != Some(true) {
        return None;
    }
    let shelf = std::fs::canonicalize(&plan.shelf).ok()?;
    let present: BTreeSet<_> = outputs.collect();
    let mut parents = HashMap::new();
    let mut pending = HashMap::new();
    for line in listing.split(|&b| b == b'\n').filter(|line| line.trim_ascii().starts_with(b"{")) {
        let msg: serde_json::Value = serde_json::from_slice(line).ok()?;
        if msg["reason"] == "compiler-message" {
            let unit = (msg["package_id"].as_str().map(str::to_owned), msg["target"].to_string());
            accept_linker_warning(&msg["message"], pending.entry(unit).or_default())?;
            continue;
        }
        if msg["reason"] != super::ARTIFACT_REASON || msg["target"]["kind"].as_array()
            .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some(super::CUSTOM_BUILD_KIND)))
        {
            continue;
        }
        for file in msg["filenames"].as_array()? {
            let path = Path::new(file.as_str()?);
            let leaf = path.file_name()?.to_str()?;
            if path.extension().is_some_and(|e| e == super::DEP_INFO_EXT)
                || super::companion::is_trim_paths_sidecar(leaf)
            {
                continue;
            }
            let parent = path.parent()?;
            let dir = if let Ok(dir) = parent.strip_prefix(&plan.shelf) {
                dir
            } else {
                let real = parents.entry(parent.to_owned()).or_insert_with(|| super::canonical_longest_existing(parent));
                let Ok(dir) = real.strip_prefix(&shelf) else { continue };
                dir
            };
            if plan.is_check() {
                if path.extension().is_none_or(|ext| ext != "rmeta") {
                    continue;
                }
            } else if !plan.test_mode && !dir.as_os_str().is_empty() && dir != Path::new(super::EXAMPLES_DIR) {
                continue;
            }
            let rel = dir.join(leaf).to_str()?.replace('\\', "/");
            if artifact_rel_is_safe(&rel)
                && (!present.contains(rel.as_str()) || !std::fs::symlink_metadata(path).ok()?.is_file())
            {
                return None;
            }
        }
    }
    Some(())
}

/// Add explicit checkout watches (including ignored Git refs and missing files)
/// to the same record used by both the seal and the recorder. Keep outside paths
/// for the foreground time check, even if dep-info already named them.
pub(super) fn append_checkout_script_watches(
    checkout_top: &Path,
    checkout_given: &Path,
    yard: &Path,
    listing: &[u8],
    now: SystemTime,
    seen: &mut Vec<SeenInput>,
    stat_seeds: &mut Vec<StatSeed>,
) -> Result<Vec<PathBuf>, super::CaptureStop> {
    use super::CaptureStop::NotRecorded;

    // gather_for resolves and validates outside feeds with the Cargo environment's
    // frozen roots. Only the explicit watches are needed from this pass.
    let (scripts, _) = super::ScriptWatch::collect_with_feeds(listing, checkout_top, yard, &[])
        .map_err(NotRecorded)?;
    let volatile = super::inputs::volatile_git_paths(checkout_top);
    // A workspace nested in a checkout is not an alias for the checkout root.
    let alias = (checkout_given != checkout_top
        && std::fs::canonicalize(checkout_given).ok().as_deref() == Some(checkout_top))
        .then_some(checkout_given);
    let mut watches = BTreeSet::new();
    for path in scripts.into_iter().filter_map(|s| s.watched).flatten() {
        let path = if path.starts_with(checkout_top) {
            path
        } else if let Some(rel) = alias.and_then(|root| path.strip_prefix(root).ok()) {
            checkout_top.join(rel)
        } else if let (Some(parent), Some(leaf)) = (path.parent(), path.file_name()) {
            // The recorder may only know tree_top. Resolve checkout aliases in
            // the parent, leaving the watched leaf itself unfollowed.
            super::canonical_longest_existing(parent).join(leaf)
        } else {
            path
        };
        if !path.starts_with(yard) && !super::inputs::matches_volatile_git(&path, &volatile) {
            watches.insert(path);
        }
    }

    if watches.is_empty() {
        return Ok(Vec::new());
    }
    let known: BTreeSet<_> = seen.iter().map(|s| seen_path(checkout_top, &s.path)).collect();
    for path in &watches {
        let Ok(rel) = path.strip_prefix(checkout_top) else { continue };
        if known.contains(path) {
            continue;
        }
        let (print, seed) = match std::fs::symlink_metadata(path) {
            Ok(m) if m.is_file() || m.is_dir() => {
                super::inputs::print_of_with_seed_scoped(path, yard, Some(checkout_top), now)
                    .map_err(NotRecorded)?
            }
            Ok(_) => return Err(NotRecorded(format!("unsupported script watch {}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (SeenPrint::Gone, None),
            Err(e) => return Err(NotRecorded(format!("{}: {e}", path.display()))),
        };
        let rel = rel.to_str().ok_or_else(|| NotRecorded(format!("{} is not UTF-8", path.display())))?;
        let path = if rel.is_empty() { "." } else { rel }.to_owned();
        seen.push(SeenInput { path, print });
        stat_seeds.extend(seed);
    }
    seen.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    Ok(watches.into_iter().collect())
}

// Check after fingerprinting. Directory mtimes alone miss edits to existing
// children. For a negative watch a deletion changes the nearest surviving parent.
fn guard_watch(path: &Path, yard: &Path, checkout_git: &Path, started: SystemTime) -> Option<()> {
    let mut root = path;
    let meta = loop {
        match std::fs::symlink_metadata(root) {
            Ok(meta) => break meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => root = root.parent()?,
            Err(_) => return None,
        }
    };
    let mut stack = vec![(root.to_owned(), meta)];
    while let Some((entry, meta)) = stack.pop() {
        if !meta.is_dir() && !meta.is_file() {
            return None;
        }
        #[cfg(windows)]
        let stamp = InodeStamp::at(&entry).ok()?;
        #[cfg(not(windows))]
        let stamp = InodeStamp::of(&meta);
        if !stamp_has_quiesced(stamp, started) {
            return None;
        }
        if root != path {
            return meta.is_dir().then_some(());
        }
        if meta.is_dir() {
            for child in std::fs::read_dir(entry).ok()? {
                let child = child.ok()?;
                let child_path = child.path();
                if child_path != checkout_git && child_path != yard {
                    let child_meta = std::fs::symlink_metadata(&child_path).ok()?;
                    stack.push((child_path, child_meta));
                }
            }
        }
    }
    Some(())
}

/// Publish only the local proof, without storing objects, taking the cast latch or running Cargo.
#[cfg(test)]
pub fn publish_immediate_noop_seal(depot: &Depot, plan: &CastPlan, listing: &[u8], started: SystemTime, finished: SystemTime) -> Option<BTreeSet<String>> {
    publish_immediate_noop_seal_with_digests(depot, plan, listing, started, finished).map(|c| c.env_names)
}

fn publish_immediate_noop_seal_with_digests(depot: &Depot, plan: &CastPlan, listing: &[u8], started: SystemTime, finished: SystemTime) -> Option<super::NoopSealCapture> {
    if started > finished || plan.suppressed || plan.is_dirty_seed() || plan.is_check() {
        return None;
    }
    // This is the successful foreground run, so both fresh and newly built units
    // are authoritative. Never infer success from a partial set of artifacts.
    let scene = plan.capture_scene();
    let listed = super::list_artifacts_for(listing, &plan.shelf, plan.test_mode).ok()?;
    require_replayable_listing(plan, listing, listed.iter().map(|item| item.rel.as_str()))?;
    let lookup = |name: &str| env_of(&plan.cargo_env, name);
    // A cold plan can defer cleanliness entirely. Overlap the post-build Git
    // check with gathering, but require both results before publishing anything.
    let (gathered, tree) = std::thread::scope(|scope| {
        let tree = scope.spawn(|| {
            let tree = plan.verify_clean_head_tree().ok()?;
            if !depot.verify_reads() {
                let place = super::GitPlace {
                    checkout_top: plan.checkout_top.clone(),
                    git_dir: plan.git_dir.clone(),
                    common_dir: plan.common_dir.clone(),
                };
                super::index::prepopulate_blob_cache(&depot.base(), &place, finished);
            }
            Some(tree)
        });
        let result = depot.gather_for(&scene, &listed, listing, &lookup, Some(finished));
        let tree = tree.join().ok()??;
        Some((result.map_err(|stop| super::trace(&stop.why())).ok()?, tree))
    })?;

    // Recheck even watches already present in dep-info. External feeds include
    // link inputs too. Visit shared directories just once, after fingerprinting.
    let frozen = frozen_prefixes(&lookup);
    let mut watches: BTreeSet<&Path> = gathered.external.iter().map(|e| Path::new(&e.path)).collect();
    for path in &gathered.script_watches {
        if path.starts_with(&plan.checkout_top) || !frozen.iter().any(|root| path.starts_with(root)) {
            watches.insert(path);
        }
    }
    let checkout_git = plan.checkout_top.join(".git");
    for path in watches {
        guard_watch(path, &plan.yard, &checkout_git, started)?;
    }
    let inputs = classify_seen_inputs(&plan.checkout_top, &gathered.seen, &gathered.external)?;
    write_noop_seal_strict(
        &plan.shelf,
        &plan.checkout_top,
        plan.bound,
        &plan.head,
        &tree,
        &plan.subcommand,
        listed.iter().map(|item| (item.rel.as_str(), None)),
        inputs,
        &gathered.stat_seeds,
        &gathered.env,
        Some(finished),
    ).map(|settled_digests| super::NoopSealCapture {
        env_names: gathered.env.into_iter().map(|(name, _)| name).collect(),
        settled_digests,
    })
}

pub(super) fn write_noop_seal_from_record(plan: &CastPlan, record: &CastRecord) {
    if !plan.dirty_paths.is_empty() || plan.suppressed {
        return;
    }
    let Some(inputs) = classify_seen_inputs(&plan.checkout_top, &record.seen, &record.external) else {
        plan.discard_noop_seal();
        return;
    };
    write_noop_seal_strict(
        &plan.shelf,
        &plan.checkout_top,
        plan.bound,
        &plan.head,
        &record.tree,
        &plan.subcommand,
        record.artifacts.iter().map(|art| (art.rel.as_str(), Some(art.key))),
        inputs,
        &[],
        &record.env,
        None,
    );
}

/// Writes `<shelf>/.wz-noop-seal` from a [`CaptureScene`] (used by BOTH synchronous
/// `record_cast` and asynchronous `cast/recorder.rs` via `publish_cast_with_tree`).
pub(super) fn write_noop_seal_from_scene(scene: &CaptureScene, record: &CastRecord) {
    if scene.subcommand.is_empty() {
        return;
    }
    let Some(inputs) = classify_seen_inputs(&scene.checkout_top, &record.seen, &record.external) else {
        let _ = std::fs::remove_file(scene.shelf.join(NOOP_SEAL_LEAF));
        return;
    };
    // Keep the matching foreground proof, which checked input times against
    // the build start and bound these outputs before the recorder was launched.
    if let Some(seal) = read_noop_seal(&scene.shelf)
        && seal.matches_scene(scene) && seal.tree == record.tree
        && seal.seen_digest == inputs.digest() && seal.covers_inputs(&inputs)
        && seal.env == record.env && seal.outputs.len() == record.artifacts.len()
        && seal.outputs.iter().zip(&record.artifacts).all(|((rel, stamp), art)| {
            *rel == art.rel && stamp_regular_file(&scene.shelf.join(rel)) == Some(*stamp)
        })
    {
        return;
    }
    write_noop_seal_strict(
        &scene.shelf,
        &scene.checkout_top,
        scene.bound,
        &scene.head,
        &record.tree,
        &scene.subcommand,
        record.artifacts.iter().map(|art| (art.rel.as_str(), Some(art.key))),
        inputs,
        &[],
        &record.env,
        None,
    );
}

/// Verifies `<shelf>/.wz-noop-seal` against `plan`:
/// - `plan.dirty_paths` must be empty
/// - `(bound, head, subcommand)` must match exactly
/// - all recorded env values must match `plan.cargo_env`
/// - every sealed shelf output must still exist with identical `InodeStamp`
/// - every sealed regular input must match its recorded content SHA-256 (fast-pathing only on
///   exact `InodeStamp` match including `ctime_ns` AND quiescence, re-hashing otherwise so
///   same-size/mtime edits are ALWAYS caught!)
/// - every sealed non-regular watch (`Dir`, `Missing`, `Link`) must still hold.
pub(super) fn verify_noop_seal(plan: &CastPlan) -> Option<usize> {
    if !plan.dirty_paths.is_empty() {
        return None;
    }
    let seal = read_noop_seal(&plan.shelf)?;
    if seal.bound != plan.bound
        || seal.head != plan.head
        || seal.subcommand != plan.subcommand
        || seal.outputs.is_empty()
    {
        return None;
    }
    for (name, recorded) in &seal.env {
        let now = env_of(&plan.cargo_env, name);
        if now.as_deref() != recorded.as_deref().map(OsStr::new) {
            return None;
        }
    }
    for (rel, expected_stamp) in &seal.outputs {
        if !artifact_rel_is_safe(rel) {
            return None;
        }
        let actual = stamp_regular_file(&plan.shelf.join(rel))?;
        if actual != *expected_stamp {
            return None;
        }
    }
    let now = SystemTime::now();
    map_inputs(&seal.inputs, |(name, expected_sha, expected_stamp)| {
        let path = Path::new(name);
        let (actual, settled) = super::regular_inode_stamp(path, now)?;
        if actual == *expected_stamp && settled {
            return Some(());
        }
        (stable_digest(path, actual)? == *expected_sha).then_some(())
    })?;
    for watch in &seal.watches {
        match watch {
            SealedWatch::EmptyGitlink { path } => {
                if !empty_gitlink(Path::new(path)) {
                    return None;
                }
            }
            SealedWatch::Dir { path, key } => {
                if print_of(Path::new(path), &plan.yard, &plan.checkout_top).ok() != Some(SeenPrint::Dir(*key)) {
                    return None;
                }
            }
            SealedWatch::Missing { path } => {
                if !matches!(std::fs::symlink_metadata(path), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
                    return None;
                }
            }
            SealedWatch::Link { path, target } => {
                let actual = std::fs::read_link(path).ok()?;
                if actual.to_str() != Some(target.as_str()) {
                    return None;
                }
            }
        }
    }
    Some(seal.artifacts)
}

/// True when `shelf` is fresh/cold (missing or contains no prior Cargo/cast artifacts),
/// making it safe to seed from a matching `HEAD` ancestor cast on a dirty worktree.
pub(super) fn shelf_is_cold_for_dirty_seed(shelf: &Path) -> bool {
    if !shelf.is_dir() {
        return true;
    }
    if shelf.join(HEAD_MARK_LEAF).exists()
        || shelf.join(NOOP_SEAL_LEAF).exists()
        || shelf.join(".fingerprint").is_dir()
        || shelf.join("incremental").is_dir()
    {
        return false;
    }
    std::fs::read_dir(shelf).map_or(true, |mut rd| rd.next().is_none())
}

/// Computes a safe past timestamp strictly older (`- 2s`) than the oldest dirty file in
/// `dirty_paths` (and strictly older than `now - 2s`). If any dirty path was deleted or
/// cannot be stat'd, returns `now - 60s` so Cargo never treats seeded outputs as newer.
pub(super) fn dirty_seed_stamp_time(checkout_top: &Path, dirty_paths: &[String]) -> SystemTime {
    let now = SystemTime::now();
    let floor_now = now.checked_sub(Duration::from_secs(2)).unwrap_or(SystemTime::UNIX_EPOCH);
    let mut oldest: Option<SystemTime> = None;
    for rel in dirty_paths {
        let Ok(meta) = std::fs::symlink_metadata(checkout_top.join(rel)) else {
            return now.checked_sub(Duration::from_secs(60)).unwrap_or(SystemTime::UNIX_EPOCH);
        };
        let Ok(mtime) = meta.modified() else {
            return now.checked_sub(Duration::from_secs(60)).unwrap_or(SystemTime::UNIX_EPOCH);
        };
        oldest = Some(match oldest {
            Some(cur) => cur.min(mtime),
            None => mtime,
        });
    }
    oldest
        .and_then(|t| t.checked_sub(Duration::from_secs(2)))
        .map_or(floor_now, |t| t.min(floor_now))
}

/// Hardens a dirty-seeded shelf so Cargo ALWAYS recompiles every workspace crate affected
/// by `plan.dirty_paths` while preserving third-party dependency fingerprints and rlibs:
/// 1. Removes clean-tree marks (`.wz-cast-head`, `.wz-noop-seal`).
/// 2. Stamps all restored artifacts (and `.d` sidecars) strictly older than the oldest dirty file.
/// 3. Scrubs `<shelf>/.fingerprint/<pkg>-<hash>/` entries whose dep-info references any file
///    under `plan.checkout_top` (workspace members) or any dirty path, or that lack a readable
///    `dep-*` file (fail closed). Third-party external registry fingerprints stay intact.
pub(super) fn scrub_dirty_seed_shelf(plan: &CastPlan, record: &CastRecord, tree_dir: Option<&Path>) {
    let _ = std::fs::remove_file(plan.shelf.join(HEAD_MARK_LEAF));
    let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));

    let stamp = dirty_seed_stamp_time(&plan.checkout_top, &plan.dirty_paths);
    for art in &record.artifacts {
        if !artifact_rel_is_safe(&art.rel) {
            continue;
        }
        let p = plan.shelf.join(&art.rel);
        let _ = set_mtime_unfollowed(&p, stamp);
    }

    let fp_root = plan.shelf.join(".fingerprint");
    let mut checkout_needles: Vec<Vec<u8>> = Vec::new();
    let push_needle = |needles: &mut Vec<Vec<u8>>, p: &Path| {
        if let Some(s) = p.to_str() {
            let trimmed = s.trim_end_matches(['/', '\\']);
            if !trimmed.is_empty() {
                let b = trimmed.as_bytes().to_vec();
                if !needles.contains(&b) {
                    needles.push(b);
                }
            }
        }
    };
    push_needle(&mut checkout_needles, &plan.checkout_top);
    push_needle(&mut checkout_needles, &plan.checkout_given);
    if let Ok(canon) = std::fs::canonicalize(&plan.checkout_top) {
        push_needle(&mut checkout_needles, &canon);
    }
    let dirty_bytes: Vec<Vec<u8>> = plan
        .dirty_paths
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_bytes().to_vec())
        .collect();

    if let Ok(entries) = std::fs::read_dir(&fp_root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            if fingerprint_should_scrub(&dir, &checkout_needles, &dirty_bytes) {
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    super::seed_tree::scrub_dirty_seed_build_dir(plan, tree_dir, &checkout_needles, &dirty_bytes, contains_subslice);
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Returns `true` if a `.fingerprint/<crate>-<hash>/` directory should be removed during
/// dirty-worktree seeding: true when any `dep-*` file mentions `checkout_top` or a dirty
/// relative path, OR when no readable `dep-*` file exists (fail closed on build scripts /
/// synthetic entries). Third-party registry crates whose `dep-*` only references external
/// registry paths return `false` and stay cached!
fn fingerprint_should_scrub(fp_dir: &Path, checkout_needles: &[Vec<u8>], dirty_bytes: &[Vec<u8>]) -> bool {
    let Ok(entries) = std::fs::read_dir(fp_dir) else {
        return true;
    };
    let mut saw_dep_file = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with("dep-") {
            continue;
        }
        let path = entry.path();
        let Ok(bytes) = std::fs::read(&path) else {
            return true;
        };
        saw_dep_file = true;
        if checkout_needles.iter().any(|n| contains_subslice(&bytes, n))
            || dirty_bytes.iter().any(|d| contains_subslice(&bytes, d))
        {
            return true;
        }
    }
    !saw_dep_file
}

impl Depot {
    /// Writes a verified content-hashed no-op seal in `<shelf>/.wz-noop-seal` after a
    /// successful clean build/check when explicit outputs and extra inputs are provided.
    /// Fails closed (never seals) if `output_rels` is empty or any input cannot be verified.
    pub fn seal_noop(&self, plan: &CastPlan, output_rels: &[String], extra_inputs: &[PathBuf]) {
        if plan.suppressed || !plan.dirty_paths.is_empty() {
            return;
        }
        let Ok(tree) = plan.verify_clean_head_tree() else { return };
        write_noop_seal_strict(
            &plan.shelf,
            &plan.checkout_top,
            plan.bound,
            &plan.head,
            &tree,
            &plan.subcommand,
            output_rels.iter().map(|rel| (rel.as_str(), None)),
            SealInputs {
                files: extra_inputs.iter().cloned().map(|path| (path, None)).collect(),
                watches: Vec::new(),
            },
            &[],
            &[],
            None,
        );
    }

    /// Explicit check sealing for callers that have already vetted the check output.
    pub fn seal_check_noop(&self, plan: &CastPlan) -> bool {
        Self::seal_check(plan, None)
    }

    /// Only a complete, replayable foreground listing can authorize skipping Cargo.
    pub fn seal_check_noop_from_listing(
        &self,
        plan: &CastPlan,
        listing: &[u8],
        started: SystemTime,
        finished: SystemTime,
    ) -> bool {
        Self::seal_check(plan, Some((listing, started, finished)))
    }

    fn seal_check(plan: &CastPlan, capture: Option<(&[u8], SystemTime, SystemTime)>) -> bool {
        if !plan.is_check() {
            return false;
        }
        if !plan.suppressed && !plan.is_dirty_seed() && write_check_seal(plan, capture).is_some() {
            return true;
        }
        plan.discard_noop_seal();
        false
    }
}

fn write_check_seal(plan: &CastPlan, capture: Option<(&[u8], SystemTime, SystemTime)>) -> Option<()> {
    let (outputs, env_names) = gather_check_outputs_and_env(&plan.shelf).ok()?;
    if outputs.is_empty() {
        return None;
    }
    let done = if let Some((listing, started, finished)) = capture {
        if started > finished {
            return None;
        }
        require_replayable_listing(plan, listing, outputs.iter().map(String::as_str))?;
        Some(finished)
    } else {
        None
    };
    let tree = plan.verify_clean_head_tree().ok()?;
    let lookup = |name: &str| env_of(&plan.cargo_env, name);
    let scope = SeenScope {
        checkout_top: &plan.checkout_top,
        tree_top: &plan.tree_top,
        yard: &plan.yard,
        skip_roots: &frozen_prefixes(&lookup),
        tracked: &tracked_paths(&plan.checkout_top)?,
        done,
    };
    let now = done.unwrap_or_else(SystemTime::now);
    let (mut seen, mut seeds) = gather_seen_with_seeds(&plan.shelf, &outputs, &scope, now).ok()?;
    if let Some((listing, started, finished)) = capture {
        let watches = append_checkout_script_watches(
            &plan.checkout_top, &plan.checkout_given, &plan.yard, listing, finished, &mut seen, &mut seeds,
        ).ok()?;
        let checkout_git = plan.checkout_top.join(".git");
        for path in watches {
            // The helper appends only checkout entries. Keep absolute outside watches too.
            if !path.starts_with(&plan.checkout_top) {
                let (print, seed) = super::inputs::print_of_with_seed(&path, &plan.yard, finished).ok()?;
                seen.push(SeenInput { path: path.to_str()?.to_owned(), print });
                seeds.extend(seed);
            }
            guard_watch(&path, &plan.yard, &checkout_git, started)?;
        }
    }
    write_noop_seal_strict(
        &plan.shelf,
        &plan.checkout_top,
        plan.bound,
        &plan.head,
        &tree,
        &plan.subcommand,
        outputs.iter().map(|rel| (rel.as_str(), None)),
        classify_seen_inputs(&plan.checkout_top, &seen, &[])?,
        &seeds,
        &env_inputs(&env_names, &lookup).ok()?,
        done,
    ).map(|_| ())
}

#[cfg(test)]
mod gitlink_tests;

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::time::{Duration, Instant, SystemTime};

    use crate::fsguard::set_mtime_unfollowed;
    #[cfg(target_os = "macos")]
    use super::super::fixture::git;
    use super::super::fixture::scene;
    use super::super::*;

    #[test]
    fn foreground_listing_seals_offline_before_shelving_and_preserves_watches() {
        let mut s = scene("seal-foreground");
        s.words.push("--offline".into());
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let _ = s.fake_build(shelf, b"app");
        let script = shelf.join("build/app-1");
        std::fs::write(script.join("output"), concat!(
            "cargo:rerun-if-env-changed=CCACHE_NODIRECT\n",
            "cargo:rerun-if-changed=.git/HEAD\n",
            "cargo:rerun-if-changed=.git/refs\n",
            "cargo:rerun-if-changed=.git/packed-refs\n",
        )).unwrap();
        let artifact = |fresh: bool| serde_json::json!({
            "reason": "compiler-artifact", "fresh": fresh, "package_id": "app",
            "manifest_path": s.repo.join("Cargo.toml"), "filenames": [shelf.join("app")],
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": script.join("out"),
        });
        let refs = s.repo.join(".git/refs/tags/example");
        let packed = s.repo.join(".git/packed-refs");
        for fresh in [false, true] {
            let listing = format!("{}\n{script}\n{{\"reason\":\"build-finished\",\"success\":true}}\n", artifact(fresh));
            // Simulate a build starting after the fixture's Git writes have settled.
            let start = SystemTime::now() + Duration::from_secs(3);
            let names = s.depot.seal_captured_noop(&plan, listing.as_bytes(), start, start).unwrap();
            assert_eq!(super::sealed_tree(shelf, &plan.bound, &plan.head), tree_of(&s.repo, &plan.head));
            assert!(names.contains("CCACHE_NODIRECT"));
            let mut again = s.plan().unwrap();
            assert!(again.holds_noop_seal() && !again.holds_record() && again.seal_watches_ccache());
            assert!(matches!(s.depot.try_cast(&again, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));
            again.cargo_env.push(("CCACHE_NODIRECT".into(), "changed".into()));
            assert_eq!(verify_noop_seal(&again), None);
            std::fs::write(&refs, b"new tag").unwrap();
            assert_eq!(verify_noop_seal(&plan), None);
            std::fs::remove_file(&refs).unwrap();
            assert_eq!(verify_noop_seal(&plan), Some(1));
            std::fs::write(&packed, b"# pack-refs\n").unwrap();
            assert_eq!(verify_noop_seal(&plan), None);
            std::fs::remove_file(&packed).unwrap();
        }
    }

    #[test]
    fn foreground_seal_requires_every_listed_shelf_output() {
        let s = scene("seal-all-outputs");
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let _ = s.fake_build(shelf, b"app");
        let second = shelf.join("other");
        let example = shelf.join("examples/demo");
        std::fs::create_dir_all(shelf.join("examples")).unwrap();
        std::fs::write(&second, b"other").unwrap();
        std::fs::write(&example, b"demo").unwrap();
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "filenames": [
                shelf.join("app"), second, example, shelf.join("deps/ignored"), s.scratch.join("outside-bin")
            ]
        });
        let listing = format!("{artifact}\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
        let done = SystemTime::now() + Duration::from_secs(3);
        let seal = || s.depot.seal_captured_noop(&plan, listing.as_bytes(), done, done);
        assert!(seal().is_some());
        assert_eq!(verify_noop_seal(&plan), Some(3));
        std::fs::remove_file(&second).unwrap();
        assert!(seal().is_none());
        assert!(read_noop_seal(shelf).is_none());
        std::fs::create_dir(&second).unwrap();
        assert!(seal().is_none());
        std::fs::remove_dir(&second).unwrap();
        std::fs::write(&second, b"replacement").unwrap();
        set_mtime_unfollowed(&second, done + Duration::from_secs(5)).unwrap();
        assert!(seal().is_none());
        set_mtime_unfollowed(&second, done - Duration::from_secs(1)).unwrap();
        assert!(seal().is_some());
        std::fs::remove_dir_all(shelf.join("examples")).unwrap();
        assert!(seal().is_none());
    }

    #[test]
    fn foreground_seal_rejects_script_changes_before_publication() {
        let s = scene("seal-watch-time");
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let _ = s.fake_build(shelf, b"app");
        let script = shelf.join("build/app-1");
        std::fs::write(script.join("output"), concat!(
            "cargo:rerun-if-changed=.git/refs\n",
            "cargo:rerun-if-changed=.git/packed-refs\n",
        )).unwrap();
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app",
            "manifest_path": s.repo.join("Cargo.toml"), "filenames": [shelf.join("app")],
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": script.join("out"),
        });
        let listing = format!("{artifact}\n{script}\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
        let start = SystemTime::now() + Duration::from_secs(3);
        let done = start + Duration::from_secs(10);
        let seal = || s.depot.seal_captured_noop(&plan, listing.as_bytes(), start, done);
        assert!(seal().is_some());
        let tag = s.repo.join(".git/refs/tags/example");
        std::fs::write(&tag, format!("{}\n", plan.head)).unwrap();
        set_mtime_unfollowed(&tag, done + Duration::from_secs(5)).unwrap();
        assert!(seal().is_none());
        std::fs::remove_file(tag).unwrap();
        assert!(seal().is_some());
        let packed = s.repo.join(".git/packed-refs");
        std::fs::write(&packed, b"# pack-refs with: peeled \n").unwrap();
        set_mtime_unfollowed(&packed, start + Duration::from_secs(5)).unwrap();
        assert!(seal().is_none());
        assert!(read_noop_seal(shelf).is_none());
    }

    #[test]
    fn shared_watches_preserve_nested_workspace_paths_and_negative_watches() {
        let s = scene("seal-nested-watches");
        let member = s.repo.join("member");
        let yard = s.repo.join("target");
        let unit = yard.join("build/app-1");
        std::fs::create_dir_all(&unit).unwrap();
        std::fs::create_dir(&member).unwrap();
        std::fs::write(member.join("version"), b"v1").unwrap();
        std::fs::write(unit.join("output"), concat!(
            "cargo:rerun-if-changed=version\n",
            "cargo:rerun-if-changed=missing\n",
            "cargo:rerun-if-changed=../target\n",
            "cargo:rerun-if-changed=../../outside\n",
        )).unwrap();
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app", "manifest_path": member.join("Cargo.toml"),
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": unit.join("out"),
        });
        let listing = format!("{artifact}\n{script}\n");
        let now = SystemTime::now() + Duration::from_secs(5);
        let mut seen = Vec::new();
        let mut seeds = Vec::new();
        for _ in 0..2 {
            let paths = super::append_checkout_script_watches(
                &s.repo, &member, &yard, listing.as_bytes(), now, &mut seen, &mut seeds,
            ).map_err(|stop| stop.why()).unwrap();
            assert_eq!(paths.len(), 3);
            assert!(paths.contains(&s.scratch.join("outside")));
            assert_eq!(seen.len(), 2);
            assert_eq!(seen_path(&s.repo, &seen[0].path), member.join("missing"));
            assert_eq!(seen[0].print, SeenPrint::Gone);
            assert_eq!(seen_path(&s.repo, &seen[1].path), member.join("version"));
            assert!(matches!(seen[1].print, SeenPrint::File(_)));
        }
    }

    #[test]
    fn foreground_seal_guards_existing_children_of_external_script_directories() {
        let s = scene("seal-outside-watch");
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let _ = s.fake_build(shelf, b"app");
        let shared = s.scratch.join("shared");
        std::fs::create_dir(&shared).unwrap();
        let version = shared.join("version");
        std::fs::write(&version, b"v1").unwrap();
        let script = shelf.join("build/app-1");
        std::fs::write(script.join("output"), b"cargo:rerun-if-changed=../shared\n").unwrap();
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app",
            "manifest_path": s.repo.join("Cargo.toml"), "filenames": [shelf.join("app")],
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": script.join("out"),
        });
        let listing = format!("{artifact}\n{script}\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
        let start = SystemTime::now() + Duration::from_secs(5);
        let done = start + Duration::from_secs(10);
        let seal = || s.depot.seal_captured_noop(&plan, listing.as_bytes(), start, done);
        assert!(seal().is_some());
        std::fs::write(&version, b"v2").unwrap();
        set_mtime_unfollowed(&version, start + Duration::from_secs(5)).unwrap();
        assert!(seal().is_none());
        assert!(read_noop_seal(shelf).is_none());
    }

    #[test]
    fn external_watch_guards_in_place_git_head_edits() {
        let root = crate::testkit::scratch_dir("seal-external-git");
        let checkout = root.join("repo");
        let shared = root.join("shared");
        std::fs::create_dir_all(shared.join(".git")).unwrap();
        let head = shared.join(".git/HEAD");
        std::fs::write(&head, b"old").unwrap();
        let start = SystemTime::now() + Duration::from_secs(5);
        let guard = || super::guard_watch(&shared, &checkout.join("target"), &checkout.join(".git"), start);
        assert!(guard().is_some());
        std::fs::write(&head, b"new").unwrap();
        set_mtime_unfollowed(&head, start + Duration::from_secs(1)).unwrap();
        assert!(guard().is_none());
    }

    #[test]
    fn foreground_seal_allows_only_linker_warnings_and_matching_unit_summaries() {
        let s = scene("seal-diagnostics");
        let plan = s.plan().unwrap();
        let listing = String::from_utf8(s.fake_build(plan.shelf(), b"app")).unwrap();
        let done = SystemTime::now() + Duration::from_secs(5);
        let seal = |diagnostics: &str| {
            let bytes = format!("{diagnostics}\n{listing}");
            s.depot.seal_captured_noop(&plan, bytes.as_bytes(), done, done)
        };
        assert!(seal("").is_some());
        let mut warning = serde_json::json!({
            "reason": "compiler-message", "package_id": "app", "target": {"name": "app"},
            "message": {
                "level": "warning", "code": {"code": "unused_variables"}, "spans": [{}],
                "message": "unused variable: `x`", "children": [],
            },
        });
        assert!(seal(&warning.to_string()).is_none());
        assert!(read_noop_seal(plan.shelf()).is_none());
        warning["message"] = serde_json::json!({
            "level": "warning", "code": {"code": "linker_messages"}, "spans": [],
            "message": "linker stderr: ld: warning: x", "children": [{"level": "note", "spans": []}],
        });
        assert!(seal(&warning.to_string()).is_some());
        let mut summary = warning.clone();
        summary["message"] = serde_json::json!({
            "level": "warning", "code": null, "spans": [], "message": "1 warning emitted",
        });
        assert!(seal(&format!("{warning}\n{summary}")).is_some());
        assert!(seal(&format!("{warning}\n{summary}\n{summary}")).is_none());
        summary["target"]["name"] = serde_json::json!("other");
        assert!(seal(&format!("{warning}\n{summary}")).is_none());
        warning["message"]["children"][0]["spans"] = serde_json::json!([{}]);
        assert!(seal(&warning.to_string()).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn watch_guard_refuses_symlinks_and_fifos_in_a_directory() {
        let root = crate::testkit::scratch_dir("seal-watch-special");
        let yard = root.join("target");
        let file = root.join("file");
        std::fs::write(&file, b"regular").unwrap();
        let start = SystemTime::now() + Duration::from_secs(5);
        let guard = || super::guard_watch(&root, &yard, &root.join(".git"), start);
        assert!(guard().is_some());
        let link = root.join("link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(guard().is_none());
        std::fs::remove_file(link).unwrap();
        let fifo = std::ffi::CString::new(root.join("fifo").to_str().unwrap()).unwrap();
        // SAFETY: fifo is a live, NUL-terminated pathname.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        assert!(guard().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn watch_guard_checks_ctime_and_the_parent_of_a_deleted_file() {
        let root = crate::testkit::scratch_dir("seal-watch-ctime");
        let file = root.join("watched");
        let yard = root.join("target");
        let start = SystemTime::now() - Duration::from_secs(60);
        std::fs::write(&file, b"changed").unwrap();
        set_mtime_unfollowed(&file, start - Duration::from_secs(5)).unwrap();
        let git = root.join(".git");
        assert!(super::guard_watch(&file, &yard, &git, start).is_none());
        std::fs::remove_file(&file).unwrap();
        assert!(super::guard_watch(&file, &yard, &git, start).is_none());
    }

    #[test]
    fn parallel_seal_checks_every_input_even_when_mtime_is_restored() {
        let s = scene("seal-parallel");
        let plan = s.plan().unwrap();
        let _ = s.fake_build(plan.shelf(), b"app");
        let files: Vec<_> = (0..35).map(|i| s.scratch.join(format!("extra-{i:02}"))).collect();
        for file in &files {
            std::fs::write(file, b"v1").unwrap();
        }
        s.depot.seal_noop(&plan, &["app".into()], &files);
        let seal = read_noop_seal(plan.shelf()).unwrap();
        assert!(seal.inputs.windows(2).all(|rows| rows[0].0 < rows[1].0));
        assert_eq!(verify_noop_seal(&plan), Some(1));
        let last = files.last().unwrap();
        let mtime = std::fs::metadata(last).unwrap().modified().unwrap();
        std::fs::write(last, b"v2").unwrap();
        set_mtime_unfollowed(last, mtime).unwrap();
        assert_eq!(verify_noop_seal(&plan), None);
        std::fs::remove_file(last).unwrap();
        s.depot.seal_noop(&plan, &["app".into()], &files);
        assert!(read_noop_seal(plan.shelf()).is_none());
    }

    #[test]
    fn foreground_seal_refuses_partial_failed_dirty_and_suppressed_builds() {
        let s = scene("seal-foreground-refused");
        let mut plan = s.plan().unwrap();
        let listing = s.fake_build(plan.shelf(), b"app");
        let publish = |p: &CastPlan, bytes: &[u8]| {
            let now = SystemTime::now();
            super::publish_immediate_noop_seal(&s.depot, p, bytes, now, now)
        };
        let text = std::str::from_utf8(&listing).unwrap();
        let partial = text.split("{\"reason\":\"build-finished\"").next().unwrap();
        assert!(publish(&plan, partial.as_bytes()).is_none());
        assert!(publish(&plan, text.replace("true", "false").as_bytes()).is_none());
        std::fs::write(s.repo.join("src/main.rs"), b"changed").unwrap();
        assert!(publish(&plan, &listing).is_none());
        std::fs::write(s.repo.join("src/main.rs"), super::super::fixture::MAIN_RS).unwrap();
        plan.suppress();
        assert!(publish(&plan, &listing).is_none());
        assert!(!plan.shelf.join(NOOP_SEAL_LEAF).exists());
    }

    #[test]
    fn check_listing_preserves_script_watches_and_refuses_warnings() {
        let s = scene("check-listing");
        let plan = s.depot.plan_cast(&CastRequest {
            subcommand: "check",
            cargo_words: &["check".into()],
            ..s.request(&s.env)
        }).unwrap();
        let shelf = plan.shelf();
        crate::testkit::sow_files(shelf, &[
            ("deps/libapp.rmeta", b"meta"),
            ("deps/app.d", b"libapp.rmeta: src/main.rs\n"),
            ("build/app-1/output", b"cargo:rerun-if-changed=.git/packed-refs\ncargo:rerun-if-changed=../outside\n"),
        ]);
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app",
            "manifest_path": s.repo.join("Cargo.toml"), "filenames": [shelf.join("deps/libapp.rmeta")],
        });
        let script = serde_json::json!({
            "reason": "build-script-executed", "package_id": "app", "out_dir": shelf.join("build/app-1/out"),
        });
        let start = SystemTime::now() + Duration::from_secs(5);
        let end = r#"{"reason":"build-finished","success":true}"#;
        let seal = |diagnostic: &str| {
            let listing = format!("{diagnostic}\n{artifact}\n{script}\n{end}\n");
            s.depot.seal_check_noop_from_listing(&plan, listing.as_bytes(), start, start)
        };
        assert!(seal(""));
        assert_eq!(verify_noop_seal(&plan), Some(1));
        assert!(super::sealed_tree(shelf, &plan.bound, &plan.head).is_some());
        std::fs::write(&s.outside, b"v2").unwrap();
        assert_eq!(verify_noop_seal(&plan), None);
        assert!(seal(""));
        std::fs::write(s.repo.join(".git/packed-refs"), b"# pack-refs\n").unwrap();
        assert_eq!(verify_noop_seal(&plan), None);
        std::fs::remove_file(s.repo.join(".git/packed-refs")).unwrap();
        assert_eq!(verify_noop_seal(&plan), Some(1));
        let warning = serde_json::json!({
            "reason": "compiler-message", "message": {
                "level": "warning", "code": {"code": "unused_variables"}, "spans": [{}],
                "message": "unused variable: `x`",
            },
        });
        assert!(!seal(&warning.to_string()));
        assert!(read_noop_seal(shelf).is_none());
    }

    #[test]
    fn recorder_rewrite_rejects_replaced_executable() {
        let s = scene("seal-replaced");
        let plan = s.plan().unwrap();
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"old");
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { .. }));
        let record = s.depot.load_cast(&plan.portable).unwrap().record;
        assert_eq!(verify_noop_seal(&plan), Some(1));
        let mut legacy = read_noop_seal(shelf).unwrap();
        legacy.tree.clear();
        let mut doc: serde_json::Value = serde_json::from_slice(&legacy.encode()).unwrap();
        doc.as_object_mut().unwrap().remove("seen_digest");
        assert!(super::NoopSeal::decode(&serde_json::to_vec(&doc).unwrap()).is_none());
        assert_eq!(super::NoopSeal::decode(&legacy.encode()), Some(legacy));
        std::fs::rename(shelf.join("app"), shelf.join("old-app")).unwrap();
        std::fs::write(shelf.join("app"), b"new").unwrap();
        super::write_noop_seal_from_scene(&plan.capture_scene(), &record);
        assert!(read_noop_seal(shelf).is_none());
    }

    #[test]
    fn check_seal_tracks_both_cargo_layouts_and_their_dep_info() {
        let s = scene("check-mixed-layouts");
        let words = [OsString::from("check")];
        let plan = s.depot.plan_cast(&CastRequest {
            subcommand: "check",
            cargo_words: &words,
            ..s.request(&s.env)
        }).unwrap();
        let shelf = plan.shelf();
        let dep_info = format!("libdemo-abcd.rmeta: {}\n", s.outside.display());
        crate::testkit::sow_files(shelf, &[
            ("build/demo/abcd/out/libdemo-abcd.rmeta", b"new"),
            ("build/demo/abcd/out/demo-abcd.d", dep_info.as_bytes()),
            ("build/demo/abcd/out/generated/extra.rmeta", b"nested"),
            ("build/other/out/ignored.rmeta", b"build script"),
            ("examples/ignored.rmeta", b"example"),
        ]);
        assert!(s.depot.seal_check_noop(&plan));
        assert_eq!(verify_noop_seal(&plan), Some(1));

        crate::testkit::sow_files(shelf, &[
            ("deps/liblegacy.rmeta", b"old"),
            ("deps/legacy.d", b"liblegacy.rmeta: src/main.rs\n"),
        ]);
        assert!(s.depot.seal_check_noop(&plan));
        assert_eq!(verify_noop_seal(&plan), Some(2));
        std::fs::write(&s.outside, b"changed").unwrap();
        assert_eq!(verify_noop_seal(&plan), None);

        assert!(s.depot.seal_check_noop(&plan));
        std::fs::remove_file(shelf.join("build/demo/abcd/out/libdemo-abcd.rmeta")).unwrap();
        assert_eq!(verify_noop_seal(&plan), None);

        // An unrelated, readable legacy .d file cannot vouch for a new output.
        std::fs::write(shelf.join("build/demo/abcd/out/libdemo-abcd.rmeta"), b"new").unwrap();
        std::fs::remove_file(shelf.join("build/demo/abcd/out/demo-abcd.d")).unwrap();
        assert!(!s.depot.seal_check_noop(&plan));
        assert!(!shelf.join(NOOP_SEAL_LEAF).exists());
    }

    #[test]
    fn cast_noop_seal_catches_same_size_mtime_edits_and_supports_check() {
        let s = scene("cast-noop-seal");
        let check_words = vec![OsString::from("check")];
        let plan = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("check plans");
        std::fs::create_dir_all(plan.shelf().join("deps")).unwrap();
        let rmeta = plan.shelf().join("deps/libdemo.rmeta");
        std::fs::write(&rmeta, b"rmeta-bytes").unwrap();
        // Write a real `.d` dep-info referencing an outside `include_str!` file (`s.outside`).
        let depinfo = format!(
            "{}: {} {}\n\n{}:\n",
            rmeta.display(),
            s.repo.join("src/main.rs").display(),
            s.outside.display(),
            s.outside.display(),
        );
        std::fs::write(plan.shelf().join("deps/libdemo.d"), depinfo).unwrap();
        assert!(s.depot.seal_check_noop(&plan), "check seal writes with rmeta + dep-info");

        let again = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("plans with seal");
        assert!(again.holds_noop_seal());
        assert!(matches!(s.depot.try_cast(&again, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));

        // Same-size, same-mtime edit to the outside `include_str!` file MUST invalidate the check seal!
        let orig_mtime = std::fs::metadata(&s.outside).unwrap().modified().unwrap();
        std::fs::write(&s.outside, b"v9").unwrap();
        std::fs::File::options().write(true).open(&s.outside).unwrap().set_modified(orig_mtime).unwrap();
        let tampered = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("plans");
        assert!(matches!(s.depot.try_cast(&tampered, Instant::now(), true), CastTry::NotRestored));

        // Empty outputs must fail closed (never write a seal).
        s.depot.seal_noop(&plan, &[], &[]);
        assert!(!plan.shelf().join(NOOP_SEAL_LEAF).exists());
    }

    #[test]
    fn cast_noop_seal_invalidates_on_watched_dir_edit_and_missing_file_creation_or_deletion() {
        let s = scene("cast-noop-watches");
        let assets = s.scratch.join("outside/assets");
        let asset_file = assets.join("theme.txt");
        let absent_file = s.scratch.join("outside/optional.txt");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(&asset_file, b"v1").unwrap();

        let plan = s.plan().expect("clean plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF watched-app");
        // Reference watched directory + missing optional file + existing outside file in `app.d`.
        let dep_info = format!(
            "{}: {} {} {} {}\n",
            plan.shelf().join("app").display(),
            s.repo.join("src/main.rs").display(),
            assets.display(),
            absent_file.display(),
            s.outside.display(),
        );
        std::fs::write(plan.shelf().join("app.d"), dep_info).unwrap();
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let mut record = s.depot.load_cast(&plan.portable).unwrap().record;
        let capture = plan.capture_scene();
        assert!(super::seal_matches_record_watches(&capture, &record));
        let mut reordered = record.clone();
        reordered.seen.reverse();
        assert!(super::seal_matches_record_watches(&capture, &reordered));
        reordered.seen.retain(|s| !matches!(s.print, SeenPrint::File(_)));
        assert!(!super::seal_matches_record_watches(&capture, &reordered));
        let mut added = record.clone();
        added.seen.push(SeenInput { path: "extra".into(), print: SeenPrint::Gone });
        assert!(!super::seal_matches_record_watches(&capture, &added));

        // Unchanged tree hits NoOpSealed.
        let p1 = s.plan().expect("plans");
        assert!(matches!(s.depot.try_cast(&p1, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));

        // 1. Editing a file inside a watched `SeenPrint::Dir` MUST invalidate the no-op seal!
        std::fs::write(&asset_file, b"v2").unwrap();
        let index = record.seen.iter().position(|s| matches!(s.print, SeenPrint::Dir(_))).unwrap();
        let mut dir = record.seen.remove(index);
        assert!(!super::seal_matches_record_watches(&capture, &record));
        dir.print = print_of(&assets, &plan.yard, &plan.checkout_top).unwrap();
        record.external.push(dir);
        assert!(!super::seal_matches_record_watches(&capture, &record));
        let p2 = s.plan().expect("plans");
        assert!(
            !matches!(s.depot.try_cast(&p2, Instant::now(), true), CastTry::NoOpSealed { .. }),
            "edit inside watched Dir must invalidate NoOpSeal"
        );
        // Restore and re-record cleanly.
        std::fs::write(&asset_file, b"v1").unwrap();
        let p3 = s.plan().expect("plans");
        assert!(matches!(s.depot.record_cast(&p3, &listing), CastRecording::Recorded { artifacts: 1 }));
        assert!(matches!(
            s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true),
            CastTry::NoOpSealed { artifacts: 1 }
        ));

        // 2. Creating a previously-`SeenPrint::Missing` file MUST invalidate the no-op seal!
        std::fs::write(&absent_file, b"now-present").unwrap();
        assert!(
            !matches!(s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true), CastTry::NoOpSealed { .. }),
            "creating a Missing watched file must invalidate NoOpSeal"
        );
        std::fs::remove_file(&absent_file).unwrap();
        assert!(matches!(s.depot.record_cast(&s.plan().unwrap(), &listing), CastRecording::Recorded { artifacts: 1 }));

        // 3. Deleting a watched `include_str!` file MUST invalidate the no-op seal!
        std::fs::remove_file(&s.outside).unwrap();
        assert!(
            !matches!(s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true), CastTry::NoOpSealed { .. }),
            "deleting a watched include_str! file must invalidate NoOpSeal"
        );
    }

    #[test]
    fn cast_dirty_worktree_seeds_cold_shelf_older_than_dirty_files_and_scrubs_workspace_fingerprints() {
        let s = scene("cast-dirty-seed");
        let clean_plan = s.plan().expect("clean plans");
        let listing = s.fake_build(clean_plan.shelf(), b"\x7fELF ancestor-app");
        // Plant both a workspace `.fingerprint` entry (referencing `s.repo`) and a third-party
        // registry `.fingerprint` entry (referencing external `/registry/src/serde/lib.rs`).
        let ws_fp = clean_plan.shelf().join(".fingerprint/demo-1111");
        let dep_fp = clean_plan.shelf().join(".fingerprint/serde-2222");
        std::fs::create_dir_all(&ws_fp).unwrap();
        std::fs::create_dir_all(&dep_fp).unwrap();
        std::fs::write(ws_fp.join("invoked.timestamp"), b"").unwrap();
        // Real Cargo `.fingerprint` dep files record workspace-relative paths (e.g. `src/main.rs`).
        std::fs::write(ws_fp.join("dep-bin-app"), b"dummy: src/main.rs\n").unwrap();
        std::fs::write(dep_fp.join("invoked.timestamp"), b"").unwrap();
        std::fs::write(dep_fp.join("dep-lib-serde"), b"dummy: /cargo-home/registry/src/serde-1.0/src/lib.rs\n").unwrap();

        // Check the scrub decision even on filesystems without directory clones.
        let dirty = [b"src/main.rs".to_vec()];
        assert!(super::fingerprint_should_scrub(&ws_fp, &[], &dirty));
        assert!(!super::fingerprint_should_scrub(&dep_fp, &[], &dirty));

        assert!(matches!(s.depot.record_cast(&clean_plan, &listing), CastRecording::Recorded { artifacts: 1 }));

        // Wipe the shelf to simulate a fresh/cold dirty worktree at the same HEAD whose
        // dirty edit occurred BEFORE seeding (e.g. 5 seconds ago).
        std::fs::remove_dir_all(clean_plan.shelf()).unwrap();
        let dirty_file = s.repo.join("src/main.rs");
        std::fs::write(&dirty_file, b"fn main() { SYNTAX ERROR }\n").unwrap();
        let dirty_mtime = SystemTime::now() - Duration::from_secs(5);
        set_mtime_unfollowed(&dirty_file, dirty_mtime).unwrap();
        let actual_dirty_mtime = std::fs::metadata(&dirty_file).unwrap().modified().unwrap();

        let dirty_plan = s.plan().expect("cold dirty worktree plans ancestor seed");
        assert!(dirty_plan.is_dirty_seed());
        assert_eq!(dirty_plan.dirty_paths(), &["src/main.rs".to_string()]);
        match s.depot.try_cast(&dirty_plan, Instant::now(), true) {
            CastTry::DirtySeeded { artifacts, dirty_paths, .. } => {
                assert_eq!(artifacts, 1);
                assert_eq!(dirty_paths, vec!["src/main.rs".to_string()]);
            }
            _ => panic!("expected DirtySeeded"),
        }
        let app = dirty_plan.shelf().join("app");
        assert_eq!(std::fs::read(&app).unwrap(), b"\x7fELF ancestor-app");
        let app_mtime = std::fs::metadata(&app).unwrap().modified().unwrap();
        assert!(
            app_mtime < actual_dirty_mtime,
            "seeded output mtime ({app_mtime:?}) MUST be strictly older than dirty file mtime ({actual_dirty_mtime:?})"
        );
        assert!(
            !dirty_plan.shelf().join(".fingerprint/demo-1111").exists(),
            "workspace crate fingerprint must be scrubbed so Cargo always recompiles dirty files"
        );
        // Only the macOS clonefile path restores Cargo's fingerprint directory.
        let restored_dep = dirty_plan.shelf().join(".fingerprint/serde-2222");
        if cfg!(target_os = "macos") && !clones_switched_off() {
            assert!(restored_dep.is_dir(), "registry fingerprint should remain intact for fast reuse");
            let dep_ts_mtime = std::fs::metadata(restored_dep.join("invoked.timestamp")).unwrap().modified().unwrap();
            assert!(dep_ts_mtime < actual_dirty_mtime, "retained fingerprint must predate the edit");
        } else {
            assert!(!restored_dep.exists(), "artifact-only restore must leave fingerprint creation to Cargo");
        }
        assert!(!dirty_plan.shelf().join(NOOP_SEAL_LEAF).exists(), "dirty seed never writes a clean no-op seal");
        assert!(!dirty_plan.shelf().join(HEAD_MARK_LEAF).exists(), "dirty seed never writes a clean head mark");
        assert!(matches!(s.depot.record_cast(&dirty_plan, &listing), CastRecording::NotRecorded(_)));
    }

    #[test]
    fn cast_suppressed_plan_never_records_and_lister_words_add_once() {
        let s = scene("cast-sup");
        let mut plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"app");
        plan.suppress();
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::NotRecorded(_)));
        assert!(s.depot.load_cast(&plan.portable).is_none());
        let words = |list: &[&str]| list.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(
            plan.lister_words(&words(&["build", "--release"])),
            words(&["build", "--release", LISTING_FORMAT_WORD, "--quiet"])
        );
        assert_eq!(plan.lister_words(&words(&["build", "-q", "--message-format=json"])), words(&["build", "-q", "--message-format=json"]));
        assert_eq!(
            plan.lister_words(&words(&["build", "--", "--quiet"])),
            words(&["build", LISTING_FORMAT_WORD, "--quiet", "--", "--quiet"])
        );
    }

    #[test]
    fn cast_listing_keeps_only_profile_dir_artifacts() {
        let dir = crate::testkit::scratch_dir("cast-list");
        let shelf = dir.join("debug");
        std::fs::create_dir_all(shelf.join("examples")).unwrap();
        std::fs::create_dir_all(shelf.join("deps")).unwrap();
        for leaf in ["app", "libx.rlib", "examples/demo", "deps/app-1", ".hidden"] {
            std::fs::write(shelf.join(leaf), b"x").unwrap();
        }
        std::fs::create_dir_all(shelf.join("app.dSYM")).unwrap();
        let line = |files: &[&str]| {
            let files: Vec<String> = files.iter().map(|f| shelf.join(f).display().to_string()).collect();
            serde_json::json!({"reason": "compiler-artifact", "filenames": files}).to_string()
        };
        let listing = [
            line(&["app", "app.d", "app.dSYM"]),
            line(&["libx.rlib", "deps/app-1"]),
            line(&["examples/demo", ".hidden"]),
            line(&["app"]),
        ]
        .join("\n");
        let listed = list_artifacts(listing.as_bytes(), &shelf).unwrap();
        let rels: Vec<&str> = listed.iter().map(|l| l.rel.as_str()).collect();
        assert_eq!(rels, ["app", "examples/demo", "libx.rlib"]);
        assert!(list_artifacts(b"{}", &shelf).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_snapshot_skips_mtime_refresh_for_old_seen_dir_and_refreshes_on_touch() {
        if clones_switched_off() {
            return;
        }
        let s = scene("cast-snapshot-seen-dir");
        let assets = s.scratch.join("outside/assets");
        let asset_file = assets.join("sub/theme.txt");
        std::fs::create_dir_all(asset_file.parent().unwrap()).unwrap();
        std::fs::write(&asset_file, b"theme-v1").unwrap();
        let plan = s.plan().expect("plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF dir-seen");
        let dep_info = format!(
            "{}: {} {}\n\n{}:\n",
            shelf.join("app").display(),
            s.repo.join("src/main.rs").display(),
            assets.display(),
            s.repo.join("src/main.rs").display(),
        );
        crate::testkit::sow_files(
            shelf,
            &[
                ("app.d", dep_info.as_bytes()),
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
            ],
        );
        let past = SystemTime::now() - std::time::Duration::from_secs(30);
        for p in [
            s.repo.join("src/main.rs"),
            s.repo.join("Cargo.toml"),
            s.repo.join("Cargo.lock"),
            asset_file.clone(),
            assets.join("sub"),
            assets.clone(),
        ] {
            crate::fsguard::set_mtime_unfollowed(&p, past).unwrap();
        }
        git(&s.repo, &["update-index", "--refresh"]);
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/HEAD"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/index"), past).unwrap();

        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        assert!(
            found.record.seen.iter().chain(found.record.external.iter()).any(|i| matches!(i.print, SeenPrint::Dir(_))),
            "expected recorded SeenPrint::Dir input"
        );

        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: false }
        ));

        let future = SystemTime::now() + std::time::Duration::from_secs(5);
        crate::fsguard::set_mtime_unfollowed(&asset_file, future).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        let replay_touched = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay_touched, replay_touched.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));

        std::fs::write(&asset_file, b"theme-v2").unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        let replay_dirty = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay_dirty, replay_dirty.found.as_ref().unwrap()),
            SnapshotOutcome::Refused(_)
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_whole_shelf_snapshot_skips_bare_area_check_when_unverified() {
        let _env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        let s = scene("cast-snapshot-skip-bare");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let payload = b"\x7fELF snapshot without bare";
        let listing = s.fake_build(shelf, payload);
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let bare_obj = sharded_path(&s.depot.base(), AREA_BARE, &found.record.artifacts[0].key);
        assert!(bare_obj.is_file());
        std::fs::remove_file(&bare_obj).unwrap();

        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        match s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()) {
            SnapshotOutcome::Restored { artifacts: 1, .. } => {}
            other => panic!("expected snapshot restore without AREA_BARE object, got {other:?}"),
        }
        assert_eq!(std::fs::read(shelf.join("app")).unwrap(), payload);

        std::fs::remove_dir_all(shelf).unwrap();
        assert!(s.depot.restore_cast(&replay, &found.key, &found.record).is_err());
    }
}
