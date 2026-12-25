//! Companion bundle for `cast`: persists and restores hot-edit state (`.whizzler-delta/`),
//! splice snapshots/prepared bases (`.wz-splice/`), and `*.trim-paths.json` sidecars
//! alongside each cast record.
//!
//! Large binary blobs (`image.snap`, `image.prepared`, `*.symidx`, `.whizzler-base-rlib`,
//! `.whizzler-base-rmeta`, `.whizzler-abi`, and any referenced `deps/` rlib/exe not already
//! in `CastRecord::artifacts`) are stored content-addressed under `cast-companions/blobs/`
//! using APFS CoW clones (`reflink_or_fail` / `duplicate_into`) for zero extra disk usage.
//! Text/JSON metadata files are templated with distinct `@@wz:shelf@@`, `@@wz:target@@`,
//! `@@wz:tree@@`, and `@@wz:checkout@@` placeholders (at path boundaries, and via JSON
//! value traversal for JSON files) so they restore portably into any worktree path with
//! verified source stamps and recomputed `.wz-splice/<tag>` hashes.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{json, Value};
use wz_runtime::conductor::driver_contract::fnv1a64;
use wz_runtime::conductor::sha256::{hex_of, Sha256};

use super::codec::{leaf_is_safe, BUILD_DIR, DEPS_DIR, EXAMPLES_DIR, OUT_DIR};
use super::{
    read_i128_le, read_u32_le, read_u64_le, CaptureScene, CastPlan, NeedleScan, OBJECT_EXEC_MODE, OBJECT_FILE_MODE,
    RESTORED_EXEC_MODE, RESTORED_FILE_MODE,
};
use crate::cow::{clone_dir_or_fail, clones_switched_off, duplicate_into, reflink_or_fail};
use crate::fsguard::{
    chmod_path, erase_path, has_exec_bit, mint_owner_file, next_seq, open_regular_unfollowed,
    open_unfollowed, read_capped, swap_in_owner_note, InodeStamp,
};
#[cfg(any(not(unix), test))]
use crate::fsguard::set_mtime_unfollowed;
use crate::hexkey::{HexKey, STREAM_CHUNK_BYTES};
use crate::layout::{Depot, AREA_CAST_COMPANIONS, AREA_WZ};

const COMPANION_BLOBS_SUBDIR: &str = "blobs";
const COMPANION_TREES_SUBDIR: &str = "trees";
const BUILD_FINGERPRINTS_SUBDIR: &str = "build-fingerprints";
const BUILD_CUSTOM_SUBDIR: &str = "build-custom";
const BUILD_SCRIPTS_SUBDIR: &str = "build-scripts";
const TREE_MTIMES_LEAF: &str = "tree-mtimes.bin";
const TREE_MTIMES_MAGIC: &[u8; 8] = b"WZTM\x01\0\0\0";
const TREE_MTIMES_LIMIT_BYTES: u64 = 16 << 20;
const TOP_FLAG_FP: u8 = 1 << 0;
const TOP_FLAG_INC: u8 = 1 << 1;
const TOP_FLAG_FP_LEAVES: u8 = 1 << 2;
const UNIT_FLAG_RUN_DIR: u8 = 1 << 0;
const UNIT_FLAG_HAS_OUT_DIR: u8 = 1 << 1;
const UNIT_FLAG_HAS_OUT_TMPL: u8 = 1 << 2;
const UNIT_FLAG_HAS_FP_LEAVES: u8 = 1 << 3;
const UNIT_FLAG_HAS_OUT_LEAVES: u8 = 1 << 4;
const UNIT_FLAG_HAS_STDERR: u8 = 1 << 5;
const FINGERPRINT_TREE_CAP_BYTES: u64 = 128 << 20;
const CUSTOM_BUILD_OUT_CAP_BYTES: u64 = 16 << 20;
const BUILD_SCRIPTS_CAP_BYTES: u64 = 64 << 20;
const INCREMENTAL_TREE_CAP_BYTES: u64 = 64 << 20;
const DELTA_ABI_SIDECAR_FILENAME: &str = ".wz-delta-abi.json";
const DELTA_ABI_SCHEMA_VERSION: u32 = 4;

pub(crate) struct CompanionRestore {
    #[allow(dead_code)]
    pub(crate) restored: usize,
    pub(crate) hot_state_restored: bool,
    pub(crate) hot_shape: Option<String>,
}
const COMPANION_FORMAT: u64 = 2;
const COMPANION_LIMIT_BYTES: u64 = 64 << 20;
const DELTA_DIR: &str = ".whizzler-delta";
const SPLICE_DIR: &str = ".wz-splice";
const PLACEHOLDER_SHELF: &str = "@@wz:shelf@@";
const PLACEHOLDER_TARGET: &str = "@@wz:target@@";
const PLACEHOLDER_TREE: &str = "@@wz:tree@@";
const PLACEHOLDER_CHECKOUT: &str = "@@wz:checkout@@";
const HOT_STATE_WAIT: Duration = Duration::from_millis(400);
const HOT_STATE_POLL: Duration = Duration::from_millis(10);
/// Minimum number of unique source files before hashing in parallel.
const SOURCE_HASH_PARALLEL_FROM: usize = 8;
const SOURCE_HASH_MAX_THREADS: usize = 8;
/// Minimum number of companion build package directories before scanning in parallel.
const TREE_DISCOVER_PARALLEL_FROM: usize = 16;
/// Minimum number of independent companion directory trees before restoring in parallel.
const TREE_RESTORE_PARALLEL_FROM: usize = 4;
const TREE_RESTORE_MAX_THREADS: usize = 8;
/// Minimum number of companion/splice blob restores before restoring in parallel.
const COMPANION_BLOB_PARALLEL_FROM: usize = 16;
const COMPANION_BLOB_MAX_THREADS: usize = 8;
/// Minimum number of restored files before stamping mtimes in parallel.
const MTIME_PARALLEL_FROM: usize = 128;
const MTIME_MIN_PER_THREAD: usize = 64;
const MTIME_MAX_THREADS: usize = 8;
/// Persistent binary stat cache for quiesced source files verified by companion restore.
const COMPANION_STAT_CACHE_DIR: &str = "companion-seen-stat";
const COMPANION_STAT_CACHE_MAGIC: &[u8; 8] = b"WZCP\x01\0\0\0";
const COMPANION_STAT_CACHE_LIMIT_BYTES: u64 = 16 << 20;
const COMPANION_STAT_CACHE_MAX_ENTRIES: usize = 100_000;
const COMPANION_QUIESCENCE: Duration = Duration::from_secs(2);
pub(crate) const COMPANION_STATE_DIGEST_DIR: &str = "companion-state-digest";
#[cfg(target_os = "macos")]
const STATE_DIGEST_MAGIC: &[u8; 8] = b"WZSD\x01\0\0\0";
#[cfg(target_os = "macos")]
const STATE_DIGEST_BYTES: usize = 156;
#[cfg(target_os = "macos")]
const ZERO_INODE_STAMP: InodeStamp = InodeStamp { dev: 0, ino: 0, len: 0, mtime_ns: 0, ctime_ns: 0 };

#[cfg(target_os = "macos")]
struct CompanionStateDigest {
    value: Option<(HexKey, bool, Option<Vec<u8>>)>,
    #[cfg_attr(not(test), allow(dead_code))]
    sidecar_hit: bool,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StateDigestSidecar {
    has_manifest: u8,
    tree_state: u8,
    snapshot_safe: bool,
    manifest_stamp: InodeStamp,
    tree_mtimes_stamp: InodeStamp,
    companion_digest: [u8; 32],
}

#[cfg(target_os = "macos")]
impl StateDigestSidecar {
    fn encode(&self) -> [u8; STATE_DIGEST_BYTES] {
        let mut out = [0u8; STATE_DIGEST_BYTES];
        out[0..8].copy_from_slice(STATE_DIGEST_MAGIC);
        out[8] = self.has_manifest;
        out[9] = self.tree_state;
        out[10] = u8::from(self.snapshot_safe);
        out[11] = 0;
        let write_stamp = |buf: &mut [u8], stamp: InodeStamp| {
            buf[0..8].copy_from_slice(&stamp.dev.to_le_bytes());
            buf[8..16].copy_from_slice(&stamp.ino.to_le_bytes());
            buf[16..24].copy_from_slice(&stamp.len.to_le_bytes());
            buf[24..40].copy_from_slice(&stamp.mtime_ns.to_le_bytes());
            buf[40..56].copy_from_slice(&stamp.ctime_ns.to_le_bytes());
        };
        write_stamp(&mut out[12..68], self.manifest_stamp);
        write_stamp(&mut out[68..124], self.tree_mtimes_stamp);
        out[124..156].copy_from_slice(&self.companion_digest);
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != STATE_DIGEST_BYTES || &bytes[0..8] != STATE_DIGEST_MAGIC {
            return None;
        }
        let has_manifest = bytes[8];
        let tree_state = bytes[9];
        let snapshot_safe = match bytes[10] {
            0 => false,
            1 => true,
            _ => return None,
        };
        if has_manifest > 1 || tree_state > 2 || bytes[11] != 0 {
            return None;
        }
        let mut at = 12usize;
        let mut read_stamp = || -> Option<InodeStamp> {
            Some(InodeStamp {
                dev: read_u64_le(bytes, &mut at)?,
                ino: read_u64_le(bytes, &mut at)?,
                len: read_u64_le(bytes, &mut at)?,
                mtime_ns: read_i128_le(bytes, &mut at)?,
                ctime_ns: read_i128_le(bytes, &mut at)?,
            })
        };
        let manifest_stamp = read_stamp()?;
        let tree_mtimes_stamp = read_stamp()?;
        if (has_manifest == 0 && manifest_stamp != ZERO_INODE_STAMP)
            || (tree_state != 2 && tree_mtimes_stamp != ZERO_INODE_STAMP)
        {
            return None;
        }
        let companion_digest: [u8; 32] = bytes[124..156].try_into().ok()?;
        Some(Self {
            has_manifest,
            tree_state,
            snapshot_safe,
            manifest_stamp,
            tree_mtimes_stamp,
            companion_digest,
        })
    }
}
/// Maximum inline text file size packed directly into the bundle JSON (2 MiB).
const INLINE_FILE_CAP: u64 = 2 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
struct CompanionBlob {
    rel: String,
    key: HexKey,
    size: u64,
    executable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CompanionText {
    rel: String,
    kind: String,
    body: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SpliceEntry {
    output_rel: String,
    old_tag: String,
    links_templated: String,
    blobs: Vec<CompanionBlob>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CompanionBundle {
    splices: Vec<SpliceEntry>,
    blobs: Vec<CompanionBlob>,
    texts: Vec<CompanionText>,
}

impl CompanionBundle {
    fn is_empty(&self) -> bool {
        self.splices.is_empty() && self.blobs.is_empty() && self.texts.is_empty()
    }

    fn encode(&self) -> String {
        let blob_json = |b: &CompanionBlob| {
            json!({
                "rel": b.rel,
                "key": b.key.as_str(),
                "size": b.size,
                "exec": b.executable,
            })
        };
        let splices: Vec<Value> = self
            .splices
            .iter()
            .map(|s| {
                json!({
                    "output_rel": s.output_rel,
                    "old_tag": s.old_tag,
                    "links": s.links_templated,
                    "blobs": s.blobs.iter().map(blob_json).collect::<Vec<_>>(),
                })
            })
            .collect();
        let blobs: Vec<Value> = self.blobs.iter().map(blob_json).collect();
        let texts: Vec<Value> = self
            .texts
            .iter()
            .map(|t| json!({"rel": t.rel, "kind": t.kind, "body": t.body}))
            .collect();
        json!({
            "wz_cast_companion": COMPANION_FORMAT,
            "splices": splices,
            "blobs": blobs,
            "texts": texts,
        })
        .to_string()
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() as u64 > COMPANION_LIMIT_BYTES {
            return None;
        }
        let doc: Value = serde_json::from_slice(bytes).ok()?;
        if doc.get("wz_cast_companion")?.as_u64()? != COMPANION_FORMAT {
            return None;
        }
        let parse_blob = |v: &Value| -> Option<CompanionBlob> {
            Some(CompanionBlob {
                rel: v.get("rel")?.as_str()?.to_string(),
                key: HexKey::parse(v.get("key")?.as_str()?)?,
                size: v.get("size")?.as_u64()?,
                executable: v.get("exec")?.as_bool()?,
            })
        };
        let mut splices = Vec::new();
        for item in doc.get("splices")?.as_array()? {
            let mut sblobs = Vec::new();
            for b in item.get("blobs")?.as_array()? {
                sblobs.push(parse_blob(b)?);
            }
            splices.push(SpliceEntry {
                output_rel: item.get("output_rel")?.as_str()?.to_string(),
                old_tag: item.get("old_tag")?.as_str()?.to_string(),
                links_templated: item.get("links")?.as_str()?.to_string(),
                blobs: sblobs,
            });
        }
        let mut blobs = Vec::new();
        for b in doc.get("blobs")?.as_array()? {
            blobs.push(parse_blob(b)?);
        }
        let mut texts = Vec::new();
        for t in doc.get("texts")?.as_array()? {
            texts.push(CompanionText {
                rel: t.get("rel")?.as_str()?.to_string(),
                kind: t.get("kind")?.as_str()?.to_string(),
                body: t.get("body")?.as_str()?.to_string(),
            });
        }
        Some(CompanionBundle { splices, blobs, texts })
    }

    fn blob_keys(&self) -> Vec<HexKey> {
        let mut out = Vec::with_capacity(self.blobs.len() + self.splices.len() * 4);
        for b in &self.blobs {
            out.push(b.key);
        }
        for s in &self.splices {
            for b in &s.blobs {
                out.push(b.key);
            }
        }
        out
    }
}

/// Returns all companion blob keys referenced by a companion manifest (used by upkeep
/// `audit` and `trim`). Returns `None` if the manifest does not decode.
pub(crate) fn companion_blob_refs(bytes: &[u8]) -> Option<Vec<HexKey>> {
    Some(CompanionBundle::decode(bytes)?.blob_keys())
}

/// Validates a companion relative path: non-empty, forward-slash separated, no `..`, no
/// leading `/`, no `\`, no `:`, no NUL.
fn companion_rel_is_safe(rel: &str) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.ends_with('/') || rel.contains(['\\', ':', '\0']) {
        return false;
    }
    rel.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// Joins a `/`-separated relative path onto `base` using native path separators.
fn join_rel_native(base: &Path, rel: &str) -> PathBuf {
    let mut out = base.to_path_buf();
    for seg in rel.split('/') {
        out.push(seg);
    }
    out
}

/// Ordered longest-first `(from, placeholder)` pairs for path templating, keeping
/// `tree_top` (`@@wz:tree@@`) distinct from `checkout_top` (`@@wz:checkout@@`).
fn template_rules(scene: &CaptureScene) -> Vec<(String, &'static str)> {
    let mut pairs: Vec<(String, &'static str)> = Vec::new();
    let mut push_path = |path: &Path, placeholder: &'static str| {
        for p in [Some(path.to_path_buf()), std::fs::canonicalize(path).ok()].into_iter().flatten() {
            if let Some(s) = p.to_str() {
                let trimmed = s.trim_end_matches(['/', '\\']);
                if !trimmed.is_empty() && !pairs.iter().any(|(existing, _)| existing == trimmed) {
                    pairs.push((trimmed.to_string(), placeholder));
                }
                #[cfg(target_os = "macos")]
                if let Some(unprefixed) = trimmed
                    .strip_prefix("/private")
                    .filter(|rest| rest.starts_with("/var/") || rest.starts_with("/tmp/"))
                    && !pairs.iter().any(|(existing, _)| existing == unprefixed)
                {
                    pairs.push((unprefixed.to_string(), placeholder));
                }
            }
        }
    };
    push_path(&scene.shelf, PLACEHOLDER_SHELF);
    push_path(&scene.yard, PLACEHOLDER_TARGET);
    push_path(&scene.tree_top, PLACEHOLDER_TREE);
    push_path(&scene.checkout_top, PLACEHOLDER_CHECKOUT);
    // Longest prefix first so shelf > target > tree_top > checkout_top.
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    pairs
}

fn is_path_boundary_after(ch: Option<char>) -> bool {
    matches!(
        ch,
        None | Some('/' | '\\' | '"' | '\'' | '\t' | '\n' | '\r' | ' ' | ':' | ',' | ']' | '}' | '=')
    )
}

fn is_path_boundary_before(ch: Option<char>) -> bool {
    matches!(
        ch,
        None | Some('=' | '"' | '\'' | '\t' | '\n' | '\r' | ' ' | ':' | ',' | '[' | '{')
    )
}

/// Replaces `from` with `to` only when `from` sits at valid path boundaries so `/tmp/app`
/// never matches inside `/tmp/app-2`.
fn replace_at_path_boundary(text: &str, from: &str, to: &str) -> String {
    if from.is_empty() || !text.contains(from) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rel_idx) = text[cursor..].find(from) {
        let start = cursor + rel_idx;
        let end = start + from.len();
        let before = text[..start].chars().next_back();
        let after = text[end..].chars().next();
        if is_path_boundary_before(before) && is_path_boundary_after(after) {
            out.push_str(&text[cursor..start]);
            out.push_str(to);
            cursor = end;
        } else {
            // Advance past one character of the non-matching occurrence.
            let step = text[start..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&text[cursor..start + step]);
            cursor = start + step;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

fn template_text(text: &str, rules: &[(String, &'static str)]) -> String {
    let mut out = text.to_string();
    for (from, to) in rules {
        if out.contains(from.as_str()) {
            out = replace_at_path_boundary(&out, from, to);
        }
    }
    out
}

fn expand_text(text: &str, plan: &CastPlan) -> String {
    let shelf = plan.shelf.to_string_lossy();
    let yard = plan.yard.to_string_lossy();
    let tree = plan.tree_top.to_string_lossy();
    let checkout = plan.checkout_top.to_string_lossy();
    let s = replace_at_path_boundary(text, PLACEHOLDER_SHELF, shelf.trim_end_matches(['/', '\\']));
    let s = replace_at_path_boundary(&s, PLACEHOLDER_TARGET, yard.trim_end_matches(['/', '\\']));
    let s = replace_at_path_boundary(&s, PLACEHOLDER_TREE, tree.trim_end_matches(['/', '\\']));
    replace_at_path_boundary(&s, PLACEHOLDER_CHECKOUT, checkout.trim_end_matches(['/', '\\']))
}

fn canonical_or_same(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Recursively transforms all string values and object keys in a parsed JSON value,
/// guaranteeing proper JSON escaping of `\` and `"` on every platform.
fn rewrite_json_strings(val: &mut Value, f: &dyn Fn(&str) -> String) {
    match val {
        Value::String(s) => {
            *s = f(s);
        }
        Value::Array(arr) => {
            for item in arr {
                rewrite_json_strings(item, f);
            }
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                let new_k = f(&k);
                rewrite_json_strings(&mut v, f);
                map.insert(new_k, v);
            }
        }
        _ => {}
    }
}

fn template_json_text(raw: &str, rules: &[(String, &'static str)]) -> String {
    if let Ok(mut doc) = serde_json::from_str::<Value>(raw) {
        rewrite_json_strings(&mut doc, &|s| template_text(s, rules));
        return doc.to_string();
    }
    template_text(raw, rules)
}

fn rewrite_json_strings_checked(val: &mut Value, f: &dyn Fn(&str) -> String) -> bool {
    match val {
        Value::String(s) => {
            *s = f(s);
            true
        }
        Value::Array(arr) => {
            for item in arr {
                if !rewrite_json_strings_checked(item, f) {
                    return false;
                }
            }
            true
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                let new_k = f(&k);
                if !rewrite_json_strings_checked(&mut v, f) {
                    return false;
                }
                if let Some(prev) = map.insert(new_k, v)
                    && &prev != map.get(&f(&k)).unwrap()
                {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

fn template_json_text_checked(raw: &str, rules: &[(String, &'static str)]) -> Option<String> {
    let mut doc = serde_json::from_str::<Value>(raw).ok()?;
    if !rewrite_json_strings_checked(&mut doc, &|s| template_text(s, rules)) {
        return None;
    }
    Some(doc.to_string())
}

fn expand_text_with(text: &str, shelf: &str, yard: &str, tree: &str, checkout: &str) -> String {
    if !text.contains("@@wz:") {
        return text.to_string();
    }
    let s = replace_at_path_boundary(text, PLACEHOLDER_SHELF, shelf);
    let s = replace_at_path_boundary(&s, PLACEHOLDER_TARGET, yard);
    let s = replace_at_path_boundary(&s, PLACEHOLDER_TREE, tree);
    replace_at_path_boundary(&s, PLACEHOLDER_CHECKOUT, checkout)
}

fn expand_json_strings_in_place(val: &mut Value, shelf: &str, yard: &str, tree: &str, checkout: &str) {
    match val {
        Value::String(s) => {
            if s.contains("@@wz:") {
                *s = expand_text_with(s, shelf, yard, tree, checkout);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                expand_json_strings_in_place(item, shelf, yard, tree, checkout);
            }
        }
        Value::Object(map) => {
            if map.keys().any(|k| k.contains("@@wz:")) {
                let old = std::mem::take(map);
                for (k, mut v) in old {
                    let new_k = expand_text_with(&k, shelf, yard, tree, checkout);
                    expand_json_strings_in_place(&mut v, shelf, yard, tree, checkout);
                    map.insert(new_k, v);
                }
            } else {
                for v in map.values_mut() {
                    expand_json_strings_in_place(v, shelf, yard, tree, checkout);
                }
            }
        }
        _ => {}
    }
}

fn expand_json_strings_checked_in_place(val: &mut Value, shelf: &str, yard: &str, tree: &str, checkout: &str) -> bool {
    match val {
        Value::String(s) => {
            if s.contains("@@wz:") {
                *s = expand_text_with(s, shelf, yard, tree, checkout);
            }
            true
        }
        Value::Array(arr) => {
            for item in arr {
                if !expand_json_strings_checked_in_place(item, shelf, yard, tree, checkout) {
                    return false;
                }
            }
            true
        }
        Value::Object(map) => {
            if map.keys().any(|k| k.contains("@@wz:")) {
                let old = std::mem::take(map);
                for (k, mut v) in old {
                    let new_k = expand_text_with(&k, shelf, yard, tree, checkout);
                    if !expand_json_strings_checked_in_place(&mut v, shelf, yard, tree, checkout) {
                        return false;
                    }
                    if let Some(prev) = map.get(&new_k) {
                        if prev != &v {
                            return false;
                        }
                    } else {
                        map.insert(new_k, v);
                    }
                }
            } else {
                for v in map.values_mut() {
                    if !expand_json_strings_checked_in_place(v, shelf, yard, tree, checkout) {
                        return false;
                    }
                }
            }
            true
        }
        _ => true,
    }
}

fn expand_json_value(raw: &str, plan: &CastPlan) -> Option<Value> {
    let mut doc: Value = serde_json::from_str(raw).ok()?;
    let shelf = plan.shelf.to_string_lossy();
    let yard = plan.yard.to_string_lossy();
    let tree = plan.tree_top.to_string_lossy();
    let checkout = plan.checkout_top.to_string_lossy();
    expand_json_strings_in_place(
        &mut doc,
        shelf.trim_end_matches(['/', '\\']),
        yard.trim_end_matches(['/', '\\']),
        tree.trim_end_matches(['/', '\\']),
        checkout.trim_end_matches(['/', '\\']),
    );
    Some(doc)
}

fn expand_json_value_canonical_checked(raw: &str, plan: &CastPlan) -> Option<Value> {
    let mut doc: Value = serde_json::from_str(raw).ok()?;
    let shelf_p = canonical_or_same(&plan.shelf);
    let yard_p = canonical_or_same(&plan.yard);
    let tree_p = canonical_or_same(&plan.tree_top);
    let checkout_p = canonical_or_same(&plan.checkout_top);
    let shelf = shelf_p.to_string_lossy();
    let yard = yard_p.to_string_lossy();
    let tree = tree_p.to_string_lossy();
    let checkout = checkout_p.to_string_lossy();
    if !expand_json_strings_checked_in_place(
        &mut doc,
        shelf.trim_end_matches(['/', '\\']),
        yard.trim_end_matches(['/', '\\']),
        tree.trim_end_matches(['/', '\\']),
        checkout.trim_end_matches(['/', '\\']),
    ) {
        return None;
    }
    Some(doc)
}

fn inode_stamp_of(meta: &std::fs::Metadata) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        format!(
            "{} {} {} {}.{} {}.{}",
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.ctime(),
            meta.ctime_nsec()
        )
    }
    #[cfg(not(unix))]
    {
        let mtime = meta
            .modified()
            .map_or(0, |t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        format!("{} {mtime}", meta.len())
    }
}

/// Same format as `whizzler_conductor::pool::berth::inode_stamp`.
fn inode_stamp(path: &Path) -> String {
    let Ok(meta) = std::fs::metadata(path) else {
        return "missing".to_string();
    };
    inode_stamp_of(&meta)
}

/// Single-`stat` variant of `if path.is_file() { Some(inode_stamp(path)) }`.
fn inode_stamp_if_file(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    meta.is_file().then(|| inode_stamp_of(&meta))
}

/// Same format as `wz_patcher::arm64_macho::file_source_stamp` for `image.prepared.src`.
fn prepared_src_stamp(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!("{}:{}:{}:{}", meta.dev(), meta.ino(), meta.len(), mtime_nanos))
    }
    #[cfg(not(unix))]
    {
        Some(format!("{}:{}", meta.len(), mtime_nanos))
    }
}

type SourceFields = (u64, u128, u64, u64, u128);

fn source_fields_from_meta(meta: &std::fs::Metadata) -> Option<SourceFields> {
    let len = meta.len();
    let mod_ns = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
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

fn stat_source_fields(path: &Path) -> Option<SourceFields> {
    let meta = std::fs::metadata(path).ok()?;
    source_fields_from_meta(&meta)
}

fn source_meta_quiesced_2s(meta: &std::fs::Metadata, now: SystemTime) -> bool {
    let settled = |t: SystemTime| t.checked_add(COMPANION_QUIESCENCE).is_some_and(|ready| ready <= now);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let since_epoch = |secs: i64, nsec: i64| -> Option<SystemTime> {
            let ns = u32::try_from(nsec).ok()?;
            if secs < 0 || ns >= 1_000_000_000 {
                return None;
            }
            SystemTime::UNIX_EPOCH.checked_add(Duration::new(secs as u64, ns))
        };
        let Some(mtime) = since_epoch(meta.mtime(), meta.mtime_nsec()) else { return false };
        let Some(ctime) = since_epoch(meta.ctime(), meta.ctime_nsec()) else { return false };
        settled(mtime) && settled(ctime)
    }
    #[cfg(not(unix))]
    {
        meta.modified().ok().is_some_and(settled)
    }
}

#[cfg(windows)]
fn stamp_quiesced_2s(stamp: InodeStamp, now: SystemTime) -> bool {
    let settled_ns = |ns: i128| -> bool {
        let Ok(ns) = u128::try_from(ns) else { return false };
        let secs = u64::try_from(ns / 1_000_000_000).ok();
        let sub = (ns % 1_000_000_000) as u32;
        secs.and_then(|s| SystemTime::UNIX_EPOCH.checked_add(Duration::new(s, sub)))
            .and_then(|t| t.checked_add(COMPANION_QUIESCENCE))
            .is_some_and(|ready| ready <= now)
    };
    settled_ns(stamp.mtime_ns) && settled_ns(stamp.ctime_ns)
}

fn regular_source_stamp_2s(path: &Path, now: SystemTime) -> Option<(InodeStamp, bool)> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    {
        let stamp = InodeStamp::at(path).ok()?;
        let quiesced = source_meta_quiesced_2s(&meta, now) && stamp_quiesced_2s(stamp, now);
        Some((stamp, quiesced))
    }
    #[cfg(not(windows))]
    {
        let stamp = InodeStamp::of(&meta);
        Some((stamp, source_meta_quiesced_2s(&meta, now)))
    }
}

fn stamp_to_source_fields(stamp: InodeStamp) -> Option<SourceFields> {
    let mod_ns = u128::try_from(stamp.mtime_ns).ok()?;
    #[cfg(unix)]
    let (dev, ino, ctime_ns) = (stamp.dev, stamp.ino, u128::try_from(stamp.ctime_ns).ok()?);
    #[cfg(not(unix))]
    let (dev, ino, ctime_ns) = (0u64, 0u64, 0u128);
    Some((stamp.len, mod_ns, dev, ino, ctime_ns))
}

/// Depot-local binary stat cache mapping regular non-symlink source file path to
/// `(InodeStamp, sha256_digest)` so repeat companion restores avoid re-reading and
/// re-hashing unchanged, 2-second-quiesced source files.
#[derive(Default)]
struct CompanionStatCache {
    entries: HashMap<PathBuf, (InodeStamp, [u8; 32])>,
}

impl CompanionStatCache {
    fn decode(bytes: &[u8]) -> Self {
        if !bytes.starts_with(COMPANION_STAT_CACHE_MAGIC) {
            return Self::default();
        }
        let mut at = COMPANION_STAT_CACHE_MAGIC.len();
        let Some(count) = read_u32_le(bytes, &mut at) else {
            return Self::default();
        };
        let cap = (count as usize).min(COMPANION_STAT_CACHE_MAX_ENTRIES).min(bytes.len() / 92);
        let mut entries = HashMap::with_capacity(cap);
        for _ in 0..count.min(COMPANION_STAT_CACHE_MAX_ENTRIES as u32) {
            let Some(path_len) = read_u32_le(bytes, &mut at) else {
                return Self::default();
            };
            let Some(path_end) = at.checked_add(path_len as usize) else {
                return Self::default();
            };
            let Some(path_bytes) = bytes.get(at..path_end) else {
                return Self::default();
            };
            at = path_end;
            let Ok(path_str) = std::str::from_utf8(path_bytes) else {
                return Self::default();
            };
            let Some(digest_end) = at.checked_add(32) else {
                return Self::default();
            };
            let Some(digest_slice) = bytes.get(at..digest_end) else {
                return Self::default();
            };
            at = digest_end;
            let Ok(digest): Result<[u8; 32], _> = digest_slice.try_into() else {
                return Self::default();
            };
            let (Some(dev), Some(ino), Some(len), Some(mtime_ns), Some(ctime_ns)) = (
                read_u64_le(bytes, &mut at),
                read_u64_le(bytes, &mut at),
                read_u64_le(bytes, &mut at),
                read_i128_le(bytes, &mut at),
                read_i128_le(bytes, &mut at),
            ) else {
                return Self::default();
            };
            entries.insert(PathBuf::from(path_str), (InodeStamp { dev, ino, len, mtime_ns, ctime_ns }, digest));
        }
        Self { entries }
    }

    fn encode(&self) -> Vec<u8> {
        let mut rows: Vec<(&PathBuf, &(InodeStamp, [u8; 32]))> = self.entries.iter().collect();
        if rows.len() > COMPANION_STAT_CACHE_MAX_ENTRIES {
            rows.sort_by_key(|(_, (stamp, _))| std::cmp::Reverse(stamp.ctime_ns));
            rows.truncate(COMPANION_STAT_CACHE_MAX_ENTRIES);
        }
        let mut out = Vec::with_capacity(12 + rows.len() * 140);
        out.extend_from_slice(COMPANION_STAT_CACHE_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut written = 0u32;
        for (path, (stamp, digest)) in rows {
            let Some(path_str) = path.to_str() else { continue };
            let Ok(path_len) = u32::try_from(path_str.len()) else { continue };
            out.extend_from_slice(&path_len.to_le_bytes());
            out.extend_from_slice(path_str.as_bytes());
            out.extend_from_slice(digest);
            out.extend_from_slice(&stamp.dev.to_le_bytes());
            out.extend_from_slice(&stamp.ino.to_le_bytes());
            out.extend_from_slice(&stamp.len.to_le_bytes());
            out.extend_from_slice(&stamp.mtime_ns.to_le_bytes());
            out.extend_from_slice(&stamp.ctime_ns.to_le_bytes());
            written += 1;
        }
        out[COMPANION_STAT_CACHE_MAGIC.len()..COMPANION_STAT_CACHE_MAGIC.len() + 4].copy_from_slice(&written.to_le_bytes());
        out
    }
}

#[cfg(test)]
fn sha256_file_hex(path: &Path) -> Option<String> {
    let mut file = open_unfollowed(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(HexKey::from_digest(&hasher.finish()).as_str().to_string())
}

type ProbeResult = (Option<SourceFields>, Option<String>, bool, Option<(PathBuf, InodeStamp, [u8; 32])>);

/// Opens `path` without following symlinks, inspects its metadata from the same
/// descriptor (TOCTOU-free), and computes its SHA-256 only if it is a regular file
/// whose length matches one of `expected_lens`. When `prev_cache` is provided, a
/// 2-second-quiesced regular non-symlink file whose `InodeStamp` matches returns the
/// cached digest without opening or hashing the file.
fn probe_source_for_hash_cached(
    path: &Path,
    expected_lens: &[u64],
    prev_cache: Option<&CompanionStatCache>,
    now: SystemTime,
) -> ProbeResult {
    let regular_stamp = prev_cache.and_then(|_| regular_source_stamp_2s(path, now));
    if let (Some(cache), Some((stamp, true))) = (prev_cache, regular_stamp)
        && let Some((cached_stamp, cached_digest)) = cache.entries.get(path)
        && *cached_stamp == stamp
        && let Some(fields) = stamp_to_source_fields(stamp)
    {
        let hash = expected_lens
            .contains(&stamp.len)
            .then(|| HexKey::from_digest(cached_digest).as_str().to_string());
        return (Some(fields), hash, true, None);
    }
    let Ok(mut file) = open_unfollowed(path) else {
        return (None, None, false, None);
    };
    let Ok(meta) = file.metadata() else {
        return (None, None, false, None);
    };
    let stat = source_fields_from_meta(&meta);
    if !meta.is_file() || !expected_lens.contains(&meta.len()) {
        return (stat, None, false, None);
    }
    #[cfg(not(windows))]
    let fd_matches_before = regular_stamp.is_some_and(|(before, q)| q && InodeStamp::of(&meta) == before && source_meta_quiesced_2s(&meta, now));
    #[cfg(windows)]
    let fd_matches_before = regular_stamp.is_some_and(|(before, q)| q && meta.len() == before.len);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let Ok(n) = file.read(&mut buf) else {
            return (stat, None, false, None);
        };
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finish();
    let seed = if fd_matches_before && let Some((stamp_before, true)) = regular_stamp {
        #[cfg(not(windows))]
        let unchanged = file
            .metadata()
            .ok()
            .is_some_and(|after| InodeStamp::of(&after) == stamp_before && source_meta_quiesced_2s(&after, now));
        #[cfg(windows)]
        let unchanged = regular_source_stamp_2s(path, now).is_some_and(|(after, q)| q && after == stamp_before);
        unchanged.then(|| (path.to_path_buf(), stamp_before, digest))
    } else {
        None
    };
    (stat, Some(HexKey::from_digest(&digest).as_str().to_string()), false, seed)
}

/// Per-restore cache of source file metadata and SHA-256 digests shared across
/// `refresh_recipe_json` and `refresh_hot_state_json` so every file is hashed at most once.
#[derive(Default)]
struct SourceCheckCache {
    stats: HashMap<PathBuf, Option<SourceFields>>,
    hashes: HashMap<PathBuf, Option<String>>,
    #[cfg(test)]
    hash_calls: usize,
    #[cfg(test)]
    stat_hits: usize,
}

impl SourceCheckCache {
    #[cfg(test)]
    fn prefetch(&mut self, need_hash: &HashMap<PathBuf, Vec<u64>>, need_stat: &HashSet<PathBuf>) {
        let _ = self.prefetch_cached(need_hash, need_stat, None, SystemTime::now());
    }

    fn prefetch_cached(
        &mut self,
        need_hash: &HashMap<PathBuf, Vec<u64>>,
        need_stat: &HashSet<PathBuf>,
        prev_cache: Option<&CompanionStatCache>,
        now: SystemTime,
    ) -> Vec<(PathBuf, InodeStamp, [u8; 32])> {
        let hash_jobs: Vec<(&PathBuf, &[u64])> = need_hash.iter().map(|(p, lens)| (p, lens.as_slice())).collect();
        let mut probed: Vec<(PathBuf, ProbeResult)> = if hash_jobs.len() < SOURCE_HASH_PARALLEL_FROM {
            hash_jobs
                .iter()
                .map(|(path, lens)| ((*path).clone(), probe_source_for_hash_cached(path, lens, prev_cache, now)))
                .collect()
        } else {
            let workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .min(SOURCE_HASH_MAX_THREADS)
                .min(hash_jobs.len());
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(s.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= hash_jobs.len() {
                                break;
                            }
                            let (path, lens) = hash_jobs[i];
                            local.push((path.clone(), probe_source_for_hash_cached(path, lens, prev_cache, now)));
                        }
                        local
                    }));
                }
                let mut all = Vec::with_capacity(hash_jobs.len());
                for handle in handles {
                    if let Ok(local) = handle.join() {
                        all.extend(local);
                    }
                }
                all
            })
        };
        let mut new_seeds = Vec::new();
        for (path, (stat, hash, hit, seed)) in probed.drain(..) {
            #[cfg(test)]
            if hit {
                self.stat_hits += 1;
            } else if hash.is_some() {
                self.hash_calls += 1;
            }
            #[cfg(not(test))]
            let _ = hit;
            if let Some(seed) = seed {
                new_seeds.push(seed);
            }
            if let Some(s) = stat {
                self.stats.insert(path.clone(), Some(s));
            } else if !need_stat.contains(&path) {
                self.stats.insert(path.clone(), None);
            }
            self.hashes.insert(path, hash);
        }
        for path in need_stat {
            if !self.stats.contains_key(path) {
                self.stats.insert(path.clone(), stat_source_fields(path));
            }
        }
        new_seeds
    }

    /// Returns `Some(stat)` iff `on_disk.len == recorded_len` and either the cached
    /// SHA-256 matches `recorded_hash` or (for legacy stamps without a hash) `path`
    /// lies inside the verified-clean `checkout_top`.
    fn stat_and_can_refresh(
        &mut self,
        path: &Path,
        recorded_len: u64,
        recorded_hash: Option<&str>,
        checkout_top: &Path,
    ) -> Option<SourceFields> {
        let stat = match self.stats.get(path) {
            Some(cached) => *cached,
            None => {
                let val = stat_source_fields(path);
                self.stats.insert(path.to_path_buf(), val);
                val
            }
        }?;
        if stat.0 != recorded_len {
            return None;
        }
        let ok = match recorded_hash {
            Some(expected_hex) => {
                if !self.hashes.contains_key(path) {
                    let (_, hash, _, _) = probe_source_for_hash_cached(path, &[recorded_len], None, SystemTime::now());
                    #[cfg(test)]
                    if hash.is_some() {
                        self.hash_calls += 1;
                    }
                    self.hashes.insert(path.to_path_buf(), hash);
                }
                self.hashes.get(path).and_then(Option::as_deref) == Some(expected_hex)
            }
            None => path.starts_with(checkout_top),
        };
        ok.then_some(stat)
    }
}

fn collect_recipe_source_reqs(
    doc: &Value,
    need_hash: &mut HashMap<PathBuf, Vec<u64>>,
    need_stat: &mut HashSet<PathBuf>,
) {
    let Some(base_stamps) = doc.get("base_stamps").and_then(Value::as_object) else {
        return;
    };
    for (key, val) in base_stamps {
        let Some(entry) = val.as_object() else { continue };
        let Some(recorded_len) = entry.get("len").and_then(Value::as_u64) else { continue };
        let has_hash = entry.get("content_hash").and_then(Value::as_str).is_some();
        let path = PathBuf::from(key);
        if has_hash {
            let lens = need_hash.entry(path).or_default();
            if !lens.contains(&recorded_len) {
                lens.push(recorded_len);
            }
        } else {
            need_stat.insert(path);
        }
    }
}

fn collect_stamp_row_reqs(
    rows: &[Value],
    need_hash: &mut HashMap<PathBuf, Vec<u64>>,
    need_stat: &mut HashSet<PathBuf>,
) {
    for row in rows {
        let Some(arr) = row.as_array() else { continue };
        let Some(path_str) = arr.first().and_then(Value::as_str) else { continue };
        let Some(recorded_len) = arr.get(1).and_then(Value::as_u64) else { continue };
        let has_hash = arr.get(6).and_then(Value::as_str).is_some();
        let path = PathBuf::from(path_str);
        if has_hash {
            let lens = need_hash.entry(path).or_default();
            if !lens.contains(&recorded_len) {
                lens.push(recorded_len);
            }
        } else {
            need_stat.insert(path);
        }
    }
}

fn collect_hot_state_source_reqs(
    doc: &Value,
    need_hash: &mut HashMap<PathBuf, Vec<u64>>,
    need_stat: &mut HashSet<PathBuf>,
) {
    if let Some(sources) = doc.get("sources").and_then(Value::as_array) {
        collect_stamp_row_reqs(sources, need_hash, need_stat);
    }
    if let Some(pinned) = doc.get("pinned").and_then(Value::as_array) {
        collect_stamp_row_reqs(pinned, need_hash, need_stat);
    }
}

/// Recomputes the FNV-1a 64-bit sealing trailer of a `whizzler-inputs-v2` file after
/// path expansion.
fn reseal_whizzler_inputs(text: &str) -> String {
    let Some(open) = text.strip_suffix('\n') else {
        return text.to_string();
    };
    let Some((body, trailer)) = open.rfind('\n').map(|at| text.split_at(at + 1)) else {
        return text.to_string();
    };
    let trailer = trailer.strip_suffix('\n').unwrap_or(trailer);
    let fields: Vec<&str> = trailer.split('\t').collect();
    let ["end", m_count, r_count, _old_print] = fields.as_slice() else {
        return text.to_string();
    };
    let print = fnv1a64(body.as_bytes());
    format!("{body}end\t{m_count}\t{r_count}\t{print:016x}\n")
}

/// Waits briefly (bounded at 400 ms) if a detached `__note-hotedit` worker is still
/// finishing `hot-state.json`.
fn wait_for_hot_state(delta_dir: &Path) {
    let pending = delta_dir.join("hot-state.pending");
    let state = delta_dir.join("hot-state.json");
    if !pending.exists() || state.exists() {
        return;
    }
    let deadline = Instant::now() + HOT_STATE_WAIT;
    while pending.exists() && !state.exists() && Instant::now() < deadline {
        std::thread::sleep(HOT_STATE_POLL);
    }
}

fn strip_shelf_rel(path: &Path, shelf: &Path, shelf_real: &Path) -> Option<String> {
    let rel: PathBuf = path
        .strip_prefix(shelf)
        .or_else(|_| path.strip_prefix(shelf_real))
        .map(Path::to_path_buf)
        .ok()
        .or_else(|| {
            let real = std::fs::canonicalize(path).ok()?;
            real.strip_prefix(shelf_real).ok().map(Path::to_path_buf)
        })?;
    let text = rel.to_str()?.replace('\\', "/");
    companion_rel_is_safe(&text).then_some(text)
}

fn write_atomic_bytes(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = dest.parent().ok_or_else(|| std::io::Error::other("missing parent"))?;
    std::fs::create_dir_all(parent)?;
    let leaf = dest.file_name().and_then(|l| l.to_str()).unwrap_or("file");
    let temp = parent.join(format!(".{leaf}.wz~{}.{}", std::process::id(), next_seq()));
    let written = (|| {
        std::fs::write(&temp, bytes)?;
        std::fs::rename(&temp, dest)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

fn write_atomic_bytes_existing(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = dest.parent().ok_or_else(|| std::io::Error::other("missing parent"))?;
    let leaf = dest.file_name().and_then(|l| l.to_str()).unwrap_or("file");
    let temp = parent.join(format!(".{leaf}.wz~{}.{}", std::process::id(), next_seq()));
    let written = (|| {
        std::fs::write(&temp, bytes)?;
        std::fs::rename(&temp, dest)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

fn ensure_safe_dir_cached(
    shelf: &Path,
    rel_dir: &str,
    verified_dirs: &mut HashSet<PathBuf>,
) -> Result<PathBuf, String> {
    if !companion_rel_is_safe(rel_dir) {
        return Err(format!("unsafe companion path: {rel_dir}"));
    }
    let mut cur = shelf.to_path_buf();
    for seg in rel_dir.split('/') {
        cur.push(seg);
        if verified_dirs.contains(&cur) {
            continue;
        }
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if !meta.is_dir() => {
                return Err(format!("non-directory in companion path: {}", cur.display()));
            }
            Ok(_) => {}
            Err(_) => match std::fs::create_dir(&cur) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !std::fs::symlink_metadata(&cur).is_ok_and(|m| m.is_dir()) {
                        return Err(format!("non-directory in companion path: {}", cur.display()));
                    }
                }
                Err(e) => return Err(format!("create dir {}: {e}", cur.display())),
            },
        }
        verified_dirs.insert(cur.clone());
    }
    Ok(cur)
}

fn ensure_safe_parent_dirs(shelf: &Path, rel: &str) -> Result<PathBuf, String> {
    if !companion_rel_is_safe(rel) {
        return Err(format!("unsafe companion path: {rel}"));
    }
    let mut cur = shelf.to_path_buf();
    let parts: Vec<&str> = rel.split('/').collect();
    for seg in &parts[..parts.len().saturating_sub(1)] {
        cur.push(seg);
        if let Ok(meta) = std::fs::symlink_metadata(&cur) {
            if !meta.is_dir() {
                return Err(format!("non-directory in companion path: {}", cur.display()));
            }
        } else {
            std::fs::create_dir(&cur).map_err(|e| format!("create dir {}: {e}", cur.display()))?;
        }
    }
    cur.push(parts[parts.len() - 1]);
    Ok(cur)
}

fn write_new_file_in_temp_dir(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(RESTORED_FILE_MODE).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

/// Stages all `CustomBuild` `run/` files inside one fresh `0o700` sibling directory and
/// publishes them with a single atomic directory swap (1 `rename` on a cold shelf instead
/// of 3–4 per-file temp creates and renames).
fn write_run_dir_atomic(
    dst_unit: &Path,
    stdout_bytes: &[u8],
    root_output_bytes: &[u8],
    stderr_bytes: Option<&[u8]>,
    pid: u32,
) -> std::io::Result<PathBuf> {
    let dst_run = dst_unit.join("run");
    if let Ok(meta) = std::fs::symlink_metadata(&dst_run)
        && !meta.is_dir()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "run path is not a directory",
        ));
    }
    let temp_run = dst_unit.join(format!(".run.wz~{pid}.{}", next_seq()));
    let staged = (|| -> std::io::Result<()> {
        let builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut b = builder;
            b.mode(0o700);
            b
        };
        builder.create(&temp_run)?;
        write_new_file_in_temp_dir(&temp_run.join("stdout"), stdout_bytes)?;
        write_new_file_in_temp_dir(&temp_run.join("root-output"), root_output_bytes)?;
        write_new_file_in_temp_dir(&temp_run.join("invoked.timestamp"), b"")?;
        if let Some(stderr) = stderr_bytes {
            write_new_file_in_temp_dir(&temp_run.join("stderr"), stderr)?;
        }
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = erase_path(&temp_run);
        return Err(e);
    }
    if let Err(e) = swap_dir_into_place(&temp_run, &dst_run) {
        let _ = erase_path(&temp_run);
        return Err(e);
    }
    Ok(dst_run)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TreeMtimesUnit {
    kind: u8,
    pkg: String,
    hash: String,
    flags: u8,
    fp_leaves: Option<Vec<String>>,
    out_leaves: Option<Vec<String>>,
}

/// Binary index of companion tree units and regular-file leaves written atomically at
/// record time so replay skips `pkg`/`hash` directory scans and post-clone `read_dir`
/// re-walks over `.fingerprint/*`, `build/*/*/fingerprint`, and `build/*/*/out`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct TreeMtimesManifest {
    has_fp: bool,
    has_inc: bool,
    top_fp_entries: Option<Vec<(String, Vec<String>)>>,
    units: Vec<TreeMtimesUnit>,
}

impl TreeMtimesManifest {
    fn push_str(out: &mut Vec<u8>, text: &str) -> Option<()> {
        let len = u32::try_from(text.len()).ok()?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(text.as_bytes());
        Some(())
    }

    fn push_str_list(out: &mut Vec<u8>, list: &[String]) -> Option<()> {
        let count = u32::try_from(list.len()).ok()?;
        out.extend_from_slice(&count.to_le_bytes());
        for item in list {
            Self::push_str(out, item)?;
        }
        Some(())
    }

    fn read_str_ref<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a str> {
        let len = read_u32_le(bytes, at)? as usize;
        let end = at.checked_add(len)?;
        let slice = bytes.get(*at..end)?;
        *at = end;
        let text = std::str::from_utf8(slice).ok()?;
        leaf_is_safe(text).then_some(text)
    }

    fn read_str(bytes: &[u8], at: &mut usize) -> Option<String> {
        Self::read_str_ref(bytes, at).map(str::to_string)
    }

    fn read_str_list(bytes: &[u8], at: &mut usize) -> Option<Vec<String>> {
        let count = read_u32_le(bytes, at)? as usize;
        let cap = count.min(bytes.len().saturating_sub(*at) / 4);
        let mut out = Vec::with_capacity(cap);
        for _ in 0..count {
            out.push(Self::read_str(bytes, at)?);
        }
        Some(out)
    }

    fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(16 + self.units.len() * 64);
        out.extend_from_slice(TREE_MTIMES_MAGIC);
        let mut top_flags = 0u8;
        if self.has_fp {
            top_flags |= TOP_FLAG_FP;
        }
        if self.has_inc {
            top_flags |= TOP_FLAG_INC;
        }
        if self.top_fp_entries.is_some() {
            top_flags |= TOP_FLAG_FP_LEAVES;
        }
        out.push(top_flags);
        if let Some(entries) = &self.top_fp_entries {
            let count = u32::try_from(entries.len()).ok()?;
            out.extend_from_slice(&count.to_le_bytes());
            for (dir_name, leaves) in entries {
                Self::push_str(&mut out, dir_name)?;
                Self::push_str_list(&mut out, leaves)?;
            }
        }
        let unit_count = u32::try_from(self.units.len()).ok()?;
        out.extend_from_slice(&unit_count.to_le_bytes());
        for unit in &self.units {
            out.push(unit.kind);
            out.push(unit.flags);
            Self::push_str(&mut out, &unit.pkg)?;
            Self::push_str(&mut out, &unit.hash)?;
            if let Some(leaves) = &unit.fp_leaves {
                Self::push_str_list(&mut out, leaves)?;
            }
            if let Some(leaves) = &unit.out_leaves {
                Self::push_str_list(&mut out, leaves)?;
            }
        }
        Some(out)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > TREE_MTIMES_LIMIT_BYTES as usize || !bytes.starts_with(TREE_MTIMES_MAGIC) {
            return None;
        }
        let mut at = TREE_MTIMES_MAGIC.len();
        let top_flags = *bytes.get(at)?;
        at += 1;
        let has_fp = top_flags & TOP_FLAG_FP != 0;
        let has_inc = top_flags & TOP_FLAG_INC != 0;
        let top_fp_entries = if top_flags & TOP_FLAG_FP_LEAVES != 0 {
            let count = read_u32_le(bytes, &mut at)? as usize;
            let cap = count.min(bytes.len().saturating_sub(at) / 8);
            let mut entries = Vec::with_capacity(cap);
            for _ in 0..count {
                let dir_name = Self::read_str(bytes, &mut at)?;
                let leaves = Self::read_str_list(bytes, &mut at)?;
                entries.push((dir_name, leaves));
            }
            Some(entries)
        } else {
            None
        };
        let unit_count = read_u32_le(bytes, &mut at)? as usize;
        let cap = unit_count.min(bytes.len().saturating_sub(at) / 10);
        let mut units = Vec::with_capacity(cap);
        for _ in 0..unit_count {
            let kind = *bytes.get(at)?;
            at += 1;
            if kind > 2 {
                return None;
            }
            let flags = *bytes.get(at)?;
            at += 1;
            let pkg = Self::read_str(bytes, &mut at)?;
            let hash = Self::read_str(bytes, &mut at)?;
            let fp_leaves = if flags & UNIT_FLAG_HAS_FP_LEAVES != 0 {
                Some(Self::read_str_list(bytes, &mut at)?)
            } else {
                None
            };
            let out_leaves = if flags & UNIT_FLAG_HAS_OUT_LEAVES != 0 {
                Some(Self::read_str_list(bytes, &mut at)?)
            } else {
                None
            };
            units.push(TreeMtimesUnit { kind, pkg, hash, flags, fp_leaves, out_leaves });
        }
        (at == bytes.len()).then_some(Self { has_fp, has_inc, top_fp_entries, units })
    }
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct StrListRef<'a> {
    bytes: &'a [u8],
    len: usize,
}

#[cfg(target_os = "macos")]
impl<'a> StrListRef<'a> {
    fn is_empty(self) -> bool {
        self.len == 0
    }

    fn len(self) -> usize {
        self.len
    }

    fn read(bytes: &'a [u8], at: &mut usize) -> Option<Self> {
        let count = read_u32_le(bytes, at)? as usize;
        let start = *at;
        for _ in 0..count {
            TreeMtimesManifest::read_str_ref(bytes, at)?;
        }
        Some(Self { bytes: &bytes[start..*at], len: count })
    }

    fn iter(self) -> impl Iterator<Item = &'a str> {
        let mut at = 0usize;
        (0..self.len).filter_map(move |_| TreeMtimesManifest::read_str_ref(self.bytes, &mut at))
    }
}

#[cfg(target_os = "macos")]
struct TreeMtimesUnitRef<'a> {
    kind: u8,
    pkg: &'a str,
    hash: &'a str,
    flags: u8,
    fp_leaves: Option<StrListRef<'a>>,
    out_leaves: Option<StrListRef<'a>>,
}

#[cfg(target_os = "macos")]
struct TreeMtimesManifestRef<'a> {
    has_fp: bool,
    top_fp_entries: Option<Vec<(&'a str, StrListRef<'a>)>>,
    units: Vec<TreeMtimesUnitRef<'a>>,
}

#[cfg(target_os = "macos")]
impl<'a> TreeMtimesManifestRef<'a> {
    fn decode(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() > TREE_MTIMES_LIMIT_BYTES as usize || !bytes.starts_with(TREE_MTIMES_MAGIC) {
            return None;
        }
        let mut at = TREE_MTIMES_MAGIC.len();
        let top_flags = *bytes.get(at)?;
        at += 1;
        let has_fp = top_flags & TOP_FLAG_FP != 0;
        let top_fp_entries = if top_flags & TOP_FLAG_FP_LEAVES != 0 {
            let count = read_u32_le(bytes, &mut at)? as usize;
            let cap = count.min(bytes.len().saturating_sub(at) / 8);
            let mut entries = Vec::with_capacity(cap);
            for _ in 0..count {
                let dir_name = TreeMtimesManifest::read_str_ref(bytes, &mut at)?;
                let leaves = StrListRef::read(bytes, &mut at)?;
                entries.push((dir_name, leaves));
            }
            Some(entries)
        } else {
            None
        };
        let unit_count = read_u32_le(bytes, &mut at)? as usize;
        let cap = unit_count.min(bytes.len().saturating_sub(at) / 10);
        let mut units = Vec::with_capacity(cap);
        for _ in 0..unit_count {
            let kind = *bytes.get(at)?;
            at += 1;
            if kind > 2 {
                return None;
            }
            let flags = *bytes.get(at)?;
            at += 1;
            let pkg = TreeMtimesManifest::read_str_ref(bytes, &mut at)?;
            let hash = TreeMtimesManifest::read_str_ref(bytes, &mut at)?;
            let fp_leaves = if flags & UNIT_FLAG_HAS_FP_LEAVES != 0 {
                Some(StrListRef::read(bytes, &mut at)?)
            } else {
                None
            };
            let out_leaves = if flags & UNIT_FLAG_HAS_OUT_LEAVES != 0 {
                Some(StrListRef::read(bytes, &mut at)?)
            } else {
                None
            };
            units.push(TreeMtimesUnitRef { kind, pkg, hash, flags, fp_leaves, out_leaves });
        }
        (at == bytes.len()).then_some(Self { has_fp, top_fp_entries, units })
    }
}

#[cfg(target_os = "macos")]
fn is_under_dir_prefix(rel: &str, dir: &str) -> bool {
    rel.strip_prefix(dir).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

fn load_tree_mtimes_manifest(tree_dir: &Path) -> Option<TreeMtimesManifest> {
    let (mut file, _meta) = open_regular_unfollowed(&tree_dir.join(TREE_MTIMES_LEAF)).ok()?;
    let bytes = read_capped(&mut file, TREE_MTIMES_LIMIT_BYTES).ok()?;
    TreeMtimesManifest::decode(&bytes)
}

fn collect_top_fp_leaves(fp_root: &Path) -> Option<Vec<(String, Vec<String>)>> {
    let mut out = Vec::new();
    let entries = std::fs::read_dir(fp_root).ok()?;
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let dir_name = entry.file_name().to_str()?.to_string();
        if !leaf_is_safe(&dir_name) {
            return None;
        }
        let sub_entries = std::fs::read_dir(entry.path()).ok()?;
        let mut leaves = Vec::new();
        for sub in sub_entries.flatten() {
            if !sub.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            let leaf = sub.file_name().to_str()?.to_string();
            if !leaf_is_safe(&leaf) {
                return None;
            }
            leaves.push(leaf);
        }
        out.push((dir_name, leaves));
    }
    Some(out)
}

impl Depot {
    fn companion_manifest_path(&self, cast_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_CAST_COMPANIONS)
            .join(cast_key.shard())
            .join(cast_key.as_str())
    }

    fn companion_blob_path(&self, blob_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_CAST_COMPANIONS)
            .join(COMPANION_BLOBS_SUBDIR)
            .join(blob_key.shard())
            .join(blob_key.as_str())
    }

    fn companion_tree_dir(&self, cast_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_CAST_COMPANIONS)
            .join(COMPANION_TREES_SUBDIR)
            .join(cast_key.shard())
            .join(cast_key.as_str())
    }

    fn companion_stat_cache_path(&self, cast_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_WZ)
            .join(COMPANION_STAT_CACHE_DIR)
            .join(cast_key.shard())
            .join(cast_key.as_str())
    }

    fn load_companion_stat_cache(&self, cast_key: &HexKey) -> CompanionStatCache {
        let path = self.companion_stat_cache_path(cast_key);
        let Ok(mut file) = open_unfollowed(&path) else {
            return CompanionStatCache::default();
        };
        if !file.metadata().is_ok_and(|m| m.is_file()) {
            return CompanionStatCache::default();
        }
        let Ok(bytes) = read_capped(&mut file, COMPANION_STAT_CACHE_LIMIT_BYTES) else {
            return CompanionStatCache::default();
        };
        CompanionStatCache::decode(&bytes)
    }

    fn save_companion_stat_cache(&self, cast_key: &HexKey, cache: &CompanionStatCache) {
        let path = self.companion_stat_cache_path(cast_key);
        let _ = swap_in_owner_note(&path, &cache.encode());
    }

    /// Snapshots `<shelf>/.fingerprint`, Cargo 1.102+ `<shelf>/build/<pkg>/<hash>/fingerprint/`,
    /// and `<shelf>/incremental` (if its logical size fits within `INCREMENTAL_TREE_CAP_BYTES`)
    /// via APFS directory `clonefile(2)` under `cast-companions/trees/<shard>/<cast_key>/`.
    /// Returns `true` if at least one tree was captured; silently skips on non-macOS,
    /// unsupported filesystems, symlinks, incomplete output coverage, or portable casts
    /// with embedded worktree/target paths.
    fn record_companion_trees(
        &self,
        cast_key: &HexKey,
        scene: &CaptureScene,
        rules: &[(String, &'static str)],
        covered_rels: &BTreeSet<String>,
    ) -> bool {
        if clones_switched_off() {
            return false;
        }
        let is_portable = *cast_key == scene.portable;
        let path_needles = if is_portable {
            let mut needles = scene.needles.clone();
            for p in [&scene.tree_top, &scene.yard] {
                let bytes = p.as_os_str().as_encoded_bytes().to_vec();
                if !bytes.is_empty() && !needles.contains(&bytes) {
                    needles.push(bytes);
                }
            }
            needles
        } else {
            Vec::new()
        };

        // 1. Legacy `<shelf>/.fingerprint` and `<shelf>/incremental` (only when shelf outputs are covered).
        let legacy_covered = scene.test_mode || shelf_outputs_covered(&scene.shelf, covered_rels);
        let fp_src = scene.shelf.join(".fingerprint");
        let inc_src = scene.shelf.join("incremental");
        let has_fp = legacy_covered
            && std::fs::symlink_metadata(&fp_src).is_ok_and(|m| m.is_dir())
            && dir_logical_size_capped(&fp_src, FINGERPRINT_TREE_CAP_BYTES).is_some();
        let has_inc = legacy_covered
            && std::fs::symlink_metadata(&inc_src).is_ok_and(|m| m.is_dir())
            && dir_logical_size_capped(&inc_src, INCREMENTAL_TREE_CAP_BYTES).is_some();
        let keep_fp = has_fp && (!is_portable || !tree_contains_needles(&fp_src, &path_needles));
        // Never attach `incremental/` without `.fingerprint/` on a portable cast if `.fingerprint/` was rejected.
        let keep_inc = has_inc
            && (!has_fp || keep_fp)
            && (!is_portable || !tree_contains_needles(&inc_src, &path_needles));

        // 2. Cargo 1.102+ per-unit `<shelf>/build/<pkg>/<hash>/fingerprint/` and portable `custom-build` units.
        enum CustomBuildLayout {
            Legacy {
                output_tmpl: String,
                root_output_tmpl: String,
            },
            RunDir {
                stdout_tmpl: String,
                root_output_tmpl: String,
                stderr_tmpl: Option<String>,
            },
        }
        struct CustomBuildUnit {
            pkg: String,
            hash: String,
            fp_dir: PathBuf,
            out_dir: Option<PathBuf>,
            fp_leaves: Option<Vec<String>>,
            out_leaves: Option<Vec<String>>,
            layout: CustomBuildLayout,
        }
        struct BuildScriptUnit {
            pkg: String,
            hash: String,
            fp_dir: PathBuf,
            fp_leaves: Option<Vec<String>>,
            out_files: Vec<(String, PathBuf)>,
            out_tmpls: Vec<(String, String)>,
        }
        struct BuildFpUnit {
            pkg: String,
            hash: String,
            fp_dir: PathBuf,
            fp_leaves: Option<Vec<String>>,
            out_leaves: Option<Vec<String>>,
        }
        let mut build_fps: Vec<BuildFpUnit> = Vec::new();
        let mut custom_builds: Vec<CustomBuildUnit> = Vec::new();
        let mut build_scripts: Vec<BuildScriptUnit> = Vec::new();
        let build_root = scene.shelf.join(BUILD_DIR);
        if std::fs::symlink_metadata(&build_root).is_ok_and(|m| m.is_dir())
            && let Ok(pkgs) = std::fs::read_dir(&build_root)
        {
            let mut remaining_budget = FINGERPRINT_TREE_CAP_BYTES;
            let mut remaining_out_budget = CUSTOM_BUILD_OUT_CAP_BYTES;
            let mut remaining_script_budget = BUILD_SCRIPTS_CAP_BYTES;
            for pkg in pkgs.flatten() {
                let pkg_path = pkg.path();
                let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
                if !leaf_is_safe(&pkg_name) || !std::fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let Ok(hashes) = std::fs::read_dir(&pkg_path) else { continue };
                for hash in hashes.flatten() {
                    let hash_path = hash.path();
                    let Some(hash_name) = hash.file_name().to_str().map(str::to_string) else { continue };
                    if !leaf_is_safe(&hash_name) || !std::fs::symlink_metadata(&hash_path).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                    let fp_dir = hash_path.join("fingerprint");
                    if !std::fs::symlink_metadata(&fp_dir).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                    let run_dir = hash_path.join("run");
                    let output_path = hash_path.join("output");
                    let root_output_path = hash_path.join("root-output");
                    let is_run_custom = std::fs::symlink_metadata(&run_dir).is_ok();
                    let is_legacy_custom = std::fs::symlink_metadata(&output_path).is_ok()
                        || std::fs::symlink_metadata(&root_output_path).is_ok();
                    let (fp_has_run_build_script, fp_has_build_script, fp_leaves) =
                        std::fs::read_dir(&fp_dir).ok().map_or((false, false, None), |entries| {
                            let mut has_run = false;
                            let mut has_bin = false;
                            let mut leaves: Option<Vec<String>> = Some(Vec::new());
                            for e in entries.flatten() {
                                if let Some(n) = e.file_name().to_str() {
                                    if n.starts_with("run-build-script-") {
                                        has_run = true;
                                    } else if n.starts_with("build-script-") {
                                        has_bin = true;
                                    }
                                    if e.file_type().is_ok_and(|t| t.is_file())
                                        && let Some(ref mut list) = leaves
                                    {
                                        if leaf_is_safe(n) {
                                            list.push(n.to_string());
                                        } else {
                                            leaves = None;
                                        }
                                    }
                                } else if e.file_type().is_ok_and(|t| t.is_file()) {
                                    leaves = None;
                                }
                            }
                            (has_run, has_bin, leaves)
                        });
                    if is_run_custom || is_legacy_custom || fp_has_run_build_script {
                        let read_templated = |path: &Path| -> Option<String> {
                            let meta = std::fs::symlink_metadata(path).ok()?;
                            if !meta.is_file() || meta.len() > INLINE_FILE_CAP {
                                return None;
                            }
                            let raw = std::fs::read_to_string(path).ok()?;
                            let tmpl = template_text(&raw, rules);
                            if is_portable && bytes_contain_needles(tmpl.as_bytes(), &path_needles) {
                                return None;
                            }
                            Some(tmpl)
                        };
                        let layout = if is_run_custom {
                            if !std::fs::symlink_metadata(&run_dir).is_ok_and(|m| m.is_dir()) {
                                continue;
                            }
                            let Some(stdout_tmpl) = read_templated(&run_dir.join("stdout")) else { continue };
                            let Some(root_output_tmpl) = read_templated(&run_dir.join("root-output")) else { continue };
                            let stderr_path = run_dir.join("stderr");
                            let stderr_tmpl = if std::fs::symlink_metadata(&stderr_path).is_ok() {
                                let Some(t) = read_templated(&stderr_path) else { continue };
                                Some(t)
                            } else {
                                None
                            };
                            CustomBuildLayout::RunDir { stdout_tmpl, root_output_tmpl, stderr_tmpl }
                        } else if is_legacy_custom {
                            let Some(output_tmpl) = read_templated(&output_path) else { continue };
                            let Some(root_output_tmpl) = read_templated(&root_output_path) else { continue };
                            CustomBuildLayout::Legacy { output_tmpl, root_output_tmpl }
                        } else {
                            // `run-build-script-*` fingerprint without `run/` or `output`: fail closed.
                            continue;
                        };
                        let Some(fp_bytes) = dir_logical_size_capped(&fp_dir, remaining_budget) else {
                            continue;
                        };
                        if is_portable && tree_contains_needles(&fp_dir, &path_needles) {
                            continue;
                        }
                        let out_dir_path = hash_path.join(OUT_DIR);
                        let (captured_out, out_leaves) = match std::fs::symlink_metadata(&out_dir_path) {
                            Ok(meta) if meta.is_dir() => {
                                let Some((out_bytes, leaves)) =
                                    dir_logical_size_and_leaves_capped(&out_dir_path, remaining_out_budget)
                                else {
                                    continue;
                                };
                                if is_portable && tree_contains_needles(&out_dir_path, &path_needles) {
                                    continue;
                                }
                                remaining_out_budget = remaining_out_budget.saturating_sub(out_bytes);
                                (Some(out_dir_path), leaves)
                            }
                            Ok(_) => continue, // symlink or non-dir at `out` -> fail closed
                            Err(_) => (None, Some(Vec::new())),
                        };
                        remaining_budget = remaining_budget.saturating_sub(fp_bytes);
                        custom_builds.push(CustomBuildUnit {
                            pkg: pkg_name.clone(),
                            hash: hash_name,
                            fp_dir,
                            out_dir: captured_out,
                            fp_leaves,
                            out_leaves,
                            layout,
                        });
                        continue;
                    }
                    if fp_has_build_script {
                        let out_dir_path = hash_path.join(OUT_DIR);
                        if !std::fs::symlink_metadata(&out_dir_path).is_ok_and(|m| m.is_dir()) {
                            continue;
                        }
                        let Some(script_bytes) = dir_logical_size_capped(&out_dir_path, remaining_script_budget) else {
                            continue;
                        };
                        let Some(fp_bytes) = dir_logical_size_capped(&fp_dir, remaining_budget) else {
                            continue;
                        };
                        if is_portable && tree_contains_needles(&fp_dir, &path_needles) {
                            continue;
                        }
                        let Ok(entries) = std::fs::read_dir(&out_dir_path) else { continue };
                        let mut out_files: Vec<(String, PathBuf)> = Vec::new();
                        let mut out_tmpls: Vec<(String, String)> = Vec::new();
                        let mut unit_ok = true;
                        for entry in entries.flatten() {
                            let fpath = entry.path();
                            let Ok(meta) = std::fs::symlink_metadata(&fpath) else {
                                unit_ok = false;
                                break;
                            };
                            if !meta.is_file() {
                                unit_ok = false;
                                break;
                            }
                            let Some(leaf) = entry.file_name().to_str().map(str::to_string) else {
                                unit_ok = false;
                                break;
                            };
                            if !leaf_is_safe(&leaf) {
                                unit_ok = false;
                                break;
                            }
                            // Cargo does not need `.d` inside `out/` for freshness (it reads `fingerprint/dep-build-script-*`).
                            if leaf.ends_with(".d") || is_trim_paths_sidecar(&leaf) {
                                continue;
                            }
                            // Template tiny `#!/` launcher scripts (e.g. Whizzler's ~404-byte `build_script_build` wrapper).
                            if meta.len() <= 8192
                                && let Ok(raw_bytes) = std::fs::read(&fpath)
                                && raw_bytes.starts_with(b"#!/")
                                && let Ok(raw_text) = String::from_utf8(raw_bytes)
                            {
                                let tmpl = template_text(&raw_text, rules);
                                if is_portable && bytes_contain_needles(tmpl.as_bytes(), &path_needles) {
                                    unit_ok = false;
                                    break;
                                }
                                out_tmpls.push((leaf, tmpl));
                                continue;
                            }
                            if is_portable && file_contains_needles(&fpath, &path_needles) {
                                unit_ok = false;
                                break;
                            }
                            out_files.push((leaf, fpath));
                        }
                        if !unit_ok || (out_files.is_empty() && out_tmpls.is_empty()) {
                            continue;
                        }
                        remaining_script_budget = remaining_script_budget.saturating_sub(script_bytes);
                        remaining_budget = remaining_budget.saturating_sub(fp_bytes);
                        build_scripts.push(BuildScriptUnit {
                            pkg: pkg_name.clone(),
                            hash: hash_name,
                            fp_dir,
                            fp_leaves,
                            out_files,
                            out_tmpls,
                        });
                        continue;
                    }
                    let out_leaves = if !scene.test_mode {
                        let Some(leaves) =
                            build_unit_out_covered(&hash_path.join(OUT_DIR), &pkg_name, &hash_name, covered_rels)
                        else {
                            continue;
                        };
                        leaves
                    } else {
                        None
                    };
                    let Some(bytes) = dir_logical_size_capped(&fp_dir, remaining_budget) else {
                        continue;
                    };
                    if is_portable && tree_contains_needles(&fp_dir, &path_needles) {
                        continue;
                    }
                    remaining_budget = remaining_budget.saturating_sub(bytes);
                    build_fps.push(BuildFpUnit {
                        pkg: pkg_name.clone(),
                        hash: hash_name,
                        fp_dir,
                        fp_leaves,
                        out_leaves,
                    });
                }
            }
        }

        if !keep_fp && !keep_inc && build_fps.is_empty() && custom_builds.is_empty() && build_scripts.is_empty() {
            return false;
        }
        let Ok(shard_dir) = self.ready_dir(&[AREA_CAST_COMPANIONS, COMPANION_TREES_SUBDIR, cast_key.shard()]) else {
            return false;
        };
        let staging = shard_dir.join(format!(".wz~{}.{}.{}", cast_key.as_str(), std::process::id(), next_seq()));
        if std::fs::create_dir(&staging).is_err() {
            return false;
        }
        let mut cloned_any = false;
        let mut manifest = TreeMtimesManifest::default();
        if keep_fp && clone_dir_or_fail(&fp_src, &staging.join("fingerprint")).is_ok() {
            cloned_any = true;
            manifest.has_fp = true;
            manifest.top_fp_entries = collect_top_fp_leaves(&fp_src);
        }
        if keep_inc && clone_dir_or_fail(&inc_src, &staging.join("incremental")).is_ok() {
            cloned_any = true;
            manifest.has_inc = true;
        }
        if !build_fps.is_empty() {
            let bf_root = staging.join(BUILD_FINGERPRINTS_SUBDIR);
            for bf in build_fps {
                let unit_parent = bf_root.join(&bf.pkg).join(&bf.hash);
                if std::fs::create_dir_all(&unit_parent).is_ok()
                    && clone_dir_or_fail(&bf.fp_dir, &unit_parent.join("fingerprint")).is_ok()
                {
                    cloned_any = true;
                    let mut flags = 0u8;
                    if bf.fp_leaves.is_some() {
                        flags |= UNIT_FLAG_HAS_FP_LEAVES;
                    }
                    if bf.out_leaves.is_some() {
                        flags |= UNIT_FLAG_HAS_OUT_LEAVES;
                    }
                    manifest.units.push(TreeMtimesUnit {
                        kind: 0,
                        pkg: bf.pkg,
                        hash: bf.hash,
                        flags,
                        fp_leaves: bf.fp_leaves,
                        out_leaves: bf.out_leaves,
                    });
                }
            }
        }
        if !custom_builds.is_empty() {
            let bc_root = staging.join(BUILD_CUSTOM_SUBDIR);
            for cb in custom_builds {
                let unit_dir = bc_root.join(&cb.pkg).join(&cb.hash);
                let is_run_dir = matches!(&cb.layout, CustomBuildLayout::RunDir { .. });
                let has_out_dir = cb.out_dir.is_some();
                let has_stderr = matches!(&cb.layout, CustomBuildLayout::RunDir { stderr_tmpl: Some(_), .. });
                let ok = (|| -> std::io::Result<()> {
                    std::fs::create_dir_all(&unit_dir)?;
                    match &cb.layout {
                        CustomBuildLayout::Legacy { output_tmpl, root_output_tmpl } => {
                            write_atomic_bytes(&unit_dir.join("output.tmpl"), output_tmpl.as_bytes())?;
                            write_atomic_bytes(&unit_dir.join("root-output.tmpl"), root_output_tmpl.as_bytes())?;
                        }
                        CustomBuildLayout::RunDir { stdout_tmpl, root_output_tmpl, stderr_tmpl } => {
                            write_atomic_bytes(&unit_dir.join("run-stdout.tmpl"), stdout_tmpl.as_bytes())?;
                            write_atomic_bytes(&unit_dir.join("run-root-output.tmpl"), root_output_tmpl.as_bytes())?;
                            if let Some(stderr_tmpl) = stderr_tmpl {
                                write_atomic_bytes(&unit_dir.join("run-stderr.tmpl"), stderr_tmpl.as_bytes())?;
                            }
                        }
                    }
                    if let Some(out_dir) = &cb.out_dir {
                        clone_dir_or_fail(out_dir, &unit_dir.join(OUT_DIR))?;
                    }
                    clone_dir_or_fail(&cb.fp_dir, &unit_dir.join("fingerprint"))?;
                    Ok(())
                })();
                if ok.is_ok() {
                    cloned_any = true;
                    let mut flags = 0u8;
                    if is_run_dir {
                        flags |= UNIT_FLAG_RUN_DIR;
                    }
                    if has_out_dir {
                        flags |= UNIT_FLAG_HAS_OUT_DIR;
                    }
                    if has_stderr {
                        flags |= UNIT_FLAG_HAS_STDERR;
                    }
                    if cb.fp_leaves.is_some() {
                        flags |= UNIT_FLAG_HAS_FP_LEAVES;
                    }
                    if cb.out_leaves.is_some() {
                        flags |= UNIT_FLAG_HAS_OUT_LEAVES;
                    }
                    manifest.units.push(TreeMtimesUnit {
                        kind: 2,
                        pkg: cb.pkg,
                        hash: cb.hash,
                        flags,
                        fp_leaves: cb.fp_leaves,
                        out_leaves: cb.out_leaves,
                    });
                } else {
                    let _ = erase_path(&unit_dir);
                }
            }
        }
        if !build_scripts.is_empty() {
            let bs_root = staging.join(BUILD_SCRIPTS_SUBDIR);
            for bs in build_scripts {
                let unit_dir = bs_root.join(&bs.pkg).join(&bs.hash);
                let has_out_tmpl = !bs.out_tmpls.is_empty();
                let ok = (|| -> std::io::Result<()> {
                    let staged_out = unit_dir.join(OUT_DIR);
                    std::fs::create_dir_all(&staged_out)?;
                    for (leaf, src_path) in &bs.out_files {
                        duplicate_into(src_path, &staged_out.join(leaf))?;
                    }
                    if has_out_tmpl {
                        let tmpl_dir = unit_dir.join("out-tmpl");
                        std::fs::create_dir_all(&tmpl_dir)?;
                        for (leaf, tmpl) in &bs.out_tmpls {
                            write_atomic_bytes(&tmpl_dir.join(format!("{leaf}.tmpl")), tmpl.as_bytes())?;
                        }
                    }
                    clone_dir_or_fail(&bs.fp_dir, &unit_dir.join("fingerprint"))?;
                    Ok(())
                })();
                if ok.is_ok() {
                    cloned_any = true;
                    let mut flags = UNIT_FLAG_HAS_OUT_LEAVES;
                    if has_out_tmpl {
                        flags |= UNIT_FLAG_HAS_OUT_TMPL;
                    }
                    if bs.fp_leaves.is_some() {
                        flags |= UNIT_FLAG_HAS_FP_LEAVES;
                    }
                    let out_leaves = bs.out_files.into_iter().map(|(leaf, _)| leaf).collect();
                    manifest.units.push(TreeMtimesUnit {
                        kind: 1,
                        pkg: bs.pkg,
                        hash: bs.hash,
                        flags,
                        fp_leaves: bs.fp_leaves,
                        out_leaves: Some(out_leaves),
                    });
                } else {
                    let _ = erase_path(&unit_dir);
                }
            }
        }
        if !cloned_any {
            let _ = erase_path(&staging);
            return false;
        }
        if let Some(encoded) = manifest.encode() {
            let _ = write_atomic_bytes(&staging.join(TREE_MTIMES_LEAF), &encoded);
        }
        let dest = self.companion_tree_dir(cast_key);
        if swap_dir_into_place(&staging, &dest).is_err() {
            let _ = erase_path(&staging);
            return false;
        }
        true
    }

    /// Restores snapshotted `.fingerprint/`, Cargo 1.102+ `build/<pkg>/<hash>/fingerprint/`,
    /// portable `custom-build` units, and `incremental/` directories from
    /// `cast-companions/trees/<shard>/<cast_key>/` via APFS directory `clonefile(2)`.
    /// Refreshes every `invoked.timestamp` (and `custom-build` `output`/`root-output`)
    /// mtime to `now` so Cargo treats all unchanged clean-HEAD crates as fresh while any
    /// subsequent edit has `mtime > invoked.timestamp`.
    fn restore_companion_trees(&self, cast_key: &HexKey, plan: &CastPlan) -> usize {
        self.restore_companion_trees_into(cast_key, plan, &plan.shelf).0
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn companion_trees_present(&self, cast_key: &HexKey) -> bool {
        std::fs::symlink_metadata(self.companion_tree_dir(cast_key)).is_ok_and(|m| m.is_dir())
    }

    #[cfg(target_os = "macos")]
    fn companion_state_digest_path(&self, cast_key: &HexKey) -> PathBuf {
        self.base()
            .join(AREA_WZ)
            .join(COMPANION_STATE_DIGEST_DIR)
            .join(cast_key.shard())
            .join(format!("{}.state-digest.bin", cast_key.as_str()))
    }

    #[cfg(target_os = "macos")]
    fn load_state_digest_sidecar(&self, cast_key: &HexKey) -> Option<StateDigestSidecar> {
        let path = self.companion_state_digest_path(cast_key);
        let (mut file, meta) = open_regular_unfollowed(&path).ok()?;
        if meta.len() != STATE_DIGEST_BYTES as u64 {
            return None;
        }
        let bytes = read_capped(&mut file, STATE_DIGEST_BYTES as u64).ok()?;
        StateDigestSidecar::decode(&bytes)
    }

    #[cfg(target_os = "macos")]
    fn save_state_digest_sidecar(&self, cast_key: &HexKey, sidecar: &StateDigestSidecar) {
        let path = self.companion_state_digest_path(cast_key);
        let _ = swap_in_owner_note(&path, &sidecar.encode());
    }

    /// Computes a content digest over the cast's companion manifest bytes (if present) and
    /// `cast-companions/trees/<shard>/<cast_key>/tree-mtimes.bin` bytes (if present), plus
    /// whether the companion state is eligible for whole-`<shelf>` snapshots (no
    /// `.whizzler-delta/`, `.wz-splice/`, blobs, or non-trim-paths entries).
    /// When `!verify_reads`, reuses a quiesced `state-digest.bin` sidecar matched against
    /// `InodeStamp`s so hot replays avoid parsing the manifest and hashing `tree-mtimes.bin`.
    /// Returns `None` on unexpected I/O errors, symlinks, or corrupt companion manifests
    /// so snapshot callers fail closed.
    #[cfg(target_os = "macos")]
    pub(crate) fn snapshot_companion_state_digest(
        &self,
        cast_key: &HexKey,
        verify_reads: bool,
    ) -> Option<(HexKey, bool, Option<Vec<u8>>)> {
        self.snapshot_companion_state_digest_inner(cast_key, verify_reads, SystemTime::now()).value
    }

    #[cfg(target_os = "macos")]
    fn snapshot_companion_state_digest_inner(
        &self,
        cast_key: &HexKey,
        verify_reads: bool,
        now: SystemTime,
    ) -> CompanionStateDigest {
        use crate::fsguard::has_quiesced;

        let miss_none = CompanionStateDigest { value: None, sidecar_hit: false };
        let manifest_path = self.companion_manifest_path(cast_key);
        let tree_dir = self.companion_tree_dir(cast_key);
        if !verify_reads {
            let (has_manifest, manifest_stamp, manifest_quiesced) =
                match std::fs::symlink_metadata(&manifest_path) {
                    Ok(meta) if meta.is_file() => (1u8, InodeStamp::of(&meta), has_quiesced(&meta, now)),
                    Ok(_) => return miss_none,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => (0u8, ZERO_INODE_STAMP, true),
                    Err(_) => return miss_none,
                };
            let (tree_state, tree_mtimes_stamp, mtimes_quiesced) = match std::fs::symlink_metadata(&tree_dir) {
                Ok(meta) if meta.is_dir() => {
                    let mtimes_path = tree_dir.join(TREE_MTIMES_LEAF);
                    match std::fs::symlink_metadata(&mtimes_path) {
                        Ok(tm) if tm.is_file() => (2u8, InodeStamp::of(&tm), has_quiesced(&tm, now)),
                        Ok(_) => return miss_none,
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (1u8, ZERO_INODE_STAMP, true),
                        Err(_) => return miss_none,
                    }
                }
                Ok(_) => return miss_none,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (0u8, ZERO_INODE_STAMP, true),
                Err(_) => return miss_none,
            };
            if manifest_quiesced
                && mtimes_quiesced
                && let Some(cached) = self.load_state_digest_sidecar(cast_key)
                && cached.has_manifest == has_manifest
                && cached.tree_state == tree_state
                && cached.manifest_stamp == manifest_stamp
                && cached.tree_mtimes_stamp == tree_mtimes_stamp
            {
                return CompanionStateDigest {
                    value: Some((HexKey::from_digest(&cached.companion_digest), cached.snapshot_safe, None)),
                    sidecar_hit: true,
                };
            }
        }

        let mut h = Sha256::new();
        h.field("whizzler-cast-companion-state/k1");

        let mut snapshot_safe = true;
        let (has_manifest, manifest_stamp, manifest_stable_quiesced) = match open_regular_unfollowed(&manifest_path) {
            Ok((mut file, open_meta)) => {
                let open_stamp = InodeStamp::of(&open_meta);
                let Ok(bytes) = read_capped(&mut file, COMPANION_LIMIT_BYTES) else { return miss_none };
                let Some(bundle) = CompanionBundle::decode(&bytes) else { return miss_none };
                if !bundle.splices.is_empty()
                    || !bundle.blobs.is_empty()
                    || bundle.texts.iter().any(|text| {
                        let leaf = text.rel.rsplit('/').next().unwrap_or(&text.rel);
                        !companion_rel_is_safe(&text.rel)
                            || is_under_dir_prefix(&text.rel, DELTA_DIR)
                            || is_under_dir_prefix(&text.rel, SPLICE_DIR)
                            || !is_trim_paths_sidecar(leaf)
                    })
                {
                    snapshot_safe = false;
                }
                h.field("manifest-present");
                h.field(&bytes);
                let stable = !verify_reads
                    && has_quiesced(&open_meta, now)
                    && bytes.len() as u64 == open_stamp.len
                    && file
                        .metadata()
                        .ok()
                        .is_some_and(|after| after.is_file() && InodeStamp::of(&after) == open_stamp && has_quiesced(&after, now));
                (1u8, open_stamp, stable)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                h.field("manifest-absent");
                (0u8, ZERO_INODE_STAMP, !verify_reads)
            }
            Err(_) => return miss_none,
        };

        let mut tree_mtimes_bytes = None;
        let (tree_state, tree_mtimes_stamp, mtimes_stable_quiesced) = match std::fs::symlink_metadata(&tree_dir) {
            Ok(meta) if meta.is_dir() => {
                h.field("tree-dir-present");
                let mtimes_path = tree_dir.join(TREE_MTIMES_LEAF);
                match open_regular_unfollowed(&mtimes_path) {
                    Ok((mut file, open_meta)) => {
                        let open_stamp = InodeStamp::of(&open_meta);
                        let Ok(bytes) = read_capped(&mut file, TREE_MTIMES_LIMIT_BYTES) else { return miss_none };
                        h.field("tree-mtimes-present");
                        h.field(&bytes);
                        let stable = !verify_reads
                            && has_quiesced(&open_meta, now)
                            && bytes.len() as u64 == open_stamp.len
                            && file.metadata().ok().is_some_and(|after| {
                                after.is_file() && InodeStamp::of(&after) == open_stamp && has_quiesced(&after, now)
                            });
                        tree_mtimes_bytes = Some(bytes);
                        (2u8, open_stamp, stable)
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        h.field("tree-mtimes-absent");
                        (1u8, ZERO_INODE_STAMP, !verify_reads)
                    }
                    Err(_) => return miss_none,
                }
            }
            Ok(_) => return miss_none,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                h.field("tree-dir-absent");
                h.field("tree-mtimes-absent");
                (0u8, ZERO_INODE_STAMP, !verify_reads)
            }
            Err(_) => return miss_none,
        };

        let companion_digest = h.finish();
        if !verify_reads && manifest_stable_quiesced && mtimes_stable_quiesced {
            self.save_state_digest_sidecar(
                cast_key,
                &StateDigestSidecar {
                    has_manifest,
                    tree_state,
                    snapshot_safe,
                    manifest_stamp,
                    tree_mtimes_stamp,
                    companion_digest,
                },
            );
        }
        CompanionStateDigest {
            value: Some((HexKey::from_digest(&companion_digest), snapshot_safe, tree_mtimes_bytes)),
            sidecar_hit: false,
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn restore_companion_trees_for_snapshot(
        &self,
        cast_key: &HexKey,
        plan: &CastPlan,
        dst_shelf: &Path,
    ) -> (usize, SystemTime) {
        self.restore_companion_trees_into(cast_key, plan, dst_shelf)
    }

    /// Returns expanded `(rel, body)` for `*.trim-paths.json` companions when the cast
    /// has NO `.whizzler-delta/`, NO `.wz-splice/`, and NO companion blobs (safe for
    /// whole-`<shelf>` APFS snapshot assembly). Returns `None` if unsafe or unreadable.
    #[cfg(target_os = "macos")]
    pub(crate) fn snapshot_companion_trim_paths(&self, cast_key: &HexKey, plan: &CastPlan) -> Option<Vec<(String, String)>> {
        let manifest_path = self.companion_manifest_path(cast_key);
        let (mut file, _meta) = match open_regular_unfollowed(&manifest_path) {
            Ok(pair) => pair,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(Vec::new()),
            Err(_) => return None,
        };
        let bytes = read_capped(&mut file, COMPANION_LIMIT_BYTES).ok()?;
        let bundle = CompanionBundle::decode(&bytes)?;
        if !bundle.splices.is_empty() || !bundle.blobs.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(bundle.texts.len());
        for text in &bundle.texts {
            if !companion_rel_is_safe(&text.rel)
                || is_under_dir_prefix(&text.rel, DELTA_DIR)
                || is_under_dir_prefix(&text.rel, SPLICE_DIR)
            {
                return None;
            }
            let leaf = text.rel.rsplit('/').next().unwrap_or(&text.rel);
            if !is_trim_paths_sidecar(leaf) {
                return None;
            }
            let rendered = expand_json_value(&text.body, plan)
                .map(|v| v.to_string())
                .unwrap_or_else(|| expand_text(&text.body, plan));
            out.push((text.rel.clone(), rendered));
        }
        Some(out)
    }

    /// Refreshes mtimes of restored companion tree files (`build_script_build` outputs to
    /// `now - 1s`, `invoked.timestamp` and fingerprint files to `now`) when an input file
    /// has `mtime >= snapshot_stamp_ns` after a whole-`<shelf>` APFS `clonefile(2)`.
    #[cfg(target_os = "macos")]
    pub(crate) fn refresh_companion_tree_mtimes(
        &self,
        cast_key: &HexKey,
        shelf: &Path,
        tree_mtimes_bytes: Option<&[u8]>,
    ) {
        let tree_dir = self.companion_tree_dir(cast_key);
        if !std::fs::symlink_metadata(&tree_dir).is_ok_and(|m| m.is_dir()) {
            return;
        }
        let mut script_out_files: Vec<PathBuf> = Vec::new();
        let mut mtime_targets: Vec<PathBuf> = Vec::new();
        let mut unchecked_mtime_targets: Vec<PathBuf> = Vec::new();
        let owned_mtimes = if tree_mtimes_bytes.is_none() {
            let mtimes_path = tree_dir.join(TREE_MTIMES_LEAF);
            open_regular_unfollowed(&mtimes_path)
                .ok()
                .filter(|(_, m)| m.len() <= TREE_MTIMES_LIMIT_BYTES)
                .and_then(|(mut f, _)| read_capped(&mut f, TREE_MTIMES_LIMIT_BYTES).ok())
        } else {
            None
        };
        let manifest_bytes = tree_mtimes_bytes.or(owned_mtimes.as_deref());
        if let Some(manifest) = manifest_bytes.and_then(TreeMtimesManifestRef::decode) {
            if manifest.has_fp {
                let fp_dst = shelf.join(".fingerprint");
                if let Some(entries) = manifest.top_fp_entries {
                    let mut sub_dir = fp_dst;
                    for (dir_name, leaves) in entries {
                        if leaves.is_empty() {
                            continue;
                        }
                        sub_dir.push(dir_name);
                        mtime_targets.reserve(leaves.len());
                        for leaf in leaves.iter() {
                            mtime_targets.push(sub_dir.join(leaf));
                        }
                        sub_dir.pop();
                    }
                } else if let Ok(entries) = std::fs::read_dir(&fp_dst) {
                    for entry in entries.flatten() {
                        if entry.file_type().is_ok_and(|t| t.is_dir()) {
                            push_regular_files_known_dir(&entry.path(), &mut mtime_targets);
                        }
                    }
                }
            }
            for unit in manifest.units {
                let needs_fp = unit.fp_leaves.is_none_or(|leaves| !leaves.is_empty());
                let needs_out_leaves = unit.out_leaves.is_none_or(|leaves| !leaves.is_empty());
                let needs_out_tmpl = unit.kind == 1 && unit.flags & UNIT_FLAG_HAS_OUT_TMPL != 0;
                let needs_custom = unit.kind == 2;
                if !needs_fp && !needs_out_leaves && !needs_out_tmpl && !needs_custom {
                    continue;
                }
                let dst_unit = shelf.join(BUILD_DIR).join(unit.pkg).join(unit.hash);
                if needs_fp {
                    let dst_fp = dst_unit.join("fingerprint");
                    if let Some(leaves) = unit.fp_leaves {
                        mtime_targets.reserve(leaves.len());
                        for leaf in leaves.iter() {
                            mtime_targets.push(dst_fp.join(leaf));
                        }
                    } else {
                        push_regular_files(&dst_fp, &mut mtime_targets);
                    }
                }
                if needs_out_leaves || needs_out_tmpl {
                    let dst_out = dst_unit.join(OUT_DIR);
                    let out_dest = if unit.kind == 0 { &mut mtime_targets } else { &mut script_out_files };
                    if let Some(leaves) = unit.out_leaves {
                        if !leaves.is_empty() && std::fs::symlink_metadata(&dst_out).is_ok_and(|m| m.is_dir()) {
                            out_dest.reserve(leaves.len());
                            for leaf in leaves.iter() {
                                out_dest.push(dst_out.join(leaf));
                            }
                        }
                    } else {
                        push_regular_files(&dst_out, out_dest);
                    }
                    if needs_out_tmpl {
                        let src_tmpl_dir = tree_dir
                            .join(BUILD_SCRIPTS_SUBDIR)
                            .join(unit.pkg)
                            .join(unit.hash)
                            .join("out-tmpl");
                        if let Ok(entries) = std::fs::read_dir(&src_tmpl_dir) {
                            for entry in entries.flatten() {
                                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                                    continue;
                                }
                                if let Some(name) = entry.file_name().to_str()
                                    && let Some(leaf) = name.strip_suffix(".tmpl")
                                    && leaf_is_safe(leaf)
                                {
                                    script_out_files.push(dst_out.join(leaf));
                                }
                            }
                        }
                    }
                }
                if needs_custom {
                    if unit.flags & UNIT_FLAG_RUN_DIR != 0 {
                        let dst_run = dst_unit.join("run");
                        mtime_targets.push(dst_run.join("stdout"));
                        mtime_targets.push(dst_run.join("root-output"));
                        mtime_targets.push(dst_run.join("invoked.timestamp"));
                    } else {
                        mtime_targets.push(dst_unit.join("output"));
                        mtime_targets.push(dst_unit.join("root-output"));
                        unchecked_mtime_targets.push(dst_unit.join("invoked.timestamp"));
                    }
                }
            }
        } else {
            let fp_dst = shelf.join(".fingerprint");
            if std::fs::symlink_metadata(&fp_dst).is_ok_and(|m| m.is_dir())
                && let Ok(entries) = std::fs::read_dir(&fp_dst)
            {
                for entry in entries.flatten() {
                    if entry.file_type().is_ok_and(|t| t.is_dir()) {
                        push_regular_files_known_dir(&entry.path(), &mut mtime_targets);
                    }
                }
            }
            let build_dst = shelf.join(BUILD_DIR);
            if std::fs::symlink_metadata(&build_dst).is_ok_and(|m| m.is_dir())
                && let Ok(pkgs) = std::fs::read_dir(&build_dst)
            {
                for pkg in pkgs.flatten() {
                    if !pkg.file_type().is_ok_and(|t| t.is_dir()) {
                        continue;
                    }
                    let Ok(hashes) = std::fs::read_dir(pkg.path()) else { continue };
                    for hash in hashes.flatten() {
                        if !hash.file_type().is_ok_and(|t| t.is_dir()) {
                            continue;
                        }
                        let dst_unit = hash.path();
                        push_regular_files(&dst_unit.join("fingerprint"), &mut mtime_targets);
                        push_regular_files(&dst_unit.join(OUT_DIR), &mut script_out_files);
                        let dst_run = dst_unit.join("run");
                        if std::fs::symlink_metadata(&dst_run).is_ok_and(|m| m.is_dir()) {
                            unchecked_mtime_targets.push(dst_run.join("stdout"));
                            unchecked_mtime_targets.push(dst_run.join("root-output"));
                            unchecked_mtime_targets.push(dst_run.join("invoked.timestamp"));
                        } else {
                            unchecked_mtime_targets.push(dst_unit.join("output"));
                            unchecked_mtime_targets.push(dst_unit.join("root-output"));
                            unchecked_mtime_targets.push(dst_unit.join("invoked.timestamp"));
                        }
                    }
                }
            }
        }
        let stamp_now = SystemTime::now();
        apply_restored_mtimes(&script_out_files, stamp_now, &mtime_targets, &unchecked_mtime_targets, stamp_now);
    }

    fn restore_companion_trees_into(
        &self,
        cast_key: &HexKey,
        plan: &CastPlan,
        dst_shelf: &Path,
    ) -> (usize, SystemTime) {
        if clones_switched_off() {
            return (0, SystemTime::now());
        }
        let shelf = dst_shelf;
        let tree_dir = self.companion_tree_dir(cast_key);
        if !std::fs::symlink_metadata(&tree_dir).is_ok_and(|m| m.is_dir()) {
            return (0, SystemTime::now());
        }
        enum TreeRestoreJob {
            TopLevel {
                src: PathBuf,
                dst: PathBuf,
                dst_leaf: &'static str,
                top_fp_entries: Option<Vec<(String, Vec<String>)>>,
            },
            BuildFingerprint {
                pkg: String,
                hash: String,
                src_fp: PathBuf,
                fp_leaves: Option<Vec<String>>,
                out_leaves: Option<Vec<String>>,
            },
            BuildScript {
                pkg: String,
                hash: String,
                src_unit: PathBuf,
                has_out_tmpl: Option<bool>,
                fp_leaves: Option<Vec<String>>,
                out_leaves: Option<Vec<String>>,
            },
            CustomBuild {
                pkg: String,
                hash: String,
                src_unit: PathBuf,
                is_run_dir: bool,
                has_out_dir: bool,
                has_stderr: Option<bool>,
                fp_leaves: Option<Vec<String>>,
                out_leaves: Option<Vec<String>>,
            },
        }
        struct TreeRestoreOutcome {
            restored: bool,
            script_out_files: Vec<PathBuf>,
            mtime_targets: Vec<PathBuf>,
            unchecked_mtime_targets: Vec<PathBuf>,
        }
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum BuildRootKind {
            Fingerprint = 0,
            Script = 1,
            Custom = 2,
        }

        let mut jobs: Vec<TreeRestoreJob> = Vec::new();
        let mut discovered: Vec<(BuildRootKind, String, String, TreeRestoreJob)> =
            if let Some(manifest) = load_tree_mtimes_manifest(&tree_dir) {
                if manifest.has_fp {
                    jobs.push(TreeRestoreJob::TopLevel {
                        src: tree_dir.join("fingerprint"),
                        dst: shelf.join(".fingerprint"),
                        dst_leaf: ".fingerprint",
                        top_fp_entries: manifest.top_fp_entries,
                    });
                }
                if manifest.has_inc {
                    jobs.push(TreeRestoreJob::TopLevel {
                        src: tree_dir.join("incremental"),
                        dst: shelf.join("incremental"),
                        dst_leaf: "incremental",
                        top_fp_entries: None,
                    });
                }
                let mut from_manifest = Vec::with_capacity(manifest.units.len());
                for unit in manifest.units {
                    let (kind, job) = match unit.kind {
                        0 => {
                            let src_fp = tree_dir
                                .join(BUILD_FINGERPRINTS_SUBDIR)
                                .join(&unit.pkg)
                                .join(&unit.hash)
                                .join("fingerprint");
                            (
                                BuildRootKind::Fingerprint,
                                TreeRestoreJob::BuildFingerprint {
                                    pkg: unit.pkg.clone(),
                                    hash: unit.hash.clone(),
                                    src_fp,
                                    fp_leaves: unit.fp_leaves,
                                    out_leaves: unit.out_leaves,
                                },
                            )
                        }
                        1 => {
                            let src_unit = tree_dir.join(BUILD_SCRIPTS_SUBDIR).join(&unit.pkg).join(&unit.hash);
                            (
                                BuildRootKind::Script,
                                TreeRestoreJob::BuildScript {
                                    pkg: unit.pkg.clone(),
                                    hash: unit.hash.clone(),
                                    src_unit,
                                    has_out_tmpl: Some(unit.flags & UNIT_FLAG_HAS_OUT_TMPL != 0),
                                    fp_leaves: unit.fp_leaves,
                                    out_leaves: unit.out_leaves,
                                },
                            )
                        }
                        _ => {
                            let src_unit = tree_dir.join(BUILD_CUSTOM_SUBDIR).join(&unit.pkg).join(&unit.hash);
                            (
                                BuildRootKind::Custom,
                                TreeRestoreJob::CustomBuild {
                                    pkg: unit.pkg.clone(),
                                    hash: unit.hash.clone(),
                                    src_unit,
                                    is_run_dir: unit.flags & UNIT_FLAG_RUN_DIR != 0,
                                    has_out_dir: unit.flags & UNIT_FLAG_HAS_OUT_DIR != 0,
                                    has_stderr: Some(unit.flags & UNIT_FLAG_HAS_STDERR != 0),
                                    fp_leaves: unit.fp_leaves,
                                    out_leaves: unit.out_leaves,
                                },
                            )
                        }
                    };
                    from_manifest.push((kind, unit.pkg, unit.hash, job));
                }
                from_manifest
            } else {
                for (src_leaf, dst_leaf) in [("fingerprint", ".fingerprint"), ("incremental", "incremental")] {
                    let src = tree_dir.join(src_leaf);
                    if std::fs::symlink_metadata(&src).is_ok_and(|m| m.is_dir()) {
                        jobs.push(TreeRestoreJob::TopLevel {
                            src,
                            dst: shelf.join(dst_leaf),
                            dst_leaf,
                            top_fp_entries: None,
                        });
                    }
                }

                // Collect `<pkg>` directories from all 3 build subtrees first, then scan `<pkg>/<hash>`
                // entries in parallel across up to `TREE_RESTORE_MAX_THREADS` threads.
                let mut pkg_scans: Vec<(BuildRootKind, PathBuf, String)> = Vec::new();
                for (kind, subdir) in [
                    (BuildRootKind::Fingerprint, BUILD_FINGERPRINTS_SUBDIR),
                    (BuildRootKind::Script, BUILD_SCRIPTS_SUBDIR),
                    (BuildRootKind::Custom, BUILD_CUSTOM_SUBDIR),
                ] {
                    let root = tree_dir.join(subdir);
                    if !std::fs::symlink_metadata(&root).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                    let Ok(pkgs) = std::fs::read_dir(&root) else { continue };
                    for pkg in pkgs.flatten() {
                        if !pkg.file_type().is_ok_and(|t| t.is_dir()) {
                            continue;
                        }
                        let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
                        if !leaf_is_safe(&pkg_name) {
                            continue;
                        }
                        pkg_scans.push((kind, pkg.path(), pkg_name));
                    }
                }

                let scan_pkg = |&(kind, ref pkg_path, ref pkg_name): &(BuildRootKind, PathBuf, String)| -> Vec<(BuildRootKind, String, String, TreeRestoreJob)> {
                    let mut found = Vec::new();
                    let Ok(hashes) = std::fs::read_dir(pkg_path) else { return found };
                    for hash in hashes.flatten() {
                        if !hash.file_type().is_ok_and(|t| t.is_dir()) {
                            continue;
                        }
                        let Some(hash_name) = hash.file_name().to_str().map(str::to_string) else { continue };
                        if !leaf_is_safe(&hash_name) {
                            continue;
                        }
                        let src_unit = hash.path();
                        match kind {
                            BuildRootKind::Fingerprint => {
                                let src_fp = src_unit.join("fingerprint");
                                if !std::fs::symlink_metadata(&src_fp).is_ok_and(|m| m.is_dir()) {
                                    continue;
                                }
                                found.push((
                                    kind,
                                    pkg_name.clone(),
                                    hash_name.clone(),
                                    TreeRestoreJob::BuildFingerprint {
                                        pkg: pkg_name.clone(),
                                        hash: hash_name,
                                        src_fp,
                                        fp_leaves: None,
                                        out_leaves: None,
                                    },
                                ));
                            }
                            BuildRootKind::Script => {
                                if !std::fs::symlink_metadata(src_unit.join(OUT_DIR)).is_ok_and(|m| m.is_dir())
                                    || !std::fs::symlink_metadata(src_unit.join("fingerprint")).is_ok_and(|m| m.is_dir())
                                {
                                    continue;
                                }
                                found.push((
                                    kind,
                                    pkg_name.clone(),
                                    hash_name.clone(),
                                    TreeRestoreJob::BuildScript {
                                        pkg: pkg_name.clone(),
                                        hash: hash_name,
                                        src_unit,
                                        has_out_tmpl: None,
                                        fp_leaves: None,
                                        out_leaves: None,
                                    },
                                ));
                            }
                            BuildRootKind::Custom => {
                                if !std::fs::symlink_metadata(src_unit.join("fingerprint")).is_ok_and(|m| m.is_dir()) {
                                    continue;
                                }
                                let is_run_dir = std::fs::symlink_metadata(src_unit.join("run-stdout.tmpl")).is_ok_and(|m| m.is_file())
                                    && std::fs::symlink_metadata(src_unit.join("run-root-output.tmpl")).is_ok_and(|m| m.is_file());
                                let is_legacy = !is_run_dir
                                    && std::fs::symlink_metadata(src_unit.join("output.tmpl")).is_ok_and(|m| m.is_file())
                                    && std::fs::symlink_metadata(src_unit.join("root-output.tmpl")).is_ok_and(|m| m.is_file());
                                if !is_run_dir && !is_legacy {
                                    continue;
                                }
                                let has_out_dir = std::fs::symlink_metadata(src_unit.join(OUT_DIR)).is_ok_and(|m| m.is_dir());
                                found.push((
                                    kind,
                                    pkg_name.clone(),
                                    hash_name.clone(),
                                    TreeRestoreJob::CustomBuild {
                                        pkg: pkg_name.clone(),
                                        hash: hash_name,
                                        src_unit,
                                        is_run_dir,
                                        has_out_dir,
                                        has_stderr: None,
                                        fp_leaves: None,
                                        out_leaves: None,
                                    },
                                ));
                            }
                        }
                    }
                    found
                };

                if pkg_scans.len() < TREE_DISCOVER_PARALLEL_FROM {
                    pkg_scans.iter().flat_map(scan_pkg).collect()
                } else {
                    let workers = std::thread::available_parallelism()
                        .map(usize::from)
                        .unwrap_or(4)
                        .min(TREE_RESTORE_MAX_THREADS)
                        .min(pkg_scans.len());
                    let next = AtomicUsize::new(0);
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(workers);
                        for _ in 0..workers {
                            handles.push(s.spawn(|| {
                                let mut local = Vec::new();
                                loop {
                                    let i = next.fetch_add(1, Ordering::Relaxed);
                                    if i >= pkg_scans.len() {
                                        break;
                                    }
                                    local.extend(scan_pkg(&pkg_scans[i]));
                                }
                                local
                            }));
                        }
                        let mut all = Vec::new();
                        for handle in handles {
                            if let Ok(local) = handle.join() {
                                all.extend(local);
                            }
                        }
                        all
                    })
                }
            };

        // Preserve deterministic priority order: build-fingerprints -> build-scripts -> build-custom.
        discovered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        let mut seen_units: HashSet<(String, String)> = HashSet::with_capacity(discovered.len());
        let mut has_build_jobs = false;
        for (_, pkg_name, hash_name, job) in discovered {
            if seen_units.insert((pkg_name, hash_name)) {
                has_build_jobs = true;
                jobs.push(job);
            }
        }

        // Validate/create `<shelf>/build` once before workers create `<pkg>/<hash>` dirs in parallel.
        let verified_build_root = if has_build_jobs {
            let mut root_set = HashSet::new();
            match ensure_safe_dir_cached(shelf, BUILD_DIR, &mut root_set) {
                Ok(dir) => Some(dir),
                Err(_) => return (0, SystemTime::now()),
            }
        } else {
            None
        };

        let pid = std::process::id();
        let run_job = |job: &TreeRestoreJob, verified_dirs: &mut HashSet<PathBuf>| -> TreeRestoreOutcome {
            let mut out = TreeRestoreOutcome {
                restored: false,
                script_out_files: Vec::new(),
                mtime_targets: Vec::new(),
                unchecked_mtime_targets: Vec::new(),
            };
            match job {
                TreeRestoreJob::TopLevel { src, dst, dst_leaf, top_fp_entries } => {
                    let temp = shelf.join(format!(".{dst_leaf}.wz~{pid}.{}", next_seq()));
                    if clone_dir_or_fail(src, &temp).is_err() {
                        let _ = erase_path(&temp);
                        return out;
                    }
                    if swap_dir_into_place(&temp, dst).is_err() {
                        let _ = erase_path(&temp);
                        return out;
                    }
                    if *dst_leaf == ".fingerprint" {
                        if let Some(entries) = top_fp_entries {
                            for (dir_name, leaves) in entries {
                                let sub_dir = dst.join(dir_name);
                                out.mtime_targets.reserve(leaves.len());
                                for leaf in leaves {
                                    out.mtime_targets.push(sub_dir.join(leaf));
                                }
                            }
                        } else if let Ok(entries) = std::fs::read_dir(dst) {
                            for entry in entries.flatten() {
                                if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                                    continue;
                                }
                                push_regular_files_known_dir(&entry.path(), &mut out.mtime_targets);
                            }
                        }
                    }
                    out.restored = true;
                }
                TreeRestoreJob::BuildFingerprint { pkg, hash, src_fp, fp_leaves, out_leaves } => {
                    let unit_rel = format!("{BUILD_DIR}/{pkg}/{hash}");
                    let Ok(dst_unit) = ensure_safe_dir_cached(shelf, &unit_rel, verified_dirs) else { return out };
                    let dst_fp = dst_unit.join("fingerprint");
                    let temp = dst_unit.join(format!(".fingerprint.wz~{pid}.{}", next_seq()));
                    if clone_dir_or_fail(src_fp, &temp).is_err() {
                        let _ = erase_path(&temp);
                        return out;
                    }
                    if swap_dir_into_place(&temp, &dst_fp).is_err() {
                        let _ = erase_path(&temp);
                        return out;
                    }
                    if let Some(leaves) = out_leaves {
                        if !leaves.is_empty() {
                            let dst_out = dst_unit.join(OUT_DIR);
                            if std::fs::symlink_metadata(&dst_out).is_ok_and(|m| m.is_dir()) {
                                out.mtime_targets.reserve(leaves.len());
                                for leaf in leaves {
                                    out.mtime_targets.push(dst_out.join(leaf));
                                }
                            }
                        }
                    } else {
                        push_regular_files(&dst_unit.join(OUT_DIR), &mut out.mtime_targets);
                    }
                    if let Some(leaves) = fp_leaves {
                        out.mtime_targets.reserve(leaves.len());
                        for leaf in leaves {
                            out.mtime_targets.push(dst_fp.join(leaf));
                        }
                    } else {
                        push_regular_files_known_dir(&dst_fp, &mut out.mtime_targets);
                    }
                    out.restored = true;
                }
                TreeRestoreJob::BuildScript { pkg, hash, src_unit, has_out_tmpl, fp_leaves, out_leaves } => {
                    let unit_rel = format!("{BUILD_DIR}/{pkg}/{hash}");
                    let Ok(dst_unit) = ensure_safe_dir_cached(shelf, &unit_rel, verified_dirs) else { return out };
                    let src_out = src_unit.join(OUT_DIR);
                    let src_fp = src_unit.join("fingerprint");
                    let dst_out = dst_unit.join(OUT_DIR);
                    let dst_fp = dst_unit.join("fingerprint");
                    let temp_out = dst_unit.join(format!(".out.wz~{pid}.{}", next_seq()));
                    if clone_dir_or_fail(&src_out, &temp_out).is_err() {
                        let _ = erase_path(&temp_out);
                        return out;
                    }
                    if swap_dir_into_place(&temp_out, &dst_out).is_err() {
                        let _ = erase_path(&temp_out);
                        return out;
                    }
                    let src_tmpl_dir = src_unit.join("out-tmpl");
                    let mut tmpl_ok = true;
                    let mut tmpl_out_files: Vec<PathBuf> = Vec::new();
                    if has_out_tmpl.unwrap_or_else(|| std::fs::symlink_metadata(&src_tmpl_dir).is_ok_and(|m| m.is_dir()))
                        && let Ok(entries) = std::fs::read_dir(&src_tmpl_dir)
                    {
                        for entry in entries.flatten() {
                            if !entry.file_type().is_ok_and(|t| t.is_file()) {
                                continue;
                            }
                            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                                tmpl_ok = false;
                                break;
                            };
                            let Some(leaf) = name.strip_suffix(".tmpl") else { continue };
                            if !leaf_is_safe(leaf) {
                                tmpl_ok = false;
                                break;
                            }
                            let Ok(tmpl) = std::fs::read_to_string(entry.path()) else {
                                tmpl_ok = false;
                                break;
                            };
                            let expanded = expand_text(&tmpl, plan);
                            let dst_file = dst_out.join(leaf);
                            if write_atomic_bytes_existing(&dst_file, expanded.as_bytes()).is_err()
                                || chmod_path(&dst_file, RESTORED_EXEC_MODE).is_err()
                            {
                                tmpl_ok = false;
                                break;
                            }
                            tmpl_out_files.push(dst_file);
                        }
                    }
                    if !tmpl_ok {
                        return out;
                    }
                    let temp_fp = dst_unit.join(format!(".fingerprint.wz~{pid}.{}", next_seq()));
                    if clone_dir_or_fail(&src_fp, &temp_fp).is_err() {
                        let _ = erase_path(&temp_fp);
                        return out;
                    }
                    if swap_dir_into_place(&temp_fp, &dst_fp).is_err() {
                        let _ = erase_path(&temp_fp);
                        return out;
                    }
                    if let Some(leaves) = out_leaves {
                        out.script_out_files.reserve(leaves.len() + tmpl_out_files.len());
                        for leaf in leaves {
                            out.script_out_files.push(dst_out.join(leaf));
                        }
                        out.script_out_files.extend(tmpl_out_files);
                    } else {
                        push_regular_files_known_dir(&dst_out, &mut out.script_out_files);
                    }
                    if let Some(leaves) = fp_leaves {
                        out.mtime_targets.reserve(leaves.len());
                        for leaf in leaves {
                            out.mtime_targets.push(dst_fp.join(leaf));
                        }
                    } else {
                        push_regular_files_known_dir(&dst_fp, &mut out.mtime_targets);
                    }
                    out.restored = true;
                }
                TreeRestoreJob::CustomBuild {
                    pkg,
                    hash,
                    src_unit,
                    is_run_dir,
                    has_out_dir,
                    has_stderr,
                    fp_leaves,
                    out_leaves,
                } => {
                    let unit_rel = format!("{BUILD_DIR}/{pkg}/{hash}");
                    let Ok(dst_unit) = ensure_safe_dir_cached(shelf, &unit_rel, verified_dirs) else { return out };
                    let src_fp = src_unit.join("fingerprint");
                    let dst_fp = dst_unit.join("fingerprint");
                    if *has_out_dir {
                        let temp_out = dst_unit.join(format!(".out.wz~{pid}.{}", next_seq()));
                        if clone_dir_or_fail(&src_unit.join(OUT_DIR), &temp_out).is_err() {
                            let _ = erase_path(&temp_out);
                            return out;
                        }
                        if swap_dir_into_place(&temp_out, &dst_unit.join(OUT_DIR)).is_err() {
                            let _ = erase_path(&temp_out);
                            return out;
                        }
                    }
                    let mut unit_mtimes: Vec<PathBuf> = Vec::new();
                    let mut unit_unchecked: Vec<PathBuf> = Vec::new();
                    if *is_run_dir {
                        let Ok(stdout_tmpl) = std::fs::read_to_string(src_unit.join("run-stdout.tmpl")) else { return out };
                        let Ok(root_tmpl) = std::fs::read_to_string(src_unit.join("run-root-output.tmpl")) else { return out };
                        let stdout_expanded = expand_text(&stdout_tmpl, plan);
                        let root_expanded = expand_text(&root_tmpl, plan);
                        let stderr_expanded = match *has_stderr {
                            Some(false) => None,
                            Some(true) => {
                                let Ok(mut f) = open_unfollowed(&src_unit.join("run-stderr.tmpl")) else { return out };
                                if !f.metadata().is_ok_and(|m| m.is_file()) {
                                    return out;
                                }
                                let mut text = String::new();
                                if f.read_to_string(&mut text).is_err() {
                                    return out;
                                }
                                Some(expand_text(&text, plan))
                            }
                            None => match open_unfollowed(&src_unit.join("run-stderr.tmpl")) {
                                Ok(mut f) => {
                                    if !f.metadata().is_ok_and(|m| m.is_file()) {
                                        return out;
                                    }
                                    let mut text = String::new();
                                    if f.read_to_string(&mut text).is_err() {
                                        return out;
                                    }
                                    Some(expand_text(&text, plan))
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                                Err(_) => return out,
                            },
                        };
                        let Ok(dst_run) = write_run_dir_atomic(
                            &dst_unit,
                            stdout_expanded.as_bytes(),
                            root_expanded.as_bytes(),
                            stderr_expanded.as_deref().map(str::as_bytes),
                            pid,
                        ) else {
                            return out;
                        };
                        unit_mtimes.push(dst_run.join("stdout"));
                        unit_mtimes.push(dst_run.join("root-output"));
                        unit_mtimes.push(dst_run.join("invoked.timestamp"));
                    } else {
                        let Ok(output_tmpl) = std::fs::read_to_string(src_unit.join("output.tmpl")) else { return out };
                        let Ok(root_output_tmpl) = std::fs::read_to_string(src_unit.join("root-output.tmpl")) else { return out };
                        let output_expanded = expand_text(&output_tmpl, plan);
                        let root_output_expanded = expand_text(&root_output_tmpl, plan);
                        let dst_output = dst_unit.join("output");
                        let dst_root_output = dst_unit.join("root-output");
                        if write_atomic_bytes_existing(&dst_output, output_expanded.as_bytes()).is_err()
                            || write_atomic_bytes_existing(&dst_root_output, root_output_expanded.as_bytes()).is_err()
                        {
                            return out;
                        }
                        unit_mtimes.push(dst_output);
                        unit_mtimes.push(dst_root_output);
                        unit_unchecked.push(dst_unit.join("invoked.timestamp"));
                    }
                    let temp_fp = dst_unit.join(format!(".fingerprint.wz~{pid}.{}", next_seq()));
                    if clone_dir_or_fail(&src_fp, &temp_fp).is_err() {
                        let _ = erase_path(&temp_fp);
                        return out;
                    }
                    if swap_dir_into_place(&temp_fp, &dst_fp).is_err() {
                        let _ = erase_path(&temp_fp);
                        return out;
                    }
                    if let Some(leaves) = out_leaves {
                        if !leaves.is_empty() {
                            let dst_out = dst_unit.join(OUT_DIR);
                            if *has_out_dir
                                || std::fs::symlink_metadata(&dst_out).is_ok_and(|m| m.is_dir())
                            {
                                out.script_out_files.reserve(leaves.len());
                                for leaf in leaves {
                                    out.script_out_files.push(dst_out.join(leaf));
                                }
                            }
                        }
                    } else if *has_out_dir {
                        push_regular_files_known_dir(&dst_unit.join(OUT_DIR), &mut out.script_out_files);
                    } else {
                        push_regular_files(&dst_unit.join(OUT_DIR), &mut out.script_out_files);
                    }
                    if let Some(leaves) = fp_leaves {
                        out.mtime_targets.reserve(leaves.len());
                        for leaf in leaves {
                            out.mtime_targets.push(dst_fp.join(leaf));
                        }
                    } else {
                        push_regular_files_known_dir(&dst_fp, &mut out.mtime_targets);
                    }
                    out.mtime_targets.extend(unit_mtimes);
                    out.unchecked_mtime_targets.extend(unit_unchecked);
                    out.restored = true;
                }
            }
            out
        };

        let outcomes: Vec<TreeRestoreOutcome> = if jobs.len() < TREE_RESTORE_PARALLEL_FROM {
            let mut local_verified = HashSet::new();
            if let Some(ref b) = verified_build_root {
                local_verified.insert(b.clone());
            }
            jobs.iter().map(|job| run_job(job, &mut local_verified)).collect()
        } else {
            let workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .min(TREE_RESTORE_MAX_THREADS)
                .min(jobs.len());
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(s.spawn(|| {
                        let mut local_verified = HashSet::new();
                        if let Some(ref b) = verified_build_root {
                            local_verified.insert(b.clone());
                        }
                        let mut local = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= jobs.len() {
                                break;
                            }
                            local.push(run_job(&jobs[i], &mut local_verified));
                        }
                        local
                    }));
                }
                let mut all = Vec::with_capacity(jobs.len());
                for handle in handles {
                    if let Ok(local) = handle.join() {
                        all.extend(local);
                    }
                }
                all
            })
        };

        let mut restored = 0usize;
        let mut mtime_targets: Vec<PathBuf> = Vec::new();
        let mut unchecked_mtime_targets: Vec<PathBuf> = Vec::new();
        let mut script_out_files: Vec<PathBuf> = Vec::new();
        for o in outcomes {
            if o.restored {
                restored += 1;
            }
            script_out_files.extend(o.script_out_files);
            mtime_targets.extend(o.mtime_targets);
            unchecked_mtime_targets.extend(o.unchecked_mtime_targets);
        }

        // Capture a single shared timestamp AFTER all artifacts & `build_script_build`
        // binaries are on disk: stamp EVERY restored output, `build_script_build` binary,
        // `invoked.timestamp`, and `run/{stdout,root-output}` to the exact same `stamp_now`
        // so `dep_mtime <= consumer_mtime` holds across the entire Cargo dependency graph,
        // including build-scripts that depend on proc-macro / build-dependency crates.
        // Files in `script_out_files` and `mtime_targets` were already confirmed to be
        // regular non-symlink files via `DirEntry::file_type()` or `write_atomic_bytes_existing`.
        let stamp_now = SystemTime::now();
        apply_restored_mtimes(&script_out_files, stamp_now, &mtime_targets, &unchecked_mtime_targets, stamp_now);
        (restored, stamp_now)
    }

    /// Stores a companion binary blob under `cast-companions/blobs/<shard>/<sha256>` using
    /// APFS CoW clones on macOS so zero extra disk blocks are duplicated.
    fn stage_companion_blob(&self, src: &Path, executable: bool) -> Result<(HexKey, u64), String> {
        let staging = self.dock_path("castcomp").map_err(|e| e.to_string())?;
        let staged = (|| -> Result<(HexKey, u64), String> {
            let mut hasher = Sha256::new();
            let mut size = 0u64;
            let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
            let cloned = cfg!(target_os = "macos") && !clones_switched_off() && reflink_or_fail(src, &staging).is_ok();
            let fail = |e: std::io::Error| format!("{}: {e}", src.display());
            if cloned {
                let mut input = open_unfollowed(&staging).map_err(fail)?;
                loop {
                    let n = input.read(&mut buf).map_err(fail)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    size += n as u64;
                }
            } else {
                let mut input = open_unfollowed(src).map_err(fail)?;
                let mut output = mint_owner_file(&staging).map_err(fail)?;
                loop {
                    let n = input.read(&mut buf).map_err(fail)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    output.write_all(&buf[..n]).map_err(fail)?;
                    size += n as u64;
                }
                output.flush().map_err(fail)?;
            }
            chmod_path(&staging, if executable { OBJECT_EXEC_MODE } else { OBJECT_FILE_MODE }).map_err(fail)?;
            Ok((HexKey::from_digest(&hasher.finish()), size))
        })();
        let (key, size) = match staged {
            Ok(done) => done,
            Err(why) => {
                let _ = std::fs::remove_file(&staging);
                return Err(why);
            }
        };
        let dest = self.companion_blob_path(&key);
        if dest.is_file() {
            let _ = std::fs::remove_file(&staging);
            return Ok((key, size));
        }
        if let Some(parent) = dest.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            let _ = std::fs::remove_file(&staging);
            return Err(e.to_string());
        }
        if let Err(e) = std::fs::rename(&staging, &dest) {
            let _ = std::fs::remove_file(&staging);
            if !dest.is_file() {
                return Err(e.to_string());
            }
        }
        Ok((key, size))
    }

    /// Captures and stores the lean companion bundle (`.whizzler-delta/`, `.wz-splice/`,
    /// referenced `deps/` rlibs/exes not in `primary_rels`, and `*.trim-paths.json`) for
    /// `cast_key` under `LatchKind::Cast`.
    pub(crate) fn record_companion(
        &self,
        cast_key: &HexKey,
        scene: &CaptureScene,
        primary_rels: &BTreeSet<String>,
    ) -> Result<bool, String> {
        let shelf_real = std::fs::canonicalize(&scene.shelf).unwrap_or_else(|_| scene.shelf.clone());
        let rules = template_rules(scene);
        let mut bundle = CompanionBundle {
            splices: Vec::new(),
            blobs: Vec::new(),
            texts: Vec::new(),
        };
        let mut referenced_shelf_bins: BTreeSet<String> = BTreeSet::new();

        // 1. Capture `.wz-splice/<tag>/`
        let splice_root = scene.shelf.join(SPLICE_DIR);
        if std::fs::symlink_metadata(&splice_root).is_ok_and(|m| m.is_dir())
            && let Ok(entries) = std::fs::read_dir(&splice_root)
        {
            for entry in entries.flatten() {
                let tag_dir = entry.path();
                let Some(old_tag) = entry.file_name().to_str().map(str::to_string) else { continue };
                if !std::fs::symlink_metadata(&tag_dir).is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let links_path = tag_dir.join("image.links");
                let Ok(links_raw) = std::fs::read_to_string(&links_path) else { continue };
                let Ok(links_doc) = serde_json::from_str::<Value>(&links_raw) else { continue };
                let Some(output_str) = links_doc.get("output").and_then(Value::as_str) else { continue };
                let Some(output_rel) = strip_shelf_rel(Path::new(output_str), &scene.shelf, &shelf_real) else {
                    continue;
                };
                referenced_shelf_bins.insert(output_rel.clone());
                if let Some(rlibs) = links_doc.get("rlibs").and_then(Value::as_array) {
                    for r in rlibs {
                        if let Some(p) = r.get("path").and_then(Value::as_str)
                            && let Some(rel) = strip_shelf_rel(Path::new(p), &scene.shelf, &shelf_real)
                        {
                            referenced_shelf_bins.insert(rel);
                        }
                    }
                }
                let mut sblobs = Vec::new();
                for leaf in ["image.snap", "image.prepared", "image.prepared.symidx", "image.snap.map"] {
                    let p = tag_dir.join(leaf);
                    let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
                    if !meta.is_file() {
                        continue;
                    }
                    let executable = if cfg!(unix) { has_exec_bit(&meta) } else { leaf == "image.snap" || leaf == "image.prepared" };
                    let (key, size) = self.stage_companion_blob(&p, executable)?;
                    sblobs.push(CompanionBlob { rel: leaf.to_string(), key, size, executable });
                }
                if !sblobs.is_empty() {
                    bundle.splices.push(SpliceEntry {
                        output_rel,
                        old_tag,
                        links_templated: template_json_text(&links_raw, &rules),
                        blobs: sblobs,
                    });
                }
            }
        }
        bundle.splices.sort_by(|a, b| a.output_rel.cmp(&b.output_rel));

        // 2. Capture `.whizzler-delta/`
        let delta_root = scene.shelf.join(DELTA_DIR);
        if std::fs::symlink_metadata(&delta_root).is_ok_and(|m| m.is_dir()) {
            wait_for_hot_state(&delta_root);
            self.collect_delta_dir(&delta_root, &scene.shelf, &shelf_real, &rules, &mut bundle, &mut referenced_shelf_bins)?;
        }

        // 3. Stage any referenced `deps/` or `build/*/out/` artifacts not already in `CastRecord::artifacts`
        // (essential for `cargo build` mode where `record.artifacts` only lists uplifted `<shelf>/<exe>`!).
        for rel in referenced_shelf_bins {
            if primary_rels.contains(&rel) || !companion_rel_is_safe(&rel) {
                continue;
            }
            let abs = join_rel_native(&scene.shelf, &rel);
            let Ok(meta) = std::fs::symlink_metadata(&abs) else { continue };
            if !meta.is_file() {
                continue;
            }
            let executable = if cfg!(unix) { has_exec_bit(&meta) } else { false };
            let (key, size) = self.stage_companion_blob(&abs, executable)?;
            bundle.blobs.push(CompanionBlob { rel, key, size, executable });
        }

        // 4. Capture `*.trim-paths.json` sidecars (lightweight, only 1-2 files per build).
        self.collect_trim_paths_sidecars(&scene.shelf, &rules, &mut bundle);

        // 5. Snapshot `.fingerprint/`, Cargo 1.102+ `build/*/*/fingerprint/`, portable `custom-build` units, and small `incremental/` via APFS directory `clonefile`.
        let mut covered_rels = primary_rels.clone();
        for blob in &bundle.blobs {
            covered_rels.insert(blob.rel.clone());
        }
        let has_trees = self.record_companion_trees(cast_key, scene, &rules, &covered_rels);

        if bundle.is_empty() && !has_trees {
            return Ok(false);
        }

        self.ready_dir(&[AREA_CAST_COMPANIONS, cast_key.shard()]).map_err(|e| e.to_string())?;
        let manifest_path = self.companion_manifest_path(cast_key);
        let encoded = bundle.encode();
        write_atomic_bytes(&manifest_path, encoded.as_bytes()).map_err(|e| e.to_string())?;
        Ok(true)
    }

    fn collect_delta_dir(
        &self,
        delta_root: &Path,
        shelf: &Path,
        shelf_real: &Path,
        rules: &[(String, &'static str)],
        bundle: &mut CompanionBundle,
        referenced_bins: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        let mut stack = vec![(delta_root.to_path_buf(), DELTA_DIR.to_string())];
        while let Some((dir, rel_prefix)) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            let mut items: Vec<_> = entries.flatten().collect();
            items.sort_by_key(|e| e.file_name());
            for entry in items {
                let path = entry.path();
                let Some(leaf) = entry.file_name().to_str().map(str::to_string) else { continue };
                let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
                let rel = format!("{rel_prefix}/{leaf}");
                if meta.is_dir() {
                    if matches!(leaf.as_str(), "recipes" | "fast-bins") {
                        stack.push((path, rel));
                    }
                    continue;
                }
                if !meta.is_file() {
                    continue;
                }
                // Skip transient lock/pending/delta files.
                if leaf == "hot-state.pending"
                    || leaf == "hot-state.lock"
                    || leaf.starts_with("hot-state.job.")
                    || leaf.ends_with(".whizzler-delta.o")
                    || leaf.ends_with(".whizzler-delta.roots")
                    || leaf == "delta.o"
                {
                    continue;
                }
                let is_abi_sidecar = leaf.ends_with(".whizzler-abi") || leaf.ends_with(".whizzler-base-abi");
                let is_blob = leaf.ends_with(".whizzler-base-rlib") || leaf.ends_with(".whizzler-base-rmeta");
                if is_blob {
                    let (key, size) = self.stage_companion_blob(&path, false)?;
                    bundle.blobs.push(CompanionBlob { rel, key, size, executable: false });
                    continue;
                }
                if is_abi_sidecar {
                    // v2 writes JSON `DeltaAbiFingerprint` into `*.whizzler-abi` / `*.whizzler-base-abi`;
                    // v1 writes opaque binary blobs. Detect JSON and route v2 through `delta-abi`.
                    if meta.len() <= INLINE_FILE_CAP
                        && let Ok(text) = std::fs::read_to_string(&path)
                        && text.trim_start().starts_with('{')
                    {
                        if !verify_delta_abi_json(&text) {
                            continue;
                        }
                        let Some(templated) = template_json_text_checked(&text, rules) else {
                            continue;
                        };
                        if let Ok(doc) = serde_json::from_str::<Value>(&text)
                            && let Some(artifacts) = doc.get("artifacts").and_then(Value::as_array)
                        {
                            for a in artifacts {
                                if let Some(p) = a.get("path").and_then(Value::as_str)
                                    && let Some(a_rel) = strip_shelf_rel(Path::new(p), shelf, shelf_real)
                                {
                                    referenced_bins.insert(a_rel);
                                }
                            }
                        }
                        bundle.texts.push(CompanionText { rel, kind: "delta-abi".to_string(), body: templated });
                        continue;
                    }
                    let (key, size) = self.stage_companion_blob(&path, false)?;
                    bundle.blobs.push(CompanionBlob { rel, key, size, executable: false });
                    continue;
                }
                if meta.len() > INLINE_FILE_CAP {
                    continue;
                }
                let Ok(text) = std::fs::read_to_string(&path) else { continue };
                let (kind, body) = if rel == format!("{DELTA_DIR}/hot-state.json") {
                    ("hot-state", template_json_text(&text, rules))
                } else if leaf == DELTA_ABI_SIDECAR_FILENAME || leaf.ends_with(DELTA_ABI_SIDECAR_FILENAME) {
                    if !verify_delta_abi_json(&text) {
                        continue;
                    }
                    let Some(templated) = template_json_text_checked(&text, rules) else {
                        continue;
                    };
                    if let Ok(doc) = serde_json::from_str::<Value>(&text)
                        && let Some(artifacts) = doc.get("artifacts").and_then(Value::as_array)
                    {
                        for a in artifacts {
                            if let Some(p) = a.get("path").and_then(Value::as_str)
                                && let Some(a_rel) = strip_shelf_rel(Path::new(p), shelf, shelf_real)
                            {
                                referenced_bins.insert(a_rel);
                            }
                        }
                    }
                    ("delta-abi", templated)
                } else if rel_prefix == format!("{DELTA_DIR}/recipes") && leaf.ends_with(".recipe.json") {
                    if let Ok(doc) = serde_json::from_str::<Value>(&text)
                        && let Some(rlib) = doc.get("rlib").and_then(Value::as_str)
                        && let Some(rlib_rel) = strip_shelf_rel(Path::new(rlib), shelf, shelf_real)
                    {
                        referenced_bins.insert(rlib_rel);
                    }
                    ("recipe", template_json_text(&text, rules))
                } else if rel_prefix == format!("{DELTA_DIR}/fast-bins") && leaf.ends_with(".json") {
                    if let Ok(doc) = serde_json::from_str::<Value>(&text) {
                        if let Some(out) = doc.get("output").and_then(Value::as_str)
                            && let Some(out_rel) = strip_shelf_rel(Path::new(out), shelf, shelf_real)
                        {
                            referenced_bins.insert(out_rel);
                        }
                        if let Some(rlibs) = doc.get("rlibs").and_then(Value::as_array) {
                            for r in rlibs {
                                if let Some(p) = r.as_str()
                                    && let Some(r_rel) = strip_shelf_rel(Path::new(p), shelf, shelf_real)
                                {
                                    referenced_bins.insert(r_rel);
                                }
                            }
                        }
                    }
                    ("fast-bin", template_json_text(&text, rules))
                } else if leaf.ends_with(".whizzler-inputs") {
                    ("inputs", template_text(&text, rules))
                } else if leaf.ends_with(".json") {
                    ("json", template_json_text(&text, rules))
                } else {
                    ("text", template_text(&text, rules))
                };
                bundle.texts.push(CompanionText { rel, kind: kind.to_string(), body });
            }
        }
        Ok(())
    }

    fn collect_trim_paths_sidecars(
        &self,
        shelf: &Path,
        rules: &[(String, &'static str)],
        bundle: &mut CompanionBundle,
    ) {
        let mut push_trim_paths = |path: &Path, rel: String| {
            let Ok(meta) = std::fs::symlink_metadata(path) else { return };
            if !meta.is_file() || meta.len() > INLINE_FILE_CAP || !companion_rel_is_safe(&rel) {
                return;
            }
            if let Ok(text) = std::fs::read_to_string(path) {
                bundle.texts.push(CompanionText {
                    rel,
                    kind: "json".to_string(),
                    body: template_json_text(&text, rules),
                });
            }
        };

        for (dir, prefix) in [
            (shelf.to_path_buf(), String::new()),
            (shelf.join(EXAMPLES_DIR), EXAMPLES_DIR.to_string()),
            (shelf.join(DEPS_DIR), DEPS_DIR.to_string()),
        ] {
            if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let Some(leaf) = entry.file_name().to_str().map(str::to_string) else { continue };
                if !is_trim_paths_sidecar(&leaf) {
                    continue;
                }
                let rel = if prefix.is_empty() { leaf } else { format!("{prefix}/{leaf}") };
                push_trim_paths(&entry.path(), rel);
            }
        }

        let build_root = shelf.join(BUILD_DIR);
        if std::fs::symlink_metadata(&build_root).is_ok_and(|m| m.is_dir())
            && let Ok(pkgs) = std::fs::read_dir(&build_root)
        {
            for pkg in pkgs.flatten() {
                let pkg_path = pkg.path();
                let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
                if !std::fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let Ok(hashes) = std::fs::read_dir(&pkg_path) else { continue };
                for hash in hashes.flatten() {
                    let hash_path = hash.path();
                    let Some(hash_name) = hash.file_name().to_str().map(str::to_string) else { continue };
                    let out_dir = hash_path.join(OUT_DIR);
                    if !std::fs::symlink_metadata(&out_dir).is_ok_and(|m| m.is_dir()) {
                        continue;
                    }
                    let Ok(files) = std::fs::read_dir(&out_dir) else { continue };
                    for file in files.flatten() {
                        let Some(leaf) = file.file_name().to_str().map(str::to_string) else { continue };
                        if is_trim_paths_sidecar(&leaf) {
                            push_trim_paths(
                                &file.path(),
                                format!("{BUILD_DIR}/{pkg_name}/{hash_name}/{OUT_DIR}/{leaf}"),
                            );
                        }
                    }
                }
            }
        }
    }

    /// Restores the companion bundle (if present) for `cast_key` into `plan.shelf`.
    /// Cleans up any partially written companion files if an error occurs mid-restore.
    pub(crate) fn restore_companion(&self, cast_key: &HexKey, plan: &CastPlan) -> Result<CompanionRestore, String> {
        let tree_restored = self.restore_companion_trees(cast_key, plan);
        let manifest_path = self.companion_manifest_path(cast_key);
        let Ok(mut file) = open_unfollowed(&manifest_path) else {
            return Ok(CompanionRestore { restored: tree_restored, hot_state_restored: false, hot_shape: None });
        };
        let bytes = read_capped(&mut file, COMPANION_LIMIT_BYTES).map_err(|e| e.to_string())?;
        let Some(bundle) = CompanionBundle::decode(&bytes) else {
            return Err("companion bundle failed to decode".to_string());
        };

        let mut written_files: Vec<PathBuf> = Vec::new();
        let outcome = self.restore_companion_inner(cast_key, &bundle, plan, &mut written_files);
        if outcome.is_err() {
            for path in written_files.iter().rev() {
                let _ = std::fs::remove_file(path);
            }
        }
        outcome.map(|(n, hot_state_restored, hot_shape)| CompanionRestore {
            restored: n + tree_restored,
            hot_state_restored,
            hot_shape,
        })
    }

    fn restore_companion_inner(
        &self,
        cast_key: &HexKey,
        bundle: &CompanionBundle,
        plan: &CastPlan,
        written_files: &mut Vec<PathBuf>,
    ) -> Result<(usize, bool, Option<String>), String> {
        let mut restored = 0usize;
        let mut hot_state_restored = false;
        let mut hot_shape: Option<String> = None;

        struct BlobRestoreJob {
            src: PathBuf,
            dest: PathBuf,
            key: HexKey,
            executable: bool,
            is_splice: bool,
        }
        struct SpliceMeta {
            splice_dir_rel: String,
            links_templated: String,
            snap_path: Option<PathBuf>,
            has_prepared: bool,
        }

        // Pre-validate paths and create/verify each unique parent directory once (without
        // following symlinks) before restoring companion and `.wz-splice/<tag>/` blobs.
        let mut verified_dirs: HashSet<PathBuf> = HashSet::new();
        let total_blobs_hint = bundle.blobs.len() + bundle.splices.iter().map(|s| s.blobs.len()).sum::<usize>();
        let mut blob_jobs: Vec<BlobRestoreJob> = Vec::with_capacity(total_blobs_hint);
        // Case-fold relative paths so case-insensitive filesystems (macOS APFS / Windows)
        // never race two case-colliding entries across parallel restore workers.
        let mut seen_dests: HashSet<String> = HashSet::with_capacity(total_blobs_hint);
        let mut has_dup_dest = false;

        let resolve_dest = |rel: &str, verified: &mut HashSet<PathBuf>| -> Result<PathBuf, String> {
            if !companion_rel_is_safe(rel) {
                return Err(format!("unsafe companion path: {rel}"));
            }
            match rel.rsplit_once('/') {
                Some((parent_rel, leaf)) => Ok(ensure_safe_dir_cached(&plan.shelf, parent_rel, verified)?.join(leaf)),
                None => Ok(plan.shelf.join(rel)),
            }
        };

        for blob in &bundle.blobs {
            let dest = resolve_dest(&blob.rel, &mut verified_dirs)?;
            if !seen_dests.insert(blob.rel.to_ascii_lowercase()) {
                has_dup_dest = true;
            }
            blob_jobs.push(BlobRestoreJob {
                src: self.companion_blob_path(&blob.key),
                dest,
                key: blob.key,
                executable: blob.executable,
                is_splice: false,
            });
        }

        let mut tag_map: HashMap<String, String> = HashMap::new();
        let mut splice_meta: Vec<SpliceMeta> = Vec::with_capacity(bundle.splices.len());
        for splice in &bundle.splices {
            if !companion_rel_is_safe(&splice.output_rel) {
                continue;
            }
            let new_output = join_rel_native(&plan.shelf, &splice.output_rel);
            let new_tag = hex_of(new_output.as_os_str().as_encoded_bytes())[..16].to_string();
            tag_map.insert(splice.old_tag.clone(), new_tag.clone());
            let splice_dir_rel = format!("{SPLICE_DIR}/{new_tag}");

            let mut snap_path: Option<PathBuf> = None;
            let mut has_prepared = false;
            for blob in &splice.blobs {
                let rel = format!("{splice_dir_rel}/{}", blob.rel);
                let dest = resolve_dest(&rel, &mut verified_dirs)?;
                if !seen_dests.insert(rel.to_ascii_lowercase()) {
                    has_dup_dest = true;
                }
                if blob.rel == "image.snap" {
                    snap_path = Some(dest.clone());
                } else if blob.rel == "image.prepared" {
                    has_prepared = true;
                }
                blob_jobs.push(BlobRestoreJob {
                    src: self.companion_blob_path(&blob.key),
                    dest,
                    key: blob.key,
                    executable: blob.executable,
                    is_splice: true,
                });
            }
            splice_meta.push(SpliceMeta {
                splice_dir_rel,
                links_templated: splice.links_templated.clone(),
                snap_path,
                has_prepared,
            });
        }

        let pid = std::process::id();
        let restore_one_blob = |job_idx: usize, job: &BlobRestoreJob| -> Result<(), String> {
            let src_ok = std::fs::symlink_metadata(&job.src)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
            if !src_ok {
                let kind = if job.is_splice { "splice" } else { "companion" };
                return Err(format!("missing {kind} blob {}", job.key));
            }
            let parent = job.dest.parent().ok_or_else(|| {
                if job.is_splice { "missing splice parent" } else { "missing blob parent" }.to_string()
            })?;
            let leaf = job.dest.file_name().and_then(|l| l.to_str()).unwrap_or("blob");
            let temp = parent.join(format!(".{leaf}.wz~{pid}.{job_idx}.{}", next_seq()));
            struct TempGuard<'a> {
                path: &'a Path,
                armed: bool,
            }
            impl Drop for TempGuard<'_> {
                fn drop(&mut self) {
                    if self.armed {
                        let _ = std::fs::remove_file(self.path);
                    }
                }
            }
            let mut temp_guard = TempGuard { path: &temp, armed: true };
            let placed = (|| {
                duplicate_into(&job.src, &temp)?;
                chmod_path(&temp, if job.executable { RESTORED_EXEC_MODE } else { RESTORED_FILE_MODE })?;
                std::fs::rename(&temp, &job.dest)
            })();
            if let Err(e) = placed {
                drop(temp_guard);
                let kind = if job.is_splice { "splice" } else { "companion" };
                return Err(format!("{kind} blob restore failed: {} ({e})", job.dest.display()));
            }
            temp_guard.armed = false;
            Ok(())
        };

        // Step 1 & Step 2 blobs: Always atomically overwrite/clone companion and splice
        // binary blobs so stale files from earlier builds are never stamped as valid.
        let workers = if blob_jobs.len() >= COMPANION_BLOB_PARALLEL_FROM && !has_dup_dest {
            let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
            cpus.min(COMPANION_BLOB_MAX_THREADS).min(blob_jobs.len())
        } else {
            1
        };
        if workers <= 1 {
            for (idx, job) in blob_jobs.iter().enumerate() {
                restore_one_blob(idx, job)?;
                written_files.push(job.dest.clone());
                restored += 1;
            }
        } else {
            // Track committed destinations per job outside the worker thread stack so even
            // if a worker panics mid-batch, every previously renamed file is rolled back.
            let written_flags: Vec<AtomicBool> = (0..blob_jobs.len()).map(|_| AtomicBool::new(false)).collect();
            let cursor = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let mut panicked = false;
            let errs = std::thread::scope(|scope| {
                let blob_jobs = &blob_jobs;
                let written_flags = &written_flags;
                let restore_one_blob = &restore_one_blob;
                let cursor = &cursor;
                let failed = &failed;
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(move || -> Option<(usize, String)> {
                            while !failed.load(Ordering::Relaxed) {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                if idx >= blob_jobs.len() {
                                    break;
                                }
                                match restore_one_blob(idx, &blob_jobs[idx]) {
                                    Ok(()) => written_flags[idx].store(true, Ordering::Relaxed),
                                    Err(msg) => {
                                        failed.store(true, Ordering::Relaxed);
                                        return Some((idx, msg));
                                    }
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
                            failed.store(true, Ordering::Relaxed);
                            panicked = true;
                        }
                    }
                }
                out
            });
            for (idx, flag) in written_flags.iter().enumerate() {
                if flag.load(Ordering::Relaxed) {
                    written_files.push(blob_jobs[idx].dest.clone());
                    restored += 1;
                }
            }
            if let Some((_, msg)) = errs.into_iter().flatten().min_by_key(|(idx, _)| *idx) {
                return Err(msg);
            }
            if panicked || failed.load(Ordering::Relaxed) {
                return Err("companion blob restore worker panicked".to_string());
            }
        }

        // Finish Step 2 metadata files after all companion and splice blobs are on disk.
        for meta in &splice_meta {
            let splice_dir = ensure_safe_dir_cached(&plan.shelf, &meta.splice_dir_rel, &mut verified_dirs)?;
            if let (Some(snap), true) = (&meta.snap_path, meta.has_prepared)
                && let Some(stamp) = prepared_src_stamp(snap)
            {
                let src_stamp_dest = splice_dir.join("image.prepared.src");
                write_atomic_bytes_existing(&src_stamp_dest, stamp.as_bytes()).map_err(|e| e.to_string())?;
                written_files.push(src_stamp_dest);
                restored += 1;
            }
            let refreshed_links = refresh_image_links_json(&meta.links_templated, plan, meta.snap_path.as_deref());
            let links_dest = splice_dir.join("image.links");
            write_atomic_bytes_existing(&links_dest, refreshed_links.as_bytes()).map_err(|e| e.to_string())?;
            written_files.push(links_dest);
            restored += 1;
        }

        // Step 3: Restore templated text/JSON files with verified stamps & trailers.
        // Restore `delta-abi` sidecars (`*.whizzler-abi`, `.wz-delta-abi.json`) FIRST so
        // `refresh_recipe_json` computes `abi_stamp` against the restored files on disk.
        let delta_dir = plan.shelf.join(DELTA_DIR);
        let delta_abi_texts: Vec<&CompanionText> = bundle.texts.iter().filter(|t| t.kind == "delta-abi").collect();
        let rendered_abis: Vec<(&CompanionText, Option<String>)> = if delta_abi_texts.len() < 2 {
            delta_abi_texts
                .iter()
                .map(|t| (*t, refresh_delta_abi_json(&t.body, plan)))
                .collect()
        } else {
            let workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .min(TREE_RESTORE_MAX_THREADS)
                .min(delta_abi_texts.len());
            let next = AtomicUsize::new(0);
            let mut results: Vec<Option<String>> = vec![None; delta_abi_texts.len()];
            let slots: Vec<std::sync::Mutex<Option<String>>> = (0..delta_abi_texts.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= delta_abi_texts.len() {
                            break;
                        }
                        let rendered = refresh_delta_abi_json(&delta_abi_texts[idx].body, plan);
                        *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = rendered;
                    });
                }
            });
            for (slot, dst) in slots.into_iter().zip(results.iter_mut()) {
                *dst = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            }
            delta_abi_texts.into_iter().zip(results).collect()
        };
        for (text, rendered) in rendered_abis {
            let dest = ensure_safe_parent_dirs(&plan.shelf, &text.rel)?;
            let Some(rendered) = rendered else {
                continue;
            };
            write_atomic_bytes(&dest, rendered.as_bytes()).map_err(|e| e.to_string())?;
            written_files.push(dest);
            restored += 1;
        }

        // Pre-parse recipe & hot-state JSON once and prefetch all unique source file
        // stats + SHA-256 digests in parallel so every source file is hashed at most once
        // across all recipes and `hot-state.json`.
        let other_texts: Vec<&CompanionText> = bundle.texts.iter().filter(|t| t.kind != "delta-abi").collect();
        let mut parsed_docs: Vec<Option<Value>> = Vec::with_capacity(other_texts.len());
        let mut need_hash: HashMap<PathBuf, Vec<u64>> = HashMap::new();
        let mut need_stat: HashSet<PathBuf> = HashSet::new();
        for text in &other_texts {
            match text.kind.as_str() {
                "recipe" => {
                    let parsed = expand_json_value(&text.body, plan);
                    if let Some(doc) = &parsed {
                        collect_recipe_source_reqs(doc, &mut need_hash, &mut need_stat);
                    }
                    parsed_docs.push(parsed);
                }
                "hot-state" => {
                    let parsed = expand_json_value(&text.body, plan);
                    if let Some(doc) = &parsed {
                        collect_hot_state_source_reqs(doc, &mut need_hash, &mut need_stat);
                    }
                    parsed_docs.push(parsed);
                }
                _ => parsed_docs.push(None),
            }
        }
        let mut source_cache = SourceCheckCache::default();
        if !need_hash.is_empty() || !need_stat.is_empty() {
            let verify = self.verify_reads();
            let now = SystemTime::now();
            let mut prev_cache = if !verify && !need_hash.is_empty() {
                Some(self.load_companion_stat_cache(cast_key))
            } else {
                None
            };
            let new_seeds = source_cache.prefetch_cached(&need_hash, &need_stat, prev_cache.as_ref(), now);
            if let Some(ref mut cache) = prev_cache {
                let mut dirty = false;
                for (path, stamp, digest) in new_seeds {
                    let entry = (stamp, digest);
                    if cache.entries.get(&path) != Some(&entry) {
                        cache.entries.insert(path, entry);
                        dirty = true;
                    }
                }
                if dirty {
                    self.save_companion_stat_cache(cast_key, cache);
                }
            }
        }

        for (text, parsed) in other_texts.into_iter().zip(parsed_docs) {
            let dest = ensure_safe_parent_dirs(&plan.shelf, &text.rel)?;
            let rendered = match text.kind.as_str() {
                "inputs" => reseal_whizzler_inputs(&expand_text(&text.body, plan)),
                "fast-bin" => refresh_fast_bin_json(&text.body, plan, &tag_map),
                "recipe" => match parsed {
                    Some(doc) => refresh_recipe_doc(doc, plan, &delta_dir, &mut source_cache),
                    None => expand_text(&text.body, plan),
                },
                "hot-state" => match parsed {
                    Some(doc) => {
                        if text.rel == format!("{DELTA_DIR}/hot-state.json") {
                            hot_shape = doc.get("shape").and_then(Value::as_str).map(str::to_string);
                        }
                        refresh_hot_state_doc(doc, plan, &mut source_cache)
                    }
                    None => expand_text(&text.body, plan),
                },
                "json" => expand_json_value(&text.body, plan)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| expand_text(&text.body, plan)),
                _ => expand_text(&text.body, plan),
            };
            write_atomic_bytes(&dest, rendered.as_bytes()).map_err(|e| e.to_string())?;
            if text.kind == "hot-state" && text.rel == format!("{DELTA_DIR}/hot-state.json") {
                hot_state_restored = true;
            }
            written_files.push(dest);
            restored += 1;
        }

        Ok((restored, hot_state_restored, hot_shape))
    }
}

fn refresh_image_links_json(templated: &str, plan: &CastPlan, snap_path: Option<&Path>) -> String {
    let Some(mut doc) = expand_json_value(templated, plan) else {
        return expand_text(templated, plan);
    };
    if let Some(snap) = snap_path {
        doc["snap_stamp"] = Value::String(inode_stamp(snap));
    }
    if let Some(rlibs) = doc.get_mut("rlibs").and_then(Value::as_array_mut) {
        for rlib in rlibs {
            if let Some(path_str) = rlib.get("path").and_then(Value::as_str).map(str::to_string)
                && let Some(stamp) = inode_stamp_if_file(Path::new(&path_str))
            {
                rlib["stamp"] = Value::String(stamp);
            }
        }
    }
    doc.to_string()
}

fn rewrite_splice_tags(s: &str, tag_map: &HashMap<String, String>) -> String {
    let mut out = s.to_string();
    for (old_tag, new_tag) in tag_map {
        for sep in ['/', '\\'] {
            let from = format!("{SPLICE_DIR}{sep}{old_tag}{sep}");
            let to = format!("{SPLICE_DIR}{sep}{new_tag}{sep}");
            if out.contains(&from) {
                out = out.replace(&from, &to);
            }
        }
    }
    out
}

fn refresh_fast_bin_json(templated: &str, plan: &CastPlan, tag_map: &HashMap<String, String>) -> String {
    let Some(mut doc) = expand_json_value(templated, plan) else {
        return rewrite_splice_tags(&expand_text(templated, plan), tag_map);
    };
    rewrite_json_strings(&mut doc, &|s| rewrite_splice_tags(s, tag_map));
    if let Some(out_str) = doc.get("output").and_then(Value::as_str).map(str::to_string)
        && let Some(stamp) = inode_stamp_if_file(Path::new(&out_str))
    {
        doc["wz_stamp"] = Value::String(stamp);
    }
    doc.to_string()
}

fn refresh_recipe_doc(mut doc: Value, plan: &CastPlan, delta_dir: &Path, cache: &mut SourceCheckCache) -> String {
    if let Some(rlib_str) = doc.get("rlib").and_then(Value::as_str).map(str::to_string) {
        let rlib = Path::new(&rlib_str);
        if let Some(stamp) = inode_stamp_if_file(rlib) {
            doc["rlib_stamp"] = Value::String(stamp);
        }
        if let Some(leaf) = rlib.file_name().and_then(|l| l.to_str()) {
            let abi = delta_dir.join(format!("{leaf}.whizzler-abi"));
            if let Some(stamp) = inode_stamp_if_file(&abi) {
                doc["abi_stamp"] = Value::String(stamp);
            }
        }
    }
    if let Some(base_stamps) = doc.get_mut("base_stamps").and_then(Value::as_object_mut) {
        let keys: Vec<String> = base_stamps.keys().cloned().collect();
        for key in keys {
            let Some(entry) = base_stamps.get_mut(&key).and_then(Value::as_object_mut) else { continue };
            let Some(recorded_len) = entry.get("len").and_then(Value::as_u64) else { continue };
            let recorded_hash = entry.get("content_hash").and_then(Value::as_str).map(str::to_string);
            let path = Path::new(&key);
            if let Some((len, mod_ns, dev, ino, ctime_ns)) =
                cache.stat_and_can_refresh(path, recorded_len, recorded_hash.as_deref(), &plan.checkout_top)
            {
                entry.insert("len".to_string(), json!(len));
                entry.insert("mod_ns".to_string(), json!(mod_ns.to_string()));
                entry.insert("dev".to_string(), json!(dev));
                entry.insert("ino".to_string(), json!(ino));
                entry.insert("ctime_ns".to_string(), json!(ctime_ns.to_string()));
            }
        }
    }
    doc.to_string()
}

fn refresh_stamp_rows(rows: &mut [Value], checkout_top: &Path, cache: &mut SourceCheckCache) {
    for row in rows {
        let Some(arr) = row.as_array_mut() else { continue };
        let Some(path_str) = arr.first().and_then(Value::as_str).map(str::to_string) else { continue };
        let Some(recorded_len) = arr.get(1).and_then(Value::as_u64) else { continue };
        let recorded_hash = arr.get(6).and_then(Value::as_str).map(str::to_string);
        let path = Path::new(&path_str);
        if let Some((len, mod_ns, dev, ino, ctime_ns)) =
            cache.stat_and_can_refresh(path, recorded_len, recorded_hash.as_deref(), checkout_top)
        {
            let existing_hash = arr.get(6).cloned().unwrap_or(Value::Null);
            *arr = vec![
                Value::String(path_str),
                json!(len),
                Value::String(mod_ns.to_string()),
                json!(dev),
                json!(ino),
                Value::String(ctime_ns.to_string()),
                existing_hash,
            ];
        }
    }
}

fn refresh_hot_state_doc(mut doc: Value, plan: &CastPlan, cache: &mut SourceCheckCache) -> String {
    if let Some(sources) = doc.get_mut("sources").and_then(Value::as_array_mut) {
        refresh_stamp_rows(sources, &plan.checkout_top, cache);
    }
    if let Some(pinned) = doc.get_mut("pinned").and_then(Value::as_array_mut) {
        refresh_stamp_rows(pinned, &plan.checkout_top, cache);
    }
    doc.to_string()
}

#[cfg(test)]
fn refresh_hot_state_json(templated: &str, plan: &CastPlan) -> String {
    let Some(doc) = expand_json_value(templated, plan) else {
        return expand_text(templated, plan);
    };
    let mut cache = SourceCheckCache::default();
    refresh_hot_state_doc(doc, plan, &mut cache)
}

fn compute_delta_crate_abi_hash(
    schema_version: u32,
    crate_name: &str,
    target_triple: &str,
    items: &BTreeMap<String, String>,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"wz-delta-abi-v1\0");
    hasher.update(&schema_version.to_le_bytes());
    hasher.update(&(crate_name.len() as u64).to_le_bytes());
    hasher.update(crate_name.as_bytes());
    hasher.update(&(target_triple.len() as u64).to_le_bytes());
    hasher.update(target_triple.as_bytes());
    hasher.update(&(items.len() as u64).to_le_bytes());
    for (k, v) in items {
        hasher.update(&(k.len() as u64).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update(&(v.len() as u64).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn compute_delta_source_files_hash(
    source_files: &BTreeMap<String, String>,
    inline_callee_files: &BTreeSet<String>,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"wz-delta-sources-v3\0");
    hasher.update(&(source_files.len() as u64).to_le_bytes());
    for (k, v) in source_files {
        hasher.update(&(k.len() as u64).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update(&(v.len() as u64).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    hasher.update(&(inline_callee_files.len() as u64).to_le_bytes());
    for p in inline_callee_files {
        hasher.update(&(p.len() as u64).to_le_bytes());
        hasher.update(p.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Verifies that a `.wz-delta-abi.json` on disk has `schema_version == DELTA_ABI_SCHEMA_VERSION`,
/// required structural fields (`inline_dependents`, non-empty `artifacts`), and valid
/// `crate_abi_hash` + `source_files_hash` digests before capturing it into a companion bundle.
fn verify_delta_abi_json(raw: &str) -> bool {
    let Ok(doc) = serde_json::from_str::<Value>(raw) else { return false };
    let Some(obj) = doc.as_object() else { return false };
    let Some(schema_version) = obj.get("schema_version").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()) else {
        return false;
    };
    if schema_version != DELTA_ABI_SCHEMA_VERSION {
        return false;
    }
    let Some(crate_name) = obj.get("crate_name").and_then(Value::as_str) else { return false };
    let Some(target_triple) = obj.get("target_triple").and_then(Value::as_str) else { return false };
    let Some(recorded_abi_hash) = obj.get("crate_abi_hash").and_then(Value::as_str) else { return false };
    let Some(recorded_src_hash) = obj.get("source_files_hash").and_then(Value::as_str) else { return false };
    if obj.get("inline_dependents").and_then(Value::as_object).is_none() {
        return false;
    }
    let Some(artifacts) = obj.get("artifacts").and_then(Value::as_array) else { return false };
    if artifacts.is_empty() {
        return false;
    }
    let Some(items_obj) = obj.get("items").and_then(Value::as_object) else { return false };
    let mut items = BTreeMap::new();
    for (k, v) in items_obj {
        let Some(s) = v.as_str() else { return false };
        items.insert(k.clone(), s.to_string());
    }
    let Some(src_obj) = obj.get("source_files").and_then(Value::as_object) else { return false };
    let mut source_files = BTreeMap::new();
    for (k, v) in src_obj {
        let Some(s) = v.as_str() else { return false };
        source_files.insert(k.clone(), s.to_string());
    }
    let Some(callees_arr) = obj.get("inline_callee_files").and_then(Value::as_array) else { return false };
    let mut inline_callee_files = BTreeSet::new();
    for entry in callees_arr {
        let Some(s) = entry.as_str() else { return false };
        inline_callee_files.insert(s.to_string());
    }
    recorded_abi_hash == compute_delta_crate_abi_hash(schema_version, crate_name, target_triple, &items)
        && recorded_src_hash == compute_delta_source_files_hash(&source_files, &inline_callee_files)
}

/// Expands templated paths inside `.wz-delta-abi.json` using canonicalized destination
/// worktree/target paths, sorts `source_files`, `inline_callee_files`, `items`, and
/// `artifacts`, and recomputes `source_files_hash` and `crate_abi_hash` (keeping recorded
/// artifact `size` and `blake3` untouched so `verify_artifacts_for_base` still verifies
/// restored binaries cryptographically). Returns `None` (fail-closed) if `schema_version`
/// does not match `DELTA_ABI_SCHEMA_VERSION`, key collisions occur, or required fields
/// (`inline_dependents`, non-empty `artifacts`, UTF-8 paths) are missing or malformed.
fn refresh_delta_abi_json(templated: &str, plan: &CastPlan) -> Option<String> {
    let mut doc = expand_json_value_canonical_checked(templated, plan)?;
    let obj = doc.as_object_mut()?;
    let schema_version = u32::try_from(obj.get("schema_version")?.as_u64()?).ok()?;
    if schema_version != DELTA_ABI_SCHEMA_VERSION {
        return None;
    }
    let crate_name = obj.get("crate_name")?.as_str()?.to_string();
    let target_triple = obj.get("target_triple")?.as_str()?.to_string();
    obj.get("inline_dependents")?.as_object()?;

    let mut items = BTreeMap::new();
    for (k, v) in obj.get("items")?.as_object()? {
        items.insert(k.clone(), v.as_str()?.to_string());
    }
    let mut source_files = BTreeMap::new();
    for (k, v) in obj.get("source_files")?.as_object()? {
        source_files.insert(k.clone(), v.as_str()?.to_string());
    }
    let mut inline_callee_files = BTreeSet::new();
    for entry in obj.get("inline_callee_files")?.as_array()? {
        inline_callee_files.insert(entry.as_str()?.to_string());
    }

    let artifacts_arr = obj.get_mut("artifacts")?.as_array_mut()?;
    if artifacts_arr.is_empty() {
        return None;
    }
    let mut parsed: Vec<(PathBuf, u64, String)> = Vec::with_capacity(artifacts_arr.len());
    for a in artifacts_arr.iter() {
        let p = PathBuf::from(a.get("path")?.as_str()?);
        let canon = canonical_or_same(&p);
        let size = a.get("size")?.as_u64()?;
        let blake3 = a.get("blake3")?.as_str()?.to_string();
        parsed.push((canon, size, blake3));
    }
    parsed.sort_by(|a, b| a.0.cmp(&b.0));
    let mut deduped: Vec<(PathBuf, u64, String)> = Vec::with_capacity(parsed.len());
    for entry in parsed {
        if let Some(last) = deduped.last()
            && last.0 == entry.0
        {
            if last.1 != entry.1 || last.2 != entry.2 {
                return None;
            }
            continue;
        }
        deduped.push(entry);
    }
    let mut rebuilt_artifacts = Vec::with_capacity(deduped.len());
    for (p, size, blake3) in deduped {
        let path_str = p.to_str()?;
        rebuilt_artifacts.push(json!({
            "path": path_str,
            "size": size,
            "blake3": blake3,
        }));
    }
    *artifacts_arr = rebuilt_artifacts;

    let crate_abi_hash = compute_delta_crate_abi_hash(schema_version, &crate_name, &target_triple, &items);
    let source_files_hash = compute_delta_source_files_hash(&source_files, &inline_callee_files);

    let mut items_map = serde_json::Map::with_capacity(items.len());
    for (k, v) in items {
        items_map.insert(k, Value::String(v));
    }
    let mut src_map = serde_json::Map::with_capacity(source_files.len());
    for (k, v) in source_files {
        src_map.insert(k, Value::String(v));
    }
    obj.insert("items".to_string(), Value::Object(items_map));
    obj.insert("source_files".to_string(), Value::Object(src_map));
    obj.insert(
        "inline_callee_files".to_string(),
        Value::Array(inline_callee_files.into_iter().map(Value::String).collect()),
    );
    obj.insert("crate_abi_hash".to_string(), Value::String(crate_abi_hash));
    obj.insert("source_files_hash".to_string(), Value::String(source_files_hash));
    Some(doc.to_string())
}

/// Returns `Some(Some(leaves))` when every entry in `<shelf>/build/<pkg>/<hash>/out/` is a
/// regular file (excluding `.d` and `*.trim-paths.json`) covered by `covered_rels` and all
/// regular-file leaves are safe, `Some(None)` when covered with an unsafe leaf, and `None`
/// when uncovered or unsafe (fails closed on subdirectories, symlinks, or unreadable entries).
fn build_unit_out_covered(
    out_dir: &Path,
    pkg_name: &str,
    hash_name: &str,
    covered_rels: &BTreeSet<String>,
) -> Option<Option<Vec<String>>> {
    if !std::fs::symlink_metadata(out_dir).is_ok_and(|m| m.is_dir()) {
        return Some(Some(Vec::new()));
    }
    let files = std::fs::read_dir(out_dir).ok()?;
    let mut leaves: Option<Vec<String>> = Some(Vec::new());
    for file in files.flatten() {
        let fpath = file.path();
        let meta = std::fs::symlink_metadata(&fpath).ok()?;
        if !meta.is_file() {
            return None;
        }
        let leaf = file.file_name().to_str()?.to_string();
        if !leaf.ends_with(".d")
            && !is_trim_paths_sidecar(&leaf)
            && !covered_rels.contains(&format!("{BUILD_DIR}/{pkg_name}/{hash_name}/{OUT_DIR}/{leaf}"))
        {
            return None;
        }
        if let Some(ref mut list) = leaves {
            if leaf_is_safe(&leaf) {
                list.push(leaf);
            } else {
                leaves = None;
            }
        }
    }
    Some(leaves)
}

/// Atomically replaces `dst` with `temp` via rename-aside + rollback so `dst` is never
/// lost if the final rename fails.
pub(super) fn swap_dir_into_place(temp: &Path, dst: &Path) -> std::io::Result<()> {
    if std::fs::symlink_metadata(dst).is_err() {
        return std::fs::rename(temp, dst);
    }
    let parent = dst.parent().ok_or_else(|| std::io::Error::other("missing parent"))?;
    let leaf = dst.file_name().and_then(|l| l.to_str()).unwrap_or("dir");
    let old_tmp = parent.join(format!(".wz~{leaf}.old.{}.{}", std::process::id(), next_seq()));
    std::fs::rename(dst, &old_tmp)?;
    match std::fs::rename(temp, dst) {
        Ok(()) => {
            let _ = erase_path(&old_tmp);
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::rename(&old_tmp, dst);
            Err(e)
        }
    }
}

/// Returns `true` when every regular build output in `<shelf>/deps` (excluding `.d`
/// dep-info and `.trim-paths.json`) and `<shelf>/build/<pkg>/<hash>/out/` is covered by
/// `covered_rels` so restoring `.fingerprint/` cannot leave Cargo expecting missing files.
fn shelf_outputs_covered(shelf: &Path, covered_rels: &BTreeSet<String>) -> bool {
    let deps_dir = shelf.join(DEPS_DIR);
    if std::fs::symlink_metadata(&deps_dir).is_ok_and(|m| m.is_dir())
        && let Ok(entries) = std::fs::read_dir(&deps_dir)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
            if !meta.is_file() {
                continue;
            }
            let Some(leaf) = entry.file_name().to_str().map(str::to_string) else {
                return false;
            };
            if leaf.ends_with(".d") || is_trim_paths_sidecar(&leaf) {
                continue;
            }
            if !covered_rels.contains(&format!("{DEPS_DIR}/{leaf}")) {
                return false;
            }
        }
    }
    let build_dir = shelf.join(BUILD_DIR);
    if std::fs::symlink_metadata(&build_dir).is_ok_and(|m| m.is_dir())
        && let Ok(pkgs) = std::fs::read_dir(&build_dir)
    {
        for pkg in pkgs.flatten() {
            let pkg_path = pkg.path();
            let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
            if !std::fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            let Ok(hashes) = std::fs::read_dir(&pkg_path) else { continue };
            for hash in hashes.flatten() {
                let hash_path = hash.path();
                let Some(hash_name) = hash.file_name().to_str().map(str::to_string) else { continue };
                let out_dir = hash_path.join(OUT_DIR);
                if !std::fs::symlink_metadata(&out_dir).is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let Ok(files) = std::fs::read_dir(&out_dir) else { continue };
                for file in files.flatten() {
                    let fpath = file.path();
                    let Ok(meta) = std::fs::symlink_metadata(&fpath) else { continue };
                    if !meta.is_file() {
                        continue;
                    }
                    let Some(leaf) = file.file_name().to_str().map(str::to_string) else {
                        return false;
                    };
                    if leaf.ends_with(".d") || is_trim_paths_sidecar(&leaf) {
                        continue;
                    }
                    if !covered_rels.contains(&format!("{BUILD_DIR}/{pkg_name}/{hash_name}/{OUT_DIR}/{leaf}")) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn apply_restored_mtimes(
    script_out_files: &[PathBuf],
    script_time: SystemTime,
    mtime_targets: &[PathBuf],
    unchecked_mtime_targets: &[PathBuf],
    stamp_now: SystemTime,
) {
    let n_script = script_out_files.len();
    let n_mtime = mtime_targets.len();
    let total = n_script + n_mtime + unchecked_mtime_targets.len();
    if total == 0 {
        return;
    }
    #[cfg(unix)]
    let (script_ts, stamp_ts) = (
        crate::fsguard::mtime_timespec(script_time),
        crate::fsguard::mtime_timespec(stamp_now),
    );
    let apply_range = |start: usize, end: usize| {
        #[cfg(unix)]
        let mut c_buf = Vec::with_capacity(256);
        for idx in start..end {
            if idx < n_script {
                #[cfg(unix)]
                let _ = crate::fsguard::set_mtime_unfollowed_timespec_buf(
                    &script_out_files[idx],
                    &script_ts,
                    &mut c_buf,
                );
                #[cfg(not(unix))]
                let _ = set_mtime_unfollowed(&script_out_files[idx], script_time);
            } else if idx < n_script + n_mtime {
                #[cfg(unix)]
                let _ = crate::fsguard::set_mtime_unfollowed_timespec_buf(
                    &mtime_targets[idx - n_script],
                    &stamp_ts,
                    &mut c_buf,
                );
                #[cfg(not(unix))]
                let _ = set_mtime_unfollowed(&mtime_targets[idx - n_script], stamp_now);
            } else {
                let path = &unchecked_mtime_targets[idx - n_script - n_mtime];
                if std::fs::symlink_metadata(path).is_ok_and(|m| m.is_file()) {
                    #[cfg(unix)]
                    let _ = crate::fsguard::set_mtime_unfollowed_timespec_buf(path, &stamp_ts, &mut c_buf);
                    #[cfg(not(unix))]
                    let _ = set_mtime_unfollowed(path, stamp_now);
                }
            }
        }
    };
    if total < MTIME_PARALLEL_FROM {
        apply_range(0, total);
        return;
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(MTIME_MAX_THREADS)
        .min(total.div_ceil(MTIME_MIN_PER_THREAD))
        .max(1);
    if workers <= 1 {
        apply_range(0, total);
        return;
    }
    let chunk = total.div_ceil(workers);
    let apply_ref = &apply_range;
    std::thread::scope(|s| {
        for w in 0..workers {
            let start = w * chunk;
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            s.spawn(move || apply_ref(start, end));
        }
    });
}

fn push_regular_files_known_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_file()) {
            out.push(entry.path());
        }
    }
}

fn push_regular_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return;
    }
    push_regular_files_known_dir(dir, out);
}

fn file_contains_needles(path: &Path, needles: &[Vec<u8>]) -> bool {
    if needles.is_empty() {
        return false;
    }
    let Ok(mut file) = open_unfollowed(path) else {
        return true;
    };
    let mut buf = vec![0u8; 32 * 1024];
    let mut scan = NeedleScan::new(needles);
    loop {
        let Ok(n) = file.read(&mut buf) else {
            return true;
        };
        if n == 0 {
            break;
        }
        scan.feed(&buf[..n]);
        if scan.found {
            return true;
        }
    }
    false
}

fn bytes_contain_needles(bytes: &[u8], needles: &[Vec<u8>]) -> bool {
    if needles.is_empty() {
        return false;
    }
    let mut scan = NeedleScan::new(needles);
    scan.feed(bytes);
    scan.found
}

/// Scans regular files under `dir` (without following symlinks) for any byte sequence in
/// `needles`; returns `true` if any needle matches or a file/dir cannot be read safely.
fn tree_contains_needles(dir: &Path, needles: &[Vec<u8>]) -> bool {
    if needles.is_empty() {
        return false;
    }
    let mut buf = vec![0u8; 32 * 1024];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else {
            return true;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                return true;
            };
            if meta.file_type().is_symlink() {
                return true;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let Ok(mut file) = open_unfollowed(&path) else {
                    return true;
                };
                let mut scan = NeedleScan::new(needles);
                loop {
                    let Ok(n) = file.read(&mut buf) else {
                        return true;
                    };
                    if n == 0 {
                        break;
                    }
                    scan.feed(&buf[..n]);
                    if scan.found {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Returns `Some((logical_bytes, root_regular_leaves))` when `dir` is a plain directory
/// tree (no symlinks) whose total regular-file byte length does not exceed `cap`.
fn dir_logical_size_and_leaves_capped(dir: &Path, cap: u64) -> Option<(u64, Option<Vec<String>>)> {
    let mut total = 0u64;
    let mut leaves: Option<Vec<String>> = Some(Vec::new());
    let mut stack = vec![(dir.to_path_buf(), true)];
    while let Some((cur, is_root)) = stack.pop() {
        let entries = std::fs::read_dir(&cur).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path).ok()?;
            if meta.file_type().is_symlink() {
                return None;
            }
            if meta.is_dir() {
                stack.push((path, false));
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
                if total > cap {
                    return None;
                }
                if is_root
                    && let Some(ref mut list) = leaves
                {
                    if let Some(n) = entry.file_name().to_str()
                        && leaf_is_safe(n)
                    {
                        list.push(n.to_string());
                    } else {
                        leaves = None;
                    }
                }
            }
        }
    }
    Some((total, leaves))
}

/// Returns `Some(logical_bytes)` when `dir` is a plain directory tree (no symlinks) whose
/// total regular-file byte length does not exceed `cap`; `None` otherwise.
fn dir_logical_size_capped(dir: &Path, cap: u64) -> Option<u64> {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = std::fs::read_dir(&cur).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path).ok()?;
            if meta.file_type().is_symlink() {
                return None;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
                if total > cap {
                    return None;
                }
            }
        }
    }
    Some(total)
}

/// Returns `true` for Cargo's `trim-paths` JSON sidecars (`*.trim-paths.json`) which
/// embed `workspace_root` and are handled as templated companions rather than raw binary
/// cast artifacts.
pub(crate) fn is_trim_paths_sidecar(leaf: &str) -> bool {
    leaf.ends_with(".trim-paths.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::fixture::{git, scene, FakeFacts};
    use crate::cast::{CastRecording, CastRequest, CastTry};

    #[test]
    fn cast_companion_records_and_restores_hotedit_splice_and_trim_paths_portably() {
        let s = scene("cast-companion-e2e");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();

        let listing = s.fake_build(shelf, b"\x7fELF app body");
        let deps_exe = shelf.join("deps/app-1111");
        let deps_rlib = shelf.join("deps/libgear-2222.rlib");
        let old_tag = hex_of(deps_exe.as_os_str().as_encoded_bytes())[..16].to_string();
        let splice_dir = shelf.join(SPLICE_DIR).join(&old_tag);
        let main_rs = s.repo.join("src/main.rs");
        let main_hash = sha256_file_hex(&main_rs).unwrap();
        let main_len = std::fs::metadata(&main_rs).unwrap().len();
        let cargo_toml = s.repo.join("Cargo.toml");
        let toml_hash = sha256_file_hex(&cargo_toml).unwrap();
        let toml_len = std::fs::metadata(&cargo_toml).unwrap().len();

        let inputs_body = format!("whizzler-inputs-v2\nm\t{}\n", main_rs.display());
        let inputs_sealed = format!("{inputs_body}end\t1\t0\t{:016x}\n", fnv1a64(inputs_body.as_bytes()));

        let hot_state = json!({
            "hot_state": 2,
            "shape": "shape-1",
            "cwd": s.repo.to_string_lossy(),
            "cargo_words": ["build"],
            "sources": [[main_rs.to_string_lossy(), main_len, "100", 1, 2, "200", main_hash]],
            "pinned": [[cargo_toml.to_string_lossy(), toml_len, "100", 1, 3, "200", toml_hash]],
            "gears": [],
            "open_packages": [],
            "env_seen": []
        })
        .to_string();

        let recipe = json!({
            "recipe": 1,
            "rlib": deps_rlib.to_string_lossy(),
            "depinfo": shelf.join("deps/gear-2222.d").to_string_lossy(),
            "cwd": s.repo.to_string_lossy(),
            "rustc": "/tc/rustc",
            "argv": [format!("--remap-path-prefix={}=/whizzler-workspace", s.repo.display())],
            "envs": [],
            "pkg_home": s.repo.to_string_lossy(),
            "tree_top": s.repo.to_string_lossy(),
            "setup_print": "setup",
            "base_stamps": {
                main_rs.to_string_lossy().into_owned(): {
                    "len": main_len, "mod_ns": "100", "dev": 1, "ino": 2, "ctime_ns": "200", "content_hash": main_hash
                }
            },
            "crate": "gear",
            "exe": false,
            "rlib_stamp": "stale-rlib-stamp",
            "abi_stamp": "stale-abi-stamp",
            "env_deps": []
        })
        .to_string();

        let fast_bin = json!({
            "output": deps_exe.to_string_lossy(),
            "rlibs": [deps_rlib.to_string_lossy()],
            "prev_bin": splice_dir.join("image.snap").to_string_lossy(),
            "prep_bin": splice_dir.join("image.prepared").to_string_lossy(),
            "wz_setup": "setup",
            "wz_stamp": "stale-bin-stamp",
            "wz_target": "app"
        })
        .to_string();

        let image_links = json!({
            "links": 1,
            "output": deps_exe.to_string_lossy(),
            "statics": "s",
            "objects": [],
            "rlibs": [{"path": deps_rlib.to_string_lossy(), "stamp": "stale-link-stamp"}],
            "cold_compile": false,
            "snap_stamp": "stale-snap-stamp"
        })
        .to_string();

        let trim_paths = json!({
            "version": 1,
            "workspace_root": s.repo.to_string_lossy(),
            "remaps": [{"from": ".", "to": s.repo.to_string_lossy()}]
        })
        .to_string();

        crate::testkit::sow_files(
            shelf,
            &[
                ("deps/app-1111", b"\x7fELF app body"),
                ("deps/libgear-2222.rlib", b"!<arch>\ngear"),
                ("app.trim-paths.json", trim_paths.as_bytes()),
                (".whizzler-delta/hot-state.json", hot_state.as_bytes()),
                (".whizzler-delta/recipes/libgear-2222.rlib.recipe.json", recipe.as_bytes()),
                (".whizzler-delta/fast-bins/app-1111.json", fast_bin.as_bytes()),
                (".whizzler-delta/libgear-2222.rlib.whizzler-inputs", inputs_sealed.as_bytes()),
                (".whizzler-delta/libgear-2222.rlib.whizzler-abi", b"ABI-BYTES"),
                (".whizzler-delta/libgear-2222.rlib.whizzler-base-rlib", b"!<arch>\ngear"),
                (&format!(".wz-splice/{old_tag}/image.snap"), b"\x7fELF snap"),
                (&format!(".wz-splice/{old_tag}/image.prepared"), b"\x7fELF prepared"),
                (&format!(".wz-splice/{old_tag}/image.prepared.symidx"), b"SYMIDX"),
                (&format!(".wz-splice/{old_tag}/image.links"), image_links.as_bytes()),
            ],
        );
        crate::fsguard::chmod_path(&deps_exe, 0o755).unwrap();

        match s.depot.record_cast(&plan, &listing) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 1),
            CastRecording::NotRecorded(why) => panic!("not recorded: {why}"),
        }
        assert!(s.depot.load_cast(&plan.portable).is_some(), "must stay portable");
        assert!(s.depot.load_cast(&plan.bound).is_none(), "must not fall back to bound");

        let wt2 = s.scratch.join("worktree-two");
        git(&s.repo, &["worktree", "add", "-q", "--detach", wt2.to_str().unwrap()]);
        let wt2_real = std::fs::canonicalize(&wt2).unwrap();
        let facts2 = FakeFacts { top: wt2_real.clone(), moves: false };
        let req2 = CastRequest {
            cwd: &wt2_real,
            facts: &facts2,
            ..s.request(&s.env)
        };
        let plan2 = s.depot.plan_cast(&req2).expect("worktree 2 plans");
        assert!(plan2.holds_record(), "worktree 2 hits portable cast");

        // Pre-populate a stale deps/libgear-2222.rlib in worktree 2 to prove restore overwrites it!
        let stale_rlib = plan2.shelf().join("deps/libgear-2222.rlib");
        std::fs::create_dir_all(stale_rlib.parent().unwrap()).unwrap();
        std::fs::write(&stale_rlib, b"STALE-OLD-RLIB").unwrap();

        match s.depot.try_cast(&plan2, Instant::now(), true) {
            CastTry::Restored { artifacts, hot_state_restored, hot_shape } => {
                assert_eq!(artifacts, 1);
                assert!(hot_state_restored);
                assert_eq!(hot_shape.as_deref(), Some("shape-1"));
            }
            CastTry::NotRestored => panic!("worktree 2 restore failed"),
        }

        let shelf2 = plan2.shelf();
        let deps_exe2 = shelf2.join("deps/app-1111");
        let deps_rlib2 = shelf2.join("deps/libgear-2222.rlib");
        assert_eq!(std::fs::read(&deps_exe2).unwrap(), b"\x7fELF app body");
        assert_eq!(std::fs::read(&deps_rlib2).unwrap(), b"!<arch>\ngear", "stale blob must be overwritten");

        let new_tag = hex_of(deps_exe2.as_os_str().as_encoded_bytes())[..16].to_string();
        assert_ne!(old_tag, new_tag);
        let splice2 = shelf2.join(SPLICE_DIR).join(&new_tag);
        assert_eq!(std::fs::read(splice2.join("image.snap")).unwrap(), b"\x7fELF snap");
        assert_eq!(std::fs::read(splice2.join("image.prepared")).unwrap(), b"\x7fELF prepared");
        assert_eq!(std::fs::read(splice2.join("image.prepared.symidx")).unwrap(), b"SYMIDX");
        assert_eq!(
            std::fs::read_to_string(splice2.join("image.prepared.src")).unwrap(),
            prepared_src_stamp(&splice2.join("image.snap")).unwrap()
        );
        let links2: Value = serde_json::from_str(&std::fs::read_to_string(splice2.join("image.links")).unwrap()).unwrap();
        assert_eq!(links2["output"].as_str(), Some(deps_exe2.to_str().unwrap()));
        assert_eq!(links2["snap_stamp"].as_str(), Some(inode_stamp(&splice2.join("image.snap")).as_str()));
        assert_eq!(links2["rlibs"][0]["path"].as_str(), Some(deps_rlib2.to_str().unwrap()));
        assert_eq!(links2["rlibs"][0]["stamp"].as_str(), Some(inode_stamp(&deps_rlib2).as_str()));

        let fb2: Value = serde_json::from_str(
            &std::fs::read_to_string(shelf2.join(".whizzler-delta/fast-bins/app-1111.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(fb2["prev_bin"].as_str(), Some(splice2.join("image.snap").to_str().unwrap()));
        assert_eq!(fb2["prep_bin"].as_str(), Some(splice2.join("image.prepared").to_str().unwrap()));
        assert_eq!(fb2["wz_stamp"].as_str(), Some(inode_stamp(&deps_exe2).as_str()));

        let rec2: Value = serde_json::from_str(
            &std::fs::read_to_string(shelf2.join(".whizzler-delta/recipes/libgear-2222.rlib.recipe.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rec2["rlib"].as_str(), Some(deps_rlib2.to_str().unwrap()));
        assert_eq!(
            rec2["argv"][0].as_str(),
            Some(format!("--remap-path-prefix={}=/whizzler-workspace", wt2_real.display()).as_str())
        );
        assert_eq!(rec2["rlib_stamp"].as_str(), Some(inode_stamp(&deps_rlib2).as_str()));
        assert_eq!(
            rec2["abi_stamp"].as_str(),
            Some(inode_stamp(&shelf2.join(".whizzler-delta/libgear-2222.rlib.whizzler-abi")).as_str())
        );
        let main2 = wt2_real.join("src/main.rs");
        let main2_stamp = &rec2["base_stamps"][main2.to_str().unwrap()];
        assert_eq!(main2_stamp["len"].as_u64(), Some(main_len));
        assert_eq!(main2_stamp["content_hash"].as_str(), Some(main_hash.as_str()));
        assert_ne!(main2_stamp["mod_ns"].as_str(), Some("100"), "verified stamp must refresh mod_ns");

        let hs2: Value = serde_json::from_str(
            &std::fs::read_to_string(shelf2.join(".whizzler-delta/hot-state.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(hs2["cwd"].as_str(), Some(wt2_real.to_str().unwrap()));
        assert_eq!(hs2["sources"][0][0].as_str(), Some(main2.to_str().unwrap()));
        assert_eq!(hs2["sources"][0][6].as_str(), Some(main_hash.as_str()));
        assert_ne!(hs2["sources"][0][2].as_str(), Some("100"));

        let inputs2 = std::fs::read_to_string(shelf2.join(".whizzler-delta/libgear-2222.rlib.whizzler-inputs")).unwrap();
        assert!(inputs2.contains(main2.to_str().unwrap()));
        let expected_body2 = format!("whizzler-inputs-v2\nm\t{}\n", main2.display());
        assert!(inputs2.ends_with(&format!("end\t1\t0\t{:016x}\n", fnv1a64(expected_body2.as_bytes()))));

        let tp2: Value = serde_json::from_str(&std::fs::read_to_string(shelf2.join("app.trim-paths.json")).unwrap()).unwrap();
        assert_eq!(tp2["workspace_root"].as_str(), Some(wt2_real.to_str().unwrap()));
    }

    #[test]
    fn templating_separates_tree_top_from_checkout_top_and_respects_boundaries() {
        let s = scene("cast-companion-subws");
        let checkout = s.scratch.join("app");
        let sub_ws = checkout.join("sub");
        let yard = sub_ws.join("target");
        let shelf = yard.join("debug");
        std::fs::create_dir_all(&shelf).unwrap();

        let scene_obj = CaptureScene {
            portable: crate::hexkey::hash_of_bytes(b"p"),
            bound: crate::hexkey::hash_of_bytes(b"b"),
            needles: vec![],
            checkout_top: checkout.clone(),
            tree_top: sub_ws.clone(),
            yard: yard.clone(),
            shelf: shelf.clone(),
            test_mode: false,
            head: "a".repeat(40),
        };
        let rules = template_rules(&scene_obj);

        // Path boundary check: `/tmp/.../app-2/file.rs` must NOT match `/tmp/.../app`!
        let sibling = format!("{}-2/src/lib.rs", checkout.display());
        let in_sub = format!("{}/src/lib.rs", sub_ws.display());
        let in_root = format!("{}/README.md", checkout.display());
        assert_eq!(template_text(&sibling, &rules), sibling, "prefix must not match sibling dir");
        assert_eq!(template_text(&in_sub, &rules), "@@wz:tree@@/src/lib.rs");
        assert_eq!(template_text(&in_root, &rules), "@@wz:checkout@@/README.md");

        // Expand into a second checkout with its own `sub` workspace.
        let wt2_checkout = s.scratch.join("other-checkout");
        let wt2_sub = wt2_checkout.join("sub");
        let wt2_yard = wt2_sub.join("target");
        let wt2_shelf = wt2_yard.join("debug");
        let mut plan2 = s.plan().unwrap();
        plan2.checkout_top = wt2_checkout.clone();
        plan2.tree_top = wt2_sub.clone();
        plan2.yard = wt2_yard;
        plan2.shelf = wt2_shelf;

        assert_eq!(expand_text("@@wz:tree@@/src/lib.rs", &plan2), format!("{}/src/lib.rs", wt2_sub.display()));
        assert_eq!(expand_text("@@wz:checkout@@/README.md", &plan2), format!("{}/README.md", wt2_checkout.display()));
    }

    #[test]
    fn source_stamp_refresh_refuses_mismatched_content_hash() {
        let s = scene("cast-companion-hash-guard");
        let plan = s.plan().unwrap();
        let main_rs = s.repo.join("src/main.rs");
        let main_len = std::fs::metadata(&main_rs).unwrap().len();
        let wrong_hash = "0".repeat(64);
        let hs = json!({
            "hot_state": 2,
            "sources": [[main_rs.to_string_lossy(), main_len, "100", 1, 2, "200", wrong_hash]],
            "pinned": []
        })
        .to_string();
        let refreshed: Value = serde_json::from_str(&refresh_hot_state_json(&hs, &plan)).unwrap();
        assert_eq!(
            refreshed["sources"][0][2].as_str(),
            Some("100"),
            "must NOT overwrite stamp when on-disk content hash disagrees with recorded hash"
        );
    }

    #[test]
    fn source_check_cache_hashes_shared_files_once_across_recipe_and_hot_state() {
        let s = scene("cast-companion-dedup-hash");
        let plan = s.plan().unwrap();
        let main_rs = s.repo.join("src/main.rs");
        let main_len = std::fs::metadata(&main_rs).unwrap().len();
        let main_hash = sha256_file_hex(&main_rs).unwrap();
        let cargo_toml = s.repo.join("Cargo.toml");
        let toml_len = std::fs::metadata(&cargo_toml).unwrap().len();
        let toml_hash = sha256_file_hex(&cargo_toml).unwrap();
        let wrong_hash = "f".repeat(64);

        let recipe_doc = json!({
            "recipe": 1,
            "base_stamps": {
                main_rs.to_string_lossy().into_owned(): {
                    "len": main_len, "mod_ns": "100", "dev": 1, "ino": 2, "ctime_ns": "200", "content_hash": main_hash
                },
                cargo_toml.to_string_lossy().into_owned(): {
                    "len": toml_len, "mod_ns": "100", "dev": 1, "ino": 3, "ctime_ns": "200", "content_hash": wrong_hash
                }
            }
        });
        let hs_doc = json!({
            "hot_state": 2,
            "sources": [[main_rs.to_string_lossy(), main_len, "100", 1, 2, "200", main_hash]],
            "pinned": [
                [main_rs.to_string_lossy(), main_len, "100", 1, 2, "200", main_hash],
                [cargo_toml.to_string_lossy(), toml_len, "100", 1, 3, "200", toml_hash]
            ]
        });

        // Prefetch across both docs: 2 unique files => exactly 2 SHA-256 reads even though
        // `main_rs` appears 3 times and `cargo_toml` appears 2 times (once with a bad hash).
        let mut need_hash = HashMap::new();
        let mut need_stat = HashSet::new();
        collect_recipe_source_reqs(&recipe_doc, &mut need_hash, &mut need_stat);
        collect_hot_state_source_reqs(&hs_doc, &mut need_hash, &mut need_stat);
        let mut cache = SourceCheckCache::default();
        cache.prefetch(&need_hash, &need_stat);
        assert_eq!(cache.hash_calls, 2, "each unique source file must be hashed at most once");

        let delta_dir = plan.shelf().join(DELTA_DIR);
        let rec_out: Value = serde_json::from_str(&refresh_recipe_doc(recipe_doc, &plan, &delta_dir, &mut cache)).unwrap();
        let hs_out: Value = serde_json::from_str(&refresh_hot_state_doc(hs_doc, &plan, &mut cache)).unwrap();
        assert_eq!(cache.hash_calls, 2, "refreshing docs must reuse prefetched hashes");

        // Matching hash refreshes everywhere; mismatched hash in recipe refuses refresh
        // while matching hash for the same file in hot-state still refreshes cleanly.
        let main_key = main_rs.to_string_lossy().into_owned();
        let toml_key = cargo_toml.to_string_lossy().into_owned();
        assert_ne!(rec_out["base_stamps"][&main_key]["mod_ns"].as_str(), Some("100"));
        assert_eq!(rec_out["base_stamps"][&toml_key]["mod_ns"].as_str(), Some("100"));
        assert_ne!(hs_out["sources"][0][2].as_str(), Some("100"));
        assert_ne!(hs_out["pinned"][0][2].as_str(), Some("100"));
        assert_ne!(hs_out["pinned"][1][2].as_str(), Some("100"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_companion_clones_restores_and_gcs_fingerprint_and_incremental_trees() {
        use std::time::{Duration, SystemTime};
        use crate::fsguard::set_mtime_unfollowed;
        use crate::upkeep::{AuditMode, Survey, TrimPlan};

        let s = scene("cast-companion-trees");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF app body");

        // Create `.fingerprint/<pkg>/invoked.timestamp` with an old mtime and a small `incremental/`.
        let old_time = SystemTime::now() - Duration::from_secs(3600);
        crate::testkit::sow_files(
            shelf,
            &[
                (".fingerprint/app-1234/invoked.timestamp", b""),
                (".fingerprint/app-1234/bin-app.json", b"{}"),
                ("incremental/app-1234/s-1/dep-graph.bin", b"graph-bytes"),
            ],
        );
        set_mtime_unfollowed(&shelf.join(".fingerprint/app-1234/invoked.timestamp"), old_time).unwrap();

        match s.depot.record_cast(&plan, &listing) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 1),
            CastRecording::NotRecorded(why) => panic!("not recorded: {why}"),
        }

        let tree_dir = s.depot.companion_tree_dir(&plan.portable);
        assert!(tree_dir.join("fingerprint/app-1234/bin-app.json").is_file());
        assert!(tree_dir.join("incremental/app-1234/s-1/dep-graph.bin").is_file());

        // Audit reports clean with `cast-companions/trees/` present.
        let Survey::Found(audit) = s.depot.audit(AuditMode::ReportOnly).unwrap() else {
            panic!("audit survey missing");
        };
        assert!(audit.problems.is_empty(), "audit problems: {:?}", audit.problems);

        // Restore into a second worktree and verify `.fingerprint/`, `incremental/`, and refreshed timestamp.
        let wt2 = s.scratch.join("worktree-trees");
        git(&s.repo, &["worktree", "add", "-q", "--detach", wt2.to_str().unwrap()]);
        let wt2_real = std::fs::canonicalize(&wt2).unwrap();
        let facts2 = FakeFacts { top: wt2_real.clone(), moves: false };
        let req2 = CastRequest { cwd: &wt2_real, facts: &facts2, ..s.request(&s.env) };
        let plan2 = s.depot.plan_cast(&req2).expect("worktree 2 plans");
        assert!(plan2.holds_record());

        // Pre-populate a stale hot-state.json in worktree 2; since this cast has no
        // hot-state.json in its companion bundle, restore must remove it and report false.
        let stale_hs = plan2.shelf().join(".whizzler-delta/hot-state.json");
        std::fs::create_dir_all(stale_hs.parent().unwrap()).unwrap();
        std::fs::write(&stale_hs, b"{\"hot_state\":2}").unwrap();

        match s.depot.try_cast(&plan2, Instant::now(), true) {
            CastTry::Restored { artifacts, hot_state_restored, hot_shape } => {
                assert_eq!(artifacts, 1);
                assert!(!hot_state_restored);
                assert_eq!(hot_shape, None);
            }
            CastTry::NotRestored => panic!("worktree 2 restore failed"),
        }
        assert!(!stale_hs.exists(), "stale hot-state.json must be removed when companion did not restore one");

        let shelf2 = plan2.shelf();
        assert_eq!(std::fs::read(shelf2.join(".fingerprint/app-1234/bin-app.json")).unwrap(), b"{}");
        assert_eq!(std::fs::read(shelf2.join("incremental/app-1234/s-1/dep-graph.bin")).unwrap(), b"graph-bytes");
        let restored_ts = std::fs::metadata(shelf2.join(".fingerprint/app-1234/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        assert!(restored_ts > old_time + Duration::from_secs(60), "invoked.timestamp must be refreshed to now");

        // Evict the cast record via `trim --all` (grace = 0) and verify orphaned tree is GC'd.
        let trim = s
            .depot
            .trim(&TrimPlan { unused_for: None, shrink_to: None, everything: true, grace: Duration::ZERO })
            .unwrap();
        assert!(matches!(trim, Survey::Found(_)));
        assert!(!tree_dir.exists(), "orphaned cast-companions/trees entry must be GC'd by trim");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_companion_clones_restores_and_gcs_cargo_build_unit_fingerprints() {
        use std::time::{Duration, SystemTime};
        use crate::fsguard::set_mtime_unfollowed;
        use crate::upkeep::{AuditMode, Survey, TrimPlan};

        let s = scene("cast-companion-build-fps");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF app body");

        let old_time = SystemTime::now() - Duration::from_secs(3600);
        let leaked_body = format!("contains {}", s.repo.display());
        let custom_out_dir = shelf.join("build/portable-cb/h5555/out");
        let custom_root_output = custom_out_dir.to_string_lossy().into_owned();
        let custom_output = format!("cargo:rustc-cfg=portable\ncargo:rerun-if-changed={}/Cargo.toml\n", s.repo.display());
        crate::testkit::sow_files(
            shelf,
            &[
                ("build/app/h1111/fingerprint/invoked.timestamp", b""),
                ("build/app/h1111/fingerprint/bin-app.json", b"{\"rustc\":1}"),
                ("build/leaked/h2222/fingerprint/dep-lib", leaked_body.as_bytes()),
                // Missing `root-output` -> fail-closed, skipped.
                ("build/custom/h3333/output", b"cargo:rustc-cfg=foo\n"),
                ("build/custom/h3333/fingerprint/run-build-script", b"{}"),
                // Subdir in `out/` on non-custom unit -> fail-closed, skipped.
                ("build/withsub/h4444/out/nested/gen.rs", b"pub fn x() {}"),
                ("build/withsub/h4444/fingerprint/lib-withsub.json", b"{}"),
                // Portable `custom-build` unit with `output`, `root-output`, clean `out/`, and `fingerprint/`.
                ("build/portable-cb/h5555/output", custom_output.as_bytes()),
                ("build/portable-cb/h5555/root-output", custom_root_output.as_bytes()),
                ("build/portable-cb/h5555/out/gen.rs", b"pub const X: u32 = 42;\n"),
                ("build/portable-cb/h5555/fingerprint/invoked.timestamp", b""),
                ("build/portable-cb/h5555/fingerprint/run-build-script", b"{}"),
                // Non-portable `custom-build` unit (`out/` embeds worktree path) -> rejected.
                ("build/leaked-cb/h6666/output", b"cargo:rustc-cfg=bad\n"),
                ("build/leaked-cb/h6666/root-output", shelf.join("build/leaked-cb/h6666/out").to_string_lossy().as_bytes()),
                ("build/leaked-cb/h6666/out/leaked.rs", leaked_body.as_bytes()),
                ("build/leaked-cb/h6666/fingerprint/run-build-script", b"{}"),
                // Cargo 1.102+ `run/` layout custom-build unit (`run/{stdout,root-output,stderr,invoked.timestamp}`).
                ("build/libc/h7777/run/stdout", custom_output.as_bytes()),
                ("build/libc/h7777/run/root-output", shelf.join("build/libc/h7777/out").to_string_lossy().as_bytes()),
                ("build/libc/h7777/run/stderr", b""),
                ("build/libc/h7777/run/invoked.timestamp", b""),
                ("build/libc/h7777/out/cfg.rs", b"pub const LIBC: u32 = 1;\n"),
                ("build/libc/h7777/fingerprint/invoked.timestamp", b""),
                ("build/libc/h7777/fingerprint/run-build-script-build-script-build", b"{}"),
                // Orphan `run-build-script-*` fingerprint without `run/` or `output` -> fail closed.
                ("build/orphan-cb/h8888/fingerprint/run-build-script-build-script-build", b"{}"),
                // Compiled `build_script_build` unit with `#!/bin/sh` launcher + `.wz-inner` + `.d` ->
                // launcher templated, `.wz-inner` cloned, `.d` skipped, all `out/*` stamped < `fingerprint/*`.
                (
                    "build/libc/hb999/out/build_script_build",
                    format!("#!/bin/sh\nexec \"{}/build/libc/hb999/out/build_script_build.wz-inner\" \"$@\"\n", shelf.display()).as_bytes(),
                ),
                ("build/libc/hb999/out/build_script_build.wz-inner", b"\x7fELF build-script"),
                ("build/libc/hb999/out/build_script_build.d", leaked_body.as_bytes()),
                ("build/libc/hb999/fingerprint/invoked.timestamp", b""),
                ("build/libc/hb999/fingerprint/build-script-build-script-build", b"{}"),
                // Compiled `build_script_build` binary embedding worktree path -> rejected on portable cast.
                ("build/leaked-bs/hb000/out/build_script_build", leaked_body.as_bytes()),
                ("build/leaked-bs/hb000/fingerprint/build-script-build-script-build", b"{}"),
            ],
        );
        crate::fsguard::chmod_path(&shelf.join("build/libc/hb999/out/build_script_build"), 0o755).unwrap();
        crate::fsguard::chmod_path(&shelf.join("build/libc/hb999/out/build_script_build.wz-inner"), 0o755).unwrap();
        set_mtime_unfollowed(&shelf.join("build/app/h1111/fingerprint/invoked.timestamp"), old_time).unwrap();
        set_mtime_unfollowed(&shelf.join("build/portable-cb/h5555/fingerprint/invoked.timestamp"), old_time).unwrap();
        set_mtime_unfollowed(&shelf.join("build/portable-cb/h5555/output"), old_time).unwrap();
        set_mtime_unfollowed(&shelf.join("build/libc/h7777/fingerprint/invoked.timestamp"), old_time).unwrap();
        set_mtime_unfollowed(&shelf.join("build/libc/h7777/run/invoked.timestamp"), old_time).unwrap();

        match s.depot.record_cast(&plan, &listing) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 1),
            CastRecording::NotRecorded(why) => panic!("not recorded: {why}"),
        }

        let tree_dir = s.depot.companion_tree_dir(&plan.portable);
        assert!(tree_dir.join(TREE_MTIMES_LEAF).is_file(), "record_companion_trees must persist tree-mtimes.bin");
        assert!(tree_dir.join("build-fingerprints/app/h1111/fingerprint/bin-app.json").is_file());
        assert!(
            !tree_dir.join("build-fingerprints/leaked").exists(),
            "fingerprint dir embedding worktree path must be rejected on portable cast"
        );
        assert!(
            !tree_dir.join("build-fingerprints/custom").exists() && !tree_dir.join("build-custom/custom").exists(),
            "custom-build unit missing `root-output` must fail closed"
        );
        assert!(
            !tree_dir.join("build-fingerprints/withsub").exists(),
            "unit with subdirectory in `out/` must fail closed"
        );
        assert!(
            tree_dir.join("build-custom/portable-cb/h5555/fingerprint/run-build-script").is_file(),
            "portable custom-build unit must be captured"
        );
        assert!(
            !tree_dir.join("build-custom/leaked-cb").exists(),
            "custom-build unit with worktree path inside `out/` must be rejected on portable cast"
        );

        let Survey::Found(audit) = s.depot.audit(AuditMode::ReportOnly).unwrap() else {
            panic!("audit survey missing");
        };
        assert!(audit.problems.is_empty(), "audit problems: {:?}", audit.problems);

        let wt2 = s.scratch.join("worktree-build-fps");
        git(&s.repo, &["worktree", "add", "-q", "--detach", wt2.to_str().unwrap()]);
        let wt2_real = std::fs::canonicalize(&wt2).unwrap();
        let facts2 = FakeFacts { top: wt2_real.clone(), moves: false };
        let req2 = CastRequest { cwd: &wt2_real, facts: &facts2, ..s.request(&s.env) };
        let plan2 = s.depot.plan_cast(&req2).expect("worktree 2 plans");
        assert!(plan2.holds_record());

        match s.depot.try_cast(&plan2, Instant::now(), true) {
            CastTry::Restored { artifacts, .. } => assert_eq!(artifacts, 1),
            CastTry::NotRestored => panic!("worktree 2 restore failed"),
        }

        let shelf2 = plan2.shelf();
        assert_eq!(
            std::fs::read(shelf2.join("build/app/h1111/fingerprint/bin-app.json")).unwrap(),
            b"{\"rustc\":1}"
        );
        assert!(!shelf2.join("build/leaked/h2222/fingerprint").exists());
        let restored_ts = std::fs::metadata(shelf2.join("build/app/h1111/fingerprint/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        assert!(restored_ts > old_time + Duration::from_secs(60), "invoked.timestamp must be refreshed to now");

        // Verify portable `custom-build` unit restored atomically with expanded paths & refreshed mtimes.
        assert_eq!(
            std::fs::read_to_string(shelf2.join("build/portable-cb/h5555/root-output")).unwrap(),
            shelf2.join("build/portable-cb/h5555/out").to_string_lossy()
        );
        assert_eq!(
            std::fs::read_to_string(shelf2.join("build/portable-cb/h5555/output")).unwrap(),
            format!("cargo:rustc-cfg=portable\ncargo:rerun-if-changed={}/Cargo.toml\n", wt2_real.display())
        );
        assert_eq!(
            std::fs::read(shelf2.join("build/portable-cb/h5555/out/gen.rs")).unwrap(),
            b"pub const X: u32 = 42;\n"
        );
        assert!(shelf2.join("build/portable-cb/h5555/fingerprint/run-build-script").is_file());
        let cb_ts = std::fs::metadata(shelf2.join("build/portable-cb/h5555/fingerprint/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        let cb_out_ts = std::fs::metadata(shelf2.join("build/portable-cb/h5555/output"))
            .unwrap()
            .modified()
            .unwrap();
        assert!(cb_ts > old_time + Duration::from_secs(60), "custom-build invoked.timestamp refreshed");
        assert!(cb_out_ts > old_time + Duration::from_secs(60), "custom-build output mtime refreshed");
        assert!(!shelf2.join("build/leaked-cb/h6666/fingerprint").exists());
        assert!(!shelf2.join("build/orphan-cb/h8888/fingerprint").exists());

        // Verify Cargo 1.102+ `run/` layout custom-build unit restored atomically.
        assert_eq!(
            std::fs::read_to_string(shelf2.join("build/libc/h7777/run/root-output")).unwrap(),
            shelf2.join("build/libc/h7777/out").to_string_lossy()
        );
        assert_eq!(
            std::fs::read_to_string(shelf2.join("build/libc/h7777/run/stdout")).unwrap(),
            format!("cargo:rustc-cfg=portable\ncargo:rerun-if-changed={}/Cargo.toml\n", wt2_real.display())
        );
        assert_eq!(std::fs::read(shelf2.join("build/libc/h7777/run/stderr")).unwrap(), b"");
        assert_eq!(
            std::fs::read(shelf2.join("build/libc/h7777/out/cfg.rs")).unwrap(),
            b"pub const LIBC: u32 = 1;\n"
        );
        assert!(shelf2.join("build/libc/h7777/fingerprint/run-build-script-build-script-build").is_file());
        let libc_run_ts = std::fs::metadata(shelf2.join("build/libc/h7777/run/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        let libc_fp_ts = std::fs::metadata(shelf2.join("build/libc/h7777/fingerprint/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        assert!(libc_run_ts > old_time + Duration::from_secs(60), "Cargo 1.102+ run/invoked.timestamp refreshed");
        assert!(libc_fp_ts > old_time + Duration::from_secs(60), "Cargo 1.102+ fingerprint/invoked.timestamp refreshed");
        // Single shared timestamp invariant across EVERY regular file in EVERY restored `fingerprint/` dir.
        let app_fp_file_ts = std::fs::metadata(shelf2.join("build/app/h1111/fingerprint/bin-app.json"))
            .unwrap()
            .modified()
            .unwrap();
        let libc_fp_file_ts = std::fs::metadata(shelf2.join("build/libc/h7777/fingerprint/run-build-script-build-script-build"))
            .unwrap()
            .modified()
            .unwrap();
        assert_eq!(restored_ts, libc_run_ts, "all restored invoked.timestamp files must share exact same mtime");
        assert_eq!(restored_ts, libc_fp_ts, "all restored fingerprint invoked.timestamp files must share exact same mtime");
        assert_eq!(restored_ts, cb_ts, "custom-build and regular crates must share exact same mtime");
        assert_eq!(restored_ts, app_fp_file_ts, "non-timestamp fingerprint files must share exact same stamp_now");
        assert_eq!(restored_ts, libc_fp_file_ts, "custom-build fingerprint files must share exact same stamp_now");

        // Verify `#!/bin/sh` `build_script_build` launcher templated to shelf2 + `.wz-inner` cloned + `.d` skipped.
        let restored_bs = shelf2.join("build/libc/hb999/out/build_script_build");
        let restored_inner = shelf2.join("build/libc/hb999/out/build_script_build.wz-inner");
        assert_eq!(
            std::fs::read_to_string(&restored_bs).unwrap(),
            format!("#!/bin/sh\nexec \"{}/build/libc/hb999/out/build_script_build.wz-inner\" \"$@\"\n", shelf2.display())
        );
        assert_eq!(std::fs::read(&restored_inner).unwrap(), b"\x7fELF build-script");
        assert!(!shelf2.join("build/libc/hb999/out/build_script_build.d").exists());
        assert!(shelf2.join("build/libc/hb999/fingerprint/build-script-build-script-build").is_file());
        let bs_mtime = std::fs::metadata(&restored_bs).unwrap().modified().unwrap();
        let inner_mtime = std::fs::metadata(&restored_inner).unwrap().modified().unwrap();
        assert!(bs_mtime <= libc_run_ts, "build_script_build mtime must not be newer than run/invoked.timestamp");
        assert_eq!(bs_mtime, inner_mtime, "all build-scripts out/* files share exact stamp_now");
        assert!(
            !shelf2.join("build/leaked-bs/hb000/out/build_script_build").exists(),
            "build_script_build embedding worktree path must be rejected on portable cast"
        );

        let trim = s
            .depot
            .trim(&TrimPlan { unused_for: None, shrink_to: None, everything: true, grace: Duration::ZERO })
            .unwrap();
        assert!(matches!(trim, Survey::Found(_)));
        assert!(!tree_dir.exists(), "orphaned build-fingerprints tree must be GC'd by trim");
    }

    #[test]
    fn cast_companion_rewrites_and_rehashes_delta_abi_json_portably() {
        let s = scene("cast-companion-delta-abi");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF app body");

        let repo_real = canonical_or_same(&s.repo);
        let main1 = repo_real.join("src/main.rs").to_string_lossy().into_owned();
        let deps_exe1 = shelf.join("deps/app-1111");
        std::fs::create_dir_all(deps_exe1.parent().unwrap()).unwrap();
        std::fs::write(&deps_exe1, b"\x7fELF app body").unwrap();
        let deps_exe1_real = canonical_or_same(&deps_exe1).to_string_lossy().into_owned();

        let mut items1 = BTreeMap::new();
        items1.insert("fn::main".to_string(), "h_main".to_string());
        items1.insert(format!("dep:{main1}"), "h_dep".to_string());
        let mut src1 = BTreeMap::new();
        src1.insert(main1.clone(), "src_digest_1".to_string());
        let mut callees1 = BTreeSet::new();
        callees1.insert(main1.clone());

        let delta_abi = json!({
            "schema_version": DELTA_ABI_SCHEMA_VERSION,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "crate_abi_hash": compute_delta_crate_abi_hash(DELTA_ABI_SCHEMA_VERSION, "app", "aarch64-apple-darwin", &items1),
            "items": items1,
            "body_hashes": {},
            "inline_dependents": {},
            "source_files": src1,
            "inline_callee_files": callees1,
            "source_files_hash": compute_delta_source_files_hash(&src1, &callees1),
            "artifacts": [{
                "path": deps_exe1_real,
                "size": 13,
                "blake3": "deadbeef"
            }]
        })
        .to_string();

        let recipe1 = json!({
            "recipe": 1,
            "rlib": deps_exe1.to_string_lossy(),
            "depinfo": null,
            "cwd": s.repo.to_string_lossy(),
            "rustc": "/tc/rustc",
            "argv": [],
            "envs": [],
            "pkg_home": s.repo.to_string_lossy(),
            "tree_top": s.repo.to_string_lossy(),
            "setup_print": "setup",
            "base_stamps": {},
            "crate": "app",
            "exe": true,
            "rlib_stamp": "stale",
            "abi_stamp": "stale-abi",
            "env_deps": []
        })
        .to_string();

        crate::testkit::sow_files(
            shelf,
            &[
                (".whizzler-delta/.wz-delta-abi.json", delta_abi.as_bytes()),
                (".whizzler-delta/app-1111.whizzler-abi", delta_abi.as_bytes()),
                (".whizzler-delta/app-1111.whizzler-base-abi", delta_abi.as_bytes()),
                (".whizzler-delta/recipes/app-1111.recipe.json", recipe1.as_bytes()),
            ],
        );

        match s.depot.record_cast(&plan, &listing) {
            CastRecording::Recorded { artifacts } => assert_eq!(artifacts, 1),
            CastRecording::NotRecorded(why) => panic!("not recorded: {why}"),
        }

        let wt2 = s.scratch.join("worktree-delta-abi");
        git(&s.repo, &["worktree", "add", "-q", "--detach", wt2.to_str().unwrap()]);
        let wt2_real = std::fs::canonicalize(&wt2).unwrap();
        let facts2 = FakeFacts { top: wt2_real.clone(), moves: false };
        let req2 = CastRequest { cwd: &wt2_real, facts: &facts2, ..s.request(&s.env) };
        let plan2 = s.depot.plan_cast(&req2).expect("worktree 2 plans");
        assert!(plan2.holds_record());

        match s.depot.try_cast(&plan2, Instant::now(), true) {
            CastTry::Restored { artifacts, .. } => assert_eq!(artifacts, 1),
            CastTry::NotRestored => panic!("worktree 2 restore failed"),
        }

        let shelf2 = plan2.shelf();
        let main2 = canonical_or_same(&wt2_real.join("src/main.rs")).to_string_lossy().into_owned();
        let deps_exe2_real = canonical_or_same(&shelf2.join("deps/app-1111")).to_string_lossy().into_owned();

        let abi2_raw = std::fs::read_to_string(shelf2.join(".whizzler-delta/.wz-delta-abi.json"))
            .expect("restored .wz-delta-abi.json");
        let abi2: Value = serde_json::from_str(&abi2_raw).unwrap();

        let mut expected_items = BTreeMap::new();
        expected_items.insert("fn::main".to_string(), "h_main".to_string());
        expected_items.insert(format!("dep:{main2}"), "h_dep".to_string());
        let mut expected_src = BTreeMap::new();
        expected_src.insert(main2.clone(), "src_digest_1".to_string());
        let mut expected_callees = BTreeSet::new();
        expected_callees.insert(main2.clone());

        assert_eq!(abi2["source_files"][&main2].as_str(), Some("src_digest_1"));
        assert_eq!(abi2["inline_callee_files"][0].as_str(), Some(main2.as_str()));
        assert_eq!(abi2["items"][&format!("dep:{main2}")].as_str(), Some("h_dep"));
        assert_eq!(abi2["artifacts"][0]["path"].as_str(), Some(deps_exe2_real.as_str()));
        assert_eq!(abi2["artifacts"][0]["size"].as_u64(), Some(13));
        assert_eq!(abi2["artifacts"][0]["blake3"].as_str(), Some("deadbeef"));

        // Independently compute expected BLAKE3 digests without calling helper under test.
        let mut h_src = blake3::Hasher::new();
        h_src.update(b"wz-delta-sources-v3\0");
        h_src.update(&(expected_src.len() as u64).to_le_bytes());
        for (k, v) in &expected_src {
            h_src.update(&(k.len() as u64).to_le_bytes());
            h_src.update(k.as_bytes());
            h_src.update(&(v.len() as u64).to_le_bytes());
            h_src.update(v.as_bytes());
        }
        h_src.update(&(expected_callees.len() as u64).to_le_bytes());
        for p in &expected_callees {
            h_src.update(&(p.len() as u64).to_le_bytes());
            h_src.update(p.as_bytes());
        }
        let expected_src_hex = h_src.finalize().to_hex().to_string();

        let mut h_abi = blake3::Hasher::new();
        h_abi.update(b"wz-delta-abi-v1\0");
        h_abi.update(&DELTA_ABI_SCHEMA_VERSION.to_le_bytes());
        h_abi.update(&(3u64).to_le_bytes());
        h_abi.update(b"app");
        h_abi.update(&(20u64).to_le_bytes());
        h_abi.update(b"aarch64-apple-darwin");
        h_abi.update(&(expected_items.len() as u64).to_le_bytes());
        for (k, v) in &expected_items {
            h_abi.update(&(k.len() as u64).to_le_bytes());
            h_abi.update(k.as_bytes());
            h_abi.update(&(v.len() as u64).to_le_bytes());
            h_abi.update(v.as_bytes());
        }
        let expected_abi_hex = h_abi.finalize().to_hex().to_string();

        assert_eq!(abi2["source_files_hash"].as_str(), Some(expected_src_hex.as_str()));
        assert_eq!(abi2["crate_abi_hash"].as_str(), Some(expected_abi_hex.as_str()));

        // Verify v2 `*.whizzler-abi` and `*.whizzler-base-abi` were ALSO routed through `delta-abi`
        // AND restored BEFORE `recipes/*.recipe.json` so `abi_stamp` matches the restored file!
        for leaf in ["app-1111.whizzler-abi", "app-1111.whizzler-base-abi"] {
            let sidecar_path = shelf2.join(".whizzler-delta").join(leaf);
            let sidecar_doc: Value = serde_json::from_str(&std::fs::read_to_string(&sidecar_path).unwrap()).unwrap();
            assert_eq!(sidecar_doc["source_files"][&main2].as_str(), Some("src_digest_1"), "{leaf}");
            assert_eq!(sidecar_doc["source_files_hash"].as_str(), Some(expected_src_hex.as_str()), "{leaf}");
            assert_eq!(sidecar_doc["crate_abi_hash"].as_str(), Some(expected_abi_hex.as_str()), "{leaf}");
        }
        let rec2: Value = serde_json::from_str(
            &std::fs::read_to_string(shelf2.join(".whizzler-delta/recipes/app-1111.recipe.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            rec2["abi_stamp"].as_str(),
            Some(inode_stamp(&shelf2.join(".whizzler-delta/app-1111.whizzler-abi")).as_str()),
            "recipe abi_stamp must match the restored v2 .whizzler-abi"
        );

        // Fail-closed checks: unknown schema_version, empty artifacts, missing inline_dependents,
        // conflicting duplicate artifacts, key collision, and corrupt on-disk sidecar.
        let future_schema = json!({
            "schema_version": 999,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "items": {},
            "inline_dependents": {},
            "source_files": {},
            "inline_callee_files": [],
            "artifacts": [{"path": deps_exe2_real, "size": 13, "blake3": "deadbeef"}]
        })
        .to_string();
        assert!(refresh_delta_abi_json(&future_schema, &plan2).is_none());

        let empty_artifacts = json!({
            "schema_version": DELTA_ABI_SCHEMA_VERSION,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "items": {},
            "inline_dependents": {},
            "source_files": {},
            "inline_callee_files": [],
            "artifacts": []
        })
        .to_string();
        assert!(refresh_delta_abi_json(&empty_artifacts, &plan2).is_none());

        let missing_inline = json!({
            "schema_version": DELTA_ABI_SCHEMA_VERSION,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "items": {},
            "source_files": {},
            "inline_callee_files": [],
            "artifacts": [{"path": deps_exe2_real, "size": 13, "blake3": "deadbeef"}]
        })
        .to_string();
        assert!(refresh_delta_abi_json(&missing_inline, &plan2).is_none());

        let conflicting_dup_artifacts = json!({
            "schema_version": DELTA_ABI_SCHEMA_VERSION,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "items": {},
            "inline_dependents": {},
            "source_files": {},
            "inline_callee_files": [],
            "artifacts": [
                {"path": deps_exe2_real, "size": 13, "blake3": "aaaa"},
                {"path": deps_exe2_real, "size": 13, "blake3": "bbbb"}
            ]
        })
        .to_string();
        assert!(refresh_delta_abi_json(&conflicting_dup_artifacts, &plan2).is_none());

        // Key collision: two distinct source_files keys expand to the same path with different digests.
        let key_collision = json!({
            "schema_version": DELTA_ABI_SCHEMA_VERSION,
            "crate_name": "app",
            "target_triple": "aarch64-apple-darwin",
            "items": {},
            "inline_dependents": {},
            "source_files": {
                "@@wz:tree@@/src/main.rs": "digest-a",
                "@@wz:checkout@@/src/main.rs": "digest-b"
            },
            "inline_callee_files": [],
            "artifacts": [{"path": deps_exe2_real, "size": 13, "blake3": "deadbeef"}]
        })
        .to_string();
        assert!(refresh_delta_abi_json(&key_collision, &plan2).is_none());

        // Corrupt on-disk sidecar (tampered source_files_hash) is rejected by pre-capture verification.
        let mut corrupt_doc: Value = serde_json::from_str(&delta_abi).unwrap();
        corrupt_doc["source_files_hash"] = Value::String("0".repeat(64));
        assert!(!verify_delta_abi_json(&corrupt_doc.to_string()));
    }

    #[test]
    fn companion_stat_cache_hits_when_quiesced_and_invalidates_on_stat_changes() {
        let s = scene("cast-companion-stat-cache");
        let main_rs = s.repo.join("src/main.rs");
        let cargo_toml = s.repo.join("Cargo.toml");
        let main_len = std::fs::metadata(&main_rs).unwrap().len();
        let toml_len = std::fs::metadata(&cargo_toml).unwrap().len();
        let main_hash = sha256_file_hex(&main_rs).unwrap();
        let toml_hash = sha256_file_hex(&cargo_toml).unwrap();

        let mut need_hash = HashMap::new();
        need_hash.insert(main_rs.clone(), vec![main_len]);
        need_hash.insert(cargo_toml.clone(), vec![toml_len]);
        let need_stat = HashSet::new();

        // Within the 2-second quiescence window: never caches or hits.
        // Anchor `now` to the latest file mtime so slow Windows `git.exe` setup in `scene()`
        // cannot push `SystemTime::now()` past the 2-second quiescence window before the check.
        let main_mtime = std::fs::metadata(&main_rs).unwrap().modified().unwrap();
        let toml_mtime = std::fs::metadata(&cargo_toml).unwrap().modified().unwrap();
        let now = main_mtime.max(toml_mtime);
        let mut cold = CompanionStatCache::default();
        let mut c0 = SourceCheckCache::default();
        let seeds0 = c0.prefetch_cached(&need_hash, &need_stat, Some(&cold), now);
        assert!(seeds0.is_empty());
        assert_eq!((c0.hash_calls, c0.stat_hits), (2, 0));

        // After 2-second quiescence: first pass hashes & seeds, second pass hits binary cache.
        let later = now + Duration::from_secs(10);
        let mut c1 = SourceCheckCache::default();
        let seeds1 = c1.prefetch_cached(&need_hash, &need_stat, Some(&cold), later);
        assert_eq!(seeds1.len(), 2);
        assert_eq!((c1.hash_calls, c1.stat_hits), (2, 0));
        for (p, st, dig) in seeds1 {
            cold.entries.insert(p, (st, dig));
        }
        let encoded = cold.encode();
        assert!(encoded.starts_with(COMPANION_STAT_CACHE_MAGIC));
        let decoded = CompanionStatCache::decode(&encoded);
        assert_eq!(decoded.entries.len(), 2);

        let mut c2 = SourceCheckCache::default();
        let seeds2 = c2.prefetch_cached(&need_hash, &need_stat, Some(&decoded), later);
        assert!(seeds2.is_empty());
        assert_eq!((c2.hash_calls, c2.stat_hits), (0, 2));
        assert_eq!(c2.hashes.get(&main_rs).and_then(Option::as_deref), Some(main_hash.as_str()));
        assert_eq!(c2.hashes.get(&cargo_toml).and_then(Option::as_deref), Some(toml_hash.as_str()));

        // `verify_reads` bypass (`prev_cache == None`) forces full re-hash.
        let mut c_ver = SourceCheckCache::default();
        c_ver.prefetch_cached(&need_hash, &need_stat, None, later);
        assert_eq!((c_ver.hash_calls, c_ver.stat_hits), (2, 0));

        // Same-size edit invalidates the cache (both quiescence & ctime/mtime).
        let edited_bytes = vec![b'x'; main_len as usize];
        std::fs::write(&main_rs, &edited_bytes).unwrap();
        let mut c3 = SourceCheckCache::default();
        c3.prefetch_cached(&need_hash, &need_stat, Some(&decoded), later + Duration::from_secs(10));
        assert_eq!((c3.hash_calls, c3.stat_hits), (1, 1));
        assert_ne!(c3.hashes.get(&main_rs).and_then(Option::as_deref), Some(main_hash.as_str()));

        // Restore original bytes and check chmod (ctime change) invalidates `cargo_toml`.
        #[cfg(unix)]
        {
            crate::fsguard::chmod_path(&cargo_toml, 0o640).unwrap();
            let mut c4 = SourceCheckCache::default();
            c4.prefetch_cached(&need_hash, &need_stat, Some(&decoded), later + Duration::from_secs(20));
            assert_eq!(c4.stat_hits, 0, "changed main.rs and chmod'd Cargo.toml must both re-hash");
            assert_eq!(c4.hash_calls, 2);
        }

        // Replacing inode via rename invalidates cache.
        let tmp = s.scratch.join("toml.new");
        std::fs::write(&tmp, std::fs::read(&cargo_toml).unwrap()).unwrap();
        std::fs::rename(&tmp, &cargo_toml).unwrap();
        let mut c5 = SourceCheckCache::default();
        c5.prefetch_cached(&need_hash, &need_stat, Some(&decoded), later + Duration::from_secs(30));
        assert_eq!(c5.stat_hits, 0);
        assert_eq!(c5.hash_calls, 2);
    }

    #[test]
    fn companion_parallel_mtimes_and_discovery_restore_correctly() {
        let s = scene("cast-companion-parallel-trees");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let tree_dir = s.depot.companion_tree_dir(&plan.portable);
        let old_time = SystemTime::now() - Duration::from_secs(3600);

        // Create 20 packages (> TREE_DISCOVER_PARALLEL_FROM = 16) across build-fingerprints,
        // build-scripts, and build-custom, plus one duplicate unit where build-fingerprints wins.
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..10 {
            let pkg = format!("fp-{i:02}");
            files.push((format!("build-fingerprints/{pkg}/h{i:02}/fingerprint/invoked.timestamp"), Vec::new()));
            files.push((format!("build-fingerprints/{pkg}/h{i:02}/fingerprint/lib-{pkg}.json"), b"{}".to_vec()));
        }
        // Duplicate of `fp-00/h00` in build-scripts must lose to build-fingerprints.
        files.push(("build-scripts/fp-00/h00/out/should-not-win".into(), b"nope".to_vec()));
        files.push(("build-scripts/fp-00/h00/fingerprint/invoked.timestamp".into(), Vec::new()));
        for i in 0..6 {
            let pkg = format!("bs-{i:02}");
            files.push((format!("build-scripts/{pkg}/h{i:02}/out/build_script_build"), b"bin".to_vec()));
            files.push((format!("build-scripts/{pkg}/h{i:02}/fingerprint/invoked.timestamp"), Vec::new()));
            files.push((format!("build-scripts/{pkg}/h{i:02}/fingerprint/build-script-build"), b"{}".to_vec()));
        }
        for i in 0..4 {
            let pkg = format!("cb-{i:02}");
            files.push((format!("build-custom/{pkg}/h{i:02}/run-stdout.tmpl"), format!("out=@@wz:checkout@@/{pkg}\n").into_bytes()));
            files.push((format!("build-custom/{pkg}/h{i:02}/run-root-output.tmpl"), b"@@wz:shelf@@/out\n".to_vec()));
            files.push((format!("build-custom/{pkg}/h{i:02}/fingerprint/invoked.timestamp"), Vec::new()));
        }
        for (rel, bytes) in &files {
            let full = tree_dir.join(rel);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, bytes).unwrap();
            let _ = set_mtime_unfollowed(&full, old_time);
        }

        std::fs::create_dir_all(shelf).unwrap();
        let restored = s.depot.restore_companion_trees(&plan.portable, &plan);
        if clones_switched_off() || cfg!(not(target_os = "macos")) {
            // `clone_dir_or_fail` may be unsupported off macOS/CoW filesystems; test `apply_restored_mtimes` directly too.
            let mtime_dir = s.scratch.join("parallel-mtimes");
            std::fs::create_dir_all(&mtime_dir).unwrap();
            let mut scripts = Vec::new();
            let mut fps = Vec::new();
            let mut unchecked = Vec::new();
            for i in 0..12 {
                let sp = mtime_dir.join(format!("s-{i}"));
                let fp = mtime_dir.join(format!("f-{i}"));
                std::fs::write(&sp, b"s").unwrap();
                std::fs::write(&fp, b"f").unwrap();
                set_mtime_unfollowed(&sp, old_time).unwrap();
                set_mtime_unfollowed(&fp, old_time).unwrap();
                scripts.push(sp);
                fps.push(fp);
            }
            unchecked.push(mtime_dir.join("missing"));
            let stamp_now = SystemTime::now();
            let script_time = stamp_now - Duration::from_secs(1);
            apply_restored_mtimes(&scripts, script_time, &fps, &unchecked, stamp_now);
            let s0 = std::fs::metadata(&scripts[0]).unwrap().modified().unwrap();
            let f0 = std::fs::metadata(&fps[0]).unwrap().modified().unwrap();
            assert!(s0 < f0);
            for p in &scripts {
                assert_eq!(std::fs::metadata(p).unwrap().modified().unwrap(), s0);
            }
            for p in &fps {
                assert_eq!(std::fs::metadata(p).unwrap().modified().unwrap(), f0);
            }
            return;
        }

        assert_eq!(restored, 20);
        // Duplicate resolved to build-fingerprints (not build-scripts).
        assert!(shelf.join("build/fp-00/h00/fingerprint/lib-fp-00.json").is_file());
        assert!(!shelf.join("build/fp-00/h00/out/should-not-win").exists());

        let expected_fp_ts = std::fs::metadata(shelf.join("build/fp-00/h00/fingerprint/invoked.timestamp"))
            .unwrap()
            .modified()
            .unwrap();
        let expected_bs_ts = std::fs::metadata(shelf.join("build/bs-00/h00/out/build_script_build"))
            .unwrap()
            .modified()
            .unwrap();
        assert_eq!(expected_bs_ts, expected_fp_ts);
        for i in 0..10 {
            let pkg = format!("fp-{i:02}");
            let ts = std::fs::metadata(shelf.join(format!("build/{pkg}/h{i:02}/fingerprint/invoked.timestamp")))
                .unwrap()
                .modified()
                .unwrap();
            assert_eq!(ts, expected_fp_ts);
        }
        for i in 0..6 {
            let pkg = format!("bs-{i:02}");
            let out_ts = std::fs::metadata(shelf.join(format!("build/{pkg}/h{i:02}/out/build_script_build")))
                .unwrap()
                .modified()
                .unwrap();
            let fp_ts = std::fs::metadata(shelf.join(format!("build/{pkg}/h{i:02}/fingerprint/invoked.timestamp")))
                .unwrap()
                .modified()
                .unwrap();
            assert_eq!(out_ts, expected_bs_ts);
            assert_eq!(fp_ts, expected_fp_ts);
        }
        for i in 0..4 {
            let pkg = format!("cb-{i:02}");
            let stdout_text = std::fs::read_to_string(shelf.join(format!("build/{pkg}/h{i:02}/run/stdout"))).unwrap();
            assert_eq!(stdout_text, format!("out={}/{pkg}\n", plan.checkout_top.display()));
            let ts = std::fs::metadata(shelf.join(format!("build/{pkg}/h{i:02}/run/invoked.timestamp")))
                .unwrap()
                .modified()
                .unwrap();
            assert_eq!(ts, expected_fp_ts);
        }
    }

    #[test]
    fn write_run_dir_atomic_and_tree_mtimes_manifest_roundtrip_safely() {
        let dir = crate::testkit::scratch_dir("run-dir-atomic");
        let unit = dir.join("unit");
        std::fs::create_dir_all(&unit).unwrap();

        // Cold create without stderr.
        let run = write_run_dir_atomic(&unit, b"out1", b"root1", None, std::process::id()).unwrap();
        assert_eq!(run, unit.join("run"));
        assert_eq!(std::fs::read(run.join("stdout")).unwrap(), b"out1");
        assert_eq!(std::fs::read(run.join("root-output")).unwrap(), b"root1");
        assert_eq!(std::fs::read(run.join("invoked.timestamp")).unwrap(), b"");
        assert!(!run.join("stderr").exists());

        // Warm replace with stderr leaves no temp sibling dirs behind.
        write_run_dir_atomic(&unit, b"out2", b"root2", Some(b"err2"), std::process::id()).unwrap();
        assert_eq!(std::fs::read(run.join("stdout")).unwrap(), b"out2");
        assert_eq!(std::fs::read(run.join("root-output")).unwrap(), b"root2");
        assert_eq!(std::fs::read(run.join("stderr")).unwrap(), b"err2");
        let leftovers: Vec<_> = std::fs::read_dir(&unit)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".wz~"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp dirs: {leftovers:?}");

        // Non-directory / symlink at `run` is rejected without replacing it.
        let file_unit = dir.join("file-unit");
        std::fs::create_dir_all(&file_unit).unwrap();
        std::fs::write(file_unit.join("run"), b"not-a-dir").unwrap();
        assert!(write_run_dir_atomic(&file_unit, b"a", b"b", None, std::process::id()).is_err());
        assert_eq!(std::fs::read(file_unit.join("run")).unwrap(), b"not-a-dir");

        #[cfg(unix)]
        {
            let sym_unit = dir.join("sym-unit");
            let escape = dir.join("escape");
            std::fs::create_dir_all(&sym_unit).unwrap();
            std::fs::create_dir_all(&escape).unwrap();
            std::os::unix::fs::symlink(&escape, sym_unit.join("run")).unwrap();
            assert!(write_run_dir_atomic(&sym_unit, b"a", b"b", None, std::process::id()).is_err());
            assert!(std::fs::read_dir(&escape).unwrap().next().is_none());
        }

        // TreeMtimesManifest round-trips cleanly and rejects unsafe leaves / trailing bytes.
        let manifest = TreeMtimesManifest {
            has_fp: true,
            has_inc: false,
            top_fp_entries: Some(vec![("app-1234".into(), vec!["invoked.timestamp".into()])]),
            units: vec![
                TreeMtimesUnit {
                    kind: 0,
                    pkg: "app".into(),
                    hash: "h1".into(),
                    flags: UNIT_FLAG_HAS_FP_LEAVES | UNIT_FLAG_HAS_OUT_LEAVES,
                    fp_leaves: Some(vec!["invoked.timestamp".into()]),
                    out_leaves: Some(vec![]),
                },
                TreeMtimesUnit {
                    kind: 2,
                    pkg: "libc".into(),
                    hash: "h2".into(),
                    flags: UNIT_FLAG_RUN_DIR | UNIT_FLAG_HAS_OUT_DIR | UNIT_FLAG_HAS_STDERR | UNIT_FLAG_HAS_FP_LEAVES | UNIT_FLAG_HAS_OUT_LEAVES,
                    fp_leaves: Some(vec!["invoked.timestamp".into()]),
                    out_leaves: Some(vec!["cfg.rs".into()]),
                },
            ],
        };
        let encoded = manifest.encode().expect("encode");
        assert_eq!(TreeMtimesManifest::decode(&encoded), Some(manifest));
        let mut with_trailing = encoded.clone();
        with_trailing.push(0);
        assert!(TreeMtimesManifest::decode(&with_trailing).is_none());

        let unsafe_manifest = TreeMtimesManifest {
            units: vec![TreeMtimesUnit {
                kind: 0,
                pkg: "../escape".into(),
                hash: "h1".into(),
                flags: 0,
                fp_leaves: None,
                out_leaves: None,
            }],
            ..TreeMtimesManifest::default()
        };
        assert!(TreeMtimesManifest::decode(&unsafe_manifest.encode().unwrap()).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn companion_state_digest_sidecar_hits_quiesces_invalidates_and_respects_verify() {
        let s = scene("cast-state-digest-sidecar");
        let plan = s.plan().expect("clean tree plans");
        let cast_key = plan.portable;
        let manifest_path = s.depot.companion_manifest_path(&cast_key);
        let tree_dir = s.depot.companion_tree_dir(&cast_key);
        let mtimes_path = tree_dir.join(TREE_MTIMES_LEAF);
        let sidecar_path = s.depot.companion_state_digest_path(&cast_key);

        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&tree_dir).unwrap();
        let trim_manifest = json!({
            "wz_cast_companion": COMPANION_FORMAT,
            "splices": [],
            "blobs": [],
            "texts": [{"rel": "deps/app.trim-paths.json", "kind": "json", "body": "{}"}],
        })
        .to_string();
        std::fs::write(&manifest_path, &trim_manifest).unwrap();
        let orig_mtimes = TreeMtimesManifest {
            has_fp: true,
            has_inc: false,
            top_fp_entries: Some(vec![("app-1234".into(), vec!["invoked.timestamp".into()])]),
            units: Vec::new(),
        }
        .encode()
        .unwrap();
        std::fs::write(&mtimes_path, &orig_mtimes).unwrap();

        // Unsettled (`now == UNIX_EPOCH < ctime`): never hits and never writes sidecar.
        let unsettled = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, SystemTime::UNIX_EPOCH);
        let (d0, safe0, bytes0) = unsettled.value.expect("digest computes");
        assert!(safe0);
        assert_eq!(bytes0.as_deref(), Some(orig_mtimes.as_slice()));
        assert!(!unsettled.sidecar_hit);
        assert!(!sidecar_path.exists());

        // Quiesced miss populates `state-digest.bin`; subsequent quiesced call hits without reading mtimes bytes.
        let later = SystemTime::now() + Duration::from_secs(10);
        let miss = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later);
        let (d1, safe1, bytes1) = miss.value.expect("quiesced miss");
        assert_eq!((d1, safe1), (d0, true));
        assert_eq!(bytes1.as_deref(), Some(orig_mtimes.as_slice()));
        assert!(!miss.sidecar_hit);
        assert!(sidecar_path.is_file());
        assert_eq!(std::fs::metadata(&sidecar_path).unwrap().len(), STATE_DIGEST_BYTES as u64);

        let hit_res = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later);
        let (d2, safe2, bytes2) = hit_res.value.expect("quiesced hit");
        assert!(hit_res.sidecar_hit);
        assert_eq!((d2, safe2), (d0, true));
        assert!(bytes2.is_none(), "sidecar hit must avoid reading tree-mtimes.bin");

        // `verify_reads == true` bypasses the sidecar.
        let ver_res = s.depot.snapshot_companion_state_digest_inner(&cast_key, true, later);
        let (d_ver, safe_ver, bytes_ver) = ver_res.value.expect("verify reads");
        assert!(!ver_res.sidecar_hit);
        assert_eq!((d_ver, safe_ver), (d0, true));
        assert_eq!(bytes_ver.as_deref(), Some(orig_mtimes.as_slice()));

        // Editing the companion manifest (including toggling `snapshot_safe` to false) invalidates the sidecar.
        let delta_manifest = json!({
            "wz_cast_companion": COMPANION_FORMAT,
            "splices": [],
            "blobs": [],
            "texts": [{"rel": ".whizzler-delta/hot-state.json", "kind": "json", "body": "{}"}],
        })
        .to_string();
        std::fs::write(&manifest_path, &delta_manifest).unwrap();
        let later2 = SystemTime::now() + Duration::from_secs(20);
        let man_res = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later2);
        let (d_man, safe_man, _) = man_res.value.expect("manifest edit recomputes");
        assert!(!man_res.sidecar_hit);
        assert_ne!(d_man, d0);
        assert!(!safe_man);

        // Editing `tree-mtimes.bin` invalidates the sidecar.
        let mut edited_mtimes = orig_mtimes.clone();
        edited_mtimes.push(0x55);
        std::fs::write(&mtimes_path, &edited_mtimes).unwrap();
        let later3 = SystemTime::now() + Duration::from_secs(30);
        let mt_res = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later3);
        let (d_mt, safe_mt, _) = mt_res.value.expect("tree-mtimes edit recomputes");
        assert!(!mt_res.sidecar_hit);
        assert_ne!(d_mt, d_man);
        assert!(!safe_mt);

        // A sidecar hit still lets `refresh_companion_tree_mtimes` load `tree-mtimes.bin` on demand.
        std::fs::write(&mtimes_path, &orig_mtimes).unwrap();
        let later4 = SystemTime::now() + Duration::from_secs(40);
        let _ = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later4);
        let hit_again = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later4);
        assert!(hit_again.sidecar_hit);
        let fp_ts = plan.shelf().join(".fingerprint/app-1234/invoked.timestamp");
        std::fs::create_dir_all(fp_ts.parent().unwrap()).unwrap();
        std::fs::write(&fp_ts, b"").unwrap();
        let old_time = SystemTime::now() - Duration::from_secs(3600);
        set_mtime_unfollowed(&fp_ts, old_time).unwrap();
        s.depot.refresh_companion_tree_mtimes(&cast_key, plan.shelf(), None);
        assert!(std::fs::metadata(&fp_ts).unwrap().modified().unwrap() > old_time);

        // Symlinked companion manifest fails closed instead of hitting the sidecar.
        std::fs::remove_file(&manifest_path).unwrap();
        let outside = s.scratch.join("outside-manifest.json");
        std::fs::write(&outside, &trim_manifest).unwrap();
        std::os::unix::fs::symlink(&outside, &manifest_path).unwrap();
        let sym_res = s.depot.snapshot_companion_state_digest_inner(&cast_key, false, later4);
        assert!(sym_res.value.is_none());
        assert!(!sym_res.sidecar_hit);
    }

    #[test]
    fn apply_restored_mtimes_parallel_preserves_script_fp_and_unchecked_entries() {
        let dir = crate::testkit::scratch_dir("parallel-mtimes-160");
        let old_time = SystemTime::now() - Duration::from_secs(3600);
        let mut scripts = Vec::new();
        let mut fps = Vec::new();
        let mut unchecked = Vec::new();
        for i in 0..40 {
            let p = dir.join(format!("script-{i:03}"));
            std::fs::write(&p, b"s").unwrap();
            set_mtime_unfollowed(&p, old_time).unwrap();
            scripts.push(p);
        }
        for i in 0..118 {
            let p = dir.join(format!("fp-{i:03}"));
            std::fs::write(&p, b"f").unwrap();
            set_mtime_unfollowed(&p, old_time).unwrap();
            fps.push(p);
        }
        let missing = dir.join("does-not-exist");
        let untouched_dir = dir.join("untouched-dir");
        std::fs::create_dir_all(&untouched_dir).unwrap();
        set_mtime_unfollowed(&untouched_dir, old_time).unwrap();
        let old_dir_mtime = std::fs::metadata(&untouched_dir).unwrap().modified().unwrap();
        unchecked.push(missing.clone());
        unchecked.push(untouched_dir.clone());
        assert!(scripts.len() + fps.len() + unchecked.len() >= MTIME_PARALLEL_FROM);

        let stamp_now = SystemTime::now();
        let script_time = stamp_now - Duration::from_secs(1);
        apply_restored_mtimes(&scripts, script_time, &fps, &unchecked, stamp_now);

        let expected_script = std::fs::metadata(&scripts[0]).unwrap().modified().unwrap();
        let expected_fp = std::fs::metadata(&fps[0]).unwrap().modified().unwrap();
        assert!(expected_script < expected_fp);
        for p in &scripts {
            assert_eq!(std::fs::metadata(p).unwrap().modified().unwrap(), expected_script);
        }
        for p in &fps {
            assert_eq!(std::fs::metadata(p).unwrap().modified().unwrap(), expected_fp);
        }
        assert!(!missing.exists());
        assert_eq!(
            std::fs::metadata(&untouched_dir).unwrap().modified().unwrap(),
            old_dir_mtime
        );
        assert!(old_dir_mtime < expected_script);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn tree_mtimes_manifest_ref_matches_owned_and_refresh_handles_empty_and_corrupt() {
        assert!(is_under_dir_prefix(DELTA_DIR, DELTA_DIR));
        assert!(is_under_dir_prefix(".whizzler-delta/hot-state.json", DELTA_DIR));
        assert!(!is_under_dir_prefix(".whizzler-delta-other/x", DELTA_DIR));
        assert!(is_under_dir_prefix(".wz-splice/tag/image.snap", SPLICE_DIR));

        let manifest = TreeMtimesManifest {
            has_fp: true,
            has_inc: false,
            top_fp_entries: Some(vec![
                ("empty-0000".into(), Vec::new()),
                ("app-1234".into(), vec!["invoked.timestamp".into()]),
            ]),
            units: vec![
                TreeMtimesUnit {
                    kind: 0,
                    pkg: "empty".into(),
                    hash: "h0".into(),
                    flags: UNIT_FLAG_HAS_FP_LEAVES | UNIT_FLAG_HAS_OUT_LEAVES,
                    fp_leaves: Some(Vec::new()),
                    out_leaves: Some(Vec::new()),
                },
                TreeMtimesUnit {
                    kind: 1,
                    pkg: "app".into(),
                    hash: "h1".into(),
                    flags: UNIT_FLAG_HAS_FP_LEAVES | UNIT_FLAG_HAS_OUT_LEAVES,
                    fp_leaves: Some(vec!["invoked.timestamp".into()]),
                    out_leaves: Some(vec!["gen.rs".into()]),
                },
            ],
        };
        let encoded = manifest.encode().expect("encode");
        let parsed = TreeMtimesManifestRef::decode(&encoded).expect("ref decode");
        assert_eq!(parsed.has_fp, manifest.has_fp);
        let top_ref = parsed.top_fp_entries.expect("top entries");
        assert_eq!(top_ref.len(), 2);
        assert!(top_ref[0].1.is_empty());
        assert_eq!(top_ref[1].1.iter().collect::<Vec<_>>(), vec!["invoked.timestamp"]);
        assert_eq!(parsed.units.len(), 2);
        assert_eq!(parsed.units[1].pkg, "app");
        assert_eq!(parsed.units[1].fp_leaves.unwrap().iter().collect::<Vec<_>>(), vec!["invoked.timestamp"]);
        assert_eq!(parsed.units[1].out_leaves.unwrap().iter().collect::<Vec<_>>(), vec!["gen.rs"]);

        let mut trailing = encoded.clone();
        trailing.push(1);
        assert!(TreeMtimesManifestRef::decode(&trailing).is_none());

        let unsafe_encoded = TreeMtimesManifest {
            units: vec![TreeMtimesUnit {
                kind: 0,
                pkg: "../escape".into(),
                hash: "h1".into(),
                flags: 0,
                fp_leaves: None,
                out_leaves: None,
            }],
            ..TreeMtimesManifest::default()
        }
        .encode()
        .unwrap();
        assert!(TreeMtimesManifestRef::decode(&unsafe_encoded).is_none());

        let s = scene("tree-mtimes-ref-refresh");
        let plan = s.plan().expect("plans");
        let cast_key = plan.portable;
        let tree_dir = s.depot.companion_tree_dir(&cast_key);
        std::fs::create_dir_all(&tree_dir).unwrap();
        let fp_ts = plan.shelf().join(".fingerprint/app-1234/invoked.timestamp");
        let unit_ts = plan.shelf().join("build/app/h1/fingerprint/invoked.timestamp");
        let unit_out = plan.shelf().join("build/app/h1/out/gen.rs");
        for p in [&fp_ts, &unit_ts, &unit_out] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        let old_time = SystemTime::now() - Duration::from_secs(3600);
        for p in [&fp_ts, &unit_ts, &unit_out] {
            set_mtime_unfollowed(p, old_time).unwrap();
        }
        s.depot.refresh_companion_tree_mtimes(&cast_key, plan.shelf(), Some(&encoded));
        let out_m = std::fs::metadata(&unit_out).unwrap().modified().unwrap();
        let fp_m = std::fs::metadata(&fp_ts).unwrap().modified().unwrap();
        let unit_m = std::fs::metadata(&unit_ts).unwrap().modified().unwrap();
        assert!(out_m > old_time && fp_m > old_time && unit_m > old_time);
        assert_eq!(out_m, fp_m);
        assert_eq!(fp_m, unit_m);

        // Corrupt trailing byte falls back to filesystem walk and still refreshes mtimes.
        for p in [&fp_ts, &unit_ts, &unit_out] {
            set_mtime_unfollowed(p, old_time).unwrap();
        }
        s.depot.refresh_companion_tree_mtimes(&cast_key, plan.shelf(), Some(&trailing));
        assert!(std::fs::metadata(&fp_ts).unwrap().modified().unwrap() > old_time);
        assert!(std::fs::metadata(&unit_ts).unwrap().modified().unwrap() > old_time);
        assert!(std::fs::metadata(&unit_out).unwrap().modified().unwrap() > old_time);
    }

    #[test]
    fn restore_companion_parallel_blobs_preserves_parity_and_rolls_back_cleanly() {
        fn collect_temp_files(root: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(root) else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                if let Ok(ft) = entry.file_type() {
                    if ft.is_dir() {
                        collect_temp_files(&path, out);
                    } else if entry.file_name().to_string_lossy().contains(".wz~") {
                        out.push(path);
                    }
                }
            }
        }

        let s = scene("cast-companion-parallel-blobs");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        std::fs::create_dir_all(shelf).unwrap();
        let cast_key = plan.portable;

        let mut blobs = Vec::new();
        let mut expected_files: Vec<(String, Vec<u8>, bool)> = Vec::new();
        for i in 0..18usize {
            let body = format!("companion-blob-body-{i:02}\n").into_bytes();
            let key = crate::hexkey::hash_of_bytes(&body);
            let blob_path = s.depot.companion_blob_path(&key);
            std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
            std::fs::write(&blob_path, &body).unwrap();
            let rel = match i % 3 {
                0 => format!("deps/sub/blob-{i:02}.bin"),
                1 => format!(".whizzler-delta/shared/blob-{i:02}.rlib"),
                _ => format!("top-blob-{i:02}.dat"),
            };
            let executable = i % 2 == 0;
            expected_files.push((rel.clone(), body.clone(), executable));
            blobs.push(CompanionBlob {
                rel,
                key,
                size: body.len() as u64,
                executable,
            });
        }
        assert!(blobs.len() >= COMPANION_BLOB_PARALLEL_FROM);

        let snap_bytes = b"\x7fELF splice-snap-parallel".to_vec();
        let snap_key = crate::hexkey::hash_of_bytes(&snap_bytes);
        let prep_bytes = b"\x7fELF splice-prep-parallel".to_vec();
        let prep_key = crate::hexkey::hash_of_bytes(&prep_bytes);
        for (k, body) in [(snap_key, snap_bytes.as_slice()), (prep_key, prep_bytes.as_slice())] {
            let blob_path = s.depot.companion_blob_path(&k);
            std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
            std::fs::write(&blob_path, body).unwrap();
        }
        let output_rel = "deps/app-parallel";
        let expected_tag = hex_of(join_rel_native(shelf, output_rel).as_os_str().as_encoded_bytes())[..16].to_string();
        let splice_dir_rel = format!("{SPLICE_DIR}/{expected_tag}");
        let links_templated = json!({
            "links": 1,
            "output": format!("{PLACEHOLDER_SHELF}/{output_rel}"),
            "rlibs": [],
            "snap_stamp": "stale"
        })
        .to_string();
        let bundle = CompanionBundle {
            splices: vec![SpliceEntry {
                output_rel: output_rel.to_string(),
                old_tag: "0123456789abcdef".to_string(),
                links_templated,
                blobs: vec![
                    CompanionBlob {
                        rel: "image.snap".to_string(),
                        key: snap_key,
                        size: snap_bytes.len() as u64,
                        executable: true,
                    },
                    CompanionBlob {
                        rel: "image.prepared".to_string(),
                        key: prep_key,
                        size: prep_bytes.len() as u64,
                        executable: false,
                    },
                ],
            }],
            blobs,
            texts: Vec::new(),
        };
        let manifest_path = s.depot.companion_manifest_path(&cast_key);
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, bundle.encode()).unwrap();

        // Full parallel restore matches exact bytes, executable modes, and splice metadata.
        let done = s.depot.restore_companion(&cast_key, &plan).expect("parallel companion restore");
        let snap_dest = shelf.join(format!("{splice_dir_rel}/image.snap"));
        let prep_dest = shelf.join(format!("{splice_dir_rel}/image.prepared"));
        let links_dest = shelf.join(format!("{splice_dir_rel}/image.links"));
        let src_stamp_dest = shelf.join(format!("{splice_dir_rel}/image.prepared.src"));
        assert!(done.restored >= expected_files.len() + 3);
        for (rel, expected_body, expected_exec) in &expected_files {
            let path = shelf.join(rel);
            assert_eq!(std::fs::read(&path).unwrap(), *expected_body, "mismatch at {rel}");
            #[cfg(not(unix))]
            let _ = expected_exec;
            #[cfg(unix)]
            assert_eq!(
                has_exec_bit(&std::fs::symlink_metadata(&path).unwrap()),
                *expected_exec,
                "mode mismatch at {rel}"
            );
        }
        assert_eq!(std::fs::read(&snap_dest).unwrap(), snap_bytes);
        assert_eq!(std::fs::read(&prep_dest).unwrap(), prep_bytes);
        #[cfg(unix)]
        {
            assert!(has_exec_bit(&std::fs::symlink_metadata(&snap_dest).unwrap()));
            assert!(!has_exec_bit(&std::fs::symlink_metadata(&prep_dest).unwrap()));
        }
        assert!(links_dest.is_file());
        if prepared_src_stamp(&snap_dest).is_some() {
            assert!(src_stamp_dest.is_file());
        }
        let mut temps = Vec::new();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after success: {temps:?}");

        // Clear shelf and remove one source blob: restore fails closed, rolls back all
        // written files, and leaves zero `.wz~` temp files behind.
        std::fs::remove_dir_all(shelf).unwrap();
        std::fs::create_dir_all(shelf).unwrap();
        let missing_key = bundle.blobs[14].key;
        let missing_blob_path = s.depot.companion_blob_path(&missing_key);
        let saved_missing = std::fs::read(&missing_blob_path).unwrap();
        std::fs::remove_file(&missing_blob_path).unwrap();
        let err = match s.depot.restore_companion(&cast_key, &plan) {
            Ok(_) => panic!("missing companion blob must fail closed"),
            Err(err) => err,
        };
        assert!(err.contains(missing_key.as_str()), "unexpected error: {err}");
        for (rel, _, _) in &expected_files {
            assert!(!shelf.join(rel).exists(), "partial file not rolled back: {rel}");
        }
        assert!(!snap_dest.exists());
        assert!(!prep_dest.exists());
        assert!(!links_dest.exists());
        assert!(!src_stamp_dest.exists());
        temps.clear();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after rollback: {temps:?}");

        // Duplicate destination paths fall back cleanly to the serial path.
        std::fs::write(&missing_blob_path, saved_missing).unwrap();
        let mut dup_bundle = bundle;
        let dup_clone = dup_bundle.blobs[0].clone();
        dup_bundle.blobs.push(dup_clone);
        std::fs::write(&manifest_path, dup_bundle.encode()).unwrap();
        s.depot.restore_companion(&cast_key, &plan).expect("duplicate dest serial fallback");
        assert_eq!(std::fs::read(shelf.join(&expected_files[0].0)).unwrap(), expected_files[0].1);
        temps.clear();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after dup fallback: {temps:?}");
    }
}
