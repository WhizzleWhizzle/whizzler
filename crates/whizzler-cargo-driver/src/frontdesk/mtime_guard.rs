//! Cargo fingerprint guard against spoofed same-size, same-mtime edits.
//!
//! Stock Cargo's freshness check only inspects `(size, mtime)` and skips recompilation
//! when a source file is overwritten with the exact same byte length and restored
//! modification time. `hotedit` already catches this when a `HotState` exists, but builds
//! with compiler warnings, library-only builds, release builds, or builds with fast-edit
//! disabled have no `HotState`.
//!
//! This guard records workspace-local input `(InodeStamp, quiesced, sha256)` alongside
//! each unit's Cargo fingerprint directory in `<shelf>/.whizzler-delta/mtime-guard.json`,
//! and before Cargo runs removes only the affected fingerprint directory(ies) whenever a
//! same-size, same-mtime content change is detected—never mutating user source files.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use serde_json::{Value, json};
use whizzler_depot::{
    InodeStamp, ListedUnit, dep_info_inputs, digest_file, frozen_roots, has_quiesced,
    listed_units, mint_owner_dirs, swap_in_owner_note,
};
use wz_runtime::conductor::driver_contract::DELTA_DIR_NAME;

use crate::envplan::child::ConductorEnv;

const GUARD_LEAF: &str = "mtime-guard.json";
const GUARD_VERSION: u64 = 1;
const GUARD_LIMIT_BYTES: u64 = 16 << 20;
const GUARD_MAX_FILES: usize = 20_000;
const FALLBACK_DEP_SCAN_CAP: usize = 512;
const NOOP_SEAL_LEAF: &str = ".wz-noop-seal";

#[derive(Clone, Debug, PartialEq, Eq)]
struct GuardedFile {
    path: PathBuf,
    stamp: InodeStamp,
    quiesced: bool,
    sha: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GuardedUnit {
    name: String,
    pkg: String,
    fp_rel: Option<String>,
    inputs: Vec<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct MtimeGuard {
    units: Vec<GuardedUnit>,
    files: Vec<GuardedFile>,
}

impl MtimeGuard {
    fn encode(&self) -> Vec<u8> {
        let files: Vec<Value> = self
            .files
            .iter()
            .map(|f| {
                json!([
                    f.path.to_string_lossy(),
                    f.sha,
                    f.stamp.dev,
                    f.stamp.ino,
                    f.stamp.len,
                    f.stamp.mtime_ns.to_string(),
                    f.stamp.ctime_ns.to_string(),
                    f.quiesced,
                ])
            })
            .collect();
        let units: Vec<Value> = self
            .units
            .iter()
            .map(|u| json!([u.name, u.pkg, u.fp_rel, u.inputs]))
            .collect();
        json!({
            "version": GUARD_VERSION,
            "files": files,
            "units": units,
        })
        .to_string()
        .into_bytes()
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let doc: Value = serde_json::from_slice(bytes).ok()?;
        if doc.get("version")?.as_u64()? != GUARD_VERSION {
            return None;
        }
        let mut files = Vec::new();
        for row in doc.get("files")?.as_array()? {
            let path = PathBuf::from(row.get(0)?.as_str()?);
            let sha = row.get(1)?.as_str()?.to_owned();
            let stamp = InodeStamp {
                dev: row.get(2)?.as_u64()?,
                ino: row.get(3)?.as_u64()?,
                len: row.get(4)?.as_u64()?,
                mtime_ns: row.get(5)?.as_str()?.parse().ok()?,
                ctime_ns: row.get(6)?.as_str()?.parse().ok()?,
            };
            let quiesced = row.get(7)?.as_bool()?;
            files.push(GuardedFile { path, stamp, quiesced, sha });
        }
        let mut units = Vec::new();
        for row in doc.get("units")?.as_array()? {
            let name = row.get(0)?.as_str()?.to_owned();
            let pkg = row.get(1)?.as_str()?.to_owned();
            let fp_rel = match row.get(2)? {
                Value::Null => None,
                Value::String(s) => Some(s.clone()),
                _ => return None,
            };
            let mut inputs = Vec::new();
            for idx in row.get(3)?.as_array()? {
                let i = usize::try_from(idx.as_u64()?).ok()?;
                if i < files.len() {
                    inputs.push(i);
                }
            }
            units.push(GuardedUnit { name, pkg, fp_rel, inputs });
        }
        Some(Self { units, files })
    }
}

fn guard_path(shelf: &Path) -> PathBuf {
    shelf.join(DELTA_DIR_NAME).join(GUARD_LEAF)
}

fn read_capped_bytes(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() || meta.len() > limit {
        return None;
    }
    let file = fs::File::open(path).ok()?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 <= limit).then_some(bytes)
}

fn read_guard(shelf: &Path) -> Option<MtimeGuard> {
    let bytes = read_capped_bytes(&guard_path(shelf), GUARD_LIMIT_BYTES)?;
    MtimeGuard::decode(&bytes)
}

fn stamp_regular(path: &Path) -> Option<(fs::Metadata, InodeStamp)> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    let stamp = InodeStamp::at(path).ok()?;
    #[cfg(not(windows))]
    let stamp = InodeStamp::of(&meta);
    Some((meta, stamp))
}

fn canonical_or_same(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn is_safe_rel_path(rel: &str) -> bool {
    let path = Path::new(rel);
    !rel.is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
}

fn is_spoofed_file(path: &Path, expected_stamp: &InodeStamp, expected_sha: &str, quiesced: bool) -> bool {
    let Some((_, now)) = stamp_regular(path) else {
        return false;
    };
    // Cargo already detects edits whose byte length or mtime changed.
    if now.len != expected_stamp.len || now.mtime_ns != expected_stamp.mtime_ns {
        return false;
    }
    if quiesced
        && now.dev == expected_stamp.dev
        && now.ino == expected_stamp.ino
        && now.ctime_ns == expected_stamp.ctime_ns
    {
        return false;
    }
    match digest_file(path) {
        Ok((sha, len)) => len != expected_stamp.len || sha.as_str() != expected_sha,
        Err(_) => false,
    }
}

/// Invalidates Cargo `.fingerprint` / `build/<pkg>/<hash>/fingerprint` entries for any
/// local unit whose recorded inputs received a spoofed same-size, same-mtime edit.
/// Never modifies user source files.
pub(super) fn invalidate_spoofed_fingerprints(shelf: &Path) {
    if let Some(guard) = read_guard(shelf) {
        invalidate_from_guard(shelf, &guard);
        return;
    }
    invalidate_from_noop_seal_backup(shelf);
}

fn invalidate_from_guard(shelf: &Path, guard: &MtimeGuard) {
    let mut spoofed = BTreeSet::new();
    for (idx, file) in guard.files.iter().enumerate() {
        if is_spoofed_file(&file.path, &file.stamp, &file.sha, file.quiesced) {
            spoofed.insert(idx);
        }
    }
    if spoofed.is_empty() {
        return;
    }

    let mut exact_fp_rels = BTreeSet::new();
    let mut names = BTreeSet::new();
    for unit in &guard.units {
        if unit.inputs.iter().any(|idx| spoofed.contains(idx)) {
            if let Some(rel) = &unit.fp_rel {
                exact_fp_rels.insert(rel.clone());
            }
            push_name_variants(&mut names, &unit.name);
            push_name_variants(&mut names, &unit.pkg);
        }
    }

    for rel in &exact_fp_rels {
        if is_safe_rel_path(rel) {
            let fp_dir = shelf.join(rel);
            if fs::symlink_metadata(&fp_dir).is_ok_and(|m| m.is_dir()) {
                let _ = fs::remove_dir_all(&fp_dir);
            }
        }
    }
    if !names.is_empty() {
        remove_matching_cargo_fingerprints(shelf, &names);
    }
}

/// Backup path when a shelf was restored from a whole-tree cast in a fresh worktree
/// (so `.wz-noop-seal` exists before `mtime-guard.json` has been recorded locally).
fn invalidate_from_noop_seal_backup(shelf: &Path) {
    let Some(bytes) = read_capped_bytes(&shelf.join(NOOP_SEAL_LEAF), GUARD_LIMIT_BYTES) else {
        return;
    };
    let Ok(doc) = serde_json::from_slice::<Value>(&bytes) else {
        return;
    };
    let Some(inputs) = doc.get("inputs").and_then(Value::as_array) else {
        return;
    };
    let mut names = BTreeSet::new();
    for row in inputs {
        let (Some(path_s), Some(sha), Some(stamp_arr)) = (
            row.get(0).and_then(Value::as_str),
            row.get(1).and_then(Value::as_str),
            row.get(2).and_then(Value::as_array),
        ) else {
            continue;
        };
        let Some(stamp) = parse_seal_stamp(stamp_arr) else {
            continue;
        };
        let path = Path::new(path_s);
        // Conservative `quiesced = false` for backup seals so same-tick spoofs cannot slip through.
        if is_spoofed_file(path, &stamp, sha, false)
            && let Some(pkg) = nearest_package_name(path)
        {
            push_name_variants(&mut names, &pkg);
        }
    }
    if !names.is_empty() {
        remove_matching_cargo_fingerprints(shelf, &names);
    }
}

fn parse_seal_stamp(v: &[Value]) -> Option<InodeStamp> {
    Some(InodeStamp {
        dev: v.first()?.as_u64()?,
        ino: v.get(1)?.as_u64()?,
        len: v.get(2)?.as_u64()?,
        mtime_ns: v.get(3)?.as_str()?.parse().ok()?,
        ctime_ns: v.get(4)?.as_str()?.parse().ok()?,
    })
}

fn nearest_package_name(path: &Path) -> Option<String> {
    let start = if path.is_dir() { path } else { path.parent()? };
    for anc in start.ancestors() {
        let manifest = anc.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let text = fs::read_to_string(&manifest).ok()?;
        let doc = text.parse::<toml_edit::DocumentMut>().ok()?;
        if let Some(name) = doc
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())
        {
            return Some(name.to_owned());
        }
    }
    None
}

fn push_name_variants(set: &mut BTreeSet<String>, name: &str) {
    if !name.is_empty() {
        set.insert(name.to_owned());
        set.insert(name.replace('-', "_"));
        set.insert(name.replace('_', "-"));
    }
}

fn fp_dir_matches(leaf: &str, dir: &Path, names: &BTreeSet<String>) -> bool {
    if names.iter().any(|p| leaf == p || leaf.starts_with(&format!("{p}-"))) {
        return true;
    }
    let Ok(children) = fs::read_dir(dir) else {
        return false;
    };
    for child in children.flatten() {
        let Some(name) = child.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        for stem in [
            "bin-",
            "lib-",
            "test-",
            "example-",
            "dep-bin-",
            "dep-lib-",
            "dep-test-",
            "dep-example-",
        ] {
            if let Some(rest) = name.strip_prefix(stem) {
                let bare = rest.strip_suffix(".json").unwrap_or(rest);
                if names.contains(bare) {
                    return true;
                }
            }
        }
    }
    false
}

fn remove_matching_cargo_fingerprints(shelf: &Path, names: &BTreeSet<String>) {
    // Legacy Cargo `<shelf>/.fingerprint/<pkg>-<hash>/`
    let fp_root = shelf.join(".fingerprint");
    if let Ok(entries) = fs::read_dir(&fp_root) {
        for entry in entries.flatten() {
            let Some(leaf) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let path = entry.path();
            if fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) && fp_dir_matches(&leaf, &path, names) {
                let _ = fs::remove_dir_all(&path);
            }
        }
    }

    // Cargo 1.101+ `<shelf>/build/<pkg>/<hash>/fingerprint/`
    let build_root = shelf.join("build");
    if let Ok(pkgs) = fs::read_dir(&build_root) {
        for pkg in pkgs.flatten() {
            let Some(pkg_name) = pkg.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let pkg_path = pkg.path();
            if !fs::symlink_metadata(&pkg_path).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            let Ok(hashes) = fs::read_dir(&pkg_path) else {
                continue;
            };
            for hash in hashes.flatten() {
                let fp_dir = hash.path().join("fingerprint");
                if fs::symlink_metadata(&fp_dir).is_ok_and(|m| m.is_dir())
                    && fp_dir_matches(&pkg_name, &fp_dir, names)
                {
                    let _ = fs::remove_dir_all(&fp_dir);
                }
            }
        }
    }
}

struct CollectedUnit {
    name: String,
    pkg: String,
    fp_rel: Option<String>,
    input_paths: Vec<PathBuf>,
}

/// Records workspace-local input stamps and digests for local units compiled on `shelf`.
pub(super) fn record(
    shelf: &Path,
    tree_top: Option<&Path>,
    yard: &Path,
    env: &ConductorEnv,
    listing: Option<&[u8]>,
) {
    let Some(tree_top) = tree_top.filter(|p| p.is_dir()) else {
        return;
    };
    let canon_shelf = canonical_or_same(shelf);
    let canon_top = canonical_or_same(tree_top);
    let canon_yard = canonical_or_same(yard);
    let handed = env.pairs();
    let frozen = frozen_roots(&handed);

    let outside = |p: &Path| -> bool {
        if p.starts_with(yard) || p.starts_with(&canon_yard) || frozen.iter().any(|f| p.starts_with(f)) {
            return true;
        }
        let canon = canonical_or_same(p);
        canon.starts_with(yard)
            || canon.starts_with(&canon_yard)
            || frozen.iter().any(|f| canon.starts_with(f))
    };

    let collected = match listing {
        Some(bytes) => {
            collect_from_listing(bytes, shelf, &canon_shelf, tree_top, &outside)
        }
        None => {
            collect_from_shelf_dep_infos(shelf, &canon_shelf, tree_top, &canon_top, &outside)
        }
    };
    if collected.is_empty() {
        return;
    }

    let prev = read_guard(shelf).unwrap_or_default();
    let mut prev_files: HashMap<PathBuf, GuardedFile> =
        prev.files.iter().cloned().map(|f| (f.path.clone(), f)).collect();

    // Merge previous units whose fingerprint dirs still exist unless superseded by `collected`.
    let mut merged: BTreeMap<(Option<String>, String, String), Vec<PathBuf>> = BTreeMap::new();
    for u in &prev.units {
        let still_exists = match &u.fp_rel {
            Some(rel) if is_safe_rel_path(rel) => shelf.join(rel).is_dir(),
            Some(_) => false,
            None => true,
        };
        if !still_exists {
            continue;
        }
        let paths: Vec<PathBuf> = u
            .inputs
            .iter()
            .filter_map(|&idx| prev.files.get(idx).map(|f| f.path.clone()))
            .collect();
        if !paths.is_empty() {
            merged.insert((u.fp_rel.clone(), u.name.clone(), u.pkg.clone()), paths);
        }
    }
    for u in collected {
        merged.insert((u.fp_rel, u.name, u.pkg), u.input_paths);
    }

    let now = SystemTime::now();
    let mut files: Vec<GuardedFile> = Vec::new();
    let mut file_idx: HashMap<PathBuf, usize> = HashMap::new();
    let mut units: Vec<GuardedUnit> = Vec::with_capacity(merged.len());

    for ((fp_rel, name, pkg), paths) in merged {
        let mut inputs = Vec::new();
        for path in paths {
            let idx = match file_idx.get(&path) {
                Some(&i) => i,
                None => {
                    if files.len() >= GUARD_MAX_FILES {
                        return;
                    }
                    let Some((meta, stamp)) = stamp_regular(&path) else {
                        continue;
                    };
                    let quiesced = has_quiesced(&meta, now);
                    let sha = if let Some(old) = prev_files.get(&path)
                        && old.quiesced
                        && old.stamp == stamp
                    {
                        old.sha.clone()
                    } else if quiesced {
                        let Ok((digest, len)) = crate::rustcwrap::depot_route::digest_file_process_memoized(&path) else {
                            continue;
                        };
                        if len != stamp.len {
                            continue;
                        }
                        digest.as_str().to_owned()
                    } else {
                        let Ok((digest, len)) = digest_file(&path) else {
                            continue;
                        };
                        if len != stamp.len {
                            continue;
                        }
                        digest.as_str().to_owned()
                    };
                    let entry = GuardedFile { path: path.clone(), stamp, quiesced, sha };
                    prev_files.insert(path.clone(), entry.clone());
                    let i = files.len();
                    files.push(entry);
                    file_idx.insert(path, i);
                    i
                }
            };
            inputs.push(idx);
        }
        inputs.sort_unstable();
        inputs.dedup();
        if !inputs.is_empty() {
            units.push(GuardedUnit { name, pkg, fp_rel, inputs });
        }
    }

    if units.is_empty() || files.is_empty() {
        return;
    }
    let guard = MtimeGuard { units, files };
    let encoded = guard.encode();
    if encoded.len() as u64 > GUARD_LIMIT_BYTES {
        return;
    }
    let path = guard_path(shelf);
    if let Some(dir) = path.parent()
        && mint_owner_dirs(dir).is_ok()
    {
        let _ = swap_in_owner_note(&path, &encoded);
    }
}

fn collect_from_listing(
    listing: &[u8],
    shelf: &Path,
    canon_shelf: &Path,
    tree_top: &Path,
    outside: &dyn Fn(&Path) -> bool,
) -> Vec<CollectedUnit> {
    let mut out = Vec::new();
    let mut pkg_names: HashMap<PathBuf, Option<String>> = HashMap::new();
    for unit in listed_units(listing) {
        if !unit.local {
            continue;
        }
        let dep_info = find_unit_dep_info(&unit);
        let fp_rel = find_unit_fp_rel(&unit, dep_info.as_deref(), shelf, canon_shelf);
        let mut input_paths = Vec::new();
        if let Some(dep) = dep_info
            && let Ok(given_list) = dep_info_inputs(&dep)
        {
            for given in given_list {
                let p = tree_top.join(given);
                if !outside(&p) {
                    input_paths.push(p);
                }
            }
        }
        let pkg_manifest = unit.package_dir.join("Cargo.toml");
        if pkg_manifest.is_file() && !outside(&pkg_manifest) {
            input_paths.push(pkg_manifest);
        }
        let ws_manifest = tree_top.join("Cargo.toml");
        if ws_manifest.is_file() && !outside(&ws_manifest) {
            input_paths.push(ws_manifest);
        }
        if input_paths.is_empty() {
            continue;
        }
        let pkg = pkg_names
            .entry(unit.package_dir.clone())
            .or_insert_with(|| nearest_package_name(&unit.package_dir))
            .clone()
            .unwrap_or_else(|| unit.name.clone());
        out.push(CollectedUnit { name: unit.name, pkg, fp_rel, input_paths });
    }
    out
}

fn find_unit_dep_info(unit: &ListedUnit) -> Option<PathBuf> {
    if let Some(dep) = unit.dep_info.as_ref().filter(|p| p.is_file()) {
        return Some(dep.clone());
    }
    for artifact in unit.filenames.iter().chain(unit.executable.iter()) {
        let direct = artifact.with_extension("d");
        if direct.is_file() {
            return Some(direct);
        }
        if let Some(parent) = artifact.parent()
            && parent.file_name().is_some_and(|n| n == "out")
            && let Ok(entries) = fs::read_dir(parent)
        {
            let stem = unit.name.replace('-', "_");
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "d")
                    && let Some(leaf) = p.file_stem().and_then(|s| s.to_str())
                    && (leaf == stem
                        || leaf == unit.name
                        || leaf.starts_with(&format!("lib{stem}"))
                        || leaf.starts_with(&format!("{stem}-")))
                {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn find_unit_fp_rel(
    unit: &ListedUnit,
    dep_info: Option<&Path>,
    shelf: &Path,
    canon_shelf: &Path,
) -> Option<String> {
    for candidate in dep_info
        .into_iter()
        .chain(unit.filenames.iter().map(PathBuf::as_path))
        .chain(unit.executable.iter().map(PathBuf::as_path))
    {
        if let Some(rel) = fp_rel_from_out_path(candidate, shelf, canon_shelf) {
            return Some(rel);
        }
    }
    None
}

fn fp_rel_from_out_path(path: &Path, shelf: &Path, canon_shelf: &Path) -> Option<String> {
    let out_dir = path.parent()?;
    if out_dir.file_name()? != "out" {
        return None;
    }
    let unit_dir = out_dir.parent()?;
    let fp_dir = unit_dir.join("fingerprint");
    if !fp_dir.is_dir() {
        return None;
    }
    let rel = fp_dir
        .strip_prefix(shelf)
        .map(Path::to_path_buf)
        .ok()
        .or_else(|| canonical_or_same(&fp_dir).strip_prefix(canon_shelf).ok().map(Path::to_path_buf))?;
    let rel_str = rel.to_str()?.replace('\\', "/");
    is_safe_rel_path(&rel_str).then_some(rel_str)
}

fn collect_from_shelf_dep_infos(
    shelf: &Path,
    canon_shelf: &Path,
    tree_top: &Path,
    canon_top: &Path,
    outside: &dyn Fn(&Path) -> bool,
) -> Vec<CollectedUnit> {
    let mut dep_files: Vec<(String, PathBuf, Option<String>)> = Vec::new();
    // Cargo 1.101+ `<shelf>/build/<pkg>/<hash>/out/*.d`
    let build_root = shelf.join("build");
    if let Ok(pkgs) = fs::read_dir(&build_root) {
        for pkg in pkgs.flatten() {
            if dep_files.len() >= FALLBACK_DEP_SCAN_CAP {
                break;
            }
            let Some(pkg_name) = pkg.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Ok(hashes) = fs::read_dir(pkg.path()) else {
                continue;
            };
            for hash in hashes.flatten() {
                let out_dir = hash.path().join("out");
                let Ok(entries) = fs::read_dir(&out_dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "d") {
                        let fp_rel = fp_rel_from_out_path(&p, shelf, canon_shelf);
                        dep_files.push((pkg_name.clone(), p, fp_rel));
                        if dep_files.len() >= FALLBACK_DEP_SCAN_CAP {
                            break;
                        }
                    }
                }
            }
        }
    }
    // Legacy `<shelf>/deps/*.d` and `<shelf>/*.d`
    for dir in [shelf.join("deps"), shelf.to_path_buf()] {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if dep_files.len() >= FALLBACK_DEP_SCAN_CAP {
                break;
            }
            let p = entry.path();
            if p.extension().is_some_and(|e| e == "d") {
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .trim_start_matches("lib")
                    .split('-')
                    .next()
                    .unwrap_or_default()
                    .to_owned();
                if !stem.is_empty() {
                    dep_files.push((stem, p, None));
                }
            }
        }
    }

    let mut out = Vec::new();
    for (pkg, dep_path, fp_rel) in dep_files {
        let Ok(given_list) = dep_info_inputs(&dep_path) else {
            continue;
        };
        let mut input_paths = Vec::new();
        for given in given_list {
            let p = tree_top.join(given);
            if outside(&p) {
                continue;
            }
            if p.starts_with(tree_top) || canonical_or_same(&p).starts_with(canon_top) {
                input_paths.push(p);
            }
        }
        if input_paths.is_empty() {
            continue;
        }
        let name = dep_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&pkg)
            .trim_start_matches("lib")
            .split('-')
            .next()
            .unwrap_or(&pkg)
            .to_owned();
        out.push(CollectedUnit { name, pkg, fp_rel, input_paths });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn write_spoofed_same_size_mtime(path: &Path, new_bytes: &[u8]) -> SystemTime {
        let orig_mtime = fs::metadata(path).unwrap().modified().unwrap();
        let orig_len = fs::metadata(path).unwrap().len();
        assert_eq!(new_bytes.len() as u64, orig_len, "spoofed edit must keep byte length");
        std::thread::sleep(Duration::from_millis(25));
        fs::write(path, new_bytes).unwrap();
        fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        assert_eq!(fs::metadata(path).unwrap().modified().unwrap(), orig_mtime);
        orig_mtime
    }

    #[test]
    fn guard_invalidates_both_legacy_and_cargo_1101_fingerprints_on_spoofed_edit_and_revert() {
        let root = crate::chores::burrow::scratch_den("mtime-guard-unit");
        let ws = root.join("ws");
        let shelf = ws.join("target/debug");
        let src_dir = ws.join("app/src");
        let fp_legacy = shelf.join(".fingerprint/app-aaaa");
        let fp_other = shelf.join(".fingerprint/serde-bbbb");
        let unit_dir = shelf.join("build/app/deadbeef");
        let fp_modern = unit_dir.join("fingerprint");
        let out_dir = unit_dir.join("out");
        for d in [&src_dir, &fp_legacy, &fp_other, &fp_modern, &out_dir] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"app\"]\n").unwrap();
        fs::write(ws.join("app/Cargo.toml"), "[package]\nname = \"app\"\nversion = \"0.1.0\"\n").unwrap();
        let helpers = src_dir.join("helpers.rs");
        fs::write(&helpers, b"pub fn val() -> i64 { 1000 }\n").unwrap();
        fs::write(
            out_dir.join("app.d"),
            format!("{}: {}\n", out_dir.join("app").display(), helpers.display()),
        )
        .unwrap();

        let env = ConductorEnv::default();
        record(&shelf, Some(&ws), &ws.join("target"), &env, None);
        assert!(guard_path(&shelf).is_file());

        // No edit -> fingerprints stay untouched.
        invalidate_spoofed_fingerprints(&shelf);
        assert!(fp_legacy.is_dir() && fp_modern.is_dir() && fp_other.is_dir());

        // Same-size, same-mtime edit -> only `app`'s fingerprints are removed, user mtime preserved.
        let orig_mtime = write_spoofed_same_size_mtime(&helpers, b"pub fn val() -> i64 { 2000 }\n");
        invalidate_spoofed_fingerprints(&shelf);
        assert!(!fp_legacy.exists(), "legacy fingerprint must be invalidated");
        assert!(!fp_modern.exists(), "Cargo 1.101+ fingerprint must be invalidated");
        assert!(fp_other.is_dir(), "unrelated dependency fingerprint must stay intact");
        assert_eq!(fs::metadata(&helpers).unwrap().modified().unwrap(), orig_mtime);

        // Recreate fingerprints + re-record after rebuild, then spoof-revert back to `1000`.
        fs::create_dir_all(&fp_legacy).unwrap();
        fs::create_dir_all(&fp_modern).unwrap();
        record(&shelf, Some(&ws), &ws.join("target"), &env, None);
        write_spoofed_same_size_mtime(&helpers, b"pub fn val() -> i64 { 1000 }\n");
        invalidate_spoofed_fingerprints(&shelf);
        assert!(!fp_legacy.exists() && !fp_modern.exists() && fp_other.is_dir());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn noop_seal_backup_invalidates_fingerprint_when_guard_is_absent() {
        let root = crate::chores::burrow::scratch_den("mtime-guard-seal");
        let ws = root.join("ws");
        let shelf = ws.join("target/debug");
        let src = ws.join("app/src/lib.rs");
        let fp_app = shelf.join("build/app/1234/fingerprint");
        let fp_other = shelf.join("build/other/5678/fingerprint");
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        fs::create_dir_all(&fp_app).unwrap();
        fs::create_dir_all(&fp_other).unwrap();
        fs::write(ws.join("app/Cargo.toml"), "[package]\nname = \"app\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(&src, b"pub fn x() -> i64 { 1000 }\n").unwrap();
        let (_, stamp) = stamp_regular(&src).unwrap();
        let (sha, _) = digest_file(&src).unwrap();
        let seal = json!({
            "wz_noop_seal": 1,
            "inputs": [[
                src.to_string_lossy(),
                sha.as_str(),
                [stamp.dev, stamp.ino, stamp.len, stamp.mtime_ns.to_string(), stamp.ctime_ns.to_string()]
            ]]
        });
        fs::write(shelf.join(NOOP_SEAL_LEAF), seal.to_string()).unwrap();

        write_spoofed_same_size_mtime(&src, b"pub fn x() -> i64 { 2000 }\n");
        invalidate_spoofed_fingerprints(&shelf);
        assert!(!fp_app.exists(), "backup seal must invalidate spoofed package fingerprint");
        assert!(fp_other.is_dir(), "unrelated package fingerprint must remain");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn safe_rel_path_rejects_traversal() {
        assert!(is_safe_rel_path("build/app/abcd/fingerprint"));
        assert!(!is_safe_rel_path(""));
        assert!(!is_safe_rel_path("../escape"));
        assert!(!is_safe_rel_path("/abs/path"));
        assert!(!is_safe_rel_path("build/../../escape"));
    }
}
