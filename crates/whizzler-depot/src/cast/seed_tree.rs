//! Portable Cargo 1.101+ third-party `build/` dependency seed tree and standalone
//! recipe refresh helpers for cross-worktree dirty seeding and dirty-overlay casts.
//!
//! Only pure external dependency units (whose `.d` inputs lie strictly outside the
//! checkout/workspace, or inside a captured `custom-build` `out/` directory) and whose
//! outputs/fingerprints contain zero checkout/target path needles are captured.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, Read as _};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

use serde_json::{json, Value};

use super::codec::{leaf_is_safe, BUILD_DIR, OUT_DIR};
use super::companion::{
    dir_logical_size_capped, file_contains_needles, is_trim_paths_sidecar, swap_dir_into_place,
    tree_contains_needles, TreeMtimesUnit, DELTA_DIR, UNIT_FLAG_HAS_FP_LEAVES,
    UNIT_FLAG_HAS_OUT_LEAVES,
};
use super::{CaptureScene, CastPlan};
#[cfg(target_os = "linux")]
use crate::cow::{bytecopy_into, frozen_exec_leaf, hardlink_deps_enabled, readonly_dep_leaf};
use crate::cow::{
    clone_dir_or_fail, clones_switched_off, duplicate_into, reflink_or_fail, supports_dir_cow_pair,
};
#[cfg(target_os = "linux")]
use crate::fsguard::{chmod_path, straddles_devices};
use crate::fsguard::{
    artifact_stamp_if_file, erase_path, has_exec_bit, next_seq, open_unfollowed, swap_in_owner_note,
};

pub(super) const BUILD_DEPS_SUBDIR: &str = "build-deps";
pub(super) const UNIT_KIND_BUILD_DEP: u8 = 3;
const SEED_META_LEAF: &str = "seed-meta.json";
/// Logical cap for portable third-party `build/` dependency trees (1 GiB logical;
/// 0 extra disk blocks on APFS / Btrfs / XFS CoW or Linux ext4 hard-links).
pub(super) const BUILD_DEPS_CAP_BYTES: u64 = 1024 << 20;
const DEP_INFO_READ_CAP: u64 = 8 << 20;
const STAGE_PARALLEL_FROM: usize = 8;
const STAGE_MAX_THREADS: usize = 8;

/// True when `src` and `dst` can stage/restore portable companion trees either via
/// directory CoW cloning (APFS / Btrfs / XFS / ReFS) or via same-device Linux
/// read-only hard-linking + tiny fingerprint copies.
pub(super) fn supports_seed_tree_pair(src: &Path, dst: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        supports_dir_cow_pair(src, dst)
            || (!clones_switched_off() && hardlink_deps_enabled() && !straddles_devices(src, dst))
    }
    #[cfg(not(target_os = "linux"))]
    {
        supports_dir_cow_pair(src, dst)
    }
}

/// Clones `src` directory tree to new `dst` via `clone_dir_or_fail` when directory CoW is
/// available, or via same-device Linux hard-links (for immutable `.rlib`/`.rmeta`/`.a`/`.so`
/// outputs when `hardlink_outputs` is true) + byte copies for small metadata/fingerprint files.
pub(super) fn clone_or_link_dir(src: &Path, dst: &Path, hardlink_outputs: bool) -> io::Result<()> {
    if supports_dir_cow_pair(src, dst) {
        return clone_dir_or_fail(src, dst);
    }
    #[cfg(target_os = "linux")]
    {
        if clones_switched_off() || !hardlink_deps_enabled() || straddles_devices(src, dst) {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "seed tree link unsupported"));
        }
        let res = link_tree_linux(src, dst, hardlink_outputs);
        if res.is_err() {
            let _ = erase_path(dst);
        }
        res
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = hardlink_outputs;
        Err(io::Error::new(io::ErrorKind::Unsupported, "directory CoW cloning is not supported"))
    }
}

#[cfg(target_os = "linux")]
fn link_tree_linux(src: &Path, dst: &Path, hardlink_outputs: bool) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(src)?;
    if !meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    std::fs::create_dir(dst)?;
    let mut stack = vec![(src.to_path_buf(), dst.to_path_buf())];
    let mut files: Vec<(PathBuf, PathBuf, bool)> = Vec::new();
    while let Some((cur_src, cur_dst)) = stack.pop() {
        for entry in std::fs::read_dir(&cur_src)? {
            let entry = entry?;
            let sp = entry.path();
            let dp = cur_dst.join(entry.file_name());
            let m = std::fs::symlink_metadata(&sp)?;
            if m.file_type().is_symlink() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "symlink in seed tree"));
            }
            if m.is_dir() {
                std::fs::create_dir(&dp)?;
                stack.push((sp, dp));
            } else if m.is_file() {
                let leaf = entry.file_name();
                let exec = has_exec_bit(&m);
                let linkable = hardlink_outputs
                    && (readonly_dep_leaf(&leaf) || (exec && frozen_exec_leaf(&leaf)));
                files.push((sp, dp, linkable));
            }
        }
    }
    let place = |(sp, dp, linkable): &(PathBuf, PathBuf, bool)| -> io::Result<()> {
        if *linkable && std::fs::hard_link(sp, dp).is_ok() {
            return Ok(());
        }
        bytecopy_into(sp, dp).map(|_| ())
    };
    if files.len() < 16 {
        for item in &files {
            place(item)?;
        }
        return Ok(());
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(STAGE_MAX_THREADS)
        .min(files.len());
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<io::Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = files.get(i) else { break };
                    if let Err(e) = place(item) {
                        failed.store(true, Ordering::Relaxed);
                        if let Ok(mut slot) = first_err.lock()
                            && slot.is_none()
                        {
                            *slot = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().ok().flatten() {
        return Err(err);
    }
    if failed.load(Ordering::Relaxed) {
        return Err(io::Error::other("seed tree worker failed"));
    }
    Ok(())
}

/// Stages a single third-party `out/` artifact into `staging/build-deps/<pkg>/<hash>/out/`.
/// Uses CoW reflink where supported; on Linux non-CoW same-device filesystems hard-links
/// immutable `.rlib`/`.rmeta`/`.a`/`.so` files (setting read-only mode so nothing mutates
/// through the shared inode), falling back to a byte copy.
pub(super) fn stage_dep_artifact(src: &Path, dst: &Path, executable: bool) -> io::Result<()> {
    if !clones_switched_off() {
        match reflink_or_fail(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
            Err(_) => {}
        }
    }
    #[cfg(target_os = "linux")]
    if !clones_switched_off()
        && hardlink_deps_enabled()
        && !straddles_devices(src, dst)
        && let Some(leaf) = src.file_name()
        && (readonly_dep_leaf(leaf) || (executable && frozen_exec_leaf(leaf)))
        && std::fs::hard_link(src, dst).is_ok()
    {
        let _ = chmod_path(dst, if executable { 0o555 } else { 0o444 });
        return Ok(());
    }
    let _ = executable;
    duplicate_into(src, dst).map(|_| ())
}

pub(super) struct BuildDepUnit {
    pub(super) pkg: String,
    pub(super) hash: String,
    pub(super) fp_dir: PathBuf,
    pub(super) fp_leaves: Option<Vec<String>>,
    pub(super) out_files: Vec<(String, PathBuf, bool)>,
    pub(super) ws_inputs: Vec<String>,
}

/// Collects `(dev, ino)` pairs of primary shelf artifacts so `collect_build_dep_unit`
/// never captures the primary crate's own `build/<pkg>/<hash>/out` into `build-deps/`.
pub(super) fn primary_artifact_inodes(shelf: &Path, covered_rels: &BTreeSet<String>) -> HashSet<(u64, u64)> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut out = HashSet::new();
    #[cfg(unix)]
    for rel in covered_rels {
        if let Ok(meta) = std::fs::symlink_metadata(shelf.join(rel))
            && meta.is_file()
        {
            out.insert((meta.dev(), meta.ino()));
        }
    }
    #[cfg(not(unix))]
    let _ = (shelf, covered_rels);
    out
}

fn ws_rel_is_safe(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.ends_with('/')
        && !rel.contains(['\\', '\0'])
        && rel
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != ".." && !seg.eq_ignore_ascii_case(".git"))
}

/// Returns `true` when `out_dir` has at least one `.d` file and every recorded input
/// is an absolute path outside `checkout_top`, `tree_top`, and `yard` (proving the
/// compiled build script belongs to a third-party external crate, not a workspace member).
pub(super) fn build_script_is_pure_external(out_dir: &Path, scene: &CaptureScene) -> bool {
    let Ok(entries) = std::fs::read_dir(out_dir) else { return false };
    let workspace_roots = [scene.checkout_top.as_path(), scene.tree_top.as_path()];
    let mut saw_dep = false;
    for entry in entries.flatten() {
        let Some(leaf) = entry.file_name().to_str().map(str::to_string) else { continue };
        if !leaf.ends_with(".d") {
            continue;
        }
        let Ok(mut f) = open_unfollowed(&entry.path()) else { return false };
        let mut raw = Vec::new();
        if f.by_ref().take(DEP_INFO_READ_CAP + 1).read_to_end(&mut raw).is_err()
            || raw.len() as u64 > DEP_INFO_READ_CAP
        {
            return false;
        }
        let Ok(text) = std::str::from_utf8(&raw) else { return false };
        let Some(inputs) = parse_depinfo_inputs(text) else { return false };
        saw_dep = true;
        for input in inputs {
            let p = Path::new(&input);
            if !p.is_absolute() || path_within_any(p, &workspace_roots) || p.starts_with(&scene.yard) {
                return false;
            }
        }
    }
    saw_dep
}

/// Splits the first Makefile dep-info rule (`target: dep1 dep2 ...`) into unescaped paths.
fn parse_depinfo_inputs(text: &str) -> Option<Vec<String>> {
    let first = text
        .lines()
        .find(|line| !line.trim().is_empty() && !line.starts_with('#'))?;
    let bytes = first.as_bytes();
    let mut colon = None;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            continue;
        }
        if b == b':' && matches!(bytes.get(idx + 1), None | Some(b' ')) {
            colon = Some(idx);
            break;
        }
    }
    let deps_str = first.get(colon? + 1..)?;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = deps_str.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some(' ') => cur.push(' '),
                Some('\\') => cur.push('\\'),
                Some(other) => {
                    cur.push('\\');
                    cur.push(other);
                }
                None => cur.push('\\'),
            },
            ' ' | '\t' | '\r' | '\n' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            other => cur.push(other),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    (!out.is_empty()).then_some(out)
}

fn path_within_any(path: &Path, roots: &[&Path]) -> bool {
    roots.iter().any(|root| !root.as_os_str().is_empty() && path.starts_with(root))
}

/// Validates that `out_dir`'s `.d` file proves this `build/<pkg>/<hash>/` unit is either
/// a pure external third-party dependency or a clean workspace-member dependency (non-primary)
/// whose outputs/fingerprints contain zero path needles (skipping `.d`, `*.trim-paths.json`,
/// and needle-bearing `.wzid` sidecars). Workspace inputs are recorded in `ws_inputs` so
/// dirty worktrees scrub or refuse stale workspace dependencies fail-closed.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_build_dep_unit(
    pkg: &str,
    hash: &str,
    fp_dir: &Path,
    out_dir: &Path,
    fp_leaves: Option<Vec<String>>,
    scene: &CaptureScene,
    is_portable: bool,
    path_needles: &[Vec<u8>],
    captured_customs: &HashSet<(String, String)>,
    covered_rels: &BTreeSet<String>,
    primary_inodes: &HashSet<(u64, u64)>,
    remaining_fp_budget: &mut u64,
    remaining_out_budget: &mut u64,
) -> Option<BuildDepUnit> {
    if !std::fs::symlink_metadata(out_dir).is_ok_and(|m| m.is_dir()) {
        return None;
    }
    let fp_bytes = dir_logical_size_capped(fp_dir, *remaining_fp_budget)?;
    if is_portable && tree_contains_needles(fp_dir, path_needles) {
        return None;
    }
    let entries = std::fs::read_dir(out_dir).ok()?;
    let mut dep_files: Vec<PathBuf> = Vec::new();
    let mut out_files: Vec<(String, PathBuf, bool)> = Vec::new();
    let mut out_bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let leaf = entry.file_name().to_str()?.to_string();
        if !leaf_is_safe(&leaf) {
            return None;
        }
        if leaf.ends_with(".d") {
            dep_files.push(path);
            continue;
        }
        if is_trim_paths_sidecar(&leaf) {
            continue;
        }
        if covered_rels.contains(&format!("{BUILD_DIR}/{pkg}/{hash}/{OUT_DIR}/{leaf}")) {
            return None;
        }
        #[cfg(unix)]
        if primary_inodes.contains(&(meta.dev(), meta.ino())) {
            return None;
        }
        #[cfg(not(unix))]
        let _ = primary_inodes;
        if leaf.ends_with(".wzid") && is_portable && file_contains_needles(&path, path_needles) {
            continue;
        }
        out_bytes = out_bytes.checked_add(meta.len())?;
        if out_bytes > *remaining_out_budget {
            return None;
        }
        if is_portable && file_contains_needles(&path, path_needles) {
            return None;
        }
        let exec = if cfg!(unix) { has_exec_bit(&meta) } else { false };
        out_files.push((leaf, path, exec));
    }
    if dep_files.is_empty() || out_files.is_empty() {
        return None;
    }
    let shelf_build = scene.shelf.join(BUILD_DIR);
    let mut ws_inputs = BTreeSet::new();
    for dep_path in &dep_files {
        let mut f = open_unfollowed(dep_path).ok()?;
        let mut raw = Vec::new();
        f.by_ref().take(DEP_INFO_READ_CAP + 1).read_to_end(&mut raw).ok()?;
        if raw.len() as u64 > DEP_INFO_READ_CAP {
            return None;
        }
        let text = std::str::from_utf8(&raw).ok()?;
        let inputs = parse_depinfo_inputs(text)?;
        for input in inputs {
            let p = Path::new(&input);
            if p.is_absolute() {
                if let Ok(rel) = p.strip_prefix(&shelf_build) {
                    let mut comps = rel.components();
                    let p_pkg = comps.next().and_then(|c| c.as_os_str().to_str())?;
                    let p_hash = comps.next().and_then(|c| c.as_os_str().to_str())?;
                    let p_out = comps.next().and_then(|c| c.as_os_str().to_str())?;
                    if p_out != OUT_DIR
                        || !captured_customs.contains(&(p_pkg.to_string(), p_hash.to_string()))
                    {
                        return None;
                    }
                    continue;
                }
                if p.starts_with(&scene.yard) {
                    return None;
                }
                if let Ok(rel_p) = p.strip_prefix(&scene.checkout_top) {
                    let rel = rel_p.to_str()?.replace('\\', "/");
                    if !ws_rel_is_safe(&rel)
                        || !std::fs::symlink_metadata(p)
                            .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
                    {
                        return None;
                    }
                    ws_inputs.insert(rel);
                    continue;
                }
                if !scene.tree_top.as_os_str().is_empty() && p.starts_with(&scene.tree_top) {
                    return None;
                }
            } else {
                let norm = input.replace('\\', "/");
                let rel = norm.strip_prefix("./").unwrap_or(&norm);
                if !ws_rel_is_safe(rel) {
                    return None;
                }
                let abs = scene.checkout_top.join(rel);
                if abs.starts_with(&scene.yard)
                    || !std::fs::symlink_metadata(&abs)
                        .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
                {
                    return None;
                }
                ws_inputs.insert(rel.to_string());
            }
        }
    }
    *remaining_fp_budget = remaining_fp_budget.saturating_sub(fp_bytes);
    *remaining_out_budget = remaining_out_budget.saturating_sub(out_bytes);
    out_files.sort_by(|a, b| a.0.cmp(&b.0));
    Some(BuildDepUnit {
        pkg: pkg.to_string(),
        hash: hash.to_string(),
        fp_dir: fp_dir.to_path_buf(),
        fp_leaves,
        out_files,
        ws_inputs: ws_inputs.into_iter().collect(),
    })
}

/// Stages all verified external `build/<pkg>/<hash>/{out,fingerprint}` units into
/// `<staging>/build-deps/<pkg>/<hash>/` in parallel and appends their manifest entries.
pub(super) fn stage_build_deps(
    staging: &Path,
    units: Vec<BuildDepUnit>,
    manifest_units: &mut Vec<TreeMtimesUnit>,
) -> bool {
    if units.is_empty() {
        return false;
    }
    let deps_root = staging.join(BUILD_DEPS_SUBDIR);
    if std::fs::create_dir_all(&deps_root).is_err() {
        return false;
    }
    // Pre-create unique `<pkg>` parent dirs once to avoid concurrent `create_dir_all` races.
    let mut pkgs: BTreeSet<&str> = BTreeSet::new();
    for u in &units {
        pkgs.insert(u.pkg.as_str());
    }
    for pkg in pkgs {
        if std::fs::create_dir_all(deps_root.join(pkg)).is_err() {
            return false;
        }
    }
    let stage_one = |u: &BuildDepUnit| -> Option<TreeMtimesUnit> {
        let unit_dir = deps_root.join(&u.pkg).join(&u.hash);
        let staged_out = unit_dir.join(OUT_DIR);
        let ok = (|| -> io::Result<()> {
            std::fs::create_dir_all(&staged_out)?;
            for (leaf, src, exec) in &u.out_files {
                stage_dep_artifact(src, &staged_out.join(leaf), *exec)?;
            }
            clone_or_link_dir(&u.fp_dir, &unit_dir.join("fingerprint"), false)?;
            Ok(())
        })();
        if ok.is_err() {
            let _ = erase_path(&unit_dir);
            return None;
        }
        let mut flags = UNIT_FLAG_HAS_OUT_LEAVES;
        if u.fp_leaves.is_some() {
            flags |= UNIT_FLAG_HAS_FP_LEAVES;
        }
        let out_leaves = u.out_files.iter().map(|(leaf, _, _)| leaf.clone()).collect();
        Some(TreeMtimesUnit {
            kind: UNIT_KIND_BUILD_DEP,
            pkg: u.pkg.clone(),
            hash: u.hash.clone(),
            flags,
            fp_leaves: u.fp_leaves.clone(),
            out_leaves: Some(out_leaves),
        })
    };

    let results: Vec<Option<TreeMtimesUnit>> = if units.len() < STAGE_PARALLEL_FROM {
        units.iter().map(stage_one).collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(STAGE_MAX_THREADS)
            .min(units.len());
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<TreeMtimesUnit>>> =
            (0..units.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(u) = units.get(i) else { break };
                    let res = stage_one(u);
                    *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = res;
                });
            }
        });
        slots.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
    };
    let mut staged = 0usize;
    for item in results.into_iter().flatten() {
        manifest_units.push(item);
        staged += 1;
    }
    staged > 0
}

pub(super) struct RestoredBuildDeps {
    pub(super) restored: usize,
    pub(super) mtime_targets: Vec<PathBuf>,
    /// On non-CoW filesystems (Linux `ext4` hard-links), `build-deps` `out/*` files keep
    /// their original cold-build mtime so shared inodes are never mutated. Clamping each
    /// package's `BuildScript` / `CustomBuild` timestamps to `<= pkg_min_out_mtime[pkg]`
    /// preserves `T(build-dep) <= T(script/custom) <= T(pkg lib)` across the entire DAG.
    pub(super) pkg_min_out_mtime: HashMap<String, SystemTime>,
    pub(super) oldest_unmodified_out_mtime: Option<SystemTime>,
}

pub(super) type DepCandidate = (String, String, PathBuf, PathBuf, Option<Vec<String>>);
pub(super) type DepManifestUnit = (String, String, Option<Vec<String>>, Option<Vec<String>>);
pub(super) type DepUnitRef<'a> = (&'a str, &'a str, Option<&'a [String]>, Option<&'a [String]>);

/// Restores `<tree_dir>/build-deps` into `<shelf>/build`:
/// - On a cold shelf (`<shelf>/build` absent): ONE single `clonefile(2)` syscall on macOS
///   APFS (or parallel hard-link + copy on Linux) clones the entire third-party `build/` tree.
/// - On a warm shelf (`<shelf>/build` already present, e.g. `revert`): only restores units
///   whose `fingerprint/` is missing, keeping warm restores at zero overhead.
pub(super) fn restore_build_deps(
    tree_dir: &Path,
    shelf: &Path,
    dep_units: &[DepUnitRef<'_>],
    pid: u32,
) -> RestoredBuildDeps {
    let empty = RestoredBuildDeps {
        restored: 0,
        mtime_targets: Vec::new(),
        pkg_min_out_mtime: HashMap::new(),
        oldest_unmodified_out_mtime: None,
    };
    let src_deps = tree_dir.join(BUILD_DEPS_SUBDIR);
    if !std::fs::symlink_metadata(&src_deps).is_ok_and(|m| m.is_dir()) {
        return empty;
    }
    let dst_build = shelf.join(BUILD_DIR);
    let cow_native = supports_dir_cow_pair(&src_deps, shelf);
    let mut mtime_targets = Vec::new();
    let mut pkg_min_out: HashMap<String, SystemTime> = HashMap::new();
    let mut oldest_out: Option<SystemTime> = None;
    if std::fs::symlink_metadata(&dst_build).is_err() {
        let temp = shelf.join(format!(".build.wz~{pid}.{}", next_seq()));
        if clone_or_link_dir(&src_deps, &temp, true).is_err() {
            let _ = erase_path(&temp);
            return empty;
        }
        if swap_dir_into_place(&temp, &dst_build).is_err() {
            let _ = erase_path(&temp);
            return empty;
        }
        collect_dep_mtime_targets(
            &dst_build,
            dep_units,
            cow_native,
            &mut mtime_targets,
            &mut pkg_min_out,
            &mut oldest_out,
        );
        let restored = dep_units.len().max(1);
        return RestoredBuildDeps {
            restored,
            mtime_targets,
            pkg_min_out_mtime: pkg_min_out,
            oldest_unmodified_out_mtime: oldest_out,
        };
    }
    // Warm shelf: only fill in missing `<pkg>/<hash>` units so `revert` stays fast.
    if !std::fs::symlink_metadata(&dst_build).is_ok_and(|m| m.is_dir()) {
        return empty;
    }
    let mut missing: Vec<DepUnitRef<'_>> = Vec::new();
    for &unit in dep_units {
        let dst_fp = dst_build.join(unit.0).join(unit.1).join("fingerprint");
        if !std::fs::symlink_metadata(&dst_fp).is_ok_and(|m| m.is_dir()) {
            missing.push(unit);
        }
    }
    if missing.is_empty() {
        return empty;
    }
    let mut restored = 0usize;
    for &(pkg, hash, fp_leaves, out_leaves) in &missing {
        let src_unit = src_deps.join(pkg).join(hash);
        let dst_pkg = dst_build.join(pkg);
        if std::fs::create_dir_all(&dst_pkg).is_err() {
            continue;
        }
        let dst_unit = dst_pkg.join(hash);
        let temp = dst_pkg.join(format!(".{hash}.wz~{pid}.{}", next_seq()));
        if clone_or_link_dir(&src_unit, &temp, true).is_err() {
            let _ = erase_path(&temp);
            continue;
        }
        if swap_dir_into_place(&temp, &dst_unit).is_err() {
            let _ = erase_path(&temp);
            continue;
        }
        restored += 1;
        collect_dep_mtime_targets(
            &dst_build,
            &[(pkg, hash, fp_leaves, out_leaves)],
            cow_native,
            &mut mtime_targets,
            &mut pkg_min_out,
            &mut oldest_out,
        );
    }
    RestoredBuildDeps {
        restored,
        mtime_targets,
        pkg_min_out_mtime: pkg_min_out,
        oldest_unmodified_out_mtime: oldest_out,
    }
}

fn collect_dep_mtime_targets(
    dst_build: &Path,
    dep_units: &[DepUnitRef<'_>],
    include_out_files: bool,
    mtime_targets: &mut Vec<PathBuf>,
    pkg_min_out: &mut HashMap<String, SystemTime>,
    oldest_unmodified_out: &mut Option<SystemTime>,
) {
    let mut note_out_mtime = |pkg: &str, path: &Path| {
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && let Ok(mtime) = meta.modified()
        {
            *oldest_unmodified_out = Some(match *oldest_unmodified_out {
                Some(cur) => cur.min(mtime),
                None => mtime,
            });
            pkg_min_out
                .entry(pkg.to_string())
                .and_modify(|cur| *cur = (*cur).min(mtime))
                .or_insert(mtime);
        }
    };
    for &(pkg, hash, fp_leaves, out_leaves) in dep_units {
        let unit = dst_build.join(pkg).join(hash);
        let fp_dir = unit.join("fingerprint");
        if let Some(leaves) = fp_leaves {
            mtime_targets.reserve(leaves.len());
            for leaf in leaves {
                mtime_targets.push(fp_dir.join(leaf));
            }
        } else if let Ok(entries) = std::fs::read_dir(&fp_dir) {
            for e in entries.flatten() {
                if e.file_type().is_ok_and(|t| t.is_file()) {
                    mtime_targets.push(e.path());
                }
            }
        }
        let out_dir = unit.join(OUT_DIR);
        if include_out_files {
            if let Some(leaves) = out_leaves {
                mtime_targets.reserve(leaves.len());
                for leaf in leaves {
                    mtime_targets.push(out_dir.join(leaf));
                }
            } else if let Ok(entries) = std::fs::read_dir(&out_dir) {
                for e in entries.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_file()) {
                        mtime_targets.push(e.path());
                    }
                }
            }
        } else if let Some(leaves) = out_leaves {
            for leaf in leaves {
                note_out_mtime(pkg, &out_dir.join(leaf));
            }
        } else if let Ok(entries) = std::fs::read_dir(&out_dir) {
            for e in entries.flatten() {
                if e.file_type().is_ok_and(|t| t.is_file()) {
                    note_out_mtime(pkg, &e.path());
                }
            }
        }
    }
}

/// Refreshes standalone-specific fields of a restored `recipe.json` (`metadata_copy` and
/// `extern_stamps` for restored shelf dependencies) so a `DirtySeeded` worktree can enter
/// `standalone::prepare` without falling back to a full compile.
pub(super) fn refresh_recipe_standalone_fields(doc: &mut Value, plan: &CastPlan, delta_dir: &Path) {
    let rlib_path = doc.get("rlib").and_then(Value::as_str).map(PathBuf::from);
    if let Some(rlib) = rlib_path.as_deref()
        && let Some(leaf) = rlib.file_name().and_then(|l| l.to_str())
    {
        // Keep `rlib_stamp` valid when `rlib` is absent (base-rlib is present).
        if doc.get("rlib_stamp").and_then(Value::as_str) == Some("missing") {
            let base_rlib = delta_dir.join(format!("{leaf}.whizzler-base-rlib"));
            if let Some(stamp) = artifact_stamp_if_file(&base_rlib) {
                doc["rlib_stamp"] = Value::String(stamp);
            }
        }
        if let Some(arr) = doc.get_mut("metadata_copy").and_then(Value::as_array_mut)
            && arr.len() == 2
        {
            let rmeta = rlib.with_extension("rmeta");
            if let Some(stamp) = artifact_stamp_if_file(&rmeta) {
                arr[0] = Value::String(stamp);
            }
            let base_rmeta = delta_dir.join(format!("{leaf}.whizzler-base-rmeta"));
            if let Some(stamp) = artifact_stamp_if_file(&base_rmeta) {
                arr[1] = Value::String(stamp);
            }
        }
    }
    if let Some(externs) = doc.get_mut("extern_stamps").and_then(Value::as_object_mut) {
        let keys: Vec<String> = externs.keys().cloned().collect();
        for key in keys {
            let ext_path = Path::new(&key);
            if ext_path.starts_with(&plan.shelf)
                && let Some(stamp) = artifact_stamp_if_file(ext_path)
            {
                externs.insert(key, Value::String(stamp));
            }
        }
    }
}

/// On a `DirtySeeded` shelf, removes stale library `rlib` outputs whose recipe touches
/// any dirty path and has a restored `.whizzler-base-rlib`, so Cargo rebuilds the dirty
/// crate and `standalone::prepare` sees `!rlib.try_exists()` just like a normal edit.
pub(super) fn scrub_dirty_seed_base_rlibs(plan: &CastPlan) {
    if plan.dirty_paths.is_empty() {
        return;
    }
    let delta_dir = plan.shelf.join(DELTA_DIR);
    let recipes_dir = delta_dir.join("recipes");
    let Ok(entries) = std::fs::read_dir(&recipes_dir) else { return };
    let dirty_abs: Vec<PathBuf> = plan.dirty_paths.iter().map(|rel| plan.checkout_top.join(rel)).collect();
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_name().to_str().is_some_and(|n| n.ends_with(".recipe.json")) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else { continue };
        let Ok(doc) = serde_json::from_str::<Value>(&raw) else { continue };
        if doc.get("exe").and_then(Value::as_bool) != Some(false) {
            continue;
        }
        let Some(rlib_str) = doc.get("rlib").and_then(Value::as_str) else { continue };
        let rlib = Path::new(rlib_str);
        if !rlib.starts_with(&plan.shelf) {
            continue;
        }
        let touches_dirty = doc
            .get("base_stamps")
            .and_then(Value::as_object)
            .is_some_and(|map| dirty_abs.iter().any(|d| d.to_str().is_some_and(|s| map.contains_key(s))));
        if !touches_dirty {
            continue;
        }
        let Some(leaf) = rlib.file_name().and_then(|l| l.to_str()) else { continue };
        if delta_dir.join(format!("{leaf}.whizzler-base-rlib")).is_file() {
            let _ = std::fs::remove_file(rlib);
            if let Some(unit_dir) = rlib.parent().and_then(Path::parent) {
                let fp = unit_dir.join("fingerprint");
                if fp.starts_with(&plan.shelf) && fp.is_dir() {
                    let _ = std::fs::remove_dir_all(&fp);
                }
            }
        }
    }
}

/// Computes the package-root prefix for a workspace dependency's `.d` inputs so any edit
/// inside that crate directory (including new files or its `Cargo.toml`) invalidates it.
/// Returns `""` (fail-closed on any dirty file) for root-level crates (`src/lib.rs`).
fn pkg_dir_for_ws_inputs(inputs: &[String]) -> String {
    let mut dirs = inputs.iter().map(|p| {
        let mut segs: Vec<&str> = p.split('/').collect();
        if !segs.is_empty() {
            segs.pop();
        }
        segs
    });
    let Some(mut common) = dirs.next() else { return String::new() };
    for segs in dirs {
        let keep = common.iter().zip(&segs).take_while(|(a, b)| a == b).count();
        common.truncate(keep);
    }
    if common.last() == Some(&"src") {
        common.pop();
    }
    common.join("/")
}

fn ws_unit_touched_by_dirty(pkg_dir: &str, inputs: &[String], dirty_paths: &[String]) -> bool {
    dirty_paths.iter().any(|dirty| {
        if dirty == "Cargo.toml" || dirty == "Cargo.lock" {
            return true;
        }
        if inputs.iter().any(|inp| inp == dirty) {
            return true;
        }
        if pkg_dir.is_empty() {
            return true;
        }
        dirty == pkg_dir
            || dirty
                .strip_prefix(pkg_dir)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// Persists `<staging>/seed-meta.json` recording workspace-member dependency inputs and
/// verified pure-external `custom-build` units for sound dirty-worktree seeding/casts.
pub(super) fn write_seed_meta(
    staging: &Path,
    ws_deps: &[(String, String, Vec<String>)],
    ext_customs: &[(String, String)],
) {
    if ws_deps.is_empty() && ext_customs.is_empty() {
        return;
    }
    let mut ws_map = serde_json::Map::new();
    for (pkg, hash, inputs) in ws_deps {
        let pkg_dir = pkg_dir_for_ws_inputs(inputs);
        ws_map.insert(
            format!("{pkg}/{hash}"),
            json!({ "pkg_dir": pkg_dir, "inputs": inputs }),
        );
    }
    let mut customs: Vec<String> = ext_customs.iter().map(|(p, h)| format!("{p}/{h}")).collect();
    customs.sort();
    customs.dedup();
    let doc = json!({ "v": 1, "ws_deps": ws_map, "ext_customs": customs });
    if let Ok(bytes) = serde_json::to_vec(&doc) {
        let _ = swap_in_owner_note(&staging.join(SEED_META_LEAF), &bytes);
    }
}

struct SeedMeta {
    ws_deps: BTreeMap<String, (String, Vec<String>)>,
    ext_customs: HashSet<String>,
}

fn load_seed_meta(tree_dir: &Path) -> Result<Option<SeedMeta>, ()> {
    let path = tree_dir.join(SEED_META_LEAF);
    match std::fs::read(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err(()),
        Ok(raw) => {
            let doc: Value = serde_json::from_slice(&raw).map_err(|_| ())?;
            if doc.get("v").and_then(Value::as_u64) != Some(1) {
                return Err(());
            }
            let mut ws_deps = BTreeMap::new();
            if let Some(obj) = doc.get("ws_deps").and_then(Value::as_object) {
                for (k, v) in obj {
                    let pkg_dir = v.get("pkg_dir").and_then(Value::as_str).ok_or(())?.to_string();
                    let arr = v.get("inputs").and_then(Value::as_array).ok_or(())?;
                    let mut inputs = Vec::with_capacity(arr.len());
                    for item in arr {
                        inputs.push(item.as_str().ok_or(())?.to_string());
                    }
                    ws_deps.insert(k.clone(), (pkg_dir, inputs));
                }
            }
            let mut ext_customs = HashSet::new();
            if let Some(arr) = doc.get("ext_customs").and_then(Value::as_array) {
                for item in arr {
                    ext_customs.insert(item.as_str().ok_or(())?.to_string());
                }
            }
            Ok(Some(SeedMeta { ws_deps, ext_customs }))
        }
    }
}

/// Fail-closed check before cloning an ancestor's companion trees into a dirty-overlay cast:
/// returns `true` only when no captured workspace-member dependency unit intersects `dirty_paths`.
pub(super) fn ancestor_ws_deps_clean(tree_dir: &Path, dirty_paths: &[String]) -> bool {
    let Ok(meta) = load_seed_meta(tree_dir) else { return false };
    let Some(meta) = meta else { return true };
    !meta
        .ws_deps
        .values()
        .any(|(pkg_dir, inputs)| ws_unit_touched_by_dirty(pkg_dir, inputs, dirty_paths))
}

/// Scrubs `<shelf>/build/<pkg>/<hash>/` on a `DirtySeeded` worktree:
/// - Keeps third-party `build-deps` and verified external `RunCustomBuild` units (`ext_customs`),
/// - Keeps untouched workspace-member `build-deps` units whose inputs & package dir do not
///   intersect `plan.dirty_paths`,
/// - Removes both `fingerprint/` and `out/` for any touched workspace-member `build-deps` unit,
/// - Fails closed (removes `fingerprint/`) for any unverified `RunCustomBuild` or any unit
///   whose `dep-*` / `run-build-script-*.json` references `checkout_needles` or `dirty_bytes`.
pub(super) fn scrub_dirty_seed_build_dir(
    plan: &CastPlan,
    tree_dir: Option<&Path>,
    checkout_needles: &[Vec<u8>],
    dirty_bytes: &[Vec<u8>],
    contains_subslice: fn(&[u8], &[u8]) -> bool,
) {
    let meta = tree_dir.and_then(|d| load_seed_meta(d).ok().flatten());
    let build_root = plan.shelf.join(BUILD_DIR);
    if let Ok(pkgs) = std::fs::read_dir(&build_root) {
        for pkg in pkgs.flatten() {
            if !pkg.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            let Some(pkg_name) = pkg.file_name().to_str().map(str::to_string) else { continue };
            let Ok(hashes) = std::fs::read_dir(pkg.path()) else { continue };
            for hash in hashes.flatten() {
                if !hash.file_type().is_ok_and(|ft| ft.is_dir()) {
                    continue;
                }
                let Some(hash_name) = hash.file_name().to_str().map(str::to_string) else { continue };
                let unit_key = format!("{pkg_name}/{hash_name}");
                let hash_path = hash.path();
                if let Some(m) = &meta
                    && let Some((pkg_dir, inputs)) = m.ws_deps.get(&unit_key)
                    && ws_unit_touched_by_dirty(pkg_dir, inputs, &plan.dirty_paths)
                {
                    let _ = std::fs::remove_dir_all(hash_path.join("fingerprint"));
                    let _ = std::fs::remove_dir_all(hash_path.join(OUT_DIR));
                    continue;
                }
                let fp_dir = hash_path.join("fingerprint");
                if !fp_dir.is_dir() {
                    continue;
                }
                let is_ext_custom = meta
                    .as_ref()
                    .is_some_and(|m| m.ext_customs.contains(&unit_key));
                if build_fp_should_scrub(&fp_dir, is_ext_custom, checkout_needles, dirty_bytes, contains_subslice) {
                    let _ = std::fs::remove_dir_all(&fp_dir);
                }
            }
        }
    }
    scrub_dirty_seed_base_rlibs(plan);
}

fn build_fp_should_scrub(
    fp_dir: &Path,
    is_ext_custom: bool,
    checkout_needles: &[Vec<u8>],
    dirty_bytes: &[Vec<u8>],
    contains_subslice: fn(&[u8], &[u8]) -> bool,
) -> bool {
    let Ok(entries) = std::fs::read_dir(fp_dir) else { return true };
    let mut saw_dep = false;
    let mut run_jsons: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if name_str.starts_with("dep-") {
            let Ok(bytes) = std::fs::read(entry.path()) else { return true };
            saw_dep = true;
            if checkout_needles.iter().any(|n| contains_subslice(&bytes, n))
                || dirty_bytes.iter().any(|d| contains_subslice(&bytes, d))
            {
                return true;
            }
        } else if name_str.starts_with("run-build-script-") && name_str.ends_with(".json") {
            run_jsons.push(entry.path());
        }
    }
    if saw_dep {
        return false;
    }
    if is_ext_custom && !run_jsons.is_empty() {
        for path in run_jsons {
            let Ok(bytes) = std::fs::read(&path) else { return true };
            if checkout_needles.iter().any(|n| contains_subslice(&bytes, n))
                || dirty_bytes.iter().any(|d| contains_subslice(&bytes, d))
            {
                return true;
            }
        }
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn depinfo_parser_handles_escaped_spaces_and_colon() {
        let text = "/t/build/foo/abc/out/libfoo.rlib: /reg/foo/src/lib.rs /reg/foo/a\\ b.rs\n\n/reg/foo/src/lib.rs:\n";
        assert_eq!(
            parse_depinfo_inputs(text).unwrap(),
            vec!["/reg/foo/src/lib.rs".to_string(), "/reg/foo/a b.rs".to_string()]
        );
    }

    #[test]
    fn depinfo_parser_rejects_empty_deps() {
        assert_eq!(parse_depinfo_inputs("target:\n"), None);
        assert_eq!(parse_depinfo_inputs("# comment\n"), None);
    }

    #[test]
    fn ws_dep_prefix_and_dirty_matching_are_fail_closed() {
        let inputs = vec![
            "crates/nsh-macros/src/lib.rs".to_string(),
            "crates/nsh-macros/src/assets.rs".to_string(),
        ];
        let pkg_dir = pkg_dir_for_ws_inputs(&inputs);
        assert_eq!(pkg_dir, "crates/nsh-macros");
        assert!(!ws_unit_touched_by_dirty(&pkg_dir, &inputs, &["crates/nsh-core/src/byte_size.rs".into()]));
        assert!(ws_unit_touched_by_dirty(&pkg_dir, &inputs, &["crates/nsh-macros/src/new.rs".into()]));
        assert!(ws_unit_touched_by_dirty(&pkg_dir, &inputs, &["crates/nsh-macros/Cargo.toml".into()]));
        assert!(ws_unit_touched_by_dirty(&pkg_dir, &inputs, &["Cargo.toml".into()]));
        assert!(ws_unit_touched_by_dirty(&pkg_dir, &inputs, &["Cargo.lock".into()]));
        // Root-level crate has empty pkg_dir and fails closed on any dirty path.
        assert_eq!(pkg_dir_for_ws_inputs(&["src/lib.rs".into()]), "");
        assert!(ws_unit_touched_by_dirty("", &["src/lib.rs".into()], &["other.rs".into()]));
    }

    #[test]
    fn seed_meta_roundtrip_and_build_fp_scrub_rules() {
        let dir = scratch_dir("seed-meta-scrub");
        let ws_deps = vec![(
            "nsh-macros".into(),
            "8ad6".into(),
            vec!["crates/nsh-macros/src/lib.rs".into()],
        )];
        let ext_customs = vec![("proc-macro2".into(), "3d45".into())];
        write_seed_meta(&dir, &ws_deps, &ext_customs);
        assert!(ancestor_ws_deps_clean(&dir, &["crates/nsh-core/src/byte_size.rs".into()]));
        assert!(!ancestor_ws_deps_clean(&dir, &["crates/nsh-macros/src/lib.rs".into()]));

        // Verified external RunCustomBuild without `dep-*` is preserved; unverified is scrubbed.
        let fp = dir.join("fp");
        std::fs::create_dir_all(&fp).unwrap();
        std::fs::write(fp.join("run-build-script-build-script-build.json"), b"{\"local\":[]}").unwrap();
        let has = |h: &[u8], n: &[u8]| !n.is_empty() && h.windows(n.len()).any(|w| w == n);
        assert!(!build_fp_should_scrub(&fp, true, &[b"/repo".to_vec()], &[b"dirty.rs".to_vec()], has));
        assert!(build_fp_should_scrub(&fp, false, &[b"/repo".to_vec()], &[b"dirty.rs".to_vec()], has));

        // Malformed seed-meta fails closed.
        std::fs::write(dir.join(SEED_META_LEAF), b"not-json").unwrap();
        assert!(!ancestor_ws_deps_clean(&dir, &["crates/nsh-core/src/byte_size.rs".into()]));
    }
}
