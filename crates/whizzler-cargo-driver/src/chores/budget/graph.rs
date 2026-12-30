//! Workspace crate graph discovery for `whizzler budget`.
//!
//! Resolves directly from `Cargo.toml` manifests via `toml_edit` (avoiding a
//! subprocess spawn on standard workspaces), falling back to `cargo metadata`
//! whenever globs, excludes, or implicit path members require full Cargo resolution.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use toml_edit::DocumentMut;

use crate::toolfacts::cargo_layout::{
    LAYOUT_PROBE_SPAN, canonical_clean, cargo_metadata, path_starts_with, strip_verbatim_prefix,
};

/// One workspace member crate with reverse-dependency counts and `.rs` file list.
#[derive(Clone, Debug)]
pub struct WorkspaceCrate {
    pub name: String,
    pub manifest_dir: PathBuf,
    pub rel_dir: String,
    pub rs_files: Vec<PathBuf>,
    pub direct_rdeps: usize,
    pub transitive_rdeps: usize,
    pub proc_macro: bool,
}

/// Discovered workspace root and member crates.
#[derive(Clone, Debug)]
pub struct WorkspaceGraph {
    pub root: PathBuf,
    pub crates: Vec<WorkspaceCrate>,
}

/// Discovers workspace members and reverse-dependency counts starting at `dir`.
pub fn discover_workspace(dir: &Path, toolchain: Option<&str>) -> Result<WorkspaceGraph, String> {
    if let Some(ws) = discover_fast_manifests(dir) {
        return Ok(ws);
    }
    discover_via_cargo_metadata(dir, toolchain)
}

fn join_rel(base: &Path, rel: &str) -> PathBuf {
    let raw = Path::new(rel);
    if raw.is_absolute() {
        return raw.to_path_buf();
    }
    #[cfg(windows)]
    if rel.starts_with('/') || rel.starts_with('\\') {
        return base.join(raw);
    }
    let mut out = base.to_path_buf();
    for seg in rel.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if !out.pop() {
                out.push("..");
            }
        } else {
            out.push(seg);
        }
    }
    out
}

fn has_glob_meta(s: &str) -> bool {
    s.contains('*') || s.contains('?') || s.contains('[')
}

fn path_is_excluded(path: &Path, excludes: &[PathBuf]) -> bool {
    excludes.iter().any(|ex| path == ex || path_starts_with(path, ex))
}

fn strip_prefix_tolerant(path: &Path, base: &Path) -> Option<PathBuf> {
    if let Ok(rel) = path.strip_prefix(base) {
        return Some(rel.to_path_buf());
    }
    #[cfg(windows)]
    {
        let strip_raw = |p: &Path| -> PathBuf {
            let s = p.to_string_lossy();
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                PathBuf::from(format!(r"\\{rest}"))
            } else if let Some(rest) = s.strip_prefix(r"\\?\") {
                PathBuf::from(rest)
            } else {
                p.to_path_buf()
            }
        };
        let pn = strip_raw(path);
        let bn = strip_raw(base);
        return pn.strip_prefix(&bn).ok().map(Path::to_path_buf);
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        None
    }
}

fn parse_workspace_excludes(root: &Path, doc: &DocumentMut) -> Option<Vec<PathBuf>> {
    let mut excludes = Vec::new();
    if let Some(arr) = doc
        .get("workspace")
        .and_then(|w| w.get("exclude"))
        .and_then(|e| e.as_array())
    {
        for item in arr.iter() {
            let pat = item.as_str()?;
            // Glob patterns in `exclude` delegate cleanly to `cargo metadata`.
            if has_glob_meta(pat) {
                return None;
            }
            excludes.push(canonical_clean(&join_rel(root, pat)));
        }
    }
    Some(excludes)
}

fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    let start_canon = canonical_clean(start);
    let mut best_pkg: Option<PathBuf> = None;
    for ancestor in start_canon.ancestors() {
        let ancestor_clean = strip_verbatim_prefix(ancestor.to_path_buf());
        let manifest = ancestor_clean.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        if best_pkg.is_none() {
            best_pkg = Some(ancestor_clean.clone());
        }
        if let Ok(raw) = fs::read_to_string(&manifest)
            && let Ok(doc) = raw.parse::<DocumentMut>()
            && doc.get("workspace").is_some()
        {
            // If this ancestor workspace explicitly excludes `start_canon` (or uses
            // exclude globs), stop walking up and treat `best_pkg` (or cargo metadata)
            // as authoritative instead of swallowing the excluded crate.
            let excludes = parse_workspace_excludes(&ancestor_clean, &doc)?;
            if let Some(ref pkg) = best_pkg
                && pkg != &ancestor_clean
                && path_is_excluded(pkg, &excludes)
            {
                return Some(pkg.clone());
            }
            return Some(ancestor_clean);
        }
    }
    best_pkg
}

fn expand_member_pattern(root: &Path, pattern: &str) -> Option<Vec<PathBuf>> {
    if !has_glob_meta(pattern) {
        let p = join_rel(root, pattern);
        return p.join("Cargo.toml").is_file().then(|| vec![p]);
    }
    let prefix = pattern.strip_suffix("/*")?;
    if has_glob_meta(prefix) {
        return None;
    }
    let parent = join_rel(root, prefix);
    let entries = fs::read_dir(&parent).ok()?;
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            let manifest = canonical_clean(&p).join("Cargo.toml");
            if manifest.is_file() {
                dirs.push(p);
            } else {
                #[cfg(windows)]
                {
                    use std::os::windows::ffi::OsStrExt;
                    if manifest.as_os_str().encode_wide().count() >= 240 {
                        return None;
                    }
                }
            }
        }
    }
    dirs.sort();
    Some(dirs)
}

fn workspace_dep_packages(root: &Path, root_doc: &DocumentMut) -> BTreeMap<String, (String, Option<PathBuf>)> {
    let mut map = BTreeMap::new();
    if let Some(tbl) = root_doc
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(|d| d.as_table_like())
    {
        for (k, v) in tbl.iter() {
            let pkg = v.get("package").and_then(|p| p.as_str()).unwrap_or(k);
            let local_path = v.get("path").and_then(|p| p.as_str()).and_then(|rel| {
                let target = canonical_clean(&join_rel(root, rel));
                target.join("Cargo.toml").is_file().then_some(target)
            });
            map.insert(k.to_string(), (pkg.to_string(), local_path));
        }
    }
    map
}

fn discover_fast_manifests(start: &Path) -> Option<WorkspaceGraph> {
    let root = find_workspace_root(start)?;
    let root_manifest = fs::read_to_string(root.join("Cargo.toml")).ok()?;
    let root_doc = root_manifest.parse::<DocumentMut>().ok()?;

    let excludes = parse_workspace_excludes(&root, &root_doc)?;
    let ws_dep_map = workspace_dep_packages(&root, &root_doc);

    let mut member_dirs: Vec<PathBuf> = Vec::new();
    if let Some(members) = root_doc
        .get("workspace")
        .and_then(|w| w.get("members"))
        .and_then(|m| m.as_array())
    {
        for item in members.iter() {
            let pat = item.as_str()?;
            let expanded = expand_member_pattern(&root, pat)?;
            member_dirs.extend(expanded);
        }
    }
    if root_doc.get("package").is_some() {
        let root_canon = canonical_clean(&root);
        if !member_dirs.iter().any(|d| canonical_clean(d) == root_canon) {
            member_dirs.push(root.clone());
        }
    }
    if member_dirs.is_empty() {
        return None;
    }

    let mut seen = BTreeSet::new();
    let mut raw_crates = Vec::new();
    for dir in member_dirs {
        let canon = canonical_clean(&dir);
        if path_is_excluded(&canon, &excludes) || !seen.insert(canon.clone()) {
            continue;
        }
        let manifest_path = canon.join("Cargo.toml");
        let raw = fs::read_to_string(&manifest_path).ok()?;
        let doc = raw.parse::<DocumentMut>().ok()?;
        let name = doc
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())?
            .to_string();
        let proc_macro = doc
            .get("lib")
            .and_then(|l| l.get("proc-macro"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let (deps, local_paths) = collect_manifest_deps(&doc, &canon, &ws_dep_map);
        raw_crates.push((name, canon, proc_macro, deps, local_paths));
    }

    // If any member references a local `path = "..."` dependency inside the workspace
    // tree that isn't already in `seen` (implicit workspace member in Cargo), fall back
    // to `cargo metadata` so we match Cargo's exact workspace membership.
    for (_, _, _, _, local_paths) in &raw_crates {
        for p in local_paths {
            if path_starts_with(p, &root) && !seen.contains(p) && !path_is_excluded(p, &excludes) {
                return None;
            }
        }
    }

    let member_names: BTreeSet<String> = raw_crates.iter().map(|(n, ..)| n.clone()).collect();
    let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, _, _, deps, _) in &raw_crates {
        let mut local = BTreeSet::new();
        for dep in deps {
            if dep != name && member_names.contains(dep) {
                local.insert(dep.clone());
            }
        }
        edges.insert(name.clone(), local);
    }

    let trimmed: Vec<_> = raw_crates
        .into_iter()
        .map(|(n, d, pm, deps, _)| (n, d, pm, deps))
        .collect();
    Some(finalize_graph(root, trimmed, &edges))
}

fn collect_manifest_deps(
    doc: &DocumentMut,
    manifest_dir: &Path,
    ws_dep_map: &BTreeMap<String, (String, Option<PathBuf>)>,
) -> (Vec<String>, Vec<PathBuf>) {
    let mut deps = Vec::new();
    let mut local_paths = Vec::new();
    let mut push_table = |tbl: &dyn toml_edit::TableLike, record_edge: bool| {
        for (k, v) in tbl.iter() {
            let explicit_pkg = v.get("package").and_then(|p| p.as_str());
            let is_ws = v.get("workspace").and_then(|w| w.as_bool()) == Some(true);
            if record_edge {
                let pkg_name = match explicit_pkg {
                    Some(p) => p.to_string(),
                    None if is_ws => ws_dep_map
                        .get(k)
                        .map(|(p, _)| p.clone())
                        .unwrap_or_else(|| k.to_string()),
                    None => k.to_string(),
                };
                deps.push(pkg_name);
            }
            if let Some(rel) = v.get("path").and_then(|p| p.as_str()) {
                let target = canonical_clean(&join_rel(manifest_dir, rel));
                if target.join("Cargo.toml").is_file() {
                    local_paths.push(target);
                }
            } else if is_ws
                && let Some((_, Some(target))) = ws_dep_map.get(k)
            {
                local_paths.push(target.clone());
            }
        }
    };
    for (section, record_edge) in [
        ("dependencies", true),
        ("build-dependencies", true),
        ("dev-dependencies", false),
    ] {
        if let Some(tbl) = doc.get(section).and_then(|v| v.as_table_like()) {
            push_table(tbl, record_edge);
        }
    }
    if let Some(targets) = doc.get("target").and_then(|v| v.as_table_like()) {
        for (_, t) in targets.iter() {
            for (section, record_edge) in [
                ("dependencies", true),
                ("build-dependencies", true),
                ("dev-dependencies", false),
            ] {
                if let Some(tbl) = t.get(section).and_then(|v| v.as_table_like()) {
                    push_table(tbl, record_edge);
                }
            }
        }
    }
    (deps, local_paths)
}

fn discover_via_cargo_metadata(dir: &Path, toolchain: Option<&str>) -> Result<WorkspaceGraph, String> {
    let meta = cargo_metadata(dir, toolchain, LAYOUT_PROBE_SPAN)
        .ok_or_else(|| format!("no Cargo workspace or package found at `{}`", dir.display()))?;
    let root = strip_verbatim_prefix(PathBuf::from(
        meta.get("workspace_root")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "cargo metadata missing workspace_root".to_string())?,
    ));
    let member_ids: BTreeSet<&str> = meta
        .get("workspace_members")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    let packages = meta
        .get("packages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "cargo metadata missing packages".to_string())?;

    let mut raw_crates = Vec::new();
    for pkg in packages {
        let Some(id) = pkg.get("id").and_then(|v| v.as_str()) else { continue };
        if !member_ids.contains(id) {
            continue;
        }
        let Some(name) = pkg.get("name").and_then(|v| v.as_str()) else { continue };
        let Some(manifest_path) = pkg.get("manifest_path").and_then(|v| v.as_str()) else { continue };
        let manifest_dir = strip_verbatim_prefix(
            Path::new(manifest_path)
                .parent()
                .unwrap_or(&root)
                .to_path_buf(),
        );
        let proc_macro = pkg
            .get("targets")
            .and_then(|v| v.as_array())
            .is_some_and(|targets| {
                targets.iter().any(|t| {
                    t.get("kind")
                        .and_then(|k| k.as_array())
                        .is_some_and(|ks| ks.iter().any(|v| v.as_str() == Some("proc-macro")))
                })
            });
        let deps: Vec<String> = pkg
            .get("dependencies")
            .and_then(|v| v.as_array())
            .map(|ds| {
                ds.iter()
                    .filter(|d| d.get("kind").and_then(|k| k.as_str()) != Some("dev"))
                    .filter_map(|d| d.get("name").and_then(|n| n.as_str()).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        raw_crates.push((name.to_string(), manifest_dir, proc_macro, deps));
    }

    let member_names: BTreeSet<String> = raw_crates.iter().map(|(n, ..)| n.clone()).collect();
    let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, _, _, deps) in &raw_crates {
        let mut local = BTreeSet::new();
        for dep in deps {
            if dep != name && member_names.contains(dep) {
                local.insert(dep.clone());
            }
        }
        edges.insert(name.clone(), local);
    }

    Ok(finalize_graph(root, raw_crates, &edges))
}

fn finalize_graph(
    root: PathBuf,
    raw_crates: Vec<(String, PathBuf, bool, Vec<String>)>,
    deps_of: &BTreeMap<String, BTreeSet<String>>,
) -> WorkspaceGraph {
    let mut direct_rdeps_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (caller, deps) in deps_of {
        for dep in deps {
            direct_rdeps_map.entry(dep.clone()).or_default().insert(caller.clone());
        }
    }

    let mut crates = Vec::with_capacity(raw_crates.len());
    for (name, manifest_dir, proc_macro, _) in raw_crates {
        let direct = direct_rdeps_map.get(&name).map_or(0, BTreeSet::len);
        let transitive = count_transitive_rdeps(&name, &direct_rdeps_map);
        let rel_dir = strip_prefix_tolerant(&manifest_dir, &root)
            .map(|p| {
                let s = p.to_string_lossy().replace('\\', "/");
                if s.is_empty() { ".".to_string() } else { s }
            })
            .unwrap_or_else(|| ".".to_string());
        let rs_files = collect_rs_files(&manifest_dir);
        crates.push(WorkspaceCrate {
            name,
            manifest_dir,
            rel_dir,
            rs_files,
            direct_rdeps: direct,
            transitive_rdeps: transitive,
            proc_macro,
        });
    }
    crates.sort_by(|a, b| a.name.cmp(&b.name));
    WorkspaceGraph { root, crates }
}

fn count_transitive_rdeps(start: &str, rdeps: &BTreeMap<String, BTreeSet<String>>) -> usize {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    if let Some(first) = rdeps.get(start) {
        for next in first {
            if visited.insert(next.clone()) {
                queue.push_back(next.clone());
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(parents) = rdeps.get(&cur) {
            for p in parents {
                if p != start && visited.insert(p.clone()) {
                    queue.push_back(p.clone());
                }
            }
        }
    }
    visited.len()
}

fn collect_rs_files(manifest_dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let src_dir = manifest_dir.join("src");
    if src_dir.is_dir() {
        walk_rs(&src_dir, &mut files);
    }
    let build_rs = manifest_dir.join("build.rs");
    if build_rs.is_file() {
        files.push(build_rs);
    }
    files.sort();
    files
}

fn walk_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(name_str.as_ref(), "target" | ".git" | ".whizzler") {
            continue;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            walk_rs(&path, out);
        } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}
