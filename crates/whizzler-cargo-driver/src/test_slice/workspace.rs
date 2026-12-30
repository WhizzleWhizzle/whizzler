//! Fast pure-`toml_edit` workspace, manifest, feature, and heavy-crate classifier
//! for isolated single-module test slicing (`test_slice`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use toml_edit::{DocumentMut, Item, Table, Value};

/// Crates whose presence (directly or transitively) makes a workspace member too heavy
/// to compile opaquely inside a sub-30s cold test slice, triggering item-level recursion
/// into that workspace crate or optional-feature pruning.
const HEAVY_CRATE_PREFIXES: &[&str] = &[
    "tauri",
    "livekit",
    "nsh-",
    "quickjs",
    "aws-lc-sys",
    "ring",
    "rusqlite",
    "sherpa-onnx",
    "objc2",
    "wgpu",
    "cef",
    "gtk",
    "windows",
    "zstd-sys",
    "openssl-sys",
    "libgit2-sys",
    "ffmpeg",
    "reqwest",
    "rustls",
    "hyper",
    "prost-reflect",
    "protox",
    "whizzle-desktop-macros",
    "whizzle-video",
    "whizzle-vm",
    "whizzle-word",
    "whizzle-sheets",
    "whizzle-3d",
    "webkit",
    "webview2",
    "libsqlite3-sys",
    "bzip2-sys",
    "curl-sys",
    "rdkafka-sys",
    "tikv-jemalloc",
];

/// Parsed workspace metadata and resolved member manifests.
#[derive(Clone, Debug)]
pub struct WorkspaceInfo {
    pub root: PathBuf,
    pub lockfile: Option<PathBuf>,
    /// Workspace members keyed by normalized Rust crate name (`foo_bar`).
    pub members: BTreeMap<String, MemberPackage>,
    /// Package name (`foo-bar`) -> normalized Rust crate name (`foo_bar`).
    pub by_pkg_name: BTreeMap<String, String>,
    pub workspace_deps: BTreeMap<String, Item>,
    pub workspace_edition: Option<String>,
    pub patches: Option<Table>,
    pub profiles: BTreeMap<String, Table>,
}

/// One workspace member (or standalone package) manifest.
#[derive(Clone, Debug)]
pub struct MemberPackage {
    pub pkg_name: String,
    pub crate_name: String,
    pub dir: PathBuf,
    pub lib_root: Option<PathBuf>,
    pub edition: String,
    pub has_build_rs: bool,
    pub features: BTreeMap<String, Vec<String>>,
    /// Normal + host-target dependencies keyed by Rust crate ident (`dep_key.replace('-', "_")`).
    pub deps: BTreeMap<String, DepSpec>,
    /// Dev dependencies keyed by Rust crate ident.
    pub dev_deps: BTreeMap<String, DepSpec>,
    pub direct_dep_count: usize,
}

/// Fully resolved dependency specification (with `workspace = true` expanded and
/// local `path` values absolutized).
#[derive(Clone, Debug)]
pub struct DepSpec {
    pub dep_key: String,
    pub package: String,
    pub rust_name: String,
    pub path: Option<PathBuf>,
    pub features: Vec<String>,
    pub default_features: bool,
    pub optional: bool,
    pub raw_item: Item,
}

impl WorkspaceInfo {
    /// Discovers the workspace (or standalone package) and returns `(info, target_crate_name)`.
    pub fn discover(cwd: &Path, manifest_path: Option<&Path>, pkg_flag: Option<&str>) -> Result<(Self, String), String> {
        let start_manifest = match manifest_path {
            Some(p) => {
                let joined = if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) };
                if joined.is_file() {
                    joined
                } else {
                    return Err(format!("manifest not found: {}", joined.display()));
                }
            }
            None => find_nearest_manifest(cwd).ok_or_else(|| "no Cargo.toml found".to_string())?,
        };
        let start_dir = start_manifest
            .parent()
            .ok_or_else(|| "manifest has no parent directory".to_string())?
            .to_path_buf();

        let (ws_root, root_doc) = find_workspace_root(&start_dir)?;
        let ws_root = std::fs::canonicalize(&ws_root).unwrap_or(ws_root);
        let lockfile = ws_root.join("Cargo.lock").is_file().then(|| ws_root.join("Cargo.lock"));

        let workspace_edition = root_doc
            .get("workspace")
            .and_then(|w| w.get("package"))
            .and_then(|p| p.get("edition"))
            .and_then(Item::as_str)
            .map(str::to_string);

        let mut workspace_deps = BTreeMap::new();
        if let Some(tbl) = root_doc
            .get("workspace")
            .and_then(|w| w.get("dependencies"))
            .and_then(Item::as_table_like)
        {
            for (k, v) in tbl.iter() {
                workspace_deps.insert(k.to_string(), absolutize_dep_item(v, &ws_root));
            }
        }

        let patches = root_doc
            .get("patch")
            .and_then(Item::as_table)
            .map(|t| absolutize_patch_table(t, &ws_root));

        let mut profiles = BTreeMap::new();
        if let Some(prof) = root_doc.get("profile").and_then(Item::as_table) {
            for name in ["dev", "test"] {
                if let Some(t) = prof.get(name).and_then(Item::as_table) {
                    profiles.insert(name.to_string(), t.clone());
                }
            }
        }

        let member_dirs = collect_member_dirs(&ws_root, &root_doc, &start_dir);
        let mut members = BTreeMap::new();
        let mut by_pkg_name = BTreeMap::new();
        for dir in member_dirs {
            if let Ok(pkg) = parse_member_package(&dir, &workspace_deps, workspace_edition.as_deref()) {
                by_pkg_name.insert(pkg.pkg_name.clone(), pkg.crate_name.clone());
                members.insert(pkg.crate_name.clone(), pkg);
            }
        }

        // Also ensure the start_dir package itself is parsed even if it wasn't listed cleanly.
        let canon_start = std::fs::canonicalize(&start_dir).unwrap_or(start_dir);
        if !members.values().any(|m| m.dir == canon_start)
            && canon_start.join("Cargo.toml").is_file()
            && let Ok(pkg) = parse_member_package(&canon_start, &workspace_deps, workspace_edition.as_deref())
        {
            by_pkg_name.insert(pkg.pkg_name.clone(), pkg.crate_name.clone());
            members.insert(pkg.crate_name.clone(), pkg);
        }

        let target_crate = resolve_target_crate(&members, &by_pkg_name, &canon_start, pkg_flag)?;
        Ok((
            WorkspaceInfo {
                root: ws_root,
                lockfile,
                members,
                by_pkg_name,
                workspace_deps,
                workspace_edition,
                patches,
                profiles,
            },
            target_crate,
        ))
    }

    /// Returns `true` when `crate_name` is a workspace crate that should be sliced
    /// recursively at item level rather than compiled opaquely.
    ///
    /// Slicing any non-trivial workspace crate (`has_build_rs`, `>= 4` direct deps, or
    /// heavy transitive deps like `tauri`/`yrs`/`url`/`tokio`) avoids pulling dozens of
    /// unrelated crates into a cold unit-test slice.
    pub fn should_slice_workspace_crate(&self, crate_name: &str) -> bool {
        if let Some(pkg) = self.members.get(crate_name)
            && (pkg.has_build_rs || pkg.direct_dep_count >= 4)
        {
            return true;
        }
        self.is_heavy_workspace_crate(crate_name)
    }

    /// Returns `true` when `crate_name` is a heavy workspace crate that should be sliced
    /// recursively at item level rather than depended on opaquely.
    pub fn is_heavy_workspace_crate(&self, crate_name: &str) -> bool {
        let mut visited = BTreeSet::new();
        self.is_heavy_inner(crate_name, &mut visited)
    }

    fn is_heavy_inner(&self, crate_name: &str, visited: &mut BTreeSet<String>) -> bool {
        if !visited.insert(crate_name.to_string()) {
            return false;
        }
        let Some(pkg) = self.members.get(crate_name) else {
            return false;
        };
        if pkg.has_build_rs || pkg.direct_dep_count > 15 {
            return true;
        }
        let default_feats = pkg.features.get("default").cloned().unwrap_or_default();
        for dep in pkg.deps.values() {
            if dep.optional && !dep_enabled_by_default(dep, &default_feats) {
                continue;
            }
            if is_heavy_crate_name(&dep.package) || is_heavy_crate_name(&dep.dep_key) {
                return true;
            }
            if let Some(child_crate) = self.by_pkg_name.get(&dep.package)
                && self.is_heavy_inner(child_crate, visited)
            {
                return true;
            }
        }
        false
    }

    /// Strips optional features on a workspace path dependency that activate heavy crates
    /// (for example `whizzle-desktop-host`'s `tauri-host = ["dep:tauri"]`).
    pub fn strip_heavy_features_for_dep(&self, dep: &DepSpec) -> DepSpec {
        let Some(member_crate) = self.by_pkg_name.get(&dep.package) else {
            return dep.clone();
        };
        let Some(member) = self.members.get(member_crate) else {
            return dep.clone();
        };
        let mut kept_features = Vec::new();
        let mut changed = false;
        for feat in &dep.features {
            if feature_pulls_heavy(member, feat, &mut BTreeSet::new()) {
                changed = true;
            } else {
                kept_features.push(feat.clone());
            }
        }
        if !changed {
            return dep.clone();
        }
        let mut updated = dep.clone();
        updated.features = kept_features.clone();
        update_item_features(&mut updated.raw_item, &kept_features);
        updated
    }

    /// Returns `true` when `crate_name` is large enough to benefit from automatic test slicing.
    pub fn should_auto_slice(&self, crate_name: &str, src_file_count: usize) -> bool {
        let Some(pkg) = self.members.get(crate_name) else {
            return false;
        };
        pkg.has_build_rs || pkg.direct_dep_count >= 20 || src_file_count >= 25
    }

    /// Looks up external dependency `ext_ident` (Rust ident or crate name) on `crate_name`.
    pub fn dep_for_ident(&self, crate_name: &str, ext_ident: &str) -> Option<&DepSpec> {
        let pkg = self.members.get(crate_name)?;
        let norm = ext_ident.replace('-', "_");
        pkg.deps.get(&norm).or_else(|| pkg.dev_deps.get(&norm))
    }

    /// Returns `true` when `ext_ident` appears only in `[dev-dependencies]` of `crate_name`.
    pub fn is_dev_dep_only(&self, crate_name: &str, ext_ident: &str) -> bool {
        let Some(pkg) = self.members.get(crate_name) else {
            return false;
        };
        let norm = ext_ident.replace('-', "_");
        !pkg.deps.contains_key(&norm) && pkg.dev_deps.contains_key(&norm)
    }

    /// Resolves a workspace member crate name from a dependency spec if it is in this workspace.
    pub fn workspace_member_for_dep(&self, dep: &DepSpec) -> Option<&MemberPackage> {
        if let Some(crate_name) = self.by_pkg_name.get(&dep.package) {
            return self.members.get(crate_name);
        }
        if let Some(path) = &dep.path {
            let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            return self.members.values().find(|m| m.dir == canon);
        }
        None
    }
}

pub fn is_heavy_crate_name(name: &str) -> bool {
    let norm = name.replace('_', "-");
    HEAVY_CRATE_PREFIXES
        .iter()
        .any(|prefix| norm == *prefix || norm.starts_with(prefix))
}

fn dep_enabled_by_default(dep: &DepSpec, default_feats: &[String]) -> bool {
    let dep_tag = format!("dep:{}", dep.dep_key);
    default_feats
        .iter()
        .any(|f| f == &dep.dep_key || f == &dep_tag || f.starts_with(&format!("{}/", dep.dep_key)))
}

fn feature_pulls_heavy(member: &MemberPackage, feat: &str, seen: &mut BTreeSet<String>) -> bool {
    if !seen.insert(feat.to_string()) {
        return false;
    }
    let Some(entries) = member.features.get(feat) else {
        return false;
    };
    for entry in entries {
        if let Some(dep_name) = entry.strip_prefix("dep:") {
            let pkg = member
                .deps
                .get(&dep_name.replace('-', "_"))
                .map(|d| d.package.as_str())
                .unwrap_or(dep_name);
            if is_heavy_crate_name(pkg) || is_heavy_crate_name(dep_name) {
                return true;
            }
        } else if let Some((dep_name, _)) = entry.split_once('/') {
            let dep_clean = dep_name.trim_end_matches('?');
            if is_heavy_crate_name(dep_clean) {
                return true;
            }
        } else if member.features.contains_key(entry) {
            if feature_pulls_heavy(member, entry, seen) {
                return true;
            }
        } else if is_heavy_crate_name(entry) {
            return true;
        }
    }
    false
}

fn update_item_features(item: &mut Item, features: &[String]) {
    let mut arr = toml_edit::Array::new();
    for f in features {
        arr.push(f.as_str());
    }
    if let Some(tbl) = item.as_inline_table_mut() {
        if features.is_empty() {
            tbl.remove("features");
        } else {
            tbl.insert("features", Value::Array(arr));
        }
    } else if let Some(tbl) = item.as_table_mut() {
        if features.is_empty() {
            tbl.remove("features");
        } else {
            tbl.insert("features", Item::Value(Value::Array(arr)));
        }
    }
}

fn find_nearest_manifest(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let cand = dir.join("Cargo.toml");
        if cand.is_file() {
            return Some(cand);
        }
        cur = dir.parent();
    }
    None
}

fn find_workspace_root(start_dir: &Path) -> Result<(PathBuf, DocumentMut), String> {
    let mut fallback: Option<(PathBuf, DocumentMut)> = None;
    let mut cur = Some(start_dir);
    while let Some(dir) = cur {
        let cand = dir.join("Cargo.toml");
        if cand.is_file() {
            let text = std::fs::read_to_string(&cand).map_err(|e| format!("{}: {e}", cand.display()))?;
            if let Ok(doc) = text.parse::<DocumentMut>() {
                if doc.get("workspace").is_some() {
                    return Ok((dir.to_path_buf(), doc));
                }
                if fallback.is_none() {
                    fallback = Some((dir.to_path_buf(), doc));
                }
            }
        }
        cur = dir.parent();
    }
    fallback.ok_or_else(|| format!("no valid Cargo.toml found from {}", start_dir.display()))
}

fn collect_member_dirs(ws_root: &Path, root_doc: &DocumentMut, start_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut excludes = BTreeSet::new();
    if let Some(arr) = root_doc
        .get("workspace")
        .and_then(|w| w.get("exclude"))
        .and_then(Item::as_array)
    {
        for item in arr.iter().filter_map(Value::as_str) {
            let p = ws_root.join(item);
            excludes.insert(std::fs::canonicalize(&p).unwrap_or(p));
        }
    }
    if let Some(arr) = root_doc
        .get("workspace")
        .and_then(|w| w.get("members"))
        .and_then(Item::as_array)
    {
        for pat in arr.iter().filter_map(Value::as_str) {
            expand_member_pattern(ws_root, pat, &mut dirs);
        }
    }
    if root_doc.get("package").is_some() {
        dirs.push(ws_root.to_path_buf());
    }
    if dirs.is_empty() {
        dirs.push(start_dir.to_path_buf());
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for d in dirs {
        let canon = std::fs::canonicalize(&d).unwrap_or(d);
        if !excludes.contains(&canon) && canon.join("Cargo.toml").is_file() && seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    out
}

fn expand_member_pattern(ws_root: &Path, pat: &str, out: &mut Vec<PathBuf>) {
    if !pat.contains(['*', '?', '[']) {
        out.push(ws_root.join(pat));
        return;
    }
    if let Some(prefix) = pat.strip_suffix("/*")
        && !prefix.contains(['*', '?', '['])
        && let Ok(entries) = std::fs::read_dir(ws_root.join(prefix))
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("Cargo.toml").is_file() {
                out.push(p);
            }
        }
    }
}

fn parse_member_package(
    dir: &Path,
    ws_deps: &BTreeMap<String, Item>,
    ws_edition: Option<&str>,
) -> Result<MemberPackage, String> {
    let manifest = dir.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let doc = text
        .parse::<DocumentMut>()
        .map_err(|e| format!("{}: {e}", manifest.display()))?;
    let pkg_tbl = doc
        .get("package")
        .and_then(Item::as_table_like)
        .ok_or_else(|| format!("{}: missing [package]", manifest.display()))?;
    let pkg_name = pkg_tbl
        .get("name")
        .and_then(Item::as_str)
        .ok_or_else(|| format!("{}: missing package.name", manifest.display()))?
        .to_string();

    let edition = match pkg_tbl.get("edition") {
        Some(item) if item.as_str().is_some() => item.as_str().unwrap_or("2021").to_string(),
        Some(item)
            if item
                .as_table_like()
                .and_then(|t| t.get("workspace"))
                .and_then(Item::as_bool)
                == Some(true) =>
        {
            ws_edition.unwrap_or("2021").to_string()
        }
        _ => "2021".to_string(),
    };

    let build_disabled = pkg_tbl.get("build").and_then(Item::as_bool) == Some(false);
    let custom_build = pkg_tbl.get("build").and_then(Item::as_str).map(|s| dir.join(s));
    let has_build_rs = !build_disabled
        && (custom_build.as_ref().is_some_and(|p| p.is_file()) || dir.join("build.rs").is_file());

    let lib_tbl = doc.get("lib").and_then(Item::as_table_like);
    let autolib_off = pkg_tbl.get("autolib").and_then(Item::as_bool) == Some(false);
    let lib_path = lib_tbl
        .and_then(|l| l.get("path"))
        .and_then(Item::as_str)
        .map(|s| dir.join(s))
        .or_else(|| (!autolib_off && dir.join("src/lib.rs").is_file()).then(|| dir.join("src/lib.rs")));
    let lib_root = lib_path.filter(|p| p.is_file());
    let crate_name = lib_tbl
        .and_then(|l| l.get("name"))
        .and_then(Item::as_str)
        .map(|s| s.replace('-', "_"))
        .unwrap_or_else(|| pkg_name.replace('-', "_"));

    let mut features = BTreeMap::new();
    if let Some(ftbl) = doc.get("features").and_then(Item::as_table_like) {
        for (k, v) in ftbl.iter() {
            let vals = v
                .as_array()
                .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default();
            features.insert(k.to_string(), vals);
        }
    }

    let mut deps = BTreeMap::new();
    let mut dev_deps = BTreeMap::new();
    collect_dep_table(doc.get("dependencies"), dir, ws_deps, &mut deps);
    collect_dep_table(doc.get("dev-dependencies"), dir, ws_deps, &mut dev_deps);
    if let Some(targets) = doc.get("target").and_then(Item::as_table_like) {
        for (cfg_expr, target_item) in targets.iter() {
            if !host_matches_target_cfg(cfg_expr) {
                continue;
            }
            if let Some(tbl) = target_item.as_table_like() {
                collect_dep_table(tbl.get("dependencies"), dir, ws_deps, &mut deps);
                collect_dep_table(tbl.get("dev-dependencies"), dir, ws_deps, &mut dev_deps);
            }
        }
    }

    let direct_dep_count = deps.len();
    Ok(MemberPackage {
        pkg_name,
        crate_name,
        dir: dir.to_path_buf(),
        lib_root,
        edition,
        has_build_rs,
        features,
        deps,
        dev_deps,
        direct_dep_count,
    })
}

fn collect_dep_table(
    table: Option<&Item>,
    member_dir: &Path,
    ws_deps: &BTreeMap<String, Item>,
    out: &mut BTreeMap<String, DepSpec>,
) {
    let Some(tbl) = table.and_then(Item::as_table_like) else {
        return;
    };
    for (dep_key, item) in tbl.iter() {
        let resolved = resolve_dep_item(dep_key, item, member_dir, ws_deps);
        out.insert(resolved.rust_name.clone(), resolved);
    }
}

fn resolve_dep_item(
    dep_key: &str,
    item: &Item,
    member_dir: &Path,
    ws_deps: &BTreeMap<String, Item>,
) -> DepSpec {
    let is_ws = item
        .as_table_like()
        .and_then(|t| t.get("workspace"))
        .and_then(Item::as_bool)
        == Some(true);

    let mut raw = if is_ws {
        let base_key = item
            .as_table_like()
            .and_then(|t| t.get("package"))
            .and_then(Item::as_str)
            .unwrap_or(dep_key);
        let mut merged = ws_deps
            .get(base_key)
            .cloned()
            .unwrap_or_else(|| Item::Value(Value::from("*")));
        merge_member_dep_overrides(&mut merged, item);
        merged
    } else {
        absolutize_dep_item(item, member_dir)
    };

    let (package, path, features, default_features, optional) = extract_dep_fields(dep_key, &raw);
    // Strip `optional = true` from raw_item so when the slicer includes this dep it is active.
    if let Some(tbl) = raw.as_inline_table_mut() {
        tbl.remove("optional");
        tbl.remove("workspace");
    } else if let Some(tbl) = raw.as_table_mut() {
        tbl.remove("optional");
        tbl.remove("workspace");
    }
    DepSpec {
        dep_key: dep_key.to_string(),
        package,
        rust_name: dep_key.replace('-', "_"),
        path,
        features,
        default_features,
        optional,
        raw_item: raw,
    }
}

fn merge_member_dep_overrides(base: &mut Item, member: &Item) {
    let Some(m_tbl) = member.as_table_like() else {
        return;
    };
    // Ensure base is an inline table if it was a plain version string.
    if let Some(ver) = base.as_str().map(str::to_string) {
        let mut it = toml_edit::InlineTable::new();
        it.insert("version", Value::from(ver));
        *base = Item::Value(Value::InlineTable(it));
    }
    let member_feats: Vec<String> = m_tbl
        .get("features")
        .and_then(Item::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    let member_def_feats = m_tbl.get("default-features").and_then(Item::as_bool);
    let member_optional = m_tbl.get("optional").and_then(Item::as_bool);

    if let Some(tbl) = base.as_inline_table_mut() {
        if !member_feats.is_empty() {
            let mut combined: Vec<String> = tbl
                .get("features")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default();
            for f in member_feats {
                if !combined.contains(&f) {
                    combined.push(f);
                }
            }
            let mut arr = toml_edit::Array::new();
            for f in combined {
                arr.push(f);
            }
            tbl.insert("features", Value::Array(arr));
        }
        if let Some(df) = member_def_feats {
            tbl.insert("default-features", Value::from(df));
        }
        if let Some(opt) = member_optional {
            tbl.insert("optional", Value::from(opt));
        }
    } else if let Some(tbl) = base.as_table_mut() {
        if !member_feats.is_empty() {
            let mut combined: Vec<String> = tbl
                .get("features")
                .and_then(Item::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default();
            for f in member_feats {
                if !combined.contains(&f) {
                    combined.push(f);
                }
            }
            let mut arr = toml_edit::Array::new();
            for f in combined {
                arr.push(f);
            }
            tbl.insert("features", Item::Value(Value::Array(arr)));
        }
        if let Some(df) = member_def_feats {
            tbl.insert("default-features", Item::Value(Value::from(df)));
        }
        if let Some(opt) = member_optional {
            tbl.insert("optional", Item::Value(Value::from(opt)));
        }
    }
}

fn absolutize_dep_item(item: &Item, base_dir: &Path) -> Item {
    let mut cloned = item.clone();
    if let Some(tbl) = cloned.as_inline_table_mut() {
        if let Some(rel) = tbl.get("path").and_then(Value::as_str).map(str::to_string) {
            let abs = resolve_abs_path(base_dir, &rel);
            tbl.insert("path", Value::from(abs.to_string_lossy().as_ref()));
        }
    } else if let Some(tbl) = cloned.as_table_mut()
        && let Some(rel) = tbl.get("path").and_then(Item::as_str).map(str::to_string)
    {
        let abs = resolve_abs_path(base_dir, &rel);
        tbl.insert("path", Item::Value(Value::from(abs.to_string_lossy().as_ref())));
    }
    cloned
}

fn absolutize_patch_table(table: &Table, ws_root: &Path) -> Table {
    let mut cloned = table.clone();
    for (_, source_item) in cloned.iter_mut() {
        if let Some(src_tbl) = source_item.as_table_mut() {
            for (_, dep_item) in src_tbl.iter_mut() {
                *dep_item = absolutize_dep_item(dep_item, ws_root);
            }
        }
    }
    cloned
}

fn resolve_abs_path(base_dir: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    let joined = if p.is_absolute() { p.to_path_buf() } else { base_dir.join(p) };
    std::fs::canonicalize(&joined).unwrap_or(joined)
}

fn extract_dep_fields(dep_key: &str, item: &Item) -> (String, Option<PathBuf>, Vec<String>, bool, bool) {
    let Some(tbl) = item.as_table_like() else {
        return (dep_key.to_string(), None, Vec::new(), true, false);
    };
    let package = tbl
        .get("package")
        .and_then(Item::as_str)
        .unwrap_or(dep_key)
        .to_string();
    let path = tbl.get("path").and_then(Item::as_str).map(PathBuf::from);
    let features = tbl
        .get("features")
        .and_then(Item::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    let default_features = tbl.get("default-features").and_then(Item::as_bool).unwrap_or(true);
    let optional = tbl.get("optional").and_then(Item::as_bool).unwrap_or(false);
    (package, path, features, default_features, optional)
}

fn resolve_target_crate(
    members: &BTreeMap<String, MemberPackage>,
    by_pkg_name: &BTreeMap<String, String>,
    start_dir: &Path,
    pkg_flag: Option<&str>,
) -> Result<String, String> {
    if let Some(raw_pkg) = pkg_flag {
        let pkg = raw_pkg.split('@').next().unwrap_or(raw_pkg);
        if let Some(crate_name) = by_pkg_name.get(pkg) {
            return Ok(crate_name.clone());
        }
        let norm = pkg.replace('-', "_");
        if members.contains_key(&norm) {
            return Ok(norm);
        }
        return Err(format!("package `{pkg}` not found in workspace"));
    }
    if let Some(found) = members.values().find(|m| m.dir == start_dir) {
        return Ok(found.crate_name.clone());
    }
    if members.len() == 1 {
        return Ok(members.keys().next().cloned().unwrap());
    }
    Err("could not resolve target package for test slicing".to_string())
}

/// Evaluates Cargo `[target.'<cfg>'.dependencies]` expressions against the host target.
pub fn host_matches_target_cfg(expr: &str) -> bool {
    let trimmed = expr.trim();
    if let Some(inner) = trimmed.strip_prefix("cfg(").and_then(|s| s.strip_suffix(')')) {
        return eval_cfg_expr(inner.trim());
    }
    // Raw target triple check.
    trimmed.contains(std::env::consts::OS) && trimmed.contains(std::env::consts::ARCH)
}

fn eval_cfg_expr(expr: &str) -> bool {
    let expr = expr.trim();
    if let Some(inner) = expr.strip_prefix("not(").and_then(|s| s.strip_suffix(')')) {
        return !eval_cfg_expr(inner);
    }
    if let Some(inner) = expr.strip_prefix("any(").and_then(|s| s.strip_suffix(')')) {
        return split_top_level_commas(inner).into_iter().any(eval_cfg_expr);
    }
    if let Some(inner) = expr.strip_prefix("all(").and_then(|s| s.strip_suffix(')')) {
        return split_top_level_commas(inner).into_iter().all(eval_cfg_expr);
    }
    match expr {
        "unix" => cfg!(unix),
        "windows" => cfg!(windows),
        _ => {
            if let Some((k, v)) = expr.split_once('=') {
                let k = k.trim();
                let v = v.trim().trim_matches('"');
                match k {
                    "target_os" => v == std::env::consts::OS,
                    "target_arch" => v == std::env::consts::ARCH,
                    "target_family" => v == std::env::consts::FAMILY,
                    _ => false,
                }
            } else {
                false
            }
        }
    }
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_common_cargo_target_cfg_expressions() {
        assert_eq!(host_matches_target_cfg("cfg(unix)"), cfg!(unix));
        assert_eq!(host_matches_target_cfg("cfg(windows)"), cfg!(windows));
        assert_eq!(
            host_matches_target_cfg("cfg(any(target_os = \"macos\", target_os = \"windows\"))"),
            cfg!(any(target_os = "macos", target_os = "windows"))
        );
        assert_eq!(
            host_matches_target_cfg("cfg(all(unix, not(target_os = \"linux\")))"),
            cfg!(all(unix, not(target_os = "linux")))
        );
    }

    #[test]
    fn strips_heavy_optional_features_from_light_workspace_dep() {
        let dir = std::env::temp_dir().join(format!("wz-slice-ws-{}-{}", std::process::id(), crate::session::epoch_micros()));
        std::fs::create_dir_all(dir.join("crates/host/src")).unwrap();
        std::fs::create_dir_all(dir.join("crates/app/src")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/*\"]\n").unwrap();
        std::fs::write(
            dir.join("crates/host/Cargo.toml"),
            "[package]\nname = \"my-host\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [features]\ndefault = []\ntauri-host = [\"dep:tauri\"]\n\
             [dependencies]\nserde = \"1\"\ntauri = { version = \"2\", optional = true }\n",
        )
        .unwrap();
        std::fs::write(dir.join("crates/host/src/lib.rs"), "pub struct Host;\n").unwrap();
        std::fs::write(
            dir.join("crates/app/Cargo.toml"),
            "[package]\nname = \"my-app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [dependencies]\nmy-host = { path = \"../host\", features = [\"tauri-host\"] }\n",
        )
        .unwrap();
        std::fs::write(dir.join("crates/app/src/lib.rs"), "pub use my_host::Host;\n").unwrap();

        let (ws, target) = WorkspaceInfo::discover(&dir, None, Some("my-app")).unwrap();
        assert_eq!(target, "my_app");
        assert!(!ws.is_heavy_workspace_crate("my_host"), "optional tauri must not mark host heavy");
        let dep = ws.dep_for_ident("my_app", "my_host").unwrap();
        assert_eq!(dep.features, vec!["tauri-host"]);
        let stripped = ws.strip_heavy_features_for_dep(dep);
        assert!(stripped.features.is_empty(), "tauri-host should be stripped");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
