//! Workspace-aware item-level AST reachability slicer for isolated single-module tests.
//!
//! Seeds from matched `#[test]` functions, walks `syn` AST references lazily across
//! modules and heavy sibling workspace crates, prunes unreferenced `use` leaves and
//! unreachable functions (never stubbing reachable bodies), rewrites relative
//! `include_str!`/`include_bytes!` paths and `env!("CARGO_MANIFEST_DIR")`, preserves
//! all `impl` blocks for retained types, and fails closed on any soundness hazard.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, ExprMacro, Item, ItemImpl, Macro, Path as SynPath, Type, UseTree};

use super::locate::{discover_crate_layout, CrateLayout, MatchedTest};
use super::workspace::{is_heavy_crate_name, DepSpec, WorkspaceInfo};

/// Reason slicing declined (always fails closed to normal `whizzler test`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SliceDecline {
    NoTests,
    TooManyFiles(usize),
    HeavyExternalDep(String),
    SoundnessHazard(String),
    ParseError(String),
    LayoutError(String),
}

impl std::fmt::Display for SliceDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTests => write!(f, "no matching unit tests found"),
            Self::TooManyFiles(n) => write!(f, "filter matches tests across {n} files"),
            Self::HeavyExternalDep(k) => write!(f, "retained test depends on heavy crate `{k}`"),
            Self::SoundnessHazard(why) => write!(f, "soundness guard: {why}"),
            Self::ParseError(why) => write!(f, "parse error: {why}"),
            Self::LayoutError(why) => write!(f, "layout error: {why}"),
        }
    }
}

/// Complete sliced workspace ready to materialize and compile.
#[derive(Clone, Debug)]
pub struct SlicePlan {
    pub primary_crate: String,
    pub orig_pkg_name: String,
    pub orig_pkg_dir: PathBuf,
    pub matched_tests: Vec<MatchedTest>,
    /// Primary crate plus any recursively sliced heavy workspace crates.
    pub crates: BTreeMap<String, SlicedCrate>,
}

/// One sliced crate (either the primary package or a recursively sliced heavy workspace dep).
#[derive(Clone, Debug)]
pub struct SlicedCrate {
    pub crate_name: String,
    pub pkg_name: String,
    pub edition: String,
    pub orig_dir: PathBuf,
    pub is_primary: bool,
    pub modules: BTreeMap<Vec<String>, SlicedModule>,
    pub external_deps: BTreeMap<String, DepSpec>,
    pub external_dev_deps: BTreeMap<String, DepSpec>,
    pub sliced_workspace_deps: BTreeSet<String>,
}

/// One sliced module inside a [`SlicedCrate`].
#[derive(Clone, Debug, Default)]
pub struct SlicedModule {
    pub uses: BTreeSet<String>,
    /// Retained items keyed by original item index to preserve declaration order.
    pub items: BTreeMap<usize, String>,
    pub is_cfg_test: bool,
    pub child_mods: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ModKey {
    crate_name: String,
    mod_path: Vec<String>,
}

#[derive(Clone, Debug)]
enum UseLeaf {
    Named {
        alias: String,
        segments: Vec<String>,
        vis_prefix: String,
        cfg_attrs: Vec<String>,
    },
    Glob {
        prefix: Vec<String>,
        vis_prefix: String,
        cfg_attrs: Vec<String>,
    },
}

struct ParsedModule {
    file: PathBuf,
    text: String,
    items: Vec<Item>,
    /// Name -> item indices (multiple items can share a name across namespaces, e.g. struct + fn/macro).
    by_name: BTreeMap<String, Vec<usize>>,
    /// Type name -> `Item::Impl` indices in this module.
    impls_for_type: BTreeMap<String, Vec<usize>>,
    /// Inline submodule name -> item index in `items`.
    inline_mods: BTreeMap<String, usize>,
    uses: Vec<UseLeaf>,
    is_cfg_test: bool,
    /// Ancestor/module custom cfg predicates permitted in this file.
    allowed_cfgs: BTreeSet<String>,
}

struct Slicer<'a> {
    ws: &'a WorkspaceInfo,
    primary_crate: String,
    layouts: BTreeMap<String, CrateLayout>,
    parsed: BTreeMap<ModKey, ParsedModule>,
    retained_items: BTreeMap<ModKey, BTreeSet<usize>>,
    retained_uses: BTreeMap<ModKey, BTreeSet<String>>,
    retained_types: BTreeSet<(String, Vec<String>, String)>,
    scanned_out_of_file_types: BTreeSet<(String, String)>,
    /// Resolved crate dependencies: `crate_name -> (ext_rust_name -> DepSpec)`.
    crate_deps: BTreeMap<String, BTreeMap<String, DepSpec>>,
    crate_dev_deps: BTreeMap<String, BTreeMap<String, DepSpec>>,
    /// Heavy workspace crates recursively sliced and depended upon by `crate_name`.
    sliced_ws_deps: BTreeMap<String, BTreeSet<String>>,
    /// First subpath segments accessed under `tokio::*` per crate (for safe feature narrowing).
    tokio_subpaths: BTreeMap<String, BTreeSet<String>>,
    worklist: VecDeque<(ModKey, usize)>,
    resolve_guard: BTreeSet<(ModKey, Vec<String>)>,
}

/// Builds a verified, fail-closed [`SlicePlan`] for `matched_tests` in `primary_crate`.
pub fn build_slice_plan(
    ws: &WorkspaceInfo,
    primary_crate: &str,
    primary_layout: CrateLayout,
    matched_tests: Vec<MatchedTest>,
) -> Result<SlicePlan, SliceDecline> {
    if matched_tests.is_empty() {
        return Err(SliceDecline::NoTests);
    }
    let unique_files: BTreeSet<&Path> = matched_tests.iter().map(|t| t.file.as_path()).collect();
    if unique_files.len() > 4 {
        return Err(SliceDecline::TooManyFiles(unique_files.len()));
    }

    let pkg = ws
        .members
        .get(primary_crate)
        .ok_or_else(|| SliceDecline::LayoutError(format!("unknown crate `{primary_crate}`")))?;

    let mut slicer = Slicer {
        ws,
        primary_crate: primary_crate.to_string(),
        layouts: BTreeMap::new(),
        parsed: BTreeMap::new(),
        retained_items: BTreeMap::new(),
        retained_uses: BTreeMap::new(),
        retained_types: BTreeSet::new(),
        scanned_out_of_file_types: BTreeSet::new(),
        crate_deps: BTreeMap::new(),
        crate_dev_deps: BTreeMap::new(),
        sliced_ws_deps: BTreeMap::new(),
        tokio_subpaths: BTreeMap::new(),
        worklist: VecDeque::new(),
        resolve_guard: BTreeSet::new(),
    };
    slicer.layouts.insert(primary_crate.to_string(), primary_layout);

    // Seed from every matched test (and all non-test helpers/imports inside its enclosing inline test mod).
    for test in &matched_tests {
        let key = ModKey {
            crate_name: primary_crate.to_string(),
            mod_path: test.mod_path.clone(),
        };
        slicer.ensure_module_parsed(&key)?;
        let indices_to_seed: Vec<usize> = {
            let pm = slicer
                .parsed
                .get(&key)
                .ok_or_else(|| SliceDecline::LayoutError(format!("module {:?} unavailable", key.mod_path)))?;
            let mut seeds = Vec::new();
            for (idx, item) in pm.items.iter().enumerate() {
                match item {
                    Item::Fn(func) if func.sig.ident == test.fn_name => seeds.push(idx),
                    // Keep test helpers/statics/types inside an inline `#[cfg(test)] mod`.
                    Item::Fn(func) if pm.is_cfg_test && !super::locate::has_test_attr(&func.attrs) => {
                        seeds.push(idx);
                    }
                    Item::Static(_) | Item::Const(_) | Item::Struct(_) | Item::Enum(_) | Item::Type(_)
                        if pm.is_cfg_test =>
                    {
                        seeds.push(idx);
                    }
                    _ => {}
                }
            }
            seeds
        };
        // If this is an inline `#[cfg(test)] mod tests`, keep its own `use super::*;` if present.
        if slicer.parsed.get(&key).is_some_and(|pm| pm.is_cfg_test) {
            let uses: Vec<UseLeaf> = slicer.parsed.get(&key).map(|pm| pm.uses.clone()).unwrap_or_default();
            for u in uses {
                if let UseLeaf::Glob { prefix, vis_prefix, .. } = u
                    && prefix == ["super"]
                {
                    slicer
                        .retained_uses
                        .entry(key.clone())
                        .or_default()
                        .insert(format!("{vis_prefix}use super::*;"));
                }
            }
        }
        for idx in indices_to_seed {
            slicer.retain_item(&key, idx);
        }
    }

    // Fixed-point reachability worklist.
    while let Some((mod_key, item_idx)) = slicer.worklist.pop_front() {
        slicer.process_retained_item(&mod_key, item_idx)?;
    }

    // Assemble final SlicedCrate map.
    let crates = slicer.assemble_crates()?;
    Ok(SlicePlan {
        primary_crate: primary_crate.to_string(),
        orig_pkg_name: pkg.pkg_name.clone(),
        orig_pkg_dir: pkg.dir.clone(),
        matched_tests,
        crates,
    })
}

impl<'a> Slicer<'a> {
    fn ensure_layout(&mut self, crate_name: &str) -> Result<(), SliceDecline> {
        if self.layouts.contains_key(crate_name) {
            return Ok(());
        }
        let pkg = self
            .ws
            .members
            .get(crate_name)
            .ok_or_else(|| SliceDecline::LayoutError(format!("workspace crate `{crate_name}` not found")))?;
        let lib_root = pkg
            .lib_root
            .as_deref()
            .ok_or_else(|| SliceDecline::LayoutError(format!("crate `{crate_name}` has no library target")))?;
        let layout = discover_crate_layout(lib_root).map_err(SliceDecline::LayoutError)?;
        self.layouts.insert(crate_name.to_string(), layout);
        Ok(())
    }

    fn ensure_module_parsed(&mut self, key: &ModKey) -> Result<(), SliceDecline> {
        if self.parsed.contains_key(key) {
            return Ok(());
        }
        self.ensure_layout(&key.crate_name)?;
        // Direct file module lookup first.
        if let Some(node) = self.layouts.get(&key.crate_name).and_then(|l| l.modules.get(&key.mod_path)).cloned() {
            let text = std::fs::read_to_string(&node.file)
                .map_err(|e| SliceDecline::ParseError(format!("{}: {e}", node.file.display())))?;
            let file = syn::parse_file(&text)
                .map_err(|e| SliceDecline::ParseError(format!("{}: {e}", node.file.display())))?;
            check_crate_inner_attrs(&file.attrs)?;
            let mut allowed_cfgs = BTreeSet::new();
            for g in &node.cfg_gates {
                allowed_cfgs.insert(g.clone());
            }
            let pm = build_parsed_module(node.file, text, file.items, false, allowed_cfgs);
            self.parsed.insert(key.clone(), pm);
            return Ok(());
        }
        // Otherwise walk up to the nearest parent file module and descend into inline `Item::Mod`s.
        let Some(last) = key.mod_path.last().cloned() else {
            return Err(SliceDecline::LayoutError(format!("crate `{}` has no root module", key.crate_name)));
        };
        let parent_key = ModKey {
            crate_name: key.crate_name.clone(),
            mod_path: key.mod_path[..key.mod_path.len() - 1].to_vec(),
        };
        self.ensure_module_parsed(&parent_key)?;
        let (file, text, items, is_cfg_test, allowed_cfgs) = {
            let parent = self
                .parsed
                .get(&parent_key)
                .ok_or_else(|| SliceDecline::LayoutError(format!("parent module {:?} missing", parent_key.mod_path)))?;
            let Some(&idx) = parent.inline_mods.get(&last) else {
                return Err(SliceDecline::LayoutError(format!(
                    "module {:?} not found in `{}`",
                    key.mod_path, key.crate_name
                )));
            };
            let Item::Mod(m) = &parent.items[idx] else {
                return Err(SliceDecline::LayoutError(format!("item `{last}` is not a module")));
            };
            let Some((_, inner_items)) = &m.content else {
                return Err(SliceDecline::LayoutError(format!("module `{last}` has no inline body")));
            };
            let is_cfg_test = parent.is_cfg_test || has_cfg_test(&m.attrs);
            (
                parent.file.clone(),
                parent.text.clone(),
                inner_items.clone(),
                is_cfg_test,
                parent.allowed_cfgs.clone(),
            )
        };
        let pm = build_parsed_module(file, text, items, is_cfg_test, allowed_cfgs);
        self.parsed.insert(key.clone(), pm);
        Ok(())
    }

    fn retain_item(&mut self, key: &ModKey, idx: usize) {
        let inserted = self.retained_items.entry(key.clone()).or_default().insert(idx);
        if inserted {
            self.worklist.push_back((key.clone(), idx));
        }
    }

    fn process_retained_item(&mut self, key: &ModKey, item_idx: usize) -> Result<(), SliceDecline> {
        let (item_clone, file_path, allowed_cfgs, type_defined) = {
            let pm = self
                .parsed
                .get(key)
                .ok_or_else(|| SliceDecline::LayoutError(format!("missing module {:?}", key.mod_path)))?;
            let item = pm.items[item_idx].clone();
            let type_def = defined_type_name(&item);
            (item, pm.file.clone(), pm.allowed_cfgs.clone(), type_def)
        };

        // Check item-level soundness guards.
        check_item_soundness(&item_clone, &allowed_cfgs)?;

        // When retaining a struct/enum/union, pull in ALL impl blocks for it in this module
        // and scan sibling files in the same crate for out-of-file trait impls.
        if let Some((type_name, is_non_private)) = type_defined {
            let type_id = (key.crate_name.clone(), key.mod_path.clone(), type_name.clone());
            if self.retained_types.insert(type_id) {
                let same_mod_impls = self
                    .parsed
                    .get(key)
                    .and_then(|pm| pm.impls_for_type.get(&type_name))
                    .cloned()
                    .unwrap_or_default();
                for impl_idx in same_mod_impls {
                    self.retain_item(key, impl_idx);
                }
                if is_non_private {
                    self.pull_out_of_file_trait_impls(&key.crate_name, &key.mod_path, &type_name)?;
                }
            }
        }

        // Collect all path, ident, macro, and attribute references from this item.
        let mut collector = RefCollector::new(&file_path);
        collector.visit_item(&item_clone);
        if let Some(hazard) = collector.hazard {
            return Err(SliceDecline::SoundnessHazard(hazard));
        }

        // Also keep safe std/core/alloc imports from this module (zero external deps, avoids missing trait methods like Ordering/Write).
        self.retain_std_uses(key);

        // Resolve multi-segment paths first, then unqualified idents & macros.
        for path in collector.paths {
            self.resolve_path(key, &path)?;
        }
        for ident in collector.idents {
            if !is_builtin_ident(&ident) {
                self.resolve_ident(key, &ident)?;
            }
        }
        for mac in collector.macros {
            if !is_builtin_macro(&mac) {
                self.resolve_path(key, &mac)?;
            }
        }
        Ok(())
    }

    fn retain_std_uses(&mut self, key: &ModKey) {
        let Some(pm) = self.parsed.get(key) else { return };
        let mut add = Vec::new();
        for u in &pm.uses {
            match u {
                UseLeaf::Named { alias, segments, vis_prefix, cfg_attrs } => {
                    if matches!(segments.first().map(String::as_str), Some("std" | "core" | "alloc"))
                        && cfg_attrs.is_empty()
                    {
                        add.push(format_use_named(vis_prefix, segments, alias));
                    }
                }
                UseLeaf::Glob { prefix, vis_prefix, cfg_attrs } => {
                    if matches!(prefix.first().map(String::as_str), Some("std" | "core" | "alloc"))
                        && cfg_attrs.is_empty()
                    {
                        add.push(format!("{vis_prefix}use {}::*;", prefix.join("::")));
                    }
                }
            }
        }
        let set = self.retained_uses.entry(key.clone()).or_default();
        for line in add {
            set.insert(line);
        }
    }

    fn pull_out_of_file_trait_impls(
        &mut self,
        crate_name: &str,
        def_mod: &[String],
        type_name: &str,
    ) -> Result<(), SliceDecline> {
        if !self.scanned_out_of_file_types.insert((crate_name.to_string(), type_name.to_string())) {
            return Ok(());
        }
        let candidates: Vec<(Vec<String>, PathBuf)> = self
            .layouts
            .get(crate_name)
            .map(|l| {
                l.modules
                    .values()
                    .filter(|n| n.mod_path != def_mod)
                    .map(|n| (n.mod_path.clone(), n.file.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let needle_type = memchr::memmem::Finder::new(type_name.as_bytes());
        let needle_impl = memchr::memmem::Finder::new(b"impl");
        for (mod_path, file) in candidates {
            let Ok(bytes) = std::fs::read(&file) else { continue };
            if needle_type.find(&bytes).is_none() || needle_impl.find(&bytes).is_none() {
                continue;
            }
            let sibling_key = ModKey {
                crate_name: crate_name.to_string(),
                mod_path,
            };
            if self.ensure_module_parsed(&sibling_key).is_err() {
                continue;
            }
            let trait_impls: Vec<usize> = self
                .parsed
                .get(&sibling_key)
                .map(|pm| {
                    pm.impls_for_type
                        .get(type_name)
                        .map(|idxs| {
                            idxs.iter()
                                .copied()
                                .filter(|&i| matches!(&pm.items[i], Item::Impl(im) if im.trait_.is_some()))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            for impl_idx in trait_impls {
                self.retain_item(&sibling_key, impl_idx);
            }
        }
        Ok(())
    }

    fn resolve_ident(&mut self, key: &ModKey, ident: &str) -> Result<(), SliceDecline> {
        // 1. Local item in this module.
        if let Some(indices) = self.parsed.get(key).and_then(|pm| pm.by_name.get(ident)).cloned() {
            for idx in indices {
                self.retain_item(key, idx);
            }
            return Ok(());
        }
        // 2. Named `use` import in this module.
        if let Some(UseLeaf::Named { alias, segments, vis_prefix, cfg_attrs }) =
            self.find_named_use(key, ident)
        {
            if cfg_attrs_blocks_heavy(&cfg_attrs) {
                return Ok(());
            }
            let use_line = format_use_named(&vis_prefix, &segments, &alias);
            self.retained_uses.entry(key.clone()).or_default().insert(use_line);
            return self.resolve_path(key, &segments);
        }
        // 3. Glob `use` in this module (e.g. `use super::*;` in `mod tests` or `protocol.rs`).
        let globs: Vec<UseLeaf> = self
            .parsed
            .get(key)
            .map(|pm| {
                pm.uses
                    .iter()
                    .filter(|u| matches!(u, UseLeaf::Glob { .. }))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        for g in globs {
            if let UseLeaf::Glob { prefix, vis_prefix, cfg_attrs } = g {
                if cfg_attrs_blocks_heavy(&cfg_attrs) {
                    continue;
                }
                let mut full = prefix.clone();
                full.push(ident.to_string());
                let require_visible = prefix != ["super"];
                if self.path_target_exists_in_local_or_ws(key, &full, require_visible)? {
                    if !self.parsed.get(key).is_some_and(|pm| pm.is_cfg_test && prefix == ["super"]) {
                        self.retained_uses
                            .entry(key.clone())
                            .or_default()
                            .insert(format!("{vis_prefix}use {};", full.join("::")));
                    }
                    return self.resolve_path(key, &full);
                }
            }
        }
        Ok(())
    }

    fn path_target_exists_in_local_or_ws(&mut self, key: &ModKey, segs: &[String], require_visible: bool) -> Result<bool, SliceDecline> {
        self.path_target_exists_depth(key, segs, require_visible, 0)
    }

    fn path_target_exists_depth(&mut self, key: &ModKey, segs: &[String], require_visible: bool, depth: u8) -> Result<bool, SliceDecline> {
        if segs.is_empty() || depth > 3 {
            return Ok(false);
        }
        let (mut target_mod, rest) = if matches!(segs[0].as_str(), "crate" | "self" | "super") {
            let Some(pair) = self.normalize_relative_path(key, segs) else {
                return Ok(false);
            };
            pair
        } else {
            // Bare module-relative glob like `pub use state::*;` starts at `key`.
            (key.clone(), segs.to_vec())
        };
        if rest.is_empty() {
            return Ok(false);
        }
        for sub in &rest[..rest.len() - 1] {
            if self.ensure_module_parsed(&target_mod).is_err() {
                return Ok(false);
            }
            if self.is_submodule_of(&target_mod, sub) {
                target_mod.mod_path.push(sub.clone());
            } else {
                return Ok(false);
            }
        }
        if self.ensure_module_parsed(&target_mod).is_err() {
            return Ok(false);
        }
        let leaf = &rest[rest.len() - 1];
        let found = self.parsed.get(&target_mod).is_some_and(|pm| {
            pm.by_name.contains_key(leaf)
                || pm.inline_mods.contains_key(leaf)
                || pm.uses.iter().any(|u| {
                    matches!(u, UseLeaf::Named { alias, vis_prefix, .. }
                        if alias == leaf && (!require_visible || !vis_prefix.is_empty()))
                })
        }) || self
            .layouts
            .get(&target_mod.crate_name)
            .and_then(|l| l.modules.get(&target_mod.mod_path))
            .is_some_and(|n| n.children.contains_key(leaf));
        if found {
            return Ok(true);
        }
        // Follow chained glob imports (e.g. `helpers` -> `use super::*;` -> `harness` -> `use protocol::*;`).
        let nested_globs: Vec<Vec<String>> = self
            .parsed
            .get(&target_mod)
            .map(|pm| {
                pm.uses
                    .iter()
                    .filter_map(|u| match u {
                        UseLeaf::Glob { prefix, vis_prefix, cfg_attrs }
                            if !cfg_attrs_blocks_heavy(cfg_attrs)
                                && (!require_visible || !vis_prefix.is_empty()) =>
                        {
                            Some(prefix.clone())
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        for mut prefix in nested_globs {
            let next_req_vis = prefix != ["super"];
            prefix.push(leaf.clone());
            if self.path_target_exists_depth(&target_mod, &prefix, next_req_vis, depth + 1)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn resolve_path(&mut self, key: &ModKey, segs: &[String]) -> Result<(), SliceDecline> {
        if segs.is_empty() {
            return Ok(());
        }
        let guard_key = (key.clone(), segs.to_vec());
        if !self.resolve_guard.insert(guard_key) {
            return Ok(());
        }
        let first = segs[0].as_str();
        if matches!(first, "std" | "core" | "alloc" | "Self") {
            return Ok(());
        }
        if segs.len() == 1 {
            return self.resolve_ident(key, first);
        }

        // Relative / crate-rooted paths.
        if matches!(first, "crate" | "self" | "super") {
            let Some((start_mod, rest)) = self.normalize_relative_path(key, segs) else {
                return Ok(());
            };
            return self.walk_in_crate(start_mod, &rest);
        }

        // Check if `first` is a submodule of `key`.
        if self.is_submodule_of(key, first) {
            let mut sub = key.clone();
            sub.mod_path.push(first.to_string());
            return self.walk_in_crate(sub, &segs[1..]);
        }

        // Check if `first` is a local item (e.g. `MyStruct::new` or `MyEnum::Variant`).
        if let Some(indices) = self.parsed.get(key).and_then(|pm| pm.by_name.get(first)).cloned() {
            for idx in indices {
                self.retain_item(key, idx);
            }
            return Ok(());
        }

        // Check if `first` is bound by a named `use` in `key`.
        if let Some(UseLeaf::Named { alias, segments, vis_prefix, cfg_attrs }) = self.find_named_use(key, first) {
            if cfg_attrs_blocks_heavy(&cfg_attrs) {
                return Ok(());
            }
            let use_line = format_use_named(&vis_prefix, &segments, &alias);
            self.retained_uses.entry(key.clone()).or_default().insert(use_line);
            let mut expanded = segments;
            expanded.extend_from_slice(&segs[1..]);
            return self.resolve_path(key, &expanded);
        }

        // Check external crate dependency on `key.crate_name` BEFORE glob imports
        // (Rust 2018+ extern prelude takes precedence over glob `use` re-exports).
        if self.ws.dep_for_ident(&key.crate_name, first).is_some() {
            return self.resolve_external_crate(&key.crate_name, first, &segs[1..]);
        }

        // Check glob `use` in `key` (e.g. `use super::*;` then `AgentCatalogScope::from_navigation`).
        let globs: Vec<UseLeaf> = self
            .parsed
            .get(key)
            .map(|pm| {
                pm.uses
                    .iter()
                    .filter(|u| matches!(u, UseLeaf::Glob { .. }))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        for g in globs {
            if let UseLeaf::Glob { prefix, vis_prefix, cfg_attrs } = g {
                if cfg_attrs_blocks_heavy(&cfg_attrs) {
                    continue;
                }
                let mut head = prefix.clone();
                head.push(first.to_string());
                let require_visible = prefix != ["super"];
                if self.path_target_exists_in_local_or_ws(key, &head, require_visible)? {
                    if !self.parsed.get(key).is_some_and(|pm| pm.is_cfg_test && prefix == ["super"]) {
                        self.retained_uses
                            .entry(key.clone())
                            .or_default()
                            .insert(format!("{vis_prefix}use {};", head.join("::")));
                    }
                    let mut full = head;
                    full.extend_from_slice(&segs[1..]);
                    return self.resolve_path(key, &full);
                }
            }
        }

        Ok(())
    }

    fn normalize_relative_path(&self, key: &ModKey, segs: &[String]) -> Option<(ModKey, Vec<String>)> {
        let mut mod_path = key.mod_path.clone();
        let mut idx = 0usize;
        match segs.first().map(String::as_str) {
            Some("crate") => {
                mod_path.clear();
                idx = 1;
            }
            Some("self") => {
                idx = 1;
            }
            Some("super") => {
                while segs.get(idx).map(String::as_str) == Some("super") {
                    if mod_path.is_empty() {
                        return None;
                    }
                    mod_path.pop();
                    idx += 1;
                }
            }
            _ => return None,
        }
        Some((
            ModKey {
                crate_name: key.crate_name.clone(),
                mod_path,
            },
            segs[idx..].to_vec(),
        ))
    }

    fn is_submodule_of(&self, key: &ModKey, name: &str) -> bool {
        self.parsed.get(key).is_some_and(|pm| pm.inline_mods.contains_key(name))
            || self
                .layouts
                .get(&key.crate_name)
                .and_then(|l| l.modules.get(&key.mod_path))
                .is_some_and(|n| n.children.contains_key(name))
    }

    fn walk_in_crate(&mut self, mut cur: ModKey, rest: &[String]) -> Result<(), SliceDecline> {
        let mut idx = 0usize;
        while idx < rest.len() {
            self.ensure_module_parsed(&cur)?;
            let seg = &rest[idx];

            // 1. Submodule (file or inline).
            if self.is_submodule_of(&cur, seg) {
                cur.mod_path.push(seg.clone());
                idx += 1;
                if idx == rest.len() {
                    // Caller imported the module itself (`use crate::foo::bar;`): ensure module exists.
                    let _ = self.ensure_module_parsed(&cur);
                    self.retained_items.entry(cur.clone()).or_default();
                }
                continue;
            }

            // 2. Local item (fn, struct, enum, const, static, type, trait, macro).
            if let Some(indices) = self.parsed.get(&cur).and_then(|pm| pm.by_name.get(seg)).cloned() {
                for i in indices {
                    self.retain_item(&cur, i);
                }
                return Ok(());
            }

            // 3. Re-export / `Item::Use` inside `cur` (e.g. `pub(crate) use whizzle_desktop_commands::shared_state;`).
            if let Some(UseLeaf::Named { alias, segments, vis_prefix, cfg_attrs }) = self.find_named_use(&cur, seg) {
                if cfg_attrs_blocks_heavy(&cfg_attrs) {
                    return Ok(());
                }
                let use_line = format_use_named(&vis_prefix, &segments, &alias);
                self.retained_uses.entry(cur.clone()).or_default().insert(use_line);
                let mut expanded = segments;
                expanded.extend_from_slice(&rest[idx + 1..]);
                return self.resolve_path(&cur, &expanded);
            }

            // 4. Glob re-export inside `cur` (e.g. `pub use state::*;` inside `whizzle-core/src/lib.rs`!).
            let globs: Vec<UseLeaf> = self
                .parsed
                .get(&cur)
                .map(|pm| {
                    pm.uses
                        .iter()
                        .filter(|u| matches!(u, UseLeaf::Glob { .. }))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            for g in globs {
                if let UseLeaf::Glob { prefix, vis_prefix, cfg_attrs } = g {
                    if cfg_attrs_blocks_heavy(&cfg_attrs) {
                        continue;
                    }
                    let mut candidate = prefix.clone();
                    candidate.push(seg.clone());
                    let require_visible = prefix != ["super"];
                    if self.path_target_exists_in_local_or_ws(&cur, &candidate, require_visible)? {
                        self.retained_uses
                            .entry(cur.clone())
                            .or_default()
                            .insert(format!("{vis_prefix}use {};", candidate.join("::")));
                        let mut full = candidate;
                        full.extend_from_slice(&rest[idx + 1..]);
                        return self.resolve_path(&cur, &full);
                    }
                }
            }
            return Ok(());
        }
        Ok(())
    }

    fn resolve_external_crate(
        &mut self,
        from_crate: &str,
        ext_ident: &str,
        rest: &[String],
    ) -> Result<(), SliceDecline> {
        let Some(dep) = self.ws.dep_for_ident(from_crate, ext_ident).cloned() else {
            return Ok(());
        };
        // Check if this dependency is a workspace member.
        if let Some(member) = self.ws.workspace_member_for_dep(&dep) {
            let member_crate = member.crate_name.clone();
            if self.ws.should_slice_workspace_crate(&member_crate) {
                // Recurse item-level slicing into the sibling workspace crate!
                self.sliced_ws_deps
                    .entry(from_crate.to_string())
                    .or_default()
                    .insert(member_crate.clone());
                self.ensure_layout(&member_crate)?;
                let target_root = ModKey {
                    crate_name: member_crate,
                    mod_path: Vec::new(),
                };
                if rest.is_empty() {
                    self.ensure_module_parsed(&target_root)?;
                    self.retained_items.entry(target_root).or_default();
                    return Ok(());
                }
                return self.walk_in_crate(target_root, rest);
            }
            // Tiny leaf workspace crate: strip any heavy optional features (e.g. `tauri-host`).
            let clean_dep = self.ws.strip_heavy_features_for_dep(&dep);
            if self.ws.is_dev_dep_only(from_crate, ext_ident) {
                self.crate_dev_deps
                    .entry(from_crate.to_string())
                    .or_default()
                    .insert(clean_dep.rust_name.clone(), clean_dep);
            } else {
                self.crate_deps
                    .entry(from_crate.to_string())
                    .or_default()
                    .insert(clean_dep.rust_name.clone(), clean_dep);
            }
            return Ok(());
        }

        // Third-party crate: reject if heavy native/GUI crate was genuinely reached by the test.
        if is_heavy_crate_name(&dep.package) || is_heavy_crate_name(&dep.dep_key) {
            return Err(SliceDecline::HeavyExternalDep(dep.package));
        }
        if dep.package == "tokio" {
            let sub = rest.first().cloned().unwrap_or_else(|| "*".to_string());
            self.tokio_subpaths.entry(from_crate.to_string()).or_default().insert(sub);
        }
        if self.ws.is_dev_dep_only(from_crate, ext_ident) {
            self.crate_dev_deps
                .entry(from_crate.to_string())
                .or_default()
                .insert(dep.rust_name.clone(), dep);
        } else {
            self.crate_deps
                .entry(from_crate.to_string())
                .or_default()
                .insert(dep.rust_name.clone(), dep);
        }
        Ok(())
    }

    fn find_named_use(&self, key: &ModKey, ident: &str) -> Option<UseLeaf> {
        self.parsed.get(key)?.uses.iter().find_map(|u| match u {
            UseLeaf::Named { alias, .. } if alias == ident => Some(u.clone()),
            _ => None,
        })
    }

    fn assemble_crates(&self) -> Result<BTreeMap<String, SlicedCrate>, SliceDecline> {
        let mut needed_crates = BTreeSet::new();
        needed_crates.insert(self.primary_crate.clone());
        for deps in self.sliced_ws_deps.values() {
            needed_crates.extend(deps.iter().cloned());
        }
        for key in self.retained_items.keys().chain(self.retained_uses.keys()) {
            needed_crates.insert(key.crate_name.clone());
        }

        let mut out = BTreeMap::new();
        for crate_name in needed_crates {
            let pkg = self
                .ws
                .members
                .get(&crate_name)
                .ok_or_else(|| SliceDecline::LayoutError(format!("missing workspace member `{crate_name}`")))?;
            let mut modules: BTreeMap<Vec<String>, SlicedModule> = BTreeMap::new();
            modules.entry(Vec::new()).or_default();

            // Gather every ModKey belonging to this crate.
            let mut mod_keys: BTreeSet<Vec<String>> = BTreeSet::new();
            for key in self.retained_items.keys().chain(self.retained_uses.keys()) {
                if key.crate_name == crate_name {
                    // Register module and all its ancestors so the nested `mod` tree is connected.
                    let mut cur = Vec::new();
                    mod_keys.insert(cur.clone());
                    for seg in &key.mod_path {
                        cur.push(seg.clone());
                        mod_keys.insert(cur.clone());
                    }
                }
            }

            for mod_path in &mod_keys {
                let entry = modules.entry(mod_path.clone()).or_default();
                let key = ModKey {
                    crate_name: crate_name.clone(),
                    mod_path: mod_path.clone(),
                };
                if let Some(uses) = self.retained_uses.get(&key) {
                    entry.uses.extend(uses.iter().cloned());
                }
                if let Some(pm) = self.parsed.get(&key) {
                    entry.is_cfg_test = pm.is_cfg_test;
                    if let Some(indices) = self.retained_items.get(&key) {
                        for &idx in indices {
                            let raw = extract_and_rewrite_item_source(
                                &pm.items[idx],
                                &pm.text,
                                &pm.file,
                                &pkg.dir,
                            )?;
                            entry.items.insert(idx, raw);
                        }
                    }
                }
                if let Some((last, parent)) = mod_path.split_last() {
                    modules.entry(parent.to_vec()).or_default().child_mods.insert(last.clone());
                }
            }

            let mut external_deps = self.crate_deps.get(&crate_name).cloned().unwrap_or_default();
            let mut external_dev_deps = self.crate_dev_deps.get(&crate_name).cloned().unwrap_or_default();
            // Narrow `tokio` to `features = ["sync"]` when every retained reference only uses `tokio::sync::*`,
            // avoiding `tokio-macros`, `mio`, `socket2`, and `signal-hook-registry` on cold builds.
            if let Some(subpaths) = self.tokio_subpaths.get(&crate_name)
                && !subpaths.is_empty()
                && subpaths.iter().all(|s| s == "sync")
            {
                if let Some(spec) = external_deps.get_mut("tokio") {
                    narrow_tokio_sync_only(spec);
                }
                if let Some(spec) = external_dev_deps.get_mut("tokio") {
                    narrow_tokio_sync_only(spec);
                }
            }

            out.insert(
                crate_name.clone(),
                SlicedCrate {
                    crate_name: crate_name.clone(),
                    pkg_name: pkg.pkg_name.clone(),
                    edition: pkg.edition.clone(),
                    orig_dir: pkg.dir.clone(),
                    is_primary: crate_name == self.primary_crate,
                    modules,
                    external_deps,
                    external_dev_deps,
                    sliced_workspace_deps: self.sliced_ws_deps.get(&crate_name).cloned().unwrap_or_default(),
                },
            );
        }
        Ok(out)
    }
}

/// Renders a [`SlicedCrate`] into a single self-contained `src/lib.rs` preserving the
/// exact original module hierarchy so `super::`, `crate::`, and test names match verbatim.
pub fn render_crate_lib_rs(sliced: &SlicedCrate) -> String {
    let mut out = String::new();
    out.push_str("#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_parens, non_snake_case, non_camel_case_types)]\n\n");
    render_module_body(sliced, &[], 0, &mut out);
    out
}

fn render_module_body(sliced: &SlicedCrate, mod_path: &[String], indent: usize, out: &mut String) {
    let pad = "    ".repeat(indent);
    if let Some(m) = sliced.modules.get(mod_path) {
        for u in &m.uses {
            out.push_str(&pad);
            out.push_str(u);
            out.push('\n');
        }
        if !m.uses.is_empty() {
            out.push('\n');
        }
        for src in m.items.values() {
            for line in src.lines() {
                out.push_str(&pad);
                out.push_str(line);
                out.push('\n');
            }
            out.push('\n');
        }
        for child in &m.child_mods {
            let mut child_path = mod_path.to_vec();
            child_path.push(child.clone());
            let is_cfg_test = sliced.modules.get(&child_path).is_some_and(|c| c.is_cfg_test);
            if is_cfg_test {
                out.push_str(&pad);
                out.push_str("#[cfg(test)]\n");
            }
            let vis = if is_cfg_test {
                ""
            } else if !sliced.is_primary {
                "pub "
            } else {
                "pub(crate) "
            };
            out.push_str(&pad);
            out.push_str(&format!("{vis}mod {child} {{\n"));
            render_module_body(sliced, &child_path, indent + 1, out);
            out.push_str(&pad);
            out.push_str("}\n\n");
        }
    }
}

fn build_parsed_module(
    file: PathBuf,
    text: String,
    items: Vec<Item>,
    is_cfg_test: bool,
    allowed_cfgs: BTreeSet<String>,
) -> ParsedModule {
    let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut impls_for_type: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut inline_mods: BTreeMap<String, usize> = BTreeMap::new();
    let mut uses = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        match item {
            Item::Fn(f) => by_name.entry(f.sig.ident.to_string()).or_default().push(idx),
            Item::Struct(s) => by_name.entry(s.ident.to_string()).or_default().push(idx),
            Item::Enum(e) => by_name.entry(e.ident.to_string()).or_default().push(idx),
            Item::Union(u) => by_name.entry(u.ident.to_string()).or_default().push(idx),
            Item::Const(c) => by_name.entry(c.ident.to_string()).or_default().push(idx),
            Item::Static(s) => by_name.entry(s.ident.to_string()).or_default().push(idx),
            Item::Type(t) => by_name.entry(t.ident.to_string()).or_default().push(idx),
            Item::Trait(t) => by_name.entry(t.ident.to_string()).or_default().push(idx),
            Item::Macro(m) => {
                if let Some(ident) = &m.ident {
                    by_name.entry(ident.to_string()).or_default().push(idx);
                } else {
                    // Index top-level identifiers inside item-position macro invocations
                    // (e.g. `opaque_id!(ProjectId);`) so referencing `ProjectId` pulls both
                    // the invocation and its `macro_rules!` definition cleanly.
                    for tt in m.mac.tokens.clone() {
                        if let proc_macro2::TokenTree::Ident(id) = tt {
                            let name = id.to_string();
                            if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                                by_name.entry(name).or_default().push(idx);
                            }
                        }
                    }
                }
            }
            Item::Impl(im) => {
                if let Some(name) = impl_self_type_name(im) {
                    impls_for_type.entry(name).or_default().push(idx);
                }
            }
            Item::Mod(m) if m.content.is_some() => {
                let name = m.ident.to_string().trim_start_matches("r#").to_string();
                inline_mods.insert(name, idx);
            }
            Item::Use(u) => {
                let vis_prefix = render_vis_prefix(&u.vis, &text);
                let cfg_attrs = extract_cfg_attr_strings(&u.attrs);
                flatten_use_tree(&u.tree, &mut Vec::new(), &vis_prefix, &cfg_attrs, &mut uses);
            }
            _ => {}
        }
    }

    ParsedModule {
        file,
        text,
        items,
        by_name,
        impls_for_type,
        inline_mods,
        uses,
        is_cfg_test,
        allowed_cfgs,
    }
}

fn render_vis_prefix(vis: &syn::Visibility, text: &str) -> String {
    match vis {
        syn::Visibility::Inherited => String::new(),
        other => {
            let range = other.span().byte_range();
            text.get(range)
                .map(|s| format!("{} ", s.trim()))
                .unwrap_or_else(|| "pub(crate) ".to_string())
        }
    }
}

fn extract_cfg_attr_strings(attrs: &[Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("cfg"))
        .filter_map(|a| a.meta.require_list().ok().map(|l| l.tokens.to_string()))
        .collect()
}

fn cfg_attrs_blocks_heavy(cfg_attrs: &[String]) -> bool {
    cfg_attrs.iter().any(|c| c.contains("tauri-host") || c.contains("cef-runtime"))
}

fn flatten_use_tree(
    tree: &UseTree,
    prefix: &mut Vec<String>,
    vis_prefix: &str,
    cfg_attrs: &[String],
    out: &mut Vec<UseLeaf>,
) {
    match tree {
        UseTree::Path(p) => {
            prefix.push(p.ident.to_string());
            flatten_use_tree(&p.tree, prefix, vis_prefix, cfg_attrs, out);
            prefix.pop();
        }
        UseTree::Name(n) => {
            let name = n.ident.to_string();
            let mut segs = prefix.clone();
            if name == "self" {
                if let Some(alias) = segs.last().cloned() {
                    out.push(UseLeaf::Named {
                        alias,
                        segments: segs,
                        vis_prefix: vis_prefix.to_string(),
                        cfg_attrs: cfg_attrs.to_vec(),
                    });
                }
            } else {
                segs.push(name.clone());
                out.push(UseLeaf::Named {
                    alias: name,
                    segments: segs,
                    vis_prefix: vis_prefix.to_string(),
                    cfg_attrs: cfg_attrs.to_vec(),
                });
            }
        }
        UseTree::Rename(r) => {
            let orig = r.ident.to_string();
            let mut segs = prefix.clone();
            if orig != "self" {
                segs.push(orig);
            }
            out.push(UseLeaf::Named {
                alias: r.rename.to_string(),
                segments: segs,
                vis_prefix: vis_prefix.to_string(),
                cfg_attrs: cfg_attrs.to_vec(),
            });
        }
        UseTree::Glob(_) => {
            out.push(UseLeaf::Glob {
                prefix: prefix.clone(),
                vis_prefix: vis_prefix.to_string(),
                cfg_attrs: cfg_attrs.to_vec(),
            });
        }
        UseTree::Group(g) => {
            for item in &g.items {
                flatten_use_tree(item, prefix, vis_prefix, cfg_attrs, out);
            }
        }
    }
}

fn format_use_named(vis_prefix: &str, segments: &[String], alias: &str) -> String {
    let path = segments.join("::");
    if segments.last().map(String::as_str) == Some(alias) {
        format!("{vis_prefix}use {path};")
    } else {
        format!("{vis_prefix}use {path} as {alias};")
    }
}

fn impl_self_type_name(im: &ItemImpl) -> Option<String> {
    type_head_ident(&im.self_ty)
}

fn type_head_ident(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(tp) => tp.path.segments.last().map(|s| s.ident.to_string()),
        Type::Reference(r) => type_head_ident(&r.elem),
        Type::Group(g) => type_head_ident(&g.elem),
        Type::Paren(p) => type_head_ident(&p.elem),
        _ => None,
    }
}

fn defined_type_name(item: &Item) -> Option<(String, bool)> {
    match item {
        Item::Struct(s) => Some((s.ident.to_string(), !matches!(s.vis, syn::Visibility::Inherited))),
        Item::Enum(e) => Some((e.ident.to_string(), !matches!(e.vis, syn::Visibility::Inherited))),
        Item::Union(u) => Some((u.ident.to_string(), !matches!(u.vis, syn::Visibility::Inherited))),
        _ => None,
    }
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        a.path().is_ident("cfg")
            && a.meta
                .require_list()
                .ok()
                .is_some_and(|l| l.tokens.to_string().trim() == "test")
    })
}

fn check_crate_inner_attrs(attrs: &[Attribute]) -> Result<(), SliceDecline> {
    for attr in attrs {
        if attr.path().is_ident("feature") {
            return Err(SliceDecline::SoundnessHazard("crate uses unstable #![feature(...)]".into()));
        }
    }
    Ok(())
}

fn check_item_soundness(item: &Item, allowed_cfgs: &BTreeSet<String>) -> Result<(), SliceDecline> {
    if matches!(item, Item::ForeignMod(_)) {
        return Err(SliceDecline::SoundnessHazard("retained item uses extern FFI block".into()));
    }
    let attrs = item_attrs(item);
    for attr in attrs {
        let segs: Vec<String> = attr.path().segments.iter().map(|s| s.ident.to_string()).collect();
        if let Some(last) = segs.last().map(String::as_str)
            && matches!(last, "link" | "ctor" | "distributed_slice" | "no_mangle" | "export_name")
        {
            return Err(SliceDecline::SoundnessHazard(format!("retained item uses #[{last}]")));
        }
        if attr.path().is_ident("cfg")
            && let Ok(list) = attr.meta.require_list()
        {
            let expr = list.tokens.to_string();
            if !cfg_is_standard_or_allowed(&expr, allowed_cfgs) {
                return Err(SliceDecline::SoundnessHazard(format!("custom #[cfg({expr})] on retained item")));
            }
        }
    }
    Ok(())
}

fn cfg_is_standard_or_allowed(expr: &str, allowed: &BTreeSet<String>) -> bool {
    let trimmed = expr.trim();
    if allowed.contains(trimmed) {
        return true;
    }
    // Strip quoted string literal values (e.g. `feature = "tauri-host"`, `target_os = "macos"`)
    // so only actual cfg predicate identifiers are checked.
    let mut unquoted = String::with_capacity(trimmed.len());
    let mut in_str = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
            unquoted.push(' ');
        } else {
            unquoted.push(ch);
        }
    }
    for tok in unquoted.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if tok.is_empty() {
            continue;
        }
        let standard = matches!(
            tok,
            "test"
                | "debug_assertions"
                | "unix"
                | "windows"
                | "all"
                | "any"
                | "not"
                | "feature"
                | "target_os"
                | "target_arch"
                | "target_env"
                | "target_family"
                | "target_endian"
                | "target_pointer_width"
                | "target_vendor"
                | "target_feature"
                | "doctest"
                | "miri"
        );
        if !standard {
            return false;
        }
    }
    true
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::ExternCrate(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::ForeignMod(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::TraitAlias(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

/// Extracts an item's verbatim source text, rewriting literal `include_str!`/`include_bytes!`
/// relative paths and `env!("CARGO_MANIFEST_DIR")` cleanly to canonical absolute paths.
fn extract_and_rewrite_item_source(
    item: &Item,
    full_text: &str,
    src_file: &Path,
    orig_pkg_dir: &Path,
) -> Result<String, SliceDecline> {
    let range = item.span().byte_range();
    let Some(base_src) = full_text.get(range.clone()) else {
        return Err(SliceDecline::ParseError(format!("invalid byte span in {}", src_file.display())));
    };
    let mut rewriter = PathRewriter {
        src_dir: src_file.parent().unwrap_or_else(|| Path::new(".")),
        orig_pkg_dir,
        base_start: range.start,
        replacements: Vec::new(),
        hazard: None,
    };
    rewriter.visit_item(item);
    if let Some(h) = rewriter.hazard {
        return Err(SliceDecline::SoundnessHazard(h));
    }
    if rewriter.replacements.is_empty() {
        return Ok(base_src.to_string());
    }
    // Apply replacements from right to left so byte offsets stay valid.
    rewriter.replacements.sort_by_key(|a| std::cmp::Reverse(a.0.start));
    let mut buf = base_src.to_string();
    for (rel_range, replacement) in rewriter.replacements {
        if rel_range.end <= buf.len() && rel_range.start <= rel_range.end {
            buf.replace_range(rel_range, &replacement);
        }
    }
    Ok(buf)
}

struct PathRewriter<'a> {
    src_dir: &'a Path,
    orig_pkg_dir: &'a Path,
    base_start: usize,
    replacements: Vec<(std::ops::Range<usize>, String)>,
    hazard: Option<String>,
}

impl<'ast> Visit<'ast> for PathRewriter<'_> {
    fn visit_macro(&mut self, mac: &'ast Macro) {
        if self.hazard.is_some() {
            return;
        }
        let name = mac.path.segments.last().map(|s| s.ident.to_string()).unwrap_or_default();
        self.handle_macro_call(&name, mac.span().byte_range(), &mac.tokens);
        self.scan_nested_macros(&mac.tokens);
        visit::visit_macro(self, mac);
    }
}

impl PathRewriter<'_> {
    fn handle_macro_call(&mut self, name: &str, full_span: std::ops::Range<usize>, tokens: &proc_macro2::TokenStream) {
        if self.hazard.is_some() {
            return;
        }
        if matches!(name, "include_str" | "include_bytes" | "include") {
            let Ok(lit) = syn::parse2::<syn::LitStr>(tokens.clone()) else {
                self.hazard = Some(format!("non-literal {name}!() in retained item"));
                return;
            };
            let rel = lit.value();
            let resolved = self.src_dir.join(&rel);
            let Ok(canon) = std::fs::canonicalize(&resolved) else {
                self.hazard = Some(format!("{name}!({rel:?}) target missing at {}", resolved.display()));
                return;
            };
            let lit_span = lit.span().byte_range();
            if lit_span.start >= self.base_start {
                let rel_range = (lit_span.start - self.base_start)..(lit_span.end - self.base_start);
                let escaped = serde_json::to_string(&canon.to_string_lossy().as_ref()).unwrap_or_default();
                self.replacements.push((rel_range, escaped));
            }
        } else if matches!(name, "env" | "option_env") {
            if let Ok(lit) = syn::parse2::<syn::LitStr>(tokens.clone()) {
                let var = lit.value();
                if var == "CARGO_MANIFEST_DIR" {
                    if full_span.start >= self.base_start {
                        let rel_range = (full_span.start - self.base_start)..(full_span.end - self.base_start);
                        let escaped =
                            serde_json::to_string(&self.orig_pkg_dir.to_string_lossy().as_ref()).unwrap_or_default();
                        let replacement = if name == "option_env" {
                            format!("Some({escaped})")
                        } else {
                            escaped
                        };
                        self.replacements.push((rel_range, replacement));
                    }
                } else if !var.starts_with("CARGO_PKG_") {
                    self.hazard = Some(format!("retained item reads compile-time {name}!({var:?})"));
                }
            } else {
                self.hazard = Some(format!("non-literal {name}!() in retained item"));
            }
        }
    }

    fn scan_nested_macros(&mut self, stream: &proc_macro2::TokenStream) {
        let trees: Vec<proc_macro2::TokenTree> = stream.clone().into_iter().collect();
        let mut i = 0usize;
        while i < trees.len() && self.hazard.is_none() {
            if i + 2 < trees.len()
                && let proc_macro2::TokenTree::Ident(id) = &trees[i]
                && let proc_macro2::TokenTree::Punct(p) = &trees[i + 1]
                && p.as_char() == '!'
                && let proc_macro2::TokenTree::Group(g) = &trees[i + 2]
            {
                let name = id.to_string();
                let span = id.span().byte_range().start..g.span().byte_range().end;
                self.handle_macro_call(&name, span, &g.stream());
                self.scan_nested_macros(&g.stream());
                i += 3;
                continue;
            }
            if let proc_macro2::TokenTree::Group(g) = &trees[i] {
                self.scan_nested_macros(&g.stream());
            }
            i += 1;
        }
    }
}

struct RefCollector<'a> {
    _file: &'a Path,
    paths: Vec<Vec<String>>,
    idents: BTreeSet<String>,
    macros: Vec<Vec<String>>,
    hazard: Option<String>,
}

impl<'a> RefCollector<'a> {
    fn new(file: &'a Path) -> Self {
        Self {
            _file: file,
            paths: Vec::new(),
            idents: BTreeSet::new(),
            macros: Vec::new(),
            hazard: None,
        }
    }

    fn record_path(&mut self, p: &SynPath) {
        let segs: Vec<String> = p.segments.iter().map(|s| s.ident.to_string()).collect();
        if segs.is_empty() {
            return;
        }
        if matches!(segs.first().map(String::as_str), Some("inventory" | "linkme")) {
            self.hazard = Some(format!("retained item references static registry `{}`", segs[0]));
            return;
        }
        if segs.len() == 1 {
            self.idents.insert(segs[0].clone());
        } else {
            self.paths.push(segs);
        }
    }
}

impl<'ast> Visit<'ast> for RefCollector<'_> {
    fn visit_path(&mut self, p: &'ast SynPath) {
        self.record_path(p);
        visit::visit_path(self, p);
    }

    fn visit_expr_macro(&mut self, m: &'ast ExprMacro) {
        self.visit_macro(&m.mac);
        visit::visit_expr_macro(self, m);
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        let segs: Vec<String> = mac.path.segments.iter().map(|s| s.ident.to_string()).collect();
        if !segs.is_empty() {
            let last = segs.last().map(String::as_str).unwrap_or_default();
            if matches!(last, "inventory" | "linkme" | "distributed_slice") {
                self.hazard = Some(format!("retained item invokes `{last}!`"));
            }
            self.macros.push(segs);
        }
        // Scan macro token trees for path/ident references (e.g. inside `json!({ "k": MY_CONST })` or `assert_eq!(foo(), bar)`).
        scan_token_stream_refs(&mac.tokens, &mut self.paths, &mut self.idents);
        visit::visit_macro(self, mac);
    }

    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        let segs: Vec<String> = attr.path().segments.iter().map(|s| s.ident.to_string()).collect();
        if segs.len() > 1 {
            self.paths.push(segs);
        } else if let Some(first) = segs.first() {
            if first == "derive"
                && let Ok(list) = attr.meta.require_list()
            {
                scan_token_stream_refs(&list.tokens, &mut self.paths, &mut self.idents);
            } else if !is_builtin_attr(first) {
                self.idents.insert(first.clone());
            }
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        visit::visit_expr(self, expr);
    }
}

/// Walks a raw `proc_macro2::TokenStream` (macro arguments / `#[derive(...)]`) to recover
/// path chains (`a::b::c`) and standalone identifiers.
fn scan_token_stream_refs(
    stream: &proc_macro2::TokenStream,
    paths: &mut Vec<Vec<String>>,
    idents: &mut BTreeSet<String>,
) {
    let tokens: Vec<proc_macro2::TokenTree> = stream.clone().into_iter().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        match &tokens[i] {
            proc_macro2::TokenTree::Group(g) => {
                scan_token_stream_refs(&g.stream(), paths, idents);
                i += 1;
            }
            proc_macro2::TokenTree::Ident(id) => {
                let mut chain = vec![id.to_string()];
                let mut j = i + 1;
                while j + 2 < tokens.len() {
                    let is_colon1 = matches!(&tokens[j], proc_macro2::TokenTree::Punct(p) if p.as_char() == ':');
                    let is_colon2 = matches!(&tokens[j + 1], proc_macro2::TokenTree::Punct(p) if p.as_char() == ':');
                    if is_colon1
                        && is_colon2
                        && let proc_macro2::TokenTree::Ident(next_id) = &tokens[j + 2]
                    {
                        chain.push(next_id.to_string());
                        j += 3;
                        continue;
                    }
                    break;
                }
                if chain.len() > 1 {
                    paths.push(chain);
                } else {
                    idents.insert(chain.pop().unwrap());
                }
                i = j;
            }
            _ => i += 1,
        }
    }
}

fn is_builtin_ident(s: &str) -> bool {
    matches!(
        s,
        "bool" | "char" | "str" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"
            | "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "f32" | "f64"
            | "Option" | "Some" | "None" | "Result" | "Ok" | "Err" | "Vec" | "String" | "Box"
            | "Clone" | "Copy" | "Debug" | "Default" | "Drop" | "Eq" | "PartialEq" | "Ord" | "PartialOrd"
            | "Hash" | "Send" | "Sync" | "Sized" | "Unpin" | "Fn" | "FnMut" | "FnOnce"
            | "Iterator" | "IntoIterator" | "From" | "Into" | "TryFrom" | "TryInto" | "AsRef" | "AsMut"
            | "ToOwned" | "ToString" | "Self" | "self" | "super" | "crate" | "true" | "false" | "let" | "mut"
    )
}

fn is_builtin_macro(segs: &[String]) -> bool {
    segs.len() == 1
        && matches!(
            segs[0].as_str(),
            "macro_rules" | "assert" | "assert_eq" | "assert_ne" | "debug_assert" | "debug_assert_eq" | "debug_assert_ne"
                | "format" | "format_args" | "print" | "println" | "eprint" | "eprintln" | "write" | "writeln"
                | "vec" | "panic" | "todo" | "unimplemented" | "unreachable" | "matches" | "cfg"
                | "include_str" | "include_bytes" | "include" | "env" | "option_env" | "concat" | "stringify"
                | "file" | "line" | "column" | "module_path" | "compile_error" | "dbg" | "thread_local"
        )
}

fn narrow_tokio_sync_only(spec: &mut DepSpec) {
    spec.default_features = false;
    spec.features = vec!["sync".to_string()];
    let mut arr = toml_edit::Array::new();
    arr.push("sync");
    if let Some(ver) = spec.raw_item.as_str().map(str::to_string) {
        let mut it = toml_edit::InlineTable::new();
        it.insert("version", toml_edit::Value::from(ver));
        it.insert("default-features", toml_edit::Value::from(false));
        it.insert("features", toml_edit::Value::Array(arr));
        spec.raw_item = toml_edit::Item::Value(toml_edit::Value::InlineTable(it));
    } else if let Some(tbl) = spec.raw_item.as_inline_table_mut() {
        tbl.insert("default-features", toml_edit::Value::from(false));
        tbl.insert("features", toml_edit::Value::Array(arr));
    } else if let Some(tbl) = spec.raw_item.as_table_mut() {
        tbl.insert("default-features", toml_edit::Item::Value(toml_edit::Value::from(false)));
        tbl.insert("features", toml_edit::Item::Value(toml_edit::Value::Array(arr)));
    }
}

fn is_builtin_attr(s: &str) -> bool {
    matches!(
        s,
        "test" | "ignore" | "should_panic" | "cfg" | "cfg_attr" | "allow" | "warn" | "deny" | "forbid"
            | "expect" | "doc" | "derive" | "inline" | "cold" | "must_use" | "deprecated" | "repr"
            | "serde" | "path" | "automatically_derived" | "non_exhaustive" | "track_caller"
    )
}
