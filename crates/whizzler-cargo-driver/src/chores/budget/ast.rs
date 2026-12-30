//! Fast parallel AST scanner for `whizzler budget`.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

use proc_macro2::{TokenStream, TokenTree};
use syn::visit::{self, Visit};
use syn::{
    Attribute, Block, Expr, ExprForLoop, ExprLoop, ExprMacro, ExprMethodCall, ExprWhile,
    GenericParam, ImplItem, ImplItemFn, Item, ItemFn, ItemImpl, ItemMod, ItemTrait, Macro, Meta,
    Signature, StmtMacro, TraitItem, Type, Visibility,
};

use super::Finding;
use super::cache::{self, AstCache, CachedFileScan, StatStamp};
use super::graph::WorkspaceCrate;

/// File count threshold for flagging a monolithic crate.
pub const MONOLITH_FILES_THRESHOLD: usize = 40;
/// LOC threshold for flagging a monolithic crate.
pub const MONOLITH_LOC_THRESHOLD: usize = 15_000;
/// `pub_items * rdeps` threshold for flagging high public-API fan-out.
pub const PUB_FANOUT_THRESHOLD: usize = 100;
/// Minimum body line span to flag a cross-crate `.rmeta` leak candidate.
pub const RMETA_LEAK_MIN_LINES: usize = 20;

/// Aggregated AST metrics for one crate.
#[derive(Clone, Debug, Default)]
pub struct CrateScan {
    pub rs_files: usize,
    pub loc: usize,
    pub pub_items: usize,
    pub findings: Vec<Finding>,
}

/// Scans all workspace crates using file-level work-stealing and an optional
/// stat-stamped AST cache under `cache_home` (`<whizzler_home>/cache/budget-ast-v1`).
pub fn scan_workspace_crates_cached(
    crates: &[WorkspaceCrate],
    ws_root: &Path,
    cache_home: Option<&Path>,
) -> Vec<CrateScan> {
    let mut results: Vec<CrateScan> = crates
        .iter()
        .map(|c| CrateScan { rs_files: c.rs_files.len(), ..CrateScan::default() })
        .collect();

    let existing_cache = cache_home.map(|h| cache::load(h, ws_root)).unwrap_or_default();
    let mut next_entries = if cache_home.is_some() {
        std::collections::HashMap::with_capacity(existing_cache.entries.len())
    } else {
        std::collections::HashMap::new()
    };

    struct WorkItem<'a> {
        crate_idx: usize,
        krate: &'a str,
        manifest_dir: &'a Path,
        file_path: &'a Path,
        cache_key: String,
        stamp: Option<StatStamp>,
        quiesced: bool,
    }

    let now = SystemTime::now();
    let mut misses: Vec<WorkItem<'_>> = Vec::new();
    let mut total_files = 0usize;
    for (crate_idx, krate) in crates.iter().enumerate() {
        for file_path in &krate.rs_files {
            total_files += 1;
            let rel = rel_display(&krate.manifest_dir, file_path);
            let cache_key = format!("{}::{rel}", krate.name);
            let stat = if cache_home.is_some() { StatStamp::at(file_path, now) } else { None };
            let (stamp, quiesced) = match stat {
                Some((st, q)) => (Some(st), q),
                None => (None, false),
            };
            if let Some(st) = stamp
                && quiesced
                && let Some(hit) = existing_cache.entries.get(&cache_key)
                && hit.stamp == st
            {
                results[crate_idx].loc += hit.loc;
                results[crate_idx].pub_items += hit.pub_items;
                results[crate_idx].findings.extend(hit.findings.iter().cloned());
                next_entries.insert(cache_key, hit.clone());
                continue;
            }
            misses.push(WorkItem {
                crate_idx,
                krate: &krate.name,
                manifest_dir: &krate.manifest_dir,
                file_path,
                cache_key,
                stamp,
                quiesced,
            });
        }
    }

    let cache_dirty = !misses.is_empty() || next_entries.len() != existing_cache.entries.len();

    struct ParsedFile {
        crate_idx: usize,
        cache_key: String,
        stamp: Option<StatStamp>,
        quiesced: bool,
        readable: bool,
        loc: usize,
        pub_items: usize,
        findings: Vec<Finding>,
    }

    let parse_work_item = |w: &WorkItem<'_>| match scan_one_file(w.krate, w.manifest_dir, w.file_path) {
        Some((loc, pub_items, findings)) => ParsedFile {
            crate_idx: w.crate_idx,
            cache_key: w.cache_key.clone(),
            stamp: w.stamp,
            quiesced: w.quiesced,
            readable: true,
            loc,
            pub_items,
            findings,
        },
        None => ParsedFile {
            crate_idx: w.crate_idx,
            cache_key: w.cache_key.clone(),
            stamp: None,
            quiesced: false,
            readable: false,
            loc: 0,
            pub_items: 0,
            findings: Vec::new(),
        },
    };

    if !misses.is_empty() {
        let parsed: Vec<ParsedFile> = if misses.len() < 4 {
            misses.iter().map(parse_work_item).collect()
        } else {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(4)
                .min(misses.len());
            let next_idx = AtomicUsize::new(0);
            let mut slots: Vec<Option<ParsedFile>> = (0..misses.len()).map(|_| None).collect();
            let misses_ref = &misses;
            let next_ref = &next_idx;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(s.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= misses_ref.len() {
                                break;
                            }
                            local.push((i, parse_work_item(&misses_ref[i])));
                        }
                        local
                    }));
                }
                for h in handles {
                    if let Ok(local) = h.join() {
                        for (i, item) in local {
                            slots[i] = Some(item);
                        }
                    }
                }
            });
            // Recover any slot skipped by a panicked worker thread serially so nothing is dropped.
            slots
                .into_iter()
                .enumerate()
                .map(|(i, slot)| slot.unwrap_or_else(|| parse_work_item(&misses[i])))
                .collect()
        };

        for item in parsed {
            results[item.crate_idx].loc += item.loc;
            results[item.crate_idx].pub_items += item.pub_items;
            if item.readable
                && item.quiesced
                && let Some(st) = item.stamp
                && cache_home.is_some()
            {
                next_entries.insert(
                    item.cache_key,
                    CachedFileScan {
                        stamp: st,
                        loc: item.loc,
                        pub_items: item.pub_items,
                        findings: item.findings.clone(),
                    },
                );
            }
            results[item.crate_idx].findings.extend(item.findings);
        }
    }

    if let Some(home) = cache_home
        && cache_dirty
        && total_files > 0
    {
        cache::save(home, ws_root, &AstCache { entries: next_entries });
    }
    results
}

/// Returns `None` on I/O read errors so transient locks never poison the AST cache.
fn scan_one_file(
    krate_name: &str,
    manifest_dir: &Path,
    file_path: &Path,
) -> Option<(usize, usize, Vec<Finding>)> {
    let src = fs::read_to_string(file_path).ok()?;
    let loc = src.lines().count();
    let Ok(parsed) = syn::parse_file(&src) else {
        // Gracefully skip unparseable/template files.
        return Some((loc, 0, Vec::new()));
    };
    if is_cfg_test(&parsed.attrs) {
        return Some((loc, 0, Vec::new()));
    }
    let rel_path = rel_display(manifest_dir, file_path);
    let mut visitor = FileScanner {
        krate: krate_name,
        rel_path: &rel_path,
        pub_items: 0,
        in_cfg_test: false,
        loop_depth: 0,
        scope_path: Vec::new(),
        current_fn: None,
        findings: Vec::new(),
    };
    visitor.visit_file(&parsed);
    Some((loc, visitor.pub_items, visitor.findings))
}

fn rel_display(base: &Path, path: &Path) -> String {
    path.strip_prefix(base)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

struct FileScanner<'a> {
    krate: &'a str,
    rel_path: &'a str,
    pub_items: usize,
    in_cfg_test: bool,
    loop_depth: usize,
    scope_path: Vec<String>,
    current_fn: Option<String>,
    findings: Vec<Finding>,
}

impl FileScanner<'_> {
    fn qual_item(&self, name: &str) -> String {
        if self.scope_path.is_empty() {
            name.to_string()
        } else {
            format!("{}::{name}", self.scope_path.join("::"))
        }
    }

    fn record_fn_if_leak(
        &mut self,
        vis_is_pub: bool,
        attrs: &[Attribute],
        sig: &Signature,
        block: &Block,
        item_label: String,
    ) {
        if self.in_cfg_test || !vis_is_pub {
            return;
        }
        let body_lines = block_line_count(block);
        if body_lines < RMETA_LEAK_MIN_LINES {
            return;
        }
        let mut reasons = Vec::new();
        if has_non_lifetime_generics(sig) {
            reasons.push("generic");
        }
        if has_leaking_inline_attr(attrs) {
            reasons.push("#[inline]");
        }
        if sig.constness.is_some() {
            reasons.push("const fn");
        }
        if sig.asyncness.is_some() {
            reasons.push("async fn");
        }
        if sig_has_impl_trait(sig) {
            reasons.push("impl Trait");
        }
        if !reasons.is_empty() {
            self.findings.push(Finding {
                kind: "rmeta_leak",
                krate: self.krate.to_string(),
                rel_path: self.rel_path.to_string(),
                item: item_label,
                detail: format!("{} ({body_lines} lines)", reasons.join(", ")),
            });
        }
    }

    fn check_macro(&mut self, mac: &Macro) {
        if self.in_cfg_test {
            return;
        }
        let Some(ident) = mac.path.segments.last().map(|s| s.ident.to_string()) else {
            return;
        };
        let item_name = self
            .current_fn
            .clone()
            .unwrap_or_else(|| self.scope_path.join("::"));
        if matches!(ident.as_str(), "todo" | "unimplemented") {
            self.findings.push(Finding {
                kind: "unfinished",
                krate: self.krate.to_string(),
                rel_path: self.rel_path.to_string(),
                item: item_name,
                detail: format!("{ident}!() marker"),
            });
        } else if self.loop_depth > 0 && ident == "format" {
            self.findings.push(Finding {
                kind: "alloc_in_loop",
                krate: self.krate.to_string(),
                rel_path: self.rel_path.to_string(),
                item: item_name,
                detail: "format!() inside loop body".to_string(),
            });
        }
    }
}

impl<'ast> Visit<'ast> for FileScanner<'_> {
    fn visit_item(&mut self, item: &'ast Item) {
        // Gate every item kind on `#[cfg(test)]` / `#[test]` before counting `pub_items`
        // or descending into nested bodies.
        if self.in_cfg_test || item_is_test_only(item) {
            return;
        }
        if item_is_pub(item) {
            self.pub_items += 1;
        }
        visit::visit_item(self, item);
    }

    fn visit_item_mod(&mut self, item_mod: &'ast ItemMod) {
        if self.in_cfg_test || is_cfg_test(&item_mod.attrs) {
            return;
        }
        self.scope_path.push(item_mod.ident.to_string());
        visit::visit_item_mod(self, item_mod);
        self.scope_path.pop();
    }

    fn visit_item_fn(&mut self, item_fn: &'ast ItemFn) {
        if self.in_cfg_test || is_cfg_test(&item_fn.attrs) || is_test_fn(&item_fn.attrs) {
            return;
        }
        let label = self.qual_item(&item_fn.sig.ident.to_string());
        self.record_fn_if_leak(
            matches!(item_fn.vis, Visibility::Public(_)),
            &item_fn.attrs,
            &item_fn.sig,
            &item_fn.block,
            label.clone(),
        );
        let prev_fn = self.current_fn.replace(label);
        visit::visit_item_fn(self, item_fn);
        self.current_fn = prev_fn;
    }

    fn visit_item_trait(&mut self, item_trait: &'ast ItemTrait) {
        if self.in_cfg_test || is_cfg_test(&item_trait.attrs) {
            return;
        }
        let trait_is_pub = matches!(item_trait.vis, Visibility::Public(_));
        self.scope_path.push(item_trait.ident.to_string());
        for member in &item_trait.items {
            if let TraitItem::Fn(m) = member {
                if is_cfg_test(&m.attrs) || is_test_fn(&m.attrs) {
                    continue;
                }
                if let Some(block) = &m.default {
                    let label = self.qual_item(&m.sig.ident.to_string());
                    if trait_is_pub && block_line_count(block) >= RMETA_LEAK_MIN_LINES {
                        self.findings.push(Finding {
                            kind: "rmeta_leak",
                            krate: self.krate.to_string(),
                            rel_path: self.rel_path.to_string(),
                            item: label.clone(),
                            detail: format!("trait default method ({} lines)", block_line_count(block)),
                        });
                    }
                    let prev_fn = self.current_fn.replace(label);
                    visit::visit_block(self, block);
                    self.current_fn = prev_fn;
                }
            }
        }
        self.scope_path.pop();
    }

    fn visit_item_impl(&mut self, item_impl: &'ast ItemImpl) {
        if self.in_cfg_test || is_cfg_test(&item_impl.attrs) {
            return;
        }
        let impl_is_generic = item_impl
            .generics
            .params
            .iter()
            .any(|p| !matches!(p, GenericParam::Lifetime(_)));
        let scope = impl_scope_name(item_impl);
        self.scope_path.push(scope);
        for member in &item_impl.items {
            if let ImplItem::Fn(m) = member {
                if is_cfg_test(&m.attrs) || is_test_fn(&m.attrs) {
                    continue;
                }
                let is_pub = matches!(m.vis, Visibility::Public(_)) || item_impl.trait_.is_some();
                if is_pub {
                    self.pub_items += 1;
                }
                let label = self.qual_item(&m.sig.ident.to_string());
                if is_pub && impl_is_generic && block_line_count(&m.block) >= RMETA_LEAK_MIN_LINES {
                    self.findings.push(Finding {
                        kind: "rmeta_leak",
                        krate: self.krate.to_string(),
                        rel_path: self.rel_path.to_string(),
                        item: label.clone(),
                        detail: format!("generic impl ({} lines)", block_line_count(&m.block)),
                    });
                } else {
                    self.record_fn_if_leak(is_pub, &m.attrs, &m.sig, &m.block, label.clone());
                }
                let prev_fn = self.current_fn.replace(label);
                self.visit_impl_item_fn(m);
                self.current_fn = prev_fn;
            }
        }
        self.scope_path.pop();
    }

    fn visit_impl_item_fn(&mut self, i: &'ast ImplItemFn) {
        visit::visit_block(self, &i.block);
    }

    fn visit_expr_for_loop(&mut self, node: &'ast ExprForLoop) {
        // The iterator expression `node.expr` runs once before the loop starts.
        self.visit_expr(&node.expr);
        self.loop_depth += 1;
        self.visit_block(&node.body);
        self.loop_depth -= 1;
    }

    fn visit_expr_while(&mut self, node: &'ast ExprWhile) {
        self.loop_depth += 1;
        visit::visit_expr_while(self, node);
        self.loop_depth -= 1;
    }

    fn visit_expr_loop(&mut self, node: &'ast ExprLoop) {
        self.loop_depth += 1;
        visit::visit_expr_loop(self, node);
        self.loop_depth -= 1;
    }

    fn visit_expr_macro(&mut self, node: &'ast ExprMacro) {
        self.check_macro(&node.mac);
        visit::visit_expr_macro(self, node);
    }

    fn visit_stmt_macro(&mut self, node: &'ast StmtMacro) {
        self.check_macro(&node.mac);
        visit::visit_stmt_macro(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        if !self.in_cfg_test && self.loop_depth > 0 && node.method == "to_string" {
            let item_name = self
                .current_fn
                .clone()
                .unwrap_or_else(|| self.scope_path.join("::"));
            self.findings.push(Finding {
                kind: "alloc_in_loop",
                krate: self.krate.to_string(),
                rel_path: self.rel_path.to_string(),
                item: item_name,
                detail: ".to_string() inside loop body".to_string(),
            });
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_expr(&mut self, node: &'ast Expr) {
        visit::visit_expr(self, node);
    }
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(x) => &x.attrs,
        Item::Enum(x) => &x.attrs,
        Item::ExternCrate(x) => &x.attrs,
        Item::Fn(x) => &x.attrs,
        Item::ForeignMod(x) => &x.attrs,
        Item::Impl(x) => &x.attrs,
        Item::Macro(x) => &x.attrs,
        Item::Mod(x) => &x.attrs,
        Item::Static(x) => &x.attrs,
        Item::Struct(x) => &x.attrs,
        Item::Trait(x) => &x.attrs,
        Item::TraitAlias(x) => &x.attrs,
        Item::Type(x) => &x.attrs,
        Item::Union(x) => &x.attrs,
        Item::Use(x) => &x.attrs,
        _ => &[],
    }
}

fn item_is_test_only(item: &Item) -> bool {
    let attrs = item_attrs(item);
    is_cfg_test(attrs) || (matches!(item, Item::Fn(_)) && is_test_fn(attrs))
}

fn item_is_pub(item: &Item) -> bool {
    let vis = match item {
        Item::Const(x) => &x.vis,
        Item::Enum(x) => &x.vis,
        Item::Fn(x) => &x.vis,
        Item::Mod(x) => &x.vis,
        Item::Static(x) => &x.vis,
        Item::Struct(x) => &x.vis,
        Item::Trait(x) => &x.vis,
        Item::TraitAlias(x) => &x.vis,
        Item::Type(x) => &x.vis,
        Item::Union(x) => &x.vis,
        Item::Use(x) => &x.vis,
        _ => return false,
    };
    matches!(vis, Visibility::Public(_))
}

/// True when `attrs` has `#[cfg(test)]` or `#[cfg(all(test, ...))]` (never `not(test)`).
fn is_cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        a.path().is_ident("cfg")
            && matches!(&a.meta, Meta::List(l) if cfg_tokens_require_test(l.tokens.clone()))
    })
}

fn cfg_tokens_require_test(tokens: TokenStream) -> bool {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    if trees.len() == 1 {
        return matches!(&trees[0], TokenTree::Ident(id) if id == "test");
    }
    if trees.len() == 2
        && matches!(&trees[0], TokenTree::Ident(id) if id == "all")
        && let TokenTree::Group(g) = &trees[1]
    {
        return cfg_all_contains_test(g.stream());
    }
    false
}

fn cfg_all_contains_test(tokens: TokenStream) -> bool {
    let mut part = Vec::new();
    for tt in tokens {
        if matches!(&tt, TokenTree::Punct(p) if p.as_char() == ',') {
            if cfg_tokens_require_test(part.into_iter().collect()) {
                return true;
            }
            part = Vec::new();
        } else {
            part.push(tt);
        }
    }
    !part.is_empty() && cfg_tokens_require_test(part.into_iter().collect())
}

fn is_test_fn(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("test"))
}

fn has_non_lifetime_generics(sig: &Signature) -> bool {
    sig.generics
        .params
        .iter()
        .any(|p| !matches!(p, GenericParam::Lifetime(_)))
}

fn has_leaking_inline_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        if !a.path().is_ident("inline") {
            return false;
        }
        match &a.meta {
            Meta::Path(_) => true,
            Meta::List(list) => list.tokens.to_string().trim() != "never",
            Meta::NameValue(_) => true,
        }
    })
}

fn sig_has_impl_trait(sig: &Signature) -> bool {
    struct Finder(bool);
    impl<'ast> Visit<'ast> for Finder {
        fn visit_type_impl_trait(&mut self, _: &'ast syn::TypeImplTrait) {
            self.0 = true;
        }
    }
    let mut f = Finder(false);
    f.visit_signature(sig);
    f.0
}

fn block_line_count(block: &Block) -> usize {
    let start = block.brace_token.span.open().start().line;
    let end = block.brace_token.span.close().end().line;
    end.saturating_sub(start).saturating_add(1)
}

fn impl_scope_name(item_impl: &ItemImpl) -> String {
    let ty = compact_type_name(&item_impl.self_ty);
    if let Some((ref trait_path, _)) = item_impl.trait_ {
        let tr = trait_path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_else(|| "Trait".to_string());
        format!("<{ty} as {tr}>")
    } else {
        ty
    }
}

fn compact_type_name(ty: &Type) -> String {
    match ty {
        Type::Path(tp) => tp
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_else(|| "Path".to_string()),
        Type::Reference(r) => format!("&{}", compact_type_name(&r.elem)),
        Type::Slice(s) => format!("[{}]", compact_type_name(&s.elem)),
        Type::Array(a) => format!("[{};_]", compact_type_name(&a.elem)),
        Type::Tuple(t) => {
            let parts: Vec<String> = t.elems.iter().map(compact_type_name).collect();
            format!("({})", parts.join(","))
        }
        Type::Ptr(p) => format!("*{}", compact_type_name(&p.elem)),
        _ => "impl".to_string(),
    }
}
