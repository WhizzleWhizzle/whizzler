//! Conservative in-process body-only edit classifier for fast `check` and `clippy`.
//!
//! Parses each `.rs` file with `syn` and computes a BLAKE3 fingerprint over every token
//! outside concrete, non-generic, non-`const`, non-`async`, non-`extern`, non-RPIT,
//! non-APIT, non-`#[inline]`, self-contained function bodies (preserving doc comments,
//! attributes, signatures, types, traits, consts, statics, `use`, `mod`, and macros).
//! Any parse error, TAIT, `include*!` macro, proc-macro attribute, or body item that
//! can leak outside the function fails closed.

use std::ops::Range;
use std::path::Path;

use syn::visit::{self, Visit};
use syn::{Attribute, Block, GenericParam, ImplItem, Item, Meta, Signature, TypeImplTrait, Visibility};

/// Structural interface snapshot of one `.rs` source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FileInterface {
    pub fingerprint: [u8; 32],
    /// True when the file invokes `include!(...)`.
    pub has_include_code: bool,
    /// True when the file invokes `include_str!(...)` or `include_bytes!(...)`.
    pub has_include_data: bool,
}

impl FileInterface {
    /// Computes the fail-closed structural interface fingerprint for `raw_src`.
    /// Returns `None` on syntax errors, TAIT definitions, or inconsistent spans.
    pub(super) fn analyze(raw_src: &str) -> Option<Self> {
        let has_bom = raw_src.starts_with('\u{feff}');
        let text = raw_src.strip_prefix('\u{feff}').unwrap_or(raw_src);
        let file = syn::parse_str::<syn::File>(text).ok()?;

        let mut probe = FileProbe::default();
        probe.visit_file(&file);
        if probe.has_tait || probe.has_macro_shadow {
            return None;
        }

        let mut ranges: Vec<(Range<usize>, bool)> = Vec::new();
        collect_maskable_bodies(text, &file.items, true, &mut ranges)?;
        ranges.sort_by_key(|(r, _)| (r.start, r.end));

        let mut prev_end = 0usize;
        for (r, _) in &ranges {
            if r.start < prev_end || r.start > r.end || r.end > text.len() {
                return None;
            }
            prev_end = r.end;
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"wz-analysis-iface/v1");
        hasher.update(&[u8::from(has_bom)]);

        let mut cursor = 0usize;
        for (r, emit_slot) in &ranges {
            hash_interface_tokens(&mut hasher, &text[cursor..r.start]);
            if *emit_slot {
                hasher.update(b"\x00BODY_SLOT\x00");
            }
            cursor = r.end;
        }
        hash_interface_tokens(&mut hasher, &text[cursor..]);

        Some(Self {
            fingerprint: *hasher.finalize().as_bytes(),
            has_include_code: probe.has_include_code,
            has_include_data: probe.has_include_data,
        })
    }

    pub(super) fn from_path(path: &Path) -> Option<Self> {
        let src = std::fs::read_to_string(path).ok()?;
        Self::analyze(&src)
    }
}

/// Returns `true` ONLY when `path` currently parses cleanly, uses no `include*!` macros
/// (neither in baseline nor after edit), and has a token-identical structural interface
/// to `baseline`.
pub(super) fn is_body_only_edit(path: &Path, baseline: &FileInterface) -> bool {
    if baseline.has_include_code || baseline.has_include_data {
        return false;
    }
    let Some(current) = FileInterface::from_path(path) else {
        return false;
    };
    !current.has_include_code
        && !current.has_include_data
        && current.fingerprint == baseline.fingerprint
}

#[derive(Default)]
struct FileProbe {
    has_tait: bool,
    has_include_code: bool,
    has_include_data: bool,
    has_macro_shadow: bool,
}

fn scan_macro_tokens_for_includes(
    tokens: proc_macro2::TokenStream,
    has_code: &mut bool,
    has_data: &mut bool,
) {
    let mut prev_ident: Option<String> = None;
    for tt in tokens {
        match tt {
            proc_macro2::TokenTree::Group(g) => {
                prev_ident = None;
                scan_macro_tokens_for_includes(g.stream(), has_code, has_data);
            }
            proc_macro2::TokenTree::Ident(id) => {
                let raw = id.to_string();
                prev_ident = Some(raw.strip_prefix("r#").unwrap_or(&raw).to_string());
            }
            proc_macro2::TokenTree::Punct(p) if p.as_char() == '!' => {
                if let Some(name) = prev_ident.take() {
                    match name.as_str() {
                        "include" => *has_code = true,
                        "include_str" | "include_bytes" => *has_data = true,
                        _ => {}
                    }
                }
            }
            proc_macro2::TokenTree::Punct(_) | proc_macro2::TokenTree::Literal(_) => {
                prev_ident = None;
            }
        }
    }
}

fn is_body_allowlisted_macro_name(name: &str) -> bool {
    matches!(
        name,
        "println"
            | "eprintln"
            | "print"
            | "eprint"
            | "format"
            | "format_args"
            | "write"
            | "writeln"
            | "panic"
            | "todo"
            | "unimplemented"
            | "unreachable"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "debug_assert"
            | "debug_assert_eq"
            | "debug_assert_ne"
            | "vec"
            | "matches"
            | "dbg"
            | "stringify"
            | "concat"
            | "line"
            | "column"
            | "file"
            | "module_path"
            | "cfg"
            | "compile_error"
            | "try"
    )
}

fn macro_tokens_are_safe(tokens: proc_macro2::TokenStream) -> bool {
    let mut prev_ident = false;
    for tt in tokens {
        match tt {
            proc_macro2::TokenTree::Group(g) => {
                prev_ident = false;
                if !macro_tokens_are_safe(g.stream()) {
                    return false;
                }
            }
            proc_macro2::TokenTree::Ident(id) => {
                let raw = id.to_string();
                let s = raw.strip_prefix("r#").unwrap_or(&raw);
                if matches!(
                    s,
                    "impl"
                        | "trait"
                        | "extern"
                        | "macro_rules"
                        | "use"
                        | "mod"
                        | "static"
                        | "const"
                        | "type"
                        | "struct"
                        | "enum"
                        | "union"
                        | "fn"
                        | "unsafe"
                        | "asm"
                        | "global_asm"
                        | "include"
                        | "include_str"
                        | "include_bytes"
                        | "env"
                        | "option_env"
                ) {
                    return false;
                }
                prev_ident = true;
            }
            proc_macro2::TokenTree::Punct(p) => {
                let ch = p.as_char();
                if ch == '#' || (ch == '!' && prev_ident) {
                    return false;
                }
                prev_ident = false;
            }
            proc_macro2::TokenTree::Literal(_) => {
                prev_ident = false;
            }
        }
    }
    true
}

impl<'ast> Visit<'ast> for FileProbe {
    fn visit_item_type(&mut self, node: &'ast syn::ItemType) {
        let mut finder = ImplTraitFinder(false);
        visit::visit_item_type(&mut finder, node);
        if finder.0 {
            self.has_tait = true;
        }
        visit::visit_item_type(self, node);
    }

    fn visit_impl_item_type(&mut self, node: &'ast syn::ImplItemType) {
        let mut finder = ImplTraitFinder(false);
        visit::visit_impl_item_type(&mut finder, node);
        if finder.0 {
            self.has_tait = true;
        }
        visit::visit_impl_item_type(self, node);
    }

    fn visit_trait_item_type(&mut self, node: &'ast syn::TraitItemType) {
        let mut finder = ImplTraitFinder(false);
        visit::visit_trait_item_type(&mut finder, node);
        if finder.0 {
            self.has_tait = true;
        }
        visit::visit_trait_item_type(self, node);
    }

    fn visit_item_macro(&mut self, node: &'ast syn::ItemMacro) {
        if let Some(ident) = &node.ident {
            let name = norm_ident(ident);
            if is_body_allowlisted_macro_name(&name) {
                self.has_macro_shadow = true;
            }
        }
        visit::visit_item_macro(self, node);
    }

    fn visit_item_use(&mut self, node: &'ast syn::ItemUse) {
        scan_use_tree_for_macro_shadow(&node.tree, 0, None, None, &mut self.has_macro_shadow);
        visit::visit_item_use(self, node);
    }

    fn visit_item_extern_crate(&mut self, node: &'ast syn::ItemExternCrate) {
        let has_macro_use = node.attrs.iter().any(attr_has_macro_use);
        let ident = norm_ident(&node.ident);
        let rename = node.rename.as_ref().map(|(_, r)| norm_ident(r));
        if has_macro_use
            || is_macro_or_std_shadow(&ident)
            || rename.as_deref().is_some_and(is_macro_or_std_shadow)
        {
            self.has_macro_shadow = true;
        }
        visit::visit_item_extern_crate(self, node);
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        let has_macro_use = node.attrs.iter().any(attr_has_macro_use);
        let ident = norm_ident(&node.ident);
        if has_macro_use || matches!(ident.as_str(), "std" | "core" | "alloc") {
            self.has_macro_shadow = true;
        }
        visit::visit_item_mod(self, node);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if let Some(last) = mac.path.segments.last() {
            match norm_ident(&last.ident).as_str() {
                "include" => self.has_include_code = true,
                "include_str" | "include_bytes" => self.has_include_data = true,
                _ => {}
            }
        }
        scan_macro_tokens_for_includes(
            mac.tokens.clone(),
            &mut self.has_include_code,
            &mut self.has_include_data,
        );
        visit::visit_macro(self, mac);
    }
}

fn norm_ident(id: &syn::Ident) -> String {
    let raw = id.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_string()
}

fn token_stream_contains_ident(tokens: proc_macro2::TokenStream, target: &str) -> bool {
    for tt in tokens {
        match tt {
            proc_macro2::TokenTree::Group(g) => {
                if token_stream_contains_ident(g.stream(), target) {
                    return true;
                }
            }
            proc_macro2::TokenTree::Ident(id) => {
                let raw = id.to_string();
                if raw.strip_prefix("r#").unwrap_or(&raw) == target {
                    return true;
                }
            }
            proc_macro2::TokenTree::Punct(_) | proc_macro2::TokenTree::Literal(_) => {}
        }
    }
    false
}

fn attr_has_macro_use(attr: &syn::Attribute) -> bool {
    if attr
        .path()
        .segments
        .iter()
        .any(|s| norm_ident(&s.ident) == "macro_use")
    {
        return true;
    }
    match &attr.meta {
        Meta::List(list) => token_stream_contains_ident(list.tokens.clone(), "macro_use"),
        Meta::Path(_) | Meta::NameValue(_) => false,
    }
}

fn is_macro_or_std_shadow(name: &str) -> bool {
    let norm = name.strip_prefix("r#").unwrap_or(name);
    is_body_allowlisted_macro_name(norm) || matches!(norm, "std" | "core" | "alloc")
}

fn scan_use_tree_for_macro_shadow(
    tree: &syn::UseTree,
    depth: usize,
    root: Option<&str>,
    parent: Option<&str>,
    has_macro_shadow: &mut bool,
) {
    match tree {
        syn::UseTree::Path(p) => {
            let seg = norm_ident(&p.ident);
            let first = root.unwrap_or(seg.as_str());
            scan_use_tree_for_macro_shadow(
                &p.tree,
                depth + 1,
                Some(first),
                Some(seg.as_str()),
                has_macro_shadow,
            );
        }
        syn::UseTree::Group(g) => {
            for item in &g.items {
                scan_use_tree_for_macro_shadow(item, depth, root, parent, has_macro_shadow);
            }
        }
        syn::UseTree::Name(n) => {
            let name = norm_ident(&n.ident);
            if is_macro_or_std_shadow(&name)
                || (name == "self" && parent.is_some_and(is_macro_or_std_shadow))
            {
                *has_macro_shadow = true;
            }
        }
        syn::UseTree::Rename(r) => {
            if is_macro_or_std_shadow(&norm_ident(&r.rename)) {
                *has_macro_shadow = true;
            }
        }
        syn::UseTree::Glob(_) => {
            // Bare 1-segment local globs (`use super::*;`, `use self::*;`, `use crate::*;`)
            // can only import items already present in the crate (whose own definitions/imports
            // are checked across every `.rs` file in the unit). Any external or multi-segment
            // glob (e.g. `use dep::*;`, `use crate::reexported::*;`) can smuggle a shadowed
            // macro name and fails closed.
            let local_direct = depth == 1 && matches!(root, Some("super" | "self" | "crate"));
            if !local_direct {
                *has_macro_shadow = true;
            }
        }
    }
}

struct ImplTraitFinder(bool);

impl<'ast> Visit<'ast> for ImplTraitFinder {
    fn visit_type_impl_trait(&mut self, _: &'ast TypeImplTrait) {
        self.0 = true;
    }
}

fn sig_has_impl_trait(sig: &Signature) -> bool {
    let mut finder = ImplTraitFinder(false);
    finder.visit_signature(sig);
    finder.0
}

fn attrs_allow_body_masking(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|attr| {
        if matches!(attr.style, syn::AttrStyle::Inner(_)) {
            return false;
        }
        let Some(ident) = attr.path().get_ident() else {
            return false;
        };
        let name = ident.to_string();
        if matches!(
            name.as_str(),
            "doc" | "allow" | "warn" | "expect" | "cold" | "must_use" | "cfg" | "test" | "should_panic" | "ignore"
        ) {
            return true;
        }
        if name == "inline"
            && let Meta::List(list) = &attr.meta
        {
            return list.tokens.to_string().trim() == "never";
        }
        false
    })
}

fn sig_is_concrete(sig: &Signature) -> bool {
    sig.constness.is_none()
        && sig.asyncness.is_none()
        && sig.abi.is_none()
        && sig.variadic.is_none()
        && sig
            .generics
            .params
            .iter()
            .all(|p| matches!(p, GenericParam::Lifetime(_)))
        && sig.generics.where_clause.is_none()
        && !sig_has_impl_trait(sig)
}

#[derive(Default)]
struct BodyGuard {
    rejected: bool,
}

impl<'ast> Visit<'ast> for BodyGuard {
    fn visit_item(&mut self, item: &'ast Item) {
        if self.rejected {
            return;
        }
        let vis = match item {
            Item::Fn(x) => {
                if !x.sig.generics.params.is_empty() || x.sig.generics.where_clause.is_some() {
                    self.rejected = true;
                    return;
                }
                &x.vis
            }
            Item::Struct(x) => &x.vis,
            Item::Enum(x) => &x.vis,
            Item::Union(x) => &x.vis,
            Item::Const(x) => &x.vis,
            Item::Static(x) => &x.vis,
            Item::Type(x) => &x.vis,
            // `use` inside a body can alias macros/attributes (e.g. `use core::include as println;`);
            // `impl`, `mod`, `macro_rules!`, `extern`, `trait`, or unknown items can leak globally.
            _ => {
                self.rejected = true;
                return;
            }
        };
        if !matches!(vis, Visibility::Inherited) {
            self.rejected = true;
            return;
        }
        visit::visit_item(self, item);
    }

    fn visit_attribute(&mut self, _attr: &'ast Attribute) {
        // Fail closed on any attribute inside a masked function body (proc-macros, lint
        // controls like #[expect]/#[deny]/#[allow], #[cfg], #[inline], #[no_mangle], etc.).
        self.rejected = true;
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if self.rejected {
            return;
        }
        // Strict allowlist of pure standard-library macros with recursive token inspection
        // so nested macros (`include*!`/`env!`), attributes (`#`), or items (`impl`) cannot
        // be smuggled through macro arguments.
        let segs: Vec<String> = mac.path.segments.iter().map(|s| norm_ident(&s.ident)).collect();
        let macro_name = match segs.as_slice() {
            [one] => Some(one.as_str()),
            [ns, one] if matches!(ns.as_str(), "std" | "core" | "alloc") => Some(one.as_str()),
            _ => None,
        };
        let allowed = macro_name.is_some_and(is_body_allowlisted_macro_name)
            && macro_tokens_are_safe(mac.tokens.clone());
        if !allowed {
            self.rejected = true;
            return;
        }
        visit::visit_macro(self, mac);
    }

    fn visit_type_impl_trait(&mut self, _: &'ast TypeImplTrait) {
        self.rejected = true;
    }
}

fn block_is_self_contained(block: &Block) -> bool {
    let mut guard = BodyGuard::default();
    guard.visit_block(block);
    !guard.rejected
}

fn try_mask_fn(text: &str, attrs: &[Attribute], sig: &Signature, block: &Block) -> Option<Range<usize>> {
    if !attrs_allow_body_masking(attrs) || !sig_is_concrete(sig) || !block_is_self_contained(block) {
        return None;
    }
    let open = block.brace_token.span.open().byte_range();
    let close = block.brace_token.span.close().byte_range();
    if open.end > close.start || text.get(open.clone()) != Some("{") || text.get(close.clone()) != Some("}") {
        return None;
    }
    Some(open.end..close.start)
}

fn attrs_allow_private_fn_masking(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|attr| {
        if matches!(attr.style, syn::AttrStyle::Inner(_)) {
            return false;
        }
        let Some(ident) = attr.path().get_ident() else {
            return false;
        };
        let name = ident.to_string();
        if matches!(name.as_str(), "allow" | "cold" | "must_use") {
            return true;
        }
        if name == "inline"
            && let Meta::List(list) = &attr.meta
        {
            return list.tokens.to_string().trim() == "never";
        }
        false
    })
}

fn try_mask_private_leaf_fn(text: &str, f: &syn::ItemFn) -> Option<Range<usize>> {
    if !matches!(f.vis, Visibility::Inherited)
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.ident == "main"
        || !attrs_allow_private_fn_masking(&f.attrs)
        || !sig_is_concrete(&f.sig)
        || !block_is_self_contained(&f.block)
    {
        return None;
    }
    let start = match f.attrs.first() {
        Some(attr) => attr.pound_token.span.byte_range().start,
        None => f.sig.fn_token.span.byte_range().start,
    };
    let close = f.block.brace_token.span.close().byte_range();
    if start >= close.end || text.get(close.clone()) != Some("}") {
        return None;
    }
    if f.attrs.is_empty() && text.get(start..start + 2) != Some("fn") {
        return None;
    }
    Some(start..close.end)
}

fn collect_maskable_bodies(
    text: &str,
    items: &[Item],
    is_root: bool,
    out: &mut Vec<(Range<usize>, bool)>,
) -> Option<()> {
    let allow_private_leaf_fns = is_root
        && !items
            .iter()
            .any(|it| matches!(it, Item::Mod(_) | Item::Macro(_) | Item::ExternCrate(_)));
    for item in items {
        match item {
            Item::Fn(f) => {
                if allow_private_leaf_fns
                    && let Some(range) = try_mask_private_leaf_fn(text, f)
                {
                    out.push((range, false));
                } else if let Some(range) = try_mask_fn(text, &f.attrs, &f.sig, &f.block) {
                    out.push((range, true));
                }
            }
            Item::Mod(m) => {
                if attrs_allow_body_masking(&m.attrs)
                    && let Some((_, inner)) = &m.content
                {
                    collect_maskable_bodies(text, inner, false, out)?;
                }
            }
            Item::Impl(imp) => {
                let concrete_impl = attrs_allow_body_masking(&imp.attrs)
                    && imp
                        .generics
                        .params
                        .iter()
                        .all(|p| matches!(p, GenericParam::Lifetime(_)))
                    && imp.generics.where_clause.is_none();
                if concrete_impl {
                    for member in &imp.items {
                        if let ImplItem::Fn(m) = member
                            && let Some(range) = try_mask_fn(text, &m.attrs, &m.sig, &m.block)
                        {
                            out.push((range, true));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Some(())
}

/// Require the exact same source outside a single literal in a concrete body.
/// This is stricter than the check/clippy classifier: adding a private item or
/// changing definition order could invalidate indices in published metadata.
#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) fn isolated_literal(before: &str, after: &str) -> bool {
    fn literal_at(src: &str, at: usize) -> Option<Range<usize>> {
        use proc_macro2::{TokenStream, TokenTree};
        let mut tokens = src.parse::<TokenStream>().ok()?;
        let ast = syn::parse2::<syn::File>(tokens.clone()).ok()?;
        let mut probe = FileProbe::default();
        probe.visit_file(&ast);
        if probe.has_tait || probe.has_macro_shadow || probe.has_include_code || probe.has_include_data {
            return None;
        }
        let mut bodies = Vec::new();
        collect_maskable_bodies(src, &ast.items, false, &mut bodies)?;
        let (body, _) = bodies.iter().find(|(r, _)| r.contains(&at))?;
        loop {
            let token = tokens.into_iter().find(|t| t.span().byte_range().contains(&at))?;
            match token {
                TokenTree::Group(group) => tokens = group.stream(),
                TokenTree::Literal(lit) => {
                    let range = lit.span().byte_range();
                    return (body.start <= range.start && range.end <= body.end).then_some(range);
                }
                _ => return None,
            }
        }
    }
    if before == after {
        return false;
    }
    let at = before.bytes().zip(after.bytes()).take_while(|(a, b)| a == b).count();
    // The first difference can be just beyond the old token (e.g. 1 -> 12).
    let token = |src: &str| literal_at(src, at).or_else(|| literal_at(src, at.checked_sub(1)?));
    let (Some(old), Some(new)) = (token(before), token(after)) else { return false };
    if before[..old.start] != after[..new.start] || before[old.end..] != after[new.end..] {
        return false;
    }
    let (a, b) = (&before[old], &after[new]);
    if a.contains(['\n', '\r']) || b.contains(['\n', '\r']) {
        return false;
    }
    match (syn::parse_str::<syn::Lit>(a), syn::parse_str::<syn::Lit>(b)) {
        (Ok(syn::Lit::Int(x)), Ok(syn::Lit::Int(y))) => x.suffix() == y.suffix(),
        (Ok(syn::Lit::Str(x)), Ok(syn::Lit::Str(y))) => {
            // Keep all format placeholders (including captured names) unchanged.
            let fields = |s: &str| {
                s.split('{').skip(1).map(|p| p.split('}').next().unwrap_or("").to_owned()).collect::<Vec<_>>()
            };
            fields(&x.value()) == fields(&y.value())
        }
        _ => false,
    }
}

#[cfg(all(test, any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))))]
#[test]
fn archive_edit_preserves_the_public_metadata() {
    let simple = "pub fn value() -> u32 { 1 }";
    assert!(isolated_literal(simple, &simple.replace('1', "123")));
    let fmt = r#"fn write() { println!("λ {} xyz", 1); }"#;
    assert!(isolated_literal(fmt, &fmt.replace("xyz", "zz")));
    assert!(!isolated_literal(fmt, &fmt.replace("{}", "{x}")));
    assert!(!isolated_literal(simple, simple));
    assert!(!isolated_literal(simple, &simple.replace('1', "1u32")));
    assert!(!isolated_literal(simple, &simple.replace("u32", "u64")));
    for src in [
        "#[inline] pub fn value() -> u32 { 1 }",
        "pub const fn value() -> u32 { 1 }",
        "pub fn value<T>() -> u32 { 1 }",
        "pub fn value() -> impl Copy { 1 }",
        "pub static VALUE: u32 = 1;",
        "pub fn value() -> u32 { 1 + 1 }",
        "pub fn value() -> u32 { custom!(1) }",
        "pub fn value() -> u32 { include!(\"1\") }",
    ] {
        assert!(!isolated_literal(src, &src.replace('1', "2")), "{src}");
    }
}

fn feed_token(hasher: &mut blake3::Hasher, tag: u8, bytes: &[u8]) {
    hasher.update(&[tag]);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Feeds normalized Rust tokens from `seg` into `hasher`, skipping whitespace and
/// non-doc comments while preserving doc comments (`///`, `//!`, `/**`, `/*!`),
/// literals, lifetimes, identifiers, and punctuation.
fn hash_interface_tokens(hasher: &mut blake3::Hasher, seg: &str) {
    let bytes = seg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let tail = &seg[i..];
        if tail.starts_with("//") {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let comment = &seg[start..i];
            let is_doc = (comment.starts_with("///") && !comment.starts_with("////"))
                || comment.starts_with("//!");
            if is_doc {
                feed_token(hasher, b'D', comment.trim_end_matches('\r').as_bytes());
            }
            continue;
        }
        if tail.starts_with("/*") {
            let start = i;
            let mut depth = 1usize;
            i += 2;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                i = bytes.len();
            }
            let comment = &seg[start..i];
            let is_doc = (comment.starts_with("/**")
                && !comment.starts_with("/***")
                && comment != "/**/")
                || comment.starts_with("/*!");
            if is_doc {
                feed_token(hasher, b'D', comment.as_bytes());
            }
            continue;
        }
        if let Some(end) = scan_string_literal(bytes, i) {
            feed_token(hasher, b'S', &bytes[i..end]);
            i = end;
            continue;
        }
        if b == b'\'' {
            let start = i;
            if bytes.get(i + 1) == Some(&b'\\') {
                i += 2;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else if bytes[i] == b'\'' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                feed_token(hasher, b'C', &bytes[start..i]);
                continue;
            }
            if let Some(ch) = seg[i + 1..].chars().next() {
                let after_ch = i + 1 + ch.len_utf8();
                if bytes.get(after_ch) == Some(&b'\'') {
                    i = after_ch + 1;
                    feed_token(hasher, b'C', &bytes[start..i]);
                    continue;
                }
            }
            feed_token(hasher, b'P', b"'");
            i += 1;
            continue;
        }
        let ch = tail.chars().next().unwrap();
        if ch.is_alphabetic() || ch == '_' {
            let start = i;
            if tail.starts_with("r#")
                && let Some(next_ch) = seg[i + 2..].chars().next()
                && (next_ch.is_alphabetic() || next_ch == '_')
            {
                i += 2;
            }
            while i < bytes.len() {
                let c = seg[i..].chars().next().unwrap();
                if c.is_alphanumeric() || c == '_' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            feed_token(hasher, b'I', &bytes[start..i]);
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            feed_token(hasher, b'N', &bytes[start..i]);
            continue;
        }
        let len = ch.len_utf8();
        feed_token(hasher, b'P', &bytes[i..i + len]);
        i += len;
    }
}

fn scan_string_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = start;
    if matches!(bytes[j], b'b' | b'c') {
        j += 1;
    }
    let raw = bytes.get(j) == Some(&b'r');
    let mut hashes = 0usize;
    if raw {
        j += 1;
        while bytes.get(j) == Some(&b'#') {
            hashes += 1;
            j += 1;
        }
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if !raw && bytes[j] == b'\\' {
            j = (j + 2).min(bytes.len());
            continue;
        }
        if bytes[j] == b'"' && (0..hashes).all(|k| bytes.get(j + 1 + k) == Some(&b'#')) {
            return Some(j + 1 + hashes);
        }
        j += 1;
    }
    Some(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_iface(a: &str, b: &str) -> bool {
        let (Some(ia), Some(ib)) = (FileInterface::analyze(a), FileInterface::analyze(b)) else {
            return false;
        };
        !ia.has_include_code
            && !ia.has_include_data
            && !ib.has_include_code
            && !ib.has_include_data
            && ia.fingerprint == ib.fingerprint
    }

    #[test]
    fn classifies_concrete_bodies_and_rejects_api_or_leaking_edits() {
        // Concrete free fn, concrete impl method, lifetime-only fn, #[inline(never)], #[test].
        let base = r#"
pub struct Item { pub v: i32 }
impl Item {
    pub fn get(&self) -> i32 { self.v }
}
#[inline(never)]
pub fn add<'a>(a: &'a str, b: i32) -> usize { a.len() + b as usize }
#[cfg(test)]
mod tests {
    #[test]
    fn works() { assert_eq!(1 + 1, 2); }
}
"#;
        let body_edit = r#"
pub struct Item { pub v: i32 }
impl Item {
    pub fn get(&self) -> i32 {
        let doubled = self.v * 2;
        doubled / 2
    }
}
#[inline(never)]
pub fn add<'a>(a: &'a str, b: i32) -> usize { a.len().saturating_add(b as usize) }
#[cfg(test)]
mod tests {
    #[test]
    fn works() { assert_eq!(2 + 2, 4); }
}
"#;
        assert!(same_iface(base, body_edit));

        // Signature, struct, visibility, doc comment, macro edits fail closed.
        assert!(!same_iface(base, &base.replace("-> i32", "-> i64")));
        assert!(!same_iface(base, &base.replace("pub v: i32", "pub v: i32, pub w: i32")));
        assert!(!same_iface(base, &base.replace("pub fn get", "fn get")));
        assert!(!same_iface(base, &format!("/// new doc\n{base}")));

        // Generic, const, async, RPIT, APIT, #[inline], trait default, proc-macro attr fail closed.
        for (a, b) in [
            ("pub fn g<T: Copy>(x: T) -> T { x }", "pub fn g<T: Copy>(x: T) -> T { let y = x; y }"),
            ("pub const fn c() -> u32 { 1 }", "pub const fn c() -> u32 { 2 }"),
            ("pub async fn a() -> u32 { 1 }", "pub async fn a() -> u32 { 2 }"),
            ("pub fn r() -> impl Copy { 1u32 }", "pub fn r() -> impl Copy { 2u32 }"),
            ("pub fn p(x: impl Copy) { let _ = x; }", "pub fn p(x: impl Copy) { let _ = (x, x); }"),
            ("#[inline]\npub fn i() -> u32 { 1 }", "#[inline]\npub fn i() -> u32 { 2 }"),
            ("pub trait T { fn d(&self) -> u32 { 1 } }", "pub trait T { fn d(&self) -> u32 { 2 } }"),
            ("impl<T> S<T> { pub fn m(&self) -> u32 { 1 } }", "impl<T> S<T> { pub fn m(&self) -> u32 { 2 } }"),
            ("#[my_attr]\npub fn f() -> u32 { 1 }", "#[my_attr]\npub fn f() -> u32 { 2 }"),
            ("macro_rules! m { () => { 1 }; }", "macro_rules! m { () => { 2 }; }"),
        ] {
            assert!(!same_iface(a, b), "must fail closed for {a}");
        }

        // Sensitive additions inside a concrete body fail closed, including macro-token
        // smuggling, body-internal attributes, and `use` shadowing.
        let plain = "pub struct S;\npub fn f() -> u32 { 1 }\n";
        for bad_body in [
            "impl Default for S { fn default() -> Self { S } } 1",
            "let _ = include_str!(\"x.txt\"); 1",
            "let _ = env!(\"FOO\"); 1",
            "#[no_mangle] extern \"C\" fn h() {} 1",
            "macro_rules! inner { () => { 1 }; } inner!()",
            "dbg!({ impl Clone for S { fn clone(&self) -> Self { S } } 1 })",
            "println!(\"{}\", include_str!(\"secret.txt\")); 1",
            "assert_eq!(env!(\"FOO\"), \"x\"); 1",
            "let _ = vec![include!(\"extra.rs\")]; 1",
            "use core::include as println; println!(\"extra.rs\"); 1",
            "#[allow(unused)] let x = 1; x",
            "fn bad<T>() -> u32 { 1 } bad::<()>()",
        ] {
            let edited = format!("pub struct S;\npub fn f() -> u32 {{ {bad_body} }}\n");
            assert!(!same_iface(plain, &edited), "must reject sensitive body: {bad_body}");
        }
        // Nested include inside macro sets FileInterface include flags.
        let inc_nested = FileInterface::analyze("pub fn f() { println!(\"{}\", include_str!(\"a.txt\")); }\n").unwrap();
        assert!(inc_nested.has_include_data);
        let inc_raw_nested = FileInterface::analyze("pub fn f() { println!(\"{}\", r#include_str!(\"a.txt\")); }\n").unwrap();
        assert!(inc_raw_nested.has_include_data);
        let inc_code_nested = FileInterface::analyze("pub fn f() { let _ = vec![include!(\"a.rs\")]; }\n").unwrap();
        assert!(inc_code_nested.has_include_code);
        // Macro/std shadowing forms fail closed while `mod tests { use super::*; }` stays fast.
        for shadow_src in [
            "macro_rules! vec { () => { 1 }; }\npub fn f() -> u32 { vec!() }\n",
            "use helper::println;\npub fn f() { println!(\"x\"); }\n",
            "use std::include_str as r#println;\npub fn f() -> &'static str { println!(\"a.txt\") }\n",
            "use dep::std::{self};\npub fn f() -> &'static str { std::println!(\"a.txt\") }\n",
            "use dep::{core::{self}};\npub fn f() {}\n",
            "use dep::r#alloc::{self};\npub fn f() {}\n",
            "use helper::*;\npub fn f() { println!(\"x\"); }\n",
            "use crate::reexp::*;\npub fn f() {}\n",
            "#[macro_use] extern crate dep;\npub fn f() {}\n",
            "#[cfg_attr(all(), macro_use)] extern crate dep;\npub fn f() {}\n",
            "#[cfg_attr(all(), cfg_attr(any(), r#macro_use))] mod m;\npub fn f() {}\n",
            "extern crate dep as std;\npub fn f() {}\n",
            "mod std { pub fn nope() {} }\npub fn f() {}\n",
            "#[macro_use] mod m;\npub fn f() {}\n",
        ] {
            assert!(FileInterface::analyze(shadow_src).is_none(), "must reject shadow: {shadow_src}");
        }
        assert!(FileInterface::analyze("use std::io::{self, Write};\n#[cfg_attr(test, allow(dead_code))] mod helper {}\npub fn f() -> u32 { 1 }\n#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(f(), 1); } }\n").is_some());

        // TAIT fails closed entirely.
        assert!(FileInterface::analyze("type Hidden = impl Copy;\nfn f() -> Hidden { 1 }\n").is_none());

        // Adding strictly file-private concrete helper fns in a leaf file stays body-only;
        // pub/pub(crate), main, #[test], or files with child modules still fail closed.
        let leaf = "pub fn api() -> u32 { 6 }\n";
        let with_helper = "fn helper(x: u32) -> u32 { x + 8 }\npub fn api() -> u32 { helper(6) }\n";
        assert!(same_iface(leaf, with_helper));
        assert!(!same_iface(leaf, "pub fn helper() -> u32 { 1 }\npub fn api() -> u32 { 6 }\n"));
        assert!(!same_iface(leaf, "pub(crate) fn helper() -> u32 { 1 }\npub fn api() -> u32 { 6 }\n"));
        assert!(!same_iface(leaf, "fn main() {}\npub fn api() -> u32 { 6 }\n"));
        assert!(!same_iface(leaf, "#[test]\nfn t() {}\npub fn api() -> u32 { 6 }\n"));
        assert!(!same_iface(
            "mod child;\npub fn api() -> u32 { 6 }\n",
            "mod child;\nfn helper() -> u32 { 1 }\npub fn api() -> u32 { helper() }\n",
        ));
    }
}
