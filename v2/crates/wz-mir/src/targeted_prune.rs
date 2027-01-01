//! Header-less untouched-body pruning and isolated 16 MiB RAM vault for targeted `check`.
//!
//! Unlike speculative delta pruning (`pruning_loader`), targeted check stops in
//! `after_expansion` and only runs `lint_mod` on dirty modules, so untouched files —
//! including parent modules containing out-of-line `mod child;` declarations — can have
//! eligible concrete bodies replaced with `{ loop {} }` with ZERO synthetic
//! `#![allow(...)]` headers while keeping every soundness guard (`forbid(`, TAIT,
//! `const`/`async`/`extern`, RPIT/APIT, generics, `where`, traits/macros, disallowed
//! attributes, and sensitive body tokens).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use std::{fs, io};

use rustc_span::source_map::{FileLoader, RealFileLoader};

use crate::pruning_loader::{
    FileFingerprint, PrunedPathsSink, ReadDigestsSink, STAT_RAM_OPENS, Tok, TokKind,
    find_matching_delim, lex_tokens, prune_rust_bodies_core, prune_rust_bodies_core_with_flags,
    record_vault_publish,
};

/// Upper bound on total UTF-8 byte weight held in the isolated targeted-check vault (32 MiB).
pub const MAX_TARGETED_VAULT_BYTES: usize = 32 * 1024 * 1024;

/// Options controlling [`prune_rust_bodies_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneOptions {
    /// Omit synthetic `#![allow(...)]` headers and allow pruning parent modules with
    /// out-of-line `mod child;` declarations.
    pub no_lint_header: bool,
}

/// Prunes eligible untouched function bodies according to `opts`.
pub fn prune_rust_bodies_with_options(src: &str, opts: PruneOptions) -> Option<String> {
    prune_rust_bodies_core(src, opts.no_lint_header, false)
}

/// Header-less body pruner used by [`TargetedPruneFileLoader`] for targeted `check`.
pub fn prune_rust_bodies_without_header(src: &str) -> Option<String> {
    prune_rust_bodies_core(src, true, false)
}

/// Header-less body pruner with optional non-test `#[cfg(test)]` block stripping.
pub fn prune_rust_bodies_after_expansion(src: &str, strip_cfg_test: bool) -> Option<String> {
    prune_rust_bodies_core(src, true, strip_cfg_test)
}

/// Returns `true` when an outer attribute's inner tokens represent `cfg(test)` or
/// `cfg(all(..., test, ...))` (guaranteed inactive when `cfg(test)` is not enabled).
pub(crate) fn is_cfg_test_attr(src: &str, inner: &[Tok]) -> bool {
    if inner.len() < 4 || !inner[0].is_kw(src, "cfg") || !inner[1].is_punct(src, "(") {
        return false;
    }
    let Some(close) = find_matching_delim(src, inner, 1, "(", ")") else {
        return false;
    };
    if close + 1 != inner.len() {
        return false;
    }
    let args = &inner[2..close];
    if args.len() == 1 && args[0].is_kw(src, "test") {
        return true;
    }
    if args.len() >= 4 && args[0].is_kw(src, "all") && args[1].is_punct(src, "(")
        && find_matching_delim(src, args, 1, "(", ")") == Some(args.len() - 1)
    {
        let mut depth = 0usize;
        let mut seg_start = 2usize;
        for j in 2..args.len() {
            let at_end = j == args.len() - 1;
            if !at_end && args[j].is_punct(src, "(") {
                depth += 1;
            } else if !at_end && args[j].is_punct(src, ")") {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && (at_end || args[j].is_punct(src, ",")) {
                if j == seg_start + 1 && args[seg_start].is_kw(src, "test") {
                    return true;
                }
                seg_start = j + 1;
            }
        }
    }
    false
}

/// Returns `true` if `tokens` contains a TAIT/ATPIT declaration (`type Alias = ... impl ...;`).
pub(crate) fn contains_tait_alias(src: &str, tokens: &[Tok]) -> bool {
    let mut i = 0usize;
    while i < tokens.len() {
        if !tokens[i].is_kw(src, "type") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let (mut paren, mut bracket, mut brace) = (0usize, 0usize, 0usize);
        let mut seen_eq = false;
        while j < tokens.len() {
            let t = tokens[j];
            let top = paren == 0 && bracket == 0 && brace == 0;
            if top && t.is_punct(src, ";") {
                break;
            }
            if t.kind == TokKind::Punct {
                match t.text(src) {
                    "(" => paren += 1,
                    ")" => paren = paren.saturating_sub(1),
                    "[" => bracket += 1,
                    "]" => bracket = bracket.saturating_sub(1),
                    "{" => brace += 1,
                    "}" => {
                        if brace == 0 {
                            break;
                        }
                        brace -= 1;
                    }
                    "=" if top => seen_eq = true,
                    _ => {}
                }
            } else if seen_eq && brace == 0 && t.is_kw(src, "impl") {
                return true;
            }
            j += 1;
        }
        i = j + 1;
    }
    false
}

fn match_cross_module_deny_lint(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "warnings" => Some("warnings"),
        "unused" => Some("unused"),
        "dead_code" => Some("dead_code"),
        "unused_imports" => Some("unused_imports"),
        "unused_macros" => Some("unused_macros"),
        "unreachable_pub" => Some("unreachable_pub"),
        "unused_crate_dependencies" => Some("unused_crate_dependencies"),
        "unused_extern_crates" => Some("unused_extern_crates"),
        "unfulfilled_lint_expectations" => Some("unfulfilled_lint_expectations"),
        _ => None,
    }
}

fn is_non_rustc_tool_prefix(raw: &str) -> bool {
    matches!(raw, "clippy" | "rustdoc")
}

fn scan_lint_attr_tokens(src: &str, inner: &[Tok], catch_expect: bool) -> Option<&'static str> {
    let mut i = 0usize;
    while i + 2 < inner.len() {
        let is_expect = catch_expect && inner[i].is_kw(src, "expect");
        let is_deny_or_forbid = inner[i].is_kw(src, "deny") || inner[i].is_kw(src, "forbid");
        if (is_expect || is_deny_or_forbid)
            && inner[i + 1].is_punct(src, "(")
            && let Some(close) = find_matching_delim(src, inner, i + 1, "(", ")")
        {
            let mut k = i + 2;
            let mut first_ident: Option<&str> = None;
            let mut last_ident: Option<&str> = None;
            let mut saw_path_sep = false;
            let mut skip_value = false;
            while k <= close {
                let at_end = k == close || inner[k].is_punct(src, ",");
                if at_end {
                    if !skip_value && let Some(name) = last_ident {
                        let is_tool_lint = saw_path_sep
                            && first_ident.is_some_and(is_non_rustc_tool_prefix);
                        if !is_tool_lint {
                            if is_expect {
                                return Some("expect");
                            }
                            if let Some(hit) = match_cross_module_deny_lint(name) {
                                return Some(hit);
                            }
                        }
                    }
                    first_ident = None;
                    last_ident = None;
                    saw_path_sep = false;
                    skip_value = false;
                } else if inner[k].is_punct(src, "=") {
                    skip_value = true;
                } else if !skip_value && inner[k].is_punct(src, ":") {
                    saw_path_sep = true;
                } else if !skip_value && matches!(inner[k].kind, TokKind::Ident | TokKind::RawIdent)
                {
                    let txt = inner[k].text(src);
                    if first_ident.is_none() {
                        first_ident = Some(txt);
                    }
                    last_ident = Some(txt);
                }
                k += 1;
            }
            i = close + 1;
            continue;
        }
        i += 1;
    }
    None
}

/// Checks crate-root inner `#![deny(...)]` / `#![forbid(...)]` (including `#![cfg_attr(..., deny(...))]`)
/// for cross-module lints that depend on unpruned untouched items.
pub(crate) fn crate_root_has_pruning_sensitive_deny(src: &str) -> Option<&'static str> {
    let tokens = lex_tokens(src);
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok.is_punct(src, "{") {
            brace_depth += 1;
        } else if tok.is_punct(src, "}") {
            brace_depth = brace_depth.saturating_sub(1);
        } else if brace_depth == 0
            && tok.is_punct(src, "#")
            && i + 2 < tokens.len()
            && tokens[i + 1].is_punct(src, "!")
            && tokens[i + 2].is_punct(src, "[")
            && let Some(close) = find_matching_delim(src, &tokens, i + 2, "[", "]")
        {
            if let Some(hit) = scan_lint_attr_tokens(src, &tokens[i + 3..close], false) {
                return Some(hit);
            }
            i = close + 1;
            continue;
        }
        i += 1;
    }
    None
}

/// Returns `true` if the outer attribute ending at `attr_close` attaches directly to a
/// private, non-exported module-level item (`fn`/`struct`/`enum`/`union`/`const`/`static`/`type`)
/// that cannot be referenced or affected by edits in another non-descendant file.
fn outer_attr_on_private_local_item(src: &str, tokens: &[Tok], attr_close: usize) -> bool {
    let mut j = attr_close + 1;
    while j < tokens.len() && tokens[j].is_punct(src, "#") {
        // Inner attribute following an outer attribute is malformed / not an item.
        if tokens.get(j + 1).is_some_and(|t| t.is_punct(src, "!")) {
            return false;
        }
        if !tokens.get(j + 1).is_some_and(|t| t.is_punct(src, "[")) {
            return false;
        }
        let Some(close) = find_matching_delim(src, tokens, j + 1, "[", "]") else {
            return false;
        };
        let inner = &tokens[j + 2..close];
        if inner.iter().any(|t| {
            t.kind == TokKind::Ident
                && matches!(
                    t.text(src),
                    "macro_export" | "no_mangle" | "export_name" | "used" | "link_section"
                )
        }) {
            return false;
        }
        j = close + 1;
    }
    let Some(first) = tokens.get(j) else {
        return false;
    };
    // Skip item qualifiers that do not widen visibility (`unsafe`, `const`, `async`).
    while j < tokens.len()
        && (tokens[j].is_kw(src, "unsafe")
            || tokens[j].is_kw(src, "const")
            || tokens[j].is_kw(src, "async"))
    {
        if tokens[j].is_kw(src, "const")
            && !tokens.get(j + 1).is_some_and(|t| t.is_kw(src, "fn") || t.is_kw(src, "unsafe"))
        {
            return true; // private `const NAME: T = ...;`
        }
        j += 1;
    }
    let _ = first;
    tokens.get(j).is_some_and(|t| {
        t.is_kw(src, "fn")
            || t.is_kw(src, "struct")
            || t.is_kw(src, "enum")
            || t.is_kw(src, "union")
            || t.is_kw(src, "static")
            || t.is_kw(src, "type")
    })
}

/// Scans an entire file for `#[expect(...)]`, `#![expect(...)]`, or `deny`/`forbid` of
/// pruning-sensitive rustc lints (ignoring non-rustc tool lints like `clippy::*`).
/// When `is_dirty_or_ancestor` is `false` (an untouched sibling/unrelated module), outer
/// attributes on top-level private non-exported items are exempt because no body edit in
/// another non-descendant file can reference them or alter their dead-code/lint status.
pub(crate) fn file_has_cross_file_pruning_lint_attr(
    src: &str,
    is_dirty_or_ancestor: bool,
) -> Option<&'static str> {
    match scan_cross_file_pruning_lint_attr(src, is_dirty_or_ancestor) {
        CrossFileLintScan::Clean => None,
        CrossFileLintScan::UntouchedPrivateFieldExpectDeadCode => Some("expect"),
        CrossFileLintScan::Blocked(lint) => Some(lint),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CrossFileLintScan {
    Clean,
    UntouchedPrivateFieldExpectDeadCode,
    Blocked(&'static str),
}

// Require a complete top-level record header. In particular, a keyword inside
// a macro argument or a function signature cannot introduce a field list.
fn record_header(src: &str, header: &[Tok]) -> bool {
    let mut i = 0;
    if header.first().is_some_and(|t| t.is_kw(src, "pub")) {
        i += 1;
        if header.get(i).is_some_and(|t| t.is_punct(src, "(")) {
            let Some(end) = find_matching_delim(src, header, i, "(", ")") else { return false };
            i = end + 1;
        }
    }
    let [kind, name, rest @ ..] = &header[i..] else { return false };
    (kind.is_kw(src, "struct") || kind.is_kw(src, "union"))
        && matches!(name.kind, TokKind::Ident | TokKind::RawIdent)
        && (rest.is_empty() || (rest[0].is_punct(src, "<") && rest.last().unwrap().is_punct(src, ">")))
}

fn private_field_expect(src: &str, tokens: &[Tok], inner: &[Tok], close: usize) -> bool {
    let [attr, open, lint, args @ .., end] = inner else { return false };
    if !attr.is_kw(src, "expect") || !open.is_punct(src, "(")
        || !lint.is_kw(src, "dead_code") || !end.is_punct(src, ")")
    {
        return false;
    }
    match args {
        [] => {}
        [comma, reason, eq, value] if comma.is_punct(src, ",") && reason.is_kw(src, "reason")
            && eq.is_punct(src, "=") && value.kind == TokKind::Literal
            && value.text(src).starts_with('"') && value.text(src).ends_with('"') => {}
        _ => return false,
    }
    let mut j = close + 1;
    while tokens.get(j).is_some_and(|t| t.is_punct(src, "#"))
        && tokens.get(j + 1).is_some_and(|t| t.is_punct(src, "["))
    {
        let Some(end) = find_matching_delim(src, tokens, j + 1, "[", "]") else { return false };
        j = end + 1;
    }
    matches!(&tokens[j..], [name, colon, ..]
        if matches!(name.kind, TokKind::Ident | TokKind::RawIdent)
            && !name.is_kw(src, "pub") && colon.is_punct(src, ":"))
}

pub(crate) fn scan_cross_file_pruning_lint_attr(
    src: &str,
    is_dirty_or_ancestor: bool,
) -> CrossFileLintScan {
    // Every hit in scan_lint_attr_tokens needs one of these exact keywords.
    // Avoid a second full tokenization of untouched files without them.
    if !src.contains("expect") && !src.contains("deny") && !src.contains("forbid") {
        return CrossFileLintScan::Clean;
    }
    let mut result = CrossFileLintScan::Clean;
    let mut item_start = 0;
    let mut outer_groups = 0usize;
    let mut field_start = None;
    let mut delim_stack: Vec<u8> = Vec::new();
    let mut angles = 0usize;
    let tokens = lex_tokens(src);
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok.is_punct(src, "{") {
            if brace_depth == 0 {
                field_start = (!is_dirty_or_ancestor && outer_groups == 0
                    && record_header(src, &tokens[item_start..i]))
                    .then_some(i + 1);
                delim_stack.clear();
                angles = 0;
            }
            brace_depth += 1;
            i += 1;
            continue;
        }
        if tok.is_punct(src, "}") {
            brace_depth = brace_depth.saturating_sub(1);
            if brace_depth == 0 {
                item_start = i + 1;
                field_start = None;
                delim_stack.clear();
                angles = 0;
            }
            i += 1;
            continue;
        }
        if brace_depth == 0 && tok.kind == TokKind::Punct {
            match tok.text(src) {
                "(" | "[" => outer_groups += 1,
                ")" | "]" => outer_groups = outer_groups.saturating_sub(1),
                ";" if outer_groups == 0 => item_start = i + 1,
                _ => {}
            }
        } else if brace_depth == 1 && field_start.is_some() && tok.kind == TokKind::Punct {
            match tok.text(src) {
                "(" => delim_stack.push(b'('),
                "[" => delim_stack.push(b'['),
                ")" if delim_stack.pop() != Some(b'(') => field_start = None,
                "]" if delim_stack.pop() != Some(b'[') => field_start = None,
                "<" if delim_stack.is_empty() => angles += 1,
                ">" if delim_stack.is_empty() => angles = angles.saturating_sub(1),
                "," if delim_stack.is_empty() && angles == 0 => field_start = Some(i + 1),
                _ => {}
            }
        }
        if tok.is_punct(src, "#") {
            let is_inner = tokens.get(i + 1).is_some_and(|t| t.is_punct(src, "!"));
            let bracket = if is_inner { i + 2 } else { i + 1 };
            if tokens.get(bracket).is_some_and(|t| t.is_punct(src, "["))
                && let Some(close) = find_matching_delim(src, &tokens, bracket, "[", "]")
            {
                let inner = &tokens[bracket + 1..close];
                let on_field = brace_depth == 1 && field_start == Some(i) && !is_inner;
                if let Some(hit) = scan_lint_attr_tokens(src, inner, true) {
                    if on_field && hit == "expect" && private_field_expect(src, &tokens, inner, close) {
                        result = CrossFileLintScan::UntouchedPrivateFieldExpectDeadCode;
                    } else if is_inner
                        || is_dirty_or_ancestor
                        || brace_depth > 0
                        || !outer_attr_on_private_local_item(src, &tokens, close)
                    {
                        return CrossFileLintScan::Blocked(hit);
                    }
                }
                if on_field {
                    field_start = Some(close + 1);
                } else if brace_depth == 0 && item_start == i {
                    item_start = close + 1;
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    result
}

/// Scans `<...>` starting at `open_lt`, returning `(close_gt, is_lifetime_only)`.
pub(crate) fn scan_angle_generics(src: &str, tokens: &[Tok], open_lt: usize) -> Option<(usize, bool)> {
    let (mut angle, mut paren, mut bracket, mut brace) = (0usize, 0usize, 0usize, 0usize);
    let mut lt_only = true;
    let mut idx = open_lt;
    while idx < tokens.len() {
        let tok = tokens[idx];
        if tok.kind == TokKind::Punct {
            match tok.text(src) {
                "<" if brace == 0 => angle += 1,
                ">" if brace == 0 => {
                    if idx > open_lt && tokens[idx - 1].is_punct(src, "=") {
                        lt_only = false;
                    } else if angle <= 1 {
                        return Some((idx, lt_only));
                    } else {
                        angle -= 1;
                    }
                }
                "(" => { paren += 1; lt_only = false; }
                ")" => paren = paren.saturating_sub(1),
                "[" => { bracket += 1; lt_only = false; }
                "]" => bracket = bracket.saturating_sub(1),
                "{" => { brace += 1; lt_only = false; }
                "}" => brace = brace.saturating_sub(1),
                "'" | "," | ":" | "+" if angle == 1 && paren == 0 && bracket == 0 && brace == 0 => {}
                _ => lt_only = false,
            }
        } else if idx > open_lt && !tokens[idx - 1].is_punct(src, "'") {
            lt_only = false;
        }
        idx += 1;
    }
    None
}

/// Strips non-doc `//` comments and `///` doc lines inside inter-token gaps preceding
/// attribute-safe `fn`/`impl`/`mod` items (preserving newlines so line numbers stay exact).
pub(crate) fn push_safe_doc_strips(
    src: &str,
    gaps: &[(usize, usize)],
    out: &mut Vec<(usize, usize, &'static str)>,
) {
    for &(g_start, g_end) in gaps {
        let slice = &src[g_start..g_end];
        if !slice.contains("//") || slice.contains("/*") {
            continue;
        }
        let mut off = 0usize;
        while off < slice.len() {
            let line_end = slice[off..].find('\n').map_or(slice.len(), |n| off + n);
            let seg = &slice[off..line_end];
            if let Some(c) = seg.find("//") && !seg[c..].starts_with("//!") {
                let trim_ws = (off > 0 || g_start == 0 || src.as_bytes()[g_start - 1] == b'\n')
                    && seg[..c].bytes().all(|b| b == b' ' || b == b'\t');
                let s = g_start + if trim_ws { off } else { off + c };
                let e = g_start + line_end;
                if e > s {
                    out.push((s, e, ""));
                }
            }
            off = if line_end < slice.len() { line_end + 1 } else { slice.len() };
        }
    }
}

/// Header-less untouched-body pruning for `after_expansion` targeted check & fast delta:
/// `lint_mod` only runs on dirty modules, so both leaf and parent modules (`mod child;`)
/// are pruned header-less (`no_lint_header = true`) with zero `#![allow(...)]` injection.
fn prune_untouched_safely(src: &str, flags: u8) -> Option<String> {
    let strip_cfg_test = (flags & 1) != 0;
    let prune_generic_and_inline = (flags & 2) != 0;
    prune_rust_bodies_core_with_flags(src, true, strip_cfg_test, prune_generic_and_inline)
}

#[inline]
pub(crate) fn pack_prune_flags(strip_cfg_test: bool, prune_generic_and_inline: bool) -> u8 {
    u8::from(strip_cfg_test) | (u8::from(prune_generic_and_inline) << 1)
}

struct TargetedVaultEntry {
    fingerprint: FileFingerprint,
    text: sync::Arc<str>,
    raw_blake3: Option<[u8; 32]>,
    was_pruned: bool,
    lint_scan_non_ancestor: CrossFileLintScan,
    weight: usize,
    ticket: AtomicU64,
    indexed_ticket: u64,
}

type VaultKey = (PathBuf, u8);

#[inline]
fn fast_text_sig(bytes: &[u8]) -> (usize, u64, u64) {
    let n = bytes.len();
    let head = if n >= 8 {
        u64::from_le_bytes(bytes[..8].try_into().unwrap())
    } else {
        let mut buf = [0u8; 8];
        buf[..n].copy_from_slice(bytes);
        u64::from_le_bytes(buf)
    };
    let tail = if n >= 8 {
        u64::from_le_bytes(bytes[n - 8..].try_into().unwrap())
    } else {
        head
    };
    (n, head, tail)
}

/// Isolated 32 MiB byte-bounded LRU cache for header-less targeted-check sources.
struct TargetedPruneVault {
    cap_bytes: usize,
    used_bytes: usize,
    next_ticket: AtomicU64,
    by_path: HashMap<VaultKey, TargetedVaultEntry>,
    by_sig: HashMap<(usize, u64, u64), Vec<VaultKey>>,
    recency: BTreeMap<u64, VaultKey>,
}

impl TargetedPruneVault {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            next_ticket: AtomicU64::new(0),
            by_path: HashMap::new(),
            by_sig: HashMap::new(),
            recency: BTreeMap::new(),
        }
    }

    fn alloc_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn clear(&mut self) {
        self.by_path.clear();
        self.by_sig.clear();
        self.recency.clear();
        self.used_bytes = 0;
        self.next_ticket.store(0, Ordering::Relaxed);
    }

    fn unlink_sig(&mut self, key: &VaultKey, text: &str) {
        let sig = fast_text_sig(text.as_bytes());
        if let Some(bucket) = self.by_sig.get_mut(&sig) {
            bucket.retain(|k| k != key);
            if bucket.is_empty() {
                self.by_sig.remove(&sig);
            }
        }
    }

    fn evict_key(&mut self, key: &VaultKey) {
        if let Some(removed) = self.by_path.remove(key) {
            self.unlink_sig(key, &removed.text);
            self.recency.remove(&removed.indexed_ticket);
            self.used_bytes = self.used_bytes.saturating_sub(removed.weight);
        }
    }

    fn evict_path(&mut self, path: &Path) {
        for flags in 0..4u8 {
            self.evict_key(&(path.to_path_buf(), flags));
        }
    }

    fn get(
        &self,
        path: &Path,
        flags: u8,
        expected: &FileFingerprint,
    ) -> Option<(sync::Arc<str>, Option<[u8; 32]>, bool)> {
        let entry = self.by_path.get(&(path.to_path_buf(), flags))?;
        if &entry.fingerprint != expected {
            return None;
        }
        let ticket = self.alloc_ticket();
        entry.ticket.fetch_max(ticket, Ordering::Relaxed);
        Some((sync::Arc::clone(&entry.text), entry.raw_blake3, entry.was_pruned))
    }

    fn has_warm_with_digest(&self, path: &Path, flags: u8, expected: &FileFingerprint) -> bool {
        self.by_path
            .get(&(path.to_path_buf(), flags))
            .is_some_and(|e| &e.fingerprint == expected && e.raw_blake3.is_some())
    }

    fn lookup_non_ancestor_lint_by_src(&self, src: &str) -> Option<CrossFileLintScan> {
        let sig = fast_text_sig(src.as_bytes());
        let keys = self.by_sig.get(&sig)?;
        for key in keys {
            if let Some(entry) = self.by_path.get(key)
                && entry.text.as_bytes() == src.as_bytes()
            {
                return Some(entry.lint_scan_non_ancestor);
            }
        }
        None
    }

    fn record(
        &mut self,
        path: PathBuf,
        flags: u8,
        fingerprint: FileFingerprint,
        text: sync::Arc<str>,
        raw_blake3: Option<[u8; 32]>,
        was_pruned: bool,
        lint_scan_non_ancestor: CrossFileLintScan,
    ) {
        let key = (path, flags);
        self.evict_key(&key);
        let weight = text.len().saturating_add(if raw_blake3.is_some() { 32 } else { 0 }).max(1);
        if weight > self.cap_bytes {
            return;
        }
        while self.used_bytes.saturating_add(weight) > self.cap_bytes {
            let Some((queued, oldest)) = self.recency.pop_first() else {
                break;
            };
            let latest = match self.by_path.get(&oldest) {
                Some(e) => e.ticket.load(Ordering::Relaxed),
                None => continue,
            };
            if latest > queued {
                if let Some(e) = self.by_path.get_mut(&oldest) {
                    e.indexed_ticket = latest;
                }
                self.recency.insert(latest, oldest);
                continue;
            }
            if let Some(evicted) = self.by_path.remove(&oldest) {
                self.unlink_sig(&oldest, &evicted.text);
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
            }
        }
        let ticket = self.alloc_ticket();
        let sig = fast_text_sig(text.as_bytes());
        self.by_sig.entry(sig).or_default().push(key.clone());
        self.recency.insert(ticket, key.clone());
        self.used_bytes = self.used_bytes.saturating_add(weight);
        self.by_path.insert(
            key,
            TargetedVaultEntry {
                fingerprint,
                text,
                raw_blake3,
                was_pruned,
                lint_scan_non_ancestor,
                weight,
                ticket: AtomicU64::new(ticket),
                indexed_ticket: ticket,
            },
        );
    }
}

static TARGETED_VAULT: sync::OnceLock<sync::RwLock<TargetedPruneVault>> = sync::OnceLock::new();

fn shared_targeted_vault() -> &'static sync::RwLock<TargetedPruneVault> {
    TARGETED_VAULT.get_or_init(|| sync::RwLock::new(TargetedPruneVault::with_capacity(MAX_TARGETED_VAULT_BYTES)))
}

fn read_vault() -> sync::RwLockReadGuard<'static, TargetedPruneVault> {
    shared_targeted_vault().read().unwrap_or_else(|e| e.into_inner())
}

fn write_vault() -> sync::RwLockWriteGuard<'static, TargetedPruneVault> {
    shared_targeted_vault().write().unwrap_or_else(|e| e.into_inner())
}

/// Clears the isolated 32 MiB [`TargetedPruneVault`].
pub fn clear_targeted_prune_cache() {
    write_vault().clear();
}

/// Returns the cached non-ancestor cross-file lint scan result when `src` matches an
/// untouched vault entry by exact byte content (immune to `--remap-path-prefix`),
/// avoiding serial re-lexing of unchanged files on every fast delta.
pub(crate) fn cached_non_ancestor_lint_scan(src: &str) -> Option<CrossFileLintScan> {
    read_vault().lookup_non_ancestor_lint_by_src(src)
}

/// Pre-populates [`TargetedPruneVault`] in parallel across worker threads for cold
/// untouched `.rs` files recorded in the crate's delta baseline before `rustc` starts
/// parsing serially, cutting cold first-edit pruning latency by ~5-8x.
pub fn prewarm_after_expansion_vault(
    source_files: &BTreeMap<String, String>,
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    strip_cfg_test: bool,
) {
    prewarm_after_expansion_vault_with_flags(
        source_files,
        changed_files,
        skip_prune_files,
        pack_prune_flags(strip_cfg_test, false),
    );
}

/// Like [`prewarm_after_expansion_vault`], accepting packed pruning mode flags.
pub fn prewarm_after_expansion_vault_with_flags(
    source_files: &BTreeMap<String, String>,
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    prune_flags: u8,
) {
    if source_files.len() < 4 {
        return;
    }
    let mut excluded: HashSet<PathBuf> = HashSet::with_capacity(
        (changed_files.len() + skip_prune_files.len()).saturating_mul(2),
    );
    for p in changed_files.iter().chain(skip_prune_files.iter()) {
        if let Ok(c) = fs::canonicalize(p) {
            excluded.insert(c);
        }
        excluded.insert(p.clone());
    }
    let cold: Vec<(PathBuf, FileFingerprint)> = {
        let vault = read_vault();
        source_files
            .keys()
            .filter_map(|raw| {
                let path = PathBuf::from(raw);
                if path.extension().and_then(OsStr::to_str) != Some("rs")
                    || excluded.contains(&path)
                {
                    return None;
                }
                let fp = FileFingerprint::capture(&path)?;
                if vault.has_warm_with_digest(&path, prune_flags, &fp) {
                    return None;
                }
                Some((path, fp))
            })
            .collect()
    };
    if cold.len() < 4 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(cold.len());
    let chunk_size = cold.len().div_ceil(threads);
    let results: Vec<(PathBuf, FileFingerprint, sync::Arc<str>, [u8; 32], bool, CrossFileLintScan, u64, Instant)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = cold
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (path, pre_fp) in chunk {
                            let Ok(contents) = fs::read_to_string(path) else {
                                continue;
                            };
                            let t0 = Instant::now();
                            let digest = *blake3::hash(contents.as_bytes()).as_bytes();
                            let (out, was_pruned) = match prune_untouched_safely(&contents, prune_flags) {
                                Some(pruned) => (pruned, true),
                                None => (contents, false),
                            };
                            let lint_scan = scan_cross_file_pruning_lint_attr(&out, false);
                            let Some(post_fp) = FileFingerprint::capture(path) else {
                                continue;
                            };
                            if *pre_fp == post_fp {
                                let len = out.len() as u64;
                                local.push((
                                    path.clone(),
                                    post_fp,
                                    sync::Arc::from(out.as_str()),
                                    digest,
                                    was_pruned,
                                    lint_scan,
                                    len,
                                    t0,
                                ));
                            }
                        }
                        local
                    })
                })
                .collect();
            let mut merged = Vec::with_capacity(cold.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    merged.extend(part);
                }
            }
            merged
        });
    if results.is_empty() {
        return;
    }
    let mut vault = write_vault();
    for (path, fp, text, digest, was_pruned, lint_scan, len, t0) in results {
        vault.record(path, prune_flags, fp, text, Some(digest), was_pruned, lint_scan);
        record_vault_publish(len, t0);
    }
}

/// Header-less body-pruning [`FileLoader`] backed by the isolated 32 MiB [`TargetedPruneVault`].
#[derive(Debug, Clone)]
pub struct TargetedPruneFileLoader {
    bypassed: HashSet<PathBuf>,
    skip_prune: HashSet<PathBuf>,
    prune_flags: u8,
    pruned_paths: Option<PrunedPathsSink>,
    read_digests: Option<ReadDigestsSink>,
}

impl TargetedPruneFileLoader {
    pub fn new(changed_files: &[PathBuf]) -> Self {
        let mut bypassed = HashSet::with_capacity(changed_files.len().saturating_mul(2));
        for item in changed_files {
            if let Ok(canon) = fs::canonicalize(item) {
                bypassed.insert(canon);
            }
            bypassed.insert(item.clone());
        }
        Self {
            bypassed,
            skip_prune: HashSet::new(),
            prune_flags: 0,
            pruned_paths: None,
            read_digests: None,
        }
    }

    pub fn with_strip_cfg_test(mut self, strip_cfg_test: bool) -> Self {
        self.prune_flags = (self.prune_flags & !1) | u8::from(strip_cfg_test);
        self
    }

    pub fn with_prune_flags(mut self, prune_flags: u8) -> Self {
        self.prune_flags = prune_flags;
        self
    }

    pub fn with_skip_prune(mut self, skip_prune_files: &HashSet<PathBuf>) -> Self {
        for item in skip_prune_files {
            if let Ok(canon) = fs::canonicalize(item) {
                self.skip_prune.insert(canon);
            }
            self.skip_prune.insert(item.clone());
        }
        self
    }

    pub fn with_pruned_paths(mut self, pruned_paths: PrunedPathsSink) -> Self {
        self.pruned_paths = Some(pruned_paths);
        self
    }

    pub fn with_read_digests(mut self, read_digests: ReadDigestsSink) -> Self {
        self.read_digests = Some(read_digests);
        self
    }

    fn is_bypassed(&self, raw: &Path, canonical: &Path) -> bool {
        raw.extension().and_then(OsStr::to_str) != Some("rs")
            || self.bypassed.contains(raw)
            || self.bypassed.contains(canonical)
    }

    fn should_prune(&self, raw: &Path, canonical: &Path) -> bool {
        !self.skip_prune.contains(raw) && !self.skip_prune.contains(canonical)
    }

    fn note_pruned(&self, canonical: &Path) {
        if let Some(sink) = &self.pruned_paths {
            sink.lock().unwrap_or_else(|e| e.into_inner()).insert(canonical.to_path_buf());
        }
    }

    fn note_digest(&self, canonical: &Path, fp: FileFingerprint, digest: [u8; 32]) {
        if let Some(sink) = &self.read_digests {
            sink.lock().unwrap_or_else(|e| e.into_inner()).insert(canonical.to_path_buf(), (fp, digest));
        }
    }

    fn load_source(&self, path: &Path) -> io::Result<String> {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if self.is_bypassed(path, &canonical) {
            let contents = RealFileLoader.read_file(path)?;
            write_vault().evict_path(&canonical);
            return Ok(contents);
        }
        let want_prune = self.should_prune(path, &canonical);
        let pre_fp = FileFingerprint::capture(&canonical);
        if want_prune
            && let Some(fp) = pre_fp
            && let Some((arc, raw_blake3, was_pruned)) =
                read_vault().get(&canonical, self.prune_flags, &fp)
            && (self.read_digests.is_none() || raw_blake3.is_some())
        {
            if let Some(digest) = raw_blake3 {
                self.note_digest(&canonical, fp, digest);
            }
            STAT_RAM_OPENS.fetch_add(1, Ordering::Relaxed);
            if was_pruned {
                self.note_pruned(&canonical);
            }
            return Ok(arc.as_ref().to_owned());
        }
        let contents = match RealFileLoader.read_file(path) {
            Ok(text) => text,
            Err(err) => {
                write_vault().evict_path(&canonical);
                return Err(err);
            }
        };
        let t0 = Instant::now();
        let raw_blake3 = self
            .read_digests
            .is_some()
            .then(|| *blake3::hash(contents.as_bytes()).as_bytes());
        let (out, was_pruned) = if want_prune {
            match prune_untouched_safely(&contents, self.prune_flags) {
                Some(pruned) => (pruned, true),
                None => (contents, false),
            }
        } else {
            (contents, false)
        };
        if was_pruned {
            self.note_pruned(&canonical);
        }
        let post_fp = FileFingerprint::capture(&canonical);
        if let (Some(before), Some(after)) = (pre_fp, post_fp) && before == after {
            if let Some(digest) = raw_blake3 {
                self.note_digest(&canonical, after, digest);
            }
            if want_prune {
                let lint_scan = scan_cross_file_pruning_lint_attr(&out, false);
                write_vault().record(
                    canonical,
                    self.prune_flags,
                    after,
                    sync::Arc::from(out.as_str()),
                    raw_blake3,
                    was_pruned,
                    lint_scan,
                );
                record_vault_publish(out.len() as u64, t0);
            }
        } else {
            write_vault().evict_path(&canonical);
        }
        Ok(out)
    }
}

/// Builds a header-less targeted-check [`FileLoader`] backed by the isolated 32 MiB vault.
pub fn make_targeted_check_file_loader(changed_files: &[PathBuf]) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(TargetedPruneFileLoader::new(changed_files))
}

/// Like [`make_targeted_check_file_loader`], recording canonical paths whose bodies were pruned.
pub fn make_targeted_check_file_loader_with_sink(
    changed_files: &[PathBuf],
    pruned_paths: PrunedPathsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(TargetedPruneFileLoader::new(changed_files).with_pruned_paths(pruned_paths))
}

/// Builds a header-less `after_expansion` delta/live-patch [`FileLoader`] backed by the
/// isolated vault, recording pruned paths and raw-file BLAKE3 digests for untouched files.
pub fn make_after_expansion_delta_file_loader(
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    pruned_paths: PrunedPathsSink,
    read_digests: ReadDigestsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    make_after_expansion_delta_file_loader_with_opts(
        changed_files,
        skip_prune_files,
        false,
        pruned_paths,
        read_digests,
    )
}

/// Like [`make_after_expansion_delta_file_loader`], with packed pruning mode flags.
pub fn make_after_expansion_delta_file_loader_with_flags(
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    prune_flags: u8,
    pruned_paths: PrunedPathsSink,
    read_digests: ReadDigestsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    Box::new(
        TargetedPruneFileLoader::new(changed_files)
            .with_skip_prune(skip_prune_files)
            .with_prune_flags(prune_flags)
            .with_pruned_paths(pruned_paths)
            .with_read_digests(read_digests),
    )
}

/// Like [`make_after_expansion_delta_file_loader`], with optional non-test `#[cfg(test)]`
/// block stripping for untouched files.
pub fn make_after_expansion_delta_file_loader_with_opts(
    changed_files: &[PathBuf],
    skip_prune_files: &HashSet<PathBuf>,
    strip_cfg_test: bool,
    pruned_paths: PrunedPathsSink,
    read_digests: ReadDigestsSink,
) -> Box<dyn FileLoader + Send + Sync> {
    make_after_expansion_delta_file_loader_with_flags(
        changed_files,
        skip_prune_files,
        pack_prune_flags(strip_cfg_test, false),
        pruned_paths,
        read_digests,
    )
}

impl FileLoader for TargetedPruneFileLoader {
    fn file_exists(&self, path: &Path) -> bool { RealFileLoader.file_exists(path) }
    fn current_directory(&self) -> io::Result<PathBuf> { RealFileLoader.current_directory() }
    fn read_binary_file(&self, path: &Path) -> io::Result<sync::Arc<[u8]>> { RealFileLoader.read_binary_file(path) }
    fn read_file(&self, path: &Path) -> io::Result<String> { self.load_source(path) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pruning_loader::{clear_prune_cache, make_pruning_file_loader, prune_rust_bodies};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    static VAULT_LOCK: Mutex<()> = Mutex::new(());
    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("wz_targeted_prune_{tag}_{}_{id}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn targeted_pruner_omits_lint_header_and_prunes_parent_modules() {
        let parent = "pub mod child;\npub fn parent_fn(x: u32) -> u32 { x + 1 }\n";
        assert_eq!(prune_rust_bodies(parent), None, "speculative pruner must skip parent mod");
        let pruned = prune_rust_bodies_without_header(parent).expect("targeted pruner prunes parent");
        assert!(!pruned.contains("#![allow("), "must not inject lint header:\n{pruned}");
        assert_eq!(pruned, "pub mod child;\npub fn parent_fn(x: u32) -> u32 { loop {} }\n");
    }

    #[test]
    fn targeted_pruner_preserves_forbid_tait_and_soundness_guards() {
        assert_eq!(prune_rust_bodies_without_header("#![forbid(dead_code)]\npub fn f() -> u32 { 1 }\n"), None);
        assert_eq!(prune_rust_bodies_without_header("type It = impl Iterator<Item = u32>;\npub fn f() -> It { 0..1 }\n"), None);
        assert_eq!(prune_rust_bodies_without_header("#[define_opaque(It)]\npub fn f() -> u32 { 1 }\n"), None);
        let mixed = "pub const fn c() -> u32 { 1 }\npub async fn a() -> u32 { 2 }\npub fn g<T>(x: T) -> T { x }\npub fn ok(x: u32) -> u32 { x + 5 }\n";
        let pruned = prune_rust_bodies_without_header(mixed).expect("plain fn pruned");
        assert!(!pruned.contains("#![allow("));
        assert!(pruned.contains("pub const fn c() -> u32 { 1 }"));
        assert!(pruned.contains("pub async fn a() -> u32 { 2 }"));
        assert!(pruned.contains("pub fn g<T>(x: T) -> T { x }"));
        assert!(pruned.contains("pub fn ok(x: u32) -> u32 { loop {} }"));
    }

    #[test]
    fn targeted_vault_is_isolated_from_verbatim_vault_and_bypasses_changed_files() {
        let _g = VAULT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();
        let dir = ScratchDir::new("iso");
        let untouched = dir.0.join("parent.rs");
        let dirty = dir.0.join("dirty.rs");
        let src = "pub mod dirty;\npub fn compute(x: u64) -> u64 { x.wrapping_mul(7) }\n";
        let dirty_src = "pub fn edit(x: u64) -> u64 { x + 1 }\n";
        fs::write(&untouched, src).unwrap();
        fs::write(&dirty, dirty_src).unwrap();

        let sink: PrunedPathsSink = sync::Arc::new(Mutex::new(HashSet::new()));
        let loader = make_targeted_check_file_loader_with_sink(std::slice::from_ref(&dirty), sync::Arc::clone(&sink));
        let got_parent = loader.read_file(&untouched).unwrap();
        assert!(got_parent.contains("{ loop {} }") && !got_parent.contains("#![allow("));
        assert_eq!(loader.read_file(&untouched).unwrap(), got_parent, "warm RAM vault hit");
        assert_eq!(loader.read_file(&dirty).unwrap(), dirty_src, "changed file bypassed");
        let canon = fs::canonicalize(&untouched).unwrap();
        assert!(sink.lock().unwrap().contains(&canon));
        assert_eq!(make_pruning_file_loader(&[]).read_file(&untouched).unwrap(), src, "verbatim vault stays isolated");
        clear_prune_cache();
        assert!(read_vault().by_path.is_empty());
    }

    #[test]
    fn crate_root_deny_scanner_catches_cross_module_denies_only() {
        assert_eq!(crate_root_has_pruning_sensitive_deny("#![deny(dead_code)]\nfn f(){}"), Some("dead_code"));
        assert_eq!(crate_root_has_pruning_sensitive_deny("#![forbid(unused_imports)]\n"), Some("unused_imports"));
        assert_eq!(crate_root_has_pruning_sensitive_deny("#![cfg_attr(not(test), deny(warnings))]\n"), Some("warnings"));
        assert_eq!(crate_root_has_pruning_sensitive_deny("#![forbid(unsafe_code)]\n// #![deny(dead_code)]\n"), None);
        assert_eq!(crate_root_has_pruning_sensitive_deny("#![deny(clippy::dead_code)]\n"), None);
    }

    #[test]
    fn only_untouched_private_record_fields_can_defer_dead_code() {
        use CrossFileLintScan::*;
        for src in [
            r#"pub(crate) struct Host { pub id: i32, #[cfg(windows)] #[expect(dead_code, reason = "held")] #[doc = "guard"] job: Job }"#,
            "struct S<T> { #[expect(dead_code)] x: T }",
            "union U { #[expect(dead_code)] #[cfg(unix)] x: i32 }",
        ] {
            assert_eq!(scan_cross_file_pruning_lint_attr(src, false), UntouchedPrivateFieldExpectDeadCode);
            assert_eq!(scan_cross_file_pruning_lint_attr(src, true), Blocked("expect"));
            assert_eq!(file_has_cross_file_pruning_lint_attr(src, false), Some("expect"));
        }
        for src in [
            "struct S { #[expect(dead_code)] pub x: i32 }",
            "struct S { #[expect(dead_code)] #[cfg(unix)] pub(crate) x: i32 }",
            "enum E { #[expect(dead_code)] V }",
            "enum E { V { #[expect(dead_code)] x: i32 } }",
            "struct S { #[expect(unused_imports)] x: i32 }",
            "struct S { #[expect(dead_code, unused)] x: i32 }",
            "struct S { #[cfg_attr(unix, expect(dead_code))] x: i32 }",
            "struct S { #[expect(dead_code)] x: i32, #[expect(dead_code)] pub y: i32 }",
            "mod m { struct S { #[expect(dead_code)] x: i32 } }",
            "fn f() { #[expect(dead_code)] x: i32 }",
            "m!(struct S { #[expect(dead_code)] x: i32 });",
            "m!(x; struct S { #[expect(dead_code)] x: i32 });",
            "struct S { f: fn(#[expect(dead_code)] x: i32) }",
            "struct S { f: m!(>, #[expect(dead_code)] x: i32) }",
            "struct S { f: m!([)], #[expect(dead_code)] x: i32) }",
        ] {
            assert_eq!(scan_cross_file_pruning_lint_attr(src, false), Blocked("expect"), "{src}");
        }
    }

    #[test]
    fn cross_file_lint_scanner_exempts_clippy_and_untouched_private_expect() {
        let priv_expect = "#[expect(dead_code)]\nfn helper() -> i32 { 1 }\n";
        assert_eq!(file_has_cross_file_pruning_lint_attr(priv_expect, false), None);
        assert_eq!(file_has_cross_file_pruning_lint_attr(priv_expect, true), Some("expect"));

        let pub_expect = "#[expect(dead_code)]\npub fn helper() -> i32 { 1 }\n";
        assert_eq!(file_has_cross_file_pruning_lint_attr(pub_expect, false), Some("expect"));

        let inner_expect = "#![expect(dead_code)]\nfn helper() -> i32 { 1 }\n";
        assert_eq!(file_has_cross_file_pruning_lint_attr(inner_expect, false), Some("expect"));

        let clippy_expect = "#[expect(clippy::too_many_arguments)]\npub fn f(a: i32) -> i32 { a }\n";
        assert_eq!(file_has_cross_file_pruning_lint_attr(clippy_expect, true), None);
    }

    #[test]
    fn headerless_pruner_prunes_closures_array_repeats_and_tests_and_upgrades_digests() {
        let _g = VAULT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_prune_cache();
        let src = "pub fn f(xs: &[i32]) -> [i32; 4] { let g = |v: i32| v + 1; [g(xs[0]); 4] }\n#[test]\nfn t1() { assert_eq!(1, 1); }\n";
        let pruned = prune_rust_bodies_without_header(src).expect("should prune");
        assert!(pruned.contains("pub fn f(xs: &[i32]) -> [i32; 4] { loop {} }"), "{pruned}");
        assert!(pruned.contains("fn t1() { loop {} }"), "{pruned}");

        // Check-only load populates vault without digest; delta load upgrades with digest.
        let dir = ScratchDir::new("digest_upgrade");
        let file = dir.0.join("m.rs");
        fs::write(&file, src).unwrap();
        let check_loader = make_targeted_check_file_loader(&[]);
        assert_eq!(check_loader.read_file(&file).unwrap(), pruned);

        let digests: ReadDigestsSink = sync::Arc::new(Mutex::new(HashMap::new()));
        let pruned_sink: PrunedPathsSink = sync::Arc::new(Mutex::new(HashSet::new()));
        let delta_loader = make_after_expansion_delta_file_loader(&[], &HashSet::new(), pruned_sink, sync::Arc::clone(&digests));
        assert_eq!(delta_loader.read_file(&file).unwrap(), pruned);
        let canon = fs::canonicalize(&file).unwrap();
        let expected_hash = *blake3::hash(src.as_bytes()).as_bytes();
        assert_eq!(digests.lock().unwrap().get(&canon).map(|(_, h)| *h), Some(expected_hash));
        clear_prune_cache();
    }
}
