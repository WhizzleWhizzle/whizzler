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
    FileFingerprint, PrunedPathsSink, STAT_RAM_OPENS, Tok, TokKind, find_matching_delim,
    lex_tokens, prune_rust_bodies_core, record_vault_publish,
};

/// Upper bound on total UTF-8 byte weight held in the isolated targeted-check vault (16 MiB).
pub const MAX_TARGETED_VAULT_BYTES: usize = 16 * 1024 * 1024;

/// Options controlling [`prune_rust_bodies_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneOptions {
    /// Omit synthetic `#![allow(...)]` headers and allow pruning parent modules with
    /// out-of-line `mod child;` declarations.
    pub no_lint_header: bool,
}

/// Prunes eligible untouched function bodies according to `opts`.
pub fn prune_rust_bodies_with_options(src: &str, opts: PruneOptions) -> Option<String> {
    prune_rust_bodies_core(src, opts.no_lint_header)
}

/// Header-less body pruner used by [`TargetedPruneFileLoader`] for targeted `check`.
pub fn prune_rust_bodies_without_header(src: &str) -> Option<String> {
    prune_rust_bodies_core(src, true)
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

fn scan_lint_attr_tokens(src: &str, inner: &[Tok], catch_expect: bool) -> Option<&'static str> {
    let mut i = 0usize;
    while i + 2 < inner.len() {
        if catch_expect && inner[i].is_kw(src, "expect") && inner[i + 1].is_punct(src, "(") {
            return Some("expect");
        }
        if (inner[i].is_kw(src, "deny") || inner[i].is_kw(src, "forbid"))
            && inner[i + 1].is_punct(src, "(")
            && let Some(close) = find_matching_delim(src, inner, i + 1, "(", ")")
        {
            let mut k = i + 2;
            let mut last_ident: Option<&str> = None;
            let mut skip_value = false;
            while k <= close {
                let at_end = k == close || inner[k].is_punct(src, ",");
                if at_end {
                    if !skip_value
                        && let Some(name) = last_ident
                        && let Some(hit) = match_cross_module_deny_lint(name)
                    {
                        return Some(hit);
                    }
                    last_ident = None;
                    skip_value = false;
                } else if inner[k].is_punct(src, "=") {
                    skip_value = true;
                } else if !skip_value && matches!(inner[k].kind, TokKind::Ident | TokKind::RawIdent)
                {
                    last_ident = Some(inner[k].text(src));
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

/// Scans an entire file (inner or outer attributes at any depth) for `#[expect(...)]`,
/// `#![expect(...)]`, or `deny`/`forbid` of pruning-sensitive lints (`dead_code`,
/// `unfulfilled_lint_expectations`, `unused_imports`, `unused_macros`, `warnings`, `unused`).
pub(crate) fn file_has_pruning_sensitive_lint_attr(src: &str) -> Option<&'static str> {
    let tokens = lex_tokens(src);
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        if tokens[i].is_punct(src, "#") {
            let bracket = if tokens.get(i + 1).is_some_and(|t| t.is_punct(src, "!")) {
                i + 2
            } else {
                i + 1
            };
            if tokens.get(bracket).is_some_and(|t| t.is_punct(src, "["))
                && let Some(close) = find_matching_delim(src, &tokens, bracket, "[", "]")
            {
                if let Some(hit) = scan_lint_attr_tokens(src, &tokens[bracket + 1..close], true) {
                    return Some(hit);
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    None
}

fn has_out_of_line_mod(src: &str, tokens: &[Tok]) -> bool {
    let mut i = 0usize;
    while i + 2 < tokens.len() {
        if tokens[i].is_kw(src, "mod")
            && matches!(tokens[i + 1].kind, TokKind::Ident | TokKind::RawIdent)
            && tokens[i + 2].is_punct(src, ";")
        {
            return true;
        }
        i += 1;
    }
    false
}

fn has_use_or_macro_rules(src: &str, tokens: &[Tok]) -> bool {
    tokens.iter().any(|t| t.is_kw(src, "use") || (t.kind == TokKind::Ident && t.text(src) == "macro_rules"))
}

/// Safe targeted-check pruning for untouched files:
/// - Skips any file with pruning-sensitive `deny`/`forbid`/`expect` attributes.
/// - For untouched leaf modules (no out-of-line `mod child;`), inserts `#![allow(...)]`
///   via `prune_rust_bodies_core(src, false)` so pruned bodies never trigger spurious
///   `unused_imports` / `unused_macros` / `dead_code` warnings.
/// - For untouched parent modules (`mod child;`), prunes header-less ONLY when the file has
///   no `use` or `macro_rules!` (avoiding both spurious warnings and leaked `#![allow(...)]`).
fn prune_untouched_safely(src: &str) -> Option<String> {
    if file_has_pruning_sensitive_lint_attr(src).is_some() {
        return None;
    }
    let tokens = lex_tokens(src);
    if has_out_of_line_mod(src, &tokens) {
        if has_use_or_macro_rules(src, &tokens) {
            return None;
        }
        prune_rust_bodies_core(src, true)
    } else {
        prune_rust_bodies_core(src, false)
    }
}

struct TargetedVaultEntry {
    fingerprint: FileFingerprint,
    text: sync::Arc<str>,
    was_pruned: bool,
    weight: usize,
    ticket: AtomicU64,
    indexed_ticket: u64,
}

/// Isolated 16 MiB byte-bounded LRU cache for header-less targeted-check sources.
struct TargetedPruneVault {
    cap_bytes: usize,
    used_bytes: usize,
    next_ticket: AtomicU64,
    by_path: HashMap<PathBuf, TargetedVaultEntry>,
    recency: BTreeMap<u64, PathBuf>,
}

impl TargetedPruneVault {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            next_ticket: AtomicU64::new(0),
            by_path: HashMap::new(),
            recency: BTreeMap::new(),
        }
    }

    fn alloc_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn clear(&mut self) {
        self.by_path.clear();
        self.recency.clear();
        self.used_bytes = 0;
        self.next_ticket.store(0, Ordering::Relaxed);
    }

    fn evict_path(&mut self, path: &Path) {
        if let Some(removed) = self.by_path.remove(path) {
            self.recency.remove(&removed.indexed_ticket);
            self.used_bytes = self.used_bytes.saturating_sub(removed.weight);
        }
    }

    fn get(&self, path: &Path, expected: &FileFingerprint) -> Option<(sync::Arc<str>, bool)> {
        let entry = self.by_path.get(path)?;
        if &entry.fingerprint != expected {
            return None;
        }
        let ticket = self.alloc_ticket();
        entry.ticket.fetch_max(ticket, Ordering::Relaxed);
        Some((sync::Arc::clone(&entry.text), entry.was_pruned))
    }

    fn record(&mut self, path: PathBuf, fingerprint: FileFingerprint, text: sync::Arc<str>, was_pruned: bool) {
        self.evict_path(&path);
        let weight = text.len().max(1);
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
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
            }
        }
        let ticket = self.alloc_ticket();
        self.recency.insert(ticket, path.clone());
        self.used_bytes = self.used_bytes.saturating_add(weight);
        self.by_path.insert(
            path,
            TargetedVaultEntry { fingerprint, text, was_pruned, weight, ticket: AtomicU64::new(ticket), indexed_ticket: ticket },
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

/// Clears the isolated 16 MiB [`TargetedPruneVault`].
pub fn clear_targeted_prune_cache() {
    write_vault().clear();
}

/// Header-less body-pruning [`FileLoader`] backed by the isolated 16 MiB [`TargetedPruneVault`].
#[derive(Debug, Clone)]
pub struct TargetedPruneFileLoader {
    bypassed: HashSet<PathBuf>,
    pruned_paths: Option<PrunedPathsSink>,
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
        Self { bypassed, pruned_paths: None }
    }

    pub fn with_pruned_paths(mut self, pruned_paths: PrunedPathsSink) -> Self {
        self.pruned_paths = Some(pruned_paths);
        self
    }

    fn is_bypassed(&self, raw: &Path, canonical: &Path) -> bool {
        raw.extension().and_then(OsStr::to_str) != Some("rs")
            || self.bypassed.contains(raw)
            || self.bypassed.contains(canonical)
    }

    fn note_pruned(&self, canonical: &Path) {
        if let Some(sink) = &self.pruned_paths {
            sink.lock().unwrap_or_else(|e| e.into_inner()).insert(canonical.to_path_buf());
        }
    }

    fn load_source(&self, path: &Path) -> io::Result<String> {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if self.is_bypassed(path, &canonical) {
            let contents = RealFileLoader.read_file(path)?;
            write_vault().evict_path(&canonical);
            return Ok(contents);
        }
        let pre_fp = FileFingerprint::capture(&canonical);
        if let Some(fp) = pre_fp
            && let Some((arc, was_pruned)) = read_vault().get(&canonical, &fp)
        {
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
        let (out, was_pruned) = match prune_untouched_safely(&contents) {
            Some(pruned) => (pruned, true),
            None => (contents, false),
        };
        if was_pruned {
            self.note_pruned(&canonical);
        }
        let post_fp = FileFingerprint::capture(&canonical);
        if let (Some(before), Some(after)) = (pre_fp, post_fp) && before == after {
            write_vault().record(canonical, after, sync::Arc::from(out.as_str()), was_pruned);
            record_vault_publish(out.len() as u64, t0);
        } else {
            write_vault().evict_path(&canonical);
        }
        Ok(out)
    }
}

/// Builds a header-less targeted-check [`FileLoader`] backed by the isolated 16 MiB vault.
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
    }
}
