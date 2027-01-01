//! Zero-write `after_expansion` targeted `check` fast path for `whizzlerd-v2`.
//!
//! Skips codegen and all `.rmeta`/`.o`/incremental disk writes, reuses `whizzlerd-v2`'s
//! in-RAM `CachingMetadataLoader` (`RmetaCache` mmap LRU) and isolated 16 MiB
//! `TargetedPruneVault`, and forces soundness queries (`check_well_formed`, `typeck`,
//! `check_unsafety`, `mir_borrowck`, `check_transmutes`, `check_match`, `check_liveness`,
//! const-context `mir_drops_elaborated_and_const_checked`, local const-eval, and dirty-module
//! `check_mod_attrs` / `check_mod_unstable_api_usage` / `lint_mod`) solely for local items
//! and modules overlapping `changed_files`.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rustc_driver::{Callbacks, Compilation};
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::{
    self as hir,
    def::DefKind,
    def_id::{LOCAL_CRATE, LocalDefId},
};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputTypes;
use rustc_span::{BytePos, FileName, Span};
use wz_runtime::driver_contract::pruned_incremental_dir;

use crate::driver::WzCodegenBackend;
use crate::pruning_loader::{PrunedPathsSink, make_pruning_file_loader};
use crate::targeted_prune::{
    CrossFileLintScan, crate_root_has_pruning_sensitive_deny, file_has_cross_file_pruning_lint_attr,
    make_targeted_check_file_loader_with_sink, scan_cross_file_pruning_lint_attr,
};

/// Validated inputs and normalized `rustc` args for a targeted check session.
#[derive(Debug, Clone)]
pub struct PreparedTargetedCheck {
    pub rustc_args: Vec<String>,
    pub canonical_changed: Vec<PathBuf>,
    pub prune_off: bool,
}

/// Structured result of a targeted check invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetedCheckOutcome {
    pub ok: bool,
    pub exit_code: i32,
    pub delta_hit: bool,
    pub fallback_reason: Option<String>,
}

impl TargetedCheckOutcome {
    pub fn fallback(reason: impl Into<String>) -> Self {
        let raw = reason.into();
        let msg = if raw.starts_with("targeted_check:") { raw } else { format!("targeted_check: {raw}") };
        Self { ok: true, exit_code: 0, delta_hit: false, fallback_reason: Some(msg) }
    }

    /// Encodes the terminal `b'R'` JSON object matching the driver wire contract.
    pub fn to_response_json(&self, compile_ms: u64) -> serde_json::Value {
        let mut resp = serde_json::Map::new();
        resp.insert("ok".to_string(), serde_json::Value::Bool(self.ok));
        resp.insert("exit_code".to_string(), serde_json::Value::from(self.exit_code));
        resp.insert("compile_ms".to_string(), serde_json::Value::from(compile_ms));
        resp.insert("delta_hit".to_string(), serde_json::Value::Bool(self.delta_hit));
        if let Some(ref reason) = self.fallback_reason {
            resp.insert("fallback_reason".to_string(), serde_json::Value::String(reason.clone()));
            resp.insert(
                "delta_fallback".to_string(),
                serde_json::json!({ "kind": "TargetedCheckFallback", "detail": reason }),
            );
        }
        serde_json::Value::Object(resp)
    }
}

fn is_nightly_rustc() -> bool {
    #[cfg(wz_rustc_1_101_plus)]
    {
        rustc_interface::util::rustc_version_str()
            .is_some_and(|v| v.contains("nightly") || v.contains("dev"))
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        false
    }
}

fn req_env_enables_bootstrap(env: &HashMap<String, String>) -> bool {
    env.get("RUSTC_BOOTSTRAP")
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "-1")
}

#[derive(Clone, Copy)]
enum PruningMode {
    TargetedCheck,
    Delta,
}

fn is_pruning_sensitive_deny_lint(raw: &str, mode: PruningMode) -> bool {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    if let Some((tool, _)) = norm.split_once("::")
        && matches!(tool, "clippy" | "rustdoc")
    {
        return false;
    }
    let bare = norm.rsplit("::").next().unwrap_or(norm.as_str());
    // Body-only deltas verify item visibility and reject new public items.
    // Removing a call cannot change whether a public item is exported.
    if bare == "unreachable_pub" {
        return matches!(mode, PruningMode::TargetedCheck);
    }
    matches!(
        bare,
        "warnings"
            | "unused"
            | "dead_code"
            | "unused_imports"
            | "unused_variables"
            | "unused_mut"
            | "unused_assignments"
            | "unreachable_code"
            | "unreachable_patterns"
            | "unused_unsafe"
            | "unused_macros"
            | "unused_crate_dependencies"
            | "unused_extern_crates"
            | "unused_qualifications"
            | "unfulfilled_lint_expectations"
    )
}

/// Returns the first crate-wide `-D`/`-F`/`--deny`/`--forbid` pruning-sensitive lint in `args`.
pub fn args_deny_pruning_sensitive_lint(args: &[String]) -> Option<String> {
    first_pruning_sensitive_deny(args, PruningMode::TargetedCheck)
}

/// Returns the first denied or forbidden lint that makes body-only delta pruning unsafe.
pub fn args_deny_pruning_sensitive_lint_for_delta(args: &[String]) -> Option<String> {
    first_pruning_sensitive_deny(args, PruningMode::Delta)
}

fn first_pruning_sensitive_deny(args: &[String], mode: PruningMode) -> Option<String> {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        let deny_lint = if matches!(arg, "-D" | "-F" | "--deny" | "--forbid") {
            let v = args.get(i + 1).map(String::as_str);
            i += 2;
            v
        } else {
            i += 1;
            arg.strip_prefix("-D")
                .or_else(|| arg.strip_prefix("-F"))
                .or_else(|| arg.strip_prefix("--deny="))
                .or_else(|| arg.strip_prefix("--forbid="))
                .filter(|s| !s.is_empty())
        };
        if let Some(lint) = deny_lint && is_pruning_sensitive_deny_lint(lint, mode) {
            return Some(lint.to_string());
        }
    }
    None
}

fn resolve_session_path(cwd: Option<&Path>, raw: &Path) -> PathBuf {
    let joined = if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(raw)
    } else {
        raw.to_path_buf()
    };
    fs::canonicalize(&joined).unwrap_or(joined)
}

/// Validates `changed_files` and `raw_args`, stripping `-C incremental=...` and
/// `-Zcodegen-backend=...` without ever injecting `-Z` flags or `RUSTC_BOOTSTRAP`.
pub fn prepare_targeted_check(
    raw_args: &[String],
    cwd: Option<&Path>,
    env: &HashMap<String, String>,
    changed_files: &[PathBuf],
) -> Result<PreparedTargetedCheck, String> {
    if changed_files.is_empty() {
        return Err("targeted_check: empty changed_files".to_string());
    }
    let mut canonical_changed = Vec::with_capacity(changed_files.len());
    let mut seen_changed = HashSet::with_capacity(changed_files.len());
    for path in changed_files {
        if path.extension().and_then(OsStr::to_str) != Some("rs") {
            return Err(format!("targeted_check: non-.rs changed file `{}`", path.display()));
        }
        let resolved = resolve_session_path(cwd, path);
        let meta = fs::metadata(&resolved)
            .map_err(|e| format!("targeted_check: changed file `{}` unreadable: {e}", path.display()))?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("targeted_check: changed file `{}` is empty or not a file", path.display()));
        }
        if seen_changed.insert(resolved.clone()) {
            canonical_changed.push(resolved);
        }
    }

    let allow_unstable = is_nightly_rustc() || req_env_enables_bootstrap(env);
    let stripped_incr = pruned_incremental_dir(raw_args);
    let mut rustc_args = Vec::with_capacity(stripped_incr.len() + 3);
    let mut has_sysroot = false;
    let mut after_dd = false;
    let mut i = 0usize;
    while i < stripped_incr.len() {
        let arg = stripped_incr[i].as_str();
        if after_dd {
            rustc_args.push(stripped_incr[i].clone());
            i += 1;
            continue;
        }
        if arg == "--" {
            after_dd = true;
            rustc_args.push(stripped_incr[i].clone());
            i += 1;
            continue;
        }
        if arg.starts_with('@') {
            return Err("targeted_check: response file (@argfile) unsupported".to_string());
        }
        if matches!(arg, "--print" | "--version" | "-V" | "-vV") || arg.starts_with("--print=") {
            return Err(format!("targeted_check: unsupported query flag `{arg}`"));
        }
        if arg == "--sysroot" {
            has_sysroot = true;
            rustc_args.push(stripped_incr[i].clone());
            if let Some(next) = stripped_incr.get(i + 1) {
                rustc_args.push(next.clone());
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if arg.starts_with("--sysroot=") {
            has_sysroot = true;
        }
        if arg == "-Z" {
            if let Some(next) = stripped_incr.get(i + 1)
                && next.starts_with("codegen-backend=")
            {
                i += 2;
                continue;
            }
            if !allow_unstable {
                return Err("targeted_check: unstable -Z flag on stable toolchain".to_string());
            }
        } else if let Some(rest) = arg.strip_prefix("-Z") {
            if rest.starts_with("codegen-backend=") {
                i += 1;
                continue;
            }
            if !allow_unstable {
                return Err(format!("targeted_check: unstable flag `{arg}` on stable toolchain"));
            }
        }
        let deny_lint = if matches!(arg, "-D" | "-F" | "--deny" | "--forbid") {
            stripped_incr.get(i + 1).map(String::as_str)
        } else {
            arg.strip_prefix("-D")
                .or_else(|| arg.strip_prefix("-F"))
                .or_else(|| arg.strip_prefix("--deny="))
                .or_else(|| arg.strip_prefix("--forbid="))
                .filter(|s| !s.is_empty())
        };
        if let Some(lint) = deny_lint
            && is_pruning_sensitive_deny_lint(lint, PruningMode::TargetedCheck)
        {
            return Err(format!("targeted_check: crate-wide denied/forbidden lint `{lint}` affected by pruning"));
        }
        rustc_args.push(stripped_incr[i].clone());
        i += 1;
    }

    if rustc_args.is_empty() || !rustc_args[0].contains("rustc") {
        rustc_args.insert(0, "rustc".to_string());
    }
    if !has_sysroot
        && !Path::new(&rustc_args[0]).is_file()
        && let Some(sysroot) = option_env!("WZ_MIR_BUILD_SYSROOT").filter(|s| !s.is_empty())
        && Path::new(sysroot).is_dir()
    {
        if let Some(dd) = rustc_args.iter().position(|a| a == "--") {
            rustc_args.insert(dd, sysroot.to_string());
            rustc_args.insert(dd, "--sysroot".to_string());
        } else {
            rustc_args.push("--sysroot".to_string());
            rustc_args.push(sysroot.to_string());
        }
    }

    let prune_off = wz_runtime::conductor::env_registry::flag_is_on(
        std::env::var_os("WHIZZLER_HOTEDIT_PRUNE_OFF").as_deref(),
    );
    Ok(PreparedTargetedCheck { rustc_args, canonical_changed, prune_off })
}

fn module_body_span(tcx: TyCtxt<'_>, mod_def_id: LocalDefId) -> Span {
    if mod_def_id.is_top_level_module() {
        return tcx.def_span(mod_def_id);
    }
    match tcx.hir_node_by_def_id(mod_def_id) {
        hir::Node::Item(item) => match item.kind {
            hir::ItemKind::Mod(_, module) => module.spans.inner_span,
            _ => tcx.def_span(mod_def_id),
        },
        _ => tcx.def_span(mod_def_id),
    }
}

fn contains_path_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    haystack.match_indices(needle).any(|(idx, _)| {
        let prev_ok = idx == 0
            || matches!(
                bytes[idx - 1],
                b' ' | b'\t' | b'\r' | b'\n' | b'"' | b'\'' | b'`' | b'('
            );
        let end = idx + needle.len();
        let next_ok = end == bytes.len()
            || matches!(
                bytes[end],
                b':' | b' ' | b'\t' | b'\r' | b'\n' | b',' | b')' | b'`' | b'\'' | b'"'
            );
        prev_ok && next_ok
    })
}

fn matches_path_variants(haystack: &str, candidate: &str) -> bool {
    if contains_path_token(haystack, candidate) {
        return true;
    }
    if candidate.contains('\\') {
        let fwd = candidate.replace('\\', "/");
        if contains_path_token(haystack, &fwd) {
            return true;
        }
        let json_esc = candidate.replace('\\', "\\\\");
        if contains_path_token(haystack, &json_esc) {
            return true;
        }
    }
    false
}

fn strip_cwd_prefix_str<'a>(full: &'a str, base: &str) -> Option<&'a str> {
    if let Ok(rel) = Path::new(full).strip_prefix(base)
        && let Some(s) = rel.to_str()
        && !s.is_empty()
    {
        return Some(s);
    }
    let trimmed = base.trim_end_matches(['/', '\\']);
    let rest = full.strip_prefix(trimmed)?;
    let rel = rest.strip_prefix('/').or_else(|| rest.strip_prefix('\\'))?;
    (!rel.is_empty()).then_some(rel)
}

fn stderr_mentions_any_changed_file(
    stderr: &[u8],
    changed_files: &[PathBuf],
    cwd: Option<&Path>,
) -> bool {
    let text = String::from_utf8_lossy(stderr);
    let canon_cwd = cwd.map(|d| fs::canonicalize(d).unwrap_or_else(|_| d.to_path_buf()));
    changed_files.iter().any(|p| {
        if let Some(full) = p.to_str() {
            if matches_path_variants(&text, full) {
                return true;
            }
            if let Some(stripped) = full.strip_prefix(r"\\?\")
                && matches_path_variants(&text, stripped)
            {
                return true;
            }
            if let Some(base) = canon_cwd.as_deref().and_then(Path::to_str)
                && let Some(rel_s) = strip_cwd_prefix_str(full, base)
            {
                return matches_path_variants(&text, rel_s);
            }
        }
        if let Some(base) = canon_cwd.as_deref()
            && let Ok(rel) = p.strip_prefix(base)
        {
            return rel
                .to_str()
                .filter(|s| !s.is_empty())
                .is_some_and(|rel_s| matches_path_variants(&text, rel_s));
        }
        let comps: Vec<&str> = p.iter().filter_map(OsStr::to_str).collect();
        if comps.len() >= 2 {
            let tail = format!("{}/{}", comps[comps.len() - 2], comps[comps.len() - 1]);
            let tail_bs = format!("{}\\{}", comps[comps.len() - 2], comps[comps.len() - 1]);
            matches_path_variants(&text, &tail) || matches_path_variants(&text, &tail_bs)
        } else {
            p.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|name| matches_path_variants(&text, name))
        }
    })
}

fn stderr_looks_like_ice(stderr: &[u8]) -> bool {
    let text = String::from_utf8_lossy(stderr);
    text.contains("internal compiler error")
        || text.contains("panicked at")
        || text.contains("query stack during panic")
}

/// `rustc_driver::Callbacks` stopping in `after_expansion` after forcing all required
/// soundness and dirty-module lint queries for `changed_files`.
pub struct TargetedCheckCallbacks {
    changed_files: Vec<PathBuf>,
    cwd: Option<PathBuf>,
    prune_off: bool,
    pruned_paths: PrunedPathsSink,
    after_expansion_entered: bool,
    checking_dirty: bool,
    after_expansion_completed: bool,
    early_errors: bool,
    had_errors: bool,
    driver_ice: bool,
    fallback_reason: Option<String>,
}

impl TargetedCheckCallbacks {
    pub fn new(prepared: &PreparedTargetedCheck, cwd: Option<PathBuf>) -> Self {
        let cwd = cwd
            .or_else(|| std::env::current_dir().ok())
            .map(|d| fs::canonicalize(&d).unwrap_or(d));
        Self {
            changed_files: prepared.canonical_changed.clone(),
            cwd,
            prune_off: prepared.prune_off,
            pruned_paths: Arc::new(Mutex::new(HashSet::new())),
            after_expansion_entered: false,
            checking_dirty: false,
            after_expansion_completed: false,
            early_errors: false,
            had_errors: false,
            driver_ice: false,
            fallback_reason: None,
        }
    }

    /// Canonical paths whose untouched bodies were pruned during this check.
    pub fn pruned_paths_snapshot(&self) -> HashSet<PathBuf> {
        self.pruned_paths.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Reconciles callback state with `rustc_driver` exit status and captured stderr.
    pub fn finalize(self, driver_exit_ok: bool, stderr_bytes: &[u8]) -> TargetedCheckOutcome {
        if let Some(reason) = self.fallback_reason {
            return TargetedCheckOutcome::fallback(reason);
        }
        if self.driver_ice || stderr_looks_like_ice(stderr_bytes) {
            return TargetedCheckOutcome::fallback("compiler ICE/panic during targeted check");
        }
        if !self.after_expansion_entered {
            if driver_exit_ok {
                return TargetedCheckOutcome::fallback("compiler exited before after_expansion");
            }
            if !stderr_bytes.is_empty()
                && stderr_mentions_any_changed_file(
                    stderr_bytes,
                    &self.changed_files,
                    self.cwd.as_deref(),
                )
            {
                return TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None };
            }
            return TargetedCheckOutcome::fallback("compiler aborted before after_expansion");
        }
        if self.early_errors {
            if !stderr_bytes.is_empty()
                && !stderr_mentions_any_changed_file(
                    stderr_bytes,
                    &self.changed_files,
                    self.cwd.as_deref(),
                )
            {
                return TargetedCheckOutcome::fallback("pre-after_expansion error outside changed_files");
            }
            return TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None };
        }
        if self.had_errors {
            return TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None };
        }
        if !driver_exit_ok {
            if self.checking_dirty && !self.after_expansion_completed {
                return TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None };
            }
            if !stderr_bytes.is_empty()
                && stderr_mentions_any_changed_file(
                    stderr_bytes,
                    &self.changed_files,
                    self.cwd.as_deref(),
                )
            {
                return TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None };
            }
            return TargetedCheckOutcome::fallback("ambiguous non-zero exit after clean queries");
        }
        TargetedCheckOutcome { ok: true, exit_code: 0, delta_hit: true, fallback_reason: None }
    }

    fn run_after_expansion<'tcx>(&mut self, tcx: TyCtxt<'tcx>) {
        let pruned_set = self.pruned_paths_snapshot();
        match verify_dirty_files_after_expansion(
            tcx,
            self.cwd.as_deref(),
            &self.changed_files,
            &pruned_set,
            &mut self.checking_dirty,
            &mut self.early_errors,
        ) {
            Ok(had_errors) => {
                self.had_errors = had_errors;
                self.after_expansion_completed = true;
            }
            Err(reason) => {
                self.fallback_reason = Some(reason);
            }
        }
    }
}

/// Runs targeted semantic + lint verification exclusively on local definitions, bodies,
/// and modules overlapping `changed_files` inside `after_expansion` (skipping untouched
/// crate analysis). Returns `Ok(had_errors)` on a sound check or `Err(reason)` to fail closed.
pub fn verify_dirty_files_after_expansion<'tcx>(
    tcx: TyCtxt<'tcx>,
    cwd: Option<&Path>,
    changed_files: &[PathBuf],
    pruned_set: &HashSet<PathBuf>,
    checking_dirty: &mut bool,
    early_errors: &mut bool,
) -> Result<bool, String> {
    verify_dirty_files_after_expansion_with_mode(
        tcx, cwd, changed_files, pruned_set, checking_dirty, early_errors, false,
    ).map(|(had_errors, _)| had_errors)
}

/// Returns (had_errors, needs_unchanged_local_refs). Only fast delta has a baseline.
pub(crate) fn verify_dirty_files_after_expansion_with_mode<'tcx>(
    tcx: TyCtxt<'tcx>,
    cwd: Option<&Path>,
    changed_files: &[PathBuf],
    pruned_set: &HashSet<PathBuf>,
    checking_dirty: &mut bool,
    early_errors: &mut bool,
    allow_private_field_expect: bool,
) -> Result<(bool, bool), String> {
    let changed_set: HashSet<PathBuf> = changed_files
        .iter()
        .map(|p| resolve_session_path(cwd, p))
        .collect();
    let sm = tcx.sess.source_map();

    let interest_names: HashSet<&OsStr> = changed_set
        .iter()
        .chain(pruned_set.iter())
        .filter_map(|p| p.file_name())
        .collect();

    let mut sf_is_dirty: FxHashMap<BytePos, bool> = FxHashMap::default();
    let mut sf_is_pruned: FxHashMap<BytePos, bool> = FxHashMap::default();
    let mut mapped_changed: HashSet<PathBuf> = HashSet::with_capacity(changed_set.len());
    for sf in sm.files().iter() {
        if sf.cnum != LOCAL_CRATE {
            continue;
        }
        let FileName::Real(real) = &sf.name else { continue };
        let Some(local_path) = real.local_path() else { continue };
        if !local_path.file_name().is_some_and(|n| interest_names.contains(n)) {
            continue;
        }
        let canon = resolve_session_path(cwd, local_path);
        if changed_set.contains(&canon) {
            sf_is_dirty.insert(sf.start_pos, true);
            mapped_changed.insert(canon);
        } else if pruned_set.contains(&canon) {
            sf_is_pruned.insert(sf.start_pos, true);
        }
    }

    for req_path in &changed_set {
        if !mapped_changed.contains(req_path) {
            return Err(format!(
                "targeted_check: changed file `{}` is not mapped in crate source_map",
                req_path.display()
            ));
        }
    }

    let span_in_map = |span: Span, map: &FxHashMap<BytePos, bool>| -> bool {
        if span.is_dummy() {
            return false;
        }
        if map.get(&sm.lookup_source_file(span.lo()).start_pos).copied().unwrap_or(false) {
            return true;
        }
        let cs = span.source_callsite();
        cs != span
            && !cs.is_dummy()
            && map.get(&sm.lookup_source_file(cs.lo()).start_pos).copied().unwrap_or(false)
    };

    let mut dirty_bodies: Vec<LocalDefId> = Vec::new();
    let mut dirty_typeck_roots: Vec<LocalDefId> = Vec::new();
    let mut seen_roots: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut dirty_mods = Vec::new();
    let mut seen_mods = FxHashSet::default();
    let mut dirty_or_ancestor_sf: FxHashSet<BytePos> = sf_is_dirty.keys().copied().collect();

    let mut mark_ancestors = |mut cur: LocalDefId| {
        while let Some(parent) = tcx.opt_local_parent(cur) {
            let sp = module_body_span(tcx, parent);
            if !sp.is_dummy() {
                dirty_or_ancestor_sf.insert(sm.lookup_source_file(sp.lo()).start_pos);
            }
            let def_sp = tcx.def_span(parent);
            if !def_sp.is_dummy() {
                dirty_or_ancestor_sf.insert(sm.lookup_source_file(def_sp.lo()).start_pos);
            }
            cur = parent;
        }
    };

    // The crate-wide body index walks all owners serially on its first use.
    // Warm the same queries on the frontend pool for fast deltas. Keep
    // standalone checks, tests, and ordinary full builds on their usual path.
    #[cfg(wz_rustc_1_101_plus)]
    let parallel_delta = allow_private_field_expect
        && rustc_data_structures::sync::is_dyn_thread_safe()
        && !tcx.sess.opts.actually_rustdoc
        && !tcx.sess.opts.test
        && tcx.dcx().has_errors().is_none();
    #[cfg(wz_rustc_1_101_plus)]
    if parallel_delta {
        prefetch_owners(tcx);
    }
    for def_id in tcx.hir_body_owners() {
        if !span_in_map(tcx.def_span(def_id), &sf_is_dirty) {
            continue;
        }
        dirty_bodies.push(def_id);
        let Some(root_id) = tcx.typeck_root_def_id(def_id.to_def_id()).as_local() else {
            return Err("targeted_check: dirty body has non-local typeck root".to_string());
        };
        if span_in_map(tcx.def_span(root_id), &sf_is_pruned) {
            return Err("targeted_check: dirty body shares typeck root with pruned file".to_string());
        }
        if seen_roots.insert(root_id) {
            dirty_typeck_roots.push(root_id);
        }
        let mod_id = tcx.parent_module_from_def_id(def_id);
        if seen_mods.insert(mod_id) {
            dirty_mods.push(mod_id);
            mark_ancestors(mod_id.to_local_def_id());
        }
    }

    // Check pruning-sensitive lint attributes across ALL loaded LOCAL_CRATE files
    // BEFORE inspecting `tcx.dcx().has_errors()`, so cross-file dead_code/unused/expect
    // rules fail closed with zero false greens (while ignoring tool lints like `clippy::*`
    // and private top-level items in untouched non-ancestor files).
    let mut needs_unchanged_local_refs = false;
    for sf in sm.files().iter() {
        if sf.cnum != LOCAL_CRATE {
            continue;
        }
        let Some(src) = sf.src.as_deref() else { continue };
        let is_dirty_or_ancestor = dirty_or_ancestor_sf.contains(&sf.start_pos);
        let blocked = if allow_private_field_expect {
            let scan = if !is_dirty_or_ancestor
                && let Some(cached) = crate::targeted_prune::cached_non_ancestor_lint_scan(src)
            {
                cached
            } else {
                scan_cross_file_pruning_lint_attr(src, is_dirty_or_ancestor)
            };
            match scan {
                CrossFileLintScan::Clean => None,
                CrossFileLintScan::UntouchedPrivateFieldExpectDeadCode => {
                    needs_unchanged_local_refs = true;
                    None
                }
                CrossFileLintScan::Blocked(lint) => Some(lint),
            }
        } else {
            file_has_cross_file_pruning_lint_attr(src, is_dirty_or_ancestor)
        };
        if let Some(lint) = blocked {
            return Err(format!(
                "targeted_check: crate file has pruning-sensitive lint attr ({lint})"
            ));
        }
    }

    if tcx.dcx().has_errors().is_some() {
        *early_errors = true;
        return Ok((true, needs_unchanged_local_refs));
    }
    if tcx.dcx().has_errors_or_delayed_bugs().is_some() {
        return Err("targeted_check: ambiguous compiler diagnostic state (delayed bug)".to_string());
    }

    if dirty_bodies.is_empty() {
        return Err("targeted_check: no local body owners in changed_files".to_string());
    }

    let mut crate_root_deny: Option<&'static str> = None;
    tcx.hir_for_each_module(|mod_id| {
        let mod_def_id = mod_id.to_local_def_id();
        let body_span = module_body_span(tcx, mod_def_id);
        if mod_def_id.is_top_level_module() && !body_span.is_dummy() {
            let root_sf = sm.lookup_source_file(body_span.lo());
            if let Some(src) = root_sf.src.as_deref() {
                crate_root_deny = crate_root_has_pruning_sensitive_deny(src);
            }
        }
        if span_in_map(body_span, &sf_is_dirty) && seen_mods.insert(mod_id) {
            dirty_mods.push(mod_id);
        }
    });
    if let Some(lint) = crate_root_deny {
        return Err(format!(
            "targeted_check: crate-root deny/forbid({lint}) affected by pruning"
        ));
    }
    for &mod_id in &dirty_mods {
        let body_span = module_body_span(tcx, mod_id.to_local_def_id());
        if span_in_map(body_span, &sf_is_pruned) {
            return Err("targeted_check: dirty module overlaps pruned untouched file".to_string());
        }
    }

    // 1. Item well-formedness on ALL local definitions inside dirty files.
    *checking_dirty = true;
    let mut seen_wf: FxHashSet<LocalDefId> = FxHashSet::default();
    for def_id in tcx.hir_crate_items(()).definitions() {
        if !span_in_map(tcx.def_span(def_id), &sf_is_dirty) || !seen_wf.insert(def_id) {
            continue;
        }
        if matches!(
            tcx.hir_node_by_def_id(def_id),
            hir::Node::Item(_)
                | hir::Node::ImplItem(_)
                | hir::Node::TraitItem(_)
                | hir::Node::ForeignItem(_)
        ) {
            tcx.ensure_ok().check_well_formed(def_id);
        }
    }
    // 2. Typeck + THIR unsafety checking (`check_unsafety`) on dirty typeck roots.
    for &root_id in &dirty_typeck_roots {
        let skip_type_system_anon = tcx.def_kind(root_id) == DefKind::AnonConst
            && tcx.anon_const_kind(root_id)
                != rustc_middle::ty::AnonConstKind::NonTypeSystemInline;
        if !skip_type_system_anon {
            tcx.ensure_ok().typeck(root_id);
        }
        tcx.ensure_ok().check_unsafety(root_id);
    }
    // 3. Borrowck + transmutes on non-trivial typeck roots, plus match/liveness/const-MIR
    //    and coroutine `layout_of` cycle checks on dirty bodies.
    for &root_id in &dirty_typeck_roots {
        if !tcx.is_trivial_const(root_id) {
            tcx.ensure_ok().mir_borrowck(root_id);
            tcx.ensure_ok().check_transmutes(root_id);
        }
    }
    for &def_id in &dirty_bodies {
        if !tcx.is_trivial_const(def_id) {
            tcx.ensure_ok().check_match(def_id);
            tcx.ensure_ok().check_liveness(def_id);
            if tcx.hir_body_const_context(def_id).is_some() {
                tcx.ensure_ok().mir_drops_elaborated_and_const_checked(def_id);
            }
            if tcx.is_coroutine(def_id.to_def_id())
                && !tcx.is_async_drop_in_place_coroutine(def_id.to_def_id())
            {
                tcx.ensure_ok().layout_of(
                    rustc_middle::ty::TypingEnv::codegen(tcx, def_id.to_def_id())
                        .as_query_input(
                            tcx.type_of(def_id).instantiate_identity().skip_norm_wip(),
                        ),
                );
            }
        }
    }
    // 4. Local const-eval on changed-file consts, statics, and inline `const { ... }` blocks.
    if tcx.dcx().has_errors().is_none() {
        for &def_id in &dirty_bodies {
            match tcx.def_kind(def_id) {
                DefKind::Static { .. } => {
                    let _ = tcx.eval_static_initializer(def_id.to_def_id());
                }
                DefKind::Const | DefKind::AssocConst | DefKind::AnonConst => {
                    if !tcx.generics_of(def_id).requires_monomorphization(tcx) {
                        let _ = tcx.const_eval_poly(def_id.to_def_id());
                    }
                }
                DefKind::Fn
                | DefKind::AssocFn
                | DefKind::Closure
                | DefKind::SyntheticCoroutineBody
                    if !tcx.is_trivial_const(def_id) =>
                {
                    let body = tcx.mir_drops_elaborated_and_const_checked(def_id).borrow();
                    if !tcx.generics_of(def_id).requires_monomorphization(tcx) {
                        let typing_env = rustc_middle::ty::TypingEnv::post_analysis(tcx, def_id);
                        for req in body.required_consts() {
                            let _ = req.const_.eval(tcx, typing_env, req.span);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // 5. Dirty-module attribute, unstable-API, privacy (`E0451`), and late lint queries.
    for &mod_id in &dirty_mods {
        tcx.ensure_ok().check_mod_attrs(mod_id);
        tcx.ensure_ok().check_mod_unstable_api_usage(mod_id);
        tcx.ensure_ok().check_mod_privacy(mod_id);
    }
    if tcx.dcx().has_errors().is_none() {
        #[cfg(wz_rustc_1_101_plus)]
        if parallel_delta && !dirty_mods.is_empty() {
            prefetch_return_types(tcx);
        }
        for &mod_id in &dirty_mods {
            tcx.ensure_ok().lint_mod(mod_id);
        }
    }
    if tcx.dcx().has_errors().is_some() {
        Ok((true, needs_unchanged_local_refs))
    } else if tcx.dcx().has_errors_or_delayed_bugs().is_some() {
        Err("targeted_check: ambiguous compiler diagnostic state (delayed bug)".to_string())
    } else {
        Ok((false, needs_unchanged_local_refs))
    }
}

/// Let rustc resolve the root first. Only entries with their own AST may be
/// independently lowered. Other definitions are children of these owners.
#[cfg(wz_rustc_1_101_plus)]
fn prefetch_owners(tcx: TyCtxt<'_>) {
    let _ = tcx.hir_root_module();
    let ids: Vec<_> = tcx.index_ast(()).iter_enumerated()
        .filter_map(|(id, node)| node.is_some().then_some(id))
        .collect();
    rustc_data_structures::sync::par_for_each_in(&ids[..], |&id| {
        let _ = tcx.hir_owner(id);
    });
}

/// The first late lint asks for effective_visibilities, which visits the
/// hidden types of return-position impl Traits serially. Each query can force
/// borrow checking. Fill that same query cache on rustc's existing pool.
#[cfg(wz_rustc_1_101_plus)]
fn prefetch_return_types(tcx: TyCtxt<'_>) {
    let ids: Vec<_> = tcx.hir_crate_items(()).opaques().filter(|&id| {
        // Only infer returns with a definition. In particular, a required
        // trait method has no hidden type in this crate.
        matches!(tcx.hir_node_by_def_id(id).expect_opaque_ty().origin,
            hir::OpaqueTyOrigin::FnReturn { in_trait_or_impl: None | Some(hir::RpitContext::TraitImpl), .. }
            | hir::OpaqueTyOrigin::AsyncFn { in_trait_or_impl: None | Some(hir::RpitContext::TraitImpl), .. }
        )
    }).collect();
    if ids.len() > 1 {
        rustc_data_structures::sync::par_for_each_in(&ids[..], |&id| {
            let _ = tcx.type_of(id);
        });
    }
}

impl Callbacks for TargetedCheckCallbacks {
    fn config(&mut self, config: &mut interface::Config) {
        // Attach `WzCodegenBackend` when `libwhizzler_core` is available so daemon mode
        // reuses `CachingMetadataLoader::global()` (`RmetaCache` mmap LRU).
        if crate::core_ffi::core_lib().is_ok() {
            config.make_codegen_backend =
                Some(Box::new(|_sess| Box::new(WzCodegenBackend::new())));
        }
        // Zero disk writes: suppress `.rmeta`/`.o`/dep-info outputs and incremental writes.
        config.opts.output_types = OutputTypes::new(&[]);
        config.opts.incremental = None;
        config.file_loader = Some(if self.prune_off {
            make_pruning_file_loader(&self.changed_files)
        } else {
            make_targeted_check_file_loader_with_sink(
                &self.changed_files,
                Arc::clone(&self.pruned_paths),
            )
        });
    }

    fn after_expansion<'tcx>(
        &mut self,
        _compiler: &interface::Compiler,
        tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        self.after_expansion_entered = true;
        self.run_after_expansion(tcx);
        Compilation::Stop
    }
}

/// Temporarily clears an ambient `RUSTC_BOOTSTRAP` on stable toolchains when the request's
/// own environment did not enable it, preventing unstable features from leaking into stable
/// targeted checks (and restoring the prior value on drop).
struct StableBootstrapGuard(Option<std::ffi::OsString>);

impl StableBootstrapGuard {
    fn enter(env: &HashMap<String, String>) -> Self {
        if is_nightly_rustc() || req_env_enables_bootstrap(env) {
            return Self(None);
        }
        let prev = std::env::var_os("RUSTC_BOOTSTRAP");
        if prev.is_some() {
            // SAFETY: callers (`whizzlerd-v2` under `compile_lock`, or serialized tests)
            // execute in-process `rustc_driver` invocations one at a time.
            unsafe {
                std::env::remove_var("RUSTC_BOOTSTRAP");
            }
        }
        Self(prev)
    }
}

impl Drop for StableBootstrapGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0.take() {
            // SAFETY: matches `StableBootstrapGuard::enter`.
            unsafe {
                std::env::set_var("RUSTC_BOOTSTRAP", prev);
            }
        }
    }
}

/// Runs a prepared targeted-check session in-process via `rustc_driver`, returning
/// `(callbacks, driver_exit_ok)` so callers can collect captured stdio and finalize.
pub fn run_targeted_check_session(
    prepared: &PreparedTargetedCheck,
    cwd: Option<PathBuf>,
) -> (TargetedCheckCallbacks, bool) {
    let mut callbacks = TargetedCheckCallbacks::new(prepared, cwd);
    let exit_status = rustc_driver::catch_with_exit_code(|| {
        crate::rustc_compat::run_rustc_driver_with_callbacks(&prepared.rustc_args, &mut callbacks);
    });
    if exit_status == std::process::ExitCode::from(101) {
        callbacks.driver_ice = true;
    }
    (callbacks, exit_status == std::process::ExitCode::SUCCESS)
}

/// Validates inputs, enforces stable `RUSTC_BOOTSTRAP` isolation, invokes the caller's
/// stdio-capturing session closure, and reconciles the final [`TargetedCheckOutcome`].
/// Any fail-closed fallback clears captured stdout/stderr so probe output never leaks.
pub fn run_targeted_check<F>(
    raw_args: &[String],
    cwd: Option<&Path>,
    env: &HashMap<String, String>,
    changed_files: &[PathBuf],
    mut run_with_capture: F,
) -> (Vec<u8>, Vec<u8>, TargetedCheckOutcome)
where
    F: FnMut(&PreparedTargetedCheck) -> (Vec<u8>, Vec<u8>, TargetedCheckCallbacks, bool),
{
    let prepared = match prepare_targeted_check(raw_args, cwd, env, changed_files) {
        Ok(p) => p,
        Err(reason) => return (Vec::new(), Vec::new(), TargetedCheckOutcome::fallback(reason)),
    };
    let _bootstrap_guard = StableBootstrapGuard::enter(env);
    let (mut stdout, mut stderr, callbacks, exit_ok) = run_with_capture(&prepared);
    let had_pruned = !callbacks.pruned_paths_snapshot().is_empty();
    let mut outcome = callbacks.finalize(exit_ok, &stderr);
    // When untouched-body pruning was active and the check reported a compile error,
    // retry once unpruned so an item-generating macro inside a pruned untouched body
    // can never cause a false compile error while the clean happy path stays pruned.
    if !outcome.ok && outcome.fallback_reason.is_none() && had_pruned && !prepared.prune_off {
        let mut unpruned = prepared;
        unpruned.prune_off = true;
        let (o2, e2, cb2, ok2) = run_with_capture(&unpruned);
        stdout = o2;
        stderr = e2;
        outcome = cb2.finalize(ok2, &stderr);
    }
    drop(_bootstrap_guard);
    if outcome.fallback_reason.is_some() {
        (Vec::new(), Vec::new(), outcome)
    } else {
        (stdout, stderr, outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn delta_pruning_skips_only_unreachable_pub_and_keeps_scanning() {
        let args = ["--deny=unreachable-pub", "-W", "missing_docs"].map(String::from);
        assert_eq!(args_deny_pruning_sensitive_lint(&args).as_deref(), Some("unreachable-pub"));
        assert_eq!(args_deny_pruning_sensitive_lint_for_delta(&args), None);

        for lint in ["dead_code", "warnings", "unused", "unused_imports"] {
            let args = ["-Dunreachable_pub", "--forbid", lint].map(String::from);
            assert_eq!(args_deny_pruning_sensitive_lint_for_delta(&args).as_deref(), Some(lint));
        }
    }

    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let raw = std::env::temp_dir()
                .join(format!("wz_targeted_check_{tag}_{}_{id}", std::process::id()));
            let _ = fs::remove_dir_all(&raw);
            fs::create_dir_all(&raw).unwrap();
            Self(fs::canonicalize(&raw).unwrap_or(raw))
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn run_fixture(
        tag: &str,
        root_src: &str,
        dirty_src: &str,
        extra_file: Option<(&str, &str)>,
        changed_rel: &str,
    ) -> (TargetedCheckOutcome, HashSet<PathBuf>, bool) {
        let dir = ScratchDir::new(tag);
        let out_dir = dir.0.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let lib_rs = dir.0.join("lib.rs");
        fs::write(&lib_rs, root_src).unwrap();
        fs::write(dir.0.join("dirty.rs"), dirty_src).unwrap();
        if let Some((name, src)) = extra_file {
            fs::write(dir.0.join(name), src).unwrap();
        }
        let args: Vec<String> = [
            "rustc",
            "--edition=2024",
            "--crate-type=lib",
            "--crate-name=tc_fixture",
            "--emit=metadata,dep-info",
            "--out-dir",
            out_dir.to_str().unwrap(),
            lib_rs.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let changed = vec![dir.0.join(changed_rel)];
        let env = HashMap::new();
        let mut pruned = HashSet::new();
        let (_out, _err, outcome) =
            run_targeted_check(&args, Some(&dir.0), &env, &changed, |prepared| {
                let (cb, ok) = run_targeted_check_session(prepared, Some(dir.0.clone()));
                pruned = cb.pruned_paths_snapshot();
                (Vec::new(), Vec::new(), cb, ok)
            });
        let out_empty = fs::read_dir(&out_dir).unwrap().next().is_none();
        (outcome, pruned, out_empty)
    }

    #[test]
    fn prepare_targeted_check_validates_args_and_encodes_outcomes() {
        let dir = ScratchDir::new("prep");
        let dirty = dir.0.join("dirty.rs");
        let empty = dir.0.join("empty.rs");
        let txt = dir.0.join("notes.txt");
        fs::write(&dirty, "pub fn f() -> u32 { 1 }\n").unwrap();
        fs::write(&empty, "").unwrap();
        fs::write(&txt, "hi\n").unwrap();
        let env = HashMap::new();
        let base: Vec<String> = [
            "rustc",
            "-C",
            "incremental=/tmp/old",
            "-Cincremental=/tmp/old2",
            "-Zcodegen-backend=/tmp/libwz.dylib",
            "-Z",
            "codegen-backend=/tmp/libwz2.dylib",
            "src/lib.rs",
            "--",
            "tail",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let prep = prepare_targeted_check(&base, Some(&dir.0), &env, std::slice::from_ref(&dirty))
            .expect("valid args");
        assert!(!prep.rustc_args.iter().any(|a| a.contains("incremental") || a.contains("codegen-backend")));
        assert_eq!(prep.rustc_args.last().map(String::as_str), Some("tail"));
        assert_eq!(prep.canonical_changed, vec![fs::canonicalize(&dirty).unwrap()]);

        assert!(prepare_targeted_check(&base, Some(&dir.0), &env, &[]).is_err());
        assert!(prepare_targeted_check(&base, Some(&dir.0), &env, &[empty]).is_err());
        assert!(prepare_targeted_check(&base, Some(&dir.0), &env, &[txt]).is_err());
        for bad in [
            vec!["rustc", "@args.rsp", "src/lib.rs"],
            vec!["rustc", "--print", "cfg", "src/lib.rs"],
            vec!["rustc", "-D", "warnings", "src/lib.rs"],
            vec!["rustc", "-Fdead-code", "src/lib.rs"],
            vec!["rustc", "--deny=unused_imports", "src/lib.rs"],
            vec!["rustc", "-D", "unfulfilled-lint-expectations", "src/lib.rs"],
        ] {
            let v: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(prepare_targeted_check(&v, Some(&dir.0), &env, std::slice::from_ref(&dirty)).is_err());
        }
        if !is_nightly_rustc() {
            let z: Vec<String> = ["rustc", "-Zthreads=4", "src/lib.rs"].into_iter().map(String::from).collect();
            assert!(prepare_targeted_check(&z, Some(&dir.0), &env, std::slice::from_ref(&dirty)).is_err());
            let mut boot = HashMap::new();
            boot.insert("RUSTC_BOOTSTRAP".to_string(), "1".to_string());
            assert!(prepare_targeted_check(&z, Some(&dir.0), &boot, std::slice::from_ref(&dirty)).is_ok());
        }

        let fb = TargetedCheckOutcome::fallback("unit test").to_response_json(7);
        assert_eq!(fb["ok"], true);
        assert_eq!(fb["exit_code"], 0);
        assert_eq!(fb["compile_ms"], 7);
        assert_eq!(fb["delta_hit"], false);
        assert_eq!(fb["fallback_reason"], "targeted_check: unit test");
        assert_eq!(fb["delta_fallback"]["kind"], "TargetedCheckFallback");
    }

    #[test]
    fn stable_bootstrap_guard_clears_and_restores_ambient_env() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if is_nightly_rustc() {
            return;
        }
        let orig = std::env::var_os("RUSTC_BOOTSTRAP");
        // SAFETY: serialized under `TEST_LOCK`.
        unsafe { std::env::set_var("RUSTC_BOOTSTRAP", "1"); }
        {
            let _guard = StableBootstrapGuard::enter(&HashMap::new());
            assert_eq!(std::env::var_os("RUSTC_BOOTSTRAP"), None);
        }
        assert_eq!(std::env::var_os("RUSTC_BOOTSTRAP").as_deref(), Some(OsStr::new("1")));
        let mut allow_env = HashMap::new();
        allow_env.insert("RUSTC_BOOTSTRAP".to_string(), "1".to_string());
        {
            let _guard = StableBootstrapGuard::enter(&allow_env);
            assert_eq!(std::env::var_os("RUSTC_BOOTSTRAP").as_deref(), Some(OsStr::new("1")));
        }
        // SAFETY: restore original test-runner environment.
        unsafe {
            match orig {
                Some(v) => std::env::set_var("RUSTC_BOOTSTRAP", v),
                None => std::env::remove_var("RUSTC_BOOTSTRAP"),
            }
        }
    }

    #[test]
    fn targeted_check_green_zero_writes_and_prunes_untouched_parent() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::targeted_prune::clear_targeted_prune_cache();
        let root = "pub mod dirty;\npub fn untouched(x: u32) -> u32 { x + 1 }\n";
        let dirty = "pub fn edit(x: u32) -> u32 { x + 2 }\n";
        let (outcome, pruned, out_empty) = run_fixture("green", root, dirty, None, "dirty.rs");
        assert_eq!(
            outcome,
            TargetedCheckOutcome { ok: true, exit_code: 0, delta_hit: true, fallback_reason: None }
        );
        assert!(out_empty, "targeted check must emit zero files to --out-dir");
        assert!(pruned.iter().any(|p| p.file_name() == Some(OsStr::new("lib.rs"))));
        assert!(!pruned.iter().any(|p| p.file_name() == Some(OsStr::new("dirty.rs"))));
    }

    #[test]
    fn targeted_check_catches_soundness_const_attr_and_lint_errors() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::targeted_prune::clear_targeted_prune_cache();
        let root = "pub mod inner { pub struct Priv { x: i32 } }\npub mod dirty;\npub fn untouched(x: u32) -> u32 { x + 1 }\n";
        let cases = [
            ("type_err", "pub fn f() -> u32 { \"oops\" }\n"),
            ("borrowck", "pub fn f() { let mut x = 1; let r = &mut x; let _ = &x; *r = 2; }\n"),
            ("unsafety", "pub fn f(p: *const u8) -> u8 { *p }\n"),
            ("match_exh", "pub enum E { A, B }\npub fn f(e: E) -> u8 { match e { E::A => 1 } }\n"),
            ("const_eval", "const fn boom() -> u8 { panic!(\"boom\") }\npub const C: u8 = boom();\n"),
            ("static_eval", "const fn boom() -> u8 { panic!(\"boom\") }\npub static S: u8 = boom();\n"),
            ("inline_const", "const fn boom() -> u8 { panic!(\"boom\") }\npub fn f() -> u8 { const { boom() } }\n"),
            ("dirty_lint", "#[deny(unused_variables)]\npub fn f() { let dead = 1; }\n"),
            ("dirty_attr", "#[repr(C)]\npub fn f() {}\n"),
            ("privacy_field", "pub fn f() { let _ = crate::inner::Priv { x: 1 }; }\n"),
            ("local_struct_cycle", "pub fn f() { struct Bad { x: Bad } }\n"),
            ("local_union_drop", "pub fn f() { union Bad { s: String } }\n"),
            ("recursive_async", "pub fn f() { async fn inner() { inner().await; } }\n"),
            ("loop_break_val", "pub fn f(b: bool) { while b { break (); } }\n"),
        ];
        for (name, dirty_src) in cases {
            let (outcome, _, out_empty) = run_fixture(name, root, dirty_src, None, "dirty.rs");
            assert_eq!(
                outcome,
                TargetedCheckOutcome { ok: false, exit_code: 1, delta_hit: true, fallback_reason: None },
                "case `{name}` must report a targeted check error with zero false greens"
            );
            assert!(out_empty, "case `{name}` must emit zero files");
        }
        // Const-generic type-system AnonConst inside dirty body must check cleanly without ICE.
        let (const_gen_out, _, out_empty) = run_fixture(
            "const_generic_anon",
            root,
            "pub struct Foo<const N: usize>;\npub fn g() { let _ = Foo::<{ 1 + 1 }>; }\n",
            None,
            "dirty.rs",
        );
        assert_eq!(
            const_gen_out,
            TargetedCheckOutcome { ok: true, exit_code: 0, delta_hit: true, fallback_reason: None }
        );
        assert!(out_empty);
    }

    #[test]
    fn targeted_check_falls_back_on_crate_root_deny_unmapped_or_bodyless_file() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::targeted_prune::clear_targeted_prune_cache();

        let (deny_out, _, _) = run_fixture(
            "root_deny",
            "#![deny(dead_code)]\npub mod dirty;\n",
            "pub fn f() -> u32 { 1 }\n",
            None,
            "dirty.rs",
        );
        assert!(!deny_out.delta_hit && deny_out.fallback_reason.as_deref().is_some_and(|r| r.contains("dead_code")));

        let (orphan_out, _, _) = run_fixture(
            "unmapped",
            "pub mod dirty;\n",
            "pub fn f() -> u32 { 1 }\n",
            Some(("orphan.rs", "pub fn g() -> u32 { 2 }\n")),
            "orphan.rs",
        );
        assert!(!orphan_out.delta_hit && orphan_out.fallback_reason.as_deref().is_some_and(|r| r.contains("not mapped")));

        let (bodyless_out, _, _) = run_fixture(
            "bodyless",
            "pub mod dirty;\n",
            "pub struct Empty;\n",
            None,
            "dirty.rs",
        );
        assert!(!bodyless_out.delta_hit && bodyless_out.fallback_reason.as_deref().is_some_and(|r| r.contains("no local body owners")));

        let (dirty_expect_out, _, _) = run_fixture(
            "dirty_expect",
            "pub mod dirty;\n",
            "#[expect(dead_code)]\nfn helper() -> u32 { 1 }\npub fn f() -> u32 { 2 }\n",
            None,
            "dirty.rs",
        );
        assert!(!dirty_expect_out.delta_hit && dirty_expect_out.fallback_reason.as_deref().is_some_and(|r| r.contains("expect")));

        let (dirty_dead_out, _, _) = run_fixture(
            "dirty_dead_code",
            "pub mod dirty;\n",
            "#![deny(dead_code)]\npub fn f() -> u32 { 2 }\n",
            None,
            "dirty.rs",
        );
        assert!(!dirty_dead_out.delta_hit && dirty_dead_out.fallback_reason.as_deref().is_some_and(|r| r.contains("dead_code")));

        let (untouched_outer_deny, _, _) = run_fixture(
            "untouched_outer_deny",
            "pub mod dirty;\n#[deny(dead_code)] pub(crate) fn helper() -> u32 { 42 }\n",
            "pub fn f() -> u32 { 1 }\n",
            None,
            "dirty.rs",
        );
        assert!(!untouched_outer_deny.delta_hit && untouched_outer_deny.fallback_reason.as_deref().is_some_and(|r| r.contains("dead_code")));

        let (untouched_expect, _, _) = run_fixture(
            "untouched_expect",
            "pub mod dirty;\n#[expect(dead_code)] pub(crate) fn helper() -> u32 { 42 }\n",
            "pub fn f() -> u32 { crate::helper() }\n",
            None,
            "dirty.rs",
        );
        assert!(!untouched_expect.delta_hit && untouched_expect.fallback_reason.as_deref().is_some_and(|r| r.contains("expect")));

        // Defect 1 regression: local generic fn inside a concrete dirty body must still
        // run `mir_drops_elaborated_and_const_checked` so `unconditional_panic` is caught.
        let (local_gen_panic, _, _) = run_fixture(
            "local_generic_panic",
            "pub mod dirty;\n",
            "pub fn compute(x: i32) -> i32 {\n    fn bad<T>() -> i32 { 1 / 0 }\n    x + bad::<()>()\n}\n",
            None,
            "dirty.rs",
        );
        assert!(
            local_gen_panic.delta_hit && !local_gen_panic.ok && local_gen_panic.exit_code == 1,
            "local generic fn unconditional_panic must fail check: {local_gen_panic:?}"
        );

        // Defect 2 regression: untouched leaf module invoking an item-generating macro must
        // not produce a false E0599 compile error (unpruned retry succeeds cleanly).
        let (macro_impl_ok, _, _) = run_fixture(
            "untouched_macro_impl",
            "pub mod dirty;\npub mod helper;\npub struct Foo;\n#[macro_export] macro_rules! impl_def { () => { impl Default for crate::Foo { fn default() -> Self { crate::Foo } } }; }\n",
            "pub fn run() -> crate::Foo { crate::Foo::default() }\n",
            Some(("helper.rs", "pub fn wire_up() { crate::impl_def!(); }\n")),
            "dirty.rs",
        );
        assert!(
            macro_impl_ok.delta_hit && macro_impl_ok.ok && macro_impl_ok.exit_code == 0,
            "untouched leaf macro impl must succeed via unpruned retry: {macro_impl_ok:?}"
        );
    }

    #[test]
    fn stderr_path_matcher_handles_symlinked_cwd_windows_json_and_utf8() {
        let dir = ScratchDir::new("path_matcher");
        let core_src = dir.0.join("corelib/src");
        fs::create_dir_all(&core_src).unwrap();
        let file = core_src.join("lib.rs");
        fs::write(&file, "pub fn f() {}\n").unwrap();
        let canon_file = fs::canonicalize(&file).unwrap();

        // Symlinked cwd (e.g. `/tmp/...` pointing to `/private/tmp/...` on macOS).
        #[cfg(unix)]
        {
            let link = std::env::temp_dir().join(format!(
                "wz_tc_sym_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(&dir.0, &link).unwrap();
            let err_hit = b"error[E0425]: cannot find value\n --> corelib/src/lib.rs:2:5\n";
            let err_root = b"error[E0425]: cannot find value\n --> src/lib.rs:2:5\n";
            assert!(stderr_mentions_any_changed_file(err_hit, std::slice::from_ref(&canon_file), Some(&link)));
            assert!(!stderr_mentions_any_changed_file(err_root, std::slice::from_ref(&canon_file), Some(&link)));
            let _ = fs::remove_file(&link);
        }

        // Windows verbatim prefix & JSON double-backslash escaping (tested cross-platform via path string).
        let win_file = PathBuf::from(r"\\?\C:\ws\corelib\src\lib.rs");
        let win_cwd = PathBuf::from(r"\\?\C:\ws");
        let json_hit = br#"{"spans":[{"file_name":"corelib\\src\\lib.rs","line_start":2}]}"#;
        let json_other = br#"{"spans":[{"file_name":"src\\lib.rs","line_start":2}]}"#;
        let win_full = br#" --> C:\ws\corelib\src\lib.rs:2:5"#;
        assert!(stderr_mentions_any_changed_file(json_hit, std::slice::from_ref(&win_file), Some(&win_cwd)));
        assert!(stderr_mentions_any_changed_file(win_full, std::slice::from_ref(&win_file), Some(&win_cwd)));
        assert!(!stderr_mentions_any_changed_file(json_other, std::slice::from_ref(&win_file), Some(&win_cwd)));

        // Multi-byte UTF-8 path boundary must never panic.
        let utf8_file = PathBuf::from("/proj/é.rs");
        let utf8_cwd = PathBuf::from("/proj");
        assert!(!stderr_mentions_any_changed_file(
            " --> x+é.rs:1:1\n".as_bytes(),
            std::slice::from_ref(&utf8_file),
            Some(&utf8_cwd),
        ));
        assert!(stderr_mentions_any_changed_file(
            " --> é.rs:1:1\n".as_bytes(),
            std::slice::from_ref(&utf8_file),
            Some(&utf8_cwd),
        ));
    }
}
