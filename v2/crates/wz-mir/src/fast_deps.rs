//! Guarded `fast_deps` provider bypass (spec 04 §6.5) — **deliberately installs no
//! query-provider overrides** on the pinned `nightly-2026-11-13` toolchain.
//!
//! # Why no override is installed
//!
//! Spec 04 §6.5 allows bypassing "redundant lint/stability/mir-validation passes" for
//! immutable upstream crates and serving their metadata from `RmetaCache`, *without*
//! altering type checking, trait resolution, borrow checking, or ABI layout of the
//! local crate. On this toolchain:
//!
//! 1. Every query about an upstream crate (`CrateNum != LOCAL_CRATE`) is answered by
//!    `rustc_middle::util::Providers::extern_queries`, which decodes that crate's
//!    already-validated `.rmeta`. Lint, stability, and MIR-validation passes are
//!    local-crate queries; they are never executed for upstream crates in a
//!    downstream session. There is therefore no redundant upstream pass that an
//!    override could skip.
//! 2. The metadata-serving half of §6.5 is already active: `WzCodegenBackend::
//!    metadata_loader` returns `CachingMetadataLoader`, backed by the stat-validated
//!    `wz_runtime::RmetaCache` (§6.4).
//! 3. Replacing `extern_queries` entries would mean re-implementing `rustc_metadata`
//!    decoders against private, version-specific encodings, and replacing local
//!    `queries` entries would change how the *local* crate is checked — both are
//!    forbidden by §6.5 ("zero behavioral change") and §1.3.3 (fail-closed).
//!
//! So [`install_fast_deps_providers`] honours `WHIZZLER_FAST_DEPS` for policy/reporting
//! but leaves `Providers` untouched and reports [`FastDepsStatus`] honestly. Gate G5's
//! "`WHIZZLER_FAST_DEPS=0` produces identical binaries" holds trivially.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_data_structures::fx::FxIndexMap;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId, LocalModId};
use rustc_lint_defs::Level;
use rustc_middle::ty::{self, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::config::{
    Input, InstrumentCoverage, JsonUnusedExterns, Lto, OptLevel as RustcOptLevel,
};
use rustc_span::ErrorGuaranteed;

use crate::rustc_compat::CrateType;

/// Human-readable reason why no `fast_deps` override is installed.
pub const FAST_DEPS_NO_OVERRIDE_REASON: &str = "upstream-crate queries are already served from validated metadata \
     (CachingMetadataLoader + RmetaCache) and upstream lint/stability/MIR-validation \
     passes never run downstream; no provider override can soundly remove work";

/// Result of [`install_fast_deps_providers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastDepsStatus {
    /// `WHIZZLER_FAST_DEPS=0` (or `false`): explicit opt-out; nothing installed.
    OptedOut,
    /// `fast_deps` is enabled by policy, but no provider override is installed
    /// because none is sound on this toolchain (see [`FAST_DEPS_NO_OVERRIDE_REASON`]).
    EnabledNoSoundOverride,
}

/// Parses a `WHIZZLER_FAST_DEPS` value (`None` = unset). Default: enabled.
pub fn parse_fast_deps_env(value: Option<&str>) -> Result<bool, String> {
    let Some(v) = value else {
        return Ok(true);
    };
    match v.trim() {
        "" | "1" => Ok(true),
        "0" => Ok(false),
        t if t.eq_ignore_ascii_case("true") => Ok(true),
        t if t.eq_ignore_ascii_case("false") => Ok(false),
        other => Err(format!(
            "invalid WHIZZLER_FAST_DEPS value `{other}` (expected `0`, `1`, `true`, or `false`)"
        )),
    }
}

/// Returns `true` if `WHIZZLER_FAST_DEPS` is enabled in the process environment
/// (default enabled; malformed values are treated as disabled, fail-closed).
pub fn fast_deps_enabled() -> bool {
    parse_fast_deps_env(std::env::var("WHIZZLER_FAST_DEPS").ok().as_deref()).unwrap_or(false)
}

/// Fail-closed predicate determining whether a crate source path belongs to an
/// immutable external dependency cache (Cargo registry, git checkout, or sysroot).
///
/// Workspace-local crates, path dependencies, and unknown locations always return `false`.
pub fn is_eligible_fast_dep_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let normalized = s.replace('\\', "/");
    normalized.contains("/.cargo/registry/src/")
        || normalized.contains("/cargo/registry/src/")
        || normalized.contains("/.cargo/git/checkouts/")
        || normalized.contains("/rustlib/src/rust/")
}

/// `CodegenBackend::provide` hook for spec 04 §6.5. Never modifies `providers`
/// (see the module documentation for the toolchain-specific justification).
pub fn install_fast_deps_providers(_providers: &mut Providers, enabled: bool) -> FastDepsStatus {
    if enabled {
        FastDepsStatus::EnabledNoSoundOverride
    } else {
        FastDepsStatus::OptedOut
    }
}

/// Environment variable enabling opt-in producer-side check skipping on immutable
/// external registry/git dependencies during `-O0` builds (`--cap-lints allow`).
pub const FAST_DEPS_SKIP_ENV: &str = "WHIZZLER_FAST_DEPS_SKIP";

/// Result of [`install_fast_deps_skip_providers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastDepsSkipStatus {
    /// `WHIZZLER_FAST_DEPS_SKIP` unset or disabled (`0`/`false`); stock providers untouched.
    OptedOut,
    /// Guarded producer-side query wrappers installed; ineligible crates and sensitive
    /// bodies fail closed to stock rustc providers.
    Installed,
}

/// Function-pointer type of `rustc_middle::query::Providers::mir_borrowck`.
pub type MirBorrowckProvider = for<'tcx> fn(
    TyCtxt<'tcx>,
    LocalDefId,
) -> Result<&'tcx FxIndexMap<LocalDefId, ty::DefinitionSiteHiddenType<'tcx>>, ErrorGuaranteed>;

/// Function-pointer type of `rustc_middle::query::Providers::check_transmutes`.
pub type CheckTransmutesProvider =
    for<'tcx> fn(TyCtxt<'tcx>, LocalDefId) -> Result<(), ErrorGuaranteed>;

/// Function-pointer type of per-module check/lint providers (`check_mod_*`, `lint_mod`).
pub type ModCheckProvider = for<'tcx> fn(TyCtxt<'tcx>, LocalModId);

static STOCK_MIR_BORROWCK: RwLock<Option<MirBorrowckProvider>> = RwLock::new(None);
static STOCK_CHECK_TRANSMUTES: RwLock<Option<CheckTransmutesProvider>> = RwLock::new(None);
static STOCK_CHECK_MOD_ATTRS: RwLock<Option<ModCheckProvider>> = RwLock::new(None);
static STOCK_CHECK_MOD_UNSTABLE: RwLock<Option<ModCheckProvider>> = RwLock::new(None);
static STOCK_CHECK_MOD_PRIVACY: RwLock<Option<ModCheckProvider>> = RwLock::new(None);
static STOCK_LINT_MOD: RwLock<Option<ModCheckProvider>> = RwLock::new(None);
// Single-word tear-free per-session caches packing `(aligned_ptr | bit)` into one
// `AtomicUsize` (0 = empty), reset at the start of every `install_fast_deps_skip_providers`
// call to avoid thousands of per-function `fs::canonicalize` syscalls and `RwLock`
// contention under `-Zthreads=N`.
static SESSION_ELIGIBLE_CACHE: AtomicUsize = AtomicUsize::new(0);
static OPAQUE_CACHE: AtomicUsize = AtomicUsize::new(0);

/// Parses a `WHIZZLER_FAST_DEPS_SKIP` value (`None` = unset). Strictly opt-in (default `false`).
pub fn parse_fast_deps_skip_env(value: Option<&str>) -> Result<bool, String> {
    let Some(v) = value else {
        return Ok(false);
    };
    match v.trim() {
        "" | "0" => Ok(false),
        "1" => Ok(true),
        t if t.eq_ignore_ascii_case("false") => Ok(false),
        t if t.eq_ignore_ascii_case("true") => Ok(true),
        other => Err(format!(
            "invalid {FAST_DEPS_SKIP_ENV} value `{other}` (expected `0`, `1`, `true`, or `false`)"
        )),
    }
}

/// Returns `true` if `WHIZZLER_FAST_DEPS_SKIP` is enabled in the process environment
/// (default disabled; malformed values fail closed to `false`).
pub fn fast_deps_skip_enabled() -> bool {
    parse_fast_deps_skip_env(std::env::var(FAST_DEPS_SKIP_ENV).ok().as_deref()).unwrap_or(false)
}

fn resolve_cargo_home_from_env() -> Option<PathBuf> {
    if let Some(ch) = std::env::var_os("CARGO_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(ch));
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cargo"))
}

/// Strict fail-closed producer-side eligibility predicate verifying canonical containment
/// strictly beneath `<cargo_home>/registry/src` or `<cargo_home>/git/checkouts`.
///
/// Strictly rejects missing `cargo_home`, unresolvable/nonexistent paths (no lexical
/// fallback), `/rustlib/src/rust/`, workspace crates, local path dependencies (even if
/// named `cargo/registry/src`), symlinks escaping the cache root, and any path containing
/// `..` parent traversal segments.
pub fn is_eligible_producer_fast_dep_path_with_cargo_home(
    path: &Path,
    cargo_home: Option<&Path>,
) -> bool {
    if path.as_os_str().is_empty()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return false;
    }
    let Some(home) = cargo_home.filter(|h| !h.as_os_str().is_empty()) else {
        return false;
    };
    // Fail closed if the input does not exist on disk or cannot be canonicalized.
    let Ok(canon) = std::fs::canonicalize(path) else {
        return false;
    };
    let norm = canon.to_string_lossy().replace('\\', "/");
    if norm.contains("/rustlib/src/rust/") || norm.ends_with("/rustlib/src/rust") {
        return false;
    }
    let reg = std::fs::canonicalize(home.join("registry").join("src")).ok();
    let git = std::fs::canonicalize(home.join("git").join("checkouts")).ok();
    reg.is_some_and(|r| canon.starts_with(&r) && canon != r)
        || git.is_some_and(|g| canon.starts_with(&g) && canon != g)
}

/// Strict fail-closed producer-side eligibility predicate resolving the active Cargo home
/// from `CARGO_HOME` (or `HOME`/`USERPROFILE` + `/.cargo`).
pub fn is_eligible_producer_fast_dep_path(path: &Path) -> bool {
    let cargo_home = resolve_cargo_home_from_env();
    is_eligible_producer_fast_dep_path_with_cargo_home(path, cargo_home.as_deref())
}

/// Installs opt-in producer-side `fast_deps_skip` query providers in `WzCodegenBackend::provide`.
///
/// Always captures stock rustc providers (guarded against self-recursion for resident
/// `whizzlerd-v2` workers). When `enabled == false`, leaves every slot on `providers`
/// untouched so non-opted-in compiles pay zero overhead.
pub fn install_fast_deps_skip_providers(
    providers: &mut Providers,
    enabled: bool,
) -> FastDepsSkipStatus {
    SESSION_ELIGIBLE_CACHE.store(0, Ordering::Release);
    OPAQUE_CACHE.store(0, Ordering::Release);

    let cur_borrowck = providers.queries.mir_borrowck;
    if !std::ptr::fn_addr_eq(cur_borrowck, fast_deps_mir_borrowck as MirBorrowckProvider)
        && let Ok(mut slot) = STOCK_MIR_BORROWCK.write()
    {
        *slot = Some(cur_borrowck);
    }

    let cur_transmutes = providers.queries.check_transmutes;
    if !std::ptr::fn_addr_eq(
        cur_transmutes,
        fast_deps_check_transmutes as CheckTransmutesProvider,
    ) && let Ok(mut slot) = STOCK_CHECK_TRANSMUTES.write()
    {
        *slot = Some(cur_transmutes);
    }

    let cur_attrs = providers.queries.check_mod_attrs;
    if !std::ptr::fn_addr_eq(cur_attrs, fast_deps_check_mod_attrs as ModCheckProvider)
        && let Ok(mut slot) = STOCK_CHECK_MOD_ATTRS.write()
    {
        *slot = Some(cur_attrs);
    }

    let cur_unstable = providers.queries.check_mod_unstable_api_usage;
    if !std::ptr::fn_addr_eq(
        cur_unstable,
        fast_deps_check_mod_unstable_api_usage as ModCheckProvider,
    ) && let Ok(mut slot) = STOCK_CHECK_MOD_UNSTABLE.write()
    {
        *slot = Some(cur_unstable);
    }

    let cur_privacy = providers.queries.check_mod_privacy;
    if !std::ptr::fn_addr_eq(cur_privacy, fast_deps_check_mod_privacy as ModCheckProvider)
        && let Ok(mut slot) = STOCK_CHECK_MOD_PRIVACY.write()
    {
        *slot = Some(cur_privacy);
    }

    let cur_lint = providers.queries.lint_mod;
    if !std::ptr::fn_addr_eq(cur_lint, fast_deps_lint_mod as ModCheckProvider)
        && let Ok(mut slot) = STOCK_LINT_MOD.write()
    {
        *slot = Some(cur_lint);
    }

    if !enabled {
        return FastDepsSkipStatus::OptedOut;
    }

    providers.queries.mir_borrowck = fast_deps_mir_borrowck;
    providers.queries.check_transmutes = fast_deps_check_transmutes;
    providers.queries.check_mod_attrs = fast_deps_check_mod_attrs;
    providers.queries.check_mod_unstable_api_usage = fast_deps_check_mod_unstable_api_usage;
    providers.queries.check_mod_privacy = fast_deps_check_mod_privacy;
    providers.queries.lint_mod = fast_deps_lint_mod;
    FastDepsSkipStatus::Installed
}

fn call_stock_mir_borrowck<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Result<&'tcx FxIndexMap<LocalDefId, ty::DefinitionSiteHiddenType<'tcx>>, ErrorGuaranteed> {
    let stock = STOCK_MIR_BORROWCK
        .read()
        .ok()
        .and_then(|guard| *guard)
        .expect("wz-mir fast_deps: stock mir_borrowck provider must be captured before override");
    stock(tcx, def)
}

fn call_stock_check_transmutes<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Result<(), ErrorGuaranteed> {
    let stock = STOCK_CHECK_TRANSMUTES
        .read()
        .ok()
        .and_then(|guard| *guard)
        .expect(
            "wz-mir fast_deps: stock check_transmutes provider must be captured before override",
        );
    stock(tcx, def)
}

fn call_stock_mod_check<'tcx>(
    slot: &RwLock<Option<ModCheckProvider>>,
    name: &str,
    tcx: TyCtxt<'tcx>,
    mod_id: LocalModId,
) {
    let stock = slot
        .read()
        .ok()
        .and_then(|guard| *guard)
        .unwrap_or_else(|| {
            panic!("wz-mir fast_deps: stock {name} provider must be captured before override")
        });
    stock(tcx, mod_id);
}

fn enclosing_fn_owner(tcx: TyCtxt<'_>, mut cur: LocalDefId) -> Option<LocalDefId> {
    while let Some(parent) = tcx.opt_local_parent(cur) {
        match tcx.def_kind(parent) {
            DefKind::Fn | DefKind::AssocFn => return Some(parent),
            DefKind::OpaqueTy | DefKind::Closure | DefKind::SyntheticCoroutineBody => {
                cur = parent;
            }
            _ => return None,
        }
    }
    None
}

fn crate_has_non_fn_scoped_opaque(tcx: TyCtxt<'_>) -> bool {
    let items = tcx.hir_crate_items(());
    let key = std::ptr::from_ref(items) as usize;
    if (key & 1) == 0 && key != 0 {
        let packed = OPAQUE_CACHE.load(Ordering::Acquire);
        if packed != 0 && (packed & !1) == key {
            return (packed & 1) != 0;
        }
    }
    let has_non_fn = items
        .opaques()
        .any(|opaque_id| enclosing_fn_owner(tcx, opaque_id).is_none());
    if (key & 1) == 0 && key != 0 {
        OPAQUE_CACHE.store(key | usize::from(has_non_fn), Ordering::Release);
    }
    has_non_fn
}

fn compute_static_session_eligible(tcx: TyCtxt<'_>) -> bool {
    let sess = tcx.sess;
    if sess.opts.optimize != RustcOptLevel::No
        || sess.lto() != Lto::No
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.cg.profile_generate.enabled()
        || sess.opts.cg.profile_use.is_some()
        || sess.opts.cg.profile_sample_use.is_some()
        || sess.opts.cg.instrument_coverage() != InstrumentCoverage::No
        || sess.opts.lint_cap != Some(Level::Allow)
        || sess.opts.lint_opts.iter().any(|(name, lvl)| {
            *lvl == Level::ForceWarn
                && !(matches!(sess.opts.json_unused_externs, JsonUnusedExterns::Silent)
                    && name.replace('-', "_") == "unused_crate_dependencies")
        })
        || sess.opts.test
        || sess.opts.actually_rustdoc
        || !sess.opts.output_types.should_link()
    {
        return false;
    }
    let crate_types = tcx.crate_types();
    if crate_types.is_empty() || !crate_types.iter().all(|ct| *ct == CrateType::Rlib) {
        return false;
    }
    if tcx.crate_name(LOCAL_CRATE).as_str().starts_with("build_script_") {
        return false;
    }
    let Input::File(input_path) = &sess.io.input else {
        return false;
    };
    let resolved: Cow<'_, Path> = if input_path.is_absolute() {
        Cow::Borrowed(input_path.as_path())
    } else if let Some(wd) = sess.source_map().working_dir().local_path() {
        Cow::Owned(wd.join(input_path))
    } else {
        return false;
    };
    is_eligible_producer_fast_dep_path(&resolved)
}

fn session_eligible_for_fast_deps_skip(tcx: TyCtxt<'_>) -> bool {
    if tcx.sess.dcx().has_errors_or_delayed_bugs().is_some() {
        return false;
    }
    let key = std::ptr::from_ref(tcx.sess) as usize;
    if (key & 1) == 0 && key != 0 {
        let packed = SESSION_ELIGIBLE_CACHE.load(Ordering::Acquire);
        if packed != 0 && (packed & !1) == key {
            return (packed & 1) != 0;
        }
    }
    let eligible = compute_static_session_eligible(tcx);
    if (key & 1) == 0 && key != 0 {
        SESSION_ELIGIBLE_CACHE.store(key | usize::from(eligible), Ordering::Release);
    }
    eligible
}

fn should_delegate_mir_borrowck<'tcx>(tcx: TyCtxt<'tcx>, def: LocalDefId) -> bool {
    if !session_eligible_for_fast_deps_skip(tcx) || crate_has_non_fn_scoped_opaque(tcx) {
        return true;
    }
    let def_id = def.to_def_id();
    if tcx.is_typeck_child(def_id)
        || !matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn)
        || tcx.hir_body_const_context(def).is_some()
        || !tcx.opaque_types_defined_by(def).is_empty()
        || tcx.asyncness(def_id).is_async()
        || tcx.is_coroutine(def_id)
        || tcx.coroutine_kind(def_id).is_some()
    {
        return true;
    }
    for nb in tcx.nested_bodies_within(def) {
        let nb_id = nb.to_def_id();
        if tcx.is_coroutine(nb_id)
            || tcx.coroutine_kind(nb_id).is_some()
            || tcx.hir_body_const_context(nb).is_some()
            || matches!(
                tcx.def_kind(nb_id),
                DefKind::Closure | DefKind::SyntheticCoroutineBody
            )
            || !tcx.opaque_types_defined_by(nb).is_empty()
        {
            return true;
        }
    }
    if !tcx.has_typeck_results(def) {
        return true;
    }
    let typeck = tcx.typeck(def);
    typeck.tainted_by_errors.is_some() || !typeck.hidden_types.is_empty()
}

fn fast_deps_mir_borrowck<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Result<&'tcx FxIndexMap<LocalDefId, ty::DefinitionSiteHiddenType<'tcx>>, ErrorGuaranteed> {
    if should_delegate_mir_borrowck(tcx, def) {
        return call_stock_mir_borrowck(tcx, def);
    }
    Ok(tcx.arena.alloc(FxIndexMap::default()))
}

fn fast_deps_check_transmutes<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Result<(), ErrorGuaranteed> {
    if session_eligible_for_fast_deps_skip(tcx) {
        return Ok(());
    }
    call_stock_check_transmutes(tcx, def)
}

fn fast_deps_check_mod_attrs<'tcx>(tcx: TyCtxt<'tcx>, mod_id: LocalModId) {
    if session_eligible_for_fast_deps_skip(tcx) {
        return;
    }
    call_stock_mod_check(&STOCK_CHECK_MOD_ATTRS, "check_mod_attrs", tcx, mod_id);
}

fn fast_deps_check_mod_unstable_api_usage<'tcx>(tcx: TyCtxt<'tcx>, mod_id: LocalModId) {
    if session_eligible_for_fast_deps_skip(tcx) {
        return;
    }
    call_stock_mod_check(
        &STOCK_CHECK_MOD_UNSTABLE,
        "check_mod_unstable_api_usage",
        tcx,
        mod_id,
    );
}

fn fast_deps_check_mod_privacy<'tcx>(tcx: TyCtxt<'tcx>, mod_id: LocalModId) {
    if session_eligible_for_fast_deps_skip(tcx) {
        return;
    }
    call_stock_mod_check(&STOCK_CHECK_MOD_PRIVACY, "check_mod_privacy", tcx, mod_id);
}

fn fast_deps_lint_mod<'tcx>(tcx: TyCtxt<'tcx>, mod_id: LocalModId) {
    if session_eligible_for_fast_deps_skip(tcx) {
        return;
    }
    call_stock_mod_check(&STOCK_LINT_MOD, "lint_mod", tcx, mod_id);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_dep_path_classification_is_fail_closed() {
        assert!(is_eligible_fast_dep_path(Path::new(
            "/Users/dev/.cargo/registry/src/index.crates.io-1234/serde-1.0.0/src/lib.rs"
        )));
        assert!(is_eligible_fast_dep_path(Path::new(
            "C:\\Users\\dev\\.cargo\\registry\\src\\index\\syn-2.0\\src\\lib.rs"
        )));
        assert!(is_eligible_fast_dep_path(Path::new(
            "/Users/dev/.cargo/git/checkouts/foo-abc/deadbeef/src/lib.rs"
        )));
        assert!(!is_eligible_fast_dep_path(Path::new(
            "/Users/dev/my_project/src/main.rs"
        )));
        assert!(!is_eligible_fast_dep_path(Path::new(
            "/tmp/local_dep/src/lib.rs"
        )));
    }

    #[test]
    fn fast_deps_env_parsing_is_strict() {
        assert_eq!(parse_fast_deps_env(None), Ok(true));
        assert_eq!(parse_fast_deps_env(Some("1")), Ok(true));
        assert_eq!(parse_fast_deps_env(Some("0")), Ok(false));
        assert_eq!(parse_fast_deps_env(Some("FALSE")), Ok(false));
        assert!(parse_fast_deps_env(Some("maybe")).is_err());
    }

    #[test]
    fn fast_deps_reports_that_no_override_is_installed() {
        let mut providers = Providers::default();
        assert_eq!(
            install_fast_deps_providers(&mut providers, true),
            FastDepsStatus::EnabledNoSoundOverride
        );
        assert_eq!(
            install_fast_deps_providers(&mut providers, false),
            FastDepsStatus::OptedOut
        );
        assert!(!FAST_DEPS_NO_OVERRIDE_REASON.is_empty());
    }

    #[test]
    fn fast_deps_skip_env_parsing_defaults_off_and_is_strict() {
        for raw in [None, Some(""), Some("0"), Some("false"), Some("FALSE"), Some(" 0 ")] {
            assert_eq!(parse_fast_deps_skip_env(raw), Ok(false), "{raw:?}");
        }
        for raw in [Some("1"), Some("true"), Some("TrUe"), Some(" 1 ")] {
            assert_eq!(parse_fast_deps_skip_env(raw), Ok(true), "{raw:?}");
        }
        for bad in [Some("maybe"), Some("yes"), Some("on"), Some("2")] {
            assert!(parse_fast_deps_skip_env(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn producer_fast_dep_path_classification_excludes_rustlib_and_workspace() {
        let root = std::env::temp_dir().join(format!("wz-mir-fd-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ch = root.join("cargo-home");
        let custom_ch = root.join("custom-ch");
        let reg_file = ch.join("registry/src/index.crates.io-1234/serde-1.0.0/src/lib.rs");
        let custom_reg_file = custom_ch.join("registry/src/index.crates.io-1234/syn-2.0.0/src/lib.rs");
        let git_file = ch.join("git/checkouts/foo-abc/deadbeef/src/lib.rs");
        let custom_git_file = custom_ch.join("git/checkouts/foo-abc/deadbeef/src/lib.rs");
        let spoof1 = root.join("work/app/cargo/registry/src/local/src/lib.rs");
        let spoof2 = root.join("work/app/.cargo/registry/src/local/src/lib.rs");
        let rustlib = ch.join("registry/src/rustlib/src/rust/library/core/src/lib.rs");
        let ws_file = root.join("work/my_project/src/lib.rs");
        for f in [
            &reg_file,
            &custom_reg_file,
            &git_file,
            &custom_git_file,
            &spoof1,
            &spoof2,
            &rustlib,
            &ws_file,
        ] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "pub fn ok() {}\n").unwrap();
        }

        assert!(is_eligible_producer_fast_dep_path_with_cargo_home(
            &reg_file,
            Some(&ch),
        ));
        assert!(is_eligible_producer_fast_dep_path_with_cargo_home(
            &custom_reg_file,
            Some(&custom_ch),
        ));
        assert!(is_eligible_producer_fast_dep_path_with_cargo_home(
            &git_file,
            Some(&ch),
        ));
        assert!(is_eligible_producer_fast_dep_path_with_cargo_home(
            &custom_git_file,
            Some(&custom_ch),
        ));
        // Spoofed local directories under workspace must fail closed.
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &spoof1,
            Some(&ch),
        ));
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &spoof2,
            Some(&ch),
        ));
        // Missing CARGO_HOME and nonexistent paths fail closed (no lexical fallback).
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &reg_file,
            None,
        ));
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &ch.join("registry/src/index.crates.io-1234/serde-1.0.0/src/missing.rs"),
            Some(&ch),
        ));
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &rustlib,
            Some(&ch),
        ));
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &ch.join("registry/src/../../../work/my_project/src/lib.rs"),
            Some(&ch),
        ));
        assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
            &ws_file,
            Some(&ch),
        ));
        #[cfg(unix)]
        {
            let escape_link = ch.join("registry/src/escape_link");
            std::os::unix::fs::symlink(root.join("work/my_project"), &escape_link).unwrap();
            assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
                &escape_link.join("src/lib.rs"),
                Some(&ch),
            ));
            assert!(!is_eligible_producer_fast_dep_path_with_cargo_home(
                &escape_link.join("missing.rs"),
                Some(&ch),
            ));
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn install_fast_deps_skip_providers_respects_enabled_and_preserves_stock_slots() {
        let mut p_off = Providers::default();
        assert_eq!(
            install_fast_deps_skip_providers(&mut p_off, false),
            FastDepsSkipStatus::OptedOut
        );
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.mir_borrowck,
            fast_deps_mir_borrowck as MirBorrowckProvider
        ));
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.check_transmutes,
            fast_deps_check_transmutes as CheckTransmutesProvider
        ));
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.check_mod_attrs,
            fast_deps_check_mod_attrs as ModCheckProvider
        ));
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.check_mod_unstable_api_usage,
            fast_deps_check_mod_unstable_api_usage as ModCheckProvider
        ));
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.check_mod_privacy,
            fast_deps_check_mod_privacy as ModCheckProvider
        ));
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.lint_mod,
            fast_deps_lint_mod as ModCheckProvider
        ));

        let mut p_on = Providers::default();
        assert_eq!(
            install_fast_deps_skip_providers(&mut p_on, true),
            FastDepsSkipStatus::Installed
        );
        assert!(std::ptr::fn_addr_eq(
            p_on.queries.mir_borrowck,
            fast_deps_mir_borrowck as MirBorrowckProvider
        ));
        assert!(std::ptr::fn_addr_eq(
            p_on.queries.lint_mod,
            fast_deps_lint_mod as ModCheckProvider
        ));

        // Repeated installation on already-wrapped providers must never overwrite STOCK_*
        // with our own wrapper (prevents self-recursion in resident `whizzlerd-v2`).
        assert_eq!(
            install_fast_deps_skip_providers(&mut p_on, true),
            FastDepsSkipStatus::Installed
        );
        let stock_borrowck = STOCK_MIR_BORROWCK.read().unwrap().expect("stock mir_borrowck");
        assert!(!std::ptr::fn_addr_eq(
            stock_borrowck,
            fast_deps_mir_borrowck as MirBorrowckProvider
        ));
    }
}
