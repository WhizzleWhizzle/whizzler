//! Early `.rmeta` publication for cold `-O0` pipelined library builds (`rustc 1.101`).
//!
//! In stock `rustc`, Cargo cannot start compiling downstream crates until the upstream
//! library finishes *every* body check (`type_check_crate`, `MIR_borrow_checking`,
//! privacy, and lints) and emits `.rmeta`. Even if `analysis()` is split, stock
//! `encode_crate_root()` still forces all function bodies before writing `.rmeta` via
//! two queries:
//! 1. `required_panic_strategy(LOCAL_CRATE)` loops **serially** over every
//!    `hir_body_owner`, calling `has_ffi_unwind_calls` -> `mir_built` -> `check_match`
//!    -> `typeck_root` on every function in the crate (including private/unused ones).
//! 2. `exported_generic_symbols(LOCAL_CRATE)` calls `collect_and_partition_mono_items`,
//!    pulling in `optimized_mir` (and thus `mir_borrowck` + `typeck`) for all reachable
//!    items before `.rmeta` is written.
//!
//! For eligible non-incremental `-O0` Cargo pipelined `rlib` crates, this module splits
//! `analysis()` cleanly around stock `rustc_metadata::fs::encode_and_write_metadata`:
//! - **Before `.rmeta` (`early_analysis`):** runs `misc_checking_1`, delayed AST lints,
//!   interface well-formedness (`check_type_wf`), trait/inherent coherence, and
//!   metadata-prerequisite queries (anonymous-const parents, static/const evaluation,
//!   coroutine-closure synthetic defs, and parallel closure-parent `typeck` so
//!   `encode_def_ids` does not run them serially). Any interface error aborts before
//!   `.rmeta` is written.
//! - **During `.rmeta`:** `required_panic_strategy` returns `Some(sess.panic_strategy())`
//!   (conservatively sound for Cargo builds where all crates share a panic strategy,
//!   while `has_ffi_unwind_calls` lints still run in `finish`) and
//!   `exported_generic_symbols` returns `&[]` so monomorphization waits for `codegen_crate`.
//!   Stock `rustc` then writes `.rmeta` atomically and emits Cargo's JSON artifact
//!   notification, unblocking downstream crates immediately.
//! - **After `.rmeta` (`finish`, on entry to `WzCodegenBackend::codegen_crate`):** runs
//!   the full deferred body `typeck` (`rustc_hir_analysis::check_crate`), freezes
//!   definitions, runs `MIR_borrow_checking` (including `has_ffi_unwind_calls`),
//!   `layout_testing`/`abi_testing`, and `misc_checking_3` (privacy, dead code, lints).
//!   Any error raises fatal before codegen or `.rlib` emission can proceed.
//!
//! Strictly fail-closed: release/optimized builds (`opt-level != 0`), LTO, incremental
//! sessions, tests, binaries, proc-macros, non-Cargo builds, and non-`1.101` toolchains
//! delegate unconditionally to stock `rustc`.

#[cfg(wz_rustc_1_101)]
extern crate rustc_hir_analysis;
#[cfg(wz_rustc_1_101)]
extern crate rustc_lint;
#[cfg(wz_rustc_1_101)]
extern crate rustc_passes;

use std::sync::OnceLock;

use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;

/// Environment control variable for early `.rmeta` publication.
///
/// Supported values:
/// - Unset / `1` / `true` / `on` / `yes`: enabled with [`DEFAULT_MIN_DEFERRABLE_FNS`]
///   and [`MIN_DEFERRABLE_SHARE_DENOM`].
/// - `0` / `false` / `off` / `no`: disabled (delegate unconditionally to stock `rustc`).
/// - `all`: enabled for all eligible libraries (`min_deferrable_fns = 0`).
/// - `min:<N>` (e.g. `min:500`): enabled for eligible libraries with `>= N` deferrable
///   functions and at least 25% deferrable share.
/// - Comma-separated crate name allowlist (e.g. `regex_syntax,regex_automata`).
pub const EARLY_RMETA_ENV: &str = "WHIZZLER_EARLY_RMETA";

/// Optional diagnostic trace (`WHIZZLER_EARLY_RMETA_TRACE=1`) printing deferred
/// `typeck` / `mir_borrowck` counts and split timings to stderr.
const EARLY_RMETA_TRACE_ENV: &str = "WHIZZLER_EARLY_RMETA_TRACE";

/// Default minimum deferrable function count (non-generic, non-`const`, closure-free,
/// including plain `#[inline]` hints suppressed at `-O0`) required to activate early
/// `.rmeta`.
///
/// Pairing this floor with [`MIN_DEFERRABLE_SHARE_DENOM`] (at least 25% of all HIR body
/// owners must be deferrable) automatically skips tiny/leaf crates and const/FFI or
/// generic-heavy crates (like `libc` or `serde_core`), focusing early `.rmeta` on
/// heavyweight libraries where body-check deferral unblocks deep downstream subgraphs.
pub const DEFAULT_MIN_DEFERRABLE_FNS: usize = 500;

/// Minimum deferrable function count for critical-path spine libraries (`__WHIZZLER_SPINE_UNIT=1`)
/// so tiny or generic-only spine crates retain `share_generics` while heavyweight tail spine
/// libraries publish `.rmeta` early.
pub const SPINE_MIN_DEFERRABLE_FNS: usize = 80;

/// Minimum share denominator for threshold-gated early `.rmeta` activation:
/// `deferrable_fns * MIN_DEFERRABLE_SHARE_DENOM >= total_body_owners` (`>= 25%`).
pub const MIN_DEFERRABLE_SHARE_DENOM: usize = 4;

/// Internal driver tag marking critical-path spine libraries (`"1"`) vs off-spine
/// libraries (`"off_spine"`).
const SPINE_UNIT_ENV: &str = "__WHIZZLER_SPINE_UNIT";

/// Parsed configuration from [`EARLY_RMETA_ENV`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EarlyRmetaPolicy {
    Disabled,
    Threshold { min_deferrable_fns: usize },
    AllowList(Vec<String>),
}

/// Parses [`EARLY_RMETA_ENV`] (`None` = unset -> default threshold policy).
pub(crate) fn parse_early_rmeta_policy(raw: Option<&str>) -> EarlyRmetaPolicy {
    let Some(val) = raw.map(str::trim) else {
        return EarlyRmetaPolicy::Threshold {
            min_deferrable_fns: DEFAULT_MIN_DEFERRABLE_FNS,
        };
    };
    if val.is_empty()
        || val == "1"
        || val.eq_ignore_ascii_case("true")
        || val.eq_ignore_ascii_case("on")
        || val.eq_ignore_ascii_case("yes")
    {
        return EarlyRmetaPolicy::Threshold {
            min_deferrable_fns: DEFAULT_MIN_DEFERRABLE_FNS,
        };
    }
    if val == "0"
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("no")
    {
        return EarlyRmetaPolicy::Disabled;
    }
    if val.eq_ignore_ascii_case("all") || val == "*" {
        return EarlyRmetaPolicy::Threshold { min_deferrable_fns: 0 };
    }
    if let Some(rest) = val.strip_prefix("min:")
        && let Ok(n) = rest.trim().parse::<usize>()
    {
        return EarlyRmetaPolicy::Threshold { min_deferrable_fns: n };
    }
    let names: Vec<String> = val
        .split(',')
        .map(|s| s.trim().replace('-', "_"))
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        EarlyRmetaPolicy::Disabled
    } else {
        EarlyRmetaPolicy::AllowList(names)
    }
}

/// Pure-data eligibility snapshot for unit testing the fail-closed gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EarlyRmetaGate {
    pub is_opt_none: bool,
    pub is_test: bool,
    pub is_incremental: bool,
    pub json_artifact_notifications: bool,
    pub pure_rlib: bool,
    pub emits_metadata_and_link: bool,
    pub no_codegen: bool,
    pub no_analysis: bool,
    pub has_offload: bool,
    pub validate_mir: bool,
    pub has_lto: bool,
    pub is_rustdoc: bool,
    pub is_panic_runtime: bool,
    pub supported_panic_strategy: bool,
}

impl EarlyRmetaGate {
    pub(crate) fn allows(self) -> bool {
        self.is_opt_none
            && !self.is_test
            && !self.is_incremental
            && self.json_artifact_notifications
            && self.pure_rlib
            && self.emits_metadata_and_link
            && !self.no_codegen
            && !self.no_analysis
            && !self.has_offload
            && !self.validate_mir
            && !self.has_lto
            && !self.is_rustdoc
            && !self.is_panic_runtime
            && self.supported_panic_strategy
    }
}

impl EarlyRmetaPolicy {
    pub(crate) fn matches_crate(
        &self,
        crate_name: &str,
        deferrable_fns: usize,
        total_body_owners: usize,
    ) -> bool {
        match self {
            Self::Disabled => false,
            Self::Threshold { min_deferrable_fns: 0 } => true,
            Self::Threshold { min_deferrable_fns } => {
                deferrable_fns >= *min_deferrable_fns
                    && deferrable_fns.saturating_mul(MIN_DEFERRABLE_SHARE_DENOM)
                        >= total_body_owners
            }
            Self::AllowList(names) => names.iter().any(|n| n == crate_name),
        }
    }
}

fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| {
        std::env::var(EARLY_RMETA_TRACE_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
    })
}

#[cfg(wz_rustc_1_101)]
mod imp {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{LazyLock, RwLock};

    use rustc_attr_ir::InlineAttr;
    use rustc_data_structures::sync::{par_fns, par_for_each_in, par_join};
    use rustc_hash::FxHashSet;
    use rustc_hir::def::DefKind;
    use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId, LocalDefIdSet, LocalModId};
    use rustc_interface::passes::emit_delayed_lints;
    use rustc_lint_defs::Level;
    use rustc_metadata::creader::CStore;
    use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
    use rustc_middle::middle::exported_symbols::{ExportedSymbol, SymbolExportInfo};
    use rustc_middle::mir::interpret::GlobalId;
    use rustc_middle::query::LocalCrate;
    use rustc_middle::ty::{self, TyCtxt};
    use rustc_middle::util::Providers;
    use super::{rustc_hir_analysis, rustc_lint, rustc_passes};
    use rustc_passes::{abi_test, layout_test};
    use rustc_session::config::{InliningThreshold, JsonUnusedExterns, Lto, OptLevel, OutputType};
    use rustc_span::{ErrorGuaranteed, sym};
    use rustc_structures::CrateType;
    use rustc_target::spec::PanicStrategy;

    use super::{EARLY_RMETA_ENV, EarlyRmetaGate, EarlyRmetaPolicy, parse_early_rmeta_policy, trace_enabled};
    use crate::timings::{epoch_micros, record_phase};

    type AnalysisProvider = for<'tcx> fn(TyCtxt<'tcx>, ());
    type RequiredPanicStrategyProvider =
        for<'tcx> fn(TyCtxt<'tcx>, LocalCrate) -> Option<PanicStrategy>;
    type ExportedGenericSymbolsProvider =
        for<'tcx> fn(TyCtxt<'tcx>, LocalCrate) -> &'tcx [(ExportedSymbol<'tcx>, SymbolExportInfo)];
    type CrossCrateInlinableProvider = for<'tcx> fn(TyCtxt<'tcx>, LocalDefId) -> bool;
    type TypeckRootProvider = for<'tcx> fn(TyCtxt<'tcx>, LocalDefId) -> &'tcx ty::TypeckResults<'tcx>;
    type MirBorrowckProvider = for<'tcx> fn(
        TyCtxt<'tcx>,
        LocalDefId,
    ) -> Result<
        &'tcx rustc_data_structures::fx::FxIndexMap<LocalDefId, ty::DefinitionSiteHiddenType<'tcx>>,
        ErrorGuaranteed,
    >;
    type LintModProvider = for<'tcx> fn(TyCtxt<'tcx>, LocalModId);

    static STOCK_ANALYSIS: RwLock<Option<AnalysisProvider>> = RwLock::new(None);
    static STOCK_REQUIRED_PANIC: RwLock<Option<RequiredPanicStrategyProvider>> = RwLock::new(None);
    static STOCK_EXPORTED_GENERICS: RwLock<Option<ExportedGenericSymbolsProvider>> = RwLock::new(None);
    static STOCK_CROSS_CRATE_INLINABLE: RwLock<Option<CrossCrateInlinableProvider>> =
        RwLock::new(None);
    static STOCK_TYPECK_ROOT: RwLock<Option<TypeckRootProvider>> = RwLock::new(None);
    static STOCK_MIR_BORROWCK: RwLock<Option<MirBorrowckProvider>> = RwLock::new(None);
    static STOCK_LINT_MOD: RwLock<Option<LintModProvider>> = RwLock::new(None);

    /// True when `--cap-lints allow` suppresses every lint (no `--force-warn`, no
    /// unused-externs JSON report, `-O0`, non-test, non-rustdoc) so pure-lint queries
    /// (`lint_mod`, `check_mod_deathness`, `emit_delayed_lints`) are guaranteed no-ops
    /// with zero effect on errors, warnings, or generated code.
    fn lints_fully_capped_to_allow(tcx: TyCtxt<'_>) -> bool {
        let sess = tcx.sess;
        sess.opts.optimize == OptLevel::No
            && sess.opts.lint_cap == Some(Level::Allow)
            && !sess.opts.lint_opts.iter().any(|(name, lvl)| {
                *lvl == Level::ForceWarn
                    && !(matches!(sess.opts.json_unused_externs, JsonUnusedExterns::Silent)
                        && name.replace('-', "_") == "unused_crate_dependencies")
            })
            && matches!(sess.opts.json_unused_externs, JsonUnusedExterns::Silent)
            && !sess.opts.test
            && !sess.opts.actually_rustdoc
            && sess.dcx().has_errors_or_delayed_bugs().is_none()
    }

    fn capped_allow_lint_mod<'tcx>(tcx: TyCtxt<'tcx>, mod_id: LocalModId) {
        if lints_fully_capped_to_allow(tcx) {
            return;
        }
        let stock = STOCK_LINT_MOD
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock lint_mod provider missing");
        stock(tcx, mod_id);
    }

    #[derive(Default)]
    struct SessionState {
        in_finish: AtomicBool,
        deferred_typeck: AtomicUsize,
        deferred_borrowck: AtomicUsize,
        early_typeck: AtomicUsize,
    }

    /// Active early-`.rmeta` sessions keyed by `tcx.sess` pointer address.
    /// Cleared on `analysis()` entry and via an RAII guard in `finish()` so
    /// resident `whizzlerd-v2` workers never leak state across compiles.
    static ACTIVE_SESSIONS: LazyLock<RwLock<HashMap<usize, SessionState>>> =
        LazyLock::new(|| RwLock::new(HashMap::new()));

    fn sess_key(tcx: TyCtxt<'_>) -> usize {
        std::ptr::from_ref(tcx.sess).addr()
    }

    fn is_active(tcx: TyCtxt<'_>) -> bool {
        ACTIVE_SESSIONS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&sess_key(tcx))
    }

    struct SessionCleanupGuard(usize);
    impl Drop for SessionCleanupGuard {
        fn drop(&mut self) {
            ACTIVE_SESSIONS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.0);
        }
    }

    fn read_gate(tcx: TyCtxt<'_>) -> EarlyRmetaGate {
        let opts = &tcx.sess.opts;
        let panic_strategy = tcx.sess.panic_strategy();
        EarlyRmetaGate {
            is_opt_none: opts.optimize == OptLevel::No,
            is_test: opts.test,
            is_incremental: opts.incremental.is_some(),
            json_artifact_notifications: opts.json_artifact_notifications,
            pure_rlib: tcx.crate_types() == [CrateType::Rlib],
            emits_metadata_and_link: opts.output_types.contains_key(&OutputType::Metadata)
                && opts.output_types.contains_key(&OutputType::Exe),
            no_codegen: opts.unstable_opts.no_codegen,
            no_analysis: opts.unstable_opts.no_analysis,
            has_offload: !opts.unstable_opts.offload.is_empty(),
            validate_mir: opts.unstable_opts.validate_mir,
            has_lto: tcx.sess.lto() != Lto::No || opts.cg.linker_plugin_lto.enabled(),
            is_rustdoc: opts.actually_rustdoc,
            is_panic_runtime: tcx.is_panic_runtime(LOCAL_CRATE),
            supported_panic_strategy: matches!(
                panic_strategy,
                PanicStrategy::Unwind | PanicStrategy::Abort
            ),
        }
    }

    fn current_policy() -> EarlyRmetaPolicy {
        let raw = std::env::var(EARLY_RMETA_ENV).ok();
        parse_early_rmeta_policy(raw.as_deref())
    }

    pub(super) fn install_providers(providers: &mut Providers) {
        let cur_analysis = providers.queries.analysis;
        if !std::ptr::fn_addr_eq(cur_analysis, early_analysis as AnalysisProvider)
            && let Ok(mut slot) = STOCK_ANALYSIS.write()
        {
            *slot = Some(cur_analysis);
        }

        let cur_panic = providers.queries.required_panic_strategy;
        if !std::ptr::fn_addr_eq(
            cur_panic,
            early_required_panic_strategy as RequiredPanicStrategyProvider,
        ) && let Ok(mut slot) = STOCK_REQUIRED_PANIC.write()
        {
            *slot = Some(cur_panic);
        }

        let cur_generics = providers.queries.exported_generic_symbols;
        if !std::ptr::fn_addr_eq(
            cur_generics,
            early_exported_generic_symbols as ExportedGenericSymbolsProvider,
        ) && let Ok(mut slot) = STOCK_EXPORTED_GENERICS.write()
        {
            *slot = Some(cur_generics);
        }

        let cur_cci = providers.queries.cross_crate_inlinable;
        if !std::ptr::fn_addr_eq(
            cur_cci,
            early_cross_crate_inlinable as CrossCrateInlinableProvider,
        ) && let Ok(mut slot) = STOCK_CROSS_CRATE_INLINABLE.write()
        {
            *slot = Some(cur_cci);
        }

        let cur_lint = providers.queries.lint_mod;
        if !std::ptr::fn_addr_eq(cur_lint, capped_allow_lint_mod as LintModProvider)
            && let Ok(mut slot) = STOCK_LINT_MOD.write()
        {
            *slot = Some(cur_lint);
        }
        providers.queries.lint_mod = capped_allow_lint_mod;
        providers.queries.cross_crate_inlinable = early_cross_crate_inlinable;

        if matches!(current_policy(), EarlyRmetaPolicy::Disabled) {
            return;
        }

        providers.queries.analysis = early_analysis;
        providers.queries.required_panic_strategy = early_required_panic_strategy;
        providers.queries.exported_generic_symbols = early_exported_generic_symbols;

        if trace_enabled() {
            let cur_tck = providers.queries.typeck_root;
            if !std::ptr::fn_addr_eq(cur_tck, traced_typeck_root as TypeckRootProvider)
                && let Ok(mut slot) = STOCK_TYPECK_ROOT.write()
            {
                *slot = Some(cur_tck);
            }
            let cur_bck = providers.queries.mir_borrowck;
            if !std::ptr::fn_addr_eq(cur_bck, traced_mir_borrowck as MirBorrowckProvider)
                && let Ok(mut slot) = STOCK_MIR_BORROWCK.write()
            {
                *slot = Some(cur_bck);
            }
            providers.queries.typeck_root = traced_typeck_root;
            providers.queries.mir_borrowck = traced_mir_borrowck;
        }
    }

    fn call_stock_analysis(tcx: TyCtxt<'_>) {
        let stock = STOCK_ANALYSIS
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock analysis provider missing");
        stock(tcx, ());
    }

    fn call_stock_required_panic(tcx: TyCtxt<'_>, local: LocalCrate) -> Option<PanicStrategy> {
        let stock = STOCK_REQUIRED_PANIC
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock required_panic_strategy provider missing");
        stock(tcx, local)
    }

    fn call_stock_exported_generics<'tcx>(
        tcx: TyCtxt<'tcx>,
        local: LocalCrate,
    ) -> &'tcx [(ExportedSymbol<'tcx>, SymbolExportInfo)] {
        let stock = STOCK_EXPORTED_GENERICS
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock exported_generic_symbols provider missing");
        stock(tcx, local)
    }

    fn call_stock_cross_crate_inlinable(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
        let stock = STOCK_CROSS_CRATE_INLINABLE
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock cross_crate_inlinable provider missing");
        stock(tcx, def_id)
    }

    /// Returns `true` when `def_id` is a plain non-generic `#[inline]` hint at `-O0`
    /// that does not need cross-crate MIR serialization.
    ///
    /// At `-O0`, MIR inlining does not run, so returning `false` from
    /// `cross_crate_inlinable` for plain `InlineAttr::Hint` items is explicitly valid
    /// in `rustc`: the defining crate exports the symbol in `exported_non_generic_symbols`
    /// and emits it into its `.rlib`, while downstream crates read `false` from `.rmeta`
    /// and link against that single upstream symbol instead of encoding/decoding MIR and
    /// duplicating codegen.
    fn is_suppressible_inline_hint(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
        if !matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn) {
            return false;
        }
        let opts = &tcx.sess.opts;
        if opts.optimize != OptLevel::No
            || opts.unstable_opts.inline_mir == Some(true)
            || opts.unstable_opts.cross_crate_inline_threshold == InliningThreshold::Always
            || opts.unstable_opts.hint_mostly_unused
        {
            return false;
        }
        if !tcx.sess.config.contains(&(sym::target_has_reliable_f16, None))
            || !tcx.sess.config.contains(&(sym::target_has_reliable_f128, None))
        {
            return false;
        }
        if tcx.generics_of(def_id).requires_monomorphization(tcx)
            || tcx.is_const_fn(def_id.to_def_id())
            || tcx.asyncness(def_id).is_async()
            || tcx.intrinsic(def_id.to_def_id()).is_some()
        {
            return false;
        }
        let attrs = tcx.codegen_fn_attrs(def_id);
        attrs.inline == InlineAttr::Hint
            && attrs.target_features.is_empty()
            && !attrs.contains_extern_indicator()
            && !attrs.flags.contains(CodegenFnAttrFlags::NAKED)
            && !attrs.flags.contains(CodegenFnAttrFlags::TRACK_CALLER)
    }

    fn session_allows_inline_hint_suppression(tcx: TyCtxt<'_>) -> bool {
        let opts = &tcx.sess.opts;
        opts.optimize == OptLevel::No
            && !opts.test
            && opts.incremental.is_none()
            && opts.output_types.should_codegen()
            && !opts.unstable_opts.no_codegen
            && tcx.sess.lto() == Lto::No
            && !opts.cg.linker_plugin_lto.enabled()
            && !opts.actually_rustdoc
            && tcx.crate_types() == [CrateType::Rlib]
    }

    fn early_cross_crate_inlinable(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
        if (is_active(tcx) || session_allows_inline_hint_suppression(tcx))
            && is_suppressible_inline_hint(tcx, def_id)
        {
            return false;
        }
        call_stock_cross_crate_inlinable(tcx, def_id)
    }

    fn traced_typeck_root<'tcx>(
        tcx: TyCtxt<'tcx>,
        key: LocalDefId,
    ) -> &'tcx ty::TypeckResults<'tcx> {
        let stock = STOCK_TYPECK_ROOT
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock typeck_root provider missing");
        let res = stock(tcx, key);
        if let Ok(map) = ACTIVE_SESSIONS.read()
            && let Some(st) = map.get(&sess_key(tcx))
        {
            if st.in_finish.load(Ordering::Relaxed) {
                st.deferred_typeck.fetch_add(1, Ordering::Relaxed);
            } else {
                st.early_typeck.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    fn traced_mir_borrowck<'tcx>(
        tcx: TyCtxt<'tcx>,
        key: LocalDefId,
    ) -> Result<
        &'tcx rustc_data_structures::fx::FxIndexMap<LocalDefId, ty::DefinitionSiteHiddenType<'tcx>>,
        ErrorGuaranteed,
    > {
        let stock = STOCK_MIR_BORROWCK
            .read()
            .ok()
            .and_then(|g| *g)
            .expect("wz-mir early_rmeta: stock mir_borrowck provider missing");
        let res = stock(tcx, key);
        if let Ok(map) = ACTIVE_SESSIONS.read()
            && let Some(st) = map.get(&sess_key(tcx))
            && st.in_finish.load(Ordering::Relaxed)
        {
            st.deferred_borrowck.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn early_required_panic_strategy(tcx: TyCtxt<'_>, local: LocalCrate) -> Option<PanicStrategy> {
        if !is_active(tcx) {
            return call_stock_required_panic(tcx, local);
        }
        // Conservative and O(1): avoids the serial `for id in hir_body_owners()` walk
        // through `has_ffi_unwind_calls -> mir_built -> typeck_root` inside
        // `encode_crate_root`. `has_ffi_unwind_calls` still runs in parallel during
        // `finish()` so `FFI_UNWIND_CALLS` lints fire identically.
        Some(tcx.sess.panic_strategy())
    }

    fn early_exported_generic_symbols<'tcx>(
        tcx: TyCtxt<'tcx>,
        local: LocalCrate,
    ) -> &'tcx [(ExportedSymbol<'tcx>, SymbolExportInfo)] {
        if !is_active(tcx) {
            return call_stock_exported_generics(tcx, local);
        }
        // Skipping upstream optional generic symbol exports prevents `encode_metadata`
        // from invoking `collect_and_partition_mono_items` before `.rmeta` is emitted.
        &[]
    }

    fn find_enclosing_body_owner(tcx: TyCtxt<'_>, mut cursor: LocalDefId) -> Option<LocalDefId> {
        while let Some(parent) = tcx.opt_local_parent(cursor) {
            cursor = parent;
            if matches!(
                tcx.def_kind(parent),
                DefKind::Fn
                    | DefKind::AssocFn
                    | DefKind::Static { .. }
                    | DefKind::Const
                    | DefKind::AssocConst
            ) {
                return tcx.hir_maybe_body_owned_by(parent).is_some().then_some(parent);
            }
        }
        None
    }

    /// Runs every query `reachable_set(())` and `encode_and_write_metadata` strictly
    /// require before `.rmeta` publication, in parallel so neither `reachable_set` nor
    /// `encode_def_ids` falls back to serial `typeck` on generics, `#[inline(always)]`,
    /// consts, statics, or closure/anon-const parents.
    fn prepare_metadata_prereqs(tcx: TyCtxt<'_>) {
        let mut eager_typeck_parents = FxHashSet::default();
        let mut statics_and_consts = Vec::new();
        let mut coroutine_closures = Vec::new();

        for id in tcx.hir_body_owners() {
            match tcx.def_kind(id) {
                DefKind::Fn | DefKind::AssocFn => {
                    // Query `cross_crate_inlinable` while the session is active so its
                    // memoized value matches through `encode_metadata` and `codegen_crate`.
                    let cci = tcx.cross_crate_inlinable(id);
                    if cci
                        || tcx.generics_of(id).requires_monomorphization(tcx)
                        || tcx.is_const_fn(id.to_def_id())
                    {
                        eager_typeck_parents.insert(id);
                    }
                }
                DefKind::AnonConst => {
                    // `rustc` feeds `AnonConst` `type_of` from its enclosing body;
                    // querying `type_of(anon_const)` during metadata encoding before
                    // parent `typeck` permanently caches an error type.
                    if let Some(parent) = find_enclosing_body_owner(tcx, id) {
                        eager_typeck_parents.insert(parent);
                    } else {
                        eager_typeck_parents.insert(id);
                    }
                }
                DefKind::Closure => {
                    // `encode_def_ids` queries `type_of(closure)` which forces
                    // `typeck` of the enclosing function anyway; running those parents
                    // in parallel here avoids serializing them inside `encode_def_ids`.
                    if let Some(parent) = find_enclosing_body_owner(tcx, id) {
                        eager_typeck_parents.insert(parent);
                    }
                    if tcx.coroutine_kind(id.to_def_id()).is_some() {
                        coroutine_closures.push(id);
                    }
                }
                DefKind::Static { .. } => {
                    eager_typeck_parents.insert(id);
                    statics_and_consts.push((id, true));
                }
                DefKind::Const => {
                    eager_typeck_parents.insert(id);
                    if !tcx.generics_of(id).own_requires_monomorphization() {
                        statics_and_consts.push((id, false));
                    }
                }
                DefKind::AssocConst => {
                    eager_typeck_parents.insert(id);
                }
                _ => {}
            }
        }

        let eager_parents: Vec<LocalDefId> = eager_typeck_parents.into_iter().collect();
        par_join(
            || {
                par_for_each_in(eager_parents.as_slice(), |&parent| {
                    tcx.ensure_ok().typeck(parent);
                });
            },
            || {
                tcx.ensure_ok().effective_visibilities(());
            },
        );

        // Static and const evaluation can synthesize anonymous static `DefId`s, which
        // must happen before `encode_crate_root` builds `LocalDefsRemapping`.
        par_for_each_in(statics_and_consts.as_slice(), |&(id, is_static)| {
            if is_static {
                tcx.ensure_ok().eval_static_initializer(id);
            } else {
                let instance = ty::Instance::new_raw(id.into(), ty::GenericArgs::empty());
                let cid = GlobalId { instance, promoted: None };
                tcx.ensure_ok().eval_to_const_value_raw(
                    ty::TypingEnv::fully_monomorphized().as_query_input(cid),
                );
            }
        });

        // Async/coroutine closures may synthesize by-move body `DefId`s.
        for id in coroutine_closures {
            if tcx.needs_coroutine_by_move_body_def_id(id.to_def_id()) {
                tcx.ensure_done().coroutine_by_move_body_def_id(id);
            }
        }
    }

    fn should_encode_mir(
        tcx: TyCtxt<'_>,
        reachable_set: &LocalDefIdSet,
        def_id: LocalDefId,
    ) -> (bool, bool) {
        match tcx.def_kind(def_id) {
            DefKind::Ctor(_, _) => (true, false),
            DefKind::AnonConst | DefKind::AssocConst | DefKind::Const => (true, false),
            DefKind::Closure if tcx.is_coroutine(def_id.to_def_id()) => (false, true),
            DefKind::SyntheticCoroutineBody => (false, true),
            DefKind::AssocFn | DefKind::Fn | DefKind::Closure => {
                let opt = tcx.sess.opts.unstable_opts.always_encode_mir
                    || (tcx.sess.opts.output_types.should_codegen()
                        && reachable_set.contains(&def_id)
                        && (tcx.generics_of(def_id).requires_monomorphization(tcx)
                            || tcx.cross_crate_inlinable(def_id)));
                let opt = opt
                    && !matches!(
                        tcx.constness(def_id),
                        rustc_hir::Constness::Const { always: true }
                    );
                let is_const_fn = tcx.is_const_fn(def_id.to_def_id());
                (is_const_fn, opt)
            }
            _ => (false, false),
        }
    }

    /// Prefetches the exact MIR items that `encode_metadata` will serialize (generics,
    /// cross-crate inlines, and consts) so any error inside an exported generic/inline
    /// body aborts cleanly before `encode_crate_root` tries to encode poisoned MIR.
    fn prefetch_exported_mir(tcx: TyCtxt<'_>) {
        if !tcx.sess.opts.output_types.should_codegen() {
            return;
        }
        let reachable_set = tcx.reachable_set(());
        par_for_each_in(tcx.mir_keys(()).as_slice(), |&def_id| {
            if tcx.is_trivial_const(def_id) {
                return;
            }
            let (encode_const, encode_opt) = should_encode_mir(tcx, reachable_set, def_id);
            if encode_const {
                tcx.ensure_done().mir_for_ctfe(def_id);
            }
            if encode_opt {
                tcx.ensure_done().optimized_mir(def_id);
            }
            if encode_opt || encode_const {
                tcx.ensure_done().promoted_mir(def_id);
            }
        });
    }

    /// Counts `(deferrable_fns, total_body_owners)` without querying
    /// `cross_crate_inlinable`, `typeck`, or MIR before the session is activated.
    fn count_deferrable_fns(tcx: TyCtxt<'_>) -> (usize, usize) {
        let mut eager_parents = FxHashSet::default();
        let mut candidate_fns = Vec::new();
        let mut total_body_owners = 0usize;
        for id in tcx.hir_body_owners() {
            total_body_owners += 1;
            match tcx.def_kind(id) {
                DefKind::AnonConst | DefKind::Closure => {
                    if let Some(parent) = find_enclosing_body_owner(tcx, id) {
                        eager_parents.insert(parent);
                    }
                }
                DefKind::Fn | DefKind::AssocFn
                    if !tcx.generics_of(id).requires_monomorphization(tcx)
                        && !tcx.is_const_fn(id.to_def_id())
                        && (is_suppressible_inline_hint(tcx, id)
                            || matches!(
                                tcx.codegen_fn_attrs(id).inline,
                                InlineAttr::None | InlineAttr::Never
                            )) =>
                {
                    candidate_fns.push(id);
                }
                _ => {}
            }
        }
        let deferrable = candidate_fns
            .into_iter()
            .filter(|id| !eager_parents.contains(id))
            .count();
        (deferrable, total_body_owners)
    }

    fn early_analysis(tcx: TyCtxt<'_>, (): ()) {
        let key = sess_key(tcx);
        // Always clear any stale entry first (e.g. if a previous resident daemon
        // compile aborted inside `encode_and_write_metadata` before `finish`).
        ACTIVE_SESSIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);

        let policy = current_policy();
        let gate = read_gate(tcx);
        if !gate.allows() {
            call_stock_analysis(tcx);
            return;
        }

        let krate = tcx.crate_name(LOCAL_CRATE);
        let spine_tag = std::env::var(super::SPINE_UNIT_ENV).ok();
        let is_spine = spine_tag.as_deref() == Some("1");
        let is_off_spine = matches!(spine_tag.as_deref(), Some("off_spine" | "spine_hub" | "hub"));
        let matched = match &policy {
            EarlyRmetaPolicy::Disabled => false,
            EarlyRmetaPolicy::AllowList(_) => policy.matches_crate(krate.as_str(), 0, 0),
            EarlyRmetaPolicy::Threshold { min_deferrable_fns: 0 } => true,
            EarlyRmetaPolicy::Threshold { min_deferrable_fns } => {
                // On critical-path spine libraries (`__WHIZZLER_SPINE_UNIT=1`), use a
                // lowered deferrable-function floor (still requiring >= 25% deferrable
                // share) so tiny/generic-heavy crates retain `share_generics` while
                // heavyweight spine libraries unblock downstream crates at check latency.
                if *min_deferrable_fns == super::DEFAULT_MIN_DEFERRABLE_FNS {
                    if is_spine {
                        let (deferrable, total) = count_deferrable_fns(tcx);
                        deferrable >= super::SPINE_MIN_DEFERRABLE_FNS
                            && deferrable.saturating_mul(super::MIN_DEFERRABLE_SHARE_DENOM) >= total
                    } else if is_off_spine {
                        false
                    } else {
                        let (deferrable, total) = count_deferrable_fns(tcx);
                        policy.matches_crate(krate.as_str(), deferrable, total)
                    }
                } else {
                    let (deferrable, total) = count_deferrable_fns(tcx);
                    policy.matches_crate(krate.as_str(), deferrable, total)
                }
            }
        };
        if !matched {
            call_stock_analysis(tcx);
            return;
        }

        ACTIVE_SESSIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, SessionState::default());

        let start = epoch_micros();
        let sess = tcx.sess;

        // Stage 1: Minimal metadata-required pre-checks (`misc_checking_1` lints/attrs
        // and delayed AST lints run in `finish()` so `.rmeta` publishes sooner).
        if sess.opts.unstable_opts.input_stats {
            rustc_passes::input_stats::print_hir_stats(tcx);
        }
        tcx.ensure_done().hir_crate_items(());
        tcx.untracked().definitions.write().commit_end_of_determinism();
        rustc_passes::delegation::check_glob_and_list_delegations_target_expr(tcx);

        sess.time("misc_checking_1_early", || {
            par_fns(&mut [
                &mut || {
                    sess.time("looking_for_entry_point", || tcx.ensure_ok().entry_fn(()));
                    sess.time("check_externally_implementable_items", || {
                        tcx.ensure_ok().check_externally_implementable_items(())
                    });
                    sess.time("looking_for_derive_registrar", || {
                        tcx.ensure_ok().proc_macro_decls_static(())
                    });
                },
                &mut || {
                    tcx.ensure_ok().exportable_items(LOCAL_CRATE);
                    tcx.ensure_ok().stable_order_of_exportable_impls(LOCAL_CRATE);
                },
            ]);
        });

        // Stage 2: Interface well-formedness & coherence (first half of `check_crate`).
        sess.time("coherence_checking", || {
            let _ = tcx.ensure_result().check_type_wf(());
            for &trait_def_id in tcx.all_local_trait_impls(()).keys() {
                let _ = tcx.ensure_result().coherent_trait(trait_def_id);
            }
            let _ = tcx.ensure_result().crate_inherent_impls_validity_check(());
            let _ = tcx.ensure_result().crate_inherent_impls_overlap_check(());
        });

        if let Some(guar) = sess.dcx().has_errors_excluding_lint_errors() {
            ACTIVE_SESSIONS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            guar.raise_fatal();
        }

        // Stage 3: Minimal metadata prerequisites (anon consts, statics/consts, closures).
        sess.time("early_rmeta_prepare", || {
            prepare_metadata_prereqs(tcx);
        });

        if let Some(guar) = sess.dcx().has_errors_excluding_lint_errors() {
            ACTIVE_SESSIONS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            guar.raise_fatal();
        }

        // Stage 4: Prefetch exported generic/inline/const MIR and non-generic export
        // table in parallel, aborting before `encode_crate_root` if any exported body
        // has a type/borrow error.
        sess.time("early_rmeta_prefetch_mir", || {
            par_join(
                || prefetch_exported_mir(tcx),
                || {
                    let _ = tcx.exported_non_generic_symbols(LOCAL_CRATE);
                },
            );
        });

        if let Some(guar) = sess.dcx().has_errors_excluding_lint_errors() {
            ACTIVE_SESSIONS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            guar.raise_fatal();
        }

        record_phase(krate.as_str(), "early_rmeta_iface", start, epoch_micros());
    }

    pub(super) fn finish(tcx: TyCtxt<'_>) {
        let key = sess_key(tcx);
        {
            let map = ACTIVE_SESSIONS.read().unwrap_or_else(|e| e.into_inner());
            let Some(st) = map.get(&key) else {
                return;
            };
            st.in_finish.store(true, Ordering::Relaxed);
        }
        let _cleanup = SessionCleanupGuard(key);

        let krate = tcx.crate_name(LOCAL_CRATE);
        let sess = tcx.sess;
        let start = epoch_micros();

        // Stock `rustc` has now atomically written `.rmeta` and notified Cargo so
        // downstream crates are already compiling. Complete every deferred body
        // check, borrow check, privacy check, and lint before codegen or linking.
        rustc_hir_analysis::check_crate(tcx);
        tcx.untracked().definitions.freeze();

        sess.time("MIR_borrow_checking", || {
            tcx.par_hir_body_owners(|def_id| {
                let not_typeck_child = !tcx.is_typeck_child(def_id.to_def_id());
                if not_typeck_child {
                    tcx.ensure_ok().check_unsafety(def_id);
                }
                if tcx.is_trivial_const(def_id) {
                    return;
                }
                if not_typeck_child {
                    tcx.ensure_ok().mir_borrowck(def_id);
                    tcx.ensure_ok().check_transmutes(def_id);
                    if !tcx.sess.opts.unstable_opts.offload.is_empty() {
                        tcx.ensure_ok().check_offloads(def_id);
                    }
                }
                tcx.ensure_ok().has_ffi_unwind_calls(def_id);
                tcx.ensure_ok().check_liveness(def_id);

                if tcx.sess.opts.output_types.should_codegen()
                    || tcx.hir_body_const_context(def_id).is_some()
                {
                    tcx.ensure_ok().mir_drops_elaborated_and_const_checked(def_id);
                }
                if tcx.is_coroutine(def_id.to_def_id())
                    && !tcx.is_async_drop_in_place_coroutine(def_id.to_def_id())
                {
                    tcx.ensure_ok().layout_of(
                        ty::TypingEnv::codegen(tcx, def_id.to_def_id()).as_query_input(
                            tcx.type_of(def_id).instantiate_identity().skip_norm_wip(),
                        ),
                    );
                }
            });
        });

        sess.time("layout_testing", || layout_test::test_layout(tcx));
        sess.time("abi_testing", || abi_test::test_abi(tcx));

        let mid = epoch_micros();
        record_phase(krate.as_str(), "early_rmeta_bodies", start, mid);

        if let Some(guar) = sess.dcx().has_errors_excluding_lint_errors() {
            guar.raise_fatal();
        }

        let skip_capped_lints = lints_fully_capped_to_allow(tcx);
        sess.time("misc_checking_3", || {
            par_fns(&mut [
                &mut || {
                    if !skip_capped_lints {
                        CStore::from_tcx(tcx).report_unused_deps(tcx);
                        sess.time("emit_ast_lowering_delayed_lints", || {
                            emit_delayed_lints(tcx);
                        });
                    }
                    tcx.par_hir_for_each_module(|module| {
                        tcx.ensure_ok().check_mod_attrs(module);
                        tcx.ensure_ok().check_mod_unstable_api_usage(module);
                    });
                },
                &mut || {
                    tcx.ensure_ok().effective_visibilities(());
                    par_fns(&mut [
                        &mut || {
                            tcx.par_hir_for_each_module(|module| {
                                tcx.ensure_ok().check_private_in_public(module)
                            });
                        },
                        &mut || {
                            if !skip_capped_lints {
                                tcx.par_hir_for_each_module(|module| {
                                    tcx.ensure_ok().check_mod_deathness(module)
                                });
                            }
                        },
                        &mut || {
                            if !skip_capped_lints {
                                sess.time("lint_checking", || {
                                    rustc_lint::check_crate(tcx);
                                });
                            }
                        },
                        &mut || {
                            tcx.ensure_ok().clashing_extern_declarations(());
                        },
                    ]);
                },
                &mut || {
                    sess.time("privacy_checking_modules", || {
                        tcx.par_hir_for_each_module(|module| {
                            tcx.ensure_ok().check_mod_privacy(module);
                        });
                    });
                },
            ]);
            if !skip_capped_lints {
                sess.time("check_lint_expectations", || tcx.ensure_ok().check_expectations(None));
            }
            let _ = tcx.all_diagnostic_items(());
            let _ = tcx.all_canonical_symbols(());
        });

        let end = epoch_micros();
        record_phase(krate.as_str(), "early_rmeta_final", mid, end);

        if trace_enabled()
            && let Ok(map) = ACTIVE_SESSIONS.read()
            && let Some(st) = map.get(&key)
        {
            eprintln!(
                "[whizzler-early-rmeta] crate={} early_typeck={} deferred_typeck={} deferred_borrowck={} bodies_ms={:.1} final_ms={:.1}",
                krate,
                st.early_typeck.load(Ordering::Relaxed),
                st.deferred_typeck.load(Ordering::Relaxed),
                st.deferred_borrowck.load(Ordering::Relaxed),
                (mid.saturating_sub(start)) as f64 / 1000.0,
                (end.saturating_sub(mid)) as f64 / 1000.0,
            );
        }

        if let Some(guar) = tcx.dcx().has_errors_or_delayed_bugs() {
            guar.raise_fatal();
        }
    }
}

/// Installs early-`.rmeta` query providers inside `WzCodegenBackend::provide`.
pub(crate) fn install_providers(providers: &mut Providers) {
    #[cfg(wz_rustc_1_101)]
    imp::install_providers(providers);
    #[cfg(not(wz_rustc_1_101))]
    let _ = providers;
}

/// Runs deferred body checks, borrow checks, privacy, and lints at the start of
/// `WzCodegenBackend::codegen_crate` after `.rmeta` has been published.
pub(crate) fn finish(tcx: TyCtxt<'_>) {
    #[cfg(wz_rustc_1_101)]
    imp::finish(tcx);
    #[cfg(not(wz_rustc_1_101))]
    let _ = tcx;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eligible_gate() -> EarlyRmetaGate {
        EarlyRmetaGate {
            is_opt_none: true,
            is_test: false,
            is_incremental: false,
            json_artifact_notifications: true,
            pure_rlib: true,
            emits_metadata_and_link: true,
            no_codegen: false,
            no_analysis: false,
            has_offload: false,
            validate_mir: false,
            has_lto: false,
            is_rustdoc: false,
            is_panic_runtime: false,
            supported_panic_strategy: true,
        }
    }

    #[test]
    fn policy_parsing_handles_defaults_killswitch_thresholds_and_allowlists() {
        assert_eq!(
            parse_early_rmeta_policy(None),
            EarlyRmetaPolicy::Threshold { min_deferrable_fns: DEFAULT_MIN_DEFERRABLE_FNS }
        );
        for on in ["", "1", "true", "ON", "yes"] {
            assert_eq!(
                parse_early_rmeta_policy(Some(on)),
                EarlyRmetaPolicy::Threshold { min_deferrable_fns: DEFAULT_MIN_DEFERRABLE_FNS }
            );
        }
        for off in ["0", "false", "OFF", "no"] {
            assert_eq!(parse_early_rmeta_policy(Some(off)), EarlyRmetaPolicy::Disabled);
        }
        assert_eq!(
            parse_early_rmeta_policy(Some("all")),
            EarlyRmetaPolicy::Threshold { min_deferrable_fns: 0 }
        );
        assert_eq!(
            parse_early_rmeta_policy(Some("*")),
            EarlyRmetaPolicy::Threshold { min_deferrable_fns: 0 }
        );
        assert_eq!(
            parse_early_rmeta_policy(Some("min:75")),
            EarlyRmetaPolicy::Threshold { min_deferrable_fns: 75 }
        );
        assert_eq!(
            parse_early_rmeta_policy(Some("regex-syntax, regex_automata")),
            EarlyRmetaPolicy::AllowList(vec![
                "regex_syntax".to_string(),
                "regex_automata".to_string(),
            ])
        );
    }

    #[test]
    fn policy_matching_respects_threshold_share_and_crate_names() {
        let thr = EarlyRmetaPolicy::Threshold { min_deferrable_fns: 500 };
        assert!(!thr.matches_crate("tiny", 499, 600));
        // Const/FFI-heavy crates (e.g. libc: 638 / 6721 = 9.5% < 25%) are skipped.
        assert!(!thr.matches_crate("libc", 638, 6721));
        assert!(thr.matches_crate("regex_syntax", 728, 1521));
        assert!(thr.matches_crate("regex_automata", 1749, 2717));

        let all = EarlyRmetaPolicy::Threshold { min_deferrable_fns: 0 };
        assert!(all.matches_crate("probe_lib", 2, 100));

        let list = EarlyRmetaPolicy::AllowList(vec!["regex_syntax".into()]);
        assert!(list.matches_crate("regex_syntax", 1, 100));
        assert!(!list.matches_crate("regex_automata", 5000, 5000));

        assert!(!EarlyRmetaPolicy::Disabled.matches_crate("regex_syntax", 5000, 5000));
    }

    #[test]
    fn gate_fails_closed_for_release_lto_incremental_tests_and_non_rlib() {
        let ok = eligible_gate();
        assert!(ok.allows());
        assert!(!EarlyRmetaGate { is_opt_none: false, ..ok }.allows());
        assert!(!EarlyRmetaGate { is_test: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { is_incremental: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { json_artifact_notifications: false, ..ok }.allows());
        assert!(!EarlyRmetaGate { pure_rlib: false, ..ok }.allows());
        assert!(!EarlyRmetaGate { emits_metadata_and_link: false, ..ok }.allows());
        assert!(!EarlyRmetaGate { no_codegen: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { no_analysis: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { has_offload: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { validate_mir: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { has_lto: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { is_rustdoc: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { is_panic_runtime: true, ..ok }.allows());
        assert!(!EarlyRmetaGate { supported_panic_strategy: false, ..ok }.allows());
    }
}
